"""Additional five-seed fine-tuning/evaluation; original runners stay unchanged."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback

import run as r
from five_seed_plan import plan, source_checkpoints, EXTRA, KNOBS
from manifest import digest
from locking import exclusive_lock
from five_seed_progress import JobProgress,QueueProgress

HERE = Path(__file__).resolve().parent
CANCEL = threading.Event()
WORK_PROGRESS = None


def progress(**values):
    if WORK_PROGRESS:WORK_PROGRESS.update(force=True,**values)


def cfg_for(path):
    cfg = r.configuration(path)
    cfg['five_seed_original_output'] = cfg['paths']['output_root']
    cfg['five_seed_output'] = str(Path(cfg['paths']['output_root']).parent/'outputs_five_seed')
    cfg['five_seed_config_path'] = str(Path(path).resolve())
    return cfg


def directory(cfg, run):
    return Path(cfg['five_seed_output'])/run['id']


def inventory(cfg, scope):
    p = plan(cfg, scope)
    for item in p['items']:
        d = directory(cfg, item['run'])
        if item['action']=='train' and (d/'complete.json').is_file():
            previous=json.loads((d/'configuration.json').read_text())
            if previous['run']!=item['run']:raise ValueError(f'Completed extension has a different recipe: {d}')
            item.update(action='reuse_extension', source=dict(checkpoint=str(d/'selected_full_model.pt'),
                        format='full_model', directory=str(d), configuration=str(d/'configuration.json')))
    p['remaining_training_runs'] = sum(x['action']=='train' for x in p['items'])
    return p




def entry(cfg, item):
    source = item['source']
    if source is None:
        d = directory(cfg,item['run'])
        if not (d/'complete.json').is_file(): raise RuntimeError(f'Not completed: {item["run"]["id"]}')
        source = dict(checkpoint=str(d/'selected_full_model.pt'),format='full_model',directory=str(d))
    return dict(source, id=item['run']['id'], family=item['run']['group'],seed=item['run']['seed'],
                profile='full_attention',preprocessing={},
                feature_cache=cfg['evaluation'].get('feature_cache') or cfg['paths']['feature_cache'])


def evaluate_one(cfg, item):
    import evaluate as ev
    from metrics import calculate_eer
    from sklearn.metrics import roc_auc_score
    before=WORK_PROGRESS.state.get('fraction',0.) if WORK_PROGRESS else 0.
    progress(stage='loading_evaluation',detail='Loading selected checkpoint and evaluation data',fraction=before)
    e = entry(cfg,item)
    rows, protocol = ev.protocol(cfg)
    identity = dict(checkpoint_sha256=r.file_hash(e['checkpoint']),protocol=protocol,
                    feature_cache_sha256=r.file_hash(e['feature_cache']),
                    preprocessing=ev.setup_profile(e),
                    code={str(p.relative_to(HERE)):r.file_hash(p) for p in r.source_files()})
    out = Path(cfg['five_seed_output'])/'clean_evaluation'/e['id']
    out.mkdir(parents=True,exist_ok=True)
    with exclusive_lock(out/'evaluation.lock'):
        report = out/'report.json'
        if report.exists():
            saved=json.loads(report.read_text())
            if saved['identity'] != identity: raise ValueError(f'Evaluation identity changed: {out}')
            if not (out/'scores.csv').is_file() or r.file_hash(out/'scores.csv')!=saved['scores_sha256']:
                raise ValueError(f'Existing scores missing or changed: {out}')
            return saved
        model=ds=dl=None
        try:
            model=ev.load_model(e)
            ds,_=ev.dataset(e,rows)
            dl=r.loader(ds,cfg)
            if WORK_PROGRESS:
                with WORK_PROGRESS.observe_forward(r,'evaluation',utterances=len(rows),before=before,span=1-before):
                    with r.torch.inference_mode():scores=r.engine.predict_full(model,dl,r.Config.DEVICE)
            else:
                with r.torch.inference_mode():scores=r.engine.predict_full(model,dl,r.Config.DEVICE)
            if len(scores)!=len(rows) or not r.np.isfinite(scores).all(): raise ValueError('Incomplete/nonfinite scores')
            labels=[row['label'] for row in rows]
            temp=out/'scores.writing'
            with temp.open('w',newline='') as f:
                w=csv.writer(f);w.writerow(['utterance_id','spoof_label','spoof_score'])
                w.writerows((row['filename'],row['label'],float(score)) for row,score in zip(rows,scores))
            temp.replace(out/'scores.csv')
            eer,threshold=calculate_eer(labels,scores)
            macs,params=r.count_macs_params(model.cpu(),r.torch.zeros(1,1,64,64))
            if macs is None: raise RuntimeError('FLOP count unavailable')
            result=dict(id=e['id'],group=item['run']['group'],seed=e['seed'],identity=identity,
                        eer=float(eer),eer_percent=float(eer*100),eer_threshold=float(threshold),
                        roc_auc=float(roc_auc_score(labels,scores)),parameters=params,flops=2*macs,
                        complexity_scope='single 64-frame segment; FLOPs=2*MACs; all parameters',
                        scores_sha256=r.file_hash(out/'scores.csv'))
            r.write_json(report,result)
            print(f'{e["id"]}: EER={eer*100:.6f}% AUC={result["roc_auc"]:.8f}',flush=True)
            return result
        finally:
            del model,ds,dl
            gc.collect();r.torch.cuda.empty_cache()


def pruner(method):
    from pruners.afbp import AFBPPruner
    from pruners.attention_afbp import AttentionAwareAFBPPruner
    from pruners.l1_norm import L1NormPruner
    from pruners.snip import SNIPStructuredPruner
    from pruners.taylor import TaylorPruner
    from pruners.global_score_baselines import GlobalL1NormPruner,GlobalSNIPPruner
    from pruners.matched_global_afbp import MatchedFlopGlobalAttentionAwareAFBPPruner
    return {'afbp':AFBPPruner,'attention_afbp':AttentionAwareAFBPPruner,'l1norm':L1NormPruner,
            'snip':SNIPStructuredPruner,'taylor':TaylorPruner,'global_l1norm':GlobalL1NormPruner,
            'global_snip':GlobalSNIPPruner}.get(method,MatchedFlopGlobalAttentionAwareAFBPPruner)


def train_one(cfg,item):
    progress(stage='checking_source',detail='Checking dense checkpoint and run identity',fraction=.005)
    run=item['run'];out=directory(cfg,run);out.mkdir(parents=True,exist_ok=True)
    source=Path(source_checkpoints(cfg)[run['seed']])
    identity=dict(run=run,starting_checkpoint=dict(path=str(source),sha256=r.file_hash(source)),
                  code={str(p.relative_to(HERE)):r.file_hash(p) for p in r.source_files()},
                  environment=r.stable_environment(r.environment(cfg)),machine_config=cfg)
    with exclusive_lock(out/'run.lock'):
        config_path=out/'configuration.json'
        if config_path.exists():
            old=json.loads(config_path.read_text())
            if old['identity']!=identity: raise ValueError(f'Source/configuration changed: preserve {out} and use a new extension output directory')
        if (out/'complete.json').exists(): return
        progress(stage='loading_data',detail='Loading and checking training/development feature cache',fraction=.01)
        _,ds,inputs=r.load_inputs(cfg)
        if config_path.exists() and old['inputs']!=inputs: raise ValueError('Training inputs changed')
        r.write_json(config_path,dict(identity=identity,run=run,inputs=inputs,code=identity['code'],hash=digest(identity)))
        r.write_json(out/'starting_checkpoint.json',identity['starting_checkpoint'])
        state=None;timing={}
        if (out/'stage_timing.json').exists():timing=json.loads((out/'stage_timing.json').read_text())
        if (out/'resume.pt').exists():
            state=r.torch.load(out/'resume.pt',map_location='cpu',weights_only=False)
            model=state['model'].to(r.Config.DEVICE)
            r.save_torch(out/'selected.pth',state['selected'])
            (out/'selected_dev_predictions.csv').write_text(state['selected_dev_csv'])
        elif (out/'prepared.pt').exists():
            prepared=r.torch.load(out/'prepared.pt',map_location='cpu',weights_only=False)
            model=prepared['model'].to(r.Config.DEVICE);r.restore_rng(prepared['rng'])
        else:
            model=r.load_dense(source)
            if run['kind']=='prune':
                progress(stage='calibration',detail='Building the recorded calibration batches',fraction=.02)
                tick=time.perf_counter()
                # Original zero-worker seeded stream. Size comparisons are nested prefixes.
                if run['calibration_composition']=='natural':
                    batches,meta=r.sample_calibration(ds[0],dict(run,calibration_size=1280))
                    n=run['calibration_size'];batches=batches[:n//32];meta['utterances']=meta['utterances'][:n]
                    meta['class_counts']={str(c):sum(x['label']==c for x in meta['utterances']) for c in (0,1)}
                else:batches,meta=r.sample_calibration(ds[0],run)
                meta.update(calibration_size=run['calibration_size'],seed=run['seed'],
                            historical_provenance_verified=False,study='five_seed_extension_v1')
                r.write_json(out/'calibration.json',meta)
                timing['calibration_selection_seconds']=time.perf_counter()-tick
                C=r.Config
                C.W_FREQ=run['gradient_weight'];C.W_VAR=run['variance_weight']
                C.REVISION_UNIFORM_MOMENTS=run['moment_weights']=='uniform'
                C.GLOBAL_MIN_LAYER_KEEP_FRACTION=run['retention_fraction']
                C.GLOBAL_MIN_LAYER_KEEP_CHANNELS=8;C.TARGET_SPARSITY=.4
                C.GLOBAL_TARGET_FLOP_REDUCTION=run['target_reduction'];C.GLOBAL_FLOP_TOLERANCE=run['tolerance']
                C.CALIB_BATCHES=len(batches)
                convs=r.models.get_afbp_target_convs(model)
                names={m:n for n,m in model.named_modules()};original={names[m]:m.out_channels for m in convs}
                p=pruner(run['method'])(C,convs)
                progress(stage='pruning',detail='Scoring channels and applying structural pruning',fraction=.04)
                r.sync();tick=time.perf_counter()
                model=p.prune(model,batches,r.torch.zeros(1,1,64,64))
                r.sync();timing['scoring_and_structural_pruning_seconds']=time.perf_counter()-tick
                retained_modules=dict(model.named_modules())
                r.write_json(out/'pruning.json',dict(description=p.describe(),original_widths=original,
                             retained_widths={name:retained_modules[name].out_channels for name in original}))
                del batches,p
            r.save_torch(out/'prepared.pt',dict(model=model,rng=r.rng_state()))
            r.write_json(out/'stage_timing.json',timing)
        progress(stage='fine_tuning',detail='Starting or resuming fine-tuning',fraction=.06)
        if WORK_PROGRESS:
            with WORK_PROGRESS.observe_forward(r,'fine_tuning',epochs=run['epochs'],
                    initial_epoch=state['epoch'] if state else 0,train_batches=(len(ds[0])+31)//32,
                    dev_batches=(len(ds[1])+31)//32,before=.06,span=.88):
                result=r.train(model,*ds,cfg,run,out,state)
        else:result=r.train(model,*ds,cfg,run,out,state)
        progress(stage='saving_checkpoint',detail='Saving selected model and training completion record',fraction=.95)
        r.write_json(out/'complete.json',dict(result,run_id=run['id'],stage_timing=timing,
                     checkpoint_sha256=r.file_hash(out/'selected_full_model.pt'),
                     timing_note='Concurrent jobs may contend; these are execution costs, not isolated benchmark measurements'))
        del model,ds,state
        gc.collect();r.torch.cuda.empty_cache()


def validate(cfg,p,training_only=False):
    import evaluate as ev
    r.imports(cfg);r.smoke(cfg)
    for seed,path in source_checkpoints(cfg).items():
        model=r.load_dense(path);del model
        print(f'Dense seed {seed}: verified compatible',flush=True)
    # Check historical metadata and every reused checkpoint, rather than trusting filenames.
    seen=set()
    for item in p['items']:
        if training_only: continue
        if not item['source']:continue
        e=entry(cfg,item)
        if e['checkpoint'] in seen:continue
        model=ev.load_model(e)
        with r.torch.inference_mode():
            logits=model.forward_utterances(r.torch.zeros(2,1,64,64,device=r.Config.DEVICE),
                         r.torch.tensor([0,1],device=r.Config.DEVICE),2,64)
        if tuple(logits.shape)!=(2,1) or not r.torch.isfinite(logits).all():raise ValueError(e['checkpoint'])
        if item['run']['group'] in EXTRA and item['run']['seed'] in (42,123,2024):
            meta=json.loads(Path(e['checkpoint']).with_name('metrics.json').read_text())
            exp=meta.get('experiment',{})
            if exp and (exp.get('segment_aggregation','attention')!='attention' or exp.get('utterance_mode','full')!='full'):
                raise ValueError('Historical protocol is not full-utterance attention')
            # Fixed controls should retain the original identical structural compute.
            if item['run']['group'] in EXTRA[:5]:
                actual=sum(x.numel() for x in model.parameters())
                if actual!=meta['complexity']['params']:raise ValueError('Historical model/metric parameter count mismatch')
        seen.add(e['checkpoint']);del model;r.torch.cuda.empty_cache()
    _,ds,provenance=r.load_inputs(cfg)
    reuse_checks=[]
    dense_sources=source_checkpoints(cfg)
    for item in p['items']:
        source=item['source']
        if not source or not source.get('configuration') or item['run']['kind']=='dense':continue
        saved=json.loads(Path(source['configuration']).read_text())
        for name,value in provenance.items():
            if saved['inputs'][name]['sha256']!=value['sha256']:raise ValueError('Reused training data differs')
        code={k.replace('\\','/'):v for k,v in saved['code'].items()}
        if any(code.get(str(path.relative_to(HERE)).replace('\\','/'))!=r.file_hash(path)
               for path in (HERE/'authoritative').rglob('*.py')):
            raise ValueError('Reused authoritative source differs')
        actual_source=json.loads((Path(source['directory'])/'starting_checkpoint.json').read_text())
        if actual_source['sha256']!=r.file_hash(dense_sources[item['run']['seed']]):
            raise ValueError('Reused run started from a different dense checkpoint')
        if item['run']['kind']=='prune':
            _,replay=r.sample_calibration(ds[0],item['run'])
            recorded=json.loads((Path(source['directory'])/'calibration.json').read_text())
            if replay['utterances']!=recorded['utterances']:
                raise ValueError('Recorded calibration inputs differ; cannot reuse this controlled reference')
        reuse_checks.append(item['run']['id'])
    del ds
    ev.protocol(cfg)
    cache=cfg['evaluation'].get('feature_cache') or cfg['paths']['feature_cache']
    rows,_=ev.protocol(cfg)
    entry0=dict(profile='full_attention',preprocessing={},feature_cache=cache)
    ds,_=ev.dataset(entry0,rows);del ds
    r.write_json(Path(cfg['five_seed_output'])/'validation.json',dict(plan=p,inputs=provenance,
                 configuration=cfg,training_only=training_only,
                 verified_reused_training_references=reuse_checks,
                 source_hashes={str(x.relative_to(HERE)):r.file_hash(x) for x in r.source_files()},
                 environment=r.stable_environment(r.environment(cfg))))
    print('Validation passed; no training performed.')


def subprocess_job(cfg,item,mode,after_eval,queue=None):
    if CANCEL.is_set():raise RuntimeError('Queue cancelled before starting job')
    root=Path(cfg['five_seed_output'])/'jobs';root.mkdir(parents=True,exist_ok=True)
    job=root/(item['run']['id']+'.json');r.write_json(job,item)
    log=root/(item['run']['id']+'.log')
    args=[sys.executable,str(HERE/'five_seed.py'),'worker','--config',cfg['five_seed_config_path'],
          '--job',str(job),'--mode',mode]
    if queue:
        queue.mark(item['run']['id'],'running',stage='starting',detail='Starting isolated worker')
        args+=['--progress-path',str(queue.path(item['run']['id']))]
    if after_eval:args+=['--evaluate-after']
    env=dict(os.environ,OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    with log.open('a',encoding='utf-8') as f:
        child=subprocess.Popen(args,stdout=f,stderr=subprocess.STDOUT,env=env,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            while child.poll() is None:
                if CANCEL.is_set():raise KeyboardInterrupt
                try:child.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
            code=child.returncode
        except BaseException:
            child.terminate();child.wait();raise
    if code:raise RuntimeError(f'{item["run"]["id"]} failed; see {log}')
    return item['run']['id']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['plan','validate','launch','evaluate','worker'])
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--scope',choices=['main','agreed','all'],default='main')
    parser.add_argument('--parallel-runs',type=int,default=2)
    parser.add_argument('--evaluate-after',action='store_true')
    parser.add_argument('--training-only',action='store_true',help='Validate dense dependencies and data; defer loading historical pruned checkpoints until evaluation')
    parser.add_argument('--runs',nargs='+')
    parser.add_argument('--job',type=Path)
    parser.add_argument('--mode',choices=['train','evaluate'])
    parser.add_argument('--progress-path',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.parallel_runs<1:parser.error('parallel-runs must be positive')
    cfg=cfg_for(args.config)
    if args.command=='worker':
        global WORK_PROGRESS
        item=json.loads(args.job.read_text())
        WORK_PROGRESS=JobProgress(args.progress_path,item['run']['id'])
        try:
            progress(stage='initializing',detail='Loading PyTorch and configuring the GPU')
            r.imports(cfg)
            if args.mode=='train':train_one(cfg,item)
            if args.mode=='evaluate' or args.evaluate_after:evaluate_one(cfg,item)
            progress(stage='complete',status='complete',detail='Job completed',fraction=1.)
        except BaseException as exc:
            progress(stage='failed',status='failed',detail=str(exc),error=str(exc))
            raise
        return
    p=inventory(cfg,args.scope)
    if args.runs:
        if set(args.runs)-{x['run']['id'] for x in p['items']}:parser.error('Unknown run IDs')
        p['items']=[x for x in p['items'] if x['run']['id'] in args.runs]
    if args.command=='plan':
        for x in p['items']:print(f'{x["action"]:16} {x["run"]["id"]}')
        print(f'Targets={len(p["items"])}; remaining new fine-tuning runs={sum(x["action"]=="train" for x in p["items"])}')
        r.write_json(Path(cfg['five_seed_output'])/f'plan_{args.scope}.json',p);return
    if args.command=='validate':validate(cfg,p,args.training_only);return
    proof=Path(cfg['five_seed_output'])/'validation.json'
    if not proof.exists():raise RuntimeError('Run validate --scope all before launching')
    previous=json.loads(proof.read_text())
    if previous['configuration']!=cfg:raise RuntimeError('Machine configuration changed after validation; validate again')
    current={str(x.relative_to(HERE)):r.file_hash(x) for x in r.source_files()}
    if previous['source_hashes']!=current:raise RuntimeError('Code changed after validation; validate again')
    todo=[x for x in p['items'] if x['action']=='train'] if args.command=='launch' else p['items']
    if not todo:print('No pending training jobs. Use evaluate for clean scores.');return
    mode='train' if args.command=='launch' else 'evaluate'
    if args.command=='evaluate' and previous.get('training_only'):
        raise RuntimeError('Run validate without --training-only before evaluating all historical references')
    import psutil
    cache_bytes=Path(cfg['paths']['feature_cache']).stat().st_size
    eval_bytes=Path(cfg['evaluation'].get('feature_cache') or cfg['paths']['feature_cache']).stat().st_size
    needed=args.parallel_runs*(max(cache_bytes,eval_bytes)*1.4+2*1024**3)
    if psutil.virtual_memory().available<needed:
        raise RuntimeError('Insufficient available RAM for requested independent cache loaders; reduce --parallel-runs')
    failures=[]
    # Independent processes isolate global configuration, RNG, models and optimizers.
    with exclusive_lock(Path(cfg['five_seed_output'])/'queue.lock'):
        with QueueProgress(cfg['five_seed_output'],mode,[x['run']['id'] for x in todo],args.parallel_runs,
                           6300 if mode=='train' else 240) as queue:
            print(f'Progress log: {Path(cfg["five_seed_output"])/"progress.log"}',flush=True)
            with ThreadPoolExecutor(max_workers=args.parallel_runs) as pool:
                futures={pool.submit(subprocess_job,cfg,x,mode,args.evaluate_after,queue):x for x in todo}
                try:
                    for future in as_completed(futures):
                        identifier=futures[future]['run']['id']
                        try:
                            print('COMPLETE '+future.result(),flush=True)
                            queue.mark(identifier,'complete',detail='Completed successfully')
                        except Exception as exc:
                            queue.mark(identifier,'failed',error=str(exc),detail=str(exc))
                            failures.append(dict(id=identifier,error=str(exc)))
                            print(str(exc),flush=True)
                except BaseException:
                    CANCEL.set()
                    for f,x in futures.items():
                        f.cancel()
                        queue.mark(x['run']['id'],'cancelled',detail='Queue interrupted')
                    raise
    r.write_json(Path(cfg['five_seed_output'])/f'{mode}_queue_failures.json',failures)
    if failures:raise SystemExit(1)


if __name__=='__main__':main()
