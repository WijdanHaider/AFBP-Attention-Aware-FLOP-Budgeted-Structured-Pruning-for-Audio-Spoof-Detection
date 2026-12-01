"""Parallel evaluation extension; original validated numerical source is unchanged."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
import os
from pathlib import Path
import sqlite3
import signal
import subprocess
import sys
import time
import threading

import reviewer_finish as original
from finish_core import (Budget,BudgetStop,CONDITIONS,digest,read_json,write_json,sha,protocol,subset,table)
from locking import exclusive_lock

HERE=Path(__file__).resolve().parent
CANCEL=threading.Event()


def extension_hashes():
    return {n:sha(HERE/n) for n in ('parallel_runner.py','parallel_workers.py','parallel_schedule.py')}


def verify_extension_version(cfg,recorded):
    current=extension_hashes()
    if recorded==current: return
    manifest=HERE/'parallel_hotfix_compat.json'
    if not manifest.is_file(): raise ValueError('Parallel extension differs from its pilot')
    approved=read_json(manifest)
    if recorded not in approved['approved_from'] or current!=approved['approved_to']:
        raise ValueError('Unrecognized extension change; refusing to reuse a pilot with arbitrary source changes')
    write_json(Path(cfg['output_root'])/'parallel_execution_history'/f'startup_hotfix_{time.time_ns()}.json',
        dict(previous_pilot_hashes=recorded,current_hashes=current,compatibility_manifest_sha256=sha(manifest),
             reason=approved['reason'],subset_and_original_deadline_preserved=True))


def frozen_config(path):
    current=original.load_config(path)
    frozen=read_json(Path(current['output_root'])/'execution_config.json')
    derived={'protocol_hashes','feature_cache_hashes','ffmpeg_provenance','audio_inventory_hash','environment_hash'}
    if digest({k:v for k,v in frozen.items() if k not in derived})!=digest(current):
        raise ValueError('Original validated config/source changed. Copy only the parallel extension files, not replacements of finish_*.py.')
    return frozen


def check_no_old_workers(cfg):
    import psutil
    found=[]
    for process in psutil.process_iter(['pid','cmdline']):
        try:
            args=process.info.get('cmdline') or []
            if process.info['pid']==os.getpid() or 'worker' not in args or '--config' not in args: continue
            scripts=[Path(a).name.lower() for a in args]
            if not {'reviewer_finish.py','parallel_runner.py'}.intersection(scripts): continue
            path=Path(args[args.index('--config')+1]).resolve()
            if path==Path(cfg['config_path']).resolve(): found.append(process.info['pid'])
        except (psutil.Error,ValueError,IndexError): continue
    if found:
        raise RuntimeError(f'Existing experiment worker PIDs {found}; let them finish or stop the old queue/workers before switching runners')


def run_task(cfg,task,budget):
    import psutil
    if CANCEL.is_set(): raise BudgetStop('Queue interrupted; no new subprocess launched')
    reserve=0 if task['kind']=='analysis' else cfg['analysis_reserve_seconds']
    output=Path(cfg['output_root'])
    job=output/'parallel_jobs'/f'{task["id"]}.json'
    write_json(job,task)
    log=output/'logs'/f'{task["id"]}.log'
    log.parent.mkdir(exist_ok=True)
    with log.open('a',encoding='utf-8') as handle:
        process=subprocess.Popen([sys.executable,str(HERE/'parallel_runner.py'),'worker','--config',cfg['config_path'],
                                  '--job',str(job)],stdout=handle,stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        local_deadline=time.monotonic()+task.get('max_seconds',max(1,budget.remaining()-reserve))
        try:
            while process.poll() is None:
                if CANCEL.is_set(): raise KeyboardInterrupt
                if budget.remaining()<=reserve or time.monotonic()>=local_deadline:
                    raise subprocess.TimeoutExpired(process.args,0)
                try: process.wait(timeout=.5)
                except subprocess.TimeoutExpired: pass
            code=process.returncode
            if code:
                lines=log.read_text(encoding='utf-8',errors='replace').strip().splitlines()
                detail=lines[-1] if lines else 'No worker traceback was written'
                raise RuntimeError(f'{task["id"]} failed ({code}): {detail}; inspect {log}')
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            try:
                for child in psutil.Process(process.pid).children(recursive=True): child.kill()
            except psutil.Error: pass
            process.kill(); process.wait()
            raise BudgetStop('Parallel worker/children stopped; committed scores and artifact locks are safe to resume')


def available_gpu_slots(cfg,requested,prep_workers):
    import psutil
    # Each independent clean/dev process may load a complete pickle cache.
    sizes=[Path(p).stat().st_size for p in cfg['feature_cache_hashes']]
    per_worker=max(sizes,default=0)*1.4+2*1024**3
    available=psutil.virtual_memory().available
    cpu_reserve=prep_workers*512*1024**2
    actual=requested
    while actual>1 and per_worker*actual+cpu_reserve>available: actual-=1
    return actual,dict(requested=requested,actual=actual,available_ram_bytes=available,
        estimated_ram_per_eval_process=per_worker,prep_ram_reserve_bytes=cpu_reserve,
        reason='Conservative RAM guard; each evaluator can load its own full cache')


def profile(cfg):
    from finish_models import initialize
    import evaluate
    initialize(cfg,'cpu')
    return evaluate.setup_profile(dict(profile='full_attention',preprocessing={}))


def parallel_pilot(cfg,prep_workers,parallel_evals,retune=False):
    output=Path(cfg['output_root'])
    first_pilot=not (output/'pilot.json').exists()
    if first_pilot: original.pilot(cfg)
    # Never reset the existing deadline or change the original frozen subset.
    budget=Budget(output/'budget.json',cfg['budget_hours'],cfg['analysis_reserve_seconds'])
    actual,guard=available_gpu_slots(cfg,parallel_evals,prep_workers)
    hashes=extension_hashes()
    path=output/'parallel_pilot.json'
    if path.exists():
        previous=read_json(path)
        verify_extension_version(cfg,previous['extension_hashes'])
        if retune:
            write_json(output/'parallel_execution_history'/f'prior_capacity_pilot_{time.time_ns()}.json',previous)
        elif previous['prep_workers']==prep_workers and previous['requested_parallel_evals']==parallel_evals:
            print('Existing parallel pilot retained; subset and deadline unchanged.'); return previous
        else:
            raise ValueError('Use tune to measure a new CPU worker count while preserving subset/deadline')
    budget.check(180)
    rows=[]
    with (output/'manifests/pilot_utterances.csv').open(newline='') as f:
        for r in csv.DictReader(f): rows.append(dict(id=r['id'],label=int(r['label']),attack=r['attack']))
    from finish_core import stratified_lengths
    all_eval_rows,_=protocol(cfg['base']['paths']['dataset_root'])
    lengths=read_json(output/'manifests/lengths.json')
    prep_rows=stratified_lengths(all_eval_rows,lengths,min(120,max(len(rows),prep_workers*8)))
    entries=original.add_aasist(cfg,read_json(output/'inventory.json'))
    p=profile(cfg)
    attempt=output/'parallel_pilot'/str(time.time_ns())
    attempt.mkdir(parents=True)
    pilot_cfg=dict(cfg,work_root=str(Path(cfg['work_root'])/'parallel_pilot'/attempt.name))
    # Store a distinct runtime config for this cold preparation pilot only;
    # original execution_config/source identity is never edited.
    prep_rates={}
    equivalence=[]
    for condition in CONDITIONS:
        task=dict(id='parallel_pilot_prepare_'+condition,kind='prepare',rows=prep_rows,condition=condition,
                  preprocessing=p,workers=prep_workers,report=str(attempt/f'prepare_{condition}.json'),
                  work_root_override=pilot_cfg['work_root'],max_seconds=900)
        budget.check(30)
        print(f'Parallel pilot: {condition}, {prep_workers} CPU workers',flush=True)
        run_task(cfg,task,budget)
        report=read_json(task['report'])
        init=max(report['initialization_seconds_by_pid'].values(),default=0)
        prep_rates[condition]=dict(wall_seconds=report['wall_seconds'],
            measured_seconds_per_utterance=report['seconds_per_utterance'],
            amortized_seconds_per_utterance=max(.001,(report['wall_seconds']-init)/len(prep_rows)),
            note='Subtracts observed library initialization only; process startup overhead remains conservative')
        from finish_audio import features,read_wave,transform,mel
        import numpy as np
        for row in (prep_rows[0],prep_rows[len(prep_rows)//2],prep_rows[-1]):
            prepared=features(pilot_cfg,row,condition,p,budget)
            sequential=mel(read_wave(transform(pilot_cfg,row,condition,budget)),p)
            difference=float(np.max(np.abs(prepared-sequential)))
            equal=bool(np.allclose(prepared,sequential,atol=1e-5,rtol=1e-6))
            equivalence.append(dict(id=row['id'],condition=condition,max_absolute_difference=difference,
                                    float32_feature_equivalent=equal,tolerance='atol=1e-5,rtol=1e-6'))
            if not equal: raise ValueError('Parallel-prepared features differ from sequential preprocessing beyond tolerance')
    # Test two dense checkpoints at the REAL evaluation batch size before
    # admitting two GPU processes; no EER/AUC or comparative scores are saved.
    candidates=[e for e in entries if e['family']=='dense' and e['group']=='historical_main' and e['available']]
    single={}; concurrent={}; gpu_error=None
    if actual>1 and len(candidates)>=2:
        try:
            for e in candidates[:2]:
                task=dict(id='parallel_pilot_gpu_single_'+e['id'],kind='gpu_timing',model=e,rows=rows,
                    condition='clean',repeats=20,report=str(attempt/f'single_{e["id"]}.json'),
                    work_root_override=pilot_cfg['work_root'],max_seconds=300)
                run_task(cfg,task,budget); single[e['id']]=read_json(task['report'])
            gate=attempt/'gpu_start.gate'
            tasks=[dict(id='parallel_pilot_gpu_pair_'+e['id'],kind='gpu_timing',model=e,rows=rows,condition='clean',
                repeats=20,report=str(attempt/f'pair_{e["id"]}.json'),gate=str(gate),
                work_root_override=pilot_cfg['work_root'],max_seconds=360)
                for e in candidates[:2]]
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(run_task,cfg,t,budget) for t in tasks]
                deadline=time.monotonic()+min(300,budget.remaining()-cfg['analysis_reserve_seconds'])
                try:
                    while not all(Path(t['report']).with_suffix('.ready.json').exists() for t in tasks):
                        for f in futures:
                            if f.done(): f.result()
                        if time.monotonic()>deadline: raise TimeoutError('GPU pair readiness timeout')
                        time.sleep(.1)
                finally:
                    # Release healthy peers even when one failed, so no peer
                    # remains stuck at the start barrier until the full deadline.
                    gate.write_text('start',encoding='utf-8')
                for f in futures: f.result()
            concurrent={e['id']:read_json(attempt/f'pair_{e["id"]}.json') for e in candidates[:2]}
        except Exception as exc:
            actual=1; gpu_error=str(exc)
            original.failure(cfg,'parallel_gpu_pilot',exc,'fallback_single_evaluator')
    else: actual=1
    measured_speedup=(sum(single[k]['wall_seconds'] for k in concurrent)/max(concurrent[k]['wall_seconds'] for k in concurrent)) if concurrent else None
    if measured_speedup is not None and measured_speedup<=1.05:
        actual=1
        gpu_error='Two evaluators did not show a >5% aggregate throughput gain; using one evaluator'
    slowdown=max([1.]+[concurrent[k]['wall_seconds']/single[k]['wall_seconds'] for k in concurrent]) if actual>1 else 1.
    sample_decision=dict(existing_subset_preserved=True)
    if first_pilot:
        # This command has just created the first pilot. There are still no
        # comparative codec scores. Finalize its size using measured parallel
        # throughput, preserving the provisional serial decision in history.
        prior=read_json(output/'pilot.json')
        from finish_models import dev_metadata_eligible
        throughput_gain=min(2.,measured_speedup) if actual>1 and measured_speedup else 1.
        def rate(e): return prior['rates'].get(e['id'],{}).get('gpu_seconds_per_utterance',prior['fallback_gpu_rate'])
        own=[e for e in entries if e['family']!='aasist' and e['available']]
        main=[e for e in own if e['group']=='historical_main']
        clean=sum(20 if e['id'] in prior['verified_clean_reuse_ids'] else rate(e)*71237+30 for e in own)
        dev=sum(20 if dev_metadata_eligible(cfg,e,cfg['protocol_hashes']['dev']) else rate(e)*24844+30 for e in own)
        estimates={n:cfg['estimate_safety_factor']*((clean+dev)/throughput_gain+
            n*sum(v['amortized_seconds_per_utterance'] for v in prep_rates.values())+
            n*len(CONDITIONS)*sum(rate(e) for e in main)/throughput_gain)+cfg['analysis_reserve_seconds'] for n in (6000,12000)}
        chosen=12000 if estimates[12000]<=budget.remaining() else 6000
        all_rows,_=protocol(cfg['base']['paths']['dataset_root'])
        selected=subset(all_rows,chosen,cfg['sampling_seed'])
        history=output/'parallel_execution_history'
        write_json(history/'provisional_serial_pilot.json',prior)
        write_json(history/'provisional_serial_subset.json',read_json(output/'manifests/subset.json'))
        lengths=read_json(output/'manifests/lengths.json')
        size=int(sum(lengths[r['id']] for r in selected['rows'])/16000*5*(64000+16000)*1.25)
        import shutil
        free=shutil.disk_usage(Path(cfg['work_root']).parent).free
        prior['plan'].update(subset_size=chosen,estimates_seconds=estimates,own_study_may_fit=estimates[chosen]<=budget.remaining(),
            estimated_work_bytes=size,available_disk_bytes=free,disk_sufficient=free>size,
            selection_basis='First pilot finalized using measured parallel throughput; no comparative codec metrics')
        write_json(output/'pilot.json',prior)
        write_json(output/'manifests/subset.json',selected)
        table(output/'manifests/subset.csv',selected['rows'])
        sample_decision=dict(existing_subset_preserved=False,first_pilot_finalized_before_results=True,
                             n=chosen,estimates_seconds=estimates,measured_gpu_gain_used=throughput_gain)
    report=dict(extension_hashes=hashes,prep_workers=prep_workers,requested_parallel_evals=parallel_evals,
        actual_parallel_evals=actual,ram_guard=guard,prep_rates=prep_rates,gpu_single=single,gpu_concurrent=concurrent,
        gpu_contention_multiplier=slowdown,gpu_error=gpu_error,subset_size=read_json(output/'manifests/subset.json')['n'],
        measured_gpu_aggregate_speedup=measured_speedup,feature_equivalence=equivalence,
        cpu_timing_utterances=len(prep_rows),gpu_timing_utterances=len(rows),
        sample_decision=sample_decision,
        original_deadline_utc_epoch=budget.state['deadline_utc_epoch'],no_accuracy_metrics=True,
        note='Existing subset/deadline/scores unchanged; no assumed linear GPU speedup')
    write_json(path,report)
    print(f'Parallel pilot complete: CPU workers={prep_workers}, evaluators={actual}, contention multiplier={slowdown:.2f}',flush=True)
    return report


def tasks_for(cfg,entries,pilot,parallel):
    from finish_models import dev_metadata_eligible
    output=Path(cfg['output_root'])
    n=read_json(output/'manifests/subset.json')['n']
    rates=pilot['rates']; fallback=pilot['fallback_gpu_rate']
    def rate(e): return rates.get(e['id'],{}).get('gpu_seconds_per_utterance',fallback)*parallel['gpu_contention_multiplier']
    own=[e for e in entries if e['family']!='aasist']
    clean=[]
    def scoring(e,split,condition,estimate,deps=None):
        return dict(id=f'{e["id"]}__{split}__{condition}',kind='score',resource='gpu',model=e,
                    split=split,condition=condition,estimate=estimate,dependencies=deps or [])
    for e in own:
        clean.append(scoring(e,'eval','clean',20 if e['id'] in pilot['verified_clean_reuse_ids'] else 71237*rate(e)+30))
    for e in own:
        clean.append(scoring(e,'dev','clean',20 if dev_metadata_eligible(cfg,e,cfg['protocol_hashes']['dev']) else 24844*rate(e)+30))
    codec=[]
    p=parallel['preprocessing']
    for condition in CONDITIONS:
        prep_id='prepare__'+condition
        codec.append(dict(id=prep_id,kind='prepare',resource='cpu',condition=condition,workers=parallel['prep_workers'],
            preprocessing=p,report=str(output/'preparation'/f'{condition}.json'),dependencies=[],
            estimate=n*parallel['prep_rates'][condition]['amortized_seconds_per_utterance']+30))
    for condition in CONDITIONS:
        for e in own:
            if e['group']=='historical_main':
                codec.append(scoring(e,'codec_subset',condition,n*rate(e)+30,['prepare__'+condition]))
    aasist=next(e for e in entries if e['family']=='aasist')
    native=[scoring(aasist,s,'clean',count*rate(aasist)+30) for s,count in [('eval',71237),('dev',24844)]]
    optional=[scoring(aasist,'codec_subset',c,n*rate(aasist)+30,['prepare__'+c]) for c in CONDITIONS]
    benchmarks=[]
    for e in sorted(entries,key=lambda e:0 if e['group']=='historical_main' else 1 if e['family']=='aasist' else 2):
        if not e.get('benchmark'): continue
        for device in ('cpu',cfg['base']['runtime']['device']):
            seconds=rates.get(e['id'],{}).get('cpu_seconds_per_utterance' if device=='cpu' else 'gpu_seconds_per_utterance',fallback*20)
            benchmarks.append(dict(id='benchmark_'+e['id']+'_'+device.replace(':','_'),kind='benchmark',model=e,
                device=device,estimate=120*cfg['benchmark_repetitions']*2*seconds+60))
    return [clean,codec,native],benchmarks,optional


def launch(cfg,prep_workers,parallel_evals):
    import psutil
    from parallel_schedule import schedule
    output=Path(cfg['output_root'])
    budget=Budget(output/'budget.json',cfg['budget_hours'],cfg['analysis_reserve_seconds'])
    if not (output/'parallel_pilot.json').exists():
        raise ValueError('Run parallel_runner.py pilot with your worker settings first')
    pp=read_json(output/'parallel_pilot.json')
    verify_extension_version(cfg,pp['extension_hashes'])
    if prep_workers!=pp['prep_workers'] or parallel_evals>pp['requested_parallel_evals']:
        raise ValueError('Use the pilot CPU-worker count; GPU concurrency can be reduced but not increased without a new measured protocol')
    slots,guard=available_gpu_slots(cfg,min(parallel_evals,pp['actual_parallel_evals']),prep_workers)
    pp=dict(pp,preprocessing=profile(cfg))
    pilot=read_json(output/'pilot.json')
    if not pilot['plan']['disk_sufficient']: raise ValueError('Original pilot disk estimate did not fit')
    entries=original.add_aasist(cfg,read_json(output/'inventory.json'))
    for e in entries:
        if e['family']=='aasist' and (e['id'] not in pilot['rates'] or
            pilot['rates'][e['id']].get('vendor_provenance_sha256')!=e.get('vendor_provenance_sha256')):
            e['available']=False; e['unavailable_reason']='No matching original AASIST pilot'
    write_json(output/'inventory.json',entries)
    settings=dict(prep_workers=prep_workers,requested_parallel_evals=parallel_evals,actual_parallel_evals=slots,
        extension_hashes=extension_hashes(),ram_guard=guard,benchmark_parallelism=1,
        gpu_contention_multiplier=pp['gpu_contention_multiplier'],deadline=budget.state['deadline_utc_epoch'])
    write_json(output/'parallel_execution.json',settings)
    write_json(output/'parallel_execution_history'/f'{time.time_ns()}.json',settings)
    phases,benchmarks,optional=tasks_for(cfg,entries,pilot,pp)
    statepath=output/'queue_state.json'
    state=read_json(statepath) if statepath.exists() else {}
    def record(identifier,result):
        state[identifier]=result; write_json(statepath,state)
        if result['status']!='complete':
            original.failure(cfg,identifier,RuntimeError(result.get('error',str(result))),result['status'])
        print(f'{identifier}: {result["status"]}',flush=True)
        if result.get('error'): print('  '+result['error'],flush=True)
    def admission(task):
        if task.get('model') and not task['model']['available']:
            raise FileNotFoundError(task['model'].get('unavailable_reason',task['model']['checkpoint']))
        estimate=task['estimate']
        if task['kind']=='score' and (output/'progress.sqlite').exists():
            with sqlite3.connect(output/'progress.sqlite',timeout=120) as db:
                count=db.execute('SELECT count(*) FROM scores WHERE job=?',(task['id'],)).fetchone()[0]
            total=24844 if task['split']=='dev' else 71237 if task['split']=='eval' else read_json(output/'manifests/subset.json')['n']
            estimate*=max(.01,(total-count)/total)
        budget.check(estimate*cfg['estimate_safety_factor'])
    def submit(pool,task):
        print(f'Starting {task["id"]} [{task["resource"]}]; remaining {budget.remaining()/3600:.2f}h',flush=True)
        return pool.submit(run_task,cfg,task,budget)
    print(f'Parallel queue: {prep_workers} CPU preparation workers, {slots} evaluator processes; benchmarks exclusive.',flush=True)
    with ThreadPoolExecutor(max_workers=slots+1) as pool:
        for phase in phases:
            schedule(phase,lambda t:submit(pool,t),dict(cpu=1,gpu=slots),state,record,admission)
    # All CUDA evaluator and CPU-preparation processes have exited at this barrier.
    for task in benchmarks:
        if state.get(task['id'],{}).get('status')=='complete': continue
        try:
            if not task['model']['available']: raise FileNotFoundError(task['model']['checkpoint'])
            budget.check(task['estimate']*cfg['estimate_safety_factor'])
            run_task(cfg,task,budget)
            record(task['id'],dict(status='complete'))
        except BudgetStop as exc: record(task['id'],dict(status='omitted_budget',error=str(exc)))
        except Exception as exc: record(task['id'],dict(status='failed',error=str(exc)))
    with ThreadPoolExecutor(max_workers=slots) as pool:
        schedule(optional,lambda t:submit(pool,t),dict(cpu=1,gpu=slots),state,record,admission)
    try:
        budget.check(min(120,budget.remaining()/3),reserve=False)
        run_task(cfg,dict(id='final_analysis',kind='analysis'),budget)
    except Exception as exc: original.failure(cfg,'final_analysis',exc,'incomplete_reporting')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['pilot','tune','launch','resume','worker'])
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--prep-workers',type=int,default=4)
    parser.add_argument('--parallel-evals',type=int,choices=[1,2],default=2)
    parser.add_argument('--job',type=Path)
    args=parser.parse_args(argv)
    if not 1<=args.prep_workers<=16: parser.error('--prep-workers must be 1..16')
    cfg=frozen_config(args.config)
    if args.command=='worker':
        from parallel_workers import worker
        task=read_json(args.job)
        if task.get('work_root_override'): cfg=dict(cfg,work_root=task['work_root_override'])
        worker(cfg,task); return
    def interrupted(signum,frame):
        CANCEL.set()
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT,interrupted)
    output=Path(cfg['output_root'])
    with exclusive_lock(output/'finish.lock'),exclusive_lock(Path(cfg['base']['paths']['output_root'])/'queue.lock'):
        check_no_old_workers(cfg)
        original.recheck_inputs(cfg)
        if args.command in ('pilot','tune'): parallel_pilot(cfg,args.prep_workers,args.parallel_evals,retune=args.command=='tune')
        else: launch(cfg,args.prep_workers,args.parallel_evals)


if __name__=='__main__':
    try: main()
    except Exception as exc:
        if '--config' in sys.argv:
            try: original.failure(frozen_config(Path(sys.argv[sys.argv.index('--config')+1])),'parallel_command',exc)
            except Exception: pass
        raise
