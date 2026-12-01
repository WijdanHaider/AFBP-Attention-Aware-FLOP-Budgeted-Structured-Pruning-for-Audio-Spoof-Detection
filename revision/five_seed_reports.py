"""Fixed codec protocol and strictly sequential deployment for five-seed models."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

import five_seed as n5
from finish_core import read_json,write_json,sha,digest,protocol,Scores,CONDITIONS,table
from locking import exclusive_lock


class Budget:
    # The operator controls the training/evaluation window. Never reset an old study deadline.
    def check(self,*args,**kwargs): pass
    def remaining(self):return float('inf')


def settings(base,finish_path):
    import reviewer_finish
    cfg=reviewer_finish.load_config(finish_path)
    old=Path(cfg['output_root'])
    frozen=read_json(old/'execution_config.json')
    # Keep the exact completed subset, waveform provenance and preprocessing cache.
    for relative,expected in frozen['source_hashes'].items():
        path=n5.HERE/relative
        if not path.is_file() or sha(path)!=expected:
            raise ValueError(f'Original evaluation source changed: {relative}; reconcile provenance before reuse')
    cfg=dict(frozen,base=base,output_root=str(Path(base['five_seed_output'])/'deployment_and_codecs'))
    cfg['five_seed_previous_reports']=str(old)
    cfg['five_seed_previous_execution_sha256']=sha(old/'execution_config.json')
    for path,expected in cfg['feature_cache_hashes'].items():
        if sha(path)!=expected:raise ValueError('Feature cache changed')
    out=Path(cfg['output_root']);out.mkdir(parents=True,exist_ok=True)
    identity=digest(cfg)
    lock=out/'configuration.json'
    if lock.exists() and read_json(lock)['identity']!=identity:
        raise ValueError('Five-seed reporting configuration changed; preserve its results before changing settings')
    write_json(lock,dict(identity=identity,configuration=cfg))
    return cfg


def report_entry(base,item):
    e=n5.entry(base,item)
    if not Path(e['checkpoint']).is_file():raise FileNotFoundError(e['checkpoint'])
    return dict(e,checkpoint_sha256=sha(e['checkpoint']),available=True)


def worker(cfg,task):
    from finish_models import initialize,score_job
    e=task['entry']
    old=Path(cfg['five_seed_previous_reports'])
    if task['mode']=='benchmark':
        import finish_benchmark
        from finish_benchmark import benchmark
        directory=Path(cfg['output_root'])/'benchmarks'/f'{e["id"]}_{task["device"].replace(":","_")}'
        done=directory/'report.json'
        if done.exists():
            previous=read_json(done)
            if previous['checkpoint_sha256']!=e['checkpoint_sha256']:raise ValueError('Benchmark checkpoint changed')
            return
        rows=read_json(old/'manifests/benchmark_sample.json')['rows']
        original=finish_benchmark.table
        def observed_table(path,values):
            result=original(path,values)
            count=min(len(rows),len(values)//(2*cfg['benchmark_repetitions']))
            if n5.WORK_PROGRESS:n5.WORK_PROGRESS.update(stage='benchmark_'+task['device'],
                fraction=count/max(1,len(rows)),detail=f'{task["device"]}: utterance {count}/{len(rows)}')
            return result
        finish_benchmark.table=observed_table
        n5.progress(stage='benchmark_initialization',detail=f'Loading model and warming up on {task["device"]}')
        try:benchmark(cfg,e,rows,read_json(old/'manifests/lengths.json'),task['device'],Budget())
        finally:finish_benchmark.table=original
    else:
        from five_seed_artifacts import install_artifact_locks
        install_artifact_locks()
        initialize(cfg)
        rows=read_json(old/'manifests/subset.json')['rows']
        _,h=protocol(cfg['base']['paths']['dataset_root'])
        if h!=cfg['protocol_hashes']['eval']:raise ValueError('Evaluation protocol changed')
        # Separate database per model avoids cross-process SQLite writer contention.
        store=Scores(Path(cfg['output_root'])/'progress'/f'{e["id"]}.sqlite')
        try:
            for index,condition in enumerate(CONDITIONS):
                n5.progress(stage='codec_'+condition,detail=f'Codec condition {index+1}/{len(CONDITIONS)}: {condition}',fraction=index/len(CONDITIONS))
                current=len(store.get(e['id']+'__codec_subset__'+condition))
                from finish_models import initialize
                runner=initialize(cfg)
                with n5.WORK_PROGRESS.observe_forward(runner,'evaluation',utterances=len(rows),
                            initial_utterances=current,before=index/len(CONDITIONS),span=1/len(CONDITIONS),
                            stage='codec_'+condition,label=condition):
                    score_job(cfg,e,rows,h,condition,'codec_subset',store,Budget())
                n5.progress(stage='codec_'+condition,detail=f'{condition} completed',fraction=(index+1)/len(CONDITIONS))
        finally:store.db.close()


def child(cfg,task,queue):
    if n5.CANCEL.is_set():raise RuntimeError('Queue cancelled before starting job')
    out=Path(cfg['output_root'])/'jobs';out.mkdir(parents=True,exist_ok=True)
    name=task['entry']['id']+'_'+task['mode']+'_'+task.get('device','cuda').replace(':','_')
    queue.mark(name,'running',stage='starting',detail='Starting isolated worker')
    path=out/f'{name}.json';write_json(path,dict(configuration=cfg,task=task))
    with (out/f'{name}.log').open('a',encoding='utf-8') as f:
        p=subprocess.Popen([sys.executable,str(n5.HERE/'five_seed_reports.py'),'worker','--job',str(path),
                           '--progress-path',str(queue.path(name))],
                           stdout=f,stderr=subprocess.STDOUT,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            while p.poll() is None:
                if n5.CANCEL.is_set():raise KeyboardInterrupt
                try:p.wait(timeout=1)
                except subprocess.TimeoutExpired:pass
            code=p.returncode
        except BaseException:p.terminate();p.wait();raise
    if code:raise RuntimeError(f'{name} failed: {out/name}.log')
    return name


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['codec','benchmark','worker'])
    parser.add_argument('--config',type=Path)
    parser.add_argument('--finish-config',type=Path)
    parser.add_argument('--scope',choices=['main','agreed','all'],default='main')
    parser.add_argument('--parallel-evals',type=int,default=2)
    parser.add_argument('--runs',nargs='+')
    parser.add_argument('--job',type=Path)
    parser.add_argument('--progress-path',type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.command=='worker':
        job=read_json(args.job);task=job['task']
        name=task['entry']['id']+'_'+task['mode']+'_'+task.get('device','cuda').replace(':','_')
        n5.WORK_PROGRESS=n5.JobProgress(args.progress_path,name)
        try:
            worker(job['configuration'],task)
            n5.progress(stage='complete',status='complete',fraction=1.,detail='Job completed')
        except BaseException as exc:
            n5.progress(stage='failed',status='failed',error=str(exc),detail=str(exc))
            raise
        return
    if not args.config or not args.finish_config:parser.error('--config and --finish-config required')
    if args.parallel_evals<1:parser.error('parallel-evals must be positive')
    base=n5.cfg_for(args.config);cfg=settings(base,args.finish_config)
    if args.command=='benchmark':
        import os
        import psutil
        scripts={'run.py','five_seed.py','parallel_runner.py','reviewer_finish.py','evaluate.py',
                 'rerun_benchmarks.py','five_seed_reports.py'}
        others=[]
        for process in psutil.process_iter(['pid','cmdline']):
            try:
                if process.pid==os.getpid():continue
                args0=process.info['cmdline'] or []
                if scripts.intersection(Path(x).name.lower() for x in args0):others.append(process.pid)
            except psutil.Error:continue
        if others:raise RuntimeError(f'Other experiment processes are running: {others}. Finish them before benchmarking.')
    items=n5.inventory(base,args.scope)['items']
    if args.runs:
        if set(args.runs)-{x['run']['id'] for x in items}:parser.error('Unknown run IDs')
        items=[x for x in items if x['run']['id'] in args.runs]
    tasks=[]
    for item in items:
        e=report_entry(base,item)
        if args.command=='benchmark':
            for device in ('cpu',base['runtime']['device']):
                tasks.append(dict(mode='benchmark',entry=e,device=device))
        else:tasks.append(dict(mode='codec',entry=e))
    # One shared queue lock also prevents this queue overlapping the training queue.
    with exclusive_lock(Path(base['five_seed_output'])/'queue.lock'):
        failures=[]
        workers=1 if args.command=='benchmark' else args.parallel_evals
        def identifier(t):return t['entry']['id']+'_'+t['mode']+'_'+t.get('device','cuda').replace(':','_')
        with n5.QueueProgress(base['five_seed_output'],args.command,[identifier(t) for t in tasks],workers,
                              50 if args.command=='benchmark' else 900) as queue:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures={pool.submit(child,cfg,t,queue):t for t in tasks}
                try:
                    for future in as_completed(futures):
                        name=identifier(futures[future])
                        try:
                            print('COMPLETE '+future.result(),flush=True)
                            queue.mark(name,'complete',detail='Completed successfully')
                        except Exception as exc:
                            queue.mark(name,'failed',error=str(exc),detail=str(exc))
                            failures.append(str(exc));print(exc,flush=True)
                except BaseException:
                    n5.CANCEL.set()
                    for f,t in futures.items():
                        f.cancel();queue.mark(identifier(t),'cancelled',detail='Queue interrupted')
                    raise
        write_json(Path(cfg['output_root'])/f'{args.command}_failures.json',failures)
        if failures:raise SystemExit(1)


if __name__=='__main__':main()
