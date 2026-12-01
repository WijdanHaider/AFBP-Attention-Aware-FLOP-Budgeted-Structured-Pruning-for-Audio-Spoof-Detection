"""Process-safe preparation and score storage; numerical routines stay unchanged."""
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from contextlib import contextmanager
import multiprocessing
import os
from pathlib import Path
import sqlite3
import time

from finish_core import Budget, Scores, digest, read_json, write_json
from locking import exclusive_lock


class ConcurrentScores(Scores):
    def __init__(self,path):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        with exclusive_lock(path.with_suffix('.init.lock'),wait_for_lock=True):
            self.db=sqlite3.connect(path,timeout=120)
            self.db.execute('PRAGMA busy_timeout=120000')
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute('CREATE TABLE IF NOT EXISTS jobs (job TEXT PRIMARY KEY, identity TEXT NOT NULL)')
            self.db.execute('CREATE TABLE IF NOT EXISTS scores (job TEXT, id TEXT, label INTEGER, score REAL, PRIMARY KEY(job,id))')


def install_artifact_locks():
    import finish_audio as audio
    if getattr(audio,'_parallel_locks_installed',False): return
    original_transform,original_features=audio.transform,audio.features
    @contextmanager
    def lock(cfg,kind,row,condition,profile='waveform'):
        root=Path(cfg['work_root'])/'parallel_locks'/kind/profile/condition
        root.mkdir(parents=True,exist_ok=True)
        with exclusive_lock(root/f'{row["id"]}.lock',wait_for_lock=True): yield
    def transformed(cfg,row,condition,budget=None):
        if condition=='clean': return original_transform(cfg,row,condition,budget)
        with lock(cfg,'waveforms',row,condition):
            return original_transform(cfg,row,condition,budget)
    def featured(cfg,row,condition,preprocessing,budget=None):
        with lock(cfg,'features',row,condition,digest(preprocessing)[:16]):
            return original_features(cfg,row,condition,preprocessing,budget)
    audio.transform,audio.features=transformed,featured
    audio._parallel_locks_installed=True


def prep_initializer(cfg,preprocessing):
    global PREP
    # Bound native library pools in each CPU preparation process. This does
    # not alter detector batch size, precision, preprocessing or encoder flags.
    os.environ['OMP_NUM_THREADS']='1'
    os.environ['MKL_NUM_THREADS']='1'
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['NUMBA_NUM_THREADS']='1'
    tick=time.perf_counter()
    install_artifact_locks()
    from finish_audio import mel
    import numpy as np
    mel(np.zeros(16000,dtype=np.float64),preprocessing)
    budget=Budget(Path(cfg['output_root'])/'budget.json',cfg['budget_hours'],cfg['analysis_reserve_seconds'])
    PREP=(cfg,preprocessing,budget,time.perf_counter()-tick)


def prep_one(item):
    row,condition=item
    cfg,preprocessing,budget,init_seconds=PREP
    budget.check(reserve=False)
    tick=time.perf_counter()
    try:
        from finish_audio import features
        features(cfg,row,condition,preprocessing,budget)
        return dict(id=row['id'],ok=True,seconds=time.perf_counter()-tick,pid=os.getpid(),initialization_seconds=init_seconds)
    except Exception as exc:
        return dict(id=row['id'],ok=False,error_type=type(exc).__name__,error=str(exc),
                    seconds=time.perf_counter()-tick,pid=os.getpid(),initialization_seconds=init_seconds)


def prepare_rows(cfg,rows,condition,preprocessing,workers,report_path):
    budget=Budget(Path(cfg['output_root'])/'budget.json',cfg['budget_hours'],cfg['analysis_reserve_seconds'])
    identity=dict(rows=digest(rows),condition=condition,preprocessing=preprocessing,
                  audio_inventory=cfg['audio_inventory_hash'],ffmpeg=cfg['ffmpeg_provenance'])
    path=Path(report_path)
    if path.exists():
        previous=read_json(path)
        if previous['identity']!=identity: raise ValueError('Preparation manifest inputs changed')
        if previous.get('status')=='complete': return previous
    tick=time.perf_counter()
    failures=[]
    completed=0
    initialization={}
    iterator=iter(rows)
    pending={}
    def next_item(pool):
        try: row=next(iterator)
        except StopIteration: return False
        pending[pool.submit(prep_one,(row,condition))]=row
        return True
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                             initializer=prep_initializer,initargs=(cfg,preprocessing)) as pool:
        for _ in range(min(len(rows),2*workers)): next_item(pool)
        while pending:
            budget.check(reserve=False)
            done,_=wait(pending,timeout=1,return_when=FIRST_COMPLETED)
            for future in done:
                row=pending.pop(future)
                try: result=future.result()
                except Exception as exc: result=dict(id=row['id'],ok=False,error=str(exc))
                completed+=1
                if result.get('pid'): initialization[str(result['pid'])]=result['initialization_seconds']
                if not result['ok']: failures.append(result)
                next_item(pool)
            if done and (completed%128<len(done) or not pending):
                print(f'Preparation {condition}: {completed}/{len(rows)}; failures={len(failures)}',flush=True)
    seconds=time.perf_counter()-tick
    report=dict(identity=identity,status='complete' if not failures else 'failed',workers=workers,
        count=len(rows),completed=completed,failures=failures,wall_seconds=seconds,
        seconds_per_utterance=seconds/len(rows),initialization_seconds_by_pid=initialization,
        measurement='wall throughput includes process/library startup; no accuracy metrics')
    write_json(path,report)
    if failures: raise RuntimeError(f'{condition}: {len(failures)} preparation failures; fixed cohort is not reduced')
    return report


def gpu_timing(cfg,entry,rows,condition,repeats,report_path,gate=None):
    """Representative full evaluation batches; discard predictions, no metrics."""
    from finish_models import Adapter
    import psutil
    install_artifact_locks()
    from finish_audio import features,read_wave,transform
    adapter=Adapter(entry,cfg)
    try:
        n=cfg['aasist_batch_size'] if entry['family']=='aasist' else cfg['evaluation_batch_size']
        sample=(rows*((n+len(rows)-1)//len(rows)))[:n]
        batch=adapter.prepare(waves=[read_wave(transform(cfg,r,condition)) for r in sample]) if entry['family']=='aasist' else adapter.prepare(
            features=[features(cfg,r,condition,adapter.preprocessing) for r in sample])
        batch=adapter.transfer(batch)
        adapter.forward(batch); adapter.sync()
        if gate:
            write_json(Path(report_path).with_suffix('.ready.json'),dict(pid=os.getpid(),ready=True))
            budget=Budget(Path(cfg['output_root'])/'budget.json',cfg['budget_hours'],cfg['analysis_reserve_seconds'])
            while not Path(gate).exists():
                budget.check(reserve=False)
                time.sleep(.02)
        tick=time.perf_counter()
        for _ in range(repeats): adapter.forward(batch).detach().cpu()
        adapter.sync()
        report=dict(id=entry['id'],n=n,repetitions=repeats,wall_seconds=time.perf_counter()-tick,
                    gpu_peak_reserved_bytes=adapter.runner.torch.cuda.max_memory_reserved(),
                    rss_bytes=psutil.Process().memory_info().rss,no_accuracy_metrics=True)
        write_json(report_path,report)
        return report
    finally: adapter.close()


def worker(cfg,task):
    from finish_core import protocol
    from finish_models import score_job,initialize
    budget=Budget(Path(cfg['output_root'])/'budget.json',cfg['budget_hours'],cfg['analysis_reserve_seconds'])
    kind=task['kind']
    if kind=='analysis':
        from reviewer_finish import analyze_current
        return analyze_current(cfg,budget)
    if kind=='benchmark':
        from finish_benchmark import benchmark
        root=Path(cfg['output_root'])
        rows=read_json(root/'manifests/benchmark_sample.json')['rows']
        return benchmark(cfg,task['model'],rows,read_json(root/'manifests/lengths.json'),task['device'],budget)
    if kind=='prepare':
        rows=task.get('rows') or read_json(Path(cfg['output_root'])/'manifests/subset.json')['rows']
        return prepare_rows(cfg,rows,task['condition'],task['preprocessing'],task['workers'],task['report'])
    if kind=='gpu_timing':
        return gpu_timing(cfg,task['model'],task['rows'],task['condition'],task['repeats'],task['report'],task.get('gate'))
    install_artifact_locks()
    # Spawned processes import a fresh 'run' module. Initialize Config/engine
    # before score_job can call reuse_clean -> evaluate.setup_profile.
    initialize(cfg)
    split=task['split']
    rows,ph=protocol(cfg['base']['paths']['dataset_root'],'dev' if split=='dev' else 'eval')
    if split=='codec_subset': rows=read_json(Path(cfg['output_root'])/'manifests/subset.json')['rows']
    store=ConcurrentScores(Path(cfg['output_root'])/'progress.sqlite')
    try: return score_job(cfg,task['model'],rows,ph,task['condition'],split,store,budget)
    finally: store.close()
