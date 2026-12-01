"""Observational progress only: one file per worker, one queue log writer."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import threading
import time


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.writing')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def read(path):
    try:return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError,ValueError):return None


class JobProgress:
    def __init__(self,path,identifier):
        self.path=Path(path) if path else None
        self.last=0.
        self.state=dict(id=identifier,status='running',stage='starting',detail='Starting worker',
                        fraction=0.,started_unix=time.time(),updated_utc=stamp())
        self.update(force=True)

    def update(self,force=False,**values):
        self.state.update(values)
        self.state['updated_utc']=stamp()
        self.state['elapsed_seconds']=time.time()-self.state['started_unix']
        if self.path and (force or time.monotonic()-self.last>=3):
            try:atomic(self.path,self.state)
            except OSError:pass  # Display failures must never stop an experiment.
            self.last=time.monotonic()

    @contextmanager
    def observe_forward(self,runner,mode,**options):
        """Call the original forward unchanged; count completed forward batches."""
        original=runner.engine.forward_labeled_batch
        train_count=dev_count=0
        completed=options.get('initial_utterances',0)
        epoch=options.get('initial_epoch',0)
        phase=None
        epochs=options.get('epochs',25)
        train_batches=options.get('train_batches',1)
        dev_batches=options.get('dev_batches',1)
        total=options.get('utterances',1)
        before=options.get('before',0.)
        span=options.get('span',1.)
        def observed(model,*args,**kwargs):
            nonlocal train_count,dev_count,completed,epoch,phase
            result=original(model,*args,**kwargs)
            if mode=='fine_tuning':
                next_phase='training' if model.training else 'development'
                if next_phase!=phase:
                    if next_phase=='training':epoch+=1;train_count=0
                    else:dev_count=0
                    phase=next_phase
                if phase=='training':
                    train_count+=1;b=train_count;batches=train_batches
                    within=train_count/(train_batches+dev_batches)
                else:
                    dev_count+=1;b=dev_count;batches=dev_batches
                    within=(train_batches+dev_count)/(train_batches+dev_batches)
                fraction=before+span*min(1.,(epoch-1+within)/epochs)
                self.update(stage=phase,epoch=epoch,epochs=epochs,batch=b,batches=batches,
                            fraction=fraction,detail=f'Epoch {epoch}/{epochs}; {phase} batch {b}/{batches}')
            else:
                completed+=len(result[1])
                fraction=before+span*min(1.,completed/total)
                label=options.get('label','Evaluation')
                self.update(stage=options.get('stage','clean_evaluation'),utterances=completed,total_utterances=total,
                            fraction=fraction,detail=f'{label}: utterances {completed}/{total}')
            return result
        runner.engine.forward_labeled_batch=observed
        try:yield
        finally:runner.engine.forward_labeled_batch=original


class QueueProgress:
    def __init__(self,root,label,identifiers,workers,reference_seconds):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.label=label;self.workers=workers;self.reference=reference_seconds
        self.started=time.time();self.stop=threading.Event();self.lock=threading.RLock()
        self.run_id=f'{int(self.started)}_{label}'
        self.jobs_root=self.root/'progress_workers'/self.run_id
        self.jobs={i:dict(id=i,status='pending',stage='queued',fraction=0.,detail='Waiting for a worker') for i in identifiers}
        self.thread=None

    def path(self,identifier):return self.jobs_root/(identifier+'.json')

    def mark(self,identifier,status,**values):
        with self.lock:
            if status in ('complete','failed'):
                saved=read(self.path(identifier))
                if saved:self.jobs[identifier].update(saved)
            self.jobs[identifier].update(status=status,**values)
            self.jobs[identifier]['updated_utc']=stamp()
            if status in ('complete','failed','cancelled'):self.jobs[identifier]['fraction']=1.

    def snapshot(self,final=False):
        with self.lock:
            for identifier,job in self.jobs.items():
                if job['status']!='running':continue
                saved=read(self.path(identifier))
                if saved:job.update(saved)
            jobs=list(self.jobs.values())
            done=sum(j['status']=='complete' for j in jobs)
            failed=sum(j['status']=='failed' for j in jobs)
            cancelled=sum(j['status']=='cancelled' for j in jobs)
            active=[dict(j) for j in jobs if j['status']=='running']
            pending=sum(j['status']=='pending' for j in jobs)
            fraction=sum(float(j.get('fraction',0)) for j in jobs)/max(1,len(jobs))
            durations=[j['elapsed_seconds'] for j in jobs if j['status']=='complete' and j.get('elapsed_seconds')]
            typical=sum(durations)/len(durations) if durations else self.reference
            remaining=[max(0.,1-float(j.get('fraction',0)))*typical for j in jobs if j['status'] in ('pending','running')]
            eta=max(max(remaining,default=0.),sum(remaining)/max(1,self.workers))
            status=('failed' if failed else 'cancelled' if cancelled or pending or active else 'complete') if final else 'running'
            snapshot=dict(queue=self.label,queue_id=self.run_id,status=status,updated_utc=stamp(),
                completed=done,failed=failed,cancelled=cancelled,running=len(active),pending=pending,total=len(jobs),
                percent=100*fraction,elapsed_seconds=time.time()-self.started,
                eta_seconds=eta if not final else None,
                eta_basis='completed jobs in this queue' if durations else 'historical RTX timing estimate; approximate',
                active=active,failures=[j for j in jobs if j['status']=='failed'])
            try:
                atomic(self.root/'progress.json',snapshot)
                blocks=round(fraction*24);bar='['+'#'*blocks+'-'*(24-blocks)+']'
                eta_text=f'{eta/3600:.1f}h' if not final else 'finished'
                descriptions=' | '.join(f'{j["id"]}: {j.get("detail",j["stage"])}' for j in active)
                line=f'{stamp()} | {self.label} {bar} {100*fraction:5.1f}% | done {done}/{len(jobs)}; failed {failed}; active {len(active)}; pending {pending} | ETA ~{eta_text} | {descriptions}'
                with (self.root/'progress.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
            except OSError:pass
            return snapshot

    def _monitor(self):
        while not self.stop.wait(5):self.snapshot()

    def __enter__(self):
        self.snapshot();self.thread=threading.Thread(target=self._monitor,daemon=True);self.thread.start()
        return self

    def __exit__(self,*exc):
        self.stop.set()
        if self.thread:self.thread.join()
        self.snapshot(final=True)
