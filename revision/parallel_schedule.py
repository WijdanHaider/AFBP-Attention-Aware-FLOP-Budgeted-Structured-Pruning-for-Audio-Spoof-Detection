"""Resource-bounded DAG scheduling. Benchmarks are deliberately excluded."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED,wait
import time
from finish_core import BudgetStop


def schedule(tasks,submit,limits,state,record,admit):
    pending={t['id']:t for t in tasks if state.get(t['id'],{}).get('status')!='complete'}
    active={}
    while pending or active:
        used=Counter(t['resource'] for t in active.values())
        for identifier,task in list(pending.items()):
            dependencies=task.get('dependencies',[])
            bad=[d for d in dependencies if state.get(d,{}).get('status') in
                 ('failed','missing_checkpoint','omitted_budget','blocked_dependency')]
            if bad:
                state[identifier]=dict(status='blocked_dependency',dependencies=bad)
                record(identifier,state[identifier]); del pending[identifier]; continue
            if not all(state.get(d,{}).get('status')=='complete' for d in dependencies): continue
            resource=task['resource']
            if used[resource]>=limits[resource]: continue
            try:
                admit(task)
                active[submit(task)]=dict(task,started=time.perf_counter())
                used[resource]+=1
            except BudgetStop as exc:
                state[identifier]=dict(status='omitted_budget',error=str(exc)); record(identifier,state[identifier])
            except Exception as exc:
                state[identifier]=dict(status='failed',error=str(exc)); record(identifier,state[identifier])
            del pending[identifier]
        if active:
            done,_=wait(active,timeout=1,return_when=FIRST_COMPLETED)
            for future in done:
                task=active.pop(future)
                try:
                    future.result()
                    result=dict(status='complete',seconds=time.perf_counter()-task['started'])
                except BudgetStop as exc: result=dict(status='omitted_budget',error=str(exc))
                except Exception as exc: result=dict(status='failed',error=str(exc))
                state[task['id']]=result; record(task['id'],result)
        elif pending:
            raise RuntimeError('Unresolved parallel dependencies: '+str(sorted(pending)))
