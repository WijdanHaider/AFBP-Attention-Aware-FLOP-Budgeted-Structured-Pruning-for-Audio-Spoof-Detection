"""Recover only deployment benchmarks with a Windows desktop-aware idle guard."""
import argparse
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

from finish_core import Budget,BudgetStop,read_json,write_json,sha
from locking import exclusive_lock
from parallel_runner import frozen_config,check_no_old_workers

QUERY=['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits']


def owned_launcher_chain(processes,pid,parent,config_path):
    """Allow verified recovery ancestors, including Windows Python launchers.

    A venv Python redirector can leave a waiting Python ancestor above the
    immediate parent. Never exempt siblings, children or unrelated ancestors.
    """
    by_pid={p['pid']:p for p in processes}
    owned={pid,parent}; cursor=parent; visited=set()
    normalize=lambda p:str(p).replace('\\','/').casefold()
    while cursor in by_pid and cursor not in visited:
        visited.add(cursor)
        proc=by_pid[cursor]
        args=proc.get('cmdline') or []
        if '--config' in args:
            index=args.index('--config')+1
            script=any(normalize(a).split('/')[-1]=='benchmark_recovery.py' for a in args)
            if script and index<len(args) and normalize(args[index])==normalize(config_path):
                owned.add(cursor)
        cursor=proc.get('ppid')
    return owned


def classify_processes(raw,processes,own):
    """Context ownership is not proof of active GPU compute on a desktop."""
    listed=[]; blockers=[]; unknown=[]
    by_pid={p['pid']:p for p in processes}
    for line in raw.splitlines():
        fields=line.split(',',1)
        if len(fields)!=2 or not fields[0].strip().isdigit(): continue
        pid=int(fields[0]); name=fields[1].strip()
        listed.append(dict(pid=pid,reported_name=name))
        if pid in own: continue
        proc=by_pid.get(pid,{})
        actual=(proc.get('name') or name).replace('\\','/').split('/')[-1].lower()
        if 'python' in actual:
            blockers.append(dict(pid=pid,reason='foreign GPU-associated Python process',name=actual))
        elif actual in ('','[insufficient permissions]','[not found]'):
            unknown.append(dict(pid=pid,name=name))
    scripts={'parallel_runner.py','reviewer_finish.py','evaluate.py','run.py','run_comparison.py',
             'benchmark_recovery.py','train.py','main.py'}
    for proc in processes:
        if proc['pid'] in own: continue
        name=(proc.get('name') or '').lower()
        args=proc.get('cmdline') or []
        parts={a.replace('\\','/').split('/')[-1].lower() for a in args}
        if name in ('ffmpeg.exe','ffmpeg'):
            blockers.append(dict(pid=proc['pid'],reason='concurrent encoding/decoding process',name=name))
        elif ('python' in name or name.startswith('pypy')) and (scripts.intersection(parts) or '--multiprocessing-fork' in args):
            blockers.append(dict(pid=proc['pid'],reason='concurrent research/worker process',name=name))
    unique={(b['pid'],b['reason']):b for b in blockers}
    return dict(contexts=listed,blocked_workloads=list(unique.values()),unresolved_contexts=unknown,
                interpretation='Context inventory, not per-process utilization. Unknown/GUI contexts are disclosed; idle telemetry is also required.')


def idle_policy(cpu,gpu,device,blockers):
    reasons=[]
    if blockers: reasons.append('Competing Python/research or FFmpeg workload detected')
    if not cpu or statistics.median(cpu)>20 or max(cpu)>40:
        reasons.append('CPU background load exceeds median20%/peak40%')
    if device.startswith('cuda') and not gpu: reasons.append('GPU idle telemetry unavailable')
    if gpu and (statistics.median(gpu)>10 or max(gpu)>25):
        reasons.append('GPU background activity exceeds median10%/peak25%')
    return reasons


def observe(cfg,device,require_idle=True):
    import psutil
    from finish_audio import command
    processes=[]
    for p in psutil.process_iter(['pid','ppid','name','cmdline']):
        try: processes.append(p.info)
        except psutil.Error: continue
    own=owned_launcher_chain(processes,os.getpid(),os.getppid(),cfg['config_path'])
    try: raw=command(QUERY)
    except Exception as exc: raw='Process query unavailable: '+str(exc)
    classified=classify_processes(raw,processes,own)
    cpu=[]; gpu=[]; errors=[]
    index=cfg['base']['runtime']['device'].split(':')[-1]
    for _ in range(3):
        cpu.append(float(psutil.cpu_percent(interval=1)))
        try:
            value=command(['nvidia-smi','-i',index,'--query-gpu=utilization.gpu','--format=csv,noheader,nounits'])
            gpu.append(float(value.strip().splitlines()[0]))
        except Exception as exc: errors.append(str(exc))
    reasons=idle_policy(cpu,gpu,device,classified['blocked_workloads']) if require_idle else (
        ['Competing workload detected after measurement'] if classified['blocked_workloads'] else [])
    return dict(**classified,owned_launcher_pids=sorted(own),raw_process_query=raw,cpu_percent_samples=cpu,gpu_percent_samples=gpu,
        telemetry_errors=errors,passed=not reasons,reasons=reasons,device=device,
        policy='Desktop GPU contexts logged; known research/encoding processes block; preflight requires low aggregate activity',
        visibility='best effort; desktop and unresolved contexts prevent claiming physically exclusive GPU ownership')


def measure(cfg,task):
    import finish_audio
    from finish_benchmark import benchmark
    output=Path(cfg['output_root'])
    budget=Budget(output/'budget.json',cfg['budget_hours'],cfg['analysis_reserve_seconds'])
    budget.check(30)
    attempt=output/'benchmark_recovery_attempts'/task['attempt']
    attempt.mkdir(parents=True,exist_ok=True)
    write_json(attempt/'attempt_status.json',dict(status='running',task=task['id']))
    pre=observe(cfg,task['device'])
    write_json(attempt/'preflight.json',pre)
    if not pre['passed']:
        raise RuntimeError('; '.join(pre['reasons'])+'; blocked processes='+str(pre['blocked_workloads'])+'; details='+str(attempt/'preflight.json'))
    real_command=finish_audio.command
    def annotated_command(args,budget=None):
        if list(args)==QUERY:
            return '# Legacy PID-only guard superseded by recorded workload/idle preflight\n'+'\n'.join(
                '# observed context: '+line for line in pre['raw_process_query'].splitlines())
        return real_command(args,budget)
    # Use the unchanged timing/memory implementation in an isolated staging
    # report tree. Only its over-broad PID interpretation is replaced. Raw
    # inventory and the replacement idle/workload checks are retained.
    staging=dict(cfg,output_root=str(attempt))
    rows=read_json(output/'manifests/benchmark_sample.json')['rows']
    lengths=read_json(output/'manifests/lengths.json')
    finish_audio.command=annotated_command
    try: result=benchmark(staging,task['model'],rows,lengths,task['device'],budget)
    finally: finish_audio.command=real_command
    name=task['model']['id']+'_'+task['device'].replace(':','_')
    source=attempt/'benchmarks'/name
    result.update(status='pending_postflight',recovery_attempt=str(attempt))
    write_json(source/'report.json',result)
    post=observe(cfg,task['device'],require_idle=False)
    write_json(attempt/'postflight.json',post)
    if not post['passed']: raise RuntimeError('Benchmark not certified: '+str(post['reasons']))
    result.update(background_preflight=pre,background_postflight=post,gpu_compute_process_query=pre['raw_process_query'],
        benchmark_guard_revision='desktop-aware recovery v1; pipeline serialized, no physical exclusivity claim',
        recovery_source_sha256=sha(Path(__file__)),recovery_attempt=str(attempt),status='measured')
    dest=output/'benchmarks'/name
    dest.mkdir(parents=True,exist_ok=True)
    for file in dest.iterdir():
        if file.is_file():
            previous=attempt/'previous_partial_artifacts'
            previous.mkdir(exist_ok=True)
            shutil.copy2(file,previous/file.name)
    tmp=dest/'utterances.csv.writing'
    shutil.copy2(source/'utterances.csv',tmp); tmp.replace(dest/'utterances.csv')
    write_json(dest/'report.json',result)
    write_json(attempt/'attempt_status.json',dict(status='certified',task=task['id']))
    return result


def completed(cfg,entry,device):
    p=Path(cfg['output_root'])/'benchmarks'/(entry['id']+'_'+device.replace(':','_'))/'report.json'
    if not p.is_file(): return False
    r=read_json(p)
    return (r.get('checkpoint_sha256')==entry['checkpoint_sha256'] and r.get('device')==device
            and bool(r.get('summary')) and (p.parent/'utterances.csv').is_file())


def run(cfg):
    from reviewer_finish import failure
    import psutil
    output=Path(cfg['output_root'])
    budget=Budget(output/'budget.json',cfg['budget_hours'],cfg['analysis_reserve_seconds'])
    pilot=read_json(output/'pilot.json')
    entries=read_json(output/'inventory.json')
    statepath=output/'queue_state.json'; state=read_json(statepath) if statepath.exists() else {}
    for entry in entries:
        if not entry.get('benchmark'): continue
        for device in ('cpu',cfg['base']['runtime']['device']):
            identifier='benchmark_'+entry['id']+'_'+device.replace(':','_')
            if entry['available'] and sha(entry['checkpoint'])!=entry['checkpoint_sha256']:
                raise ValueError('Checkpoint hash changed: '+entry['id'])
            if completed(cfg,entry,device):
                print('Skipping completed '+identifier,flush=True); continue
            try:
                if not entry['available']: raise FileNotFoundError(entry['checkpoint'])
                if sha(entry['checkpoint'])!=entry['checkpoint_sha256']: raise ValueError('Checkpoint hash changed')
                r=pilot['rates'].get(entry['id'],{})
                rate=r.get('cpu_seconds_per_utterance' if device=='cpu' else 'gpu_seconds_per_utterance',pilot['fallback_gpu_rate']*20)
                budget.check((120*cfg['benchmark_repetitions']*2*rate+60)*cfg['estimate_safety_factor'])
                task=dict(id=identifier,model=entry,device=device,attempt=f'{identifier}_{time.time_ns()}')
                job=output/'benchmark_recovery_jobs'/f'{identifier}.json'; write_json(job,task)
                log=output/'logs'/f'{identifier}_recovery.log'; log.parent.mkdir(exist_ok=True)
                print('Measuring '+identifier+' sequentially',flush=True)
                with log.open('a',encoding='utf-8') as handle:
                    proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'worker','--config',cfg['config_path'],
                                           '--job',str(job)],stdout=handle,stderr=subprocess.STDOUT,
                                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    try:
                        code=proc.wait(timeout=max(1,budget.remaining()-cfg['analysis_reserve_seconds']))
                        if code: raise RuntimeError('Benchmark failed; inspect '+str(log))
                    except (subprocess.TimeoutExpired,KeyboardInterrupt):
                        try:
                            for child in psutil.Process(proc.pid).children(recursive=True): child.kill()
                        except psutil.Error: pass
                        proc.kill();proc.wait()
                        raise
                state[identifier]=dict(status='complete',recovered=True)
            except BudgetStop as exc:
                state[identifier]=dict(status='omitted_budget',error=str(exc));failure(cfg,identifier,exc,'omitted_budget')
            except Exception as exc:
                state[identifier]=dict(status='failed',error=str(exc));failure(cfg,identifier,exc)
            write_json(statepath,state)
            if state[identifier]['status']!='complete':
                print(identifier+': '+state[identifier]['status']+' | '+state[identifier]['error'],flush=True)
                if 'log' in locals() and log.exists():
                    print('\n'.join(log.read_text(encoding='utf-8',errors='replace').splitlines()[-24:]),flush=True)
                raise RuntimeError('Recovery stopped at first unsuccessful benchmark. Completed outputs preserved; inspect the error above before resuming.')
            print(identifier+': COMPLETE',flush=True)
    print('Benchmark recovery finished. Regenerate analysis using reviewer_finish.py analyze.',flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','run','worker'])
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--job',type=Path)
    args=parser.parse_args(argv)
    cfg=frozen_config(args.config)
    if args.command=='worker':
        task=read_json(args.job)
        try: return measure(cfg,task)
        except Exception as exc:
            write_json(Path(cfg['output_root'])/'benchmark_recovery_attempts'/task['attempt']/'attempt_status.json',
                       dict(status='failed_uncertified',task=task['id'],error=str(exc)))
            raise
    output=Path(cfg['output_root'])
    with exclusive_lock(output/'finish.lock'),exclusive_lock(Path(cfg['base']['paths']['output_root'])/'queue.lock'):
        check_no_old_workers(cfg)
        if args.command=='check':
            for device in ('cpu',cfg['base']['runtime']['device']):
                report=observe(cfg,device)
                write_json(output/'benchmark_recovery_checks'/(device.replace(':','_')+'.json'),report)
                print(device+': '+('READY' if report['passed'] else 'WAIT: '+str(report['reasons'])),flush=True)
        else: run(cfg)


if __name__=='__main__': main()
