"""Evaluation/reporting only. Explicit pilot and bounded, resumable 24-hour queue."""
from __future__ import annotations
import argparse
from collections import Counter
import contextlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

from finish_core import (CONDITIONS, OLD_SEEDS, Budget, BudgetStop, Scores, digest, sha,
    read_json, write_json, table, protocol, subset, stratified_lengths, inventory)

HERE = Path(__file__).resolve().parent


def load_config(path):
    import yaml
    import run as runner
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    def resolve(value):
        p = Path(value).expanduser()
        return str((path.parent/p).resolve() if not p.is_absolute() else p.resolve())
    cfg['base'] = runner.configuration(resolve(cfg['base_config']))
    cfg['base_config'] = resolve(cfg['base_config'])
    for key in ('output_root', 'work_root', 'aasist_root'):
        cfg[key] = resolve(cfg[key])
    for split in ('eval', 'dev'): cfg['audio_roots'][split] = resolve(cfg['audio_roots'][split])
    cfg['existing_evaluation_roots'] = [resolve(p) for p in cfg['existing_evaluation_roots']]
    protected = [Path(cfg['base']['paths'][k]) for k in ('dataset_root', 'checkpoint_root', 'output_root')]
    protected += [Path(p) for p in cfg['base']['evaluation']['revision_roots']]
    roots = [Path(cfg[k]) for k in ('output_root', 'work_root', 'aasist_root')]
    if any(r == p or r.is_relative_to(p) or p.is_relative_to(r) for r in roots for p in protected):
        raise ValueError('New report/work/vendor roots must be separate from dataset, checkpoint and training roots')
    if any(a == b or a.is_relative_to(b) or b.is_relative_to(a) for i,a in enumerate(roots) for b in roots[i+1:]):
        raise ValueError('report/work/vendor roots must be separate directories')
    if not 0 < cfg['budget_hours'] <= 24:
        raise ValueError('budget_hours must be <=24')
    cfg['source_hashes'] = {str(p.relative_to(HERE)): sha(p) for p in sorted([
        *HERE.glob('finish*.py'), HERE/'reviewer_finish.py', HERE/'evaluate.py', HERE/'run.py',
        * (HERE/'authoritative').rglob('*.py')])}
    cfg['config_path'] = str(path)
    return cfg


def failure(cfg, task, exc, status='failed'):
    directory = Path(cfg['output_root'])/'failures'
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory/f'{task}_{time.time_ns()}.json', dict(task=task, status=status,
        error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc(),
        recorded_utc_epoch=time.time()))


def validate(cfg):
    from finish_audio import ffmpeg_info, audio_path
    import soundfile as sf
    output = Path(cfg['output_root'])
    output.mkdir(parents=True, exist_ok=True)
    lock = output/'configuration_lock.json'
    identity = digest(cfg)
    if lock.exists() and read_json(lock)['sha256'] != identity:
        raise ValueError('Configuration/source changed. Preserve this study and choose a new output_root/work_root')
    write_json(lock, dict(sha256=identity, configuration=cfg))
    shutil.copy2(cfg['config_path'],output/'configuration.finish.yaml')
    shutil.copy2(cfg['base_config'],output/'configuration.training.yaml')
    entries = inventory(cfg)
    if (output/'inventory.json').exists():
        old=read_json(output/'inventory.json')
        before={e['id']:e['checkpoint_sha256'] for e in old if e['family']!='aasist'}
        after={e['id']:e['checkpoint_sha256'] for e in entries}
        if before!=after: raise ValueError('Checkpoint inventory changed; preserve previous study and use new output_root')
    for entry in entries:
        entry['benchmark'] = entry['group']=='historical_main' or (
            entry['group']=='budget' and entry.get('run',{}).get('target_reduction') in (.2,.5))
    write_json(output/'inventory.json', entries)
    table(output/'inventory.csv', entries)
    eval_rows, eval_hash = protocol(cfg['base']['paths']['dataset_root'])
    dev_rows, dev_hash = protocol(cfg['base']['paths']['dataset_root'], 'dev')
    train_rows, train_hash = protocol(cfg['base']['paths']['dataset_root'], 'train')
    partitions = [set(r['id'] for r in rows) for rows in (train_rows,dev_rows,eval_rows)]
    if any(a.intersection(b) for i,a in enumerate(partitions) for b in partitions[i+1:]):
        raise ValueError('Official partition overlap')
    cfg['protocol_hashes'] = dict(eval=eval_hash, dev=dev_hash, train=train_hash)
    cfg['feature_cache_hashes'] = {}
    for cache in sorted({e['feature_cache'] for e in entries if e.get('feature_cache')}):
        if Path(cache).is_file(): cfg['feature_cache_hashes'][cache] = sha(cache)
        else: failure(cfg, 'missing_feature_cache', FileNotFoundError(cache))
    cfg['ffmpeg_provenance'] = ffmpeg_info(cfg)
    write_json(output/'manifests/ffmpeg.json', cfg['ffmpeg_provenance'])
    # Metadata scan, not decoding/encoding or model evaluation. Never silently
    # drop missing files to create an easier or different test partition.
    lengths, missing = {}, []
    metadata = []
    for row in eval_rows:
        path = audio_path(cfg, row)
        if not path.is_file():
            missing.append(str(path)); continue
        info = sf.info(path)
        if info.samplerate != 16000 or info.channels != 1 or info.frames <= 0:
            raise ValueError(f'Not official mono16k source format: {path}')
        lengths[row['id']] = info.frames
        stat = path.stat()
        metadata.append(dict(id=row['id'], frames=info.frames, bytes=stat.st_size, modified_ns=stat.st_mtime_ns))
    cfg['audio_inventory_hash'] = digest(metadata)
    write_json(output/'manifests/audio_inventory.json', dict(rows=metadata, missing=missing, sha256=cfg['audio_inventory_hash']))
    write_json(output/'manifests/protocols.json', cfg['protocol_hashes'])
    write_json(output/'manifests/lengths.json', lengths)
    from finish_analysis import references
    checks = references(cfg, entries)
    packages = {}
    for name in ('torch', 'torchvision', 'torch-pruning', 'numpy', 'scikit-learn', 'librosa', 'soundfile', 'scipy','psutil','matplotlib','PyYAML'):
        packages[name] = importlib.metadata.version(name)
    from finish_audio import command
    system = dict(platform=platform.platform(), python=sys.version, packages=packages, cpu=platform.processor(),
                  logical_cpu_count=os.cpu_count(), cpu_threads=cfg['cpu_threads'])
    try:
        system['nvidia_smi'] = command(['nvidia-smi', '-q'])
        if os.name == 'nt':
            system['cpu_cim'] = command(['powershell','-NoProfile','-Command',
                'Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json'])
    except Exception as exc: system['hardware_query_error'] = str(exc)
    import torch
    if not torch.cuda.is_available() or (cfg['base']['runtime'].get('require_rtx5090') and '5090' not in torch.cuda.get_device_name()):
        raise ValueError('Configured dedicated RTX 5090 CUDA device unavailable')
    system.update(torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(),
                  tf32_matmul=cfg['base']['runtime']['matmul_allow_tf32'], tf32_cudnn=cfg['base']['runtime']['cudnn_allow_tf32'])
    write_json(output/'environment.json', system)
    cfg['environment_hash'] = digest({k:v for k,v in system.items() if k not in ('nvidia_smi','hardware_query_error')})
    # Verify available model deserialization and a tiny inference path before
    # queue launch. This is not an evaluation or an optimization step.
    from finish_models import Adapter
    import numpy as np
    checkpoint_checks = []
    for entry in entries:
        if not entry['available']:
            failure(cfg, 'checkpoint_'+entry['id'], FileNotFoundError(entry['checkpoint']))
            checkpoint_checks.append(dict(id=entry['id'], status='missing')); continue
        adapter = None
        try:
            adapter = Adapter(entry, cfg)
            batch = adapter.prepare(features=[np.zeros((64,64), dtype=np.float32)])
            score = adapter.forward(adapter.transfer(batch)).detach().cpu().numpy()
            if not np.isfinite(score).all(): raise ValueError('Nonfinite checkpoint smoke forward')
            checkpoint_checks.append(dict(id=entry['id'], status='compatible', checkpoint_sha256=entry['checkpoint_sha256']))
        except Exception as exc:
            failure(cfg, 'checkpoint_'+entry['id'], exc)
            checkpoint_checks.append(dict(id=entry['id'], status='failed', error=str(exc)))
        finally:
            if adapter: adapter.close()
    write_json(output/'checkpoint_validation.json', checkpoint_checks)
    write_json(output/'execution_config.json', cfg)
    write_json(output/'validation.json', dict(models=len(entries), missing_checkpoints=[e['id'] for e in entries if not e['available']],
        missing_eval_audio=len(missing), eval_hash=eval_hash, reference_comparisons=len(checks),
        ready_for_audio_pilot=not missing,
        no_training=True, no_full_evaluation=True))
    print(f'Validation recorded: {len(entries)} models, {len(missing)} missing audio files. Inspect validation.json and failures/.')
    if missing:
        failure(cfg,'missing_eval_audio',FileNotFoundError(f'{len(missing)} original eval FLACs missing under {cfg["audio_roots"]["eval"]}'))
        print('NOT READY for codec/AASIST/deployment pilot: fix audio_roots.eval or extract the original LA evaluation audio.',flush=True)
        raise SystemExit(2)
    return cfg


def add_aasist(cfg, entries):
    root = Path(cfg['aasist_root'])
    checkpoint = root/'models/weights/AASIST-L.pth'
    if (root/'provenance.json').is_file():
        destination=Path(cfg['output_root'])/'manifests'
        destination.mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/'provenance.json',destination/'aasist_l_provenance.json')
        shutil.copy2(root/'config/AASIST-L.conf',destination/'aasist_l_config.json')
        shutil.copy2(root/'LICENSE',destination/'aasist_license.txt')
    entry = dict(id='aasist_l_released', family='aasist', seed=None, group='released_single_checkpoint',
        protocol_id='official_released_AASIST_L', checkpoint=str(checkpoint), profile='native_waveform',
        preprocessing={}, format='aasist_state_dict', benchmark=True,
        available=checkpoint.is_file() and (root/'provenance.json').is_file(),
        vendor_provenance_sha256=sha(root/'provenance.json') if (root/'provenance.json').is_file() else None,
        checkpoint_sha256=sha(checkpoint) if checkpoint.is_file() else None)
    return [e for e in entries if e['family']!='aasist'] + [entry]


def recheck_inputs(cfg):
    """Refuse stale reuse/resumption if physical inputs or packages changed."""
    output=Path(cfg['output_root'])
    for split, expected in cfg['protocol_hashes'].items():
        _, actual=protocol(cfg['base']['paths']['dataset_root'],split)
        if actual!=expected: raise ValueError(f'{split} protocol changed since validation')
    for path,expected in cfg['feature_cache_hashes'].items():
        if sha(path)!=expected: raise ValueError('Feature cache changed since validation')
    environment=read_json(output/'environment.json')
    for package,expected in environment['packages'].items():
        if importlib.metadata.version(package)!=expected:
            raise ValueError(f'Package changed since validation: {package}')
    from finish_audio import ffmpeg_info
    if ffmpeg_info(cfg)!=cfg['ffmpeg_provenance']: raise ValueError('FFmpeg/encoder environment changed')
    for entry in read_json(output/'inventory.json'):
        if entry['available'] and sha(entry['checkpoint'])!=entry['checkpoint_sha256']:
            raise ValueError(f'Checkpoint changed: {entry["id"]}')
    for meta in read_json(output/'manifests/audio_inventory.json')['rows']:
        path=Path(cfg['audio_roots']['eval'])/f'{meta["id"]}.flac'
        stat=path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(meta['bytes'],meta['modified_ns']):
            raise ValueError(f'Original waveform changed: {path}')


def pilot(cfg):
    import numpy as np
    from finish_models import Adapter, reuse_clean, initialize, dev_metadata_eligible
    from finish_audio import transform, features, read_wave, audio_path
    output = Path(cfg['output_root'])
    budget = Budget(output/'budget.json', cfg['budget_hours'], cfg['analysis_reserve_seconds'])
    if (output/'pilot.json').exists():
        print('Frozen pilot already exists; it will not be replaced on resume.'); return
    eval_rows, ph = protocol(cfg['base']['paths']['dataset_root'])
    lengths = read_json(output/'manifests/lengths.json')
    if set(lengths) != {r['id'] for r in eval_rows}:
        raise ValueError('Full original eval audio metadata required for a duration-stratified pilot/subset')
    rows = stratified_lengths(eval_rows, lengths, cfg['pilot_utterances'])
    # Always time cold pilot artifacts, including after an interrupted pilot.
    # Otherwise already encoded pilot files would understate codec wall time.
    pilot_cfg=dict(cfg,work_root=str(Path(cfg['work_root'])/'pilot_attempts'/str(time.time_ns())))
    table(output/'manifests/pilot_utterances.csv', rows)
    entries = add_aasist(cfg, read_json(output/'inventory.json'))
    rates, waveform_rates, errors = {}, {}, []
    # No comparative EER/AUC is computed or inspected during this pilot.
    reference = next(e for e in entries if e['family']=='dense' and e['group']=='historical_main' and e['available'])
    adapter = Adapter(reference, cfg)
    preprocessing = adapter.preprocessing
    adapter.close()
    for condition in CONDITIONS:
        tick = time.perf_counter()
        for row in rows:
            budget.check(5)
            features(pilot_cfg, row, condition, preprocessing, budget)
        waveform_rates[condition] = (time.perf_counter()-tick)/len(rows)
    full_clean_reuse = []
    initialize(cfg)
    for entry in entries:
        if not entry['available']:
            errors.append(dict(id=entry['id'], error='missing checkpoint/assets')); continue
        if entry['family']!='aasist':
            try:
                if reuse_clean(cfg, entry, eval_rows, ph): full_clean_reuse.append(entry['id'])
            except Exception as exc: errors.append(dict(id=entry['id'], error=str(exc)))
        # All main paths, budget variants and the AASIST input frontend get
        # observed measurements. Other pruned variants use the slowest family rate.
        if not entry['benchmark'] and entry['family']!='aasist': continue
        adapter = None
        try:
            adapter = Adapter(entry, cfg)
            native = entry['family']=='aasist'
            tick = time.perf_counter()
            for condition in CONDITIONS:
                for row in rows:
                    budget.check(5)
                    batch = adapter.prepare(waves=[read_wave(transform(pilot_cfg,row,condition,budget))]) if native else adapter.prepare(
                        features=[features(pilot_cfg,row,condition,adapter.preprocessing,budget)])
                    adapter.forward(adapter.transfer(batch)).detach().cpu()
            adapter.sync()
            gpu_rate = (time.perf_counter()-tick)/(len(rows)*len(CONDITIONS))
            adapter.close(); adapter=None
            cpu = Adapter(entry, cfg, 'cpu')
            adapter = cpu
            tick = time.perf_counter()
            for row in (rows[0], rows[len(rows)//2], rows[-1]):
                budget.check(5)
                batch = cpu.prepare(waves=[read_wave(audio_path(cfg,row))]) if native else cpu.prepare(
                    features=[features(pilot_cfg,row,'clean',cpu.preprocessing,budget)])
                cpu.forward(cpu.transfer(batch)).detach().cpu()
            cpu_rate = (time.perf_counter()-tick)/3
            rates[entry['id']] = dict(gpu_seconds_per_utterance=gpu_rate, cpu_seconds_per_utterance=cpu_rate,
                model_load_seconds=cpu.load_seconds, family=entry['family'],vendor_provenance_sha256=entry.get('vendor_provenance_sha256'))
        except Exception as exc:
            errors.append(dict(id=entry['id'], error=str(exc))); failure(cfg,'pilot_'+entry['id'],exc)
        finally:
            if adapter: adapter.close()
    own = [e for e in entries if e['group']=='historical_main' and e['available']]
    fallback = max((v['gpu_seconds_per_utterance'] for v in rates.values()), default=1.)
    def rate(e): return rates.get(e['id'], {}).get('gpu_seconds_per_utterance', fallback)
    clean_seconds = sum(rate(e)*len(eval_rows) for e in entries if e['available'] and e['family']!='aasist' and e['id'] not in full_clean_reuse)
    dev_seconds = sum(20 if dev_metadata_eligible(cfg,e,cfg['protocol_hashes']['dev'])
                      else rate(e)*24844 for e in entries if e['available'] and e['family']!='aasist')
    per_subset = sum(waveform_rates.values()) + len(CONDITIONS)*sum(rate(e) for e in own)
    safety = cfg['estimate_safety_factor']
    estimates = {n: safety*(clean_seconds+dev_seconds+n*per_subset)+cfg['analysis_reserve_seconds'] for n in (6000,12000)}
    n = 12000 if estimates[12000] <= budget.remaining() else 6000
    selected = subset(eval_rows,n,cfg['sampling_seed'])
    total_samples = sum(lengths[r['id']] for r in selected['rows'])
    estimated_work_bytes = int((total_samples/16000)*5*(64000+16000)*1.25)
    free = shutil.disk_usage(Path(cfg['work_root']).parent).free
    plan = dict(subset_size=n, estimates_seconds=estimates, own_study_may_fit=estimates[n]<=budget.remaining(),
        selection_basis='Observed pilot throughput and remaining wall time only; no comparative robustness metrics',
        safety_factor=safety, remaining_seconds=budget.remaining(), estimated_work_bytes=estimated_work_bytes,
        available_disk_bytes=free, disk_sufficient=free>estimated_work_bytes)
    write_json(output/'manifests/subset.json', selected)
    table(output/'manifests/subset.csv', selected['rows'])
    bench = stratified_lengths(eval_rows,lengths,120)
    write_json(output/'manifests/benchmark_sample.json', dict(rows=bench, n=len(bench),
        selection='fixed duration-quantile sample from official eval; full-mel segment count is monotonic in duration',
        sampling_seed=cfg['sampling_seed']))
    write_json(output/'pilot.json', dict(rates=rates, waveform_rates=waveform_rates, errors=errors,
        verified_clean_reuse_ids=full_clean_reuse, fallback_gpu_rate=fallback, plan=plan))
    print(json.dumps(plan,indent=2))


def run_child(cfg, task, estimate, budget, analysis=False):
    import psutil
    output = Path(cfg['output_root'])
    budget.check(estimate*cfg['estimate_safety_factor'],reserve=not analysis)
    jobpath = output/'jobs'/f'{task["id"]}.json'
    write_json(jobpath,task)
    logpath = output/'logs'/f'{task["id"]}.log'
    logpath.parent.mkdir(exist_ok=True)
    with logpath.open('a',encoding='utf-8') as log:
        process = subprocess.Popen([sys.executable, str(HERE/'reviewer_finish.py'), 'worker',
            '--config', cfg['config_path'], '--job', str(jobpath)], stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            code = process.wait(timeout=max(1,budget.remaining()-(0 if analysis else cfg['analysis_reserve_seconds'])))
            if code: raise RuntimeError(f'Worker failed ({code}); see {logpath}')
        except subprocess.TimeoutExpired:
            try:
                children = psutil.Process(process.pid).children(recursive=True)
                for child in children: child.kill()
            except psutil.Error: pass
            process.kill(); process.wait()
            raise BudgetStop('Worker and codec children stopped at execution deadline; committed scores remain resumable')


def queue(cfg):
    from finish_models import dev_metadata_eligible
    output = Path(cfg['output_root'])
    if not (output/'pilot.json').exists(): raise ValueError('Run validation and pilot before launch')
    budget = Budget(output/'budget.json', cfg['budget_hours'], cfg['analysis_reserve_seconds'])
    pilot_record = read_json(output/'pilot.json')
    if not pilot_record['plan']['disk_sufficient']: raise ValueError('Pilot disk estimate does not fit; move work_root before creating a new study')
    entries = add_aasist(cfg, read_json(output/'inventory.json'))
    for e in entries:
        if e['family']=='aasist' and e['available'] and e['id'] not in pilot_record['rates']:
            e['available']=False
            e['unavailable_reason']='No successful native AASIST-L pilot; unmeasured paths are not admitted'
        elif e['family']=='aasist' and e['available'] and pilot_record['rates'][e['id']].get('vendor_provenance_sha256')!=e['vendor_provenance_sha256']:
            e['available']=False
            e['unavailable_reason']='Native AASIST-L assets changed after the frozen pilot'
    write_json(output/'inventory.json', entries)
    subset_rows = read_json(output/'manifests/subset.json')['rows']
    rates = pilot_record['rates']
    fallback = pilot_record['fallback_gpu_rate']
    def rate(e): return rates.get(e['id'],{}).get('gpu_seconds_per_utterance',fallback)
    tasks = []
    own = [e for e in entries if e['family']!='aasist']
    # Priority 1: existing full clean scores + missing historical references.
    for e in own:
        estimate = 20 if e['id'] in pilot_record['verified_clean_reuse_ids'] else 71237*rate(e)+30
        tasks.append((dict(id=e['id']+'__eval__clean',kind='score',model=e,split='eval',condition='clean'),estimate))
    # Reuse selected dev scores only after checking state-dict equality against
    # the actual selected full model. Otherwise compute missing dev predictions.
    for e in own:
        estimate = 20 if dev_metadata_eligible(cfg,e,cfg['protocol_hashes']['dev']) else 24844*rate(e)+30
        tasks.append((dict(id=e['id']+'__dev__clean',kind='score',model=e,split='dev',condition='clean'),estimate))
    # Priority 2: all five fixed conditions and all matched own-model seeds.
    main = [e for e in own if e['group']=='historical_main']
    for condition in CONDITIONS:
        for index,e in enumerate(main):
            prep = pilot_record['waveform_rates'][condition]*len(subset_rows) if index==0 else 0
            tasks.append((dict(id=e['id']+'__codec_subset__'+condition,kind='score',model=e,
                split='codec_subset',condition=condition),len(subset_rows)*rate(e)+prep+30))
    # Priority 3: clean released AASIST-L, with its dev-selected threshold.
    aasist = next(e for e in entries if e['family']=='aasist')
    for split,n in [('eval',71237),('dev',24844)]:
        tasks.append((dict(id=aasist['id']+'__'+split+'__clean',kind='score',model=aasist,split=split,condition='clean'),n*rate(aasist)+30))
    # Priority 4: isolated sequential deployment, no encoders/evaluators active.
    for e in sorted(entries,key=lambda e:0 if e['group']=='historical_main' else 1 if e['family']=='aasist' else 2):
        if not e.get('benchmark'): continue
        for device in ('cpu',cfg['base']['runtime']['device']):
            r = rates.get(e['id'],{})
            seconds = r.get('cpu_seconds_per_utterance' if device=='cpu' else 'gpu_seconds_per_utterance', fallback*20)
            estimate = 120*cfg['benchmark_repetitions']*2*seconds+60
            tasks.append((dict(id='benchmark_'+e['id']+'_'+device.replace(':','_'),kind='benchmark',model=e,device=device),estimate))
    # Priority 5: optional AASIST-L codec testing, no additional conditions.
    for condition in CONDITIONS:
        tasks.append((dict(id=aasist['id']+'__codec_subset__'+condition,kind='score',model=aasist,
            split='codec_subset',condition=condition),len(subset_rows)*rate(aasist)+30))
    statepath = output/'queue_state.json'
    state = read_json(statepath) if statepath.exists() else {}
    for task,estimate in tasks:
        if state.get(task['id'],{}).get('status')=='complete': continue
        if not task['model']['available']:
            exc = FileNotFoundError(task['model'].get('unavailable_reason',task['model']['checkpoint']))
            failure(cfg, task['id'], exc)
            state[task['id']] = dict(status='missing_checkpoint', error=str(exc)); write_json(statepath,state); continue
        if task['kind']=='score' and (output/'progress.sqlite').exists():
            import sqlite3
            with sqlite3.connect(output/'progress.sqlite') as db:
                count=db.execute('SELECT count(*) FROM scores WHERE job=?',(task['id'],)).fetchone()[0]
            total=24844 if task['split']=='dev' else 71237 if task['split']=='eval' else len(subset_rows)
            estimate=estimate*max(.01,(total-count)/total)
        try:
            print(f'Running {task["id"]}; estimated {estimate:.1f}s; remaining {budget.remaining()/3600:.2f}h',flush=True)
            tick = time.perf_counter()
            run_child(cfg,task,estimate,budget)
            state[task['id']] = dict(status='complete',seconds=time.perf_counter()-tick)
        except BudgetStop as exc:
            failure(cfg,task['id'],exc,'omitted_budget')
            state[task['id']] = dict(status='omitted_budget',error=str(exc))
        except Exception as exc:
            failure(cfg,task['id'],exc)
            state[task['id']] = dict(status='failed',error=str(exc))
        write_json(statepath,state)
    try:
        run_child(cfg,dict(id='final_analysis',kind='analysis'),min(120,budget.remaining()/3),budget,analysis=True)
    except Exception as exc:
        failure(cfg,'final_analysis',exc,'incomplete_reporting')
        write_json(output/'tables/reporting_incomplete.json',dict(error=str(exc),
            action='Run explicit analyze command to regenerate reports from committed scores; no model inference is needed'))


def worker(cfg, jobpath):
    from finish_models import score_job
    from finish_benchmark import benchmark
    task = read_json(jobpath)
    budget = Budget(Path(cfg['output_root'])/'budget.json', cfg['budget_hours'], cfg['analysis_reserve_seconds'])
    if task['kind']=='analysis':
        analyze_current(cfg,budget)
        return
    rows, ph = protocol(cfg['base']['paths']['dataset_root'], 'dev' if task.get('split')=='dev' else 'eval')
    if task.get('split')=='codec_subset': rows=read_json(Path(cfg['output_root'])/'manifests/subset.json')['rows']
    if task['kind']=='score':
        store=Scores(Path(cfg['output_root'])/'progress.sqlite')
        try: score_job(cfg,task['model'],rows,ph,task['condition'],task['split'],store,budget)
        finally: store.close()
    else:
        rows=read_json(Path(cfg['output_root'])/'manifests/benchmark_sample.json')['rows']
        benchmark(cfg,task['model'],rows,read_json(Path(cfg['output_root'])/'manifests/lengths.json'),task['device'],budget)


def analyze_current(cfg,budget=None):
    from finish_analysis import analyze
    output=Path(cfg['output_root'])
    # Recover committed partial scores for export even if a worker was killed.
    store=Scores(output/'progress.sqlite')
    try:
        for (job,) in store.db.execute('SELECT job FROM jobs').fetchall():
            store.export(job,output/'scores'/job/'scores.csv')
    finally: store.close()
    rows,_=protocol(cfg['base']['paths']['dataset_root'])
    dev,_=protocol(cfg['base']['paths']['dataset_root'],'dev')
    try: analyze(cfg,read_json(output/'inventory.json'),rows,dev,budget)
    except BudgetStop as exc:
        failure(cfg,'analysis_optional_bootstrap',exc,'omitted_budget')
        copy=dict(cfg,bootstrap_repetitions=0)
        analyze(copy,read_json(output/'inventory.json'),rows,dev,None)


def export(cfg, archive):
    output=Path(cfg['output_root'])
    archive=Path(archive)
    if archive.exists(): raise FileExistsError(archive)
    if not output.is_dir(): raise FileNotFoundError(output)
    archive.parent.mkdir(parents=True,exist_ok=True)
    allowed={'.json','.csv','.md','.png','.svg','.log','.txt','.yaml','.yml'}
    excluded={'.pt','.pth','.pkl','.pickle','.npy','.npz','.wav','.flac','.mp3','.ogg','.sqlite','.db'}
    files=[]
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob('*')):
            if path.is_file() and not path.is_symlink() and path.suffix.lower() in allowed and path.suffix.lower() not in excluded:
                rel=path.relative_to(output)
                z.write(path,rel)
                files.append(dict(path=str(rel),bytes=path.stat().st_size,sha256=sha(path)))
        # Codec provenance is kept beside the lossless working waveforms, but
        # only its JSON sidecars are exported. Never include waveforms/features.
        work=Path(cfg['work_root'])
        for path in sorted((work/'audio').glob('*/*.json')):
            rel=Path('codec_artifact_manifests')/path.relative_to(work/'audio')
            z.write(path,rel)
            files.append(dict(path=str(rel),bytes=path.stat().st_size,sha256=sha(path)))
        for path in sorted((work/'features').glob('*/*/*.json')):
            rel=Path('feature_provenance_manifests')/path.relative_to(work/'features')
            z.write(path,rel)
            files.append(dict(path=str(rel),bytes=path.stat().st_size,sha256=sha(path)))
        z.writestr('RESULTS_EXPORT_MANIFEST.json',json.dumps(dict(files=files,excludes='models, audio, feature caches, SQLite working state'),indent=2))
    print(archive.resolve())


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare-aasist','validate','pilot','launch','resume','analyze','export','worker'])
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--job',type=Path)
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args(argv)
    cfg=load_config(args.config)
    output=Path(cfg['output_root'])
    if args.command=='prepare-aasist':
        from finish_audio import prepare_aasist
        print(json.dumps(prepare_aasist(cfg),indent=2)); return
    if args.command=='validate':
        from locking import exclusive_lock
        output.mkdir(parents=True,exist_ok=True)
        with exclusive_lock(output/'finish.lock'): validate(cfg)
        return
    if args.command=='export':
        if not args.archive: parser.error('--archive required')
        export(cfg,args.archive); return
    frozen=read_json(output/'execution_config.json')
    if digest({k:v for k,v in frozen.items() if k not in ('protocol_hashes','feature_cache_hashes','ffmpeg_provenance',
            'audio_inventory_hash','environment_hash')}) != digest(cfg):
        raise ValueError('Current config/source differs from validated study; use unchanged files to resume')
    cfg=frozen
    if args.command=='worker':
        if not args.job: parser.error('--job required')
        worker(cfg,args.job); return
    from locking import exclusive_lock
    with exclusive_lock(output/'finish.lock'), exclusive_lock(Path(cfg['base']['paths']['output_root'])/'queue.lock'):
        if args.command=='pilot':
            recheck_inputs(cfg)
            pilot(cfg)
        elif args.command in ('launch','resume'):
            recheck_inputs(cfg)
            queue(cfg)
        else: analyze_current(cfg)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if '--config' in sys.argv:
            try:
                config_path=Path(sys.argv[sys.argv.index('--config')+1])
                failure(load_config(config_path),'command_'+sys.argv[1],exc)
            except Exception:
                pass  # Invalid configuration paths may make file logging impossible.
        raise
