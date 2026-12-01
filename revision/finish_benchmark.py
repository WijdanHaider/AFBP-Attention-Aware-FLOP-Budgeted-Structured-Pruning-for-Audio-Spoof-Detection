"""Sequential batch-one deployment measurements in an isolated worker process."""
import os
from pathlib import Path
import threading
import time
from finish_core import read_json, write_json, table


def benchmark(cfg, entry, rows, lengths, device, budget):
    import numpy as np
    import psutil
    from finish_models import Adapter, initialize
    from finish_audio import audio_path, read_wave, mel
    runner = initialize(cfg, device)
    torch = runner.torch
    process = psutil.Process()
    from finish_audio import command
    try:
        active=command(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'])
    except Exception as exc:
        active='Process query unavailable: '+str(exc)
    foreign=[]
    for line in active.splitlines():
        pid=line.split(',')[0].strip()
        if pid.isdigit() and int(pid) not in {os.getpid(),os.getppid()}:
            foreign.append(line)
    if foreign:
        raise RuntimeError('Other GPU compute processes detected; benchmarks require an idle dedicated machine: '+str(foreign))
    baseline = process.memory_info().rss
    peaks = [baseline]
    stop = threading.Event()
    def observe():
        while not stop.wait(.005): peaks[0] = max(peaks[0], process.memory_info().rss)
    thread = threading.Thread(target=observe, daemon=True)
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    thread.start()
    adapter = None
    result_rows = []
    directory = Path(cfg['output_root'])/'benchmarks'/f'{entry["id"]}_{device.replace(":", "_")}'
    directory.mkdir(parents=True, exist_ok=True)
    try:
        adapter = Adapter(entry, cfg, device)
        sample = rows[0]
        wave = read_wave(audio_path(cfg, sample))
        first = adapter.prepare(waves=[wave]) if entry['family'] == 'aasist' else adapter.prepare(features=[mel(wave, adapter.preprocessing)])
        first = adapter.transfer(first)
        for _ in range(cfg['benchmark_warmups']):
            budget.check(reserve=False)
            adapter.forward(first)
        adapter.sync()
        for row in rows:
            budget.check(reserve=False)
            wave = read_wave(audio_path(cfg, row))
            if entry['family'] == 'aasist':
                prepared = adapter.prepare(waves=[wave])
                segments = 1
            else:
                prepared = adapter.prepare(features=[mel(wave, adapter.preprocessing)])
                segments = len(prepared[0]) if isinstance(prepared, tuple) else 1
            for repetition in range(cfg['benchmark_repetitions']):
                budget.check(reserve=False)
                # Cache boundary: CPU input tensors already segmented/prepared.
                adapter.sync()
                start = time.perf_counter()
                transferred = adapter.transfer(prepared)
                adapter.sync()
                transfer = time.perf_counter()-start
                start = time.perf_counter()
                adapter.forward(transferred).detach().cpu()
                adapter.sync()
                forward = time.perf_counter()-start
                result_rows.append(dict(id=row['id'], repetition=repetition, mode='cached_feature_forward',
                    duration_s=lengths[row['id']]/16000, segments=segments, transfer_s=transfer,
                    inference_s=forward, total_s=forward, rtf=forward/(lengths[row['id']]/16000)))
                # End-to-end boundary includes opening/decoding the ORIGINAL file.
                # Repeated files may be in the OS page cache; no cold-disk claim.
                adapter.sync()
                start = time.perf_counter()
                decoded = read_wave(audio_path(cfg, row))
                decoded_at = time.perf_counter()
                batch = adapter.prepare(waves=[decoded]) if entry['family'] == 'aasist' else adapter.prepare(features=[mel(decoded, adapter.preprocessing)])
                features_at = time.perf_counter()
                batch = adapter.transfer(batch)
                adapter.sync()
                transfer_at = time.perf_counter()
                adapter.forward(batch).detach().cpu()
                adapter.sync()
                end = time.perf_counter()
                result_rows.append(dict(id=row['id'], repetition=repetition, mode='waveform_to_decision',
                    duration_s=lengths[row['id']]/16000, segments=segments, decode_s=decoded_at-start,
                    feature_extraction_and_segmentation_s=features_at-decoded_at,
                    transfer_s=transfer_at-features_at, inference_s=end-transfer_at,
                    total_s=end-start, rtf=(end-start)/(lengths[row['id']]/16000)))
            table(directory/'utterances.csv', result_rows)
        summary = []
        for mode in ('cached_feature_forward', 'waveform_to_decision'):
            selected = [r for r in result_rows if r['mode'] == mode]
            medians=[float(np.median([r['total_s'] for r in selected if r['id']==row['id']])) for row in rows]
            rtfs=[float(np.median([r['rtf'] for r in selected if r['id']==row['id']])) for row in rows]
            summary.append(dict(mode=mode, p50_ms=float(np.percentile(medians, 50)*1000),
                p95_ms=float(np.percentile(medians, 95)*1000),
                mean_rtf=float(np.mean(rtfs)), n_utterances=len(rows),
                aggregation='median across repetitions per utterance, then percentiles across 120 utterances',
                timing_repetitions=cfg['benchmark_repetitions'], training_seed=entry.get('seed')))
        peaks[0] = max(peaks[0], process.memory_info().rss)
        gpu_allocated=torch.cuda.max_memory_allocated() if device.startswith('cuda') else None
        gpu_reserved=torch.cuda.max_memory_reserved() if device.startswith('cuda') else None
        stop.set(); thread.join()
        # Operation counting/profiling is outside latency and memory boundaries.
        complexity=adapter.complexity()
        result = dict(model_id=entry['id'], family=entry['family'], seed=entry.get('seed'), device=device,
            batch_size=1, precision='float32; no AMP', warmups=cfg['benchmark_warmups'],
            cpu_threads=cfg['cpu_threads'], checkpoint_sha256=entry['checkpoint_sha256'],
            cpu_rss_baseline_bytes=baseline, cpu_rss_peak_bytes=peaks[0],
            cpu_rss_peak_increase_bytes=peaks[0]-baseline,
            memory_boundary='after library imports, before model load through warmups and both timing modes; excludes complexity profiler; isolated process; RSS sampled every5ms',
            gpu_peak_allocated_bytes=gpu_allocated,
            gpu_peak_reserved_bytes=gpu_reserved,
            cache_boundary='cached features already CPU-prepared; transfer separate; forward includes score retrieval; OS page cache uncontrolled',
            gpu_compute_process_query=active,
            complexity=complexity, summary=summary, preprocessing=adapter.preprocessing,
            duration_percentiles_s=[float(v) for v in np.percentile([lengths[r['id']]/16000 for r in rows], [0, 25, 50, 75, 95, 100])],
            segment_percentiles=[float(v) for v in np.percentile([r['segments'] for r in result_rows], [0, 25, 50, 75, 95, 100])])
        write_json(directory/'report.json', result)
        return result
    finally:
        stop.set()
        thread.join()
        if result_rows: table(directory/'utterances.csv', result_rows)
        if adapter: adapter.close()
