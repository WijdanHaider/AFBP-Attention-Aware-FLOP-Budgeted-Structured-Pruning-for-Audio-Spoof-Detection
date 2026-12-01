"""Rerun deployment benchmarks only, sequentially, without process-name guards."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import shutil
import subprocess
import sys
import time

from finish_core import Budget, read_json, write_json, sha
from locking import exclusive_lock
from parallel_runner import frozen_config

QUERY = ['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader,nounits']


def annotated_query(raw):
    return '# Process-name rejection explicitly disabled for direct benchmark rerun\n' + '\n'.join(
        '# observed: ' + line for line in raw.splitlines())


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def measure(cfg, task):
    import finish_audio
    from finish_benchmark import benchmark
    output = Path(cfg['output_root'])
    attempt = Path(task['attempt'])
    entry, device = task['model'], task['device']
    if sha(entry['checkpoint']) != entry['checkpoint_sha256']:
        raise ValueError('Checkpoint hash changed: ' + entry['id'])
    budget = Budget(output/'budget.json', cfg['budget_hours'], cfg['analysis_reserve_seconds'])
    budget.check(30)
    real_command = finish_audio.command
    try:
        raw = real_command(QUERY)
    except Exception as exc:
        raw = 'Query unavailable: ' + str(exc)
    write_json(attempt/'execution_policy.json', dict(raw_gpu_process_query=raw,
        process_guard='disabled by explicit user request; no automatic competing-process rejection',
        isolation='one fresh subprocess per benchmark; sequential runner; external contention not certified',
        source_sha256=sha(Path(__file__))))

    def command(args, budget=None):
        return annotated_query(raw) if list(args) == QUERY else real_command(args, budget)

    finish_audio.command = command
    try:
        result = benchmark(dict(cfg, output_root=str(attempt)), entry,
            read_json(output/'manifests/benchmark_sample.json')['rows'],
            read_json(output/'manifests/lengths.json'), device, budget)
    finally:
        finish_audio.command = real_command
    name = entry['id'] + '_' + device.replace(':', '_')
    source, dest = attempt/'benchmarks'/name, output/'benchmarks'/name
    result.update(raw_gpu_process_query=raw, process_guard_override=True,
        isolation='Sequential fresh worker; external process isolation not verified',
        direct_rerun_source_sha256=sha(Path(__file__)), rerun_attempt=str(attempt))
    write_json(source/'report.json', result)
    if dest.exists():
        shutil.copytree(dest, attempt/'previous_outputs')
    dest.mkdir(parents=True, exist_ok=True)
    temporary = dest/'utterances.csv.writing'
    shutil.copy2(source/'utterances.csv', temporary)
    temporary.replace(dest/'utterances.csv')
    write_json(dest/'report.json', result)
    statepath = output/'queue_state.json'
    state = read_json(statepath) if statepath.exists() else {}
    state[task['id']] = dict(status='complete', direct_benchmark_rerun=True, attempt=str(attempt))
    write_json(statepath, state)


def run(cfg):
    import psutil
    output = Path(cfg['output_root'])
    budget = Budget(output/'budget.json', cfg['budget_hours'], cfg['analysis_reserve_seconds'])
    entries = [e for e in read_json(output/'inventory.json') if e.get('benchmark')]
    pilot = read_json(output/'pilot.json')
    count = 2*len(entries)
    if not count:
        raise ValueError('No benchmark models in inventory')
    for index, (entry, device) in enumerate(((e, d) for e in entries for d in
            ('cpu', cfg['base']['runtime']['device'])), 1):
        rates = pilot['rates'].get(entry['id'], {})
        rate = rates.get('cpu_seconds_per_utterance' if device == 'cpu' else 'gpu_seconds_per_utterance',
                        pilot['fallback_gpu_rate']*20)
        estimate = (120*cfg['benchmark_repetitions']*2*rate+60)*cfg['estimate_safety_factor']
        budget.check(estimate)
        identifier = 'benchmark_' + entry['id'] + '_' + device.replace(':', '_')
        attempt = output/'benchmark_reruns'/f'{identifier}_{time.time_ns()}'
        attempt.mkdir(parents=True)
        job = attempt/'job.json'
        write_json(job, dict(id=identifier, model=entry, device=device, attempt=str(attempt)))
        print(f'[{index}/{count}] START {identifier}', flush=True)
        child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
            '--config', cfg['config_path'], '--job', str(job)],
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        try:
            code = child.wait(timeout=max(1, budget.remaining()-cfg['analysis_reserve_seconds']))
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            try:
                for descendant in psutil.Process(child.pid).children(recursive=True):
                    descendant.kill()
            except psutil.Error:
                pass
            child.kill()
            child.wait()
            raise
        if code:
            statepath = output/'queue_state.json'
            state = read_json(statepath) if statepath.exists() else {}
            state[identifier] = dict(status='failed', error='Direct rerun worker failed', log=str(attempt/'worker.log'))
            write_json(statepath, state)
            raise RuntimeError(f'{identifier} FAILED; see error above and {attempt / "worker.log"}')
        print(f'[{index}/{count}] COMPLETE {identifier}', flush=True)
    print(f'All {count} benchmarks completed. Run reviewer_finish.py analyze next.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--job', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    cfg = frozen_config(args.config)
    output = Path(cfg['output_root'])
    if args.job:
        task = read_json(args.job)
        with (Path(task['attempt'])/'worker.log').open('a', encoding='utf-8') as log:
            with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
                try:
                    measure(cfg, task)
                except Exception:
                    import traceback
                    traceback.print_exc()
                    return 1
    else:
        with exclusive_lock(output/'finish.lock'), exclusive_lock(Path(cfg['base']['paths']['output_root'])/'queue.lock'):
            run(cfg)
    return 0


if __name__ == '__main__':
    sys.exit(main())
