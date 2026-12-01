"""Read-only artifact audit. Standard library only; never imports model code."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

CONDITIONS = ('clean', 'mp3_32', 'mp3_64', 'opus_16', 'opus_32')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(value):
    # Same canonical encoding as finish_core.digest.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def check_scores(path, expected_count, expected_labels=None):
    seen = set()
    positive = 0
    with path.open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            uid = row['utterance_id']
            label = int(row['spoof_label'])
            score = float(row['spoof_score'])
            if uid in seen or label not in (0, 1) or not math.isfinite(score):
                raise ValueError('duplicate ID, invalid label, or nonfinite score')
            if expected_labels is not None and expected_labels.get(uid) != label:
                raise ValueError('unexpected ID/label: ' + uid)
            seen.add(uid)
            positive += label
    if len(seen) != expected_count:
        raise ValueError(f'{len(seen)}/{expected_count} scores')
    if expected_labels is not None and seen != set(expected_labels):
        raise ValueError('partition ID mismatch')
    if not 0 < positive < len(seen):
        raise ValueError('both classes required')
    return positive


def audit(root, quick=False):
    cfg = read(root/'execution_config.json')
    entries = read(root/'inventory.json')
    if not entries or len({e['id'] for e in entries}) != len(entries):
        raise ValueError('empty inventory or duplicate model IDs')
    state = read(root/'queue_state.json') if (root/'queue_state.json').exists() else {}
    checks = []

    def add(name, ok, detail='', optional=False):
        checks.append(dict(item=name, status='PASS' if ok else 'UNRESOLVED', detail=detail, optional=optional))

    # Inspect artifacts only; never hash multi-GB checkpoints or touch audio.
    labels = {}
    eval_attacks = {}
    for split, total in [('eval', 71237), ('dev', 24844)]:
        path = Path(cfg['base']['paths']['dataset_root'])/'ASVspoof2019_LA_cm_protocols'/f'ASVspoof2019.LA.cm.{split}.trl.txt'
        try:
            data = path.read_bytes()
            parsed = [line.split() for line in data.decode().splitlines() if line.strip()]
            if any(len(p) != 5 or p[-1] not in ('bonafide', 'spoof') for p in parsed):
                raise ValueError('invalid protocol row')
            labels[split] = {p[1]: int(p[-1] == 'spoof') for p in parsed}
            if split == 'eval':
                eval_attacks = {p[1]: p[3] for p in parsed}
            ok = len(parsed) == len(labels[split]) == total
            ok &= hashlib.sha256(data).hexdigest() == cfg['protocol_hashes'][split]
            add(split+' official protocol', ok, str(path))
        except Exception as exc:
            add(split+' official protocol', False, str(exc))
    subset = {}
    try:
        subset = read(root/'manifests/subset.json')
        rows = subset['rows']
        labels['codec_subset'] = {r['id']: r['label'] for r in rows}
        n = subset['n']
        ok = n in (6000, 12000) and len(rows) == len(labels['codec_subset']) == n
        ok &= Counter(r['label'] for r in rows) == {0: n//2, 1: n//2}
        ok &= subset['seed'] == cfg['sampling_seed']
        ok &= 'eval' in labels and all(labels['eval'].get(r['id']) == r['label'] for r in rows)
        add('fixed balanced codec subset', ok, f'n={n}, seed={subset.get("seed")}; stratification design still requires manifest review')
        attack_counts = Counter(r['attack'] for r in rows if r['label'])
        full_counts = Counter(eval_attacks[uid] for uid, label in labels.get('eval', {}).items() if label)
        exact = {attack: n/2*count/sum(full_counts.values()) for attack, count in full_counts.items()}
        allocation = {attack: math.floor(value) for attack, value in exact.items()}
        for attack in sorted(exact, key=lambda a: (-(exact[a]-allocation[a]), a))[:n//2-sum(allocation.values())]:
            allocation[attack] += 1
        add('proportional spoof attack allocation', bool(allocation) and attack_counts == allocation and
            all(eval_attacks.get(r['id']) == r['attack'] for r in rows), str(dict(attack_counts)))
    except Exception as exc:
        add('fixed balanced codec subset', False, str(exc))
    main = [e for e in entries if e.get('group') == 'historical_main']
    add('released AASIST-L in inventory', sum(e['family'] == 'aasist' for e in entries) == 1)
    add('matched historical 3x3 inventory', Counter((e['family'], e.get('seed')) for e in main) ==
        Counter((family, seed) for family in ('dense', 'final', 'global') for seed in (42, 123, 2024)))
    add('three fresh calibration runs in inventory', all(any(e['id'] == name for e in entries) for name in
        ('fresh_default_640', 'fresh_small_160', 'fresh_large_1280')))
    jobs = []
    expected = []
    for e in entries:
        expected += [(e, split, 'clean', False) for split in ('eval', 'dev')]
        if e.get('group') == 'historical_main' or e['family'] == 'aasist':
            expected += [(e, 'codec_subset', c, e['family'] == 'aasist') for c in CONDITIONS]
    for index, (e, split, condition, optional) in enumerate(expected, 1):
        job = f'{e["id"]}__{split}__{condition}'
        print(f'Checking scores {index}/{len(expected)}: {job}', flush=True)
        try:
            directory = root/'scores'/job
            report = read(directory/'report.json')
            if (report['id'], report['split'], report['condition']) != (e['id'], split, condition):
                raise ValueError('report identity mismatch')
            if not e.get('checkpoint_sha256') or report['checkpoint_sha256'] != e['checkpoint_sha256']:
                raise ValueError('recorded checkpoint hash mismatch')
            ph = cfg['protocol_hashes']['eval' if split == 'codec_subset' else split]
            if report['protocol_sha256'] != ph:
                raise ValueError('protocol hash mismatch')
            for key in ('eer', 'roc_auc'):
                value = float(report['metrics'][key])
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError('invalid metric ' + key)
            if not (directory/'scores.csv').is_file():
                raise ValueError('missing scores.csv')
            if split == 'codec_subset':
                if not subset:
                    raise ValueError('missing subset manifest')
                if report.get('source_identity', {}).get('rows_sha256') != digest(subset['rows']):
                    raise ValueError('subset identity hash mismatch')
            if not quick:
                expected_count = {'eval': 71237, 'dev': 24844, 'codec_subset': subset.get('n', 0)}[split]
                positive = check_scores(directory/'scores.csv', expected_count, labels.get(split))
                if positive != {'eval': 63882, 'dev': 22296, 'codec_subset': expected_count//2}[split]:
                    raise ValueError('class count mismatch')
            status, detail = ('ARTIFACTS_PRESENT' if quick else 'VERIFIED'), ''
        except Exception as exc:
            status, detail = 'INCOMPLETE', str(exc)
        jobs.append(dict(job=job, status=status, detail=detail, queue_status=state.get(job, {}).get('status', 'not_recorded'), optional=optional))
    benchmark_sample = read(root/'manifests/benchmark_sample.json') if (root/'manifests/benchmark_sample.json').exists() else {}
    devices = ('cpu', cfg['base']['runtime']['device'])
    for e in entries:
        if not e.get('benchmark'):
            continue
        for device in devices:
            job = 'benchmark_'+e['id']+'_'+device.replace(':', '_')
            try:
                directory = root/'benchmarks'/(e['id']+'_'+device.replace(':', '_'))
                report = read(directory/'report.json')
                if report['checkpoint_sha256'] != e['checkpoint_sha256'] or report['device'] != device or report['model_id'] != e['id']:
                    raise ValueError('benchmark identity mismatch')
                n = len(benchmark_sample.get('rows', []))
                if n != 120 or {r['mode'] for r in report['summary']} != {'cached_feature_forward', 'waveform_to_decision'}:
                    raise ValueError('missing sample/timing mode')
                if any(r['n_utterances'] != n or r['timing_repetitions'] != cfg['benchmark_repetitions'] for r in report['summary']):
                    raise ValueError('benchmark count mismatch')
                with (directory/'utterances.csv').open(newline='', encoding='utf-8-sig') as stream:
                    keys = [(r['id'], r['mode'], int(r['repetition'])) for r in csv.DictReader(stream)]
                wanted = {(r['id'], mode, rep) for r in benchmark_sample['rows'] for mode in
                          ('cached_feature_forward', 'waveform_to_decision') for rep in range(cfg['benchmark_repetitions'])}
                if len(keys) != len(wanted) or set(keys) != wanted:
                    raise ValueError('partial/duplicate benchmark measurements')
                status, detail = 'VERIFIED', 'artifact completeness only; inspect isolation/hardware provenance'
            except Exception as exc:
                status, detail = 'INCOMPLETE', str(exc)
            jobs.append(dict(job=job, status=status, detail=detail, queue_status=state.get(job, {}).get('status', 'not_recorded'), optional=False))
    try:
        eligibility = read(root/'reference_audit/eligibility.json')
        comparisons = eligibility.get('comparisons', [])
        targets = [e['id'] for e in entries if e.get('seed') == 123 and e.get('group') in
                   ('weights', 'floor', 'fresh_calibration', 'calibration_composition') and e['id'] != 'fresh_default_640']
        add('fresh reference eligibility', bool(targets) and all(any(r['id'] == name and r.get('eligible') for r in comparisons) for name in targets),
            '; '.join(r['id'] for r in comparisons if not r.get('eligible')) or 'See eligibility.json; historical provenance is not independently verified')
    except Exception as exc:
        add('fresh reference eligibility', False, str(exc))
    artifacts = ['validation.json', 'checkpoint_validation.json', 'environment.json', 'pilot.json', 'budget.json',
        'manifests/ffmpeg.json', 'manifests/protocols.json', 'manifests/subset.csv', 'manifests/aasist_l_provenance.json',
        'reference_audit/fresh_default_640/calibration.json', 'reference_audit/fresh_default_640/configuration.json',
        'tables/all_metrics.csv', 'tables/main_3_seed.csv', 'tables/main_5_seed.csv', 'tables/paired_seed_ci_3.csv',
        'tables/paired_seed_ci_5.csv', 'tables/codec_mean_sd.csv', 'tables/codec_conditions.csv',
        'tables/codec_paired_seed_ci.csv', 'tables/attack_specific.csv', 'tables/development_thresholds.csv',
        'tables/calibration_sensitivity.csv', 'tables/component_sensitivity.csv', 'tables/retention_sensitivity.csv',
        'tables/budget_sensitivity.csv', 'tables/taylor_fixed_allocation_archived.csv', 'tables/saved_pruning_costs.csv',
        'tables/deployment.csv', 'tables/deployment_mean_sd.csv', 'tables/reviewer_coverage.json',
        'tables/paper_ready_tables.md', 'plots/eer_vs_parameters.png', 'plots/eer_vs_flops.png',
        'plots/eer_vs_latency.png', 'plots/codec_robustness.png']
    for name in artifacts:
        add('artifact '+name, (root/name).is_file() and (root/name).stat().st_size > 0)
    for n in (3, 5):
        try:
            with (root/f'tables/main_{n}_seed.csv').open(newline='', encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            add(f'actual {n}-seed table completeness', len(rows) == 3 and all(int(r['actual_n']) == n and r['status'] == 'complete' for r in rows))
        except Exception as exc:
            add(f'actual {n}-seed table completeness', False, str(exc))
    try:
        with (root/'tables/attack_specific.csv').open(newline='', encoding='utf-8-sig') as stream:
            rows = list(csv.DictReader(stream))
        add('attack metrics have development thresholds', bool(rows) and all(r['threshold_source'] == 'official dev only' and r['threshold'] != '' for r in rows))
    except Exception as exc:
        add('attack metrics have development thresholds', False, str(exc))
    try:
        budget = read(root/'budget.json')
        add('declared budget at most 24 hours', 0 < float(budget['hours']) <= 24,
            f'Remaining hours: {max(0, budget["deadline_utc_epoch"]-time.time())/3600:.2f}; this does not certify all past launch times')
    except Exception as exc:
        add('declared budget at most 24 hours', False, str(exc))
    coverage = read(root/'tables/reviewer_coverage.json') if (root/'tables/reviewer_coverage.json').exists() else []
    stale = []
    analysis_path = root/'tables/paper_ready_tables.md'
    if analysis_path.exists():
        stale = [str(p.relative_to(root)) for parent in ('scores', 'benchmarks') for p in (root/parent).glob('*/report.json')
                 if p.stat().st_mtime > analysis_path.stat().st_mtime + 2]
    add('analysis newer than completed reports', analysis_path.exists() and not stale, ', '.join(stale[:8]))
    return dict(root=str(root), quick=quick, checks=checks, jobs=jobs,
        queue_counts=dict(Counter(v.get('status', 'unknown') for v in state.values())),
        unresolved_reviewer_items=[r for r in coverage if not r.get('resolved')],
        caveat='Artifact audit, not independent scientific provenance verification. No experiments, recalibration, or checkpoint loading performed. Run while queue is idle for a stable snapshot.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--output-root', type=Path)
    source.add_argument('--config', type=Path, help='Reads only top-level output_root from YAML; no model imports')
    parser.add_argument('--quick', action='store_true', help='Skip score CSV scans; never certifies completion')
    parser.add_argument('--json', type=Path, help='Optional NEW audit output file; existing files never overwritten')
    args = parser.parse_args()
    root = args.output_root
    if args.config:
        import re
        match = re.search(r'^output_root:\s*[\'"]?([^\r\n]+)', args.config.read_text(encoding='utf-8-sig'), re.M)
        if not match:
            parser.error('Cannot read top-level output_root; use --output-root instead')
        root = Path(match.group(1).strip().strip('\'"'))
        if not root.is_absolute():
            root = args.config.resolve().parent/root
    try:
        result = audit(root, args.quick)
    except Exception as exc:
        print('AUDIT COULD NOT COMPLETE:', exc)
        return 2
    print('\nQueue statuses:', result['queue_counts'])
    for optional in (False, True):
        jobs = [j for j in result['jobs'] if j['optional'] == optional]
        print(('Optional AASIST codec' if optional else 'Required experiment')+' jobs:', dict(Counter(j['status'] for j in jobs)))
        for job in jobs:
            if job['status'] == 'INCOMPLETE':
                print(f'  MISSING/FAILED {job["job"]} | queue={job["queue_status"]} | {job["detail"]}')
    for check in result['checks']:
        print(f'{check["status"]}: {check["item"]} {check["detail"]}')
    print('\nUnresolved reviewer items (includes manuscript/manual tasks):')
    for item in result['unresolved_reviewer_items']:
        print('  '+item['item']+': '+item.get('detail', ''))
    complete = not args.quick and all(j['status'] == 'VERIFIED' for j in result['jobs'] if not j['optional']) and all(c['status'] == 'PASS' for c in result['checks'])
    result['required_artifacts_complete'] = complete
    print('\n'+('REQUIRED EXPERIMENT ARTIFACTS COMPLETE; review scientific/manual caveats.' if complete else
                  'NOT ALL REQUIREMENTS VERIFIED. See missing jobs/checks above.'))
    print(result['caveat'])
    if args.json:
        with args.json.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2)
        print('Audit saved:', args.json)
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
