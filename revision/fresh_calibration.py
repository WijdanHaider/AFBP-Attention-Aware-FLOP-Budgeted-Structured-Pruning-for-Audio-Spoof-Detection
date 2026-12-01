"""New documented nested calibration study; historical provenance is separate."""
import json
from pathlib import Path
from manifest import manifest, digest

STUDY = 'fresh_calibration_v1'
# Recorded in the completed seed-123 revision runs' starting_checkpoint.json.
DENSE_SEED123_SHA256 = '3eb443130bdc13e4fd2e9a6507b3560598241f546825dfe3e9755f0b003ff9ed'


def fresh_manifest():
    base = next(r for r in manifest() if r['group'] == 'calibration_size')
    return [dict(base, id=name, group='fresh_calibration', study=STUDY,
                 calibration_size=size, exploratory=True)
            for name, size in [('fresh_default_640', 640), ('fresh_small_160', 160),
                               ('fresh_large_1280', 1280)]]


def compare_records(records, candidates):
    comparisons = []
    for path in candidates:
        path = Path(path)
        try:
            old = json.loads(path.read_text())['utterances']
            matched = len(old) == 640 and old == records[:640]
            comparisons.append(dict(path=str(path), status='exact_match' if matched else 'mismatch',
                                    records_sha256=digest(old)))
        except Exception as exc:
            comparisons.append(dict(path=str(path), status='unreadable', error=str(exc)))
    verified = bool(comparisons) and all(c['status'] == 'exact_match' for c in comparisons)
    return dict(status='recorded_inputs_match' if verified else 'unverified_do_not_use_as_historical_reference',
                historical_provenance_verified=False,
                reference_scope='Only listed exact-matching natural seed-123 runs; not balanced composition',
                comparisons=comparisons)


def historical_candidates(cfg):
    paths = []
    explicit = cfg['paths'].get('historical_calibration_seed123')
    if explicit:
        paths.append(Path(explicit))
    for root in cfg.get('evaluation', {}).get('revision_roots', []):
        for config_path in sorted(Path(root).glob('*/configuration.json')):
            saved = json.loads(config_path.read_text())
            run = saved['run']
            if (run['seed'] == 123 and run['group'] in {'weights', 'floor', 'budget', 'uniform_moments'}
                    and run['calibration_composition'] == 'natural'
                    and (config_path.parent / 'complete.json').exists()):
                paths.append(config_path.parent / 'calibration.json')
    return sorted(set(paths))


def sample_fresh(train_ds, run, cfg, input_provenance=None, *, runner_module=None):
    import hashlib
    # CLI execution initializes __main__; Windows spawn initializes __mp_main__.
    # Importing 'run' there creates a second module without engine/torch globals.
    if runner_module is None:
        import run as runner
    else:
        runner = runner_module
    from locking import exclusive_lock
    # Replay the original procedure once to 1,280. Prefixes include the same
    # utterance order, labels, crop starts AND float32 segment tensors.
    batches, original = runner.sample_calibration(train_ds, dict(run, calibration_size=1280))
    records = original['utterances']
    comparison = compare_records(records, historical_candidates(cfg))
    # A recorded crop match alone is not sufficient to establish a controlled
    # historical reference: also verify the source, features and reused code.
    for item in comparison['comparisons']:
        directory = Path(item['path']).parent
        try:
            previous = json.loads((directory / 'configuration.json').read_text())
            source = json.loads((directory / 'starting_checkpoint.json').read_text())
            code = previous['code']
            required = [p for p in runner.source_files() if p.is_relative_to(runner.HERE / 'authoritative')]
            checks = dict(
                recorded_crops=item['status'] == 'exact_match',
                dense_checkpoint=source['sha256'] == DENSE_SEED123_SHA256,
                feature_cache=bool(input_provenance) and previous['inputs']['feature_cache']['sha256'] == input_provenance['feature_cache']['sha256'],
                train_protocol=bool(input_provenance) and previous['inputs']['train']['sha256'] == input_provenance['train']['sha256'],
                dev_protocol=bool(input_provenance) and previous['inputs']['dev']['sha256'] == input_provenance['dev']['sha256'],
                authoritative_code=all(code.get(str(p.relative_to(runner.HERE))) == runner.file_hash(p) for p in required),
                precision=(previous['environment']['dtype'] == 'float32' and previous['environment']['amp'] is False
                           and previous['environment']['matmul_tf32'] == cfg['runtime']['matmul_allow_tf32']
                           and previous['environment']['cudnn_tf32'] == cfg['runtime']['cudnn_allow_tf32']),
                loader=previous['machine_config']['loader'] == cfg['loader'],
                fine_tuning=all(previous['run'][k] == run[k] for k in ('epochs', 'lr', 'batch_size', 'weight_decay', 'scheduler')))
            item['reference_checks'] = checks
            item['reference_eligible'] = all(checks.values())
        except Exception as exc:
            item.update(reference_eligible=False, reference_check_error=str(exc))
    comparison['reference_eligible'] = bool(comparison['comparisons']) and all(
        item['reference_eligible'] for item in comparison['comparisons'])
    stream = dict(study=STUDY, seed=123, split='train', composition='natural',
                  utterances=records, records_sha256=digest(records),
                  class_counts={str(c): sum(r['label'] == c for r in records) for c in (0, 1)},
                  historical_comparison=comparison,
                  historical_provenance_verified=False)
    directory = Path(cfg['paths']['output_root'])
    directory.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(directory / 'calibration_stream.lock', wait_for_lock=True):
        path = directory / 'calibration_stream_1280.json'
        if path.exists() and json.loads(path.read_text()) != stream:
            raise RuntimeError('Saved fresh calibration stream/evidence changed; preserve it and use a new output_root')
        if not path.exists():
            runner.write_json(path, stream)
    n = run['calibration_size']
    selected = batches[:n // 32]
    tensor_hash = hashlib.sha256()
    for batch in selected:
        for tensor in batch:
            tensor_hash.update(tensor.contiguous().numpy().tobytes())
    meta = dict(stream, utterances=records[:n], calibration_size=n,
                stream_records_sha256=stream['records_sha256'], records_sha256=digest(records[:n]),
                tensors_sha256=tensor_hash.hexdigest(),
                class_counts={str(c): sum(r['label'] == c for r in records[:n]) for c in (0, 1)},
                center_verification='new_documented_study_not_historical_recovery',
                batch_size=32, segment_sampling=original['segment_sampling'])
    return selected, meta
