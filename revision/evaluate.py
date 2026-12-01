"""Held-out ASVspoof 2019 LA evaluation. Never trains or recalibrates."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import pickle
import traceback
import zipfile

import run as runner
from fresh_calibration import fresh_manifest
from manifest import manifest, digest

PROFILES = {'full_attention': 'attention', 'full_mean_embedding': 'mean_embedding',
            'full_mean_logit': 'mean_logit', 'first': None}


def discover(cfg, scope, historical):
    entries = []
    roots = [Path(cfg['paths']['output_root']) / 'fresh_calibration_v1']
    expected = fresh_manifest()
    if scope == 'all':
        roots += [Path(p) for p in cfg.get('evaluation', {}).get('revision_roots',
                                                             [cfg['paths']['output_root']])]
        expected += [r for r in manifest() if r['group'] != 'calibration_size']
    seen = set()
    for root in roots:
        for path in sorted(root.glob('*/complete.json')):
            path = path.resolve()
            if path in seen:
                continue
            saved = json.loads((path.parent / 'configuration.json').read_text())
            run = saved['run']
            if run['id'] not in {r['id'] for r in expected}:
                continue
            seen.add(path)
            entries.append(dict(id=run['id'], protocol_id=run.get('study', 'revision_26'),
                configuration_hash=saved['hash'], checkpoint=str(path.parent / 'selected_full_model.pt'),
                format='full_model', profile='full_attention', preprocessing={},
                feature_cache=cfg.get('evaluation', {}).get('feature_cache'),
                completion=str(path)))
    found = {e['id'] for e in entries}
    for run in expected:
        if run['id'] not in found:
            entries.append(dict(id=run['id'], protocol_id=run.get('study', 'revision_26'),
                                discovery_error='No completed run found in configured roots'))
    refs = cfg.get('evaluation', {}).get('historical', {})
    for name in historical:
        if name not in refs:
            entries.append(dict(id=name, protocol_id='historical', discovery_error='Historical ID absent from YAML'))
        else:
            entries.append(dict(refs[name], id=name, protocol_id='historical'))
    return entries


def protocol(cfg):
    root = Path(cfg['paths']['dataset_root']) / 'ASVspoof2019_LA_cm_protocols'
    path = root / 'ASVspoof2019.LA.cm.eval.trl.txt'
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) != 5 or fields[-1] not in {'spoof', 'bonafide'}:
            raise ValueError('Official labelled evaluation protocol required')
        rows.append(dict(filename=fields[1], label=int(fields[-1] == 'spoof')))
    if (len(rows) != 71237 or len({r['filename'] for r in rows}) != 71237
            or sum(r['label'] for r in rows) != 63882):
        raise ValueError('Evaluation protocol counts/IDs/classes differ from official 2019 LA split')
    eval_ids = {r['filename'] for r in rows}
    for split, suffix in [('train', 'trn'), ('dev', 'trl')]:
        other = root / f'ASVspoof2019.LA.cm.{split}.{suffix}.txt'
        if eval_ids.intersection(line.split()[1] for line in other.read_text().splitlines()):
            raise ValueError(f'Evaluation IDs overlap {split}')
    return rows, dict(path=str(path), sha256=runner.file_hash(path), count=len(rows),
                      score_orientation='1=spoof; sigmoid(logit); higher=more spoof',
                      eer_implementation='authoritative.metrics.calculate_eer nearest ROC crossing',
                      auc_implementation='sklearn.metrics.roc_auc_score',
                      selection='Frozen development-AUC checkpoint; eval never used for selection')


def setup_profile(entry):
    if entry['profile'] not in PROFILES:
        raise ValueError('Unknown or missing preprocessing profile')
    defaults = dict(SAMPLING_RATE=16000, N_MELS=64, N_FFT=512, HOP_LENGTH=256,
                    MAX_AUDIO_LEN=16000, SEGMENT_FRAMES=64, SEGMENT_HOP=64,
                    SEGMENT_FORWARD_BATCH=64, TRAIN_SEGMENTS_PER_UTTERANCE=4)
    overrides = entry['preprocessing']  # explicit {} acknowledges project defaults
    if set(overrides) - set(defaults):
        raise ValueError('Unsupported preprocessing override')
    defaults.update(overrides)
    for key, value in defaults.items():
        setattr(runner.Config, key, value)
    runner.Config.UTTERANCE_MODE = 'first' if entry['profile'] == 'first' else 'full'
    runner.Config.SEGMENT_AGGREGATION = PROFILES[entry['profile']] or 'mean_logit'
    return dict(defaults, profile=entry['profile'], mel_normalization='librosa.power_to_db(ref=np.max)')


def load_model(entry):
    if entry.get('discovery_error'):
        raise FileNotFoundError(entry['discovery_error'])
    setup_profile(entry)
    path = Path(entry['checkpoint'])
    if entry['format'] == 'dense_state_dict':
        if entry['profile'] != 'full_attention':
            raise ValueError('Dense state dict loader supports original attention architecture only; supply full model')
        model = runner.load_dense(path)
    elif entry['format'] == 'full_model':
        model = runner.torch.load(path, map_location='cpu', weights_only=False)
        if not isinstance(model, runner.torch.nn.Module):
            raise TypeError('Expected trusted serialized full model, not a state dict/resume file')
    else:
        raise ValueError('format must be full_model or dense_state_dict')
    aggregation = PROFILES[entry['profile']]
    if aggregation in {'attention', 'mean_embedding'}:
        expected_class = (runner.models.AttentionPoolingEfficientNet if aggregation == 'attention'
                          else runner.models.MeanEmbeddingPoolingEfficientNet)
        if not isinstance(model, expected_class):
            raise TypeError('Model architecture and declared aggregation disagree')
    elif hasattr(model, 'attention'):
        raise TypeError('Attention checkpoint requires full_attention profile')
    return model.to(runner.Config.DEVICE).eval()


def dataset(entry, rows):
    path = Path(entry['feature_cache'])
    with path.open('rb') as handle:
        cache = pickle.load(handle)
    full = entry['profile'] != 'first'
    runner.data._validate_feature_cache(cache, rows, runner.Config, full)
    for row in rows:
        if not runner.np.isfinite(cache[row['filename']]).all():
            raise ValueError('Nonfinite cached evaluation features')
    if full:
        ds = runner.data.FullUtteranceDataset(rows, [r['label'] for r in rows], cache,
                                             runner.Config, training=False)
    else:
        # Fixed-crop references require their original cache. A full mel prefix
        # has a different dB reference and must never stand in for this cache.
        x = runner.np.stack([cache[r['filename']] for r in rows])[:, :, :, None]
        ds = runner.data.ASVSpoofDataset(x, [r['label'] for r in rows])
    return ds, dict(path=str(path), sha256=runner.file_hash(path))


def write_table(directory, rows):
    runner.write_json(directory / 'results.json', rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (directory / 'results.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['validate', 'evaluate', 'export'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--scope', choices=['fresh', 'all'], default='fresh')
    parser.add_argument('--historical', nargs='+', default=[] , help='Only these YAML reference IDs are included')
    parser.add_argument('--output', type=Path, required=True, help='New evaluation report directory')
    parser.add_argument('--archive', type=Path)
    args = parser.parse_args(argv)
    if args.command == 'export':
        if not args.archive or args.archive.exists():
            parser.error('--archive must name a new zip file')
        if not (args.output / 'results.json').exists():
            parser.error('No evaluation results.json to export')
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.archive, 'x', zipfile.ZIP_DEFLATED) as archive:
            for name in ['results.json', 'results.csv', 'evaluation_protocol.json', 'selection.json']:
                path = args.output / name
                if path.is_file():
                    archive.write(path, name)
            for path in sorted(args.output.glob('*/scores.csv')) + sorted(args.output.glob('*/report.json')):
                archive.write(path, path.relative_to(args.output))
        print(args.archive)
        return
    if not args.config:
        parser.error('--config required')
    cfg = runner.configuration(args.config)
    # Prevent report paths from altering any training/historical model tree.
    target = args.output.resolve()
    protected = [cfg['paths'][k] for k in ('dataset_root', 'checkpoint_root', 'output_root')]
    protected += cfg.get('evaluation', {}).get('revision_roots', [])
    if any(target == Path(p).resolve() or target.is_relative_to(Path(p).resolve()) for p in protected):
        parser.error('Evaluation output must be outside data/checkpoint/training roots')
    if args.output.exists():
        parser.error('Use a new evaluation output directory to preserve earlier reports')
    entries = discover(cfg, args.scope, args.historical)
    args.output.mkdir(parents=True)
    runner.write_json(args.output / 'selection.json', entries)
    runner.imports(cfg)
    rows, protocol_info = protocol(cfg)
    runner.write_json(args.output / 'evaluation_protocol.json', protocol_info)
    reports = []
    for entry in entries:
        report = dict(run_id=entry['id'], protocol_id=entry['protocol_id'],
                      configuration_hash=entry.get('configuration_hash'),
                      evaluation_protocol_sha256=protocol_info['sha256'],
                      checkpoint=entry.get('checkpoint'), status='failed')
        key = digest(entry)[:16]
        safe_name = ''.join(c if c.isalnum() or c in '_-' else '_' for c in entry['id'])
        directory = args.output / f'{safe_name}_{key}'
        directory.mkdir()
        model = ds = dl = None
        try:
            model = load_model(entry)
            report['checkpoint_sha256'] = runner.file_hash(Path(entry['checkpoint']))
            report['preprocessing'] = setup_profile(entry)
            ds, report['feature_cache'] = dataset(entry, rows)
            if entry['profile'] == 'first':
                dl = runner.torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False,
                                                        num_workers=cfg['loader']['workers'])
            else:
                dl = runner.loader(ds, cfg)
            if args.command == 'validate':
                with runner.torch.no_grad():
                    logits, _ = runner.engine.forward_labeled_batch(model, next(iter(dl)), runner.Config.DEVICE)
                if not runner.torch.isfinite(logits).all():
                    raise ValueError('Nonfinite validation forward')
                report['status'] = 'validated_no_evaluation_metrics'
            else:
                from metrics import calculate_eer
                from sklearn.metrics import roc_auc_score
                with runner.torch.no_grad():
                    scores = runner.engine.predict_full(model, dl, runner.Config.DEVICE)
                labels = [r['label'] for r in rows]
                if len(scores) != len(rows) or not runner.np.isfinite(scores).all():
                    raise ValueError('Missing/nonfinite utterance scores')
                with (directory / 'scores.csv').open('w', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['utterance_id', 'spoof_label', 'spoof_score'])
                    writer.writerows((r['filename'], r['label'], float(s)) for r, s in zip(rows, scores))
                eer, threshold = calculate_eer(labels, scores)
                macs, params = runner.count_macs_params(model.cpu(), runner.torch.zeros(
                    1, 1, runner.Config.N_MELS, runner.Config.SEGMENT_FRAMES))
                if macs is None:
                    raise RuntimeError('Complexity counter failed')
                report.update(status='evaluated', eer=eer, eer_percent=100*eer, eer_threshold=threshold,
                    roc_auc=float(roc_auc_score(labels, scores)), parameters=params, flops=2*macs,
                    complexity_scope='single 64-frame segment; FLOPs=2*MACs; all parameters')
        except Exception as exc:
            report.update(error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
        finally:
            del model, ds, dl
            import gc
            gc.collect()
            runner.torch.cuda.empty_cache()
        reports.append(report)
        runner.write_json(directory / 'report.json', report)
        write_table(args.output, reports)
        print(f'{entry["id"]}: {report["status"]} {report.get("error", "")}', flush=True)
    if any(r['status'] == 'failed' for r in reports):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
