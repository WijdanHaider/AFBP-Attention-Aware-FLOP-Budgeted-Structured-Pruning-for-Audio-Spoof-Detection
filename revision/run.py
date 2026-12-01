"""Local training-only runner with optional bounded concurrent runs."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import platform
import random
import subprocess
import sys
import time
import traceback

from manifest import FINAL, GLOBAL, digest, manifest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'authoritative'))


def source_files():
    """Fingerprint experiment source only, never an in-tree virtual environment."""
    return sorted([*HERE.glob('*.py'), *(HERE / 'authoritative').rglob('*.py')])


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.writing')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def configuration(path):
    import yaml
    path = Path(path).resolve()
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    for section, keys in {'machine': ('os', 'python_environment'), 'paths': (
            'dataset_root', 'checkpoint_root', 'output_root', 'feature_cache')}.items():
        for key in keys:
            if not cfg[section].get(key) or cfg[section][key] == 'REQUIRED':
                raise ValueError(f'Fill {section}.{key} in {path}')
    for key, value in cfg['paths'].items():
        if value:
            p = Path(value).expanduser()
            cfg['paths'][key] = str((path.parent / p).resolve() if not p.is_absolute() else p.resolve())
    out = Path(cfg['paths']['output_root'])
    for key in ('dataset_root', 'checkpoint_root'):
        protected = Path(cfg['paths'][key])
        if out == protected or out.is_relative_to(protected):
            raise ValueError('output_root must be outside the dataset and historical checkpoint trees')
    if cfg['loader'].get('persistent_workers', False):
        raise ValueError('persistent_workers must remain false for replayable epoch resumption')
    if cfg['loader']['workers'] < 0:
        raise ValueError('workers must be nonnegative')
    if not cfg['runtime'].get('trusted_project_checkpoints'):
        raise ValueError('Only trusted project checkpoints and feature pickle are supported')
    return cfg


def imports(cfg):
    global torch, np, Config, engine, data, models, count_macs_params
    import torch
    import numpy as np
    from config import Config
    import engine
    import data
    import models
    from metrics import count_macs_params
    Config.UTTERANCE_MODE = 'full'
    Config.SEGMENT_AGGREGATION = 'attention'
    Config.DEVICE = torch.device(cfg['runtime']['device'])
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = cfg['runtime']['matmul_allow_tf32']
    torch.backends.cudnn.allow_tf32 = cfg['runtime']['cudnn_allow_tf32']
    engine.set_seed(42)
    if cfg['runtime'].get('cpu_threads'):
        torch.set_num_threads(int(cfg['runtime']['cpu_threads']))
    fraction = cfg['runtime'].get('cuda_memory_fraction')
    if fraction is not None:
        torch.cuda.set_per_process_memory_fraction(float(fraction), Config.DEVICE)


def environment(cfg):
    packages = {}
    for name in ('torch', 'torchvision', 'torch-pruning', 'numpy', 'librosa', 'soundfile', 'scikit-learn', 'PyYAML'):
        packages[name] = importlib.metadata.version(name)
    result = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                  declared_machine=cfg['machine'], packages=packages, cuda_build=torch.version.cuda,
                  cudnn=torch.backends.cudnn.version(), loader=cfg['loader'],
                  matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                  cudnn_tf32=torch.backends.cudnn.allow_tf32, amp=False, compile=False,
                  dtype='float32', batch_size=32, scheduler=None)
    try:
        result['nvidia_smi'] = subprocess.check_output(['nvidia-smi'], text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        result['nvidia_smi'] = str(exc)
    if torch.cuda.is_available():
        result.update(gpu=torch.cuda.get_device_name(Config.DEVICE),
                      capability=list(torch.cuda.get_device_capability(Config.DEVICE)),
                      architectures=torch.cuda.get_arch_list())
    return result


def stable_environment(value):
    # nvidia-smi contains a timestamp, live utilization and process listing.
    # Keep it in provenance, but never make resumption depend on live values.
    return {key: item for key, item in value.items() if key != 'nvidia_smi'}


def smoke(cfg):
    """Small grouped attention forward/backward; no optimizer step or training."""
    if not torch.cuda.is_available() or Config.DEVICE.type != 'cuda':
        raise RuntimeError('Target validation requires an available CUDA GPU')
    name = torch.cuda.get_device_name(Config.DEVICE)
    capability = torch.cuda.get_device_capability(Config.DEVICE)
    if cfg['runtime']['require_rtx5090'] and ('5090' not in name or capability != (12, 0)):
        raise RuntimeError(f'Expected RTX 5090 sm_120; found {name}, {capability}')
    version = tuple(int(x) for x in (torch.version.cuda or '0.0').split('.')[:2])
    if version < (12, 8):
        raise RuntimeError('Blackwell requires a PyTorch CUDA 12.8+ build')
    if 'sm_120' not in torch.cuda.get_arch_list():
        raise RuntimeError('Installed torch does not advertise sm_120 support')
    model = models.build_model('EffNetV2_S', pretrained=False, segment_aggregation='attention').to(Config.DEVICE)
    model.train()
    x = torch.randn(4, 1, 64, 64, device=Config.DEVICE)
    y = torch.tensor([0., 1.], device=Config.DEVICE)
    logits = model.forward_utterances(x, torch.tensor([0, 0, 1, 1], device=Config.DEVICE), 2, 64)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.flatten(), y)
    loss.backward()
    torch.cuda.synchronize(Config.DEVICE)
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    result = dict(environment=environment(cfg), forward_backward_passed=True, loss=float(loss.detach()))
    del model, x, loss, logits
    torch.cuda.empty_cache()
    return result


def checkpoint_path(cfg, method, seed):
    return Path(cfg['paths']['checkpoint_root']) / cfg['checkpoints'][method].format(seed=seed)


def load_dense(path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(state, dict):
        state = state.get('state_dict', state.get('model_state_dict', state))
    if not isinstance(state, dict) or 'attention.0.weight' not in state:
        raise ValueError(f'Checkpoint is not the dense learned-attention detector: {path}')
    if tuple(state['attention.0.weight'].shape)[0] != 128:
        raise ValueError('Attention hidden dimension differs from the paper protocol')
    model = models.build_model('EffNetV2_S', pretrained=False, segment_aggregation='attention')
    model.load_state_dict(state, strict=True)
    return model.to(Config.DEVICE)


def preflight(cfg):
    result = smoke(cfg)
    checks = []
    for seed in (42, 123, 2024):
        for method in ('dense', 'final', 'global'):
            if cfg.get('study') == 'fresh_calibration_v1' and (seed != 123 or method != 'dense'):
                continue
            path = checkpoint_path(cfg, method, seed)
            if cfg.get('study') == 'fresh_calibration_v1':
                from fresh_calibration import DENSE_SEED123_SHA256
                if file_hash(path) != DENSE_SEED123_SHA256:
                    raise ValueError('Fresh study requires the original seed-123 dense checkpoint SHA256')
            if method == 'dense':
                model = load_dense(path)
            else:
                model = torch.load(path, map_location='cpu', weights_only=False)
                if not isinstance(model, models.AttentionPoolingEfficientNet):
                    raise TypeError(f'Incompatible trusted structured checkpoint: {path}')
                model.to(Config.DEVICE)
            model.eval()
            with torch.no_grad():
                out = model.forward_utterances(torch.zeros(2, 1, 64, 64, device=Config.DEVICE),
                       torch.tensor([0, 1], device=Config.DEVICE), 2, 64)
            if tuple(out.shape) != (2, 1) or not torch.isfinite(out).all():
                raise ValueError(f'Invalid forward from {path}')
            checks.append(dict(path=str(path), sha256=file_hash(path), compatible=True))
            del model
            torch.cuda.empty_cache()
    result['checkpoints'] = checks
    return result


def load_inputs(cfg):
    root = Path(cfg['paths']['dataset_root'])
    datasets = []
    provenance = {}
    ids = set()
    # Deliberately no eval path, loader, prediction or metric.
    for split, suffix, expected in (('train', 'trn', 25380), ('dev', 'trl', 24844)):
        protocol = root / 'ASVspoof2019_LA_cm_protocols' / f'ASVspoof2019.LA.cm.{split}.{suffix}.txt'
        rows = []
        for line in protocol.read_text().splitlines():
            fields = line.split()
            if len(fields) != 5 or fields[-1] not in ('bonafide', 'spoof'):
                raise ValueError(f'Invalid official protocol row: {line}')
            rows.append(dict(filename=fields[1], label=int(fields[-1] == 'spoof')))
        names = [r['filename'] for r in rows]
        expected_spoof = 22800 if split == 'train' else 22296
        if (len(rows) != expected or len(set(names)) != expected or ids.intersection(names)
                or sum(r['label'] for r in rows) != expected_spoof):
            raise ValueError(f'Invalid official {split} partition: count/duplicate/overlap')
        ids.update(names)
        datasets.append(rows)
        provenance[split] = dict(path=str(protocol), sha256=file_hash(protocol), count=len(rows),
                                spoof=sum(r['label'] for r in rows))
    cache_path = Path(cfg['paths']['feature_cache'])
    with cache_path.open('rb') as handle:
        cache = pickle.load(handle)  # trusted original project feature cache only
    data._validate_feature_cache(cache, sum(datasets, []), Config, True)
    for row in sum(datasets, []):
        if not np.isfinite(cache[row['filename']]).all():
            raise ValueError(f'Nonfinite cached mel: {row["filename"]}')
    provenance['feature_cache'] = dict(path=str(cache_path), sha256=file_hash(cache_path))
    ds = [data.FullUtteranceDataset(rows, [r['label'] for r in rows], cache, Config,
                                   training=i == 0) for i, rows in enumerate(datasets)]
    return datasets, ds, provenance


def loader(ds, cfg, training=False):
    options = dict(batch_size=32, shuffle=training, num_workers=cfg['loader']['workers'],
                   pin_memory=cfg['loader']['pin_memory'], collate_fn=data.collate_full_utterances)
    if options['num_workers']:
        options.update(prefetch_factor=cfg['loader']['prefetch_factor'], persistent_workers=False)
    return torch.utils.data.DataLoader(ds, **options)


def sample_calibration(train_ds, run, historical=None):
    """Replay original zero-worker RandomSampler and crop RNG, then take prefixes.

    The historical runner calls set_seed(seed), then Config.example_inputs(),
    then iterates a batch-32 shuffled training loader. Record the exact starts.
    """
    from calibration import RecordingDataset
    engine.set_seed(run['seed'])
    Config.example_inputs()  # historical random tracing input before calibration
    recording = RecordingDataset(train_ds)
    if run['calibration_composition'] == 'natural':
        dl = torch.utils.data.DataLoader(recording, batch_size=32, shuffle=True,
                                        collate_fn=data.collate_full_utterances, num_workers=0)
        batches = []
        iterator = iter(dl)
        for _ in range(run['calibration_size'] // 32):
            batches.append(next(iterator))
    else:
        # Same natural candidate stream/crop RNG; select first 320 of each class.
        dl = torch.utils.data.DataLoader(recording, batch_size=32, shuffle=True,
                                        collate_fn=data.collate_full_utterances, num_workers=0)
        groups, chosen, counts = [], [], [0, 0]
        for segments, owners, labels in dl:
            records = recording.records[-len(labels):]
            for i, label in enumerate(labels):
                c = int(label)
                if counts[c] < 320:
                    groups.append((segments[owners == i].clone(), label))
                    chosen.append(records[i])
                    counts[c] += 1
            if counts == [320, 320]:
                break
        if counts != [320, 320]:
            raise RuntimeError('Insufficient classes for balanced calibration')
        recording.records = chosen
        batches = [data.collate_full_utterances(groups[i:i+32]) for i in range(0, 640, 32)]
    records = recording.records
    if len(records) != run['calibration_size'] or any(len(b[2]) != 32 for b in batches):
        raise RuntimeError('Calibration requires exact full 32-utterance minibatches')
    center = records[:640]
    verification = 'procedural_replay_only_not_historically_verified'
    if historical:
        old = json.loads(Path(historical).read_text())['utterances']
        if old != center:
            raise ValueError('Reconstructed calibration differs from historical IDs/starts')
        verification = 'historical_ids_and_segments_verified'
    meta = dict(seed=run['seed'], batch_size=32, selection='historical_zero_worker_replay',
                composition=run['calibration_composition'], utterances=records,
                class_counts={str(c): sum(r['label'] == c for r in records) for c in (0, 1)},
                center_verification=verification,
                segment_sampling='stratified_random_bins; starts in mel frames')
    return batches, meta


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    torch.cuda.set_rng_state_all(state['cuda'])


def save_torch(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.writing')
    torch.save(value, temp)
    temp.replace(path)


def sync():
    if Config.DEVICE.type == 'cuda':
        torch.cuda.synchronize(Config.DEVICE)


def train(model, train_ds, dev_ds, cfg, run, directory, state=None):
    from sklearn.metrics import roc_auc_score
    opt = torch.optim.AdamW(model.parameters(), lr=run['lr'], weight_decay=1e-4)
    criterion = torch.nn.BCEWithLogitsLoss()
    start, best, history, elapsed = 0, 0., [], 0.
    if state:
        opt.load_state_dict(state['optimizer'])
        start, best, history, elapsed = state['epoch'], state['best_dev_auc'], state['history'], state['training_seconds']
        restore_rng(state['rng'])
    else:
        # Authoritative multi-seed dense runner also resets after construction.
        engine.set_seed(run['seed'])
        save_torch(directory / 'selected.pth', model.state_dict())
    train_dl, dev_dl = loader(train_ds, cfg, True), loader(dev_ds, cfg)
    for epoch in range(start, run['epochs']):
        sync()
        tick = time.perf_counter()
        model.train()
        total_loss = 0.
        for batch in train_dl:
            opt.zero_grad()
            logits, labels = engine.forward_labeled_batch(model, batch, Config.DEVICE)
            loss = criterion(logits, labels.unsqueeze(1))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            opt.step()
            total_loss += loss.item()
        model.eval()
        predictions, targets, dev_loss = [], [], 0.
        with torch.no_grad():
            for batch in dev_dl:
                logits, labels = engine.forward_labeled_batch(model, batch, Config.DEVICE)
                dev_loss += criterion(logits, labels.unsqueeze(1)).item()
                predictions.extend(torch.sigmoid(logits).cpu().numpy().flatten().tolist())
                targets.extend(labels.cpu().numpy().tolist())
        score = float(roc_auc_score(targets, predictions))
        sync()
        epoch_seconds = time.perf_counter() - tick
        elapsed += epoch_seconds
        history.append(dict(epoch=epoch+1, loss=total_loss/len(train_dl),
                            dev_loss=dev_loss/len(dev_dl), dev_auc=score,
                            epoch_seconds=epoch_seconds))
        if score > best:
            best = score
            save_torch(directory / 'selected.pth', model.state_dict())
            prediction_path = directory / 'selected_dev_predictions.csv'
            with prediction_path.open('w', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(('utterance_id', 'spoof_label', 'spoof_probability'))
                writer.writerows(zip(dev_ds.files, targets, predictions))
        # Epoch transaction: resume discards an incomplete epoch and replays it.
        # Embed best artifacts so a crash between separate file writes cannot
        # advance the selected checkpoint beyond the committed epoch.
        save_torch(directory / 'resume.pt', dict(model=model, optimizer=opt.state_dict(), scheduler=None,
            rng=rng_state(), epoch=epoch+1, best_dev_auc=best, history=history,
            selected=torch.load(directory/'selected.pth', weights_only=True, map_location='cpu'),
            selected_dev_csv=(directory/'selected_dev_predictions.csv').read_text() if (directory/'selected_dev_predictions.csv').exists() else '',
            training_seconds=elapsed))
        write_json(directory / 'history.json', history)
        print(f'{run["id"]} epoch {epoch+1}/{run["epochs"]} dev_auc={score:.8f} '
              f'epoch_minutes={epoch_seconds/60:.2f}', flush=True)
    model.load_state_dict(torch.load(directory / 'selected.pth', map_location=Config.DEVICE, weights_only=True))
    save_torch(directory / 'selected_full_model.pt', model.cpu())
    return dict(best_dev_auc=best, training_and_required_dev_seconds=elapsed, epochs=run['epochs'])


def run_one(cfg, run, ds, input_provenance, identity, resume, skip):
    from pruners.matched_global_afbp import MatchedFlopGlobalAttentionAwareAFBPPruner, GlobalAFBPPruner
    identity = dict(identity, run=run)
    key = digest(identity)
    directory = Path(cfg['paths']['output_root']) / f'{run["id"]}_{key[:16]}'
    complete = directory / 'complete.json'
    if complete.exists():
        if skip:
            print(f'Skipping completed {run["id"]}', flush=True)
            return
        raise FileExistsError(f'{directory} completed; use --skip-completed')
    if directory.exists() and not resume:
        raise FileExistsError(f'{directory} interrupted/existing; use --resume-interrupted')
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / 'configuration.json', dict(hash=key, **identity))
    write_json(directory / 'environment.json', environment(cfg))
    # Exclusive per-run lock; OS unlocks on crash. Does not leave stale locks.
    from locking import exclusive_lock
    with exclusive_lock(directory / 'run.lock'), (directory / 'run.log').open('a', buffering=1) as log:
        from locking import Tee
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                _execute(cfg, run, ds, directory, input_provenance, identity, key)
            except Exception as exc:
                write_json(directory / 'failure.json', dict(type=type(exc).__name__, message=str(exc),
                    stage='see run.log', traceback=traceback.format_exc()))
                raise


def _execute(cfg, run, ds, directory, input_provenance, identity, key):
    from pruners.matched_global_afbp import MatchedFlopGlobalAttentionAwareAFBPPruner, GlobalAFBPPruner
    timing_path = directory / 'stage_timing.json'
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    state_path = directory / 'resume.pt'
    prepared_path = directory / 'prepared.pt'
    state = None
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        model = state['model'].to(Config.DEVICE)
        # map_location cpu is necessary to keep CPU torch RNG ByteTensor on CPU.
        save_torch(directory / 'selected.pth', state['selected'])
        (directory / 'selected_dev_predictions.csv').write_text(state['selected_dev_csv'])
    elif prepared_path.exists():
        prepared = torch.load(prepared_path, map_location='cpu', weights_only=False)
        model = prepared['model'].to(Config.DEVICE)
        restore_rng(prepared['rng'])
    else:
        if run['kind'] == 'dense':
            engine.set_seed(run['seed'])
            model = models.build_model('EffNetV2_S', pretrained=True, segment_aggregation='attention').to(Config.DEVICE)
            source = dict(type='ImageNet1K_V1', seed=run['seed'])
        else:
            if run['seed'] in (777, 2025):
                dense_run = next(r for r in manifest() if r['kind'] == 'dense' and r['seed'] == run['seed'])
                dense_identity = dict(identity)
                dense_identity['run'] = dense_run
                dense_dir = Path(cfg['paths']['output_root']) / f'{dense_run["id"]}_{digest(dense_identity)[:16]}'
                if not (dense_dir / 'complete.json').exists():
                    raise RuntimeError(f'Dense dependency is incomplete: {dense_dir}')
                source_path = dense_dir / 'selected.pth'
            else:
                source_path = checkpoint_path(cfg, 'dense', run['seed'])
            model = load_dense(source_path)
            source = dict(path=str(source_path), sha256=file_hash(source_path))
        write_json(directory / 'starting_checkpoint.json', source)
        if run['kind'] == 'prune':
            tick = time.perf_counter()
            historical = cfg['paths'].get('historical_calibration_seed123') if run['group'] == 'calibration_size' else None
            # Size 160 also needs verification of the full reconstructed center.
            if run['group'] == 'calibration_size':
                center_run = dict(run, calibration_size=640)
                _, center = sample_calibration(ds[0], center_run, historical)
                write_json(directory / 'center_reproduction.json', center)
                if center['center_verification'] != 'historical_ids_and_segments_verified':
                    raise RuntimeError('Calibration-size comparison blocked: historical 640 IDs/segments unverified; no extra center run is launched')
            if run.get('study') == 'fresh_calibration_v1':
                from fresh_calibration import sample_fresh
                batches, meta = sample_fresh(ds[0], run, cfg, input_provenance,
                                            runner_module=sys.modules[__name__])
            else:
                batches, meta = sample_calibration(ds[0], run)
            write_json(directory / 'calibration.json', meta)
            timing['calibration_selection_seconds'] = time.perf_counter()-tick
            Config.W_FREQ, Config.W_VAR = run['gradient_weight'], run['variance_weight']
            Config.REVISION_UNIFORM_MOMENTS = run['moment_weights'] == 'uniform'
            Config.GLOBAL_MIN_LAYER_KEEP_FRACTION = run['retention_fraction']
            Config.GLOBAL_MIN_LAYER_KEEP_CHANNELS = 8
            Config.GLOBAL_TARGET_FLOP_REDUCTION = run['target_reduction']
            Config.GLOBAL_FLOP_TOLERANCE = run['tolerance']
            Config.CALIB_BATCHES = len(batches)
            targets = models.get_afbp_target_convs(model)
            pruner = (GlobalAFBPPruner if run['method'] == GLOBAL else MatchedFlopGlobalAttentionAwareAFBPPruner)(Config, targets)
            names = {m: n for n, m in model.named_modules()}
            original_widths = {names[m]: m.out_channels for m in targets}
            # Reuse components only for exact checkpoint + calibration tensors + scorer.
            score_identity = dict(source=source, calibration=meta, method=run['method'],
                                  uniform=Config.REVISION_UNIFORM_MOMENTS,
                                  code=identity['code'], environment=identity['packages'])
            cache = Path(cfg['paths']['output_root']) / 'score_components' / f'{digest(score_identity)}.pt'
            sync()
            tick = time.perf_counter()
            from locking import exclusive_lock
            cache.parent.mkdir(parents=True, exist_ok=True)
            # Identical component requests may arrive concurrently. Only one
            # writer scores them; waiters then read the committed atomic file.
            with exclusive_lock(cache.with_suffix('.lock'), wait_for_lock=True):
                timing['score_cache_lock_wait_seconds'] = time.perf_counter()-tick
                tick = time.perf_counter()
                if cache.exists():
                    saved = torch.load(cache, map_location='cpu', weights_only=True)
                    raw = {m: saved[names[m]] for m in targets}
                    pruner.raw_score_components = raw
                    from pruners.global_attention_afbp import _global_percentile_scores
                    g = _global_percentile_scores({m: c['gradient'] for m, c in raw.items()})
                    v = _global_percentile_scores({m: c['variance'] for m, c in raw.items()})
                    scores = {m: run['gradient_weight']*g[m]+run['variance_weight']*v[m] for m in targets}
                    timing['score_components_reused'] = True
                else:
                    scores = pruner.compute_scores(model, batches, len(batches))
                    raw = pruner.raw_score_components
                    save_torch(cache, {names[m]: c for m, c in raw.items()})
                    timing['score_components_reused'] = False
            sync()
            timing['score_computation_or_cache_load_seconds'] = time.perf_counter()-tick
            save_torch(directory / 'raw_score_components.pt', {names[m]: c for m, c in raw.items()})
            tick = time.perf_counter()
            try:
                model = pruner._run_matched_prune(model, scores, torch.zeros(1,1,64,64), 'reviewer revision')
            except RuntimeError as exc:
                if 'Could not match target FLOP reduction' in str(exc):
                    write_json(directory / 'infeasible.json', dict(target=run['target_reduction'],
                        floor=run['retention_fraction'], minimum_channels=8, reason=str(exc),
                        status='no structure within tolerance found by authoritative measured search'))
                raise
            sync()
            timing['flop_search_and_structural_pruning_seconds'] = time.perf_counter()-tick
            write_json(directory / 'pruning.json', dict(description=pruner.describe(),
                original_widths=original_widths, retained_widths={names[m]:m.out_channels for m in targets}))
            del batches
        # Durable structural boundary avoids recalibration after interruption.
        write_json(timing_path, timing)
        save_torch(prepared_path, dict(model=model, rng=rng_state()))
    result = train(model, ds[0], ds[1], cfg, run, directory, state)
    selected = torch.load(directory / 'selected_full_model.pt', weights_only=False, map_location='cpu')
    macs, params = count_macs_params(selected, torch.zeros(1,1,64,64))
    if macs is None:
        raise RuntimeError('Measured MAC/FLOP count unavailable')
    result.update(params=params, macs=macs, flops=2*macs, complexity_scope='single 64-frame segment; all model parameters',
                  stage_timing=timing, configuration_hash=key, run_id=run['id'], exploratory=run['exploratory'])
    write_json(directory / 'complete.json', result)
    print(f'Completed {run["id"]}', flush=True)


def _worker_initialize(cfg, identity, resume, skip):
    global WORKER
    imports(cfg)
    _, ds, provenance = load_inputs(cfg)
    if provenance != identity['inputs']:
        raise RuntimeError('Worker inputs changed after parent preflight')
    WORKER = (cfg, ds, provenance, identity, resume, skip)


def _worker_run(run):
    import gc
    try:
        run_one(WORKER[0], run, *WORKER[1:])
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['manifest', 'validate', 'launch'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--study', choices=['historical', 'fresh-calibration'], default='historical')
    parser.add_argument('--runs', nargs='+', help='Exact manifest IDs; otherwise all 26')
    parser.add_argument('--parallel-runs', type=int, default=1,
                        help='Maximum concurrent independent run processes on the configured GPU (default: 1)')
    parser.add_argument('--gpu-memory-fraction', type=float,
                        help='Optional per-process PyTorch allocator limit (0,1]; does not change batch size')
    parser.add_argument('--resume-interrupted', action='store_true')
    parser.add_argument('--skip-completed', action='store_true')
    args = parser.parse_args(argv)
    if args.parallel_runs < 1:
        parser.error('--parallel-runs must be >= 1')
    if args.gpu_memory_fraction is not None and not 0 < args.gpu_memory_fraction <= 1:
        parser.error('--gpu-memory-fraction must be in (0,1]')
    from fresh_calibration import fresh_manifest
    selected_manifest = fresh_manifest() if args.study == 'fresh-calibration' else manifest()
    if args.command == 'manifest':
        print(json.dumps(selected_manifest, indent=2))
        return
    if args.config is None:
        parser.error('--config required')
    cfg = configuration(args.config)
    if args.study == 'fresh-calibration':
        cfg['study'] = 'fresh_calibration_v1'
        cfg['paths']['output_root'] = str(Path(cfg['paths']['output_root']) / 'fresh_calibration_v1')
    if args.gpu_memory_fraction is not None:
        cfg['runtime']['cuda_memory_fraction'] = args.gpu_memory_fraction
    imports(cfg)
    output = Path(cfg['paths']['output_root'])
    # Validation is performed before launch, no automatic package install.
    result = preflight(cfg)
    rows, ds, provenance = load_inputs(cfg)
    write_json(output / 'validation.json', dict(**result, inputs=provenance))
    if args.command == 'validate':
        if args.study == 'fresh-calibration':
            from fresh_calibration import sample_fresh
            for item in selected_manifest:
                _, meta = sample_fresh(ds[0], item, cfg, provenance,
                                       runner_module=sys.modules[__name__])
                write_json(output / f'{item["id"]}_calibration_manifest.json', meta)
            print('Fresh study validation passed. Historical compatibility: ' + meta['historical_comparison']['status'])
            print('Eligible as recorded sensitivity reference: ' + str(meta['historical_comparison']['reference_eligible']))
            return
        center_run = next(r for r in manifest() if r['seed'] == 123 and r['group'] == 'calibration_size')
        _, center = sample_calibration(ds[0], dict(center_run, calibration_size=640),
                                      cfg['paths'].get('historical_calibration_seed123'))
        write_json(output / 'reconstructed_center_seed123.json', center)
        print('GPU, checkpoint and input validation passed. Historical center: '+center['center_verification'])
        return
    runs = selected_manifest
    if args.runs:
        unknown = set(args.runs) - {r['id'] for r in runs}
        if unknown:
            parser.error(f'Unknown run IDs: {sorted(unknown)}')
        runs = [r for r in runs if r['id'] in args.runs]
    identity = dict(machine_config=cfg, inputs=provenance, packages=result['environment']['packages'],
        environment=stable_environment(result['environment']),
        code={str(p.relative_to(HERE)): file_hash(p) for p in source_files()},
        historical_checkpoints=result['checkpoints'])
    write_json(output / 'run_manifest.json', selected_manifest)
    failures = []
    from locking import exclusive_lock
    with exclusive_lock(output / 'queue.lock'):
        write_json(output / 'queue_execution.json', dict(parallel_runs=args.parallel_runs,
            device=str(Config.DEVICE), gpu_memory_fraction=cfg['runtime'].get('cuda_memory_fraction'),
            selected_run_ids=[r['id'] for r in runs]))
        if args.parallel_runs == 1:
            for run in runs:
                try:
                    run_one(cfg, run, ds, provenance, identity, args.resume_interrupted, args.skip_completed)
                except Exception as exc:
                    failures.append(dict(run=run['id'], error=str(exc)))
                    traceback.print_exc()
                finally:
                    torch.cuda.empty_cache()
        else:
            from concurrent.futures import ProcessPoolExecutor
            import gc
            import multiprocessing
            from scheduling import schedule
            # Spawn avoids sharing a CUDA context or RNG between experiments.
            # Each worker loads one cache copy. Release the parent's copy first.
            del ds, rows
            gc.collect()
            torch.cuda.empty_cache()
            workers = min(args.parallel_runs, len(runs))
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
                    initializer=_worker_initialize,
                    initargs=(cfg, identity, args.resume_interrupted, args.skip_completed)) as pool:
                failures = schedule(runs, lambda run: pool.submit(_worker_run, run), workers)
    write_json(output / 'queue_failures.json', failures)
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
