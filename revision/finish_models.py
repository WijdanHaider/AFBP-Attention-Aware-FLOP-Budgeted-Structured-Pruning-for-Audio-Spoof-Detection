"""Frozen checkpoint adapters, incremental scoring and verified clean reuse."""
import gc
from pathlib import Path
import pickle
import time
from finish_core import sha, digest, read_json, write_json, load_scores, check_scores, metrics

_CACHE = {}


def initialize(cfg, device=None):
    import run as runner
    base = dict(cfg['base'], runtime=dict(cfg['base']['runtime']))
    if device: base['runtime']['device'] = device
    base['runtime']['cpu_threads'] = cfg['cpu_threads']
    base['runtime']['cuda_memory_fraction'] = None
    runner.imports(base)
    return runner


class Adapter:
    def __init__(self, entry, cfg, device=None):
        import evaluate
        from finish_audio import load_aasist
        if sha(entry['checkpoint']) != entry['checkpoint_sha256']:
            raise ValueError('Checkpoint changed since inventory validation')
        self.entry, self.cfg = entry, cfg
        self.runner = initialize(cfg, device)
        self.device = self.runner.Config.DEVICE
        tick = time.perf_counter()
        if entry['family'] == 'aasist':
            if sha(Path(cfg['aasist_root'])/'provenance.json') != entry['vendor_provenance_sha256']:
                raise ValueError('AASIST source/config provenance changed since pilot inventory')
            self.model, self.provenance = load_aasist(cfg, self.device)
            self.preprocessing = dict(profile='native_waveform', sampling_rate=16000, samples=64600,
                                      crop='first 64600; short inputs repeat-pad', score='negative native bona fide class-1 logit')
        else:
            self.model = evaluate.load_model(entry)
            self.preprocessing = evaluate.setup_profile(entry)
        if any(p.is_floating_point() and p.dtype != self.runner.torch.float32 for p in self.model.parameters()):
            raise ValueError('Checkpoint precision differs from documented float32 evaluation protocol')
        self.load_seconds = time.perf_counter()-tick

    def prepare(self, waves=None, features=None):
        torch, np = self.runner.torch, self.runner.np
        if self.entry['family'] == 'aasist':
            from finish_audio import native_aasist_pad
            return torch.tensor(np.stack([native_aasist_pad(y) for y in waves]), dtype=torch.float32)
        from data import _evaluation_segments, collate_full_utterances
        p = self.preprocessing
        if p['profile'] == 'first':
            return torch.from_numpy(np.stack(features).astype(np.float32))[:, None]
        pairs = [(torch.from_numpy(np.ascontiguousarray(_evaluation_segments(np.asarray(f,dtype=np.float32), p['SEGMENT_FRAMES'],
                    p['SEGMENT_HOP'])))[:, None], torch.tensor(0.)) for f in features]
        return collate_full_utterances(pairs)

    def transfer(self, batch):
        if isinstance(batch, tuple): return tuple(t.to(self.device) for t in batch)
        return batch.to(self.device)

    def forward(self, batch):
        torch = self.runner.torch
        with torch.inference_mode():
            if self.entry['family'] == 'aasist':
                return -self.model(batch)[1][:, 1]
            if isinstance(batch, tuple):
                logits, _ = self.runner.engine.forward_labeled_batch(self.model, batch, self.device)
            else:
                logits = self.model(batch)
            return torch.sigmoid(logits).flatten()

    def sync(self):
        if self.device.type == 'cuda': self.runner.torch.cuda.synchronize(self.device)

    def complexity(self):
        torch = self.runner.torch
        result = dict(parameters=sum(p.numel() for p in self.model.parameters()))
        if self.entry['family'] != 'aasist':
            macs, params = self.runner.count_macs_params(self.model, torch.zeros(1, 1, 64, 64, device=self.device))
            result.update(parameters=params, flops=2*macs if macs is not None else None,
                compute_scope='one 64-frame mel segment; FLOPs=2*MACs; attention aggregation excluded from segment trace')
        else:
            try:
                # Whole native input, including learned waveform frontend. Torch
                # profiler counts supported operators only; do not call this total FLOPs.
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True) as prof:
                    self.forward(torch.zeros(1, 64600, device=self.device))
                    self.sync()
                counted = sum(e.flops or 0 for e in prof.key_averages())
                result.update(flops=None, supported_operator_flops=counted,
                    compute_scope='64600 waveform samples (4.0375s); profiler-supported operators only; total FLOPs unavailable')
            except Exception as exc:
                result.update(flops=None, compute_scope='64600 waveform samples (4.0375s); FLOP count unavailable',
                              compute_failure=str(exc))
        return result

    def close(self):
        del self.model
        gc.collect()
        self.runner.torch.cuda.empty_cache()


def feature_cache(cfg, path):
    if path not in _CACHE:
        # Bound to one cache to avoid accumulating distinct full/fixed caches.
        _CACHE.clear()
        tick = time.perf_counter()
        with Path(path).open('rb') as f: _CACHE[path] = pickle.load(f)
        write_json(Path(cfg['output_root'])/'logs'/f'cache_load_{digest(path)[:16]}.json',
                   dict(path=path, cache_loading_seconds=time.perf_counter()-tick,
                        scoring_seconds_excludes_this=True))
    return _CACHE[path]


def reuse_clean(cfg, entry, rows, protocol_hash):
    import evaluate
    if sha(entry['checkpoint']) != entry['checkpoint_sha256']:
        raise ValueError('Checkpoint changed before score reuse')
    expected_p = evaluate.setup_profile(entry)
    rejected=[]
    audit_path=Path(cfg['output_root'])/'logs'/f'reuse_audit_{entry["id"]}.json'
    for root in cfg['existing_evaluation_roots']:
        root = Path(root)
        for path in sorted(root.glob('*/report.json')):
            try: report = read_json(path)
            except Exception as exc:
                rejected.append(dict(path=str(path),error='Unreadable report: '+str(exc))); continue
            if report.get('status') != 'evaluated' or report.get('checkpoint_sha256') != entry['checkpoint_sha256']:
                if report.get('run_id')==entry['id']:
                    rejected.append(dict(path=str(path),error='Status or checkpoint hash differs'))
                continue
            try:
                protocol_meta = read_json(root/'evaluation_protocol.json')
                if (report['evaluation_protocol_sha256'] != protocol_hash
                        or protocol_meta['sha256'] != protocol_hash
                        or 'higher=more spoof' not in protocol_meta['score_orientation']
                        or report['preprocessing'] != expected_p
                        or report['feature_cache']['sha256'] != cfg['feature_cache_hashes'][entry['feature_cache']]):
                    rejected.append(dict(path=str(path),error='Protocol, orientation, preprocessing, or feature-cache hash differs'))
                    continue
                scores = load_scores(path.parent/'scores.csv')
                check_scores(scores, rows)
                recalculated = metrics(scores, rows)
                if abs(recalculated['eer']-report['eer']) > 1e-10 or abs(recalculated['roc_auc']-report['roc_auc']) > 1e-10:
                    raise ValueError('Saved metric does not match recomputed score metric')
                write_json(audit_path,dict(reused=str(path),rejected=rejected))
                return scores, dict(source_report=str(path), source_report_sha256=sha(path),
                    source_scores_sha256=sha(path.parent/'scores.csv'), verified_checks=['checkpoint', 'protocol',
                    'preprocessing', 'feature_cache', 'orientation', 'every ID/label', 'recomputed EER/AUC'],
                    complexity={k: report[k] for k in ('parameters','flops','complexity_scope') if k in report})
            except (KeyError, ValueError, OSError) as exc:
                rejected.append(dict(path=str(path),error=str(exc)))
                continue
    write_json(audit_path,dict(reused=None,rejected=rejected,status='No verified identical full-clean result; inference required'))
    return None


def dev_metadata_eligible(cfg,entry,protocol_hash):
    if not entry.get('directory'): return False
    directory=Path(entry['directory'])
    if not (directory/'selected_dev_predictions.csv').is_file() or not (directory/'selected.pth').is_file(): return False
    previous=read_json(directory/'configuration.json')
    code={k.replace('\\','/'):v for k,v in previous['code'].items() if k.replace('\\','/').startswith('authoritative/')}
    current={k.replace('\\','/'):v for k,v in cfg['source_hashes'].items() if k.replace('\\','/').startswith('authoritative/')}
    return (bool(code) and code==current and previous['inputs']['dev']['sha256']==protocol_hash
            and previous['inputs']['feature_cache']['sha256']==cfg['feature_cache_hashes'].get(entry['feature_cache']))


def score_job(cfg, entry, rows, protocol_hash, condition, split, store, budget):
    from finish_audio import audio_path, read_wave, transform, features
    job = f'{entry["id"]}__{split}__{condition}'
    identity = dict(checkpoint_sha256=entry['checkpoint_sha256'], profile=entry['profile'],
        vendor_provenance_sha256=entry.get('vendor_provenance_sha256'),
        preprocessing=entry['preprocessing'], protocol_sha256=protocol_hash, rows_sha256=digest(rows),
        condition=condition, split=split, code=cfg['source_hashes'],
        audio_inventory=cfg.get('audio_inventory_hash'),
        feature_cache=cfg['feature_cache_hashes'].get(entry.get('feature_cache')) if split in ('eval', 'dev') else None,
        codec=cfg.get('ffmpeg_provenance') if condition != 'clean' else None)
    store.bind(job, identity)
    directory = Path(cfg['output_root'])/'scores'/job
    directory.mkdir(parents=True, exist_ok=True)
    complete = directory/'report.json'
    done = store.get(job)
    if complete.exists() and len(done) == len(rows):
        check_scores(done, rows)
        return read_json(complete)
    if split == 'eval' and not done and entry['family'] != 'aasist':
        reused = reuse_clean(cfg, entry, rows, protocol_hash)
        if reused:
            saved, provenance = reused
            store.put(job, [(i, y, s) for i, (y, s) in saved.items()])
            store.export(job, directory/'scores.csv')
            result = dict(id=entry['id'], family=entry['family'], seed=entry.get('seed'), condition=condition,
                split=split, protocol_sha256=protocol_hash, checkpoint_sha256=entry['checkpoint_sha256'],
                reused=provenance, metrics=metrics(saved, rows), source_identity=identity,
                complexity=provenance['complexity'])
            write_json(complete, result)
            return result
    adapter = Adapter(entry, cfg)
    tick = time.perf_counter()
    try:
        if split=='dev' and not done and entry.get('directory'):
            directory_old=Path(entry['directory'])
            predictions=directory_old/'selected_dev_predictions.csv'
            selected=directory_old/'selected.pth'
            if dev_metadata_eligible(cfg,entry,protocol_hash):
                state=adapter.runner.torch.load(selected,map_location='cpu',weights_only=True)
                actual=adapter.model.state_dict()
                if state.keys()==actual.keys() and all(adapter.runner.torch.equal(state[k],actual[k].detach().cpu()) for k in state):
                    saved=load_scores(predictions)
                    check_scores(saved,rows)
                    store.put(job,[(i,y,s) for i,(y,s) in saved.items()])
                    store.export(job,directory/'scores.csv')
                    result=dict(id=entry['id'],family=entry['family'],seed=entry.get('seed'),condition=condition,
                        split=split,protocol_sha256=protocol_hash,checkpoint_sha256=entry['checkpoint_sha256'],
                        source_identity=identity,metrics=metrics(saved,rows),
                        reused=dict(source=str(predictions),sha256=sha(predictions),
                            selected_state_matches_loaded_checkpoint=True,verified_labels_and_ids=True))
                    write_json(complete,result)
                    return result
        pending = [r for r in rows if r['id'] not in done]
        # Existing cache supports exact prior clean/dev preprocessing; codec
        # study ALWAYS recomputes clean and corrupted features from waveforms.
        cache_tick=time.perf_counter()
        cache = feature_cache(cfg, entry['feature_cache']) if split in ('eval', 'dev') and entry['family'] != 'aasist' else None
        if cache is not None:
            adapter.runner.data._validate_feature_cache(cache,[{'filename':r['id']} for r in rows],
                                                        adapter.runner.Config,entry['profile']!='first')
        cache_seconds=time.perf_counter()-cache_tick
        tick=time.perf_counter()
        batch_size = cfg['evaluation_batch_size'] if entry['family'] != 'aasist' else cfg['aasist_batch_size']
        for start in range(0, len(pending), batch_size):
            budget.check(reserve=False)
            group = pending[start:start+batch_size]
            if entry['family'] == 'aasist':
                waves = [read_wave(audio_path(cfg, r, 'dev' if split == 'dev' else 'eval')) if condition == 'clean'
                         else read_wave(transform(cfg, r, condition, budget)) for r in group]
                batch = adapter.prepare(waves=waves)
            else:
                fs = [cache[r['id']] if cache is not None else features(cfg, r, condition, adapter.preprocessing, budget)
                      for r in group]
                batch = adapter.prepare(features=fs)
            scores = adapter.forward(adapter.transfer(batch)).detach().cpu().numpy().flatten()
            store.put(job, [(r['id'], r['label'], float(s)) for r, s in zip(group, scores)])
            if start==0 or (start//batch_size)%32==0:
                print(f'{job}: committed {len(done)+min(start+batch_size,len(pending))}/{len(rows)} utterances',flush=True)
        saved = store.get(job)
        store.export(job, directory/'scores.csv')
        scoring_seconds=time.perf_counter()-tick
        complexity=adapter.complexity() if split!='dev' else {}
        result = dict(id=entry['id'], family=entry['family'], seed=entry.get('seed'), condition=condition,
            split=split, protocol_sha256=protocol_hash, checkpoint_sha256=entry['checkpoint_sha256'],
            source_identity=identity, preprocessing=adapter.preprocessing, metrics=metrics(saved, rows),
            complexity=complexity, scoring_seconds=scoring_seconds,
            feature_cache_access_or_load_seconds=cache_seconds,
            timing_scope='evaluation path including waveform/features when required; excludes model and full-cache loading',
            model_loading_seconds=adapter.load_seconds, score_orientation='higher=spoof; native AASIST bona-fide logit negated')
        write_json(complete, result)
        return result
    finally:
        store.export(job, directory/'scores.csv')
        adapter.close()
