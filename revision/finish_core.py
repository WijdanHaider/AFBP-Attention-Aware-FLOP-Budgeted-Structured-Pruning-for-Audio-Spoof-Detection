"""Shared evaluation-only state, deterministic sampling, and deadline controls."""
from __future__ import annotations
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import time

CONDITIONS = ('clean', 'mp3_32', 'mp3_64', 'opus_16', 'opus_32')
OLD_SEEDS = (42, 123, 2024)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.writing')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def table(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    tmp = path.with_suffix('.writing')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    tmp.replace(path)


def protocol(root, split='eval'):
    path = Path(root) / 'ASVspoof2019_LA_cm_protocols' / f'ASVspoof2019.LA.cm.{split}.{"trn" if split == "train" else "trl"}.txt'
    rows = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) != 5 or p[-1] not in {'bonafide', 'spoof'}:
            raise ValueError(f'Invalid labelled protocol row: {line}')
        rows.append(dict(id=p[1], label=int(p[-1] == 'spoof'), attack=p[3]))
    expected = {'train': (25380, 22800), 'dev': (24844, 22296), 'eval': (71237, 63882)}
    if (len(rows), sum(r['label'] for r in rows)) != expected[split] or len({r['id'] for r in rows}) != len(rows):
        raise ValueError(f'Official {split} count/class/unique-ID check failed')
    return rows, sha(path)


def subset(rows, n, seed):
    if n not in (6000, 12000):
        raise ValueError('Study must use 6,000 or 12,000 utterances')
    rng = random.Random(seed)
    genuine = sorted((r for r in rows if r['label'] == 0), key=lambda r: r['id'])
    attacks = defaultdict(list)
    for row in rows:
        if row['label']:
            attacks[row['attack']].append(row)
    half = n // 2
    chosen = rng.sample(genuine, half)
    total = sum(map(len, attacks.values()))
    exact = {a: half * len(group) / total for a, group in attacks.items()}
    counts = {a: math.floor(v) for a, v in exact.items()}
    for a in sorted(attacks, key=lambda a: (-(exact[a] - counts[a]), a))[:half - sum(counts.values())]:
        counts[a] += 1
    for attack in sorted(attacks):
        chosen += rng.sample(sorted(attacks[attack], key=lambda r: r['id']), counts[attack])
    chosen.sort(key=lambda r: r['id'])
    return dict(seed=seed, n=n, selection='class-balanced; proportional attack largest-remainder allocation',
                rows=chosen, attack_counts=dict(Counter(r['attack'] for r in chosen)),
                ids_sha256=digest(chosen))


def stratified_lengths(rows, lengths, n=120):
    ordered = sorted(rows, key=lambda r: (lengths[r['id']], r['id']))
    n = min(n, len(ordered))
    if n == 1: return [ordered[len(ordered)//2]]
    return [ordered[round(i*(len(ordered)-1)/(n-1))] for i in range(n)]


class BudgetStop(RuntimeError):
    pass


class Budget:
    def __init__(self, path, hours=24, reserve=600):
        self.path = Path(path)
        if self.path.exists():
            self.state = read_json(self.path)
        else:
            if not 0 < hours <= 24:
                raise ValueError('Budget must be >0 and <=24 hours')
            now = time.time()
            self.state = dict(started_utc_epoch=now, deadline_utc_epoch=now + hours * 3600,
                              hours=hours, includes_downtime=True)
            write_json(self.path, self.state)
        self.reserve = reserve

    def remaining(self):
        return max(0, self.state['deadline_utc_epoch'] - time.time())

    def check(self, estimate=0, reserve=True):
        if self.remaining() < estimate + (self.reserve if reserve else 0):
            raise BudgetStop(f'Not admitted: estimated {estimate:.1f}s, remaining {self.remaining():.1f}s')


class Scores:
    """A batch transaction is the resume boundary. No duplicate/partial CSV rows."""
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS jobs (job TEXT PRIMARY KEY, identity TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS scores (job TEXT, id TEXT, label INTEGER, score REAL, PRIMARY KEY(job,id))')

    def bind(self, job, identity):
        value = digest(identity)
        old = self.db.execute('SELECT identity FROM jobs WHERE job=?', (job,)).fetchone()
        if old and old[0] != value:
            raise ValueError(f'Frozen input identity changed for {job}; use a new output root')
        with self.db:
            self.db.execute('INSERT OR IGNORE INTO jobs VALUES (?,?)', (job, value))

    def get(self, job):
        return {r[0]: (r[1], r[2]) for r in self.db.execute('SELECT id,label,score FROM scores WHERE job=?', (job,))}

    def put(self, job, rows):
        rows = list(rows)
        if any(not math.isfinite(float(score)) or label not in (0, 1) for _, label, score in rows):
            raise ValueError('Nonfinite score/invalid label')
        with self.db:
            self.db.executemany('INSERT INTO scores VALUES (?,?,?,?)', [(job, i, y, float(s)) for i, y, s in rows])

    def export(self, job, path):
        table(path, (dict(utterance_id=i, spoof_label=y, spoof_score=s) for i, (y, s) in sorted(self.get(job).items())))

    def close(self):
        self.db.close()


def load_scores(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        result = {}
        for row in csv.DictReader(f):
            i = row['utterance_id']
            if i in result:
                raise ValueError(f'Duplicate score: {i}')
            score = float(row.get('spoof_score', row.get('spoof_probability', 'nan')))
            label = int(float(row['spoof_label']))
            if not math.isfinite(score) or label not in (0, 1):
                raise ValueError('Nonfinite score/invalid label')
            result[i] = (label, score)
    return result


def check_scores(scores, rows):
    if set(scores) != {r['id'] for r in rows}:
        raise ValueError('Score IDs do not exactly match the requested partition')
    if any(scores[r['id']][0] != r['label'] for r in rows):
        raise ValueError('Score/protocol label mismatch')


def metrics(scores, rows):
    import numpy as np
    from sklearn.metrics import roc_curve, roc_auc_score
    check_scores(scores, rows)
    y = np.array([r['label'] for r in rows])
    s = np.array([scores[r['id']][1] for r in rows])
    fpr, tpr, thresholds = roc_curve(y, s)
    k = int(np.nanargmin(np.abs(fpr - (1-tpr))))
    threshold = float(thresholds[k])
    return dict(n=len(y), eer=float((fpr[k]+1-tpr[k])/2), roc_auc=float(roc_auc_score(y, s)),
                eer_threshold=threshold if math.isfinite(threshold) else None)


def inventory(cfg):
    entries = []
    base = cfg['base']
    for method in ('dense', 'final', 'global'):
        for seed in OLD_SEEDS:
            path = Path(base['paths']['checkpoint_root']) / base['checkpoints'][method].format(seed=seed)
            entries.append(dict(id=f'{method}{seed}', family=method, seed=seed, group='historical_main',
                protocol_id='historical_original', checkpoint=str(path),
                format='dense_state_dict' if method == 'dense' else 'full_model',
                profile='full_attention', preprocessing={},
                feature_cache=base['evaluation']['feature_cache']))
    roots = [Path(p) for p in base['evaluation']['revision_roots']]
    roots += [Path(base['paths']['output_root']) / 'fresh_calibration_v1']
    seen = set()
    for root in roots:
        for p in sorted(root.glob('*/configuration.json')):
            if p.resolve() in seen or not (p.parent/'complete.json').exists():
                continue
            seen.add(p.resolve())
            saved = read_json(p)
            r = saved['run']
            if r['group'] == 'calibration_size':
                continue
            family = {'additional_dense': 'dense', 'additional_final': 'final', 'additional_global': 'global'}.get(r['group'], r['group'])
            entries.append(dict(id=r['id'], family=family, seed=r['seed'], group=r['group'], run=r,
                protocol_id=r.get('study', 'revision_26'), directory=str(p.parent),
                configuration_hash=saved['hash'], checkpoint=str(p.parent/'selected_full_model.pt'),
                format='full_model', profile='full_attention', preprocessing={},
                feature_cache=base['evaluation']['feature_cache']))
    entries += cfg.get('extra_models', [])
    for e in entries:
        e['available'] = Path(e['checkpoint']).is_file()
        e['checkpoint_sha256'] = sha(e['checkpoint']) if e['available'] else None
    ids = [e['id'] for e in entries]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate model IDs/configuration hashes; specify unambiguous revision_roots')
    return entries
