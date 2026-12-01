"""Five-seed targets and conservative reuse of completed reviewer runs."""
from pathlib import Path
import json
from manifest import FINAL, GLOBAL, manifest, digest

SEEDS = (42, 123, 2024, 777, 2025)
EXTRA = ('l1norm', 'snip', 'taylor', 'afbp', 'attention_afbp', 'global_l1norm', 'global_snip')
AGREED_GROUPS = set(EXTRA) | {'dense','final','global','continuation','uniform','budget20','budget50'}
KNOBS = ('seed', 'kind', 'method', 'epochs', 'lr', 'batch_size', 'weight_decay',
         'scheduler', 'gradient_weight', 'variance_weight', 'retention_fraction',
         'minimum_channels', 'target_reduction', 'tolerance', 'calibration_size',
         'calibration_composition', 'moment_weights')


def targets(scope='all'):
    base = dict(manifest()[4])
    result = []
    def add(label, seed, **kw):
        item = dict(base, seed=seed, group=label, exploratory=False, **kw)
        item['id'] = f'n5_{label}_seed{seed}'
        result.append(item)
    for seed in SEEDS:
        add('dense', seed, kind='dense', method='attention_pooling', lr=1e-3)
        add('final', seed, method=FINAL)
        add('global', seed, method=GLOBAL)
        for method in EXTRA:
            add(method, seed, method=method)
    if scope == 'main': return result
    for seed in SEEDS:
        add('continuation', seed, kind='continuation', method='attention_pooling')
        add('uniform', seed, moment_weights='uniform')
        for label, g, v in [('gradient', 1., 0.), ('variance', 0., 1.), ('equal_weights', .5, .5)]:
            add(label, seed, gradient_weight=g, variance_weight=v)
        for label, floor in [('floor0125', .125), ('floor05', .5)]:
            add(label, seed, retention_fraction=floor)
        for label, budget in [('budget20', .2), ('budget50', .5)]:
            add(label, seed, target_reduction=budget)
        for label, size in [('calib160', 160), ('calib1280', 1280)]:
            add(label, seed, calibration_size=size)
        add('balanced640', seed, calibration_composition='balanced')
        add('fresh640', seed)
    return [r for r in result if r['group'] in AGREED_GROUPS] if scope=='agreed' else result


def completed(cfg):
    roots = {Path(cfg['paths']['output_root'])}
    roots.update(Path(p) for p in cfg.get('evaluation', {}).get('revision_roots', []))
    found = []
    for root in sorted(roots):
        for path in sorted([*root.glob('*/configuration.json'), *root.glob('fresh_calibration_v1/*/configuration.json')]):
            if not (path.parent/'complete.json').is_file(): continue
            saved = json.loads(path.read_text(encoding='utf-8'))
            found.append((saved['run'], path.parent, saved))
    return found


def matching(target, candidates):
    for previous, directory, saved in candidates:
        if all(target[k] == previous.get(k) for k in KNOBS):
            if target['group'] == 'fresh640' and not (directory/'calibration.json').is_file():
                continue
            return dict(checkpoint=str(directory/'selected_full_model.pt'),
                        format='full_model', directory=str(directory),
                        configuration=str(directory/'configuration.json'),
                        reused_run_id=previous['id'])


def plan(cfg, scope='all'):
    candidates = completed(cfg)
    root = Path(cfg['paths']['checkpoint_root'])
    items = []
    for target in targets(scope):
        seed, label = target['seed'], target['group']
        source = None
        if seed in SEEDS[:3] and label in ('dense', 'final', 'global'):
            source = dict(checkpoint=str(root/cfg['checkpoints'][label].format(seed=seed)),
                          format='dense_state_dict' if label=='dense' else 'full_model',
                          provenance='existing historical input checkpoint')
        elif seed in SEEDS[:3] and label in EXTRA:
            source = dict(checkpoint=str(root/'five_seed_historical'/label/f'seed_{seed}'/'pruned_full_model.pt'),
                          format='full_model', provenance='user-supplied historical checkpoint; validated before evaluation')
        else:
            source = matching(target, candidates)
        # Never silently retrain a missing completed dense dependency.
        if label in ('dense', 'final', 'global') and source is None:
            raise RuntimeError(f'Cannot locate completed {label} seed {seed}; add its existing outputs root to evaluation.revision_roots')
        items.append(dict(run=target, action='reuse' if source else 'train', source=source))
    return dict(scope=scope, seeds=list(SEEDS), targets=len(items),
                new_training_runs=sum(x['action']=='train' for x in items), items=items)


def source_checkpoints(cfg):
    all_main = plan(cfg, 'main')['items']
    result = {}
    for item in all_main:
        if item['run']['group'] != 'dense': continue
        source = item['source']
        # Existing new dense runs save the state dictionary alongside the full model.
        result[item['run']['seed']] = (str(Path(source['directory'])/'selected.pth')
                                      if source.get('directory') else source['checkpoint'])
    return result
