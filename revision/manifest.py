"""Dependency-free, fixed 26-run reviewer manifest."""
import hashlib
import json

FINAL = 'matched_flop_global_attention_afbp'
GLOBAL = 'global_afbp'
OLD_SEEDS = (42, 123, 2024)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def manifest():
    runs = []

    def add(group, seed, kind='prune', **overrides):
        run = dict(group=group, seed=seed, kind=kind, method=FINAL,
                   epochs=25, lr=1e-5, batch_size=32, weight_decay=1e-4,
                   scheduler=None, gradient_weight=0.6, variance_weight=0.4,
                   retention_fraction=0.25, minimum_channels=8,
                   target_reduction=0.3788588162772679, tolerance=0.005,
                   calibration_size=640, calibration_composition='natural',
                   moment_weights='learned', exploratory=seed == 123 and group in {
                       'weights', 'floor', 'calibration_size', 'calibration_composition'})
        run.update(overrides)
        run['id'] = f'{len(runs)+1:02d}_{group}_seed{seed}'
        run['dense_source'] = ('ImageNet1K_V1' if kind == 'dense' else
            f'new_dense_seed{seed}' if seed in (777, 2025) else f'existing_dense_seed{seed}')
        runs.append(run)

    for seed in OLD_SEEDS:
        add('continuation', seed, 'continuation', method='attention_pooling')
    for seed in (777, 2025):
        add('additional_dense', seed, 'dense', method='attention_pooling', lr=1e-3)
        add('additional_final', seed)
        add('additional_global', seed, method=GLOBAL)
    for seed in OLD_SEEDS:
        add('uniform_moments', seed, moment_weights='uniform')
    for g, v in ((1., 0.), (0., 1.), (.5, .5)):
        add('weights', 123, gradient_weight=g, variance_weight=v)
    for floor in (.125, .5):
        add('floor', 123, retention_fraction=floor)
    for target in (.2, .5):
        for seed in OLD_SEEDS:
            add('budget', seed, target_reduction=target)
    for count in (160, 1280):
        add('calibration_size', 123, calibration_size=count)
    add('calibration_composition', 123, calibration_composition='balanced')
    assert len(runs) == 26
    return runs


if __name__ == '__main__':
    print(json.dumps(manifest(), indent=2))
