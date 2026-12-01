"""Reference checks and paper-ready summaries, with replication scopes explicit."""
from collections import defaultdict
from pathlib import Path
import math
import shutil
import statistics
from finish_core import read_json, write_json, table, sha, load_scores, metrics, digest


def references(cfg, entries):
    output = Path(cfg['output_root'])/'reference_audit'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    fresh = next((e for e in entries if e['id'] == 'fresh_default_640'), None)
    if fresh:
        base = Path(fresh['directory']).parent
        for path in list(base.glob('calibration*json')) + list(base.glob('*calibration_manifest.json')):
            shutil.copy2(path, output/path.name)
    for entry in entries:
        if 'directory' not in entry: continue
        directory = Path(entry['directory'])
        dest = output/entry['id']
        dest.mkdir(exist_ok=True)
        for name in ('configuration.json', 'environment.json', 'starting_checkpoint.json', 'calibration.json',
                     'complete.json', 'pruning.json', 'stage_timing.json'):
            if (directory/name).is_file(): shutil.copy2(directory/name, dest/name)
    try:
        default_config = read_json(Path(fresh['directory'])/'configuration.json')
        default_cal = read_json(Path(fresh['directory'])/'calibration.json')
        default_source = read_json(Path(fresh['directory'])/'starting_checkpoint.json')
    except Exception as exc:
        write_json(output/'eligibility.json', dict(status='unresolved', reason=str(exc), historical_provenance_verified=False))
        return []
    reference_rows = default_cal['utterances']
    fields_by_group = dict(weights={'gradient_weight', 'variance_weight'}, floor={'retention_fraction'},
        fresh_calibration={'calibration_size'}, calibration_composition={'calibration_composition'},
        uniform_moments={'moment_weights'}, budget={'target_reduction'})
    for entry in entries:
        if entry.get('seed') != 123 or entry['id'] == fresh['id'] or entry['group'] not in fields_by_group:
            continue
        result = dict(id=entry['id'], group=entry['group'], reference_id=fresh['id'], historical_provenance_verified=False)
        try:
            directory = Path(entry['directory'])
            config = read_json(directory/'configuration.json')
            calibration = read_json(directory/'calibration.json')
            source = read_json(directory/'starting_checkpoint.json')
            left, right = default_config['run'], config['run']
            exempt = fields_by_group[entry['group']] | {'id', 'group', 'study', 'exploratory'}
            diffs = sorted(k for k in set(left) | set(right) if k not in exempt and left.get(k) != right.get(k))
            old = calibration['utterances']
            mapping = {r['utterance_id']: r for r in old}
            shared = [r for r in reference_rows if r['utterance_id'] in mapping]
            if entry['group'] == 'calibration_composition':
                crop_check = bool(shared) and all(mapping[r['utterance_id']] == r for r in shared)
                design = 'natural versus balanced: different IDs expected; shared crop consistency checked'
                class_check = calibration['class_counts'] == {'0': 320, '1': 320}
            elif entry['group'] == 'fresh_calibration':
                n = min(len(old), len(reference_rows))
                crop_check = old[:n] == reference_rows[:n]
                design = 'nested natural calibration sizes; common prefix IDs/crops checked'
                class_check = calibration['composition'] == 'natural'
            else:
                crop_check = old == reference_rows
                design = 'same natural 640 IDs/labels/crops'
                class_check = calibration['composition'] == 'natural'
            auth_left = {k: v for k, v in default_config['code'].items() if k.replace('\\', '/').startswith('authoritative/')}
            auth_right = {k: v for k, v in config['code'].items() if k.replace('\\', '/').startswith('authoritative/')}
            checks = dict(same_original_dense=source['sha256'] == default_source['sha256'],
                same_features=default_config['inputs']['feature_cache']['sha256'] == config['inputs']['feature_cache']['sha256'],
                same_protocols=all(default_config['inputs'][s]['sha256'] == config['inputs'][s]['sha256'] for s in ('train', 'dev')),
                same_authoritative_code=bool(auth_left) and auth_left == auth_right,
                same_precision=all(default_config['environment'].get(k) == config['environment'].get(k) for k in
                                   ('dtype', 'amp', 'matmul_tf32', 'cudnn_tf32')),
                same_training_loader=default_config['machine_config']['loader'] == config['machine_config']['loader'],
                only_intended_factor_changed=not diffs, crop_relationship=crop_check, composition=class_check,
                reference_size=len(reference_rows) == 640)
            result.update(eligible=all(checks.values()), checks=checks, unexpected_configuration_differences=diffs,
                          design=design, shared_utterances=len(shared), other_calibration_size=len(old))
        except Exception as exc:
            result.update(eligible=False, error=str(exc))
        records.append(result)
    write_json(output/'eligibility.json', dict(reference_id=fresh['id'], comparisons=records,
        historical_provenance_verified=False, interpretation='Comparability against recorded artifacts, not independent historical recovery'))
    table(output/'eligibility.csv', records)
    return records


def mean_sd(values):
    return dict(mean=statistics.mean(values) if values else None,
                sample_sd=statistics.stdev(values) if len(values)>1 else None, n=len(values))


def paired_seed_ci(differences):
    n = len(differences)
    if n < 2: return dict(n=n, mean=None, low=None, high=None)
    critical = {2: 12.7062047364, 3: 4.3026527297, 4: 3.1824463053, 5: 2.7764451052}.get(n)
    if critical is None:
        from scipy.stats import t
        critical = float(t.ppf(.975, n-1))
    mean = statistics.mean(differences)
    margin = critical*statistics.stdev(differences)/math.sqrt(n)
    return dict(n=n, mean=mean, low=mean-margin, high=mean+margin,
                method='95% Student t interval on matched-seed AFBP-minus-unweighted EER differences; seed is unit; small-n caveat')


def analyze(cfg, entries, eval_rows, dev_rows, budget=None):
    output = Path(cfg['output_root'])
    tables = output/'tables'
    tables.mkdir(exist_ok=True)
    lookup = {e['id']: e for e in entries}
    reports = []
    for path in sorted((output/'scores').glob('*/report.json')):
        r = read_json(path)
        r['_path'] = str(path.parent)
        reports.append(r)
    flat = []
    full = {}
    codecs = {}
    for report in reports:
        row = dict(model_id=report['id'], family=report['family'], seed=report.get('seed'),
            split=report['split'], condition=report['condition'], **report['metrics'],
            **report.get('complexity', {}), checkpoint_sha256=report['checkpoint_sha256'])
        flat.append(row)
        if row['split'] == 'eval': full[row['model_id']] = row
        if row['split'] == 'codec_subset': codecs[(row['model_id'], row['condition'])] = row
    table(tables/'all_metrics.csv', flat)
    for n, seeds in [(3, (42, 123, 2024)), (5, (42, 123, 2024, 777, 2025))]:
        rows = []
        paired = defaultdict(dict)
        for family in ('dense', 'final', 'global'):
            models = [e for e in entries if e['family'] == family and e.get('seed') in seeds and e['group'] in
                      ('historical_main', 'additional_dense', 'additional_final', 'additional_global')]
            measured = [full[e['id']] for e in models if e['id'] in full]
            m = mean_sd([r['eer']*100 for r in measured])
            auc = mean_sd([r['roc_auc'] for r in measured])
            rows.append(dict(family=family, target_seed_count=n, seeds=[r['seed'] for r in measured],
                actual_n=m['n'], status='complete' if m['n'] == n else 'incomplete_do_not_call_n_seed_result',
                eer_percent_mean=m['mean'], eer_percent_sample_sd=m['sample_sd'], auc_mean=auc['mean'], auc_sample_sd=auc['sample_sd'],
                protocol='historical original checkpoints for old seeds; independently trained additional seeds'))
            for r in measured: paired[r['seed']][family] = r['eer']*100
        table(tables/f'main_{n}_seed.csv', rows)
        differences = [v['final']-v['global'] for v in paired.values() if 'final' in v and 'global' in v]
        table(tables/f'paired_seed_ci_{n}.csv', [dict(target_seed_count=n, **paired_seed_ci(differences),
            positive_difference='AFBP worse EER', paired_seeds=[s for s,v in paired.items() if 'final' in v and 'global' in v])])
        pair_rows=[]
        for seed in seeds:
            final=next((full[e['id']] for e in entries if e['family']=='final' and e.get('seed')==seed and e['id'] in full
                        and e['group'] in ('historical_main','additional_final')),None)
            glob=next((full[e['id']] for e in entries if e['family']=='global' and e.get('seed')==seed and e['id'] in full
                       and e['group'] in ('historical_main','additional_global')),None)
            if final and glob:
                pair_rows.append(dict(seed=seed,afbp_eer_percent=final['eer']*100,unweighted_eer_percent=glob['eer']*100,
                    eer_delta_percentage_points=(final['eer']-glob['eer'])*100,
                    afbp_auc=final['roc_auc'],unweighted_auc=glob['roc_auc'],auc_delta=final['roc_auc']-glob['roc_auc']))
        table(tables/f'paired_differences_{n}_seed.csv',pair_rows)
        auc_ci=paired_seed_ci([r['auc_delta'] for r in pair_rows])
        if 'method' in auc_ci: auc_ci['method']=auc_ci['method'].replace('EER','ROC-AUC')
        table(tables/f'paired_auc_ci_{n}_seed.csv',[dict(target_seed_count=n,**auc_ci,positive_difference='AFBP better ROC-AUC')])
    codec_rows = []
    for (model, condition), row in codecs.items():
        clean = codecs.get((model, 'clean'))
        codec_rows.append(dict(row, clean_relative_eer_percentage_points=(row['eer']-clean['eer'])*100 if clean else None,
            clean_relative_auc_change=row['roc_auc']-clean['roc_auc'] if clean else None,
            clean_reference='same fixed class-balanced subset; independently recomputed waveform features'))
    table(tables/'codec_conditions.csv', codec_rows)
    codec_summary = []
    for family in ('dense', 'final', 'global', 'aasist'):
        for condition in ('clean', 'mp3_32', 'mp3_64', 'opus_16', 'opus_32'):
            group = [r for r in codec_rows if r['family'] == family and r['condition'] == condition]
            if not group: continue
            m = mean_sd([r['eer']*100 for r in group])
            degradation = mean_sd([r['clean_relative_eer_percentage_points'] for r in group if r['clean_relative_eer_percentage_points'] is not None])
            codec_summary.append(dict(family=family, condition=condition, eer_percent_mean=m['mean'],
                eer_percent_sample_sd=m['sample_sd'], seed_count=m['n'], seeds=[r['seed'] for r in group],
                clean_delta_percentage_points_mean=degradation['mean'], clean_delta_percentage_points_sample_sd=degradation['sample_sd'],
                replication='one released checkpoint' if family=='aasist' else 'matched training seeds',
                description='codec robustness on ASVspoof 2019 LA; not cross-dataset generalization'))
    table(tables/'codec_mean_sd.csv', codec_summary)
    paired_codec=[]
    paired_codec_ci=[]
    for condition in ('clean','mp3_32','mp3_64','opus_16','opus_32'):
        deltas=[]
        for seed in (42,123,2024):
            left=codecs.get((f'final{seed}',condition))
            right=codecs.get((f'global{seed}',condition))
            if not left or not right: continue
            delta=(left['eer']-right['eer'])*100
            deltas.append(delta)
            paired_codec.append(dict(condition=condition,seed=seed,afbp_eer_percent=left['eer']*100,
                unweighted_eer_percent=right['eer']*100,afbp_minus_unweighted_percentage_points=delta))
        paired_codec_ci.append(dict(condition=condition,target_seed_count=3,**paired_seed_ci(deltas),
            unit='matched training seeds on identical codec subset',positive_difference='AFBP worse EER'))
    table(tables/'codec_paired_seed_differences.csv',paired_codec)
    table(tables/'codec_paired_seed_ci.csv',paired_codec_ci)
    sensitivity = []
    for entry in entries:
        if entry['id'] not in full or entry['group'] in ('historical_main', 'additional_dense', 'additional_final', 'additional_global'):
            continue
        sensitivity.append(dict(full[entry['id']], group=entry['group'], run_settings=entry.get('run'),
            replication='single seed123 sensitivity' if entry['seed']==123 else 'component seed',
            reference_id=(f'dense{entry["seed"]}' if entry['group']=='continuation' else
                          'fresh_default_640' if entry['seed']==123 else f'final{entry["seed"]}'),
            reference_status='check per-run eligibility; historical calibration provenance not independently recovered',
            eligibility_file='reference_audit/eligibility.json'))
    table(tables/'calibration_component_retention_budget_sensitivity.csv', sensitivity)
    for name,groups in [('calibration',{'fresh_calibration','calibration_composition'}),
                        ('component',{'weights','uniform_moments'}),('retention',{'floor'}),('budget',{'budget'})]:
        selected=[r for r in sensitivity if r['group'] in groups]
        table(tables/f'{name}_sensitivity.csv',selected)
        grouped=defaultdict(list)
        for r in selected:
            settings=r['run_settings'] or {}
            factor={k:settings.get(k) for k in ('gradient_weight','variance_weight','moment_weights',
                    'retention_fraction','target_reduction','calibration_size','calibration_composition')}
            grouped[(r['group'],digest(factor))].append((r,factor))
        summaries=[]
        for (group,_),items in grouped.items():
            m=mean_sd([r['eer']*100 for r,factor in items])
            summaries.append(dict(group=group,factor=items[0][1],seed_count=m['n'],
                seeds=[r['seed'] for r,factor in items],eer_percent_mean=m['mean'],eer_percent_sample_sd=m['sample_sd']))
        table(tables/f'{name}_sensitivity_mean_sd.csv',summaries)
    # Operational thresholds are chosen ONLY from full official development scores.
    threshold_rows, attacks = [], []
    for report in reports:
        if report['split'] not in ('eval', 'codec_subset'): continue
        dev = next((r for r in reports if r['id']==report['id'] and r['split']=='dev'), None)
        threshold = dev['metrics']['eer_threshold'] if dev else None
        threshold_rows.append(dict(id=report['id'], split=report['split'], condition=report['condition'],
            dev_selected_threshold=threshold, status='available' if threshold is not None else 'missing_development_scores',
            selection='nearest-ROC-crossing development EER; evaluation labels never used for operational threshold'))
        rows = eval_rows if report['split']=='eval' else read_json(output/'manifests/subset.json')['rows']
        scores = load_scores(Path(report['_path'])/'scores.csv')
        genuine = [r for r in rows if not r['label']]
        genuine_reject = sum(scores[r['id']][1] >= threshold for r in genuine)/len(genuine) if threshold is not None else None
        threshold_rows[-1].update(genuine_false_rejection=genuine_reject,genuine_count=len(genuine))
        for attack in sorted({r['attack'] for r in rows if r['label']}):
            spoof = [r for r in rows if r['attack']==attack and r['label']]
            combined = genuine + spoof
            sub_scores = {r['id']: scores[r['id']] for r in combined}
            metric = metrics(sub_scores, combined)
            attacks.append(dict(id=report['id'], family=report['family'], seed=report.get('seed'), split=report['split'],
                condition=report['condition'], attack=attack, genuine_count=len(genuine), spoof_count=len(spoof),
                attack_eer=metric['eer'], genuine_false_rejection_at_dev_threshold=genuine_reject,
                attack_spoof_acceptance_at_dev_threshold=(sum(scores[r['id']][1] < threshold for r in spoof)/len(spoof)) if threshold is not None else None,
                threshold=threshold, threshold_source='official dev only' if threshold is not None else 'unavailable',
                genuine_pool='common genuine pool reused for every attack; attack estimates not independent'))
    table(tables/'development_thresholds.csv', threshold_rows)
    table(tables/'attack_specific.csv', attacks)
    costs = []
    for e in entries:
        if 'directory' not in e: continue
        p = Path(e['directory'])/'stage_timing.json'
        if p.exists():
            timing = read_json(p)
            reused = timing.get('score_components_reused')
            costs.append(dict(id=e['id'], **timing, actual_scoring_seconds=None if reused else timing.get('score_computation_or_cache_load_seconds'),
                cost_interpretation='cache-hit load time, not scoring' if reused else 'recorded original scoring; separate from feature-cache load'))
    table(tables/'saved_pruning_costs.csv', costs)
    bench_rows = []
    for path in (output/'benchmarks').glob('*/report.json'):
        r = read_json(path)
        for s in r['summary']:
            bench_rows.append(dict(model_id=r['model_id'], family=r['family'],device=r['device'], **s,
                **r['complexity'], cpu_rss_peak_bytes=r['cpu_rss_peak_bytes'],
                gpu_peak_allocated_bytes=r['gpu_peak_allocated_bytes'], gpu_peak_reserved_bytes=r['gpu_peak_reserved_bytes']))
    table(tables/'deployment.csv', bench_rows)
    deployment_groups=defaultdict(list)
    for r in bench_rows:
        e=lookup.get(r['model_id'],{})
        target=e.get('run',{}).get('target_reduction') if e.get('group')=='budget' else None
        deployment_groups[(r['family'],target,r['device'],r['mode'])].append(r)
    deployment_summary=[]
    for (family,target,device,mode),group in deployment_groups.items():
        p50=mean_sd([r['p50_ms'] for r in group]); p95=mean_sd([r['p95_ms'] for r in group])
        deployment_summary.append(dict(family=family,budget_target=target,device=device,mode=mode,
            actual_checkpoint_count=p50['n'],seeds=[r.get('training_seed') for r in group],
            p50_ms_mean=p50['mean'],p50_ms_sample_sd=p50['sample_sd'],
            p95_ms_mean=p95['mean'],p95_ms_sample_sd=p95['sample_sd'],
            replication='one released checkpoint' if family=='aasist' else 'training seeds; timing repetitions already reduced within utterances'))
    table(tables/'deployment_mean_sd.csv',deployment_summary)
    if cfg.get('bootstrap_repetitions', 0):
        utterance_ci(cfg, codecs, output, budget)
    coverage(cfg, entries, reports, bench_rows, output)
    make_plots(flat, codec_summary, bench_rows, tables, output)
    paper_ready(tables,codec_summary)
    with (tables/'README.md').open('w', encoding='utf-8') as f:
        f.write('Tables retain all measured outcomes. EER is a fraction unless the column says percent.\n\n'
                'Three-seed and five-seed results are separate. SD uses n-1. Across-seed intervals use matched training seeds; '
                'utterance bootstrap intervals condition on one fixed checkpoint pair and do not estimate training variability.\n\n'
                'Attack-specific EER uses each attack and the same genuine pool. Operational false rejection/spoof acceptance use '
                'the development-selected threshold. AASIST-L is one released checkpoint. Archived Taylor is fixed allocation and '
                'has not been verified with the current evaluator. No evaluation outcome controls configuration or condition selection.\n')


def paper_ready(tables,codec_summary):
    import csv
    def fmt(mean,sd,digits=3):
        if mean in ('',None): return 'unavailable'
        return f'{float(mean):.{digits}f} ± {float(sd):.{digits}f}' if sd not in ('',None) else f'{float(mean):.{digits}f} (single checkpoint)'
    parts=['# Evaluation tables\n','EER values below are percentages. SD is sample SD; incomplete sets are explicitly labeled.\n']
    for n in (3,5):
        parts += [f'## Main comparison — target {n} training seeds\n',
                  '| Method | EER (%) mean ± SD | ROC-AUC mean ± SD | Actual n | Status |',
                  '|---|---:|---:|---:|---|']
        with (tables/f'main_{n}_seed.csv').open(newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f):
                parts.append(f'| {r["family"]} | {fmt(r["eer_percent_mean"],r["eer_percent_sample_sd"])} | '
                             f'{fmt(r["auc_mean"],r["auc_sample_sd"],4)} | {r["actual_n"]} | {r["status"]} |')
        parts.append('')
    parts += ['## Codec robustness on the fixed subset\n','| Method | Condition | EER (%) mean ± SD | n | Clean-relative EER change (pp) |',
              '|---|---|---:|---:|---:|']
    for r in codec_summary:
        parts.append(f'| {r["family"]} | {r["condition"]} | {fmt(r["eer_percent_mean"],r["eer_percent_sample_sd"])} | '
                     f'{r["seed_count"]} | {fmt(r["clean_delta_percentage_points_mean"],r["clean_delta_percentage_points_sample_sd"])} |')
    parts += ['','AASIST-L is one released checkpoint. Codec results are not cross-dataset generalization. '
              'See reference eligibility and reviewer coverage before making controlled-comparison claims.']
    (tables/'paper_ready_tables.md').write_text('\n'.join(parts)+'\n',encoding='utf-8')


def utterance_ci(cfg, codecs, output, budget):
    import numpy as np
    pairs = [e for e in read_json(output/'inventory.json') if e['family'] in ('final', 'global') and e.get('seed')==123 and e['group']=='historical_main']
    if len(pairs)!=2 or any((e['id'], 'clean') not in codecs for e in pairs): return
    if budget: budget.check(120)
    rows = read_json(output/'manifests/subset.json')['rows']
    score_maps = {e['family']: load_scores(output/'scores'/f'{e["id"]}__codec_subset__clean'/'scores.csv') for e in pairs}
    # Paired class-stratified resampling; both models always receive identical sampled IDs.
    rng = np.random.default_rng(cfg['sampling_seed'])
    groups = [[r for r in rows if r['label']==c] for c in (0, 1)]
    deltas = []
    from sklearn.metrics import roc_curve
    def eer(y, s):
        fp,tp,_ = roc_curve(y,s)
        k = np.argmin(abs(fp-(1-tp)))
        return (fp[k]+1-tp[k])/2
    for _ in range(cfg['bootstrap_repetitions']):
        if budget: budget.check(reserve=False)
        sample = [g[int(i)] for g in groups for i in rng.integers(0, len(g), len(g))]
        y = [r['label'] for r in sample]
        deltas.append(float(eer(y,[score_maps['final'][r['id']][1] for r in sample])-
                            eer(y,[score_maps['global'][r['id']][1] for r in sample])))
    write_json(output/'tables/paired_utterance_uncertainty.json', dict(seed=123, condition='same-subset clean',
        repetitions=len(deltas), percentile_ci95=[float(v) for v in np.percentile(deltas,[2.5,97.5])],
        unit='paired class-stratified utterance resamples; fixed checkpoints, not training seeds',
        delta='AFBP-minus-unweighted EER fraction; positive means AFBP worse'))


def coverage(cfg, entries, reports, benchmarks, output):
    comparisons = read_json(output/'reference_audit/eligibility.json') if (output/'reference_audit/eligibility.json').exists() else {}
    main = [e for e in entries if e['group']=='historical_main']
    checks = [dict(item='reference comparability', resolved=bool(comparisons.get('comparisons')) and all(r.get('eligible') for r in comparisons['comparisons']),
                   detail='See per-comparison checks; historical provenance is never declared recovered'),
              dict(item='historical clean 3x3 models', resolved=all(any(r['id']==e['id'] and r['split']=='eval' for r in reports) for e in main),
                   detail='Missing checkpoints and reused provenance reported explicitly'),
              dict(item='own-model codec robustness', resolved=all(any(r['id']==e['id'] and r['split']=='codec_subset' and r['condition']==c for r in reports)
                   for e in main for c in ('clean','mp3_32','mp3_64','opus_16','opus_32')), detail='Fixed balanced subset; not cross-dataset testing'),
              dict(item='AASIST-L full clean', resolved=any(r['family']=='aasist' and r['split']=='eval' for r in reports), detail='One official released checkpoint'),
              dict(item='deployment CPU and RTX', resolved=all(any(r['model_id']==e['id'] and r['device']==d for r in benchmarks)
                   for e in entries if e.get('benchmark') for d in ('cpu', cfg['base']['runtime']['device'])), detail='Sequential isolated worker; memory and timing scopes explicit'),
              dict(item='development-selected thresholds', resolved=all(any(r['id']==e['id'] and r['split']=='dev' for r in reports)
                   for e in entries if any(r['id']==e['id'] and r['split']=='eval' for r in reports)), detail='No evaluation-selected operational thresholds'),
              dict(item='Taylor comparator', resolved=False, detail='Existing archived fixed-allocation metrics included; current-evaluator verification unresolved'),
              dict(item='AASIST-L codec optional', resolved=all(any(r['family']=='aasist' and r['split']=='codec_subset' and r['condition']==c for r in reports)
                   for c in ('clean','mp3_32','mp3_64','opus_16','opus_32')), detail='Lowest priority; omission allowed by predeclared time budget')]
    comment_ids={'reference comparability':'R1.2 / R2.4 / R2.5','historical clean 3x3 models':'R2.1',
        'own-model codec robustness':'R2.6','AASIST-L full clean':'R1.3 / R2.7',
        'deployment CPU and RTX':'R1.4 / R2.8','development-selected thresholds':'R2.5',
        'Taylor comparator':'R2.7','AASIST-L codec optional':'supplementary optional'}
    for check in checks: check['reviewer_comment']=comment_ids.get(check['item'])
    checks += [dict(item=item,reviewer_comment=comment,resolved=False,detail='Manuscript edit/manual review remains outside this evaluation queue')
               for item,comment in [('Reliability wording and three/five-seed table integration','R2.1'),
                 ('Dense continuation versus original dense interpretation','R2.2'),
                 ('Budget/component/calibration interpretation and limitations','R2.3 / R2.4 / R2.5'),
                 ('Abstract latency scope and bold/table direction corrections','R1.4 / R1.5 / R2 minor'),
                 ('Method figure and equation presentation','R3.1 / R3.2'),
                 ('Recent references, terminology and reproducibility writeup','R3.3 / R2.8 / R2 minor')]]
    table(output/'tables/reviewer_coverage.csv', checks)
    write_json(output/'tables/reviewer_coverage.json', checks)


def make_plots(flat, codec_summary, benchmarks, tables, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plotdir = output/'plots'
    plotdir.mkdir(exist_ok=True)
    for key in ('parameters', 'flops'):
        fig, ax = plt.subplots(figsize=(7,4))
        for r in flat:
            if r['split']=='eval' and r.get(key) is not None:
                ax.scatter(r[key]/1e6, r['eer']*100, s=20)
                ax.annotate(r['model_id'], (r[key]/1e6,r['eer']*100), fontsize=5)
        ax.set(xlabel=f'{key} (millions; scope in tables)', ylabel='Evaluation EER (%)')
        fig.tight_layout(); fig.savefig(plotdir/f'eer_vs_{key}.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    for family in ('dense','final','global','aasist'):
        group = [r for r in codec_summary if r['family']==family]
        if group:
            ax.errorbar([r['condition'] for r in group],[r['eer_percent_mean'] for r in group],
                        yerr=[r['eer_percent_sample_sd'] or 0 for r in group], marker='o',label=family)
    ax.set(ylabel='Same-subset EER (%)', title='Codec robustness on ASVspoof 2019 LA')
    if codec_summary: ax.legend()
    fig.tight_layout(); fig.savefig(plotdir/'codec_robustness.png',dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7,4))
    lookup = {r['model_id']:r for r in flat if r['split']=='eval'}
    for r in benchmarks:
        if r['mode']=='waveform_to_decision' and r['model_id'] in lookup:
            ax.scatter(r['p50_ms'], lookup[r['model_id']]['eer']*100,
                       marker='x' if r['device']=='cpu' else 'o')
            ax.annotate(r['model_id']+' '+r['device'],(r['p50_ms'],lookup[r['model_id']]['eer']*100), fontsize=5)
    ax.set(xlabel='p50 waveform-to-decision latency (ms; CPU x / GPU o)',ylabel='Full-evaluation EER (%)')
    fig.tight_layout(); fig.savefig(plotdir/'eer_vs_latency.png',dpi=180); plt.close(fig)
