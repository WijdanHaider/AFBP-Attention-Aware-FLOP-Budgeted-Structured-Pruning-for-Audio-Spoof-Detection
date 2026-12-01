"""Collect five-seed clean/codec/deployment summaries; no inference or training."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics as st
import math
import zipfile
from finish_core import table,write_json,read_json


def summary(rows,keys,metrics):
    groups=defaultdict(list)
    for row in rows:groups[tuple(row[k] for k in keys)].append(row)
    result=[]
    for key,group in sorted(groups.items()):
        seeds=[r['seed'] for r in group]
        if len(seeds)!=len(set(seeds)):raise ValueError(f'Duplicate training seeds: {key}')
        out=dict(zip(keys,key),n_training_seeds=len(seeds),seeds=sorted(seeds),complete_five_seed=len(seeds)==5)
        for metric in metrics:
            values=[r[metric] for r in group]
            out[metric+'_mean']=st.mean(values)
            out[metric+'_sample_sd']=st.stdev(values) if len(values)>1 else None
        result.append(out)
    return result


def collect(root,scope='main'):
    from five_seed_plan import targets
    requested={r['group'] for r in targets(scope)}
    clean=[read_json(p) for p in sorted((root/'clean_evaluation').glob('*/report.json'))]
    clean=[r for r in clean if r['group'] in requested]
    if not clean:raise RuntimeError('No clean evaluations found')
    protocol_ids={r['identity']['protocol']['sha256'] for r in clean}
    cache_ids={r['identity']['feature_cache_sha256'] for r in clean}
    if len(protocol_ids)!=1 or len(cache_ids)!=1:raise ValueError('Mixed clean evaluation protocols/caches')
    table(root/'summary_clean_seed_level.csv',clean)
    summaries=summary(clean,['group'],['eer_percent','roc_auc','parameters','flops'])
    table(root/'summary_clean_five_seed.csv',summaries)
    by_group=defaultdict(dict)
    for row in clean:by_group[row['group']][row['seed']]=row
    paired=[]
    for reference in ('global','dense','continuation','uniform'):
        a,b=by_group['final'],by_group[reference]
        seeds=sorted(a.keys()&b.keys())
        for metric,multiplier in [('eer',100),('roc_auc',1)]:
            differences=[(a[s][metric]-b[s][metric])*multiplier for s in seeds]
            if not differences:continue
            n=len(differences);mean=st.mean(differences)
            margin=2.7764451051977987*st.stdev(differences)/math.sqrt(n) if n==5 else None
            paired.append(dict(comparison='final_minus_'+reference,metric='eer_percentage_points' if metric=='eer' else metric,
                n_training_seeds=n,seeds=seeds,paired_differences=differences,mean_difference=mean,
                ci95_lower=mean-margin if margin is not None else None,
                ci95_upper=mean+margin if margin is not None else None,
                interval='two-sided paired Student-t interval across five seed differences; df=4' if n==5 else 'not computed: five matched seeds required'))
    table(root/'summary_paired_seed_differences.csv',paired)
    codec=[]
    for path in sorted((root/'deployment_and_codecs'/'scores').glob('*/report.json')):
        row=read_json(path)
        if row['split']!='codec_subset':continue
        codec.append(dict(group=row['family'],seed=row['seed'],condition=row['condition'],
                          eer_percent=row['metrics']['eer']*100,roc_auc=row['metrics']['roc_auc']))
    if codec:table(root/'summary_codec_five_seed.csv',summary(codec,['group','condition'],['eer_percent','roc_auc']))
    bench=[]
    for path in sorted((root/'deployment_and_codecs'/'benchmarks').glob('*/report.json')):
        row=read_json(path)
        for m in row['summary']:
            bench.append(dict(group=row['family'],seed=row['seed'],device=row['device'],mode=m['mode'],
                              p50_ms=m['p50_ms'],p95_ms=m['p95_ms'],mean_rtf=m['mean_rtf']))
    if bench:table(root/'summary_deployment_five_seed.csv',summary(bench,['group','device','mode'],['p50_ms','p95_ms','mean_rtf']))
    write_json(root/'summary_coverage.json',dict(clean=summaries,paired=paired,
        incomplete_clean_groups=[r['group'] for r in summaries if not r['complete_five_seed']],
        scope=scope,expected_in_house_settings=len(requested),completed_clean_settings=len(summaries),
        all_clean_settings_complete=len(summaries)==len(requested) and all(r['complete_five_seed'] for r in summaries),
        external_aasist='Released single-checkpoint reference; retain original report separately'))
    print(f'Summarized {len(clean)} clean seed-level results across {len(summaries)} settings. Check summary_coverage.json.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--root',type=Path)
    source.add_argument('--config',type=Path,help='Resolve the results root from the existing machine YAML')
    p.add_argument('--archive',type=Path)
    p.add_argument('--scope',choices=['main','agreed','all'],default='main')
    a=p.parse_args()
    if a.config:
        from run import configuration
        a.root=Path(configuration(a.config)['paths']['output_root']).parent/'outputs_five_seed'
    collect(a.root,a.scope)
    if a.archive:
        if a.archive.exists():raise FileExistsError('Choose a new archive filename')
        with zipfile.ZipFile(a.archive,'x',zipfile.ZIP_DEFLATED) as z:
            for path in sorted(a.root.rglob('*')):
                if path.is_file() and path.suffix in ('.json','.csv','.log'):
                    z.write(path,path.relative_to(a.root))
        print(a.archive)


if __name__=='__main__':main()
