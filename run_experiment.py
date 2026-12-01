"""Paper-focused entry point: final AFBP, reported internal ablations and controls."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
EXPERIMENTS=('cache','dense','afbp','fixed_unweighted','fixed_attention',
             'global_unweighted','fixed_l1','global_l1','fixed_snip','global_snip','fixed_taylor','main_comparison')


def commands(experiment,data,cache,output,seeds):
    common=['--data-dir',str(data),'--full-feature-cache',str(cache),'--seeds',*[str(s) for s in seeds]]
    dense=output/'dense'
    if experiment=='cache':
        return [['build_full_mel_cache.py','--data-dir',str(data),'--output',str(cache)]]
    if experiment=='dense':
        return [['run_attention_pooling_experiment.py','--stage','dense','--results-dir',str(dense),*common]]
    if experiment=='fixed_attention':
        return [['run_attention_aware_afbp_experiment.py','--source-results-dir',str(dense),
                 '--results-dir',str(output/'fixed_attention'),*common]]
    fixed={'fixed_unweighted':'afbp','fixed_l1':'l1norm','fixed_snip':'snip','fixed_taylor':'taylor'}
    if experiment in fixed:
        return [['run_attention_pooling_experiment.py','--stage','pruners','--results-dir',str(dense),
                 '--pruners',fixed[experiment],*common]]
    global_methods={'afbp':'matched_flop_global_attention_afbp','global_unweighted':'global_afbp',
                    'global_l1':'global_l1norm','global_snip':'global_snip'}
    if experiment in global_methods:
        return [['run_global_attention_afbp_experiment.py','--source-results-dir',str(dense),
                 '--results-dir',str(output/experiment),'--method',global_methods[experiment],*common]]
    if experiment=='main_comparison':
        return [cmd for name in ('dense','afbp','fixed_unweighted','fixed_attention','global_unweighted',
                'fixed_l1','global_l1','fixed_snip','global_snip','fixed_taylor')
                for cmd in commands(name,data,cache,output,seeds)]
    raise ValueError(experiment)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=EXPERIMENTS,default='afbp')
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('outputs'))
    p.add_argument('--seeds',nargs='+',type=int,default=[42,123,2024,777,2025])
    p.add_argument('--print-commands',action='store_true',help='Show commands without running them')
    a=p.parse_args()
    if len(a.seeds)!=len(set(a.seeds)):
        p.error('Seeds must be unique')
    for cmd in commands(a.experiment,a.data_dir.resolve(),a.cache.resolve(),a.output.resolve(),a.seeds):
        args=[sys.executable,str(ROOT/'experiments'/cmd[0]),*cmd[1:]]
        print(subprocess.list2cmdline(args),flush=True)
        if not a.print_commands:
            subprocess.run(args,cwd=ROOT/'experiments',check=True)


if __name__=='__main__':
    main()
