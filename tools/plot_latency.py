"""Plot utterance-length latency and empirical latency distributions."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import statistics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['waveform_to_decision','cached_feature_forward'],default='waveform_to_decision')
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a new plot filename')
    series=[]
    for path in sorted(a.root.rglob('utterances.csv')):
        groups=defaultdict(list)
        with path.open(newline='',encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row['mode']==a.mode:
                    groups[row['id']].append((float(row['duration_s']),float(row['total_s'])*1000))
        if groups:
            values=[(v[0][0],statistics.median(x[1] for x in v)) for v in groups.values()]
            series.append((path.parent.name,values))
    if not series:
        raise RuntimeError('No utterance timings found for the requested mode')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for label,values in series:
        axes[0].scatter([v[0] for v in values],[v[1] for v in values],s=12,alpha=.65,label=label)
        ordered=sorted(v[1] for v in values)
        axes[1].step(ordered,[(i+1)/len(ordered) for i in range(len(ordered))],where='post',label=label)
    axes[0].set(xlabel='Utterance duration (s)',ylabel='Latency (ms)')
    axes[1].set(xlabel='Latency (ms)',ylabel='Empirical cumulative probability',ylim=(0,1.01))
    for ax in axes:
        ax.grid(alpha=.2)
    if len(series)<=14:
        axes[1].legend(fontsize=6)
    fig.suptitle(a.mode.replace('_',' ')+'; per-utterance median across repetitions')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=200)
    plt.close(fig)
    print(a.output)


if __name__=='__main__':
    main()
