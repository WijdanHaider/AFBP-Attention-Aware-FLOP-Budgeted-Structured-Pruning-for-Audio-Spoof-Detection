"""Recreate a latency figure from the bundled utterance medians."""
from pathlib import Path
import argparse
import csv

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'measurements/latency/utterance_medians.csv')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a new figure filename')
    with a.input.open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    colors={'dense':'#666666','final':'#006c91'}
    labels={'dense':'Dense reference','final':'AFBP'}
    for i,device in enumerate(['cpu','cuda:0']):
        for model in ['dense','final']:
            values=[r for r in rows if r['device']==device and r['model']==model]
            if len(values)!=600 or len({r['seed'] for r in values})!=5:
                raise ValueError('Expected five checkpoints and 120 utterances for each model/device')
            x=[float(r['duration_s']) for r in values]
            y=[float(r['latency_ms']) for r in values]
            axes[i,0].scatter(x,y,s=11,alpha=.24,color=colors[model],label=labels[model])
            axes[i,1].step(sorted(y),np.arange(1,len(y)+1)/len(y),where='post',color=colors[model],label=labels[model])
        axes[i,0].set(title=('CPU (8 threads)' if device=='cpu' else 'RTX 5090'),xlabel='Utterance duration (s)',ylabel='Waveform-to-decision latency (ms)')
        axes[i,1].set(title='Empirical latency distribution',xlabel='Latency (ms)',ylabel='Cumulative fraction',ylim=(0,1.01))
        for ax in axes[i]:
            ax.grid(alpha=.18)
            ax.legend(frameon=False)
    fig.suptitle('Five checkpoints per model, 120 matched utterances\nEach point is the median of three timing repetitions')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(a.output,dpi=220)
    plt.close(fig)
    print(a.output)


if __name__=='__main__':
    main()
