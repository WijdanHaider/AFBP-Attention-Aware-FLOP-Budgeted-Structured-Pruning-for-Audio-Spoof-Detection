"""Export missing widths from frozen checkpoints; no dataset, inference or training."""
from __future__ import annotations
import argparse
import csv
import hashlib
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint-root',type=Path,required=True,
                   help='Original checkpoint tree containing final/, global/ and five_seed_historical/')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--run-ids',nargs='+',help='Optional subset, such as n5_final_seed42 n5_final_seed123 n5_final_seed2024')
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a new output directory')
    with (ROOT/'measurements/widths/main_run_coverage.csv').open(newline='',encoding='utf-8') as f:
        coverage=list(csv.DictReader(f))
    rows=[r for r in coverage if r['status']=='missing_recorded_width_export']
    if a.run_ids:
        if set(a.run_ids)-{r['run_id'] for r in rows}:
            p.error('--run-ids must identify missing entries in main_run_coverage.csv')
        rows=[r for r in rows if r['run_id'] in a.run_ids]
    if not rows:
        raise RuntimeError('No missing width exports selected')
    with (ROOT/'measurements/widths/eligible_layers.csv').open(newline='',encoding='utf-8') as f:
        original={r['layer']:int(r['original_width']) for r in csv.DictReader(f)}
    # Required module path for trusted historical full-model deserialization.
    sys.path.insert(0,str(ROOT/'revision/authoritative'))
    import torch
    import models
    out=[];status=[]
    for r in rows:
        group,seed=r['model'],int(r['seed'])
        relative=(Path(group)/f'seed_{seed}'/'pruned_full_model.pt' if group in {'final','global'} else
                  Path('five_seed_historical')/group/f'seed_{seed}'/'pruned_full_model.pt')
        path=a.checkpoint_root/relative
        if not path.is_file():
            status.append(dict(run_id=r['run_id'],status='missing_checkpoint',relative_path=relative.as_posix()))
            continue
        actual=sha(path)
        if not r['checkpoint_sha256'] or actual!=r['checkpoint_sha256']:
            raise ValueError(f'Checkpoint identity does not match the saved benchmark: {r["run_id"]}')
        # Trusted author-owned files only: full-module checkpoints use pickle.
        model=torch.load(path,map_location='cpu',weights_only=False)
        if not isinstance(model,models.AttentionPoolingEfficientNet):
            raise TypeError(f'Expected the paper attention detector: {r["run_id"]}')
        modules=dict(model.named_modules())
        for layer,width in original.items():
            module=modules.get(layer)
            if not isinstance(module,torch.nn.Conv2d) or not 0<module.out_channels<=width:
                raise ValueError(f'Unexpected eligible layer: {r["run_id"]} {layer}')
            out.append(dict(run_id=r['run_id'],model=group,seed=seed,layer=layer,
                original_width=width,retained_width=module.out_channels,
                checkpoint_sha256=actual,evidence_status='frozen_checkpoint_inspected'))
        status.append(dict(run_id=r['run_id'],status='exported',relative_path=relative.as_posix()))
        del model
    a.output.mkdir(parents=True)
    for name,values in [('retained_widths.csv',out),('coverage.csv',status)]:
        fields=list(dict.fromkeys(k for r in values for k in r)) or ['run_id','status']
        with (a.output/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fields);w.writeheader();w.writerows(values)
    print(f'Exported {len(out)} layer rows; see {a.output}/coverage.csv')
    if any(r['status']!='exported' for r in status):
        raise SystemExit(1)


if __name__=='__main__':
    main()
