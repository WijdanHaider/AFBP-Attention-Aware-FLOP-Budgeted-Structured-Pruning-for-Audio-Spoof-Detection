"""Export recorded layer widths and stage costs; never infer missing measurements."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path


def table(path,rows,default_fields):
    fields=list(dict.fromkeys(k for r in rows for k in r)) or default_fields
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if not a.runs.is_dir():
        raise NotADirectoryError(a.runs)
    widths,costs=[],[]
    for path in sorted(a.runs.rglob('pruning.json')):
        data=json.loads(path.read_text(encoding='utf-8'))
        original,retained=data.get('original_widths',{}),data.get('retained_widths',{})
        for layer in sorted(set(original)|set(retained)):
            widths.append(dict(run=path.parent.relative_to(a.runs).as_posix(),layer=layer,
                original_width=original.get(layer),retained_width=retained.get(layer),
                retained_fraction=retained[layer]/original[layer] if original.get(layer) and layer in retained else None))
    for path in sorted(a.runs.rglob('stage_timing.json')):
        data=json.loads(path.read_text(encoding='utf-8'))
        for field,value in data.items():
            costs.append(dict(run=path.parent.relative_to(a.runs).as_posix(),field=field,
                value=json.dumps(value),unit='seconds' if field.endswith('_seconds') else 'metadata'))
    if not widths and not costs:
        raise RuntimeError('No recorded pruning.json widths or stage_timing.json costs found')
    a.output.mkdir(parents=True,exist_ok=False)
    table(a.output/'retained_widths.csv',widths,['run','layer','original_width','retained_width','retained_fraction'])
    table(a.output/'pruning_costs.csv',costs,['run','field','value','unit'])
    print(f'Exported {len(widths)} layer rows and {len(costs)} cost fields to {a.output}')


if __name__=='__main__':
    main()
