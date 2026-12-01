"""Benchmark user-supplied checkpoints without historical reporting dependencies."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'revision'))


class UnlimitedBudget:
    def check(self,*args,**kwargs):
        pass


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def run_worker(job_path):
    from finish_benchmark import benchmark
    from finish_models import Adapter
    from finish_core import table
    job=json.loads(job_path.read_text(encoding='utf-8'))
    cfg, entry, device=job['cfg'],job['entry'],job['device']
    from capture_environment import capture
    # Capture before model load, outside latency/memory boundaries.
    environment=capture()
    environment['benchmark_cpu_threads']=cfg['cpu_threads']
    report=benchmark(cfg,entry,job['rows'],job['lengths'],device,UnlimitedBudget())
    out=Path(cfg['output_root'])/'benchmarks'/f'{entry["id"]}_{device.replace(":","_")}'
    write_json(out/'environment.json',environment)
    # A separate adapter avoids including export work in measurement boundaries.
    adapter=Adapter(entry,cfg,device)
    try:
        torch=adapter.runner.torch
        widths=[dict(layer=name,in_channels=m.in_channels,out_channels=m.out_channels,
                     groups=m.groups,kernel_size=list(m.kernel_size))
                for name,m in adapter.model.named_modules() if isinstance(m,torch.nn.Conv2d)]
        table(out/'convolution_widths.csv',widths)
    finally:
        adapter.close()
    report['sample_manifest_sha256']=job['sample_sha256']
    report['source_sha256']=job['source_sha256']
    write_json(out/'report.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--output',type=Path)
    p.add_argument('--worker',type=Path,help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.worker:
        run_worker(a.worker)
        return
    if not a.config or not a.output:
        p.error('--config and --output are required')
    if not re.fullmatch(r'cpu|cuda(?::\d+)?',a.device):
        p.error('--device must be cpu or cuda[:index]')
    import yaml
    import soundfile as sf
    from finish_core import protocol,stratified_lengths,sha,digest
    path=a.config.resolve()
    cfg=yaml.safe_load(path.read_text(encoding='utf-8'))
    def resolve(value):
        return str((path.parent/Path(value)).resolve())
    if a.output.exists():
        raise FileExistsError('Choose a new output directory; previous measurements are never overwritten')
    for k in ('cpu_threads','warmups','repetitions','sample_size'):
        if not isinstance(cfg[k],int) or cfg[k]<1:
            raise ValueError(f'{k} must be a positive integer')
    dataset=resolve(cfg['dataset_root'])
    audio=resolve(cfg['audio_eval'])
    rows,protocol_hash=protocol(dataset)
    # No full waveform decode during sample selection.
    lengths={}
    for row in rows:
        info=sf.info(Path(audio)/(row['id']+'.flac'))
        if info.channels!=1 or info.samplerate!=16000 or info.frames<=0:
            raise ValueError(f'Expected original mono 16kHz audio: {row["id"]}')
        lengths[row['id']]=info.frames
    if cfg['sample_size']>len(rows):
        raise ValueError('sample_size exceeds the evaluation partition')
    sample=stratified_lengths(rows,lengths,cfg['sample_size'])
    entries=[]
    for item in cfg['models']:
        entry=dict(item)
        if not re.fullmatch(r'[A-Za-z0-9_-]+',entry['id']):
            raise ValueError('Model IDs must contain only letters, digits, underscores and hyphens')
        if entry.get('family')=='aasist':
            raise ValueError('Use revision/reviewer_finish.py for native AASIST provenance and setup')
        entry['checkpoint']=resolve(entry['checkpoint'])
        entry['checkpoint_sha256']=sha(entry['checkpoint'])
        entry.setdefault('preprocessing',{})
        entry.setdefault('profile','full_attention')
        entry.setdefault('seed',None)
        entries.append(entry)
    if not entries or len({e['id'] for e in entries})!=len(entries):
        raise ValueError('Provide at least one model and unique model IDs')
    out=a.output.resolve()
    protected=[Path(dataset),Path(audio),*[Path(e['checkpoint']).parent for e in entries]]
    if any(out==x or out.is_relative_to(x) or x.is_relative_to(out) for x in protected):
        raise ValueError('Output must be separate from dataset and checkpoint directories')
    out.mkdir(parents=True)
    sample_record=dict(rows=sample,lengths={r['id']:lengths[r['id']] for r in sample},
                       protocol_sha256=protocol_hash,
                       selection='evenly spaced ranks over duration-sorted official eval partition')
    sample_hash=digest(sample_record)
    write_json(out/'sample.json',dict(sample_record,sha256=sample_hash))
    base=dict(runtime=dict(device=a.device,cpu_threads=cfg['cpu_threads'],
        cuda_memory_fraction=None,matmul_allow_tf32=False,cudnn_allow_tf32=True))
    measurement=dict(base=base,output_root=str(out),audio_roots=dict(eval=audio),
        cpu_threads=cfg['cpu_threads'],benchmark_warmups=cfg['warmups'],
        benchmark_repetitions=cfg['repetitions'])
    sources={f.relative_to(ROOT).as_posix():sha(f) for directory in ('revision','tools')
             for f in sorted((ROOT/directory).rglob('*.py'))}
    write_json(out/'source_sha256.json',sources)
    for entry in entries:
        job=out/'jobs'/(entry['id']+'.json')
        write_json(job,dict(cfg=measurement,entry=entry,device=a.device,rows=sample,
            lengths=sample_record['lengths'],sample_sha256=sample_hash,source_sha256=sources))
        print(f'Benchmarking {entry["id"]} on {a.device}',flush=True)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'--worker',str(job)],check=True)
    print(out)


if __name__=='__main__':
    main()
