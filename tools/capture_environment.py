"""Capture publishable machine/software metadata, without usernames or GPU UUIDs."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


def command(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=20).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return {'unavailable': type(exc).__name__}


def capture():
    result = dict(python=sys.version, platform=platform.platform(),
                  architecture=platform.machine(), logical_processors=os.cpu_count())
    packages = {}
    for name in ('torch','torchvision','torch-pruning','numpy','librosa','soundfile',
                 'scikit-learn','scipy','psutil','matplotlib','PyYAML','pandas','seaborn','tqdm','tabulate'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    result['packages'] = packages
    if platform.system() == 'Windows':
        raw = command(['powershell','-NoProfile','-Command',
            'Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,MaxClockSpeed | ConvertTo-Json'])
        try:
            result['cpu'] = json.loads(raw) if isinstance(raw, str) else raw
        except ValueError:
            result['cpu'] = {'unavailable':'CIM response was not JSON'}
    elif Path('/proc/cpuinfo').exists():
        rows = Path('/proc/cpuinfo').read_text().splitlines()
        result['cpu'] = next((s.split(':',1)[1].strip() for s in rows if s.startswith('model name')), platform.processor())
    else:
        result['cpu'] = command(['sysctl','-n','machdep.cpu.brand_string'])
    try:
        import psutil
        result.update(physical_cores=psutil.cpu_count(logical=False), ram_bytes=psutil.virtual_memory().total)
    except ImportError:
        pass
    result['gpu'] = command(['nvidia-smi',
        '--query-gpu=name,driver_version,memory.total,power.limit', '--format=csv,noheader'])
    result['ffmpeg'] = command(['ffmpeg','-version'])
    try:
        import torch
        result.update(torch_cuda_build=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                      torch_cpu_threads=torch.get_num_threads(),
                      tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                      tf32_cudnn=torch.backends.cudnn.allow_tf32)
    except ImportError:
        pass
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args()
    if a.output.exists():
        raise FileExistsError('Choose a new environment output path')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(capture(),indent=2)+'\n',encoding='utf-8')
    print(a.output)


if __name__ == '__main__':
    main()
