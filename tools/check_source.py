"""Dependency-free syntax and local import closure check for both source trees."""
import ast
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
EXTERNAL={'torch','torchvision','torch_pruning','numpy','pandas','scipy','sklearn',
          'librosa','soundfile','tqdm','yaml','psutil','matplotlib','seaborn',
          'tabulate','google','gdown','IPython','model','models'}


def main():
    failures=[]
    files=sorted(ROOT.rglob('*.py'))
    for path in files:
        tree=ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
        if 'experiments' not in path.relative_to(ROOT).parts and 'revision' not in path.relative_to(ROOT).parts:
            continue
        source=ROOT/path.relative_to(ROOT).parts[0]
        search=[source,source/'authoritative',path.parent]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                names=[n.name.split('.')[0] for n in node.names]
            elif isinstance(node,ast.ImportFrom) and not node.level and node.module:
                names=[node.module.split('.')[0]]
            else:
                continue
            for name in names:
                if name in sys.stdlib_module_names or name in EXTERNAL:
                    continue
                if not any((d/(name+'.py')).exists() or (d/name/'__init__.py').exists() for d in search):
                    failures.append(f'{path.relative_to(ROOT)}: unresolved import {name}')
    if failures:
        raise SystemExit('\n'.join(sorted(set(failures))))
    print(f'Parsed {len(files)} Python files; local import closure checks passed.')


if __name__=='__main__':
    main()
