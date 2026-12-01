"""Serialize shared codec/feature file creation without changing preprocessing."""
from contextlib import contextmanager
from pathlib import Path
import time
from finish_core import digest
from locking import exclusive_lock


def mkdir_shared(path):
    # Windows can briefly reject concurrent creation of the same parent tree.
    for attempt in range(6):
        try:
            path.mkdir(parents=True,exist_ok=True)
            return
        except PermissionError:
            if attempt==5:raise
            time.sleep(.05*(attempt+1))


def install_artifact_locks():
    import finish_audio as audio
    if getattr(audio,'_five_seed_locks_installed',False):return
    original_transform,original_features=audio.transform,audio.features
    @contextmanager
    def lock(cfg,kind,row,condition,profile='waveform'):
        root=Path(cfg['work_root'])/'parallel_locks'/kind/profile/condition
        mkdir_shared(root)
        with exclusive_lock(root/f'{row["id"]}.lock',wait_for_lock=True):yield
    def transformed(cfg,row,condition,budget=None):
        if condition=='clean':return original_transform(cfg,row,condition,budget)
        with lock(cfg,'waveforms',row,condition):return original_transform(cfg,row,condition,budget)
    def featured(cfg,row,condition,preprocessing,budget=None):
        with lock(cfg,'features',row,condition,digest(preprocessing)[:16]):
            return original_features(cfg,row,condition,preprocessing,budget)
    audio.transform,audio.features=transformed,featured
    audio._five_seed_locks_installed=True
