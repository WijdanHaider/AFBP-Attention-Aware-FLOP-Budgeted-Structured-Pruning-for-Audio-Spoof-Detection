"""Exact crop provenance for the historical training-only sampler."""
import numpy as np
import torch
from data import _pad_segment


class RecordingDataset:
    # num_workers=0 is intentional: mirrors the original scorer's loader and
    # allows recording crop draws without a second RNG-consuming pass.
    def __init__(self, source):
        self.source = source
        self.records = []

    def __len__(self):
        return len(self.source)

    def __getitem__(self, idx):
        source = self.source
        name = source.files[idx]
        feature = np.asarray(source.feature_cache[name], dtype=np.float32)
        last_start = max(0, feature.shape[1] - source.frames)
        starts = []
        if last_start == 0:
            starts = [0]
        else:
            count = min(source.train_segments, last_start + 1)
            boundaries = np.linspace(0, last_start + 1, count + 1, dtype=np.int64)
            for left, right in zip(boundaries[:-1], boundaries[1:]):
                high = max(int(left) + 1, int(right))
                starts.append(int(torch.randint(int(left), high, (1,)).item()))
        segments = np.stack([_pad_segment(feature[:, s:s+source.frames], source.frames) for s in starts])
        self.records.append(dict(utterance_id=name, label=int(source.labels[idx]),
                                 starts=starts, segment_frames=source.frames))
        return torch.from_numpy(np.ascontiguousarray(segments))[:, None, ...], source.labels[idx]
