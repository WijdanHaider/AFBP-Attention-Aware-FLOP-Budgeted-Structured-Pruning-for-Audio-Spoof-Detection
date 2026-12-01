"""Generate only the full-utterance ASVspoof log-mel feature cache.

This utility intentionally performs no model construction, training, pruning,
prediction, reporting, or statistical analysis.  It is suitable for a CPU-only
Colab runtime; the resulting pickle can be reused by later GPU experiments.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Sequence

import numpy as np

from config import Config
from data import extract_or_load_features, load_protocol


def _strip_notebook_kernel_args(argv: Sequence[str]) -> List[str]:
    """Ignore the ``-f <kernel.json>`` pair injected by notebook kernels."""
    cleaned: List[str] = []
    index = 0
    while index < len(argv):
        if argv[index] in {"-f", "--f"} and index + 1 < len(argv):
            candidate = argv[index + 1].replace("\\", "/")
            if candidate.endswith(".json") and "jupyter/runtime" in candidate:
                index += 2
                continue
        cleaned.append(argv[index])
        index += 1
    return cleaned


def _find_unique(root: Path, name: str, *, directory: bool) -> Path:
    matches = [
        path
        for path in root.rglob(name)
        if path.is_dir() == directory and (path.is_file() if not directory else True)
    ]
    if len(matches) != 1:
        kind = "directory" if directory else "file"
        raise RuntimeError(
            f"Expected exactly one {kind} named {name!r} below {root}; found {matches}"
        )
    return matches[0]


def configure_dataset(root: Path) -> None:
    train_root = _find_unique(root, "ASVspoof2019_LA_train", directory=True)
    dev_root = _find_unique(root, "ASVspoof2019_LA_dev", directory=True)
    eval_root = _find_unique(root, "ASVspoof2019_LA_eval", directory=True)
    protocol_root = _find_unique(root, "ASVspoof2019_LA_cm_protocols", directory=True)

    Config.TRAIN_BASE_PATH = str(train_root / "flac")
    Config.DEV_BASE_PATH = str(dev_root / "flac")
    Config.EVAL_BASE_PATH = str(eval_root / "flac")
    Config.TRAIN_PROTOCOL = str(
        protocol_root / "ASVspoof2019.LA.cm.train.trn.txt"
    )
    Config.DEV_PROTOCOL = str(
        protocol_root / "ASVspoof2019.LA.cm.dev.trl.txt"
    )
    Config.EVAL_PROTOCOL = str(
        protocol_root / "ASVspoof2019.LA.cm.eval.trl.txt"
    )

    required = [
        Path(Config.TRAIN_BASE_PATH),
        Path(Config.DEV_BASE_PATH),
        Path(Config.EVAL_BASE_PATH),
        Path(Config.TRAIN_PROTOCOL),
        Path(Config.DEV_PROTOCOL),
        Path(Config.EVAL_PROTOCOL),
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing ASVspoof paths:\n" + "\n".join(missing))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the full-utterance log-mel pickle without training a model"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="directory containing the extracted ASVspoof2019-LA folders",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="destination for the reusable full-length pickle",
    )
    parser.add_argument(
        "--progress-mininterval",
        type=float,
        default=5.0,
        help="minimum seconds between visible progress updates",
    )
    raw = list(sys.argv[1:] if argv is None else argv)
    return parser.parse_args(_strip_notebook_kernel_args(raw))


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    data_dir = args.data_dir.resolve()
    output = args.output.resolve()
    if args.progress_mininterval <= 0:
        raise ValueError("--progress-mininterval must be positive")
    output.parent.mkdir(parents=True, exist_ok=True)

    configure_dataset(data_dir)
    Config.UTTERANCE_MODE = "full"
    Config.FULL_CACHE_FILE = str(output)
    Config.FORCE_PROGRESS = True
    Config.PROGRESS_MININTERVAL = args.progress_mininterval

    print("Full-utterance mel-cache generation only", flush=True)
    print(f"Dataset root: {data_dir}", flush=True)
    print(f"Output cache: {output}", flush=True)
    print("No model will be built or trained in this process.", flush=True)

    train_data, _ = load_protocol(Config.TRAIN_PROTOCOL, Config.TRAIN_BASE_PATH)
    dev_data, _ = load_protocol(Config.DEV_PROTOCOL, Config.DEV_BASE_PATH)
    eval_data, _ = load_protocol(Config.EVAL_PROTOCOL, Config.EVAL_BASE_PATH)
    all_data = train_data + dev_data + eval_data
    print(
        f"Protocol coverage: train={len(train_data):,}, dev={len(dev_data):,}, "
        f"eval={len(eval_data):,}, total={len(all_data):,}",
        flush=True,
    )

    cache = extract_or_load_features(all_data, Config)
    widths = np.fromiter(
        (np.asarray(value).shape[1] for value in cache.values()),
        dtype=np.int64,
        count=len(cache),
    )
    size_gib = output.stat().st_size / (1024**3)
    print("\nFull mel cache is complete and validated.", flush=True)
    print(f"Utterances: {len(cache):,}", flush=True)
    print(f"Mel-frame width min/median/max: {widths.min()}/"
          f"{np.median(widths):.0f}/{widths.max()}", flush=True)
    print(f"Final pickle size: {size_gib:.2f} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
