"""Dedicated, locked runner for the learned attention-pooling experiment.

This file intentionally exposes no aggregation selector. It can train/resume
dense EfficientNetV2-S attention models or prune their completed checkpoints,
while the shared project modules keep optimization and pruning identical to the
matched control and all pruning baselines.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from config import Config
import reporting
import run_comparison_with_seeds_stats_analysis as dense_runner
import run_full_utterance_pruners as pruner_runner
from resume_colab_experiment import _find_exact


EXPERIMENT_NAME = "EfficientNetV2-S full-utterance learned attention pooling"
AGGREGATION = "attention"


def _configure_protocols(data_dir: Path) -> None:
    protocol_dir = Path("ASVspoof2019_LA_cm_protocols")
    Config.TRAIN_PROTOCOL = str(_find_exact(
        data_dir, protocol_dir / "ASVspoof2019.LA.cm.train.trn.txt"))
    Config.DEV_PROTOCOL = str(_find_exact(
        data_dir, protocol_dir / "ASVspoof2019.LA.cm.dev.trl.txt"))
    Config.EVAL_PROTOCOL = str(_find_exact(
        data_dir, protocol_dir / "ASVspoof2019.LA.cm.eval.trl.txt"))


def _guard_existing_results(results_dir: Path) -> None:
    """Reject historical/mean checkpoints before writing this manifest."""
    for metrics_path in results_dir.glob("EffNetV2_S/seed_*/baseline/metrics.json"):
        with metrics_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        existing_aggregation = existing.get("segment_aggregation")
        if existing_aggregation != AGGREGATION:
            raise ValueError(
                f"Existing baseline {metrics_path} uses "
                f"{existing_aggregation!r}, not {AGGREGATION!r}. Use a separate "
                "results directory."
            )


def _write_manifest(args: argparse.Namespace) -> None:
    args.results_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.results_dir / "EXPERIMENT_DESIGN.json"
    if manifest_path.is_file():
        with manifest_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        existing_aggregation = existing.get("segment_aggregation")
        if existing_aggregation != AGGREGATION:
            raise ValueError(
                f"Refusing to mix {AGGREGATION!r} with the existing "
                f"{existing_aggregation!r} experiment in {args.results_dir}"
            )
    reporting.save_json(
        {
            "experiment_name": EXPERIMENT_NAME,
            "model_variant": "EffNetV2_S",
            "utterance_mode": "full",
            "segment_aggregation": AGGREGATION,
            "attention_type": Config.ATTENTION_TYPE,
            "attention_hidden_dim": args.attention_hidden_dim,
            "train_segments_per_utterance": args.train_segments_per_utterance,
            "train_segment_sampling": Config.TRAIN_SEGMENT_SAMPLING,
            "segment_frames": Config.SEGMENT_FRAMES,
            "segment_hop": args.segment_hop,
            "segment_forward_batch": args.segment_forward_batch,
            "utterance_batch_size": Config.BATCH_SIZE,
            "attention_pruned": False,
            "prunable_scope": "unchanged AFBP EfficientNet expansion convolutions",
            "complexity_scope": "single_64_frame_segment",
        },
        str(manifest_path),
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["dense", "pruners"], required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--full-feature-cache", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 123, 2024],
        help=(
            "one or more seeds to run sequentially; completed dense seeds and "
            "completed seed/pruner pairs are resumed safely"
        ),
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--calib-batches", type=int, default=20)
    parser.add_argument("--pruners", nargs="+", default=["afbp", "snip", "taylor", "l1norm"])
    parser.add_argument("--train-segments-per-utterance", type=int, default=4)
    parser.add_argument("--attention-hidden-dim", type=int, default=128)
    parser.add_argument("--segment-hop", type=int, default=64)
    parser.add_argument("--segment-forward-batch", type=int, default=64)
    parser.add_argument("--progress-mininterval", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true",
                        help="show pruner resume status without training")
    parser.add_argument("--force-retrain-dense", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.seeds = list(dict.fromkeys(args.seeds))
    if not args.full_feature_cache.is_file() or args.full_feature_cache.stat().st_size == 0:
        raise FileNotFoundError(f"Full feature cache not found: {args.full_feature_cache}")
    if (not args.seeds or args.epochs <= 0 or args.finetune_epochs <= 0
            or args.calib_batches <= 0 or args.train_segments_per_utterance <= 0
            or args.attention_hidden_dim <= 0 or args.segment_hop <= 0
            or args.segment_forward_batch <= 0 or args.progress_mininterval <= 0):
        raise ValueError("Seeds and all numeric experiment settings must be positive")
    _configure_protocols(args.data_dir.resolve())
    _guard_existing_results(args.results_dir)
    _write_manifest(args)

    common = [
        "--seeds", *[str(seed) for seed in args.seeds],
        "--full-feature-cache", str(args.full_feature_cache.resolve()),
        "--segment-hop", str(args.segment_hop),
        "--segment-forward-batch", str(args.segment_forward_batch),
        "--train-segments-per-utterance", str(args.train_segments_per_utterance),
        "--attention-hidden-dim", str(args.attention_hidden_dim),
        "--progress-mininterval", str(args.progress_mininterval),
    ]

    if args.stage == "dense":
        dense_args = [
            "--variants", "EffNetV2_S",
            "--dense-only",
            "--epochs", str(args.epochs),
            "--utterance-mode", "full",
            "--segment-aggregation", AGGREGATION,
            "--results-dir", str(args.results_dir.resolve()),
            "--show-progress",
            "--skip-stats",
            *common,
        ]
        if args.force_retrain_dense:
            dense_args.append("--force-retrain-dense")
        dense_runner.main(dense_args)
        return 0

    pruner_args = [
        "--results-dir", str(args.results_dir.resolve()),
        "--full-feature-cache", str(args.full_feature_cache.resolve()),
        "--data-dir", str(args.data_dir.resolve()),
        "--pruners", *args.pruners,
        "--seeds", *[str(seed) for seed in args.seeds],
        "--finetune-epochs", str(args.finetune_epochs),
        "--calib-batches", str(args.calib_batches),
        "--segment-hop", str(args.segment_hop),
        "--segment-forward-batch", str(args.segment_forward_batch),
        "--segment-aggregation", AGGREGATION,
        "--train-segments-per-utterance", str(args.train_segments_per_utterance),
        "--attention-hidden-dim", str(args.attention_hidden_dim),
        "--progress-mininterval", str(args.progress_mininterval),
    ]
    if args.dry_run:
        pruner_args.append("--dry-run")
    return pruner_runner.main(pruner_args)


if __name__ == "__main__":
    raise SystemExit(main())
