"""Run the measured-FLOP global SNIP and global L1 score controls.

Purpose
-------
This is the isolated score-baseline suite for the Global AFBP paper.  It asks:

    If SNIP and L1 receive the same global allocator, layer floors, measured
    FLOP target, dense checkpoints, and fine-tuning protocol as Global AFBP,
    does Global AFBP still perform better?

The suite intentionally lives outside the historical comparison runner.  It
runs ``global_snip`` and ``global_l1norm`` sequentially, supports seed-level
resume, cross-links their predictions for paired analysis, refreshes aggregate
reports, runs the existing statistical export, and creates separate ZIPs.
Neither source result tree is modified.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np

from export_experiment_results import DEFAULT_PATTERNS, create_results_zip
import run_colab_stats_resumable
import run_global_attention_afbp_experiment as experiment_runner
from resume_colab_experiment import _atomic_save_npz
from run_attention_aware_afbp_experiment import _read_predictions


VARIANT = "EffNetV2_S"
SNIP_METHOD = "global_snip"
L1_METHOD = "global_l1norm"
REQUIRED_COMPARISONS = (
    "baseline",
    "global_afbp",
    "matched_flop_global_attention_afbp",
    "afbp",
    "attention_afbp",
    "snip",
    "l1norm",
    "taylor",
)
EXPORT_PATTERNS = tuple(
    pattern for pattern in DEFAULT_PATTERNS if pattern != "MATCHED_GLOBAL_SUITE.json"
) + ("GLOBAL_SCORE_BASELINE_SUITE.json",)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results-dir", type=Path, required=True)
    parser.add_argument("--comparison-results-dir", type=Path, required=True)
    parser.add_argument("--suite-results-dir", type=Path, required=True)
    parser.add_argument("--zip-dir", type=Path)
    parser.add_argument("--full-feature-cache", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2024])
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--calib-batches", type=int, default=20)
    parser.add_argument(
        "--target-flop-reduction", type=float, default=0.3788588162772679
    )
    parser.add_argument("--flop-tolerance", type=float, default=0.005)
    parser.add_argument("--flop-search-steps", type=int, default=16)
    parser.add_argument("--min-layer-keep-fraction", type=float, default=0.25)
    parser.add_argument("--min-layer-keep-channels", type=int, default=8)
    parser.add_argument("--train-segments-per-utterance", type=int, default=4)
    parser.add_argument("--attention-hidden-dim", type=int, default=128)
    parser.add_argument("--segment-hop", type=int, default=64)
    parser.add_argument("--segment-forward-batch", type=int, default=64)
    parser.add_argument("--progress-mininterval", type=float, default=5.0)
    parser.add_argument("--n-bootstrap", type=int, default=5000)
    parser.add_argument("--n-permutation", type=int, default=2000)
    parser.add_argument("--stats-workers", type=int, default=0)
    parser.add_argument("--include-models-in-zips", action="store_true")
    parser.add_argument("--disconnect", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def _runner_arguments(
    args: argparse.Namespace, method: str, output: Path
) -> list[str]:
    values = [
        "--source-results-dir", str(args.source_results_dir),
        "--comparison-results-dir", str(args.comparison_results_dir),
        "--results-dir", str(output),
        "--full-feature-cache", str(args.full_feature_cache),
        "--data-dir", str(args.data_dir),
        "--method", method,
        "--seeds", *[str(seed) for seed in args.seeds],
        "--finetune-epochs", str(args.finetune_epochs),
        "--calib-batches", str(args.calib_batches),
        "--target-flop-reduction", str(args.target_flop_reduction),
        "--flop-tolerance", str(args.flop_tolerance),
        "--flop-search-steps", str(args.flop_search_steps),
        "--min-layer-keep-fraction", str(args.min_layer_keep_fraction),
        "--min-layer-keep-channels", str(args.min_layer_keep_channels),
        "--train-segments-per-utterance", str(args.train_segments_per_utterance),
        "--attention-hidden-dim", str(args.attention_hidden_dim),
        "--segment-hop", str(args.segment_hop),
        "--segment-forward-batch", str(args.segment_forward_batch),
        "--progress-mininterval", str(args.progress_mininterval),
    ]
    if args.dry_run:
        values.append("--dry-run")
    return values


def _preflight(
    args: argparse.Namespace, snip_dir: Path, l1_dir: Path
) -> None:
    if not args.source_results_dir.is_dir():
        raise FileNotFoundError(args.source_results_dir)
    if not args.comparison_results_dir.is_dir():
        raise FileNotFoundError(args.comparison_results_dir)
    if not args.full_feature_cache.is_file() or args.full_feature_cache.stat().st_size == 0:
        raise FileNotFoundError(args.full_feature_cache)
    if snip_dir in {args.source_results_dir, args.comparison_results_dir}:
        raise ValueError("Global SNIP output must not overwrite a source result tree")
    if l1_dir in {args.source_results_dir, args.comparison_results_dir}:
        raise ValueError("Global L1 output must not overwrite a source result tree")

    for seed in args.seeds:
        source_seed = args.source_results_dir / VARIANT / f"seed_{seed}"
        comparison_seed = args.comparison_results_dir / VARIANT / f"seed_{seed}"
        checkpoint = source_seed / "baseline.pth"
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(checkpoint)
        source_y, source_predictions = _read_predictions(
            source_seed / "roc_preds.npz"
        )
        _comparison_y, comparison_predictions = _read_predictions(
            comparison_seed / "roc_preds.npz", source_y
        )
        missing = set(REQUIRED_COMPARISONS) - set(comparison_predictions)
        if missing:
            raise KeyError(
                f"Missing comparison predictions in {comparison_seed}: "
                f"{sorted(missing)}"
            )
        if "baseline" not in source_predictions:
            raise KeyError(f"Missing dense baseline predictions in {source_seed}")
        if not np.allclose(
            source_predictions["baseline"],
            comparison_predictions["baseline"],
            atol=1e-8,
            rtol=1e-7,
        ):
            raise ValueError(
                "Dense baseline predictions disagree between source and "
                f"comparison trees for seed {seed}"
            )


def _cross_link_method(
    source_root: Path,
    destination_root: Path,
    method: str,
    seeds: Sequence[int],
) -> None:
    """Copy one completed method's predictions and small metrics JSON."""
    for seed in seeds:
        source_seed = source_root / VARIANT / f"seed_{seed}"
        destination_seed = destination_root / VARIANT / f"seed_{seed}"
        source_y, source_predictions = _read_predictions(
            source_seed / "roc_preds.npz"
        )
        destination_y, destination_predictions = _read_predictions(
            destination_seed / "roc_preds.npz", source_y
        )
        if method not in source_predictions:
            raise KeyError(f"{method!r} is absent from {source_seed / 'roc_preds.npz'}")
        destination_predictions[method] = source_predictions[method]
        _atomic_save_npz(
            destination_seed / "roc_preds.npz",
            destination_y,
            destination_predictions,
        )

        source_metrics = source_seed / method / "metrics.json"
        if not source_metrics.is_file():
            raise FileNotFoundError(source_metrics)
        target_metrics = destination_seed / method / "metrics.json"
        target_metrics.parent.mkdir(parents=True, exist_ok=True)
        temporary = target_metrics.with_name(target_metrics.name + ".writing")
        shutil.copy2(source_metrics, temporary)
        temporary.replace(target_metrics)


def _run_statistics(
    results_dir: Path,
    proposed_method: str,
    counterpart: str,
    args: argparse.Namespace,
) -> None:
    baselines = list(
        dict.fromkeys(
            (
                counterpart,
                "global_afbp",
                "matched_flop_global_attention_afbp",
                "snip",
                "l1norm",
                "taylor",
                "afbp",
                "attention_afbp",
            )
        )
    )
    baselines = [name for name in baselines if name != proposed_method]
    print(
        f"[global-score-suite] Statistics: proposed={proposed_method}; "
        f"baselines={baselines}",
        flush=True,
    )
    run_colab_stats_resumable.main(
        [
            "--results-dir", str(results_dir),
            "--variants", VARIANT,
            "--seeds", *[str(seed) for seed in args.seeds],
            "--proposed-method", proposed_method,
            "--baselines", *baselines,
            "--n-bootstrap", str(args.n_bootstrap),
            "--n-permutation", str(args.n_permutation),
            "--workers", str(args.stats_workers),
        ]
    )


def _write_suite_manifest(
    suite_dir: Path,
    snip_dir: Path,
    l1_dir: Path,
    args: argparse.Namespace,
) -> None:
    payload = {
        "suite": "matched-FLOP global score baselines for Global AFBP",
        "methods": [SNIP_METHOD, L1_METHOD],
        "research_question": (
            "Does Global AFBP outperform SNIP and L1 when every score uses "
            "the same global measured-FLOP allocator?"
        ),
        "common_dense_architecture": (
            "EfficientNetV2-S with learned full-utterance attention pooling"
        ),
        "controlled_difference": "channel-importance score only",
        "target_flop_reduction": args.target_flop_reduction,
        "flop_tolerance": args.flop_tolerance,
        "minimum_layer_keep_fraction": args.min_layer_keep_fraction,
        "minimum_layer_keep_channels": args.min_layer_keep_channels,
        "seeds": list(args.seeds),
        "source_results_dir": str(args.source_results_dir),
        "comparison_results_dir": str(args.comparison_results_dir),
        "global_snip_results_dir": str(snip_dir),
        "global_l1norm_results_dir": str(l1_dir),
    }
    path = suite_dir / "GLOBAL_SCORE_BASELINE_SUITE.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)
    for directory in (snip_dir, l1_dir):
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, directory / path.name)


def _disconnect_colab() -> None:
    try:
        from google.colab import runtime
    except ImportError:
        print(
            "[global-score-suite] Not running inside Colab; runtime remains connected.",
            flush=True,
        )
        return
    print(
        "[global-score-suite] All outputs verified. Disconnecting Colab.",
        flush=True,
    )
    runtime.unassign()


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.seeds = list(dict.fromkeys(args.seeds))
    args.source_results_dir = args.source_results_dir.resolve()
    args.comparison_results_dir = args.comparison_results_dir.resolve()
    args.suite_results_dir = args.suite_results_dir.resolve()
    args.full_feature_cache = args.full_feature_cache.resolve()
    args.data_dir = args.data_dir.resolve()
    args.zip_dir = (
        args.zip_dir.resolve()
        if args.zip_dir is not None
        else args.suite_results_dir / "exports"
    )

    snip_dir = args.suite_results_dir / SNIP_METHOD
    l1_dir = args.suite_results_dir / L1_METHOD
    _preflight(args, snip_dir, l1_dir)

    print("[global-score-suite] Stage 1/6: global SNIP", flush=True)
    experiment_runner.main(_runner_arguments(args, SNIP_METHOD, snip_dir))
    print("[global-score-suite] Stage 2/6: global L1 norm", flush=True)
    experiment_runner.main(_runner_arguments(args, L1_METHOD, l1_dir))

    if args.dry_run:
        print(
            "[global-score-suite] Dry run passed; no training or writes were performed.",
            flush=True,
        )
        return 0

    print("[global-score-suite] Stage 3/6: cross-linking predictions", flush=True)
    _cross_link_method(snip_dir, l1_dir, SNIP_METHOD, args.seeds)
    _cross_link_method(l1_dir, snip_dir, L1_METHOD, args.seeds)
    experiment_runner._write_reports(snip_dir, args.seeds, SNIP_METHOD)
    experiment_runner._write_reports(l1_dir, args.seeds, L1_METHOD)
    _write_suite_manifest(args.suite_results_dir, snip_dir, l1_dir, args)

    print("[global-score-suite] Stage 4/6: global SNIP statistics", flush=True)
    _run_statistics(snip_dir, SNIP_METHOD, L1_METHOD, args)
    print("[global-score-suite] Stage 5/6: global L1 statistics", flush=True)
    _run_statistics(l1_dir, L1_METHOD, SNIP_METHOD, args)

    print("[global-score-suite] Stage 6/6: verified ZIP exports", flush=True)
    args.zip_dir.mkdir(parents=True, exist_ok=True)
    snip_zip = args.zip_dir / f"{SNIP_METHOD}_results.zip"
    l1_zip = args.zip_dir / f"{L1_METHOD}_results.zip"
    create_results_zip(
        snip_dir,
        snip_zip,
        include_patterns=EXPORT_PATTERNS,
        include_models=args.include_models_in_zips,
        strict=True,
    )
    create_results_zip(
        l1_dir,
        l1_zip,
        include_patterns=EXPORT_PATTERNS,
        include_models=args.include_models_in_zips,
        strict=True,
    )
    print(f"[global-score-suite] Global SNIP ZIP: {snip_zip}", flush=True)
    print(f"[global-score-suite] Global L1 ZIP:   {l1_zip}", flush=True)
    if args.disconnect:
        _disconnect_colab()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
