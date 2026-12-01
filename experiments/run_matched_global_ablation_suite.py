"""Run the two matched-FLOP global pruning ablations end to end.

The suite runs, in order:

1. matched-FLOP global attention-aware AFBP;
2. matched-FLOP global original AFBP (no explicit attention weighting in the
   pruning score).

It then puts both prediction vectors into each result tree, runs resumable
paired statistics for each proposed-method viewpoint, exports two independent
publication-oriented ZIP files, and optionally disconnects a Colab runtime.
The disconnect occurs only after every earlier stage succeeds.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Sequence

import numpy as np

from export_experiment_results import create_results_zip
from resume_colab_experiment import _atomic_save_npz
import run_colab_stats_resumable
import run_global_attention_afbp_experiment as experiment_runner
from run_attention_aware_afbp_experiment import _read_predictions


VARIANT = "EffNetV2_S"
ATTENTION_METHOD = "matched_flop_global_attention_afbp"
CONTROL_METHOD = "global_afbp"
DEFAULT_BASELINES = ("afbp", "snip", "l1norm", "taylor", "attention_afbp")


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
    parser.add_argument("--target-flop-reduction", type=float, default=0.3788588162772679)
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


def _runner_arguments(args: argparse.Namespace, method: str, output: Path) -> list[str]:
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


def _preflight(args: argparse.Namespace, attention_dir: Path, control_dir: Path) -> None:
    if not args.source_results_dir.is_dir():
        raise FileNotFoundError(args.source_results_dir)
    if not args.comparison_results_dir.is_dir():
        raise FileNotFoundError(args.comparison_results_dir)
    if not args.full_feature_cache.is_file() or args.full_feature_cache.stat().st_size == 0:
        raise FileNotFoundError(args.full_feature_cache)
    protected = {args.source_results_dir, args.comparison_results_dir}
    if attention_dir in protected or control_dir in protected:
        raise ValueError("Suite outputs must not overwrite either source result tree")

    for seed in args.seeds:
        source_seed = args.source_results_dir / VARIANT / f"seed_{seed}"
        comparison_seed = args.comparison_results_dir / VARIANT / f"seed_{seed}"
        checkpoint = source_seed / "baseline.pth"
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(checkpoint)
        source_y, source_predictions = _read_predictions(source_seed / "roc_preds.npz")
        if "baseline" not in source_predictions:
            raise KeyError(f"Missing dense baseline predictions in {source_seed}")
        _comparison_y, comparison_predictions = _read_predictions(
            comparison_seed / "roc_preds.npz", source_y
        )
        missing = set(DEFAULT_BASELINES) - set(comparison_predictions)
        if missing:
            raise KeyError(
                f"Missing comparison predictions in {comparison_seed}: {sorted(missing)}"
            )
        if "baseline" in comparison_predictions and not np.allclose(
            source_predictions["baseline"],
            comparison_predictions["baseline"],
            atol=1e-8,
            rtol=1e-7,
        ):
            raise ValueError(
                f"Dense baseline predictions disagree between source and comparison trees for seed {seed}"
            )


def _copy_method_between_trees(
    source_root: Path,
    destination_root: Path,
    method: str,
    seeds: Sequence[int],
) -> None:
    for seed in seeds:
        source_seed = source_root / VARIANT / f"seed_{seed}"
        destination_seed = destination_root / VARIANT / f"seed_{seed}"
        source_y, source_predictions = _read_predictions(source_seed / "roc_preds.npz")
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
    baselines = list(dict.fromkeys((counterpart, *DEFAULT_BASELINES)))
    print(
        f"[suite] Statistics: proposed={proposed_method}; baselines={baselines}",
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
    attention_dir: Path,
    control_dir: Path,
    args: argparse.Namespace,
) -> None:
    payload = {
        "suite": "matched-FLOP global allocation ablation",
        "methods": [ATTENTION_METHOD, CONTROL_METHOD],
        "common_dense_architecture": "EfficientNetV2-S with learned full-utterance attention pooling",
        "controlled_difference": (
            "attention-weighted versus unweighted activation variance in the AFBP channel score"
        ),
        "target_flop_reduction": args.target_flop_reduction,
        "flop_tolerance": args.flop_tolerance,
        "seeds": list(args.seeds),
        "attention_results_dir": str(attention_dir),
        "control_results_dir": str(control_dir),
    }
    for directory in (suite_dir, attention_dir, control_dir):
        path = directory / "MATCHED_GLOBAL_SUITE.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".writing")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(path)


def _disconnect_colab() -> None:
    try:
        from google.colab import runtime
    except ImportError:
        print("[suite] Not running inside Colab; runtime was not disconnected.", flush=True)
        return
    print("[suite] All stages succeeded. Disconnecting the Colab runtime.", flush=True)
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

    attention_dir = args.suite_results_dir / ATTENTION_METHOD
    control_dir = args.suite_results_dir / CONTROL_METHOD
    _preflight(args, attention_dir, control_dir)
    print("[suite] Stage 1/6: matched-FLOP global attention-aware AFBP", flush=True)
    experiment_runner.main(_runner_arguments(args, ATTENTION_METHOD, attention_dir))
    print("[suite] Stage 2/6: matched-FLOP global original AFBP", flush=True)
    experiment_runner.main(_runner_arguments(args, CONTROL_METHOD, control_dir))

    if args.dry_run:
        print("[suite] Dry run passed. Statistics, ZIP export, and disconnect skipped.", flush=True)
        return 0

    print("[suite] Stage 3/6: cross-linking the two matched predictions", flush=True)
    _copy_method_between_trees(control_dir, attention_dir, CONTROL_METHOD, args.seeds)
    _copy_method_between_trees(attention_dir, control_dir, ATTENTION_METHOD, args.seeds)
    experiment_runner._write_reports(attention_dir, args.seeds, ATTENTION_METHOD)
    experiment_runner._write_reports(control_dir, args.seeds, CONTROL_METHOD)
    _write_suite_manifest(args.suite_results_dir, attention_dir, control_dir, args)

    print("[suite] Stage 4/6: statistics for the attention-aware method", flush=True)
    _run_statistics(attention_dir, ATTENTION_METHOD, CONTROL_METHOD, args)
    print("[suite] Stage 5/6: statistics for the original-AFBP control", flush=True)
    _run_statistics(control_dir, CONTROL_METHOD, ATTENTION_METHOD, args)

    print("[suite] Stage 6/6: creating separate verified ZIP files", flush=True)
    args.zip_dir.mkdir(parents=True, exist_ok=True)
    attention_zip = args.zip_dir / f"{ATTENTION_METHOD}_results.zip"
    control_zip = args.zip_dir / f"{CONTROL_METHOD}_results.zip"
    create_results_zip(
        attention_dir,
        attention_zip,
        include_models=args.include_models_in_zips,
        strict=True,
    )
    create_results_zip(
        control_dir,
        control_zip,
        include_models=args.include_models_in_zips,
        strict=True,
    )
    print(f"[suite] Attention-aware ZIP: {attention_zip}", flush=True)
    print(f"[suite] Global AFBP ZIP:     {control_zip}", flush=True)
    if args.disconnect:
        _disconnect_colab()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
