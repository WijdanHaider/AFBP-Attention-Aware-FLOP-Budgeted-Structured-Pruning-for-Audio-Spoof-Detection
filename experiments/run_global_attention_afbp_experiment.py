"""Run/resume global-budget attention-aware AFBP on dense attention models.

This is an isolated follow-up experiment. It reads dense attention checkpoints
from ``--source-results-dir`` and optionally merges completed fixed-allocation
attention-aware AFBP results from ``--comparison-results-dir``. It never writes
to either source tree.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm

from config import Config
from data import build_dataloaders
from engine import predict_full, set_seed
from metrics import complexity_report
import reporting
# Import explicitly so the two new registry entries are available even when
# this runner is used independently of the package's normal import sequence.
import pruners.matched_global_afbp  # noqa: F401
import pruners.global_score_baselines  # noqa: F401
from resume_colab_experiment import (
    _atomic_save_npz,
    _nonempty,
    _read_json,
    environment_summary,
    load_completed_method_model,
    load_dense_baseline,
    method_is_complete,
    run_pruner_unchanged,
)
from run_attention_aware_afbp_experiment import (
    _method_row,
    _read_predictions,
    _set_protocols,
    _validate_source_seed,
)


VARIANT = "EffNetV2_S"
METHOD = "global_attention_afbp"
SUPPORTED_METHODS = (
    METHOD,
    "matched_flop_global_attention_afbp",
    "global_afbp",
    "global_snip",
    "global_l1norm",
)
DEFAULT_SEEDS = (42, 123, 2024)
EXPERIMENT_NAME = "Global-budget attention-aware AFBP"


METHOD_DESCRIPTIONS = {
    METHOD: {
        "experiment_name": EXPERIMENT_NAME,
        "matched_flops": False,
        "score_formula": (
            "0.60*utterance_gradient + 0.40*attention_weighted_variance"
        ),
        "score_normalization": "global average-percentile per component",
    },
    "matched_flop_global_attention_afbp": {
        "experiment_name": "Matched-FLOP global attention-aware AFBP",
        "matched_flops": True,
        "score_formula": (
            "0.60*utterance_gradient + 0.40*attention_weighted_variance"
        ),
        "score_normalization": "global average-percentile per component",
    },
    "global_afbp": {
        "experiment_name": "Matched-FLOP global original AFBP",
        "matched_flops": True,
        "score_formula": (
            "0.60*utterance_gradient + 0.40*unweighted_activation_variance"
        ),
        "score_normalization": "global average-percentile per component",
    },
    "global_snip": {
        "experiment_name": "Matched-FLOP global structured SNIP control",
        "matched_flops": True,
        "score_formula": (
            "sum(abs(weight * accumulated_loss_gradient)) per output filter"
        ),
        "score_normalization": "one global average-percentile ranking",
    },
    "global_l1norm": {
        "experiment_name": "Matched-FLOP global L1 filter-norm control",
        "matched_flops": True,
        "score_formula": "sum(abs(weight)) per output filter",
        "score_normalization": "one global average-percentile ranking",
    },
}


def _copy_metrics(source_seed: Path, output_seed: Path, method: str) -> None:
    """Copy small JSON records only; model checkpoints remain in the source."""
    if not source_seed.is_dir():
        return
    for metrics_path in source_seed.glob("*/metrics.json"):
        if metrics_path.parent.name == method:
            continue
        payload = _read_json(metrics_path)
        if payload is not None:
            reporting.save_json(
                payload,
                str(output_seed / metrics_path.parent.name / "metrics.json"),
            )


def _merge_predictions(
    destination: Dict[str, np.ndarray],
    additions: Dict[str, np.ndarray],
    source_name: str,
) -> None:
    for method, values in additions.items():
        if method in destination and not np.allclose(
            destination[method], values, atol=1e-8, rtol=1e-7
        ):
            raise ValueError(
                f"Conflicting predictions for {method!r} while merging {source_name}"
            )
        destination[method] = values


def _manifest_payload(args: argparse.Namespace) -> Dict:
    method_description = METHOD_DESCRIPTIONS[args.method]
    matched = bool(method_description["matched_flops"])
    return {
        "experiment_name": method_description["experiment_name"],
        "model_variant": VARIANT,
        "proposed_method": args.method,
        "source_results_dir": str(args.source_results_dir),
        "comparison_results_dir": (
            str(args.comparison_results_dir)
            if args.comparison_results_dir is not None
            else None
        ),
        "utterance_mode": "full",
        "segment_aggregation": "attention",
        "attention_type": Config.ATTENTION_TYPE,
        "attention_hidden_dim": args.attention_hidden_dim,
        "train_segments_per_utterance": args.train_segments_per_utterance,
        "train_segment_sampling": Config.TRAIN_SEGMENT_SAMPLING,
        "segment_frames": Config.SEGMENT_FRAMES,
        "segment_hop": args.segment_hop,
        "segment_forward_batch": args.segment_forward_batch,
        "target_channel_sparsity": None if matched else args.target_sparsity,
        "target_flop_reduction": args.target_flop_reduction if matched else None,
        "flop_match_tolerance": args.flop_tolerance if matched else None,
        "flop_search_steps": args.flop_search_steps if matched else None,
        "calibration_batches": args.calib_batches,
        "finetune_epochs": args.finetune_epochs,
        "score_formula": method_description["score_formula"],
        "score_normalization": method_description["score_normalization"],
        "pruning_allocation": (
            "one measured-FLOP-matched global channel budget with layer safety floors"
            if matched else "one global channel budget with layer safety floors"
        ),
        "minimum_layer_keep_fraction": args.min_layer_keep_fraction,
        "minimum_layer_keep_channels": args.min_layer_keep_channels,
        "attention_head_pruned": False,
        "prunable_scope": "unchanged EfficientNet expansion convolutions",
        "complexity_scope": "single_64_frame_segment",
    }


def _write_manifest(args: argparse.Namespace) -> None:
    path = args.results_dir / "EXPERIMENT_DESIGN.json"
    expected = _manifest_payload(args)
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        protected = (
            "proposed_method",
            "source_results_dir",
            "comparison_results_dir",
            "attention_hidden_dim",
            "train_segments_per_utterance",
            "segment_hop",
            "segment_forward_batch",
            "target_channel_sparsity",
            "target_flop_reduction",
            "flop_match_tolerance",
            "flop_search_steps",
            "calibration_batches",
            "finetune_epochs",
            "score_normalization",
            "pruning_allocation",
            "minimum_layer_keep_fraction",
            "minimum_layer_keep_channels",
        )
        mismatches = {
            key: (existing.get(key), expected.get(key))
            for key in protected
            if existing.get(key) != expected.get(key)
        }
        if mismatches:
            raise ValueError(
                "The output directory belongs to another configuration: "
                f"{mismatches}"
            )
    reporting.save_json(expected, str(path))


def _status(output_seed: Path, predictions: Dict[str, np.ndarray], method: str) -> str:
    complete_model = method_is_complete(output_seed, method)
    has_predictions = method in predictions
    if complete_model and has_predictions:
        return "complete"
    if complete_model:
        return "recover_predictions"
    return "train"


def _comparison_seed(args: argparse.Namespace, seed: int) -> Path | None:
    if args.comparison_results_dir is None:
        return None
    return args.comparison_results_dir / VARIANT / f"seed_{seed}"


def _collect_seed_predictions(
    args: argparse.Namespace,
    seed: int,
    expected_y: np.ndarray | None = None,
) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    source_seed = args.source_results_dir / VARIANT / f"seed_{seed}"
    labels, source_predictions = _read_predictions(
        source_seed / "roc_preds.npz", expected_y
    )
    combined: Dict[str, np.ndarray] = {}
    _merge_predictions(combined, source_predictions, str(source_seed))

    comparison_seed = _comparison_seed(args, seed)
    if comparison_seed is not None:
        _comparison_y, comparison_predictions = _read_predictions(
            comparison_seed / "roc_preds.npz", labels
        )
        _merge_predictions(combined, comparison_predictions, str(comparison_seed))

    output_path = args.results_dir / VARIANT / f"seed_{seed}" / "roc_preds.npz"
    if _nonempty(output_path):
        _output_y, output_predictions = _read_predictions(output_path, labels)
        _merge_predictions(combined, output_predictions, str(output_path))
    return labels, combined


def _common_methods(results_dir: Path, seeds: Iterable[int], method: str) -> list[str]:
    common = None
    for seed in seeds:
        seed_dir = results_dir / VARIANT / f"seed_{seed}"
        _labels, predictions = _read_predictions(seed_dir / "roc_preds.npz")
        available = {
            name
            for name in predictions
            if _read_json(seed_dir / name / "metrics.json") is not None
        }
        common = available if common is None else common & available
    preferred = [
        "baseline",
        method,
        "matched_flop_global_attention_afbp",
        "global_afbp",
        "global_snip",
        "global_l1norm",
        "attention_afbp",
        "afbp",
        "snip",
        "l1norm",
        "taylor",
    ]
    preferred = list(dict.fromkeys(preferred))
    remaining = sorted((common or set()) - set(preferred))
    return [name for name in preferred if name in (common or set())] + remaining


def _write_reports(results_dir: Path, seeds: Sequence[int], method: str = METHOD) -> None:
    methods = _common_methods(results_dir, seeds, method)
    if "baseline" not in methods or method not in methods:
        raise RuntimeError(
            f"Cannot report until baseline and {method} are complete"
        )
    rows = []
    fidelity = {}
    allocation_fields = (
        "score_normalization",
        "pruning_allocation",
        "global_target_channels",
        "global_requested_pruned_channels",
        "global_actual_pruned_channels",
        "global_actual_channel_sparsity",
        "minimum_layer_keep_fraction",
        "minimum_layer_keep_channels",
        "minimum_layer_pruned_fraction",
        "mean_layer_pruned_fraction",
        "maximum_layer_pruned_fraction",
        "layers_at_pruning_capacity",
        "matched_target_flop_reduction",
        "matched_achieved_flop_reduction",
        "matched_flop_absolute_error",
        "matched_selected_channel_budget",
        "matched_selected_channel_sparsity",
        "matched_flop_tolerance",
        "matched_search_steps",
    )
    for seed in seeds:
        seed_dir = results_dir / VARIANT / f"seed_{seed}"
        for method in methods:
            payload = _read_json(seed_dir / method / "metrics.json")
            if payload is None:
                raise FileNotFoundError(seed_dir / method / "metrics.json")
            row = _method_row(seed, method, payload)
            describe = payload.get("describe", {})
            for key in allocation_fields:
                if key in describe:
                    row[key] = describe[key]
            rows.append(row)
            if method != "baseline":
                fidelity[method] = describe

    master = reporting.save_comparison_csv(
        rows, str(results_dir / "comparison_master.csv")
    )
    reporting.save_json(rows, str(results_dir / "comparison_master.json"))
    aggregate = reporting.aggregate_seeds(master)
    aggregate.to_csv(results_dir / "comparison_seed_aggregate.csv", index=False)
    reporting.save_json(
        aggregate.to_dict(orient="records"),
        str(results_dir / "comparison_seed_aggregate.json"),
    )
    reporting.write_markdown_summary(
        aggregate, str(results_dir / "SUMMARY.md"), fidelity
    )
    print(f"Comparison reports updated for: {', '.join(methods)}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results-dir", type=Path, required=True)
    parser.add_argument("--comparison-results-dir", type=Path)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--full-feature-cache", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--method", choices=list(SUPPORTED_METHODS), default=METHOD)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--calib-batches", type=int, default=20)
    parser.add_argument("--target-sparsity", type=float, default=0.40)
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
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    args.seeds = list(dict.fromkeys(args.seeds))
    args.source_results_dir = args.source_results_dir.resolve()
    args.results_dir = args.results_dir.resolve()
    args.full_feature_cache = args.full_feature_cache.resolve()
    args.data_dir = args.data_dir.resolve()
    if args.comparison_results_dir is not None:
        args.comparison_results_dir = args.comparison_results_dir.resolve()

    if not args.source_results_dir.is_dir():
        raise FileNotFoundError(
            f"Dense attention results not found: {args.source_results_dir}"
        )
    if args.comparison_results_dir is not None and not args.comparison_results_dir.is_dir():
        raise FileNotFoundError(
            f"Comparison results not found: {args.comparison_results_dir}"
        )
    if not _nonempty(args.full_feature_cache):
        raise FileNotFoundError(f"Full mel cache not found: {args.full_feature_cache}")
    if (
        not args.seeds
        or args.finetune_epochs <= 0
        or args.calib_batches <= 0
        or not 0.0 < args.target_sparsity < 1.0
        or not 0.0 < args.target_flop_reduction < 1.0
        or not 0.0 <= args.flop_tolerance < 1.0
        or args.flop_search_steps < 1
        or not 0.0 < args.min_layer_keep_fraction <= 1.0
        or args.min_layer_keep_channels < 1
        or args.train_segments_per_utterance <= 0
        or args.attention_hidden_dim <= 0
        or args.segment_hop <= 0
        or args.segment_forward_batch <= 0
        or args.progress_mininterval <= 0
    ):
        raise ValueError("Seeds or numeric settings are invalid")

    Config.UTTERANCE_MODE = "full"
    Config.FULL_CACHE_FILE = str(args.full_feature_cache)
    Config.BASE_RESULTS_DIR = str(args.results_dir)
    Config.SEGMENT_AGGREGATION = "attention"
    Config.SEGMENT_HOP = args.segment_hop
    Config.SEGMENT_FORWARD_BATCH = args.segment_forward_batch
    Config.TRAIN_SEGMENTS_PER_UTTERANCE = args.train_segments_per_utterance
    Config.ATTENTION_HIDDEN_DIM = args.attention_hidden_dim
    Config.TARGET_SPARSITY = args.target_sparsity
    Config.GLOBAL_TARGET_FLOP_REDUCTION = args.target_flop_reduction
    Config.GLOBAL_FLOP_TOLERANCE = args.flop_tolerance
    Config.GLOBAL_FLOP_SEARCH_STEPS = args.flop_search_steps
    Config.FINETUNE_EPOCHS = args.finetune_epochs
    Config.CALIB_BATCHES = args.calib_batches
    Config.GLOBAL_MIN_LAYER_KEEP_FRACTION = args.min_layer_keep_fraction
    Config.GLOBAL_MIN_LAYER_KEEP_CHANNELS = args.min_layer_keep_channels
    Config.FORCE_PROGRESS = True
    Config.PROGRESS_MININTERVAL = args.progress_mininterval

    _set_protocols(args.data_dir)
    for seed in args.seeds:
        source_seed = args.source_results_dir / VARIANT / f"seed_{seed}"
        _validate_source_seed(source_seed, args)
        source_y, _source_predictions = _read_predictions(
            source_seed / "roc_preds.npz"
        )
        comparison_seed = _comparison_seed(args, seed)
        if comparison_seed is not None:
            _comparison_y, _comparison_predictions = _read_predictions(
                comparison_seed / "roc_preds.npz", source_y
            )

    print(f"Dense attention source: {args.source_results_dir}", flush=True)
    if args.comparison_results_dir is not None:
        print(f"Fixed-allocation comparison: {args.comparison_results_dir}", flush=True)
    print(f"Global-allocation output: {args.results_dir}", flush=True)
    print(
        f"Seeds: {args.seeds}; method={args.method}; "
        + (
            f"target FLOP reduction={args.target_flop_reduction:.4%} "
            f"(tolerance ±{args.flop_tolerance:.2%}); "
            if args.method != METHOD else
            f"global target channel sparsity={args.target_sparsity:.2f}; "
        )
        + "layer keep floor=max("
        f"{args.min_layer_keep_fraction:.0%}, {args.min_layer_keep_channels} channels)",
        flush=True,
    )

    for seed in args.seeds:
        labels, combined = _collect_seed_predictions(args, seed)
        output_seed = args.results_dir / VARIANT / f"seed_{seed}"
        if not args.dry_run:
            output_seed.mkdir(parents=True, exist_ok=True)
            source_seed = args.source_results_dir / VARIANT / f"seed_{seed}"
            _copy_metrics(source_seed, output_seed, args.method)
            comparison_seed = _comparison_seed(args, seed)
            if comparison_seed is not None:
                _copy_metrics(comparison_seed, output_seed, args.method)
            _atomic_save_npz(output_seed / "roc_preds.npz", labels, combined)
        print(
            f"seed {seed}: {args.method} -> "
            f"{_status(output_seed, combined, args.method)}",
            flush=True,
        )

    if args.dry_run:
        print("Dry run complete; no files were written and no model was trained.", flush=True)
        return 0

    args.results_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(args)
    reporting.save_json(
        environment_summary(), str(args.results_dir / "colab_environment.json")
    )
    print(
        "Loading the existing full mel cache; dense training and raw FLAC "
        "extraction are skipped.",
        flush=True,
    )
    train_dl, val_dl, _test_dl, x_test, y_test = build_dataloaders(Config)
    expected_y = np.asarray(y_test).astype(int).ravel()

    with tqdm(
        total=len(args.seeds),
        desc=args.method,
        unit="seed",
        leave=True,
        mininterval=args.progress_mininterval,
        dynamic_ncols=True,
    ) as overall:
        for seed in args.seeds:
            source_seed = args.source_results_dir / VARIANT / f"seed_{seed}"
            output_seed = args.results_dir / VARIANT / f"seed_{seed}"
            output_path = output_seed / "roc_preds.npz"
            source_y, predictions = _collect_seed_predictions(args, seed, expected_y)
            status = _status(output_seed, predictions, args.method)
            print(f"[{VARIANT}/seed_{seed}] {args.method}: {status}", flush=True)
            if status == "complete":
                overall.update(1)
                continue

            baseline = load_dense_baseline(
                source_seed / "baseline.pth", VARIANT, Config.DEVICE
            )
            try:
                if status == "recover_predictions":
                    model = load_completed_method_model(
                        output_seed / args.method, args.method, baseline, Config.DEVICE
                    )
                    predictions[args.method] = predict_full(
                        model, x_test, device=Config.DEVICE
                    )
                    del model
                else:
                    base_complexity = complexity_report(
                        baseline, Config.example_inputs()
                    )
                    set_seed(seed)
                    run_args = SimpleNamespace(
                        variant=VARIANT,
                        seed=seed,
                        finetune_epochs=args.finetune_epochs,
                    )
                    model, predictions[args.method], payload = run_pruner_unchanged(
                        args.method,
                        baseline,
                        train_dl,
                        val_dl,
                        x_test,
                        expected_y,
                        output_seed / args.method,
                        run_args,
                        base_complexity["macs"],
                        base_complexity["params"],
                    )
                    payload["experiment"] = _manifest_payload(args)
                    reporting.save_json(
                        payload, str(output_seed / args.method / "metrics.json")
                    )
                    del model
                _atomic_save_npz(output_path, source_y, predictions)
            finally:
                del baseline
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            overall.update(1)

    _write_reports(args.results_dir, args.seeds, args.method)
    print(
        f"{args.method} completed. Source checkpoints and "
        "all previous experiment folders were left unchanged.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
