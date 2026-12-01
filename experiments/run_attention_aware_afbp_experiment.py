"""Run/resume the attention-aware AFBP experiment from dense attention models.

This is a separate experiment runner.  It never retrains or overwrites the
dense attention baselines.  It reads their checkpoints and prediction
archives from ``--source-results-dir``, writes all new artifacts beneath
``--results-dir``, and copies only small metrics/prediction data needed for a
self-contained statistical comparison.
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
from resume_colab_experiment import (
    _atomic_save_npz,
    _find_exact,
    _nonempty,
    _read_json,
    environment_summary,
    load_completed_method_model,
    load_dense_baseline,
    method_is_complete,
    run_pruner_unchanged,
)


VARIANT = "EffNetV2_S"
METHOD = "attention_afbp"
DEFAULT_SEEDS = (42, 123, 2024)
EXPERIMENT_NAME = "Attention-aware AFBP on full-utterance attention pooling"


def _set_protocols(data_dir: Path) -> None:
    protocol_dir = Path("ASVspoof2019_LA_cm_protocols")
    Config.TRAIN_PROTOCOL = str(_find_exact(
        data_dir, protocol_dir / "ASVspoof2019.LA.cm.train.trn.txt"))
    Config.DEV_PROTOCOL = str(_find_exact(
        data_dir, protocol_dir / "ASVspoof2019.LA.cm.dev.trl.txt"))
    Config.EVAL_PROTOCOL = str(_find_exact(
        data_dir, protocol_dir / "ASVspoof2019.LA.cm.eval.trl.txt"))


def _read_predictions(path: Path, expected_y=None) -> tuple[np.ndarray, Dict[str, np.ndarray]]:
    if not _nonempty(path):
        raise FileNotFoundError(f"Missing prediction archive: {path}")
    with np.load(path, allow_pickle=False) as archive:
        if "y_test" not in archive.files:
            raise ValueError(f"Missing y_test in {path}")
        labels = np.asarray(archive["y_test"]).astype(int).ravel()
        if expected_y is not None and not np.array_equal(labels, expected_y):
            raise ValueError(f"Evaluation labels do not match in {path}")
        predictions = {}
        for name in archive.files:
            if name == "y_test":
                continue
            values = np.asarray(archive[name]).astype(float).ravel()
            if len(values) != len(labels) or not np.isfinite(values).all():
                raise ValueError(f"Invalid prediction vector {name!r} in {path}")
            predictions[name] = values
    return labels, predictions


def _copy_small_source_metadata(source_seed: Path, output_seed: Path) -> None:
    """Copy JSON metadata only; never duplicate source model checkpoints."""
    for metrics_path in source_seed.glob("*/metrics.json"):
        payload = _read_json(metrics_path)
        if payload is None:
            continue
        destination = output_seed / metrics_path.parent.name / "metrics.json"
        if destination.parent.name == METHOD:
            continue
        reporting.save_json(payload, str(destination))


def _manifest_payload(args: argparse.Namespace) -> Dict:
    return {
        "experiment_name": EXPERIMENT_NAME,
        "model_variant": VARIANT,
        "proposed_method": METHOD,
        "source_results_dir": str(args.source_results_dir.resolve()),
        "utterance_mode": "full",
        "segment_aggregation": "attention",
        "attention_type": Config.ATTENTION_TYPE,
        "attention_hidden_dim": args.attention_hidden_dim,
        "train_segments_per_utterance": args.train_segments_per_utterance,
        "train_segment_sampling": Config.TRAIN_SEGMENT_SAMPLING,
        "segment_frames": Config.SEGMENT_FRAMES,
        "segment_hop": args.segment_hop,
        "segment_forward_batch": args.segment_forward_batch,
        "target_sparsity": args.target_sparsity,
        "calibration_batches": args.calib_batches,
        "finetune_epochs": args.finetune_epochs,
        "score_formula": "0.60*utterance_gradient + 0.40*attention_weighted_variance",
        "attention_normalization": "softmax within each utterance",
        "length_normalization": "attention mass, equal total mass per utterance",
        "attention_head_pruned": False,
        "prunable_scope": "unchanged EfficientNet expansion convolutions",
        "pruning_allocation": "unchanged fixed ratio per target convolution",
        "complexity_scope": "single_64_frame_segment",
    }


def _write_manifest(args: argparse.Namespace) -> None:
    args.results_dir.mkdir(parents=True, exist_ok=True)
    path = args.results_dir / "EXPERIMENT_DESIGN.json"
    expected = _manifest_payload(args)
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        protected = (
            "proposed_method",
            "source_results_dir",
            "segment_aggregation",
            "attention_hidden_dim",
            "train_segments_per_utterance",
            "segment_frames",
            "segment_hop",
            "segment_forward_batch",
            "target_sparsity",
            "calibration_batches",
            "finetune_epochs",
            "score_formula",
        )
        mismatches = {
            key: (existing.get(key), expected.get(key))
            for key in protected
            if existing.get(key) != expected.get(key)
        }
        if mismatches:
            raise ValueError(
                "The output directory belongs to a different experiment "
                f"configuration: {mismatches}"
            )
    reporting.save_json(expected, str(path))


def _validate_source_seed(seed_dir: Path, args: argparse.Namespace) -> None:
    checkpoint = seed_dir / "baseline.pth"
    metrics_path = seed_dir / "baseline" / "metrics.json"
    predictions_path = seed_dir / "roc_preds.npz"
    if not _nonempty(checkpoint):
        raise FileNotFoundError(f"Missing dense attention checkpoint: {checkpoint}")
    metrics = _read_json(metrics_path)
    if metrics is None:
        raise FileNotFoundError(f"Missing dense attention metrics: {metrics_path}")
    expected = {
        "utterance_mode": "full",
        "segment_aggregation": "attention",
        "segment_frames": Config.SEGMENT_FRAMES,
        "segment_hop": args.segment_hop,
        "utterance_batch_size": Config.BATCH_SIZE,
        "train_segments_per_utterance": args.train_segments_per_utterance,
        "attention_hidden_dim": args.attention_hidden_dim,
        "attention_type": Config.ATTENTION_TYPE,
        "train_segment_sampling": Config.TRAIN_SEGMENT_SAMPLING,
    }
    mismatches = {
        key: (metrics.get(key), value)
        for key, value in expected.items()
        if metrics.get(key) != value
    }
    if (
        metrics.get("segment_forward_batch") is not None
        and metrics.get("segment_forward_batch") != args.segment_forward_batch
    ):
        mismatches["segment_forward_batch"] = (
            metrics.get("segment_forward_batch"),
            args.segment_forward_batch,
        )
    if mismatches:
        raise ValueError(f"Dense attention setup mismatch in {seed_dir}: {mismatches}")
    labels, predictions = _read_predictions(predictions_path)
    if "baseline" not in predictions:
        raise ValueError(f"Missing baseline predictions in {predictions_path}")
    if len(labels) == 0:
        raise ValueError(f"Empty evaluation labels in {predictions_path}")


def _status(output_seed: Path, predictions: Dict[str, np.ndarray]) -> str:
    complete_model = method_is_complete(output_seed, METHOD)
    has_predictions = METHOD in predictions
    if complete_model and has_predictions:
        return "complete"
    if complete_model:
        return "recover_predictions"
    return "train"


def _method_row(seed: int, method: str, payload: Dict) -> Dict:
    if method == "baseline":
        row = dict(payload)
        row.setdefault("variant", VARIANT)
        row.setdefault("method", "baseline")
        row.setdefault("seed", seed)
        return row

    describe = payload.get("describe", {})
    row = {
        "variant": VARIANT,
        "method": method,
        "seed": seed,
        "kind": describe.get("kind", ""),
        "fidelity": describe.get("official", ""),
        "reference": describe.get("reference", ""),
        "target_sparsity": Config.TARGET_SPARSITY,
        "finetune_epochs": len(payload.get("finetune_history", {}).get("val_auc", [])),
        "utterance_mode": "full",
        "segment_frames": Config.SEGMENT_FRAMES,
        "segment_hop": Config.SEGMENT_HOP,
        "segment_aggregation": "attention",
        "utterance_batch_size": Config.BATCH_SIZE,
        "segment_forward_batch": Config.SEGMENT_FORWARD_BATCH,
        "train_segments_per_utterance": Config.TRAIN_SEGMENTS_PER_UTTERANCE,
        "attention_hidden_dim": Config.ATTENTION_HIDDEN_DIM,
        "attention_type": Config.ATTENTION_TYPE,
        "train_segment_sampling": Config.TRAIN_SEGMENT_SAMPLING,
        "eval_segments_mean": Config.EVAL_SEGMENTS_MEAN,
        "eval_segments_median": Config.EVAL_SEGMENTS_MEDIAN,
        "eval_segments_max": Config.EVAL_SEGMENTS_MAX,
        "complexity_scope": "single_64_frame_segment",
        "hardware_scope": "single_64_frame_segment",
    }
    for section in ("metrics", "complexity", "benchmark"):
        row.update(payload.get(section, {}))
    for key in (
        "score_formula",
        "attention_weighting",
        "length_normalization",
        "attention_head_pruned",
        "calibration_batches_used",
        "calibration_utterances",
        "mean_max_segment_weight",
        "mean_normalized_attention_entropy",
        "mean_effective_segments",
    ):
        if key in describe:
            row[key] = describe[key]
    return row


def _common_methods(results_dir: Path, seeds: Iterable[int]) -> list[str]:
    common = None
    for seed in seeds:
        seed_dir = results_dir / VARIANT / f"seed_{seed}"
        _labels, predictions = _read_predictions(seed_dir / "roc_preds.npz")
        available = {
            name for name in predictions
            if _read_json(seed_dir / name / "metrics.json") is not None
        }
        common = available if common is None else common & available
    preferred = ["baseline", METHOD, "afbp", "snip", "l1norm", "taylor"]
    remaining = sorted((common or set()) - set(preferred))
    return [name for name in preferred if name in (common or set())] + remaining


def _write_reports(results_dir: Path, seeds: Sequence[int]) -> None:
    methods = _common_methods(results_dir, seeds)
    if "baseline" not in methods or METHOD not in methods:
        raise RuntimeError("Cannot report until baseline and attention_afbp are complete")
    rows = []
    fidelity = {}
    for seed in seeds:
        seed_dir = results_dir / VARIANT / f"seed_{seed}"
        for method in methods:
            payload = _read_json(seed_dir / method / "metrics.json")
            if payload is None:
                raise FileNotFoundError(seed_dir / method / "metrics.json")
            rows.append(_method_row(seed, method, payload))
            if method != "baseline":
                fidelity[method] = payload.get("describe", {})

    master = reporting.save_comparison_csv(
        rows, str(results_dir / "comparison_master.csv"))
    reporting.save_json(rows, str(results_dir / "comparison_master.json"))
    aggregate = reporting.aggregate_seeds(master)
    aggregate.to_csv(results_dir / "comparison_seed_aggregate.csv", index=False)
    reporting.save_json(
        aggregate.to_dict(orient="records"),
        str(results_dir / "comparison_seed_aggregate.json"),
    )
    reporting.write_markdown_summary(
        aggregate, str(results_dir / "SUMMARY.md"), fidelity)
    print(f"Comparison reports updated for: {', '.join(methods)}", flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-results-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--full-feature-cache", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--calib-batches", type=int, default=20)
    parser.add_argument("--target-sparsity", type=float, default=0.40)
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

    if not args.source_results_dir.is_dir():
        raise FileNotFoundError(f"Source attention results not found: {args.source_results_dir}")
    if not _nonempty(args.full_feature_cache):
        raise FileNotFoundError(f"Full mel cache not found: {args.full_feature_cache}")
    if (
        not args.seeds
        or args.finetune_epochs <= 0
        or args.calib_batches <= 0
        or not 0.0 < args.target_sparsity < 1.0
        or args.train_segments_per_utterance <= 0
        or args.attention_hidden_dim <= 0
        or args.segment_hop <= 0
        or args.segment_forward_batch <= 0
        or args.progress_mininterval <= 0
    ):
        raise ValueError("Seeds and numeric settings are invalid")

    _set_protocols(args.data_dir)
    for seed in args.seeds:
        _validate_source_seed(
            args.source_results_dir / VARIANT / f"seed_{seed}", args)
    _write_manifest(args)

    Config.UTTERANCE_MODE = "full"
    Config.FULL_CACHE_FILE = str(args.full_feature_cache)
    Config.BASE_RESULTS_DIR = str(args.results_dir)
    Config.SEGMENT_AGGREGATION = "attention"
    Config.SEGMENT_HOP = args.segment_hop
    Config.SEGMENT_FORWARD_BATCH = args.segment_forward_batch
    Config.TRAIN_SEGMENTS_PER_UTTERANCE = args.train_segments_per_utterance
    Config.ATTENTION_HIDDEN_DIM = args.attention_hidden_dim
    Config.TARGET_SPARSITY = args.target_sparsity
    Config.FINETUNE_EPOCHS = args.finetune_epochs
    Config.CALIB_BATCHES = args.calib_batches
    Config.FORCE_PROGRESS = True
    Config.PROGRESS_MININTERVAL = args.progress_mininterval
    reporting.save_json(
        environment_summary(), str(args.results_dir / "colab_environment.json"))

    print(f"Dense attention source: {args.source_results_dir}", flush=True)
    print(f"New experiment output: {args.results_dir}", flush=True)
    print(
        f"Seeds: {args.seeds}; target sparsity={args.target_sparsity:.2f}; "
        "score=0.60*utterance-gradient + 0.40*attention-weighted variance",
        flush=True,
    )

    for seed in args.seeds:
        source_seed = args.source_results_dir / VARIANT / f"seed_{seed}"
        output_seed = args.results_dir / VARIANT / f"seed_{seed}"
        source_y, source_predictions = _read_predictions(source_seed / "roc_preds.npz")
        output_predictions = {}
        output_path = output_seed / "roc_preds.npz"
        if _nonempty(output_path):
            _output_y, output_predictions = _read_predictions(output_path, source_y)
        combined = {**source_predictions, **output_predictions}
        if not args.dry_run:
            output_seed.mkdir(parents=True, exist_ok=True)
            _copy_small_source_metadata(source_seed, output_seed)
            _atomic_save_npz(output_path, source_y, combined)
        print(f"seed {seed}: {METHOD} -> {_status(output_seed, combined)}", flush=True)

    if args.dry_run:
        print("Dry run complete; no model was loaded or trained.", flush=True)
        return 0

    print(
        "Loading the existing full mel cache; raw FLAC extraction and dense "
        "training are skipped.",
        flush=True,
    )
    train_dl, val_dl, _test_dl, x_test, y_test = build_dataloaders(Config)
    expected_y = np.asarray(y_test).astype(int).ravel()

    with tqdm(
        total=len(args.seeds),
        desc="Attention-aware AFBP",
        unit="seed",
        leave=True,
        mininterval=args.progress_mininterval,
        dynamic_ncols=True,
    ) as overall:
        for seed in args.seeds:
            source_seed = args.source_results_dir / VARIANT / f"seed_{seed}"
            output_seed = args.results_dir / VARIANT / f"seed_{seed}"
            output_path = output_seed / "roc_preds.npz"
            source_y, source_predictions = _read_predictions(
                source_seed / "roc_preds.npz", expected_y)
            _existing_y, output_predictions = _read_predictions(output_path, source_y)
            predictions = {**source_predictions, **output_predictions}
            status = _status(output_seed, predictions)
            print(f"[{VARIANT}/seed_{seed}] {METHOD}: {status}", flush=True)

            if status == "complete":
                overall.update(1)
                continue

            baseline = load_dense_baseline(
                source_seed / "baseline.pth", VARIANT, Config.DEVICE)
            try:
                if status == "recover_predictions":
                    model = load_completed_method_model(
                        output_seed / METHOD, METHOD, baseline, Config.DEVICE)
                    predictions[METHOD] = predict_full(
                        model, x_test, device=Config.DEVICE)
                    del model
                else:
                    base_complexity = complexity_report(
                        baseline, Config.example_inputs())
                    set_seed(seed)
                    run_args = SimpleNamespace(
                        variant=VARIANT,
                        seed=seed,
                        finetune_epochs=args.finetune_epochs,
                    )
                    model, predictions[METHOD], payload = run_pruner_unchanged(
                        METHOD,
                        baseline,
                        train_dl,
                        val_dl,
                        x_test,
                        expected_y,
                        output_seed / METHOD,
                        run_args,
                        base_complexity["macs"],
                        base_complexity["params"],
                    )
                    payload["experiment"] = _manifest_payload(args)
                    reporting.save_json(
                        payload, str(output_seed / METHOD / "metrics.json"))
                    del model
                _atomic_save_npz(output_path, expected_y, predictions)
            finally:
                del baseline
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            overall.update(1)

    _write_reports(args.results_dir, args.seeds)
    print(
        "Attention-aware AFBP completed. Dense attention checkpoints and "
        "source pruning results were not modified.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
