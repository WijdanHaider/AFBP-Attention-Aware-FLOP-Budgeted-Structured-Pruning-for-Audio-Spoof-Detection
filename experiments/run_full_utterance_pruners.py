"""Run/resume selected EfficientNetV2-S full-utterance pruners from dense checkpoints.

This is orchestration only. Pruning, fine-tuning, metrics, and benchmarking use
the same functions as the existing comparison/resume runners. It can start
from dense-only prediction archives, never trains or overwrites an existing
dense baseline, and never regenerates the mel cache.
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Sequence

import numpy as np
import torch
from tqdm.auto import tqdm

from config import Config
from data import build_dataloaders
from engine import predict_full, set_seed
from metrics import complexity_report
from pruners import PRUNER_ORDER
import reporting
from resume_colab_experiment import (
    _atomic_save_npz,
    _find_exact,
    _nonempty,
    _read_json,
    load_completed_method_model,
    load_dense_baseline,
    method_is_complete,
    run_pruner_unchanged,
)


VARIANT = "EffNetV2_S"
DEFAULT_SEEDS = (42, 123, 2024)


def _set_protocols(data_dir: Path) -> None:
    protocol_dir = Path("ASVspoof2019_LA_cm_protocols")
    Config.TRAIN_PROTOCOL = str(_find_exact(
        data_dir, protocol_dir / "ASVspoof2019.LA.cm.train.trn.txt"))
    Config.DEV_PROTOCOL = str(_find_exact(
        data_dir, protocol_dir / "ASVspoof2019.LA.cm.dev.trl.txt"))
    Config.EVAL_PROTOCOL = str(_find_exact(
        data_dir, protocol_dir / "ASVspoof2019.LA.cm.eval.trl.txt"))


def _read_predictions(path: Path, expected_y: np.ndarray) -> Dict[str, np.ndarray]:
    if not _nonempty(path):
        raise FileNotFoundError(
            f"Missing {path}. The completed dense run must have its "
            "roc_preds.npz; this runner will not silently rerun them."
        )
    with np.load(path, allow_pickle=False) as archive:
        if "y_test" not in archive.files:
            raise ValueError(f"Missing y_test in {path}")
        saved_y = np.asarray(archive["y_test"]).astype(int).ravel()
        if not np.array_equal(saved_y, expected_y):
            raise ValueError(f"Eval-protocol labels do not match {path}")
        predictions = {}
        for name in archive.files:
            if name == "y_test":
                continue
            values = np.asarray(archive[name]).astype(float).ravel()
            if len(values) != len(expected_y) or not np.isfinite(values).all():
                raise ValueError(f"Invalid prediction vector {name} in {path}")
            predictions[name] = values
    if "baseline" not in predictions:
        raise ValueError(
            f"{path} must contain baseline predictions from the completed "
            "dense attention experiment."
        )
    return predictions


def _validate_existing_seed(seed_dir: Path, finetune_epochs: int) -> None:
    baseline = seed_dir / "baseline.pth"
    if not _nonempty(baseline):
        raise FileNotFoundError(f"Missing dense checkpoint: {baseline}")
    baseline_row = _read_json(seed_dir / "baseline" / "metrics.json")
    if baseline_row is None:
        raise FileNotFoundError(f"Missing baseline metrics in {seed_dir}")
    if baseline_row.get("utterance_mode") != "full":
        raise ValueError(f"{seed_dir} is not a full-utterance baseline run")


def _method_status(seed_dir: Path, method: str, predictions: Dict) -> str:
    complete_model = method_is_complete(seed_dir, method)
    has_predictions = method in predictions
    if complete_model and has_predictions:
        return "complete"
    if complete_model:
        return "recover_predictions"
    return "train"


def _check_method_epochs(seed_dir: Path, method: str, expected_epochs: int) -> None:
    payload = _read_json(seed_dir / method / "metrics.json")
    history = (payload or {}).get("finetune_history", {}).get("val_auc", [])
    if len(history) != expected_epochs:
        raise ValueError(
            f"{seed_dir / method} has {len(history)} fine-tune epochs; expected "
            f"{expected_epochs}. Do not mix pilot and production results."
        )


def _write_available_reports(results_dir: Path, seeds: Sequence[int]) -> None:
    """Report every method that is complete for all requested seeds."""
    available_methods = []
    for method in PRUNER_ORDER:
        complete_for_all = True
        for seed in seeds:
            seed_dir = results_dir / VARIANT / f"seed_{seed}"
            if not method_is_complete(seed_dir, method):
                complete_for_all = False
                break
            with np.load(seed_dir / "roc_preds.npz", allow_pickle=False) as archive:
                if method not in archive.files:
                    complete_for_all = False
                    break
        if complete_for_all:
            available_methods.append(method)

    rows = []
    fidelity = {}
    for seed in seeds:
        seed_dir = results_dir / VARIANT / f"seed_{seed}"
        baseline = _read_json(seed_dir / "baseline" / "metrics.json")
        if baseline is None:
            return
        rows.append(baseline)
        for method in available_methods:
            _check_method_epochs(seed_dir, method, Config.FINETUNE_EPOCHS)
            payload = _read_json(seed_dir / method / "metrics.json")
            describe = payload["describe"]
            fidelity[method] = describe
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
                "segment_aggregation": Config.SEGMENT_AGGREGATION,
                "utterance_batch_size": Config.BATCH_SIZE,
                "segment_forward_batch": Config.SEGMENT_FORWARD_BATCH,
                "train_segments_per_utterance": (
                    Config.TRAIN_SEGMENTS_PER_UTTERANCE
                    if Config.SEGMENT_AGGREGATION in {"mean_embedding", "attention"}
                    else 1
                ),
                "attention_hidden_dim": (
                    Config.ATTENTION_HIDDEN_DIM
                    if Config.SEGMENT_AGGREGATION == "attention"
                    else None
                ),
                "attention_type": (
                    Config.ATTENTION_TYPE
                    if Config.SEGMENT_AGGREGATION == "attention"
                    else None
                ),
                "train_segment_sampling": (
                    Config.TRAIN_SEGMENT_SAMPLING
                    if Config.SEGMENT_AGGREGATION in {"mean_embedding", "attention"}
                    else "single_uniform_random_start"
                ),
                "eval_segments_mean": Config.EVAL_SEGMENTS_MEAN,
                "eval_segments_median": Config.EVAL_SEGMENTS_MEDIAN,
                "eval_segments_max": Config.EVAL_SEGMENTS_MAX,
                "complexity_scope": "single_64_frame_segment",
                "hardware_scope": "single_64_frame_segment",
            }
            for section in ("metrics", "complexity", "benchmark"):
                row.update(payload.get(section, {}))
            rows.append(row)

    master = reporting.save_comparison_csv(
        rows, str(results_dir / "comparison_master.csv"))
    reporting.save_json(rows, str(results_dir / "comparison_master.json"))
    aggregate = reporting.aggregate_seeds(master)
    aggregate.to_csv(results_dir / "comparison_seed_aggregate.csv", index=False)
    reporting.save_json(aggregate.to_dict(orient="records"),
                        str(results_dir / "comparison_seed_aggregate.json"))
    reporting.write_markdown_summary(
        aggregate, str(results_dir / "SUMMARY.md"), fidelity)
    print(
        "Master comparison tables updated for: baseline"
        + (", " + ", ".join(available_methods) if available_methods else ""),
        flush=True,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--full-feature-cache", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Directory containing the ASVspoof LA protocol files")
    parser.add_argument("--pruners", nargs="+", choices=PRUNER_ORDER,
                        required=True, help="Select one or more pruners to run")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--finetune-epochs", type=int, default=25)
    parser.add_argument("--calib-batches", type=int, default=20)
    parser.add_argument("--segment-hop", type=int, default=64)
    parser.add_argument("--segment-forward-batch", type=int, default=64)
    parser.add_argument("--segment-aggregation",
                        choices=["mean_logit", "mean_embedding", "attention"],
                        default="mean_logit")
    parser.add_argument("--train-segments-per-utterance", type=int, default=4)
    parser.add_argument("--attention-hidden-dim", type=int, default=128)
    parser.add_argument("--progress-mininterval", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show exactly what will be skipped, recovered, or trained")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    seeds = list(dict.fromkeys(args.seeds))
    methods = list(dict.fromkeys(args.pruners))
    if (not seeds or args.finetune_epochs <= 0 or args.calib_batches <= 0
            or args.segment_hop <= 0 or args.segment_forward_batch <= 0
            or args.train_segments_per_utterance <= 0 or args.attention_hidden_dim <= 0
            or args.progress_mininterval <= 0):
        raise ValueError("Seeds and all numeric settings must be positive")

    results_dir = args.results_dir.resolve()
    feature_cache = args.full_feature_cache.resolve()
    data_dir = args.data_dir.resolve()
    if not results_dir.is_dir():
        raise FileNotFoundError(f"Existing ablation results directory not found: {results_dir}")
    if not _nonempty(feature_cache):
        raise FileNotFoundError(f"Full mel cache not found: {feature_cache}")

    _set_protocols(data_dir)
    Config.UTTERANCE_MODE = "full"
    Config.FULL_CACHE_FILE = str(feature_cache)
    Config.BASE_RESULTS_DIR = str(results_dir)
    Config.SEGMENT_HOP = args.segment_hop
    Config.SEGMENT_FORWARD_BATCH = args.segment_forward_batch
    Config.SEGMENT_AGGREGATION = args.segment_aggregation
    Config.TRAIN_SEGMENTS_PER_UTTERANCE = args.train_segments_per_utterance
    Config.ATTENTION_HIDDEN_DIM = args.attention_hidden_dim
    Config.FINETUNE_EPOCHS = args.finetune_epochs
    Config.CALIB_BATCHES = args.calib_batches
    Config.FORCE_PROGRESS = True
    Config.PROGRESS_MININTERVAL = args.progress_mininterval

    for seed in seeds:
        seed_dir = results_dir / VARIANT / f"seed_{seed}"
        _validate_existing_seed(seed_dir, args.finetune_epochs)
        baseline_row = _read_json(seed_dir / "baseline" / "metrics.json")
        if baseline_row.get("segment_hop") != args.segment_hop:
            raise ValueError(f"Segment hop differs from the baseline in {seed_dir}")
        if (baseline_row.get("segment_forward_batch") is not None
                and baseline_row.get("segment_forward_batch") != args.segment_forward_batch):
            raise ValueError(f"Segment forward batch differs from the baseline in {seed_dir}")
        if (baseline_row.get("utterance_batch_size") is not None
                and baseline_row.get("utterance_batch_size") != Config.BATCH_SIZE):
            raise ValueError(f"Utterance batch size differs from the baseline in {seed_dir}")
        if baseline_row.get("segment_frames") != Config.SEGMENT_FRAMES or baseline_row.get(
            "segment_aggregation"
        ) != Config.SEGMENT_AGGREGATION:
            raise ValueError(f"Segment setup differs from the baseline in {seed_dir}")
        if Config.SEGMENT_AGGREGATION in {"attention", "mean_embedding"}:
            if baseline_row.get("train_segments_per_utterance") != args.train_segments_per_utterance:
                raise ValueError(f"Training segment count differs from the baseline in {seed_dir}")
        if Config.SEGMENT_AGGREGATION == "attention":
            if baseline_row.get("attention_hidden_dim") != args.attention_hidden_dim:
                raise ValueError(f"Attention width differs from the baseline in {seed_dir}")

    print(f"Results: {results_dir}", flush=True)
    print(f"Existing full cache: {feature_cache} ({feature_cache.stat().st_size / 1024**3:.2f} GiB)", flush=True)
    print(
        f"Selected pruners: {methods}; seeds: {seeds}; "
        f"aggregation: {Config.SEGMENT_AGGREGATION}",
        flush=True,
    )
    if args.dry_run:
        for seed in seeds:
            path = results_dir / VARIANT / f"seed_{seed}" / "roc_preds.npz"
            if not _nonempty(path):
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as archive:
                keys = set(archive.files)
            if not {"y_test", "baseline"}.issubset(keys):
                raise ValueError(f"Missing dense baseline predictions in {path}")
            for method in methods:
                print(f"seed {seed}: {method} -> "
                      f"{_method_status(path.parent, method, keys)}", flush=True)
        return 0

    print("Loading existing full mel cache; no FLAC extraction or dense training.", flush=True)
    train_dl, val_dl, _test_dl, x_test, y_test = build_dataloaders(Config)
    expected_y = np.asarray(y_test).astype(int).ravel()
    tasks = [(seed, method) for seed in seeds for method in methods]
    with tqdm(total=len(tasks), desc="Pruners", unit="method", leave=True,
              mininterval=args.progress_mininterval, dynamic_ncols=True) as overall:
        for seed in seeds:
            seed_dir = results_dir / VARIANT / f"seed_{seed}"
            predictions_path = seed_dir / "roc_preds.npz"
            predictions = _read_predictions(predictions_path, expected_y)
            baseline = None
            base_macs = base_params = None
            for method in methods:
                status = _method_status(seed_dir, method, predictions)
                print(f"[{VARIANT}/seed_{seed}] {method}: {status}", flush=True)
                if status == "complete":
                    _check_method_epochs(seed_dir, method, args.finetune_epochs)
                    overall.update(1)
                    continue
                if baseline is None:
                    baseline = load_dense_baseline(
                        seed_dir / "baseline.pth", VARIANT, Config.DEVICE)
                if status == "recover_predictions":
                    _check_method_epochs(seed_dir, method, args.finetune_epochs)
                    model = load_completed_method_model(
                        seed_dir / method, method, baseline, Config.DEVICE)
                    predictions[method] = predict_full(model, x_test, device=Config.DEVICE)
                    del model
                else:
                    if base_macs is None:
                        complexity = complexity_report(baseline, Config.example_inputs())
                        base_macs, base_params = complexity["macs"], complexity["params"]
                    # Reset per method so selected subsets and resume order do
                    # not change the random training-crop/fine-tuning sequence.
                    set_seed(seed)
                    run_args = SimpleNamespace(
                        variant=VARIANT, seed=seed, finetune_epochs=args.finetune_epochs)
                    model, predictions[method], _payload = run_pruner_unchanged(
                        method, baseline, train_dl, val_dl, x_test, expected_y,
                        seed_dir / method, run_args, base_macs, base_params)
                    del model
                _atomic_save_npz(predictions_path, expected_y, predictions)
                overall.update(1)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            if baseline is not None:
                del baseline
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if set(seeds) == set(DEFAULT_SEEDS):
        _write_available_reports(results_dir, seeds)
    print("Selected pruners finished. Existing dense baseline files were preserved.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
