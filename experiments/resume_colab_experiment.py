"""Resume the interrupted EfficientNetV2 pruning experiment on Google Colab.

The original pruning implementations are imported and called unchanged.  This
module only adds orchestration around them:

* load the already-trained dense baseline;
* reuse completed pruned models to reconstruct missing prediction vectors;
* run only methods whose completed result/prediction cannot be recovered;
* checkpoint predictions after every method;
* assemble a small, unified prediction tree for all seeds;
* rebuild the master tables and run the existing statistical analysis.

The Kaggle download directories are treated as read-only.  New models and all
reports are written under ``--output-dir`` (normally a mounted Google Drive).
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import pickle
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from config import Config, MODEL_VARIANTS
from engine import predict_full, set_seed, train_model
from metrics import benchmark_model, complexity_report, compute_classification_metrics
from models import build_model, get_afbp_target_convs
import pruners  # noqa: F401 - imports register every pruning implementation
from pruners import PRUNER_ORDER, get_pruner
import reporting


EXPECTED_SEEDS = (42, 123, 2024)
CLASSIFICATION_KEYS = (
    "accuracy", "auc", "eer", "precision", "recall", "f1",
    "precision_macro", "recall_macro", "f1_macro", "acer",
)
COMPLEXITY_KEYS = (
    "params", "params_nonzero", "macs", "flops", "weight_sparsity",
    "param_reduction", "flops_reduction", "compression_ratio", "measured_only",
)
BENCHMARK_KEYS = (
    "cpu_latency_ms", "gpu_latency_ms", "cpu_throughput_sps", "gpu_throughput_sps",
)


def _strip_notebook_kernel_args(argv: Sequence[str]) -> List[str]:
    cleaned: List[str] = []
    i = 0
    while i < len(argv):
        if argv[i] in {"-f", "--f"} and i + 1 < len(argv):
            candidate = argv[i + 1].replace("\\", "/")
            if candidate.endswith(".json") and "jupyter/runtime" in candidate:
                i += 2
                continue
        cleaned.append(argv[i])
        i += 1
    return cleaned


def _nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _read_json(path: Path) -> Optional[Dict]:
    if not _nonempty(path):
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".copying")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def _atomic_torch_save(value, destination: Path) -> None:
    """Save locally first, then copy into Drive to avoid partial checkpoints."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_dir = Path("/content") if Path("/content").is_dir() else Path(tempfile.gettempdir())
    fd, name = tempfile.mkstemp(prefix="afbp-save-", suffix=destination.suffix, dir=local_dir)
    os.close(fd)
    local_path = Path(name)
    try:
        torch.save(value, local_path)
        _atomic_copy(local_path, destination)
    finally:
        local_path.unlink(missing_ok=True)


def _atomic_save_npz(destination: Path, y_test: np.ndarray, predictions: Dict[str, np.ndarray]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_dir = Path("/content") if Path("/content").is_dir() else Path(tempfile.gettempdir())
    fd, name = tempfile.mkstemp(prefix="afbp-preds-", suffix=".npz", dir=local_dir)
    os.close(fd)
    local_path = Path(name)
    try:
        np.savez(local_path, y_test=np.asarray(y_test), **predictions)
        _atomic_copy(local_path, destination)
    finally:
        local_path.unlink(missing_ok=True)


def _torch_load(path: Path, map_location, *, full_model: bool):
    """Handle the PyTorch 2.6 weights_only default and older PyTorch releases."""
    kwargs = {"map_location": map_location}
    try:
        return torch.load(path, weights_only=not full_model, **kwargs)
    except TypeError:
        # weights_only did not exist in older PyTorch versions.
        return torch.load(path, **kwargs)


def _unwrap_state_dict(value):
    if isinstance(value, dict):
        for key in ("state_dict", "model_state_dict"):
            if key in value and isinstance(value[key], dict):
                return value[key]
    return value


def _find_exact(root: Path, relative: Path) -> Path:
    direct = root / relative
    if direct.exists():
        return direct
    name_matches = list(root.rglob(relative.name))
    suffix = relative.as_posix()
    matches = [path for path in name_matches if path.as_posix().endswith(suffix)]
    if not matches and len(name_matches) == 1:
        # Kaggle CLI may flatten a single-file download instead of retaining
        # the dataset's internal parent directory.
        matches = name_matches
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"Missing required path below {root}: {relative}")
    raise RuntimeError(f"Multiple matches for {relative} below {root}: {matches}")


def configure_data(data_dir: Path, feature_cache: Path, require_audio: bool) -> None:
    """Configure protocol/cache paths and, when needed, raw audio paths."""
    Config.TRAIN_PROTOCOL = str(_find_exact(
        data_dir,
        Path("ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"),
    ))
    Config.DEV_PROTOCOL = str(_find_exact(
        data_dir,
        Path("ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"),
    ))
    Config.EVAL_PROTOCOL = str(_find_exact(
        data_dir,
        Path("ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"),
    ))
    Config.CACHE_FILE = str(feature_cache)
    if require_audio:
        Config.TRAIN_BASE_PATH = str(_find_exact(data_dir, Path("ASVspoof2019_LA_train/flac")))
        Config.DEV_BASE_PATH = str(_find_exact(data_dir, Path("ASVspoof2019_LA_dev/flac")))
        Config.EVAL_BASE_PATH = str(_find_exact(data_dir, Path("ASVspoof2019_LA_eval/flac")))


def _protocol_from_cache(protocol_file: str, feature_cache: Dict) -> Tuple[List[Dict], np.ndarray]:
    """Parse the original protocol order without requiring FLAC placeholders."""
    records = []
    labels = []
    missing = []
    with open(protocol_file, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.strip().split()
            if not parts:
                continue
            if len(parts) < 2:
                raise ValueError(f"Malformed protocol line {line_number} in {protocol_file}")
            file_id = parts[1]
            if file_id not in feature_cache:
                missing.append(file_id)
                continue
            label = 0 if parts[-1].lower() == "bonafide" else 1
            records.append({"filename": file_id, "path": "", "label": label})
            labels.append(label)
    if missing:
        preview = ", ".join(missing[:10])
        raise KeyError(
            f"Feature cache is missing {len(missing)} entries required by {protocol_file}. "
            f"First missing IDs: {preview}"
        )
    return records, np.asarray(labels)


def build_dataloaders_from_cache(feature_cache_path: Path):
    """Use the existing data.py tensor construction with a precomputed cache."""
    from data import create_datasets

    print(f"Loading precomputed mel features from {feature_cache_path}")
    # Pickle is code-executable data; this path must refer to the user's own,
    # trusted cache rather than an untrusted third-party file.
    with feature_cache_path.open("rb") as handle:
        feature_cache = pickle.load(handle)
    if not isinstance(feature_cache, dict) or not feature_cache:
        raise ValueError(f"Feature cache is not a non-empty dictionary: {feature_cache_path}")

    sample = np.asarray(next(iter(feature_cache.values())))
    if sample.shape != (Config.N_MELS, 64):
        raise ValueError(
            f"Unexpected feature shape {sample.shape}; expected {(Config.N_MELS, 64)}"
        )

    train_data, train_labels = _protocol_from_cache(Config.TRAIN_PROTOCOL, feature_cache)
    val_data, val_labels = _protocol_from_cache(Config.DEV_PROTOCOL, feature_cache)
    test_data, test_labels = _protocol_from_cache(Config.EVAL_PROTOCOL, feature_cache)
    print(
        "Cache coverage verified: "
        f"train={len(train_data)}, dev={len(val_data)}, eval={len(test_data)}"
    )
    return create_datasets(
        train_data,
        train_labels,
        val_data,
        val_labels,
        test_data,
        test_labels,
        feature_cache,
        Config,
    )


def validate_baseline_tree(results_dir: Path) -> None:
    missing = []
    for variant in MODEL_VARIANTS:
        for seed in EXPECTED_SEEDS:
            checkpoint = results_dir / variant / f"seed_{seed}" / "baseline.pth"
            if not _nonempty(checkpoint):
                missing.append(str(checkpoint))
    if missing:
        raise FileNotFoundError("Missing baseline checkpoints:\n" + "\n".join(missing))


def load_dense_baseline(path: Path, variant: str, device) -> torch.nn.Module:
    print(f"Loading dense baseline: {path}")
    state = _unwrap_state_dict(_torch_load(path, "cpu", full_model=False))
    if not isinstance(state, dict):
        raise TypeError(f"Baseline checkpoint is not a state_dict: {path}")
    is_attention = any(key.startswith("attention.") for key in state)
    is_utterance_wrapper = any(key.startswith("backbone.") for key in state)
    hidden_dim = Config.ATTENTION_HIDDEN_DIM
    if is_attention and "attention.0.weight" in state:
        hidden_dim = int(state["attention.0.weight"].shape[0])
    model = build_model(
        variant,
        pretrained=False,
        segment_aggregation=(
            "attention" if is_attention
            else "mean_embedding" if is_utterance_wrapper
            else "mean_logit"
        ),
        attention_hidden_dim=hidden_dim,
    )
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def method_artifact(seed_dir: Path, method: str) -> Path:
    filename = "pruned_state.pth" if method == "unstructured" else "pruned_full_model.pt"
    return seed_dir / method / filename


def method_is_complete(seed_dir: Path, method: str) -> bool:
    return _read_json(seed_dir / method / "metrics.json") is not None and _nonempty(
        method_artifact(seed_dir, method)
    )


def choose_completed_method_dir(
    source_seed_dir: Path, output_seed_dir: Path, method: str
) -> Optional[Path]:
    # A resumed output supersedes the original read-only input.
    for seed_dir in (output_seed_dir, source_seed_dir):
        if method_is_complete(seed_dir, method):
            return seed_dir / method
    return None


def load_completed_method_model(
    method_dir: Path,
    method: str,
    baseline: torch.nn.Module,
    device,
) -> torch.nn.Module:
    artifact = method_artifact(method_dir.parent, method)
    if method == "unstructured":
        model = copy.deepcopy(baseline).to("cpu")
        state = _unwrap_state_dict(_torch_load(artifact, "cpu", full_model=False))
        model.load_state_dict(state, strict=True)
        return model.to(device).eval()

    # These files were deliberately saved as complete model objects because
    # structured pruning changes tensor shapes.  They are trusted user-owned
    # artifacts downloaded from the user's private Kaggle dataset.
    model = _torch_load(artifact, "cpu", full_model=True)
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"Saved object is not a torch Module: {artifact}")
    return model.to(device).eval()


def load_partial_predictions(path: Path, y_test: np.ndarray) -> Dict[str, np.ndarray]:
    if not _nonempty(path):
        return {}
    try:
        with np.load(path, allow_pickle=False) as archive:
            saved_y = np.asarray(archive["y_test"]).astype(int).flatten()
            expected_y = np.asarray(y_test).astype(int).flatten()
            if not np.array_equal(saved_y, expected_y):
                print("Ignoring partial predictions because y_test does not match this dataset.")
                return {}
            return {
                key: np.asarray(archive[key]).astype(float).flatten()
                for key in archive.files if key != "y_test"
            }
    except Exception as exc:
        print(f"Ignoring unreadable partial prediction archive {path}: {exc}")
        return {}


def save_error(path: Path, stage: str, exc: Exception) -> None:
    reporting.save_json(
        {"stage": stage, "error_type": type(exc).__name__, "error": str(exc)},
        str(path),
    )


def run_pruner_unchanged(
    method: str,
    baseline: torch.nn.Module,
    train_dl,
    val_dl,
    x_test,
    y_test,
    output_method_dir: Path,
    args: argparse.Namespace,
    base_macs: int,
    base_params: int,
) -> Tuple[torch.nn.Module, np.ndarray, Dict]:
    """Execute the same prune -> fine-tune -> finalize -> evaluate sequence."""
    output_method_dir.mkdir(parents=True, exist_ok=True)
    model_copy = copy.deepcopy(baseline).to(Config.DEVICE)
    target_convs = get_afbp_target_convs(model_copy)
    pruner_cls = get_pruner(method)
    pruner = pruner_cls(Config, target_convs)

    print(f"\n[{args.variant}/seed_{args.seed}] {method}: {len(target_convs)} target convolutions")
    pruned = pruner.prune(
        model_copy,
        calib_loader=train_dl,
        example_inputs=Config.example_inputs(),
    )
    # Data-dependent calibration advances both the shuffled loader and random
    # segment sampler. Reset before fine-tuning so every pruning method sees
    # the same seed-specific optimization data sequence.
    set_seed(args.seed)
    pruned, history = train_model(
        pruned,
        train_dl,
        val_dl,
        args.finetune_epochs,
        Config.FINETUNE_LR,
        device=Config.DEVICE,
    )
    if hasattr(pruner, "finalize"):
        pruner.finalize(pruned)

    predictions = predict_full(pruned, x_test, device=Config.DEVICE)
    classification = compute_classification_metrics(y_test, predictions)
    complexity = complexity_report(
        pruned,
        Config.example_inputs(),
        baseline_macs=base_macs,
        baseline_params=base_params,
        measured_only=getattr(pruner, "measured_only", False),
    )
    benchmark = benchmark_model(
        pruned,
        Config.example_inputs(),
        warmup=Config.BENCH_WARMUP,
        iters=Config.BENCH_ITERS,
        throughput_batch=Config.BENCH_THROUGHPUT_BATCH,
    )
    payload = {
        "metrics": classification,
        "complexity": complexity,
        "benchmark": benchmark,
        "describe": pruner.describe(),
        "finetune_history": history,
    }
    reporting.save_json(payload, str(output_method_dir / "metrics.json"))
    artifact = output_method_dir / (
        "pruned_full_model.pt" if pruner.kind == "structured" else "pruned_state.pth"
    )
    _atomic_torch_save(pruned if pruner.kind == "structured" else pruned.state_dict(), artifact)
    return pruned, predictions, payload


def copy_existing_prediction_archives(
    source_results: Path,
    output_results: Path,
    target_variant: str,
    target_seed: int,
    reference_y_test: np.ndarray,
) -> None:
    """Create the small unified tree that stats_analysis.py expects."""
    expected_y = np.asarray(reference_y_test).astype(int).flatten()
    for variant in MODEL_VARIANTS:
        for seed in EXPECTED_SEEDS:
            if variant == target_variant and seed == target_seed:
                continue
            source = source_results / variant / f"seed_{seed}" / "roc_preds.npz"
            if not _nonempty(source):
                raise FileNotFoundError(f"Completed run is missing {source}")
            with np.load(source, allow_pickle=False) as archive:
                existing_y = np.asarray(archive["y_test"]).astype(int).flatten()
                if not np.array_equal(existing_y, expected_y):
                    raise ValueError(
                        f"Test labels in {source} do not match the currently loaded eval protocol"
                    )
            destination = output_results / variant / f"seed_{seed}" / "roc_preds.npz"
            if not _nonempty(destination):
                _atomic_copy(source, destination)


def _build_method_row(variant: str, seed: int, method: str, payload: Dict) -> Dict:
    description = payload.get("describe", {})
    row = {
        "variant": variant,
        "method": method,
        "seed": seed,
        "kind": description.get("kind", ""),
        "fidelity": description.get("official", ""),
        "reference": description.get("reference", ""),
        "target_sparsity": Config.TARGET_SPARSITY,
        "finetune_epochs": Config.FINETUNE_EPOCHS,
    }
    row.update({key: payload.get("metrics", {}).get(key) for key in CLASSIFICATION_KEYS})
    row.update({key: payload.get("complexity", {}).get(key) for key in COMPLEXITY_KEYS})
    row.update({key: payload.get("benchmark", {}).get(key) for key in BENCHMARK_KEYS})
    return row


def collect_all_rows(source_results: Path, output_results: Path) -> Tuple[List[Dict], Dict[str, Dict]]:
    rows: List[Dict] = []
    fidelity: Dict[str, Dict] = {}
    missing = []

    for variant in MODEL_VARIANTS:
        for seed in EXPECTED_SEEDS:
            source_seed = source_results / variant / f"seed_{seed}"
            output_seed = output_results / variant / f"seed_{seed}"

            baseline_payload = _read_json(output_seed / "baseline" / "metrics.json")
            if baseline_payload is None:
                baseline_payload = _read_json(source_seed / "baseline" / "metrics.json")
            if baseline_payload is None:
                missing.append(f"{variant}/seed_{seed}/baseline/metrics.json")
            else:
                row = dict(baseline_payload)
                row.update({"variant": variant, "method": "baseline", "seed": seed})
                rows.append(row)

            for method in PRUNER_ORDER:
                payload = _read_json(output_seed / method / "metrics.json")
                if payload is None:
                    payload = _read_json(source_seed / method / "metrics.json")
                if payload is None:
                    missing.append(f"{variant}/seed_{seed}/{method}/metrics.json")
                    continue
                rows.append(_build_method_row(variant, seed, method, payload))
                description = payload.get("describe", {})
                if description:
                    fidelity.setdefault(method, description)

    if missing:
        raise FileNotFoundError("Cannot build complete master table; missing:\n" + "\n".join(missing))
    return rows, fidelity


def create_reports(source_results: Path, output_results: Path) -> None:
    Config.BASE_RESULTS_DIR = str(output_results)
    Config.SEEDS = list(EXPECTED_SEEDS)

    rows, fidelity = collect_all_rows(source_results, output_results)
    master_csv = output_results / "comparison_master.csv"
    frame = reporting.save_comparison_csv(rows, str(master_csv))
    reporting.save_json(rows, str(output_results / "comparison_master.json"))

    aggregate = reporting.aggregate_seeds(frame)
    aggregate.to_csv(output_results / "comparison_seed_aggregate.csv", index=False)
    reporting.save_json(
        aggregate.to_dict(orient="records"),
        str(output_results / "comparison_seed_aggregate.json"),
    )
    reporting.write_markdown_summary(
        aggregate,
        str(output_results / "SUMMARY.md"),
        fidelity,
    )

    for variant in MODEL_VARIANTS:
        variant_dir = output_results / variant
        with np.load(
            variant_dir / f"seed_{EXPECTED_SEEDS[0]}" / "roc_preds.npz",
            allow_pickle=False,
        ) as archive:
            y_true = np.asarray(archive["y_test"])
            predictions = {
                key: np.asarray(archive[key]) for key in archive.files if key != "y_test"
            }
        reporting.plot_roc_overlay(
            predictions, y_true, variant, str(variant_dir / "roc_overlay.png")
        )
        for metric, higher_is_better in (
            ("auc", True), ("eer", False), ("f1", True), ("flops_reduction", True)
        ):
            reporting.plot_metric_bars(
                aggregate,
                variant,
                metric,
                str(variant_dir / f"bar_{metric}.png"),
                higher_is_better=higher_is_better,
            )
        reporting.plot_size_comparison(
            aggregate, variant, str(variant_dir / "size_compare.png")
        )
        reporting.plot_tradeoff(
            aggregate, variant, str(variant_dir / "tradeoff_auc_flops.png")
        )

def environment_summary() -> Dict[str, str]:
    import torchvision
    import torch_pruning

    return {
        "python": sys.version,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_pruning": getattr(torch_pruning, "__version__", "unknown"),
        "device": str(Config.DEVICE),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resume interrupted pruning experiment on Colab")
    parser.add_argument("--baseline-results-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--variant", choices=list(MODEL_VARIANTS), default="EffNetV2_L")
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--finetune-epochs", type=int, default=Config.FINETUNE_EPOCHS)
    parser.add_argument("--calib-batches", type=int, default=Config.CALIB_BATCHES)
    parser.add_argument("--n-bootstrap", type=int, default=Config.N_BOOTSTRAP)
    parser.add_argument("--n-permutation", type=int, default=Config.N_PERMUTATION)
    parser.add_argument(
        "--skip-stats",
        action="store_true",
        help="Finish models/predictions/reports, then run statistics later on a CPU runtime.",
    )
    parser.add_argument(
        "--fail-if-completed-model-incompatible",
        action="store_true",
        help="Stop instead of rerunning a completed method whose full model cannot be loaded.",
    )
    raw = list(sys.argv[1:] if argv is None else argv)
    return parser.parse_args(_strip_notebook_kernel_args(raw))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    source_results = args.baseline_results_dir.resolve()
    data_dir = args.data_dir.resolve()
    output_results = args.output_dir.resolve()
    feature_cache = args.feature_cache.resolve()
    output_results.mkdir(parents=True, exist_ok=True)
    feature_cache.parent.mkdir(parents=True, exist_ok=True)

    Config.FINETUNE_EPOCHS = args.finetune_epochs
    Config.CALIB_BATCHES = args.calib_batches
    Config.SEEDS = list(EXPECTED_SEEDS)
    Config.RANDOM_STATE = 42  # preserves the original RandomPruner configuration
    Config.BASE_RESULTS_DIR = str(output_results)

    summary = environment_summary()
    reporting.save_json(summary, str(output_results / "colab_environment.json"))
    print(json.dumps(summary, indent=2))

    validate_baseline_tree(source_results)
    cache_was_present = _nonempty(feature_cache)
    configure_data(data_dir, feature_cache, require_audio=not cache_was_present)
    print(f"Feature cache: {Config.CACHE_FILE}")
    if not cache_was_present:
        print("No feature cache exists yet; the unchanged loader will extract it from FLAC files.")
        from data import build_dataloaders
        train_dl, val_dl, _test_dl, x_test, y_test = build_dataloaders(Config)
    else:
        print("Existing feature cache detected; raw audio extraction will be skipped.")
        train_dl, val_dl, _test_dl, x_test, y_test = build_dataloaders_from_cache(feature_cache)
    y_test = np.asarray(y_test).astype(int).flatten()

    source_seed = source_results / args.variant / f"seed_{args.seed}"
    output_seed = output_results / args.variant / f"seed_{args.seed}"
    output_seed.mkdir(parents=True, exist_ok=True)
    baseline_path = source_seed / "baseline.pth"
    baseline = load_dense_baseline(baseline_path, args.variant, Config.DEVICE)

    baseline_metrics = _read_json(source_seed / "baseline" / "metrics.json")
    if baseline_metrics is not None and not _nonempty(output_seed / "baseline" / "metrics.json"):
        reporting.save_json(baseline_metrics, str(output_seed / "baseline" / "metrics.json"))

    base_complexity = complexity_report(baseline, Config.example_inputs())
    base_macs = base_complexity["macs"]
    base_params = base_complexity["params"]

    partial_path = output_seed / "roc_preds.partial.npz"
    predictions = load_partial_predictions(partial_path, y_test)
    if "baseline" not in predictions:
        print("Reconstructing baseline predictions for the interrupted seed...")
        predictions["baseline"] = predict_full(baseline, x_test, device=Config.DEVICE)
        _atomic_save_npz(partial_path, y_test, predictions)

    # The exact RNG state at the original interruption was not saved.  Reset to
    # the documented replication seed once before the resumed method sequence.
    # This changes no pruning formula or training hyperparameter and makes the
    # resumed work deterministic from this point forward.
    set_seed(args.seed)

    for method in PRUNER_ORDER:
        if method in predictions:
            print(f"[{method}] prediction already checkpointed; skipping.")
            continue

        completed_dir = choose_completed_method_dir(source_seed, output_seed, method)
        if completed_dir is not None:
            print(f"[{method}] completed artifact found; reconstructing predictions.")
            try:
                recovered_model = load_completed_method_model(
                    completed_dir, method, baseline, Config.DEVICE
                )
                predictions[method] = predict_full(
                    recovered_model, x_test, device=Config.DEVICE
                )
                _atomic_save_npz(partial_path, y_test, predictions)
                del recovered_model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            except Exception as exc:
                message = (
                    f"[{method}] saved model could not be loaded under this Colab environment: "
                    f"{type(exc).__name__}: {exc}"
                )
                print(message)
                save_error(output_seed / method / "LOAD_ERROR.json", "load_completed_model", exc)
                if args.fail_if_completed_model_incompatible:
                    raise RuntimeError(message) from exc
                print(f"[{method}] falling back to the unchanged pruning/fine-tuning pipeline.")

        try:
            pruned, method_predictions, _payload = run_pruner_unchanged(
                method,
                baseline,
                train_dl,
                val_dl,
                x_test,
                y_test,
                output_seed / method,
                args,
                base_macs,
                base_params,
            )
            predictions[method] = method_predictions
            _atomic_save_npz(partial_path, y_test, predictions)
            del pruned
        except Exception as exc:
            save_error(output_seed / method / "ERROR.json", "resume_method", exc)
            print(f"[{method}] failed and was checkpointed: {type(exc).__name__}: {exc}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    missing_predictions = [
        name for name in ("baseline", *PRUNER_ORDER) if name not in predictions
    ]
    if missing_predictions:
        raise RuntimeError(
            "Resume is incomplete. Fix/retry these methods; completed predictions will be reused: "
            + ", ".join(missing_predictions)
        )

    final_target_npz = output_seed / "roc_preds.npz"
    _atomic_save_npz(final_target_npz, y_test, predictions)
    print(f"Completed interrupted prediction archive: {final_target_npz}")

    copy_existing_prediction_archives(
        source_results,
        output_results,
        args.variant,
        args.seed,
        y_test,
    )
    create_reports(source_results, output_results)

    if args.skip_stats:
        print(
            "\nModel resume, prediction assembly, and reporting are complete. "
            "Switch Colab to a CPU runtime and run run_colab_stats_resumable.py."
        )
    else:
        Config.N_BOOTSTRAP = args.n_bootstrap
        Config.N_PERMUTATION = args.n_permutation
        from run_colab_stats_resumable import run_resumable_analysis

        run_resumable_analysis(
            output_results,
            Config,
            variants=list(MODEL_VARIANTS),
            seeds=list(EXPECTED_SEEDS),
        )
        print(f"\nResume and statistical analysis complete: {output_results}")
    return 0


if __name__ == "__main__":
    _status = main()
    if _status:
        raise SystemExit(_status)
