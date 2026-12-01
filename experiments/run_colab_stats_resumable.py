"""Run the statistical analysis with granular, deterministic checkpoints.

The statistical definitions remain in stats_analysis.py.  This wrapper runs
independent method/seed work units in parallel, checkpoints every completed
unit, and finally assembles the same per-variant and master result tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from config import Config, MODEL_VARIANTS
import stats_analysis


EXPECTED_SEEDS = (42, 123, 2024)
# Kept local so the CPU-only statistics process does not import every model and
# Torch-Pruning implementation merely to learn their canonical names.
PRUNER_ORDER = (
    "afbp", "attention_afbp", "global_attention_afbp",
    "matched_flop_global_attention_afbp", "global_afbp",
    "global_snip", "global_l1norm",
    "l1norm", "l2norm", "taylor", "fpgm",
    "random", "snip", "grasp", "slimming", "unstructured",
)
# Keep the historical default method list byte-for-byte stable so separate
# attention-aware experiments do not invalidate existing AFBP statistics
# checkpoints. A non-default proposed method is appended only for that run.
ALL_METHODS = (
    "baseline",
    *[
        method for method in PRUNER_ORDER
        if method not in {
            "attention_afbp", "global_attention_afbp",
            "matched_flop_global_attention_afbp", "global_afbp",
            "global_snip", "global_l1norm",
        }
    ],
)
IMPLEMENTATION_VERSION = "optimized-resampling-v2"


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


def _settings(config: Config, seeds: Sequence[int], proposed_method: str) -> Dict:
    settings = {
        "implementation_version": IMPLEMENTATION_VERSION,
        "seeds": list(seeds),
        "n_bootstrap": config.N_BOOTSTRAP,
        "n_permutation": config.N_PERMUTATION,
        "bootstrap_seed": config.BOOTSTRAP_SEED,
        "alpha": config.ALPHA,
        "strongest_baselines": list(config.STRONGEST_BASELINES),
        "metrics": list(config.STATS_METRICS),
        "ci_methods": list(
            dict.fromkeys(
                (*ALL_METHODS, proposed_method, *config.STRONGEST_BASELINES)
            )
        ),
    }
    if proposed_method != "afbp":
        settings["proposed_method"] = proposed_method
    return settings


def _atomic_json(value, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, default=str)
    os.replace(temporary, path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".writing")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _load_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        frame = pd.read_csv(path)
        return frame if not frame.empty else None
    except Exception:
        return None


def _load_json(path: Path) -> Optional[Dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        with path.open("r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else None
    except Exception:
        return None


def _worker_config(settings: Dict) -> SimpleNamespace:
    """Small picklable config view used by CPU worker processes."""
    return SimpleNamespace(
        N_BOOTSTRAP=settings["n_bootstrap"],
        N_PERMUTATION=settings["n_permutation"],
        BOOTSTRAP_SEED=settings["bootstrap_seed"],
        ALPHA=settings["alpha"],
        STATS_METRICS=list(settings["metrics"]),
    )


def _ci_worker(variant: str, method: str, seed_data: Dict, settings: Dict) -> List[Dict]:
    return stats_analysis.compute_method_ci_rows(
        variant, method, seed_data, _worker_config(settings)
    )


def _pair_seed_worker(
    seed: int,
    y_true: np.ndarray,
    score_afbp: np.ndarray,
    score_baseline: np.ndarray,
    settings: Dict,
) -> Dict:
    return stats_analysis.compute_seed_pair_results(
        seed,
        y_true,
        score_afbp,
        score_baseline,
        _worker_config(settings),
    )


def _settings_fingerprint(settings: Dict) -> str:
    payload = json.dumps(settings, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _resolved_workers(requested: int) -> int:
    available = os.cpu_count() or 1
    return max(1, min(requested if requested > 0 else available, available, 8))


def validate_prediction_tree(
    results_dir: Path,
    variants: Sequence[str],
    seeds: Sequence[int],
    baselines: Optional[Sequence[str]] = None,
    proposed_method: str = "afbp",
) -> None:
    """Validate only the methods requested for the current comparison.

    Full experiment archives contain every registered pruner, but ablations may
    intentionally train only a defensible subset. Dense baseline and AFBP are
    always required; ``baselines`` controls the pruning competitors that must
    be present in every seed archive.
    """
    problems = []
    requested_baselines = list(
        dict.fromkeys(Config.STRONGEST_BASELINES if baselines is None else baselines)
    )
    if proposed_method not in PRUNER_ORDER:
        raise ValueError(f"Unknown proposed method: {proposed_method!r}")
    unknown = sorted(set(requested_baselines) - (set(PRUNER_ORDER) - {proposed_method}))
    if unknown:
        raise ValueError(f"Unknown comparison baselines: {unknown}")
    expected_keys = {"y_test", "baseline", proposed_method, *requested_baselines}
    reference_y = None
    total = len(variants) * len(seeds)
    checked = 0
    for variant in variants:
        for seed in seeds:
            path = results_dir / variant / f"seed_{seed}" / "roc_preds.npz"
            if not path.is_file() or path.stat().st_size == 0:
                problems.append(f"missing: {path}")
                continue
            try:
                with np.load(path, allow_pickle=False) as archive:
                    missing_keys = expected_keys - set(archive.files)
                    if missing_keys:
                        problems.append(f"{path}: missing keys {sorted(missing_keys)}")
                    y = np.asarray(archive["y_test"]).astype(int).flatten()
                    if reference_y is None:
                        reference_y = y
                    elif not np.array_equal(reference_y, y):
                        problems.append(f"{path}: y_test differs from the other runs")
            except Exception as exc:
                problems.append(f"{path}: {type(exc).__name__}: {exc}")
            checked += 1
            print(
                f"[stats] Validation: {checked}/{total} prediction archives checked",
                flush=True,
            )
    if problems:
        raise RuntimeError("Prediction-tree validation failed:\n" + "\n".join(problems))


def _part_paths(parts_dir: Path, variant: str) -> Tuple[Path, Path, Path]:
    return (
        parts_dir / f"{variant}_ci.csv",
        parts_dir / f"{variant}_paired.csv",
        parts_dir / f"{variant}_complete.json",
    )


def _load_completed_part(
    parts_dir: Path, variant: str, expected_settings: Dict
) -> Optional[Tuple[pd.DataFrame, pd.DataFrame]]:
    ci_path, paired_path, marker_path = _part_paths(parts_dir, variant)
    if not (ci_path.is_file() and paired_path.is_file() and marker_path.is_file()):
        return None
    try:
        with marker_path.open("r", encoding="utf-8") as handle:
            marker = json.load(handle)
        if marker.get("settings") != expected_settings:
            return None
        return pd.read_csv(ci_path), pd.read_csv(paired_path)
    except Exception:
        return None


def _save_part(
    parts_dir: Path,
    variant: str,
    ci_frame: pd.DataFrame,
    paired_frame: pd.DataFrame,
    settings: Dict,
) -> None:
    parts_dir.mkdir(parents=True, exist_ok=True)
    ci_path, paired_path, marker_path = _part_paths(parts_dir, variant)
    ci_temp = ci_path.with_name(ci_path.name + ".writing")
    paired_temp = paired_path.with_name(paired_path.name + ".writing")
    ci_frame.to_csv(ci_temp, index=False)
    paired_frame.to_csv(paired_temp, index=False)
    os.replace(ci_temp, ci_path)
    os.replace(paired_temp, paired_path)
    _atomic_json({"variant": variant, "settings": settings}, marker_path)


def _run_variant_granular(
    results_dir: Path,
    parts_dir: Path,
    variant: str,
    seeds: Sequence[int],
    config: Config,
    settings: Dict,
    workers: int,
    force: bool,
    proposed_method: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run/resume one variant at method and baseline×seed granularity."""
    seed_data = stats_analysis.load_seed_predictions(str(results_dir), variant, list(seeds))
    available_seeds = sorted(seed_data)
    present_methods = {
        key
        for values in seed_data.values()
        for key in values
        if key != "y_test"
    }
    candidate_methods = list(settings["ci_methods"])
    methods = [method for method in candidate_methods if method in present_methods]
    baselines = [
        baseline
        for baseline in config.STRONGEST_BASELINES
        if baseline in present_methods
    ]
    if proposed_method not in present_methods:
        raise RuntimeError(
            f"{variant}: proposed-method predictions {proposed_method!r} are missing"
        )

    piece_dir = (
        parts_dir
        / "pieces"
        / variant
        / _settings_fingerprint(settings)
    )
    piece_dir.mkdir(parents=True, exist_ok=True)
    _atomic_json(settings, piece_dir / "settings.json")

    ci_frames: Dict[str, pd.DataFrame] = {}
    pair_seed_results: Dict[Tuple[str, int], Dict] = {}
    pending = {}

    for method in methods:
        path = piece_dir / f"ci--{method}.csv"
        saved = None if force else _load_csv(path)
        if saved is not None:
            ci_frames[method] = saved
            print(f"[stats] {variant}: CI {method} loaded", flush=True)

    for baseline in baselines:
        for seed in available_seeds:
            path = piece_dir / f"paired--{baseline}--seed-{seed}.json"
            saved = None if force else _load_json(path)
            if saved is not None:
                pair_seed_results[(baseline, seed)] = saved
                print(
                    f"[stats] {variant}: paired {baseline}/seed_{seed} loaded",
                    flush=True,
                )

    print(
        f"[stats] {variant}: workers={workers}; "
        f"CI pieces={len(methods)}, paired seed pieces={len(baselines) * len(available_seeds)}",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for method in methods:
            if method in ci_frames:
                continue
            subset = {
                seed: {"y_test": values["y_test"], method: values[method]}
                for seed, values in seed_data.items()
                if method in values
            }
            future = executor.submit(_ci_worker, variant, method, subset, settings)
            pending[future] = ("ci", method, None)

        for baseline in baselines:
            for seed in available_seeds:
                if (baseline, seed) in pair_seed_results:
                    continue
                values = seed_data[seed]
                future = executor.submit(
                    _pair_seed_worker,
                    seed,
                    values["y_test"],
                    values[proposed_method],
                    values[baseline],
                    settings,
                )
                pending[future] = ("paired", baseline, seed)

        completed = 0
        total = len(pending)
        started_at = time.monotonic()
        unfinished = set(pending)
        while unfinished:
            done, unfinished = wait(
                unfinished,
                timeout=60,
                return_when=FIRST_COMPLETED,
            )
            if not done:
                elapsed_minutes = (time.monotonic() - started_at) / 60.0
                print(
                    f"[stats] {variant}: still working; {completed}/{total} new pieces "
                    f"checkpointed, {len(unfinished)} running/queued "
                    f"({elapsed_minutes:.1f} min elapsed)",
                    flush=True,
                )
                continue
            for future in done:
                kind, name, seed = pending[future]
                value = future.result()
                completed += 1
                if kind == "ci":
                    frame = pd.DataFrame(value)
                    if frame.empty:
                        raise RuntimeError(f"{variant}/{name}: empty CI result")
                    ci_frames[name] = frame
                    _atomic_csv(frame, piece_dir / f"ci--{name}.csv")
                    label = f"CI {name}"
                else:
                    pair_seed_results[(name, int(seed))] = value
                    _atomic_json(
                        value,
                        piece_dir / f"paired--{name}--seed-{seed}.json",
                    )
                    label = f"paired {name}/seed_{seed}"
                elapsed_minutes = (time.monotonic() - started_at) / 60.0
                print(
                    f"[stats] {variant}: {label} checkpointed "
                    f"({completed}/{total} new pieces, {elapsed_minutes:.1f} min elapsed)",
                    flush=True,
                )

    ci_frame = pd.concat([ci_frames[method] for method in methods], ignore_index=True)
    paired_rows = []
    for baseline in baselines:
        results = {
            seed: pair_seed_results[(baseline, seed)]
            for seed in available_seeds
            if (baseline, seed) in pair_seed_results
        }
        paired_rows.extend(
            stats_analysis.combine_seed_pair_rows(
                variant,
                proposed_method,
                baseline,
                results,
                list(config.STATS_METRICS),
            )
        )
    paired_frame = stats_analysis.apply_holm_within_variant(
        pd.DataFrame(paired_rows), config.ALPHA
    )
    return ci_frame, paired_frame


def run_resumable_analysis(
    results_dir: Path,
    config: Config,
    variants: Sequence[str] = MODEL_VARIANTS,
    seeds: Sequence[int] = EXPECTED_SEEDS,
    force: bool = False,
    workers: int = 0,
    proposed_method: str = "afbp",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    results_dir = results_dir.resolve()
    variants = list(variants)
    seeds = list(seeds)
    print(
        f"[stats] Starting; validating prediction tree at {results_dir}",
        flush=True,
    )
    validate_prediction_tree(
        results_dir,
        variants,
        seeds,
        baselines=config.STRONGEST_BASELINES,
        proposed_method=proposed_method,
    )
    print("[stats] Prediction-tree validation complete", flush=True)

    parts_dir = results_dir / "stats_parts"
    settings = _settings(config, seeds, proposed_method)
    worker_count = _resolved_workers(workers)
    all_ci = []
    all_paired = []

    for variant in variants:
        saved = None if force else _load_completed_part(parts_dir, variant, settings)
        if saved is not None:
            print(f"[stats] {variant}: loading completed checkpoint")
            ci_frame, paired_frame = saved
        else:
            print(f"[stats] {variant}: running optimized equivalent analysis", flush=True)
            ci_frame, paired_frame = _run_variant_granular(
                results_dir,
                parts_dir,
                variant,
                seeds,
                config,
                settings,
                worker_count,
                force,
                proposed_method,
            )
            if ci_frame.empty or paired_frame.empty:
                raise RuntimeError(f"Statistical analysis returned an empty result for {variant}")
            _save_part(parts_dir, variant, ci_frame, paired_frame, settings)
            print(f"[stats] {variant}: checkpoint saved", flush=True)
        all_ci.append(ci_frame)
        all_paired.append(paired_frame)

    ci_master = pd.concat(all_ci, ignore_index=True)
    paired_master = pd.concat(all_paired, ignore_index=True)
    ci_master.to_csv(results_dir / "stats_ci.csv", index=False)
    paired_master.to_csv(results_dir / "stats_paired.csv", index=False)
    _atomic_json(ci_master.to_dict(orient="records"), results_dir / "stats_ci.json")
    _atomic_json(paired_master.to_dict(orient="records"), results_dir / "stats_paired.json")
    stats_analysis.write_stats_markdown(
        ci_master,
        paired_master,
        str(results_dir / "STATS_SUMMARY.md"),
        config,
        seeds,
    )
    print(f"[stats] Complete: {results_dir / 'STATS_SUMMARY.md'}")
    return ci_master, paired_master


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resumable Colab statistical analysis")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=list(MODEL_VARIANTS), default=list(MODEL_VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(EXPECTED_SEEDS))
    parser.add_argument("--n-bootstrap", type=int, default=Config.N_BOOTSTRAP)
    parser.add_argument("--n-permutation", type=int, default=Config.N_PERMUTATION)
    parser.add_argument("--alpha", type=float, default=Config.ALPHA)
    parser.add_argument(
        "--proposed-method",
        choices=list(PRUNER_ORDER),
        default="afbp",
        help=(
            "Prediction key treated as the proposed method. Defaults to afbp; "
            "use attention_afbp for the fixed-allocation attention experiment, "
            "global_attention_afbp for the channel-budget experiment, or one "
            "of the matched-FLOP global ablation or score-baseline methods."
        ),
    )
    parser.add_argument(
        "--baselines",
        nargs="+",
        choices=list(PRUNER_ORDER),
        default=None,
        help=(
            "Pruning baselines to compare against --proposed-method. Only these methods are "
            "required in each prediction archive. Defaults to "
            "Config.STRONGEST_BASELINES."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=0,
        help="CPU worker processes (0 = auto, capped at 8).",
    )
    parser.add_argument("--force", action="store_true")
    raw = list(sys.argv[1:] if argv is None else argv)
    return parser.parse_args(_strip_notebook_kernel_args(raw))


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    Config.N_BOOTSTRAP = args.n_bootstrap
    Config.N_PERMUTATION = args.n_permutation
    Config.ALPHA = args.alpha
    Config.SEEDS = list(args.seeds)
    if args.baselines is not None:
        Config.STRONGEST_BASELINES = list(dict.fromkeys(args.baselines))
    if args.proposed_method in Config.STRONGEST_BASELINES:
        raise ValueError("--proposed-method cannot also be listed in --baselines")
    run_resumable_analysis(
        args.results_dir,
        Config,
        variants=args.variants,
        seeds=args.seeds,
        force=args.force,
        workers=args.workers,
        proposed_method=args.proposed_method,
    )
    return 0


if __name__ == "__main__":
    _status = main()
    if _status:
        raise SystemExit(_status)
