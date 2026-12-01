# ============================================================================
# run_comparison.py — Master experiment runner
# ----------------------------------------------------------------------------
# For every EfficientNet-V2 variant {S, M, L}:
#   1. Train the dense baseline ONCE (best-Val-AUC checkpoint).
#   2. For every registered pruner: deep-copy the trained baseline, prune it to
#      40 % sparsity over the AFBP scope, fine-tune under an IDENTICAL regime,
#      then evaluate the full metric battery (classification + complexity +
#      hardware) and persist everything.
#   3. Aggregate all variants×methods into a master CSV/JSON, a Markdown digest
#      (incl. the official-vs-reimplementation fidelity table), and comparison
#      plots (metric bars, ROC overlay, size bars, accuracy/efficiency trade-off).
#
# Usage examples
# --------------
#   python run_comparison.py                       # full run, all variants+pruners
#   python run_comparison.py --variants EffNetV2_S
#   python run_comparison.py --pruners afbp l1norm fpgm
#   python run_comparison.py --smoke               # synthetic data, offline, tiny
#   python run_comparison.py --afbp-native         # also run your hand-written AFBP
# ============================================================================

import argparse
import copy
import json
import os
from typing import Dict, List

import numpy as np
import torch

from config import Config, MODEL_VARIANTS
from models import build_model, get_afbp_target_convs
from engine import set_seed, train_model, predict_full
from metrics import compute_classification_metrics, complexity_report, benchmark_model
import reporting
import pruners
from pruners import PRUNER_ORDER, get_pruner


def _atomic_torch_save(value, path: str) -> None:
    """Prevent an interrupted Drive write from looking like a valid checkpoint."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    torch.save(value, temporary)
    os.replace(temporary, path)


def _atomic_npz_save(path: str, y_test, predictions: Dict[str, np.ndarray]) -> None:
    temporary = path + ".tmp.npz"
    np.savez(temporary, y_test=y_test, **predictions)
    os.replace(temporary, path)


def _completed_dense_result(variant, seed, data, config):
    """Return a validated completed dense row/prediction, or ``None``."""
    seed_dir = os.path.join(config.BASE_RESULTS_DIR, variant, f"seed_{seed}")
    checkpoint = os.path.join(seed_dir, "baseline.pth")
    metrics_path = os.path.join(seed_dir, "baseline", "metrics.json")
    predictions_path = os.path.join(seed_dir, "roc_preds.npz")
    if not all(os.path.isfile(path) and os.path.getsize(path) > 0 for path in (
        checkpoint, metrics_path, predictions_path
    )):
        return None
    with open(metrics_path, "r") as handle:
        row = json.load(handle)
    # Repair dense rows produced before baseline-relative complexity values
    # were explicitly represented. The checkpoint/predictions are already
    # complete, so this is reporting recovery and must not trigger retraining.
    repaired = False
    for key, value in {
        "param_reduction": 0.0,
        "flops_reduction": 0.0,
        "compression_ratio": 1.0,
    }.items():
        if row.get(key) is None:
            row[key] = value
            repaired = True
    if repaired:
        reporting.save_json(row, metrics_path)
    expected = {
        "variant": variant,
        "method": "baseline",
        "seed": seed,
        "utterance_mode": config.UTTERANCE_MODE,
        "segment_hop": config.SEGMENT_HOP,
        "segment_aggregation": config.SEGMENT_AGGREGATION,
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(
                f"Existing dense result {metrics_path} has {key}={row.get(key)!r}; "
                f"requested {value!r}. Use a separate results directory."
            )
    if config.SEGMENT_AGGREGATION in {"mean_embedding", "attention"}:
        if row.get("train_segments_per_utterance") != config.TRAIN_SEGMENTS_PER_UTTERANCE:
            raise ValueError(f"Training segment count differs in {metrics_path}")
    if config.SEGMENT_AGGREGATION == "attention":
        if row.get("attention_hidden_dim") != config.ATTENTION_HIDDEN_DIM:
            raise ValueError(f"Attention width differs in {metrics_path}")
    with np.load(predictions_path, allow_pickle=False) as archive:
        if not {"y_test", "baseline"}.issubset(archive.files):
            return None
        saved_y = np.asarray(archive["y_test"]).astype(int).ravel()
        expected_y = np.asarray(data[4]).astype(int).ravel()
        baseline_predictions = np.asarray(archive["baseline"]).astype(float).ravel()
    if not np.array_equal(saved_y, expected_y):
        raise ValueError(f"Evaluation labels differ in {predictions_path}")
    if len(baseline_predictions) != len(expected_y) or not np.isfinite(
        baseline_predictions
    ).all():
        raise ValueError(f"Invalid baseline predictions in {predictions_path}")
    return row, {"baseline": baseline_predictions}


def _guard_no_stale_pruners(variant, seed, config) -> None:
    seed_dir = os.path.join(config.BASE_RESULTS_DIR, variant, f"seed_{seed}")
    existing = []
    for method in PRUNER_ORDER:
        method_dir = os.path.join(seed_dir, method)
        if os.path.isfile(os.path.join(method_dir, "metrics.json")):
            existing.append(method)
    if existing:
        raise RuntimeError(
            f"Refusing to replace dense baseline {variant}/seed_{seed} because "
            f"downstream pruner artifacts already exist: {existing}. Use a new "
            "results directory so checkpoint lineage remains valid."
        )


# ----------------------------------------------------------------------------
# Data providers
# ----------------------------------------------------------------------------
def get_real_data(config):
    from data import build_dataloaders
    return build_dataloaders(config)


def get_synthetic_data(config, n_train=128, n_val=64, n_test=64):
    """Deterministic random tensors for offline smoke-testing / CI. Shapes match
    the real pipeline: (N, 1, 64, 64) inputs, binary labels."""
    g = torch.Generator().manual_seed(config.RANDOM_STATE)

    def make(n):
        x = torch.randn(n, config.INPUT_CHANNELS, config.INPUT_H, config.INPUT_W, generator=g)
        y = (torch.rand(n, generator=g) > 0.5).float()
        # Inject weak signal so AUC is not degenerate.
        x += (y.view(-1, 1, 1, 1) * 0.15)
        return x, y

    from torch.utils.data import TensorDataset, DataLoader
    xtr, ytr = make(n_train)
    xva, yva = make(n_val)
    xte, yte = make(n_test)
    bs = min(config.BATCH_SIZE, 16)
    train_dl = DataLoader(TensorDataset(xtr, ytr), batch_size=bs, shuffle=True)
    val_dl = DataLoader(TensorDataset(xva, yva), batch_size=bs)
    test_dl = DataLoader(TensorDataset(xte, yte), batch_size=bs)
    return train_dl, val_dl, test_dl, xte, yte.numpy()


# ----------------------------------------------------------------------------
# Row assembly
# ----------------------------------------------------------------------------
def build_row(variant, method, seed, describe, cls_metrics, cx, bench, config,
              finetune_epochs) -> Dict:
    row = {
        "variant": variant,
        "method": method,
        "seed": seed,
        "kind": describe.get("kind", ""),
        "fidelity": describe.get("official", ""),
        "reference": describe.get("reference", ""),
        "target_sparsity": config.TARGET_SPARSITY,
        "finetune_epochs": finetune_epochs,
        "utterance_mode": config.UTTERANCE_MODE,
        "segment_frames": config.SEGMENT_FRAMES,
        "segment_hop": config.SEGMENT_HOP,
        "segment_aggregation": config.SEGMENT_AGGREGATION,
        "utterance_batch_size": config.BATCH_SIZE,
        "segment_forward_batch": config.SEGMENT_FORWARD_BATCH,
        "train_segments_per_utterance": (
            config.TRAIN_SEGMENTS_PER_UTTERANCE
            if config.SEGMENT_AGGREGATION in {"mean_embedding", "attention"}
            else 1
        ),
        "attention_hidden_dim": (
            config.ATTENTION_HIDDEN_DIM
            if config.SEGMENT_AGGREGATION == "attention"
            else None
        ),
        "attention_type": (
            config.ATTENTION_TYPE
            if config.SEGMENT_AGGREGATION == "attention"
            else None
        ),
        "train_segment_sampling": (
            config.TRAIN_SEGMENT_SAMPLING
            if config.SEGMENT_AGGREGATION in {"mean_embedding", "attention"}
            else "single_uniform_random_start"
        ),
        "eval_segments_mean": config.EVAL_SEGMENTS_MEAN,
        "eval_segments_median": config.EVAL_SEGMENTS_MEDIAN,
        "eval_segments_max": config.EVAL_SEGMENTS_MAX,
        "complexity_scope": "single_64_frame_segment",
        "hardware_scope": "single_64_frame_segment",
    }
    row.update({k: cls_metrics.get(k) for k in
                ["accuracy", "auc", "eer", "precision", "recall", "f1",
                 "precision_macro", "recall_macro", "f1_macro", "acer"]})
    row.update({k: cx.get(k) for k in
                ["params", "params_nonzero", "macs", "flops", "weight_sparsity",
                 "param_reduction", "flops_reduction", "compression_ratio",
                 "measured_only"]})
    row.update({k: bench.get(k) for k in
                ["cpu_latency_ms", "gpu_latency_ms",
                 "cpu_throughput_sps", "gpu_throughput_sps"]})
    return row


# ----------------------------------------------------------------------------
# Per-variant, per-seed experiment
# ----------------------------------------------------------------------------
# NOTE ON MULTI-SEED DESIGN: `data` (dataloaders + fixed test tensors) is
# loaded ONCE per variant in main() and passed unchanged into every seed's
# call here. This is deliberate: the ASVspoof2019-LA eval-protocol test set
# is deterministic (independent of RANDOM_STATE — see data.py), so keeping
# the SAME test set across seeds is what makes the paired statistical tests
# in stats_analysis.py valid (AFBP and every baseline must be scored on
# identical test utterances to be paired). Only the baseline's initial
# weights, training stochasticity, calibration-batch order, and fine-tuning
# trajectory vary across seeds via `set_seed(seed)` below.
def run_variant(variant, seed, data, config, pruner_names, args, all_rows, fidelity_map):
    train_dl, val_dl, test_dl, x_test, y_test = data
    variant_dir = os.path.join(config.BASE_RESULTS_DIR, variant)
    seed_dir = os.path.join(variant_dir, f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    example_inputs = config.example_inputs()

    print(f"\n{'=' * 70}\nVARIANT: {variant}  |  SEED: {seed}\n{'=' * 70}")

    # ---- 1. Train dense baseline once (per seed) ---------------------------
    _guard_no_stale_pruners(variant, seed, config)
    set_seed(seed)
    baseline = build_model(
        variant,
        pretrained=(not args.no_pretrained and not args.smoke),
        segment_aggregation=config.SEGMENT_AGGREGATION,
        attention_hidden_dim=config.ATTENTION_HIDDEN_DIM,
    )
    # Model construction consumes a different number of random draws when an
    # attention head is present. Reset so matched mean/attention controls see
    # identical shuffle, segment-sampling, and dropout sequences.
    set_seed(seed)
    baseline, base_hist = train_model(
        baseline, train_dl, val_dl, args.epochs, config.LEARNING_RATE, device=config.DEVICE
    )
    _atomic_torch_save(baseline.state_dict(), os.path.join(seed_dir, "baseline.pth"))

    base_preds = predict_full(baseline, x_test, device=config.DEVICE)
    base_cls = compute_classification_metrics(y_test, base_preds)
    base_cx = complexity_report(baseline, example_inputs)
    base_bench = benchmark_model(baseline, example_inputs,
                                 warmup=config.BENCH_WARMUP, iters=config.BENCH_ITERS,
                                 throughput_batch=config.BENCH_THROUGHPUT_BATCH)
    base_macs, base_params = base_cx["macs"], base_cx["params"]

    base_row = build_row(variant, "baseline", seed,
                         {"kind": "dense", "official": "-", "reference": "unpruned model"},
                         base_cls, base_cx, base_bench, config, finetune_epochs=0)
    all_rows.append(base_row)
    reporting.save_json(base_row, os.path.join(seed_dir, "baseline", "metrics.json"))

    preds_by_method: Dict[str, np.ndarray] = {"baseline": base_preds}

    # ---- 2. Each pruner ----------------------------------------------------
    for method in pruner_names:
        print(f"\n{'-' * 60}\n[{variant}] Pruner: {method}  (seed {seed})\n{'-' * 60}")
        method_dir = os.path.join(seed_dir, method)
        os.makedirs(method_dir, exist_ok=True)

        # Fresh copy of the trained baseline (identical starting point). Reset
        # before calibration so every data-dependent criterion observes the
        # same seed-specific crops and loader order.
        set_seed(seed)
        model_copy = copy.deepcopy(baseline).to(config.DEVICE)
        target_convs = get_afbp_target_convs(model_copy)
        print(f"    scope: {len(target_convs)} prunable expansion convs")

        PrunerCls = get_pruner(method)
        pruner = PrunerCls(config, target_convs)
        fidelity_map.setdefault(method, pruner.describe())

        try:
            pruned = pruner.prune(model_copy, calib_loader=train_dl,
                                  example_inputs=example_inputs)
        except Exception as e:  # noqa: BLE001
            print(f"    ⚠️ {method} failed during pruning: {e}")
            reporting.save_json({"error": str(e)},
                                os.path.join(method_dir, "ERROR.json"))
            continue

        # Calibration consumes loader/RNG state for data-dependent methods but
        # not for magnitude/random methods. Reset again so this difference
        # cannot change the fine-tuning crop sequence or shuffle order.
        set_seed(seed)
        pruned, ft_hist = train_model(
            pruned, train_dl, val_dl, args.finetune_epochs, config.FINETUNE_LR,
            device=config.DEVICE
        )

        # Bake unstructured masks (if any) before measuring.
        if hasattr(pruner, "finalize"):
            pruner.finalize(pruned)

        # Evaluate.
        preds = predict_full(pruned, x_test, device=config.DEVICE)
        cls_metrics = compute_classification_metrics(y_test, preds)
        cx = complexity_report(
            pruned, example_inputs,
            baseline_macs=base_macs, baseline_params=base_params,
            measured_only=getattr(pruner, "measured_only", False),
        )
        bench = benchmark_model(pruned, example_inputs,
                                warmup=config.BENCH_WARMUP, iters=config.BENCH_ITERS,
                                throughput_batch=config.BENCH_THROUGHPUT_BATCH)

        row = build_row(variant, method, seed, pruner.describe(),
                        cls_metrics, cx, bench, config, args.finetune_epochs)
        all_rows.append(row)
        preds_by_method[method] = preds

        # Persist per-method artifacts.
        reporting.save_json(
            {"metrics": cls_metrics, "complexity": cx, "benchmark": bench,
             "describe": pruner.describe(), "finetune_history": ft_hist},
            os.path.join(method_dir, "metrics.json"),
        )
        if pruner.kind == "structured":
            _atomic_torch_save(pruned, os.path.join(method_dir, "pruned_full_model.pt"))
        else:
            _atomic_torch_save(
                pruned.state_dict(), os.path.join(method_dir, "pruned_state.pth")
            )

        print(f"    AUC {base_cls['auc']:.4f} → {cls_metrics['auc']:.4f} | "
              f"params {base_params:,} → {cx['params']:,} "
              f"(↓{cx.get('param_reduction', 0)*100:.1f}%) | "
              f"FLOPs ↓{cx.get('flops_reduction', 0)*100:.1f}%")

    # ---- 3. Optional: your hand-written native AFBP -----------------------

    # ---- Persist this seed's predictions for the stats-analysis layer ------
    # stats_analysis.py reads exactly this file (per variant × seed) to run
    # bootstrap CIs and paired significance tests; every method's predictions
    # and the shared y_test are keyed by name so downstream code can look
    # them up without touching training/pruning at all.
    _atomic_npz_save(
        os.path.join(seed_dir, "roc_preds.npz"), y_test, preds_by_method
    )

    return preds_by_method


# ----------------------------------------------------------------------------
# Per-variant reporting — runs ONCE after all seeds for a variant finish.
# Bar/size/trade-off plots use the seed-averaged table (mean across seeds per
# method); the ROC overlay uses the first seed's predictions as a single
# representative curve (ROC curves themselves aren't meaningfully averaged
# across seeds, unlike scalar metrics).
# ----------------------------------------------------------------------------
def finalize_variant_reporting(variant, config, all_rows, first_seed_preds, first_seed_y_test):
    import pandas as pd
    variant_dir = os.path.join(config.BASE_RESULTS_DIR, variant)
    variant_rows = [r for r in all_rows if r["variant"] == variant]
    df = pd.DataFrame(variant_rows)
    agg_df = reporting.aggregate_seeds(df)

    if first_seed_preds is not None:
        reporting.plot_roc_overlay(first_seed_preds, first_seed_y_test, variant,
                                   os.path.join(variant_dir, "roc_overlay.png"))
    for metric, hib in [("auc", True), ("eer", False), ("f1", True),
                        ("flops_reduction", True)]:
        reporting.plot_metric_bars(agg_df, variant, metric,
                                   os.path.join(variant_dir, f"bar_{metric}.png"),
                                   higher_is_better=hib)
    reporting.plot_size_comparison(agg_df, variant, os.path.join(variant_dir, "size_compare.png"))
    reporting.plot_tradeoff(agg_df, variant, os.path.join(variant_dir, "tradeoff_auc_flops.png"))
    return agg_df


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main(argv=None):
    """Run the experiment from the CLI or directly from a notebook.

    Passing an explicit argument list avoids both a subprocess and Jupyter's
    injected ``-f kernel.json`` argument, while allowing tqdm.auto to render a
    native notebook progress widget.
    """
    parser = argparse.ArgumentParser(description="EfficientNet-V2 AFBP vs. baselines")
    parser.add_argument("--variants", nargs="+", default=list(MODEL_VARIANTS),
                        choices=list(MODEL_VARIANTS))
    parser.add_argument("--pruners", nargs="+", default=PRUNER_ORDER)
    parser.add_argument(
        "--dense-only",
        action="store_true",
        help="train/evaluate only the dense model; use the resumable pruner runner afterwards",
    )
    parser.add_argument(
        "--force-retrain-dense",
        action="store_true",
        help="retrain a completed dense seed (still refuses if pruner artifacts exist)",
    )
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--finetune-epochs", type=int, default=Config.FINETUNE_EPOCHS)
    parser.add_argument("--calib-batches", type=int, default=Config.CALIB_BATCHES)
    parser.add_argument("--results-dir", type=str, default=Config.BASE_RESULTS_DIR)
    parser.add_argument(
        "--utterance-mode", choices=["first", "full"], default=Config.UTTERANCE_MODE,
        help="'first' preserves the historical first-second crop; 'full' uses "
             "segmented complete utterances with the selected aggregation.",
    )
    parser.add_argument(
        "--full-feature-cache", type=str, default=Config.FULL_CACHE_FILE,
        help="separate variable-length log-mel cache used only in full mode",
    )
    parser.add_argument(
        "--segment-aggregation",
        choices=["mean_logit", "mean_embedding", "attention"],
        default=Config.SEGMENT_AGGREGATION,
        help="full-utterance aggregation; attention is learned with an utterance-level loss",
    )
    parser.add_argument(
        "--train-segments-per-utterance",
        type=int,
        default=Config.TRAIN_SEGMENTS_PER_UTTERANCE,
        help="temporally distributed segments sampled per training utterance in attention mode",
    )
    parser.add_argument(
        "--attention-hidden-dim",
        type=int,
        default=Config.ATTENTION_HIDDEN_DIM,
        help="hidden width of the lightweight attention scoring head",
    )
    parser.add_argument("--segment-hop", type=int, default=Config.SEGMENT_HOP)
    parser.add_argument(
        "--segment-forward-batch", type=int, default=Config.SEGMENT_FORWARD_BATCH,
        help="maximum number of flattened evaluation segments sent through the GPU at once",
    )
    parser.add_argument(
        "--show-progress", action="store_true",
        help="force live tqdm progress bars in notebooks and terminals",
    )
    parser.add_argument(
        "--progress-mininterval", type=float, default=Config.PROGRESS_MININTERVAL,
        help="minimum seconds between progress refreshes (larger avoids Colab line spam)",
    )
    parser.add_argument("--seed", type=int, default=Config.RANDOM_STATE,
                        help="master reproducibility seed (global RNG init, synthetic-data "
                             "generation in --smoke mode). NOT the multi-seed replication "
                             "list — use --seeds for that.")
    parser.add_argument("--seeds", nargs="+", type=int, default=Config.SEEDS,
                        help="one independent train→prune→fine-tune→evaluate run per seed "
                             "listed here, for every (variant, method). Editable here or via "
                             "config.py's Config.SEEDS / the ASV_SEEDS env var.")
    parser.add_argument("--smoke", action="store_true",
                        help="synthetic data, random init, tiny epochs (offline test)")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="skip ImageNet weight download")
    parser.add_argument("--skip-stats", action="store_true",
                        help="skip the post-hoc statistical-analysis layer (stats_analysis.py)")
    parser.add_argument("--n-bootstrap", type=int, default=Config.N_BOOTSTRAP,
                        help="bootstrap resamples for CIs / paired bootstrap test (stats layer only)")
    args = parser.parse_args(argv)

    # Apply overrides to the shared Config.
    Config.BASE_RESULTS_DIR = args.results_dir
    Config.CALIB_BATCHES = args.calib_batches
    Config.RANDOM_STATE = args.seed
    Config.SEEDS = args.seeds
    Config.N_BOOTSTRAP = args.n_bootstrap
    Config.UTTERANCE_MODE = args.utterance_mode
    Config.FULL_CACHE_FILE = args.full_feature_cache
    Config.SEGMENT_AGGREGATION = args.segment_aggregation
    Config.TRAIN_SEGMENTS_PER_UTTERANCE = args.train_segments_per_utterance
    Config.ATTENTION_HIDDEN_DIM = args.attention_hidden_dim
    Config.SEGMENT_HOP = args.segment_hop
    Config.SEGMENT_FORWARD_BATCH = args.segment_forward_batch
    Config.FORCE_PROGRESS = args.show_progress
    Config.PROGRESS_MININTERVAL = args.progress_mininterval
    if (Config.SEGMENT_HOP <= 0 or Config.SEGMENT_FORWARD_BATCH <= 0
            or Config.TRAIN_SEGMENTS_PER_UTTERANCE <= 0
            or Config.ATTENTION_HIDDEN_DIM <= 0):
        parser.error("segment, batching, and attention dimensions must be positive")
    if (Config.SEGMENT_AGGREGATION in {"mean_embedding", "attention"}
            and Config.UTTERANCE_MODE != "full"):
        parser.error("utterance embedding aggregation requires --utterance-mode full")
    if Config.PROGRESS_MININTERVAL <= 0:
        parser.error("--progress-mininterval must be positive")
    if args.smoke:
        args.epochs = min(args.epochs, 1)
        args.finetune_epochs = min(args.finetune_epochs, 1)
        Config.CALIB_BATCHES = min(Config.CALIB_BATCHES, 3)
        Config.BENCH_WARMUP, Config.BENCH_ITERS = 2, 5
        Config.SLIMMING_SPARSITY_EPOCHS = 1

    os.makedirs(Config.BASE_RESULTS_DIR, exist_ok=True)
    set_seed(Config.RANDOM_STATE)
    selected_pruners = [] if args.dense_only else args.pruners
    print(f"Device: {Config.DEVICE} | variants={args.variants} | pruners={selected_pruners} | "
          f"seeds={Config.SEEDS} | utterance_mode={Config.UTTERANCE_MODE} | "
          f"aggregation={Config.SEGMENT_AGGREGATION}")

    all_rows: List[Dict] = []
    fidelity_map: Dict[str, Dict] = {}

    for variant in args.variants:
        # Loaded ONCE per variant (not per seed) so every seed's baseline is
        # pruned/fine-tuned/evaluated against the IDENTICAL test set — this
        # is what makes the paired significance tests in stats_analysis.py
        # valid. See the docstring on run_variant() for details.
        if args.smoke:
            data = get_synthetic_data(Config)
        else:
            data = get_real_data(Config)

        first_seed_preds, first_seed_y_test = None, None
        for i, seed in enumerate(Config.SEEDS):
            completed = None
            if args.dense_only and not args.force_retrain_dense:
                completed = _completed_dense_result(variant, seed, data, Config)
            if completed is not None:
                row, preds_by_method = completed
                all_rows.append(row)
                print(f"[resume] {variant}/seed_{seed}: dense result already complete; skipping")
            else:
                preds_by_method = run_variant(
                    variant, seed, data, Config, selected_pruners,
                    args, all_rows, fidelity_map
                )
            if i == 0:
                first_seed_preds, first_seed_y_test = preds_by_method, data[4]

        finalize_variant_reporting(variant, Config, all_rows, first_seed_preds, first_seed_y_test)

    # ---- Master aggregation (raw, one row per variant × seed × method) -----
    csv_path = os.path.join(Config.BASE_RESULTS_DIR, "comparison_master.csv")
    # Colab-safe seed-by-seed execution calls main() more than once. Preserve
    # prior completed seeds/methods and replace only matching identities.
    import pandas as pd
    current = reporting.rows_to_dataframe(all_rows)
    if os.path.isfile(csv_path):
        previous = pd.read_csv(csv_path)
        current = pd.concat([previous, current], ignore_index=True, sort=False)
        current = current.drop_duplicates(
            subset=["variant", "method", "seed"], keep="last"
        )
    df = reporting.rows_to_dataframe(current.to_dict(orient="records"))
    df.to_csv(csv_path, index=False)
    reporting.save_json(
        df.to_dict(orient="records"),
        os.path.join(Config.BASE_RESULTS_DIR, "comparison_master.json"),
    )

    # ---- Seed-averaged summary (mean ± std over Config.SEEDS) --------------
    agg_df = reporting.aggregate_seeds(df)
    agg_csv_path = os.path.join(Config.BASE_RESULTS_DIR, "comparison_seed_aggregate.csv")
    agg_df.to_csv(agg_csv_path, index=False)
    reporting.save_json(agg_df.to_dict(orient="records"),
                        os.path.join(Config.BASE_RESULTS_DIR, "comparison_seed_aggregate.json"))

    reporting.write_markdown_summary(
        agg_df, os.path.join(Config.BASE_RESULTS_DIR, "SUMMARY.md"), fidelity_map
    )
    print(f"\n✅ Done. Raw per-seed table   → {csv_path}")
    print(f"✅ Seed-averaged summary      → {agg_csv_path}")
    print(agg_df.to_string(index=False))

    # ---- Statistical-analysis layer (bootstrap CIs + paired significance) --
    # Purely additive: reads the roc_preds.npz files just written and never
    # touches training/pruning. Can also be re-run standalone later via
    # `python stats_analysis.py --results-dir <dir>` without retraining.
    if not args.skip_stats and not args.dense_only:
        import stats_analysis
        stats_analysis.run_full_analysis(Config, results_dir=Config.BASE_RESULTS_DIR,
                                         variants=args.variants, seeds=Config.SEEDS)


if __name__ == "__main__":
    main()
