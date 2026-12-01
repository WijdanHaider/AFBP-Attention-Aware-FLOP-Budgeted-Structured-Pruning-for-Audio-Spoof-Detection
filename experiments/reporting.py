# ============================================================================
# reporting.py — Aggregation, CSV/JSON export, and comparison plots.
# ----------------------------------------------------------------------------
# All tabular results flow through `rows` (a list of flat dicts, one per
# variant×method). This module turns them into machine-readable tables and
# human-readable figures. Nothing here trains or prunes.
# ============================================================================

import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc as sk_auc


# Ordered columns for the master comparison table.
METRIC_COLUMNS = [
    "variant", "method", "seed", "kind", "fidelity",
    # classification (at EER threshold)
    "accuracy", "auc", "eer", "precision", "recall", "f1",
    "precision_macro", "recall_macro", "f1_macro", "acer",
    # complexity
    "params", "params_nonzero", "macs", "flops", "weight_sparsity",
    "param_reduction", "flops_reduction", "compression_ratio",
    # hardware
    "cpu_latency_ms", "gpu_latency_ms",
    "cpu_throughput_sps", "gpu_throughput_sps",
    # bookkeeping
    "finetune_epochs", "target_sparsity", "measured_only",
    # preprocessing ablation provenance
    "utterance_mode", "segment_frames", "segment_hop", "segment_aggregation",
    "utterance_batch_size", "segment_forward_batch",
    "train_segments_per_utterance", "attention_hidden_dim",
    "attention_type", "train_segment_sampling",
    "complexity_scope", "hardware_scope",
    "eval_segments_mean", "eval_segments_median", "eval_segments_max",
]


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(path)


def rows_to_dataframe(rows: List[Dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    # Keep known columns first (in order), then append any extras.
    cols = [c for c in METRIC_COLUMNS if c in df.columns]
    extras = [c for c in df.columns if c not in cols]
    return df[cols + extras]


def save_comparison_csv(rows: List[Dict], path: str) -> pd.DataFrame:
    df = rows_to_dataframe(rows)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    return df


def aggregate_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse the per-seed rows for each (variant, method) into one summary
    row: numeric metrics become their across-seed mean, with a companion
    `<metric>_std` population-SD column for backward compatibility plus a
    `<metric>_std_sample` column (ddof=1) for publication reporting. Non-
    numeric columns (kind, fidelity, reference) take
    the first seed's value, since they don't vary across seeds. A `n_seeds`
    column records how many seeds actually contributed.

    This is a REPORTING-ONLY aggregation — the raw per-seed rows are always
    saved separately (comparison_master.csv/json) and untouched by this
    function; it exists purely to make bar/size/trade-off plots and the
    Markdown digest readable when multiple seeds are present.
    """
    if df.empty or "seed" not in df.columns:
        return df.copy()

    group_cols = ["variant", "method"]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in group_cols and c != "seed"]
    other_cols = [c for c in df.columns if c not in numeric_cols + group_cols + ["seed"]]

    means = df.groupby(group_cols, as_index=False)[numeric_cols].mean()
    stds = df.groupby(group_cols, as_index=False)[numeric_cols].std(ddof=0)
    stds = stds.rename(columns={c: f"{c}_std" for c in numeric_cols})
    sample_stds = df.groupby(group_cols, as_index=False)[numeric_cols].std(ddof=1)
    sample_stds = sample_stds.rename(
        columns={c: f"{c}_std_sample" for c in numeric_cols}
    )
    counts = df.groupby(group_cols, as_index=False).size().rename(columns={"size": "n_seeds"})

    out = (
        means.merge(stds, on=group_cols)
        .merge(sample_stds, on=group_cols)
        .merge(counts, on=group_cols)
    )
    if other_cols:
        firsts = df.groupby(group_cols, as_index=False)[other_cols].first()
        out = out.merge(firsts, on=group_cols)

    metric_order = [c for c in METRIC_COLUMNS if c in out.columns and c not in group_cols + ["seed"]]
    ordered = group_cols + ["n_seeds"] + metric_order
    extras = [c for c in out.columns if c not in ordered]
    return out[ordered + extras]


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_metric_bars(df: pd.DataFrame, variant: str, metric: str, save_path: str,
                     higher_is_better: bool = True):
    sub = df[df["variant"] == variant].copy()
    if sub.empty or metric not in sub.columns:
        return
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    sub = sub.dropna(subset=[metric])
    if sub.empty:
        return
    sub = sub.sort_values(metric, ascending=not higher_is_better)
    plt.figure(figsize=(10, 5), dpi=110)
    colors = ["#d1495b" if m == "afbp" else "#3b7dd8" for m in sub["method"]]
    plt.bar(sub["method"], sub[metric], color=colors, alpha=0.9)
    plt.title(f"{variant} — {metric} by pruning method")
    plt.ylabel(metric)
    plt.xticks(rotation=35, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_tradeoff(df: pd.DataFrame, variant: str, save_path: str,
                  x="flops_reduction", y="auc"):
    sub = df[df["variant"] == variant].copy()
    if sub.empty or x not in sub.columns or y not in sub.columns:
        return
    sub[x] = pd.to_numeric(sub[x], errors="coerce")
    sub[y] = pd.to_numeric(sub[y], errors="coerce")
    sub = sub.dropna(subset=[x, y])
    if sub.empty:
        return
    plt.figure(figsize=(8, 6), dpi=110)
    for _, r in sub.iterrows():
        is_afbp = r["method"] == "afbp"
        plt.scatter(r[x], r[y], s=140 if is_afbp else 80,
                    c="#d1495b" if is_afbp else "#3b7dd8",
                    edgecolors="k", zorder=3)
        plt.annotate(r["method"], (r[x], r[y]),
                     textcoords="offset points", xytext=(6, 4), fontsize=8)
    plt.xlabel(f"{x} (higher = smaller model)")
    plt.ylabel(f"{y} (higher = better)")
    plt.title(f"{variant} — accuracy/efficiency trade-off")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_roc_overlay(preds_by_method: Dict[str, np.ndarray], y_true: np.ndarray,
                     variant: str, save_path: str):
    plt.figure(figsize=(8, 7), dpi=110)
    for method, scores in preds_by_method.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        lw = 2.4 if method == "afbp" else 1.3
        plt.plot(fpr, tpr, lw=lw, label=f"{method} (AUC={sk_auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{variant} — ROC overlay (all pruners)")
    plt.legend(fontsize=8, loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_size_comparison(df: pd.DataFrame, variant: str, save_path: str):
    sub = df[df["variant"] == variant].copy()
    if sub.empty:
        return
    sub = sub.sort_values("params")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=110)
    ax1.bar(sub["method"], sub["params"] / 1e6,
            color=["#d1495b" if m == "afbp" else "#3b7dd8" for m in sub["method"]])
    ax1.set_title(f"{variant} — Parameters (M)")
    ax1.set_ylabel("Millions")
    ax1.tick_params(axis="x", rotation=35)
    ax1.grid(axis="y", alpha=0.3)

    macs = sub["macs"].fillna(0) / 1e6
    ax2.bar(sub["method"], macs,
            color=["#d1495b" if m == "afbp" else "#3b7dd8" for m in sub["method"]])
    ax2.set_title(f"{variant} — MACs (M)")
    ax2.set_ylabel("MMac")
    ax2.tick_params(axis="x", rotation=35)
    ax2.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def write_markdown_summary(df: pd.DataFrame, path: str, fidelity_map: Dict[str, Dict]):
    """A compact, human-readable Markdown digest of the comparison table.

    `df` is expected to be the SEED-AVERAGED table (see reporting.aggregate_seeds):
    one row per (variant, method) with metrics as the mean across
    Config.SEEDS and, where available, an `n_seeds` column plus `<metric>_std`
    companions. Passing a raw per-seed table still works but will show one
    row per seed per method.
    """
    lines = ["# Pruning Comparison — Summary\n"]
    if "n_seeds" in df.columns and not df.empty:
        n_seeds = int(df["n_seeds"].max())
        lines.append(f"*Each row is the mean over {n_seeds} independent random-seed runs "
                     f"(see `comparison_master.csv` for raw per-seed values, and "
                     f"`STATS_SUMMARY.md` for bootstrap CIs / significance tests).*\n")
    for variant in df["variant"].unique():
        sub = df[df["variant"] == variant].copy().sort_values("auc", ascending=False)
        lines.append(f"\n## {variant}\n")
        show = ["method", "n_seeds", "auc", "eer", "accuracy", "f1",
                "flops_reduction", "param_reduction", "compression_ratio",
                "cpu_latency_ms", "gpu_latency_ms"]
        show = [c for c in show if c in sub.columns]
        lines.append(sub[show].to_markdown(index=False, floatfmt=".4f"))
        lines.append("")
    # Fidelity disclosure.
    lines.append("\n## Implementation fidelity\n")
    lines.append("| Method | Kind | Fidelity | Reference |")
    lines.append("|---|---|---|---|")
    for name, info in fidelity_map.items():
        lines.append(f"| {name} | {info['kind']} | {info['official']} | {info['reference']} |")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines))
