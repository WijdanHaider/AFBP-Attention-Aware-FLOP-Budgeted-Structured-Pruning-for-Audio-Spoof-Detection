# ============================================================================
# stats_analysis.py — Publication-quality statistical analysis layer
# ----------------------------------------------------------------------------
# ADDITIVE ONLY. This module reads predictions/labels that run_comparison.py
# already saves to disk (`roc_preds.npz` per variant × seed) and never touches
# training, pruning, or fine-tuning. It can be re-run standalone at any time
# against existing results without retraining anything:
#
#       python stats_analysis.py --results-dir Outputs_Baseline
#
# METHODOLOGY (documented here for the paper's Methods / Reproducibility
# section — mirror this paragraph into the manuscript):
#
#   1. Multi-seed replication. Each (variant, method) is evaluated once per
#      random seed in `Config.SEEDS` (independent dense baseline → prune →
#      fine-tune → evaluate trajectory per seed). The evaluation (eval-
#      protocol) test set itself is IDENTICAL across seeds for the real
#      ASVspoof2019-LA pipeline (data.py's protocol loading is deterministic
#      and does not depend on RANDOM_STATE), so predictions from different
#      seeds are all defined over the same fixed set of test utterances.
#
#   2. Bootstrap confidence intervals (95%, `N_BOOTSTRAP` resamples, default
#      5,000). For a given (variant, method), the test-set indices are
#      resampled WITH replacement independently within each seed's
#      prediction vector; the resulting per-resample metric values from all
#      seeds are pooled into one empirical distribution, and the reported CI
#      is the [2.5, 97.5] percentile of that pooled distribution. Pooling
#      across seeds means the interval reflects both (a) finite-test-set
#      sampling uncertainty and (b) across-seed training stochasticity. The
#      point estimate reported is the MEAN of the per-seed point estimates.
#
#   3. Paired comparisons (AFBP vs. each of the six strongest baselines:
#      L1, L2, Taylor, FPGM, Random, Network Slimming). Because every method
#      is scored on the SAME test utterances, comparisons use paired (not
#      independent-sample) tests:
#         - AUC:      paired DeLong test (DeLong et al., 1988; fast
#                     implementation of Sun & Xu, 2014), which uses the
#                     covariance between the two correlated AUC estimators
#                     induced by shared test samples.
#         - EER / F1 / Accuracy / ACER: paired bootstrap test (percentile-of-
#                     differences on identical bootstrap resample indices for
#                     both methods) as the primary test, cross-checked with a
#                     paired permutation (sign-flip) test.
#      Each test is run independently per seed (using that seed's paired
#      predictions on the fixed test set), then the per-seed p-values are
#      combined into a single overall p-value via Fisher's method
#      (Fisher, 1925), which is the standard way to combine independent
#      p-values testing the same null hypothesis across replications.
#
#   4. Multiple-comparison correction. Within each variant, the family of
#      tests is {6 baselines} × {5 metrics} = 30 comparisons. Holm–Bonferroni
#      step-down correction (Holm, 1979) is applied across this family at
#      α = 0.05, controlling the family-wise error rate without the
#      excessive conservatism of plain Bonferroni.
#
#   5. Reproducibility. All resampling in this module uses
#      `Config.BOOTSTRAP_SEED` (default 12345) via NumPy's Generator API,
#      independent of the training seeds in `Config.SEEDS`, so the
#      statistical-analysis results are themselves exactly reproducible.
# ============================================================================

import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from sklearn.metrics import roc_curve, auc as sk_auc

from config import Config, MODEL_VARIANTS

METRIC_NAMES = ["auc", "eer", "f1", "accuracy", "acer"]


# ============================================================================
# Core point-metric computation — reuses the EXACT same EER-threshold
# definitions as metrics.py so the stats layer is methodologically identical
# to the main pipeline's reported numbers (no redefinition of metrics here).
# ============================================================================
def _point_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Optional[Dict[str, float]]:
    """Compute {auc, eer, f1, accuracy, acer} for one prediction vector.

    Returns None if the resample is degenerate (only one class present),
    since AUC/EER are undefined in that case; callers should skip/discard.
    """
    if len(np.unique(y_true)) < 2:
        return None
    # One ROC traversal supplies both AUC and the EER operating threshold.
    # The previous implementation called roc_curve here and then called it a
    # second time through calculate_eer(), producing identical arrays at twice
    # the dominant sorting cost for every bootstrap/permutation resample.
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    roc_auc = float(sk_auc(fpr, tpr))
    fnr = 1.0 - tpr
    eer_index = np.nanargmin(np.abs(fpr - fnr))
    eer = float((fpr[eer_index] + fnr[eer_index]) / 2.0)
    eer_thr = float(thresholds[eer_index])
    # Compute the same binary classification quantities directly.  Calling
    # three separate sklearn/confusion-matrix helpers inside millions of
    # resamples adds substantial Python overhead.  Preserve the original
    # threshold boundary exactly: F1/accuracy use >=, while the shared ACER
    # helper historically uses >.
    y_pred = y_score >= eer_thr
    positive = y_true == 1
    negative = ~positive
    tp = int(np.count_nonzero(y_pred & positive))
    fp = int(np.count_nonzero(y_pred & negative))
    fn = int(np.count_nonzero((~y_pred) & positive))
    tn = int(np.count_nonzero((~y_pred) & negative))
    f1_denominator = 2 * tp + fp + fn
    f1 = float((2 * tp) / f1_denominator) if f1_denominator else 0.0
    acc = float((tp + tn) / len(y_true))

    acer_pred = y_score > eer_thr
    acer_tp = int(np.count_nonzero(acer_pred & positive))
    acer_fp = int(np.count_nonzero(acer_pred & negative))
    acer_fn = int(np.count_nonzero((~acer_pred) & positive))
    acer_tn = int(np.count_nonzero((~acer_pred) & negative))
    apcer = acer_fn / (acer_fn + acer_tp) if (acer_fn + acer_tp) > 0 else 0.0
    bpcer = acer_fp / (acer_fp + acer_tn) if (acer_fp + acer_tn) > 0 else 0.0
    acer = float((apcer + bpcer) / 2.0)
    return {"auc": roc_auc, "eer": float(eer), "f1": f1, "accuracy": acc, "acer": float(acer)}


# ============================================================================
# Bootstrap confidence intervals
# ============================================================================
def bootstrap_ci_single_seed(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> Dict[str, List[float]]:
    """Return {metric_name: [resample values...]} for one seed's predictions."""
    n = len(y_true)
    out: Dict[str, List[float]] = {k: [] for k in METRIC_NAMES}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        m = _point_metrics(y_true[idx], y_score[idx])
        if m is None:
            continue
        for k in METRIC_NAMES:
            out[k].append(m[k])
    return out


def bootstrap_ci_pooled(
    seed_predictions: Dict[int, Tuple[np.ndarray, np.ndarray]],
    n_boot: int,
    bootstrap_seed: int,
    alpha: float,
) -> Dict[str, Dict[str, float]]:
    """95% bootstrap CI for one (variant, method), pooled across seeds.

    `seed_predictions`: {seed: (y_true, y_score)} — one entry per training
    seed that was run for this (variant, method). Resamples are drawn
    independently within each seed (same n_boot budget per seed, split
    evenly) and pooled before taking percentiles; point estimate is the mean
    of each seed's own point estimate.
    """
    seeds = sorted(seed_predictions.keys())
    n_seeds = len(seeds)
    base_budget, remainder = divmod(n_boot, n_seeds)

    pooled: Dict[str, List[float]] = {k: [] for k in METRIC_NAMES}
    seed_points: Dict[str, List[float]] = {k: [] for k in METRIC_NAMES}

    for seed_index, seed in enumerate(seeds):
        y_true, y_score = seed_predictions[seed]
        y_true = np.asarray(y_true).astype(int).flatten()
        y_score = np.asarray(y_score).astype(float).flatten()
        rng = np.random.default_rng(bootstrap_seed + seed)  # distinct, reproducible stream per seed
        pt = _point_metrics(y_true, y_score)
        if pt is not None:
            for k in METRIC_NAMES:
                seed_points[k].append(pt[k])
        # Deterministically distribute the remainder so N_BOOTSTRAP=5000 over
        # three seeds produces exactly 5000 samples (1667, 1667, 1666), rather
        # than silently truncating to 4998.
        seed_budget = base_budget + (1 if seed_index < remainder else 0)
        boot = bootstrap_ci_single_seed(y_true, y_score, seed_budget, rng)
        for k in METRIC_NAMES:
            pooled[k].extend(boot[k])

    result: Dict[str, Dict[str, float]] = {}
    for k in METRIC_NAMES:
        arr = np.array(pooled[k])
        pts = np.array(seed_points[k])
        if arr.size == 0 or pts.size == 0:
            result[k] = {"point": float("nan"), "ci_lower": float("nan"),
                         "ci_upper": float("nan"), "n_boot_valid": 0, "n_seeds": n_seeds}
            continue
        lo, hi = np.percentile(arr, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        result[k] = {
            "point": float(pts.mean()),
            "point_std_across_seeds": float(pts.std(ddof=1)) if len(pts) > 1 else 0.0,
            "ci_lower": float(lo),
            "ci_upper": float(hi),
            "n_boot_valid": int(arr.size),
            "n_seeds": n_seeds,
        }
    return result


# ============================================================================
# Paired DeLong test (AUC) — Sun & Xu (2014) fast implementation of
# DeLong et al. (1988). Computes the covariance between two correlated AUC
# estimators induced by scoring the SAME samples with two classifiers.
# ============================================================================
def _compute_midranks(x: np.ndarray) -> np.ndarray:
    """Midranks of x (average rank for tied values), 1-indexed."""
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0  # average of ranks i+1..j (1-indexed)
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _fast_delong_covariance(preds_sorted: np.ndarray, m: int) -> Tuple[np.ndarray, np.ndarray]:
    """preds_sorted: (k classifiers, n samples) with the first `m` columns
    being positive-class (label==1) samples and the rest negative-class,
    identically ordered for every classifier. Returns (aucs, covariance)."""
    k, total = preds_sorted.shape
    n = total - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]

    tx = np.empty((k, m))
    ty = np.empty((k, n))
    tz = np.empty((k, total))
    for r in range(k):
        tx[r] = _compute_midranks(pos[r])
        ty[r] = _compute_midranks(neg[r])
        tz[r] = _compute_midranks(preds_sorted[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n   # structural components over positive samples
    v10 = 1.0 - (tz[:, m:] - ty) / m  # structural components over negative samples
    sx = np.cov(v01)
    sy = np.cov(v10)
    # np.cov collapses to a 0-d/1x1 array when k==... guard for k==2 (always here).
    cov = sx / m + sy / n
    return aucs, cov


def paired_delong_test(y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray) -> Dict[str, float]:
    """Two-sided paired DeLong test comparing AUC(score_a) vs AUC(score_b)
    on the same samples/labels. Returns auc_a, auc_b, delta, z, p_value."""
    y_true = np.asarray(y_true).astype(int).flatten()
    score_a = np.asarray(score_a).astype(float).flatten()
    score_b = np.asarray(score_b).astype(float).flatten()

    order = np.argsort(-y_true, kind="mergesort")  # positives (label==1) first
    y_sorted = y_true[order]
    m = int(np.sum(y_sorted == 1))
    if m == 0 or m == len(y_sorted):
        return {"auc_a": float("nan"), "auc_b": float("nan"), "delta": float("nan"),
                "z": float("nan"), "p_value": float("nan")}

    preds = np.vstack([score_a[order], score_b[order]])
    aucs, cov = _fast_delong_covariance(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]
    var = max(var, 1e-12)
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return {
        "auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
        "delta": float(aucs[0] - aucs[1]), "z": float(z), "p_value": p,
    }


# ============================================================================
# Paired bootstrap test (primary, for EER/F1/Accuracy/ACER) + paired
# permutation test (cross-check). Both operate on identical resample indices
# applied to both methods' score vectors, preserving the pairing.
# ============================================================================
def paired_bootstrap_test(
    y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
    metric_key: str, n_boot: int, rng: np.random.Generator,
) -> Dict[str, float]:
    n = len(y_true)
    observed_a = _point_metrics(y_true, score_a)
    observed_b = _point_metrics(y_true, score_b)
    if observed_a is None or observed_b is None:
        return {"delta": float("nan"), "p_value": float("nan"),
                "ci_lower": float("nan"), "ci_upper": float("nan")}
    observed = observed_a[metric_key] - observed_b[metric_key]

    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt = y_true[idx]
        ma = _point_metrics(yt, score_a[idx])
        mb = _point_metrics(yt, score_b[idx])
        if ma is None or mb is None:
            continue
        diffs.append(ma[metric_key] - mb[metric_key])
    diffs = np.array(diffs)
    if diffs.size == 0:
        return {"delta": float(observed), "p_value": float("nan"),
                "ci_lower": float("nan"), "ci_upper": float("nan")}

    # Two-sided p-value: proportion of the bootstrap distribution crossing
    # zero, doubled (standard percentile-method bootstrap hypothesis test).
    p_le = float(np.mean(diffs <= 0.0))
    p_ge = float(np.mean(diffs >= 0.0))
    p = float(min(1.0, 2.0 * min(p_le, p_ge)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta": float(observed), "p_value": p, "ci_lower": float(lo), "ci_upper": float(hi)}


def paired_permutation_test(
    y_true: np.ndarray, score_a: np.ndarray, score_b: np.ndarray,
    metric_key: str, n_perm: int, rng: np.random.Generator,
) -> Dict[str, float]:
    """Sign-flip permutation cross-check: under H0, method identity (A vs B)
    is exchangeable per sample. We approximate this with a paired-sample
    label swap and compare |permuted delta| to |observed delta|."""
    observed_a = _point_metrics(y_true, score_a)
    observed_b = _point_metrics(y_true, score_b)
    if observed_a is None or observed_b is None:
        return {"delta": float("nan"), "p_value": float("nan")}
    observed = observed_a[metric_key] - observed_b[metric_key]

    n = len(y_true)
    count_ge = 0
    valid = 0
    for _ in range(n_perm):
        swap = rng.integers(0, 2, n).astype(bool)
        sa = np.where(swap, score_b, score_a)
        sb = np.where(swap, score_a, score_b)
        ma = _point_metrics(y_true, sa)
        mb = _point_metrics(y_true, sb)
        if ma is None or mb is None:
            continue
        d = ma[metric_key] - mb[metric_key]
        valid += 1
        if abs(d) >= abs(observed):
            count_ge += 1
    p = (count_ge + 1) / (valid + 1) if valid > 0 else float("nan")
    return {"delta": float(observed), "p_value": float(p)}


def paired_resampling_tests(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    metric_keys: List[str],
    n_boot: int,
    bootstrap_rng: np.random.Generator,
    n_perm: int,
    permutation_rng: np.random.Generator,
) -> Dict[str, Dict[str, float]]:
    """Run all non-AUC paired tests using each resample exactly once.

    The former orchestration called ``paired_bootstrap_test`` and
    ``paired_permutation_test`` independently for EER, F1, accuracy and ACER.
    Every call reset its RNG to the same seed, so all four metrics already used
    identical bootstrap indices and permutation masks, while ``_point_metrics``
    redundantly calculated all four values each time.  This consolidated path
    returns the same per-metric distributions from the same RNG streams in one
    quarter of the resampling passes.
    """
    y_true = np.asarray(y_true).astype(int).flatten()
    score_a = np.asarray(score_a).astype(float).flatten()
    score_b = np.asarray(score_b).astype(float).flatten()
    metric_keys = list(metric_keys)

    observed_a = _point_metrics(y_true, score_a)
    observed_b = _point_metrics(y_true, score_b)
    if observed_a is None or observed_b is None:
        return {
            metric: {
                "delta": float("nan"),
                "p_value": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
                "permutation_p_value": float("nan"),
            }
            for metric in metric_keys
        }

    observed = {
        metric: observed_a[metric] - observed_b[metric]
        for metric in metric_keys
    }
    diffs: Dict[str, List[float]] = {metric: [] for metric in metric_keys}
    n = len(y_true)

    for _ in range(n_boot):
        idx = bootstrap_rng.integers(0, n, n)
        yt = y_true[idx]
        metrics_a = _point_metrics(yt, score_a[idx])
        metrics_b = _point_metrics(yt, score_b[idx])
        if metrics_a is None or metrics_b is None:
            continue
        for metric in metric_keys:
            diffs[metric].append(metrics_a[metric] - metrics_b[metric])

    boot_results: Dict[str, Dict[str, float]] = {}
    for metric in metric_keys:
        values = np.asarray(diffs[metric], dtype=float)
        if values.size == 0:
            boot_results[metric] = {
                "delta": float(observed[metric]),
                "p_value": float("nan"),
                "ci_lower": float("nan"),
                "ci_upper": float("nan"),
            }
            continue
        p_le = float(np.mean(values <= 0.0))
        p_ge = float(np.mean(values >= 0.0))
        p_value = float(min(1.0, 2.0 * min(p_le, p_ge)))
        lower, upper = np.percentile(values, [2.5, 97.5])
        boot_results[metric] = {
            "delta": float(observed[metric]),
            "p_value": p_value,
            "ci_lower": float(lower),
            "ci_upper": float(upper),
        }

    count_ge = {metric: 0 for metric in metric_keys}
    valid = {metric: 0 for metric in metric_keys}
    for _ in range(n_perm):
        swap = permutation_rng.integers(0, 2, n).astype(bool)
        permuted_a = np.where(swap, score_b, score_a)
        permuted_b = np.where(swap, score_a, score_b)
        metrics_a = _point_metrics(y_true, permuted_a)
        metrics_b = _point_metrics(y_true, permuted_b)
        if metrics_a is None or metrics_b is None:
            continue
        for metric in metric_keys:
            delta = metrics_a[metric] - metrics_b[metric]
            valid[metric] += 1
            if abs(delta) >= abs(observed[metric]):
                count_ge[metric] += 1

    for metric in metric_keys:
        permutation_p = (
            (count_ge[metric] + 1) / (valid[metric] + 1)
            if valid[metric] > 0
            else float("nan")
        )
        boot_results[metric]["permutation_p_value"] = float(permutation_p)
    return boot_results


# ============================================================================
# Combining independent per-seed p-values (Fisher's method) and
# Holm–Bonferroni multiple-comparison correction.
# ============================================================================
def fisher_combine_pvalues(pvals: List[float]) -> float:
    """Fisher's method: combine k independent p-values testing the same null.
    statistic = -2 * sum(ln p_i) ~ chi2(2k) under H0."""
    pvals = [p for p in pvals if p is not None and not np.isnan(p)]
    if len(pvals) == 0:
        return float("nan")
    pvals = np.clip(pvals, 1e-300, 1.0)  # guard against log(0)
    stat = -2.0 * np.sum(np.log(pvals))
    df = 2 * len(pvals)
    return float(1.0 - chi2.cdf(stat, df))


def holm_bonferroni(pvals: List[float], alpha: float = 0.05) -> Tuple[List[float], List[bool]]:
    """Holm (1979) step-down correction. Returns (adjusted_pvals, reject_flags)
    in the SAME order as the input `pvals`. NaN p-values pass through as NaN
    and are never rejected."""
    n = len(pvals)
    adj = [float("nan")] * n
    reject = [False] * n

    valid_idx = [i for i, p in enumerate(pvals) if p is not None and not np.isnan(p)]
    if not valid_idx:
        return adj, reject

    order = sorted(valid_idx, key=lambda i: pvals[i])
    m = len(order)
    prev = 0.0
    for rank, i in enumerate(order):
        raw = pvals[i]
        candidate = (m - rank) * raw
        prev = max(prev, min(candidate, 1.0))
        adj[i] = prev
    for i in valid_idx:
        reject[i] = adj[i] <= alpha
    return adj, reject


# ============================================================================
# Loading saved predictions
# ============================================================================
def load_seed_predictions(results_dir: str, variant: str, seeds: List[int]) -> Dict[int, Dict[str, np.ndarray]]:
    """Load {seed: {method_name: y_score, "y_test": y_true}} for one variant.

    Expects `roc_preds.npz` at results_dir/variant/seed_<seed>/roc_preds.npz
    (as saved by run_comparison.py — one file per seed, methods as separate
    array keys plus a shared "y_test" key).
    """
    out: Dict[int, Dict[str, np.ndarray]] = {}
    for seed in seeds:
        path = os.path.join(results_dir, variant, f"seed_{seed}", "roc_preds.npz")
        if not os.path.exists(path):
            # Fall back to the legacy (single-seed / pre-multi-seed) layout.
            legacy_path = os.path.join(results_dir, variant, "roc_preds.npz")
            path = legacy_path if os.path.exists(legacy_path) else None
        if path is None:
            continue
        with np.load(path, allow_pickle=False) as data:
            out[seed] = {k: np.asarray(data[k]) for k in data.files}
    return out


# ============================================================================
# Orchestration
# ============================================================================
def compute_method_ci_rows(
    variant: str,
    method: str,
    seed_data: Dict[int, Dict[str, np.ndarray]],
    config: Config,
) -> List[Dict]:
    """Compute publication rows for one method (a resumable work unit)."""
    seed_predictions = {
        seed: (values["y_test"], values[method])
        for seed, values in sorted(seed_data.items())
        if method in values
    }
    if not seed_predictions:
        return []
    ci = bootstrap_ci_pooled(
        seed_predictions,
        config.N_BOOTSTRAP,
        config.BOOTSTRAP_SEED,
        config.ALPHA,
    )
    return [
        {"variant": variant, "method": method, "metric": metric, **values}
        for metric, values in ci.items()
    ]


def compute_seed_pair_results(
    seed: int,
    y_true: np.ndarray,
    score_afbp: np.ndarray,
    score_baseline: np.ndarray,
    config: Config,
) -> Dict[str, Dict[str, float]]:
    """Compute all paired tests for one baseline and one training seed."""
    y_true = np.asarray(y_true).astype(int).flatten()
    results: Dict[str, Dict[str, float]] = {}
    if "auc" in config.STATS_METRICS:
        results["auc"] = paired_delong_test(y_true, score_afbp, score_baseline)

    non_auc_metrics = [metric for metric in config.STATS_METRICS if metric != "auc"]
    if non_auc_metrics:
        bootstrap_rng = np.random.default_rng(config.BOOTSTRAP_SEED + seed)
        permutation_rng = np.random.default_rng(config.BOOTSTRAP_SEED + seed + 10_000)
        results.update(
            paired_resampling_tests(
                y_true,
                score_afbp,
                score_baseline,
                non_auc_metrics,
                config.N_BOOTSTRAP,
                bootstrap_rng,
                config.N_PERMUTATION,
                permutation_rng,
            )
        )
    return results


def combine_seed_pair_rows(
    variant: str,
    afbp_name: str,
    baseline_name: str,
    seed_results: Dict[int, Dict[str, Dict[str, float]]],
    metrics: List[str],
) -> List[Dict]:
    """Combine per-seed paired results for one comparison baseline."""
    rows: List[Dict] = []
    for metric in metrics:
        ordered = [
            (seed, values[metric])
            for seed, values in sorted(seed_results.items())
            if metric in values
        ]
        if not ordered:
            continue
        p_values = [values.get("p_value", float("nan")) for _, values in ordered]
        deltas = [values.get("delta", float("nan")) for _, values in ordered]
        permutation_values = [
            values.get("permutation_p_value", float("nan"))
            for _, values in ordered
        ]
        valid_permutation = [value for value in permutation_values if not np.isnan(value)]

        rows.append({
            "variant": variant,
            "method_a": afbp_name,
            "method_b": baseline_name,
            "metric": metric,
            "delta_mean": float(np.nanmean(deltas)) if deltas else float("nan"),
            "delta_std_across_seeds": (
                float(np.nanstd(deltas, ddof=1)) if len(deltas) > 1 else 0.0
            ),
            "n_seeds": len(p_values),
            "per_seed_p_values": json.dumps([
                None if value is None or np.isnan(value) else round(float(value), 6)
                for value in p_values
            ]),
            "combined_p_value": fisher_combine_pvalues(p_values),
            "per_seed_permutation_p_values": json.dumps([
                None if np.isnan(value) else round(float(value), 6)
                for value in permutation_values
            ]),
            "combined_permutation_p_value": (
                fisher_combine_pvalues(valid_permutation)
                if valid_permutation
                else float("nan")
            ),
            "test": "paired_delong" if metric == "auc" else "paired_bootstrap+permutation",
        })
    return rows


def apply_holm_within_variant(paired_df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Apply the existing Holm correction to a complete variant test family."""
    paired_df = paired_df.copy()
    if not paired_df.empty:
        adjusted, reject = holm_bonferroni(
            paired_df["combined_p_value"].tolist(), alpha=alpha
        )
        paired_df["holm_adjusted_p_value"] = adjusted
        paired_df["significant_at_0.05_holm"] = reject
    return paired_df


def analyze_variant(
    results_dir: str,
    variant: str,
    seeds: List[int],
    methods: List[str],
    afbp_name: str,
    baseline_names: List[str],
    config: Config,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full stats layer for one variant. Returns (ci_df, paired_df)."""
    seed_data = load_seed_predictions(results_dir, variant, seeds)
    if not seed_data:
        print(f"  [stats] no saved predictions found for {variant}; skipping.")
        return pd.DataFrame(), pd.DataFrame()

    available_seeds = sorted(seed_data.keys())
    present_methods = set()
    for s in available_seeds:
        present_methods.update(k for k in seed_data[s].keys() if k != "y_test")
    methods = [m for m in methods if m in present_methods]
    baseline_names = [b for b in baseline_names if b in present_methods]

    # ---- 1. Bootstrap CIs, per method ---------------------------------
    ci_rows = []
    for method in methods:
        print(f"  [stats] {variant}: CI for {method}", flush=True)
        ci_rows.extend(compute_method_ci_rows(variant, method, seed_data, config))
    ci_df = pd.DataFrame(ci_rows)

    # ---- 2. Paired comparisons: AFBP vs each strongest baseline --------
    paired_rows = []
    if afbp_name in present_methods:
        for baseline in baseline_names:
            seed_pairs = {}
            for s in available_seeds:
                if afbp_name not in seed_data[s] or baseline not in seed_data[s]:
                    continue
                seed_pairs[s] = (seed_data[s]["y_test"], seed_data[s][afbp_name], seed_data[s][baseline])
            if not seed_pairs:
                continue

            print(f"  [stats] {variant}: paired AFBP vs {baseline}", flush=True)
            seed_results = {
                seed: compute_seed_pair_results(
                    seed, y_true, score_afbp, score_base, config
                )
                for seed, (y_true, score_afbp, score_base) in sorted(seed_pairs.items())
            }
            paired_rows.extend(
                combine_seed_pair_rows(
                    variant,
                    afbp_name,
                    baseline,
                    seed_results,
                    list(config.STATS_METRICS),
                )
            )
    paired_df = pd.DataFrame(paired_rows)

    # ---- 3. Holm–Bonferroni within this variant's full test family -----
    paired_df = apply_holm_within_variant(paired_df, config.ALPHA)

    return ci_df, paired_df


def run_full_analysis(
    config: Config,
    results_dir: Optional[str] = None,
    variants: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    afbp_name: str = "afbp",
    baseline_names: Optional[List[str]] = None,
) -> None:
    """Entry point called from run_comparison.py (or standalone via __main__)."""
    results_dir = results_dir or config.BASE_RESULTS_DIR
    variants = variants or list(MODEL_VARIANTS)
    seeds = seeds or config.SEEDS
    baseline_names = baseline_names or config.STRONGEST_BASELINES

    try:
        from pruners import PRUNER_ORDER
        all_methods = ["baseline", *PRUNER_ORDER]
    except Exception:
        all_methods = [afbp_name] + baseline_names

    print(f"\n{'=' * 70}\nSTATISTICAL ANALYSIS  (seeds={seeds}, "
          f"n_bootstrap={config.N_BOOTSTRAP}, alpha={config.ALPHA})\n{'=' * 70}")

    all_ci, all_paired = [], []
    for variant in variants:
        print(f"\n[stats] {variant} ...")
        ci_df, paired_df = analyze_variant(
            results_dir, variant, seeds, all_methods, afbp_name, baseline_names, config
        )
        if not ci_df.empty:
            all_ci.append(ci_df)
        if not paired_df.empty:
            all_paired.append(paired_df)

    ci_master = pd.concat(all_ci, ignore_index=True) if all_ci else pd.DataFrame()
    paired_master = pd.concat(all_paired, ignore_index=True) if all_paired else pd.DataFrame()

    os.makedirs(results_dir, exist_ok=True)
    ci_csv = os.path.join(results_dir, "stats_ci.csv")
    paired_csv = os.path.join(results_dir, "stats_paired.csv")
    ci_master.to_csv(ci_csv, index=False)
    paired_master.to_csv(paired_csv, index=False)

    with open(os.path.join(results_dir, "stats_ci.json"), "w") as f:
        json.dump(ci_master.to_dict(orient="records"), f, indent=2, default=str)
    with open(os.path.join(results_dir, "stats_paired.json"), "w") as f:
        json.dump(paired_master.to_dict(orient="records"), f, indent=2, default=str)

    write_stats_markdown(ci_master, paired_master,
                         os.path.join(results_dir, "STATS_SUMMARY.md"), config, seeds)

    print(f"\n✅ Statistical analysis complete.")
    print(f"   CIs            → {ci_csv}")
    print(f"   Paired tests   → {paired_csv}")
    print(f"   Summary tables → {os.path.join(results_dir, 'STATS_SUMMARY.md')}")


# ============================================================================
# Publication-ready Markdown tables
# ============================================================================
def _fmt_ci(row) -> str:
    if pd.isna(row["point"]):
        return "n/a"
    return f"{row['point']:.4f} [{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"


def _sig_stars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def write_stats_markdown(ci_df: pd.DataFrame, paired_df: pd.DataFrame, path: str,
                         config: Config, seeds: List[int]) -> None:
    lines = ["# Statistical Analysis Summary\n"]
    lines.append(
        f"**Methodology.** Metrics computed on saved test-set predictions across "
        f"seeds {seeds}. 95% bootstrap CIs use {config.N_BOOTSTRAP} resamples "
        f"(pooled across seeds), bootstrap seed {config.BOOTSTRAP_SEED}. AUC "
        f"comparisons use the paired DeLong test; EER/F1/Accuracy/ACER "
        f"comparisons use a paired bootstrap test (permutation cross-check "
        f"available in `stats_paired.csv`). Per-seed p-values are combined via "
        f"Fisher's method; Holm–Bonferroni correction is applied within each "
        f"variant across the full {len(config.STRONGEST_BASELINES)} baselines × "
        f"{len(config.STATS_METRICS)} metrics family at α = {config.ALPHA}.\n"
    )

    if not ci_df.empty:
        for variant in sorted(ci_df["variant"].unique()):
            lines.append(f"\n## {variant} — 95% Bootstrap Confidence Intervals\n")
            sub = ci_df[ci_df["variant"] == variant].copy()
            pivot = sub.pivot_table(index="method", columns="metric",
                                    values=["point", "ci_lower", "ci_upper"], aggfunc="first")
            table_rows = []
            for method in sub["method"].unique():
                row = {"method": method}
                for metric in METRIC_NAMES:
                    m = sub[(sub["method"] == method) & (sub["metric"] == metric)]
                    if m.empty:
                        row[metric] = "n/a"
                    else:
                        row[metric] = _fmt_ci(m.iloc[0])
                table_rows.append(row)
            table_df = pd.DataFrame(table_rows)
            lines.append(table_df.to_markdown(index=False))
            lines.append("")

    if not paired_df.empty:
        for variant in sorted(paired_df["variant"].unique()):
            sub = paired_df[paired_df["variant"] == variant].copy()
            proposed_methods = sub["method_a"].dropna().unique().tolist()
            proposed = proposed_methods[0] if len(proposed_methods) == 1 else "proposed method"
            lines.append(
                f"\n## {variant} — {proposed} vs. Selected Baselines (paired tests)\n"
            )
            delta_label = f"Δ ({proposed} − baseline)"
            sub[delta_label] = sub["delta_mean"].map(
                lambda x: f"{x:+.4f}" if pd.notna(x) else "n/a"
            )
            sub["p (Fisher-combined)"] = sub["combined_p_value"].map(lambda x: f"{x:.4g}" if pd.notna(x) else "n/a")
            sub["p (Holm-adjusted)"] = sub["holm_adjusted_p_value"].map(
                lambda x: f"{x:.4g}" if pd.notna(x) else "n/a")
            if "combined_permutation_p_value" in sub.columns:
                sub["p (permutation Fisher)"] = sub["combined_permutation_p_value"].map(
                    lambda x: f"{x:.4g}" if pd.notna(x) else "n/a")
            else:
                sub["p (permutation Fisher)"] = "n/a"
            sub["sig."] = sub["combined_p_value"].map(_sig_stars)
            show = sub[["method_b", "metric", delta_label, "p (Fisher-combined)",
                       "p (permutation Fisher)", "p (Holm-adjusted)", "sig.",
                       "significant_at_0.05_holm"]].rename(
                columns={"method_b": "baseline", "significant_at_0.05_holm": "sig. (Holm α=0.05)"})
            lines.append(show.to_markdown(index=False))
            lines.append("")
        lines.append("\n*Significance codes: \\*\\*\\* p<0.001, \\*\\* p<0.01, \\* p<0.05 "
                     "(uncorrected, shown for reference). The authoritative decision column "
                     "is `sig. (Holm α=0.05)`, based on the Holm–Bonferroni-adjusted p-value.*\n")

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines))


# ============================================================================
# Standalone CLI — re-run statistics on existing results without retraining.
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description="Statistical analysis of saved pruning-comparison predictions")
    parser.add_argument("--results-dir", type=str, default=Config.BASE_RESULTS_DIR)
    parser.add_argument("--variants", nargs="+", default=list(MODEL_VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=Config.SEEDS)
    parser.add_argument("--n-bootstrap", type=int, default=Config.N_BOOTSTRAP)
    parser.add_argument("--n-permutation", type=int, default=Config.N_PERMUTATION)
    parser.add_argument("--alpha", type=float, default=Config.ALPHA)
    parser.add_argument("--afbp-name", type=str, default="afbp")
    parser.add_argument("--baselines", nargs="+", default=Config.STRONGEST_BASELINES)
    args = parser.parse_args()

    Config.N_BOOTSTRAP = args.n_bootstrap
    Config.N_PERMUTATION = args.n_permutation
    Config.ALPHA = args.alpha

    run_full_analysis(
        Config, results_dir=args.results_dir, variants=args.variants, seeds=args.seeds,
        afbp_name=args.afbp_name, baseline_names=args.baselines,
    )


if __name__ == "__main__":
    main()
