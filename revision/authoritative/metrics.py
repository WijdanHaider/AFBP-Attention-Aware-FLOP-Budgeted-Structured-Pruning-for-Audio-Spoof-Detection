# ============================================================================
# metrics.py — Evaluation, model-complexity, and hardware-benchmark utilities
# ----------------------------------------------------------------------------
# Point metrics (Accuracy, Precision, Recall, F1) are reported at the EER
# operating threshold (decision confirmed with the user). The positive class
# is the SPOOF class (label == 1), matching the anti-spoofing convention; the
# suite also records macro-averaged Precision/Recall/F1 for completeness.
#
# Complexity metrics use Torch-Pruning's operation counter so MAC/param counts
# stay consistent with the pruning engine (no extra dependency). FLOPs are
# reported as 2 × MACs (one multiply + one add per MAC), the common convention.
# ============================================================================

import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    roc_curve,
    auc as sk_auc,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)

try:
    import torch_pruning as tp
    _HAS_TP = True
except Exception:  # pragma: no cover - torch_pruning always expected at runtime
    _HAS_TP = False


# ----------------------------------------------------------------------------
# Threshold-based scalar metrics
# ----------------------------------------------------------------------------
def calculate_eer(y_true, y_scores):
    """Equal Error Rate and its threshold (preserved from train_1.py)."""
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    eer_index = np.nanargmin(np.abs(fpr - fnr))
    eer = float((fpr[eer_index] + fnr[eer_index]) / 2.0)
    return eer, float(thresholds[eer_index])


def calculate_apcer_bpcer_acer(y_true, y_scores, threshold):
    y_pred = (y_scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    apcer = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    bpcer = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return apcer, bpcer, (apcer + bpcer) / 2.0


def compute_classification_metrics(y_true, y_scores) -> Dict[str, float]:
    """All requested classification metrics, decided at the EER threshold.

    Returns Accuracy, AUC, EER, Precision, Recall, F1 (spoof-positive) plus
    macro-averaged variants and the confusion-matrix counts.
    """
    y_true = np.asarray(y_true).astype(int).flatten()
    y_scores = np.asarray(y_scores).astype(float).flatten()

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = float(sk_auc(fpr, tpr))
    eer, eer_thresh = calculate_eer(y_true, y_scores)

    y_pred = (y_scores >= eer_thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    apcer, bpcer, acer = calculate_apcer_bpcer_acer(y_true, y_scores, eer_thresh)

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": roc_auc,
        "eer": eer,
        "eer_threshold": eer_thresh,
        # Spoof-positive (label == 1) point metrics at the EER threshold.
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        # Macro-averaged for balanced reporting.
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        # Anti-spoofing diagnostics.
        "apcer": float(apcer),
        "bpcer": float(bpcer),
        "acer": float(acer),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


# ----------------------------------------------------------------------------
# Model-complexity metrics (params / MACs / FLOPs)
# ----------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def count_nonzero_params(model: nn.Module) -> int:
    return int(sum(int((p != 0).sum().item()) for p in model.parameters()))


def count_macs_params(model: nn.Module, example_inputs: torch.Tensor):
    """Return (MACs, params). Prefers Torch-Pruning's counter; falls back to a
    manual parameter count if TP is unavailable."""
    model_was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    example_inputs = example_inputs.to(device)
    try:
        if _HAS_TP:
            macs, _traced_params = tp.utils.count_ops_and_params(model, example_inputs)
            # Attention is invoked by the utterance-level forward method rather
            # than the one-segment trace, so use the authoritative parameter
            # count instead of silently omitting its small scoring head.
            result = int(macs), count_params(model)
        else:  # pragma: no cover
            result = None, count_params(model)
    finally:
        if model_was_training:
            model.train()
    return result


def complexity_report(
    model: nn.Module,
    example_inputs: torch.Tensor,
    baseline_macs: Optional[int] = None,
    baseline_params: Optional[int] = None,
    measured_only: bool = False,
) -> Dict[str, float]:
    """Full complexity block: params, MACs, FLOPs, reductions, compression.

    `measured_only=True` is used for the unstructured baseline: masks keep the
    tensors dense, so measured MAC/param reductions are ~0 and we additionally
    expose the achieved weight sparsity for transparency.
    """
    macs, params = count_macs_params(model, example_inputs)
    flops = None if macs is None else 2 * macs

    rep = {
        "params": params,
        "params_nonzero": count_nonzero_params(model),
        "macs": macs,
        "flops": flops,
        "weight_sparsity": 1.0 - (count_nonzero_params(model) / max(1, count_params(model))),
        # A dense model is its own reference: its reduction is exactly zero
        # and its compression ratio is one. Supplying these values also keeps
        # dense-only reporting numeric instead of emitting JSON nulls that
        # plotting libraries cannot use as bar heights.
        "param_reduction": 0.0,
        "flops_reduction": 0.0,
        "macs_reduction": 0.0,
        "compression_ratio": 1.0,
    }

    if baseline_params:
        rep["param_reduction"] = 1.0 - params / baseline_params
        rep["compression_ratio"] = baseline_params / max(1, params)
    if baseline_macs and macs is not None:
        rep["flops_reduction"] = 1.0 - macs / baseline_macs
        rep["macs_reduction"] = 1.0 - macs / baseline_macs

    rep["measured_only"] = measured_only
    return rep


# ----------------------------------------------------------------------------
# Hardware benchmarks — CPU latency, GPU latency, throughput
# ----------------------------------------------------------------------------
@torch.no_grad()
def _timed_forward(model, x, iters, use_cuda):
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        model(x)
    if use_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


@torch.no_grad()
def benchmark_model(
    model: nn.Module,
    example_inputs: torch.Tensor,
    warmup: int = 10,
    iters: int = 50,
    throughput_batch: int = 64,
) -> Dict[str, float]:
    """Measure single-sample CPU latency, single-sample GPU latency (if a CUDA
    device is present), and batched throughput. Returns milliseconds and
    samples/second. The model is restored to its original device afterwards."""
    orig_device = next(model.parameters()).device
    model.eval()
    result: Dict[str, float] = {}

    # ---- CPU latency (batch = 1) ------------------------------------------
    cpu_model = model.to("cpu")
    x1 = example_inputs[:1].to("cpu")
    _timed_forward(cpu_model, x1, warmup, use_cuda=False)
    result["cpu_latency_ms"] = 1e3 * _timed_forward(cpu_model, x1, iters, use_cuda=False)

    # ---- CPU throughput (batched) -----------------------------------------
    xb = example_inputs[:1].repeat(throughput_batch, 1, 1, 1).to("cpu")
    _timed_forward(cpu_model, xb, max(2, warmup // 2), use_cuda=False)
    t_batch = _timed_forward(cpu_model, xb, max(5, iters // 2), use_cuda=False)
    result["cpu_throughput_sps"] = throughput_batch / t_batch

    # ---- GPU latency + throughput (if available) --------------------------
    if torch.cuda.is_available():
        gpu_model = model.to("cuda")
        xg1 = example_inputs[:1].to("cuda")
        _timed_forward(gpu_model, xg1, warmup, use_cuda=True)
        result["gpu_latency_ms"] = 1e3 * _timed_forward(gpu_model, xg1, iters, use_cuda=True)

        xgb = example_inputs[:1].repeat(throughput_batch, 1, 1, 1).to("cuda")
        _timed_forward(gpu_model, xgb, warmup, use_cuda=True)
        t_gpu_batch = _timed_forward(gpu_model, xgb, iters, use_cuda=True)
        result["gpu_throughput_sps"] = throughput_batch / t_gpu_batch
    else:
        result["gpu_latency_ms"] = None
        result["gpu_throughput_sps"] = None

    model.to(orig_device)
    return result
