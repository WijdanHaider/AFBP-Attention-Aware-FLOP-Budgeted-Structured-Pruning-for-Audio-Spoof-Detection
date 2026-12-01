"""Matched-FLOP global AFBP ablations.

Both registered pruners use one global channel budget and identical layer
safety floors.  They search that budget against *measured* MACs so the final
model matches a requested FLOP reduction rather than merely matching channel
sparsity.  Their sole scoring difference is:

* ``matched_flop_global_attention_afbp`` uses utterance gradients plus
  attention-weighted activation variance.
* ``global_afbp`` uses the original AFBP gradient/activation-variance evidence
  without explicitly weighting activation moments by segment attention.

The dense architecture still contains learned attention pooling in both cases;
this is deliberate, because it keeps the architecture fixed while isolating
the pruning criterion.
"""

from __future__ import annotations

import contextlib
import copy
import gc
import io
import math
from typing import Dict, Mapping

import torch
import torch.nn as nn

from engine import structured_prune_by_indices
from metrics import count_macs_params
from .afbp import AFBPPruner
from .base import register
from .global_attention_afbp import (
    GlobalAttentionAwareAFBPPruner,
    _global_percentile_scores,
    _select_global_pruning_indices,
)


def _module_names(model: nn.Module, layers: Mapping[nn.Conv2d, torch.Tensor]) -> Dict[nn.Conv2d, str]:
    names_by_id = {id(module): name for name, module in model.named_modules()}
    missing = [layer for layer in layers if id(layer) not in names_by_id]
    if missing:
        raise ValueError("A scored convolution is not part of the supplied model")
    return {layer: names_by_id[id(layer)] for layer in layers}


def _map_indices_to_model(
    model: nn.Module,
    source_indices: Mapping[nn.Conv2d, list[int]],
    source_names: Mapping[nn.Conv2d, str],
) -> Dict[nn.Conv2d, list[int]]:
    modules = dict(model.named_modules())
    mapped = {}
    for source_layer, indices in source_indices.items():
        name = source_names[source_layer]
        target = modules.get(name)
        if not isinstance(target, nn.Conv2d):
            raise RuntimeError(f"Cannot map pruning target {name!r} into a model copy")
        mapped[target] = list(indices)
    return mapped


def _capacity(scores, min_keep_fraction: float, min_keep_channels: int) -> tuple[int, int]:
    total = 0
    available = 0
    for layer in scores:
        channels = layer.out_channels
        floor = min(
            channels,
            max(1, min_keep_channels, int(math.ceil(channels * min_keep_fraction))),
        )
        total += channels
        available += channels - floor
    return total, available


def _matched_flop_prune(
    model: nn.Module,
    scores: Mapping[nn.Conv2d, torch.Tensor],
    example_inputs: torch.Tensor,
    *,
    target_flop_reduction: float,
    tolerance: float,
    max_search_steps: int,
    min_keep_fraction: float,
    min_keep_channels: int,
    label: str,
) -> tuple[nn.Module, Dict[str, object]]:
    """Select a global channel budget by measured FLOP reduction.

    Calibration scores are computed once. Candidate structures are created on
    CPU, measured, and discarded; only the winning channel set is applied to
    the actual model. The integer-budget binary search is deterministic.
    """
    if not 0.0 < target_flop_reduction < 1.0:
        raise ValueError("Target FLOP reduction must lie strictly between 0 and 1")
    if not 0.0 <= tolerance < 1.0:
        raise ValueError("FLOP tolerance must lie in [0, 1)")
    if max_search_steps < 1:
        raise ValueError("Matched-FLOP search requires at least one step")

    source_names = _module_names(model, scores)
    total_channels, available = _capacity(
        scores, min_keep_fraction, min_keep_channels
    )
    if available < 1:
        raise ValueError("Layer safety floors leave no globally prunable channels")

    original_device = next(model.parameters()).device
    search_template = copy.deepcopy(model).to("cpu")
    baseline_macs, _ = count_macs_params(search_template, example_inputs.to("cpu"))
    if baseline_macs is None or baseline_macs <= 0:
        raise RuntimeError("Measured MAC count is required for FLOP matching")

    cache: Dict[int, Dict[str, object]] = {}

    def evaluate(channel_budget: int) -> Dict[str, object]:
        channel_budget = max(1, min(int(channel_budget), available))
        if channel_budget in cache:
            return cache[channel_budget]
        ratio = channel_budget / total_channels
        indices, selection = _select_global_pruning_indices(
            scores,
            ratio,
            min_keep_fraction,
            min_keep_channels,
        )
        candidate = copy.deepcopy(search_template)
        candidate_modules = dict(candidate.named_modules())
        candidate_targets = [candidate_modules[source_names[layer]] for layer in scores]
        mapped = _map_indices_to_model(candidate, indices, source_names)
        # Candidate trials are intentionally quiet; the final selected model
        # emits the normal structural-pruning summary.
        with contextlib.redirect_stdout(io.StringIO()):
            structured_prune_by_indices(
                candidate,
                mapped,
                example_inputs.to("cpu"),
                description=f"matched-FLOP search budget={channel_budget}",
            )
        actual_pruned = total_channels - sum(
            layer.out_channels for layer in candidate_targets
        )
        if actual_pruned != int(selection["global_planned_pruned_channels"]):
            raise RuntimeError(
                "Torch-Pruning did not realize a matched-FLOP candidate budget: "
                f"planned {selection['global_planned_pruned_channels']}, "
                f"actual {actual_pruned}"
            )
        candidate_macs, _ = count_macs_params(candidate, example_inputs.to("cpu"))
        if candidate_macs is None:
            raise RuntimeError("A matched-FLOP candidate could not be measured")
        achieved = 1.0 - candidate_macs / baseline_macs
        record: Dict[str, object] = {
            "channel_budget": channel_budget,
            "channel_sparsity": channel_budget / total_channels,
            "macs": int(candidate_macs),
            "flop_reduction": float(achieved),
            "absolute_error": float(abs(achieved - target_flop_reduction)),
            "indices": indices,
            "selection": selection,
        }
        cache[channel_budget] = record
        del candidate
        gc.collect()
        return record

    low, high = 1, available
    steps = 0
    while low <= high and steps < max_search_steps:
        middle = (low + high) // 2
        trial = evaluate(middle)
        if float(trial["flop_reduction"]) < target_flop_reduction:
            low = middle + 1
        else:
            high = middle - 1
        steps += 1

    # Measure the discrete neighbours around the binary-search boundary.
    for budget in range(max(1, high - 2), min(available, low + 2) + 1):
        evaluate(budget)
    best = min(
        cache.values(),
        key=lambda item: (
            float(item["absolute_error"]),
            int(item["channel_budget"]),
        ),
    )
    if float(best["absolute_error"]) > tolerance:
        raise RuntimeError(
            f"Could not match target FLOP reduction {target_flop_reduction:.4%} "
            f"within tolerance {tolerance:.4%}; closest was "
            f"{float(best['flop_reduction']):.4%}. Relax the layer floors or "
            "increase --flop-tolerance."
        )

    winning_indices = best["indices"]
    structured_prune_by_indices(
        model,
        winning_indices,
        example_inputs.to(original_device),
        description=(
            f"{label}, target FLOP reduction={target_flop_reduction:.4f}, "
            f"channel budget={int(best['channel_budget'])}/{total_channels}"
        ),
    )
    actual_pruned = total_channels - sum(layer.out_channels for layer in scores)
    if actual_pruned != int(best["channel_budget"]):
        raise RuntimeError(
            "Torch-Pruning did not realize the selected matched-FLOP budget: "
            f"planned {best['channel_budget']}, actual {actual_pruned}"
        )
    final_macs, _ = count_macs_params(model, example_inputs.to(original_device))
    if final_macs is None:
        raise RuntimeError("The final matched-FLOP model could not be measured")
    achieved = 1.0 - final_macs / baseline_macs
    if abs(achieved - target_flop_reduction) > tolerance:
        raise RuntimeError(
            "The final structural model no longer satisfies the matched-FLOP "
            f"tolerance: target={target_flop_reduction:.4%}, actual={achieved:.4%}"
        )

    selection = dict(best["selection"])
    selection.update(
        {
            "matched_target_flop_reduction": target_flop_reduction,
            "matched_achieved_flop_reduction": float(achieved),
            "matched_flop_absolute_error": float(abs(achieved - target_flop_reduction)),
            "matched_selected_channel_budget": int(best["channel_budget"]),
            "matched_selected_channel_sparsity": float(best["channel_sparsity"]),
            "matched_flop_tolerance": tolerance,
            "matched_search_steps": len(cache),
            "global_actual_pruned_channels": actual_pruned,
            "global_actual_channel_sparsity": actual_pruned / total_channels,
            "matched_search_trials": [
                {
                    key: value
                    for key, value in record.items()
                    if key not in {"indices", "selection"}
                }
                for record in sorted(cache.values(), key=lambda item: int(item["channel_budget"]))
            ],
        }
    )
    del search_template
    gc.collect()
    return model, selection


class _MatchedFlopMixin:
    def _matched_settings(self):
        return (
            float(getattr(self.config, "GLOBAL_TARGET_FLOP_REDUCTION", 0.3788588162772679)),
            float(getattr(self.config, "GLOBAL_FLOP_TOLERANCE", 0.005)),
            int(getattr(self.config, "GLOBAL_FLOP_SEARCH_STEPS", 16)),
        )

    def _run_matched_prune(self, model, scores, example_inputs, label):
        target, tolerance, steps = self._matched_settings()
        pruned, diagnostics = _matched_flop_prune(
            model,
            scores,
            example_inputs,
            target_flop_reduction=target,
            tolerance=tolerance,
            max_search_steps=steps,
            min_keep_fraction=self.min_keep_fraction,
            min_keep_channels=self.min_keep_channels,
            label=label,
        )
        self.allocation_diagnostics = diagnostics
        return pruned


@register
class MatchedFlopGlobalAttentionAwareAFBPPruner(
    _MatchedFlopMixin, GlobalAttentionAwareAFBPPruner
):
    """Attention-aware global ranking matched to a measured FLOP target."""

    name = "matched_flop_global_attention_afbp"
    reference = (
        "Proposed matched-FLOP global attention-aware AFBP: globally ranked "
        "0.6*utterance-gradient + 0.4*attention-weighted activation variance"
    )

    def prune(self, model, calib_loader=None, example_inputs=None):
        if example_inputs is None:
            example_inputs = self.config.example_inputs()
        print(
            "  [Matched-FLOP Global Attention-AFBP] calibrating attention-aware scores",
            flush=True,
        )
        scores = self.compute_scores(model, calib_loader, self.config.CALIB_BATCHES)
        return self._run_matched_prune(
            model, scores, example_inputs, "matched-FLOP global attention-aware AFBP"
        )

    def describe(self):
        description = super().describe()
        description.update(
            {
                "name": self.name,
                "reference": self.reference,
                "flop_matching": "measured single-segment MAC/FLOP search",
            }
        )
        return description


@register
class GlobalAFBPPruner(_MatchedFlopMixin, AFBPPruner):
    """Original AFBP evidence with matched-FLOP global layer allocation."""

    name = "global_afbp"
    reference = (
        "Global original-AFBP control: 0.6*gradient sensitivity + "
        "0.4*unweighted activation variance, matched by measured FLOPs"
    )

    def __init__(self, config, target_convs, w_freq=None, w_var=None):
        super().__init__(config, target_convs, w_freq=w_freq, w_var=w_var)
        self.min_keep_fraction = float(
            getattr(config, "GLOBAL_MIN_LAYER_KEEP_FRACTION", 0.25)
        )
        self.min_keep_channels = int(
            getattr(config, "GLOBAL_MIN_LAYER_KEEP_CHANNELS", 8)
        )
        self.allocation_diagnostics: Dict[str, object] = {}

    def compute_scores(self, model, loader, num_batches):
        super().compute_scores(model, loader, num_batches)
        if not self.raw_score_components:
            raise RuntimeError("Original AFBP calibration produced no raw scores")
        gradients = {
            layer: values["gradient"]
            for layer, values in self.raw_score_components.items()
        }
        variances = {
            layer: values["variance"]
            for layer, values in self.raw_score_components.items()
        }
        ranked_gradients = _global_percentile_scores(gradients)
        ranked_variances = _global_percentile_scores(variances)
        return {
            layer: (
                self.w_freq * ranked_gradients[layer]
                + self.w_var * ranked_variances[layer]
            ).detach().cpu()
            for layer in gradients
        }

    def prune(self, model, calib_loader=None, example_inputs=None):
        if example_inputs is None:
            example_inputs = self.config.example_inputs()
        print(
            "  [Matched-FLOP Global AFBP] original AFBP score; no explicit "
            "attention weighting in channel calibration",
            flush=True,
        )
        scores = self.compute_scores(model, calib_loader, self.config.CALIB_BATCHES)
        return self._run_matched_prune(
            model, scores, example_inputs, "matched-FLOP global original AFBP"
        )

    def describe(self):
        description = super().describe()
        description.update(
            {
                "name": self.name,
                "reference": self.reference,
                "score_formula": (
                    f"{self.w_freq:.2f}*utterance_gradient + "
                    f"{self.w_var:.2f}*unweighted_activation_variance"
                ),
                "attention_weighting": "none in activation-moment score",
                "attention_pooling_architecture": True,
                "score_normalization": "global average-percentile per component",
                "pruning_allocation": "one matched-FLOP global channel budget with layer floors",
                "flop_matching": "measured single-segment MAC/FLOP search",
                **self.allocation_diagnostics,
            }
        )
        return description
