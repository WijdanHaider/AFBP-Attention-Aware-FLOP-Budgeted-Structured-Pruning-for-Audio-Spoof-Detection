"""Global-budget attention-aware AFBP.

This experiment keeps the attention-aware AFBP evidence calculation intact,
but removes the fixed per-layer pruning quota. Raw gradient and activation-
variance evidence is percentile-normalized across the complete prunable scope.
The least important channels are then removed under one global channel budget,
subject to an explicit per-layer safety floor.
"""

from __future__ import annotations

import math
from typing import Dict, List, Mapping

import torch
import torch.nn as nn

from engine import structured_prune_by_indices
from .attention_afbp import AttentionAwareAFBPPruner
from .base import register


def _global_percentile_scores(
    values_by_layer: Mapping[nn.Conv2d, torch.Tensor],
) -> Dict[nn.Conv2d, torch.Tensor]:
    """Map raw values to deterministic ranks over all supplied channels.

    Ranking makes gradient and variance comparable without allowing the scale
    of one statistic to dominate the other. Equal values receive the same
    average percentile, so layer order cannot break ties in importance.
    """
    layers = list(values_by_layer)
    if not layers:
        raise ValueError("Global score normalization received no layers")

    flattened = []
    lengths = []
    for layer in layers:
        values = torch.as_tensor(values_by_layer[layer]).detach().float().cpu().flatten()
        if values.numel() != layer.out_channels:
            raise ValueError(
                f"Score length {values.numel()} does not match "
                f"{layer.out_channels} channels"
            )
        if not torch.isfinite(values).all():
            raise ValueError("Global score normalization received NaN/Inf")
        flattened.append(values)
        lengths.append(values.numel())

    combined = torch.cat(flattened)
    if combined.numel() == 1:
        ranked = torch.ones_like(combined)
    else:
        order = torch.argsort(combined, stable=True)
        sorted_values = combined[order]
        sorted_ranks = torch.empty_like(sorted_values)
        start = 0
        while start < sorted_values.numel():
            end = start + 1
            while end < sorted_values.numel() and bool(
                sorted_values[end] == sorted_values[start]
            ):
                end += 1
            average_rank = 0.5 * (start + end - 1)
            sorted_ranks[start:end] = average_rank / (combined.numel() - 1)
            start = end
        ranked = torch.empty_like(combined)
        ranked[order] = sorted_ranks

    result = {}
    offset = 0
    for layer, length in zip(layers, lengths):
        result[layer] = ranked[offset : offset + length].clone()
        offset += length
    return result


def _select_global_pruning_indices(
    scores: Mapping[nn.Conv2d, torch.Tensor],
    ratio: float,
    min_keep_fraction: float,
    min_keep_channels: int,
) -> tuple[Dict[nn.Conv2d, List[int]], Dict[str, object]]:
    """Select an exact global channel budget while enforcing layer floors."""
    if not 0.0 < ratio < 1.0:
        raise ValueError("Global pruning ratio must lie strictly between 0 and 1")
    if not 0.0 < min_keep_fraction <= 1.0:
        raise ValueError("Minimum keep fraction must lie in (0, 1]")
    if min_keep_channels < 1:
        raise ValueError("Minimum kept channels must be at least one")

    layers = list(scores)
    candidates = []
    capacities: Dict[nn.Conv2d, int] = {}
    total_channels = 0
    for layer_index, layer in enumerate(layers):
        values = torch.as_tensor(scores[layer]).detach().float().cpu().flatten()
        if values.numel() != layer.out_channels:
            raise ValueError(
                f"Score length {values.numel()} does not match "
                f"{layer.out_channels} output channels"
            )
        if not torch.isfinite(values).all():
            raise ValueError("Global pruning scores contain NaN/Inf")
        n_channels = layer.out_channels
        floor = max(
            1,
            min_keep_channels,
            int(math.ceil(n_channels * min_keep_fraction)),
        )
        floor = min(floor, n_channels)
        capacities[layer] = n_channels - floor
        total_channels += n_channels
        candidates.extend(
            (float(value), layer_index, channel_index, layer)
            for channel_index, value in enumerate(values)
        )

    requested = int(round(total_channels * ratio))
    available = sum(capacities.values())
    if requested > available:
        raise ValueError(
            "The requested global budget is incompatible with the per-layer "
            f"safety floors: requested {requested} channels, capacity {available}. "
            "Lower --target-sparsity or relax the keep floors."
        )

    # Stable, explicit tie-breaking makes all three seeds reproducible on CPU
    # and GPU even when many channels receive identical percentile scores.
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    selected: Dict[nn.Conv2d, List[int]] = {layer: [] for layer in layers}
    for _value, _layer_index, channel_index, layer in candidates:
        if sum(len(indices) for indices in selected.values()) >= requested:
            break
        if len(selected[layer]) < capacities[layer]:
            selected[layer].append(channel_index)

    selected = {layer: indices for layer, indices in selected.items() if indices}
    selected_count = sum(len(indices) for indices in selected.values())
    if selected_count != requested:
        raise RuntimeError(
            f"Global selector chose {selected_count}/{requested} requested channels"
        )

    fractions = [len(selected.get(layer, ())) / layer.out_channels for layer in layers]
    diagnostics: Dict[str, object] = {
        "global_target_channels": total_channels,
        "global_requested_pruned_channels": requested,
        "global_planned_pruned_channels": selected_count,
        "global_planned_channel_sparsity": selected_count / total_channels,
        "minimum_layer_keep_fraction": min_keep_fraction,
        "minimum_layer_keep_channels": min_keep_channels,
        "minimum_layer_pruned_fraction": min(fractions),
        "mean_layer_pruned_fraction": sum(fractions) / len(fractions),
        "maximum_layer_pruned_fraction": max(fractions),
        "layers_at_pruning_capacity": sum(
            len(selected.get(layer, ())) == capacities[layer] for layer in layers
        ),
    }
    return selected, diagnostics


@register
class GlobalAttentionAwareAFBPPruner(AttentionAwareAFBPPruner):
    """Attention-aware AFBP with adaptive cross-layer capacity allocation."""

    name = "global_attention_afbp"
    reference = (
        "Proposed global-budget attention-aware AFBP: globally ranked "
        "0.6*utterance-gradient + 0.4*attention-weighted activation variance"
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
        # Parent execution collects exactly the same utterance gradients,
        # attention-weighted moments, and diagnostics as attention_afbp.
        super().compute_scores(model, loader, num_batches)
        if not self.raw_score_components:
            raise RuntimeError("Attention-aware calibration produced no raw scores")
        gradients = {
            layer: components["gradient"]
            for layer, components in self.raw_score_components.items()
        }
        variances = {
            layer: components["variance"]
            for layer, components in self.raw_score_components.items()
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
            "  [Global Attention-AFBP] one cross-layer channel budget; "
            f"keep >= {self.min_keep_fraction:.0%} and >= "
            f"{self.min_keep_channels} channels per target layer",
            flush=True,
        )
        scores = self.compute_scores(model, calib_loader, self.config.CALIB_BATCHES)
        indices, diagnostics = _select_global_pruning_indices(
            scores,
            self.config.TARGET_SPARSITY,
            self.min_keep_fraction,
            self.min_keep_channels,
        )
        before = sum(layer.out_channels for layer in scores)
        pruned = structured_prune_by_indices(
            model,
            indices,
            example_inputs,
            description=(
                f"global attention-aware budget={self.config.TARGET_SPARSITY:.2f}, "
                f"channels={diagnostics['global_planned_pruned_channels']}/{before}"
            ),
        )
        after = sum(layer.out_channels for layer in scores)
        diagnostics["global_actual_pruned_channels"] = before - after
        diagnostics["global_actual_channel_sparsity"] = (before - after) / before
        if before - after != diagnostics["global_planned_pruned_channels"]:
            raise RuntimeError(
                "Torch-Pruning did not realize the complete planned global budget: "
                f"planned {diagnostics['global_planned_pruned_channels']}, "
                f"actual {before - after}"
            )
        self.allocation_diagnostics = diagnostics
        return pruned

    def describe(self):
        description = super().describe()
        description.update(
            {
                "name": self.name,
                "reference": self.reference,
                "score_normalization": "global average-percentile per component",
                "pruning_allocation": "one global channel budget with layer floors",
                **self.allocation_diagnostics,
            }
        )
        return description
