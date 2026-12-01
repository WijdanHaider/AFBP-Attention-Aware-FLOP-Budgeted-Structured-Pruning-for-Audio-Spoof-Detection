"""Attention-aware AFBP for full-utterance attention models.

The dense attention model already learns which 64-frame segments matter for
an utterance.  This criterion uses those normalized segment weights during
pruning calibration instead of treating every segment as equally informative.

The two-term AFBP formula and its 0.60/0.40 coefficients are unchanged:

    score = 0.60 * gradient_sensitivity + 0.40 * activation_variance

The gradient term is inherently attention-aware because it is obtained from
the utterance-level loss through the learned attention pool.  This
implementation also makes the activation moments explicitly attention-
weighted.  Attention mass, rather than raw segment count, normalizes both
terms so long utterances do not receive extra influence merely because they
contain more windows.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from config import Config
from engine import forward_labeled_batch, structured_prune_by_scores
from .afbp import _normalize
from .base import BasePruner, register


def _weighted_channel_moments(
    activation: torch.Tensor,
    segment_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Return weighted channel sums, squared sums, and spatial weight mass."""
    if activation.ndim != 4:
        raise ValueError(f"Expected BCHW activation, got shape {tuple(activation.shape)}")
    weights = segment_weights.flatten()
    if len(weights) != activation.shape[0]:
        raise ValueError("Segment weights do not match the activation batch")
    if not torch.isfinite(weights).all() or torch.any(weights < 0):
        raise ValueError("Segment weights must be finite and non-negative")
    w = weights.to(device=activation.device, dtype=activation.dtype).view(-1, 1, 1, 1)
    channel_sum = torch.sum(w * activation, dim=(0, 2, 3))
    channel_sq_sum = torch.sum(w * activation * activation, dim=(0, 2, 3))
    mass = float(weights.sum().item() * activation.shape[2] * activation.shape[3])
    return channel_sum, channel_sq_sum, mass


@register
class AttentionAwareAFBPPruner(BasePruner):
    """AFBP with attention-weighted full-utterance calibration statistics."""

    name = "attention_afbp"
    kind = "structured"
    official = "proposed"
    reference = (
        "Proposed attention-aware AFBP: 0.6*utterance-gradient sensitivity + "
        "0.4*attention-weighted activation variance"
    )
    needs_data = True

    def __init__(self, config, target_convs, w_freq=None, w_var=None):
        super().__init__(config, target_convs)
        self.w_freq = config.W_FREQ if w_freq is None else float(w_freq)
        self.w_var = config.W_VAR if w_var is None else float(w_var)
        if self.w_freq < 0 or self.w_var < 0:
            raise ValueError("Attention-aware AFBP weights must be non-negative")
        if self.w_freq + self.w_var <= 0:
            raise ValueError("At least one attention-aware AFBP weight must be positive")
        self.calibration_diagnostics = {}
        # Kept separately so experimental allocation policies can compare
        # channels across layers without changing this pruner's established
        # per-layer normalization or its completed results.
        self.raw_score_components: Dict[nn.Conv2d, Dict[str, torch.Tensor]] = {}

    @staticmethod
    def _attention_model(model: nn.Module) -> nn.Module:
        candidate = model.module if hasattr(model, "module") else model
        required = (
            "set_attention_weight_capture",
            "get_last_segment_attention_weights",
            "forward_utterances",
        )
        missing = [name for name in required if not hasattr(candidate, name)]
        if missing:
            raise TypeError(
                "attention_afbp requires the learned full-utterance attention "
                f"model; missing methods: {missing}"
            )
        if getattr(candidate, "aggregation_name", None) != "attention":
            raise TypeError(
                "attention_afbp can only calibrate an attention-pooling model"
            )
        return candidate

    def compute_scores(
        self,
        model: nn.Module,
        loader,
        num_batches: int,
    ) -> Dict[nn.Conv2d, torch.Tensor]:
        if loader is None:
            raise ValueError("attention_afbp requires a calibration loader")
        if num_batches <= 0:
            raise ValueError("attention_afbp requires at least one calibration batch")

        attention_model = self._attention_model(model)
        device = next(model.parameters()).device
        model.eval()

        targets = self.target_convs
        grad_abs = {m: torch.zeros(m.out_channels, device=device) for m in targets}
        act_sum = {m: torch.zeros(m.out_channels, device=device) for m in targets}
        act_sq = {m: torch.zeros(m.out_channels, device=device) for m in targets}
        attention_mass = {m: 0.0 for m in targets}
        captured = {m: [] for m in targets}

        def make_hook(module):
            def hook(_module, _inputs, output):
                captured[module].append(output)
                output.retain_grad()
            return hook

        handles = [module.register_forward_hook(make_hook(module)) for module in targets]
        criterion = nn.BCEWithLogitsLoss()
        used = 0
        attention_max_sum = 0.0
        normalized_entropy_sum = 0.0
        effective_segments_sum = 0.0
        diagnostic_utterances = 0
        attention_model.set_attention_weight_capture(True)

        try:
            with torch.set_grad_enabled(True):
                progress = tqdm(
                    loader,
                    total=num_batches,
                    desc="Attention-AFBP: analysing filters",
                    leave=False,
                    disable=False if self.config.FORCE_PROGRESS else None,
                    mininterval=self.config.PROGRESS_MININTERVAL,
                    dynamic_ncols=True,
                )
                for batch in progress:
                    if used >= num_batches:
                        break
                    if len(batch) != 3:
                        raise ValueError(
                            "attention_afbp requires grouped full-utterance batches "
                            "of (segments, owners, labels)"
                        )

                    model.zero_grad(set_to_none=True)
                    output, labels = forward_labeled_batch(model, batch, device)
                    loss = criterion(output, labels.unsqueeze(1))
                    loss.backward()

                    weights = attention_model.get_last_segment_attention_weights()
                    weights = weights.detach().to(device=device, dtype=torch.float32).flatten()
                    if not torch.isfinite(weights).all() or torch.any(weights < 0):
                        raise RuntimeError("Captured attention weights are invalid")
                    owners = batch[1].to(device).flatten()
                    if len(owners) != len(weights):
                        raise RuntimeError("Attention weights do not align with segment owners")
                    for utterance_idx in torch.unique(owners):
                        utterance_weights = weights[owners == utterance_idx]
                        if not torch.allclose(
                            utterance_weights.sum(),
                            torch.ones((), device=device),
                            atol=1e-5,
                            rtol=1e-5,
                        ):
                            raise RuntimeError(
                                "Attention weights are not normalized within an utterance"
                            )
                        entropy = -torch.sum(
                            utterance_weights
                            * torch.log(torch.clamp(utterance_weights, min=1e-12))
                        )
                        count = len(utterance_weights)
                        normalized_entropy = (
                            entropy / torch.log(torch.tensor(float(count), device=device))
                            if count > 1
                            else torch.ones((), device=device)
                        )
                        normalized_entropy = torch.clamp(
                            normalized_entropy, min=0.0, max=1.0
                        )
                        attention_max_sum += float(utterance_weights.max().item())
                        normalized_entropy_sum += float(normalized_entropy.item())
                        effective_segments_sum += float(torch.exp(entropy).item())
                        diagnostic_utterances += 1

                    # Reviewer control: replace ONLY explicit moment weights.
                    # Detector pooling and its loss gradients remain learned.
                    # Both denominators still use one unit of mass per utterance.
                    if getattr(self.config, "REVISION_UNIFORM_MOMENTS", False):
                        counts = torch.bincount(owners)
                        weights = 1.0 / counts[owners].to(dtype=weights.dtype)

                    for module in targets:
                        offset = 0
                        for activation in captured[module]:
                            batch_size = activation.shape[0]
                            chunk_weights = weights[offset : offset + batch_size]
                            if len(chunk_weights) != batch_size:
                                raise RuntimeError(
                                    "Attention weights do not align with encoder chunks"
                                )
                            offset += batch_size

                            if activation.grad is None:
                                raise RuntimeError(
                                    "A target activation did not receive a gradient"
                                )
                            # The utterance loss already gates these gradients
                            # through attention. Do not multiply by attention a
                            # second time.
                            grad_abs[module] += torch.sum(
                                torch.abs(activation.grad), dim=(0, 2, 3)
                            ).detach()

                            weighted_sum, weighted_sq_sum, mass = _weighted_channel_moments(
                                activation.detach(), chunk_weights
                            )
                            act_sum[module] += weighted_sum
                            act_sq[module] += weighted_sq_sum
                            attention_mass[module] += mass

                        if offset != len(weights):
                            raise RuntimeError(
                                "Captured encoder activations do not cover every segment"
                            )
                        captured[module].clear()
                    used += 1
        finally:
            for handle in handles:
                handle.remove()
            attention_model.set_attention_weight_capture(False)

        if used == 0:
            raise RuntimeError("The attention-aware calibration loader produced no batches")
        if diagnostic_utterances == 0:
            raise RuntimeError("No utterance-level attention diagnostics were collected")

        self.calibration_diagnostics = {
            "calibration_batches_used": used,
            "calibration_utterances": diagnostic_utterances,
            "mean_max_segment_weight": attention_max_sum / diagnostic_utterances,
            "mean_normalized_attention_entropy": (
                normalized_entropy_sum / diagnostic_utterances
            ),
            "mean_effective_segments": effective_segments_sum / diagnostic_utterances,
        }

        scores: Dict[nn.Conv2d, torch.Tensor] = {}
        self.raw_score_components = {}
        for module in targets:
            denom = max(attention_mass[module], torch.finfo(torch.float32).eps)
            raw_freq = grad_abs[module] / denom
            mean = act_sum[module] / denom
            raw_variance = torch.clamp(
                act_sq[module] / denom - mean * mean, min=0.0
            )
            self.raw_score_components[module] = {
                "gradient": raw_freq.detach().cpu(),
                "variance": raw_variance.detach().cpu(),
            }
            freq = _normalize(raw_freq)
            variance = _normalize(raw_variance)
            scores[module] = (
                self.w_freq * freq + self.w_var * variance
            ).detach().cpu()
        return scores

    def prune(self, model, calib_loader=None, example_inputs=None):
        if example_inputs is None:
            example_inputs = self.config.example_inputs()
        print(
            "  [Attention-AFBP] composite = "
            f"{self.w_freq:.2f}*utterance-gradient + "
            f"{self.w_var:.2f}*attention-weighted variance",
            flush=True,
        )
        scores = self.compute_scores(model, calib_loader, self.config.CALIB_BATCHES)
        return structured_prune_by_scores(
            model,
            scores,
            self.config.TARGET_SPARSITY,
            example_inputs,
        )

    def describe(self):
        description = super().describe()
        description.update(
            {
                "score_formula": (
                    f"{self.w_freq:.2f}*utterance_gradient + "
                    f"{self.w_var:.2f}*attention_weighted_variance"
                ),
                "attention_weighting": "normalized learned segment weights",
                "length_normalization": "attention mass per utterance",
                "attention_head_pruned": False,
                **self.calibration_diagnostics,
            }
        )
        return description
