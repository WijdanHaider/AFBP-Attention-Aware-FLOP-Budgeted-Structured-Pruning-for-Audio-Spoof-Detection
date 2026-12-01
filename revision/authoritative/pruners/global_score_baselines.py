"""Measured-FLOP-matched global SNIP and L1-norm baselines.

This module deliberately contains only the two score-control experiments used
to test whether Global AFBP's result comes from its importance score or merely
from allowing channels to be allocated globally.

The experiment keeps every other choice identical to ``global_afbp``:

* the same dense learned-attention checkpoint;
* the same EfficientNet expansion-convolution scope;
* one global channel budget with the same per-layer safety floors;
* an integer search against measured single-segment MACs/FLOPs; and
* the same post-pruning fine-tuning and evaluation runner.

The single controlled difference is the raw channel-importance criterion:

* ``global_snip`` uses structured SNIP connection sensitivity;
* ``global_l1norm`` uses the L1 norm of each output filter.

Neither method is inserted into ``PRUNER_ORDER``.  They are follow-up
baselines with a dedicated suite runner, so legacy resume jobs do not begin
expecting new outputs.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from .base import register
from .global_attention_afbp import _global_percentile_scores
from .l1_norm import L1NormPruner
from .matched_global_afbp import _MatchedFlopMixin
from .snip import SNIPStructuredPruner


class _GlobalScoreBaselineMixin(_MatchedFlopMixin):
    """Shared configuration and reporting for matched global score controls."""

    score_formula: str = ""

    def __init__(self, config, target_convs):
        super().__init__(config, target_convs)
        self.min_keep_fraction = float(
            getattr(config, "GLOBAL_MIN_LAYER_KEEP_FRACTION", 0.25)
        )
        self.min_keep_channels = int(
            getattr(config, "GLOBAL_MIN_LAYER_KEEP_CHANNELS", 8)
        )
        self.allocation_diagnostics: Dict[str, object] = {}

    @staticmethod
    def _rank_globally(
        raw_scores: Dict[nn.Conv2d, torch.Tensor],
    ) -> Dict[nn.Conv2d, torch.Tensor]:
        """Convert one criterion to deterministic cross-layer percentiles.

        For a single score component this preserves its exact global ordering;
        the percentile representation only makes ties and diagnostics explicit.
        """
        return _global_percentile_scores(raw_scores)

    def describe(self):
        description = super().describe()
        description.update(
            {
                "name": self.name,
                "reference": self.reference,
                "score_formula": self.score_formula,
                "score_normalization": "one global average-percentile ranking",
                "pruning_allocation": (
                    "one measured-FLOP-matched global channel budget with layer floors"
                ),
                "flop_matching": "measured single-segment MAC/FLOP search",
                "attention_pooling_architecture": True,
                **self.allocation_diagnostics,
            }
        )
        return description


@register
class GlobalSNIPPruner(_GlobalScoreBaselineMixin, SNIPStructuredPruner):
    """Structured SNIP scored globally and matched to the AFBP FLOP target."""

    name = "global_snip"
    reference = (
        "Lee et al., ICLR 2019 — SNIP connection sensitivity, structured "
        "per-filter adaptation with measured-FLOP global allocation"
    )
    score_formula = "sum(abs(weight * accumulated_loss_gradient)) per output filter"

    def prune(self, model, calib_loader=None, example_inputs=None):
        if calib_loader is None:
            raise ValueError("global_snip requires a calibration loader")
        if example_inputs is None:
            example_inputs = self.config.example_inputs()
        print(
            "  [Matched-FLOP Global SNIP] calibrating structured connection "
            "sensitivity and ranking all target channels together",
            flush=True,
        )
        raw_scores = SNIPStructuredPruner.compute_scores(self, model, calib_loader)
        scores = self._rank_globally(raw_scores)
        return self._run_matched_prune(
            model,
            scores,
            example_inputs,
            "matched-FLOP global structured SNIP",
        )


@register
class GlobalL1NormPruner(_GlobalScoreBaselineMixin, L1NormPruner):
    """L1 filter-norm scoring with measured-FLOP global allocation."""

    name = "global_l1norm"
    reference = (
        "Li et al., ICLR 2017 — L1 filter norm with measured-FLOP global allocation"
    )
    score_formula = "sum(abs(weight)) per output filter"

    def prune(self, model, calib_loader=None, example_inputs=None):
        if example_inputs is None:
            example_inputs = self.config.example_inputs()
        print(
            "  [Matched-FLOP Global L1] ranking all target filters by L1 norm",
            flush=True,
        )
        raw_scores = L1NormPruner.compute_scores(self, model)
        scores = self._rank_globally(raw_scores)
        return self._run_matched_prune(
            model,
            scores,
            example_inputs,
            "matched-FLOP global L1 filter norm",
        )
