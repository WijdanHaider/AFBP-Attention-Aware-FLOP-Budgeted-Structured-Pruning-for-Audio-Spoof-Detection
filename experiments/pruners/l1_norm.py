# ============================================================================
# pruners/l1_norm.py — L1NormPruner
# ----------------------------------------------------------------------------
# Criterion : L1 norm of each output filter's weights.  Filters with the
#             smallest L1 norm are removed.
# Source    : Li, Kadav, Durdanovic, Samet, Graf,
#             "Pruning Filters for Efficient ConvNets", ICLR 2017.
# Fidelity  : official-crit — this is the canonical L1-filter criterion,
#             executed through the shared Torch-Pruning engine. (Equivalent to
#             NNI `L1NormPruner` and Torch-Pruning `MagnitudeImportance(p=1)`.)
# ============================================================================

from typing import Dict

import torch
import torch.nn as nn

from .base import BasePruner, register
from engine import structured_prune_by_scores


@register
class L1NormPruner(BasePruner):
    name = "l1norm"
    kind = "structured"
    official = "official-crit"
    reference = "Li et al., ICLR 2017 — Pruning Filters for Efficient ConvNets"
    needs_data = False

    def compute_scores(self, model) -> Dict[nn.Conv2d, torch.Tensor]:
        return {c: self._filter_importance_from_weight(c.weight, p=1) for c in self.target_convs}

    def prune(self, model, calib_loader=None, example_inputs=None):
        if example_inputs is None:
            example_inputs = self.config.example_inputs()
        scores = self.compute_scores(model)
        return structured_prune_by_scores(
            model, scores, self.config.TARGET_SPARSITY, example_inputs
        )
