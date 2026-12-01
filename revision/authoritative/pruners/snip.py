# ============================================================================
# pruners/snip.py — SNIPStructuredPruner
# ----------------------------------------------------------------------------
# Criterion : SNIP connection sensitivity. Per weight w_j with loss gradient
#             g_j the saliency is |g_j · w_j|; for STRUCTURED pruning we
#             aggregate per output filter:
#                 I(c) = Σ_{w ∈ filter_c} | w · (∂L/∂w) |
#             estimated over `CALIB_BATCHES` mini-batches.
# Source    : Lee, Ajanthan, Torr,
#             "SNIP: Single-shot Network Pruning based on Connection
#             Sensitivity", ICLR 2019.
# Fidelity  : reimpl — THE OFFICIAL SNIP IS UNSTRUCTURED (weight-level). This is
#             a faithful STRUCTURED adaptation (per-filter aggregation of the
#             same connection-sensitivity score). Also note: original SNIP is
#             evaluated at initialisation; here it is measured on the trained
#             network prior to pruning, consistent with the other data-dependent
#             baselines in this suite.
# ============================================================================

from typing import Dict

import torch
import torch.nn as nn

from .base import BasePruner, register
from engine import structured_prune_by_scores, accumulate_weight_gradients


@register
class SNIPStructuredPruner(BasePruner):
    name = "snip"
    kind = "structured"
    official = "reimpl"
    reference = "Lee et al., ICLR 2019 — SNIP (structured adaptation)"
    needs_data = True

    def compute_scores(self, model, loader) -> Dict[nn.Conv2d, torch.Tensor]:
        accumulate_weight_gradients(model, loader, self.config.CALIB_BATCHES,
                                    create_graph=False)
        scores: Dict[nn.Conv2d, torch.Tensor] = {}
        for c in self.target_convs:
            w = c.weight.detach()
            g = c.weight.grad
            if g is None:
                scores[c] = self._filter_importance_from_weight(w, p=1)
                continue
            sensitivity = (w * g.detach()).abs().reshape(w.shape[0], -1).sum(dim=1)
            scores[c] = sensitivity.cpu()
        model.zero_grad(set_to_none=True)
        return scores

    def prune(self, model, calib_loader=None, example_inputs=None):
        if example_inputs is None:
            example_inputs = self.config.example_inputs()
        scores = self.compute_scores(model, calib_loader)
        return structured_prune_by_scores(
            model, scores, self.config.TARGET_SPARSITY, example_inputs
        )
