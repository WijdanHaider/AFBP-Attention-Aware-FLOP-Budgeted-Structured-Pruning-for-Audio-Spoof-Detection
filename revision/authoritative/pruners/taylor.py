# ============================================================================
# pruners/taylor.py — TaylorPruner  (first-order Taylor / TaylorFOWeight)
# ----------------------------------------------------------------------------
# Criterion : first-order Taylor-weight expansion of the loss. Per output
#             channel c and calibration mini-batch b:
#                 I_b(c) = Σ_{w ∈ filter_c} (w · ∂L_b/∂w)²
#             Scores are averaged over `CALIB_BATCHES` mini-batches. Squaring
#             before accumulating prevents gradients from different weights or
#             batches cancelling one another.
# Source    : Molchanov, Mallya, Tyree, Frosio, Kautz,
#             "Importance Estimation for Neural Network Pruning", CVPR 2019.
# Fidelity  : official-crit — the published first-order Taylor-weight criterion
#             used by NVIDIA's reference implementation and NNI's
#             `TaylorFOWeightPruner`, executed through the shared engine.
# ============================================================================

from typing import Dict

import torch
import torch.nn as nn

from .base import BasePruner, register
from engine import structured_prune_by_scores, forward_labeled_batch


@register
class TaylorPruner(BasePruner):
    name = "taylor"
    kind = "structured"
    official = "official-crit"
    reference = "Molchanov et al., CVPR 2019 — Importance Estimation for NN Pruning"
    needs_data = True

    def compute_scores(self, model, loader) -> Dict[nn.Conv2d, torch.Tensor]:
        if loader is None:
            raise ValueError("Taylor pruning requires a calibration loader")

        device = next(model.parameters()).device
        criterion = nn.BCEWithLogitsLoss()
        model.to(device).eval()
        scores = {
            c: torch.zeros(c.out_channels, device=c.weight.device)
            for c in self.target_convs
        }
        received_gradient = {c: False for c in self.target_convs}

        used = 0
        for batch in loader:
            if used >= self.config.CALIB_BATCHES:
                break
            model.zero_grad(set_to_none=True)
            out, y = forward_labeled_batch(model, batch, device)
            loss = criterion(out, y.unsqueeze(1))
            loss.backward()

            for c in self.target_convs:
                if c.weight.grad is None:
                    continue
                contribution = (c.weight.detach() * c.weight.grad.detach()).pow(2)
                scores[c] += contribution.reshape(c.out_channels, -1).sum(dim=1)
                received_gradient[c] = True
            used += 1

        if used == 0:
            raise ValueError("Taylor calibration loader produced no batches")

        for c in self.target_convs:
            if received_gradient[c]:
                scores[c] = (scores[c] / used).cpu()
            else:
                scores[c] = self._filter_importance_from_weight(c.weight, p=1).cpu()
        model.zero_grad(set_to_none=True)
        return scores

    def prune(self, model, calib_loader=None, example_inputs=None):
        if example_inputs is None:
            example_inputs = self.config.example_inputs()
        scores = self.compute_scores(model, calib_loader)
        return structured_prune_by_scores(
            model, scores, self.config.TARGET_SPARSITY, example_inputs
        )
