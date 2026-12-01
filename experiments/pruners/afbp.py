"""Fixed unweighted scoring ablation reported in the AFBP paper.

This is a comparison criterion. The proposed attention-aware FLOP-budgeted
method is implemented in matched_global_afbp.py.
"""

import copy
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .base import BasePruner, register
from engine import structured_prune_by_scores, forward_labeled_batch
from config import Config


def _normalize(score: torch.Tensor) -> torch.Tensor:
    """Min-Max normalisation with a safety epsilon (matches train_1.py)."""
    denom = score.max() - score.min()
    if denom == 0:
        denom = torch.tensor(1.0, device=score.device)
    return (score - score.min()) / denom


@register
class AFBPPruner(BasePruner):
    name = "afbp"
    kind = "structured"
    official = "official-crit"  # this IS the proposed method
    reference = "Proposed AFBP (composite 0.6·freq + 0.4·var)"
    needs_data = True

    def __init__(self, config, target_convs, w_freq=None, w_var=None):
        super().__init__(config, target_convs)
        self.w_freq = config.W_FREQ if w_freq is None else w_freq
        self.w_var = config.W_VAR if w_var is None else w_var
        # Raw components are retained for controlled allocation ablations.
        # The established per-layer AFBP result below is unchanged.
        self.raw_score_components: Dict[nn.Conv2d, Dict[str, torch.Tensor]] = {}

    # ---- Composite-score estimation ---------------------------------------
    def compute_scores(self, model, loader, num_batches) -> Dict[nn.Conv2d, torch.Tensor]:
        device = next(model.parameters()).device
        model.eval()

        targets = self.target_convs
        # Per-channel accumulators.
        grad_abs = {m: torch.zeros(m.out_channels, device=device) for m in targets}
        grad_cnt = {m: 0 for m in targets}
        act_sum = {m: torch.zeros(m.out_channels, device=device) for m in targets}
        act_sq = {m: torch.zeros(m.out_channels, device=device) for m in targets}
        act_cnt = {m: 0 for m in targets}

        captured = {m: [] for m in targets}

        def make_hook(m):
            def hook(_module, _inp, out):
                captured[m].append(out)
                out.retain_grad()  # needed to read activation gradients
            return hook

        handles = [m.register_forward_hook(make_hook(m)) for m in targets]
        criterion = nn.BCEWithLogitsLoss()

        used = 0
        with torch.set_grad_enabled(True):
            pbar = tqdm(
                loader,
                total=num_batches,
                desc="AFBP: analysing filters",
                leave=False,
                disable=False if self.config.FORCE_PROGRESS else None,
                mininterval=self.config.PROGRESS_MININTERVAL,
                dynamic_ncols=True,
            )
            for batch in pbar:
                if used >= num_batches:
                    break
                model.zero_grad(set_to_none=True)
                out, y = forward_labeled_batch(model, batch, device)
                y = y.unsqueeze(1)
                loss = criterion(out, y)
                loss.backward()

                for m in targets:
                    for act in captured[m]:
                        # Attention can encode a batch in several forward
                        # chunks, so accumulate every hook invocation. Use
                        # sums/counts so a smaller final chunk is not
                        # accidentally weighted like a full chunk.
                        if act.grad is not None:
                            grad_abs[m] += torch.sum(
                                torch.abs(act.grad), dim=[0, 2, 3]
                            ).detach()
                            grad_cnt[m] += act.shape[0] * act.shape[2] * act.shape[3]
                        a = act.detach()
                        act_sum[m] += a.sum(dim=[0, 2, 3])
                        act_sq[m] += (a * a).sum(dim=[0, 2, 3])
                        act_cnt[m] += a.shape[0] * a.shape[2] * a.shape[3]
                    captured[m].clear()
                used += 1

        for h in handles:
            h.remove()

        scores: Dict[nn.Conv2d, torch.Tensor] = {}
        self.raw_score_components = {}
        for m in targets:
            raw_freq = grad_abs[m] / max(1, grad_cnt[m])
            cnt = max(1, act_cnt[m])
            mean = act_sum[m] / cnt
            raw_var = torch.clamp(act_sq[m] / cnt - mean * mean, min=0.0)
            self.raw_score_components[m] = {
                "gradient": raw_freq.detach().cpu(),
                "variance": raw_var.detach().cpu(),
            }
            freq = _normalize(raw_freq)
            var = _normalize(raw_var)
            scores[m] = (self.w_freq * freq + self.w_var * var).cpu()
        return scores

    def prune(self, model, calib_loader=None, example_inputs=None):
        if example_inputs is None:
            example_inputs = self.config.example_inputs()
        print(f"  [AFBP] composite = {self.w_freq:.2f}·freq + {self.w_var:.2f}·var "
              f"(Discriminability removed)")
        scores = self.compute_scores(model, calib_loader, self.config.CALIB_BATCHES)
        return structured_prune_by_scores(
            model, scores, self.config.TARGET_SPARSITY, example_inputs
        )
