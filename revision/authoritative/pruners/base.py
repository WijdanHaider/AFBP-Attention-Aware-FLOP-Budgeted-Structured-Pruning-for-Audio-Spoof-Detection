# ============================================================================
# pruners/base.py — Pruner interface + registry
# ----------------------------------------------------------------------------
# Every pruner subclasses `BasePruner` and implements `prune(...)`, returning a
# structurally (or, for the unstructured baseline, mask-) pruned model. Pruners
# register themselves via the `@register` decorator so `run_comparison.py` can
# discover them by name.
#
# FIDELITY DISCLOSURE (see also README.md)
# ----------------------------------------------------------------------------
# `official` on each pruner records provenance:
#   "official-api"  : uses a canonical library API (torch.nn.utils.prune).
#   "official-crit" : the published importance criterion, executed through the
#                     Torch-Pruning engine chosen by the user.
#   "reimpl"        : faithful re-implementation because no official *structured*
#                     implementation exists (SNIP, GraSP — originals are
#                     unstructured; FPGM — reimplemented criterion).
# ============================================================================

from typing import Dict, List, Optional

import torch
import torch.nn as nn


_REGISTRY: Dict[str, "type"] = {}


def register(cls):
    _REGISTRY[cls.name] = cls
    return cls


def get_pruner(name: str):
    if name not in _REGISTRY:
        raise KeyError(f"Unknown pruner '{name}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def available_pruners() -> List[str]:
    return sorted(_REGISTRY)


class BasePruner:
    """Base class for all pruners.

    Attributes
    ----------
    name       : registry key / CLI name.
    kind       : "structured" or "unstructured".
    official   : provenance tag (see module docstring).
    reference  : paper / source citation.
    needs_data : whether `prune` consumes the calibration loader.
    """

    name: str = "base"
    kind: str = "structured"
    official: str = "reimpl"
    reference: str = ""
    needs_data: bool = False

    def __init__(self, config, target_convs: List[nn.Conv2d]):
        self.config = config
        self.target_convs = target_convs

    # --- API ---------------------------------------------------------------
    def prune(
        self,
        model: nn.Module,
        calib_loader=None,
        example_inputs: Optional[torch.Tensor] = None,
    ) -> nn.Module:
        raise NotImplementedError

    # --- Shared helpers ----------------------------------------------------
    @staticmethod
    def _filter_importance_from_weight(weight: torch.Tensor, p: int) -> torch.Tensor:
        """L-p norm of each output filter: weight shape (out, in, kH, kW)."""
        return weight.detach().reshape(weight.shape[0], -1).norm(p=p, dim=1)

    def describe(self) -> Dict[str, str]:
        return {
            "name": self.name,
            "kind": self.kind,
            "official": self.official,
            "reference": self.reference,
        }
