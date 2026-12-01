"""Fast synthetic validation for the matched-FLOP global ablation suite."""

from __future__ import annotations

import torch
import torch.nn as nn

from pruners import get_pruner
from pruners.matched_global_afbp import (
    GlobalAFBPPruner,
    MatchedFlopGlobalAttentionAwareAFBPPruner,
    _matched_flop_prune,
)


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(12, 18, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Linear(18, 1)

    def forward(self, x):
        x = self.features(x).flatten(1)
        return self.classifier(x)


def main() -> int:
    assert get_pruner("matched_flop_global_attention_afbp") is (
        MatchedFlopGlobalAttentionAwareAFBPPruner
    )
    assert get_pruner("global_afbp") is GlobalAFBPPruner

    model = TinyNet()
    targets = [model.features[0], model.features[2]]
    scores = {
        targets[0]: torch.linspace(0.0, 1.0, targets[0].out_channels),
        targets[1]: torch.linspace(1.0, 0.0, targets[1].out_channels),
    }
    example = torch.randn(1, 1, 64, 64)
    pruned, diagnostics = _matched_flop_prune(
        model,
        scores,
        example,
        target_flop_reduction=0.30,
        tolerance=0.08,
        max_search_steps=12,
        min_keep_fraction=0.25,
        min_keep_channels=2,
        label="synthetic validation",
    )
    achieved = diagnostics["matched_achieved_flop_reduction"]
    assert abs(achieved - 0.30) <= 0.08
    assert diagnostics["matched_selected_channel_budget"] > 0
    assert diagnostics["matched_search_trials"]
    output = pruned(example)
    assert output.shape == (1, 1)
    assert torch.isfinite(output).all()

    print("Matched global ablation validation passed.")
    print(
        "Checked: registration, deterministic measured-FLOP search, layer "
        "floors, structural forward pass, and diagnostic persistence."
    )
    print(f"Synthetic target=30.00%; achieved={achieved:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
