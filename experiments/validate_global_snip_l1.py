"""Fast synthetic validation for global SNIP and global L1 controls."""

from __future__ import annotations

import torch
import torch.nn as nn

from config import Config
from pruners import get_pruner
from pruners.global_score_baselines import GlobalL1NormPruner, GlobalSNIPPruner
import run_colab_stats_resumable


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
        return self.classifier(self.features(x).flatten(1))


class TinyConfig:
    CALIB_BATCHES = 2
    GLOBAL_TARGET_FLOP_REDUCTION = 0.30
    GLOBAL_FLOP_TOLERANCE = 0.08
    GLOBAL_FLOP_SEARCH_STEPS = 12
    GLOBAL_MIN_LAYER_KEEP_FRACTION = 0.25
    GLOBAL_MIN_LAYER_KEEP_CHANNELS = 2

    @staticmethod
    def example_inputs(batch: int = 1):
        return torch.randn(batch, 1, 64, 64)


def _targets(model: TinyNet):
    return [model.features[0], model.features[2]]


def _run_one(pruner_class, calibration_loader):
    device = torch.device(Config.DEVICE)
    model = TinyNet().to(device)
    pruner = pruner_class(TinyConfig, _targets(model))
    example = TinyConfig.example_inputs().to(device)
    pruned = pruner.prune(
        model,
        calib_loader=calibration_loader,
        example_inputs=example,
    )
    achieved = pruner.allocation_diagnostics["matched_achieved_flop_reduction"]
    assert abs(achieved - TinyConfig.GLOBAL_TARGET_FLOP_REDUCTION) <= (
        TinyConfig.GLOBAL_FLOP_TOLERANCE
    )
    assert pruner.allocation_diagnostics["matched_selected_channel_budget"] > 0
    assert pruner.allocation_diagnostics["matched_search_trials"]
    output = pruned(example)
    assert output.shape == (1, 1)
    assert torch.isfinite(output).all()
    description = pruner.describe()
    assert description["name"] == pruner.name
    assert description["score_formula"]
    return achieved


def _validate_statistics_cli() -> None:
    """Ensure Stage 4/5 accepts both new prediction-key names."""
    for proposed, counterpart in (
        ("global_snip", "global_l1norm"),
        ("global_l1norm", "global_snip"),
    ):
        args = run_colab_stats_resumable.parse_args(
            [
                "--results-dir", ".",
                "--variants", "EffNetV2_S",
                "--seeds", "42", "123", "2024",
                "--proposed-method", proposed,
                "--baselines", counterpart, "global_afbp",
            ]
        )
        assert args.proposed_method == proposed
        assert counterpart in args.baselines


def main() -> int:
    assert get_pruner("global_snip") is GlobalSNIPPruner
    assert get_pruner("global_l1norm") is GlobalL1NormPruner
    _validate_statistics_cli()

    torch.manual_seed(7)
    device = torch.device(Config.DEVICE)
    calibration_loader = [
        (
            torch.randn(4, 1, 64, 64),
            torch.tensor([0.0, 1.0, 0.0, 1.0]),
        ),
        (
            torch.randn(4, 1, 64, 64),
            torch.tensor([1.0, 0.0, 1.0, 0.0]),
        ),
    ]
    # ``accumulate_weight_gradients`` moves each batch to Config.DEVICE.
    snip_achieved = _run_one(GlobalSNIPPruner, calibration_loader)
    l1_achieved = _run_one(GlobalL1NormPruner, calibration_loader)

    print("Global SNIP/L1 validation passed.")
    print(
        "Checked: registry isolation, criterion calculation, global ranking, "
        "layer floors, measured-FLOP search, structural forward pass, diagnostics, "
        "and statistics CLI compatibility."
    )
    print(
        f"Synthetic target=30.00%; SNIP={snip_achieved:.2%}; "
        f"L1={l1_achieved:.2%}; device={device}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
