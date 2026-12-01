"""Fast target-runtime validation for global-budget attention-aware AFBP.

This uses synthetic tensors only. It does not read ASVspoof, caches, or result
folders, and it does not train an experiment.
"""

from __future__ import annotations

import torch

from config import Config
from models import build_model, get_afbp_target_convs
from pruners import get_pruner
from pruners.global_attention_afbp import (
    GlobalAttentionAwareAFBPPruner,
    _global_percentile_scores,
    _select_global_pruning_indices,
)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Pure selection test: exact budget, deterministic ties, safety floors,
    # and deliberately non-uniform layer allocation.
    fake_layers = [
        torch.nn.Conv2d(1, 8, 1),
        torch.nn.Conv2d(1, 16, 1),
        torch.nn.Conv2d(1, 32, 1),
    ]
    raw = {
        fake_layers[0]: torch.arange(8, dtype=torch.float32),
        fake_layers[1]: torch.arange(16, dtype=torch.float32) + 8,
        fake_layers[2]: torch.arange(32, dtype=torch.float32) + 24,
    }
    ranked = _global_percentile_scores(raw)
    joined = torch.cat([ranked[layer] for layer in fake_layers])
    assert torch.isfinite(joined).all()
    assert float(joined.min()) >= 0.0 and float(joined.max()) <= 1.0
    indices, diagnostics = _select_global_pruning_indices(
        ranked,
        ratio=0.40,
        min_keep_fraction=0.25,
        min_keep_channels=2,
    )
    assert diagnostics["global_planned_pruned_channels"] == round(56 * 0.40)
    fractions = [len(indices.get(layer, ())) / layer.out_channels for layer in fake_layers]
    assert len(set(fractions)) > 1, "Selector unexpectedly reverted to a fixed layer ratio"
    for layer in fake_layers:
        kept = layer.out_channels - len(indices.get(layer, ()))
        assert kept >= max(2, int(torch.ceil(torch.tensor(layer.out_channels * 0.25))))

    assert get_pruner("global_attention_afbp") is GlobalAttentionAwareAFBPPruner

    # End-to-end test on the actual attention wrapper and real pruning scope.
    original = {
        name: getattr(Config, name, None)
        for name in (
            "SEGMENT_AGGREGATION",
            "SEGMENT_FORWARD_BATCH",
            "CALIB_BATCHES",
            "TARGET_SPARSITY",
            "GLOBAL_MIN_LAYER_KEEP_FRACTION",
            "GLOBAL_MIN_LAYER_KEEP_CHANNELS",
            "FORCE_PROGRESS",
        )
    }
    try:
        Config.SEGMENT_AGGREGATION = "attention"
        Config.SEGMENT_FORWARD_BATCH = 4
        Config.CALIB_BATCHES = 1
        Config.TARGET_SPARSITY = 0.40
        Config.GLOBAL_MIN_LAYER_KEEP_FRACTION = 0.25
        Config.GLOBAL_MIN_LAYER_KEEP_CHANNELS = 8
        Config.FORCE_PROGRESS = True

        model = build_model(
            "EffNetV2_S",
            pretrained=False,
            segment_aggregation="attention",
            attention_hidden_dim=16,
        ).to(device)
        targets = get_afbp_target_convs(model)
        assert targets, "No AFBP target convolutions were found"
        attention_shapes = {
            name: tuple(parameter.shape)
            for name, parameter in model.attention.named_parameters()
        }
        segments = torch.randn(4, 1, 64, 64)
        owners = torch.tensor([0, 0, 1, 1], dtype=torch.long)
        labels = torch.tensor([0.0, 1.0])
        loader = [(segments, owners, labels)]

        pruner = GlobalAttentionAwareAFBPPruner(Config, targets)
        pruned = pruner.prune(
            model,
            calib_loader=loader,
            example_inputs=Config.example_inputs(),
        )
        description = pruner.describe()
        assert description["global_actual_pruned_channels"] == round(
            description["global_target_channels"] * Config.TARGET_SPARSITY
        )
        assert description["pruning_allocation"].startswith("one global")
        assert {
            name: tuple(parameter.shape)
            for name, parameter in pruned.attention.named_parameters()
        } == attention_shapes, "Attention head was modified by channel pruning"
        with torch.no_grad():
            output = pruned.forward_utterances(
                segments.to(device), owners.to(device), 2, 4
            )
        assert output.shape == (2, 1)
        assert torch.isfinite(output).all()

        # Existing fixed-allocation class must remain a distinct registered
        # implementation; this guards against accidentally replacing it.
        assert get_pruner("attention_afbp") is not get_pruner(
            "global_attention_afbp"
        )
    finally:
        for name, value in original.items():
            if value is None and hasattr(Config, name):
                delattr(Config, name)
            else:
                setattr(Config, name, value)

    print("Global attention-aware AFBP validation passed.")
    print(f"Device: {device}; actual pruning targets: {len(targets)}")
    print(
        "Checked: registration, cross-layer ranking, exact global budget, "
        "layer floors, non-uniform allocation, structural forward, attention "
        "head exclusion, and isolation from fixed-allocation attention_afbp."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
