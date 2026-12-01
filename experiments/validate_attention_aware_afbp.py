"""Fast target-runtime validation for attention-aware AFBP.

This uses a tiny synthetic attention model.  It does not read ASVspoof, the
feature cache, dense checkpoints, or experiment outputs.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from config import Config
from models import AttentionPoolingEfficientNet, MeanEmbeddingPoolingEfficientNet
from pruners import available_pruners
from pruners.attention_afbp import (
    AttentionAwareAFBPPruner,
    _weighted_channel_moments,
)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Dropout(0.0), nn.Linear(4, 1))

    def forward(self, inputs):
        embeddings = torch.flatten(self.avgpool(self.features(inputs)), 1)
        return self.classifier(embeddings)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(71)
    assert "attention_afbp" in available_pruners()

    # Exact arithmetic check for the attention-weighted moment primitive.
    activation = torch.tensor([[[[1.0]]], [[[3.0]]]])
    weights = torch.tensor([0.75, 0.25])
    channel_sum, channel_sq_sum, mass = _weighted_channel_moments(
        activation, weights)
    assert torch.allclose(channel_sum, torch.tensor([1.5]))
    assert torch.allclose(channel_sq_sum, torch.tensor([3.0]))
    assert abs(mass - 1.0) < 1e-8
    weighted_variance = channel_sq_sum / mass - (channel_sum / mass).square()
    assert torch.allclose(weighted_variance, torch.tensor([0.75]))

    model = AttentionPoolingEfficientNet(TinyBackbone(), hidden_dim=3).to(device)
    with torch.no_grad():
        # Make the validation attention non-uniform rather than relying on a
        # random coincidence after the intentionally uniform initialization.
        model.backbone.features[0].weight.zero_()
        model.backbone.features[0].weight[0].fill_(1.0)
        model.attention[0].weight.zero_()
        model.attention[0].bias.zero_()
        model.attention[0].weight[0, 0] = 1.0
        model.attention[-1].weight.zero_()
        model.attention[-1].weight[0, 0] = 1.0

    segments = torch.stack(
        [torch.full((1, 8, 8), value) for value in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)]
    )
    owners = torch.tensor([0, 0, 0, 1, 1, 1])
    labels = torch.tensor([0.0, 1.0])
    loader = [(segments, owners, labels)]

    model.set_attention_weight_capture(True)
    with torch.no_grad():
        logits = model.forward_utterances(
            segments.to(device), owners.to(device), 2, segment_batch_size=2)
    captured = model.get_last_segment_attention_weights()
    assert logits.shape == (2, 1)
    assert captured.shape == (6,)
    for utterance_idx in range(2):
        assert torch.allclose(
            captured[owners.to(device) == utterance_idx].sum(),
            torch.ones((), device=device),
            atol=1e-6,
        )
    assert float(captured.max() - captured.min()) > 0.0
    model.set_attention_weight_capture(False)

    old_aggregation = Config.SEGMENT_AGGREGATION
    old_calibration = Config.CALIB_BATCHES
    old_forward_batch = Config.SEGMENT_FORWARD_BATCH
    old_progress = Config.FORCE_PROGRESS
    try:
        Config.SEGMENT_AGGREGATION = "attention"
        Config.CALIB_BATCHES = 1
        Config.SEGMENT_FORWARD_BATCH = 2
        Config.FORCE_PROGRESS = False
        target = model.backbone.features[0]
        pruner = AttentionAwareAFBPPruner(Config, [target])
        scores = pruner.compute_scores(model, loader, num_batches=1)
        assert target in scores
        assert scores[target].shape == (4,)
        assert torch.isfinite(scores[target]).all()
        assert torch.all(scores[target] >= 0) and torch.all(scores[target] <= 1)
        assert pruner.calibration_diagnostics["calibration_batches_used"] == 1
        assert pruner.calibration_diagnostics["calibration_utterances"] == 2
        assert 0.0 < pruner.calibration_diagnostics["mean_max_segment_weight"] <= 1.0
        assert 0.0 <= pruner.calibration_diagnostics[
            "mean_normalized_attention_entropy"
        ] <= 1.0
        assert model._capture_attention_weights is False
        assert model._last_segment_attention_weights is None

        # The experiment must fail loudly if someone accidentally points it at
        # a mean-pooling baseline instead of learned attention.
        mean_model = MeanEmbeddingPoolingEfficientNet(
            copy.deepcopy(model.backbone)
        ).to(device)
        mean_target = mean_model.backbone.features[0]
        rejected = False
        try:
            AttentionAwareAFBPPruner(Config, [mean_target]).compute_scores(
                mean_model, loader, num_batches=1)
        except TypeError:
            rejected = True
        assert rejected, "mean-embedding model was not rejected"
    finally:
        Config.SEGMENT_AGGREGATION = old_aggregation
        Config.CALIB_BATCHES = old_calibration
        Config.SEGMENT_FORWARD_BATCH = old_forward_batch
        Config.FORCE_PROGRESS = old_progress

    print("Attention-aware AFBP validation passed.")
    print(
        "Checked: registry, weighted moments, normalized learned weights, "
        "chunk alignment, gradients, finite scores, capture cleanup, and "
        "wrong-architecture rejection."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
