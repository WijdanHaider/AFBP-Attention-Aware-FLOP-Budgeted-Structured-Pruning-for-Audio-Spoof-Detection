"""Fast runtime validation for the full-utterance pooling implementation.

Run this once in the target Colab environment before the pilot. It uses random
inputs and never reads the dataset, feature cache, or experiment outputs.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from config import Config
from data import FullUtteranceDataset, collate_full_utterances, _evaluation_segments
from engine import forward_labeled_batch, set_seed
from models import build_model, get_afbp_target_convs
from pruners.l1_norm import L1NormPruner
import reporting
from resume_colab_experiment import load_dense_baseline


def _assert_finite(tensor: torch.Tensor, name: str) -> None:
    assert torch.isfinite(tensor).all(), f"{name} contains NaN/Inf"


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(31415)

    attention = build_model(
        "EffNetV2_S",
        pretrained=False,
        segment_aggregation="attention",
        attention_hidden_dim=16,
    ).to(device)
    mean_control = build_model(
        "EffNetV2_S",
        pretrained=False,
        segment_aggregation="mean_embedding",
    ).to(device)
    mean_control.backbone.load_state_dict(copy.deepcopy(attention.backbone.state_dict()))

    plain = build_model(
        "EffNetV2_S", pretrained=False, segment_aggregation="mean_logit"
    ).to(device)
    target_counts = {
        "plain": len(get_afbp_target_convs(plain)),
        "attention": len(get_afbp_target_convs(attention)),
        "mean_embedding": len(get_afbp_target_convs(mean_control)),
    }
    assert target_counts["plain"] > 0
    assert len(set(target_counts.values())) == 1, target_counts
    assert not any(
        isinstance(module, nn.Conv2d) for module in attention.attention.modules()
    ), "attention head unexpectedly entered the convolutional pruning scope"

    segments = torch.randn(6, 1, 64, 64, device=device)
    owners = torch.tensor([0, 0, 0, 1, 1, 1], device=device)
    labels = torch.tensor([0.0, 1.0], device=device)

    attention.eval()
    mean_control.eval()
    with torch.no_grad():
        attention_uniform = attention.forward_utterances(segments, owners, 2, 6)
        mean_uniform = mean_control.forward_utterances(segments, owners, 2, 6)
        assert attention_uniform.shape == (2, 1)
        assert torch.allclose(attention_uniform, mean_uniform, atol=1e-6, rtol=1e-5), (
            "zero-initialized attention is not equivalent to the matched uniform control"
        )
        chunked = attention.forward_utterances(segments, owners, 2, 2)
        assert torch.allclose(attention_uniform, chunked, atol=1e-5, rtol=1e-4), (
            "evaluation output changes with segment-forward chunk size"
        )
        permutation = torch.tensor([3, 0, 4, 1, 5, 2], device=device)
        permuted = attention.forward_utterances(
            segments[permutation], owners[permutation], 2, 6
        )
        assert torch.allclose(attention_uniform, permuted, atol=1e-6, rtol=1e-5), (
            "attention aggregation is not invariant to segment order"
        )
        embeddings = attention.encode_segments(segments)
        scores = attention.attention(embeddings).squeeze(1)
        for utterance_idx in range(2):
            weights = torch.softmax(scores[owners == utterance_idx], dim=0)
            assert torch.allclose(
                weights.sum(), torch.ones((), device=device), atol=1e-7
            ), "attention weights are not normalized within each utterance"
        _assert_finite(attention_uniform, "attention logits")

    previous_aggregation = Config.SEGMENT_AGGREGATION
    Config.SEGMENT_AGGREGATION = "attention"
    attention.train()
    attention.zero_grad(set_to_none=True)
    logits, returned_labels = forward_labeled_batch(
        attention, (segments.cpu(), owners.cpu(), labels.cpu()), device, 6
    )
    loss = nn.BCEWithLogitsLoss()(logits, returned_labels.unsqueeze(1))
    loss.backward()
    final_attention_grad = attention.attention[-1].weight.grad
    stem_grad = attention.backbone.features[0][0].weight.grad
    classifier_grad = attention.backbone.classifier[-1].weight.grad
    assert final_attention_grad is not None and final_attention_grad.abs().sum() > 0
    assert stem_grad is not None and stem_grad.abs().sum() > 0
    assert classifier_grad is not None and classifier_grad.abs().sum() > 0
    _assert_finite(final_attention_grad, "attention gradient")
    _assert_finite(stem_grad, "encoder gradient")
    _assert_finite(classifier_grad, "classifier gradient")
    Config.SEGMENT_AGGREGATION = previous_aggregation

    # Torch-Pruning traces the ordinary segment forward. Verify that pruning
    # the unchanged convolutional scope leaves utterance attention callable.
    pruned_attention = copy.deepcopy(attention).to(device).eval()
    pruned_targets = get_afbp_target_convs(pruned_attention)
    l1_pruner = L1NormPruner(Config, pruned_targets)
    pruned_attention = l1_pruner.prune(
        pruned_attention,
        example_inputs=Config.example_inputs().to(device),
    )
    with torch.no_grad():
        pruned_logits = pruned_attention.forward_utterances(
            segments, owners, 2, 3
        )
    assert pruned_logits.shape == (2, 1)
    _assert_finite(pruned_logits, "pruned attention logits")

    # Validate grouped training samples, short-utterance padding, and ownership.
    class TinyConfig:
        SEGMENT_FRAMES = 64
        SEGMENT_HOP = 64
        SEGMENT_AGGREGATION = "attention"
        TRAIN_SEGMENTS_PER_UTTERANCE = 4

    records = [{"filename": "long"}, {"filename": "short"}]
    cache = {
        "long": np.random.default_rng(1).normal(size=(64, 220)).astype(np.float32),
        "short": np.random.default_rng(2).normal(size=(64, 40)).astype(np.float32),
    }
    dataset = FullUtteranceDataset(
        records, np.asarray([0, 1]), cache, TinyConfig, training=True
    )
    long_group, _ = dataset[0]
    short_group, _ = dataset[1]
    assert long_group.shape == (4, 1, 64, 64)
    assert short_group.shape == (1, 1, 64, 64)
    flat, batch_owners, batch_labels = collate_full_utterances([dataset[0], dataset[1]])
    assert flat.shape == (5, 1, 64, 64)
    assert batch_owners.tolist() == [0, 0, 0, 0, 1]
    assert batch_labels.shape == (2,)
    eval_segments = _evaluation_segments(cache["long"], frames=64, hop=64)
    assert eval_segments.shape[0] == 4  # starts 0, 64, 128, and end-aligned 156

    # State-dict reconstruction must preserve the correct wrapper and outputs.
    attention.eval()
    mean_control.eval()
    with tempfile.TemporaryDirectory() as temporary:
        attention_path = Path(temporary) / "attention.pth"
        mean_path = Path(temporary) / "mean_embedding.pth"
        torch.save(attention.state_dict(), attention_path)
        torch.save(mean_control.state_dict(), mean_path)
        loaded_attention = load_dense_baseline(
            attention_path, "EffNetV2_S", device
        )
        loaded_mean = load_dense_baseline(mean_path, "EffNetV2_S", device)
        assert getattr(loaded_attention, "aggregation_name", None) == "attention"
        assert getattr(loaded_mean, "aggregation_name", None) == "mean_embedding"
        with torch.no_grad():
            expected = attention.forward_utterances(segments, owners, 2, 3)
            actual = loaded_attention.forward_utterances(segments, owners, 2, 3)
        assert torch.allclose(expected, actual, atol=1e-6, rtol=1e-5)

        # Dense-only rows created by an older run may contain JSON null for
        # reduction metrics. Final reporting must skip such non-numeric plot
        # points rather than fail after an expensive training run.
        legacy_dense = pd.DataFrame([
            {
                "variant": "EffNetV2_S",
                "method": "baseline",
                "auc": 0.9,
                "flops_reduction": None,
            }
        ])
        reporting.plot_metric_bars(
            legacy_dense,
            "EffNetV2_S",
            "flops_reduction",
            str(Path(temporary) / "legacy_flops.png"),
        )
        reporting.plot_tradeoff(
            legacy_dense,
            "EffNetV2_S",
            str(Path(temporary) / "legacy_tradeoff.png"),
        )

    print("Attention-pooling validation passed.")
    print(f"Device: {device}; pruning targets: {target_counts['attention']}")
    print(
        "Checked: matched control, gradients, order invariance, normalized "
        "weights, chunking, sampling, pruning, scope, checkpoints, reporting."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
