# ============================================================================
# models.py — EfficientNet-V2 construction, input/head adaptation, and the
#             single authoritative definition of the "prunable scope".
# ----------------------------------------------------------------------------
# The scope function `get_afbp_target_convs` reproduces EXACTLY the block-scan
# used by the original AFBP pruner in `train_1.py`. Every baseline pruner in
# this suite is restricted to the SAME set of convolutions, so the head-to-head
# comparison isolates the *importance criterion* rather than the layer scope.
# (Decision confirmed with the user: "Same scope as AFBP".)
# ============================================================================

from typing import Callable, Dict, List

import torch
import torch.nn as nn
import torchvision
from torchvision.models import (
    efficientnet_v2_s,
    efficientnet_v2_m,
    efficientnet_v2_l,
    EfficientNet_V2_S_Weights,
    EfficientNet_V2_M_Weights,
    EfficientNet_V2_L_Weights,
)


# ---- Variant registry ------------------------------------------------------
_MODEL_FNS: Dict[str, Callable] = {
    "EffNetV2_S": efficientnet_v2_s,
    "EffNetV2_M": efficientnet_v2_m,
    "EffNetV2_L": efficientnet_v2_l,
}

_WEIGHTS_MAP = {
    "EffNetV2_S": EfficientNet_V2_S_Weights.IMAGENET1K_V1,
    "EffNetV2_M": EfficientNet_V2_M_Weights.IMAGENET1K_V1,
    "EffNetV2_L": EfficientNet_V2_L_Weights.IMAGENET1K_V1,
}


class AttentionPoolingEfficientNet(nn.Module):
    """EfficientNet segment encoder with lightweight utterance attention.

    ``forward`` deliberately retains the ordinary one-segment EfficientNet
    contract used by Torch-Pruning, complexity measurement, and hardware
    benchmarking. ``forward_utterances`` is used by the full-utterance data
    path: it embeds all segments, learns a normalized weight inside each
    utterance, then classifies the weighted embedding once.
    """

    aggregation_name = "attention"

    def __init__(self, backbone: nn.Module, hidden_dim: int = 128):
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"attention hidden_dim must be positive, got {hidden_dim}")
        self.backbone = backbone
        embedding_dim = int(backbone.classifier[-1].in_features)
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )
        # Begin from uniform pooling and let the data move away from it. This
        # makes the architectural comparison less dependent on arbitrary
        # initial attention scores while preserving normal gradient learning.
        nn.init.zeros_(self.attention[-1].weight)
        self.attention_hidden_dim = int(hidden_dim)
        # Attention-aware pruning may request the normalized segment weights
        # produced by the most recent utterance forward. Capture is opt-in so
        # ordinary training/inference does not retain a graph-adjacent tensor
        # or change the serialized dense checkpoint.
        self._capture_attention_weights = False
        self._last_segment_attention_weights = None

    def set_attention_weight_capture(self, enabled: bool) -> None:
        """Enable/disable detached segment-weight capture for calibration."""
        self._capture_attention_weights = bool(enabled)
        if not enabled:
            self._last_segment_attention_weights = None

    def get_last_segment_attention_weights(self) -> torch.Tensor:
        """Return weights aligned with the flattened input segment order."""
        weights = self._last_segment_attention_weights
        if weights is None:
            raise RuntimeError(
                "No segment attention weights were captured. Enable capture "
                "before calling forward_utterances."
            )
        return weights

    def encode_segments(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Required by pruning/benchmark code, which operates on one 64-frame
        # segment and must remain identical to the historical EfficientNet path.
        return self.backbone(x)

    def forward_utterances(
        self,
        segments: torch.Tensor,
        owners: torch.Tensor,
        utterance_count: int,
        segment_batch_size: int,
    ) -> torch.Tensor:
        """Return one logit per utterance using learned segment weights."""
        embeddings = []
        for start in range(0, len(segments), segment_batch_size):
            embeddings.append(self.encode_segments(segments[start : start + segment_batch_size]))
        embeddings = torch.cat(embeddings, dim=0)
        scores = self.attention(embeddings).squeeze(1)

        pooled = []
        captured_weights = torch.empty_like(scores) if self._capture_attention_weights else None
        for utterance_idx in range(utterance_count):
            mask = owners == utterance_idx
            if not torch.any(mask):
                raise RuntimeError("A full-utterance batch contains an empty utterance")
            weights = torch.softmax(scores[mask], dim=0).unsqueeze(1)
            if captured_weights is not None:
                captured_weights[mask] = weights.squeeze(1).detach()
            pooled.append(torch.sum(weights * embeddings[mask], dim=0))
        if captured_weights is not None:
            # The tensor is detached deliberately: the pruner uses it only as
            # a statistical weight and must not introduce a second gradient
            # path through the attention head.
            self._last_segment_attention_weights = captured_weights.detach()
        pooled_embeddings = torch.stack(pooled, dim=0)
        return self.backbone.classifier(pooled_embeddings)


class MeanEmbeddingPoolingEfficientNet(nn.Module):
    """Matched uniform-pooling control for the attention architecture.

    It uses the same multi-segment training batches and utterance-level loss as
    attention, but assigns every segment equal weight. At evaluation (dropout
    disabled), this is mathematically equivalent to averaging linear segment
    logits while removing the one-segment-training confound.
    """

    aggregation_name = "mean_embedding"

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def encode_segments(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        return torch.flatten(x, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward_utterances(
        self,
        segments: torch.Tensor,
        owners: torch.Tensor,
        utterance_count: int,
        segment_batch_size: int,
    ) -> torch.Tensor:
        embeddings = []
        for start in range(0, len(segments), segment_batch_size):
            embeddings.append(self.encode_segments(segments[start : start + segment_batch_size]))
        embeddings = torch.cat(embeddings, dim=0)
        pooled = torch.zeros(
            (utterance_count, embeddings.shape[1]),
            device=embeddings.device,
            dtype=embeddings.dtype,
        )
        pooled.index_add_(0, owners, embeddings)
        counts = torch.bincount(owners, minlength=utterance_count).to(
            embeddings.dtype
        ).unsqueeze(1)
        if torch.any(counts == 0):
            raise RuntimeError("A full-utterance batch contains an empty utterance")
        return self.backbone.classifier(pooled / counts)


# ----------------------------------------------------------------------------
# Input / head modifiers — PRESERVED from train_1.py
# ----------------------------------------------------------------------------
def modify_first_layer(model):
    """Adapt the 3-channel stem to a single-channel (log-mel) input by summing
    the pretrained RGB kernels — identical to the original implementation."""
    first_conv = model.features[0][0]
    if isinstance(first_conv, nn.Conv2d):
        new_conv = nn.Conv2d(
            1,
            first_conv.out_channels,
            kernel_size=first_conv.kernel_size,
            stride=first_conv.stride,
            padding=first_conv.padding,
            bias=first_conv.bias is not None,
        )
        with torch.no_grad():
            new_conv.weight[:] = torch.sum(first_conv.weight, dim=1, keepdim=True)
            if first_conv.bias is not None:
                new_conv.bias[:] = first_conv.bias
        model.features[0][0] = new_conv
    return model


def modify_classifier(model, num_classes: int = 1):
    """Replace the ImageNet head with a single-logit binary classifier."""
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def build_model(
    variant_name: str,
    pretrained: bool = True,
    *,
    segment_aggregation: str = "mean_logit",
    attention_hidden_dim: int = 128,
):
    """Construct an adapted EfficientNet-V2 variant ready for spoof detection.

    Parameters
    ----------
    variant_name : one of {"EffNetV2_S", "EffNetV2_M", "EffNetV2_L"}
    pretrained   : load ImageNet weights (True) or random init (False, used by
                   the offline smoke test to avoid a network download).
    """
    if variant_name not in _MODEL_FNS:
        raise ValueError(f"Unknown variant '{variant_name}'. Choose from {list(_MODEL_FNS)}.")
    weights = _WEIGHTS_MAP[variant_name] if pretrained else None
    model = _MODEL_FNS[variant_name](weights=weights)
    model = modify_first_layer(model)
    model = modify_classifier(model, num_classes=1)
    if segment_aggregation == "attention":
        model = AttentionPoolingEfficientNet(model, hidden_dim=attention_hidden_dim)
    elif segment_aggregation == "mean_embedding":
        model = MeanEmbeddingPoolingEfficientNet(model)
    elif segment_aggregation != "mean_logit":
        raise ValueError(
            f"Unknown segment aggregation {segment_aggregation!r}; "
            "expected 'mean_logit', 'mean_embedding', or 'attention'"
        )
    return model


# ----------------------------------------------------------------------------
# Prunable scope — SINGLE SOURCE OF TRUTH
# ----------------------------------------------------------------------------
def get_afbp_target_convs(model) -> List[nn.Conv2d]:
    """Return the ordered list of convolutions that AFBP (and therefore every
    baseline) is allowed to prune along their OUTPUT-channel dimension.

    Logic mirrors `EfficientNetAFBP.compute_importance` from train_1.py:

      * FusedMBConv blocks  → prune the first (fused 3×3) conv's out channels,
        but ONLY when the block has ≥ 2 sub-layers (so the residual add and the
        projection remain consistent).
      * MBConv blocks       → prune the expansion (1×1) conv's out channels,
        ONLY when an expansion layer exists (kernel_size == (1, 1)).

    Pruning these *internal / expanded* channels is safe because they are not
    part of any residual connection: Torch-Pruning's dependency graph then
    propagates the cut to the block's BN, depthwise conv, squeeze-excite, and
    the projection conv's INPUT — exactly the coupled set the original AFBP
    rebuilt by hand.
    """
    targets: List[nn.Conv2d] = []
    for _, module in model.named_modules():
        class_name = module.__class__.__name__

        # --- FusedMBConv ---------------------------------------------------
        if "FusedMBConv" in class_name:
            if not hasattr(module, "block") or len(module.block) < 2:
                continue
            conv = module.block[0][0]
            if isinstance(conv, nn.Conv2d):
                targets.append(conv)

        # --- MBConv (standard, non-fused) ----------------------------------
        elif "MBConv" in class_name and "Fused" not in class_name:
            if not hasattr(module, "block") or len(module.block) == 0:
                continue
            first_layer = module.block[0][0]
            if (
                isinstance(first_layer, nn.Conv2d)
                and getattr(first_layer, "kernel_size", None) == (1, 1)
            ):
                targets.append(first_layer)

    return targets


def get_target_bns(model) -> Dict[nn.Conv2d, nn.BatchNorm2d]:
    """Map each target expansion conv to the BatchNorm that immediately follows
    it inside the same block (used by Network Slimming's γ criterion)."""
    mapping: Dict[nn.Conv2d, nn.BatchNorm2d] = {}
    for _, module in model.named_modules():
        class_name = module.__class__.__name__
        if "MBConv" not in class_name:  # covers both MBConv and FusedMBConv
            continue
        if not hasattr(module, "block") or len(module.block) == 0:
            continue
        conv = module.block[0][0]
        bn = module.block[0][1] if len(module.block[0]) > 1 else None
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            # Only include convs that are in the prunable scope.
            if "FusedMBConv" in class_name and len(module.block) < 2:
                continue
            if (
                "Fused" not in class_name
                and getattr(conv, "kernel_size", None) != (1, 1)
            ):
                continue
            mapping[conv] = bn
    return mapping
