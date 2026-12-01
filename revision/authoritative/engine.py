# ============================================================================
# engine.py — Training, prediction, reproducibility, calibration, and the
#             shared Torch-Pruning structured-pruning executor.
# ----------------------------------------------------------------------------
# Structured baselines produce per-channel importance vectors (higher == keep)
# for convolutions in the shared AFBP scope. Most methods remove the lowest
# `TARGET_SPARSITY` fraction independently per convolution; methods whose
# published rule is global (Network Slimming) use one threshold across the
# complete scope. Both routes end in `structured_prune_by_indices`, where
# Torch-Pruning propagates every coupled cut (BN, depthwise conv,
# squeeze-excite, projection input).
# ============================================================================

import copy
import random
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

import torch_pruning as tp

from config import Config


# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
def set_seed(seed: int = Config.RANDOM_STATE):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic cuDNN where feasible (kept non-fatal for speed-sensitive ops).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ----------------------------------------------------------------------------
# Training / prediction — PRESERVED from train_1.py (BCEWithLogitsLoss, AdamW,
# best-Val-AUC checkpointing). Returns the best-AUC weights and the history.
# ----------------------------------------------------------------------------
def forward_labeled_batch(
    model,
    batch,
    device,
    segment_batch_size=None,
):
    """Forward a conventional batch or a variable-segment utterance batch.

    A full-utterance batch is ``(segments, owners, labels)``. ``segments`` is
    flattened across utterances and ``owners`` maps each segment back to its
    utterance. Depending on ``Config.SEGMENT_AGGREGATION``, segment logits are
    mean-pooled or a model-owned attention head aggregates segment embeddings.
    In either case each source utterance contributes exactly one BCE target.
    """
    if len(batch) == 2:
        x, y = batch
        return model(x.to(device)), y.to(device)
    if len(batch) != 3:
        raise ValueError(f"Unexpected evaluation batch with {len(batch)} fields")

    segments, owners, y = batch
    owners = owners.to(device)
    if segment_batch_size is None:
        segment_batch_size = Config.SEGMENT_FORWARD_BATCH
    segment_batch_size = max(1, int(segment_batch_size))
    if Config.SEGMENT_AGGREGATION in {"attention", "mean_embedding"}:
        forward_utterances = getattr(model, "forward_utterances", None)
        if forward_utterances is None:
            raise TypeError(
                "Utterance embedding aggregation requested, but the model has no "
                "forward_utterances method"
            )
        logits = forward_utterances(
            segments.to(device), owners, len(y), segment_batch_size
        )
        return logits, y.to(device)

    segment_logits = []
    for start in range(0, len(segments), segment_batch_size):
        segment_logits.append(model(segments[start : start + segment_batch_size].to(device)))
    logits = torch.cat(segment_logits, dim=0)
    if logits.ndim == 1:
        logits = logits.unsqueeze(1)

    utterance_count = len(y)
    pooled = torch.zeros(
        (utterance_count, logits.shape[1]), device=logits.device, dtype=logits.dtype
    )
    pooled.index_add_(0, owners, logits)
    counts = torch.bincount(owners, minlength=utterance_count).to(logits.dtype).unsqueeze(1)
    if torch.any(counts == 0):
        raise RuntimeError("A full-utterance evaluation batch contains an empty utterance")
    return pooled / counts, y.to(device)


def train_model(model, train_loader, val_loader, epochs, lr, device=Config.DEVICE,
                extra_loss_fn=None):
    """Train `model`. `extra_loss_fn(model) -> scalar tensor` lets a pruner add
    a regulariser (used by Network Slimming's BN-γ L1 sparsity pass)."""
    model.to(device)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    best_auc = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    history = {"loss": [], "val_loss": [], "auc": [], "val_auc": []}

    for ep in range(epochs):
        model.train()
        t_loss = 0.0
        # ``disable=None`` keeps the interactive bar in a real terminal but
        # suppresses it when output is piped through the Colab resume wrapper.
        # Without this, every carriage-return refresh becomes a new notebook
        # output line.  The existing one-line epoch summary remains visible.
        pbar = tqdm(
            train_loader,
            desc=f"Epoch {ep + 1}/{epochs} [Train]",
            leave=False,
            disable=False if Config.FORCE_PROGRESS else None,
            mininterval=Config.PROGRESS_MININTERVAL,
            dynamic_ncols=True,
        )
        for batch in pbar:
            opt.zero_grad()
            out, y = forward_labeled_batch(model, batch, device)
            y = y.unsqueeze(1)
            loss = crit(out, y)
            if extra_loss_fn is not None:
                loss = loss + extra_loss_fn(model)
            loss.backward()
            opt.step()
            t_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        v_preds, v_targs = [], []
        v_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                out, y = forward_labeled_batch(model, batch, device)
                y = y.unsqueeze(1)
                v_loss += crit(out, y).item()
                v_preds.extend(torch.sigmoid(out).cpu().numpy())
                v_targs.extend(y.cpu().numpy())

        fpr, tpr, _ = roc_curve(v_targs, v_preds)
        epoch_val_auc = auc(fpr, tpr)
        history["loss"].append(t_loss / len(train_loader))
        history["val_loss"].append(v_loss / len(val_loader))
        history["val_auc"].append(epoch_val_auc)
        history["auc"].append(epoch_val_auc)

        if epoch_val_auc > best_auc:
            best_auc = epoch_val_auc
            best_weights = copy.deepcopy(model.state_dict())
        print(f"  Epoch {ep + 1} | Val AUC: {epoch_val_auc:.4f}")

    model.load_state_dict(best_weights)
    return model, history


@torch.no_grad()
def predict_full(model, prediction_source, device=Config.DEVICE,
                 batch_size=Config.BATCH_SIZE):
    """Predict fixed tensors or full-utterance segmented DataLoaders.

    The returned vector always contains one probability per utterance.  This
    preserves the existing metrics/statistics file format and paired test-set
    alignment used by the rest of the project.
    """
    model.eval()
    if isinstance(prediction_source, DataLoader):
        loader = prediction_source
    else:
        ds = torch.utils.data.TensorDataset(prediction_source)
        loader = DataLoader(ds, batch_size=batch_size)
    preds = []
    for batch in tqdm(
        loader,
        desc="Predicting",
        leave=False,
        disable=False if Config.FORCE_PROGRESS else None,
        mininterval=Config.PROGRESS_MININTERVAL,
        dynamic_ncols=True,
    ):
        if len(batch) == 1:
            out = model(batch[0].to(device))
        else:
            out, _ = forward_labeled_batch(model, batch, device)
        preds.extend(torch.sigmoid(out).cpu().numpy())
    return np.array(preds).flatten()


# ----------------------------------------------------------------------------
# Calibration helpers shared by data-dependent pruners
# ----------------------------------------------------------------------------
def accumulate_weight_gradients(model, loader, num_batches, device=Config.DEVICE,
                                create_graph=False):
    """Run forward+backward over `num_batches` and return summed |grad| context.

    Leaves each parameter's `.grad` populated with the ACCUMULATED gradient
    (summed across batches) so first-order criteria (Taylor, SNIP) can read
    `p.grad` directly. Returns the number of batches actually used.
    """
    crit = nn.BCEWithLogitsLoss()
    model.to(device).eval()
    model.zero_grad(set_to_none=True)

    used = 0
    for batch in loader:
        if used >= num_batches:
            break
        out, y = forward_labeled_batch(model, batch, device)
        y = y.unsqueeze(1)
        loss = crit(out, y)
        loss.backward(create_graph=create_graph)
        used += 1
    return used


# ----------------------------------------------------------------------------
# The shared structured-pruning executor
# ----------------------------------------------------------------------------
def structured_prune_by_scores(
    model: nn.Module,
    scores: Dict[nn.Conv2d, torch.Tensor],
    ratio: float,
    example_inputs: torch.Tensor,
    round_to: int = 1,
) -> nn.Module:
    """Prune `model` IN PLACE using per-conv importance vectors.

    Parameters
    ----------
    model          : the model to prune (caller passes a fresh deep copy).
    scores         : {conv_module: 1-D importance tensor of length out_channels}.
                     Higher score == more important == KEEP. Must be keyed by
                     modules that belong to `model`.
    ratio          : fraction of output channels to remove per conv (0.40).
    example_inputs : dummy tensor for dependency-graph tracing.
    round_to       : round the kept-channel count to a multiple of this value
                     (1 = exact, matching the original AFBP behaviour).

    Returns the same `model` object, now structurally smaller.
    """
    prune_indices: Dict[nn.Conv2d, List[int]] = {}
    for conv, score in scores.items():
        n = conv.out_channels
        score = torch.as_tensor(score).detach().float().flatten()
        if score.numel() != n:
            # Defensive: skip mis-shaped score vectors rather than corrupt model.
            continue

        n_keep = max(1, int(round(n * (1.0 - ratio))))
        if round_to > 1:
            n_keep = max(round_to, (n_keep // round_to) * round_to)
        n_prune = n - n_keep
        if n_prune <= 0:
            continue

        # Lowest-importance output channels are removed.
        prune_indices[conv] = torch.argsort(score)[:n_prune].tolist()

    return structured_prune_by_indices(
        model,
        prune_indices,
        example_inputs,
        description=f"per-layer ratio={ratio:.2f}",
    )


def structured_prune_by_global_scores(
    model: nn.Module,
    scores: Dict[nn.Conv2d, torch.Tensor],
    ratio: float,
    example_inputs: torch.Tensor,
) -> nn.Module:
    """Globally prune the lowest-scoring channels across ``scores``.

    Unlike :func:`structured_prune_by_scores`, ``ratio`` is applied once to
    the union of all supplied channels. At least one output channel is retained
    in every convolution so the resulting graph remains valid. This is used by
    criteria such as Network Slimming whose published pruning rule is based on
    one global threshold rather than a fixed quota in every layer.
    """
    candidates = []
    capacities: Dict[nn.Conv2d, int] = {}
    total_channels = 0

    for conv, score in scores.items():
        n = conv.out_channels
        score = torch.as_tensor(score).detach().float().cpu().flatten()
        if score.numel() != n:
            raise ValueError(
                f"Score length {score.numel()} does not match {n} output "
                f"channels for {conv!r}"
            )
        capacities[conv] = max(0, n - 1)
        total_channels += n
        candidates.extend((float(value), conv, idx) for idx, value in enumerate(score))

    requested = int(round(total_channels * ratio))
    requested = min(requested, sum(capacities.values()))
    candidates.sort(key=lambda item: item[0])

    prune_indices: Dict[nn.Conv2d, List[int]] = {conv: [] for conv in scores}
    selected = 0
    for _, conv, idx in candidates:
        if selected >= requested:
            break
        if len(prune_indices[conv]) >= capacities[conv]:
            continue
        prune_indices[conv].append(idx)
        selected += 1

    prune_indices = {conv: idxs for conv, idxs in prune_indices.items() if idxs}
    return structured_prune_by_indices(
        model,
        prune_indices,
        example_inputs,
        description=(
            f"global ratio={ratio:.2f}, channels={selected}/{total_channels}"
        ),
    )


def structured_prune_by_indices(
    model: nn.Module,
    prune_indices: Dict[nn.Conv2d, List[int]],
    example_inputs: torch.Tensor,
    description: str = "explicit channel selection",
) -> nn.Module:
    """Structurally remove explicit output-channel indices in place."""
    device = next(model.parameters()).device
    example_inputs = example_inputs.to(device)
    model.eval()

    DG = tp.DependencyGraph().build_dependency(model, example_inputs=example_inputs)

    pruned_blocks = 0
    pruned_channels = 0
    for conv, raw_idxs in prune_indices.items():
        prune_idxs = sorted(set(int(idx) for idx in raw_idxs))
        if not prune_idxs:
            continue
        if prune_idxs[0] < 0 or prune_idxs[-1] >= conv.out_channels:
            raise IndexError(
                f"Invalid pruning indices for convolution with "
                f"{conv.out_channels} output channels: {prune_idxs}"
            )

        group = DG.get_pruning_group(conv, tp.prune_conv_out_channels, idxs=prune_idxs)
        if DG.check_pruning_group(group):
            group.prune()
            pruned_blocks += 1
            pruned_channels += len(prune_idxs)

    print(
        f"    [engine] structurally pruned {pruned_channels} channels across "
        f"{pruned_blocks} blocks ({description})."
    )
    return model


def collect_scope_convs(model, target_convs: List[nn.Conv2d]):
    """Utility: given a list of target conv references, keep only those still
    present in the (possibly rebuilt) model graph. Returns the filtered list."""
    present = set(id(m) for _, m in model.named_modules())
    return [c for c in target_convs if id(c) in present]
