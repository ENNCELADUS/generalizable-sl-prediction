"""Within-screen CM-MIS ranking loss for deduplicated model scores."""

import torch
from torch import Tensor
from torch.nn.functional import softplus

from src.data.cm_mis import CMMISBatch


def cm_mis_pairwise_loss(
    pos_scores: Tensor, neg_scores: Tensor, batch: CMMISBatch
) -> Tensor:
    """Supply flat scores in unique_pos_ids and neg_ids order, respectively."""
    slot_losses = cm_mis_slot_losses(pos_scores, neg_scores, batch)
    weights = batch.mis_weights.to(slot_losses.device, slot_losses.dtype)
    return (weights * slot_losses).sum() / slot_losses.numel()


def cm_mis_slot_losses(
    pos_scores: Tensor, neg_scores: Tensor, batch: CMMISBatch
) -> Tensor:
    """Each slot's within-screen loss estimate, before its MIS weight, in slot order
    (the first ``batch.b_cov_t`` slots are the coverage stream)."""
    if (
        pos_scores.shape != batch.unique_pos_ids.shape
        or neg_scores.shape != batch.neg_ids.shape
    ):
        raise ValueError("expected one score per unique positive and sampled negative")
    if (
        not pos_scores.is_floating_point()
        or not neg_scores.is_floating_point()
        or pos_scores.device != neg_scores.device
    ):
        raise ValueError("scores must be floating point on the same device")
    device = pos_scores.device
    dtype = torch.promote_types(
        torch.float32, torch.promote_types(pos_scores.dtype, neg_scores.dtype)
    )
    pos = pos_scores.to(dtype)[batch.slot_to_unique_pos.to(device)]
    neg = neg_scores.to(dtype)
    weights = (batch.neg_weights * batch.neg_stratum_scales).to(device, dtype)
    offsets = batch.neg_offsets.tolist()
    slot_losses = torch.empty_like(pos)
    for s, (start, end) in enumerate(zip(offsets, offsets[1:])):
        slots = (batch.slot_to_screen == s).nonzero().flatten().to(device)
        pairs = softplus(neg[start:end] - pos[slots, None])
        slot_losses[slots] = (pairs * weights[start:end]).sum(dim=1)
    return slot_losses
