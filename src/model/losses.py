"""Dependency classification from GeneEffect residuals."""

from __future__ import annotations

import torch

from src.data.labels import DEPENDENCY_THRESHOLD


def dependency_logits(
    prediction: torch.Tensor,
    target: torch.Tensor,
    scale: torch.Tensor,
    gene_mean: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the dependency logit and measured label for each row."""
    logit = (DEPENDENCY_THRESHOLD - (gene_mean + prediction)) / scale
    label = ((gene_mean + target) < DEPENDENCY_THRESHOLD).float()
    return logit, label
