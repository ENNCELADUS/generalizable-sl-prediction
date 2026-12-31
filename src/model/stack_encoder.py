"""Stack-Large's embedding path as a module that trains (SL protocol §21): the gene
map, the position embedding and the attention layers of a Stack model ("Stack:
In-Context Learning of Single-Cell Biology", Arc Institute; package ``arc-stack``),
without the output MLP of its pretraining loss. It reads the raw counts of sets of
cells on Stack's gene list and gives each cell's embedding, as
``hpc/stack/embed_lines.py`` computes it for the frozen cache.

``train`` names what trains: ``lora``, a LoRA of rank ``rank`` on the ``qkv`` and
``proj`` layers of the attention inside a cell and between the cells of a set
(``peft``; the second factor starts at zero, so the untrained module is the
pretrained one), every other weight frozen; ``full``, every weight. ``trained`` holds
those parameters.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import Tensor, nn

SET_SIZE = 256
CHECKPOINT = "bc_large.ckpt"
TRAIN = ("lora", "full")


def half(tensor: Tensor, on: bool) -> torch.autocast:
    """bfloat16 for the layers inside, on a GPU and when ``on``: their activations,
    which the backward pass keeps, have half the size. The weights and the caller's
    tensors stay float32."""
    return torch.autocast(
        tensor.device.type, dtype=torch.bfloat16, enabled=on and tensor.is_cuda
    )


def line_sets(cells: int, rng: np.random.Generator) -> np.ndarray:
    """The sets of a line of ``cells`` cells (sets x 256 cell rows): consecutive chunks
    of 256 in the stored order. The rest of r < 256 cells is read in the last 256
    cells of the line; a line of fewer than 256 cells holds its cells, then 256 - r
    draws with replacement from them."""
    full = cells // SET_SIZE
    sets = list(np.arange(full * SET_SIZE).reshape(full, SET_SIZE))
    rest = np.arange(full * SET_SIZE, cells)
    if len(rest) and full:
        sets.append(np.arange(cells - SET_SIZE, cells))
    elif len(rest):
        fill = rng.choice(rest, size=SET_SIZE - len(rest), replace=True)
        sets.append(np.concatenate([rest, fill]))
    return np.stack(sets)


def first_copies(rows: np.ndarray, ids: np.ndarray, cells: int) -> np.ndarray:
    """One row of each cell (cells x width) from the set rows of ``ids``: the first
    copy of a cell."""
    out = np.empty((cells, rows.shape[1]), rows.dtype)
    out[ids[::-1]] = rows[::-1]  # the last write is the first copy
    return out


class StackEncoder(nn.Module):
    """``model``: a Stack model (``_reduce_and_tokenize``, ``_run_attention_layers``;
    its ``output_mlp`` is removed). With ``bf16`` the attention layers run in
    bfloat16 on a GPU (``half``); the count tokens and the output are float32."""

    bf16 = False

    def __init__(self, model: nn.Module, train: str, rank: int | None) -> None:
        super().__init__()
        if train not in TRAIN:
            raise ValueError(f"encoder.train: one of {TRAIN}, not {train!r}")
        if hasattr(model, "output_mlp"):
            del model.output_mlp
        if train == "lora":
            from peft import LoraConfig, inject_adapter_in_model

            model = inject_adapter_in_model(
                LoraConfig(r=int(rank), lora_alpha=int(rank), lora_dropout=0.0,
                           bias="none", target_modules=["qkv", "proj"]),
                model,
            )  # fmt: skip
        self.model = model
        self.trained = [
            parameter for name, parameter in model.named_parameters()
            if train == "full" or "lora_" in name
        ]  # fmt: skip
        if not self.trained:
            raise ValueError("encoder.train: lora found no qkv or proj layer")

    def forward(self, counts: Tensor) -> Tensor:
        """Raw counts (sets, cells, genes) to each cell's embedding (sets, cells,
        width)."""
        tokens = self.model._reduce_and_tokenize(torch.log1p(counts))
        with half(tokens, self.bf16):
            out = self.model._run_attention_layers(tokens)
        return out.reshape(*counts.shape[:2], -1).float()


def load_stack(
    weights: Path, train: str, rank: int | None, device: torch.device
) -> StackEncoder:
    """Stack-Large from ``<weights>/bc_large.ckpt`` (a strict load), with Stack's site
    directory on ``PYTHONPATH`` (hpc/README.md)."""
    from stack.model_loading import load_model_from_checkpoint
    from stack.modules import attention

    # Autocast gives a softmax a float32 output, and the product with the bfloat16
    # values then keeps a second copy of the attention: 5.7 GiB for 4 sets of cells
    # against 4.7 in float32. With the dtype of its input the pass holds 2.6 GiB, and
    # a float32 pass does not change. ``F.softmax`` is the one use of ``F`` there.
    attention.F = SimpleNamespace(
        softmax=lambda scores, dim: torch.softmax(scores, dim=dim, dtype=scores.dtype)
    )

    model = load_model_from_checkpoint(
        str(Path(weights) / CHECKPOINT), device=device, strict=True
    )
    return StackEncoder(model, train, rank).to(device)
