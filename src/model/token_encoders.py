"""The two token encoders of the unified transformer backbone (design:
``docs/specs/2026-12-30-unified-transformer-backbone-design.md``, local). Each is a
stack of standard pre-norm transformer layers (``x_transformers.Encoder``) with
QK-norm, RMSNorm, a final norm and dropout. The numbers of layers, the width, the
number of program tokens and the dropout are arguments: the config has them
(``unified.encoders`` and ``model.width``).

``GeneTokenEncoder``: a gene is a gene token and one token for each of its sources;
the stack's output at the gene token is the gene vector.

``CellStateEncoder``: a line is the token of its mean cell and K program tokens, the
outputs of K learned tokens that read each other and the cells less their mean.

``StateOperator``: the state tokens of a line read each other and the perturbation
tokens (a "no gene" token and the gene token); the gene-in-line vector is the gene
vector plus a linear map of the change of the state against the pass without a gene.

Each has ``bf16`` (false): with it the stack runs in bfloat16 on a GPU (``half``) and
the output is float32. The Stack encoder has no such switch: its attention has a
softmax and three LayerNorms in each layer, which autocast keeps in float32, and the
casts around them made its pass larger in bfloat16 (5.8 against 4.7 GiB for 4 sets of
cells with the LoRA gradients, H20, 2026-12-31).
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from x_transformers import Encoder

HEADS = 4
#: The rate at which a gene with two or more sources loses one in a training step.
MOD_DROP = 0.15


def half(tensor: Tensor, on: bool) -> torch.autocast:
    """bfloat16 for the layers inside, on a GPU and when ``on``: their activations,
    which the backward pass keeps, have half the size. The weights and the caller's
    tensors stay float32."""
    return torch.autocast(
        tensor.device.type, dtype=torch.bfloat16, enabled=on and tensor.is_cuda
    )


def stack(width: int, depth: int, dropout: float, **more) -> Encoder:
    if width % HEADS:
        raise ValueError(f"the width of a stack: a multiple of {HEADS}")
    return Encoder(
        dim=width, depth=depth, heads=HEADS, attn_dim_head=width // HEADS,
        attn_qk_norm=True, use_rmsnorm=True, attn_dropout=dropout,
        ff_dropout=dropout, **more,
    )  # fmt: skip


def mod_drop(present: Tensor, rate: float) -> Tensor:
    """``present`` (genes, sources; bool) after each gene with two or more sources
    loses one of them, each as likely, at ``rate``. No gene loses its last source."""
    lose = (present.sum(dim=1) > 1) & (
        torch.rand(len(present), device=present.device) < rate
    )
    draws = torch.rand(present.shape, device=present.device)
    pick = draws.masked_fill(~present, -1.0).argmax(dim=1)
    return present & ~(F.one_hot(pick, present.shape[1]).bool() & lose[:, None])


class GeneTokenEncoder(nn.Module):
    """``GeneEncoder``'s call with a stack in place of the sum: the token of source
    ``m`` is ``W_m RMSNorm(x_m)`` plus a type embedding, an absent source is masked,
    and the output is the stack's at the gene token; zero for a gene without a
    source. No per-gene parameter."""

    bf16 = False

    def __init__(
        self, source_dims: Mapping[str, int], width: int, layers: int,
        dropout: float,
    ) -> None:  # fmt: skip
        super().__init__()
        self.width = width
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(nn.RMSNorm(dim), nn.Linear(dim, width))
                for name, dim in source_dims.items()
            }
        )
        # row 0: the gene token; then the type of each source
        self.kind = nn.Parameter(0.02 * torch.randn(len(source_dims) + 1, width))
        self.stack = stack(width, layers, dropout)

    def forward(
        self, vectors: Mapping[str, Tensor], present: Mapping[str, Tensor]
    ) -> Tensor:
        tokens = torch.stack(
            [layer(vectors[name]) for name, layer in self.projections.items()], dim=1
        )
        has = torch.stack([present[name] for name in self.projections], dim=1)
        some = has.any(dim=1)
        if self.training:
            has = mod_drop(has, MOD_DROP)
        gene = self.kind[0].expand(len(tokens), 1, -1)
        with half(tokens, self.bf16):
            out = self.stack(
                torch.cat([gene, tokens + self.kind[1:]], dim=1),
                mask=torch.cat([torch.ones_like(has[:, :1]), has], dim=1),
            )[:, 0].float()
        return out * some.unsqueeze(-1).to(out.dtype)


class CellStateEncoder(nn.Module):
    """The line tokens of a block of lines: the mean cell token, then ``programs``
    program tokens."""

    bf16 = False

    def __init__(
        self, cell_dim: int, width: int, programs: int, layers: int,
        dropout: float,
    ) -> None:  # fmt: skip
        super().__init__()
        self.project = nn.Sequential(nn.RMSNorm(cell_dim), nn.Linear(cell_dim, width))
        self.norm = nn.RMSNorm(width)
        self.latents = nn.Parameter(torch.randn(programs, width))
        self.stack = stack(width, layers, dropout, cross_attend=True)

    def forward(
        self, cells: Tensor, mask: Tensor, real: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """The tokens (lines, 1 + programs, width) and their mask of the padded
        ``cells`` (lines, k, cell_dim) where ``mask`` (lines, k) is true. A line
        without cells has no token; a line that is not ``real`` (lines, bool: its
        cells are pseudo-cells of one bulk profile) has its mean token alone. A
        masked token is zero."""
        y = self.project(cells.float())
        there = mask.unsqueeze(-1).to(y.dtype)
        mean = (y * there).sum(dim=1) / there.sum(dim=1).clamp_min(1)
        # the programs read the spread alone: the mean token holds the common part
        spread = (y - mean.unsqueeze(1)) * there
        with half(y, self.bf16):
            programs = self.stack(
                self.latents.expand(len(y), -1, -1), context=spread, context_mask=mask
            ).float()
        some = mask.any(dim=1)
        own = some if real is None else some & real
        keep = torch.cat([some[:, None], own[:, None].expand(-1, len(self.latents))], 1)
        tokens = torch.cat([self.norm(mean).unsqueeze(1), programs], dim=1)
        return tokens * keep.unsqueeze(-1).to(tokens.dtype), keep


class StateOperator(nn.Module):
    """``V(g, c) = p_g + W_e mean_k(F(Z_c ; [none, p_g]) - F(Z_c ; [none]))``: one
    stack ``F`` whose tokens are the state tokens ``Z_c``; each layer reads them, then
    the perturbation tokens. ``W_e`` starts at zero, so ``V = p_g`` at the start."""

    bf16 = False

    def __init__(self, width: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.none = nn.Parameter(0.02 * torch.randn(width))
        self.stack = stack(width, layers, dropout, cross_attend=True)
        self.out = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.out.weight)

    def change(self, p: Tensor, state: Tensor, mask: Tensor) -> Tensor:
        """The change of the state (lines, genes, k, width) that each gene of ``p``
        (genes, width) causes in each line of ``state`` (lines, k, width) where
        ``mask`` (lines, k) is true. A zero ``p`` (no gene) is not read: its pass is
        the pass without a gene, and its change is zero."""
        lines, k, width = state.shape
        genes = len(p)
        # a line without a state token reads one zero token: its change is not used
        seen = mask.clone()
        seen[:, 0] |= ~mask.any(dim=1)
        none = self.none.expand(lines, 1, -1)
        each = state[:, None].expand(-1, genes, -1, -1).reshape(-1, k, width)
        tokens = torch.stack(
            [self.none.expand(lines * genes, -1), p.repeat(lines, 1)], dim=1
        )
        has = p.ne(0).any(dim=-1)
        present = has.repeat(lines)
        # the gene pass keeps (lines * genes * k) tokens of every layer for the
        # backward pass
        with half(state, self.bf16):
            control = self.stack(state, context=none, mask=seen)
            after = self.stack(
                each,
                context=tokens,
                mask=seen[:, None].expand(-1, genes, -1).reshape(-1, k),
                context_mask=torch.stack([torch.ones_like(present), present], dim=1),
            )
        # in training the two passes have a dropout draw each: zero by the mask
        change = after.float().view(lines, genes, k, width) - control.float()[:, None]
        return change * has[None, :, None, None]

    def forward(self, p: Tensor, state: Tensor, mask: Tensor) -> Tensor:
        """``V`` (lines, genes, width); ``p`` in a line without a state token."""
        there = mask[:, None, :, None].to(state.dtype)
        change = (self.change(p, state, mask) * there).sum(dim=2)
        return p + self.out(change / there.sum(dim=2).clamp_min(1))
