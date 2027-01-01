"""The models of the unified SL multitask study: the gene-knowledge, cell-set model
(``src/model/sl_embedding.py``) in which SL ranking, GeneEffect and the measured
perturbation response train together from the first update. Design:
``docs/specs/2026-12-17-unified-sl-multitask-design.md`` §2 (local).

    phi(x, y) = [x + y ; x * y]
    z(g, c)   = u_g + A([u_g ; h_g(c)])                the adapter fusion

``shared``: SL, GeneEffect and the response read ``z``. SL is the head in two parts
on ``z`` and its reference, or a symmetric head on ``z`` alone (``SHARED_HEADS``);
GeneEffect the MLP readout; the response ``respond``.

``private``: each task ``t`` that the model has reads ``v_t = z + B_t(z)``, ``B_t``
one hidden layer of ``PRIVATE_HIDDEN`` with a zero last layer, so the untrained model
is the ``shared`` model. The SL head reads ``v_sl`` on the reference input too.

``pair``: the score keeps a part that reads the gene vectors alone, and each branch
``t`` of ``branches`` (``ge``, ``response``) has an adapter of its own:

    s0       = w . [phi(u_A, u_B) ; combinatorial]
    z_t      = u + A_t([u ; h])                         A_ge is the model's adapter
    p_t      = phi(z_tA, z_tB)         p0 = phi(u_A, u_B)
    q_t      = tanh(w_t . p_t + b_t)                    a bounded change, in logits
    gate_t   = sigmoid(G_t([p0 ; p_t]))                 with ``gate``
    s        = s0 + sum_t gate_t q_t                    (without gates: s0 + sum_t q_t)

``G_t`` has one hidden layer of ``GATE_HIDDEN``; its last weight starts at zero and
its bias at ``logit(GATE_START)``, so every gate starts at ``GATE_START``. The gates
do not sum to one. GeneEffect reads ``z_ge`` and the response ``z_response``. With
``detach`` the SL score reads ``p_t`` without a gradient into ``z_t``: SL trains
``w_t``, the gates and ``s0``, and the gene vectors through ``p0``. Without a branch
the score is ``s0``: no basal input.

``operator``: a gene is an operator on the state of a line, and one readout scores
every state (``docs/specs/2026-12-29-state-transition-operator-design.md``, local).
``Z_c`` is the state: the line's cell tokens (k, width), each plus the basal mean token.

    T(u_g, Z)[k] = Z[k] + tanh(a) M([u_g ; Z[k]])       M: the adapter's two layers
    f(Z)         = R(mean over k of Z[k])               R: the GeneEffect MLP readout
    Z_A = T(u_A, Z_c)      Z_AB = T(u_B, Z_A)           Z_BA = T(u_A, Z_B)
    GeneEffect   = f(Z_g) - f(Z_c)
    e            = (f(Z_AB) + f(Z_BA)) / 2 - (f(Z_A) + f(Z_B)) + f(Z_c)
    s            = -exp(t) e

``tanh(a)`` starts at ``GATE_START`` and ``t`` at 0; the last layer of ``M`` keeps an
ordinary start (a zero gate and a zero layer together have no gradient). ``a`` and
``t`` are the head parameters: the form has no pair head. A gene without a vector
leaves the state as it is, so its GeneEffect and the score of each of its pairs are
0. ``part = "lethality"`` makes the score ``-((f(Z_AB) + f(Z_BA)) / 2 - f(Z_c))``, the
main effects with the epistasis (a record; no loss reads it). With ``tokens`` (K) the
cells of a line are read by ``SetBlock``s in sets of ``SET_SIZE``: one block of
self-attention over the cell tokens, then K learned queries read them, and the
state is the mean of the K tokens over the sets (each with the weight of its cells).

The ``shared`` form can take the token encoders of the unified transformer backbone
(``src/model/token_encoders.py``; design:
``docs/specs/2026-12-30-unified-transformer-backbone-design.md``, local;
``encoders``). The gene vector is then the output of a stack at a gene token that
reads the tokens of the gene's sources, and there is no free deviation. The line's
tokens are the token of its mean cell and K program tokens that read the cells
less their mean; a bulk-only line has its mean cell token alone. The default's
query and adapter read these tokens, and the SL head has a flag input of zero.
With ``operator_layers`` a ``StateOperator`` is in the place of the query and the
adapter: the state tokens read the gene, and ``V`` is the gene vector plus a map
of the change of the state against a pass without a gene; a line without cells
has ``V = u``. With ``contrast`` the second half of the head input is
``D_A * D_B`` in the place of ``V_A * V_B``, where ``D_g`` is ``V`` of the gene less
the mean ``V`` of a fixed panel of genes in the same line (``PANEL`` genes with a
vector, one seeded draw); it is zero with a gene without a vector.

With ``line_contrast`` (no program token; design:
``docs/specs/2026-12-31-line-contrast-operator-design.md``, local) a line has one
state token ``h_c``. ``delta = F(u, h_c)``, with ``F`` the adapter, and the line
part is ``E = delta`` less its mean over the reference lines of the line
(``Line.reference``: lines of its kind of basal input), so a map of the gene alone
gives ``E = 0``; ``V = u + E``. The score is four linear terms: the static term
on ``[u_A + u_B ; u_A * u_B]``, a term on ``[E_A + E_B ; u_A * E_B + E_A * u_B]``,
and a term on ``E_A * E_B`` less its mean over the reference lines. The GeneEffect
readout is the gene-mean MLP on ``u`` and a linear map without a bias on ``E``.

A gene without a vector has a zero ``u`` and a zero ``z`` and ``v_t`` (the mask is
applied after each adapter, so no bias of an adapter reaches it). Every score is the
same for (A, B) and (B, A). Each module of this file starts from a stream of its own
(``PARTS``), so a layer that two models share starts the same in both at one seed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.model.sl_embedding import (
    STREAM,
    SYMMETRIC,
    TOKEN_FORMS,
    TWO_PART,
    GeneLineModel,
    Line,
    _apart,
    _fusion,
    _mlp,
)
from src.model.stack_encoder import SET_SIZE
from src.model.token_encoders import CellStateEncoder, GeneTokenEncoder, StateOperator

FORMS = ("shared", "private", "pair", "operator")
#: The SL heads of the ``shared`` form.
SHARED_HEADS = (*TWO_PART, *SYMMETRIC)
TASKS = ("sl", "ge", "response")
#: The branches of the ``pair`` form.
BRANCHES = ("ge", "response")
PRIVATE_HIDDEN, GATE_HIDDEN, RESPONSE_HIDDEN = 64, 32, 128
#: Of the token encoder: the heads of its blocks and the hidden width of its cell
#: token map (the default model's). Its sets hold ``SET_SIZE`` cells.
TOKEN_HEADS, TOKEN_HIDDEN = 4, 1024
#: The value of every gate of the untrained model.
GATE_START = 0.1
#: The genes of the contrast head's panel, and the seed of their draw (the same
#: panel for every seed of a study).
PANEL, PANEL_SEED = 512, 0
#: The stream of each module (``own_seed + STREAM * part``; the model's own use 11
#: and 12).
PARTS = {
    "private_sl": 13, "private_ge": 14, "private_response": 15,
    "branch_response": 16, "correction_ge": 17, "correction_response": 18,
    "gate_ge": 19, "gate_response": 20, "response": 21,
    "operator": 24, "cell_token": 25, "cell_block": 26, "pool": 27, "queries": 28,
    "gene_tokens": 29, "cell_state": 30, "transition": 31, "line_head": 32,
    "line_readout": 33,
}  # fmt: skip


def phi(x: Tensor, y: Tensor) -> Tensor:
    return torch.cat([x + y, x * y], dim=-1)


def _gate(width: int) -> nn.Sequential:
    gate = nn.Sequential(
        nn.Linear(4 * width, GATE_HIDDEN), nn.GELU(), nn.Linear(GATE_HIDDEN, 1)
    )
    nn.init.zeros_(gate[-1].weight)
    nn.init.constant_(gate[-1].bias, math.log(GATE_START / (1 - GATE_START)))
    return gate


class SetBlock(nn.Module):
    """One pre-norm block in which the tokens ``a`` read the set ``b``: attention in
    ``heads`` parts with QK-norm (unit queries and keys, and one learned temperature
    for each head), then a feed-forward layer of twice the width."""

    def __init__(self, width: int, heads: int = TOKEN_HEADS) -> None:
        super().__init__()
        self.heads = heads
        self.norm_a, self.norm_b, self.norm_ff = (nn.RMSNorm(width) for _ in range(3))
        self.q, self.k, self.v, self.out = (
            nn.Linear(width, width, bias=False) for _ in range(4)
        )
        # the scale of the cosines: 10 at the start
        self.temperature = nn.Parameter(torch.full((heads, 1, 1), math.log(10.0)))
        self.ff = nn.Sequential(
            nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width)
        )

    def forward(self, a: Tensor, b: Tensor, mask: Tensor) -> Tensor:
        """``a`` (rows, n, width) after it reads ``b`` (rows, m, width) where
        ``mask`` (rows, m) is true; a row with an empty set reads nothing."""

        def parts(t: Tensor) -> Tensor:  # (rows, n, width) -> (rows, heads, n, part)
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        b = self.norm_b(b)
        q = F.normalize(parts(self.q(self.norm_a(a))), dim=-1)
        k = F.normalize(parts(self.k(b)), dim=-1)
        logits = q @ k.transpose(-1, -2) * self.temperature.exp()
        some = mask.any(dim=1)
        safe = (mask | ~some[:, None])[:, None, None, :]
        read = logits.masked_fill(~safe, -torch.inf).softmax(dim=-1) @ parts(self.v(b))
        read = self.out(read.transpose(1, 2).flatten(-2))
        a = a + read * some[:, None, None].to(read.dtype)
        return a + self.ff(self.norm_ff(a))


class UnifiedModel(GeneLineModel):
    """``form``: one of ``FORMS`` (the module docstring). ``seed``: of the streams of
    this class's modules. ``private``: the tasks with a private adapter (the
    ``private`` form). ``branches``, ``gate``, ``detach``: of the ``pair`` form.
    ``tokens``: of the ``operator`` form, the number of cell-program tokens (0: the
    state is the line's own tokens). ``encoders``: of the ``shared`` form, None or the
    sizes of the two token encoders: ``gene_layers``, ``cell_layers``, ``programs``
    (the number of program tokens) and ``dropout``, and optionally
    ``operator_layers`` (the ``StateOperator``). ``contrast``: with ``encoders``,
    the centred pair term. ``response``: None, or the
    number of outputs of
    the response decoder and the number of source groups. The other arguments are
    ``GeneLineModel``'s: the adapter fusion, and the ``decoupled`` head (the
    ``linear`` head for the ``pair`` form, whose one layer is ``s0``; one of
    ``SHARED_HEADS`` for the ``shared`` form; the ``operator`` form has no pair head
    and needs the ``mlp`` readout)."""

    def __init__(
        self,
        *args,
        form: str,
        seed: int,
        private: Sequence[str] = (),
        branches: Sequence[str] = (),
        gate: bool = False,
        detach: bool = False,
        tokens: int = 0,
        encoders: Mapping[str, Any] | None = None,
        contrast: bool = False,
        response: tuple[int, int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        heads = {"pair": ("linear",), "operator": ("linear",), "shared": SHARED_HEADS}
        heads = heads.get(form, ("decoupled",))
        if (
            form not in FORMS
            or self.fusion_form != "adapter"
            or self.head_form not in heads
        ):
            raise ValueError(
                f"form: one of {FORMS}, with the adapter fusion and a head of {heads}"
            )
        if (form != "private" and private) or (
            form != "pair" and (branches or gate or detach)
        ):
            raise ValueError(
                "private adapters are of the private form; branches, gates and "
                "detach of the pair form"
            )
        if set(private) - set(TASKS) or set(branches) - set(BRANCHES):
            raise ValueError(f"private: of {TASKS}; branches: of {BRANCHES}")
        operator = form == "operator"
        if (tokens and not operator) or (operator and self.readout_form != "mlp"):
            raise ValueError("tokens: of the operator form, which has the mlp readout")
        if encoders is not None and form != "shared":
            raise ValueError("encoders: of the shared form")
        if encoders is not None and self.knowledge_form in TOKEN_FORMS:
            raise ValueError("encoders: no knowledge context that reads tokens")
        if contrast and (encoders is None or self.head_form not in TWO_PART):
            raise ValueError("contrast: with encoders and a head in two parts")
        #: the line-contrast operator (``effects``, ``head_score``)
        self.line_contrast = bool((encoders or {}).get("line_contrast"))
        if self.line_contrast and (
            contrast
            or encoders.get("operator_layers")
            or encoders["programs"]
            or self.head_form != "decoupled"
            or self.readout_form != "two_mlps"
        ):
            raise ValueError(
                "line_contrast: no program tokens, no operator_layers, no contrast, "
                "the decoupled head and the readout in two parts"
            )
        width = self.width

        def apart(name: str, build) -> nn.Module:
            return _apart(seed + STREAM * PARTS[name], build)

        #: the number of cell-program tokens (0: the line's own tokens)
        self.programs = int(tokens or (encoders or {}).get("programs", 0))
        #: the part of the operator form's score that ``head_score`` gives
        self.part = "epistasis"
        self.queries = self.operator_gate = self.score_scale = None
        if operator:
            self.head = nn.Sequential()  # the score reads the readout alone
            last = self.fusion["adapter"][-1]
            self.fusion["adapter"][-1] = apart(
                "operator", lambda: nn.Linear(last.in_features, width)
            )
            self.operator_gate = nn.Parameter(torch.tensor(math.atanh(GATE_START)))
            self.score_scale = nn.Parameter(torch.zeros(()))
        if tokens:
            cell_dim = self.cell_token[0].weight.shape[0]
            self.cell_token = apart("cell_token", lambda: nn.Sequential(
                nn.RMSNorm(cell_dim), nn.Linear(cell_dim, TOKEN_HIDDEN), nn.GELU(),
                nn.Linear(TOKEN_HIDDEN, width),
            ))  # fmt: skip
            self.cell_block = apart("cell_block", lambda: SetBlock(width))
            self.pool = apart("pool", lambda: SetBlock(width))
            self.queries = apart(
                "queries", lambda: nn.Parameter(0.02 * torch.randn(tokens, width))
            )

        self.cell_state = self.transition = None
        if encoders is not None:
            sizes, rate = encoders, float(encoders["dropout"])
            cell_dim = self.cell_token[0].weight.shape[0]
            # the encoder has the cell token map: the model's own is not read
            self.cell_token = nn.Identity()
            self.cell_state = apart("cell_state", lambda: CellStateEncoder(
                cell_dim, width, sizes["programs"], sizes["cell_layers"], rate
            ))  # fmt: skip
            dims = {
                name: getattr(self, f"vectors_{name}").shape[1]
                for name in self.source_names
            }
            self.gene_encoder = apart("gene_tokens", lambda: GeneTokenEncoder(
                dims, width, sizes["gene_layers"], rate
            ))  # fmt: skip
            self.deviation = None
            if encoders.get("operator_layers"):
                # the operator is in the place of the query and the adapter
                self.query, self.fusion = nn.Identity(), nn.ModuleDict()
                self.transition = apart("transition", lambda: StateOperator(
                    width, sizes["operator_layers"], rate
                ))  # fmt: skip
            if self.line_contrast:
                # one state token: no query. The static term keeps the first
                # layer of the decoupled head; the terms of the line part have
                # their own weights, and the residual readout is linear
                self.query = nn.Identity()
                self.head = nn.Sequential(self.head[0], *apart(
                    "line_head", lambda: nn.Sequential(
                        nn.Linear(2 * width, 1, bias=False),
                        nn.Linear(width, 1, bias=False),
                    )
                ))  # fmt: skip
                self.head_form = "line_contrast"
                self.geneeffect_head["residual"] = apart(
                    "line_readout", lambda: nn.Linear(width, 1, bias=False)
                )
        #: the second half of the head input is the centred product
        self.contrast = bool(contrast)
        #: a control (no refit): the second half of the head input is zero
        self.no_pair_term = False
        if contrast:
            has = torch.stack(
                [getattr(self, f"present_{name}") for name in self.source_names]
            ).any(dim=0).nonzero().flatten()  # fmt: skip
            order = torch.randperm(
                len(has), generator=torch.Generator().manual_seed(PANEL_SEED)
            )
            self.register_buffer("panel", has[order[:PANEL].to(has.device)])

        self.form, self.gated, self.detached = form, bool(gate), bool(detach)
        self.branches = tuple(t for t in BRANCHES if t in branches)
        self.private = nn.ModuleDict({
            t: apart(f"private_{t}", lambda: _mlp(width, PRIVATE_HIDDEN, width))
            for t in TASKS if t in private
        })  # fmt: skip
        # A_ge is ``fusion``: the adapter that every model of the study has
        hidden = kwargs.get("fusion_hidden")
        self.branch = nn.ModuleDict({
            t: apart(f"branch_{t}", lambda: _fusion("adapter", width, hidden))
            for t in self.branches if t != "ge"
        })  # fmt: skip
        self.correction = nn.ModuleDict({
            t: apart(f"correction_{t}", lambda: nn.Linear(2 * width, 1))
            for t in self.branches
        })  # fmt: skip
        self.gate = nn.ModuleDict({
            t: apart(f"gate_{t}", lambda: _gate(width))
            for t in self.branches if gate
        })  # fmt: skip
        outputs, groups = response or (0, 0)
        self.response_head = nn.ModuleDict() if response is None else apart(
            "response",
            lambda: nn.ModuleDict({
                "hidden": nn.Linear(width, RESPONSE_HIDDEN),
                "out": nn.Linear(RESPONSE_HIDDEN, outputs),
            }),
        )  # fmt: skip
        # zero at the start: the group changes nothing in the untrained decoder
        self.response_offset = (
            None if response is None
            else nn.Parameter(torch.zeros(groups, RESPONSE_HIDDEN))
        )  # fmt: skip
        #: the branch whose adapter ``fuse`` reads (``pair`` form)
        self.route = "ge"
        #: the branches left out of the score (a control; no refit)
        self.ablated: frozenset[str] = frozenset()
        #: a list: ``head_score`` adds the ``corrections`` of each call to it
        self.trace: list[dict[str, tuple[Tensor, Tensor | None]]] | None = None

    def head_parameters(self) -> list[nn.Parameter]:
        """The SL head: with the ``pair`` form, also the corrections and the gates;
        of the ``operator`` form, the gate and the scale of the score alone."""
        if self.form == "operator":
            return [self.operator_gate, self.score_scale]
        return [
            *super().head_parameters(),
            *self.correction.parameters(),
            *self.gate.parameters(),
        ]

    def basal_parameters(self) -> list[nn.Parameter]:
        more = [m for m in (self.cell_state, self.transition) if m is not None]
        return [*super().basal_parameters(), *(p for m in more for p in m.parameters())]

    def gene_vectors(self) -> Tensor:
        if self.deviation is None:  # the gene encoder of tokens: no free deviation
            return self.source_vectors()
        return super().gene_vectors()

    def tokens(
        self, expression, cells=None, mask=None, *args, real=None, **kwargs
    ) -> Line:
        if self.cell_state is not None:
            line = super().tokens(expression, None, None, *args, **kwargs)
            if cells is None:
                return line
            tokens, keep = self.cell_state(cells, mask, real)
            if line.cells is not None:  # the tokens of the context inputs
                tokens = torch.cat([tokens, line.cells], dim=1)
                keep = torch.cat([keep, line.mask], dim=1)
            return line._replace(cells=tokens, mask=keep)
        line = super().tokens(expression, cells, mask, *args, **kwargs)
        if not self.programs or line.cells is None:
            return line
        total, weight = 0.0, 0.0
        sets = zip(line.cells.split(SET_SIZE, dim=1), line.mask.split(SET_SIZE, dim=1))
        for x, m in sets:
            x = self.cell_block(x, x, m)
            z = self.pool(self.queries.expand(len(x), -1, -1), x, m)
            count = m.sum(dim=1)[:, None, None].to(z.dtype)
            total, weight = total + count * z, weight + count
        some = line.mask.any(dim=1, keepdim=True)
        return line._replace(
            cells=total / weight.clamp_min(1), mask=some.expand(-1, self.programs)
        )

    def state(self, line: Line) -> tuple[Tensor, Tensor]:
        """``Z_c`` of a block of lines (lines, k, width) and its mask (lines, k): each
        cell token plus the basal mean token; a line without cells has that token
        alone."""
        mean = line.mean.unsqueeze(1)
        if line.cells is None:
            return mean, torch.ones(len(mean), 1, dtype=torch.bool, device=mean.device)
        mask = line.mask.clone()
        mask[:, 0] |= ~line.mask.any(dim=1)
        return mean + line.cells * line.mask.unsqueeze(-1).to(mean.dtype), mask

    def act(self, u: Tensor, z: Tensor) -> Tensor:
        """``T(u, Z)``: ``u`` (..., width) and ``z`` (..., k, width) broadcast over
        the leading dimensions. A zero ``u`` (no gene) gives ``z``."""
        u, z = torch.broadcast_tensors(u[..., None, : self.width], z)
        step = self.fusion["adapter"](torch.cat([u, z], dim=-1))
        there = u.ne(0).any(dim=-1, keepdim=True).to(z.dtype)
        return z + torch.tanh(self.operator_gate) * step * there

    @staticmethod
    def pooled(z: Tensor, mask: Tensor) -> Tensor:
        """The mean of the tokens of ``z`` (..., k, width) in ``mask`` (..., k)."""
        mask = mask.unsqueeze(-1).to(z.dtype)
        return (z * mask).sum(dim=-2) / mask.sum(dim=-2)

    def transit(self, u: Tensor, line: Line) -> Tensor:
        """``V`` (lines, genes, width) of the ``StateOperator`` for the gene vectors
        ``u`` (genes, width) in a block ``line``; ``u`` in a line without cells, zero
        for a gene without a vector."""
        if line.cells is None:
            return u.expand(len(line.mean), -1, -1)
        v = self.transition(u, line.cells, line.mask)
        return v * u.ne(0).any(dim=-1, keepdim=True).to(v.dtype)

    @staticmethod
    def line_state(line: Line) -> Tensor:
        """``h_c`` of a block of lines (lines, width): the basal mean token plus the
        mean cell token; the ``mean`` of a block without cells, so a block
        ``Line(states)`` holds states."""
        return line.mean if line.cells is None else line.mean + line.cells[:, 0]

    def effects(self, p: Tensor, line: Line) -> tuple[Tensor, Tensor]:
        """The line part ``E`` (lines, genes, width) of the gene vectors ``p``
        (genes, width) in a block ``line``, and ``E`` in the lines of its
        ``reference`` (reference lines, genes, width; none without a reference).
        ``E = delta - centre``, with ``delta = F(p, h_c)`` (zero for a gene without
        a vector). In evaluation mode with a reference, the centre is the mean of
        ``delta`` over the reference lines. Else the block and the reference are
        the lines of one kind of one training step, and the centre of each line is
        the mean over the other lines, so the sum of ``E`` over those lines is
        zero. A line of the block without cells has no state: its ``E`` is zero."""

        def delta(block: Line) -> Tensor:
            h = self.line_state(block)[:, None].expand(-1, len(p), -1)
            out = self.fusion["adapter"](torch.cat([p.expand_as(h), h], dim=-1))
            return out * p.ne(0).any(dim=-1, keepdim=True).to(out.dtype)

        own, reference = delta(line), line.reference
        others = own[:0] if reference is None else delta(reference)
        if reference is not None and not self.training:
            centre = others.mean(dim=0)
            own, others = own - centre, others - centre
        else:
            every = torch.cat([own, others])
            if len(every) < 2:
                raise ValueError("the line contrast: two lines or more, or a reference")
            every = (every - every.mean(dim=0)) * (len(every) / (len(every) - 1))
            own, others = every[: len(own)], every[len(own) :]
        return (own if line.cells is not None else torch.zeros_like(own)), others

    def read(self, u, line, x=None, fixed=False) -> tuple[Tensor, Tensor]:
        """Of the ``operator`` form: the pooled state of each line (lines, 1, width)
        and the pooled state after each gene of ``u`` (lines, genes, width). With a
        ``StateOperator``: ``u`` (1, genes, width) and ``transit``. With the line
        contrast: ``u`` (1, genes, width) and ``u + E`` (``effects``)."""
        if self.line_contrast:
            u = u[..., : self.width]
            return u.unsqueeze(0), u + self.effects(u, line)[0]
        if self.transition is not None:
            u = u[..., : self.width]
            return u.unsqueeze(0), self.transit(u.detach() if fixed else u, line)
        if self.form != "operator":
            return super().read(u, line, x, fixed)
        z, mask = self.state(line)
        after = self.act(u.unsqueeze(0), z.unsqueeze(1))
        return self.pooled(z, mask).unsqueeze(1), self.pooled(after, mask.unsqueeze(1))

    def fuse(
        self,
        u: Tensor,
        h: Tensor,
        cells: Tensor | None = None,
        loading: Tensor | None = None,
    ) -> Tensor:
        if self.route == "ge":
            return super().fuse(u, h, cells, loading)
        return self._fused(self.branch[self.route], "adapter", u, h, loading)

    def own(self, task: str, gene: Tensor, v: Tensor) -> Tensor:
        """``v_t`` of ``v``: ``v`` itself for a task without a private adapter."""
        if task not in self.private:
            return v
        out = v + self.private[task](v)
        return out * gene.ne(0).any(dim=-1, keepdim=True).to(out.dtype)

    def represent(
        self, task: str, u: Tensor, line: Line, x: Mapping[str, Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        """``read`` on the adapter that ``task`` reads, before its private adapter."""
        self.route = task if task in self.branch else "ge"
        try:
            return self.read(u, line, x)
        finally:
            self.route = "ge"

    def gene_pair(self, u_a, u_b, line, x_a=None, x_b=None):
        width = self.width
        if self.transition is not None:
            both = torch.cat([u_a[..., :width], u_b[..., :width]])
            v_a, v_b = self.transit(both, line.block())[0].chunk(2)
            cell = torch.zeros_like(v_a)
        else:
            v_a, v_b, cell = super().gene_pair(u_a, u_b, line, x_a, x_b)
        return (
            self.own("sl", u_a[..., :width], v_a),
            self.own("sl", u_b[..., :width], v_b),
            cell,
        )

    def panel_vectors(self) -> Tensor:
        """The gene vectors of the panel (``PANEL``, width)."""
        names = self.source_names
        return self.gene_encoder(
            {n: getattr(self, f"vectors_{n}")[self.panel] for n in names},
            {n: getattr(self, f"present_{n}")[self.panel] for n in names},
        )

    def centred(self, v_a: Tensor, v_b: Tensor, line: Line, panel: Tensor) -> Tensor:
        """``D_A * D_B`` of rows (A, B) of one ``line``: each ``V`` less the mean
        ``V`` of the ``panel`` vectors in the line. Zero with a gene without a
        vector. Over the partners of the panel, its mean is zero for each gene."""
        centre = self.gene_pair(panel, panel, line)[0].mean(dim=0)
        there = v_a.ne(0).any(dim=-1, keepdim=True) & v_b.ne(0).any(
            dim=-1, keepdim=True
        )
        return (v_a - centre) * (v_b - centre) * there.to(v_a.dtype)

    def pair_terms(self, v_a, v_b, r_a, r_b, line) -> tuple[Tensor, Tensor]:
        if self.no_pair_term:
            return torch.zeros_like(v_a), torch.zeros_like(r_a)
        if not self.contrast:
            return super().pair_terms(v_a, v_b, r_a, r_b, line)
        panel = self.panel_vectors()
        return (
            self.centred(v_a, v_b, line, panel),
            self.centred(r_a, r_b, line.reference, panel),
        )

    def readout(self, gene: Tensor, v: Tensor) -> Tensor:
        if self.form == "operator":
            f = self.geneeffect_head["value"]
            return f(v) - f(gene)
        return super().readout(gene, self.own("ge", gene, v))

    def respond(self, gene: Tensor, v: Tensor, group: Tensor) -> Tensor:
        """The response decoder (rows, outputs) of ``represent("response", ...)`` at
        the rows' genes and lines, each row with its source ``group``. Only this
        decoder reads the group."""
        hidden = self.response_head["hidden"](self.own("response", gene, v))
        return self.response_head["out"](F.gelu(hidden + self.response_offset[group]))

    def corrections(
        self, u_a, u_b, line, x_a=None, x_b=None
    ) -> dict[str, tuple[Tensor, Tensor | None]]:
        """``q_t`` (rows,) and ``gate_t`` (None without gates) of each branch for
        rows (A, B) of one line."""
        width = self.width
        p0 = phi(u_a[..., :width], u_b[..., :width])
        out = {}
        for t in self.branches:
            self.route = t
            try:
                z_a, z_b, _ = super().gene_pair(u_a, u_b, line, x_a, x_b)
            finally:
                self.route = "ge"
            if self.detached:
                z_a, z_b = z_a.detach(), z_b.detach()
            p = phi(z_a, z_b)
            gate = None
            if self.gated:
                gate = torch.sigmoid(self.gate[t](torch.cat([p0, p], dim=-1)))
                gate = gate.squeeze(-1)
            out[t] = (torch.tanh(self.correction[t](p)).squeeze(-1), gate)
        return out

    def head_score(
        self, u_a, u_b, combinatorial, line, x_a=None, x_b=None, xr_a=None, xr_b=None
    ) -> Tensor:
        if self.form == "operator":
            z, mask = self.state(line.block())

            def f(state: Tensor) -> Tensor:
                return self.geneeffect_head["value"](self.pooled(state, mask))[..., 0]

            z_a, z_b = self.act(u_a, z), self.act(u_b, z)
            both = 0.5 * (f(self.act(u_b, z_a)) + f(self.act(u_a, z_b)))
            if self.part == "lethality":
                return -(both - f(z))
            e = both - (f(z_a) + f(z_b)) + f(z)
            # exactly 0 with a gene without a vector, not the rounding of the sum
            there = u_a.ne(0).any(dim=-1) & u_b.ne(0).any(dim=-1)
            return -torch.exp(self.score_scale) * e * there.to(e.dtype)
        if self.line_contrast:
            if line.reference is None:
                raise ValueError("the line contrast reads Line.reference")
            width, block = self.width, line.block()._replace(reference=line.reference)
            r_a, r_b = u_a[..., :width], u_b[..., :width]
            (e_a, o_a), (e_b, o_b) = self.effects(r_a, block), self.effects(r_b, block)
            e_a, e_b = e_a[0], e_b[0]
            # both changes in the line, less their mean over the reference lines
            q = e_a * e_b - (o_a * o_b).mean(dim=0)
            static = torch.cat([r_a + r_b, r_a * r_b], dim=-1)
            # the other inputs of the static term (the flag) are zero
            static = F.pad(static, (0, self.head[0].in_features - 2 * width))
            part = torch.cat([e_a + e_b, r_a * e_b + e_a * r_b], dim=-1)
            return (self.head[0](static) + self.head[1](part) + self.head[2](q))[:, 0]
        if self.cell_state is not None:  # the head has a flag input of zero
            combinatorial = torch.zeros_like(combinatorial)
        if self.form != "pair":
            return super().head_score(
                u_a, u_b, combinatorial, line, x_a, x_b, xr_a, xr_b
            )
        width = self.width
        p0 = phi(u_a[..., :width], u_b[..., :width])
        parts = [p0, combinatorial.unsqueeze(-1).to(p0.dtype)]
        if self.subgroups:
            # the head's place of the two spread terms: zero without a basal input
            parts[1:1] = [p0.new_zeros(len(p0), 2 * width)]
        score = self.head[0](torch.cat(parts, dim=-1)).squeeze(-1)
        corrections = self.corrections(u_a, u_b, line, x_a, x_b)
        if self.trace is not None:
            self.trace.append(corrections)
        for t, (q, gate) in corrections.items():
            if t not in self.ablated:
                score = score + (q if gate is None else gate * q)
        return score
