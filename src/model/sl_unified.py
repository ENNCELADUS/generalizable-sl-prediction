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

A gene without a vector has a zero ``u`` and a zero ``z`` and ``v_t`` (the mask is
applied after each adapter, so no bias of an adapter reaches it). Every score is the
same for (A, B) and (B, A). Each module of this file starts from a stream of its own
(``PARTS``), so a layer that two models share starts the same in both at one seed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.model.sl_embedding import (
    STREAM,
    SYMMETRIC,
    GeneLineModel,
    Line,
    _apart,
    _fusion,
    _mlp,
)

FORMS = ("shared", "private", "pair")
#: The SL heads of the ``shared`` form.
SHARED_HEADS = ("decoupled", *SYMMETRIC)
TASKS = ("sl", "ge", "response")
#: The branches of the ``pair`` form.
BRANCHES = ("ge", "response")
PRIVATE_HIDDEN, GATE_HIDDEN, RESPONSE_HIDDEN = 64, 32, 128
#: The value of every gate of the untrained model.
GATE_START = 0.1
#: The stream of each module (``own_seed + STREAM * part``; the model's own use 11
#: and 12).
PARTS = {
    "private_sl": 13, "private_ge": 14, "private_response": 15,
    "branch_response": 16, "correction_ge": 17, "correction_response": 18,
    "gate_ge": 19, "gate_response": 20, "response": 21,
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


class UnifiedModel(GeneLineModel):
    """``form``: one of ``FORMS`` (the module docstring). ``seed``: of the streams of
    this class's modules. ``private``: the tasks with a private adapter (the
    ``private`` form). ``branches``, ``gate``, ``detach``: of the ``pair`` form.
    ``response``: None, or the number of outputs of the response decoder and the
    number of source groups. The other arguments are ``GeneLineModel``'s: the adapter
    fusion, and the ``decoupled`` head (the ``linear`` head for the ``pair`` form,
    whose one layer is ``s0``; one of ``SHARED_HEADS`` for the ``shared`` form)."""

    def __init__(
        self,
        *args,
        form: str,
        seed: int,
        private: Sequence[str] = (),
        branches: Sequence[str] = (),
        gate: bool = False,
        detach: bool = False,
        response: tuple[int, int] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        heads = {"pair": ("linear",), "shared": SHARED_HEADS}.get(form, ("decoupled",))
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
        width = self.width

        def apart(name: str, build) -> nn.Module:
            return _apart(seed + STREAM * PARTS[name], build)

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
        """The SL head: with the ``pair`` form, also the corrections and the gates."""
        return [
            *super().head_parameters(),
            *self.correction.parameters(),
            *self.gate.parameters(),
        ]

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
        v_a, v_b, cell = super().gene_pair(u_a, u_b, line, x_a, x_b)
        width = self.width
        return (
            self.own("sl", u_a[..., :width], v_a),
            self.own("sl", u_b[..., :width], v_b),
            cell,
        )

    def readout(self, gene: Tensor, v: Tensor) -> Tensor:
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
