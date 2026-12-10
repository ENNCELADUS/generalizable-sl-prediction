"""The second-order modules of GI pretraining (design
``docs/specs/2026-12-08-sl-second-order-pretraining-design.md`` §5.3–§5.4): the static
pair encoder (``z_pair``, symmetric in the two genes), the local-network context
encoder (``Delta z_ctx``, zero at the reference input), their two losses, and the
term that stage two adds to the SL score (§5.5, ``SecondOrderTerm``).

A positive target is SL (a negative GI). Strata: ``0 = comb_paralog``,
``1 = comb_other``, ``2 = anchor``. Node roles: ``0 = pair_member/anchor``,
``1 = target``, ``2 = paralog``, ``3 = complex``, ``4 = reporter``."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.model.stage_one import GeneEncoder

PAIR_WIDTH = 64
CONTEXT_WIDTH = 32
ROLES = 5
STRATA = 3
#: the width of the role and stratum embeddings
EMBED = 16
#: The gene-level table of a line (``Line.genes``) that the context encoder's node
#: tokens read: (genes + 1, 35), the last row "no gene".
GI_NODES = "gi_nodes"


def _mlp(inputs: int, width: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inputs, width), nn.GELU(), nn.Linear(width, out))


class StaticPairEncoder(nn.Module):
    """``z_pair(A, B) = z_pair(B, A)``: a ``GeneEncoder`` of width 64 over the frozen
    gene sources (no per-gene parameter, so an unseen gene encodes), the symmetric pair
    features ``[u_A + u_B ; |u_A - u_B| ; u_A * u_B ; LayerNorm(e_AB)]`` and a residual
    MLP; one linear head per GI source on the shared ``z_pair``."""

    def __init__(
        self, sources: Mapping[str, int], relations: int, heads: Mapping[str, int]
    ) -> None:
        super().__init__()
        self.genes = GeneEncoder(sources, PAIR_WIDTH)
        self.relation_norm = nn.LayerNorm(relations)
        self.inp = nn.Linear(3 * PAIR_WIDTH + relations, PAIR_WIDTH)
        self.block = nn.Sequential(
            nn.LayerNorm(PAIR_WIDTH),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(PAIR_WIDTH, PAIR_WIDTH),
        )
        self.out_norm = nn.LayerNorm(PAIR_WIDTH)
        # S4 regresses 64 response PCs from 64 features: dropout against fitting noise
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Dropout(0.3), nn.Linear(PAIR_WIDTH, width))
                if name == "S4"
                else nn.Linear(PAIR_WIDTH, width)
                for name, width in heads.items()
            }
        )

    def gene(self, sources: Mapping[str, tuple[Tensor, Tensor]]) -> Tensor:
        """``u`` (rows, 64) of the genes whose source rows are ``{name: (vectors,
        present)}``, as ``ladder_reader.gene_sources`` gives them."""
        return self.genes(
            {name: vectors for name, (vectors, _) in sources.items()},
            {name: present for name, (_, present) in sources.items()},
        )

    def forward(
        self,
        src_a: Mapping[str, tuple[Tensor, Tensor]],
        src_b: Mapping[str, tuple[Tensor, Tensor]],
        rel: Tensor,
    ) -> Tensor:
        return self.pair(self.gene(src_a), self.gene(src_b), rel)

    def pair(self, u_a: Tensor, u_b: Tensor, rel: Tensor) -> Tensor:
        """``z_pair`` (rows, 64) of the gene vectors ``u_a``, ``u_b`` (rows, 64) and
        the relations ``rel`` (rows, relations)."""
        x = torch.cat(
            [u_a + u_b, (u_a - u_b).abs(), u_a * u_b, self.relation_norm(rel)], dim=-1
        )
        h = self.inp(x)
        return self.out_norm(h + self.block(h))

    def head(self, name: str, z: Tensor) -> Tensor:
        """The head's output: (rows,) for a scalar head, else (rows, width)."""
        out = self.heads[name](z)
        return out.squeeze(-1) if out.shape[-1] == 1 else out


class LocalNetworkContextEncoder(nn.Module):
    """``Delta z(A, B, c)``: the pair's query attends the node tokens of its local
    network ``G_AB`` (up to 16 slots, padded slots masked). A node token reads the
    gene's frozen PCA vector, its line values and its role; the query reads
    ``sg(z_pair)`` (only when ``static``), ``e_AB`` and the stratum. No positional
    encoding: the slot order does not matter, so a combinatorial pair (both members
    of role 0) gives the same output in either order."""

    def __init__(
        self, node_inputs: int = 35, relations: int = 13, static: bool = True
    ) -> None:
        super().__init__()
        self.static = static
        self.role = nn.Embedding(ROLES, EMBED)
        self.stratum = nn.Embedding(STRATA, EMBED)
        self.node = _mlp(PAIR_WIDTH + node_inputs + EMBED, PAIR_WIDTH, PAIR_WIDTH)
        self.relation_norm = nn.LayerNorm(relations)
        query = (PAIR_WIDTH if static else 0) + relations + EMBED
        self.query = _mlp(query, PAIR_WIDTH, PAIR_WIDTH)
        self.attention = nn.MultiheadAttention(
            PAIR_WIDTH, 4, dropout=0.1, batch_first=True
        )
        self.ffn = _mlp(PAIR_WIDTH, PAIR_WIDTH, CONTEXT_WIDTH)

    def forward(
        self,
        u_pca: Tensor,
        line_values: Tensor,
        roles: Tensor,
        mask: Tensor,
        z_pair: Tensor | None,
        rel: Tensor,
        stratum: Tensor,
    ) -> Tensor:
        """(rows, 16, 64), (rows, 16, node_inputs), (rows, 16) int, (rows, 16) bool
        (True: a node), (rows, 64) or None, (rows, relations), (rows,) int ->
        (rows, 32)."""
        if (z_pair is None) == self.static:
            raise ValueError(f"static={self.static}: z_pair must be given iff static")
        tokens = self.node(torch.cat([u_pca, line_values, self.role(roles)], dim=-1))
        parts = [self.relation_norm(rel), self.stratum(stratum)]
        if self.static:
            parts.insert(0, z_pair.detach())
        q = self.query(torch.cat(parts, dim=-1)).unsqueeze(1)
        read, _ = self.attention(
            q, tokens, tokens, key_padding_mask=~mask, need_weights=False
        )
        return self.ffn((q + read).squeeze(1))

    def centred(
        self,
        u_pca: Tensor,
        line_values: Tensor,
        roles: Tensor,
        mask: Tensor,
        z_pair: Tensor | None,
        rel: Tensor,
        stratum: Tensor,
    ) -> Tensor:
        """``Delta z_ctx(c) = Delta z(c) - Delta z(c_ref)``, where the reference input
        has all line values 0: exactly 0 there. The two passes draw the same dropout
        masks (the RNG state is replayed, as ``torch.utils.checkpoint`` does), so the
        identity holds in train mode too."""
        device = u_pca.device
        devices = [] if device.type == "cpu" else [device]
        with torch.random.fork_rng(devices=devices, device_type=device.type):
            line = self(u_pca, line_values, roles, mask, z_pair, rel, stratum)
        zero = torch.zeros_like(line_values)
        return line - self(u_pca, zero, roles, mask, z_pair, rel, stratum)


class SecondOrderTerm(nn.Module):
    """The second-order term of the SL score of rows of the benchmark's pair keys:

        sum_k 1[stratum = k] (w_{k,s} . z_pair + w_{k,c} . Delta z_ctx(c)) (+ b_k)

    ``z_pair`` (keys, 64), a fixed table (None: no static term); ``context``, the
    local-network context encoder (None: no context term), with each key's relations
    ``rel`` (keys, 13), its local network ``nodes`` (keys, 16; positions on the gene
    axis of the node tables, padding = genes), ``roles`` and ``mask``; ``strata``
    (keys,), the stratum codes; ``u_pca`` (genes + 1, 64), the frozen gene vectors,
    a zero last row. The weights start at zero, so the untrained term is 0; ``bias``:
    one bias per stratum (the score of a model without a pair head). Without
    ``stage1a_inputs`` the node tokens do not read columns 2-34 of the node table
    (``D_hat_stack`` and ``V_1A``), as in the pretraining of such an encoder.
    ``context_trainable``: the context encoder trains with the backbone. The tables
    are buffers outside the checkpoint."""

    def __init__(
        self,
        z_pair: Tensor | None,
        context: LocalNetworkContextEncoder | None,
        rel: Tensor | None,
        nodes: Tensor | None,
        roles: Tensor | None,
        mask: Tensor | None,
        strata: Tensor,
        u_pca: Tensor | None,
        *,
        bias: bool = False,
        stage1a_inputs: bool = True,
        context_trainable: bool = False,
    ) -> None:
        super().__init__()
        if z_pair is None and context is None:
            raise ValueError("second-order term: z_pair, a context encoder or both")
        if context is not None and context.static and z_pair is None:
            raise ValueError("the context encoder's query reads z_pair")
        self.context = context
        self.stage1a_inputs = stage1a_inputs
        self.context_trainable = context_trainable
        tables = {"z_pair": z_pair, "strata": strata}
        if context is not None:
            tables |= {"rel": rel, "nodes": nodes, "roles": roles, "mask": mask,
                       "u_pca": u_pca}  # fmt: skip
        for name, table in tables.items():
            self.register_buffer(name, table, persistent=False)

        def zero(*shape: int) -> nn.Parameter:
            return nn.Parameter(torch.zeros(*shape))

        self.w_static = None if z_pair is None else zero(STRATA, PAIR_WIDTH)
        self.w_context = None if context is None else zero(STRATA, CONTEXT_WIDTH)
        self.bias = zero(STRATA) if bias else None

    def weights(self) -> list[nn.Parameter]:
        """The fusion weights (what stage two trains on the frozen encoders)."""
        return [w for w in (self.w_static, self.w_context, self.bias) if w is not None]

    def forward(self, pair_at: Tensor, line_nodes: Tensor | None) -> Tensor:
        """The term (rows,) of the keys at ``pair_at`` (rows,) in the line whose node
        table is ``line_nodes`` (genes + 1, 35; zeros: the reference input, where
        ``Delta z_ctx`` is exactly 0)."""
        k = self.strata[pair_at]
        out = torch.zeros(len(pair_at), device=k.device)
        z = None if self.z_pair is None else self.z_pair[pair_at].float()
        if z is not None:
            out = out + (self.w_static[k] * z).sum(-1)
        if self.context is not None:
            if line_nodes is None:
                raise ValueError(f"the context term reads the line's {GI_NODES} table")
            nodes = self.nodes[pair_at]
            values = line_nodes[nodes].float()
            if not self.stage1a_inputs:
                values = torch.cat(
                    [values[..., :2], torch.zeros_like(values[..., 2:])], dim=-1
                )
            dz = self.context.centred(
                self.u_pca[nodes].float(), values, self.roles[pair_at],
                self.mask[pair_at], z if self.context.static else None,
                self.rel[pair_at].float(), k,
            )  # fmt: skip
            out = out + (self.w_context[k] * dz).sum(-1)
        if self.bias is not None:
            out = out + self.bias[k]
        return out


def tail_huber(
    pred: Tensor,
    target: Tensor,
    *,
    tau: float,
    delta: float = 1.0,
    sigma: float = 1.0,
    alpha_neg: float = 4.0,
    alpha_pos: float = 2.0,
    w_max: float = 5.0,
    weight: Tensor | None = None,
) -> Tensor:
    """Huber loss weighted by ``w(t) = 1 + alpha_neg * clip((t - tau) / sigma, 0,
    w_max) + alpha_pos * clip((-t - tau) / sigma, 0, w_max)`` (times ``weight`` per
    row), normalised by the sum of the weights: the SL tail (positive ``t``, a
    negative GI) and the positive-GI tail count more than the neutral bulk."""
    w = (
        1.0
        + alpha_neg * ((target - tau) / sigma).clamp(0.0, w_max)
        + alpha_pos * ((-target - tau) / sigma).clamp(0.0, w_max)
    )
    if weight is not None:
        w = w * weight
    huber = F.huber_loss(pred, target, reduction="none", delta=delta)
    return (w * huber).sum() / w.sum()


def cross_line_rank(high: Tensor, low: Tensor) -> Tensor:
    """The mean of ``softplus(-(high - low))`` over line pairs of one gene pair where
    the ``high`` line has the larger GI score: a static pair term cancels."""
    if high.numel() == 0:
        raise ValueError("cross_line_rank: no line pair (an empty mean is NaN)")
    return F.softplus(low - high).mean()


#: The forms of ``ScreenComponents``.
COMPONENT_FORMS = ("components", "residual")
#: Where the SL tail of the scaled residual starts (``tail_huber``).
RESIDUAL_TAU = 1.5


class ScreenComponents(nn.Module):
    """The components head of stage two (GI-definition design §5.6): an extra loss
    that ties the SL logit ``e`` of a row to the single and double values of its
    screen. Each screen ``s`` has its own scalars, so a screen keeps its own scale:
    the pair term of a row is ``exp(log_k[s]) * e + offset[s]`` (positive is SL).

    - ``residual``: ``tail_huber`` of the pair term against the row's scaled
      additive residual ``F_A + F_B - F_AB``.
    - ``components``: a Huber loss on ``F_A``, ``F_B`` and ``F_AB``, with
      ``F_A_hat = a[s] * g(A) + b[s]`` (``g``: a linear readout of the gene's vector
      in the line), ``F_B_hat`` likewise, and
      ``F_AB_hat = F_A_hat + F_B_hat - pair term``.

    ``values``: (rows, 4), the scaled ``F_A``, ``F_B``, ``F_AB`` and residual of each
    training row; ``screen``: (rows,), the row's screen, -1 for a row without
    components. The head scores nothing: the SL score stays the pair head's."""

    def __init__(
        self, values: Tensor, screen: Tensor, screens: int, form: str, width: int
    ) -> None:
        super().__init__()
        if form not in COMPONENT_FORMS:
            raise ValueError(f"screen components: form one of {COMPONENT_FORMS}")
        self.form = form
        self.register_buffer("values", values)
        self.register_buffer("screen", screen)
        self.log_k = nn.Parameter(torch.zeros(screens))
        self.offset = nn.Parameter(torch.zeros(screens))
        if form == "components":
            self.a = nn.Parameter(torch.ones(screens))
            self.b = nn.Parameter(torch.zeros(screens))
            self.readout = nn.Linear(width, 1)

    def loss(self, at: Tensor, e: Tensor, vectors) -> Tensor | None:
        """The loss of the rows ``at`` with components (None without one). ``e``:
        their SL logits; ``vectors``: of row positions, the vectors in the line of
        gene A and of gene B (each (rows, width)); read by ``components`` only."""
        screen = self.screen[at]
        keep = screen >= 0
        if not keep.any():
            return None
        screen, values = screen[keep], self.values[at[keep]]
        pair = self.log_k[screen].exp() * e[keep] + self.offset[screen]
        if self.form == "residual":
            return tail_huber(pair, values[:, 3], tau=RESIDUAL_TAU)
        single = [
            self.a[screen] * self.readout(v).squeeze(-1) + self.b[screen]
            for v in vectors(at[keep])
        ]
        predicted = torch.stack([*single, single[0] + single[1] - pair], dim=1)
        return F.huber_loss(predicted, values[:, :3])
