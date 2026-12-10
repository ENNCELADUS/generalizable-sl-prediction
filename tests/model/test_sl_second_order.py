"""The second-order modules: the static pair encoder is symmetric in the two genes; the
local-network context encoder is symmetric for a combinatorial pair, directional for an
anchor pair, blind to padded slots and exactly zero at the reference input; the losses
weight the tails; a planted context flip is recovered on held-out lines."""

from __future__ import annotations

import pytest
import torch
from scipy.stats import pearsonr, spearmanr

from src.model.sl_second_order import (
    LocalNetworkContextEncoder,
    SecondOrderTerm,
    StaticPairEncoder,
    cross_line_rank,
    tail_huber,
)

ROWS, K, PCA, NODE, REL = 6, 16, 64, 35, 13
SOURCES = {"gene_text": 7, "esmc_600m": 5, "string_space": 4}
HEADS = {"S1": 1, "S2a": 1, "S2b": 1, "S3": 3, "S4": 64}


def _sources(rows: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        name: (torch.randn(rows, dim, generator=g), torch.rand(rows, generator=g) > 0.2)
        for name, dim in SOURCES.items()
    }


def test_static_encoder_symmetric() -> None:
    torch.manual_seed(0)
    encoder = StaticPairEncoder(SOURCES, REL, HEADS).eval()
    a, b, rel = _sources(ROWS, 1), _sources(ROWS, 2), torch.randn(ROWS, REL)
    z = encoder(a, b, rel)
    assert z.shape == (ROWS, 64)
    torch.testing.assert_close(z, encoder(b, a, rel), atol=1e-6, rtol=0)
    for name, width in HEADS.items():
        out = encoder.head(name, z)
        assert out.shape == ((ROWS,) if width == 1 else (ROWS, width))


def _context_inputs(seed: int = 0, combinatorial: bool = True):
    g = torch.Generator().manual_seed(seed)
    u = torch.randn(ROWS, K, PCA, generator=g)
    values = torch.randn(ROWS, K, NODE, generator=g)
    roles = torch.randint(2, 5, (ROWS, K), generator=g)
    roles[:, 0] = 0
    roles[:, 1] = 0 if combinatorial else 1
    mask = torch.ones(ROWS, K, dtype=torch.bool)
    mask[:, 10:] = False
    return (
        u,
        values,
        roles,
        mask,
        torch.randn(ROWS, 64, generator=g),
        torch.randn(ROWS, REL, generator=g),
        torch.full((ROWS,), 0 if combinatorial else 2),
    )


def _swap_members(tensor: torch.Tensor) -> torch.Tensor:
    out = tensor.clone()
    out[:, [0, 1]] = tensor[:, [1, 0]]
    return out


def test_context_symmetric_for_combinatorial() -> None:
    torch.manual_seed(0)
    encoder = LocalNetworkContextEncoder().eval()
    u, values, roles, mask, z, rel, stratum = _context_inputs()
    out = encoder.centred(u, values, roles, mask, z, rel, stratum)
    swapped = encoder.centred(
        _swap_members(u), _swap_members(values), roles, mask, z, rel, stratum
    )
    assert out.shape == (ROWS, 32)
    torch.testing.assert_close(out, swapped, atol=1e-6, rtol=0)


def test_context_anchor_directional() -> None:
    torch.manual_seed(0)
    encoder = LocalNetworkContextEncoder().eval()
    u, values, roles, mask, z, rel, stratum = _context_inputs(combinatorial=False)
    out = encoder.centred(u, values, roles, mask, z, rel, stratum)
    swapped = encoder.centred(u, values, _swap_members(roles), mask, z, rel, stratum)
    assert (out - swapped).abs().max() > 1e-5  # 100x the symmetry tolerance


@pytest.mark.parametrize("train", [False, True])
@pytest.mark.parametrize("static", [True, False])
def test_centred_is_zero_on_zero_line_values(train: bool, static: bool) -> None:
    torch.manual_seed(0)
    encoder = LocalNetworkContextEncoder(static=static).train(train)
    u, values, roles, mask, z, rel, stratum = _context_inputs()
    z = z if static else None
    zero = encoder.centred(u, torch.zeros_like(values), roles, mask, z, rel, stratum)
    assert torch.equal(zero, torch.zeros_like(zero))
    # dropout is live in train mode, yet both passes share its masks
    out = encoder.centred(u, values, roles, mask, z, rel, stratum)
    assert out.abs().max() > 0


def test_mask_ignores_padding() -> None:
    torch.manual_seed(0)
    encoder = LocalNetworkContextEncoder().eval()
    u, values, roles, mask, z, rel, stratum = _context_inputs()
    out = encoder.centred(u, values, roles, mask, z, rel, stratum)
    u2, values2, roles2 = u.clone(), values.clone(), roles.clone()
    u2[:, 12] += 5.0
    values2[:, 12] -= 3.0
    roles2[:, 12] = 1
    torch.testing.assert_close(
        out, encoder.centred(u2, values2, roles2, mask, z, rel, stratum), atol=0, rtol=0
    )


def test_tail_huber_weights() -> None:
    # Huber(1) = 0.5 on every row; a second row of error 0 shows the first row's weight
    target = torch.tensor([0.0, 6.5, -2.5])
    for row, weight in [(0, 1.0), (1, 21.0), (2, 3.0)]:
        pred = torch.tensor([target[row] + 1.0, 0.0])
        rows = torch.tensor([target[row], 0.0])
        loss = tail_huber(pred, rows, tau=1.5)
        assert loss.item() == pytest.approx(weight * 0.5 / (weight + 1.0))
    # an explicit row weight multiplies the tail weight
    pred, rows = torch.tensor([1.0, 0.0]), torch.tensor([0.0, 0.0])
    loss = tail_huber(pred, rows, tau=1.5, weight=torch.tensor([3.0, 1.0]))
    assert loss.item() == pytest.approx(3.0 * 0.5 / 4.0)


def test_cross_line_rank() -> None:
    high, low = torch.tensor([2.0, 0.0]), torch.tensor([0.0, 0.0])
    expected = torch.nn.functional.softplus(-torch.tensor([2.0, 0.0])).mean()
    torch.testing.assert_close(cross_line_rank(high, low), expected)


def test_planted_context_flip_recovered() -> None:
    """Each pair has one complex node whose line value (+1 or -1, a random half of the
    lines each) sets the sign of the pair's deviation; the static shift is a function
    of the relation features, so an uncentred model could learn it."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    pairs, genes, lines, fit = 192, 400, 24, 16
    u_gene = torch.randn(genes, PCA, generator=g)
    table = torch.randn(lines, genes, NODE, generator=g) * 0.5
    table[:, :, 0] = torch.where(torch.rand(lines, genes, generator=g) < 0.5, 1.0, -1.0)
    nodes = torch.stack(
        [torch.randperm(genes, generator=g)[:K] for _ in range(pairs)]
    )  # slot 2 is the gate
    roles = torch.full((pairs, K), 4)
    roles[:, :2], roles[:, 2] = 0, 3
    mask = torch.ones(pairs, K, dtype=torch.bool)
    mask[:, 12:] = False
    rel = torch.randn(pairs, REL, generator=g)
    z = torch.randn(pairs, 64, generator=g)
    stratum = torch.zeros(pairs, dtype=torch.long)
    amplitude = 1.0 + torch.rand(pairs, generator=g)
    shift = 3.0 * rel[:, 1]
    gate = table[:, nodes[:, 2], 0]  # (lines, pairs)
    y = shift + amplitude * gate + 0.1 * torch.randn(lines, pairs, generator=g)
    dy = y - y[:fit].mean(dim=0)

    encoder = LocalNetworkContextEncoder()
    readout = torch.nn.Linear(32, 1)
    params = [*encoder.parameters(), *readout.parameters()]
    optimiser = torch.optim.Adam(params, lr=3e-3)

    def predict(line: torch.Tensor, pair: torch.Tensor) -> torch.Tensor:
        values = table[line[:, None], nodes[pair]]
        out = encoder.centred(
            u_gene[nodes[pair]], values, roles[pair], mask[pair], z[pair],
            rel[pair], stratum[pair],
        )  # fmt: skip
        return readout(out).squeeze(-1)

    for _ in range(300):
        pair = torch.randint(pairs, (128,), generator=g)
        line = torch.randint(fit, (128,), generator=g)
        other = torch.randint(fit, (128,), generator=g)
        pred = predict(torch.cat([line, other]), torch.cat([pair, pair]))
        first, second = y[line, pair], y[other, pair]
        apart = (first - second).abs() >= 1.0
        high = torch.where(first > second, pred[:128], pred[128:])[apart]
        low = torch.where(first > second, pred[128:], pred[:128])[apart]
        loss = tail_huber(
            pred, torch.cat([dy[line, pair], dy[other, pair]]), tau=1.0
        ) + cross_line_rank(high, low)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

    encoder.eval()
    line = torch.arange(fit, lines).repeat_interleave(pairs)
    pair = torch.arange(pairs).repeat(lines - fit)
    with torch.no_grad():
        pred = predict(line, pair)
    assert spearmanr(pred, dy[line, pair]).statistic > 0.5
    assert abs(pearsonr(pred, shift[pair]).statistic) < 0.1


def test_cross_line_rank_refuses_empty():
    with pytest.raises(ValueError, match="no line pair"):
        cross_line_rank(torch.zeros(0), torch.zeros(0))


def _term(keys: int = 9, genes: int = 20, bias: bool = False, stage1a: bool = True):
    g = torch.Generator().manual_seed(3)
    torch.manual_seed(0)
    nodes = torch.randint(genes + 1, (keys, K), generator=g)
    mask = nodes < genes
    mask[:, :2] = True
    u_pca = torch.randn(genes + 1, PCA, generator=g)
    u_pca[-1] = 0
    return SecondOrderTerm(
        torch.randn(keys, 64, generator=g), LocalNetworkContextEncoder().eval(),
        torch.randn(keys, REL, generator=g), nodes,
        torch.randint(5, (keys, K), generator=g), mask,
        torch.arange(keys) % 3, u_pca, bias=bias, stage1a_inputs=stage1a,
    ).eval()  # fmt: skip


def test_second_order_term_starts_at_zero_and_reads_its_stratum():
    term, genes = _term(bias=True), 20
    g = torch.Generator().manual_seed(4)
    line = torch.randn(genes + 1, NODE, generator=g)
    line[-1] = 0
    at = torch.tensor([0, 1, 2, 5, 5, 8])
    assert torch.equal(term(at, line), torch.zeros(len(at)))
    with torch.no_grad():
        for weight in (term.w_static, term.w_context, term.bias):
            weight.normal_(generator=g)
        out = term(at, line)
        k = term.strata[at]
        nodes = term.nodes[at]
        dz = term.context.centred(
            term.u_pca[nodes], line[nodes], term.roles[at], term.mask[at],
            term.z_pair[at], term.rel[at], k,
        )  # fmt: skip
        hand = (
            (term.w_static[k] * term.z_pair[at]).sum(-1)
            + (term.w_context[k] * dz).sum(-1)
            + term.bias[k]
        )
        torch.testing.assert_close(out, hand, atol=1e-6, rtol=0)
        # the reference input (zero line values): the context part is exactly 0
        zero = term(at, torch.zeros_like(line))
        assert torch.equal(
            zero, (term.w_static[k] * term.z_pair[at]).sum(-1) + term.bias[k]
        )
        # without the stage-one inputs, columns 2-34 of the node table are not read
        blind = _term(bias=True, stage1a=False)
        blind.load_state_dict(term.state_dict())
        changed = line.clone()
        changed[:, 2:] = torch.randn(genes + 1, NODE - 2, generator=g)
        assert torch.equal(blind(at, line), blind(at, changed))
        assert not torch.allclose(term(at, line), term(at, changed))
