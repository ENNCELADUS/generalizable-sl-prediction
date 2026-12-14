import math
from dataclasses import replace

import pytest
import torch

from src.data.cm_mis import (
    CMMISConfig,
    HierarchicalRankingDataset,
    RankingScreen,
    make_cm_mis_loader,
)
from src.training.cm_mis import cm_mis_pairwise_loss

CFG = CMMISConfig(4, 4, 2, 2, 2, 4, 2, 6)
RECORDS = {
    (1, 1, 1): RankingScreen([0], [6], [2], [0]),
    (2, 1, 1): RankingScreen(
        [1, 2, 3], [7, 8, 9, 10, 11], [0, 2, 4, 1, 3], [0, 2, 2, 2, 2]
    ),
    (2, 2, 1): RankingScreen([4, 5], [12, 13, 14], [3, 2, 1], [0, 0, 2]),
}
SCORES = torch.tensor(
    [-0.8, 0.1, 0.5, 1.2, 0.9, -0.3, 0.7, 0.1, -0.4, 0.7, 1.0, -0.9, 0.8, -0.7, 0.2],
    dtype=torch.float64,
)


def population_risk(tau, weighted):
    # Enumerate every tested pair and average directly up the hierarchy.
    scores = SCORES.tolist()
    screens = []
    losses = []
    for r in RECORDS.values():
        w = r.weights if weighted else [1.0] * len(r.negatives)
        values = [
            sum(
                weight * math.log1p(math.exp(scores[j] - scores[i]))
                for j, weight in zip(r.negatives, w, strict=True)
            )
            / sum(w)
            for i in r.positives
        ]
        losses.extend(values)
        screens.append(sum(values) / len(values))
    macro = (screens[0] + (screens[1] + screens[2]) / 2) / 2
    return (1 - tau) * macro + tau * sum(losses) / len(losses)


@pytest.mark.parametrize("tau", [0.0, 0.45])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("stratified", [False, True])
def test_proposition_one_per_step(tau, weighted, stratified):
    cfg = replace(
        CFG, tau=tau, confidence_weighted=weighted, stratified_negatives=stratified
    )
    loader = make_cm_mis_loader(HierarchicalRankingDataset(RECORDS, cfg), seed=531)
    target = population_risk(tau, weighted)
    totals = [0.0, 0.0]
    epochs = 2000
    for _ in range(epochs):
        for t, b in enumerate(loader):
            assert b.b_cov_t == (4, 2)[t]
            totals[t] += cm_mis_pairwise_loss(
                SCORES[b.unique_pos_ids], SCORES[b.neg_ids], b
            ).item()
    for total in totals:
        assert total / epochs == pytest.approx(target, abs=0.025)


def test_repeated_slots_and_shared_screen_scores():
    cfg = replace(
        CFG,
        b_cov=6,
        b_mac=12,
        k_blk=5,
        k_total=15,
        confidence_weighted=True,
        stratified_negatives=True,
    )
    loader = make_cm_mis_loader(HierarchicalRankingDataset(RECORDS, cfg), seed=6)
    b = next(iter(loader))
    slots = b.unique_pos_ids[b.slot_to_unique_pos].tolist()
    assert len(slots) == 18 and b.unique_pos_ids.numel() == 6
    assert b.neg_ids.unique().numel() == b.neg_ids.numel() == 9
    assert abs(b.mis_weights.sum() - 18) > 0.01
    scores = SCORES.clone().requires_grad_()
    loss = cm_mis_pairwise_loss(scores[b.unique_pos_ids], scores[b.neg_ids], b)
    terms = []
    for i in slots:
        r = next(record for record in RECORDS.values() if i in record.positives)
        a = (0.5 if i == 0 else 0.25) / len(r.positives)
        ratio = a / ((1 / 3) / 6 + (2 / 3) * a)
        terms.append(
            ratio
            * sum(
                w * torch.log1p(torch.exp(scores[j] - scores[i]))
                for j, w in zip(r.negatives, r.weights, strict=True)
            )
            / sum(r.weights)
        )
    expected = sum(terms) / 18
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(
        torch.autograd.grad(loss, scores)[0], torch.autograd.grad(expected, scores)[0]
    )
    with pytest.raises(ValueError, match="one score"):
        cm_mis_pairwise_loss(scores[slots], scores[b.neg_ids], b)


def test_adamw_reproducible_and_finite():
    def train(seed):
        data = HierarchicalRankingDataset(
            RECORDS, replace(CFG, stratified_negatives=True, confidence_weighted=True)
        )
        loader = make_cm_mis_loader(data, seed=seed)
        assert len(loader) == math.ceil(data.N / CFG.b_cov)
        scores = torch.nn.Parameter(SCORES.float())
        optimizer = torch.optim.AdamW([scores], lr=0.02)
        history = []
        for _ in range(4):
            steps = 0
            for b in loader:
                optimizer.zero_grad()
                loss = cm_mis_pairwise_loss(
                    scores[b.unique_pos_ids], scores[b.neg_ids], b
                )
                loss.backward()
                assert torch.isfinite(loss) and torch.isfinite(scores.grad).all()
                assert scores.grad.abs().sum() > 0
                optimizer.step()
                steps += 1
                history.append(
                    (loss.item(), b.neg_ids.tolist(), b.slot_to_unique_pos.tolist())
                )
            assert steps == len(loader)
        assert not torch.equal(scores, SCORES.float())
        return history, scores.detach()

    first, x = train(71)
    second, y = train(71)
    assert first == second and torch.equal(x, y)
    assert train(72)[0] != first


def test_negative_sampling_does_not_change_positive_schedule_or_global_rng():
    def schedule(cfg):
        loader = make_cm_mis_loader(HierarchicalRankingDataset(RECORDS, cfg), seed=47)
        return [
            b.unique_pos_ids[b.slot_to_unique_pos].tolist()
            for _ in range(12)
            for b in loader
        ]

    state = torch.get_rng_state()
    assert schedule(CFG) == schedule(replace(CFG, k_blk=1, stratified_negatives=True))
    assert torch.equal(state, torch.get_rng_state())
