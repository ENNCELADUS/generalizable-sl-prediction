from collections import Counter
from dataclasses import replace

import pytest
import torch

from src.data.cm_mis import (
    CMMISBatchSampler,
    CMMISConfig,
    CyclicNegativeQueue,
    HierarchicalRankingDataset,
    RankingScreen,
    make_cm_mis_loader,
)

CFG = CMMISConfig(4, 6, 2, 2, 2, 4, 4, 6)
SCREENS = {
    (3, 1, 1): RankingScreen([0], [20]),
    (1, 1, 1): RankingScreen(range(1, 8), range(21, 31)),
    (1, 1, 2): RankingScreen([8, 9, 10], [31, 32]),
    (1, 2, 1): RankingScreen([11, 12], [33, 34, 35]),
    (2, 1, 1): RankingScreen([], [36]),
    (1, 3, 1): RankingScreen([13], []),
}


def test_nominal_ratio_bound_with_thousand_fold_imbalance():
    cfg = CMMISConfig(192, 64, 32, 4, 2, 6, 16, 256)
    records = {
        (1, 1, 1): RankingScreen([0], [1100]),
        (2, 1, 1): RankingScreen(range(1, 1001), range(1101, 2101)),
        (2, 2, 1): RankingScreen(range(1001, 1051), [2101]),
    }
    data = HierarchicalRankingDataset(records, cfg)
    loader = make_cm_mis_loader(data, seed=8)
    assert data.a[0] == 0.5 and data.a[1] == 1 / 4000
    for _ in range(3):
        covered = []
        for b in loader:
            slots = b.unique_pos_ids[b.slot_to_unique_pos]
            covered.extend(slots[: b.b_cov_t].tolist())
            assert 0 < b.mis_weights.min() <= b.mis_weights.max() < 1 / (1 - b.rho_t)
            assert 1 / (1 - b.rho_t) <= 4
        assert sorted(covered) == list(range(1051))


def test_post_filter_masses():
    data = HierarchicalRankingDataset(SCREENS, replace(CFG, tau=0.25))
    assert (data.C, data.N) == (2, 13)
    assert data.S_c == {3: 1, 1: 2}
    assert data.N_c == {1: 12, 3: 1}
    assert data.G_cs == {(3, 1): 1, (1, 1): 2, (1, 2): 1}
    for g, mass in zip(data.screens, [0.5, 0.125, 0.125, 0.25], strict=True):
        assert data.A_tau[g] == pytest.approx(0.75 * mass + 0.25 * data.P_g[g] / 13)
        for i in data.positives[g]:
            assert data.a[i] == mass / data.P_g[g]
            assert data.a_tau[i] == pytest.approx(0.75 * mass / data.P_g[g] + 0.25 / 13)


@pytest.mark.parametrize("width", [1, 4, 13, 20])
def test_coverage_replay_and_budgets(width):
    cfg = replace(CFG, b_cov=width)
    data = HierarchicalRankingDataset(SCREENS, cfg)
    loader = make_cm_mis_loader(data, seed=75)
    sizes = set()
    for _ in range(25):
        covered = []
        for t, b in enumerate(loader):
            slots = b.unique_pos_ids[b.slot_to_unique_pos].tolist()
            n = b.b_cov_t
            assert n == min(width, data.N - t * width)
            covered.extend(slots[:n])
            assert len(slots) == n + cfg.b_mac
            assert len(set(data.screen_of[i][0] for i in slots[:n])) <= cfg.l_cov
            assert set(b.unique_entity_ids.tolist()) == {
                data.screen_of[i][0] for i in slots
            }
            assert b.num_active_entities <= cfg.l_cov + cfg.l_mac <= cfg.l_max
            assert b.rho_t == n / len(slots)
            bound = 1 / (1 - b.rho_t)
            assert 0 < b.mis_weights.min() <= b.mis_weights.max() < bound
            assert bound <= 1 / (1 - width / (width + cfg.b_mac))
            assert b.num_active_screens == len({data.screen_of[i] for i in slots})
            assert b.neg_ids.numel() <= cfg.k_total
            for u, i in enumerate(slots):
                assert b.screens[b.slot_to_screen[u]] == data.screen_of[i]
                a = data.a_tau[i]
                assert b.mis_weights[u].item() == pytest.approx(
                    a / (b.rho_t / 13 + (1 - b.rho_t) * a)
                )
            for s, g in enumerate(b.screens):
                ids = b.neg_ids[b.neg_offsets[s] : b.neg_offsets[s + 1]].tolist()
                assert set(ids) <= set(data.negatives[g])
                assert (
                    len(set(ids))
                    == len(ids)
                    == min(data.M_g[g], cfg.k_blk, cfg.k_total // b.num_active_screens)
                )
                assert 1 <= len(ids) <= data.M_g[g]
            for start in range(n, len(slots), 3):
                block = slots[start : start + 3]
                pool = data.positives[data.screen_of[block[0]]]
                sizes.add(len(pool))
                assert set(block) <= set(pool)
                assert len(set(block)) == min(3, len(pool))
                assert block == [block[k % len(pool)] for k in range(3)]
        assert sorted(covered) == list(range(data.N))
    assert sizes == {1, 2, 3, 7}


@pytest.mark.parametrize("n,width", [(3, 2), (7, 3)])
def test_c1_including_terminal_and_replay_marginals(n, width):
    records = {
        (0, 0, 0): RankingScreen([0], [n]),
        (1, 0, 0): RankingScreen(range(1, n), [n + 1]),
    }
    data = HierarchicalRankingDataset(
        records, replace(CFG, b_cov=width, b_mac=1, l_mac=1)
    )
    sampler = CMMISBatchSampler(data, torch.Generator().manual_seed(108))
    coverage = [Counter() for _ in sampler]
    replay = [Counter() for _ in coverage]
    epochs = 5000
    for _ in range(epochs):
        for t, p in enumerate(sampler):
            coverage[t].update(p.slots[: p.b_cov_t])
            replay[t].update(p.slots[p.b_cov_t :])
    for t, counts in enumerate(coverage):
        for i in range(n):
            assert counts[i] / epochs == pytest.approx(
                min(width, n - t * width) / n, abs=0.03
            )
            assert replay[t][i] / epochs == pytest.approx(data.a_tau[i], abs=0.03)


def test_boundary_defers_in_fresh_permutation_order():
    rng = torch.Generator().manual_seed(11)
    q = CyclicNegativeQueue(range(7), torch.Generator().manual_seed(11))
    first = torch.randperm(7, generator=rng).tolist()
    fresh = torch.randperm(7, generator=rng).tolist()
    assert q.draw_distinct(4) == first[:4]
    tail = first[4:]
    other = [j for j in fresh if j not in tail]
    assert q.draw_distinct(5) == tail + other[:2]
    assert q.draw_distinct(5) == other[2:] + [j for j in fresh if j in tail]


def test_distinct_exchangeability_across_changing_draw_sizes():
    counts = [Counter() for _ in range(5)]
    for seed in range(3000):
        q = CyclicNegativeQueue(range(7), torch.Generator().manual_seed(seed))
        for t, k in enumerate([4, 6, 1, 7, 3]):
            draw = q.draw_distinct(k)
            assert len(set(draw)) == len(draw) == k
            counts[t].update(draw)
    for count, k in zip(counts, [4, 6, 1, 7, 3], strict=True):
        for j in range(7):
            assert count[j] / 3000 == pytest.approx(k / 7, abs=0.04)


@pytest.mark.parametrize("k", [1, 2, 4, 5])
def test_empty_strata_and_screen_fallback(k):
    record = RankingScreen([0], [1, 2, 3, 4, 5], [0, 2, 3, 4, 1], [0, 2, 2, 2, 2])
    cfg = replace(CFG, k_blk=k, stratified_negatives=True, confidence_weighted=True)
    data = HierarchicalRankingDataset({(0, 0, 0): record}, cfg)
    loader = make_cm_mis_loader(data, seed=99)
    seen = set()
    for _ in range(5):
        b = next(iter(loader))
        seen.update(b.neg_ids.tolist())
        assert b.neg_ids.unique().numel() == k
        assert b.neg_weights.tolist() == [record.weights[j - 1] / 2 for j in b.neg_ids]
        if k == 1:
            assert b.neg_stratum_scales.tolist() == [1.0]
        else:
            assert b.neg_ids[0] == 1
            assert b.neg_stratum_scales.tolist() == pytest.approx(
                [0.2] + [0.8 / (k - 1)] * (k - 1)
            )
    assert seen == set(record.negatives)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"b_mac": 5},
        {"l_max": 3},
        {"tau": 1.0},
        {"tau": float("nan")},
        {"tau": -0.1},
        {"tau": True},
        {"tau": False},
        {"k_blk": True},
        {"l_cov": 1.5},
        {"confidence_weighted": 1},
        {"stratified_negatives": None},
        *[
            {field: 0}
            for field in (
                "b_cov",
                "b_mac",
                "b_blk",
                "l_cov",
                "l_mac",
                "l_max",
                "k_blk",
                "k_total",
            )
        ],
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        replace(CFG, **kwargs)


@pytest.mark.parametrize(
    "weights", [None, [0, 0], [1, -1], [float("inf"), 1], [1], [True, 1]]
)
def test_invalid_confidence(weights):
    with pytest.raises(ValueError, match="weight"):
        HierarchicalRankingDataset(
            {(1, 1, 1): RankingScreen([1], [2, 3], weights)},
            replace(CFG, confidence_weighted=True),
        )


def test_invalid_inputs_and_budgets():
    with pytest.raises(ValueError, match="num_workers=0"):
        make_cm_mis_loader(
            HierarchicalRankingDataset(SCREENS, CFG), seed=0, num_workers=1
        )
    with pytest.raises(ValueError, match="J_t"):
        next(
            iter(
                make_cm_mis_loader(
                    HierarchicalRankingDataset(
                        SCREENS, replace(CFG, k_total=1, b_cov=13)
                    ),
                    seed=0,
                )
            )
        )
    # Only the wraparound window spans three entities.
    records = {
        (c, 0, 0): RankingScreen(p, [10 + c])
        for c, p in enumerate([[0], [1, 2], [3, 4]])
    }
    rng = torch.Generator().manual_seed(0)
    data = HierarchicalRankingDataset(records, replace(CFG, b_cov=3))
    with pytest.raises(ValueError, match="circular window at 4"):
        next(iter(CMMISBatchSampler(data, rng)))
    with pytest.raises(ValueError, match="two-class"):
        HierarchicalRankingDataset({}, CFG)
    with pytest.raises(ValueError, match="unique"):
        HierarchicalRankingDataset({(0, 0, 0): RankingScreen([1], [1])}, CFG)
    with pytest.raises(ValueError, match="stratum"):
        HierarchicalRankingDataset(SCREENS, replace(CFG, stratified_negatives=True))


def test_tau_int_zero_normalized_to_float():
    cfg = replace(CFG, tau=0)
    assert type(cfg.tau) is float and cfg.tau == 0.0


def test_benchmark_v2_nominal_interleaved_coverage():
    # Exact 44 training line positive counts from docs/data/sl-preprocessing.md Table S2.
    train_counts = [
        67835,
        6572,
        6487,
        2355,
        1963,
        1559,
        918,
        834,
        790,
        775,
        445,
        534,
        370,
        310,
        274,
        265,
        231,
        181,
        179,
        160,
        155,
        149,
        135,
        90,
        78,
        77,
        76,
        61,
        58,
        55,
        44,
        39,
        39,
        36,
        36,
        34,
        33,
        33,
        28,
        28,
        28,
        6,
        3,
        1,
    ]
    records = {}
    nxt = 0
    for c, n_pos in enumerate(train_counts):
        records[(c, 0, 0)] = RankingScreen(range(nxt, nxt + n_pos), [nxt + n_pos])
        nxt += n_pos + 1
    cfg = CMMISConfig(192, 64, 32, 4, 2, 6, 16, 256)
    data = HierarchicalRankingDataset(records, cfg)
    loader = make_cm_mis_loader(data, seed=0)
    assert len(loader) == 492
    covered = []
    for b in loader:
        slots = b.unique_pos_ids[b.slot_to_unique_pos].tolist()
        cov = slots[: b.b_cov_t]
        covered.extend(cov)
        assert len({data.screen_of[i][0] for i in cov}) <= cfg.l_cov
        assert b.num_active_entities <= cfg.l_max
        assert b.mis_weights.max().item() < 4.0
    assert len(covered) == 94359 and len(set(covered)) == 94359


def test_interleaved_coverage_preserves_c1_marginals():
    # Sorted order [small0(1), small1(1), large(8)] fails l_cov=2 on width=4,
    # while interleaved order [large(4), small0(1), large(4), small1(1)] passes.
    records = {
        (0, 0, 0): RankingScreen([0], [100]),
        (1, 0, 0): RankingScreen([1], [101]),
        (2, 0, 0): RankingScreen(range(2, 10), [102]),
    }
    cfg = CMMISConfig(4, 2, 2, 2, 1, 3, 1, 6)
    data = HierarchicalRankingDataset(records, cfg)
    sampler = CMMISBatchSampler(data, torch.Generator().manual_seed(17))
    coverage = [Counter() for _ in sampler]
    epochs = 4000
    for _ in range(epochs):
        for t, p in enumerate(sampler):
            cov = p.slots[: p.b_cov_t]
            assert len({data.screen_of[i][0] for i in cov}) <= cfg.l_cov
            coverage[t].update(cov)
    for t, counts in enumerate(coverage):
        expected = min(4, 10 - 4 * t) / 10
        for i in range(10):
            assert counts[i] / epochs == pytest.approx(expected, abs=0.03)
