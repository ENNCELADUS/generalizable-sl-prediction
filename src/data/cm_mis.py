"""Coverage–Macro Multiple Importance Sampling for grouped ranking records."""

from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import fsum, isfinite

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info

ScreenID = tuple[int, int, int]


@dataclass(frozen=True)
class CMMISConfig:
    b_cov: int
    b_mac: int
    b_blk: int
    l_cov: int
    l_mac: int
    l_max: int
    k_blk: int
    k_total: int
    tau: float = 0.0
    stratified_negatives: bool = False
    confidence_weighted: bool = False

    def __post_init__(self):
        for name in (
            "b_cov",
            "b_mac",
            "b_blk",
            "l_cov",
            "l_mac",
            "l_max",
            "k_blk",
            "k_total",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.l_max < self.l_cov + self.l_mac:
            raise ValueError("l_max must cover l_cov + l_mac")
        if self.b_mac % self.l_mac:
            raise ValueError("b_mac must be divisible by l_mac")
        if (
            isinstance(self.tau, bool)
            or not isinstance(self.tau, (int, float))
            or not 0 <= self.tau < 1
        ):
            raise ValueError("tau must be a real number in [0, 1)")
        object.__setattr__(self, "tau", float(self.tau))
        if (
            type(self.stratified_negatives) is not bool
            or type(self.confidence_weighted) is not bool
        ):
            raise ValueError(
                "stratified_negatives and confidence_weighted must be bool"
            )


@dataclass(frozen=True)
class RankingScreen:
    """Global row IDs. Optional weights and fixed strata follow negative row order."""

    positives: Sequence[int]
    negatives: Sequence[int]
    weights: Sequence[float] | None = None
    strata: Sequence[int] | None = None


@dataclass(frozen=True)
class CMMISBatchPlan:
    slots: tuple[int, ...]
    screens: tuple[ScreenID, ...]
    entities: tuple[int, ...]
    b_cov_t: int
    rho_t: float
    mis_weights: Tensor


@dataclass(frozen=True)
class _ForwardRows:
    plan: CMMISBatchPlan
    unique_pos_ids: Tensor
    slot_to_unique_pos: Tensor
    slot_to_screen: Tensor


def _valid_id(x: int) -> bool:
    return type(x) is int and 0 <= x < 2**63


class HierarchicalRankingDataset(Dataset[_ForwardRows]):
    """Index a filtered hierarchy by complete batch plan, with auto-batching off."""

    def __init__(self, records: Mapping[ScreenID, RankingScreen], config: CMMISConfig):
        self.config = config
        self.positives = {}
        self.negatives = {}
        self.strata = {}
        self.w_bar = {}
        self.w_tilde = {}
        seen = set()
        for g, record in records.items():
            p, n = tuple(record.positives), tuple(record.negatives)
            if not p or not n:
                continue
            if not isinstance(g, tuple) or len(g) != 3 or not all(map(_valid_id, g)):
                raise ValueError("screen key must contain three nonnegative int64 IDs")
            for row in (*p, *n):
                if not _valid_id(row) or row in seen:
                    raise ValueError(
                        f"{g}: expected globally unique nonnegative int64 row IDs"
                    )
                seen.add(row)
            self.positives[g], self.negatives[g] = p, n
            if config.confidence_weighted:
                w = record.weights
                if (
                    w is None
                    or len(w) != len(n)
                    or any(
                        isinstance(x, bool)
                        or not isinstance(x, (int, float))
                        or not isfinite(x)
                        or x < 0
                        for x in w
                    )
                ):
                    raise ValueError(
                        f"{g}: require one finite nonnegative weight per negative"
                    )
                mean = fsum(w) / len(n)
                if mean <= 0:
                    raise ValueError(f"{g}: weights must have positive sum")
                self.w_bar[g] = mean
                self.w_tilde.update((j, x / mean) for j, x in zip(n, w, strict=True))
            else:
                self.w_bar[g] = 1.0
                self.w_tilde.update(dict.fromkeys(n, 1.0))
            if config.stratified_negatives:
                labels = record.strata
                if (
                    labels is None
                    or len(labels) != len(n)
                    or not all(map(_valid_id, labels))
                ):
                    raise ValueError(
                        f"{g}: require one nonnegative stratum ID per negative"
                    )
                groups = defaultdict(list)
                for j, h in zip(n, labels, strict=True):
                    groups[h].append(j)
                self.strata[g] = tuple(tuple(rows) for rows in groups.values())

        self.screens = tuple(self.positives)
        if not self.screens:
            raise ValueError("no two-class screens remain")
        self.G_cs = Counter(g[:2] for g in self.screens)
        self.S_c = Counter(c for c, s in self.G_cs)
        self.C = len(self.S_c)
        self.P_g = {g: len(p) for g, p in self.positives.items()}
        self.M_g = {g: len(n) for g, n in self.negatives.items()}
        self.N_c = Counter()
        self.N = sum(self.P_g.values())
        self.screen_of = {}
        self.a = {}
        self.a_tau = {}
        self.A_tau = {}
        tau = config.tau
        for g, p in self.positives.items():
            self.N_c[g[0]] += len(p)
            d = self.C * self.S_c[g[0]] * self.G_cs[g[:2]]
            self.A_tau[g] = (1 - tau) / d + tau * len(p) / self.N
            for i in p:
                self.screen_of[i] = g
                self.a[i] = 1 / (d * len(p))
                self.a_tau[i] = (1 - tau) * self.a[i] + tau / self.N
        for masses in (self.a, self.a_tau, self.A_tau):
            if abs(fsum(masses.values()) - 1) > 1e-12:
                raise ValueError("target masses must sum to one")

    def __len__(self):
        return self.N

    def __getitem__(self, plan: CMMISBatchPlan) -> _ForwardRows:
        pos, inverse = torch.unique(torch.tensor(plan.slots), return_inverse=True)
        index = {g: k for k, g in enumerate(plan.screens)}
        return _ForwardRows(
            plan,
            pos,
            inverse,
            torch.tensor([index[self.screen_of[i]] for i in plan.slots]),
        )


def _shuffle(pool, generator):
    return [pool[i] for i in torch.randperm(len(pool), generator=generator).tolist()]


class CyclicNegativeQueue:
    """DrawDistinct with a cursor into the current permutation."""

    def __init__(self, pool: Sequence[int], generator: torch.Generator):
        self.pool = tuple(pool)
        if not self.pool or len(set(self.pool)) != len(self.pool):
            raise ValueError("negative pool must be nonempty and distinct")
        if not isinstance(generator, torch.Generator):
            raise ValueError("an explicit torch.Generator is required")
        self.generator = generator
        self.queue = _shuffle(self.pool, generator)
        self.cursor = 0

    def draw_distinct(self, k: int) -> list[int]:
        if type(k) is not int or not 1 <= k <= len(self.pool):
            raise ValueError("require 1 <= k <= pool size")
        start = self.cursor
        if start + k <= len(self.pool):
            self.cursor += k
            return self.queue[start : self.cursor]
        tail = self.queue[start:]
        deferred = set(tail)
        fresh = _shuffle(self.pool, self.generator)
        self.queue = [j for j in fresh if j not in deferred] + [
            j for j in fresh if j in deferred
        ]
        self.cursor = k - len(tail)
        return tail + self.queue[: self.cursor]


class CMMISBatchSampler(Sampler[CMMISBatchPlan]):
    def __init__(self, dataset: HierarchicalRankingDataset, generator: torch.Generator):
        self.data = dataset
        self.cfg = dataset.config
        if not isinstance(generator, torch.Generator):
            raise ValueError("an explicit torch.Generator is required")
        self.generator = generator
        self.mass = torch.tensor(
            [dataset.A_tau[g] for g in dataset.screens], dtype=torch.float64
        )
        self.m = self.cfg.b_mac // self.cfg.l_mac

    def __len__(self):
        return (self.data.N + self.cfg.b_cov - 1) // self.cfg.b_cov

    def _window_violation(self, z: list[int]) -> tuple[int, int] | None:
        data, cfg = self.data, self.cfg
        entities = [data.screen_of[i][0] for i in z]
        width = min(cfg.b_cov, data.N)
        window = Counter(entities[:width])
        for v, c in enumerate(entities):
            if len(window) > cfg.l_cov:
                return v, len(window)
            window[c] -= 1
            if not window[c]:
                del window[c]
            window[entities[(v + width) % data.N]] += 1
        return None

    def _interleave(
        self, by_entity: dict[int, list[list[int]]], width: int
    ) -> list[int]:
        wall_min = max(1, width - 1)
        walls: list[tuple[int, list[int]]] = []
        small: list[list[int]] = []
        for c, entity_blocks in sorted(
            by_entity.items(), key=lambda kv: -sum(len(b) for b in kv[1])
        ):
            total = sum(len(b) for b in entity_blocks)
            if total < wall_min:
                small.append([i for b in entity_blocks for i in b])
                continue
            current: list[int] = []
            entity_walls: list[list[int]] = []
            for block in entity_blocks:
                current.extend(block)
                if len(current) >= wall_min:
                    entity_walls.append(current)
                    current = []
            if current:
                entity_walls[-1].extend(current)
            walls.extend((c, w) for w in entity_walls)
        if not walls or not small:
            return [i for _, w in walls for i in w] + [i for s in small for i in s]
        # Prefer gaps flanked by the same large entity (window touches at most 2 entities).
        same_gaps = [
            k
            for k in range(len(walls))
            if walls[k][0] == walls[(k + 1) % len(walls)][0]
        ]
        diff_gaps = [
            k
            for k in range(len(walls))
            if walls[k][0] != walls[(k + 1) % len(walls)][0]
        ]
        gap_order = same_gaps + diff_gaps
        slots: list[list[list[int]]] = [[] for _ in range(len(walls))]
        for idx, rows in enumerate(small):
            slots[gap_order[idx % len(gap_order)]].append(rows)
        z: list[int] = []
        for (_, wall), inserted in zip(walls, slots, strict=True):
            z.extend(wall)
            for rows in inserted:
                z.extend(rows)
        return z

    def _coverage(self):
        data, cfg = self.data, self.cfg
        by_entity: dict[int, list[list[int]]] = defaultdict(list)
        for g, p in data.positives.items():
            perm = _shuffle(p, self.generator)
            for start in range(0, len(p), cfg.b_blk):
                by_entity[g[0]].append(perm[start : start + cfg.b_blk])
        width = min(cfg.b_cov, data.N)
        z = [i for c in sorted(by_entity) for b in by_entity[c] for i in b]
        violation = self._window_violation(z)
        if violation is not None:
            alt = self._interleave(by_entity, width)
            if self._window_violation(alt) is None:
                z = alt
            else:
                v, count = violation
                raise ValueError(
                    f"circular window at {v} width {width} has {count} entities"
                    f", increase l_cov={cfg.l_cov} or reduce b_cov"
                )
        offset = torch.randint(data.N, (), generator=self.generator).item()
        return z[offset:] + z[:offset]

    def __iter__(self) -> Iterator[CMMISBatchPlan]:
        data, cfg = self.data, self.cfg
        z = self._coverage()
        for start in range(0, data.N, cfg.b_cov):
            slots = z[start : start + cfg.b_cov]
            count = len(slots)
            draws = torch.multinomial(
                self.mass, cfg.l_mac, replacement=True, generator=self.generator
            )
            for index in draws.tolist():
                perm = _shuffle(data.positives[data.screens[index]], self.generator)
                slots.extend(perm[k % len(perm)] for k in range(self.m))
            screens = tuple(dict.fromkeys(data.screen_of[i] for i in slots))
            entities = tuple(dict.fromkeys(g[0] for g in screens))
            if len(entities) > cfg.l_max:
                raise ValueError("active entities exceed l_max")
            if len(screens) > cfg.k_total:
                raise ValueError(f"k_total={cfg.k_total} below J_t={len(screens)}")
            rho = count / len(slots)
            a = torch.tensor([data.a_tau[i] for i in slots], dtype=torch.float64)
            yield CMMISBatchPlan(
                tuple(slots),
                screens,
                entities,
                count,
                rho,
                a / (rho / data.N + (1 - rho) * a),
            )


@dataclass(frozen=True)
class CMMISBatch:
    """Screen s uses neg_ids[neg_offsets[s]:neg_offsets[s+1]].

    Each negative scale includes the inverse sample count within its group.
    """

    unique_entity_ids: Tensor
    unique_pos_ids: Tensor
    slot_to_unique_pos: Tensor
    screens: tuple[ScreenID, ...]
    slot_to_screen: Tensor
    neg_offsets: Tensor
    neg_ids: Tensor
    neg_weights: Tensor
    neg_stratum_scales: Tensor
    mis_weights: Tensor
    rho_t: float
    b_cov_t: int
    b_mac: int

    @property
    def num_active_entities(self):
        return self.unique_entity_ids.numel()

    @property
    def num_active_screens(self):
        return len(self.screens)


def _allocate(sizes: list[int], k: int) -> list[int]:
    """Give each nonempty group one draw, then fill in round-robin order."""
    counts = [1] * len(sizes)
    remaining = k - len(sizes)
    while remaining:
        for h, size in enumerate(sizes):
            if counts[h] < size:
                counts[h] += 1
                remaining -= 1
                if not remaining:
                    break
    return counts


class CMMISCollator:
    def __init__(self, dataset: HierarchicalRankingDataset, generator: torch.Generator):
        self.data = dataset
        self.queues = {
            g: CyclicNegativeQueue(n, generator) for g, n in dataset.negatives.items()
        }
        self.strata = {
            g: [CyclicNegativeQueue(n, generator) for n in groups]
            for g, groups in dataset.strata.items()
        }

    def __call__(self, rows: _ForwardRows) -> CMMISBatch:
        if get_worker_info() is not None:
            raise ValueError("stateful CM-MIS queues require num_workers=0")
        plan, cfg = rows.plan, self.data.config
        cap = min(cfg.k_blk, cfg.k_total // len(plan.screens))
        ids, scales, offsets = [], [], [0]
        for g in plan.screens:
            size = self.data.M_g[g]
            k = min(size, cap)
            if not 1 <= k <= size:
                raise ValueError("k_total must cover all active screens")
            if cfg.stratified_negatives and k >= len(self.strata[g]):
                groups = self.strata[g]
                counts = _allocate([len(q.pool) for q in groups], k)
                for q, count in zip(groups, counts, strict=True):
                    ids.extend(q.draw_distinct(count))
                    scales.extend([len(q.pool) / size / count] * count)
            else:
                ids.extend(self.queues[g].draw_distinct(k))
                scales.extend([1 / k] * k)
            offsets.append(len(ids))
        if len(ids) > cfg.k_total:
            raise ValueError("negative allocation exceeds k_total")
        return CMMISBatch(
            torch.tensor(plan.entities),
            rows.unique_pos_ids,
            rows.slot_to_unique_pos,
            plan.screens,
            rows.slot_to_screen,
            torch.tensor(offsets),
            torch.tensor(ids),
            torch.tensor([self.data.w_tilde[j] for j in ids], dtype=torch.float64),
            torch.tensor(scales, dtype=torch.float64),
            plan.mis_weights,
            plan.rho_t,
            plan.b_cov_t,
            cfg.b_mac,
        )


def make_cm_mis_loader(
    dataset: HierarchicalRankingDataset, *, seed: int, num_workers: int = 0
) -> DataLoader:
    """Keep the same loader across epochs so queue cursors persist."""
    if num_workers != 0:
        raise ValueError("stateful CM-MIS queues require num_workers=0")
    root = torch.Generator().manual_seed(seed)
    positive, negative = torch.randint(2**63 - 1, (2,), generator=root).tolist()
    return DataLoader(
        dataset,
        batch_size=None,
        sampler=CMMISBatchSampler(dataset, torch.Generator().manual_seed(positive)),
        collate_fn=CMMISCollator(dataset, torch.Generator().manual_seed(negative)),
        num_workers=0,
        generator=root,
    )
