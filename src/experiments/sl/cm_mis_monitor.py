"""Diagnostics of the CM-MIS sampler in one phase of stage two (design
``docs/specs/2026-12-13-coverage-macro-mis-sampler.md``): what each step drew and
how its loss splits, and over the phase the exposure of every screen and line, the
replay frequencies against the target ``A_g`` and a check of each coverage pass.
It counts the batches it is given and reads no random number generator."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
import torch
from torch import Tensor

from src.data.cm_mis import CMMISBatch, HierarchicalRankingDataset


class CMMISMonitor:
    def __init__(self, data: HierarchicalRankingDataset, rows: int):
        self.data = data
        self.steps_per_pass = len_pass(data)
        self.index = {g: k for k, g in enumerate(data.screens)}
        count = len(data.screens)
        self.coverage = np.zeros(count, dtype=np.int64)  # coverage slots of a screen
        self.replay = np.zeros(count, dtype=np.int64)  # replay slots
        self.replay_blocks = np.zeros(count, dtype=np.int64)  # replay screen draws
        self.negatives = np.zeros(count, dtype=np.int64)  # negatives drawn
        self.seen = np.zeros(rows, dtype=bool)  # every negative row drawn once
        self.pass_counts: Counter[int] = Counter()
        self.passes: list[dict[str, Any]] = []
        self.steps = 0

    def observe(self, batch: CMMISBatch, slot_losses: Tensor) -> dict[str, Any]:
        """The record of one step; ``slot_losses`` the slots' losses (no gradient)."""
        slots = batch.unique_pos_ids[batch.slot_to_unique_pos].tolist()
        cover, b = batch.b_cov_t, len(slots)
        screens = [self.index[g] for g in batch.screens]
        of_slot = batch.slot_to_screen.tolist()
        for u, s in enumerate(of_slot):
            (self.coverage if u < cover else self.replay)[screens[s]] += 1
        block = self.data.config.b_mac // self.data.config.l_mac
        for start in range(cover, b, block):
            self.replay_blocks[screens[of_slot[start]]] += 1
        offsets = batch.neg_offsets.tolist()
        sizes = np.diff(offsets)
        for s, size in zip(screens, sizes):
            self.negatives[s] += int(size)
        self.seen[batch.neg_ids.numpy()] = True
        self.pass_counts.update(slots[:cover])
        self.steps += 1
        if self.steps % self.steps_per_pass == 0:
            self.close_pass()
        w = batch.mis_weights.double()
        loss = slot_losses.detach().double().cpu()
        weighted = w * loss / b
        return {
            "lines": batch.num_active_entities,
            "screens": batch.num_active_screens,
            "slots": b, "coverage_slots": cover, "rho_t": batch.rho_t,
            "duplicate_fraction": 1 - len(set(slots)) / b,
            "negatives": len(batch.neg_ids),
            "negatives_per_screen_min": int(sizes.min()),
            "negatives_per_screen_max": int(sizes.max()),
            "mis_weight_mean": float(w.mean()), "mis_weight_min": float(w.min()),
            "mis_weight_max": float(w.max()),
            "ess_fraction": float(w.sum() ** 2 / (w**2).sum() / b),
            "coverage_loss": float(weighted[:cover].sum()),
            "replay_loss": float(weighted[cover:].sum()),
        }  # fmt: skip

    def close_pass(self) -> None:
        counts = self.pass_counts
        self.passes.append({
            "pass": len(self.passes), "steps": self.steps,
            "positives": len(counts), "of": self.data.N,
            "exactly_once": len(counts) == self.data.N and set(counts.values()) == {1},
        })  # fmt: skip
        self.pass_counts = Counter()

    def summary(self) -> tuple[dict[str, Any], list[dict], list[dict]]:
        """The phase's record, and its rows of each screen and of each line."""
        data = self.data
        target = np.array([data.A_tau[g] for g in data.screens])
        draws = self.replay_blocks.sum()
        freq = self.replay_blocks / max(1, draws)
        lines = sorted({g[0] for g in data.screens})
        at = {c: k for k, c in enumerate(lines)}
        line_target, line_freq = np.zeros(len(lines)), np.zeros(len(lines))
        for k, g in enumerate(data.screens):
            line_target[at[g[0]]] += target[k]
            line_freq[at[g[0]]] += freq[k]
        screens = []
        for k, g in enumerate(data.screens):
            negatives = np.asarray(data.negatives[g])
            screens.append({
                "line": g[0], "study": g[1], "screen": g[2],
                "positives": data.P_g[g], "negatives": data.M_g[g],
                "target_mass": float(target[k]),
                "replay_frequency": float(freq[k]),
                "coverage_slots": int(self.coverage[k]),
                "replay_slots": int(self.replay[k]),
                "negatives_drawn": int(self.negatives[k]),
                "negatives_seen_fraction": float(self.seen[negatives].mean()),
            })  # fmt: skip
        by_line = []
        for c in lines:
            mine = [s for s in screens if s["line"] == c]
            by_line.append({
                "line": c,
                "positives": sum(s["positives"] for s in mine),
                "target_mass": float(line_target[at[c]]),
                "replay_frequency": float(line_freq[at[c]]),
                "coverage_slots": sum(s["coverage_slots"] for s in mine),
                "replay_slots": sum(s["replay_slots"] for s in mine),
                "negatives_drawn": sum(s["negatives_drawn"] for s in mine),
            })  # fmt: skip
        record = {
            "steps": self.steps, "steps_per_pass": self.steps_per_pass,
            "passes": self.passes,
            # None: the phase ended before its first pass, no pass was checked
            "passes_exactly_once": all(p["exactly_once"] for p in self.passes)
            if self.passes else None,
            "replay_draws": int(draws),
            "replay_screen_total_variation": float(np.abs(freq - target).sum() / 2),
            "replay_line_total_variation": float(
                np.abs(line_freq - line_target).sum() / 2
            ),
        }  # fmt: skip
        return record, screens, by_line


def len_pass(data: HierarchicalRankingDataset) -> int:
    """The steps of one coverage pass, ``T = ceil(N / b_cov)``."""
    return -(-data.N // data.config.b_cov)


def gradient_cosine(
    coverage: Tensor, replay: Tensor, parameters: list[torch.nn.Parameter]
) -> float:
    """The cosine of the gradients of the coverage and the replay parts of a step's
    loss over ``parameters`` (the graph is kept for the step's own backward)."""
    one = torch.autograd.grad(
        coverage, parameters, retain_graph=True, allow_unused=True
    )
    two = torch.autograd.grad(replay, parameters, retain_graph=True, allow_unused=True)
    a = torch.cat([g.flatten() for g in one if g is not None])
    b = torch.cat([g.flatten() for g in two if g is not None])
    return float(torch.nn.functional.cosine_similarity(a, b, dim=0))
