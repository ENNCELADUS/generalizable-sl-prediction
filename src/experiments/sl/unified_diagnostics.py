"""Why an arm of the unified study ranks SL pairs as it does: reads and patches of
its selected weights (``best.pt``) with nnsight. No model trains, and only the
validation rows are scored (no test row).

Design: ``docs/specs/2026-12-29-state-transition-operator-design.md`` §6 (local). One
call takes the finished runs of one seed; runs with equal inputs share one load of the
data. A traced pass (``OperatorPass``, ``HeadPass``, ``TokenPass``, ``LinePass``,
``ControlPass``, ``ContrastPass``) repeats the model's own computation with a named
point (an identity layer) at each value that a read or a patch takes; the run stops
when a pass and the model's score differ. A run folder without ``best.pt`` (a fit of
the search, ``--fit-only``) gives the selected weights of its ``resume.pt``.

Per run, ``<out>/<run>.json``:

- ``operator`` (the operator form, ``operator_record``): the second difference and
  its parts (the curvature of the readout, the change of the operator with the
  state), the shift of the second step, and the validation metrics with the state or
  one token patched.
- ``tokens`` (with cell-program tokens, ``token_record``): the queries, their
  attention and the tokens.
- ``parts`` (the shared form, ``head_record``): the two parts of the head in two
  parts, a tied head, the flag, the score without the pair term; of a one-pass head,
  its score on the reference.
- ``line`` (with the token encoders, ``line_record``; design:
  ``docs/specs/2026-12-30-unified-transformer-backbone-design.md`` §4): the
  validation metrics with the state tokens of the line, one of them, the pass
  without a gene, a layer of the ``StateOperator`` or the line part of ``V``
  patched, and the reads of a grid of genes in every validation line.
- ``sources`` (with the token encoders, ``source_record``): the attention of the
  gene token over the sources, and the validation metrics without each source.
- ``contrast`` (the line-contrast operator, ``contrast_state_record``; design:
  ``docs/specs/2026-12-31-line-contrast-operator-design.md`` §3): for the
  validation rows and for the SL training rows, the metric with the state of the
  line, the line part ``E`` or a term of the head patched, and the reads of ``F``.
- ``grid`` (``grid_record``): a grid of gene pairs scored in every validation line,
  split into line, gene, pair, line-by-gene and line-by-pair parts.
- ``gradients`` (``gradient_record``): the SL and GeneEffect gradients at the shared
  modules on training steps.

``<out>/swap.json`` (``swap_record``): the head of each run of the shared form on the
cached ``V`` and ``R`` of each other.

``python -m src.experiments.sl.unified_diagnostics RUN_DIR [RUN_DIR ...] --out DIR``
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from nnsight import NNsight
from scipy.stats import spearmanr
from torch import Tensor, nn
from torch.nn import functional as F

from src.data.cm_mis import make_cm_mis_loader
from src.data.io import write_json
from src.experiments.run_dir import git_revision
from src.experiments.sl import embedding, unified
from src.experiments.sl.benchmark_baselines import (
    METRICS,
    STUDY_KEYS,
    line_records,
    list_records,
    sl_metrics,
    training_rate,
)
from src.model.sl_embedding import SYMMETRIC, Line
from src.model.sl_unified import SET_SIZE, UnifiedModel, phi
from src.model.stack_encoder import half

log = logging.getLogger(__name__)

#: The genes of the grid of ``grid_record`` and the seed of their draw.
GRID_GENES, SEED = 64, 0
#: The stream of the loader of ``gradient_record``.
GRADIENT_PART = 31
#: The rows of one traced pass (the range of the first-step values of
#: ``operator_record`` is of the rows of one pass).
CHUNK = 16384
#: The scales of the second part of the head in two parts (``head_record``).
SCALES = (0.5, 2.0, 4.0)
#: The terms of the line part in the head of the line-contrast operator.
CONTRAST_TERMS = ("sum", "reference_product", "effect_product")
#: ``contrast_state_record``: the seeded maps to another line, the principal axes of
#: the state that are moved one at a time, and the numbers of first axes that are kept.
MAPS, AXES, KEPT = 4, 8, (1, 2, 4, 8, 16)


def points(module: nn.Module, names: Sequence[str]) -> None:
    for name in names:
        setattr(module, name, nn.Identity())


class OperatorPass(nn.Module):
    """``UnifiedModel.head_score`` of the operator form for rows of one line with the
    state ``z`` (k, width) and its ``mask`` (k,). Points: ``state``; ``first_in`` and
    ``second_in``, the state that the operator reads at each step (2, rows, k, width;
    the two orders); ``first`` and ``second``, the steps; ``pooled`` (5, rows, width)
    and ``value`` (5, rows), of the states c, A, B, AB, BA."""

    def __init__(self, model: UnifiedModel) -> None:
        super().__init__()
        self.model = model
        points(self, ("state", "first_in", "first", "second_in", "second", "pooled",
                      "value"))  # fmt: skip

    def forward(self, u_a: Tensor, u_b: Tensor, z: Tensor, mask: Tensor) -> Tensor:
        m = self.model
        u = torch.stack([u_a[..., : m.width], u_b[..., : m.width]]).unsqueeze(-2)
        there = u.ne(0).any(dim=-1, keepdim=True).to(z.dtype)
        gate = torch.tanh(m.operator_gate)

        def step(u: Tensor, there: Tensor, z: Tensor) -> Tensor:
            pair = torch.cat([u.expand_as(z), z], dim=-1)
            return gate * m.fusion["adapter"](pair) * there

        z = self.state(z)
        start = z.expand(2, u.shape[1], *z.shape)
        one = start + self.first(step(u, there, self.first_in(start)))
        # the other gene of each row acts on the state after the first
        two = one + self.second(step(u.flip(0), there.flip(0), self.second_in(one)))
        pooled = self.pooled(m.pooled(torch.cat([start[:1], one, two]), mask))
        value = self.value(m.geneeffect_head["value"](pooled)[..., 0])
        e = 0.5 * (value[3] + value[4]) - (value[1] + value[2]) + value[0]
        return -torch.exp(m.score_scale) * e * there[0, :, 0, 0] * there[1, :, 0, 0]


class HeadPass(nn.Module):
    """``GeneLineModel.head_score`` of a head of the shared form on ``V`` and on the
    reference ``R`` of the two genes of each row. Points: ``reference`` and ``line``
    (``phi`` of each); of the head in two parts, ``flag`` and the two parts of the
    score, ``prior`` (on the reference) and ``delta`` (on the difference)."""

    def __init__(self, model: UnifiedModel) -> None:
        super().__init__()
        self.model = model
        points(self, ("reference", "line", "flag", "prior", "delta"))

    def forward(self, v_a, v_b, r_a, r_b, cell, flag) -> Tensor:
        m = self.model
        reference = self.reference(phi(r_a, r_b))
        line = self.line(phi(v_a, v_b))
        if m.head_form in SYMMETRIC:
            return m.head(line).squeeze(-1)
        parts = [reference, self.flag(flag.unsqueeze(-1).to(line.dtype))]
        if m.subgroups:
            parts[1:1] = [cell]
        prior = self.prior(m.head[0](torch.cat(parts, dim=-1)))
        return (prior + self.delta(m.head[1](line - reference))).squeeze(-1)


class TokenPass(nn.Module):
    """The cell-program tokens (1, K, width) of one set of cell tokens."""

    def __init__(self, model: UnifiedModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, cells: Tensor, mask: Tensor) -> Tensor:
        m = self.model
        x = m.cell_block(cells, cells, mask)
        return m.pool(m.queries.expand(len(x), -1, -1), x, mask)


class ControlPass(nn.Module):
    """The pass without a gene of the ``StateOperator`` on the state tokens ``state``
    (k, width) of one line: (k, width). The layers of the stack are its points."""

    def __init__(self, model: UnifiedModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, state: Tensor, mask: Tensor) -> Tensor:
        t = self.model.transition
        with half(state, t.bf16):
            out = t.stack(state[None], context=t.none.expand(1, 1, -1), mask=mask[None])
        return out[0].float()


class LinePass(nn.Module):
    """``UnifiedModel.head_score`` of a model with the token encoders (not of the
    contrast head) for rows of one line with cells: its state tokens ``state``
    (k, width; ``Z_c``), their ``mask`` (k,) and its basal mean token ``mean``.
    ``r_a``, ``r_b``: the two genes on the reference input. Points: ``vectors``,
    ``V`` of the genes of the rows (A of each row, then B); ``head``, the
    ``HeadPass``; with the read and the adapter, ``read``, the weights of each gene
    over the state tokens; with a ``StateOperator``, the layers of its stack in
    the gene pass, ``control`` (the input: the pass without a gene), ``change``
    (genes, k, width), ``pooled`` (its mean over the tokens) and ``effect``
    (``W_e`` of that)."""

    def __init__(self, model: UnifiedModel) -> None:
        super().__init__()
        self.model = model
        self.head = HeadPass(model)
        points(self, ("read", "control", "change", "pooled", "effect", "vectors"))

    def forward(self, u_a, u_b, r_a, r_b, state, mask, mean, control=None) -> Tensor:
        m, t = self.model, self.model.transition
        p = torch.cat([u_a, u_b])
        has = p.ne(0).any(dim=-1)
        if t is None:
            alpha = self.read(m.weights(p, state[None], mask[None])[0])
            some = torch.tensor(True, device=p.device)
            v = m.fuse(p, m.state_norm(mean + alpha @ state), some, p[:, :0])
        else:
            tokens = torch.stack([t.none.expand(len(p), -1), p], dim=1)
            with half(state, t.bf16):
                after = t.stack(
                    state.expand(len(p), -1, -1),
                    context=tokens,
                    mask=mask.expand(len(p), -1),
                    context_mask=torch.stack([torch.ones_like(has), has], dim=1),
                )
            change = (after.float() - self.control(control)) * has[:, None, None]
            there = mask[:, None].to(state.dtype)
            change = self.change(change)
            pooled = self.pooled((change * there).sum(dim=1) / there.sum())
            v = (p + self.effect(t.out(pooled))) * has[:, None].to(p.dtype)
        v_a, v_b = self.vectors(v).chunk(2)
        flag = torch.zeros(len(v_a), device=v.device)
        return self.head(v_a, v_b, r_a, r_b, None, flag)


class ContrastPass(nn.Module):
    """``UnifiedModel.head_score`` of the line-contrast operator for rows of one line:
    ``p`` (genes, width), the gene vectors; ``a`` and ``b`` (rows,), the places in
    ``p`` of the two genes of each row; ``state`` (width,), ``h_c``; ``centre``
    (genes, width), the mean of ``F(p, h)`` over the reference lines; ``others``
    (lines, genes, width), ``E`` of the genes in those lines. ``F``
    (``model.fusion.adapter``) runs one time, so its layers are points too. Points:
    ``state``; ``effect``, ``E`` (genes, width) of the genes in the line; ``terms``
    (3, rows), the score of each term of the line part (``CONTRAST_TERMS``)."""

    def __init__(self, model: UnifiedModel) -> None:
        super().__init__()
        self.model = model
        points(self, ("state", "effect", "terms"))

    def forward(self, p, a, b, state, centre, others) -> Tensor:
        m, width = self.model, self.model.width
        h = self.state(state).expand(len(p), -1)
        there = p.ne(0).any(dim=-1, keepdim=True).to(p.dtype)
        delta = m.fusion["adapter"](torch.cat([p, h], dim=-1)) * there
        e = self.effect(delta - centre)
        e_a, e_b, r_a, r_b = e[a], e[b], p[a], p[b]
        q = e_a * e_b - (others[:, a] * others[:, b]).mean(dim=0)
        static = torch.cat([r_a + r_b, r_a * r_b], dim=-1)
        static = F.pad(static, (0, m.head[0].in_features - 2 * width))
        first, second = m.head[1].weight[0], m.head[2].weight[0]
        terms = self.terms(torch.stack([
            (e_a + e_b) @ first[:width],
            (r_a * e_b + e_a * r_b) @ first[width:],
            q @ second,
        ]))  # fmt: skip
        return m.head[0](static)[:, 0] + terms.sum(dim=0)


# ------------------------------------------------------------------ rows and metrics


def blocks(line_of: Tensor, chunk: int) -> Iterator[tuple[int, Tensor]]:
    """Each line of ``line_of`` with the positions of its rows, ``chunk`` at a time."""
    for line in line_of.unique().tolist():
        mine = torch.nonzero(line_of == line).squeeze(1)
        for start in range(0, len(mine), chunk):
            yield line, mine[start : start + chunk]


class Rows:
    """Values of the scored rows, written a chunk at a time."""

    def __init__(self, count: int) -> None:
        self.count, self.values = count, {}

    def put(self, name: str, where: Tensor, value: Tensor) -> None:
        value = value.detach().double().cpu().numpy()
        if name not in self.values:
            self.values[name] = np.full((self.count, *value.shape[1:]), np.nan)
        self.values[name][where.cpu().numpy()] = value

    def __getitem__(self, name: str) -> np.ndarray:
        return self.values[name]


class Held:
    """The rows of one split of a run (the validation rows): their metric and their
    lines."""

    def __init__(
        self, data: embedding.Data, config: Mapping[str, Any], split: str = "val"
    ) -> None:
        self.split = split
        self.at = np.flatnonzero((data.rows["split"] == split).to_numpy())
        self.rows = data.rows.iloc[self.at]
        self.line = self.rows["line"].to_numpy()
        self.top_k = int(config["top_k"])

    def metric(self, score: np.ndarray, keep: np.ndarray | None = None) -> float:
        """The four-metric mean of ``score`` on the validation lines (of the rows
        of ``keep``)."""
        keep = slice(None) if keep is None else keep
        held = sl_metrics(
            self.rows[keep],
            np.asarray(score, np.float64)[keep],
            self.top_k,
        )[self.split]
        return float(np.mean([held[m] for m in METRICS]))

    def lines(self, value, keep: np.ndarray | None = None) -> float:
        """The mean over the lines of ``value(rows of the line)`` (a mask)."""
        keep = np.ones(len(self.line), bool) if keep is None else keep
        out = [value((self.line == line) & keep) for line in np.unique(self.line)]
        return float(np.nanmean(out)) if out else float("nan")

    def agreement(self, a, b, rank: bool = True, keep=None) -> float:
        """The correlation of ``a`` and ``b`` in a line (of the ranks with
        ``rank``; of the rows of ``keep``), the mean over the lines with a spread of
        both."""

        def one(rows: np.ndarray) -> float:
            x, y = a[rows], b[rows]
            if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
                return float("nan")
            return float(spearmanr(x, y)[0] if rank else np.corrcoef(x, y)[0, 1])

        return self.lines(one, keep)

    def by_line(
        self, score: np.ndarray, keep: np.ndarray | None = None
    ) -> dict[str, float]:
        """The mean of the four metrics of ``score`` (on the rows of ``keep``) in
        each validation line that has both classes there."""
        keep = slice(None) if keep is None else keep
        frame = self.rows[keep][[*STUDY_KEYS, "label"]].assign(
            scorer="model", score=np.asarray(score, np.float64)[keep]
        )
        lines = line_records(list_records(frame, self.top_k))
        return dict(zip(lines["model_id"], lines[METRICS].mean(axis=1).tolist()))

    def score(self, score: np.ndarray, base: np.ndarray | None = None) -> dict:
        out = {"metric": self.metric(score), "lines": self.by_line(score)}
        return out if base is None else out | {"agreement": self.agreement(score, base)}


def close(a: Tensor, b: Tensor, what: str, absolute: bool = False) -> float:
    """The largest difference of the traced pass ``a`` and the model's ``b``; an
    error at 1e-4 (``absolute``) or at 1e-4 of one plus the largest ``b``."""
    gap = float((a - b).abs().max()) if len(a) else 0.0
    scale = 1.0 if absolute or not len(b) else 1.0 + float(b.abs().max())
    if not gap < 1e-4 * scale:
        raise ValueError(f"{what}: the traced pass is not the model's score ({gap})")
    return gap


def cosines(x: Tensor) -> float:
    """The mean cosine of two different rows of ``x``."""
    c = F.normalize(x.double(), dim=-1)
    c = c @ c.T
    return float(c[~torch.eye(len(c), dtype=torch.bool, device=c.device)].mean())


def two_way(x: Tensor) -> dict[str, float]:
    """The shares of the squared size of ``x`` (lines, genes, ...): ``mean``, its
    mean over the lines and the genes; ``gene``, the mean of a gene over the lines
    less that mean; ``line``, the mean of a line over the genes less it; and
    ``gene_line``, the rest. The four add to one."""
    x = x.double().reshape(*x.shape[:2], -1)
    mean = x.mean(dim=(0, 1), keepdim=True)
    gene, line = x.mean(dim=0, keepdim=True) - mean, x.mean(dim=1, keepdim=True) - mean
    lines, genes = x.shape[:2]
    size = float(x.square().sum().clamp_min(1e-30))
    return {
        "mean": float(mean.square().sum()) * lines * genes / size,
        "gene": float(gene.square().sum()) * lines / size,
        "line": float(line.square().sum()) * genes / size,
        "gene_line": float((x - mean - gene - line).square().sum()) / size,
    }


def follows(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """The rank correlation of ``x`` and ``y`` (lines, genes; a NaN of ``y`` is
    left out): over every cell, of the means of the genes over the lines, and in a
    gene over the lines (the mean over the genes with five or more lines)."""

    def rank(a: np.ndarray, b: np.ndarray) -> float:
        keep = np.isfinite(b)
        if keep.sum() < 5 or np.ptp(a[keep]) == 0 or np.ptp(b[keep]) == 0:
            return float("nan")
        return float(spearmanr(a[keep], b[keep])[0])

    seen = np.isfinite(y).any(axis=0)
    in_gene = [rank(x[:, g], y[:, g]) for g in range(x.shape[1])]
    # the mean of a gene: of both over the lines with its ``y``
    known = np.where(np.isfinite(y), x, np.nan)[:, seen]
    return {
        "cells": rank(x.ravel(), y.ravel()),
        "genes": rank(np.nanmean(known, axis=0), np.nanmean(y[:, seen], axis=0))
        if seen.any() else float("nan"),
        "lines_in_a_gene": float(np.nanmean(in_gene))
        if np.isfinite(in_gene).any() else float("nan"),
    }  # fmt: skip


def grid_genes(
    model: UnifiedModel, pairs: embedding.PairRows, at: Tensor
) -> np.ndarray:
    """``GRID_GENES`` genes of the rows ``at`` with a vector: one seeded draw."""
    u = model.gene_vectors()
    genes = torch.cat([pairs.a[at], pairs.b[at]]).unique()
    genes = genes[(genes >= 0) & (genes < len(u) - 1)]
    genes = genes[u[genes].ne(0).any(dim=-1)].cpu().numpy()
    rng = np.random.default_rng(SEED)
    return np.sort(rng.choice(genes, min(GRID_GENES, len(genes)), replace=False))


def norm(x: Tensor) -> Tensor:
    return x.norm(dim=-1)


# --------------------------------------------------------------------- the operator


@embedding.scoring
def operator_record(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Of the operator form (module docstring; the design's A.1 to A.3, B.2, B.3)."""
    held = Held(data, config)
    at = torch.tensor(held.at, device=data.device)
    line_of, u = pairs.line[at], pairs.vectors(model.gene_vectors())
    traced = NNsight(OperatorPass(model))
    readout = model.geneeffect_head["value"]
    scale = float(model.score_scale.exp())
    states: dict[int, tuple[Tensor, Tensor]] = {}

    def state(line: int) -> tuple[Tensor, Tensor]:
        if line not in states:
            tokens = embedding.one_line(model, data, line, None, None)
            z, mask = model.state(tokens.block())
            states[line] = (z[0], mask[0])
        return states[line]

    other = embedding.other_lines(data, config)[0]
    held_lines = sorted(set(line_of.tolist()))
    k = model.programs
    trained = [state(int(i)) for i in data.training_lines]
    # with cell-program tokens: the mean of each token over the lines that have them
    mean_state = (
        torch.stack([z for z, _ in trained if len(z) == k]).mean(dim=0)
        if k else None
    )  # fmt: skip
    trained = torch.stack([model.pooled(z, mask) for z, mask in trained])
    if mean_state is None:
        mean_state = trained.mean(dim=0, keepdim=True)

    def like(line: int, z: Tensor) -> Tensor:
        """``z`` as a state of ``line``: its mean token at each token when the two
        lines have another number of tokens."""
        own = state(line)[0]
        return z if z.shape == own.shape else z.mean(dim=0).expand_as(own)

    def passed(line: int, where: Tensor, state_=None, first_in=None, additive=False):
        z, mask = state(line)
        rows = at[where]
        with traced.trace(u[pairs.a[rows]], u[pairs.b[rows]], z, mask):
            if state_ is not None:
                traced.state.output = state_
            start = traced.first_in.output
            if first_in is not None:
                traced.first_in.output = first_in.expand_as(start)
            first = traced.first.output.save()
            if additive:  # the second step reads the unperturbed state
                traced.second_in.output = start
            second = traced.second.output.save()
            pooled = traced.pooled.output.save()
            hidden = traced.model.geneeffect_head["value"][0].output.save()
            value = traced.value.output.save()
            score = traced.output.save()
        return {"first": first, "second": second, "pooled": pooled, "hidden": hidden,
                "value": value, "score": score}  # fmt: skip

    rows = Rows(len(at))
    patches: dict[str, Any] = {
        "other_line": lambda line: {"state_": like(line, state(other[line])[0])},
        "mean_state": lambda line: {"state_": like(line, mean_state)},
        "additive": lambda line: {"additive": True},
    }
    if k > 1:
        patches["mean_token"] = lambda line: {
            "state_": state(line)[0].mean(dim=0, keepdim=True).expand(k, -1)
        }
        for t in range(k):

            def knocked(line: int, t: int = t) -> dict[str, Tensor]:
                z = state(line)[0].clone()
                z[t] = (z.sum(dim=0) - z[t]) / (k - 1)
                return {"state_": z}

            def crossed(line: int, t: int = t) -> dict[str, Tensor]:
                z = state(line)[0].clone()
                z[t] = state(other[line])[0][t]
                return {"state_": z}

            patches[f"token_{t}_knocked"] = knocked
            patches[f"token_{t}_other_line"] = crossed
    for line, where in blocks(line_of, CHUNK):
        base = passed(line, where)
        own = at[where]
        tokens = embedding.one_line(model, data, line, None, None)
        flag = pairs.combinatorial[own]
        close(
            base["score"],
            model.head_score(u[pairs.a[own]], u[pairs.b[own]], flag, tokens),
            "operator",
        )
        rows.put("score", where, base["score"])
        rows.put("value", where, base["value"].T)
        pooled, hidden = base["pooled"], base["hidden"]
        first, second = base["first"].mean(dim=-2), base["second"].mean(dim=-2)
        # the first-order form of the readout at the state of the line
        bend = 0.5 * (pooled[3] + pooled[4]) - pooled[1] - pooled[2] + pooled[0]
        _, linear = torch.func.jvp(lambda x: readout(x)[..., 0], (pooled[0],), (bend,))
        rows.put("e_operator", where, linear)
        # gene B on the state after A against gene B on the state of the line
        again = first.flip(0)
        rows.put("with_state", where, (norm(second - again) / norm(again)).mean(dim=0))
        sizes = norm(first[0]) + norm(first[1])
        rows.put("with_gene", where, 2 * norm(first[0] - first[1]) / sizes)
        rows.put("move_one", where, norm(pooled[1:3] - pooled[0]).mean(dim=0))
        rows.put("move_two", where, norm(pooled[3:5] - pooled[1:3]).mean(dim=0))
        sign = hidden > 0
        rows.put("flip_one", where, (sign[1:3] != sign[0]).float().mean(dim=(0, 2)))
        rows.put("flip_two", where, (sign[3:5] != sign[1:3]).float().mean(dim=(0, 2)))
        ordered = hidden[1:3].flatten(0, 1).sort(dim=0)[0]
        low = ordered[int(0.005 * (len(ordered) - 1))]
        high = ordered[int(0.995 * (len(ordered) - 1))]
        outside = (hidden[3:5] < low) | (hidden[3:5] > high)
        rows.put("outside", where, outside.float().mean(dim=(0, 2)))
        moved = passed(line, where, first_in=like(line, state(other[line])[0]))
        moved = moved["first"]
        moved = norm(moved.mean(dim=-2) - first) / norm(first)
        rows.put("with_line", where, moved.mean(dim=0))
        for name, patch in patches.items():
            rows.put(name, where, passed(line, where, **patch(line))["score"])

    f, score = rows["value"], rows["score"]
    both = u[pairs.a[at]].ne(0).any(dim=-1) & u[pairs.b[at]].ne(0).any(dim=-1)
    both = both.cpu().numpy()
    single = f[:, 1] + f[:, 2] - 2 * f[:, 0]
    product = (f[:, 1] - f[:, 0]) * (f[:, 2] - f[:, 0])
    double = 0.5 * (f[:, 3] + f[:, 4]) - f[:, 0]
    e, e_curve, e_operator = (
        double - single,
        -rows["additive"] / scale,
        rows["e_operator"],
    )

    def spread(x: np.ndarray) -> float:
        return held.lines(lambda r: x[r].std() if r.sum() > 2 else np.nan, both)

    def median(x: np.ndarray) -> float:
        return held.lines(lambda r: np.median(x[r]) if r.any() else np.nan, both)

    def mean(x: np.ndarray) -> float:
        return held.lines(lambda r: x[r].mean() if r.any() else np.nan, both)

    def quadratic(r: np.ndarray) -> float:
        if r.sum() < 8:
            return float("nan")
        x = np.stack([np.ones(r.sum()), single[r], product[r], single[r] ** 2], axis=1)
        rest = e[r] - x @ np.linalg.lstsq(x, e[r], rcond=None)[0]
        return 1.0 - rest.var() / max(e[r].var(), 1e-30)

    def together(a: np.ndarray, b: np.ndarray) -> float:
        return held.agreement(a, b, False, both)

    pooled_lines = torch.cat(
        [torch.stack([model.pooled(*state(line)) for line in held_lines]), trained]
    ).double()
    apart = torch.cdist(pooled_lines, pooled_lines)
    apart = float(apart[~torch.eye(len(apart), dtype=torch.bool)].median())
    centre = pooled_lines.mean(dim=0)
    record = {
        "tokens": k,
        "gate": float(torch.tanh(model.operator_gate)),
        "scale": scale,
        "rows": int(len(at)),
        "rows_with_both_vectors": int(both.sum()),
        "second_difference": {
            "spread_single_sum": spread(single),
            "spread_double": spread(double),
            "spread_e": spread(e),
            "median_abs_e": median(np.abs(e)),
            "median_abs_f": median(np.abs(f[:, 0])),
            "median_e_over_terms": median(
                np.abs(e) / (np.abs(single) + np.abs(double) + 1e-30)
            ),
            "correlation_e_single_sum": together(e, single),
            "correlation_e_product": together(e, product),
            "quadratic_share": held.lines(quadratic, both),
            "two_orders_over_e": median(np.abs(f[:, 3] - f[:, 4]))
            / max(median(np.abs(e)), 1e-30),
        },
        "parts": {
            "curvature_spread_share": spread(e_curve) / max(spread(e), 1e-30),
            "operator_spread_share": spread(e_operator) / max(spread(e), 1e-30),
            "correlation_e_curvature": together(e, e_curve),
            "correlation_e_operator": together(e, e_operator),
            "correlation_curvature_operator": together(e_curve, e_operator),
        },
        "shift": {
            "state_norm": float(norm(centre)),
            "line_distance": apart,
            "line_share": float(
                (pooled_lines - centre).square().sum() / pooled_lines.square().sum()
            ),
            "move_one_over_line_distance": median(rows["move_one"]) / max(apart, 1e-30),
            "move_two_over_move_one": median(rows["move_two"])
            / max(median(rows["move_one"]), 1e-30),
            "hidden_sign_change_first_step": mean(rows["flip_one"]),
            "hidden_sign_change_second_step": mean(rows["flip_two"]),
            "second_step_outside_first_range": mean(rows["outside"]),
            "operator_change_with_state": median(rows["with_state"]),
            "operator_change_with_line": median(rows["with_line"]),
            "operator_change_with_gene": median(rows["with_gene"]),
        },
        "scores": {
            "model": held.score(score),
            "lethality": held.score(-double, score),
            "single_sum": held.score(-single, score),
            "curvature_part": held.score(np.where(both, -e_curve, 0.0), score),
            "operator_part": held.score(np.where(both, -e_operator, 0.0), score),
        }
        | {
            name: held.score(rows[name], score)
            for name in patches
            if name != "additive"
        },
    }
    return record


@embedding.scoring
def token_record(
    model: UnifiedModel, data: embedding.Data, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Of the token encoder on the validation lines (the design's B.1, B.2): the mean
    over the lines of each statistic of a line's sets of cells."""
    held = Held(data, config)
    traced = NNsight(TokenPass(model))
    pool, heads = model.pool, model.pool.heads

    def common(x: Tensor) -> float:
        """The share of the squared size of the rows of ``x`` in their mean."""
        return float(x.mean(dim=0).square().sum() / x.square().sum(dim=-1).mean())

    def parts(t: Tensor) -> Tensor:
        return t.unflatten(-1, (heads, -1)).transpose(1, 2)

    values = defaultdict(list)
    line_tokens = []
    for line in sorted(set(held.line.tolist())):
        programs, model.programs = model.programs, 0
        try:  # the line's cell tokens, before the token encoder
            base = embedding.one_line(model, data, line, None, None).block()
        finally:
            model.programs = programs
        own = defaultdict(list)
        sets = zip(base.cells.split(SET_SIZE, dim=1), base.mask.split(SET_SIZE, dim=1))
        set_tokens, counts = [], []
        for cells, mask in sets:
            with traced.trace(cells, mask):
                block = traced.model.cell_block.output.save()
                q = traced.model.pool.q.output.save()
                key = traced.model.pool.k.output.save()
                read = traced.model.pool.out.output.save()
                tokens = traced.output.save()
            keep = mask[0]
            if keep.any():
                set_tokens.append(tokens[0])
                counts.append(float(keep.sum()))
            if keep.sum() < 3:
                continue
            logits = F.normalize(parts(q), dim=-1) @ F.normalize(parts(key), dim=-1).mT
            logits = (logits * pool.temperature.exp())[0][..., keep]
            attention = logits.softmax(dim=-1)  # (heads, K, cells)
            entropy = -(attention * attention.clamp_min(1e-30).log()).sum(dim=-1)
            own["attention_entropy_share"].append(
                float(entropy.mean() / np.log(int(keep.sum())))
            )
            own["attention_largest_weight"].append(float(attention.amax(dim=-1).mean()))
            own["attention_cosine_of_two_queries"].append(
                float(np.mean([cosines(a) for a in attention]))
            )
            own["cell_rank_before_block"].append(
                unified.spread(cells[0][keep])["effective_rank"]
            )
            own["cell_rank_after_block"].append(
                unified.spread(block[0][keep])["effective_rank"]
            )
            own["cell_common_share_before_block"].append(common(cells[0][keep]))
            own["cell_common_share_after_block"].append(common(block[0][keep]))
            own["token_cosine"].append(cosines(tokens[0]))
            own["read_cosine"].append(cosines(read[0]))
            own["read_norm"].append(float(norm(read[0]).mean()))
        for name, items in own.items():
            values[name].append(float(np.mean(items)))
        if set_tokens:
            stacked = torch.stack(set_tokens)  # (sets, K, width)
            weight = torch.tensor(counts, device=stacked.device)[:, None, None]
            mean = (stacked * weight).sum(dim=0) / weight.sum()
            line_tokens.append(mean)
            if len(set_tokens) > 1:
                values["set_distance"].append(
                    float(norm((stacked - mean).flatten(1)).mean())
                )
    record = {name: float(np.mean(items)) for name, items in values.items()}
    lines = torch.stack(line_tokens)
    centre = lines.mean(dim=0)
    return record | {
        "query_cosine": cosines(model.queries),
        "query_norm": float(norm(model.queries).mean()),
        "temperature_block": model.cell_block.temperature.exp().flatten().tolist(),
        "temperature_pool": model.pool.temperature.exp().flatten().tolist(),
        "line_distance": float(norm((lines - centre).flatten(1)).mean()),
        "token_norm": float(norm(lines).mean()),
        "line_share": float((lines - centre).square().sum() / lines.square().sum()),
    }


# ------------------------------------------------------------- the heads of the shared


@embedding.scoring
def head_activations(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
) -> dict[str, Tensor]:
    """Of each validation row of a model of the shared form: ``V`` and the reference
    ``R`` of its two genes, the cell term, the flag, the model's score and its
    predicted GeneEffect of the two genes."""
    held = Held(data, config)
    at = torch.tensor(held.at, device=data.device)
    line_of, u = pairs.line[at], pairs.vectors(model.gene_vectors())
    reference = embedding.reference_line(model, data)
    names = ("v_a", "v_b", "r_a", "r_b", "cell", "flag", "score", "ge_a", "ge_b")
    out: dict[str, list[Tensor]] = {name: [] for name in names}
    order = []

    def absent(x: Mapping[str, Tensor] | None) -> dict[str, Tensor] | None:
        return x and {n: torch.zeros_like(t) for n, t in x.items()}

    for line, where in blocks(line_of, CHUNK):
        rows = at[where]
        tokens = embedding.one_line(model, data, line, None, None)
        if tokens.head is not None:
            raise ValueError("a line with a head change is not read here")
        a, b, flag = pairs.a[rows], pairs.b[rows], pairs.combinatorial[rows]
        if model.cell_state is not None:  # the head has a flag input of zero
            flag = torch.zeros_like(flag)
        x_a, x_b = tokens.of(a), tokens.of(b)
        v_a, v_b, cell = model.gene_pair(u[a], u[b], tokens, x_a, x_b)
        r_a, r_b, _ = model.gene_pair(u[a], u[b], reference, absent(x_a), absent(x_b))
        score = model.head_score(u[a], u[b], flag, tokens, x_a, x_b)
        value = model.geneeffect_head["value"]
        found = (v_a, v_b, r_a, r_b, cell, flag, score,
                 value(v_a)[..., 0] * v_a.ne(0).any(dim=-1),
                 value(v_b)[..., 0] * v_b.ne(0).any(dim=-1))  # fmt: skip
        for name, tensor in zip(names, found):
            out[name].append(tensor.float())
        order.append(where)
    back = torch.argsort(torch.cat(order))
    return {name: torch.cat(parts)[back] for name, parts in out.items()}


def head_scores(
    model: UnifiedModel, acts: Mapping[str, Tensor], patch: Any = None, chunk=65536
) -> dict[str, np.ndarray]:
    """The score of the head of ``model`` on ``acts`` (``head_activations`` of any
    model), with the parts of the head in two parts and the norms of ``phi``.
    ``patch``: ``prior`` or ``delta`` (that part alone), ``tied`` (the second part
    read by the first weights), ``("scale", s)`` (the second part times ``s``),
    ``("flag", value)``, ``reference`` (the line's ``phi`` replaced by the
    reference's), or ``no_pair`` (the product half of each ``phi`` set to zero:
    the model's ``no_pair_term``)."""
    traced = NNsight(HeadPass(model))
    two = model.head_form not in SYMMETRIC
    names = ("v_a", "v_b", "r_a", "r_b", "cell", "flag")
    kind, amount = patch if isinstance(patch, tuple) else (patch, None)
    out = defaultdict(list)
    with torch.no_grad():
        first = model.head[0].weight[:, : 2 * model.width] if two else None
        sums = torch.arange(2 * model.width, device=acts["flag"].device) < model.width
        sums = sums.to(acts["v_a"].dtype)
        for start in range(0, len(acts["flag"]), chunk):
            part = [acts[name][start : start + chunk] for name in names]
            with traced.trace(*part):
                if kind == "no_pair":
                    traced.reference.output = traced.reference.output * sums
                reference = traced.reference.output.save()
                if kind == "reference":
                    traced.line.output = reference
                if kind == "no_pair":
                    traced.line.output = traced.line.output * sums
                line = traced.line.output.save()
                if two:
                    if kind == "flag":
                        traced.flag.output = torch.full_like(traced.flag.output, amount)
                    if kind == "delta":
                        traced.prior.output = torch.zeros_like(traced.prior.output)
                    prior = traced.prior.output.save()
                    if kind == "prior":
                        traced.delta.output = torch.zeros_like(traced.delta.output)
                    if kind == "tied":
                        traced.delta.output = (line - reference) @ first.T
                    if kind == "scale":
                        traced.delta.output = traced.delta.output * amount
                    delta = traced.delta.output.save()
                score = traced.output.save()
            out["score"].append(score)
            out["delta_over_reference"].append(norm(line - reference) / norm(reference))
            if two:
                out["prior"].append(prior[:, 0])
                out["delta"].append(delta[:, 0])
    return {
        name: torch.cat(parts).double().cpu().numpy() for name, parts in out.items()
    }


def head_record(
    model: UnifiedModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    acts: Mapping[str, Tensor],
    initial: Mapping[str, Tensor] | None = None,
) -> dict[str, Any]:
    """Of a head of the shared form on its own model's validation rows (the design's
    C.1, C.3 and A.5). ``initial``: the weights of the run before training."""
    held = Held(data, config)
    base = head_scores(model, acts)
    close(torch.tensor(base["score"]), acts["score"].double().cpu(), "head")
    score = base["score"]
    single = -(acts["ge_a"] + acts["ge_b"]).double().cpu().numpy()
    record: dict[str, Any] = {
        "head": model.head_form,
        "delta_over_reference": held.lines(
            lambda r: np.median(base["delta_over_reference"][r])
        ),
        "scores": {
            "model": held.score(score),
            "single_sum": held.score(single, score),
            "on_reference": held.score(head_scores(model, acts, "reference")["score"],
                                       score),
        },
    }  # fmt: skip
    if model.head_form in SYMMETRIC:
        on_reference = head_scores(model, acts, "reference")["score"]
        record["scores"]["line_minus_reference"] = held.score(
            score - on_reference, score
        )
        record["spread"] = {
            "on_reference": held.lines(lambda r: on_reference[r].std()),
            "line_minus_reference": held.lines(
                lambda r: (score - on_reference)[r].std()
            ),
            "correlation": held.agreement(on_reference, score - on_reference, False),
        }
        return record
    width = model.width
    first, second = model.head[0].weight[0].detach(), model.head[1].weight[0].detach()
    tied = head_scores(model, acts, "tied")
    flag = acts["flag"].cpu().numpy()
    lists = held.rows.assign(flag=flag).groupby(STUDY_KEYS)["flag"].nunique()
    record["weights"] = {
        "prior_norm": float(first[: 2 * width].norm()),
        "delta_norm": float(second.norm()),
        "cosine": float(F.cosine_similarity(first[: 2 * width], second, dim=0)),
        "flag": float(first[-1]),
        "flag_at_start": None if initial is None
        else float(initial["head.0.weight"][0, -1]),
    }  # fmt: skip
    record["spread"] = {
        "prior": held.lines(lambda r: base["prior"][r].std()),
        "delta": held.lines(lambda r: base["delta"][r].std()),
        "delta_with_the_prior_weights": held.lines(lambda r: tied["delta"][r].std()),
        "correlation": held.agreement(base["prior"], base["delta"], False),
    }
    record["flag"] = {
        "share_of_rows": float(flag.mean()),
        "lists": int(len(lists)),
        "lists_with_both_values": int((lists > 1).sum()),
    }
    record["scores"] |= {
        "prior_alone": held.score(head_scores(model, acts, "prior")["score"], score),
        "delta_alone": held.score(head_scores(model, acts, "delta")["score"], score),
        "tied": held.score(tied["score"], score),
        "no_pair_term": held.score(head_scores(model, acts, "no_pair")["score"], score),
        "flag_0": held.score(head_scores(model, acts, ("flag", 0.0))["score"], score),
        "flag_1": held.score(head_scores(model, acts, ("flag", 1.0))["score"], score),
    } | {
        f"delta_times_{s:g}": held.score(
            head_scores(model, acts, ("scale", s))["score"], score
        )
        for s in SCALES
    }
    return record


def swap_record(
    data: embedding.Data,
    config: Mapping[str, Any],
    runs: Mapping[str, tuple[UnifiedModel, Mapping[str, Tensor]]],
) -> dict[str, Any]:
    """The validation metric of the head of each run on the ``V`` and ``R`` of each
    run (``head_on_backbone``), and the mean cosine of ``V`` of a row between two
    runs (the design's C.2)."""
    held = Held(data, config)
    grid = {
        head: {
            backbone: held.metric(head_scores(model, acts)["score"])
            for backbone, (_, acts) in runs.items()
        }
        for head, (model, _) in runs.items()
    }

    def both(acts: Mapping[str, Tensor]) -> Tensor:
        return torch.cat([acts["v_a"], acts["v_b"]])

    def agree(x: Tensor, y: Tensor) -> float:
        there = x.ne(0).any(dim=-1) & y.ne(0).any(dim=-1)
        return float(F.cosine_similarity(x[there], y[there], dim=-1).mean())

    cosine = {
        f"{a} / {b}": agree(both(runs[a][1]), both(runs[b][1]))
        for a, b in itertools.combinations(runs, 2)
    }
    return {"head_on_backbone": grid, "cosine_of_v": cosine}


# -------------------------------------------------------------- with the token encoders


def effective_rank(values: Tensor) -> Tensor:
    """The exponential of the entropy of the shares of ``values`` (..., n)."""
    share = values / values.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    return torch.exp(-(share * share.clamp_min(1e-30).log()).sum(dim=-1))


@embedding.scoring
def line_record(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
    gene_effect: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Of a model with the token encoders on the validation rows: what the score
    takes from the state tokens of the line, ``Z_c`` (the mean cell token, then the
    K program tokens). ``E = V - R`` is the line part of the gene-in-line vector;
    with a ``StateOperator`` it is ``W_e`` of the mean change of the state.

    ``scores``: the validation metric and the rank agreement with the model's score
    in a line, with one patch of ``LinePass`` each:

    - ``other_line`` and ``mean_state``: the state of another validation line (one
      seeded map), and the mean state of the SL training lines;
    - ``mean_token_*`` and ``programs_*``: that token, or the K program tokens,
      from ``mean_state`` or ``other_line`` or set to ``zero``; ``programs_masked``:
      no program token, as in a bulk-only line; ``program_<i>_masked`` and
      ``program_<i>_other_line``: one program token;
    - ``effect_gene_mean`` and ``effect_rest``: ``E`` replaced by its mean over the
      validation lines, ``E_g``, and by ``E - E_g``;
    - with a ``StateOperator``, ``control_zero`` and ``control_mean``: the pass
      without a gene set to zero and to its mean over the SL training lines; and
      ``layer_<l>``: the state of the other line, with the change of the state
      after layer ``l`` taken from the line itself (after the last layer only the
      final norm reads the other line).

    ``grid``: reads of ``GRID_GENES`` genes in every validation line. ``two_way`` of
    ``E`` and, with a ``StateOperator``, of the change of the state, of its mean
    over the tokens and of the change after each layer; the share of each token in
    the change, the cosines and the effective rank of the tokens' changes; the
    weight of the gene token in each layer's attention over the perturbation tokens
    (``two_way`` of it less its mean; ``follows`` of it and the predicted and the
    measured dependency, minus GeneEffect; ``gene_effect``: the measured table,
    lines by genes, of which the validation lines are read). With the read and the
    adapter: the weights of the read over the state tokens. ``state``: of the state
    tokens of the lines with every token."""
    held = Held(data, config)
    at = torch.tensor(held.at, device=data.device)
    line_of, u = pairs.line[at], pairs.vectors(model.gene_vectors())
    width, k, t = model.width, model.programs, model.transition
    lines = sorted(set(line_of.tolist()))
    traced = NNsight(LinePass(model))
    without = None if t is None else NNsight(ControlPass(model))
    kinds = [] if t is None else list(t.stack.layer_types)
    ends = [i for i, kind in enumerate(kinds) if kind == "f"]
    kept: dict[int, Line] = {}

    def tokens(line: int) -> Line:
        if line not in kept:
            kept[line] = embedding.one_line(model, data, line, None, None)
        return kept[line]

    def state(line: int) -> tuple[Tensor, Tensor, Tensor]:
        found = tokens(line)
        return found.cells, found.mask, found.mean

    first = tokens(lines[0])
    if (
        model.contrast or model.private or first.genes or first.scale is not None
        or first.context is not None
        or any(tokens(line).cells is None for line in lines)
    ):  # fmt: skip
        raise ValueError(
            "line_record: the default head, no private adapter, no context input, "
            "and cells for every validation line"
        )
    trained = [s for s in map(state, data.training_lines.tolist()) if s[0] is not None]
    there = torch.stack([s[1] for s in trained]).unsqueeze(-1).to(first.cells.dtype)

    def mean_of(values: Sequence[Tensor]) -> Tensor:
        """The mean of each token (k, width) over the training lines that have it."""
        return (torch.stack(list(values)) * there).sum(dim=0) / there.sum(0).clamp_min(
            1
        )

    mean_state = (
        mean_of([s[0] for s in trained]),
        torch.stack([s[2] for s in trained]).mean(dim=0),
    )

    def control(z: Tensor, mask: Tensor) -> tuple[Tensor, list[Tensor]]:
        """The pass without a gene of a state, and the state after each layer."""
        hidden = []
        with without.trace(z, mask):
            for i in ends:
                layer = without.model.transition.stack.layers[i][2].output[0]
                hidden.append(layer.float().save())
            out = without.output.save()
        return out, hidden

    def passed(
        line, a, b, state_=None, control_=None, vectors=None, layer=None, read=False
    ) -> dict[str, Any]:
        z, mask, mean = state_ or state(line)
        r_a, r_b, _ = model.gene_pair(u[a], u[b], tokens(line).reference)
        base = None if t is None else control(z, mask)[0]
        hidden, attention, out = [], [], {}
        with traced.trace(u[a], u[b], r_a, r_b, z, mask, mean, base):
            if t is None:
                if read:
                    weights = traced.read.output.save()
            else:
                stack = traced.model.transition.stack
                for i, kind in enumerate(kinds):
                    if read and kind == "c":
                        seen = stack.layers[i][1].output[1].post_softmax_attn
                        attention.append(seen.float().save())
                    if kind == "f":
                        if layer is not None and layer[0] == i:
                            now = stack.layers[i][2].output
                            stack.layers[i][2].output = layer[1].to(now.dtype)
                        hidden.append(stack.layers[i][2].output.float().save())
                if control_ is not None:
                    traced.control.output = control_
                if read:
                    change = traced.change.output.save()
                    pooled = traced.pooled.output.save()
            if vectors is not None:
                traced.vectors.output = vectors(
                    traced.vectors.output, torch.cat([r_a, r_b])
                )
            v = traced.vectors.output.save()
            score = traced.output.save()
        out = {"score": score, "vectors": v, "hidden": hidden, "attention": attention}
        if read and t is None:
            out["weights"] = weights
        elif read:
            out |= {"change": change, "pooled": pooled}
        return out

    order = np.random.default_rng(SEED).permutation(lines)
    other = dict(zip(order.tolist(), np.roll(order, 1).tolist()))

    def mixed(line: int, source: Any, where: Sequence[int], masked: bool = False):
        """The state of ``line`` with the tokens ``where`` from the state ``source``
        (None: zero), or left out (``masked``)."""
        z, mask, mean = state(line)
        z, mask = z.clone(), mask.clone()
        if masked:
            mask[where] = False
        elif source is None:
            z[where] = 0.0
        else:
            z[where], mask[where] = source[0][where], source[1][where]
        return {"state_": (z, mask, mean)}

    def mean_like(line: int) -> tuple[Tensor, Tensor, Tensor]:
        """The mean state, for the tokens that ``line`` has."""
        return mean_state[0], state(line)[1], mean_state[1]

    patches: dict[str, Any] = {
        "other_line": lambda line, base: {"state_": state(other[line])},
        "mean_state": lambda line, base: {"state_": mean_like(line)},
    }
    slots = {"mean_token": [0]} | ({"programs": list(range(1, 1 + k))} if k else {})
    for name, where in slots.items():
        patches |= {
            f"{name}_mean_state": lambda line, base, where=where: mixed(
                line, mean_like(line), where
            ),
            f"{name}_other_line": lambda line, base, where=where: mixed(
                line, state(other[line]), where
            ),
            f"{name}_zero": lambda line, base, where=where: mixed(line, None, where),
        }
    if k:
        patches["programs_masked"] = lambda line, base: mixed(
            line, None, slots["programs"], True
        )
    for i in range(1, 1 + k if k > 1 else 1):
        patches |= {
            f"program_{i}_masked": lambda line, base, i=i: mixed(line, None, [i], True),
            f"program_{i}_other_line": lambda line, base, i=i: mixed(
                line, state(other[line]), [i]
            ),
        }

    def effect(line: int, genes: Tensor) -> Tensor:
        """``E`` (genes, width) of the genes in the line."""
        found = tokens(line)
        return torch.cat([
            model.gene_pair(u[part], u[part], found)[0]
            - model.gene_pair(u[part], u[part], found.reference)[0]
            for part in genes.split(8192)
        ])  # fmt: skip

    every = torch.cat([pairs.a[at], pairs.b[at]]).unique()
    centre = torch.zeros(len(u), width, device=data.device)
    centre[every] = sum(effect(line, every) for line in lines) / len(lines)

    def moved(line: int, base: Mapping[str, Any], rest: bool) -> dict[str, Any]:
        mine = centre[base["genes"]]
        return {"vectors": (lambda v, r: v - mine) if rest else (lambda v, r: r + mine)}

    patches["effect_gene_mean"] = lambda line, base: moved(line, base, False)
    patches["effect_rest"] = lambda line, base: moved(line, base, True)
    if t is not None:
        mean_control = mean_of([control(z, mask)[0] for z, mask, _ in trained])
        patches["control_zero"] = lambda line, base: {
            "control_": torch.zeros_like(mean_control)
        }
        patches["control_mean"] = lambda line, base: {"control_": mean_control}
        for at_layer, end in enumerate(ends):

            def transplanted(line, base, at_layer=at_layer, end=end) -> dict[str, Any]:
                far = state(other[line])
                change = (
                    base["hidden"][at_layer] - control(*state(line)[:2])[1][at_layer]
                )
                moved_to = control(*far[:2])[1][at_layer] + change
                return {"state_": far, "layer": (end, moved_to)}

            patches[f"layer_{at_layer + 1}"] = transplanted

    rows, gap = Rows(len(at)), 0.0
    for line, where in blocks(line_of, CHUNK):
        own = at[where]
        a, b = pairs.a[own], pairs.b[own]
        base = passed(line, a, b) | {"genes": torch.cat([a, b])}
        mine = model.head_score(u[a], u[b], pairs.combinatorial[own], tokens(line))
        gap = max(gap, close(base["score"], mine, "line", True))
        rows.put("score", where, base["score"])
        for name, patch in patches.items():
            rows.put(name, where, passed(line, a, b, **patch(line, base))["score"])
    score = rows["score"]

    genes = torch.tensor(grid_genes(model, pairs, at), device=data.device)
    reads = [passed(line, genes, genes, read=True) for line in lines]

    def of(name: str) -> Tensor:
        return torch.stack([found[name][: len(genes)] for found in reads])

    e = torch.stack([effect(line, genes) for line in lines])
    v = of("vectors")
    dependency = -model.readout(u[genes][None, :, :width], v)[..., 0].cpu().numpy()
    measured = np.full(dependency.shape, np.nan)
    if gene_effect is not None:  # of the validation lines: ``Data.targets`` has none
        measured = -gene_effect.reindex(
            index=[data.lines[i] for i in lines],
            columns=[data.genes[g] for g in genes.tolist()],
        ).to_numpy(dtype=np.float64)
    z = torch.stack([state(line)[0] for line in lines])
    masks = torch.stack([state(line)[1] for line in lines])
    full = masks.all(dim=1)
    size = norm(e).cpu().numpy()
    grid: dict[str, Any] = {
        "genes": int(len(genes)),
        "lines": int(len(lines)),
        "lines_with_every_token": int(full.sum()),
        "measured_cells": int(np.isfinite(measured).sum()),
        "effect": two_way(e),
        "effect_over_reference": float(np.median(size / norm(v - e).cpu().numpy())),
        "effect_rank": float(np.mean([unified.spread(x)["effective_rank"] for x in e])),
        "effect_cosine_of_two_genes": float(np.mean([cosines(x) for x in e])),
        "effect_cosine_of_two_lines": float(
            np.mean([cosines(x) for x in e.transpose(0, 1)])
        ),
        "effect_follows_predicted": follows(size, dependency),
        "effect_follows_measured": follows(size, measured),
    }
    tokens_ = z[full]  # (lines, 1 + K, width)
    unit = F.normalize(tokens_.double(), dim=-1)
    alike = unit @ unit.mT
    apart = ~torch.eye(max(k, 1), dtype=torch.bool, device=z.device)
    grid["state"] = {
        "token_share": (
            tokens_.square().sum(dim=(0, 2)) / tokens_.square().sum()
        ).tolist(),
        "line_share": (
            (tokens_ - tokens_.mean(dim=0)).square().sum(dim=(0, 2))
            / tokens_.square().sum(dim=(0, 2))
        ).tolist(),
        "cosine_mean_token_programs": float(alike[:, 0, 1 : 1 + k].mean())
        if k else None,
        "cosine_of_two_programs": float(alike[:, 1 : 1 + k, 1 : 1 + k][:, apart].mean())
        if k > 1 else None,
        "program_rank": float(effective_rank(
            torch.linalg.svdvals(tokens_[:, 1 : 1 + k].double()).square()
        ).mean()) if k else None,
    }  # fmt: skip
    if t is None:
        weights = of("weights")[full]  # (lines, genes, 1 + K)
        own = weights[..., 0]
        grid["read"] = {
            "token_weight": weights.mean(dim=(0, 1)).tolist(),
            "mean_token_weight": two_way(own - own.mean()),
            "mean_token_weight_spread": float(own.std()),
        }
    else:
        here = masks[:, None, :, None].to(z.dtype)
        change = of("change") * here  # (lines, genes, 1 + K, width)
        sizes = change.square().sum(dim=-1)
        state_size = (z * here[:, 0]).flatten(1).norm(dim=-1)
        unit = F.normalize(change[full].double(), dim=-1)
        alike = unit @ unit.mT
        grid["change"] = {
            "tokens": two_way(change),
            "mean_over_tokens": two_way(of("pooled")),
            "over_state": float(
                (sizes.sum(dim=-1).sqrt() / state_size[:, None]).median()
            ),
            "token_share": (sizes.sum(dim=(0, 1)) / sizes.sum()).tolist(),
            "cosine_mean_token_programs": float(alike[..., 0, 1 : 1 + k].mean())
            if k else None,
            "cosine_of_two_programs": float(
                alike[..., 1 : 1 + k, 1 : 1 + k][..., apart].mean()
            ) if k > 1 else None,
            "token_rank": float(effective_rank(
                torch.linalg.svdvals(change[full].double()).square()
            ).mean()),
        }  # fmt: skip
        still = [control(*state(line)[:2])[1] for line in lines]
        grid["layers"] = [
            two_way(
                (torch.stack([found["hidden"][i][: len(genes)] for found in reads])
                 - torch.stack([hidden[i] for hidden in still])[:, None]) * here
            )
            for i in range(len(ends))
        ]  # fmt: skip
        count = masks.sum(dim=1)[:, None, None]
        grid["attention"] = []
        for i in range(len(ends)):
            # the weight of the gene token: (lines, genes, heads, 1 + K)
            gene = torch.stack([found["attention"][i][: len(genes)] for found in reads])
            gene = gene[..., 1] * masks[:, None, None, :]
            heads = gene.sum(dim=-1) / count
            both = heads.mean(dim=-1)
            grid["attention"].append({
                "mean": float(both.mean()),
                "spread": float(both.std()),
                "quantiles": unified.quantiles(gene[full]),
                "heads": heads.mean(dim=(0, 1)).tolist(),
                "tokens": gene[full].mean(dim=(0, 1, 2)).tolist(),
                "shares": two_way(both - both.mean()),
                "follows_predicted": follows(both.cpu().numpy(), dependency),
                "follows_measured": follows(both.cpu().numpy(), measured),
            })  # fmt: skip
    return {
        "programs": k,
        "operator_layers": len(ends),
        "rows": int(len(at)),
        "lines": int(len(lines)),
        "largest_difference": gap,
        "scores": {"model": held.score(score)}
        | {name: held.score(rows[name], score) for name in patches},
        "grid": grid,
    }


@embedding.scoring
def source_record(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Of the ``GeneTokenEncoder`` on the genes of the validation rows.
    ``attention``: for each layer, the weight of the gene token over itself and
    over the token of each source (the mean over the heads and over the genes
    with every source). ``scores``: the validation metric on every row and on the
    rows of a pair that its study did not label in a training line
    (``study_new``; ``study_new_lines``: in each line that has both classes
    there), and the rank agreement with the model's score, of the model
    (``none``) and with each source absent for every gene; ``genes_without_a
    _vector``: the genes of the rows that then have no source."""
    held = Held(data, config)
    at = torch.tensor(held.at, device=data.device)
    encoder = model.gene_encoder
    names = list(encoder.projections)
    genes = torch.cat([pairs.a[at], pairs.b[at]]).unique()
    genes = genes[(genes >= 0) & (genes < len(data.genes))]
    vectors = {n: getattr(model, f"vectors_{n}")[genes] for n in names}
    present = {n: getattr(model, f"present_{n}")[genes] for n in names}
    traced = NNsight(encoder)
    seen = []
    with traced.trace(vectors, present):
        for i, kind in enumerate(encoder.stack.layer_types):
            if kind == "a":
                weights = traced.stack.layers[i][1].output[1].post_softmax_attn
                seen.append(weights.float().save())
        out = traced.output.save()
    gap = close(out, model.gene_vectors()[genes], "gene encoder", True)
    every = torch.stack(list(present.values()), dim=1).all(dim=1)
    base = embedding.pair_scores(model, data, pairs, held.at, config)
    training = data.rows[data.rows["split"] == "train"]
    new = np.isnan(training_rate(training, held.rows))

    def both(score: np.ndarray) -> dict[str, float]:
        return held.score(score, base) | {
            "study_new": held.metric(score, new),
            "study_new_lines": held.by_line(score, new),
        }

    scores = {"none": both(base)}
    for name in names:
        kept = getattr(model, f"present_{name}")
        setattr(model, f"present_{name}", torch.zeros_like(kept))
        try:
            score = embedding.pair_scores(model, data, pairs, held.at, config)
            lost = int((~model.gene_vectors()[genes].ne(0).any(dim=-1)).sum())
        finally:
            setattr(model, f"present_{name}", kept)
        scores[name] = both(score) | {"genes_without_a_vector": lost}
    return {
        "sources": names,
        "genes": int(len(genes)),
        "genes_with_every_source": int(every.sum()),
        "genes_with_each_source": {n: int(present[n].sum()) for n in names},
        "rows_study_new": int(new.sum()),
        "rows_study_new_by_line": held.rows["model_id"][new].value_counts().to_dict(),
        "largest_difference": gap,
        "attention": [
            dict(zip(["gene", *names], w[every][:, :, 0].mean(dim=(0, 1)).tolist()))
            for w in seen
        ],
        "scores": scores,
    }


# ------------------------------------------------------- the line-contrast operator


@embedding.scoring
def contrast_state_record(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
    split: str = "val",
    axes: bool = True,
) -> dict[str, Any]:
    """Of the line-contrast operator on the rows of ``split``: what the score takes
    from the state of the line ``h_c``, with one patch of ``ContrastPass`` each. The
    reference of a line is the SL training lines of its kind, as at evaluation (a
    training line is one of its own reference lines). ``E = G + L + I``: ``G``, the
    mean of ``E`` of a gene over the scored lines of the kind; ``L``, the mean of
    ``E - G`` over the genes of a line (one vector for every gene); ``I``, the rest.

    ``scores``: the metric, the metric of each line and the rank agreement with the
    model's score in a line, with:

    - ``other_line_<k>`` and ``mean_state``: ``h_c`` of another scored line of the
      kind (``MAPS`` seeded maps), and the mean state of the reference lines;
    - with ``axes``, ``first_<k>_axes`` and ``in_span``: ``h_c`` less that mean,
      kept on the first ``k`` principal axes of the reference states, and on all of
      them; ``axis_<k>_moved``: ``h_c`` plus one SD of the reference states along
      axis ``k`` (``change``: the SD of the change of the score over that of the
      score, in a line);
    - ``no_effect``, ``effect_gene_mean``, ``effect_line_offset``,
      ``effect_gene_by_line``, ``effect_rest`` and ``effect_without_line_offset``:
      ``E`` replaced by zero, ``G``, ``L``, ``I``, ``L + I`` and ``G + I``;
    - ``static`` and ``<term>_zero``: no term of the line part, and one term less.

    ``kinds``, for the scored lines of each kind: ``two_way`` of ``E``, of the first
    layer of ``F`` (``hidden_input``: a gene part plus a line part) and of its
    hidden layer; the share of each first principal axis in the spread of the
    reference states, their effective rank, and the share of ``h_c`` less their
    mean that is in their span; ``step_sum``, the largest sum of ``E`` over eight
    lines centred as a training step centres them, over the largest ``E``."""
    if not model.line_contrast:
        raise ValueError("contrast_state_record: the line-contrast operator")
    held = Held(data, config, split)
    at = torch.tensor(held.at, device=data.device)
    line_of = pairs.line[at]
    genes, place = torch.cat([pairs.a[at], pairs.b[at]]).unique(return_inverse=True)
    a, b = place.chunk(2)
    p = pairs.vectors(model.gene_vectors())[genes][:, : model.width]
    there = p.ne(0).any(dim=-1)
    adapter = model.fusion["adapter"]
    traced, rows = NNsight(ContrastPass(model)), Rows(len(at))

    def delta(states: Tensor) -> Tensor:
        found = [adapter(torch.cat([p, h.expand(len(p), -1)], dim=-1)) for h in states]
        return torch.stack(found) * there[:, None]

    def one_kind(mine: Tensor) -> dict[str, Any]:
        first = int(mine[0])
        reference = embedding.contrast_reference(
            model, data, first, data.training_lines
        ).mean
        own = embedding.contrast_reference(model, data, first, mine).mean
        others = delta(reference)
        centre = others.mean(dim=0)
        others, e = others - centre, delta(own) - centre
        gene_mean = e.mean(dim=0)
        offset = (e - gene_mean)[:, there].mean(dim=1, keepdim=True) * there[:, None]
        middle = reference.mean(dim=0)
        _, sizes, axis = torch.linalg.svd(reference - middle, full_matrices=False)
        sd, away = sizes / len(reference) ** 0.5, own - middle
        in_span = (away @ axis.T) @ axis
        maps = []
        for k in range(MAPS):
            order = np.random.default_rng([SEED, k]).permutation(len(mine))
            other = np.empty_like(order)
            other[order] = np.roll(order, 1)
            maps.append(other)

        def patches(i: int) -> dict[str, tuple[str, Tensor]]:
            found = {
                "mean_state": ("state", middle),
                "no_effect": ("effect", torch.zeros_like(centre)),
                "effect_gene_mean": ("effect", gene_mean),
                "effect_line_offset": ("effect", offset[i]),
                "effect_gene_by_line": ("effect", e[i] - gene_mean - offset[i]),
                "effect_rest": ("effect", e[i] - gene_mean),
                "effect_without_line_offset": ("effect", e[i] - offset[i]),
                "static": ("terms", centre.new_zeros(3, 1)),
            }
            for k, other in enumerate(maps):
                found[f"other_line_{k}"] = ("state", own[other[i]])
            for j, term in enumerate(CONTRAST_TERMS):
                keep = centre.new_ones(3, 1)
                keep[j] = 0.0
                found[f"{term}_zero"] = ("terms", keep)
            if axes:
                for k in (k for k in KEPT if k < len(axis)):
                    first_axes = (away[i] @ axis[:k].T) @ axis[:k]
                    found[f"first_{k}_axes"] = ("state", middle + first_axes)
                found["in_span"] = ("state", middle + in_span[i])
                for k in range(min(AXES, len(axis))):
                    found[f"axis_{k}_moved"] = ("state", own[i] + sd[k] * axis[k])
            return found

        def passed(i: int, part: Tensor, patch=None, read: bool = False):
            point, value = patch or (None, None)
            with traced.trace(p, a[part], b[part], own[i], centre, others):
                if point == "state":
                    traced.state.output = value
                if read:
                    first_layer = traced.model.fusion.adapter[0].output.save()
                    hidden_layer = traced.model.fusion.adapter[1].output.save()
                if point == "effect":
                    traced.effect.output = value
                if point == "terms":
                    traced.terms.output = traced.terms.output * value
                terms = traced.terms.output.save()
                score = traced.output.save()
            return score, terms, [first_layer, hidden_layer] if read else None

        hidden: list[list[Tensor]] = [[], []]
        for i, line in enumerate(mine.tolist()):
            found = patches(i)
            every = torch.nonzero(line_of == line).squeeze(1)
            for n, part in enumerate(every.split(CHUNK)):
                score, terms, layers = passed(i, part, read=n == 0)
                rows.put("model", part, score)
                for term, value in zip(CONTRAST_TERMS, terms):
                    rows.put(term, part, value)
                if layers is not None:
                    for kept, layer in zip(hidden, layers):
                        kept.append(layer[there])
                for name, patch in found.items():
                    rows.put(name, part, passed(i, part, patch)[0])
        spread = sizes.square()
        step = model.effects(
            p, embedding.line_tokens(model, data, mine[:8], None, None)
        )[0]
        return {
            "lines": len(mine),
            "reference_lines": len(reference),
            "effect": two_way(e[:, there]),
            "hidden_input": two_way(torch.stack(hidden[0])),
            "hidden": two_way(torch.stack(hidden[1])),
            "state": {
                "axis_share": (spread / spread.sum()).tolist()[:AXES],
                "effective_rank": float(effective_rank(spread)),
                "in_span": float(
                    (in_span.square().sum(-1) / away.square().sum(-1)).mean()
                ),
            },
            "step_sum": float(
                step.sum(dim=0).abs().max() / step.abs().max().clamp_min(1e-30)
            ),
        }

    scored = torch.tensor(sorted(set(line_of.tolist())))
    groups = [scored] if data.real is None else unified.kinds(data, scored)
    kinds = {
        name: one_kind(mine)
        for name, mine in zip(("cells", "bulk_only"), groups)
        if len(mine)
    }
    base = rows["model"]
    score = embedding.pair_scores(model, data, pairs, held.at, config)
    gap = close(torch.tensor(base), torch.tensor(score), "the contrast pass", True)
    scores = {"model": held.score(base)}
    for name in rows.values:
        if name in ("model", *CONTRAST_TERMS):
            continue
        scores[name] = held.score(rows[name], base)
        if name.endswith("_moved"):
            change = rows[name] - base
            scores[name]["change"] = held.lines(
                lambda r, change=change: change[r].std() / base[r].std()
            )
    return {
        "largest_difference": gap,
        "split": split,
        "rows": len(at),
        "lines": len(scored),
        "genes": int(there.sum()),
        "scores": scores,
        "term_spread": {
            term: held.lines(lambda r, term=term: rows[term][r].std())
            for term in CONTRAST_TERMS
        },
        "kinds": kinds,
    }


# ------------------------------------------------------------- every form of the model


@embedding.scoring
def grid_record(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
) -> dict[str, float]:
    """The shares of the variance of the score of every pair of ``GRID_GENES`` genes
    (of the validation rows, with a vector) in every validation line: ``line`` (the
    mean of a line), ``gene`` and ``pair`` (the mean of a pair over the lines: its
    part that is a sum of one term for each gene, and the rest), ``line_gene`` and
    ``line_pair`` (the same two parts of what is left in each line)."""
    held = Held(data, config)
    at = torch.tensor(held.at, device=data.device)
    u = pairs.vectors(model.gene_vectors())
    genes = grid_genes(model, pairs, at)
    first, second = np.triu_indices(len(genes), 1)
    a = torch.tensor(genes[first], device=data.device)
    b = torch.tensor(genes[second], device=data.device)
    scores = []
    for line in sorted(set(held.line.tolist())):
        tokens = embedding.one_line(model, data, line, None, None)
        flag = torch.zeros(len(a), device=data.device)
        scores.append(
            model.head_score(u[a], u[b], flag, tokens, tokens.of(a), tokens.of(b))
        )
    s = torch.stack(scores).double().cpu().numpy()
    design = np.zeros((len(first), len(genes)))
    design[np.arange(len(first)), first] = design[np.arange(len(first)), second] = 1.0

    def additive(x: np.ndarray) -> np.ndarray:
        return design @ np.linalg.lstsq(design, x, rcond=None)[0]

    total = s - s.mean()
    line = s.mean(axis=1, keepdims=True) - s.mean()
    pair = s.mean(axis=0) - s.mean()
    rest = total - line - pair
    gene = additive(pair)
    line_gene = np.stack([additive(row) for row in rest])
    size = max(float(np.square(total).sum()), 1e-30)
    lines = len(s)
    return {
        "genes": int(len(genes)),
        "lines": int(lines),
        "spread": float(total.std()),
        "line": float(np.square(line).sum() * s.shape[1] / size),
        "gene": float(np.square(gene).sum() * lines / size),
        "pair": float(np.square(pair - gene).sum() * lines / size),
        "line_gene": float(np.square(line_gene).sum() / size),
        "line_pair": float(np.square(rest - line_gene).sum() / size),
    }


def gradient_record(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
    steps: int,
) -> dict[str, float]:
    """The SL and GeneEffect gradients (``unified.gradients``) at the modules that
    both tasks read, the mean over ``steps`` training steps drawn as the trainer
    draws them; of each cosine also the share of steps below zero. With the head in
    two parts: the size of the SL gradient at the weight of the flag. Of the
    line-contrast operator, the two GeneEffect terms apart (``ge_mean`` and
    ``ge_residual``; the arm without the residual term has no gradient of it but at
    the residual readout)."""
    seed = int(config["seed"])
    generators = {
        t: embedding.part_generator(seed, unified.PARTS[t]) for t in ("sl", "ge")
    }
    loader = make_cm_mis_loader(
        pairs.cm_mis, seed=seed + unified.STREAM * GRADIENT_PART
    )
    groups = unified.probes(model) | {"cell_token": list(model.cell_token.parameters())}
    if model.line_contrast:
        groups["residual_readout"] = [model.geneeffect_head["residual"].weight]
    if "adapter" in model.fusion:
        groups["adapter_all"] = list(model.fusion["adapter"].parameters())
    if model.transition is not None:
        groups["operator_out"] = [model.transition.out.weight]
    if model.encoder is not None:
        groups["encoder"] = list(model.encoder.trained)
    if model.form == "operator":
        groups["readout"] = list(model.geneeffect_head.parameters())
    if model.queries is not None:
        groups["token_encoder"] = [
            *model.cell_block.parameters(), *model.pool.parameters(), model.queries
        ]  # fmt: skip
    groups = {name: weights for name, weights in groups.items() if weights}
    found = defaultdict(list)
    for batch in itertools.islice(loader, steps):
        if data.live is not None:  # the cells of a step through the encoder
            data.live.active = True
        try:
            active = ("sl",) if model.line_contrast else ("sl", "ge")
            parts = unified.task_losses(
                model, data, pairs, config, batch, generators, None, active
            )
            if model.line_contrast:
                terms = unified.contrast_dependency_terms(
                    model, data, config, generators["ge"]
                )
                parts |= {f"ge_{name}": loss for name, loss in (terms or {}).items()}
        finally:
            if data.live is not None:
                data.live.active = False
        if len(parts) > 1:
            for name, value in unified.gradients(parts, groups).items():
                found[name].append(value)
        if model.form == "shared" and model.head_form == "decoupled":
            at_head = torch.autograd.grad(
                parts["sl"], model.head[0].weight, retain_graph=True
            )[0][0]
            found["flag_gradient_sl"].append(float(at_head[-1].abs()))
            found["prior_gradient_sl"].append(float(at_head[:-1].norm()))
        del parts
    out = {name: float(np.mean(values)) for name, values in found.items()}
    for name, values in found.items():
        if "_cosine_" in name:
            out[f"{name}_below_zero"] = float(np.mean(np.asarray(values) < 0))
    return out


# -------------------------------------------------------------------------------- run


def swap(out: Path, data: embedding.Data | None, shared: Mapping[str, Any]) -> None:
    """Writes ``swap.json`` of the runs of the shared form on one load of the data."""
    if len(shared) > 1 and len({run[0].width for run in shared.values()}) == 1:
        config = next(iter(shared.values()))[2]
        runs = {name: run[:2] for name, run in shared.items()}
        write_json(out / "swap.json", swap_record(data, config, runs))


def selected(run_dir: Path) -> dict[str, Any]:
    """The selected weights of a run with their config and their check: ``best.pt``,
    or of a fit of the search (``--fit-only``: no ``best.pt``) those of its
    ``resume.pt`` with the config of ``states/initial.pt``."""
    if (run_dir / "best.pt").exists():
        return torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    fit = torch.load(run_dir / "resume.pt", map_location="cpu", weights_only=False)
    if not fit["fit"]["done"]:
        raise ValueError(f"{run_dir}: the fit is not finished")
    start = torch.load(
        run_dir / "states" / "initial.pt", map_location="cpu", weights_only=False
    )
    best = fit["fit"]["best"]
    return {"weights": best["weights"], "config": start["config"],
            "check": best["check"]}  # fmt: skip


def run(run_dirs: Sequence[Path], out: Path, device: str, steps: int) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    loaded, data, base = None, None, None
    shared: dict[str, tuple[UnifiedModel, Mapping[str, Tensor], Any]] = {}
    for run_dir in run_dirs:
        if (out / f"{run_dir.name}.json").exists():
            raise FileExistsError(f"{out} has {run_dir.name}; use a new --out")
        kept = selected(run_dir)
        config = kept["config"]
        if config.get("ranking_unit") != "line_study":
            raise ValueError(f"{run_dir}: expected a line_study checkpoint")
        # the inputs of a run: everything but its arm, its head and its folder
        inputs = json.dumps(
            {k: v for k, v in config.items() if k not in ("unified", "model", "task")},
            sort_keys=True,
        )
        if inputs != loaded:
            swap(out, data, shared)
            shared = {}
            data, base, _ = embedding.load_data(config, torch.device(device))
            loaded = inputs
        torch.manual_seed(int(config["seed"]))
        model = unified.build(config, data, None)
        unified.restore(model, kept["weights"])
        pairs = embedding.pair_rows(data, config)
        if data.live is not None:  # every line that a pass reads, from this encoder
            lines = {*data.rows["line"].tolist(), *data.training_lines.tolist()}
            lines = sorted(m for m in lines if m < len(data.live.counts))
            data.live.refresh(model.encoder, data, lines)
        record: dict[str, Any] = {
            "run": run_dir.name, "git": git_revision(), "check": kept["check"],
            "form": model.form, "head": model.head_form,
        }  # fmt: skip
        if model.line_contrast:
            record["contrast"] = {
                split: contrast_state_record(
                    model, data, pairs, config, split, split == "val"
                )
                for split in ("val", "train")
            }
        elif model.form == "operator":
            record["operator"] = operator_record(model, data, pairs, config)
            if model.programs:
                record["tokens"] = token_record(model, data, config)
        elif model.form == "shared":
            acts = head_activations(model, data, pairs, config)
            initial = run_dir / "states" / "initial.pt"
            start = (
                torch.load(initial, map_location="cpu", weights_only=False)["weights"]
                if initial.exists() else None
            )  # fmt: skip
            record["parts"] = head_record(model, data, config, acts, start)
            shared[run_dir.name] = (model, acts, config)
            if model.cell_state is not None:
                record["line"] = line_record(
                    model, data, pairs, config, base.gene_effect
                )
                record["sources"] = source_record(model, data, pairs, config)
        record["grid"] = grid_record(model, data, pairs, config)
        record["gradients"] = gradient_record(model, data, pairs, config, steps)
        write_json(out / f"{run_dir.name}.json", record)
        log.info("%s: done", run_dir.name)
    swap(out, data, shared)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gradient-steps", type=int, default=16)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    out = run(args.runs, args.out, args.device, args.gradient_steps)
    print(f"unified diagnostics: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
