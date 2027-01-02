"""The checks before the arms of the line-contrast operator: what the selected
weights of a unified run take from the state of the line, under one protocol for
every model of the shared form. No model trains, and no value reads a test line
(the loader of the run loads every line of the benchmark).

Design: ``docs/specs/2026-12-31-line-contrast-operator-design.md`` §0 (local). The
passes are those of ``unified_diagnostics``. ``E = V - R`` is the line part of the
gene-in-line vector ``V``; ``R`` is the vector of the gene on the reference input.

Per run, ``<out>/<run>.json``:

- ``protocol`` (``protocol_record``; of the line-contrast operator,
  ``contrast_record``): the validation metric with ``V`` of another validation
  line, with ``E`` equal in every line, without that part, without ``E``, and with
  one term of the second part of the head patched alone.
- ``kinds`` (``kind_record``): the distance of the state of the lines with cells
  from that of the bulk-only lines, and of the SL training lines from the other
  GeneEffect fit lines, against the spread of the state in a group.
- ``probe`` (``probe_record``): a ridge over the fit lines with cells from the
  state to the GeneEffect residual, scored on lines that are not in the fit.
- ``geneeffect`` (the line-contrast operator): the stage-one metrics of the model's
  own GeneEffect on the early-stop lines and on the validation lines.
  ``geneeffect_ridge``: the same with a ridge from ``E`` in the place of the
  residual readout (``ridge_readout``).

With ``--bound``, the run's record is ``bound`` alone (``bound_record``): the
validation metric of the model's score plus two terms of the measured GeneEffect
residual of the two genes of a pair. It is the gain of a perfect read of that
residual by the line part; the measured GeneEffect is not an input of a model.

``python -m src.experiments.sl.state_checks RUN_DIR [RUN_DIR ...] --out DIR [--bound]``
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn import functional as F

from src.data.io import write_json
from src.experiments.run_dir import git_revision
from src.experiments.sl import embedding, unified
from src.experiments.sl.benchmark_baselines import study_lists
from src.experiments.sl.representation_audit import ridge_predict, spectrum_stats
from src.experiments.sl.unified_diagnostics import (
    CHUNK,
    SEED,
    Held,
    close,
    head_activations,
    head_scores,
    selected,
    two_way,
)
from src.linear_model.targets import residual_frame
from src.model.sl_embedding import SYMMETRIC
from src.model.sl_unified import UnifiedModel

log = logging.getLogger(__name__)

#: The seeded maps of a validation line to another one (``protocol_record``).
MAPS = 4
#: The random splits that give the chance value of ``apart``.
SPLITS = 200
#: The terms of the second part of the head, in ``E`` and ``R`` of the two genes.
TERMS = ("sum", "reference_product", "effect_product")


@embedding.scoring
def protocol_record(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Of a model with the head in two parts on the validation rows. ``scores``: the
    validation metric, the metric of each line and the rank agreement with the
    model's score in a line, with:

    - ``other_line_<k>``: ``V`` of the two genes in another validation line (``MAPS``
      seeded maps; the cell term of the first part is a constant in a line);
    - ``effect_gene_mean``, ``effect_rest`` and ``no_effect``: ``E`` replaced by its
      mean over the validation lines ``E_g``, by ``E - E_g``, and by zero;
    - ``<term>_zero``, ``<term>_gene_mean`` and ``<term>_other_line_<k>``: one term
      of the second part of the head alone, set to zero, read from ``E_g``, or from
      the other line. The second part is linear in ``phi(V) - phi(R)``, which is
      ``sum`` (``E_A + E_B``) and, in the product half, ``reference_product``
      (``R_A * E_B + E_A * R_B``) plus ``effect_product`` (``E_A * E_B``).

    ``effect``: ``two_way`` of ``E`` of every gene of the rows in every validation
    line, and the median over the genes of the size of ``E`` over that of ``R``."""
    if model.head_form in SYMMETRIC:
        raise ValueError("protocol_record: a head in two parts")
    held = Held(data, config)
    at = torch.tensor(held.at, device=data.device)
    acts = head_activations(model, data, pairs, config)
    base = head_scores(model, acts)
    gap = close(torch.tensor(base["score"]), acts["score"].double().cpu(), "head")
    lines = sorted(set(pairs.line[at].tolist()))
    if len(lines) < 2:
        raise ValueError("protocol_record: two validation lines or more")
    row_line = torch.searchsorted(
        torch.tensor(lines, device=data.device), pairs.line[at]
    )
    genes, place = torch.cat([pairs.a[at], pairs.b[at]]).unique(return_inverse=True)
    a, b = place.chunk(2)
    u = pairs.vectors(model.gene_vectors())

    def vectors(line: int) -> Tensor:
        tokens = embedding.one_line(model, data, line, None, None)
        return torch.cat([
            model.gene_pair(u[part], u[part], tokens, x, x)[0].float()
            for part in genes.split(CHUNK)
            for x in [tokens.of(part)]
        ])  # fmt: skip

    v = torch.stack([vectors(line) for line in lines])
    gap = max(gap, close(v[row_line, a], acts["v_a"], "V of a gene in a line", True))
    r = torch.zeros_like(v[0])
    r[a], r[b] = acts["r_a"], acts["r_b"]
    e = v - r
    mean = e.mean(dim=0)
    others = []
    for k in range(MAPS):
        order = np.random.default_rng([SEED, k]).permutation(len(lines))
        other = np.empty_like(order)
        other[order] = np.roll(order, 1)
        others.append(torch.from_numpy(other).to(row_line.device)[row_line])

    def passed(e_a: Tensor, e_b: Tensor) -> np.ndarray:
        patched = {**acts, "v_a": acts["r_a"] + e_a, "v_b": acts["r_b"] + e_b}
        return head_scores(model, patched)["score"]

    own = e[row_line, a], e[row_line, b]
    zero = torch.zeros_like(own[0])
    sources = {
        "zero": (zero, zero),
        "gene_mean": (mean[a], mean[b]),
        **{f"other_line_{k}": (e[o, a], e[o, b]) for k, o in enumerate(others)},
    }
    score = base["score"]
    close(torch.tensor(passed(*own)), torch.tensor(score), "the pass with E")
    scores = {
        "model": held.score(score),
        "no_effect": held.score(passed(zero, zero), score),
        "effect_gene_mean": held.score(passed(*sources["gene_mean"]), score),
        "effect_rest": held.score(passed(own[0] - mean[a], own[1] - mean[b]), score),
    } | {
        name: held.score(passed(*source), score)
        for name, source in sources.items()
        if name.startswith("other")
    }
    # the three terms of the second part: its weights on each half of phi
    width = model.width
    weight = model.head[1].weight[0].detach().float()
    r_a, r_b = acts["r_a"], acts["r_b"]

    def terms(e_a: Tensor, e_b: Tensor) -> dict[str, np.ndarray]:
        found = {
            "sum": (e_a + e_b) @ weight[:width],
            "reference_product": (r_a * e_b + e_a * r_b) @ weight[width:],
            "effect_product": (e_a * e_b) @ weight[width:],
        }
        return {name: t.double().cpu().numpy() for name, t in found.items()}

    mine = terms(*own)
    rest = base["delta"] - sum(mine.values())  # the bias of the second part
    close(torch.tensor(rest), torch.full((len(rest),), rest[0]), "the three terms")
    for name, source in sources.items():
        theirs = terms(*source)
        for term in TERMS:
            scores[f"{term}_{name}"] = held.score(
                score - mine[term] + theirs[term], score
            )
    size = e.norm(dim=-1).mean(dim=0) / r.norm(dim=-1).clamp_min(1e-12)
    return {
        "largest_difference": gap,
        "rows": len(held.at),
        "lines": len(lines),
        "genes": len(genes),
        "scores": scores,
        "term_spread": {
            term: held.lines(lambda rows, t=term: mine[t][rows].std()) for term in TERMS
        },
        "effect": two_way(e)
        | {"over_reference": float(size[r.ne(0).any(dim=-1)].median())},
    }


@embedding.scoring
def contrast_record(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """``protocol_record`` for the line-contrast operator, whose line part ``E`` and
    head terms are its own: ``sum`` (``E_A + E_B``), ``reference_product``
    (``u_A * E_B + E_A * u_B``) and ``effect_product`` (``E_A * E_B`` less its mean
    over the reference lines, which a patch of ``E`` keeps). ``static``: the static
    term alone. ``rank``: the effective rank of ``E`` over the genes and the
    validation lines, and of ``E`` less its mean over those lines. The sum of the
    terms is checked against the model's score (``close``). The validation lines
    have one kind of basal input."""
    held = Held(data, config)
    at = torch.tensor(held.at, device=data.device)
    lines = sorted(set(pairs.line[at].tolist()))
    kinds = {True} if data.real is None else set(data.real[lines].tolist())
    if len(lines) < 2 or len(kinds) != 1:
        raise ValueError("contrast_record: two validation lines or more, of one kind")
    row_line = torch.searchsorted(
        torch.tensor(lines, device=data.device), pairs.line[at]
    )
    genes, place = torch.cat([pairs.a[at], pairs.b[at]]).unique(return_inverse=True)
    a, b = place.chunk(2)
    width = model.width
    p = pairs.vectors(model.gene_vectors())[genes][:, :width]
    block = embedding.line_tokens(model, data, torch.tensor(lines), None, None)
    block = block._replace(
        reference=embedding.contrast_reference(
            model, data, lines[0], data.training_lines
        )
    )
    found = [model.effects(part, block) for part in p.split(CHUNK)]
    e, others = (torch.cat(x, dim=1).float() for x in zip(*found))
    mean = e.mean(dim=0)
    maps = []
    for k in range(MAPS):
        order = np.random.default_rng([SEED, k]).permutation(len(lines))
        other = np.empty_like(order)
        other[order] = np.roll(order, 1)
        maps.append(torch.from_numpy(other).to(row_line.device))
    first, second = model.head[1].weight[0].float(), model.head[2].weight[0].float()
    names = ["own", "gene_mean", *(f"other_line_{k}" for k in range(MAPS))]
    parts: dict[str, list[Tensor]] = {}
    for rows in torch.arange(len(at), device=at.device).split(4096):
        line, i, j = row_line[rows], a[rows], b[rows]
        p_a, p_b = p[i], p[j]
        static = F.pad(
            torch.cat([p_a + p_b, p_a * p_b], dim=-1),
            (0, model.head[0].in_features - 2 * width),
        )
        kept = {
            "static": model.head[0](static)[:, 0],
            "centre": (others[:, i] * others[:, j]).mean(dim=0) @ second,
        }
        sources = {"own": (e[line, i], e[line, j]), "gene_mean": (mean[i], mean[j])}
        for k, other in enumerate(maps):
            sources[f"other_line_{k}"] = (e[other[line], i], e[other[line], j])
        for name, (e_a, e_b) in sources.items():
            kept[f"sum_{name}"] = (e_a + e_b) @ first[:width]
            kept[f"reference_product_{name}"] = (p_a * e_b + e_a * p_b) @ first[width:]
            kept[f"effect_product_{name}"] = (e_a * e_b) @ second
        own_a, own_b = sources["own"]
        rest = own_a - mean[i], own_b - mean[j]
        kept["rest"] = (
            (rest[0] + rest[1]) @ first[:width]
            + (p_a * rest[1] + rest[0] * p_b) @ first[width:]
            + (rest[0] * rest[1]) @ second
        )
        for name, value in kept.items():
            parts.setdefault(name, []).append(value.double().cpu())
    t = {name: torch.cat(values).numpy() for name, values in parts.items()}
    base = t["static"] - t["centre"]  # the score with E = 0

    def of(name: str) -> np.ndarray:
        return sum(t[f"{term}_{name}"] for term in TERMS)

    score = embedding.pair_scores(model, data, pairs, held.at, config)
    gap = close(torch.tensor(base + of("own")), torch.tensor(score), "the terms", True)
    scores = {
        "model": held.score(score),
        "static": held.score(t["static"], score),
        "no_effect": held.score(base, score),
        "effect_gene_mean": held.score(base + of("gene_mean"), score),
        "effect_rest": held.score(base + t["rest"], score),
    } | {name: held.score(base + of(name), score) for name in names[2:]}
    for name in ("zero", *names[1:]):
        for term in TERMS:
            theirs = 0.0 if name == "zero" else t[f"{term}_{name}"]
            scores[f"{term}_{name}"] = held.score(
                score - t[f"{term}_own"] + theirs, score
            )
    there = p.ne(0).any(dim=-1)
    size = e.norm(dim=-1).mean(dim=0) / p.norm(dim=-1).clamp_min(1e-12)

    def rank(x: Tensor) -> float:
        values = torch.linalg.svdvals(x[:, there].reshape(-1, width).double())
        return spectrum_stats(values.square().cpu().numpy())["effective_rank"]

    return {
        "largest_difference": gap,
        "rows": len(held.at),
        "lines": len(lines),
        "genes": len(genes),
        "reference_lines": len(others),
        "scores": scores,
        "term_spread": {
            term: held.lines(lambda rows, n=f"{term}_own": t[n][rows].std())
            for term in TERMS
        },
        "effect": two_way(e) | {"over_reference": float(size[there].median())},
        "rank": {"effect": rank(e), "effect_rest": rank(e - mean)},
    }


@embedding.scoring
def ridge_readout(
    model: UnifiedModel, data: embedding.Data
) -> tuple[Tensor, dict[str, float]]:
    """A ridge from the line part ``E`` to the standardized GeneEffect residual of
    the model's target (``geneeffect_terms``), one weight (1, width) for every gene
    as the residual readout has, fitted on the fit lines, each with the fit lines
    of its kind as the reference (as ``predict_dependency``). Also the share of the
    squared residual of those lines that the weight of the readout and the ridge
    weight explain."""
    u = model.gene_vectors()[:-1][:, : model.width]
    means = data.gene_means
    centre, sd = means.residual_scale
    xtx = torch.zeros(model.width, model.width, dtype=torch.float64, device=u.device)
    xty, yty = xtx[0].clone(), 0.0
    blocks = [
        (block, embedding.contrast_reference(model, data, int(kind[0]), data.fit))
        for kind in unified.kinds(data, data.fit.cpu()) if len(kind)
        for block in kind.split(8)
    ]  # fmt: skip
    for block, reference in blocks:
        tokens = embedding.line_tokens(model, data, block, None, None)
        tokens = tokens._replace(reference=reference)
        e = torch.cat([model.effects(part, tokens)[0] for part in u.split(CHUNK)], 1)
        # as a pass of one line: a line without a row of cells has E = 0
        has = (data.offsets[block + 1] > data.offsets[block]).to(e.device)
        e = e * has[:, None, None]
        y = data.targets[block] * data.scale + data.centre - means.mean - centre
        y = (y - means.kind_shift[data.real[block].long()]) / sd
        keep = torch.isfinite(y)
        x, y = e[keep].double(), y[keep].double()
        xtx += x.T @ x
        xty += x.T @ y
        yty += float(y.square().sum())
    # shortcut: one ridge value (1e-3 of the mean diagonal), no search
    eye = torch.eye(model.width, dtype=torch.float64, device=u.device)
    found = torch.linalg.solve(xtx + 1e-3 * xtx.diagonal().mean() * eye, xty)

    def explained(w: Tensor) -> float:
        return float(2 * w @ xty - w @ xtx @ w) / yty

    own = model.geneeffect_head["residual"].weight[0].double()
    shares = {"readout": explained(own), "ridge": explained(found)}
    return found[None].float(), shares


def has_cells(data: embedding.Data, lines: Sequence[int]) -> list[int]:
    """The lines of ``lines`` with a row of ``Data.cells``."""
    return [m for m in lines if data.offsets[m + 1] > data.offsets[m]]


def mean_cells(data: embedding.Data, cells: Tensor, lines: Sequence[int]) -> Tensor:
    """The mean row of ``cells`` (the rows of ``Data.cells``) of each line."""
    first = data.offsets.tolist()
    return torch.stack([cells[first[m] : first[m + 1]].float().mean(0) for m in lines])


@embedding.scoring
def states(model: UnifiedModel, data: embedding.Data, lines: Sequence[int]) -> Tensor:
    """The state of each line of ``lines`` (lines, width) with every cell: the first
    token of ``Z_c`` (``UnifiedModel.state``). With the token encoders it is the
    mean cell token; without them, the cell token of the pooled cells. Each has the
    basal mean token added."""
    out = []
    for line in lines:
        tokens = embedding.line_tokens(model, data, torch.tensor([line]), None, None)
        out.append(model.state(tokens)[0][0, 0].float())
    return torch.stack(out)


def apart(x: Tensor, first: Sequence[int], second: Sequence[int]) -> dict[str, Any]:
    """Of two groups of rows of ``x``: ``distance``, of their means; ``spread_first``
    and ``spread_second``, the root mean square distance of a row from the mean of
    its group; ``ratio``, the distance over that spread of the rows of both groups;
    and the mean and the largest ``ratio`` of ``SPLITS`` seeded random splits of
    the same rows into groups of the same sizes (the value without a difference)."""

    def parts(a: Sequence[int], b: Sequence[int]) -> tuple[float, float, float, float]:
        a, b = x[list(a)].double(), x[list(b)].double()
        da, db = (a - a.mean(0)).square().sum(-1), (b - b.mean(0)).square().sum(-1)
        distance = float((a.mean(0) - b.mean(0)).norm())
        both = float(torch.cat([da, db]).mean().sqrt())
        return (
            distance,
            float(da.mean().sqrt()),
            float(db.mean().sqrt()),
            distance / both,
        )

    def ratio(a: Sequence[int], b: Sequence[int]) -> float:
        return parts(a, b)[3]

    out: dict[str, Any] = {"first": len(first), "second": len(second)}
    if min(len(first), len(second)) < 2:
        return out
    rows = np.array([*first, *second])
    rng = np.random.default_rng(SEED)
    chance = [
        ratio(*np.split(rng.permutation(rows), [len(first)])) for _ in range(SPLITS)
    ]
    distance, spread_first, spread_second, found = parts(first, second)
    return out | {
        "distance": distance,
        "spread_first": spread_first,
        "spread_second": spread_second,
        "ratio": found,
        "random_mean": float(np.mean(chance)),
        "random_largest": float(np.max(chance)),
    }


def kind_record(data: embedding.Data, inputs: Mapping[str, Tensor], lines) -> dict:
    """``apart`` of each input of ``inputs`` (a row for each line of ``lines``: the
    GeneEffect fit lines and the SL training lines with cells or pseudo-cells):
    the lines with real cells against the bulk-only lines, in all the lines and in
    the SL training lines; and the SL training lines against the other lines, in
    each kind."""
    real = (
        np.ones(len(lines), bool) if data.real is None
        else data.real[torch.tensor(lines)].cpu().numpy()
    )  # fmt: skip
    sl = np.isin(lines, data.training_lines.numpy())
    groups = {
        "cells_or_bulk_only": (real, ~real),
        "cells_or_bulk_only_in_the_sl_training_lines": (real & sl, ~real & sl),
        "sl_training_or_other_lines_with_cells": (real & sl, real & ~sl),
        "sl_training_or_other_bulk_only_lines": (~real & sl, ~real & ~sl),
    }
    return {
        name: {
            group: apart(x, np.flatnonzero(first), np.flatnonzero(second))
            for group, (first, second) in groups.items()
        }
        for name, x in inputs.items()
    }


def probe_record(
    data: embedding.Data,
    inputs: Mapping[str, Tensor],
    lines: Sequence[int],
    gene_effect: pd.DataFrame,
    definitions: Any,
) -> dict[str, Any]:
    """Of each input of ``inputs`` (a row for each line of ``lines``): a ridge over
    the GeneEffect fit lines with real cells from the input to the GeneEffect
    residual of the selective genes (``ridge_predict``; the other genes have the
    gene mean), and the stage-one metrics of its prediction on ``fit`` (those
    lines), ``stop`` (the early-stop lines of GeneEffect) and ``val`` (the SL
    validation lines), each with real cells and a measured GeneEffect."""
    names = [data.lines[m] for m in lines]
    real = (
        np.ones(len(lines), bool) if data.real is None
        else data.real[torch.tensor(lines)].cpu().numpy()
    )  # fmt: skip
    measured = np.isin(names, gene_effect.index) & real
    fit = np.isin(lines, data.fit.cpu().numpy()) & measured
    held = data.rows.loc[data.rows["split"] == "val", "line"].unique()
    sides = {
        "fit": fit,
        "stop": np.isin(lines, data.stop.cpu().numpy()) & measured & ~fit,
        "val": np.isin(lines, held) & measured & ~fit,
    }
    used = np.flatnonzero(measured)
    truth = residual_frame(gene_effect, [names[i] for i in used], definitions)
    # shortcut: a missing value of a fit line is fit as the gene mean (residual 0)
    selective = list(definitions.selective)
    y = torch.from_numpy(truth[selective].fillna(0.0).to_numpy(np.float64))
    out = {}
    for name, x in inputs.items():
        guess = pd.DataFrame(0.0, index=truth.index, columns=truth.columns)
        guess[selective] = ridge_predict(x[used].cpu(), y, fit[used], 0).numpy()
        predicted = guess.add(definitions.gene_means, axis=1)
        out[name] = embedding.stage_one_metrics(
            predicted, gene_effect, definitions,
            {side: [names[i] for i in np.flatnonzero(rows)]
             for side, rows in sides.items()},
        )  # fmt: skip
    return out


def bound_record(
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
    score: np.ndarray,
    gene_effect: pd.DataFrame,
) -> dict[str, Any]:
    """The validation metric of ``score`` (of every row) plus ``w_1 f_1 + w_2 f_2``,
    with ``f_1 = -(r_A + r_B)``, ``f_2 = r_A r_B`` and ``r`` the measured GeneEffect
    of a gene in the line less the gene's mean over the fit lines of the line's
    kind, over one SD of those residuals. The metric is of the validation lines with
    a measured GeneEffect; a row with a gene without a value there has zero terms.
    The weights are of a logistic model of the label on the score and the two
    terms, each less its mean in the line and study of the row: ``training``,
    fitted on the SL training rows of the lines with GeneEffect (the model fits its
    own score to those rows, so this weighs the terms too little); ``held_out``,
    fitted for each validation line on the other validation lines. ``terms_alone``:
    the two terms without the score, their weights fitted on those training rows."""
    from sklearn.linear_model import LogisticRegression

    frame = gene_effect.reindex(index=data.lines, columns=data.genes)
    values = frame.to_numpy(np.float64)
    real = np.ones(len(values), bool) if data.real is None else data.real.cpu().numpy()
    fit = np.zeros(len(values), bool)
    fit[data.fit.cpu().numpy()] = True
    residual = np.full_like(values, np.nan)
    for kind in (True, False):
        mine = values[fit & (real == kind)]
        count = np.isfinite(mine).sum(axis=0)
        mean = np.where(
            count > 0, np.nansum(mine, axis=0) / np.maximum(count, 1), np.nan
        )
        residual[real == kind] = values[real == kind] - mean
    residual /= np.nanstd(residual[fit])
    rows = data.rows
    line = rows["line"].to_numpy()
    # A composite or missing anchor has no measured single-gene residual.
    residual = np.pad(
        residual, ((0, 0), (0, len(pairs.anchors) + 1)), constant_values=np.nan
    )
    r_a = residual[line, pairs.a.cpu().numpy()]
    r_b = residual[line, pairs.b.cpu().numpy()]
    terms = np.stack([-(r_a + r_b), r_a * r_b], axis=1)
    valued = np.isfinite(terms).all(axis=1)
    measured = np.isfinite(values).any(axis=1)[line]
    inputs = np.column_stack([score, np.where(valued[:, None], terms, 0.0)])
    groups = rows.groupby(["line", "study_id"], sort=False).ngroup().to_numpy()
    centred = inputs - pd.DataFrame(inputs).groupby(groups).transform("mean").to_numpy()
    label = rows["label"].to_numpy()

    def weights(keep: np.ndarray, first: int = 0) -> np.ndarray:
        model = LogisticRegression(C=1e4, max_iter=1000)
        keep = keep & valued
        found = model.fit(centred[keep, first:], label[keep]).coef_[0]
        if not first and found[0] <= 0:  # else the sum is not the score plus the terms
            raise ValueError("bound_record: the weight of the score is not above 0")
        return found

    held = Held(data, config)
    at, keep = held.at, measured[held.at]
    train = embedding.training_rows(study_lists(rows)) & measured
    w, alone = weights(train), weights(train, 1)
    scores = {
        "model": score[at],
        "training": (inputs @ w)[at],
        "terms_alone": (inputs[:, 1:] @ alone)[at],
    }
    held_out, folds = score[at].copy(), {}
    for m in np.unique(line[at][keep]):
        others = np.zeros(len(rows), bool)
        others[at] = keep & (line[at] != m)
        found = weights(others)
        folds[data.lines[m]] = found.tolist()
        mine = at[line[at] == m]
        held_out[line[at] == m] = inputs[mine] @ found
    scores["held_out"] = held_out
    return {
        "lines": int(len(np.unique(line[at][keep]))),
        "rows": int(keep.sum()),
        "rows_with_the_terms": int((keep & valued[at]).sum()),
        "training_rows": int((train & valued).sum()),
        "weights": {
            "training": w.tolist(),
            "terms_alone": alone.tolist(),
            "held_out": folds,
        },
        "scores": {
            name: {"metric": held.metric(x, keep), "lines": held.by_line(x, keep)}
            for name, x in scores.items()
        },
    }


def run(run_dirs: Sequence[Path], out: Path, device: str, bound: bool = False) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    for run_dir in run_dirs:
        if (out / f"{run_dir.name}.json").exists():
            raise FileExistsError(f"{out} has {run_dir.name}; use a new --out")
        kept = selected(run_dir)
        config = kept["config"]
        data, base, _ = embedding.load_data(config, torch.device(device))
        torch.manual_seed(int(config["seed"]))
        model = unified.build(config, data, None)
        unified.restore(model, kept["weights"])
        pairs = embedding.pair_rows(data, config)
        held = data.rows.loc[data.rows["split"] == "val", "line"].unique().tolist()
        lines = has_cells(
            data,
            sorted({*data.fit.tolist(), *data.stop.tolist(),
                    *data.training_lines.tolist(), *held}),
        )  # fmt: skip
        if data.live is not None:  # every line that a pass reads, from this encoder
            data.live.refresh(
                model.encoder, data, [m for m in lines if m < len(data.live.counts)]
            )
        if bound:
            every = np.flatnonzero(data.rows["split"].isin(["train", "val"]).to_numpy())
            score = np.zeros(len(data.rows))
            score[every] = embedding.pair_scores(model, data, pairs, every, config)
            write_json(out / f"{run_dir.name}.json", {
                "run": run_dir.name, "git": git_revision(), "check": kept["check"],
                "bound": bound_record(data, pairs, config, score, base.gene_effect),
            })  # fmt: skip
            continue
        frozen = data.cells if data.live is None else data.live.cache
        inputs = {
            "frozen_mean_cell": mean_cells(data, frozen, lines),
            "state": states(model, data, lines),
        }
        fitted = np.isin(lines, [*data.fit.tolist(), *data.training_lines.tolist()])
        record = {
            "run": run_dir.name, "git": git_revision(), "check": kept["check"],
            "form": model.form, "head": model.head_form,
            "protocol": (contrast_record if model.line_contrast else protocol_record)(
                model, data, pairs, config
            ),
            "kinds": kind_record(
                data, {n: x[fitted] for n, x in inputs.items()},
                [m for m, keep in zip(lines, fitted) if keep],
            ),
            "probe": probe_record(
                data, inputs, lines, embedding.compared(data, base.gene_effect),
                base.definitions,
            ),
        }  # fmt: skip
        if model.line_contrast:
            # the model's own GeneEffect: the reference of a line is the fit lines
            sides = {"stop": data.stop.tolist(), "val": held}
            sides = {
                side: [data.lines[m] for m in has_cells(data, sorted(rows))]
                for side, rows in sides.items()
            }
            gene_effect = embedding.compared(data, base.gene_effect)
            names = [
                m for rows in sides.values() for m in rows if m in gene_effect.index
            ]
            for name in ("geneeffect", "geneeffect_ridge"):
                if name == "geneeffect_ridge":
                    # what a linear readout of E can hold (the control arm has none)
                    weight, shares = ridge_readout(model, data)
                    model.geneeffect_head["residual"].weight.data.copy_(weight)
                    record["ridge_explained_on_fit"] = shares
                record[name] = embedding.stage_one_metrics(
                    embedding.geneeffect_table(model, data, names, config),
                    gene_effect, base.definitions, sides,
                )  # fmt: skip
        write_json(out / f"{run_dir.name}.json", record)
        log.info("%s: done", run_dir.name)
        del model, data, base, pairs
        torch.cuda.empty_cache()
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--bound", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    done = run(args.runs, args.out, args.device, args.bound)
    print(f"state checks: {done}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
