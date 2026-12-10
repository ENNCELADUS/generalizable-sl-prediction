"""Extra human GI studies (source C2, plan decision 6): continuous GI screens on lines
outside the validation and test side that the SL label rules do not hold. Wave 1 has
one, Diehl2021 (hTERT RPE-1, 3Cs multiplexed CRISPR in autophagy genes, 10,720 pairs),
read from SLKB's transcription of the study's own scores (``cdko_original_sl_results``:
the double-knockout LFC, SL below -1). That LFC is mostly the two single-gene effects
(an additive fit explains 87% of its variance), so each screen subtracts its additive
fit (the study's SUM model, with the single effects fitted on the pairs) before the
scale. A study with two or more lines, each one of the SL training lines that have node
tables (``context_lines``), joins the context pretraining (``C2``); any other study goes
to the static Head S1, each line as its own screen.

The BioGRID ORCS audit (spec §7) found no other clean study: the four ORCS anchor
studies outside the label rules hold one knockout-background screen each without a
parental screen (Xu2021, Chen2024, Kuehnle2023) or an organoid and HEK293T (Lo2025);
every other SLKB study is in the label rules."""

from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.builders.gi_sources.common import canonical_pairs, guard_lines, robust_z
from src.data.builders.sl_study_readers.combinatorial_slkb import _slkb_original

#: study -> (SLKB study PMID, the line identity of each SLKB line name). The RPE1
#: identity is the reviewed one of configs/benchmarks/sl_study_lines.csv.
STUDIES = {"Diehl2021": ("33956155", {"RPE1": "CVCL_4388"})}
#: C2 joins C1, whose screens clip at +-8 robust SD.
CLIP_C2 = 8.0


def read_extra_human(
    slkb_path: Path,
    mapper: Callable[[str], str],
    genes: Collection[str],
    holdout: Collection[str],
    split_path: Path,
    models_path: Path,
    identities_path: Path,
    context_lines: Collection[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The Head S1 rows and the C2 context rows of ``STUDIES`` from the SLKB SQL dump
    (``SQL_Dumps.zip``). ``y`` is minus the LFC left after each screen's additive
    single-gene fit (positive is SL), robust-scaled per screen (study, line) on the
    pairs without a ``holdout`` gene. ``attrs``: ``routing`` (the side of each study)
    and ``additive_r2`` (per ``study|line``)."""
    table = _slkb_original(str(slkb_path))
    frames = []
    for study, (pmid, lines) in STUDIES.items():
        rows = table[table["study_origin"] == pmid]
        unknown = sorted(set(rows["cell_line_origin"]) - set(lines))
        missing = sorted(set(lines) - set(rows["cell_line_origin"]))
        if unknown or missing:
            raise ValueError(
                f"{study}: SLKB lines with no identity {unknown}, no rows {missing}"
            )
        frames.append(
            pd.DataFrame(
                {
                    "gene_a": rows["gene_1"].astype(str),
                    "gene_b": rows["gene_2"].astype(str),
                    "y": -rows["SL_score"].astype(float),
                    "weight": 1.0,
                    "source": "",
                    "study": study,
                    "model_id": rows["cell_line_origin"].map(lines),
                }
            )
        )
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[np.isfinite(raw["y"])].reset_index(drop=True)
    guard_lines(raw["model_id"], split_path, models_path, identities_path)
    additive_r2 = {}
    for (study, line), index in raw.groupby(["study", "model_id"]).groups.items():
        raw.loc[index, "y"], additive_r2[f"{study}|{line}"] = _interaction(
            raw.loc[index]
        )

    covered = set(context_lines)
    study_lines = raw.groupby("study")["model_id"].agg(set)
    routing = {
        study: "C2" if len(ids) >= 2 and ids <= covered else "S1"
        for study, ids in study_lines.items()
    }
    side = raw["study"].map(routing)
    s1 = _scaled(raw[side == "S1"].assign(source="S1"), mapper, genes, holdout, None)
    c2 = _scaled(raw[side == "C2"].assign(source="C2"), mapper, genes, holdout, CLIP_C2)
    for out in (s1, c2):
        out.attrs.update(routing=routing, additive_r2=additive_r2)
    return s1, c2


def _interaction(screen: pd.DataFrame) -> tuple[np.ndarray, float]:
    """``y`` minus its least-squares fit ``c + s_a + s_b`` (one effect per gene), and
    the share of variance that fit explains."""
    genes = pd.unique(pd.concat([screen["gene_a"], screen["gene_b"]]))
    codes = {gene: i for i, gene in enumerate(genes)}
    design = np.zeros((len(screen), len(genes) + 1))
    design[:, -1] = 1.0
    rows = np.arange(len(screen))
    design[rows, screen["gene_a"].map(codes).to_numpy()] += 1.0
    design[rows, screen["gene_b"].map(codes).to_numpy()] += 1.0
    y = screen["y"].to_numpy()
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return residual, float(1.0 - residual.var() / y.var())


def _scaled(frame, mapper, genes, holdout, clip):
    """Canonical pairs, each screen (study, line) robust-scaled on its non-holdout
    pairs."""
    out = canonical_pairs(frame.reset_index(drop=True), mapper, genes)
    held = set(holdout)
    fit = ~(out["gene_a"].isin(held) | out["gene_b"].isin(held))
    for _, index in out.groupby(["study", "model_id"]).groups.items():
        out.loc[index, "y"] = robust_z(
            out.loc[index, "y"].to_numpy(), fit[index].to_numpy(), clip
        )
    return out
