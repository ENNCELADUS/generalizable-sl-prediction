"""Source C1: the continuous GI of the SL benchmark's training lines (design
docs/specs/2026-12-08-sl-second-order-pretraining-design.md, §5.2 B).

Rows: the labelled genetic rows with a finite score of the two-class screens
(``list_id`` with an SL call and a non-SL call) on the SL split's training lines and
its bulk-only lines. Each study's score is turned so that its training SL calls are
on the high side (the mean percentile rank of the SL calls minus that of the other
rows, mean over the study's screens; as ``oriented_rank`` of
``git show ddc21b4:src/experiments/sl/line_specificity.py``), then each screen becomes
a robust z, clipped to ``[-8, 8]``. A (study, pair) measured in two training lines or
more is a C1 row (one per screen); a pair of one line is a Head S1 row (the mean over
the line's screens). The pair orientation of the benchmark stays: an anchor pair is
(anchor, gene B), a combinatorial pair has ``gene_a < gene_b``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.builders.gi_sources.common import (
    GI_COLUMNS,
    MIN_SCALE,
    guard_lines,
    robust_z,
)
from src.data.extra_lines import load_bulk_lines
from src.data.splits import load_geneeffect_split

#: The studies whose score is not a signed continuous GI (they stay in the SL labels).
EXCLUDED = {
    "Du2017": "a hits-only table: the pairs it does not call have no GI score",
    "Najm2018": "a one-sided q value (SynLet statistic), not a signed GI",
    "Thompson2021": "a one-sided depletion p value, not a signed GI",
    "Dhoonmoon2020": "a one-sided log p value, not a signed GI",
    "Nebenfuehr2026": "a raw double-knockout phenotype, no single-knockout subtraction",
    "Knoll2025": "its genetic (DMSO) arm: a raw double-knockout LFC, no subtraction",
}
#: The clip of a screen's robust z.
Z_CLIP = 8.0
LABEL_COLUMNS = ["list_id", "study_id", "model_id", "design", "condition",
                 "gene_a", "gene_b", "score", "label"]  # fmt: skip
_KEY = ["gene_a", "gene_b", "source", "study", "model_id"]


def _rule_sl_high(texts: pd.Series) -> bool | None:
    """True when the study's genetic ``sl_direction`` texts put SL on the high side
    ("higher ..."), False when they put it on the low side, None when they are empty
    or disagree."""
    sides = {
        t.strip().lower().startswith("higher") for t in texts.fillna("") if t.strip()
    }
    return sides.pop() if len(sides) == 1 else None


def train_continuous(
    labels: pd.DataFrame,
    split_path: Path,
    models_path: Path,
    identities_path: Path,
    rules: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """The C1 table (``GI_COLUMNS``, ``list_id`` and ``combinatorial``, the key flag of
    ``pair_relations``), the Head S1 table
    (``GI_COLUMNS``) and a report: the training lines with a two-class genetic screen,
    each study's rows and score side against ``sl_direction`` of ``rules``, the
    excluded studies and the flat screens (MAD <= ``MIN_SCALE``)."""
    missing = sorted(set(LABEL_COLUMNS) - set(labels.columns))
    if missing:
        raise ValueError(f"the labels lack the column(s) {missing}")
    split = load_geneeffect_split(split_path)
    bulk = load_bulk_lines(split_path, split)
    train = {*split.train, *bulk.labelled, *bulk.unlabelled}
    rows = labels.loc[
        labels["label"].notna()
        & (labels["condition"] == "genetic")
        & labels["model_id"].isin(train)
        & np.isfinite(labels["score"]),
        LABEL_COLUMNS,
    ].reset_index(drop=True)
    rows = rows.assign(label=rows["label"].astype(int))
    rows = rows[rows.groupby("list_id")["label"].transform("nunique") == 2]
    lines = sorted(rows["model_id"].unique())
    guard_lines(lines, split_path, models_path, identities_path)
    combinatorial = rows["design"] == "combinatorial"
    unsorted = rows[combinatorial & (rows["gene_a"] >= rows["gene_b"])]
    if len(unsorted):
        raise ValueError(
            f"{len(unsorted)} combinatorial row(s) without gene_a < gene_b: "
            f"{unsorted[['gene_a', 'gene_b']].head(3).values.tolist()}"
        )

    excluded = rows["study_id"].isin(EXCLUDED)
    excluded_rows = rows[excluded].groupby("study_id").size()
    rows = rows[~excluded]
    mad = rows.groupby("list_id")["score"].transform(
        lambda x: (x - x.median()).abs().median()
    )
    flat = sorted(rows.loc[mad <= MIN_SCALE, "list_id"].unique())
    rows = rows[mad > MIN_SCALE]

    rank = rows.groupby("list_id")["score"].rank(pct=True)
    by_class = rows.assign(rank=rank).groupby(["study_id", "list_id", "label"])["rank"]
    by_class = by_class.mean().unstack()
    gap = (by_class[1] - by_class[0]).groupby("study_id").mean()
    signed = rows["score"] * np.where(rows["study_id"].map(gap) < 0, -1.0, 1.0)
    rows = rows.assign(
        y=signed.groupby(rows["list_id"]).transform(
            lambda v: robust_z(v.to_numpy(), np.ones(len(v), bool), Z_CLIP)
        ),
        weight=1.0,
        study=rows["study_id"],
    )
    multi = (
        rows.groupby(["study_id", "gene_a", "gene_b"])["model_id"].transform("nunique")
        >= 2
    )
    c1 = rows[multi]
    c1 = c1.assign(source="C1", combinatorial=c1["design"] == "combinatorial")
    c1 = c1[[*GI_COLUMNS, "list_id", "combinatorial"]]
    c1 = c1.sort_values(["study", "list_id", "gene_a", "gene_b"]).reset_index(drop=True)
    s1 = (
        rows[~multi].assign(source="S1").groupby(_KEY, sort=True)[["y", "weight"]]
        .mean().reset_index()[GI_COLUMNS]
    )  # fmt: skip

    rule = rules[rules["condition"] == "genetic"].groupby("study_id")["sl_direction"]
    rule = rule.agg(_rule_sl_high)
    studies = {}
    for study, part in rows.groupby("study_id"):
        sl_high = bool(gap[study] > 0)
        rule_high = None if rule.get(study) is None else bool(rule[study])
        studies[study] = {
            "lines": int(part["model_id"].nunique()),
            "lists": int(part["list_id"].nunique()),
            "rows_c1": int(multi[part.index].sum()),
            "rows_s1": int((~multi[part.index]).sum()),
            "rank_gap": float(gap[study]),
            "sl_high": sl_high,
            "rule_sl_high": rule_high,
            "agrees": None if rule_high is None else rule_high == sl_high,
        }
    report = {
        "training_lines": lines,
        "c1_lines": sorted(c1["model_id"].unique()),
        "rows": {"C1": len(c1), "S1": len(s1)},
        "studies": studies,
        "direction_disagreements": sorted(
            s for s, v in studies.items() if v["agrees"] is False
        ),
        "excluded_studies": {
            s: {"reason": reason, "rows": int(excluded_rows.get(s, 0))}
            for s, reason in EXCLUDED.items()
        },
        "flat_lists": flat,
    }
    return c1, s1, report
