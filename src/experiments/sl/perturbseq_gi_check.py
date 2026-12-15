"""The historical K-562 check of the Perturb-seq probe (``perturbseq_probe``): do the
measured responses rank the oriented GI tail of the Horlbeck 2018 map?

Design: ``docs/specs/2026-12-15-perturbseq-probing-design.md`` §5 (local). The recipe
is that of the boosted-tree reader of the earlier K-562 probe (commit ``0327a1c`` of
the branch ``feat/gi-definition``): the target ``y`` is the robust z-score (median,
1.4826 MAD) of minus the GI score over the labelled rows of the screen, the tail is
``y >= TAIL``; a boosted-tree regression on ``y`` gives the Spearman on the held rows
and a boosted-tree classifier of the tail gives its AUPRC (not normalized). Arms: the
static block (each gene source as ``STATIC_RANK`` principal components), static plus
the response block (the L2 norm of a profile, the change of its own target, missing
where the target is no readout gene, and ``STATIC_RANK`` response components), and
static plus the response block of another gene (one derangement, as in the probe).

Changes against that probe: every principal component is fit on the fit genes of the
fold alone; the folds are those of ``perturbseq_probe`` (held pairs, held genes); the
profiles are the matched-control responses of the collection, not z-scores; the
change of a target that is no readout gene is missing (the trees read a missing
value as such), not 0; the 13 pair relations of the static pair encoder are not an
input (they are not in this code). The threshold is of this K-562 map alone: no
other study is read.

Called by the probe's run without ``--datasets``; writes ``<run>/gi_check/``
(``folds.csv``, ``summary.csv``, ``record.json``).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier as TreeClassifier
from sklearn.ensemble import HistGradientBoostingRegressor as TreeRegressor
from sklearn.metrics import average_precision_score

from src.data.io import write_json
from src.experiments.sl import perturbseq_probe as probe
from src.experiments.sl.benchmark_baselines import HEADLINE
from src.experiments.sl.perturbseq_response import (
    Group,
    load_groups,
    principal_components,
)

log = logging.getLogger(__name__)

STUDY, TAIL = "Horlbeck2018", 1.5
#: the K-562 CRISPRi screens of Replogle 2022 (the earlier probe read the first)
DATASETS = ("replogle2022_k562_gwps", "replogle2022_k562_essential")
METRICS = ("spearman", "tail_auprc")


def oriented(score: pd.Series) -> pd.Series:
    """The robust z-score of minus the GI score: positive for SL."""
    value = -score
    centred = value - value.median()
    return centred / (1.4826 * centred.abs().median())


def symmetric(values: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.hstack([values[a] + values[b], values[a] * values[b]])


def check(
    group: Group, line: str, cohort: probe.Cohort
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The record of a stratum and the metrics of each protocol, fold and arm."""
    rows = cohort.labels
    rows = rows[
        (rows["study_id"] == STUDY)
        & (rows["model_id"] == line)
        & (rows["condition"] == HEADLINE)
        & np.isfinite(rows["score"])
    ]
    record: dict[str, Any] = {
        "stratum": probe.name_of(group), "model_id": line, "map_rows": len(rows)
    }  # fmt: skip
    if rows.empty:
        return record | {"reason": "no row of the map in this line"}, []
    rows = rows.assign(y=rows.groupby("list_id")["score"].transform(oriented))
    at = np.array([cohort.genes.get(g, -1) for g in group.targets])
    targets = pd.Index(group.targets)
    covered = set(targets[at >= 0])
    rows = rows[rows["gene_a"].isin(covered) & rows["gene_b"].isin(covered)]
    a, b = targets.get_indexer(rows["gene_a"]), targets.get_indexer(rows["gene_b"])
    y = rows["y"].to_numpy()
    tail = y >= TAIL
    endpoint = np.zeros(len(targets), dtype=bool)
    endpoint[a] = endpoint[b] = True
    own, index = group.own, np.arange(len(targets))
    record |= {
        "rows": len(rows), "genes": int(endpoint.sum()), "tail_rows": int(tail.sum()),
        "genes_without_own_readout": int((own[endpoint] < 0).sum()),
    }  # fmt: skip
    static = [
        np.where((at >= 0)[:, None], values[np.maximum(at, 0)], 0.0)
        for values in cohort.sources.values()
    ]
    scalars = np.column_stack(
        [np.linalg.norm(group.response, axis=1),
         np.where(own >= 0, group.response[index, np.maximum(own, 0)], np.nan)]
    )  # fmt: skip
    row_fold = probe.pair_folds(a.astype(str), b.astype(str))
    gene_fold = probe.gene_folds(len(targets))
    out = []
    for protocol in probe.PROTOCOLS:
        for fold in range(probe.FOLDS):
            held_gene, held_row = probe.held(protocol, fold, row_fold, gene_fold, a, b)
            parts = [
                principal_components(values, ~held_gene & (at >= 0), probe.STATIC_RANK)
                for values in static
            ]
            pcs = principal_components(group.response, ~held_gene, probe.STATIC_RANK)
            if pcs is None or any(part is None for part in parts):
                record["folds_under_the_rank"] = (
                    record.get("folds_under_the_rank", 0) + 1
                )
                continue
            response = np.column_stack([scalars, pcs])
            source = probe.shuffled_source(endpoint, held_gene, (probe.SEED, fold))
            usable = (source[a] >= 0) & (source[b] >= 0)
            base = symmetric(np.hstack(parts), a, b)
            other = symmetric(
                response, np.maximum(source[a], 0), np.maximum(source[b], 0)
            )
            arms = {
                "static": (base, None),
                "static+response": (np.hstack([base, symmetric(response, a, b)]), None),
                "static+shuffled response": (np.hstack([base, other]), usable),
            }
            for arm, (x, use) in arms.items():
                use = np.ones(len(y), dtype=bool) if use is None else use
                fit, test = ~held_row & use, held_row & use
                if len(np.unique(tail[fit])) < 2 or not tail[test].any():
                    continue
                value = TreeRegressor(random_state=probe.SEED).fit(x[fit], y[fit])
                call = TreeClassifier(random_state=probe.SEED).fit(x[fit], tail[fit])
                out.append(
                    {"stratum": record["stratum"], "protocol": protocol, "fold": fold,
                     "arm": arm, "held_rows": int(test.sum()),
                     "tail_share": float(tail[test].mean()),
                     "spearman": float(spearmanr(value.predict(x[test]), y[test])[0]),
                     "tail_auprc": float(average_precision_score(
                         tail[test], call.decision_function(x[test])))}
                )  # fmt: skip
            log.info("GI check %s %s fold %d", record["stratum"], protocol, fold)
    return record, out


def summary(folds: pd.DataFrame) -> pd.DataFrame:
    """Per stratum, protocol and arm: the mean over the folds, and the mean and the
    range over the folds of the arm minus static."""
    rows = []
    for (stratum, protocol), part in folds.groupby(["stratum", "protocol"], sort=False):
        base = part[part["arm"] == "static"].set_index("fold")
        for arm, of_arm in part.groupby("arm", sort=False):
            of_arm = of_arm.set_index("fold")
            row = {
                "stratum": stratum, "protocol": protocol, "arm": arm,
                "folds": len(of_arm), "tail_share": of_arm["tail_share"].mean(),
            }  # fmt: skip
            for metric in METRICS:
                gain = of_arm[metric] - base[metric]
                row |= {
                    metric: of_arm[metric].mean(), f"{metric}_gain": gain.mean(),
                    f"{metric}_gain_min": gain.min(), f"{metric}_gain_max": gain.max(),
                }  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows)


def run(config: Mapping[str, Any], cohort: probe.Cohort, out: Path) -> None:
    target = out / "gi_check"
    if (target / "record.json").exists():
        return
    records, folds = [], []
    for dataset in DATASETS:
        folder = Path(config["responses"]) / dataset
        if not (folder / "manifest.json").exists():
            continue
        for group in load_groups(folder, halves=False):
            line = cohort.line_of(group)
            if cohort.role(line) == "probe":
                record, found = check(group, line, cohort)
                records.append(record)
                folds += found
    if not records:
        return
    target.mkdir(parents=True, exist_ok=True)
    if folds:
        table = pd.DataFrame(folds)
        table.to_csv(target / "folds.csv", index=False)
        summary(table).to_csv(target / "summary.csv", index=False)
    write_json(
        target / "record.json", {"study": STUDY, "tail": TAIL, "strata": records}
    )
