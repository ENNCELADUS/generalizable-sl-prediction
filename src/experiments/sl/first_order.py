"""The first-order share of the SL labels and of a model's score (GI-definition
design ``docs/specs/2026-12-10-sl-gi-definition-design.md`` §5.2), with no training.

Reads one finished run of the benchmark harness (``benchmark_baselines``: its
``lists.csv`` and ``scores.parquet``) and reports, on the training lines (in sample)
and the validation lines: the four ranking metrics of the harness's three scores
that hold only single-gene effects (``FIRST_ORDER``) beside a model's (``--base``,
the mean over its seed runs of each line's metrics), for every genetic screen, for the
anchor and the combinatorial screens apart and for each study; and the Spearman
correlation, inside a screen with both classes, of the model's score with each
first-order score, averaged as the metrics are (a study's screens, a line's studies, a
split's lines). The measured GeneEffect covers a part of the lines, so every score is
also given on those lines alone (``metrics_measured_lines``).
The harness's score table holds the held-out rows only, so the correlation is of the
validation lines. The test lines are not read. A report only: nothing here chooses
a model."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.data.io import write_json, write_text
from src.experiments.sl.benchmark_baselines import (
    HEADLINE,
    LIST_KEYS,
    MEAN_OF_FOUR,
    METRICS,
    line_records,
)

#: the harness's scores that hold only single-gene effects, higher = more SL
FIRST_ORDER = {
    "stage_one": "Predicted GeneEffect of stage one, minus the sum of the two genes",
    "measured_geneeffect": "Measured GeneEffect of the line, minus the sum",
    "pan_essentiality": "Training-line mean GeneEffect, minus the sum",
}
#: the sides that are read; the test lines are the result of a model, not of this report
SIDES = ("train", "val")
BASE = "base"
MEASURED = "measured_geneeffect"
DESIGNS = ("all", "anchor", "combinatorial")
PAIR = ["gene_a", "gene_b"]
#: a screen with fewer rows has no rank correlation
MIN_ROWS = 10


def seed_scorers(scorers: Sequence[str], base: str) -> list[str]:
    """The harness scorers ``<base>_s<seed>``; none is an error."""
    found = sorted(s for s in scorers if s.rpartition("_s")[0] == base)
    if not found:
        raise ValueError(f"no scorer {base}_s<seed> in the harness run")
    return found


def metric_means(lists: pd.DataFrame, seeds: Sequence[str]) -> pd.DataFrame:
    """Per split and scorer: the mean over lines of the four metrics and their mean.
    The base's value of a line is the mean over its seed runs."""
    lines = line_records(lists)
    lines["scorer"] = lines["scorer"].replace(dict.fromkeys(seeds, BASE))
    values = [*METRICS, MEAN_OF_FOUR]
    per_line = lines.groupby(["split", "scorer", "model_id"])[values].mean()
    groups = per_line.groupby(["split", "scorer"])
    return groups.mean().assign(lines=groups.size()).reset_index()


def score_agreement(
    scores: pd.DataFrame, seeds: Sequence[str], others: Sequence[str]
) -> pd.DataFrame:
    """Per screen and first-order scorer: the Spearman correlation of the base's score
    with that scorer's over the screen's rows, the mean over the base's seed runs.
    A screen below ``MIN_ROWS`` common rows, or with a constant score, has none."""
    keys = [*LIST_KEYS, *PAIR]
    tables = {
        name: group.set_index(keys)["score"] for name, group in scores.groupby("scorer")
    }
    for name, table in tables.items():
        if table.index.has_duplicates:  # a join on the pair would then multiply rows
            raise ValueError(f"{name}: a screen holds a gene pair twice")
    records = []
    for other in others:
        if other not in tables:  # a score that no row of the score table has
            continue
        for seed in seeds:
            both = pd.concat(
                {"base": tables[seed], "other": tables[other]}, axis=1
            ).dropna()
            ranks = both.groupby(LIST_KEYS).rank()
            for screen, group in ranks.groupby(LIST_KEYS):
                if len(group) < MIN_ROWS:
                    continue
                records.append(
                    dict(zip(LIST_KEYS, screen))
                    | {"scorer": other, "seed": seed,
                       "spearman": group["base"].corr(group["other"])}
                )  # fmt: skip
    columns = [*LIST_KEYS, "scorer", "seed", "spearman"]
    table = pd.DataFrame(records, columns=columns).dropna(subset="spearman")
    return table.groupby([*LIST_KEYS, "scorer"], as_index=False)["spearman"].mean()


def agreement_means(agreement: pd.DataFrame) -> pd.DataFrame:
    """Per split and scorer: the mean correlation over a study's screens, then a
    line's studies, then the lines (the order of ``line_records``)."""
    keys = ["split", "scorer", "model_id"]
    studies = agreement.groupby([*keys, "study_id"])["spearman"].mean()
    lines = studies.groupby(keys).mean()
    groups = lines.groupby(["split", "scorer"])
    return groups.mean().to_frame().assign(lines=groups.size()).reset_index()


def by_design(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        design: frame if design == "all" else frame[frame["design"] == design]
        for design in DESIGNS
    }


def report(run_dir: Path, base: str) -> dict:
    lists = pd.read_csv(run_dir / "lists.csv")
    lists = lists[lists["split"].isin(SIDES) & (lists["condition"] == HEADLINE)]
    seeds = seed_scorers(lists["scorer"].unique(), base)
    others = [name for name in FIRST_ORDER if name in set(lists["scorer"])]
    if not others:
        raise ValueError(f"{run_dir}: no first-order scorer of {list(FIRST_ORDER)}")
    lists = lists[lists["scorer"].isin([*seeds, *others])]
    scores = pd.read_parquet(
        run_dir / "scores.parquet",
        columns=[*LIST_KEYS, *PAIR, "scorer", "score"],
        filters=[
            ("scorer", "in", [*seeds, *others]),
            ("split", "in", list(SIDES)),
            ("condition", "==", HEADLINE),
        ],
    )
    agreement = score_agreement(scores, seeds, others)
    # the screens that have metrics: those with both classes
    agreement = agreement.merge(lists[LIST_KEYS].drop_duplicates(), on=LIST_KEYS)
    # a score that only a part of the lines has is compared on those lines
    measured = lists.loc[lists["scorer"] == MEASURED, "model_id"].unique()
    on_measured = lists[lists["model_id"].isin(measured)]

    def records(frame: pd.DataFrame) -> list[dict]:
        return frame.to_dict(orient="records")

    study_design = lists.groupby("study_id")["design"].agg(
        lambda x: "/".join(sorted(set(x)))
    )
    return {
        "harness_run": run_dir.name,
        "base": base,
        "base_runs": seeds,
        "first_order": others,
        "metrics": {
            design: records(metric_means(part, seeds))
            for design, part in by_design(lists).items()
        },
        "metrics_measured_lines": records(metric_means(on_measured, seeds)),
        "agreement": {
            design: records(agreement_means(part))
            for design, part in by_design(agreement).items()
        },
        "studies": [
            {"study_id": study, "design": study_design[study]} | row
            for study, part in lists.groupby("study_id")
            for row in records(metric_means(part, seeds))
        ],
        "study_agreement": [
            {"study_id": study} | row
            for study, part in agreement.groupby("study_id")
            for row in records(agreement_means(part))
        ],
    }


def markdown(result: dict) -> str:
    scorers = [BASE, *result["first_order"]]
    names = {BASE: f"The model ({result['base']}, {len(result['base_runs'])} runs)"}
    names |= FIRST_ORDER
    out = [
        f"# First-order share of the labels and of the score: {result['harness_run']}",
        "",
        "Training lines in sample and validation lines; the test lines are not read."
        " Genetic screens with both classes. Metrics: normalized AUPRC, AUROC, recall"
        " and NDCG in the top 10%, and their mean, averaged over a study's screens,"
        " a line's studies and the lines.",
    ]
    for design in DESIGNS:
        rows = {(r["split"], r["scorer"]): r for r in result["metrics"][design]}
        corr = {(r["split"], r["scorer"]): r for r in result["agreement"][design]}
        for split in SIDES:
            out += [
                "",
                f"## {design} screens, {split}",
                "",
                "| Score | Lines | Mean of four | nAUPRC | AUROC | Recall | NDCG"
                " | Spearman with the model inside a screen |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for scorer in scorers:
                row = rows.get((split, scorer))
                if row is None:
                    continue
                agree = corr.get((split, scorer))
                out.append(
                    f"| {names[scorer]} | {row['lines']} | {row[MEAN_OF_FOUR]:.3f} | "
                    + " | ".join(f"{row[m]:.3f}" for m in METRICS)
                    + (f" | {agree['spearman']:+.3f} |" if agree else " | |")
                )
    rows = {(r["split"], r["scorer"]): r for r in result["metrics_measured_lines"]}
    for split in SIDES:
        out += [
            "",
            f"## all screens, {split}, the lines with measured GeneEffect",
            "",
            "| Score | Lines | Mean of four | nAUPRC | AUROC | Recall | NDCG |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        out += [
            f"| {names[scorer]} | {rows[split, scorer]['lines']} | "
            f"{rows[split, scorer][MEAN_OF_FOUR]:.3f} | "
            + " | ".join(f"{rows[split, scorer][m]:.3f}" for m in METRICS)
            + " |"
            for scorer in scorers
            if (split, scorer) in rows
        ]
    studies = pd.DataFrame(result["studies"])
    agree = pd.DataFrame(
        result["study_agreement"],
        columns=["study_id", "split", "scorer", "spearman", "lines"],
    )
    for split in SIDES:
        part = studies[studies["split"] == split]
        wide = part.pivot(
            index=["study_id", "design"], columns="scorer", values=MEAN_OF_FOUR
        )
        lines = part[part["scorer"] == BASE].set_index("study_id")["lines"]
        corr = agree[(agree["split"] == split) & (agree["scorer"] == "stage_one")]
        corr = corr.set_index("study_id")["spearman"]
        out += [
            "",
            f"## By study, {split}: mean of four",
            "",
            "| Study | Design | Lines | "
            + " | ".join(scorers)
            + " | Spearman of the model with stage_one |",
            "| --- | --- | ---: | " + " | ".join("---:" for _ in scorers) + " | ---: |",
        ]
        for (study, design), row in wide.sort_index().iterrows():
            cells = " | ".join(
                "" if pd.isna(row.get(s)) else f"{row[s]:.3f}" for s in scorers
            )
            rho = f"{corr[study]:+.3f}" if study in corr.index else ""
            out.append(
                f"| {study} | {design} | {lines.get(study, '')} | {cells} | {rho} |"
            )
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="a finished harness run")
    parser.add_argument(
        "--base", required=True, help="the model's scorer name without _s<seed>"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = report(args.run_dir, args.base)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "first_order.json", result)
    write_text(args.out / "first_order.md", markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
