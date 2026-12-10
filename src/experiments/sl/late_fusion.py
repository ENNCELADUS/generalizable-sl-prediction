"""Late fusion of finished SL runs, with no training (architecture review, Gate 2, the
two basal inputs together, first step): is the mean of the scores of two runs that
read different basal inputs above the mean of two seeds of one run?

Each run's score is scaled to zero mean and unit SD in a line; a fused score is the
mean of two scaled scores. For each arm of ``runs`` (its runs at several seeds): the
single runs, and the mean of each two of its seeds. For each two arms: the mean of
each run of the one with each run of the other. A row of the report is the mean, over
those members, of each line's metrics (the harness's ``line_records``: screens, then
studies, then lines). Differences are per line, with the harness's line bootstrap;
each arm is also compared with the ``reference`` arm, at one run and at the mean of
two seeds.
The agreement of two runs is the Spearman correlation of their scores in a line.

With ``other_lines`` set to a whole number ``k >= 1`` (``null`` for none), each run's
``k`` other-line control tables (``embedding_other_line.parquet``, ...) are read beside
its score table to report, per arm, the mean over runs of each line's own
``four_metric_mean`` minus the ``four_metric_mean`` of the mean raw score of the ``k``
controls (``line_use``; SL protocol §18.1 and §19.1), the paired
difference arm minus ``reference`` of that gap (``line_use_differences``), and the
held-out cross-line ordering on each run's raw scores (``cross_line_ordering``), on all
held-out lines and on the lines with measured GeneEffect.

``rows``: a harness run's ``scores.parquet`` (it gives the held-out rows and labels).
Outputs in ``<output_root>/<task>/<run-id>/``: ``metrics.json`` and ``results.md``.

    python -m src.experiments.sl.late_fusion configs/sl/late_fusion.yaml --run-id ID
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from itertools import combinations, product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.io import write_json, write_text
from src.eval.metrics import line_mean_interval
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import bind
from src.experiments.sl.benchmark_baselines import (
    LIST_KEYS,
    MEAN_OF_FOUR,
    METRICS,
    cross_line_ordering,
    line_records,
    list_records,
)
from src.experiments.sl.embedding import other_line_name

KEYS = ["model_id", "design", "gene_a", "gene_b"]
SETS = {
    "val": "Validation (17 lines)",
    "test": "Test (16 lines)",
    "test_without_geneeffect": "Test lines without measured GeneEffect (5)",
}
LINE_USE_SETS = SETS | {
    "val_with_geneeffect": "Validation lines with measured GeneEffect (12)",
    "test_with_geneeffect": "Test lines with measured GeneEffect (11)",
}
ORDERING_SETS = {
    key: LINE_USE_SETS[key]
    for key in ("val", "test", "val_with_geneeffect", "test_with_geneeffect")
}
SHORT = {"auprc_corrected": "Normalized AUPRC", "auroc": "AUROC",
         "recall_top10": "Recall @ top 10%", "ndcg_top10": "NDCG @ top 10%",
         MEAN_OF_FOUR: "Mean of the four"}  # fmt: skip


def load_config(path: Path) -> dict[str, Any]:
    config = read_yaml(path)
    require_keys(
        config,
        {"kind", "seed", "output_root", "task", "rows", "split", "top_k", "bootstrap",
         "other_lines", "reference", "runs"},
        "config",
    )  # fmt: skip
    if config["kind"] != "sl_late_fusion":
        raise ValueError(f"{path} is a {config['kind']} config")
    if config["reference"] not in config["runs"]:
        raise ValueError("reference: one of the arms of runs")
    other_lines = config["other_lines"]
    if other_lines is not None and (
        isinstance(other_lines, bool)
        or not isinstance(other_lines, int)
        or other_lines < 1
    ):
        raise ValueError("other_lines: null or a whole number, 1 or above")
    return config


def scaled(score: np.ndarray, line: np.ndarray) -> np.ndarray:
    """``score`` with zero mean and unit SD in each line; a line with one score
    for every row is 0 (it ranks nothing). The scale is that of the line's own
    scores, without a label: an analysis of finished runs, not a model (SL protocol
    §10)."""
    if not np.isfinite(score).all():
        raise ValueError("a score is not finite")
    grouped = pd.Series(score).groupby(line)
    spread = grouped.transform("std").fillna(0.0)
    centred = score - grouped.transform("mean")
    return (centred / spread.where(spread > 0, 1.0)).to_numpy()


def agreement(a: np.ndarray, b: np.ndarray, rows: pd.DataFrame) -> pd.Series:
    """The Spearman correlation of two scores in each line, by (split, model_id)."""
    frame = rows[["split", "model_id"]].assign(a=a, b=b)
    return frame.groupby(["split", "model_id"])[["a", "b"]].apply(
        lambda g: g["a"].corr(g["b"], method="spearman")
    )


def members(runs: Mapping[str, Sequence[str]]) -> dict[str, list[tuple]]:
    """Each row of the report and its members: one run, or two runs to fuse."""
    out: dict[str, list[tuple]] = {}
    for arm, paths in runs.items():
        out[arm] = [((arm, k),) for k in range(len(paths))]
    for arm, paths in runs.items():
        if len(paths) < 2:  # an arm at one seed has no mean of two seeds
            continue
        out[f"{arm} + {arm}"] = [
            ((arm, i), (arm, j)) for i, j in combinations(range(len(paths)), 2)
        ]
    for a, b in combinations(runs, 2):
        out[f"{a} + {b}"] = [
            ((a, i), (b, j))
            for i, j in product(range(len(runs[a])), range(len(runs[b])))
        ]
    return out


def run(config: Mapping[str, Any], run_id: str) -> Path:
    run_dir = Path(config["output_root"]) / config["task"] / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    bind(run_dir, config)
    rows = pd.read_parquet(config["rows"])
    rows = rows[rows["scorer"] == "labels"].reset_index(drop=True)
    index = pd.MultiIndex.from_frame(rows[KEYS])
    line = rows["model_id"].to_numpy()

    def read_score(path: str | Path) -> np.ndarray:
        table = pd.read_parquet(path).set_index(KEYS)["score"]
        values = table.reindex(index).to_numpy(np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: a score is not finite")
        return values

    raw_scores, scores = {}, {}
    for arm, paths in config["runs"].items():
        for k, path in enumerate(paths):
            raw = read_score(path)
            raw_scores[arm, k] = raw
            scores[arm, k] = scaled(raw, line)
    top_k = int(config["top_k"])

    def lines_of(score: np.ndarray) -> pd.DataFrame:
        frame = rows[[*LIST_KEYS, "label"]].assign(scorer="model", score=score)
        records = line_records(list_records(frame, top_k))
        return records.set_index(["split", "model_id"])[[*METRICS, MEAN_OF_FOUR]]

    def mean(tables: Sequence[pd.DataFrame | pd.Series]) -> Any:
        return pd.concat(tables).groupby(level=[0, 1]).mean()

    own_lines = {key: lines_of(score) for key, score in scores.items()}
    rows_of = members(config["runs"])
    per_line = {
        name: mean([
            own_lines[member[0]] if len(member) == 1
            else lines_of(np.mean([scores[m] for m in member], axis=0))
            for member in group
        ])
        for name, group in rows_of.items()
    }  # fmt: skip
    agree = {
        name: mean([agreement(scores[a], scores[b], rows) for a, b in group])
        for name, group in rows_of.items() if len(group[0]) == 2
    }  # fmt: skip
    split = pd.read_csv(Path(config["split"]).with_suffix(".csv"), dtype=str)
    without = set(split.loc[split["group"] == "without_geneeffect", "model_id"])
    with_ge = set(split.loc[split["group"] == "with_geneeffect", "model_id"])

    def of(table: Any, name: str) -> Any:
        """The lines of the set ``name`` of a table indexed by (split, model_id)."""
        if name in ("val", "test"):
            return table.loc[name]
        if name == "test_without_geneeffect":
            side = table.loc["test"]
            return side[side.index.isin(without)]
        if name == "val_with_geneeffect":
            side = table.loc["val"]
            return side[side.index.isin(with_ge)]
        if name == "test_with_geneeffect":
            side = table.loc["test"]
            return side[side.index.isin(with_ge)]
        raise KeyError(name)

    arms = list(config["runs"])
    reference = config["reference"]
    contrasts = [(f"{a} + {a}", a) for a in arms]
    for a in arms:  # an arm against the reference: one run, then the mean of two seeds
        contrasts += [(a, reference), (f"{a} + {a}", f"{reference} + {reference}")]
    for a, b in combinations(arms, 2):
        cross = f"{a} + {b}"
        contrasts += [
            (cross, (f"{a} + {a}", f"{b} + {b}")),
            (cross, (a, b)),
            (cross, reference),
            (cross, f"{reference} + {reference}"),
        ]
    # with arms at one seed, the rows of two seeds do not exist
    contrasts = [
        (row, control) for row, control in contrasts
        if {row, *((control,) if isinstance(control, str) else control)} <= set(rows_of)
    ]  # fmt: skip
    reps, seed = int(config["bootstrap"]), int(config["seed"])

    def interval_entry(series: pd.Series, key: str) -> dict[str, Any]:
        values = of(series, key).dropna().to_numpy()
        return {
            "difference": float(values.mean()),
            "interval": line_mean_interval(values, repeats=reps, seed=seed),
        }

    differences = []
    for name, control in dict.fromkeys(contrasts):
        controls = (control,) if isinstance(control, str) else control
        if name in controls:
            continue
        base = sum(per_line[c][MEAN_OF_FOUR] for c in controls) / len(controls)
        gap = per_line[name][MEAN_OF_FOUR] - base
        entry = {"row": name, "control": " and ".join(controls)}
        for key in SETS:
            entry[key] = interval_entry(gap, key)
        differences.append(entry)
    metrics: dict[str, Any] = {
        "run_id": run_id,
        "members": {name: len(group) for name, group in rows_of.items()},
        "sets": {
            key: {name: {"lines": len(of(table, key))} | of(table, key).mean().to_dict()
                  for name, table in per_line.items()}
            for key in SETS
        },
        "differences": differences,
        "agreement": {
            key: {name: float(of(series, key).mean()) for name, series in agree.items()}
            for key in SETS
        },
    }  # fmt: skip
    other_lines = config["other_lines"]
    if other_lines is not None:
        line_gap = {}
        for arm, paths in config["runs"].items():
            gaps = []
            for k, path in enumerate(paths):
                # the metrics of the mean raw score of the k controls (SL protocol
                # §18.1), not the mean of their metrics: one control, every report
                other = np.mean(
                    [
                        read_score(
                            Path(path).with_name(
                                f"embedding_{other_line_name(j)}.parquet"
                            )
                        )
                        for j in range(other_lines)
                    ],
                    axis=0,
                )
                gaps.append(
                    own_lines[arm, k][MEAN_OF_FOUR] - lines_of(other)[MEAN_OF_FOUR]
                )
            line_gap[arm] = mean(gaps)
        metrics["line_use"] = {
            arm: {key: interval_entry(line_gap[arm], key) for key in LINE_USE_SETS}
            for arm in arms
        }
        metrics["line_use_differences"] = [
            {"row": arm, "control": reference}
            | {
                key: interval_entry(line_gap[arm] - line_gap[reference], key)
                for key in LINE_USE_SETS
            }
            for arm in arms
            if arm != reference
        ]
        with_mask = rows["model_id"].isin(with_ge).to_numpy()
        with_rows = rows.loc[with_mask].reset_index(drop=True)
        ordering: dict[str, dict[str, Any]] = {}
        for arm, paths in config["runs"].items():
            all_runs = [
                cross_line_ordering(rows, raw_scores[arm, k], reps, seed)
                for k in range(len(paths))
            ]
            ge_runs = [
                cross_line_ordering(
                    with_rows, raw_scores[arm, k][with_mask], reps, seed
                )
                for k in range(len(paths))
            ]
            arm_ordering: dict[str, Any] = {}
            for key, source, split_name in (
                ("val", all_runs, "val"),
                ("test", all_runs, "test"),
                ("val_with_geneeffect", ge_runs, "val"),
                ("test_with_geneeffect", ge_runs, "test"),
            ):
                values = [r[split_name]["value"] for r in source if split_name in r]
                if values:
                    arm_ordering[key] = {
                        "mean": float(np.mean(values)),
                        "seeds": values,
                    }
            ordering[arm] = arm_ordering
        metrics["cross_line_ordering"] = ordering
    write_json(run_dir / "metrics.json", metrics)
    write_text(run_dir / "results.md", results_markdown(metrics))
    return run_dir


def results_markdown(metrics: Mapping[str, Any]) -> str:
    columns = [*METRICS, MEAN_OF_FOUR]
    out = [f"# Late fusion of finished SL runs: {metrics['run_id']}", ""]
    for number, (key, title) in enumerate(SETS.items(), start=1):
        table = metrics["sets"][key]
        best = {c: max(row[c] for row in table.values()) for c in columns}
        out += [
            f"**Table {number}.** {title}: the four ranking metrics of the SL "
            "benchmark, mean over lines (higher is better). A row with `+` is the "
            "mean of two runs' scores, each scaled in a line; a row is the mean over "
            "its members (seeds, or pairs of runs).",
            "",
            "| Score | Members | " + " | ".join(SHORT[c] for c in columns) + " |",
            "| --- | ---: |" + " ---: |" * len(columns),
            *("| " + name + f" | {metrics['members'][name]} | " + " | ".join(
                f"**{row[c]:.3f}**" if row[c] == best[c] else f"{row[c]:.3f}"
                for c in columns) + " |"
              for name, row in table.items()),
            "",
        ]  # fmt: skip

    def interval_cell(entry: Mapping[str, Any]) -> str:
        return "{:+.3f} [{:+.3f}, {:+.3f}]".format(
            entry["difference"], *entry["interval"]
        )

    out += [
        "**Table 4.** Difference in the mean of the four metrics, mean over lines, "
        "with a 95% interval from a bootstrap of the lines.",
        "",
        "| Score − control | " + " | ".join(SETS.values()) + " |",
        "| --- |" + " ---: |" * len(SETS),
        *(f"| ({entry['row']}) − ({entry['control']}) | " + " | ".join(
            interval_cell(entry[key]) for key in SETS) + " |"
          for entry in metrics["differences"]),
        "",
        "**Table 5.** Agreement of two runs: the Spearman correlation of their "
        "scores in a line, mean over lines and over the pairs of runs.",
        "",
        "| Two runs | " + " | ".join(SETS.values()) + " |",
        "| --- |" + " ---: |" * len(SETS),
        *(f"| {name} | " + " | ".join(
            f"{metrics['agreement'][key][name]:.3f}" for key in SETS) + " |"
          for name in metrics["agreement"]["val"]),
        "",
    ]  # fmt: skip
    if "line_use" in metrics:

        def ordering_cell(entry: Mapping[str, Any] | None) -> str:
            if entry is None:
                return "—"
            seeds = ", ".join(f"{v:.3f}" for v in entry["seeds"])
            return f"{entry['mean']:.3f} ({seeds})"

        out += [
            "**Table 6.** Line use: each run's mean of the four metrics minus that "
            "of the mean score of its other-line controls, averaged over runs and "
            "then over lines, with a 95% interval from a bootstrap of the lines.",
            "",
            "| Arm | " + " | ".join(LINE_USE_SETS.values()) + " |",
            "| --- |" + " ---: |" * len(LINE_USE_SETS),
            *(f"| {arm} | " + " | ".join(
                interval_cell(sets[key]) for key in LINE_USE_SETS) + " |"
              for arm, sets in metrics["line_use"].items()),
            "",
            "**Table 7.** Difference in line use (arm minus reference): per-line "
            "difference of the values in Table 6, mean over lines, with a 95% "
            "interval from a bootstrap of the lines.",
            "",
            "| Arm − reference | " + " | ".join(LINE_USE_SETS.values()) + " |",
            "| --- |" + " ---: |" * len(LINE_USE_SETS),
            *(f"| ({entry['row']}) − ({entry['control']}) | " + " | ".join(
                interval_cell(entry[key]) for key in LINE_USE_SETS) + " |"
              for entry in metrics["line_use_differences"]),
            "",
            "**Table 8.** Held-out cross-line ordering on the raw scores: share of "
            "(line that called the pair SL, line that did not) examples of one study "
            "and gene pair ordered correctly, mean over studies and then over runs "
            "(each run's value in parentheses; 0.5 for a score that is the same in "
            "every line).",
            "",
            "| Arm | " + " | ".join(ORDERING_SETS.values()) + " |",
            "| --- |" + " ---: |" * len(ORDERING_SETS),
            *(f"| {arm} | " + " | ".join(
                ordering_cell(sets.get(key)) for key in ORDERING_SETS) + " |"
              for arm, sets in metrics["cross_line_ordering"].items()),
            "",
        ]  # fmt: skip
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args(argv)
    print(run(load_config(args.config), args.run_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
