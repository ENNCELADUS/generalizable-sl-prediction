"""The components table of the GI-definition design (§5.5) and its report.

    python -m src.experiments.sl.components GI_CONFIG --raw data \\
        --stage-one PREDICTIONS.parquet --out data/sl_studies/components_v1

Writes ``components.parquet`` (``src.data.builders.sl_components``: F_A, F_B and F_AB
of a screen on the benchmark's labelled rows of the SL training lines),
``manifest.json`` (the split, the refused lines, the rows of each study) and the
report ``components.json`` / ``components.md``:

- for each screen, the R squared of the double value by the sum of the two single
  values, the rank correlation of the residual (F_AB - F_A - F_B) with the study's own
  score, and for Horlbeck2018 the agreement of the two replicates' residuals;
- the third score of §5.2: how the screen's own values rank its labels (minus the sum
  of the single values, minus the double value, minus the residual), beside stage
  one's predicted GeneEffect and the measured GeneEffect on the same rows;
- for each screen, the rank correlation of the screen's single values with stage one's
  predicted GeneEffect and with the measured GeneEffect of the line, over the genes.

The rows are training rows: the SL model has seen their labels, so its own score is
not in this report."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.data.builders.sl_components import COLUMNS, REPLICATES, components
from src.data.io import write_json, write_parquet, write_text
from src.experiments.sl.benchmark_baselines import (
    LIST_KEYS,
    MEAN_OF_FOUR,
    METRICS,
    line_records,
    line_values,
    list_records,
    read_gene_effect,
)
from src.experiments.sl.gi_pretrain import base_payload, load_config, write_manifest

TOP_K = 20  # of the harness configs
#: The share of a screen's rows, by the lowest mean residual, that is its tail.
TAIL = 0.1
SCORES = {
    "single": "Minus the sum of the screen's two single values",
    "double": "Minus the screen's double value",
    "residual": "Minus the residual (double minus the two single values)",
    "stage_one": "Minus the sum of stage one's two predicted GeneEffect values",
    "measured": "Minus the sum of the two measured GeneEffect values",
}


def rank_correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3 or np.ptp(x[keep]) == 0 or np.ptp(y[keep]) == 0:
        return None
    return float(spearmanr(x[keep], y[keep]).statistic)


def screens(table: pd.DataFrame, lines: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per screen (``list_id``). ``lines``: tables of line x gene values
    (stage one's predicted GeneEffect, the measured GeneEffect), each compared with
    the screen's single values over the screen's genes."""
    records = []
    for (study, list_id, model_id), part in table.groupby(COLUMNS[:3], sort=True):
        total = (part["f_a"] + part["f_b"]).to_numpy()
        residual = (part["f_ab"] - total).to_numpy()
        single = pd.concat(
            [
                part.set_index("gene_a")["f_a"],
                part.set_index("gene_b")["f_b"],
            ]
        )
        single = single.groupby(level=0).mean()
        record = {
            "study_id": study,
            "list_id": list_id,
            "model_id": model_id,
            "rows": len(part),
            "genes": len(single),
            "r2_additive": float(np.corrcoef(part["f_ab"], total)[0, 1] ** 2),
            "residual_with_score": rank_correlation(residual, part["score"].to_numpy()),
        }
        for name, values in lines.items():
            record[f"single_with_{name}"] = (
                rank_correlation(
                    single.to_numpy(),
                    values.loc[model_id].reindex(single.index).to_numpy(dtype=float),
                )
                if model_id in values.index
                else None
            )
        if set(REPLICATES) <= set(part.columns) and part[REPLICATES[0]].notna().any():
            both = part[REPLICATES].dropna()
            one, two = (both[c].to_numpy() for c in REPLICATES)
            tail = (one + two) <= np.quantile(one + two, TAIL)
            record["replicates"] = rank_correlation(one, two)
            # of the tail rows of one replicate, the share in the tail of the other
            in_one, in_two = (v <= np.quantile(v, TAIL) for v in (one, two))
            record["replicates_tail_overlap"] = float(
                (in_one & in_two).sum() / in_one.sum()
            )
            record["replicates_in_tail"] = rank_correlation(one[tail], two[tail])
        records.append(record)
    return pd.DataFrame(records)


def label_ranking(
    table: pd.DataFrame, scores: Mapping[str, np.ndarray]
) -> pd.DataFrame:
    """The four metrics of each score over the table's screens, mean over the lines:
    one row per (study or "every study", score)."""
    frame = pd.concat(
        [
            table[[c for c in LIST_KEYS if c != "split"] + ["label"]].assign(
                split="train", scorer=name, score=score
            )
            for name, score in scores.items()
        ],
        ignore_index=True,
    )
    frame["label"] = frame["label"].astype(int)
    records = []
    for study in ["every study", *sorted(frame["study_id"].unique())]:
        part = frame if study == "every study" else frame[frame["study_id"] == study]
        by_line = line_records(list_records(part, TOP_K))
        for scorer, group in by_line.groupby("scorer"):
            records.append(
                {"study": study, "score": scorer, "lines": len(group)}
                | {m: float(group[m].mean()) for m in [MEAN_OF_FOUR, *METRICS]}
            )
    return pd.DataFrame(records)


def run(config: Mapping[str, Any], raw: Path, stage_one: Path, out: Path) -> dict:
    paths = config["paths"]
    labels = pd.read_parquet(config["labels"])
    models, identities = Path(paths["model"]), Path(config["identities"])
    table, studies = components(labels, raw, Path(config["split"]), models, identities)
    out.mkdir(parents=True, exist_ok=True)
    kept = [c for c in [*COLUMNS, *REPLICATES] if c in table.columns]
    write_parquet(out / "components.parquet", table[kept])
    write_manifest(
        out,
        base_payload(config, None)
        | {"labels": str(config["labels"]), "rows": len(table), "studies": studies},
    )
    lines = {
        "stage_one": pd.read_parquet(stage_one),
        "measured": read_gene_effect(Path(paths["gene_effect"])),
    }
    scores = {
        "single": -(table["f_a"] + table["f_b"]).to_numpy(),
        "double": -table["f_ab"].to_numpy(),
        "residual": -(table["f_ab"] - table["f_a"] - table["f_b"]).to_numpy(),
    } | {name: -line_values(values, table) for name, values in lines.items()}
    own = {name: scores[name] for name in ("single", "double", "residual")}
    # the rows that every score ranks: the lines with a stage-one prediction
    common = np.logical_and.reduce([np.isfinite(score) for score in scores.values()])
    result = {
        "rows": len(table),
        "studies": studies,
        "screens": screens(table, lines).to_dict("records"),
        "label_ranking": label_ranking(table, own).to_dict("records"),
        "label_ranking_common_rows": label_ranking(
            table[common], {name: score[common] for name, score in scores.items()}
        ).to_dict("records"),
    }
    write_json(out / "components.json", result)
    write_text(out / "components.md", markdown(result))
    return result


def _cell(value: Any) -> str:
    return "" if value is None or value != value else f"{value:+.3f}"


def markdown(result: Mapping[str, Any]) -> str:
    out = [
        "# Components table: F_A, F_B and F_AB of a screen",
        "",
        f"{result['rows']} benchmark rows of the SL training lines with components.",
        "",
        "| Study | Training lines | Labelled rows | Rows with components | Lines |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for study, r in result["studies"].items():
        out.append(
            f"| {study} | {r['training_lines']} | {r['labelled_rows']} | {r['rows']} "
            f"| {r['lines']} |"
        )
    out += ["", "The score of each study:", ""]
    out += [f"- {study}: {r['null_model']}." for study, r in result["studies"].items()]
    table = pd.DataFrame(result["screens"])
    numeric = [c for c in table.columns if c not in ("study_id", "list_id", "model_id")]
    out += [
        "",
        "## Screens, mean over a study's screens",
        "",
        "R squared: the double value by the sum of the two single values. The other",
        "columns are Spearman correlations (the tail overlap is a share).",
        "",
        "| Study | Screens | " + " | ".join(numeric) + " |",
        "| --- | ---: | " + " | ".join("---:" for _ in numeric) + " |",
    ]
    for study, part in table.groupby("study_id"):
        mean = part[numeric].apply(pd.to_numeric, errors="coerce").mean()
        cells = [
            f"{mean[c]:.0f}" if c in ("rows", "genes") else _cell(mean[c])
            for c in numeric
        ]
        out.append(f"| {study} | {len(part)} | " + " | ".join(cells) + " |")
    titles = {
        "label_ranking": "How the screen's own values rank its labels (training rows)",
        "label_ranking_common_rows": "The same beside the GeneEffect scores, on the "
        "rows that every score ranks",
    }
    head = "| Study | Score | Lines | Mean of the four | " + " | ".join(METRICS) + " |"
    rule = "| --- | --- | ---: | ---: | " + " | ".join("---:" for _ in METRICS) + " |"
    for key, title in titles.items():
        out += ["", f"## {title}", "", "Mean over the lines; higher is better.", ""]
        out += [head, rule]
        for r in result[key]:
            out.append(
                f"| {r['study']} | {SCORES[r['score']]} | {r['lines']} | "
                f"{r[MEAN_OF_FOUR]:.3f} | "
                + " | ".join(f"{r[m]:.3f}" for m in METRICS)
                + " |"
            )
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", type=Path, help="the GI pretraining config")
    parser.add_argument("--raw", type=Path, required=True, help="the data root")
    parser.add_argument("--stage-one", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    run(load_config(args.config), args.raw, args.stage_one, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
