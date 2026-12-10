"""Does the SL score of a run follow a screen's own values? The telemetry of the
components head (GI-definition design §5.6), read from finished runs.

    python -m src.experiments.sl.components_agreement TABLE_DIR --holdout-share 0.2 \\
        --run NAME=RUN_DIR [--run NAME=RUN_DIR ...] --out FILE.md

For each screen of the components table (``src.experiments.sl.components``) and each
run (``scores/embedding.parquet``, the run's score of every benchmark row): the
Spearman correlation of the score with the additive residual ``F_A + F_B - F_AB``,
with minus the double value and with minus the sum of the single values, and the
Pearson correlation with the residual inside the residual's SL tail (a robust z at or
above ``RESIDUAL_TAU``). Mean over the screens, apart for the lines whose rows the
extra loss reads and for the lines kept out of it (``components_holdout``); runs with
one ``NAME`` (the seeds of an arm) are averaged. The rows are training rows."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.builders.gi_sources.common import robust_z
from src.data.io import write_text
from src.experiments.sl.embedding import SCORER, components_holdout
from src.model.sl_second_order import RESIDUAL_TAU

GROUPS = {False: "Lines with the extra loss", True: "Lines kept out of the extra loss"}
COLUMNS = {
    "residual": "Spearman with the residual",
    "residual_tail": "Pearson with the residual in its SL tail",
    "double": "Spearman with minus the double value",
    "single": "Spearman with minus the sum of the single values",
}
PAIR = ["model_id", "gene_a", "gene_b"]


def agreement(
    table: pd.DataFrame, scores: pd.DataFrame, held: set[str]
) -> pd.DataFrame:
    """One row per group of lines (``GROUPS``): the mean over its screens of
    ``COLUMNS``. ``scores``: ``PAIR`` and ``score`` (one score per line and pair)."""
    joined = table.merge(scores, on=PAIR, how="inner", validate="many_to_one")
    records = []
    for (list_id, model_id), part in joined.groupby(["list_id", "model_id"]):
        residual = (part["f_a"] + part["f_b"] - part["f_ab"]).to_numpy()
        z = robust_z(residual, np.ones(len(part), bool), None)
        tail = z >= RESIDUAL_TAU
        rank = part["score"].rank()
        records.append(
            {
                "held": model_id in held,
                "residual": rank.corr(pd.Series(residual, index=part.index).rank()),
                "residual_tail": np.corrcoef(part["score"][tail], z[tail])[0, 1]
                if tail.sum() > 2
                else np.nan,
                "double": rank.corr((-part["f_ab"]).rank()),
                "single": rank.corr((-part["f_a"] - part["f_b"]).rank()),
            }
        )
    frame = pd.DataFrame(records)
    return (
        frame.groupby("held")[list(COLUMNS)]
        .mean()
        .assign(screens=frame.groupby("held").size())
    )


def read_scores(run_dir: Path) -> pd.DataFrame:
    scores = pd.read_parquet(run_dir / "scores" / f"{SCORER}.parquet")
    return scores.groupby(PAIR, as_index=False)["score"].mean()


def markdown(result: Mapping[str, pd.DataFrame], share: float) -> str:
    out = [
        "# The SL score of a run against the screens' own values (training rows)",
        "",
        f"Mean over the screens; {share:.0%} of the table's lines are kept out of the "
        "extra loss of the components head.",
    ]
    for held, title in GROUPS.items():
        out += ["", f"## {title}", ""]
        out += ["| Run | Screens | " + " | ".join(COLUMNS.values()) + " |"]
        out += ["| --- | ---: | " + " | ".join("---:" for _ in COLUMNS) + " |"]
        for name, frame in result.items():
            if held in frame.index:
                row = frame.loc[held]
                cells = " | ".join(f"{row[c]:+.3f}" for c in COLUMNS)
                out.append(f"| {name} | {row['screens']:.0f} | {cells} |")
    return "\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("table", type=Path, help="the folder of the components table")
    parser.add_argument("--holdout-share", type=float, required=True)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    table = pd.read_parquet(args.table / "components.parquet")
    held = components_holdout(table["model_id"], args.holdout_share)
    by_name: dict[str, list[pd.DataFrame]] = {}
    for item in args.run:
        name, run_dir = item.split("=", 1)
        by_name.setdefault(name, []).append(
            agreement(table, read_scores(Path(run_dir)), held)
        )
    result = {
        name: pd.concat(frames).groupby(level=0).mean()
        for name, frames in by_name.items()
    }
    write_text(args.out, markdown(result, args.holdout_share))
    print(markdown(result, args.holdout_share))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
