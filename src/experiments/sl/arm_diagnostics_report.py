"""The report of the arm diagnostics (``src.experiments.sl.arm_diagnostics``).

SL comes from the score files that each run wrote in its one scoring pass (no row is
scored again): the score on the line's own input (``matched``), on the mean input
(``mean_input``) and on the input of four other lines (``other_line``: the mean of
their metrics). A reported value is the mean over the lines of each line's mean over
the seeds. Into ``<output_root>/arm_diagnostics/<ID>/report/``:

- ``tables/sl_lines.parquet``: each line's metrics by arm, seed, input and stratum of
  pairs (``all``; ``seen``: the same study labelled the pair in a training line;
  ``new_pair``: it did not, and the training rows hold both genes);
- ``tables/sl.csv``: the three-seed means; ``tables/sl_contrasts.csv``: paired
  differences with 95% line bootstrap intervals (an arm less the reference arm and
  less its parent; the matched input less each other input);
- ``tables/cross_line.csv``: ``benchmark_baselines.cross_line_ordering``, the share of
  (line with the SL call, line without it) examples of one pair that the score
  orders right, on the training, validation and test lines;
- ``tables/phases.csv`` and ``tables/geneeffect.csv`` from each run's ``metrics.json``;
  ``tables/replay.csv``: each epoch of a frozen replay against the recorded run;
- one table for each file of the diagnostics (mean, least and most over the seeds),
  ``tables/missing.csv`` (the states without a file), ``report.md`` and ``figures/``.

``python -m src.experiments.sl.arm_diagnostics_report CONFIG --run-id ID`` (CPU).
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.io import write_parquet, write_text
from src.eval.metrics import line_mean_interval
from src.experiments.sl.arm_diagnostics import load_config
from src.experiments.sl.benchmark_baselines import (
    MEAN_OF_FOUR,
    METRICS,
    STUDY_KEYS,
    cross_line_ordering,
    line_records,
    list_records,
    strata,
    training_calls,
)
from src.experiments.sl.conditional import KEYS
from src.experiments.sl.representation_audit_report import (
    AQUA,
    BLUE,
    GRID,
    INK,
    MUTED,
    ORANGE,
    markdown,
    styled,
)

log = logging.getLogger(__name__)

#: the score files of each input
INPUTS = {
    "matched": ("embedding",),
    "mean_input": ("embedding_mean_input",),
    "other_line": ("embedding_other_line", "embedding_other_line_2",
                   "embedding_other_line_3", "embedding_other_line_4"),
}  # fmt: skip
STRATA = ("all", "seen", "new_pair")
SIDES = ("train", "val", "test", "test_without_geneeffect")
VALUES = [*METRICS, MEAN_OF_FOUR]
TOP_K = 20
#: the names of the figures
SHOWN = {"seen": "Seen pairs", "new_pair": "New pairs", "matched": "matched line",
         "mean_input": "mean input", "other_line": "another line",
         "train": "Training lines", "val": "Validation", "test": "Test",
         "stage_one": "After stage one", "joint": "Selected joint state",
         "line": "line part", "interaction": "gene-by-line part",
         "all shared": "All shared weights", "gene_encoder": "Gene encoder",
         "cell_token": "Cell token", "encoder": "LoRA in the basal encoder",
         "cka": "CKA of V", "gene_part_cka": "CKA of the gene part",
         "subspace_overlap_top16": "Top-16 subspace overlap",
         "gene_part_subspace_overlap_top16": "Top-16 subspace overlap, gene part",
         "pair_cosine_spearman": "Rank agreement of the pair cosine"}  # fmt: skip
#: the modules of the gradient figures (a fusion has its layers in the table)
MODULES = ("all shared", "gene_encoder", "cell_token", "encoder")
#: the suffix of the row of an arm at its frozen state (``arms.<arm>.frozen_scores``)
FROZEN = "@frozen"
#: the key columns of each file of the diagnostics
DIAGNOSTICS = {
    "parts": ["state", "lines", "quantity", "part"],
    "pairs": ["state", "lines"],
    "between": ["from", "to", "lines", "metric"],
    "fusion": ["state", "lines", "quantity", "metric"],
    "gradients": ["state", "group"],
    "gradients_at_v": ["state", "loss", "metric"],
    "ablations": ["state", "zero"],
}
#: the stage-one metrics of the GeneEffect table
GENEEFFECT = ("rmse", "absolute_pearson", "residual_pearson", "within_gene_r2",
              "line_spearman")  # fmt: skip


def score_runs(config: Mapping[str, Any]) -> dict[str, str]:
    """The run folder template of each row of the SL tables: each arm, and the frozen
    state of an arm that has one."""
    out = {}
    for name, arm in config["arms"].items():
        out[name] = arm["scores"]
        if "frozen_scores" in arm:
            out[name + FROZEN] = arm["frozen_scores"]
    return out


def labels(config: Mapping[str, Any]) -> dict[str, str]:
    out = {}
    for name, arm in config["arms"].items():
        out[name] = arm["label"]
        out[name + FROZEN] = arm["label"] + ", frozen SL state"
    return out


def stratum_masks(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """The rows of each stratum of ``STRATA``, from the training rows alone; a
    training row is in ``all`` only."""
    training = rows[rows["split"] == "train"]
    held = (rows["split"] != "train").to_numpy()
    return {
        "all": np.ones(len(rows), dtype=bool),
        "seen": held & training_calls(training, rows)["seen"],
        "new_pair": held & (strata(training, rows) == "new_pair"),
    }


def line_metrics(rows: pd.DataFrame, score: np.ndarray, keep: np.ndarray) -> Any:
    """Each line's metrics of ``score`` on the rows ``keep`` that have a score."""
    keep = keep & np.isfinite(score)
    frame = rows.loc[keep, [*STUDY_KEYS, "label"]].assign(
        scorer="model", score=score[keep]
    )
    return line_records(list_records(frame, TOP_K)).reset_index()[
        ["split", "model_id", *VALUES]
    ]


def run_lines(task: tuple[str, int, str, str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Of one run (arm, seed, its folder, the rows file): each line's metrics by
    input and stratum, and the cross-line ordering of the matched input and of the
    first other-line input."""
    arm, seed, folder, rows_path = task
    rows = pd.read_parquet(rows_path)
    index = pd.MultiIndex.from_frame(rows[KEYS])
    masks = stratum_masks(rows)
    # the rows that every run scores: a validation-only run scores no test row
    held_out_of_test = (rows["split"] != "test").to_numpy()
    lines, ordering = [], []
    for name, files in INPUTS.items():
        for file in files:
            path = Path(folder) / "scores" / f"{file}.parquet"
            score = (
                pd.read_parquet(path).set_index(KEYS)["score"].reindex(index)
            ).to_numpy(np.float64)
            if file == "embedding" and not np.isfinite(score[held_out_of_test]).all():
                raise ValueError(f"{path} does not score every row of the benchmark")
            for stratum, mask in masks.items():
                key = {"arm": arm, "seed": seed, "input": name, "file": file}
                lines.append(
                    line_metrics(rows, score, mask).assign(**key, stratum=stratum)
                )
                if file not in ("embedding", "embedding_other_line"):
                    continue
                seen = mask & np.isfinite(score)
                order = cross_line_ordering(rows[seen], score[seen], 1, seed)
                ordering += [
                    {"arm": arm, "seed": seed, "input": name, "stratum": stratum,
                     "split": split, "ordering": entry["value"],
                     "examples": entry["examples"], "pairs": entry["pairs"]}
                    for split, entry in order.items()
                ]  # fmt: skip
    return pd.concat(lines, ignore_index=True), pd.DataFrame(ordering)


def by_line(lines: pd.DataFrame, without: set[str]) -> pd.DataFrame:
    """Each line's mean over the seeds and the files of an input, with the side
    ``test_without_geneeffect`` beside ``test``."""
    key = ["arm", "input", "stratum", "split", "model_id"]
    mean = lines.groupby(key, as_index=False)[VALUES].mean()
    second = mean[(mean["split"] == "test") & mean["model_id"].isin(without)]
    return pd.concat(
        [mean, second.assign(split="test_without_geneeffect")], ignore_index=True
    ).rename(columns={"split": "side"})


def sl_table(per_line: pd.DataFrame) -> pd.DataFrame:
    key = ["arm", "input", "stratum", "side"]
    return per_line.groupby(key, as_index=False).agg(
        lines=(MEAN_OF_FOUR, "count"), **{v: (v, "mean") for v in VALUES}
    )


def contrasts(per_line: pd.DataFrame, config: Mapping[str, Any]) -> pd.DataFrame:
    """Paired differences of the four-metric mean with line bootstrap intervals: an
    arm less the reference and less its parent (each input, each stratum), and in
    each arm the matched input less each other input."""
    spec = {k: int(v) for k, v in config["bootstrap"].items()}
    wide = per_line.pivot(
        index="model_id", columns=["arm", "input", "stratum", "side"],
        values=MEAN_OF_FOUR,
    )  # fmt: skip
    pairs = []
    for name in wide.columns.get_level_values("arm").unique():
        arm = config["arms"][name.removesuffix(FROZEN)]
        controls = {config["reference"], arm["parent"]} - {None, name}
        if name.endswith(FROZEN):
            controls = {name.removesuffix(FROZEN)}
        for stratum in STRATA:
            pairs += [
                ((name, kind, stratum), (control, kind, stratum))
                for control in sorted(controls)
                for kind in INPUTS
            ]
            pairs += [
                ((name, "matched", stratum), (name, other, stratum))
                for other in ("mean_input", "other_line")
            ]
    out = []
    for first, second in pairs:
        for side in SIDES:
            if (*first, side) not in wide or (*second, side) not in wide:
                continue
            values = (wide[(*first, side)] - wide[(*second, side)]).dropna().to_numpy()
            low, high = line_mean_interval(values, **spec)
            out.append({
                "arm": first[0], "input": first[1], "stratum": first[2],
                "minus_arm": second[0], "minus_input": second[1], "side": side,
                "lines": len(values),
                "difference": float(values.mean()) if len(values) else np.nan,
                "low": low, "high": high,
            })  # fmt: skip
    return pd.DataFrame(out)


def run_records(
    config: Mapping[str, Any], runs: Mapping[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """From each run's ``metrics.json``: the phases of stage two (the validation
    metrics of the best epoch of each), the GeneEffect numbers (the least early-stop
    loss of stage one and the stage-one metrics of the selected state), and each
    epoch of a frozen replay against the frozen phase of its arm's run."""
    root = Path(config["runs"])
    phases, effect, replay = [], [], []
    for name, template in runs.items():
        for seed in config["seeds"]:
            path = root / template.format(seed=seed) / "metrics.json"
            metrics = json.loads(path.read_text(encoding="utf-8"))
            key = {"arm": name, "seed": seed}
            for phase in metrics["phases"]:
                best = max(phase["history"], key=lambda e: e["val_auprc_corrected"])
                phases.append(key | {
                    "phase": phase["phase"],
                    "geneeffect_weight": phase["geneeffect_weight"],
                    "epochs": len(phase["history"]), "best_epoch": best["epoch"],
                    "chosen": phase is metrics["phases"][metrics["chosen_phase"]],
                    **{f"val_{m}": best[f"val_{m}"] for m in METRICS},
                    "val_four_metric_mean": best["val_four_metric_mean"],
                    "minutes": phase.get("seconds", np.nan) / 60,
                })  # fmt: skip
            stop = [e["stop_loss"] for e in metrics["stage_one_history"]]
            for side, values in metrics["stage_one"].items():
                effect.append(key | {
                    "side": side, "stage_one_stop_loss": min(stop),
                    "stage_one_epochs": len(stop) - 1,
                    **{m: values.get(m) for m in ("lines", *GENEEFFECT)},
                })  # fmt: skip
            if name.endswith(FROZEN):
                source = config["arms"][name.removesuffix(FROZEN)]["scores"]
                first = json.loads(
                    (root / source.format(seed=seed) / "metrics.json").read_text()
                )
                was, now = (m["phases"][0]["history"] for m in (first, metrics))
                for old, new in zip(was, now):
                    replay.append(key | {
                        "epoch": old["epoch"],
                        **{f"recorded_{m}": old[f"val_{m}"] for m in METRICS},
                        **{f"replayed_{m}": new[f"val_{m}"] for m in METRICS},
                        "largest_difference": max(
                            abs(old[f"val_{m}"] - new[f"val_{m}"]) for m in METRICS
                        ),
                        "train_loss_difference": abs(
                            old["train_loss"] - new["train_loss"]
                        ),
                        "epochs_recorded": len(was), "epochs_replayed": len(now),
                    })  # fmt: skip
    return pd.DataFrame(phases), pd.DataFrame(effect), pd.DataFrame(replay)


def diagnostics(config: Mapping[str, Any], out: Path) -> dict[str, pd.DataFrame]:
    """Each file of the diagnostics over the arms: the mean, the least and the most
    over the seeds of each value; and ``missing``, the states without a file."""
    tables: dict[str, list[pd.DataFrame]] = {name: [] for name in DIAGNOSTICS}
    missing = []
    for name in config["arms"]:
        for seed in config["seeds"]:
            folder = out / f"{name}_seed{seed}"
            if not (folder / "record.json").exists():
                missing.append({"arm": name, "seed": seed, "state": "every state",
                                "file": "no diagnostics run"})  # fmt: skip
                continue
            record = json.loads((folder / "record.json").read_text())
            missing += [{"arm": name, "seed": seed, "state": state, "file": file}
                        for state, file in record["missing"].items()]  # fmt: skip
            for table in DIAGNOSTICS:
                path = folder / f"{table}.csv"
                if path.stat().st_size > 2:
                    tables[table].append(pd.read_csv(path).assign(arm=name, seed=seed))
    result = {
        "missing": pd.DataFrame(missing, columns=["arm", "seed", "state", "file"])
    }
    for table, parts in tables.items():
        if not parts:
            continue
        frame = pd.concat(parts, ignore_index=True)
        keys = ["arm", *DIAGNOSTICS[table]]
        values = [c for c in frame.columns if c not in (*keys, "seed")
                  and pd.api.types.is_numeric_dtype(frame[c])]  # fmt: skip
        long = frame.melt([*keys, "seed"], values, "measure", "one").dropna(
            subset=["one"]
        )
        result[table] = long.groupby([*keys, "measure"], as_index=False, sort=False)[
            "one"
        ].agg(mean="mean", least="min", most="max", seeds="count")
    return result


# ----------------------------------------------------------------------- report


def wide(
    table: pd.DataFrame, index: Sequence[str], column: str, value: str = "mean"
) -> pd.DataFrame:
    return table.pivot_table(
        index=list(index), columns=column, values=value, sort=False
    ).reset_index()


def named(table: pd.DataFrame, names: Mapping[str, str]) -> pd.DataFrame:
    return table.assign(arm=table["arm"].map(names)).rename(columns={"arm": "model"})


def sections(
    tables: Mapping[str, pd.DataFrame], config: Mapping[str, Any]
) -> list[tuple[str, pd.DataFrame]]:
    """The tables of ``report.md``, each with its caption."""
    names = labels(config)
    order = {name: k for k, name in enumerate(names)}
    sl, out = tables["sl"], []

    def arms(table: pd.DataFrame) -> pd.DataFrame:
        table = table.sort_values("arm", key=lambda s: s.map(order), kind="stable")
        return named(table, names)

    main = sl[(sl["input"] == "matched") & (sl["stratum"] == "all")]
    out.append((
        "SL ranking, benchmark_v2, split of 2026-12-13: the mean of the four metrics "
        "on validation (17 lines), all test lines (20) and the test lines without "
        "measured GeneEffect (3), mean of seeds 0-2 (higher is better).",
        arms(wide(main[main["side"] != "train"], ["arm"], "side", MEAN_OF_FOUR)),
    ))  # fmt: skip
    for side in ("test", "test_without_geneeffect"):
        out.append((
            f"SL ranking on {side}: normalized AUPRC, AUROC, recall and NDCG in the "
            "top 10%, mean of seeds 0-2 (higher is better).",
            arms(main.loc[main["side"] == side, ["arm", "lines", *METRICS]]),
        ))  # fmt: skip
    gaps = tables["sl_contrasts"]
    between = gaps[(gaps["arm"] != gaps["minus_arm"]) & (gaps["stratum"] == "all")
                   & gaps["side"].isin(["val", "test"])]  # fmt: skip
    between = arms(between).assign(minus_arm=between["minus_arm"].map(names))
    out.append((
        "Paired differences of the four-metric mean between models on one input "
        "(all pairs), with 95% line bootstrap intervals.",
        between[["model", "minus_arm", "input", "side", "lines", "difference", "low",
                 "high"]],
    ))  # fmt: skip
    out.append((
        "The four-metric mean on the training, validation and test lines (matched "
        "input, all pairs): the fit of the training rows against held-out lines.",
        arms(wide(main, ["arm"], "side", MEAN_OF_FOUR)),
    ))  # fmt: skip
    held = sl[sl["side"].isin(["val", "test"])]
    out.append((
        "The four-metric mean by input and by stratum of pairs (seen: the same study "
        "labelled the pair in a training line; new_pair: it did not).",
        arms(wide(
            held.assign(cell=held["side"] + ", " + held["stratum"]),
            ["arm", "input"], "cell", MEAN_OF_FOUR,
        )),
    ))  # fmt: skip
    inputs = gaps[(gaps["arm"] == gaps["minus_arm"]) & (gaps["stratum"] == "all")]
    out.append((
        "The matched input less another input of the same model (four-metric mean, "
        "all pairs), with 95% line bootstrap intervals.",
        arms(inputs)[["model", "minus_input", "side", "lines", "difference", "low",
                      "high"]],
    ))  # fmt: skip
    out.append(
        (
            "Cross-line ordering: the share of (line with the SL call, line without "
            "it) "
            "examples of one pair that the score orders right; 0.5 is no information. "
            "Mean of seeds 0-2.",
            arms(tables["cross_line"]),
        )
    )
    out.append(
        (
            "The phases of stage two: the validation metrics of the best epoch of each "
            "phase, mean of seeds 0-2.",
            arms(tables["phases_mean"]),
        )
    )
    out.append(
        (
            "GeneEffect: the least early-stop loss of stage one (MSE, standardized) "
            "and "
            "the stage-one metrics of the selected state, mean of seeds 0-2.",
            arms(tables["geneeffect_mean"]),
        )
    )
    if len(tables["replay"]):
        out.append((
            "The frozen replay against the recorded frozen phase: the largest "
            "absolute difference of a validation metric over the epochs.",
            tables["replay"].groupby(["arm", "seed"], as_index=False).agg(
                epochs_recorded=("epochs_recorded", "first"),
                epochs_replayed=("epochs_replayed", "first"),
                largest_difference=("largest_difference", "max"),
                train_loss_difference=("train_loss_difference", "max"),
            ),
        ))  # fmt: skip
    out.append(("States without a file.", tables["missing"]))
    for name in DIAGNOSTICS:
        if name in tables:
            out.append((
                f"Diagnostics, {name}: mean over the seeds (least and most beside it).",
                arms(tables[name]),
            ))  # fmt: skip
    return out


def write_figures(
    tables: Mapping[str, pd.DataFrame], lines: pd.DataFrame,
    config: Mapping[str, Any], out: Path,
) -> None:  # fmt: skip
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    names = labels(config)
    arms = [a for a in names if a in set(tables["sl"]["arm"])]

    def save(figure: Any, name: str) -> None:
        figure.savefig(figures / name, format="svg", bbox_inches="tight")
        plt.close(figure)

    def dots(axis: Any, values: Mapping[str, pd.Series], colors: Sequence[str]):
        """One row for each arm; a dot for each seed and a bar at their mean."""
        for k, (series, table) in enumerate(values.items()):
            for i, arm in enumerate(arms):
                if arm not in table.index:
                    continue
                y = i + (k - (len(values) - 1) / 2) * 0.25
                seeds = np.atleast_1d(table.loc[arm].to_numpy())
                axis.scatter(seeds, [y] * len(seeds), s=14, color=colors[k],
                             alpha=0.6, linewidths=0,
                             label=series if i == 0 else None)  # fmt: skip
                axis.plot([seeds.mean()] * 2, [y - 0.1, y + 0.1], color=colors[k], lw=2)
        axis.set_yticks(range(len(arms)), [names[a] for a in arms], color=INK,
                        fontsize=8)  # fmt: skip
        axis.invert_yaxis()
        axis.legend(fontsize=8, frameon=False, loc="lower left",
                    bbox_to_anchor=(0, 1.08), ncols=3)  # fmt: skip

    # SL by arm: each seed's mean over the lines
    main = lines[(lines["input"] == "matched") & (lines["stratum"] == "all")
                 & (lines["file"] == "embedding")]  # fmt: skip
    seeds = main.groupby(["split", "arm", "seed"])[MEAN_OF_FOUR].mean()
    figure, axis = plt.subplots(figsize=(8, 0.5 * len(arms) + 1.2))
    dots(axis, {"Training lines": seeds["train"], "Validation": seeds["val"],
                "Test": seeds.get("test", seeds["val"].iloc[:0])},
         (MUTED, BLUE, ORANGE))  # fmt: skip
    styled(axis, "SL ranking by model", "Mean of the four metrics (higher is better)")
    save(figure, "sl.svg")

    # the validation normalized AUPRC of each epoch of the whole-model phase
    histories = tables["histories"]
    if len(histories):
        shown = [a for a in arms if a in set(histories["arm"])]
        count = len(config["seeds"])
        figure, axes = plt.subplots(1, count, sharey=True, figsize=(4 * count, 3.2))
        palette = (BLUE, ORANGE, AQUA, MUTED, "#9b59b6", "#c0392b", INK)
        for axis, seed in zip(np.atleast_1d(axes), config["seeds"]):
            for k, arm in enumerate(shown):
                part = histories[
                    (histories["arm"] == arm) & (histories["seed"] == seed)
                ]
                color = palette[k % len(palette)]
                axis.plot(part["epoch"], part["val_auprc_corrected"], lw=1.4,
                          color=color, label=names[arm])  # fmt: skip
            styled(axis, f"Seed {seed}", "Epoch of joint training (200 steps)")
            axis.grid(axis="y", color=GRID, linewidth=0.8)
        np.atleast_1d(axes)[0].set_ylabel("Validation normalized AUPRC", fontsize=9,
                                          color=MUTED)  # fmt: skip
        np.atleast_1d(axes)[0].legend(fontsize=7, frameon=False, loc="lower left",
                                      bbox_to_anchor=(0, 1.12))  # fmt: skip
        save(figure, "joint_training.svg")

    def measure(name: str, **where: Any) -> pd.DataFrame:
        table = tables[name]
        for column, value in where.items():
            table = table[table[column] == value]
        return table

    def rows(table: pd.DataFrame, column: str, title: str, x: str, file: str,
             order: Sequence[str] | None = None) -> None:  # fmt: skip
        """Horizontal bars: one row for each arm, one bar for each value of
        ``column``, with the range over the seeds."""
        series = order or list(dict.fromkeys(table[column]))
        shown = [a for a in arms if a in set(table["arm"])]
        if not shown or not series:
            return
        figure, axis = plt.subplots(
            figsize=(8, (0.22 * len(series) + 0.3) * len(shown) + 1)
        )
        palette = (BLUE, ORANGE, AQUA, MUTED, "#9b59b6", "#c0392b", INK, "#8d6e63")
        height = 0.8 / len(series)
        for k, one in enumerate(series):
            part = table[table[column] == one].set_index("arm")
            for i, arm in enumerate(shown):
                if arm not in part.index:
                    continue
                y = i + (k - (len(series) - 1) / 2) * height
                r = part.loc[arm]
                axis.barh(y, r["mean"], height=height * 0.9,
                          color=palette[k % len(palette)],
                          label=one if arm == part.index[0] else None)  # fmt: skip
                axis.plot([r["least"], r["most"]], [y, y], color=INK, lw=0.8)
                axis.annotate(f"{r['mean']:.3g}", (max(r["most"], 0), y),
                              xytext=(3, 0), textcoords="offset points", va="center",
                              fontsize=7, color=INK)  # fmt: skip
        axis.set_yticks(range(len(shown)), [names[a] for a in shown], color=INK,
                        fontsize=8)  # fmt: skip
        axis.invert_yaxis()
        axis.axvline(0, color=MUTED, lw=0.6)
        handles, texts = axis.get_legend_handles_labels()
        unique = dict(zip(texts, handles))
        axis.legend(unique.values(), unique.keys(), fontsize=7, frameon=False,
                    loc="lower left", bbox_to_anchor=(0, 1.08), ncols=3)  # fmt: skip
        styled(axis, title, x)
        save(figure, file)

    if "gradients" in tables:
        joint = measure("gradients", state="joint")
        joint = joint[joint["group"].isin(MODULES)]
        joint = joint.assign(group=joint["group"].map(SHOWN))
        modules = [SHOWN[m] for m in MODULES]
        rows(joint[joint["measure"] == "cosine_of_means"], "group",
             "SL and GeneEffect gradients at the selected joint state",
             "Cosine of the two mean gradients of 32 steps (line: seeds)",
             "gradient_cosine.svg", modules)  # fmt: skip
        rows(joint[joint["measure"] == "norm_ratio"], "group",
             "GeneEffect gradient norm over SL gradient norm",
             "Ratio at weight 1 (below 1: the SL loss sets the update)",
             "gradient_norm_ratio.svg", modules)  # fmt: skip
    if "parts" in tables:
        parts = measure("parts", quantity="V", lines="train", measure="variance_share")
        parts = parts[parts["part"].isin(["line", "interaction"])
                      & parts["state"].isin(["stage_one", "joint"])]  # fmt: skip
        cell = parts["state"].map(SHOWN) + ", " + parts["part"].map(SHOWN)
        rows(parts.assign(cell=cell), "cell",
             "Share of the variance of V that changes with the line",
             "Variance share (training lines)", "line_share.svg")  # fmt: skip
    if "between" in tables:
        drift = measure("between", lines="train", to="joint")
        keep = ["cka", "gene_part_cka", "subspace_overlap_top16",
                "gene_part_subspace_overlap_top16", "pair_cosine_spearman"]  # fmt: skip
        drift = drift[drift["metric"].isin(keep)]
        drift = drift.assign(metric=drift["metric"].map(SHOWN))
        names_of = [SHOWN[k] for k in keep]
        rows(drift, "metric", "V after joint training against V after stage one",
             "Agreement (1: no change)", "drift.svg", names_of)  # fmt: skip
    if "fusion" in tables:
        fusion = measure("fusion", state="joint")
        fusion = fusion.assign(cell=fusion["quantity"] + ", " + fusion["lines"])
        for metric, title, x in (
            ("term_over_u", "Size of each fusion term against the gene vector u",
             "Norm of the term over the norm of u"),
            ("line_share", "Share of each fusion term that changes with the line",
             "Variance share between lines"),
            ("distance_from_training_mean",
             "Distance of a line's fusion term from the mean of the training lines",
             "Relative distance (mean over the lines)"),
        ):  # fmt: skip
            rows(fusion[fusion["metric"] == metric], "cell", title, x,
                 f"fusion_{metric}.svg")  # fmt: skip
    if "ablations" in tables:
        zero = measure("ablations", state="joint", measure=MEAN_OF_FOUR)
        rows(
            zero,
            "zero",
            "Validation SL with one fusion layer set to zero",
            "Mean of the four metrics, selected joint state",
            "ablations.svg",
        )
    cross = tables["cross_line"]
    cross = cross[(cross["input"] == "matched") & (cross["stratum"] == "all")]
    cross = cross.rename(columns={"ordering": "mean", "ordering_least": "least",
                                  "ordering_most": "most"})  # fmt: skip
    cross = cross.assign(split=cross["split"].map(SHOWN))
    rows(cross, "split", "Cross-line ordering of pairs with different labels",
         "Share ordered right (0.5: no information)", "cross_line.svg",
         [SHOWN[k] for k in ("train", "val", "test")])  # fmt: skip
    sl = tables["sl"]
    for side in ("val", "test"):
        part = sl[(sl["side"] == side) & (sl["stratum"] != "all")]
        cell = part["stratum"].map(SHOWN) + ", " + part["input"].map(SHOWN)
        part = part.assign(cell=cell,
                           mean=part[MEAN_OF_FOUR], least=part[MEAN_OF_FOUR],
                           most=part[MEAN_OF_FOUR])  # fmt: skip
        rows(part, "cell", f"SL on seen and new pairs by input, {side}",
             "Mean of the four metrics", f"strata_{side}.svg")  # fmt: skip


def run(config: Mapping[str, Any], run_id: str, workers: int) -> Path:
    base = Path(config["output_root"]) / "arm_diagnostics" / run_id
    out = base / "report"
    (out / "tables").mkdir(parents=True, exist_ok=True)
    root = Path(config["runs"])
    rows_path = next(base.glob("*_seed*/rows.parquet"))
    tasks, splits, runs = [], set(), {}
    for name, template in score_runs(config).items():
        folders = [root / template.format(seed=seed) for seed in config["seeds"]]
        done = [(f / "scores" / "embedding.parquet").exists() for f in folders]
        if not all(done):
            # a row of the tables is the mean of every seed, or it is not there
            if any(done):
                log.warning("%s: not every seed has scores; left out", name)
            continue
        runs[name] = template
        for seed, folder in zip(config["seeds"], folders):
            tasks.append((name, seed, str(folder), str(rows_path)))
            metrics = json.loads((folder / "metrics.json").read_text())
            splits.add(metrics["provenance"]["split_sha256"])
    if len(splits) > 1:
        raise ValueError(f"the runs are of more than one split: {sorted(splits)}")
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(run_lines, tasks))
    lines = pd.concat([r[0] for r in results], ignore_index=True)
    ordering = pd.concat([r[1] for r in results], ignore_index=True)
    split = pd.read_csv(Path(config["split"]).with_suffix(".csv"), dtype=str)
    without = set(split.loc[split["group"] == "without_geneeffect", "model_id"])
    per_line = by_line(lines, without)
    phases, effect, replay = run_records(config, runs)
    histories = []
    for name, template in runs.items():
        for seed in config["seeds"]:
            path = root / template.format(seed=seed) / "metrics.json"
            if name.endswith(FROZEN):
                continue
            for phase in json.loads(path.read_text())["phases"][1:]:
                histories += [
                    {"arm": name, "seed": seed, "epoch": e["epoch"],
                     "val_auprc_corrected": e["val_auprc_corrected"],
                     "val_four_metric_mean": e["val_four_metric_mean"],
                     "train_loss": e["train_loss"]}
                    for e in phase["history"]
                ]  # fmt: skip
    numeric = [c for c in phases.columns if c.startswith("val_")]
    tables = {
        "sl": sl_table(per_line),
        "sl_contrasts": contrasts(per_line, config),
        "cross_line": ordering.groupby(
            ["arm", "input", "stratum", "split"], as_index=False
        ).agg(ordering=("ordering", "mean"), ordering_least=("ordering", "min"),
              ordering_most=("ordering", "max"), examples=("examples", "mean"),
              pairs=("pairs", "mean")),
        "phases": phases,
        "phases_mean": phases.groupby(
            ["arm", "phase", "geneeffect_weight"], as_index=False, dropna=False
        )[[*numeric, "epochs", "best_epoch", "minutes"]].mean(),
        "geneeffect": effect,
        "geneeffect_mean": effect.groupby(["arm", "side"], as_index=False)[
            ["stage_one_stop_loss", "stage_one_epochs", *GENEEFFECT]
        ].mean(),
        "replay": replay,
        "histories": pd.DataFrame(
            histories, columns=["arm", "seed", "epoch", "val_auprc_corrected",
                                "val_four_metric_mean", "train_loss"]
        ),
        **diagnostics(config, base),
    }  # fmt: skip
    write_parquet(out / "tables" / "sl_lines.parquet", lines)
    for name, table in tables.items():
        table.to_csv(out / "tables" / f"{name}.csv", index=False)
    text = ["# Diagnostics of the representation arms", ""]
    for k, (caption, table) in enumerate(sections(tables, config), start=1):
        text += [f"Table {k}. {caption}", "", markdown(table), ""]
    write_text(out / "report.md", "\n".join(text))
    write_figures(tables, lines, config, out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    out = run(load_config(args.config), args.run_id, args.workers)
    print(f"arm diagnostics report: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
