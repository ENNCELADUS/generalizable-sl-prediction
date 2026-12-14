"""The figures and tables of a CM-MIS budget search (``cm_mis_search``) beside its
baseline run: ``<study>/report/figures/*.svg`` and ``report.json``. It reads the
study's journal, each trial's ``metrics.json`` and ``telemetry/``, and the baseline's
``metrics.json``; it trains nothing and reads no test row (the trials are
validation-only, and of the baseline only validation numbers are read)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
from optuna.trial import TrialState  # noqa: E402

from src.data.io import write_json  # noqa: E402
from src.experiments.sl.benchmark_baselines import METRICS  # noqa: E402
from src.experiments.sl.cm_mis_search import (  # noqa: E402
    PARAMS,
    STUDY,
    JournalFileBackend,
    JournalStorage,
)

plt.rcParams.update({"svg.fonttype": "none", "font.size": 9, "figure.dpi": 100})


def read_jsonl(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame()
    return pd.DataFrame([json.loads(line) for line in path.open()])


def four(record: dict[str, float]) -> float:
    return float(np.mean([record[m] for m in METRICS]))


def epochs(metrics: dict[str, Any]) -> pd.DataFrame:
    rows = []
    offset = 0
    for phase in metrics["phases"]:
        for entry in phase["history"]:
            rows.append({"phase": phase["phase"], "epoch": offset + entry["epoch"],
                         "train_loss": entry["train_loss"],
                         **{m: entry[f"val_{m}"] for m in METRICS}})  # fmt: skip
        offset += len(phase["history"])
    frame = pd.DataFrame(rows)
    frame["four"] = frame[list(METRICS)].mean(axis=1)
    return frame


def save(fig: plt.Figure, out: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{name}.svg")
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path, help="outputs/sl/cm_mis_search/<stem>")
    parser.add_argument("--baseline", type=Path, required=True,
                        help="the baseline run directory")  # fmt: skip
    parser.add_argument("--runs", type=Path, default=Path("outputs/sl/embedding"))
    parser.add_argument("--extra", type=Path, nargs="*", default=[],
                        help="other finished runs for the baseline table")  # fmt: skip
    args = parser.parse_args(argv)
    root, out = args.study, args.study / "report"
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    study = optuna.load_study(
        study_name=STUDY,
        storage=JournalStorage(JournalFileBackend(str(root / "journal.log"))),
    )
    done = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    trials = {}
    for t in done:
        record = json.loads((root / "trials" / f"trial{t.number:02d}.json").read_text())
        run = args.runs / record["run"]
        metrics = json.loads((run / "metrics.json").read_text())
        trials[t.number] = {"record": record, "metrics": metrics, "run": run}
    base = json.loads((args.baseline / "metrics.json").read_text())

    # ---------------------------------------------------------------- leaderboard
    board = []
    for n, item in trials.items():
        r, m = item["record"], item["metrics"]
        board.append({
            "trial": n, **{k: int(r["params"][k]) for k in PARAMS},
            "b_cov": 256 - int(r["params"]["b_mac"]),
            "value": r["value"], **{f"val_{k}": r["val"][k] for k in METRICS},
            "chosen_phase": m["phases"][r["chosen_phase"]]["phase"],
            "steps": r["steps"], "minutes": r["seconds"] / 60,
            "train_minutes": r["phase_seconds"] / 60,
            "peak_gib": r["peak_memory_gib"],
            "passes_exactly_once": r["passes_exactly_once"],
            "coverage_passes": r.get("coverage_passes"),
            "preset": "fixed_params" in study.trials[n].system_attrs,
            "stage_one_digest": r["stage_one_digest"],
        })  # fmt: skip
    board.sort(key=lambda x: (-x["value"], x["trial"]))
    base_val = base["sl"]["val"]
    baseline = {
        "value": float(np.mean([
            np.mean([row[k] for k in METRICS]) for row in base["sl_lines"]
        ])),
        **{f"val_{k}": base_val[k] for k in METRICS},
        "steps": sum(p["steps"] for p in base["phases"]),
        "minutes": base["resources"]["seconds"] / 60,
        "train_minutes": sum(p["seconds"] for p in base["phases"]) / 60,
        "peak_gib": base["resources"]["peak_memory_gib"],
        "chosen_phase": base["phases"][base["chosen_phase"]]["phase"],
    }  # fmt: skip

    extra = {}
    for run in args.extra:
        m = json.loads((run / "metrics.json").read_text())
        extra[run.name] = {
            "value": float(np.mean([four(r) for r in m["sl_lines"]])),
            **{f"val_{k}": m["sl"]["val"][k] for k in METRICS},
            "steps": sum(p["steps"] for p in m["phases"]),
            "train_minutes": sum(p["seconds"] for p in m["phases"]) / 60,
            "minutes": m["resources"]["seconds"] / 60,
            "peak_gib": m["resources"]["peak_memory_gib"],
            "chosen_phase": m["phases"][m["chosen_phase"]]["phase"],
        }  # fmt: skip

    # ---------------------------------------------------------------- curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    best = [b["trial"] for b in board[:3]]
    for n, item in trials.items():
        e = epochs(item["metrics"])
        style = {"lw": 1.6, "label": f"trial {n}"} if n in best else {
            "lw": 0.6, "color": "0.75"}  # fmt: skip
        axes[0].plot(e["epoch"], e["auprc_corrected"], **style)
        axes[1].plot(e["epoch"], e["train_loss"], **style)
    e = epochs(base)
    axes[0].plot(e["epoch"], e["auprc_corrected"], "k--", lw=1.4,
                 label="evidence-weighted BCE (default)")  # fmt: skip
    axes[0].set(xlabel="epoch of 200 steps (frozen, then whole model)",
                ylabel="validation normalized AUPRC")  # fmt: skip
    axes[1].set(xlabel="epoch of 200 steps", ylabel="training loss",
                title="CM-MIS loss (pairwise) is not on the BCE scale")  # fmt: skip
    axes[0].legend(fontsize=7)
    save(fig, figures, "curves")

    # ---------------------------------------------------------------- optuna
    numbers = [t.number for t in done]
    values = [t.value for t in done]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.scatter(numbers, values, c="C0", s=18, label="trial")
    ax.plot(numbers, np.maximum.accumulate(values), "C1-", label="best so far")
    ax.axhline(baseline["value"], color="k", ls="--", lw=1,
               label="evidence-weighted BCE (default)")  # fmt: skip
    ax.axvline(7.5, color="0.6", ls=":", lw=1)
    ax.text(7.6, min(values), "TPE from here", fontsize=7, color="0.4")
    ax.set(xlabel="trial", ylabel="validation mean of four metrics")
    ax.legend(fontsize=7)
    save(fig, figures, "history")
    importance = {}
    try:
        importance = optuna.importance.get_param_importances(
            study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0)
        )
    except (RuntimeError, ValueError) as error:  # too few trials
        importance = {"error": str(error)}
    frame = pd.DataFrame(board)
    pairs = [("b_mac", "l_mac"), ("b_mac", "k_blk"), ("l_mac", "k_blk")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, (x, y) in zip(axes, pairs):
        jitter = np.random.default_rng(0).normal(0, 0.15, len(frame))
        dots = ax.scatter(frame[x], frame[y] + (jitter if y == "l_mac" else 0),
                          c=frame["value"], cmap="viridis", s=40)  # fmt: skip
        ax.set(xlabel=x, ylabel=y)
    fig.colorbar(dots, ax=axes, label="validation mean of four metrics")
    fig.savefig(figures / "interactions.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    for ax, name in zip(axes, PARAMS):
        ax.scatter(frame[name], frame["value"], s=18)
        ax.axhline(baseline["value"], color="k", ls="--", lw=1)
        ax.set(xlabel=name, ylabel="value")
    save(fig, figures, "marginals")

    # ---------------------------------------------------------------- sampling
    diag = []
    for n, item in trials.items():
        tel = item["run"] / "telemetry"
        for phase in ("frozen", "whole_model"):
            steps = read_jsonl(tel / f"cm_mis_{phase}.jsonl")
            lines = tel / f"cm_mis_{phase}_screens.json"
            screens = pd.DataFrame(json.loads(lines.read_text())) if lines.is_file() \
                else pd.DataFrame()  # fmt: skip
            summary = next(p["cm_mis"] for p in item["metrics"]["phases"]
                           if p["phase"] == ("frozen" if phase == "frozen"
                                             else "trained further"))  # fmt: skip
            if steps.empty:
                continue
            diag.append({
                "trial": n, "phase": phase,
                "ess_fraction": steps["ess_fraction"].mean(),
                "mis_weight_max": steps["mis_weight_max"].max(),
                "duplicate_fraction": steps["duplicate_fraction"].mean(),
                "lines": steps["lines"].mean(), "screens": steps["screens"].mean(),
                "negatives": steps["negatives"].mean(),
                "replay_share": (steps["replay_loss"] / (
                    steps["replay_loss"] + steps["coverage_loss"])).mean(),
                "cosine": steps["coverage_replay_cosine"].dropna().mean()
                if "coverage_replay_cosine" in steps else np.nan,
                "replay_screen_tv": summary["replay_screen_total_variation"],
                "replay_line_tv": summary["replay_line_total_variation"],
                "passes": len(summary["passes"]),
                "passes_exactly_once": summary["passes_exactly_once"],
                "negatives_seen_median": float(screens["negatives_seen_fraction"]
                                               .median()) if len(screens) else np.nan,
            })  # fmt: skip
    diag = pd.DataFrame(diag)
    if not diag.empty:
        whole = diag[diag["phase"] == "whole_model"].merge(
            frame[["trial", "value", "b_mac", "l_mac", "k_blk"]], on="trial"
        )
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.0))
        for ax, (col, label) in zip(axes, [
            ("ess_fraction", "mean ESS / slots"), ("cosine", "coverage-replay cosine"),
            ("negatives_seen_median", "median share of a screen's negatives seen"),
            ("replay_share", "replay share of the loss"),
        ]):  # fmt: skip
            ax.scatter(
                whole[col], whole["value"], c=whole["l_mac"], cmap="plasma", s=24
            )
            ax.set(xlabel=label, ylabel="value")
        save(fig, figures, "sampling")
    for n in best[:1]:
        tel = trials[n]["run"] / "telemetry"
        train = read_jsonl(tel / "train.jsonl")
        steps = read_jsonl(tel / "cm_mis_whole_model.jsonl")
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.0))
        for col in [c for c in train if c.startswith("grad_norm_")]:
            axes[0].plot(train["step"], train[col], lw=0.6, label=col[10:])
        axes[0].set(yscale="log", xlabel="step", ylabel="gradient norm",
                    title=f"trial {n}")  # fmt: skip
        axes[0].legend(fontsize=7)
        if not steps.empty:
            axes[1].plot(steps["step"], steps["mis_weight_max"], lw=0.6, label="max")
            axes[1].plot(steps["step"], steps["mis_weight_mean"], lw=0.6, label="mean")
            axes[1].set(xlabel="step", ylabel="MIS weight")
            axes[1].legend(fontsize=7)
            cos = steps.dropna(subset=["coverage_replay_cosine"])
            axes[2].plot(cos["step"], cos["coverage_replay_cosine"], "o-", ms=2, lw=0.6)
            axes[2].set(xlabel="step", ylabel="coverage-replay gradient cosine")
        save(fig, figures, "stability")

    # ---------------------------------------------------------------- cost
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    axes[0].scatter(frame["train_minutes"], frame["value"], s=20, label="trial")
    axes[0].scatter([baseline["train_minutes"]], [baseline["value"]], c="k",
                    marker="x", label="default")  # fmt: skip
    axes[0].set(xlabel="stage-two minutes", ylabel="value")
    axes[1].scatter(frame["steps"], frame["value"], s=20)
    axes[1].scatter([baseline["steps"]], [baseline["value"]], c="k", marker="x")
    axes[1].set(xlabel="stage-two optimizer steps", ylabel="value")
    axes[0].legend(fontsize=7)
    save(fig, figures, "cost")

    # ---------------------------------------------------------------- per line
    table = {"default": {r["model_id"]: four(r) for r in base["sl_lines"]}}
    for b in board:
        rows = trials[b["trial"]]["metrics"]["sl_lines"]
        table[f"trial {b['trial']}"] = {r["model_id"]: four(r) for r in rows}
    lines = pd.DataFrame(table)
    shown = lines[["default", *[f"trial {b['trial']}" for b in board[:5]]]]
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    gain = shown.sub(shown["default"], axis=0).drop(columns="default")
    image = ax.imshow(gain.to_numpy(), cmap="RdBu", vmin=-0.15, vmax=0.15)
    ax.set_yticks(range(len(gain)), gain.index, fontsize=7)
    ax.set_xticks(range(gain.shape[1]), gain.columns, rotation=30, fontsize=7)
    fig.colorbar(image, label="four-metric mean minus the default's, per line")
    save(fig, figures, "lines")
    write_json(out / "report.json", {
        "trials": board, "baseline": baseline, "importance": importance,
        "diagnostics": diag.to_dict(orient="records"),
        "lines": lines.to_dict(), "states": {s.name: len(study.get_trials(
            deepcopy=False, states=(s,))) for s in TrialState},
        "duplicates": sum("duplicate_of" in t.user_attrs for t in study.trials),
        "stage_one_digests": sorted({b["stage_one_digest"] for b in board}),
        "extra": extra,
    })  # fmt: skip
    print(out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
