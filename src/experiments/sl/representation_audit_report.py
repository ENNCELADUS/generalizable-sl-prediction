"""The tables, the figures and ``audit.md`` of a representation audit
(``src.experiments.sl.representation_audit``), from the files of its steps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.io import write_text
from src.experiments.sl.benchmark_baselines import MEAN_OF_FOUR
from src.experiments.sl.representation_audit import STATES, sl_summary

STATE = {"start": "Start", "stage_one": "Stage one", "stage_two": "Stage two"}
INPUT = {
    "V": "V",
    "sum": "Scalar readout z",
    "orthogonal": "V without the sum direction",
    "u": "Gene vector u",
    "static": "Static features",
    "context": "Context part V - u",
    "h": "Basal state h",
    "V_other_line": "V of another line",
    "V_other_gene": "V of another gene",
}
PROTOCOL = {"pairs": "Held pairs", "genes": "Held genes", "lines": "Held lines",
            "lines_mlp": "Held lines, MLP reader"}  # fmt: skip
#: the rows of the GeneEffect figure: (reader, input, cell) and its name
LINE_READERS = {
    ("sum", "V", "variable genes, early-stop lines"): "Sum readout (the model)",
    ("ridge", "V", "fit genes, early-stop lines"): "Ridge reader of V",
    ("mlp", "V", "fit genes, early-stop lines"): "MLP reader of V",
    ("mlp", "V_other_line", "fit genes, early-stop lines"):
        "MLP reader of V of another line",
    ("ridge over lines", "h", "variable genes, early-stop lines"):
        "Per-gene ridge over lines of the basal state h",
}  # fmt: skip
#: a legend above the plot, clear of the marks
ABOVE = {"loc": "lower left", "bbox_to_anchor": (0, 1.1)}
#: the first three categorical slots of the reference palette, and its text inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def markdown(table: pd.DataFrame, digits: int = 3) -> str:
    """A GitHub table of ``table``; a missing value is a dash."""

    def cell(value: Any) -> str:
        if isinstance(value, float):
            return "–" if pd.isna(value) else f"{value:.{digits}f}"
        return str(value)

    head = "| " + " | ".join(map(str, table.columns)) + " |"
    rule = "|" + "---|" * len(table.columns)
    body = ["| " + " | ".join(map(cell, row)) + " |" for row in table.to_numpy()]
    return "\n".join([head, rule, *body])


def by_state(table: pd.DataFrame, index: Sequence[str], value: str) -> pd.DataFrame:
    """``value`` with one column per state, in the order of ``STATES``."""
    wide = table.pivot_table(index=list(index), columns="state", values=value,
                             sort=False)  # fmt: skip
    wide = wide[[s for s in STATES if s in wide.columns]].rename(columns=STATE)
    return wide.reset_index()


def gradients(out: Path) -> pd.DataFrame:
    parts = [
        pd.read_csv(out / "states" / state / "gradients.csv").assign(state=state)
        for state in STATES
    ]
    return pd.concat(parts, ignore_index=True)


def sections(out: Path, sl: pd.DataFrame | None) -> list[tuple[str, pd.DataFrame]]:
    """The tables of ``audit.md``, each with its caption."""
    tables = out / "tables"
    parts = pd.read_csv(tables / "parts.csv")
    shares = pd.read_csv(tables / "variance_shares.csv").fillna({"state": ""})
    geometry = pd.read_csv(tables / "geometry.csv")
    grads = gradients(out)
    found = [
        (
            "Effective rank of each part of V over the stage-one lines (the "
            "exponential of the entropy of the eigenvalue shares; the width is the "
            "largest value).",
            by_state(parts, ["part"], "effective_rank"),
        ),
        (
            "Share of the variance of V in each two-way part.",
            by_state(
                parts.dropna(subset=["variance_share"]), ["part"], "variance_share"
            ),
        ),  # fmt: skip
        (
            "Share of each part that is in the sum direction (1/width for a part "
            "without a preferred direction).",
            by_state(parts, ["part"], "sum_share"),
        ),
        (
            "Gene, line and interaction shares of the variance of each quantity.",
            shares.assign(state=shares["state"].map(STATE).fillna("")),
        ),
        ("Coordinates and cosines of V.", by_state(geometry, ["metric"], "value")),
        (
            "Correlation of the scalar readout with measured GeneEffect by two-way "
            "part.",
            pd.read_csv(tables / "readout_parts.csv").replace({"state": STATE}),
        ),
        (
            "Change of V between states on the sampled genes.",
            pd.read_csv(tables / "between_states.csv").replace(STATE),
        ),
        (
            "Gradients: the share in the sum direction and the effective rank at "
            "each tensor, and the gradient norm of each parameter group.",
            by_state(grads, ["loss", "at", "metric"], "value"),
        ),
    ]
    if (tables / "geneeffect.csv").exists():
        effect = pd.read_csv(tables / "geneeffect.csv").replace({"input": INPUT})
        for value, title in (
            ("mse", "MSE on the training scale (lower is better)"),
            ("line_r", "mean per-gene correlation across lines on the variable genes "
                       "(higher is better)"),
            ("gene_mean_r", "correlation of the gene means (higher is better)"),
        ):  # fmt: skip
            for state in STATES:
                wide = effect[effect["state"] == state].pivot_table(
                    index=["reader", "input"], columns="cell", values=value, sort=False
                )
                found.append((f"GeneEffect readers, {STATE[state]}: {title}.",
                              wide.reset_index()))  # fmt: skip
    if (tables / "responses.csv").exists():
        response = pd.read_csv(tables / "responses.csv")
        if "r2" in response:
            response = response.dropna(subset=["r2"]).replace({"input": INPUT})
            for state in STATES:
                wide = response[response["state"] == state].pivot_table(
                    index=["reader", "input"],
                    columns="stratum",
                    values="r2",
                    sort=False,
                )
                wide["mean"] = wide.mean(axis=1)
                found.append((
                    f"Response readers, {STATE[state]}: out-of-fold R2 of the "
                    "response PCs, held genes (higher is better).",
                    wide.reset_index(),
                ))  # fmt: skip
    if sl is not None:
        named = sl.replace({"arm": INPUT, "state": STATE, "protocol": PROTOCOL})
        found.append((
            "SL readers on the training lines: mean over the lines of each metric "
            "(higher is better), and the paired gains of the four-metric mean over V "
            "and over the same input at the start state, each with its 95% line "
            "interval.",
            named,
        ))  # fmt: skip
    return found


def write_tables(config: Mapping[str, Any], out: Path) -> pd.DataFrame | None:
    """``tables/sl.csv`` and ``tables/gradients.csv``, then ``audit.md``."""
    sl = None
    if any((out / "sl").rglob("*.parquet")):
        sl = sl_summary(out, config["bootstrap"])
        sl.to_csv(out / "tables" / "sl.csv", index=False)
    gradients(out).to_csv(out / "tables" / "gradients.csv", index=False)
    text = ["# Representation audit of V(g, c)", ""]
    for number, (caption, table) in enumerate(sections(out, sl), start=1):
        text += [f"Table {number}. {caption}", "", markdown(table), ""]
    write_text(out / "audit.md", "\n".join(text))
    return sl


# ---------------------------------------------------------------------- figures


def styled(axis: Any, title: str, x: str) -> None:
    axis.set_title(title, loc="left", fontsize=10, color=INK)
    axis.set_xlabel(x, fontsize=9, color=MUTED)
    axis.tick_params(colors=MUTED, labelsize=8, length=0)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color(GRID)


def bars(axis: Any, table: pd.DataFrame, colors: Mapping[str, str]) -> None:
    """Horizontal bars of ``table`` (rows: categories; columns: series), each with
    its value at its end."""
    height = 0.8 / len(table.columns)
    for k, (name, values) in enumerate(table.items()):
        at = [
            i + (k - (len(table.columns) - 1) / 2) * height for i in range(len(table))
        ]
        axis.barh(at, values, height=height * 0.9, color=colors[name], label=name)
        for y, value in zip(at, values):
            if pd.notna(value):
                axis.annotate(f"{value:.3f}", (max(value, 0), y), xytext=(3, 0),
                              textcoords="offset points", va="center", fontsize=7,
                              color=INK)  # fmt: skip
    axis.set_yticks(range(len(table)), table.index, color=INK, fontsize=8)
    axis.invert_yaxis()


def write_figures(out: Path, sl: pd.DataFrame | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figures, tables = out / "figures", out / "tables"
    figures.mkdir(exist_ok=True)
    state_colors = dict(zip(STATE.values(), (BLUE, ORANGE, AQUA)))

    def save(figure: Any, name: str) -> None:
        figure.savefig(figures / name, format="svg", bbox_inches="tight")
        plt.close(figure)

    # how many directions hold the variance of each part
    spectrum = pd.read_csv(tables / "spectrum.csv")
    # the gene part has the curve of V: it is all of the variance but 1e-6 of it
    named = {"all": "V", "interaction": "Gene-by-line interaction part of V"}
    figure, axes = plt.subplots(1, len(STATES), figsize=(11, 3.2), sharey=True)
    for axis, state in zip(axes, STATES):
        for (part, label), color in zip(named.items(), (BLUE, ORANGE)):
            mine = spectrum[(spectrum["state"] == state) & (spectrum["part"] == part)]
            share = mine.sort_values("index")["share"].clip(lower=0).cumsum()
            axis.plot(range(1, len(share) + 1), share, color=color, linewidth=2,
                      label=label)  # fmt: skip
        axis.set_xscale("log")
        styled(axis, STATE[state], "Principal components")
    axes[0].set_ylabel("Cumulative share of variance", fontsize=9, color=MUTED)
    axes[0].legend(frameon=False, fontsize=8, ncols=2, **ABOVE)
    save(figure, "spectrum.svg")

    # where the variance is: genes, lines or their interaction
    shares = pd.read_csv(tables / "variance_shares.csv").fillna({"state": ""})
    label = (
        shares["state"].map(STATE).fillna("") + " " + shares["quantity"]
    ).str.strip()
    figure, axis = plt.subplots(figsize=(8, 0.34 * len(shares) + 1))
    left = pd.Series(0.0, index=shares.index)
    for part, color in zip(("gene", "line", "interaction"), (BLUE, ORANGE, AQUA)):
        axis.barh(label, shares[part], left=left, color=color, edgecolor="white",
                  linewidth=2, label=part.capitalize())  # fmt: skip
        left += shares[part]
    for y, value in enumerate(shares["interaction"]):
        axis.annotate(f"interaction {max(value, 0):.4f}", (1, y), xytext=(4, 0),
                      textcoords="offset points", va="center", fontsize=7,
                      color=INK)  # fmt: skip
    axis.invert_yaxis()
    styled(axis, "Two-way parts of the variance", "Share of variance")
    axis.tick_params(axis="y", colors=INK)
    axis.legend(frameon=False, fontsize=8, ncols=3, **ABOVE)
    save(figure, "variance_shares.svg")

    if (tables / "geneeffect.csv").exists():
        # what follows the lines: the model's readout, readers of all of V, and the
        # basal state before the adapter
        effect = pd.read_csv(tables / "geneeffect.csv").set_index(
            ["reader", "input", "cell"]
        )
        trained = [s for s in STATES[1:] if s in set(effect["state"])]
        wide = pd.DataFrame({
            STATE[state]: {
                label: effect.loc[effect["state"] == state, "line_r"].get(key)
                for key, label in LINE_READERS.items()
            }
            for state in trained
        })  # fmt: skip
        figure, axis = plt.subplots(figsize=(7.5, 0.5 * len(wide) + 1.4))
        bars(axis, wide, state_colors)
        styled(axis, "Per-gene correlation of GeneEffect across the early-stop lines",
               "Mean over the 2,000 most variable genes")  # fmt: skip
        axis.legend(frameon=False, fontsize=8, ncols=2, **ABOVE)
        save(figure, "geneeffect.svg")

    if sl is not None:
        protocols = [p for p in PROTOCOL if p in set(sl["protocol"])]
        wide = 4.2 * len(protocols)
        figure, axes = plt.subplots(1, len(protocols), figsize=(wide, 3.6),
                                    sharey=True, squeeze=False)  # fmt: skip
        for axis, protocol in zip(axes[0], protocols):
            mine = sl[sl["protocol"] == protocol]
            wide = mine.assign(
                arm=mine["arm"].map(INPUT), state=mine["state"].map(STATE)
            ).pivot_table(index="arm", columns="state", values=MEAN_OF_FOUR, sort=False)
            wide = wide.reindex([name for name in INPUT.values() if name in wide.index])
            bars(axis, wide[[s for s in STATE.values() if s in wide]], state_colors)
            styled(axis, PROTOCOL[protocol], "Four-metric mean, training lines")
        axes[0][0].legend(frameon=False, fontsize=8, ncols=3, **ABOVE)
        save(figure, "sl.svg")


def write_report(config: Mapping[str, Any], out: Path) -> None:
    write_figures(out, write_tables(config, out))
