"""The components table of the GI-definition design (§5.5): the single values F_A and
F_B and the double value F_AB of a screen, for the studies whose published tables hold
them, on the benchmark's labelled rows of the SL training lines.

A reader gives one row per (study line, unordered pair of published symbols). The
table joins these to the benchmark's rows by the study's line name and the screen
symbols (``line``, ``screen_gene_a``, ``screen_gene_b`` of the label table), so
``f_a`` is the value of the row's ``gene_a``. The benchmark files do not change, and a
row of a validation or test line, or of a patient sibling of one, is refused
(``guard_lines``).

Values, as each study publishes them (a more negative value is less fitness):

- ``Flister2025_hybrid`` (Table S5): Observed, Expected_A and Expected_B of each line;
  the study's score is their difference (Observed - Expected_A - Expected_B) as a z.
- ``EsmaeiliAnvar2024`` (Supplementary Data 7): the LFC of the pair rows and of the
  single-gene rows; the benchmark's score is their difference (dLFC).
- ``Ito2021`` (Supplementary Table 4): the LFC of a pair construct; a single value is
  the mean LFC of the gene's constructs with the AAVS1 control. The study's score is
  GEMINI, not a difference of these.
- ``Klingbeil2024`` (Table S2): the same for each domain construct, with the cutting
  control; a pair's values are the mean over its domain constructs. Score: GEMINI.
- ``Horlbeck2018`` (Table S4, K-562): the growth phenotype of each sgRNA pair, replicate
  average; a pair's value is the mean over its sgRNA pairs, a single value the mean
  over the gene's sgRNA pairs with a negative-control sgRNA. The study's GI score is
  the deviation from a quadratic fit of the single phenotypes of each sgRNA.

Not in this table: Diehl2021 (SLKB holds the double LFC only) and Billmann2026 (the
query gene of a screen has no single value: a screen holds the library gene's LFC in
the wild type and in the query knockout)."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.builders.build_sl_screen_benchmark import CONTROLS, RAW_FILES
from src.data.builders.gi_sources.common import guard_lines
from src.data.builders.sl_study_readers.combinatorial_slkb import S, _excel, _need
from src.data.extra_lines import load_bulk_lines
from src.data.splits import load_geneeffect_split

VALUES = ["f_a", "f_b", "f_ab"]
COLUMNS = ["study_id", "list_id", "model_id", "gene_a", "gene_b", *VALUES]
#: Horlbeck2018 only: the residual of each replicate, for the table's telemetry.
REPLICATES = ["residual_rep1", "residual_rep2"]


def unordered(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per (line, a, b) with ``a < b``: the mean of the value columns over the
    rows of the pair in either order (domain constructs, sgRNA pairs)."""
    swap = (frame["a"] > frame["b"]).to_numpy()
    out = frame.copy()
    out.loc[swap, ["a", "b"]] = frame.loc[swap, ["b", "a"]].to_numpy()
    out.loc[swap, ["f_a", "f_b"]] = frame.loc[swap, ["f_b", "f_a"]].to_numpy()
    out = out[out["a"] != out["b"]].dropna(subset=VALUES)
    return out.groupby(["line", "a", "b"], sort=True).mean().reset_index()


def _long(pairs: pd.DataFrame, single: pd.DataFrame, lines: list[str]) -> pd.DataFrame:
    """``pairs`` (columns ``key_a``, ``key_b``: the index of each side in ``single``;
    ``a``, ``b``: the symbols; one value column per line) and ``single`` (key x line)
    as long rows."""
    frames = [
        pd.DataFrame(
            {
                "line": line,
                "a": pairs["a"].astype(str).to_numpy(),
                "b": pairs["b"].astype(str).to_numpy(),
                "f_a": single[line].reindex(pairs["key_a"]).to_numpy(dtype=float),
                "f_b": single[line].reindex(pairs["key_b"]).to_numpy(dtype=float),
                "f_ab": pd.to_numeric(pairs[line], errors="coerce").to_numpy(),
            }
        )
        for line in lines
    ]
    return unordered(pd.concat(frames, ignore_index=True))


def read_flister_hybrid(raw: Path) -> pd.DataFrame:
    p = raw / S / "Flister2025_hybrid/1-s2.0-S2211124725012835-mmc6.xlsx"
    d = _excel(p, 0, 1)
    if d.shape[1] != 183 or list(d.columns[:3]) != ["Gene A", "Gene B", "Pair"]:
        raise ValueError("Flister2025 hybrid Table S5: unexpected layout")
    frames = []
    for i in range(3, 183, 9):
        names = [str(c) for c in d.columns[i : i + 6]]
        want = ["Gene_A_B", "Gene A", "Gene B", "Observed", "Expected_A", "Expected_B"]
        if any(not n.startswith(w) for n, w in zip(names, want)):
            raise ValueError(f"Flister2025 hybrid: block at column {i} is {names}")
        frames.append(
            pd.DataFrame(
                {
                    "line": names[0].replace("Gene_A_B", "").strip(" _()").strip(),
                    "a": d["Gene A"].astype(str),
                    "b": d["Gene B"].astype(str),
                    "f_a": d.iloc[:, i + 4].astype(float),
                    "f_b": d.iloc[:, i + 5].astype(float),
                    "f_ab": d.iloc[:, i + 3].astype(float),
                }
            )
        )
    return unordered(pd.concat(frames, ignore_index=True))


def read_esmaeili(raw: Path) -> pd.DataFrame:
    d = _excel(raw / S / "EsmaeiliAnvar2024/41467_2024_47795_MOESM10_ESM.xlsx", 0, 0)
    lines = ["k562_T8", "A549_T21", "MeljusoCP1905_T21", "A375CP1906_T21"]
    _need(d, ["Gene", *lines], "EsmaeiliAnvar2024 SD7")
    d = d.set_index(d["Gene"].astype(str))
    count = d.index.str.count("_")
    pairs = d[count == 1]
    genes = pairs.index.to_series().str.split("_", expand=True)
    a, b = genes[0].to_numpy(), genes[1].to_numpy()
    pairs = pairs.assign(a=a, b=b, key_a=a, key_b=b)
    return _long(pairs, d[count == 0], lines)


def _constructs(
    table: pd.DataFrame, sides: list[list[str]], control: str
) -> pd.DataFrame:
    """Pair constructs with the single value of each side: a side is the columns that
    name it (the gene, and its domain for Klingbeil); its single value is the mean
    over the constructs of the side with ``control`` on the other side."""
    lines = [c for c in table.columns if c not in sides[0] + sides[1]]
    values = table[lines].apply(pd.to_numeric, errors="coerce")
    key = [table[s].astype(str).agg(":".join, axis=1) for s in sides]
    gene = [table[s[0]].astype(str) for s in sides]
    # a gene of the library, not a control construct (CONTROLS of the benchmark)
    library = [~g.isin(CONTROLS) for g in gene]
    single = pd.concat(
        [
            values[library[i] & (gene[1 - i] == control)].set_axis(
                key[i][library[i] & (gene[1 - i] == control)]
            )
            for i in (0, 1)
        ]
    )
    single = single.groupby(level=0).mean()
    pairs = values[library[0] & library[1]].assign(
        a=gene[0], b=gene[1], key_a=key[0], key_b=key[1]
    )
    return _long(pairs, single, lines)


def read_ito(raw: Path) -> pd.DataFrame:
    path = raw / "sl_screens/raw" / RAW_FILES["ito"]
    table = pd.read_excel(path, sheet_name="Supplementary table 4", header=3)
    _need(table, ["gene 1", "gene 2"], "Ito2021 Table 4")
    return _constructs(table, [["gene 1"], ["gene 2"]], "AAVS1")


def read_klingbeil(raw: Path) -> pd.DataFrame:
    table = pd.read_excel(raw / "sl_screens/raw" / RAW_FILES["klingbeil_lfc"])
    sides = [["GENE 1", "domain_1"], ["GENE 2", "domain_2"]]
    _need(table, sides[0] + sides[1], "Klingbeil2024 Table S2")
    return _constructs(table, sides, "CUTTING_CONTROL")


def read_horlbeck(raw: Path) -> pd.DataFrame:
    path = raw / S / "Horlbeck2018/1-s2.0-S0092867418307359-mmc4.zip"
    with zipfile.ZipFile(path) as archive:
        data = archive.read("cell_10260_mmc4.txt")
    head = pd.read_csv(io.BytesIO(data), sep="\t", header=None, nrows=3)
    want = [("K562", "Replicate 1"), ("K562", "Replicate 2"), ("K562", "Replicate average")]  # fmt: skip
    found = [(head.iloc[0, i], head.iloc[2, i]) for i in (4, 5, 6)]
    if found != want:
        raise ValueError(f"Horlbeck2018 Table S4: columns 4 to 6 are {found}")
    table = pd.read_csv(
        io.BytesIO(data), sep="\t", header=None, skiprows=4, usecols=[0, 4, 5, 6],
        names=["name", "rep1", "rep2", "mean"],
    )  # fmt: skip
    guides = table["name"].str.split("++", expand=True, regex=False)
    if guides.shape[1] != 2:
        raise ValueError("Horlbeck2018 Table S4: a name is not sgRNA++sgRNA")
    a, b = (guides[i].str.split("_").str[0] for i in (0, 1))
    control = [a == "negative", b == "negative"]
    values = ["rep1", "rep2", "mean"]
    single = pd.concat(
        [
            table.loc[control[1] & ~control[0], values].set_axis(a[control[1] & ~control[0]]),
            table.loc[control[0] & ~control[1], values].set_axis(b[control[0] & ~control[1]]),
        ]
    )  # fmt: skip
    single = single.groupby(level=0).mean()
    pairs = table[~control[0] & ~control[1]].assign(a=a, b=b)
    pairs = pairs[pairs["a"] != pairs["b"]].copy()
    swap = (pairs["a"] > pairs["b"]).to_numpy()
    pairs.loc[swap, ["a", "b"]] = pairs.loc[swap, ["b", "a"]].to_numpy()
    out = pairs.groupby(["a", "b"], sort=True)[values].mean().reset_index()
    sa, sb = single.reindex(out["a"]), single.reindex(out["b"])
    out = out.assign(
        line="K562",
        f_a=sa["mean"].to_numpy(),
        f_b=sb["mean"].to_numpy(),
        f_ab=out["mean"],
        residual_rep1=out["rep1"] - sa["rep1"].to_numpy() - sb["rep1"].to_numpy(),
        residual_rep2=out["rep2"] - sa["rep2"].to_numpy() - sb["rep2"].to_numpy(),
    )
    return out[["line", "a", "b", *VALUES, *REPLICATES]].dropna(subset=VALUES)


#: What each study's own score is, beside the additive residual F_AB - F_A - F_B.
NULL_MODEL = {
    "Flister2025_hybrid": "additive: Observed - Expected_A - Expected_B, as a z",
    "EsmaeiliAnvar2024": "additive: pair LFC - LFC_A - LFC_B (dLFC)",
    "Ito2021": "GEMINI (a variational model of the guide pairs); higher is SL",
    "Klingbeil2024": "GEMINI of each domain construct; higher is SL",
    "Horlbeck2018": "deviation from a quadratic fit of the single phenotypes",
}
READERS = {
    "Flister2025_hybrid": read_flister_hybrid,
    "EsmaeiliAnvar2024": read_esmaeili,
    "Ito2021": read_ito,
    "Klingbeil2024": read_klingbeil,
    "Horlbeck2018": read_horlbeck,
}


def components(
    labels: pd.DataFrame,
    raw: Path,
    split_path: Path,
    models_path: Path,
    identities_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The components table (``COLUMNS``, and ``REPLICATES`` where a study has them)
    and a report for each study: its labelled genetic rows on the training lines and
    the rows with components."""
    split = load_geneeffect_split(split_path)
    bulk = load_bulk_lines(split_path, split)
    train = {*split.train, *bulk.labelled, *bulk.unlabelled}
    rows = labels[
        labels["label"].notna()
        & (labels["condition"] == "genetic")
        & labels["model_id"].isin(train)
        & labels["study_id"].isin(READERS)
    ]
    guard_lines(rows["model_id"].unique(), split_path, models_path, identities_path)
    keys = ["line", "screen_gene_a", "screen_gene_b"]
    frames, report = [], {}
    for study, reader in READERS.items():
        part = rows[rows["study_id"] == study]
        values = reader(raw)
        if values.duplicated(["line", "a", "b"]).any():
            raise ValueError(f"{study}: a pair repeats in a line")
        other = values.rename(columns={"a": "b", "b": "a", "f_a": "f_b", "f_b": "f_a"})
        both = pd.concat([values, other], ignore_index=True)
        both = both.rename(columns={"a": keys[1], "b": keys[2]})
        joined = part.merge(both, on=keys, how="inner", validate="one_to_one")
        frames.append(joined)
        report[study] = {
            "training_lines": int(part["model_id"].nunique()),
            "labelled_rows": len(part),
            "rows": len(joined),
            "lines": int(joined["model_id"].nunique()),
            "null_model": NULL_MODEL[study],
        }
    table = pd.concat(frames, ignore_index=True)
    if not np.isfinite(table[VALUES].to_numpy()).all():
        raise ValueError("a component value is not finite")
    return table, report
