"""Build the multi-study SL benchmark's labels (docs/data/sl-benchmark-methods.md): run
the reader (the ``reader`` column) of every ready row of
configs/benchmarks/sl_label_rules.csv, map each list's line to its reviewed ModelID (a
line without one to its ``line_id`` in configs/benchmarks/sl_line_identities.csv) and
each gene to its 26Q1 GeneEffect symbol, and write one row per (list, gene pair) with
its rule's ``condition`` (``genetic``, ``treatment``, ``gain`` or ``group``).
Constructs of one pair in one list are merged: SL when any is, negative only when every
one is called negative. An anchor that is not a gene (``drug:<name>``) keeps its name.
The rows of a ``SUPPLEMENTS`` study drop a pair that another study labels in the same
line. Sides come later, from the SL split."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from src.data.builders.build_sl_screen_benchmark import geneeffect_namer, symbol_mapper
from src.data.builders.sl_study_readers import COLUMNS, READERS
from src.data.depmap import (
    LINE_IDENTITIES,
    depmap_symbol,
    identity_spellings,
    read_line_identities,
)
from src.data.io import write_json, write_parquet

LINE = re.compile(r"^(?P<line>.*?)\s*\[(?P<model_id>ACH-\d{6})\]$")
#: Genome-scale maps that add pairs to a line and never a second label of a pair that
#: another study labels there (SL protocol §23): the HAP1 map of Billmann 2026.
SUPPLEMENTS = frozenset({"Billmann2026"})


def line_map(rules: pd.DataFrame) -> dict[tuple[str, str], str]:
    """(study_id, line as the file spells it) -> ModelID, from the rules' ``lines``."""
    out = {}
    for study, field in zip(rules["study_id"], rules["lines"]):
        for entry in filter(None, (part.strip() for part in str(field).split(";"))):
            match = LINE.match(entry)
            if match:
                out[(study, match["line"])] = match["model_id"]
    return out


def merge_constructs(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (list, gene_a, gene_b)."""
    keys = ["list_id", "gene_a", "gene_b"]
    # Only repeated pairs need construct aggregation. Keep the original row order.
    repeated = rows.duplicated(keys, keep=False)
    single = rows.loc[~repeated].assign(n_constructs=1)
    if not repeated.any():
        return single.reset_index(drop=True)
    grouped = rows.loc[repeated].groupby(keys, sort=False)
    label = grouped["label"].agg(
        lambda x: 1 if (x == 1).any() else (0 if x.notna().all() else pd.NA)
    )
    first = grouped.first()
    merged = first.assign(
        screen_gene_a=grouped["screen_gene_a"].agg(lambda x: "|".join(sorted(set(x)))),
        screen_gene_b=grouped["screen_gene_b"].agg(lambda x: "|".join(sorted(set(x)))),
        score=grouped["score"].mean(),
        fdr=grouped["fdr"].min(),
        label=label.astype("Int8"),
        unlabelled_reason=grouped["unlabelled_reason"].agg(
            lambda x: "; ".join(sorted(set(filter(None, x))))
        ),
        n_constructs=grouped.size(),
    )
    merged.loc[merged["label"].notna(), "unlabelled_reason"] = ""
    merged = merged.reset_index()
    merged.index = rows.loc[repeated].drop_duplicates(keys).index
    return pd.concat([single, merged]).sort_index().reset_index(drop=True)


def drop_supplement_pairs(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """``rows`` without the rows of a ``SUPPLEMENTS`` study whose line and unordered
    pair another study labels (any label, also none), and the dropped rows by study."""
    a, b = rows["gene_a"], rows["gene_b"]
    keys = pd.MultiIndex.from_arrays(
        [rows["model_id"], a.where(a < b, b), b.where(a < b, a)]
    )
    extra = rows["study_id"].isin(SUPPLEMENTS).to_numpy()
    drop = extra & keys.isin(keys[~extra].unique())
    dropped = rows.loc[drop, "study_id"].value_counts().to_dict()
    return rows[~drop].reset_index(drop=True), {k: int(v) for k, v in dropped.items()}


def build(
    rules_path: Path,
    raw: Path,
    gene_effect: Path,
    hgnc_path: Path,
    out: Path,
    identities: Path = LINE_IDENTITIES,
) -> dict:
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    rules = pd.read_csv(rules_path, dtype=str, keep_default_na=False)
    ready = rules[rules["status"] == "ready"]
    missing = sorted(set(ready["reader"]) - set(READERS))
    if missing:
        raise KeyError(f"ready rules without a reader: {missing}")
    columns = pd.read_csv(gene_effect, nrows=0).columns[1:]
    geneeffect = {depmap_symbol(c): c.rsplit("(", 1)[1][:-1] for c in columns}
    hgnc = pd.read_csv(hgnc_path, sep="\t", dtype=str)
    name = geneeffect_namer(symbol_mapper(hgnc), geneeffect)
    lines = line_map(ready)
    spellings = identity_spellings(read_line_identities(identities))
    both = sorted(set(lines) & set(spellings))
    if both:
        raise ValueError(f"spellings with a ModelID and a line_id: {both}")
    lines |= spellings
    frames, studies = [], {}
    for reader, design, condition in zip(
        ready["reader"], ready["design"], ready["condition"]
    ):
        frame = READERS[reader](raw)
        if tuple(frame.columns) != COLUMNS:
            raise ValueError(f"{reader} returned columns {list(frame.columns)}")
        frames.append(frame.assign(design=design, condition=condition))
    rows = pd.concat(frames, ignore_index=True)
    keys = list(zip(rows["study_id"], rows["line"]))
    unused = sorted(set(spellings) - set(keys))
    if unused:
        raise ValueError(f"identity spellings no reader returns: {unused}")
    rows["model_id"] = [lines.get(key, "") for key in keys]
    rows["screen_gene_a"], rows["screen_gene_b"] = rows["gene_a"], rows["gene_b"]
    neb = rows["study_id"].eq("Nebenfuehr2026")
    if neb.any():
        mapping = pd.read_csv(
            rules_path.with_name("sl_nebenfuehr_genes.csv"), dtype=str
        )
        source = raw / "sl_studies/raw/Nebenfuehr2026/NIHMS2142944-supplement-2.xlsx"
        targets = pd.read_excel(source, usecols=["gene"])["gene"]
        if not mapping.source.isin(targets).all() or not mapping.entrez.is_unique:
            raise ValueError("Nebenfuehr: inconsistent source targets or human IDs")
        # Match the one-to-one MGI class to the human records in both releases.
        verified = mapping.merge(
            hgnc,
            left_on=["human", "entrez"],
            right_on=["symbol", "entrez_id"],
            validate="1:1",
        )
        verified = verified[
            verified.human.str.upper().map(geneeffect).eq(verified.entrez)
        ]
        human = verified.set_index("source", verify_integrity=True).human.str.upper()
        for gene in ("gene_a", "gene_b"):
            mapped = rows.loc[neb, gene].map(human)
            missing = mapped[mapped.isna()].index
            rows.loc[missing, "label"] = pd.NA
            rows.loc[missing, "unlabelled_reason"] = "unresolved human symbol"
            rows.loc[neb, gene] = mapped.fillna(rows.loc[neb, gene])
    # A composite anchor identifies one experimental background and one label.
    for gene in ("gene_a", "gene_b"):
        names = {
            g: ";".join(name(s.strip()) for s in g.split(";"))
            for g in rows[gene].unique()
        }
        rows.loc[~neb, gene] = rows.loc[~neb, gene].map(names)
    pair = rows["design"] == "combinatorial"
    swap = pair & (rows["gene_a"] > rows["gene_b"])
    rows.loc[swap, ["gene_a", "gene_b"]] = rows.loc[
        swap, ["gene_b", "gene_a"]
    ].to_numpy()
    rows.loc[swap, ["screen_gene_a", "screen_gene_b"]] = rows.loc[
        swap, ["screen_gene_b", "screen_gene_a"]
    ].to_numpy()
    self_pair = rows["gene_a"] == rows["gene_b"]
    for anchor in rows.loc[rows["design"] == "anchor", "gene_a"].unique():
        if ";" in anchor:
            self_pair |= rows["gene_a"].eq(anchor) & rows["gene_b"].isin(
                anchor.split(";")
            )
    rows = rows[~self_pair]
    rows, dropped = drop_supplement_pairs(merge_constructs(rows))
    lists = (
        rows.groupby(
            ["study_id", "design", "condition", "list_id", "line", "model_id"]
        )["label"]
        .agg(
            n_positive=lambda x: int((x == 1).sum()),
            n_negative=lambda x: int((x == 0).sum()),
            n_unlabelled=lambda x: int(x.isna().sum()),
        )
        .reset_index()
    )
    for study, group in lists.groupby("study_id"):
        studies[study] = {
            "lists": len(group),
            "lists_without_model_id": int((group["model_id"] == "").sum()),
            "positive": int(group["n_positive"].sum()),
            "negative": int(group["n_negative"].sum()),
            "unlabelled": int(group["n_unlabelled"].sum()),
        }
    out.mkdir(parents=True)
    write_parquet(out / "labels.parquet", rows)
    lists.to_csv(out / "lists.csv", index=False)
    manifest = {
        "schema_version": "sl-study-benchmark-v1",
        "inputs": {"rules": str(rules_path), "gene_effect": str(gene_effect),
                   "hgnc": str(hgnc_path)},
        "rows": len(rows),
        "renamed_symbols": int(
            (rows["gene_a"] != rows["screen_gene_a"]).sum()
            + (rows["gene_b"] != rows["screen_gene_b"]).sum()
        ),
        "studies": studies,
        "supplement_rows_of_pairs_another_study_labels": dropped,
        "rules_not_ready": rules[rules["status"] != "ready"]
        .groupby("study_id")["status"]
        .agg(lambda x: "; ".join(sorted(set(x))))
        .to_dict(),
    }  # fmt: skip
    write_json(out / "manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--gene-effect", type=Path, required=True)
    parser.add_argument("--hgnc", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = build(args.rules, args.raw, args.gene_effect, args.hgnc, args.out)
    print(f"{args.out}: {manifest['rows']} rows, {len(manifest['studies'])} studies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
