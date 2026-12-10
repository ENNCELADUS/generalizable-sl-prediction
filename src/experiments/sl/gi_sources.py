"""The ``sources`` step of the GI pretraining (``gi_pretrain``): every GI reader of
``src.data.builders.gi_sources`` on one gene axis, one mapper and one fixed gene
holdout, written to ``<paths.out>/gi_sources/``:

- ``S1.parquet``: HAP1 (Billmann 2026), Diehl2021 and the single-line training
  studies of the benchmark (pairs sorted: the static encoder is symmetric);
- ``S2a.parquet``, ``S2b.parquet``: the yeast maps through human orthologs;
- ``S3.parquet``: the curated experimental rows and their background pairs;
- ``S4_keys.parquet``, ``S4_residuals.npy``: the K-562 Perturb-seq residuals;
- ``C1.parquet``: the multi-line training studies (benchmark orientation, with
  ``list_id`` and ``combinatorial``); ``C2.parquet``: the multi-line extra studies;
- ``manifest.json``: ``base_payload`` (no seed), the holdout genes, the 80 training
  lines and every reader's provenance and counts.

The ``s1_tables`` step (``s1_tables``; GI-definition design
``docs/specs/2026-12-10-sl-gi-definition-design.md`` §5.3, local) adds two tables of
Head S1 beside a written ``S1.parquet``: ``S1_no_hap1.parquet`` (no HAP1 row) and
``S1_called.parquet`` (the HAP1 rows with the target 0 where the study calls no GI),
with their counts in ``s1_tables.json``.

The ``labels`` step (``billmann_labels``; the same design, §5.7) writes a label table
beside the benchmark's, ``<benchmark folder>_billmann/labels.parquet``: the benchmark's
rows, then the HAP1 screens of Billmann 2026 as one more training study."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.builders.build_sl_screen_benchmark import (
    geneeffect_namer,
    symbol_mapper,
)
from src.data.builders.gi_sources.billmann2026 import STUDY as HAP1_STUDY
from src.data.builders.gi_sources.billmann2026 import MODEL_ID as HAP1
from src.data.builders.gi_sources.billmann2026 import label_rows, read_billmann
from src.data.builders.gi_sources.biogrid_synleth import read_curated
from src.data.builders.gi_sources.comb_perturbseq import K562, read_comb_perturbseq
from src.data.builders.gi_sources.common import (
    canonical_pairs,
    gene_holdout,
    guard_lines,
)
from src.data.builders.gi_sources.extra_human import read_extra_human
from src.data.builders.gi_sources.train_continuous import train_continuous
from src.data.builders.gi_sources.yeast_orthologs import read_yeast
from src.data.depmap import depmap_symbol
from src.data.io import write_json, write_npy, write_parquet
from src.experiments.sl.gi_pretrain import base_payload, read_manifest, write_manifest

#: The fixed gene holdout of Heads S1 and S2 is one set for every seed.
HOLDOUT_SEED = 0
#: The background sampling of Head S3 is one draw for every seed.
CURATED_SEED = 0


def gene_axis(gene_effect: Path) -> list[str]:
    """The GeneEffect symbols (stage one's gene axis): the genes a GI row may name."""
    return sorted(
        depmap_symbol(c) for c in pd.read_csv(gene_effect, nrows=0).columns[1:]
    )


def stage_one_axis(reporters: Path) -> list[str]:
    """The prepared stage-one gene axis (the 17,787 genes of the gene sources), as
    ``pair_relations`` and the node tables read it: a GI row off it has no relations."""
    with np.load(reporters, allow_pickle=False) as stored:
        return stored["genes"].astype(str).tolist()


def human_mapper(hgnc: Path, genes: list[str]) -> Callable[[str], str]:
    """A published human symbol to its GeneEffect symbol (as the SL benchmark)."""
    table = pd.read_csv(
        hgnc, sep="\t", usecols=["symbol", "prev_symbol", "alias_symbol"], dtype=str
    )
    return geneeffect_namer(symbol_mapper(table), genes)


def rule_pmids(rules: Path, studies: Path) -> set[str]:
    """The PMIDs of the studies behind the SL labels (Head S3 drops their rows)."""
    used = set(pd.read_csv(rules, dtype=str)["study_id"])
    table = pd.read_csv(studies, dtype=str, keep_default_na=False)
    pmids = table.loc[table["study_id"].isin(used), "pmid"]
    return {p.strip() for p in pmids if p.strip()}


def _plain(value: Any) -> Any:
    """``value`` in plain JSON types (numpy values become numbers and lists)."""
    return json.loads(
        json.dumps(
            value, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
        )
    )


def _write(root: Path, name: str, table: pd.DataFrame) -> dict[str, Any]:
    """Write one table without its ``attrs``; return the attrs and the row count for
    the manifest."""
    record = {"rows": len(table), **_plain(table.attrs)}
    bare = table.copy()
    bare.attrs = {}
    write_parquet(root / f"{name}.parquet", bare)
    return record


def build(config: Mapping[str, Any]) -> None:
    """Read every GI source and write ``<paths.out>/gi_sources/``."""
    paths = config["paths"]
    split, models = Path(config["split"]), Path(paths["model"])
    identities = Path(config["identities"])
    genes = stage_one_axis(Path(paths["reporters"]))
    mapper = human_mapper(Path(paths["hgnc"]), gene_axis(Path(paths["gene_effect"])))
    holdout = gene_holdout(genes, config["train"]["gene_holdout_share"], HOLDOUT_SEED)
    root = Path(paths["out"]) / "gi_sources"
    root.mkdir(parents=True, exist_ok=True)

    c1, s1_train, report = train_continuous(
        pd.read_parquet(config["labels"]),
        split,
        models,
        identities,
        pd.read_csv(paths["rules"]),
    )
    # the benchmark's rule (pair_relations): gene B on the axis, gene A too when
    # the pair is combinatorial
    on_axis = c1["gene_b"].isin(genes) & (
        ~c1["combinatorial"] | c1["gene_a"].isin(genes)
    )
    c1 = c1[on_axis].reset_index(drop=True)
    c1.attrs = {"dropped_off_axis": int((~on_axis).sum())}
    hap1 = read_billmann(
        Path(paths["billmann"]), mapper, genes, holdout, split, models, identities
    )
    s1_extra, c2 = read_extra_human(
        Path(paths["slkb"]),
        mapper,
        genes,
        holdout,
        split,
        models,
        identities,
        report["training_lines"],
    )
    # the single-line benchmark rows keep the anchor orientation; Head S1 is symmetric
    s1_train = canonical_pairs(s1_train, lambda s: s, genes)
    s1 = pd.concat([t for t in (hap1, s1_extra, s1_train) if len(t)], ignore_index=True)
    s1.attrs = {
        "Billmann2026": hap1.attrs,
        "extra_human": s1_extra.attrs,
        "train_single_line": s1_train.attrs,
    }
    yeast = {
        species: read_yeast(
            Path(paths[f"sga_{name}"]),
            [Path(paths["orthologs_human"]), Path(paths[f"orthologs_{name}"])],
            species,
            Path(paths["hgnc"]),
            mapper,
            genes,
            holdout,
        )
        for species, name in (("S2a", "cerevisiae"), ("S2b", "pombe"))
    }
    curated = read_curated(
        Path(paths["biogrid"]),
        Path(paths["synlethdb"]),
        rule_pmids(Path(paths["rules"]), Path(paths["studies"])),
        mapper,
        genes,
        split,
        models,
        identities,
        CURATED_SEED,
    )
    guard_lines([K562], split, models, identities)
    s4_keys, s4_residuals = read_comb_perturbseq(
        Path(paths["norman"]), mapper, genes, K562
    )

    tables = {"S1": s1, **yeast, "S3": curated, "C1": c1, "C2": c2}
    records = {name: _write(root, name, table) for name, table in tables.items()}
    records["S4"] = _write(root, "S4_keys", s4_keys)
    write_npy(root / "S4_residuals.npy", np.asarray(s4_residuals, dtype=np.float32))
    write_manifest(
        root,
        {
            **base_payload(config, None),
            "genes": len(genes),
            "holdout_seed": HOLDOUT_SEED,
            "holdout_genes": sorted(holdout),
            "training_lines": report["training_lines"],
            "train_continuous": _plain(report),
            "tables": records,
        },
    )


def s1_tables(config: Mapping[str, Any]) -> None:
    """Write ``S1_no_hap1.parquet`` and ``S1_called.parquet`` beside the ``S1.parquet``
    of the ``sources`` step (same genes, mapper and holdout genes)."""
    paths = config["paths"]
    root = Path(paths["out"]) / "gi_sources"
    manifest = read_manifest(root, base_payload(config, None))
    s1 = pd.read_parquet(root / "S1.parquet")
    is_hap1 = (s1["study"] == HAP1_STUDY).to_numpy()
    called = read_billmann(
        Path(paths["billmann"]),
        human_mapper(Path(paths["hgnc"]), gene_axis(Path(paths["gene_effect"]))),
        stage_one_axis(Path(paths["reporters"])),
        frozenset(manifest["holdout_genes"]),
        Path(config["split"]),
        Path(paths["model"]),
        Path(config["identities"]),
        called=True,
    )
    pair = ["gene_a", "gene_b"]
    # the same pairs, in the same order, as the HAP1 rows that S1.parquet holds
    if not called[pair].equals(s1.loc[is_hap1, pair].reset_index(drop=True)):
        raise ValueError(f"{root}: the HAP1 pairs differ from those of S1.parquet")
    rest = s1[~is_hap1]
    tables = {
        "S1_no_hap1": rest.reset_index(drop=True),
        "S1_called": pd.concat([called, rest], ignore_index=True),
    }
    tables["S1_called"].attrs = {HAP1_STUDY: called.attrs}
    records = {}
    for name, table in tables.items():
        by_study = table.groupby("study").size().to_dict()
        records[name] = _write(root, name, table) | {"rows_by_study": _plain(by_study)}
    # the split of these tables: the static step refuses another (gi_static)
    write_json(root / "s1_tables.json", base_payload(config, None) | records)


def _pair_keys(table: pd.DataFrame) -> pd.MultiIndex:
    a, b = table["gene_a"], table["gene_b"]
    return pd.MultiIndex.from_arrays([a.where(a < b, b), b.where(a < b, a)])


def billmann_labels(config: Mapping[str, Any]) -> Path:
    """Write ``<benchmark folder>_billmann/labels.parquet`` and ``manifest.json``: the
    rows of ``config["labels"]`` without a change, then the HAP1 screens of Billmann
    2026 (``label_rows``) without the pairs that the benchmark labels in HAP1."""
    paths = config["paths"]
    source = Path(config["labels"])
    labels = pd.read_parquet(source)
    rows = label_rows(
        Path(paths["billmann"]),
        human_mapper(Path(paths["hgnc"]), gene_axis(Path(paths["gene_effect"]))),
        Path(config["split"]),
        Path(paths["model"]),
        Path(config["identities"]),
    )
    if list(rows.columns) != list(labels.columns):
        raise ValueError(f"{source}: its columns are not those of the HAP1 rows")
    held = _pair_keys(labels[labels["model_id"] == HAP1]).unique()
    new = rows[~_pair_keys(rows).isin(held)].astype(labels.dtypes.to_dict())
    out = source.parent.with_name(source.parent.name + "_billmann")
    write_parquet(out / "labels.parquet", pd.concat([labels, new], ignore_index=True))
    standard = (rows["score"] < -0.3) & (rows["fdr"] < 0.1)
    write_json(
        out / "manifest.json",
        base_payload(config, None)
        | {
            "benchmark": str(source),
            "benchmark_rows": len(labels),
            "screens": int(rows["list_id"].nunique()),
            "screen_rows": len(rows),
            "screen_rows_sl": int(rows["label"].sum()),
            # the same rule from the two matrices, beside the study's sheet of calls
            "screen_rows_below_the_standard_rule": int(standard.sum()),
            "rows_of_pairs_the_benchmark_labels_in_hap1": len(rows) - len(new),
            "new_rows": len(new),
            "new_rows_sl": int(new["label"].sum()),
        },
    )
    return out
