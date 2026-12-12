"""One prepared collection of genetic Perturb-seq screens, from the sources on the H20.

Each dataset of ``configs/data/perturbseq_sources.json`` becomes two files under the
output root: ``cells/<dataset>.h5ad`` (the raw UMI counts of every deposited cell, CSR,
with one standard ``obs`` and ``var``) and ``pseudobulk/<dataset>.h5ad`` (one row per
cell line, condition and perturbation: summed counts, the mean log expression and its
difference from the controls of the same line and condition). ``perturbations.parquet``,
``datasets.csv`` and ``coverage.md`` summarise every built dataset. A source reader
(``perturbseq_readers``) gives the cells in chunks; this module standardises genes,
lines and targets and writes the files.

    S=configs/data/perturbseq_sources.json
    python -m src.data.builders.build_perturbseq --spec $S build [--dataset NAME ...]
    python -m src.data.builders.build_perturbseq --spec ... summary
    python -m src.data.builders.build_perturbseq --spec ... checksums
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from src.data.basal import require_raw_counts
from src.data.builders.build_sl_screen_benchmark import symbol_mapper
from src.data.builders.perturbseq_readers import CONTROL_PREFIX, MODALITY_SEP, READERS

_LOGGER = logging.getLogger(__name__)

#: Standard cell columns, in order; a reader's own columns follow, prefixed ``src_``.
CELL_COLUMNS = (
    "dataset",
    "cell_line",
    "depmap_model_id",
    "cellosaurus_id",
    "modality",
    "condition",
    "batch",
    "guides",
    "perturbation",
    "targets",
    "target_ensembl",
    "target_modality",
    "n_targets",
    "perturbation_class",
    "control_type",
    "guide_qc_pass",
    "n_umi",
)


def _strip_version(ensembl: str) -> str:
    return ensembl.split(".", 1)[0] if ensembl.startswith("ENSG") else ""


class Genes:
    """Current HGNC symbols and Ensembl gene IDs, from one HGNC complete-set table."""

    def __init__(self, hgnc: pd.DataFrame) -> None:
        self.current = symbol_mapper(hgnc)
        approved = hgnc.dropna(subset=["ensembl_gene_id"])
        self.ensembl_of = dict(
            zip(approved["symbol"].astype(str), approved["ensembl_gene_id"].astype(str))
        )
        self.symbol_of = dict(
            zip(approved["ensembl_gene_id"].astype(str), approved["symbol"].astype(str))
        )

    def var(self, source: pd.DataFrame) -> pd.DataFrame:
        """``var`` of a source gene table.

        Its columns are ``source_id``, ``source_symbol`` and ``source_ensembl``.
        """
        ensembl = [_strip_version(str(e)) for e in source["source_ensembl"].fillna("")]
        symbol = [
            self.symbol_of.get(e) or self.current(str(s))
            for e, s in zip(ensembl, source["source_symbol"])
        ]
        ensembl = [e or self.ensembl_of.get(s, "") for e, s in zip(ensembl, symbol)]
        var = pd.DataFrame(
            {
                "ensembl_id": ensembl,
                "symbol": symbol,
                "source_symbol": source["source_symbol"].astype(str).to_numpy(),
                "source_ensembl": source["source_ensembl"]
                .fillna("")
                .astype(str)
                .to_numpy(),
            },
            index=pd.Index(source["source_id"].astype(str), name="source_id"),
        )
        if not var.index.is_unique:
            raise ValueError("source gene ids must be unique")
        return var

    def targets(
        self, labels: Sequence[str]
    ) -> tuple[tuple[tuple[str, str], ...], str, int]:
        """``(targets, control_type, n_labels)`` of one cell's per-guide labels.

        A target is ``(symbol, modality)``; a label ``GENE@CRISPRa`` names its own
        modality, a plain ``GENE`` leaves it empty (the dataset's modality).
        """
        found = set()
        for label in labels:
            if label.startswith(CONTROL_PREFIX):
                continue
            gene, _, modality = label.partition(MODALITY_SEP)
            found.add((self.current(gene), modality))
        controls = sorted(
            {
                label[len(CONTROL_PREFIX) :]
                for label in labels
                if label.startswith(CONTROL_PREFIX)
            }
        )
        return tuple(sorted(found)), "|".join(controls), len(labels)


def perturbation_class(n_targets: int, n_labels: int) -> str:
    if n_labels == 0:
        return "unassigned"
    return {0: "control", 1: "single", 2: "double"}.get(n_targets, "multiple")


def standard_obs(
    dataset: str, spec: Mapping, source_obs: pd.DataFrame, genes: Genes
) -> pd.DataFrame:
    """Standard cell columns from a reader chunk (``line``, ``condition``, ``batch``,
    ``guides``, ``labels``, ``guide_qc_pass``, ``n_umi`` and ``src_*`` columns)."""
    lines = spec["cell_lines"]
    unknown = set(source_obs["line"]) - set(lines)
    if unknown:
        raise ValueError(f"{dataset}: cell lines not in the spec: {sorted(unknown)}")
    parsed = [genes.targets(labels) for labels in source_obs["labels"]]
    classes = [perturbation_class(len(t), n) for t, _, n in parsed]
    perturbation = [
        {"control": "control", "unassigned": ""}.get(
            k, "+".join(g + (f"({m})" if m else "") for g, m in t)
        )
        for (t, _, _), k in zip(parsed, classes)
    ]
    obs = pd.DataFrame(
        {
            "dataset": dataset,
            "cell_line": [lines[k]["name"] for k in source_obs["line"]],
            "depmap_model_id": [
                lines[k]["depmap_model_id"] for k in source_obs["line"]
            ],
            "cellosaurus_id": [lines[k]["cellosaurus_id"] for k in source_obs["line"]],
            "modality": spec["modality"],
            "condition": source_obs["condition"].astype(str).to_numpy(),
            "batch": source_obs["batch"].astype(str).to_numpy(),
            "guides": source_obs["guides"].astype(str).to_numpy(),
            "perturbation": perturbation,
            "targets": ["+".join(g for g, _ in t) for t, _, _ in parsed],
            "target_ensembl": [
                "+".join(genes.ensembl_of.get(g, "") for g, _ in t)
                for t, _, _ in parsed
            ],
            "target_modality": [
                "+".join(m or spec["modality"] for _, m in t) for t, _, _ in parsed
            ],
            "n_targets": np.array([len(t) for t, _, _ in parsed], dtype=np.int16),
            "perturbation_class": classes,
            "control_type": [c for _, c, _ in parsed],
            "guide_qc_pass": source_obs["guide_qc_pass"].astype(bool).to_numpy(),
            "n_umi": source_obs["n_umi"].astype(np.float64).to_numpy(),
        },
        index=pd.Index(source_obs.index.astype(str), name="barcode"),
    )
    if tuple(obs.columns) != CELL_COLUMNS:
        raise AssertionError("standard cell columns out of order")
    extra = [c for c in source_obs.columns if c.startswith("src_")]
    return pd.concat([obs, source_obs[extra].set_axis(obs.index)], axis=1)


class CsrWriter:
    """Rows appended to an on-disk CSR ``X`` of an h5ad (anndata 0.1.0 encoding)."""

    def __init__(self, path: Path, n_genes: int) -> None:
        self.file = h5py.File(path, "w")
        self.file.attrs.update(
            {"encoding-type": "anndata", "encoding-version": "0.1.0"}
        )
        group = self.file.create_group("X")
        group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0"})
        kwargs = {
            "maxshape": (None,),
            "chunks": (1 << 20,),
            "compression": "gzip",
            "compression_opts": 4,
        }
        self.data = group.create_dataset("data", (0,), dtype=np.float32, **kwargs)
        self.indices = group.create_dataset("indices", (0,), dtype=np.int32, **kwargs)
        self.indptr = [0]
        self.group, self.n_genes, self.n_rows = group, n_genes, 0

    def append(self, chunk: sparse.csr_matrix) -> None:
        start, nnz = self.data.shape[0], chunk.nnz
        self.data.resize((start + nnz,))
        self.indices.resize((start + nnz,))
        self.data[start:] = chunk.data.astype(np.float32)
        self.indices[start:] = chunk.indices.astype(np.int32)
        self.indptr.extend((chunk.indptr[1:].astype(np.int64) + start).tolist())
        self.n_rows += chunk.shape[0]

    def close(self, obs: pd.DataFrame, var: pd.DataFrame, uns: Mapping) -> None:
        self.group.create_dataset(
            "indptr", data=np.asarray(self.indptr, dtype=np.int64)
        )
        self.group.attrs["shape"] = np.array(
            [self.n_rows, self.n_genes], dtype=np.int64
        )
        ad.io.write_elem(self.file, "obs", obs)
        ad.io.write_elem(self.file, "var", var)
        for key in ("obsm", "varm", "obsp", "varp", "layers"):
            ad.io.write_elem(self.file, key, {})
        ad.io.write_elem(self.file, "uns", dict(uns))
        self.file.close()


class Pseudobulk:
    """Per-group sums of counts and of log expression.

    Log expression is ``normalize_total`` to ``target_sum``, then ``log1p``. The sums
    run over the assigned cells that pass the source's guide QC.
    """

    def __init__(self, n_genes: int, target_sum: float, by_guide: bool) -> None:
        self.n_genes, self.target_sum, self.by_guide = n_genes, target_sum, by_guide
        self.keys: dict[tuple, int] = {}
        self.meta: list[dict] = []
        self.counts: list[np.ndarray] = []
        self.logs: list[np.ndarray] = []

    def _rows(self, obs: pd.DataFrame) -> np.ndarray:
        control = (obs["perturbation_class"] == "control").to_numpy()
        perturbation = obs["perturbation"].astype(str).to_numpy()
        guide = np.where(
            ~control & self.by_guide, obs["guides"].astype(str).to_numpy(), ""
        )
        keys = list(zip(obs["cell_line"], obs["condition"], perturbation, guide))
        rows = np.empty(len(keys), dtype=np.int64)
        for i, key in enumerate(keys):
            row = self.keys.get(key)
            if row is None:
                row = self.keys[key] = len(self.meta)
                cell = obs.iloc[i]
                self.meta.append(
                    {
                        **{
                            c: cell[c]
                            for c in (
                                "dataset",
                                "cell_line",
                                "depmap_model_id",
                                "cellosaurus_id",
                                "modality",
                                "condition",
                            )
                        },
                        "perturbation": key[2],
                        "guide": key[3],
                        "targets": "" if control[i] else cell["targets"],
                        "target_ensembl": "" if control[i] else cell["target_ensembl"],
                        "target_modality": ""
                        if control[i]
                        else cell["target_modality"],
                        "n_targets": 0 if control[i] else int(cell["n_targets"]),
                        "perturbation_class": cell["perturbation_class"],
                        "n_cells": 0,
                        "umi_sum": 0.0,
                        "guide_set": set(),
                    }
                )
                self.counts.append(np.zeros(self.n_genes))
                self.logs.append(np.zeros(self.n_genes))
            rows[i] = row
        return rows

    def add(self, obs: pd.DataFrame, counts: sparse.csr_matrix) -> None:
        keep = np.flatnonzero(
            obs["guide_qc_pass"].to_numpy()
            & (obs["perturbation_class"] != "unassigned").to_numpy()
        )
        if not len(keep):
            return
        obs, sub = obs.iloc[keep], counts[keep]
        rows = self._rows(obs)
        totals = np.asarray(sub.sum(axis=1)).ravel()
        logs = sparse.diags(self.target_sum / np.maximum(totals, 1.0)) @ sub
        logs.data = np.log1p(logs.data)
        present, local = np.unique(rows, return_inverse=True)
        indicator = sparse.csr_matrix(
            (np.ones(len(rows)), (local, np.arange(len(rows)))),
            shape=(len(present), len(rows)),
        )
        summed, logged = (indicator @ sub).toarray(), (indicator @ logs).toarray()
        n_cells = np.bincount(local)
        umi = np.bincount(local, weights=totals)
        for j, row in enumerate(present):
            self.counts[row] += summed[j]
            self.logs[row] += logged[j]
            self.meta[row]["n_cells"] += int(n_cells[j])
            self.meta[row]["umi_sum"] += float(umi[j])
        for row, guides in zip(rows, obs["guides"].astype(str)):
            self.meta[row]["guide_set"].add(guides)

    def anndata(self, var: pd.DataFrame) -> ad.AnnData:
        obs = pd.DataFrame(self.meta)
        n = obs["n_cells"].to_numpy(dtype=np.float64)
        obs["n_guides"] = [len(s) for s in obs.pop("guide_set")]
        obs["mean_umi"] = obs.pop("umi_sum") / n
        mean_log = np.vstack(self.logs) / n[:, None]
        delta = np.full_like(mean_log, np.nan)
        groups = obs.groupby(["cell_line", "condition"], observed=True).groups
        for _, rows in groups.items():
            rows = np.asarray(rows)
            control = rows[obs.loc[rows, "perturbation"].to_numpy() == "control"]
            if len(control):
                delta[rows] = mean_log[rows] - mean_log[control[0]]
        obs["has_control"] = ~np.isnan(delta[:, 0])
        position = {s: i for i, s in enumerate(var["symbol"])}
        obs["target_delta"] = [
            float(np.mean([delta[r, position[g]] for g in t.split("+")]))
            if t and all(g in position for g in t.split("+"))
            else np.nan
            for r, t in enumerate(obs["targets"])
        ]
        obs.index = pd.Index(
            [
                f"{d}:{c}:{k}:{p}{':' + g if g else ''}"
                for d, c, k, p, g in zip(
                    obs["dataset"],
                    obs["cell_line"],
                    obs["condition"],
                    obs["perturbation"],
                    obs["guide"],
                )
            ],
            name="profile",
        )
        return ad.AnnData(
            X=mean_log.astype(np.float32),
            obs=obs,
            var=var,
            layers={
                "counts": np.vstack(self.counts).astype(np.float32),
                "delta": delta.astype(np.float32),
            },
        )


def _checked_lines(spec: Mapping, model: pd.DataFrame) -> None:
    """Every DepMap ModelID of the spec exists and has the spec's Cellosaurus ID."""
    rrid = dict(zip(model["ModelID"], model["RRID"]))
    for key, line in spec["cell_lines"].items():
        model_id = line["depmap_model_id"]
        if model_id and rrid.get(model_id) != line["cellosaurus_id"]:
            raise ValueError(
                f"{key}: DepMap {model_id} has RRID {rrid.get(model_id)}, "
                f"spec {line['cellosaurus_id']}"
            )


def build_dataset(
    name: str, spec: Mapping, config: Mapping, genes: Genes, root: Path, out: Path
) -> dict:
    reader = READERS[spec["reader"]]
    source_var, chunks = reader(spec, root)
    var = genes.var(source_var)
    (out / "cells").mkdir(parents=True, exist_ok=True)
    (out / "pseudobulk").mkdir(parents=True, exist_ok=True)
    cells_path, bulk_path = (
        out / "cells" / f"{name}.h5ad",
        out / "pseudobulk" / f"{name}.h5ad",
    )
    tmp = cells_path.with_suffix(".h5ad.tmp")
    writer = CsrWriter(tmp, len(var))
    bulk = Pseudobulk(
        len(var), float(config["target_sum"]), spec["pseudobulk_by"] == "guides"
    )
    parts, total = [], 0.0
    for source_obs, counts in chunks:
        counts = sparse.csr_matrix(counts, dtype=np.float32)
        if counts.shape != (len(source_obs), len(var)):
            raise ValueError(
                f"{name}: chunk shape {counts.shape} against "
                f"{len(source_obs)} cells, {len(var)} genes"
            )
        require_raw_counts(counts, name)
        obs = standard_obs(name, spec, source_obs, genes)
        writer.append(counts)
        bulk.add(obs, counts)
        parts.append(obs)
        total += float(counts.data.sum(dtype=np.float64))
        _LOGGER.info("%s: %d cells", name, writer.n_rows)
    obs = pd.concat(parts)
    obs.index = pd.Index([f"{name}:{b}" for b in obs.index], name="cell_id")
    if not obs.index.is_unique:
        raise ValueError(f"{name}: cell barcodes repeat")
    for column in obs.columns:
        if obs[column].dtype == object:
            obs[column] = obs[column].astype(str).astype("category")
    uns = {
        "dataset": name,
        "study": spec["study"],
        "accession": spec["accession"],
        "target_sum": config["target_sum"],
    }
    writer.close(obs, var, uns)
    pseudo = bulk.anndata(var)
    pseudo.uns.update(uns)
    included = (
        obs["guide_qc_pass"].to_numpy()
        & (obs["perturbation_class"] != "unassigned").to_numpy()
    )
    _verify(tmp, len(obs), total, pseudo, obs.loc[included, "n_umi"].sum())
    # A profile of a few cells is noise; its cells stay in the cells file.
    minimum = int(config["pseudobulk_min_cells"])
    kept = (pseudo.obs["perturbation"] == "control").to_numpy() | (
        pseudo.obs["n_cells"].to_numpy() >= minimum
    )
    pseudo.uns["pseudobulk_min_cells"] = minimum
    pseudo.uns["profiles_below_min_cells"] = int((~kept).sum())
    pseudo.uns["cells_in_profiles_below_min_cells"] = int(
        pseudo.obs.loc[~kept, "n_cells"].sum()
    )
    pseudo = pseudo[kept].copy()
    tmp.rename(cells_path)
    # last: its presence marks a dataset as built
    pseudo.write_h5ad(bulk_path, compression="gzip")
    return {"dataset": name, "cells": len(obs), "genes": len(var)}


def _verify(
    cells_path: Path,
    n_cells: int,
    total: float,
    pseudo: ad.AnnData,
    included_umi: float,
) -> None:
    """Re-read the written cells; the pseudobulk must hold every included UMI."""
    with h5py.File(cells_path, "r") as f:
        shape = tuple(f["X"].attrs["shape"])
        written = sum(
            float(f["X/data"][i : i + (1 << 26)].sum(dtype=np.float64))
            for i in range(0, f["X/data"].shape[0], 1 << 26)
        )
    if shape[0] != n_cells or not np.isclose(written, total, rtol=1e-9):
        raise ValueError(
            f"{cells_path}: wrote {shape[0]} cells, {written} UMI; "
            f"expected {n_cells}, {total}"
        )
    summed = float(pseudo.layers["counts"].astype(np.float64).sum())
    if not np.isclose(summed, included_umi, rtol=1e-4):
        raise ValueError(
            f"{cells_path.name}: pseudobulk holds {summed} UMI of {included_umi}"
        )


def file_checksums(path: Path) -> tuple[str, str]:
    md5, sha = hashlib.md5(), hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 24):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def checksums(
    config: Mapping, root: Path, out: Path, names: Sequence[str]
) -> pd.DataFrame:
    """MD5 and SHA-256 of every source file; a published MD5 that differs raises."""
    rows = []
    for name in names:
        for entry in config["datasets"][name]["files"]:
            path = root / entry["path"]
            md5, sha = file_checksums(path)
            if entry["md5"] and entry["md5"] != md5:
                raise ValueError(f"{path}: MD5 {md5}, published {entry['md5']}")
            rows.append(
                {
                    "dataset": name,
                    "path": entry["path"],
                    "bytes": path.stat().st_size,
                    "md5": md5,
                    "sha256": sha,
                    "url": entry["url"],
                    "published_md5_checked": bool(entry["md5"]),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(out / "source_checksums.csv", index=False)
    return table


def _markdown(table: pd.DataFrame) -> str:
    cells = table.astype(str)
    rows = [
        list(cells.columns),
        ["---"] * len(cells.columns),
        *cells.to_numpy().tolist(),
    ]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def target_remaining(pseudo: ad.AnnData) -> np.ndarray:
    """For each single-target profile, its target's share of the UMIs over the share
    in the control row of the same line and condition (NaN where there is no
    control, the target is not a measured gene or the control has none of it).
    Unlike ``target_delta`` it does not shrink for a lowly expressed target."""
    obs = pseudo.obs
    position = {s: i for i, s in enumerate(pseudo.var["symbol"])}
    share = (
        pseudo.layers["counts"] / (obs["n_cells"] * obs["mean_umi"]).to_numpy()[:, None]
    )
    control = {}
    keys = list(zip(obs["cell_line"], obs["condition"]))
    for i, (key, perturbation) in enumerate(zip(keys, obs["perturbation"])):
        if perturbation == "control":
            control[key] = i
    out = np.full(len(obs), np.nan)
    for i, (key, targets, n) in enumerate(zip(keys, obs["targets"], obs["n_targets"])):
        gene = position.get(targets) if n == 1 else None
        row = control.get(key)
        if gene is not None and row is not None and share[row, gene] > 0:
            out[i] = share[i, gene] / share[row, gene]
    return out


def summary(config: Mapping, out: Path) -> str:
    """Write ``perturbations.parquet``, ``datasets.csv`` and ``coverage.md``."""
    profiles, rows = [], []
    for name, spec in config["datasets"].items():
        path = out / "pseudobulk" / f"{name}.h5ad"
        if not path.exists():
            rows.append(
                {"dataset": name, "study": spec["study"], "status": "not built"}
            )
            continue
        pseudo = ad.read_h5ad(path)
        obs = pseudo.obs.copy()
        obs["target_remaining"] = target_remaining(pseudo)
        del pseudo
        cells = ad.read_h5ad(out / "cells" / f"{name}.h5ad", backed="r")
        profiles.append(obs)
        perturbed = obs[obs["perturbation"] != "control"]
        singles = perturbed[perturbed["n_targets"] == 1]
        counts = cells.obs["perturbation_class"].value_counts()
        rows.append(
            {
                "dataset": name,
                "study": spec["study"],
                "accession": spec["accession"],
                "modality": spec["modality"],
                "cell_lines": "; ".join(sorted(obs["cell_line"].unique())),
                "conditions": "; ".join(sorted(obs["condition"].astype(str).unique())),
                "cells": cells.n_obs,
                "genes": cells.n_vars,
                **{
                    f"cells_{k}": int(counts.get(k, 0))
                    for k in ("control", "single", "double", "multiple", "unassigned")
                },
                "target_sets": perturbed["perturbation"].nunique(),
                "single_genes": singles["targets"].nunique(),
                "double_pairs": perturbed.loc[
                    perturbed["n_targets"] == 2, "perturbation"
                ].nunique(),
                "median_cells_per_profile": float(perturbed["n_cells"].median())
                if len(perturbed)
                else 0.0,
                "median_target_delta_single": float(singles["target_delta"].median()),
                "median_target_remaining_single": float(
                    singles["target_remaining"].median()
                ),
                "status": "built",
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(out / "datasets.csv", index=False)
    if profiles:
        pd.concat(profiles).to_parquet(out / "perturbations.parquet")
    lines = ["# Perturb-seq coverage", "", _markdown(table), ""]
    if profiles:
        all_profiles = pd.concat(profiles)
        per_line = (
            all_profiles[all_profiles["perturbation"] != "control"]
            .groupby(["cell_line", "depmap_model_id"], observed=True)
            .agg(
                datasets=("dataset", "nunique"),
                target_sets=("targets", "nunique"),
                conditions=("condition", "nunique"),
            )
        )
        lines += ["## By cell line", "", _markdown(per_line.reset_index()), ""]
    text = "\n".join(lines)
    (out / "coverage.md").write_text(text)
    return text


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="directory the spec's paths are relative to",
    )
    parser.add_argument("command", choices=("build", "summary", "checksums"))
    parser.add_argument(
        "--dataset",
        action="append",
        help="build only these datasets (default: every one not built)",
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="overwrite a built dataset"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = json.loads(args.spec.read_text())
    out = args.root / config["out"]
    out.mkdir(parents=True, exist_ok=True)
    names = args.dataset or list(config["datasets"])
    if args.command == "summary":
        print(summary(config, out))
        return 0
    if args.command == "checksums":
        print(checksums(config, args.root, out, names).to_string(index=False))
        return 0
    genes = Genes(pd.read_csv(args.root / config["hgnc"], sep="\t", dtype=str))
    model = pd.read_csv(args.root / config["depmap_model"], usecols=["ModelID", "RRID"])
    for name in names:
        spec = config["datasets"][name]
        _checked_lines(spec, model)
        if (out / "pseudobulk" / f"{name}.h5ad").exists() and not args.rebuild:
            _LOGGER.info("%s: built, skipped", name)
            continue
        result = build_dataset(name, spec, config, genes, args.root, out)
        _LOGGER.info("built %s", json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
