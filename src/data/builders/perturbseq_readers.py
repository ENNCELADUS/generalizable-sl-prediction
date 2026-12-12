"""Readers of the Perturb-seq source files, one function for each deposited layout.

A reader takes its dataset's spec and the root its paths are relative to, and returns
the source gene table (``source_id``, ``source_symbol``, ``source_ensembl``) and an
iterator of ``(obs, counts)`` chunks: ``counts`` is cells by source genes (raw UMI),
``obs`` has the cell barcode as index and the columns ``line`` (a key of the spec's
``cell_lines``), ``condition``, ``batch``, ``guides`` (the source's guide label),
``labels`` (one target label for each guide; a control guide is ``control:<kind>``),
``guide_qc_pass`` and ``n_umi``; any other column a reader
keeps starts with ``src_``."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import rdata
import pyarrow.parquet as pq
from scipy import io as sio
from scipy import sparse

from src.data.basal import xatlas_token_rows

CONTROL_PREFIX = "control:"
#: Separates a target from its own modality in a label: ``CEBPB@CRISPRa``.
MODALITY_SEP = "@"
CHUNK = 20_000

Chunks = Iterator[tuple[pd.DataFrame, sparse.csr_matrix]]
Reader = Callable[[Mapping, Path], tuple[pd.DataFrame, Chunks]]


def _genes(ids, symbols, ensembl=None) -> pd.DataFrame:
    ids = [str(i) for i in ids]
    return pd.DataFrame(
        {
            "source_id": ids,
            "source_symbol": [str(s) for s in symbols],
            "source_ensembl": [str(e) for e in ensembl]
            if ensembl is not None
            else [""] * len(ids),
        }
    )


def _only_line(spec: Mapping) -> str:
    (line,) = spec["cell_lines"]
    return line


def _frame(
    index,
    spec,
    labels,
    guides,
    counts,
    *,
    condition="none",
    batch="",
    qc=True,
    line=None,
    extra=None,
) -> pd.DataFrame:
    obs = pd.DataFrame(
        {
            "line": line if line is not None else _only_line(spec),
            "condition": condition,
            "batch": batch,
            "guides": guides,
            "labels": labels,
            "guide_qc_pass": qc,
            "n_umi": np.asarray(counts.sum(axis=1)).ravel(),
        },
        index=pd.Index([str(i) for i in index]),
    )
    if extra is not None:
        for column in extra.columns:
            obs[f"src_{column}"] = extra[column].to_numpy()
    return obs


def _chunked(
    matrix: sparse.csr_matrix,
    obs_of: Callable[[slice, sparse.csr_matrix], pd.DataFrame],
) -> Chunks:
    for start in range(0, matrix.shape[0], CHUNK):
        rows = slice(start, min(start + CHUNK, matrix.shape[0]))
        counts = matrix[rows]
        yield obs_of(rows, counts), counts


def replogle_h5ad(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """Replogle 2022 and Nadig 2025 single-cell files.

    Dense raw counts; ``obs.gene`` is the target, ``sgID_AB`` the guide pair,
    ``gem_group`` the 10x lane; ``non-targeting`` cells are the controls.
    """
    path = root / spec["path"]
    backed = ad.read_h5ad(path, backed="r")
    ids = backed.var.index  # the release keeps gene_id as the var index
    var = _genes(ids, backed.var["gene_name"], ids)
    source = backed.obs.copy()
    backed.file.close()
    keep = [
        c
        for c in (
            "gene_id",
            "transcript",
            "gene_transcript",
            "UMI_count",
            "mitopercent",
            "z_gemgroup_UMI",
            "core_scale_factor",
        )
        if c in source
    ]

    def chunks() -> Chunks:
        with h5py.File(path, "r") as handle:
            matrix = handle["X"]
            for start in range(0, len(source), CHUNK):
                part = source.iloc[start : start + CHUNK]
                counts = sparse.csr_matrix(matrix[start : start + len(part)])
                target = part["gene"].astype(str)
                labels = [
                    [CONTROL_PREFIX + "non-targeting"] if t == "non-targeting" else [t]
                    for t in target
                ]
                yield (
                    _frame(
                        part["cell_barcode"] if "cell_barcode" in part else part.index,
                        spec,
                        labels,
                        part["sgID_AB"].astype(str).to_numpy(),
                        counts,
                        batch=part["gem_group"].astype(str).to_numpy(),
                        extra=part[keep],
                    ),
                    counts,
                )

    return var, chunks()


#: Adamson 2016 control constructs (non-targeting guides, triple non-targeting vector).
_ADAMSON_CONTROLS = {"62(mod)", "63(mod)", "Gal4-4(mod)", "3x_neg_ctrl"}


def adamson_label(label: str) -> list[str]:
    """Targets of one Adamson 2016 construct label (``ATF6_PERK_pMJ150``)."""
    if label in ("nan", "*", ""):
        return []  # no guide, or several guides (scPerturb's ``*``)
    name = re.sub(r"_p[A-Z]{2}\d+(-\d+)?$", "", label)
    if name in _ADAMSON_CONTROLS:
        return [CONTROL_PREFIX + "non-targeting"]
    return name.removesuffix("_only").split("_")


def scperturb_adamson(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """Adamson 2016 experiments as scPerturb h5ad files: raw counts in ``X``."""
    data = ad.read_h5ad(root / spec["path"])
    matrix = sparse.csr_matrix(data.X)
    var = _genes(data.var["ensembl_id"], data.var.index, data.var["ensembl_id"])
    obs = data.obs
    labels = [adamson_label(str(x)) for x in obs["perturbation"]]
    extra = obs[["perturbation", "nperts", "UMI count"]].rename(
        columns={"UMI count": "guide_umi"}
    )
    return var, _chunked(
        matrix,
        lambda r, c: _frame(
            obs.index[r],
            spec,
            labels[r],
            obs["perturbation"].astype(str).to_numpy()[r],
            c,
            extra=extra.iloc[r],
        ),
    )


def scperturb_dixit(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """Dixit 2016 K-562 as a scPerturb h5ad file.

    Raw counts are in ``layers['counts']``; one boolean column for each guide
    (``sgELK1_1``; ``INTERGENIC…`` guides are the controls).
    """
    data = ad.read_h5ad(root / spec["path"])
    matrix = sparse.csr_matrix(data.layers["counts"])
    ids = data.var["index"].astype(str)  # ENSG…_SYMBOL; the var index is the symbol
    var = _genes(ids, data.var.index, [i.split("_", 1)[0] for i in ids])
    guide_columns = [c for c in data.obs.columns if c.startswith(("sg", "INTERGENIC"))]
    hits = data.obs[guide_columns].to_numpy(dtype=bool)
    guides = ["|".join(np.asarray(guide_columns)[row]) for row in hits]
    labels = [
        [
            CONTROL_PREFIX + "intergenic"
            if g.startswith("INTERGENIC")
            else re.sub(r"^sg|_\d+$", "", g)
            for g in np.asarray(guide_columns)[row]
        ]
        for row in hits
    ]
    obs = data.obs
    return var, _chunked(
        matrix,
        lambda r, c: _frame(
            obs.index[r],
            spec,
            labels[r],
            np.asarray(guides)[r],
            c,
            batch=obs["batch"].astype(str).to_numpy()[r],
            extra=obs[["guide"]].iloc[r],
        ),
    )


def _mtx(path: Path) -> sparse.csr_matrix:
    """A genes-by-cells Matrix Market file as a cells-by-genes CSR matrix."""
    return sparse.csr_matrix(sio.mmread(str(path)).T, dtype=np.float32)


def _tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", header=None)


def norman_guide_labels(identity: str) -> list[str]:
    """``SET_KLF1__SET_KLF1`` gives ``[SET, KLF1]``; a ``NegCtrl`` slot is a control."""
    first = identity.split("__", 1)[0]
    return [
        CONTROL_PREFIX + "non-targeting" if part.startswith("NegCtrl") else part
        for part in first.split("_")
    ]


def guide_list_labels(identity: str) -> list[str]:
    """A ``;``-joined guide list, each guide named ``GENE_...``:
    ``IRF3_+_50168857.23-P1P2_CR1-cs1;IRF9_...`` gives ``[IRF3, IRF9]``;
    ``neg_ctrl_*`` and ``non-targeting_*`` guides are controls; ``n/a`` is none.
    The guide suffix (Jost 2020: ``_00`` matched, others mismatched) stays in
    ``guides``."""
    if identity == "n/a":
        return []
    return [
        CONTROL_PREFIX + "non-targeting"
        if guide.startswith(("neg_ctrl", "non-targeting"))
        else guide.split("_", 1)[0]
        for guide in identity.split(";")
    ]


def replogle2020_guide_labels(identity: str) -> list[str]:
    """Replogle 2020 (GSE146194) guide lists joined by ``|``, each with a UMI count
    before ``-`` or ``*``: ``2107-sgFDPS_2b|191-sgNegCtrl02093a`` gives
    ``[FDPS, control]`` (``sg`` names end in the guide letter ``a``/``b``);
    ``377*DBR1_+_137893562.23-P1P2_posB`` gives ``[DBR1]``."""
    labels = []
    for part in identity.split("|"):
        name = re.sub(r"^\d+[-*]", "", part)
        if name.startswith("sg"):
            name = re.sub(r"(_\d+)?[ab]$", "", name[2:])
        else:
            name = name.split("_", 1)[0]
        labels.append(
            CONTROL_PREFIX + "non-targeting" if name.startswith("NegCtrl") else name
        )
    return labels


GUIDE_LABELS = {
    "norman": norman_guide_labels,
    "guide_list": guide_list_labels,
    "replogle2020": replogle2020_guide_labels,
}


def tenx_identities(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """A filtered 10x matrix and the Weissman lab's ``cell_identities.csv``
    (Norman 2019, Jost 2020, Sunshine 2023); ``guide_labels`` names the parser of
    ``guide_identity``, ``batch_column`` the GEM group column."""
    parse = GUIDE_LABELS[spec["guide_labels"]]
    matrix = _mtx(root / spec["matrix"])
    genes = _tsv(root / spec["features"])
    if 2 in genes.columns:  # Cell Ranger 3 features: keep Gene Expression rows
        expression = (genes[2] == "Gene Expression").to_numpy()
        matrix, genes = matrix[:, expression], genes[expression]
    barcodes = _tsv(root / spec["barcodes"])[0].astype(str).to_numpy()
    identities = (
        pd.read_csv(root / spec["identities"])
        .drop_duplicates("cell_barcode")
        .set_index("cell_barcode")
    )
    identity = identities["guide_identity"].reindex(barcodes)
    labels = [parse(x) if isinstance(x, str) else [] for x in identity]
    extra = identities.reindex(barcodes)[
        ["read_count", "UMI_count", "coverage", "good_coverage", "number_of_cells"]
    ]
    batch = (
        identities[spec["batch_column"]]
        .reindex(barcodes)
        .fillna(-1)
        .astype(int)
        .astype(str)
        .to_numpy()
    )
    qc = (
        identities["number_of_cells"].reindex(barcodes) == 1
    ).to_numpy()  # one guide-barcode identity in the droplet
    return _genes(genes[0], genes[1], genes[0]), _chunked(
        matrix,
        lambda r, c: _frame(
            barcodes[r],
            spec,
            labels[r],
            identity.fillna("").to_numpy()[r],
            c,
            condition=spec["condition"],
            batch=batch[r],
            qc=qc[r],
            extra=extra.iloc[r],
        ),
    )


def xatlas_parquet(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """X-Atlas/Orion shards: gene token and count lists for each cell.

    ``gene_target`` is the target, ``Non-Targeting`` cells are the controls and
    ``pass_guide_filter`` is the source's guide QC.
    """
    metadata = pd.read_parquet(root / spec["gene_metadata"]).sort_values(
        "gene_token_id"
    )
    if not np.array_equal(
        metadata["gene_token_id"].to_numpy(), np.arange(len(metadata))
    ):
        raise ValueError("X-Atlas gene tokens are not 0..n-1")
    var = _genes(metadata["ensembl_id"], metadata["gene_name"], metadata["ensembl_id"])
    shards = sorted(
        (root / spec["shard_dir"]).glob(spec["shard_glob"]),
        key=lambda p: int(re.search(r"Batch(\d+)", p.name).group(1)),
    )
    if len(shards) != spec["n_shards"]:
        raise ValueError(f"{len(shards)} shards found, {spec['n_shards']} expected")
    columns = [
        "cell_barcode",
        "sample",
        "guide_target",
        "gene_target",
        "pass_guide_filter",
        "n_genes_by_counts",
        "total_counts",
        "pct_counts_mt",
    ]

    def chunks() -> Chunks:
        for shard in shards:
            table = pq.read_table(shard)
            frame = table.select(columns).to_pandas()
            rows = np.arange(len(frame))
            cell, token, value = xatlas_token_rows(table, rows)
            counts = sparse.csr_matrix(
                (value, (cell, token)), shape=(len(frame), len(var)), dtype=np.float32
            )
            target = frame["gene_target"].astype(str)
            labels = [
                [CONTROL_PREFIX + "non-targeting"] if t == "Non-Targeting" else [t]
                for t in target
            ]
            index = (
                frame["sample"].astype(str) + ":" + frame["cell_barcode"].astype(str)
            )
            yield (
                _frame(
                    index,
                    spec,
                    labels,
                    frame["guide_target"].astype(str).to_numpy(),
                    counts,
                    batch=frame["sample"].astype(str).to_numpy(),
                    qc=(frame["pass_guide_filter"] == 1).to_numpy(),
                    extra=frame[columns[4:]],
                ),
                counts,
            )

    return var, chunks()


def tenx_h5(path: Path) -> tuple[sparse.csr_matrix, np.ndarray, pd.DataFrame]:
    """Cells-by-genes counts, barcodes and gene table of a Cell Ranger filtered H5 file
    (Gene Expression features only)."""
    with h5py.File(path, "r") as handle:
        m = handle["matrix"]
        n_genes, n_cells = (int(x) for x in m["shape"][:])
        matrix = sparse.csr_matrix(
            (m["data"][:].astype(np.float32), m["indices"][:], m["indptr"][:]),
            shape=(n_cells, n_genes),
        )
        barcodes = m["barcodes"][:].astype(str)
        features = pd.DataFrame(
            {k: m["features"][k][:].astype(str) for k in ("id", "name", "feature_type")}
        )
    expression = (features["feature_type"] == "Gene Expression").to_numpy()
    return matrix[:, expression], barcodes, features[expression].reset_index(drop=True)


def _match_barcodes(wanted: pd.Index, barcodes: np.ndarray, where: str) -> np.ndarray:
    """Positions in ``barcodes`` of each ``wanted`` barcode, with or without a ``-N``
    suffix on either side; fewer than 99% matched raises."""
    for strip in (False, True):
        keys = pd.Index(
            [re.sub(r"-\d+$", "", b) for b in barcodes] if strip else barcodes
        )
        want = pd.Index([re.sub(r"-\d+$", "", b) for b in wanted] if strip else wanted)
        if keys.is_unique:
            position = keys.get_indexer(want)
            if (position >= 0).mean() >= 0.99:
                return position
    raise ValueError(f"{where}: under 99% of the guide calls match a matrix barcode")


def maffa_lines(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """Maffa 2026 (figshare 33273600): one 10x H5 matrix for each line.

    SCEPTRE's per-cell guide calls give ``assigned_grna`` and ``assigned_ko``;
    olfactory-receptor cutting controls are flagged ``control_guide``; ``pass_qc`` is
    the source's QC. Cells without a call are unassigned.
    """
    base = root / spec["path"]
    manifest = pd.read_csv(base / "single_cell_data/raw_data_file_manifest.csv")
    genes = None
    parts = []
    for line, matrix_file in zip(manifest["CellLine"], manifest["GeneExpression"]):
        matrix, barcodes, features = tenx_h5(base / "single_cell_data" / matrix_file)
        if genes is None:
            genes = features
        elif not genes["id"].equals(features["id"]):
            raise ValueError(f"{line}: gene table differs from the first line's")
        parts.append((line, matrix, barcodes))
    var = _genes(genes["id"], genes["name"], genes["id"])

    def chunks() -> Chunks:
        for line, matrix, barcodes in parts:
            calls = pd.read_csv(base / f"processed/sceptre/{line}/cells.csv")
            position = _match_barcodes(
                pd.Index(calls["barcode"].astype(str)), barcodes, line
            )
            calls = calls[position >= 0].set_axis(position[position >= 0])
            called = calls.reindex(np.arange(len(barcodes)))
            assigned = called["assigned_ko"].notna().to_numpy()
            control = called["control_guide"].fillna(False).astype(bool).to_numpy()
            labels = [
                []
                if not a
                else [CONTROL_PREFIX + "olfactory-receptor-cutting"]
                if c
                else [str(k)]
                for a, c, k in zip(assigned, control, called["assigned_ko"])
            ]
            extra = called[["assigned_ko", "grna_max_umi", "grna_n_umis", "ChrArm"]]
            yield (
                _frame(
                    [f"{line}:{b}" for b in barcodes],
                    spec,
                    labels,
                    called["assigned_grna"].fillna("").astype(str).to_numpy(),
                    matrix,
                    qc=called["pass_qc"].fillna(False).astype(bool).to_numpy(),
                    line=line,
                    extra=extra,
                ),
                matrix,
            )

    return var, chunks()


def guide_table(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """A cells-by-genes count table (symbols as columns) and a guide table with one row
    for each called guide (``guide_cell``, ``guide_name`` and ``guide_target`` columns,
    controls named in ``control_targets``); GSE217779 (U-937 CROP-seq)."""
    table = pd.read_csv(root / spec["counts"], sep="\t", index_col=0)
    matrix = sparse.csr_matrix(table.to_numpy(dtype=np.float32))
    guides = pd.read_csv(root / spec["guides"], sep="\t")
    cell, name, target = (spec[k] for k in ("guide_cell", "guide_name", "guide_target"))
    controls = set(spec["control_targets"])
    by_cell = guides.groupby(cell)
    labels_of = by_cell[target].agg(
        lambda t: [CONTROL_PREFIX + "non-targeting" if x in controls else x for x in t]
    )
    names_of = by_cell[name].agg("|".join)
    barcodes = table.index.astype(str)
    labels = [labels_of.get(b, []) for b in barcodes]
    names = names_of.reindex(barcodes).fillna("").to_numpy()
    batch = np.array([b.split("_", 1)[0] for b in barcodes])
    var = _genes(table.columns, table.columns)
    return var, _chunked(
        matrix,
        lambda r, c: _frame(barcodes[r], spec, labels[r], names[r], c, batch=batch[r]),
    )


def _h5seurat_column(meta: h5py.Group, key: str) -> np.ndarray:
    column = meta[key]
    if isinstance(column, h5py.Group):  # an R factor: 1-based codes into levels
        levels = column["levels"][:].astype(str)
        return levels[column["values"][:] - 1]
    return column[:].astype(str)


def h5seurat(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """A SeuratDisk h5Seurat file: raw counts in ``assays/RNA/counts`` (genes by cells,
    compressed by cell), the target in ``meta.data[target_column]`` (controls named in
    ``control_targets``) and the guide in ``meta.data[guide_column]``; GSE229062."""
    with h5py.File(root / spec["path"], "r") as handle:
        counts = handle["assays/RNA/counts"]
        n_genes, n_cells = (int(x) for x in counts.attrs["dims"])
        matrix = sparse.csr_matrix(
            (
                counts["data"][:].astype(np.float32),
                counts["indices"][:],
                counts["indptr"][:],
            ),
            shape=(n_cells, n_genes),
        )
        genes = handle["assays/RNA/features"][:].astype(str)
        meta = handle["meta.data"]
        barcodes = _h5seurat_column(meta, "_index")
        target = _h5seurat_column(meta, spec["target_column"])
        guide = _h5seurat_column(meta, spec["guide_column"])
    controls = set(spec["control_targets"])
    labels = [
        [CONTROL_PREFIX + "safe-targeting" if t in controls else t] for t in target
    ]
    return _genes(genes, genes), _chunked(
        matrix, lambda r, c: _frame(barcodes[r], spec, labels[r], guide[r], c)
    )


def pacalin_label(group: str) -> list[str]:
    """``FOSL1-a|GATA1-i`` gives ``[FOSL1@CRISPRa, GATA1@CRISPRi]``."""
    if group == "Non-Targeting":
        return [CONTROL_PREFIX + "non-targeting"]
    modality = {"a": "CRISPRa", "i": "CRISPRi"}
    return [
        f"{gene}{MODALITY_SEP}{modality[kind]}"
        for gene, kind in (part.rsplit("-", 1) for part in group.split("|"))
    ]


def pacalin_crisprai(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """Pacalin 2024 (GSE220974): K-562 CRISPRa and CRISPRi in one cell. The authors'
    ``guide_group2`` names each cell's perturbation (``-a`` activation, ``-i``
    interference); ``guide_group`` lists its guides; ``orig.ident`` is the library."""
    base = root / spec["path"]
    matrix = _mtx(Path(f"{base}_RNA_matrix.mtx.gz"))
    genes = _tsv(Path(f"{base}_RNA_features.tsv.gz"))
    barcodes = _tsv(Path(f"{base}_RNA_barcodes.tsv.gz"))[0].astype(str).to_numpy()
    meta = pd.read_csv(f"{base}_K562_cell_metadata.csv.gz").set_index("cell")
    meta = meta.reindex(barcodes)
    labels = [
        pacalin_label(g) if isinstance(g, str) else [] for g in meta["guide_group2"]
    ]
    guides = meta["guide_group"].fillna("").astype(str).to_numpy()
    batch = meta["orig.ident"].fillna("").astype(str).to_numpy()
    extra = meta[["batch", "guide_group2", "nCount_gRNA", "num_features_gRNA"]]
    return _genes(genes[0], genes[1]), _chunked(
        matrix,
        lambda r, c: _frame(
            barcodes[r],
            spec,
            labels[r],
            guides[r],
            c,
            batch=batch[r],
            extra=extra.iloc[r],
        ),
    )


def guide_gene(guide: str) -> str:
    """``ACTA1-2`` gives ``ACTA1``; ``non-targeting_3-1`` is a control."""
    gene = guide.rsplit("-", 1)[0]
    if gene.startswith("non-targeting"):
        return CONTROL_PREFIX + "non-targeting"
    return gene


def tenx_h5_calls(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """Cell Ranger H5 matrices with Cell Ranger's ``protospacer_calls_per_cell`` files
    (El-Brolosy 2026, GSE256096). ``matrices`` lists, for each H5, its ``condition``
    and the GEM-well suffix that each call file's barcodes take in it."""
    parts = []
    genes = None
    for entry in spec["matrices"]:
        matrix, barcodes, features = tenx_h5(root / entry["h5"])
        if genes is None:
            genes = features
        elif not genes["id"].equals(features["id"]):
            raise ValueError(f"{entry['h5']}: gene table differs from the first H5's")
        calls = []
        for path, suffix in entry["calls"].items():
            table = pd.read_csv(root / path)
            core = table["cell_barcode"].str.replace(r"-\d+$", "", regex=True)
            calls.append(table.set_index(core + "-" + suffix))
        calls = pd.concat(calls)
        if not calls.index.is_unique:
            raise ValueError(f"{entry['h5']}: a barcode has two guide calls")
        missing = (~calls.index.isin(barcodes)).mean()
        if missing > 0.01:
            raise ValueError(f"{entry['h5']}: {missing:.1%} of the calls have no cell")
        parts.append((entry["condition"], matrix, barcodes, calls.reindex(barcodes)))
    var = _genes(genes["id"], genes["name"], genes["id"])

    def chunks() -> Chunks:
        for condition, matrix, barcodes, calls in parts:
            guides = calls["feature_call"].fillna("").astype(str).to_numpy()
            labels = [
                [guide_gene(g) for g in x.split("|")] if x else [] for x in guides
            ]
            extra = calls[["num_features", "num_umis"]]
            for start in range(0, matrix.shape[0], CHUNK):
                r = slice(start, min(start + CHUNK, matrix.shape[0]))
                counts = matrix[r]
                index = [f"{condition}:{b}" for b in barcodes[r]]
                obs = _frame(
                    index,
                    spec,
                    labels[r],
                    guides[r],
                    counts,
                    condition=condition,
                    batch=[b.rsplit("-", 1)[1] for b in barcodes[r]],
                    extra=extra.iloc[r],
                )
                yield obs, counts

    return var, chunks()


def datlinger_dge(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """Datlinger 2017 (GSE92872): a genes-by-cells Drop-seq table whose first five
    rows give each cell's condition, replicate, barcode, guide and target
    (``CTRL`` for the non-targeting guides)."""
    table = pd.read_csv(root / spec["path"], header=[0, 1, 2, 3, 4], index_col=0)
    table = table.drop(index="GENE", errors="ignore")
    meta = table.columns.to_frame(index=False)
    meta.columns = ["condition", "replicate", "cell", "grna", "gene"]
    matrix = sparse.csr_matrix(table.to_numpy(dtype=np.float32).T)
    labels = [
        [CONTROL_PREFIX + "non-targeting"] if g == "CTRL" else [g] for g in meta["gene"]
    ]
    index = (
        meta["condition"] + ":" + meta["replicate"] + ":" + meta["cell"]
    ).to_numpy()
    batch = meta["replicate"].to_numpy()
    genes = table.index.astype(str)
    return _genes(genes, genes), _chunked(
        matrix,
        lambda r, c: _frame(
            index[r],
            spec,
            labels[r],
            meta["grna"].to_numpy()[r],
            c,
            condition=meta["condition"].to_numpy()[r],
            batch=batch[r],
        ),
    )


def count_table_metadata(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """A genes-by-cells count table and a per-cell metadata table whose
    ``target_column`` names the target (``control_targets`` are controls) and whose
    ``guide_column`` names the guide; cells without metadata are dropped by the
    source and absent here (Papalexi 2021, GSE153056)."""
    table = pd.read_csv(root / spec["counts"], sep="\t", index_col=0)
    meta = pd.read_csv(root / spec["metadata"], sep="\t", index_col=0)
    meta = meta.reindex(table.columns)
    if meta[spec["target_column"]].isna().mean() > 0.01:
        raise ValueError(f"{spec['counts']}: over 1% of the cells lack metadata")
    matrix = sparse.csr_matrix(table.to_numpy(dtype=np.float32).T)
    controls = set(spec["control_targets"])
    labels = [
        []
        if not isinstance(t, str)
        else [CONTROL_PREFIX + "non-targeting"]
        if t in controls
        else [t]
        for t in meta[spec["target_column"]]
    ]
    barcodes = table.columns.astype(str).to_numpy()
    guides = meta[spec["guide_column"]].fillna("").astype(str).to_numpy()
    batch = meta[spec["batch_column"]].fillna("").astype(str).to_numpy()
    genes = table.index.astype(str)
    return _genes(genes, genes), _chunked(
        matrix,
        lambda r, c: _frame(
            barcodes[r],
            spec,
            labels[r],
            guides[r],
            c,
            condition=spec["condition"],
            batch=batch[r],
        ),
    )


def wessels_label(array: str) -> list[str]:
    """``EP300_g1:GSE1_g2`` gives ``[EP300, GSE1]``; ``NT`` guides are controls."""
    return [
        CONTROL_PREFIX + "non-targeting" if gene == "NT" else gene
        for gene in (part.rsplit("_", 1)[0] for part in array.split(":"))
    ]


def wessels_carpool(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """Wessels 2023 (GSE213957): Cas13d CaRPool-seq in THP-1, one 10x matrix for
    each lane (``<prefix><n>``) and the authors' cell table, whose ``CRISPR.Array``
    names a cell's guide array. Only the cells of that table are THP-1 cells; the
    lanes' other cells (a HEK293FT experiment) are left out."""
    meta = pd.read_csv(root / spec["metadata"], sep="\t", index_col=0)
    genes = None
    parts = []
    for lane in sorted(meta["TenX.Lane"].unique()):
        base = root / f"{spec['path']}{lane[1:]}"
        features = _tsv(Path(f"{base}.features.tsv.gz"))
        expression = (features[2] == "Gene Expression").to_numpy()
        if genes is None:
            genes = features[expression]
        elif not genes[0].equals(features[expression][0]):
            raise ValueError(f"{base}: gene table differs from the first lane's")
        barcodes = _tsv(Path(f"{base}.barcodes.tsv.gz"))[0].astype(str)
        index = pd.Index(lane + "_" + barcodes)
        cells = meta.index[meta["TenX.Lane"] == lane]
        position = index.get_indexer(cells)
        if (position < 0).any():
            raise ValueError(f"{base}: {(position < 0).sum()} cells have no barcode")
        matrix = _mtx(Path(f"{base}.matrix.mtx.gz"))[:, expression][position]
        parts.append((matrix, meta.loc[cells]))
    var = _genes(genes[0], genes[1], genes[0])
    extra_columns = ["Guide.Class", "GenePair", "UMI.g1", "UMI.g2", "HTO"]

    def chunks() -> Chunks:
        for matrix, cells in parts:
            labels = [wessels_label(a) for a in cells["CRISPR.Array"]]
            yield (
                _frame(
                    cells.index,
                    spec,
                    labels,
                    cells["CRISPR.Array"].to_numpy(),
                    matrix,
                    batch=cells["TenX.Lane"].to_numpy(),
                    extra=cells[extra_columns],
                ),
                matrix,
            )

    return var, chunks()


def _deref(obj):
    while obj is not None and obj.info.type.name == "REF":
        obj = obj.referenced_object
    return obj


def _slots(obj) -> dict:
    """An R object's attributes (an S4 object's slots) by name."""
    out, node = {}, obj.attributes
    while node is not None and node.info.type.name == "LIST":
        tag = _deref(node.tag)
        while tag.info.type.name == "SYM":
            tag = _deref(tag.value)
        out[tag.value.decode()] = node.value[0]
        node = node.value[1] if len(node.value) > 1 else None
    return out


def _strings(obj) -> np.ndarray:
    return np.array([_deref(v).value.decode() for v in obj.value])


def seurat_v3_rds(path: Path) -> tuple[sparse.csr_matrix, np.ndarray, pd.DataFrame]:
    """Cells-by-genes counts, gene symbols and ``meta.data`` of a Seurat v3 RDS
    file, read with ``rdata`` (no R): the active assay's ``counts`` dgCMatrix."""
    parsed = rdata.parser.parse_file(path, extension="gz")
    top = _slots(parsed.object)
    counts = _slots(_slots(top["assays"].value[0])["counts"])
    n_genes, n_cells = (int(x) for x in counts["Dim"].value)
    genes, cells = (_strings(d) for d in counts["Dimnames"].value)
    matrix = sparse.csc_matrix(
        (
            counts["x"].value.astype(np.float32),
            counts["i"].value,
            counts["p"].value,
        ),
        shape=(n_genes, n_cells),
    ).T.tocsr()
    meta = rdata.conversion.SimpleConverter().convert(top["meta.data"])
    if not (meta.index.astype(str) == cells).all():
        raise ValueError(f"{path}: meta.data rows differ from the count columns")
    return matrix, genes, meta


def jiang_pathway(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """Jiang 2025 (GSE281048): the Seurat RDS of one pathway stimulus, with six lines
    (``cell_type``); ``gene`` is the target (``NT`` the non-targeting guides),
    ``guide`` the guide, ``pathway`` the condition. The five files differ in their
    gene lists, so each is one dataset."""
    matrix, genes, meta = seurat_v3_rds(root / spec["rds"])
    labels = [
        [CONTROL_PREFIX + "non-targeting"] if g == "NT" else [g]
        for g in meta["gene"].astype(str)
    ]
    condition = meta["pathway"].astype(str).to_numpy()
    index = condition + ":" + meta.index.astype(str).to_numpy()
    guides = meta["guide"].astype(str).to_numpy()
    batch = meta["sample_ID"].astype(str).to_numpy()
    line = meta["cell_type"].astype(str).to_numpy()
    extra = meta[["sample", "Batch_info", "mixscale_score", "percent.mito"]]
    return _genes(genes, genes), _chunked(
        matrix,
        lambda r, c: _frame(
            index[r],
            spec,
            labels[r],
            guides[r],
            c,
            condition=condition[r],
            batch=batch[r],
            line=line[r],
            extra=extra.iloc[r],
        ),
    )


def mixseq_pools(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """McFarland 2020 MIX-seq (figshare 10298696): one 10x folder for each pool of
    cancer lines, every cell of a pool with the same guide (``pools`` maps a folder to
    its labels). ``classifications.csv`` gives each cell's line from SNPs
    (``DepMap_ID``); only ``cell_quality == "normal"`` cells (QC-passing singlets)
    are kept, because a doublet or low-quality cell has no line."""
    base = root / spec["path"]
    genes = None
    for pool in spec["pools"]:
        features = _tsv(base / pool / "genes.tsv")
        if genes is None:
            genes = features
        elif not genes.equals(features):
            raise ValueError(f"{pool}: gene table differs from the first pool's")

    def chunks() -> Chunks:
        for pool, labels in spec["pools"].items():
            matrix = _mtx(base / pool / "matrix.mtx")
            barcodes = _tsv(base / pool / "barcodes.tsv")[0].astype(str)
            cells = pd.read_csv(base / pool / "classifications.csv")
            if not cells["barcode"].astype(str).equals(barcodes):
                raise ValueError(
                    f"{pool}: classifications.csv rows differ from barcodes"
                )
            keep = (cells["cell_quality"] == "normal").to_numpy()
            cells, counts = cells[keep], matrix[keep]
            yield (
                _frame(
                    [f"{pool}:{b}" for b in cells["barcode"]],
                    spec,
                    [list(labels)] * len(cells),
                    pool,
                    counts,
                    batch=pool,
                    line=cells["DepMap_ID"].to_numpy(),
                    extra=cells[["singlet_ID", "num_SNPs", "singlet_z_margin"]],
                ),
                counts,
            )

    return _genes(genes[0], genes[1], genes[0]), chunks()


def _near(a: str, b: str, most: int = 3) -> bool:
    """At most ``most`` mismatches, with ``a`` aligned to ``b`` or moved by one base."""
    for x, y in ((a, b), (a[1:], b), (a, b[1:]), (a[:-1], b), (a, b[:-1])):
        if len(x) == len(y) and sum(i != j for i, j in zip(x, y)) <= most:
            return True
    return False


def guide_labels(table: pd.DataFrame) -> dict[str, str]:
    """The label of each guide of a ``guide_reads map`` table, from the sites of its
    head spacer (the spacer with the most reads, which names the guide) with an NGG
    PAM: the gene of the sites (coding-exon sites first), or a cutting control when
    no site is in a gene. A head not in the genome is a non-targeting control, unless
    it is near a spacer with an NGG site: then it is a read error of a targeting
    guide. A read error, a head shorter than 18 bases, at many sites or at sites in
    two genes, and a head with sites but none before an NGG get no label."""
    table = table.assign(ngg=table["pam"].fillna("").str.fullmatch("[ACGT]GG"))
    targeted = set(table.loc[table["ngg"], "spacer"])
    heads = table[table["spacer"] == table["guide"]]
    labels, unlabelled = {}, 0
    for guide, rows in heads.groupby("guide"):
        sites = rows[rows["ngg"]]
        coding = sites[sites["site"] == "coding_exon"]
        genes = set((coding if len(coding) else sites)["gene_name"].dropna()) - {""}
        short = len(guide) < 18  # a shorter read has chance sites in the genome
        if short or "many_sites" in set(rows["site"]) or len(genes) > 1:
            unlabelled += 1
        elif genes:
            labels[guide] = genes.pop()
        elif len(sites):
            labels[guide] = CONTROL_PREFIX + "intergenic-cutting"
        elif set(rows["site"]) == {"not_in_genome"} and not any(
            _near(guide, s) for s in targeted
        ):
            labels[guide] = CONTROL_PREFIX + "non-targeting"
        else:
            unlabelled += 1
    logging.info("%d guides labelled, %d without a label", len(labels), unlabelled)
    return labels


def call_guides(umis: pd.DataFrame, min_umis: int, min_fraction: float) -> pd.Series:
    """The called guides of each cell: at least ``min_umis`` UMIs and at least
    ``min_fraction`` of the cell's guide UMIs (``umis`` has a ``guide`` column)."""
    umis = umis.groupby(["barcode", "guide"], as_index=False)["umis"].sum()
    share = umis["umis"] / umis.groupby("barcode")["umis"].transform("sum")
    called = umis[(umis["umis"] >= min_umis) & (share >= min_fraction)]
    return called.groupby("barcode")["guide"].agg(sorted)


def eccite_guide_umis(spec: Mapping, root: Path) -> tuple[pd.DataFrame, Chunks]:
    """GSE206490 (MCF-7 ECCITE-seq): GEO's genes-by-cells ``counts.csv`` (no gene
    column; rows in ``features.tsv`` order) for each sample, with guide calls made by
    ``guide_reads`` from the raw guide reads (``umis``) and its spacer map
    (``spacers``); a spacer counts for its guide, and spacers not in the map do not
    count."""
    spacers = pd.read_csv(root / spec["spacers"])
    labels_of = guide_labels(spacers)
    guide_of = spacers.drop_duplicates("spacer").set_index("spacer")["guide"]
    guide_of = guide_of[guide_of.isin(labels_of)]
    genes = None
    for sample in spec["samples"]:
        features = _tsv(root / sample["features"])
        if genes is None:
            genes = features
        elif not genes.equals(features):
            raise ValueError(f"{sample['features']}: genes differ from the first")

    def chunks() -> Chunks:
        for sample in spec["samples"]:
            table = pd.read_csv(root / sample["counts"], dtype=np.float32)
            if len(table) != len(genes):
                raise ValueError(
                    f"{sample['counts']}: {len(table)} rows, not {len(genes)}"
                )
            matrix = sparse.csr_matrix(table.to_numpy().T)
            barcodes = table.columns.astype(str)
            umis = pd.read_csv(root / sample["umis"])
            umis = umis[umis["spacer"].isin(guide_of.index)]
            umis["guide"] = umis["spacer"].map(guide_of)
            called = call_guides(umis, spec["min_umis"], spec["min_fraction"])
            cell_guides = called.reindex(barcodes.str.removesuffix("-1"))
            labels = [
                sorted({labels_of[g] for g in v}) if isinstance(v, list) else []
                for v in cell_guides
            ]
            guides = [";".join(v) if isinstance(v, list) else "" for v in cell_guides]
            total = umis.groupby("barcode")["umis"].sum()
            yield (
                _frame(
                    [f"{sample['batch']}:{b}" for b in barcodes],
                    spec,
                    labels,
                    guides,
                    matrix,
                    batch=sample["batch"],
                    extra=pd.DataFrame(
                        {
                            "guide_umis": total.reindex(barcodes.str.removesuffix("-1"))
                            .fillna(0)
                            .to_numpy()
                        }
                    ),
                ),
                matrix,
            )

    return _genes(genes[0], genes[1], genes[0]), chunks()


READERS: dict[str, Reader] = {
    "replogle_h5ad": replogle_h5ad,
    "scperturb_adamson": scperturb_adamson,
    "scperturb_dixit": scperturb_dixit,
    "tenx_identities": tenx_identities,
    "xatlas_parquet": xatlas_parquet,
    "maffa_lines": maffa_lines,
    "guide_table": guide_table,
    "h5seurat": h5seurat,
    "pacalin_crisprai": pacalin_crisprai,
    "tenx_h5_calls": tenx_h5_calls,
    "datlinger_dge": datlinger_dge,
    "count_table_metadata": count_table_metadata,
    "wessels_carpool": wessels_carpool,
    "jiang_pathway": jiang_pathway,
    "mixseq_pools": mixseq_pools,
    "eccite_guide_umis": eccite_guide_umis,
}
