"""Heads S2a and S2b: the yeast genetic interaction maps read as human gene pairs.

S2a is S. cerevisiae (Costanzo et al., Science 2016, Data File S1, the pair-wise SGA
files); S2b is S. pombe (Ryan et al., Mol Cell 2012, Dataset S2, the E-MAP averaged to
one allele per gene). A yeast pair goes to human pairs through the Ensembl Compara
orthologs of both yeast genes. ``y = -score`` (positive is a negative GI, as SL), the
mean over alleles, arrays and both orientations of the yeast pair, robust-scaled on the
pairs without a held-out gene. ``weight`` is ``c_orth``.

Ortholog confidence (Compara gives one flag, ``is_high_confidence``): ``high`` (an
ortholog with flag 1, ``c = 1.0``); ``moderate`` (flag 0, ``ortholog_one2one`` or
``ortholog_one2many``, ``c = 0.5``); every other row is ``low`` and dropped (most are
low-confidence many-to-many family members). A human pair has ``c_orth = c_A * c_B``.
Each yeast pair keeps at most ``MAX_FANOUT`` human pairs, the highest ``c_orth`` first
(ties by the gene names). Human pairs from several yeast pairs take the
``c_orth``-weighted mean of ``y`` and the mean ``c_orth``.

No p-value filter: the heads regress the continuous score, so the near-zero background
stays (Costanzo's P < 0.05 cut-offs call interactions; an E-MAP S-score has no
p-value).
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Callable, Collection, Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.data.builders.gi_sources.common import GI_COLUMNS, canonical_pairs, robust_z

#: The SGA files of Costanzo 2016 Data File S1 (``hsp90_data.txt`` is another screen).
COSTANZO_DIR = (
    "Data File S1. Raw genetic interaction datasets: Pair-wise interaction format"
)
COSTANZO_FILES = ("SGA_ExE.txt", "SGA_ExN.txt", "SGA_NxN.txt", "SGA_DAmP.txt")
#: A strain ID is ``<ORF>_<allele tag>`` (``YAL002W_sn273``, ``YBL001C_dma94``).
COSTANZO_QUERY = "Query Strain ID"
COSTANZO_ARRAY = "Array Strain ID"
COSTANZO_SCORE = "Genetic interaction score (ε)"
#: Ryan 2012 Dataset S2: a tab matrix with CR line ends, queries as rows, arrays as
#: columns, S-scores as values (blank when not measured).
RYAN_FILE = "Dataset S2 - Averaged E-MAP one allele per gene.txt"
RYAN_INDEX = "Gene"
COMPARA_COLUMNS = [
    "gene_stable_id",
    "species",
    "homology_type",
    "homology_gene_stable_id",
    "homology_species",
    "is_high_confidence",
]
HUMAN = "homo_sapiens"
SPECIES = {
    "S2a": ("saccharomyces_cerevisiae", "costanzo2016"),
    "S2b": ("schizosaccharomyces_pombe", "ryan2012"),
}
MODERATE_TYPES = ("ortholog_one2one", "ortholog_one2many")
HIGH, MODERATE = 1.0, 0.5
MAX_FANOUT = 4


def read_costanzo(path: Path) -> pd.DataFrame:
    """Columns ``yeast_a`` (query ORF), ``yeast_b`` (array ORF), ``y = -epsilon``."""
    with zipfile.ZipFile(path) as archive:
        frames = [
            pd.read_csv(
                archive.open(f"{COSTANZO_DIR}/{name}"),
                sep="\t",
                usecols=[COSTANZO_QUERY, COSTANZO_ARRAY, COSTANZO_SCORE],
            )
            for name in COSTANZO_FILES
        ]
    raw = pd.concat(frames, ignore_index=True)
    return pd.DataFrame(
        {
            "yeast_a": raw[COSTANZO_QUERY].str.split("_").str[0].str.upper(),
            "yeast_b": raw[COSTANZO_ARRAY].str.split("_").str[0].str.upper(),
            "y": -raw[COSTANZO_SCORE].astype(float),
        }
    )


def read_ryan(path: Path) -> pd.DataFrame:
    """Columns ``yeast_a`` (query), ``yeast_b`` (array), ``y = -S``."""
    with zipfile.ZipFile(path) as archive:
        # the text wrapper's universal newlines turn the file's CR line ends into LF
        text = io.TextIOWrapper(archive.open(RYAN_FILE), encoding="ascii")
        matrix = pd.read_csv(text, sep="\t")
    if matrix.columns[0] != RYAN_INDEX:
        raise ValueError(f"{RYAN_FILE}: the first column is {matrix.columns[0]!r}")
    long = matrix.melt(id_vars=RYAN_INDEX, var_name="yeast_b", value_name="s").dropna()
    return pd.DataFrame(
        {
            "yeast_a": long[RYAN_INDEX].str.upper(),
            "yeast_b": long["yeast_b"].str.upper(),
            "y": -long["s"].astype(float),
        }
    )


def read_orthologs(
    paths: Sequence[Path],
    yeast_species: str,
    hgnc_path: Path,
    mapper: Callable[[str], str],
    genes: Collection[str],
) -> pd.DataFrame:
    """Columns ``yeast``, ``human`` (a gene of ``genes``), ``c`` (``HIGH`` or
    ``MODERATE``) from Compara homology dumps. A genome's dump holds an arbitrary part
    of its homologies, so pass the human and the yeast dump."""
    frame = pd.concat(
        [pd.read_csv(p, sep="\t", usecols=COMPARA_COLUMNS) for p in paths],
        ignore_index=True,
    )
    from_human = (frame["species"] == HUMAN) & (
        frame["homology_species"] == yeast_species
    )
    from_yeast = (frame["species"] == yeast_species) & (
        frame["homology_species"] == HUMAN
    )
    pairs = pd.concat(
        [
            frame[from_human].rename(
                columns={"gene_stable_id": "ensg", "homology_gene_stable_id": "yeast"}
            ),
            frame[from_yeast].rename(
                columns={"gene_stable_id": "yeast", "homology_gene_stable_id": "ensg"}
            ),
        ],
        ignore_index=True,
    )
    if pairs.empty:
        raise ValueError(f"no {HUMAN} - {yeast_species} homology in {list(paths)}")
    ortholog = pairs["homology_type"].str.startswith("ortholog_")
    high = ortholog & (pairs["is_high_confidence"] == 1)
    moderate = ~high & pairs["homology_type"].isin(MODERATE_TYPES)
    pairs = pairs.assign(c=np.where(high, HIGH, MODERATE))[high | moderate]
    hgnc = pd.read_csv(
        hgnc_path, sep="\t", usecols=["symbol", "ensembl_gene_id"], dtype=str
    ).dropna()
    symbol = pairs["ensg"].map(dict(zip(hgnc["ensembl_gene_id"], hgnc["symbol"])))
    pairs = pairs.assign(
        yeast=pairs["yeast"].str.upper(),
        human=symbol.map(lambda s: mapper(s) if isinstance(s, str) else ""),
    )
    pairs = pairs[pairs["human"].isin(set(genes))]
    out = pairs.groupby(["yeast", "human"], as_index=False)["c"].max()
    out.attrs = {
        "dropped_low_confidence": int((~(high | moderate)).sum()),
        "high": int((out["c"] == HIGH).sum()),
        "moderate": int((out["c"] == MODERATE).sum()),
    }
    return out


def _sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_yeast(
    sga_path: Path,
    ortholog_paths: Sequence[Path],
    species: Literal["S2a", "S2b"],
    hgnc_path: Path,
    mapper: Callable[[str], str],
    genes: Collection[str],
    holdout: Collection[str],
) -> pd.DataFrame:
    """The GI table of one yeast map as human pairs (``GI_COLUMNS``, ``source =
    species``, ``model_id = ""``, ``weight = c_orth``). ``y`` is robust-scaled on the
    pairs with no gene in ``holdout``. ``attrs`` records the source files with their
    SHA-256 and the row counts of each step."""
    yeast_species, study = SPECIES[species]
    raw = (read_costanzo if species == "S2a" else read_ryan)(sga_path)
    frame = pd.DataFrame(
        {
            "gene_a": raw["yeast_a"],
            "gene_b": raw["yeast_b"],
            "y": raw["y"],
            "weight": 1.0,
            "source": species,
            "study": study,
            "model_id": "",
        }
    )[GI_COLUMNS]
    frame = frame[np.isfinite(frame["y"])]
    yeast_genes = set(frame["gene_a"]) | set(frame["gene_b"])
    # one row per unordered yeast pair: the mean over alleles, arrays and orientations
    yeast = canonical_pairs(frame, lambda s: s, yeast_genes).reset_index(drop=True)
    orth = read_orthologs(ortholog_paths, yeast_species, hgnc_path, mapper, genes)

    side_a = orth.rename(columns={"yeast": "gene_a", "human": "h_a", "c": "c_a"})
    side_b = orth.rename(columns={"yeast": "gene_b", "human": "h_b", "c": "c_b"})
    cand = (
        yeast[["gene_a", "gene_b", "y"]]
        .rename_axis("pair")
        .reset_index()
        .merge(side_a, on="gene_a")
        .merge(side_b, on="gene_b")
    )
    cand = cand[cand["h_a"] != cand["h_b"]]
    swap = cand["h_a"] > cand["h_b"]
    cand = cand.assign(
        human_a=cand["h_a"].where(~swap, cand["h_b"]),
        human_b=cand["h_b"].where(~swap, cand["h_a"]),
        c=cand["c_a"] * cand["c_b"],
    )
    cand = cand.sort_values(
        ["pair", "c", "human_a", "human_b"], ascending=[True, False, True, True]
    ).drop_duplicates(["pair", "human_a", "human_b"])
    fanout = cand.groupby("pair").size()
    kept = cand.groupby("pair").head(MAX_FANOUT)

    merged = (
        kept.assign(yc=kept["y"] * kept["c"])
        .groupby(["human_a", "human_b"], as_index=False)
        .agg(yc=("yc", "sum"), c_sum=("c", "sum"), weight=("c", "mean"))
    )
    held = set(holdout)
    fit = ~(merged["human_a"].isin(held) | merged["human_b"].isin(held))
    table = pd.DataFrame(
        {
            "gene_a": merged["human_a"],
            "gene_b": merged["human_b"],
            "y": robust_z((merged["yc"] / merged["c_sum"]).to_numpy(), fit, None),
            "weight": merged["weight"],
            "source": species,
            "study": study,
            "model_id": "",
        }
    )[GI_COLUMNS]
    table.attrs = {
        "sources": {
            str(p): _sha256(Path(p)) for p in [sga_path, *ortholog_paths, hgnc_path]
        },
        "yeast_rows": len(frame),
        "yeast_pairs": len(yeast),
        "yeast_orientation_pearson": yeast.attrs["orientation_pearson"],
        "yeast_pairs_mapped": int(fanout.size),
        "yeast_pairs_capped": int((fanout > MAX_FANOUT).sum()),
        "orthologs": orth.attrs,
        "human_pairs": len(table),
        "fit_pairs": int(fit.sum()),
    }
    return table
