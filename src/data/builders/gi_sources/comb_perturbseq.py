"""Head S4: the non-additive expression response of the K-562 CRISPRa double
perturbations of Norman et al. (Science 2019, GEO GSE133344). The residual of a pair
is ``R = X_AB - X_A - X_B + X_0`` on the pseudobulk log profiles, projected on the top
principal components of the single perturbations and the control."""

from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from src.data.expression import library_sizes, median_library_size, scale_to_total

#: The only line of Head S4 (K-562); other Perturb-seq lines (Jurkat, 293T) are refused.
K562 = "ACH-000551"
#: The GEO supplementary files of GSE133344 (10x layout: genes x cells).
FILES = {
    "matrix": "GSE133344_filtered_matrix.mtx.gz",
    "genes": "GSE133344_filtered_genes.tsv.gz",
    "barcodes": "GSE133344_filtered_barcodes.tsv.gz",
    "identities": "GSE133344_filtered_cell_identities.csv.gz",
}
N_COMPONENTS = 64
_IDENTITY_COLUMNS = [
    "cell_barcode",
    "guide_identity",
    "good_coverage",
    "number_of_cells",
]
# The authors' notebook (Perturbseq_GI, GI_generate_populations) keeps NegCtrl1_NegCtrl0
# out of the controls, and the guide named RHOXF2 acts on RHOXF2B.
_NOT_CONTROL = "NegCtrl1_NegCtrl0"
_GUIDE_TARGET = {"RHOXF2": "RHOXF2B"}


def read_comb_perturbseq(
    root: Path,
    mapper: Callable[[str], str],
    genes: Collection[str],
    model_id: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """The pairs (``gene_a < gene_b``, GeneEffect symbols in ``genes``) of the double
    perturbations whose two singles exist, and their residuals (pairs,
    ``N_COMPONENTS``) float32. A cell counts once: one cell in the droplet, good guide
    coverage. Profiles are the mean over cells of ``log1p(x T / L)`` with ``L`` the
    whole library and ``T`` the median ``L`` (``attrs["target_sum"]``); both guide
    orders of a perturbation pool. ``attrs`` holds the counts behind the table."""
    if model_id != K562:
        raise ValueError(f"Head S4 reads K-562 ({K562}) only, not {model_id}")
    root = Path(root)
    counts = sparse.csr_matrix(mmread(root / FILES["matrix"]).T)
    barcodes = pd.read_csv(root / FILES["barcodes"], sep="\t", header=None)[0]
    n_features = len(pd.read_csv(root / FILES["genes"], sep="\t", header=None))
    if counts.shape != (len(barcodes), n_features):
        raise ValueError(
            f"matrix {counts.shape} does not match {len(barcodes)} barcodes x "
            f"{n_features} genes"
        )
    cells = pd.read_csv(root / FILES["identities"])
    missing = sorted(set(_IDENTITY_COLUMNS) - set(cells.columns))
    if missing:
        raise ValueError(f"{FILES['identities']} lacks the columns {missing}")
    if cells["good_coverage"].dtype != bool:
        raise ValueError(f"good_coverage is {cells['good_coverage'].dtype}, not bool")
    rows = pd.Series(np.arange(len(barcodes)), index=barcodes.to_numpy())
    absent = sorted(set(cells["cell_barcode"]) - set(rows.index))
    if absent:
        raise ValueError(
            f"{len(absent)} identity barcode(s) not in the matrix: {absent[:5]}"
        )
    single = (
        (cells["number_of_cells"] == 1)
        & cells["good_coverage"]
        & (cells["guide_identity"] != "*")
    )
    cells = cells[single]
    target = cells["guide_identity"].str.split("__").str[0]
    halves = target.str.split("_")
    odd = sorted(set(target[halves.str.len() != 2]))
    if odd:
        raise ValueError(f"{len(odd)} guide target(s) not of the form A_B: {odd[:5]}")
    cells = cells[target != _NOT_CONTROL]
    halves = halves[target != _NOT_CONTROL]

    known = set(genes)
    symbols = sorted({s for s in halves.explode() if not s.startswith("NegCtrl")})
    mapped = {s: mapper(_GUIDE_TARGET.get(s, s)) for s in symbols}
    unmapped = sorted(s for s in symbols if mapped[s] not in known)

    def label(pair: list[str]) -> str | None:
        members = [mapped[s] for s in pair if not s.startswith("NegCtrl")]
        if any(m not in known for m in members) or len(set(members)) < len(members):
            return None  # an unmapped gene or a self-pair after the mapping
        return "|".join(sorted(members))  # "" control, "A" single, "A|B" double

    groups = halves.map(label)
    cells, groups = cells[groups.notna()], groups[groups.notna()]
    if "" not in set(groups):
        raise ValueError("no control cells")

    matrix = counts[rows[cells["cell_barcode"]].to_numpy()]
    library = library_sizes(matrix)
    target_sum = median_library_size(library)
    logged = scale_to_total(matrix, library, target_sum)
    logged.data = np.log1p(logged.data)
    codes, names = pd.factorize(groups, sort=True)
    member = sparse.csr_matrix(
        (np.ones(len(codes)), (codes, np.arange(len(codes)))),
        shape=(len(names), len(codes)),
    )
    sizes = np.asarray(member.sum(axis=1)).ravel()
    profiles = (member @ logged).toarray() / sizes[:, None]
    index = {name: i for i, name in enumerate(names)}

    singles = [n for n in names if n and "|" not in n]
    doubles = [n.split("|") for n in names if "|" in n]
    complete = sorted((a, b) for a, b in doubles if a in index and b in index)
    fit = profiles[[index[""], *(index[s] for s in singles)]]
    if len(fit) <= N_COMPONENTS:
        raise ValueError(
            f"{len(fit)} single and control profiles; the PCA needs more than "
            f"{N_COMPONENTS}"
        )
    _, spread, components = np.linalg.svd(fit - fit.mean(axis=0), full_matrices=False)
    components = components[:N_COMPONENTS]
    residual = np.stack(
        [
            profiles[index[f"{a}|{b}"]]
            - profiles[index[a]]
            - profiles[index[b]]
            + profiles[index[""]]
            for a, b in complete
        ]
    )
    keys = pd.DataFrame(complete, columns=["gene_a", "gene_b"])
    keys.attrs = {
        "source": "Norman2019_GSE133344",
        "model_id": K562,
        "target_sum": float(target_sum),
        "cells": int(len(cells)),
        "control_cells": int(sizes[index[""]]),
        "singles": len(singles),
        "doubles": len(complete),
        "doubles_without_singles": len(doubles) - len(complete),
        "unmapped_symbols": unmapped,
        "pca_variance_share": float(
            (spread[:N_COMPONENTS] ** 2).sum() / (spread**2).sum()
        ),
    }
    return keys, (residual @ components.T).astype(np.float32)
