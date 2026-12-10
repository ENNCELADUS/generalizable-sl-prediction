"""The single-gene expression responses of K-562 in the genome-wide Perturb-seq of
Replogle et al. (Cell 2022; figshare 20029387, CRISPRi). The file holds each cell's
expression as a z-score against the non-targeting cells of its gem group, so the mean
over the cells of one perturbation is that perturbation's response profile (the
study's normalized pseudobulk). Data card: ``docs/data/replogle-k562-gwps.md``."""

from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path

import anndata as ad
import numpy as np

#: 1,989,578 cells x 8,248 genes, dense float32 (65.8 GB).
FILE = "K562_gwps_normalized_singlecell_01.h5ad"
K562 = "ACH-000551"
#: The column of ``obs`` with the target gene's symbol, and of ``var`` with a gene's.
TARGET, SYMBOL = "gene", "gene_name"
#: Cells read at one time (a dense row is 33 kB).
CHUNK = 1024


def read_profiles(
    path: Path, mapper: Callable[[str], str], genes: Collection[str]
) -> dict[str, np.ndarray]:
    """The response profile of each perturbed gene of ``genes`` (symbols mapped by
    ``mapper``; the cells of the aliases of one gene are one perturbation):
    ``perturbations`` (sorted symbols), ``measured`` (the mapped symbol of each
    expression column), ``profiles`` (perturbations x columns, float32) and ``cells``
    (the cell count of each perturbation)."""
    backed = ad.read_h5ad(path, backed="r")
    try:
        target = backed.obs[TARGET].astype(str)
        mapped = {symbol: mapper(symbol) for symbol in target.unique()}
        target = target.map(mapped).to_numpy()
        measured = np.array([mapper(s) for s in backed.var[SYMBOL].astype(str)])
        perturbations = np.array(sorted(set(target) & set(genes)))
        if len(perturbations) == 0:
            raise ValueError(f"{path}: no perturbation of the genes asked for")
        rows = np.flatnonzero(np.isin(target, perturbations))  # increasing
        code = np.searchsorted(perturbations, target[rows])
        total = np.zeros((len(perturbations), backed.n_vars), dtype=np.float64)
        for start in range(0, len(rows), CHUNK):
            part = np.asarray(backed.X[rows[start : start + CHUNK]], dtype=np.float64)
            np.add.at(total, code[start : start + CHUNK], part)
    finally:
        backed.file.close()
    cells = np.bincount(code, minlength=len(perturbations))
    return {
        "perturbations": perturbations,
        "measured": measured,
        "profiles": (total / cells[:, None]).astype(np.float32),
        "cells": cells,
    }
