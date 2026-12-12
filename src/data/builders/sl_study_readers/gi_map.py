"""Reader of the HAP1 genome-scale GI map of Billmann et al. (Cell 2026, PMC13281610;
Mendeley Data 10.17632/bpcpfns6vb.3). Data S4 holds the complete dataset as matrices of
17,804 TKOv3 library genes x 298 query screens (222 query knockout lines, 50 of them
with 2 to 8 replicate screens): ``qGI_scores`` and ``qGI_FDR``, and the study's own GI
calls at its standard rule (|qGI| > 0.3 and FDR < 0.1) in ``CALLS``.

Each query screen is one anchor list, as ``Aregger2020`` (the same lab and platform):
``gene_a`` the query gene, ``gene_b`` the library gene, ``score`` the qGI score (lower
is a negative GI), ``fdr`` its FDR, and the label 1 where the study's sheet of calls
lists the row with a score below 0, else 0. A row without a finite qGI score is
dropped. The builder drops the rows of a pair that another study labels in HAP1
(``build_sl_study_benchmark.SUPPLEMENTS``; SL protocol §23)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.builders.sl_study_readers.core_screens import COLUMNS

STUDY = "Billmann2026"
#: Data S4 (Mendeley "Data S4_HAP1 genetic interaction dataset.xlsx"; mmc5.xlsx of the
#: PMC supplement zip), SHA-256
#: c3eefaf6e8fe248dd446d4e4ecbb4e0d94b29d347398510c9b542f8f8c48bf06.
FILE = "sl_studies/raw/Billmann2026/Data_S4_HAP1_genetic_interaction_dataset.xlsx"
SHEET = "qGI_scores"
FDR_SHEET = "qGI_FDR"
ARRAY = "Gene.symbol"
CALLS = "pairwise GI_Complete dataset"
CALL_COLUMNS = ["library_gene", "query_screen"]
#: A query screen column: "<query gene>_<screen number>_<min|rich medium>".
QUERY = re.compile(r"^(?P<gene>.+)_\d{3}_(?:min|rich)$")


def _long(path: Path, sheet: str, value: str) -> pd.DataFrame:
    """A matrix sheet as one row per library gene and query screen."""
    matrix = pd.read_excel(path, sheet_name=sheet)
    if matrix.columns[0] != ARRAY:
        raise ValueError(f"{path}: the first column is {matrix.columns[0]!r}")
    bad = [c for c in matrix.columns[1:] if not QUERY.match(str(c))]
    if bad:
        raise ValueError(f"{path}: {len(bad)} columns are no query screen: {bad[:5]}")
    return matrix.melt(id_vars=ARRAY, var_name="screen", value_name=value)


def _called(path: Path, long: pd.DataFrame) -> np.ndarray:
    """Which rows of ``long`` the study's sheet of calls lists."""
    calls = pd.read_excel(path, sheet_name=CALLS, usecols=CALL_COLUMNS, dtype=str)
    rows = pd.MultiIndex.from_arrays([long[ARRAY].astype(str), long["screen"]])
    is_called = rows.isin(pd.MultiIndex.from_frame(calls[CALL_COLUMNS]))
    if rows.has_duplicates or calls.duplicated().any() or is_called.sum() != len(calls):
        raise ValueError(
            f"{path}: {len(calls)} rows in {CALLS!r}, {int(is_called.sum())} of "
            f"them a distinct finite row of {SHEET!r}"
        )
    return is_called


def read_Billmann2026(raw: Path) -> pd.DataFrame:
    path = Path(raw) / FILE
    long = _long(path, SHEET, "qgi")
    fdr = _long(path, FDR_SHEET, "fdr")
    if not long[[ARRAY, "screen"]].equals(fdr[[ARRAY, "screen"]]):
        raise ValueError(f"{path}: {FDR_SHEET!r} has other rows than {SHEET!r}")
    long = long.assign(
        qgi=pd.to_numeric(long["qgi"], errors="coerce"),
        fdr=pd.to_numeric(fdr["fdr"], errors="coerce"),
    )
    long = long[np.isfinite(long["qgi"])]
    sl = _called(path, long) & (long["qgi"] < 0).to_numpy()
    screen = long["screen"].astype(str)
    query = screen.map({c: QUERY.match(c)["gene"] for c in screen.unique()})
    out = pd.DataFrame(
        {
            "study_id": STUDY,
            "list_id": f"{STUDY}|HAP1|" + screen,
            "line": "HAP1",
            "anchor_gene": query,
            "anchor_genotype": query + "-KO vs parental, screen " + screen,
            "gene_a": query,
            "gene_b": long[ARRAY].astype(str),
            "score": long["qgi"].astype(float),
            "fdr": long["fdr"].astype(float),
            "label": pd.array(sl.astype(np.int8), dtype="Int8"),
            "unlabelled_reason": "",
        }
    )
    return out[list(COLUMNS)].reset_index(drop=True)
