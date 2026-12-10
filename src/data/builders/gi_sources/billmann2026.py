"""Head S1's main source: the HAP1 genome-scale GI map of Billmann et al. (Cell 2026,
PMC13281610; Mendeley Data 10.17632/bpcpfns6vb.3). Data S4 holds the complete dataset as
matrices of 17,804 TKOv3 library genes x 298 query screens (222 query knockout lines,
50 of them with 2 to 8 replicate screens). A qGI score below zero is a negative GI
(less double-mutant fitness than expected), so ``y = -qGI`` is positive for SL. The
replicate screens of a query, the two orientations of a pair measured both ways and the
aliases of one gene become one row (``canonical_pairs``)."""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.builders.gi_sources.common import canonical_pairs, guard_lines, robust_z

#: Data S4 (Mendeley "Data S4_HAP1 genetic interaction dataset.xlsx"; mmc5.xlsx of the
#: PMC supplement zip), SHA-256
#: c3eefaf6e8fe248dd446d4e4ecbb4e0d94b29d347398510c9b542f8f8c48bf06.
FILE = "Data_S4_HAP1_genetic_interaction_dataset.xlsx"
#: The qGI matrix: one row per library (array) gene, one column per query screen. The
#: sheet "qGI_FDR" has the same layout; the data have no P-value table.
SHEET = "qGI_scores"
ARRAY = "Gene.symbol"
#: A query screen column: "<query gene>_<screen number>_<min|rich medium>".
QUERY = re.compile(r"^(?P<gene>.+)_\d{3}_(?:min|rich)$")
MODEL_ID = "ACH-002475"  # HAP1, a training line of the SL split
STUDY = "Billmann2026"


def read_billmann(
    root: Path,
    mapper: Callable[[str], str],
    genes: Collection[str],
    holdout: Collection[str],
    split_path: Path,
    models_path: Path,
    identities_path: Path,
) -> pd.DataFrame:
    """The HAP1 GI table (source ``S1``): ``y = -qGI``, robust-scaled on the pairs
    without a ``holdout`` gene. ``attrs`` adds the file, the screen and query counts
    and the raw row count to those of ``canonical_pairs``."""
    guard_lines([MODEL_ID], split_path, models_path, identities_path)
    matrix = pd.read_excel(Path(root) / FILE, sheet_name=SHEET)
    if matrix.columns[0] != ARRAY:
        raise ValueError(
            f"{FILE}: the first column is {matrix.columns[0]!r}, not {ARRAY}"
        )
    screens = list(matrix.columns[1:])
    bad = [c for c in screens if not QUERY.match(str(c))]
    if bad:
        raise ValueError(f"{FILE}: {len(bad)} columns are no query screen: {bad[:5]}")
    long = matrix.melt(id_vars=ARRAY, var_name="screen", value_name="qgi")
    long = long[np.isfinite(pd.to_numeric(long["qgi"], errors="coerce"))]
    query = {c: QUERY.match(str(c))["gene"] for c in screens}
    frame = pd.DataFrame(
        {
            "gene_a": long["screen"].map(query),
            "gene_b": long[ARRAY].astype(str),
            "y": -long["qgi"].astype(float),
            "weight": 1.0,
            "source": "S1",
            "study": STUDY,
            "model_id": MODEL_ID,
        }
    ).reset_index(drop=True)
    out = canonical_pairs(frame, mapper, genes)
    held = set(holdout)
    fit = ~(out["gene_a"].isin(held) | out["gene_b"].isin(held))
    out["y"] = robust_z(out["y"].to_numpy(), fit.to_numpy(), None)
    out.attrs.update(
        file=FILE,
        sheet=SHEET,
        screens=len(screens),
        queries=len(set(query.values())),
        raw_rows=len(frame),
    )
    return out
