"""Head S1's main source: the HAP1 genome-scale GI map of Billmann et al. (Cell 2026,
PMC13281610; Mendeley Data 10.17632/bpcpfns6vb.3). Data S4 holds the complete dataset as
matrices of 17,804 TKOv3 library genes x 298 query screens (222 query knockout lines,
50 of them with 2 to 8 replicate screens). A qGI score below zero is a negative GI
(less double-mutant fitness than expected), so ``y = -qGI`` is positive for SL. The
replicate screens of a query, the two orientations of a pair measured both ways and the
aliases of one gene become one row (``canonical_pairs``).

``called`` (GI-definition design ``docs/specs/2026-12-10-sl-gi-definition-design.md``
§5.3, local) keeps the score of a pair only where the study itself calls a GI: the sheet
``CALLS`` lists the 131,680 screen rows that pass its standard rule (|qGI| > 0.3 and
FDR < 0.1), of 5.3 million. A pair with no called screen row has the target 0, because
a table of the called rows alone has no pair without an interaction.

``label_rows`` (the same design, §5.7) gives the screens as rows of the SL benchmark's
label table, one anchor list for each query screen as ``Aregger2020``: the label is 1
where the study calls a negative GI at its standard rule, else 0."""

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
#: The study's own GI calls at its standard rule, one row per library gene and screen.
CALLS = "pairwise GI_Complete dataset"
CALL_COLUMNS = ["library_gene", "query_screen"]
#: A query screen column: "<query gene>_<screen number>_<min|rich medium>".
QUERY = re.compile(r"^(?P<gene>.+)_\d{3}_(?:min|rich)$")
MODEL_ID = "ACH-002475"  # HAP1, a training line of the SL split
STUDY = "Billmann2026"
FDR_SHEET = "qGI_FDR"
#: The columns of the SL benchmark's label table (``build_sl_screen_benchmark``).
LABEL_COLUMNS = [
    "list_id", "gene_a", "gene_b", "study_id", "line", "anchor_gene",
    "anchor_genotype", "score", "fdr", "label", "unlabelled_reason", "design",
    "condition", "model_id", "screen_gene_a", "screen_gene_b", "n_constructs",
]  # fmt: skip


def _long(root: Path, sheet: str, value: str) -> tuple[pd.DataFrame, list[str]]:
    """A matrix sheet as one row per library gene and query screen, and the screens."""
    matrix = pd.read_excel(Path(root) / FILE, sheet_name=sheet)
    if matrix.columns[0] != ARRAY:
        raise ValueError(
            f"{FILE}: the first column is {matrix.columns[0]!r}, not {ARRAY}"
        )
    screens = list(matrix.columns[1:])
    bad = [c for c in screens if not QUERY.match(str(c))]
    if bad:
        raise ValueError(f"{FILE}: {len(bad)} columns are no query screen: {bad[:5]}")
    return matrix.melt(id_vars=ARRAY, var_name="screen", value_name=value), screens


def _called(root: Path, long: pd.DataFrame) -> np.ndarray:
    """Which rows of ``long`` the study's sheet of calls lists."""
    calls = pd.read_excel(
        Path(root) / FILE, sheet_name=CALLS, usecols=CALL_COLUMNS, dtype=str
    )
    rows = pd.MultiIndex.from_arrays([long[ARRAY].astype(str), long["screen"]])
    is_called = rows.isin(pd.MultiIndex.from_frame(calls[CALL_COLUMNS]))
    if rows.has_duplicates or calls.duplicated().any() or is_called.sum() != len(calls):
        raise ValueError(
            f"{FILE}: {len(calls)} rows in {CALLS!r}, {int(is_called.sum())} of "
            f"them a distinct finite row of {SHEET!r}"
        )
    return is_called


def read_billmann(
    root: Path,
    mapper: Callable[[str], str],
    genes: Collection[str],
    holdout: Collection[str],
    split_path: Path,
    models_path: Path,
    identities_path: Path,
    called: bool = False,
) -> pd.DataFrame:
    """The HAP1 GI table (source ``S1``): ``y = -qGI``, robust-scaled on the pairs
    without a ``holdout`` gene. ``attrs`` adds the file, the screen and query counts
    and the raw row count to those of ``canonical_pairs``. With ``called``, ``y`` is 0
    for a pair that no screen calls at the study's standard rule (``attrs``: the
    called screen rows and pairs, the called pairs with ``y`` above 0)."""
    guard_lines([MODEL_ID], split_path, models_path, identities_path)
    long, screens = _long(root, SHEET, "qgi")
    long = long[np.isfinite(pd.to_numeric(long["qgi"], errors="coerce"))]
    is_called = _called(root, long) if called else np.ones(len(long), dtype=bool)
    query = {c: QUERY.match(str(c))["gene"] for c in screens}
    frame = pd.DataFrame(
        {
            "gene_a": long["screen"].map(query),
            "gene_b": long[ARRAY].astype(str),
            "y": -long["qgi"].astype(float),
            # the share of a pair's screen rows that the study calls (1 without called)
            "weight": is_called.astype(float),
            "source": "S1",
            "study": STUDY,
            "model_id": MODEL_ID,
        }
    ).reset_index(drop=True)
    out = canonical_pairs(frame, mapper, genes)
    held = set(holdout)
    fit = ~(out["gene_a"].isin(held) | out["gene_b"].isin(held))
    out["y"] = robust_z(out["y"].to_numpy(), fit.to_numpy(), None)
    if called:
        kept = out["weight"] > 0
        out["y"] = out["y"].where(kept, 0.0)
        out.attrs.update(
            called_screen_rows=int(is_called.sum()),
            called_pairs=int(kept.sum()),
            called_pairs_sl=int((kept & (out["y"] > 0)).sum()),
        )
    out["weight"] = 1.0
    out.attrs.update(
        file=FILE,
        sheet=SHEET,
        screens=len(screens),
        queries=len(set(query.values())),
        raw_rows=len(frame),
    )
    return out


def label_rows(
    root: Path,
    mapper: Callable[[str], str],
    split_path: Path,
    models_path: Path,
    identities_path: Path,
) -> pd.DataFrame:
    """The HAP1 screens as training rows of the SL benchmark (``LABEL_COLUMNS``): one
    anchor list for each query screen, ``gene_a`` the query gene and ``gene_b`` the
    library gene (both named by ``mapper``), ``score`` the qGI score (lower is SL) and
    ``label`` 1 where the study's sheet of calls lists the row with a score below 0
    (a negative GI at |qGI| > 0.3 and FDR < 0.1), else 0. A row whose two genes are
    one gene is dropped, and a library gene has one row in a list (the first)."""
    guard_lines([MODEL_ID], split_path, models_path, identities_path)
    long, _ = _long(root, SHEET, "qgi")
    fdr, _ = _long(root, FDR_SHEET, "fdr")
    if not long[[ARRAY, "screen"]].equals(fdr[[ARRAY, "screen"]]):
        raise ValueError(f"{FILE}: {FDR_SHEET!r} has other rows than {SHEET!r}")
    long = long.assign(
        qgi=pd.to_numeric(long["qgi"], errors="coerce"),
        fdr=pd.to_numeric(fdr["fdr"], errors="coerce"),
    )
    long = long[np.isfinite(long["qgi"])]
    sl = _called(root, long) & (long["qgi"] < 0).to_numpy()
    screen, library = long["screen"].astype(str), long[ARRAY].astype(str)
    query = screen.map({c: QUERY.match(c)["gene"] for c in screen.unique()})
    name = {g: mapper(g) for g in pd.unique(pd.concat([query, library]))}
    out = pd.DataFrame(
        {
            "list_id": f"{STUDY}|HAP1|" + screen,
            "gene_a": query.map(name),
            "gene_b": library.map(name),
            "study_id": STUDY,
            "line": "HAP1",
            "anchor_gene": query.map(name),
            "anchor_genotype": query + "-KO vs parental, screen " + screen,
            "score": long["qgi"],
            "fdr": long["fdr"],
            "label": pd.array(sl.astype(np.int8), dtype="Int8"),
            "unlabelled_reason": "",
            "design": "anchor",
            "condition": "genetic",
            "model_id": MODEL_ID,
            "screen_gene_a": query,
            "screen_gene_b": library,
            "n_constructs": 1,
        }
    )[LABEL_COLUMNS]
    out = out[out["gene_a"] != out["gene_b"]].drop_duplicates(["list_id", "gene_b"])
    return out.reset_index(drop=True)
