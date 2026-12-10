"""What every GI reader shares: the table columns, the pair canonicalisation, the
robust scale, the fixed gene holdout and the guard that keeps validation and test
lines (and their patient siblings) out of every GI table."""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.depmap import read_models

#: A GI table. ``y`` is positive for SL (a negative GI, ``y = -epsilon``). On a
#: combinatorial row ``gene_a < gene_b``; ``model_id`` is a DepMap ModelID (or a
#: ``line_id`` of the identity table), or "" for a non-human source or an unannotated
#: line.
GI_COLUMNS = ["gene_a", "gene_b", "y", "weight", "source", "study", "model_id"]
#: The smallest scale a screen may have.
MIN_SCALE = 1e-6
_KEY = ["gene_a", "gene_b", "source", "study", "model_id"]


def canonical_pairs(
    frame: pd.DataFrame, mapper: Callable[[str], str], genes: Collection[str]
) -> pd.DataFrame:
    """Unordered pairs of ``frame`` (``GI_COLUMNS``, published symbols): each symbol
    mapped by ``mapper``; rows with a mapped symbol outside ``genes`` and self-pairs
    dropped, and rows with a non-finite ``y``; the pair genes sorted; ``y`` and
    ``weight`` the mean within each orientation (aliases, replicates), then the mean of
    the two orientations. ``attrs`` records ``orientation_pearson`` (the
    Pearson of ``y`` between the two orientations of the pairs measured in both; NaN
    below 3 such pairs) and the dropped row counts."""
    if list(frame.columns) != GI_COLUMNS:
        raise ValueError(f"a GI table has the columns {GI_COLUMNS}")
    known = set(genes)
    symbols = pd.unique(pd.concat([frame["gene_a"], frame["gene_b"]]))
    mapped = {symbol: mapper(symbol) for symbol in symbols}
    out = frame.assign(
        gene_a=frame["gene_a"].map(mapped), gene_b=frame["gene_b"].map(mapped)
    )
    inside = out["gene_a"].isin(known) & out["gene_b"].isin(known)
    distinct = out["gene_a"] != out["gene_b"]
    finite = np.isfinite(out["y"].to_numpy(dtype=np.float64))
    out = out[inside & distinct & finite]
    swap = out["gene_a"] > out["gene_b"]
    out = out.assign(
        gene_a=out["gene_a"].where(~swap, out["gene_b"]),
        gene_b=out["gene_b"].where(~swap, out["gene_a"]),
        swap=swap,
    )
    sides = out.groupby([*_KEY, "swap"])[["y", "weight"]].mean()
    by_side = sides["y"].unstack("swap")
    both = by_side.dropna() if by_side.shape[1] == 2 else by_side.iloc[:0]
    pearson = (
        float(np.corrcoef(both[False], both[True])[0, 1]) if len(both) >= 3 else np.nan
    )
    result = sides.groupby(_KEY, sort=True).mean().reset_index()[GI_COLUMNS]
    result.attrs = {
        **frame.attrs,
        "orientation_pearson": pearson,
        "dropped_unmapped": int((~inside).sum()),
        "dropped_self_pairs": int((inside & ~distinct).sum()),
        "dropped_non_finite": int((inside & distinct & ~finite).sum()),
    }
    return result


def robust_z(
    values: np.ndarray, fit_mask: np.ndarray, clip: float | None
) -> np.ndarray:
    """``(x - median) / scale`` with the median and scale of the finite fit rows. The
    scale is 1.4826 MAD (a standard deviation for a normal), else IQR / 1.349, else
    the SD, the first above ``MIN_SCALE``; ``clip`` bounds the result."""
    values = np.asarray(values, dtype=np.float64)
    fit = values[np.asarray(fit_mask, dtype=bool) & np.isfinite(values)]
    if fit.size == 0:
        raise ValueError("robust_z: no finite fit rows")
    median = np.median(fit)
    q75, q25 = np.percentile(fit, [75, 25])
    for scale in (1.4826 * np.median(np.abs(fit - median)), (q75 - q25) / 1.349):
        if scale > MIN_SCALE:
            break
    else:
        scale = np.std(fit)
        if scale <= MIN_SCALE:
            raise ValueError("robust_z: the fit rows are flat (every scale <= 1e-6)")
    out = (values - median) / scale
    return out if clip is None else np.clip(out, -clip, clip)


def gene_holdout(genes: Sequence[str], share: float, seed: int) -> frozenset[str]:
    """A fixed ``share`` of the distinct ``genes`` for a seed (the same set at each
    call, whatever the order of ``genes``)."""
    if not 0.0 < share < 1.0:
        raise ValueError("gene_holdout: share is in (0, 1)")
    ordered = sorted(set(genes))
    count = round(share * len(ordered))
    order = np.random.default_rng(seed).permutation(len(ordered))[:count]
    return frozenset(ordered[i] for i in order)


def guard_lines(
    model_ids: Iterable[str],
    split_path: Path,
    models_path: Path,
    identities_path: Path,
) -> None:
    """Raise ``ValueError`` when a line of ``model_ids`` is a validation or test line
    of the SL split, or shares a patient (DepMap Model.csv and the line identity table,
    as in ``build_sl_split``) with one, or is not in either table. "" (no line)
    passes."""
    split = json.loads(Path(split_path).read_text())
    patients = read_models(models_path, identities_path)["patient_id"]
    held = set(split["val"]) | set(split["test"])
    unknown = sorted(held - set(patients.index))
    if unknown:
        raise ValueError(f"held-out lines without a patient: {unknown[:5]}")
    held_patients = {patients[m]: m for m in sorted(held)}
    lines = sorted(set(model_ids) - {""})
    unknown = sorted(set(lines) - set(patients.index))
    if unknown:
        raise ValueError(
            f"{len(unknown)} GI line(s) in neither Model.csv nor the identity table "
            f"(a patient sibling cannot be ruled out): {unknown[:5]}"
        )
    for line in lines:
        if line in held:
            raise ValueError(f"GI row on the held-out SL line {line}")
        if patients[line] in held_patients:
            raise ValueError(
                f"GI row on {line}, which shares patient {patients[line]} with the "
                f"held-out SL line {held_patients[patients[line]]}"
            )
