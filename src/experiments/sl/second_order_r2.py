"""Revision 2 helpers for second-order SL channels: mechanism stratification and
BH-FDR."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from typing import Any, Final

import numpy as np
import pandas as pd

from src.experiments.sl.gene_in_line import as_float16

STRATUM_COMB_PARALOG: Final[int] = 0
STRATUM_COMB_OTHER: Final[int] = 1
STRATUM_ANCHOR: Final[int] = 2
STRATUM_CODES: Final[tuple[int, int, int]] = (
    STRATUM_COMB_PARALOG,
    STRATUM_COMB_OTHER,
    STRATUM_ANCHOR,
)


def key_strata(keys: pd.DataFrame, reference: Any) -> np.ndarray:
    """Return integer stratum codes for each row of ``keys``.

    Codes:
        ``0`` = ``comb_paralog`` (combinatorial pair whose genes are symmetric
        paralogs in ``reference.paralogs``)
        ``1`` = ``comb_other`` (any other combinatorial pair)
        ``2`` = ``anchor`` (anchor pair, regardless of paralog status)
    """
    required = {"gene_a", "gene_b", "combinatorial"}
    missing = required - set(keys.columns)
    if missing:
        raise ValueError(f"keys missing required columns: {sorted(missing)}")
    if len(keys) == 0:
        return np.empty(0, dtype=np.int64)

    from src.experiments.sl.second_order import _paralog_sets

    paralogs = _paralog_sets(reference)
    ga_list = keys["gene_a"].fillna("").astype(str).tolist()
    gb_list = keys["gene_b"].fillna("").astype(str).tolist()
    comb_list = keys["combinatorial"].to_numpy(dtype=bool).tolist()

    codes: list[int] = []
    for ga, gb, comb in zip(ga_list, gb_list, comb_list, strict=True):
        if not comb:
            codes.append(STRATUM_ANCHOR)
        elif gb in paralogs.get(ga, ()) or ga in paralogs.get(gb, ()):
            codes.append(STRATUM_COMB_PARALOG)
        else:
            codes.append(STRATUM_COMB_OTHER)
    return np.array(codes, dtype=np.int64)


def stratify_channel(
    raw_fn: Callable[[str], np.ndarray],
    keys: pd.DataFrame,
    reference: Any,
    centring_lines: Sequence[str],
    out_lines: Sequence[str],
    *,
    strata: Sequence[int] = STRATUM_CODES,
    lines_without_value: Collection[str] = (),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Expand a ``(pairs, d)`` raw channel into ``(out_lines, pairs, len(strata) * d)``.

    Each stratum block is masked to ``0.0`` outside its stratum, centred per pair on
    ``centring_lines`` (excluding ``lines_without_value``), and divided by that
    stratum's own global SD (``ddof=0``) over non-constant pairs on those lines.
    Lines in ``lines_without_value`` receive ``0.0`` after centring and never enter
    the centring mean or stratum SDs.
    """
    if not centring_lines:
        raise ValueError("centring_lines must not be empty")
    strata_tuple = tuple(int(s) for s in strata)
    if not strata_tuple:
        raise ValueError("strata must not be empty")
    if len(set(strata_tuple)) != len(strata_tuple):
        raise ValueError(f"duplicate strata: {strata_tuple}")
    unknown_strata = [s for s in strata_tuple if s not in STRATUM_CODES]
    if unknown_strata:
        raise ValueError(f"unknown stratum codes: {unknown_strata}")

    without_value = set(lines_without_value)
    effective_centring = [m for m in centring_lines if m not in without_value]
    if not effective_centring:
        raise ValueError("centring_lines must contain at least one line with values")

    from src.experiments.sl.second_order import _read_raw

    code = key_strata(keys, reference)
    n_keys = len(keys)

    shape: tuple[int, int] | None = None
    count: np.ndarray | None = None
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None
    for model_id in effective_centring:
        arr = _read_raw(raw_fn, model_id, shape)
        if shape is None:
            if arr.shape[0] != n_keys:
                raise ValueError(
                    f"{model_id}: {arr.shape[0]} rows != {n_keys} pair keys"
                )
            shape = (arr.shape[0], arr.shape[1])
            count = np.zeros(shape, dtype=np.int64)
            mean = np.zeros(shape, dtype=np.float64)
            m2 = np.zeros(shape, dtype=np.float64)
        assert count is not None and mean is not None and m2 is not None
        valid = ~np.isnan(arr)
        if not valid.any():
            continue
        count[valid] += 1
        delta = arr[valid] - mean[valid]
        mean[valid] += delta / count[valid]
        delta2 = arr[valid] - mean[valid]
        m2[valid] += delta * delta2

    assert shape is not None
    assert count is not None and mean is not None and m2 is not None
    pairs, width = shape
    varying = m2 > 0.0

    sd_by_stratum: dict[int, np.ndarray] = {}
    scale_by_stratum: dict[int, np.ndarray] = {}
    varying_by_stratum: dict[int, np.ndarray] = {}
    const_by_stratum: dict[int, int] = {}
    for s in strata_tuple:
        mask_s = code == s
        varying_s = varying & mask_s[:, None]
        m2_sum = np.where(varying_s, m2, 0.0).sum(axis=0)
        n_sum = np.where(varying_s, count, 0).sum(axis=0)
        sd_s = np.sqrt(
            np.divide(
                m2_sum, n_sum, out=np.zeros(width, dtype=np.float64), where=n_sum > 0
            )
        )
        sd_by_stratum[s] = sd_s
        scale_by_stratum[s] = np.where(sd_s > 0.0, sd_s, 1.0)
        varying_by_stratum[s] = varying_s
        const_by_stratum[s] = int((~varying[mask_s]).all(axis=1).sum())

    out_width = len(strata_tuple) * width
    out = np.empty((len(out_lines), pairs, out_width), dtype=np.float16)
    for i, model_id in enumerate(out_lines):
        if model_id in without_value:
            out[i] = 0.0
            continue
        arr = _read_raw(raw_fn, model_id, shape)
        not_nan = ~np.isnan(arr)
        for block_idx, s in enumerate(strata_tuple):
            valid = varying_by_stratum[s] & not_nan
            scaled = np.where(valid, (arr - mean) / scale_by_stratum[s], 0.0)
            start = block_idx * width
            out[i, :, start : start + width] = as_float16(scaled, model_id)

    active_mask = np.isin(code, strata_tuple)
    active_varying = varying & active_mask[:, None]
    report: dict[str, Any] = {
        "sd": [float(v) for s in strata_tuple for v in sd_by_stratum[s]],
        "constant_pairs": int((~active_varying).all(axis=1).sum()),
        "strata": [int(s) for s in strata_tuple],
        "stratum_sd": {
            str(s): [float(v) for v in sd_by_stratum[s]] for s in strata_tuple
        },
        "stratum_constant_pairs": {str(s): const_by_stratum[s] for s in strata_tuple},
        "stratum_pairs": {str(s): int((code == s).sum()) for s in strata_tuple},
    }
    return out, report


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Vectorized Benjamini-Hochberg FDR q-values preserving NaN positions."""
    p = np.asarray(p_values, dtype=np.float64)
    if np.isinf(p).any():
        raise ValueError("p_values must not contain infinite values")
    valid = ~np.isnan(p)
    out = np.full(p.shape, np.nan, dtype=np.float64)
    m = int(valid.sum())
    if m == 0:
        return out
    pv = p[valid]
    if ((pv < 0.0) | (pv > 1.0)).any():
        raise ValueError("p_values must lie in [0, 1]")
    order = np.argsort(pv, kind="mergesort")
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw = pv[order] * (m / ranks)
    q_sorted = np.minimum(np.minimum.accumulate(raw[::-1])[::-1], 1.0)
    q_valid = np.empty(m, dtype=np.float64)
    q_valid[order] = q_sorted
    out[valid] = q_valid
    return out
