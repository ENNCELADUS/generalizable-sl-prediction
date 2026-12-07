"""Revision 2 helpers for second-order SL channels: mechanism stratification,
BH-FDR, and FDR-controlled reporter selection (``reporters_v2``)."""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
from scipy.stats import t as scipy_t

from src.experiments.sl.gene_in_line import as_float16

if TYPE_CHECKING:
    from src.experiments.sl.second_order import FitContext, PaddedReporters

log = logging.getLogger(__name__)

STRATUM_COMB_PARALOG: Final[int] = 0
STRATUM_COMB_OTHER: Final[int] = 1
STRATUM_ANCHOR: Final[int] = 2
STRATUM_CODES: Final[tuple[int, int, int]] = (
    STRATUM_COMB_PARALOG,
    STRATUM_COMB_OTHER,
    STRATUM_ANCHOR,
)
STRATUM_NAMES: Final[tuple[tuple[str, int], ...]] = (
    ("comb_paralog", STRATUM_COMB_PARALOG),
    ("comb_other", STRATUM_COMB_OTHER),
    ("anchor", STRATUM_ANCHOR),
)
REPORTER_V2_SOURCES: Final[tuple[str, ...]] = (
    "total",
    "cocomplex_both",
    "joint_928",
    "silenced_fdr",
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


def _pearson_matrix_with_n(
    x: np.ndarray, y: np.ndarray, *, min_obs: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise Pearson correlation and exact jointly-finite observation counts
    between columns of ``x`` (n, p) and columns of ``y`` (n, q)."""
    n_rows, p = x.shape
    q = y.shape[1]
    if n_rows < min_obs or p == 0 or q == 0:
        return (
            np.full((p, q), np.nan, dtype=np.float64),
            np.zeros((p, q), dtype=np.int32),
        )
    if np.isfinite(x).all() and np.isfinite(y).all():
        xc = x - x.mean(axis=0, keepdims=True)
        yc = y - y.mean(axis=0, keepdims=True)
        xn = np.linalg.norm(xc, axis=0)
        yn = np.linalg.norm(yc, axis=0)
        x_ok = xn > 1e-12
        y_ok = yn > 1e-12
        xc_n = np.divide(xc, xn, out=np.zeros_like(xc), where=x_ok)
        yc_n = np.divide(yc, yn, out=np.zeros_like(yc), where=y_ok)
        corr = xc_n.T @ yc_n
        np.clip(corr, -1.0, 1.0, out=corr)
        corr[~x_ok, :] = np.nan
        corr[:, ~y_ok] = np.nan
        n_obs = np.full((p, q), n_rows, dtype=np.int32)
        return corr, n_obs

    mx = np.isfinite(x).astype(np.float64)
    my = np.isfinite(y).astype(np.float64)
    nx = mx.sum(axis=0)
    ny = my.sum(axis=0)
    x_mean = np.divide(
        np.where(mx > 0.0, x, 0.0).sum(axis=0),
        nx,
        out=np.zeros(p, dtype=np.float64),
        where=nx > 0.0,
    )
    y_mean = np.divide(
        np.where(my > 0.0, y, 0.0).sum(axis=0),
        ny,
        out=np.zeros(q, dtype=np.float64),
        where=ny > 0.0,
    )
    xc = np.where(mx > 0.0, x - x_mean, 0.0)
    yc = np.where(my > 0.0, y - y_mean, 0.0)
    n = mx.T @ my
    n_obs = np.rint(n).astype(np.int32)
    sx = xc.T @ my
    sy = mx.T @ yc
    sxx = (xc * xc).T @ my
    syy = mx.T @ (yc * yc)
    sxy = xc.T @ yc
    valid_n = n_obs >= min_obs
    n_safe = np.where(valid_n, n, 1.0)
    cov = sxy - (sx * sy) / n_safe
    vx = sxx - (sx * sx) / n_safe
    vy = syy - (sy * sy) / n_safe
    ok = valid_n & (vx > 1e-12) & (vy > 1e-12)
    denom = np.sqrt(np.where(ok, vx * vy, 1.0))
    corr = np.where(ok, cov / denom, np.nan)
    corr = np.where(ok, np.clip(corr, -1.0, 1.0), np.nan)
    return corr, n_obs


def _pearson_one_sided_p(r: np.ndarray, n_obs: np.ndarray) -> np.ndarray:
    """One-sided Student-t p-value (positive tail) for Pearson correlation ``r``
    on ``n_obs`` jointly observed samples (``df = n_obs - 2``)."""
    r_arr = np.asarray(r, dtype=np.float64)
    df = np.asarray(n_obs, dtype=np.float64) - 2.0
    valid = np.isfinite(r_arr) & np.isfinite(df) & (df >= 1.0)
    out = np.full(r_arr.shape, np.nan, dtype=np.float64)
    if not valid.any():
        return out
    rv = np.clip(r_arr[valid], -1.0, 1.0)
    dfv = df[valid]
    denom = 1.0 - rv * rv
    t_stat = np.empty_like(rv)
    at_bound = denom <= 0.0
    t_stat[at_bound] = np.where(rv[at_bound] >= 0.0, np.inf, -np.inf)
    interior = ~at_bound
    t_stat[interior] = rv[interior] * np.sqrt(dfv[interior] / denom[interior])
    out[valid] = scipy_t.sf(t_stat, dfv)
    return out


def _r_crit_table(max_n: int, fdr: float) -> np.ndarray:
    """Precomputed critical correlation ``r_crit[n]`` for ``0 <= n <= max_n`` such
    that ``_pearson_one_sided_p(r, n) < fdr`` implies ``r >= r_crit[n]``."""
    table = np.full(max_n + 1, 2.0, dtype=np.float64)
    if max_n < 3:
        return table
    ns = np.arange(3, max_n + 1, dtype=np.float64)
    dfs = ns - 2.0
    t_crit = scipy_t.isf(fdr, dfs)
    table[3:] = t_crit / np.sqrt(t_crit * t_crit + dfs)
    return table


def _bh_fdr_sparse(p_sig: np.ndarray, total_m: int) -> np.ndarray:
    """Exact BH-FDR q-values for the ``p < fdr`` subset out of ``total_m`` valid
    hypotheses. Matches dense ``bh_fdr`` on every hypothesis with ``q < fdr``."""
    k = len(p_sig)
    if k == 0 or total_m <= 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(p_sig, kind="mergesort")
    ranks = np.arange(1, k + 1, dtype=np.float64)
    raw = p_sig[order] * (float(total_m) / ranks)
    q_sorted = np.minimum(np.minimum.accumulate(raw[::-1])[::-1], 1.0)
    out = np.empty(k, dtype=np.float64)
    out[order] = q_sorted
    return out


def _joint_928_for_pairs(
    y_fit: np.ndarray,
    y_sel: np.ndarray,
    sel_pos: np.ndarray,
    sel_to_col: Mapping[str, int],
    gene_to_pos: Mapping[str, int],
    paralogs: Mapping[str, set[str]],
    unique_pairs: Sequence[tuple[str, str]],
    *,
    fdr: float,
    joint_min_rho: float,
    joint_min_lines: int,
) -> dict[tuple[str, str], dict[int, float]]:
    """Source 2A (``joint_928``): full-fit-line co-essentiality with BOTH A and B.

    For each pair ``(A, B)``, evaluates ``r_min = min(r_A, r_B)`` with
    ``n_eff = min(n_A, n_B)``, one-sided Student-t p-values, and exact BH-FDR over
    all valid non-excluded selective candidates, keeping ``q < fdr`` and
    ``r_min >= joint_min_rho`` (weight ``r_min``).
    """
    n_fit = y_fit.shape[0]
    n_sel = len(sel_pos)
    if not unique_pairs or n_sel == 0 or n_fit < joint_min_lines:
        return {}

    pair_genes = sorted({g for ga, gb in unique_pairs for g in (ga, gb)})
    pg_to_row = {g: i for i, g in enumerate(pair_genes)}
    pg_cols = [gene_to_pos[g] for g in pair_genes]
    corr_all, n_obs_all = _pearson_matrix_with_n(
        y_fit[:, pg_cols], y_sel, min_obs=joint_min_lines
    )
    valid_mask = np.isfinite(corr_all)

    excl_sel_by_gene: dict[str, frozenset[int]] = {}
    for g in pair_genes:
        excl = {g} | paralogs.get(g, set())
        excl_sel_by_gene[g] = frozenset(sel_to_col[h] for h in excl if h in sel_to_col)

    out: dict[tuple[str, str], dict[int, float]] = {}
    if fdr > 0.5:
        for ga, gb in unique_pairs:
            ra, rb = pg_to_row[ga], pg_to_row[gb]
            excl_cols = excl_sel_by_gene[ga] | excl_sel_by_gene[gb]
            valid = valid_mask[ra] & valid_mask[rb]
            if excl_cols:
                valid = valid.copy()
                valid[list(excl_cols)] = False
            if not valid.any():
                continue
            r_min = np.where(valid, np.minimum(corr_all[ra], corr_all[rb]), np.nan)
            n_eff = np.minimum(n_obs_all[ra], n_obs_all[rb])
            p_vals = _pearson_one_sided_p(r_min, n_eff)
            q_vals = bh_fdr(p_vals)
            keep = np.flatnonzero(
                np.isfinite(q_vals) & (q_vals < fdr) & (r_min >= joint_min_rho)
            )
            if keep.size:
                out[(ga, gb)] = {
                    int(sel_pos[c]): float(r_min[c]) for c in keep.tolist()
                }
        return out

    r_crit = _r_crit_table(n_fit, fdr)
    n_pg = len(pair_genes)
    p_all = np.ones((n_pg, n_sel), dtype=np.float64)
    c_alpha: list[set[int]] = []
    c_rho: list[set[int]] = []
    invalid_cols: list[frozenset[int]] = []
    for r_i in range(n_pg):
        vm = valid_mask[r_i]
        if vm.all():
            invalid_cols.append(frozenset())
        else:
            invalid_cols.append(frozenset(np.flatnonzero(~vm).tolist()))
        row_r = corr_all[r_i]
        row_n = n_obs_all[r_i]
        cand = np.flatnonzero(vm & (row_r >= r_crit[row_n] - 1e-12))
        if cand.size == 0:
            c_alpha.append(set())
            c_rho.append(set())
            continue
        p_cand = _pearson_one_sided_p(row_r[cand], row_n[cand])
        sig = p_cand < fdr
        if not sig.any():
            c_alpha.append(set())
            c_rho.append(set())
            continue
        sig_cols = cand[sig]
        p_all[r_i, sig_cols] = p_cand[sig]
        c_alpha.append(set(sig_cols.tolist()))
        rho_cols = sig_cols[row_r[sig_cols] >= joint_min_rho]
        c_rho.append(set(rho_cols.tolist()))

    for ga, gb in unique_pairs:
        ra, rb = pg_to_row[ga], pg_to_row[gb]
        hits_rho = c_rho[ra] & c_rho[rb]
        if not hits_rho:
            continue
        excl_cols = excl_sel_by_gene[ga] | excl_sel_by_gene[gb]
        if excl_cols:
            hits_rho = hits_rho - excl_cols
            if not hits_rho:
                continue
        inv_a, inv_b = invalid_cols[ra], invalid_cols[rb]
        if not inv_a and not inv_b:
            m = n_sel - len(excl_cols)
        else:
            m = n_sel - len(inv_a | inv_b | excl_cols)
        if m <= 0:
            continue

        hits_arr = np.fromiter(hits_rho, dtype=np.int64, count=len(hits_rho))
        r_min_h = np.minimum(corr_all[ra, hits_arr], corr_all[rb, hits_arr])
        na_h = n_obs_all[ra, hits_arr]
        nb_h = n_obs_all[rb, hits_arr]
        p_h = np.maximum(p_all[ra, hits_arr], p_all[rb, hits_arr])
        diff_h = na_h != nb_h
        if diff_h.any():
            p_h[diff_h] = _pearson_one_sided_p(
                r_min_h[diff_h], np.minimum(na_h[diff_h], nb_h[diff_h])
            )
        if bool((m * p_h < fdr).all()):
            out[(ga, gb)] = {
                int(sel_pos[c]): float(r)
                for c, r in zip(hits_arr.tolist(), r_min_h.tolist(), strict=True)
            }
            continue

        cand_set = c_alpha[ra] & c_alpha[rb]
        if excl_cols:
            cand_set = cand_set - excl_cols
        if not cand_set:
            continue
        cand_arr = np.fromiter(cand_set, dtype=np.int64, count=len(cand_set))
        r_min_c = np.minimum(corr_all[ra, cand_arr], corr_all[rb, cand_arr])
        na_c = n_obs_all[ra, cand_arr]
        nb_c = n_obs_all[rb, cand_arr]
        p_c = np.maximum(p_all[ra, cand_arr], p_all[rb, cand_arr])
        diff_c = na_c != nb_c
        if diff_c.any():
            p_c[diff_c] = _pearson_one_sided_p(
                r_min_c[diff_c], np.minimum(na_c[diff_c], nb_c[diff_c])
            )
        strict = p_c < fdr
        if not strict.any():
            continue
        cand_arr = cand_arr[strict]
        r_min_c = r_min_c[strict]
        p_c = p_c[strict]
        q_c = _bh_fdr_sparse(p_c, m)
        keep = (q_c < fdr) & (r_min_c >= joint_min_rho)
        if keep.any():
            out[(ga, gb)] = {
                int(sel_pos[c]): float(r)
                for c, r in zip(
                    cand_arr[keep].tolist(), r_min_c[keep].tolist(), strict=True
                )
            }
    return out


def _silenced_fdr_for_pairs(
    y_fit: np.ndarray,
    y_sel: np.ndarray,
    sel_pos: np.ndarray,
    sel_to_col: Mapping[str, int],
    gene_to_pos: Mapping[str, int],
    paralogs: Mapping[str, set[str]],
    loss_fit: pd.DataFrame,
    unique_pairs: Sequence[tuple[str, str]],
    *,
    fdr: float,
    silenced_min_rho: float,
    silenced_min_lines: int,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Source 2B (``silenced_fdr``): FDR-controlled co-essentiality on loss lines
    ``S_lost`` with ``|S_lost| >= silenced_min_lines``."""
    n_sel = len(sel_pos)
    if not unique_pairs or n_sel == 0:
        return {}

    loss_cols = set(loss_fit.columns)
    eligible_lost: dict[str, np.ndarray] = {}
    partners_by_lost: dict[str, set[str]] = {}
    for ga, gb in unique_pairs:
        for lost_g, partner_g in ((ga, gb), (gb, ga)):
            if partner_g not in gene_to_pos or lost_g not in loss_cols:
                continue
            if lost_g not in eligible_lost:
                mask = loss_fit[lost_g].to_numpy(dtype=bool)
                eligible_lost[lost_g] = (
                    mask if int(mask.sum()) >= silenced_min_lines else np.empty(0, bool)
                )
            if eligible_lost[lost_g].size:
                partners_by_lost.setdefault(lost_g, set()).add(partner_g)

    if not partners_by_lost:
        return {}

    r_crit = _r_crit_table(y_fit.shape[0], fdr) if fdr <= 0.5 else None
    dir_hits: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for lost_g, partner_set in partners_by_lost.items():
        s_mask = eligible_lost[lost_g]
        partners_g = sorted(partner_set)
        p_cols = [gene_to_pos[h] for h in partners_g]
        corr, n_obs = _pearson_matrix_with_n(
            y_fit[s_mask][:, p_cols], y_sel[s_mask], min_obs=silenced_min_lines
        )
        lost_excl_cols = {
            sel_to_col[g]
            for g in ({lost_g} | paralogs.get(lost_g, set()))
            if g in sel_to_col
        }
        for row_j, partner_g in enumerate(partners_g):
            row_r = corr[row_j]
            row_n = n_obs[row_j]
            excl_cols = lost_excl_cols | {
                sel_to_col[g]
                for g in ({partner_g} | paralogs.get(partner_g, set()))
                if g in sel_to_col
            }
            valid = np.isfinite(row_r)
            if excl_cols:
                valid = valid.copy()
                valid[list(excl_cols)] = False
            m = int(valid.sum())
            if m == 0:
                continue
            if r_crit is not None:
                cand_rho = (
                    valid
                    & (row_r >= silenced_min_rho)
                    & (row_r >= r_crit[row_n] - 1e-12)
                )
                if not cand_rho.any():
                    continue
                sig_idx = np.flatnonzero(valid & (row_r >= r_crit[row_n] - 1e-12))
                p_sig = _pearson_one_sided_p(row_r[sig_idx], row_n[sig_idx])
                strict = p_sig < fdr
                if not strict.any():
                    continue
                sig_idx = sig_idx[strict]
                p_sig = p_sig[strict]
                q_sig = _bh_fdr_sparse(p_sig, m)
                keep = (q_sig < fdr) & (row_r[sig_idx] >= silenced_min_rho)
                if keep.any():
                    chosen = sig_idx[keep]
                    dir_hits[(lost_g, partner_g)] = (sel_pos[chosen], row_r[chosen])
            else:
                r_masked = np.where(valid, row_r, np.nan)
                p_vals = _pearson_one_sided_p(r_masked, row_n)
                q_vals = bh_fdr(p_vals)
                chosen = np.flatnonzero(
                    np.isfinite(q_vals) & (q_vals < fdr) & (row_r >= silenced_min_rho)
                )
                if chosen.size:
                    dir_hits[(lost_g, partner_g)] = (sel_pos[chosen], row_r[chosen])
    return dir_hits


def _share(num: int, den: int) -> float:
    return float(num / den) if den > 0 else 0.0


def _reporter_v2_coverage_summary(
    per_key: Mapping[str, np.ndarray], mask: np.ndarray
) -> dict[str, Any]:
    total_pairs = int(mask.sum())
    out: dict[str, Any] = {"pairs": total_pairs}
    for source in REPORTER_V2_SOURCES:
        counts = per_key[source][mask]
        ge_1 = int((counts >= 1).sum())
        ge_3 = int((counts >= 3).sum())
        out[source] = {
            "ge_1": ge_1,
            "ge_1_share": _share(ge_1, total_pairs),
            "ge_3": ge_3,
            "ge_3_share": _share(ge_3, total_pairs),
        }
    return out


def _reporter_v2_stratum_breakdown(
    per_key: Mapping[str, np.ndarray], strata: np.ndarray, mask: np.ndarray
) -> dict[str, Any]:
    return {
        name: _reporter_v2_coverage_summary(per_key, mask & (strata == code))
        for name, code in STRATUM_NAMES
    }


def _pool_silenced(
    dir_hits: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
    ga: str,
    gb: str,
) -> dict[int, float]:
    pooled: dict[int, float] = {}
    for pair_dir in ((ga, gb), (gb, ga)):
        found = dir_hits.get(pair_dir)
        if found is None:
            continue
        p_arr, r_arr = found
        for pos_val, rho_val in zip(p_arr.tolist(), r_arr.tolist(), strict=True):
            if pos_val not in pooled or rho_val > pooled[pos_val]:
                pooled[pos_val] = rho_val
    return pooled


def reporter_sets_v2(
    context: FitContext, keys: pd.DataFrame, loss: pd.DataFrame
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Select clean FDR-controlled functional reporters and normalized weights
    for each pair key using fit lines only.

    Candidate universe: ``context.definitions.selective`` minus A, B and all
    paralogs of A or B.
    - Source 1 (``cocomplex_both`` ONLY, no single-gene fallback): weight 1.0
      for candidates sharing a CORUM complex with BOTH A and B.
    - Source 2A (``joint_928``): full fit-line Pearson correlation with both A
      and B (``r_min = min(r_A, r_B)``, ``n_obs >= joint_min_lines``), one-sided
      Student-t p-values and exact BH-FDR, keeping ``q < fdr`` and
      ``r_min >= joint_min_rho`` (weight ``r_min``).
    - Source 2B (``silenced_fdr``): on fit lines ``S_A`` where A is lost
      (``|S_A| >= silenced_min_lines``), Pearson correlation of ``y_B`` with each
      candidate, one-sided Student-t p-values at ``df = n_obs - 2`` and exact
      BH-FDR per ``(lost_g, partner_g)`` row, keeping ``q < fdr`` and
      ``rho >= silenced_min_rho`` (weight ``rho``), pooled symmetrically across
      ``(A, B)`` and ``(B, A)``.
    - Combined: sum weights across sources, keep top ``top_k``, normalize to 1.
    - Null-permutation sanity check: permute rows of ``y_sel`` once with
      ``np.random.default_rng(seed)`` and evaluate Sources 2A + 2B on a
      deterministic sample of ``min(null_check_sample, n_valid_pairs)`` pairs.
    """
    from src.experiments.sl.second_order import _complex_co_members, _paralog_sets

    rep_cfg = context.config["reporters_v2"]
    top_k = int(rep_cfg["top_k"])
    fdr = float(rep_cfg["fdr"])
    joint_min_rho = float(rep_cfg["joint_min_rho"])
    joint_min_lines = int(rep_cfg["joint_min_lines"])
    silenced_min_rho = float(rep_cfg["silenced_min_rho"])
    silenced_min_lines = int(rep_cfg["silenced_min_lines"])
    null_check_sample = int(rep_cfg["null_check_sample"])

    genes = list(context.definitions.genes)
    gene_to_pos = {g: i for i, g in enumerate(genes)}
    axis_genes = set(genes)
    sel_genes = [g for g in context.definitions.selective if g in gene_to_pos]
    sel_pos = np.array([gene_to_pos[g] for g in sel_genes], dtype=np.int64)
    sel_to_col = {g: i for i, g in enumerate(sel_genes)}
    sel_set = set(sel_genes)

    paralogs = _paralog_sets(context.base.reference)
    co_complex_raw = _complex_co_members(context.base.reference)
    co_complex_sel = {g: ms & sel_set for g, ms in co_complex_raw.items()}

    n_keys = len(keys)
    ga_list = keys["gene_a"].fillna("").astype(str).tolist()
    gb_list = keys["gene_b"].fillna("").astype(str).tolist()
    comb_list = keys["combinatorial"].to_numpy(dtype=bool).tolist()
    valid_key = [
        bool(ga and gb and (comb or ga in axis_genes))
        for ga, gb, comb in zip(ga_list, gb_list, comb_list, strict=True)
    ]

    fit = list(context.fit)
    loss_fit = loss.loc[fit]
    y_fit = context.base.gene_effect.reindex(index=fit, columns=genes).to_numpy(
        dtype=np.float64
    )
    y_sel = (
        y_fit[:, sel_pos] if len(sel_pos) else np.empty((len(fit), 0), dtype=np.float64)
    )

    canonical_pairs_set: set[tuple[str, str]] = set()
    for ok, ga, gb in zip(valid_key, ga_list, gb_list, strict=True):
        if ok and ga in gene_to_pos and gb in gene_to_pos:
            canonical_pairs_set.add((ga, gb) if ga <= gb else (gb, ga))
    unique_pairs = sorted(canonical_pairs_set)

    log.info(
        "reporters_v2: %d valid unique gene pairs, %d selective genes",
        len(unique_pairs),
        len(sel_pos),
    )
    joint_hits = _joint_928_for_pairs(
        y_fit,
        y_sel,
        sel_pos,
        sel_to_col,
        gene_to_pos,
        paralogs,
        unique_pairs,
        fdr=fdr,
        joint_min_rho=joint_min_rho,
        joint_min_lines=joint_min_lines,
    )
    silenced_dir_hits = _silenced_fdr_for_pairs(
        y_fit,
        y_sel,
        sel_pos,
        sel_to_col,
        gene_to_pos,
        paralogs,
        loss_fit,
        unique_pairs,
        fdr=fdr,
        silenced_min_rho=silenced_min_rho,
        silenced_min_lines=silenced_min_lines,
    )

    pair_cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, int, int, int]] = {}
    positions: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    cocomplex_both_count = np.zeros(n_keys, dtype=np.int64)
    joint_928_count = np.zeros(n_keys, dtype=np.int64)
    silenced_fdr_count = np.zeros(n_keys, dtype=np.int64)
    total_count = np.zeros(n_keys, dtype=np.int64)

    for i, (ok, ga, gb) in enumerate(zip(valid_key, ga_list, gb_list, strict=True)):
        if not ok:
            positions.append(np.empty(0, dtype=np.int64))
            weights.append(np.empty(0, dtype=np.float64))
            continue
        canon = (ga, gb) if ga <= gb else (gb, ga)
        cached = pair_cache.get(canon)
        if cached is None:
            excl = {ga, gb} | paralogs.get(ga, set()) | paralogs.get(gb, set())
            both = (
                co_complex_sel.get(ga, set()) & co_complex_sel.get(gb, set())
            ) - excl
            s1 = {gene_to_pos[g]: 1.0 for g in both}
            s2a = joint_hits.get(canon, {})
            s2b = _pool_silenced(silenced_dir_hits, ga, gb)

            combined: dict[int, float] = {}
            for src in (s1, s2a, s2b):
                for pos_val, w_val in src.items():
                    combined[pos_val] = combined.get(pos_val, 0.0) + w_val
            if not combined:
                cached = (
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.float64),
                    0,
                    0,
                    0,
                )
            else:
                if len(combined) > top_k:
                    kept = sorted(combined.items(), key=lambda kv: (-kv[1], kv[0]))[
                        :top_k
                    ]
                    combined = dict(kept)
                sorted_pos = sorted(combined)
                kept_set = set(sorted_pos)
                pos_arr = np.array(sorted_pos, dtype=np.int64)
                w_arr = np.array([combined[p] for p in sorted_pos], dtype=np.float64)
                w_arr /= float(w_arr.sum())
                cached = (
                    pos_arr,
                    w_arr,
                    len(kept_set & set(s1)),
                    len(kept_set & set(s2a)),
                    len(kept_set & set(s2b)),
                )
            pair_cache[canon] = cached
        pos_arr, w_arr, c1, c2a, c2b = cached
        positions.append(pos_arr)
        weights.append(w_arr)
        cocomplex_both_count[i] = c1
        joint_928_count[i] = c2a
        silenced_fdr_count[i] = c2b
        total_count[i] = len(pos_arr)

    # Null-permutation sanity check on a deterministic sample of valid pairs
    valid_pair_indices = [
        i
        for i, (ok, ga, gb) in enumerate(zip(valid_key, ga_list, gb_list, strict=True))
        if ok and ga in gene_to_pos and gb in gene_to_pos
    ]
    k_sample = min(null_check_sample, len(valid_pair_indices))
    if k_sample > 0 and len(sel_pos) > 0:
        rng = np.random.default_rng(int(context.config["seed"]))
        chosen_pos = np.sort(
            rng.choice(len(valid_pair_indices), size=k_sample, replace=False)
        )
        sampled_key_idx = [valid_pair_indices[int(p)] for p in chosen_pos.tolist()]
        sampled_pairs = [
            (ga_list[idx], gb_list[idx])
            if ga_list[idx] <= gb_list[idx]
            else (gb_list[idx], ga_list[idx])
            for idx in sampled_key_idx
        ]
        sampled_unique = sorted(set(sampled_pairs))
        perm = rng.permutation(len(fit))
        y_sel_null = y_sel[perm]

        null_joint = _joint_928_for_pairs(
            y_fit,
            y_sel_null,
            sel_pos,
            sel_to_col,
            gene_to_pos,
            paralogs,
            sampled_unique,
            fdr=fdr,
            joint_min_rho=joint_min_rho,
            joint_min_lines=joint_min_lines,
        )
        null_sil_dir = _silenced_fdr_for_pairs(
            y_fit,
            y_sel_null,
            sel_pos,
            sel_to_col,
            gene_to_pos,
            paralogs,
            loss_fit,
            sampled_unique,
            fdr=fdr,
            silenced_min_rho=silenced_min_rho,
            silenced_min_lines=silenced_min_lines,
        )
        joint_fp = 0
        silenced_fp = 0
        total_fp = 0
        for ga, gb in sampled_pairs:
            j_set = set(null_joint.get((ga, gb), ()))
            s_set = set(_pool_silenced(null_sil_dir, ga, gb))
            joint_fp += len(j_set)
            silenced_fp += len(s_set)
            total_fp += len(j_set | s_set)
        null_fp_per_pair = float(total_fp / k_sample)
        null_joint_fp_per_pair = float(joint_fp / k_sample)
        null_silenced_fp_per_pair = float(silenced_fp / k_sample)
    else:
        null_fp_per_pair = 0.0
        null_joint_fp_per_pair = 0.0
        null_silenced_fp_per_pair = 0.0

    per_key = {
        "total": total_count,
        "cocomplex_both": cocomplex_both_count,
        "joint_928": joint_928_count,
        "silenced_fdr": silenced_fdr_count,
    }
    summary = _reporter_v2_coverage_summary(per_key, np.ones(n_keys, dtype=bool))
    summary["null_false_positives_per_pair"] = null_fp_per_pair
    summary["null_joint_fp_per_pair"] = null_joint_fp_per_pair
    summary["null_silenced_fp_per_pair"] = null_silenced_fp_per_pair
    summary["null_check"] = {
        "sample_pairs": int(k_sample),
        "null_false_positives_per_pair": null_fp_per_pair,
        "null_joint_fp_per_pair": null_joint_fp_per_pair,
        "null_silenced_fp_per_pair": null_silenced_fp_per_pair,
    }
    summary["per_key"] = per_key
    return positions, weights, summary


def save_reporter_sets(
    path: Path, padded: PaddedReporters, genes: Sequence[str]
) -> None:
    """Persist compact ``PaddedReporters`` alongside the gene axis."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        indices=np.asarray(padded.indices, dtype=np.int64),
        weights=np.asarray(padded.weights, dtype=np.float64),
        starts=np.asarray(padded.starts, dtype=np.int64),
        pair_at=np.asarray(padded.pair_at, dtype=np.int64),
        has_reporters=np.asarray(padded.has_reporters, dtype=bool),
        genes=np.asarray(list(genes), dtype=str),
    )


def load_reporter_sets(path: Path, expected_genes: Sequence[str]) -> PaddedReporters:
    """Load ``PaddedReporters`` from ``sets.npz`` and fail closed on gene mismatch."""
    from src.experiments.sl.second_order import PaddedReporters

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: missing reporter sets artifact")
    with np.load(path, allow_pickle=False) as data:
        required = {"indices", "weights", "starts", "pair_at", "has_reporters", "genes"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        saved_genes = data["genes"].astype(str).tolist()
        if saved_genes != list(expected_genes):
            raise ValueError(
                f"{path}: gene axis mismatch "
                f"(saved {len(saved_genes)} genes, expected {len(expected_genes)})"
            )
        return PaddedReporters(
            indices=np.asarray(data["indices"], dtype=np.int64),
            weights=np.asarray(data["weights"], dtype=np.float64),
            starts=np.asarray(data["starts"], dtype=np.int64),
            pair_at=np.asarray(data["pair_at"], dtype=np.int64),
            has_reporters=np.asarray(data["has_reporters"], dtype=bool),
        )


def reporters_v2(context: FitContext) -> dict[str, Any]:
    """Step ``reporters_v2``: select clean FDR-controlled reporters on fit lines,
    persist ``reporters_v2/sets.npz``, and write three width-3 stratified reporter
    channel caches (``reporter_v2_measured``, ``reporter_v2_linear``,
    ``reporter_v2_stack``)."""
    from src.experiments.sl.second_order import (
        _all_lines,
        _read_residual_table,
        flipping_keys,
        natural_loss,
        pad_reporter_sets,
        pair_keys,
        reporter_values,
        write_channel,
    )

    out = Path(context.config["out"])
    res_dir = out / "residuals"
    all_lines = _all_lines(context)
    genes = list(context.definitions.genes)

    keys, _ = pair_keys(context.data.rows)
    strata = key_strata(keys, context.base.reference)
    all_mask = np.ones(len(keys), dtype=bool)
    is_flipping = flipping_keys(context.data.rows, keys)

    loss_genes = sorted((set(keys["gene_a"]) | set(keys["gene_b"])) & set(genes))
    log.info(
        "reporters_v2: %d pair keys, natural loss of %d genes",
        len(keys),
        len(loss_genes),
    )
    loss = natural_loss(context, loss_genes)
    positions, weights, rep_counts = reporter_sets_v2(context, keys, loss)
    padded = pad_reporter_sets(positions, weights)
    sets_path = out / "reporters_v2" / "sets.npz"
    save_reporter_sets(sets_path, padded, genes)
    log.info(
        "reporters_v2: %d reporter entries across %d/%d pairs, null FP/pair=%.4f",
        len(padded.indices),
        int(padded.has_reporters.sum()),
        len(keys),
        rep_counts["null_false_positives_per_pair"],
    )

    columns = [f"mean_{name}" for name, _ in STRATUM_NAMES]
    channel_reports: dict[str, Any] = {}
    for source in ("measured", "linear", "stack"):
        arr, line_at = _read_residual_table(res_dir, source, all_lines, genes)
        no_value_all: list[str] = []
        lines_without_value: list[str] = []
        if source == "measured":
            no_value_all = [
                m for m in all_lines if not np.isfinite(arr[line_at[m]]).any()
            ]
            no_value_set = set(no_value_all)
            lines_without_value = [m for m in context.sl if m in no_value_set]

        values, report = stratify_channel(
            lambda m, a=arr, at=line_at: reporter_values(padded, a[at[m]])[:, :1],
            keys,
            context.base.reference,
            context.fit,
            context.sl,
            lines_without_value=no_value_all,
        )
        name = f"reporter_v2_{source}"
        log.info("reporters_v2: channel %s computed", name)
        meta_report = {
            "columns": columns,
            "centring": "fit",
            "source": source,
            **report,
        }
        write_channel(
            out, name, values, keys, context.sl, lines_without_value, meta_report
        )
        channel_reports[name] = {
            **meta_report,
            "width": len(columns),
            "lines_without_value": lines_without_value,
        }

    per_key = rep_counts["per_key"]
    payload: dict[str, Any] = {
        "pairs": {"all": int(len(keys)), "flipping": int(is_flipping.sum())},
        "reporters": {
            "all": _reporter_v2_coverage_summary(per_key, all_mask),
            "flipping": _reporter_v2_coverage_summary(per_key, is_flipping),
        },
        "by_stratum": {
            "all": _reporter_v2_stratum_breakdown(per_key, strata, all_mask),
            "flipping": _reporter_v2_stratum_breakdown(per_key, strata, is_flipping),
        },
        "null_false_positives_per_pair": rep_counts["null_false_positives_per_pair"],
        "null_joint_fp_per_pair": rep_counts["null_joint_fp_per_pair"],
        "null_silenced_fp_per_pair": rep_counts["null_silenced_fp_per_pair"],
        "null_check": rep_counts["null_check"],
        "sets_path": str(sets_path),
        "channels": channel_reports,
    }
    return payload
