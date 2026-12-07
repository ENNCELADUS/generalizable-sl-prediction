"""Revision 2 helpers for second-order SL channels: mechanism stratification,
BH-FDR, FDR-controlled reporter selection (``reporters_v2``), true contrastive
natural-loss interaction modelling (``natloss_v2``), and Wave-1-coupled
non-collinear DNA partner-loss channels (``dna_gated_v2``)."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from scipy.stats import t as scipy_t
from torch import Tensor, nn

from src.experiments.sl.gene_in_line import as_float16
from src.model.stage_one import GeneEncoder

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


# ---------------------------------------------------------------------------
# Wave 2R-A: True contrastive natural-loss interaction (natloss_v2)
# ---------------------------------------------------------------------------


def natloss_pairs_v2(
    context: FitContext, keys: pd.DataFrame, loss: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Sorted, unique directed training pairs ``(pair_a, pair_b)`` as positions on
    ``context.definitions.genes`` for ``natloss_v2``.

    Requirements:
    - ``A != B``, both on ``context.definitions.genes``, ``B`` in
      ``context.definitions.selective``.
    - ``A`` lost in at least ``natloss_v2.min_loss_lines`` fit lines across at
      least ``natloss_v2.min_loss_lineages`` non-empty OncoTree lineages AND
      intact (not lost) in at least ``natloss_v2.min_intact_lines`` fit lines.
    - ``(A, B)`` belongs to ``paralogs`` union ``complexes`` union
      ``combinatorial == True`` benchmark pairs (in either order for
      combinatorial benchmark pairs; excludes genome-wide anchor-only pairs).
    """
    from src.experiments.sl.second_order import _complex_co_members, _paralog_sets

    required = {"gene_a", "gene_b", "combinatorial"}
    missing = required - set(keys.columns)
    if missing:
        raise ValueError(f"keys missing required columns: {sorted(missing)}")

    cfg = context.config["natloss_v2"]
    min_loss = int(cfg["min_loss_lines"])
    min_lineages = int(cfg["min_loss_lineages"])
    min_intact = int(cfg["min_intact_lines"])

    genes = list(context.definitions.genes)
    gene_to_pos = {g: i for i, g in enumerate(genes)}
    fit = list(context.fit)
    loss_fit = loss.loc[fit]
    loss_arr = loss_fit.to_numpy(dtype=bool)
    loss_counts = loss_arr.sum(axis=0)
    intact_counts = len(fit) - loss_counts

    fit_lineages = (
        context.base.models["lineage"].reindex(fit).fillna("").astype(str).to_numpy()
    )
    loss_lineages = np.zeros(len(loss_fit.columns), dtype=np.int64)
    for lin in sorted({v for v in fit_lineages.tolist() if v}):
        lin_mask = fit_lineages == lin
        loss_lineages += loss_arr[lin_mask].any(axis=0).astype(np.int64)

    eligible_a = {
        g
        for g, lc, lin_c, ic in zip(
            loss_fit.columns,
            loss_counts.tolist(),
            loss_lineages.tolist(),
            intact_counts.tolist(),
            strict=True,
        )
        if g in gene_to_pos
        and lc >= min_loss
        and lin_c >= min_lineages
        and ic >= min_intact
    }
    eligible_b = {g for g in context.definitions.selective if g in gene_to_pos}

    pairs: set[tuple[int, int]] = set()

    def _add(a_name: str, b_name: str) -> None:
        if a_name != b_name and a_name in eligible_a and b_name in eligible_b:
            pairs.add((gene_to_pos[a_name], gene_to_pos[b_name]))

    for a_name, bs in _paralog_sets(context.base.reference).items():
        if a_name in eligible_a:
            for b_name in bs:
                _add(a_name, b_name)
    for a_name, bs in _complex_co_members(context.base.reference).items():
        if a_name in eligible_a:
            for b_name in bs:
                _add(a_name, b_name)
    if len(keys):
        comb_list = keys["combinatorial"].to_numpy(dtype=bool).tolist()
        for ga, gb, comb in zip(
            keys["gene_a"].fillna("").astype(str),
            keys["gene_b"].fillna("").astype(str),
            comb_list,
            strict=True,
        ):
            if comb:
                _add(ga, gb)
                _add(gb, ga)

    if not pairs:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy()
    arr = np.asarray(sorted(pairs), dtype=np.int64)
    return arr[:, 0].copy(), arr[:, 1].copy()


@dataclass(frozen=True)
class NatlossContrastData:
    """Compact contrastive natural-loss dataset on fit lines.

    Stores dense line-indexed arrays (``lines x unique_A``, ``lines x unique_B``)
    instead of materialising the ``pairs x lines`` Cartesian product, keeping
    memory bounded (~50 MB even at 100K pairs x 928 lines).
    """

    pair_a: np.ndarray  # (pairs,) int64 gene positions on definitions.genes
    pair_b: np.ndarray  # (pairs,) int64 gene positions on definitions.genes
    a_genes: np.ndarray  # (n_a,) int64 unique A gene positions
    b_genes: np.ndarray  # (n_b,) int64 unique B gene positions
    pair_a_local: np.ndarray  # (pairs,) int32 index into a_genes
    pair_b_local: np.ndarray  # (pairs,) int32 index into b_genes
    lines: list[str]  # fit lines, axis 0 of e_b / lost_a / l_tilde_a / weight_a
    is_holdout: np.ndarray  # (lines,) bool
    e_b: np.ndarray  # (lines, n_b) float32: measured - stack (NaN where unmeasured)
    lost_a: np.ndarray  # (lines, n_a) bool
    l_bar_a: np.ndarray  # (n_a,) float32: training-side loss rate (~is_holdout ONLY)
    l_tilde_a: np.ndarray  # (lines, n_a) float32: lost_a - l_bar_a
    weight_a: (
        np.ndarray
    )  # (lines, n_a) float32: balanced 1/(2*l_bar) or 1/(2*(1-l_bar))


def _empty_contrast_data(fit: list[str], is_holdout: np.ndarray) -> NatlossContrastData:
    n_fit = len(fit)
    return NatlossContrastData(
        pair_a=np.empty(0, dtype=np.int64),
        pair_b=np.empty(0, dtype=np.int64),
        a_genes=np.empty(0, dtype=np.int64),
        b_genes=np.empty(0, dtype=np.int64),
        pair_a_local=np.empty(0, dtype=np.int32),
        pair_b_local=np.empty(0, dtype=np.int32),
        lines=fit,
        is_holdout=is_holdout,
        e_b=np.empty((n_fit, 0), dtype=np.float32),
        lost_a=np.empty((n_fit, 0), dtype=bool),
        l_bar_a=np.empty(0, dtype=np.float32),
        l_tilde_a=np.empty((n_fit, 0), dtype=np.float32),
        weight_a=np.empty((n_fit, 0), dtype=np.float32),
    )


def natloss_contrast_examples(
    context: FitContext,
    loss: pd.DataFrame,
    holdout: Sequence[str],
    pairs: tuple[np.ndarray, np.ndarray] | None = None,
) -> NatlossContrastData:
    """Build the compact contrastive natural-loss dataset on ``context.fit``.

    Reads Wave 1's ``residuals/measured.parquet`` and ``residuals/stack.parquet``
    and forms ``e_B(c) = y_B^meas(c) - y_hat_B^stack_oof(c)`` with NO holdout-side
    target recentering. Computes per-A training-side loss rate ``l_bar_A`` strictly
    on non-holdout fit lines (``~is_holdout``), centred loss indicator
    ``l_tilde_A(c) = lost_A(c) - l_bar_A``, and balanced weights
    ``w(A, c) = 1 / (2 * l_bar_A)`` if lost else ``1 / (2 * (1 - l_bar_A))``.
    """
    from src.experiments.sl.second_order import _read_residual_table, pair_keys

    fit = list(context.fit)
    genes = list(context.definitions.genes)
    holdout_set = set(holdout)
    is_holdout = np.array([m in holdout_set for m in fit], dtype=bool)
    if not (~is_holdout).any() or not is_holdout.any():
        raise ValueError(
            f"natloss_v2 requires both training and holdout fit lines "
            f"(got {int((~is_holdout).sum())} train, {int(is_holdout.sum())} holdout)"
        )

    if pairs is None:
        keys, _ = pair_keys(context.data.rows)
        pair_a, pair_b = natloss_pairs_v2(context, keys, loss)
    else:
        pair_a = np.asarray(pairs[0], dtype=np.int64)
        pair_b = np.asarray(pairs[1], dtype=np.int64)

    if len(pair_a) == 0:
        return _empty_contrast_data(fit, is_holdout)

    res_dir = Path(context.config["out"]) / "residuals"
    measured, _ = _read_residual_table(res_dir, "measured", fit, genes)
    stack, _ = _read_residual_table(res_dir, "stack", fit, genes)
    residual = (measured - stack).astype(np.float32)

    loss_fit = loss.loc[fit]
    loss_cols = set(loss_fit.columns)
    train_mask = ~is_holdout

    # Validate each candidate A has both lost and intact lines on training side,
    # and each candidate B has at least one finite residual on training side.
    cand_a = np.unique(pair_a)
    valid_a_pos: set[int] = set()
    for pos in cand_a.tolist():
        name = genes[pos]
        if name not in loss_cols:
            continue
        col = loss_fit[name].to_numpy(dtype=bool)
        tr_rate = float(col[train_mask].mean())
        if 0.0 < tr_rate < 1.0:
            valid_a_pos.add(pos)

    cand_b = np.unique(pair_b)
    b_has_train = np.isfinite(residual[train_mask][:, cand_b]).any(axis=0)
    valid_b_pos = {
        int(pos)
        for pos, ok in zip(cand_b.tolist(), b_has_train.tolist(), strict=True)
        if ok
    }

    keep = np.array(
        [
            (int(a) in valid_a_pos) and (int(b) in valid_b_pos)
            for a, b in zip(pair_a.tolist(), pair_b.tolist(), strict=True)
        ],
        dtype=bool,
    )
    pair_a = pair_a[keep]
    pair_b = pair_b[keep]
    if len(pair_a) == 0:
        return _empty_contrast_data(fit, is_holdout)

    a_genes, pair_a_local = np.unique(pair_a, return_inverse=True)
    b_genes, pair_b_local = np.unique(pair_b, return_inverse=True)
    a_genes = a_genes.astype(np.int64, copy=False)
    b_genes = b_genes.astype(np.int64, copy=False)
    pair_a_local = pair_a_local.astype(np.int32, copy=False)
    pair_b_local = pair_b_local.astype(np.int32, copy=False)

    a_names = [genes[int(pos)] for pos in a_genes.tolist()]
    lost_a = loss_fit[a_names].to_numpy(dtype=bool)  # (n_fit, n_a)
    l_bar_f64 = lost_a[train_mask].mean(axis=0).astype(np.float64)  # (n_a,)
    l_tilde_a = (lost_a.astype(np.float64) - l_bar_f64[None, :]).astype(np.float32)
    weight_a = np.where(
        lost_a,
        0.5 / l_bar_f64[None, :],
        0.5 / (1.0 - l_bar_f64[None, :]),
    ).astype(np.float32)
    e_b = residual[:, b_genes].astype(np.float32, copy=True)

    return NatlossContrastData(
        pair_a=pair_a,
        pair_b=pair_b,
        a_genes=a_genes,
        b_genes=b_genes,
        pair_a_local=pair_a_local,
        pair_b_local=pair_b_local,
        lines=fit,
        is_holdout=is_holdout,
        e_b=e_b,
        lost_a=lost_a,
        l_bar_a=l_bar_f64.astype(np.float32),
        l_tilde_a=l_tilde_a,
        weight_a=weight_a,
    )


class NatlossContrastModel(nn.Module):
    """True contrastive natural-loss interaction model over frozen gene sources.

    Decomposes residual ``e_B(c) = y_B^meas(c) - y_hat_B^stack_oof(c)`` into:
    - ``gamma(u_b)`` (``Linear(width, rank, bias=False)``): residual first-order
      main effect of ``B``
    - ``alpha(u_a, u_b)`` (2-layer GELU MLP ``3*width -> width -> 1``):
      context-free second-order shift under natural loss of ``A``
    - ``beta(u_a, u_b)`` (2-layer GELU MLP ``3*width -> hidden -> rank``):
      context-specific second-order interaction vector
    """

    def __init__(
        self,
        sources: Mapping[str, tuple[Tensor, Tensor]],
        width: int,
        hidden: int,
        rank: int,
    ) -> None:
        super().__init__()
        if not sources:
            raise ValueError("sources must not be empty")
        self.width = int(width)
        self.hidden = int(hidden)
        self.rank = int(rank)
        self.source_names = tuple(sources)
        for name, (vectors, present) in sources.items():
            self.register_buffer(f"vectors_{name}", vectors.float(), persistent=False)
            self.register_buffer(f"present_{name}", present.bool(), persistent=False)
        self.encoder = GeneEncoder(
            {name: int(vectors.shape[1]) for name, (vectors, _) in sources.items()},
            self.width,
        )
        pair_dim = 3 * self.width
        self.gamma_head = nn.Linear(self.width, self.rank, bias=False)
        self.alpha_head = nn.Sequential(
            nn.Linear(pair_dim, self.width),
            nn.GELU(),
            nn.Linear(self.width, 1),
        )
        self.beta_head = nn.Sequential(
            nn.Linear(pair_dim, self.hidden),
            nn.GELU(),
            nn.Linear(self.hidden, self.rank),
        )

    def genes(self, indices: Tensor | None = None) -> Tensor:
        """Frozen-source encoding for all genes ``(genes, width)`` or the row
        subset ``indices`` (exact identity because ``GeneEncoder`` is row-wise)."""
        if indices is None:
            vectors = {
                name: getattr(self, f"vectors_{name}") for name in self.source_names
            }
            present = {
                name: getattr(self, f"present_{name}") for name in self.source_names
            }
        else:
            vectors = {
                name: getattr(self, f"vectors_{name}")[indices]
                for name in self.source_names
            }
            present = {
                name: getattr(self, f"present_{name}")[indices]
                for name in self.source_names
            }
        return self.encoder(vectors, present)

    @staticmethod
    def _pair_features(u_a: Tensor, u_b: Tensor) -> Tensor:
        return torch.cat([u_a, u_b, u_a * u_b], dim=-1)

    def gamma(self, b: Tensor, u: Tensor | None = None) -> Tensor:
        """Residual first-order main-effect vector ``(n, rank)`` for gene ``b``."""
        if u is None:
            u = self.genes()
        return self.gamma_head(u[b])

    def alpha(self, a: Tensor, b: Tensor, u: Tensor | None = None) -> Tensor:
        """Context-free second-order shift ``(n,)`` for directed pair ``(a, b)``."""
        if u is None:
            u = self.genes()
        return self.alpha_head(self._pair_features(u[a], u[b])).squeeze(-1)

    def beta(self, a: Tensor, b: Tensor, u: Tensor | None = None) -> Tensor:
        """Directional interaction vector ``(n, rank)`` for directed pair ``(a, b)``."""
        if u is None:
            u = self.genes()
        return self.beta_head(self._pair_features(u[a], u[b]))

    def forward(
        self,
        a: Tensor,
        b: Tensor,
        h_c: Tensor,
        l_tilde: Tensor,
        u: Tensor | None = None,
    ) -> Tensor:
        """Predict ``e_B(c)`` for aligned 1D tensors ``(a, b, l_tilde)`` and
        ``h_c`` of shape ``(n, rank)``."""
        if u is None:
            u = self.genes()
        u_a = u[a]
        u_b = u[b]
        pf = self._pair_features(u_a, u_b)
        main = (self.gamma_head(u_b) * h_c).sum(dim=-1)
        shift = self.alpha_head(pf).squeeze(-1)
        inter = (self.beta_head(pf) * h_c).sum(dim=-1)
        return main + l_tilde * (shift + inter)


def _pair_batch_size(batch: int, n_lines: int) -> int:
    """Choose a pair minibatch size that keeps per-step ``(pairs, lines)``
    tensors compact while respecting ``settings['batch']``."""
    return max(1, min(int(batch), max(1, (int(batch) * 32) // max(int(n_lines), 1))))


def fit_natloss_v2(
    data: NatlossContrastData,
    states: pd.DataFrame,
    sources: Mapping[str, tuple[Tensor, Tensor]],
    settings: Mapping[str, Any],
    *,
    shuffled: bool,
    seed: int,
    device: torch.device,
) -> tuple[NatlossContrastModel, dict[str, Any]]:
    """Train ``NatlossContrastModel`` with balanced contrastive MSE on non-holdout
    fit lines, early-stopping on holdout balanced MSE, and return the restored
    best model together with interaction-only holdout telemetry.

    When ``shuffled=True``, ``alpha`` and ``beta`` see a deterministically
    permuted ``(A, B)`` pair during training while ``gamma`` still reads the true
    ``B`` (keeping ``B``'s residual first-order main effect intact); holdout is
    always evaluated on the true unshuffled pairs.
    """
    width = int(settings["width"])
    hidden = int(settings["hidden"])
    rank = int(settings["rank"])
    batch_size = int(settings["batch"])
    learning_rate = float(settings["learning_rate"])
    weight_decay = float(settings["weight_decay"])
    max_epochs = int(settings["max_epochs"])
    patience = int(settings["patience"])

    n_pairs = int(len(data.pair_a))
    if n_pairs == 0:
        raise ValueError("natloss_v2 has no training pairs")

    train_lines = np.flatnonzero(~data.is_holdout)
    holdout_lines = np.flatnonzero(data.is_holdout)
    n_tr_lines = int(len(train_lines))
    n_ho_lines = int(len(holdout_lines))
    if n_tr_lines == 0 or n_ho_lines == 0:
        raise ValueError(
            f"natloss_v2 needs both training and holdout lines "
            f"(got {n_tr_lines} train, {n_ho_lines} holdout)"
        )

    h_all = states.loc[list(data.lines)].to_numpy(dtype=np.float32)
    if h_all.shape[1] != rank:
        raise ValueError(f"states width {h_all.shape[1]} != natloss_v2.rank {rank}")

    # Store compact line tables transposed to (unique_gene, lines) for contiguous
    # row gathers on each pair minibatch.
    e_b_tr_np = np.ascontiguousarray(data.e_b[train_lines].T)  # (n_b, n_tr)
    e_b_ho_np = np.ascontiguousarray(data.e_b[holdout_lines].T)  # (n_b, n_ho)
    valid_b_tr_np = np.isfinite(e_b_tr_np)
    valid_b_ho_np = np.isfinite(e_b_ho_np)

    n_train_examples = int(valid_b_tr_np.sum(axis=1)[data.pair_b_local].sum())
    n_holdout_examples = int(valid_b_ho_np.sum(axis=1)[data.pair_b_local].sum())
    if n_train_examples == 0 or n_holdout_examples == 0:
        raise ValueError(
            f"natloss_v2 needs finite training and holdout targets "
            f"(got {n_train_examples} train, {n_holdout_examples} holdout)"
        )

    h_tr = torch.as_tensor(h_all[train_lines], dtype=torch.float32, device=device)
    h_ho = torch.as_tensor(h_all[holdout_lines], dtype=torch.float32, device=device)

    e_b_tr_safe = torch.as_tensor(
        np.where(valid_b_tr_np, e_b_tr_np, 0.0), dtype=torch.float32, device=device
    )
    valid_b_tr = torch.as_tensor(valid_b_tr_np, dtype=torch.bool, device=device)
    e_b_ho_safe = torch.as_tensor(
        np.where(valid_b_ho_np, e_b_ho_np, 0.0), dtype=torch.float32, device=device
    )
    valid_b_ho = torch.as_tensor(valid_b_ho_np, dtype=torch.bool, device=device)

    l_tilde_tr = torch.as_tensor(
        np.ascontiguousarray(data.l_tilde_a[train_lines].T),
        dtype=torch.float32,
        device=device,
    )
    weight_tr = torch.as_tensor(
        np.ascontiguousarray(data.weight_a[train_lines].T),
        dtype=torch.float32,
        device=device,
    )
    l_tilde_ho = torch.as_tensor(
        np.ascontiguousarray(data.l_tilde_a[holdout_lines].T),
        dtype=torch.float32,
        device=device,
    )
    weight_ho = torch.as_tensor(
        np.ascontiguousarray(data.weight_a[holdout_lines].T),
        dtype=torch.float32,
        device=device,
    )

    pair_a_t = torch.as_tensor(data.pair_a, dtype=torch.long, device=device)
    pair_b_t = torch.as_tensor(data.pair_b, dtype=torch.long, device=device)
    pair_a_loc_t = torch.as_tensor(data.pair_a_local, dtype=torch.long, device=device)
    pair_b_loc_t = torch.as_tensor(data.pair_b_local, dtype=torch.long, device=device)

    if shuffled:
        rng = np.random.default_rng(int(seed))
        shuf_perm = rng.permutation(n_pairs)
        if n_pairs >= 2 and np.array_equal(shuf_perm, np.arange(n_pairs)):
            shuf_perm = np.roll(shuf_perm, 1)
        train_int_a_t = torch.as_tensor(
            data.pair_a[shuf_perm], dtype=torch.long, device=device
        )
        train_int_b_t = torch.as_tensor(
            data.pair_b[shuf_perm], dtype=torch.long, device=device
        )
    else:
        train_int_a_t = pair_a_t
        train_int_b_t = pair_b_t

    # Compact active-gene indexing for fast full-holdout passes.
    active_genes_np = np.union1d(data.a_genes, data.b_genes).astype(np.int64)
    active_genes_t = torch.as_tensor(active_genes_np, dtype=torch.long, device=device)
    pair_a_act_t = torch.as_tensor(
        np.searchsorted(active_genes_np, data.pair_a), dtype=torch.long, device=device
    )
    pair_b_act_t = torch.as_tensor(
        np.searchsorted(active_genes_np, data.pair_b), dtype=torch.long, device=device
    )

    train_pbatch = _pair_batch_size(batch_size, n_tr_lines)
    eval_pbatch = max(1, min(4096, max(1, 262144 // max(n_ho_lines, 1))))

    torch.manual_seed(int(seed))
    model = NatlossContrastModel(sources, width, hidden, rank).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator()
    generator.manual_seed(int(seed))

    def _holdout_mse() -> float:
        model.eval()
        se_sum = 0.0
        w_sum = 0.0
        with torch.no_grad():
            u_act = model.genes(active_genes_t)
            for start in range(0, n_pairs, eval_pbatch):
                stop = min(start + eval_pbatch, n_pairs)
                u_a = u_act[pair_a_act_t[start:stop]]
                u_b = u_act[pair_b_act_t[start:stop]]
                pf = model._pair_features(u_a, u_b)
                main = model.gamma_head(u_b) @ h_ho.T
                shift = model.alpha_head(pf)  # (p, 1)
                beta_dot = model.beta_head(pf) @ h_ho.T
                lt = l_tilde_ho[pair_a_loc_t[start:stop]]
                pred = main + lt * (shift + beta_dot)
                b_loc = pair_b_loc_t[start:stop]
                valid = valid_b_ho[b_loc]
                w_eff = torch.where(valid, weight_ho[pair_a_loc_t[start:stop]], 0.0)
                diff = pred - e_b_ho_safe[b_loc]
                se_sum += float((w_eff * diff * diff).sum().item())
                w_sum += float(w_eff.sum().item())
        return se_sum / w_sum if w_sum > 0.0 else float("nan")

    best_mse = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    stale = 0
    train_losses: list[float] = []
    holdout_mses: list[float] = []
    label = "shuffled" if shuffled else "true"

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_pairs, generator=generator).to(device)
        se_total = 0.0
        w_total = 0.0
        for start in range(0, n_pairs, train_pbatch):
            p_idx = perm[start : start + train_pbatch]
            b_true_g = pair_b_t[p_idx]
            a_int_g = train_int_a_t[p_idx]
            b_int_g = train_int_b_t[p_idx]
            a_loc = pair_a_loc_t[p_idx]
            b_loc = pair_b_loc_t[p_idx]

            valid = valid_b_tr[b_loc]
            w_eff = torch.where(valid, weight_tr[a_loc], 0.0)
            step_w = w_eff.sum()
            if float(step_w.item()) <= 0.0:
                continue

            optimizer.zero_grad(set_to_none=True)
            # Encode only the unique genes appearing in this minibatch.
            n_step = int(p_idx.numel())
            stacked = torch.cat([a_int_g, b_int_g, b_true_g], dim=0)
            uniq_g, inv = torch.unique(stacked, return_inverse=True)
            u_uniq = model.genes(uniq_g)
            u_a_int = u_uniq[inv[:n_step]]
            u_b_int = u_uniq[inv[n_step : 2 * n_step]]
            u_b_true = u_uniq[inv[2 * n_step :]]

            pf = model._pair_features(u_a_int, u_b_int)
            main = model.gamma_head(u_b_true) @ h_tr.T
            shift = model.alpha_head(pf)
            beta_dot = model.beta_head(pf) @ h_tr.T
            pred = main + l_tilde_tr[a_loc] * (shift + beta_dot)
            diff = pred - e_b_tr_safe[b_loc]
            se_step = (w_eff * diff * diff).sum()
            loss = se_step / step_w
            loss.backward()
            optimizer.step()

            se_total += float(se_step.item())
            w_total += float(step_w.item())

        train_mse = se_total / w_total if w_total > 0.0 else float("nan")
        val_mse = _holdout_mse()
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise FloatingPointError(
                f"natloss_v2 ({label}) epoch {epoch}: non-finite loss "
                f"(train={train_mse}, holdout={val_mse})"
            )
        train_losses.append(train_mse)
        holdout_mses.append(val_mse)
        log.info(
            "natloss_v2 (%s) epoch %d: train_mse=%.6f holdout_mse=%.6f",
            label,
            epoch,
            train_mse,
            val_mse,
        )
        if val_mse < best_mse:
            best_mse = val_mse
            best_epoch = epoch
            stale = 0
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience:
                break

    assert best_state is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()

    # Interaction-only holdout telemetry on the restored best model (always
    # evaluated on true unshuffled pairs, with no holdout-side target recentering).
    w_sum_f64 = 0.0
    overall_se_f64 = 0.0
    overall_zero_se_f64 = 0.0
    int_se_f64 = 0.0
    int_zero_se_f64 = 0.0
    sum_wx = 0.0
    sum_wy = 0.0
    sum_wxx = 0.0
    sum_wyy = 0.0
    sum_wxy = 0.0
    beta_n = 0
    beta_sum = 0.0
    beta_sum2 = 0.0
    pred_int_chunks: list[np.ndarray] = []
    y_int_chunks: list[np.ndarray] = []
    lost_pred_chunks: list[np.ndarray] = []
    lost_y_chunks: list[np.ndarray] = []
    lost_ho_t = torch.as_tensor(
        np.ascontiguousarray(data.lost_a[holdout_lines].T),
        dtype=torch.bool,
        device=device,
    )

    with torch.no_grad():
        u_act = model.genes(active_genes_t)
        for start in range(0, n_pairs, eval_pbatch):
            stop = min(start + eval_pbatch, n_pairs)
            u_a = u_act[pair_a_act_t[start:stop]]
            u_b = u_act[pair_b_act_t[start:stop]]
            pf = model._pair_features(u_a, u_b)
            main = model.gamma_head(u_b) @ h_ho.T
            shift = model.alpha_head(pf)
            beta_dot = model.beta_head(pf) @ h_ho.T

            a_loc = pair_a_loc_t[start:stop]
            b_loc = pair_b_loc_t[start:stop]
            lt = l_tilde_ho[a_loc]
            valid = valid_b_ho[b_loc]
            if not bool(valid.any().item()):
                continue

            pred_int_mat = lt * beta_dot
            y_all_mat = e_b_ho_safe[b_loc]
            y_int_mat = y_all_mat - main - lt * shift
            pred_all_mat = main + lt * shift + pred_int_mat
            w_mat = weight_ho[a_loc]

            v_pred_int = pred_int_mat[valid].detach().cpu().numpy().astype(np.float64)
            v_y_int = y_int_mat[valid].detach().cpu().numpy().astype(np.float64)
            v_pred_all = pred_all_mat[valid].detach().cpu().numpy().astype(np.float64)
            v_y_all = y_all_mat[valid].detach().cpu().numpy().astype(np.float64)
            v_w = w_mat[valid].detach().cpu().numpy().astype(np.float64)
            v_beta_dot = beta_dot[valid].detach().cpu().numpy().astype(np.float64)

            w_sum_f64 += float(v_w.sum())
            overall_se_f64 += float(np.sum(v_w * np.square(v_pred_all - v_y_all)))
            overall_zero_se_f64 += float(np.sum(v_w * np.square(v_y_all)))
            int_se_f64 += float(np.sum(v_w * np.square(v_pred_int - v_y_int)))
            int_zero_se_f64 += float(np.sum(v_w * np.square(v_y_int)))

            sum_wx += float(np.sum(v_w * v_pred_int))
            sum_wy += float(np.sum(v_w * v_y_int))
            sum_wxx += float(np.sum(v_w * v_pred_int * v_pred_int))
            sum_wyy += float(np.sum(v_w * v_y_int * v_y_int))
            sum_wxy += float(np.sum(v_w * v_pred_int * v_y_int))

            beta_n += int(v_beta_dot.size)
            beta_sum += float(v_beta_dot.sum())
            beta_sum2 += float(np.sum(v_beta_dot * v_beta_dot))

            pred_int_chunks.append(v_pred_int.astype(np.float32))
            y_int_chunks.append(v_y_int.astype(np.float32))

            valid_lost = valid & lost_ho_t[a_loc]
            if bool(valid_lost.any().item()):
                lost_pred_chunks.append(
                    pred_int_mat[valid_lost].detach().cpu().numpy().astype(np.float32)
                )
                lost_y_chunks.append(
                    y_int_mat[valid_lost].detach().cpu().numpy().astype(np.float32)
                )

    overall_zero_ratio = (
        float(overall_se_f64 / overall_zero_se_f64)
        if overall_zero_se_f64 > 0.0
        else float("nan")
    )
    interaction_zero_ratio = (
        float(int_se_f64 / int_zero_se_f64) if int_zero_se_f64 > 0.0 else float("nan")
    )

    if w_sum_f64 > 0.0:
        mx = sum_wx / w_sum_f64
        my = sum_wy / w_sum_f64
        vx = max(0.0, sum_wxx / w_sum_f64 - mx * mx)
        vy = max(0.0, sum_wyy / w_sum_f64 - my * my)
        cov = sum_wxy / w_sum_f64 - mx * my
        raw_sd = float(math.sqrt(vx))
        if vx > 1e-24 and vy > 1e-24:
            interaction_pearson = float(max(-1.0, min(1.0, cov / math.sqrt(vx * vy))))
        else:
            interaction_pearson = float("nan")
    else:
        raw_sd = float("nan")
        interaction_pearson = float("nan")

    if beta_n > 0:
        b_mean = beta_sum / beta_n
        beta_dot_sd = float(math.sqrt(max(0.0, beta_sum2 / beta_n - b_mean * b_mean)))
    else:
        beta_dot_sd = float("nan")

    if pred_int_chunks:
        all_pred_int = np.concatenate(pred_int_chunks)
        all_y_int = np.concatenate(y_int_chunks)
        if (
            all_pred_int.size >= 2
            and float(np.ptp(all_pred_int)) > 1e-12
            and float(np.ptp(all_y_int)) > 1e-12
        ):
            interaction_spearman = float(spearmanr(all_pred_int, all_y_int).statistic)
        else:
            interaction_spearman = float("nan")
    else:
        interaction_spearman = float("nan")

    if lost_pred_chunks:
        lost_p = np.concatenate(lost_pred_chunks).astype(np.float64)
        lost_y = np.concatenate(lost_y_chunks).astype(np.float64)
        if (
            lost_p.size >= 2
            and float(np.ptp(lost_p)) > 1e-12
            and float(np.ptp(lost_y)) > 1e-12
        ):
            interaction_lost_pearson = float(np.corrcoef(lost_p, lost_y)[0, 1])
            interaction_lost_spearman = float(spearmanr(lost_p, lost_y).statistic)
        else:
            interaction_lost_pearson = float("nan")
            interaction_lost_spearman = float("nan")
    else:
        interaction_lost_pearson = float("nan")
        interaction_lost_spearman = float("nan")

    report: dict[str, Any] = {
        "epochs": len(train_losses),
        "best_epoch": int(best_epoch),
        "train_loss": train_losses,
        "holdout_mse": holdout_mses,
        "train_examples": n_train_examples,
        "holdout_examples": n_holdout_examples,
        "overall_zero_ratio": overall_zero_ratio,
        "interaction_zero_ratio": interaction_zero_ratio,
        "interaction_pearson": interaction_pearson,
        "interaction_spearman": interaction_spearman,
        "interaction_lost_pearson": interaction_lost_pearson,
        "interaction_lost_spearman": interaction_lost_spearman,
        "raw_sd": raw_sd,
        "beta_dot_sd": beta_dot_sd,
    }
    return model, report


def natloss_v2(context: FitContext, device: torch.device) -> dict[str, Any]:
    """Step ``natloss_v2``: fit the true contrastive natural-loss interaction model
    and its pair-shuffled control on ``context.fit`` and write the width-3
    stratified channel ``natloss_contrast_v2``."""
    from src.experiments.sl.second_order import (
        _complex_co_members,
        _paralog_sets,
        line_states,
        natloss_holdout,
        natloss_sources,
        natural_loss,
        pair_keys,
        write_channel,
    )

    out = Path(context.config["out"])
    settings = context.config["natloss_v2"]
    rank = int(settings["rank"])
    seed = int(context.config["seed"])

    keys, _ = pair_keys(context.data.rows)
    genes = list(context.definitions.genes)
    gene_set = set(genes)
    paralogs = _paralog_sets(context.base.reference)
    complexes = _complex_co_members(context.base.reference)
    comb_keys = (
        keys.loc[keys["combinatorial"].to_numpy(dtype=bool)] if len(keys) else keys
    )
    loss_genes = sorted(
        (
            set(comb_keys["gene_a"].fillna("").astype(str))
            | set(comb_keys["gene_b"].fillna("").astype(str))
            | set(paralogs)
            | {p for ps in paralogs.values() for p in ps}
            | set(complexes)
        )
        & gene_set
    )
    log.info(
        "natloss_v2: %d pair keys, natural loss of %d genes", len(keys), len(loss_genes)
    )
    loss = natural_loss(context, loss_genes)
    holdout = natloss_holdout(context, n_folds=int(settings["holdout_folds"]))
    pairs = natloss_pairs_v2(context, keys, loss)
    data = natloss_contrast_examples(context, loss, holdout, pairs=pairs)
    states = line_states(context, rank=rank)
    n_pairs = int(len(data.pair_a))
    n_a_genes = int(len(data.a_genes))
    n_b_genes = int(len(data.b_genes))
    log.info(
        "natloss_v2: %d directed pairs (%d A genes, %d B genes), %d train / %d holdout "
        "lines",
        n_pairs,
        n_a_genes,
        n_b_genes,
        int((~data.is_holdout).sum()),
        int(data.is_holdout.sum()),
    )

    sources = natloss_sources(context)
    model, fit_report = fit_natloss_v2(
        data,
        states,
        sources,
        settings,
        shuffled=False,
        seed=seed,
        device=device,
    )
    _, shuffled_report = fit_natloss_v2(
        data,
        states,
        sources,
        settings,
        shuffled=True,
        seed=seed,
        device=device,
    )

    chunk_size = max(int(settings["batch"]), 65536)
    gene_to_pos = {g: i for i, g in enumerate(genes)}
    ga_list = keys["gene_a"].fillna("").astype(str).tolist()
    gb_list = keys["gene_b"].fillna("").astype(str).tolist()
    comb_arr = keys["combinatorial"].to_numpy(dtype=bool)
    a_idx = np.array([gene_to_pos.get(g, -1) for g in ga_list], dtype=np.int64)
    b_idx = np.array([gene_to_pos.get(g, -1) for g in gb_list], dtype=np.int64)
    valid_pos = np.flatnonzero((a_idx >= 0) & (b_idx >= 0))

    betas = np.zeros((len(keys), rank), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        u = model.genes()
        for start in range(0, len(valid_pos), chunk_size):
            k_slice = valid_pos[start : start + chunk_size]
            a_t = torch.as_tensor(a_idx[k_slice], dtype=torch.long, device=device)
            b_t = torch.as_tensor(b_idx[k_slice], dtype=torch.long, device=device)
            b_ab = model.beta(a_t, b_t, u=u)
            is_comb = comb_arr[k_slice]
            if is_comb.any():
                comb_t = torch.as_tensor(
                    np.flatnonzero(is_comb), dtype=torch.long, device=device
                )
                b_ba = model.beta(b_t[comb_t], a_t[comb_t], u=u)
                b_ab[comb_t] = 0.5 * (b_ab[comb_t] + b_ba)
            betas[k_slice] = b_ab.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(betas).all():
        raise FloatingPointError("natloss_v2: non-finite beta loadings")

    state_map = {m: states.loc[m].to_numpy(dtype=np.float64) for m in states.index}
    values, report = stratify_channel(
        lambda m: (betas @ state_map[m])[:, None],
        keys,
        context.base.reference,
        context.fit,
        context.sl,
    )
    columns = [f"contrast_{name}" for name, _ in STRATUM_NAMES]
    check = {
        "overall_zero_ratio": fit_report["overall_zero_ratio"],
        "interaction_zero_ratio": fit_report["interaction_zero_ratio"],
        "interaction_pearson": fit_report["interaction_pearson"],
        "interaction_spearman": fit_report["interaction_spearman"],
        "interaction_lost_pearson": fit_report["interaction_lost_pearson"],
        "interaction_lost_spearman": fit_report["interaction_lost_spearman"],
        "raw_sd": fit_report["raw_sd"],
        "beta_dot_sd": fit_report["beta_dot_sd"],
        "shuffled_overall_zero_ratio": shuffled_report["overall_zero_ratio"],
        "shuffled_interaction_zero_ratio": shuffled_report["interaction_zero_ratio"],
        "shuffled_interaction_pearson": shuffled_report["interaction_pearson"],
        "shuffled_interaction_spearman": shuffled_report["interaction_spearman"],
        "shuffled_interaction_lost_pearson": shuffled_report[
            "interaction_lost_pearson"
        ],
        "shuffled_interaction_lost_spearman": shuffled_report[
            "interaction_lost_spearman"
        ],
        "shuffled_raw_sd": shuffled_report["raw_sd"],
        "shuffled_beta_dot_sd": shuffled_report["beta_dot_sd"],
        "pairs": n_pairs,
        "a_genes": n_a_genes,
        "b_genes": n_b_genes,
        "train_examples": int(fit_report["train_examples"]),
        "holdout_examples": int(fit_report["holdout_examples"]),
        "train_lines": int((~data.is_holdout).sum()),
        "holdout_lines": int(len(holdout)),
        "best_epoch": int(fit_report["best_epoch"]),
        "shuffled_best_epoch": int(shuffled_report["best_epoch"]),
        "epochs": int(fit_report["epochs"]),
        "shuffled_epochs": int(shuffled_report["epochs"]),
    }
    meta = {
        "columns": columns,
        "centring": "fit",
        **check,
        **report,
    }
    write_channel(out, "natloss_contrast_v2", values, keys, context.sl, [], meta)
    payload: dict[str, Any] = {
        **check,
        **report,
        "curves": {
            name: {key: fit[key] for key in ("train_loss", "holdout_mse")}
            for name, fit in (("true", fit_report), ("shuffled", shuffled_report))
        },
    }
    log.info(
        "natloss_v2: interaction_zero_ratio=%.4f (shuffled %.4f), "
        "pearson=%.4f (shuffled %.4f), spearman=%.4f (shuffled %.4f), "
        "raw_sd=%.4f (shuffled %.4f), constant_pairs=%d",
        check["interaction_zero_ratio"],
        check["shuffled_interaction_zero_ratio"],
        check["interaction_pearson"],
        check["shuffled_interaction_pearson"],
        check["interaction_spearman"],
        check["shuffled_interaction_spearman"],
        check["raw_sd"],
        check["shuffled_raw_sd"],
        report["constant_pairs"],
    )
    return payload


# ---------------------------------------------------------------------------
# Wave 2R-B: Wave-1-coupled non-collinear DNA partner loss (dna_gated_v2)
# ---------------------------------------------------------------------------


def dna_gated_v2(context: FitContext) -> dict[str, Any]:
    """Step ``dna_gated_v2``: write width-2 ``comb_paralog``-only channels
    coupling Wave 2 DNA/RNA partner loss (``frac_other_lost``; collinear
    ``all_other_lost`` dropped) with Wave 1R clean reporter essentiality
    (``rep_mean * frac_other_lost``).

    Writes ``dna_gated_v2_stack`` (deployable, Stack-Large ridge residuals) and
    ``dna_gated_v2_oracle`` (non-deployable diagnostic, measured GeneEffect
    residuals; lines without measured GeneEffect are excluded from centring
    means/SDs, zeroed *after* centring, and recorded in ``lines_without_value``).
    Per-pair centred and globally SD-scaled on ``context.training`` (the 80 SL
    training lines) inside stratum ``0`` (``comb_paralog``); identically 0
    outside ``comb_paralog``.
    """
    from src.experiments.sl.second_order import (
        _build_other_paralog_index,
        _load_gene_in_line_meta,
        _read_residual_table,
        pair_keys,
        partner_loss,
        reporter_values,
        write_channel,
    )

    out = Path(context.config["out"])
    res_dir = out / "residuals"
    genes = list(context.definitions.genes)
    keys, _ = pair_keys(context.data.rows)
    strata = key_strata(keys, context.base.reference)

    sets_path = out / "reporters_v2" / "sets.npz"
    padded = load_reporter_sets(sets_path, expected_genes=genes)
    if len(padded.has_reporters) != len(keys):
        raise ValueError(
            f"{sets_path}: reporter sets length ({len(padded.has_reporters)}) "
            f"!= pair keys ({len(keys)})"
        )

    gil_meta = _load_gene_in_line_meta(
        Path(context.config["gene_in_line"]), with_dna=True
    )
    p_index = _build_other_paralog_index(
        keys, context.base.reference, gil_meta.wide_genes, context.definitions.genes
    )

    needed_lines = list(dict.fromkeys([*context.training, *context.sl]))
    frac_by_line = {
        m: partner_loss(keys, m, True, meta=gil_meta, paralog_index=p_index)[:, 0]
        for m in needed_lines
    }

    is_comb_paralog = strata == STRATUM_COMB_PARALOG
    has_other_paralog = (
        (p_index.padded < len(gil_meta.wide_genes)).any(axis=1)
        if p_index.padded.shape[1] > 0
        else np.zeros(len(keys), dtype=bool)
    )
    has_reporters = np.asarray(padded.has_reporters, dtype=bool)

    columns = ["frac_other_lost", "rep_mean_x_frac_other_lost"]
    channel_reports: dict[str, Any] = {}
    for source, name in (
        ("stack", "dna_gated_v2_stack"),
        ("measured", "dna_gated_v2_oracle"),
    ):
        arr, line_at = _read_residual_table(res_dir, source, needed_lines, genes)
        no_value_all: list[str] = []
        lines_without_value: list[str] = []
        if source == "measured":
            no_value_all = [
                m for m in needed_lines if not np.isfinite(arr[line_at[m]]).any()
            ]
            no_value_set = set(no_value_all)
            lines_without_value = [m for m in context.sl if m in no_value_set]

        def _raw(
            model_id: str,
            a: np.ndarray = arr,
            at: dict[str, int] = line_at,
        ) -> np.ndarray:
            frac = frac_by_line[model_id]
            rep = reporter_values(padded, a[at[model_id]])[:, 0]
            coupled = np.where(frac > 0.0, rep * frac, 0.0)
            return np.column_stack([frac, coupled])

        values, report = stratify_channel(
            _raw,
            keys,
            context.base.reference,
            context.training,
            context.sl,
            strata=(STRATUM_COMB_PARALOG,),
            lines_without_value=no_value_all,
        )
        nonzero_pairs = [
            int((values[:, :, col] != 0.0).any(axis=0).sum())
            for col in range(values.shape[2])
        ]
        meta_report: dict[str, Any] = {
            "columns": columns,
            "centring": "training",
            "source": source,
            "nonzero_pairs_by_column": nonzero_pairs,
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
        log.info(
            "dna_gated_v2: channel %s written (sd=%s, nonzero_pairs=%s, missing=%d)",
            name,
            report["sd"],
            nonzero_pairs,
            len(lines_without_value),
        )

    payload: dict[str, Any] = {
        "pairs": int(len(keys)),
        "comb_paralog_pairs": int(is_comb_paralog.sum()),
        "comb_paralog_with_other_paralog": int(
            (is_comb_paralog & has_other_paralog).sum()
        ),
        "comb_paralog_with_reporters": int((is_comb_paralog & has_reporters).sum()),
        "comb_paralog_coupled_eligible": int(
            (is_comb_paralog & has_other_paralog & has_reporters).sum()
        ),
        "sets_path": str(sets_path),
        "channels": channel_reports,
    }
    log.info(
        "dna_gated_v2: %d comb_paralog pairs (%d with other paralog, %d with "
        "reporters, %d coupled-eligible)",
        payload["comb_paralog_pairs"],
        payload["comb_paralog_with_other_paralog"],
        payload["comb_paralog_with_reporters"],
        payload["comb_paralog_coupled_eligible"],
    )
    return payload
