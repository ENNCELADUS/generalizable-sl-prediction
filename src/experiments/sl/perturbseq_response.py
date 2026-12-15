"""The measured Perturb-seq response of a gene, its noise and its representations.

Design: ``docs/specs/2026-12-15-perturbseq-probing-design.md`` §2 and §3 (local). The
input is the per-population sums of ``src.data.builders.build_perturbseq_responses``.
A ``Group`` is one (dataset, cell line, condition, target modality): its control and
its single-target profiles on the dataset's unambiguous measured genes.

- **Response** ``R``: mean of ``x = log1p(normalized counts)`` over a profile's cells
  minus the mean over the group's control cells.
- **Error variance** ``s2``: the sample variance of ``x`` in the profile over its
  cells, plus that of the control over its cells.
- **Half responses** ``A``, ``B`` (splits x profiles x genes): the response from each
  half of the cells and of the controls (NaN where a half has fewer than 2 cells).
- **Signal** of a gene: the positive part of the mean over splits of the covariance of
  ``A`` and ``B`` over the fit profiles. It ranks how reproducible a gene's response
  is; it is no biological variance where batches or guides confound the split.
- **Shrunk response**: ``m + q (R - m)``, ``m`` the fit-profile mean and
  ``q = signal / (signal + s2)`` (0 where both are 0). An empirical shrinkage, not a
  full TRADE fit.

``representation`` gives one of the response settings of §3 (``SETTINGS``) for every
profile, with each transform fit on the fit profiles only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.io import read_json

SEED = 0
HVG_BINS = 20
#: the response settings of the design's representation matrix (the frozen
#: Stack-Large delta is read from its own cache, ``stack_delta``)
SETTINGS = (
    "raw",
    "hvg_2000",
    "hvg_4096",
    "pca_16",
    "pca_64",
    "pca_128",
    "denoised_pca_16",
    "denoised_pca_64",
    "denoised_pca_128",
    "reproducible_2000",
    "reproducible_4096",
    "stack_delta",
)
KEY = ["dataset", "cell_line", "condition", "target_modality"]


@dataclass
class Group:
    dataset: str
    cell_line: str
    depmap_model_id: str
    cellosaurus_id: str
    condition: str
    target_modality: str
    genes: np.ndarray  # readout gene symbols
    targets: np.ndarray  # target gene symbol of each profile, sorted, unique
    n: np.ndarray  # cells of each profile
    n_control: int
    response: np.ndarray  # R, profiles x genes
    error: np.ndarray  # s2, profiles x genes
    half_a: np.ndarray  # splits x profiles x genes
    half_b: np.ndarray
    norm_sum: np.ndarray  # profiles + 1 x genes, the control last
    norm_sumsq: np.ndarray
    norm_n: np.ndarray  # profiles + 1
    control_gap: np.ndarray  # splits x genes: the two halves of the control, A - B
    batches_with_control: np.ndarray  # per profile, 0: confounded with the batch
    #: profiles x 1,600: the mean frozen Stack-Large embedding of a profile's cells
    #: less that of the control (None: ``hpc/stack/embed_perturbseq.py`` not run)
    stack: np.ndarray | None = None
    control_variance: np.ndarray | None = None  # genes: of ``x`` over the control
    half_n: np.ndarray | None = None  # splits x profiles + 1: cells of the first half
    dropped_genes: int = 0  # readout genes with an empty or a repeated symbol
    #: the strata of the other lines of the dataset with the same condition and
    #: target modality that the signal is pooled with (set by the caller)
    siblings: list[Group] = field(default_factory=list)

    @property
    def own(self) -> np.ndarray:
        """Each profile's own target on the readout axis (-1: not measured)."""
        return pd.Index(self.genes).get_indexer(self.targets)


def _variance(total: np.ndarray, squares: np.ndarray, n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=np.float64).reshape(-1, 1)
    mean = total / n
    return np.maximum(squares - n * mean**2, 0.0) / np.maximum(n - 1.0, 1.0)


def load_groups(folder: Path, halves: bool = True) -> list[Group]:
    """The groups of a built dataset with a control and at least one profile. A
    readout gene with an empty or a repeated symbol is dropped (ambiguous). Without
    ``halves``, the half responses and the normalized sums are left empty (the
    response alone: less memory)."""
    read_json(folder / "manifest.json")  # absent: the dataset is not built
    table = pd.read_parquet(folder / "populations.parquet")
    symbols = pd.read_parquet(folder / "genes.parquet")["symbol"].astype(str)
    keep = np.flatnonzero((symbols != "") & ~symbols.duplicated(keep=False))
    arrays = {
        name: np.load(folder / f"{name}.npy", mmap_mode="r")
        for name in ("sum_log", "sumsq_log", "sum_norm", "sumsq_norm", "half_log")
    }
    half_columns = sorted(c for c in table.columns if c.startswith("half_cells_"))
    stack = None
    if (folder / "stack_mean.npy").exists():
        stack = np.load(folder / "stack_mean.npy", mmap_mode="r")
        if len(stack) != len(table):
            raise ValueError(f"{folder}: stack_mean.npy is of other populations")
    control = table["perturbation_class"] == "control"
    groups = []
    for (cell_line, condition), rows in table.groupby(["cell_line", "condition"]):
        at_control = rows.index[control[rows.index]]
        if len(at_control) != 1:
            continue
        c = int(at_control[0])
        for modality, profiles in rows[~control[rows.index]].groupby("target_modality"):
            at = profiles.index.to_numpy()
            both = np.r_[at, c]

            def rows_of(name: str, index: object = both) -> np.ndarray:
                if isinstance(index, tuple):  # (split, populations) of half_log
                    part = arrays[name][index[0]][index[1]]
                else:
                    part = arrays[name][index]
                return np.asarray(part[:, keep], dtype=np.float64)

            n = table.loc[both, "n_cells"].to_numpy(dtype=np.float64)
            total = rows_of("sum_log")
            mean = total / n[:, None]
            variance = _variance(total, rows_of("sumsq_log"), n)
            half_n = table.loc[both, half_columns].to_numpy(dtype=np.float64).T
            shape = (len(half_columns) if halves else 0, len(at), len(keep))
            a, b = np.empty(shape, np.float32), np.empty(shape, np.float32)
            gap = np.empty((shape[0], shape[2]), np.float32)
            for s in range(shape[0]):
                first = rows_of("half_log", (s, both))
                first_n, second_n = half_n[s][:, None], (n - half_n[s])[:, None]
                with np.errstate(invalid="ignore", divide="ignore"):
                    mean_a, mean_b = first / first_n, (total - first) / second_n
                a[s], b[s] = mean_a[:-1] - mean_a[-1], mean_b[:-1] - mean_b[-1]
                gap[s] = mean_a[-1] - mean_b[-1]
                # a half of fewer than 2 cells, of the profile or of the control
                short = np.minimum(first_n, second_n)[:, 0] < 2
                a[s][short[:-1] | short[-1]] = np.nan
                b[s][short[:-1] | short[-1]] = np.nan
            first_row = profiles.iloc[0]
            groups.append(
                Group(
                    dataset=str(first_row["dataset"]),
                    cell_line=str(cell_line),
                    depmap_model_id=str(first_row["depmap_model_id"]),
                    cellosaurus_id=str(first_row["cellosaurus_id"]),
                    condition=str(condition),
                    target_modality=str(modality),
                    genes=symbols.to_numpy()[keep],
                    targets=profiles["targets"].astype(str).to_numpy(),
                    n=n[:-1].astype(np.int64),
                    n_control=int(n[-1]),
                    response=(mean[:-1] - mean[-1]).astype(np.float32),
                    error=(variance[:-1] / n[:-1, None] + variance[-1] / n[-1]).astype(
                        np.float32
                    ),
                    half_a=a,
                    half_b=b,
                    norm_sum=rows_of("sum_norm") if halves else np.empty((0, 0)),
                    norm_sumsq=rows_of("sumsq_norm") if halves else np.empty((0, 0)),
                    norm_n=n,
                    control_gap=gap,
                    batches_with_control=profiles["batches_with_control"].to_numpy(),
                    stack=None if stack is None else stack[at] - stack[c],
                    control_variance=variance[-1].astype(np.float32),
                    half_n=half_n[: shape[0]],
                    dropped_genes=len(symbols) - len(keep),
                )
            )
    return groups


def reliability(group: Group) -> pd.DataFrame:
    """Per profile: its cells, the across-gene correlation of the two half responses,
    their cross-product and squared difference (each the mean over the splits where
    both halves have 2 cells; ``splits``: how many), the magnitude of the response
    and the change of the target itself (NaN: the target is not a readout gene)."""
    names = ("half_correlation", "cross_product", "squared_difference")
    total = {name: np.zeros(len(group.targets)) for name in names}
    splits = np.zeros(len(group.targets), dtype=np.int64)
    for a, b in zip(group.half_a, group.half_b):
        rows = np.flatnonzero(~np.isnan(a[:, 0]))
        a, b = a[rows].astype(np.float64), b[rows].astype(np.float64)
        ca, cb = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            total["half_correlation"][rows] += (ca * cb).sum(axis=1) / np.sqrt(
                (ca**2).sum(axis=1) * (cb**2).sum(axis=1)
            )
        total["cross_product"][rows] += (a * b).sum(axis=1)
        total["squared_difference"][rows] += ((a - b) ** 2).sum(axis=1)
        splits[rows] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        table = pd.DataFrame(
            {"target": group.targets, "n_cells": group.n, "splits": splits}
            | {name: total[name] / splits for name in names}
        )
    response = group.response.astype(np.float64)
    table["magnitude"] = np.linalg.norm(response, axis=1)
    own = group.own
    table["target_change"] = np.where(
        own >= 0, response[np.arange(len(own)), np.maximum(own, 0)], np.nan
    )
    return table


#: the last (group, fit and siblings, signal): the settings of a fold share one signal
_LAST: list = []


def _line_signal(group: Group, fit: np.ndarray) -> tuple[np.ndarray | None, int]:
    covariances = []
    for a, b in zip(group.half_a, group.half_b):
        rows = fit & ~np.isnan(a[:, 0])
        if rows.sum() < 2:
            continue
        a, b = a[rows].astype(np.float64), b[rows].astype(np.float64)
        covariances.append(
            ((a - a.mean(axis=0)) * (b - b.mean(axis=0))).sum(axis=0) / (len(a) - 1)
        )
    if not covariances:
        return None, 0
    support = int((fit & ~np.isnan(group.half_a[:, :, 0]).all(axis=0)).sum())
    return np.mean(covariances, axis=0), support


def signal(group: Group, fit: np.ndarray) -> tuple[np.ndarray, int]:
    """Per gene, the split covariance of the half responses over the fit profiles
    with both halves (not clipped: negative values stay for the reports), and the
    number of those profiles (the support; fewer than 2 in every line: all NaN). The
    covariance is that of each line of the source (``group`` and its ``siblings``,
    centred inside the line), the lines with equal weights; a sibling's profile of a
    target that ``fit`` leaves out is left out."""
    key = (fit.tobytes(), tuple(id(other) for other in group.siblings))
    if _LAST and _LAST[0] is group and _LAST[1] == key:
        return _LAST[2]
    held = set(group.targets[~fit])
    lines = [_line_signal(group, fit)] + [
        _line_signal(other, ~np.isin(other.targets, list(held)))
        for other in group.siblings
    ]
    found = [covariance for covariance, _ in lines if covariance is not None]
    result = (np.full(len(group.genes), np.nan), 0)
    if found:
        result = (np.mean(found, axis=0), sum(support for _, support in lines))
    _LAST[:] = [group, key, result]
    return result


def shrunk_half_correlation(group: Group) -> np.ndarray:
    """Per profile, the across-gene correlation of the two shrunk half responses (the
    mean over the splits where both halves have 2 cells; NaN: none). Each half is
    shrunk as ``shrunk`` shrinks the response, with the signal of all profiles and the
    error variance at the cell counts of the half and of its control half (the
    variance of a cell: that of the whole population)."""
    covariance, support = signal(group, np.ones(len(group.targets), dtype=bool))
    out = np.full(len(group.targets), np.nan)
    if support < 2 or group.half_n is None:
        return out
    wanted = np.maximum(covariance, 0.0)
    control = group.control_variance.astype(np.float64)
    n = group.n[:, None].astype(np.float64)
    of_cell = (group.error.astype(np.float64) - control / group.n_control) * n
    total, splits = np.zeros(len(out)), np.zeros(len(out))
    for a, b, first in zip(group.half_a, group.half_b, group.half_n):
        rows = np.flatnonzero(~np.isnan(a[:, 0]))
        halves = []
        for values, cells, cells_control in (
            (a, first[:-1], first[-1]),
            (b, group.n - first[:-1], group.n_control - first[-1]),
        ):
            values = values[rows].astype(np.float64)
            error = of_cell[rows] / cells[rows, None] + control / cells_control
            with np.errstate(invalid="ignore", divide="ignore"):
                q = np.where(wanted + error > 0, wanted / (wanted + error), 0.0)
            mean = values.mean(axis=0)
            part = q * (values - mean)  # the mean of the half is the same for a gene
            halves.append(part + mean - (part + mean).mean(axis=1, keepdims=True))
        ca, cb = halves
        with np.errstate(invalid="ignore", divide="ignore"):
            total[rows] += (ca * cb).sum(axis=1) / np.sqrt(
                (ca**2).sum(axis=1) * (cb**2).sum(axis=1)
            )
        splits[rows] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(splits > 0, total / splits, np.nan)


def shrunk(group: Group, fit: np.ndarray) -> np.ndarray | None:
    """The shrunk response of every profile (None: no signal estimate)."""
    covariance, support = signal(group, fit)
    if support < 2:
        return None
    wanted = np.maximum(covariance, 0.0)
    mean = group.response[fit].astype(np.float64).mean(axis=0)
    error = group.error.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.where(wanted + error > 0, wanted / (wanted + error), 0.0)
    return (mean + q * (group.response - mean)).astype(np.float32)


def hvg_order(group: Group, fit: np.ndarray) -> np.ndarray:
    """The readout genes from the most to the least variable over the cells of the
    fit profiles and the control: the dispersion (variance over mean of the
    normalized counts, in log), standardized inside ``HVG_BINS`` equal-width bins of
    log1p of the mean. A gene with no dispersion or in a bin without spread is left
    out. Ties: by gene symbol."""
    rows = np.r_[fit, True]
    n = group.norm_n[rows].sum()
    total, squares = (
        group.norm_sum[rows].sum(axis=0),
        group.norm_sumsq[rows].sum(axis=0),
    )
    mean = total / n
    variance = np.maximum(squares - n * mean**2, 0.0) / (n - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        dispersion = np.log(variance / mean)
    defined = np.isfinite(dispersion)
    level = np.log1p(mean)
    edges = np.linspace(level[defined].min(), level[defined].max(), HVG_BINS + 1)
    which = np.clip(np.digitize(level, edges[1:-1]), 0, HVG_BINS - 1)
    score = np.full(len(mean), np.nan)
    for k in range(HVG_BINS):
        inside = defined & (which == k)
        if inside.sum() > 1 and dispersion[inside].std() > 0:
            score[inside] = (
                dispersion[inside] - dispersion[inside].mean()
            ) / dispersion[inside].std()
    kept = np.flatnonzero(np.isfinite(score))
    return kept[np.lexsort((group.genes[kept], -score[kept]))]


def principal_components(
    values: np.ndarray, fit: np.ndarray, rank: int
) -> np.ndarray | None:
    """The scores of every row on the first ``rank`` components of the centred fit
    rows, not whitened (None: the fit rows do not support the rank)."""
    from sklearn.decomposition import PCA

    if rank > min(int(fit.sum()) - 1, values.shape[1]):
        return None
    model = PCA(rank, svd_solver="randomized", random_state=SEED).fit(values[fit])
    return model.transform(values).astype(np.float32)


def representation(
    name: str, group: Group, fit: np.ndarray
) -> tuple[np.ndarray | None, dict]:
    """The setting ``name`` of ``SETTINGS`` for every profile (profiles x width), fit
    on the profiles of ``fit``; None with the reason in the record when the group
    does not support it. The record holds the width and what was available."""
    kind, _, size = name.rpartition("_")
    if name == "raw":
        return group.response, {"width": int(group.response.shape[1])}
    if name == "stack_delta":
        if group.stack is None:
            return None, {"reason": "no frozen Stack-Large embedding of the dataset"}
        return group.stack, {"width": int(group.stack.shape[1])}
    size = int(size)
    if kind == "pca":
        values = principal_components(group.response, fit, size)
    elif kind == "denoised_pca":
        values = shrunk(group, fit)
        if values is None:
            return None, {
                "reason": "no signal estimate: under 2 fit profiles with halves"
            }
        values = principal_components(values, fit, size)
    elif kind == "hvg":
        order = hvg_order(group, fit)
        if len(order) < size:
            return None, {
                "reason": "too few genes with a dispersion",
                "available": len(order),
            }
        values = group.response[:, np.sort(order[:size])]
    elif kind == "reproducible":
        covariance, support = signal(group, fit)
        positive = np.flatnonzero(np.nan_to_num(covariance) > 0)
        if len(positive) < size:
            return None, {
                "reason": "too few genes with a positive split covariance",
                "available": int(len(positive)),
                "support": support,
            }
        order = positive[np.lexsort((group.genes[positive], -covariance[positive]))]
        values = group.response[:, np.sort(order[:size])]
    else:
        raise ValueError(f"unknown response setting {name!r}")
    if values is None:
        return None, {
            "reason": "the fit profiles do not support the rank",
            "available": int(min(fit.sum() - 1, group.response.shape[1])),
        }
    return values, {"width": int(values.shape[1])}
