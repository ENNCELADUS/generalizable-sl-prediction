"""Values of a benchmark row that come from the training labels alone (the root-cause
plan, ``docs/specs/2026-12-09-sl-root-cause-improvement-design.md`` §4 and §4.1).

``oriented_z``: the continuous score of a training row in its screen.
``class_percentile``: its percentile in its class of its screen. ``soft_target``: the
target of the pair loss. ``confidence_weight``: the weight of a row in the
confidence-weighted cross-entropy. ``pair_lookup``: what the other training lines say
of a row's pair. ``training`` is a boolean mask of the rows
(``conditional.training_rows``: the training lines' genetic screens with both
classes); no value reads a row outside it, so a validation or test label never enters
a value.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

#: The values of one block of ``pair_lookup``: the SL fraction, the mean oriented
#: score over ``Z_LIMIT``, and 1 where another training line has the pair.
BLOCK = 3
#: The strata of ``second_order.key_strata``: one study block for each.
STRATA = 3
#: The clip of the robust z of ``oriented_z``.
Z_LIMIT = 8.0
#: The ``called`` knots of ``soft_target`` with which a called row keeps 1.
KEEP_CALLS = ((0.0, 1.0),)


def lookup_width(by_study: bool) -> int:
    return BLOCK * (1 + STRATA) if by_study else BLOCK


def _training(rows: pd.DataFrame, training: np.ndarray) -> np.ndarray:
    training = np.asarray(training, dtype=bool)
    if (rows["split"].to_numpy()[training] != "train").any():
        raise ValueError("a row outside the training lines is among the training rows")
    return training


def oriented_z(rows: pd.DataFrame, training: np.ndarray) -> np.ndarray:
    """Each training row's continuous score as a robust z in its screen (median and
    MAD, clipped to ``Z_LIMIT``), with the sign that puts the called SL rows of the
    screen above its other rows. The sign is of the screen, not of its study, so
    no value of a screen reads another line. NaN for a row outside ``training``, a
    row without a score, and a screen without spread or in which the two classes
    tie."""
    return screen_oriented_z(rows, _training(rows, training))


def screen_oriented_z(rows: pd.DataFrame, within: np.ndarray) -> np.ndarray:
    """``oriented_z`` on the rows of the mask ``within`` with no check of their side:
    for a report on held-out rows only, never for a value that a model reads."""
    training = np.asarray(within, dtype=bool)
    frame = rows.loc[training, ["list_id", "label"]]
    score = rows.loc[training, "score"].astype(float)
    centred = score - score.groupby(frame["list_id"]).transform("median")
    mad = centred.abs().groupby(frame["list_id"]).transform("median") * 1.4826
    z = (centred / mad.where(mad > 0)).clip(-Z_LIMIT, Z_LIMIT)
    called = z.where(frame["label"] == 1).groupby(frame["list_id"]).transform("mean")
    other = z.where(frame["label"] == 0).groupby(frame["list_id"]).transform("mean")
    sign = np.sign(called - other)
    out = np.full(len(rows), np.nan)
    out[training] = (z * sign.where(sign != 0)).to_numpy()
    return out


def class_percentile(rows: pd.DataFrame, training: np.ndarray) -> np.ndarray:
    """q of each training row: the average rank of its oriented score (``oriented_z``)
    among the finite scores of its class (called SL, not called) in its screen, over
    their number (tied scores share a rank). NaN where the oriented score is NaN."""
    return percentile_of(rows, oriented_z(rows, training))


def percentile_of(rows: pd.DataFrame, z: np.ndarray) -> np.ndarray:
    """The class percentile of ``class_percentile`` for any oriented score ``z``."""
    by = [rows["list_id"].to_numpy(), rows["label"].to_numpy(float)]
    return pd.Series(z).groupby(by).rank(pct=True).to_numpy()


def confidence_weight(
    rows: pd.DataFrame,
    training: np.ndarray,
    scale: float,
    not_called: Sequence[Sequence[float]],
) -> np.ndarray:
    """The raw weight of each row in the confidence-weighted cross-entropy:
    ``1 - 2 scale u(q)`` for a not-called row with a class percentile q, with ``u``
    the piecewise-linear map of the knots ``not_called`` (as in ``soft_target``); 1
    for a called row, a row without q and a row outside ``training``."""
    label = rows["label"].to_numpy(float)
    q = class_percentile(rows, training)
    out = np.ones(len(rows))
    at = (label == 0) & np.isfinite(q)
    out[at] = 1 - 2 * scale * np.interp(q[at], *np.asarray(not_called, float).T)
    if not (out > 0).all():
        raise ValueError("a confidence weight is 0 or below: lower the scale")
    return out


def soft_target(
    rows: pd.DataFrame,
    training: np.ndarray,
    not_called: Sequence[Sequence[float]],
    called: Sequence[Sequence[float]],
) -> np.ndarray:
    """The target of the pair loss for each row: a piecewise-linear map of the
    percentile of its oriented score inside its class (called SL, not called) in its
    screen, so a screen has graded rows at every share of called rows.
    ``not_called`` and ``called``: the knots of each class's map, (percentile,
    target) with rising percentiles; outside the knots the target is that of the
    nearest knot (``KEEP_CALLS``: a called row keeps 1). A row without an oriented
    score and a row outside ``training`` keep their label."""
    label = rows["label"].to_numpy(float)
    rank = class_percentile(rows, training)
    out = label.copy()
    for value, knots in ((0, not_called), (1, called)):
        at = (label == value) & np.isfinite(rank)
        out[at] = np.interp(rank[at], *np.asarray(knots, dtype=float).T)
    return out


def other_line_values(
    rows: pd.DataFrame, training: np.ndarray, by_study: bool
) -> np.ndarray:
    """For each row, (rows, ``BLOCK``): over the training rows of the row's pair (the
    two genes in either order; with ``by_study``, in the row's study) in every line
    but the row's own, the SL fraction, the mean oriented score over ``Z_LIMIT`` and
    1; zeros where no other training line has the pair. A validation or test row
    reads every training line; a training row never reads its own line."""
    training = _training(rows, training)
    a, b = rows["gene_a"].astype(str), rows["gene_b"].astype(str)
    frame = pd.DataFrame(
        {
            "first": a.where(a < b, b).to_numpy(),
            "second": b.where(a < b, a).to_numpy(),
            "study": rows["study_id"].to_numpy() if by_study else 0,
            "line": rows["model_id"].to_numpy(),
            "label": rows["label"].to_numpy(float),
            "z": oriented_z(rows, training),
        }
    )
    keys = ["study", "first", "second"]

    def sums(by: list[str]) -> np.ndarray:
        groups = frame[training].groupby(by, sort=False)
        table = pd.DataFrame(
            {
                "n": groups["label"].size(),
                "k": groups["label"].sum(),
                "z_sum": groups["z"].sum(),
                "z_n": groups["z"].count(),
            }
        )
        return frame[by].join(table, on=by)[list(table)].fillna(0).to_numpy()

    n, k, z_sum, z_n = (sums(keys) - sums([*keys, "line"])).T
    with np.errstate(invalid="ignore", divide="ignore"):
        fraction = np.where(n > 0, k / n, 0.0)
        mean_z = np.where(z_n > 0, z_sum / z_n / Z_LIMIT, 0.0)
    return np.stack([fraction, mean_z, n > 0], axis=1).astype(np.float32)


def pair_lookup(
    rows: pd.DataFrame,
    training: np.ndarray,
    by_study: bool,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    """The pair lookup of each row, (rows, ``lookup_width(by_study)``): the block of
    ``other_line_values`` over every study; with ``by_study``, then one block for each
    stratum (``strata``: each row's ``second_order.key_strata`` code) that holds the
    block of the row's own study in the row's stratum and zeros in the others, so
    each stratum has weights of its own."""
    pooled = other_line_values(rows, training, False)
    if not by_study:
        return pooled
    if strata is None:
        raise ValueError("the pair lookup by study reads each row's stratum")
    study = other_line_values(rows, training, True)
    out = np.zeros((len(rows), lookup_width(True)), dtype=np.float32)
    out[:, :BLOCK] = pooled
    for stratum in range(STRATA):
        at = np.asarray(strata) == stratum
        start = BLOCK * (1 + stratum)
        out[at, start : start + BLOCK] = study[at]
    return out
