"""Second-order line x pair channel cache builder for the SL model.

Each channel is precomputed once for the benchmark's unique pair keys
(``gene_a``, ``gene_b``, ``combinatorial``; sorted genes on combinatorial rows,
stored order on anchor rows), centred per pair over the centring lines, scaled
by one SD per column over the centred entries of the non-constant pairs on
those lines, and written as float16 under one fail-closed root manifest
(``<out>/manifest.json``) recording the split SHA-256 and the sorted fit lines.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import torch
from sklearn.kernel_ridge import KernelRidge

from src.data.depmap import read_depmap_matrix
from src.data.io import read_json, write_json, write_npy, write_parquet
from src.data.splits import FixedSplit, assert_fit_eligible
from src.eval.accuracy import line_spearmans
from src.experiments.config import read_yaml, require_keys
from src.experiments.linear_model.base import linear_model_inputs, stages
from src.experiments.run_dir import open_manifest, record_step
from src.experiments.sl import embedding
from src.experiments.sl.conditional import FULL, bridged_rows, predictions
from src.experiments.sl.gene_in_line import (
    as_float16,
    read_copy_number,
    read_mutation_matrix,
)
from src.linear_model.bridge import affine_inputs
from src.linear_model.folds import patient_folds
from src.linear_model.linear_model import LinearModelSpec, fit_linear_model
from src.linear_model.space import quantile_normalize
from src.linear_model.targets import Definitions, fit_definitions_on, residual_frame

log = logging.getLogger(__name__)

STEPS: Final[tuple[str, ...]] = (
    "residuals",
    "reporters",
    "coverage",
    "hallmark",
    "dna_partner_loss",
    "natloss",
)
KEY_COLUMNS: Final[list[str]] = ["gene_a", "gene_b", "combinatorial"]


def _is_whole_number(value: Any, minimum: int = 1) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate a ``sl_second_order`` config (every key explicit)."""
    config = read_yaml(path)
    require_keys(
        config,
        {
            "kind",
            "seed",
            "embedding",
            "out",
            "gene_in_line",
            "bulk_expression",
            "depmap",
            "folds",
            "reporters",
            "natural_loss",
            "ridge",
            "natloss",
        },
        "config",
    )
    if config["kind"] != "sl_second_order":
        raise ValueError(f"{path} is a {config['kind']} config")
    if not _is_whole_number(config["seed"], minimum=0):
        raise ValueError("seed: a whole number, 0 or above")
    if not _is_whole_number(config["folds"], minimum=2):
        raise ValueError("folds: a whole number, 2 or above")
    require_keys(config["depmap"], {"damaging", "copy_number"}, "depmap")
    reporters = config["reporters"]
    require_keys(reporters, {"top_k", "min_rho", "min_loss_lines"}, "reporters")
    if not _is_whole_number(reporters["top_k"], minimum=1):
        raise ValueError("reporters.top_k: a whole number, 1 or above")
    if not _is_finite_number(reporters["min_rho"]):
        raise ValueError("reporters.min_rho: a finite number")
    if not _is_whole_number(reporters["min_loss_lines"], minimum=1):
        raise ValueError("reporters.min_loss_lines: a whole number, 1 or above")
    natural = config["natural_loss"]
    require_keys(
        natural,
        {"bottom_share", "floor", "coverage_lines", "coverage_lineages"},
        "natural_loss",
    )
    if not (
        _is_finite_number(natural["bottom_share"])
        and 0.0 < float(natural["bottom_share"]) < 1.0
    ):
        raise ValueError("natural_loss.bottom_share: a number between 0 and 1")
    if not _is_finite_number(natural["floor"]):
        raise ValueError("natural_loss.floor: a finite number")
    coverage_lines = natural["coverage_lines"]
    if (
        not isinstance(coverage_lines, list)
        or not coverage_lines
        or not all(_is_whole_number(v, minimum=1) for v in coverage_lines)
    ):
        raise ValueError(
            "natural_loss.coverage_lines: a non-empty list of integers >= 1"
        )
    if not _is_whole_number(natural["coverage_lineages"], minimum=1):
        raise ValueError("natural_loss.coverage_lineages: a whole number, 1 or above")
    ridge = config["ridge"]
    require_keys(ridge, {"alphas"}, "ridge")
    alphas = ridge["alphas"]
    if (
        not isinstance(alphas, list)
        or not alphas
        or not all(_is_finite_number(a) and float(a) > 0.0 for a in alphas)
    ):
        raise ValueError("ridge.alphas: a non-empty list of positive numbers")
    natloss = config["natloss"]
    require_keys(
        natloss,
        {
            "width",
            "rank",
            "min_loss_lines",
            "holdout_folds",
            "batch",
            "learning_rate",
            "weight_decay",
            "max_epochs",
            "patience",
        },
        "natloss",
    )
    for key, minimum in (
        ("width", 1),
        ("rank", 1),
        ("min_loss_lines", 1),
        ("holdout_folds", 2),
        ("batch", 1),
        ("max_epochs", 1),
        ("patience", 1),
    ):
        if not _is_whole_number(natloss[key], minimum=minimum):
            raise ValueError(f"natloss.{key}: a whole number, {minimum} or above")
    if not (
        _is_finite_number(natloss["learning_rate"])
        and float(natloss["learning_rate"]) > 0.0
    ):
        raise ValueError("natloss.learning_rate: a positive number")
    if not (
        _is_finite_number(natloss["weight_decay"])
        and float(natloss["weight_decay"]) >= 0.0
    ):
        raise ValueError("natloss.weight_decay: a number, 0 or above")
    return config


@dataclass
class FitContext:
    """Shared CPU inputs for every second-order cache step."""

    config: dict[str, Any]
    data: embedding.Data
    base: Any
    fit: list[str]
    sl: list[str]
    training: list[str]
    definitions: Definitions
    split: FixedSplit


def check_fit_lines(fit: Sequence[str], split: FixedSplit, sl: Sequence[str]) -> None:
    """Refuse any held-out or unlabelled split line and any SL line in ``fit``."""
    in_split = set(split.all_model_ids)
    for model_id in fit:
        if model_id in in_split:
            assert_fit_eligible(model_id, split)
    leaked = sorted(set(fit) & set(sl))
    if leaked:
        raise ValueError(f"SL lines among the fit lines: {leaked[:10]}")


def fit_context(config: Mapping[str, Any]) -> FitContext:
    """Load the base SL embedding data on CPU and fit definitions on the fit lines."""
    from src.experiments.joint_config import load_config as load_joint_config

    base_config = embedding.load_config(Path(config["embedding"]))
    data, base, _ = embedding.load_data(base_config, torch.device("cpu"))
    fit = [data.lines[i] for i in data.fit.tolist()]
    with_rows = set(data.rows["model_id"])
    sl = [m for m in data.lines if m in with_rows]
    training = [data.lines[i] for i in data.training_lines.tolist()]
    check_fit_lines(fit, base.split, sl)
    joint_config = load_joint_config(Path(base.config["joint_config"]))
    definitions = fit_definitions_on(
        base.gene_effect, fit, data.genes, joint_config["features"]
    )
    return FitContext(
        config=dict(config),
        data=data,
        base=base,
        fit=fit,
        sl=sl,
        training=training,
        definitions=definitions,
        split=base.split,
    )


def file_sha256(path: Path) -> str:
    """Hex SHA-256 of the raw bytes of ``path``."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def open_root_manifest(context: FitContext) -> Path:
    """Open or verify ``<out>/manifest.json`` under the current split and fit lines."""
    base_config = embedding.load_config(Path(context.config["embedding"]))
    settings = {
        "split_sha256": file_sha256(Path(base_config["split"])),
        "fit_lines": sorted(context.fit),
        "embedding": str(context.config["embedding"]),
        "labels": str(base_config["labels"]),
    }
    path = Path(context.config["out"]) / "manifest.json"
    open_manifest(path, settings)
    return path


def pair_keys(rows: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """The unique pair keys (``gene_a``, ``gene_b``, ``combinatorial``; sorted genes
    on a combinatorial row, stored order on an anchor row) and each row's key
    position."""
    combinatorial = (rows["design"] != "anchor").to_numpy(dtype=bool)
    raw_a = rows["gene_a"].fillna("").astype(str).to_numpy()
    raw_b = rows["gene_b"].fillna("").astype(str).to_numpy()
    swap = combinatorial & (raw_a > raw_b)
    frame = pd.DataFrame(
        {
            "gene_a": np.where(swap, raw_b, raw_a),
            "gene_b": np.where(swap, raw_a, raw_b),
            "combinatorial": combinatorial,
        }
    )
    if len(frame) == 0:
        return frame, np.empty(0, dtype=np.int64)
    keys = (
        frame.drop_duplicates()
        .sort_values(KEY_COLUMNS, kind="mergesort")
        .reset_index(drop=True)
    )
    lookup = pd.Series(
        np.arange(len(keys), dtype=np.int64),
        index=pd.MultiIndex.from_frame(keys),
    )
    positions = lookup.reindex(pd.MultiIndex.from_frame(frame)).to_numpy(dtype=np.int64)
    return keys, positions


def _read_raw(
    raw: Callable[[str], np.ndarray],
    model_id: str,
    expected: tuple[int, int] | None,
) -> np.ndarray:
    arr = np.asarray(raw(model_id), dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"{model_id}: expected 2D (pairs, width), got shape {arr.shape}"
        )
    if expected is not None and arr.shape != expected:
        raise ValueError(f"{model_id}: shape {arr.shape}, expected {expected}")
    if np.isinf(arr).any():
        raise ValueError(f"{model_id}: infinite value in raw channel")
    return arr


def centred_channel(
    raw: Callable[[str], np.ndarray],
    centring: Sequence[str],
    lines: Sequence[str],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Per-pair centring and column scaling of a line x pair channel.

    One pass over ``centring`` accumulates each pair's mean and sum of squared
    deviations (Welford, ignoring NaN entries). Each column is divided by one SD
    (``ddof=0``) computed over the centred entries, on ``centring``, of the pairs
    that are not constant there. A pair constant in a column on ``centring`` is
    exactly 0 on every line and does not enter the SD.
    """
    if not centring:
        raise ValueError("centring lines must not be empty")
    shape: tuple[int, int] | None = None
    count: np.ndarray | None = None
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None
    for model_id in centring:
        arr = _read_raw(raw, model_id, shape)
        if shape is None:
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
    m2_sum = np.where(varying, m2, 0.0).sum(axis=0)
    n_sum = np.where(varying, count, 0).sum(axis=0)
    sd = np.sqrt(
        np.divide(m2_sum, n_sum, out=np.zeros(width, dtype=np.float64), where=n_sum > 0)
    )
    scale = np.where(sd > 0.0, sd, 1.0)
    out = np.empty((len(lines), pairs, width), dtype=np.float16)
    for i, model_id in enumerate(lines):
        arr = _read_raw(raw, model_id, shape)
        valid = varying & ~np.isnan(arr)
        scaled = np.where(valid, (arr - mean) / scale, 0.0)
        out[i] = as_float16(scaled, model_id)
    report = {
        "sd": [float(v) for v in sd],
        "constant_pairs": int((~varying).all(axis=1).sum()),
    }
    return out, report


def write_channel(
    root: Path,
    name: str,
    values: np.ndarray,
    keys: pd.DataFrame,
    lines: Sequence[str],
    lines_without_value: Sequence[str],
    report: Mapping[str, Any],
) -> None:
    """Write ``<root>/<name>/{values.npy,pairs.parquet,lines.json,report.json}``."""
    arr = np.asarray(values)
    if arr.ndim != 3:
        raise ValueError(f"{name}: expected 3D (lines, pairs, width), got {arr.shape}")
    if arr.shape[0] != len(lines) or arr.shape[1] != len(keys):
        raise ValueError(
            f"{name}: shape {arr.shape} does not match "
            f"{len(lines)} lines x {len(keys)} keys"
        )
    if list(keys.columns) != KEY_COLUMNS:
        raise ValueError(f"{name}: keys columns {list(keys.columns)} != {KEY_COLUMNS}")
    if len(set(lines)) != len(lines):
        raise ValueError(f"{name}: duplicate lines")
    missing_unknown = sorted(set(lines_without_value) - set(lines))
    if missing_unknown:
        raise ValueError(
            f"{name}: lines_without_value not in lines: {missing_unknown[:10]}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{name}: channel values must be finite")
    stored = as_float16(arr, name)
    if "width" in report and int(report["width"]) != stored.shape[2]:
        raise ValueError(
            f"{name}: report width ({report['width']}) != width ({stored.shape[2]})"
        )
    if "columns" in report and len(report["columns"]) != stored.shape[2]:
        raise ValueError(
            f"{name}: report columns ({len(report['columns'])}) != "
            f"width ({stored.shape[2]})"
        )
    directory = Path(root) / name
    write_npy(directory / "values.npy", stored)
    write_parquet(directory / "pairs.parquet", keys.reset_index(drop=True))
    write_json(directory / "lines.json", list(lines))
    payload = {
        **dict(report),
        "width": int(stored.shape[2]),
        "lines_without_value": list(lines_without_value),
    }
    write_json(directory / "report.json", payload)


def read_pair_channel(
    cache: Path,
    lines: Sequence[str],
    rows: pd.DataFrame,
    fit: Sequence[str],
    split: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read a channel cache and fail closed on any split, fit-line, line or key
    mismatch.

    Returns ``(values, row_positions, lines_without_value)`` where ``values`` has
    shape ``(len(lines), cache_pairs, width)`` (float16) ordered by ``lines``,
    ``row_positions`` maps each row of ``rows`` to its pair index in ``values``,
    and ``lines_without_value`` lists the requested lines that hold no value.
    """
    cache = Path(cache)
    manifest_path = cache.parent / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path}: missing root manifest for channel {cache}"
        )
    manifest = read_json(manifest_path)
    if (
        not isinstance(manifest, Mapping)
        or "settings" not in manifest
        or not isinstance(manifest["settings"], Mapping)
    ):
        raise ValueError(f"{manifest_path}: malformed manifest")
    settings = manifest["settings"]
    for key in ("split_sha256", "fit_lines"):
        if key not in settings:
            raise ValueError(f"{manifest_path}: missing settings.{key}")
    if settings["split_sha256"] != file_sha256(Path(split)):
        raise ValueError(
            f"{cache}: split sha256 mismatch (cache was built under another split)"
        )
    if sorted(settings["fit_lines"]) != sorted(fit):
        raise ValueError(
            f"{cache}: fit_lines mismatch (cache was built under another fit-line set)"
        )
    cached_lines = read_json(cache / "lines.json")
    if len(set(cached_lines)) != len(cached_lines):
        raise ValueError(f"{cache}: duplicate entries in lines.json")
    line_at = {m: i for i, m in enumerate(cached_lines)}
    missing_lines = [m for m in lines if m not in line_at]
    if missing_lines:
        raise ValueError(
            f"{cache}: {len(missing_lines)} benchmark lines absent from lines.json: "
            f"{missing_lines[:10]}"
        )
    cached_keys = pd.read_parquet(cache / "pairs.parquet")
    if list(cached_keys.columns) != KEY_COLUMNS:
        raise ValueError(
            f"{cache}: pairs.parquet columns {list(cached_keys.columns)} != "
            f"{KEY_COLUMNS}"
        )
    if cached_keys.duplicated().any():
        raise ValueError(f"{cache}: duplicate pair keys in pairs.parquet")
    raw_values = np.load(cache / "values.npy")
    if raw_values.ndim != 3:
        raise ValueError(f"{cache}: expected 3D values.npy, got {raw_values.shape}")
    if raw_values.shape[0] != len(cached_lines) or raw_values.shape[1] != len(
        cached_keys
    ):
        raise ValueError(
            f"{cache}: values.npy shape {raw_values.shape} does not match "
            f"{len(cached_lines)} lines x {len(cached_keys)} keys"
        )
    values = np.ascontiguousarray(
        raw_values[[line_at[m] for m in lines]], dtype=np.float16
    )
    if not np.isfinite(values).all():
        raise ValueError(f"{cache}: non-finite values in values.npy")
    report = read_json(cache / "report.json")
    for key in ("width", "lines_without_value"):
        if key not in report:
            raise ValueError(f"{cache}: report.json missing {key}")
    if int(report["width"]) != values.shape[2]:
        raise ValueError(
            f"{cache}: report width {report['width']} != values width {values.shape[2]}"
        )
    if len(rows) == 0:
        positions = np.empty(0, dtype=np.int64)
    else:
        row_keys, row_pos = pair_keys(rows)
        cache_lookup = pd.Series(
            np.arange(len(cached_keys), dtype=np.int64),
            index=pd.MultiIndex.from_frame(cached_keys),
        )
        mapped = cache_lookup.reindex(pd.MultiIndex.from_frame(row_keys))
        if mapped.isna().any():
            absent = row_keys.loc[mapped.isna().to_numpy()]
            sample = absent.head(5).to_dict("records")
            raise ValueError(
                f"{cache}: {int(mapped.isna().sum())} benchmark pair keys absent "
                f"from pairs.parquet: {sample}"
            )
        positions = mapped.to_numpy(dtype=np.int64)[row_pos]
    requested = set(lines)
    lines_without_value = [m for m in report["lines_without_value"] if m in requested]
    return values, positions, lines_without_value


def _all_lines(context: FitContext) -> list[str]:
    """Fit lines followed by benchmark (SL) lines, verified disjoint."""
    overlap = sorted(set(context.fit) & set(context.sl))
    if overlap:
        raise ValueError(f"SL lines among the fit lines: {overlap[:10]}")
    return [*context.fit, *context.sl]


def fit_folds(context: FitContext) -> dict[str, int]:
    """Patient-grouped folds over ``context.fit``."""
    patients = context.base.models["patient_id"].to_dict()
    return patient_folds(
        context.fit,
        patients,
        n_folds=int(context.config["folds"]),
        seed=int(context.config["seed"]),
    )


def measured_residuals(context: FitContext) -> pd.DataFrame:
    """Measured GeneEffect residuals ``(y - mu_fit) / sigma_fit`` for fit + SL lines.

    A line absent from ``base.gene_effect`` receives a row of NaN.
    """
    lines = _all_lines(context)
    frame = residual_frame(context.base.gene_effect, lines, context.definitions)
    return frame.div(context.definitions.residual_scale, axis=1)


def _linear_input_rows(context: FitContext, lines: Sequence[str]) -> pd.DataFrame:
    """Expression input rows for the bridged linear model: bridged pseudo-bulk for
    single-cell lines, ``base.bridge.bulk`` for bulk-only lines in it, and DepMap
    bulk RNA quantile-normalised to ``base.profile`` for any bulk-only SL line
    outside ``base.bridge.bulk``."""
    base = context.base
    _, bridged, _ = bridged_rows(base)
    space = list(bridged.columns)
    in_bridged = set(bridged.index)
    in_bulk = set(base.bridge.bulk.index)
    sc_lines = [m for m in lines if m in in_bridged]
    bulk_in_bridge = [m for m in lines if m not in in_bridged and m in in_bulk]
    extra_bulk = [m for m in lines if m not in in_bridged and m not in in_bulk]
    parts: list[pd.DataFrame] = []
    if sc_lines:
        parts.append(bridged.loc[sc_lines, space])
    if bulk_in_bridge:
        parts.append(base.bridge.bulk.loc[bulk_in_bridge, space])
    if extra_bulk:
        raw_bulk = read_depmap_matrix(Path(context.config["bulk_expression"]))
        missing = [m for m in extra_bulk if m not in raw_bulk.index]
        if missing:
            raise ValueError(
                f"lines without bridged pseudo-bulk or DepMap bulk RNA: {missing[:10]}"
            )
        parts.append(quantile_normalize(raw_bulk.loc[extra_bulk, space], base.profile))
    if not parts:
        return pd.DataFrame(index=pd.Index(lines), columns=space, dtype=np.float64)
    return pd.concat(parts).loc[list(lines)]


def linear_residuals(context: FitContext) -> pd.DataFrame:
    """Bridged linear-model GeneEffect residuals for fit + SL lines in
    ``(y - mu_fit) / sigma_fit`` units.

    Fitted strictly on the bulk rows of the fit lines that have bulk RNA (expression
    components fitted on those rows alone). Fit lines are predicted out of fold over
    ``fit_folds(context)``; SL lines are predicted by the full fit.
    """
    base = context.base
    lm_config = base.config
    reference = lm_config["reference"]
    experiment = lm_config["experiments"][reference["experiment"]]
    if experiment["kind"] != "affine":
        raise ValueError(
            f"linear_residuals requires an affine bridge experiment, got "
            f"{experiment['kind']!r}"
        )
    inputs = affine_inputs(base.bridge, experiment["settings"][0])
    fit_bulk = [m for m in context.fit if m in inputs.expression.index]
    if not fit_bulk:
        raise ValueError("no fit line has bulk RNA in base.bridge.bulk")
    inputs = replace(inputs, expression=inputs.expression.loc[fit_bulk])
    # Restrict base.labelled and single_cell_train inside linear_model_inputs so no
    # SL line's GeneEffect can even be read into lm_inputs.residual.
    base_fit = replace(
        base,
        definitions=context.definitions,
        labelled=tuple(fit_bulk),
        bridge=replace(base.bridge, single_cell_train=()),
    )
    lm_inputs = linear_model_inputs(base_fit, inputs)
    spec = LinearModelSpec(
        tuple(
            stages(
                lm_config,
                reference["block_set"],
                reference["components_penalty"],
                reference["gene_penalty"],
            )
        )
    )
    folds = fit_folds(context)
    readers = {
        FULL: fit_linear_model(
            spec, lm_inputs, fit_lines=fit_bulk, encoder_lines=fit_bulk
        )
    }
    for fold in sorted(set(folds.values())):
        fold_fit = [m for m in fit_bulk if folds[m] != fold]
        if not fold_fit:
            raise ValueError(f"fold {fold} leaves no bulk fit lines")
        readers[fold] = fit_linear_model(
            spec, lm_inputs, fit_lines=fold_fit, encoder_lines=fold_fit
        )
    all_lines = _all_lines(context)
    input_rows = _linear_input_rows(context, all_lines)
    assignment = {**folds, **{m: FULL for m in context.sl}}
    predicted = predictions(readers, assignment, input_rows)
    return predicted.loc[all_lines, list(context.definitions.genes)]


def mean_cell_embeddings(data: embedding.Data, lines: Sequence[str]) -> pd.DataFrame:
    """Mean cell embedding of each line in ``lines`` from ``data.cells`` and
    ``data.offsets`` (weighted by ``data.prior`` when soft subgroups are present)."""
    position = {m: i for i, m in enumerate(data.lines)}
    cells = data.cells.detach().cpu().numpy().astype(np.float64)
    offsets = data.offsets.detach().cpu().numpy()
    prior = (
        None
        if data.prior is None
        else data.prior.detach().cpu().numpy().astype(np.float64)
    )
    rows = np.empty((len(lines), cells.shape[1]), dtype=np.float64)
    for out_i, model_id in enumerate(lines):
        if model_id not in position:
            raise ValueError(f"line {model_id} is absent from data.lines")
        i = position[model_id]
        start, stop = int(offsets[i]), int(offsets[i + 1])
        if stop <= start:
            raise ValueError(f"line {model_id} has no cell embeddings")
        block = cells[start:stop]
        if prior is None:
            rows[out_i] = block.mean(axis=0)
        else:
            weights = prior[start:stop]
            total = float(weights.sum())
            if total <= 0.0:
                raise ValueError(f"line {model_id} has non-positive cell weights")
            rows[out_i] = (weights[:, None] * block).sum(axis=0) / total
    return pd.DataFrame(rows, index=list(lines))


def _spearman_subset(
    predicted: pd.DataFrame,
    measured: pd.DataFrame,
    lines: Sequence[str],
    selective: Sequence[str],
) -> dict[str, Any]:
    with_truth = [
        m for m in lines if m in measured.index and bool(measured.loc[m].notna().any())
    ]
    if not with_truth or not selective:
        return {"lines": len(with_truth), "scored": 0, "line_spearman": None}
    values = line_spearmans(predicted.loc[with_truth], measured, selective)
    finite = values[np.isfinite(values)]
    return {
        "lines": len(with_truth),
        "scored": int(len(finite)),
        "line_spearman": float(finite.mean()) if len(finite) else None,
    }


def _spearman_telemetry(
    predicted: pd.DataFrame, measured: pd.DataFrame, context: FitContext
) -> dict[str, Any]:
    """Mean per-line Spearman over selective genes: fit lines (OOF), all SL lines
    with GeneEffect, and each SL split side."""
    selective = list(context.definitions.selective)
    out: dict[str, Any] = {
        "fit": _spearman_subset(predicted, measured, context.fit, selective),
        "sl": _spearman_subset(predicted, measured, context.sl, selective),
    }
    rows = context.data.rows
    sl_set = set(context.sl)
    if "split" in rows.columns and "model_id" in rows.columns:
        for side in ("train", "val", "test"):
            members = sorted(
                set(rows.loc[rows["split"] == side, "model_id"].tolist()) & sl_set
            )
            out[side] = _spearman_subset(predicted, measured, members, selective)
    return out


def stack_residuals(context: FitContext) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Multi-output linear kernel ridge from Stack-Large mean cell embeddings to
    fit-line GeneEffect residuals in ``(y - mu_fit) / sigma_fit`` units.

    Each fold centres X and Y on its training fold only (exact dual ridge with
    intercept; never reads the held-out fold). ``alpha`` is chosen from
    ``config["ridge"]["alphas"]`` by minimum out-of-fold squared error over finite
    targets; the full fit on all fit lines at the chosen ``alpha`` predicts the SL
    lines.
    """
    fit = list(context.fit)
    sl = list(context.sl)
    all_lines = _all_lines(context)
    genes = list(context.definitions.genes)
    x_all = mean_cell_embeddings(context.data, all_lines)
    x_fit = x_all.loc[fit].to_numpy(dtype=np.float64)
    measured = measured_residuals(context)
    y_raw = measured.loc[fit].to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(y_raw)
    if not finite_mask.any():
        raise ValueError("fit lines have no finite GeneEffect targets")
    y_fit = np.where(finite_mask, y_raw, 0.0)
    folds = fit_folds(context)
    fold_ids = np.array([folds[m] for m in fit], dtype=int)
    unique_folds = sorted(set(fold_ids.tolist()))

    oof_mse: dict[str, float] = {}
    best_alpha: float | None = None
    best_mse = math.inf
    best_oof: np.ndarray | None = None
    for raw_alpha in context.config["ridge"]["alphas"]:
        alpha = float(raw_alpha)
        oof_pred = np.empty_like(y_fit)
        for fold in unique_folds:
            val_mask = fold_ids == fold
            train_mask = ~val_mask
            x_tr, y_tr = x_fit[train_mask], y_fit[train_mask]
            x_mean = x_tr.mean(axis=0)
            y_mean = y_tr.mean(axis=0)
            model = KernelRidge(kernel="linear", alpha=alpha)
            model.fit(x_tr - x_mean, y_tr - y_mean)
            oof_pred[val_mask] = y_mean + model.predict(x_fit[val_mask] - x_mean)
        mse = float(np.square(oof_pred[finite_mask] - y_raw[finite_mask]).mean())
        oof_mse[str(raw_alpha)] = mse
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha
            best_oof = oof_pred
    assert best_alpha is not None and best_oof is not None

    if sl:
        x_sl = x_all.loc[sl].to_numpy(dtype=np.float64)
        x_mean = x_fit.mean(axis=0)
        y_mean = y_fit.mean(axis=0)
        full_model = KernelRidge(kernel="linear", alpha=best_alpha)
        full_model.fit(x_fit - x_mean, y_fit - y_mean)
        sl_pred = y_mean + full_model.predict(x_sl - x_mean)
        values = np.vstack([best_oof, sl_pred])
    else:
        values = best_oof

    frame = pd.DataFrame(values, index=all_lines, columns=genes)
    report = {
        "alpha": float(best_alpha),
        "oof_mse": oof_mse,
        "line_spearman": _spearman_telemetry(frame, measured, context),
    }
    return frame, report


def natural_loss(context: FitContext, genes: Sequence[str]) -> pd.DataFrame:
    """Boolean natural-loss indicator (fit lines x ``genes``).

    A gene is lost in a fit line when any of three rules holds:
    1. A damaging mutation call (``> 0`` in DepMap damaging mutations).
    2. A deep copy-number loss (``2^v - 1 < 2^-0.8``, the rule of
       ``gene_in_line.depmap_copy_number``).
    3. Expression at or below the per-gene ``bottom_share`` percentile across the
       fit lines AND strictly below ``floor`` (``log2(TPM + 1) < 1.0``). A fit line
       without DepMap bulk RNA reads its bridged pseudo-bulk row.

    A gene or line absent from a matrix is "not lost" by that rule.
    """
    fit = list(context.fit)
    gene_list = list(genes)
    if not fit or not gene_list:
        return pd.DataFrame(False, index=fit, columns=gene_list, dtype=bool)
    upper = [str(g).upper() for g in gene_list]

    damaging = read_mutation_matrix(Path(context.config["depmap"]["damaging"]))
    dam_vals = damaging.reindex(index=fit, columns=upper).to_numpy(dtype=np.float64)
    is_damaging = np.isfinite(dam_vals) & (dam_vals > 0.0)

    copy_number = read_copy_number(Path(context.config["depmap"]["copy_number"]))
    cn_vals = copy_number.reindex(index=fit, columns=upper).to_numpy(dtype=np.float64)
    finite_cn = np.isfinite(cn_vals)
    is_deep_loss = np.zeros_like(finite_cn, dtype=bool)
    is_deep_loss[finite_cn] = (2.0 ** cn_vals[finite_cn] - 1.0) < (2.0**-0.8)

    bulk = read_depmap_matrix(Path(context.config["bulk_expression"]))
    expr = bulk.reindex(index=fit, columns=upper).to_numpy(dtype=np.float64)
    missing_bulk = [m for m in fit if m not in bulk.index]
    if missing_bulk:
        _, bridged, _ = bridged_rows(context.base)
        bridged_sub = bridged.reindex(index=missing_bulk, columns=upper).to_numpy(
            dtype=np.float64
        )
        fit_pos = {m: i for i, m in enumerate(fit)}
        for row_i, model_id in enumerate(missing_bulk):
            expr[fit_pos[model_id]] = bridged_sub[row_i]

    bottom_share = float(context.config["natural_loss"]["bottom_share"])
    floor = float(context.config["natural_loss"]["floor"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        threshold = np.nanpercentile(expr, 100.0 * bottom_share, axis=0)
    is_low_expr = (
        np.isfinite(expr)
        & np.isfinite(threshold)[None, :]
        & (expr <= threshold[None, :])
        & (expr < floor)
    )
    lost = is_damaging | is_deep_loss | is_low_expr
    return pd.DataFrame(lost, index=fit, columns=gene_list, dtype=bool)


def residuals(context: FitContext) -> dict[str, Any]:
    """Step ``residuals``: write linear, stack and measured residual tables
    (float32) under ``<out>/residuals/`` and return telemetry for the manifest."""
    measured = measured_residuals(context)
    linear = linear_residuals(context)
    stack, stack_report = stack_residuals(context)
    res_dir = Path(context.config["out"]) / "residuals"
    tables = (("linear", linear), ("stack", stack), ("measured", measured))
    for name, frame in tables:
        write_parquet(res_dir / f"{name}.parquet", frame.astype(np.float32))
    linear_spearman = _spearman_telemetry(linear, measured, context)
    payload: dict[str, Any] = {
        "rows": int(len(measured)),
        "genes": int(measured.shape[1]),
        "fit_lines": int(len(context.fit)),
        "sl_lines": int(len(context.sl)),
        "tables": {
            name: {
                "rows": int(len(frame)),
                "nan_share": (
                    float(frame.isna().to_numpy().mean()) if frame.size else 0.0
                ),
            }
            for name, frame in tables
        },
        "ridge": {
            "alpha": stack_report["alpha"],
            "oof_mse": stack_report["oof_mse"],
        },
        "line_spearman": {
            "linear": linear_spearman,
            "stack": stack_report["line_spearman"],
        },
    }
    log.info(
        "residuals: %d lines x %d genes, ridge alpha=%g, fit OOF Spearman "
        "linear=%s stack=%s",
        payload["rows"],
        payload["genes"],
        stack_report["alpha"],
        linear_spearman["fit"]["line_spearman"],
        stack_report["line_spearman"]["fit"]["line_spearman"],
    )
    return payload


def _unimplemented(step: str) -> dict[str, Any]:
    raise NotImplementedError(f"second_order step {step!r} is not implemented yet")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--steps", choices=STEPS, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config)
    context = fit_context(config)
    manifest = open_root_manifest(context)
    steps: dict[str, Callable[[], dict[str, Any]]] = {
        step: (lambda step=step: _unimplemented(step)) for step in STEPS
    }
    steps["residuals"] = lambda: residuals(context)
    payload = steps[args.steps]()
    record_step(manifest, args.steps, payload)
    log.info("%s: done", args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
