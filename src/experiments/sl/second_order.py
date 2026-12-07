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
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.kernel_ridge import KernelRidge
from torch import Tensor, nn

from src.data.depmap import read_depmap_matrix
from src.data.io import read_json, write_json, write_npy, write_parquet
from src.data.splits import FixedSplit, assert_fit_eligible
from src.eval.accuracy import line_spearmans
from src.experiments.config import read_yaml, require_keys
from src.experiments.linear_model.base import linear_model_inputs, stages
from src.experiments.run_dir import open_manifest, record_step
from src.experiments.sl import embedding
from src.experiments.sl.second_order_r2 import (
    NatlossContrastData as NatlossContrastData,
    NatlossContrastModel as NatlossContrastModel,
    bh_fdr as bh_fdr,
    dna_gated_v2 as dna_gated_v2,
    fit_natloss_v2 as fit_natloss_v2,
    key_strata as key_strata,
    load_reporter_sets as load_reporter_sets,
    natloss_contrast_examples as natloss_contrast_examples,
    natloss_pairs_v2 as natloss_pairs_v2,
    natloss_v2 as natloss_v2,
    reporter_sets_v2 as reporter_sets_v2,
    reporters_v2 as reporters_v2,
    save_reporter_sets as save_reporter_sets,
    stratify_channel as stratify_channel,
)
from src.experiments.sl.conditional import (
    FULL,
    bridged_rows,
    predictions,
    training_rows,
)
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
from src.model.stage_one import GeneEncoder

log = logging.getLogger(__name__)

STEPS: Final[tuple[str, ...]] = (
    "residuals",
    "reporters",
    "reporters_v2",
    "coverage",
    "hallmark",
    "dna_partner_loss",
    "dna_gated_v2",
    "natloss",
    "natloss_v2",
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
            "reporters_v2",
            "natural_loss",
            "ridge",
            "natloss",
            "natloss_v2",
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
    reporters_v2_cfg = config["reporters_v2"]
    require_keys(
        reporters_v2_cfg,
        {
            "top_k",
            "fdr",
            "joint_min_rho",
            "joint_min_lines",
            "silenced_min_rho",
            "silenced_min_lines",
            "null_check_sample",
        },
        "reporters_v2",
    )
    if not _is_whole_number(reporters_v2_cfg["top_k"], minimum=1):
        raise ValueError("reporters_v2.top_k: a whole number, 1 or above")
    if not (
        _is_finite_number(reporters_v2_cfg["fdr"])
        and 0.0 < float(reporters_v2_cfg["fdr"]) <= 1.0
    ):
        raise ValueError("reporters_v2.fdr: a number in (0, 1]")
    if not (
        _is_finite_number(reporters_v2_cfg["joint_min_rho"])
        and 0.0 <= float(reporters_v2_cfg["joint_min_rho"]) <= 1.0
    ):
        raise ValueError("reporters_v2.joint_min_rho: a number in [0, 1]")
    if not _is_whole_number(reporters_v2_cfg["joint_min_lines"], minimum=3):
        raise ValueError("reporters_v2.joint_min_lines: a whole number, 3 or above")
    if not (
        _is_finite_number(reporters_v2_cfg["silenced_min_rho"])
        and 0.0 <= float(reporters_v2_cfg["silenced_min_rho"]) <= 1.0
    ):
        raise ValueError("reporters_v2.silenced_min_rho: a number in [0, 1]")
    if not _is_whole_number(reporters_v2_cfg["silenced_min_lines"], minimum=3):
        raise ValueError("reporters_v2.silenced_min_lines: a whole number, 3 or above")
    if not _is_whole_number(reporters_v2_cfg["null_check_sample"], minimum=0):
        raise ValueError("reporters_v2.null_check_sample: a whole number, 0 or above")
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
    natloss_v2_cfg = config["natloss_v2"]
    require_keys(
        natloss_v2_cfg,
        {
            "width",
            "hidden",
            "rank",
            "min_loss_lines",
            "min_loss_lineages",
            "min_intact_lines",
            "holdout_folds",
            "batch",
            "learning_rate",
            "weight_decay",
            "max_epochs",
            "patience",
        },
        "natloss_v2",
    )
    for key, minimum in (
        ("width", 1),
        ("hidden", 1),
        ("rank", 1),
        ("min_loss_lines", 1),
        ("min_loss_lineages", 1),
        ("min_intact_lines", 1),
        ("holdout_folds", 2),
        ("batch", 1),
        ("max_epochs", 1),
        ("patience", 1),
    ):
        if not _is_whole_number(natloss_v2_cfg[key], minimum=minimum):
            raise ValueError(f"natloss_v2.{key}: a whole number, {minimum} or above")
    if not (
        _is_finite_number(natloss_v2_cfg["learning_rate"])
        and float(natloss_v2_cfg["learning_rate"]) > 0.0
    ):
        raise ValueError("natloss_v2.learning_rate: a positive number")
    if not (
        _is_finite_number(natloss_v2_cfg["weight_decay"])
        and float(natloss_v2_cfg["weight_decay"]) >= 0.0
    ):
        raise ValueError("natloss_v2.weight_decay: a number, 0 or above")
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


def _natural_loss_with_stats(
    context: FitContext, genes: Sequence[str]
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compute the boolean natural-loss table on ``context.fit`` along with counts
    of how many fit lines read DepMap bulk RNA vs bridged pseudo-bulk for the
    expression floor."""
    fit = list(context.fit)
    gene_list = list(genes)
    if not fit or not gene_list:
        return (
            pd.DataFrame(False, index=fit, columns=gene_list, dtype=bool),
            {"fit_lines": len(fit), "fit_lines_bridged_expression_floor": 0},
        )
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
    bridged_count = 0
    if missing_bulk:
        _, bridged, _ = bridged_rows(context.base)
        bridged_set = set(bridged.index)
        bridged_count = sum(1 for m in missing_bulk if m in bridged_set)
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
    stats = {
        "fit_lines": len(fit),
        "fit_lines_bridged_expression_floor": int(bridged_count),
    }
    return pd.DataFrame(lost, index=fit, columns=gene_list, dtype=bool), stats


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
    return _natural_loss_with_stats(context, genes)[0]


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


def _paralog_sets(reference: Any) -> dict[str, set[str]]:
    """Directed gene -> set of paralogs from ``reference.paralogs`` (matching
    ``partner_index`` and ``pair_index``)."""
    out: dict[str, set[str]] = {}
    if len(reference.paralogs) == 0:
        return out
    for gene, paralog in zip(
        reference.paralogs["gene"].astype(str),
        reference.paralogs["paralog"].astype(str),
        strict=True,
    ):
        if paralog != gene:
            out.setdefault(gene, set()).add(paralog)
    return out


def _complex_co_members(reference: Any) -> dict[str, set[str]]:
    """Gene -> set of CORUM co-members from ``reference.complexes`` (matching
    ``partner_index``)."""
    members: dict[str, set[str]] = {}
    if len(reference.complexes) == 0:
        return members
    for _, rows in reference.complexes.groupby("complex_id", sort=False):
        group = set(rows["gene"].astype(str))
        for gene in group:
            members.setdefault(gene, set()).update(group - {gene})
    return members


def _pearson_matrix(x: np.ndarray, y: np.ndarray, *, min_obs: int = 3) -> np.ndarray:
    """Pairwise Pearson correlation between columns of ``x`` (n, p) and columns of
    ``y`` (n, q) using matrix products; NaN where fewer than ``min_obs`` jointly
    finite rows exist or either column is constant on those rows."""
    n_rows, p = x.shape
    q = y.shape[1]
    if n_rows < min_obs or p == 0 or q == 0:
        return np.full((p, q), np.nan, dtype=np.float64)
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
        return corr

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
    sx = xc.T @ my
    sy = mx.T @ yc
    sxx = (xc * xc).T @ my
    syy = mx.T @ (yc * yc)
    sxy = xc.T @ yc
    valid_n = n >= float(min_obs)
    n_safe = np.where(valid_n, n, 1.0)
    cov = sxy - (sx * sy) / n_safe
    vx = sxx - (sx * sx) / n_safe
    vy = syy - (sy * sy) / n_safe
    ok = valid_n & (vx > 1e-12) & (vy > 1e-12)
    denom = np.sqrt(np.where(ok, vx * vy, 1.0))
    corr = np.where(ok, cov / denom, np.nan)
    return np.where(ok, np.clip(corr, -1.0, 1.0), np.nan)


def _share(num: int, den: int) -> float:
    return float(num / den) if den > 0 else 0.0


def _reporter_coverage_summary(
    per_key: Mapping[str, np.ndarray], mask: np.ndarray
) -> dict[str, Any]:
    total_pairs = int(mask.sum())
    out: dict[str, Any] = {"pairs": total_pairs}
    for source in ("total", "cocomplex", "coessential"):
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


def reporter_sets(
    context: FitContext, keys: pd.DataFrame, loss: pd.DataFrame
) -> tuple[list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    """Select unbuffered functional reporters and normalized weights for each pair
    key using fit lines only.

    Candidate universe: ``context.definitions.selective`` minus A, B and all
    paralogs of A or B.
    - Source 1 (co-complex): weight 1.0 for candidates sharing a complex with both
      A and B; only when empty, weight 0.5 for candidates sharing a complex with
      A or B.
    - Source 2 (co-essential): on fit lines ``S_A`` where A is lost
      (``|S_A| >= min_loss_lines``), Pearson correlation of ``y_B`` with each
      candidate; symmetrically on ``S_B`` for ``y_A``. Pool both directions
      (keeping the larger ``rho`` if present in both) and keep the ``top_k``
      largest with ``rho >= min_rho``, weight = ``rho``.
    - Combined: a gene in both sources takes the sum of its two weights; weights
      are normalized to sum to 1. A drug anchor row (no gene A) has no reporter.
    """
    rep_cfg = context.config["reporters"]
    top_k = int(rep_cfg["top_k"])
    min_rho = float(rep_cfg["min_rho"])
    min_loss_lines = int(rep_cfg["min_loss_lines"])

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

    # Source 2: strictly fit lines only.
    fit = list(context.fit)
    loss_fit = loss.loc[fit]
    y_fit = context.base.gene_effect.reindex(index=fit, columns=genes).to_numpy(
        dtype=np.float64
    )
    y_sel = y_fit[:, sel_pos] if len(sel_pos) else np.empty((len(fit), 0))

    loss_cols = set(loss_fit.columns)
    eligible_lost: dict[str, np.ndarray] = {}
    partners_by_lost: dict[str, set[str]] = {}
    for ok, ga, gb in zip(valid_key, ga_list, gb_list, strict=True):
        if not ok:
            continue
        for lost_g, partner_g in ((ga, gb), (gb, ga)):
            if partner_g not in gene_to_pos or lost_g not in loss_cols:
                continue
            if lost_g not in eligible_lost:
                mask = loss_fit[lost_g].to_numpy(dtype=bool)
                eligible_lost[lost_g] = (
                    mask if int(mask.sum()) >= min_loss_lines else np.empty(0, bool)
                )
            if eligible_lost[lost_g].size:
                partners_by_lost.setdefault(lost_g, set()).add(partner_g)

    log.info(
        "reporter sets: %d lost genes with enough loss lines, %d selective genes",
        len(partners_by_lost), len(sel_pos),
    )  # fmt: skip
    dir_top: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    if len(sel_pos):
        min_obs = min(3, min_loss_lines)
        for lost_g, partner_set in partners_by_lost.items():
            s_mask = eligible_lost[lost_g]
            partners_g = sorted(partner_set)
            p_cols = [gene_to_pos[h] for h in partners_g]
            corr = _pearson_matrix(
                y_fit[s_mask][:, p_cols], y_sel[s_mask], min_obs=min_obs
            )
            lost_excl = {lost_g} | paralogs.get(lost_g, set())
            for row_j, partner_g in enumerate(partners_g):
                row = corr[row_j].copy()
                excl = lost_excl | {partner_g} | paralogs.get(partner_g, set())
                for g_excl in excl:
                    col = sel_to_col.get(g_excl)
                    if col is not None:
                        row[col] = np.nan
                good = np.flatnonzero(np.isfinite(row) & (row >= min_rho))
                if good.size == 0:
                    continue
                order = np.lexsort((sel_pos[good], -row[good]))
                chosen = good[order[:top_k]]
                dir_top[(lost_g, partner_g)] = (sel_pos[chosen], row[chosen])

    positions: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    cocomplex_count = np.zeros(n_keys, dtype=np.int64)
    coessential_count = np.zeros(n_keys, dtype=np.int64)
    total_count = np.zeros(n_keys, dtype=np.int64)
    cocomplex_both_pairs = 0
    cocomplex_one_pairs = 0

    for i, (ok, ga, gb) in enumerate(zip(valid_key, ga_list, gb_list, strict=True)):
        if not ok:
            positions.append(np.empty(0, dtype=np.int64))
            weights.append(np.empty(0, dtype=np.float64))
            continue
        excl = {ga, gb} | paralogs.get(ga, set()) | paralogs.get(gb, set())

        # Source 1: co-complex
        ca = co_complex_sel.get(ga, set()) - excl
        cb = co_complex_sel.get(gb, set()) - excl
        both = ca & cb
        if both:
            s1 = {gene_to_pos[g]: 1.0 for g in both}
            cocomplex_both_pairs += 1
            cocomplex_count[i] = len(both)
        else:
            one = ca | cb
            s1 = {gene_to_pos[g]: 0.5 for g in one}
            if one:
                cocomplex_one_pairs += 1
                cocomplex_count[i] = len(one)

        # Source 2: co-essential pooled across both directions
        pooled: dict[int, float] = {}
        for pair_dir in ((ga, gb), (gb, ga)):
            found = dir_top.get(pair_dir)
            if found is None:
                continue
            p_arr, r_arr = found
            for pos_val, rho_val in zip(p_arr.tolist(), r_arr.tolist(), strict=True):
                if pos_val not in pooled or rho_val > pooled[pos_val]:
                    pooled[pos_val] = rho_val
        if len(pooled) > top_k:
            kept = sorted(pooled.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
            pooled = dict(kept)
        coessential_count[i] = len(pooled)

        # Combine weights and normalize to sum to 1
        combined: dict[int, float] = dict(s1)
        for pos_val, rho_val in pooled.items():
            combined[pos_val] = combined.get(pos_val, 0.0) + rho_val
        if not combined:
            positions.append(np.empty(0, dtype=np.int64))
            weights.append(np.empty(0, dtype=np.float64))
            continue
        sorted_pos = sorted(combined)
        pos_arr = np.array(sorted_pos, dtype=np.int64)
        w_arr = np.array([combined[p] for p in sorted_pos], dtype=np.float64)
        w_arr /= float(w_arr.sum())
        positions.append(pos_arr)
        weights.append(w_arr)
        total_count[i] = len(pos_arr)

    per_key = {
        "total": total_count,
        "cocomplex": cocomplex_count,
        "coessential": coessential_count,
    }
    summary = _reporter_coverage_summary(per_key, np.ones(n_keys, dtype=bool))
    summary["cocomplex"]["both_pairs"] = int(cocomplex_both_pairs)
    summary["cocomplex"]["one_pairs"] = int(cocomplex_one_pairs)
    summary["per_key"] = per_key
    return positions, weights, summary


@dataclass(frozen=True)
class PaddedReporters:
    """The reporter lists of every pair as flat arrays (one segment for each pair
    with a reporter), for scoring a line without a pair x reporter table."""

    indices: np.ndarray  # (reporters of all pairs,) gene positions
    weights: np.ndarray  # (reporters of all pairs,)
    starts: np.ndarray  # (pairs with a reporter,) first entry of each segment
    pair_at: np.ndarray  # (pairs with a reporter,) the pair of each segment
    has_reporters: np.ndarray  # (pairs,)


def pad_reporter_sets(
    positions: Sequence[np.ndarray], weights: Sequence[np.ndarray]
) -> PaddedReporters:
    """Pack the ragged reporter lists into flat arrays for vectorised scoring."""
    n_pairs = len(positions)
    if len(weights) != n_pairs:
        raise ValueError(
            f"positions ({n_pairs}) and weights ({len(weights)}) length mismatch"
        )
    sizes = np.fromiter((len(p) for p in positions), dtype=np.int64, count=n_pairs)
    has_reporters = sizes > 0
    pair_at = np.flatnonzero(has_reporters)
    starts = np.concatenate([[0], np.cumsum(sizes[pair_at])[:-1]]).astype(np.int64)
    held = [positions[i] for i in pair_at]
    indices = np.concatenate(held) if held else np.empty(0, dtype=np.int64)
    flat = np.concatenate([weights[i] for i in pair_at]) if held else np.empty(0)
    return PaddedReporters(
        indices.astype(np.int64), flat.astype(np.float64), starts, pair_at,
        has_reporters,
    )  # fmt: skip


def reporter_values(
    sets: PaddedReporters
    | tuple[Sequence[np.ndarray], Sequence[np.ndarray]]
    | tuple[Sequence[np.ndarray], Sequence[np.ndarray], Mapping[str, Any]],
    residual_row: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute ``(pairs, 2)`` reporter scalars ``(-sum w*r, -min r)`` for one
    line's residual vector.

    A reporter without a finite value leaves that line's mean and minimum (the
    remaining weights are rescaled to sum to 1). A pair with reporters that all
    lack values in this line is NaN (so ``centred_channel`` centres it to 0); a
    pair with no reporter at all is a constant 0.
    """
    packed = (
        sets
        if isinstance(sets, PaddedReporters)
        else pad_reporter_sets(sets[0], sets[1])
    )
    row = np.asarray(residual_row, dtype=np.float64)
    if row.ndim != 1:
        raise ValueError(f"residual_row must be 1D, got shape {row.shape}")
    out = np.zeros((len(packed.has_reporters), 2), dtype=np.float64)
    if len(packed.indices) == 0:
        return out
    vals = row[packed.indices]
    valid = np.isfinite(vals)
    # every segment holds at least one entry, so reduceat reads no empty segment
    w_sum = np.add.reduceat(np.where(valid, packed.weights, 0.0), packed.starts)
    total = np.add.reduceat(np.where(valid, packed.weights * vals, 0.0), packed.starts)
    least = np.minimum.reduceat(np.where(valid, vals, np.inf), packed.starts)
    has_val = np.isfinite(least)
    out[packed.pair_at, 0] = np.where(
        has_val, -total / np.where(has_val, w_sum, 1.0), np.nan
    )
    out[packed.pair_at, 1] = np.where(has_val, -least, np.nan)
    return out


@dataclass(frozen=True)
class _OtherParalogIndex:
    """Padded (pairs x max_p) indices of ``(paralogs(A) | paralogs(B)) \\ {A, B}``
    on a ``wide_expression`` gene axis, padded with ``len(wide_genes)``."""

    wide_genes: tuple[str, ...]
    padded: np.ndarray


@dataclass(frozen=True)
class _GeneInLineMeta:
    """Gene axes and alignment arrays of the raw ``gene_in_line`` caches."""

    root: Path
    wide_genes: tuple[str, ...]
    mut_align: np.ndarray | None
    cn_align: np.ndarray | None


def _load_gene_in_line_meta(root: Path, *, with_dna: bool) -> _GeneInLineMeta:
    root = Path(root)
    wide_genes = tuple(read_json(root / "wide_expression" / "genes.json"))
    if not with_dna:
        return _GeneInLineMeta(root, wide_genes, None, None)

    def align(name: str) -> np.ndarray | None:
        genes_path = root / name / "genes.json"
        if not genes_path.is_file():
            return None
        cache_genes = read_json(genes_path)
        at = {g: i for i, g in enumerate(cache_genes)}
        return np.array([at.get(g, -1) for g in wide_genes], dtype=np.int64)

    return _GeneInLineMeta(
        root, wide_genes, align("depmap_mutation"), align("depmap_copy_number")
    )


def _build_other_paralog_index(
    keys: pd.DataFrame,
    reference: Any,
    wide_genes: Sequence[str],
    valid_genes: Collection[str] | None = None,
) -> _OtherParalogIndex:
    wide_pos = {g: i for i, g in enumerate(wide_genes)}
    sentinel = len(wide_genes)
    paralogs = _paralog_sets(reference)
    valid_set = None if valid_genes is None else set(valid_genes)

    ga_list = keys["gene_a"].fillna("").astype(str).tolist()
    gb_list = keys["gene_b"].fillna("").astype(str).tolist()
    comb_list = keys["combinatorial"].to_numpy(dtype=bool).tolist()

    rows_idx: list[list[int]] = []
    max_p = 0
    for ga, gb, comb in zip(ga_list, gb_list, comb_list, strict=True):
        if (
            not ga
            or not gb
            or (not comb and valid_set is not None and ga not in valid_set)
        ):
            rows_idx.append([])
            continue
        others = (paralogs.get(ga, set()) | paralogs.get(gb, set())) - {ga, gb}
        mapped = sorted(wide_pos[p] for p in others if p in wide_pos)
        rows_idx.append(mapped)
        if len(mapped) > max_p:
            max_p = len(mapped)
    padded = np.full((len(keys), max_p), sentinel, dtype=np.int64)
    for i, mapped in enumerate(rows_idx):
        if mapped:
            padded[i, : len(mapped)] = mapped
    return _OtherParalogIndex(tuple(wide_genes), padded)


def _read_wide_flags(
    root: Path, line: str, n_genes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(present, silenced)`` boolean arrays of length ``n_genes + 1``
    (last slot is False sentinel) from raw ``wide_expression/<line>.npy``."""
    path = root / "wide_expression" / f"{line}.npy"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: missing wide_expression cache for {line}")
    arr = np.load(path, mmap_mode="r").astype(np.float64)
    if arr.shape != (n_genes, 2):
        raise ValueError(f"{path}: shape {arr.shape}, expected ({n_genes}, 2)")
    present = np.zeros(n_genes + 1, dtype=bool)
    silenced = np.zeros(n_genes + 1, dtype=bool)
    ok = np.isfinite(arr).all(axis=1)
    present[:n_genes] = ok
    silenced[:n_genes] = ok & (arr[:, 1] > 0.0)
    return present, silenced


def _read_dna_loss_flags(
    root: Path,
    name: str,
    line: str,
    col: int,
    align: np.ndarray | None,
    n_wide: int,
) -> np.ndarray:
    """Return boolean loss flags aligned to ``wide_genes`` (+ sentinel) from a
    raw DepMap gene-in-line cache; all-False if the line or cache is absent."""
    out = np.zeros(n_wide + 1, dtype=bool)
    if align is None:
        return out
    path = root / name / f"{line}.npy"
    if not path.is_file():
        return out
    arr = np.load(path, mmap_mode="r")
    if arr.ndim != 2 or arr.shape[1] <= col:
        raise ValueError(f"{path}: unexpected shape {arr.shape} for column {col}")
    on = align >= 0
    if not on.any():
        return out
    vals = arr[align[on], col].astype(np.float64)
    out[:n_wide][on] = np.isfinite(vals) & (vals > 0.0)
    return out


def _resolve_paralog_inputs(
    keys: pd.DataFrame,
    *,
    with_dna: bool,
    context: FitContext | None,
    gene_in_line: Path | None,
    reference: Any,
    valid_genes: Collection[str] | None,
    meta: _GeneInLineMeta | None,
    paralog_index: _OtherParalogIndex | None,
) -> tuple[_GeneInLineMeta, _OtherParalogIndex]:
    if context is not None:
        if gene_in_line is None:
            gene_in_line = Path(context.config["gene_in_line"])
        if reference is None:
            reference = context.base.reference
        if valid_genes is None:
            valid_genes = context.definitions.genes
    if meta is None:
        if gene_in_line is None:
            raise ValueError("pass either context or gene_in_line")
        meta = _load_gene_in_line_meta(Path(gene_in_line), with_dna=with_dna)
    if paralog_index is None:
        if reference is None:
            raise ValueError("pass either context or reference")
        paralog_index = _build_other_paralog_index(
            keys, reference, meta.wide_genes, valid_genes
        )
    return meta, paralog_index


def gate_values(
    raw_linear: np.ndarray,
    keys: pd.DataFrame,
    line: str,
    *,
    context: FitContext | None = None,
    gene_in_line: Path | None = None,
    reference: Any = None,
    valid_genes: Collection[str] | None = None,
    meta: _GeneInLineMeta | None = None,
    paralog_index: _OtherParalogIndex | None = None,
) -> np.ndarray:
    """Compute ``(pairs, 1)`` raw gated linear reporter scalar:
    ``x_mean(A, B, c) * (1 - active(A, B, c))`` where ``active`` is the share of
    other paralogs ``(paralogs(A) | paralogs(B)) \\ {A, B}`` held in
    ``wide_expression`` with silenced flag 0 (0 when no such paralog is held)."""
    raw_arr = np.asarray(raw_linear, dtype=np.float64)
    if raw_arr.ndim == 2:
        x_mean = raw_arr[:, 0]
    elif raw_arr.ndim == 1:
        x_mean = raw_arr
    else:
        raise ValueError(f"raw_linear must be 1D or 2D, got shape {raw_arr.shape}")
    if len(x_mean) != len(keys):
        raise ValueError(
            f"raw_linear length ({len(x_mean)}) != keys length ({len(keys)})"
        )
    resolved_meta, resolved_index = _resolve_paralog_inputs(
        keys,
        with_dna=False,
        context=context,
        gene_in_line=gene_in_line,
        reference=reference,
        valid_genes=valid_genes,
        meta=meta,
        paralog_index=paralog_index,
    )
    n_pairs = len(keys)
    if resolved_index.padded.shape[1] == 0:
        return x_mean[:, None].copy()
    present, silenced = _read_wide_flags(
        resolved_meta.root, line, len(resolved_meta.wide_genes)
    )
    ok = present[resolved_index.padded]
    n_ok = ok.sum(axis=1)
    n_active = (ok & ~silenced[resolved_index.padded]).sum(axis=1)
    active = np.divide(
        n_active,
        n_ok,
        out=np.zeros(n_pairs, dtype=np.float64),
        where=n_ok > 0,
    )
    return (x_mean * (1.0 - active))[:, None]


def _read_residual_table(
    res_dir: Path,
    name: str,
    required_lines: Sequence[str],
    genes: Sequence[str],
) -> tuple[np.ndarray, dict[str, int]]:
    path = res_dir / f"{name}.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path}: run --steps residuals before --steps reporters"
        )
    frame = pd.read_parquet(path)
    if list(frame.columns) != list(genes):
        raise ValueError(f"{path}: gene columns do not match context.definitions.genes")
    missing = [m for m in required_lines if m not in frame.index]
    if missing:
        raise ValueError(f"{path}: missing {len(missing)} lines, e.g. {missing[:10]}")
    sub = frame.loc[list(required_lines)]
    return sub.to_numpy(dtype=np.float64), {m: i for i, m in enumerate(required_lines)}


def reporters(context: FitContext) -> dict[str, Any]:
    """Step ``reporters``: select functional reporters on fit lines and write the
    four reporter channel caches (``reporter_measured``, ``reporter_linear``,
    ``reporter_stack``, ``reporter_gate_linear``)."""
    out = Path(context.config["out"])
    res_dir = out / "residuals"
    all_lines = _all_lines(context)
    genes = list(context.definitions.genes)

    keys, _ = pair_keys(context.data.rows)
    loss_genes = sorted((set(keys["gene_a"]) | set(keys["gene_b"])) & set(genes))
    log.info(
        "reporters: %d pair keys, natural loss of %d genes", len(keys), len(loss_genes)
    )
    loss = natural_loss(context, loss_genes)
    log.info("reporters: natural loss done, choosing the reporter sets")
    positions, weights, rep_counts = reporter_sets(context, keys, loss)
    padded = pad_reporter_sets(positions, weights)
    log.info("reporters: %d reporter entries in all pairs", len(padded.indices))

    channel_reports: dict[str, Any] = {}
    linear_arr: np.ndarray | None = None
    linear_at: dict[str, int] | None = None

    for source in ("measured", "linear", "stack"):
        arr, line_at = _read_residual_table(res_dir, source, all_lines, genes)
        if source == "linear":
            linear_arr, linear_at = arr, line_at
        values, report = centred_channel(
            lambda m, a=arr, at=line_at: reporter_values(padded, a[at[m]]),
            context.fit,
            context.sl,
        )
        lines_without_value: list[str] = []
        if source == "measured":
            for i, model_id in enumerate(context.sl):
                if not np.isfinite(arr[line_at[model_id]]).any():
                    values[i] = 0.0
                    lines_without_value.append(model_id)
        name = f"reporter_{source}"
        log.info("reporters: channel %s computed", name)
        meta_report = {
            "columns": ["mean", "min"],
            "centring": "fit",
            "source": source,
            **report,
        }
        write_channel(
            out, name, values, keys, context.sl, lines_without_value, meta_report
        )
        channel_reports[name] = {
            **meta_report,
            "width": 2,
            "lines_without_value": lines_without_value,
        }

    assert linear_arr is not None and linear_at is not None
    gil_meta = _load_gene_in_line_meta(
        Path(context.config["gene_in_line"]), with_dna=False
    )
    p_index = _build_other_paralog_index(
        keys, context.base.reference, gil_meta.wide_genes, context.definitions.genes
    )
    gate_vals, gate_report = centred_channel(
        lambda m: gate_values(
            reporter_values(padded, linear_arr[linear_at[m]]),
            keys,
            m,
            meta=gil_meta,
            paralog_index=p_index,
        ),
        context.training,
        context.sl,
    )
    gate_meta = {
        "columns": ["mean_gated"],
        "centring": "training",
        "source": "linear_gated",
        **gate_report,
    }
    write_channel(
        out, "reporter_gate_linear", gate_vals, keys, context.sl, [], gate_meta
    )
    channel_reports["reporter_gate_linear"] = {
        **gate_meta,
        "width": 1,
        "lines_without_value": [],
    }

    rep_summary = {k: v for k, v in rep_counts.items() if k != "per_key"}
    payload = {
        "pairs": int(len(keys)),
        "reporters": rep_summary,
        "channels": channel_reports,
    }
    log.info(
        "reporters: %d pairs, >=1 reporter=%d (>=3=%d), oracle missing lines=%d",
        len(keys),
        rep_summary["total"]["ge_1"],
        rep_summary["total"]["ge_3"],
        len(channel_reports["reporter_measured"]["lines_without_value"]),
    )
    return payload


def partner_loss(
    keys: pd.DataFrame,
    line: str,
    with_dna: bool = True,
    *,
    context: FitContext | None = None,
    gene_in_line: Path | None = None,
    reference: Any = None,
    valid_genes: Collection[str] | None = None,
    meta: _GeneInLineMeta | None = None,
    paralog_index: _OtherParalogIndex | None = None,
) -> np.ndarray:
    """Compute ``(pairs, 2)`` partner-loss scalars ``(frac_other_lost,
    all_other_lost)`` for one line.

    A paralog in ``(paralogs(A) | paralogs(B)) \\ {A, B}`` counts only where the
    line holds its ``wide_expression`` value. With ``with_dna=True``, a paralog
    is lost if damaging mutation (col 0 > 0), deep copy-number loss (col 1 > 0),
    or silenced (``wide_expression`` col 1 > 0); where DNA is absent, falls back
    directly to ``wide_expression`` col 1 with no presence column. Both scalars
    are 0 when no paralog counts.
    """
    resolved_meta, resolved_index = _resolve_paralog_inputs(
        keys,
        with_dna=with_dna,
        context=context,
        gene_in_line=gene_in_line,
        reference=reference,
        valid_genes=valid_genes,
        meta=meta,
        paralog_index=paralog_index,
    )
    n_pairs = len(keys)
    out = np.zeros((n_pairs, 2), dtype=np.float64)
    if resolved_index.padded.shape[1] == 0:
        return out
    n_wide = len(resolved_meta.wide_genes)
    present, silenced = _read_wide_flags(resolved_meta.root, line, n_wide)
    lost = silenced
    if with_dna:
        mut_lost = _read_dna_loss_flags(
            resolved_meta.root,
            "depmap_mutation",
            line,
            0,
            resolved_meta.mut_align,
            n_wide,
        )
        cn_lost = _read_dna_loss_flags(
            resolved_meta.root,
            "depmap_copy_number",
            line,
            1,
            resolved_meta.cn_align,
            n_wide,
        )
        lost = silenced | mut_lost | cn_lost
    ok = present[resolved_index.padded]
    n_ok = ok.sum(axis=1)
    n_lost = (ok & lost[resolved_index.padded]).sum(axis=1)
    has_any = n_ok > 0
    out[:, 0] = np.divide(
        n_lost,
        n_ok,
        out=np.zeros(n_pairs, dtype=np.float64),
        where=has_any,
    )
    out[:, 1] = np.where(has_any & (n_lost == n_ok), 1.0, 0.0)
    return out


def hallmark_membership(keys: pd.DataFrame, reference: Any) -> np.ndarray:
    """Boolean ``(pairs, n_sets)`` matrix (50 sets on ``hallmark.tsv``), True
    only when BOTH ``gene_a`` and ``gene_b`` belong to the set (sets sorted by
    name)."""
    table = reference.hallmark
    sets = sorted(table["gene_set"].dropna().astype(str).unique().tolist())
    n_keys = len(keys)
    if not sets or n_keys == 0:
        return np.zeros((n_keys, len(sets)), dtype=bool)
    h_genes = sorted(table["gene"].dropna().astype(str).unique().tolist())
    g_to_i = {g: i for i, g in enumerate(h_genes)}
    s_to_j = {s: j for j, s in enumerate(sets)}
    sentinel = len(h_genes)
    in_set = np.zeros((sentinel + 1, len(sets)), dtype=bool)
    clean = table.dropna(subset=["gene_set", "gene"])
    g_idx = [g_to_i[g] for g in clean["gene"].astype(str)]
    s_idx = [s_to_j[s] for s in clean["gene_set"].astype(str)]
    in_set[g_idx, s_idx] = True

    idx_a = np.array(
        [g_to_i.get(g, sentinel) for g in keys["gene_a"].fillna("").astype(str)],
        dtype=np.int64,
    )
    idx_b = np.array(
        [g_to_i.get(g, sentinel) for g in keys["gene_b"].fillna("").astype(str)],
        dtype=np.int64,
    )
    return in_set[idx_a] & in_set[idx_b]


def flipping_keys(rows: pd.DataFrame, keys: pd.DataFrame) -> np.ndarray:
    """Boolean per pair key: True when some ``(study_id, design, pair_key)`` has
    both an SL call (label == 1) and a non-SL call (label == 0) in different
    training lines among ``training_rows(rows)``. No held-out label is read."""
    n_keys = len(keys)
    out = np.zeros(n_keys, dtype=bool)
    if n_keys == 0 or len(rows) == 0:
        return out
    keep = training_rows(rows)
    if not keep.any():
        return out
    sub = rows.loc[
        keep, ["study_id", "design", "model_id", "gene_a", "gene_b", "label"]
    ]
    combinatorial = (sub["design"] != "anchor").to_numpy(dtype=bool)
    raw_a = sub["gene_a"].fillna("").astype(str).to_numpy()
    raw_b = sub["gene_b"].fillna("").astype(str).to_numpy()
    swap = combinatorial & (raw_a > raw_b)
    row_frame = pd.DataFrame(
        {
            "gene_a": np.where(swap, raw_b, raw_a),
            "gene_b": np.where(swap, raw_a, raw_b),
            "combinatorial": combinatorial,
        }
    )
    lookup = pd.Series(
        np.arange(n_keys, dtype=np.int64),
        index=pd.MultiIndex.from_frame(keys[KEY_COLUMNS]),
    )
    key_pos = lookup.reindex(pd.MultiIndex.from_frame(row_frame)).to_numpy()
    in_keys = np.isfinite(key_pos)
    if not in_keys.any():
        return out
    work = pd.DataFrame(
        {
            "study_id": sub["study_id"].to_numpy()[in_keys],
            "design": sub["design"].to_numpy()[in_keys],
            "key_pos": key_pos[in_keys].astype(np.int64),
            "model_id": sub["model_id"].to_numpy()[in_keys],
            "is_pos": (sub["label"].to_numpy()[in_keys] == 1),
            "is_neg": (sub["label"].to_numpy()[in_keys] == 0),
        }
    )
    # Keep only rows with binary call 0 or 1 so nunique(model_id) reflects lines
    # participating in an SL or non-SL call (matching cross_line_examples).
    work = work[work["is_pos"] | work["is_neg"]]
    if len(work) == 0:
        return out
    grouped = work.groupby(["study_id", "design", "key_pos"], sort=False).agg(
        has_pos=("is_pos", "any"),
        has_neg=("is_neg", "any"),
        n_lines=("model_id", "nunique"),
    )
    flips = grouped[grouped["has_pos"] & grouped["has_neg"] & (grouped["n_lines"] >= 2)]
    if len(flips):
        flip_positions = flips.index.get_level_values("key_pos").to_numpy(
            dtype=np.int64
        )
        out[flip_positions] = True
    return out


def coverage(context: FitContext) -> dict[str, Any]:
    """Step ``coverage``: compute the four Wave 1 coverage items for all keys and
    for flipping keys, plus the count of fit lines reading a bridged row for the
    expression floor, and write ``<out>/coverage.json``."""
    rows = context.data.rows
    keys, row_pos = pair_keys(rows)
    n_keys = len(keys)
    all_key_mask = np.ones(n_keys, dtype=bool)
    is_flipping = flipping_keys(rows, keys)
    flip_row_mask = is_flipping[row_pos] if len(rows) else np.zeros(0, dtype=bool)

    genes = set(context.definitions.genes)
    loss_genes = sorted((set(keys["gene_a"]) | set(keys["gene_b"])) & genes)
    loss, loss_stats = _natural_loss_with_stats(context, loss_genes)

    # Item 1: reporters (>=1 and >=3, by source)
    _, _, rep_counts = reporter_sets(context, keys, loss)
    rep_all = _reporter_coverage_summary(rep_counts["per_key"], all_key_mask)
    rep_flip = _reporter_coverage_summary(rep_counts["per_key"], is_flipping)

    # Item 2: natural loss (>= coverage_lines[0], and >= coverage_lines[-1]
    # across >= coverage_lineages)
    nl_cfg = context.config["natural_loss"]
    cov_lines = [int(v) for v in nl_cfg["coverage_lines"]]
    n_low = cov_lines[0]
    n_high = cov_lines[-1]
    min_lineages = int(nl_cfg["coverage_lineages"])

    loss_arr = loss.to_numpy(dtype=bool)
    loss_col = {g: i for i, g in enumerate(loss.columns)}
    gene_loss_lines = loss_arr.sum(axis=0)
    fit_lineages = (
        context.base.models["lineage"]
        .reindex(context.fit)
        .fillna("")
        .astype(str)
        .to_numpy()
    )
    gene_loss_lineages = np.zeros(len(loss.columns), dtype=np.int64)
    for lin in sorted({v for v in fit_lineages.tolist() if v}):
        lin_mask = fit_lineages == lin
        gene_loss_lineages += loss_arr[lin_mask].any(axis=0).astype(np.int64)

    ge_low = np.zeros(n_keys, dtype=bool)
    ge_high_lin = np.zeros(n_keys, dtype=bool)
    ga_list = keys["gene_a"].fillna("").astype(str).tolist()
    gb_list = keys["gene_b"].fillna("").astype(str).tolist()
    comb_list = keys["combinatorial"].to_numpy(dtype=bool).tolist()
    for i, (ga, gb, comb) in enumerate(zip(ga_list, gb_list, comb_list, strict=True)):
        check_genes = (ga, gb) if comb else (ga,)
        for g in check_genes:
            col = loss_col.get(g)
            if col is None:
                continue
            if gene_loss_lines[col] >= n_low:
                ge_low[i] = True
            if (
                gene_loss_lines[col] >= n_high
                and gene_loss_lineages[col] >= min_lineages
            ):
                ge_high_lin[i] = True

    def _nl_summary(mask: np.ndarray) -> dict[str, Any]:
        pairs_n = int(mask.sum())
        c_low = int((ge_low & mask).sum())
        c_multi = int((ge_high_lin & mask).sum())
        return {
            "pairs": pairs_n,
            "ge_min_lines": c_low,
            "ge_min_lines_share": _share(c_low, pairs_n),
            "ge_multi_lineage": c_multi,
            "ge_multi_lineage_share": _share(c_multi, pairs_n),
        }

    # Item 3: DNA partner loss differs (benchmark ROWS)
    gil_meta = _load_gene_in_line_meta(
        Path(context.config["gene_in_line"]), with_dna=True
    )
    p_index = _build_other_paralog_index(
        keys, context.base.reference, gil_meta.wide_genes, context.definitions.genes
    )
    row_diff = np.zeros(len(rows), dtype=bool)
    if len(rows):
        row_models = rows["model_id"].astype(str).to_numpy()
        for model_id in context.sl:
            at = np.flatnonzero(row_models == model_id)
            if at.size == 0:
                continue
            with_dna_vals = partner_loss(
                keys, model_id, True, meta=gil_meta, paralog_index=p_index
            )
            rna_only_vals = partner_loss(
                keys, model_id, False, meta=gil_meta, paralog_index=p_index
            )
            key_diff = np.any(with_dna_vals != rna_only_vals, axis=1)
            row_diff[at] = key_diff[row_pos[at]]

    def _dna_summary(mask: np.ndarray) -> dict[str, Any]:
        rows_n = int(mask.sum())
        diff_n = int((row_diff & mask).sum())
        return {
            "rows": rows_n,
            "differs": diff_n,
            "share": _share(diff_n, rows_n),
        }

    # Item 4: Hallmark membership (both genes in >=1 set)
    hm_any = hallmark_membership(keys, context.base.reference).any(axis=1)

    def _hm_summary(mask: np.ndarray) -> dict[str, Any]:
        pairs_n = int(mask.sum())
        cov_n = int((hm_any & mask).sum())
        return {
            "pairs": pairs_n,
            "covered": cov_n,
            "share": _share(cov_n, pairs_n),
        }

    payload: dict[str, Any] = {
        "pairs": {"all": int(n_keys), "flipping": int(is_flipping.sum())},
        "rows": {"all": int(len(rows)), "flipping": int(flip_row_mask.sum())},
        "fit_lines": int(loss_stats["fit_lines"]),
        "fit_lines_bridged_expression_floor": int(
            loss_stats["fit_lines_bridged_expression_floor"]
        ),
        "reporters": {"all": rep_all, "flipping": rep_flip},
        "natural_loss": {
            "thresholds": {
                "lines": n_low,
                "lines_with_lineages": n_high,
                "lineages": min_lineages,
            },
            "all": _nl_summary(all_key_mask),
            "flipping": _nl_summary(is_flipping),
        },
        "dna_partner_loss_differs": {
            "all": _dna_summary(np.ones(len(rows), dtype=bool)),
            "flipping": _dna_summary(flip_row_mask),
        },
        "hallmark_both": {
            "all": _hm_summary(all_key_mask),
            "flipping": _hm_summary(is_flipping),
        },
    }
    write_json(Path(context.config["out"]) / "coverage.json", payload)
    log.info(
        "coverage: %d pairs (%d flipping), reporters>=1=%d, natloss>=%d=%d, "
        "dna_diff_rows=%d/%d, hallmark=%d, bridged_floor=%d/%d",
        n_keys,
        int(is_flipping.sum()),
        rep_all["total"]["ge_1"],
        n_low,
        payload["natural_loss"]["all"]["ge_min_lines"],
        payload["dna_partner_loss_differs"]["all"]["differs"],
        len(rows),
        payload["hallmark_both"]["all"]["covered"],
        payload["fit_lines_bridged_expression_floor"],
        payload["fit_lines"],
    )
    return payload


def expression_frame(context: FitContext) -> pd.DataFrame:
    """Return ``context.data.expression`` as a float64 DataFrame (lines x genes),
    failing closed on column-count or column-order drift against ``bridged_rows``."""
    expr = context.data.expression.detach().cpu().numpy().astype(np.float64)
    if expr.ndim != 2 or expr.shape[0] != len(context.data.lines):
        raise ValueError(
            f"expression shape {expr.shape} does not match "
            f"{len(context.data.lines)} lines"
        )
    _, bridged, _ = bridged_rows(context.base)
    names = list(bridged.columns)
    if len(names) != expr.shape[1]:
        raise ValueError(
            f"bridged_rows column count ({len(names)}) != "
            f"expression width ({expr.shape[1]})"
        )
    frame = pd.DataFrame(expr, index=list(context.data.lines), columns=names)
    shared_fit = [m for m in context.fit if m in bridged.index]
    if len(shared_fit) < 2:
        raise ValueError(
            f"fewer than 2 fit lines in bridged_rows ({len(shared_fit)}); "
            "cannot verify expression column order"
        )
    x = frame.loc[shared_fit].to_numpy(dtype=np.float64)
    y = bridged.loc[shared_fit, names].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("expression tensor contains non-finite values on fit lines")
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    xn = np.linalg.norm(xc, axis=0)
    yn = np.linalg.norm(yc, axis=0)
    x_sd = np.sqrt(np.mean(xc * xc, axis=0))
    non_constant = x_sd > 1e-6
    denom = xn * yn
    ok = non_constant & np.isfinite(y).all(axis=0) & (denom > 0.0)
    corr = np.full(len(names), np.nan, dtype=np.float64)
    corr[ok] = np.sum(xc[:, ok] * yc[:, ok], axis=0) / denom[ok]
    bad = np.flatnonzero(non_constant & (~np.isfinite(corr) | (corr < 0.999)))
    if bad.size:
        sample = [(names[i], float(corr[i])) for i in bad[:5]]
        raise ValueError(
            f"expression column order mismatch against bridged_rows: "
            f"{bad.size} columns with r < 0.999, e.g. {sample}"
        )
    return frame


def hallmark_activity(context: FitContext) -> pd.DataFrame:
    """Per-line Hallmark set activity (lines x sorted sets), scaled to mean 0 and
    SD 1 (``ddof=0``) over ``context.fit`` only.

    A set with no gene in the expression columns or with SD 0 on ``context.fit``
    has no activity (NaN column).
    """
    expr = expression_frame(context)
    lines = list(context.data.lines)
    table = context.base.reference.hallmark
    sets = sorted(table["gene_set"].dropna().astype(str).unique().tolist())
    if not sets:
        return pd.DataFrame(index=lines, columns=sets, dtype=np.float64)
    if not context.fit:
        raise ValueError("fit lines must not be empty")
    line_pos = {m: i for i, m in enumerate(lines)}
    missing_fit = [m for m in context.fit if m not in line_pos]
    if missing_fit:
        raise ValueError(f"fit lines absent from data.lines: {missing_fit[:10]}")
    fit_idx = np.array([line_pos[m] for m in context.fit], dtype=np.int64)

    set_genes: dict[str, set[str]] = {}
    clean = table.dropna(subset=["gene_set", "gene"])
    for gene_set, gene in zip(
        clean["gene_set"].astype(str), clean["gene"].astype(str), strict=True
    ):
        set_genes.setdefault(gene_set, set()).add(gene)

    expr_arr = expr.to_numpy(dtype=np.float64)
    expr_pos = {g: i for i, g in enumerate(expr.columns)}
    out = np.full((len(lines), len(sets)), np.nan, dtype=np.float64)
    for j, name in enumerate(sets):
        cols = sorted(expr_pos[g] for g in set_genes.get(name, set()) if g in expr_pos)
        if not cols:
            continue
        raw_col = expr_arr[:, cols].mean(axis=1)
        fit_vals = raw_col[fit_idx]
        if not np.isfinite(fit_vals).all():
            continue
        mu = float(fit_vals.mean())
        sd = float(fit_vals.std(ddof=0))
        if not np.isfinite(sd) or sd <= 1e-12:
            continue
        out[:, j] = (raw_col - mu) / sd
    return pd.DataFrame(out, index=lines, columns=sets)


def hallmark(context: FitContext) -> dict[str, Any]:
    """Step ``hallmark``: compute and write the width-1 ``hallmark_both`` channel
    (mean activity of the active Hallmark sets containing both genes of a pair)."""
    out = Path(context.config["out"])
    keys, _ = pair_keys(context.data.rows)
    activity = hallmark_activity(context)
    sets = list(activity.columns)
    act_arr = activity.to_numpy(dtype=np.float64)
    has_activity = np.isfinite(act_arr).all(axis=0)
    sets_without_activity = [
        s for s, ok in zip(sets, has_activity, strict=True) if not ok
    ]

    membership = hallmark_membership(keys, context.base.reference)
    if len(sets):
        membership[:, ~has_activity] = False
    n_shared = membership.sum(axis=1)
    pairs_with_a_shared_set = int((n_shared > 0).sum())

    active_cols = np.flatnonzero(has_activity)
    active_pair_indices = [np.flatnonzero(membership[:, k]) for k in active_cols]
    p_active = act_arr[:, active_cols]
    line_at = {m: i for i, m in enumerate(activity.index)}
    inv_denom = np.where(n_shared > 0, 1.0 / np.maximum(1, n_shared), 0.0)
    n_keys = len(keys)

    def raw(model_id: str) -> np.ndarray:
        vals = np.zeros(n_keys, dtype=np.float64)
        p_row = p_active[line_at[model_id]]
        for k, idx in enumerate(active_pair_indices):
            if idx.size:
                vals[idx] += p_row[k]
        vals *= inv_denom
        return vals[:, None]

    values, report = centred_channel(raw, context.fit, context.sl)
    meta = {
        "columns": ["mean_activity"],
        "centring": "fit",
        "sets": int(has_activity.sum()),
        "sets_without_activity": sets_without_activity,
        "pairs_with_a_shared_set": pairs_with_a_shared_set,
        **report,
    }
    write_channel(out, "hallmark_both", values, keys, context.sl, [], meta)
    payload: dict[str, Any] = {
        "pairs": int(len(keys)),
        "channels": {
            "hallmark_both": {
                **meta,
                "width": 1,
                "lines_without_value": [],
            }
        },
    }
    log.info(
        "hallmark: %d pairs (%d with shared set), %d active sets (%d without activity)",
        len(keys),
        pairs_with_a_shared_set,
        meta["sets"],
        len(sets_without_activity),
    )
    return payload


def dna_partner_loss(context: FitContext) -> dict[str, Any]:
    """Step ``dna_partner_loss``: compute and write the width-2
    ``dna_partner_loss`` channel (``frac_other_lost``, ``all_other_lost``), centred
    on ``context.training``."""
    out = Path(context.config["out"])
    keys, _ = pair_keys(context.data.rows)
    gil_meta = _load_gene_in_line_meta(
        Path(context.config["gene_in_line"]), with_dna=True
    )
    p_index = _build_other_paralog_index(
        keys, context.base.reference, gil_meta.wide_genes, context.definitions.genes
    )
    values, report = centred_channel(
        lambda m: partner_loss(keys, m, True, meta=gil_meta, paralog_index=p_index),
        context.training,
        context.sl,
    )
    meta = {
        "columns": ["frac_other_lost", "all_other_lost"],
        "centring": "training",
        **report,
    }
    write_channel(out, "dna_partner_loss", values, keys, context.sl, [], meta)
    payload: dict[str, Any] = {
        "pairs": int(len(keys)),
        "channels": {
            "dna_partner_loss": {
                **meta,
                "width": 2,
                "lines_without_value": [],
            }
        },
    }
    log.info(
        "dna_partner_loss: %d pairs (%d constant), sd=%s",
        len(keys),
        report["constant_pairs"],
        report["sd"],
    )
    return payload


def line_states(context: FitContext, rank: int | None = None) -> pd.DataFrame:
    """Low-rank principal components of the mean cell embeddings for fit + SL
    lines, fitted on ``context.fit`` with mean 0 and SD 1 (``ddof=0``) there."""
    lines = _all_lines(context)
    resolved_rank = (
        int(context.config["natloss"]["rank"]) if rank is None else int(rank)
    )
    return embedding.principal_components(
        mean_cell_embeddings(context.data, lines), context.fit, resolved_rank
    )


def natloss_holdout(context: FitContext, n_folds: int | None = None) -> list[str]:
    """Fold 0 of the patient-grouped holdout split over ``context.fit``."""
    patients = context.base.models["patient_id"].to_dict()
    resolved_folds = (
        int(context.config["natloss"]["holdout_folds"])
        if n_folds is None
        else int(n_folds)
    )
    folds = patient_folds(
        context.fit,
        patients,
        n_folds=resolved_folds,
        seed=int(context.config["seed"]),
    )
    return [m for m in context.fit if folds[m] == 0]


def natloss_pairs(
    context: FitContext, keys: pd.DataFrame, loss: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Sorted, unique directed training pairs ``(pair_a, pair_b)`` as positions on
    ``context.definitions.genes``: ``A != B``, both on the gene axis, ``A`` lost in
    at least ``natloss.min_loss_lines`` fit lines, ``B`` selective, and ``(A, B)``
    a paralog, complex co-member, or benchmark pair (in either order)."""
    genes = list(context.definitions.genes)
    gene_to_pos = {g: i for i, g in enumerate(genes)}
    min_loss = int(context.config["natloss"]["min_loss_lines"])
    loss_fit = loss.loc[list(context.fit)]
    loss_counts = loss_fit.to_numpy(dtype=bool).sum(axis=0)
    eligible_a = {
        g
        for g, count in zip(loss_fit.columns, loss_counts.tolist(), strict=True)
        if g in gene_to_pos and count >= min_loss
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
        for ga, gb in zip(
            keys["gene_a"].fillna("").astype(str),
            keys["gene_b"].fillna("").astype(str),
            strict=True,
        ):
            _add(ga, gb)
            _add(gb, ga)

    if not pairs:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy()
    arr = np.asarray(sorted(pairs), dtype=np.int64)
    return arr[:, 0].copy(), arr[:, 1].copy()


@dataclass(frozen=True)
class NatlossExamples:
    """Training and holdout residual examples under natural loss of gene A."""

    pair_a: np.ndarray  # (pairs,) int64, gene positions
    pair_b: np.ndarray  # (pairs,) int64, gene positions
    lines: list[str]  # fit lines, axis of ``line``
    pair: np.ndarray  # (examples,) int64
    line: np.ndarray  # (examples,) int64
    target: np.ndarray  # (examples,) float32
    holdout: np.ndarray  # (examples,) bool


def natloss_examples(
    context: FitContext,
    loss: pd.DataFrame,
    holdout: Sequence[str],
    pairs: tuple[np.ndarray, np.ndarray] | None = None,
) -> NatlossExamples:
    """Build side-centred residual examples ``r_B(c) - mean_{S} r_B`` on fit lines
    for every directed pair ``(A, B)`` (grouped by ``A``, vectorised over ``B``)."""
    fit = list(context.fit)
    genes = list(context.definitions.genes)
    if pairs is None:
        keys, _ = pair_keys(context.data.rows)
        pair_a, pair_b = natloss_pairs(context, keys, loss)
    else:
        pair_a = np.asarray(pairs[0], dtype=np.int64)
        pair_b = np.asarray(pairs[1], dtype=np.int64)

    if len(pair_a) == 0:
        return NatlossExamples(
            pair_a=pair_a,
            pair_b=pair_b,
            lines=fit,
            pair=np.empty(0, dtype=np.int64),
            line=np.empty(0, dtype=np.int64),
            target=np.empty(0, dtype=np.float32),
            holdout=np.empty(0, dtype=bool),
        )

    res_dir = Path(context.config["out"]) / "residuals"
    measured, _ = _read_residual_table(res_dir, "measured", fit, genes)
    linear, _ = _read_residual_table(res_dir, "linear", fit, genes)
    residual = measured - linear

    holdout_set = set(holdout)
    is_holdout = np.array([m in holdout_set for m in fit], dtype=bool)
    sides = ((False, ~is_holdout), (True, is_holdout))
    loss_fit = loss.loc[fit]
    loss_cols = set(loss_fit.columns)

    order = np.argsort(pair_a, kind="mergesort")
    sorted_a = pair_a[order]
    boundaries = np.flatnonzero(np.diff(sorted_a)) + 1
    starts = np.concatenate([[0], boundaries])
    stops = np.concatenate([boundaries, [len(sorted_a)]])

    pair_chunks: list[np.ndarray] = []
    line_chunks: list[np.ndarray] = []
    target_chunks: list[np.ndarray] = []
    holdout_chunks: list[np.ndarray] = []

    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        a_pos = int(sorted_a[start])
        a_name = genes[a_pos]
        if a_name not in loss_cols:
            continue
        loss_a = loss_fit[a_name].to_numpy(dtype=bool)
        p_ids = order[start:stop]
        b_pos = pair_b[p_ids]
        for side_flag, side_mask in sides:
            line_ids = np.flatnonzero(loss_a & side_mask)
            if line_ids.size < 2:
                continue
            r_block = residual[np.ix_(line_ids, b_pos)]
            finite = np.isfinite(r_block)
            counts = finite.sum(axis=0)
            keep_b = counts >= 2
            if not keep_b.any():
                continue
            r_sub = r_block[:, keep_b]
            fin_sub = finite[:, keep_b]
            cnt_sub = counts[keep_b]
            p_sub = p_ids[keep_b]
            means = np.where(fin_sub, r_sub, 0.0).sum(axis=0) / cnt_sub
            centred = r_sub - means[None, :]
            li, bi = np.nonzero(fin_sub)
            pair_chunks.append(p_sub[bi])
            line_chunks.append(line_ids[li])
            target_chunks.append(centred[li, bi].astype(np.float32))
            holdout_chunks.append(np.full(li.size, side_flag, dtype=bool))

    if not pair_chunks:
        return NatlossExamples(
            pair_a=pair_a,
            pair_b=pair_b,
            lines=fit,
            pair=np.empty(0, dtype=np.int64),
            line=np.empty(0, dtype=np.int64),
            target=np.empty(0, dtype=np.float32),
            holdout=np.empty(0, dtype=bool),
        )
    return NatlossExamples(
        pair_a=pair_a,
        pair_b=pair_b,
        lines=fit,
        pair=np.concatenate(pair_chunks).astype(np.int64, copy=False),
        line=np.concatenate(line_chunks).astype(np.int64, copy=False),
        target=np.concatenate(target_chunks).astype(np.float32, copy=False),
        holdout=np.concatenate(holdout_chunks).astype(bool, copy=False),
    )


class NatlossModel(nn.Module):
    """Shared low-rank directional model mapping frozen gene knowledge of ``(A, B)``
    to a ``rank``-vector ``beta(A, B)``."""

    def __init__(
        self,
        sources: Mapping[str, tuple[Tensor, Tensor]],
        width: int,
        rank: int,
    ) -> None:
        super().__init__()
        if not sources:
            raise ValueError("sources must not be empty")
        self.source_names = tuple(sources)
        for name, (vectors, present) in sources.items():
            self.register_buffer(f"vectors_{name}", vectors.float(), persistent=False)
            self.register_buffer(f"present_{name}", present.bool(), persistent=False)
        self.encoder = GeneEncoder(
            {name: int(vectors.shape[1]) for name, (vectors, _) in sources.items()},
            width,
        )
        self.project = nn.Linear(3 * width, rank, bias=False)

    def genes(self) -> Tensor:
        """Frozen-source encoding for every gene ``(genes, width)``."""
        vectors = {name: getattr(self, f"vectors_{name}") for name in self.source_names}
        present = {name: getattr(self, f"present_{name}") for name in self.source_names}
        return self.encoder(vectors, present)

    def beta(self, a: Tensor, b: Tensor, u: Tensor | None = None) -> Tensor:
        """Directional loading ``(n, rank)`` for gene position tensors ``a``, ``b``."""
        if u is None:
            u = self.genes()
        u_a = u[a]
        u_b = u[b]
        return self.project(torch.cat([u_a, u_b, u_a * u_b], dim=-1))


def fit_natloss(
    examples: NatlossExamples,
    states: pd.DataFrame,
    sources: Mapping[str, tuple[Tensor, Tensor]],
    settings: Mapping[str, Any],
    *,
    shuffled: bool,
    seed: int,
    device: torch.device,
) -> tuple[NatlossModel, dict[str, Any]]:
    """Train ``NatlossModel`` on the non-holdout examples with early stopping on
    the holdout MSE, restoring the best holdout state."""
    width = int(settings["width"])
    rank = int(settings["rank"])
    batch_size = int(settings["batch"])
    learning_rate = float(settings["learning_rate"])
    weight_decay = float(settings["weight_decay"])
    max_epochs = int(settings["max_epochs"])
    patience = int(settings["patience"])

    train_mask = ~examples.holdout
    val_mask = examples.holdout
    n_train = int(train_mask.sum())
    n_val = int(val_mask.sum())
    if n_train == 0 or n_val == 0:
        raise ValueError(
            f"natloss needs both training and holdout examples "
            f"(got {n_train} train, {n_val} holdout)"
        )

    train_pair = examples.pair[train_mask].copy()
    if shuffled:
        train_pair = np.random.default_rng(0).permutation(train_pair)
    val_pair = examples.pair[val_mask]

    h = torch.as_tensor(
        states.loc[list(examples.lines)].to_numpy(dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    train_a = torch.as_tensor(
        examples.pair_a[train_pair], dtype=torch.long, device=device
    )
    train_b = torch.as_tensor(
        examples.pair_b[train_pair], dtype=torch.long, device=device
    )
    train_line = torch.as_tensor(
        examples.line[train_mask], dtype=torch.long, device=device
    )
    train_target = torch.as_tensor(
        examples.target[train_mask], dtype=torch.float32, device=device
    )

    val_a = torch.as_tensor(examples.pair_a[val_pair], dtype=torch.long, device=device)
    val_b = torch.as_tensor(examples.pair_b[val_pair], dtype=torch.long, device=device)
    val_line = torch.as_tensor(examples.line[val_mask], dtype=torch.long, device=device)
    val_target = torch.as_tensor(
        examples.target[val_mask], dtype=torch.float32, device=device
    )

    torch.manual_seed(int(seed))
    model = NatlossModel(sources, width, rank).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator()
    generator.manual_seed(int(seed))

    def _holdout_mse() -> float:
        model.eval()
        se_total = 0.0
        with torch.no_grad():
            u = model.genes()
            for start in range(0, n_val, batch_size):
                stop = start + batch_size
                pred = (
                    model.beta(val_a[start:stop], val_b[start:stop], u=u)
                    * h[val_line[start:stop]]
                ).sum(dim=-1)
                diff = pred - val_target[start:stop]
                se_total += float(torch.sum(diff * diff).item())
        return se_total / n_val

    def _holdout_predictions() -> np.ndarray:
        model.eval()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            u = model.genes()
            for start in range(0, n_val, batch_size):
                stop = start + batch_size
                pred = (
                    model.beta(val_a[start:stop], val_b[start:stop], u=u)
                    * h[val_line[start:stop]]
                ).sum(dim=-1)
                chunks.append(pred.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(chunks)

    best_mse = math.inf
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    stale = 0
    train_losses: list[float] = []
    holdout_mses: list[float] = []
    label = "shuffled" if shuffled else "true"

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=generator).to(device)
        se_sum = 0.0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            u = model.genes()
            pred = (
                model.beta(train_a[idx], train_b[idx], u=u) * h[train_line[idx]]
            ).sum(dim=-1)
            diff = pred - train_target[idx]
            loss = torch.mean(diff * diff)
            loss.backward()
            optimizer.step()
            se_sum += float(loss.item()) * int(idx.numel())
        train_mse = se_sum / n_train
        val_mse = _holdout_mse()
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise FloatingPointError(
                f"natloss ({label}) epoch {epoch}: non-finite loss "
                f"(train={train_mse}, holdout={val_mse})"
            )
        train_losses.append(train_mse)
        holdout_mses.append(val_mse)
        log.info(
            "natloss (%s) epoch %d: train_mse=%.6f holdout_mse=%.6f",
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

    best_preds = _holdout_predictions()
    val_true = examples.target[val_mask].astype(np.float64)
    best_val_mse = float(np.mean(np.square(best_preds - val_true)))
    zero_mse = float(np.mean(np.square(val_true)))
    zero_ratio = float(best_val_mse / zero_mse) if zero_mse > 0.0 else float("nan")
    if len(val_true) >= 2 and np.ptp(best_preds) > 0.0 and np.ptp(val_true) > 0.0:
        pearson = float(pearsonr(best_preds, val_true).statistic)
        spearman = float(spearmanr(best_preds, val_true).statistic)
    else:
        pearson = float("nan")
        spearman = float("nan")

    report = {
        "epochs": len(train_losses),
        "best_epoch": int(best_epoch),
        "train_loss": train_losses,
        "holdout_mse": holdout_mses,
        "train_examples": n_train,
        "holdout_examples": n_val,
        "zero_ratio": zero_ratio,
        "pearson": pearson,
        "spearman": spearman,
    }
    return model, report


def natloss_sources(context: FitContext) -> dict[str, tuple[Tensor, Tensor]]:
    """The frozen gene sources on the gene axis of ``context.definitions`` (the pair
    positions of the natural-loss model): ``fit_definitions_on`` drops the genes with
    fewer than three fit-line labels from ``context.data.genes``."""
    position = {g: i for i, g in enumerate(context.data.genes)}
    rows = torch.as_tensor([position[g] for g in context.definitions.genes])
    return {
        name: (vectors[rows], present[rows])
        for name, (vectors, present) in context.data.sources.items()
    }


def natloss(context: FitContext, device: torch.device) -> dict[str, Any]:
    """Step ``natloss``: fit the low-rank natural-loss model and its shuffled-pair
    control on ``context.fit`` and write ``natloss_lowrank_stack`` (width 1)."""
    out = Path(context.config["out"])
    keys, _ = pair_keys(context.data.rows)
    genes = list(context.definitions.genes)
    gene_set = set(genes)
    paralogs = _paralog_sets(context.base.reference)
    complexes = _complex_co_members(context.base.reference)
    loss_genes = sorted(
        (
            set(keys["gene_a"].fillna("").astype(str))
            | set(keys["gene_b"].fillna("").astype(str))
            | set(paralogs)
            | {p for ps in paralogs.values() for p in ps}
            | set(complexes)
        )
        & gene_set
    )
    log.info(
        "natloss: %d pair keys, natural loss of %d genes", len(keys), len(loss_genes)
    )
    loss = natural_loss(context, loss_genes)
    holdout = natloss_holdout(context)
    pairs = natloss_pairs(context, keys, loss)
    examples = natloss_examples(context, loss, holdout, pairs=pairs)
    states = line_states(context)
    n_pairs = int(len(examples.pair_a))
    n_a_genes = int(len(np.unique(examples.pair_a))) if n_pairs else 0
    log.info(
        "natloss: %d training pairs (%d A genes), %d train / %d holdout examples "
        "(%d holdout lines)",
        n_pairs,
        n_a_genes,
        int((~examples.holdout).sum()),
        int(examples.holdout.sum()),
        len(holdout),
    )

    settings = context.config["natloss"]
    seed = int(context.config["seed"])
    sources = natloss_sources(context)
    model, fit_report = fit_natloss(
        examples,
        states,
        sources,
        settings,
        shuffled=False,
        seed=seed,
        device=device,
    )
    _, shuffled_report = fit_natloss(
        examples,
        states,
        sources,
        settings,
        shuffled=True,
        seed=seed,
        device=device,
    )

    rank = int(settings["rank"])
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

    state_map = {m: states.loc[m].to_numpy(dtype=np.float64) for m in states.index}
    values, report = centred_channel(
        lambda m: (betas @ state_map[m])[:, None],
        context.fit,
        context.sl,
    )
    check = {
        "zero_ratio": fit_report["zero_ratio"],
        "pearson": fit_report["pearson"],
        "spearman": fit_report["spearman"],
        "shuffled_zero_ratio": shuffled_report["zero_ratio"],
        "shuffled_pearson": shuffled_report["pearson"],
        "shuffled_spearman": shuffled_report["spearman"],
        "pairs": n_pairs,
        "a_genes": n_a_genes,
        "train_examples": int(fit_report["train_examples"]),
        "holdout_examples": int(fit_report["holdout_examples"]),
        "holdout_lines": int(len(holdout)),
        "best_epoch": int(fit_report["best_epoch"]),
        "shuffled_best_epoch": int(shuffled_report["best_epoch"]),
        "epochs": int(fit_report["epochs"]),
        "shuffled_epochs": int(shuffled_report["epochs"]),
    }
    meta = {
        "columns": ["lowrank"],
        "centring": "fit",
        **check,
        **report,
    }
    write_channel(out, "natloss_lowrank_stack", values, keys, context.sl, [], meta)
    payload = {
        **check,
        "sd": report["sd"],
        "constant_pairs": report["constant_pairs"],
        "curves": {
            name: {key: fit[key] for key in ("train_loss", "holdout_mse")}
            for name, fit in (("true", fit_report), ("shuffled", shuffled_report))
        },
    }
    log.info(
        "natloss: zero_ratio=%.4f (shuffled %.4f), pearson=%.4f (shuffled %.4f), "
        "spearman=%.4f (shuffled %.4f), constant_pairs=%d",
        check["zero_ratio"],
        check["shuffled_zero_ratio"],
        check["pearson"],
        check["shuffled_pearson"],
        check["spearman"],
        check["shuffled_spearman"],
        report["constant_pairs"],
    )
    return payload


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
        "residuals": lambda: residuals(context),
        "reporters": lambda: reporters(context),
        "reporters_v2": lambda: reporters_v2(context),
        "coverage": lambda: coverage(context),
        "hallmark": lambda: hallmark(context),
        "dna_partner_loss": lambda: dna_partner_loss(context),
        "dna_gated_v2": lambda: dna_gated_v2(context),
        "natloss": lambda: natloss(context, torch.device(args.device)),
        "natloss_v2": lambda: natloss_v2(context, torch.device(args.device)),
    }
    payload = steps[args.steps]()
    record_step(manifest, args.steps, payload)
    log.info("%s: done", args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
