"""Second-order line x pair channel cache builder for the SL model (SL protocol §19).

Steps: ``residuals`` (GeneEffect residuals of the fit lines from three sources),
``reporters_v2`` (FDR-controlled reporter channels, by mechanism stratum),
``natloss_v2`` (the contrastive natural-loss interaction model, GPU) and
``dna_gated_v2`` (the DNA partner loss gated by reporter essentiality). The first
forms of these channels are removed; read them with ``git show
ddc21b4:src/experiments/sl/second_order.py``.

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
from scipy.stats import spearmanr
from scipy.stats import t as scipy_t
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
    "reporters_v2",
    "dna_gated_v2",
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
            "reporters_v2",
            "natural_loss",
            "ridge",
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
        {"bottom_share", "floor"},
        "natural_loss",
    )
    if not (
        _is_finite_number(natural["bottom_share"])
        and 0.0 < float(natural["bottom_share"]) < 1.0
    ):
        raise ValueError("natural_loss.bottom_share: a number between 0 and 1")
    if not _is_finite_number(natural["floor"]):
        raise ValueError("natural_loss.floor: a finite number")
    ridge = config["ridge"]
    require_keys(ridge, {"alphas"}, "ridge")
    alphas = ridge["alphas"]
    if (
        not isinstance(alphas, list)
        or not alphas
        or not all(_is_finite_number(a) and float(a) > 0.0 for a in alphas)
    ):
        raise ValueError("ridge.alphas: a non-empty list of positive numbers")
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


def _share(num: int, den: int) -> float:
    return float(num / den) if den > 0 else 0.0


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


def line_states(context: FitContext, rank: int) -> pd.DataFrame:
    """Low-rank principal components of the mean cell embeddings for fit + SL
    lines, fitted on ``context.fit`` with mean 0 and SD 1 (``ddof=0``) there."""
    lines = _all_lines(context)
    return embedding.principal_components(
        mean_cell_embeddings(context.data, lines), context.fit, int(rank)
    )


def natloss_holdout(context: FitContext, n_folds: int) -> list[str]:
    """Fold 0 of the patient-grouped holdout split over ``context.fit``."""
    patients = context.base.models["patient_id"].to_dict()
    folds = patient_folds(
        context.fit,
        patients,
        n_folds=int(n_folds),
        seed=int(context.config["seed"]),
    )
    return [m for m in context.fit if folds[m] == 0]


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
# The contrastive natural-loss interaction model (step natloss_v2)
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

    Reads ``residuals/measured.parquet`` and ``residuals/stack.parquet`` (step
    ``residuals``) and forms ``e_B(c) = y_B^meas(c) - y_hat_B^stack_oof(c)`` with
    NO holdout-side target recentering. Computes per-A training-side loss rate
    ``l_bar_A`` strictly on non-holdout fit lines (``~is_holdout``), centred loss
    indicator ``l_tilde_A(c) = lost_A(c) - l_bar_A``, and balanced weights
    ``w(A, c) = 1 / (2 * l_bar_A)`` if lost else ``1 / (2 * (1 - l_bar_A))``.
    """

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
# The DNA partner loss gated by reporter essentiality (step dna_gated_v2)
# ---------------------------------------------------------------------------


def dna_gated_v2(context: FitContext) -> dict[str, Any]:
    """Step ``dna_gated_v2``: write width-2 ``comb_paralog``-only channels
    coupling the DNA/RNA partner loss (``frac_other_lost``; collinear
    ``all_other_lost`` dropped) with the FDR-controlled reporter essentiality
    (``rep_mean * frac_other_lost``).

    Writes ``dna_gated_v2_stack`` (deployable, Stack-Large ridge residuals) and
    ``dna_gated_v2_oracle`` (non-deployable diagnostic, measured GeneEffect
    residuals; lines without measured GeneEffect are excluded from centring
    means/SDs, zeroed *after* centring, and recorded in ``lines_without_value``).
    Per-pair centred and globally SD-scaled on ``context.training`` (the 80 SL
    training lines) inside stratum ``0`` (``comb_paralog``); identically 0
    outside ``comb_paralog``.
    """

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
        "reporters_v2": lambda: reporters_v2(context),
        "dna_gated_v2": lambda: dna_gated_v2(context),
        "natloss_v2": lambda: natloss_v2(context, torch.device(args.device)),
    }
    payload = steps[args.steps]()
    record_step(manifest, args.steps, payload)
    log.info("%s: done", args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
