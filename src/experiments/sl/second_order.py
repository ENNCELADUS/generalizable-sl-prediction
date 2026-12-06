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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import torch

from src.data.io import read_json, write_json, write_npy, write_parquet
from src.data.splits import FixedSplit, assert_fit_eligible
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import open_manifest, record_step
from src.experiments.sl import embedding
from src.experiments.sl.gene_in_line import as_float16
from src.linear_model.targets import Definitions, fit_definitions_on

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
    payload = steps[args.steps]()
    record_step(manifest, args.steps, payload)
    log.info("%s: done", args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
