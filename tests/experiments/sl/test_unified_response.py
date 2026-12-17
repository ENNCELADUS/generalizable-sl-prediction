"""The response targets of the unified SL multitask study
(src/experiments/sl/unified_response.py) on small built datasets: who enters the
cohort, what the transforms read and what a step draws."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.io import write_json, write_npy, write_parquet
from src.experiments.sl import perturbseq_response, unified_response
from tests.experiments.sl.test_embedding import world
from tests.experiments.sl.test_perturbseq_response import build

GENES = {f"T{i:02d}" for i in range(22)}  # the model has no vector of T22 and T23


def dataset(root: Path, name: str, model_id: str, seed: int, **changes) -> None:
    """One built dataset of one line with 24 targets (``changes``: columns of its
    populations; ``targets``: another number)."""
    folder = root / name
    folder.mkdir(parents=True)
    build(folder, seed=seed, targets=changes.pop("targets", 24))
    table = pd.read_parquet(folder / "populations.parquet")
    table["dataset"], table["depmap_model_id"], table["cell_line"] = (
        name, model_id, model_id,
    )  # fmt: skip
    for column, value in changes.items():
        table.loc[table["perturbation_class"] != "control", column] = value
    table.to_parquet(folder / "populations.parquet", index=False)


def cohort(root: Path):
    dataset(root, "a", "ACH-1", 0)
    dataset(root, "b", "ACH-2", 1)
    dataset(root, "c", "ACH-3", 2, targets=12)
    dataset(root, "d", "ACH-4", 3, target_modality="CRISPRa")
    dataset(root, "e", "ACH-5", 4)
    dataset(root, "f", "", 5)
    dataset(root, "g", "ACH-6", 6)
    for name in ("e",):  # a stimulated condition of a line that is allowed
        table = pd.read_parquet(root / name / "populations.parquet")
        table["condition"] = "drug"
        table.to_parquet(root / name / "populations.parquet", index=False)
    allowed = {"ACH-1", "ACH-2", "ACH-3", "ACH-4", "ACH-5"}
    return unified_response.cohort(root, allowed, {"P2"}, {"ACH-2": "P2"}, {}, GENES)


def test_the_cohort_leaves_out_held_patients_and_what_the_design_excludes(tmp_path):
    groups, records = cohort(tmp_path)
    reasons = {r["dataset"]: r["reason"] for r in records}
    assert reasons == {
        "a": "",
        "b": "patient of a held-out or early-stop line",
        "c": "a source group of under 20 targets",
        "d": "not a loss-of-function modality",
        "e": "not the base condition",
        "f": "no line identity",
        "g": "no basal input with a training role",
    }
    (group,) = groups
    assert group.depmap_model_id == "ACH-1" and set(group.targets) == GENES
    kept = next(r for r in records if r["dataset"] == "a")
    assert kept["profiles"] == 24 and kept["profiles_without_a_mapped_target"] == 2


def test_the_transforms_read_the_fit_targets_alone(tmp_path, monkeypatch):
    monkeypatch.setattr(perturbseq_response, "HVG_BINS", 1)
    groups, _ = cohort(tmp_path)
    held = unified_response.held_targets(groups[0].targets.tolist())
    assert len(held) == 2 and held == unified_response.held_targets(sorted(GENES))
    profiles, spaces, transforms = unified_response.prepare(groups, held, 2, 3)
    assert set(profiles.loc[profiles["held"], "target"]) == held
    fit = ~profiles["held"].to_numpy()
    for name in ("pcs", "hvgs"):
        values = spaces[name][fit]
        assert np.allclose(values.mean(axis=0), 0, atol=1e-5)
        assert np.sqrt(np.square(values).mean()) == pytest.approx(1, abs=1e-5)
    assert spaces["pcs"].shape == (22, 2) and spaces["hvgs"].shape == (22, 3)
    # other labels of the held targets: no transform and no fit target changes
    at = np.flatnonzero(np.isin(groups[0].targets, list(held)))
    groups[0].response[at] += 5.0
    groups[0].half_a[:, at] += 5.0
    groups[0].norm_sum[at] *= 3.0
    perturbseq_response._LAST.clear()
    _, again, changed = unified_response.prepare(groups, held, 2, 3)
    for name in ("pcs", "hvgs"):
        assert np.array_equal(again[name][fit], spaces[name][fit])
        assert not np.array_equal(again[name][~fit], spaces[name][~fit])
    for key in ("components", "pca_mean", "rms", "hvgs", "hvgs_centre"):
        assert np.array_equal(changed[key], transforms[key])
    # a rank or a panel that the cohort does not hold is refused, not padded
    with pytest.raises(ValueError, match="does not support"):
        unified_response.prepare(groups, held, 2, 7)
    with pytest.raises(ValueError, match="does not support"):
        unified_response.prepare(groups, held, 20, 3)


def manifest(folder: Path, data, split: Path, lines=("C0", "C1", "C2")) -> None:
    rng = np.random.default_rng(0)
    profiles = pd.DataFrame({
        "model_id": np.repeat(lines, 20), "target": data.genes[:20] * len(lines),
        "source": ["a:CRISPRi:none", "b:CRISPRko:none"] * 10 * len(lines),
        "held": [i % 20 < 2 for i in range(20 * len(lines))], "n_cells": 16,
    })  # fmt: skip
    folder.mkdir()
    write_parquet(folder / "profiles.parquet", profiles)
    write_npy(folder / "pcs.npy", rng.normal(size=(len(profiles), 4)).astype("f4"))
    write_npy(folder / "hvgs.npy", rng.normal(size=(len(profiles), 9)).astype("f4"))
    split.write_text("{}")
    write_json(folder / "record.json", {
        "split_sha256": unified_response.sha256(split),
        "sha256": {f: unified_response.sha256(folder / f)
                   for f in unified_response.FILES},
    })  # fmt: skip


def test_a_step_draws_fit_profiles_of_four_lines_and_a_changed_manifest_is_refused(
    tmp_path,
):
    data, _, _ = world()
    folder, split = tmp_path / "manifest", tmp_path / "split.json"
    manifest(folder, data, split)
    response = unified_response.load(folder, "hvgs", data, split, 3)
    assert response.target.shape == (60, 9) and response.sources == [
        "a:CRISPRi:none", "b:CRISPRko:none",
    ]  # fmt: skip
    assert response.record["held_profiles"] == 6 and response.record["lines"] == 3
    start = response.state()
    draws = [response.draw() for _ in range(400)]
    size = unified_response.LINES * unified_response.PROFILES
    assert all(len(rows) == size for rows in draws)
    rows = torch.cat(draws)
    assert not response.held[rows].any()
    # each line evenly, each source group of a line evenly, each target of a pass once
    counts = torch.bincount(response.line[rows])[:3].float()
    assert (counts / counts.sum() - 1 / 3).abs().max() < 0.05
    groups = torch.bincount(response.group[rows]).float()
    assert (groups / groups.sum() - 0.5).abs().max() < 0.05
    seen = torch.bincount(rows, minlength=60)
    for pools in response.pools.values():
        assert all(seen[pool].max() - seen[pool].min() <= 1 for pool in pools)
    response.load_state(start)
    assert all(torch.equal(a, response.draw()) for a in draws)
    # another split, a changed file, a line without a training role
    other = tmp_path / "other.json"
    other.write_text("{ }")
    with pytest.raises(ValueError, match="another split"):
        unified_response.load(folder, "pcs", data, other, 3)
    write_npy(folder / "pcs.npy", np.zeros((60, 4), dtype="f4"))
    with pytest.raises(ValueError, match="not the file"):
        unified_response.load(folder, "pcs", data, split, 3)
    assert unified_response.load(folder, "hvgs", data, split, 3)
    held_out = tmp_path / "held"
    manifest(held_out, data, split, lines=("C0", "val0", "C2"))
    with pytest.raises(ValueError, match="training role"):
        unified_response.load(held_out, "pcs", data, split, 3)
