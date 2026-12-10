import json

import numpy as np
import pandas as pd
import pytest

from src.data.builders.gi_sources.common import (
    GI_COLUMNS,
    canonical_pairs,
    gene_holdout,
    guard_lines,
    robust_z,
)
from src.data.depmap import IDENTITY_COLUMNS


def _rows(*rows):
    return pd.DataFrame(
        [(a, b, y, 1.0, "S1", "hap1", "ACH-1") for a, b, y in rows], columns=GI_COLUMNS
    )


def test_canonical_pairs_sorts_and_averages_reciprocals():
    alias = {"OLD1": "G1"}
    frame = _rows(
        ("G2", "G1", 1.0),
        ("OLD1", "G2", 3.0),  # one pair, two orientations, an alias
        ("G3", "G4", 1.0),
        ("G4", "G3", 1.2),
        ("G5", "G6", 2.0),
        ("G6", "G5", 2.1),
        ("G1", "OLD1", 9.0),  # a self-pair after the mapping
        ("G1", "NOPE", 9.0),  # unmapped
        ("G3", "G5", float("nan")),  # non-finite
        ("G2", "G1", 2.0),  # a replicate of one orientation counts once
    )
    out = canonical_pairs(
        frame, lambda s: alias.get(s, s), [f"G{i}" for i in range(1, 7)]
    )
    assert list(out.columns) == GI_COLUMNS
    assert (out["gene_a"] < out["gene_b"]).all()
    assert len(out) == 3
    # orientation means 1.5 (G2-G1) and 3.0 (OLD1-G2), then their mean
    assert out.set_index(["gene_a", "gene_b"]).loc[("G1", "G2"), "y"] == 2.25
    assert np.isfinite(out.attrs["orientation_pearson"])
    assert out.attrs["dropped_self_pairs"] == 1 and out.attrs["dropped_unmapped"] == 1
    assert out.attrs["dropped_non_finite"] == 1


def test_robust_z_uses_fit_rows_only_and_clips():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(0.0, 2.0, 10_000), [1e6, 50.0]])
    fit = np.ones(values.size, bool)
    fit[-1] = False
    z = robust_z(values, fit, clip=8.0)
    assert abs(np.median(z[:-2])) < 0.05 and abs(np.std(z[:-2]) - 1.0) < 0.05
    assert z[-2] == 8.0 and z[-1] == 8.0
    shifted = values.copy()
    shifted[-1] = -1e9  # a non-fit row does not move the scale
    np.testing.assert_allclose(
        robust_z(shifted, fit, clip=None)[:-1], robust_z(values, fit, None)[:-1]
    )
    with pytest.raises(ValueError, match="flat"):
        robust_z(np.ones(10), np.ones(10, bool), clip=None)


def test_gene_holdout_is_fixed_for_a_seed():
    genes = [f"G{i}" for i in range(1000)]
    held = gene_holdout(genes, 0.1, 0)
    assert len(held) == 100
    assert held == gene_holdout(list(reversed(genes)) + genes[:5], 0.1, 0)
    assert held != gene_holdout(genes, 0.1, 1)


@pytest.fixture
def world(tmp_path):
    split = {"train": ["ACH-1", "ACH-2"], "val": ["ACH-3"], "test": ["ACH-4"]}
    (tmp_path / "split.json").write_text(json.dumps(split))
    pd.DataFrame(
        {
            "ModelID": ["ACH-1", "ACH-2", "ACH-3", "ACH-4", "ACH-5"],
            "PatientID": ["P1", "P2", "P3", "P4", None],
            "OncotreeLineage": ["Lung"] * 5,
        }
    ).to_csv(tmp_path / "Model.csv", index=False)
    identities = pd.DataFrame(
        [["SL-x-sib", "sib", "", "", "", "P4", "Lung", "false", ""]],
        columns=IDENTITY_COLUMNS,
    )
    identities.to_csv(tmp_path / "ids.csv", index=False)
    return lambda ids: guard_lines(
        ids, tmp_path / "split.json", tmp_path / "Model.csv", tmp_path / "ids.csv"
    )


def test_guard_refuses_val_test_line(world):
    world(["ACH-1", "ACH-2", "ACH-5", ""])
    with pytest.raises(ValueError, match="held-out SL line ACH-3"):
        world(["ACH-1", "ACH-3"])
    with pytest.raises(ValueError, match="held-out SL line ACH-4"):
        world(["ACH-4"])
    with pytest.raises(ValueError, match="neither"):
        world(["ACH-999"])


def test_guard_refuses_patient_sibling(world):
    with pytest.raises(
        ValueError, match="shares patient P4 with the held-out SL line ACH-4"
    ):
        world(["ACH-1", "SL-x-sib"])
