import json

import numpy as np
import pandas as pd
import pytest

from src.data.builders.gi_sources.common import GI_COLUMNS
from src.data.builders.gi_sources.train_continuous import EXCLUDED, train_continuous
from src.data.depmap import IDENTITY_COLUMNS
from src.data.splits import SPLIT_SCHEMA_VERSION

PAIRS = [(f"G{i:02d}", f"G{j:02d}") for i in range(6) for j in range(i + 1, 6)]


def _screen(study, line, pairs=PAIRS, *, seed=0, sl_low=True, list_id=None):
    """A two-class genetic screen: the three most depleted pairs are SL (the three
    highest when ``sl_low`` is False)."""
    score = np.random.default_rng(seed).normal(size=len(pairs))
    order = np.argsort(score if sl_low else -score)
    label = np.zeros(len(pairs), int)
    label[order[:3]] = 1
    return pd.DataFrame(
        {
            "list_id": list_id or f"{study}|{line}",
            "study_id": study,
            "model_id": line,
            "design": "combinatorial",
            "condition": "genetic",
            "gene_a": [a for a, _ in pairs],
            "gene_b": [b for _, b in pairs],
            "score": score,
            "label": pd.array(label, dtype="Int8"),
        }
    )


def _rules(*studies, direction="lower GI"):
    return pd.DataFrame(
        {"study_id": studies, "condition": "genetic", "sl_direction": direction}
    )


@pytest.fixture
def world(tmp_path):
    def make(train=("ACH-1", "ACH-2"), patients=None):
        split = {
            "schema_version": SPLIT_SCHEMA_VERSION,
            "train": list(train),
            "val": ["ACH-3"],
            "test": ["ACH-4"],
            "bulk_labelled": ["ACH-6"],
            "bulk_unlabelled": [],
            "excluded": {},
        }
        (tmp_path / "split.json").write_text(json.dumps(split))
        ids = ["ACH-1", "ACH-2", "ACH-3", "ACH-4", "ACH-5", "ACH-6"]
        pd.DataFrame(
            {
                "ModelID": ids,
                "PatientID": patients or [f"P{i}" for i in range(1, 7)],
                "OncotreeLineage": "Lung",
            }
        ).to_csv(tmp_path / "Model.csv", index=False)
        pd.DataFrame(columns=IDENTITY_COLUMNS).to_csv(tmp_path / "ids.csv", index=False)
        return lambda labels, rules: train_continuous(
            labels,
            tmp_path / "split.json",
            tmp_path / "Model.csv",
            tmp_path / "ids.csv",
            rules,
        )

    return make


def test_c1_keeps_train_side_only(world):
    lines = ["ACH-1", "ACH-2", "ACH-3", "ACH-4", "ACH-6"]
    labels = pd.concat([_screen("X", line, seed=i) for i, line in enumerate(lines)])
    c1, s1, report = world()(labels, _rules("X"))
    assert list(c1.columns) == [*GI_COLUMNS, "list_id", "combinatorial"]
    assert list(s1.columns) == GI_COLUMNS
    assert set(c1["model_id"]) == {"ACH-1", "ACH-2", "ACH-6"}
    assert report["training_lines"] == ["ACH-1", "ACH-2", "ACH-6"]
    # ACH-5 is a training line of the same patient as the test line ACH-4
    run = world(
        train=("ACH-1", "ACH-2", "ACH-5"), patients=["P1", "P2", "P3", "P4", "P4", "P6"]
    )
    with pytest.raises(ValueError, match="shares patient P4"):
        run(pd.concat([labels, _screen("X", "ACH-5")]), _rules("X"))


def test_c1_routes_single_line_pairs_to_s1(world):
    labels = pd.concat(
        [
            _screen("X", "ACH-1", seed=1),
            _screen("X", "ACH-2", PAIRS[:10], seed=2),
            # one pair in two screens of one line: one S1 row, the mean
            _screen("Y", "ACH-1", seed=3, list_id="Y|a"),
            _screen("Y", "ACH-1", seed=4, list_id="Y|b"),
        ]
    )
    c1, s1, report = world()(labels, _rules("X", "Y"))
    assert set(c1["study"]) == {"X"} and len(c1) == 20
    assert set(zip(c1["gene_a"], c1["gene_b"])) == set(PAIRS[:10])
    assert (c1["source"] == "C1").all() and (s1["source"] == "S1").all()
    single = s1[s1["study"] == "X"]
    assert set(zip(single["gene_a"], single["gene_b"])) == set(PAIRS[10:])
    assert len(s1[s1["study"] == "Y"]) == len(PAIRS)
    assert not s1.duplicated(["gene_a", "gene_b", "source", "study", "model_id"]).any()
    assert report["studies"]["X"]["rows_c1"] == 20


def test_c1_orients_sl_high_and_records_rule_disagreement(world):
    labels = pd.concat(
        [
            _screen("X", "ACH-1", seed=1),
            _screen("X", "ACH-2", seed=2),
            _screen("Z", "ACH-1", seed=3, sl_low=False),
            _screen("Z", "ACH-2", seed=4, sl_low=False),
        ]
    )
    rules = pd.concat(
        [_rules("X", direction="higher"), _rules("Z", direction="higher")]
    )
    c1, _, report = world()(labels, rules)
    called = labels.set_index(["study_id", "model_id", "gene_a", "gene_b"])["label"]
    key = pd.MultiIndex.from_frame(c1[["study", "model_id", "gene_a", "gene_b"]])
    c1 = c1.assign(sl=called.reindex(key).to_numpy() == 1)
    for _, screen in c1.groupby("list_id"):
        assert (
            screen.loc[screen["sl"], "y"].min() > screen.loc[~screen["sl"], "y"].max()
        )
    assert c1["y"].abs().max() <= 8.0
    assert report["direction_disagreements"] == ["X"]


def test_c1_excludes_hits_only_and_one_sided_studies(world):
    labels = pd.concat(
        [_screen(s, line, seed=i) for s in [*EXCLUDED, "X"]
         for i, line in enumerate(["ACH-1", "ACH-2"])]
    )  # fmt: skip
    c1, s1, report = world()(labels, _rules(*EXCLUDED, "X"))
    for study in ["Du2017", "Najm2018", "Thompson2021", "Dhoonmoon2020",
                  "Nebenfuehr2026", "Knoll2025"]:  # fmt: skip
        assert study not in set(c1["study"]) | set(s1["study"])
        assert report["excluded_studies"][study]["rows"] == 2 * len(PAIRS)
    assert set(c1["study"]) == {"X"}


def test_c1_drops_flat_screen(world):
    flat = _screen("X", "ACH-2", seed=2)
    flat["score"] = np.where(flat["label"] == 1, -5.0, 0.0)  # MAD 0
    labels = pd.concat([_screen("X", "ACH-1", seed=1), flat])
    c1, s1, report = world()(labels, _rules("X"))
    assert report["flat_lists"] == ["X|ACH-2"]
    assert c1.empty and set(s1["model_id"]) == {"ACH-1"}
