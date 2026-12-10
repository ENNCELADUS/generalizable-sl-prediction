import json

import pandas as pd
import pytest

from src.data.builders import sl_components
from src.data.depmap import IDENTITY_COLUMNS
from src.data.splits import SPLIT_SCHEMA_VERSION


def test_single_values_are_the_control_constructs_and_a_pair_is_its_constructs_mean():
    table = pd.DataFrame(
        {
            "GENE 1": ["B", "B", "B", "A", "CUTTING_CONTROL", "A", "NONCUTTING_CONTROL"],
            "domain_1": ["d1", "d2", "d1", "d1", "nodomain", "d1", "nodomain"],
            "GENE 2": ["A", "A", "CUTTING_CONTROL", "CUTTING_CONTROL", "B", "NONCUTTING_CONTROL", "CUTTING_CONTROL"],
            "domain_2": ["d1", "d1", "nodomain", "nodomain", "d2", "nodomain", "nodomain"],
            "L1": [-3.0, -5.0, -1.0, -0.5, -2.0, 9.0, 9.0],
        }
    )  # fmt: skip
    sides = [["GENE 1", "domain_1"], ["GENE 2", "domain_2"]]
    out = sl_components._constructs(table, sides, "CUTTING_CONTROL")
    # one pair A-B: constructs B:d1-A:d1 (single B -1) and B:d2-A:d1 (single B -2)
    assert out.to_dict("records") == [
        {"line": "L1", "a": "A", "b": "B", "f_a": -0.5, "f_b": -1.5, "f_ab": -4.0}
    ]


def test_values_follow_the_rows_gene_a_and_only_training_lines_are_kept(
    tmp_path, monkeypatch
):
    split = {
        "schema_version": SPLIT_SCHEMA_VERSION,
        "train": ["ACH-1"],
        "val": ["ACH-3"],
        "test": ["ACH-4"],
        "bulk_labelled": [],
        "bulk_unlabelled": [],
        "excluded": {},
    }
    (tmp_path / "split.json").write_text(json.dumps(split))
    ids = ["ACH-1", "ACH-3", "ACH-4"]
    pd.DataFrame(
        {"ModelID": ids, "PatientID": ["P1", "P3", "P4"], "OncotreeLineage": "Lung"}
    ).to_csv(tmp_path / "Model.csv", index=False)
    pd.DataFrame(columns=IDENTITY_COLUMNS).to_csv(tmp_path / "ids.csv", index=False)
    labels = pd.DataFrame(
        {
            "list_id": ["S|one", "S|one", "S|held"],
            "study_id": "S",
            "line": ["one", "one", "held"],
            "model_id": ["ACH-1", "ACH-1", "ACH-3"],
            "condition": "genetic",
            "gene_a": ["X2", "X1", "X1"],  # the mapped symbols; X2 is the screen's Z
            "gene_b": ["X1", "X3", "X2"],
            "screen_gene_a": ["Z", "A", "A"],
            "screen_gene_b": ["A", "C", "Z"],
            "label": pd.array([1, 0, 1], dtype="Int8"),
        }
    )
    values = pd.DataFrame(
        {
            "line": ["one", "one", "held"],
            "a": ["A", "A", "A"],
            "b": ["Z", "C", "Z"],
            "f_a": [-1.0, -1.0, 0.0],
            "f_b": [-2.0, -3.0, 0.0],
            "f_ab": [-9.0, -4.0, 0.0],
        }
    )
    monkeypatch.setattr(sl_components, "READERS", {"S": lambda raw: values})
    monkeypatch.setattr(sl_components, "NULL_MODEL", {"S": "none"})
    args = [tmp_path / n for n in ("raw", "split.json", "Model.csv", "ids.csv")]
    table, report = sl_components.components(labels, *args)
    assert report["S"] == {
        "training_lines": 1, "labelled_rows": 2, "rows": 2, "lines": 1,
        "null_model": "none",
    }  # fmt: skip
    by_pair = table.set_index(["gene_a", "gene_b"])[sl_components.VALUES]
    assert by_pair.loc[("X2", "X1")].tolist() == [-2.0, -1.0, -9.0]  # Z is gene_a
    assert by_pair.loc[("X1", "X3")].tolist() == [-1.0, -3.0, -4.0]
    # a training line that shares a patient with a validation line is refused
    pd.DataFrame(
        {"ModelID": ids, "PatientID": ["P3", "P3", "P4"], "OncotreeLineage": "Lung"}
    ).to_csv(tmp_path / "Model.csv", index=False)
    with pytest.raises(ValueError, match="shares patient"):
        sl_components.components(labels, *args)
