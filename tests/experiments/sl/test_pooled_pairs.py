import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from src.experiments.sl.pooled_pairs import (
    aligned,
    auc_blocks,
    benchmark,
    pooled,
    screens,
)


def test_pools_retain_line_and_screen_observations(tmp_path):
    rows = pd.DataFrame(
        [
            ("train", "a", "A", "B", "x", 1),
            ("train", "b", "B", "C", "x", 0),
            ("train", "a", "B", "C", "x", 0),
            ("train", "b", "B", "C", "other", 1),
            ("train", "b", "A", "C", "other", 0),
            ("train", "c", "A", "C", "x", 1),
            ("test", "a", "A", "B", "y", 1),
            ("test", "b", "B", "A", "y", 0),
            ("test", "b", "A", "C", "y", 1),
            ("test", "b", "A", "C", "z", 0),
            ("val", "b", "A", "C", "w", 0),
            ("test", "b", "A", "D", "y", 0),
        ],
        columns=["split", "study_id", "gene_a", "gene_b", "model_id", "label"],
    )
    rows["condition"] = "genetic"
    rows["design"] = "combinatorial"
    rows["list_id"] = rows.model_id + rows.label.astype(str)
    rows.loc[rows.model_id.ne("x"), "list_id"] = rows.model_id
    rows.loc[rows.model_id.eq("other"), "condition"] = "treatment"
    h = benchmark(rows)
    assert h.study_seen.tolist() == [True, False, False, False, False, False]
    assert h.study_new.tolist() == [False, True, True, True, True, False]
    assert h.global_new.tolist() == [False, False, True, True, True, False]
    # Only line "y" holds both classes among the pairs that are new in their study.
    new = np.flatnonzero(h.study_new)
    assert [rows.tolist() for rows in screens(h, new).values()] == [[1, 2]]
    path = tmp_path / "scores.parquet"
    scores = h.assign(score=[0, 1, 2, 3, 4, 5])
    scores.iloc[::-1].to_parquet(path)
    np.testing.assert_array_equal(aligned(path, h), np.arange(6))
    scores.iloc[:-1].to_parquet(path)
    with pytest.raises(ValueError, match="Missing"):
        aligned(path, h)


def test_single_class_screens_and_ties_pool_before_ranking():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([1.0, 0.5, 0.5, 0.1, 0.2])
    line = np.array([0, 0, 1, 1, 2])
    result = pooled(y, s)
    assert result["auroc"] == pytest.approx(roc_auc_score(y, s))
    assert result["auprc"] == pytest.approx(average_precision_score(y, s))
    assert result["recall_top10"] == result["ndcg_top10"] == 1
    w = np.array([2, 1, 3])
    assert w @ auc_blocks(y, s, line) @ w / (4 * 5) == pytest.approx(
        roc_auc_score(y, s, sample_weight=w[line])
    )
    with pytest.raises(ValueError, match="both classes"):
        pooled(y[:2], s[:2])
