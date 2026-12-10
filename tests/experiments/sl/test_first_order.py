import numpy as np
import pandas as pd
import pytest

from src.experiments.sl import first_order
from src.experiments.sl.benchmark_baselines import MEAN_OF_FOUR, list_records


def _scores(rows: int = 20) -> pd.DataFrame:
    """Two lines of one study, one screen each: the labels are the top fifth of
    ``truth``. Seed 0 of the model ranks as ``truth``, seed 1 the other way round;
    stage one ranks as ``truth``."""
    truth = np.arange(rows, dtype=float)
    frames = []
    for split, line in (("train", "L1"), ("val", "L2"), ("test", "L3")):
        base = pd.DataFrame(
            {
                "split": split, "design": "combinatorial", "condition": "genetic",
                "study_id": "S", "list_id": f"S|{line}", "model_id": line,
                "gene_a": [f"A{i}" for i in range(rows)], "gene_b": "B",
                "label": (truth >= rows * 0.8).astype(float),
            }
        )  # fmt: skip
        for scorer, score in (
            ("model_s0", truth), ("model_s1", -truth), ("stage_one", truth * 2),
        ):  # fmt: skip
            frames.append(base.assign(scorer=scorer, score=score))
    return pd.concat(frames, ignore_index=True)


def test_metric_means_average_the_seed_runs_of_a_line():
    lists = list_records(_scores(), 10)
    lists = lists[lists["split"] != "test"]
    means = first_order.metric_means(lists, ["model_s0", "model_s1"])
    table = means.set_index(["split", "scorer"])
    seeds = first_order.metric_means(lists, []).set_index(["split", "scorer"])
    for split in ("train", "val"):
        assert table.loc[(split, "base"), "lines"] == 1
        # a perfect ranking, as stage one's here
        assert table.loc[(split, "stage_one"), MEAN_OF_FOUR] == pytest.approx(1.0)
        both = [seeds.loc[(split, s), MEAN_OF_FOUR] for s in ("model_s0", "model_s1")]
        assert both[0] == pytest.approx(1.0) and both[1] < 0.5
        assert table.loc[(split, "base"), MEAN_OF_FOUR] == pytest.approx(np.mean(both))


def test_score_agreement_is_the_mean_rank_correlation_over_the_seed_runs():
    scores = _scores()
    one = first_order.score_agreement(scores, ["model_s0"], ["stage_one"])
    assert one["spearman"].tolist() == pytest.approx([1.0] * 3)
    both = first_order.score_agreement(scores, ["model_s0", "model_s1"], ["stage_one"])
    assert both["spearman"].tolist() == pytest.approx([0.0] * 3)
    means = first_order.agreement_means(one)
    assert means["spearman"].tolist() == pytest.approx([1.0] * 3)


def test_score_agreement_leaves_out_a_small_screen_and_refuses_a_repeated_pair():
    small = _scores(rows=first_order.MIN_ROWS - 1)
    assert first_order.score_agreement(small, ["model_s0"], ["stage_one"]).empty
    twice = pd.concat([_scores(), _scores().head(1)], ignore_index=True)
    with pytest.raises(ValueError):
        first_order.score_agreement(twice, ["model_s0"], ["stage_one"])


def test_report_reads_a_harness_run_without_its_test_lines(tmp_path):
    scores = _scores()
    list_records(scores, 10).to_csv(tmp_path / "lists.csv", index=False)
    scores.assign(stratum="all").to_parquet(tmp_path / "scores.parquet")
    result = first_order.report(tmp_path, "model")
    assert result["base_runs"] == ["model_s0", "model_s1"]
    assert result["first_order"] == ["stage_one"]
    assert {row["split"] for row in result["metrics"]["all"]} == {"train", "val"}
    assert result["metrics"]["anchor"] == []
    # no line has the measured score here: that table is empty
    assert result["metrics_measured_lines"] == []
    # the measured score on the validation line only: every score on that line
    part = scores[(scores["scorer"] == "stage_one") & (scores["split"] == "val")]
    scores = pd.concat([scores, part.assign(scorer="measured_geneeffect")])
    list_records(scores, 10).to_csv(tmp_path / "lists.csv", index=False)
    scores.assign(stratum="all").to_parquet(tmp_path / "scores.parquet")
    rows = first_order.report(tmp_path, "model")["metrics_measured_lines"]
    assert {(r["split"], r["scorer"]) for r in rows} == {
        ("val", "base"),
        ("val", "stage_one"),
        ("val", "measured_geneeffect"),
    }
    text = first_order.markdown(result)
    assert (
        "## By study, val: mean of four" in text and "| S | combinatorial | 1 |" in text
    )
    with pytest.raises(ValueError):
        first_order.report(tmp_path, "another_model")
