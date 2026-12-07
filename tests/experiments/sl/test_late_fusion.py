"""Late fusion of finished SL runs: the mean of two runs' scores, scaled in a line."""

from __future__ import annotations

import json
from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest
import yaml

from src.experiments.sl import benchmark_baselines, late_fusion
from src.experiments.sl.benchmark_baselines import (
    MEAN_OF_FOUR,
    METRICS,
    cross_line_ordering,
    sl_metrics,
)
from src.experiments.sl.embedding import other_line_name
from src.experiments.sl.late_fusion import KEYS, scaled
from tests.experiments.sl.test_benchmark_baselines import write_harness


def test_a_score_is_scaled_in_each_line():
    line = np.array(["a", "a", "a", "b", "b"])
    out = scaled(np.array([1.0, 2.0, 3.0, 10.0, 30.0]), line)
    assert out[:3] == pytest.approx([-1.0, 0.0, 1.0])
    assert out[3:].mean() == pytest.approx(0.0)
    with pytest.raises(ValueError, match="not finite"):
        scaled(np.array([1.0, np.nan]), line[:2])


def test_the_report_has_each_run_each_mean_of_two_and_their_difference(tmp_path):
    twins = [("V1", (1, 0, 0)), ("E1", (0, 1, 0))]
    harness = benchmark_baselines.run(
        benchmark_baselines.load_config(write_harness(tmp_path, twins=twins)), "r0"
    )
    held = pd.read_parquet(harness / "scores.parquet")
    held = held[held["scorer"] == "labels"].reset_index(drop=True)
    right = held["label"] * 10 + np.arange(len(held)) * 0.01
    other = pd.Series(np.random.default_rng(0).random(len(held)))

    def write(name: str, score: pd.Series) -> str:
        # a run's file has its own row order
        held[KEYS].assign(score=score).iloc[::-1].to_parquet(tmp_path / name)
        return str(tmp_path / name)

    config = {
        "kind": "sl_late_fusion", "seed": 0, "output_root": str(tmp_path),
        "task": "late", "rows": str(harness / "scores.parquet"),
        "split": str(tmp_path / "split.json"), "top_k": 2, "bootstrap": 10,
        "other_lines": None,
        "reference": "right",
        "runs": {"right": [write("a.parquet", right), write("b.parquet", 2 * right)],
                 "other": [write("c.parquet", other), write("d.parquet", -other)]},
    }  # fmt: skip
    out = late_fusion.run(config, "f0")
    metrics = pd.read_json(out / "metrics.json", typ="series")
    expected = sl_metrics(held, right.to_numpy(), 2, with_geneeffect=["V0", "E0"])
    for key in ("val", "test", "test_without_geneeffect"):
        row = metrics["sets"][key]["right"]
        assert row["lines"] == expected[key]["lines"]
        assert [row[m] for m in METRICS] == pytest.approx(
            [expected[key][m] for m in METRICS]
        )
        # two seeds with one ranking: the mean of the two is that ranking
        assert metrics["sets"][key]["right + right"][MEAN_OF_FOUR] == pytest.approx(
            row[MEAN_OF_FOUR]
        )
        assert metrics["agreement"][key]["right + right"] == pytest.approx(1.0)
        assert metrics["agreement"][key]["other + other"] == pytest.approx(-1.0)
    assert metrics["members"] == {"right": 2, "other": 2, "right + right": 1,
                                  "other + other": 1, "right + other": 4}  # fmt: skip
    rows = {(d["row"], d["control"]) for d in metrics["differences"]}
    assert ("right + other", "right + right and other + other") in rows
    assert ("right + other", "right") in rows
    assert {("other", "right"), ("other + other", "right + right")} <= rows
    assert "Table 5" in (out / "results.md").read_text()


def test_a_line_with_one_score_for_every_row_keeps_its_rows():
    """SL protocol §12: a constant line has no SD; its scaled score is 0, not NaN."""
    score = np.array([1.0, 3.0, 5.0, 2.0, 2.0, 2.0])
    line = np.array(["a", "a", "a", "b", "b", "b"])
    out = late_fusion.scaled(score, line)
    assert np.isfinite(out).all() and (out[3:] == 0).all()
    assert out[:3].std(ddof=1) == pytest.approx(1.0)


def _write_run(
    root, held: pd.DataFrame, own: pd.Series, others: Sequence[pd.Series] = ()
) -> str:
    """Write a run's score table and its ``other_line`` control tables into ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "embedding.parquet"
    held[KEYS].assign(score=own).iloc[::-1].to_parquet(path)
    for j, score in enumerate(others):
        other_path = path.with_name(f"embedding_{other_line_name(j)}.parquet")
        held[KEYS].assign(score=score).to_parquet(other_path)
    return str(path)


def test_line_use_is_own_minus_the_other_lines_and_its_contrast_is_arm_minus_reference(
    tmp_path,
):
    twins = [("V1", (1, 0, 0)), ("E1", (0, 1, 0))]
    harness = benchmark_baselines.run(
        benchmark_baselines.load_config(write_harness(tmp_path, twins=twins)), "r0"
    )
    held = pd.read_parquet(harness / "scores.parquet")
    held = held[held["scorer"] == "labels"].reset_index(drop=True)
    right = held["label"].astype(float) * 10 + np.arange(len(held)) * 0.01
    wrong = -right
    with_ge_mask = held["model_id"].isin(["V0", "E0"])
    wrong_on_ge = right.where(~with_ge_mask, wrong)
    # two controls whose noise cancels in their mean score: line use 0, while the
    # mean of their metrics (the old measure) is below the own line's
    noise = pd.Series(np.random.default_rng(0).normal(0.0, 100.0, len(held)))

    config = {
        "kind": "sl_late_fusion", "seed": 0, "output_root": str(tmp_path),
        "task": "late", "rows": str(harness / "scores.parquet"),
        "split": str(tmp_path / "split.json"), "top_k": 2, "bootstrap": 10,
        "other_lines": 2, "reference": "base",
        "runs": {
            "blind": [
                _write_run(tmp_path / "blind_0", held, right, [right, right]),
                _write_run(tmp_path / "blind_1", held, 2 * right, [2 * right, right]),
            ],
            "base": [
                _write_run(
                    tmp_path / "base_0", held, right, [right + noise, right - noise]
                ),
                _write_run(tmp_path / "base_1", held, right, [wrong, wrong]),
            ],
            "reader": [
                _write_run(
                    tmp_path / "reader_0", held, right, [wrong_on_ge, wrong_on_ge]
                ),
                _write_run(tmp_path / "reader_1", held, right, [wrong, wrong]),
            ],
        },
    }  # fmt: skip
    out = late_fusion.run(config, "lu0")
    metrics = json.loads((out / "metrics.json").read_text())

    def line_four(score: pd.Series) -> dict[str, float]:
        frame = held[[*benchmark_baselines.LIST_KEYS, "label"]].assign(
            scorer="m", score=score.to_numpy(np.float64)
        )
        rec = benchmark_baselines.line_records(
            benchmark_baselines.list_records(frame, 2)
        )
        return dict(zip(rec["model_id"], rec[MEAN_OF_FOUR]))

    m_right, m_wrong = line_four(right), line_four(wrong)
    m_plus, m_minus = line_four(right + noise), line_four(right - noise)
    # base seed 0: the mean control score is ``right``, so 0; seed 1: the full gap
    gap_base = {line: 0.5 * (m_right[line] - m_wrong[line]) for line in m_right}
    # the old measure (the mean of the controls' metrics) gives another value
    old_base = {
        line: 0.5 * (m_right[line] - 0.5 * (m_plus[line] + m_minus[line]))
        + 0.5 * (m_right[line] - m_wrong[line])
        for line in m_right
    }
    assert any(old_base[line] != pytest.approx(gap_base[line]) for line in m_right)
    # reader seed 0: full gap on V0/E0, 0 on V1/E1; seed 1: the full gap
    gap_reader = {
        line: (
            (m_right[line] - m_wrong[line])
            if line in {"V0", "E0"}
            else 0.5 * (m_right[line] - m_wrong[line])
        )
        for line in m_right
    }
    sets = {
        "val": ["V0", "V1"],
        "test": ["E0", "E1"],
        "test_without_geneeffect": ["E1"],
        "val_with_geneeffect": ["V0"],
        "test_with_geneeffect": ["E0"],
    }
    diff_by_row = {d["row"]: d for d in metrics["line_use_differences"]}
    assert set(diff_by_row) == {"blind", "reader"}
    for key, lines in sets.items():
        # blind: other-line tables equal own score -> 0 on every set
        assert metrics["line_use"]["blind"][key]["difference"] == pytest.approx(0.0)
        assert metrics["line_use"]["base"][key]["difference"] == pytest.approx(
            np.mean([gap_base[line] for line in lines])
        )
        assert metrics["line_use"]["base"][key]["difference"] > 0.0
        assert metrics["line_use"]["reader"][key]["difference"] == pytest.approx(
            np.mean([gap_reader[line] for line in lines])
        )
        assert metrics["line_use"]["reader"][key]["difference"] > 0.0
        # contrast is mean over lines of (gap_arm - gap_reference),
        # not the arm's own value
        expected_reader_contrast = np.mean(
            [gap_reader[line] - gap_base[line] for line in lines]
        )
        assert diff_by_row["reader"]["control"] == "base"
        assert diff_by_row["reader"][key]["difference"] == pytest.approx(
            expected_reader_contrast
        )
        assert diff_by_row["reader"][key]["difference"] != pytest.approx(
            metrics["line_use"]["reader"][key]["difference"]
        )
        assert diff_by_row["blind"][key]["difference"] == pytest.approx(
            -np.mean([gap_base[line] for line in lines])
        )
    text = (out / "results.md").read_text()
    for table in ("Table 6", "Table 7", "Table 8"):
        assert table in text


def test_the_cross_line_ordering_reads_the_raw_scores(tmp_path):
    # V0 is (1,0,0), V1 is (1,1,0): only (G0,G2) flips, SL in V1.
    # E0 is (0,1,0), E1 is (1,1,0): only (G0,G1) flips, SL in E1.
    twins = [("V1", (1, 1, 0)), ("E1", (1, 1, 0))]
    harness = benchmark_baselines.run(
        benchmark_baselines.load_config(write_harness(tmp_path, twins=twins)), "r0"
    )
    scores_path = harness / "scores.parquet"
    scores = pd.read_parquet(scores_path)
    # add a second with_geneeffect line on each held-out side so the with-GeneEffect
    # subset also has cross-line examples
    extra = scores[scores["model_id"].isin(["V1", "E1"])].copy()
    extra["model_id"] = extra["model_id"].map({"V1": "V2", "E1": "E2"})
    extra["list_id"] = extra["study_id"] + "|" + extra["model_id"]
    scores = pd.concat([scores, extra], ignore_index=True)
    scores.to_parquet(scores_path)
    split_csv = tmp_path / "split.csv"
    split_table = pd.read_csv(split_csv, dtype=str)
    split_table = pd.concat(
        [
            split_table,
            pd.DataFrame(
                {
                    "split": ["val", "test"],
                    "model_id": ["V2", "E2"],
                    "group": ["with_geneeffect", "with_geneeffect"],
                }
            ),
        ],
        ignore_index=True,
    )
    split_table.to_csv(split_csv, index=False)

    held = scores[scores["scorer"] == "labels"].reset_index(drop=True)
    # constant in each line, higher in the SL line (V1, V2, E1, E2)
    raw_right = (
        held["model_id"].isin(["V1", "V2", "E1", "E2"]).astype(float) * 9.0 + 1.0
    )
    # scaled score is 0 everywhere, so cross_line_ordering on scaled gives 0.5
    scaled_right = scaled(raw_right.to_numpy(), held["model_id"].to_numpy())
    assert cross_line_ordering(held, scaled_right, 10, 0)["val"][
        "value"
    ] == pytest.approx(0.5)
    # seed 1 flips only V2/E2 (with_geneeffect), leaving V1/E1 right
    raw_mix = held["model_id"].isin(["V1", "E1"]).astype(float) * 9.0 + 1.0

    config = {
        "kind": "sl_late_fusion", "seed": 0, "output_root": str(tmp_path),
        "task": "late", "rows": str(scores_path),
        "split": str(tmp_path / "split.json"), "top_k": 2, "bootstrap": 10,
        "other_lines": 1, "reference": "right",
        "runs": {
            "right": [
                _write_run(tmp_path / "r0", held, raw_right, [raw_right]),
                _write_run(tmp_path / "r1", held, raw_right, [raw_right]),
            ],
            "mixed": [
                _write_run(tmp_path / "m0", held, raw_right, [raw_right]),
                _write_run(tmp_path / "m1", held, raw_mix, [raw_mix]),
            ],
        },
    }  # fmt: skip
    out = late_fusion.run(config, "ord0")
    metrics = json.loads((out / "metrics.json").read_text())
    ordering = metrics["cross_line_ordering"]
    for key in ("val", "test", "val_with_geneeffect", "test_with_geneeffect"):
        assert ordering["right"][key]["mean"] == pytest.approx(1.0)
        assert ordering["right"][key]["seeds"] == pytest.approx([1.0, 1.0])
    # in mixed seed 1: V0=1, V2=1 (tie -> 0.5 on with_geneeffect),
    # V1=10 (beats V0 -> 0.75 on all)
    assert ordering["mixed"]["val_with_geneeffect"]["seeds"] == pytest.approx(
        [1.0, 0.5]
    )
    assert ordering["mixed"]["val_with_geneeffect"]["mean"] == pytest.approx(0.75)
    assert ordering["mixed"]["val"]["seeds"] == pytest.approx([1.0, 0.75])
    assert ordering["mixed"]["val"]["mean"] == pytest.approx(0.875)


def test_without_other_lines_the_report_is_as_before(tmp_path):
    twins = [("V1", (1, 0, 0)), ("E1", (0, 1, 0))]
    harness = benchmark_baselines.run(
        benchmark_baselines.load_config(write_harness(tmp_path, twins=twins)), "r0"
    )
    held = pd.read_parquet(harness / "scores.parquet")
    held = held[held["scorer"] == "labels"].reset_index(drop=True)
    right = held["label"].astype(float) * 10 + np.arange(len(held)) * 0.01

    cfg = {
        "kind": "sl_late_fusion", "seed": 0, "output_root": str(tmp_path),
        "task": "late", "rows": str(harness / "scores.parquet"),
        "split": str(tmp_path / "split.json"), "top_k": 2, "bootstrap": 10,
        "other_lines": None, "reference": "right",
        "runs": {
            "right": [
                _write_run(tmp_path / "a", held, right),
                _write_run(tmp_path / "b", held, 2 * right),
            ]
        },
    }  # fmt: skip
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    loaded = late_fusion.load_config(cfg_path)
    out = late_fusion.run(loaded, "none0")
    metrics = json.loads((out / "metrics.json").read_text())
    assert set(metrics) == {"run_id", "members", "sets", "differences", "agreement"}
    assert "line_use" not in metrics
    assert "line_use_differences" not in metrics
    assert "cross_line_ordering" not in metrics
    text = (out / "results.md").read_text()
    assert "Table 5" in text and "Table 6" not in text

    # load_config validates other_lines: null or an integer >= 1 (required key)
    for bad in (0, -1, True, 1.5, "4"):
        cfg_path.write_text(yaml.safe_dump(cfg | {"other_lines": bad}))
        with pytest.raises(ValueError, match="other_lines"):
            late_fusion.load_config(cfg_path)
    without_key = {k: v for k, v in cfg.items() if k != "other_lines"}
    cfg_path.write_text(yaml.safe_dump(without_key))
    with pytest.raises(ValueError, match="other_lines"):
        late_fusion.load_config(cfg_path)
    cfg_path.write_text(yaml.safe_dump(cfg | {"other_lines": 4}))
    assert late_fusion.load_config(cfg_path)["other_lines"] == 4


def test_late_fusion_idgap_w1_config_loads():
    from pathlib import Path

    config = late_fusion.load_config(Path("configs/sl/late_fusion_idgap_w1.yaml"))
    assert len(config["runs"]) == 5
    assert all(len(paths) == 3 for paths in config["runs"].values())
    assert config["other_lines"] == 4


def test_late_fusion_idgap_w2_config_loads():
    from pathlib import Path

    config = late_fusion.load_config(Path("configs/sl/late_fusion_idgap_w2.yaml"))
    assert len(config["runs"]) == 4
    assert all(len(paths) == 3 for paths in config["runs"].values())
    assert config["other_lines"] == 4
    base = config["runs"][config["reference"]]
    assert all("_idgap_w1/" in path for path in base)


def test_late_fusion_idgap_w1r_config_loads():
    from pathlib import Path

    config = late_fusion.load_config(Path("configs/sl/late_fusion_idgap_w1r.yaml"))
    assert len(config["runs"]) == 4
    assert all(len(paths) == 3 for paths in config["runs"].values())
    assert config["other_lines"] == 4
    base = config["runs"][config["reference"]]
    assert all("_idgap_w1/" in path for path in base)


def test_late_fusion_idgap_w2r_config_loads():
    from pathlib import Path

    config = late_fusion.load_config(Path("configs/sl/late_fusion_idgap_w2r.yaml"))
    assert len(config["runs"]) == 4
    assert all(len(paths) == 3 for paths in config["runs"].values())
    assert config["other_lines"] == 4
    base = config["runs"][config["reference"]]
    assert all("_idgap_w1/" in path for path in base)
    arms = [
        paths for name, paths in config["runs"].items() if name != config["reference"]
    ]
    assert all("_idgap_w2r/" in path for paths in arms for path in paths)
