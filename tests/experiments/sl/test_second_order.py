"""Core checks for the second-order channel cache builder (Task 5)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.splits import FixedSplit
from src.experiments.run_dir import open_manifest
from src.experiments.sl import second_order


def _write_split(path: Path, payload: dict[str, list[str]]) -> Path:
    path.write_text(json.dumps(payload))
    return path


def _make_manifest(
    root: Path,
    split_path: Path,
    fit: list[str],
    embedding_path: str = "configs/sl/encoder_stack_decoupled.yaml",
    labels_path: str = "labels.parquet",
) -> Path:
    manifest = root / "manifest.json"
    open_manifest(
        manifest,
        {
            "split_sha256": second_order.file_sha256(split_path),
            "fit_lines": sorted(fit),
            "embedding": embedding_path,
            "labels": labels_path,
        },
    )
    return manifest


def test_a_held_out_or_sl_line_in_the_fit_lines_is_refused():
    split = FixedSplit(
        train=("F1", "F2", "TRAIN_SL1", "UNLAB1"),
        val=("VAL1",),
        test=("TEST1",),
        unlabeled_train=("UNLAB1",),
    )
    # labelled single-cell fit lines and bulk-only fit lines (outside split) pass
    second_order.check_fit_lines(["F1", "F2", "BULK_FIT1"], split, sl=["TRAIN_SL1"])
    with pytest.raises(ValueError):
        second_order.check_fit_lines(["VAL1"], split, sl=[])
    with pytest.raises(ValueError):
        second_order.check_fit_lines(["TEST1"], split, sl=[])
    with pytest.raises(ValueError):
        second_order.check_fit_lines(["UNLAB1"], split, sl=[])
    with pytest.raises(ValueError):
        second_order.check_fit_lines(["TRAIN_SL1"], split, sl=["TRAIN_SL1"])


def test_a_combinatorial_pair_has_one_key_in_both_orders():
    rows = pd.DataFrame(
        {
            "design": ["combinatorial", "combinatorial", "anchor", "anchor"],
            "gene_a": ["A", "B", "A", "B"],
            "gene_b": ["B", "A", "B", "A"],
        }
    )
    keys, positions = second_order.pair_keys(rows)
    assert list(keys.columns) == ["gene_a", "gene_b", "combinatorial"]
    assert len(keys) == 3
    assert positions[0] == positions[1]
    assert positions[2] != positions[3]
    combo = keys.iloc[positions[0]]
    assert (combo["gene_a"], combo["gene_b"], bool(combo["combinatorial"])) == (
        "A",
        "B",
        True,
    )
    a_first = keys.iloc[positions[2]]
    b_first = keys.iloc[positions[3]]
    assert (a_first["gene_a"], a_first["gene_b"], bool(a_first["combinatorial"])) == (
        "A",
        "B",
        False,
    )
    assert (b_first["gene_a"], b_first["gene_b"], bool(b_first["combinatorial"])) == (
        "B",
        "A",
        False,
    )


def test_a_drug_anchor_has_a_zero_channel(tmp_path):
    genes = {"G0", "G1"}
    rows = pd.DataFrame(
        {
            "design": ["combinatorial", "anchor", "anchor"],
            "gene_a": ["G1", "G0", "drug:olaparib"],
            "gene_b": ["G0", "G1", "G1"],
        }
    )
    keys, positions = second_order.pair_keys(rows)
    drug_key = int(positions[2])
    assert (
        keys.iloc[drug_key]["gene_a"],
        keys.iloc[drug_key]["gene_b"],
        bool(keys.iloc[drug_key]["combinatorial"]),
    ) == ("drug:olaparib", "G1", False)

    in_axis = (keys["gene_a"].isin(genes) & keys["gene_b"].isin(genes)).to_numpy()
    signal = {"F1": 1.0, "F2": 2.0, "F3": 4.0, "SL1": 3.0, "SL2": -1.0}

    def raw(line: str) -> np.ndarray:
        out = np.zeros((len(keys), 2), dtype=np.float64)
        out[in_axis, 0] = signal[line]
        out[in_axis, 1] = -2.0 * signal[line]
        return out

    values, report = second_order.centred_channel(
        raw, ["F1", "F2", "F3"], ["SL1", "SL2"]
    )
    assert np.all(values[:, drug_key, :] == 0.0)
    assert report["constant_pairs"] == 1
    assert np.any(values[:, int(positions[0]), :] != 0.0)

    split_path = _write_split(
        tmp_path / "split.json",
        {"train": ["F1", "F2", "F3", "SL1"], "val": ["SL2"], "test": []},
    )
    root = tmp_path / "cache"
    _make_manifest(root, split_path, ["F1", "F2", "F3"])
    second_order.write_channel(
        root,
        "chan",
        values,
        keys,
        ["SL1", "SL2"],
        [],
        {"columns": ["c0", "c1"], "centring": "fit", "source": "synthetic", **report},
    )
    loaded, row_pos, missing = second_order.read_pair_channel(
        root / "chan", ["SL1", "SL2"], rows, ["F1", "F2", "F3"], split_path
    )
    assert missing == []
    assert int(row_pos[2]) == drug_key
    assert np.all(loaded[:, int(row_pos[2]), :] == 0.0)


def test_centring_leaves_a_constant_pair_at_zero_and_out_of_the_sd():
    # 3 pairs x 2 columns across 3 centring lines and 1 held-out line:
    # pair 0 varies in both columns;
    # pair 1 is constant on centring lines (and differs on the held-out line);
    # pair 2 varies in column 0 and is constant in column 1.
    table = {
        "C0": np.array([[1.0, 10.0], [5.0, -3.0], [0.0, 7.0]]),
        "C1": np.array([[2.0, 12.0], [5.0, -3.0], [2.0, 7.0]]),
        "C2": np.array([[3.0, 14.0], [5.0, -3.0], [4.0, 7.0]]),
        "H0": np.array([[4.0, 16.0], [99.0, 42.0], [6.0, 99.0]]),
    }
    centring = ["C0", "C1", "C2"]
    lines = ["C0", "C1", "C2", "H0"]

    values, report = second_order.centred_channel(
        lambda line: table[line], centring, lines
    )
    assert values.dtype == np.float16
    assert values.shape == (4, 3, 2)

    # mean over the centring lines of each pair is 0
    np.testing.assert_allclose(
        values[:3].astype(np.float64).mean(axis=0), 0.0, atol=1e-3
    )
    # constant pair (pair 1) and constant col (pair 2, col 1) are 0 on every line
    assert np.all(values[:, 1, :] == 0.0)
    assert np.all(values[:, 2, 1] == 0.0)
    assert report["constant_pairs"] == 1

    # exact SD over centred entries of the non-constant pairs on the centring lines
    expected_sd0 = float(np.std([-1.0, 0.0, 1.0, -2.0, 0.0, 2.0], ddof=0))
    expected_sd1 = float(np.std([-2.0, 0.0, 2.0], ddof=0))
    np.testing.assert_allclose(report["sd"], [expected_sd0, expected_sd1], rtol=1e-12)

    # held-out line values for varying entries equal (raw - centring mean) / sd
    np.testing.assert_allclose(
        values[3, 0].astype(np.float64),
        [(4.0 - 2.0) / expected_sd0, (16.0 - 12.0) / expected_sd1],
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        float(values[3, 2, 0]), (6.0 - 2.0) / expected_sd0, rtol=1e-3
    )


def test_a_channel_cache_of_another_split_or_line_set_is_refused(tmp_path):
    split_path = _write_split(
        tmp_path / "split.json",
        {"train": ["F1", "F2", "SL1"], "val": ["SL2"], "test": ["SL3"]},
    )
    other_split = _write_split(
        tmp_path / "other_split.json",
        {"train": ["F1", "F2", "SL1"], "val": ["SL3"], "test": ["SL2"]},
    )
    fit = ["F1", "F2"]
    lines = ["SL1", "SL2", "SL3"]
    rows = pd.DataFrame(
        {
            "design": ["combinatorial", "combinatorial", "anchor"],
            "gene_a": ["G1", "G2", "G1"],
            "gene_b": ["G2", "G1", "G2"],
        }
    )
    keys, _ = second_order.pair_keys(rows)
    raw_values = np.arange(len(lines) * len(keys) * 2, dtype=np.float32).reshape(
        len(lines), len(keys), 2
    )
    root = tmp_path / "second_order"
    _make_manifest(root, split_path, fit)
    second_order.write_channel(
        root,
        "rep",
        raw_values,
        keys,
        lines,
        ["SL3"],
        {
            "columns": ["mean", "min"],
            "centring": "fit",
            "sd": [1.0, 1.0],
            "constant_pairs": 0,
            "source": "linear",
        },
    )
    cache = root / "rep"

    # matching split, fit lines, reversed combinatorial rows and permuted lines work
    loaded, positions, missing = second_order.read_pair_channel(
        cache, ["SL3", "SL1"], rows, ["F2", "F1"], split_path
    )
    assert positions[0] == positions[1] and positions[0] != positions[2]
    assert missing == ["SL3"]
    np.testing.assert_array_equal(loaded[0], raw_values[2].astype(np.float16))
    np.testing.assert_array_equal(loaded[1], raw_values[0].astype(np.float16))

    # 1. another split sha256
    with pytest.raises(ValueError, match="split"):
        second_order.read_pair_channel(cache, lines, rows, fit, other_split)

    # 2. another fit-line list
    with pytest.raises(ValueError, match="fit"):
        second_order.read_pair_channel(cache, lines, rows, ["F1", "F3"], split_path)

    # 3. a row whose key is absent
    extra_rows = pd.concat(
        [
            rows,
            pd.DataFrame(
                {"design": ["combinatorial"], "gene_a": ["G1"], "gene_b": ["G9"]}
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="pair"):
        second_order.read_pair_channel(cache, lines, extra_rows, fit, split_path)

    # 4. a benchmark line absent from lines.json
    with pytest.raises(ValueError, match="lines"):
        second_order.read_pair_channel(
            cache, ["SL1", "SL_MISSING"], rows, fit, split_path
        )


def test_the_second_order_config_loads_and_refuses_bad_keys_or_steps(tmp_path):
    config = second_order.load_config(Path("configs/sl/second_order.yaml"))
    assert config["kind"] == "sl_second_order"
    assert config["embedding"] == "configs/sl/encoder_stack_decoupled.yaml"
    assert config["out"] == "data/sl_gene_in_line/v2/second_order"
    assert config["folds"] == 5
    assert set(config["depmap"]) == {"damaging", "copy_number"}
    assert config["reporters"] == {"top_k": 10, "min_rho": 0.2, "min_loss_lines": 15}
    assert config["ridge"]["alphas"] == [1, 10, 100, 1000, 10000, 100000]
    assert config["natloss"]["rank"] == 8

    # unknown step refused by parser
    with pytest.raises(SystemExit):
        second_order.main(["configs/sl/second_order.yaml", "--steps", "unknown_step"])

    # missing key refused by load_config
    bad = tmp_path / "bad.yaml"
    bad.write_text("kind: sl_second_order\n")
    with pytest.raises(ValueError, match="missing"):
        second_order.load_config(bad)


def test_fit_context_and_manifest_wire_base_data_and_refuse_drift(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace
    import torch

    split_path = _write_split(
        tmp_path / "split.json",
        {"train": ["F1", "F2", "F3", "SL1"], "val": ["SL2"], "test": []},
    )
    split = FixedSplit(train=("F1", "F2", "F3", "SL1"), val=("SL2",), test=())
    genes = ["G0", "G1", "G2"]
    lines = ["F1", "F2", "F3", "SL1", "SL2"]
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "val"],
            "design": ["combinatorial", "combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic", "genetic"],
            "study_id": ["S", "S", "S"],
            "list_id": ["S:SL1", "S:SL1", "S:SL2"],
            "model_id": ["SL1", "SL1", "SL2"],
            "gene_a": ["G0", "G1", "G0"],
            "gene_b": ["G1", "G2", "G1"],
            "label": [1, 0, 1],
            "line": [3, 3, 4],
            "a": [0, 1, 0],
            "b": [1, 2, 1],
        }
    )
    rng = np.random.default_rng(0)
    effect = pd.DataFrame(
        rng.normal(-0.5, 0.4, (len(lines), len(genes))), index=lines, columns=genes
    )
    effect.loc["SL2"] = 100.0  # held-out SL line must not affect definitions
    fake_data = SimpleNamespace(
        lines=lines,
        genes=genes,
        fit=torch.tensor([0, 1, 2]),
        rows=rows,
        training_lines=torch.tensor([3]),
    )
    fake_base = SimpleNamespace(
        split=split,
        gene_effect=effect,
        config={"joint_config": str(tmp_path / "joint.yaml")},
    )
    base_cfg = {"split": str(split_path), "labels": "labels.parquet"}
    monkeypatch.setattr(second_order.embedding, "load_config", lambda p: base_cfg)
    monkeypatch.setattr(
        second_order.embedding, "load_data", lambda c, d: (fake_data, fake_base, {})
    )
    monkeypatch.setattr(
        "src.experiments.joint_config.load_config",
        lambda p: {
            "features": {
                "variable_gene_min_observations": 3,
                "variable_gene_percentile": 50,
                "selective_min_lines": 1,
                "selective_max_fraction": 0.9,
                "residual_sd_floor_percentile": 10,
            }
        },
    )
    cfg = second_order.load_config(Path("configs/sl/second_order.yaml"))
    cfg["out"] = str(tmp_path / "out")
    context = second_order.fit_context(cfg)
    assert context.fit == ["F1", "F2", "F3"]
    assert context.sl == ["SL1", "SL2"]
    assert context.training == ["SL1"]
    assert context.definitions.genes == tuple(genes)
    assert np.isclose(
        context.definitions.gene_means["G0"],
        effect.loc[["F1", "F2", "F3"], "G0"].mean(),
    )

    # open_root_manifest writes once and refuses a rebuild under another fit-line set
    manifest_path = second_order.open_root_manifest(context)
    assert manifest_path.is_file()
    second_order.open_root_manifest(context)
    context.fit = ["F1", "F2"]
    with pytest.raises(ValueError, match="other settings"):
        second_order.open_root_manifest(context)

    # main dispatches to the named step (raising NotImplementedError in Task 5)
    monkeypatch.setattr(second_order, "load_config", lambda p: cfg)
    with pytest.raises(NotImplementedError, match="residuals"):
        context.fit = ["F1", "F2", "F3"]
        monkeypatch.setattr(second_order, "fit_context", lambda c: context)
        second_order.main(["dummy.yaml", "--steps", "residuals"])
