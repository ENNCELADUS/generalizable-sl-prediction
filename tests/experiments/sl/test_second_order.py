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
    assert config["reporters_v2"] == {
        "top_k": 10,
        "fdr": 0.05,
        "joint_min_rho": 0.15,
        "joint_min_lines": 100,
        "silenced_min_rho": 0.30,
        "silenced_min_lines": 40,
        "null_check_sample": 200,
    }
    assert config["ridge"]["alphas"] == [1, 10, 100, 1000, 10000, 100000]
    assert config["natloss"]["rank"] == 8
    assert config["natloss_v2"] == {
        "width": 64,
        "hidden": 128,
        "rank": 32,
        "min_loss_lines": 20,
        "min_loss_lineages": 3,
        "min_intact_lines": 20,
        "holdout_folds": 10,
        "batch": 4096,
        "learning_rate": 1.0e-3,
        "weight_decay": 0.01,
        "max_epochs": 30,
        "patience": 4,
    }

    # unknown step refused by parser
    with pytest.raises(SystemExit):
        second_order.main(["configs/sl/second_order.yaml", "--steps", "unknown_step"])

    # missing key refused by load_config
    bad = tmp_path / "bad.yaml"
    bad.write_text("kind: sl_second_order\n")
    with pytest.raises(ValueError, match="missing"):
        second_order.load_config(bad)

    # bad reporters_v2 fields refused by load_config
    import yaml

    for key, bad_val in (
        ("top_k", 0),
        ("fdr", 0.0),
        ("fdr", 1.5),
        ("joint_min_rho", -0.1),
        ("joint_min_lines", 2),
        ("silenced_min_rho", 1.1),
        ("silenced_min_lines", 2),
        ("null_check_sample", -1),
    ):
        broken = {**config, "reporters_v2": {**config["reporters_v2"], key: bad_val}}
        bad.write_text(yaml.safe_dump(broken))
        with pytest.raises(ValueError, match=f"reporters_v2\\.{key}"):
            second_order.load_config(bad)

    # bad natloss_v2 fields refused by load_config
    for key, bad_val in (
        ("width", 0),
        ("hidden", 0),
        ("rank", 0),
        ("min_loss_lines", 0),
        ("min_loss_lineages", 0),
        ("min_intact_lines", 0),
        ("holdout_folds", 1),
        ("batch", 0),
        ("learning_rate", 0.0),
        ("weight_decay", -0.1),
        ("max_epochs", 0),
        ("patience", 0),
    ):
        broken = {**config, "natloss_v2": {**config["natloss_v2"], key: bad_val}}
        bad.write_text(yaml.safe_dump(broken))
        with pytest.raises(ValueError, match=f"natloss_v2\\.{key}"):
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


# ---------------------------------------------------------------------------
# Task 6: residual sources and natural-loss indicator
# ---------------------------------------------------------------------------


def _residual_world(
    tmp_path: Path,
    *,
    drop_sl_gene_effect: str | None = None,
    planted_ridge: bool = False,
    multi_cell: bool = True,
    single_centroid: bool = False,
    extra_bulk_sl: str | None = None,
) -> tuple[second_order.FitContext, dict[str, np.ndarray]]:
    """Build a synthetic FitContext on ``tests/fixtures/linear_model.py``."""
    from dataclasses import replace
    from types import SimpleNamespace
    import torch

    from src.linear_model.targets import fit_definitions_on
    from tests.fixtures.linear_model import GENES, TARGETS, synthetic_base, tiny_config

    lm_cfg = tiny_config(tmp_path)
    # Match default_linear_model.yaml's two-stage reference (components + selected).
    lm_cfg["reference"] = {
        "experiment": "affine",
        "block_set": "selected",
        "components_penalty": 1.0,
        "gene_penalty": 10.0,
    }
    base = synthetic_base(lm_cfg)
    sc = list(base.bridge.single_cell_train)  # S0..S19 (S18, S19 have no bulk row)
    extras = [m for m in base.bridge.bulk.index if m not in set(base.bridge.paired)]
    fit = [*sc[:14], "S18", "S19", *extras]  # 26 fit lines (24 with bulk, 2 without)
    sl = [*sc[14:18], *base.bridge.val[:2], *base.bridge.test[:2]]
    if extra_bulk_sl is not None:
        sl = [*sl, extra_bulk_sl]
    all_lines = [*fit, *sl]

    rng = np.random.default_rng(7)
    embed_dim = 6
    line_means = {m: rng.normal(0.0, 1.0, size=embed_dim) for m in all_lines}
    gene_effect = base.gene_effect.copy()
    if extra_bulk_sl is not None:
        gene_effect.loc[extra_bulk_sl] = rng.normal(-0.5, 0.4, size=len(TARGETS))

    if planted_ridge:
        # Plant a clean linear map from the per-line mean cell embedding to residuals.
        weights = rng.normal(0.0, 1.0, size=(embed_dim, len(TARGETS)))
        mean_mat = np.stack([line_means[m] for m in all_lines])
        planted = (
            -0.5
            + mean_mat @ weights
            + 0.05 * rng.normal(size=(len(all_lines), len(TARGETS)))
        )
        gene_effect = pd.DataFrame(planted, index=all_lines, columns=TARGETS)

    if drop_sl_gene_effect is not None:
        gene_effect = gene_effect.drop(index=[drop_sl_gene_effect])

    settings = {
        "variable_gene_min_observations": 3,
        "variable_gene_percentile": 50,
        "selective_min_lines": 1,
        "selective_max_fraction": 0.99,
        "residual_sd_floor_percentile": 10,
    }
    definitions = fit_definitions_on(gene_effect, fit, TARGETS, settings)
    if planted_ridge:
        # Ensure all 8 target genes are in selective so per-line Spearman is defined.
        definitions = replace(definitions, selective=tuple(definitions.genes))

    # Build cell embeddings: either multi-cell per line or single centroid per line.
    cell_parts = []
    counts = []
    for i, m in enumerate(all_lines):
        if single_centroid or not multi_cell:
            cell_parts.append(line_means[m][None, :])
            counts.append(1)
        else:
            n_cells = 3 + (i % 3)
            offsets_noise = rng.normal(0.0, 0.5, size=(n_cells, embed_dim))
            offsets_noise -= offsets_noise.mean(axis=0, keepdims=True)
            cell_parts.append(line_means[m][None, :] + offsets_noise)
            counts.append(n_cells)
    cells = torch.tensor(np.vstack(cell_parts), dtype=torch.float32)
    offsets = torch.tensor(np.concatenate([[0], np.cumsum(counts)]), dtype=torch.long)
    prior = torch.ones(len(cells), dtype=torch.float32) if single_centroid else None

    split_map = {}
    for m in sl:
        if m in set(base.bridge.val):
            split_map[m] = "val"
        elif m in set(base.bridge.test):
            split_map[m] = "test"
        else:
            split_map[m] = "train"
    rows = pd.DataFrame(
        {
            "split": [split_map[m] for m in sl],
            "model_id": sl,
            "design": ["combinatorial"] * len(sl),
            "condition": ["genetic"] * len(sl),
            "study_id": ["S0"] * len(sl),
            "list_id": [f"S0:{m}" for m in sl],
            "gene_a": [TARGETS[0]] * len(sl),
            "gene_b": [TARGETS[1]] * len(sl),
            "label": [i % 2 for i in range(len(sl))],
            "line": [all_lines.index(m) for m in sl],
            "a": [0] * len(sl),
            "b": [1] * len(sl),
        }
    )

    models = base.models.copy()
    if extra_bulk_sl is not None:
        models.loc[extra_bulk_sl] = {"patient_id": extra_bulk_sl, "lineage": "Lymphoid"}
    base = replace(base, gene_effect=gene_effect, models=models)
    data = SimpleNamespace(
        lines=all_lines,
        genes=list(definitions.genes),
        cells=cells,
        offsets=offsets,
        prior=prior,
        rows=rows,
        fit=torch.arange(len(fit), dtype=torch.long),
        training_lines=torch.tensor(
            [all_lines.index(m) for m in sl if split_map[m] == "train"],
            dtype=torch.long,
        ),
    )

    # Write a synthetic bulk CSV for extra_bulk_sl if requested.
    bulk_path = tmp_path / "bulk.csv"
    if extra_bulk_sl is not None:
        bulk_df = pd.DataFrame(
            rng.uniform(0.5, 5.0, size=(1, len(GENES))),
            index=[extra_bulk_sl],
            columns=[f"{g} ({i + 1})" for i, g in enumerate(GENES)],
        )
        bulk_df.to_csv(bulk_path)

    cfg = second_order.load_config(Path("configs/sl/second_order.yaml"))
    cfg["out"] = str(tmp_path / "out")
    cfg["bulk_expression"] = str(bulk_path)
    context = second_order.FitContext(
        config=cfg,
        data=data,
        base=base,
        fit=fit,
        sl=sl,
        training=[m for m in sl if split_map[m] == "train"],
        definitions=definitions,
        split=base.split,
    )
    return context, line_means


def test_an_out_of_fold_prediction_does_not_read_its_own_line(tmp_path):
    from dataclasses import replace

    context, _ = _residual_world(tmp_path)
    # Fix a single alpha for the ridge check so changing one line cannot flip alpha.
    context.config["ridge"]["alphas"] = [10.0]

    # Share a patient_id between fit[0] and fit[1] to also verify patient grouping.
    models = context.base.models.copy()
    models.loc[context.fit[1], "patient_id"] = models.loc[context.fit[0], "patient_id"]
    context = replace(context, base=replace(context.base, models=models))

    target_line = context.fit[0]
    patient_mate = context.fit[1]
    ge2 = context.base.gene_effect.copy()
    ge2.loc[target_line] = ge2.loc[target_line] + 4.0
    context2 = replace(context, base=replace(context.base, gene_effect=ge2))

    lin1 = second_order.linear_residuals(context)
    lin2 = second_order.linear_residuals(context2)
    assert list(lin1.index) == [*context.fit, *context.sl]
    assert list(lin1.columns) == list(context.definitions.genes)
    np.testing.assert_allclose(lin1.loc[target_line], lin2.loc[target_line], atol=1e-12)
    np.testing.assert_allclose(
        lin1.loc[patient_mate], lin2.loc[patient_mate], atol=1e-12
    )
    assert not np.allclose(lin1.loc[context.sl], lin2.loc[context.sl])

    st1, _ = second_order.stack_residuals(context)
    st2, _ = second_order.stack_residuals(context2)
    np.testing.assert_allclose(st1.loc[target_line], st2.loc[target_line], atol=1e-12)
    np.testing.assert_allclose(st1.loc[patient_mate], st2.loc[patient_mate], atol=1e-12)
    assert not np.allclose(st1.loc[context.sl], st2.loc[context.sl])


def test_no_sl_line_enters_the_linear_or_the_ridge_fit(tmp_path):
    from dataclasses import replace

    context, _ = _residual_world(tmp_path, extra_bulk_sl="BULK_SL0")
    ge2 = context.base.gene_effect.copy()
    for line in context.sl:
        ge2.loc[line] = ge2.loc[line] + 50.0
    context2 = replace(context, base=replace(context.base, gene_effect=ge2))

    lin1 = second_order.linear_residuals(context)
    lin2 = second_order.linear_residuals(context2)
    np.testing.assert_allclose(lin1.to_numpy(), lin2.to_numpy(), atol=1e-12)

    st1, rep1 = second_order.stack_residuals(context)
    st2, rep2 = second_order.stack_residuals(context2)
    np.testing.assert_allclose(st1.to_numpy(), st2.to_numpy(), atol=1e-12)
    assert rep1["alpha"] == rep2["alpha"]
    assert rep1["oof_mse"] == rep2["oof_mse"]


def test_the_ridge_reads_the_mean_cell_embedding_and_chooses_alpha_out_of_fold(
    tmp_path,
):
    context_multi, line_means = _residual_world(
        tmp_path / "multi", planted_ridge=True, multi_cell=True
    )
    all_lines = [*context_multi.fit, *context_multi.sl]
    extracted = second_order.mean_cell_embeddings(context_multi.data, all_lines)
    expected = np.stack([line_means[m] for m in all_lines])
    np.testing.assert_allclose(extracted.to_numpy(), expected, rtol=1e-5, atol=1e-5)

    stack_multi, report_multi = second_order.stack_residuals(context_multi)
    assert report_multi["alpha"] in context_multi.config["ridge"]["alphas"]
    assert set(report_multi["oof_mse"]) == {
        str(a) for a in context_multi.config["ridge"]["alphas"]
    }
    assert report_multi["line_spearman"]["fit"]["line_spearman"] > 0.5
    assert report_multi["line_spearman"]["sl"]["line_spearman"] > 0.5

    # Single-centroid layout (cells.subgroups.count == 1) matches multi-cell mean.
    context_one, _ = _residual_world(
        tmp_path / "one", planted_ridge=True, single_centroid=True
    )
    stack_one, report_one = second_order.stack_residuals(context_one)
    np.testing.assert_allclose(
        stack_one.to_numpy(), stack_multi.to_numpy(), rtol=1e-5, atol=1e-5
    )
    assert report_one["alpha"] == report_multi["alpha"]


def test_the_measured_residual_uses_the_fit_lines_means_and_scale(tmp_path):
    context, _ = _residual_world(tmp_path, drop_sl_gene_effect="T1")
    measured = second_order.measured_residuals(context)
    all_lines = [*context.fit, *context.sl]
    genes = list(context.definitions.genes)
    assert list(measured.index) == all_lines
    assert list(measured.columns) == genes

    # Check exact (y - mu_fit) / sigma_fit for lines with GeneEffect (NaN preserved).
    mu = context.definitions.gene_means.loc[genes]
    sd = context.definitions.residual_scale.loc[genes]
    for line in [context.fit[0], context.fit[5], context.sl[0], "V0"]:
        expected = (context.base.gene_effect.loc[line, genes] - mu) / sd
        np.testing.assert_allclose(
            measured.loc[line].to_numpy(),
            expected.to_numpy(),
            rtol=1e-12,
            equal_nan=True,
        )
    # T1 has no measured GeneEffect row -> all NaN.
    assert measured.loc["T1"].isna().all()
    # S0 had a single NaN entry at G0 in synthetic_base -> still NaN.
    assert np.isnan(measured.loc["S0", "G0"])

    # Step function and CLI main dispatch write float32 parquets and manifest telemetry.
    payload = second_order.residuals(context)
    res_dir = Path(context.config["out"]) / "residuals"
    for name in ("linear", "stack", "measured"):
        table = pd.read_parquet(res_dir / f"{name}.parquet")
        assert list(table.index) == all_lines
        assert list(table.columns) == genes
        assert all(dt == np.float32 for dt in table.dtypes)
    assert payload["rows"] == len(all_lines)
    assert payload["tables"]["measured"]["nan_share"] > 0.0
    assert payload["tables"]["linear"]["nan_share"] == 0.0
    assert payload["tables"]["stack"]["nan_share"] == 0.0
    assert payload["ridge"]["alpha"] in context.config["ridge"]["alphas"]
    assert "linear" in payload["line_spearman"]
    assert "stack" in payload["line_spearman"]

    # End-to-end CLI dispatch records the step in manifest.json.
    split_path = _write_split(
        tmp_path / "split_res.json",
        {"train": context.fit, "val": context.sl, "test": []},
    )
    orig_load_cfg = second_order.load_config
    orig_fit_ctx = second_order.fit_context
    orig_emb_load = second_order.embedding.load_config
    try:
        second_order.load_config = lambda p: context.config  # type: ignore[assignment]
        second_order.fit_context = lambda c: context  # type: ignore[assignment]
        second_order.embedding.load_config = lambda p: {  # type: ignore[assignment]
            "split": str(split_path),
            "labels": "labels.parquet",
        }
        assert second_order.main(["dummy.yaml", "--steps", "residuals"]) == 0
    finally:
        second_order.load_config = orig_load_cfg  # type: ignore[assignment]
        second_order.fit_context = orig_fit_ctx  # type: ignore[assignment]
        second_order.embedding.load_config = orig_emb_load  # type: ignore[assignment]
    manifest = json.loads((Path(context.config["out"]) / "manifest.json").read_text())
    assert "residuals" in manifest["steps"]
    assert manifest["steps"]["residuals"]["rows"] == len(all_lines)
    assert manifest["steps"]["residuals"]["ridge"]["alpha"] == payload["ridge"]["alpha"]


def test_natural_loss_is_a_damaging_call_a_deep_loss_or_a_low_and_rare_expression(
    tmp_path,
):
    from src.experiments.sl.conditional import bridged_rows

    context, _ = _residual_world(tmp_path)
    fit = context.fit
    genes = ["G0", "G1", "G2", "G3", "G4", "G5", "MISSING_GENE"]
    present_genes = ["G0", "G1", "G2", "G3", "G4", "G5"]
    cols = [f"{g} ({i + 1})" for i, g in enumerate(present_genes)]

    # 1. Damaging mutation CSV (Omics format with default + non-default rows).
    # Omit fit[-1] from mutation and CN CSVs to verify absent lines are not lost.
    mut_lines = fit[:-1]
    mut_vals = np.zeros((len(mut_lines), len(present_genes)), dtype=np.float32)
    mut_vals[0, 0] = 1.0  # fit[0] has damaging mutation in G0
    mut_df = pd.DataFrame(mut_vals, columns=cols)
    mut_df.insert(0, "IsDefaultEntryForMC", "Yes")
    mut_df.insert(0, "IsDefaultEntryForModel", "Yes")
    mut_df.insert(0, "ModelID", mut_lines)
    mut_df.insert(0, "ModelConditionID", [f"MC-{i}" for i in range(len(mut_lines))])
    mut_df.insert(0, "SequencingID", [f"SEQ-{i}" for i in range(len(mut_lines))])
    # Add a non-default row that would mark fit[1] in G0 if not filtered.
    extra_row = mut_df.iloc[[1]].copy()
    extra_row["SequencingID"] = "SEQ-NONDEFAULT"
    extra_row["IsDefaultEntryForModel"] = "No"
    extra_row[cols[0]] = 2.0
    mut_df = pd.concat([mut_df, extra_row], ignore_index=True)
    damaging_path = tmp_path / "damaging.csv"
    mut_df.to_csv(damaging_path, index=False)

    # 2. Copy-number CSV (ModelID first column): neutral log2(1 + 1) = 1.0 everywhere.
    cn_vals = np.ones((len(mut_lines), len(present_genes)), dtype=np.float32)
    # Deep loss rule: 2^v - 1 < 2^-0.8 (~0.5743) => v < ~0.6548.
    cn_vals[1, 1] = 0.5  # fit[1] deep loss in G1
    cn_vals[2, 1] = 0.7  # fit[2] just above cutoff -> NOT deep loss
    cn_df = pd.DataFrame(cn_vals, index=mut_lines, columns=cols)
    cn_path = tmp_path / "cn.csv"
    cn_df.to_csv(cn_path)

    # 3. Bulk expression CSV: omit S18 and S19 so they fall back to bridged pseudo-bulk.
    bulk_lines = [m for m in fit if m not in ("S18", "S19")]
    expr = np.full((len(bulk_lines), len(present_genes)), 3.0, dtype=np.float64)
    # G2: fit[2] and fit[3] have 0.2 (bottom 15% AND < 1.0); others 3.0.
    expr[bulk_lines.index(fit[2]), 2] = 0.2
    expr[bulk_lines.index(fit[3]), 2] = 0.2
    # G3: bottom 15% is at 1.0 (>= floor 1.0), others 3.0 -> NONE lost.
    expr[bulk_lines.index(fit[4]), 3] = 1.0
    expr[bulk_lines.index(fit[5]), 3] = 1.0
    # G4: half the fit lines are 0.0 (so 15th percentile is 0.0); fit[12] is 0.5
    # (< 1.0, but NOT in bottom 15%) -> NOT lost.
    for idx in range(12):
        expr[idx, 4] = 0.0
    expr[12, 4] = 0.5
    # G5: bulk lines are high (5.0); S18 and S19 (no bulk RNA) read bridged pseudo-bulk.
    # Choose raw pseudobulk values on S18/S19 using their exact fold bridges so bridged
    # G0..G4 are 3.0 (high, not lost) while bridged G5 is 0.2 on S18 (< 1.0, bottom 15%)
    # and 4.0 on S19 (>= 1.0).
    expr[:, 5] = 5.0
    assignment, _, bridges = bridged_rows(context.base)
    pb = context.base.bridge.pseudobulk.copy()
    targets_by_line = {
        "S18": {"G0": 3.0, "G1": 3.0, "G2": 3.0, "G3": 3.0, "G4": 3.0, "G5": 0.2},
        "S19": {"G0": 3.0, "G1": 3.0, "G2": 3.0, "G3": 3.0, "G4": 3.0, "G5": 4.0},
    }
    for line_id, gene_targets in targets_by_line.items():
        fitted = bridges[assignment[line_id]]
        for gene_name, target_val in gene_targets.items():
            pos = list(fitted.genes).index(gene_name)
            slope = float(fitted.slope[pos])
            intercept = float(fitted.intercept[pos])
            assert abs(slope) > 1e-6
            pb.loc[line_id, gene_name] = (target_val - intercept) / slope
    from dataclasses import replace

    context = replace(
        context,
        base=replace(context.base, bridge=replace(context.base.bridge, pseudobulk=pb)),
    )

    bulk_df = pd.DataFrame(expr, index=bulk_lines, columns=cols)
    bulk_path = tmp_path / "bulk_natloss.csv"
    bulk_df.to_csv(bulk_path)

    context.config["depmap"]["damaging"] = str(damaging_path)
    context.config["depmap"]["copy_number"] = str(cn_path)
    context.config["bulk_expression"] = str(bulk_path)

    loss = second_order.natural_loss(context, genes)
    assert list(loss.index) == fit
    assert list(loss.columns) == genes
    assert all(dt == np.dtype(bool) for dt in loss.dtypes)

    # Rule 1: damaging mutation only on fit[0], G0 (non-default row on fit[1] ignored)
    assert bool(loss.loc[fit[0], "G0"]) is True
    assert bool(loss.loc[fit[1], "G0"]) is False

    # Rule 2: deep CN loss on fit[1], G1; fit[2] just above cutoff is False
    assert bool(loss.loc[fit[1], "G1"]) is True
    assert bool(loss.loc[fit[2], "G1"]) is False

    # Rule 3a: bottom 15% AND < 1.0 on G2
    assert bool(loss.loc[fit[2], "G2"]) is True
    assert bool(loss.loc[fit[3], "G2"]) is True
    assert bool(loss.loc[fit[0], "G2"]) is False

    # Rule 3b: bottom 15% at 1.0 (>= floor 1.0) on G3 -> NOT lost
    assert not loss["G3"].any()

    # Rule 3c: < 1.0 (0.5) but NOT in bottom 15% on G4 -> NOT lost; 0.0 lines ARE lost
    assert bool(loss.loc[bulk_lines[0], "G4"]) is True
    assert bool(loss.loc[bulk_lines[12], "G4"]) is False

    # Rule 3d: fit lines without bulk RNA read bridged pseudo-bulk (S18=0.2, S19=4.0)
    assert bool(loss.loc["S18", "G5"]) is True
    assert bool(loss.loc["S19", "G5"]) is False

    # Missing line (fit[-1] absent from mut & cn) and missing gene -> False, no error
    assert bool(loss.loc[fit[-1], "G0"]) is False
    assert bool(loss.loc[fit[-1], "G1"]) is False
    assert not loss["MISSING_GENE"].any()


# ---------------------------------------------------------------------------
# Task 7: reporters and the four reporter caches
# ---------------------------------------------------------------------------


def _make_reporter_context(
    tmp_path: Path,
    *,
    genes: list[str],
    selective: list[str],
    fit: list[str],
    sl_train: list[str],
    sl_held: list[str],
    gene_effect: pd.DataFrame,
    rows: pd.DataFrame,
    paralogs: pd.DataFrame,
    complexes: pd.DataFrame,
    hallmark: pd.DataFrame,
    lineages: dict[str, str] | None = None,
    expression: pd.DataFrame | np.ndarray | None = None,
) -> second_order.FitContext:
    """Build a lightweight synthetic FitContext for reporter and coverage tests."""
    from types import SimpleNamespace
    import torch

    from src.linear_model.reference import Reference
    from src.linear_model.targets import Definitions

    sl = [*sl_train, *sl_held]
    all_lines = [*fit, *sl]
    line_pos = {m: i for i, m in enumerate(all_lines)}
    gene_pos = {g: i for i, g in enumerate(genes)}

    mu = gene_effect.reindex(index=fit, columns=genes).mean(axis=0).fillna(0.0)
    sd = gene_effect.reindex(index=fit, columns=genes).std(axis=0).fillna(1.0)
    sd = sd.where(sd > 0.0, 1.0)
    definitions = Definitions(
        genes=tuple(genes),
        gene_means=mu,
        selective=tuple(selective),
        variable=tuple(genes),
        residual_scale=sd,
    )
    split = FixedSplit(
        train=tuple([*fit, *sl_train]),
        val=tuple(sl_held[:1]),
        test=tuple(sl_held[1:]),
    )
    rows_aug = rows.copy()
    rows_aug["line"] = [line_pos[m] for m in rows_aug["model_id"]]
    rows_aug["a"] = [gene_pos.get(g, -1) for g in rows_aug["gene_a"]]
    rows_aug["b"] = [gene_pos.get(g, -1) for g in rows_aug["gene_b"]]

    side = pd.Index(fit, name="model_id")
    reference = Reference(
        paralogs=paralogs,
        complexes=complexes,
        hallmark=hallmark,
        progeny=pd.DataFrame({"pathway": [], "gene": [], "weight": []}),
        drivers=pd.DataFrame({"KRAS": 0}, index=side),
        msi=pd.Series(0.0, index=side),
    )
    lin_map = lineages or {m: "Lung" for m in all_lines}
    models = pd.DataFrame(
        {
            "patient_id": all_lines,
            "lineage": [lin_map.get(m, "Lung") for m in all_lines],
        },
        index=all_lines,
    )
    base = SimpleNamespace(
        split=split,
        gene_effect=gene_effect,
        definitions=definitions,
        models=models,
        reference=reference,
        bridge=None,
        config={},
    )
    if expression is None:
        expr_arr = np.zeros((len(all_lines), len(genes)), dtype=np.float32)
    elif isinstance(expression, pd.DataFrame):
        expr_arr = expression.loc[all_lines].to_numpy(dtype=np.float32)
    else:
        expr_arr = np.asarray(expression, dtype=np.float32)
    data = SimpleNamespace(
        lines=all_lines,
        genes=list(genes),
        expression=torch.tensor(expr_arr, dtype=torch.float32),
        rows=rows_aug,
        fit=torch.arange(len(fit), dtype=torch.long),
        training_lines=torch.tensor([line_pos[m] for m in sl_train], dtype=torch.long),
    )
    cfg = second_order.load_config(Path("configs/sl/second_order.yaml"))
    cfg["out"] = str(tmp_path / "out")
    cfg["gene_in_line"] = str(tmp_path / "gene_in_line")
    return second_order.FitContext(
        config=cfg,
        data=data,
        base=base,
        fit=list(fit),
        sl=sl,
        training=list(sl_train),
        definitions=definitions,
        split=split,
    )


def _write_gil_cache(
    root: Path,
    name: str,
    genes: list[str],
    per_line: dict[str, np.ndarray],
) -> None:
    """Write a synthetic gene-in-line cache
    (``<root>/<name>/{genes.json,<ModelID>.npy}``)."""
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "genes.json").write_text(json.dumps(genes))
    for model_id, arr in per_line.items():
        np.save(directory / f"{model_id}.npy", np.asarray(arr, dtype=np.float16))


def test_reporters_are_selective_and_exclude_the_pair_and_its_paralogs(tmp_path):
    genes = ["A", "B", "PA", "PB", "NONSEL", "R1", "R2", "R3"]
    selective = ["A", "B", "PA", "PB", "R1", "R2", "R3"]  # NONSEL excluded
    fit = [f"F{i}" for i in range(20)]
    sl_train, sl_held = ["SL0"], ["SL1"]

    rng = np.random.default_rng(10)
    sig = rng.normal(size=len(fit))
    ge_data = rng.normal(0.0, 1.0, size=(len(fit) + 2, len(genes)))
    ge = pd.DataFrame(ge_data, index=[*fit, *sl_train, *sl_held], columns=genes)
    # Plant perfect correlation on fit lines between B and PA, PB, NONSEL, R2.
    for col in ("B", "PA", "PB", "NONSEL", "R2"):
        ge.loc[fit, col] = sig

    paralogs = pd.DataFrame(
        {"gene": ["A", "B"], "paralog": ["PA", "PB"], "identity": [70.0, 65.0]}
    )
    # Complex 1 holds A, B, PA, PB, NONSEL, R1 -> only R1 is a valid candidate.
    complexes = pd.DataFrame(
        {"complex_id": [1] * 6, "gene": ["A", "B", "PA", "PB", "NONSEL", "R1"]}
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "val", "train"],
            "model_id": ["SL0", "SL1", "SL0"],
            "design": ["combinatorial", "combinatorial", "anchor"],
            "condition": ["genetic", "genetic", "genetic"],
            "study_id": ["S0", "S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL1", "S0:SL0:drug"],
            "gene_a": ["A", "A", "drug:olaparib"],
            "gene_b": ["B", "B", "B"],
            "label": [1, 0, 1],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=selective,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    loss.loc[fit[:18], "A"] = True

    positions, weights, _ = second_order.reporter_sets(ctx, keys, loss)
    pair_idx = int(keys.index[(keys["gene_a"] == "A") & (keys["gene_b"] == "B")][0])
    drug_idx = int(keys.index[keys["gene_a"] == "drug:olaparib"][0])

    rep_genes = {genes[i] for i in positions[pair_idx]}
    assert rep_genes == {"R1", "R2"}
    assert rep_genes.isdisjoint({"A", "B", "PA", "PB", "NONSEL"})
    assert rep_genes <= set(selective)
    # Drug anchor has no reporter even though B is in complex 1.
    assert len(positions[drug_idx]) == 0
    assert len(weights[drug_idx]) == 0


def test_co_complex_reporters_weigh_one_for_both_genes_and_half_for_one(tmp_path):
    genes = ["A", "B", "C", "D", "R_BOTH", "R_A", "R_B", "R_C", "P_A"]
    selective = list(genes)
    fit = [f"F{i}" for i in range(20)]
    ge = pd.DataFrame(0.0, index=[*fit, "SL0", "SL1"], columns=genes)
    # Complex 1: {A, B, R_BOTH}; Complex 2: {A, R_A}; Complex 3: {B, R_B}.
    # Complex 4: {C, D, P_A} (P_A is a paralog of C so excluded -> no shared candidate);
    # Complex 5: {C, R_C} -> fallback to weight 0.5 for R_C.
    complexes = pd.DataFrame(
        {
            "complex_id": [1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5],
            "gene": [
                "A",
                "B",
                "R_BOTH",
                "A",
                "R_A",
                "B",
                "R_B",
                "C",
                "D",
                "P_A",
                "C",
                "R_C",
            ],
        }
    )
    paralogs = pd.DataFrame({"gene": ["C"], "paralog": ["P_A"], "identity": [80.0]})
    # Also test combination with Source 2 to confirm unscaled 1.0 vs 0.5 weights!
    # Give R_COESS_AB rho = 1.0 with B on S_A, and R_COESS_CD rho = 1.0 with D on S_C,
    # using orthogonal signals so D is not co-essential with B (and vice versa).
    rng = np.random.default_rng(11)
    sig_ab = rng.normal(size=len(fit))
    sig_cd = rng.normal(size=len(fit))
    sig_cd -= (np.dot(sig_cd, sig_ab) / np.dot(sig_ab, sig_ab)) * sig_ab
    genes.extend(["R_COESS_AB", "R_COESS_CD"])
    selective.extend(["R_COESS_AB", "R_COESS_CD"])
    ge["R_COESS_AB"] = 0.0
    ge["R_COESS_CD"] = 0.0
    ge.loc[fit, "B"] = sig_ab
    ge.loc[fit, "R_COESS_AB"] = sig_ab
    ge.loc[fit, "D"] = sig_cd
    ge.loc[fit, "R_COESS_CD"] = sig_cd

    rows = pd.DataFrame(
        {
            "split": ["train", "train"],
            "model_id": ["SL0", "SL0"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL0"],
            "gene_a": ["A", "C"],
            "gene_b": ["B", "D"],
            "label": [1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=selective,
        fit=fit,
        sl_train=["SL0"],
        sl_held=["SL1"],
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    loss.loc[fit[:16], "A"] = True
    loss.loc[fit[:16], "C"] = True

    positions, weights, _ = second_order.reporter_sets(ctx, keys, loss)
    ab_i = int(keys.index[keys["gene_a"] == "A"][0])
    cd_i = int(keys.index[keys["gene_a"] == "C"][0])

    # For (A, B): R_BOTH (shared, raw weight 1.0) excludes R_A and R_B;
    # R_COESS_AB has rho=1.0.
    # Normalized weights: R_BOTH = 1.0 / 2.0 = 0.5, R_COESS_AB = 1.0 / 2.0 = 0.5.
    ab_map = {genes[p]: float(w) for p, w in zip(positions[ab_i], weights[ab_i])}
    assert set(ab_map) == {"R_BOTH", "R_COESS_AB"}
    assert np.isclose(ab_map["R_BOTH"], 0.5)
    assert np.isclose(ab_map["R_COESS_AB"], 0.5)

    # For (C, D): P_A is excluded as paralog of C, so no candidate shares a complex
    # with both C and D -> R_C gets fallback raw weight 0.5; R_COESS_CD has rho=1.0.
    # Normalized weights: R_C = 0.5 / 1.5 = 1/3, R_COESS_CD = 1.0 / 1.5 = 2/3.
    cd_map = {genes[p]: float(w) for p, w in zip(positions[cd_i], weights[cd_i])}
    assert set(cd_map) == {"R_C", "R_COESS_CD"}
    assert np.isclose(cd_map["R_C"], 1.0 / 3.0)
    assert np.isclose(cd_map["R_COESS_CD"], 2.0 / 3.0)


def test_co_essential_reporters_read_the_loss_lines_of_the_other_gene_only(tmp_path):
    # 15 candidates C0..C14 + pair (A, B) + pair (X, Y) where |S_X| = 14 < 15.
    cands = [f"C{i}" for i in range(15)]
    genes = ["A", "B", "X", "Y", *cands]
    fit = [f"F{i}" for i in range(40)]
    sl_train, sl_held = ["SL0"], ["SL1"]

    rng = np.random.default_rng(123)
    ge = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(len(fit) + 2, len(genes))),
        index=[*fit, *sl_train, *sl_held],
        columns=genes,
    )
    # S_A = fit[0:20] (20 >= 15), S_B = fit[20:40] (20 >= 15).
    s_a, s_b = fit[:20], fit[20:40]
    base_b = np.linspace(-2.0, 2.0, 20)
    base_a = np.sin(np.linspace(0.0, 6.0, 20))
    orth = rng.normal(size=20)
    orth = orth - (np.dot(orth, base_b) / np.dot(base_b, base_b)) * base_b
    orth = orth / np.std(orth) * np.std(base_b)
    orth_a = rng.normal(size=20)
    orth_a = orth_a - (np.dot(orth_a, base_a) / np.dot(base_a, base_a)) * base_a
    orth_a = orth_a / np.std(orth_a) * np.std(base_a)

    ge.loc[s_a, "B"] = base_b
    ge.loc[s_b, "A"] = base_a

    # Plant exact correlations on S_A for C0..C11 (descending rho 0.95 to 0.29),
    # C12 with rho = 0.10 (< 0.20, dropped), C13 with rho = -0.90 (dropped).
    # On S_B, give C0 a LARGER rho (0.99) and C14 rho = 0.98 (from S_B only) so pooling
    # keeps 10 largest across both directions and C0 takes its larger rho (0.99).
    rhos_a = [0.95 - 0.06 * i for i in range(12)]  # 0.95 down to 0.29
    for i, target_rho in enumerate(rhos_a):
        ge.loc[s_a, f"C{i}"] = target_rho * base_b + np.sqrt(1 - target_rho**2) * orth
        ge.loc[s_b, f"C{i}"] = orth_a  # ~0 corr on S_B
    ge.loc[s_a, "C12"] = 0.10 * base_b + np.sqrt(1 - 0.10**2) * orth
    ge.loc[s_b, "C12"] = orth_a
    ge.loc[s_a, "C13"] = -0.90 * base_b + np.sqrt(1 - 0.90**2) * orth
    ge.loc[s_b, "C13"] = orth_a
    # Override C0 on S_B with rho = 0.99 and C14 on S_B with rho = 0.98.
    ge.loc[s_b, "C0"] = 0.99 * base_a + np.sqrt(1 - 0.99**2) * orth_a
    ge.loc[s_a, "C14"] = orth  # ~0 corr on S_A
    ge.loc[s_b, "C14"] = 0.98 * base_a + np.sqrt(1 - 0.98**2) * orth_a

    # For (X, Y), keep X and Y outside the selective universe so they cannot become
    # co-essential reporters of (A, B), and give |S_X| = 14 < 15 with perfect match.
    ge.loc[fit[:14], "Y"] = base_b[:14]
    ge.loc[fit[:14], "C14"] = base_b[:14]
    # Also plant a single NaN in ge to exercise the NaN-aware Pearson path.
    ge.loc[s_b[0], "C12"] = np.nan

    rows = pd.DataFrame(
        {
            "split": ["train", "val"],
            "model_id": ["SL0", "SL1"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL1"],
            "gene_a": ["A", "X"],
            "gene_b": ["B", "Y"],
            "label": [1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=["A", "B", *cands],
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    loss.loc[s_a, "A"] = True
    loss.loc[s_b, "B"] = True
    loss.loc[fit[:14], "X"] = True  # 14 < 15

    positions, weights, _ = second_order.reporter_sets(ctx, keys, loss)
    ab_i = int(keys.index[keys["gene_a"] == "A"][0])
    xy_i = int(keys.index[keys["gene_a"] == "X"][0])

    # |S_X| = 14 < 15 -> no co-essential reporter for (X, Y)
    assert len(positions[xy_i]) == 0

    # (A, B): at most 10 reporters; C12 (0.10 < 0.20) and C13 (-0.90) excluded;
    # top 10 pooled are C0 (0.99), C14 (0.98), C1..C8 (0.89..0.47).
    ab_map = {genes[p]: float(w) for p, w in zip(positions[ab_i], weights[ab_i])}
    assert len(ab_map) == 10
    assert "C12" not in ab_map and "C13" not in ab_map
    assert set(ab_map) == {"C0", "C14", *(f"C{i}" for i in range(1, 9))}
    # Verify C0 kept its larger rho (0.99 from S_B, not 0.95 from S_A, and not sum).
    assert ab_map["C0"] > ab_map["C14"]
    ratio_expected = 0.99 / 0.98
    assert np.isclose(ab_map["C0"] / ab_map["C14"], ratio_expected, atol=1e-3)

    # Changing a held-out or SL line's GeneEffect never changes a reporter set.
    ge2 = ge.copy()
    ge2.loc["SL0"] = 999.0
    ge2.loc["SL1"] = -999.0
    ctx2 = _make_reporter_context(
        tmp_path / "copy",
        genes=genes,
        selective=["A", "B", *cands],
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge2,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    pos2, w2, _ = second_order.reporter_sets(ctx2, keys, loss)
    for p1, p2, wt1, wt2 in zip(positions, pos2, weights, w2, strict=True):
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_allclose(wt1, wt2, atol=1e-12)


def test_the_reporter_weights_sum_to_one(tmp_path):
    genes = ["A", "B", "R1", "R2", "R3", "U", "V"]
    fit = [f"F{i}" for i in range(20)]
    sig = np.linspace(-1.0, 1.0, len(fit))
    ge = pd.DataFrame(0.0, index=[*fit, "SL0"], columns=genes)
    ge.loc[fit, "B"] = sig
    ge.loc[fit, "R1"] = sig  # in BOTH co-complex (1.0) and co-essential (1.0)
    ge.loc[fit, "R2"] = 0.6 * sig + 0.8 * np.cos(np.linspace(0, 10, len(fit)))
    complexes = pd.DataFrame(
        {"complex_id": [1, 1, 1, 1], "gene": ["A", "B", "R1", "R3"]}
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "train"],
            "model_id": ["SL0", "SL0"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL0"],
            "gene_a": ["A", "U"],
            "gene_b": ["B", "V"],
            "label": [1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=["SL0"],
        sl_held=[],
        gene_effect=ge,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=complexes,
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    loss.loc[fit, "A"] = True

    positions, weights, _ = second_order.reporter_sets(ctx, keys, loss)
    for pos, w in zip(positions, weights, strict=True):
        if len(pos) > 0:
            assert np.all(w > 0.0)
            assert np.isclose(w.sum(), 1.0, atol=1e-12)
        else:
            assert len(w) == 0

    # Also verify reporter_values re-normalizes weights when one reporter is NaN,
    # returns NaN when all reporters are NaN, and returns 0 when a pair has no reporter.
    ab_i = int(keys.index[keys["gene_a"] == "A"][0])
    uv_i = int(keys.index[keys["gene_a"] == "U"][0])
    row_vals = np.zeros(len(genes), dtype=np.float64)
    row_vals[genes.index("R1")] = np.nan
    row_vals[genes.index("R2")] = -2.0
    row_vals[genes.index("R3")] = -4.0
    vals = second_order.reporter_values((positions, weights), row_vals)
    assert vals.shape == (len(keys), 2)
    # Only R2 and R3 remain for (A, B)
    ab_map = {genes[p]: float(w) for p, w in zip(positions[ab_i], weights[ab_i])}
    w2, w3 = ab_map["R2"], ab_map["R3"]
    expected_mean = -(w2 * (-2.0) + w3 * (-4.0)) / (w2 + w3)
    assert np.isclose(vals[ab_i, 0], expected_mean, atol=1e-12)
    assert np.isclose(vals[ab_i, 1], 4.0, atol=1e-12)
    # Pair (U, V) has no reporter -> constant 0
    np.testing.assert_array_equal(vals[uv_i], [0.0, 0.0])

    # All reporters NaN -> NaN for (A, B), still 0 for (U, V)
    all_nan = np.full(len(genes), np.nan, dtype=np.float64)
    vals_nan = second_order.reporter_values((positions, weights), all_nan)
    assert np.isnan(vals_nan[ab_i]).all()
    np.testing.assert_array_equal(vals_nan[uv_i], [0.0, 0.0])


def test_the_measured_channel_is_zero_on_a_line_without_geneeffect(
    tmp_path, monkeypatch
):
    genes = ["A", "B", "R1", "R2"]
    fit = [f"F{i}" for i in range(16)]
    sl_train, sl_held = ["SL0"], ["SL_OK", "SL_NO_GE"]
    all_lines = [*fit, *sl_train, *sl_held]

    # Non-zero mean on fit lines for R1, R2 so raw 0 minus pair mean would NOT be 0!
    ge_lines = [*fit, "SL0", "SL_OK"]  # SL_NO_GE intentionally absent
    ge = pd.DataFrame(0.0, index=ge_lines, columns=genes)
    ge.loc[fit, "R1"] = np.linspace(-5.0, -1.0, len(fit))
    ge.loc[fit, "R2"] = np.linspace(-4.0, -2.0, len(fit))
    ge.loc["SL0", ["R1", "R2"]] = [-2.0, -3.0]
    ge.loc["SL_OK", ["R1", "R2"]] = [-6.0, -5.0]

    complexes = pd.DataFrame(
        {"complex_id": [1, 1, 1, 1], "gene": ["A", "B", "R1", "R2"]}
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "val", "test"],
            "model_id": ["SL0", "SL_OK", "SL_NO_GE"],
            "design": ["combinatorial", "combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic", "genetic"],
            "study_id": ["S0", "S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL_OK", "S0:SL_NO_GE"],
            "gene_a": ["A", "A", "A"],
            "gene_b": ["B", "B", "B"],
            "label": [1, 1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=complexes,
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    # Write residual parquets where fit lines have shifted non-zero residuals
    # (mean = -3.0 on fit lines so -sum w*r has mean +3.0 != 0).
    res_dir = Path(ctx.config["out"]) / "residuals"
    res_dir.mkdir(parents=True, exist_ok=True)
    meas = pd.DataFrame(0.0, index=all_lines, columns=genes, dtype=np.float64)
    meas.loc[fit, "R1"] = np.linspace(-4.0, -2.0, len(fit))
    meas.loc[fit, "R2"] = np.linspace(-3.5, -2.5, len(fit))
    meas.loc["SL0", ["R1", "R2"]] = [-1.0, -1.0]
    meas.loc["SL_OK", ["R1", "R2"]] = [-5.0, -5.0]
    meas.loc["SL_NO_GE"] = np.nan
    lin = meas.fillna(0.0)
    lin.loc["SL_NO_GE", ["R1", "R2"]] = [-2.0, -2.0]
    meas.astype(np.float32).to_parquet(res_dir / "measured.parquet")
    lin.astype(np.float32).to_parquet(res_dir / "linear.parquet")
    lin.astype(np.float32).to_parquet(res_dir / "stack.parquet")

    # Minimal wide_expression cache for the gate channel
    _write_gil_cache(
        Path(ctx.config["gene_in_line"]),
        "wide_expression",
        genes,
        {m: np.zeros((len(genes), 2), dtype=np.float16) for m in ctx.sl},
    )
    # Stub natural_loss to all-False so no DepMap CSVs are needed
    monkeypatch.setattr(
        second_order,
        "natural_loss",
        lambda c, gs: pd.DataFrame(False, index=c.fit, columns=list(gs), dtype=bool),
    )

    payload = second_order.reporters(ctx)
    assert set(payload["channels"]) == {
        "reporter_measured",
        "reporter_linear",
        "reporter_stack",
        "reporter_gate_linear",
    }

    chan_dir = Path(ctx.config["out"]) / "reporter_measured"
    values = np.load(chan_dir / "values.npy")
    report = json.loads((chan_dir / "report.json").read_text())
    cached_lines = json.loads((chan_dir / "lines.json").read_text())

    assert report["lines_without_value"] == ["SL_NO_GE"]
    no_ge_idx = cached_lines.index("SL_NO_GE")
    ok_idx = cached_lines.index("SL_OK")
    # Centred oracle value is identically 0 on SL_NO_GE, while non-zero on SL_OK
    assert np.all(values[no_ge_idx] == 0.0)
    assert np.all(values[ok_idx] != 0.0)
    # Confirm raw mean on fit lines was non-zero (+3.0): raw 0 minus mean would NOT be 0
    assert report["sd"][0] > 0.0
    assert not np.isclose((0.0 - 3.0) / report["sd"][0], 0.0)

    # End-to-end CLI dispatch for --steps reporters records the step and
    # read_pair_channel passes.
    split_path = _write_split(
        tmp_path / "split_rep.json",
        {"train": [*fit, *sl_train], "val": sl_held[:1], "test": sl_held[1:]},
    )
    monkeypatch.setattr(second_order, "load_config", lambda p: ctx.config)
    monkeypatch.setattr(second_order, "fit_context", lambda c: ctx)
    monkeypatch.setattr(
        second_order.embedding,
        "load_config",
        lambda p: {"split": str(split_path), "labels": "labels.parquet"},
    )
    assert second_order.main(["dummy.yaml", "--steps", "reporters"]) == 0
    manifest = json.loads((Path(ctx.config["out"]) / "manifest.json").read_text())
    assert "reporters" in manifest["steps"]
    loaded, _, missing = second_order.read_pair_channel(
        chan_dir, ctx.sl, rows, fit, split_path
    )
    assert missing == ["SL_NO_GE"]
    assert np.all(loaded[ctx.sl.index("SL_NO_GE")] == 0.0)


def test_the_gate_is_the_mean_scalar_where_no_other_paralog_is_active(tmp_path):
    genes = ["A", "B", "P1", "P2", "C", "D"]
    # (A, B) has two other paralogs P1, P2; (C, D) has no other paralog.
    paralogs = pd.DataFrame(
        {
            "gene": ["A", "A", "B"],
            "paralog": ["B", "P1", "P2"],
            "identity": [80.0, 70.0, 60.0],
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "train"],
            "model_id": ["SL0", "SL0"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL0"],
            "gene_a": ["A", "C"],
            "gene_b": ["B", "D"],
            "label": [1, 0],
        }
    )
    keys, _ = second_order.pair_keys(rows)
    ab_i = int(keys.index[keys["gene_a"] == "A"][0])
    cd_i = int(keys.index[keys["gene_a"] == "C"][0])

    gil = tmp_path / "gil"
    # wide_expression: col 0 = expr, col 1 = silenced flag (1 = silenced, 0 = active).
    # L_ALL_SILENCED: P1 silenced (1), P2 silenced (1) -> active = 0 -> gate = x_mean
    arr_sil = np.array(
        [[1.0, 0.0], [1.0, 0.0], [0.1, 1.0], [0.1, 1.0], [1.0, 0.0], [1.0, 0.0]],
        dtype=np.float16,
    )
    # L_HALF_ACTIVE: P1 active (0), P2 silenced (1) -> active = 0.5, gate = 0.5*x_mean
    arr_half = np.array(
        [[1.0, 0.0], [1.0, 0.0], [2.0, 0.0], [0.1, 1.0], [1.0, 0.0], [1.0, 0.0]],
        dtype=np.float16,
    )
    # L_ALL_ACTIVE: P1 active (0), P2 active (0) -> active = 1.0 -> gate = 0.0
    arr_act = np.array(
        [[1.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        dtype=np.float16,
    )
    # L_MISSING_PARALOGS: P1, P2 NaN -> no held paralog -> active = 0, gate = x_mean
    arr_nan = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [1.0, 0.0],
            [1.0, 0.0],
        ],
        dtype=np.float16,
    )
    _write_gil_cache(
        gil,
        "wide_expression",
        genes,
        {
            "L_ALL_SILENCED": arr_sil,
            "L_HALF_ACTIVE": arr_half,
            "L_ALL_ACTIVE": arr_act,
            "L_MISSING_PARALOGS": arr_nan,
        },
    )
    from src.linear_model.reference import Reference

    ref = Reference(
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
        progeny=pd.DataFrame({"pathway": [], "gene": [], "weight": []}),
        drivers=pd.DataFrame(),
        msi=pd.Series(dtype=float),
    )
    raw_linear = np.array([[2.5, 4.0], [1.2, 3.0]], dtype=np.float64)

    g_sil = second_order.gate_values(
        raw_linear, keys, "L_ALL_SILENCED", gene_in_line=gil, reference=ref
    )
    g_half = second_order.gate_values(
        raw_linear, keys, "L_HALF_ACTIVE", gene_in_line=gil, reference=ref
    )
    g_act = second_order.gate_values(
        raw_linear, keys, "L_ALL_ACTIVE", gene_in_line=gil, reference=ref
    )
    g_nan = second_order.gate_values(
        raw_linear, keys, "L_MISSING_PARALOGS", gene_in_line=gil, reference=ref
    )

    assert g_sil.shape == (len(keys), 1)
    assert np.isclose(g_sil[ab_i, 0], raw_linear[ab_i, 0])
    assert np.isclose(g_sil[cd_i, 0], raw_linear[cd_i, 0])
    assert np.isclose(g_half[ab_i, 0], 0.5 * raw_linear[ab_i, 0])
    assert np.isclose(g_half[cd_i, 0], raw_linear[cd_i, 0])
    assert np.isclose(g_act[ab_i, 0], 0.0)
    assert np.isclose(g_act[cd_i, 0], raw_linear[cd_i, 0])
    assert np.isclose(g_nan[ab_i, 0], raw_linear[ab_i, 0])


# ---------------------------------------------------------------------------
# Task 8: coverage telemetry, DNA partner loss, Hallmark membership
# ---------------------------------------------------------------------------


def test_a_line_without_dna_reads_the_silenced_flag_alone_and_no_column_marks_it(
    tmp_path,
):
    from src.linear_model.reference import Reference

    genes = ["A", "B", "P1", "P2", "C", "D"]
    paralogs = pd.DataFrame(
        {
            "gene": ["A", "A", "B"],
            "paralog": ["B", "P1", "P2"],
            "identity": [80.0, 70.0, 60.0],
        }
    )
    rows = pd.DataFrame(
        {
            "design": ["combinatorial", "combinatorial", "anchor"],
            "gene_a": ["A", "C", "drug:x"],
            "gene_b": ["B", "D", "B"],
        }
    )
    keys, _ = second_order.pair_keys(rows)
    ab_i = int(keys.index[keys["gene_a"] == "A"][0])
    cd_i = int(keys.index[keys["gene_a"] == "C"][0])
    drug_i = int(keys.index[keys["gene_a"] == "drug:x"][0])

    gil = tmp_path / "gil"
    # wide_expression: P1 silenced (1), P2 NOT silenced (0)
    wide = np.array(
        [[2.0, 0.0], [2.0, 0.0], [0.1, 1.0], [2.5, 0.0], [2.0, 0.0], [2.0, 0.0]],
        dtype=np.float16,
    )
    _write_gil_cache(
        gil,
        "wide_expression",
        genes,
        {"L_DNA": wide, "L_NODNA_NAN": wide, "L_NODNA_ABSENT": wide},
    )
    # depmap_mutation: reversed gene order verifies each cache reads its own genes.json.
    # L_DNA mutates P2 (col 0 = 1); L_NODNA_NAN is all-NaN; L_NODNA_ABSENT has no file.
    mut_genes = list(reversed(genes))
    mut_dna = np.zeros((len(mut_genes), 2), dtype=np.float16)
    mut_dna[mut_genes.index("P2"), 0] = 1.0
    _write_gil_cache(
        gil,
        "depmap_mutation",
        mut_genes,
        {
            "L_DNA": mut_dna,
            "L_NODNA_NAN": np.full((len(mut_genes), 2), np.nan, dtype=np.float16),
        },
    )
    # depmap_copy_number: L_DNA has no deep loss; L_CN_ONLY has deep loss on P2;
    # L_NODNA_NAN is all-NaN.
    cn_p2 = np.zeros((len(genes), 2), dtype=np.float16)
    cn_p2[genes.index("P2"), 1] = 1.0
    _write_gil_cache(
        gil,
        "wide_expression",
        genes,
        {"L_DNA": wide, "L_CN_ONLY": wide, "L_NODNA_NAN": wide, "L_NODNA_ABSENT": wide},
    )
    _write_gil_cache(
        gil,
        "depmap_copy_number",
        genes,
        {
            "L_DNA": np.zeros((len(genes), 2), dtype=np.float16),
            "L_CN_ONLY": cn_p2,
            "L_NODNA_NAN": np.full((len(genes), 2), np.nan, dtype=np.float16),
        },
    )
    ref = Reference(
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
        progeny=pd.DataFrame({"pathway": [], "gene": [], "weight": []}),
        drivers=pd.DataFrame(),
        msi=pd.Series(dtype=float),
    )

    # Line WITH DNA: P1 silenced + P2 mutated -> [1.0, 1.0] vs RNA-only [0.5, 0.0]
    dna_on = second_order.partner_loss(
        keys, "L_DNA", True, gene_in_line=gil, reference=ref, valid_genes=set(genes)
    )
    rna_only = second_order.partner_loss(
        keys, "L_DNA", False, gene_in_line=gil, reference=ref, valid_genes=set(genes)
    )
    assert dna_on.shape == (len(keys), 2)
    assert rna_only.shape == (len(keys), 2)
    np.testing.assert_allclose(dna_on[ab_i], [1.0, 1.0])
    np.testing.assert_allclose(rna_only[ab_i], [0.5, 0.0])
    # Line with deep CN loss on P2 (and no mutation file): also [1.0, 1.0]
    cn_on = second_order.partner_loss(
        keys, "L_CN_ONLY", True, gene_in_line=gil, reference=ref, valid_genes=set(genes)
    )
    np.testing.assert_allclose(cn_on[ab_i], [1.0, 1.0])
    # Pair (C, D) with no other paralog and drug anchor -> [0.0, 0.0]
    np.testing.assert_array_equal(dna_on[cd_i], [0.0, 0.0])
    np.testing.assert_array_equal(dna_on[drug_i], [0.0, 0.0])

    # Line WITHOUT DNA (all-NaN or absent DNA files): reads silenced flag alone,
    # equals with_dna=False exactly, and output width stays 2 (no presence column).
    for line_id in ("L_NODNA_NAN", "L_NODNA_ABSENT"):
        val_dna = second_order.partner_loss(
            keys, line_id, True, gene_in_line=gil, reference=ref, valid_genes=set(genes)
        )
        val_rna = second_order.partner_loss(
            keys,
            line_id,
            False,
            gene_in_line=gil,
            reference=ref,
            valid_genes=set(genes),
        )
        assert val_dna.shape == (len(keys), 2)
        np.testing.assert_array_equal(val_dna, val_rna)
        np.testing.assert_allclose(val_dna[ab_i], [0.5, 0.0])


def test_the_coverage_has_its_four_items_for_all_and_for_flipping_pairs(
    tmp_path, monkeypatch
):
    # 24 fit lines across 4 lineages (6 each): F0..F21 bulk, F22..F23 bridged only.
    fit = [f"F{i}" for i in range(24)]
    sl_train = ["SL0", "SL1"]
    sl_held = ["SL_VAL"]
    all_lines = [*fit, *sl_train, *sl_held]
    lineage_cycle = ["Lung", "Breast", "Skin", "Blood"]
    lineages = {m: lineage_cycle[i % 4] for i, m in enumerate(fit)}
    for m in [*sl_train, *sl_held]:
        lineages[m] = "Lung"

    genes = ["A", "B", "C", "D", "E", "F", "P1", "R1", "R2", "R3"]
    rng = np.random.default_rng(77)
    ge = pd.DataFrame(
        rng.normal(-0.5, 0.4, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    # Pair 0 (A, B) combinatorial — FLIPPING in training (SL0 label=1, SL1 label=0):
    #   - 3 co-complex reporters (R1, R2, R3) -> >=1 and >=3
    #   - A lost in 20 fit lines across 4 lineages -> >=10 AND >=20 in >=3 lineages
    #   - P1 is paralog of A: active in wide_expression, mutated in SL0
    #     (DNA differs on SL0 row)
    #   - Both A and B in HALLMARK_1 -> hallmark_both True
    # Pair 1 (C, D) combinatorial — NOT flipping (0 in SL0 and SL1, flips in val only):
    #   - 1 co-complex reporter (R1) -> >=1, NOT >=3
    #   - C lost in 12 fit lines across 2 lineages -> >=10, NOT (>=20 in >=3 lineages)
    #   - No paralog -> DNA does not differ
    #   - Only D in HALLMARK_1 (C not in HALLMARK_1) -> hallmark_both False
    # Pair 2 (E, F) anchor — NOT flipping (single class / non-flipping):
    #   - 0 reporters
    #   - Anchor E has 0 loss lines (F has 22, ignored for anchor) -> NOT counted
    #   - Both E and F in HALLMARK_2 -> hallmark_both True
    paralogs = pd.DataFrame({"gene": ["A"], "paralog": ["P1"], "identity": [75.0]})
    complexes = pd.DataFrame(
        {
            "complex_id": [1, 1, 1, 1, 1, 2, 2],
            "gene": ["A", "B", "R1", "R2", "R3", "C", "R1"],
        }
    )
    hallmark = pd.DataFrame(
        {
            "gene_set": [
                "HALLMARK_1",
                "HALLMARK_1",
                "HALLMARK_1",
                "HALLMARK_2",
                "HALLMARK_2",
            ],
            "gene": ["A", "B", "D", "E", "F"],
        }
    )
    # Each training screen (list_id) needs both classes to enter training_rows.
    rows = pd.DataFrame(
        {
            "split": [
                "train",
                "train",
                "train",
                "train",
                "train",
                "train",
                "val",
                "val",
            ],
            "model_id": ["SL0", "SL0", "SL0", "SL1", "SL1", "SL1", "SL_VAL", "SL_VAL"],
            "design": [
                "combinatorial",
                "combinatorial",
                "anchor",
                "combinatorial",
                "combinatorial",
                "anchor",
                "combinatorial",
                "combinatorial",
            ],
            "condition": ["genetic"] * 8,
            "study_id": ["S0"] * 8,
            "list_id": [
                "S0:SL0:c",
                "S0:SL0:c",
                "S0:SL0:a",
                "S0:SL1:c",
                "S0:SL1:c",
                "S0:SL1:a",
                "S0:VAL:c",
                "S0:VAL:c",
            ],
            "gene_a": ["A", "C", "E", "B", "C", "E", "C", "A"],
            "gene_b": ["B", "D", "F", "A", "D", "F", "D", "B"],
            # SL0: (A,B)=1, (C,D)=0; SL1: (B,A)=0, (C,D)=0 (extra_rows adds label=1
            # to S0:SL1:c below so both screens enter training_rows).
            "label": [1, 0, 1, 0, 0, 0, 1, 0],
        }
    )
    # Add a 4th pair (B, C) with label=1 in both SL0 and SL1 (non-flipping) so both
    # training screens hold both classes.
    extra_rows = pd.DataFrame(
        {
            "split": ["train", "train"],
            "model_id": ["SL0", "SL1"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0:c", "S0:SL1:c"],
            "gene_a": ["B", "B"],
            "gene_b": ["C", "C"],
            "label": [1, 1],
        }
    )
    rows = pd.concat([rows, extra_rows], ignore_index=True)

    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        hallmark=hallmark,
        lineages=lineages,
    )

    # Check flipping_keys directly: ONLY (A, B) flips in training rows!
    # (C, D) has 0 in SL0 and SL1 and 1 in SL_VAL -> held-out MUST NOT make it flipping.
    keys, _ = second_order.pair_keys(rows)
    flips = second_order.flipping_keys(rows, keys)
    ab_i = int(keys.index[(keys["gene_a"] == "A") & (keys["gene_b"] == "B")][0])
    assert bool(flips[ab_i]) is True
    assert int(flips.sum()) == 1

    # Check hallmark_membership directly
    hm = second_order.hallmark_membership(keys, ctx.base.reference)
    assert hm.dtype == np.dtype(bool)
    assert hm.shape == (len(keys), 2)
    cd_i = int(keys.index[(keys["gene_a"] == "C") & (keys["gene_b"] == "D")][0])
    ef_i = int(keys.index[(keys["gene_a"] == "E") & (keys["gene_b"] == "F")][0])
    assert list(hm[ab_i]) == [True, False]
    assert list(hm[cd_i]) == [False, False]  # C only, not D
    assert list(hm[ef_i]) == [False, True]

    # Write DepMap CSVs for natural_loss:
    # - A has damaging mutation in 20 fit lines (all 4 lineages)
    # - C has damaging mutation in 12 fit lines across 2 lineages (i % 4 in {0, 1})
    # - F has damaging mutation in 22 fit lines (ignored for anchor (E, F))
    # - Bulk expression omits F22, F23 so bridged floor count = 2.
    cols = [f"{g} ({i + 1})" for i, g in enumerate(genes)]
    mut_vals = np.zeros((len(fit), len(genes)), dtype=np.float32)
    mut_vals[:20, genes.index("A")] = 1.0
    c_lines = [i for i in range(24) if (i % 4) in (0, 1)]  # 12 lines, 2 lineages
    mut_vals[c_lines, genes.index("C")] = 1.0
    mut_vals[:22, genes.index("F")] = 1.0
    mut_df = pd.DataFrame(mut_vals, columns=cols)
    mut_df.insert(0, "IsDefaultEntryForMC", "Yes")
    mut_df.insert(0, "IsDefaultEntryForModel", "Yes")
    mut_df.insert(0, "ModelID", fit)
    mut_df.insert(0, "ModelConditionID", [f"MC-{i}" for i in range(len(fit))])
    mut_df.insert(0, "SequencingID", [f"SEQ-{i}" for i in range(len(fit))])
    dam_path = tmp_path / "dam.csv"
    mut_df.to_csv(dam_path, index=False)

    cn_df = pd.DataFrame(
        np.ones((len(fit), len(genes)), dtype=np.float32), index=fit, columns=cols
    )
    cn_path = tmp_path / "cn.csv"
    cn_df.to_csv(cn_path)

    bulk_fit = fit[:22]  # F22, F23 omitted -> bridged fallback for 2 fit lines
    bulk_df = pd.DataFrame(
        np.full((len(bulk_fit), len(genes)), 3.0), index=bulk_fit, columns=cols
    )
    bulk_path = tmp_path / "bulk.csv"
    bulk_df.to_csv(bulk_path)

    ctx.config["depmap"]["damaging"] = str(dam_path)
    ctx.config["depmap"]["copy_number"] = str(cn_path)
    ctx.config["bulk_expression"] = str(bulk_path)

    # Provide a stub bridged_rows returning high expression (3.0) for F22 and F23
    bridged_df = pd.DataFrame(3.0, index=["F22", "F23"], columns=genes)
    monkeypatch.setattr(second_order, "bridged_rows", lambda base: ({}, bridged_df, {}))
    # Prevent accidental co-essential noise in reporter count assertion
    ctx.config["reporters"]["min_rho"] = 0.999

    # Write gene_in_line caches: P1 active in wide_expression; mutated ONLY in SL0
    gil = Path(ctx.config["gene_in_line"])
    wide_arr = np.column_stack([np.full(len(genes), 2.0), np.zeros(len(genes))])
    _write_gil_cache(gil, "wide_expression", genes, {m: wide_arr for m in ctx.sl})
    mut_sl0 = np.zeros((len(genes), 2), dtype=np.float16)
    mut_sl0[genes.index("P1"), 0] = 1.0
    mut_zero = np.zeros((len(genes), 2), dtype=np.float16)
    _write_gil_cache(
        gil,
        "depmap_mutation",
        genes,
        {"SL0": mut_sl0, "SL1": mut_zero, "SL_VAL": np.full((len(genes), 2), np.nan)},
    )
    _write_gil_cache(
        gil,
        "depmap_copy_number",
        genes,
        {"SL0": mut_zero, "SL1": mut_zero, "SL_VAL": np.full((len(genes), 2), np.nan)},
    )

    cov = second_order.coverage(ctx)
    cov_path = Path(ctx.config["out"]) / "coverage.json"
    assert cov_path.is_file()
    assert json.loads(cov_path.read_text()) == cov

    # Verify bridged floor count
    assert cov["fit_lines"] == 24
    assert cov["fit_lines_bridged_expression_floor"] == 2

    # 4 unique keys total: (A,B), (B,C), (C,D), (E,F); 1 flipping key: (A,B)
    assert cov["pairs"] == {"all": 4, "flipping": 1}
    assert cov["rows"] == {
        "all": 10,
        "flipping": 3,
    }  # (A,B) appears in SL0, SL1, SL_VAL

    # Item 1: reporters (>=1 and >=3, by source)
    # (A,B): 3 co-complex (R1,R2,R3); (B,C): 1 co-complex (R1 shared between C1 & C2);
    # (C,D): 1 co-complex (R1 via C); (E,F): 0
    rep_all = cov["reporters"]["all"]
    rep_flip = cov["reporters"]["flipping"]
    assert rep_all["total"]["ge_1"] == 3
    assert rep_all["total"]["ge_3"] == 1
    assert rep_all["cocomplex"]["ge_1"] == 3
    assert rep_all["cocomplex"]["ge_3"] == 1
    assert rep_all["coessential"]["ge_1"] == 0
    assert rep_flip["total"]["ge_1"] == 1
    assert rep_flip["total"]["ge_3"] == 1
    assert rep_flip["cocomplex"]["ge_3"] == 1

    # Item 2: natural_loss (>=10; >=20 in >=3 lineages)
    # (A,B): A has 20 in 4 lineages -> both True
    # (B,C): C has 12 in 2 lineages -> >=10 True, >=20 in >=3 False
    # (C,D): C has 12 in 2 lineages -> >=10 True, >=20 in >=3 False
    # (E,F) anchor: anchor E has 0 -> both False
    nl_all = cov["natural_loss"]["all"]
    nl_flip = cov["natural_loss"]["flipping"]
    assert nl_all["ge_min_lines"] == 3
    assert nl_all["ge_multi_lineage"] == 1
    assert nl_flip["ge_min_lines"] == 1
    assert nl_flip["ge_multi_lineage"] == 1

    # Item 3: dna_partner_loss_differs (benchmark rows and share)
    # Only (A, B) in SL0 has P1 mutated -> 1 of 10 total rows, 1 of 3 flipping rows
    dna_all = cov["dna_partner_loss_differs"]["all"]
    dna_flip = cov["dna_partner_loss_differs"]["flipping"]
    assert dna_all["rows"] == 10
    assert dna_all["differs"] == 1
    assert np.isclose(dna_all["share"], 0.1)
    assert dna_flip["rows"] == 3
    assert dna_flip["differs"] == 1
    assert np.isclose(dna_flip["share"], 1.0 / 3.0)

    # Item 4: hallmark_both (pairs and share)
    # (A,B) in HALLMARK_1, (E,F) in HALLMARK_2 -> 2 of 4 all pairs, 1 of 1 flipping pair
    hm_all = cov["hallmark_both"]["all"]
    hm_flip = cov["hallmark_both"]["flipping"]
    assert hm_all["pairs"] == 4
    assert hm_all["covered"] == 2
    assert np.isclose(hm_all["share"], 0.5)
    assert hm_flip["pairs"] == 1
    assert hm_flip["covered"] == 1
    assert np.isclose(hm_flip["share"], 1.0)

    # End-to-end CLI dispatch for --steps coverage records the step in manifest.json
    split_path = _write_split(
        tmp_path / "split_cov.json",
        {"train": [*fit, *sl_train], "val": sl_held, "test": []},
    )
    monkeypatch.setattr(second_order, "load_config", lambda p: ctx.config)
    monkeypatch.setattr(second_order, "fit_context", lambda c: ctx)
    monkeypatch.setattr(
        second_order.embedding,
        "load_config",
        lambda p: {"split": str(split_path), "labels": "labels.parquet"},
    )
    assert second_order.main(["dummy.yaml", "--steps", "coverage"]) == 0
    manifest = json.loads((Path(ctx.config["out"]) / "manifest.json").read_text())
    assert "coverage" in manifest["steps"]
    assert manifest["steps"]["coverage"]["fit_lines_bridged_expression_floor"] == 2


# ---------------------------------------------------------------------------
# Wave 2: hallmark_both and dna_partner_loss channel steps
# ---------------------------------------------------------------------------


def _scale_expression_like_load_data(raw: pd.DataFrame, fit: list[str]) -> pd.DataFrame:
    """Apply the positive affine column scaling of ``embedding.load_data``."""
    centre = raw.loc[fit].mean(axis=0)
    scale = raw.loc[fit].std(axis=0)
    return (raw - centre) / scale.where(scale > 0.0, 1.0)


def test_a_hallmark_pair_with_one_gene_in_a_set_is_zero(tmp_path, monkeypatch):
    genes = ["A", "B", "C", "D"]
    fit = ["F0", "F1", "F2", "F3"]
    sl_train, sl_held = ["SL0"], ["SL1"]
    all_lines = [*fit, *sl_train, *sl_held]

    rng = np.random.default_rng(101)
    bridged = pd.DataFrame(
        rng.normal(2.0, 1.0, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    scaled_expr = _scale_expression_like_load_data(bridged, fit)
    ge = pd.DataFrame(0.0, index=all_lines, columns=genes)
    # Set H1 contains A and B (both genes of (A, B)) plus C (only one gene of (C, D)).
    hallmark = pd.DataFrame({"gene_set": ["H1", "H1", "H1"], "gene": ["A", "B", "C"]})
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "val", "val"],
            "model_id": ["SL0", "SL0", "SL1", "SL1"],
            "design": ["combinatorial"] * 4,
            "condition": ["genetic"] * 4,
            "study_id": ["S0"] * 4,
            "list_id": ["S0:SL0", "S0:SL0", "S0:SL1", "S0:SL1"],
            "gene_a": ["A", "C", "A", "C"],
            "gene_b": ["B", "D", "B", "D"],
            "label": [1, 0, 1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=hallmark,
        expression=scaled_expr,
    )
    monkeypatch.setattr(second_order, "bridged_rows", lambda base: ({}, bridged, {}))

    payload = second_order.hallmark(ctx)
    keys, _ = second_order.pair_keys(rows)
    ab_i = int(keys.index[(keys["gene_a"] == "A") & (keys["gene_b"] == "B")][0])
    cd_i = int(keys.index[(keys["gene_a"] == "C") & (keys["gene_b"] == "D")][0])

    chan_dir = Path(ctx.config["out"]) / "hallmark_both"
    values = np.load(chan_dir / "values.npy")
    report = json.loads((chan_dir / "report.json").read_text())

    assert values.shape == (len(ctx.sl), len(keys), 1)
    assert np.all(values[:, cd_i, :] == 0.0)
    assert np.any(values[:, ab_i, :] != 0.0)
    assert report["constant_pairs"] == 1
    assert report["pairs_with_a_shared_set"] == 1
    assert report["sets"] == 1
    assert report["sets_without_activity"] == []
    assert report["columns"] == ["mean_activity"]
    assert report["centring"] == "fit"
    assert report["width"] == 1
    assert report["lines_without_value"] == []
    assert payload["pairs"] == len(keys)
    assert payload["channels"]["hallmark_both"] == report


def test_hallmark_activity_is_scaled_on_the_fit_lines(tmp_path, monkeypatch):
    genes = ["A", "B", "C", "CONST"]
    fit = ["F0", "F1", "F2", "F3", "F4"]
    sl_train, sl_held = ["SL0"], ["SL1"]
    all_lines = [*fit, *sl_train, *sl_held]

    rng = np.random.default_rng(202)
    bridged = pd.DataFrame(
        rng.normal(1.5, 0.8, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    # CONST is constant across all fit lines (varying only on SL1) -> SD 0 on fit.
    bridged.loc[fit, "CONST"] = 2.0
    bridged.loc["SL0", "CONST"] = 2.0
    bridged.loc["SL1", "CONST"] = 5.0
    scaled_expr = _scale_expression_like_load_data(bridged, fit)
    ge = pd.DataFrame(0.0, index=all_lines, columns=genes)

    # H_ACT: active set {A, B}; H_CONST: only CONST (SD 0 on fit -> no activity);
    # H_MISSING: only genes outside expression columns -> no activity.
    hallmark = pd.DataFrame(
        {
            "gene_set": ["H_MISSING", "H_MISSING", "H_ACT", "H_ACT", "H_CONST"],
            "gene": ["NOT_EXPR_1", "NOT_EXPR_2", "A", "B", "CONST"],
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "val"],
            "model_id": ["SL0", "SL0", "SL1"],
            "design": ["combinatorial"] * 3,
            "condition": ["genetic"] * 3,
            "study_id": ["S0"] * 3,
            "list_id": ["S0:SL0", "S0:SL0", "S0:SL1"],
            "gene_a": ["A", "NOT_EXPR_1", "A"],
            "gene_b": ["B", "NOT_EXPR_2", "B"],
            "label": [1, 0, 1],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=hallmark,
        expression=scaled_expr,
    )
    monkeypatch.setattr(second_order, "bridged_rows", lambda base: ({}, bridged, {}))

    act = second_order.hallmark_activity(ctx)
    assert list(act.index) == all_lines
    assert list(act.columns) == ["H_ACT", "H_CONST", "H_MISSING"]

    # H_ACT is scaled to mean 0 and SD 1 (ddof=0) on fit lines only.
    fit_vals = act.loc[fit, "H_ACT"].to_numpy(dtype=np.float64)
    assert np.isclose(fit_vals.mean(), 0.0, atol=1e-6)
    assert np.isclose(fit_vals.std(ddof=0), 1.0, atol=1e-6)
    # Sets without expression genes or with SD 0 on fit lines are all NaN.
    assert act["H_MISSING"].isna().all()
    assert act["H_CONST"].isna().all()

    # Perturbing SL / held-out expression must not change any fit line's activity.
    bridged2 = bridged.copy()
    bridged2.loc["SL0", ["A", "B"]] = 100.0
    bridged2.loc["SL1", ["A", "B"]] = -100.0
    scaled_expr2 = _scale_expression_like_load_data(bridged2, fit)
    ctx2 = _make_reporter_context(
        tmp_path / "perturbed",
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=hallmark,
        expression=scaled_expr2,
    )
    monkeypatch.setattr(second_order, "bridged_rows", lambda base: ({}, bridged2, {}))
    act2 = second_order.hallmark_activity(ctx2)
    np.testing.assert_allclose(
        act.loc[fit, "H_ACT"].to_numpy(),
        act2.loc[fit, "H_ACT"].to_numpy(),
        atol=1e-6,
    )

    # A pair whose only shared set has no activity leaves membership -> 0, not NaN.
    monkeypatch.setattr(second_order, "bridged_rows", lambda base: ({}, bridged, {}))
    payload = second_order.hallmark(ctx)
    chan_meta = payload["channels"]["hallmark_both"]
    assert chan_meta["sets"] == 1
    assert chan_meta["sets_without_activity"] == ["H_CONST", "H_MISSING"]
    assert chan_meta["pairs_with_a_shared_set"] == 1
    assert chan_meta["constant_pairs"] == 1
    keys, _ = second_order.pair_keys(rows)
    miss_i = int(keys.index[keys["gene_a"] == "NOT_EXPR_1"][0])
    values = np.load(Path(ctx.config["out"]) / "hallmark_both" / "values.npy")
    assert np.isfinite(values).all()
    assert np.all(values[:, miss_i, :] == 0.0)


def test_the_hallmark_value_is_the_mean_activity_of_the_sets_of_both_genes(
    tmp_path, monkeypatch
):
    genes = ["A", "B", "C", "D", "E"]
    fit = ["F0", "F1", "F2", "F3", "F4"]
    sl_train, sl_held = ["SL0"], ["SL1"]
    all_lines = [*fit, *sl_train, *sl_held]

    rng = np.random.default_rng(303)
    bridged = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    scaled_expr = _scale_expression_like_load_data(bridged, fit)
    ge = pd.DataFrame(0.0, index=all_lines, columns=genes)

    # (A, B) is in BOTH H1 and H2; H_EMPTY has no expression gene (inactive);
    # (C, D) is in H2 only; (A, E) has no shared set (E not in any set).
    hallmark = pd.DataFrame(
        {
            "gene_set": ["H1", "H1", "H2", "H2", "H2", "H2", "H_EMPTY", "H_EMPTY"],
            "gene": ["A", "B", "A", "B", "C", "D", "Z1", "Z2"],
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "val", "val"],
            "model_id": ["SL0", "SL0", "SL1", "SL1"],
            "design": ["combinatorial"] * 4,
            "condition": ["genetic"] * 4,
            "study_id": ["S0"] * 4,
            "list_id": ["S0:SL0", "S0:SL0", "S0:SL1", "S0:SL1"],
            "gene_a": ["A", "C", "B", "A"],
            "gene_b": ["B", "D", "A", "E"],
            "label": [1, 0, 1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=hallmark,
        expression=scaled_expr,
    )
    monkeypatch.setattr(second_order, "bridged_rows", lambda base: ({}, bridged, {}))

    # Expected centred values: (p_1 + p_2) / 2 for (A, B), p_2 for (C, D), 0 for (A, E)
    act = second_order.hallmark_activity(ctx)
    keys, _ = second_order.pair_keys(rows)
    ab_i = int(keys.index[(keys["gene_a"] == "A") & (keys["gene_b"] == "B")][0])
    cd_i = int(keys.index[(keys["gene_a"] == "C") & (keys["gene_b"] == "D")][0])
    ae_i = int(keys.index[(keys["gene_a"] == "A") & (keys["gene_b"] == "E")][0])

    def expected_raw(line: str) -> np.ndarray:
        out = np.zeros((len(keys), 1), dtype=np.float64)
        out[ab_i, 0] = 0.5 * (act.loc[line, "H1"] + act.loc[line, "H2"])
        out[cd_i, 0] = act.loc[line, "H2"]
        out[ae_i, 0] = 0.0
        return out

    expected_vals, expected_report = second_order.centred_channel(
        expected_raw, fit, ctx.sl
    )

    # End-to-end CLI dispatch through second_order.main records hallmark in manifest
    split_path = _write_split(
        tmp_path / "split_hm.json",
        {"train": [*fit, *sl_train], "val": sl_held, "test": []},
    )
    monkeypatch.setattr(second_order, "load_config", lambda p: ctx.config)
    monkeypatch.setattr(second_order, "fit_context", lambda c: ctx)
    monkeypatch.setattr(
        second_order.embedding,
        "load_config",
        lambda p: {"split": str(split_path), "labels": "labels.parquet"},
    )
    assert second_order.main(["dummy.yaml", "--steps", "hallmark"]) == 0

    manifest = json.loads((Path(ctx.config["out"]) / "manifest.json").read_text())
    assert "hallmark" in manifest["steps"]
    assert manifest["steps"]["hallmark"]["channels"]["hallmark_both"]["sets"] == 2
    assert manifest["steps"]["hallmark"]["channels"]["hallmark_both"][
        "sets_without_activity"
    ] == ["H_EMPTY"]

    chan_dir = Path(ctx.config["out"]) / "hallmark_both"
    loaded, row_pos, missing = second_order.read_pair_channel(
        chan_dir, ctx.sl, rows, fit, split_path
    )
    assert missing == []
    assert row_pos[0] == row_pos[2] == ab_i
    np.testing.assert_allclose(
        loaded.astype(np.float64),
        expected_vals.astype(np.float64),
        rtol=1e-3,
        atol=1e-3,
    )
    report = json.loads((chan_dir / "report.json").read_text())
    np.testing.assert_allclose(report["sd"], expected_report["sd"], rtol=1e-12)
    assert report["constant_pairs"] == 1
    assert report["pairs_with_a_shared_set"] == 2

    # Column-order check refuses a permuted bridged frame and a wrong column count.
    permuted = bridged[list(reversed(genes))]
    monkeypatch.setattr(second_order, "bridged_rows", lambda base: ({}, permuted, {}))
    with pytest.raises(ValueError):
        second_order.expression_frame(ctx)

    truncated = bridged[genes[:-1]]
    monkeypatch.setattr(second_order, "bridged_rows", lambda base: ({}, truncated, {}))
    with pytest.raises(ValueError):
        second_order.expression_frame(ctx)


def test_a_paralog_counts_as_lost_by_a_damaging_call_a_deep_loss_or_silencing(
    tmp_path, monkeypatch
):
    genes = ["A", "B", "P1", "P2", "P3"]
    fit = ["F0", "F1"]
    sl_train = ["SL_NONE", "SL_MUT", "SL_CN", "SL_SIL"]
    sl_held = ["SL_NODNA", "SL_ALL"]
    all_lines = [*fit, *sl_train, *sl_held]

    paralogs = pd.DataFrame(
        {
            "gene": ["A", "A", "B"],
            "paralog": ["P1", "P2", "P3"],
            "identity": [75.0, 70.0, 65.0],
        }
    )
    ge = pd.DataFrame(0.0, index=all_lines, columns=genes)
    rows = pd.DataFrame(
        {
            "split": ["train"] * len(sl_train) + ["val", "test"],
            "model_id": [*sl_train, *sl_held],
            "design": ["combinatorial"] * (len(sl_train) + len(sl_held)),
            "condition": ["genetic"] * (len(sl_train) + len(sl_held)),
            "study_id": ["S0"] * (len(sl_train) + len(sl_held)),
            "list_id": [f"S0:{m}" for m in [*sl_train, *sl_held]],
            "gene_a": ["A"] * (len(sl_train) + len(sl_held)),
            "gene_b": ["B"] * (len(sl_train) + len(sl_held)),
            "label": [1, 0, 1, 0, 1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )

    gil = Path(ctx.config["gene_in_line"])
    wide_active = np.column_stack([np.full(len(genes), 2.0), np.zeros(len(genes))])
    wide_p3_sil = wide_active.copy()
    wide_p3_sil[genes.index("P3"), 1] = 1.0  # P3 silenced
    wide_all_sil = wide_active.copy()
    wide_all_sil[[genes.index("P1"), genes.index("P2"), genes.index("P3")], 1] = 1.0

    _write_gil_cache(
        gil,
        "wide_expression",
        genes,
        {
            "SL_NONE": wide_active,
            "SL_MUT": wide_active,
            "SL_CN": wide_active,
            "SL_SIL": wide_p3_sil,
            "SL_NODNA": wide_p3_sil,
            "SL_ALL": wide_all_sil,
        },
    )
    zero_dna = np.zeros((len(genes), 2), dtype=np.float16)
    mut_p1 = zero_dna.copy()
    mut_p1[genes.index("P1"), 0] = 1.0  # damaging mutation on P1
    cn_p2 = zero_dna.copy()
    cn_p2[genes.index("P2"), 1] = 1.0  # deep CN loss on P2

    _write_gil_cache(
        gil,
        "depmap_mutation",
        genes,
        {
            "SL_NONE": zero_dna,
            "SL_MUT": mut_p1,
            "SL_CN": zero_dna,
            "SL_SIL": zero_dna,
            # SL_NODNA intentionally absent; SL_ALL has zero mut (lost by silencing)
            "SL_ALL": zero_dna,
        },
    )
    _write_gil_cache(
        gil,
        "depmap_copy_number",
        genes,
        {
            "SL_NONE": zero_dna,
            "SL_MUT": zero_dna,
            "SL_CN": cn_p2,
            "SL_SIL": zero_dna,
            "SL_ALL": zero_dna,
        },
    )

    keys, _ = second_order.pair_keys(rows)
    expected_vals, expected_report = second_order.centred_channel(
        lambda m: second_order.partner_loss(keys, m, True, context=ctx),
        ctx.training,
        ctx.sl,
    )

    # End-to-end CLI dispatch through main
    split_path = _write_split(
        tmp_path / "split_dna.json",
        {"train": [*fit, *sl_train], "val": sl_held[:1], "test": sl_held[1:]},
    )
    monkeypatch.setattr(second_order, "load_config", lambda p: ctx.config)
    monkeypatch.setattr(second_order, "fit_context", lambda c: ctx)
    monkeypatch.setattr(
        second_order.embedding,
        "load_config",
        lambda p: {"split": str(split_path), "labels": "labels.parquet"},
    )
    assert second_order.main(["dummy.yaml", "--steps", "dna_partner_loss"]) == 0

    chan_dir = Path(ctx.config["out"]) / "dna_partner_loss"
    values = np.load(chan_dir / "values.npy")
    report = json.loads((chan_dir / "report.json").read_text())
    manifest = json.loads((Path(ctx.config["out"]) / "manifest.json").read_text())

    assert "dna_partner_loss" in manifest["steps"]
    assert values.shape == (len(ctx.sl), len(keys), 2)
    np.testing.assert_allclose(
        values.astype(np.float64),
        expected_vals.astype(np.float64),
        rtol=1e-3,
        atol=1e-3,
    )
    # SL_MUT, SL_CN, SL_SIL each have 1/3 lost (all > SL_NONE's 0/3);
    # SL_NODNA matches SL_SIL.
    idx_none = ctx.sl.index("SL_NONE")
    idx_mut = ctx.sl.index("SL_MUT")
    idx_cn = ctx.sl.index("SL_CN")
    idx_sil = ctx.sl.index("SL_SIL")
    idx_nodna = ctx.sl.index("SL_NODNA")
    assert values[idx_mut, 0, 0] > values[idx_none, 0, 0]
    assert np.isclose(values[idx_mut, 0, 0], values[idx_cn, 0, 0], atol=1e-3)
    assert np.isclose(values[idx_mut, 0, 0], values[idx_sil, 0, 0], atol=1e-3)
    assert np.isclose(values[idx_nodna, 0, 0], values[idx_sil, 0, 0], atol=1e-3)
    # all_other_lost is constant (0) on training lines -> 0 even on SL_ALL (held-out).
    assert np.all(values[:, 0, 1] == 0.0)

    assert report["columns"] == ["frac_other_lost", "all_other_lost"]
    assert report["centring"] == "training"
    assert report["width"] == 2
    assert report["lines_without_value"] == []
    np.testing.assert_allclose(report["sd"], expected_report["sd"], rtol=1e-12)


def test_a_pair_without_another_paralog_is_zero(tmp_path):
    genes = ["A", "B", "P1", "C", "D"]
    fit = ["F0", "F1"]
    sl_train = ["SL0", "SL1"]
    sl_held = ["SL2"]
    all_lines = [*fit, *sl_train, *sl_held]

    # (A, B) has another paralog P1; (C, D) are only paralogs of each other
    # (no OTHER paralog).
    paralogs = pd.DataFrame(
        {
            "gene": ["A", "C", "D"],
            "paralog": ["P1", "D", "C"],
            "identity": [70.0, 80.0, 80.0],
        }
    )
    ge = pd.DataFrame(0.0, index=all_lines, columns=genes)
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "train", "val"],
            "model_id": ["SL0", "SL1", "SL0", "SL2"],
            "design": ["combinatorial", "combinatorial", "combinatorial", "anchor"],
            "condition": ["genetic"] * 4,
            "study_id": ["S0"] * 4,
            "list_id": ["S0:SL0", "S0:SL1", "S0:SL0", "S0:SL2"],
            "gene_a": ["A", "A", "C", "drug:x"],
            "gene_b": ["B", "B", "D", "B"],
            "label": [1, 0, 0, 1],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )

    gil = Path(ctx.config["gene_in_line"])
    wide_active = np.column_stack([np.full(len(genes), 2.0), np.zeros(len(genes))])
    wide_p1_sil = wide_active.copy()
    wide_p1_sil[genes.index("P1"), 1] = 1.0
    _write_gil_cache(
        gil,
        "wide_expression",
        genes,
        {"SL0": wide_active, "SL1": wide_p1_sil, "SL2": wide_p1_sil},
    )

    payload = second_order.dna_partner_loss(ctx)
    keys, _ = second_order.pair_keys(rows)
    ab_i = int(keys.index[(keys["gene_a"] == "A") & (keys["gene_b"] == "B")][0])
    cd_i = int(keys.index[(keys["gene_a"] == "C") & (keys["gene_b"] == "D")][0])
    drug_i = int(keys.index[keys["gene_a"] == "drug:x"][0])

    values = np.load(Path(ctx.config["out"]) / "dna_partner_loss" / "values.npy")
    assert values.shape == (len(ctx.sl), len(keys), 2)
    assert np.any(values[:, ab_i, :] != 0.0)
    assert np.all(values[:, cd_i, :] == 0.0)
    assert np.all(values[:, drug_i, :] == 0.0)
    assert payload["channels"]["dna_partner_loss"]["constant_pairs"] == 2


def test_the_dna_channel_is_the_same_for_a_b_and_b_a_on_a_combinatorial_row(tmp_path):
    genes = ["A", "B", "P1"]
    fit = ["F0", "F1"]
    sl_train = ["SL0", "SL1"]
    sl_held = ["SL2"]
    all_lines = [*fit, *sl_train, *sl_held]

    paralogs = pd.DataFrame({"gene": ["A"], "paralog": ["P1"], "identity": [75.0]})
    ge = pd.DataFrame(0.0, index=all_lines, columns=genes)
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "val", "val"],
            "model_id": ["SL0", "SL1", "SL2", "SL2"],
            "design": ["combinatorial"] * 4,
            "condition": ["genetic"] * 4,
            "study_id": ["S0"] * 4,
            "list_id": ["S0:SL0", "S0:SL1", "S0:SL2", "S0:SL2"],
            "gene_a": ["A", "B", "A", "B"],
            "gene_b": ["B", "A", "B", "A"],
            "label": [1, 0, 1, 1],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )

    gil = Path(ctx.config["gene_in_line"])
    wide_active = np.column_stack([np.full(len(genes), 2.0), np.zeros(len(genes))])
    _write_gil_cache(
        gil,
        "wide_expression",
        genes,
        {"SL0": wide_active, "SL1": wide_active, "SL2": wide_active},
    )
    zero_dna = np.zeros((len(genes), 2), dtype=np.float16)
    mut_p1 = zero_dna.copy()
    mut_p1[genes.index("P1"), 0] = 1.0
    _write_gil_cache(
        gil,
        "depmap_mutation",
        genes,
        {"SL0": zero_dna, "SL1": mut_p1, "SL2": mut_p1},
    )

    split_path = _write_split(
        tmp_path / "split_sym.json",
        {"train": [*fit, *sl_train], "val": sl_held, "test": []},
    )
    _make_manifest(Path(ctx.config["out"]), split_path, fit)
    second_order.dna_partner_loss(ctx)

    loaded, row_pos, missing = second_order.read_pair_channel(
        Path(ctx.config["out"]) / "dna_partner_loss",
        ctx.sl,
        rows,
        fit,
        split_path,
    )
    assert missing == []
    assert loaded.shape == (len(ctx.sl), 1, 2)
    assert row_pos[0] == row_pos[1] == row_pos[2] == row_pos[3] == 0
    np.testing.assert_array_equal(loaded[:, row_pos[2], :], loaded[:, row_pos[3], :])
    assert np.any(loaded[:, row_pos[2], :] != 0.0)


# ---------------------------------------------------------------------------
# Wave 2: natural-loss low-rank channel (natloss)
# ---------------------------------------------------------------------------


def _natloss_world(
    tmp_path: Path,
    *,
    genes: list[str],
    selective: list[str],
    fit: list[str],
    sl_train: list[str],
    sl_held: list[str],
    rows: pd.DataFrame,
    paralogs: pd.DataFrame,
    complexes: pd.DataFrame,
    measured: pd.DataFrame,
    linear: pd.DataFrame,
    patients: dict[str, str] | None = None,
    embed_dim: int = 8,
    source_dims: tuple[int, int] = (4, 4),
    seed: int = 17,
    natloss_overrides: dict[str, object] | None = None,
) -> tuple[second_order.FitContext, dict[str, np.ndarray]]:
    """Build a lightweight synthetic FitContext for ``natloss`` tests, extending
    ``_make_reporter_context`` with frozen gene sources, multi-cell embeddings,
    and on-disk ``residuals/{measured,linear}.parquet``."""
    import torch

    sl = [*sl_train, *sl_held]
    all_lines = [*fit, *sl]
    rng = np.random.default_rng(seed)

    ge = pd.DataFrame(
        rng.normal(-0.5, 0.4, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=selective,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    if patients is not None:
        ctx.base.models["patient_id"] = [patients[m] for m in all_lines]

    # Two frozen gene sources; the last gene lacks the second source.
    d1, d2 = source_dims
    v1 = rng.normal(0.0, 1.0, size=(len(genes), d1)).astype(np.float32)
    p1 = np.ones(len(genes), dtype=bool)
    v2 = rng.normal(0.0, 1.0, size=(len(genes), d2)).astype(np.float32)
    p2 = np.ones(len(genes), dtype=bool)
    p2[-1] = False
    v2[-1] = 100.0  # masked out; must not affect model output
    ctx.data.sources = {
        "source_a": (torch.tensor(v1), torch.tensor(p1)),
        "source_b": (torch.tensor(v2), torch.tensor(p2)),
    }

    # Multi-cell embeddings (2-3 cells per line around a known per-line mean).
    line_means = {m: rng.normal(0.0, 1.0, size=embed_dim) for m in all_lines}
    cell_blocks = []
    counts = []
    for i, m in enumerate(all_lines):
        n_cells = 2 + (i % 2)
        noise = rng.normal(0.0, 0.25, size=(n_cells, embed_dim))
        noise -= noise.mean(axis=0, keepdims=True)
        cell_blocks.append(line_means[m][None, :] + noise)
        counts.append(n_cells)
    ctx.data.cells = torch.tensor(np.vstack(cell_blocks), dtype=torch.float32)
    ctx.data.offsets = torch.tensor(
        np.concatenate([[0], np.cumsum(counts)]), dtype=torch.long
    )
    ctx.data.prior = None

    if natloss_overrides:
        ctx.config["natloss"].update(natloss_overrides)

    res_dir = Path(ctx.config["out"]) / "residuals"
    res_dir.mkdir(parents=True, exist_ok=True)
    measured.loc[all_lines, genes].astype(np.float32).to_parquet(
        res_dir / "measured.parquet"
    )
    linear.loc[all_lines, genes].astype(np.float32).to_parquet(
        res_dir / "linear.parquet"
    )
    return ctx, line_means


def test_the_targets_are_the_out_of_fold_residuals_centred_in_the_loss_lines(tmp_path):
    genes = ["A", "B", "C", "D", "E"]
    fit = [f"F{i}" for i in range(16)]
    sl_train, sl_held = ["SL0"], ["SL1"]
    all_lines = [*fit, *sl_train, *sl_held]

    rng = np.random.default_rng(101)
    measured = pd.DataFrame(
        rng.normal(0.0, 1.5, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    linear = pd.DataFrame(
        rng.normal(2.0, 0.7, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "val"],
            "model_id": ["SL0", "SL1"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL1"],
            "gene_a": ["A", "A"],
            "gene_b": ["B", "B"],
            "label": [1, 0],
        }
    )
    paralogs = pd.DataFrame({"gene": ["A"], "paralog": ["C"], "identity": [75.0]})
    complexes = pd.DataFrame({"complex_id": [], "gene": []})

    ctx, _ = _natloss_world(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        measured=measured,
        linear=linear,
        natloss_overrides={"rank": 4, "min_loss_lines": 4, "holdout_folds": 4},
    )

    # Check line_states: mean 0 and SD 1 (ddof=0) on fit lines, fit lines only.
    states = second_order.line_states(ctx)
    assert list(states.index) == all_lines
    assert states.shape == (len(all_lines), 4)
    fit_vals = states.loc[fit].to_numpy(dtype=np.float64)
    np.testing.assert_allclose(fit_vals.mean(axis=0), 0.0, atol=1e-6)
    np.testing.assert_allclose(fit_vals.std(axis=0, ddof=0), 1.0, atol=1e-6)
    sl_start = int(ctx.data.offsets[len(fit)])
    orig_sl_cells = ctx.data.cells[sl_start:].clone()
    ctx.data.cells[sl_start:] = orig_sl_cells + 50.0
    try:
        states_shifted = second_order.line_states(ctx)
        np.testing.assert_allclose(
            states_shifted.loc[fit].to_numpy(), fit_vals, atol=1e-6
        )
    finally:
        ctx.data.cells[sl_start:] = orig_sl_cells

    holdout = second_order.natloss_holdout(ctx)
    holdout_set = set(holdout)
    train_lines = [m for m in fit if m not in holdout_set]
    assert len(holdout) == 4 and len(train_lines) == 12

    # Plant loss of A in 6 training lines and 3 holdout lines.
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    a_train_loss = train_lines[:6]
    a_hold_loss = holdout[:3]
    loss.loc[a_train_loss, "A"] = True
    loss.loc[a_hold_loss, "A"] = True

    # Put a NaN in measured for B on one training loss line, and NaNs for C on 2 of 3
    # holdout loss lines (leaving < 2 finite holdout lines for (A, C)).
    measured.loc[a_train_loss[0], "B"] = np.nan
    measured.loc[a_hold_loss[0], "C"] = np.nan
    measured.loc[a_hold_loss[1], "C"] = np.nan
    res_dir = Path(ctx.config["out"]) / "residuals"
    measured.loc[all_lines, genes].astype(np.float32).to_parquet(
        res_dir / "measured.parquet"
    )

    examples = second_order.natloss_examples(ctx, loss, holdout)
    assert list(examples.lines) == fit
    assert examples.pair_a.dtype == np.int64
    assert examples.pair_b.dtype == np.int64
    assert examples.pair.dtype == np.int64
    assert examples.line.dtype == np.int64
    assert examples.target.dtype == np.float32
    assert examples.holdout.dtype == np.dtype(bool)

    pair_list = [
        (genes[int(a)], genes[int(b)])
        for a, b in zip(examples.pair_a, examples.pair_b, strict=True)
    ]
    assert pair_list == [("A", "B"), ("A", "C")]

    # Use float32-rounded parquet values for exact target comparison.
    meas_f64 = measured.loc[fit, genes].astype(np.float32).astype(np.float64)
    lin_f64 = linear.loc[fit, genes].astype(np.float32).astype(np.float64)
    resid = meas_f64 - lin_f64

    # (A, B) training side: 5 finite lines (a_train_loss[1:]), centred within those 5.
    ab_idx = pair_list.index(("A", "B"))
    ab_tr = (examples.pair == ab_idx) & (~examples.holdout)
    got_tr_lines = [examples.lines[int(i)] for i in examples.line[ab_tr]]
    assert set(got_tr_lines) == set(a_train_loss[1:])
    raw_tr = resid.loc[got_tr_lines, "B"].to_numpy()
    expected_tr = (raw_tr - raw_tr.mean()).astype(np.float32)
    np.testing.assert_allclose(examples.target[ab_tr], expected_tr, atol=1e-6)
    assert abs(float(examples.target[ab_tr].mean())) < 1e-6

    # (A, B) holdout side: 3 finite lines (a_hold_loss), centred within holdout alone.
    ab_ho = (examples.pair == ab_idx) & examples.holdout
    got_ho_lines = [examples.lines[int(i)] for i in examples.line[ab_ho]]
    assert set(got_ho_lines) == set(a_hold_loss)
    raw_ho = resid.loc[got_ho_lines, "B"].to_numpy()
    expected_ho = (raw_ho - raw_ho.mean()).astype(np.float32)
    np.testing.assert_allclose(examples.target[ab_ho], expected_ho, atol=1e-6)
    assert abs(float(examples.target[ab_ho].mean())) < 1e-6

    # (A, C): present on training side (6 lines), absent on holdout side (< 2 finite).
    ac_idx = pair_list.index(("A", "C"))
    assert int(((examples.pair == ac_idx) & (~examples.holdout)).sum()) == 6
    assert int(((examples.pair == ac_idx) & examples.holdout).sum()) == 0


def test_the_training_pairs_are_partner_or_benchmark_pairs_with_a_frequent_loss(
    tmp_path,
):
    genes = [
        "A_FREQ",
        "A_RARE",
        "B_PAR",
        "B_CPLX",
        "B_BENCH",
        "B_NONSEL",
        "OTHER",
    ]
    selective = ["A_FREQ", "A_RARE", "B_PAR", "B_CPLX", "B_BENCH", "OTHER"]
    fit = [f"F{i}" for i in range(12)]
    all_lines = [*fit, "SL0", "SL1"]
    zeros = pd.DataFrame(0.0, index=all_lines, columns=genes)

    paralogs = pd.DataFrame(
        {
            "gene": ["A_FREQ", "A_RARE", "A_FREQ", "A_FREQ", "A_FREQ"],
            "paralog": ["B_PAR", "B_PAR", "B_NONSEL", "OUTSIDE", "A_FREQ"],
            "identity": [80.0, 80.0, 80.0, 80.0, 100.0],
        }
    )
    complexes = pd.DataFrame(
        {
            "complex_id": [1, 1, 1, 1],
            "gene": ["A_FREQ", "B_CPLX", "B_NONSEL", "OUTSIDE"],
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "val", "val"],
            "model_id": ["SL0", "SL0", "SL1", "SL1"],
            "design": ["combinatorial", "anchor", "anchor", "combinatorial"],
            "condition": ["genetic"] * 4,
            "study_id": ["S0"] * 4,
            "list_id": ["S0:SL0", "S0:SL0", "S0:SL1", "S0:SL1"],
            "gene_a": ["A_FREQ", "drug:olaparib", "A_FREQ", "A_FREQ"],
            "gene_b": ["B_BENCH", "B_BENCH", "B_NONSEL", "B_CPLX"],
            "label": [1, 0, 1, 0],
        }
    )
    ctx, _ = _natloss_world(
        tmp_path,
        genes=genes,
        selective=selective,
        fit=fit,
        sl_train=["SL0"],
        sl_held=["SL1"],
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        measured=zeros,
        linear=zeros,
        natloss_overrides={"min_loss_lines": 5},
    )
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    loss.loc[fit[:5], "A_FREQ"] = True  # 5 >= 5 (included)
    loss.loc[fit[:4], "A_RARE"] = True  # 4 < 5 (excluded)
    loss.loc[fit[:6], "B_BENCH"] = True  # 6 >= 5 (reverse benchmark pair included)
    loss.loc[fit[:6], "B_PAR"] = True  # 6 >= 5, but paralog is directed A_FREQ -> B_PAR

    pair_a, pair_b = second_order.natloss_pairs(ctx, keys, loss)
    assert pair_a.dtype == np.int64 and pair_b.dtype == np.int64
    pos_pairs = list(zip(pair_a.tolist(), pair_b.tolist(), strict=True))
    assert pos_pairs == sorted(set(pos_pairs))

    named = {(genes[a], genes[b]) for a, b in pos_pairs}
    # Expected directed pairs:
    # - (A_FREQ, B_PAR): paralog
    # - (A_FREQ, B_CPLX): complex + benchmark (deduplicated)
    # - (A_FREQ, B_BENCH) and (B_BENCH, A_FREQ): benchmark in both orders
    # Excluded:
    # - A_RARE (< 5 loss lines), B_NONSEL (not selective), OUTSIDE / drug:olaparib,
    #   (A_FREQ, A_FREQ), and (B_PAR, A_FREQ) (directed paralog only).
    assert named == {
        ("A_FREQ", "B_PAR"),
        ("A_FREQ", "B_CPLX"),
        ("A_FREQ", "B_BENCH"),
        ("B_BENCH", "A_FREQ"),
    }


def test_the_holdout_is_patient_grouped_and_outside_the_fit(tmp_path):
    import torch

    genes = ["A0", "A1", "B0", "B1", "B2", "B3"]
    fit = [f"F{i}" for i in range(20)]
    sl_train, sl_held = ["SL0"], ["SL1"]
    all_lines = [*fit, *sl_train, *sl_held]
    # 10 patients, 2 fit lines per patient
    patients = {m: f"PAT_{i // 2}" for i, m in enumerate(fit)}
    patients["SL0"] = "PAT_SL0"
    patients["SL1"] = "PAT_SL1"

    rng = np.random.default_rng(202)
    measured = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    linear = pd.DataFrame(
        rng.normal(0.0, 0.5, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "val"],
            "model_id": ["SL0", "SL1"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL1"],
            "gene_a": ["A0", "A1"],
            "gene_b": ["B0", "B1"],
            "label": [1, 0],
        }
    )
    complexes = pd.DataFrame({"complex_id": [1] * len(genes), "gene": genes})
    ctx, _ = _natloss_world(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=complexes,
        measured=measured,
        linear=linear,
        patients=patients,
        natloss_overrides={
            "width": 16,
            "rank": 4,
            "min_loss_lines": 6,
            "holdout_folds": 5,
            "batch": 32,
            "max_epochs": 5,
            "patience": 10,
        },
    )

    holdout = second_order.natloss_holdout(ctx)
    holdout_set = set(holdout)
    train_lines = [m for m in fit if m not in holdout_set]
    assert len(holdout) == 4
    holdout_patients = {patients[m] for m in holdout}
    train_patients = {patients[m] for m in train_lines}
    assert holdout_patients.isdisjoint(train_patients)

    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    loss.loc[fit, "A0"] = True
    loss.loc[fit, "A1"] = True

    states = second_order.line_states(ctx)
    examples1 = second_order.natloss_examples(ctx, loss, holdout)
    _, rep1 = second_order.fit_natloss(
        examples1,
        states,
        ctx.data.sources,
        ctx.config["natloss"],
        shuffled=False,
        seed=0,
        device=torch.device("cpu"),
    )

    # Perturb holdout residuals; training examples & train_loss must not change.
    measured2 = measured.copy()
    measured2.loc[holdout] = measured2.loc[holdout] * -10.0 + 50.0
    res_dir = Path(ctx.config["out"]) / "residuals"
    measured2.loc[all_lines, genes].astype(np.float32).to_parquet(
        res_dir / "measured.parquet"
    )
    examples2 = second_order.natloss_examples(ctx, loss, holdout)
    tr1, tr2 = ~examples1.holdout, ~examples2.holdout
    np.testing.assert_array_equal(examples1.pair[tr1], examples2.pair[tr2])
    np.testing.assert_array_equal(examples1.line[tr1], examples2.line[tr2])
    np.testing.assert_array_equal(examples1.target[tr1], examples2.target[tr2])
    assert not np.allclose(
        examples1.target[examples1.holdout], examples2.target[examples2.holdout]
    )

    _, rep2 = second_order.fit_natloss(
        examples2,
        states,
        ctx.data.sources,
        ctx.config["natloss"],
        shuffled=False,
        seed=0,
        device=torch.device("cpu"),
    )
    np.testing.assert_allclose(rep1["train_loss"], rep2["train_loss"], atol=1e-6)

    # Verify early stopping reads holdout error alone and restores the best state:
    # flip the holdout sign so train_loss drops while holdout_mse rises.
    h_fit = states.loc[fit].to_numpy(dtype=np.float64)
    v_a = ctx.data.sources["source_a"][0].numpy()
    beta_sig = v_a[:, :4]  # (genes, 4)
    planted = pd.DataFrame(0.0, index=all_lines, columns=genes)
    for gi, g in enumerate(genes):
        vals = h_fit @ beta_sig[gi]
        for li, m in enumerate(fit):
            planted.loc[m, g] = float(-vals[li] if m in holdout_set else vals[li])
    planted.loc[all_lines, genes].astype(np.float32).to_parquet(
        res_dir / "measured.parquet"
    )
    pd.DataFrame(0.0, index=all_lines, columns=genes, dtype=np.float32).to_parquet(
        res_dir / "linear.parquet"
    )
    examples_es = second_order.natloss_examples(ctx, loss, holdout)
    es_settings = {
        **ctx.config["natloss"],
        "learning_rate": 5e-2,
        "weight_decay": 0.0,
        "max_epochs": 15,
        "patience": 2,
    }
    model_es, rep_es = second_order.fit_natloss(
        examples_es,
        states,
        ctx.data.sources,
        es_settings,
        shuffled=False,
        seed=0,
        device=torch.device("cpu"),
    )
    assert rep_es["epochs"] < es_settings["max_epochs"]
    assert rep_es["epochs"] == rep_es["best_epoch"] + es_settings["patience"]
    assert rep_es["best_epoch"] == int(np.argmin(rep_es["holdout_mse"])) + 1
    assert rep_es["train_loss"][-1] < rep_es["train_loss"][0]
    # Returned model must hold the restored best epoch's weights.
    ho = examples_es.holdout
    with torch.no_grad():
        h_t = torch.tensor(h_fit, dtype=torch.float32)
        pred = (
            model_es.beta(
                torch.tensor(
                    examples_es.pair_a[examples_es.pair[ho]], dtype=torch.long
                ),
                torch.tensor(
                    examples_es.pair_b[examples_es.pair[ho]], dtype=torch.long
                ),
            )
            * h_t[torch.tensor(examples_es.line[ho], dtype=torch.long)]
        ).sum(-1)
        mse = float(
            torch.mean((pred - torch.tensor(examples_es.target[ho])) ** 2).item()
        )
    assert np.isclose(mse, min(rep_es["holdout_mse"]), rtol=1e-5, atol=1e-6)


def _plant_directional_natloss_world(
    tmp_path: Path, *, pure_noise: bool = False, seed: int = 303
) -> tuple[second_order.FitContext, pd.DataFrame]:
    """Synthetic world with 96 fit lines, 4 disjointly lost A genes and 8 B genes,
    with a planted directional ``<beta_true(A, B), h_c>`` signal or pure noise."""
    a_genes = [f"A{i}" for i in range(4)]
    b_genes = [f"B{i}" for i in range(8)]
    extra_genes = ["U0", "U1"]  # never lost; tests scoring of non-training keys
    genes = [*a_genes, *b_genes, *extra_genes]
    fit = [f"F{i}" for i in range(96)]
    sl_train = ["SL0", "SL1"]
    sl_held = ["SL2", "SL3"]
    all_lines = [*fit, *sl_train, *sl_held]
    zeros = pd.DataFrame(0.0, index=all_lines, columns=genes)

    # Directed (A_i, B_j) pairs via paralogs so only planted pairs enter natloss_pairs.
    paralogs = pd.DataFrame(
        {
            "gene": [a for a in a_genes for _ in b_genes],
            "paralog": [b for _ in a_genes for b in b_genes],
            "identity": [75.0] * (len(a_genes) * len(b_genes)),
        }
    )
    complexes = pd.DataFrame({"complex_id": [], "gene": []})
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "train", "val", "test"],
            "model_id": ["SL0", "SL0", "SL1", "SL2", "SL3"],
            "design": [
                "combinatorial",
                "anchor",
                "anchor",
                "combinatorial",
                "anchor",
            ],
            "condition": ["genetic"] * 5,
            "study_id": ["S0"] * 5,
            "list_id": ["S0:SL0", "S0:SL0", "S0:SL1", "S0:SL2", "S0:SL3"],
            "gene_a": ["A0", "A0", "B0", "U0", "drug:olaparib"],
            "gene_b": ["B0", "B0", "A0", "U1", "B0"],
            "label": [1, 0, 1, 1, 0],
        }
    )
    ctx, _ = _natloss_world(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        measured=zeros,
        linear=zeros,
        embed_dim=6,
        source_dims=(4, 4),
        seed=seed,
        natloss_overrides={
            "width": 32,
            "rank": 4,
            "min_loss_lines": 10,
            "holdout_folds": 4,
            "batch": 64,
            "learning_rate": 5e-3,
            "weight_decay": 1e-4,
            "max_epochs": 40,
            "patience": 5,
        },
    )

    # Disjoint loss sets across the 4 A genes, balanced across train and holdout sides.
    holdout = second_order.natloss_holdout(ctx)
    holdout_set = set(holdout)
    train_lines = [m for m in fit if m not in holdout_set]
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    owner: dict[str, str] = {}
    for k, a_gene in enumerate(a_genes):
        tr_chunk = train_lines[k::4]
        ho_chunk = holdout[k::4]
        for m in [*tr_chunk, *ho_chunk]:
            loss.loc[m, a_gene] = True
            owner[m] = a_gene

    rng = np.random.default_rng(seed + 1)
    states = second_order.line_states(ctx)
    h_fit = states.loc[fit].to_numpy(dtype=np.float64)  # (48, 4)

    # Gene features from the two frozen sources (respecting the presence mask).
    v1, p1 = ctx.data.sources["source_a"]
    v2, p2 = ctx.data.sources["source_b"]
    feat = (v1.numpy() * p1.numpy()[:, None] + v2.numpy() * p2.numpy()[:, None]).astype(
        np.float64
    )
    w_a = rng.normal(0.0, 0.8, size=(4, 4))
    w_b = rng.normal(0.0, 0.8, size=(4, 4))
    w_ab = rng.normal(0.0, 0.8, size=(4, 4))
    gene_pos = {g: i for i, g in enumerate(genes)}

    measured = pd.DataFrame(
        rng.normal(0.0, 1.0 if pure_noise else 0.05, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    linear = pd.DataFrame(
        rng.normal(0.0, 0.3, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    if not pure_noise:
        for li, m in enumerate(fit):
            a_g = owner[m]
            va = feat[gene_pos[a_g]]
            for b_g in b_genes:
                vb = feat[gene_pos[b_g]]
                # Strongly directional: w_a != w_b
                beta_ab = w_a @ va + w_b @ vb + w_ab @ (va * vb)
                signal = float(np.dot(beta_ab, h_fit[li]))
                measured.loc[m, b_g] = (
                    float(linear.loc[m, b_g]) + signal + float(rng.normal(0.0, 0.05))
                )

    res_dir = Path(ctx.config["out"]) / "residuals"
    measured.loc[all_lines, genes].astype(np.float32).to_parquet(
        res_dir / "measured.parquet"
    )
    linear.loc[all_lines, genes].astype(np.float32).to_parquet(
        res_dir / "linear.parquet"
    )
    return ctx, loss


def test_the_natural_loss_cache_records_its_check_against_zero_and_shuffled_pairs(
    tmp_path, monkeypatch
):
    import torch

    # Case 1: planted directional beta, run end to end via CLI main()
    ctx, loss = _plant_directional_natloss_world(tmp_path / "signal", pure_noise=False)
    split_path = _write_split(
        tmp_path / "split_natloss.json",
        {"train": [*ctx.fit, *ctx.training], "val": ["SL2"], "test": ["SL3"]},
    )
    monkeypatch.setattr(
        second_order,
        "natural_loss",
        lambda c, gs: loss.reindex(columns=list(gs), fill_value=False),
    )
    monkeypatch.setattr(second_order, "load_config", lambda p: ctx.config)
    monkeypatch.setattr(second_order, "fit_context", lambda c: ctx)
    monkeypatch.setattr(
        second_order.embedding,
        "load_config",
        lambda p: {"split": str(split_path), "labels": "labels.parquet"},
    )

    assert (
        second_order.main(["dummy.yaml", "--steps", "natloss", "--device", "cpu"]) == 0
    )

    out_dir = Path(ctx.config["out"])
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert "natloss" in manifest["steps"]
    payload = manifest["steps"]["natloss"]

    required_keys = {
        "zero_ratio",
        "pearson",
        "spearman",
        "shuffled_zero_ratio",
        "shuffled_pearson",
        "shuffled_spearman",
        "pairs",
        "a_genes",
        "train_examples",
        "holdout_examples",
        "holdout_lines",
        "best_epoch",
        "shuffled_best_epoch",
        "epochs",
        "shuffled_epochs",
        "sd",
        "constant_pairs",
    }
    assert required_keys <= set(payload)
    assert payload["zero_ratio"] < 0.7
    assert payload["pearson"] > 0.5
    assert payload["pearson"] > payload["shuffled_pearson"] + 0.2
    assert payload["spearman"] > payload["shuffled_spearman"] + 0.2
    assert payload["a_genes"] == 4
    assert payload["holdout_lines"] == 24
    assert len(payload["sd"]) == 1 and payload["sd"][0] > 0.0

    chan_dir = out_dir / "natloss_lowrank_stack"
    report = json.loads((chan_dir / "report.json").read_text())
    assert report["columns"] == ["lowrank"]
    assert report["centring"] == "fit"
    assert report["width"] == 1
    assert report["lines_without_value"] == []
    assert report["zero_ratio"] == payload["zero_ratio"]

    loaded, _, missing = second_order.read_pair_channel(
        chan_dir, ctx.sl, ctx.data.rows, ctx.fit, split_path
    )
    assert missing == []
    assert loaded.shape == (
        len(ctx.sl),
        len(second_order.pair_keys(ctx.data.rows)[0]),
        1,
    )

    # Case 2: pure noise -> zero_ratio >= ~0.95 (zero predictor is near-optimal)
    ctx_noise, loss_noise = _plant_directional_natloss_world(
        tmp_path / "noise", pure_noise=True, seed=404
    )
    monkeypatch.setattr(
        second_order,
        "natural_loss",
        lambda c, gs: loss_noise.reindex(columns=list(gs), fill_value=False),
    )
    noise_payload = second_order.natloss(ctx_noise, torch.device("cpu"))
    assert noise_payload["zero_ratio"] >= 0.95


def test_the_channel_is_symmetric_on_combinatorial_rows_and_directional_on_anchor_rows(
    tmp_path, monkeypatch
):
    import torch

    ctx, loss = _plant_directional_natloss_world(tmp_path, pure_noise=False, seed=505)
    # Verify NatlossModel.beta is directional in general and ignores masked sources.
    torch.manual_seed(0)
    probe = second_order.NatlossModel(ctx.data.sources, width=16, rank=4)
    b_01 = probe.beta(torch.tensor([0]), torch.tensor([4]))
    b_10 = probe.beta(torch.tensor([4]), torch.tensor([0]))
    assert not torch.allclose(b_01, b_10)

    monkeypatch.setattr(
        second_order,
        "natural_loss",
        lambda c, gs: loss.reindex(columns=list(gs), fill_value=False),
    )
    second_order.natloss(ctx, torch.device("cpu"))

    chan_dir = Path(ctx.config["out"]) / "natloss_lowrank_stack"
    values = np.load(chan_dir / "values.npy").astype(np.float64)
    keys = pd.read_parquet(chan_dir / "pairs.parquet")

    def key_row(ga: str, gb: str, comb: bool) -> int:
        matches = keys.index[
            (keys["gene_a"] == ga)
            & (keys["gene_b"] == gb)
            & (keys["combinatorial"] == comb)
        ].tolist()
        assert len(matches) == 1
        return int(matches[0])

    comb_i = key_row("A0", "B0", True)
    anc_ab_i = key_row("A0", "B0", False)
    anc_ba_i = key_row("B0", "A0", False)
    untrained_i = key_row("U0", "U1", True)
    drug_i = key_row("drug:olaparib", "B0", False)

    # Drug anchor is identically zero on every SL line.
    assert np.all(values[:, drug_i, 0] == 0.0)
    # Non-training pair (U0, U1) still receives a non-zero shared-model value.
    assert np.any(values[:, untrained_i, 0] != 0.0)
    # Anchor rows are directional: (A0, B0) != (B0, A0).
    assert not np.allclose(values[:, anc_ab_i, 0], values[:, anc_ba_i, 0], atol=1e-2)
    # Combinatorial row equals the exact average of both anchor directions on every line
    # (centring and shared column SD preserve the linear average).
    np.testing.assert_allclose(
        values[:, comb_i, 0],
        0.5 * (values[:, anc_ab_i, 0] + values[:, anc_ba_i, 0]),
        rtol=1e-2,
        atol=1e-2,
    )


def test_the_natural_loss_model_reads_the_sources_of_the_genes_it_names():
    """A gene that leaves the definitions (fewer than three fit-line labels) must not
    shift the source rows that the pair positions of the natural-loss model read."""
    import torch
    from types import SimpleNamespace

    vectors = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    present = torch.tensor([True, False, True])
    context = SimpleNamespace(
        data=SimpleNamespace(
            genes=("DROPPED", "A", "B"), sources={"s": (vectors, present)}
        ),
        definitions=SimpleNamespace(genes=("A", "B")),
    )
    aligned, mask = second_order.natloss_sources(context)["s"]
    assert torch.equal(aligned, vectors[[1, 2]])
    assert torch.equal(mask, present[[1, 2]])


def test_key_strata_classifies_comb_paralog_comb_other_and_anchor_symmetrically():
    from types import SimpleNamespace

    reference = SimpleNamespace(
        paralogs=pd.DataFrame(
            {
                "gene": ["P1", "P3"],
                "paralog": ["P2", "P4"],
            }
        )
    )
    keys = pd.DataFrame(
        {
            "gene_a": ["P1", "P4", "G1", "P1", "P4"],
            "gene_b": ["P2", "P3", "G2", "P2", "P3"],
            "combinatorial": [True, True, True, False, False],
        }
    )
    strata = second_order.key_strata(keys, reference)
    assert strata.tolist() == [0, 0, 1, 2, 2]

    empty = keys.iloc[:0]
    assert second_order.key_strata(empty, reference).tolist() == []


def test_stratify_channel_isolates_strata_and_scales_each_independently(tmp_path):
    from types import SimpleNamespace

    reference = SimpleNamespace(
        paralogs=pd.DataFrame({"gene": ["P1", "C1"], "paralog": ["P2", "C2"]})
    )
    # 5 pairs:
    # 0: comb_paralog varying (P1, P2)
    # 1: comb_paralog constant (C1, C2)
    # 2: comb_other varying (G1, G2)
    # 3: anchor varying even though P1/P2 are paralogs (P1, P2, comb=False)
    # 4: anchor varying (G1, G2, comb=False)
    keys = pd.DataFrame(
        {
            "gene_a": ["P1", "C1", "G1", "P1", "G1"],
            "gene_b": ["P2", "C2", "G2", "P2", "G2"],
            "combinatorial": [True, True, True, False, False],
        }
    )
    table = {
        "C0": np.array(
            [
                [10.0, 1.0],
                [5.0, -2.0],
                [20.0, 0.0],
                [0.0, 100.0],
                [10.0, 0.0],
            ]
        ),
        "C1": np.array(
            [
                [11.0, 3.0],
                [5.0, -2.0],
                [23.0, 6.0],
                [100.0, 200.0],
                [10.0, 0.0],
            ]
        ),
        "C2": np.array(
            [
                [12.0, 5.0],
                [5.0, -2.0],
                [26.0, 12.0],
                [200.0, 300.0],
                [10.0, 0.0],
            ]
        ),
        "H0": np.array(
            [
                [13.0, 7.0],
                [99.0, 42.0],
                [29.0, 18.0],
                [300.0, 400.0],
                [20.0, 5.0],
            ]
        ),
        # No-value line intentionally has 0.0 (not NaN) to verify it receives 0.0
        # after centring rather than (0.0 - mean) / sd, and never enters mean/SD.
        "NOVAL": np.zeros((5, 2), dtype=np.float64),
    }

    values, report = second_order.stratify_channel(
        lambda line: table[line],
        keys,
        reference,
        ["C0", "C1", "C2", "NOVAL"],
        ["C0", "C1", "C2", "H0", "NOVAL"],
        lines_without_value=("NOVAL",),
    )
    assert values.dtype == np.float16
    assert values.shape == (5, 5, 6)

    # Lines without value are identically 0.0 after centring (no constant offset).
    assert np.all(values[4] == 0.0)

    # Constant pair (pair 1) is 0.0 everywhere.
    assert np.all(values[:, 1, :] == 0.0)

    # Stratum isolation: each pair is non-zero only in its own stratum block.
    assert np.all(values[:, 0, 2:] == 0.0)
    assert np.all(values[:, 2, :2] == 0.0)
    assert np.all(values[:, 2, 4:] == 0.0)
    assert np.all(values[:, 3, :4] == 0.0)
    # Pair 4 is constant in centring -> 0.0 everywhere too.
    assert np.all(values[:, 4, :] == 0.0)

    # Independent SD per stratum (unaffected by other strata or NOVAL).
    sd0 = [
        float(np.std([-1.0, 0.0, 1.0], ddof=0)),
        float(np.std([-2.0, 0.0, 2.0], ddof=0)),
    ]
    sd1 = [
        float(np.std([-3.0, 0.0, 3.0], ddof=0)),
        float(np.std([-6.0, 0.0, 6.0], ddof=0)),
    ]
    sd2 = [
        float(np.std([-100.0, 0.0, 100.0], ddof=0)),
        float(np.std([-100.0, 0.0, 100.0], ddof=0)),
    ]
    np.testing.assert_allclose(report["sd"], sd0 + sd1 + sd2, rtol=1e-12)
    assert report["strata"] == [0, 1, 2]
    assert report["constant_pairs"] == 2
    assert report["stratum_constant_pairs"] == {"0": 1, "1": 0, "2": 1}
    np.testing.assert_allclose(report["stratum_sd"]["0"], sd0, rtol=1e-12)
    np.testing.assert_allclose(report["stratum_sd"]["1"], sd1, rtol=1e-12)
    np.testing.assert_allclose(report["stratum_sd"]["2"], sd2, rtol=1e-12)

    # Held-out line values match per-pair centred / stratum SD.
    np.testing.assert_allclose(
        values[3, 0, 0:2].astype(np.float64),
        [(13.0 - 11.0) / sd0[0], (7.0 - 3.0) / sd0[1]],
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        values[3, 2, 2:4].astype(np.float64),
        [(29.0 - 23.0) / sd1[0], (18.0 - 6.0) / sd1[1]],
        rtol=1e-3,
    )
    np.testing.assert_allclose(
        values[3, 3, 4:6].astype(np.float64),
        [(300.0 - 100.0) / sd2[0], (400.0 - 200.0) / sd2[1]],
        rtol=1e-3,
    )

    # Subset of strata + write_channel compatibility.
    sub_vals, sub_report = second_order.stratify_channel(
        lambda line: table[line],
        keys,
        reference,
        ["C0", "C1", "C2"],
        ["C0", "H0", "NOVAL"],
        strata=(0, 2),
        lines_without_value=("NOVAL",),
    )
    assert sub_vals.shape == (3, 5, 4)
    assert sub_report["strata"] == [0, 2]
    np.testing.assert_allclose(sub_report["sd"], sd0 + sd2, rtol=1e-12)
    assert np.all(sub_vals[2] == 0.0)
    second_order.write_channel(
        tmp_path,
        "strat",
        sub_vals,
        keys,
        ["C0", "H0", "NOVAL"],
        ["NOVAL"],
        {
            "columns": ["s0_a", "s0_b", "s2_a", "s2_b"],
            "centring": "fit",
            **sub_report,
        },
    )


def test_bh_fdr_controls_false_discoveries_and_preserves_nans():
    from scipy.stats import false_discovery_control

    raw = np.array([0.001, 0.04, np.nan, 0.03, 0.03, 0.8, 1.0, 0.0])
    got = second_order.bh_fdr(raw)
    assert np.isnan(got[2])
    valid = ~np.isnan(raw)
    expected = false_discovery_control(raw[valid], method="bh")
    np.testing.assert_allclose(got[valid], expected, rtol=1e-12, atol=1e-12)

    # 2D preservation, all-NaN, empty, and invalid p-values.
    mat = np.array([[0.01, np.nan], [0.02, 0.5]])
    got_2d = second_order.bh_fdr(mat)
    assert got_2d.shape == (2, 2)
    assert np.isnan(got_2d[0, 1])
    np.testing.assert_allclose(
        got_2d[~np.isnan(mat)],
        false_discovery_control(mat[~np.isnan(mat)], method="bh"),
        rtol=1e-12,
    )

    all_nan = np.array([np.nan, np.nan])
    assert np.isnan(second_order.bh_fdr(all_nan)).all()
    assert second_order.bh_fdr(np.empty(0, dtype=np.float64)).shape == (0,)

    with pytest.raises(ValueError):
        second_order.bh_fdr(np.array([-0.1, 0.5]))
    with pytest.raises(ValueError):
        second_order.bh_fdr(np.array([0.5, 1.2]))
    with pytest.raises(ValueError):
        second_order.bh_fdr(np.array([0.5, np.inf]))


def test_second_order_r2_reexports_match_module():
    from src.experiments.sl import second_order_r2

    assert second_order.key_strata is second_order_r2.key_strata
    assert second_order.stratify_channel is second_order_r2.stratify_channel
    assert second_order.bh_fdr is second_order_r2.bh_fdr
    assert second_order.reporter_sets_v2 is second_order_r2.reporter_sets_v2
    assert second_order.reporters_v2 is second_order_r2.reporters_v2
    assert second_order.save_reporter_sets is second_order_r2.save_reporter_sets
    assert second_order.load_reporter_sets is second_order_r2.load_reporter_sets
    assert second_order.natloss_pairs_v2 is second_order_r2.natloss_pairs_v2
    assert second_order.NatlossContrastData is second_order_r2.NatlossContrastData
    assert (
        second_order.natloss_contrast_examples
        is second_order_r2.natloss_contrast_examples
    )
    assert second_order.NatlossContrastModel is second_order_r2.NatlossContrastModel
    assert second_order.fit_natloss_v2 is second_order_r2.fit_natloss_v2
    assert second_order.natloss_v2 is second_order_r2.natloss_v2
    assert second_order.dna_gated_v2 is second_order_r2.dna_gated_v2


def test_stratify_channel_handles_empty_stratum_and_nan_centring():
    from types import SimpleNamespace

    reference = SimpleNamespace(paralogs=pd.DataFrame(columns=["gene", "paralog"]))
    keys = pd.DataFrame(
        {
            "gene_a": ["G1", "G3"],
            "gene_b": ["G2", "G4"],
            "combinatorial": [True, True],
        }
    )
    table = {
        "C0": np.array([[1.0], [np.nan]]),
        "C1": np.array([[3.0], [np.nan]]),
        "H0": np.array([[5.0], [42.0]]),
    }
    vals, rep = second_order.stratify_channel(
        lambda m: table[m], keys, reference, ["C0", "C1"], ["C0", "C1", "H0"]
    )
    assert vals.shape == (3, 2, 3)
    # Strata 0 and 2 are empty -> zero SD and zero columns; pair 1 is all-NaN in
    # centring -> constant -> zero on every line.
    assert np.all(vals[:, :, 0] == 0.0)
    assert np.all(vals[:, :, 2] == 0.0)
    assert np.all(vals[:, 1, :] == 0.0)
    assert rep["stratum_pairs"] == {"0": 0, "1": 2, "2": 0}
    assert rep["stratum_constant_pairs"] == {"0": 0, "1": 1, "2": 0}
    np.testing.assert_allclose(rep["stratum_sd"]["0"], [0.0])
    np.testing.assert_allclose(rep["stratum_sd"]["1"], [1.0])
    np.testing.assert_allclose(rep["stratum_sd"]["2"], [0.0])


# ---------------------------------------------------------------------------
# Revision 2 Task 2: clean FDR-controlled reporters_v2 and stratified caches
# ---------------------------------------------------------------------------


def test_reporters_v2_excludes_one_gene_cocomplex_fallback(tmp_path):
    genes = ["A", "B", "C", "D", "R_BOTH", "R_A", "R_B", "R_C", "P_A", "NONSEL"]
    selective = [g for g in genes if g != "NONSEL"]
    fit = [f"F{i}" for i in range(110)]
    ge = pd.DataFrame(0.0, index=[*fit, "SL0", "SL1"], columns=genes)
    # Complex 1: {A, B, R_BOTH, P_A, NONSEL} -> only R_BOTH valid (P_A paralog of A,
    # NONSEL not selective).
    # Complex 2: {A, R_A}; Complex 3: {B, R_B} -> single-gene complex: MUST NOT select.
    # Complex 4: {C, R_C} -> C in complex with R_C, D not in complex -> MUST NOT select.
    complexes = pd.DataFrame(
        {
            "complex_id": [1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4],
            "gene": [
                "A",
                "B",
                "R_BOTH",
                "P_A",
                "NONSEL",
                "A",
                "R_A",
                "B",
                "R_B",
                "C",
                "R_C",
            ],
        }
    )
    paralogs = pd.DataFrame({"gene": ["A"], "paralog": ["P_A"], "identity": [80.0]})
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "train"],
            "model_id": ["SL0", "SL0", "SL0"],
            "design": ["combinatorial", "combinatorial", "anchor"],
            "condition": ["genetic", "genetic", "genetic"],
            "study_id": ["S0", "S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL0", "S0:SL0:drug"],
            "gene_a": ["A", "C", "drug:olaparib"],
            "gene_b": ["B", "D", "B"],
            "label": [1, 0, 1],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=selective,
        fit=fit,
        sl_train=["SL0"],
        sl_held=["SL1"],
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)

    positions, weights, summary = second_order.reporter_sets_v2(ctx, keys, loss)
    ab_i = int(keys.index[keys["gene_a"] == "A"][0])
    cd_i = int(keys.index[keys["gene_a"] == "C"][0])
    drug_i = int(keys.index[keys["gene_a"] == "drug:olaparib"][0])

    assert [genes[p] for p in positions[ab_i]] == ["R_BOTH"]
    np.testing.assert_allclose(weights[ab_i], [1.0], atol=1e-12)
    # Single-gene co-complex fallback is completely removed in v2
    assert len(positions[cd_i]) == 0
    assert len(weights[cd_i]) == 0
    # Drug anchor gets no reporter
    assert len(positions[drug_i]) == 0
    assert summary["cocomplex_both"]["ge_1"] == 1


def test_reporters_v2_selects_joint_928_and_fdr_silenced_reporters(tmp_path):
    n_fit = 120
    n_bg = 60
    bg = [f"BG{i}" for i in range(n_bg)]
    genes = [
        "A",
        "B",
        "X",
        "Y",
        "R_JOINT",
        "R_ONLY_A",
        "R_SIL",
        "R_SHORT",
        "PA",
        *bg,
    ]
    selective = [g for g in genes if g != "X" and g != "Y"]
    fit = [f"F{i}" for i in range(n_fit)]
    all_lines = [*fit, "SL0", "SL1"]

    rng = np.random.default_rng(77)
    ge = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    # Orthogonal base signals on fit lines:
    # s_shared drives A, B, and R_JOINT across all 120 fit lines (Source 2A).
    # s_only_a drives A and R_ONLY_A (not B) -> must NOT pass Source 2A.
    # s_sil drives B and R_SIL ONLY on S_A = fit[:45] (45 >= 40) and is negated
    # outside S_A so overall 120-line correlation with A/B is near 0 -> Source 2B ONLY.
    s_shared = rng.normal(0.0, 1.0, size=n_fit)
    s_only_a = rng.normal(0.0, 1.0, size=n_fit)
    s_sil = rng.normal(0.0, 1.0, size=n_fit)

    ge.loc[fit, "A"] = 0.75 * s_shared + 0.65 * s_only_a + 0.1 * rng.normal(size=n_fit)
    b_vec = 0.75 * s_shared + 0.1 * rng.normal(size=n_fit)
    b_vec[:45] += 1.5 * s_sil[:45]
    ge.loc[fit, "B"] = b_vec
    ge.loc[fit, "R_JOINT"] = 0.85 * s_shared + 0.15 * rng.normal(size=n_fit)
    ge.loc[fit, "R_ONLY_A"] = 0.95 * s_only_a + 0.1 * rng.normal(size=n_fit)
    # R_SIL matches B on S_A (first 45 lines) and is anti-correlated on remaining 75
    r_sil_vec = np.empty(n_fit, dtype=np.float64)
    r_sil_vec[:45] = b_vec[:45] + 0.05 * rng.normal(size=45)
    r_sil_vec[45:] = -b_vec[45:] + 0.5 * rng.normal(size=n_fit - 45)
    ge.loc[fit, "R_SIL"] = r_sil_vec
    # Paralog PA also strongly matches s_shared -> MUST be excluded!
    ge.loc[fit, "PA"] = s_shared

    # Pair (X, Y): |S_X| = 39 < 40; plant perfect match on S_X only -> skipped!
    ge.loc[fit[:39], "Y"] = s_sil[:39]
    ge.loc[fit[:39], "R_SHORT"] = s_sil[:39]
    ge.loc[fit[39:], "R_SHORT"] = -ge.loc[fit[39:], "Y"]

    paralogs = pd.DataFrame({"gene": ["A"], "paralog": ["PA"], "identity": [75.0]})
    rows = pd.DataFrame(
        {
            "split": ["train", "val"],
            "model_id": ["SL0", "SL1"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL1"],
            "gene_a": ["A", "X"],
            "gene_b": ["B", "Y"],
            "label": [1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=selective,
        fit=fit,
        sl_train=["SL0"],
        sl_held=["SL1"],
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    loss.loc[fit[:45], "A"] = True  # |S_A| = 45 >= 40
    loss.loc[fit[:39], "X"] = True  # |S_X| = 39 < 40

    positions, weights, summary = second_order.reporter_sets_v2(ctx, keys, loss)
    ab_i = int(keys.index[keys["gene_a"] == "A"][0])
    xy_i = int(keys.index[keys["gene_a"] == "X"][0])

    ab_genes = {genes[p] for p in positions[ab_i]}
    assert "R_JOINT" in ab_genes
    assert "R_SIL" in ab_genes
    assert "R_ONLY_A" not in ab_genes
    assert "PA" not in ab_genes
    assert np.isclose(weights[ab_i].sum(), 1.0, atol=1e-12)
    assert np.all(weights[ab_i] > 0.0)
    assert summary["per_key"]["joint_928"][ab_i] >= 1
    assert summary["per_key"]["silenced_fdr"][ab_i] >= 1

    # |S_X| = 39 < 40 -> Source 2B skipped, and X/Y have no joint_928 reporter
    assert "R_SHORT" not in {genes[p] for p in positions[xy_i]}
    assert summary["per_key"]["silenced_fdr"][xy_i] == 0

    # Changing SL/held-out line GeneEffect never changes reporter_sets_v2
    ge2 = ge.copy()
    ge2.loc["SL0"] = 999.0
    ge2.loc["SL1"] = -999.0
    ctx2 = _make_reporter_context(
        tmp_path / "copy",
        genes=genes,
        selective=selective,
        fit=fit,
        sl_train=["SL0"],
        sl_held=["SL1"],
        gene_effect=ge2,
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    pos2, w2, _ = second_order.reporter_sets_v2(ctx2, keys, loss)
    for p1, p2, wt1, wt2 in zip(positions, pos2, weights, w2, strict=True):
        np.testing.assert_array_equal(p1, p2)
        np.testing.assert_allclose(wt1, wt2, atol=1e-12)


def test_reporters_v2_sparse_joint_matches_dense_bh_fdr_to_machine_precision(tmp_path):
    from scipy.stats import t as scipy_t

    n_fit = 130
    n_sel = 80
    sel_names = [f"S{i}" for i in range(n_sel)]
    genes = ["A", "B", "C", "D", *sel_names]
    fit = [f"F{i}" for i in range(n_fit)]
    rng = np.random.default_rng(2026)
    ge = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n_fit + 1, len(genes))),
        index=[*fit, "SL0"],
        columns=genes,
    )
    # Plant a mix of strong, borderline (passes BH only via multiple hits, not
    # Bonferroni), and sub-threshold shared signals for (A, B) and (C, D).
    sig = rng.normal(0.0, 1.0, size=n_fit)
    ge.loc[fit, "A"] = sig
    ge.loc[fit, "B"] = 0.9 * sig + 0.4 * rng.normal(size=n_fit)
    for i in range(8):
        rho_target = 0.35 - 0.025 * i  # 0.35 down to 0.175
        orth = rng.normal(size=n_fit)
        ge.loc[fit, f"S{i}"] = rho_target * sig + np.sqrt(1 - rho_target**2) * orth
    # Plant NaNs so n_obs differs across genes, including one gene below min_lines
    ge.loc[fit[:12], "A"] = np.nan
    ge.loc[fit[5:20], "S0"] = np.nan
    ge.loc[fit[:40], "S7"] = np.nan  # leaves 90 < 100 obs -> NaN in corr

    rows = pd.DataFrame(
        {
            "split": ["train", "train"],
            "model_id": ["SL0", "SL0"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL0"],
            "gene_a": ["A", "C"],
            "gene_b": ["B", "D"],
            "label": [1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=["SL0"],
        sl_held=[],
        gene_effect=ge,
        rows=rows,
        paralogs=pd.DataFrame({"gene": ["A"], "paralog": ["S1"], "identity": [70.0]}),
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    ctx.config["reporters_v2"]["top_k"] = 50
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)

    positions, weights, _ = second_order.reporter_sets_v2(ctx, keys, loss)

    # Brute-force dense reference over all valid non-excluded selective candidates
    y_fit = ge.loc[fit, genes].to_numpy(dtype=np.float64)
    min_lines = int(ctx.config["reporters_v2"]["joint_min_lines"])
    min_rho = float(ctx.config["reporters_v2"]["joint_min_rho"])
    fdr = float(ctx.config["reporters_v2"]["fdr"])
    excl_map = {"A": {"S1"}}

    for key_i, row in keys.iterrows():
        ga, gb = str(row["gene_a"]), str(row["gene_b"])
        excl = {ga, gb} | excl_map.get(ga, set()) | excl_map.get(gb, set())
        ia, ib = genes.index(ga), genes.index(gb)
        r_mins = np.full(len(genes), np.nan, dtype=np.float64)
        p_vals = np.full(len(genes), np.nan, dtype=np.float64)
        for j, g in enumerate(genes):
            if g in excl:
                continue
            xa, xb, xr = y_fit[:, ia], y_fit[:, ib], y_fit[:, j]
            ma = np.isfinite(xa) & np.isfinite(xr)
            mb = np.isfinite(xb) & np.isfinite(xr)
            na, nb = int(ma.sum()), int(mb.sum())
            if na < min_lines or nb < min_lines:
                continue
            ra = float(np.corrcoef(xa[ma], xr[ma])[0, 1])
            rb = float(np.corrcoef(xb[mb], xr[mb])[0, 1])
            r_min = min(ra, rb)
            n_eff = min(na, nb)
            r_mins[j] = r_min
            if r_min >= 1.0:
                p_vals[j] = 0.0
            elif r_min <= -1.0:
                p_vals[j] = 1.0
            else:
                t_val = r_min * np.sqrt((n_eff - 2) / (1.0 - r_min * r_min))
                p_vals[j] = float(scipy_t.sf(t_val, n_eff - 2))
        q_vals = second_order.bh_fdr(p_vals)
        keep = np.flatnonzero(
            np.isfinite(q_vals) & (q_vals < fdr) & (r_mins >= min_rho)
        )
        np.testing.assert_array_equal(positions[int(key_i)], keep)
        if len(keep):
            exp_w = r_mins[keep] / r_mins[keep].sum()
            np.testing.assert_allclose(
                weights[int(key_i)], exp_w, rtol=1e-12, atol=1e-12
            )


def test_reporters_v2_null_noise_yields_near_zero_false_positives(tmp_path):
    # 400 random selective genes on n=120 fit lines with n=45 loss lines -> BH-FDR
    # keeps false positives near 0 (in contrast to v1's uncalibrated selection).
    n_fit = 120
    n_sel = 400
    n_pairs = 25
    sel_genes = [f"S{i}" for i in range(n_sel)]
    pair_genes = [f"P{i}" for i in range(2 * n_pairs)]
    genes = [*pair_genes, *sel_genes]
    fit = [f"F{i}" for i in range(n_fit)]
    rng = np.random.default_rng(999)
    ge = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(n_fit + 1, len(genes))),
        index=[*fit, "SL0"],
        columns=genes,
    )
    rows = pd.DataFrame(
        {
            "split": ["train"] * n_pairs,
            "model_id": ["SL0"] * n_pairs,
            "design": ["combinatorial"] * n_pairs,
            "condition": ["genetic"] * n_pairs,
            "study_id": ["S0"] * n_pairs,
            "list_id": ["S0:SL0"] * n_pairs,
            "gene_a": [f"P{2 * i}" for i in range(n_pairs)],
            "gene_b": [f"P{2 * i + 1}" for i in range(n_pairs)],
            "label": [i % 2 for i in range(n_pairs)],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=sel_genes,
        fit=fit,
        sl_train=["SL0"],
        sl_held=[],
        gene_effect=ge,
        rows=rows,
        paralogs=pd.DataFrame({"gene": [], "paralog": [], "identity": []}),
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    for i in range(n_pairs):
        loss.loc[fit[:45], f"P{2 * i}"] = True

    positions_v2, _, summary_v2 = second_order.reporter_sets_v2(ctx, keys, loss)
    fp_per_pair_v2 = float(np.mean([len(p) for p in positions_v2]))
    assert fp_per_pair_v2 < 0.25
    assert summary_v2["null_false_positives_per_pair"] < 0.25
    assert "null_joint_fp_per_pair" in summary_v2
    assert "null_silenced_fp_per_pair" in summary_v2

    # Contrast: v1's uncalibrated threshold selects many false positives on null noise
    positions_v1, _, _ = second_order.reporter_sets(ctx, keys, loss)
    fp_per_pair_v1 = float(np.mean([len(p) for p in positions_v1]))
    assert fp_per_pair_v1 > 5.0


def test_reporters_v2_oracle_zeros_missing_lines_after_centring(tmp_path, monkeypatch):
    genes = ["P1", "P2", "G1", "G2", "R1", "R2"]
    fit = [f"F{i}" for i in range(110)]
    sl_train, sl_held = ["SL0"], ["SL_OK", "SL_NO_GE"]
    all_lines = [*fit, *sl_train, *sl_held]

    ge_lines = [*fit, "SL0", "SL_OK"]  # SL_NO_GE absent
    ge = pd.DataFrame(0.0, index=ge_lines, columns=genes)
    # Co-complex reporters for all three strata:
    # (P1, P2, comb=True) -> comb_paralog (stratum 0), complex 1 with R1, R2
    # (G1, G2, comb=True) -> comb_other (stratum 1), complex 2 with R1, R2
    # (G1, G2, comb=False) -> anchor (stratum 2), complex 2 with R1, R2
    paralogs = pd.DataFrame({"gene": ["P1"], "paralog": ["P2"], "identity": [75.0]})
    complexes = pd.DataFrame(
        {
            "complex_id": [1, 1, 1, 1, 2, 2, 2, 2],
            "gene": ["P1", "P2", "R1", "R2", "G1", "G2", "R1", "R2"],
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "train", "train", "val", "test"],
            "model_id": ["SL0", "SL0", "SL0", "SL_OK", "SL_OK", "SL_NO_GE"],
            "design": [
                "combinatorial",
                "combinatorial",
                "anchor",
                "combinatorial",
                "combinatorial",
                "combinatorial",
            ],
            "condition": ["genetic"] * 6,
            "study_id": ["S0"] * 6,
            "list_id": [
                "S0:SL0",
                "S0:SL0",
                "S0:SL0:anc",
                "S0:SL_OK",
                "S0:SL_OK",
                "S0:SL_NO_GE",
            ],
            "gene_a": ["P1", "G1", "G1", "P1", "G1", "P1"],
            "gene_b": ["P2", "G2", "G2", "P2", "G2", "P2"],
            "label": [1, 0, 1, 0, 1, 0],
        }
    )
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )
    # Non-zero mean on fit lines for R1, R2 so raw 0 minus pair mean != 0.
    res_dir = Path(ctx.config["out"]) / "residuals"
    res_dir.mkdir(parents=True, exist_ok=True)
    meas = pd.DataFrame(0.0, index=all_lines, columns=genes, dtype=np.float64)
    meas.loc[fit, "R1"] = np.linspace(-4.0, -2.0, len(fit))
    meas.loc[fit, "R2"] = np.linspace(-3.5, -2.5, len(fit))
    meas.loc["SL0", ["R1", "R2"]] = [-1.0, -1.0]
    meas.loc["SL_OK", ["R1", "R2"]] = [-5.0, -5.0]
    meas.loc["SL_NO_GE"] = np.nan
    lin = meas.fillna(0.0)
    lin.loc["SL_NO_GE", ["R1", "R2"]] = [-2.0, -2.0]
    meas.astype(np.float32).to_parquet(res_dir / "measured.parquet")
    lin.astype(np.float32).to_parquet(res_dir / "linear.parquet")
    lin.astype(np.float32).to_parquet(res_dir / "stack.parquet")

    monkeypatch.setattr(
        second_order,
        "natural_loss",
        lambda c, gs: pd.DataFrame(False, index=c.fit, columns=list(gs), dtype=bool),
    )

    payload = second_order.reporters_v2(ctx)
    assert set(payload["channels"]) == {
        "reporter_v2_measured",
        "reporter_v2_linear",
        "reporter_v2_stack",
    }
    assert set(payload["by_stratum"]["all"]) == {"comb_paralog", "comb_other", "anchor"}
    assert set(payload["by_stratum"]["flipping"]) == {
        "comb_paralog",
        "comb_other",
        "anchor",
    }
    assert "null_false_positives_per_pair" in payload
    assert "null_joint_fp_per_pair" in payload
    assert "null_silenced_fp_per_pair" in payload

    # Check persisted sets.npz artifact + fail-closed loader
    sets_path = Path(ctx.config["out"]) / "reporters_v2" / "sets.npz"
    assert sets_path.is_file()
    loaded_sets = second_order.load_reporter_sets(sets_path, genes)
    assert loaded_sets.has_reporters.all()
    with pytest.raises(ValueError, match="gene"):
        second_order.load_reporter_sets(sets_path, [*genes, "EXTRA"])

    # Check width-3 stratified oracle channel: zero on SL_NO_GE AFTER centring,
    # non-zero only in each pair's own stratum on SL_OK.
    chan_dir = Path(ctx.config["out"]) / "reporter_v2_measured"
    values = np.load(chan_dir / "values.npy")
    keys_saved = pd.read_parquet(chan_dir / "pairs.parquet")
    report = json.loads((chan_dir / "report.json").read_text())
    cached_lines = json.loads((chan_dir / "lines.json").read_text())

    assert values.shape == (len(ctx.sl), len(keys_saved), 3)
    assert report["width"] == 3
    assert report["lines_without_value"] == ["SL_NO_GE"]
    no_ge_idx = cached_lines.index("SL_NO_GE")
    ok_idx = cached_lines.index("SL_OK")
    assert np.all(values[no_ge_idx] == 0.0)

    strata = second_order.key_strata(keys_saved, ctx.base.reference)
    for pair_i, s_code in enumerate(strata.tolist()):
        assert values[ok_idx, pair_i, s_code] != 0.0
        for other_col in range(3):
            if other_col != s_code:
                assert values[ok_idx, pair_i, other_col] == 0.0

    # End-to-end CLI dispatch for --steps reporters_v2
    split_path = _write_split(
        tmp_path / "split_rep2.json",
        {"train": [*fit, *sl_train], "val": sl_held[:1], "test": sl_held[1:]},
    )
    monkeypatch.setattr(second_order, "load_config", lambda p: ctx.config)
    monkeypatch.setattr(second_order, "fit_context", lambda c: ctx)
    monkeypatch.setattr(
        second_order.embedding,
        "load_config",
        lambda p: {"split": str(split_path), "labels": "labels.parquet"},
    )
    assert second_order.main(["dummy.yaml", "--steps", "reporters_v2"]) == 0
    manifest = json.loads((Path(ctx.config["out"]) / "manifest.json").read_text())
    assert "reporters_v2" in manifest["steps"]
    loaded, _, missing = second_order.read_pair_channel(
        chan_dir, ctx.sl, rows, fit, split_path
    )
    assert loaded.shape == (len(ctx.sl), len(keys_saved), 3)
    assert missing == ["SL_NO_GE"]
    assert np.all(loaded[ctx.sl.index("SL_NO_GE")] == 0.0)


# ---------------------------------------------------------------------------
# Revision 2 Task 3: true contrastive natural-loss interaction (natloss_v2)
# ---------------------------------------------------------------------------


def _natloss_v2_world(
    tmp_path: Path,
    *,
    genes: list[str],
    selective: list[str],
    fit: list[str],
    sl_train: list[str],
    sl_held: list[str],
    rows: pd.DataFrame,
    paralogs: pd.DataFrame,
    complexes: pd.DataFrame,
    measured: pd.DataFrame,
    stack: pd.DataFrame,
    lineages: dict[str, str] | None = None,
    patients: dict[str, str] | None = None,
    embed_dim: int = 8,
    source_dims: tuple[int, int] = (4, 4),
    seed: int = 0,
    natloss_v2_overrides: dict[str, object] | None = None,
) -> second_order.FitContext:
    """Build a synthetic FitContext for ``natloss_v2`` tests with multi-lineage
    metadata and Wave 1 ``residuals/{measured,stack}.parquet``."""
    all_lines = [*fit, *sl_train, *sl_held]
    ctx, _ = _natloss_world(
        tmp_path,
        genes=genes,
        selective=selective,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        measured=measured,
        linear=stack,
        patients=patients,
        embed_dim=embed_dim,
        source_dims=source_dims,
        seed=seed,
    )
    if lineages is not None:
        ctx.base.models["lineage"] = [lineages.get(m, "Lung") for m in all_lines]
    else:
        default_lins = ("Lung", "Breast", "Colon", "Skin")
        ctx.base.models["lineage"] = [
            default_lins[i % len(default_lins)] for i in range(len(all_lines))
        ]
    if natloss_v2_overrides:
        ctx.config["natloss_v2"].update(natloss_v2_overrides)
    res_dir = Path(ctx.config["out"]) / "residuals"
    stack.loc[all_lines, genes].astype(np.float32).to_parquet(res_dir / "stack.parquet")
    return ctx


def test_natloss_v2_pairs_exclude_anchor_non_partner_pairs_and_enforce_multi_lineage(
    tmp_path,
):
    genes = [
        "A_OK",
        "A_ONE_LIN",
        "A_ALL_LOST",
        "A_RARE",
        "B_PAR",
        "B_CPLX",
        "B_COMB",
        "B_ANC_ONLY",
        "B_NONSEL",
    ]
    selective = [g for g in genes if g != "B_NONSEL"]
    fit = [f"F{i}" for i in range(40)]
    all_lines = [*fit, "SL0", "SL1"]
    zeros = pd.DataFrame(0.0, index=all_lines, columns=genes)

    # 4 OncoTree lineages across the 40 fit lines (10 lines each).
    lineages = {m: f"Lin{i // 10}" for i, m in enumerate(fit)}
    lineages["SL0"] = "Lin0"
    lineages["SL1"] = "Lin1"

    paralogs = pd.DataFrame(
        {
            "gene": ["A_OK", "A_ONE_LIN", "A_ALL_LOST", "A_RARE", "A_OK"],
            "paralog": ["B_PAR", "B_PAR", "B_PAR", "B_PAR", "B_NONSEL"],
            "identity": [80.0] * 5,
        }
    )
    complexes = pd.DataFrame(
        {
            "complex_id": [1, 1, 1],
            "gene": ["A_OK", "B_CPLX", "B_NONSEL"],
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "val", "val"],
            "model_id": ["SL0", "SL0", "SL1", "SL1"],
            "design": ["combinatorial", "anchor", "anchor", "anchor"],
            "condition": ["genetic"] * 4,
            "study_id": ["S0"] * 4,
            "list_id": ["S0:SL0", "S0:SL0:a", "S0:SL1:a", "S0:SL1:d"],
            "gene_a": ["A_OK", "A_OK", "A_OK", "drug:olaparib"],
            "gene_b": ["B_COMB", "B_ANC_ONLY", "B_PAR", "B_COMB"],
            "label": [1, 0, 1, 0],
        }
    )
    ctx = _natloss_v2_world(
        tmp_path,
        genes=genes,
        selective=selective,
        fit=fit,
        sl_train=["SL0"],
        sl_held=["SL1"],
        rows=rows,
        paralogs=paralogs,
        complexes=complexes,
        measured=zeros,
        stack=zeros,
        lineages=lineages,
        natloss_v2_overrides={
            "min_loss_lines": 8,
            "min_loss_lineages": 3,
            "min_intact_lines": 8,
        },
    )
    keys, _ = second_order.pair_keys(rows)
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    # A_OK: lost in 12 lines across 3 lineages (Lin0/1/2), 28 intact >= 8
    loss.loc[fit[0:4] + fit[10:14] + fit[20:24], "A_OK"] = True
    # B_COMB: also eligible A (12 lost, 3 lineages, 28 intact) -> reverse comb pair
    loss.loc[fit[0:4] + fit[10:14] + fit[20:24], "B_COMB"] = True
    # A_ONE_LIN: lost in 10 lines, all in Lin0 (1 lineage < 3) -> EXCLUDED
    loss.loc[fit[0:10], "A_ONE_LIN"] = True
    # A_ALL_LOST: lost in 35 lines across 4 lineages, only 5 intact < 8 -> EXCLUDED
    loss.loc[fit[:35], "A_ALL_LOST"] = True
    # A_RARE: lost in 6 lines across 3 lineages (6 < 8) -> EXCLUDED
    loss.loc[fit[0:2] + fit[10:12] + fit[20:22], "A_RARE"] = True

    pair_a, pair_b = second_order.natloss_pairs_v2(ctx, keys, loss)
    assert pair_a.dtype == np.int64 and pair_b.dtype == np.int64
    pos_pairs = list(zip(pair_a.tolist(), pair_b.tolist(), strict=True))
    assert pos_pairs == sorted(set(pos_pairs))
    named = {(genes[a], genes[b]) for a, b in pos_pairs}
    # Included: paralog (A_OK, B_PAR), complex (A_OK, B_CPLX), combinatorial
    # (A_OK, B_COMB) & reverse.
    # Excluded: genome-wide anchor-only (A_OK, B_ANC_ONLY), single-lineage A_ONE_LIN,
    # all-lost A_ALL_LOST, rare A_RARE, non-selective B_NONSEL, drug:olaparib.
    assert named == {
        ("A_OK", "B_PAR"),
        ("A_OK", "B_CPLX"),
        ("A_OK", "B_COMB"),
        ("B_COMB", "A_OK"),
    }


def test_natloss_v2_does_not_recenter_holdout_targets(tmp_path):
    genes = ["A", "B", "C"]
    fit = [f"F{i}" for i in range(24)]
    all_lines = [*fit, "SL0", "SL1"]
    rng = np.random.default_rng(707)

    measured = pd.DataFrame(
        rng.normal(0.0, 1.0, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    stack = pd.DataFrame(
        rng.normal(0.0, 0.5, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "val"],
            "model_id": ["SL0", "SL1"],
            "design": ["combinatorial", "combinatorial"],
            "condition": ["genetic", "genetic"],
            "study_id": ["S0", "S0"],
            "list_id": ["S0:SL0", "S0:SL1"],
            "gene_a": ["A", "A"],
            "gene_b": ["B", "B"],
            "label": [1, 0],
        }
    )
    paralogs = pd.DataFrame({"gene": ["A"], "paralog": ["C"], "identity": [75.0]})
    ctx = _natloss_v2_world(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=["SL0"],
        sl_held=["SL1"],
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        measured=measured,
        stack=stack,
        natloss_v2_overrides={
            "rank": 4,
            "min_loss_lines": 4,
            "min_loss_lineages": 2,
            "min_intact_lines": 4,
            "holdout_folds": 4,
        },
    )
    holdout = second_order.natloss_holdout(
        ctx, n_folds=int(ctx.config["natloss_v2"]["holdout_folds"])
    )
    holdout_set = set(holdout)
    train_lines = [m for m in fit if m not in holdout_set]

    # Add a large constant shift (+5.0) to holdout measured values for B:
    # if holdout targets were recentered on holdout, that shift would disappear!
    measured.loc[holdout, "B"] = measured.loc[holdout, "B"] + 5.0
    # Put a NaN on one holdout line for B to verify NaNs stay NaN (not filled).
    measured.loc[holdout[0], "B"] = np.nan
    res_dir = Path(ctx.config["out"]) / "residuals"
    measured.loc[all_lines, genes].astype(np.float32).to_parquet(
        res_dir / "measured.parquet"
    )

    # Plant different loss rates on train (6/18 = 1/3) vs holdout (5/6).
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    loss.loc[train_lines[:6], "A"] = True
    loss.loc[holdout[:5], "A"] = True

    data = second_order.natloss_contrast_examples(ctx, loss, holdout)
    assert list(data.lines) == fit
    assert data.is_holdout.sum() == len(holdout)

    # l_bar_a must equal training-side loss rate ONLY (6/18 = 1/3), NOT overall (11/24)
    # and NOT holdout (5/6).
    a_loc = int(data.pair_a_local[0])
    expected_l_bar = 6.0 / len(train_lines)
    np.testing.assert_allclose(float(data.l_bar_a[a_loc]), expected_l_bar, rtol=1e-6)

    # l_tilde_a and weight_a on holdout lines use the training-side l_bar_a ONLY.
    ho_mask = data.is_holdout
    lost_ho = loss.loc[fit, "A"].to_numpy(dtype=bool)[ho_mask]
    np.testing.assert_allclose(
        data.l_tilde_a[ho_mask, a_loc],
        lost_ho.astype(np.float32) - expected_l_bar,
        rtol=1e-6,
        atol=1e-6,
    )
    expected_w_ho = np.where(
        lost_ho, 0.5 / expected_l_bar, 0.5 / (1.0 - expected_l_bar)
    )
    np.testing.assert_allclose(
        data.weight_a[ho_mask, a_loc], expected_w_ho, rtol=1e-6, atol=1e-6
    )

    # Holdout target e_B(c) == measured - stack exactly (no holdout-side recentering!)
    b_pos = genes.index("B")
    b_loc = int(np.flatnonzero(data.b_genes == b_pos)[0])
    meas_f32 = measured.loc[fit, "B"].to_numpy(dtype=np.float32)
    stack_f32 = stack.loc[fit, "B"].to_numpy(dtype=np.float32)
    expected_e_b = meas_f32 - stack_f32
    assert np.isnan(data.e_b[fit.index(holdout[0]), b_loc])
    finite = np.isfinite(expected_e_b)
    np.testing.assert_allclose(
        data.e_b[finite, b_loc], expected_e_b[finite], rtol=1e-6, atol=1e-6
    )
    # Mean of holdout e_B retains the +5.0 shift (not centered to 0).
    ho_valid = ho_mask & np.isfinite(data.e_b[:, b_loc])
    assert float(data.e_b[ho_valid, b_loc].mean()) > 3.0


def _plant_contrastive_world(
    tmp_path: Path, *, with_interaction: bool, seed: int = 808
) -> tuple[second_order.FitContext, pd.DataFrame]:
    """Synthetic world with 96 fit lines, 8 A genes paired with 16 dedicated B
    genes (2 B partners per A, no cross-A interference on intact lines), strong
    first-order B-only slope ``<gamma_B, h_c>``, and optional planted second-order
    contrastive interaction ``lost_A * (alpha_AB + <beta_AB, h_c>)``."""
    a_genes = [f"A{i}" for i in range(8)]
    b_genes = [f"B{i}" for i in range(16)]
    extra_genes = ["U0", "U1"]
    genes = [*a_genes, *b_genes, *extra_genes]
    fit = [f"F{i}" for i in range(96)]
    sl_train = ["SL0", "SL1"]
    sl_held = ["SL2", "SL3"]
    all_lines = [*fit, *sl_train, *sl_held]
    zeros = pd.DataFrame(0.0, index=all_lines, columns=genes)

    # Each A_k has two dedicated paralog partners B_{2k}, B_{2k+1}.
    pair_a_names = [a_genes[k] for k in range(8) for _ in range(2)]
    pair_b_names = [b_genes[2 * k + j] for k in range(8) for j in range(2)]
    b_to_a = dict(zip(pair_b_names, pair_a_names, strict=True))
    paralogs = pd.DataFrame(
        {
            "gene": pair_a_names,
            "paralog": pair_b_names,
            "identity": [75.0] * len(pair_a_names),
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train", "train", "train", "val", "test"],
            "model_id": ["SL0", "SL0", "SL1", "SL2", "SL3"],
            "design": [
                "combinatorial",
                "combinatorial",
                "anchor",
                "anchor",
                "anchor",
            ],
            "condition": ["genetic"] * 5,
            "study_id": ["S0"] * 5,
            "list_id": ["S0:SL0", "S0:SL0", "S0:SL1", "S0:SL2", "S0:SL3"],
            "gene_a": ["A0", "U0", "A0", "B0", "drug:olaparib"],
            "gene_b": ["B0", "U1", "B0", "A0", "B0"],
            "label": [1, 0, 1, 1, 0],
        }
    )
    ctx = _natloss_v2_world(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        measured=zeros,
        stack=zeros,
        embed_dim=8,
        source_dims=(4, 4),
        seed=seed,
        natloss_v2_overrides={
            "width": 32,
            "hidden": 64,
            "rank": 4,
            "min_loss_lines": 10,
            "min_loss_lineages": 3,
            "min_intact_lines": 10,
            "holdout_folds": 4,
            "batch": 32,
            "learning_rate": 5e-3,
            "weight_decay": 0.01,
            "max_epochs": 40,
            "patience": 5,
        },
    )

    holdout = second_order.natloss_holdout(
        ctx, n_folds=int(ctx.config["natloss_v2"]["holdout_folds"])
    )
    holdout_set = set(holdout)
    train_lines = [m for m in fit if m not in holdout_set]

    rng = np.random.default_rng(seed + 1)
    # Each A_k is lost in ~40% of both train and holdout lines across all 4 lineages.
    loss = pd.DataFrame(False, index=fit, columns=genes, dtype=bool)
    for k, a_gene in enumerate(a_genes):
        tr_idx = rng.choice(
            len(train_lines), size=int(0.4 * len(train_lines)), replace=False
        )
        ho_idx = rng.choice(len(holdout), size=int(0.4 * len(holdout)), replace=False)
        for idx in tr_idx.tolist():
            loss.loc[train_lines[idx], a_gene] = True
        for idx in ho_idx.tolist():
            loss.loc[holdout[idx], a_gene] = True

    states = second_order.line_states(ctx, rank=int(ctx.config["natloss_v2"]["rank"]))
    h_fit = states.loc[fit].to_numpy(dtype=np.float64)  # (96, 4)

    v1, p1 = ctx.data.sources["source_a"]
    v2, p2 = ctx.data.sources["source_b"]
    feat = (v1.numpy() * p1.numpy()[:, None] + v2.numpy() * p2.numpy()[:, None]).astype(
        np.float64
    )
    w_gamma = rng.normal(0.0, 1.2, size=(4, 4))
    w_a = rng.normal(0.0, 1.0, size=(4, 4))
    w_b = rng.normal(0.0, 1.0, size=(4, 4))
    w_ab = rng.normal(0.0, 1.0, size=(4, 4))
    w_alpha = rng.normal(0.0, 0.5, size=4)
    gene_pos = {g: i for i, g in enumerate(genes)}

    stack = pd.DataFrame(
        rng.normal(0.0, 0.3, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    measured = pd.DataFrame(
        stack.to_numpy(dtype=np.float64)
        + rng.normal(0.0, 0.08, size=(len(all_lines), len(genes))),
        index=all_lines,
        columns=genes,
    )
    for li, m in enumerate(fit):
        for b_g in b_genes:
            vb = feat[gene_pos[b_g]]
            # Strong first-order B-only main effect present in EVERY line
            main_b = float(np.dot(w_gamma @ vb, h_fit[li]))
            inter = 0.0
            a_g = b_to_a[b_g]
            if with_interaction and bool(loss.loc[m, a_g]):
                va = feat[gene_pos[a_g]]
                alpha_ab = float(np.dot(w_alpha, va * vb))
                beta_ab = w_a @ va + w_b @ vb + w_ab @ (va * vb)
                inter = alpha_ab + float(np.dot(beta_ab, h_fit[li]))
            measured.loc[m, b_g] = (
                float(stack.loc[m, b_g]) + main_b + inter + float(rng.normal(0.0, 0.08))
            )

    res_dir = Path(ctx.config["out"]) / "residuals"
    measured.loc[all_lines, genes].astype(np.float32).to_parquet(
        res_dir / "measured.parquet"
    )
    stack.loc[all_lines, genes].astype(np.float32).to_parquet(res_dir / "stack.parquet")
    return ctx, loss


def test_natloss_v2_recovers_planted_contrastive_slope_and_ignores_first_order_b_effect(
    tmp_path,
):
    import torch

    # Case 1: Strong first-order B-only slope PLUS planted contrastive interaction.
    ctx_sig, loss_sig = _plant_contrastive_world(
        tmp_path / "signal", with_interaction=True, seed=808
    )
    settings_sig = ctx_sig.config["natloss_v2"]
    holdout_sig = second_order.natloss_holdout(
        ctx_sig, n_folds=int(settings_sig["holdout_folds"])
    )
    states_sig = second_order.line_states(ctx_sig, rank=int(settings_sig["rank"]))
    data_sig = second_order.natloss_contrast_examples(ctx_sig, loss_sig, holdout_sig)
    sources_sig = second_order.natloss_sources(ctx_sig)

    model_true, rep_true = second_order.fit_natloss_v2(
        data_sig,
        states_sig,
        sources_sig,
        settings_sig,
        shuffled=False,
        seed=0,
        device=torch.device("cpu"),
    )
    _, rep_shuf = second_order.fit_natloss_v2(
        data_sig,
        states_sig,
        sources_sig,
        settings_sig,
        shuffled=True,
        seed=0,
        device=torch.device("cpu"),
    )
    assert rep_true["interaction_zero_ratio"] < 0.5
    assert rep_true["interaction_pearson"] > 0.5
    assert rep_true["interaction_spearman"] > 0.5
    assert rep_true["raw_sd"] > 0.1
    # Shuffled control keeps B's main effect intact (overall_zero_ratio < 0.9)
    # while breaking the pair interaction.
    assert rep_shuf["interaction_zero_ratio"] > rep_true["interaction_zero_ratio"] + 0.3
    assert rep_true["interaction_pearson"] > rep_shuf["interaction_pearson"] + 0.3

    # Case 2: Pure first-order B-only world (no second-order interaction) ->
    # gamma absorbs the B-only slope, beta stays near 0.
    ctx_main, loss_main = _plant_contrastive_world(
        tmp_path / "main_only", with_interaction=False, seed=809
    )
    settings_main = ctx_main.config["natloss_v2"]
    holdout_main = second_order.natloss_holdout(
        ctx_main, n_folds=int(settings_main["holdout_folds"])
    )
    states_main = second_order.line_states(ctx_main, rank=int(settings_main["rank"]))
    data_main = second_order.natloss_contrast_examples(
        ctx_main, loss_main, holdout_main
    )
    sources_main = second_order.natloss_sources(ctx_main)

    model_main, rep_main = second_order.fit_natloss_v2(
        data_main,
        states_main,
        sources_main,
        settings_main,
        shuffled=False,
        seed=0,
        device=torch.device("cpu"),
    )
    # Overall model explains the strong first-order B-only slope well,
    # while beta produces near-zero interaction predictions.
    assert rep_main["overall_zero_ratio"] < 0.3
    assert rep_main["interaction_zero_ratio"] >= 0.9
    with torch.no_grad():
        a_t = torch.as_tensor(data_main.pair_a, dtype=torch.long)
        b_t = torch.as_tensor(data_main.pair_b, dtype=torch.long)
        beta_norm_main = float(model_main.beta(a_t, b_t).abs().mean().item())
        beta_norm_sig = float(
            model_true.beta(
                torch.as_tensor(data_sig.pair_a, dtype=torch.long),
                torch.as_tensor(data_sig.pair_b, dtype=torch.long),
            )
            .abs()
            .mean()
            .item()
        )
    assert beta_norm_main < 0.25 * beta_norm_sig


def test_natloss_v2_channel_is_stratified_and_symmetric_on_combinatorial_rows(
    tmp_path, monkeypatch
):
    import torch

    ctx, loss = _plant_contrastive_world(
        tmp_path / "chan", with_interaction=True, seed=909
    )
    split_path = _write_split(
        tmp_path / "split_natloss_v2.json",
        {"train": [*ctx.fit, *ctx.training], "val": ["SL2"], "test": ["SL3"]},
    )
    monkeypatch.setattr(
        second_order,
        "natural_loss",
        lambda c, gs: loss.reindex(columns=list(gs), fill_value=False),
    )
    monkeypatch.setattr(second_order, "load_config", lambda p: ctx.config)
    monkeypatch.setattr(second_order, "fit_context", lambda c: ctx)
    monkeypatch.setattr(
        second_order.embedding,
        "load_config",
        lambda p: {"split": str(split_path), "labels": "labels.parquet"},
    )

    # Verify NatlossContrastModel.beta is directional in general.
    torch.manual_seed(0)
    probe = second_order.NatlossContrastModel(
        ctx.data.sources, width=16, hidden=32, rank=4
    )
    assert not torch.allclose(
        probe.beta(torch.tensor([0]), torch.tensor([4])),
        probe.beta(torch.tensor([4]), torch.tensor([0])),
    )

    assert (
        second_order.main(["dummy.yaml", "--steps", "natloss_v2", "--device", "cpu"])
        == 0
    )

    out_dir = Path(ctx.config["out"])
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert "natloss_v2" in manifest["steps"]
    payload = manifest["steps"]["natloss_v2"]
    for req_key in (
        "interaction_zero_ratio",
        "interaction_pearson",
        "interaction_spearman",
        "raw_sd",
        "shuffled_interaction_zero_ratio",
        "shuffled_interaction_pearson",
        "shuffled_interaction_spearman",
        "shuffled_raw_sd",
        "pairs",
        "a_genes",
        "holdout_lines",
        "sd",
        "strata",
    ):
        assert req_key in payload

    chan_dir = out_dir / "natloss_contrast_v2"
    values = np.load(chan_dir / "values.npy").astype(np.float64)
    keys = pd.read_parquet(chan_dir / "pairs.parquet")
    report = json.loads((chan_dir / "report.json").read_text())

    assert values.shape == (len(ctx.sl), len(keys), 3)
    assert report["width"] == 3
    assert report["centring"] == "fit"
    assert report["lines_without_value"] == []
    assert report["strata"] == [0, 1, 2]

    def key_row(ga: str, gb: str, comb: bool) -> int:
        matches = keys.index[
            (keys["gene_a"] == ga)
            & (keys["gene_b"] == gb)
            & (keys["combinatorial"] == comb)
        ].tolist()
        assert len(matches) == 1
        return int(matches[0])

    # (A0, B0, comb=True) -> comb_paralog (stratum 0)
    # (U0, U1, comb=True) -> comb_other (stratum 1)
    # (A0, B0, comb=False) & (B0, A0, comb=False) -> anchor (stratum 2)
    # (drug:olaparib, B0, comb=False) -> zero everywhere
    comb_par_i = key_row("A0", "B0", True)
    comb_oth_i = key_row("U0", "U1", True)
    anc_ab_i = key_row("A0", "B0", False)
    anc_ba_i = key_row("B0", "A0", False)
    drug_i = key_row("drug:olaparib", "B0", False)

    # Stratum isolation
    assert np.any(values[:, comb_par_i, 0] != 0.0)
    assert np.all(values[:, comb_par_i, 1:] == 0.0)
    assert np.any(values[:, comb_oth_i, 1] != 0.0)
    assert np.all(values[:, comb_oth_i, [0, 2]] == 0.0)
    assert np.any(values[:, anc_ab_i, 2] != 0.0)
    assert np.all(values[:, anc_ab_i, :2] == 0.0)
    assert np.all(values[:, drug_i, :] == 0.0)

    # Anchor rows are directional
    assert not np.allclose(values[:, anc_ab_i, 2], values[:, anc_ba_i, 2], atol=1e-2)

    # Combinatorial row (rescaled by its stratum SD) equals the exact symmetric average
    # of both anchor directions (rescaled by anchor stratum SD).
    sd_par = float(report["stratum_sd"]["0"][0])
    sd_anc = float(report["stratum_sd"]["2"][0])
    np.testing.assert_allclose(
        values[:, comb_par_i, 0] * sd_par,
        0.5 * (values[:, anc_ab_i, 2] + values[:, anc_ba_i, 2]) * sd_anc,
        rtol=1e-2,
        atol=1e-2,
    )

    # Fail-closed reader round-trip
    loaded, _, missing = second_order.read_pair_channel(
        chan_dir, ctx.sl, ctx.data.rows, ctx.fit, split_path
    )
    assert missing == []
    assert loaded.shape == (len(ctx.sl), len(keys), 3)


# ---------------------------------------------------------------------------
# Revision 2 Task 4: Wave-1-coupled non-collinear DNA partner-loss (dna_gated_v2)
# ---------------------------------------------------------------------------


def _write_dna_gated_v2_inputs(
    ctx: second_order.FitContext,
    *,
    stack: pd.DataFrame,
    measured: pd.DataFrame,
    positions: list[np.ndarray],
    weights: list[np.ndarray],
) -> Path:
    out_dir = Path(ctx.config["out"])
    res_dir = out_dir / "residuals"
    res_dir.mkdir(parents=True, exist_ok=True)
    genes = list(ctx.definitions.genes)
    stack[genes].astype(np.float32).to_parquet(res_dir / "stack.parquet")
    measured[genes].astype(np.float32).to_parquet(res_dir / "measured.parquet")
    padded = second_order.pad_reporter_sets(positions, weights)
    sets_path = out_dir / "reporters_v2" / "sets.npz"
    second_order.save_reporter_sets(sets_path, padded, genes)
    return sets_path


def test_dna_gated_v2_zeros_non_paralog_and_anchor_rows_and_drops_all_other_lost(
    tmp_path, monkeypatch
):
    genes = ["A", "B", "P1", "P2", "C", "D", "R1"]
    fit = ["F0", "F1"]
    sl_train = ["SL_NONE", "SL_MUT", "SL_CN", "SL_SIL"]
    sl_held = ["SL_NODNA", "SL_ALL"]
    all_lines = [*fit, *sl_train, *sl_held]

    # (A, B) are paralogs of each other AND share 3rd paralogs P1, P2.
    # (C, D) are NOT paralogs of each other, even though C has paralog P1.
    paralogs = pd.DataFrame(
        {
            "gene": ["A", "B", "A", "B", "C"],
            "paralog": ["B", "A", "P1", "P2", "P1"],
            "identity": [80.0, 80.0, 70.0, 70.0, 70.0],
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train"] * 4 + ["val", "test"] + ["train", "train", "val"],
            "model_id": [
                "SL_NONE",
                "SL_MUT",
                "SL_CN",
                "SL_SIL",
                "SL_NODNA",
                "SL_ALL",
                "SL_NONE",
                "SL_MUT",
                "SL_NODNA",
            ],
            "design": [
                "combinatorial",
                "combinatorial",
                "combinatorial",
                "combinatorial",
                "combinatorial",
                "combinatorial",
                "combinatorial",
                "anchor",
                "anchor",
            ],
            "condition": ["genetic"] * 9,
            "study_id": ["S0"] * 9,
            "list_id": [f"S0:L{i}" for i in range(9)],
            "gene_a": ["A", "A", "A", "A", "A", "A", "C", "A", "drug:x"],
            "gene_b": ["B", "B", "B", "B", "B", "B", "D", "B", "B"],
            "label": [0, 1, 1, 1, 1, 1, 0, 1, 0],
        }
    )
    ge = pd.DataFrame(0.0, index=all_lines, columns=genes)
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )

    gil = Path(ctx.config["gene_in_line"])
    wide_active = np.column_stack([np.full(len(genes), 2.0), np.zeros(len(genes))])
    wide_p1_sil = wide_active.copy()
    wide_p1_sil[genes.index("P1"), 1] = 1.0
    wide_all_sil = wide_active.copy()
    wide_all_sil[[genes.index("P1"), genes.index("P2")], 1] = 1.0
    _write_gil_cache(
        gil,
        "wide_expression",
        genes,
        {
            "SL_NONE": wide_active,
            "SL_MUT": wide_active,
            "SL_CN": wide_active,
            "SL_SIL": wide_p1_sil,
            "SL_NODNA": wide_p1_sil,
            "SL_ALL": wide_all_sil,
        },
    )
    zero_dna = np.zeros((len(genes), 2), dtype=np.float16)
    mut_p1 = zero_dna.copy()
    mut_p1[genes.index("P1"), 0] = 1.0
    cn_p2 = zero_dna.copy()
    cn_p2[genes.index("P2"), 1] = 1.0
    _write_gil_cache(
        gil,
        "depmap_mutation",
        genes,
        {
            "SL_NONE": zero_dna,
            "SL_MUT": mut_p1,
            "SL_CN": zero_dna,
            "SL_SIL": zero_dna,
            # SL_NODNA absent -> falls back to expression silencing with no DNA mask
            "SL_ALL": zero_dna,
        },
    )
    _write_gil_cache(
        gil,
        "depmap_copy_number",
        genes,
        {
            "SL_NONE": zero_dna,
            "SL_MUT": zero_dna,
            "SL_CN": cn_p2,
            "SL_SIL": zero_dna,
            "SL_ALL": zero_dna,
        },
    )

    keys, _ = second_order.pair_keys(rows)
    r1_pos = genes.index("R1")
    # Assign reporter R1 to EVERY pair (including comb_other and anchor) to prove
    # dna_gated_v2 strictly restricts output to comb_paralog.
    positions = [np.array([r1_pos], dtype=np.int64) for _ in range(len(keys))]
    weights = [np.array([1.0], dtype=np.float64) for _ in range(len(keys))]

    stack_res = pd.DataFrame(0.0, index=all_lines, columns=genes)
    meas_res = pd.DataFrame(0.0, index=all_lines, columns=genes)
    for line, r_val in (
        ("SL_NONE", -1.0),
        ("SL_MUT", -2.0),
        ("SL_CN", -3.0),
        ("SL_SIL", -4.0),
        ("SL_NODNA", -4.0),
        ("SL_ALL", -5.0),
    ):
        stack_res.loc[line, "R1"] = r_val
        meas_res.loc[line, "R1"] = r_val * 1.5

    # Fail-closed when reporters_v2/sets.npz is missing
    res_dir = Path(ctx.config["out"]) / "residuals"
    res_dir.mkdir(parents=True, exist_ok=True)
    stack_res[genes].astype(np.float32).to_parquet(res_dir / "stack.parquet")
    meas_res[genes].astype(np.float32).to_parquet(res_dir / "measured.parquet")
    with pytest.raises(FileNotFoundError, match="sets.npz"):
        second_order.dna_gated_v2(ctx)

    # Fail-closed when gene axis mismatches
    bad_sets_path = Path(ctx.config["out"]) / "reporters_v2" / "sets.npz"
    second_order.save_reporter_sets(
        bad_sets_path,
        second_order.pad_reporter_sets(positions, weights),
        list(reversed(genes)),
    )
    with pytest.raises(ValueError, match="gene axis mismatch"):
        second_order.dna_gated_v2(ctx)

    # Fail-closed when reporter sets pair count mismatches keys
    second_order.save_reporter_sets(
        bad_sets_path,
        second_order.pad_reporter_sets(positions[:-1], weights[:-1]),
        genes,
    )
    with pytest.raises(ValueError, match="reporter sets length"):
        second_order.dna_gated_v2(ctx)

    # Write valid inputs and dispatch end to end via CLI --steps dna_gated_v2
    _write_dna_gated_v2_inputs(
        ctx,
        stack=stack_res,
        measured=meas_res,
        positions=positions,
        weights=weights,
    )
    split_path = _write_split(
        tmp_path / "split_dna_gated_v2.json",
        {"train": [*fit, *sl_train], "val": sl_held[:1], "test": sl_held[1:]},
    )
    monkeypatch.setattr(second_order, "load_config", lambda p: ctx.config)
    monkeypatch.setattr(second_order, "fit_context", lambda c: ctx)
    monkeypatch.setattr(
        second_order.embedding,
        "load_config",
        lambda p: {"split": str(split_path), "labels": "labels.parquet"},
    )
    assert second_order.main(["dummy.yaml", "--steps", "dna_gated_v2"]) == 0

    out_dir = Path(ctx.config["out"])
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert "dna_gated_v2" in manifest["steps"]
    payload = manifest["steps"]["dna_gated_v2"]
    assert payload["comb_paralog_pairs"] == 1
    assert payload["comb_paralog_with_other_paralog"] == 1
    assert payload["comb_paralog_with_reporters"] == 1
    assert payload["comb_paralog_coupled_eligible"] == 1

    def key_row(ga: str, gb: str, comb: bool) -> int:
        matches = keys.index[
            (keys["gene_a"] == ga)
            & (keys["gene_b"] == gb)
            & (keys["combinatorial"] == comb)
        ].tolist()
        assert len(matches) == 1
        return int(matches[0])

    comb_par_i = key_row("A", "B", True)
    comb_oth_i = key_row("C", "D", True)
    anc_par_i = key_row("A", "B", False)
    anc_drug_i = key_row("drug:x", "B", False)

    for chan_name in ("dna_gated_v2_stack", "dna_gated_v2_oracle"):
        chan_dir = out_dir / chan_name
        values = np.load(chan_dir / "values.npy").astype(np.float64)
        report = json.loads((chan_dir / "report.json").read_text())

        # Width is strictly 2 (all_other_lost dropped; comb_paralog only)
        assert values.shape == (len(ctx.sl), len(keys), 2)
        assert report["width"] == 2
        assert report["columns"] == ["frac_other_lost", "rep_mean_x_frac_other_lost"]
        assert report["centring"] == "training"
        assert report["strata"] == [0]
        assert report["lines_without_value"] == []

        # Non-paralog combinatorial and anchor rows (even paralog anchor!) are 0
        assert np.all(values[:, comb_oth_i, :] == 0.0)
        assert np.all(values[:, anc_par_i, :] == 0.0)
        assert np.all(values[:, anc_drug_i, :] == 0.0)

        # comb_paralog row varies in BOTH columns
        assert np.any(values[:, comb_par_i, 0] != 0.0)
        assert np.any(values[:, comb_par_i, 1] != 0.0)

        # SL_NODNA (no DNA files, same silencing & reporter as SL_SIL) matches SL_SIL
        idx_sil = ctx.sl.index("SL_SIL")
        idx_nodna = ctx.sl.index("SL_NODNA")
        np.testing.assert_allclose(
            values[idx_nodna, comb_par_i, :],
            values[idx_sil, comb_par_i, :],
            atol=1e-3,
        )

        # SL_MUT, SL_CN, SL_SIL all have frac_other_lost = 0.5 > SL_NONE (0.0),
        # and SL_ALL has frac_other_lost = 1.0 > SL_MUT (0.5).
        idx_none = ctx.sl.index("SL_NONE")
        idx_mut = ctx.sl.index("SL_MUT")
        idx_cn = ctx.sl.index("SL_CN")
        idx_all = ctx.sl.index("SL_ALL")
        assert values[idx_all, comb_par_i, 0] > values[idx_mut, comb_par_i, 0]
        assert values[idx_mut, comb_par_i, 0] > values[idx_none, comb_par_i, 0]
        assert np.isclose(
            values[idx_mut, comb_par_i, 0], values[idx_cn, comb_par_i, 0], atol=1e-3
        )

        # Fail-closed reader round-trip
        loaded, _, missing = second_order.read_pair_channel(
            chan_dir, ctx.sl, ctx.data.rows, ctx.fit, split_path
        )
        assert missing == []
        assert loaded.shape == (len(ctx.sl), len(keys), 2)


def test_dna_gated_v2_couples_clean_reporter_essentiality_with_dna_partner_loss(
    tmp_path,
):
    genes = ["A", "B", "P1", "R1"]
    fit = ["F0", "F1"]
    sl_train = [
        "SL_ZERO_LOW",
        "SL_ZERO_HIGH",
        "SL_LOSS_LOW",
        "SL_LOSS_HIGH",
    ]
    sl_held = ["SL_HELD_SYM"]
    all_lines = [*fit, *sl_train, *sl_held]

    paralogs = pd.DataFrame(
        {
            "gene": ["A", "B", "A"],
            "paralog": ["B", "A", "P1"],
            "identity": [80.0, 80.0, 75.0],
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train"] * 4 + ["val", "val"],
            "model_id": [*sl_train, "SL_HELD_SYM", "SL_HELD_SYM"],
            "design": ["combinatorial"] * 6,
            "condition": ["genetic"] * 6,
            "study_id": ["S0"] * 6,
            "list_id": [f"S0:L{i}" for i in range(6)],
            "gene_a": ["A", "B", "A", "B", "A", "B"],
            "gene_b": ["B", "A", "B", "A", "B", "A"],
            "label": [0, 0, 0, 1, 1, 1],
        }
    )
    ge = pd.DataFrame(0.0, index=all_lines, columns=genes)
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )

    gil = Path(ctx.config["gene_in_line"])
    wide_active = np.column_stack([np.full(len(genes), 2.0), np.zeros(len(genes))])
    _write_gil_cache(
        gil,
        "wide_expression",
        genes,
        {m: wide_active for m in [*sl_train, *sl_held]},
    )
    zero_dna = np.zeros((len(genes), 2), dtype=np.float16)
    mut_p1 = zero_dna.copy()
    mut_p1[genes.index("P1"), 0] = 1.0
    _write_gil_cache(
        gil,
        "depmap_mutation",
        genes,
        {
            "SL_ZERO_LOW": zero_dna,
            "SL_ZERO_HIGH": zero_dna,
            "SL_LOSS_LOW": mut_p1,
            "SL_LOSS_HIGH": mut_p1,
            "SL_HELD_SYM": mut_p1,
        },
    )

    # Strong reporter essentiality = negative residual (-4.0 -> rep_mean = +4.0).
    stack_res = pd.DataFrame(0.0, index=all_lines, columns=genes)
    stack_res.loc["SL_ZERO_LOW", "R1"] = 0.0
    stack_res.loc["SL_ZERO_HIGH", "R1"] = -4.0  # strong essentiality, but frac == 0
    stack_res.loc["SL_LOSS_LOW", "R1"] = 0.0  # frac == 1, but zero essentiality
    stack_res.loc["SL_LOSS_HIGH", "R1"] = -4.0  # both high -> coupled == +4.0
    stack_res.loc["SL_HELD_SYM", "R1"] = -2.0

    keys, _ = second_order.pair_keys(rows)
    assert len(keys) == 1
    _write_dna_gated_v2_inputs(
        ctx,
        stack=stack_res,
        measured=stack_res,
        positions=[np.array([genes.index("R1")], dtype=np.int64)],
        weights=[np.array([1.0], dtype=np.float64)],
    )

    split_path = _write_split(
        tmp_path / "split_couple.json",
        {"train": [*fit, *sl_train], "val": sl_held, "test": []},
    )
    _make_manifest(Path(ctx.config["out"]), split_path, fit)
    second_order.dna_gated_v2(ctx)

    chan_dir = Path(ctx.config["out"]) / "dna_gated_v2_stack"
    loaded, row_pos, missing = second_order.read_pair_channel(
        chan_dir, ctx.sl, rows, fit, split_path
    )
    assert missing == []
    assert loaded.shape == (len(ctx.sl), 1, 2)
    vals = loaded[:, 0, :].astype(np.float64)

    # Symmetry for (A, B) vs (B, A) on combinatorial rows
    assert row_pos[4] == row_pos[5] == 0
    np.testing.assert_array_equal(loaded[:, row_pos[4], :], loaded[:, row_pos[5], :])

    i_zl = ctx.sl.index("SL_ZERO_LOW")
    i_zh = ctx.sl.index("SL_ZERO_HIGH")
    i_ll = ctx.sl.index("SL_LOSS_LOW")
    i_lh = ctx.sl.index("SL_LOSS_HIGH")
    i_hs = ctx.sl.index("SL_HELD_SYM")

    # Raw col 0 on training: [0, 0, 1, 1] -> mean 0.5, sd 0.5 -> [-1, -1, +1, +1]
    # Raw col 1 on training: [0, 0, 0, 4] -> mean 1.0, sd sqrt(3)
    # Note: SL_ZERO_HIGH has rep_mean=+4.0, frac=0.0 -> raw coupled is 0.0!
    expected_c0 = np.array([-1.0, -1.0, 1.0, 1.0, 1.0])
    sd_c1 = float(np.std([0.0, 0.0, 0.0, 4.0], ddof=0))
    expected_c1 = np.array([-1.0, -1.0, -1.0, 3.0, 1.0]) / sd_c1

    for idx, exp0, exp1 in zip(
        (i_zl, i_zh, i_ll, i_lh, i_hs), expected_c0, expected_c1, strict=True
    ):
        assert np.isclose(vals[idx, 0], exp0, rtol=1e-2, atol=1e-2)
        assert np.isclose(vals[idx, 1], exp1, rtol=1e-2, atol=1e-2)

    # Explicitly confirm coupling semantics:
    # frac == 0 gives identical coupled score regardless of reporter essentiality,
    # and high frac + high reporter gives strictly higher coupled score than either.
    assert np.isclose(vals[i_zh, 1], vals[i_zl, 1], atol=1e-3)
    assert np.isclose(vals[i_ll, 1], vals[i_zl, 1], atol=1e-3)
    assert vals[i_lh, 1] > vals[i_zh, 1] + 2.0
    assert vals[i_lh, 1] > vals[i_ll, 1] + 2.0


def test_dna_gated_v2_oracle_zeros_missing_lines_after_centring(tmp_path):
    genes = ["A", "B", "P1", "R1", "G_OTHER"]
    fit = ["F0", "F1"]
    sl_train = [
        "SL_TR_0",
        "SL_TR_1",
        "SL_TR_2",
        "SL_TR_PARTIAL_NAN_LOST",
        "SL_TR_PARTIAL_NAN_ZERO",
        "SL_TR_NOGE",
    ]
    sl_held = ["SL_HELD_GE", "SL_HELD_NOGE"]
    all_lines = [*fit, *sl_train, *sl_held]

    paralogs = pd.DataFrame(
        {
            "gene": ["A", "B", "A"],
            "paralog": ["B", "A", "P1"],
            "identity": [80.0, 80.0, 75.0],
        }
    )
    rows = pd.DataFrame(
        {
            "split": ["train"] * len(sl_train) + ["val", "test"],
            "model_id": [*sl_train, *sl_held],
            "design": ["combinatorial"] * (len(sl_train) + len(sl_held)),
            "condition": ["genetic"] * (len(sl_train) + len(sl_held)),
            "study_id": ["S0"] * (len(sl_train) + len(sl_held)),
            "list_id": [f"S0:{m}" for m in [*sl_train, *sl_held]],
            "gene_a": ["A"] * (len(sl_train) + len(sl_held)),
            "gene_b": ["B"] * (len(sl_train) + len(sl_held)),
            "label": [0, 1, 1, 0, 0, 1, 1, 0],
        }
    )
    ge = pd.DataFrame(0.0, index=all_lines, columns=genes)
    ctx = _make_reporter_context(
        tmp_path,
        genes=genes,
        selective=genes,
        fit=fit,
        sl_train=sl_train,
        sl_held=sl_held,
        gene_effect=ge,
        rows=rows,
        paralogs=paralogs,
        complexes=pd.DataFrame({"complex_id": [], "gene": []}),
        hallmark=pd.DataFrame({"gene_set": [], "gene": []}),
    )

    gil = Path(ctx.config["gene_in_line"])
    wide_active = np.column_stack([np.full(len(genes), 2.0), np.zeros(len(genes))])
    _write_gil_cache(
        gil,
        "wide_expression",
        genes,
        {m: wide_active for m in [*sl_train, *sl_held]},
    )
    zero_dna = np.zeros((len(genes), 2), dtype=np.float16)
    mut_p1 = zero_dna.copy()
    mut_p1[genes.index("P1"), 0] = 1.0
    _write_gil_cache(
        gil,
        "depmap_mutation",
        genes,
        {
            "SL_TR_0": zero_dna,
            "SL_TR_1": mut_p1,
            "SL_TR_2": mut_p1,
            "SL_TR_PARTIAL_NAN_LOST": mut_p1,
            "SL_TR_PARTIAL_NAN_ZERO": zero_dna,
            # Give SL_TR_NOGE and SL_HELD_NOGE mut_p1 (frac == 1.0) so we prove
            # both columns are zeroed AFTER centring (not centred to (0-mean)/sd
            # or (1-mean)/sd)!
            "SL_TR_NOGE": mut_p1,
            "SL_HELD_GE": mut_p1,
            "SL_HELD_NOGE": mut_p1,
        },
    )

    stack_res = pd.DataFrame(0.0, index=all_lines, columns=genes)
    stack_res.loc["SL_TR_0", "R1"] = -1.0
    stack_res.loc["SL_TR_1", "R1"] = -2.0
    stack_res.loc["SL_TR_2", "R1"] = -4.0
    stack_res.loc["SL_TR_PARTIAL_NAN_LOST", "R1"] = -2.0
    stack_res.loc["SL_TR_PARTIAL_NAN_ZERO", "R1"] = -2.0
    stack_res.loc["SL_TR_NOGE", "R1"] = -3.0
    stack_res.loc["SL_HELD_GE", "R1"] = -3.0
    stack_res.loc["SL_HELD_NOGE", "R1"] = -3.0

    meas_res = stack_res.copy()
    # Lines completely without measured GeneEffect -> all NaN
    meas_res.loc["SL_TR_NOGE", :] = np.nan
    meas_res.loc["SL_HELD_NOGE", :] = np.nan
    # Lines WITH measured GeneEffect (G_OTHER is finite) where only reporter R1 is NaN
    meas_res.loc["SL_TR_PARTIAL_NAN_LOST", "R1"] = np.nan
    meas_res.loc["SL_TR_PARTIAL_NAN_ZERO", "R1"] = np.nan

    _write_dna_gated_v2_inputs(
        ctx,
        stack=stack_res,
        measured=meas_res,
        positions=[np.array([genes.index("R1")], dtype=np.int64)],
        weights=[np.array([1.0], dtype=np.float64)],
    )
    split_path = _write_split(
        tmp_path / "split_oracle.json",
        {"train": [*fit, *sl_train], "val": sl_held[:1], "test": sl_held[1:]},
    )
    _make_manifest(Path(ctx.config["out"]), split_path, fit)
    second_order.dna_gated_v2(ctx)

    out_dir = Path(ctx.config["out"])
    oracle_vals, _, oracle_missing = second_order.read_pair_channel(
        out_dir / "dna_gated_v2_oracle", ctx.sl, rows, fit, split_path
    )
    stack_vals, _, stack_missing = second_order.read_pair_channel(
        out_dir / "dna_gated_v2_stack", ctx.sl, rows, fit, split_path
    )
    assert np.isfinite(oracle_vals).all()
    assert np.isfinite(stack_vals).all()
    assert stack_missing == []
    assert oracle_missing == ["SL_TR_NOGE", "SL_HELD_NOGE"]

    o_arr = oracle_vals[:, 0, :].astype(np.float64)
    s_arr = stack_vals[:, 0, :].astype(np.float64)

    # Lines without measured GeneEffect are identically 0.0 AFTER centring in oracle,
    # while stack still scores them non-zero!
    for noge_line in ("SL_TR_NOGE", "SL_HELD_NOGE"):
        idx = ctx.sl.index(noge_line)
        assert np.all(o_arr[idx] == 0.0)
        assert np.any(s_arr[idx] != 0.0)

    # Partial NaN on R1 with frac > 0: col 0 is centred frac (non-zero), col 1 is 0.0
    idx_pnan_lost = ctx.sl.index("SL_TR_PARTIAL_NAN_LOST")
    assert o_arr[idx_pnan_lost, 0] > 0.0
    assert o_arr[idx_pnan_lost, 1] == 0.0

    # Partial NaN on R1 with frac == 0: col 1 matches centred 0.0 (same as SL_TR_0)
    idx_pnan_zero = ctx.sl.index("SL_TR_PARTIAL_NAN_ZERO")
    idx_tr0 = ctx.sl.index("SL_TR_0")
    assert np.isclose(o_arr[idx_pnan_zero, 1], o_arr[idx_tr0, 1], atol=1e-3)
    assert o_arr[idx_pnan_zero, 1] < 0.0

    # Verify centring mean/SD of oracle excluded SL_TR_NOGE:
    # Col 0 (5 effective lines): [0, 1, 1, 1, 0] -> mean 0.6, sd sqrt(0.24)
    # Col 1 (4 non-NaN lines): [0, 2, 4, 0] -> mean 1.5, sd sqrt(2.75)
    oracle_report = json.loads(
        (out_dir / "dna_gated_v2_oracle" / "report.json").read_text()
    )
    expected_sd0 = float(np.std([0.0, 1.0, 1.0, 1.0, 0.0], ddof=0))
    expected_sd1 = float(np.std([0.0, 2.0, 4.0, 0.0], ddof=0))
    np.testing.assert_allclose(
        oracle_report["sd"], [expected_sd0, expected_sd1], rtol=1e-6
    )
    assert oracle_report["lines_without_value"] == ["SL_TR_NOGE", "SL_HELD_NOGE"]
