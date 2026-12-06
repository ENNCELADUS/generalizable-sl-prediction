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

    # main dispatches to an unimplemented step (reporters is Task 7)
    monkeypatch.setattr(second_order, "load_config", lambda p: cfg)
    with pytest.raises(NotImplementedError, match="reporters"):
        context.fit = ["F1", "F2", "F3"]
        monkeypatch.setattr(second_order, "fit_context", lambda c: context)
        second_order.main(["dummy.yaml", "--steps", "reporters"])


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
