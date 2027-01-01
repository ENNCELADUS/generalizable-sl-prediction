import json

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from src.data.io import write_npz
from src.experiments.sl import perturbseq_gi_check as gi_check
from src.experiments.sl import perturbseq_lines as lines
from src.experiments.sl import perturbseq_probe as probe
from src.experiments.sl.benchmark_baselines import MEAN_OF_FOUR
from src.experiments.sl.perturbseq_response import load_groups
from tests.experiments.sl.test_perturbseq_response import build

TARGETS = [f"T{i:02d}" for i in range(60)]


def test_the_reader_is_the_l2_logistic_regression_at_c_one():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 6))
    y = (x[:, 0] - x[:, 1] + rng.normal(size=300) > 0).astype(int)
    fit = np.arange(300) < 200
    reference = LogisticRegression(C=1.0, max_iter=1000).fit(
        (x[fit] - x[fit].mean(0)) / x[fit].std(0), y[fit]
    )
    expected = reference.predict_proba((x - x[fit].mean(0)) / x[fit].std(0))[:, 1]
    got = probe.reader_scores(torch.tensor(x, dtype=torch.float64), y, fit)
    np.testing.assert_allclose(got, expected, atol=2e-3)
    # a column that is constant in the fit rows maps to zero
    constant = np.hstack([x, np.where(fit, 3.0, 9.0)[:, None]])
    again = probe.reader_scores(torch.tensor(constant, dtype=torch.float64), y, fit)
    np.testing.assert_allclose(again, got, atol=1e-6)


def test_a_pair_has_one_fold_and_one_feature_row_in_both_orders():
    a, b = ["A", "B", "C", "B"], ["B", "A", "D", "C"]
    fold = probe.pair_folds(a, b)
    assert fold[0] == fold[1]
    assert np.array_equal(fold, probe.pair_folds(b, a))
    x = torch.randn(5, 3)
    i, j = torch.tensor([0, 1, 2]), torch.tensor([3, 4, 0])
    assert torch.equal(probe.pair_features(x, i, j), probe.pair_features(x, j, i))


def test_no_fit_row_of_a_gene_fold_has_a_held_gene():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 40, size=(2, 500))
    gene_fold = probe.gene_folds(40)
    assert sorted(np.bincount(gene_fold)) == [8] * 5
    times = np.zeros(500, dtype=int)
    for fold in range(probe.FOLDS):
        genes, rows = probe.held("genes", fold, np.zeros(500), gene_fold, a, b)
        assert not genes[a[~rows]].any() and not genes[b[~rows]].any()
        times += rows
    assert set(times) == {1, 2}  # two held genes of two folds: scored twice
    genes, rows = probe.held(
        "pairs", 2, probe.pair_folds(a.astype(str), b.astype(str)), gene_fold, a, b
    )
    assert not genes.any() and 0 < rows.sum() < 500


def test_a_shuffle_moves_the_whole_record_inside_the_fit_and_the_held_genes():
    endpoint = np.array([True] * 9 + [False] * 3)
    held = np.array([True] * 3 + [False] * 5 + [True] + [False] * 3)
    held[8] = False
    held[:3] = True
    source = probe.shuffled_source(endpoint, held, (0, 1))
    assert (source[9:] == -1).all()  # no SL gene: not shuffled, not read
    assert (source[:9] != np.arange(9)).all()  # no gene keeps its own record
    assert set(source[:3]) == {0, 1, 2} and set(source[3:9]) == set(range(3, 9))
    assert np.array_equal(source, probe.shuffled_source(endpoint, held, (0, 1)))
    alone = probe.shuffled_source(endpoint, np.arange(12) == 0, (0, 1))
    assert alone[0] == -1  # one held SL gene: no shuffle for it


def world(tmp_path, monkeypatch):
    """One built dataset of an SL training line whose labels follow the measured
    response and not the gene vectors; a second dataset of the manifest is not
    built."""
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "responses" / "d"
    folder.mkdir(parents=True)
    build(folder, targets=60)
    (group,) = load_groups(folder)
    rng = np.random.default_rng(1)
    names = [f"T{i:02d}" for i in range(60)]
    genes = [*names[:55], "X0", "X1"]  # five targets have no vector
    effect = dict(zip(group.targets, group.response[:, 0]))
    a, b = rng.integers(0, 55, size=(2, 1500))
    a, b = a[a != b], b[a != b]
    value = np.array([effect[names[i]] * effect[names[j]] for i, j in zip(a, b)])
    labels = pd.DataFrame(
        {"gene_a": [names[i] for i in a], "gene_b": [names[i] for i in b],
         "label": (value > np.quantile(value, 0.8)).astype(float),
         "design": "combinatorial", "condition": "genetic", "study_id": "S",
         "model_id": "ACH-1"}
    )  # fmt: skip
    labels["list_id"] = np.where(np.arange(len(labels)) % 2, "S:1", "S:2")
    extra = labels.head(40).assign(gene_b="X0")  # one endpoint has no response
    unlabelled = labels.head(10).assign(label=np.nan)
    other = labels.head(30).assign(model_id="ACH-9", list_id="S:9")  # a test line
    pd.concat([labels, extra, unlabelled, other]).to_parquet(
        tmp_path / "labels.parquet"
    )
    write_npz(
        tmp_path / "vectors.npz",
        lines=np.array(["ACH-1", "ACH-2"]), genes=np.array(genes),
        vectors=rng.normal(size=(2, len(genes), 8)).astype(np.float16),
        training_lines=np.array(["ACH-1", "ACH-2"]), stop_lines=np.array(["ACH-5"]),
    )  # fmt: skip
    sources = {}
    for name in ("one", "two"):
        sources[name] = str(tmp_path / f"{name}.npz")
        write_npz(tmp_path / f"{name}.npz", axis=np.array(genes),
                  vectors=rng.normal(size=(len(genes), 20)).astype(np.float32),
                  present=np.ones(len(genes), dtype=bool))  # fmt: skip
    (tmp_path / "split.json").write_text(
        json.dumps({"val": ["ACH-8"], "test": ["ACH-9"], "excluded": {"ACH-7": "x"}})
    )
    pd.DataFrame(
        {"line_id": ["CVCL_1"], "cellosaurus": ["CVCL_1"], "patient_id": ["PT-1"]}
    ).to_csv(tmp_path / "identities.csv", index=False)
    pd.DataFrame({"ModelID": ["ACH-1", "ACH-9"], "PatientID": ["PT-a", "PT-b"]}).to_csv(
        tmp_path / "Model.csv", index=False
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps({"datasets": {"d": {}, "e": {}}})
    )
    pd.DataFrame(
        {"dataset": ["d", "d", "e"], "cell_line": "L", "condition": "none",
         "perturbation_class": ["single", "double", "single"],
         "n_cells": [16, 9, 7], "targets": ["T00", "T00+T01", "T02"]}
    ).to_parquet(tmp_path / "perturbations.parquet")  # fmt: skip
    return {
        "manifest": "manifest.json", "responses": "responses",
        "perturbations": "perturbations.parquet", "labels": "labels.parquet",
        "split": "split.json", "line_identities": "identities.csv",
        "depmap_model": "Model.csv", "vectors": "vectors.npz",
        "gene_sources": sources, "output_root": "out",
        "bootstrap": {"repeats": 50, "seed": 0},
        "assay_groups": {"pair": ["d", "e"]}, "designed_pairs": ["e"],
    }  # fmt: skip


def test_a_run_finds_the_response_signal_and_not_its_shuffle(tmp_path, monkeypatch):
    config = world(tmp_path, monkeypatch)
    out = probe.run(config, "t", "cpu", settings=("raw", "pca_3", "pca_16"))
    inventory = pd.read_csv(out / "inventory.csv").set_index("dataset")
    assert inventory.loc["e", "reason"] == "responses not built"
    assert inventory.loc["d", "profiles_double"] == 1
    (stratum,) = pd.read_csv(out / "strata.csv").to_dict("records")
    assert stratum["role"] == "probe" and stratum["targets_with_vector"] == 55
    assert stratum["sl_rows_1_covered"] == 40  # counted, never probed
    blocks = pd.read_csv(out / "representations.csv")
    unsupported = blocks[blocks["block"] == "pca_16"]
    assert unsupported["width"].isna().all() and unsupported["reason"].notna().all()
    summary = pd.read_csv(out / "summary.csv")
    assert not summary["arm"].str.contains("pca_16").any()
    lines = summary[summary["level"] == "lines"].set_index(["protocol", "arm"])
    for protocol in probe.PROTOCOLS:
        learned = lines.loc[(protocol, "V"), MEAN_OF_FOUR]
        with_response = lines.loc[(protocol, "V+raw")]
        assert with_response[MEAN_OF_FOUR] > learned + 0.1
        assert with_response[f"{MEAN_OF_FOUR}_gap"] > 0.1
        assert (
            abs(lines.loc[(protocol, "V+shuffled:raw"), f"{MEAN_OF_FOUR}_gain"]) < 0.1
        )
    studies = pd.read_parquet(out / "studies.parquet")
    assert set(studies["study_id"]) == {"S"}
    assert not studies.duplicated(
        ["stratum", "protocol", "arm", "model_id", "study_id"]
    ).any()
    assert studies["arm"].nunique() == 2 + 2 * (3 + probe.SHUFFLES) + 1
    assert stratum["driver_rows"] == 0  # no target of the world is a readout gene
    coverage = pd.read_csv(out / "coverage.csv").fillna("").set_index("list_id")
    assert (
        coverage.loc["S:1", "reason"] == "" and coverage["rows_1_covered"].sum() == 40
    )
    with np.load(next((out / "strata" / "d").glob("*/predictions.npz"))) as saved:
        assert set(saved["pair_fold"]) == set(range(probe.FOLDS))
        assert len(saved["gene_fold_a"]) == len(saved["label"]) == stratum["probe_rows"]
    assert any((out / "strata" / "d").glob("*/reliability.parquet"))
    assert "Table 2. four-metric mean, held pairs" in (out / "probe.md").read_text()


def test_the_config_loads_and_a_missing_key_is_refused(tmp_path):
    from pathlib import Path

    import pytest
    import yaml

    config = probe.load_config(Path("configs/sl/perturbseq_probe.yaml"))
    assert set(config["gene_sources"]) == {"gene_text", "esmc_600m", "string_space"}
    del config["vectors"]
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="missing=\\['vectors'\\]"):
        probe.load_config(tmp_path / "c.yaml")


def test_the_driver_blocks_take_the_own_target_out_before_the_components(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(probe, "STATIC_RANK", 3)
    build(tmp_path, targets=40)
    (group,) = load_groups(tmp_path)
    group.genes = np.array(["T00", "T01", *group.genes[2:]])  # two measured targets
    make = probe.driver_blocks(
        group, np.zeros((40, 4), np.float32), torch.device("cpu")
    )
    blocks, _ = make(np.ones(40, dtype=bool))
    change = blocks["target_change"][:, 0].numpy()
    assert change[0] == group.response[0, 0] and change[1] == group.response[1, 1]
    assert (change[2:] == 0).all()
    moved = (blocks["pcs"] - blocks["pcs_without_target"]).abs().sum(dim=1)
    assert moved[:2].min() > 0
    assert torch.allclose(
        blocks["magnitude"][:, 0], torch.from_numpy(group.response).norm(dim=1)
    )


def test_the_line_contrasts_read_the_matched_line_and_not_another(
    tmp_path, monkeypatch
):
    """Two lines of one study with unrelated responses: the labels of a line follow
    its own response, so the matched response helps and the other line's does not."""
    config = world(tmp_path, monkeypatch)
    second = tmp_path / "responses" / "e"
    second.mkdir()
    build(second, seed=5, targets=60)
    table = pd.read_parquet(second / "populations.parquet")
    table.assign(dataset="e", cell_line="M", depmap_model_id="ACH-2").to_parquet(
        second / "populations.parquet"
    )
    rng = np.random.default_rng(2)
    parts = []
    for folder, line in ((tmp_path / "responses" / "d", "ACH-1"), (second, "ACH-2")):
        (group,) = load_groups(folder)
        effect = dict(zip(group.targets, group.response[:, 0]))
        a, b = rng.integers(0, 55, size=(2, 1500))
        a, b = a[a != b], b[a != b]
        value = np.array(
            [effect[TARGETS[i]] + effect[TARGETS[j]] for i, j in zip(a, b)]
        )
        parts.append(
            pd.DataFrame(
                {
                    "gene_a": [TARGETS[i] for i in a],
                    "gene_b": [TARGETS[i] for i in b],
                    "label": (value > np.quantile(value, 0.8)).astype(float),
                    "design": "combinatorial",
                    "condition": "genetic",
                    "study_id": "S",
                    "model_id": line,
                    "list_id": f"S:{line}",
                }
            )  # fmt: skip
        )
    pd.concat(parts).to_parquet(tmp_path / "labels.parquet")
    monkeypatch.setattr(lines, "RANK", 3)
    lines.run(config, probe.load_cohort(config), tmp_path, "cpu")
    record = json.loads((tmp_path / "lines" / "record.json").read_text())
    assert [r["single_other_line"] for r in record["line_contrast"]] == [
        "ACH-2", "ACH-1"
    ]  # fmt: skip
    assert all(r["single_is_pooled"] for r in record["line_contrast"])
    summary = pd.read_csv(tmp_path / "lines" / "line_contrast.csv")
    over = summary[summary["level"] == "lines"].set_index(["protocol", "arm"])
    gain = over[f"{MEAN_OF_FOUR}_gain"]
    for protocol in probe.PROTOCOLS:
        assert gain[(protocol, "V+matched")] > 0.2
        assert over.loc[(protocol, "V+matched"), f"{MEAN_OF_FOUR}_gap"] > 0.2
        assert abs(gain[(protocol, "V+single_other_line")]) < 0.1
    pairs = pd.read_csv(tmp_path / "lines" / "line_contrast_paired.csv")
    pairs = pairs[pairs["value"] == MEAN_OF_FOUR].set_index(["protocol", "contrast"])
    for protocol in probe.PROTOCOLS:
        row = pairs.loc[(protocol, "V+matched minus V+pooled_other_lines")]
        assert row["lines"] == 2 and row["mean"] > 0.2 and row["low"] > 0
    transfer = pd.read_csv(tmp_path / "lines" / "transfer.csv").set_index(
        ["model_id", "arm"]
    )
    assert set(transfer["protocol"]) == {"held line"}
    for line in ("ACH-1", "ACH-2"):
        assert transfer.loc[(line, "V+matched"), f"{MEAN_OF_FOUR}_gain"] > 0.2
        assert (
            abs(transfer.loc[(line, "V+pooled_other_lines"), f"{MEAN_OF_FOUR}_gain"])
            < 0.1
        )


def test_the_gi_check_reads_the_oriented_tail_from_the_response(tmp_path, monkeypatch):
    """The GI score of a pair falls with the responses of its two genes: the response
    block ranks the tail, the block of another gene does not."""
    config = world(tmp_path, monkeypatch)
    (group,) = load_groups(tmp_path / "responses" / "d")
    effect = dict(zip(group.targets, group.response[:, 0]))
    labels = pd.read_parquet(tmp_path / "labels.parquet")
    known = labels["gene_b"].isin(effect)
    labels["score"] = np.nan
    labels.loc[known, "score"] = -(
        labels.loc[known, "gene_a"].map(effect)
        + labels.loc[known, "gene_b"].map(effect)
    )
    labels.to_parquet(tmp_path / "labels.parquet")
    monkeypatch.setattr(gi_check, "DATASETS", ("d",))
    monkeypatch.setattr(gi_check, "STUDY", "S")
    monkeypatch.setattr(probe, "STATIC_RANK", 3)  # the world has six readout genes
    gi_check.run(config, probe.load_cohort(config), tmp_path)
    record = json.loads((tmp_path / "gi_check" / "record.json").read_text())
    (stratum,) = record["strata"]
    assert stratum["genes_without_own_readout"] == stratum["genes"] == 55
    table = pd.read_csv(tmp_path / "gi_check" / "summary.csv")
    table = table.set_index(["protocol", "arm"])
    for protocol in probe.PROTOCOLS:
        assert table.loc[(protocol, "static+response"), "spearman_gain"] > 0.3
        assert table.loc[(protocol, "static+response"), "tail_auprc_gain"] > 0.2
        assert table.loc[(protocol, "static+shuffled response"), "spearman_gain"] < 0.1
