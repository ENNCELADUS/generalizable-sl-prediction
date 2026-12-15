import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.data.builders.build_perturbseq_responses import (
    accumulate,
    batch_counts,
    first_half,
    populations,
)
from src.data.io import write_json, write_npy, write_parquet
from src.experiments.sl.perturbseq_response import (
    load_groups,
    reliability,
    representation,
    shrunk,
    signal,
)

GENES = ["G0", "G1", "G2", "DUP", "DUP", "G5", "G6", "G7"]


def build(folder, seed: int = 0, targets: int = 12, per_target: int = 16):
    """A built dataset of one line: each target moves the genes by its own effect on
    G0, G1 and G2 and by nothing on the others."""
    rng = np.random.default_rng(seed)
    names = ["control", *[f"T{i:02d}" for i in range(targets)]]
    effect = np.zeros((len(names), len(GENES)))
    effect[1:, :3] = rng.normal(0, 1.0, size=(targets, 3))
    rows, rates = [], []
    for k, name in enumerate(names):
        for i in range(60 if k == 0 else per_target):
            rows.append(
                {"perturbation_class": "control" if k == 0 else "single",
                 "targets": name, "target_modality": "CRISPRi",
                 "guides": f"{name}_g{i % 2}", "batch": f"b{i % 2}"}
            )  # fmt: skip
            # the last gene holds most of the library: an effect on three genes does
            # not move the normalized values of the others
            rates.append(np.r_[20.0 * np.exp(effect[k, :-1]), 5000.0])
    obs = pd.DataFrame(rows)
    obs["dataset"], obs["cell_line"], obs["condition"] = "d", "L", "none"
    obs["depmap_model_id"], obs["cellosaurus_id"], obs["modality"] = "ACH-1", "", "x"
    obs["guide_qc_pass"] = True
    counts = sparse.csr_matrix(rng.poisson(np.array(rates)).astype(np.float32))
    table, of_cell = populations(obs, 5)
    table = pd.concat([table, batch_counts(obs, of_cell, table)], axis=1)
    halves = np.stack([first_half(obs, of_cell, s) for s in range(5)])
    for s in range(5):
        table[f"half_cells_{s}"] = np.bincount(
            of_cell[halves[s] & (of_cell >= 0)], minlength=len(table)
        )
    for key, array in accumulate([counts], of_cell, halves, 10_000.0).items():
        write_npy(folder / f"{key}.npy", array)
    write_parquet(folder / "populations.parquet", table)
    write_parquet(
        folder / "genes.parquet", pd.DataFrame({"symbol": GENES, "ensembl_id": GENES})
    )
    write_json(folder / "manifest.json", {"dataset": "d"})
    dense = counts.toarray().astype(np.float64)
    logs = np.log1p(dense * 10_000.0 / dense.sum(axis=1, keepdims=True))
    return obs, logs


def test_response_is_the_difference_of_means_on_the_unambiguous_genes(tmp_path):
    obs, logs = build(tmp_path)
    (group,) = load_groups(tmp_path)
    keep = [0, 1, 2, 5, 6, 7]  # the repeated symbol is dropped, not read as zero
    assert list(group.genes) == [GENES[i] for i in keep]
    assert group.n_control == 60 and list(group.n) == [16] * 12
    control = (obs["targets"] == "control").to_numpy()
    cells = (obs["targets"] == "T03").to_numpy()
    expected = logs[cells].mean(0) - logs[control].mean(0)
    np.testing.assert_allclose(group.response[3], expected[keep], atol=1e-4)
    error = logs[cells].var(0, ddof=1) / 16 + logs[control].var(0, ddof=1) / 60
    np.testing.assert_allclose(group.error[3], error[keep], rtol=1e-2, atol=1e-6)
    # the two half responses average to the response when the halves are equal
    np.testing.assert_allclose(
        (group.half_a[0] + group.half_b[0]) / 2, group.response, atol=1e-3
    )
    table = reliability(group)
    assert (table["splits"] == 5).all()
    assert table["half_correlation"].median() > 0.5
    assert table["target_change"].isna().all()  # no target is a readout gene


def test_signal_is_on_the_moved_genes_and_shrinkage_pulls_the_rest_to_the_mean(
    tmp_path,
):
    build(tmp_path, targets=40)
    (group,) = load_groups(tmp_path)
    fit = np.ones(40, dtype=bool)
    covariance, support = signal(group, fit)
    assert support == 40
    assert covariance[:3].min() > 10 * np.abs(covariance[3:5]).max()
    values = shrunk(group, fit)
    mean = group.response.mean(axis=0)
    moved = np.abs(values - mean) / np.abs(group.response - mean)
    assert moved[:, :3].mean() > 0.8 and moved[:, 3:5].mean() < 0.4
    order, record = representation("reproducible_2000", group, fit)
    assert order is None and record["available"] <= 6


def test_a_held_profile_does_not_move_the_transform_of_the_others(tmp_path):
    build(tmp_path, targets=40)
    (group,) = load_groups(tmp_path)
    fit = np.ones(40, dtype=bool)
    fit[:8] = False
    before = {
        name: representation(name, group, fit)[0]
        for name in ("pca_16", "denoised_pca_16", "raw")
    }
    assert before["pca_16"] is None  # 6 readout genes do not support 16 components
    group.response = group.response.copy()
    group.response[:8] += 5.0
    group.half_a[:, :8] += 5.0
    small = dict(before)
    for name, rank in (("pca", 3), ("denoised_pca", 3)):
        small[name] = representation(f"{name}_{rank}", group, fit)[0]
    group.response[:8] -= 5.0
    group.half_a[:, :8] -= 5.0
    for name, rank in (("pca", 3), ("denoised_pca", 3)):
        again = representation(f"{name}_{rank}", group, fit)[0]
        np.testing.assert_allclose(again[8:], small[name][8:], atol=1e-4)


def test_an_unknown_setting_is_refused(tmp_path):
    build(tmp_path)
    (group,) = load_groups(tmp_path)
    with pytest.raises(ValueError, match="unknown response setting"):
        representation("other_16", group, np.ones(12, dtype=bool))


def test_the_stack_setting_is_the_mean_embedding_less_that_of_the_control(tmp_path):
    build(tmp_path)
    (group,) = load_groups(tmp_path)
    fit = np.ones(12, dtype=bool)
    values, record = representation("stack_delta", group, fit)
    assert values is None and "Stack" in record["reason"]  # not built: no zero fill
    table = pd.read_parquet(tmp_path / "populations.parquet")
    means = np.random.default_rng(0).normal(size=(len(table), 4)).astype(np.float32)
    write_npy(tmp_path / "stack_mean.npy", means)
    (group,) = load_groups(tmp_path)
    values, record = representation("stack_delta", group, fit)
    control = means[(table["perturbation_class"] == "control").to_numpy()]
    at = table["targets"].tolist().index("T03")
    np.testing.assert_allclose(values[3], means[at] - control[0])
    assert record == {"width": 4}


def test_the_signal_is_the_mean_over_the_lines_without_the_held_targets(tmp_path):
    (one, two) = tmp_path / "one", tmp_path / "two"
    for folder, seed in ((one, 0), (two, 3)):
        folder.mkdir()
        build(folder, seed=seed)
    (group,), (other,) = load_groups(one), load_groups(two)
    fit = np.arange(12) != 4
    alone, support = signal(group, fit)
    second, _ = signal(other, fit)
    group.siblings = [other]
    pooled, both = signal(group, fit)
    np.testing.assert_allclose(pooled, (alone + second) / 2)
    assert both == 2 * support == 22  # the held target is in no line's estimate
