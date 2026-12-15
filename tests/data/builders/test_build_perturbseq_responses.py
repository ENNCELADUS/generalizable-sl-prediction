import numpy as np
import pandas as pd
from scipy import sparse

from src.data.builders.build_perturbseq_responses import (
    accumulate,
    batch_counts,
    first_half,
    populations,
)


def cells(seed: int = 0) -> tuple[pd.DataFrame, sparse.csr_matrix]:
    rng = np.random.default_rng(seed)
    blocks = [("control", "control", "", 40), ("single", "A", "CRISPRi", 21),
              ("single", "B", "CRISPRi", 12), ("single", "C", "CRISPRi", 3),
              ("double", "A+B", "CRISPRi", 9)]  # fmt: skip
    rows = [
        {"perturbation_class": kind, "targets": target, "target_modality": modality,
         "guides": f"{target}_g{i % 2}", "batch": f"b{i % 3}"}
        for kind, target, modality, n in blocks for i in range(n)
    ]  # fmt: skip
    obs = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    obs["dataset"], obs["cell_line"], obs["condition"] = "d", "L", "none"
    obs["depmap_model_id"], obs["cellosaurus_id"], obs["modality"] = "ACH-1", "", "x"
    obs["guide_qc_pass"] = True
    obs.loc[obs.index[(obs["targets"] == "B")][:2], "guide_qc_pass"] = False
    counts = sparse.csr_matrix(rng.poisson(2.0, size=(len(obs), 6)).astype(np.float32))
    return obs, counts


def test_populations_keep_qc_passing_single_targets_with_enough_cells():
    obs, _ = cells()
    table, of_cell = populations(obs, 5)
    assert list(table["targets"]) == ["", "A", "B"]  # C has 3 cells; A+B is a double
    assert list(table["n_cells"]) == [40, 21, 10]
    assert (of_cell[~obs["guide_qc_pass"].to_numpy()] == -1).all()
    assert (of_cell[(obs["targets"] == "C").to_numpy()] == -1).all()
    counts = batch_counts(obs, of_cell, table)
    assert list(counts["n_batches"]) == [3, 3, 3]
    assert list(counts["batches_with_control"]) == [3, 3, 3]


def test_halves_are_disjoint_and_balanced_by_batch_and_guide():
    obs, _ = cells()
    _, of_cell = populations(obs, 5)
    first = first_half(obs, of_cell, 0)
    assert not first[of_cell < 0].any()
    assert not np.array_equal(first, first_half(obs, of_cell, 1))
    frame = obs.assign(population=of_cell, first=first)[of_cell >= 0]
    sizes = frame.groupby(["population", "batch", "guides"])["first"].agg(
        ["sum", "size"]
    )
    # each (population, batch, guide) splits in two parts that differ by one cell
    assert ((sizes["size"] - 2 * sizes["sum"]).abs() <= 1).all()


def test_sums_match_the_cells_and_the_halves_share_no_cell():
    obs, counts = cells()
    table, of_cell = populations(obs, 5)
    halves = np.stack([first_half(obs, of_cell, s) for s in range(2)])
    chunks = [counts[:30], counts[30:]]
    sums = accumulate(chunks, of_cell, halves, 10_000.0)
    dense = counts.toarray().astype(np.float64)
    norm = dense * 10_000.0 / dense.sum(axis=1, keepdims=True)
    logs = np.log1p(norm)
    for row in range(len(table)):
        inside = of_cell == row
        np.testing.assert_allclose(sums["sum_log"][row], logs[inside].sum(0), rtol=1e-5)
        np.testing.assert_allclose(
            sums["sumsq_log"][row], (logs[inside] ** 2).sum(0), rtol=1e-5
        )
        np.testing.assert_allclose(
            sums["sum_norm"][row], norm[inside].sum(0), rtol=1e-5
        )
        for split in range(2):
            a = inside & halves[split]
            np.testing.assert_allclose(
                sums["half_log"][split][row], logs[a].sum(0), rtol=1e-5
            )
            # the other half is the rest: no cell, of a profile or of the control,
            # is in both half responses
            np.testing.assert_allclose(
                sums["sum_log"][row] - sums["half_log"][split][row],
                logs[inside & ~halves[split]].sum(0),
                rtol=1e-4, atol=1e-4,
            )  # fmt: skip
