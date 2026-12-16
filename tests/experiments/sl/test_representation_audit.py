import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments.sl import embedding
from src.experiments.sl import representation_audit as audit
from src.experiments.sl.representation_audit_report import write_tables
from tests.experiments.sl.test_embedding import TWO_PART_CONFIG, world

MODEL = TWO_PART_CONFIG | {"model": TWO_PART_CONFIG["model"] | {"fusion": "adapter"}}
CONFIG = {
    "sample_genes": 12, "gradient_blocks": 2, "sl_rows_per_line": 32,
    "variable_genes": 10, "held_lines": {"fit_rows_per_line": 100, "mlp_steps": 5,
                                             "mlp_rows_per_step": 64},
    "mlp": {"hidden": 8, "steps": 5, "lines_per_step": 4, "genes_per_step": 8,
            "learning_rate": 1e-3},
    "bootstrap": {"repeats": 20, "seed": 0},
}  # fmt: skip


def trained_like(seed: int) -> tuple[embedding.Data, torch.nn.Module]:
    """The small world and a model whose adapter and head are not at their zero
    start, so each line changes its vectors and the head reads them."""
    data, _, _ = world()
    torch.manual_seed(seed)
    model = embedding.build_model(MODEL, data)
    with torch.no_grad():
        for part in (model.fusion, model.cell_token, model.head):
            for parameter in part.parameters():
                parameter.add_(0.2 * torch.randn_like(parameter))
    return data, model


def test_the_two_way_parts_sum_to_the_covariance_of_the_table():
    rng = np.random.default_rng(0)
    gene, line = rng.normal(size=(1, 9, 4)), 0.5 * rng.normal(size=(6, 1, 4))
    table = gene + line + 0.1 * rng.normal(size=(6, 9, 4))
    u = np.zeros((9, 4))
    gene_mean, line_mean, second, readout, _ = audit.moments(table, range(6), u, "cpu")
    parts = audit.two_way(gene_mean, line_mean, second)
    flat = table.reshape(-1, 4)
    np.testing.assert_allclose(parts["all"].numpy(), np.cov(flat.T, bias=True))
    rest = table - table.mean(0, keepdims=True) - table.mean(1, keepdims=True)
    np.testing.assert_allclose(
        parts["interaction"].numpy(), np.cov(rest.reshape(-1, 4).T, bias=True),
        atol=1e-12,
    )  # fmt: skip
    shares, _ = audit.scalar_parts(readout)
    assert np.isclose(sum(shares.values()), 1.0)
    assert shares["gene"] > shares["line"] > shares["interaction"]


def test_the_effective_rank_counts_the_directions_with_variance():
    assert np.isclose(audit.spectrum_stats(np.ones(8))["effective_rank"], 8.0)
    one = audit.direction_stats(torch.ones(5, 8) * torch.arange(1.0, 6.0)[:, None])
    assert np.isclose(one["effective_rank"], 1.0) and np.isclose(one["sum_share"], 1.0)
    assert np.isnan(audit.spectrum_stats(np.zeros(3))["effective_rank"])


def test_another_gene_is_of_the_same_part_and_another_line_of_another_patient():
    fit = np.arange(10) < 7
    source = audit.other_gene(fit, 0)
    assert (source != np.arange(10)).all() and (fit[source] == fit).all()
    assert audit.other_line([0, 1, 2, 3], ["p", "p", "q", "p"]) == {
        0: 2,
        1: 2,
        2: 3,
        3: 2,
    }


def test_the_ridge_reader_recovers_a_linear_map():
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(200, 5)))
    y = x @ torch.tensor(rng.normal(size=(5, 2))) + 3.0
    fit = np.arange(200) < 150
    guess = audit.ridge_predict(x, y, fit, 0)
    assert float((guess - y)[~fit].abs().max()) < 0.05


def test_the_mlp_readers_fit_held_rows():
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(400, 5)), dtype=torch.float32)
    y = torch.stack([x[:, 0] * x[:, 1], x[:, 2]], dim=1)
    fit = np.arange(400) < 300
    spec = {"hidden": 32, "learning_rate": 1e-2}
    guess = audit.mlp_predict(x, y, fit, 0, spec, 800)
    error = (guess - y)[~fit].square().sum() / (y - y[fit].mean(0))[~fit].square().sum()
    assert float(error) < 0.2
    label = (y[:, 0] > 0).numpy().astype(np.int64)
    score = audit.mlp_scores(x, label, fit, spec, 800, 128)
    assert ((score > 0.5) == label)[~fit].mean() > 0.85


def test_the_geneeffect_gradient_at_v_has_the_sum_direction_alone():
    data, model = trained_like(0)
    records = audit.geneeffect_gradients(model, data, MODEL, 2)
    found = {(r["at"], r["metric"]): r["value"] for r in records}
    # the sum readout gives every coordinate of V the same gradient
    assert found["V", "sum_share"] == pytest.approx(1.0)
    assert found["V", "effective_rank"] == pytest.approx(1.0)
    assert found["adapter output", "sum_share"] == pytest.approx(1.0)
    # the adapter spreads it before it reaches the basal state and the gene encoder
    assert found["basal state h", "sum_share"] < 0.9
    assert found["gene encoder output", "effective_rank"] > 1.0
    assert found["gene deviation", "norm"] > 0
    assert all(p.grad is None for p in model.parameters())


def test_the_sl_gradient_at_v_is_read_at_the_fusion_and_the_model_is_restored():
    data, model = trained_like(0)
    records = audit.sl_score_gradients(model, data, MODEL, 16)
    found = {r["metric"]: r["value"] for r in records}
    assert 0 < found["sum_share"] < 1 and found["effective_rank"] > 1
    assert "fuse" not in vars(model)


def test_the_steps_run_on_the_small_world(tmp_path):
    data, model = trained_like(0)
    lines = audit.write_inputs(tmp_path, data, [], {})
    # the fit lines, and the training lines (the world's early-stop lines)
    assert lines["fit"].sum() == 80 and lines["stop"].sum() == 8
    assert not lines["line"].str.startswith(("val", "test")).any()
    for seed, state in enumerate(audit.STATES):
        # the start is the model as built: its adapter adds nothing, so no line part
        _, model = trained_like(seed)
        if state == "start":
            model = embedding.build_model(MODEL, data)
        audit.write_state(tmp_path / "states" / state, model, data, MODEL, lines,
                          CONFIG, sl_gradients=state == "stage_two")  # fmt: skip
    vectors = np.load(tmp_path / "states" / "stage_two" / "vectors.npy")
    expected = embedding.predict_dependency(
        model, data, torch.tensor(lines["position"].tolist()), MODEL
    )
    np.testing.assert_allclose(vectors.sum(-1), expected.numpy(), atol=1e-3)
    h = np.load(tmp_path / "states" / "stage_two" / "h.npy")
    assert h.shape == (len(lines), model.width) and np.ptp(h, axis=0).max() > 0

    audit.geometry(CONFIG, tmp_path, "cpu")
    shares = pd.read_csv(tmp_path / "tables" / "variance_shares.csv")
    np.testing.assert_allclose(
        shares[["gene", "line", "interaction"]].sum(axis=1), 1.0, atol=1e-6
    )
    parts = pd.read_csv(tmp_path / "tables" / "parts.csv")
    start = parts[parts["state"] == "start"].set_index("part")
    assert start.loc["interaction", "variance_share"] == 0
    assert np.isnan(start.loc["interaction", "effective_rank"])
    assert np.isnan(start.loc["basal state h", "effective_rank"])
    whole = parts[parts["part"].isin(audit.PARTS[1:])]
    np.testing.assert_allclose(
        whole.groupby("state")["variance_share"].sum(), 1.0, atol=1e-6
    )

    audit.geneeffect(CONFIG, tmp_path, "cpu")
    effect = pd.read_csv(tmp_path / "tables" / "geneeffect.csv")
    fit = effect[effect["cell"] == "fit genes, fit lines"].set_index(
        ["state", "reader", "input"]
    )
    # a ridge reader of V contains the sum, and a gene-level input gives no line part
    assert (fit.loc[("stage_two", "ridge", "V"), "mse"]
            <= fit.loc[("stage_two", "sum", "V"), "mse"])  # fmt: skip
    assert np.isnan(fit.loc[("stage_two", "ridge", "u"), "line_r"])
    over_lines = effect[effect["reader"] == "ridge over lines"].set_index("state")
    assert np.isnan(over_lines.loc["start", "line_r"])  # h is zero at the start
    assert np.isfinite(over_lines.loc["stage_two", "line_r"])

    audit.sl_within_lines(tmp_path, "cpu", (0, 1))
    audit.sl_held_lines(CONFIG, tmp_path, "cpu")
    sl = write_tables(CONFIG, tmp_path)
    assert set(sl["protocol"]) == {"pairs", "genes", "lines", "lines_mlp"}
    assert set(sl["state"]) == set(audit.UNLABELLED)
    assert (sl.loc[sl["arm"] == "V", "gain_over_V"] == 0).all()
    assert (sl.loc[sl["state"] == "start", "gain_over_start"] == 0).all()
    assert "Table 1." in (tmp_path / "audit.md").read_text()
