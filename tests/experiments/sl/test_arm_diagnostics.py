import numpy as np
import pytest
import torch

from src.experiments.sl import arm_diagnostics as diagnostics
from src.experiments.sl import embedding
from tests.experiments.sl.test_embedding import CM_MIS, distinct_world, study_config


def trained_like(fusion: str, seed: int = 0):
    """The small world and a model of the studies whose fusion, cell token map and
    pair head are not at their start, so the line changes ``V`` and the score."""
    base = study_config(fusion)
    config = base | {
        "model": base["model"] | {"head": "decoupled"},
        "stage_two": base["stage_two"] | {"cm_mis": CM_MIS},
    }
    data = distinct_world()
    torch.manual_seed(seed)
    model = embedding.build_model(config, data)
    with torch.no_grad():
        for part in (model.fusion, model.cell_token, model.head):
            for parameter in part.parameters():
                parameter.add_(0.2 * torch.randn_like(parameter))
    return config, data, model


def test_the_subspace_overlap_is_one_for_one_subspace_and_low_for_two_others():
    rng = torch.Generator().manual_seed(0)
    basis = torch.linalg.qr(torch.randn(12, 12, generator=rng))[0]
    scale = torch.tensor([9.0, 8.0, 7.0, 1.0, 1.0, 1.0])
    first = torch.randn(200, 6, generator=rng) * scale @ basis[:, :6].T
    turned = torch.randn(200, 6, generator=rng) * scale @ basis[:, :6].T
    other = torch.randn(200, 6, generator=rng) * scale @ basis[:, 6:].T
    assert diagnostics.subspace_overlap(first, turned, 3) > 0.95
    assert diagnostics.subspace_overlap(first, other, 3) < 0.05
    assert diagnostics.energy_inside(first, basis[:, :6]) == pytest.approx(1.0)
    outside = diagnostics.energy_inside(first, basis[:, 6:])
    assert outside == pytest.approx(0.0, abs=1e-9)


def test_no_test_line_is_among_the_encoded_lines():
    _, data, _ = trained_like("adapter")
    sets = diagnostics.line_sets(data)
    names = {data.lines[i] for lines in sets.values() for i in lines}
    assert names and not any(name.startswith("test") for name in names)
    assert all(data.lines[i].startswith("val") for i in sets["val"])
    data.training_lines = torch.tensor(
        [i for i, name in enumerate(data.lines) if name.startswith("test")]
    )
    with pytest.raises(ValueError, match="test lines"):
        diagnostics.line_sets(data)


@pytest.mark.parametrize("fusion", ["adapter", "film", "multiplicative"])
def test_the_parts_of_a_state_and_its_fusion_are_read_on_both_line_sets(fusion):
    config, data, model = trained_like(fusion)
    sets = diagnostics.line_sets(data)
    draw = diagnostics.row_draw(data, sets, 40)
    genes = torch.arange(0, 30, 3)
    read = diagnostics.read_lines(model, data, config, sets["train"], genes, draw)
    taps = diagnostics.fusion_taps(model, data, sets["train"], genes)
    assert set(taps) == {"h", *diagnostics.LAYERS[fusion]}
    assert taps["h"].shape == (len(sets["train"]), len(genes), model.width)
    parts = diagnostics.part_records(read, taps["h"].mean(dim=1).numpy())
    share = {(r["quantity"], r["part"]): r["variance_share"] for r in parts
             if "variance_share" in r}  # fmt: skip
    for quantity in ("V", "V - u", "GeneEffect readout"):
        whole = sum(share[quantity, part] for part in ("gene", "line", "interaction"))
        assert whole == pytest.approx(1.0, abs=1e-6)
    # the lines change V: the fusion is not at its zero start
    assert share["V", "line"] + share["V", "interaction"] > 1e-4
    assert 0 < share["V - u", "share of the squared norm of V"] < 1
    assert read["sample"].shape == (len(sets["train"]), len(genes), model.width)
    pairs = diagnostics.pair_record(data, read, draw)
    assert pairs["lines"] > 0 and 0 <= pairs["cosine_auroc"] <= 1
    # the fusion's own layers give V again
    u = model.gene_vectors()[genes].detach()
    v = read["sample"]
    if fusion == "film":
        again = (1 + taps["scale"]) * u + taps["shift"]
    else:
        again = u + taps[diagnostics.LAYERS[fusion][-1]]
    assert torch.allclose(again, v, atol=1e-5)
    centre = {k: x.mean(dim=(0, 1)) for k, x in taps.items()}
    records = diagnostics.fusion_records(model, taps, u, centre)
    values = {(r["quantity"], r["metric"]): r["value"] for r in records}
    assert all(np.isfinite(v) for v in values.values())
    # each gene weighs the cells of a line itself: h changes a little with the gene
    assert 0 <= values["basal state h", "gene_share"] < 0.01
    if fusion == "multiplicative":
        # the operator of a line gives the fusion's term of that line
        f, gate = model.fusion, taps["state"][0, 0].double()
        left, right = f["out"].weight.double(), f["gene"].weight.double()
        operator = left @ torch.diag(gate) @ right
        assert torch.allclose(u[0].double() @ operator.T, taps["out"][0, 0].double(),
                              atol=1e-5)  # fmt: skip
        assert values["multiplicative operator", "operator_norm_mean"] > 0
        assert 0 < values["multiplicative operator", "line_share"] <= 1
    if fusion == "film":
        assert values["FiLM scale", "q01"] <= values["FiLM scale", "q99"]
    between = diagnostics.between_records(read, read, [4], "cpu")
    same = {r["metric"]: r["value"] for r in between}
    assert same["subspace_overlap_top4"] == pytest.approx(1.0)
    assert same["pair_cosine_spearman"] == pytest.approx(1.0)
    assert same["relative_change"] == 0.0


@pytest.mark.parametrize("fusion", ["adapter", "film"])
def test_the_gradients_and_the_ablations_of_a_state_with_a_pair_head(fusion):
    config, data, model = trained_like(fusion)
    pairs = embedding.pair_rows(data, config)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    table = {r["group"]: r for r in diagnostics.task_gradients(
        model, data, pairs, config, 3)}  # fmt: skip
    # the readout has no SL gradient and the pair head no GeneEffect gradient
    assert "all shared" in table and "gene_encoder" in table
    assert not {"geneeffect_head", "head"} & set(table)
    assert all(-1 <= r["cosine"] <= 1 and r["norm_ratio"] > 0 for r in table.values())
    assert table["all shared"]["steps"] == 3
    again = {r["group"]: r for r in diagnostics.task_gradients(
        model, data, pairs, config, 3)}  # fmt: skip
    assert again == table  # the same steps in each call
    sets = diagnostics.line_sets(data)
    genes = torch.arange(0, 30, 3)
    read = diagnostics.read_lines(
        model,
        data,
        config,
        sets["train"],
        genes,
        diagnostics.row_draw(data, sets, 40),
    )
    at_v = diagnostics.gradients_at_v(
        model, data, config, read["sample"], model.gene_vectors()[genes].detach(), 16
    )
    values = {(r["loss"], r["metric"]): r["value"] for r in at_v}
    assert 0 <= values["both", "sl_inside_geneeffect"] <= 1 + 1e-9
    assert values["GeneEffect readout", "effective_rank"] >= 1
    rows = diagnostics.ablations(model, data, pairs, config)
    names = [r["zero"] for r in rows]
    assert names == (["none", "scale", "shift", "scale and shift"]
                     if fusion == "film" else ["none", "adapter"])  # fmt: skip
    assert rows[0]["rank_agreement"] == pytest.approx(1.0)
    assert rows[-1]["rank_agreement"] < 1.0
    # no call changes the model
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert not model.fusion[names[1]]._forward_hooks
