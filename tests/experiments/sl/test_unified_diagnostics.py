"""The diagnostics of the unified runs (src/experiments/sl/unified_diagnostics.py) on
the synthetic world of the unified tests: each traced pass is the model's score, and
a patch changes what it names."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("nnsight")

from src.experiments.sl import embedding  # noqa: E402
from src.experiments.sl import unified_diagnostics as diagnostics  # noqa: E402
from tests.experiments.sl.test_unified import built, randomize  # noqa: E402


def finite(record) -> bool:
    if isinstance(record, dict):
        return all(finite(v) for v in record.values())
    if isinstance(record, list):
        return all(finite(v) for v in record)
    return record is None or isinstance(record, str) or bool(np.isfinite(record))


@pytest.mark.parametrize("name", ["op", "opk"])
def test_the_operator_pass_is_the_score_and_its_parts_are_read(name: str):
    config, data, model, pairs, _ = built(name)
    randomize(model)
    with torch.no_grad():  # the cell token map starts at zero: every state the same
        for parameter in model.cell_token.parameters():
            parameter.normal_(std=0.3)
    record = diagnostics.operator_record(model, data, pairs, config)
    scores = record["scores"]
    assert scores["lethality"]["metric"] >= 0 and "other_line" in scores
    # the state of a line changes the operator and the score in an untrained model
    assert record["shift"]["operator_change_with_line"] > 0
    assert record["parts"]["curvature_spread_share"] > 0
    if name == "opk":
        assert {"mean_token", "token_0_knocked", "token_2_other_line"} <= set(scores)
        assert finite(diagnostics.token_record(model, data, config))
    assert finite(diagnostics.grid_record(model, data, pairs, config))
    assert finite(diagnostics.gradient_record(model, data, pairs, config, 2))


def test_the_parts_of_the_head_in_two_parts_add_to_the_score_and_a_swap_is_its_own():
    runs = {}
    for name in ("u1", "sym_linear", "sym_mlp"):
        config, data, model, pairs, _ = built(name)
        randomize(model)
        with torch.no_grad():
            for parameter in (*model.head.parameters(), *model.cell_token.parameters()):
                parameter.normal_(std=0.3)
        acts = diagnostics.head_activations(model, data, pairs, config)
        record = diagnostics.head_record(model, data, config, acts)
        assert finite(record)
        runs[name] = (model, acts, record)
    model, acts, record = runs["u1"]
    base = diagnostics.head_scores(model, acts)
    only = {
        k: diagnostics.head_scores(model, acts, k)["score"] for k in ("prior", "delta")
    }
    # the bias is in the first part
    assert np.allclose(base["prior"] + base["delta"], base["score"], atol=1e-5)
    assert np.allclose(only["prior"], base["prior"], atol=1e-5)
    assert np.allclose(only["delta"], base["delta"], atol=1e-5)
    double = diagnostics.head_scores(model, acts, ("scale", 2.0))["score"]
    assert np.allclose(double, base["prior"] + 2 * base["delta"], atol=1e-5)
    assert record["scores"]["flag_0"]["agreement"] == pytest.approx(1.0)
    swap = diagnostics.swap_record(
        data, config, {name: run[:2] for name, run in runs.items()}
    )
    for name, (_, _, record) in runs.items():
        own = swap["head_on_backbone"][name][name]
        assert own == pytest.approx(record["scores"]["model"]["metric"])
    assert finite(diagnostics.gradient_record(model, data, pairs, config, 2))


@pytest.mark.parametrize("name", ["enc", "ops"])
def test_the_line_pass_is_the_score_and_a_patch_changes_what_it_names(name: str):
    config, data, model, pairs, _ = built(name)
    randomize(model)
    with torch.no_grad():
        for parameter in model.head.parameters():
            parameter.normal_(std=0.3)
    measured = pd.DataFrame(
        np.random.default_rng(0).normal(size=(len(data.lines), len(data.genes))),
        index=data.lines, columns=data.genes,
    )  # fmt: skip
    record = diagnostics.line_record(model, data, pairs, config, measured)
    scores, grid = record["scores"], record["grid"]
    assert grid["measured_cells"] == grid["genes"] * grid["lines"]
    assert np.isfinite(grid["effect_follows_measured"]["cells"])
    assert record["largest_difference"] < 1e-4
    model_score = scores["model"]
    assert np.mean(list(model_score["lines"].values())) == pytest.approx(
        model_score["metric"]
    )
    assert finite(scores)
    # the two parts of the line part of V are the model: neither alone is its score
    assert scores["effect_rest"]["agreement"] < 1 > scores["other_line"]["agreement"]
    assert {"mean_token_zero", "programs_masked", "program_2_other_line"} <= set(scores)
    for shares in (grid["effect"], *grid.get("layers", [])):
        assert sum(shares.values()) == pytest.approx(1.0)
    if name == "ops":
        # after the last layer only the final norm reads the other line
        last = scores[f"layer_{record['operator_layers']}"]["agreement"]
        assert last > scores["other_line"]["agreement"]
        assert scores["control_zero"]["agreement"] < 1
        assert len(grid["attention"]) == record["operator_layers"] == 2
        assert sum(grid["change"]["token_share"]) == pytest.approx(1.0)
    else:
        assert sum(grid["read"]["token_weight"]) == pytest.approx(1.0)
    sources = diagnostics.source_record(model, data, pairs, config)
    assert sources["largest_difference"] < 1e-4
    for layer in sources["attention"]:
        assert sum(layer.values()) == pytest.approx(1.0, abs=1e-4)
    assert sources["scores"]["none"]["agreement"] == pytest.approx(1.0)
    acts = diagnostics.head_activations(model, data, pairs, config)
    parts = diagnostics.head_record(model, data, config, acts)
    assert parts["scores"]["no_pair_term"]["agreement"] < 1
    model.no_pair_term = True
    without = embedding.pair_scores(
        model, data, pairs, diagnostics.Held(data, config).at, config
    )
    model.no_pair_term = False
    assert np.allclose(
        diagnostics.head_scores(model, acts, "no_pair")["score"], without, atol=1e-4
    )
    assert finite(diagnostics.grid_record(model, data, pairs, config))
    assert finite(diagnostics.gradient_record(model, data, pairs, config, 2))


@pytest.mark.parametrize("name", ["u1", "enc", "ops"])
def test_the_checks_of_the_state_repeat_the_score_and_split_the_second_part(name: str):
    from src.experiments.sl import state_checks

    config, data, model, pairs, _ = built(name)
    randomize(model)
    with torch.no_grad():
        for parameter in (*model.head.parameters(), *model.cell_token.parameters()):
            parameter.normal_(std=0.3)
    record = state_checks.protocol_record(model, data, pairs, config)
    scores = record["scores"]
    assert record["largest_difference"] < 1e-4 and finite(record)
    assert sum(record["effect"][k] for k in ("mean", "gene", "line", "gene_line")) == (
        pytest.approx(1.0)
    )
    # the patches of E are those of the head: no E is the score on the reference
    acts = diagnostics.head_activations(model, data, pairs, config)
    on_reference = diagnostics.head_record(model, data, config, acts)["scores"]
    assert scores["no_effect"]["metric"] == pytest.approx(
        on_reference["on_reference"]["metric"]
    )
    assert scores["other_line_0"]["agreement"] < 1
    assert {f"{t}_{s}" for t in state_checks.TERMS for s in ("zero", "gene_mean")} <= (
        set(scores)
    )
    lines = state_checks.has_cells(data, range(len(data.lines)))
    state = state_checks.states(model, data, lines)
    assert state.shape == (len(lines), model.width)
    kinds = state_checks.kind_record(data, {"state": state}, lines)
    assert set(kinds["state"]) >= {"cells_or_bulk_only"}


def test_two_groups_with_one_mean_are_as_far_apart_as_a_random_split():
    from src.experiments.sl import state_checks

    x = torch.randn(200, 16, generator=torch.Generator().manual_seed(0))
    same = state_checks.apart(x, range(100), range(100, 200))
    assert same["ratio"] < same["random_largest"]
    assert same["spread_first"] == pytest.approx(4.0, rel=0.1)  # sqrt of 16 columns
    x[:100] += 1.0
    moved = state_checks.apart(x, range(100), range(100, 200))
    assert moved["ratio"] > moved["random_largest"]


def test_the_bound_adds_the_measured_residual_of_the_two_genes_to_the_score():
    from src.experiments.sl import state_checks

    config, data, model, pairs, _ = built("enc")
    randomize(model)
    rng = np.random.default_rng(0)
    gene_effect = pd.DataFrame(
        rng.normal(size=(len(data.lines), len(data.genes))),
        index=data.lines, columns=data.genes,
    )  # fmt: skip
    rows = data.rows
    line, a, b = rows["line"].to_numpy(), pairs.a.numpy(), pairs.b.numpy()
    values = gene_effect.to_numpy()
    # the label: the two genes of a pair have a low GeneEffect in the line
    low = -(values[line, a] + values[line, b])
    data.rows = rows.assign(
        label=(low > pd.Series(low).groupby(line).transform("median")).astype(float)
    )
    score = 0.5 * data.rows["label"].to_numpy() + rng.normal(size=len(rows))
    record = state_checks.bound_record(data, pairs, config, score, gene_effect)
    scores = record["scores"]
    assert record["lines"] == 4 and record["rows"] == record["rows_with_the_terms"]
    assert scores["training"]["metric"] > scores["model"]["metric"] + 0.2
    assert scores["held_out"]["metric"] > scores["model"]["metric"] + 0.2
    assert record["weights"]["training"][1] > 0
    assert record["weights"]["terms_alone"][0] > 0
    pairs.anchors = ((1, 2),)
    pairs.a[rows.index[rows.split.eq("val")][0]] = len(data.genes)
    composite = state_checks.bound_record(data, pairs, config, score, gene_effect)
    assert composite["rows_with_the_terms"] == record["rows"] - 1
    assert scores["terms_alone"]["metric"] > scores["model"]["metric"]
    assert set(scores["held_out"]["lines"]) == set(scores["model"]["lines"])


def test_the_terms_of_the_line_contrast_add_to_its_score_and_a_patch_moves_it():
    from src.experiments.sl import state_checks

    config, data, model, pairs, _ = built("lc")
    randomize(model)
    data.real[48:52] = True  # the validation lines: one kind
    record = state_checks.contrast_record(model, data, pairs, config)
    assert record["largest_difference"] < 1e-4 and record["lines"] == 4
    assert record["reference_lines"] == 4
    scores = record["scores"]
    model_metric = scores["model"]["metric"]
    assert {f"{t}_{s}" for t in state_checks.TERMS for s in ("zero", "gene_mean")} <= (
        set(scores)
    )
    for name in ("static", "no_effect", "effect_gene_mean", "other_line_0"):
        assert scores[name]["agreement"] < 1.0
    assert (
        abs(sum(record["effect"][k] for k in ("mean", "gene", "line", "gene_line")) - 1)
        < 1e-9
    )
    assert record["rank"]["effect"] > 1 and model_metric == model_metric
    # without a line part in the head, every patch of it is the model's score
    for layer in model.head[1:]:
        torch.nn.init.zeros_(layer.weight)
    record = state_checks.contrast_record(model, data, pairs, config)
    assert (
        record["scores"]["effect_rest"]["metric"] == record["scores"]["model"]["metric"]
    )
    assert record["scores"]["static"]["metric"] == record["scores"]["model"]["metric"]


def test_the_ridge_from_the_line_part_finds_a_planted_readout():
    from src.experiments.sl import state_checks

    config, data, model, _, _ = built("lc")
    randomize(model)
    readout, fit = model.geneeffect_head["residual"].weight, data.fit
    planted = readout.detach().clone()
    with_it = embedding.predict_dependency(model, data, fit, config)
    readout.data.zero_()
    without = embedding.predict_dependency(model, data, fit, config)
    # targets whose residual is the planted term of the model's own pass
    means = data.gene_means
    zero = (
        means.mean + means.residual_scale[0] + means.kind_shift[data.real[fit].long()]
    )
    data.targets[fit] = (zero - data.centre) / data.scale + (with_it - without).to(zero)
    found, shares = state_checks.ridge_readout(model, data)
    # below 1 by the ridge alone
    assert torch.cosine_similarity(found, planted).item() > 0.99
    assert shares["ridge"] > 0.99 and shares["readout"] == 0


def test_the_contrast_pass_is_the_score_and_a_patch_changes_what_it_names():
    from src.experiments.sl import state_checks

    config, data, model, pairs, _ = built("lc")
    randomize(model)
    data.real[48:52] = True  # the validation lines: one kind
    record = diagnostics.contrast_state_record(model, data, pairs, config)
    assert record["largest_difference"] < 1e-4 and finite(record)
    scores, kind = record["scores"], record["kinds"]["cells"]
    assert kind["step_sum"] < 1e-4 and kind["hidden_input"]["gene_line"] < 1e-9
    assert scores["other_line_0"]["agreement"] < 1 > scores["static"]["agreement"]
    # the same patches as the checks of the state, which read no traced pass
    checks = state_checks.contrast_record(model, data, pairs, config)["scores"]
    for name in ("static", "no_effect", "effect_gene_mean", "effect_rest", "sum_zero"):
        assert scores[name]["metric"] == pytest.approx(checks[name]["metric"])
    train = diagnostics.contrast_state_record(
        model, data, pairs, config, "train", False
    )
    assert (
        set(train["kinds"]) == {"cells", "bulk_only"}
        and "in_span" not in (train["scores"])
    )
    gradients = diagnostics.gradient_record(model, data, pairs, config, 2)
    assert finite(gradients) and gradients["adapter_all_norm_ge_residual"] > 0
