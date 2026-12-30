"""The diagnostics of the unified runs (src/experiments/sl/unified_diagnostics.py) on
the synthetic world of the unified tests: each traced pass is the model's score, and
a patch changes what it names."""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("nnsight")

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
