"""The shared multi-task stage one (Arm C, plan Task 13) on the synthetic world of
``test_embedding``: each step reads one GeneEffect, one static S1 and one context
batch at the weights 1 : 0.5 : 0.5; the composite holdout stops the run; the static
pair encoder reads the model's own width-64 gene encoder, which has no free offset;
the context loss reaches the shared backbone; the whole-model phase reads the shared
stage one's own GI loss."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments.sl import embedding, gi_context, gi_shared
from src.experiments.sl.gi_static import Rows
from src.model.sl_embedding import WIDTH
from tests.experiments.sl.test_embedding import SECOND_ORDER_CONFIG, _second_order_world

SHARED_CONFIG = SECOND_ORDER_CONFIG | {
    "model": SECOND_ORDER_CONFIG["model"]
    | {"second_order": SECOND_ORDER_CONFIG["model"]["second_order"]
       | {"shared": True, "gi_weight": 0.2, "context_trainable": True}},
    "stage_one": SECOND_ORDER_CONFIG["stage_one"] | {"max_epochs": 2},
}  # fmt: skip
LOSS = {"delta": 1.0, "tau_static": 1.5, "tau_context": 1.0, "sigma": 1.0,
        "alpha_neg": 4.0, "alpha_pos": 2.0, "w_max": 5.0, "margin": 1.0,
        "lambda_xline": 1.0}  # fmt: skip


def shared_world():
    """The second-order world, its model, and the GI inputs of the shared stage one in
    memory: S1 rows on the gene axis, and context rows of the benchmark's keys on the
    8 SL training lines (``train6`` and ``train7`` held out) whose node tables are the
    world's."""
    _, data = _second_order_world()
    torch.manual_seed(0)
    model = embedding.build_model(SHARED_CONFIG, data)
    rng = np.random.default_rng(0)
    genes = len(data.genes)
    relations = rng.normal(size=(50, 13)).astype(np.float32)
    a, b = rng.integers(0, genes, size=(2, 200))
    s1 = Rows(a, b, rng.integers(0, 50, 200), rng.normal(size=200).astype(np.float32),
              np.ones(200, np.float32))  # fmt: skip

    keys = data.rows.groupby("gi_key")[["gene_a", "gene_b"]].first().iloc[:12]
    lines = [f"train{i}" for i in range(8)]
    raw = pd.DataFrame(
        [(g.gene_a, g.gene_b, m, float(rng.normal()) + (2.0 if i < 3 else 0.0))
         for _, g in keys.iterrows() for i, m in enumerate(lines)],
        columns=["gene_a", "gene_b", "model_id", "y"],
    ).assign(study="St", combinatorial=True, source="C1")  # fmt: skip
    raw = raw.assign(list_id="St|" + raw["model_id"], call=(raw["y"] > 1).astype(float))
    key_at = pd.Index(list(zip(keys.gene_a, keys.gene_b)))
    used = keys.index.to_numpy()
    term = data.second_order
    node_lines = [data.lines.index(m) for m in lines]

    def inputs(holdout: set[str]) -> gi_context.Inputs:
        table = gi_context.deviation(raw, holdout)
        row_key = key_at.get_indexer(list(zip(table.gene_a, table.gene_b)))
        return gi_context.Inputs(
            table=table, rel=term["rel"][used], nodes=term["nodes"][used],
            roles=term["roles"][used], mask=term["mask"][used],
            stratum=term["strata"][used], z_pair=torch.zeros(len(used), 64),
            u_pca=term["u_pca"],
            values=data.gi_nodes[data.in_line_at[node_lines]].clone(),
            row_key=torch.tensor(row_key),
            row_line=torch.tensor([lines.index(m) for m in table["model_id"]]),
            target=torch.tensor(table["dy"].to_numpy(), dtype=torch.float32),
            holdout=table["holdout"].to_numpy(dtype=bool),
            pairs=gi_context.rank_pairs(table, LOSS["margin"]), stage1a=True,
            slots="reporters",
        )  # fmt: skip

    shared = gi_shared.build_shared(
        model, data, SHARED_CONFIG, s1, relations, inputs({"train6", "train7"}),
        inputs(set()), node_lines, batch=32,
    )  # fmt: skip
    return data, model, shared


def test_shared_batches_cycle_in_ratio():
    # one step: one batch of each kind, summed at 1 : 0.5 : 0.5
    calls = []

    def part(name: str, value: float):
        return lambda: calls.append(name) or torch.tensor(value)

    total, parts = gi_shared.cycle_loss(
        {"geneeffect": part("geneeffect", 2.0), "static": part("static", 4.0),
         "context": part("context", 8.0)}
    )  # fmt: skip
    assert sorted(calls) == ["context", "geneeffect", "static"]
    assert float(total) == 2.0 + 0.5 * 4.0 + 0.5 * 8.0
    assert parts == {"geneeffect": 2.0, "static": 4.0, "context": 8.0}
    # the run: every epoch has as many batches of each kind
    data, model, shared = shared_world()
    history = gi_shared.train_shared(
        model, data, SHARED_CONFIG, torch.Generator().manual_seed(0), shared, LOSS
    )
    for record in history[1:]:
        counts = record["batches"]
        assert counts["geneeffect"] > 0
        assert counts["geneeffect"] == counts["static"] == counts["context"]
        assert np.isfinite(record["composite"])


def test_composite_stop_uses_both_losses():
    def run(context: list[float]) -> tuple[list[dict], dict]:
        geneeffect = iter([1.0, 0.8] + [0.8] * 10)  # stops falling after epoch 1
        held = iter(context)
        state = {"epoch": 0}
        restored = {}

        def epoch() -> dict:
            state["epoch"] += 1
            return {"train_loss": 0.0}

        history = gi_shared.composite_epochs(
            epoch, lambda: (next(geneeffect), next(held)),
            lambda: dict(state), restored.update, max_epochs=6, patience=2,
        )  # fmt: skip
        return history, restored

    falling = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7]
    history, restored = run(falling)
    assert [r["epoch"] for r in history] == list(range(7))  # no early stop
    assert restored == {"epoch": 6}
    assert history[3]["composite"] == pytest.approx(0.5 * 0.8 + 0.5 * 0.85)
    flat = [1.0, 0.9] + [0.9] * 10
    history, restored = run(flat)
    assert history[-1]["epoch"] == 3 and restored == {"epoch": 1}


def test_context_gradient_reaches_the_shared_backbone():
    data, model, shared = shared_world()
    with torch.no_grad():  # a trained cell token map: the basal state is not zero
        torch.manual_seed(1)
        torch.nn.init.normal_(model.cell_token[-1].weight, std=0.5)
    gi_shared.refresh(model, data, shared, chunk=64)
    # with every cell and no gradient, the live values are the refreshed tables'
    rows = torch.arange(len(shared.inputs.target))
    every = SHARED_CONFIG | {"cells": SHARED_CONFIG["cells"]
                             | {"per_step": 10**6, "dropout": 0.0}}  # fmt: skip
    with gi_shared.evaluating(model), torch.no_grad():
        live = gi_shared.live_values(
            model, data, every, shared, rows, torch.Generator().manual_seed(0)
        )
    torch.testing.assert_close(
        live, shared.inputs.node_values(rows), atol=2e-3, rtol=2e-3
    )
    model.zero_grad(set_to_none=True)
    loss = gi_shared.context_loss(
        model, data, SHARED_CONFIG, shared, torch.Generator().manual_seed(0), LOSS
    )
    loss.backward()

    def moved(module: torch.nn.Module) -> bool:
        return any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
        )

    # the live V(g, c) - V(g, c_ref) reads the shared gene encoder and the cell
    # token map; z_pair stays detached (spec: sg(z_pair))
    assert moved(model.gene_encoder) and moved(model.gene_map)
    assert moved(model.cell_token)
    assert moved(model.second_order.context)
    assert not shared.inputs.z_pair.requires_grad
    assert not moved(shared.static)


def test_shared_gene_vectors_have_no_offset(monkeypatch):
    data, model, shared = shared_world()
    assert "deviation" not in dict(model.named_parameters())
    assert torch.equal(model.gene_vectors(), model.source_vectors())
    # one width-64 gene encoder: the static pair encoder reads it directly,
    # GeneEffect through the 64 -> 32 map
    assert model.wide_vectors().shape[1] == 64 and model.gene_encoder.width == 64
    assert model.gene_map.weight.shape == (WIDTH, 64)
    a, b = torch.tensor([0, 1]), torch.tensor([2, 3])
    rel = torch.zeros(2, 13)
    wide = model.wide_vectors()
    with gi_shared.evaluating(shared.static), torch.no_grad():  # no dropout
        before = gi_shared.pair_z(model, shared, a, b, rel)
        assert torch.equal(before, shared.static.pair(wide[a], wide[b], rel))
    with torch.no_grad():
        next(model.gene_encoder.parameters()).add_(1.0)
    with gi_shared.evaluating(shared.static), torch.no_grad():
        assert not torch.allclose(before, gi_shared.pair_z(model, shared, a, b, rel))
    # no phase trains an offset: stage one, then the whole-model phase of stage two
    gi_shared.train_shared(
        model, data, SHARED_CONFIG, torch.Generator().manual_seed(0), shared, LOSS
    )

    # the whole-model phase reads the shared stage one's own GI loss, never the
    # decoupled arms' (gi_context.gi_reg_batch)
    def refused(*_, **__):
        raise AssertionError("Arm C read the decoupled GI loss")

    monkeypatch.setattr(gi_context, "gi_reg_batch", refused)
    monkeypatch.setattr(embedding, "gi_regularisation", refused)
    build, calls = data.second_order["gi_loss"], []

    def counted():
        loss_of = build()
        return lambda encoder: calls.append(encoder) or loss_of(encoder)

    data.second_order["gi_loss"] = counted
    embedding.fit_pairs(
        model, data, embedding.pair_rows(data, SHARED_CONFIG),
        SHARED_CONFIG | {"stage_two": SHARED_CONFIG["stage_two"]
                         | {"max_epochs": 1, "steps_per_epoch": 2}},
        torch.Generator().manual_seed(1), 1.0,
    )  # fmt: skip
    assert calls and all(c is model.second_order.context for c in calls)
    assert not any(p.requires_grad for p in shared.readout.parameters())
    assert not model.deviation.any()
    assert torch.equal(model.gene_vectors(), model.source_vectors())
    # z_pair of the benchmark keys and the node tables come from the shared model
    at = torch.tensor(data.rows["gi_key"].to_numpy())
    assert torch.equal(model.second_order.z_pair, data.second_order["z_pair"])
    assert model.second_order.z_pair[at].abs().sum() > 0
    # a config that keeps a free per-gene vector is refused
    order = SHARED_CONFIG["model"]["second_order"]
    for model_part in ({"fusion": "loading"},
                       {"second_order": order | {"static": None}}):  # fmt: skip
        bad = SHARED_CONFIG | {"model": SHARED_CONFIG["model"] | model_part}
        with pytest.raises(ValueError, match="shared"):
            embedding.validate_second_order(bad)
