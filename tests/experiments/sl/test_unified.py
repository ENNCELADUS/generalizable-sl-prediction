"""The unified SL multitask study (src/experiments/sl/unified.py,
src/model/sl_unified.py) on the synthetic world of the embedding tests: the three
model forms, the task routes, GradNorm, ForkMerge, the restart of a fit and the
scoring. No test needs Stack's weights or the H20's data."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments.sl import embedding, embedding_queue, unified, unified_response
from src.model.sl_embedding import PLAIN, SYMMETRIC
from src.model.sl_unified import GATE_START
from src.model.token_encoders import CellStateEncoder, GeneTokenEncoder, mod_drop
from tests.experiments.sl.test_embedding import CM_MIS, distinct_world, stage_two
from tests.experiments.sl.test_live_encoder import live_world

S, G, R = "sl", "ge", "response"
BASE = stage_two(cm_mis=CM_MIS, max_epochs=2, steps_per_epoch=3)
BASE = BASE | {
    "model": BASE["model"] | {"fusion": "adapter"},
    "cells": BASE["cells"] | {"dropout": 0.0},
    "alignment": None,
}
ORDER = ("fm3p fm3h fm2h fm2p u0 u1 u2p u2h fm1 gnp gnh u3 u4h u4p g4p g4h "
         "g3p g3h g5h g5p g1 g2 g0 gc").split()  # fmt: skip


def arm(form, tasks, response=None, branches=(), **changes) -> dict:
    return {"form": form, "tasks": tasks, "response": response,
            "branches": list(branches), "gate": False, "detach": False,
            "basal": True, "weighting": "sum", "fork": None} | changes  # fmt: skip


SIZES = {"gene_layers": 1, "cell_layers": 1, "programs": 3, "dropout": 0.1}
ARMS = {
    "u0": arm("shared", [S]),
    "u1": arm("shared", [S, G]),
    "sym_linear": arm("shared", [S, G], head="sym_linear"),
    "sym_mlp": arm("shared", [S, G], head="sym_mlp"),
    "decoupled_mlp": arm("shared", [S, G], head="decoupled_mlp"),
    "decoupled_res_mlp": arm("shared", [S, G], head="decoupled_res_mlp"),
    "op": arm("operator", [S, G], tokens=None),
    "opk": arm("operator", [S, G], tokens=3),
    "enc": arm("shared", [S, G], encoders=SIZES),
    "con": arm("shared", [S, G], encoders=SIZES, contrast=True),
    "ops": arm("shared", [S, G], encoders=SIZES | {"operator_layers": 2}),
    "lc": arm(
        "shared",
        [S, G],
        encoders=SIZES | {"programs": 0, "line_contrast": 3},
        geneeffect="mean_residual",
    ),
    "u2": arm("shared", [S, G, R], "pcs"),
    "u4": arm("private", [S, G, R], "pcs"),
    "g0": arm("pair", [S], basal=False),
    "g3": arm("pair", [S, G, R], "pcs", [G, R]),
    "g4": arm("pair", [S, G, R], "pcs", [G, R], gate=True),
    "g5": arm("pair", [S, G, R], "pcs", [G, R], gate=True, detach=True),
    "gc": arm("pair", [S], None, [G, R], gate=True),
    "gn": arm("shared", [S, G, R], "pcs", weighting="gradnorm"),
    "fm3": arm("shared", [S, G, R], "pcs", fork=[[S], [S, G], [S, R]]),
}


def toy_response(data: embedding.Data) -> unified_response.Response:
    """60 profiles of five outputs in six fit lines with cells and two source
    groups; every tenth profile is of a held target."""
    g = torch.Generator().manual_seed(0)
    fit = data.fit[:6].cpu()
    return unified_response.Response(
        line=fit[torch.randint(len(fit), (60,), generator=g)],
        gene=torch.randint(len(data.genes), (60,), generator=g),
        group=torch.randint(2, (60,), generator=g),
        target=torch.randn(60, 5, generator=g),
        held=torch.arange(60) % 10 == 0,
        sources=["a", "b"],
        record={},
        generator=torch.Generator().manual_seed(5),
    )


def by_kind(data: embedding.Data) -> embedding.Data:
    """``data`` with two kinds of lines (each second line is bulk-only) and the
    targets of the line contrast."""
    data.real = torch.arange(len(data.lines)) % 2 == 0
    values = data.targets[data.fit].double().numpy() * data.scale + data.centre
    fit = pd.DataFrame(values, index=[data.lines[i] for i in data.fit.tolist()])
    embedding.study_targets(data, fit, True)
    return data


def built(name: str, seed: int = 0, **stage):
    """The config, the data, the model, the pair rows and the response of an arm."""
    base = BASE | {"seed": seed, "stage_two": BASE["stage_two"] | stage}
    config = unified.resolve(base, ARMS[name], "unified", "manifest")
    data = distinct_world()
    if name == "lc":
        by_kind(data)
    response = toy_response(data) if ARMS[name]["response"] else None
    torch.manual_seed(seed)
    model = unified.build(config, data, response)
    return config, data, model, embedding.pair_rows(data, config), response


def randomize(model) -> None:
    """Values in the layers of the forms that start at zero."""
    torch.manual_seed(1)
    for module in (model.private, model.branch, model.fusion, model.gate,
                   model.correction):  # fmt: skip
        for parameter in module.parameters():
            torch.nn.init.normal_(parameter, std=0.3)
    if model.transition is not None:
        torch.nn.init.normal_(model.transition.out.weight, std=0.3)


def grads(loss, model) -> dict[str, bool]:
    """Whether ``loss`` has a gradient at each parameter."""
    model.zero_grad(set_to_none=True)
    loss.backward()
    return {
        name: p.grad is not None and bool(p.grad.ne(0).any())
        for name, p in model.named_parameters()
    }


def first_losses(name: str) -> tuple[dict, object]:
    config, data, model, pairs, response = built(name)
    generators = {t: embedding.part_generator(0, unified.PARTS[t]) for t in (S, G)}
    batch = next(iter(embedding.make_cm_mis_loader(pairs.cm_mis, seed=0)))
    parts = unified.task_losses(
        model, data, pairs, config, batch, generators, response,
        config["unified"]["tasks"],
    )  # fmt: skip
    return parts, model


# ------------------------------------------------------------------- the configs


def test_the_queue_holds_24_strict_configs_and_each_of_72_runs_once(tmp_path):
    paths = [Path(p) for p in Path("configs/sl/unified_queue.txt").read_text().split()]
    assert [p.stem for p in paths] == [f"unified_{name}" for name in ORDER]
    default = embedding.load_config(Path("configs/sl/cm_mis.yaml"))
    for path in paths:
        config = unified.load_config(path)
        # the SL model, its sampler and its rates are the default's
        for key in ("stage_two", "stage_one", "cells", "eval", "split", "labels"):
            assert config[key] == default[key]
        assert config["task"] == "unified"
        assert (config["encoder"] is None) == (path.stem == "unified_g0")
    shards = [
        [job[1] for seed in range(3)
         for job in embedding_queue.pending(paths, (i, 2), seed)]
        for i in range(2)
    ]  # fmt: skip
    assert len(shards[0]) == len(shards[1]) == 36
    assert len({*shards[0], *shards[1]}) == 72
    assert shards[0][:2] == ["unified_fm3p_seed0", "unified_fm2h_seed0"]
    assert "unified_g4p_seed2" in {*shards[0], *shards[1]}
    text = Path("configs/sl/unified_u2p.yaml").read_text()
    for change, message in (
        (("weighting: sum", "weighting: sum\n  rank: 8"), "unknown"),
        (("response: pcs", "response: null"), "unified.response"),
        (("form: shared", "form: pair"), "branch"),
        (("fork: null", "fork: [[sl], [sl]]"), "unified.fork"),
        (("basal: true", "basal: false"), "unified.basal"),
    ):
        wrong = tmp_path / "wrong.yaml"
        wrong.write_text(text.replace(*change))
        with pytest.raises(ValueError, match=message):
            unified.load_config(wrong)
    forked = ARMS["fm3"] | {"weighting": "gradnorm"}
    with pytest.raises(ValueError, match="gradnorm"):
        unified.check_arm(forked)


HEAD_ARMS = (*SYMMETRIC, "decoupled_mlp", "decoupled_res_mlp")


@pytest.mark.parametrize("head", HEAD_ARMS)
def test_a_head_arm_config_is_the_default_but_for_the_head(head, tmp_path):
    path = Path(f"configs/sl/unified_u1_{head}.yaml")
    default = unified.load_config(Path("configs/sl/unified_u1.yaml"))
    config = unified.load_config(path)
    # the default names no head: its config, and so its manifest, are as before
    assert default["model"]["head"] == "decoupled" and "head" not in default["unified"]
    assert config["model"]["head"] == config["unified"]["head"] == head
    assert config["unified"] == default["unified"] | {"head": head}
    assert config["model"] == default["model"] | {"head": head}
    assert {k: v for k, v in config.items() if k not in ("model", "unified")} == {
        k: v for k, v in default.items() if k not in ("model", "unified")
    }
    explicit = unified.resolve(BASE, ARMS["u1"] | {"head": "decoupled"}, "t", None)
    assert explicit["model"] == unified.resolve(BASE, ARMS["u1"], "t", None)["model"]
    text = path.read_text()
    for change in (
        (f"head: {head}", "head: mlp"),
        ("form: shared", "form: private"),
    ):
        wrong = tmp_path / "wrong.yaml"
        wrong.write_text(text.replace(*change))
        with pytest.raises(ValueError, match="unified.head"):
            unified.load_config(wrong)
    # what the head does not read, or what would add a term to its score
    for wrong in (
        BASE | {"cells": BASE["cells"] | {"subgroups": {"count": 2}}},
        BASE | {"model": BASE["model"] | {"pair_lookup": {"by_study": False}}},
        BASE | {"model": BASE["model"] | {"pair_channels": {"x": {}}}},
    ):
        if head in PLAIN:
            with pytest.raises(ValueError, match=f"unified.head {head}"):
                unified.resolve(wrong, ARMS[head], "t", None)
        unified.resolve(wrong, ARMS["u1"], "t", None)  # the default head takes them


# ------------------------------------------------------------------- the model


@pytest.mark.parametrize("head", HEAD_ARMS)
def test_a_head_arm_starts_as_the_default_and_trains_every_part(head):
    """The arm is the default model but for its head: one start, the head at the
    stage's learning rate, an SL gradient at the head and the backbone, and every
    control of the basal input (a symmetric head: with no reference input)."""
    config, data, model, pairs, _ = built(head)
    default = built("u1")[2].state_dict()
    for name, value in model.state_dict().items():
        assert name.startswith("head.") or torch.equal(value, default[name]), name
    groups = embedding.pair_groups(model, config, True, False)
    own = {id(p) for p in model.head.parameters()}
    assert {id(p) for p in groups[0]["params"]} == own and "lr" not in groups[0]
    slow = config["stage_two"]["backbone_learning_rate"]
    for group in groups[1:]:
        assert group["lr"] == slow and not own & {id(p) for p in group["params"]}
    parts, model = first_losses(head)
    seen = grads(parts[S], model)
    for part in ("head.", "fusion.", "gene_encoder."):
        assert any(v for k, v in seen.items() if k.startswith(part)), part
    seen = grads(parts[G], model)
    assert not any(v for k, v in seen.items() if k.startswith("head."))
    line = int(data.rows["line"].iloc[0])
    reference = embedding.one_line(model, data, line, None, None).reference
    assert (reference is None) == (head in SYMMETRIC)
    every = np.arange(len(data.rows))
    scores = embedding.pair_scores(model, data, pairs, every, config)
    controls = embedding.basal_input_controls(model, data, pairs, config, every)
    assert {"mean_input", "other_line", "no_cells"} <= set(controls)
    assert all(np.isfinite(c).all() and c.shape == scores.shape
               for c in controls.values())  # fmt: skip


OPERATORS = ("op", "opk")


def operator_scores(model, data, a, b, line: int = 0) -> torch.Tensor:
    u = model.gene_vectors()
    tokens = embedding.one_line(model, data, line, None, None)
    return model.pair(u[a], u[b], torch.ones(len(a)), tokens, {}, {})


@pytest.mark.parametrize("name", OPERATORS)
def test_the_operator_score_is_a_second_difference_of_one_readout(name: str):
    _, data, model, _, _ = built(name)
    randomize(model)
    a, b = torch.tensor([0, 3, 7, 11]), torch.tensor([5, 9, 2, 7])  # gene 7: no vector
    with torch.no_grad():
        one = operator_scores(model, data, a, b)
        assert torch.equal(one, operator_scores(model, data, b, a))
        # a gene without a vector leaves the state: no score and no GeneEffect
        assert one[[0, 1]].ne(0).all() and not one[[2, 3]].any()
        tokens = embedding.line_tokens(model, data, torch.tensor([0, 1]), None, None)
        genes = torch.tensor([7, 3])
        z = model.readout(*model.read(model.gene_vectors()[genes], tokens))
        # f(state) - f(state) from two batch shapes: zero to rounding (1.5e-8 on
        # some CPUs of the GitHub runners), not bit for bit
        assert z.shape == (2, 2, 1) and z[:, 0].abs().max() < 1e-6
        assert z[:, 1].abs().min() > 1e-4
        # the bias of the readout cancels in the score, the lethality and GeneEffect
        model.part = "lethality"
        lethal = operator_scores(model, data, a, b)
        model.geneeffect_head["value"][-1].bias += 3.0
        assert torch.allclose(lethal, operator_scores(model, data, a, b), atol=1e-5)
        model.part = "epistasis"
        assert torch.allclose(one, operator_scores(model, data, a, b), atol=1e-5)
        again = model.readout(*model.read(model.gene_vectors()[genes], tokens))
        assert torch.allclose(z, again, atol=1e-5)
        assert not torch.allclose(one, lethal, atol=1e-3)
        # main effects alone give no score: an operator that does not read the
        # state under a linear readout
        model.fusion["adapter"][0].weight[:, model.width :] = 0
        model.geneeffect_head["value"] = torch.nn.Linear(model.width, 1)
        flat = operator_scores(model, data, a, b)
        assert flat.abs().max() < 1e-5 < one.abs().max() / 100
        model.part = "lethality"
        assert operator_scores(model, data, a, b)[:2].abs().min() > 1e-3


@pytest.mark.parametrize("name", OPERATORS)
def test_the_sl_loss_of_the_first_update_trains_the_operator_and_the_readout(name):
    parts, model = first_losses(name)
    assert torch.tanh(model.operator_gate).item() == pytest.approx(GATE_START)
    assert float(model.score_scale) == 0 and len(list(model.head.parameters())) == 0
    trained = grads(parts[S], model)
    names = ["operator_gate", "score_scale", "fusion.adapter.0.weight",
             "fusion.adapter.2.weight", "geneeffect_head.value.0.weight",
             "geneeffect_head.value.2.weight", "deviation"]  # fmt: skip
    if name == "opk":
        names += ["queries", "cell_token.1.weight", "cell_token.3.weight",
                  "cell_block.q.weight", "cell_block.ff.2.weight", "pool.v.weight",
                  "pool.temperature"]  # fmt: skip
    assert [n for n in names if not trained[n]] == []
    assert grads(parts[G], model)["fusion.adapter.2.weight"]


def test_the_tokens_of_a_line_do_not_change_with_the_order_or_the_copies_of_a_cell():
    _, data, model, _, _ = built("opk")
    expression = data.expression[:2]
    g = torch.Generator().manual_seed(0)
    cells = torch.randn(2, 300, data.cells.shape[1], generator=g)
    mask = torch.ones(2, 300, dtype=torch.bool)
    mask[1, 5:] = False  # the second line has five cells
    with torch.no_grad():
        z = model.tokens(expression, cells, mask).cells
        assert z.shape == (2, 3, model.width) and z.std(dim=1).gt(0).all()
        order = torch.cat([torch.randperm(256, generator=g), torch.arange(256, 300)])
        again = model.tokens(expression, cells[:, order], mask[:, order]).cells
        assert torch.allclose(z, again, atol=1e-5)
        # a training set: the five cells, then copies of them that the mask hides
        copies = torch.cat([cells[1:, :5], cells[1:, torch.randint(5, (251,))]], dim=1)
        some = torch.arange(256)[None] < 5
        one = model.tokens(expression[1:], copies, some).cells
        assert torch.allclose(z[1], one[0], atol=1e-5)
        own = model.tokens(expression[1:], cells[1:, :5], mask[1:, :5]).cells
        assert torch.allclose(z[1], own[0], atol=1e-5)
        # more cells than a set: the mean of the sets' tokens, by their cells
        first = model.tokens(expression[:1], cells[:1, :256], mask[:1, :256]).cells
        rest = model.tokens(expression[:1], cells[:1, 256:], mask[:1, 256:]).cells
        assert torch.allclose(z[0], (256 * first[0] + 44 * rest[0]) / 300, atol=1e-5)
        # no cell: zero tokens, and the state is the basal mean token alone
        none = model.tokens(expression, cells, torch.zeros_like(mask))
        assert not none.cells.any()
        state, there = model.state(none)
        assert torch.equal(state[:, 0], none.mean) and there.sum(1).tolist() == [1, 1]
        state, there = model.state(model.tokens(expression))
        assert state.shape == (2, 1, model.width) and there.all()


@pytest.mark.parametrize("name", OPERATORS)
def test_the_gate_and_the_scale_are_the_head_group_without_weight_decay(name):
    config, _, model, _, _ = built(name)
    groups = unified.groups(model, config)
    head = groups[0]
    assert [id(p) for p in head["params"]] == [
        id(model.operator_gate), id(model.score_scale)
    ]  # fmt: skip
    assert head["weight_decay"] == 0.0 and "lr" not in head
    rate = {id(p): g.get("lr") for g in groups for p in g["params"]}
    shared = [*model.fusion.parameters(), *model.geneeffect_head.parameters(),
              *model.cell_token.parameters(), model.deviation]  # fmt: skip
    if name == "opk":
        shared += [model.queries, *model.cell_block.parameters(),
                   *model.pool.parameters()]  # fmt: skip
    backbone = config["stage_two"]["backbone_learning_rate"]
    assert {rate[id(p)] for p in shared} == {backbone}
    assert len(rate) == sum(len(g["params"]) for g in groups)
    # the line head, which no unified arm trains
    left = {n.split(".")[0] for n, p in model.named_parameters() if id(p) not in rate}
    assert left == {"line_head", "in_line"}


def test_an_operator_config_is_the_default_but_for_the_arm_and_the_cells(tmp_path):
    default = unified.load_config(Path("configs/sl/unified_u1.yaml"))
    for stem, tokens in (("unified_operator", None), ("unified_operator_tokens", 8)):
        config = unified.load_config(Path(f"configs/sl/{stem}.yaml"))
        assert config["unified"] == default["unified"] | {
            "form": "operator", "tokens": tokens
        }  # fmt: skip
        assert config["model"] == default["model"] | {"head": "linear"}
        cells = {"subgroups": None, "components": None} if tokens else {}
        assert config["cells"] == default["cells"] | cells
        for key in set(default) - {"unified", "model", "cells"}:
            assert config[key] == default[key]
    text = Path("configs/sl/unified_operator_tokens.yaml").read_text()
    for change, message in (
        (("  tokens: 8\n", ""), "unified.tokens"),
        (("tokens: 8", "tokens: 0"), "unified.tokens"),
        (("form: operator", "form: shared"), "unified.tokens"),
        (("tasks: [sl, ge]", "tasks: [sl]"), "operator form"),
        (("fork: null", "fork: [[sl], [sl, ge]]"), "operator form"),
    ):
        path = tmp_path / "bad.yaml"
        path.write_text(text.replace(*change))
        with pytest.raises(ValueError, match=message):
            unified.load_config(path)
    base = embedding.load_config(Path("configs/sl/cm_mis.yaml"))
    lookup = base | {"model": base["model"] | {"state_norm": True}}
    with pytest.raises(ValueError, match="unified.form operator"):
        unified.resolve(lookup, ARMS["op"], "unified", None)


@pytest.mark.parametrize("name", ["u4", "g3", "g5", "enc", "con", "ops", "lc"])
def test_a_score_is_the_same_for_the_two_orders_of_a_pair(name: str):
    _, data, model, _, _ = built(name)
    randomize(model)
    if name in ("con", "ops"):  # in training each call has its own dropout draw
        model.eval()
    u = model.gene_vectors()
    a, b = torch.tensor([0, 3, 7, 11]), torch.tensor([5, 9, 2, 7])
    flag = torch.ones(4)
    tokens = embedding.one_line(model, data, int(data.rows["line"].iloc[0]), None, None)
    one = model.pair(u[a], u[b], flag, tokens, tokens.of(a), tokens.of(b))
    two = model.pair(u[b], u[a], flag, tokens, tokens.of(b), tokens.of(a))
    assert torch.allclose(one, two, atol=1e-6) and one.std() > 0


@pytest.mark.parametrize("name", ["u4", "g3"])
def test_a_gene_without_a_vector_has_a_zero_representation(name: str):
    _, data, model, _, _ = built(name)
    randomize(model)
    genes = torch.tensor([7, 3])  # the world's gene 7 has no vector
    tokens = embedding.line_tokens(model, data, torch.tensor([0, 1]), None, None)
    for task in (S, G, R):
        gene, z = model.represent(task, model.gene_vectors()[genes], tokens)
        own = model.own(task, gene, z)
        assert not z[:, 0].any() and not own[:, 0].any()
        assert z[:, 1].any() and own[:, 1].any()
    out = model.readout(gene, z)
    assert not out[:, 0].any() and out[:, 1].any()


def test_the_arms_of_a_seed_start_from_one_model():
    states = {name: built(name)[2].state_dict() for name in ("u0", "u2", "u4", "g4")}
    for name in ("u2", "u4", "g4"):
        shared = states["u0"].keys() & states[name].keys()
        assert {"gene_encoder", "fusion", "head", "cell_token"} <= {
            key.split(".")[0] for key in shared
        }
        assert all(torch.equal(states["u0"][k], states[name][k]) for k in shared)
    assert not torch.equal(
        states["u0"]["head.0.weight"],
        built("u0", seed=1)[2].state_dict()["head.0.weight"],
    )
    # a decoder changes no SL draw and no SL score: the first SL loss is the same
    losses = {name: first_losses(name)[0] for name in ("u0", "u2", "u4")}
    assert losses["u0"][S] == losses["u2"][S] == losses["u4"][S]
    assert set(losses["u2"]) == {S, G, R}
    assert torch.equal(losses["u2"][G], losses["u4"][G])


def test_a_gate_starts_at_its_value_and_a_score_without_a_branch_reads_the_genes():
    config, data, model, pairs, _ = built("g4")
    every = np.arange(len(data.rows))
    model.trace = []
    scores = embedding.pair_scores(model, data, pairs, every, config)
    gates = torch.cat([part[t][1] for part in model.trace for t in (G, R)])
    model.trace = None
    assert torch.allclose(gates, torch.full_like(gates, GATE_START))
    model.ablated = frozenset({G, R})
    alone = embedding.pair_scores(model, data, pairs, every, config)
    assert not np.allclose(scores, alone)
    # the arm without a branch: the same on every input of a line
    config, data, model, pairs, _ = built("g0")
    controls = embedding.basal_input_controls(model, data, pairs, config, every)
    scores = embedding.pair_scores(model, data, pairs, every, config)
    assert np.array_equal(scores, controls["mean_input"])
    assert np.array_equal(scores, controls["other_line"])
    assert np.allclose(scores, alone)  # the same first layer at one seed


def test_each_task_trains_its_own_layers():
    parts, model = first_losses("u4")

    def parts_with(seen: dict[str, bool], *prefixes: str) -> bool:
        return any(v for k, v in seen.items() if k.startswith(prefixes))

    own = {S: "private.sl", G: "private.ge", R: "private.response"}
    heads = {S: ("head.",), G: ("geneeffect_head.",),
             R: ("response_head.", "response_offset")}  # fmt: skip
    for task in (S, G, R):
        model.zero_grad(set_to_none=True)
        seen = {
            name: g is not None and bool(g.ne(0).any())
            for (name, _), g in zip(
                model.named_parameters(),
                torch.autograd.grad(
                    parts[task], list(model.parameters()), retain_graph=True,
                    allow_unused=True,
                ),
            )
        }  # fmt: skip
        for other in (S, G, R):
            assert parts_with(seen, own[other]) == (other == task)
            assert parts_with(seen, *heads[other]) == (other == task)
        assert parts_with(seen, "fusion.") and parts_with(seen, "gene_encoder.")
    # the pair form: SL reads a detached branch through its correction and gate
    for name, reaches in (("g4", True), ("g5", False)):
        parts, model = first_losses(name)
        seen = grads(parts[S], model)
        assert parts_with(seen, "correction.") and parts_with(seen, "gate.")
        assert parts_with(seen, "head.0") and parts_with(seen, "gene_encoder.")
        assert parts_with(seen, "fusion.") == reaches
        assert parts_with(seen, "branch.response") == reaches
        assert not parts_with(seen, "geneeffect_head.", "response_head.")


@pytest.mark.parametrize("name", ["u0", "gc"])
def test_an_arm_without_an_auxiliary_loss_reads_no_auxiliary_data(name: str):
    config, data, model, pairs, response = built(name)
    assert response is None
    counts = unified.parameter_counts(model)
    assert counts["geneeffect_readout"] == counts["response_decoder"] == 0
    assert (counts["gates"] > 0) == (name == "gc")
    data.targets = None  # a read of a GeneEffect label is an error
    state = unified.fit(model, data, pairs, config, None)
    assert len(state["history"]) == 2
    assert state["history"][0]["branches"][0]["updates"] == {S: 3}


def test_a_branch_leaves_the_layers_of_the_tasks_it_does_not_train():
    config, data, model, pairs, response = built("u2")
    optimizer = torch.optim.AdamW(embedding.pair_groups(model, config, True, False))
    generators = {t: embedding.part_generator(0, unified.PARTS[t]) for t in (S, G)}
    batches = list(embedding.make_cm_mis_loader(pairs.cm_mis, seed=0))[:3]
    before = unified.trainable(model)

    def run(active):
        return unified.updates(
            model, data, pairs, config, batches, generators, response, active,
            optimizer, None, 0, 0,
        )  # fmt: skip

    record = run([S])
    after = unified.trainable(model)
    aux = [k for k in before if k.startswith(("geneeffect_head", "response_"))]
    assert aux and all(torch.equal(before[k], after[k]) for k in aux)
    assert not torch.equal(before["head.0.weight"], after["head.0.weight"])
    stepped = {id(p) for p in optimizer.state}
    assert not stepped & {id(p) for p in model.geneeffect_head.parameters()}
    assert record["updates"] == {S: 3} and record["gradients"]
    # a task without a batch in a whole interval stops the run
    data.targets[:] = torch.nan
    with pytest.raises(RuntimeError, match="no batch"):
        run([S, G])


# ------------------------------------------------------------------- the weights


def test_gradnorm_holds_the_weights_above_the_floor_with_a_sum_of_three():
    shared = torch.ones(4, requires_grad=True)
    scales = {S: 1.0, G: 300.0, R: 0.01}
    norm = unified.GradNorm([S, G, R])

    def parts() -> dict:
        return {t: (scale * shared).sum() for t, scale in scales.items()}

    first = norm.update(parts(), shared)
    assert [first[f"weight_{t}"] for t in (S, G, R)] == [1.0, 1.0, 1.0]
    assert norm.reference == pytest.approx({S: 4.0, G: 1200.0, R: 0.04})
    for _ in range(3000):
        norm.update(parts(), shared)
    weights = norm.weights.detach()
    assert float(weights.sum()) == pytest.approx(3.0, abs=1e-5)
    assert float(weights.min()) >= unified.GRADNORM_FLOOR - 1e-9
    # equal loss ratios: the weighted gradient norms move to one size
    assert weights[1] < weights[0] < weights[2]
    kept = weights.clone()
    record = norm.update({S: parts()[S]}, shared)
    assert record["gradnorm_skipped"] == "a task without a batch"
    assert torch.equal(norm.weights.detach(), kept)
    again = unified.GradNorm([S, G, R])
    again.load_state(norm.state())
    norm.update(parts(), shared), again.update(parts(), shared)
    assert torch.equal(norm.weights, again.weights) and again.skipped == norm.skipped


def test_the_merged_weights_are_on_the_grid_and_a_tie_keeps_the_first_branch(
    monkeypatch,
):
    assert unified.simplex(1) == [(1.0,)]
    assert len(unified.simplex(2)) == 5 and len(unified.simplex(3)) == 15
    assert all(sum(point) == 1.0 for point in unified.simplex(3))
    assert unified.simplex(3)[:3] == [(1.0, 0, 0), (0.75, 0.25, 0), (0.75, 0, 0.25)]
    states = [{"w": torch.randn(3, generator=torch.Generator().manual_seed(k))}
              for k in range(3)]  # fmt: skip
    for k in range(3):
        point = tuple(float(i == k) for i in range(3))
        assert torch.equal(unified.merged(states, point)["w"], states[k]["w"])
    half = unified.merged(states, (0.5, 0.5, 0.0))["w"]
    assert torch.allclose(half, (states[0]["w"] + states[1]["w"]) / 2)
    config, data, model, pairs, response = built("fm3", max_epochs=1)
    flat = dict.fromkeys(unified.METRICS, 0.5)
    monkeypatch.setattr(unified, "validate", lambda *a: (flat, None))
    state = unified.fit(model, data, pairs, config, response)
    entry = state["history"][0]
    assert entry["coefficients"] == [1.0, 0.0, 0.0] and len(entry["candidates"]) == 15
    assert [b["tasks"] for b in entry["branches"]] == [[S], [S, G], [S, R]]
    assert entry["logical_updates"] == 3 and entry["branch_updates"] == 9


@pytest.mark.parametrize("name", ["fm3", "gn", "g4", "opk", "enc", "con", "ops", "lc"])
def test_a_fit_that_stopped_goes_on_to_the_state_of_one_that_did_not(
    name: str, tmp_path, monkeypatch
):
    config, data, model, pairs, response = built(name, max_epochs=3)
    whole = unified.fit(model, data, pairs, config, response)
    assert whole["check"] == 3
    last = unified.trainable(model)
    per_check = len(whole["history"][0]["candidates"])
    validate, calls = unified.validate, []

    def stops(*args):
        calls.append(1)
        if len(calls) == 2 * per_check + 1:  # in the third check
            raise KeyboardInterrupt
        return validate(*args)

    config, data, model, pairs, response = built(name, max_epochs=3)
    monkeypatch.setattr(unified, "validate", stops)
    path = tmp_path / "resume.pt"
    with pytest.raises(KeyboardInterrupt):
        unified.fit(model, data, pairs, config, response, path, {"run": 1})
    monkeypatch.setattr(unified, "validate", validate)
    config, data, model, pairs, response = built(name, max_epochs=3)
    with pytest.raises(ValueError, match="another run"):
        unified.fit(model, data, pairs, config, response, path, {"run": 2})
    again = unified.fit(model, data, pairs, config, response, path, {"run": 1})
    assert again["check"] == 3 and again["best"]["check"] == whole["best"]["check"]
    resumed = unified.trainable(model)
    assert all(torch.equal(last[k], resumed[k]) for k in last)
    record = "operator" if name == "opk" else "gradnorm"
    for key in ("coefficients", "val_auprc_corrected", record):
        assert [e[key] for e in again["history"]] == [e[key] for e in whole["history"]]
    assert all(
        torch.equal(whole["best"]["weights"][k], v)
        for k, v in again["best"]["weights"].items()
    )


@pytest.mark.parametrize("name", ["u2", *SYMMETRIC, *OPERATORS, "enc", "ops", "lc"])
def test_the_encoder_trains_from_the_first_update_and_validation_reads_it(name):
    data, encoder = live_world(each=name in ("opk", "enc", "ops", "lc"))
    rows = distinct_world().rows
    data.rows = rows
    if name == "lc":
        by_kind(data)
    # a symmetric head with the SL loss alone: the encoder's gradient is the head's
    arm = ARMS[name] | ({"tasks": [S]} if name in SYMMETRIC else {})
    config = unified.resolve(BASE, arm, "unified", "manifest")
    response = toy_response(data) if arm["response"] else None
    torch.manual_seed(0)
    model = unified.build(config, data, response)
    model.encoder = encoder
    config = config | {"encoder": {"learning_rate": 1.0e-2}}
    first = {k: v.clone() for k, v in encoder.state_dict().items()}
    state = unified.fit(
        model, data, embedding.pair_rows(data, config), config, response
    )
    assert not data.live.active
    assert any(k.startswith("encoder.") for k in state["best"]["weights"])
    assert not torch.equal(encoder.state_dict()["map.weight"], first["map.weight"])
    val = sorted(set(rows.loc[rows["split"] == "val", "line"]))
    if name == "lc":  # a check also reads the reference lines again
        val = sorted({*val, *data.training_lines.tolist()})
    first = data.offsets.long()

    def of(cells, lines):  # the rows of the lines: one of each, or one of each cell
        return torch.cat([cells[first[m] : first[m + 1]] for m in lines])

    other = [i for i in range(56) if i not in val]
    assert not torch.equal(of(data.cells, val), of(data.live.cache, val))
    assert torch.equal(of(data.cells, other), of(data.live.cache, other))


# ------------------------------------------------------------------- the scoring


def test_the_scoring_writes_every_control_and_scores_without_each_branch(tmp_path):
    config, data, model, pairs, response = built("g4", max_epochs=1)
    unified.fit(model, data, pairs, config, response)
    scored = unified.evaluate(model, data, pairs, config, response, tmp_path, None)
    files = {p.stem for p in (tmp_path / "scores").glob("*.parquet")}
    assert {"embedding", "embedding_mean_input", "embedding_other_line"} <= files
    assert set(scored["ablations"]) == {"ge", "response", "ge+response"}
    assert set(scored["sl"]) == {"train", "val", "test"}
    assert set(scored["corrections"]["ge"]["gate_quantiles"]) == {
        "0.05", "0.25", "0.5", "0.75", "0.95"
    }  # fmt: skip
    assert set(scored["representation"]) == {"u", "z_ge", "z_response"}
    assert scored["representation"]["z_ge"]["effective_rank"] > 1
    assert scored["response"]["held_profiles"] == 6
    assert scored["response"]["relative"] > 0 and scored["geneeffect_stop_mse"] > 0
    difference = scored["sl_control_differences"]["val"]["mean_input"]
    control = scored["sl_controls"]["mean_input"]["val"]["auroc"]
    assert difference["auroc"] == pytest.approx(scored["sl"]["val"]["auroc"] - control)
    assert not model.ablated and model.trace is None
    # a finished run is passed over only with its files and the inputs of its start
    run_dir, labels = tmp_path, tmp_path / "labels.parquet"
    config = config | {"labels": str(labels), "split": str(labels), "encoder": None}
    labels.write_text("labels")
    embedding.bind(run_dir, config)
    (run_dir / "states").mkdir()
    for name in ("best.pt", "resume.pt", "states/initial.pt"):
        torch.save({"weights": unified.trainable(model)}, run_dir / name)
    files = {
        str(p.relative_to(run_dir)): unified.sha256(p)
        for p in unified.run_files(run_dir)
    }
    assert {"best.pt", "resume.pt", "scores/embedding_mean_input.parquet"} <= set(files)
    unified.write_json(run_dir / "metrics.json", {"provenance": {"files": files}})
    manifest = unified.file_digests(config) | {"response": None}
    unified.write_json(run_dir / "run_manifest.json", manifest)
    unified.verify(run_dir, config)
    with pytest.raises(ValueError, match="another config"):
        unified.verify(run_dir, config | {"seed": 1})
    (run_dir / "scores" / "embedding_mean_input.parquet").unlink()
    with pytest.raises(ValueError, match="embedding_mean_input"):
        unified.verify(run_dir, config)
    unified.write_json(run_dir / "metrics.json", {"provenance": {"files": {}}})
    unified.verify(run_dir, config)
    labels.write_text("other labels")
    with pytest.raises(ValueError, match="labels_sha256"):
        unified.verify(run_dir, config)


@pytest.mark.parametrize("name", OPERATORS)
def test_the_scoring_of_an_operator_writes_the_lethality_score_and_its_records(
    name, tmp_path
):
    config, data, model, pairs, response = built(name, max_epochs=1)
    state = unified.fit(model, data, pairs, config, response)
    check = state["history"][0]["operator"]
    assert 0 < check["gate"] < 1 and check["scale"] > 0
    assert set(check["epistasis_size"]) == {"q5", "q25", "q50", "q75", "q95"}
    scored = unified.evaluate(model, data, pairs, config, response, tmp_path, None)
    files = {p.stem for p in (tmp_path / "scores").glob("*.parquet")}
    controls = {"mean_input", "other_line", "no_cells", "lethality"}
    controls |= {"pooled_cells"} if name == "opk" else set()
    assert files == {"embedding", *(f"embedding_{c}" for c in controls)}
    assert (name == "opk") == ("pooled_cells" in scored["sl_controls"])
    record = scored["operator"]
    assert set(record["lethality"]) == {"train", "val", "test"}
    assert record["lethality"]["val"] != scored["sl"]["val"]
    rows = record["rows_without_a_vector"]
    assert sum(r["rows"] for r in rows.values()) == len(data.rows)
    u = model.gene_vectors().ne(0).any(dim=1)
    without = int((~(u[pairs.a] & u[pairs.b])).sum())
    assert sum(r["without"] for r in rows.values()) == without > 0
    score = pd.read_parquet(tmp_path / "scores" / "embedding.parquet")["score"]
    assert int((score == 0).sum()) >= 1 and model.part == "epistasis"
    assert scored["geneeffect_stop_mse"] > 0
    assert (name == "opk") == ("tokens" in scored["representation"])
    if name == "opk":
        assert 1 <= scored["representation"]["tokens"]["effective_rank"] <= 3


def test_a_changed_fixed_value_shows_in_its_marks_and_a_run_reads_one_data():
    _, data, model, _, _ = built("u0")
    first, digest = unified.fixed_marks(model), unified.data_digest(data)
    assert len(first) and torch.equal(first, unified.fixed_marks(model))
    buffer = next(model.buffers())
    with torch.no_grad():
        buffer.copy_(buffer.flip(0))  # the same values in another order
    assert not torch.equal(first, unified.fixed_marks(model))
    assert digest == unified.data_digest(distinct_world())
    data.targets[0, 0] += 1.0
    assert digest != unified.data_digest(data)


# ------------------------------------------------------------------- the token encoders


def test_mod_drop_takes_at_most_one_source_and_never_the_last():
    torch.manual_seed(0)
    present = torch.rand(500, 3) < 0.6
    count = present.sum(1)
    assert torch.equal(mod_drop(present, 0.0), present)
    kept = mod_drop(present, 1.0)
    assert not (kept & ~present).any()  # no source is added
    assert torch.equal(kept.sum(1), count - (count > 1).long())
    some = mod_drop(present, 0.15).sum(1)
    assert 0 < (some < count).sum() < (count > 1).sum()


def test_the_gene_token_encoder_reads_only_the_sources_that_a_gene_has():
    torch.manual_seed(0)
    encoder = GeneTokenEncoder({"a": 5, "b": 7, "c": 4}, 16, 2, 0.1).eval()
    vectors = {"a": torch.randn(6, 5), "b": torch.randn(6, 7), "c": torch.randn(6, 4)}
    present = {
        "a": torch.tensor([1, 1, 0, 0, 1, 0], dtype=torch.bool),
        "b": torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.bool),
        "c": torch.tensor([1, 0, 0, 0, 0, 1], dtype=torch.bool),
    }
    with torch.no_grad():
        out = encoder(vectors, present)
        assert out.shape == (6, 16) and not out[3].any()  # gene 3 has no source
        assert out[[0, 1, 2, 4, 5]].abs().sum(1).gt(0).all()
        other = {n: torch.where(present[n][:, None], v, torch.randn_like(v))
                 for n, v in vectors.items()}  # fmt: skip
        assert torch.allclose(encoder(other, present), out, atol=1e-6)
        moved = {n: v + 1.0 for n, v in vectors.items()}
        assert not torch.allclose(encoder(moved, present)[0], out[0], atol=1e-3)
    assert not any(p.shape[0] == 6 for p in encoder.parameters())  # none for a gene
    with pytest.raises(ValueError, match="multiple of 4"):
        GeneTokenEncoder({"a": 5}, 18, 1, 0.0)


def test_the_state_tokens_of_a_line_do_not_change_with_its_cells_order_or_copies():
    torch.manual_seed(0)
    encoder = CellStateEncoder(8, 16, 3, 2, 0.1).eval()
    cells = torch.randn(4, 12, 8)
    mask = torch.ones(4, 12, dtype=torch.bool)
    mask[1, 5:] = False  # five cells
    mask[2] = False  # no cell
    real = torch.tensor([True, True, True, False])  # the last: a bulk-only line
    tokens, keep = encoder(cells, mask, real)
    assert tokens.shape == (4, 4, 16) and torch.isfinite(tokens).all()
    assert keep.tolist() == [[True] * 4, [True] * 4, [False] * 4,
                             [True, False, False, False]]  # fmt: skip
    assert not tokens[2].any() and not tokens[3, 1:].any() and tokens[3, 0].any()
    # the program tokens of a line are not copies of one vector
    assert (
        torch.nn.functional.cosine_similarity(tokens[0, 1], tokens[0, 2], dim=0) < 0.99
    )
    order = torch.randperm(12)
    again, _ = encoder(cells[:, order], mask[:, order], real)
    assert torch.allclose(tokens, again, atol=1e-5)
    # copies that the mask hides, and every cell two times
    hidden = torch.cat([cells[1:2, :5], cells[1:2, torch.randint(5, (7,))]], dim=1)
    one, _ = encoder(hidden, mask[1:2])
    assert torch.allclose(tokens[1], one[0], atol=1e-5)
    twice, _ = encoder(cells[:1].repeat(1, 2, 1), mask[:1].repeat(1, 2))
    assert torch.allclose(tokens[0], twice[0], atol=1e-5)
    own, _ = encoder(cells[1:2, :5], mask[1:2, :5])
    assert torch.allclose(tokens[1], own[0], atol=1e-5)
    # a block with a line without cells has finite gradients
    tokens.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in encoder.parameters())


def test_the_encoder_arm_has_no_free_gene_vector_and_reads_the_state_tokens():
    config, data, model, pairs, _ = built("enc")
    assert (
        config["cells"]["subgroups"] is None and config["cells"]["components"] is None
    )
    assert model.deviation is None and model.programs == 3
    names = set(model.state_dict())
    assert "deviation" not in names and not any(
        n.startswith("cell_token") for n in names
    )
    basal = {id(p) for p in model.basal_parameters()}
    assert all(id(p) in basal for p in model.cell_state.parameters())
    assert set(unified.probes(model)) == {"gene_encoder", "adapter", "cell_state"}
    assert model.transition is None and not model.contrast
    randomize(model)
    model.eval()
    u = model.gene_vectors()
    assert u.shape == (len(data.genes) + 1, model.width)
    assert not u[7].any() and not u[-1].any() and u[3].any()  # gene 7: no vector
    lines = torch.tensor([0, 1])
    tokens = embedding.line_tokens(model, data, lines, None, None)
    assert tokens.cells.shape == (2, 4, model.width) and tokens.mask.all()
    for task in (S, G):
        gene, z = model.represent(task, u[torch.tensor([7, 3])], tokens)
        assert not z[:, 0].any() and z[:, 1].any()
    # the rank record reads the program tokens, not the mean cell token
    wide = model.cell_state.norm.weight
    rank = unified.representation(model, data, config)["tokens"]["effective_rank"]
    with torch.no_grad():
        wide.mul_(100.0)  # the mean cell token alone
    again = unified.representation(model, data, config)["tokens"]["effective_rank"]
    with torch.no_grad():
        wide.div_(100.0)
    assert 1 < rank <= 3 and again == pytest.approx(rank)
    none = dataclasses.replace(data, real=torch.zeros(len(data.lines), dtype=bool))
    assert "tokens" not in unified.representation(model, none, config)
    # a bulk-only line: its mean cell token alone
    bulk = dataclasses.replace(data, real=torch.arange(len(data.lines)) != 1)
    alone = embedding.line_tokens(model, bulk, lines, None, None)
    assert alone.mask.tolist() == [[True] * 4, [True, False, False, False]]
    assert torch.equal(alone.cells[0], tokens.cells[0])
    assert torch.equal(alone.cells[1, 0], tokens.cells[1, 0])
    assert not alone.cells[1, 1:].any()
    # the reference input and the controls of the basal input
    every = np.arange(len(data.rows))
    scores = embedding.pair_scores(model, bulk, pairs, every, config)
    controls = embedding.basal_input_controls(model, data, pairs, config, every)
    assert np.isfinite(scores).all() and scores.std() > 0
    assert {"mean_input", "other_line", "no_cells"} <= set(controls)
    assert all(np.isfinite(c).all() for c in controls.values())
    # a score has no dropout and no lost source, also from a model that trains
    model.train()
    assert np.array_equal(
        embedding.pair_scores(model, bulk, pairs, every, config), scores
    )
    assert model.training and model.gene_encoder.training


def test_each_loss_trains_the_two_encoders_of_the_encoder_arm():
    config, data, model, pairs, _ = built("enc")
    randomize(model)  # the adapter's last layer starts at zero
    generators = {t: embedding.part_generator(0, unified.PARTS[t]) for t in (S, G)}
    batch = next(iter(embedding.make_cm_mis_loader(pairs.cm_mis, seed=0)))
    for task in (S, G):
        parts = unified.task_losses(
            model, data, pairs, config, batch, generators, None, [S, G]
        )
        assert torch.isfinite(parts[task])
        seen = grads(parts[task], model)
        for part in ("gene_encoder.", "cell_state.", "query.", "fusion."):
            assert any(v for k, v in seen.items() if k.startswith(part)), (task, part)
        ours = ("gene_encoder.", "cell_state.")
        missing = [k for k, v in seen.items() if k.startswith(ours) and not v]
        assert missing == [], (task, missing)


SMALL = {"gene_layers": 1, "cell_layers": 1, "programs": 1, "dropout": 0.0}
LARGE = {"gene_layers": 4, "cell_layers": 4, "programs": 8, "dropout": 0.3}


@pytest.mark.parametrize(
    ("width", "sizes"),
    [
        (64, {"gene_layers": 1, "cell_layers": 1, "programs": 1, "dropout": 0.0}),
        (384, {"gene_layers": 4, "cell_layers": 4, "programs": 8, "dropout": 0.3}),
        (64, SMALL | {"operator_layers": 1}),
        (384, LARGE | {"operator_layers": 4}),
    ],
)
def test_the_ends_of_the_size_space_build_a_model_with_finite_losses(width, sizes):
    base = BASE | {"model": BASE["model"] | {"width": width}}
    config = unified.resolve(base, ARMS["enc"] | {"encoders": sizes}, "unified", "m")
    data = distinct_world()
    torch.manual_seed(0)
    model = unified.build(config, data, None)
    assert model.width == width and model.programs == sizes["programs"]
    assert len(model.gene_encoder.stack.layers) == 2 * sizes["gene_layers"]
    assert len(model.cell_state.stack.layers) == 3 * sizes["cell_layers"]
    if "operator_layers" in sizes:
        assert len(model.transition.stack.layers) == 3 * sizes["operator_layers"]
    pairs = embedding.pair_rows(data, config)
    generators = {t: embedding.part_generator(0, unified.PARTS[t]) for t in (S, G)}
    batch = next(iter(embedding.make_cm_mis_loader(pairs.cm_mis, seed=0)))
    parts = unified.task_losses(
        model, data, pairs, config, batch, generators, None, [S, G]
    )
    assert all(torch.isfinite(parts[t]) for t in (S, G))
    # the switch reaches every stack; on a CPU it changes no number
    stacks = [m for m in model.modules() if hasattr(m, "bf16")]
    assert len(stacks) == 2 + ("operator_layers" in sizes)
    assert not any(m.bf16 for m in stacks)
    torch.manual_seed(0)
    half = unified.build(
        config | {"unified": config["unified"] | {"bf16": True}}, data, None
    )
    assert all(m.bf16 for m in half.modules() if hasattr(m, "bf16"))
    half.eval(), model.eval()
    every = np.arange(len(data.rows))
    assert np.array_equal(
        embedding.pair_scores(half, data, pairs, every, config),
        embedding.pair_scores(model, data, pairs, every, config),
    )
    with pytest.raises(ValueError, match="unified.bf16"):
        unified.check_arm(config["unified"] | {"bf16": False})


def test_the_encoder_config_is_the_default_but_for_the_encoders_and_the_cells(tmp_path):
    default = unified.load_config(Path("configs/sl/unified_u1.yaml"))
    path = Path("configs/sl/unified_encoders.yaml")
    config = unified.load_config(path)
    sizes = {"gene_layers": 2, "cell_layers": 2, "programs": 8, "dropout": 0.1}
    assert config["unified"] == default["unified"] | {"encoders": sizes, "bf16": True}
    assert config["cells"] == default["cells"] | {"subgroups": None, "components": None}
    for key in set(default) - {"unified", "cells"}:
        assert config[key] == default[key]
    text = path.read_text()
    for change in (
        ("    programs: 8\n", ""),
        ("programs: 8", "programs: 0"),
        ("gene_layers: 2", "gene_layers: 2.5"),
        ("dropout: 0.1", "dropout: 1.0"),
        ("dropout: 0.1", "dropout: 0.1\n    heads: 8"),
        ("form: shared", "form: private"),
    ):
        wrong = tmp_path / "wrong.yaml"
        wrong.write_text(text.replace(*change))
        with pytest.raises(ValueError, match="unified.encoders"):
            unified.load_config(wrong)


def line_of(model, data, line: int = 0):
    return embedding.one_line(
        model, data, int(data.rows["line"].iloc[line]), None, None
    )


def test_the_head_of_an_encoder_arm_has_a_flag_input_of_zero():
    a, b = torch.tensor([0, 3, 11]), torch.tensor([5, 9, 2])
    for name, same in (("u1", False), ("enc", True), ("con", True), ("ops", True)):
        _, data, model, _, _ = built(name)
        randomize(model)
        model.eval()
        u, tokens = model.gene_vectors(), line_of(model, data)
        with torch.no_grad():
            one = model.pair(u[a], u[b], torch.ones(3), tokens)
            none = model.pair(u[a], u[b], torch.zeros(3), tokens)
        assert torch.equal(one, none) == same, name


def test_the_contrast_term_has_no_mean_over_the_panel_and_no_gene_without_a_vector():
    config, data, model, pairs, _ = built("con")
    start = built("enc")[2].state_dict()
    assert set(model.state_dict()) - set(start) == {"panel"}
    assert all(torch.equal(v, start[k]) for k, v in model.state_dict().items()
               if k != "panel")  # fmt: skip
    randomize(model)
    model.eval()
    u = model.gene_vectors()
    has = u[:-1].ne(0).any(dim=1).nonzero().flatten()
    assert sorted(model.panel.tolist()) == has.tolist()  # fewer than PANEL: all
    tokens = line_of(model, data)
    with torch.no_grad():
        panel = model.panel_vectors()
        assert torch.allclose(panel, u[model.panel], atol=1e-6)
        for line in (tokens, tokens.reference):
            gene = u[[3]].expand(len(panel), -1)
            v_a, v_b, _ = model.gene_pair(gene, panel, line)
            term = model.centred(v_a, v_b, line, panel)
            assert term.abs().mean() > 1e-4
            # a linear read of the term has no part that is of gene A alone
            assert term.mean(dim=0).abs().max() < 1e-5 * term.abs().mean()
            plain = v_a * v_b
            assert plain.mean(dim=0).abs().max() > 1e-3 * plain.abs().mean()
        v_a, v_b, _ = model.gene_pair(u[[7, 3]], u[[3, 7]], tokens)  # 7: no vector
        assert not model.centred(v_a, v_b, tokens, panel).any()
        a, b = torch.tensor([0, 3, 11]), torch.tensor([5, 9, 2])
        score = model.pair(u[a], u[b], torch.ones(3), tokens)
        model.contrast = False
        assert not torch.allclose(score, model.pair(u[a], u[b], torch.ones(3), tokens))
        model.contrast = True
    every = np.arange(len(data.rows))
    scores = embedding.pair_scores(model, data, pairs, every, config)
    model.no_pair_term = True
    without = embedding.pair_scores(model, data, pairs, every, config)
    model.no_pair_term = False
    assert np.isfinite(scores).all() and not np.allclose(scores, without)
    record = unified.representation(model, data, config)["head_input"]
    assert set(record) == {"sum", "pair"} and record["pair"]["0.5"] > 0
    for wrong in (
        ARMS["con"] | {"contrast": False},
        ARMS["u1"] | {"contrast": True},
        ARMS["con"] | {"head": "sym_linear"},
    ):
        with pytest.raises(ValueError, match="unified.contrast"):
            unified.check_arm(wrong)


def test_the_state_operator_gives_the_gene_vector_plus_the_change_of_the_state():
    config, data, model, pairs, _ = built("ops")
    names = set(model.state_dict())
    assert not any(n.startswith(("query.", "fusion.", "deviation")) for n in names)
    assert set(unified.probes(model)) == {
        "gene_encoder", "cell_state", "operator_first", "operator_last"
    }  # fmt: skip
    basal = {id(p) for p in model.basal_parameters()}
    assert all(id(p) in basal for p in model.transition.parameters())
    model.eval()
    lines = torch.tensor([0, 1, 2])
    real = torch.arange(len(data.lines)) != 1  # line 1: bulk-only
    bulk = dataclasses.replace(data, real=real)
    with torch.no_grad():
        u = model.gene_vectors()
        tokens = embedding.line_tokens(model, bulk, lines, None, None)
        genes = torch.tensor([7, 3, 5, 9])  # 7: no vector
        own = u[genes].expand(3, -1, -1)
        gene, v = model.read(u[genes], tokens)
        # the untrained operator changes nothing: V is the gene vector
        assert torch.equal(v, own) and gene.shape == (1, 4, model.width)
        randomize(model)
        gene, v = model.read(u[genes], tokens)
        assert torch.isfinite(v).all() and not v[:, 0].any()
        assert not torch.allclose(v[:, 1:], own[:, 1:], atol=1e-3)
        assert not torch.allclose(v[0], v[2], atol=1e-4)  # the line changes V
        change = model.transition.change(u[genes], tokens.cells, tokens.mask)
        assert change.shape == (3, 4, 4, model.width)
        assert change[:, 0].abs().max() < 1e-5 and change[:, 1].abs().max() > 1e-3
        # a gene alone and in a block with other genes; a pair of one line
        alone = model.read(u[[3]], tokens)[1]
        assert torch.allclose(alone[:, 0], v[:, 1], atol=1e-5)
        v_a, v_b, _ = model.gene_pair(u[[3, 7]], u[[5, 3]], tokens.one(2))
        assert torch.allclose(v_a[0], v[2, 1], atol=1e-5) and not v_a[1].any()
        assert torch.allclose(v_b[0], v[2, 2], atol=1e-5)
        # without cells: the gene vector
        none = model.read(u[genes], model.tokens(data.expression[:3]))[1]
        assert torch.equal(none, own)
        empty = tokens._replace(mask=torch.zeros_like(tokens.mask))
        assert torch.allclose(model.read(u[genes], empty)[1], own)
    record = unified.representation(model, data, config)
    assert record["state_change"]["0.5"] > 0
    assert set(record["head_input"]) == {"sum", "pair"}
    model.train()
    # the two passes have a dropout draw each: no gene is still no change
    change = model.transition.change(u[genes], tokens.cells, tokens.mask)
    assert not change[:, 0].any() and change[:, 1].any()
    generators = {t: embedding.part_generator(0, unified.PARTS[t]) for t in (S, G)}
    batch = next(iter(embedding.make_cm_mis_loader(pairs.cm_mis, seed=0)))
    for task in (S, G):
        parts = unified.task_losses(
            model, data, pairs, config, batch, generators, None, [S, G]
        )
        seen = grads(parts[task], model)
        ours = ("gene_encoder.", "cell_state.", "transition.")
        missing = [k for k, v in seen.items() if k.startswith(ours) and not v]
        assert missing == [], (task, missing)
    with pytest.raises(ValueError, match="operator_layers"):
        unified.check_arm(ARMS["ops"] | {"weighting": "gradnorm"})


def test_the_evaluation_of_an_encoder_arm_writes_the_score_without_the_pair_term(
    tmp_path,
):
    config, data, model, pairs, _ = built("con", max_epochs=1)
    state = unified.fit(model, data, pairs, config, None)
    assert all(set(e["sizes"]) == {"tokens", "head_input"} for e in state["history"])
    scored = unified.evaluate(model, data, pairs, config, None, tmp_path, None)
    # a fit-only run (a fold of the search) reads the check, not the scoring
    held = unified.selected_validation(state)
    assert held == {m: scored["sl"]["val"][m] for m in unified.METRICS}
    files = {p.stem for p in (tmp_path / "scores").glob("*.parquet")}
    assert {"embedding", "embedding_no_pair_term", "embedding_no_cells"} <= files
    assert set(scored["sl_controls"]["no_pair_term"]) == {"train", "val", "test"}
    assert {"tokens", "head_input"} <= set(scored["representation"])
    assert set(scored["representation"]["tokens"]) == {"effective_rank", "cosine"}
    assert not model.no_pair_term


@pytest.mark.parametrize(
    ("stem", "more", "sizes", "change"),
    [
        ("contrast", {"contrast": True}, {}, ("contrast: true", "contrast: false")),
        ("operator", {}, {"operator_layers": 4},
         ("operator_layers: 4", "operator_layers: 0")),
    ],
)  # fmt: skip
def test_an_arm_config_is_the_encoder_config_but_for_its_key(
    stem, more, sizes, change, tmp_path
):
    base = unified.load_config(Path("configs/sl/unified_encoders.yaml"))
    path = Path(f"configs/sl/unified_encoders_{stem}.yaml")
    config = unified.load_config(path)
    arm = base["unified"] | more
    assert config["unified"] == arm | {"encoders": arm["encoders"] | sizes}
    for key in set(base) - {"unified"}:
        assert config[key] == base[key]
    text = path.read_text()
    for old, new in (change, ("form: shared", "form: private")):
        wrong = tmp_path / "wrong.yaml"
        wrong.write_text(text.replace(old, new))
        with pytest.raises(ValueError, match="unified.(encoders|contrast)"):
            unified.load_config(wrong)


def test_study_ranking_can_join_single_class_screens_only_in_one_line_and_study(
    monkeypatch,
):
    config, data, model, _, _ = built("u1")
    # Each source screen has one class. The two studies have opposite rankings.
    rows = data.rows.iloc[:8].copy().reset_index(drop=True)
    rows["line"] = [0] * 4 + [1] * 4
    rows["model_id"] = ["first"] * 4 + ["second"] * 4
    rows["split"] = ["train"] * 4 + ["val"] * 4
    rows["study_id"] = ["A", "A", "B", "B"] * 2
    rows["design"] = ["anchor", "combinatorial"] * 4
    rows["label"] = [1, 0] * 4
    rows["list_id"] = list("abcdefgh")
    data.rows = rows
    pairs = embedding.pair_rows(data, config)
    groups = pairs.cm_mis
    assert [
        (list(groups.positives[g]), list(groups.negatives[g])) for g in groups.screens
    ] == [([0], [1]), ([2], [3])]
    assert pairs.combinatorial.tolist() == [False, True] * 4
    scores = np.array([0.9, 0.8, 0.2, 0.95])
    monkeypatch.setattr(embedding, "pair_scores", lambda *args: scores)
    held, _ = unified.validate(model, data, pairs, config)
    assert held["auroc"] == pytest.approx(0.5)
    assert held["auprc_corrected"] == pytest.approx(0.5)
    assert rows.list_id.tolist() == list("abcdefgh")


# ------------------------------------------------------------------- the line contrast


def line_contrast():
    """The line-contrast arm with values in the layers that start at zero, and the
    gene vectors of four pairs."""
    config, data, model, pairs, _ = built("lc")
    randomize(model)
    model.eval()  # no dropout draw; each test sets the mode of the contrast
    u = model.gene_vectors()
    a, b = torch.tensor([0, 3, 9, 11]), torch.tensor([5, 9, 2, 12])
    return config, data, model, pairs, u[a], u[b]


def static_term(model, u_a, u_b) -> torch.Tensor:
    both = torch.cat([u_a + u_b, u_a * u_b, torch.zeros(len(u_a), 1)], dim=-1)
    return model.head[0](both)[:, 0]


def test_the_line_part_and_each_term_of_it_sum_to_zero_over_the_lines_of_a_step():
    _, data, model, _, u_a, u_b = line_contrast()
    model.train()
    block = embedding.line_tokens(model, data, torch.tensor([40, 42, 44, 46]), 4, None)
    part, _ = model.effects(u_a, block)
    assert part.abs().max() > 1e-3 and part.sum(dim=0).abs().max() < 1e-5
    states, flag = model.line_state(block), torch.zeros(4)

    def terms() -> torch.Tensor:  # the score of each line of the set, less the static
        return torch.stack([
            model.pair(
                u_a, u_b, flag,
                block.one(i)._replace(
                    reference=embedding.Line(states[torch.arange(4) != i])
                ),
            )
            for i in range(4)
        ]) - static_term(model, u_a, u_b)  # fmt: skip

    both = terms()
    assert both.abs().max() > 1e-3 and both.sum(dim=0).abs().max() < 1e-5
    torch.nn.init.zeros_(model.head[1].weight)  # the term of both changes alone
    alone = terms()
    assert alone.abs().max() > 1e-4 and alone.sum(dim=0).abs().max() < 1e-5


def test_a_transition_that_does_not_read_the_state_gives_no_line_part():
    config, data, model, pairs, u_a, u_b = line_contrast()
    width = model.width
    with torch.no_grad():  # F reads the gene vector alone
        model.fusion["adapter"][0].weight[:, width:] = 0
    model.train()
    batch = next(iter(embedding.make_cm_mis_loader(pairs.cm_mis, seed=0)))
    generators = {t: embedding.part_generator(0, unified.PARTS[t]) for t in (S, G)}
    parts = unified.task_losses(
        model, data, pairs, config, batch, generators, None, [S]
    )
    model.zero_grad(set_to_none=True)
    parts[S].backward()
    first, bias, last, last_bias = (p.grad for p in model.fusion.parameters())
    # no gradient at the function of the gene vector; one at the read of the state
    for grad in (first[:, :width], bias, last, last_bias, model.head[1].weight.grad,
                 model.head[2].weight.grad):  # fmt: skip
        assert grad.abs().max() < 1e-6
    assert first[:, width:].abs().max() > 1e-5
    assert model.head[0].weight.grad.abs().max() > 1e-5
    model.eval()
    tokens = embedding.one_line(model, data, 48, None, None)
    score = model.pair(u_a, u_b, torch.zeros(4), tokens)
    assert torch.allclose(score, static_term(model, u_a, u_b), atol=1e-6)


def test_the_score_of_a_held_out_line_reads_the_reference_lines_and_not_their_order():
    _, data, model, _, u_a, u_b = line_contrast()
    flag = torch.zeros(4)
    tokens = embedding.one_line(model, data, 48, None, None)
    reference = tokens.reference.mean
    # the SL training lines of the kind of line 48, and a zero mean of their E
    assert len(reference) == 4
    assert (
        model.effects(u_a, tokens.block()._replace(reference=tokens.reference))[1]
        .mean(dim=0)
        .abs()
        .max()
        < 1e-6
    )
    score = model.pair(u_a, u_b, flag, tokens)
    assert (score - static_term(model, u_a, u_b)).abs().max() > 1e-3
    order = torch.tensor([2, 0, 3, 1])
    moved = tokens._replace(reference=embedding.Line(reference[order]))
    assert torch.allclose(model.pair(u_a, u_b, flag, moved), score, atol=1e-6)
    other = reference.clone()
    other[0] = other[0] + 1.0
    changed = tokens._replace(reference=embedding.Line(other))
    assert not torch.allclose(model.pair(u_a, u_b, flag, changed), score, atol=1e-4)
    # a line of the other kind has the other four training lines
    assert not torch.equal(
        embedding.one_line(model, data, 49, None, None).reference.mean, reference
    )


def test_a_control_without_the_cells_of_the_line_is_the_static_term():
    config, data, model, pairs, _, _ = line_contrast()
    val = np.flatnonzero((data.rows["split"] == "val").to_numpy())
    u = model.gene_vectors()
    static = static_term(model, u[pairs.a[val]], u[pairs.b[val]]).detach().numpy()
    scores = embedding.pair_scores(model, data, pairs, val, config)
    controls = embedding.basal_input_controls(model, data, pairs, config, val)
    assert np.abs(scores - static).max() > 1e-3
    assert np.allclose(controls["mean_input"], static, atol=1e-5)
    assert np.abs(controls["other_line"] - scores).max() > 1e-4
    # a line without cells has no line part, and it keeps its reference lines:
    # the static term less the mean product of the two changes over those lines
    assert np.abs(controls["no_cells"] - static).max() > 1e-4
    torch.nn.init.zeros_(model.head[2].weight)
    controls = embedding.basal_input_controls(model, data, pairs, config, val)
    assert np.allclose(controls["no_cells"], static, atol=1e-5)
    sizes = unified.representation(model, data, config)
    assert sizes["line_part"]["0.5"] > 0


def test_the_control_arm_has_no_residual_output_of_geneeffect():
    arm = ARMS["lc"] | {"geneeffect": "mean"}
    config = unified.resolve(BASE, arm, "unified", "manifest")
    data = by_kind(distinct_world())
    model = unified.build(config, data, None)
    assert not model.geneeffect_head["residual"].weight.any()
    assert built("lc")[2].geneeffect_head["residual"].weight.any()


def test_the_line_contrast_starts_at_the_gene_vector_and_the_static_term():
    _, data, model, _, _ = built("lc")
    model.eval()
    u = model.gene_vectors()
    a, b = torch.tensor([0, 3, 9, 11]), torch.tensor([5, 9, 2, 12])
    tokens = embedding.one_line(model, data, 48, None, None)
    gene, v = model.read(u[a], tokens.block()._replace(reference=tokens.reference))
    assert torch.equal(v[0], gene[0])
    assert torch.equal(
        model.pair(u[a], u[b], torch.ones(4), tokens), static_term(model, u[a], u[b])
    )


def test_the_set_of_a_kind_in_an_sl_step_has_the_lines_of_the_step_and_fill_lines(
    monkeypatch,
):
    config, data, model, _, _, _ = line_contrast()
    read, line_tokens = [], embedding.line_tokens

    def seen(model, data, lines, *args, **kwargs):
        read.append(lines.tolist())
        return line_tokens(model, data, lines, *args, **kwargs)

    monkeypatch.setattr(embedding, "line_tokens", seen)
    step = torch.tensor([41, 40, 43, 45, 47])  # one line with cells, four bulk-only
    out = unified.step_sets(model, data, step, config, torch.Generator().manual_seed(0))
    assert sorted(out) == [40, 41, 43, 45, 47]
    cells, bulk = read
    assert cells[0] == 40 and len(set(cells)) == 3 and set(cells) <= {40, 42, 44, 46}
    assert bulk == [41, 43, 45, 47]  # more than the count: every line of the step
    assert len(out[40].reference.mean) == 2 and len(out[41].reference.mean) == 3
    # the reference of a line: the states of the other lines of its set, in order
    a, b, c = (out[line].reference.mean for line in (41, 43, 45))
    assert torch.equal(b[0], c[0]) and torch.equal(a[0], c[1])
    assert torch.equal(a[1:], b[1:]) and not torch.equal(a[0], b[0])


def test_the_geneeffect_step_of_the_line_contrast_has_each_kind_at_its_share(
    monkeypatch,
):
    config, data, model, _, _, _ = line_contrast()
    model.train()
    read, line_tokens = [], embedding.line_tokens

    def seen(model, data, lines, *args, **kwargs):
        read.append(lines)
        return line_tokens(model, data, lines, *args, **kwargs)

    monkeypatch.setattr(embedding, "line_tokens", seen)
    config = config | {"stage_one": config["stage_one"] | {"lines_per_step": 10}}
    generator = torch.Generator().manual_seed(0)
    both = unified.contrast_dependency_loss(model, data, config, generator)
    cells, bulk = read
    assert len(cells) == len(bulk) == 5  # the world's fit lines: half of each kind
    assert data.real[cells].all() and not data.real[bulk].any()
    assert torch.isin(torch.cat(read), data.fit).all()
    found = grads(both, model)
    assert found["geneeffect_head.residual.weight"] and found["fusion.adapter.0.weight"]
    mean = unified.contrast_dependency_loss(
        model, data, config | {"unified": config["unified"] | {"geneeffect": "mean"}},
        torch.Generator().manual_seed(0),
    )  # fmt: skip
    found = grads(mean, model)
    assert not found["geneeffect_head.residual.weight"]
    assert not found["fusion.adapter.0.weight"] and mean < both


def test_the_residual_target_has_a_zero_mean_over_the_fit_lines_of_each_kind():
    rng = np.random.default_rng(0)
    values = rng.normal(size=(12, 5))
    values[rng.random(values.shape) < 0.2] = np.nan
    real = np.arange(12) % 3 == 0
    means = embedding.gene_means(pd.DataFrame(values), real)
    residual = values - means.mean.numpy() - means.kind_shift.numpy()[real.astype(int)]
    for kind in (True, False):
        assert np.abs(np.nanmean(residual[real == kind], axis=0)).max() < 1e-6
    assert abs(means.residual_scale[1] - np.nanstd(residual)) < 1e-6
    assert embedding.gene_means(pd.DataFrame(values)).kind_shift is None


def test_the_geneeffect_of_the_line_contrast_reads_the_fit_lines_of_the_kind():
    config, data, model, _, _, _ = line_contrast()
    lines = torch.tensor([48, 49])
    first = embedding.predict_dependency(model, data, lines, config)
    assert torch.isfinite(first).all() and first[0].std() > 0
    fit = data.fit
    data.fit = fit[data.real[fit]]  # no bulk-only fit line: only line 49 changes
    second = embedding.predict_dependency(model, data, lines[:1], config)
    assert torch.allclose(first[0], second[0], atol=1e-6)


def test_the_line_contrast_refuses_a_config_that_is_not_its_own():
    sizes = ARMS["lc"]["encoders"]
    for change in (
        {"encoders": sizes | {"programs": 2}},
        {"encoders": sizes | {"line_contrast": 1}},
        {"encoders": sizes | {"operator_layers": 2}},
        {"geneeffect": "full"},
        {"contrast": True},
    ):
        with pytest.raises(ValueError, match="line_contrast"):
            unified.resolve(BASE, ARMS["lc"] | change, "t", "m")
    with pytest.raises(ValueError, match="geneeffect"):
        unified.resolve(BASE, ARMS["enc"] | {"geneeffect": "mean"}, "t", "m")


def test_the_line_contrast_configs_are_the_encoder_config_but_for_the_contrast():
    base = unified.load_config(Path("configs/sl/unified_encoders.yaml"))
    for stem, terms in (("", "mean"), ("_residual", "mean_residual")):
        config = unified.load_config(
            Path(f"configs/sl/unified_line_contrast{stem}.yaml")
        )
        sizes = base["unified"]["encoders"] | {"programs": 0, "line_contrast": 8}
        assert config["unified"] == base["unified"] | {
            "encoders": sizes, "geneeffect": terms,
        }  # fmt: skip
        target = {"target": "kind_residual"}
        assert config["model"] == base["model"] | {
            "representation": base["model"]["representation"] | target
        }
        for key in set(base) - {"unified", "model"}:
            assert config[key] == base[key]


@pytest.mark.parametrize("arm", ["u1", "op"])
def test_composite_anchor_uses_both_genes_and_keeps_a_single_label(arm):
    config, data, model, pairs, _ = built(arm)
    pairs.anchors = ((1, 2),)
    u = model.gene_vectors().detach().requires_grad_()
    v = pairs.vectors(u)
    assert torch.equal(v[-1], u[-1])
    assert torch.allclose(v[-2], (u[1] + u[2]) / 2)
    v[-2].sum().backward()
    assert torch.all(u.grad[1:3] == 0.5)
    assert not u.grad[-1].any()
    pairs.a[0] = len(data.genes)
    actual = embedding.pair_scores(model, data, pairs, np.array([0]), config)
    assert actual.shape == (1,) and np.isfinite(actual).all()


def test_pooled_reference_removes_offsets_without_held_labels():
    config, data, model, pairs, _ = built("u1")
    every = np.arange(len(data.rows))
    scores = embedding.pair_scores(model, data, pairs, every, config)
    baseline = unified.pooled_scores(model, data, pairs, scores)
    held = data.rows.split.ne("train")
    data.rows.loc[held, "label"] = 1 - data.rows.loc[held, "label"]
    raw = model.head_score
    model.head_score = lambda *args, **kwargs: raw(*args, **kwargs) + 12
    shifted = unified.pooled_scores(model, data, pairs, scores + 12)
    np.testing.assert_allclose(shifted[held], baseline[held], atol=2e-6)
