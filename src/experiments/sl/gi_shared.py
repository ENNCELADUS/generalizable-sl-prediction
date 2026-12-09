"""The shared multi-task stage one (Arm C, ``gi_w1_shared_multitask``; design
``docs/specs/2026-12-08-sl-second-order-pretraining-design.md`` §4 Approach B and §6,
plan Task 13; both local): GeneEffect, static GI and context GI train one model
together, in place of ``embedding.fit_dependency``.

- One gene encoder: the static pair encoder reads the model's own gene vectors
  ``u0`` (``GeneLineModel.source_vectors``), so the Head S1 gradient reaches the
  encoder that GeneEffect trains. ``u0`` is ``sl_embedding.WIDTH`` (32) wide; a
  bias-free linear map lifts it to the pair encoder's 64. The free per-gene offset
  ``r_g`` of the model becomes a zero buffer (``drop_offset``), so no phase, stage two
  included, trains it.
- The context encoder is the second-order term's own (trained anew; the context root's
  weights are not used). Its node tokens read the model's ``V(g, c) - V(g, c_ref)``
  (``gi_node_tables.v1a_difference``, centred per gene on the SL training lines as in
  the node tables), and its query reads the shared ``z_pair``; both are detached and
  are computed again before each holdout read, so an epoch reads the model of the end
  of the epoch before it.
- A step reads one GeneEffect batch (``fit_dependency``'s blocks), one Head S1 batch
  and one balanced context batch (``gi_context``), and sums their losses at the weights
  ``WEIGHTS``. Head S1 trains on every row (no gene holdout, as the static refit).
- The run stops on ``0.5 * GeneEffect loss / its epoch-0 value + 0.5 * context holdout
  loss / its epoch-0 value`` (``composite_epochs``): the GeneEffect loss on the SL
  training lines (``embedding.stop_loss``) and the context loss on the held-out lines
  of the context step (``gi_context.held_out_lines``), with ``stage_one.patience`` and
  ``stage_one.max_epochs``.
- At the end (the best epoch) the term's ``z_pair`` of the benchmark keys and the
  ``V`` columns (3-34) of ``Data.gi_nodes`` are the shared model's; stage two then runs
  as for the decoupled arms.

The config's ``model.second_order`` names a ``static`` and a ``context`` root (the
``s1`` artifacts): ``read_second_order`` reads from them the pair keys' relations,
local networks, gene PCA and node tables (columns 0-2), and the context root's
manifest names the gi_pretrain config (``gi_config``); their ``z_pair`` and encoder
weights are replaced."""

from __future__ import annotations

import contextlib
import copy
import logging
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from src.data.io import read_json
from src.experiments.sl import embedding
from src.experiments.sl.gi_context import (
    CHUNK,
    Inputs,
    Readout,
    _batch_loss,
    _holdout_loss,
    _predict_all,
    _Sampler,
    held_out_lines,
    load_inputs,
)
from src.experiments.sl.gi_node_tables import v1a_difference
from src.experiments.sl.gi_pretrain import base_payload, load_config, read_manifest
from src.experiments.sl.gi_static import (
    Rows,
    batches,
    check_covered,
    head_loss,
    key_lookup,
    read_heads,
)
from src.experiments.sl.second_order import KEY_COLUMNS
from src.model.sl_embedding import WIDTH, GeneLineModel
from src.model.sl_second_order import (
    PAIR_WIDTH,
    LocalNetworkContextEncoder,
    StaticPairEncoder,
)

log = logging.getLogger(__name__)

#: The loss weight of each batch of a step (spec §6, Arm C).
WEIGHTS = {"geneeffect": 1.0, "static": 0.5, "context": 0.5}
#: The node-table columns of ``V(g, c) - V(g, c_ref)``.
V_COLUMNS = slice(3, 3 + WIDTH)


@dataclass
class Shared:
    """The GI side of the shared stage one: the static pair encoder (no gene encoder
    of its own) and the lift of the model's gene vectors to it, the context readout,
    Head S1's rows with the pair relations (``rel`` indexes them), the context rows
    (``gi_context.Inputs``; ``node_lines``: the position in ``Data.lines`` of each
    node-table row; ``key_genes`` (keys, 2): the gene positions of each context key,
    ``len(genes)`` for none), the held-out rank pairs, and the two samplers."""

    static: StaticPairEncoder
    lift: nn.Linear
    readout: Readout
    rows: Rows
    relations: np.ndarray
    inputs: Inputs
    node_lines: list[int]
    key_genes: Tensor
    held_pairs: tuple[np.ndarray, np.ndarray]
    draws: Iterator[np.ndarray]
    sampler: _Sampler

    def modules(self, model: GeneLineModel) -> list[nn.Module]:
        return [self.static, self.lift, self.readout, model.second_order.context]


def context_root(config: Mapping[str, Any]) -> Path:
    spec = config["model"]["second_order"]
    return Path(str(spec["context"]).format(seed=int(config["seed"])))


def gi_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """The gi_pretrain config that the context root's manifest names."""
    return load_config(
        Path(read_json(context_root(config) / "manifest.json")["gi_config"])
    )


def drop_offset(model: GeneLineModel) -> None:
    """Turn the free per-gene offset ``r_g`` into a zero buffer of the same name (in
    the checkpoint, out of ``parameters()`` and so of every phase's optimizer)."""
    if not isinstance(model.deviation, nn.Parameter):
        return
    if model.deviation.detach().any():
        raise ValueError("the shared stage one starts from an untrained offset (zero)")
    zero = torch.zeros_like(model.deviation.detach())
    del model.deviation
    model.register_buffer("deviation", zero)


@contextlib.contextmanager
def evaluating(*modules: nn.Module) -> Iterator[None]:
    """Every submodule of ``modules`` in eval mode; each one's mode is set back."""
    modes = [(m, m.training) for module in modules for m in module.modules()]
    for module in modules:
        module.eval()
    try:
        yield
    finally:
        for module, training in modes:
            module.training = training


def pair_z(
    model: GeneLineModel, shared: Shared, a: Tensor, b: Tensor, rel: Tensor
) -> Tensor:
    """``z_pair`` (rows, 64) of the gene positions ``a``, ``b`` (-1 or ``len(genes)``:
    no gene, a zero vector) from the model's gene vectors ``u0``."""
    u = model.source_vectors()
    return shared.static.pair(shared.lift(u[a]), shared.lift(u[b]), rel)


def own_v(
    model: GeneLineModel, data: embedding.Data, lines: Sequence[int], chunk: int
) -> Tensor:
    """``V(g, c) - V(g, c_ref)`` (lines, genes, ``WIDTH``) of the model, each gene
    less its mean over the SL training lines (as the node tables), on the CPU."""
    training = data.training_lines.tolist()
    every = sorted({*lines, *training})
    at = {line: i for i, line in enumerate(every)}
    v = v1a_difference(model, data, every, chunk)
    centre = v[[at[line] for line in training]].mean(dim=0)
    return v[[at[line] for line in lines]] - centre


def refresh(
    model: GeneLineModel, data: embedding.Data, shared: Shared, chunk: int
) -> None:
    """The context rows read the model as it is now: the ``V`` columns of their node
    tables on the training lines, and ``z_pair`` of their keys (eval mode)."""
    inputs, training = shared.inputs, set(data.training_lines.tolist())
    rows = [i for i, line in enumerate(shared.node_lines) if line in training]
    v = own_v(model, data, [shared.node_lines[i] for i in rows], chunk)
    inputs.values[rows, :-1, V_COLUMNS] = v.to(inputs.values)
    every = torch.arange(len(inputs.rel), device=inputs.rel.device)
    with evaluating(model, shared.static, shared.lift), torch.no_grad():
        inputs.z_pair = torch.cat([
            pair_z(model, shared, *shared.key_genes[part].T, inputs.rel[part])
            for part in every.split(CHUNK)
        ])  # fmt: skip


def build_shared(
    model: GeneLineModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    rows: Rows,
    relations: np.ndarray,
    inputs: Inputs,
    node_lines: Sequence[int],
    batch: int,
) -> Shared:
    """The GI side (``Shared``) of the model, after ``drop_offset``; the context
    encoder of the model's second-order term is built anew. The new modules draw
    their weights under the config's seed, outside the global random state."""
    term = model.second_order
    if term is None or term.context is None or not term.context.static:
        raise ValueError(
            "model.second_order.shared: a context encoder that reads z_pair"
        )
    if not term.stage1a_inputs or not inputs.stage1a:
        raise ValueError("model.second_order.shared: node tokens that read stage one")
    if not inputs.holdout.any():
        raise ValueError("no context row on the held-out lines: nothing to stop on")
    drop_offset(model)
    seed, genes = int(config["seed"]), len(data.genes)
    at = pd.Index(data.genes)
    a, b = (at.get_indexer(inputs.table[c]) for c in ("gene_a", "gene_b"))
    if (b < 0).any():
        raise ValueError("a context key's gene B is off the gene axis")
    a = np.where(a < 0, genes, a)  # an anchor gene A off the axis: no gene
    key_genes = torch.full((len(inputs.rel), 2), genes, dtype=torch.long)
    key_genes[inputs.row_key.cpu()] = torch.from_numpy(np.stack([a, b], 1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        static = StaticPairEncoder({}, int(relations.shape[1]), {"S1": 1})
        lift = nn.Linear(WIDTH, PAIR_WIDTH, bias=False)
        readout = Readout()
        kwargs = data.second_order["context"][0]
        term.context = LocalNetworkContextEncoder(**kwargs)
    for module in (static, lift, readout, term.context):
        module.to(data.device)
    high, low = inputs.pairs
    with_held = inputs.holdout[high] | inputs.holdout[low]
    return Shared(
        static=static, lift=lift, readout=readout, rows=rows, relations=relations,
        inputs=inputs, node_lines=list(node_lines), key_genes=key_genes.to(data.device),
        held_pairs=(high[with_held], low[with_held]),
        draws=batches(len(rows.y), batch, np.random.default_rng(seed)),
        sampler=_Sampler(inputs, batch, seed),
    )  # fmt: skip


def load_shared(
    model: GeneLineModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    gi: Mapping[str, Any],
) -> Shared:
    """``build_shared`` on the artifacts of ``gi`` (the gi_pretrain config): Head S1's
    rows, the pair relations, and the context rows of the context root's variant with
    its held-out lines. Raises on another split or seed, another gene axis, or an S1
    or context key that the relations lack."""
    seed = int(config["seed"])
    payload = base_payload(gi, seed)
    if payload != base_payload(config, seed):
        raise ValueError("the gi_pretrain config and the SL config name two splits")
    out = Path(gi["paths"]["out"])
    read_manifest(out / "gi_sources", base_payload(gi, None))
    read_manifest(out / "pair_relations", base_payload(gi, None))
    keys = pd.read_parquet(out / "pair_relations" / "keys.parquet", columns=KEY_COLUMNS)
    relations = np.load(out / "pair_relations" / "relations.npy", mmap_mode="r")
    rows = read_heads(out / "gi_sources", ["S1"], data.genes, key_lookup(keys), None)
    rows = rows[0]["S1"]
    check_covered(data.sources, data.genes, rows.a, rows.b)
    variant = read_json(context_root(config) / "manifest.json")["variant"]
    inputs = load_inputs(gi, seed, variant, held_out_lines(gi), data.device)
    tables = out / "node_tables" / f"seed{seed}"
    if read_json(tables / "genes.json") != list(data.genes):
        raise ValueError(f"{tables}: another gene axis than the model's")
    missing = [m for m in read_json(tables / "lines.json") if m not in data.lines]
    if missing:
        raise ValueError(f"{tables}: lines the model does not read: {missing[:5]}")
    node_lines = [data.lines.index(m) for m in read_json(tables / "lines.json")]
    return build_shared(
        model, data, config, rows, relations, inputs, node_lines,
        int(gi["train"]["batch"]),
    )  # fmt: skip


def cycle_loss(
    parts: Mapping[str, Callable[[], Tensor]],
) -> tuple[Tensor, dict[str, float]]:
    """One step: one batch of each kind of ``WEIGHTS`` (``parts`` gives its loss),
    summed at those weights; and each batch's loss."""
    values = {name: parts[name]() for name in WEIGHTS}
    total = sum(WEIGHTS[name] * value for name, value in values.items())
    return total, {name: float(value.detach()) for name, value in values.items()}


def static_loss(
    model: GeneLineModel, shared: Shared, index: np.ndarray, loss: Mapping[str, Any]
) -> Tensor:
    """Head S1's tail-Huber loss of the rows ``index`` (``gi_static.head_loss``)."""
    rows, device = shared.rows, shared.lift.weight.device
    rel = np.asarray(shared.relations[rows.rel[index]], dtype=np.float32)
    z = pair_z(
        model, shared, torch.from_numpy(rows.a[index]).to(device),
        torch.from_numpy(rows.b[index]).to(device), torch.from_numpy(rel).to(device),
    )  # fmt: skip
    return head_loss(shared.static, "S1", z, rows, index, loss)


def composite_epochs(
    epoch: Callable[[], dict[str, Any]],
    holdout: Callable[[], tuple[float, float]],
    snapshot: Callable[[], Any],
    restore: Callable[[Any], None],
    max_epochs: int,
    patience: int,
) -> list[dict[str, Any]]:
    """The epoch loop: ``epoch`` trains one epoch (its record), ``holdout`` gives the
    GeneEffect and the context holdout loss. Each epoch's ``composite`` is ``0.5 *``
    each loss over its epoch-0 value (epoch 0, the model as it comes in, is a
    candidate at 1); the run stops after ``patience`` epochs without a lower one and
    is left at the best (``restore(snapshot())`` of that epoch)."""
    geneeffect0, context0 = holdout()
    if not (geneeffect0 > 0 and context0 > 0):
        raise ValueError(f"epoch-0 holdout losses {geneeffect0}, {context0}: not > 0")
    history = [{"epoch": 0, "train_loss": None, "stop_loss": geneeffect0,
                "context_loss": context0, "composite": 1.0}]  # fmt: skip
    best, state, bad = 1.0, snapshot(), 0
    for number in range(1, max_epochs + 1):
        record = epoch()
        geneeffect, context = holdout()
        composite = 0.5 * geneeffect / geneeffect0 + 0.5 * context / context0
        history.append({"epoch": number, **record, "stop_loss": geneeffect,
                        "context_loss": context, "composite": composite})  # fmt: skip
        log.info(
            "shared stage one, epoch %d: GeneEffect loss %.4f, context loss %.4f, "
            "composite %.4f", number, geneeffect, context, composite,
        )  # fmt: skip
        if composite < best:
            best, state, bad = composite, snapshot(), 0
        else:
            bad += 1
            if bad >= patience:
                break
    restore(state)
    return history


def shared_epoch(
    model: GeneLineModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    generator: torch.Generator,
    shared: Shared,
    loss: Mapping[str, Any],
    optimizer: torch.optim.Optimizer,
    trained: Sequence[nn.Parameter],
) -> dict[str, Any]:
    """One epoch: ``fit_dependency``'s GeneEffect steps, each with one Head S1 and
    one context batch (``cycle_loss``). Its record: the mean step loss, each kind's
    mean loss and its number of batches."""
    one = config["stage_one"]
    for module in shared.modules(model):
        module.train()
    lines = [data.fit[b] for b in embedding.blocks(len(data.fit), one["lines_per_step"],
                                                   generator)]  # fmt: skip
    genes = embedding.blocks(len(data.genes), one["genes_per_step"], generator)
    steps = [(g, c) for g in genes for c in lines]
    totals, parts = [], {name: [] for name in WEIGHTS}
    for index in torch.randperm(len(steps), generator=generator).tolist():
        block, fit_lines = steps[index]
        block = block.to(data.device)
        if not torch.isfinite(data.targets[fit_lines][:, block]).any():
            continue
        total, values = cycle_loss({
            "geneeffect": lambda: embedding.dependency_loss(
                model, data, block, fit_lines, config, generator
            ),
            "static": lambda: static_loss(model, shared, next(shared.draws), loss),
            "context": lambda: _batch_loss(
                model.second_order.context, shared.readout, shared.inputs,
                *shared.sampler.draw(), loss,
            ),
        })  # fmt: skip
        embedding.finite_loss(total, "the shared stage one")
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        embedding.clip(trained, one["clip_norm"])
        optimizer.step()
        totals.append(float(total.detach()))
        for name, value in values.items():
            parts[name].append(value)
    return {
        "train_loss": float(np.mean(totals)),
        **{f"{name}_loss": float(np.mean(v)) for name, v in parts.items()},
        "batches": {name: len(v) for name, v in parts.items()},
    }


@torch.no_grad()
def export(model: GeneLineModel, data: embedding.Data, shared: Shared, chunk: int):
    """Stage two reads the shared model: the term's ``z_pair`` of the benchmark keys
    (eval mode) and the ``V`` columns of every feature line's node table."""
    term = model.second_order
    keys = len(term.strata)
    a = torch.full((keys,), -1, dtype=torch.long)
    b = torch.full((keys,), -1, dtype=torch.long)
    at = torch.tensor(data.rows["gi_key"].to_numpy())
    a[at] = torch.tensor(data.rows["a"].to_numpy())
    b[at] = torch.tensor(data.rows["b"].to_numpy())
    with evaluating(model, shared.static, shared.lift):
        z = torch.cat([
            pair_z(model, shared, a[p].to(data.device), b[p].to(data.device),
                   term.rel[p.to(data.device)].float())
            for p in torch.arange(keys).split(CHUNK)
        ])  # fmt: skip
    term.z_pair = z
    data.second_order["z_pair"] = z
    features = torch.nonzero(data.in_line_at >= 0).squeeze(1)
    features = features[data.in_line_at[features].argsort()].tolist()
    v = own_v(model, data, features, chunk)
    data.gi_nodes[:, :-1, V_COLUMNS] = v.to(data.gi_nodes)


def train_shared(
    model: GeneLineModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    generator: torch.Generator,
    shared: Shared,
    loss: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """The shared stage one on ``shared`` (``loss``: the gi_pretrain loss values):
    one optimizer at the stage-one learning rate and weight decay for the model's
    backbone and the GI modules (the basal read keeps ``basal_groups``). Leaves the
    model and the GI modules at the best composite epoch, and ``export``s. Returns the
    history (``composite_epochs``)."""
    one = config["stage_one"]
    chunk = int(config["eval"]["genes_per_chunk"])
    gi_parameters = [p for m in shared.modules(model) for p in m.parameters()]
    own = {id(p) for p in gi_parameters}
    backbone = [p for p in model.backbone() if id(p) not in own]
    trained = [*backbone, *gi_parameters]
    ids = {id(p) for p in trained}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in ids)
    optimizer = torch.optim.AdamW(
        [*embedding.basal_groups(model, backbone, one["basal_weight_decay"]),
         {"params": gi_parameters}],
        lr=one["learning_rate"], weight_decay=one["weight_decay"],
    )  # fmt: skip
    context, readout, inputs = model.second_order.context, shared.readout, shared.inputs

    def holdout() -> tuple[float, float]:
        refresh(model, data, shared, chunk)
        pred = _predict_all(context, readout, inputs)
        return (
            embedding.stop_loss(model, data, config),
            _holdout_loss(pred, inputs, *shared.held_pairs, loss),
        )

    def snapshot() -> dict[str, Any]:
        return copy.deepcopy(
            {"model": model.state_dict(),
             "gi": [m.state_dict() for m in (shared.static, shared.lift, readout)]}
        )  # fmt: skip

    def restore(state: Mapping[str, Any]) -> None:
        model.load_state_dict(state["model"])
        for module, weights in zip((shared.static, shared.lift, readout), state["gi"]):
            module.load_state_dict(weights)

    try:
        history = composite_epochs(
            lambda: shared_epoch(model, data, config, generator, shared, loss,
                                 optimizer, trained),
            holdout, snapshot, restore, int(one["max_epochs"]), int(one["patience"]),
        )  # fmt: skip
    finally:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    export(model, data, shared, chunk)
    return history


def fit_shared(
    model: GeneLineModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    generator: torch.Generator,
    gi: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Stage one of ``model.second_order.shared`` (the module docstring), in place of
    ``fit_dependency``; ``gi``: the gi_pretrain config. Returns the history."""
    shared = load_shared(model, data, config, gi)
    return train_shared(model, data, config, generator, shared, gi["loss"])
