"""The shared multi-task stage one (Arm C, ``gi_w1_shared_multitask``; design
``docs/specs/2026-12-08-sl-second-order-pretraining-design.md`` §4 Approach B and §6,
plan Task 13; both local): GeneEffect, static GI and context GI train one model
together, in place of ``embedding.fit_dependency``.

- One gene encoder of width 64: the model is built with ``gene_width`` 64
  (``embedding.build_model`` with ``shared``); the static pair encoder reads its
  output ``GeneLineModel.wide_vectors`` directly, and GeneEffect reads it through the
  model's bias-free 64 -> 32 map (``gene_map``) into the existing reader. The free
  per-gene offset ``r_g`` of the model becomes a zero buffer (``drop_offset``), so no
  phase, stage two included, trains it.
- The context encoder is the second-order term's own (trained anew; the context root's
  weights are not used). In a training step its node tokens read the model's live
  ``V(g, c) - V(g, c_ref)`` (``live_values``) of the batch's (row line, node gene)
  pairs alone, with the gradient into the shared gene encoder and the cell token map;
  each line reads a draw of ``cells.per_step`` cells, as a GeneEffect batch. The
  per-gene centre (the mean over the SL training lines, as in the node tables) is
  detached and computed again once per epoch, before each holdout read (``refresh``),
  with every cell. The query reads the shared ``z_pair`` detached (spec §5.3,
  ``sg(z_pair)``), also computed again once per epoch; the holdout reads the node
  tables' ``V`` columns of that refresh.
- A step reads one GeneEffect batch (``fit_dependency``'s blocks), one Head S1 batch
  and one balanced context batch (``gi_context``, ``train.batch`` rows and rank
  pairs), and sums their losses at the weights ``WEIGHTS``. Head S1 trains on every
  row (no gene holdout, as the static refit).
- The run stops on ``0.5 * GeneEffect loss / its epoch-0 value + 0.5 * context holdout
  loss / its epoch-0 value`` (``composite_epochs``): the GeneEffect loss on the SL
  training lines (``embedding.stop_loss``) and the context loss on the held-out lines
  of the context step (``gi_context.held_out_lines``), with ``stage_one.patience`` and
  ``stage_one.max_epochs``.
- At the end (the best epoch) the term's ``z_pair`` of the benchmark keys and the
  ``V`` columns (3-34) of ``Data.gi_nodes`` are the shared model's; stage two then runs
  as for the decoupled arms. The GI loss of the whole-model phase (design §5.5, at
  ``model.second_order.gi_weight``) is the shared model's own: ``train_shared`` leaves
  it in ``Data.second_order["gi_loss"]`` for ``embedding.fit_pairs``. As Arm D's
  ``gi_context.gi_reg_batch``, it reads the context rows of every SL training line (no
  holdout) with fixed node tables and ``z_pair`` (here those of the best epoch, from the
  shared model) through the live context encoder and a frozen readout (here the shared
  stage one's own).

The config's ``model.second_order`` names a ``static`` and a ``context`` root (the
``s1`` artifacts): ``read_second_order`` reads from them the pair keys' relations,
local networks, gene PCA and node tables (columns 0-2), and the context root's
manifest names the gi_pretrain config (``gi_config``); their ``z_pair`` and encoder
weights are replaced. The tables that replace them live in memory only: no SL code
loads ``best.pt`` again."""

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
    of its own), the context readout, Head S1's rows with the pair relations (``rel``
    indexes them), the context rows (``gi_context.Inputs``) and those of the GI loss
    of the whole-model phase (``regularise``: every SL training line, no holdout),
    ``node_lines`` (the position in ``Data.lines`` of each node-table row of the two),
    ``key_genes`` and ``regularise_genes`` (keys, 2: the gene positions of each
    context key of the two, ``len(genes)`` for none), the held-out rank pairs, the two
    samplers, and ``centre`` (genes, ``WIDTH``), the detached per-gene centre of
    ``V - V_ref`` (``refresh``)."""

    static: StaticPairEncoder
    readout: Readout
    rows: Rows
    relations: np.ndarray
    inputs: Inputs
    regularise: Inputs
    node_lines: list[int]
    key_genes: Tensor
    regularise_genes: Tensor
    held_pairs: tuple[np.ndarray, np.ndarray]
    draws: Iterator[np.ndarray]
    sampler: _Sampler
    centre: Tensor | None = None

    def modules(self, model: GeneLineModel) -> list[nn.Module]:
        return [self.static, self.readout, model.second_order.context]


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
    no gene, a zero vector) from the model's width-64 gene encoder."""
    u = model.wide_vectors()
    return shared.static.pair(u[a], u[b], rel)


def own_v(
    model: GeneLineModel, data: embedding.Data, lines: Sequence[int], chunk: int
) -> tuple[Tensor, Tensor]:
    """``V(g, c) - V(g, c_ref)`` (lines, genes, ``WIDTH``) of the model, each gene
    less its mean over the SL training lines (as the node tables), and that mean
    (genes, ``WIDTH``); on the CPU, every cell, no gradient."""
    training = data.training_lines.tolist()
    every = sorted({*lines, *training})
    at = {line: i for i, line in enumerate(every)}
    v = v1a_difference(model, data, every, chunk)
    centre = v[[at[line] for line in training]].mean(dim=0)
    return v[[at[line] for line in lines]] - centre, centre


def key_genes(inputs: Inputs, genes: Sequence[str]) -> Tensor:
    """(keys, 2): the gene positions of each context key of ``inputs``,
    ``len(genes)`` for none (an anchor gene A off the gene axis)."""
    at = pd.Index(genes)
    a, b = (at.get_indexer(inputs.table[c]) for c in ("gene_a", "gene_b"))
    if (b < 0).any():
        raise ValueError("a context key's gene B is off the gene axis")
    a = np.where(a < 0, len(genes), a)
    out = torch.full((len(inputs.rel), 2), len(genes), dtype=torch.long)
    out[inputs.row_key.cpu()] = torch.from_numpy(np.stack([a, b], 1))
    return out.to(inputs.rel.device)


def fill(
    model: GeneLineModel,
    data: embedding.Data,
    shared: Shared,
    inputs: Inputs,
    genes: Tensor,
    chunk: int,
) -> Tensor:
    """``inputs`` read the model as it is now: the ``V`` columns of their node tables
    on the SL training lines, and ``z_pair`` of their keys (``genes``: their gene
    positions), in eval mode without gradient. Returns the per-gene centre (genes,
    ``WIDTH``) on the data's device."""
    training = set(data.training_lines.tolist())
    rows = [i for i, line in enumerate(shared.node_lines) if line in training]
    v, centre = own_v(model, data, [shared.node_lines[i] for i in rows], chunk)
    inputs.values[rows, :-1, V_COLUMNS] = v.to(inputs.values)
    every = torch.arange(len(inputs.rel), device=inputs.rel.device)
    with evaluating(model, shared.static), torch.no_grad():
        inputs.z_pair = torch.cat([
            pair_z(model, shared, *genes[part].T, inputs.rel[part])
            for part in every.split(CHUNK)
        ])  # fmt: skip
    return centre.to(data.device)


def refresh(
    model: GeneLineModel, data: embedding.Data, shared: Shared, chunk: int
) -> None:
    """Once per epoch: the context rows read the model as it is now (``fill``), and
    ``Shared.centre`` is that of the model now (detached)."""
    shared.centre = fill(model, data, shared, shared.inputs, shared.key_genes, chunk)


def live_values(
    model: GeneLineModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    shared: Shared,
    rows: Tensor,
    generator: torch.Generator,
) -> Tensor:
    """The node values (rows, 16, 35) of the context rows ``rows``: columns 0-2 of the
    node tables and, in the ``V`` columns, the model's ``V(g, c) - V(g, c_ref)`` less
    the detached ``Shared.centre``, computed with gradient for the (row line, node
    gene) pairs of these rows alone (0 at a padding slot, as in the tables). Each line
    reads a draw of ``cells.per_step`` cells, as a GeneEffect batch."""
    inputs, genes = shared.inputs, len(data.genes)
    out = inputs.node_values(rows)
    nodes = inputs.nodes[inputs.row_key[rows]]
    real = inputs.mask[inputs.row_key[rows]] & (nodes < genes)
    line = torch.as_tensor(shared.node_lines, device=nodes.device)
    line = line[inputs.row_line[rows]][:, None].expand_as(nodes)
    # sorted by line, then gene: each line's genes are one run
    pairs, inverse = torch.unique(line[real] * genes + nodes[real], return_inverse=True)
    lines, gene = pairs // genes, pairs % genes
    present, counts = torch.unique_consecutive(lines, return_counts=True)
    cells = config["cells"]
    tokens = embedding.line_tokens(
        model, data, present, int(cells["per_step"]), generator, float(cells["dropout"])
    )
    u = model.gene_vectors()
    needed = torch.unique(gene)
    base = embedding.reference_line(model, data).block()
    base = model.embed(u[needed], base, base.of(needed))[0]
    v = torch.cat([
        model.embed(u[g], (one := tokens.one(i).block()), one.of(g))[0]
        for i, g in enumerate(gene.split(counts.tolist()))
    ])  # fmt: skip
    v = v - base[torch.searchsorted(needed, gene)] - shared.centre[gene]
    live = out.new_zeros(*nodes.shape, WIDTH)
    live[real] = v[inverse]
    return torch.cat([out[..., : V_COLUMNS.start], live], dim=-1)


def context_loss(
    model: GeneLineModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    shared: Shared,
    generator: torch.Generator,
    loss: Mapping[str, Any],
) -> Tensor:
    """One balanced context batch (``gi_context._batch_loss``) on the live node
    values (``live_values``) and the detached ``z_pair``."""
    return _batch_loss(
        model.second_order.context, shared.readout, shared.inputs,
        *shared.sampler.draw(), loss,
        values=lambda rows: live_values(model, data, config, shared, rows, generator),
    )  # fmt: skip


def build_shared(
    model: GeneLineModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    rows: Rows,
    relations: np.ndarray,
    inputs: Inputs,
    regularise: Inputs,
    node_lines: Sequence[int],
    batch: int,
) -> Shared:
    """The GI side (``Shared``) of the model, after ``drop_offset``; the context
    encoder of the model's second-order term is built anew. ``regularise``: the
    context rows of the GI loss of the whole-model phase (no holdout), on the node
    tables of ``node_lines`` as ``inputs``. The new modules draw their weights under
    the config's seed, outside the global random state."""
    term = model.second_order
    if term is None or term.context is None or not term.context.static:
        raise ValueError(
            "model.second_order.shared: a context encoder that reads z_pair"
        )
    if not term.stage1a_inputs or not inputs.stage1a:
        raise ValueError("model.second_order.shared: node tokens that read stage one")
    if not inputs.holdout.any():
        raise ValueError("no context row on the held-out lines: nothing to stop on")
    if model.gene_encoder.width != PAIR_WIDTH:
        raise ValueError("model.second_order.shared: a gene encoder as wide as z_pair")
    if regularise.holdout.any() or not regularise.stage1a:
        raise ValueError("the GI loss of the whole-model phase reads every line")
    drop_offset(model)
    seed = int(config["seed"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        static = StaticPairEncoder({}, int(relations.shape[1]), {"S1": 1})
        readout = Readout()
        kwargs = data.second_order["context"][0]
        term.context = LocalNetworkContextEncoder(**kwargs)
    for module in (static, readout, term.context):
        module.to(data.device)
    high, low = inputs.pairs
    with_held = inputs.holdout[high] | inputs.holdout[low]
    return Shared(
        static=static, readout=readout, rows=rows, relations=relations,
        inputs=inputs, regularise=regularise, node_lines=list(node_lines),
        key_genes=key_genes(inputs, data.genes),
        regularise_genes=key_genes(regularise, data.genes),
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
    its held-out lines and, for the GI loss of the whole-model phase, without (as
    ``gi_context.gi_reg_batch``). Raises on another split or seed, another gene axis,
    or an S1 or context key that the relations lack."""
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
    regularise = load_inputs(gi, seed, variant, (), data.device)
    tables = out / "node_tables" / f"seed{seed}"
    if read_json(tables / "genes.json") != list(data.genes):
        raise ValueError(f"{tables}: another gene axis than the model's")
    missing = [m for m in read_json(tables / "lines.json") if m not in data.lines]
    if missing:
        raise ValueError(f"{tables}: lines the model does not read: {missing[:5]}")
    node_lines = [data.lines.index(m) for m in read_json(tables / "lines.json")]
    return build_shared(
        model, data, config, rows, relations, inputs, regularise, node_lines,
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
    rows, device = shared.rows, shared.readout.weight.device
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
            "context": lambda: context_loss(
                model, data, config, shared, generator, loss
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
    with evaluating(model, shared.static):
        z = torch.cat([
            pair_z(model, shared, a[p].to(data.device), b[p].to(data.device),
                   term.rel[p.to(data.device)].float())
            for p in torch.arange(keys).split(CHUNK)
        ])  # fmt: skip
    term.z_pair = z
    data.second_order["z_pair"] = z
    features = torch.nonzero(data.in_line_at >= 0).squeeze(1)
    features = features[data.in_line_at[features].argsort()].tolist()
    v = own_v(model, data, features, chunk)[0]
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
    model and the GI modules at the best composite epoch, ``export``s, and leaves
    the GI loss of the whole-model phase in ``Data.second_order["gi_loss"]``: a
    builder of ``loss_of(encoder)`` (one call per phase, as ``gi_regularisation``)
    on ``Shared.regularise`` with the best epoch's node tables and ``z_pair`` and its
    frozen readout. Returns the history (``composite_epochs``)."""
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
             "gi": [m.state_dict() for m in (shared.static, readout)]}
        )  # fmt: skip

    def restore(state: Mapping[str, Any]) -> None:
        model.load_state_dict(state["model"])
        for module, weights in zip((shared.static, readout), state["gi"]):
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
    fill(model, data, shared, shared.regularise, shared.regularise_genes, chunk)
    readout.requires_grad_(False)  # frozen, as Arm D's pretrained readout
    seed, batch = int(config["seed"]), shared.sampler.batch

    def gi_loss() -> Callable[[LocalNetworkContextEncoder], Tensor]:
        sampler = _Sampler(shared.regularise, batch, seed)
        return lambda encoder: _batch_loss(
            encoder, readout, shared.regularise, *sampler.draw(), loss
        )

    data.second_order["gi_loss"] = gi_loss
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
