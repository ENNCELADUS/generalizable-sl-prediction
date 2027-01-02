"""The unified SL multitask study: SL ranking, GeneEffect and the measured
perturbation response train together from the first update, with no frozen phase,
no GeneEffect warm-up and no checkpoint of another run. Design:
``docs/specs/2026-12-17-unified-sl-multitask-design.md`` (local). The models:
``src/model/sl_unified.py``; the response targets:
``src/experiments/sl/unified_response.py``.

A config names the SL model it starts from (``base``, the default
``configs/sl/cm_mis.yaml``) and one arm (``unified``):

- ``form``: ``shared``, ``private`` (each task of the arm has a private adapter),
  ``pair`` (``branches``, ``gate``, ``detach``) or ``operator`` (a gene is an operator
  on the state of the line and one readout gives GeneEffect and the SL score; design:
  ``docs/specs/2026-12-29-state-transition-operator-design.md``, local).
- ``tokens`` (the ``operator`` form): null, the state is the line's own cell tokens
  (with ``cells.subgroups.count: 1``, the default's one token of the mean cell); or
  the number of cell-program tokens that the token encoder makes
  from the cells of a line (``Data.cells`` then holds a row for each cell).
- ``encoders`` (optional, the ``shared`` form): the sizes of the two token
  encoders of the unified transformer backbone (``src/model/token_encoders.py``;
  design: ``docs/specs/2026-12-30-unified-transformer-backbone-design.md``, local).
  ``gene_layers``: the layers of the stack over the tokens of a gene's sources,
  whose output is the gene vector, without a free deviation. ``cell_layers`` and
  ``programs``: the layers of the cell-state encoder and the number of program
  tokens that it makes beside the mean cell token (``Data.cells`` then holds a row
  for each cell). ``dropout``: of the stacks. Their width is ``model.width``. The SL
  head then has a flag input of zero. ``operator_layers`` (optional): the layers of
  the state operator, which is in the place of the default's read and adapter.
  ``line_contrast`` (optional, with ``programs: 0`` and ``geneeffect``): the
  line-contrast operator (``src/model/sl_unified.py``), with this number of lines
  of a kind (with cells, or bulk-only) in an SL step: the CM-MIS sampler's lines
  of the kind and fill lines that have no row (``step_sets``). A check reads the
  SL training lines again from the encoder: they are the reference of a line.
- ``geneeffect`` (with ``line_contrast``): ``mean_residual``, the GeneEffect loss
  is the gene-mean term plus the residual term on the line part; ``mean``, the
  gene-mean term alone, and the residual readout is zero. The block of a step has
  each kind of line at its share of the fit lines
  (``contrast_dependency_loss``).
- ``contrast`` (optional, ``true``, with ``encoders`` and a head in two parts): the
  second half of the head input is the product of the two gene-in-line vectors,
  each less its mean over a fixed panel of genes in the line.
- ``bf16`` (optional, ``true``): the layers of the Stack encoder, of the two token
  encoders and of the state operator run in bfloat16 on a GPU, for the memory of
  their activations. The weights, the heads, the scores and the losses are float32.
- ``head`` (optional, the ``shared`` form): the SL head, ``decoupled`` (the head
  without the key), ``sym_linear``, ``sym_mlp``, ``decoupled_mlp`` or
  ``decoupled_res_mlp`` (``src.model.sl_embedding``).
- ``tasks``: the losses of the arm, of ``sl``, ``ge`` and ``response``; ``response``:
  the target space of the response loss (``pcs`` or ``hvgs``).
- ``basal``: false for the score that reads the gene vectors alone (no encoder).
- ``weighting``: ``sum``, or ``gradnorm`` (the three task weights of GradNorm).
- ``fork``: null, or the tasks of each branch of ForkMerge.

**One update** draws a CM-MIS batch, one GeneEffect block and one response batch
(the tasks of the arm alone), each from a generator of its own, and makes one AdamW
step on the sum of the losses: the SL head at ``stage_two.learning_rate``, the other
layers at ``backbone_learning_rate`` and the encoder's LoRA at
``encoder.learning_rate``. The ``operator`` form has no SL head: its gate and the
scale of its score train at ``stage_two.learning_rate`` without weight decay. A
task without a batch leaves the step to the others and
is counted; a task without a batch in a whole interval stops the run.

**GradNorm** (``weighting: gradnorm``): the weight of each task starts at 1. At each
update the norm of each weighted task gradient at the last layer of the adapter is
pulled to the mean norm times ``(loss / first loss, over its mean) ** ALPHA`` by one
Adam step on the weights; the weights are then held above ``GRADNORM_FLOOR`` with a
sum of 3 and apply from the next update.

**ForkMerge** (``fork``): at each interval every branch starts from the same
weights, reads the same draws and makes the interval's updates with its own tasks
and its own AdamW moments. The merged weights are the mean of the branches' weights
with coefficients on a grid of ``1 / FORK_STEPS`` that sum to 1; the coefficients
with the highest validation normalized AUPRC are kept (a tie: the larger first
coefficient, then the larger second), and every branch goes on from them.

**Selection.** Every ``stage_two.steps_per_epoch`` updates the validation lines are
scored on the present encoder; the run stops after ``stage_two.patience`` checks
without a new best or ``stage_two.max_epochs`` checks; the weights of the first
highest validation normalized AUPRC are scored once on test. ``resume.pt`` holds
the state after each check; a run that stopped goes on from it.

    hpc/run.sh sl-unified configs/sl/unified_u1.yaml --run-id unified_u1_seed0
"""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import itertools
import json
import logging
import resource
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.nn import functional as F

from src.data.cm_mis import make_cm_mis_loader
from src.data.io import jsonable, read_json, replace_with, write_json, write_parquet
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import assert_bound, bind, git_revision
from src.experiments.sl import embedding, unified_response
from src.experiments.sl.benchmark_baselines import (
    LIST_KEYS,
    METRICS,
    sl_metrics,
    study_lists,
)
from src.experiments.sl.conditional import KEYS, training_rows, write_scores
from src.experiments.sl.embedding import SCORER, SELECT
from src.experiments.sl.representation_audit import spectrum_stats
from src.experiments.sl.tracking import Tracker
from src.model.sl_embedding import ADAPTER_HIDDEN, PLAIN, STREAM, TWO_PART, Line
from src.model.sl_unified import BRANCHES, FORMS, SHARED_HEADS, TASKS, UnifiedModel
from src.model.stack_encoder import CHECKPOINT

log = logging.getLogger(__name__)

KIND = "sl_unified"
FILE = {"kind", "base", "task", "response_manifest", "unified"}
ARM = {"form", "tasks", "response", "branches", "gate", "detach", "basal",
       "weighting", "fork"}  # fmt: skip
#: The keys that an arm can have.
OPTIONAL = {"head", "tokens", "encoders", "contrast", "bf16", "geneeffect"}
ENCODERS = {"gene_layers", "cell_layers", "programs", "dropout"}
#: ``unified.geneeffect`` of the line contrast: the GeneEffect terms of the loss.
GENEEFFECT = ("mean", "mean_residual")
WEIGHTINGS = ("sum", "gradnorm")
READOUT_HIDDEN = 128
ALPHA, GRADNORM_RATE, GRADNORM_FLOOR = 1.5, 1e-3, 1e-4
FORK_STEPS = 4
#: The stream of each generator of a fit (``seed + STREAM * part``); the global
#: generator of interval ``k`` is that of ``interval + k``.
PARTS = {"sl": 20, "ge": 21, "response": 22, "loader": 23, "interval": 100}
#: The genes of the representation statistics.
PROBE_GENES = 512
# the records of ``representation`` that a check of an encoder arm keeps
SIZES = ("tokens", "head_input", "state_change", "line_part")
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
#: A gate within this of 0 or 1, or a correction within it of -1 or 1, is saturated.
SATURATED = 0.05


# ------------------------------------------------------------------- the config


def check_arm(arm: Any) -> None:
    more = set(arm) & OPTIONAL if isinstance(arm, Mapping) else set()
    require_keys(arm, ARM | more, "unified")
    form, tasks, fork = arm["form"], arm["tasks"], arm["fork"]
    if "encoders" in more:
        sizes = arm["encoders"]
        own = set(sizes) if isinstance(sizes, Mapping) else set()
        own &= {"operator_layers", "line_contrast"}
        require_keys(sizes, ENCODERS | own, "unified.encoders")
        rate, contrast = sizes["dropout"], "line_contrast" in own
        if contrast and (
            sizes["programs"] != 0
            or sizes["line_contrast"] == 1
            or "operator_layers" in own
            or {"contrast", "head"} & more
            or tasks != ["sl", "ge"]
            or arm["weighting"] != "sum"
            or arm["fork"] is not None
            or arm.get("geneeffect") not in GENEEFFECT
        ):
            raise ValueError(
                "unified.encoders.line_contrast: the lines of a kind in an SL step "
                "(two or more), with programs 0, no operator_layers, contrast or "
                f"head, the tasks [sl, ge], weighting sum, no fork and "
                f"unified.geneeffect of {GENEEFFECT}"
            )
        if (
            form != "shared"
            or not all(
                embedding.whole(sizes[k])
                # the line contrast has no program token
                for k in (ENCODERS | own) - {"dropout", *(["programs"] * contrast)}
            )
            or isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not 0 <= rate < 1
        ):
            raise ValueError(
                "unified.encoders: of the shared form, with whole numbers of "
                "layers and program tokens and a dropout in [0, 1)"
            )
    if (
        "encoders" in more
        and "operator_layers" in arm["encoders"]
        and (arm["weighting"] != "sum")
    ):
        raise ValueError("unified.encoders.operator_layers: with weighting sum")
    if "contrast" in more and (
        arm["contrast"] is not True
        or "encoders" not in more
        or arm.get("head", "decoupled") not in TWO_PART
    ):
        raise ValueError(
            "unified.contrast: true, with unified.encoders and a head in two parts"
        )
    if "geneeffect" in more and "line_contrast" not in (arm.get("encoders") or {}):
        raise ValueError("unified.geneeffect: with unified.encoders.line_contrast")
    if "bf16" in more and arm["bf16"] is not True:
        raise ValueError("unified.bf16: true, or no key")
    if "head" in more and (form != "shared" or arm["head"] not in SHARED_HEADS):
        raise ValueError(f"unified.head: one of {SHARED_HEADS}, of the shared form")
    if ("tokens" in more) != (form == "operator") or not (
        arm.get("tokens") is None or embedding.whole(arm["tokens"])
    ):
        raise ValueError(
            "unified.tokens: of the operator form, null (the state is the mean cell "
            "token) or the number of cell-program tokens"
        )
    if form == "operator" and (
        tasks != ["sl", "ge"] or fork is not None or not arm["basal"]
    ):
        raise ValueError(
            "unified: the operator form has the tasks [sl, ge], the basal input and "
            "no fork"
        )

    def subset(value: Any, of: Sequence[str]) -> bool:
        return (
            isinstance(value, list)
            and len(set(value)) == len(value)
            and set(value) <= set(of)
        )

    if form not in FORMS or not subset(tasks, TASKS) or "sl" not in tasks:
        raise ValueError(f"unified: form of {FORMS}, tasks of {TASKS} with sl")
    spaces = (*unified_response.SPACES,) if "response" in tasks else (None,)
    if arm["response"] not in spaces:
        raise ValueError(f"unified.response: one of {spaces} for these tasks")
    branches = arm["branches"]
    if any(not isinstance(arm[k], bool) for k in ("gate", "detach", "basal")):
        raise ValueError("unified: gate, detach and basal are true or false")
    if not subset(branches, BRANCHES) or (
        (branches or arm["gate"] or arm["detach"]) and (form != "pair" or not branches)
    ):
        raise ValueError(
            f"unified.branches: of {BRANCHES}; branches, gate and detach are of the "
            "pair form with a branch"
        )
    if form == "pair" and not set(tasks) - {"sl"} <= set(branches):
        raise ValueError("unified: an auxiliary task of the pair form has a branch")
    if arm["basal"] == (form == "pair" and not branches):
        raise ValueError(
            "unified.basal: false for the pair form without a branch, true for "
            "every other arm"
        )
    if arm["weighting"] not in WEIGHTINGS or (
        arm["weighting"] == "gradnorm"
        and (form != "shared" or set(tasks) != set(TASKS) or fork is not None)
    ):
        raise ValueError(
            f"unified.weighting: one of {WEIGHTINGS}; gradnorm is of the shared "
            "form with the three tasks and no fork"
        )
    if fork is not None and (
        form != "shared"
        or not isinstance(fork, list)
        or len(fork) not in (2, 3)
        or any(not subset(b, tasks) or "sl" not in b for b in fork)
        or len({tuple(b) for b in fork}) != len(fork)
        or set().union(*fork) != set(tasks)
    ):
        raise ValueError(
            "unified.fork: null, or two or three different lists of the arm's "
            "tasks, each with sl, that hold every task (the shared form)"
        )


def resolve(
    base: Mapping[str, Any], arm: Mapping[str, Any], task: str, manifest: str | None
) -> dict[str, Any]:
    """The config of one run: the SL model's config ``base`` with the arm's head and
    readout, the run's ``task`` (the output folder) and the response ``manifest``."""
    check_arm(arm)
    two = base["stage_two"]
    if (
        base["model"]["fusion"] != "adapter"
        or two["cm_mis"] is None
        or two["ema_decay"] is not None
    ):
        raise ValueError("base: the adapter fusion, stage_two.cm_mis and no ema_decay")
    if arm["basal"] and arm["response"] is not None and not manifest:
        raise ValueError("response_manifest: the folder of the response targets")
    head = arm.get("head", "decoupled") if arm["form"] != "pair" else "linear"
    cells, operator = base["cells"], arm["form"] == "operator"
    if operator:
        # the score is the second difference alone, and the state the cells alone
        head, ignored = "linear", ("pair_channels", "pair_lookup", "state_norm",
                                   "gene_context_inputs", "context_inputs")  # fmt: skip
        if any(base["model"][key] for key in ignored):
            raise ValueError(f"unified.form operator: no model {ignored}")
    if arm.get("tokens") or "encoders" in arm:
        # the model reads every cell: no row of a line at load
        cells = cells | {"subgroups": None, "components": None}
    subgroups = base["cells"].get("subgroups")
    # the score is the head alone: no pair spread term, no pair channel
    if head in PLAIN and (
        (subgroups is not None and int(subgroups["count"]) != 1)
        or base["model"]["pair_channels"]
        or base["model"]["pair_lookup"] is not None
    ):
        raise ValueError(
            f"unified.head {head}: cells.subgroups null or count 1, no "
            "model.pair_channels and model.pair_lookup null"
        )
    learned = "ge" in arm["tasks"]
    # the line contrast: a gene-mean output, and a residual less the mean of the kind
    contrast = "line_contrast" in arm.get("encoders", {})
    model = base["model"] | {
        "head": head,
        "representation": {
            "parent": "stack_lora", "readout": "mlp" if learned else "sum",
            "readout_hidden": READOUT_HIDDEN if learned else None,
            "target": "kind_residual" if contrast else "full",
            "fusion_hidden": ADAPTER_HIDDEN,
        },
    }  # fmt: skip
    config = {
        **base,
        "ranking_unit": "line_study",
        "kind": KIND,
        "task": task,
        "response_manifest": manifest,
        "model": model,
        "cells": cells,
        "unified": dict(arm),
    }
    if not arm["basal"]:
        config["encoder"] = None
    embedding.check_representation(config)
    return config


def load_config(path: Path) -> dict[str, Any]:
    raw = read_yaml(path)
    require_keys(raw, FILE, str(path))
    if raw["kind"] != KIND or not isinstance(raw["task"], str) or not raw["task"]:
        raise ValueError(f"{path}: kind {KIND} and a task")
    base = embedding.load_config(Path(raw["base"]))
    return resolve(base, raw["unified"], raw["task"], raw["response_manifest"])


# ------------------------------------------------------------------- the model


def build(
    config: Mapping[str, Any],
    data: embedding.Data,
    response: unified_response.Response | None,
) -> UnifiedModel:
    """The arm's model; of the encoder only its ``trained`` weights train."""
    arm = config["unified"]
    model = embedding.build_model(
        config, data, UnifiedModel,
        form=arm["form"], seed=int(config["seed"]),
        private=arm["tasks"] if arm["form"] == "private" else (),
        branches=arm["branches"], gate=arm["gate"], detach=arm["detach"],
        tokens=arm.get("tokens") or 0,
        encoders=arm.get("encoders"),
        contrast=arm.get("contrast", False),
        response=None if response is None
        else (response.target.shape[1], len(response.sources)),
    )  # fmt: skip
    if arm.get("geneeffect") == "mean":
        # no loss trains the residual readout: the model's GeneEffect is the gene
        # mean alone, not a map of the line part that nothing fitted
        torch.nn.init.zeros_(model.geneeffect_head["residual"].weight)
    if arm.get("bf16"):
        for module in model.modules():
            if hasattr(module, "bf16"):
                module.bf16 = True
    if model.encoder is not None:
        own = {id(p) for p in model.encoder.trained}
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(id(parameter) in own)
    return model


def trainable(model: torch.nn.Module) -> dict[str, Tensor]:
    """A copy of every weight that trains, by name: the state of a model whose
    other weights (the pretrained encoder) never change."""
    return {
        name: p.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def restore(model: torch.nn.Module, state: Mapping[str, Tensor]) -> None:
    own = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if own.keys() != state.keys():
        raise ValueError(
            f"the state is of another model: {sorted(own.keys() ^ state.keys())[:5]}"
        )
    with torch.no_grad():
        for name, parameter in own.items():
            parameter.copy_(state[name])


def fixed_marks(model: torch.nn.Module) -> Tensor:
    """Two sums of each tensor of the model that does not train: of its values, and
    of its values times a ramp over their places (a change of the order shows)."""
    fixed = [p for p in model.parameters() if not p.requires_grad]
    marks = []
    for values in [*fixed, *model.buffers()]:
        flat = values.detach().double().flatten()
        ramp = torch.linspace(1, 2, len(flat), dtype=flat.dtype, device=flat.device)
        marks += [flat.sum(), (flat * ramp).sum()]
    return torch.stack(marks) if marks else torch.zeros(0)


def parameter_counts(model: UnifiedModel) -> dict[str, int]:
    def count(parameters: Any) -> int:
        return sum(p.numel() for p in parameters)

    return embedding.parameter_counts(model) | {
        "private_adapters": count(model.private.parameters()),
        "branch_adapters": count(model.branch.parameters()),
        "corrections": count(model.correction.parameters()),
        "gates": count(model.gate.parameters()),
        "response_decoder": count(model.response_head.parameters())
        + (0 if model.response_offset is None else model.response_offset.numel()),
        "trained": count(p for p in model.parameters() if p.requires_grad),
    }


# ------------------------------------------------------------------- one update


def kinds(data: embedding.Data, lines: Tensor) -> list[Tensor]:
    """``lines`` (positions) in two parts: those with cells, then the bulk-only
    ones (``Data.real``); a part can be empty."""
    real = data.real[lines.to(data.device)].cpu()
    return [lines[real], lines[~real]]


def step_sets(
    model: UnifiedModel,
    data: embedding.Data,
    lines: Tensor,
    config: Mapping[str, Any],
    generator: torch.Generator,
) -> dict[int, Line]:
    """What the line contrast reads of each of the ``lines`` of an SL step. For
    each kind, the set of the step is its lines among ``lines`` and fill lines: an
    even draw without replacement from the other SL training lines of the kind,
    up to ``unified.encoders.line_contrast`` lines. Each line of a set is read one
    time on its cells of the step; the reference of a line is the states of the
    other lines of its set."""
    cells, count = config["cells"], config["unified"]["encoders"]["line_contrast"]
    out = {}
    for mine, pool in zip(kinds(data, lines.cpu()), kinds(data, data.training_lines)):
        if not len(mine):
            continue
        rest = pool[~torch.isin(pool, mine)]
        order = torch.randperm(len(rest), generator=generator)
        both = torch.cat([mine, rest[order[: max(count - len(mine), 0)]]])
        block = embedding.line_tokens(
            model, data, both, int(cells["per_step"]), generator,
            float(cells["dropout"]),
        )  # fmt: skip
        states = model.line_state(block)
        for i, line in enumerate(mine.tolist()):
            others = torch.arange(len(both), device=states.device) != i
            out[line] = block.one(i)._replace(reference=Line(states[others]))
    return out


def contrast_dependency_terms(
    model: UnifiedModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    generator: torch.Generator,
) -> dict[str, Tensor] | None:
    """The GeneEffect terms of the line contrast (``mean`` and ``residual``) for a
    block of ``stage_one.genes_per_step`` genes by ``stage_one.lines_per_step`` fit
    lines, each kind with its share of the fit lines; the line part of each line
    is centred on the other lines of its kind in the block. None for a block
    without a value."""
    one, cells = config["stage_one"], config["cells"]
    genes = torch.randperm(len(data.genes), generator=generator)
    genes = genes[: one["genes_per_step"]].to(data.device)
    pools = kinds(data, data.fit.cpu())
    first = round(one["lines_per_step"] * len(pools[0]) / len(data.fit))
    u, lines, parts = model.gene_vectors()[genes], [], []
    for pool, count in zip(pools, (first, one["lines_per_step"] - first)):
        mine = pool[torch.randperm(len(pool), generator=generator)[:count]]
        if len(mine) < 2:
            continue
        tokens = embedding.line_tokens(
            model, data, mine, int(cells["per_step"]), generator,
            float(cells["dropout"]),
        )  # fmt: skip
        gene, v = model.read(u, tokens)
        lines.append(mine.to(data.device))
        parts.append(v)
    lines = torch.cat(lines)
    if not torch.isfinite(data.targets[lines][:, genes]).any():
        return None
    return embedding.geneeffect_terms(
        model, data, "kind_residual", genes, lines, gene, torch.cat(parts)
    )


def contrast_dependency_loss(
    model: UnifiedModel,
    data: embedding.Data,
    config: Mapping[str, Any],
    generator: torch.Generator,
) -> Tensor | None:
    """The GeneEffect loss of the line contrast (``contrast_dependency_terms``): the
    gene-mean term; with ``unified.geneeffect: mean_residual``, plus the residual
    term. None for a block without a value."""
    terms = contrast_dependency_terms(model, data, config, generator)
    if terms is None:
        return None
    if config["unified"]["geneeffect"] == "mean":
        return terms["mean"]
    return terms["mean"] + terms["residual"]


def task_losses(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
    batch: Any,
    generators: Mapping[str, torch.Generator],
    response: unified_response.Response | None,
    active: Sequence[str],
) -> dict[str, Tensor]:
    """The loss of each task of ``active`` that has a batch at this update."""
    read = None
    if model.line_contrast:
        read = step_sets(model, data, batch.unique_entity_ids, config, generators["sl"])
    slot = embedding.cm_mis_loss(
        model, data, pairs, config, generators["sl"], batch, read
    )
    weight = batch.mis_weights.to(slot.device, slot.dtype) / len(slot)
    out = {"sl": (weight * slot).sum()}
    if "ge" in active and model.line_contrast:
        loss = contrast_dependency_loss(model, data, config, generators["ge"])
        if loss is not None:
            out["ge"] = loss
    elif "ge" in active:
        one, generator = config["stage_one"], generators["ge"]
        genes = torch.randperm(len(data.genes), generator=generator)
        lines = torch.randperm(len(data.fit), generator=generator)
        genes = genes[: one["genes_per_step"]].to(data.device)
        lines = data.fit[lines[: one["lines_per_step"]].to(data.device)]
        if torch.isfinite(data.targets[lines][:, genes]).any():
            out["ge"] = embedding.dependency_loss(
                model, data, genes, lines, config, generator
            )
    if "response" in active:
        out["response"] = unified_response.loss(
            model, data, response, response.draw(), config, response.generator
        )
    return out


def groups(model: UnifiedModel, config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The optimizer's parameter groups (``embedding.pair_groups``); the gate and
    the scale of the ``operator`` form, its head group, have no weight decay."""
    out = embedding.pair_groups(model, config, True, False)
    if model.form == "operator":
        out[0]["weight_decay"] = 0.0
    return out


def probes(model: UnifiedModel) -> dict[str, list[torch.nn.Parameter]]:
    """The weights that every task reads, where the task gradients are compared:
    the gene encoder; with a shared adapter, also its last layer; with a cell-state
    encoder, also that; with a state operator, its first and its last layer in the
    place of the adapter."""
    out = {"gene_encoder": [
        *model.gene_encoder.parameters(),
        *([] if model.deviation is None else [model.deviation]),
    ]}  # fmt: skip
    if model.transition is not None:
        # a layer of the stack: self-attention, cross-attention, feed-forward
        layers = model.transition.stack.layers
        out["operator_first"] = list(layers[:3].parameters())
        out["operator_last"] = list(layers[-3:].parameters())
    elif model.form != "pair":
        out["adapter"] = [model.fusion["adapter"][-1].weight]
    if model.cell_state is not None:
        out["cell_state"] = list(model.cell_state.parameters())
    return out


def gradients(
    parts: Mapping[str, Tensor], groups: Mapping[str, list[torch.nn.Parameter]]
) -> dict[str, float]:
    """The norm of each task's gradient at each group of ``probes`` and the cosine
    of each two tasks' gradients there."""
    out = {}
    for name, parameters in groups.items():
        flat = {}
        for task, loss in parts.items():
            found = torch.autograd.grad(
                loss, parameters, retain_graph=True, allow_unused=True
            )
            flat[task] = torch.cat([
                (torch.zeros_like(p) if g is None else g).flatten()
                for g, p in zip(found, parameters)
            ])  # fmt: skip
            out[f"{name}_norm_{task}"] = float(flat[task].norm())
        for a, b in itertools.combinations(flat, 2):
            out[f"{name}_cosine_{a}_{b}"] = float(
                F.cosine_similarity(flat[a], flat[b], dim=0)
            )
    return out


class GradNorm:
    """The task weights of GradNorm (the module docstring). ``reference``: the
    first positive loss of each task; ``skipped``: the updates without a step of
    the weights, by reason."""

    def __init__(self, tasks: Sequence[str]) -> None:
        self.tasks = list(tasks)
        self.weights = torch.ones(len(self.tasks), requires_grad=True)
        self.optimizer = torch.optim.Adam([self.weights], lr=GRADNORM_RATE)
        self.reference: dict[str, float] = {}
        self.skipped: dict[str, int] = {}

    def of(self, parts: Mapping[str, Tensor]) -> dict[str, float]:
        weights = self.weights.detach().tolist()
        return {t: weights[self.tasks.index(t)] for t in parts}

    def update(self, parts: Mapping[str, Tensor], shared: Tensor) -> dict[str, Any]:
        """One step of the weights from the losses ``parts`` of an update and the
        shared weight ``shared``; the record of the update (the weights that the
        update used)."""
        values = {task: float(loss.detach()) for task, loss in parts.items()}
        for task, value in values.items():
            if task not in self.reference and value > 0:
                self.reference[task] = value
        record = {
            f"weight_{t}": w for t, w in self.of(dict.fromkeys(self.tasks)).items()
        }
        reason, norms = None, None
        if set(parts) != set(self.tasks):
            reason = "a task without a batch"
        elif len(self.reference) < len(self.tasks):
            reason = "a task without a positive loss"
        else:
            norms = torch.stack([
                torch.linalg.vector_norm(
                    torch.autograd.grad(parts[t], shared, retain_graph=True)[0]
                )
                for t in self.tasks
            ]).detach().float().cpu()  # fmt: skip
            if not bool(torch.isfinite(norms).all()):
                reason = "a gradient norm that is not finite"
        if reason is not None:
            self.skipped[reason] = self.skipped.get(reason, 0) + 1
            return record | {"gradnorm_skipped": reason}
        ratio = torch.tensor([values[t] / self.reference[t] for t in self.tasks])
        size = self.weights * norms
        target = (size.mean() * (ratio / ratio.mean()) ** ALPHA).detach()
        self.optimizer.zero_grad()
        (size - target).abs().sum().backward()
        self.optimizer.step()
        with torch.no_grad():
            # above the floor, with a sum of the number of tasks
            n, floor = len(self.tasks), GRADNORM_FLOOR
            over = self.weights.clamp_(min=floor) - floor
            self.weights.copy_(floor + over * (n - n * floor) / over.sum())
        return record | {f"norm_{t}": float(x) for t, x in zip(self.tasks, norms)}

    def state(self) -> dict[str, Any]:
        return {
            "weights": self.weights.detach().clone(),
            # a copy: ``state_dict`` gives the optimizer's own tensors
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "reference": dict(self.reference),
            "skipped": dict(self.skipped),
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        with torch.no_grad():
            self.weights.copy_(state["weights"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.reference, self.skipped = dict(state["reference"]), dict(state["skipped"])


def updates(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
    batches: Sequence[Any],
    generators: Mapping[str, torch.Generator],
    response: unified_response.Response | None,
    active: Sequence[str],
    optimizer: torch.optim.Optimizer,
    gradnorm: GradNorm | None,
    first: int,
    branch: int,
) -> dict[str, Any]:
    """One update for each CM-MIS batch of ``batches`` with the tasks ``active``
    (``first``: the number of the first update). Returns the mean loss, the updates
    and the omitted batches of each task, and the mean of ``gradients`` over every
    ``embedding.ALIGN_EVERY``-th update."""
    trained = [p for group in optimizer.param_groups for p in group["params"]]
    groups = probes(model)
    sums = dict.fromkeys(active, 0.0)
    counts = dict.fromkeys(active, 0)
    probed: dict[str, list[float]] = {}
    for k, batch in enumerate(batches):
        at = first + k
        parts = task_losses(
            model, data, pairs, config, batch, generators, response, active
        )
        for task, part in parts.items():
            embedding.finite_loss(part, f"the {task} loss of update {at + 1}")
        weights = dict.fromkeys(parts, 1.0) if gradnorm is None else gradnorm.of(parts)
        loss = sum(weights[t] * parts[t] for t in parts)
        record = {"branch": branch, "update": at, "loss": float(loss.detach())}
        record |= {f"loss_{t}": float(part.detach()) for t, part in parts.items()}
        if at % embedding.ALIGN_EVERY == 0:
            seen = gradients(parts, groups)
            for key, value in seen.items():
                probed.setdefault(key, []).append(value)
            record |= seen
        if gradnorm is not None:
            record |= gradnorm.update(parts, model.fusion["adapter"][-1].weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        embedding.clip(trained, config["stage_two"]["clip_norm"])
        optimizer.step()
        if data.tracker is not None:
            data.tracker.log("train", record)
            data.tracker.step += 1
        for task, part in parts.items():
            sums[task] += float(part.detach())
            counts[task] += 1
    empty = [t for t in active if not counts[t]]
    if empty:
        raise RuntimeError(f"no batch of {empty} in {len(batches)} updates")
    return {
        "tasks": list(active),
        "loss": {t: sums[t] / counts[t] for t in active},
        "updates": counts,
        "omitted": {t: len(batches) - counts[t] for t in active},
        "gradients": {key: float(np.mean(values)) for key, values in probed.items()},
    }


# ------------------------------------------------------------------- the fit


def simplex(branches: int) -> list[tuple[float, ...]]:
    """The coefficients of the merged weights: every list of ``branches`` multiples
    of ``1 / FORK_STEPS`` that sum to 1, the larger first coefficient first, then
    the larger second."""
    grid = itertools.product(range(FORK_STEPS, -1, -1), repeat=branches)
    return [
        tuple(k / FORK_STEPS for k in point)
        for point in grid
        if sum(point) == FORK_STEPS
    ]


def merged(
    states: Sequence[Mapping[str, Tensor]], coefficients: Sequence[float]
) -> dict[str, Tensor]:
    return {
        name: sum(a * state[name] for a, state in zip(coefficients, states))
        for name in states[0]
    }


def draw_state(
    generators: Mapping[str, torch.Generator],
    response: unified_response.Response | None,
) -> dict[str, Any]:
    """The place of each task's draws."""
    out = {task: g.get_state() for task, g in generators.items()}
    return out | {"response": None if response is None else response.state()}


def load_draws(
    generators: Mapping[str, torch.Generator],
    response: unified_response.Response | None,
    state: Mapping[str, Any],
) -> None:
    for task, generator in generators.items():
        generator.set_state(state[task])
    if response is not None:
        response.load_state(state["response"])


def same(a: Any, b: Any) -> bool:
    if isinstance(a, Tensor):
        return torch.equal(a, b)
    if isinstance(a, Mapping):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def correction_stats(
    trace: Sequence[Mapping[str, tuple[Tensor, Tensor | None]]],
) -> dict[str, dict[str, Any]]:
    """Of each branch of the pair form over the scored rows: the mean, the mean
    size and the saturated share of the correction; the quantiles, the mean and the
    saturated share of the gate; the mean and the mean size of what the branch adds
    to the score."""
    out = {}
    for branch in trace[0]:
        q = torch.cat([part[branch][0] for part in trace]).float().cpu().numpy()
        record = {
            "correction_mean": q.mean(),
            "correction_size": np.abs(q).mean(),
            "correction_saturated": (np.abs(q) > 1 - SATURATED).mean(),
        }
        added = q
        if trace[0][branch][1] is not None:
            gate = torch.cat([part[branch][1] for part in trace]).float().cpu().numpy()
            added = gate * q
            record |= {
                "gate_quantiles": dict(
                    zip(map(str, QUANTILES), np.quantile(gate, QUANTILES).tolist())
                ),
                "gate_mean": gate.mean(),
                "gate_saturated": ((gate < SATURATED) | (gate > 1 - SATURATED)).mean(),
            }
        record |= {"added_mean": added.mean(), "added_size": np.abs(added).mean()}
        out[branch] = jsonable(record)
    return out


def operator_stats(model: UnifiedModel, scores: np.ndarray) -> dict[str, Any] | None:
    """Of the ``operator`` form (None for another): the gate ``tanh(a)``, the scale
    ``exp(t)`` of the score, and the quantiles of ``|e|`` of the rows of ``scores``."""
    if model.form != "operator":
        return None
    scale = float(model.score_scale.exp())
    size = np.quantile(np.abs(scores) / scale, QUANTILES)
    return {
        "gate": float(torch.tanh(model.operator_gate)),
        "scale": scale,
        "epistasis_size": {f"q{round(100 * q)}": float(v)
                           for q, v in zip(QUANTILES, size)},
    }  # fmt: skip


def validate(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, Any] | None]:
    """The validation metrics of the present weights, the validation lines read
    again from the present encoder, and ``correction_stats`` of the validation rows
    (without a branch: ``operator_stats``). No test row is read."""
    val = np.flatnonzero((data.rows["split"] == "val").to_numpy())
    rows = data.rows.iloc[val]
    if data.live is not None:
        lines = set(rows["line"].tolist())
        if model.line_contrast:  # the reference of a line: the SL training lines
            lines |= set(data.training_lines.tolist())
        data.live.refresh(
            model.encoder, data, sorted(m for m in lines if m < len(data.live.counts))
        )
    model.trace = [] if model.branches else None
    try:
        scores = embedding.pair_scores(model, data, pairs, val, config)
    finally:
        trace, model.trace = model.trace, None
    held = sl_metrics(rows, scores, int(config["top_k"]))["val"]
    return held, correction_stats(trace) if trace else operator_stats(model, scores)


def fit(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
    response: unified_response.Response | None,
    resume: Path | None = None,
    manifest: Mapping[str, Any] | None = None,
    start: Callable[[], dict[str, Any]] = dict,
) -> dict[str, Any]:
    """The fit of the config's arm from the model's present weights (the module
    docstring). Returns its state: ``history`` (one record for each check), ``best``
    (the check, score, coefficients and weights of the selected state) and what
    ``start()`` gave before the first update; the model is left at its last merged
    weights. ``resume``: the file that holds the state after each check; a fit goes
    on from an existing one, which must be of ``manifest``."""
    arm, train, seed = config["unified"], config["stage_two"], int(config["seed"])
    branches = arm["fork"] or [arm["tasks"]]
    per, checks, patience = (
        int(train[key]) for key in ("steps_per_epoch", "max_epochs", "patience")
    )
    optimizers = [
        torch.optim.AdamW(
            groups(model, config),
            lr=train["learning_rate"], weight_decay=train["weight_decay"],
        )
        for _ in branches
    ]  # fmt: skip
    generators = {t: embedding.part_generator(seed, PARTS[t]) for t in ("sl", "ge")}
    # one loader for the fit, so its negative queues go on between the intervals
    loader = make_cm_mis_loader(pairs.cm_mis, seed=seed + STREAM * PARTS["loader"])
    batches = (batch for _ in itertools.count() for batch in loader)
    gradnorm = GradNorm(arm["tasks"]) if arm["weighting"] == "gradnorm" else None
    if resume is not None and resume.exists():
        kept = torch.load(resume, map_location="cpu", weights_only=False)
        if kept["manifest"] != manifest:
            raise ValueError(f"{resume} is the state of another run: move it aside")
        state = kept["fit"]
        restore(model, kept["weights"])
        for optimizer, moments in zip(optimizers, kept["optimizers"], strict=True):
            optimizer.load_state_dict(moments)
        load_draws(generators, response, kept["draws"])
        if gradnorm is not None:
            gradnorm.load_state(kept["gradnorm"])
        for _ in range(state["check"] * per):  # the batches of the checks before
            next(batches)
        log.info("the fit goes on after check %d", state["check"])
    else:
        state = {"check": 0, "bad": 0, "done": False, "best": None, "history": [],
                 **start()}  # fmt: skip
    fixed = fixed_marks(model)
    # the name of the second record of ``validate`` in a check's history
    record = "operator" if model.form == "operator" else "corrections"
    if data.live is not None:
        data.live.active = True
    try:
        while not state["done"]:
            began = time.monotonic()
            interval = [next(batches) for _ in range(per)]
            origin, mark = trainable(model), draw_state(generators, response)
            ends, end, records = [], {}, []
            for b, (active, optimizer) in enumerate(zip(branches, optimizers)):
                # each branch: the same weights, the same draws
                restore(model, origin)
                load_draws(generators, response, mark)
                torch.manual_seed(seed + STREAM * (PARTS["interval"] + state["check"]))
                records.append(
                    updates(
                        model, data, pairs, config, interval, generators, response,
                        active, optimizer, gradnorm, state["check"] * per, b,
                    )
                )  # fmt: skip
                ends.append(trainable(model))
                if not torch.equal(fixed_marks(model), fixed):
                    raise RuntimeError("a weight that does not train has changed")
                after = draw_state(generators, response)
                for task in active:
                    if task in end and not same(end[task], after[task]):
                        raise RuntimeError(f"two branches drew other {task} batches")
                    end[task] = after[task]
            load_draws(generators, response, mark | end)
            trained = time.monotonic() - began
            candidates = []
            for coefficients in simplex(len(branches)):
                restore(model, merged(ends, coefficients))
                held, corrections = validate(model, data, pairs, config)
                candidates.append(
                    {"coefficients": list(coefficients), record: corrections,
                     **{f"val_{m}": held[m] for m in METRICS}}
                )  # fmt: skip
            # the first of the highest: ``simplex`` orders the ties
            chosen = max(candidates, key=lambda c: c[f"val_{SELECT}"])
            restore(model, merged(ends, chosen["coefficients"]))
            state["check"] += 1
            score = chosen[f"val_{SELECT}"]
            if state["best"] is None or score > state["best"]["score"]:
                state["best"] = {
                    "check": state["check"], "score": score,
                    "coefficients": chosen["coefficients"],
                    "weights": {n: t.cpu() for n, t in trainable(model).items()},
                }  # fmt: skip
                state["bad"] = 0
            else:
                state["bad"] += 1
            state["done"] = state["bad"] >= patience or state["check"] >= checks
            seconds = time.monotonic() - began
            sizes = None
            if model.cell_state is not None:
                # one branch: the validation lines are of the chosen weights
                sizes = representation(model, data, config)
                sizes = {k: sizes[k] for k in SIZES if k in sizes}
            state["history"].append({
                **chosen,
                "sizes": sizes,
                "check": state["check"],
                "logical_updates": state["check"] * per,
                "branch_updates": state["check"] * per * len(branches),
                "val_four_metric_mean": float(
                    np.mean([chosen[f"val_{m}"] for m in METRICS])
                ),
                "branches": records,
                "candidates": [
                    {k: v for k, v in c.items() if k != "corrections"}
                    for c in candidates
                ],
                "gradnorm": None if gradnorm is None else {
                    "weights": gradnorm.of(dict.fromkeys(gradnorm.tasks)),
                    "skipped": dict(gradnorm.skipped),
                },
                "train_seconds": trained,
                "seconds": seconds,
                "updates_per_second": per * len(branches) / trained,
                "peak_gpu_gb": torch.cuda.max_memory_allocated(data.device) / 2**30
                if data.device.type == "cuda" else None,
            })  # fmt: skip
            if data.tracker is not None:
                data.tracker.log("check", {
                    k: v for k, v in state["history"][-1].items()
                    if k not in ("branches", "candidates", "corrections")
                })  # fmt: skip
            log.info(
                "check %d: validation normalized AUPRC %.4f (coefficients %s), "
                "%.0f s", state["check"], score, chosen["coefficients"], seconds,
            )  # fmt: skip
            if resume is not None:
                kept = {
                    "manifest": manifest, "fit": state,
                    "weights": {n: t.cpu() for n, t in trainable(model).items()},
                    "optimizers": [o.state_dict() for o in optimizers],
                    "draws": draw_state(generators, response),
                    "gradnorm": None if gradnorm is None else gradnorm.state(),
                }  # fmt: skip
                replace_with(resume, lambda temporary: torch.save(kept, temporary))
    finally:
        if data.live is not None:
            data.live.active = False
    return state


# ------------------------------------------------------------------- the scoring


def quantiles(x: Tensor) -> dict[str, float]:
    """The ``QUANTILES`` of the values of ``x``."""
    values = np.quantile(x.double().flatten().cpu().numpy(), QUANTILES)
    return dict(zip(map(str, QUANTILES), values.tolist()))


def spread(x: Tensor) -> dict[str, float]:
    """The total variance of the rows of ``x`` and ``spectrum_stats`` of their
    covariance."""
    x = x.double()
    x = x - x.mean(dim=0)
    values = torch.linalg.eigvalsh(x.T @ x / (len(x) - 1)).clamp_min(0)
    return {"variance": float(values.sum())} | spectrum_stats(values.cpu().numpy())


@embedding.scoring
def representation(
    model: UnifiedModel, data: embedding.Data, config: Mapping[str, Any]
) -> dict[str, dict[str, float]]:
    """``spread`` of what the tasks share: ``u`` of ``PROBE_GENES`` genes with a
    vector (a seeded draw), and ``z`` of each adapter that reads the basal input,
    for those genes in the validation lines. With cell-program tokens, ``tokens``:
    the effective rank of a validation line's program tokens, the mean over the
    lines that have them; with the cell-state encoder, also the mean cosine of two
    program tokens of a line. With the token encoders, ``head_input``: the
    quantiles (``QUANTILES``) of the norm of each half of the SL head's input, for
    pairs of the probe genes in the validation lines; with a state operator,
    ``state_change``: those of the norm of a gene's change of the state tokens of
    a line over the norm of those tokens."""
    vectors = model.gene_vectors()[:-1]
    has = vectors.ne(0).any(dim=1).nonzero().flatten().cpu()
    order = torch.randperm(
        len(has), generator=torch.Generator().manual_seed(int(config["seed"]))
    )
    genes = has[order[:PROBE_GENES]].sort().values.to(data.device)
    lines = torch.tensor(
        sorted(set(data.rows.loc[data.rows["split"] == "val", "line"].tolist()))
    )
    out = {"u": spread(vectors[genes][:, : model.width])}
    if not config["unified"]["basal"]:
        return out
    if model.line_contrast and data.real is not None:
        # one reference: the validation lines of the kind of the first one
        lines = lines[(data.real[lines] == data.real[lines[0]]).cpu()]
    tokens = embedding.line_tokens(model, data, lines, None, None)
    if model.line_contrast:
        tokens = tokens._replace(reference=embedding.contrast_reference(
            model, data, int(lines[0]), data.training_lines
        ))  # fmt: skip
    # the cell-state encoder's tokens are the mean cell token, then the programs
    first = 0 if model.cell_state is None else 1
    if model.programs and tokens.mask[:, first].any():
        # of each line's program tokens; near 1: they are copies of one vector
        kept = tokens.mask[:, first]
        programs = tokens.cells[kept, first : first + model.programs].double()
        values = torch.linalg.svdvals(programs).square().cpu().numpy()
        out["tokens"] = {"effective_rank": float(np.mean(
            [spectrum_stats(v)["effective_rank"] for v in values]
        ))}  # fmt: skip
        if model.cell_state is not None and model.programs > 1:
            unit = F.normalize(programs, dim=-1)
            apart = ~torch.eye(model.programs, dtype=torch.bool, device=unit.device)
            out["tokens"]["cosine"] = float(
                (unit @ unit.transpose(1, 2))[:, apart].mean()
            )
    for route in ("ge", *model.branch):
        _, z = model.represent(route, vectors[genes], tokens, tokens.of(genes))
        out[f"z_{route}"] = spread(z.flatten(0, 1))
    if model.cell_state is None:
        return out
    gene, v = model.represent("sl", vectors[genes], tokens, tokens.of(genes))
    v = model.own("sl", gene, v)
    if model.line_contrast:
        # the size of the line part beside the gene vector
        out["line_part"] = quantiles((v - gene).norm(dim=-1) / gene.norm(dim=-1))
    a, b = v[:, 0 : len(genes) - 1 : 2], v[:, 1::2]
    panel = model.panel_vectors() if model.contrast else None
    pair = [
        a[i] * b[i] if panel is None
        else model.centred(a[i], b[i], tokens.one(i), panel)
        for i in range(len(lines))
    ]  # fmt: skip
    out["head_input"] = {
        "sum": quantiles((a + b).norm(dim=-1)),
        "pair": quantiles(torch.stack(pair).norm(dim=-1)),
    }
    if model.transition is not None:
        there = tokens.mask[:, None, :, None].to(v.dtype)
        change = model.transition.change(vectors[genes], tokens.cells, tokens.mask)
        # over the tokens and the width: two tokens' changes do not cancel
        change = (change * there).flatten(2).norm(dim=-1)
        state = (tokens.cells * there[:, 0]).flatten(1).norm(dim=-1)
        kept = tokens.mask.any(dim=1)
        out["state_change"] = quantiles((change / state[:, None])[kept])
    return out


@embedding.scoring
def pooled_scores(model, data, pairs, scores):
    """Subtract a fixed training panel's mean logit in each held context.

    For an anchor, keep the anchor and use the panel's partners. No held
    candidates contribute to the reference score.
    """
    rows = data.rows
    fit = training_rows(study_lists(rows))
    eligible = rows.loc[fit & rows.design.eq("combinatorial"), ["a", "b"]]
    panel = eligible.drop_duplicates().sort_values(["a", "b"])
    if panel.empty:
        raise ValueError("No training pairs for the pooled score reference")
    panel = panel.sample(n=min(1024, len(panel)), random_state=0)
    a, b = torch.as_tensor(panel.to_numpy().T.copy(), device=data.device)
    u = pairs.vectors(model.gene_vectors())
    adjusted = scores.copy()
    # The score key does not include condition. Shift all copies before deduplication.
    held = rows.loc[rows.split.ne("train")]
    for line, part in held.groupby("line"):
        tokens = embedding.one_line(model, data, int(line), None, None)
        groups = part.a.where(part.design.eq("anchor"), -1)
        for anchor, group in part.groupby(groups):
            left = a if anchor == -1 else torch.full_like(a, int(anchor))
            flag = torch.full_like(a, anchor == -1, dtype=torch.bool)
            # Only the head sets the offset. Keep optional pair-channel terms intact.
            reference = model.head_score(
                u[left], u[b], flag, tokens, tokens.of(left), tokens.of(b)
            )
            adjusted[group.index] -= float(reference.double().mean())
    return embedding.finite_scores(adjusted, rows.model_id.to_numpy(), "pooled score")


def evaluate(
    model: UnifiedModel,
    data: embedding.Data,
    pairs: embedding.PairRows,
    config: Mapping[str, Any],
    response: unified_response.Response | None,
    run_dir: Path,
    measured: Sequence[str] | None,
) -> dict[str, Any]:
    """Scores the model's present weights once: every row and every control of
    ``embedding.basal_input_controls`` (``scores/``; with the token encoders and a
    head in two parts, also ``no_pair_term``), with every line that is read
    written again from the present encoder. Returns the SL metrics, those of each
    control and their differences from the model's, each line's metrics, the
    validation metrics without each branch of the pair form and without all
    (no refit), ``correction_stats`` of every row, of the ``operator`` form
    ``operator_stats`` with the SL metrics of the lethality score (its file:
    ``scores/``) and each split's rows with a gene without a vector, the statistics of
    ``representation``, the GeneEffect error of the early-stop lines and the
    response error of the held targets."""
    arm, top_k, rows = config["unified"], int(config["top_k"]), data.rows
    every = np.arange(len(rows))
    encoder = None
    if data.live is not None:
        lines = {*rows["line"].tolist(), *data.stop.tolist()}
        if response is not None:
            lines |= set(response.line.tolist())
        if model.line_contrast:  # the reference of a line's GeneEffect: the fit lines
            lines |= set(data.fit.tolist())
        data.live.refresh(
            model.encoder, data, sorted(m for m in lines if m < len(data.live.counts))
        )
        encoder = embedding.live_record(model, data, refresh=False)
    model.trace = [] if model.branches else None
    try:
        scores = embedding.pair_scores(model, data, pairs, every, config)
    finally:
        trace, model.trace = model.trace, None
    controls = embedding.basal_input_controls(model, data, pairs, config, every)
    if model.cell_state is not None and model.head_form in TWO_PART:
        # the score without the second half of the head input (no refit)
        model.no_pair_term = True
        try:
            controls["no_pair_term"] = embedding.pair_scores(
                model, data, pairs, every, config
            )
        finally:
            model.no_pair_term = False
    write_parquet(
        run_dir / "rows.parquet", rows[[*LIST_KEYS, "gene_a", "gene_b", "label"]]
    )
    matched = rows[KEYS].assign(pooled_score=pooled_scores(model, data, pairs, scores))
    write_scores(run_dir, matched, {SCORER: scores})
    write_scores(run_dir, rows[KEYS], embedding.controls_named(controls))
    operator = operator_stats(model, scores)
    if operator is not None:
        model.part = "lethality"
        try:
            lethality = embedding.pair_scores(model, data, pairs, every, config)
        finally:
            model.part = "epistasis"
        write_scores(
            run_dir, rows[KEYS], embedding.controls_named({"lethality": lethality})
        )
        u = pairs.vectors(model.gene_vectors()).ne(0).any(dim=1)
        without = ~(u[pairs.a] & u[pairs.b]).cpu().numpy()
        operator |= {
            "lethality": sl_metrics(rows, lethality, top_k, measured),
            # the score of these rows is 0: one of their genes has no vector
            "rows_without_a_vector": {
                split: {"rows": int(mine.sum()), "without": int((mine & without).sum())}
                for split in sorted(set(rows["split"]))
                for mine in [(rows["split"] == split).to_numpy()]
            },
        }
    sl = sl_metrics(rows, scores, top_k, measured)
    sl_controls = {
        name: sl_metrics(rows, control, top_k, measured)
        for name, control in controls.items()
    }
    others = [name for name in controls if name.startswith("other_line")]
    differences = {
        side: {
            "mean_input": {
                m: sl[side][m] - sl_controls["mean_input"][side][m] for m in METRICS
            },
            "other_line": {
                m: sl[side][m]
                - float(np.mean([sl_controls[o][side][m] for o in others]))
                for m in METRICS
            },
        }
        for side in sl
    }
    ablations = None
    if model.branches:
        val = np.flatnonzero((rows["split"] == "val").to_numpy())
        off = [frozenset({t}) for t in model.branches]
        off += [frozenset(model.branches)] if len(model.branches) > 1 else []
        ablations = {}
        try:
            for model.ablated in off:
                ablations["+".join(sorted(model.ablated))] = sl_metrics(
                    rows.iloc[val],
                    embedding.pair_scores(model, data, pairs, val, config), top_k,
                )["val"]  # fmt: skip
        finally:
            model.ablated = frozenset()
    return {
        "sl": sl,
        "sl_controls": sl_controls,
        "sl_control_differences": differences,
        "sl_lines": embedding.line_table(rows, scores, top_k),
        "line_dependence": embedding.line_dependence(
            rows, scores, controls["other_line"]
        ),
        "ablations": ablations,
        "corrections": correction_stats(trace) if trace else None,
        "operator": operator,
        "representation": representation(model, data, config),
        "geneeffect_stop_mse": embedding.stop_loss(model, data, config)
        if "ge" in arm["tasks"] else None,
        "response": None if response is None
        else response.record | unified_response.held_error(model, data, response),
        "encoder": encoder,
    }  # fmt: skip


@functools.lru_cache(maxsize=None)
def _sha256(path: str, modified: int, size: int) -> str:
    return unified_response.sha256(Path(path))


def sha256(path: Path) -> str:
    """The SHA-256 of a file; a file is read once for each of its states."""
    stat = Path(path).stat()
    return _sha256(str(path), stat.st_mtime_ns, stat.st_size)


def file_digests(config: Mapping[str, Any]) -> dict[str, Any]:
    """The digests of the input files of a run that are read whole: the labels, the
    split and the encoder's pretrained weights."""
    encoder = config["encoder"]
    return {
        "labels_sha256": sha256(Path(config["labels"])),
        "split_sha256": sha256(Path(config["split"])),
        "encoder_sha256": None if encoder is None
        else sha256(Path(encoder["weights"]) / CHECKPOINT),
    }  # fmt: skip


def data_digest(data: embedding.Data) -> str:
    """The SHA-256 of what a run reads as loaded: the genes, the lines, the
    GeneEffect targets, the expression, the cells of the frozen cache, the gene
    sources and the benchmark rows; with an encoder, the number and the sum of its
    counts."""
    digest = hashlib.sha256("\n".join([*data.genes, *data.lines]).encode())
    sources = [t for pair in data.sources.values() for t in pair]
    for values in (data.targets, data.expression, data.cells, *sources):
        digest.update(values.detach().cpu().numpy().tobytes())
    rows = data.rows[[*KEYS, "split", "label"]]
    digest.update(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes())
    if data.live is not None:
        counts = data.live.values
        total = float(counts.sum(dtype=torch.float64))  # no second copy on the GPU
        digest.update(f"{len(counts)} {total!r}".encode())
    return digest.hexdigest()


def run_files(run_dir: Path) -> list[Path]:
    """The files of a finished run that a later reading needs."""
    files = [run_dir / name for name in ("best.pt", "resume.pt", "states/initial.pt")]
    files += sorted((run_dir / "scores").glob("*.parquet"))
    return (
        files
        + [run_dir / "rows.parquet"]
        + [p for p in [run_dir / "predictions.parquet"] if p.exists()]
    )


def verify(run_dir: Path, config: Mapping[str, Any]) -> None:
    """Before a finished run is passed over: it is of ``config``, each of its files
    is the file that its metrics name, and the input files are those of its
    manifest."""
    assert_bound(run_dir, config)
    files = read_json(run_dir / "metrics.json")["provenance"]["files"]
    first = read_json(run_dir / "run_manifest.json")
    stale = [
        name for name, digest in files.items()
        if not (run_dir / name).is_file() or sha256(run_dir / name) != digest
    ]  # fmt: skip
    stale += [k for k, v in file_digests(config).items() if first[k] != v]
    if first["response"] is not None:
        folder = Path(first["response"]["folder"])
        stale += [
            name for name, digest in first["response"]["sha256"].items()
            if sha256(folder / name) != digest
        ]  # fmt: skip
    if stale:
        raise ValueError(
            f"{run_dir}: not the files of its metrics.json and its manifest: {stale}"
        )


def selected_validation(state: Mapping[str, Any]) -> dict[str, float]:
    """The validation metrics of the selected check of a fit. The scoring of the
    selected weights gives the same numbers."""
    check = state["best"]["check"]
    chosen = next(e for e in state["history"] if e["check"] == check)
    return {m: chosen[f"val_{m}"] for m in METRICS}


def run(
    config: Mapping[str, Any], run_id: str, device: str, fit_only: bool = False
) -> Path:
    """One run, or the rest of a run that stopped (``resume.pt``). Writes
    ``run_manifest.json`` (the digests of the config, of the inputs as files and as
    loaded and of the weights as built, and the code revision of the first start; a
    run goes on only under the same digests), ``states/initial.pt`` and ``best.pt``
    (the weights that train, as built and as selected), the scores and
    ``metrics.json``. With ``fit_only`` (a fold of the search) the run ends after the
    fit: no ``best.pt``, no score and no test row, and ``metrics.json`` holds the
    fit's record with the validation metrics of the selected check."""
    run_dir = Path(config["output_root"]) / config["task"] / run_id
    if (run_dir / "metrics.json").exists():
        raise FileExistsError(f"{run_dir} is finished; use a new --run-id")
    run_dir.mkdir(parents=True, exist_ok=True)
    bind(run_dir, config)
    started = time.monotonic()
    seed, arm = int(config["seed"]), config["unified"]
    data, base, counts = embedding.load_data(config, torch.device(device))
    log.info("inputs: %s", counts)
    response = None
    if arm["response"] is not None:
        response = unified_response.load(
            Path(config["response_manifest"]), arm["response"], data,
            Path(config["split"]), seed + STREAM * PARTS["response"],
        )  # fmt: skip
        log.info("response targets: %s", response.record)
    torch.manual_seed(seed)
    model = build(config, data, response)
    manifest = jsonable({
        "run_id": run_id,
        "config_sha256": hashlib.sha256(
            json.dumps(jsonable(config), sort_keys=True).encode()
        ).hexdigest(),
        **file_digests(config),
        "data_sha256": data_digest(data),
        "response": None if response is None else response.record,
        "initial_sha256": embedding.weights_digest(
            [p for p in model.parameters() if p.requires_grad]
        ),
    })  # fmt: skip
    path = run_dir / "run_manifest.json"
    if not path.exists():
        write_json(path, manifest | {"git_revision": git_revision()})
    first = read_json(path)
    if {k: v for k, v in first.items() if k != "git_revision"} != manifest:
        raise ValueError(
            f"{run_dir} was started with other inputs ({path}): move it aside"
        )
    initial = run_dir / "states" / "initial.pt"
    if not initial.exists():
        initial.parent.mkdir(exist_ok=True)
        torch.save({"weights": trainable(model), "config": jsonable(config)}, initial)
    data.tracker = Tracker(run_dir, run_id, config)
    pairs = embedding.pair_rows(data, config)

    def start() -> dict[str, Any]:
        # the check of the encoder against the frozen cache, before it trains
        live = None if data.live is None else embedding.live_record(model, data)
        return {"encoder": live, "representation": representation(model, data, config)}

    try:
        state = fit(
            model, data, pairs, config, response, run_dir / "resume.pt", manifest,
            start,
        )  # fmt: skip
        best, scoring = state["best"], time.monotonic()
        if fit_only:
            write_json(run_dir / "metrics.json", jsonable({
                "run_id": run_id, "arm": arm, "fit_only": True,
                "sl": {"val": selected_validation(state)},
                "selection": {k: best[k] for k in ("check", "score", "coefficients")},
                "history": state["history"],
                "parameters": parameter_counts(model),
                "resources": {"seconds": time.monotonic() - started},
            }))  # fmt: skip
            data.tracker.close()
            return run_dir
        torch.save(
            {"weights": best["weights"], "config": jsonable(config),
             "check": best["check"], "coefficients": best["coefficients"]},
            run_dir / "best.pt",
        )  # fmt: skip
        # the selected weights, as the file holds them
        kept = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        restore(model, kept["weights"])
        measured = list(base.gene_effect.index)
        scored = evaluate(model, data, pairs, config, response, run_dir, measured)
    except BaseException:
        data.tracker.close(failed=True)
        raise
    rows, stage_one = data.rows, None
    if "ge" in arm["tasks"]:
        sides = {
            side: sorted(set(rows.loc[rows["split"] == side, "model_id"]))
            for side in ("train", "val", "test")
        }
        labelled = [m for side in sides.values() for m in side if m in measured]
        predicted = embedding.geneeffect_table(model, data, labelled, config)
        predicted.astype("float32").to_parquet(run_dir / "predictions.parquet")
        stage_one = embedding.stage_one_metrics(
            predicted, embedding.compared(data, base.gene_effect), base.definitions,
            sides,
        )  # fmt: skip
    history = state["history"]
    seconds = time.monotonic() - started
    fit_seconds = sum(entry["seconds"] for entry in history)
    gpus = max(1, torch.cuda.device_count()) if data.device.type == "cuda" else 0
    by_task = {
        task: sum(b["updates"].get(task, 0) for e in history for b in e["branches"])
        for task in arm["tasks"]
    }
    metrics = {
        "run_id": run_id,
        "arm": arm,
        "counts": counts,
        **scored,
        "stage_one": stage_one,
        "selection": {k: best[k] for k in ("check", "score", "coefficients")},
        "history": history,
        "initial": {k: state[k] for k in ("encoder", "representation")},
        "updates": {
            "logical": history[-1]["logical_updates"],
            "branch": history[-1]["branch_updates"],
            "by_task": by_task,
            "omitted": {
                task: sum(
                    b["omitted"].get(task, 0) for e in history for b in e["branches"]
                )
                for task in arm["tasks"]
            },
            "validation_passes": sum(len(e["candidates"]) for e in history),
        },
        "parameters": parameter_counts(model),
        "resources": {
            "seconds": seconds,
            "fit_seconds": fit_seconds,
            # the fit over every start of the run, and the scoring
            "gpu_hours": gpus * (fit_seconds + time.monotonic() - scoring) / 3600,
            "peak_memory_gib": embedding.resources(started, device)["peak_memory_gib"],
            "peak_host_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 2**20,
        },
        "provenance": manifest | {
            "git_revision": git_revision(),
            "first_git_revision": first["git_revision"],
            "files": {
                str(path.relative_to(run_dir)): sha256(path)
                for path in run_files(run_dir)
            },
        },
    }  # fmt: skip
    write_json(run_dir / "metrics.json", jsonable(metrics))
    val = metrics["sl"]["val"]
    data.tracker.summary({
        **{f"val_{m}": val[m] for m in METRICS},
        "selected_check": best["check"], "seconds": seconds,
    })  # fmt: skip
    data.tracker.close()
    return run_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, help="in place of the config's seed")
    parser.add_argument(
        "--smoke", type=int, metavar="UPDATES",
        help="a check of the code path, not a result: two checks of this many "
        "updates, written under the task <task>_smoke",
    )  # fmt: skip
    parser.add_argument(
        "--fit-only", action="store_true",
        help="end after the fit, with the validation metrics of the selected check "
        "and no scoring step (a fold of sl-search)",
    )  # fmt: skip
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.smoke is not None:
        config["task"] += "_smoke"
        config["stage_two"] = config["stage_two"] | {
            "steps_per_epoch": args.smoke, "max_epochs": 2,
        }  # fmt: skip
    run_dir = run(config, args.run_id, args.device, args.fit_only)
    print(f"unified SL multitask run: {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
