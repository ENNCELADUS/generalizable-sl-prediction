"""Why an arm of the representation studies ranks SL pairs as it does: its kept states.

Design: ``docs/specs/2026-12-17-representation-arm-diagnostics-design.md`` (local). One
call reads the kept states of one arm and seed (``arms.<arm>.states`` of the config:
``initial``, ``stage_one``, ``frozen``, ``joint``; a state without its file is recorded
as missing and left out). No state trains. The lines are the SL training lines
(``train``) and the validation lines (``val``): no test line is encoded and no test
row is scored. The statistics are those of ``representation_audit``; the basal state
and the layers of the fusion are read with nnsight.

Per state, into ``<output_root>/arm_diagnostics/<ID>/<arm>_seed<N>/``:

- ``parts.csv``: the exact two-way parts (gene, line, interaction) of ``V``, of the
  change of the fusion ``V - u`` and of the GeneEffect readout over every gene with a
  vector, per line set: the variance share and the effective rank of each part; the
  share of the squared norm of ``V`` that is ``V - u``; the effective rank of the
  basal state.
- ``pairs.csv``: the cosine of ``V_A`` and ``V_B`` on a fixed draw of SL rows of each
  line: its AUROC for the label, mean over the lines.
- ``between.csv``: between two states that follow each other (the frozen state has the
  ``V`` of stage one): ``representation_audit.state_change`` of a sample of genes, the
  overlap of the principal subspaces (``subspace_overlap``), and the rank agreement of
  the pair cosines.
- ``fusion.csv``: FiLM: the scale and the shift; the multiplicative fusion: the
  operator ``W_out diag(W_h h) W_g`` of each line (``fusion_records``).
- ``rows.parquet``: the benchmark's rows of the model (no score), for the report.
- For a state with a trained pair head (``frozen``, ``joint``): ``gradients.csv``, the
  SL and GeneEffect gradients of each shared module on the steps of the whole-model
  phase (``task_gradients``); ``gradients_at_v.csv``, the two gradients at ``V``
  (``gradients_at_v``); ``ablations.csv``, the validation SL metrics with a layer of
  the fusion set to zero (``ablations``).

``python -m src.experiments.sl.arm_diagnostics CONFIG --run-id ID --arm ARM --seed N``
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from nnsight import NNsight
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch import Tensor

from src.data.cm_mis import make_cm_mis_loader
from src.data.io import write_json, write_parquet
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import git_revision
from src.experiments.sl import representation_audit as audit
from src.experiments.sl.benchmark_baselines import (
    HEADLINE,
    LIST_KEYS,
    MEAN_OF_FOUR,
    METRICS,
)
from src.experiments.sl.conditional import training_rows
from src.experiments.sl.embedding import (
    Data,
    PairRows,
    build_model,
    cm_mis_loss,
    dependency_loss,
    line_tokens,
    load_data,
    pair_rows,
    pair_scores,
    part_generator,
    scoring,
    sl_metrics,
    weights_digest,
)
from src.experiments.sl.embedding import load_config as load_model_config
from src.model.sl_embedding import GeneLineModel

log = logging.getLogger(__name__)

STATES = ("initial", "stage_one", "frozen", "joint")
#: the states with a trained pair head
HEADED = ("frozen", "joint")
#: the layers of each fusion, in the order in which a forward runs them
LAYERS = {"adapter": ("adapter",), "film": ("scale", "shift"),
          "multiplicative": ("gene", "state", "out")}  # fmt: skip
#: the layers whose output ``ablations`` sets to zero (the last: every one of them)
ABLATED = {"adapter": ("adapter",), "film": ("scale", "shift"),
           "multiplicative": ("out",)}  # fmt: skip
#: the percentiles of the entries of the FiLM scale and shift
QUANTILES = (1, 5, 25, 50, 75, 95, 99)
#: a generator part that no part of a training uses (``embedding.part_generator``)
GRADIENT_PART = 101
SEED = audit.SEED
CONFIG_KEYS = {
    "output_root", "runs", "seeds", "arms", "reference", "sample_genes",
    "rows_per_line", "gradient_steps", "gradient_rows_per_line", "subspace_ranks",
    "bootstrap", "split",
}  # fmt: skip


def load_config(path: Path) -> dict[str, Any]:
    config = read_yaml(path)
    require_keys(config, CONFIG_KEYS, "config")
    for name, arm in config["arms"].items():
        require_keys(
            {k: v for k, v in arm.items() if k != "frozen_scores"},
            {"label", "config", "scores", "states", "parent"}, name,
        )  # fmt: skip
        unknown = sorted(set(arm["states"]) - set(STATES))
        if unknown:
            raise ValueError(f"arms.{name}.states: not states: {unknown}")
    return config


def subspace_overlap(first: Tensor, second: Tensor, rank: int) -> float:
    """The mean squared cosine of the principal angles between the top ``rank``
    principal subspaces of two matrices with the same columns: 1 for one subspace,
    ``rank / width`` for two random ones."""

    def top(x: Tensor) -> Tensor:
        x = x.double() - x.double().mean(dim=0)
        return torch.linalg.eigh(x.T @ x)[1][:, -rank:]

    return float((top(first).T @ top(second)).square().sum() / rank)


def energy_inside(rows: Tensor, basis: Tensor) -> float:
    """The share of the squared norm of ``rows`` inside the span of the orthonormal
    columns of ``basis``."""
    rows = rows.double()
    return float((rows @ basis.double()).square().sum() / rows.square().sum())


def line_sets(data: Data) -> dict[str, list[int]]:
    """The lines that are encoded: the SL training lines and the validation lines."""
    rows = data.rows
    sets = {
        "train": data.training_lines.tolist(),
        "val": sorted(set(rows.loc[rows["split"] == "val", "line"].tolist())),
    }
    test = set(rows.loc[rows["split"] == "test", "line"].tolist())
    held = test & {line for lines in sets.values() for line in lines}
    if held:
        raise ValueError(f"test lines among the encoded lines: {sorted(held)}")
    return sets


def row_draw(
    data: Data, sets: Mapping[str, Sequence[int]], per_line: int
) -> dict[int, np.ndarray]:
    """Per line, a fixed draw of at most ``per_line`` row positions with both gene
    vectors: the training rows of a training line (``training_rows``), the rows of
    the genetic screens of a validation line."""
    rows = data.rows
    known = rows["a"].between(0, len(data.genes) - 1).to_numpy() & (
        rows["b"].to_numpy() >= 0
    )
    keep = known & (
        training_rows(rows)
        | ((rows["split"] == "val") & (rows["condition"] == HEADLINE)).to_numpy()
    )
    line_of = rows["line"].to_numpy()
    rng = np.random.default_rng(SEED)
    out = {}
    for line in (line for lines in sets.values() for line in lines):
        mine = np.flatnonzero(keep & (line_of == line))
        out[line] = np.sort(rng.choice(mine, min(per_line, len(mine)), replace=False))
    return out


def restore_cells(model: GeneLineModel, data: Data, state: str, lines: Sequence[int]):
    """The rows of ``Data.cells`` that ``state`` reads: of the frozen cache, or for
    the joint state the rows of ``lines`` from its encoder."""
    if data.live is None:
        return
    data.cells.copy_(data.live.cache)
    if state == "joint":
        data.live.refresh(model.encoder, data, list(lines))


class Moments:
    """The sums of a table of vectors (lines x genes x width) that ``audit.two_way``
    reads, one line at a time."""

    def __init__(self) -> None:
        self.gene, self.second, self.lines = 0.0, 0.0, []

    def add(self, x: Tensor) -> None:
        x = x.double()
        self.gene = self.gene + x
        self.second = self.second + x.T @ x
        self.lines.append(x.mean(dim=0))

    def records(self) -> list[dict[str, Any]]:
        """Per part: its share of the variance and the spectrum of its covariance; a
        part below ``audit.EMPTY`` of the whole is zero."""
        count, genes = len(self.lines), len(self.gene)
        parts = audit.two_way(
            self.gene / count, torch.stack(self.lines), self.second / (count * genes)
        )
        total, out = float(parts["all"].trace()), []
        for name, covariance in parts.items():
            own = float(covariance.trace())
            if own <= audit.EMPTY * total:
                covariance, own = torch.zeros_like(covariance), 0.0
            values = torch.linalg.eigvalsh(covariance).clamp_min(0).cpu().numpy()
            out.append({"part": name, "variance_share": own / total if total else 0.0,
                        **audit.spectrum_stats(values)})  # fmt: skip
        return out

    @property
    def square(self) -> float:
        return float(self.second.trace())


@scoring
def read_lines(
    model: GeneLineModel, data: Data, config: Mapping[str, Any], lines: Sequence[int],
    sample_genes: Tensor, draw: Mapping[int, np.ndarray],
) -> dict[str, Any]:  # fmt: skip
    """One pass over ``lines``, every gene with a vector: the ``Moments`` of ``V`` and
    of ``V - u``, the GeneEffect readout (lines x genes), ``V`` of ``sample_genes``
    (lines x genes x width) and the cosine of ``V_A`` and ``V_B`` of the drawn rows."""
    u = model.gene_vectors()[:-1]
    known = u.ne(0).any(dim=-1)
    chunk = int(config["eval"]["genes_per_chunk"])
    a, b = (torch.tensor(data.rows[k].to_numpy(), device=u.device) for k in "ab")
    whole, change, readout, sample, cosine = Moments(), Moments(), [], [], {}
    for line in lines:
        tokens = line_tokens(model, data, torch.tensor([line]), None, None)
        gene, v, z = [], [], []
        for part in torch.arange(len(u), device=u.device).split(chunk):
            g, x = model.read(u[part], tokens, tokens.of(part))
            gene.append(g.expand_as(x)[0])
            v.append(x[0])
            z.append(model.readout(g, x)[0, :, -1])
        gene, v = torch.cat(gene), torch.cat(v)
        whole.add(v[known])
        change.add((v - gene)[known])
        readout.append(torch.cat(z)[known].float().cpu().numpy())
        sample.append(v[sample_genes].float().cpu())
        at = torch.from_numpy(draw[line]).to(u.device)
        cosine[line] = torch.cosine_similarity(v[a[at]], v[b[at]], dim=1).cpu().numpy()
    return {"V": whole, "change": change, "readout": np.stack(readout),
            "sample": torch.stack(sample), "cosine": cosine}  # fmt: skip


def part_records(read: Mapping[str, Any], h: np.ndarray) -> list[dict[str, Any]]:
    """The rows of ``parts.csv`` of one state and line set."""
    out = [{"quantity": "V", **r} for r in read["V"].records()]
    out += [{"quantity": "V - u", **r} for r in read["change"].records()]
    shares, _ = audit.scalar_parts(read["readout"].astype(np.float64))
    out += [{"quantity": "GeneEffect readout", "part": k, "variance_share": v}
            for k, v in shares.items()]  # fmt: skip
    state = torch.from_numpy(h).double()
    state = state - state.mean(dim=0)
    spectrum = torch.linalg.eigvalsh(state.T @ state / len(state)).clamp_min(0)
    out.append({"quantity": "basal state h", "part": "line",
                **audit.spectrum_stats(spectrum.numpy())})  # fmt: skip
    share = read["change"].square / read["V"].square
    out.append({"quantity": "V - u", "part": "share of the squared norm of V",
                "variance_share": share})  # fmt: skip
    return out


def pair_record(
    data: Data, read: Mapping[str, Any], draw: Mapping[int, np.ndarray]
) -> dict[str, Any]:
    """The AUROC of the cosine of ``V_A`` and ``V_B`` for the label on the drawn rows
    of each line with both classes, mean over the lines."""
    label = data.rows["label"].to_numpy()
    values = [
        roc_auc_score(label[draw[line]], cosine)
        for line, cosine in read["cosine"].items()
        if len(set(label[draw[line]].tolist())) == 2
    ]
    return {"scored_lines": len(values), "cosine_auroc": float(np.mean(values)),
            "rows": int(sum(len(c) for c in read["cosine"].values()))}  # fmt: skip


def between_records(
    first: Mapping[str, Any], second: Mapping[str, Any], ranks: Sequence[int],
    device: str,
) -> list[dict[str, Any]]:  # fmt: skip
    """How ``V`` of the sample differs between two states of one line set."""
    a, b = first["sample"].to(device), second["sample"].to(device)
    out = audit.state_change(a, b)
    flat = (a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1]))
    gene = (a.mean(dim=0), b.mean(dim=0))
    for rank in ranks:
        if rank >= a.shape[-1]:
            continue
        out.append({"metric": f"subspace_overlap_top{rank}",
                    "value": subspace_overlap(*flat, rank)})  # fmt: skip
        out.append({"metric": f"gene_part_subspace_overlap_top{rank}",
                    "value": subspace_overlap(*gene, rank)})  # fmt: skip
    out.append({"metric": "gene_part_cka", "value": audit.linear_cka(
        *(x.double() - x.double().mean(dim=0) for x in gene))})  # fmt: skip
    one = np.concatenate(list(first["cosine"].values()))
    two = np.concatenate(list(second["cosine"].values()))
    out.append({"metric": "pair_cosine_spearman",
                "value": float(spearmanr(one, two).statistic)})  # fmt: skip
    return out


# ----------------------------------------------------------------------- fusion


def fusion_taps(
    model: GeneLineModel, data: Data, lines: Sequence[int], genes: Tensor
) -> dict[str, Tensor]:
    """The basal state that the fusion reads and the output of each layer of the
    fusion (``LAYERS``), of ``genes`` in ``lines`` (lines x genes x width)."""
    traced = NNsight(audit.Read(model, data))
    at = torch.tensor(lines)
    modules = {"h": traced.model.state_norm} | {
        name: getattr(traced.model.fusion, name)
        for name in LAYERS.get(model.fusion_form, ())
    }
    out = {}
    with torch.no_grad():
        for name, module in modules.items():  # one trace for each: one value of it
            with traced.trace(genes, at):
                value = (module.input if name == "h" else module.output).save()
            out[name] = value.float().expand(len(lines), len(genes), -1)
    return out


def spread(rows: Tensor, centre: Tensor) -> dict[str, float]:
    """Of the vector of each line (lines x width) against ``centre`` (the mean of the
    training lines): the share of the squared norm that is off the centre, the mean
    distance from the centre over the centre's norm, and the effective rank over
    the lines."""
    rows, centre = rows.double(), centre.double()
    off = rows - centre
    own = rows - rows.mean(dim=0)
    values = torch.linalg.eigvalsh(own.T @ own).clamp_min(0).cpu().numpy()
    return {
        "line_share": float(off.square().sum() / rows.square().sum()),
        "distance_from_training_mean": float(
            off.norm(dim=-1).mean() / centre.norm().clamp_min(1e-30)
        ),
        "effective_rank": audit.spectrum_stats(values)["effective_rank"],
    }


@torch.no_grad()
def fusion_records(
    model: GeneLineModel, taps: Mapping[str, Tensor], u: Tensor,
    centre: Mapping[str, Tensor],
) -> list[dict[str, Any]]:  # fmt: skip
    """The rows of ``fusion.csv`` of one state and line set. ``taps``: ``fusion_taps``;
    ``u``: the gene vectors of its genes; ``centre``: the mean over the training
    lines of each tap's line vector (its mean over the genes). FiLM: the entries of
    the scale ``s`` and of the shift ``t`` (``V = (1 + s) u + t``), the share of
    entries with ``1 + s < 0``, ``|s u| / |u|`` and ``|t| / |u|``, and ``spread``
    of each. The multiplicative fusion: of the operator ``W_out diag(W_h h) W_g``
    of each line, the operator norm, the Frobenius norm and the effective rank of
    its singular values (mean and spread over the lines), and ``spread`` of the
    operators. Every fusion: ``spread`` of the basal state and the share of its
    squared norm that changes with the gene."""
    out: list[dict[str, Any]] = []

    def put(quantity: str, values: Mapping[str, float]) -> None:
        out.extend({"quantity": quantity, "metric": k, "value": float(v)}
                   for k, v in values.items())  # fmt: skip

    h = taps["h"]
    by_gene = (h - h.mean(dim=1, keepdim=True)).square().sum() / h.square().sum()
    put("basal state h", spread(h.mean(dim=1), centre["h"]) | {
        "gene_share": by_gene, "norm": h.norm(dim=-1).mean()})  # fmt: skip
    size = u.norm(dim=-1).mean()
    if model.fusion_form == "film":
        scale, shift = taps["scale"], taps["shift"]
        for name, x in (("scale", scale), ("shift", shift)):
            flat = x.flatten().double()
            quantiles = torch.quantile(
                flat[:: max(1, len(flat) // 1_000_000)],
                torch.tensor(QUANTILES, dtype=torch.float64, device=flat.device) / 100,
            )  # fmt: skip
            put(f"FiLM {name}", spread(x.mean(dim=1), centre[name]) | {
                "mean": flat.mean(), "sd": flat.std(),
                **{f"q{q:02d}": v for q, v in zip(QUANTILES, quantiles)},
            })  # fmt: skip
        put("FiLM scale", {
            "sign_flip_share": (scale < -1).double().mean(),
            "term_over_u": (scale * u).norm(dim=-1).mean() / size,
        })  # fmt: skip
        put("FiLM shift", {"term_over_u": shift.norm(dim=-1).mean() / size})
    if model.fusion_form == "multiplicative":
        f = model.fusion
        gate = taps["state"].mean(dim=1).double()  # lines x channels: W_h h
        left, right = f["out"].weight.double(), f["gene"].weight.double()
        operators = torch.einsum("ok,lk,ki->loi", left, gate, right)
        singular = torch.linalg.svdvals(operators)
        ranks = [audit.spectrum_stats(s.square().cpu().numpy())["effective_rank"]
                 for s in singular]  # fmt: skip
        mean = torch.einsum("ok,k,ki->oi", left, centre["state"].double(), right)
        off = operators - mean
        put("multiplicative operator", {
            "operator_norm_mean": singular[:, 0].mean(),
            "operator_norm_sd": singular[:, 0].std(),
            "operator_norm_max": singular[:, 0].max(),
            "frobenius_norm_mean": singular.square().sum(dim=1).sqrt().mean(),
            "effective_rank_mean": np.mean(ranks), "effective_rank_sd": np.std(ranks),
            "top_singular_share": (
                singular[:, 0].square() / singular.square().sum(dim=1)
            ).mean(),
            "line_share": off.square().sum() / operators.square().sum(),
            "distance_from_training_mean": (
                off.flatten(1).norm(dim=1).mean() / mean.norm()
            ),
            "term_over_u": taps["out"].norm(dim=-1).mean() / size,
        })  # fmt: skip
    if model.fusion_form == "adapter":
        put("adapter", {"term_over_u": taps["adapter"].norm(dim=-1).mean() / size})
    return out


def ablations(
    model: GeneLineModel, data: Data, pairs: PairRows, config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The validation SL metrics of the model as it is (``none``) and with the output
    of each layer of ``ABLATED`` set to zero in every call of the fusion (a forward
    hook: the pair head calls the fusion more than once in a forward, so the layer
    is not one value of a trace), with the mean over the validation lines of the rank
    correlation of the row scores with those of the model as it is."""
    val = np.flatnonzero((data.rows["split"] == "val").to_numpy())
    rows, top_k = data.rows.iloc[val], int(config["top_k"])
    line = rows["line"].to_numpy()
    layers = ABLATED.get(model.fusion_form, ())
    groups = [(), *((name,) for name in layers), *([layers] if len(layers) > 1 else [])]
    out, base = [], None
    for group in groups:
        hooks = [
            model.fusion[name].register_forward_hook(
                lambda module, inputs, output: torch.zeros_like(output)
            )
            for name in group
        ]
        try:
            scores = pair_scores(model, data, pairs, val, config)
        finally:
            for hook in hooks:
                hook.remove()
        base = scores if base is None else base
        held = sl_metrics(rows, scores, top_k)["val"]
        agreement = [
            spearmanr(base[line == c], scores[line == c]).statistic
            for c in np.unique(line)
        ]
        out.append({
            "zero": " and ".join(group) or "none",
            **{m: held[m] for m in METRICS},
            MEAN_OF_FOUR: float(np.mean([held[m] for m in METRICS])),
            "rank_agreement": float(np.nanmean(agreement)),
        })  # fmt: skip
    return out


# -------------------------------------------------------------------- gradients


def group_of(name: str) -> str:
    """The module of a parameter: its first name; a layer of the fusion apart."""
    parts = name.split(".")
    return ".".join(parts[:2]) if parts[0] == "fusion" else parts[0]


def task_gradients(
    model: GeneLineModel, data: Data, pairs: PairRows, config: Mapping[str, Any],
    steps: int,
) -> list[dict[str, Any]]:  # fmt: skip
    """The gradients of the SL loss and of the GeneEffect loss (weight 1) on ``steps``
    steps of the whole-model phase, drawn as ``embedding.fit_pairs`` draws them (one
    CM-MIS batch, then a block of fit lines by genes; the encoder's rows with
    gradient) from a generator of this function: the same steps for every model
    of a seed. Per module with both gradients (``group_of``; ``all shared``: every
    one of them): the mean over the steps of the cosine of the two gradients, the
    share of steps with a negative cosine, the cosine of the two mean gradients, the
    mean norm of each and the ratio of the GeneEffect norm to the SL norm."""
    one = config["stage_one"]
    generator = part_generator(int(config["seed"]), GRADIENT_PART)
    for parameter in model.backbone():
        parameter.requires_grad_(True)
    if model.encoder is not None:
        trained = {id(p) for p in model.encoder.trained}
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(id(parameter) in trained)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    parameters = [p for _, p in named]
    loader = make_cm_mis_loader(
        pairs.cm_mis, seed=int(torch.randint(2**62, (), generator=generator))
    )
    batches = (batch for _ in itertools.count() for batch in loader)
    records: list[dict[str, Any]] = []
    sums: dict[str, list[Tensor]] = {}
    if data.live is not None:
        data.live.active = True
    try:
        for step in range(steps):
            batch = next(batches)
            slot = cm_mis_loss(model, data, pairs, config, generator, batch)
            weight = batch.mis_weights.to(slot.device, slot.dtype) / len(slot)
            sl = (weight * slot).sum()
            genes = torch.randperm(len(data.genes), generator=generator)
            lines = torch.randperm(len(data.fit), generator=generator)
            genes = genes[: one["genes_per_step"]].to(data.device)
            lines = data.fit[lines[: one["lines_per_step"]].to(data.device)]
            ge = dependency_loss(model, data, genes, lines, config, generator)
            of_sl = torch.autograd.grad(sl, parameters, allow_unused=True)
            of_ge = torch.autograd.grad(ge, parameters, allow_unused=True)
            both: dict[str, list[tuple[Tensor, Tensor]]] = {}
            for (name, _), a, b in zip(named, of_sl, of_ge):
                if a is not None and b is not None:
                    pair = (a.flatten().double(), b.flatten().double())
                    both.setdefault(group_of(name), []).append(pair)
                    both.setdefault("all shared", []).append(pair)
            for group, parts in both.items():
                a, b = (torch.cat(side) for side in zip(*parts))
                if not (a.any() and b.any()):
                    continue
                records.append({
                    "group": group, "step": step, "parameters": len(a),
                    "cosine": float(torch.cosine_similarity(a, b, dim=0)),
                    "norm_sl": float(a.norm()), "norm_geneeffect": float(b.norm()),
                })  # fmt: skip
                total = sums.setdefault(group, [torch.zeros_like(a)] * 2)
                sums[group] = [total[0] + a, total[1] + b]
    finally:
        if data.live is not None:
            data.live.active = False
        model.zero_grad(set_to_none=True)
    table = pd.DataFrame(records)
    out = []
    for group, part in table.groupby("group", sort=False):
        a, b = sums[group]
        out.append({
            "group": group, "parameters": int(part["parameters"].iloc[0]),
            "steps": len(part), "cosine": float(part["cosine"].mean()),
            "cosine_sd": float(part["cosine"].std()),
            "negative_share": float((part["cosine"] < 0).mean()),
            "cosine_of_means": float(torch.cosine_similarity(a, b, dim=0)),
            "norm_sl": float(part["norm_sl"].mean()),
            "norm_geneeffect": float(part["norm_geneeffect"].mean()),
            "norm_ratio": float(
                part["norm_geneeffect"].mean() / part["norm_sl"].mean()
            ),
        })  # fmt: skip
    return out


def gradients_at_v(
    model: GeneLineModel, data: Data, config: Mapping[str, Any], sample: Tensor,
    u: Tensor, per_line: int,
) -> list[dict[str, Any]]:  # fmt: skip
    """At ``V``: the gradient of the GeneEffect readout (``sample``, lines x genes x
    width, of the training lines; ``u``: the gene vectors of its genes) and the
    gradient of the SL score (``audit.sl_score_gradient_rows``). Of each:
    ``audit.direction_stats``; and the share of the squared SL gradient inside the
    span of the directions that hold 90% of the squared GeneEffect gradient
    (``sl_inside_geneeffect``; ``chance``: that number of directions over the
    width), and of the GeneEffect gradient inside that span of the SL gradient."""
    v = sample.to(data.device).clone().requires_grad_(True)
    model.readout(u.expand_as(v), v)[..., -1].sum().backward()
    of_ge = v.grad.reshape(-1, v.shape[-1]).double()
    model.zero_grad(set_to_none=True)
    of_sl, _ = audit.sl_score_gradient_rows(model, data, config, per_line)
    out = []
    stats = {"GeneEffect readout": audit.direction_stats(of_ge),
             "SL score": audit.direction_stats(of_sl)}  # fmt: skip
    for loss, values in stats.items():
        out += [{"loss": loss, "metric": k, "value": v} for k, v in values.items()]

    def span(rows: Tensor) -> Tensor:
        count = int(audit.direction_stats(rows)["dims_for_90"])
        return torch.linalg.eigh(rows.T @ rows)[1][:, -count:]

    for name, rows, other in (("sl_inside_geneeffect", of_sl, of_ge),
                              ("geneeffect_inside_sl", of_ge, of_sl)):  # fmt: skip
        basis = span(other)
        out.append({"loss": "both", "metric": name,
                    "value": energy_inside(rows, basis)})  # fmt: skip
        out.append({"loss": "both", "metric": f"{name}_chance",
                    "value": basis.shape[1] / basis.shape[0]})  # fmt: skip
    return out


# -------------------------------------------------------------------------- run


def run(
    config: Mapping[str, Any], run_id: str, arm: str, seed: int, device: str
) -> Path:
    out = Path(config["output_root"]) / "arm_diagnostics" / run_id / f"{arm}_seed{seed}"
    if (out / "record.json").exists():
        raise FileExistsError(f"{out} is finished; use a new --run-id")
    spec = config["arms"][arm]
    paths = {
        state: Path(config["runs"]) / spec["states"][state].format(seed=seed)
        for state in STATES
        if state in spec["states"]
    }
    # best.pt of a run that chose its frozen phase is the frozen state: the state
    # after the whole-model phase is then the kept whole_model.pt
    record = paths["joint"].with_name("metrics.json") if "joint" in paths else None
    if record is not None and record.exists():
        if json.loads(record.read_text(encoding="utf-8"))["chosen_phase"] == 0:
            paths["joint"] = paths["joint"].parent / "states" / "whole_model.pt"
    missing = sorted(state for state, path in paths.items() if not path.exists())
    model_config = load_model_config(Path(spec["config"])) | {"seed": seed}
    torch.manual_seed(seed)
    data, _, _ = load_data(model_config, torch.device(device))
    model = build_model(model_config, data)
    pairs = pair_rows(data, model_config)
    sets = line_sets(data)
    every = [line for lines in sets.values() for line in lines]
    draw = row_draw(data, sets, int(config["rows_per_line"]))
    rng = np.random.default_rng(SEED)
    count = len(data.genes)
    sample_genes = torch.tensor(
        np.sort(rng.choice(count, min(int(config["sample_genes"]), count), False)),
        device=data.device,
    )  # fmt: skip
    tables: dict[str, list[dict[str, Any]]] = {
        k: [] for k in ("parts", "pairs", "between", "fusion", "gradients",
                        "gradients_at_v", "ablations")
    }  # fmt: skip
    reads: dict[str, dict[str, Any]] = {}
    digests = {}
    for state in (s for s in STATES if s in paths and s not in missing):
        kept = torch.load(paths[state], map_location=device)
        model.load_state_dict(kept["weights"])
        digests[state] = weights_digest(model.backbone())
        restore_cells(model, data, state, every)
        key = {"state": state}
        if state == "frozen":
            # the frozen phase trains the pair head alone: V is that of stage one
            if digests.get("stage_one", digests[state]) != digests[state]:
                raise ValueError("the frozen state has another backbone than stage one")
        else:
            now = {}
            u = model.gene_vectors()[sample_genes].detach()
            centre: dict[str, Tensor] = {}
            for name, lines in sets.items():
                now[name] = read_lines(
                    model, data, model_config, lines, sample_genes, draw
                )
                taps = fusion_taps(model, data, lines, sample_genes[:64])
                centre = centre or {k: x.mean(dim=(0, 1)) for k, x in taps.items()}
                where = key | {"lines": name}
                h = taps["h"].mean(dim=1).cpu().numpy()
                tables["parts"] += [where | r for r in part_records(now[name], h)]
                tables["pairs"].append(where | pair_record(data, now[name], draw))
                tables["fusion"] += [
                    where | r for r in fusion_records(model, taps, u[:64], centre)
                ]
                if reads:
                    before = next(reversed(reads))
                    tables["between"] += [
                        {"from": before, "to": state, "lines": name} | r
                        for r in between_records(
                            reads[before][name], now[name],
                            config["subspace_ranks"], device,
                        )
                    ]  # fmt: skip
            reads[state] = now
        if state in HEADED:
            tables["ablations"] += [
                key | r for r in ablations(model, data, pairs, model_config)
            ]
            tables["gradients"] += [
                key | r for r in task_gradients(
                    model, data, pairs, model_config, int(config["gradient_steps"])
                )
            ]  # fmt: skip
            source = reads.get(state) or reads["stage_one"]
            tables["gradients_at_v"] += [
                key | r for r in gradients_at_v(
                    model, data, model_config, source["train"]["sample"][:, :256],
                    model.gene_vectors()[sample_genes[:256]].detach(),
                    int(config["gradient_rows_per_line"]),
                )
            ]  # fmt: skip
        log.info("%s: done", state)
    out.mkdir(parents=True, exist_ok=True)
    # the benchmark's rows (no score): what the report joins the runs' score files to
    write_parquet(
        out / "rows.parquet",
        data.rows[[*LIST_KEYS, "gene_a", "gene_b", "label"]].reset_index(drop=True),
    )
    for name, records in tables.items():
        pd.DataFrame(records).to_csv(out / f"{name}.csv", index=False)
    write_json(out / "record.json", {
        "arm": arm, "seed": seed, "git": git_revision(),
        "states": {s: str(p) for s, p in paths.items() if s not in missing},
        "missing": {s: str(paths[s]) for s in missing},
        "backbone_digests": digests,
        "lines": {name: len(lines) for name, lines in sets.items()},
        "fusion": model.fusion_form, "readout": model.readout_form,
    })  # fmt: skip
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config)
    if args.arm not in config["arms"]:
        parser.error(f"--arm: one of {sorted(config['arms'])}")
    out = run(config, args.run_id, args.arm, args.seed, args.device)
    print(f"arm diagnostics: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
