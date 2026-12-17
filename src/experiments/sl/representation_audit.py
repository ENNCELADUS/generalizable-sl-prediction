"""What the contextual gene representation ``V(g, c)`` of an SL embedding model holds.

Design: ``docs/specs/2026-12-16-v-representation-audit-design.md`` (local). The model
has ``V = u + adapter([u, h])``: ``u`` the gene vector, ``h`` the basal state of the
line; GeneEffect is the sum of the coordinates of ``V``. Three states of one seed are
read: ``start`` (the model as built), ``stage_one`` (``stage_one_vectors``) and
``stage_two`` (the ``best.pt`` of the full run, with the cells of every line written
again from its encoder). No state trains, and no validation or test line is encoded.

Steps (``--steps``), each from the files of the steps before it:

- ``extract``: ``lines.csv`` (the GeneEffect fit lines, stage one's early-stop lines,
  the SL training lines and the lines of the eligible Perturb-seq strata),
  ``targets.npy``, ``rows.parquet`` (the SL training rows) and, per state under
  ``states/<state>/``, ``vectors.npy`` (lines x genes x width, float32), ``u.npy``,
  ``u0.npy`` (the gene encoder's output), ``h.npy`` and ``gradients.csv``. The basal
  state and the gradients are read with nnsight: the gradient of the GeneEffect loss
  at ``V``, at the adapter's output, at ``h`` and at the gene encoder's output on
  blocks of stage one's recipe, and for ``stage_two`` the gradient of the SL score at
  ``V`` on training rows.
- ``geometry``: the covariance of ``V`` over the stage-one lines and its exact
  two-way parts (gene, line, interaction), their spectra, the share of each in the
  sum direction, the coordinates, the cosines, and the change between states.
- ``geneeffect``: ridge and MLP readers of GeneEffect on frozen inputs, fit on the
  fit genes and fit lines, scored on held genes and on the early-stop lines; and per
  gene a ridge over the fit lines from the basal state ``h``.
- ``responses``: ridge and MLP readers of measured Perturb-seq response PCs, five
  gene folds.
- ``sl``: the reader of the Perturb-seq probe on every two-class genetic screen of
  the SL training lines, with held pairs and held genes (one task per state and line;
  ``--shard I/N`` splits the tasks) and held lines (also with an MLP reader).
- ``report``: ``audit.md``, the summary tables and the figures.

``python -m src.experiments.sl.representation_audit CONFIG --run-id ID
[--steps ...] [--shard I/N] [--device cuda]`` writes
``<output_root>/representation_audit/<ID>/``.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from nnsight import NNsight
from torch import Tensor, nn
from torch.nn import functional as F

from src.data.io import (
    jsonable,
    read_json,
    write_json,
    write_npy,
    write_npz,
    write_parquet,
)
from src.eval.metrics import line_mean_interval
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import git_revision, shard
from src.experiments.sl import perturbseq_probe as probe
from src.experiments.sl.benchmark_baselines import LIST_KEYS, MEAN_OF_FOUR, METRICS
from src.experiments.sl.conditional import training_rows
from src.experiments.sl.embedding import (
    Data,
    build_model,
    line_features,
    line_tokens,
    load_data,
    one_line,
    pair_rows,
    row_scores,
    stop_loss,
    weights_digest,
)
from src.experiments.sl.embedding import load_config as load_model_config
from src.experiments.sl.perturbseq_response import load_groups, principal_components
from src.experiments.sl.stage_one_vectors import gene_vectors
from src.model.sl_embedding import GeneLineModel
from src.training.stage_one_trainer import masked_mse

log = logging.getLogger(__name__)

STATES = ("start", "stage_one", "stage_two")
#: the states whose ``V`` has not read an SL label: the SL probes fit on them alone
UNLABELLED = ("start", "stage_one")
STEPS = ("extract", "geometry", "geneeffect", "responses", "sl", "report")
PARTS = ("all", "gene", "line", "interaction")
SEED, FOLDS, STATIC_RANK = probe.SEED, probe.FOLDS, probe.STATIC_RANK
#: a coordinate is dead below this share of the mean coordinate variance
DEAD = 1e-6
#: a part of a covariance is empty below this share of the whole
EMPTY = 1e-9
PENALTIES = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
#: the inputs of a reader: ``V``, the scalar readout, ``V`` less its mean coordinate,
#: the gene vector, the static sources, ``V - u``, and two controls
INPUTS = ("V", "sum", "orthogonal", "u", "static", "context", "V_other_line",
          "V_other_gene")  # fmt: skip
CONFIG_KEYS = {
    "model_config", "stage_one", "stage_two", "strata", "responses", "depmap_model",
    "line_identities", "output_root", "sample_genes", "gradient_blocks",
    "sl_rows_per_line", "variable_genes", "mlp", "response", "held_lines",
    "bootstrap",
}  # fmt: skip


def load_config(path: Path) -> dict[str, Any]:
    config = read_yaml(path)
    require_keys(config, CONFIG_KEYS, "config")
    require_keys(
        config["mlp"],
        {"hidden", "steps", "lines_per_step", "genes_per_step", "learning_rate"},
        "mlp",
    )
    require_keys(config["response"], {"rank", "min_targets", "mlp_steps"}, "response")
    require_keys(
        config["held_lines"],
        {"fit_rows_per_line", "mlp_steps", "mlp_rows_per_step"},
        "held_lines",
    )
    require_keys(config["bootstrap"], {"repeats", "seed"}, "bootstrap")
    return config


# ------------------------------------------------------------------- statistics


def spectrum_stats(eigenvalues: np.ndarray) -> dict[str, float]:
    """Of the eigenvalues of a covariance: the effective rank (the exponential of
    the entropy of their shares), the participation ratio, the share of the largest
    and the number that holds 90% of the total."""
    values = np.clip(np.asarray(eigenvalues, dtype=np.float64), 0.0, None)
    if values.sum() <= 0:
        return {"effective_rank": math.nan, "participation_ratio": math.nan,
                "top_share": math.nan, "dims_for_90": math.nan}  # fmt: skip
    share = np.sort(values / values.sum())[::-1]
    some = share[share > 0]
    return {
        "effective_rank": float(np.exp(-(some * np.log(some)).sum())),
        "participation_ratio": float(1.0 / np.square(share).sum()),
        "top_share": float(share[0]),
        "dims_for_90": float(np.searchsorted(np.cumsum(share), 0.9) + 1),
    }


def sum_share(second: Tensor) -> float:
    """The share of a second-moment matrix that is in the sum direction."""
    trace = float(second.trace())
    return float(second.sum()) / len(second) / trace if trace > 0 else math.nan


def direction_stats(rows: Tensor) -> dict[str, float]:
    """``sum_share`` and ``spectrum_stats`` of the rows of a matrix (not centred)."""
    rows = rows.reshape(-1, rows.shape[-1]).double()
    second = rows.T @ rows
    values = torch.linalg.eigvalsh(second).cpu().numpy()
    return {"sum_share": sum_share(second), **spectrum_stats(values)}


def two_way(gene_mean: Tensor, line_mean: Tensor, second: Tensor) -> dict[str, Tensor]:
    """The covariance of a full genes-by-lines table of vectors and its exact parts:
    of the gene means, of the line means and of the interaction. ``second``: the
    mean of ``v v^T`` over the table."""
    mean = gene_mean.mean(dim=0)

    def covariance(x: Tensor) -> Tensor:
        x = x - mean
        return x.T @ x / len(x)

    total = second - torch.outer(mean, mean)
    gene, line = covariance(gene_mean), covariance(line_mean)
    return {
        "all": total,
        "gene": gene,
        "line": line,
        "interaction": total - gene - line,
    }


def scalar_parts(table: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """The gene, line and interaction shares of the variance of a full lines-by-genes
    table, and its interaction part."""
    table = table - table.mean()
    gene = table.mean(axis=0, keepdims=True)
    line = table.mean(axis=1, keepdims=True)
    rest = table - gene - line
    total = np.square(table).mean()
    shares = {
        "gene": float(np.square(gene).mean() / total),
        "line": float(np.square(line).mean() / total),
        "interaction": float(np.square(rest).mean() / total),
    }
    return shares, rest


def full_block(table: np.ndarray, share: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """The rows of ``table`` with at least ``share`` of their values, and the columns
    with a value in each of those rows."""
    seen = np.isfinite(table)
    rows = seen.mean(axis=1) >= share
    return rows, seen[rows].all(axis=0)


def linear_cka(x: Tensor, y: Tensor) -> float:
    """Linear CKA of two centred matrices with the same rows."""
    cross = (x.T @ y).square().sum()
    return float(cross / ((x.T @ x).norm() * (y.T @ y).norm()))


def gene_correlation(predicted: Tensor, target: Tensor) -> Tensor:
    """Per gene (column), the Pearson correlation over the lines with a finite
    target; NaN where either side is constant."""
    seen = torch.isfinite(target)
    count = seen.sum(dim=0).clamp_min(1)

    def centred(x: Tensor) -> Tensor:
        x = torch.where(seen, x, 0.0)
        return torch.where(seen, x - x.sum(dim=0) / count, 0.0)

    p, t = centred(predicted.double()), centred(target.double())
    return (p * t).sum(dim=0) / (p.square().sum(dim=0) * t.square().sum(dim=0)).sqrt()


def other_gene(fit: np.ndarray, seed: int) -> np.ndarray:
    """For each gene another gene of its part (fit or held): a derangement."""
    rng = np.random.default_rng([SEED, seed])
    source = np.arange(len(fit))
    for part in (np.flatnonzero(fit), np.flatnonzero(~fit)):
        if len(part) < 2:
            continue
        order = rng.permutation(len(part))
        while (order == np.arange(len(part))).any():
            order = rng.permutation(len(part))
        source[part] = part[order]
    return source


def other_line(pool: Sequence[int], patient: Sequence[str]) -> dict[int, int]:
    """For each line of ``pool`` the next line of the pool of another patient (itself
    when the pool has one patient)."""
    out = {}
    for k, i in enumerate(pool):
        later = [*pool[k + 1 :], *pool[:k]]
        out[i] = next((j for j in later if patient[j] != patient[i]), i)
    return out


def solve_ridge(
    count: float, sx: Tensor, sy: Tensor, sxx: Tensor, sxy: Tensor, penalty: float
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The ridge weights of ``y`` on standardized ``x`` from the raw moments (``sy``,
    ``sxy``: one column per target), mapped back to ``x``: the weights, the intercept,
    and the mean and scale of ``x`` (a constant column has an infinite scale)."""
    mean, target = sx / count, sy / count
    variance = (sxx / count - torch.outer(mean, mean)).diagonal().clamp_min(0)
    scale = torch.where(variance > 0, variance.sqrt(), torch.inf)
    covariance = (sxx / count - torch.outer(mean, mean)) / torch.outer(scale, scale)
    cross = (sxy / count - torch.outer(mean, target)) / scale[:, None]
    eye = torch.eye(len(mean), dtype=covariance.dtype, device=covariance.device)
    weights = torch.linalg.solve(covariance + penalty * eye, cross) / scale[:, None]
    return weights, target - mean @ weights, mean, scale


def ridge_predict(x: Tensor, y: Tensor, fit: np.ndarray, seed: int) -> Tensor:
    """The ridge prediction of every row of ``y`` (rows x targets) from ``x``, fit on
    the rows of ``fit``; the penalty of ``PENALTIES`` with the lowest error on a held
    fifth of the fit rows."""
    x, y = x.double(), y.double()
    rows = np.flatnonzero(fit)
    inner = np.random.default_rng([SEED, seed]).permutation(len(rows)) % FOLDS == 0

    def weights(at: np.ndarray, penalty: float) -> tuple[Tensor, Tensor]:
        a, b = x[at], y[at]
        return solve_ridge(len(at), a.sum(0), b.sum(0), a.T @ a, a.T @ b, penalty)[:2]

    def error(penalty: float) -> float:
        w, b = weights(rows[~inner], penalty)
        return float((x[rows[inner]] @ w + b - y[rows[inner]]).square().sum())

    w, b = weights(rows, min(PENALTIES, key=error))
    return x @ w + b


def mlp_fit(
    x: Tensor, y: Tensor, loss: Callable[[Tensor, Tensor], Tensor],
    spec: Mapping[str, Any], steps: int, rows_per_step: int | None,
    check: tuple[Tensor, Tensor] | None = None,
) -> Callable[[Tensor], Tensor]:  # fmt: skip
    """An MLP (one hidden layer of ``spec``) from standardized ``x`` to ``y`` (rows x
    targets), by AdamW on ``loss``: every row at each step, or ``rows_per_step``
    drawn rows. With ``check`` (rows that are not in ``x``, and their targets), the
    weights with the lowest loss on them, read every 10 steps, are kept. Returns the
    reader of rows of ``x``. A constant column reads as zero."""
    torch.manual_seed(SEED)
    mean, sd = x.mean(dim=0), x.std(dim=0, unbiased=False)
    scale = torch.where(sd > 0, sd, torch.inf)
    net = nn.Sequential(
        nn.Linear(x.shape[1], int(spec["hidden"])), nn.GELU(),
        nn.Linear(int(spec["hidden"]), y.shape[1]),
    ).to(x.device)  # fmt: skip
    optimizer = torch.optim.AdamW(net.parameters(), lr=float(spec["learning_rate"]))
    draw = torch.Generator(device=x.device).manual_seed(SEED)
    best, kept = math.inf, net.state_dict()
    for step in range(steps):
        if check is not None and step % 10 == 0:
            with torch.no_grad():
                now = float(loss(net((check[0] - mean) / scale), check[1]))
            if now < best:
                best, kept = now, {k: v.clone() for k, v in net.state_dict().items()}
        rows = slice(None)
        if rows_per_step is not None:
            rows = torch.randint(
                len(x), (rows_per_step,), generator=draw, device=x.device
            )
        error = loss(net((x[rows] - mean) / scale), y[rows])
        optimizer.zero_grad(set_to_none=True)
        error.backward()
        optimizer.step()
    if check is not None:
        net.load_state_dict(kept)
    net.eval()

    def read(rows: Tensor) -> Tensor:
        with torch.no_grad():
            return torch.cat([net((part - mean) / scale) for part in rows.split(2**18)])

    return read


def mlp_predict(
    x: Tensor, y: Tensor, fit: np.ndarray, seed: int, spec: Mapping[str, Any],
    steps: int,
) -> Tensor:  # fmt: skip
    """``ridge_predict`` with an MLP, the nonlinear reader of the response PCs: fit
    on four fifths of the fit rows, stopped by the error on the fifth that
    ``ridge_predict`` holds."""
    x, y = x.float(), y.float()
    rows = np.flatnonzero(fit)
    inner = np.random.default_rng([SEED, seed]).permutation(len(rows)) % FOLDS == 0
    use, hold = (torch.from_numpy(rows[m]).to(x.device) for m in (~inner, inner))
    read = mlp_fit(x[use], y[use], F.mse_loss, spec, steps, None, (x[hold], y[hold]))
    return read(x).double()


def mlp_scores(
    x: Tensor, label: np.ndarray, fit: np.ndarray, spec: Mapping[str, Any],
    steps: int, rows_per_step: int,
) -> np.ndarray:  # fmt: skip
    """``probe.reader_scores`` with an MLP: the nonlinear SL reader."""
    rows = torch.from_numpy(np.flatnonzero(fit)).to(x.device)
    y = torch.from_numpy(label[fit]).to(x.device, x.dtype)[:, None]
    read = mlp_fit(
        x[rows], y, F.binary_cross_entropy_with_logits, spec, steps, rows_per_step
    )
    return torch.sigmoid(read(x)[:, 0]).cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------- extract


class Read(nn.Module):
    """``V`` of ``genes`` in ``lines`` with every cell of each line: the forward
    that nnsight traces. The gene encoder runs first, then the basal state, then the
    fusion."""

    def __init__(self, model: GeneLineModel, data: Data) -> None:
        super().__init__()
        self.model, self.data = model, data

    def forward(self, genes: Tensor, lines: Tensor) -> Tensor:
        u = self.model.gene_vectors()[genes]
        tokens = line_tokens(self.model, self.data, lines, None, None)
        return self.model.read(u, tokens, tokens.of(genes))[1]


def basal_states(model: GeneLineModel, data: Data, lines: Sequence[int]) -> np.ndarray:
    """``h`` of each line (lines x width): what the fusion reads of the line."""
    traced = NNsight(Read(model, data))
    gene = torch.zeros(1, dtype=torch.long, device=data.device)
    with traced.trace(gene, torch.tensor(lines)):
        state = traced.model.state_norm.input.detach().save()
    return state[:, 0].float().cpu().numpy()


#: the parameter groups of the backbone, by the prefix of their names
GROUPS = {
    "gene encoder": "gene_encoder.", "gene deviation": "deviation",
    "cell token map": "cell_token.", "mean token map": "mean_token.",
    "adapter, first layer": "fusion.adapter.0.",
    "adapter, last layer": "fusion.adapter.2.",
}  # fmt: skip


def geneeffect_gradients(
    model: GeneLineModel, data: Data, model_config: Mapping[str, Any], blocks: int
) -> list[dict[str, Any]]:
    """The gradient of the GeneEffect loss on ``blocks`` blocks of stage one's recipe
    (fit lines by genes, a fixed draw): ``direction_stats`` at ``V``, at the
    adapter's output, at the gene encoder's output (the genes of the block) and at
    ``h`` (summed over the genes of a line), and the gradient norm of each parameter
    group; each the mean over the blocks."""
    recipe = model_config["stage_one"]
    draw = torch.Generator().manual_seed(SEED)
    traced = NNsight(Read(model, data))
    records: list[dict[str, Any]] = []
    for _ in range(blocks):
        lines = data.fit[torch.randperm(len(data.fit), generator=draw)]
        lines = lines[: int(recipe["lines_per_step"])]
        genes = torch.randperm(len(data.genes), generator=draw)
        genes = genes[: int(recipe["genes_per_step"])].to(data.device)
        target = data.targets[lines][:, genes]
        model.zero_grad(set_to_none=True)
        with traced.trace(genes, lines):
            source = traced.model.gene_encoder.output
            state = traced.model.state_norm.input
            change = traced.model.fusion.adapter.output
            vectors = traced.output
            loss = masked_mse(vectors.sum(-1), target)
            # later tensors first: the order in which the backward pass reaches them
            with loss.backward():
                at_vectors = vectors.grad.clone().save()
                at_change = change.grad.clone().save()
                at_state = state.grad.clone().save()
                at_source = source.grad.clone().save()
        named = {
            "V": at_vectors, "adapter output": at_change,
            "gene encoder output": at_source[genes],
            "basal state h": at_state.sum(dim=1),
        }  # fmt: skip
        for name, gradient in named.items():
            stats = direction_stats(gradient)
            records += [{"at": name, "metric": k, "value": v} for k, v in stats.items()]
        for name, prefix in GROUPS.items():
            square = sum(
                float(p.grad.square().sum())
                for key, p in model.named_parameters()
                if key.startswith(prefix) and p.grad is not None
            )
            records.append({"at": name, "metric": "norm", "value": math.sqrt(square)})
    model.zero_grad(set_to_none=True)
    table = pd.DataFrame(records).groupby(["at", "metric"], as_index=False)["value"]
    return table.mean().assign(loss="GeneEffect").to_dict("records")


def sl_score_gradient_rows(
    model: GeneLineModel, data: Data, model_config: Mapping[str, Any], per_line: int
) -> tuple[Tensor, Tensor]:
    """The gradient of the SL score at ``V_A`` and ``V_B`` on ``per_line`` training
    rows of each SL training line, and those ``V`` (each 2 x rows x width)."""
    pairs = pair_rows(data, model_config)
    rows = data.rows
    keep = np.flatnonzero(training_rows(rows) & (rows["a"].to_numpy() >= 0))
    line_of = rows["line"].to_numpy()[keep]
    rng = np.random.default_rng(SEED)
    taps: list[Tensor] = []
    fuse = model.fuse

    def tapped(*args: Any, **kwargs: Any) -> Tensor:
        vectors = fuse(*args, **kwargs)
        vectors.retain_grad()
        taps.append(vectors)
        return vectors

    # the head reads V as a value of ``fuse``, not as a module's output
    model.fuse = tapped
    gradients, values = [], []
    try:
        for line in data.training_lines.tolist():
            mine = keep[line_of == line]
            if not len(mine):
                continue
            at = rng.choice(mine, min(per_line, len(mine)), replace=False)
            u = model.gene_vectors()
            tokens = one_line(model, data, line, None, None)
            features = line_features(model, data, u, tokens, model_config)
            taps.clear()
            score = row_scores(
                model, pairs, u, torch.tensor(at, device=data.device), tokens, features
            )
            model.zero_grad(set_to_none=True)
            score.sum().backward()
            # the first two calls of the fusion: V_A and V_B in the line
            gradients += [taps[0].grad, taps[1].grad]
            values += [taps[0].detach(), taps[1].detach()]
    finally:
        del model.fuse
        model.zero_grad(set_to_none=True)
    return torch.cat(gradients).double(), torch.cat(values).double()


def sl_score_gradients(
    model: GeneLineModel, data: Data, model_config: Mapping[str, Any], per_line: int
) -> list[dict[str, Any]]:
    """Of ``sl_score_gradient_rows``: ``direction_stats``, and ``variance_overlap``,
    the mean variance of ``V`` (these rows) along the gradient over its mean along a
    random direction (1: the head reads directions of average variance)."""
    gradient, value = sl_score_gradient_rows(model, data, model_config, per_line)
    value = value - value.mean(dim=0)
    covariance = value.T @ value / len(value)
    along = ((gradient @ covariance) * gradient).sum()
    average = gradient.square().sum() * covariance.trace() / len(covariance)
    stats = direction_stats(gradient) | {"variance_overlap": float(along / average)}
    return [
        {"at": "V", "metric": k, "value": v, "loss": "SL score"}
        for k, v in stats.items()
    ]


def write_inputs(
    out: Path, data: Data, response_lines: Sequence[str], patient: Mapping[str, str]
) -> pd.DataFrame:
    """``lines.csv``, ``targets.npy``, ``rows.parquet``, ``static.npz`` and
    ``genes.json``; returns the lines."""
    position = {m: i for i, m in enumerate(data.lines)}
    roles = {
        "fit": set(data.fit.tolist()),
        "stop": set(data.stop.tolist()),
        "sl_training": set(data.training_lines.tolist()),
        "response": {position[m] for m in response_lines if m in position},
    }
    at = sorted(set().union(*roles.values()))
    split = data.rows["split"].isin(["val", "test"])
    held = set(data.rows.loc[split, "line"]) & set(at)
    if held:
        raise ValueError(f"validation or test lines in the audit: {sorted(held)}")
    names = [data.lines[i] for i in at]
    lines = pd.DataFrame(
        {"position": at, "line": names, "patient": [patient.get(m, m) for m in names]}
        | {role: [i in members for i in at] for role, members in roles.items()}
    )
    out.mkdir(parents=True, exist_ok=True)
    lines.to_csv(out / "lines.csv", index=False)
    write_npy(out / "targets.npy", data.targets[at].float().cpu().numpy())
    write_json(out / "genes.json", list(data.genes))
    write_npz(
        out / "static.npz",
        **{name: vectors.float().cpu().numpy()
           for name, (vectors, _) in data.sources.items()},
    )  # fmt: skip
    keep = training_rows(data.rows) & (data.rows["a"].to_numpy() >= 0)
    keep &= data.rows["label"].notna().to_numpy()
    row_at = {p: i for i, p in enumerate(at)}
    rows = data.rows.loc[keep, [*LIST_KEYS, "label", "line", "a", "b"]]
    rows = rows.assign(line=rows["line"].map(row_at), label=rows["label"].astype(int))
    write_parquet(out / "rows.parquet", rows.reset_index(drop=True))
    return lines


def write_state(
    folder: Path,
    model: GeneLineModel,
    data: Data,
    model_config: Mapping[str, Any],
    lines: pd.DataFrame,
    config: Mapping[str, Any],
    sl_gradients: bool,
) -> None:
    """The arrays and the gradients of the model as it is, into ``folder``."""
    at = lines["position"].tolist()
    model.eval()
    folder.mkdir(parents=True, exist_ok=True)
    # float32: the rounding of float16 is as large as V - u of a model near its start
    write_npy(
        folder / "vectors.npy", gene_vectors(model, data, at, model_config, np.float32)
    )
    with torch.no_grad():
        write_npy(folder / "u.npy", model.gene_vectors()[:-1].float().cpu().numpy())
        write_npy(folder / "u0.npy", model.source_vectors()[:-1].float().cpu().numpy())
    write_npy(folder / "h.npy", basal_states(model, data, at))
    gradients = geneeffect_gradients(
        model, data, model_config, int(config["gradient_blocks"])
    )
    if sl_gradients:
        gradients += sl_score_gradients(
            model, data, model_config, int(config["sl_rows_per_line"])
        )
    pd.DataFrame(gradients).to_csv(folder / "gradients.csv", index=False)


def eligible_strata(config: Mapping[str, Any]) -> pd.DataFrame:
    """The source strata of the Perturb-seq probe that a reader may fit on."""
    strata = pd.read_csv(config["strata"], dtype={"model_id": str})
    enough = strata["targets_with_vector"] >= int(config["response"]["min_targets"])
    return strata[strata["role"].isin(probe.ELIGIBLE) & enough]


def patients(config: Mapping[str, Any]) -> dict[str, str]:
    model = pd.read_csv(config["depmap_model"], usecols=["ModelID", "PatientID"])
    identities = pd.read_csv(config["line_identities"], dtype=str).fillna("")
    return dict(zip(model["ModelID"], model["PatientID"])) | dict(
        zip(identities["line_id"], identities["patient_id"])
    )


def extract(config: Mapping[str, Any], out: Path, device: str) -> None:
    model_config = load_model_config(Path(config["model_config"]))
    one, two = Path(config["stage_one"]), Path(config["stage_two"])
    record = read_json(one / "record.json")
    states = {
        "stage_one": torch.load(one / "stage_one.pt", map_location=device),
        "stage_two": torch.load(two / "best.pt", map_location=device),
    }
    for name, state in states.items():
        if state["config"] != jsonable(model_config):
            raise ValueError(f"{name}: trained with another config")
    digest = read_json(two / "metrics.json")["stage_one_digest"]
    if digest != record["stage_one_digest"]:
        raise ValueError("stage two did not start from this stage one")
    torch.manual_seed(int(model_config["seed"]))
    data, _, _ = load_data(model_config, torch.device(device))
    model = build_model(model_config, data)
    lines = write_inputs(
        out, data, eligible_strata(config)["model_id"].tolist(), patients(config)
    )
    history = [epoch["stop_loss"] for epoch in record["stage_one_history"]]
    sizes = [int(config[k]) for k in ("gradient_blocks", "sl_rows_per_line")]
    identity = [lines["line"].tolist(), digest, str(two), sizes]
    inputs = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    for name in STATES:
        folder = out / "states" / name
        if name != "start":
            model.load_state_dict(states[name]["weights"])
        if (folder / "record.json").exists():
            if read_json(folder / "record.json")["inputs"] != inputs:
                raise ValueError(
                    f"{folder}: written from other inputs; use a new run id"
                )
            continue
        checks: dict[str, Any] = {}
        if name == "stage_two":
            data.live.refresh(model.encoder, data, lines["position"].tolist())
        else:
            expected = history[0] if name == "start" else min(history)
            checks = {"stop_loss": stop_loss(model, data, model_config),
                      "recorded_stop_loss": expected}  # fmt: skip
            if not math.isclose(checks["stop_loss"], expected, rel_tol=1e-3):
                raise ValueError(f"{name}: not the model of the record: {checks}")
        if name == "stage_one" and weights_digest(model.backbone()) != digest:
            raise ValueError("stage one: the weights digest is not the record's")
        write_state(folder, model, data, model_config, lines, config,
                    sl_gradients=name == "stage_two")  # fmt: skip
        write_json(folder / "record.json", checks | {"inputs": inputs})
        log.info("%s: written", name)


# --------------------------------------------------------------------- geometry


def moments(
    vectors: np.ndarray, rows: Sequence[int], u: np.ndarray, device: str
) -> tuple[Tensor, Tensor, Tensor, np.ndarray, float]:
    """Over the lines ``rows`` of ``vectors``: the gene means, the line means, the
    mean of ``v v^T``, the scalar readout (lines x genes) and the share of the squared
    norm of ``V`` that is ``V - u``."""
    genes, width = vectors.shape[1:]
    gene_sum = torch.zeros(genes, width, dtype=torch.float64, device=device)
    second = torch.zeros(width, width, dtype=torch.float64, device=device)
    base = torch.from_numpy(u).to(device).double()
    line_mean, readout, off, size = [], [], 0.0, 0.0
    for i in rows:
        v = torch.from_numpy(np.array(vectors[i])).to(device).double()
        gene_sum += v
        second += v.T @ v
        line_mean.append(v.mean(dim=0))
        readout.append(v.sum(dim=1).float().cpu().numpy())
        off += float((v - base).square().sum())
        size += float(v.square().sum())
    count = len(rows)
    return (gene_sum / count, torch.stack(line_mean), second / (count * genes),
            np.stack(readout), off / size)  # fmt: skip


def cosines(sample: Tensor, count: int = 200_000) -> dict[str, float]:
    """The mean cosine of pairs of vectors of ``sample`` (lines x genes x width):
    any two, the same gene in two lines, two genes in the same line."""
    draw = torch.Generator().manual_seed(SEED)
    lines, genes = sample.shape[:2]
    l1, l2 = (torch.randint(lines, (count,), generator=draw) for _ in range(2))
    g1, g2 = (torch.randint(genes, (count,), generator=draw) for _ in range(2))

    def mean(a: Tensor, b: Tensor) -> float:
        return float(F.cosine_similarity(a.float(), b.float(), dim=1).mean())

    return {
        "cosine_random": mean(sample[l1, g1], sample[l2, g2]),
        "cosine_same_gene": mean(sample[l1, g1], sample[l2, g1]),
        "cosine_same_line": mean(sample[l1, g1], sample[l1, g2]),
    }


def interaction(sample: Tensor) -> Tensor:
    """``sample`` (lines x genes x width) less its gene means and its line means."""
    return (
        sample
        - sample.mean(dim=0, keepdim=True)
        - sample.mean(dim=1, keepdim=True)
        + sample.mean(dim=(0, 1), keepdim=True)
    )


def state_change(first: Tensor, second: Tensor) -> list[dict[str, Any]]:
    """How ``V`` of a sample (lines x genes x width) differs between two states: the
    linear CKA of the whole and of the interaction parts, the squared change over
    the variance of the first, its share in the sum direction and its two-way parts."""
    first, second = first.double(), second.double()
    change = second - first
    flat = change.reshape(-1, change.shape[-1])
    centred = first - first.mean(dim=(0, 1))
    shares, _ = scalar_parts(change.sum(dim=-1).cpu().numpy())
    gene = change.mean(dim=0, keepdim=True) - change.mean(dim=(0, 1))
    line = change.mean(dim=1, keepdim=True) - change.mean(dim=(0, 1))
    spread = (change - change.mean(dim=(0, 1))).square().mean()

    def flatten(x: Tensor) -> Tensor:
        x = x - x.mean(dim=(0, 1))
        return x.reshape(-1, x.shape[-1])

    values = {
        "cka": linear_cka(flatten(first), flatten(second)),
        "cka_interaction": linear_cka(
            flatten(interaction(first)), flatten(interaction(second))
        ),
        "relative_change": float(change.square().sum() / centred.square().sum()),
        "change_sum_share": sum_share(flat.T @ flat),
        "change_gene_share": float(gene.square().mean() / spread),
        "change_line_share": float(line.square().mean() / spread),
        "readout_change_interaction_share": shares["interaction"],
    }
    return [{"metric": k, "value": v} for k, v in values.items()]


def geometry(config: Mapping[str, Any], out: Path, device: str) -> None:
    lines = pd.read_csv(out / "lines.csv")
    stage_one = (lines["fit"] | lines["stop"]).to_numpy()
    rows = np.flatnonzero(stage_one)
    targets = np.load(out / "targets.npy")[rows]
    measured, complete = full_block(targets)
    genes = targets.shape[1]
    draw = np.random.default_rng(SEED)
    sample_genes = np.sort(
        draw.choice(genes, min(int(config["sample_genes"]), genes), replace=False)
    )
    sides = {"fit": lines["fit"].to_numpy()[rows] & measured,
             "stop": lines["stop"].to_numpy()[rows] & measured}  # fmt: skip
    target_shares, _ = scalar_parts(targets[measured][:, complete])
    parts, spectra, scalars, shares, readout, samples = [], [], [], [], [], {}
    shares.append({"state": "", "quantity": "measured GeneEffect", **target_shares})
    for state in STATES:
        folder = out / "states" / state
        vectors = np.load(folder / "vectors.npy", mmap_mode="r")
        u = np.load(folder / "u.npy")
        gene_mean, line_mean, second, z, context = moments(vectors, rows, u, device)
        covariances = two_way(gene_mean, line_mean, second)
        total, width = float(covariances["all"].trace()), second.shape[0]
        named = dict(covariances)
        files = {"gene vector u": "u.npy", "gene encoder output": "u0.npy",
                 "basal state h": "h.npy"}  # fmt: skip
        for name, file in files.items():
            x = torch.from_numpy(np.load(folder / file)).to(device).double()
            x = x[rows] if file == "h.npy" else x
            x = x - x.mean(dim=0)
            named[name] = x.T @ x / len(x)
        for name, covariance in named.items():
            own = float(covariance.trace())
            # a part without variance (the line parts of a model at its start) is
            # zero, not its rounding error
            if own <= EMPTY * total:
                covariance, own = torch.zeros_like(covariance), 0.0
            values = torch.linalg.eigvalsh(covariance).clamp_min(0).flip(0)
            parts.append({
                "state": state, "part": name,
                "variance_share": own / total if name in PARTS else math.nan,
                "sum_share": sum_share(covariance),
                **spectrum_stats(values.cpu().numpy()),
            })  # fmt: skip
            spectra += [
                {"state": state, "part": name, "index": k, "share": float(v) / own}
                for k, v in enumerate(values)
                if own > 0
            ]
        every = covariances["all"]
        variance = every.diagonal()
        scale = variance.clamp_min(1e-300).sqrt()
        correlation = (every / torch.outer(scale, scale)).abs()
        off = correlation[~torch.eye(width, dtype=torch.bool, device=device)]
        sample = torch.from_numpy(
            np.stack([vectors[i][sample_genes] for i in rows])
        ).to(device)
        samples[state] = sample.cpu()
        values = {
            "dead_coordinates": float((variance < DEAD * variance.mean()).sum()),
            "coordinate_variance_min_over_mean": float(
                variance.min() / variance.mean()
            ),
            "coordinate_variance_max_over_mean": float(
                variance.max() / variance.mean()
            ),
            "mean_abs_correlation": float(off.mean()),
            "share_abs_correlation_above_0.9": float((off > 0.9).double().mean()),
            "context_share_of_squared_norm": context,
            "mean_share_of_squared_norm": float(
                gene_mean.mean(dim=0).square().sum() / second.trace()
            ),
            **cosines(sample),
        }
        scalars += [
            {"state": state, "metric": k, "value": v} for k, v in values.items()
        ]
        for quantity, of in (
            ("V, all coordinates", lambda c: float(c.trace())),
            ("sum direction (readout)", lambda c: float(c.sum()) / width),
            ("orthogonal part", lambda c: float(c.trace()) - float(c.sum()) / width),
        ):
            whole = of(every)
            split = {p: of(covariances[p]) / whole for p in PARTS[1:]}
            shares.append({"state": state, "quantity": quantity, **split})
        guess_shares, _ = scalar_parts(z[measured][:, complete])
        shares.append({"state": state, "quantity": "readout, GeneEffect block",
                       **guess_shares})  # fmt: skip
        for side, mask in sides.items():
            if mask.sum() < 2:
                continue
            _, truth = scalar_parts(targets[mask][:, complete])
            _, guess = scalar_parts(z[mask][:, complete])
            flat = guess.std() <= EMPTY * z[mask][:, complete].std()
            readout.append({
                "state": state, "lines": side, "count": int(mask.sum()),
                "genes": int(complete.sum()),
                "gene_mean_r": float(np.corrcoef(
                    z[mask][:, complete].mean(0), targets[mask][:, complete].mean(0)
                )[0, 1]),
                "interaction_r": math.nan if flat else float(
                    np.corrcoef(guess.ravel(), truth.ravel())[0, 1]
                ),
            })  # fmt: skip
        log.info("geometry of %s: done", state)
    between = []
    for a, b in (("start", "stage_one"), ("stage_one", "stage_two")):
        records = state_change(samples[a].to(device), samples[b].to(device))
        between += [{"from": a, "to": b, **record} for record in records]
    tables = out / "tables"
    tables.mkdir(exist_ok=True)
    for name, table in (("parts", parts), ("spectrum", spectra), ("geometry", scalars),
                        ("variance_shares", shares), ("readout_parts", readout),
                        ("between_states", between)):  # fmt: skip
        pd.DataFrame(table).to_csv(tables / f"{name}.csv", index=False)


# ------------------------------------------------------------ GeneEffect probes

#: an input of a GeneEffect reader: (line indices (k,), gene indices (m,)) -> k x m x d
Feature = Callable[[Tensor, Tensor], Tensor]


def feature_table(
    v: Tensor, u: Tensor, static: Tensor | None, gene_source: Tensor,
    line_source: Tensor,
) -> dict[str, Feature]:  # fmt: skip
    """The inputs ``INPUTS`` on ``v`` (lines x genes x width, on the device); without
    ``static`` when the sources do not support its rank."""

    def own(i: Tensor, g: Tensor) -> Tensor:
        return v[i][:, g].float()

    def gene_level(table: Tensor) -> Feature:
        return lambda i, g: table[g].expand(len(i), -1, -1)

    table = {
        "V": own,
        "sum": lambda i, g: own(i, g).sum(dim=-1, keepdim=True),
        "orthogonal": lambda i, g: (x := own(i, g)) - x.mean(dim=-1, keepdim=True),
        "u": gene_level(u),
        "static": None if static is None else gene_level(static),
        "context": lambda i, g: own(i, g) - u[g],
        "V_other_line": lambda i, g: own(line_source[i], g),
        "V_other_gene": lambda i, g: own(i, gene_source[g]),
    }
    return {name: feature for name, feature in table.items() if feature is not None}


def static_block(
    sources: Mapping[str, np.ndarray], fit: np.ndarray
) -> np.ndarray | None:
    """Each gene source on its first ``STATIC_RANK`` PCs of the fit genes."""
    parts = [principal_components(v, fit, STATIC_RANK) for v in sources.values()]
    return None if any(part is None for part in parts) else np.hstack(parts)


def fit_linear(
    feature: Feature, targets: Tensor, lines: Tensor, genes: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``solve_ridge`` of the targets of ``lines`` by ``genes`` on ``feature``."""
    count, sums = 0.0, None
    for part in lines.split(8):
        x = feature(part, genes).double().flatten(0, 1)
        y = targets[part][:, genes].double().flatten()
        seen = torch.isfinite(y)
        x, y = x[seen], y[seen, None]
        new = (x.sum(0), y.sum(0), x.T @ x, x.T @ y)
        sums = new if sums is None else tuple(a + b for a, b in zip(sums, new))
        count += float(seen.sum())
    return solve_ridge(count, *sums, PENALTIES[0])


def fit_mlp(
    feature: Feature, mean: Tensor, scale: Tensor, targets: Tensor, lines: Tensor,
    genes: Tensor, spec: Mapping[str, Any],
) -> nn.Module:  # fmt: skip
    """The shared MLP of the readout design on standardized ``feature``."""
    torch.manual_seed(SEED)
    net = nn.Sequential(
        nn.Linear(len(mean), int(spec["hidden"])), nn.GELU(),
        nn.Linear(int(spec["hidden"]), 1),
    ).to(targets.device)  # fmt: skip
    optimizer = torch.optim.Adam(net.parameters(), lr=float(spec["learning_rate"]))
    draw = torch.Generator().manual_seed(SEED)
    for _ in range(int(spec["steps"])):
        pick = torch.randint(len(lines), (int(spec["lines_per_step"]),), generator=draw)
        some = torch.randperm(len(genes), generator=draw)[: int(spec["genes_per_step"])]
        i, g = lines[pick.to(lines.device)], genes[some.to(genes.device)]
        x = (feature(i, g) - mean.float()) / scale.float()
        loss = masked_mse(net(x).squeeze(-1), targets[i][:, g])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return net.eval()


def predict(feature: Feature, read: Callable[[Tensor], Tensor], shape: Sequence[int],
            device: str) -> Tensor:  # fmt: skip
    """``read`` of ``feature`` for every line and gene (lines x genes)."""
    every = torch.arange(shape[1], device=device)
    with torch.no_grad():
        return torch.cat([
            read(feature(torch.tensor([i], device=device), every))
            for i in range(shape[0])
        ])  # fmt: skip


def geneeffect_metrics(
    predicted: Tensor, targets: Tensor, cells: Mapping[str, tuple[Tensor, Tensor]],
    variable: Tensor,
) -> list[dict[str, Any]]:  # fmt: skip
    """Per cell (its lines and its genes): the MSE, the correlation of the gene means
    and the mean over the variable genes of ``gene_correlation``."""
    records = []
    for name, (lines, genes) in cells.items():
        p, t = predicted[lines][:, genes], targets[lines][:, genes]
        seen = torch.isfinite(t)
        count = seen.sum(dim=0).clamp_min(1)
        means = torch.stack([torch.where(seen, x, 0.0).sum(dim=0) / count
                             for x in (p, t)])  # fmt: skip
        r = gene_correlation(p, t)[variable[genes]]
        records.append({
            "cell": name,
            "mse": float(torch.where(seen, p - t, 0.0).square().sum() / seen.sum()),
            "gene_mean_r": float(torch.corrcoef(means[:, seen.any(dim=0)])[0, 1]),
            "line_r": float(r.nanmean()) if torch.isfinite(r).any() else math.nan,
        })  # fmt: skip
    return records


def geneeffect(config: Mapping[str, Any], out: Path, device: str) -> None:
    lines = pd.read_csv(out / "lines.csv")
    rows = np.flatnonzero((lines["fit"] | lines["stop"]).to_numpy())
    of = lines.iloc[rows].reset_index(drop=True)
    fit_lines = torch.tensor(np.flatnonzero(of["fit"].to_numpy()), device=device)
    stop_lines = torch.tensor(np.flatnonzero(of["stop"].to_numpy()), device=device)
    targets = torch.from_numpy(np.load(out / "targets.npy")[rows]).to(device)
    held = probe.gene_folds(targets.shape[1]) == 0
    fit_genes = torch.tensor(np.flatnonzero(~held), device=device)
    held_genes = torch.tensor(np.flatnonzero(held), device=device)
    spread = np.nan_to_num(np.nanstd(targets[fit_lines].cpu().numpy(), axis=0))
    variable = torch.zeros(len(held), dtype=torch.bool, device=device)
    variable[np.argsort(-spread)[: int(config["variable_genes"])]] = True
    cells = {
        "fit genes, fit lines": (fit_lines, fit_genes),
        "held genes, fit lines": (fit_lines, held_genes),
        "fit genes, early-stop lines": (stop_lines, fit_genes),
        "held genes, early-stop lines": (stop_lines, held_genes),
    }
    with np.load(out / "static.npz") as sources:
        static = static_block(dict(sources), ~held)
    static = None if static is None else torch.from_numpy(static).to(device)
    gene_source = torch.from_numpy(other_gene(~held, 0)).to(device)
    patient = of["patient"].tolist()
    pairs = other_line(fit_lines.tolist(), patient) | other_line(
        stop_lines.tolist(), patient
    )
    line_source = torch.tensor([pairs[i] for i in range(len(of))], device=device)
    # the block of the reader over lines: the measured lines by the variable genes
    # that each of them has
    measured, complete = full_block(targets.cpu().numpy())
    block = torch.tensor(
        np.flatnonzero(complete & variable.cpu().numpy()), device=device
    )
    used = torch.tensor(np.flatnonzero(measured), device=device)
    truth = targets[used][:, block]
    line_fit = of["fit"].to_numpy()[measured]
    line_stop = torch.tensor(of["stop"].to_numpy()[measured], device=device)
    records = []
    for state in STATES:
        folder = out / "states" / state
        v = torch.from_numpy(np.load(folder / "vectors.npy", mmap_mode="r")[rows])
        u = torch.from_numpy(np.load(folder / "u.npy")).to(device)
        features = feature_table(v.to(device), u, static, gene_source, line_source)

        def score(reader: str, name: str, predicted: Tensor) -> None:
            records.extend(
                {"state": state, "reader": reader, "input": name, **record}
                for record in geneeffect_metrics(predicted, targets, cells, variable)
            )

        z = predict(features["sum"], lambda x: x[0, :, 0][None], targets.shape, device)
        score("sum", "V", z)
        # what the basal state holds about a line before the adapter: per gene, a
        # ridge over the fit lines from h to GeneEffect, beside the readout
        h = torch.from_numpy(np.load(folder / "h.npy")[rows]).to(device)[used]
        for reader, name, guess in (
            ("ridge over lines", "h", ridge_predict(h, truth, line_fit, 0).float()),
            ("sum", "V", z[used][:, block]),
        ):
            r = gene_correlation(guess[line_stop], truth[line_stop])
            records.append({
                "state": state, "reader": reader, "input": name,
                "cell": "variable genes, early-stop lines",
                "mse": float((guess - truth)[line_stop].square().mean()),
                "gene_mean_r": math.nan,
                "line_r": float(r.nanmean()) if torch.isfinite(r).any() else math.nan,
            })  # fmt: skip
        for name, feature in features.items():
            w, b, mean, scale = fit_linear(feature, targets, fit_lines, fit_genes)
            score("ridge", name, predict(
                feature, lambda x: (x[0].double() @ w + b).T.float(),
                targets.shape, device,
            ))  # fmt: skip
            net = fit_mlp(feature, mean, scale, targets, fit_lines, fit_genes,
                          config["mlp"])  # fmt: skip
            score("mlp", name, predict(
                feature,
                lambda x: net((x[0] - mean.float()) / scale.float()).T,
                targets.shape, device,
            ))  # fmt: skip
            log.info("GeneEffect readers of %s on %s: done", state, name)
        del v, features
    (out / "tables").mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(out / "tables" / "geneeffect.csv", index=False)


# -------------------------------------------------------------- response probes


def responses(config: Mapping[str, Any], out: Path, device: str) -> None:
    """Per eligible stratum, state and input: the out-of-fold R2 of a ridge reader
    and of an MLP reader of the ``rank`` response PCs of the fit profiles, over five
    gene folds."""
    lines = pd.read_csv(out / "lines.csv")
    at = {m: i for i, m in enumerate(lines["line"])}
    gene_at = {g: i for i, g in enumerate(read_json(out / "genes.json"))}
    training = np.flatnonzero(lines["sl_training"].to_numpy()).tolist()
    with np.load(out / "static.npz") as payload:
        sources = dict(payload)
    rank, steps = (int(config["response"][k]) for k in ("rank", "mlp_steps"))
    states = {
        s: (np.load(out / "states" / s / "vectors.npy", mmap_mode="r"),
            np.load(out / "states" / s / "u.npy"))
        for s in STATES
    }  # fmt: skip
    records = []
    for dataset, part in eligible_strata(config).groupby("dataset"):
        groups = {
            probe.name_of(g): g
            for g in load_groups(Path(config["responses"]) / dataset, halves=False)
        }
        for stratum, line in zip(part["stratum"], part["model_id"]):
            if line not in at:
                records.append({"stratum": stratum, "reason": "no V of the line"})
                continue
            group = groups[stratum]
            index = np.array([gene_at.get(g, -1) for g in group.targets])
            response, index = group.response[index >= 0], index[index >= 0]
            fold = probe.gene_folds(len(index))
            # another line: an SL training line of another patient
            pool = [at[line], *(i for i in training if i != at[line])]
            other = other_line(pool, lines["patient"].tolist())[at[line]]
            totals: dict[tuple[str, str, str], np.ndarray] = {}
            for k in range(FOLDS):
                fit = fold != k
                y = principal_components(response, fit, rank)
                if y is None:
                    continue
                y = torch.from_numpy(y).to(device)
                centre = y[torch.from_numpy(fit).to(device)].mean(dim=0)
                static = static_block({n: v[index] for n, v in sources.items()}, fit)
                shuffled = other_gene(fit, k)
                for state, (vectors, u) in states.items():
                    v = np.asarray(vectors[at[line]][index], dtype=np.float32)
                    blocks = {
                        "V": v, "sum": v.sum(axis=1, keepdims=True),
                        "orthogonal": v - v.mean(axis=1, keepdims=True),
                        "u": u[index], "static": static, "context": v - u[index],
                        "V_other_line": np.asarray(vectors[other][index], np.float32),
                        "V_other_gene": v[shuffled],
                    }  # fmt: skip
                    for name, x in blocks.items():
                        if x is None:
                            continue
                        x = torch.from_numpy(x).to(device)
                        guesses = {
                            "ridge": ridge_predict(x, y, fit, k),
                            "mlp": mlp_predict(x, y, fit, k, config["mlp"], steps),
                        }
                        whole = (y - centre)[~fit].square().sum().item()
                        for reader, guess in guesses.items():
                            error = (guess - y)[~fit].square().sum().item()
                            key = (state, name, reader)
                            totals[key] = totals.get(key, np.zeros(2)) + (error, whole)
            records += [
                {"stratum": stratum, "model_id": line, "targets": len(index),
                 "state": state, "input": name, "reader": reader,
                 "r2": 1.0 - error / whole}
                for (state, name, reader), (error, whole) in totals.items()
            ]  # fmt: skip
            log.info("responses of %s: done", stratum)
    (out / "tables").mkdir(exist_ok=True)
    pd.DataFrame(records).to_csv(out / "tables" / "responses.csv", index=False)


# -------------------------------------------------------------------- SL probes

ARMS: list[probe.Arm] = [(name, (name,), False) for name in INPUTS]
_STATIC: dict[bytes, np.ndarray] = {}


def cached_static(
    sources: Mapping[str, np.ndarray], fit: np.ndarray
) -> np.ndarray | None:
    """``static_block`` of a set of fit genes, kept: the folds of every line are the
    same."""
    key = fit.tobytes()
    if key not in _STATIC:
        _STATIC[key] = static_block(sources, fit)
    return _STATIC[key]


def line_blocks(
    v: np.ndarray, v_other: np.ndarray, u: np.ndarray,
    sources: Mapping[str, np.ndarray], device: str,
) -> probe.BlockMaker:  # fmt: skip
    """The gene-level inputs of one line (genes x width of each) for the fit genes
    of a fold."""
    v, v_other, u = (
        torch.from_numpy(np.array(x, dtype=np.float32)).to(device)
        for x in (v, v_other, u)
    )

    def make(fit: np.ndarray) -> tuple[dict[str, Tensor], list[dict[str, Any]]]:
        static = cached_static(sources, fit)
        blocks = {
            "V": v, "sum": v.sum(dim=1, keepdim=True),
            "orthogonal": v - v.mean(dim=1, keepdim=True), "u": u,
            "context": v - u, "V_other_line": v_other,
            "V_other_gene": v[torch.from_numpy(other_gene(fit, 0)).to(device)],
        }  # fmt: skip
        if static is not None:
            blocks["static"] = torch.from_numpy(static).to(device)
        return blocks, []

    return make


def sl_inputs(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    lines = pd.read_csv(out / "lines.csv")
    rows = pd.read_parquet(out / "rows.parquet")
    with np.load(out / "static.npz") as payload:
        return lines, rows, dict(payload)


def sl_within_lines(out: Path, device: str, part: tuple[int, int]) -> None:
    """Held pairs and held genes inside each SL training line, per state of
    ``UNLABELLED``: ``sl/<state>/<line>.parquet``. A finished task is skipped."""
    lines, rows, sources = sl_inputs(out)
    counts = rows["line"].value_counts()
    tasks = [(state, int(line)) for line in counts.index for state in UNLABELLED]
    pairs = other_line(counts.index.tolist(), lines["patient"].tolist())
    keys = [k for k in LIST_KEYS if k != "split"]
    for state, line in tasks[part[0] :: part[1]]:
        target = out / "sl" / state / f"{lines['line'][line]}.parquet"
        if target.exists():
            continue
        folder = out / "states" / state
        vectors = np.load(folder / "vectors.npy", mmap_mode="r")
        mine = rows[rows["line"] == line].reset_index(drop=True)
        result = probe.probe_rows(
            vectors.shape[1], mine["a"].to_numpy(), mine["b"].to_numpy(),
            mine["label"].to_numpy(), mine["list_id"].to_numpy(),
            line_blocks(vectors[line], vectors[pairs[line]], np.load(folder / "u.npy"),
                        sources, device),
            ARMS, torch.device(device),
        )  # fmt: skip
        table = pd.concat(
            [probe.screen_table(mine[[*keys, "label"]], result["pooled"][p])
             .assign(protocol=p) for p in probe.PROTOCOLS],
            ignore_index=True,
        )  # fmt: skip
        target.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(target, table.assign(state=state))
        log.info("SL readers of %s in %s: %d rows", state, lines["line"][line],
                 len(mine))  # fmt: skip


def sl_held_lines(config: Mapping[str, Any], out: Path, device: str) -> None:
    """One reader over the fit lines of each of five patient folds, scored on the
    held lines: the reader of the Perturb-seq probe (``sl/held_lines.parquet``) and
    an MLP on the same pair features (``sl/held_lines_mlp.parquet``). A written file
    is kept."""
    spec = config["held_lines"]
    readers = {
        "lines": probe.reader_scores,
        "lines_mlp": functools.partial(
            mlp_scores, spec=config["mlp"], steps=int(spec["mlp_steps"]),
            rows_per_step=int(spec["mlp_rows_per_step"]),
        ),
    }  # fmt: skip
    targets = {p: out / "sl" / f"held_{p}.parquet" for p in readers}
    readers = {p: r for p, r in readers.items() if not targets[p].exists()}
    if not readers:
        return
    lines, rows, sources = sl_inputs(out)
    patient = lines["patient"].to_numpy()
    names, patient_at = np.unique(patient[rows["line"].unique()], return_inverse=True)
    fold_of = dict(zip(
        rows["line"].unique(),
        probe.round_robin(len(names), np.random.default_rng(SEED))[patient_at],
    ))  # fmt: skip
    fold = rows["line"].map(fold_of).to_numpy()
    line, label = rows["line"].to_numpy(), rows["label"].to_numpy()
    a, b = (torch.from_numpy(rows[c].to_numpy()).to(device) for c in ("a", "b"))
    rng = np.random.default_rng(SEED)
    cap = int(spec["fit_rows_per_line"])
    sampled = np.zeros(len(rows), dtype=bool)
    for at in rows.groupby("line").indices.values():
        sampled[rng.choice(at, min(cap, len(at)), replace=False)] = True
    every = np.ones(len(sources[next(iter(sources))]), dtype=bool)
    keys = [k for k in LIST_KEYS if k != "split"]
    tables: dict[str, list[pd.DataFrame]] = {p: [] for p in readers}
    for state in UNLABELLED:
        folder = out / "states" / state
        vectors = np.load(folder / "vectors.npy", mmap_mode="r")
        u = np.load(folder / "u.npy")
        scores: dict[str, dict[str, np.ndarray]] = {p: {} for p in readers}
        for k in range(FOLDS):
            # another line: of the same side of the fold, so no reader fits on the V
            # of a held line
            pairs = {}
            for side in (True, False):
                pool = [i for i in sorted(fold_of) if (fold_of[i] == k) == side]
                pairs |= other_line(pool, lines["patient"].tolist())
            makers = {
                i: line_blocks(vectors[i], vectors[j], u, sources, device)(every)[0]
                for i, j in pairs.items()
            }
            inputs = list(next(iter(makers.values())))
            for mine in scores.values():
                for name in inputs:
                    mine.setdefault(name, np.full(len(rows), np.nan))
            use = np.flatnonzero(((fold != k) & sampled) | (fold == k))
            of_line = {i: use[line[use] == i] for i in sorted(fold_of)}
            order = np.concatenate(list(of_line.values()))
            held = fold[order] == k
            if len(np.unique(label[order][~held])) < 2 or not held.any():
                continue
            for name in inputs:
                x = torch.cat([
                    probe.pair_features(
                        makers[i][name], *(t[torch.from_numpy(at).to(device)]
                                           for t in (a, b)),
                    )
                    for i, at in of_line.items()
                ])  # fmt: skip
                for protocol, reader in readers.items():
                    probability = reader(x, label[order], ~held)
                    scores[protocol][name][order[held]] = probability[held]
            log.info("SL readers of %s over held lines, fold %d: done", state, k)
        for protocol, mine in scores.items():
            tables[protocol].append(
                probe.screen_table(rows[[*keys, "label"]], mine).assign(
                    protocol=protocol, state=state
                )
            )
    for protocol, parts in tables.items():
        targets[protocol].parent.mkdir(parents=True, exist_ok=True)
        write_parquet(targets[protocol], pd.concat(parts, ignore_index=True))


def sl_summary(out: Path, bootstrap: Mapping[str, Any]) -> pd.DataFrame:
    """Per state, protocol and arm: the mean over the lines (a line: the mean over
    its studies of the mean over their screens) of each metric, on the screens that
    every arm scored in every state, and the paired differences to ``V`` and to the
    start state with their line intervals."""
    screens = pd.concat(
        [pd.read_parquet(path) for path in sorted((out / "sl").rglob("*.parquet"))],
        ignore_index=True,
    )
    values = [*METRICS, MEAN_OF_FOUR]
    key = ["state", "protocol", "model_id", "study_id", "list_id"]
    screens = screens.dropna(subset=[MEAN_OF_FOUR])
    scored = screens.groupby(key[1:])["arm"].transform("size")
    full = screens["arm"].nunique() * screens["state"].nunique()
    screens = screens[scored == full]
    studies = screens.groupby(
        ["state", "protocol", "model_id", "study_id", "arm"], as_index=False
    )[values].mean()
    by_line = studies.groupby(["state", "protocol", "model_id", "arm"], as_index=False)[
        values
    ].mean()
    records = []
    spec = {"repeats": int(bootstrap["repeats"]), "seed": int(bootstrap["seed"])}
    wide = by_line.pivot(
        index="model_id", columns=["state", "protocol", "arm"], values=MEAN_OF_FOUR
    )
    for (state, protocol), part in by_line.groupby(["state", "protocol"]):
        for arm, mine in part.groupby("arm"):
            own = wide[state, protocol, arm]
            gain = (own - wide[state, protocol, "V"]).dropna().to_numpy()
            low, high = line_mean_interval(gain, **spec)
            # the same input at the start of training, on the lines of both states
            since = (own - wide[STATES[0], protocol, arm]).dropna().to_numpy()
            since_low, since_high = line_mean_interval(since, **spec)
            records.append({
                "state": state, "protocol": protocol, "arm": arm, "lines": len(mine),
                **mine[values].mean().to_dict(),
                "gain_over_V": float(gain.mean()), "gain_low": low, "gain_high": high,
                "gain_over_start": float(since.mean()), "start_low": since_low,
                "start_high": since_high,
            })  # fmt: skip
    return pd.DataFrame(records)


# -------------------------------------------------------------------------- run


def run(
    config: Mapping[str, Any], run_id: str, steps: Sequence[str], device: str,
    part: tuple[int, int] | None,
) -> Path:  # fmt: skip
    out = Path(config["output_root"]) / "representation_audit" / run_id
    if "extract" in steps:
        extract(config, out, device)
        write_json(out / "provenance.json", {"config": config, "git": git_revision()})
    if "geometry" in steps:
        geometry(config, out, device)
    if "geneeffect" in steps:
        geneeffect(config, out, device)
    if "responses" in steps:
        responses(config, out, device)
    if "sl" in steps:
        sl_within_lines(out, device, part or (0, 1))
        if part is None:
            sl_held_lines(config, out, device)
    if "report" in steps:
        from src.experiments.sl.representation_audit_report import write_report

        write_report(config, out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--steps", default=",".join(STEPS))
    parser.add_argument(
        "--shard", type=shard, help="the SL tasks I of N (no held lines)"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    steps = args.steps.split(",")
    unknown = sorted(set(steps) - set(STEPS))
    if unknown:
        parser.error(f"--steps: not steps: {unknown}")
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    out = run(load_config(args.config), args.run_id, steps, args.device, args.shard)
    print(f"representation audit: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
