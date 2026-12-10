"""The ``context`` step of the second-order GI pretraining (plan Task 11; spec §5.2 B,
§5.3 "Stage 1B-Context", §5.4): the local-network context encoder trained on the
cross-line deviation of the training lines' continuous GI.

Rows: source C1 (the multi-line training studies of the benchmark) and source C2
(extra multi-line studies whose lines are all SL training lines, plan decision 6),
one row per screen. The target of a row on line ``c`` is ``Delta y = y -
y_bar(study, pair)``, the mean over the rows of the fit lines; a (study, pair) needs
two fit lines or more (else ``Delta y`` is 0 by construction) and is dropped
otherwise. The prediction is ``Delta y_hat = (weight[stratum] * Delta z_ctx).sum(-1)
+ bias[stratum]``, with ``Delta z_ctx`` from ``LocalNetworkContextEncoder.centred``.
The loss is ``tail_huber(Delta y_hat, Delta y; tau_context) + lambda_xline *
cross_line_rank`` over the line pairs of one (study, pair) whose ``y`` differs by
``loss.margin`` or more, or whose binary SL calls differ (the call decides). Rows are
drawn balanced per study, then line, then screen; rank pairs balanced per study.

A fixed share ``train.line_holdout_share`` of the lines with context rows, grouped by
patient (``HOLDOUT_SEED``: one set for every seed and variant), stops the training;
the checkpoint is the early-stopped one. Telemetry on the held-out lines:
``holdout_tail_spearman`` (Spearman of ``Delta y_hat`` and ``Delta y`` where
``|Delta y| >= tau_context``), ``holdout_cross_line_ordering`` (the share of rank
pairs with a held-out line that ``Delta y_hat`` orders right) and
``shuffled_line_control`` (the tail Spearman when each held-out row reads the node
table of the next held-out line: near the first value, the encoder does not read
its line).

Writes ``<paths.out>/context/<variant>/seed{s}/{encoder.pt, readout.pt,
manifest.json}``. ``gi_reg_batch`` gives the same loss on every training line for the
whole-model phase of stage two."""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from src.data.builders.gi_sources.common import GI_COLUMNS, guard_lines
from src.data.depmap import read_models
from src.data.io import read_json
from src.experiments.sl.gi_pretrain import (
    base_payload,
    file_sha256,
    load_config,
    read_manifest,
    write_manifest,
)
from src.experiments.sl.second_order import KEY_COLUMNS
from src.model.sl_second_order import (
    CONTEXT_WIDTH,
    STRATA,
    LocalNetworkContextEncoder,
    cross_line_rank,
    tail_huber,
)

#: A (study, pair): the unit whose fit-line mean is the target's zero.
GROUP = ["study", "gene_a", "gene_b", "combinatorial"]
#: The line holdout is one set for every seed and variant.
HOLDOUT_SEED = 0
#: Rows per forward pass when every row is scored.
CHUNK = 8192
LABEL_KEY = ["list_id", "gene_a", "gene_b", "model_id"]

log = logging.getLogger(__name__)


class Readout(nn.Module):
    """One linear readout of ``Delta z_ctx`` per stratum, without a bias (spec §5.3,
    ``v_k^T Delta z_ctx``: zero at the reference line): ``(weight[stratum] *
    dz).sum(-1)``."""

    def __init__(self) -> None:
        super().__init__()
        bound = 1.0 / math.sqrt(CONTEXT_WIDTH)
        self.weight = nn.Parameter(
            torch.empty(STRATA, CONTEXT_WIDTH).uniform_(-bound, bound)
        )

    def forward(self, dz: Tensor, stratum: Tensor) -> Tensor:
        return (self.weight[stratum] * dz).sum(-1)


def load_readout(root: Path, device: torch.device | str) -> Readout:
    """The pretrained readout of a ``context/<variant>/seed{s}`` root."""
    readout = Readout()
    readout.load_state_dict(torch.load(Path(root) / "readout.pt", map_location="cpu"))
    return readout.to(device)


def deviation(table: pd.DataFrame, holdout: Collection[str]) -> pd.DataFrame:
    """``table`` with ``holdout`` (the row's line is held out) and ``dy = y -`` the
    mean over the fit lines of its (study, pair) of each line's mean ``y`` over its
    screens; a (study, pair) with fewer
    than two fit lines is dropped, its held-out rows too."""
    held = table["model_id"].isin(set(holdout))
    # each fit line counts once: its screens are averaged first
    per_line = table[~held].groupby([*GROUP, "model_id"])["y"].mean()
    stats = (
        per_line.groupby(level=GROUP).agg(mean="mean", fit_lines="size").reset_index()
    )
    out = table.assign(holdout=held).merge(stats, on=GROUP, how="left")
    out = out[out["fit_lines"] >= 2]
    out = out.assign(dy=out["y"] - out["mean"]).drop(columns=["mean", "fit_lines"])
    return out.reset_index(drop=True)


def holdout_lines(
    lines: Sequence[str],
    patients: pd.Series,
    share: float,
    excluded: Collection[str],
) -> list[str]:
    """The held-out lines: whole patients (``patients``: line -> patient) drawn in a
    fixed order (``HOLDOUT_SEED``) until ``share`` of ``lines`` (at least one) is
    held out. Raises on an ``excluded`` (validation or test) line or a line without a
    patient."""
    lines = sorted(set(lines))
    bad = sorted(set(lines) & set(excluded))
    if bad:
        raise ValueError(f"validation or test line(s) among the context lines: {bad}")
    missing = [m for m in lines if m not in patients.index]
    if missing:
        raise ValueError(
            f"{len(missing)} context line(s) without a patient: {missing[:5]}"
        )
    patient = patients.reindex(lines)
    groups = sorted(patient.unique())
    target = max(1, round(share * len(lines)))
    held: list[str] = []
    for i in np.random.default_rng(HOLDOUT_SEED).permutation(len(groups)):
        if len(held) >= target:
            break
        held += patient.index[patient == groups[i]].tolist()
    return sorted(held)


def rank_pairs(table: pd.DataFrame, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Row positions ``(high, low)`` of the line pairs of one (study, pair): two rows
    on different lines where ``high`` carries the SL call and ``low`` does not, or
    else ``y[high] - y[low] >= margin`` and the calls do not say the opposite."""
    group = table.groupby(GROUP, sort=False).ngroup().to_numpy()
    frame = pd.DataFrame({"g": group, "i": np.arange(len(table))})
    both = frame.merge(frame, on="g", suffixes=("_hi", "_lo"))
    i, j = both["i_hi"].to_numpy(), both["i_lo"].to_numpy()
    y = table["y"].to_numpy(dtype=np.float64)
    call = table["call"].to_numpy(dtype=np.float64)
    line = table["model_id"].to_numpy()
    flip = (call[i] == 1) & (call[j] == 0)
    against = (call[i] == 0) & (call[j] == 1)
    keep = (line[i] != line[j]) & (flip | ((y[i] - y[j] >= margin) & ~against))
    return i[keep], j[keep]


def balanced_weights(table: pd.DataFrame) -> np.ndarray:
    """Draw probabilities of the rows: each study alike, then each line of a study,
    each screen (``list_id``) of a line, each row of a screen."""
    lines = table.groupby("study")["model_id"].transform("nunique")
    screens = table.groupby(["study", "model_id"])["list_id"].transform("nunique")
    rows = table.groupby(["study", "model_id", "list_id"])["y"].transform("size")
    p = 1.0 / (lines * screens * rows).to_numpy(dtype=np.float64)
    return p / p.sum()


def pair_weights(table: pd.DataFrame, high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Draw probabilities of the rank pairs: each study alike, and inside a study a
    pair weighs ``1 / (screens of its high line x screens of its low line)``, so a
    line with many screens does not count more."""
    screens = table.groupby(["study", "model_id"])["list_id"].transform("nunique")
    screens = screens.to_numpy(dtype=np.float64)
    w = 1.0 / (screens[high] * screens[low])
    study = table["study"].to_numpy()[high]
    p = w / pd.Series(w).groupby(study).transform("sum").to_numpy()
    return p / p.sum()


def context_lines(config: Mapping[str, Any]) -> list[str]:
    """The lines of the C1 and C2 rows."""
    sources = Path(config["paths"]["out"]) / "gi_sources"
    ids = [
        pd.read_parquet(sources / f"{name}.parquet", columns=["model_id"])["model_id"]
        for name in ("C1", "C2")
    ]
    return sorted(set(pd.concat(ids)))


def context_table(config: Mapping[str, Any]) -> pd.DataFrame:
    """The C1 rows with their SL call (``call``, from the labels) and the C2 rows
    (one screen per study and line, combinatorial, no call); raises on a row whose
    line is not an SL training line of the sources step."""
    sources = Path(config["paths"]["out"]) / "gi_sources"
    training = read_manifest(sources, base_payload(config, None))["training_lines"]
    c1 = pd.read_parquet(sources / "C1.parquet")
    labels = pd.read_parquet(config["labels"], columns=[*LABEL_KEY, "label"])
    labels = labels[labels["label"].notna()].drop_duplicates()
    c1 = c1.merge(
        labels.rename(columns={"label": "call"}),
        on=LABEL_KEY,
        how="left",
        validate="m:1",
    )
    if c1["call"].isna().any():
        raise ValueError(
            f"{int(c1['call'].isna().sum())} C1 rows: no label in {config['labels']}"
        )
    c2 = pd.read_parquet(sources / "C2.parquet")[GI_COLUMNS]
    c2 = c2.assign(
        list_id=c2["study"] + "|" + c2["model_id"], combinatorial=True, call=np.nan
    )
    table = pd.concat([c1, c2], ignore_index=True)
    table["call"] = table["call"].astype(np.float64)
    outside = sorted(set(table["model_id"]) - set(training))
    if outside:
        raise ValueError(
            f"context rows on lines outside the SL training lines: {outside[:5]}"
        )
    return table


def _lookup(keys: pd.DataFrame, wanted: pd.DataFrame, where: str) -> np.ndarray:
    """The position in ``keys`` of each row of ``wanted`` (``KEY_COLUMNS``); raises
    on a row that is not there."""
    index = pd.Series(
        np.arange(len(keys), dtype=np.int64),
        index=pd.MultiIndex.from_frame(keys[KEY_COLUMNS]),
    )
    found = index.reindex(pd.MultiIndex.from_frame(wanted[KEY_COLUMNS]))
    lost = found.isna().to_numpy()
    if lost.any():
        raise ValueError(
            f"{int(lost.sum())} context keys are not in the {where}: "
            f"{wanted[lost].head(5).values.tolist()}"
        )
    return found.to_numpy(dtype=np.int64)


@dataclass
class Inputs:
    """Everything one forward pass of the context step reads, on one device. The
    key arrays hold the keys of the rows only (``row_key`` indexes them)."""

    table: pd.DataFrame  # the rows, ``deviation``'s columns
    rel: Tensor  # (keys, 13)
    nodes: Tensor  # (keys, 16) gene positions, len(genes) = no gene
    roles: Tensor  # (keys, 16)
    mask: Tensor  # (keys, 16) True: a node
    stratum: Tensor  # (keys,)
    z_pair: Tensor | None  # (keys, 64)
    u_pca: Tensor  # (genes + 1, 64), the last row 0
    values: Tensor  # (lines, genes + 1, 35) float16, the node tables
    row_key: Tensor  # (rows,)
    row_line: Tensor  # (rows,)
    target: Tensor  # (rows,) dy
    holdout: np.ndarray  # (rows,) bool
    pairs: tuple[np.ndarray, np.ndarray]  # rank pairs (high, low)
    stage1a: bool
    slots: str

    def node_values(self, rows: Tensor, lines: Tensor | None = None) -> Tensor:
        """(rows, 16, 35) float32: the node-table rows of each row's nodes on its
        line (or ``lines``); columns 2-34 are 0 without stage one's inputs."""
        line = self.row_line[rows] if lines is None else lines
        out = self.values[line[:, None], self.nodes[self.row_key[rows]]].float()
        if not self.stage1a:
            out[..., 2:] = 0.0
        return out

    def predict(
        self,
        encoder: nn.Module,
        readout: Readout,
        rows: Tensor,
        lines: Tensor | None = None,
        values: Tensor | None = None,
    ) -> Tensor:
        """``values`` (rows, 16, 35): node values in place of ``node_values``."""
        key = self.row_key[rows]
        dz = encoder.centred(
            self.u_pca[self.nodes[key]],
            self.node_values(rows, lines) if values is None else values,
            self.roles[key],
            self.mask[key],
            None if self.z_pair is None else self.z_pair[key],
            self.rel[key],
            self.stratum[key],
        )
        return readout(dz, self.stratum[key])


def load_inputs(
    config: Mapping[str, Any],
    seed: int,
    variant: str,
    holdout: Collection[str],
    device: torch.device,
) -> Inputs:
    """The context rows (``holdout``: the held-out lines) and the relations, node
    slots, gene PCA, node tables of ``seed`` and, for a variant with a static table,
    its ``z_pair`` of ``seed``. Raises on a seed or split mismatch of an artifact, a
    context key outside the relations or the static table, a gene axis that differs
    between artifacts, or a line without a node table."""
    spec = config["context_variants"][variant]
    out = Path(config["paths"]["out"])
    payload = base_payload(config, seed)
    table = deviation(context_table(config), holdout)

    relations = out / "pair_relations"
    read_manifest(relations, base_payload(config, None))
    keys = pd.read_parquet(relations / "keys.parquet")
    used, row_key = np.unique(
        _lookup(keys, table, "pair relations"), return_inverse=True
    )
    slots = "reporters" if spec["stage1a_inputs"] else "string"
    with np.load(relations / f"nodes_{slots}.npz", allow_pickle=False) as stored:
        genes = stored["genes"].astype(str).tolist()
        nodes, roles, mask = (stored[k][used] for k in ("nodes", "roles", "mask"))
    with np.load(out / "node_tables" / "gene_pca.npz", allow_pickle=False) as stored:
        pca_genes = stored["genes"].astype(str).tolist()
        pcs = stored["values"].astype(np.float32)
    tables = out / "node_tables" / f"seed{seed}"
    read_manifest(tables, payload)
    if not genes == pca_genes == read_json(tables / "genes.json"):
        raise ValueError("the node slots, gene PCA and node tables differ in genes")
    values = np.load(tables / "values.npy")
    if values.shape[1] != len(genes) + 1:
        raise ValueError(
            f"node tables: {values.shape[1]} gene rows, not {len(genes) + 1}"
        )
    line_at = pd.Series(
        range(len(lines := read_json(tables / "lines.json"))), index=lines
    )
    missing = sorted(set(table["model_id"]) - set(lines))
    if missing:
        raise ValueError(
            f"{len(missing)} context lines have no node table: {missing[:5]}"
        )

    z_pair = None
    if spec["static"] is not None:
        static = out / "static" / spec["static"] / f"seed{seed}"
        built = read_manifest(static, payload)["relations_sha256"]
        if built != file_sha256(relations / "relations.npy"):
            raise ValueError(f"{static} was built on other pair relations")
        at = _lookup(
            pd.read_parquet(static / "keys.parquet"),
            keys.iloc[used],
            f"static pair table {static}",
        )
        z_pair = torch.from_numpy(
            np.load(static / "z_pair.npy", mmap_mode="r")[at].copy()
        )

    def put(array: np.ndarray, dtype: torch.dtype) -> Tensor:
        return torch.as_tensor(np.asarray(array), dtype=dtype, device=device)

    return Inputs(
        table=table,
        rel=put(
            np.load(relations / "relations.npy", mmap_mode="r")[used], torch.float32
        ),
        nodes=put(nodes, torch.long),
        roles=put(roles, torch.long),
        mask=put(mask, torch.bool),
        stratum=put(keys["stratum"].to_numpy()[used], torch.long),
        z_pair=None if z_pair is None else z_pair.to(device),
        u_pca=put(
            np.vstack([pcs, np.zeros((1, pcs.shape[1]), np.float32)]), torch.float32
        ),
        values=put(values, torch.float16),
        row_key=put(row_key, torch.long),
        row_line=put(line_at[table["model_id"]].to_numpy(), torch.long),
        target=put(table["dy"].to_numpy(), torch.float32),
        holdout=table["holdout"].to_numpy(dtype=bool),
        pairs=rank_pairs(table, float(config["loss"]["margin"])),
        stage1a=bool(spec["stage1a_inputs"]),
        slots=slots,
    )


def _batch_loss(
    encoder: nn.Module,
    readout: Readout,
    inputs: Inputs,
    rows: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    loss: Mapping[str, Any],
    values: Callable[[Tensor], Tensor] | None = None,
) -> Tensor:
    """tail-Huber on ``rows`` plus ``lambda_xline`` times the rank loss of the pairs
    ``(high, low)`` (none: no rank term), in one forward pass. ``values``: None, or
    the node values of the rows read (``Inputs.predict``) as a function of them."""
    device = inputs.target.device
    every = torch.as_tensor(np.concatenate([rows, high, low]), device=device)
    pred = inputs.predict(
        encoder, readout, every, values=None if values is None else values(every)
    )
    n, m = len(rows), len(high)
    value = tail_huber(
        pred[:n],
        inputs.target[every[:n]],
        tau=loss["tau_context"],
        delta=loss["delta"],
        sigma=loss["sigma"],
        alpha_neg=loss["alpha_neg"],
        alpha_pos=loss["alpha_pos"],
        w_max=loss["w_max"],
    )
    if m:
        value = value + loss["lambda_xline"] * cross_line_rank(
            pred[n : n + m], pred[n + m :]
        )
    return value


class _Sampler:
    """Balanced draws of the fit rows and of the rank pairs between fit lines."""

    def __init__(self, inputs: Inputs, batch: int, seed: int) -> None:
        fit = np.flatnonzero(~inputs.holdout)
        if not len(fit):
            raise ValueError("context step: no fit row")
        self.rows, self.row_p = fit, balanced_weights(inputs.table.iloc[fit])
        high, low = inputs.pairs
        both = ~inputs.holdout[high] & ~inputs.holdout[low]
        self.high, self.low = high[both], low[both]
        self.pair_p = (
            pair_weights(inputs.table, self.high, self.low) if len(self.high) else None
        )
        self.batch, self.rng = batch, np.random.default_rng(seed)

    def draw(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows = self.rng.choice(self.rows, self.batch, p=self.row_p)
        if self.pair_p is None:
            return rows, np.empty(0, np.int64), np.empty(0, np.int64)
        at = self.rng.choice(len(self.high), self.batch, p=self.pair_p)
        return rows, self.high[at], self.low[at]


def gi_reg_batch(
    root: Path, seed: int, device: torch.device | str
) -> Callable[[LocalNetworkContextEncoder, Readout], Tensor]:
    """The GI regularisation loss of the whole-model phase of stage two (plan Task 12).

    ``root`` is a context step output (``context/<variant>/seed{seed}``); its manifest
    gives the gi_pretrain config, whose artifacts (C1 and C2 rows, relations, node
    tables of ``seed``, static table) are read here, on every SL training line (no
    holdout). Raises on a seed or split mismatch. Returns ``loss_of(encoder,
    readout) -> Tensor`` (a scalar): one balanced batch (``train.batch`` rows and rank
    pairs, a new draw per call) of ``tail_huber + lambda_xline * cross_line_rank``
    through the ``encoder`` and ``readout`` given at call time, so that the gradient
    reaches the live stage-two encoder; the caller sets their train or eval mode and
    their device (``device``). ``load_readout(root, device)`` gives the pretrained
    readout. Stage two adds ``gi_weight * loss_of(encoder, readout)``."""
    manifest = read_json(Path(root) / "manifest.json")
    config = load_config(Path(manifest["gi_config"]))
    read_manifest(root, base_payload(config, seed))
    inputs = load_inputs(config, seed, manifest["variant"], (), torch.device(device))
    sampler = _Sampler(inputs, int(config["train"]["batch"]), seed)
    loss = config["loss"]

    def loss_of(encoder: LocalNetworkContextEncoder, readout: Readout) -> Tensor:
        return _batch_loss(encoder, readout, inputs, *sampler.draw(), loss)

    return loss_of


@torch.no_grad()
def _predict_all(
    encoder: nn.Module, readout: Readout, inputs: Inputs, lines: Tensor | None = None
) -> np.ndarray:
    encoder.eval()
    readout.eval()
    rows = torch.arange(len(inputs.target), device=inputs.target.device)
    parts = [
        inputs.predict(encoder, readout, r, None if lines is None else lines[r])
        for r in rows.split(CHUNK)
    ]
    return torch.cat(parts).cpu().numpy()


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan")
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def _holdout_loss(pred: np.ndarray, inputs: Inputs, high, low, loss) -> float:
    held = inputs.holdout
    target = inputs.target.cpu()
    value = tail_huber(
        torch.from_numpy(pred[held]),
        target[held],
        tau=loss["tau_context"],
        delta=loss["delta"],
        sigma=loss["sigma"],
        alpha_neg=loss["alpha_neg"],
        alpha_pos=loss["alpha_pos"],
        w_max=loss["w_max"],
    )
    if len(high):
        value = value + loss["lambda_xline"] * cross_line_rank(
            torch.from_numpy(pred[high]), torch.from_numpy(pred[low])
        )
    return float(value)


def held_out_lines(config: Mapping[str, Any]) -> list[str]:
    """The held-out lines of the context rows (``holdout_lines``), after the guard
    against a validation or test line or a patient sibling of one."""
    paths = config["paths"]
    lines = context_lines(config)
    guard_lines(
        lines, Path(config["split"]), Path(paths["model"]), Path(config["identities"])
    )
    patients = read_models(Path(paths["model"]), Path(config["identities"]))[
        "patient_id"
    ]
    return holdout_lines(
        lines,
        patients,
        float(config["train"]["line_holdout_share"]),
        base_payload(config, None)["excluded_lines"],
    )


def run(config: Mapping[str, Any], seed: int, variant: str, device: str) -> None:
    """Train the context encoder and its readout of ``variant`` at ``seed``, stop on
    the held-out lines, and write ``context/<variant>/seed{seed}/``."""
    if variant not in config["context_variants"]:
        raise ValueError(f"context variants: {sorted(config['context_variants'])}")
    spec = config["context_variants"][variant]
    train, loss = config["train"], config["loss"]
    out = Path(config["paths"]["out"])
    payload = base_payload(config, seed)
    held = held_out_lines(config)
    dev = torch.device(device)
    inputs = load_inputs(config, seed, variant, held, dev)
    if not inputs.holdout.any():
        raise ValueError(
            f"no context row on the held-out lines {held}: nothing to stop on"
        )
    high, low = inputs.pairs
    with_held = inputs.holdout[high] | inputs.holdout[low]
    held_high, held_low = high[with_held], low[with_held]

    torch.manual_seed(seed)
    encoder = LocalNetworkContextEncoder(
        inputs.values.shape[-1], inputs.rel.shape[1], static=inputs.z_pair is not None
    ).to(dev)
    readout = Readout().to(dev)
    optimizer = torch.optim.AdamW(
        [*encoder.parameters(), *readout.parameters()],
        lr=float(train["learning_rate"]),
        weight_decay=float(train["weight_decay"]),
    )
    sampler = _Sampler(inputs, int(train["batch"]), seed)
    steps = max(1, math.ceil(len(sampler.rows) / int(train["batch"])))
    history: list[float] = []
    best, best_epoch, stale = None, -1, 0
    for epoch in range(int(train["max_epochs"])):
        encoder.train()
        readout.train()
        for _ in range(steps):
            optimizer.zero_grad()
            _batch_loss(encoder, readout, inputs, *sampler.draw(), loss).backward()
            optimizer.step()
        pred = _predict_all(encoder, readout, inputs)
        history.append(_holdout_loss(pred, inputs, held_high, held_low, loss))
        log.info("context %s seed %d epoch %d: holdout loss %.4f",
                 variant, seed, epoch, history[-1])  # fmt: skip
        if best is None or history[-1] < history[best_epoch]:
            best = copy.deepcopy((encoder.state_dict(), readout.state_dict()))
            best_epoch, stale = epoch, 0
        else:
            stale += 1
            if stale >= int(train["patience"]):
                break
    encoder.load_state_dict(best[0])
    readout.load_state_dict(best[1])

    pred = _predict_all(encoder, readout, inputs)
    dy = inputs.target.cpu().numpy()
    tail = inputs.holdout & (np.abs(dy) >= float(loss["tau_context"]))
    # each held-out line reads the node table of the next held-out line
    line_codes = inputs.row_line.cpu().numpy()
    held_codes = np.unique(line_codes[inputs.holdout])
    swap = dict(zip(held_codes, np.roll(held_codes, 1)))
    shuffled = np.where(
        inputs.holdout, [swap.get(c, c) for c in line_codes], line_codes
    )
    shuffled_pred = _predict_all(
        encoder, readout, inputs, torch.as_tensor(shuffled, device=dev)
    )
    table = inputs.table
    telemetry = {
        "holdout_tail_spearman": _spearman(pred[tail], dy[tail]),
        "holdout_cross_line_ordering": float((pred[held_high] > pred[held_low]).mean())
        if len(held_high)
        else float("nan"),
        "shuffled_line_control": _spearman(shuffled_pred[tail], dy[tail]),
        "holdout_loss": history,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "rows": {"fit": len(sampler.rows), "holdout": int(inputs.holdout.sum())},
        "holdout_tail_rows": int(tail.sum()),
        "rank_pairs": {"fit": len(sampler.high), "holdout": len(held_high)},
        "keys": len(inputs.rel),
        "studies": int(table["study"].nunique()),
        "lines": {"fit": int(table.loc[~table["holdout"], "model_id"].nunique()),
                  "holdout": int(table.loc[table["holdout"], "model_id"].nunique())},
        "sources": {k: int(v) for k, v in table["source"].value_counts().items()},
    }  # fmt: skip
    root = out / "context" / variant / f"seed{seed}"
    root.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "weights": {k: v.cpu() for k, v in encoder.state_dict().items()},
            "kwargs": {
                "node_inputs": int(inputs.values.shape[-1]),
                "relations": int(inputs.rel.shape[1]),
                "static": inputs.z_pair is not None,
            },
        },
        root / "encoder.pt",
    )
    torch.save(
        {"weight": readout.weight.detach().cpu()},
        root / "readout.pt",
    )
    write_manifest(
        root,
        payload
        | {
            "variant": variant,
            "static": spec["static"],
            "static_root": None
            if spec["static"] is None
            else str(out / "static" / spec["static"] / f"seed{seed}"),
            "stage1a_inputs": inputs.stage1a,
            "slots": inputs.slots,
            "relations": str(out / "pair_relations"),
            "node_tables": str(out / "node_tables"),
            "gi_config": config["path"],
            "holdout_lines": held,
            "holdout_seed": HOLDOUT_SEED,
            "telemetry": telemetry,
        },
    )
    log.info("context %s seed %d: %s", variant, seed, telemetry)
