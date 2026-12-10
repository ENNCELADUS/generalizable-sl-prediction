"""The ``static`` step of the GI pretraining (``gi_pretrain``; design
``docs/specs/2026-12-08-sl-second-order-pretraining-design.md`` §5.2 A and §5.3, plan
Task 10; both local): the static pair encoder trained on the GI tables of the
``sources`` step, its heads per ``static_variants`` (``s1`` opens Head S1's table only).

Each step draws one head (``train.head_ratio``; Heads S2a and S2b share S2 by their
rows) and a batch of its rows. An epoch is one pass over Head S1's rows, with the other
heads' batches in ratio. Losses (``loss``): S1 tail-Huber (``tau_static``); S2a/S2b the
same, weighted by ``c_orth`` (the ``weight`` column), times ``lambda_s2``; S3 3-class
cross entropy (``neg_gi``, ``bg``, ``pos_gi``; its table holds the degree-matched
background rows) times ``lambda_s3``; S4 MSE on the 64 response PCs times ``lambda_s4``.

- ``--holdout`` (seed 0): train on the rows with neither gene in the fixed holdout genes
  of the sources step and with no pair of the pair holdout (every head), early-stop on
  Head S1's loss over the rows of the pair holdout, and write
  ``static/<variant>/{epochs.json, manifest.json}``: the epoch count ``E*`` and the
  telemetry of the best epoch on those rows, and on the rows that touch a holdout gene
  (``gene_holdout``). The pair holdout (GI-definition design
  ``docs/specs/2026-12-10-sl-gi-definition-design.md`` §5.3, local) is a fixed
  ``train.pair_holdout_share`` of Head S1's pairs without a holdout gene, each with
  its rows of every study: both genes of such a pair have training rows.
- otherwise: train on every row for ``E*`` epochs and write
  ``static/<variant>/seed{s}/{keys.parquet, z_pair.npy, encoder.pt, manifest.json}``
  for the benchmark keys and the keys of sources C1 and C2.

The GI tables and the pair relations (memmapped) stay on the host; a batch moves its
rows. The gene sources move to the device whole, with one more row absent from every
source (an anchor key's gene A off the gene axis encodes as no gene)."""

from __future__ import annotations

import copy
import logging
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score
from torch import Tensor

from src.data.io import read_json, write_json, write_npy, write_parquet
from src.experiments.config import read_yaml
from src.experiments.sl.gi_pretrain import (
    base_payload,
    file_sha256,
    read_manifest,
    write_manifest,
)
from src.experiments.sl.gi_sources import HOLDOUT_SEED, stage_one_axis
from src.experiments.sl.second_order import KEY_COLUMNS, pair_keys
from src.model.sl_second_order import PAIR_WIDTH, StaticPairEncoder, tail_huber

log = logging.getLogger(__name__)

#: Head S3's logits in this order; its table's ``y`` is +1, 0 or -1.
S3_CLASS = {1.0: 0, 0.0: 1, -1.0: 2}  # neg_gi, bg, pos_gi
#: The dropouts ``StaticPairEncoder`` fixes (``train.dropout``, ``train.s4_dropout``).
DROPOUT, S4_DROPOUT = 0.1, 0.3

Sources = dict[str, tuple[Tensor, Tensor]]


@dataclass(frozen=True)
class Rows:
    """GI rows: gene positions on the axis, the row of each pair in
    ``relations.npy``, the target (S3: the class; S4: the 64 PCs) and the weight."""

    a: np.ndarray
    b: np.ndarray
    rel: np.ndarray
    y: np.ndarray
    weight: np.ndarray

    def take(self, index: np.ndarray) -> Rows:
        return Rows(*(getattr(self, f.name)[index] for f in fields(self)))


def key_lookup(keys: pd.DataFrame) -> Callable[[pd.DataFrame, str], np.ndarray]:
    """A function from pair keys (``KEY_COLUMNS``) to their rows in ``keys`` (the
    pair relations' keys); a key without a row raises ``ValueError``."""
    symbols = pd.Index(pd.unique(pd.concat([keys["gene_a"], keys["gene_b"]])))
    n = len(symbols)

    def code(frame: pd.DataFrame) -> np.ndarray:
        a = symbols.get_indexer(frame["gene_a"]).astype(np.int64)
        b = symbols.get_indexer(frame["gene_b"]).astype(np.int64)
        c = frame["combinatorial"].to_numpy(dtype=np.int64)
        return np.where((a < 0) | (b < 0), -1, (a * n + b) * 2 + c)

    index = pd.Index(code(keys))
    if not index.is_unique:
        raise ValueError("pair_relations/keys.parquet: duplicate keys")

    def rows(frame: pd.DataFrame, what: str) -> np.ndarray:
        found = index.get_indexer(code(frame))
        missing = found < 0
        if missing.any():
            raise ValueError(
                f"{what}: {int(missing.sum())} keys not in pair_relations/keys.parquet:"
                f" {frame.loc[missing, KEY_COLUMNS].head(5).values.tolist()}"
            )
        return found.astype(np.int64)

    return rows


def read_heads(
    root: Path,
    heads: Sequence[str],
    genes: Sequence[str],
    lookup: Callable[[pd.DataFrame, str], np.ndarray],
    holdout: frozenset[str] | None,
    s1_table: str = "S1",
    pair_share: float | None = None,
) -> tuple[dict[str, Rows], dict[str, Rows] | None]:
    """The training rows of each head (only its tables are opened; Head S1's is
    ``s1_table``) and, with a ``holdout``, Head S1's held rows: ``genes``, those that
    touch a holdout gene, and ``pairs``, those of a fixed ``pair_share`` of the other
    pairs (every head's training rows then have no holdout gene and no such pair)."""
    at = pd.Index(genes)
    tables = {}
    for head in heads:
        if head == "S4":
            frame = pd.read_parquet(
                root / "S4_keys.parquet", columns=["gene_a", "gene_b"]
            )
            y = np.load(root / "S4_residuals.npy").astype(np.float32)
            if len(y) != len(frame):
                raise ValueError(f"{root}: S4_residuals.npy and S4_keys.parquet differ")
            weight = np.ones(len(frame), dtype=np.float32)
        else:
            table = s1_table if head == "S1" else head
            frame = pd.read_parquet(
                root / f"{table}.parquet", columns=["gene_a", "gene_b", "y", "weight"]
            )
            weight = frame["weight"].to_numpy(dtype=np.float32)
            y = frame["y"].to_numpy(dtype=np.float32)
            if head == "S3":
                classes = frame["y"].map(S3_CLASS)
                if classes.isna().any():
                    raise ValueError(f"{root}/S3.parquet: y outside {sorted(S3_CLASS)}")
                y = classes.to_numpy(dtype=np.int64)
        a, b = at.get_indexer(frame["gene_a"]), at.get_indexer(frame["gene_b"])
        off = (a < 0) | (b < 0)
        if off.any():
            raise ValueError(f"{root}/{head}: {int(off.sum())} rows off the gene axis")
        rel = lookup(frame[["gene_a", "gene_b"]].assign(combinatorial=True), head)
        tables[head] = Rows(a.astype(np.int64), b.astype(np.int64), rel, y, weight)
    held = None
    if holdout is not None:
        is_held = np.isin(np.asarray(genes), sorted(holdout))
        held = {}
        for head, rows in tables.items():
            touch = is_held[rows.a] | is_held[rows.b]
            if head == "S1":
                held["genes"] = rows.take(touch)
            tables[head] = rows.take(~touch)
        pairs = np.unique(tables["S1"].a * len(genes) + tables["S1"].b)
        chosen = np.random.default_rng(HOLDOUT_SEED).choice(
            pairs, round(pair_share * len(pairs)), replace=False
        )
        for head, rows in tables.items():
            inside = np.isin(rows.a * len(genes) + rows.b, chosen)
            if head == "S1":
                held["pairs"] = rows.take(inside)
            tables[head] = rows.take(~inside)
        if not all(len(rows.y) for rows in held.values()):
            raise ValueError(f"{root}: a holdout of Head S1 without a row")
    empty = [head for head, rows in tables.items() if len(rows.y) == 0]
    if empty:
        raise ValueError(f"heads without a training row: {empty}")
    return tables, held


def head_weights(
    ratio: Mapping[str, float], rows: Mapping[str, int]
) -> dict[str, float]:
    """Each head's share of the steps: ``ratio`` per head, S2's split between S2a and
    S2b by their rows."""
    s2 = sum(count for head, count in rows.items() if head in ("S2a", "S2b"))
    return {
        head: ratio["S2"] * count / s2 if head in ("S2a", "S2b") else ratio[head]
        for head, count in rows.items()
    }


def head_schedule(
    weights: Mapping[str, float], steps: int, rng: np.random.Generator
) -> np.ndarray:
    """``steps`` head names in random order, each head's count its share of the
    weights (largest remainders round)."""
    names = list(weights)
    share = np.array([weights[h] for h in names], dtype=np.float64)
    exact = share / share.sum() * steps
    counts = np.floor(exact).astype(np.int64)
    counts[np.argsort(counts - exact)[: steps - counts.sum()]] += 1
    schedule = np.repeat(np.array(names), counts)
    rng.shuffle(schedule)
    return schedule


def batches(n: int, size: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """Batches of ``range(n)``, a new permutation at each pass."""
    while True:
        order = rng.permutation(n)
        for start in range(0, n, size):
            yield order[start : start + size]


def gene_sources(
    config: Mapping[str, Any], genes: Sequence[str], device: str
) -> Sources:
    """The embedding config's gene sources on the axis (``read_sources``), one more
    row absent from every source, on ``device``."""
    from src.experiments.sl.embedding import read_sources

    found = read_sources(read_yaml(Path(config["embedding"]))["gene_sources"], genes)
    return {
        name: (
            torch.from_numpy(
                np.vstack([vectors, np.zeros((1, vectors.shape[1]))]).astype(np.float32)
            ).to(device),
            torch.from_numpy(np.append(present, False)).to(device),
        )
        for name, (vectors, present) in found.items()
    }


def check_covered(sources: Sources, genes: Sequence[str], *at: np.ndarray) -> None:
    """Raise on a gene at the positions ``at`` (the absent row ``len(genes)`` aside)
    that no gene source has: its ``u`` would be 0, a silent zero gene."""
    covered = torch.stack([p for _, p in sources.values()]).any(0).cpu().numpy()
    used = np.unique(np.concatenate(at))
    bad = [genes[i] for i in used if i < len(genes) and not covered[i]]
    if bad:
        raise ValueError(
            f"{len(bad)} genes of the GI keys are in no gene source: {bad[:10]}"
        )


def encode(
    model: StaticPairEncoder,
    sources: Sources,
    relations: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    rel: np.ndarray,
) -> Tensor:
    device = next(model.parameters()).device
    ia, ib = torch.from_numpy(a).to(device), torch.from_numpy(b).to(device)
    pick = lambda i: {n: (v[i], p[i]) for n, (v, p) in sources.items()}  # noqa: E731
    e = torch.from_numpy(np.asarray(relations[rel], dtype=np.float32)).to(device)
    return model(pick(ia), pick(ib), e)


@torch.no_grad()
def apply(
    model: StaticPairEncoder,
    sources: Sources,
    relations: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    rel: np.ndarray,
    batch: int,
    head: str | None,
) -> np.ndarray:
    """``z_pair`` (``head`` None) or a head's output of each pair, in eval mode."""
    model.eval()
    parts = []
    for start in range(0, len(a), batch):
        s = slice(start, start + batch)
        z = encode(model, sources, relations, a[s], b[s], rel[s])
        parts.append((z if head is None else model.head(head, z)).float().cpu().numpy())
    return np.concatenate(parts)


def _huber(pred: Tensor, y: Tensor, loss: Mapping[str, float], weight: Tensor | None):
    return tail_huber(
        pred,
        y,
        tau=loss["tau_static"],
        delta=loss["delta"],
        sigma=loss["sigma"],
        alpha_neg=loss["alpha_neg"],
        alpha_pos=loss["alpha_pos"],
        w_max=loss["w_max"],
        weight=weight,
    )


def head_loss(
    model: StaticPairEncoder,
    head: str,
    z: Tensor,
    rows: Rows,
    index: np.ndarray,
    loss: Mapping[str, float],
) -> Tensor:
    out = model.head(head, z)
    y = torch.from_numpy(rows.y[index]).to(z.device)
    if head == "S3":
        return loss["lambda_s3"] * F.cross_entropy(out, y)
    if head == "S4":
        return loss["lambda_s4"] * F.mse_loss(out, y)
    weight = torch.from_numpy(rows.weight[index]).to(z.device)
    huber = _huber(out, y, loss, weight)
    return huber if head == "S1" else loss["lambda_s2"] * huber


def train_epoch(
    model: StaticPairEncoder,
    optimizer: torch.optim.Optimizer,
    sources: Sources,
    relations: np.ndarray,
    tables: Mapping[str, Rows],
    draws: Mapping[str, Iterator[np.ndarray]],
    schedule: np.ndarray,
    loss: Mapping[str, float],
) -> float:
    """One epoch; the mean step loss."""
    model.train()
    total = 0.0
    for head in schedule:
        index = next(draws[head])
        rows = tables[head]
        z = encode(
            model, sources, relations, rows.a[index], rows.b[index], rows.rel[index]
        )
        step = head_loss(model, head, z, rows, index, loss)
        optimizer.zero_grad()
        step.backward()
        optimizer.step()
        total += float(step.detach())
    return total / len(schedule)


def telemetry(
    pred: np.ndarray, y: np.ndarray, control: np.ndarray, tail: float
) -> dict[str, float]:
    """Head S1 on the holdout rows: Pearson, Spearman, the AUPRC of the SL tail
    (``y >= tail``) and the Spearman of the shuffled-pair control (each row scored
    with the partner gene and the relations of another holdout row: the part of the
    score that gene A alone carries)."""
    is_tail = y >= tail
    return {
        "pearson": float(pearsonr(pred, y)[0]),
        "spearman": float(spearmanr(pred, y)[0]),
        "tail_auprc": float(average_precision_score(is_tail, pred))
        if is_tail.any()
        else math.nan,
        "tail_rows": int(is_tail.sum()),
        "tail_share": float(is_tail.mean()),
        "shuffled_pair_control": float(spearmanr(control, y)[0]),
    }


def export_keys(
    config: Mapping[str, Any], sources: Path, genes: Sequence[str]
) -> pd.DataFrame:
    """The benchmark keys (labelled rows) and the keys of sources C1 and C2, sorted
    and unique; as ``pair_relations``, a key whose gene B, or whose gene A on a
    combinatorial key, is off the gene axis is left out."""
    labels = pd.read_parquet(
        config["labels"], columns=["gene_a", "gene_b", "design", "label"]
    )
    frames = [
        pair_keys(labels[labels["label"].notna()])[0],
        pd.read_parquet(sources / "C1.parquet", columns=KEY_COLUMNS),
        pd.read_parquet(sources / "C2.parquet", columns=["gene_a", "gene_b"]).assign(
            combinatorial=True
        ),
    ]
    keys = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates()
        .sort_values(KEY_COLUMNS, kind="mergesort")
        .reset_index(drop=True)
    )
    on_axis = keys["gene_b"].isin(genes) & (
        ~keys["combinatorial"] | keys["gene_a"].isin(genes)
    )
    return keys[on_axis].reset_index(drop=True)


def run(
    config: Mapping[str, Any], seed: int, variant: str, device: str, *, holdout: bool
) -> None:
    """The ``static`` step of ``variant`` (see the module docstring)."""
    heads = list(config["static_variants"][variant])
    train, loss = config["train"], config["loss"]
    fixed = (train["width"], train["dropout"], train["s4_dropout"])
    if fixed != (PAIR_WIDTH, DROPOUT, S4_DROPOUT):
        raise ValueError(
            f"train.width, dropout, s4_dropout: StaticPairEncoder fixes "
            f"{(PAIR_WIDTH, DROPOUT, S4_DROPOUT)}, not {fixed}"
        )
    out = Path(config["paths"]["out"])
    root, src, rel_root = (
        out / "static" / variant,
        out / "gi_sources",
        out / "pair_relations",
    )
    shared = base_payload(config, None)
    sources_manifest = read_manifest(src, shared)
    read_manifest(rel_root, shared)
    if not holdout:
        if not (root / "epochs.json").is_file():
            raise ValueError(
                f"{root}: no epochs.json (run the seed-0 --holdout step first)"
            )
        held_manifest = read_manifest(root, base_payload(config, 0))
        if held_manifest["heads"] != heads:
            raise ValueError(
                f"{root}: epochs.json of heads {held_manifest['heads']}, not {heads}"
            )
        if "gene_holdout" not in held_manifest:
            raise ValueError(
                f"{root}: epochs.json of the gene holdout, from before the holdout of "
                "pairs (run the seed-0 --holdout step again)"
            )
        epochs = int(read_json(root / "epochs.json")["epochs"])

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    genes = stage_one_axis(Path(config["paths"]["reporters"]))
    keys = pd.read_parquet(rel_root / "keys.parquet", columns=KEY_COLUMNS)
    relations = np.load(rel_root / "relations.npy", mmap_mode="r")
    if len(relations) != len(keys):
        raise ValueError(f"{rel_root}: relations.npy and keys.parquet differ")
    lookup = key_lookup(keys)
    if config["s1_tables"][variant] != "S1":
        # a table of the s1_tables step: written under this split, as S1.parquet
        derived = read_json(src / "s1_tables.json")
        if any(
            derived[key] != shared[key] for key in ("split_sha256", "excluded_lines")
        ):
            raise ValueError(f"{src}/s1_tables.json was written under another split")
    holdout_genes = frozenset(sources_manifest["holdout_genes"]) if holdout else None
    tables, held = read_heads(
        src,
        heads,
        genes,
        lookup,
        holdout_genes,
        config["s1_tables"][variant],
        train["pair_holdout_share"],
    )
    sources = gene_sources(config, genes, device)
    check_covered(
        sources,
        genes,
        *(
            x
            for rows in [*tables.values(), *(held or {}).values()]
            for x in (rows.a, rows.b)
        ),
    )
    widths = {
        h: 3 if h == "S3" else tables[h].y.shape[1] if h == "S4" else 1 for h in heads
    }
    dims = {name: int(v.shape[1]) for name, (v, _) in sources.items()}
    model = StaticPairEncoder(dims, int(relations.shape[1]), widths).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train["learning_rate"],
        weight_decay=train["weight_decay"],
    )
    batch = int(train["batch"])
    counts = {h: len(tables[h].y) for h in heads}
    weights = head_weights(train["head_ratio"], counts)
    steps = round(
        math.ceil(counts["S1"] / batch) * sum(weights.values()) / weights["S1"]
    )
    draws = {h: batches(counts[h], batch, rng) for h in heads}
    payload = base_payload(config, seed) | {
        "variant": variant,
        "heads": heads,
        "s1_table": config["s1_tables"][variant],
        "relations": str(rel_root),
        "relations_sha256": file_sha256(rel_root / "relations.npy"),
        "rows": counts,
        "head_weights": weights,
        "steps_per_epoch": steps,
    }

    def epoch() -> float:
        schedule = head_schedule(weights, steps, rng)
        return train_epoch(
            model, optimizer, sources, relations, tables, draws, schedule, loss
        )

    if holdout:
        stop = held["pairs"]
        y = torch.from_numpy(stop.y)
        best, best_state, history, waited = math.inf, None, [], 0
        for number in range(1, int(train["max_epochs"]) + 1):
            train_loss = epoch()
            pred = apply(
                model, sources, relations, stop.a, stop.b, stop.rel, batch, "S1"
            )
            held_loss = float(_huber(torch.from_numpy(pred), y, loss, None))
            history.append(
                {"epoch": number, "train_loss": train_loss, "holdout_loss": held_loss}
            )
            log.info(
                "static %s epoch %d: train %.4f, holdout %.4f",
                variant,
                number,
                train_loss,
                held_loss,
            )
            if held_loss < best:
                best, epochs, waited = held_loss, number, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                waited += 1
                if waited >= train["patience"]:
                    break
        model.load_state_dict(best_state)

        def measured(rows: Rows) -> dict[str, float]:
            pred = apply(
                model, sources, relations, rows.a, rows.b, rows.rel, batch, "S1"
            )
            shuffle = np.random.default_rng(seed).permutation(len(rows.y))
            control = apply(
                model,
                sources,
                relations,
                rows.a,
                rows.b[shuffle],
                rows.rel[shuffle],
                batch,
                "S1",
            )
            return telemetry(pred, rows.y, control, loss["tau_static"])

        record = {
            "epochs": epochs,
            "holdout_loss": best,
            **measured(stop),
            "holdout_rows": len(stop.y),
            "gene_holdout": {
                **measured(held["genes"]),
                "rows": len(held["genes"].y),
                "genes": len(holdout_genes),
            },
            "history": history,
        }
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "epochs.json", record)
        write_manifest(root, payload | record)
        log.info(
            "static %s holdout: E* = %d, spearman %.3f",
            variant,
            epochs,
            record["spearman"],
        )
        return

    train_loss = [epoch() for _ in range(epochs)]
    export = export_keys(config, src, genes)
    a = pd.Index(genes).get_indexer(export["gene_a"]).astype(np.int64)
    without_a = a < 0  # an anchor gene off the gene axis: the absent row
    a[without_a] = len(genes)
    b = pd.Index(genes).get_indexer(export["gene_b"]).astype(np.int64)
    check_covered(sources, genes, a, b)
    z = apply(
        model, sources, relations, a, b, lookup(export, "export keys"), batch, None
    )
    seed_root = root / f"seed{seed}"
    seed_root.mkdir(parents=True, exist_ok=True)
    write_parquet(seed_root / "keys.parquet", export)
    write_npy(seed_root / "z_pair.npy", z.astype(np.float32))
    torch.save(
        {
            "weights": {k: v.cpu() for k, v in model.state_dict().items()},
            "sources": dims,
            "relations": int(relations.shape[1]),
            "heads": widths,
        },
        seed_root / "encoder.pt",
    )
    write_manifest(
        seed_root,
        payload
        | {
            "epochs": epochs,
            "train_loss": train_loss,
            "keys": len(export),
            "keys_without_gene_a": int(without_a.sum()),
            "holdout": {
                k: held_manifest[k]
                for k in ("spearman", "pearson", "tail_auprc", "shuffled_pair_control")
            },
        },
    )
    log.info("static %s seed %d: %d keys", variant, seed, len(export))
