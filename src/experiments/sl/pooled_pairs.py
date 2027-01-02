"""Table II. Pool saved SL observations across screens and lines per split."""

import argparse
import hashlib
import json
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.io import write_json, write_parquet
from src.eval.metrics import average_precision
from src.experiments.sl.benchmark_baselines import (
    HEADLINE,
    LIST_KEYS,
    METRICS,
    TOP,
    positive_ranks,
    strata,
    study_lists,
)
from src.experiments.sl.conditional import KEYS, training_rows

SPLIT = Path("configs/benchmarks/cell_line_sl_split.json")
SPLIT_SHA = "2b059c375ce46584e0bf76dec6a8f1c9529bfba821ade004913dfdb4dd1abfa9"
GROUP_SHA = "328afe798a9e85cc0a6e7a56bb3702edaa85db0c8101e7b730e32db45bab6a0c"
LABELS_SHA = "268edf40fefb19709c63d4a97dca4e517313fc38be3a5f31e26d2305c34b1fdd"
POOLS = ["all", "study_seen", "study_new", "global_seen", "global_new"]
VALUES = ["auprc", *METRICS, "four_metric_mean"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def benchmark(rows):
    """Retain every genetic observation, including repeats and single-class screens."""
    training = rows[training_rows(study_lists(rows))]
    held = rows[rows.split.isin(["val", "test"]) & (rows.condition == HEADLINE)].copy()
    group = strata(training, held)
    held["study_seen"] = np.isin(group, ["seen_agree", "seen_flip"])
    held["study_new"] = group == "new_pair"
    # One vocabulary for all splits. Encode unordered pairs without string joins.
    a, b = pd.factorize(pd.concat([rows.gene_a, rows.gene_b]))[0].reshape(2, -1)
    if min(a.min(), b.min()) < 0:
        raise ValueError("Missing gene symbol")
    pairs = pd.Series(
        np.minimum(a, b) * (max(a.max(), b.max()) + 1) + np.maximum(a, b),
        index=rows.index,
    )
    held["global_seen"] = pairs.loc[held.index].isin(pairs.loc[training.index])
    held["global_new"] = held.study_new & ~held.global_seen
    held["all"] = True
    return held.reset_index(drop=True)


def pooled(label, score):
    """Use Table I tie handling and top-decile normalization on one pooled list."""
    if not np.isfinite(score).all() or not np.isin(label, [0, 1]).all():
        raise ValueError("Expected binary labels and complete finite scores")
    rate = label.mean()
    if not 0 < rate < 1:
        raise ValueError("Pooled list needs both classes")
    credit, gain, percentile = positive_ranks(label, score)
    ap = average_precision(label, score)
    result = dict(
        auprc=ap,
        auprc_corrected=(ap - rate) / (1 - rate),
        auroc=percentile.mean(),
        recall_top10=credit.sum() / min(label.sum(), TOP * len(label)),
        ndcg_top10=gain.sum(),
    )
    result["four_metric_mean"] = np.mean([result[k] for k in METRICS])
    return result


def auc_blocks(label, score, line):
    """Count positive-negative wins by line pair for exact pooled AUROC resampling."""
    n = int(line.max()) + 1
    pos = line[label == 1]
    wins = np.zeros((n, n))
    for j in range(n):
        neg = np.sort(score[(label == 0) & (line == j)])
        v = score[label == 1]
        credit = (np.searchsorted(neg, v) + np.searchsorted(neg, v, side="right")) / 2
        wins[:, j] = np.bincount(pos, weights=credit, minlength=n)
    return wins


def intervals(lines, label, blocks):
    """Paired cluster bootstrap of differences in seed-mean pooled AUROC from the
    first model of ``blocks``."""
    base = next(iter(blocks.values()))
    n = int(lines.max()) + 1
    weights = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=2000)
    denom = (weights @ np.bincount(lines[label == 1], minlength=n)) * (
        weights @ np.bincount(lines[label == 0], minlength=n)
    )
    ok = denom > 0
    for arm, block in blocks.items():
        diff = block - base
        values = ((weights[ok] @ diff) * weights[ok]).sum(axis=1) / denom[ok]
        low, high = np.quantile(values, [0.025, 0.975])
        yield dict(
            arm=arm,
            delta=diff.sum() / (label.sum() * (len(label) - label.sum())),
            low=low,
            high=high,
            valid_draws=len(values),
            lines=n,
        )


def screens(held, idx):
    """Rows of each screen of a pool that holds both classes there, by screen key."""
    part = held.iloc[idx]
    return {
        key: idx[rows]
        for key, rows in part.groupby(LIST_KEYS).indices.items()
        if part.label.iloc[rows].nunique() == 2
    }


def aligned(path, held, column="score"):
    scores = pd.read_parquet(
        path,
        columns=[*KEYS, column],
        filters=[("model_id", "in", held.model_id.unique().tolist())],
    )
    index = pd.MultiIndex.from_frame(held[KEYS])
    values = (
        scores.set_index(KEYS, verify_integrity=True)[column]
        .reindex(index)
        .to_numpy(float)
    )
    if not np.isfinite(values).all():
        raise ValueError(f"Missing or invalid prediction in {path}")
    return values


def run(root, out, unified):
    """Read the exact benchmark and scores saved by the three unified fits."""
    arms = {arm: arm for arm in unified}
    start = datetime.now(timezone.utc).isoformat()
    source = root / "unified" / f"{unified[0]}_seed0" / "rows.parquet"
    if digest(SPLIT) != SPLIT_SHA or digest(SPLIT.with_suffix(".csv")) != GROUP_SHA:
        raise ValueError("Table II requires the reviewed 2026-12-13 split")
    rows_sha = digest(source)
    labels_sha = digest(Path("data/sl_studies/benchmark_v2/labels.parquet"))
    if labels_sha != LABELS_SHA:
        raise ValueError("Table II requires the 2027-01-02 label rebuild")
    rows = pd.read_parquet(source)
    counts = rows.groupby("split").size().to_dict()
    fit_count = int(training_rows(study_lists(rows)).sum())
    held = benchmark(rows)
    del rows
    side = pd.read_csv(SPLIT.with_suffix(".csv"))
    without = set(
        side.loc[
            (side.split == "test") & (side.group == "without_geneeffect"), "model_id"
        ]
    )
    if len(without) != 3:
        raise ValueError("Unexpected test subgroup")
    out.mkdir(parents=True, exist_ok=False)
    write_parquet(out / "observations.parquet", held)
    partitions = {}
    coverage = []
    for name, mask in [
        ("val", held.split == "val"),
        ("test", held.split == "test"),
        (
            "test_without_geneeffect",
            (held.split == "test") & held.model_id.isin(without),
        ),
    ]:
        for pool in POOLS:
            part = held[mask & held[pool]]
            if part.empty or part.label.nunique() < 2:
                raise ValueError(f"Undefined pool {name} {pool}")
            partitions[name, pool] = part.index.to_numpy()
            sizes = part.groupby(LIST_KEYS).label.nunique()
            coverage.append(
                dict(
                    side=name,
                    pool=pool,
                    rows=len(part),
                    positives=part.label.sum(),
                    prevalence=part.label.mean(),
                    lines=part.model_id.nunique(),
                    studies=part.study_id.nunique(),
                    screens=len(sizes),
                    single_class_screens=(sizes == 1).sum(),
                    largest_line_share=part.model_id.value_counts(normalize=True).max(),
                )
            )
    pd.DataFrame(coverage).to_csv(out / "coverage.csv", index=False)
    held.groupby(
        LIST_KEYS + ["study_seen", "study_new", "global_seen", "global_new"]
    ).label.agg(["size", "sum"]).to_csv(out / "screen_counts.csv")
    y = held.label.to_numpy()
    lists = {key: screens(held, idx) for key, idx in partitions.items()}
    results = []
    within = []
    sources = []
    blocks = {key: {} for key in partitions}
    for arm in arms:
        for seed in range(3):
            rid = f"{arm}_seed{seed}"
            folder = root / "unified" / rid
            m = json.loads((folder / "metrics.json").read_text())
            cfg = json.loads((folder / "run_config.json").read_text())["config"]
            if (
                m["run_id"] != rid
                or m.get("validation_only")
                or cfg["seed"] != seed
                or m["provenance"]["split_sha256"] != SPLIT_SHA
                or cfg["ranking_unit"] != "line_study"
                or m["provenance"]["labels_sha256"] != labels_sha
                or m["counts"]["training_rows"] != fit_count
                or m["provenance"]["files"]["rows.parquet"] != rows_sha
                or digest(folder / "rows.parquet") != rows_sha
                or not cfg["bulk_training_lines"]
                or any(m["counts"]["rows"][s] != n for s, n in counts.items())
            ):
                raise ValueError(f"Run or split mismatch in {rid}")
            path = folder / "scores/embedding.parquet"
            if digest(path) != m["provenance"]["files"]["scores/embedding.parquet"]:
                raise ValueError(f"Score digest mismatch in {rid}")
            pred = aligned(path, held, "pooled_score")
            sources.append(dict(run=rid, sha256=digest(path), **m["provenance"]))
            for key, idx in partitions.items():
                side_name, pool = key
                values = pooled(y[idx], pred[idx])
                results.append(
                    dict(side=side_name, pool=pool, arm=arm, seed=seed, **values)
                )
                lines = pd.factorize(held.model_id.iloc[idx])[0]
                wins = auc_blocks(y[idx], pred[idx], lines)
                blocks[key][arm] = blocks[key].get(arm, 0) + wins / 3
                # The same metrics with no comparison between screens.
                for screen, rows in lists[key].items():
                    within.append(
                        dict(
                            side=side_name,
                            pool=pool,
                            arm=arm,
                            seed=seed,
                            **dict(zip(LIST_KEYS, screen)),
                            rows=len(rows),
                            positives=y[rows].sum(),
                            **pooled(y[rows], pred[rows]),
                        )
                    )
            print(rid, flush=True)
    scores = pd.DataFrame(results)
    scores.to_csv(out / "seeds.csv", index=False)
    pd.DataFrame(within).to_csv(out / "screens.csv", index=False)
    groups = scores.groupby(["side", "pool", "arm"])[VALUES]
    groups.mean().join(groups.std().add_suffix("_sd")).to_csv(out / "scores.csv")
    contrasts = []
    for (side_name, pool), data in blocks.items():
        idx = partitions[side_name, pool]
        lines = pd.factorize(held.model_id.iloc[idx])[0]
        for record in intervals(lines, y[idx], data):
            contrasts.append(dict(side=side_name, pool=pool, **record))
    pd.DataFrame(contrasts).to_csv(out / "paired_auc.csv", index=False)
    write_json(
        out / "manifest.json",
        dict(
            start=start,
            finish=datetime.now(timezone.utc).isoformat(),
            host=socket.gethostname(),
            git=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            rows_sha256=rows_sha,
            labels_sha256=labels_sha,
            training_rows=fit_count,
            score_column="pooled_score",
            split_sha256=SPLIT_SHA,
            counts=counts,
            models=arms,
            sources=sources,
            observations_sha256=digest(out / "observations.parquet"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/sl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--unified",
        nargs="+",
        default=["unified_u1"],
        metavar="ARM",
        help="score these arms of the unified study; the first is the reference",
    )
    args = parser.parse_args()
    run(args.root, args.out, args.unified)
