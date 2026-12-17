"""Feasibility of an SL benchmark on globally unseen gene pairs in unseen cell lines
(Table II; design in docs/specs/2026-12-17-unseen-pair-benchmark-design.md). Reads the
benchmark labels and the SL split of Table I and changes neither. No model output is
read: every number is a count of rows, pairs and classes, or the spread of the
benchmark metrics under random scores.

A pair is the unordered set of its two mapped gene symbols, in every design. A pair is
unseen when no training row of any study holds it; its row is scored only when both
genes are in a training row. Three strategies give unseen pairs on held-out lines:

- line reassignment: whole lines leave training (``release_path``), no row of a
  training line is removed;
- pair holdout: a hash of the pair, not its label, removes pairs of the held-out lines
  from the training lines (``design`` with ``fractions``);
- both together.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.builders.build_sl_split import perturbseq_lines
from src.data.depmap import read_models
from src.eval.metrics import average_precision
from src.experiments.sl.benchmark_baselines import TOP, positive_ranks

SIDES = ("val", "test")
#: Minimum SL pairs and minimum non-SL pairs of a scored screen, for the sensitivity.
SUPPORT = (1, 5, 10, 20)
#: HAP1 holds four of five training rows; the release path never removes it.
HAP1 = "ACH-002475"


@dataclass
class Rows:
    """The benchmark rows (genetic screens with both classes on the 113 lines of the
    split) as arrays, one entry a row: the pair, its two genes, the label, the screen
    and the line as integer codes."""

    pair: np.ndarray
    gene_1: np.ndarray
    gene_2: np.ndarray
    label: np.ndarray
    screen: np.ndarray
    line: np.ndarray
    genes: pd.Index  # symbol of each gene code
    pair_genes: np.ndarray  # pairs x 2 gene codes
    screens: pd.DataFrame  # per screen code: list_id, study_id, model_id, design
    lines: pd.DataFrame  # per line code: model_id, side, patient_id, single_cell, ...

    def flag(self, model_ids) -> np.ndarray:
        """Per row: its line is one of ``model_ids``."""
        return self.lines["model_id"].isin(set(model_ids)).to_numpy()[self.line]

    def side(self, side: str) -> list[str]:
        return self.lines.loc[self.lines["side"] == side, "model_id"].tolist()


def encode(
    frame: pd.DataFrame,
    side: dict[str, str],
    patients: pd.Series,
    marked: set[str],
    bulk: set[str],
) -> Rows:
    """``frame`` (label-file columns) as :class:`Rows`: the labelled rows of genetic
    screens with both classes on the lines of ``side``. ``marked``: the Perturb-seq
    lines; ``bulk``: the lines without a single-cell profile."""
    frame = frame[
        frame["label"].notna()
        & (frame["condition"] == "genetic")
        & frame["model_id"].isin(side)
    ]
    positives = frame.groupby("list_id")["label"].agg(["sum", "size"])
    two_class = positives.index[
        (positives["sum"] > 0) & (positives["sum"] < positives["size"])
    ]
    frame = frame[frame["list_id"].isin(two_class)].reset_index(drop=True)
    a, b = frame["gene_a"].to_numpy(), frame["gene_b"].to_numpy()
    first, second = np.where(a < b, a, b), np.where(a < b, b, a)
    genes = pd.Index(np.unique(np.concatenate([first, second])))
    gene_1, gene_2 = genes.get_indexer(first), genes.get_indexer(second)
    pair, unique = pd.factorize(gene_1.astype(np.int64) * len(genes) + gene_2)
    screen, lists = pd.factorize(frame["list_id"])
    line, models = pd.factorize(frame["model_id"])
    lines = pd.DataFrame({"model_id": models})
    lines["side"] = lines["model_id"].map(side)
    lines["patient_id"] = lines["model_id"].map(patients)
    lines["single_cell"] = ~lines["model_id"].isin(bulk)
    # a Perturb-seq line or a line of its patient: never a held-out line
    lines["perturbseq"] = lines["patient_id"].isin(
        set(patients.reindex(sorted(marked)).dropna())
    )
    return Rows(
        pair=pair,
        gene_1=gene_1,
        gene_2=gene_2,
        label=frame["label"].to_numpy(dtype=np.int8),
        screen=screen,
        line=line,
        genes=genes,
        pair_genes=np.stack([unique // len(genes), unique % len(genes)], axis=1),
        screens=frame.drop_duplicates("list_id")
        .set_index("list_id")
        .loc[lists, ["study_id", "model_id", "design"]]
        .rename_axis("list_id")
        .reset_index(),
        lines=lines,
    )


def load(labels: Path, split: Path, model: Path, perturbseq: Path) -> Rows:
    payload = json.loads(split.read_text())
    bulk = [*payload["bulk_labelled"], *payload["bulk_unlabelled"]]
    side = {m: "train" for m in [*payload["train"], *bulk]}
    side |= {m: s for s in SIDES for m in payload[s]}
    columns = ["list_id", "study_id", "design", "condition", "model_id", "gene_a",
               "gene_b", "label"]  # fmt: skip
    return encode(
        pd.read_parquet(labels, columns=columns),
        side,
        read_models(model)["patient_id"],
        perturbseq_lines(perturbseq),
        set(bulk),
    )


def uniform(rows: Rows, seed: int) -> np.ndarray:
    """One number in [0, 1) for each pair: the first 8 bytes of the SHA-256 of
    ``seed|GENE1|GENE2`` (symbols in sorted order). It reads no label."""
    first, second = (rows.genes[rows.pair_genes[:, i]] for i in (0, 1))
    digests = (
        hashlib.sha256(f"{seed}|{a}|{b}".encode()).digest()
        for a, b in zip(first, second)
    )
    return np.array([int.from_bytes(d[:8], "big") for d in digests]) / 2.0**64


def design(
    rows: Rows,
    train: list[str],
    val: list[str],
    test: list[str],
    fractions: tuple[float, float] = (0.0, 0.0),
    draw: np.ndarray | None = None,
) -> dict:
    """Row masks of one design. ``fractions`` (validation, test) with ``draw`` hold
    out pairs: a pair with a draw below the test fraction is a test pair when a test
    line has it, a pair in the next interval of the validation fraction is a
    validation pair when a validation line has it, and the training lines lose every
    row of both. Per held-out side: ``held`` (unseen by the holdout), ``natural``
    (unseen without it), ``unseen`` (both), ``unseen_gene`` (unseen, a gene in no
    training row: not scored), ``seen`` and ``all``. An unseen pair on both sides is
    scored on one: the side of its holdout, else test for a draw below 0.5 (or without
    a draw), so no pair is scored on validation and on test."""
    pairs = len(rows.pair_genes)
    on = {"train": rows.flag(train), "val": rows.flag(val), "test": rows.flag(test)}
    occurs = {s: np.bincount(rows.pair[on[s]], minlength=pairs) > 0 for s in SIDES}
    held = {s: np.zeros(pairs, dtype=bool) for s in SIDES}
    to_val = np.zeros(pairs, dtype=bool)
    if draw is not None:
        val_fraction, test_fraction = fractions
        held["test"] = (draw < test_fraction) & occurs["test"]
        held["val"] = (
            (draw >= test_fraction)
            & (draw < test_fraction + val_fraction)
            & occurs["val"]
        )
        to_val = held["val"] | (~held["test"] & (draw >= 0.5))
    training = on["train"] & ~(held["val"] | held["test"])[rows.pair]
    seen = np.bincount(rows.pair[training], minlength=pairs) > 0
    gene = np.zeros(len(rows.genes), dtype=bool)
    gene[rows.gene_1[training]] = gene[rows.gene_2[training]] = True
    known = gene[rows.gene_1] & gene[rows.gene_2]
    shared = occurs["val"] & occurs["test"] & ~seen
    out: dict = {"train": training, "shared_unseen_pairs": int(shared.sum())}
    for side in SIDES:
        mine = ~shared | (to_val if side == "val" else ~to_val)
        unseen = on[side] & ~seen[rows.pair] & mine[rows.pair]
        out[side] = {
            "all": on[side],
            "seen": on[side] & seen[rows.pair],
            "unseen": unseen & known,
            "unseen_gene": unseen & ~known,
            "held": unseen & known & held[side][rows.pair],
            "natural": unseen & known & ~held[side][rows.pair],
        }
    return out


def screen_counts(rows: Rows, mask: np.ndarray) -> pd.DataFrame:
    """Per screen: the rows of ``mask`` and their SL and non-SL counts."""
    n = np.bincount(rows.screen[mask], minlength=len(rows.screens))
    positive = np.bincount(
        rows.screen[mask], weights=rows.label[mask], minlength=len(rows.screens)
    ).astype(int)
    return rows.screens.assign(n=n, positive=positive, negative=n - positive)


def support(rows: Rows, mask: np.ndarray, minimum: int = 1) -> dict:
    """Counts over the screens of ``mask`` with at least ``minimum`` rows of each
    class: lines, studies, screens, anchor screens, rows, distinct pairs, classes."""
    counts = screen_counts(rows, mask)
    kept = counts[(counts["positive"] >= minimum) & (counts["negative"] >= minimum)]
    inside = mask & counts.index.isin(kept.index)[rows.screen]
    return {
        "lines": kept["model_id"].nunique(),
        "studies": kept["study_id"].nunique(),
        "screens": len(kept),
        "anchor_screens": int((kept["design"] == "anchor").sum()),
        "rows": int(kept["n"].sum()),
        "pairs": int(len(np.unique(rows.pair[inside]))),
        "positive": int(kept["positive"].sum()),
        "negative": int(kept["negative"].sum()),
        "median_screen_positive": float(kept["positive"].median()),
    }


def retention(rows: Rows, training: np.ndarray, reference: np.ndarray) -> dict:
    """Shares of the reference training rows that ``training`` keeps: rows and SL
    pairs, over all lines and without HAP1, and the lowest share of one line."""
    hap1 = rows.flag([HAP1])
    ones = np.ones(len(training))

    def share(mask: np.ndarray, weight: np.ndarray) -> float:
        return float(weight[training & mask].sum() / weight[reference & mask].sum())

    kept = np.bincount(rows.line[training], minlength=len(rows.lines))
    base = np.bincount(rows.line[reference], minlength=len(rows.lines))
    return {
        "train_lines": int((kept > 0).sum()),
        "train_rows": share(ones > 0, ones),
        "train_positive": share(ones > 0, rows.label),
        "train_rows_without_hap1": share(~hap1, ones),
        "train_positive_without_hap1": share(~hap1, rows.label),
        "median_line_rows": float(np.median(kept[kept > 0] / base[kept > 0])),
        "lowest_line_rows": float((kept[kept > 0] / base[kept > 0]).min()),
    }


def overlap(rows: Rows, key: np.ndarray, names) -> pd.DataFrame:
    """Distinct pairs that two groups of rows (studies or lines) share; the diagonal
    is the group's own pair count."""
    cells = np.unique(np.stack([key, rows.pair], axis=1), axis=0)
    from scipy.sparse import csr_matrix

    matrix = csr_matrix(
        (np.ones(len(cells), dtype=np.int32), (cells[:, 0], cells[:, 1])),
        shape=(len(names), len(rows.pair_genes)),
    )
    return pd.DataFrame((matrix @ matrix.T).toarray(), index=names, columns=names)


def study_table(rows: Rows) -> pd.DataFrame:
    """Per study: design, lines on each side of Table I, Perturb-seq lines, pairs, and
    the share of its pairs that HAP1, the Perturb-seq lines and the training lines
    hold."""
    study, names = pd.factorize(rows.screens["study_id"])
    of_row = study[rows.screen]
    frame = pd.DataFrame({"study": of_row, "line": rows.line, "pair": rows.pair})
    lines = frame.drop_duplicates(["study", "line"]).join(rows.lines, on="line")
    pairs = frame.drop_duplicates(["study", "pair"])
    pair_count = len(rows.pair_genes)
    inside = {
        "pairs_in_hap1": rows.flag([HAP1]),
        "pairs_in_perturbseq_lines": rows.flag(
            rows.lines.loc[rows.lines["perturbseq"], "model_id"]
        ),
        "pairs_in_training_lines": rows.flag(rows.side("train")),
    }
    table = pd.DataFrame(
        {
            "design": rows.screens.groupby(study)["design"].first(),
            "screens": rows.screens.groupby(study).size(),
            "lines": lines.groupby("study").size(),
            **{
                f"{s}_lines": lines[lines["side"] == s].groupby("study").size()
                for s in ("train", *SIDES)
            },
            "perturbseq_lines": lines[lines["perturbseq"]].groupby("study").size(),
            "rows": frame.groupby("study").size(),
            "positive": pd.Series(rows.label).groupby(of_row).sum(),
            "pairs": pairs.groupby("study").size(),
            **{
                name: pairs.assign(
                    x=(np.bincount(rows.pair[mask], minlength=pair_count) > 0)[
                        pairs["pair"]
                    ]
                )
                .groupby("study")["x"]
                .mean()
                for name, mask in inside.items()
            },
        }
    ).fillna(0)
    table.index = names
    return table.sort_values("pairs", ascending=False)


def release_path(rows: Rows, drop_perturbseq: bool, minimum: int = 10) -> pd.DataFrame:
    """Line reassignment as a path from the split of Table I. One step releases one
    study: every training line that the study screened leaves training (HAP1 never). A
    single-cell line that is not a Perturb-seq line becomes a held-out line; a
    bulk-only line or (``drop_perturbseq``) a Perturb-seq line becomes unused, since
    neither may be a held-out line. Without ``drop_perturbseq`` a study with a
    Perturb-seq line cannot be released. Each step takes the study with the most new
    held-out lines that have a screen of ``minimum`` unseen pairs of each class, for
    each line that leaves training; ties go to the most new unseen SL pairs. The
    path stops when no release adds either."""
    train = set(rows.side("train"))
    held = set(rows.side("val")) | set(rows.side("test"))
    reference = rows.flag(train)
    can_hold = set(
        rows.lines.loc[
            rows.lines["single_cell"] & ~rows.lines["perturbseq"], "model_id"
        ]
    )
    fixed = {HAP1}
    if not drop_perturbseq:
        fixed |= set(rows.lines.loc[rows.lines["perturbseq"], "model_id"])
    study_lines = rows.screens.groupby("study_id")["model_id"].agg(set)

    def state(training_lines: set[str], held_lines: set[str]) -> dict:
        masks = design(rows, sorted(training_lines), sorted(held_lines), [])
        counts = {
            f"lines_{m}": support(rows, masks["val"]["unseen"], m)["lines"]
            for m in SUPPORT
        }
        return (
            {"held_lines": len(held_lines)}
            | counts
            | {
                k: v
                for k, v in support(rows, masks["val"]["unseen"], minimum).items()
                if k != "lines"
            }
            | retention(rows, masks["train"], reference)
        )

    now = state(train, held)
    path = [{"released": "", "left_training": 0, "to_held_out": 0} | now]
    while True:
        best = None
        for study, lines in study_lines.items():
            leaving = lines & train
            if not leaving or leaving & fixed:
                continue
            new = state(train - leaving, held | (leaving & can_hold))
            gain = (
                (new[f"lines_{minimum}"] - now[f"lines_{minimum}"]) / len(leaving),
                (new["positive"] - now["positive"]) / len(leaving),
            )
            if gain > (0, 0) and (best is None or gain > best[0]):
                best = (gain, study, leaving, new)
        if best is None:
            return pd.DataFrame(path)
        _, study, leaving, now = best
        train, held = train - leaving, held | (leaving & can_hold)
        path.append(
            {"released": study, "left_training": len(leaving),
             "to_held_out": len(leaving & can_hold)} | now
        )  # fmt: skip


def random_score_spread(
    rows: Rows, mask: np.ndarray, minimum: int, draws: int, seed: int = 0
) -> dict:
    """The benchmark's line average under random scores: per screen with ``minimum``
    rows of each class the four metrics, averaged over the screens of a study, the
    studies of a line and the lines (equal weights), ``draws`` times. Returns the
    mean and the standard deviation of the mean of the four metrics and of the
    normalized AUPRC, and the standard deviation when each line has the weight of
    the square root of its SL pairs."""
    counts = screen_counts(rows, mask)
    kept = counts[(counts["positive"] >= minimum) & (counts["negative"] >= minimum)]
    if kept.empty:
        return {"lines": 0}
    order = np.flatnonzero(mask & counts.index.isin(kept.index)[rows.screen])
    order = order[np.argsort(rows.screen[order], kind="stable")]
    label = rows.label[order]
    bounds = np.r_[0, np.cumsum(np.bincount(rows.screen[order])[kept.index])]
    rng = np.random.default_rng(seed)
    values = np.empty((draws, len(kept), 4))
    for d in range(draws):
        score = rng.random(len(order))
        for i in range(len(kept)):
            y, s = label[bounds[i] : bounds[i + 1]], score[bounds[i] : bounds[i + 1]]
            credit, gain, percentile = positive_ranks(y, s)
            rate = y.mean()
            values[d, i] = (
                (average_precision(y, s) - rate) / (1 - rate),
                percentile.mean(),
                credit.sum() / min(y.sum(), TOP * len(y)),
                gain.sum(),
            )
    keys = pd.MultiIndex.from_frame(kept[["model_id", "study_id"]])
    per_line = (
        pd.DataFrame(values.reshape(draws, -1).T, index=keys.repeat(4))
        .groupby(level=[0, 1], sort=True)
        .mean()  # study in a line (metrics pooled here; averaging is linear)
        .groupby(level=0, sort=True)
        .mean()
    )
    auprc = (
        pd.DataFrame(values[:, :, 0].T, index=keys)
        .groupby(level=[0, 1], sort=True).mean()
        .groupby(level=0, sort=True).mean()
    )  # fmt: skip
    weight = np.sqrt(kept.groupby("model_id")["positive"].sum().loc[per_line.index])
    return {
        "lines": len(per_line),
        "four_metric_mean": float(per_line.mean(axis=0).mean()),
        "four_metric_sd": float(per_line.mean(axis=0).std(ddof=1)),
        "auprc_sd": float(auprc.mean(axis=0).std(ddof=1)),
        "four_metric_sd_sqrt_weight": float(
            (per_line.mul(weight, axis=0).sum() / weight.sum()).std(ddof=1)
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("data/sl_studies/benchmark_v2")
    parser.add_argument("--labels", type=Path, default=root / "labels.parquet")
    parser.add_argument(
        "--split", type=Path, default=Path("configs/benchmarks/cell_line_sl_split.json")
    )
    parser.add_argument(
        "--model", type=Path, default=Path("data/sl_dependency_v0/raw/depmap/Model.csv")
    )
    parser.add_argument(
        "--perturbseq", type=Path, default=Path("configs/data/perturbseq_sources.json")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--draws", type=int, default=200)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load(args.labels, args.split, args.model, args.perturbseq)
    train, val, test = (rows.side(s) for s in ("train", "val", "test"))
    reference = rows.flag(train)
    rows.lines.to_csv(args.out / "lines.csv", index=False)

    study_table(rows).to_csv(args.out / "studies.csv")
    study, names = pd.factorize(rows.screens["study_id"])
    overlap(rows, study[rows.screen], names).to_csv(args.out / "study_overlap.csv")
    overlap(rows, rows.line, rows.lines["model_id"]).to_csv(
        args.out / "line_overlap.csv"
    )

    for name, drop in (("perturbseq_in_training", False), ("perturbseq_dropped", True)):
        release_path(rows, drop).to_csv(
            args.out / f"release_path_{name}.csv", index=False
        )

    # the hybrid: the 14 single-cell training lines that are not Perturb-seq lines
    # move to the held-out sides (in the order of a hash of their ID, in turn to
    # test and validation), with the pair holdout
    free = rows.lines[
        (rows.lines["side"] == "train")
        & rows.lines["single_cell"]
        & ~rows.lines["perturbseq"]
    ]["model_id"]
    free = sorted(free, key=lambda m: hashlib.sha256(m.encode()).hexdigest())
    assignments = {
        "table_1_lines": (train, val, test),
        "free_lines_held_out": (
            sorted(set(train) - set(free)), [*val, *free[1::2]], [*test, *free[::2]]
        ),
    }  # fmt: skip
    grid = [(0.0, 0.0), (0.1, 0.1), (0.2, 0.2), (0.3, 0.3), (0.4, 0.4), (0.5, 0.5),
            (0.1, 0.2), (0.1, 0.3), (0.2, 0.3)]  # fmt: skip
    records, spread, screens = [], [], []
    for seed in range(args.seeds):
        draw = uniform(rows, seed)
        for (name, sides), fractions in itertools.product(assignments.items(), grid):
            if seed and fractions == (0.0, 0.0):
                continue
            masks = design(rows, *sides, fractions, draw)
            head = {"lines_from": name, "seed": seed, "val_fraction": fractions[0],
                    "test_fraction": fractions[1]}  # fmt: skip
            kept = retention(rows, masks["train"], reference)
            for side, subset, minimum in itertools.product(
                SIDES, ("unseen", "held", "natural", "seen", "all"), SUPPORT
            ):
                records.append(
                    head
                    | {"side": side, "subset": subset, "min_class": minimum}
                    | support(rows, masks[side][subset], minimum)
                    | kept
                    | {"unseen_gene_rows": int(masks[side]["unseen_gene"].sum()),
                       "shared_unseen_pairs": masks["shared_unseen_pairs"]}
                )  # fmt: skip
            if seed or name != "table_1_lines":
                continue
            for side, subset in itertools.product(SIDES, ("unseen", "seen", "all")):
                screens.append(
                    screen_counts(rows, masks[side][subset])
                    .query("n > 0")
                    .assign(**head, side=side, subset=subset)
                )
                if subset == "all" and fractions != (0.0, 0.0):
                    continue  # the same rows at every fraction
                for minimum in SUPPORT:
                    spread.append(
                        head
                        | {"side": side, "subset": subset, "min_class": minimum}
                        | random_score_spread(
                            rows, masks[side][subset], minimum, args.draws
                        )
                    )
    pd.DataFrame(records).to_csv(args.out / "pair_holdout.csv", index=False)
    pd.DataFrame(spread).to_csv(args.out / "random_score_spread.csv", index=False)
    pd.concat(screens).to_csv(args.out / "screens.csv", index=False)
    print(f"wrote {sorted(p.name for p in args.out.iterdir())} to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
