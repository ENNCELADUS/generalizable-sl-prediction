"""The K-562 Perturb-seq probe (GI-definition design
``docs/specs/2026-12-10-sl-gi-definition-design.md`` §5.4, local), with no SL training:
do measured single-gene expression responses rank the strong negative tail of a
fitness GI map above gene features alone? K-562 has both with CRISPRi: the genome-wide
Perturb-seq of Replogle 2022 (``replogle_k562``) and the GI map of Horlbeck 2018 (its
rows in Head S1's table of the GI pretraining: ``y`` positive for SL).

Rows: the pairs of the map with a response profile for both genes. Feature blocks:

- ``genes``: each gene source of the SL model (``embedding`` config), as its first
  ``COMPONENTS`` principal components over the map's genes; of a pair, the sum and the
  product of the two genes' values (symmetric);
- ``relations``: the 13 pair relations of the static pair encoder;
- ``response_gene``: each gene's profile alone: its norm, the change of the target
  gene itself and the first ``COMPONENTS`` principal components of the profiles, as sum
  and product (the profile as a measured gene embedding);
- ``response_pair``: the cosine of the two profiles, the change of each gene's
  expression after the knockdown of the other (their sum and their minimum) and the
  Jaccard overlap of the ``TOP`` genes that respond most;
- ``fitness``: the measured GeneEffect of each gene in K-562, as sum and product. A
  diagnostic only (GeneEffect is no input of a model of this work): it shows how
  much of the response block's gain is the single-gene fitness of the line.

Models (``MODELS``), with two estimators (``ESTIMATORS``): linear (a ridge on ``y``
for the Spearman on the held rows, a logistic regression on the tail
``y >= loss.tau_static`` for its AUPRC, features scaled on the fit rows) and boosted
trees (the relation of a GI to the similarity of two responses need not be monotone).
Two holdouts, five folds each: of pairs, and of genes (the held rows touch a held
gene; the fit rows have none). The control gives each gene the profile of
another gene (a fixed permutation). A report only.

``python -m src.experiments.sl.perturbseq_probe GI_CONFIG --h5ad FILE --out DIR``
writes ``DIR/{profiles.npz, probe.json, probe.md}``; an existing ``profiles.npz`` is
read, not built again."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier as TreeClassifier
from sklearn.ensemble import HistGradientBoostingRegressor as TreeRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from src.data.builders.gi_sources.common import guard_lines
from src.data.builders.gi_sources.replogle_k562 import K562, read_profiles
from src.data.depmap import depmap_symbol
from src.data.io import write_json, write_text
from src.experiments.config import read_yaml
from src.experiments.sl.embedding import read_sources
from src.experiments.sl.gi_pretrain import base_payload, load_config, read_manifest
from src.experiments.sl.gi_sources import gene_axis, human_mapper, stage_one_axis
from src.experiments.sl.gi_static import key_lookup
from src.experiments.sl.second_order import KEY_COLUMNS

STUDY = "Horlbeck2018"
COMPONENTS, TOP, FOLDS, SEED = 16, 100, 5, 0
#: Each model's feature blocks; ``shuffled``: the response blocks of the control.
MODELS = {
    "Gene sources and pair relations": ("genes", "relations"),
    "+ response profile of each gene": ("genes", "relations", "response_gene"),
    "+ response of the pair": (
        "genes",
        "relations",
        "response_gene",
        "response_pair",
    ),
    "+ response profile of another gene (control)": (
        "genes",
        "relations",
        "shuffled_gene",
    ),
    "+ response, profiles of other genes (control)": (
        "genes",
        "relations",
        "shuffled_gene",
        "shuffled_pair",
    ),
    "Response features alone": ("response_gene", "response_pair"),
    "+ measured GeneEffect of each gene (a diagnostic)": (
        "genes",
        "relations",
        "fitness",
    ),
    "+ measured GeneEffect and response profile of each gene": (
        "genes",
        "relations",
        "fitness",
        "response_gene",
    ),
}
BASE = "Gene sources and pair relations"
ESTIMATORS = ("linear", "boosted trees")


def symmetric(values: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per pair, the sum and the product of the two genes' rows of ``values``."""
    return np.hstack([values[a] + values[b], values[a] * values[b]])


def response_features(
    profiles: np.ndarray, own: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The first-order and the second-order response block of the pairs (``a``,
    ``b``: rows of ``profiles``). ``own``: each perturbation's own expression column
    (-1: not measured, its change is 0)."""
    norm = np.linalg.norm(profiles, axis=1)
    cross = np.where(own[None, :] >= 0, profiles[:, np.maximum(own, 0)], 0.0)
    components = PCA(COMPONENTS, random_state=SEED).fit_transform(profiles)
    gene = np.column_stack([norm, np.diag(cross), components])
    unit = profiles / np.maximum(norm, 1e-12)[:, None]
    cosine = unit @ unit.T
    top = np.zeros(profiles.shape, dtype=np.float32)
    order = np.argsort(-np.abs(profiles), axis=1)[:, :TOP]
    np.put_along_axis(top, order, 1.0, axis=1)
    shared = top @ top.T
    jaccard = shared / (2 * order.shape[1] - shared)
    pair = np.column_stack(
        [
            cosine[a, b],
            cross[a, b] + cross[b, a],
            np.minimum(cross[a, b], cross[b, a]),
            jaccard[a, b],
        ]
    )
    return symmetric(gene, a, b), pair


def gene_fold(genes: int, rng: np.random.Generator) -> np.ndarray:
    """A fold number for each gene, the folds of equal size."""
    return rng.permutation(genes) % FOLDS


def splits(a: np.ndarray, b: np.ndarray, genes: int) -> dict[str, list[tuple]]:
    """The (fit rows, held rows) of each fold of the two holdouts."""
    rng = np.random.default_rng(SEED)
    of_row = rng.permutation(len(a)) % FOLDS
    of_gene = gene_fold(genes, rng)
    return {
        "pairs": [
            (np.flatnonzero(of_row != k), np.flatnonzero(of_row == k))
            for k in range(FOLDS)
        ],
        "genes": [
            (
                np.flatnonzero((of_gene[a] != k) & (of_gene[b] != k)),
                np.flatnonzero((of_gene[a] == k) | (of_gene[b] == k)),
            )
            for k in range(FOLDS)
        ],
    }


def evaluate(
    x: np.ndarray,
    y: np.ndarray,
    tail: np.ndarray,
    fit: np.ndarray,
    held: np.ndarray,
    estimator: str,
) -> dict[str, float]:
    scale = StandardScaler().fit(x[fit])
    x_fit, x_held = scale.transform(x[fit]), scale.transform(x[held])
    if estimator == "linear":
        value, call = Ridge(alpha=1.0), LogisticRegression(max_iter=1000)
    else:
        value, call = (
            TreeRegressor(random_state=SEED),
            TreeClassifier(random_state=SEED),
        )
    value.fit(x_fit, y[fit])
    call.fit(x_fit, tail[fit])
    return {
        "spearman": float(spearmanr(value.predict(x_held), y[held])[0]),
        "tail_auprc": float(
            average_precision_score(tail[held], call.decision_function(x_held))
        ),
    }


def probe(
    blocks: Mapping[str, np.ndarray],
    y: np.ndarray,
    tail: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    genes: int,
    estimators: Sequence[str] = ESTIMATORS,
) -> dict[str, Any]:
    """Per holdout, estimator and model: each fold's metrics, their mean, and the mean
    and the range over folds of the model minus ``BASE``."""
    result = {}
    for holdout, folds in splits(a, b, genes).items():
        result[holdout] = {
            "tail_share": float(np.mean([tail[held].mean() for _, held in folds])),
            "held_rows": [len(held) for _, held in folds],
            "estimators": {},
        }
        for estimator in estimators:
            rows = {}
            for model, names in MODELS.items():
                x = np.hstack([blocks[name] for name in names])
                rows[model] = pd.DataFrame(
                    [evaluate(x, y, tail, fit, held, estimator) for fit, held in folds]
                )
            result[holdout]["estimators"][estimator] = {
                model: {
                    "folds": table.to_dict(orient="list"),
                    "mean": table.mean().to_dict(),
                    "minus_base": {
                        metric: {
                            "mean": float(delta.mean()),
                            "min": float(delta.min()),
                            "max": float(delta.max()),
                        }
                        for metric, delta in (table - rows[BASE]).items()
                    },
                }
                for model, table in rows.items()
            }
    return result


def markdown(result: Mapping[str, Any]) -> str:
    out = [
        "# K-562 Perturb-seq probe: Replogle 2022 responses against the Horlbeck 2018"
        " GI map",
        "",
        f"{result['rows']} pairs of {result['genes']} genes with a response profile"
        f" (of {result['map_rows']} pairs and {result['map_genes']} genes of the map)."
        " Spearman: a regression on the GI score. Tail AUPRC: a classifier of the"
        f" rows with y >= {result['tail']}. Mean of {FOLDS} folds; the difference to"
        " the first row with its range over the folds.",
    ]
    for holdout, record in result["holdouts"].items():
        for estimator, models in record["estimators"].items():
            out += [
                "",
                f"## Holdout of {holdout}, {estimator}"
                f" (tail share {record['tail_share']:.3f})",
                "",
                "| Model | Spearman | minus the first row | Tail AUPRC"
                " | minus the first row |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for model, row in models.items():
                cells = []
                for metric in ("spearman", "tail_auprc"):
                    d = row["minus_base"][metric]
                    cells += [
                        f"{row['mean'][metric]:.3f}",
                        f"{d['mean']:+.3f} [{d['min']:+.3f}, {d['max']:+.3f}]",
                    ]
                out.append(f"| {model} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def run(gi: Mapping[str, Any], h5ad: Path, out: Path) -> dict[str, Any]:
    paths = gi["paths"]
    guard_lines([K562], Path(gi["split"]), Path(paths["model"]), Path(gi["identities"]))
    root = Path(paths["out"])
    read_manifest(root / "gi_sources", base_payload(gi, None))
    table = pd.read_parquet(root / "gi_sources" / "S1.parquet")
    table = table[(table["study"] == STUDY) & (table["model_id"] == K562)]
    map_genes = sorted(set(table["gene_a"]) | set(table["gene_b"]))
    stored = out / "profiles.npz"
    profiles = None
    if stored.is_file():
        with np.load(stored, allow_pickle=False) as held:
            profiles = {name: held[name] for name in held.files}
    # the stored profiles of another file (or of before the source was stored)
    if profiles is None or str(profiles.get("source")) != h5ad.name:
        mapper = human_mapper(
            Path(paths["hgnc"]), gene_axis(Path(paths["gene_effect"]))
        )
        profiles = read_profiles(h5ad, mapper, map_genes)
        profiles["source"] = np.array(h5ad.name)
        out.mkdir(parents=True, exist_ok=True)
        np.savez(stored, **profiles)
    at = pd.Index(profiles["perturbations"].astype(str))
    rows = table[table["gene_a"].isin(at) & table["gene_b"].isin(at)]
    a, b = at.get_indexer(rows["gene_a"]), at.get_indexer(rows["gene_b"])
    # a z-score is not finite where a gem group's control cells have no variance
    finite = np.isfinite(profiles["profiles"]).all(0)
    values = profiles["profiles"][:, finite]
    # two expression columns can have one symbol: a gene's own column is the first
    measured = pd.Index(profiles["measured"].astype(str)[finite])
    first = np.flatnonzero(~measured.duplicated())
    found = measured[first].get_indexer(at)
    own = np.where(found >= 0, first[found], -1)

    axis = stage_one_axis(Path(paths["reporters"]))
    on_axis = pd.Index(axis).get_indexer(at)
    sources = read_sources(read_yaml(Path(gi["embedding"]))["gene_sources"], axis)
    components = [
        PCA(COMPONENTS, random_state=SEED).fit_transform(vectors[on_axis])
        for vectors, _ in sources.values()
    ]
    keys = pd.read_parquet(
        root / "pair_relations" / "keys.parquet", columns=KEY_COLUMNS
    )
    relations = np.load(root / "pair_relations" / "relations.npy", mmap_mode="r")
    at_key = key_lookup(keys)(rows.assign(combinatorial=True), STUDY)
    blocks = {
        "genes": symmetric(np.hstack(components), a, b),
        "relations": np.asarray(relations[at_key], dtype=np.float32),
    }
    blocks["response_gene"], blocks["response_pair"] = response_features(
        values, own, a, b
    )
    effect = pd.read_csv(paths["gene_effect"], index_col=0).loc[K562]
    effect.index = [depmap_symbol(column) for column in effect.index]
    effect = effect.reindex(at)
    blocks["fitness"] = symmetric(
        effect.fillna(effect.mean()).to_numpy()[:, None], a, b
    )
    # the control: each gene has every response feature of another gene
    other = np.random.default_rng(SEED).permutation(len(at))
    blocks["shuffled_gene"], blocks["shuffled_pair"] = response_features(
        values, own, other[a], other[b]
    )
    y, tail = rows["y"].to_numpy(), float(gi["loss"]["tau_static"])
    result = {
        "study": STUDY,
        "line": K562,
        "h5ad": h5ad.name,
        "map_rows": len(table),
        "map_genes": len(map_genes),
        "rows": len(rows),
        "genes": len(at),
        "cells_per_gene_median": float(np.median(profiles["cells"])),
        "expression_columns": int(finite.sum()),
        "columns_not_finite": int((~finite).sum()),
        "genes_without_geneeffect": int(effect.isna().sum()),
        "tail": tail,
        "features": {name: int(block.shape[1]) for name, block in blocks.items()},
        "holdouts": probe(blocks, y, y >= tail, a, b, len(at)),
    }
    write_json(out / "probe.json", result)
    write_text(out / "probe.md", markdown(result))
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gi_config", type=Path, help="the sl_gi_pretrain config")
    parser.add_argument("--h5ad", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run(load_config(args.gi_config), args.h5ad, args.out)
    print(markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
