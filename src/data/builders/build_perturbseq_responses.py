"""Per-population sums of the Perturb-seq cells, for the response and its noise.

Design: ``docs/specs/2026-12-15-perturbseq-probing-design.md`` §2 (local). A
**population** is the control cells, or the cells with one single target of one
target modality, of one (cell line, condition) of a dataset: the assigned cells that
pass the source's guide QC, as in the pseudobulk file, with the guides of a target
pooled. A target of fewer than ``pseudobulk_min_cells`` cells is dropped; controls
stay. ``populations.parquet`` also counts each population's batches and guides and
how many of its batches hold control cells of its line and condition (0: the control
is confounded with the batch).

For each population and gene, with ``x = log1p(counts * target_sum / library)`` and
``c`` the normalized counts: the sums of ``x``, ``x**2``, ``c`` and ``c**2``, and for
each of ``SPLITS`` seeded splits the sum of ``x`` over the first half of its cells.
A split puts the cells of each population in two disjoint halves, balanced by batch
and guide (``first_half``); the controls are split as every other population, so the
two half responses of a profile share no control cell.

``python -m src.data.builders.build_perturbseq_responses --spec SPEC --root ROOT
[--dataset NAME ...]`` reads ``cells/<dataset>.h5ad`` and writes
``responses/<dataset>/{populations.parquet, genes.parquet, sum_log.npy,
sumsq_log.npy, sum_norm.npy, sumsq_norm.npy, half_log.npy, manifest.json}`` under the
spec's ``out``. The manifest is written last: its presence marks a dataset as built.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.data.io import write_json, write_npy, write_parquet

_LOGGER = logging.getLogger(__name__)

SPLITS = 5
CHUNK = 20_000
#: one row of ``populations.parquet`` is the first cell's value of these columns
POPULATION_COLUMNS = (
    "dataset",
    "cell_line",
    "depmap_model_id",
    "cellosaurus_id",
    "modality",
    "condition",
    "target_modality",
    "targets",
    "perturbation_class",
)
ARRAYS = ("sum_log", "sumsq_log", "sum_norm", "sumsq_norm")


def populations(obs: pd.DataFrame, min_cells: int) -> tuple[pd.DataFrame, np.ndarray]:
    """The populations of ``obs`` (sorted by line, condition, target modality and
    target; the control has neither; with ``n_cells``) and each cell's population
    (-1: the cell is in none)."""
    used = (
        obs["guide_qc_pass"].to_numpy(dtype=bool)
        & obs["perturbation_class"].isin(["control", "single"]).to_numpy()
    )
    keys = ["cell_line", "condition", "target_modality", "targets"]
    cells = obs.loc[used, list(POPULATION_COLUMNS)].astype(str)
    control = (cells["perturbation_class"] == "control").to_numpy()
    cells.loc[control, ["target_modality", "targets"]] = ""
    code = cells.groupby(keys, sort=True).ngroup().to_numpy()
    table = cells.groupby(keys, sort=True).first().reset_index()
    table["n_cells"] = np.bincount(code, minlength=len(table))
    keep = (table["perturbation_class"] == "control") | (table["n_cells"] >= min_cells)
    renumber = np.where(keep, np.cumsum(keep) - 1, -1)
    of_cell = np.full(len(obs), -1, dtype=np.int64)
    of_cell[np.flatnonzero(used)] = renumber[code]
    table = table.loc[keep, [*POPULATION_COLUMNS, "n_cells"]].reset_index(drop=True)
    return table, of_cell


def batch_counts(
    obs: pd.DataFrame, of_cell: np.ndarray, table: pd.DataFrame
) -> pd.DataFrame:
    """Per population of ``table``: its batches, its guides, and how many of its
    batches hold control cells of its line and condition."""
    used = of_cell >= 0
    cells = pd.DataFrame(
        {
            "population": of_cell[used],
            "batch": obs["batch"].astype(str).to_numpy()[used],
            "guides": obs["guides"].astype(str).to_numpy()[used],
        }
    )
    rows = range(len(table))
    by = cells.groupby("population")
    context = ["cell_line", "condition"]
    is_control = table["perturbation_class"] == "control"
    control_of = table[context].merge(
        table.loc[is_control, context].assign(control=table.index[is_control]),
        on=context,
        how="left",
    )["control"]
    batches = cells[["population", "batch"]].drop_duplicates()
    shared = batches.assign(control=batches["population"].map(control_of)).merge(
        batches.rename(columns={"population": "control"}), on=["control", "batch"]
    )
    return pd.DataFrame(
        {
            "n_batches": by["batch"].nunique().reindex(rows).to_numpy(),
            "n_guides": by["guides"].nunique().reindex(rows).to_numpy(),
            "batches_with_control": shared.groupby("population")
            .size()
            .reindex(rows, fill_value=0)
            .to_numpy(),
        }
    )


def first_half(obs: pd.DataFrame, of_cell: np.ndarray, seed: int) -> np.ndarray:
    """Per cell, whether it is in the first half of its population in the split of
    ``seed``. Inside a population the cells are in a seeded random order, grouped by
    batch and guide, and go to the two halves in turn (the first cell's half is
    random), so each batch and guide is in both halves where it has two cells."""
    rng = np.random.default_rng(seed)
    cells = np.flatnonzero(of_cell >= 0)
    cells = cells[rng.permutation(len(cells))]
    strata = [
        pd.factorize(obs[column].astype(str).to_numpy()[cells])[0]
        for column in ("guides", "batch")
    ]
    # a stable sort: the random order stays inside a (population, batch, guide)
    cells = cells[np.lexsort((*strata, of_cell[cells]))]
    group = of_cell[cells]
    start = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    rank = np.arange(len(cells)) - np.repeat(start, np.diff(np.r_[start, len(cells)]))
    offset = rng.integers(0, 2, size=int(of_cell.max()) + 1)
    out = np.zeros(len(obs), dtype=bool)
    out[cells] = (rank + offset[group]) % 2 == 0
    return out


def accumulate(
    chunks: Iterable[sparse.csr_matrix],
    of_cell: np.ndarray,
    halves: np.ndarray,
    target_sum: float,
) -> dict[str, np.ndarray]:
    """The sums of the module docstring over ``chunks`` (consecutive rows of the
    cells, raw counts): ``ARRAYS`` (populations x genes) and ``half_log`` (splits x
    populations x genes), float32. ``halves``: splits x cells (``first_half``)."""
    count, sums, at = int(of_cell.max()) + 1, None, 0
    for chunk in chunks:
        rows = of_cell[at : at + chunk.shape[0]]
        first = halves[:, at : at + chunk.shape[0]]
        at += chunk.shape[0]
        if sums is None:
            shape = (count, chunk.shape[1])
            sums = {name: np.zeros(shape, dtype=np.float32) for name in ARRAYS}
            sums["half_log"] = np.zeros((len(halves), *shape), dtype=np.float32)
        used = np.flatnonzero(rows >= 0)
        if not len(used):
            continue
        counts = chunk[used].astype(np.float64)
        library = np.asarray(counts.sum(axis=1)).ravel()
        norm = sparse.diags(target_sum / np.maximum(library, 1.0)) @ counts
        logs = norm.copy()
        logs.data = np.log1p(logs.data)
        present, local = np.unique(rows[used], return_inverse=True)
        cell = np.arange(len(used))

        def add(to: np.ndarray, matrix: sparse.spmatrix, weight: np.ndarray) -> None:
            indicator = sparse.csr_matrix(
                (weight, (local, cell)), shape=(len(present), len(used))
            )
            part = (indicator @ matrix).tocoo()  # each (row, gene) once: += is safe
            to[present[part.row], part.col] += part.data

        ones = np.ones(len(used))
        add(sums["sum_log"], logs, ones)
        add(sums["sumsq_log"], logs.multiply(logs), ones)
        add(sums["sum_norm"], norm, ones)
        add(sums["sumsq_norm"], norm.multiply(norm), ones)
        for split in range(len(halves)):
            add(sums["half_log"][split], logs, first[split, used].astype(np.float64))
    if sums is None or at != len(of_cell):
        raise ValueError(f"read {at} cells, expected {len(of_cell)}")
    return sums


def build_dataset(name: str, cells: Path, out: Path, config: dict) -> dict:
    import anndata as ad

    data = ad.read_h5ad(cells, backed="r")
    try:
        obs = data.obs
        table, of_cell = populations(obs, int(config["pseudobulk_min_cells"]))
        table = pd.concat([table, batch_counts(obs, of_cell, table)], axis=1)
        halves = np.stack([first_half(obs, of_cell, seed) for seed in range(SPLITS)])
        for seed in range(SPLITS):
            table[f"half_cells_{seed}"] = np.bincount(
                of_cell[halves[seed] & (of_cell >= 0)], minlength=len(table)
            )
        sums = accumulate(
            (
                sparse.csr_matrix(data.X[start : start + CHUNK])
                for start in range(0, data.n_obs, CHUNK)
            ),
            of_cell,
            halves,
            float(config["target_sum"]),
        )
        genes = data.var[["symbol", "ensembl_id"]].reset_index(drop=True)
    finally:
        data.file.close()
    out.mkdir(parents=True, exist_ok=True)
    # the Stack-Large means of the populations before this build are of other rows
    for stale in ("stack.json", "stack_mean.npy"):
        (out / stale).unlink(missing_ok=True)
    for key, array in sums.items():
        write_npy(out / f"{key}.npy", array)
    write_parquet(out / "populations.parquet", table)
    write_parquet(out / "genes.parquet", genes)
    record = {
        "dataset": name,
        "cells_file": str(cells),
        "cells_file_bytes": cells.stat().st_size,
        "cells": int(len(of_cell)),
        "cells_in_a_population": int((of_cell >= 0).sum()),
        "populations": int(len(table)),
        "genes": int(len(genes)),
        "splits": SPLITS,
        "target_sum": float(config["target_sum"]),
        "min_cells": int(config["pseudobulk_min_cells"]),
    }
    write_json(out / "manifest.json", record)
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dataset", action="append", help="default: every dataset")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    config = json.loads(args.spec.read_text())
    root = args.root / config["out"]
    for name in args.dataset or list(config["datasets"]):
        if name not in config["datasets"]:
            raise ValueError(f"{name} is not a dataset of {args.spec}")
        out = root / "responses" / name
        if (out / "manifest.json").exists() and not args.rebuild:
            _LOGGER.info("%s: built, skipped", name)
            continue
        record = build_dataset(name, root / "cells" / f"{name}.h5ad", out, config)
        _LOGGER.info("%s: %s", name, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
