"""Frozen Stack-Large mean embeddings of the populations of the Perturb-seq collection,
for the response setting ``stack_delta`` of the Perturb-seq probe (design
``docs/specs/2026-12-15-perturbseq-probing-design.md`` §3, local):
``<out>/responses/<dataset>/stack_mean.npy`` (populations x 1,600, float32, the rows of
``populations.parquet``) and ``stack.json``.

A population is what ``build_perturbseq_responses`` sums: the control cells, or the
cells of one target, of one (cell line, condition, target modality). Stack reads a set
of 256 cells with attention between the cells, so a set holds cells of one population
alone, by the set rule of the basal cache (``src.model.stack_encoder.line_sets``:
chunks of 256 in the stored order, the rest in the last 256 cells, a population of
fewer cells filled by draws with replacement). The embedding of a population is the
mean over its cells of each cell's first copy. The counts are raw, on Stack's gene
list by upper-case symbol (``embed_lines.py``).

Run from the repo root with Stack's site directory on ``PYTHONPATH``, after
``perturbseq-responses``; a dataset with a ``stack.json`` is skipped:

    PYTHONPATH=data/models/stack/site:. .venv-tx1/bin/python \
        hpc/stack/embed_perturbseq.py --spec configs/data/perturbseq_sources.json \
        [--dataset NAME ...]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from src.data.builders.build_perturbseq_responses import CHUNK, populations
from src.data.io import write_json, write_npy
from src.data.ladder_cells import line_rng
from src.model.stack_encoder import CHECKPOINT, line_sets

sys.path.insert(0, str(Path(__file__).parent))  # the sibling script, not a package
from embed_lines import GENE_LIST, WIDTH, embed_sets, gene_columns  # noqa: E402

SAME = ["cell_line", "condition", "target_modality", "targets"]


def population_means(
    model, x, of_cell: np.ndarray, count: int, target, device, batch_size: int, name
) -> np.ndarray:
    """The mean embedding (``count`` x 1,600) of the cells of each population:
    ``of_cell`` is the population of each row of ``x`` (-1: none)."""
    order = np.argsort(of_cell, kind="stable")
    bounds = np.searchsorted(of_cell[order], np.arange(count + 1))
    sets, counted, owner = [], [], []
    for p in range(count):
        cells = order[bounds[p] : bounds[p + 1]]
        own = cells[line_sets(len(cells), line_rng(f"{name}|{p}", 0, "stack_set_fill"))]
        first = np.zeros(own.size, dtype=bool)  # the first copy of each cell
        first[np.unique(own.ravel(), return_index=True)[1]] = True
        sets.append(own)
        counted.append(first.reshape(own.shape))
        owner += [p] * len(own)
    sets, counted, owner = (
        np.concatenate(sets),
        np.concatenate(counted),
        np.array(owner),
    )
    total = np.zeros((count, WIDTH), dtype=np.float64)
    for start in range(0, len(sets), batch_size):
        part = slice(start, start + batch_size)
        rows = embed_sets(model, x, sets[part], target, device, batch_size)
        np.add.at(total, owner[part], (rows * counted[part][..., None]).sum(axis=1))
    return (total / np.diff(bounds)[:, None]).astype(np.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--dataset", action="append", help="default: every dataset")
    parser.add_argument("--model-dir", type=Path, default=Path("data/models/stack"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16, help="sets per pass")
    args = parser.parse_args()

    import anndata as ad
    import torch
    from stack.model_loading import load_model_from_checkpoint

    config = json.loads(args.spec.read_text())
    root = args.root / config["out"]
    with open(args.model_dir / GENE_LIST, "rb") as handle:
        genes = [str(gene) for gene in pickle.load(handle)]
    device = torch.device(args.device)
    model = load_model_from_checkpoint(str(args.model_dir / CHECKPOINT), device=device)
    for name in args.dataset or list(config["datasets"]):
        out = root / "responses" / name
        if (out / "stack.json").exists() or not (out / "manifest.json").exists():
            continue
        table = pd.read_parquet(out / "populations.parquet")
        data = ad.read_h5ad(root / "cells" / f"{name}.h5ad", backed="r")
        try:
            again, of_cell = populations(data.obs, int(config["pseudobulk_min_cells"]))
            if not again[SAME].astype(str).equals(table[SAME].astype(str)):
                raise ValueError(f"{name}: the populations are not those of the sums")
            target, source = gene_columns(data.var["symbol"].astype(str), genes)
            if len(target) < len(genes) / 20:  # a near-zero mapping: wrong symbols
                # this dataset alone has no embedding; the next ones are read
                write_json(
                    out / "stack.json",
                    {"dataset": name, "mapped_genes": len(target),
                     "gene_list": len(genes), "reason": "too few genes mapped"},
                )  # fmt: skip
                print(f"{name}: {len(target)} of {len(genes)} genes mapped", flush=True)
                continue
            x = sparse.vstack(
                [sparse.csr_matrix(data.X[start : start + CHUNK])[:, source]
                 for start in range(0, data.n_obs, CHUNK)],
                format="csr",
            )  # fmt: skip
        finally:
            data.file.close()
        start = time.monotonic()
        means = population_means(
            model, x, of_cell, len(table), target, device, args.batch_size, name
        )
        if not np.isfinite(means).all():
            raise ValueError(f"{name}: a Stack embedding is not finite")
        seconds = time.monotonic() - start
        write_npy(out / "stack_mean.npy", means)
        record = {
            "dataset": name, "populations": len(table),
            "cells_in_a_population": int((of_cell >= 0).sum()),
            "mapped_genes": len(target), "gene_list": len(genes),
            "checkpoint": CHECKPOINT, "seconds": seconds,
        }  # fmt: skip
        write_json(out / "stack.json", record)
        print(f"{name}: {record}", flush=True)
    print("STACK_PERTURBSEQ_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
