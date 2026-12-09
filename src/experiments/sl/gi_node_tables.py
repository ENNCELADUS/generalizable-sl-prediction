"""The ``node_tables`` step of the second-order GI pretraining (plan Task 8, decisions
2 and 3; spec §5.3): stage one alone of the default SL model at one seed, and the
gene-level line inputs of the context encoder's node tokens that it gives.

Stage one is the call of ``embedding.train``: ``torch.manual_seed(seed)``,
``load_data``, ``build_model`` and ``fit_dependency`` on the backbone with the
generator of part 0. For every line the SL model scores (the lines with benchmark
rows: training, validation, test and bulk-only) the table holds, for each gene,

    0       the wide expression (``read_in_line``: scaled on the SL training lines)
    1       the silenced flag of the wide-expression cache (0 or 1)
    2       D_hat_stack, the Stack-Large ridge GeneEffect residual
    3..34   V_1A(g, c) - V_1A(g, c_ref): the gene-in-line embedding on the line
            minus that on the reference input (``embedding.reference_line``)

Each column is then centred per gene on the SL training lines (``Data.training_lines``;
the mean over the present entries); an absent wide-expression entry is 0. The last
gene row is zero ("no gene"), as in ``Line.genes``. The reference input reads zeros
for these columns, which is the training lines' mean: the raw values of the
reference input itself (0 in the columns 3..34 and in the flag) are at ``-centre``,
whose size the manifest records (``centre_rms``).

Writes ``<paths.out>/node_tables/seed{s}/{values.npy, lines.json, genes.json,
stage_one.pt, manifest.json}`` and ``<paths.out>/node_tables/gene_pca.npz`` (``genes``,
``values`` (genes, 64): the principal components of the frozen gene sources, each
source standardised to a total variance of 1 on the genes it covers; no seed)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from torch import Tensor

from src.data.io import jsonable, write_json, write_npy, write_npz
from src.experiments.sl import embedding
from src.experiments.sl.gi_pretrain import (
    base_payload,
    check_second_order,
    file_sha256,
    write_manifest,
)
from src.model.sl_embedding import CENTERED, WIDTH, GeneLineModel

#: expression, silenced flag, D_hat_stack, V_1A - V_1A(ref)
NODE_WIDTH = 3 + WIDTH
PCA_WIDTH = 64

log = logging.getLogger(__name__)


@embedding.scoring
def v1a_difference(
    model: GeneLineModel, data: embedding.Data, lines: Sequence[int], chunk: int
) -> Tensor:
    """``V(g, c) - V(g, c_ref)`` (lines, genes, ``WIDTH``) on the CPU: each line with
    every cell (as ``predict_dependency``), the reference input of
    ``embedding.reference_line``."""
    if model.head_form in CENTERED:
        raise ValueError("a centred head has no single reference input")
    u = model.gene_vectors()[:-1]
    parts = torch.arange(len(u), device=u.device).split(chunk)

    def embed(line: Any) -> Tensor:
        return torch.cat([model.embed(u[p], line, line.of(p))[0] for p in parts]).cpu()

    base = embed(embedding.reference_line(model, data).block())
    out = torch.empty(len(lines), len(u), WIDTH)
    for i, line in enumerate(lines):
        out[i] = (
            embed(embedding.line_tokens(model, data, torch.tensor([line]), None, None))
            - base
        )
    return out


def node_values(
    model: GeneLineModel,
    data: embedding.Data,
    wide: Path,
    stack: pd.DataFrame,
    config: Mapping[str, Any],
) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """The SL lines (in ``data.lines`` order), their node table (lines, genes + 1,
    ``NODE_WIDTH``) float16, centred per gene on the SL training lines, and its
    telemetry. ``wide``: the wide-expression gene-in-line cache; ``stack``: the
    Stack-Large residuals (lines x genes); ``config``: the embedding config."""
    scored = set(data.rows["model_id"])
    lines = [m for m in data.lines if m in scored]
    no_wide = [m for m in lines if not (Path(wide) / f"{m}.npy").is_file()]
    if no_wide:
        raise ValueError(
            f"{len(no_wide)} SL lines have no wide expression in {wide}: {no_wide[:10]}"
        )
    no_stack = [m for m in lines if m not in stack.index]
    if no_stack:
        raise ValueError(
            f"{len(no_stack)} SL lines have no D_hat_stack row: {no_stack[:10]}"
        )
    no_gene = [g for g in data.genes if g not in stack.columns]
    if no_gene:
        raise ValueError(f"{len(no_gene)} genes have no D_hat_stack: {no_gene[:10]}")
    d_hat = stack.loc[lines, data.genes].to_numpy(np.float32)
    if not np.isfinite(d_hat).all():
        raise ValueError(f"D_hat_stack: {int((~np.isfinite(d_hat)).sum())} not finite")
    training = [data.lines[i] for i in data.training_lines.tolist()]
    train = [lines.index(m) for m in training]
    w = embedding.read_in_line(Path(wide), lines, data.genes, training)[:, :-1]
    genes = len(data.genes)
    raw = np.zeros((len(lines), genes, NODE_WIDTH), np.float32)
    # value, silenced flag (the scaled flag is above 0 only where it is 1)
    raw[:, :, 0], raw[:, :, 1] = w[:, :, 0], w[:, :, 1] > 0
    raw[:, :, 2] = d_hat
    raw[:, :, 3:] = v1a_difference(
        model, data, [data.lines.index(m) for m in lines],
        int(config["eval"]["genes_per_chunk"]),
    ).numpy()  # fmt: skip
    present = np.ones(raw.shape, bool)
    present[:, :, :2] = (w[:, :, 2] > 0)[:, :, None]
    count = present[train].sum(axis=0)
    total = np.where(present[train], raw[train], 0.0).sum(axis=0)
    centre = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    out = np.zeros((len(lines), genes + 1, NODE_WIDTH), np.float16)
    with np.errstate(over="ignore"):
        out[:, :-1] = np.where(present, raw - centre, 0.0)
    if not np.isfinite(out).all():
        raise ValueError("node tables: a centred value is outside float16")

    def rms(x: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))

    groups = {"expression": [0], "silenced": [1], "d_hat_stack": [2],
              "v1a": list(range(3, NODE_WIDTH))}  # fmt: skip
    report = {
        "lines": len(lines),
        "genes": genes,
        "training_lines": training,
        "wide_present_share": float(present[:, :, 0].mean()),
        "silenced_share_training": float(raw[train, :, 1].mean()),
        # the raw reference input sits at -centre in the centred table
        "centre_rms": {k: rms(centre[:, c]) for k, c in groups.items()},
        "column_rms": {k: rms(out[:, :-1, c]) for k, c in groups.items()},
    }
    return lines, out, report


def gene_pca(sources: Mapping[str, tuple[Tensor, Tensor]]) -> tuple[np.ndarray, Any]:
    """The first ``PCA_WIDTH`` principal components of the gene sources (each
    (vectors, present), centred on the genes it covers, absent genes zero), each
    scaled to a total variance of 1 on its genes, concatenated; and the share of
    the variance of each component."""
    blocks = []
    for name, (vectors, present) in sources.items():
        x = vectors.float().cpu().numpy()
        covered = present.cpu().numpy()
        blocks.append(x / np.sqrt(x[covered].var(axis=0).sum()))
    pca = PCA(PCA_WIDTH, random_state=0)
    values = pca.fit_transform(np.concatenate(blocks, axis=1)).astype(np.float32)
    return values, pca.explained_variance_ratio_


def build(config: Mapping[str, Any], seed: int, device: str) -> None:
    run = embedding.load_config(Path(config["embedding"])) | {"seed": seed}
    if Path(run["split"]) != Path(config["split"]):
        raise ValueError(f"the embedding config's split is {run['split']}")
    if run["model"]["knowledge_context"] is not None:
        raise ValueError("node tables: stage one without a knowledge context only")
    if run["stage_one"]["basal_part"] is not None:
        raise ValueError("node tables: stage one without a basal part only")
    torch.manual_seed(seed)
    data, _, counts = embedding.load_data(run, torch.device(device))
    log.info("inputs: %s", counts)
    model = embedding.build_model(run, data)
    # embedding.train's generator(0)
    history = embedding.fit_dependency(
        model, data, run, torch.Generator().manual_seed(seed)
    )
    paths = config["paths"]
    check_second_order(config)
    stack = pd.read_parquet(paths["stack_residuals"])
    stack.index = stack.index.astype(str)
    lines, values, report = node_values(
        model, data, Path(paths["wide_expression"]), stack, run
    )
    root = Path(paths["out"]) / "node_tables"
    pcs, explained = gene_pca(data.sources)
    write_npz(root / "gene_pca.npz", genes=np.array(data.genes), values=pcs)
    out = root / f"seed{seed}"
    write_npy(out / "values.npy", values)
    write_json(out / "lines.json", lines)
    write_json(out / "genes.json", data.genes)
    torch.save({"weights": model.state_dict(), "config": jsonable(run)},
               out / "stage_one.pt")  # fmt: skip
    write_manifest(
        out,
        base_payload(config, seed)
        | {
            "embedding_config": str(config["embedding"]),
            "embedding_config_sha256": file_sha256(Path(config["embedding"])),
            "wide_expression": str(paths["wide_expression"]),
            "stack_residuals": str(paths["stack_residuals"]),
            "telemetry": report
            | {
                "stage_one": {
                    "epochs": len(history) - 1,
                    "stop_loss": [h["stop_loss"] for h in history],
                },
                "gene_pca_explained": [float(v) for v in explained],
                "inputs": counts,
            },
        },
    )
    log.info("node tables, seed %d: %s", seed, report)
