"""A check before the arms of the static pair encoder (GI-definition design
``docs/specs/2026-12-10-sl-gi-definition-design.md`` §5.3, local), with no training:
does a trained SL model already order the GI rows that the encoder learns from?

It loads ``best.pt`` of one finished ``sl-embedding`` run and scores, with the model's
pair head on the reference input (the genes alone, no line), the rows of Head S1 that
touch a holdout gene of the GI pretraining (the rows of the static encoder's gene
holdout). For each of two targets (``S1``: every score; ``S1_called``: a HAP1 pair has
the target 0 unless the study calls a GI) and three groups of rows (every row, the
HAP1 rows, the rows of the other studies) it reports the Spearman and Pearson
correlation and the AUPRC of the SL tail (``y >= loss.tau_static``), as
``gi_static.telemetry`` does for the encoder. The SL model trained on the labels of
the single-line benchmark studies, so only the HAP1 rows are new to it. Every row
is scored as a combinatorial pair (an anchor row of another study too).

``python -m src.experiments.sl.gi_base_check RUN_DIR CONFIG GI_CONFIG --out FILE.json``
(``CONFIG``: the run's ``sl_embedding`` config file as the current code reads it; the
config that an older run stored can lack a key that the code now needs. The weights
must fit the model of that config, and the stored seed replaces its seed.)"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score

from src.data.builders.gi_sources.billmann2026 import STUDY as HAP1_STUDY
from src.data.io import write_json
from src.experiments.sl import embedding
from src.experiments.sl.gi_pretrain import base_payload, load_config, read_manifest

TABLES = ("S1", "S1_called")


@embedding.scoring
def reference_scores(
    model: Any,
    data: embedding.Data,
    config: Mapping[str, Any],
    a: np.ndarray,
    b: np.ndarray,
) -> np.ndarray:
    """The SL logit of each combinatorial pair (gene positions ``a``, ``b``) on the
    reference input."""
    device = data.device
    u = model.gene_vectors()
    tokens = embedding.reference_line(model, data)
    features = embedding.line_features(model, data, u, tokens, config)
    rows = embedding.PairRows(
        line=torch.zeros(len(a), dtype=torch.long, device=device),
        a=torch.tensor(a, device=device),
        b=torch.tensor(b, device=device),
        combinatorial=torch.ones(len(a), dtype=torch.bool, device=device),
        label=torch.zeros(len(a), device=device),
        draws={},
        cross=[],
    )
    chunk = int(config["eval"]["rows_per_chunk"])
    parts = [
        embedding.row_scores(
            model,
            rows,
            u,
            torch.arange(start, min(start + chunk, len(a)), device=device),
            tokens,
            features,
        ).cpu()
        for start in range(0, len(a), chunk)
    ]
    return torch.cat(parts).numpy().astype(np.float64)


def different(stored: Any, current: Any, at: str = "") -> list[str]:
    """The keys of the run's stored config whose value in the current config file
    is another (a key that only the current file has is a later addition)."""
    if isinstance(stored, Mapping) and isinstance(current, Mapping):
        return [
            where
            for key, value in stored.items()
            for where in (
                different(value, current[key], f"{at}.{key}")
                if key in current
                else [f"{at}.{key}"]
            )
        ]
    return [] if stored == current else [at]


def measured(score: np.ndarray, y: np.ndarray, tail: float) -> dict[str, float]:
    is_tail = y >= tail
    return {
        "rows": len(y),
        "spearman": float(spearmanr(score, y)[0]),
        "pearson": float(pearsonr(score, y)[0]),
        "tail_auprc": float(average_precision_score(is_tail, score)),
        "tail_share": float(is_tail.mean()),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="a finished sl-embedding run")
    parser.add_argument("config", type=Path, help="the run's sl_embedding config")
    parser.add_argument("gi_config", type=Path, help="the sl_gi_pretrain config")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    saved = torch.load(args.run_dir / "best.pt", map_location="cpu")
    config = embedding.load_config(args.config)
    config["seed"] = saved["config"]["seed"]
    differs = different(saved["config"], config)
    if differs:
        raise ValueError(f"{args.config} is not the config of the run: {differs}")
    if config["model"]["second_order"] is not None or config["model"]["pair_channels"]:
        raise ValueError(f"{args.run_dir}: a model with pair inputs has no such score")
    data, _, _ = embedding.load_data(config, torch.device(args.device))
    model = embedding.build_model(config, data)
    model.load_state_dict(saved["weights"])
    gi = load_config(args.gi_config)
    src = Path(gi["paths"]["out"]) / "gi_sources"
    held = read_manifest(src, base_payload(gi, None))["holdout_genes"]
    at, result = pd.Index(data.genes), {"run": args.run_dir.name, "tables": {}}
    for table in TABLES:
        frame = pd.read_parquet(
            src / f"{table}.parquet", columns=["gene_a", "gene_b", "y", "study"]
        )
        frame = frame[frame["gene_a"].isin(held) | frame["gene_b"].isin(held)]
        a, b = at.get_indexer(frame["gene_a"]), at.get_indexer(frame["gene_b"])
        if (a < 0).any() or (b < 0).any():
            raise ValueError(f"{table}: a gene off the model's gene axis")
        score = reference_scores(model, data, config, a, b)
        y, hap1 = frame["y"].to_numpy(), (frame["study"] == HAP1_STUDY).to_numpy()
        tail = gi["loss"]["tau_static"]
        result["tables"][table] = {
            "every row": measured(score, y, tail),
            "HAP1": measured(score[hap1], y[hap1], tail),
            "other studies": measured(score[~hap1], y[~hap1], tail),
        }
    write_json(args.out, result)
    for table, groups in result["tables"].items():
        for group, record in groups.items():
            print(table, group, {k: round(v, 4) for k, v in record.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
