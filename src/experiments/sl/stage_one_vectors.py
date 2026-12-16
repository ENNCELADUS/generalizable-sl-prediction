"""The stage-one state of an SL embedding config and its gene vectors ``V(g, c)``.

A run of ``src.experiments.sl.embedding`` keeps only the model after stage two. This
command runs stage one alone, as ``embedding.train`` does (the same seed, generator
and parameters; the log gives the sha256 of the weights, which a full run of the same
config logs as ``stage-one weights``), and writes to
``<output_root>/stage_one_vectors/<run id>/``:

- ``stage_one.pt``: the model after stage one, before any SL update;
- ``vectors.npz``: ``lines``, ``genes`` and ``vectors`` (lines x genes x width,
  float16), the ``V`` of every gene in each line with every cell of the line;
  ``training_lines``, the SL training lines; ``stop_lines``, stage one's early-stop
  lines (no fit of a probe may read them);
- ``record.json``: the config, the stage-one history and the weights digest.

``python -m src.experiments.sl.stage_one_vectors CONFIG --run-id ID [--lines ID ...]``
(default lines: the SL training lines).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.io import jsonable, write_json, write_npz
from src.experiments.run_dir import git_revision
from src.experiments.sl.embedding import (
    Data,
    build_model,
    fit_dependency,
    line_tokens,
    load_config,
    load_data,
    part_generator,
    scoring,
    weights_digest,
)
from src.model.sl_embedding import GeneLineModel

log = logging.getLogger(__name__)


@scoring
def gene_vectors(
    model: GeneLineModel, data: Data, lines: Sequence[int], config: Mapping[str, Any],
    dtype: type = np.float16,
) -> np.ndarray:  # fmt: skip
    """``V`` (lines x genes x width, ``dtype``) of every gene in each line of ``lines``
    (positions in ``data.lines``), with every cell of the line."""
    u = model.gene_vectors()[:-1]
    chunk = int(config["eval"]["genes_per_chunk"])
    out = np.empty((len(lines), len(u), model.width), dtype=dtype)
    for i, line in enumerate(lines):
        tokens = line_tokens(model, data, torch.tensor([line]), None, None)
        for part in torch.arange(len(u), device=u.device).split(chunk):
            out[i, part.cpu().numpy()] = (
                model.embed(u[part], tokens, tokens.of(part))[0].cpu().numpy()
            )
    return out


def run(
    config: Mapping[str, Any], run_id: str, device: str, lines: Sequence[str] | None
) -> Path:
    if (
        config["model"]["knowledge_context"] is not None
        or config["stage_one"]["basal_part"] is not None
    ):
        raise ValueError("stage one has more than one part in this config")
    out = Path(config["output_root"]) / "stage_one_vectors" / run_id
    if (out / "record.json").exists():
        raise FileExistsError(f"{out} is finished; use a new --run-id")
    seed = int(config["seed"])
    torch.manual_seed(seed)
    data, _, counts = load_data(config, torch.device(device))
    model = build_model(config, data)
    history = fit_dependency(
        model, data, config, part_generator(seed, 0), model.backbone()
    )
    digest = weights_digest(model.backbone())
    log.info("stage-one weights: sha256 %s", digest)
    training = [data.lines[i] for i in data.training_lines.tolist()]
    wanted = training if lines is None else list(lines)
    position = {m: i for i, m in enumerate(data.lines)}
    absent = sorted(m for m in wanted if m not in position)
    if absent:
        raise ValueError(f"not lines of the model: {absent}")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"weights": model.state_dict(), "config": jsonable(config)},
        out / "stage_one.pt",
    )
    write_npz(
        out / "vectors.npz",
        lines=np.array(wanted),
        genes=np.array(data.genes),
        vectors=gene_vectors(model, data, [position[m] for m in wanted], config),
        training_lines=np.array(training),
        stop_lines=np.array([data.lines[i] for i in data.stop.tolist()]),
    )
    write_json(
        out / "record.json",
        {
            "config": config,
            "git": git_revision(),
            "counts": counts,
            "stage_one_digest": digest,
            "stage_one_history": history,
            "lines": len(wanted),
        },
    )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--lines", nargs="+", help="default: the SL training lines")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    out = run(load_config(args.config), args.run_id, args.device, args.lines)
    print(f"stage-one vectors: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
