"""The node tables of stage one (``gi_node_tables``) on the synthetic world of
``test_embedding``: every SL line has a row, each column is centred per gene on the
SL training lines, and the stage-one columns are the gene-in-line embedding minus that
on the reference input."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments.sl import embedding, gi_node_tables
from tests.experiments.sl.test_embedding import CONFIG, world

TINY = CONFIG | {"model": CONFIG["model"] | {"head": "decoupled", "fusion": "adapter"}}


def tiny() -> tuple[embedding.Data, embedding.GeneLineModel, list[str]]:
    data = world()[0]
    torch.manual_seed(0)
    model = embedding.build_model(TINY, data)
    # a model that reads its lines: stage one for a few epochs
    embedding.fit_dependency(
        model, data, TINY | {"stage_one": TINY["stage_one"] | {"max_epochs": 2}},
        torch.Generator().manual_seed(0),
    )  # fmt: skip
    sl = [m for m in data.lines if m in set(data.rows["model_id"])]
    return data, model, sl


def inputs(root: Path, data: embedding.Data, lines: list[str]) -> pd.DataFrame:
    """A wide-expression cache of ``lines`` (value, silenced flag; one absent gene
    per line) and a stack residual table of every SL line."""
    rng = np.random.default_rng(1)
    root.mkdir()
    (root / "genes.json").write_text(json.dumps(data.genes))
    for i, model_id in enumerate(lines):
        values = np.stack(
            [rng.normal(size=len(data.genes)), rng.random(len(data.genes)) < 0.1], 1
        )
        values[i % len(data.genes)] = np.nan
        np.save(root / f"{model_id}.npy", values)
    sl = [m for m in data.lines if m in set(data.rows["model_id"])]
    return pd.DataFrame(
        rng.normal(size=(len(sl), len(data.genes))), index=sl, columns=data.genes
    )


def test_node_tables_cover_every_sl_line(tmp_path: Path):
    data, model, sl = tiny()
    stack = inputs(tmp_path / "wide", data, [m for m in sl if m != "test2"])
    with pytest.raises(ValueError, match="test2"):
        gi_node_tables.node_values(model, data, tmp_path / "wide", stack, TINY)
    stack = inputs(tmp_path / "wide_all", data, sl)
    with pytest.raises(ValueError, match="val1"):
        gi_node_tables.node_values(
            model, data, tmp_path / "wide_all", stack.drop(index="val1"), TINY
        )
    lines, values, _ = gi_node_tables.node_values(
        model, data, tmp_path / "wide_all", stack, TINY
    )
    assert lines == sl
    assert values.shape == (len(sl), len(data.genes) + 1, 35)
    assert values.dtype == np.float16
    assert not values[:, -1].any()


def test_node_tables_centred_on_training_lines(tmp_path: Path):
    data, model, sl = tiny()
    stack = inputs(tmp_path / "wide", data, sl)
    lines, values, report = gi_node_tables.node_values(
        model, data, tmp_path / "wide", stack, TINY
    )
    train = [lines.index(data.lines[i]) for i in data.training_lines]
    assert [lines[i] for i in train] == [f"train{i}" for i in range(8)]
    mean = values[train, :-1].astype(np.float64).mean(axis=0)
    np.testing.assert_allclose(mean, 0.0, atol=2e-3)
    # the held-out lines are not centred on themselves
    held = [i for i in range(len(lines)) if i not in train]
    assert np.abs(values[held, :-1].astype(np.float64).mean(axis=0)).max() > 0.05
    # an absent wide-expression entry is zero (the training mean) in both columns
    assert not values[0, 0, :2].any()
    assert report["training_lines"] == [f"train{i}" for i in range(8)]


def test_v1a_column_is_difference_from_reference():
    """On the raw columns, before the centring: ``embed(u, line) -
    embed(u, reference_line)``."""
    data, model, sl = tiny()
    at = [data.lines.index(m) for m in sl]
    raw = gi_node_tables.v1a_difference(model, data, at, chunk=7)
    model.eval()
    with torch.no_grad():
        u = model.gene_vectors()[:-1]
        reference = embedding.reference_line(model, data).block()
        base = model.embed(u, reference, reference.of(torch.arange(len(u))))[0]
        for i, line in enumerate(at):
            own = embedding.one_line(model, data, line, None, None).block()
            expected = model.embed(u, own, own.of(torch.arange(len(u))))[0] - base
            torch.testing.assert_close(raw[i], expected)
    assert raw.shape == (len(sl), len(data.genes), 32)
    assert raw.abs().amax() > 0
