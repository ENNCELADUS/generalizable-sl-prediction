from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments.sl import embedding
from tests.fixtures import ladder


@pytest.mark.parametrize("aligned", [False, True])
def test_load_data_joins_each_line_once_and_scales_on_fit(tmp_path, aligned):
    ladder.build_world(tmp_path)
    # Rebuild pseudo-bulk for the linear model’s gene panel.
    (tmp_path / "prepared/pseudobulk/manifest.json").unlink()
    bulk = ladder.BULK_LABELLED[0]
    extra = ladder.BULK_UNLABELLED[0]
    held = [ladder.VAL[0], ladder.TEST[0]]
    lines = [ladder.TRAIN[0], bulk, extra, *held]
    labels = tmp_path / "labels.parquet"
    pd.DataFrame(
        dict(
            model_id=lines,
            gene_a="G0",
            gene_b="G1",
            label=1,
            design="pair",
            study_id="study",
            list_id="list",
            condition="genetic",
        )
    ).to_parquet(labels)
    config = embedding.load_config(Path("configs/sl/embedding_direct_bulk_lines.yaml"))
    source = tmp_path / "source.npz"
    np.savez(source, axis=["G0", "G1"], vectors=np.eye(2), present=[True, True])
    config.update(
        alignment={"weight": 1.0, "components": None} if aligned else None,
        split=tmp_path / "split.json",
        linear_model=tmp_path / "linear_model.yaml",
        labels=labels,
        gene_sources={"gene_text": source},
        cell_embeddings=None,
        line_term=None,
    )

    data, base, counts = embedding.load_data(config, torch.device("cpu"))

    assert len(data.lines) == len(set(data.lines))
    assert counts["bulk_training_lines"] == 2
    assert data.rows.model_id.tolist() == lines
    assert [data.lines[i] for i in data.rows.line] == lines
    fit = [data.lines[i] for i in data.fit]
    assert bulk in fit and extra not in fit
    if aligned:
        assert [data.lines[i] for i in data.bulk_stop] == [bulk]
    scaled = [
        i
        for i in data.fit.tolist()
        if not aligned or data.lines[i] in base.bridge.bulk.index
    ]
    x = data.expression[scaled]
    torch.testing.assert_close(x.mean(0), torch.zeros(x.size(1)), atol=1e-6, rtol=0)
    torch.testing.assert_close(x.std(0), torch.ones(x.size(1)))
    values = base.gene_effect.loc[fit, data.genes].to_numpy()
    for i in [*data.fit, *data.stop]:
        raw = base.gene_effect.loc[data.lines[i], data.genes].to_numpy()
        np.testing.assert_allclose(
            data.targets[i], (raw - values.mean()) / values.std(), atol=1e-6
        )
    for line in [extra, *held]:
        assert data.targets[data.lines.index(line)].isnan().all()
