import json

import numpy as np
import pandas as pd

from src.data.builders.gi_sources.common import GI_COLUMNS
from src.experiments.sl import gi_pretrain, gi_sources


def _table(rows, source, study="s", model_id=""):
    return pd.DataFrame(
        [(a, b, y, 1.0, source, study, model_id) for a, b, y in rows],
        columns=GI_COLUMNS,
    )


def test_build_writes_every_table_and_sorts_head_s1(tmp_path, monkeypatch):
    config = gi_pretrain.load_config(gi_pretrain.Path("configs/sl/gi_pretrain_w1.yaml"))
    config["paths"] = {**config["paths"], "out": str(tmp_path)}
    genes = ["AAA", "BBB", "CCC", "DDD"]
    monkeypatch.setattr(gi_sources, "gene_axis", lambda path: genes)
    monkeypatch.setattr(gi_sources, "stage_one_axis", lambda path: genes)
    monkeypatch.setattr(gi_sources, "human_mapper", lambda path, g: lambda s: s)
    monkeypatch.setattr(gi_sources, "rule_pmids", lambda rules, studies: {"1"})
    monkeypatch.setattr(gi_sources, "guard_lines", lambda *a: None)
    pd.DataFrame({"x": [0]}).to_parquet(tmp_path / "labels.parquet")
    config["labels"] = str(tmp_path / "labels.parquet")
    c1 = _table([("BBB", "AAA", 1.0), ("AAA", "ZZZ", 1.0)], "C1", model_id="ACH-1")
    c1 = c1.assign(list_id="x|1", combinatorial=False)  # ZZZ is off the axis
    single = _table([("DDD", "CCC", 2.0)], "S1", model_id="ACH-2")
    monkeypatch.setattr(
        gi_sources,
        "train_continuous",
        lambda *a: (c1, single, {"training_lines": ["ACH-1", "ACH-2"]}),
    )
    hap1 = _table([("AAA", "BBB", 3.0)], "S1", "Billmann2026", "ACH-002475")
    hap1.attrs = {"orientation_pearson": np.float64(0.1)}
    monkeypatch.setattr(gi_sources, "read_billmann", lambda *a: hap1)
    monkeypatch.setattr(
        gi_sources,
        "read_extra_human",
        lambda *a: (_table([], "S1"), _table([], "C2")),
    )
    monkeypatch.setattr(
        gi_sources, "read_yeast", lambda sga, orth, species, *a: _table([], species)
    )
    monkeypatch.setattr(
        gi_sources, "read_curated", lambda *a: _table([("AAA", "CCC", 1.0)], "S3")
    )
    keys = pd.DataFrame({"gene_a": ["AAA"], "gene_b": ["DDD"]})
    monkeypatch.setattr(
        gi_sources,
        "read_comb_perturbseq",
        lambda *a: (keys, np.zeros((1, 64), np.float32)),
    )

    gi_sources.build(config)

    root = tmp_path / "gi_sources"
    s1 = pd.read_parquet(root / "S1.parquet")
    assert (s1["gene_a"] < s1["gene_b"]).all() and len(s1) == 2
    # C1 keeps the anchor orientation and its key flag
    assert pd.read_parquet(root / "C1.parquet")[
        ["gene_a", "combinatorial"]
    ].values.tolist() == [["BBB", False]]
    for name in ("S2a", "S2b", "S3", "C2", "S4_keys"):
        assert (root / f"{name}.parquet").is_file()
    assert np.load(root / "S4_residuals.npy").shape == (1, 64)
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["seed"] is None and manifest["training_lines"] == ["ACH-1", "ACH-2"]
    assert manifest["tables"]["S1"]["Billmann2026"]["orientation_pearson"] == 0.1
    assert manifest["tables"]["C1"]["dropped_off_axis"] == 1
    assert len(manifest["holdout_genes"]) == 0  # round(0.1 * 4) genes
    gi_pretrain.read_manifest(root, gi_pretrain.base_payload(config, None))
