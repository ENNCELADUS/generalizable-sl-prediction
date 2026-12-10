import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.experiments.sl import gi_static
from src.experiments.sl.gi_pretrain import base_payload, write_manifest
from src.experiments.sl.second_order import KEY_COLUMNS

SPLIT = "configs/benchmarks/cell_line_sl_split.json"
GENES = [f"G{i:02d}" for i in range(60)]
HOLDOUT = GENES[::10]
HEADS = ["S1", "S2a", "S2b", "S3", "S4"]


def world(tmp: Path, *, heads: list[str]) -> dict:
    """A small GI world: y of Head S1 follows a shared-complex flag (relation column 3;
    the genes of one parity share a complex), which the gene vectors do not encode."""
    rng = np.random.default_rng(0)
    config = {
        "split": SPLIT,
        "embedding": str(tmp / "embedding.yaml"),
        "labels": str(tmp / "labels.parquet"),
        "paths": {"out": str(tmp / "out"), "reporters": str(tmp / "reporters.npz")},
        "static_variants": {"s1": ["S1"], "max": HEADS},
        "s1_tables": {"s1": "S1", "max": "S1"},
        "loss": {
            "delta": 1.0,
            "tau_static": 1.5,
            "sigma": 1.0,
            "alpha_neg": 4.0,
            "alpha_pos": 2.0,
            "w_max": 5.0,
            "lambda_s2": 0.5,
            "lambda_s3": 0.25,
            "lambda_s4": 0.05,
        },
        "train": {
            "head_ratio": {"S1": 4.0, "S2": 2.0, "S3": 1.0, "S4": 0.25},
            "batch": 128,
            "learning_rate": 1e-2,
            "weight_decay": 0.01,
            "max_epochs": 12,
            "patience": 3,
            "dropout": 0.1,
            "s4_dropout": 0.3,
            "width": 64,
            "pair_holdout_share": 0.2,
        },
    }
    np.savez(tmp / "reporters.npz", genes=np.array(GENES))
    sources = {}
    for name, dim in (("gene_text", 8), ("esmc_600m", 6), ("string_space", 4)):
        present = np.ones(len(GENES), dtype=bool)
        present[3] = name != "esmc_600m"
        np.savez(
            tmp / f"{name}.npz",
            axis=np.array(GENES),
            vectors=rng.normal(size=(len(GENES), dim)).astype(np.float32),
            present=present,
        )
        sources[name] = str(tmp / f"{name}.npz")
    (tmp / "embedding.yaml").write_text(yaml.safe_dump({"gene_sources": sources}))

    pairs = pd.DataFrame(
        [(a, b) for i, a in enumerate(GENES) for b in GENES[i + 1 :]],
        columns=["gene_a", "gene_b"],
    )
    anchors = pd.DataFrame(
        {"gene_a": ["OFFAXIS", "G03"], "gene_b": ["G05", "G07"], "combinatorial": False}
    )
    keys = (
        pd.concat([pairs.assign(combinatorial=True), anchors], ignore_index=True)
        .sort_values(KEY_COLUMNS, kind="mergesort")
        .reset_index(drop=True)
        .assign(stratum=1)
    )
    share = np.array(
        [
            int(a[1:]) % 2 == int(b[1:]) % 2 if c else False
            for a, b, c in keys.values[:, :3]
        ]
    )
    relations = rng.normal(scale=0.1, size=(len(keys), 13)).astype(np.float32)
    relations[:, 3] = share
    rel_root = tmp / "out" / "pair_relations"
    rel_root.mkdir(parents=True)
    keys.to_parquet(rel_root / "keys.parquet")
    np.save(rel_root / "relations.npy", relations)
    write_manifest(rel_root, base_payload(config, None))

    src = tmp / "out" / "gi_sources"
    src.mkdir(parents=True)
    write_manifest(src, {**base_payload(config, None), "holdout_genes": HOLDOUT})
    on_pairs = keys["combinatorial"].to_numpy()
    s1_share = share[on_pairs]
    gi = pairs.assign(
        y=2.0 * s1_share + rng.normal(scale=0.5, size=len(pairs)),
        weight=1.0,
        source="S1",
        study="hap1",
        model_id="",
    )
    gi.to_parquet(src / "S1.parquet")
    if "S2a" in heads:
        for name in ("S2a", "S2b"):
            part = gi.sample(300, random_state=len(name) + ord(name[-1]))
            part.assign(
                y=rng.normal(size=300), weight=rng.uniform(0.2, 1.0, 300), source=name
            ).to_parquet(src / f"{name}.parquet")
        gi.sample(200, random_state=3).assign(
            y=rng.choice([1.0, 0.0, -1.0], 200), source="S3"
        ).to_parquet(src / "S3.parquet")
        gi[["gene_a", "gene_b"]].iloc[200:212].to_parquet(src / "S4_keys.parquet")
        np.save(src / "S4_residuals.npy", rng.normal(size=(12, 64)).astype(np.float32))
    gi.head(30).assign(combinatorial=True).to_parquet(src / "C1.parquet")
    gi.iloc[30:40].assign(source="C2").to_parquet(src / "C2.parquet")
    pd.DataFrame(
        {
            "gene_a": ["G02", "OFFAXIS", "G03", "G10"],
            "gene_b": ["G01", "G05", "G07", "G11"],
            "design": ["dual", "anchor", "anchor", "dual"],
            "label": [1.0, 0.0, 1.0, np.nan],
        }
    ).to_parquet(tmp / "labels.parquet")
    return config


def test_head_sampling_ratio():
    weights = gi_static.head_weights(
        {"S1": 4.0, "S2": 2.0, "S3": 1.0, "S4": 0.25},
        {"S1": 9000, "S2a": 600, "S2b": 200, "S3": 50, "S4": 12},
    )
    schedule = gi_static.head_schedule(weights, 7000, np.random.default_rng(0))
    share = pd.Series(schedule).value_counts() / len(schedule)
    expected = {"S1": 4.0, "S2": 2.0, "S3": 1.0, "S4": 0.25}
    found = {"S1": share["S1"], "S2": share["S2a"] + share["S2b"]}
    found |= {"S3": share["S3"], "S4": share["S4"]}
    for head, ratio in expected.items():
        assert found[head] == pytest.approx(ratio / 7.25, rel=0.05)
    # S2a and S2b share S2 by their rows
    assert share["S2a"] == pytest.approx(3 * share["S2b"], rel=0.05)


def test_holdout_is_gene_disjoint(tmp_path):
    config = world(tmp_path, heads=HEADS)
    out = Path(config["paths"]["out"])
    keys = pd.read_parquet(out / "pair_relations" / "keys.parquet")
    s1 = pd.read_parquet(out / "gi_sources" / "S1.parquet")
    # a second study of the first 100 pairs: a pair is held with all its rows
    twice = pd.concat([s1, s1.head(100).assign(study="other")], ignore_index=True)
    twice.to_parquet(out / "gi_sources" / "S1_twice.parquet")
    tables, held = gi_static.read_heads(
        out / "gi_sources",
        HEADS,
        GENES,
        gi_static.key_lookup(keys),
        frozenset(HOLDOUT),
        "S1_twice",
        0.2,
    )
    is_held = np.isin(GENES, HOLDOUT)
    by_genes, by_pairs = held["genes"], held["pairs"]
    held_pairs = set(zip(by_pairs.a, by_pairs.b))
    for head, rows in tables.items():
        assert len(rows.y) > 0
        assert not (is_held[rows.a] | is_held[rows.b]).any(), head
        assert not held_pairs & set(zip(rows.a, rows.b)), head
    assert (is_held[by_genes.a] | is_held[by_genes.b]).all()
    assert not (is_held[by_pairs.a] | is_held[by_pairs.b]).any()
    assert len(by_genes.y) + len(by_pairs.y) + len(tables["S1"].y) == len(twice)
    free = ~(s1["gene_a"].isin(HOLDOUT) | s1["gene_b"].isin(HOLDOUT))
    assert len(held_pairs) == round(0.2 * free.sum())
    # a GI key without relations is refused
    with pytest.raises(ValueError, match="not in pair_relations"):
        gi_static.key_lookup(keys.iloc[1:])(s1.assign(combinatorial=True).head(3), "S1")


def test_refit_reads_epoch_count(tmp_path):
    config = world(tmp_path, heads=HEADS)
    root = Path(config["paths"]["out"]) / "static" / "max"
    with pytest.raises(ValueError, match="epochs.json"):
        gi_static.run(config, 1, "max", "cpu", holdout=False)
    gi_static.run(config, 0, "max", "cpu", holdout=True)
    epochs = json.loads((root / "epochs.json").read_text())["epochs"]
    assert 1 <= epochs <= config["train"]["max_epochs"]

    gi_static.run(config, 1, "max", "cpu", holdout=False)
    seed = root / "seed1"
    manifest = json.loads((seed / "manifest.json").read_text())
    assert manifest["epochs"] == epochs and len(manifest["train_loss"]) == epochs
    assert manifest["seed"] == 1 and manifest["heads"] == HEADS
    keys = pd.read_parquet(seed / "keys.parquet")
    assert list(keys.columns) == KEY_COLUMNS
    assert keys.equals(keys.sort_values(KEY_COLUMNS).reset_index(drop=True))
    assert not keys.duplicated().any()
    # benchmark (G10-G11 has no label) + 30 C1 + 10 C2 keys
    assert ("OFFAXIS", "G05", False) in set(map(tuple, keys.values))
    assert ("G10", "G11", True) not in set(map(tuple, keys.values))
    z = np.load(seed / "z_pair.npy")
    assert z.shape == (len(keys), 64) and z.dtype == np.float32
    assert np.isfinite(z).all()
    saved = torch.load(seed / "encoder.pt")
    assert saved["heads"] == {"S1": 1, "S2a": 1, "S2b": 1, "S3": 3, "S4": 64}
    assert saved["relations"] == 13
    assert saved["sources"] == {"gene_text": 8, "esmc_600m": 6, "string_space": 4}

    # an epoch count written under another split is refused
    held = json.loads((root / "manifest.json").read_text())
    (root / "manifest.json").write_text(json.dumps({**held, "split_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="another split_sha256"):
        gi_static.run(config, 2, "max", "cpu", holdout=False)


def test_a_derived_table_of_another_split_is_refused(tmp_path):
    config = world(tmp_path, heads=["S1"])
    config["s1_tables"]["s1"] = "S1_called"
    src = Path(config["paths"]["out"]) / "gi_sources"
    (src / "S1_called.parquet").write_bytes((src / "S1.parquet").read_bytes())
    record = base_payload(config, None)
    (src / "s1_tables.json").write_text(json.dumps(record | {"split_sha256": "x"}))
    with pytest.raises(ValueError, match="another split"):
        gi_static.run(config, 0, "s1", "cpu", holdout=True)
    (src / "s1_tables.json").write_text(json.dumps(record))
    gi_static.run(config, 0, "s1", "cpu", holdout=True)
    # an epoch count of before the holdout of pairs is refused at the refit
    path = Path(config["paths"]["out"]) / "static" / "s1" / "manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["gene_holdout"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="gene holdout"):
        gi_static.run(config, 0, "s1", "cpu", holdout=False)


def test_s1_variant_ignores_other_heads(tmp_path):
    # the S2-S4 tables do not exist: opening one would fail
    config = world(tmp_path, heads=["S1"])
    gi_static.run(config, 0, "s1", "cpu", holdout=True)
    gi_static.run(config, 0, "s1", "cpu", holdout=False)
    saved = torch.load(
        Path(config["paths"]["out"]) / "static" / "s1" / "seed0" / "encoder.pt"
    )
    assert saved["heads"] == {"S1": 1}


def test_planted_static_signal(tmp_path):
    config = world(tmp_path, heads=["S1"])
    gi_static.run(config, 0, "s1", "cpu", holdout=True)
    record = json.loads(
        (Path(config["paths"]["out"]) / "static" / "s1" / "epochs.json").read_text()
    )
    assert record["spearman"] > 0.5
    assert record["shuffled_pair_control"] < record["spearman"]
    assert set(record) >= {"pearson", "tail_auprc", "holdout_rows", "history"}
    assert set(record["gene_holdout"]) >= {"spearman", "tail_auprc", "rows", "genes"}


def test_gene_in_no_source_is_refused(tmp_path):
    config = world(tmp_path, heads=["S1"])
    for name in ("gene_text", "esmc_600m", "string_space"):
        stored = dict(np.load(tmp_path / f"{name}.npz"))
        stored["present"][4] = False
        np.savez(tmp_path / f"{name}.npz", **stored)
    with pytest.raises(
        ValueError, match="1 genes of the GI keys are in no gene source"
    ):
        gi_static.run(config, 0, "s1", "cpu", holdout=True)
