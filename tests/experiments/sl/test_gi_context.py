"""The context step of the GI pretraining (plan Task 11): the cross-line target, the
patient-grouped line holdout, the rank pairs, the per-stratum readout, the balanced
sampling, and one tiny run on a synthetic world in the artifact forms of the batch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.data.depmap import read_line_identities
from src.data.io import write_json, write_npy, write_npz, write_parquet
from src.experiments.sl import gi_context, gi_pretrain
from src.model.sl_second_order import LocalNetworkContextEncoder

CONFIG = "configs/sl/gi_pretrain_w1.yaml"


def table(rows: list[tuple]) -> pd.DataFrame:
    """Context rows: (study, gene_a, gene_b, model_id, list_id, y, call)."""
    frame = pd.DataFrame(
        rows, columns=["study", "gene_a", "gene_b", "model_id", "list_id", "y", "call"]
    )
    return frame.assign(combinatorial=True, weight=1.0, source="C1")


def test_target_is_cross_line_deviation():
    frame = table(
        [
            ("S", "A", "B", "L1", "S|L1", 3.0, 1),
            ("S", "A", "B", "L1", "S|L1b", 1.0, 0),
            ("S", "A", "B", "L2", "S|L2", -1.0, 0),
            ("S", "A", "B", "L3", "S|L3", 5.0, 1),
            ("S", "C", "D", "L1", "S|L1", 2.0, 0),
            ("S", "C", "D", "L3", "S|L3", 0.0, 0),
            ("T", "A", "B", "L2", "T|L2", 7.0, 1),
            ("T", "A", "B", "L4", "T|L4", 1.0, 0),
        ]
    )
    out = gi_context.deviation(frame, holdout={"L3"})
    fit = out[~out["holdout"]]
    # zero mean over the fit lines, each line the mean of its screens
    per_line = fit.groupby([*gi_context.GROUP, "model_id"])["dy"].mean()
    assert np.allclose(per_line.groupby(level=gi_context.GROUP).mean(), 0.0)
    # (S, C, D) has one fit line: no deviation to learn, dropped with its holdout row
    assert not ((out["gene_a"] == "C") & (out["study"] == "S")).any()
    held = out[out["holdout"]]
    # L1 counts once (its screens 3 and 1 average to 2): the fit mean is (2 - 1) / 2
    assert held["dy"].tolist() == [5.0 - 0.5]
    assert out.loc[out["study"] == "T", "dy"].tolist() == [3.0, -3.0]


def test_holdout_lines_grouped_by_patient():
    lines = [f"L{i:02d}" for i in range(40)]
    # patients of two lines each, one of three
    patients = pd.Series({m: f"P{i // 2}" for i, m in enumerate(lines)})
    patients["L39"] = patients["L37"]
    held = gi_context.holdout_lines(lines, patients, 0.1, excluded=["V1"])
    assert 4 <= len(held) <= 6
    held_patients = set(patients[held])
    assert not held_patients & set(patients[sorted(set(lines) - set(held))])
    assert held == gi_context.holdout_lines(lines, patients, 0.1, excluded=["V1"])
    with pytest.raises(ValueError, match="V1"):
        gi_context.holdout_lines([*lines, "V1"], patients, 0.1, excluded=["V1"])
    with pytest.raises(ValueError, match="patient"):
        gi_context.holdout_lines([*lines, "L99"], patients, 0.1, excluded=[])


def test_rank_pairs_need_margin():
    frame = table(
        [
            ("S", "A", "B", "L1", "S|L1", 2.0, np.nan),
            ("S", "A", "B", "L2", "S|L2", 1.5, np.nan),  # 0.5 below L1: no pair
            ("S", "A", "B", "L3", "S|L3", 0.6, np.nan),  # 1.4 below L1: a pair
            ("S", "A", "B", "L1", "S|L1b", 0.0, np.nan),  # the same line as row 0
            ("S", "C", "D", "L1", "S|L1", 0.3, 1),  # a flip, 0.2 apart: a pair
            ("S", "C", "D", "L2", "S|L2", 0.1, 0),
            ("T", "C", "D", "L3", "T|L3", -3.0, np.nan),  # another study
        ]
    )
    hi, lo = gi_context.rank_pairs(frame, margin=1.0)
    assert sorted(zip(hi.tolist(), lo.tolist())) == [(0, 2), (1, 3), (4, 5)]


def test_readout_per_stratum():
    readout = gi_context.Readout()
    with torch.no_grad():
        readout.weight.copy_(torch.randn(3, 32))
    dz = torch.randn(6, 32)
    stratum = torch.tensor([0, 1, 2, 2, 1, 0])
    out = readout(dz, stratum)
    expected = (dz * readout.weight[stratum]).sum(-1)
    assert torch.allclose(out, expected)
    with torch.no_grad():
        readout.weight[1] += 5.0
    changed = readout(dz, stratum) != out
    assert changed.tolist() == (stratum == 1).tolist()


def test_balanced_sampling():
    big = [
        ("Big", f"g{i}", "B", f"L{i % 2}", f"Big|L{i % 2}", 0.0, 0) for i in range(1000)
    ]
    small = [
        ("Small", f"g{i}", "B", f"L{i % 2}", f"Small|L{i % 2}", 0.0, 0)
        for i in range(100)
    ]
    frame = table(big + small)
    p = gi_context.balanced_weights(frame)
    assert np.isclose(p.sum(), 1.0)
    draws = np.random.default_rng(0).choice(len(frame), 20_000, p=p)
    share = (frame["study"].to_numpy()[draws] == "Big").mean()
    assert abs(share - 0.5) < 0.02


# --- one tiny run in the artifact forms of the batch contract ---------------------

GENES = [f"G{i}" for i in range(8)]
LINES = [f"ACH-9{i:05d}" for i in range(12)]


def world(tmp_path: Path, *, static_seed: int = 0, drop_static_key: bool = False):
    """A gi_pretrain config over a synthetic ``<paths.out>``: the sources, relations,
    node tables of seed 0 and the ``s1`` static table of ``static_seed``."""
    rng = np.random.default_rng(0)
    tmp_path.mkdir(parents=True, exist_ok=True)
    raw = yaml.safe_load(open(CONFIG))
    out = tmp_path / "out"
    raw["paths"]["out"] = str(out)
    raw["paths"]["model"] = str(tmp_path / "Model.csv")
    raw["labels"] = str(tmp_path / "labels.parquet")
    raw["train"].update(batch=16, max_epochs=3, patience=2)
    path = tmp_path / "gi.yaml"
    path.write_text(yaml.safe_dump(raw))
    config = gi_pretrain.load_config(path)
    config["path"] = str(path)

    split = json.load(open(config["split"]))
    known = set(read_line_identities(Path(config["identities"])).index)
    models = [m for m in [*split["val"], *split["test"]] if m not in known] + LINES
    patients = [f"P{m}" for m in models]
    patients[-1] = patients[-2]  # two training lines of one patient
    pd.DataFrame(
        {"ModelID": models, "PatientID": patients, "OncotreeLineage": "Lung"}
    ).to_csv(raw["paths"]["model"], index=False)

    keys = pd.DataFrame(
        {
            "gene_a": ["G0", "G2", "G4"],
            "gene_b": ["G1", "G3", "G5"],
            "combinatorial": [True, True, False],
        }
    )
    rows = []
    for k, key in keys.iterrows():
        for m in LINES:
            y = float(rng.normal()) + (2.0 if m in LINES[:4] else 0.0)
            rows.append((key.gene_a, key.gene_b, y, 1.0, "C1", "St", m, f"St|{m}",
                         key.combinatorial, int(y > 1.0)))  # fmt: skip
    c1 = pd.DataFrame(rows, columns=[*gi_pretrain_columns(), "label"])
    write_parquet(tmp_path / "labels.parquet",
                  c1[["list_id", "gene_a", "gene_b", "model_id", "label"]])  # fmt: skip
    sources = out / "gi_sources"
    write_parquet(sources / "C1.parquet", c1.drop(columns="label"))
    write_parquet(sources / "C2.parquet", c1.iloc[:0, :7])
    write_json(
        sources / "manifest.json",
        gi_pretrain.base_payload(config, None) | {"training_lines": LINES},
    )

    relations = out / "pair_relations"
    write_parquet(relations / "keys.parquet", keys.assign(stratum=[0, 1, 2]))
    write_npy(relations / "relations.npy", rng.normal(size=(3, 13)).astype(np.float32))
    nodes = np.full((3, 16), len(GENES))
    nodes[:, :2] = [[0, 1], [2, 3], [4, 5]]
    nodes[:, 10] = [6, 7, 6]
    for slots in ("reporters", "string"):
        write_npz(relations / f"nodes_{slots}.npz", nodes=nodes,
                  roles=np.zeros((3, 16), np.int64), mask=nodes != len(GENES),
                  genes=np.array(GENES))  # fmt: skip
    gi_pretrain.write_manifest(relations, gi_pretrain.base_payload(config, None))

    tables = out / "node_tables"
    write_npz(tables / "gene_pca.npz", genes=np.array(GENES),
              values=rng.normal(size=(8, 64)).astype(np.float32))  # fmt: skip
    values = rng.normal(size=(len(LINES), len(GENES) + 1, 35)).astype(np.float16)
    values[:, -1] = 0
    write_npy(tables / "seed0" / "values.npy", values)
    write_json(tables / "seed0" / "lines.json", LINES)
    write_json(tables / "seed0" / "genes.json", GENES)
    gi_pretrain.write_manifest(tables / "seed0", gi_pretrain.base_payload(config, 0))

    static = out / "static" / "s1" / "seed0"
    shown = keys.iloc[1:] if drop_static_key else keys
    write_parquet(static / "keys.parquet", shown)
    write_npy(static / "z_pair.npy",
              rng.normal(size=(len(shown), 64)).astype(np.float32))  # fmt: skip
    gi_pretrain.write_manifest(
        static,
        gi_pretrain.base_payload(config, static_seed)
        | {"relations_sha256": gi_pretrain.file_sha256(relations / "relations.npy")},
    )
    return config


def gi_pretrain_columns() -> list[str]:
    from src.data.builders.gi_sources.common import GI_COLUMNS

    return [*GI_COLUMNS, "list_id", "combinatorial"]


def test_run_writes_the_contract_artifacts_and_the_regularisation_batch(tmp_path):
    config = world(tmp_path)
    gi_context.run(config, 0, "s1", "cpu")
    root = Path(config["paths"]["out"]) / "context" / "s1" / "seed0"
    manifest = gi_pretrain.read_manifest(root, gi_pretrain.base_payload(config, 0))
    assert manifest["static"] == "s1" and manifest["slots"] == "reporters"
    assert (
        manifest["stage1a_inputs"] is True and manifest["gi_config"] == config["path"]
    )
    held = manifest["holdout_lines"]
    assert held and set(held) < set(LINES)
    for name in ("holdout_tail_spearman", "holdout_cross_line_ordering",
                 "shuffled_line_control"):  # fmt: skip
        assert name in manifest["telemetry"]
    saved = torch.load(root / "encoder.pt")
    assert saved["kwargs"] == {"node_inputs": 35, "relations": 13, "static": True}
    encoder = LocalNetworkContextEncoder(**saved["kwargs"])
    encoder.load_state_dict(saved["weights"])
    readout = torch.load(root / "readout.pt")
    assert set(readout) == {"weight"} and readout["weight"].shape == (3, 32)

    loss_of = gi_context.gi_reg_batch(root, 0, "cpu")
    loss = loss_of(encoder, gi_context.load_readout(root, "cpu"))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters()
    )
    with pytest.raises(ValueError, match="seed"):
        gi_context.gi_reg_batch(root, 1, "cpu")


def test_run_refuses_a_static_table_of_another_seed_or_without_a_key(tmp_path):
    with pytest.raises(ValueError, match="seed"):
        gi_context.run(world(tmp_path / "a", static_seed=1), 0, "s1", "cpu")
    with pytest.raises(ValueError, match="not in the static pair table"):
        gi_context.run(world(tmp_path / "b", drop_static_key=True), 0, "s1", "cpu")


def test_stage1b_only_zeroes_stage_one_columns_and_reads_string_slots(tmp_path):
    config = world(tmp_path)
    inputs = gi_context.load_inputs(
        config, 0, "stage1b_only", set(), torch.device("cpu")
    )
    assert inputs.slots == "string"
    batch = inputs.node_values(torch.arange(3))
    assert batch[..., 2:].abs().sum() == 0 and batch[..., :2].abs().sum() > 0
    no_static = gi_context.load_inputs(
        config, 0, "no_static", set(), torch.device("cpu")
    )
    assert no_static.z_pair is None
