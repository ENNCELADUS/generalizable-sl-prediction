import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.experiments.sl import gi_pretrain, pair_relations
from src.experiments.sl.pair_relations import (
    RELATION_COLUMNS,
    neighbourhoods,
    relations,
)
from src.experiments.sl.second_order import PaddedReporters, pad_reporter_sets

GENES = ["A", "B", "C1", "C2", "P1", "P2", "P3", "P4", "P5", "P6", "R1", "R2", "S1"]
AT = {g: i for i, g in enumerate(GENES)}
PAD = len(GENES)


def reference():
    # A has 6 paralogs, the closest first; P1 is also a complex co-member of A and B.
    paralogs = pd.DataFrame(
        {
            "gene": ["A"] * 6 + ["P1", "B"],
            "paralog": ["P1", "P2", "P3", "P4", "P5", "P6", "A", "S1"],
            "identity": [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 90.0, 30.0],
        }
    )
    complexes = pd.DataFrame(
        {
            # complex 1 (size 5): A, B, C2, P1, R1; complex 2 (size 3): A, B, C1
            "complex_id": [1, 1, 1, 1, 1, 2, 2, 2],
            "gene": ["A", "B", "C2", "P1", "R1", "A", "B", "C1"],
        }
    )
    return SimpleNamespace(paralogs=paralogs, complexes=complexes)


EDGES = pd.DataFrame(
    {
        "gene_a": ["A", "A", "A", "B", "B", "B", "R2", "C1"],
        "gene_b": ["B", "R2", "S1", "R2", "S1", "C1", "S1", "A"],
        "score": [900, 800, 750, 950, 700, 720, 990, 600],
    }
)


def keys(*rows):
    return pd.DataFrame(rows, columns=["gene_a", "gene_b", "combinatorial"])


def space():
    rng = np.random.default_rng(0)
    return rng.normal(size=(len(GENES), 8)).astype(np.float32)


def reporters_for(frame, lists):
    """Reporter sets aligned to ``frame``: one (genes, weights) list per row."""
    positions = [np.array([AT[g] for g, _ in rows], dtype=np.int64) for rows in lists]
    weights = [np.array([w for _, w in rows], dtype=np.float64) for rows in lists]
    assert len(lists) == len(frame)
    return pad_reporter_sets(positions, weights)


def build(frame, reporters=None, slots="reporters"):
    return neighbourhoods(
        frame,
        reference(),
        reporters,
        EDGES,
        GENES,
        reporter_slots=slots,
        min_score=700,
    )


def test_relations_symmetric():
    frame = keys(
        ("A", "B", True),
        ("B", "A", True),
        ("A", "B", False),
        ("B", "A", False),
        ("A", "P1", True),
        ("P1", "A", True),
        ("drug", "B", False),
    )
    rel = relations(frame, reference(), EDGES, space(), GENES, min_score=700)
    assert rel.shape == (7, len(RELATION_COLUMNS)) and rel.dtype == np.float32
    for i in (0, 2, 4):
        np.testing.assert_array_equal(rel[i], rel[i + 1])
    np.testing.assert_array_equal(rel[0], rel[2])
    col = {c: rel[0, i] for i, c in enumerate(RELATION_COLUMNS)}
    assert col["is_paralog"] == 0 and rel[4, 0] == 1
    identity = RELATION_COLUMNS.index("paralog_identity")
    assert col["paralog_identity"] == 0 and 0 < rel[4, identity] <= 1
    # paralogs of A or B other than A, B: P1..P6, S1
    assert col["log_family_size"] == pytest.approx(np.log1p(7))
    assert col["share_complex"] == 1
    assert col["log1p_shared_complexes"] == pytest.approx(np.log1p(2))
    assert col["complex_jaccard"] == pytest.approx(1.0)
    assert col["log_min_shared_complex"] == pytest.approx(np.log(3))
    assert col["string_score"] == pytest.approx(0.9)
    # strong neighbours: A {B, R2, S1}, B {A, R2, S1, C1}; shared {R2, S1}
    assert col["log1p_shared_string"] == pytest.approx(np.log1p(2))
    assert col["string_jaccard"] == pytest.approx(2 / 5)
    assert col["log1p_adamic_adar"] == pytest.approx(np.log1p(2 / np.log(3)))
    assert np.isfinite(rel).all()
    # a drug anchor: no gene relation at all
    assert rel[6, RELATION_COLUMNS.index("is_paralog")] == 0
    assert rel[6, RELATION_COLUMNS.index("string_space_cosine")] == 0
    assert col["string_space_present"] == 1
    assert rel[6, RELATION_COLUMNS.index("string_space_present")] == 0


def test_neighbourhood_slot_layout():
    frame = keys(("A", "B", True))
    sets = reporters_for(frame, [[("A", 1.0), ("P1", 0.9), ("R1", 0.2), ("R2", 0.5)]])
    out = build(frame, sets)
    nodes = out.nodes[0]
    assert nodes[0] == AT["A"] and nodes[1] == AT["B"]
    # the 4 closest of A's 6 paralogs, then S1 (B's paralog, identity 30) is out
    assert nodes[2:6].tolist() == [AT[g] for g in ("P1", "P2", "P3", "P4")]
    # shared co-members without A, B or a paralog: C1 (complex of size 3) first
    assert nodes[6:10].tolist() == [AT["C1"], AT["C2"], AT["R1"], PAD]
    # reporters by weight, A, P1 and R1 already used
    assert nodes[10:16].tolist() == [AT["R2"]] + [PAD] * 5
    assert out.mask[0].tolist() == (nodes != PAD).tolist()
    assert out.roles[0].tolist() == [0, 0, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4]


def test_string_slots_order_by_score_sum():
    out = build(keys(("A", "B", True)), slots="string")
    # shared strong neighbours: R2 (800 + 950), then S1 (750 + 700)
    assert out.nodes[0, 10:12].tolist() == [AT["R2"], AT["S1"]]
    assert not out.mask[0, 12:].any()


def test_combinatorial_roles_symmetric():
    frame = keys(("A", "B", True), ("B", "A", True))
    lists = [[("R2", 0.5), ("S1", 0.4)]] * 2
    out = build(frame, reporters_for(frame, lists))
    assert (out.roles[:, :2] == 0).all()
    assert set(out.nodes[0][out.mask[0]]) == set(out.nodes[1][out.mask[1]])


def test_anchor_roles():
    frame = keys(("A", "B", False), ("drug", "B", False))
    out = build(frame, reporters_for(frame, [[], []]))
    assert out.roles[0, :2].tolist() == [0, 1]
    # a drug anchor has no node in slot 0
    assert out.nodes[1, 0] == PAD and not out.mask[1, 0] and out.mask[1, 1]


def test_key_outside_reporters_has_masked_reporter_slots():
    frame = keys(("A", "B", True), ("A", "P1", True))
    sets = reporters_for(frame, [[], [("R2", 0.5)]])
    out = build(frame, sets)
    assert not out.mask[0, 10:].any()
    assert out.mask[1, 10]
    with pytest.raises(ValueError, match="reporter sets"):
        build(frame, reporters_for(keys(("A", "B", True)), [[("R2", 0.5)]]))


def test_align_reporters_refuses_unknown_key():
    stored = keys(("A", "B", True), ("A", "R1", False))
    sets = reporters_for(stored, [[("R2", 0.5)], [("S1", 0.4)]])
    union = keys(("A", "B", True), ("A", "R1", False), ("B", "C1", True))
    aligned = pair_relations.align_reporters(sets, stored, union)
    assert isinstance(aligned, PaddedReporters)
    assert aligned.has_reporters.tolist() == [True, True, False]
    assert aligned.pair_at.tolist() == [0, 1]
    with pytest.raises(ValueError, match="1 reporter keys"):
        pair_relations.align_reporters(sets, stored, union.iloc[[0, 2]])


def test_build_writes_relations_and_neighbourhoods(tmp_path):
    genes = ["AAA", "BBB", "CCC", "DDD"]
    raw = tmp_path / "raw"
    raw.mkdir()
    pd.DataFrame(
        {"symbol": genes, "prev_symbol": ["", "OLDB", "", ""], "alias_symbol": ""}
    ).to_csv(raw / "hgnc.txt", sep="\t", index=False)
    (raw / "effect.csv").write_text(
        "ModelID," + ",".join(f"{g} ({i})" for i, g in enumerate(genes)) + "\n"
    )
    np.savez(
        raw / "string_space.npz",
        axis=np.array(genes),
        vectors=np.eye(4, 3, dtype=np.float32),
        present=np.ones(4, bool),
    )
    (raw / "embedding.yaml").write_text(
        yaml.safe_dump(
            {"gene_sources": {"string_space": str(raw / "string_space.npz")}}
        )
    )
    with open(raw / "links.txt", "w") as handle:
        handle.write("protein1 protein2 combined_score\n")
        handle.write("9606.P1 9606.P2 900\n9606.P2 9606.P1 900\n9606.P1 9606.P3 300\n")
    pd.DataFrame(
        {
            "#string_protein_id": ["9606.P1", "9606.P2", "9606.P3"],
            "preferred_name": ["AAA", "OLDB", "CCC"],
            "protein_size": 1,
            "annotation": "",
        }
    ).to_csv(raw / "info.txt", sep="\t", index=False)
    labels = pd.DataFrame(
        {
            "gene_a": ["BBB", "AAA", "olaparib", "ZZZ"],
            "gene_b": ["AAA", "BBB", "CCC", "AAA"],
            "design": ["combinatorial", "combinatorial", "anchor", "combinatorial"],
            "label": [1.0, 0.0, 1.0, 1.0],
        }
    )
    labels.to_parquet(raw / "labels.parquet")
    stored = keys(("AAA", "BBB", True), ("olaparib", "CCC", False))
    reporters = PaddedReporters(
        np.array([3]), np.array([1.0]), np.array([0]), np.array([1]),
        np.array([False, True]),
    )  # fmt: skip
    np.savez(
        raw / "sets.npz",
        indices=reporters.indices,
        weights=reporters.weights,
        starts=reporters.starts,
        pair_at=reporters.pair_at,
        has_reporters=reporters.has_reporters,
        genes=np.array(genes),
    )
    stored.to_parquet(raw / "pairs.parquet")
    out = tmp_path / "out"
    config = {
        "split": "configs/benchmarks/cell_line_sl_split.json",
        "embedding": str(raw / "embedding.yaml"),
        "labels": str(raw / "labels.parquet"),
        "paths": {
            "out": str(out),
            "reference": "configs/linear_model/reference",
            "hgnc": str(raw / "hgnc.txt"),
            "gene_effect": str(raw / "effect.csv"),
            "string_edges": str(raw / "links.txt"),
            "string_info": str(raw / "info.txt"),
            "reporters": str(raw / "sets.npz"),
            "reporter_keys": str(raw / "pairs.parquet"),
            "second_order_manifest": str(raw / "second_order.json"),
        },
        "train": {"k_max": 16, "string_min_score": 700},
    }
    payload = gi_pretrain.base_payload(config, None)
    (raw / "second_order.json").write_text(
        json.dumps({"settings": {"split_sha256": "0" * 64}})
    )
    with pytest.raises(ValueError, match="another split"):
        pair_relations.build(config)
    (raw / "second_order.json").write_text(
        json.dumps({"settings": {"split_sha256": payload["split_sha256"]}})
    )
    sources = out / "gi_sources"
    sources.mkdir(parents=True)
    for name in pair_relations.GI_TABLES:
        pd.DataFrame({"gene_a": ["CCC"], "gene_b": ["DDD"]}).to_parquet(
            sources / f"{name}.parquet"
        )
    # C1 keeps the benchmark orientation: an anchor key need not be sorted
    pd.DataFrame(
        {
            "gene_a": ["DDD", "CCC"],
            "gene_b": ["CCC", "DDD"],
            "combinatorial": [False, True],
        }
    ).to_parquet(sources / "C1.parquet")
    pd.DataFrame({"gene_a": ["AAA"], "gene_b": ["DDD"]}).to_parquet(
        sources / "S4_keys.parquet"
    )
    gi_pretrain.write_manifest(sources, payload)

    pair_relations.build(config)

    root = out / "pair_relations"
    written = pd.read_parquet(root / "keys.parquet")
    assert written[["gene_a", "gene_b", "combinatorial"]].values.tolist() == [
        ["AAA", "BBB", True],
        ["AAA", "DDD", True],
        ["CCC", "DDD", True],
        ["DDD", "CCC", False],
        ["olaparib", "CCC", False],
    ]
    assert written["stratum"].tolist() == [1, 1, 1, 2, 2]
    rel = np.load(root / "relations.npy")
    assert rel.shape == (5, len(RELATION_COLUMNS))
    # OLDB maps to BBB through HGNC: the STRING edge AAA-BBB scores 0.9
    assert rel[0, RELATION_COLUMNS.index("string_score")] == pytest.approx(0.9)
    with np.load(root / "nodes_reporters.npz") as nodes:
        assert nodes["nodes"].shape == (5, 16)
        assert nodes["genes"].tolist() == genes
        assert nodes["mask"][4, 10] and nodes["nodes"][4, 10] == 3
        assert not nodes["mask"][:3, 10:].any()
    assert (root / "nodes_string.npz").is_file()
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["seed"] is None
    assert manifest["keys"] == 5
    assert manifest["dropped_off_axis"] == 1
    assert manifest["outside_reporters"] == 4
    assert manifest["source_keys"]["S4"] == 1
