import zipfile

import numpy as np
import pandas as pd
import pytest

from src.data.builders.gi_sources import yeast_orthologs as yo
from src.data.builders.gi_sources.common import GI_COLUMNS, robust_z

POMBE = "schizosaccharomyces_pombe"


def _ryan(path, scores):
    """A Ryan 2012 matrix: ``scores`` maps (query, array) to an S-score."""
    queries = sorted({q for q, _ in scores})
    arrays = sorted({a for _, a in scores})
    lines = ["\t".join([yo.RYAN_INDEX, *arrays])]
    for q in queries:
        cells = [str(scores[(q, a)]) if (q, a) in scores else "" for a in arrays]
        lines.append("\t".join([q, *cells]))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(yo.RYAN_FILE, "\r".join(lines) + "\r")
    return path


def _compara(tmp_path, rows):
    """Two Compara dumps (human side, yeast side); ``rows`` holds (yeast, ENSG, type,
    high flag); odd rows go to the yeast dump, as Compara splits them."""
    human, yeast = [], []
    for i, (y, ensg, kind, flag) in enumerate(rows):
        if i % 2:
            yeast.append((y, POMBE, kind, ensg, yo.HUMAN, flag))
        else:
            human.append((ensg, yo.HUMAN, kind, y, POMBE, flag))
    paths = []
    for name, data in (("human.tsv", human), ("pombe.tsv", yeast)):
        frame = pd.DataFrame(data, columns=yo.COMPARA_COLUMNS).assign(identity=50.0)
        frame.to_csv(tmp_path / name, sep="\t", index=False)
        paths.append(tmp_path / name)
    return paths


def _hgnc(tmp_path, n):
    frame = pd.DataFrame(
        {
            "hgnc_id": [f"HGNC:{i}" for i in range(n)],
            "symbol": [f"H{i}" for i in range(n)],
            "ensembl_gene_id": [f"ENSG{i}" for i in range(n)],
        }
    )
    frame.to_csv(tmp_path / "hgnc.tsv", sep="\t", index=False)
    return tmp_path / "hgnc.tsv"


def _read(tmp_path, scores, compara_rows, holdout=()):
    genes = [f"H{i}" for i in range(20)]
    return yo.read_yeast(
        _ryan(tmp_path / "ryan.zip", scores),
        _compara(tmp_path, compara_rows),
        "S2b",
        _hgnc(tmp_path, 20),
        lambda s: s,
        genes,
        holdout,
    )


ONE2ONE = "ortholog_one2one"


def test_yeast_caps_fanout_at_four(tmp_path):
    # SPA has H1 (high), H2, H3 (moderate); SPB has H4 (high), H5, H6 (moderate)
    rows = [
        ("SPAc", "ENSG1", ONE2ONE, 1),
        ("SPAc", "ENSG2", "ortholog_one2many", 0),
        ("SPAc", "ENSG3", "ortholog_one2many", 0),
        ("SPBc", "ENSG4", ONE2ONE, 1),
        ("SPBc", "ENSG5", "ortholog_one2many", 0),
        ("SPBc", "ENSG6", "ortholog_one2many", 0),
        ("SPC", "ENSG7", ONE2ONE, 1),
        ("SPD", "ENSG8", ONE2ONE, 1),
    ]
    out = _read(tmp_path, {("SPAC", "SPBC"): -3.0, ("SPC", "SPD"): 1.0}, rows)
    assert list(out.columns) == GI_COLUMNS
    pairs = set(zip(out["gene_a"], out["gene_b"]))
    # c = 1 first, then the four c = 0.5 pairs by name: three of them
    assert pairs == {
        ("H1", "H4"),
        ("H1", "H5"),
        ("H1", "H6"),
        ("H2", "H4"),
        ("H7", "H8"),
    }
    weight = out.set_index(["gene_a", "gene_b"])["weight"]
    assert weight[("H1", "H4")] == 1.0 and weight[("H1", "H5")] == 0.5
    assert out.attrs["yeast_pairs_capped"] == 1
    assert (out["source"] == "S2b").all() and (out["model_id"] == "").all()
    # a negative S-score (a negative GI) is positive y
    assert out.set_index(["gene_a", "gene_b"])["y"][("H1", "H4")] > out["y"].min()
    assert len(out.attrs["sources"]) == 4


def test_yeast_merges_duplicate_human_pairs_by_confidence_mean(tmp_path):
    # SPA-SPB -> H1-H2 at c = 1; SPC-SPD -> H1-H2 at c = 0.5 (SPD moderate);
    # SPA-SPC and SPE-SPF give other pairs so the scale is defined
    rows = [
        ("SPA", "ENSG1", ONE2ONE, 1),
        ("SPB", "ENSG2", ONE2ONE, 1),
        ("SPC", "ENSG1", ONE2ONE, 1),
        ("SPD", "ENSG2", ONE2ONE, 0),
        ("SPE", "ENSG3", ONE2ONE, 1),
        ("SPF", "ENSG4", ONE2ONE, 1),
        ("SPG", "ENSG5", ONE2ONE, 1),
    ]
    scores = {
        ("SPA", "SPB"): -4.0,
        ("SPB", "SPA"): -2.0,  # the reciprocal orientation: the yeast pair is -3
        ("SPC", "SPD"): 3.0,
        ("SPE", "SPF"): 1.0,
        ("SPE", "SPG"): -1.0,
    }
    out = _read(tmp_path, scores, rows, holdout={"H5"})
    out = out.set_index(["gene_a", "gene_b"])
    assert out.loc[("H1", "H2"), "weight"] == pytest.approx(0.75)
    raw = {
        ("H1", "H2"): (3.0 * 1.0 - 3.0 * 0.5) / 1.5,
        ("H3", "H4"): -1.0,
        ("H3", "H5"): 1.0,
    }
    keys = list(out.index)
    fit = np.array([k != ("H3", "H5") for k in keys])
    expected = robust_z(np.array([raw[k] for k in keys]), fit, None)
    np.testing.assert_allclose(out["y"].to_numpy(), expected)


def test_yeast_drops_low_confidence(tmp_path):
    rows = [
        ("SPA", "ENSG1", ONE2ONE, 1),
        ("SPA", "ENSG2", "ortholog_many2many", 0),  # low: dropped
        ("SPB", "ENSG3", ONE2ONE, 1),
        ("SPB", "ENSG4", "other_paralog", 1),  # not an ortholog type, but flagged high
        ("SPC", "ENSG5", ONE2ONE, 1),
    ]
    out = _read(tmp_path, {("SPA", "SPB"): -2.0, ("SPA", "SPC"): 1.0}, rows)
    genes = set(out["gene_a"]) | set(out["gene_b"])
    assert "H2" not in genes
    assert "H4" not in genes
    assert out.attrs["orthologs"]["dropped_low_confidence"] == 2


def test_costanzo_reads_strain_orfs_and_refuses_a_missing_column(tmp_path):
    header = [
        yo.COSTANZO_QUERY,
        "Query allele name",
        yo.COSTANZO_ARRAY,
        yo.COSTANZO_SCORE,
    ]
    rows = [
        ["YAL002W_sn273", "vps8", "YBL001C_dma94", "-0.2"],
        ["YAL002W_tsq11", "vps8-1", "YBL001C_tsa5", "-0.4"],  # another allele pair
    ]
    path = tmp_path / "s1.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name in yo.COSTANZO_FILES:
            text = "\n".join("\t".join(r) for r in [header, *rows])
            archive.writestr(f"{yo.COSTANZO_DIR}/{name}", text)
    frame = yo.read_costanzo(path)
    assert set(frame["yeast_a"]) == {"YAL002W"} and set(frame["yeast_b"]) == {"YBL001C"}
    assert frame["y"].tolist()[:2] == [0.2, 0.4]
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as archive:
        for name in yo.COSTANZO_FILES:
            archive.writestr(f"{yo.COSTANZO_DIR}/{name}", "a\tb\n1\t2\n")
    with pytest.raises(ValueError):
        yo.read_costanzo(bad)
