import json

import numpy as np
import pandas as pd
import pytest

from src.data.builders.gi_sources.biogrid_synleth import (
    BIOGRID_COLUMNS,
    SYNLETHDB_COLUMNS,
    read_curated,
)
from src.data.builders.gi_sources.common import GI_COLUMNS
from src.data.depmap import IDENTITY_COLUMNS

GENES = [f"G{i}" for i in range(3000)]
ALIAS = {"OLDG1": "G1"}


def _biogrid(*rows):
    """rows: (a, b, system, pmid, qualifications, ontology names, categories)."""
    out = pd.DataFrame(
        [
            {
                "Official Symbol Interactor A": a,
                "Official Symbol Interactor B": b,
                "Experimental System": system,
                "Experimental System Type": "genetic",
                "Publication Source": f"PUBMED:{pmid}",
                "Organism ID Interactor A": "9606",
                "Organism ID Interactor B": "9606",
                "Throughput": "High Throughput",
                "Qualifications": qual,
                "Ontology Term Names": names,
                "Ontology Term Categories": cats,
            }
            for a, b, system, pmid, qual, names, cats in rows
        ],
        columns=[*BIOGRID_COLUMNS, "Throughput"],
    )
    return out


def _synlethdb(*rows):
    """rows: (a, b, rel_source, cell_line, pubmed_id)."""
    out = pd.DataFrame(
        [
            {
                "x_name": a,
                "y_name": b,
                "relation": "SL",
                "rel_source": source,
                "cell_line": line,
                "pubmed_id": pmid,
            }
            for a, b, source, line, pmid in rows
        ],
        columns=SYNLETHDB_COLUMNS,
    )
    return out


@pytest.fixture
def world(tmp_path):
    split = {"train": ["ACH-1", "ACH-2"], "val": ["ACH-3"], "test": ["ACH-4"]}
    (tmp_path / "split.json").write_text(json.dumps(split))
    pd.DataFrame(
        {
            "ModelID": ["ACH-1", "ACH-2", "ACH-3", "ACH-4"],
            "PatientID": ["P1", "P2", "P3", "P4"],
            "CellLineName": ["K-562", "HCT 116", "Jurkat", "HeLa S3"],
            "StrippedCellLineName": ["K562", "HCT116", "JURKAT", "HELAS3"],
            "RRID": ["CVCL_0004", "CVCL_0291", "CVCL_0065", "CVCL_0058"],
            "OncotreeLineage": ["Myeloid", "Bowel", "Lymphoid", "Cervix"],
        }
    ).to_csv(tmp_path / "Model.csv", index=False)
    pd.DataFrame(
        [
            [
                "SL-x-hela",
                "HeLa",
                "x:HeLa CCL2",
                "CVCL_0030",
                "",
                "P4",
                "Cervix",
                "false",
                "",
            ]
        ],
        columns=IDENTITY_COLUMNS,
    ).to_csv(tmp_path / "ids.csv", index=False)

    def run(biogrid, synlethdb, rule_pmids=frozenset(), seed=0):
        biogrid.to_csv(tmp_path / "biogrid.tab3.txt", sep="\t", index=False)
        synlethdb.to_csv(tmp_path / "synlethdb.tsv", sep="\t", index=False)
        return read_curated(
            tmp_path / "biogrid.tab3.txt",
            tmp_path / "synlethdb.tsv",
            set(rule_pmids),
            lambda s: ALIAS.get(s, s),
            GENES,
            tmp_path / "split.json",
            tmp_path / "Model.csv",
            tmp_path / "ids.csv",
            seed,
        )

    return run


def _labelled(out):
    return out[out["study"] != "bg"].set_index(["gene_a", "gene_b"])


def test_curated_drops_computational_and_rule_pmids(world):
    biogrid = _biogrid(
        ("G1", "G2", "Negative Genetic", "100", "-", "-", "-"),
        ("G3", "G4", "Positive Genetic", "100", "-", "-", "-"),
        ("G5", "G6", "Synthetic Lethality", "200", "-", "-", "-"),  # a rule PMID
        ("G7", "G8", "Negative Genetic", "42049019", "-", "-", "-"),  # Head S1
        ("G9", "G10", "Phenotypic Suppression", "100", "-", "-", "-"),
    )
    synlethdb = _synlethdb(
        ("OLDG1", "G2", "CRISPR/CRISPRi", "", "100"),  # the BioGRID row again
        ("G11", "G12", "Computational Prediction", "", "300"),
        ("G13", "G14", "Text Mining", "", "300"),
        ("G15", "G16", "High Throughput;Text Mining", "TBD", "300"),
        ("G17", "G18", "GenomeRNAi", "", "200"),  # a rule PMID
        ("G19", "G20", "RNAi Screen", "", ""),  # no PMID
    )
    out = world(biogrid, synlethdb, rule_pmids={"200"})
    assert list(out.columns) == GI_COLUMNS
    assert (out["source"] == "S3").all()
    labelled = _labelled(out)
    assert sorted(labelled.index) == [("G1", "G2"), ("G15", "G16"), ("G3", "G4")]
    assert labelled.loc[("G1", "G2"), "y"] == 1.0  # one row: both databases agree
    assert labelled.loc[("G3", "G4"), "y"] == -1.0
    assert labelled.loc[("G15", "G16"), "study"] == "PMID:300"
    assert set(out["y"]) == {-1.0, 0.0, 1.0}
    attrs = out.attrs
    assert attrs["pmids"] == ["100", "300"]
    assert attrs["dropped_computational"] == 2
    assert attrs["dropped_rule_pmid"] == 2 and attrs["dropped_head_s1_pmid"] == 1
    assert attrs["dropped_no_pmid"] == 1
    assert attrs["unannotated_share"] == 1.0


def test_curated_refuses_val_test_annotated_rows(world):
    biogrid = _biogrid(
        (
            "G1",
            "G2",
            "Negative Genetic",
            "1",
            "CRISPR GI screen|Cell Line: K-562 EFO:0002067",
            "-",
            "-",
        ),
        ("G3", "G4", "Negative Genetic", "1", "Cell Line: Jurkat", "-", "-"),  # val
        ("G5", "G6", "Negative Genetic", "1", "Cell Line: K562/Jurkat", "-", "-"),
        # a second, held-out line after the first one is never lost
        ("G35", "G36", "Negative Genetic", "1", "Cell Line: K562 AND Jurkat", "-", "-"),
        (
            "G7",
            "G8",
            "Positive Genetic",
            "1",
            "Cell Line: UM-SCC-47 (CVCL:0291), HPV16",
            "-",
            "-",
        ),
        (
            "G9",
            "G10",
            "Negative Genetic",
            "1",
            "screen",
            "HeLa cell|Growth abnormality",
            "cell type|phenotype",
        ),
        (
            "G11",
            "G12",
            "Synthetic Lethality",
            "1",
            "siRNA screen|HeLa cervical cancer cell line",
            "-",
            "-",
        ),
        (
            "G13",
            "G14",
            "Synthetic Lethality",
            "1",
            "shRNA in DLD1-KRAS cells",
            "-",
            "-",
        ),
        (
            "G15",
            "G16",
            "Synthetic Lethality",
            "1",
            "loss of K-Ras in HCT116 cells",
            "-",
            "-",
        ),
        (
            "G17",
            "G18",
            "Negative Genetic",
            "1",
            "Cell Line: NoSuchLine cells",
            "-",
            "-",
        ),
        ("G33", "G34", "Negative Genetic", "4", "Cell Line: K562", "-", "-"),
    )
    synlethdb = _synlethdb(
        ("G21", "G22", "CRISPR/CRISPRi", "K562;HCT116", "2"),
        ("G37", "G38", "CRISPR/CRISPRi", "K562, Jurkat", "1"),
        ("G23", "G24", "CRISPR/CRISPRi", "HELAS3", "2"),  # test
        ("G25", "G26", "CRISPR/CRISPRi", "LAML", "2"),  # not a line we can map
        ("G27", "G28", "CRISPR/CRISPRi", "", "2"),  # PMID 2 screened a test line
        ("G29", "G30", "CRISPR/CRISPRi", "", "3"),
        ("G31", "G32", "High Throughput", "TBD", "1"),  # a BioGRID row again
        ("G34", "G33", "High Throughput", "TBD", "4"),  # G33 again, without a line
    )
    out = world(biogrid, synlethdb)
    labelled = _labelled(out).reset_index()
    kept = {(a, m) for a, m in zip(labelled["gene_a"], labelled["model_id"])}
    assert kept == {
        ("G1", "ACH-1"),
        ("G7", "ACH-2"),  # the Cellosaurus ID decides, not the names
        ("G15", "ACH-2"),
        ("G21", "ACH-1"),
        ("G21", "ACH-2"),
        ("G29", ""),  # no line, from a publication without a held-out line
        ("G33", "ACH-1"),
    }
    attrs = out.attrs
    # G3, G5, G9 (sibling), G11, G23, G35, G37
    assert attrs["dropped_heldout_line"] == 7
    assert attrs["dropped_unmapped_line"] == 2  # G17, G25
    # no line (G13: no known line name in its text), from a publication that
    # screened a held-out or unknown line
    assert attrs["dropped_unannotated_doubtful_pmid"] == 3  # G13, G27, G31
    assert attrs["dropped_unannotated_repeat"] == 1
    assert attrs["unannotated_share"] == pytest.approx(1 / 7)


def test_curated_refuses_a_missing_column(world):
    biogrid = _biogrid(("G1", "G2", "Negative Genetic", "1", "-", "-", "-"))
    with pytest.raises(ValueError, match="Qualifications"):
        world(biogrid.drop(columns="Qualifications"), _synlethdb())


def test_bg_negatives_match_degree(world):
    rng = np.random.default_rng(1)
    # hub genes take most rows: degrees spread over two orders of magnitude
    weights = 1.0 / np.arange(1, len(GENES) + 1)
    pairs = set()
    while len(pairs) < 1500:
        a, b = rng.choice(GENES, 2, replace=False, p=weights / weights.sum())
        pairs.add(tuple(sorted((a, b))))
    rows = [(a, b, "CRISPR/CRISPRi", "", "9") for a, b in sorted(pairs)]
    out = world(_biogrid(), _synlethdb(*rows), seed=3)
    bg = out[out["study"] == "bg"]
    labelled = out[out["study"] != "bg"]
    assert len(bg) == len(labelled) == out.attrs["n_bg"] == 1500
    assert (bg["y"] == 0.0).all() and (bg["model_id"] == "").all()
    assert (bg["gene_a"] < bg["gene_b"]).all()
    keys = set(zip(labelled["gene_a"], labelled["gene_b"]))
    assert not keys & set(zip(bg["gene_a"], bg["gene_b"]))
    assert not bg.duplicated(["gene_a", "gene_b"]).any()

    degree = pd.concat([labelled["gene_a"], labelled["gene_b"]]).value_counts()
    edges = np.logspace(0, np.log10(degree.max() + 1), 11)

    def shares(frame):
        ends = pd.concat([frame["gene_a"], frame["gene_b"]]).map(degree).fillna(0)
        return np.histogram(ends, bins=edges)[0] / len(ends)

    # every gene keeps its count of row ends, so the histograms agree exactly
    assert out.attrs["bg_unplaced"] == 0
    np.testing.assert_allclose(shares(bg), shares(labelled))
    uniform = pd.DataFrame(
        rng.choice(GENES, (1500, 2)), columns=["gene_a", "gene_b"]
    )  # a degree-blind draw fails the same check
    assert np.abs(shares(uniform) - shares(labelled)).max() > 0.1
    again = world(_biogrid(), _synlethdb(*rows), seed=3)
    pd.testing.assert_frame_equal(out, again)
