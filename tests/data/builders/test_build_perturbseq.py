from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import io as sio
from scipy import sparse

from src.data.builders.build_perturbseq import main, target_remaining
from src.data.builders.perturbseq_readers import (
    adamson_label,
    guide_list_labels,
    norman_guide_labels,
    pacalin_label,
    replogle2020_guide_labels,
    wessels_label,
)

GENES = ["G0", "G1", "G2", "G3", "TP53", "KIF11"]
ENSEMBL = [f"ENSG{i:011d}" for i in range(len(GENES))]


def _world(root: Path) -> dict:
    hgnc = pd.DataFrame(
        {
            "symbol": GENES,
            "ensembl_gene_id": ENSEMBL,
            "prev_symbol": ["", "", "", "", "", "KNSL1"],
            "alias_symbol": ["", "", "", "", "P53", ""],
        }
    )
    hgnc.to_csv(root / "hgnc.txt", sep="\t", index=False)
    pd.DataFrame({"ModelID": ["ACH-000551"], "RRID": ["CVCL_0004"]}).to_csv(
        root / "Model.csv", index=False
    )
    return {
        "hgnc": "hgnc.txt",
        "depmap_model": "Model.csv",
        "target_sum": 10000,
        "pseudobulk_min_cells": 5,
        "out": "out",
        "datasets": {},
    }


def _k562(modality: str, reader: str, path: str) -> dict:
    return {
        "study": "Synthetic",
        "accession": "none",
        "modality": modality,
        "reader": reader,
        "path": path,
        "pseudobulk_by": "targets",
        "files": [],
        "cell_lines": {
            "K562": {
                "name": "K-562",
                "depmap_model_id": "ACH-000551",
                "cellosaurus_id": "CVCL_0004",
            }
        },
    }


def _replogle_file(
    root: Path, rng: np.random.Generator
) -> tuple[np.ndarray, list[str]]:
    targets = ["non-targeting"] * 40 + ["TP53"] * 20 + ["KIF11"] * 20 + ["P53"] * 5
    counts = rng.poisson(20, size=(len(targets), len(GENES))).astype(np.float32)
    knocked = np.array([t in ("TP53", "P53") for t in targets])
    counts[knocked, GENES.index("TP53")] = 0  # CRISPRi of TP53
    obs = pd.DataFrame(
        {
            "cell_barcode": [f"c{i}-1" for i in range(len(targets))],
            "gem_group": [1 + i % 2 for i in range(len(targets))],
            "gene": targets,
            "sgID_AB": [f"{t}_g" for t in targets],
            "UMI_count": counts.sum(axis=1),
        },
        index=[f"c{i}-1" for i in range(len(targets))],
    )
    var = pd.DataFrame({"gene_name": GENES}, index=pd.Index(ENSEMBL, name="gene_id"))
    ad.AnnData(X=counts, obs=obs, var=var).write_h5ad(root / "replogle.h5ad")
    return counts, targets


def test_build_writes_raw_cells_and_control_matched_pseudobulk(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    counts, targets = _replogle_file(tmp_path, rng)
    config = _world(tmp_path)
    config["datasets"]["rep"] = _k562("CRISPRi", "replogle_h5ad", "replogle.h5ad")
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(config))

    assert main(["--spec", str(spec), "--root", str(tmp_path), "build"]) == 0

    cells = ad.read_h5ad(tmp_path / "out/cells/rep.h5ad")
    np.testing.assert_array_equal(cells.X.toarray(), counts)
    assert cells.obs["perturbation_class"].value_counts().to_dict() == {
        "single": 45,
        "control": 40,
    }
    assert (
        (cells.obs.loc[cells.obs["targets"] == "TP53"].shape[0]) == 25
    )  # P53 is TP53's alias
    assert cells.obs["depmap_model_id"].unique().tolist() == ["ACH-000551"]
    assert cells.var["ensembl_id"].tolist() == ENSEMBL

    bulk = ad.read_h5ad(tmp_path / "out/pseudobulk/rep.h5ad")
    assert sorted(bulk.obs["perturbation"]) == ["KIF11", "TP53", "control"]
    logs = np.log1p(
        counts.astype(np.float64) / counts.sum(axis=1, keepdims=True) * 10000
    )
    tp53 = np.array([t in ("TP53", "P53") for t in targets])
    control = np.array([t == "non-targeting" for t in targets])
    row = bulk.obs.index.get_loc(bulk.obs.index[bulk.obs["perturbation"] == "TP53"][0])
    np.testing.assert_allclose(
        bulk.layers["delta"][row],
        logs[tp53].mean(0) - logs[control].mean(0),
        rtol=1e-5,
        atol=1e-6,
    )
    np.testing.assert_allclose(bulk.layers["counts"][row], counts[tp53].sum(0))
    assert bulk.obs.loc[bulk.obs["perturbation"] == "TP53", "target_delta"].iloc[0] < -3
    assert bulk.obs.loc[bulk.obs["perturbation"] == "TP53", "n_cells"].iloc[0] == 25
    remaining = dict(zip(bulk.obs["perturbation"], target_remaining(bulk)))
    assert remaining["TP53"] == 0.0 and abs(remaining["KIF11"] - 1.0) < 0.2
    assert np.isnan(remaining["control"])

    assert main(["--spec", str(spec), "--root", str(tmp_path), "summary"]) == 0
    table = pd.read_csv(tmp_path / "out/datasets.csv")
    assert table.loc[0, "single_genes"] == 2 and table.loc[0, "cells"] == 85


def test_norman_pairs_and_unassigned_cells(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    identities = (
        ["NegCtrl0_NegCtrl0__NegCtrl0_NegCtrl0"] * 10
        + ["TP53_NegCtrl0__TP53_NegCtrl0"] * 6
        + ["TP53_KIF11__TP53_KIF11"] * 6
    )
    n_cells = len(identities) + 3  # three droplets without a guide identity
    counts = rng.poisson(5, size=(n_cells, len(GENES))).astype(np.float32)
    base = tmp_path / "GSE133344_filtered"
    sio.mmwrite(str(base) + "_matrix.mtx", sparse.coo_matrix(counts.T))
    import gzip
    import shutil

    with (
        open(str(base) + "_matrix.mtx", "rb") as src,
        gzip.open(str(base) + "_matrix.mtx.gz", "wb") as dst,
    ):
        shutil.copyfileobj(src, dst)
    pd.DataFrame([ENSEMBL, GENES]).T.to_csv(
        str(base) + "_genes.tsv.gz", sep="\t", header=False, index=False
    )
    barcodes = [f"b{i}-1" for i in range(n_cells)]
    pd.Series(barcodes).to_csv(
        str(base) + "_barcodes.tsv.gz", sep="\t", header=False, index=False
    )
    pd.DataFrame(
        {
            "cell_barcode": barcodes[: len(identities)],
            "guide_identity": identities,
            "read_count": 1,
            "UMI_count": 1,
            "coverage": 1.0,
            "gemgroup": 1,
            "good_coverage": True,
            "number_of_cells": 1,
        }
    ).to_csv(str(base) + "_cell_identities.csv.gz", index=False)
    config = _world(tmp_path)
    norman = _k562("CRISPRa", "tenx_identities", "GSE133344_filtered")
    config["datasets"]["norman"] = {
        **norman,
        "guide_labels": "norman",
        "matrix": "GSE133344_filtered_matrix.mtx.gz",
        "features": "GSE133344_filtered_genes.tsv.gz",
        "barcodes": "GSE133344_filtered_barcodes.tsv.gz",
        "identities": "GSE133344_filtered_cell_identities.csv.gz",
        "batch_column": "gemgroup",
        "condition": "none",
    }
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(config))

    assert main(["--spec", str(spec), "--root", str(tmp_path), "build"]) == 0

    cells = ad.read_h5ad(tmp_path / "out/cells/norman.h5ad")
    assert cells.obs["perturbation_class"].value_counts().to_dict() == {
        "control": 10,
        "single": 6,
        "double": 6,
        "unassigned": 3,
    }
    assert set(cells.obs.loc[cells.obs["n_targets"] == 2, "targets"]) == {"KIF11+TP53"}
    bulk = ad.read_h5ad(tmp_path / "out/pseudobulk/norman.h5ad")
    assert bulk.obs.set_index("perturbation")["n_cells"].to_dict() == {
        "control": 10,
        "TP53": 6,
        "KIF11+TP53": 6,
    }


def test_mixseq_pools_split_cells_by_line_and_drop_doublets(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    lines = ["ACH-000551", "ACH-000001"]
    pools = {"sgTP53_expt2": ["TP53"], "sgLACZ_expt2": ["control:non-targeting"]}
    for pool in pools:
        folder = tmp_path / "mixseq" / pool
        folder.mkdir(parents=True)
        counts = rng.poisson(5, size=(13, len(GENES))).astype(np.float32)
        sio.mmwrite(str(folder / "matrix.mtx"), sparse.coo_matrix(counts.T))
        pd.DataFrame([ENSEMBL, GENES]).T.to_csv(
            folder / "genes.tsv", sep="\t", header=False, index=False
        )
        barcodes = [f"b{i}-1" for i in range(13)]
        pd.Series(barcodes).to_csv(
            folder / "barcodes.tsv", sep="\t", header=False, index=False
        )
        pd.DataFrame(
            {
                "barcode": barcodes,
                "singlet_ID": "X",
                "num_SNPs": 100,
                "singlet_z_margin": 5.0,
                "cell_quality": ["normal"] * 12 + ["doublet"],
                "DepMap_ID": [lines[i % 2] for i in range(12)] + [None],
            }
        ).to_csv(folder / "classifications.csv", index=False)
    config = _world(tmp_path)
    pd.DataFrame({"ModelID": lines, "RRID": ["CVCL_0004", "CVCL_0001"]}).to_csv(
        tmp_path / "Model.csv", index=False
    )
    config["datasets"]["mix"] = {
        **_k562("CRISPRko", "mixseq_pools", "mixseq"),
        "pools": pools,
        "cell_lines": {
            line: {"name": f"L{i}", "depmap_model_id": line, "cellosaurus_id": rrid}
            for i, (line, rrid) in enumerate(zip(lines, ["CVCL_0004", "CVCL_0001"]))
        },
    }
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(config))

    assert main(["--spec", str(spec), "--root", str(tmp_path), "build"]) == 0

    cells = ad.read_h5ad(tmp_path / "out/cells/mix.h5ad")
    assert len(cells) == 24  # the two doublets are dropped
    assert (
        cells.obs.groupby(["cell_line", "perturbation"], observed=True).size().tolist()
        == [6] * 4
    )
    bulk = ad.read_h5ad(tmp_path / "out/pseudobulk/mix.h5ad")
    assert sorted(zip(bulk.obs["cell_line"], bulk.obs["perturbation"])) == [
        ("L0", "TP53"),
        ("L0", "control"),
        ("L1", "TP53"),
        ("L1", "control"),
    ]


def test_eccite_guide_umis_labels_cells_from_called_guides(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    S = {
        "s1b": "GACCTTGAAGCTCCATGCAA",
        "s1": "GACCTTGAAGCTCCATGCAT",
        "s2": "TTTCCGGAACGTATCGCAGC",
        "s3": "AAAAAAAAAAAAAAAAAAAA",
        "x": "CCCGGGTTTAAACCCGGGTT",
    }
    barcodes = [f"C{i:03d}" for i in range(20)]
    counts = rng.poisson(5, size=(len(GENES), len(barcodes)))
    pd.DataFrame(counts, columns=[b + "-1" for b in barcodes]).to_csv(
        tmp_path / "counts.csv.gz", index=False
    )
    pd.DataFrame([ENSEMBL, GENES, ["Gene Expression"] * len(GENES)]).T.to_csv(
        tmp_path / "features.tsv.gz", sep="\t", header=False, index=False
    )
    # guide g1 (two end variants) cuts TP53, g2 is not in the genome, g3 cuts
    # many sites; spacer x is not in the map.
    pd.DataFrame(
        {
            "spacer": [S["s1"], S["s1b"], S["s2"], S["s3"], S["s3"]],
            "guide": [S["s1"], S["s1"], S["s2"], S["s3"], S["s3"]],
            "pam": ["AGG", "AGG", None, "many", "TGG"],
            "gene_name": ["TP53", "TP53", None, "", "KIF11"],
            "site": [
                "coding_exon",
                "coding_exon",
                "not_in_genome",
                "many_sites",
                "coding_exon",
            ],
        }
    ).to_csv(tmp_path / "spacers.csv", index=False)
    rows = []
    for i, b in enumerate(barcodes):
        if i < 8:
            rows += [
                (b, S["s1"], 3, 9),
                (b, S["s1b"], 2, 5),
            ]  # TP53: 5 UMIs over two spacers
        elif i < 16:
            rows += [
                (b, S["s2"], 6, 12),
                (b, S["x"], 50, 80),
            ]  # control; x does not count
        elif i < 18:
            rows += [(b, S["s3"], 20, 40)]  # many sites: unassigned
    pd.DataFrame(rows, columns=["barcode", "spacer", "umis", "reads"]).to_csv(
        tmp_path / "umis.csv.gz", index=False
    )
    config = _world(tmp_path)
    config["datasets"]["mcf"] = {
        **_k562("CRISPRko", "eccite_guide_umis", ""),
        "samples": [
            {
                "batch": "rep1",
                "counts": "counts.csv.gz",
                "features": "features.tsv.gz",
                "umis": "umis.csv.gz",
            }
        ],
        "spacers": "spacers.csv",
        "min_umis": 5,
        "min_fraction": 0.2,
    }
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(config))

    assert main(["--spec", str(spec), "--root", str(tmp_path), "build"]) == 0

    cells = ad.read_h5ad(tmp_path / "out/cells/mcf.h5ad")
    np.testing.assert_array_equal(cells.X.toarray(), counts.T)
    assert cells.obs["perturbation_class"].value_counts().to_dict() == {
        "single": 8,
        "control": 8,
        "unassigned": 4,
    }
    assert set(cells.obs.loc[cells.obs["n_targets"] == 1, "guides"]) == {S["s1"]}


def test_a_wrong_cellosaurus_id_stops_the_build(tmp_path: Path) -> None:
    _replogle_file(tmp_path, np.random.default_rng(2))
    config = _world(tmp_path)
    config["datasets"]["rep"] = _k562("CRISPRi", "replogle_h5ad", "replogle.h5ad")
    config["datasets"]["rep"]["cell_lines"]["K562"]["cellosaurus_id"] = "CVCL_0001"
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="RRID"):
        main(["--spec", str(spec), "--root", str(tmp_path), "build"])


def test_guide_label_parsers() -> None:
    assert adamson_label("ATF6_PERK_IRE1_pMJ158") == ["ATF6", "PERK", "IRE1"]
    assert adamson_label("ATF6_only_pMJ145") == ["ATF6"]
    assert adamson_label("3x_neg_ctrl_pMJ144-1") == ["control:non-targeting"]
    assert adamson_label("63(mod)_pBA580") == ["control:non-targeting"]
    assert adamson_label("*") == []
    assert norman_guide_labels("SET_NegCtrl0__SET_NegCtrl0") == [
        "SET",
        "control:non-targeting",
    ]


def test_a_label_can_carry_its_own_modality() -> None:
    from src.data.builders.build_perturbseq import Genes

    hgnc = pd.DataFrame(
        {
            "symbol": GENES,
            "ensembl_gene_id": ENSEMBL,
            "prev_symbol": "",
            "alias_symbol": "",
        }
    )
    genes = Genes(hgnc)
    labels = ["TP53@CRISPRi", "KIF11@CRISPRa", "control:nt"]
    targets, control, n = genes.targets(labels)
    assert targets == (("KIF11", "CRISPRa"), ("TP53", "CRISPRi")) and control == "nt"
    assert n == 3
    assert pacalin_label("FOSL1-a|NKX2-1-i") == ["FOSL1@CRISPRa", "NKX2-1@CRISPRi"]
    assert guide_list_labels("GNB2L1_GNB2L1_+_180670873.23-P1P2_13") == ["GNB2L1"]
    assert guide_list_labels("IRF3_+_501.23-P1P2_CR1-cs1;non-targeting_01") == [
        "IRF3",
        "control:non-targeting",
    ]
    assert guide_list_labels("n/a") == []
    assert wessels_label("EP300_g1:NT_g2") == ["EP300", "control:non-targeting"]
    assert replogle2020_guide_labels("2107-sgFDPS_2b|191-sgNegCtrl02093a") == [
        "FDPS",
        "control:non-targeting",
    ]
    assert replogle2020_guide_labels("12-sgRAD9Aa|4-sgATMa") == ["RAD9A", "ATM"]
    assert replogle2020_guide_labels("377*DBR1_+_1.23-P1P2_posB|6*NegCtrl4_posA") == [
        "DBR1",
        "control:non-targeting",
    ]
