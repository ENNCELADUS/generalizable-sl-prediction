"""The multi-study SL benchmark builder: lines map to reviewed ModelIDs or line_ids,
symbols to GeneEffect names, pairs are ordered, and constructs of one pair merge."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.data.builders import build_sl_study_benchmark as builder
from src.data.builders.sl_study_readers import COLUMNS, READERS
from src.data.depmap import IDENTITY_COLUMNS, read_line_identities


def reader(raw):
    rows = [  # line, gene_a, gene_b, label
        # one pair, two constructs
        ("A549", "OLD1", "G0", 1), ("A549", "G0", "OLD1", 0),
        ("A549", "G2", "G0", 0), ("H1299", "G0", "G2", pd.NA), ("Odd", "G0", "G2", 1),
    ]  # fmt: skip
    frame = pd.DataFrame(rows, columns=["line", "gene_a", "gene_b", "label"])
    return frame.assign(
        study_id="S", list_id="S|" + frame["line"], anchor_gene="", anchor_genotype="",
        score=1.0, fdr=0.01, label=frame["label"].astype("Int8"),
        unlabelled_reason=frame["label"].isna().map({True: "depleted", False: ""}),
    )[list(COLUMNS)]  # fmt: skip


def identities(path, spellings):
    rows = {column: [""] for column in IDENTITY_COLUMNS}
    rows |= {"line_id": ["CVCL_TEST"], "spellings": [spellings],
             "patient_id": ["CVCL_TEST"], "lineage": ["Eye"],
             "non_cancer": ["true"]}  # fmt: skip
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_build(tmp_path, monkeypatch):
    monkeypatch.setitem(builder.READERS, "S", reader)
    rules = pd.DataFrame(
        {"study_id": ["S", "Q"], "reader": ["S", ""], "design": ["combinatorial", ""],
         "condition": ["genetic", ""], "status": ["ready", "unusable"],
         "lines": ["A549 [ACH-000681]; H1299 [ACH-000510]; Odd", ""]}
    )  # fmt: skip
    rules.to_csv(tmp_path / "rules.csv", index=False)
    pd.DataFrame(columns=["ModelID", "G0 (1)", "G1 (2)", "G2 (3)"]).to_csv(
        tmp_path / "ge.csv", index=False
    )
    pd.DataFrame(
        {
            "symbol": ["G0", "G1", "G2"],
            "prev_symbol": ["", "OLD1", ""],
            "alias_symbol": "",
        }
    ).to_csv(tmp_path / "hgnc.txt", sep="\t", index=False)
    out = tmp_path / "bench"
    manifest = builder.build(
        tmp_path / "rules.csv",
        tmp_path,
        tmp_path / "ge.csv",
        tmp_path / "hgnc.txt",
        out,
        identities(tmp_path / "ids.csv", "S:Odd"),
    )
    rows = pd.read_parquet(out / "labels.parquet").set_index(
        ["line", "gene_a", "gene_b"]
    )
    merged = rows.loc[("A549", "G0", "G1")]
    assert merged["label"] == 1 and merged["n_constructs"] == 2
    assert merged["screen_gene_b"] == "OLD1"
    assert rows.loc[("A549", "G0", "G2"), "model_id"] == "ACH-000681"
    assert pd.isna(rows.loc[("H1299", "G0", "G2"), "label"])
    assert rows.loc[("Odd", "G0", "G2"), "model_id"] == "CVCL_TEST"
    assert manifest["studies"]["S"]["lists_without_model_id"] == 0
    assert manifest["rules_not_ready"] == {"Q": "unusable"}
    lists = pd.read_csv(out / "lists.csv")
    assert lists.set_index("line").loc[
        "A549", ["condition", "n_positive", "n_negative"]
    ].tolist() == ["genetic", 1, 1]
    with pytest.raises(FileExistsError):
        builder.build(tmp_path / "rules.csv", tmp_path, tmp_path / "ge.csv",
                      tmp_path / "hgnc.txt", out, tmp_path / "ids.csv")  # fmt: skip
    json.loads((out / "manifest.json").read_text())
    with pytest.raises(ValueError, match="no reader returns"):
        builder.build(tmp_path / "rules.csv", tmp_path, tmp_path / "ge.csv",
                      tmp_path / "hgnc.txt", tmp_path / "other",
                      identities(tmp_path / "lost.csv", "S:Lost"))  # fmt: skip


def test_identity_spellings_name_ready_studies():
    rules = pd.read_csv(
        "configs/benchmarks/sl_label_rules.csv", dtype=str, keep_default_na=False
    )
    ready = set(rules.loc[rules["status"] == "ready", "study_id"])
    spellings = read_line_identities()["spellings"].str.split("; ").explode()
    assert set(spellings.str.split(":").str[0]) <= ready


def test_every_ready_rule_has_its_own_reader():
    rules = pd.read_csv(
        "configs/benchmarks/sl_label_rules.csv", dtype=str, keep_default_na=False
    )
    ready = rules[rules["status"] == "ready"]
    assert ready["reader"].is_unique and set(ready["reader"]) == set(READERS)
    assert set(ready["condition"]) <= {"genetic", "treatment", "gain", "group"}


def test_billmann_reader_keeps_qgi_fdr_and_the_study_s_calls(tmp_path):
    from src.data.builders.sl_study_readers import gi_map

    library = ["G0", "G1", "G2", "G3", "G4"]
    qgi = pd.DataFrame(
        {gi_map.ARRAY: library, "Q_001_min": [-3.0, -2.0, 2.0, float("nan"), 0.1]}
    )
    fdr = pd.DataFrame({gi_map.ARRAY: library, "Q_001_min": [0.01, 0.5, 0.01, 1, 0.9]})
    # the study calls G0 (negative) and G2 (positive); G1 is strong and not called
    calls = pd.DataFrame(
        {"library_gene": ["G0", "G2"], "query_screen": ["Q_001_min"] * 2}
    )
    path = tmp_path / gi_map.FILE
    path.parent.mkdir(parents=True)
    with pd.ExcelWriter(path) as book:
        qgi.to_excel(book, sheet_name=gi_map.SHEET, index=False)
        fdr.to_excel(book, sheet_name=gi_map.FDR_SHEET, index=False)
        calls.to_excel(book, sheet_name=gi_map.CALLS, index=False)
    out = READERS["Billmann2026"](tmp_path).set_index("gene_b")
    assert tuple(out.columns) == tuple(c for c in COLUMNS if c != "gene_b")
    assert list(out.index) == ["G0", "G1", "G2", "G4"]  # no row without a qGI score
    assert (out["list_id"] == "Billmann2026|HAP1|Q_001_min").all()
    assert (out["gene_a"] == "Q").all() and (out["line"] == "HAP1").all()
    assert out["label"].tolist() == [1, 0, 0, 0]
    assert out.loc["G1", ["score", "fdr"]].tolist() == [-2.0, 0.5]


def test_a_supplement_study_drops_a_pair_another_study_labels_in_its_line():
    rows = pd.DataFrame(
        {
            "study_id": ["S", "Billmann2026", "Billmann2026", "Billmann2026"],
            "model_id": ["ACH-1", "ACH-1", "ACH-1", "ACH-2"],
            "gene_a": ["A", "B", "A", "B"],
            "gene_b": ["B", "A", "C", "A"],
        }
    )
    kept, dropped = builder.drop_supplement_pairs(rows)
    # the same unordered pair in the same line goes; another pair or line stays
    assert kept[["model_id", "gene_a", "gene_b"]].values.tolist() == [
        ["ACH-1", "A", "B"], ["ACH-1", "A", "C"], ["ACH-2", "B", "A"]
    ]  # fmt: skip
    assert dropped == {"Billmann2026": 1}


def test_hayward_uses_only_integrated_line_sheets(tmp_path):
    import io
    import zipfile

    root = tmp_path / "sl_studies/raw/Hayward2026"
    root.mkdir(parents=True)
    book = io.BytesIO()
    with pd.ExcelWriter(book, engine="openpyxl") as writer:
        for sheet in ("3-3 MCF10A_int", "3-6 RPE-1_int", "3-9 RPE-1_MCF10A_int"):
            pd.DataFrame(
                {
                    "GENE_PAIR": ["A_B", "C_D", "E_F"],
                    "GI_z-score": [-4, 4, -2],
                    "FDR_negative": [0.01, 0.01, 0.1],
                }
            ).to_excel(writer, sheet_name=sheet, index=False)
    with zipfile.ZipFile(root / "41587_2026_3339_MOESM3_ESM.zip", "w") as z:
        z.writestr(
            "Supplementary tables and source data/Supplementary_Table_3.xlsx",
            book.getvalue(),
        )
    rows = READERS["Hayward2026"](tmp_path)
    assert rows.groupby("line").label.apply(list).to_dict() == {
        "MCF10A": [1, 0, 0],
        "RPE-1": [1, 0, 0],
    }


def test_maric_restores_dates_and_uses_wt_over_ko(tmp_path):
    root = tmp_path / "sl_studies/raw/Maric2025"
    root.mkdir(parents=True)
    pd.DataFrame(
        {
            "id": ["control", "EXO1", pd.Timestamp("2007-09-01"), "A", "B", "CTRL"],
            "pos|lfc": [1, 1, 2, -2, 1, 1],
            "pos|fdr": [0, 0, 0.01, 0.01, 0.05, 0.4],
        }
    ).to_excel(
        root / "41467_2025_63349_MOESM5_ESM.xlsx",
        sheet_name="SD2 - day 16 WT vs EXO1 KO",
        index=False,
    )
    rows = READERS["Maric2025"](tmp_path)
    assert dict(zip(rows.gene_b, rows.label)) == {"SEPT7": 1, "A": 0, "B": 0, "CTRL": 0}


def test_trip13_uses_gene_calls_not_guide_counts(tmp_path):
    root = tmp_path / "sl_studies/raw/SchootUiterkamp2026"
    root.mkdir(parents=True)
    with pd.ExcelWriter(root / "41467_2026_79311_MOESM21_ESM.xlsx") as writer:
        for sheet, genes in [
            (
                "Data S1A. Raw screen counts",
                ["LacZ", "EGFP", "luciferase", "TRIP13", "A", "A", "B", "C"],
            ),
            ("Data S1B. SV hits counts", ["B"]),
            ("Data S1C. SL hits counts", ["A", "A"]),
        ]:
            pd.DataFrame({"Gene": genes}).to_excel(
                writer, sheet_name=sheet, startrow=1, index=False
            )
    rows = READERS["SchootUiterkamp2026"](tmp_path)
    assert rows.gene_b.tolist() == ["A", "B", "C"]
    assert rows.label.tolist() == [1, 0, 0]
    assert rows.score.isna().all()


def test_fielden_focused_uses_the_published_line_thresholds(tmp_path, monkeypatch):
    from src.data.builders.sl_study_readers import anchor_a_to_l as reader

    sheet = pd.DataFrame(
        {
            "gene_combination": ["ABL1;CCNH", "A;B", "B;C"],
            "K562_GEMINI_score_sens": [-1.377743, -1.0, -0.75],
            "Hela_GEMINI_score_sens": [-0.831572, -0.5, -0.49],
        }
    )
    monkeypatch.setattr(reader, "_sheet", lambda *args: sheet)
    rows = reader.read_Fielden2025_focused(tmp_path)
    assert rows.groupby("line").label.agg(list).to_dict() == {
        "K562": [1, 1, 0],
        "HeLa S3": [1, 1, 0],
    }


def test_ku_corrects_query_spelling_before_excluding_self_pairs(tmp_path, monkeypatch):
    from src.data.builders.sl_study_readers import combinatorial as c

    sheet = pd.DataFrame(
        {
            "gene": ["DNMT3B", "NCL"],
            "qDMNT3B": [-3.0, -3.0],
            **{f"qG{i}": [0.0, 0.0] for i in range(10)},
        }
    )
    monkeypatch.setattr(c, "_sheet", lambda *args: sheet)
    monkeypatch.setattr(c, "_f", lambda *args: None)
    pos = c.read_Ku2020_emap(tmp_path).query("label == 1")
    assert pos[["gene_a", "gene_b"]].values.tolist() == [["DNMT3B", "NCL"]]


def test_fong_keeps_explicit_line_hits_on_essential_genes(tmp_path, monkeypatch):
    from src.data.builders.sl_study_readers import combinatorial as c

    scores = pd.DataFrame(
        dict(
            target_a_id=["AAVS", "E", "E"],
            target_b_id=["X", "P", "Q"],
            L=[0.0, 1.0, 1.0],
        )
    )
    tables = {
        "cell-line-scores": scores,
        "cell-line-fdrs": scores,
        "S3": pd.DataFrame({"Essential genes": ["E"], "Context": ["L"]}),
        "S4": pd.DataFrame({"Gene A": ["P"], "Gene B": ["E"], "context": ["L"]}),
    }
    monkeypatch.setattr(c, "_sheet", lambda path, name, **kw: tables[name])
    monkeypatch.setattr(c, "_f", lambda *args: None)
    monkeypatch.setattr(c, "FONG_LINEAGE", {"L": "lung"})
    rows = c.read_Fong2024(tmp_path).set_index("gene_b")
    assert rows.loc["P", "label"] == 1
    assert pd.isna(rows.loc["Q", "label"])


def test_nebenfuehr_requires_source_and_both_human_ids(tmp_path, monkeypatch):
    study = "Nebenfuehr2026"

    def source(raw):
        sample = reader(raw).iloc[:3].copy()
        return sample.assign(
            study_id=study,
            list_id="screen",
            line="eHAP",
            gene_a="Trp53",
            gene_b=["Abl1", "C", "D"],
        )

    monkeypatch.setitem(builder.READERS, study, source)
    (tmp_path / "rules.csv").write_text(
        "study_id,reader,design,condition,status,lines\nNebenfuehr2026,Nebenfuehr2026,combinatorial,genetic,ready,eHAP\n"
    )
    (tmp_path / "sl_nebenfuehr_genes.csv").write_text(
        "source,human,entrez,mgi_class\nTrp53,TP53,1,1\nAbl1,ABL1,2,2\nC,C,3,3\n"
    )
    monkeypatch.setattr(
        pd,
        "read_excel",
        lambda *a, **k: pd.DataFrame({"gene": ["Trp53", "Abl1", "C", "D"]}),
    )
    (tmp_path / "ge.csv").write_text("Model,TP53 (1),ABL1 (2),C (4),D (5)\n")
    (tmp_path / "hgnc.txt").write_text(
        "symbol\tprev_symbol\talias_symbol\tentrez_id\nTP53\t\t\t1\nABL1\t\t\t2\nC\t\t\t3\nD\t\t\t5\n"
    )
    out = tmp_path / "bench"
    builder.build(
        tmp_path / "rules.csv",
        tmp_path,
        tmp_path / "ge.csv",
        tmp_path / "hgnc.txt",
        out,
        identities(tmp_path / "ids.csv", "Nebenfuehr2026:eHAP"),
    )
    rows = pd.read_parquet(out / "labels.parquet")
    assert rows.dropna(subset=["label"])[["gene_a", "gene_b"]].values.tolist() == [
        ["ABL1", "TP53"]
    ]
    assert rows.label.isna().sum() == 2
