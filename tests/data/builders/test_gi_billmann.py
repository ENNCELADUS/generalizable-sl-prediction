import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.data.builders.gi_sources import billmann2026, extra_human
from src.data.builders.gi_sources.billmann2026 import read_billmann
from src.data.builders.gi_sources.common import GI_COLUMNS
from src.data.builders.gi_sources.extra_human import read_extra_human
from src.data.depmap import IDENTITY_COLUMNS


@pytest.fixture
def lines(tmp_path):
    """An SL split (ACH-3 is a validation line), Model.csv and an identity table that
    holds one line without a ModelID (CVCL_4388, as hTERT RPE-1)."""
    split = {"train": ["ACH-1", "ACH-2", "ACH-5"], "val": ["ACH-3"], "test": []}
    (tmp_path / "split.json").write_text(json.dumps(split))
    pd.DataFrame(
        {
            "ModelID": ["ACH-1", "ACH-2", "ACH-3", "ACH-5", "ACH-002475"],
            "PatientID": ["P1", "P2", "P3", "P5", "P8"],
            "OncotreeLineage": ["Lung"] * 5,
        }
    ).to_csv(tmp_path / "Model.csv", index=False)
    pd.DataFrame(
        [["CVCL_4388", "hTERT-RPE1", "", "", "", "P9", "Eye", "true", ""]],
        columns=IDENTITY_COLUMNS,
    ).to_csv(tmp_path / "ids.csv", index=False)
    return tmp_path / "split.json", tmp_path / "Model.csv", tmp_path / "ids.csv"


def _slkb_zip(path, rows):
    """An SLKB SQL dump that holds ``rows`` (pmid, line, gene_1, gene_2, score) of
    cdko_original_sl_results."""
    inserts = [
        f"INSERT INTO cdko_original_sl_results VALUES({i},{i},'{a}|{b}','{pmid}',"
        f"'{line}','{a}','{b}','{'SL' if score < -1 else 'Not SL'}',{score},"
        "0.0,-1.0,0.0);\n"
        for i, (pmid, line, a, b, score) in enumerate(rows)
    ]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("SQL_Dumps/SLKB-sqlite3_dump.sql", "".join(inserts))
    return path


def _genes(n):
    return [f"G{i:02d}" for i in range(n)]


def _screen(pmid, line, n, rng):
    genes = _genes(n)
    return [
        (pmid, line, genes[i], genes[j], float(rng.normal()))
        for i in range(n)
        for j in range(i + 1, n)
    ]


def test_extra_human_reads_diehl_with_positive_sl(tmp_path, lines):
    rng = np.random.default_rng(0)
    single = dict.fromkeys(_genes(8), 0.0) | {"G06": -5.0, "G07": -5.0}
    rows = [
        (p, line, a, b, single[a] + single[b] + 0.1 * score)
        for p, line, a, b, score in _screen("33956155", "RPE1", 8, rng)
    ]
    # the lowest LFC is G06-G07 (two strong single effects); the SL pair is G00-G01
    rows[0] = ("33956155", "RPE1", "G00", "G01", -3.0)
    path = _slkb_zip(tmp_path / "slkb.zip", rows)
    s1, c2 = read_extra_human(
        path, lambda s: s, _genes(8), frozenset(), *lines, context_lines={"CVCL_4388"}
    )
    assert c2.empty and list(c2.columns) == GI_COLUMNS
    assert list(s1.columns) == GI_COLUMNS
    assert set(s1["model_id"]) == {"CVCL_4388"} and set(s1["study"]) == {"Diehl2021"}
    assert (s1["source"] == "S1").all() and len(s1) == 28
    top = s1.set_index(["gene_a", "gene_b"])["y"]
    assert top[("G00", "G01")] > 0 and top[("G00", "G01")] == top.max()
    assert s1.attrs["routing"] == {"Diehl2021": "S1"}


def test_extra_human_routes_by_line_cover(tmp_path, lines, monkeypatch):
    monkeypatch.setattr(
        extra_human,
        "STUDIES",
        {
            "Inside": ("111", {"L1": "ACH-1", "L2": "ACH-2"}),
            "Partly": ("222", {"L1": "ACH-1", "L5": "ACH-5"}),
        },
    )
    rng = np.random.default_rng(1)
    rows = [
        *_screen("111", "L1", 8, rng),
        *_screen("111", "L2", 8, rng),
        *_screen("222", "L1", 8, rng),
        *_screen("222", "L5", 8, rng),
    ]
    path = _slkb_zip(tmp_path / "slkb.zip", rows)
    held = frozenset({"G07"})
    s1, c2 = read_extra_human(
        path, lambda s: s, _genes(8), held, *lines, context_lines={"ACH-1", "ACH-2"}
    )
    assert set(c2["study"]) == {"Inside"} and (c2["source"] == "C2").all()
    assert set(c2["model_id"]) == {"ACH-1", "ACH-2"}
    assert set(s1["study"]) == {"Partly"} and (s1["source"] == "S1").all()
    assert set(s1["model_id"]) == {"ACH-1", "ACH-5"}
    assert s1.attrs["routing"] == {"Inside": "C2", "Partly": "S1"}
    # each screen is scaled on its own non-holdout pairs: median 0 there
    for _, screen in pd.concat([s1, c2]).groupby(["study", "model_id"]):
        fit = ~screen["gene_a"].isin(held) & ~screen["gene_b"].isin(held)
        assert abs(screen.loc[fit, "y"].median()) < 1e-9


def test_extra_human_refuses_held_out_line(tmp_path, lines, monkeypatch):
    monkeypatch.setattr(extra_human, "STUDIES", {"Held": ("333", {"L3": "ACH-3"})})
    path = _slkb_zip(
        tmp_path / "slkb.zip", _screen("333", "L3", 6, np.random.default_rng(2))
    )
    with pytest.raises(ValueError, match="held-out SL line ACH-3"):
        read_extra_human(
            path, lambda s: s, _genes(6), frozenset(), *lines, context_lines=set()
        )


def _billmann(tmp_path, columns):
    """A Data S4 file whose qGI sheet holds ``columns`` (screen -> qGI per library
    gene ``G00``..``G07`` and the alias ``OLD1`` of ``G01``)."""
    library = [*_genes(8), "OLD1"]
    frame = pd.DataFrame({billmann2026.ARRAY: library, **columns})
    frame.to_excel(
        tmp_path / billmann2026.FILE, sheet_name=billmann2026.SHEET, index=False
    )
    return tmp_path


def _alias(symbol):
    return {"OLD1": "G01"}.get(symbol, symbol)


def test_billmann_merges_aliases_and_orientations(tmp_path, lines):
    rng = np.random.default_rng(3)
    base = {name: rng.normal(0.0, 0.1, 9) for name in ("G01", "OLD1", "G02")}
    base["G01"][8] = 5.0  # G01 x OLD1: a self-pair after the mapping

    def run(folder, g01_g02, old1_g02, g02_g01):
        # G01 x G02 measured three times: two screens of G01 (one under its alias
        # OLD1) and the reciprocal screen of G02
        cols = {k: v.copy() for k, v in base.items()}
        cols["G01"][2], cols["OLD1"][2], cols["G02"][1] = g01_g02, old1_g02, g02_g01
        folder.mkdir()
        root = _billmann(
            folder,
            {
                "G01_001_min": cols["G01"],
                "OLD1_002_rich": cols["OLD1"],
                "G02_003_min": cols["G02"],
            },
        )
        out = read_billmann(root, _alias, _genes(8), frozenset(), *lines)
        return out, out.set_index(["gene_a", "gene_b"])["y"]

    out, y = run(tmp_path / "a", 0.4, 0.8, 0.6)
    assert list(out.columns) == GI_COLUMNS
    assert (out["gene_a"] < out["gene_b"]).all()
    assert not out.duplicated(["gene_a", "gene_b"]).any()
    assert set(out["model_id"]) == {"ACH-002475"} and set(out["source"]) == {"S1"}
    assert out.attrs["dropped_self_pairs"] == 5  # G01|OLD1 x G01|OLD1, G02 x G02
    assert "orientation_pearson" in out.attrs and out.attrs["screens"] == 3
    # the same mean of the three gives the same row; another mean does not
    same = run(tmp_path / "b", 0.6, 0.6, 0.6)[1][("G01", "G02")]
    assert same == pytest.approx(y[("G01", "G02")])
    assert run(tmp_path / "c", 0.9, 0.9, 0.9)[1][("G01", "G02")] < y[("G01", "G02")]


def test_billmann_sign_positive_is_sl(tmp_path, lines):
    qgi = np.zeros(9)
    qgi[:8] = np.linspace(-0.2, 0.2, 8)
    qgi[5] = -3.0  # G00 x G05: a strong negative GI
    root = _billmann(tmp_path, {"G00_001_min": qgi})
    out = read_billmann(root, _alias, _genes(8), frozenset(), *lines)
    y = out.set_index(["gene_a", "gene_b"])["y"]
    assert y[("G00", "G05")] > 0 and y[("G00", "G05")] == y.max()


def test_billmann_refuses_unknown_column(tmp_path, lines):
    root = _billmann(tmp_path, {"G00_001_min": np.zeros(9), "notes": np.zeros(9)})
    with pytest.raises(ValueError, match="no query screen"):
        read_billmann(root, _alias, _genes(8), frozenset(), *lines)


def test_billmann_called_keeps_the_score_of_the_study_s_calls_only(tmp_path, lines):
    qgi = np.linspace(-0.2, 0.2, 9)
    qgi[5], qgi[6] = -3.0, -2.0  # G00 x G05 and G00 x G06: strong negative GI
    frame = pd.DataFrame({billmann2026.ARRAY: [*_genes(8), "OLD1"], "G00_001_min": qgi})
    calls = pd.DataFrame({"library_gene": ["G05"], "query_screen": ["G00_001_min"]})

    def write(calls):
        with pd.ExcelWriter(tmp_path / billmann2026.FILE) as book:
            frame.to_excel(book, sheet_name=billmann2026.SHEET, index=False)
            calls.to_excel(book, sheet_name=billmann2026.CALLS, index=False)

    write(calls)
    every = read_billmann(tmp_path, _alias, _genes(8), frozenset(), *lines)
    out = read_billmann(tmp_path, _alias, _genes(8), frozenset(), *lines, called=True)
    assert out[["gene_a", "gene_b"]].equals(every[["gene_a", "gene_b"]])
    y, full = (t.set_index(["gene_a", "gene_b"])["y"] for t in (out, every))
    # the called pair keeps its score; the uncalled strong pair has the target 0
    assert y[("G00", "G05")] == full[("G00", "G05")] > 0
    assert full[("G00", "G06")] > 0 and (y.drop(("G00", "G05")) == 0).all()
    assert (out["weight"] == 1.0).all() and (every["weight"] == 1.0).all()
    assert out.attrs["called_screen_rows"] == 1 and out.attrs["called_pairs_sl"] == 1
    # a call that is no row of the qGI matrix is refused
    write(pd.concat([calls, calls.assign(library_gene="G99")]))
    with pytest.raises(ValueError, match="2 rows in"):
        read_billmann(tmp_path, _alias, _genes(8), frozenset(), *lines, called=True)


def test_billmann_label_rows_call_a_negative_gi_only(tmp_path, lines):
    qgi = np.linspace(-0.2, 0.2, 9)
    qgi[5], qgi[6], qgi[7] = -3.0, -2.0, 2.0
    library = [*_genes(8), "OLD1"]
    frame = pd.DataFrame({billmann2026.ARRAY: library, "G00_001_min": qgi})
    fdr = pd.DataFrame({billmann2026.ARRAY: library, "G00_001_min": np.full(9, 0.5)})
    # the study calls G05 (negative) and G07 (positive); G06 is strong and not called
    calls = pd.DataFrame(
        {"library_gene": ["G05", "G07"], "query_screen": ["G00_001_min"] * 2}
    )
    with pd.ExcelWriter(tmp_path / billmann2026.FILE) as book:
        frame.to_excel(book, sheet_name=billmann2026.SHEET, index=False)
        fdr.to_excel(book, sheet_name=billmann2026.FDR_SHEET, index=False)
        calls.to_excel(book, sheet_name=billmann2026.CALLS, index=False)
    out = billmann2026.label_rows(tmp_path, _alias, *lines)
    assert list(out.columns) == billmann2026.LABEL_COLUMNS
    assert set(out["list_id"]) == {"Billmann2026|HAP1|G00_001_min"}
    assert (out["gene_a"] == "G00").all() and (out["model_id"] == "ACH-002475").all()
    # no row of the query gene with itself; the alias of G01 is its second row
    assert sorted(out["gene_b"]) == _genes(8)[1:]
    assert set(out.loc[out["label"] == 1, "gene_b"]) == {"G05"}
    assert out.set_index("gene_b").loc["G06", "score"] == -2.0
