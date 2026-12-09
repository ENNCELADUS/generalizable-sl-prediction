"""Head S3: the curated experimental human GI rows of BioGRID (tab3) and SynLethDB 3.0,
with degree-matched background pairs.

``y`` is +1 for a negative GI (BioGRID "Negative Genetic" and "Synthetic Lethality",
every SynLethDB SL row), -1 for a positive GI ("Positive Genetic") and 0 for a
background pair. A row is dropped when it has no experimental evidence, no PMID, a PMID
of the SL label rules or of Head S1, a line we cannot map to one ModelID, or a
validation or test line or a patient sibling of one. A row that names no line is kept
with ``model_id = ""`` (the user's decision)."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Collection
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.builders.gi_sources.common import GI_COLUMNS, canonical_pairs, guard_lines
from src.data.depmap import read_line_identities, read_models

BIOGRID_COLUMNS = [
    "Official Symbol Interactor A",
    "Official Symbol Interactor B",
    "Experimental System",
    "Experimental System Type",
    "Publication Source",
    "Organism ID Interactor A",
    "Organism ID Interactor B",
    "Qualifications",
    "Ontology Term Names",
    "Ontology Term Categories",
]
SYNLETHDB_COLUMNS = [
    "x_name",
    "y_name",
    "relation",
    "rel_source",
    "cell_line",
    "pubmed_id",
]
BIOGRID_SIGN = {
    "Negative Genetic": 1.0,
    "Synthetic Lethality": 1.0,
    "Positive Genetic": -1.0,
}
#: SynLethDB evidence labels of an experiment; a row needs one of them. The others are
#: "Computational Prediction", "Text Mining", "Daisy", "Decipher" and "Synlethality".
SYNLETHDB_EXPERIMENTAL = frozenset(
    {
        "CRISPR/CRISPRi",
        "GenomeRNAi",
        "RNAi Screen",
        "Drug Screen",
        "High Throughput",
        "Low Throughput",
    }
)
#: Billmann et al. 2026 (HAP1): Head S1 reads the whole map, and its 10%-gene holdout
#: must not come back through Head S3.
HEAD_S1_PMIDS = frozenset({"42049019"})
#: SynLethDB cell-line values that name no line.
NO_LINE = frozenset({"", "TBD", "NA"})
_CVCL = re.compile(r"CVCL[_:]\s*([A-Z0-9]{4})")
_CELL_SUFFIX = re.compile(r"\s+cell(?:s| lines?)?\s*$", re.IGNORECASE)


def _norm(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    header = pd.read_csv(path, sep="\t", nrows=0).columns
    missing = [c for c in columns if c not in header]
    if missing:
        raise ValueError(f"{path}: {len(missing)} missing column(s): {missing[:5]}")
    return pd.read_csv(
        path, sep="\t", usecols=columns, dtype=str, keep_default_na=False
    )


def _line_index(models_path: Path, identities_path: Path) -> dict[str, set[str]]:
    """Normalised name, RRID or identity spelling -> the line IDs it can mean."""
    models = pd.read_csv(
        models_path,
        usecols=["ModelID", "CellLineName", "StrippedCellLineName", "RRID"],
        dtype=str,
    )
    index: dict[str, set[str]] = {}
    for column in ("CellLineName", "StrippedCellLineName", "RRID"):
        for model_id, name in zip(models["ModelID"], models[column].fillna("")):
            if name:
                index.setdefault(_norm(name), set()).add(model_id)
    for line_id, row in read_line_identities(identities_path).iterrows():
        spellings = [
            s.split(":", 1)[1] for s in row["spellings"].split(";") if s.strip()
        ]
        for name in [line_id, row["name"], row["cellosaurus"], *spellings]:
            if name.strip():
                index.setdefault(_norm(name), set()).add(line_id)
    return index


def _biogrid_mentions(
    qualifications: str, names: str, categories: str
) -> tuple[list[str], str]:
    """The line names a BioGRID row states (a "Cell Line:" field, a Cellosaurus ID or a
    "cell type" ontology term), and its free text to scan when it states none."""
    stated = []
    for segment in qualifications.split("|"):
        field = re.match(r"\s*Cell Line\s*:\s*(.*)", segment, re.IGNORECASE)
        if not field:
            continue
        value = field.group(1)
        ids = _CVCL.findall(value)
        if ids:  # the Cellosaurus ID decides; the names beside it may be anything
            stated += [f"CVCL_{i}" for i in ids]
            continue
        value = re.sub(r"\([^)]*\)|\b(?:EFO|BTO|CELLOSAURUS):\S+", " ", value)
        for part in re.split(r"[,;/]|\band\b", value, flags=re.IGNORECASE):
            part = _CELL_SUFFIX.sub("", part.strip())
            if part:
                stated.append(part)
    for name, category in zip(names.split("|"), categories.split("|")):
        if category == "cell type" and name.strip():
            stated.append(_CELL_SUFFIX.sub("", name.strip()))
    return stated, ("" if stated else qualifications)


def _scan(text: str, index: dict[str, set[str]]) -> set[str] | None:
    """The lines whose name is a word or a word pair of ``text``; None when such a
    name can mean two lines."""
    words = [_norm(w) for w in re.findall(r"[A-Za-z0-9][\w.-]*", text)]
    lines = set()
    for key in words + [a + b for a, b in zip(words, words[1:])]:
        hits = index.get(key, set()) if len(key) >= 3 else set()
        if len(hits) > 1:
            return None
        lines |= hits
    return lines


def _resolve(
    stated: list[str], text: str, index: dict[str, set[str]]
) -> frozenset[str] | None:
    """The line IDs of a row; None when a stated name maps to no line or can mean two.
    A stated name maps by its whole normalised form, else to every line named by one
    of its words or word pairs (all of them: "K562 Jurkat" is two lines, never only
    the first); free text adds the lines it names the same way."""
    lines = set()
    for name in stated:
        hits = index.get(_norm(name), set())
        if len(hits) != 1:
            hits = _scan(name, index)
            if not hits:
                return None
        lines |= hits
    found = _scan(text, index)
    if found is None:
        return None
    return frozenset(lines | found)


def _background(labelled: pd.DataFrame, seed: int) -> pd.DataFrame:
    """One background pair per labelled row, with each gene at exactly its count of
    labelled row ends (the configuration model: the labelled ends, re-paired at
    random). Self-pairs, labelled pairs and repeats are re-paired again, with as many
    random other rows, up to 1,000 rounds; the rows still left then are dropped."""
    rng = np.random.default_rng(seed)
    flip = rng.random(len(labelled)) < 0.5
    first = np.where(flip, labelled["gene_b"], labelled["gene_a"]).astype(object)
    second = rng.permutation(np.where(flip, labelled["gene_a"], labelled["gene_b"]))
    taken = set(zip(labelled["gene_a"], labelled["gene_b"]))
    for _ in range(1000):
        pairs = list(zip(np.minimum(first, second), np.maximum(first, second)))
        bad = (first == second) | pd.Series(pairs).duplicated().to_numpy()
        bad |= np.fromiter((pair in taken for pair in pairs), bool, len(pairs))
        if not bad.any():
            break
        redo = np.union1d(
            np.flatnonzero(bad), rng.choice(len(pairs), int(bad.sum()), replace=False)
        )
        second[redo] = rng.permutation(second[redo])
    frame = pd.DataFrame(
        [p for p, b in zip(pairs, bad) if not b], columns=["gene_a", "gene_b"]
    )
    return frame.assign(y=0.0, weight=1.0, source="S3", study="bg", model_id="")[
        GI_COLUMNS
    ]


def read_curated(
    biogrid_path: Path,
    synlethdb_path: Path,
    rule_pmids: Collection[str],
    mapper: Callable[[str], str],
    genes: Collection[str],
    split_path: Path,
    models_path: Path,
    identities_path: Path,
    seed: int,
) -> pd.DataFrame:
    """The Head S3 GI table: one row per (pair, PMID, line) of the kept experimental
    rows, then as many degree-matched background rows (``study = "bg"``). ``attrs``
    holds the kept PMIDs, the unannotated share, the dropped row counts and the file
    SHA-256 values."""
    bio = _read(Path(biogrid_path), BIOGRID_COLUMNS)
    bio = bio[
        bio["Experimental System"].isin(BIOGRID_SIGN.keys())
        & (bio["Experimental System Type"] == "genetic")
        & (bio["Organism ID Interactor A"] == "9606")
        & (bio["Organism ID Interactor B"] == "9606")
    ]
    if not bio["Publication Source"].str.startswith("PUBMED:").all():
        bad = bio.loc[
            ~bio["Publication Source"].str.startswith("PUBMED:"), "Publication Source"
        ]
        raise ValueError(
            f"{len(bad)} BioGRID row(s) without a PUBMED source: {bad.unique()[:5]}"
        )
    mentions = [
        _biogrid_mentions(*row)
        for row in bio[
            ["Qualifications", "Ontology Term Names", "Ontology Term Categories"]
        ].itertuples(index=False)
    ]
    rows = pd.DataFrame(
        {
            "gene_a": bio["Official Symbol Interactor A"].to_numpy(),
            "gene_b": bio["Official Symbol Interactor B"].to_numpy(),
            "y": bio["Experimental System"].map(BIOGRID_SIGN).to_numpy(),
            "pmid": bio["Publication Source"].str.removeprefix("PUBMED:").to_numpy(),
            "stated": [tuple(m[0]) for m in mentions],
            "text": [m[1] for m in mentions],
        }
    )

    sl = _read(Path(synlethdb_path), SYNLETHDB_COLUMNS)
    if set(sl["relation"]) - {"SL"}:
        raise ValueError(
            f"{synlethdb_path}: relations other than SL: "
            f"{sorted(set(sl['relation']) - {'SL'})[:5]}"
        )
    experimental = (
        sl["rel_source"]
        .str.split(";")
        .map(lambda s: bool(SYNLETHDB_EXPERIMENTAL & set(s)))
    )
    counts = {"dropped_computational": int((~experimental).sum())}
    sl = sl[experimental]
    rows = pd.concat(
        [
            rows,
            pd.DataFrame(
                {
                    "gene_a": sl["x_name"].to_numpy(),
                    "gene_b": sl["y_name"].to_numpy(),
                    "y": 1.0,
                    "pmid": sl["pubmed_id"].str.strip().to_numpy(),
                    "stated": [
                        tuple(
                            p.strip() for p in c.split(";") if p.strip() not in NO_LINE
                        )
                        for c in sl["cell_line"]
                    ],
                    "text": "",
                }
            ),
        ],
        ignore_index=True,
    )
    for name, dropped in (
        ("dropped_no_pmid", {""}),
        ("dropped_rule_pmid", set(rule_pmids)),
        ("dropped_head_s1_pmid", HEAD_S1_PMIDS),
    ):
        drop = rows["pmid"].isin(dropped)
        counts[name] = int(drop.sum())
        rows = rows[~drop]

    index = _line_index(Path(models_path), Path(identities_path))
    patients = read_models(Path(models_path), Path(identities_path))["patient_id"]
    split = json.loads(Path(split_path).read_text())
    held_patients = set(patients.loc[sorted(set(split["val"]) | set(split["test"]))])
    cache = {
        key: _resolve(*key, index) for key in set(zip(rows["stated"], rows["text"]))
    }
    lines = pd.Series(
        [cache[key] for key in zip(rows["stated"], rows["text"])], index=rows.index
    )
    unmapped = lines.isna()
    held = lines.map(lambda s: bool(s) and any(patients[x] in held_patients for x in s))
    counts["dropped_unmapped_line"] = int(unmapped.sum())
    counts["dropped_heldout_line"] = int(held.sum())
    # SynLethDB repeats BioGRID rows with the line "TBD": a row without a line from a
    # publication that screened a held-out or unknown line may be on that line
    doubtful = rows["pmid"].isin(set(rows.loc[unmapped | held, "pmid"]))
    unsure = doubtful & lines.map(lambda s: s == frozenset())
    counts["dropped_unannotated_doubtful_pmid"] = int(unsure.sum())
    rows = rows[~unmapped & ~held & ~unsure]
    rows = rows.assign(model_id=lines[rows.index].map(lambda s: sorted(s) or [""]))
    rows = rows.explode("model_id")

    table = rows.assign(weight=1.0, source="S3", study="PMID:" + rows["pmid"])[
        GI_COLUMNS
    ]
    labelled = canonical_pairs(table.reset_index(drop=True), mapper, genes)
    # one study and line calls the pair both ways
    conflict = ~labelled["y"].isin([-1.0, 1.0])
    counts["dropped_conflict"] = int(conflict.sum())
    labelled = labelled[~conflict]
    # the same pair and publication without a line in one database and with one in
    # the other: keep the row with the line
    key = ["gene_a", "gene_b", "study"]
    lined = labelled.loc[labelled["model_id"] != "", key].drop_duplicates()
    repeat = (labelled["model_id"] == "") & pd.MultiIndex.from_frame(
        labelled[key]
    ).isin(pd.MultiIndex.from_frame(lined))
    counts["dropped_unannotated_repeat"] = int(repeat.sum())
    labelled = labelled[~repeat].reset_index(drop=True)
    guard_lines(labelled["model_id"], split_path, models_path, identities_path)

    out = pd.concat([labelled, _background(labelled, seed)], ignore_index=True)
    out.attrs = {
        **labelled.attrs,
        **counts,
        "pmids": sorted(set(labelled["study"].str.removeprefix("PMID:"))),
        "unannotated_share": float((labelled["model_id"] == "").mean()),
        "n_neg_gi": int((labelled["y"] == 1.0).sum()),
        "n_pos_gi": int((labelled["y"] == -1.0).sum()),
        "n_bg": len(out) - len(labelled),
        "bg_unplaced": len(labelled) - (len(out) - len(labelled)),
        "seed": seed,
        "biogrid_sha256": hashlib.sha256(Path(biogrid_path).read_bytes()).hexdigest(),
        "synlethdb_sha256": hashlib.sha256(
            Path(synlethdb_path).read_bytes()
        ).hexdigest(),
    }
    return out
