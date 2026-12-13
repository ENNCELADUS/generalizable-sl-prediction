"""Build, update and verify the experiment registry, ``results/registry.sqlite``.

The registry holds no fact of its own: it is rebuilt from the files of ``results/`` and
the supplementary metadata ``results/_registry/studies.yaml``. Each directory of
``results/`` is one *record* unit; the loose files at the top of ``results/`` are the
unit ``_root``; ``_registry/`` (the metadata and the verbatim protocol snapshots in
``sources/``) is the *study* unit, whose ``## N.`` and ``### N.M`` sections become the
studies. A unit's digest is the SHA-256 of its files; ``update`` replaces only the units
whose digest changed; every row carries its unit (a metric or a comparison through its
record, which is the unit).

Structured numbers come from four result formats, by their keys: a run's
``metrics.json`` (``run_id`` and ``sl``), a three-seed report of ``late_fusion``
(``members`` and ``sets``), a harness report (``summary`` and ``paired_differences``)
and the loss-comparison tables (``arms`` and ``contrasts``). Each value keeps the file
and the JSON path it came from, so ``verify`` reads it again. Every other file is an
artifact with its digest; Markdown, text and HTML go into the full-text index, and a
Markdown paragraph that opens with a bold label (``**Decision``, ``**Reading``,
``**Result``, ...) is also a row of ``decisions``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sqlite3
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = "1"
# the registry depends on this code too: a change of it rebuilds the registry
BUILDER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
DB_NAME = "registry.sqlite"
STUDY_UNIT = "_registry"
ROOT_UNIT = "_root"
SUPPLEMENT = "studies.yaml"
SKIP_NAMES = {".DS_Store"}
SETS = (
    "val",
    "test",
    "test_without_geneeffect",
    "val_with_geneeffect",
    "test_with_geneeffect",
)
# the harness's comparison with the training SL fraction is a control that reports
# never show
SKIP_HARNESS_KEYS = {
    "split",
    "group",
    "scorer",
    "lines",
    "stratum",
    "minus_pair_identity",
    "interval",
}
DECISION_LABELS = (
    "decision",
    "the user's decision",
    "the user's decisions",
    "reading",
    "readings",
    "result",
    "results",
    "claim boundary",
    "rationale",
    "answer",
    "verdict",
    "limits",
    "open",
    "not run",
    "not done",
    "question",
)
TABLES = (
    "experiments",
    "links",
    "arms",
    "runs",
    "metrics",
    "comparisons",
    "decisions",
    "artifacts",
)

SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE units(unit TEXT PRIMARY KEY, digest TEXT NOT NULL);
CREATE TABLE experiments(unit TEXT NOT NULL, id TEXT PRIMARY KEY, kind TEXT NOT NULL,
  title TEXT, track TEXT, date TEXT, section TEXT, status TEXT, outcome TEXT, benchmark
  TEXT,
  source TEXT);
CREATE TABLE links(unit TEXT NOT NULL, study TEXT NOT NULL, record TEXT NOT NULL,
  PRIMARY KEY(study, record));
CREATE TABLE arms(unit TEXT NOT NULL, experiment_id TEXT NOT NULL, name TEXT NOT NULL,
  params TEXT, source TEXT, PRIMARY KEY(experiment_id, name));
CREATE TABLE runs(unit TEXT NOT NULL, experiment_id TEXT NOT NULL, run_id TEXT NOT NULL,
  arm TEXT, seed INTEGER, source TEXT, PRIMARY KEY(experiment_id, run_id));
CREATE TABLE metrics(experiment_id TEXT NOT NULL, arm TEXT, run_id TEXT, metric TEXT
  NOT NULL,
  population TEXT, stratum TEXT, aggregation TEXT NOT NULL, members INTEGER, lines
  INTEGER,
  value REAL, artifact INTEGER NOT NULL REFERENCES artifacts(id), json_path TEXT NOT
  NULL);
CREATE TABLE comparisons(experiment_id TEXT NOT NULL, arm TEXT, control TEXT, metric
  TEXT,
  population TEXT, stratum TEXT, lines INTEGER, difference REAL, ci_low REAL, ci_high
  REAL,
  seed_differences TEXT, artifact INTEGER NOT NULL REFERENCES artifacts(id), json_path
  TEXT NOT NULL);
CREATE TABLE decisions(unit TEXT NOT NULL, experiment_id TEXT NOT NULL, kind TEXT NOT
  NULL,
  text TEXT NOT NULL, source TEXT NOT NULL, line INTEGER);
CREATE TABLE artifacts(id INTEGER PRIMARY KEY, unit TEXT NOT NULL, experiment_id TEXT
  NOT NULL,
  path TEXT NOT NULL UNIQUE, kind TEXT, bytes INTEGER, sha256 TEXT NOT NULL);
CREATE VIRTUAL TABLE search USING fts5(unit UNINDEXED, experiment_id UNINDEXED,
  kind UNINDEXED, source UNINDEXED, heading, body, tokenize = 'porter unicode61');
"""


# --- files and digests ---------------------------------------------------------------


def unit_names(results: Path) -> list[str]:
    names = [
        p.name for p in results.iterdir() if p.is_dir() and not p.name.startswith(".")
    ]
    if any(loose_files(results)):
        names.append(ROOT_UNIT)
    return sorted(names)


def loose_files(results: Path) -> list[Path]:
    return sorted(
        p
        for p in results.iterdir()
        if p.is_file()
        and not p.name.startswith((DB_NAME, "."))
        and p.name not in SKIP_NAMES
    )


def unit_files(results: Path, unit: str) -> list[Path]:
    if unit == ROOT_UNIT:
        return loose_files(results)
    return sorted(
        p
        for p in (results / unit).rglob("*")
        if p.is_file()
        and p.name not in SKIP_NAMES
        and "/." not in "/" + p.relative_to(results).as_posix()
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unit_digest(results: Path, unit: str) -> tuple[str, dict[Path, str]]:
    shas = {p: sha256(p) for p in unit_files(results, unit)}
    listing = "".join(
        f"{p.relative_to(results).as_posix()}\t{s}\n" for p, s in shas.items()
    )
    return hashlib.sha256(listing.encode()).hexdigest(), shas


# --- text ----------------------------------------------------------------------------


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        self._skip += tag in ("style", "script")
        self._in_title = tag == "title"

    def handle_endtag(self, tag: str) -> None:
        self._skip -= tag in ("style", "script")
        self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip and data.strip():
            self.parts.append(data.strip())


def html_text(raw: str) -> tuple[str, str]:
    parser = _Text()
    parser.feed(raw)
    return parser.title.strip(), " ".join(parser.parts)


def markdown_chunks(text: str) -> list[tuple[str, str]]:
    """Split Markdown at its headings: (heading, body) pairs, the text before any
    heading first."""
    chunks: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        heading = re.match(r"^#{1,4} (.+)", line)
        if heading:
            chunks.append((heading.group(1).strip(), []))
        else:
            chunks[-1][1].append(line)
    return [(h, "\n".join(b).strip()) for h, b in chunks if h or "".join(b).strip()]


def label_of(text: str) -> str | None:
    """The decision kind of a paragraph that opens with a bold label, as in
    ``**Reading.**``."""
    match = re.match(
        r"^\*\*([^*.:(,;\n]+)", text
    )  # the label's words; a bold span may wrap a line
    if not match:
        return None
    label = match.group(1).strip().lower()
    for known in sorted(DECISION_LABELS, key=len, reverse=True):
        if label == known or label.startswith(known + " "):
            return {
                "the user's decision": "decision",
                "the user's decisions": "decision",
                "results": "result",
                "readings": "reading",
            }.get(known, known)
    return None


def labelled_paragraphs(text: str) -> list[tuple[str, str, int]]:
    """(kind, verbatim text, first line) of each paragraph or top bullet that opens
    with a label."""
    found = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        bullet = stripped.startswith("- ")
        kind = label_of(stripped[2:] if bullet else stripped)
        if kind is None:
            i += 1
            continue
        indent = len(lines[i]) - len(stripped)
        block = [lines[i]]
        j = i + 1
        while j < len(lines) and lines[j].strip():
            nxt = lines[j]
            if re.match(r"^#{1,4} ", nxt):
                break
            if (
                bullet
                and len(nxt) - len(nxt.lstrip()) <= indent
                and nxt.lstrip().startswith("- ")
            ):
                break
            if (
                not bullet
                and nxt.lstrip().startswith("|")
                and not lines[i].lstrip().startswith("|")
            ):
                break
            block.append(nxt)
            j += 1
        found.append((kind, "\n".join(block).strip(), i + 1))
        i = j
    return found


def protocol_sections(text: str, source_id: str, first: int) -> list[dict[str, Any]]:
    """The ``## N.`` and ``### N.M`` sections of a protocol snapshot, at or after
    section ``first``.

    A section's date is the date in its heading, else that of its ``##`` parent, else
    none."""
    sections: list[dict[str, Any]] = []
    parent = None
    for number, line in enumerate(text.splitlines(), start=1):
        match = re.match(r"^(##|###) (?:(\d+(?:\.\d+)?)\.? )?(.+)$", line)
        if match:
            level, num, title = match.groups()
            if level == "##":
                parent = num
            if num is None:
                if parent is None:
                    continue
                slug = re.sub(
                    r"[^a-z0-9]+", "-", re.sub(r"\(.*?\)", "", title).lower()
                ).strip("-")
                num = f"{parent}-{slug}"
            if int(re.match(r"\d+", num).group()) < first:
                sections.append({"skip": True, "lines": []})
                continue
            date = re.search(
                r"\((?:[^()]*?)(\d{4}-\d{2}-\d{2})\)\s*$", title
            ) or re.search(r"(\d{4}-\d{2}-\d{2})", title)
            sections.append(
                {
                    "id": f"{source_id}-{num}",
                    "section": f"§{num}" if "-" not in num else f"§{parent}",
                    "title": title.strip(),
                    "date": date.group(1) if date else None,
                    "start": number,
                    "parent": f"{source_id}-{parent}" if level == "###" else None,
                    "lines": [line],
                }
            )
        elif sections:
            sections[-1]["lines"].append(line)
    studies = [s for s in sections if not s.get("skip")]
    by_id = {s["id"]: s for s in studies}
    for study in studies:
        if study["date"] is None and study["parent"] in by_id:
            study["date"] = by_id[study["parent"]]["date"]
        study["text"] = "\n".join(study.pop("lines"))
    return studies


def first_title(results: Path, files: list[Path]) -> str | None:
    def rank(p: Path) -> tuple[int, int, str]:
        preferred = ("results.md", "README.md", "summary.md", "summary.html")
        return (
            preferred.index(p.name) if p.name in preferred else 9,
            len(p.parts),
            str(p),
        )

    for path in sorted((p for p in files if p.suffix in (".md", ".html")), key=rank):
        raw = path.read_text(errors="replace")
        if path.suffix == ".html":
            title = html_text(raw)[0]
        else:
            heading = re.search(r"^#{1,2} (.+)$", raw, re.M)
            title = heading.group(1).strip() if heading else ""
        if title:
            return title
    return None


# --- result formats ------------------------------------------------------------------


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Sink:
    """Collects the rows of one unit before they are written."""

    def __init__(self, unit: str) -> None:
        self.unit = unit
        self.rows: dict[str, list[tuple]] = {name: [] for name in TABLES}
        self.search: list[tuple] = []
        self._arms: set[tuple[str, str]] = set()
        self._runs: set[tuple[str, str]] = set()

    def arm(self, experiment: str, name: str, source: str, params: Any = None) -> None:
        if (experiment, name) not in self._arms:
            self._arms.add((experiment, name))
            self.rows["arms"].append(
                (
                    self.unit,
                    experiment,
                    name,
                    json.dumps(params) if params else None,
                    source,
                )
            )

    def run(
        self,
        experiment: str,
        run_id: str,
        arm: str | None,
        source: str,
        seed: int | None = None,
    ) -> None:
        if (experiment, run_id) not in self._runs:
            self._runs.add((experiment, run_id))
            if seed is None:
                match = re.search(r"_seed(\d+)", run_id)
                seed = int(match.group(1)) if match else None
            self.rows["runs"].append((self.unit, experiment, run_id, arm, seed, source))

    def metric(
        self,
        experiment,
        arm,
        run_id,
        metric,
        population,
        stratum,
        aggregation,
        members,
        lines,
        value,
        source,
        path,
    ) -> None:
        if is_number(value):
            self.rows["metrics"].append(
                (
                    experiment,
                    arm,
                    run_id,
                    metric,
                    population,
                    stratum,
                    aggregation,
                    members,
                    lines,
                    float(value),
                    source,
                    compact(path),
                )
            )

    def comparison(
        self,
        experiment,
        arm,
        control,
        metric,
        population,
        stratum,
        lines,
        entry,
        source,
        path,
        seeds=None,
    ) -> None:
        if not isinstance(entry, dict) or not is_number(entry.get("difference")):
            return
        low, high = (entry.get("interval") or [None, None])[:2]
        self.rows["comparisons"].append(
            (
                experiment,
                arm,
                control,
                metric,
                population,
                stratum,
                lines,
                float(entry["difference"]),
                low,
                high,
                json.dumps(seeds) if seeds is not None else None,
                source,
                compact([*path, "difference"]),
            )
        )

    def text(
        self, experiment: str, kind: str, source: str, heading: str, body: str
    ) -> None:
        self.search.append((self.unit, experiment, kind, source, heading, body))

    def decisions(
        self, experiment: str, text: str, source: str, offset: int = 0
    ) -> None:
        for kind, paragraph, line in labelled_paragraphs(text):
            self.rows["decisions"].append(
                (self.unit, experiment, kind, paragraph, source, line + offset)
            )
            self.text(experiment, f"decision:{kind}", source, kind, paragraph)


def compact(path: list) -> str:
    return json.dumps(path, separators=(",", ":"))


def run_arm(run_id: str) -> str:
    return re.sub(r"_seed\d+.*$", "", run_id)


def parse_run(sink: Sink, exp: str, src: str, data: dict) -> None:
    run_id = str(data["run_id"])
    arm = run_arm(run_id)
    sink.arm(exp, arm, src)
    sink.run(
        exp,
        run_id,
        arm,
        src,
        data.get("seed") if isinstance(data.get("seed"), int) else None,
    )
    for block, prefix in (("sl", ""), ("stage_one", "stage_one.")):
        for pop, values in (data.get(block) or {}).items():
            if isinstance(values, dict):
                for key, value in values.items():
                    if key != "lines":
                        sink.metric(
                            exp,
                            arm,
                            run_id,
                            prefix + key,
                            pop,
                            None,
                            "run",
                            1,
                            values.get("lines"),
                            value,
                            src,
                            [block, pop, key],
                        )


def parse_late_fusion(sink: Sink, exp: str, src: str, data: dict) -> None:
    members = data.get("members") or {}
    aggregation = {row: "ensemble" if " + " in row else "seed_mean" for row in members}
    for pop, rows in data["sets"].items():
        for row, values in rows.items():
            sink.arm(exp, row, src)
            for key, value in values.items():
                if key != "lines":
                    sink.metric(
                        exp,
                        row,
                        None,
                        key,
                        pop,
                        None,
                        aggregation.get(row, "seed_mean"),
                        members.get(row),
                        values.get("lines"),
                        value,
                        src,
                        ["sets", pop, row, key],
                    )
    for i, entry in enumerate(data.get("differences") or []):
        for pop in SETS:
            sink.comparison(
                exp,
                entry["row"],
                entry["control"],
                "four_metric_mean",
                pop,
                None,
                None,
                entry.get(pop),
                src,
                ["differences", i, pop],
            )
    for pop, rows in (data.get("agreement") or {}).items():
        for row, value in rows.items():
            sink.metric(
                exp,
                row,
                None,
                "seed_agreement",
                pop,
                None,
                aggregation.get(row, "seed_mean"),
                members.get(row),
                None,
                value,
                src,
                ["agreement", pop, row],
            )
    for arm, sets in (data.get("line_use") or {}).items():
        for pop, entry in sets.items():
            sink.comparison(
                exp,
                arm,
                "the mean score on other lines' inputs",
                "four_metric_mean",
                pop,
                None,
                None,
                entry,
                src,
                ["line_use", arm, pop],
            )
    for i, entry in enumerate(data.get("line_use_differences") or []):
        for pop in SETS:
            sink.comparison(
                exp,
                entry["row"],
                entry["control"],
                "own_line_use",
                pop,
                None,
                None,
                entry.get(pop),
                src,
                ["line_use_differences", i, pop],
            )
    for arm, sets in (data.get("cross_line_ordering") or {}).items():
        for pop, entry in sets.items():
            if isinstance(entry, dict):
                sink.metric(
                    exp,
                    arm,
                    None,
                    "cross_line_ordering",
                    pop,
                    None,
                    "seed_mean",
                    len(entry.get("seeds") or []) or None,
                    None,
                    entry.get("mean"),
                    src,
                    ["cross_line_ordering", arm, pop, "mean"],
                )


def parse_harness(sink: Sink, exp: str, src: str, data: dict) -> None:
    def stratum(row: dict) -> str | None:
        group, part = row.get("group"), row.get("stratum")
        return group if part in (None, group) else f"{group}/{part}"

    for i, row in enumerate(data["summary"]):
        scorer = row.get("scorer")
        if scorer is None:
            continue
        sink.arm(exp, scorer, src)
        for key, value in row.items():
            if key not in SKIP_HARNESS_KEYS:
                sink.metric(
                    exp,
                    scorer,
                    None,
                    key,
                    row.get("split"),
                    stratum(row),
                    "harness",
                    None,
                    row.get("lines"),
                    value,
                    src,
                    ["summary", i, key],
                )
    for i, row in enumerate(data["paired_differences"]):
        sink.comparison(
            exp,
            row.get("scorer"),
            row.get("control"),
            row.get("metric"),
            row.get("split"),
            stratum(row),
            row.get("lines"),
            row,
            src,
            ["paired_differences", i],
        )


def parse_loss_tables(sink: Sink, exp: str, src: str, data: dict) -> None:
    runs = (data.get("provenance") or {}).get("runs") or {}
    for arm, metrics in data["arms"].items():
        sink.arm(exp, arm, src, (data.get("selected") or {}).get(arm))
        for run_id in runs.get(arm, []):
            sink.run(exp, run_id, arm, src)
        for metric, pops in metrics.items():
            name = "four_metric_mean" if metric == "four" else metric
            for pop, value in pops.items():
                sink.metric(
                    exp,
                    arm,
                    None,
                    name,
                    pop,
                    None,
                    "seed_mean",
                    len(runs.get(arm, [])) or None,
                    None,
                    value,
                    src,
                    ["arms", arm, metric, pop],
                )
    for arm, values in (data.get("stage_one") or {}).items():
        for key, value in values.items():
            sink.metric(
                exp,
                arm,
                None,
                f"stage_one.{key}",
                "test",
                None,
                "seed_mean",
                len(runs.get(arm, [])) or None,
                None,
                value,
                src,
                ["stage_one", arm, key],
            )
    for i, row in enumerate(data.get("contrasts") or []):
        sink.comparison(
            exp,
            row["arm"],
            row["control"],
            "four_metric_mean",
            row["side"],
            None,
            row.get("lines"),
            row,
            src,
            ["contrasts", i],
            row.get("seeds"),
        )
    for study, search in (data.get("search") or {}).items():
        for i, trial in enumerate(search.get("trials") or []):
            name = f"{study}, trial {trial['trial']:02d}"
            sink.arm(exp, name, src, trial.get("params"))
            for run_id in trial.get("runs") or []:
                sink.run(exp, run_id, name, src)
            sink.metric(
                exp,
                name,
                None,
                "search_value",
                "val",
                None,
                "seed_mean",
                len(trial.get("runs") or []) or None,
                None,
                trial.get("value"),
                src,
                ["search", study, "trials", i, "value"],
            )


FORMATS = (
    (("arms", "contrasts"), parse_loss_tables),
    (("members", "sets"), parse_late_fusion),
    (("summary", "paired_differences"), parse_harness),
    (("run_id", "sl"), parse_run),
)


def walk_values(data: Any, key: str) -> list[Any]:
    found = []
    if isinstance(data, dict):
        for k, v in data.items():
            found += [v] if k == key else walk_values(v, key)
    elif isinstance(data, list):
        for v in data:
            found += walk_values(v, key)
    return found


# --- ingestion -----------------------------------------------------------------------


def load_supplement(results: Path) -> dict[str, Any]:
    path = results / STUDY_UNIT / SUPPLEMENT
    if not path.exists():
        return {"sources": [], "studies": {}, "records": {}, "benchmark_revisions": []}
    data = yaml.safe_load(path.read_text()) or {}
    for key in ("sources", "benchmark_revisions"):
        data[key] = data.get(key) or []
    for key in ("studies", "records"):
        data[key] = data.get(key) or {}
    return data


def ingest_record(
    sink: Sink, results: Path, unit: str, shas: dict[Path, str], supplement: dict
) -> None:
    files = list(shas)
    extra = supplement["records"].get(unit) or {}
    by_sha = {
        r["labels_sha256"]: r["name"]
        for r in supplement["benchmark_revisions"]
        if r.get("labels_sha256")
    }
    digests: set[str] = set()
    for path, sha in shas.items():
        rel = path.relative_to(results).as_posix()
        sink.rows["artifacts"].append(
            (
                None,
                unit,
                unit,
                rel,
                path.suffix.lstrip(".") or None,
                path.stat().st_size,
                sha,
            )
        )
        if path.suffix in (".md", ".txt"):
            text = path.read_text(errors="replace")
            for heading, body in (
                markdown_chunks(text) if path.suffix == ".md" else [("", text)]
            ):
                sink.text(unit, "document", rel, heading, body)
            if path.suffix == ".md":
                sink.decisions(unit, text, rel)
        elif path.suffix == ".html":
            title, body = html_text(path.read_text(errors="replace"))
            sink.text(unit, "document", rel, title, body)
        elif path.suffix == ".json":
            try:
                data = json.loads(path.read_text())
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            digests.update(
                v for v in walk_values(data, "labels_sha256") if isinstance(v, str)
            )
            if isinstance(data, dict):
                for keys, parse in FORMATS:
                    if all(k in data for k in keys) and (
                        keys != ("run_id", "sl") or isinstance(data["sl"], dict)
                    ):
                        parse(sink, unit, rel, data)
                        break
    benchmark = (
        extra.get("benchmark")
        or "; ".join(sorted(by_sha.get(d, f"labels {d[:12]}") for d in digests))
        or None
    )
    track = extra.get("track") or ("sl" if unit.startswith("sl_") else None)
    title = extra.get("title") or (
        None if unit == ROOT_UNIT else first_title(results, files)
    )
    sink.rows["experiments"].append(
        (
            unit,
            unit,
            "record",
            title,
            track,
            extra.get("date"),
            None,
            extra.get("status"),
            extra.get("outcome"),
            benchmark,
            f"results/{unit}/" if unit != ROOT_UNIT else "results/",
        )
    )
    source = f"{STUDY_UNIT}/{SUPPLEMENT}"
    for kind in (
        "decision",
        "rationale",
    ):  # a record's decision when no protocol section holds it
        if extra.get(kind):
            sink.rows["decisions"].append(
                (unit, unit, kind, str(extra[kind]), source, None)
            )
            sink.text(unit, f"decision:{kind}", source, kind, str(extra[kind]))
    if extra.get("outcome"):
        sink.text(unit, "outcome", source, title or unit, str(extra["outcome"]))


def ingest_studies(
    sink: Sink, results: Path, shas: dict[Path, str], supplement: dict
) -> None:
    unit = STUDY_UNIT
    records = {n for n in unit_names(results) if n not in (STUDY_UNIT, ROOT_UNIT)}
    for path, sha in shas.items():
        rel = path.relative_to(results).as_posix()
        sink.rows["artifacts"].append(
            (
                None,
                unit,
                unit,
                rel,
                path.suffix.lstrip(".") or None,
                path.stat().st_size,
                sha,
            )
        )
    sink.rows["experiments"].append(
        (
            unit,
            unit,
            "metadata",
            "Registry metadata and protocol snapshots",
            None,
            None,
            None,
            None,
            None,
            None,
            f"results/{unit}/",
        )
    )
    for source in supplement["sources"]:
        rel = f"{STUDY_UNIT}/{source['file']}"
        text = (results / rel).read_text()
        for study in protocol_sections(
            text, source["id"], int(source.get("first_section", 1))
        ):
            extra = supplement["studies"].get(study["id"]) or {}
            linked = sorted(
                set(re.findall(r"results/([A-Za-z0-9_\-]+)", study["text"])) & records
            )
            sink.rows["experiments"].append(
                (
                    unit,
                    study["id"],
                    "study",
                    study["title"],
                    source.get("track"),
                    study["date"],
                    study["section"],
                    extra.get("status"),
                    extra.get("outcome"),
                    extra.get("benchmark"),
                    f"{rel}#L{study['start']} ({source['path']} at {source['commit']})",
                )
            )
            for record in linked:
                sink.rows["links"].append((unit, study["id"], record))
            for heading, body in markdown_chunks(study["text"]):
                sink.text(study["id"], "study", rel, heading, body)
            sink.decisions(study["id"], study["text"], rel, study["start"] - 1)
            if extra.get("outcome"):
                sink.text(study["id"], "outcome", rel, study["title"], extra["outcome"])


def write_unit(conn: sqlite3.Connection, sink: Sink, digest: str) -> None:
    width = {
        "experiments": 11,
        "links": 3,
        "arms": 5,
        "runs": 6,
        "metrics": 12,
        "comparisons": 13,
        "decisions": 6,
        "artifacts": 7,
    }
    conn.executemany(
        "INSERT INTO artifacts VALUES (?,?,?,?,?,?,?)", sink.rows["artifacts"]
    )
    ids = dict(
        conn.execute("SELECT path, id FROM artifacts WHERE unit = ?", (sink.unit,))
    )
    for table in (
        "metrics",
        "comparisons",
    ):  # the source path becomes the artifact's id
        sink.rows[table] = [(*r[:-2], ids[r[-2]], r[-1]) for r in sink.rows[table]]
    for table in TABLES:
        if sink.rows[table] and table != "artifacts":
            conn.executemany(
                f"INSERT INTO {table} VALUES ({','.join('?' * width[table])})",
                sink.rows[table],
            )
    conn.executemany("INSERT INTO search VALUES (?,?,?,?,?,?)", sink.search)
    conn.execute("INSERT INTO units VALUES (?, ?)", (sink.unit, digest))


def delete_unit(conn: sqlite3.Connection, unit: str) -> None:
    for table in (
        "metrics",
        "comparisons",
    ):  # rows of a record only: the record is the unit
        conn.execute(f"DELETE FROM {table} WHERE experiment_id = ?", (unit,))
    for table in (*TABLES, "search", "units"):
        if table not in ("metrics", "comparisons"):
            conn.execute(f"DELETE FROM {table} WHERE unit = ?", (unit,))


def ingest_unit(
    conn: sqlite3.Connection, results: Path, unit: str, supplement: dict
) -> None:
    digest, shas = unit_digest(results, unit)
    sink = Sink(unit)
    if unit == STUDY_UNIT:
        ingest_studies(sink, results, shas, supplement)
    else:
        ingest_record(sink, results, unit, shas, supplement)
    write_unit(conn, sink, digest)


def supplement_digest(results: Path) -> str:
    path = results / STUDY_UNIT / SUPPLEMENT
    return sha256(path) if path.exists() else ""


def build(results: Path, db: Path | None = None) -> dict[str, Any]:
    """Build the registry from nothing into a new file, then put it in the place of the
    old one."""
    db = db or results / DB_NAME
    tmp = db.with_name(db.name + ".tmp")
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    try:
        conn.executescript(SCHEMA)
        supplement = load_supplement(results)
        names = unit_names(results)
        with conn:
            for unit in names:
                ingest_unit(conn, results, unit, supplement)
            conn.executemany(
                "INSERT INTO meta VALUES (?, ?)",
                [
                    ("schema_version", SCHEMA_VERSION),
                    ("builder_sha256", BUILDER_SHA256),
                    ("supplement_sha256", supplement_digest(results)),
                ],
            )
    finally:
        conn.close()
    os.replace(tmp, db)
    return {"action": "build", "db": str(db), "units": len(names), "rebuilt": names}


def healthy(db: Path) -> bool:
    if not db.exists():
        return False
    try:
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            ok = conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            meta = dict(conn.execute("SELECT key, value FROM meta"))
            return (
                ok
                and meta.get("schema_version") == SCHEMA_VERSION
                and meta.get("builder_sha256") == BUILDER_SHA256
            )
        finally:
            conn.close()
    except sqlite3.DatabaseError:
        return False


def update(results: Path, db: Path | None = None) -> dict[str, Any]:
    """Re-ingest the units whose files changed; rebuild when the file is missing,
    damaged or old."""
    db = db or results / DB_NAME
    if not healthy(db):
        out = build(results, db)
        out["action"] = "rebuild"
        out["reason"] = (
            "missing" if not db.exists() else "damaged, or built by other code"
        )
        return out
    supplement = load_supplement(results)
    conn = sqlite3.connect(db)
    try:
        stored = dict(conn.execute("SELECT unit, digest FROM units"))
        old_supplement = conn.execute(
            "SELECT value FROM meta WHERE key = 'supplement_sha256'"
        ).fetchone()[0]
        names = unit_names(results)
        new_supplement = supplement_digest(results)
        changed = [u for u in names if stored.get(u) != unit_digest(results, u)[0]]
        if (
            new_supplement != old_supplement
        ):  # a record's track or benchmark lives in the supplement
            changed = sorted(set(changed) | set(names))
        removed = sorted(set(stored) - set(names))
        with conn:
            for unit in removed + changed:
                delete_unit(conn, unit)
            for unit in changed:
                ingest_unit(conn, results, unit, supplement)
            conn.execute(
                "UPDATE meta SET value = ? WHERE key = 'supplement_sha256'",
                (new_supplement,),
            )
    finally:
        conn.close()
    return {
        "action": "update",
        "db": str(db),
        "units": len(names),
        "rebuilt": changed,
        "removed": removed,
    }


# --- verification --------------------------------------------------------------------


def content_digest(db: Path) -> str:
    """SHA-256 of every row of every table but ``meta``, in a fixed order."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        digest = hashlib.sha256()
        for table in (*TABLES, "units"):
            sql = SELECT_WITH_PATH.get(table, f"SELECT * FROM {table}")
            for row in sorted(conn.execute(sql), key=repr):
                digest.update(repr(row).encode())
        for row in sorted(
            conn.execute(
                "SELECT unit, experiment_id, kind, source, heading, body FROM search"
            ),
            key=repr,
        ):
            digest.update(repr(row).encode())
        return digest.hexdigest()
    finally:
        conn.close()


# rows without the artifact id, which depends on the order of ingestion
SELECT_WITH_PATH = {
    "artifacts": "SELECT unit, experiment_id, path, kind, bytes, sha256 FROM artifacts",
    "metrics": "SELECT m.experiment_id, arm, run_id, metric, population, stratum,"
    " aggregation, members, lines,"
    " value, a.path, json_path FROM metrics m JOIN artifacts a ON a.id = m.artifact",
    "comparisons": "SELECT c.experiment_id, arm, control, metric, population, stratum,"
    " lines, difference, ci_low,"
    " ci_high, seed_differences, a.path, json_path FROM comparisons c JOIN artifacts"
    " a ON a.id = c.artifact",
}


def follow(data: Any, path: list) -> Any:
    for key in path:
        data = data[key]
    return data


def same(a: Any, b: Any) -> bool:
    return (
        isinstance(a, float)
        and isinstance(b, float)
        and math.isnan(a)
        and math.isnan(b)
    ) or a == b


def verify(
    results: Path, db: Path | None = None, git_root: Path | None = None
) -> dict[str, Any]:
    """Check integrity, coverage, numerical fidelity, idempotency and the protocol
    snapshots."""
    db = db or results / DB_NAME
    report: dict[str, Any] = {"db": str(db), "healthy": healthy(db)}
    if not report["healthy"]:
        report["ok"] = False
        return report
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        names = unit_names(results)
        stored = dict(conn.execute("SELECT unit, digest FROM units"))
        report["stale_units"] = [
            u for u in names if stored.get(u) != unit_digest(results, u)[0]
        ]
        report["removed_units"] = sorted(set(stored) - set(names))
        paths = {r[0] for r in conn.execute("SELECT path FROM artifacts")}
        files = {
            p.relative_to(results).as_posix()
            for u in names
            for p in unit_files(results, u)
        }
        report["files"] = len(files)
        report["files_without_artifact"] = sorted(files - paths)
        mismatches, checked, cache = [], 0, {}
        for table, column in (("metrics", "value"), ("comparisons", "difference")):
            sql = (
                f"SELECT a.path, json_path, {column} FROM {table} t"
                " JOIN artifacts a ON a.id = t.artifact ORDER BY a.path"
            )
            for source, path, value in conn.execute(sql):
                if source not in cache:
                    cache.clear()  # one file at a time: some are large
                    cache[source] = json.loads((results / source).read_text())
                checked += 1
                if not same(float(follow(cache[source], json.loads(path))), value):
                    mismatches.append(
                        {"table": table, "source": source, "path": path, "value": value}
                    )
        report["values_checked"] = checked
        report["value_mismatches"] = mismatches[:20]
        report["value_mismatch_count"] = len(mismatches)
        report["counts"] = {
            t: conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in (*TABLES, "search")
        }
        report["incomplete"] = incomplete(conn)
    finally:
        conn.close()
    report["snapshots"] = check_snapshots(results, git_root)
    fresh = db.with_name(db.name + ".verify")
    try:
        build(results, fresh)
        report["content_digest"] = content_digest(db)
        report["rebuild_digest"] = content_digest(fresh)
    finally:
        fresh.unlink(missing_ok=True)
    report["idempotent"] = report["content_digest"] == report["rebuild_digest"]
    report["ok"] = bool(
        report["idempotent"]
        and not report["stale_units"]
        and not report["removed_units"]
        and not report["files_without_artifact"]
        and not mismatches
        and all(s["status"] != "differs" for s in report["snapshots"])
    )
    return report


def check_snapshots(results: Path, git_root: Path | None) -> list[dict[str, str]]:
    out = []
    for source in load_supplement(results)["sources"]:
        file = results / STUDY_UNIT / source["file"]
        entry = {"source": source["id"], "file": str(file.relative_to(results))}
        if git_root is None:
            entry["status"] = "no git"
        else:
            shown = subprocess.run(
                ["git", "show", f"{source['commit']}:{source['path']}"],
                cwd=git_root,
                capture_output=True,
                check=False,
            )
            if shown.returncode != 0:
                entry["status"] = (
                    "not in git"  # a commit this clone lacks: not a defect
                )
            else:
                entry["status"] = (
                    "same" if shown.stdout == file.read_bytes() else "differs"
                )
        out.append(entry)
    return out


def incomplete(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """Fields that the evidence does not give, by experiment: reported, never filled
    in."""
    gaps: dict[str, list[str]] = {}

    def ids(sql: str) -> list[str]:
        return [r[0] for r in conn.execute(sql)]

    gaps["records_without_title"] = ids(
        "SELECT id FROM experiments WHERE kind = 'record' AND title IS NULL AND id !="
        " '_root'"
    )
    gaps["records_without_track"] = ids(
        "SELECT id FROM experiments WHERE kind = 'record' AND track IS NULL AND id !="
        " '_root'"
    )
    gaps["sl_records_without_benchmark"] = ids(
        "SELECT id FROM experiments WHERE kind = 'record' AND track = 'sl' AND"
        " benchmark IS NULL"
    )
    gaps["records_without_structured_metrics"] = ids(
        "SELECT id FROM experiments e WHERE kind = 'record' AND id != '_root' AND NOT"
        " EXISTS (SELECT 1 FROM metrics m WHERE m.experiment_id = e.id)"
    )
    gaps["studies_without_date"] = ids(
        "SELECT id FROM experiments WHERE kind = 'study' AND date IS NULL"
    )
    gaps["studies_without_local_record"] = ids(
        "SELECT id FROM experiments e WHERE kind = 'study' AND id LIKE 'sl-%' AND NOT"
        " EXISTS (SELECT 1 FROM links l WHERE l.study = e.id)"
    )
    gaps["studies_without_decision_text"] = ids(
        "SELECT id FROM experiments e WHERE kind = 'study' AND id LIKE 'sl-%' AND NOT"
        " EXISTS (SELECT 1 FROM decisions d WHERE d.experiment_id = e.id)"
    )
    gaps["current_studies_without_status"] = ids(
        "SELECT id FROM experiments WHERE kind = 'study' AND id LIKE 'sl-%' AND"
        " status IS NULL"
    )
    return gaps
