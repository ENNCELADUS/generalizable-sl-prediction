"""Experiment registry command line: search, compare, inspect, update and rebuild.

    uv run python -m src.experiments.registry build            # rebuild from results/
    uv run python -m src.experiments.registry update           # re-ingest changed
    records
    uv run python -m src.experiments.registry verify           # coverage, fidelity,
    idempotency
    uv run python -m src.experiments.registry list --kind study --status closed
    uv run python -m src.experiments.registry search "soft target" --kind decision
    uv run python -m src.experiments.registry show sl-25       # or §25, sl_v2_losses
    uv run python -m src.experiments.registry compare sl_v2_losses --metric
    four_metric_mean
    uv run python -m src.experiments.registry metrics sl_v2_losses --arm hard_bce

Every command takes ``--json`` (one JSON document on stdout, for agents) and
``--results`` (default ``results``). Commands that read the registry run ``update``
first, so an answer always matches the files.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.experiments.registry.build import DB_NAME, build, update, verify

SET_ORDER = ("val", "test", "test_without_geneeffect", "train")


def connect(results: Path) -> sqlite3.Connection:
    update(results)
    conn = sqlite3.connect(f"file:{results / DB_NAME}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def rows(
    conn: sqlite3.Connection, sql: str, args: Sequence[Any] = ()
) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute(sql, args)]


def resolve(conn: sqlite3.Connection, ident: str) -> str:
    """An experiment id from an id, a results/ path or a protocol section (``§25``,
    ``25``)."""
    ident = ident.strip().removeprefix("results/").rstrip("/")
    if conn.execute("SELECT 1 FROM experiments WHERE id = ?", (ident,)).fetchone():
        return ident
    number = ident.lstrip("§")
    if (
        re.fullmatch(r"\d+(\.\d+)?", number)
        and conn.execute(
            "SELECT 1 FROM experiments WHERE id = ?", (f"sl-{number}",)
        ).fetchone()
    ):
        return f"sl-{number}"
    raise SystemExit(f"no experiment {ident!r}; see `list`")


def cmd_list(conn, args) -> list[dict[str, Any]]:
    where, params = [], []
    for column in ("kind", "status", "track"):
        if getattr(args, column):
            where.append(f"{column} = ?")
            params.append(getattr(args, column))
    sql = "SELECT id, kind, date, status, track, benchmark, title FROM experiments"
    sql += (" WHERE " + " AND ".join(where)) if where else ""
    return rows(conn, sql + " ORDER BY kind, id", params)


def cmd_search(conn, args) -> list[dict[str, Any]]:
    sql = (
        "SELECT experiment_id, kind, source, heading, snippet(search, 5, '[', ']', '"
        " … ', 24) AS snippet"
        " FROM search WHERE search MATCH ?"
    )
    params: list[Any] = []
    if args.kind:
        sql += " AND kind LIKE ?"
        params.append(args.kind + "%")
    if args.experiment:
        sql += " AND experiment_id = ?"
        params.append(resolve(conn, args.experiment))
    sql += " ORDER BY rank LIMIT ?"
    try:
        return rows(conn, sql, [args.query, *params, args.limit])
    except sqlite3.OperationalError:  # not FTS5 syntax: search the words as plain terms
        quoted = " ".join('"' + w.replace('"', "") + '"' for w in args.query.split())
        return rows(conn, sql, [quoted, *params, args.limit])


def cmd_show(conn, args) -> dict[str, Any]:
    ident = resolve(conn, args.experiment)
    out = rows(conn, "SELECT * FROM experiments WHERE id = ?", (ident,))[0]
    out.pop("unit")
    out["records"] = [
        r["record"]
        for r in rows(conn, "SELECT record FROM links WHERE study = ?", (ident,))
    ]
    out["studies"] = [
        r["study"]
        for r in rows(conn, "SELECT study FROM links WHERE record = ?", (ident,))
    ]
    out["arms"] = rows(
        conn,
        "SELECT a.name, a.params, (SELECT count(*) FROM runs r WHERE r.experiment_id"
        " = a.experiment_id"
        " AND r.arm = a.name) AS runs FROM arms a WHERE experiment_id = ? ORDER BY"
        " name",
        (ident,),
    )
    out["headline"] = headline(conn, ident)
    out["decisions"] = rows(
        conn,
        "SELECT kind, text, source, line FROM decisions WHERE experiment_id = ? ORDER"
        " BY source, line",
        (ident,),
    )
    out["artifacts"] = rows(
        conn,
        "SELECT count(*) AS files, sum(bytes) AS bytes FROM artifacts WHERE"
        " experiment_id = ?",
        (ident,),
    )[0]
    out["counts"] = {
        t: conn.execute(
            f"SELECT count(*) FROM {t} WHERE experiment_id = ?", (ident,)
        ).fetchone()[0]
        for t in ("metrics", "comparisons", "runs")
    }
    return out


def headline(conn: sqlite3.Connection, ident: str) -> list[dict[str, Any]]:
    """The mean of the four metrics of each arm over seeds (a study: of its records)."""
    linked = [
        r["record"]
        for r in rows(conn, "SELECT record FROM links WHERE study = ?", (ident,))
    ]
    idents = linked or [ident]
    found = rows(
        conn,
        "SELECT experiment_id, arm, aggregation, members, population, value"
        f" FROM metrics WHERE experiment_id IN ({','.join('?' * len(idents))})"
        " AND metric = 'four_metric_mean' AND aggregation = 'seed_mean'"
        " AND stratum IS NULL",
        idents,
    )
    return pivot(found)


def pivot(found: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table: dict[tuple, dict[str, Any]] = {}
    for r in found:
        key = (
            r.get("experiment_id"),
            r["arm"],
            r.get("run_id"),
            r["aggregation"],
            r.get("members"),
        )
        entry = table.setdefault(
            key,
            {
                "experiment_id": r.get("experiment_id"),
                "arm": r["arm"],
                "run_id": r.get("run_id"),
                "aggregation": r["aggregation"],
                "members": r.get("members"),
            },
        )
        entry[r["population"]] = r["value"]
    return list(table.values())


def cmd_compare(conn, args) -> dict[str, Any]:
    idents = []
    for ident in map(
        lambda e: resolve(conn, e), args.experiment
    ):  # a study compares its records
        linked = [
            r["record"]
            for r in rows(conn, "SELECT record FROM links WHERE study = ?", (ident,))
        ]
        idents += linked or [ident]
    marks = ",".join("?" * len(idents))
    where = f"experiment_id IN ({marks}) AND metric = ? AND aggregation = ?"
    params: list[Any] = [*idents, args.metric, args.aggregation]
    where += " AND stratum = ?" if args.stratum else " AND stratum IS NULL"
    params += [args.stratum] if args.stratum else []
    found = rows(
        conn,
        "SELECT experiment_id, arm, run_id, aggregation, members, population, value"
        f" FROM metrics WHERE {where}",
        params,
    )
    table = pivot(found)
    contrasts = rows(
        conn,
        "SELECT experiment_id, arm, control, population, difference, ci_low,"
        " ci_high, lines, seed_differences"
        f" FROM comparisons WHERE experiment_id IN ({marks}) AND metric = ?"
        + (" AND stratum = ?" if args.stratum else " AND stratum IS NULL")
        + " ORDER BY experiment_id, arm, control, population",
        [*idents, args.metric, *([args.stratum] if args.stratum else [])],
    )
    return {
        "metric": args.metric,
        "aggregation": args.aggregation,
        "rows": table,
        "comparisons": contrasts,
    }


def cmd_metrics(conn, args) -> list[dict[str, Any]]:
    where, params = ["experiment_id = ?"], [resolve(conn, args.experiment)]
    for column in ("arm", "metric", "population", "aggregation", "stratum", "run_id"):
        if getattr(args, column):
            where.append(f"{column} = ?")
            params.append(getattr(args, column))
    return rows(
        conn,
        "SELECT arm, run_id, metric, population, stratum, aggregation, members,"
        " lines, value,"
        " a.path AS source, json_path FROM metrics m JOIN artifacts a ON a.id ="
        " m.artifact"
        f" WHERE m.{' AND '.join(where)} ORDER BY arm, run_id, metric, population"
        " LIMIT ?",
        [*params, args.limit],
    )


def text_table(
    items: list[dict[str, Any]], columns: Sequence[str] | None = None
) -> str:
    if not items:
        return "(none)"
    columns = list(columns or items[0])

    def cell(v: Any) -> str:
        if isinstance(v, float):
            return f"{v:.4f}"
        s = "" if v is None else str(v).replace("\n", " ")
        return s if len(s) <= 90 else s[:87] + "..."

    body = [[cell(i.get(c)) for c in columns] for i in items]
    widths = [max(len(c), *(len(r[k]) for r in body)) for k, c in enumerate(columns)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(columns, widths))]
    lines += ["  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in body]
    return "\n".join(lines)


def render(command: str, out: Any) -> str:
    if command == "compare":
        sets = [s for s in SET_ORDER if any(s in r for r in out["rows"])]
        head = text_table(
            out["rows"], ["experiment_id", "arm", "run_id", "members", *sets]
        )
        contrasts = text_table(out["comparisons"])
        title = f"{out['metric']} ({out['aggregation']})"
        return f"{title}\n{head}\n\ncomparisons\n{contrasts}"
    if command == "show":
        parts = [
            f"{k}: {out[k]}"
            for k in (
                "id",
                "kind",
                "title",
                "date",
                "section",
                "status",
                "outcome",
                "track",
                "benchmark",
                "source",
                "records",
                "studies",
                "counts",
                "artifacts",
            )
        ]
        sets = [s for s in SET_ORDER if any(s in r for r in out["headline"])]
        parts += [
            "",
            "four_metric_mean, mean over seeds",
            text_table(out["headline"], ["experiment_id", "arm", "members", *sets]),
        ]
        parts += ["", "arms", text_table(out["arms"])] if out["arms"] else []
        parts += ["", "decisions"] + [
            f"- [{d['kind']}] {d['source']}:{d['line']}\n  {d['text']}"
            for d in out["decisions"]
        ]
        return "\n".join(parts)
    if isinstance(out, list):
        return text_table(out)
    return json.dumps(out, indent=2, default=str)


def main(argv: Sequence[str] | None = None) -> int:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--results", type=Path, default=Path("results"))
    common.add_argument(
        "--json", action="store_true", help="one JSON document on stdout"
    )
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser
    sub.add_parser = lambda name, **kw: add(
        name, parents=[common], **kw
    )  # every command takes the common options
    sub.add_parser("build", help="rebuild the registry from nothing")
    sub.add_parser("update", help="re-ingest the records whose files changed")
    sub.add_parser(
        "verify", help="integrity, coverage, fidelity, idempotency, snapshots"
    )
    p = sub.add_parser("list", help="experiments: records and protocol studies")
    p.add_argument("--kind", choices=("record", "study", "metadata"))
    p.add_argument("--status")
    p.add_argument("--track")
    p = sub.add_parser(
        "search", help="full-text search of conclusions, decisions and records"
    )
    p.add_argument("query", help="FTS5 query, e.g. 'soft NEAR target' or plain words")
    p.add_argument(
        "--kind", help="document, study, outcome or decision (decision:reading, ...)"
    )
    p.add_argument("--experiment")
    p.add_argument("--limit", type=int, default=20)
    p = sub.add_parser(
        "show", help="one experiment: metadata, arms, headline, decisions"
    )
    p.add_argument("experiment", help="id, results/ path or protocol section (§25)")
    p = sub.add_parser(
        "compare", help="one metric of the arms of one or more experiments"
    )
    p.add_argument("experiment", nargs="+")
    p.add_argument("--metric", default="four_metric_mean")
    p.add_argument(
        "--aggregation",
        default="seed_mean",
        choices=("seed_mean", "run", "harness", "ensemble"),
    )
    p.add_argument("--stratum", help="a harness group, e.g. all or new_pair")
    p = sub.add_parser(
        "metrics", help="metric rows of one experiment, with their source"
    )
    p.add_argument("experiment")
    for name in ("arm", "metric", "population", "aggregation", "stratum", "run-id"):
        p.add_argument(f"--{name}")
    p.add_argument("--limit", type=int, default=500)
    args = parser.parse_args(argv)
    results = args.results
    if not results.is_dir():
        raise SystemExit(f"{results} is not a directory")
    if args.command == "build":
        out: Any = build(results)
    elif args.command == "update":
        out = update(results)
    elif args.command == "verify":
        update(results)
        git_root = Path(__file__).resolve().parents[3]
        out = verify(
            results, git_root=git_root if (git_root / ".git").exists() else None
        )
    else:
        conn = connect(results)
        try:
            out = globals()[f"cmd_{args.command}"](conn, args)
        finally:
            conn.close()
    print(
        json.dumps(out, indent=2, default=str)
        if args.json
        else render(args.command, out)
    )
    return 0 if not (args.command == "verify" and not out["ok"]) else 1


if __name__ == "__main__":
    sys.exit(main())
