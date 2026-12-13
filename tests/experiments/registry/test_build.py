import json
import shutil
import sqlite3

import pytest

from src.experiments.registry import __main__ as cli
from src.experiments.registry.build import (
    DB_NAME,
    build,
    content_digest,
    update,
    verify,
)

SHA = "ab" * 32
SUPPLEMENT = f"""
sources:
  - {{id: sl, file: sources/protocol.md, commit: abc, path: docs/p.md, track: sl,
    first_section: 5}}
benchmark_revisions:
  - {{name: "v2, rebuilt", labels_sha256: {SHA}}}
studies:
  sl-5: {{status: closed, outcome: "No arm above the base"}}
records:
  exp_a: {{benchmark: "v2, before the rebuild"}}
  exp_b: {{date: "2026-12-13", status: no-gain, decision: "Keep the base; the arm is
    equal to it."}}
"""
PROTOCOL = """# Protocol

## 1. Rules

Living text.

## 5. A study (2026-12-01)

**Decision (the user, 2026-12-02).** The route is
closed. Record `results/exp_a/`.

### 5.1 A part

- **Reading.** (1) The soft target ties the base.
  (2) Nothing else.
- **Not a label.** Text.
"""


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data))


@pytest.fixture
def results(tmp_path):
    root = tmp_path / "results"
    write(root / "_registry/studies.yaml", SUPPLEMENT)
    write(root / "_registry/sources/protocol.md", PROTOCOL)
    write(
        root / "exp_a/results.md",
        "# Experiment A\n\n**Reading.** The soft target ties the base.\n",
    )
    write(
        root / "exp_a/runs/seed0/metrics.json",
        {
            "run_id": "arm_x_seed0_tag",
            "sl": {
                "val": {"lines": 17, "auroc": 0.8125, "auprc_corrected": 0.3},
                "test": {"lines": 16, "auroc": 0.75},
            },
            "stage_one": {"test": {"lines": 11, "line_spearman": 0.02}},
        },
    )
    write(
        root / "exp_a/late_fusion/metrics.json",
        {
            "run_id": "lf",
            "members": {"Base": 3, "Base + Base": 3},
            "sets": {
                "val": {
                    "Base": {"lines": 17, "four_metric_mean": 0.55},
                    "Base + Base": {"lines": 17, "four_metric_mean": 0.56},
                }
            },
            "differences": [
                {
                    "row": "Base + Base",
                    "control": "Base",
                    "val": {"difference": 0.01, "interval": [0.0, 0.02]},
                }
            ],
            "agreement": {"val": {"Base + Base": 0.7}},
        },
    )
    write(
        root / "exp_b/harness/metrics.json",
        {
            "run_id": "h",
            "rows": {},
            "summary": [
                {
                    "split": "test",
                    "group": "all",
                    "stratum": "all",
                    "scorer": "m_s0",
                    "lines": 16,
                    "positives": 9,
                    "auroc": 0.7,
                    "minus_pair_identity": -0.1,
                    "interval": [-0.2, 0.0],
                }
            ],
            "paired_differences": [
                {
                    "split": "test",
                    "metric": "four_metric_mean",
                    "group": "new_pair",
                    "scorer": "m_s0",
                    "control": "c",
                    "lines": 9,
                    "difference": -0.004,
                    "interval": [-0.01, 0.002],
                }
            ],
        },
    )
    write(root / "exp_b/benchmark.json", {"labels_sha256": SHA})
    write(root / "notes.csv", "a,b\n1,2\n")
    return root


def one(db, sql, args=()):
    conn = sqlite3.connect(db)
    try:
        with conn:
            return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def test_build_reads_every_format_and_the_protocol(results):
    build(results)
    db = results / DB_NAME
    kinds = dict(one(db, "SELECT id, kind FROM experiments"))
    assert kinds == {
        "exp_a": "record",
        "exp_b": "record",
        "_root": "record",
        "_registry": "metadata",
        "sl-5": "study",
        "sl-5.1": "study",
    }
    assert one(
        db,
        "SELECT value, members, lines FROM metrics WHERE metric = 'auroc' AND"
        " population = 'val'",
    ) == [(0.8125, 1, 17)]
    assert one(db, "SELECT arm, seed FROM runs WHERE run_id = 'arm_x_seed0_tag'") == [
        ("arm_x", 0)
    ]
    assert one(
        db,
        "SELECT aggregation FROM metrics WHERE arm = 'Base + Base' AND metric ="
        " 'four_metric_mean'",
    ) == [("ensemble",)]
    assert one(
        db, "SELECT count(*) FROM metrics WHERE metric = 'minus_pair_identity'"
    ) == [(0,)]
    assert one(
        db,
        "SELECT stratum, difference, ci_low FROM comparisons WHERE experiment_id ="
        " 'exp_b'",
    ) == [("new_pair", -0.004, -0.01)]
    assert (
        dict(one(db, "SELECT id, benchmark FROM experiments WHERE kind = 'record'"))[
            "exp_b"
        ]
        == "v2, rebuilt"
    )
    assert one(db, "SELECT benchmark FROM experiments WHERE id = 'exp_a'") == [
        ("v2, before the rebuild",)
    ]
    assert one(db, "SELECT status, date FROM experiments WHERE id = 'sl-5'") == [
        ("closed", "2026-12-01")
    ]
    assert one(db, "SELECT date FROM experiments WHERE id = 'sl-5.1'") == [
        ("2026-12-01",)
    ]
    assert one(db, "SELECT record FROM links WHERE study = 'sl-5'") == [("exp_a",)]
    decisions = one(
        db, "SELECT experiment_id, kind, text FROM decisions ORDER BY experiment_id"
    )
    assert [(e, k) for e, k, _ in decisions] == [
        ("exp_a", "reading"),
        ("exp_b", "decision"),
        ("sl-5", "decision"),
        ("sl-5.1", "reading"),
    ]
    assert one(db, "SELECT date, status FROM experiments WHERE id = 'exp_b'") == [
        ("2026-12-13", "no-gain")
    ]
    assert decisions[2][2].endswith(
        "closed. Record `results/exp_a/`."
    )  # a paragraph keeps its wrapped lines
    assert (
        "(2) Nothing else." in decisions[3][2] and "Not a label" not in decisions[3][2]
    )


def test_verify_checks_fidelity_and_idempotency(results):
    build(results)
    report = verify(results)
    assert report["ok"], report
    assert (
        report["values_checked"] == 11 and report["idempotent"]
    )  # 9 metrics, 2 comparisons
    assert report["snapshots"][0]["status"] == "no git"
    one(
        results / DB_NAME,
        "UPDATE metrics SET value = value + 1 WHERE metric = 'auroc' AND population ="
        " 'val'",
    )
    report = verify(results)
    assert not report["ok"] and report["value_mismatch_count"] == 1


def test_update_replaces_only_changed_units_and_matches_a_rebuild(results):
    build(results)
    assert update(results)["rebuilt"] == []
    write(results / "exp_a/results.md", "# Experiment A\n\n**Decision.** Adopted.\n")
    shutil.rmtree(results / "exp_b")
    out = update(results)
    assert (
        out["action"] == "update"
        and out["rebuilt"] == ["exp_a"]
        and out["removed"] == ["exp_b"]
    )
    db = results / DB_NAME
    assert one(db, "SELECT kind FROM decisions WHERE experiment_id = 'exp_a'") == [
        ("decision",)
    ]
    fresh = results.parent / "fresh.sqlite"
    build(results, fresh)
    assert content_digest(db) == content_digest(fresh)


def test_update_rebuilds_a_damaged_file(results):
    build(results)
    digest = content_digest(results / DB_NAME)
    (results / DB_NAME).write_bytes(b"not a database" * 100)
    out = update(results)
    assert out["action"] == "rebuild"
    assert content_digest(results / DB_NAME) == digest
    assert verify(results)["ok"]


def test_cli_answers_in_json(results, capsys):
    def run(*argv):
        assert cli.main([*argv, "--results", str(results), "--json"]) == 0
        return json.loads(capsys.readouterr().out)

    hits = run("search", "soft target", "--kind", "decision")
    assert {h["experiment_id"] for h in hits} == {"exp_a", "sl-5.1"}
    shown = run("show", "§5")
    assert shown["records"] == ["exp_a"] and shown["status"] == "closed"
    compared = run("compare", "sl-5")  # a study compares the arms of its records
    assert compared["rows"][0]["arm"] == "Base" and compared["rows"][0]["val"] == 0.55
    assert compared["comparisons"][0]["difference"] == 0.01
    assert (
        run("metrics", "exp_a", "--metric", "stage_one.line_spearman")[0]["value"]
        == 0.02
    )
    assert {e["id"] for e in run("list", "--kind", "study")} == {"sl-5", "sl-5.1"}
    assert run("search", "ties (base")  # not FTS5 syntax: searched as plain words
    assert run("verify")["ok"]
