"""The SL loss comparison on benchmark v2 (src/experiments/sl/loss_search.py): the
configs of the five arms, the benchmark checks, and a whole study on the fixed split
with a fake run in the place of ``sl-embedding``: presets, adaptive trials, the
three-seed value, the run accounting, a restart, the test scoring of the chosen runs
and the report."""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import optuna
import pytest
import yaml

from src.experiments.sl import loss_search
from src.experiments.sl.benchmark_baselines import METRICS
from src.experiments.sl.embedding import load_config

CONFIG = Path("configs/sl/v2_losses.yaml")
VAL = [f"v{i:02d}" for i in range(17)]
TEST = [f"x{i:02d}" for i in range(16)]
WITHOUT_GENEEFFECT = TEST[:5]


def setup(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    search, base = loss_search.load_search(CONFIG)
    base = base | {"output_root": str(tmp_path / "outputs")}
    root = tmp_path / "study"
    root.mkdir()
    record = {"labels": base["labels"], "labels_sha256": "0" * 64,
              "split": base["split"], "rows": 9, "screens": 5, "lines": 4,
              "checks": {}}  # fmt: skip
    (root / "benchmark.json").write_text(json.dumps(record))
    return search, base, root


def differences(a: Any, b: Any, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in a.keys() | b.keys()
                for d in differences(a.get(k), b.get(k), f"{path}.{k}")]  # fmt: skip
    return [] if a == b else [path]


def test_the_arms_change_the_objective_alone():
    search, base = loss_search.load_search(CONFIG)
    assert base["stage_two"]["soft_target"] is not None
    knots = base["stage_two"]["soft_target"]["not_called"]
    allowed = (".stage_two.soft_target", ".stage_two.score_loss")
    for arm in (*loss_search.CONTROLS, *loss_search.STUDIES):
        value = None if arm in loss_search.CONTROLS else 1.0
        config = loss_search.arm_config(base, arm, value, search)
        assert all(d.startswith(allowed) for d in differences(base, config)), arm
    assert loss_search.arm_config(base, "full_soft_target") == base
    assert loss_search.arm_config(base, "hard_bce")["stage_two"]["soft_target"] is None
    asym = loss_search.arm_config(base, "asymmetric_soft_target", 1.5, search)
    target = asym["stage_two"]["soft_target"]
    assert target["called"] == [[0.0, 1.0]]
    assert target["not_called"] == [[q, 1.5 * t] for q, t in knots]
    weighted = loss_search.arm_config(base, "confidence_weighted_bce", 0.5, search)
    assert weighted["stage_two"]["score_loss"] == {
        "form": "weighted", "scale": 0.5, "not_called": knots
    }  # fmt: skip
    ordinal = loss_search.arm_config(base, "ordinal_bce", 0.03, search)
    assert ordinal["stage_two"]["score_loss"] == {
        "form": "ordinal", "weight": 0.03, "gap": 0.5
    }  # fmt: skip
    assert ordinal["stage_two"]["soft_target"] is None


def test_the_base_is_trial_39_at_its_full_precision():
    base = load_config(Path("configs/sl/v2_losses_base.yaml"))
    assert base["labels"] == "data/sl_studies/benchmark_v2/labels.parquet"
    assert base["split"] == "configs/benchmarks/cell_line_sl_split.json"
    assert base["stage_two"]["learning_rate"] == 0.0006057849511800423
    assert base["stage_two"]["backbone_learning_rate"] == 4.5484432139490804e-05
    assert base["stage_one"]["learning_rate"] == 0.0008607761856093367
    assert base["encoder"]["train"] == "lora" and base["encoder"]["rank"] == 8
    assert base["model"]["width"] == 256 and base["model"]["head"] == "decoupled"
    assert base["cells"]["subgroups"]["hidden"] == 1024
    assert base["stage_two"]["row_draw"] == "distinct_root"
    assert base["stage_two"]["geneeffect_weights"] == [1.0]


def test_the_default_is_the_base_with_the_chosen_evidence_weight():
    """The default (SL protocol §26) is the config of the chosen trial of the
    confidence-weighted study: the base with that objective and nothing else."""
    base = load_config(Path("configs/sl/v2_losses_base.yaml"))
    default = load_config(Path("configs/sl/default_evidence_weighted_bce.yaml"))
    chosen = loss_search.arm_config(base, "confidence_weighted_bce", 1.9593532842199926)
    assert default == chosen


def test_a_preset_outside_its_range_is_refused(tmp_path):
    text = CONFIG.read_text().replace("presets: [0.10, 0.03, 0.30]", "presets: [0.9]")
    path = tmp_path / "v2_losses.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="outside the range"):
        loss_search.load_search(path)


def labels() -> pd.DataFrame:
    rows = []

    def add(study, line, label, score, n=1):
        rows.extend(
            {"study_id": study, "list_id": f"{study}:{line}", "model_id": line,
             "label": label, "score": score}
            for _ in range(n)
        )  # fmt: skip

    add("Hayward2026", "ACH-001357", 1, -3.0)
    add("Hayward2026", "CVCL_4388", 0, 1.0)
    add("SchootUiterkamp2026", "CVCL_4388", 1, np.nan, 2)
    add("Maric2025", "SL-eHAP", 1, 2.0, 2)
    add("Other", "t0", 0, 0.5, 3)
    return pd.DataFrame(rows)


SPLIT = {"train": ["CVCL_4388", "SL-eHAP", "t0"], "val": ["ACH-001357"], "test": ["x"]}
EXPECTED = {"rows": 9, "screens": 5, "lines": 4, "val_lines": 1, "test_lines": 1}


def test_the_benchmark_record_checks_the_rebuild():
    record = loss_search.benchmark_record(labels(), SPLIT, EXPECTED)
    assert all(record["checks"].values())
    assert record["by_side"]["val"] == {"rows": 1, "screens": 1, "lines": 1, "sl": 1}
    with pytest.raises(ValueError, match="rows"):
        loss_search.benchmark_record(labels(), SPLIT, EXPECTED | {"rows": 8})
    scored = labels()
    scored.loc[scored["study_id"] == "SchootUiterkamp2026", "score"] = 1.0
    with pytest.raises(ValueError, match="trip13"):
        loss_search.benchmark_record(scored, SPLIT, EXPECTED)
    moved = SPLIT | {"val": [], "train": [*SPLIT["train"], "ACH-001357"]}
    with pytest.raises(ValueError, match="mcf10a"):
        loss_search.benchmark_record(labels(), moved, EXPECTED | {"val_lines": 0})


def value_of(config: dict[str, Any]) -> float:
    """The fake validation level of an arm's setting: highest near 1.2 (scale) or
    0.05 (weight)."""
    two = config["stage_two"]
    score = two["score_loss"]
    if score is not None and score["form"] == "ordinal":
        return 0.55 - 0.1 * (np.log10(score["weight"]) - np.log10(0.05)) ** 2
    if score is not None:
        return 0.55 - 0.05 * (score["scale"] - 1.2) ** 2
    if two["soft_target"] is None:
        return 0.53
    return 0.54


class Fake:
    """A finished process."""

    def __init__(self, code: int) -> None:
        self.returncode = code

    def poll(self) -> int:
        return self.returncode


class Handle:
    def close(self) -> None:
        pass


def phase(name: str, ordinal: bool, digest: str) -> dict[str, Any]:
    totals = {"visits": 10, "rows": 1000, "called": 500, "loss": 0.5}
    if ordinal:
        totals |= {"comparisons": 300, "used_called": 200, "used_not_called": 250,
                   "empty_visits": 1, "bce": 0.5, "ordinal": 0.3}  # fmt: skip
    return {"phase": name, "steps": 400, "first_draw": digest,
            "lines": {loss_search.HAP1: totals, "t0": totals}}  # fmt: skip


def write_run(job: loss_search.Job) -> None:
    """The outputs of a validation-only run, or of its test scoring."""
    config = yaml.safe_load(job.config.read_text())
    seed = int(config["seed"])
    level = value_of(config) + 0.002 * seed
    rng = np.random.default_rng(abs(hash(job.run_id)) % 2**32)

    def line_rows(lines, split, shift=0.0):
        return [
            {"model_id": m, "split": split}
            | {k: level + shift + 0.01 * rng.normal() for k in METRICS}
            for m in lines
        ]

    job.run_dir.mkdir(parents=True, exist_ok=True)
    if job.mode == "test":
        test = {
            "run_id": job.run_id,
            "sl_lines": line_rows(VAL, "val") + line_rows(TEST, "test", -0.02),
            "test_without_geneeffect": WITHOUT_GENEEFFECT,
            "stage_one": {"test": {"lines": 11, "spearman": 0.3 + 0.01 * seed}},
            "reproduced": dict.fromkeys(METRICS, 0.0),
            "provenance": {"git_revision": "abc", "split_sha256": "def"},
        }
        (job.run_dir / "test_metrics.json").write_text(json.dumps(test))
        return
    ordinal = (config["stage_two"]["score_loss"] or {}).get("form") == "ordinal"
    coverage = [
        {"study_id": "S", "model_id": loss_search.HAP1, "label": c, "rows": 10,
         "scored": 8, "mean_target": 0.5 * c, "mean_weight": 1.0}
        for c in (0, 1)
    ]  # fmt: skip
    metrics = {
        "run_id": job.run_id,
        "validation_only": True,
        "counts": {"rows": {"train": 100, "val": 50, "test": 40}, "training_rows": 90},
        "provenance": {"git_revision": "abc", "split_sha256": "def"},
        "sl_lines": line_rows(VAL, "val"),
        "phases": [
            phase("frozen", ordinal, f"draw{seed}"),
            phase("trained further", ordinal, "x"),
        ],  # fmt: skip
        "chosen_phase": 1,
        "score_values": {"by_study": coverage, "by_line": coverage},
        "resources": {"seconds": 3600.0, "peak_memory_gib": 40.0},
    }
    (job.run_dir / "scores").mkdir(exist_ok=True)
    screen = pd.DataFrame(
        {"split": "val", "design": "combinatorial", "condition": "genetic",
         "study_id": "S", "list_id": [f"S:{m}" for m in VAL for _ in range(20)],
         "model_id": [m for m in VAL for _ in range(20)], "gene_a": "a", "gene_b": "b",
         "label": [int(i < 5) for _ in VAL for i in range(20)],
         "score": rng.normal(size=20 * len(VAL)),
         "logit": rng.normal(size=20 * len(VAL))}
    )  # fmt: skip
    screen.to_parquet(job.run_dir / "scores" / loss_search.VALIDATION_ROWS)
    (job.run_dir / "metrics.json").write_text(json.dumps(metrics))


class Launcher:
    """``work``'s ``start``: the fake run at once; ``fail`` jobs exit 1 once;
    ``stop_after`` launches raise (a worker that stops)."""

    def __init__(self, root: Path, fail=(), stop_after: int | None = None) -> None:
        self.root, self.fail, self.stop_after = root, set(fail), stop_after
        self.launches: list[str] = []

    def __call__(self, job, gpu, root):
        if self.stop_after is not None and len(self.launches) >= self.stop_after:
            raise KeyboardInterrupt
        self.launches.append(job.key)
        if job.key in self.fail:
            self.fail.discard(job.key)
            return Fake(1), Handle()
        if job.mode == "train" and "_trial" in job.run_id:
            # a trial runs after every trial before it of its study was told, or
            # with the presets
            study = next(s for s in loss_search.STUDIES if f"_{s}_trial" in job.run_id)
            number = int(job.run_id.split("_trial")[1][:2])
            told = {int(p.stem[5:]) for p in (root / "trials" / study).glob("*.json")}
            assert number < 3 or set(range(number)) <= told, job.key
        write_run(job)
        return Fake(0), Handle()


def test_a_whole_study_runs_each_job_once_and_writes_the_report(tmp_path):
    search, base, root = setup(tmp_path)
    launcher = Launcher(root, fail={f"{root.name}_hard_bce_seed1.train"})
    left = loss_search.work(root, search, base, ["0", "1", "2", "3"], 0, launcher)
    assert left == 0
    count = Counter(launcher.launches)
    # 6 control runs and 3 x 10 x 3 trial runs, then 15 test scorings; the failed
    # run alone ran twice
    trains = [k for k in count if k.endswith(".train")]
    tests = [k for k in count if k.endswith(".test")]
    assert len(trains) == 96 and len(tests) == 15
    assert count.most_common(1)[0] == (f"{root.name}_hard_bce_seed1.train", 2)
    assert sum(count.values()) == 96 + 15 + 1
    # every test scoring comes after the last validation run
    first_test = min(i for i, k in enumerate(launcher.launches) if k.endswith(".test"))
    assert all(k.endswith(".train") for k in launcher.launches[:first_test])
    storage = loss_search.storage(root)
    for name in loss_search.STUDIES:
        study = loss_search.optuna.load_study(study_name=name, storage=storage)
        done = loss_search.complete(study)
        assert len(study.trials) == len(done) == 10
        presets = search["studies"][name]["presets"]
        parameter = loss_search.PARAMETER[name]
        assert [t.params[parameter] for t in done[:3]] == presets
        # seven adaptive values in the range, none a preset again
        adaptive = [t.params[parameter] for t in done[3:]]
        spec = search["studies"][name]
        assert all(spec["low"] <= v <= spec["high"] for v in adaptive)
        assert len(set(adaptive) - set(presets)) == 7
        # the value is the three-seed mean over the 17 lines
        record = json.loads((root / "trials" / name / "trial00.json").read_text())
        assert len(record["lines"]) == 17 and len(record["seeds"]) == 3
        assert record["value"] == pytest.approx(np.mean(list(record["lines"].values())))
        assert record["value"] == pytest.approx(np.mean(record["seeds"]))
    selected = json.loads((root / "selected.json").read_text())
    for name, chosen in selected.items():
        study = loss_search.optuna.load_study(study_name=name, storage=storage)
        assert chosen["value"] == max(t.value for t in study.trials)
    # every run reads the fixed split and the base's labels; no fold is written
    for path in (root / "configs").glob("*.yaml"):
        config = yaml.safe_load(path.read_text())
        assert config["split"] == base["split"] and config["labels"] == base["labels"]
    assert not list(root.glob("fold*"))
    report = (root / "report" / "results.md").read_text()
    for arm in loss_search.NAMES.values():
        assert arm in report
    tables = json.loads((root / "report" / "tables.json").read_text())
    assert len(tables["contrasts"]) == len(loss_search.CONTRASTS) * 3
    assert tables["diagnostics"]["same_first_draw"] is True
    assert tables["arms"]["full_soft_target"]["four"]["val"] == pytest.approx(
        0.54 + 0.002, abs=0.01
    )
    assert (root / "search" / "ordinal_bce.md").is_file()
    # a new worker on a finished study has nothing to run
    again = Launcher(root)
    assert loss_search.work(root, search, base, ["0"], 0, again) == 0
    assert again.launches == []


def test_a_stopped_worker_is_resumed_without_running_a_run_twice(tmp_path, monkeypatch):
    search, base, root = setup(tmp_path)
    first = Launcher(root, stop_after=40)
    with pytest.raises(KeyboardInterrupt):
        loss_search.work(root, search, base, ["0", "1", "2", "3"], 0, first)
    # the stopped worker's claims are free once its heartbeat is old
    monkeypatch.setattr(loss_search, "STALE", -1)
    second = Launcher(root)
    assert loss_search.work(root, search, base, ["0", "1"], 0, second) == 0
    done = Counter(first.launches) + Counter(second.launches)
    assert set(first.launches) & set(second.launches) == set()
    assert len(done) == 96 + 15 and set(done.values()) == {1}
    # the same trials as a study that never stopped
    other = tmp_path / "again"
    (other / "study").mkdir(parents=True)
    (other / "study" / "benchmark.json").write_text(
        (root / "benchmark.json").read_text()
    )
    base_other = base | {"output_root": str(other / "outputs")}
    assert (
        loss_search.work(other / "study", search, base_other, ["0"], 0, Launcher(other))
        == 0
    )
    for name in loss_search.STUDIES:
        params = []
        for where in (root, other / "study"):
            study = loss_search.optuna.load_study(
                study_name=name, storage=loss_search.storage(where)
            )
            assert len(loss_search.complete(study)) == 10 == len(study.trials)
            params.append([t.params for t in study.trials])
        assert params[0] == params[1]


def test_a_trial_asked_without_its_value_is_failed_and_its_preset_asked_again(tmp_path):
    search, base, root = setup(tmp_path)
    study = loss_search.open_study(root, "ordinal_bce", search)
    study.ask()  # the first preset, stopped before its suggestion
    jobs, finished = loss_search.plan(root, search, base)
    assert not finished
    keys = {j.run_id for j in jobs}
    assert f"{root.name}_ordinal_bce_trial01_seed0" in keys
    study = loss_search.open_study(root, "ordinal_bce", search)
    asked = [t.params["weight"] for t in study.trials if t.params]
    assert sorted(asked) == sorted([0.10, 0.03, 0.30])


def test_a_stop_between_two_enqueues_keeps_every_preset(tmp_path, monkeypatch):
    search, base, root = setup(tmp_path)
    enqueue = optuna.Study.enqueue_trial
    calls = []

    def stop_after_one(self, params, *args, **kwargs):
        if calls:
            raise KeyboardInterrupt
        calls.append(params)
        enqueue(self, params, *args, **kwargs)

    monkeypatch.setattr(optuna.Study, "enqueue_trial", stop_after_one)
    with pytest.raises(KeyboardInterrupt):
        loss_search.open_study(root, "ordinal_bce", search)
    monkeypatch.setattr(optuna.Study, "enqueue_trial", enqueue)
    study = loss_search.open_study(root, "ordinal_bce", search)
    again = loss_search.open_study(root, "ordinal_bce", search)  # adds nothing
    fixed = [t.system_attrs["fixed_params"]["weight"] for t in again.trials]
    assert fixed == [0.10, 0.03, 0.30] and len(study.trials) == 3


def test_a_changed_run_config_is_refused(tmp_path):
    search, base, root = setup(tmp_path)
    job = loss_search.run_job(
        root, base, "hard_bce", 0, loss_search.arm_config(base, "hard_bce")
    )
    changed = copy.deepcopy(base) | {"top_k": 7}
    with pytest.raises(ValueError, match="another config"):
        loss_search.run_job(root, base, "hard_bce", 0, changed)
    assert job.command()[-1] == "--validation-only"
    test = loss_search.run_job(
        root, base, "hard_bce", 0, loss_search.arm_config(base, "hard_bce"), mode="test"
    )
    assert test.command()[-1] == "--score-test" and test.run_dir == job.run_dir
