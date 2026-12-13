import copy
import json
from pathlib import Path

import optuna
import pytest
from optuna.trial import TrialState

from src.experiments.sl import cm_mis_search as search_module
from src.experiments.sl.benchmark_baselines import METRICS
from src.experiments.sl.loss_search import ATTEMPTS

CONFIG = Path("configs/sl/cm_mis_search.yaml")


def setup(tmp_path, **changes):
    search, base = search_module.load_search(CONFIG)
    search = copy.deepcopy(search) | changes
    base = copy.deepcopy(base) | {"output_root": str(tmp_path / "out")}
    root = tmp_path / "study"
    root.mkdir()
    return root, search, base


def finish(job, value: float) -> None:
    """A finished validation-only run of ``value`` on 17 lines."""
    job.run_dir.mkdir(parents=True, exist_ok=True)
    lines = [{"model_id": f"v{k}", "split": "val", **dict.fromkeys(METRICS, value)}
             for k in range(17)]  # fmt: skip
    metrics = {
        "sl_lines": lines, "sl": {"val": dict.fromkeys(METRICS, value)},
        "chosen_phase": 1, "stage_one_digest": "d",
        "phases": [{"steps": 400, "seconds": 60.0,
                    "cm_mis": {"passes_exactly_once": True, "passes": [{}]}}],
        "resources": {"seconds": 100.0, "peak_memory_gib": 10.0},
        "provenance": {"best_pt_sha256": "x"},
    }  # fmt: skip
    (job.run_dir / "metrics.json").write_text(json.dumps(metrics))


def study(root):
    return optuna.load_study(
        study_name=search_module.STUDY,
        storage=search_module.JournalStorage(
            search_module.JournalFileBackend(str(root / "journal.log"))
        ),
    )


def test_presets_come_first_and_tpe_waits_for_every_startup_value(tmp_path):
    root, search, base = setup(tmp_path, trials=10)
    jobs, finished = search_module.plan(root, search, base, {})
    assert len(jobs) == 4 and not finished
    trials = study(root).trials
    assert [search_module.key_of(t) for t in trials[:2]] == [(64, 2, 32), (64, 4, 64)]
    assert len({search_module.key_of(t) for t in trials}) == 4
    for job in jobs:
        finish(job, 0.5)
    jobs, _ = search_module.plan(root, search, base, {})
    assert len(jobs) == 4  # trials 4 to 7: the startup trials
    for job in jobs[:3]:
        finish(job, 0.6)
    jobs, _ = search_module.plan(root, search, base, {})
    assert len(jobs) == 1  # no TPE trial before the 8th startup value
    finish(jobs[0], 0.7)
    jobs, _ = search_module.plan(root, search, base, {})
    assert len(jobs) == 2  # 8 told, 2 left of 10
    assert all(job.config.is_file() for job in jobs)
    config = search_module.read_yaml(jobs[0].config)
    spec = config["stage_two"]["cm_mis"]
    assert spec["b_cov"] + spec["b_mac"] == 256 and spec["l_max"] == 4 + spec["l_mac"]
    assert config["seed"] == 0 and spec["stratified_negatives"]
    board = json.loads((root / "leaderboard.json").read_text())
    assert len(board["trials"]) == 8 and board["trials"][0]["value"] == 0.7
    # a run that failed twice: its trial fails, with its log, and a new trial is asked
    (root / "logs").mkdir()
    (root / "logs" / f"{jobs[0].key}.log").write_text("CUDA out of memory\n")
    again, _ = search_module.plan(root, search, base, {jobs[0].key: ATTEMPTS})
    record = json.loads(next((root / "trials").glob("trial08.json")).read_text())
    assert record["failed"] and "out of memory" in record["log_tail"][-1]
    assert len(again) == 2 and jobs[0].key not in {j.key for j in again}
    for job in again:
        finish(job, 0.4)
    jobs, finished = search_module.plan(root, search, base, {})
    assert finished and not jobs


def test_a_duplicate_suggestion_fails_and_is_never_changed(tmp_path):
    space = {"b_mac": {"low": 64, "high": 64, "step": 8}, "l_mac": [2, 4],
             "k_blk": {"low": 32, "high": 32, "step": 8}}  # fmt: skip
    presets = [{"b_mac": 64, "l_mac": 2, "k_blk": 32},
               {"b_mac": 64, "l_mac": 4, "k_blk": 32}]  # fmt: skip
    root, search, base = setup(tmp_path, space=space, presets=presets, trials=5)
    jobs, _ = search_module.plan(root, search, base, {})
    assert len(jobs) == 2  # the space holds two configs alone
    trials = study(root).trials
    duplicates = [t for t in trials if "duplicate_of" in t.user_attrs]
    assert duplicates and all(t.state == TrialState.FAIL for t in duplicates)
    assert all(search_module.key_of(t) in {(64, 2, 32), (64, 4, 32)} for t in trials)


def test_a_preset_outside_the_space_is_refused(tmp_path):
    search = search_module.read_yaml(CONFIG)
    search["presets"] = [{"b_mac": 60, "l_mac": 2, "k_blk": 32}]
    path = tmp_path / "search.yaml"
    path.write_text(search_module.yaml.safe_dump(search))
    with pytest.raises(ValueError, match="outside the space"):
        search_module.load_search(path)


def test_a_resumed_study_keeps_its_config_and_settles_a_stopped_duplicate(tmp_path):
    root, search, base = setup(tmp_path)
    search_module.bind_study(root, search, base)
    with pytest.raises(ValueError, match="another config"):
        search_module.bind_study(root, search | {"batch": 128}, base)
    search_module.plan(root, search, base, {})
    # a stop inside ``ask``: a running trial with the params of trial 0
    one = study(root)
    one.enqueue_trial({"b_mac": 64, "l_mac": 2, "k_blk": 32})
    trial = one.ask()
    search_module.suggest(trial, search["space"])
    search_module.plan(root, search, base, {})
    settled = study(root).trials[trial.number]
    assert settled.state == TrialState.FAIL and settled.user_attrs["duplicate_of"] == 0


def test_presets_lost_in_a_stopped_start_are_enqueued_again(tmp_path):
    root, search, base = setup(tmp_path)
    store = search_module.JournalStorage(
        search_module.JournalFileBackend(str(root / "journal.log"))
    )
    first = optuna.create_study(study_name=search_module.STUDY, storage=store,
                                direction="maximize")  # fmt: skip
    first.enqueue_trial(search["presets"][0])  # stopped before the second
    search_module.plan(root, search, base, {})
    keys = [search_module.key_of(t) for t in study(root).trials[:2]]
    assert keys == [(64, 2, 32), (64, 4, 64)]
