"""The hyperparameter search of the SL model (src/experiments/sl/search.py): the fold
split files, the config values of a trial, and a study with a run in the place of
``sl-embedding``."""

from __future__ import annotations

import json
import queue
import subprocess
from pathlib import Path

import optuna
import pytest
import yaml

from src.data.extra_lines import load_bulk_lines
from src.data.io import write_json
from src.data.splits import SPLIT_SCHEMA_VERSION, load_geneeffect_split
from src.experiments.sl import search, unified
from src.experiments.sl.benchmark_baselines import METRICS

REPO_ROOT = Path(__file__).resolve().parents[3]

PAYLOAD = {
    "schema_version": SPLIT_SCHEMA_VERSION,
    "policy": "a small SL split",
    # t0..t5 have SL rows, n0 and n1 have none, u0 has no GeneEffect
    "train": ["t0", "t1", "t2", "t3", "t4", "t5", "n0", "n1", "u0"],
    "val": ["v0", "v1", "v2"],
    "test": ["x0", "x1"],
    "unlabeled_train": ["u0"],
    "bulk_labelled": ["b0", "b1"],
    "bulk_unlabelled": ["b2"],
    "excluded": {"e0": "an old reason"},
}
ROWS = {m: 10 for m in ("t0", "t1", "t2", "t3", "t4", "t5", "v0", "v1", "v2", "b0")}
# t0 and t1 are one patient, and the bulk-only line b0 is of v2's patient
PATIENT = {"t0": "p", "t1": "p", "v2": "q", "b0": "q"}
WITH_GENEEFFECT = {"t0", "t1", "t2", "t3", "t4", "t5", "n0", "n1", "v0", "v1", "b0"}


def test_fold_splits_hold_each_sl_line_out_once(tmp_path: Path) -> None:
    folds = search.fold_splits(PAYLOAD, ROWS, PATIENT, WITH_GENEEFFECT, 3)
    held = [set(fold["val"]) for fold in folds]
    assert sorted(m for fold in held for m in fold) == sorted(set(ROWS) - {"b0"})
    assert [len(fold) for fold in held] == [3, 3, 3]
    assert sum({"t0", "t1"} <= fold for fold in held) == 1
    for k, fold in enumerate(folds):
        assert fold["test"] == PAYLOAD["test"]
        # a line without SL rows trains in every fold
        assert {"n0", "n1", "u0"} <= set(fold["train"])
        assert set(fold["train"]) | held[k] == {*PAYLOAD["train"], *PAYLOAD["val"]}
        # v2 has no GeneEffect: unlabelled when it trains
        assert set(fold["unlabeled_train"]) == {"u0", "v2"} - held[k]
        mate = "v2" in held[k]
        assert ("b0" in fold["excluded"]) == mate
        assert ("b0" in fold["bulk_labelled"]) != mate
        assert "e0" in fold["excluded"]
        path = tmp_path / f"fold{k}.json"
        write_json(path, fold)
        load_bulk_lines(path, load_geneeffect_split(path))


def test_a_line_without_sl_rows_is_held_out_with_its_patient(tmp_path: Path) -> None:
    """n0 has no SL row and is of the patient of t2: where t2 is held out, n0 is not
    a training line (the GeneEffect fit refuses a line of a held-out patient)."""
    folds = search.fold_splits(
        PAYLOAD, ROWS, PATIENT | {"n0": "r", "t2": "r"}, WITH_GENEEFFECT, 3
    )
    assert sum("t2" in fold["val"] for fold in folds) == 1
    for k, fold in enumerate(folds):
        assert ("n0" in fold["val"]) == ("t2" in fold["val"])
        assert ("n0" in fold["train"]) != ("t2" in fold["val"])
        assert len(fold["val"]) == 3 + ("t2" in fold["val"])
        path = tmp_path / f"fold{k}.json"
        write_json(path, fold)
        load_bulk_lines(path, load_geneeffect_split(path))


def test_with_values_sets_a_dotted_name_and_refuses_an_unknown_one() -> None:
    config = {"stage_two": {"learning_rate": 1.0, "geneeffect_weights": [1.0]}}
    out = search.with_values(
        config, {"stage_two.learning_rate": 0.5, "stage_two.geneeffect_weights.0": 3.0}
    )
    assert out == {"stage_two": {"learning_rate": 0.5, "geneeffect_weights": [3.0]}}
    assert config["stage_two"]["learning_rate"] == 1.0
    with pytest.raises(KeyError):
        search.with_values(config, {"stage_two.rate": 0.5})


def test_search_config_of_the_repo_loads() -> None:
    config, base = search.load_search(REPO_ROOT / "configs/sl/search_lora.yaml")
    assert base["encoder"]["train"] == "lora"
    assert base["stage_two"]["row_draw"] == "distinct_root"
    assert len(config["space"]) == 8
    structure, base = search.load_search(REPO_ROOT / "configs/sl/search_structure.yaml")
    assert structure["folds"] == 5 and base["model"]["width"] == 32
    assert 32 in structure["space"]["model.width"]["choices"]


def test_a_study_scores_the_held_out_lines_and_writes_the_best_config(
    tmp_path: Path,
) -> None:
    """The run in the place of ``sl-embedding`` scores a config by its learning rate
    (best at 1e-2) and gives the test side a number that no trial may read."""
    base = {
        "output_root": str(tmp_path),
        "task": "embedding",
        "split": "the base's split",
        "stage_two": {"learning_rate": 1.0e-3},
        "encoder": {"rank": 8},
    }
    config = {
        "base": "base.yaml",
        "folds": 2,
        "space": {
            "stage_two.learning_rate": {"low": 1.0e-4, "high": 1.0e-2, "log": True},
            "encoder.rank": {"choices": [4, 8]},
        },
    }
    root = tmp_path / "search" / "study"
    root.mkdir(parents=True)
    splits = [root / "fold0_split.json", root / "fold1_split.json"]

    def run(path: Path, run_id: str) -> None:
        trial = yaml.safe_load(path.read_text())
        fold = splits.index(Path(trial["split"]))
        value = trial["stage_two"]["learning_rate"] * 10 + fold
        run_dir = tmp_path / "embedding" / run_id
        run_dir.mkdir(parents=True)
        (run_dir / "best.pt").write_text("weights")
        sides = {
            "val": dict.fromkeys(METRICS, value),
            "test": dict.fromkeys(METRICS, 9),
        }
        weights = {"trained": 1000 * trial["encoder"]["rank"]}
        (run_dir / "metrics.json").write_text(
            json.dumps({"sl": sides, "parameters": weights})
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=0)
    )
    study.enqueue_trial({"stage_two.learning_rate": 1.0e-3, "encoder.rank": 8})
    study.optimize(
        lambda trial: search.objective(trial, config, base, splits, root, run),
        n_trials=5,
        callbacks=[lambda study, _: search.report(study, config, base, root)],
    )
    first = study.trials[0]
    assert first.params == {"stage_two.learning_rate": 1.0e-3, "encoder.rank": 8}
    assert first.user_attrs["folds"] == pytest.approx([0.01, 1.01])
    assert first.value == pytest.approx(0.51)
    assert not list((tmp_path / "embedding").glob("*/best.pt"))
    best = yaml.safe_load((root / "best.yaml").read_text())
    assert (
        best["stage_two"]["learning_rate"]
        == study.best_params["stage_two.learning_rate"]
        == max(t.params["stage_two.learning_rate"] for t in study.trials)
    )
    assert best["split"] == "the base's split"
    table = (root / "results.md").read_text()
    assert "| 0 (base) | 0.5100 | 0.0100 | 1.0100 | 0.001 | 8 | 8,000 |" in table
    # the trials, then the mean of the trials at each choice of the rank
    ranks = [t.params["encoder.rank"] for t in study.trials]
    assert table.count("\n| ") == 2 + 5 + 2 + 2
    for rank in (4, 8):
        values = [t.value for t in study.trials if t.params["encoder.rank"] == rank]
        mean = f"{sum(values) / len(values):.4f}" if values else ""
        assert f"| encoder.rank | {rank} | {ranks.count(rank)} | {mean} |" in table


def test_a_fold_run_takes_a_free_gpu_and_gives_it_back(tmp_path: Path, monkeypatch):
    gpus: queue.Queue[str] = queue.Queue()
    gpus.put("2")
    seen = []

    def process(command, env, check, **_):
        seen.append(env["CUDA_VISIBLE_DEVICES"])
        # a fold of a unified study has no scoring step after its fit
        assert ("--fit-only" in command) == ("src.experiments.sl.unified" in command)
        if "bad" in command:
            raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", process)
    search.run_fold(tmp_path, gpus, Path("config.yaml"), "good")
    with pytest.raises(subprocess.CalledProcessError):
        search.run_fold(tmp_path, gpus, Path("config.yaml"), "bad")
    search.run_fold(
        tmp_path, gpus, Path("config.yaml"), "good", "src.experiments.sl.unified"
    )
    assert seen == ["2", "2", "2"] and gpus.get_nowait() == "2"


def test_a_study_of_a_unified_config_changes_the_arm_and_its_base(tmp_path: Path):
    """A name under ``unified.`` is of the arm, another name is of the SL base config;
    a fold is a unified config that names its own base file."""
    config, base = search.load_search(
        REPO_ROOT / "configs/sl/search_encoders_operator.yaml"
    )
    assert config["folds"] == 1 and config["startup_trials"] == 12
    # one fold: a trial runs on the base's own split and no fold file is written
    assert search.study_splits(tmp_path, base, 1) == [Path(base["split"])]
    assert not list(tmp_path.iterdir())
    assert base["unified"]["encoders"]["operator_layers"] == 4
    assert set(config["space"]) - set(
        search.load_search(REPO_ROOT / "configs/sl/search_encoders.yaml")[0]["space"]
    ) == {"unified.encoders.operator_layers"}
    contrast, arm = search.load_search(
        REPO_ROOT / "configs/sl/search_line_contrast.yaml"
    )
    assert arm["unified"]["geneeffect"] == "mean_residual" and contrast["folds"] == 1
    assert set(contrast["space"]) < set(config["space"])
    base = base | {"output_root": str(tmp_path)}
    root = tmp_path / "search" / "study"
    root.mkdir(parents=True)
    splits = [root / "fold0_split.json", root / "fold1_split.json"]
    seen = []

    def run(path: Path, run_id: str) -> None:
        outer = yaml.safe_load(path.read_text())
        inner = yaml.safe_load(Path(outer["base"]).read_text())
        assert outer["kind"] == "sl_unified" and "unified" not in inner
        assert Path(outer["base"]).name == f"{run_id}_base.yaml"
        seen.append((outer["unified"]["encoders"], inner["model"]["width"]))
        # the two files are a config that sl-unified loads, with the trial's values
        loaded = unified.load_config(path)
        assert loaded["unified"]["encoders"] == outer["unified"]["encoders"]
        assert loaded["model"]["width"] == inner["model"]["width"]
        assert loaded["split"] == str(splits[int(run_id[-1])])
        layers = outer["unified"]["encoders"]["operator_layers"]
        run_dir = tmp_path / outer["task"] / run_id
        run_dir.mkdir(parents=True)
        sides = {"val": dict.fromkeys(METRICS, layers + inner["model"]["width"] / 1000)}
        (run_dir / "metrics.json").write_text(
            json.dumps({"sl": sides, "parameters": {"trained": 7}})
        )

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=0)
    )
    study.enqueue_trial({n: search.value_at(base, n) for n in config["space"]})
    study.optimize(
        lambda trial: search.objective(trial, config, base, splits, root, run),
        n_trials=3,
        callbacks=[lambda study, _: search.report(study, config, base, root)],
    )
    first = study.trials[0]
    assert (
        first.value == pytest.approx(4.256) and first.user_attrs["trained_weights"] == 7
    )
    assert seen[0][0]["operator_layers"] == 4 and seen[0][1] == 256
    for trial in study.trials:
        sizes = [s for s in seen if s[1] == trial.params["model.width"]]
        assert any(
            s[0]["gene_layers"] == trial.params["unified.encoders.gene_layers"]
            for s in sizes
        )
    # the best trial on the base's own split, as a config that sl-unified loads
    best = unified.load_config(root / "best.yaml")
    assert best["split"] == base["split"]
    assert best["model"]["width"] == study.best_params["model.width"]
    assert (
        best["unified"]["encoders"]["operator_layers"]
        == study.best_params["unified.encoders.operator_layers"]
    )
    table = (root / "results.md").read_text()
    assert "| unified.encoders.operator_layers | 4 |" in table
    assert "validation lines of the base's split" in table and "Fold 0" not in table
