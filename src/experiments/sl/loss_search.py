"""The SL loss comparison on benchmark v2 (SL protocol §25; design
``docs/specs/history/2026-12-12-sl-v2-losses-design.md``): five objectives of the pair
loss on
one shared model, three of them with an Optuna search of their one coefficient on the
fixed SL split, then the test scoring of the chosen checkpoints and the report.

The config (``kind: sl_loss_search``) names the ``base`` config of
``src.experiments.sl.embedding`` (the shared model with the full soft target), the
``seeds``, the completed ``trials`` of a study, the ``startup_trials`` of TPE, the
``sampler_seed``, the ``bootstrap`` resamples of the report, the ``benchmark`` that the
labels must be (``benchmark_record``) and the ``studies``: for each of ``STUDIES`` its
range (``low``, ``high``, ``log``) and ``presets`` (with ``gap`` for the ordinal term).

The arms (``arm_config``; only the objective differs from the base): ``hard_bce``, the
0/1 label; ``full_soft_target``, the base; ``asymmetric_soft_target``, the soft target
with every called row at 1 and the not-called targets times ``scale``;
``confidence_weighted_bce``, the 0/1 label with each scored not-called row at the
weight ``1 - 2 scale u(q)``; ``ordinal_bce``, the 0/1 label plus ``weight`` times the
ordinal term with the config's ``gap``. Every run is ``sl-embedding --validation-only``
at one seed: no test row is scored, and it keeps ``best.pt`` with the encoder.

A study has its presets as its first trials, which run at the same time; each later
trial is asked after the trial before it is told, so TPE reads every finished trial.
A trial's value, told after its three seeds finished, is the mean over the validation
lines of each line's mean over seeds and the four metrics (``trial_value``). There is
no fold, pruning or partial value. After every study has its trials and the controls
their seeds, ``selected.json`` freezes the best trial of each study (the highest
value; the earliest trial on a tie); the 15 checkpoints of the five arms are scored on
test once (``sl-embedding --score-test``), and ``report/`` is written.

Output: ``<output_root>/loss_search/<config stem>/``: ``journal.log`` (Optuna),
``benchmark.json``, ``configs/`` and ``logs/`` of the runs, ``trials/<study>/`` (each
told trial: its value, seeds and lines), ``search/<study>.md`` and ``.json``,
``selected.json`` and ``report/``. A worker (one process; ``--gpus``, one run for each
listed GPU) runs whichever job comes next; workers on two containers share the study
through the files (``study_lock``) and the claims of their running jobs. A claim whose
worker stopped writing its heartbeat for ``STALE`` seconds is free again, so a worker
that starts again goes on where the study stands: a finished run is never run again,
and an unfinished trial runs its missing seeds at its own value."""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileSymlinkLock
from optuna.trial import TrialState

from src.data.io import write_json, write_text
from src.eval.metrics import line_mean_interval
from src.experiments.config import read_yaml, require_keys
from src.experiments.sl.benchmark_baselines import HEADLINE, METRICS, positive_ranks
from src.experiments.sl.embedding import check_score_loss, load_config
from src.experiments.sl.embedding_queue import THREADS
from src.experiments.sl.row_values import KEEP_CALLS, percentile_of, screen_oriented_z

KIND = "sl_loss_search"
CONTROLS = ("hard_bce", "full_soft_target")
STUDIES = ("asymmetric_soft_target", "confidence_weighted_bce", "ordinal_bce")
#: The coefficient of each study.
PARAMETER = {"asymmetric_soft_target": "scale", "confidence_weighted_bce": "scale",
             "ordinal_bce": "weight"}  # fmt: skip
NAMES = {
    "hard_bce": "Hard binary cross-entropy",
    "full_soft_target": "Full soft target (trial 39, primary baseline)",
    "asymmetric_soft_target": "Asymmetric soft target",
    "confidence_weighted_bce": "Confidence-weighted cross-entropy",
    "ordinal_bce": "Cross-entropy plus ordinal term",
}
#: (arm, control): the primary contrasts first.
CONTRASTS = [
    ("asymmetric_soft_target", "full_soft_target"),
    ("confidence_weighted_bce", "full_soft_target"),
    ("ordinal_bce", "full_soft_target"),
    ("hard_bce", "full_soft_target"),
    ("asymmetric_soft_target", "hard_bce"),
    ("confidence_weighted_bce", "hard_bce"),
    ("confidence_weighted_bce", "asymmetric_soft_target"),
    ("ordinal_bce", "hard_bce"),
]
#: The three report sides: validation, all test lines, the test lines without
#: measured GeneEffect.
SIDES = ("val", "test", "test_without_geneeffect")
SIDE_NAMES = {"val": "Validation (17)", "test": "Test, all 16",
              "test_without_geneeffect": "Test, 5 without GeneEffect"}  # fmt: skip
#: Seconds between two heartbeats of a worker, and without one after which its
#: claims are free again.
HEARTBEAT = 20
STALE = 600
#: Seconds after which a study lock is of a stopped worker (``study_lock``); the
#: longest hold (the benchmark record or the report) takes about a minute.
LOCK_GRACE = 900
#: Tries of one job in one worker before the worker leaves it to the next start.
ATTEMPTS = 2
#: The training line that dominates the training rows, shown apart in the report.
HAP1 = "ACH-002475"
#: A validation-only run's rows of the validation screens (``embedding.run``).
VALIDATION_ROWS = "validation_rows.parquet"
#: The columns of the score-group table (``group_reading``).
READINGS = ("pos_upper", "pos_lower", "neg_upper", "neg_lower", "rho_pos", "rho_neg")


# ---------------------------------------------------------------- config and arms


def load_search(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The search config and its base config. The base must have the full soft target
    and no other objective; each preset must be in its study's range."""
    search = read_yaml(path)
    require_keys(
        search,
        {"kind", "base", "seeds", "trials", "startup_trials", "sampler_seed",
         "bootstrap", "benchmark", "studies"},
        "config",
    )  # fmt: skip
    if search["kind"] != KIND:
        raise ValueError(f"{path} is a {search['kind']} config")
    require_keys(
        search["benchmark"], {"rows", "screens", "lines", "val_lines", "test_lines"},
        "benchmark",
    )  # fmt: skip
    require_keys(search["studies"], set(STUDIES), "studies")
    for name, spec in search["studies"].items():
        keys = {"low", "high", "log", "presets"} | (
            {"gap"} if name == "ordinal_bce" else set()
        )
        require_keys(spec, keys, f"studies.{name}")
        presets = [float(v) for v in spec["presets"]]
        if not presets or len(presets) > int(search["trials"]):
            raise ValueError(f"studies.{name}: 1 to trials presets")
        if not all(float(spec["low"]) <= v <= float(spec["high"]) for v in presets):
            raise ValueError(f"studies.{name}: a preset is outside the range")
    base = load_config(Path(search["base"]))
    two = base["stage_two"]
    if two["soft_target"] is None or any(
        two[key] is not None for key in ("score_loss", "mining", "focal_gamma")
    ):
        raise ValueError("the base needs the soft target and no other objective")
    for name, spec in search["studies"].items():
        for value in (spec["low"], spec["high"], *spec["presets"]):
            check_score_loss(
                arm_config(base, name, float(value), search)["stage_two"]["score_loss"],
                None,
            )
    return search, base


def arm_config(
    base: Mapping[str, Any],
    arm: str,
    value: float | None = None,
    search: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The base config with the objective of ``arm`` at ``value``; nothing else
    changes. The not-called knots ``u`` are the base's."""
    config = copy.deepcopy(dict(base))
    two = config["stage_two"]
    knots = [
        list(map(float, k)) for k in base["stage_two"]["soft_target"]["not_called"]
    ]
    if arm == "full_soft_target":
        return config
    if arm == "hard_bce":
        two["soft_target"] = None
    elif arm == "asymmetric_soft_target":
        two["soft_target"] = {
            "not_called": [[q, value * t] for q, t in knots],
            "called": [list(k) for k in KEEP_CALLS],
        }
    elif arm == "confidence_weighted_bce":
        two["soft_target"] = None
        two["score_loss"] = {"form": "weighted", "scale": value, "not_called": knots}
    elif arm == "ordinal_bce":
        two["soft_target"] = None
        gap = float(search["studies"][arm]["gap"])
        two["score_loss"] = {"form": "ordinal", "weight": value, "gap": gap}
    else:
        raise ValueError(f"no arm {arm}")
    return config


# ---------------------------------------------------------------- benchmark


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def benchmark_record(
    labels: pd.DataFrame, split: Mapping[str, Any], expected: Mapping[str, Any]
) -> dict[str, Any]:
    """The identity of the labels before the model's filters: rows, screens and lines
    in all and on each side of ``split``, and the checks of the 2026-12-12 rebuild (SL
    protocol §24): Hayward's MCF10A screen on the validation side and its RPE-1 screen
    on the training side, the TRIP13 calls of Schoot Uiterkamp without scores, and
    Maric's EXO1 calls with positive scores. A count or check that differs from
    ``expected`` stops the study: the labels are not the rebuild."""
    side = {m: s for s in ("train", "val", "test") for m in split[s]}
    labels = labels.assign(side=labels["model_id"].map(side).fillna("none"))
    record: dict[str, Any] = {
        "rows": len(labels),
        "screens": int(labels["list_id"].nunique()),
        "lines": int(labels["model_id"].nunique()),
        "by_side": {
            s: {
                "rows": len(part),
                "screens": int(part["list_id"].nunique()),
                "lines": int(part["model_id"].nunique()),
                "sl": int((part["label"] == 1).sum()),
            }
            for s, part in labels.groupby("side")
        },  # fmt: skip
        "split_lines": {s: len(split[s]) for s in ("train", "val", "test")},
    }
    hayward = labels[labels["study_id"] == "Hayward2026"]
    trip13 = labels[
        (labels["study_id"] == "SchootUiterkamp2026") & (labels["label"] == 1)
    ]
    exo1 = labels[(labels["study_id"] == "Maric2025") & (labels["label"] == 1)]
    record["checks"] = {
        "hayward_mcf10a_validation": bool(
            (hayward.loc[hayward["model_id"] == "ACH-001357", "side"] == "val").any()
        ),
        "hayward_rpe1_training": bool(
            (hayward.loc[hayward["model_id"] == "CVCL_4388", "side"] == "train").any()
        ),
        "trip13_calls_without_scores": bool(
            len(trip13) > 0 and trip13["score"].isna().all()
        ),
        "exo1_calls_with_positive_scores": bool(
            len(exo1) > 0 and (exo1["score"] > 0).all()
        ),
    }
    wrong = [k for k in ("rows", "screens", "lines") if record[k] != expected[k]]
    wrong += [
        f"{s}_lines" for s, key in (("val", "val_lines"), ("test", "test_lines"))
        if record["split_lines"][s] != expected[key]
    ]  # fmt: skip
    wrong += [k for k, ok in record["checks"].items() if not ok]
    if wrong:
        raise ValueError(
            f"the labels are not benchmark v2 as built: {wrong} ({record})"
        )
    return record


def write_benchmark(
    root: Path, search: Mapping[str, Any], base: Mapping[str, Any]
) -> None:
    """``benchmark.json`` once: the labels' checksum, manifest and
    ``benchmark_record``, and the split's checksum."""
    path = root / "benchmark.json"
    if path.is_file():
        return
    labels_path, split_path = Path(base["labels"]), Path(base["split"])
    manifest = labels_path.parent / "manifest.json"
    columns = ["study_id", "list_id", "model_id", "label", "score"]
    record = {
        "labels": str(labels_path),
        "labels_sha256": sha256(labels_path),
        "manifest": json.loads(manifest.read_text()) if manifest.is_file() else None,
        "split": str(split_path),
        "split_sha256": sha256(split_path),
        **benchmark_record(
            pd.read_parquet(labels_path, columns=columns),
            json.loads(split_path.read_text(encoding="utf-8")),
            search["benchmark"],
        ),
    }
    write_json(path, record)


# ---------------------------------------------------------------- jobs and studies


@dataclass(frozen=True)
class Job:
    """One ``sl-embedding`` process: ``train`` (``--validation-only``) or ``test``
    (``--score-test``) of the run ``run_id``."""

    run_id: str
    config: Path
    mode: str
    run_dir: Path

    @property
    def key(self) -> str:
        return f"{self.run_id}.{self.mode}"

    @property
    def done(self) -> bool:
        name = "metrics.json" if self.mode == "train" else "test_metrics.json"
        return (self.run_dir / name).is_file()

    def command(self) -> list[str]:
        flag = "--validation-only" if self.mode == "train" else "--score-test"
        return [sys.executable, "-m", "src.experiments.sl.embedding", str(self.config),
                "--run-id", self.run_id, "--device", "cuda", flag]  # fmt: skip


def run_id(root: Path, arm: str, seed: int, trial: int | None = None) -> str:
    place = "" if trial is None else f"_trial{trial:02d}"
    return f"{root.name}_{arm}{place}_seed{seed}"


def run_job(
    root: Path,
    base: Mapping[str, Any],
    arm: str,
    seed: int,
    config: Mapping[str, Any],
    trial: int | None = None,
    mode: str = "train",
) -> Job:
    """The job of one run; its config file (the arm's config at ``seed``) is written
    once and must not change."""
    rid = run_id(root, arm, seed, trial)
    path = root / "configs" / f"{rid}.yaml"
    text = yaml.safe_dump(dict(config) | {"seed": int(seed)}, sort_keys=False)
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"{path} holds another config")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return Job(rid, path, mode, Path(base["output_root"]) / base["task"] / rid)


def storage(root: Path) -> JournalStorage:
    return JournalStorage(JournalFileBackend(str(root / "journal.log")))


def open_study(root: Path, name: str, search: Mapping[str, Any]) -> optuna.Study:
    """The study of ``name`` (its sampler is set at each ask: ``sampler``). Until
    its first trial of TPE is asked, each preset that no live trial holds (a new
    study, a stop between two enqueues, a preset asked and failed) is enqueued
    again, in the order of the config."""
    study = optuna.create_study(
        study_name=name,
        storage=storage(root),
        direction="maximize",
        load_if_exists=True,
        sampler=sampler(root, name, search),
    )
    enqueue_presets(study, name, search)
    return study


def enqueue_presets(study: optuna.Study, name: str, search: Mapping[str, Any]) -> None:
    live = [t for t in study.trials if t.state != TrialState.FAIL]
    if all("fixed_params" in t.system_attrs for t in live):
        held = Counter(
            float(t.system_attrs["fixed_params"][PARAMETER[name]]) for t in live
        )
        for value in map(float, search["studies"][name]["presets"]):
            if held[value]:
                held[value] -= 1
            else:
                study.enqueue_trial({PARAMETER[name]: value})


def trial_value(
    metrics: Sequence[Mapping[str, Any]], lines: int
) -> tuple[float, dict[str, Any]]:
    """A trial's value from its seeds' ``metrics.json``: for each validation line the
    mean over the seeds and the four metrics, then the mean over the lines. Every
    seed must have the same ``lines`` validation lines."""
    tables = [
        pd.DataFrame(m["sl_lines"]).set_index("model_id")[METRICS] for m in metrics
    ]
    if any(t.isna().any().any() for t in tables):
        raise ValueError("a validation line lacks a metric")
    if (
        any(set(t.index) != set(tables[0].index) for t in tables)
        or len(tables[0]) != lines
    ):
        raise ValueError(f"the seeds of a trial do not have the same {lines} lines")
    per_line = pd.concat(tables).groupby(level=0).mean().mean(axis=1)
    if not np.isfinite(per_line.to_numpy()).all():
        raise ValueError("a validation line has no value")
    seeds = [float(t.mean(axis=1).mean()) for t in tables]
    return float(per_line.mean()), {"seeds": seeds, "lines": per_line.to_dict()}


def settle(
    root: Path,
    study: optuna.Study,
    name: str,
    search: Mapping[str, Any],
    base: Mapping[str, Any],
) -> list[optuna.trial.FrozenTrial]:
    """Tells each running trial whose seeds have all finished (``trials/<study>/``
    gets its record first) and returns the trials still running."""
    running = []
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        if PARAMETER[name] not in trial.params:
            # asked but stopped before its suggestion: no run has its value (a
            # preset is enqueued again by ``open_study``)
            study.tell(trial.number, state=TrialState.FAIL)
            continue
        jobs = trial_jobs(root, base, search, name, trial)
        if not all(job.done for job in jobs):
            running.append(trial)
            continue
        metrics = [json.loads((j.run_dir / "metrics.json").read_text()) for j in jobs]
        value, record = trial_value(metrics, int(search["benchmark"]["val_lines"]))
        write_json(
            root / "trials" / name / f"trial{trial.number:02d}.json",
            {"trial": trial.number, "params": trial.params, "value": value,
             "runs": [j.run_id for j in jobs], **record},
        )  # fmt: skip
        study.tell(trial.number, value)
    return running


def trial_jobs(
    root: Path,
    base: Mapping[str, Any],
    search: Mapping[str, Any],
    name: str,
    trial: optuna.trial.FrozenTrial,
    mode: str = "train",
) -> list[Job]:
    value = float(trial.params[PARAMETER[name]])
    config = arm_config(base, name, value, search)
    return [run_job(root, base, name, s, config, trial.number, mode)
            for s in search["seeds"]]  # fmt: skip


def sampler(
    root: Path, name: str, search: Mapping[str, Any]
) -> optuna.samplers.TPESampler:
    """The TPE sampler of a study: ``startup_trials`` finished trials before TPE,
    seeded ``sampler_seed``, its random streams where the study's last ask left
    them (``samplers/<study>.json``, ``save_sampler``). The asks of a study are one
    seeded stream, as in one process that never stops, whichever worker asks."""
    out = optuna.samplers.TPESampler(
        n_startup_trials=int(search["startup_trials"]),
        seed=int(search["sampler_seed"]),
    )
    path = root / "samplers" / f"{name}.json"
    if path.is_file():
        for rng, state in zip(streams(out), json.loads(path.read_text())):
            kind, keys, pos, gauss, cached = state
            rng.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    return out


def streams(sampler: optuna.samplers.TPESampler) -> list[np.random.RandomState]:
    """The random streams of a TPE sampler (Optuna 5): its own and that of its
    random startup sampler."""
    return [sampler._rng.rng, sampler._random_sampler._rng.rng]


def save_sampler(root: Path, name: str, sampler: optuna.samplers.TPESampler) -> None:
    states = []
    for rng in streams(sampler):
        kind, keys, pos, gauss, cached = rng.get_state()
        states.append([kind, keys.tolist(), int(pos), int(gauss), float(cached)])
    write_json(root / "samplers" / f"{name}.json", states)


def ask(
    root: Path, study: optuna.Study, name: str, search: Mapping[str, Any]
) -> list[Any]:
    """The next trials of a study with none running: every waiting preset at once,
    or one trial of TPE."""
    spec = search["studies"][name]
    waiting = len(study.get_trials(deepcopy=False, states=(TrialState.WAITING,)))
    out = []
    for _ in range(max(1, waiting)):
        study.sampler = sampler(root, name, search)
        trial = study.ask()
        trial.suggest_float(
            PARAMETER[name],
            float(spec["low"]),
            float(spec["high"]),
            log=bool(spec["log"]),
        )
        save_sampler(root, name, study.sampler)
        out.append(study.get_trials(deepcopy=False)[trial.number])
    return out


def complete(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    return study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))


def control_jobs(
    root: Path, base: Mapping[str, Any], search: Mapping[str, Any], mode: str = "train"
) -> list[Job]:
    return [run_job(root, base, arm, s, arm_config(base, arm), None, mode)
            for arm in CONTROLS for s in search["seeds"]]  # fmt: skip


def select(studies: Mapping[str, optuna.Study]) -> dict[str, Any]:
    """The chosen trial of each study: the highest value, the earliest trial on a
    tie."""
    out = {}
    for name, study in studies.items():
        best = max(complete(study), key=lambda t: (t.value, -t.number))
        out[name] = {"trial": best.number, "value": best.value, "params": best.params}
    return out


def plan(
    root: Path, search: Mapping[str, Any], base: Mapping[str, Any]
) -> tuple[list[Job], bool]:
    """Every job of the study that has not finished, from where the study stands
    (call it under the study's lock): the controls' seeds; each study's running
    trials, after it tells the finished ones and asks the next; after every
    validation run, ``selected.json`` (once) and the 15 test jobs. Returns them and
    whether the study is finished (every test job done): no job left can also mean
    a run that finished after its trial was read, for the next call to tell."""
    jobs = control_jobs(root, base, search)
    studies = {}
    for name in STUDIES:
        study = studies[name] = open_study(root, name, search)
        running = settle(root, study, name, search, base)
        enqueue_presets(study, name, search)  # a preset that settle failed
        if not running and len(complete(study)) < int(search["trials"]):
            running = ask(root, study, name, search)
        for trial in running:
            jobs += trial_jobs(root, base, search, name, trial)
        write_search(root, name, study, search)
    pending = [job for job in jobs if not job.done]
    if pending or any(
        len(complete(s)) < int(search["trials"]) for s in studies.values()
    ):
        return pending, False
    path = root / "selected.json"
    if not path.is_file():
        write_json(path, select(studies))
    selected = json.loads(path.read_text())
    tests = control_jobs(root, base, search, "test")
    for name, chosen in selected.items():
        trial = studies[name].trials[chosen["trial"]]
        tests += trial_jobs(root, base, search, name, trial, "test")
    pending = [job for job in tests if not job.done]
    return pending, not pending


# ---------------------------------------------------------------- the worker


@contextlib.contextmanager
def study_lock(root: Path) -> Iterator[None]:
    """The lock of the study's files across workers. ``fcntl.flock`` on the H20's
    shared disk holds in one container alone (measured 2026-12-12); a symlink made
    once holds in both, as the lock of Optuna's journal does. A lock older than
    ``LOCK_GRACE`` seconds is of a stopped worker and is broken."""
    lock = JournalFileSymlinkLock(str(root / "study"), grace_period=LOCK_GRACE)
    lock.acquire()
    try:
        yield
    finally:
        lock.release()


def heartbeat(root: Path, worker: str) -> None:
    path = root / "workers" / f"{worker}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getpid(),
                                "time": time.time()}))  # fmt: skip


def live_claims(root: Path, now: float) -> dict[str, str]:
    """job key -> worker of each claim whose worker wrote a heartbeat in the last
    ``STALE`` seconds; the other claims are removed."""
    out = {}
    for path in (root / "claims").glob("*.claim"):
        worker = path.read_text().strip()
        beat = root / "workers" / f"{worker}.json"
        if beat.is_file() and now - beat.stat().st_mtime < STALE:
            out[path.name.removesuffix(".claim")] = worker
        else:
            path.unlink(missing_ok=True)
    return out


def die_with_parent() -> None:  # pragma: no cover - Linux only
    """A run stops with its worker (``prctl(PR_SET_PDEATHSIG, SIGTERM)``), so a free
    claim never has a run left behind."""
    import ctypes

    ctypes.CDLL("libc.so.6").prctl(1, signal.SIGTERM)


def launch(job: Job, gpu: str, root: Path) -> tuple[subprocess.Popen, Any]:
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    handle = open(logs / f"{job.key}.log", "a")
    env = {"OMP_NUM_THREADS": THREADS, "MKL_NUM_THREADS": THREADS, **os.environ,
           "CUDA_VISIBLE_DEVICES": gpu}  # fmt: skip
    process = subprocess.Popen(
        job.command(), stdout=handle, stderr=subprocess.STDOUT, env=env,
        preexec_fn=die_with_parent if sys.platform == "linux" else None,
    )  # fmt: skip
    return process, handle


def work(
    root: Path,
    search: Mapping[str, Any],
    base: Mapping[str, Any],
    gpus: Sequence[str],
    poll: float = 20.0,
    start: Any = launch,
) -> int:
    """One worker: runs the next unclaimed jobs of ``plan`` on its free GPUs until the
    report exists; returns the number of jobs this worker left after ``ATTEMPTS``
    failed tries (0: the study is finished)."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)  # a study is read each poll
    worker = uuid.uuid4().hex[:12]
    (root / "claims").mkdir(parents=True, exist_ok=True)
    # the heartbeat stops with the process alone (and its runs stop with it), not
    # while the loop waits for the study lock
    stop = threading.Event()
    heartbeat(root, worker)

    def beat() -> None:
        while not stop.wait(HEARTBEAT):
            heartbeat(root, worker)

    threading.Thread(target=beat, daemon=True).start()
    try:
        return worker_loop(root, search, base, gpus, poll, start, worker)
    finally:
        stop.set()


def worker_loop(
    root: Path,
    search: Mapping[str, Any],
    base: Mapping[str, Any],
    gpus: Sequence[str],
    poll: float,
    start: Any,
    worker: str,
) -> int:
    running: dict[Any, tuple[str, Job, Any]] = {}
    free, failed = list(gpus), Counter()
    while True:
        for process in [p for p in running if p.poll() is not None]:
            gpu, job, handle = running.pop(process)
            handle.close()
            free.append(gpu)
            claim = root / "claims" / f"{job.key}.claim"
            if claim.is_file() and claim.read_text().strip() == worker:
                claim.unlink()
            if process.returncode != 0 or not job.done:
                failed[job.key] += 1
                print(f"FAILED {job.key} ({failed[job.key]} of {ATTEMPTS})", flush=True)
            else:
                print(f"done {job.key}", flush=True)
        with study_lock(root):
            jobs, finished = plan(root, search, base)
            claims = live_claims(root, time.time())
            taken = set(claims) | {job.key for _, job, _ in running.values()}
            waiting = [
                j for j in jobs if j.key not in taken and failed[j.key] < ATTEMPTS
            ]
            while free and waiting:
                job, gpu = waiting.pop(0), free.pop(0)
                (root / "claims" / f"{job.key}.claim").write_text(worker)
                process, handle = start(job, gpu, root)
                running[process] = (gpu, job, handle)
                print(f"start {job.key} on GPU {gpu}", flush=True)
            if finished and not (root / "report" / "results.md").is_file():
                write_report(root, search, base)
        if finished and not running:
            return 0
        # nothing runs anywhere and every job left failed here: stop for a new start
        left = [j for j in jobs if failed[j.key] >= ATTEMPTS]
        if not running and not claims and left and len(left) == len(jobs):
            print(f"stopped: {len(left)} jobs failed {ATTEMPTS} times", flush=True)
            return len(left)
        time.sleep(poll)


# ---------------------------------------------------------------- search tables


def write_search(
    root: Path, name: str, study: optuna.Study, search: Mapping[str, Any]
) -> None:
    """``search/<study>.md`` and ``.json``: every told trial with its seeds, the gain
    of the best over the best preset and over the first preset."""
    records = []
    for trial in complete(study):
        path = root / "trials" / name / f"trial{trial.number:02d}.json"
        records.append(
            json.loads(path.read_text())
            | {"preset": "fixed_params" in trial.system_attrs}
        )
    states = Counter(t.state.name for t in study.trials)
    lines = [
        f"# {NAMES[name]}: the search of {PARAMETER[name]}",
        "",
        f"Trials by state: {dict(states)}. Value: the mean over the "
        f"{search['benchmark']['val_lines']} validation lines of each line's mean over "
        "seeds 0, 1 and 2 and the four metrics (higher is better). No test line is "
        "read.",
        "",
        f"| Trial | {PARAMETER[name]} | Preset | Value | Seed 0 | Seed 1 | Seed 2 |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    summary: dict[str, Any] = {"trials": records}
    for r in sorted(records, key=lambda r: r["trial"]):
        seeds = " | ".join(f"{v:.4f}" for v in r["seeds"])
        lines.append(
            f"| {r['trial']} | {r['params'][PARAMETER[name]]:.4g} | "
            f"{'yes' if r['preset'] else ''} | {r['value']:.4f} | {seeds} |"
        )
    shown = [r for r in records if r["preset"]]
    # the first preset by its value: a preset asked again has a later number
    proposal = float(search["studies"][name]["presets"][0])
    first = [r for r in shown if r["params"][PARAMETER[name]] == proposal]
    if records and first:
        first = first[0]
        best = max(records, key=lambda r: (r["value"], -r["trial"]))
        best_preset = max(shown, key=lambda r: (r["value"], -r["trial"]))
        summary |= {
            "best": best["trial"],
            "first_preset": first["trial"],
            "best_preset": best_preset["trial"],
            "gain_over_best_preset": best["value"] - best_preset["value"],
            "gain_over_first_preset": best["value"] - first["value"],
        }
        lines += [
            "",
            f"Best trial {best['trial']} ({best['value']:.4f}); its gain over the best "
            f"preset {summary['gain_over_best_preset']:+.4f}, over the first preset "
            f"{summary['gain_over_first_preset']:+.4f}.",
        ]
    write_text(root / "search" / f"{name}.md", "\n".join(lines) + "\n")
    write_json(root / "search" / f"{name}.json", summary)


# ---------------------------------------------------------------- the report


def arm_runs(
    root: Path, base: Mapping[str, Any], search: Mapping[str, Any]
) -> dict[str, list[Job]]:
    """The three test jobs of each of the five arms, in ``CONTROLS`` + ``STUDIES``
    order."""
    selected = json.loads((root / "selected.json").read_text())
    out = {}
    for arm in CONTROLS:
        out[arm] = [run_job(root, base, arm, s, arm_config(base, arm), None, "test")
                    for s in search["seeds"]]  # fmt: skip
    for name in STUDIES:
        value = float(selected[name]["params"][PARAMETER[name]])
        out[name] = [
            run_job(root, base, name, s, arm_config(base, name, value, search),
                    selected[name]["trial"], "test")
            for s in search["seeds"]
        ]  # fmt: skip
    return out


def line_values(
    train: Mapping[str, Any], test: Mapping[str, Any], metric: str
) -> dict[str, pd.Series]:
    """One run's per-line value of ``metric`` (a metric or the mean of the four) on
    each of ``SIDES``: validation from the run's own ``metrics.json`` (the values
    that chose its trial), the test sides from ``test_metrics.json``."""
    column = "four" if metric == "four" else metric

    def side(record: Mapping[str, Any], split: str) -> pd.Series:
        table = pd.DataFrame(record["sl_lines"])
        table["four"] = table[METRICS].mean(axis=1, skipna=False)
        return table[table["split"] == split].set_index("model_id")[column]

    out = {"val": side(train, "val"), "test": side(test, "test")}
    out["test_without_geneeffect"] = out["test"][
        out["test"].index.isin(test["test_without_geneeffect"])
    ]
    return out


def seed_lines(
    trains: Sequence[Mapping[str, Any]],
    tests: Sequence[Mapping[str, Any]],
    metric: str,
) -> dict[str, pd.DataFrame]:
    """Lines x seeds of ``metric`` on each side."""
    per = [line_values(a, b, metric) for a, b in zip(trains, tests)]
    return {s: pd.concat([p[s] for p in per], axis=1) for s in SIDES}


def write_report(
    root: Path, search: Mapping[str, Any], base: Mapping[str, Any]
) -> None:
    """``report/results.md`` and ``report/tables.json``: the two protocol tables (SL
    protocol §3; the three-seed mean of each line, then the mean over lines), the
    paired differences with a line bootstrap and each seed's difference, the stage-one
    numbers of the readers, the search summary, the training diagnostics and the
    validation reading of the score groups."""
    runs = arm_runs(root, base, search)

    def read(jobs: Sequence[Job], name: str) -> list[dict[str, Any]]:
        return [json.loads((j.run_dir / name).read_text()) for j in jobs]

    tests = {a: read(jobs, "test_metrics.json") for a, jobs in runs.items()}
    trains = {a: read(jobs, "metrics.json") for a, jobs in runs.items()}
    selected = json.loads((root / "selected.json").read_text())
    reps = int(search["bootstrap"])
    tables: dict[str, Any] = {"selected": selected, "arms": {}, "contrasts": []}
    means = {}
    for arm in runs:
        means[arm] = {
            m: {
                s: t.mean(axis=1)
                for s, t in seed_lines(trains[arm], tests[arm], m).items()
            }
            for m in ["four", *METRICS]
        }
        tables["arms"][arm] = {
            m: {s: float(v.mean()) for s, v in by.items()}
            for m, by in means[arm].items()
        }
    names = {a: NAMES[a] + (
        f" ({PARAMETER[a]} {selected[a]['params'][PARAMETER[a]]:.4g}, trial "
        f"{selected[a]['trial']})" if a in selected else "") for a in runs}  # fmt: skip

    def best_of(metric: str, side: str) -> float:
        return max(tables["arms"][a][metric][side] for a in runs)

    def cell(arm: str, metric: str, side: str) -> str:
        value = tables["arms"][arm][metric][side]
        text = f"{value:.3f}"
        return f"**{text}**" if value == best_of(metric, side) else text

    lines = [
        "# SL loss comparison on benchmark v2",
        "",
        "Five objectives of the pair loss on the shared model (trial 39 of the "
        "structure "
        "search), seeds 0, 1 and 2 each, on the fixed SL split. A line's value is the "
        "mean over seeds; a table value is the mean over lines. Higher is better; the "
        "best of a column is bold. The 5 test lines without measured GeneEffect decide "
        "nothing. Test results decide nothing: validation chose every coefficient.",
        "",
        "**Table 1.** Mean of the four ranking metrics (normalized AUPRC, AUROC, "
        "recall "
        "and NDCG in the top 10%).",
        "",
        "| Objective | " + " | ".join(SIDE_NAMES[s] for s in SIDES) + " |",
        "| --- |" + " ---: |" * len(SIDES),
    ]
    for arm in runs:
        lines.append(
            f"| {names[arm]} | "
            + " | ".join(cell(arm, "four", s) for s in SIDES)
            + " |"
        )
    test_sides = ("test", "test_without_geneeffect")
    lines += [
        "",
        "**Table 2.** Each metric on the two test sets (all 16 / the 5 without "
        "measured "
        "GeneEffect).",
        "",
        "| Objective | " + " | ".join(f"{m} ({'16' if s == 'test' else '5'})"
                                     for m in METRICS for s in test_sides) + " |",
        "| --- |" + " ---: |" * (2 * len(METRICS)),
    ]  # fmt: skip
    for arm in runs:
        lines.append(
            f"| {names[arm]} | "
            + " | ".join(cell(arm, m, s) for m in METRICS for s in test_sides)
            + " |"
        )
    lines += [
        "",
        f"**Table 3.** Paired differences of the mean of the four metrics, arm minus "
        f"control: the mean over lines of the per-line difference of the three-seed "
        f"means, with a 95% percentile interval from {reps} paired resamples of the "
        "lines (not adjusted for multiple comparisons; conditional on the chosen "
        "coefficients), and each seed's difference. The first three rows are the "
        "primary contrasts.",
        "",
        "| Arm minus control | Side | Difference | 95% interval | Seed 0 | Seed 1 | "
        "Seed 2 |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    for arm, control in CONTRASTS:
        for side in SIDES:
            gap = (means[arm]["four"][side] - means[control]["four"][side]).dropna()
            low, high = line_mean_interval(gap.to_numpy(), repeats=reps, seed=0)
            arms = seed_lines(trains[arm], tests[arm], "four")[side]
            controls = seed_lines(trains[control], tests[control], "four")[side]
            seeds = [float((arms.iloc[:, k] - controls.iloc[:, k]).mean())
                     for k in range(arms.shape[1])]  # fmt: skip
            tables["contrasts"].append(
                {"arm": arm, "control": control, "side": side, "lines": len(gap),
                 "difference": float(gap.mean()), "interval": [low, high],
                 "seeds": seeds}
            )  # fmt: skip
            lines.append(
                f"| {NAMES[arm]} minus {NAMES[control]} | {SIDE_NAMES[side]} | "
                f"{gap.mean():+.4f} | [{low:+.4f}, {high:+.4f}] | "
                + " | ".join(f"{v:+.4f}" for v in seeds)
                + " |"
            )
    lines += stage_one_table(tests, names, tables)
    lines += search_summary(root, tables)
    lines += diagnostics(trains, names, tables)
    lines += score_groups(runs, names, tables)
    lines += run_records(root, runs, trains, tests, tables)
    write_text(root / "report" / "results.md", "\n".join(lines) + "\n")
    write_json(root / "report" / "tables.json", tables)


def stage_one_table(
    tests: Mapping[str, Sequence[Mapping[str, Any]]],
    names: Mapping[str, str],
    tables: dict[str, Any],
) -> list[str]:
    """The stage-one numbers of each arm's reader on the test lines with measured
    GeneEffect: the three-seed mean of each metric of ``stage_one.test``."""
    keys = [k for k, v in next(iter(tests.values()))[0]["stage_one"]["test"].items()
            if k != "lines" and isinstance(v, (int, float))]  # fmt: skip
    tables["stage_one"] = {
        a: {k: float(np.mean([t["stage_one"]["test"][k] for t in runs])) for k in keys}
        for a, runs in tests.items()
    }
    out = [
        "",
        "**Table 4.** Stage one of each arm's reader: GeneEffect on the test lines "
        "with "
        "measured GeneEffect, the mean over three seeds.",
        "",
        "| Objective | " + " | ".join(keys) + " |",
        "| --- |" + " ---: |" * len(keys),
    ]
    for arm, values in tables["stage_one"].items():
        out.append(
            f"| {names[arm]} | " + " | ".join(f"{values[k]:.4f}" for k in keys) + " |"
        )
    return out


def search_summary(root: Path, tables: dict[str, Any]) -> list[str]:
    """Each study's chosen, best preset and first preset values, against the
    controls' validation value (the same three-seed mean of the four metrics)."""
    out = [
        "",
        "**Table 5.** The searches on validation (three-seed mean of the four metrics, "
        "17 lines). The first preset is the originally proposed strength.",
        "",
        "| Study | Chosen trial | Chosen value | Best preset | First preset | Gain "
        "over "
        "best preset | Gain over first preset |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tables["search"] = {}
    for name in STUDIES:
        summary = json.loads((root / "search" / f"{name}.json").read_text())
        records = {r["trial"]: r for r in summary["trials"]}
        first = records[summary["first_preset"]]
        best_preset = records[summary["best_preset"]]
        best = records[summary["best"]]
        tables["search"][name] = summary
        out.append(
            f"| {NAMES[name]} | {best['trial']} | {best['value']:.4f} | "
            f"{best_preset['value']:.4f} | {first['value']:.4f} | "
            f"{summary['gain_over_best_preset']:+.4f} | "
            f"{summary['gain_over_first_preset']:+.4f} |"
        )
    controls = " and ".join(
        f"{NAMES[a]} {tables['arms'][a]['four']['val']:.4f}" for a in CONTROLS
    )
    out += ["", f"The controls on validation: {controls}."]
    return out


def diagnostics(
    trains: Mapping[str, Sequence[Mapping[str, Any]]],
    names: Mapping[str, str],
    tables: dict[str, Any],
) -> list[str]:
    """Training telemetry of seed 0 of each arm (it selects nothing): the score
    coverage and mean target and weight of the training rows by class (all lines and
    HAP1); for the ordinal term, its comparisons, the rows in a comparison by class,
    the visits without one and the mean loss parts in each phase (all lines and
    HAP1); the steps, seconds and peak memory of each run and whether the first draw
    of the frozen phase is the same for every arm at one seed."""
    out = [
        "",
        "**Table 6.** Training rows of seed 0 by class: rows, the share with a score, "
        "the mean target and the mean weight of the pair loss (all training lines; "
        "HAP1 alone).",
        "",
        "| Objective | Class | Rows | Scored | Mean target | Mean weight | HAP1 rows | "
        "HAP1 scored | HAP1 mean target | HAP1 mean weight |",
        "| --- | --- |" + " ---: |" * 8,
    ]
    tables["diagnostics"] = {}
    for arm, runs in trains.items():
        values = runs[0]["score_values"]
        study = pd.DataFrame(values["by_study"])
        line = pd.DataFrame(values["by_line"])
        record = {}
        for label in (1, 0):
            mine = study[study["label"] == label]
            hap1 = line[(line["label"] == label) & (line["model_id"] == HAP1)]

            def summary(part: pd.DataFrame) -> dict[str, float]:
                rows = int(part["rows"].sum())
                if not rows:
                    return {"rows": 0} | dict.fromkeys(
                        ("scored", "mean_target", "mean_weight"), math.nan
                    )
                return {
                    "rows": rows,
                    "scored": float(part["scored"].sum() / rows),
                    "mean_target": float((part["mean_target"] * part["rows"]).sum())
                    / rows,
                    "mean_weight": float((part["mean_weight"] * part["rows"]).sum())
                    / rows,
                }

            record[label] = {"all": summary(mine), "hap1": summary(hap1),
                             "by_study": mine.to_dict("records")}  # fmt: skip
            a, h = record[label]["all"], record[label]["hap1"]
            out.append(
                f"| {names[arm]} | {'SL' if label else 'not SL'} | {a['rows']} | "
                f"{a['scored']:.3f} | {a['mean_target']:.4f} | {a['mean_weight']:.4f} "
                "| "
                f"{h['rows']} | {h['scored']:.3f} | {h['mean_target']:.4f} | "
                f"{h['mean_weight']:.4f} |"
            )
        tables["diagnostics"][arm] = {"coverage": record}
    ordinal = trains["ordinal_bce"]
    out += [
        "",
        "**Table 7.** The ordinal term in training (each seed, each phase): "
        "comparisons "
        "per visit, the share of the sampled rows of each class in a comparison, the "
        "share of visits without a comparison, and the mean cross-entropy and ordinal "
        "term of a visit. A screen with one sampled row of a class has no comparison "
        "in that class: there the loss is the cross-entropy alone.",
        "",
        "| Seed | Phase | Lines | Comparisons per visit | SL rows in one | Not-SL rows "
        "in one | Visits without one | Cross-entropy | Ordinal term |",
        "| ---: | --- | --- |" + " ---: |" * 6,
    ]
    tables["diagnostics"]["ordinal_bce"]["phases"] = []
    for seed, run in enumerate(ordinal):
        for phase in run["phases"]:
            hap1 = phase["lines"][HAP1] if HAP1 in phase["lines"] else None
            for who, totals in (("all", phase_totals(phase)), ("HAP1", hap1)):
                if not totals:
                    continue
                called, other = totals["called"], totals["rows"] - totals["called"]
                row = {
                    "seed": seed, "phase": phase["phase"], "lines": who,
                    "comparisons": totals["comparisons"] / totals["visits"],
                    "used_called": totals["used_called"] / max(called, 1),
                    "used_not_called": totals["used_not_called"] / max(other, 1),
                    "empty": totals["empty_visits"] / totals["visits"],
                    "bce": totals["bce"], "ordinal": totals["ordinal"],
                }  # fmt: skip
                tables["diagnostics"]["ordinal_bce"]["phases"].append(row)
                out.append(
                    f"| {seed} | {row['phase']} | {who} | {row['comparisons']:.1f} | "
                    f"{row['used_called']:.3f} | {row['used_not_called']:.3f} | "
                    f"{row['empty']:.3f} | {row['bce']:.4f} | {row['ordinal']:.4f} |"
                )
    out += [
        "",
        "**Table 8.** Runs: steps of the two phases, hours, peak GPU memory and the "
        "first draw of the frozen phase (one letter for each distinct digest at a "
        "seed: "
        "the same letter, the same sampled rows).",
        "",
        "| Objective | Seed | Frozen steps | Whole-model steps | Chosen phase | Hours "
        "| "
        "Peak GiB | First draw |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    digests: dict[int, dict[str, str]] = {}
    for arm, runs in trains.items():
        for seed, run in enumerate(runs):
            digest = run["phases"][0]["first_draw"]
            letters = digests.setdefault(seed, {})
            letter = letters.setdefault(digest, "ABCDE"[len(letters)])
            peak = run["resources"]["peak_memory_gib"]
            out.append(
                f"| {names[arm]} | {seed} | {run['phases'][0]['steps']} | "
                f"{sum(p['steps'] for p in run['phases'][1:])} | "
                f"{run['phases'][run['chosen_phase']]['phase']} | "
                f"{run['resources']['seconds'] / 3600:.2f} | "
                f"{'-' if peak is None else f'{peak:.1f}'} | {letter} |"
            )
    tables["diagnostics"]["same_first_draw"] = all(
        len(d) == 1 for d in digests.values()
    )
    return out


def phase_totals(phase: Mapping[str, Any]) -> dict[str, Any] | None:
    """The ``visit_totals`` of a phase summed over its lines (the means weighted by
    the visits)."""
    parts = list(phase["lines"].values())
    if not parts or "comparisons" not in parts[0]:
        return None
    visits = sum(p["visits"] for p in parts)
    out = {k: sum(p[k] for p in parts) for k in
           ("visits", "rows", "called", "comparisons", "used_called", "used_not_called",
            "empty_visits")}  # fmt: skip
    for key in ("bce", "ordinal"):
        out[key] = sum(p[key] * p["visits"] for p in parts) / visits
    return out


def score_groups(
    runs: Mapping[str, Sequence[Job]], names: Mapping[str, str], tables: dict[str, Any]
) -> list[str]:
    """The reading of the score groups on validation, for interpretation only: in
    each validation screen (genetic, both classes) the oriented score and class
    percentile q from the validation rows alone (``screen_oriented_z``; training
    values do not change); the SL rows split at q 0.5 and the other rows at q 0.95
    (upper: above). For each group, the share of its rows in the top 10% of the
    whole screen (with the benchmark's tie credit) and the Spearman correlation of
    the model's logits with the oriented score inside each class; screens, then
    studies, then lines, then seeds within a line, then lines. Rows without a score
    and undefined correlations are counted, not scored."""
    out = [
        "",
        "**Table 9.** Validation score groups (interpretation only; higher ordinal "
        "agreement alone does not show a better binary ranking). Share in the top 10% "
        "of the screen, and within-class Spearman of the logits with the oriented "
        "score.",
        "",
        "| Objective | SL upper | SL lower | Not-SL upper | Not-SL lower | Spearman "
        "SL | "
        "Spearman not SL | Rows without score | Undefined correlations |",
        "| --- |" + " ---: |" * 8,
    ]
    tables["score_groups"] = {}
    for arm, jobs in runs.items():
        seeds = [
            group_reading(pd.read_parquet(j.run_dir / "scores" / VALIDATION_ROWS))
            for j in jobs
        ]
        frame = pd.concat([s["lines"] for s in seeds]).groupby(level=0).mean()
        values = frame.mean().to_dict()
        record = values | {
            "missing": seeds[0]["missing"],
            "undefined": int(np.mean([s["undefined"] for s in seeds])),
        }
        tables["score_groups"][arm] = record
        out.append(
            f"| {names[arm]} | "
            + " | ".join(f"{values[k]:.3f}" for k in READINGS)
            + f" | {record['missing']} | {record['undefined']} |"
        )
    return out


def group_reading(rows: pd.DataFrame) -> dict[str, Any]:
    """``score_groups`` of one run's validation rows (``validation_rows.parquet``):
    lines x readings, the rows without a score and the undefined correlations."""
    rows = rows[rows["condition"] == HEADLINE].reset_index(drop=True)
    both = rows.groupby("list_id")["label"].transform("nunique") == 2
    rows = rows[both].reset_index(drop=True)
    z = screen_oriented_z(rows, np.ones(len(rows), dtype=bool))
    rows = rows.assign(z=z, q=percentile_of(rows, z))
    groups = {
        "pos_upper": (rows["label"] == 1) & (rows["q"] > 0.5),
        "pos_lower": (rows["label"] == 1) & (rows["q"] <= 0.5),
        "neg_upper": (rows["label"] == 0) & (rows["q"] > 0.95),
        "neg_lower": (rows["label"] == 0) & (rows["q"] <= 0.95),
    }
    screens, undefined = [], 0
    for (study, line, _), screen in rows.groupby(["study_id", "model_id", "list_id"]):
        logit = screen["logit"].to_numpy()
        record = {"study_id": study, "model_id": line}
        for name, member in groups.items():
            inside = member.loc[screen.index].to_numpy()
            if inside.any():
                credit = positive_ranks(inside, logit)[0]
                record[name] = float(credit.sum() / inside.sum())
        for name, label in (("rho_pos", 1), ("rho_neg", 0)):
            part = screen[(screen["label"] == label) & np.isfinite(screen["z"])]
            if part["z"].nunique() > 1 and part["logit"].nunique() > 1:
                record[name] = float(part["logit"].corr(part["z"], method="spearman"))
            else:
                undefined += 1
        screens.append(record)
    table = pd.DataFrame(screens)
    lines = table.groupby(["model_id", "study_id"]).mean().groupby(level=0).mean()
    lines = lines.reindex(columns=list(READINGS))
    return {
        "lines": lines,
        "missing": int(rows["z"].isna().sum()),
        "undefined": undefined,
    }


def run_records(
    root: Path,
    runs: Mapping[str, Sequence[Job]],
    trains: Mapping[str, Sequence[Mapping[str, Any]]],
    tests: Mapping[str, Sequence[Mapping[str, Any]]],
    tables: dict[str, Any],
) -> list[str]:
    """The provenance: the benchmark record, the rows each run read by side with the
    rows it dropped and its training rows (the same in every run, or each count
    listed), the code revisions and split digests, the run ids and the reproduced
    validation metrics."""
    benchmark = json.loads((root / "benchmark.json").read_text())
    counts = {
        a: [json.dumps([t["counts"]["rows"], t["counts"]["training_rows"]],
                       sort_keys=True) for t in r]
        for a, r in trains.items()
    }  # fmt: skip
    same = len({c for v in counts.values() for c in v}) == 1
    origins = {
        json.dumps(t["provenance"], sort_keys=True)
        for r in (*trains.values(), *tests.values()) for t in r
    }  # fmt: skip
    worst = max(
        abs(v) for r in tests.values() for t in r for v in t["reproduced"].values()
    )
    tables["provenance"] = {
        "benchmark": benchmark,
        "same_rows": same,
        "rows": counts,
        "provenance": sorted(map(json.loads, origins), key=str),
        "largest_reproduced_difference": worst,
        "runs": {a: [j.run_id for j in r] for a, r in runs.items()},
    }
    rows = next(iter(trains.values()))[0]["counts"]["rows"]
    differ = "NOT the same in every run (see tables.json)"
    return [
        "",
        "## Provenance",
        "",
        f"Labels `{benchmark['labels']}` (sha256 "
        f"`{benchmark['labels_sha256'][:16]}…`): "
        f"{benchmark['rows']:,} rows, {benchmark['screens']} screens, "
        f"{benchmark['lines']} lines; split `{benchmark['split']}`; checks "
        f"{benchmark['checks']}. Rows read by side (and dropped): {rows}; "
        f"{'the same in every run' if same else differ}. Code revisions and split "
        f"digests of the runs: {len(origins)} "
        f"({'one' if len(origins) == 1 else 'MORE THAN ONE, see tables.json'}). "
        "Largest difference of a "
        f"validation metric when a checkpoint was scored again: {worst:.2e}. Run "
        "ids: `tables.json`.",
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--gpus", required=True, help="one run for each, e.g. 0,1,2,3")
    args = parser.parse_args(argv)
    search, base = load_search(args.config)
    root = Path(base["output_root"]) / "loss_search" / args.config.stem
    root.mkdir(parents=True, exist_ok=True)
    with study_lock(root):
        write_benchmark(root, search, base)
    left = work(root, search, base, args.gpus.split(","))
    print(f"SL loss comparison: {root} ({left} jobs left after failures)", flush=True)
    return 1 if left else 0


if __name__ == "__main__":
    raise SystemExit(main())
