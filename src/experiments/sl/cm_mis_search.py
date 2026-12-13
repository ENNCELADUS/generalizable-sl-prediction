"""An adaptive Optuna search of the CM-MIS sampler's budgets in SL stage two (design
``docs/specs/2026-12-13-coverage-macro-mis-sampler.md``) on the default model and
the fixed SL split.

The config (``kind: sl_cm_mis_search``) names the ``base`` config of
``src.experiments.sl.embedding`` (the default, with the evidence-weighted binary
cross-entropy), the ``trials`` to complete, TPE's ``startup_trials`` and
``sampler_seed``, the ``workers`` that run at one time, the ``val_lines``, the
positive ``batch`` (``b_cov = batch - b_mac``), the ``fixed`` budgets (``b_blk``,
``l_cov``, ``k_total``, ``tau``, ``stratified_negatives``, ``confidence_weighted``;
``l_max = l_cov + l_mac``), the ``space`` of ``b_mac``, ``l_mac`` and ``k_blk``, the
``presets`` (the first trials) and the W&B ``wandb`` project. A trial's config is
the base with that ``stage_two.cm_mis`` alone (``trial_config``); every other key,
the seed 0, the stage-one training and the step budget are the base's.

The sampler is TPE (``multivariate``, ``constant_liar``, no pruning). A trial is
asked when a worker's GPU is free; after the ``startup_trials`` non-failed trials,
no trial is asked until they all have a value, so TPE reads them all. A suggestion
equal to a trial that did not fail is told failed (``duplicate_of``) and asked
again; no suggestion is changed. A trial's value is the validation mean of the four
metrics (``loss_search.trial_value`` at one seed). A run is ``sl-embedding
--validation-only --wandb``: no test row is scored, and it keeps ``best.pt``.

Output: ``<output_root>/cm_mis_search/<config stem>/``: ``journal.log`` (Optuna),
``configs/`` and ``logs/`` of the runs, ``trials/`` (each told or failed trial with its
value, steps, seconds and memory), ``leaderboard.json`` and ``.md``, ``preflight.json``.
Workers share the study through ``loss_search.study_lock`` and claims with
heartbeats, so a stopped worker that starts again goes on where the study stands."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from src.data.io import write_json, write_text
from src.experiments.config import read_yaml, require_keys
from src.experiments.sl.embedding import load_config
from src.experiments.sl.loss_search import (
    ATTEMPTS,
    HEARTBEAT,
    Job,
    heartbeat,
    launch,
    live_claims,
    study_lock,
    trial_value,
)

KIND = "sl_cm_mis_search"
STUDY = "cm_mis"
PARAMS = ("b_mac", "l_mac", "k_blk")
FIXED = {"b_blk", "l_cov", "k_total", "tau", "stratified_negatives",
         "confidence_weighted"}  # fmt: skip
#: Asks of one free GPU before the search stops on duplicates alone.
DUPLICATE_ASKS = 50
#: Trials that failed (not duplicates) before the search asks no more.
FAILED_TRIALS = 6


def load_search(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The search config and its base config; each preset and both ends of the space
    must make a valid config."""
    search = read_yaml(path)
    require_keys(
        search,
        {"kind", "base", "trials", "startup_trials", "sampler_seed", "workers",
         "val_lines", "batch", "fixed", "space", "presets", "wandb"},
        "config",
    )  # fmt: skip
    if search["kind"] != KIND:
        raise ValueError(f"{path} is a {search['kind']} config")
    require_keys(search["fixed"], FIXED, "fixed")
    require_keys(search["space"], set(PARAMS), "space")
    for name in ("b_mac", "k_blk"):
        require_keys(search["space"][name], {"low", "high", "step"}, f"space.{name}")
    base = load_config(Path(search["base"]))
    if base["stage_two"]["cm_mis"] is not None:
        raise ValueError("the base has no stage_two.cm_mis")
    space = search["space"]
    corners = [
        {"b_mac": b, "l_mac": blocks, "k_blk": k}
        for b in (space["b_mac"]["low"], space["b_mac"]["high"])
        for blocks in space["l_mac"]
        for k in (space["k_blk"]["low"], space["k_blk"]["high"])
    ]  # fmt: skip
    for params in [*search["presets"], *corners]:
        require_keys(params, set(PARAMS), "presets")
        if not in_space(params, space):
            raise ValueError(f"a preset is outside the space: {params}")
        trial_config(base, search, params)  # its CM-MIS checks
    return search, base


def in_space(params: Mapping[str, int], space: Mapping[str, Any]) -> bool:
    def on_grid(value: int, spec: Mapping[str, int]) -> bool:
        low, high, step = spec["low"], spec["high"], spec["step"]
        return low <= value <= high and (value - low) % step == 0

    return (
        on_grid(params["b_mac"], space["b_mac"])
        and params["l_mac"] in space["l_mac"]
        and on_grid(params["k_blk"], space["k_blk"])
    )


def cm_mis_spec(search: Mapping[str, Any], params: Mapping[str, int]) -> dict:
    fixed = search["fixed"]
    return {
        "b_cov": int(search["batch"]) - int(params["b_mac"]),
        "b_mac": int(params["b_mac"]),
        "b_blk": int(fixed["b_blk"]),
        "l_cov": int(fixed["l_cov"]),
        "l_mac": int(params["l_mac"]),
        "l_max": int(fixed["l_cov"]) + int(params["l_mac"]),
        "k_blk": int(params["k_blk"]),
        "k_total": int(fixed["k_total"]),
        "tau": float(fixed["tau"]),
        "stratified_negatives": bool(fixed["stratified_negatives"]),
        "confidence_weighted": bool(fixed["confidence_weighted"]),
    }


def trial_config(
    base: Mapping[str, Any], search: Mapping[str, Any], params: Mapping[str, int]
) -> dict[str, Any]:
    """The base with ``stage_two.cm_mis`` of ``params`` at seed 0, checked as a config
    of ``sl-embedding`` (``load_config``)."""
    config = json.loads(json.dumps(base))
    config["stage_two"]["cm_mis"] = cm_mis_spec(search, params)
    config["seed"] = 0
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    try:
        load_config(Path(handle.name))
    finally:
        os.unlink(handle.name)
    return config


@dataclass(frozen=True)
class TrialJob(Job):
    """The ``sl-embedding --validation-only`` run of a trial, logged to W&B."""

    project: str = ""
    group: str = ""

    def command(self) -> list[str]:
        return [
            *super().command(),
            "--wandb",
            self.project,
            "--wandb-group",
            self.group,
        ]


def trial_job(
    root: Path,
    base: Mapping[str, Any],
    search: Mapping[str, Any],
    trial: optuna.trial.FrozenTrial,
) -> TrialJob:
    """The job of a trial; its config file is written once and must not change."""
    rid = f"{root.name}_trial{trial.number:02d}"
    path = root / "configs" / f"{rid}.yaml"
    params = {k: int(trial.params[k]) for k in PARAMS}
    text = yaml.safe_dump(trial_config(base, search, params), sort_keys=False)
    if path.is_file():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"{path} holds another config")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    run_dir = Path(base["output_root"]) / base["task"] / rid
    return TrialJob(rid, path, "train", run_dir, str(search["wandb"]), root.name)


def sampler(root: Path, search: Mapping[str, Any]) -> optuna.samplers.TPESampler:
    """TPE with its random streams where the study's last ask left them
    (``sampler.json``): the asks are one seeded stream whichever worker asks."""
    out = optuna.samplers.TPESampler(
        n_startup_trials=int(search["startup_trials"]),
        seed=int(search["sampler_seed"]),
        multivariate=True,
        constant_liar=True,
    )
    path = root / "sampler.json"
    if path.is_file():
        for rng, state in zip(streams(out), json.loads(path.read_text())):
            kind, keys, pos, gauss, cached = state
            rng.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, gauss, cached))
    return out


def streams(tpe: optuna.samplers.TPESampler) -> list[np.random.RandomState]:
    return [tpe._rng.rng, tpe._random_sampler._rng.rng]


def save_sampler(root: Path, tpe: optuna.samplers.TPESampler) -> None:
    states = []
    for rng in streams(tpe):
        kind, keys, pos, gauss, cached = rng.get_state()
        states.append([kind, keys.tolist(), int(pos), int(gauss), float(cached)])
    write_json(root / "sampler.json", states)


def bind_study(root: Path, search: Mapping[str, Any], base: Mapping[str, Any]) -> None:
    """``study.json`` holds the search config and base config of the study's first
    start; a later start with another one stops (no study of two experiments)."""
    path = root / "study.json"
    record = json.loads(json.dumps({"search": search, "base": base}))
    if path.is_file():
        if json.loads(path.read_text()) != record:
            raise ValueError(f"{root} is a study of another config ({path})")
    else:
        write_json(path, record)


def open_study(root: Path, search: Mapping[str, Any]) -> optuna.Study:
    """The study; until a trial that is not a preset is asked, each preset that no
    live trial holds (a new study, a stop between two enqueues, a preset asked and
    failed) is enqueued again, in the order of the config."""
    study = optuna.create_study(
        study_name=STUDY,
        storage=JournalStorage(JournalFileBackend(str(root / "journal.log"))),
        direction="maximize",
        load_if_exists=True,
        sampler=sampler(root, search),
    )
    live = [t for t in study.trials if t.state != TrialState.FAIL]
    if all("fixed_params" in t.system_attrs for t in live):
        held = Counter(
            tuple(int(t.system_attrs["fixed_params"][k]) for k in PARAMS) for t in live
        )
        for params in search["presets"]:
            key = tuple(int(params[k]) for k in PARAMS)
            if held[key]:
                held[key] -= 1
            else:
                study.enqueue_trial({k: int(params[k]) for k in PARAMS})
    return study


def key_of(trial: optuna.trial.FrozenTrial) -> tuple[int, ...]:
    return tuple(int(trial.params[k]) for k in PARAMS)


def suggest(trial: optuna.Trial, space: Mapping[str, Any]) -> None:
    for name in ("b_mac", "k_blk"):
        spec = space[name]
        trial.suggest_int(name, spec["low"], spec["high"], step=spec["step"])
    trial.suggest_categorical("l_mac", list(space["l_mac"]))


def ask(root: Path, study: optuna.Study, search: Mapping[str, Any]) -> bool:
    """One new trial that no live trial (running, told, waiting) holds; a duplicate
    suggestion is told failed with ``duplicate_of``. False: only duplicates."""
    for _ in range(DUPLICATE_ASKS):
        study.sampler = sampler(root, search)
        trial = study.ask()
        suggest(trial, search["space"])
        save_sampler(root, study.sampler)
        held = {
            key_of(t): t.number for t in study.get_trials(deepcopy=False)
            if t.number != trial.number and t.state != TrialState.FAIL
            and set(PARAMS) <= set(t.params)
        }  # fmt: skip
        mine = tuple(int(trial.params[k]) for k in PARAMS)
        if mine not in held:
            return True
        trial.set_user_attr("duplicate_of", held[mine])
        study.tell(trial.number, state=TrialState.FAIL)
    return False


def trial_record(
    job: Job,
    trial: optuna.trial.FrozenTrial,
    metrics: Mapping[str, Any],
    search: Mapping[str, Any],
) -> dict[str, Any]:
    value, by_line = trial_value([metrics], int(search["val_lines"]))
    phases = metrics["phases"]
    return {
        "trial": trial.number, "params": trial.params,
        "cm_mis": cm_mis_spec(search, trial.params),
        "value": value, "run": job.run_id, "lines": by_line["lines"],
        "val": metrics["sl"]["val"], "chosen_phase": metrics["chosen_phase"],
        "steps": sum(p["steps"] for p in phases),
        "phase_seconds": sum(p["seconds"] for p in phases),
        "seconds": metrics["resources"]["seconds"],
        "peak_memory_gib": metrics["resources"]["peak_memory_gib"],
        "stage_one_digest": metrics["stage_one_digest"],
        "best_pt_sha256": metrics["provenance"]["best_pt_sha256"],
        # None: no phase finished a coverage pass, so none was checked
        "passes_exactly_once": None
        if not (checked := [p["cm_mis"]["passes_exactly_once"] for p in phases
                            if "cm_mis" in p
                            and p["cm_mis"]["passes_exactly_once"] is not None])
        else all(checked),
        "coverage_passes": sum(
            len(p["cm_mis"]["passes"]) for p in phases if "cm_mis" in p
        ),
    }  # fmt: skip


def plan(
    root: Path,
    search: Mapping[str, Any],
    base: Mapping[str, Any],
    failed: Mapping[str, int],
) -> tuple[list[TrialJob], bool]:
    """Under the study's lock: tells each running trial whose run finished (or failed
    ``ATTEMPTS`` times, with the tail of its log), asks new trials up to ``workers``
    running, and returns the jobs of the running trials and whether the study has
    its ``trials``."""
    study = open_study(root, search)
    goal, startup = int(search["trials"]), int(search["startup_trials"])
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        if not set(PARAMS) <= set(trial.params):  # asked, stopped before suggest
            study.tell(trial.number, state=TrialState.FAIL)
            continue
        earlier = {
            key_of(t): t.number for t in study.get_trials(deepcopy=False)
            if t.number < trial.number and t.state != TrialState.FAIL
            and set(PARAMS) <= set(t.params)
        }  # fmt: skip
        if key_of(trial) in earlier:  # a duplicate left by a stop inside ``ask``
            optuna.Trial(study, trial._trial_id).set_user_attr(
                "duplicate_of", earlier[key_of(trial)]
            )
            study.tell(trial.number, state=TrialState.FAIL)
            continue
        job = trial_job(root, base, search, trial)
        if job.done:
            metrics = json.loads((job.run_dir / "metrics.json").read_text())
            record = trial_record(job, trial, metrics, search)
            write_json(root / "trials" / f"trial{trial.number:02d}.json", record)
            study.tell(trial.number, record["value"])
        elif failed.get(job.key, 0) >= ATTEMPTS:
            log = root / "logs" / f"{job.key}.log"
            tail = log.read_text(errors="replace").splitlines()[-40:]
            write_json(root / "trials" / f"trial{trial.number:02d}.json",
                       {"trial": trial.number, "params": trial.params,
                        "failed": True, "log_tail": tail})  # fmt: skip
            study.tell(trial.number, state=TrialState.FAIL)

    def count(*states: TrialState) -> int:
        return len(study.get_trials(deepcopy=False, states=states))

    failures = sum(
        "duplicate_of" not in t.user_attrs
        for t in study.get_trials(deepcopy=False, states=(TrialState.FAIL,))
        if set(PARAMS) <= set(t.params)
    )
    while failures < FAILED_TRIALS:
        done = count(TrialState.COMPLETE)
        running = count(TrialState.RUNNING)
        if done + running >= goal or running >= int(search["workers"]):
            break
        # TPE starts on every startup trial's value
        if done + running >= startup and done < startup:
            break
        if not ask(root, study, search):
            print("stopped: only duplicate suggestions", flush=True)
            break
    write_leaderboard(root, study)
    jobs = [
        trial_job(root, base, search, t)
        for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))
    ]
    return [j for j in jobs if not j.done], count(TrialState.COMPLETE) >= goal


def write_leaderboard(root: Path, study: optuna.Study) -> None:
    rows = []
    for trial in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
        record = json.loads(
            (root / "trials" / f"trial{trial.number:02d}.json").read_text()
        )
        rows.append(
            {
                k: record[k]
                for k in (
                    "trial",
                    "params",
                    "value",
                    "steps",
                    "seconds",
                    "peak_memory_gib",
                    "passes_exactly_once",
                )
            }
            | {"preset": "fixed_params" in trial.system_attrs}
        )
    rows.sort(key=lambda r: (-r["value"], r["trial"]))
    states = Counter(t.state.name for t in study.trials)
    duplicates = sum("duplicate_of" in t.user_attrs for t in study.trials)
    write_json(
        root / "leaderboard.json",
        {"states": states, "duplicates": duplicates, "trials": rows},
    )
    lines = [
        f"CM-MIS search: {dict(states)} ({duplicates} duplicate suggestions told "
        "failed). Value: validation mean of the four metrics.", "",
        "| Rank | Trial | b_mac | l_mac | k_blk | Value | Steps | Minutes | GiB |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]  # fmt: skip
    for rank, r in enumerate(rows, 1):
        p = r["params"]
        lines.append(
            f"| {rank} | {r['trial']}{' (preset)' if r['preset'] else ''} | "
            f"{p['b_mac']} | {p['l_mac']} | {p['k_blk']} | {r['value']:.4f} | "
            f"{r['steps']} | {r['seconds'] / 60:.1f} | {r['peak_memory_gib']:.1f} |"
        )
    write_text(root / "leaderboard.md", "\n".join(lines) + "\n")


def work(
    root: Path,
    search: Mapping[str, Any],
    base: Mapping[str, Any],
    gpus: Sequence[str],
    poll: float = 20.0,
    start: Any = launch,
) -> int:
    """One worker: runs the jobs of ``plan`` on its free GPUs until the study has its
    trials and no run is left; returns the jobs left after failures."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    worker = uuid.uuid4().hex[:12]
    (root / "claims").mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    heartbeat(root, worker)

    def beat() -> None:
        while not stop.wait(HEARTBEAT):
            heartbeat(root, worker)

    threading.Thread(target=beat, daemon=True).start()
    running: dict[Any, tuple[str, Job, Any]] = {}
    free = list(gpus)
    attempts = root / "attempts.json"  # failed attempts of each job, of every worker
    try:
        while True:
            with study_lock(root):
                failed = Counter(
                    json.loads(attempts.read_text()) if attempts.is_file() else {}
                )
                for process in [p for p in running if p.poll() is not None]:
                    gpu, job, handle = running.pop(process)
                    handle.close()
                    free.append(gpu)
                    claim = root / "claims" / f"{job.key}.claim"
                    if claim.is_file() and claim.read_text().strip() == worker:
                        claim.unlink()
                    if process.returncode != 0 or not job.done:
                        failed[job.key] += 1
                        print(f"FAILED {job.key} ({failed[job.key]} of {ATTEMPTS})",
                              flush=True)  # fmt: skip
                    else:
                        print(f"done {job.key}", flush=True)
                write_json(attempts, dict(failed))
                jobs, finished = plan(root, search, base, failed)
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
            if finished and not running:
                return 0
            if not running and not claims and not jobs and not finished:
                print("stopped: no trial to run", flush=True)
                return 1
            time.sleep(poll)
    finally:
        stop.set()


def preflight(
    root: Path, search: Mapping[str, Any], base: Mapping[str, Any], device: str
) -> dict[str, Any]:
    """Before the search, on the real training rows: one coverage pass of the
    sampler and its negative draws at every ``b_mac`` of the space (packing under
    ``l_cov``, ``k_total`` above the active screens, the MIS bound), then a few
    whole-model steps and a validation at the space's largest budgets for the peak
    GPU memory. Writes ``preflight.json``."""
    import torch

    from src.data.cm_mis import CMMISBatchSampler, CMMISCollator, CMMISConfig
    from src.experiments.sl import embedding

    space = search["space"]
    largest = {"b_mac": space["b_mac"]["high"], "l_mac": max(space["l_mac"]),
               "k_blk": space["k_blk"]["high"]}  # fmt: skip
    config = trial_config(base, search, largest)
    torch.manual_seed(0)
    data, *_ = embedding.load_data(config, torch.device(device))
    pairs = embedding.pair_rows(data, config)
    dataset = pairs.cm_mis
    out: dict[str, Any] = {"positives": dataset.N, "screens": len(dataset.screens),
                           "lines": dataset.C, "packing": []}  # fmt: skip
    b = space["b_mac"]
    for b_mac in range(b["low"], b["high"] + 1, b["step"]):
        for l_mac in space["l_mac"]:
            spec = cm_mis_spec(search, {"b_mac": b_mac, "l_mac": l_mac,
                                        "k_blk": space["k_blk"]["high"]})  # fmt: skip
            dataset.config = CMMISConfig(**spec)
            plans = list(CMMISBatchSampler(dataset, torch.Generator().manual_seed(0)))
            collate = CMMISCollator(dataset, torch.Generator().manual_seed(1))
            negatives = [len(collate(dataset[p]).neg_ids) for p in plans[:50]]
            out["packing"].append({
                "b_mac": b_mac, "l_mac": l_mac, "b_cov": spec["b_cov"],
                "steps_per_pass": len(plans),
                "lines_max": max(len(p.entities) for p in plans),
                "screens_max": max(len(p.screens) for p in plans),
                "mis_weight_max": max(float(p.mis_weights.max()) for p in plans),
                "bound": 1 / (1 - spec["b_cov"] / (spec["b_cov"] + b_mac)),
                "negatives_max": max(negatives),
            })  # fmt: skip
            print(out["packing"][-1], flush=True)
    dataset.config = CMMISConfig(**config["stage_two"]["cm_mis"])
    probe = json.loads(json.dumps(config))
    probe["stage_two"] |= {"max_epochs": 1, "steps_per_epoch": 20}
    model = embedding.build_model(probe, data)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    embedding.fit_pairs(
        model, data, pairs, probe, torch.Generator().manual_seed(0), 1.0
    )
    out["memory_probe"] = {
        "params": largest, "steps": 20, "seconds": time.monotonic() - started,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "device_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
    }  # fmt: skip
    write_json(root / "preflight.json", out)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--gpus", help="one run for each, e.g. 0,1,2,3")
    parser.add_argument(
        "--preflight", action="store_true",
        help="check packing and memory on one GPU; no trial",
    )  # fmt: skip
    args = parser.parse_args(argv)
    search, base = load_search(args.config)
    root = Path(base["output_root"]) / "cm_mis_search" / args.config.stem
    root.mkdir(parents=True, exist_ok=True)
    with study_lock(root):
        bind_study(root, search, base)
    if args.preflight:
        import logging

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
        print(json.dumps(preflight(root, search, base, "cuda")["memory_probe"]))
        return 0
    if not args.gpus:
        parser.error("--gpus is needed for a worker")
    os.environ.setdefault("WANDB_MODE", "offline")
    os.environ.setdefault("WANDB_SILENT", "true")
    left = work(root, search, base, args.gpus.split(","))
    print(f"CM-MIS search: {root} ({left} left after failures)", flush=True)
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
