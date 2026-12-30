"""A search of the SL model's hyperparameters with Optuna, scored by a
cross-validation over cell lines (SL protocol §22).

The search config (``kind: sl_search``) names a ``base`` config of
``src.experiments.sl.embedding``, the number of ``folds``, the number of
``startup_trials`` (the finished trials before TPE: until then a trial is a random
draw) and the ``space``: a mapping
from a dotted name of the base config (``stage_two.learning_rate``; a number for a
place in a list, ``stage_two.geneeffect_weights.0``) to ``{low, high, log}`` (a
number) or ``{choices}``.

The ``base`` can also be a config of the unified study (``kind: sl_unified``,
``src.experiments.sl.unified``). A name is then of that config's SL base config or,
under ``unified.``, of its arm (``unified.encoders.gene_layers``), and a run is one
of ``sl-unified --fit-only``: it ends after the fit, with no scoring step and no
test row. A trial's fold has two files: the SL base config with the trial's
values (``<run id>_base.yaml``) and the unified config that names it.

A fold is a split file (``fold_splits``). The lines of the base's split with a
labelled SL row on its training and validation sides are dealt into the folds, the
lines of one patient together. In fold ``k`` its lines are the validation side and
every other line of the two sides trains; the test side does not change and no test
number is read. A bulk-only line of a held-out line's patient is excluded from the
fold. A trial is one run of ``sl-embedding`` for each fold, unchanged: the run selects
its epoch and phase on the fold's held-out lines. The value of a trial is the mean
over the folds of the mean of the four metrics (``METRICS``) on the held-out lines.

With ``folds: 1`` there is no cross-validation: a trial is one run on the base's own
split, and its value is of the validation side of that split.

Unified searches append ``_line_study`` to the config stem to isolate the journal.
The study is ``<output_root>/search/<config stem>/``: ``journal.log`` (Optuna's
storage; every worker of the study reads and writes it), ``fold<k>_split.json``,
``configs/`` and ``logs/`` of the fold runs, ``results.md`` (every finished trial with
the trained weights of its model, and the mean of the trials at each choice of a
name) and
``best.yaml`` (the base config with the best trial's values, on the base's own
split; of a unified base, the unified config and its SL base config
``best_base.yaml``), both
written again after each trial. The base config's own values are the
first trial. One process is one worker: it runs ``--trials`` trials on its
``--gpus``, one GPU for a run. The folds of a trial run at the same time, and the
worker keeps enough trials at once that no GPU waits for the last fold of a trial
((GPUs + folds - 1) / folds, rounded up); a run waits for a free GPU. A failed fold
run fails its trial and the worker goes on."""

from __future__ import annotations

import argparse
import copy
import functools
import json
import os
import queue
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
import yaml
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
from optuna.trial import TrialState

from src.data.io import write_json, write_text
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import bind
from src.experiments.sl import unified
from src.experiments.sl.benchmark_baselines import METRICS
from src.experiments.sl.embedding import load_config
from src.experiments.sl.embedding_queue import THREADS

KIND = "sl_search"
WEIGHTS = "Trained weights"


def fold_splits(
    payload: Mapping[str, Any],
    rows: Mapping[str, int],
    patient: Mapping[str, str],
    with_geneeffect: set[str],
    count: int,
) -> list[dict[str, Any]]:
    """The split file of each fold. ``rows``: the labelled SL rows of each line with
    one; ``patient``: the patient of a line (a line without one is its own). A line
    without SL rows is held out with the lines of its patient that have them. The
    patients go to the folds from the one with the most lines (then rows) down, each
    to the fold with the fewest lines (then rows): equal folds, with no draw. A line
    without GeneEffect that moves to the training side is an ``unlabeled_train``
    line."""
    sides = [*payload["train"], *payload["val"]]
    groups: dict[str, list[str]] = {}
    for line in sides:
        groups.setdefault(patient.get(line, line), []).append(line)
    # a line without SL rows goes with its patient: the GeneEffect fit takes no
    # line of a held-out patient
    groups = {p: g for p, g in groups.items() if any(m in rows for m in g)}
    if len(groups) < count:
        raise ValueError(f"{len(groups)} patients with SL rows for {count} folds")

    def size(lines: Sequence[str]) -> tuple[int, int]:
        return sum(m in rows for m in lines), sum(rows.get(m, 0) for m in lines)

    folds: list[list[str]] = [[] for _ in range(count)]
    for members in sorted(groups.values(), key=lambda g: (*size(g), g), reverse=True):
        min(folds, key=size).extend(members)
    unlabelled = set(payload["unlabeled_train"]) | (
        set(payload["val"]) - with_geneeffect
    )
    out = []
    for k, held in enumerate(folds):
        patients = {patient.get(m, m) for m in held}
        mates = {
            m
            for m in (*payload["bulk_labelled"], *payload["bulk_unlabelled"])
            if patient.get(m, m) in patients
        }
        train = [m for m in sides if m not in set(held)]
        out.append(
            {
                **payload,
                "policy": f"Fold {k} of {count} of the hyperparameter search "
                "(src.experiments.sl.search): its validation side is held out of "
                "the training and validation sides of the SL split.",
                "train": train,
                "val": sorted(held),
                "unlabeled_train": [m for m in train if m in unlabelled],
                "bulk_labelled": [
                    m for m in payload["bulk_labelled"] if m not in mates
                ],
                "bulk_unlabelled": [
                    m for m in payload["bulk_unlabelled"] if m not in mates
                ],
                "excluded": {
                    **payload["excluded"],
                    **{
                        m: f"shares a patient with a held-out line of fold {k}"
                        for m in sorted(mates)
                    },
                },
            }
        )
    return out


def write_folds(root: Path, base: Mapping[str, Any], count: int) -> list[Path]:
    """The fold split files of the study, written once from the base's split, its
    labels, the models table and the GeneEffect matrix of its linear model."""
    from src.data.depmap import read_models
    from src.experiments.joint_config import load_config as load_joint
    from src.experiments.linear_model.config import load_linear_model_config

    paths = [root / f"fold{k}_split.json" for k in range(count)]
    if all(path.is_file() for path in paths):
        return paths
    linear = load_linear_model_config(Path(base["linear_model"]))
    labels = pd.read_parquet(base["labels"], columns=["model_id", "label"])
    rows = labels.loc[labels["label"].notna(), "model_id"].value_counts()
    gene_effect = load_joint(Path(linear["joint_config"]))["paths"]["gene_effect"]
    splits = fold_splits(
        json.loads(Path(base["split"]).read_text(encoding="utf-8")),
        rows.to_dict(),
        read_models(Path(linear["paths"]["model"]))["patient_id"].to_dict(),
        set(pd.read_csv(gene_effect, usecols=[0]).iloc[:, 0]),
        count,
    )
    for path, split in zip(paths, splits):
        write_json(path, split)
    return paths


def study_splits(root: Path, base: Mapping[str, Any], count: int) -> list[Path]:
    """The split of each run of a trial: the study's fold files, or the base's own
    split for one fold."""
    return write_folds(root, base, count) if count > 1 else [Path(base["split"])]


def value_at(config: Mapping[str, Any], name: str) -> Any:
    """The value of a dotted name; a name that the config does not hold raises."""
    node: Any = config
    for key in name.split("."):
        node = node[int(key) if isinstance(node, list) else key]
    return node


def with_values(config: Mapping[str, Any], values: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``config`` with each dotted name at its value."""
    config = copy.deepcopy(dict(config))
    for name, value in values.items():
        value_at(config, name)
        *parents, last = name.split(".")
        node = value_at(config, ".".join(parents)) if parents else config
        node[int(last) if isinstance(node, list) else last] = value
    return config


def load_search(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The search config and its base config. The base's own value of each name must
    be in the name's range: it is the first trial."""
    search = read_yaml(path)
    require_keys(search, {"kind", "base", "folds", "startup_trials", "space"}, "config")
    if search["kind"] != KIND:
        raise ValueError(f"{path} is a {search['kind']} config")
    file = read_yaml(Path(search["base"]))
    if isinstance(file, Mapping) and file.get("kind") == unified.KIND:
        unified.load_config(Path(search["base"]))  # its strict checks
        base = load_config(Path(file["base"])) | {"unified": file["unified"]}
    else:
        base = load_config(Path(search["base"]))
    for name, spec in search["space"].items():
        own = value_at(base, name)
        if "choices" in spec:
            require_keys(spec, {"choices"}, name)
            inside = own in spec["choices"]
        else:
            require_keys(spec, {"low", "high", "log"}, name)
            inside = float(spec["low"]) <= own <= float(spec["high"])
        if not inside:
            raise ValueError(f"{name}: the base's value {own} is outside its range")
    return search, base


def held_out_mean(metrics: Mapping[str, Any]) -> float:
    """The mean of the four metrics on a run's validation side: a fold's held-out
    lines."""
    return float(np.mean([metrics["sl"]["val"][m] for m in METRICS]))


def write_trial(
    search: Mapping[str, Any], config: Mapping[str, Any], path: Path
) -> str:
    """Writes the config of a trial's fold at ``path`` and returns the task of its
    run. With an arm (``unified``), the SL base config goes to ``<stem>_base.yaml``
    and ``path`` is the unified config that names it."""
    if "unified" not in config:
        path.write_text(yaml.safe_dump(dict(config), sort_keys=False), encoding="utf-8")
        return config["task"]
    file = read_yaml(Path(search["base"]))
    inner = path.with_name(f"{path.stem}_base.yaml")
    own = {k: v for k, v in config.items() if k != "unified"}
    inner.write_text(yaml.safe_dump(own, sort_keys=False), encoding="utf-8")
    outer = dict(file) | {"base": str(inner), "unified": config["unified"]}
    path.write_text(yaml.safe_dump(outer, sort_keys=False), encoding="utf-8")
    return file["task"]


def run_fold(
    root: Path,
    gpus: queue.Queue[str],
    config: Path,
    run_id: str,
    module: str = "src.experiments.sl.embedding",
) -> None:
    """One run of ``module`` (``sl-embedding``; ``sl-unified`` for a unified base) on
    the next free GPU of the worker; its log is ``<study>/logs/<run id>.log``. A
    failed run raises."""
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    threads = {"OMP_NUM_THREADS": THREADS, "MKL_NUM_THREADS": THREADS}
    gpu = gpus.get()
    try:
        with open(logs / f"{run_id}.log", "a") as handle:
            subprocess.run(
                [sys.executable, "-m", module, str(config),
                 "--run-id", run_id, "--device", "cuda",
                 # the fit's selected check has the fold's validation metrics
                 *(["--fit-only"] if module.endswith(".unified") else [])],
                stdout=handle,
                stderr=subprocess.STDOUT,
                env={**threads, **os.environ, "CUDA_VISIBLE_DEVICES": gpu},
                check=True,
            )  # fmt: skip
    finally:
        gpus.put(gpu)


def objective(
    trial: optuna.Trial,
    search: Mapping[str, Any],
    base: Mapping[str, Any],
    splits: Sequence[Path],
    root: Path,
    run: Callable[[Path, str], None],
) -> float:
    values = {
        name: trial.suggest_categorical(name, spec["choices"])
        if "choices" in spec
        else trial.suggest_float(
            name, float(spec["low"]), float(spec["high"]), log=spec["log"]
        )
        for name, spec in search["space"].items()
    }
    (root / "configs").mkdir(exist_ok=True)

    def fold(k: int) -> float:
        run_id = f"{root.name}_trial{trial.number:03d}_fold{k}"
        path = root / "configs" / f"{run_id}.yaml"
        config = with_values(base, values) | {"split": str(splits[k])}
        run_dir = Path(base["output_root"]) / write_trial(search, config, path)
        run_dir = run_dir / run_id
        run(path, run_id)
        # a fold's checkpoint (0.5 GB with the encoder) has no use after its score
        (run_dir / "best.pt").unlink(missing_ok=True)
        metrics = json.loads((run_dir / "metrics.json").read_text())
        return held_out_mean(metrics), metrics.get("parameters", {}).get("trained")

    with ThreadPoolExecutor(len(splits)) as pool:
        scores, weights = zip(*pool.map(fold, range(len(splits))))
    trial.set_user_attr("folds", list(scores))
    trial.set_user_attr("trained_weights", weights[0])
    return float(np.mean(scores))


def results_markdown(
    study: optuna.Study, search: Mapping[str, Any], base: Mapping[str, Any]
) -> str:
    """Every finished trial, the best first; the trial with the base's values is
    named."""
    names = list(search["space"])
    own = {name: value_at(base, name) for name in names}
    count = int(search["folds"])
    done = sorted(
        (t for t in study.trials if t.state == TrialState.COMPLETE),
        key=lambda t: -t.value,
    )
    states = pd.Series([t.state.name for t in study.trials]).value_counts().to_dict()
    # one fold is the trial's value itself
    folds = [f"Fold {k}" for k in range(count)] if count > 1 else []
    held = (
        f"held-out lines of each fold of the {count}-fold cross-validation over the "
        "training and validation lines, and its mean over the folds"
        if count > 1
        else "validation lines of the base's split, one run for a trial"
    )
    lines = [
        f"# Hyperparameter search {study.study_name}",
        "",
        f"Base config: `{search['base']}`. Trials by state: {states}.",
        "",
        f"Mean of the four metrics (normalized AUPRC, AUROC, recall and NDCG in the "
        f"top 10%; higher is better) on the {held}. No test line is read.",
        "",
        "| " + " | ".join(["Trial", "Mean", *folds, *names, WEIGHTS]) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (2 + len(folds) + len(names))) + " |",
    ]
    for trial in done:
        name = f"{trial.number}" + (" (base)" if trial.params == own else "")
        scores = trial.user_attrs["folds"] if folds else []
        cells = [f"{v:.4f}" for v in (trial.value, *scores)]
        cells += [f"{trial.params[n]:.3g}" for n in names]
        weights = trial.user_attrs.get("trained_weights")
        cells.append("" if weights is None else f"{weights:,}")
        lines.append("| " + " | ".join([name, *cells]) + " |")
    chosen = [n for n in names if "choices" in search["space"][n]]
    if chosen and done:
        # one trial has the noise of one seed: a choice is read over its trials
        lines += [
            "",
            "The mean over the finished trials at each choice of a name.",
            "",
            "| Name | Choice | Trials | Mean |",
            "| --- | ---: | ---: | ---: |",
        ]
        for n in chosen:
            for choice in search["space"][n]["choices"]:
                values = [t.value for t in done if t.params[n] == choice]
                mean = f"{np.mean(values):.4f}" if values else ""
                lines.append(f"| {n} | {choice:.3g} | {len(values)} | {mean} |")
    return "\n".join(lines) + "\n"


def report(
    study: optuna.Study,
    search: Mapping[str, Any],
    base: Mapping[str, Any],
    root: Path,
) -> None:
    """``results.md``, and ``best.yaml`` once a trial is finished."""
    write_text(root / "results.md", results_markdown(study, search, base))
    if any(t.state == TrialState.COMPLETE for t in study.trials):
        best = study.best_trial
        path = root / "best.yaml"
        write_trial(search, with_values(base, best.params), path)
        write_text(
            path,
            f"# The best trial ({best.number}, {best.value:.4f}) of the search "
            f"{study.study_name}: {search['base']} with its values.\n"
            + path.read_text(encoding="utf-8"),
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--gpus", required=True, help="one for a run, e.g. 0,1,2,3")
    parser.add_argument("--trials", type=int, required=True, help="of this worker")
    args = parser.parse_args(argv)
    search, base = load_search(args.config)
    root = Path(base["output_root"]) / "search" / args.config.stem
    if "unified" in base:
        root = root.with_name(f"{root.name}_line_study")
    root.mkdir(parents=True, exist_ok=True)
    bind(root, {"search": search, "base": base})
    splits = study_splits(root, base, int(search["folds"]))
    module = "unified" if "unified" in base else "embedding"
    module = f"src.experiments.sl.{module}"
    gpus: queue.Queue[str] = queue.Queue()
    for gpu in args.gpus.split(","):
        gpus.put(gpu)
    study = optuna.create_study(
        study_name=args.config.stem,
        storage=JournalStorage(JournalFileBackend(str(root / "journal.log"))),
        direction="maximize",
        load_if_exists=True,
        # no seed: each worker of the study needs draws of its own
        sampler=optuna.samplers.TPESampler(
            multivariate=True,
            constant_liar=True,
            n_startup_trials=int(search["startup_trials"]),
        ),
    )
    study.enqueue_trial(
        {name: value_at(base, name) for name in search["space"]}, skip_if_exists=True
    )
    study.optimize(
        functools.partial(
            objective, search=search, base=base, splits=splits, root=root,
            run=functools.partial(run_fold, root, gpus, module=module),
        ),
        n_trials=args.trials,
        # enough trials at once that no GPU waits for the last fold of a trial
        n_jobs=-(-(gpus.qsize() + len(splits) - 1) // len(splits)),
        catch=(subprocess.CalledProcessError,),
        callbacks=[lambda study, _: report(study, search, base, root)],
    )  # fmt: skip
    print(f"hyperparameter search: {root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
