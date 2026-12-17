"""The response targets of the unified SL multitask study: one manifest of measured
single-gene Perturb-seq responses that every run with a response loss reads, and the
loss on it. Design: ``docs/specs/2026-12-17-unified-sl-multitask-design.md`` §3 and
``docs/specs/2026-12-15-dual-task-sl-design.md`` §2 and §3 (local).

**Cohort.** A stratum is one (dataset, line, condition, target modality) of
``data/perturbseq/v1/responses`` (``perturbseq_response.load_groups``). It enters when
its modality is a loss of function (``LOSS_OF_FUNCTION``), its condition is the base
condition of its dataset (``BASE_CONDITIONS``), its line is a line of the SL model
that stage one fits or that has SL training rows, and no line of the line's patient
is a validation, test, excluded or early-stop line. A profile enters when its target
is a gene of the model with a vector. A source group is one (dataset, modality,
condition) over its lines; it enters with ``MIN_TARGETS`` distinct targets or more.
The record counts every rejection.

**Targets.** The output axis holds the readout genes that every stratum measures.
``HELD_SHARE`` of the target genes (a seeded permutation of the sorted IDs) are held
out of every transform and of the loss; they are scored for the decoder alone.

- ``pcs``: each profile's shrunk response (``perturbseq_response``: the signal of the
  source group over its lines; for a group without one, the mean signal of the groups
  of its modality), then ``RANK`` components of one centred PCA of the fit profiles,
  not whitened.
- ``hvgs``: the measured response on ``PANEL`` genes, the most variable over the cells
  of the fit profiles and the controls of every stratum together
  (``perturbseq_response.hvg_order``).

Each space is centred on its fit mean and divided by one RMS of the centred fit
values. A profile without a shrunk response is in neither. Nothing is padded: a rank
or a panel that the cohort does not support stops the build.

**Loss.** A step draws ``LINES`` lines evenly with replacement and ``PROFILES``
profiles for each: a source group of the line evenly, then the next target of a
shuffled pass over the line's fit profiles in that group. The loss is the mean over
the profiles of the mean squared error over the outputs.

    hpc/run.sh sl-unified-response configs/sl/cm_mis.yaml \\
        --out data/perturbseq/v1/unified_response
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from torch import Tensor

from src.data.io import read_json, write_json, write_npy, write_parquet
from src.experiments.run_dir import git_revision
from src.experiments.sl import embedding
from src.experiments.sl.perturbseq_response import (
    Group,
    _line_signal,
    hvg_order,
    load_groups,
    signal,
)

log = logging.getLogger(__name__)

LOSS_OF_FUNCTION = ("CRISPRi", "CRISPRko", "Cas13d")
BASE_CONDITIONS = ("none", "unstimulated", "wild-type")
MIN_TARGETS = 20
HELD_SHARE, HELD_SEED = 0.1, 0
RANK, PANEL = 64, 2000
RMS_FLOOR = 1e-6
LINES, PROFILES = 4, 32
SPACES = {"pcs": "pcs.npy", "hvgs": "hvgs.npy"}
FILES = ("profiles.parquet", *SPACES.values())
RESPONSES = Path("data/perturbseq/v1/responses")
LINE_IDENTITIES = Path("configs/benchmarks/sl_line_identities.csv")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cut(group: Group, rows: np.ndarray, columns: np.ndarray | None = None) -> Group:
    """``group`` with the profiles ``rows`` (the control stays) and, with
    ``columns``, those readout genes."""
    columns = np.arange(len(group.genes)) if columns is None else columns
    both = np.r_[rows, len(group.targets)]
    return dataclasses.replace(
        group,
        genes=group.genes[columns],
        targets=group.targets[rows],
        n=group.n[rows],
        response=group.response[rows][:, columns],
        error=group.error[rows][:, columns],
        half_a=group.half_a[:, rows][:, :, columns],
        half_b=group.half_b[:, rows][:, :, columns],
        norm_sum=group.norm_sum[both][:, columns],
        norm_sumsq=group.norm_sumsq[both][:, columns],
        norm_n=group.norm_n[both],
        control_gap=group.control_gap[:, columns],
        batches_with_control=group.batches_with_control[rows],
        stack=None,
        control_variance=group.control_variance[columns],
        half_n=group.half_n[:, both],
    )


def held_targets(targets: Sequence[str]) -> set[str]:
    """The held target genes: the first ``HELD_SHARE`` of a seeded permutation of
    the sorted IDs."""
    names = np.array(sorted(set(targets)))
    order = np.random.default_rng(HELD_SEED).permutation(len(names))
    return set(names[order[: round(HELD_SHARE * len(names))]].tolist())


def source_of(group: Group) -> str:
    return f"{group.dataset}:{group.target_modality}:{group.condition}"


def prepare(
    groups: Sequence[Group], held: set[str], rank: int = RANK, panel: int = PANEL
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """The profiles (one row each: ``model_id``, ``target``, ``source``, ``held``,
    ``n_cells``), the two target spaces (profiles x ``rank`` and x ``panel``,
    standardized) and the transforms, of strata on one readout axis. Every transform
    reads the profiles of the targets outside ``held`` alone."""
    by_source: dict[str, list[Group]] = {}
    for group in groups:
        by_source.setdefault(source_of(group), []).append(group)
    for members in by_source.values():
        for group in members:
            group.siblings = [other for other in members if other is not group]
    fits = [~np.isin(group.targets, list(held)) for group in groups]
    # the mean signal of each modality: its lines evenly inside a source group, then
    # its groups evenly
    of_modality: dict[str, list[np.ndarray]] = {}
    for members in by_source.values():
        found = [
            covariance
            for group in members
            for covariance, _ in [
                _line_signal(group, ~np.isin(group.targets, list(held)))
            ]
            if covariance is not None
        ]
        if found:
            of_modality.setdefault(members[0].target_modality, []).append(
                np.mean(found, axis=0)
            )
    pooled = {m: np.mean(parts, axis=0) for m, parts in of_modality.items()}
    frames, shrunk, measured, kept_fit = [], [], [], []
    without, borrowed = 0, 0
    total = squares = np.zeros(len(groups[0].genes))
    cells = 0.0
    for group, fit in zip(groups, fits):
        covariance, support = signal(group, fit)
        if support < 2:
            covariance = pooled.get(group.target_modality)
            borrowed += len(group.targets) if covariance is not None else 0
        if covariance is None or not fit.any():
            without += len(group.targets)
            continue
        wanted = np.maximum(covariance, 0.0)
        mean = group.response[fit].astype(np.float64).mean(axis=0)
        error = group.error.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = np.where(wanted + error > 0, wanted / (wanted + error), 0.0)
        shrunk.append((mean + q * (group.response - mean)).astype(np.float32))
        measured.append(group.response)
        kept_fit.append(fit)
        rows = np.r_[fit, True]  # the fit profiles and the control
        total = total + group.norm_sum[rows].sum(axis=0)
        squares = squares + group.norm_sumsq[rows].sum(axis=0)
        cells += float(group.norm_n[rows].sum())
        frames.append(
            pd.DataFrame({
                "model_id": group.depmap_model_id, "target": group.targets,
                "source": source_of(group), "held": ~fit, "n_cells": group.n,
            })
        )  # fmt: skip
    profiles = pd.concat(frames, ignore_index=True)
    fit = np.concatenate(kept_fit)
    shrunk, measured = np.concatenate(shrunk), np.concatenate(measured)
    genes = groups[0].genes
    everything = SimpleNamespace(
        genes=genes, norm_sum=total[None], norm_sumsq=squares[None],
        norm_n=np.array([cells]),
    )  # fmt: skip
    order = hvg_order(everything, np.zeros(0, dtype=bool))
    support = min(int(fit.sum()) - 1, len(genes))
    if rank > support or panel > len(order):
        raise ValueError(
            f"the cohort does not support {rank} components and {panel} genes: "
            f"{int(fit.sum())} fit profiles, {len(genes)} axis genes, {len(order)} "
            "genes with a dispersion"
        )
    basis = PCA(rank, svd_solver="randomized", random_state=0).fit(shrunk[fit])
    sizes = basis.singular_values_
    if sizes[-1] <= sizes[0] * max(shrunk[fit].shape) * np.finfo(np.float32).eps:
        raise ValueError(
            f"the cohort does not support {rank} components: the shrunk responses "
            f"of the fit profiles have a lower rank (singular values {sizes[0]:.3g} "
            f"to {sizes[-1]:.3g})"
        )
    columns = np.sort(order[:panel])
    spaces, scales = {}, {}
    for name, values in (
        ("pcs", basis.transform(shrunk)),
        ("hvgs", measured[:, columns]),
    ):
        centre = values[fit].astype(np.float64).mean(axis=0)
        rms = max(float(np.sqrt(np.square(values[fit] - centre).mean())), RMS_FLOOR)
        spaces[name] = ((values - centre) / rms).astype(np.float32)
        scales[name] = {"centre": centre, "rms": rms}
    transforms = {
        "axis": genes, "hvgs": genes[columns], "components": basis.components_,
        "pca_mean": basis.mean_, "pcs_centre": scales["pcs"]["centre"],
        "hvgs_centre": scales["hvgs"]["centre"],
        "rms": np.array([scales["pcs"]["rms"], scales["hvgs"]["rms"]]),
        "explained_variance_ratio": basis.explained_variance_ratio_,
    }  # fmt: skip
    counts = {
        "profiles_without_a_signal": without,
        "profiles_with_the_signal_of_their_modality": borrowed,
    }
    return profiles, spaces, transforms | {"counts": counts}


def cohort(
    responses: Path,
    allowed: set[str],
    blocked: set[str],
    patient: Mapping[str, str],
    reviewed: Mapping[str, str],
    genes: set[str],
) -> tuple[list[Group], list[dict[str, Any]]]:
    """The strata of the cohort on one readout axis (the module docstring) and one
    record for each stratum of ``responses``: its profiles and why it is left out.
    ``allowed``: the lines with a basal input and a training role; ``blocked``: the
    held patients; ``reviewed``: Cellosaurus ID to line ID for a line without a
    DepMap ModelID; ``genes``: the model's genes with a vector."""

    def line_of(model_id: str, cellosaurus: str) -> str:
        if model_id not in ("", "nan", "None"):
            return model_id
        return reviewed.get(cellosaurus, "")

    def reason_of(line: str, condition: str, modality: str) -> str:
        if modality not in LOSS_OF_FUNCTION:
            return "not a loss-of-function modality"
        if condition not in BASE_CONDITIONS:
            return "not the base condition"
        if not line:
            return "no line identity"
        if patient.get(line, line) in blocked:
            return "patient of a held-out or early-stop line"
        if line not in allowed:
            return "no basal input with a training role"
        return ""

    kept, records = [], []
    for folder in sorted(Path(responses).iterdir()):
        if not (folder / "manifest.json").exists():
            continue
        table = pd.read_parquet(folder / "populations.parquet")
        table = table[table["perturbation_class"] != "control"]
        keys = ["cell_line", "depmap_model_id", "cellosaurus_id", "condition",
                "target_modality"]  # fmt: skip
        strata = table.astype({k: str for k in keys}).groupby(keys, dropna=False)
        reasons = {
            key: reason_of(line_of(key[1], key[2]), key[3], key[4])
            for key in strata.groups
        }
        for key, reason in reasons.items():
            if reason:
                records.append({
                    "dataset": folder.name, "cell_line": key[0], "condition": key[3],
                    "target_modality": key[4],
                    "profiles": int(len(strata.get_group(key))), "reason": reason,
                })  # fmt: skip
        if all(reasons.values()):
            continue  # no stratum of the dataset enters: its arrays are not read
        found = load_groups(folder)
        matched = {(g.cell_line, g.condition, g.target_modality) for g in found}
        for key, reason in reasons.items():
            if not reason and (key[0], key[3], key[4]) not in matched:
                records.append({
                    "dataset": folder.name, "cell_line": key[0], "condition": key[3],
                    "target_modality": key[4],
                    "profiles": int(len(strata.get_group(key))),
                    "reason": "no matched control",
                })  # fmt: skip
        for group in found:
            line = line_of(group.depmap_model_id, group.cellosaurus_id)
            record = {
                "dataset": group.dataset, "cell_line": group.cell_line,
                "condition": group.condition,
                "target_modality": group.target_modality,
                "profiles": len(group.targets),
            }  # fmt: skip
            if reason_of(line, group.condition, group.target_modality):
                continue  # counted above
            mapped = np.flatnonzero(np.isin(group.targets, list(genes)))
            record["profiles_without_a_mapped_target"] = len(group.targets) - len(
                mapped
            )
            group = cut(dataclasses.replace(group, depmap_model_id=line), mapped)
            kept.append(group)
            records.append(record | {"model_id": line, "reason": ""})
    # a source group over its lines: MIN_TARGETS distinct targets or more
    targets: dict[str, set[str]] = {}
    for group in kept:
        targets.setdefault(source_of(group), set()).update(group.targets.tolist())
    small = {source for source, names in targets.items() if len(names) < MIN_TARGETS}
    for record in records:
        source = ":".join(
            record[k] for k in ("dataset", "target_modality", "condition")
        )
        if not record["reason"] and source in small:
            record["reason"] = f"a source group of under {MIN_TARGETS} targets"
    kept = [group for group in kept if source_of(group) not in small]
    if not kept:
        raise ValueError(f"no stratum of {responses} enters the response cohort")
    axis = sorted(set.intersection(*(set(group.genes.tolist()) for group in kept)))
    out = []
    for group in kept:
        columns = pd.Index(group.genes).get_indexer(axis)
        out.append(cut(group, np.arange(len(group.targets)), columns))
    return out, records


def build(config: Mapping[str, Any], responses: Path, out: Path) -> Path:
    """Writes the manifest of the config's SL model into ``out``: ``profiles.parquet``,
    ``pcs.npy``, ``hvgs.npy``, ``transforms.npz`` and ``record.json`` (written last;
    it holds the SHA-256 of the three files a run reads). An existing manifest is
    never written again."""
    out = Path(out)
    if (out / "record.json").exists():
        raise FileExistsError(f"{out} holds a manifest: it is not built again")
    data, base, _ = embedding.load_data(
        {**config, "encoder": None}, torch.device("cpu")
    )
    split = read_json(Path(config["split"]))
    stop = [data.lines[i] for i in data.stop.tolist()]
    patient = base.models["patient_id"].dropna().astype(str).to_dict()
    identities = pd.read_csv(LINE_IDENTITIES, dtype=str).fillna("")
    patient |= dict(zip(identities["line_id"], identities["patient_id"]))
    held_lines = {*split["val"], *split["test"], *split["excluded"], *stop}
    blocked = {patient.get(m, m) for m in held_lines}
    allowed = {data.lines[i] for i in data.fit.tolist()}
    allowed |= {data.lines[i] for i in data.training_lines.tolist()}
    present = torch.stack([p for _, p in data.sources.values()]).any(dim=0).tolist()
    genes = {gene for gene, has in zip(data.genes, present) if has}
    groups, records = cohort(
        Path(responses), allowed, blocked, patient,
        {c: m for c, m in zip(identities["cellosaurus"], identities["line_id"]) if c},
        genes,
    )  # fmt: skip
    held = held_targets([t for group in groups for t in group.targets.tolist()])
    profiles, spaces, transforms = prepare(groups, held)
    lines = set(profiles["model_id"])
    leaked = sorted(m for m in lines if patient.get(m, m) in blocked)
    if leaked or not lines <= allowed:
        raise ValueError(f"held patients or other lines in the manifest: {leaked}")
    out.mkdir(parents=True, exist_ok=True)
    write_parquet(out / "profiles.parquet", profiles)
    for name, file in SPACES.items():
        write_npy(out / file, spaces[name])
    counts = transforms.pop("counts")
    np.savez(out / "transforms.npz", **transforms)
    by_source = profiles.groupby("source")
    record = {
        "strata": records,
        "sources": {
            source: {
                "lines": int(part["model_id"].nunique()),
                "targets": int(part["target"].nunique()),
                "profiles": len(part),
                "held_profiles": int(part["held"].sum()),
            }
            for source, part in by_source
        },  # fmt: skip
        "lines": sorted(lines),
        "profiles": len(profiles),
        "held_profiles": int(profiles["held"].sum()),
        "targets": int(profiles["target"].nunique()),
        "held_targets": sorted(held),
        "axis_genes": len(transforms["axis"]),
        "rank": RANK,
        "panel": PANEL,
        "rms": dict(zip(SPACES, transforms["rms"].tolist())),
        "explained_variance": float(transforms["explained_variance_ratio"].sum()),
        **counts,
        "split_sha256": sha256(Path(config["split"])),
        "sha256": {file: sha256(out / file) for file in FILES},
        "git_revision": git_revision(),
    }
    write_json(out / "record.json", record)
    return out


@dataclass
class Response:
    """The manifest of one target space, as a run reads it: of each profile its
    ``line`` and ``gene`` (positions in ``Data.lines`` and ``Data.genes``, CPU), its
    source ``group`` and its ``target`` (profiles x outputs, on the device);
    ``held``, the profiles of the held targets; ``sources``, the names of the
    groups; ``record``, the digests of the files. The draws of ``draw`` read
    ``generator`` and the ``orders`` (of each line and group, the profiles of its
    shuffled pass not drawn yet)."""

    line: Tensor
    gene: Tensor
    group: Tensor
    target: Tensor
    held: Tensor
    sources: list[str]
    record: dict[str, Any]
    generator: torch.Generator
    pools: dict[int, list[Tensor]] = field(default_factory=dict)
    orders: dict[tuple[int, int], list[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        fit = pd.DataFrame({
            "line": self.line.numpy(), "group": self.group.numpy(),
            "at": np.arange(len(self.line)),
        })[~self.held.numpy()]  # fmt: skip
        for line, part in fit.groupby("line"):
            self.pools[int(line)] = [
                torch.tensor(rows["at"].to_numpy()) for _, rows in part.groupby("group")
            ]

    def draw(self) -> Tensor:
        """The profiles of one step (``LINES`` x ``PROFILES``,)."""
        lines = sorted(self.pools)
        picks = torch.randint(len(lines), (LINES,), generator=self.generator)
        rows = []
        for line in (lines[i] for i in picks.tolist()):
            pools = self.pools[line]
            groups = torch.randint(len(pools), (PROFILES,), generator=self.generator)
            for k in groups.tolist():
                order = self.orders.setdefault((line, k), [])
                if not order:
                    shuffled = torch.randperm(len(pools[k]), generator=self.generator)
                    order.extend(pools[k][shuffled].tolist())
                rows.append(order.pop())
        return torch.tensor(rows)

    def state(self) -> dict[str, Any]:
        return {
            "generator": self.generator.get_state(),
            "orders": {key: list(order) for key, order in self.orders.items()},
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        self.generator.set_state(state["generator"])
        self.orders = {key: list(order) for key, order in state["orders"].items()}


def load(
    folder: Path, space: str, data: embedding.Data, split: Path, seed: int
) -> Response:
    """The manifest ``folder`` in the target space ``space`` (``SPACES``) for the
    model's ``data``. A manifest of another split, a changed file, a line without a
    training role or a target outside the model's genes is refused."""
    folder = Path(folder)
    record = read_json(folder / "record.json")
    if record["split_sha256"] != sha256(split):
        raise ValueError(f"{folder} was built on another split than {split}")
    file = SPACES[space]
    for name in ("profiles.parquet", file):
        if sha256(folder / name) != record["sha256"][name]:
            raise ValueError(f"{folder / name} is not the file of the manifest")
    profiles = pd.read_parquet(folder / "profiles.parquet")
    # a bulk-only line can be in ``data.lines`` twice: the last place, as the data
    position = {m: i for i, m in enumerate(data.lines)}
    line = profiles["model_id"].map(position).fillna(-1).to_numpy(dtype=np.int64)
    gene = pd.Index(data.genes).get_indexer(profiles["target"])
    allowed = {*data.fit.tolist(), *data.training_lines.tolist()}
    if (gene < 0).any() or not set(line.tolist()) <= allowed:
        raise ValueError(
            f"{folder}: a line without a training role or a target outside the genes"
        )
    group, sources = pd.factorize(profiles["source"], sort=True)
    out = Response(
        line=torch.tensor(line),
        gene=torch.tensor(gene),
        group=torch.tensor(group),
        target=torch.from_numpy(np.load(folder / file)).to(data.device),
        held=torch.tensor(profiles["held"].to_numpy()),
        sources=[str(s) for s in sources],
        record={
            "folder": str(folder),
            "space": space,
            "sha256": {n: record["sha256"][n] for n in ("profiles.parquet", file)},
            "profiles": len(profiles),
            "held_profiles": int(profiles["held"].sum()),
            "lines": int(profiles["model_id"].nunique()),
            "sources": len(sources),
        },  # fmt: skip
        generator=torch.Generator().manual_seed(seed),
    )
    if not out.pools:
        raise ValueError(f"{folder}: no profile of a fit target")
    return out


def predict(
    model: Any,
    data: embedding.Data,
    response: Response,
    rows: Tensor,
    per_line: int | None,
    generator: torch.Generator | None,
) -> Tensor:
    """The decoder's outputs (rows, outputs) for the profiles ``rows``: each line of
    the rows is read once (``per_line`` and ``generator``: as ``line_tokens``)."""
    lines, line_at = response.line[rows].unique(return_inverse=True)
    genes, gene_at = response.gene[rows].unique(return_inverse=True)
    tokens = embedding.line_tokens(model, data, lines, per_line, generator)
    genes = genes.to(data.device)
    read, v = model.represent(
        "response", model.gene_vectors()[genes], tokens, tokens.of(genes)
    )
    read = read.expand(len(lines), -1, -1)
    at = (line_at.to(data.device), gene_at.to(data.device))
    return model.respond(read[at], v[at], response.group[rows].to(data.device))


def loss(
    model: Any,
    data: embedding.Data,
    response: Response,
    rows: Tensor,
    config: Mapping[str, Any],
    generator: torch.Generator,
) -> Tensor:
    """The response loss of the profiles ``rows`` of one step."""
    out = predict(
        model, data, response, rows, int(config["cells"]["per_step"]), generator
    )
    return (out - response.target[rows.to(data.device)]).square().mean(dim=1).mean()


@embedding.scoring
def held_error(
    model: Any, data: embedding.Data, response: Response
) -> dict[str, float | int]:
    """The decoder's error on the profiles of the held targets, with every cell of
    each line: the mean over the profiles of the mean squared error, the same for
    the fit mean of the profile's source group, and their ratio."""
    held = response.held.nonzero().flatten()
    target = response.target
    fit = (~response.held).to(data.device)
    group = response.group.to(data.device)
    means = torch.stack([
        target[fit & (group == k)].mean(dim=0) for k in range(len(response.sources))
    ])  # fmt: skip
    errors, base = [], []
    for line in response.line[held].unique().tolist():
        rows = held[response.line[held] == line]
        at = rows.to(data.device)
        out = predict(model, data, response, rows, None, None)
        errors.append((out - target[at]).square().mean(dim=1))
        base.append((means[group[at]] - target[at]).square().mean(dim=1))
    error, base = float(torch.cat(errors).mean()), float(torch.cat(base).mean())
    return {"held_profiles": len(held), "mse": error, "group_mean_mse": base,
            "relative": error / base}  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path, help="the SL model's config")
    parser.add_argument("--responses", type=Path, default=RESPONSES)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    out = build(embedding.load_config(args.config), args.responses, args.out)
    print(f"response manifest: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
