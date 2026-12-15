"""What measured Perturb-seq responses add to the learned gene vectors, for SL.

Design: ``docs/specs/2026-12-15-perturbseq-probing-design.md`` (local). The gene
vectors ``V(g, c)`` are those of stage one alone (``stage_one_vectors``), before any
SL update. A **source stratum** is one (dataset, cell line, condition, target
modality) of the Perturb-seq collection (``perturbseq_response.Group``). A stratum of
an SL training line is probed on the labelled SL rows of that line whose two genes
each have a vector and a measured single-gene response in the stratum.

A reader is an L2 logistic regression (``C = 1``, intercept, no class weights) on
symmetric pair features ``[x_A + x_B, x_A * x_B]`` of each input block, standardized
on its fit rows; one reader per stratum, SL screen, fold and arm. Per fold the arms
are the static reference (three gene sources, 16 PCs each), the learned reference
(``V``), and for each response setting: the response alone, static plus response,
``V`` plus response, and ``V`` plus the response of another gene (``SHUFFLES``
derangements of the gene-level records among the SL genes, the fit genes and the held
genes apart). Two protocols of ``FOLDS`` folds: held pairs (unordered pairs, the same
fold in every screen) and held genes (fit rows have no held gene; a row with two held
genes of two folds is scored twice and its two probabilities are averaged). Every
transform of a fold is fit on the profiles the fold may read: all of the stratum, less
the profiles of the held genes.

Metrics are those of the SL benchmark (``benchmark_baselines``): per genetic screen
with both classes, on the pooled out-of-fold scores, then screens, studies, lines.

``python -m src.experiments.sl.perturbseq_probe CONFIG --run-id ID [--device cuda]
[--datasets NAME ...]`` writes ``<output_root>/perturbseq_probe/<ID>/``: each stratum
under ``strata/<dataset>/<stratum>/`` as it ends (a second call skips it; with
``--datasets``, several calls can share a run; with the reliability of each profile
in ``reliability.parquet`` and the fold of each row in ``predictions.npz``), then
``inventory.csv`` (every dataset
of the manifest), ``strata.csv`` (every source stratum, its role and its noise
summary), ``coverage.csv`` (stratum x SL screen), ``representations.csv``,
``missing_fits.csv``, ``screens.parquet``, ``folds.parquet``, ``summary.csv``,
``drivers.csv``, ``probe.md``, ``probe.json``, ``lines/`` (the cross-line contrasts
of ``perturbseq_lines``) and ``gi_check/`` (the historical K-562 check of
``perturbseq_gi_check``).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.data.io import read_json, write_json, write_npz, write_parquet, write_text
from src.eval.metrics import line_mean_interval
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import git_revision
from src.experiments.sl.benchmark_baselines import (
    HEADLINE,
    LIST_KEYS,
    MEAN_OF_FOUR,
    METRICS,
    list_records,
    screen_metrics,
)
from src.experiments.sl.embedding import read_sources
from src.experiments.sl.perturbseq_response import (
    SETTINGS,
    Group,
    load_groups,
    principal_components,
    reliability,
    representation,
    shrunk_half_correlation,
    signal,
)

log = logging.getLogger(__name__)

FOLDS, SHUFFLES, SEED, STATIC_RANK, TOP_K = 5, 5, 0, 16, 100
PROTOCOLS = ("pairs", "genes")
ITERATIONS = 300
VALUES = [*METRICS, MEAN_OF_FOUR]
#: the two values the reports lead with
LEAD = (MEAN_OF_FOUR, "auprc_corrected")
SCREEN = ["stratum", "model_id", "protocol", "study_id", "list_id"]
CONFIG_KEYS = {
    "manifest", "responses", "perturbations", "labels", "split", "line_identities",
    "depmap_model", "vectors", "gene_sources", "output_root", "bootstrap",
    "assay_groups", "designed_pairs",
}  # fmt: skip
#: the roles whose responses a fit or a measurement analysis may read
ELIGIBLE = ("probe", "reference")


def load_config(path: Path) -> dict[str, Any]:
    config = read_yaml(path)
    require_keys(config, CONFIG_KEYS, "config")
    require_keys(config["bootstrap"], {"repeats", "seed"}, "bootstrap")
    return config


# --------------------------------------------------------------------- the reader


def fit_reader(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """The weights (the intercept last) of the L2 logistic regression of ``y`` on
    ``x`` at ``C = 1``: the minimum of ``0.5 w.w + sum of the log losses``, the
    intercept free; solved on that objective over the number of rows."""
    w = torch.zeros(x.shape[1] + 1, dtype=x.dtype, device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [w], max_iter=ITERATIONS, tolerance_grad=1e-6, tolerance_change=1e-10,
        history_size=10, line_search_fn="strong_wolfe",
    )  # fmt: skip
    loss = torch.nn.functional.binary_cross_entropy_with_logits

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        value = loss(x @ w[:-1] + w[-1], y) + 0.5 / len(y) * w[:-1].square().sum()
        value.backward()
        return value

    optimizer.step(closure)
    return w.detach()


def reader_scores(x: torch.Tensor, label: np.ndarray, fit: np.ndarray) -> np.ndarray:
    """The reader's probability of label 1 for every row of ``x``, after a fit on the
    rows of ``fit``. ``x`` is standardized in place on those rows; a column that is
    constant there maps to zero."""
    rows = torch.from_numpy(np.flatnonzero(fit)).to(x.device)
    mean, sd = x[rows].mean(dim=0), x[rows].std(dim=0, unbiased=False)
    x.sub_(mean).div_(torch.where(sd > 0, sd, torch.inf))
    y = torch.from_numpy(label[fit]).to(x.device, x.dtype)
    w = fit_reader(x[rows], y)
    return torch.sigmoid(x @ w[:-1] + w[-1]).cpu().numpy().astype(np.float64)


def pair_features(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``[x_A + x_B, x_A * x_B]``: the same for the two orders of a pair."""
    return torch.cat([x[a] + x[b], x[a] * x[b]], dim=1)


# ---------------------------------------------------------------- folds, shuffles


def round_robin(count: int, rng: np.random.Generator) -> np.ndarray:
    """The fold of each of ``count`` sorted items: a seeded shuffle, dealt in turn."""
    fold = np.empty(count, dtype=np.int64)
    fold[rng.permutation(count)] = np.arange(count) % FOLDS
    return fold


def pair_folds(gene_a: Sequence[str], gene_b: Sequence[str]) -> np.ndarray:
    """The fold of each row: that of its unordered pair, whatever its screen."""
    pairs = [min(x, y) + "|" + max(x, y) for x, y in zip(gene_a, gene_b)]
    names, at = np.unique(pairs, return_inverse=True)
    return round_robin(len(names), np.random.default_rng(SEED))[at]


def gene_folds(count: int) -> np.ndarray:
    """The fold of each of the ``count`` sorted target genes of a stratum."""
    return round_robin(count, np.random.default_rng(SEED))


def held(
    protocol: str,
    fold: int,
    row_fold: np.ndarray,
    gene_fold: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The held genes and the held rows of a fold. Held pairs: no gene is held and
    the rows of the fold's pairs are. Held genes: a row with a held gene is held, so
    no fit row has one."""
    if protocol == "pairs":
        return np.zeros(len(gene_fold), dtype=bool), row_fold == fold
    genes = gene_fold == fold
    return genes, genes[a] | genes[b]


def shuffled_source(
    endpoint: np.ndarray, held: np.ndarray, seed: Sequence[int]
) -> np.ndarray:
    """For each profile, the profile whose record it reads in a shuffle: a derangement
    of the SL genes (``endpoint``), the held ones and the others apart. -1: the gene
    is alone in its part (no shuffle) or is no SL gene."""
    rng = np.random.default_rng(list(seed))
    source = np.full(len(endpoint), -1, dtype=np.int64)
    for part in (np.flatnonzero(endpoint & held), np.flatnonzero(endpoint & ~held)):
        if len(part) < 2:
            continue
        order = rng.permutation(len(part))
        while (order == np.arange(len(part))).any():
            order = rng.permutation(len(part))
        source[part] = part[order]
    return source


# ------------------------------------------------------------------- the cohort


@dataclass
class Cohort:
    genes: dict[str, int]  # the model's gene vocabulary
    lines: dict[str, int]  # the lines with vectors
    vectors: np.ndarray  # lines x genes x width (float16, memory-mapped)
    training: set[str]  # the SL training lines
    blocked: set[str]  # patients of validation, test, excluded and stop lines
    patient: dict[str, str]
    reviewed: dict[str, str]  # Cellosaurus ID -> reviewed SL line ID
    sources: dict[str, np.ndarray]  # gene source -> genes x width
    labels: pd.DataFrame  # the labelled rows of the SL training lines

    def line_of(self, group: Group) -> str:
        """The SL line ID of a stratum's line: its DepMap ModelID, else its reviewed
        line ID ('' when it has neither)."""
        if group.depmap_model_id not in ("", "nan", "None"):
            return group.depmap_model_id
        return self.reviewed.get(group.cellosaurus_id, "")

    def role(self, line: str) -> str:
        if not line:
            return "no line identity"
        if self.patient.get(line, line) in self.blocked:
            return "excluded: validation, test, excluded or stage-one stop patient"
        if line in self.training and line in self.lines:
            return "probe"
        return "reference"


def load_cohort(config: Mapping[str, Any]) -> Cohort:
    payload = np.load(config["vectors"], mmap_mode="r", allow_pickle=False)
    genes = [str(g) for g in payload["genes"]]
    identities = pd.read_csv(config["line_identities"], dtype=str).fillna("")
    model = pd.read_csv(config["depmap_model"], usecols=["ModelID", "PatientID"])
    patient = dict(zip(model["ModelID"], model["PatientID"])) | dict(
        zip(identities["line_id"], identities["patient_id"])
    )
    split = read_json(Path(config["split"]))
    held = {*split["val"], *split["test"], *split["excluded"], *payload["stop_lines"]}
    training = {str(m) for m in payload["training_lines"]}
    labels = pd.read_parquet(config["labels"])
    labels = labels[labels["label"].notna() & labels["model_id"].isin(training)]
    return Cohort(
        genes={g: i for i, g in enumerate(genes)},
        lines={str(m): i for i, m in enumerate(payload["lines"])},
        vectors=payload["vectors"],
        training=training,
        blocked={patient.get(str(m), str(m)) for m in held},
        patient=patient,
        reviewed={
            c: m for c, m in zip(identities["cellosaurus"], identities["line_id"]) if c
        },
        sources={
            name: values
            for name, (values, _) in read_sources(config["gene_sources"], genes).items()
        },
        labels=labels.assign(label=labels["label"].astype(int)).reset_index(drop=True),
    )


def name_of(group: Group) -> str:
    return ":".join(
        [group.dataset, group.cell_line, group.condition, group.target_modality]
    )


def common_cosine(group: Group) -> np.ndarray:
    """The cosine of each profile with the mean response of the other profiles of
    the stratum (the measure of the common effect of Systema)."""
    response = group.response.astype(np.float64)
    if len(response) < 2:
        return np.full(len(response), np.nan)
    mean = (response.sum(axis=0) - response) / (len(response) - 1)
    norms = np.linalg.norm(response, axis=1) * np.linalg.norm(mean, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (response * mean).sum(axis=1) / norms


def noise_summary(group: Group) -> tuple[dict[str, Any], pd.DataFrame]:
    """The reliability of a stratum's profiles, on all its profiles (a description:
    no reader reads it): the summary and the table of the profiles (the negative
    cross-products stay as they are)."""
    table = reliability(group).assign(
        half_correlation_shrunk=shrunk_half_correlation(group),
        cosine_to_mean_response=common_cosine(group),
        batches_with_control=group.batches_with_control,
    )
    covariance, support = signal(group, np.ones(len(group.targets), dtype=bool))
    gap = (group.control_gap.astype(np.float64) ** 2).sum(axis=1)
    measured = table["splits"] > 0
    with np.errstate(invalid="ignore"):
        by_cells = float(
            table.loc[measured, ["n_cells", "half_correlation"]]
            .corr(method="spearman")
            .iloc[0, 1]
        )
    return {
        "profiles_with_halves": int(measured.sum()),
        "median_half_correlation": float(table["half_correlation"].median()),
        "median_half_correlation_shrunk": float(
            table["half_correlation_shrunk"].median()
        ),
        "half_correlation_by_cells_spearman": by_cells,
        "negative_cross_products": int((table["cross_product"] < 0).sum()),
        "median_squared_difference": float(table["squared_difference"].median()),
        "control_only_squared_difference": float(gap.mean()),
        "median_magnitude": float(table["magnitude"].median()),
        "median_target_change": float(table["target_change"].median()),
        "targets_measured_as_output": int(table["target_change"].notna().sum()),
        "constant_profiles": int((group.response.std(axis=1) == 0).sum()),
        "median_cosine_to_mean_response": float(
            table["cosine_to_mean_response"].median()
        ),
        "signal_support": support,
        "genes_with_positive_signal": int((np.nan_to_num(covariance) > 0).sum()),
        "profiles_without_control_in_batch": int(
            (group.batches_with_control == 0).sum()
        ),
    }, table


# -------------------------------------------------------------- one stratum


def fold_blocks(
    group: Group,
    fit: np.ndarray,
    static: Mapping[str, np.ndarray],
    in_vocabulary: np.ndarray,
    settings: Sequence[str],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    """The input blocks of a fold (profiles x width), each transform fit on the
    profiles of ``fit``, and a record for each block."""
    blocks, records = {}, []
    parts = [
        principal_components(values, fit & in_vocabulary, STATIC_RANK)
        for values in static.values()
    ]
    if any(part is None for part in parts):
        records.append({"block": "static", "reason": "too few fit genes for the rank"})
    else:
        blocks["static"] = torch.from_numpy(np.hstack(parts)).to(device)
        records.append({"block": "static", "width": blocks["static"].shape[1]})
    for name in settings:
        values, record = representation(name, group, fit)
        records.append({"block": name, **record})
        if values is not None:
            blocks[name] = torch.from_numpy(np.ascontiguousarray(values)).to(device)
    return blocks, records


#: an arm: its name, its input blocks, and whether its last block is read from
#: another gene (``SHUFFLES`` arms, ``<name>:<i>``)
Arm = tuple[str, tuple[str, ...], bool]
#: the fit profiles of a fold -> its blocks (profiles x width) and their records
BlockMaker = Callable[
    [np.ndarray], tuple[dict[str, torch.Tensor], list[dict[str, Any]]]
]
COMMON = "raw_minus_common"


def main_arms(settings: Sequence[str]) -> list[Arm]:
    """The arm matrix of the design, and ``V`` plus the raw response less the mean
    response of the fit profiles (the common effect)."""
    arms: list[Arm] = [("V", ("V",), False), ("static", ("static",), False)]
    for name in settings:
        arms += [
            (name, (name,), False),
            (f"static+{name}", ("static", name), False),
            (f"V+{name}", ("V", name), False),
            (f"V+shuffled:{name}", ("V", name), True),
        ]
    return [*arms, (f"V+{COMMON}", ("V", COMMON), False)]


#: what drove the K-562 result: the two scalars of a profile and its components
DRIVER_ARMS: list[Arm] = [
    ("V", ("V",), False),
    ("V+magnitude", ("V", "magnitude"), False),
    ("V+target_change", ("V", "target_change"), False),
    ("V+scalars", ("V", "magnitude", "target_change"), False),
    ("V+pcs", ("V", "pcs"), False),
    ("V+scalars+pcs", ("V", "magnitude", "target_change", "pcs"), False),
    ("V+pcs_without_target", ("V", "pcs_without_target"), False),
]


def learned_vectors(group: Group, line: str, cohort: Cohort) -> np.ndarray:
    """``V`` of each target of the stratum in ``line`` (zero: no vector)."""
    at = np.array([cohort.genes.get(g, -1) for g in group.targets])
    vectors = np.zeros((len(at), cohort.vectors.shape[2]), dtype=np.float32)
    vectors[at >= 0] = cohort.vectors[cohort.lines[line]][at[at >= 0]]
    return vectors


def main_blocks(
    group: Group,
    line: str,
    cohort: Cohort,
    settings: Sequence[str],
    device: torch.device,
) -> BlockMaker:
    at = np.array([cohort.genes.get(g, -1) for g in group.targets])
    in_vocabulary = at >= 0
    static = {
        name: np.where(in_vocabulary[:, None], values[np.maximum(at, 0)], 0.0)
        for name, values in cohort.sources.items()
    }
    learned = torch.from_numpy(learned_vectors(group, line, cohort)).to(device)

    def make(fit: np.ndarray) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
        blocks, records = fold_blocks(
            group, fit, static, in_vocabulary, settings, device
        )
        common = group.response - group.response[fit].mean(axis=0)
        return {
            "V": learned,
            COMMON: torch.from_numpy(common).to(device),
            **blocks,
        }, records

    return make


def driver_blocks(
    group: Group, learned: np.ndarray, device: torch.device
) -> BlockMaker:
    """The blocks of ``DRIVER_ARMS``: the L2 norm of a profile, the change of its own
    target, ``STATIC_RANK`` response PCs, and the PCs of the response with the
    own-target coordinate at the control's value, 0."""
    own, rows = group.own, np.arange(len(group.targets))
    measured = own >= 0
    change = np.where(measured, group.response[rows, np.maximum(own, 0)], 0.0)
    without = group.response.copy()
    without[rows[measured], own[measured]] = 0.0
    fixed = {
        "V": learned,
        "magnitude": np.linalg.norm(group.response, axis=1, keepdims=True),
        "target_change": change[:, None].astype(np.float32),
    }

    def make(fit: np.ndarray) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
        parts = dict(fixed)
        for name, values in (("pcs", group.response), ("pcs_without_target", without)):
            scores = principal_components(values, fit, STATIC_RANK)
            if scores is not None:
                parts[name] = scores
        return {k: torch.from_numpy(v).to(device) for k, v in parts.items()}, []

    return make


def probe_rows(
    count: int,
    a: np.ndarray,
    b: np.ndarray,
    label: np.ndarray,
    list_id: np.ndarray,
    make_blocks: BlockMaker,
    arms: Sequence[Arm],
    device: torch.device,
) -> dict[str, Any]:
    """Every reader fit of the ``arms`` on rows of one line: ``a`` and ``b`` are the
    profiles (of ``count``) of each row's genes, in stored order. Returns ``pooled``
    (protocol -> arm -> the out-of-fold probability of each row, NaN where none),
    ``folds`` (protocol -> fold -> arm -> the same of that fold alone), the block
    records, the fits that could not be made, how often each row was held, and the
    fold of each row's pair and of each profile's gene."""
    endpoint = np.zeros(count, dtype=bool)
    endpoint[a] = endpoint[b] = True
    screens = {
        k: np.asarray(v) for k, v in pd.Series(list_id).groupby(list_id).indices.items()
    }
    gene_a, gene_b = a.astype(str), b.astype(str)
    row_fold, gene_fold = pair_folds(gene_a, gene_b), gene_folds(count)
    out: dict[str, Any] = {
        "pooled": {}, "folds": {}, "blocks": [], "missing": [], "times_held": {},
        "row_fold": row_fold, "gene_fold": gene_fold,
    }  # fmt: skip
    for protocol in PROTOCOLS:
        total: dict[str, np.ndarray] = {}
        times: dict[str, np.ndarray] = {}
        out["folds"][protocol] = []
        shared = None
        for fold in range(FOLDS):
            held_gene, held_row = held(protocol, fold, row_fold, gene_fold, a, b)
            # held pairs: one set of transforms and of shuffles for the five folds
            own_fold = fold if protocol == "genes" else None
            if shared is None or protocol == "genes":
                shared = make_blocks(~held_gene)
                out["blocks"] += [
                    {"protocol": protocol, "fold": own_fold, **record}
                    for record in shared[1]
                ]
            blocks = shared[0]
            seed = (SEED, PROTOCOLS.index(protocol), own_fold or 0)
            sources = [
                shuffled_source(endpoint, held_gene, (*seed, i))
                for i in range(SHUFFLES)
            ]
            scores: dict[str, np.ndarray] = {}
            for name, index in screens.items():
                fit = ~held_row[index]
                reason = None
                if fit.all():
                    reason = "no held row"
                elif len(np.unique(label[index][fit])) < 2:
                    reason = "one class in the fit rows"
                if reason:
                    out["missing"].append(
                        {"protocol": protocol, "fold": fold, "list_id": name,
                         "reason": reason, "rows": int((~fit).sum())}
                    )  # fmt: skip
                    continue
                cache: dict[str, torch.Tensor] = {}

                def phi(block: str, source: np.ndarray | None = None) -> torch.Tensor:
                    """The pair features of a block; a small block of the genes
                    themselves is kept for the next arm."""
                    if source is None and block in cache:
                        return cache[block]
                    ia, ib = a[index], b[index]
                    if source is not None:
                        ia, ib = np.maximum(source[ia], 0), np.maximum(source[ib], 0)
                    values = pair_features(
                        blocks[block],
                        torch.from_numpy(ia).to(device),
                        torch.from_numpy(ib).to(device),
                    )
                    if source is None and values.shape[1] <= 1024:
                        cache[block] = values
                    return values

                def score(
                    arm: str, parts: Sequence[torch.Tensor], usable: np.ndarray
                ) -> None:
                    use = fit & usable
                    if len(np.unique(label[index][use])) < 2:
                        out["missing"].append(
                            {"protocol": protocol, "fold": fold, "list_id": name,
                             "arm": arm, "reason": "one class in the usable fit rows",
                             "rows": int((~fit & usable).sum())}
                        )  # fmt: skip
                        return
                    probability = reader_scores(
                        torch.cat(list(parts), dim=1), label[index], use
                    )
                    keep = ~fit & usable
                    scores.setdefault(arm, np.full(len(label), np.nan))[index[keep]] = (
                        probability[keep]
                    )

                every = np.ones(len(index), dtype=bool)
                for arm, names, shuffled in arms:
                    if any(block not in blocks for block in names):
                        continue
                    if not shuffled:
                        score(arm, [phi(block) for block in names], every)
                        continue
                    for i, source in enumerate(sources):
                        usable = (source[a[index]] >= 0) & (source[b[index]] >= 0)
                        parts = [phi(block) for block in names[:-1]]
                        score(f"{arm}:{i}", [*parts, phi(names[-1], source)], usable)
            out["folds"][protocol].append(scores)
            log.info("%s fold %d: %d arms scored", protocol, fold, len(scores))
            for arm, values in scores.items():
                seen = np.isfinite(values)
                total.setdefault(arm, np.zeros(len(label)))[seen] += values[seen]
                times.setdefault(arm, np.zeros(len(label)))[seen] += 1
        with np.errstate(invalid="ignore"):
            out["pooled"][protocol] = {arm: total[arm] / times[arm] for arm in total}
        if "V" in times:
            out["times_held"][protocol] = np.bincount(
                times["V"].astype(int), minlength=3
            ).tolist()
    return out


def screen_table(rows: pd.DataFrame, scores: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """The four metrics and their mean of each arm on each genetic two-class screen
    of ``rows``, on the rows the arm scored."""
    keys = [k for k in LIST_KEYS if k != "split"]
    parts = []
    for arm, score in scores.items():
        seen = np.isfinite(score)
        if not seen.any():
            continue
        frame = rows.loc[seen, [*keys, "label"]].assign(
            split="train", scorer=arm, score=score[seen]
        )
        parts.append(screen_metrics(list_records(frame, TOP_K)))
    if not parts:
        return pd.DataFrame(columns=[*keys, "arm", "pairs", "positives", *VALUES])
    table = pd.concat(parts, ignore_index=True).rename(columns={"scorer": "arm"})
    table[MEAN_OF_FOUR] = table[METRICS].mean(axis=1, skipna=False)
    return table[[*keys, "arm", "pairs", "positives", *VALUES]]


# ------------------------------------------------------------------ the summary


def arm_parts(arm: str) -> tuple[str, str]:
    """(kind, response setting) of an arm name."""
    if arm in ("V", "static"):
        return ("learned" if arm == "V" else "static"), ""
    if arm.startswith("V+shuffled:"):
        return "shuffled", arm.split(":")[1]
    if arm.startswith("V+"):
        return "learned_plus", arm[2:]
    if arm.startswith("static+"):
        return "static_plus", arm[7:]
    return "response", arm


def shuffle_mean(table: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """``table`` with the shuffles of a setting replaced by the mean of their metric
    values (scores, not logits)."""
    name = table["arm"].str.replace(r"^(V\+shuffled:[^:]+):\d+$", r"\1", regex=True)
    return table.assign(arm=name).groupby([*keys, "arm"], as_index=False)[VALUES].mean()


def with_differences(screens: pd.DataFrame) -> pd.DataFrame:
    """Per screen and arm: the gain of the lead values over ``V`` on the same screen
    and, for a ``V`` plus response arm, the gap to its shuffled arm."""
    out = screens.copy()
    for value in LEAD:
        wide = screens.pivot(index=SCREEN, columns="arm", values=value)
        shuffled = wide.filter(regex=r"^V\+shuffled:").rename(
            columns=lambda c: c.replace("V+shuffled:", "V+")
        )
        plus = [c for c in shuffled.columns if c in wide.columns]
        tables = {
            f"{value}_gain": wide.sub(wide["V"], axis=0),
            f"{value}_gap": wide[plus] - shuffled[plus],
        }
        for name, table in tables.items():
            long = table.stack(future_stack=True).rename(name).reset_index()
            out = out.merge(long, on=[*SCREEN, "arm"], how="left")
    return out


def hierarchy(screens: pd.DataFrame, by: Sequence[str]) -> pd.DataFrame:
    """The mean of each value over a study's screens, then over the studies, per
    ``by``; with the number of screens and studies."""
    values = [
        c for c in screens.columns if c in VALUES or c.endswith(("_gain", "_gap"))
    ]
    studies = screens.groupby([*by, "study_id"], dropna=False).agg(
        **{v: (v, "mean") for v in values}, screens=("list_id", "nunique")
    )
    return (
        studies.groupby(list(by), dropna=False)
        .agg(**{v: (v, "mean") for v in values},
             screens=("screens", "sum"), studies=("screens", "size"))
        .reset_index()
    )  # fmt: skip


def summarize(
    screens: pd.DataFrame, folds: pd.DataFrame, bootstrap: Mapping[str, Any]
) -> pd.DataFrame:
    """The summary rows: per stratum (with the range over folds), per line (the
    strata of a line averaged within each screen first) and over the lines (with a
    95% interval from resampling lines, for two lines or more)."""
    screens = with_differences(shuffle_mean(screens, SCREEN))
    stratum = hierarchy(screens, ["stratum", "model_id", "protocol", "arm"])
    if len(folds):
        per_fold = with_differences(
            shuffle_mean(folds, [*SCREEN, "fold"])
            .rename(columns={"protocol": "p"})
            .assign(protocol=lambda t: t["p"] + ":" + t["fold"].astype(str))
        )
        ranges = hierarchy(per_fold, ["stratum", "p", "fold", "arm"]).rename(
            columns={"p": "protocol"}
        )
        ranges = ranges.groupby(["stratum", "protocol", "arm"]).agg(
            **{f"{v}_fold_{f}": (v, f) for v in (*LEAD, f"{LEAD[0]}_gain")
               for f in ("min", "max")}
        )  # fmt: skip
        stratum = stratum.merge(
            ranges.reset_index(), on=["stratum", "protocol", "arm"], how="left"
        )
    values = [
        c for c in screens.columns if c in VALUES or c.endswith(("_gain", "_gap"))
    ]
    merged = screens.groupby(
        ["model_id", "protocol", "study_id", "list_id", "arm"], as_index=False
    )[values].mean()
    line = hierarchy(merged, ["model_id", "protocol", "arm"])
    rows = []
    for (protocol, arm), part in line.groupby(["protocol", "arm"]):
        row: dict[str, Any] = {"protocol": protocol, "arm": arm, "lines": len(part)}
        for value in values:
            defined = part[value].dropna().to_numpy()
            row[value] = float(defined.mean()) if len(defined) else np.nan
            if len(defined) > 1 and value.endswith(("_gain", "_gap")):
                row[f"{value}_low"], row[f"{value}_high"] = line_mean_interval(
                    defined,
                    repeats=int(bootstrap["repeats"]),
                    seed=int(bootstrap["seed"]),
                )
        rows.append(row)
    table = pd.concat(
        [stratum.assign(level="stratum"), line.assign(level="line"),
         pd.DataFrame(rows).assign(level="lines")],
        ignore_index=True,
    )  # fmt: skip
    parts = table["arm"].map(arm_parts)
    return table.assign(kind=parts.str[0], setting=parts.str[1])


# ------------------------------------------------------------------------ run


def inventory(config: Mapping[str, Any], built: Mapping[str, int]) -> pd.DataFrame:
    """One row for every dataset of the manifest: its profiles by class, with the
    doubles and multiples counted here alone (``doubles``: whether the dataset's
    double perturbations are designed pairs or cells with two vectors), and whether
    its responses are built."""
    table = pd.read_parquet(config["perturbations"])
    rows = []
    for name in read_json(Path(config["manifest"]))["datasets"]:
        part = table[table["dataset"] == name]
        single = part[part["perturbation_class"] == "single"]
        classes = part["perturbation_class"].value_counts()
        rows.append(
            {"dataset": name, "lines": part["cell_line"].nunique(),
             "conditions": part["condition"].nunique(),
             "cells": int(part["n_cells"].sum()),
             **{f"profiles_{c}": int(n) for c, n in classes.items()},
             "single_targets": single["targets"].nunique(),
             "strata": built.get(name, 0),
             "doubles": "designed pairs" if name in config["designed_pairs"]
             else "two vectors in a cell",
             "reason": "responses not built" if name not in built
             else "" if built[name] else "no population with a matched control"}
        )  # fmt: skip
    return pd.DataFrame(rows).fillna(0)


def stratum_rows(
    group: Group, line: str, cohort: Cohort
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """The rows a probed stratum is fit on (the labelled genetic rows of its line
    with both genes covered, in the two-class screens, in stored order), every
    genetic screen of the line with its rows by covered genes and why it is not
    probed, and the line's labelled genetic rows with zero, one and two covered
    genes."""
    covered = {g for g in group.targets if g in cohort.genes}
    of_line = cohort.labels[
        (cohort.labels["model_id"] == line) & (cohort.labels["condition"] == HEADLINE)
    ]
    ends = of_line["gene_a"].isin(covered).to_numpy().astype(int)
    ends += of_line["gene_b"].isin(covered).to_numpy()
    counts = {f"sl_rows_{k}_covered": int((ends == k).sum()) for k in range(3)}
    keys = [k for k in LIST_KEYS if k != "split"]
    screens = (
        of_line.assign(one=ends == 1, two=ends == 2,
                       positive=(ends == 2) & (of_line["label"] == 1).to_numpy())
        .groupby(keys)
        .agg(rows=("label", "size"), rows_1_covered=("one", "sum"),
             rows_2_covered=("two", "sum"), positives_2_covered=("positive", "sum"))
        .reset_index()
    )  # fmt: skip
    one_class = screens["positives_2_covered"].isin([0]) | (
        screens["positives_2_covered"] == screens["rows_2_covered"]
    )
    screens["reason"] = np.select(
        [screens["rows_2_covered"] == 0, one_class],
        ["no row with both genes covered", "one class in the covered rows"],
        "",
    )
    probed = screens.loc[screens["reason"] == "", "list_id"]
    rows = of_line[(ends == 2) & of_line["list_id"].isin(probed).to_numpy()]
    return rows.reset_index(drop=True), screens, counts


def write_scores(
    out: Path,
    prefix: str,
    rows: pd.DataFrame,
    result: Mapping[str, Any],
    tags: Mapping[str, str],
) -> None:
    """``<prefix>screens.parquet`` (the pooled out-of-fold scores),
    ``<prefix>folds.parquet`` (each fold alone) and ``<prefix>missing_fits.csv`` of
    the fits of ``result``."""
    pd.DataFrame(result["missing"]).assign(stratum=tags["stratum"]).to_csv(
        out / f"{prefix}missing_fits.csv", index=False
    )
    write_parquet(
        out / f"{prefix}screens.parquet",
        pd.concat(
            [screen_table(rows, result["pooled"][p]).assign(**tags, protocol=p)
             for p in PROTOCOLS],
            ignore_index=True,
        ),
    )  # fmt: skip
    write_parquet(
        out / f"{prefix}folds.parquet",
        pd.concat(
            [screen_table(rows, scores).assign(**tags, protocol=p, fold=fold)
             for p in PROTOCOLS
             for fold, scores in enumerate(result["folds"][p])],
            ignore_index=True,
        ),
    )  # fmt: skip


def run_stratum(
    group: Group,
    cohort: Cohort,
    settings: Sequence[str],
    device: torch.device,
    out: Path,
) -> None:
    """The record of one stratum, the reliability of its profiles (not of an
    excluded patient) and, for a probed one, its fits, into ``out``. The record is
    written last: its presence marks the stratum as done."""
    name, line = name_of(group), cohort.line_of(group)
    role = cohort.role(line)
    record = {
        "stratum": name, "dataset": group.dataset, "cell_line": group.cell_line,
        "model_id": line, "condition": group.condition,
        "target_modality": group.target_modality, "role": role,
        "profiles": len(group.targets),
        "targets_with_vector": sum(g in cohort.genes for g in group.targets),
        "targets_without_vector": sum(g not in cohort.genes for g in group.targets),
        "control_cells": group.n_control, "cells": int(group.n.sum()),
        "median_cells": float(np.median(group.n)),
        "readout_genes": len(group.genes),
        "readout_genes_with_ambiguous_symbol": group.dropped_genes,
        "lines_in_the_signal": 1 + len(group.siblings),
    }  # fmt: skip
    if role in ELIGIBLE:  # no measurement analysis of an excluded patient
        summary, table = noise_summary(group)
        record |= summary
        write_parquet(out / "reliability.parquet", table.assign(stratum=name))
    if role == "probe":
        rows, screens, counts = stratum_rows(group, line, cohort)
        screens.assign(stratum=name).to_csv(out / "coverage.csv", index=False)
        record |= counts | {
            "probe_rows": len(rows),
            "probe_positives": int(rows["label"].sum()),
            "probe_screens": rows["list_id"].nunique(),
        }
        if len(rows):
            log.info(
                "%s: %d rows, %d screens", name, len(rows), record["probe_screens"]
            )
            targets = pd.Index(group.targets)
            a, b = (
                targets.get_indexer(rows["gene_a"]),
                targets.get_indexer(rows["gene_b"]),
            )
            label, tags = rows["label"].to_numpy(), {"stratum": name, "model_id": line}
            result = probe_rows(
                len(targets), a, b, label, rows["list_id"].to_numpy(),
                main_blocks(group, line, cohort, settings, device),
                main_arms(settings), device,
            )  # fmt: skip
            for protocol, times in result["times_held"].items():
                record |= {
                    f"rows_held_{k}_times_{protocol}": n for k, n in enumerate(times)
                }
            pd.DataFrame(result["blocks"]).assign(stratum=name).to_csv(
                out / "representations.csv", index=False
            )
            write_scores(out, "", rows, result, tags)
            write_npz(
                out / "predictions.npz",
                **{c: rows[c].to_numpy(str) for c in ("list_id", "gene_a", "gene_b")},
                label=label, pair_fold=result["row_fold"],
                gene_fold_a=result["gene_fold"][a], gene_fold_b=result["gene_fold"][b],
                **{f"{p}/{arm}": values.astype(np.float32)
                   for p in PROTOCOLS for arm, values in result["pooled"][p].items()},
            )  # fmt: skip
            # the driver arms, on the rows whose two targets are measured as outputs
            own = group.own
            both = (own[a] >= 0) & (own[b] >= 0)
            record["driver_rows"] = int(both.sum())
            if len(np.unique(label[both])) == 2:
                part = rows[both].reset_index(drop=True)
                result = probe_rows(
                    len(targets), a[both], b[both], label[both],
                    part["list_id"].to_numpy(),
                    driver_blocks(group, learned_vectors(group, line, cohort), device),
                    DRIVER_ARMS, device,
                )  # fmt: skip
                write_scores(out, "drivers_", part, result, tags)
    write_json(out / "record.json", record)
    log.info("%s: %s", name, role)


def run(
    config: Mapping[str, Any],
    run_id: str,
    device: str,
    settings: Sequence[str] = SETTINGS,
    datasets: Sequence[str] | None = None,
) -> Path:
    """Every built dataset of the manifest (or ``datasets``), stratum by stratum into
    ``strata/<dataset>/<stratum>/``; a stratum with a record is not run again. With
    every dataset (no ``datasets``), the tables of the run follow."""
    out = Path(config["output_root"]) / "perturbseq_probe" / run_id
    cohort = load_cohort(config)
    names = list(read_json(Path(config["manifest"]))["datasets"])
    unknown = sorted(set(datasets or ()) - set(names))
    if unknown:
        raise ValueError(f"not datasets of the manifest: {unknown}")
    for dataset in datasets or names:
        folder = Path(config["responses"]) / dataset
        if not (folder / "manifest.json").exists():
            continue
        done = out / "strata" / dataset / "strata.json"
        if done.exists():
            continue
        strata = []
        groups = load_groups(folder)
        for group in groups:
            # the other eligible lines of the source: their profiles enter the signal
            group.siblings = [
                other for other in groups
                if other is not group
                and (other.condition, other.target_modality)
                == (group.condition, group.target_modality)
                and cohort.role(cohort.line_of(other)) in ELIGIBLE
            ]  # fmt: skip
        for group in groups:
            strata.append(name_of(group).replace(":", "__").replace("/", "_"))
            target = done.parent / strata[-1]
            if not (target / "record.json").exists():
                target.mkdir(parents=True, exist_ok=True)
                run_stratum(group, cohort, settings, torch.device(device), target)
        write_json(done, strata)
    if datasets is None:
        # the two modules import this one
        from src.experiments.sl import perturbseq_gi_check, perturbseq_lines

        perturbseq_lines.run(config, cohort, out, device)
        perturbseq_gi_check.run(config, cohort, out)
        write_report(config, out, settings)
    return out


def write_report(config: Mapping[str, Any], out: Path, settings: Sequence[str]) -> None:
    """The tables of a run from the strata on disk."""
    built = {
        path.parent.name: len(read_json(path))
        for path in sorted((out / "strata").glob("*/strata.json"))
    }
    folders = sorted(path.parent for path in (out / "strata").glob("*/*/record.json"))
    strata = pd.DataFrame([read_json(folder / "record.json") for folder in folders])

    def gathered(name: str) -> pd.DataFrame:
        read = pd.read_parquet if name.endswith(".parquet") else pd.read_csv
        parts = [read(f / name) for f in folders if (f / name).exists()]
        parts = [part for part in parts if len(part)]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    screens, folds = gathered("screens.parquet"), gathered("folds.parquet")
    summary = (
        summarize(screens, folds, config["bootstrap"]) if len(screens) else screens
    )
    drivers = gathered("drivers_screens.parquet")
    if len(drivers):
        summarize(
            drivers, gathered("drivers_folds.parquet"), config["bootstrap"]
        ).to_csv(out / "drivers.csv", index=False)
    inventory(config, built).to_csv(out / "inventory.csv", index=False)
    strata.to_csv(out / "strata.csv", index=False)
    for name in ("coverage.csv", "representations.csv", "missing_fits.csv"):
        gathered(name).to_csv(out / name, index=False)
    if len(screens):
        write_parquet(out / "screens.parquet", screens)
        write_parquet(out / "folds.parquet", folds)
        summary.to_csv(out / "summary.csv", index=False)
    write_text(out / "probe.md", markdown(strata, summary))
    over = summary[summary["level"] != "stratum"] if len(summary) else summary
    write_json(
        out / "probe.json",
        {"config": config, "git": git_revision(), "settings": list(settings),
         "folds": FOLDS, "shuffles": SHUFFLES, "seed": SEED,
         "strata": strata.to_dict("records"), "summary": over.to_dict("records")},
    )  # fmt: skip


def markdown(strata: pd.DataFrame, summary: pd.DataFrame) -> str:
    """The run's tables: the probed strata, then per protocol the response settings
    as rows, over the lines."""
    lines = ["# Perturb-seq probe", ""]
    probed = strata[strata["role"] == "probe"] if len(strata) else strata
    if len(probed) and "probe_rows" in probed:
        probed = probed[probed["probe_rows"].fillna(0) > 0]
        lines += [
            "Table 1. The probed source strata: labelled genetic SL rows with a vector "
            "and a measured response for both genes, in two-class screens.", "",
            "| Source stratum | Line | Profiles | Rows | Positives | Screens "
            "| Median half correlation |",
            "|---|---|---|---|---|---|---|",
            *[
                f"| {r.stratum} | {r.model_id} | {r.profiles:,} "
                f"| {int(r.probe_rows):,} | {int(r.probe_positives):,} "
                f"| {int(r.probe_screens)} | {r.median_half_correlation:.2f} |"
                for r in probed.itertuples()
            ], "",
        ]  # fmt: skip
    if not len(summary):
        return "\n".join([*lines, "No stratum had a row to probe.", ""])
    over = summary[summary["level"] == "lines"]
    names = {"pairs": "held pairs", "genes": "held genes"}
    number = 2
    for protocol in PROTOCOLS:
        part = over[over["protocol"] == protocol].set_index("arm")
        if part.empty:
            continue
        for value, title in zip(LEAD, ("four-metric mean", "normalized AUPRC")):
            reference = ", ".join(
                f"{label} {part.loc[arm, value]:.3f}"
                for arm, label in (
                    ("static", "static reference"),
                    ("V", "learned reference V"),
                )
                if arm in part.index
            )
            lines += [
                f"Table {number}. {title}, {names[protocol]}, mean over the lines "
                f"with the arm (of {int(part['lines'].max())}). On all of them: "
                f"{reference}. Lines: those with V plus response; V, same lines: V on "
                "them. Gain: V plus response minus V. Gap: V plus response minus V "
                "plus the response of another gene.", "",
                "| Response | Lines | Alone | Static + response | V, same lines "
                "| V + response | V + shuffled | Gain over V | Gap to shuffle |",
                "|---|---|---|---|---|---|---|---|---|",
            ]  # fmt: skip
            number += 1
            for setting in dict.fromkeys(over["setting"]):
                if not setting or f"V+{setting}" not in part.index:
                    continue

                def cell(arm: str, column: str = value) -> str:
                    if arm not in part.index or pd.isna(part.loc[arm, column]):
                        return "–"
                    text = (
                        f"{part.loc[arm, column]:+.3f}"
                        if column != value
                        else f"{part.loc[arm, column]:.3f}"
                    )
                    low = part.loc[arm].get(f"{column}_low")
                    if low is not None and not pd.isna(low):
                        text += f" [{low:+.3f}, {part.loc[arm, f'{column}_high']:+.3f}]"
                    return text

                with_response = part.loc[f"V+{setting}"]
                same = with_response[value] - with_response[f"{value}_gain"]
                lines.append(
                    f"| {setting} | {int(with_response['lines'])} | {cell(setting)} | "
                    f"{cell(f'static+{setting}')} | {same:.3f} | "
                    f"{cell(f'V+{setting}')} | {cell(f'V+shuffled:{setting}')} | "
                    f"{cell(f'V+{setting}', f'{value}_gain')} | "
                    f"{cell(f'V+{setting}', f'{value}_gap')} |"
                )
            lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--datasets", nargs="+", help="these datasets alone, without the tables"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    out = run(
        load_config(args.config), args.run_id, args.device, datasets=args.datasets
    )
    print(f"Perturb-seq probe: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
