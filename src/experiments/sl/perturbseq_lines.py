"""The cross-line contrasts of the Perturb-seq probe (``perturbseq_probe``).

Design: ``docs/specs/2026-12-15-perturbseq-probing-design.md`` §4 (local). Strata
are **compatible** when they are of one assay (one dataset, or the datasets of one
group of ``assay_groups`` of the config) and have the same condition and target
modality: a line effect is not read from two unmatched assays. The
response of a line for a gene is the mean over the line's compatible strata, on the
readout genes that every stratum of the contrast measures (the shared axis); its
input block is ``RANK`` principal components in one basis for all lines.

**Line contrast** (does the correct line matter?), per probed stratum: ``V`` plus the
response of the gene in the matched line, in one other line (the donor line with the
most shared targets, then the lowest ID), in the mean of the other lines, and the
matched response of another gene. Donors are the lines of other patients that no
split rule excludes. Rows: the stratum's probe rows whose two genes the single donor
has. The folds and the readers are those of the probe; the basis is fit on the fit
profiles of the stratum and of the donors.

**Transfer of a frozen reader** (can the result transfer across lines?), per SL study
with compatible strata of probed lines of two or more patients: each line is held
in turn; one reader is fit on the study's rows of the lines of the other patients
(with the screen's design as one more input) and scores the held line's rows.
Arms: ``V``; ``V`` plus the matched response (the held line's own measured response
at evaluation); ``V`` plus the mean response of the other lines at evaluation (the
same reader). The basis is fit without the profiles of the held patient. ``V`` is of
the one stage-one model, which has read the GeneEffect of the held line: the contrast
holds out the reader's SL rows, not stage one.

``paired`` gives the differences between two arms on the same screens (matched minus
pooled, matched minus ``V``, ...): per screen, then the screens of a study, the
studies of a line, the lines, with a 95% interval from resampling lines.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from src.data.io import read_json, write_json, write_parquet
from src.eval.metrics import line_mean_interval
from src.experiments.sl import perturbseq_probe as probe
from src.experiments.sl.benchmark_baselines import HEADLINE
from src.experiments.sl.perturbseq_response import Group, load_groups

log = logging.getLogger(__name__)

RANK = 16
LINE_ARMS: list[probe.Arm] = [
    ("V", ("V",), False),
    ("V+matched", ("V", "matched"), False),
    ("V+single_other_line", ("V", "single_other_line"), False),
    ("V+pooled_other_lines", ("V", "pooled_other_lines"), False),
    ("V+shuffled:matched", ("V", "matched"), True),
]


LINE_PAIRS = [
    ("V+matched", "V"), ("V+matched", "V+pooled_other_lines"),
    ("V+matched", "V+single_other_line"), ("V+matched", "V+shuffled:matched"),
    ("V+pooled_other_lines", "V"), ("V+single_other_line", "V"),
]  # fmt: skip
TRANSFER_PAIRS = [
    ("V+matched", "V"), ("V+matched", "V+pooled_other_lines"),
    ("V+pooled_other_lines", "V"),
]  # fmt: skip


def paired(
    screens: pd.DataFrame,
    pairs: Sequence[tuple[str, str]],
    bootstrap: Mapping[str, Any],
) -> pd.DataFrame:
    """The mean over the lines of an arm minus another on the same screens (the
    strata of a line averaged inside a screen first), for the two lead values."""
    rows = []
    for value in probe.LEAD:
        wide = screens.pivot_table(
            index=["protocol", "model_id", "study_id", "list_id"],
            columns="arm", values=value,
        )  # fmt: skip
        for arm, reference in pairs:
            if arm not in wide or reference not in wide:
                continue
            difference = (wide[arm] - wide[reference]).dropna()
            line = (
                difference.groupby(["protocol", "model_id", "study_id"]).mean()
                .groupby(["protocol", "model_id"]).mean()
            )  # fmt: skip
            for protocol, part in line.groupby("protocol"):
                row = {
                    "protocol": protocol, "contrast": f"{arm} minus {reference}",
                    "value": value, "lines": len(part), "mean": part.mean(),
                }  # fmt: skip
                if len(part) > 1:
                    row["low"], row["high"] = line_mean_interval(
                        part.to_numpy(), repeats=int(bootstrap["repeats"]),
                        seed=int(bootstrap["seed"]),
                    )  # fmt: skip
                rows.append(row)
    return pd.DataFrame(rows)


def shared_axis(groups: Sequence[Group]) -> list[str]:
    """The readout genes every stratum of ``groups`` measures, sorted."""
    return sorted(set.intersection(*(set(g.genes) for g in groups)))


def on_axis(group: Group, axis: Sequence[str]) -> pd.DataFrame:
    """The responses of a stratum on ``axis`` (index: its targets)."""
    columns = pd.Index(group.genes).get_indexer(axis)
    return pd.DataFrame(group.response[:, columns], index=group.targets)


def line_mean(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """The response of a line for each of its targets: the mean over its strata."""
    return pd.concat(tables).groupby(level=0, sort=True).mean()


def fit_basis(parts: Sequence[np.ndarray]) -> PCA | None:
    values = np.vstack(parts)
    if min(values.shape) <= RANK:
        return None
    return PCA(RANK, svd_solver="randomized", random_state=probe.SEED).fit(values)


def line_blocks(
    group: Group,
    learned: np.ndarray,
    matched: pd.DataFrame,
    donors: Mapping[str, pd.DataFrame],
    single: str,
    device: torch.device,
) -> probe.BlockMaker:
    """The blocks of ``LINE_ARMS`` for a stratum: ``matched`` (its responses on the
    axis) and the responses of each donor line."""
    targets = pd.Index(group.targets)
    pooled = line_mean(list(donors.values()))

    def placed(table: pd.DataFrame, basis: PCA) -> np.ndarray:
        """The components of ``table`` at the stratum's profiles (zero: no donor)."""
        out = np.zeros((len(targets), RANK), dtype=np.float32)
        at = targets.get_indexer(table.index)
        out[at[at >= 0]] = basis.transform(table.to_numpy()[at >= 0])
        return out

    def make(fit: np.ndarray) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
        held = set(targets[~fit])
        basis = fit_basis(
            [matched.to_numpy()[fit],
             *[t.to_numpy()[~t.index.isin(held)] for t in donors.values()]]
        )  # fmt: skip
        if basis is None:
            return {"V": torch.from_numpy(learned).to(device)}, []
        parts = {
            "V": learned,
            "matched": basis.transform(matched.to_numpy()).astype(np.float32),
            "single_other_line": placed(donors[single], basis),
            "pooled_other_lines": placed(pooled, basis),
        }
        return {k: torch.from_numpy(v).to(device) for k, v in parts.items()}, []

    return make


def line_contrast(
    group: Group,
    line: str,
    others: Sequence[tuple[Group, str]],
    cohort: probe.Cohort,
    device: torch.device,
) -> tuple[dict[str, Any], pd.DataFrame | None, dict[str, Any] | None]:
    """The record of a stratum's line contrast, and its rows and fits (None: the
    reason is in the record). ``others``: the eligible compatible strata."""
    name = probe.name_of(group)
    patient = cohort.patient.get(line, line)
    donors = [(g, m) for g, m in others if cohort.patient.get(m, m) != patient]
    record: dict[str, Any] = {"stratum": name, "model_id": line}
    if not donors:
        return record | {"reason": "no compatible stratum of another line"}, None, None
    axis = shared_axis([group, *(g for g, _ in donors)])
    record |= {"donor_strata": len(donors), "shared_readout_genes": len(axis)}
    if len(axis) <= RANK:
        return record | {"reason": "the shared axis is under the rank"}, None, None
    by_line: dict[str, list[pd.DataFrame]] = {}
    for g, m in donors:
        by_line.setdefault(m, []).append(on_axis(g, axis))
    lines = {m: line_mean(tables) for m, tables in sorted(by_line.items())}
    shared = {m: int(t.index.isin(group.targets).sum()) for m, t in lines.items()}
    single = max(sorted(shared), key=lambda m: shared[m])
    record |= {
        "donor_lines": len(lines), "single_other_line": single,
        "shared_targets_with_single": shared[single],
        "single_is_pooled": len(lines) == 1,
    }  # fmt: skip
    rows, _, _ = probe.stratum_rows(group, line, cohort)
    has = set(lines[single].index)
    rows = rows[rows["gene_a"].isin(has) & rows["gene_b"].isin(has)]
    rows = rows.reset_index(drop=True)
    record["rows"] = len(rows)
    if rows["label"].nunique() < 2:
        return record | {"reason": "one class in the common rows"}, None, None
    targets = pd.Index(group.targets)
    result = probe.probe_rows(
        len(targets), targets.get_indexer(rows["gene_a"]),
        targets.get_indexer(rows["gene_b"]), rows["label"].to_numpy(),
        rows["list_id"].to_numpy(),
        line_blocks(group, probe.learned_vectors(group, line, cohort),
                    on_axis(group, axis), lines, single, device),
        LINE_ARMS, device,
    )  # fmt: skip
    return record, rows, result


def transfer(
    study: str,
    members: Mapping[str, Sequence[Group]],
    cohort: probe.Cohort,
    device: torch.device,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """The transfer of a frozen reader in one SL study: ``members`` are the compatible
    strata of each probed line of the study. Returns a record and the screen metrics
    of each held line."""
    axis = shared_axis([g for groups in members.values() for g in groups])
    tables = {m: line_mean([on_axis(g, axis) for g in gs]) for m, gs in members.items()}
    labels = cohort.labels
    labels = labels[(labels["study_id"] == study) & (labels["condition"] == HEADLINE)]
    records, screens = [], []
    for held in sorted(members):
        patient = cohort.patient.get(held, held)
        rest = [m for m in sorted(members) if cohort.patient.get(m, m) != patient]
        record: dict[str, Any] = {
            "study_id": study, "model_id": held, "fit_lines": len(rest),
            "shared_readout_genes": len(axis),
        }  # fmt: skip
        basis = (
            None
            if len(axis) <= RANK or not rest
            else fit_basis([tables[m].to_numpy() for m in rest])
        )
        if basis is None:
            records.append(
                record | {"reason": "no line of another patient, or under the rank"}
            )
            continue
        own = {m: pd.DataFrame(basis.transform(t.to_numpy()), index=t.index)
               for m, t in tables.items()}  # fmt: skip
        other = line_mean([tables[m] for m in rest])
        other = pd.DataFrame(basis.transform(other.to_numpy()), index=other.index)
        parts = []
        for m in (*rest, held):
            rows = labels[labels["model_id"] == m]
            has = set(own[m].index) & set(cohort.genes)
            if m == held:  # both arms of the held line on the same rows
                has &= set(other.index)
            parts.append(rows[rows["gene_a"].isin(has) & rows["gene_b"].isin(has)])
        rows = pd.concat(parts, ignore_index=True)
        fit = (rows["model_id"] != held).to_numpy()
        label = rows["label"].to_numpy()
        record |= {"fit_rows": int(fit.sum()), "held_rows": int((~fit).sum())}
        if len(np.unique(label[fit])) < 2 or len(np.unique(label[~fit])) < 2:
            records.append(record | {"reason": "one class in the fit or held rows"})
            continue

        def features(read: Mapping[str, pd.DataFrame] | None) -> torch.Tensor:
            """The pair features of each row from a per-line gene table (None: V)."""
            out = []
            for m, part in rows.groupby("model_id", sort=False):
                if read is None:
                    genes = sorted(set(part["gene_a"]) | set(part["gene_b"]))
                    at = [cohort.genes[g] for g in genes]
                    table = pd.DataFrame(
                        cohort.vectors[cohort.lines[m]][at].astype(np.float32),
                        index=genes,
                    )
                else:
                    table = read[m]
                x = torch.from_numpy(table.to_numpy(np.float32)).to(device)
                a = torch.from_numpy(table.index.get_indexer(part["gene_a"])).to(device)
                b = torch.from_numpy(table.index.get_indexer(part["gene_b"])).to(device)
                out.append((part.index.to_numpy(), probe.pair_features(x, a, b)))
            order = np.argsort(np.concatenate([index for index, _ in out]))
            return torch.cat([values for _, values in out])[torch.from_numpy(order)]

        # the screen's design, the indicator of the benchmark's models
        design = (rows["design"] != "anchor").to_numpy(np.float32)[:, None]
        learned = torch.cat([features(None), torch.from_numpy(design).to(device)], 1)
        matched = features(own)
        pooled = features({**own, held: other})
        scores = {"V": probe.reader_scores(learned.clone(), label, fit)}
        x = torch.cat([learned, matched], dim=1)
        rows_fit = torch.from_numpy(np.flatnonzero(fit)).to(device)
        mean, sd = x[rows_fit].mean(dim=0), x[rows_fit].std(dim=0, unbiased=False)
        sd = torch.where(sd > 0, sd, torch.inf)
        y = torch.from_numpy(label[fit]).to(device, x.dtype)
        w = probe.fit_reader(((x - mean) / sd)[rows_fit], y)
        for arm, block in (("V+matched", matched), ("V+pooled_other_lines", pooled)):
            z = (torch.cat([learned, block], dim=1) - mean) / sd
            scores[arm] = torch.sigmoid(z @ w[:-1] + w[-1]).cpu().numpy().astype(float)
        scores = {arm: np.where(fit, np.nan, values) for arm, values in scores.items()}
        screens.append(
            probe.screen_table(rows, scores).assign(
                stratum=f"{study}:{held}", model_id=held, protocol="held line"
            )
        )
        records.append(record)
    table = pd.concat(screens, ignore_index=True) if screens else pd.DataFrame()
    return records, table


def run(
    config: Mapping[str, Any], cohort: probe.Cohort, out: Path, device: str
) -> None:
    """Both contrasts on every built dataset, into ``out/lines/``."""
    target = out / "lines"
    if (target / "record.json").exists():
        return
    family = {d: name for name, sets in config["assay_groups"].items() for d in sets}
    strata: dict[tuple[str, str, str], list[tuple[Group, str]]] = {}
    for dataset in read_json(Path(config["manifest"]))["datasets"]:
        folder = Path(config["responses"]) / dataset
        if (folder / "manifest.json").exists():
            for group in load_groups(folder, halves=False):
                line = cohort.line_of(group)
                if cohort.role(line) in probe.ELIGIBLE:
                    key = (
                        family.get(dataset, dataset),
                        group.condition,
                        group.target_modality,
                    )
                    strata.setdefault(key, []).append((group, line))
    records, screens, folds = [], [], []
    transfers, tables = [], []
    labels = cohort.labels[cohort.labels["condition"] == HEADLINE]
    studies = labels.groupby("study_id")["model_id"].unique()
    for key, compatible in sorted(strata.items()):
        tags = dict(zip(("assay", "condition", "target_modality"), key))
        probed = [(g, m) for g, m in compatible if cohort.role(m) == "probe"]
        for group, line in probed:
            record, rows, result = line_contrast(
                group, line, compatible, cohort, torch.device(device)
            )
            records.append(tags | record)
            log.info("line contrast %s", record)
            if result is None:
                continue
            of = {"stratum": record["stratum"], "model_id": line}
            for p in probe.PROTOCOLS:
                screens.append(
                    probe.screen_table(rows, result["pooled"][p]).assign(
                        **of, protocol=p
                    )
                )
                folds += [
                    probe.screen_table(rows, scores).assign(**of, protocol=p, fold=fold)
                    for fold, scores in enumerate(result["folds"][p])
                ]
        # the SL studies with probed lines of two or more patients in this assay
        of_line: dict[str, list[Group]] = {}
        for g, m in probed:
            of_line.setdefault(m, []).append(g)
        for study, lines in studies.items():
            members = {m: of_line[m] for m in sorted(lines) if m in of_line}
            if len({cohort.patient.get(m, m) for m in members}) < 2:
                continue
            found, table = transfer(study, members, cohort, torch.device(device))
            transfers += [tags | r for r in found]
            if len(table):
                tables.append(table.assign(**tags))
            log.info("transfer %s %s: %s", study, key, found)
    target.mkdir(parents=True, exist_ok=True)
    if screens:
        screens, folds = (
            pd.concat(screens, ignore_index=True),
            pd.concat(folds, ignore_index=True),
        )
        write_parquet(target / "line_contrast_screens.parquet", screens)
        probe.summarize(screens, folds, config["bootstrap"]).to_csv(
            target / "line_contrast.csv", index=False
        )
        paired(
            probe.shuffle_mean(screens, probe.SCREEN), LINE_PAIRS, config["bootstrap"]
        ).to_csv(target / "line_contrast_paired.csv", index=False)
    if tables:
        table = pd.concat(tables, ignore_index=True)
        write_parquet(target / "transfer_screens.parquet", table)
        paired(table, TRANSFER_PAIRS, config["bootstrap"]).to_csv(
            target / "transfer_paired.csv", index=False
        )
        by = ["assay", "condition", "target_modality", "model_id", "protocol", "arm"]
        table = probe.with_differences(
            table.assign(
                stratum=table[["stratum", "assay", "condition", "target_modality"]].agg(
                    ":".join, axis=1
                )
            )
        )
        probe.hierarchy(table, by).to_csv(target / "transfer.csv", index=False)
    write_json(
        target / "record.json", {"line_contrast": records, "transfer": transfers}
    )
