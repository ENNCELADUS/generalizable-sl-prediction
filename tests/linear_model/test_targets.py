"""Train-only metric definitions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.linear_model.targets import fit_definitions, fit_definitions_on, residual_frame
from src.data.splits import FixedSplit

SETTINGS = {
    "variable_gene_min_observations": 3,
    "variable_gene_percentile": 50,
    "selective_min_lines": 1,
    "selective_max_fraction": 0.9,
    "residual_sd_floor_percentile": 10,
}


def test_definitions_use_labelled_training_lines_only():
    rng = np.random.default_rng(0)
    lines = [f"T{i}" for i in range(6)] + ["V1", "V2"]
    effect = pd.DataFrame(
        rng.normal(-0.3, 0.4, (8, 4)), index=lines, columns=["A", "B", "C", "D"]
    )
    effect.loc["V1"] = 100.0  # a validation value must not move any fit
    effect.loc["T0":"T4", "D"] = np.nan  # D has one training label: dropped
    split = FixedSplit(train=tuple(lines[:6]), val=("V1", "V2"), test=())
    definitions = fit_definitions(effect, split, ["A", "B", "C", "D"], SETTINGS)
    assert definitions.genes == ("A", "B", "C")
    assert np.isclose(definitions.gene_means["A"], effect.loc["T0":"T5", "A"].mean())
    residual = residual_frame(effect, ["V2"], definitions)
    assert np.isclose(
        residual.loc["V2", "B"], effect.loc["V2", "B"] - definitions.gene_means["B"]
    )


def test_the_definitions_fit_on_the_named_lines_only():
    rng = np.random.default_rng(1)
    lines = ["L1", "L2", "L3", "L4", "U1"]
    effect = pd.DataFrame(
        rng.normal(-0.4, 0.5, (len(lines), 4)),
        index=lines,
        columns=["A", "B", "C", "D"],
    )
    effect.loc["L4"] = 100.0
    effect.loc["U1"] = -100.0
    effect.loc[["L1", "L2"], "D"] = np.nan  # D has only 1 label on L1..L3: dropped
    named = fit_definitions_on(
        effect, ["L1", "L2", "L3"], ["A", "B", "C", "D"], SETTINGS
    )
    altered = effect.copy()
    altered.loc["L4"] = -500.0
    altered.loc["U1"] = 500.0
    again = fit_definitions_on(
        altered, ["L1", "L2", "L3"], ["A", "B", "C", "D"], SETTINGS
    )
    assert named.genes == ("A", "B", "C") == again.genes
    assert named.selective == again.selective and named.variable == again.variable
    pd.testing.assert_series_equal(named.gene_means, again.gene_means)
    pd.testing.assert_series_equal(named.residual_scale, again.residual_scale)

    split = FixedSplit(
        train=("L1", "L2", "L3", "U1"),
        val=("L4",),
        test=(),
        unlabeled_train=("U1",),
    )
    by_split = fit_definitions(effect, split, ["A", "B", "C", "D"], SETTINGS)
    by_lines = fit_definitions_on(
        effect, split.supervised_train, ["A", "B", "C", "D"], SETTINGS
    )
    assert by_split.genes == by_lines.genes
    assert by_split.selective == by_lines.selective
    assert by_split.variable == by_lines.variable
    pd.testing.assert_series_equal(by_split.gene_means, by_lines.gene_means)
    pd.testing.assert_series_equal(by_split.residual_scale, by_lines.residual_scale)
