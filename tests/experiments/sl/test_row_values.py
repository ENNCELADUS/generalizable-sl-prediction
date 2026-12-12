"""The row values of the root-cause plan read the training rows alone."""

import numpy as np
import pandas as pd
import pytest

from src.experiments.sl import row_values


def frame() -> tuple[pd.DataFrame, np.ndarray]:
    """Study S (a low score is SL) in training lines L1, L2 and validation line V;
    study T (a high score is SL) in training line L1. Pair (A, B) is in every
    screen, as (B, A) in L2."""
    records = []
    for study, line, split, sign in [
        ("S", "L1", "train", -1), ("S", "L2", "train", -1), ("S", "V", "val", -1),
        ("T", "L1", "train", 1),
    ]:  # fmt: skip
        for i in range(20):
            a, b = ("A", "B") if i == 0 else (f"G{i}", "H")
            if line == "L2" and i == 0:
                a, b = b, a
            records.append(
                {"study_id": study, "model_id": line, "split": split,
                 "list_id": f"{study}:{line}", "gene_a": a, "gene_b": b,
                 "label": int(i < 2), "score": sign * (20.0 - i)}
            )  # fmt: skip
    rows = pd.DataFrame(records)
    return rows, (rows["split"] == "train").to_numpy()


def test_the_oriented_score_puts_the_called_rows_high_in_every_screen():
    rows, training = frame()
    z = row_values.oriented_z(rows, training)
    assert np.isnan(z[~training]).all()
    for _, screen in rows[training].groupby("list_id"):
        called = z[screen.index[screen["label"] == 1]]
        assert called.min() > z[screen.index[screen["label"] == 0]].max()


def test_the_soft_target_keeps_the_calls_and_grades_the_near_misses():
    rows, training = frame()
    ramp = [[0.8, 0.0], [1.0, 0.5]]
    target = row_values.soft_target(rows, training, ramp, row_values.KEEP_CALLS)
    label = rows["label"].to_numpy()
    assert (target[label == 1] == 1).all()
    assert (target[~training] == label[~training]).all()  # a held-out row: its label
    screen = rows.index[(rows["list_id"] == "S:L1") & (label == 0)]
    # the 18 not-called rows of the screen, from the highest oriented score down
    assert target[screen[0]] == pytest.approx(0.5)
    assert target[screen[1]] == pytest.approx(0.5 * (17 / 18 - 0.8) / 0.2)
    assert (target[screen[4:]] == 0).all()


def test_the_soft_target_grades_every_row_of_both_classes():
    rows, training = frame()
    target = row_values.soft_target(
        rows, training, [[0.0, 0.0], [1.0, 0.2]], [[0.0, 0.6], [1.0, 1.0]]
    )
    label = rows["label"].to_numpy()
    assert (target[~training] == label[~training]).all()  # a held-out row: its label
    for name in ("S:L1", "T:L1"):  # a low score is SL in S, a high score in T
        screen = rows.index[rows["list_id"] == name]
        # the stronger of the two calls has 1, the weaker the middle of the map
        assert target[screen[:2]] == pytest.approx([1.0, 0.8])
        # the 18 not-called rows fall from the top of their map to its lowest row
        assert target[screen[2]] == pytest.approx(0.2)
        assert (np.diff(target[screen[2:]]) < 0).all()
        assert target[screen[-1]] == pytest.approx(0.2 / 18)


def test_a_row_reads_the_other_training_lines_and_never_its_own():
    rows, training = frame()
    pair = rows["gene_a"].isin(["A", "B"]) & rows["gene_b"].isin(["A", "B"])
    at = {(r.study_id, r.model_id): i for i, r in rows[pair].iterrows()}
    pooled = row_values.other_line_values(rows, training, False)
    study = row_values.other_line_values(rows, training, True)
    # (A, B) is SL in each of its three training screens
    assert pooled[at["S", "V"]] == pytest.approx([1.0, pooled[at["S", "V"]][1], 1.0])
    assert pooled[at["S", "V"]][1] > 0
    assert study[at["S", "L1"]][2] == 1  # the study's other line, L2, as (B, A)
    assert study[at["T", "L1"]].tolist() == [0, 0, 0]  # T has no other line
    assert pooled[at["T", "L1"]][2] == 1  # the pooled value reads S in L2
    # the label of a row's own line does not reach its value
    changed = rows.copy()
    changed.loc[at["S", "L1"], "label"] = 0
    again = row_values.other_line_values(changed, training, True)
    assert again[at["S", "L1"]].tolist() == study[at["S", "L1"]].tolist()
    assert again[at["S", "L2"]][0] == 0 and study[at["S", "L2"]][0] == 1
    # nor do the scores of its own line: each screen has its own orientation
    changed = rows.copy()
    changed.loc[rows["list_id"] == "S:L1", "score"] *= -1
    again = row_values.other_line_values(changed, training, True)
    assert again[at["S", "L1"]].tolist() == study[at["S", "L1"]].tolist()
    # a validation label reaches no value
    changed = rows.copy()
    changed.loc[at["S", "V"], "label"] = 0
    assert np.array_equal(
        row_values.other_line_values(changed, training, False), pooled
    )


def test_the_lookup_by_study_has_weights_of_its_own_for_each_stratum():
    rows, training = frame()
    strata = np.where(rows["study_id"] == "S", 0, 2)
    lookup = row_values.pair_lookup(rows, training, True, strata)
    assert lookup.shape == (len(rows), row_values.lookup_width(True))
    study = row_values.other_line_values(rows, training, True)
    s = (rows["study_id"] == "S").to_numpy()
    assert np.array_equal(lookup[s, 3:6], study[s]) and not lookup[s, 6:].any()
    assert np.array_equal(lookup[~s, 9:], study[~s]) and not lookup[~s, 3:9].any()
    assert np.array_equal(
        lookup[:, :3], row_values.other_line_values(rows, training, False)
    )
    with pytest.raises(ValueError, match="stratum"):
        row_values.pair_lookup(rows, training, True)


def test_a_row_outside_the_training_lines_is_refused():
    rows, training = frame()
    with pytest.raises(ValueError, match="outside the training lines"):
        row_values.oriented_z(rows, np.ones(len(rows), dtype=bool))


def test_the_class_percentile_is_an_average_rank_in_each_class_of_a_screen():
    rows, training = frame()
    rows.loc[3, "score"] = rows.loc[4, "score"]  # a tie among the not-called rows
    rows.loc[5, "score"] = np.nan  # a row without a score
    q = row_values.class_percentile(rows, training)
    assert np.isnan(q[~training]).all() and np.isnan(q[5])
    label = rows["label"].to_numpy()
    for _, screen in rows[training].groupby("list_id"):
        called = q[screen.index[screen["label"] == 1]]
        # both signs of a study: the strongest called row has q 1
        assert sorted(called) == [0.5, 1.0]
    # the tie shares its rank; 17 scored not-called rows in screen S:L1
    s1 = rows.index[(rows["list_id"] == "S:L1") & (label == 0)]
    assert q[3] == q[4] == pytest.approx((16 + 15) / 2 / 17)
    assert q[s1[0]] == pytest.approx(1.0)


def test_a_screen_without_spread_or_with_one_row_of_a_class_keeps_hard_labels():
    rows, training = frame()
    rows.loc[rows["list_id"] == "S:L2", "score"] = 1.0  # no spread
    rows = rows[
        ~((rows["list_id"] == "T:L1") & (rows["label"] == 1) & (rows.index % 2 == 0))
    ]
    rows = rows.reset_index(drop=True)
    training = (rows["split"] == "train").to_numpy()
    q = row_values.class_percentile(rows, training)
    assert np.isnan(q[(rows["list_id"] == "S:L2").to_numpy()]).all()
    single = ((rows["list_id"] == "T:L1") & (rows["label"] == 1)).to_numpy()
    assert single.sum() == 1 and q[single] == 1.0  # a singleton class: rank 1 of 1
    weight = row_values.confidence_weight(rows, training, 1.0, [[0.0, 0.0], [1.0, 0.2]])
    assert (weight[(rows["list_id"] == "S:L2").to_numpy()] == 1).all()


def test_the_confidence_weight_lowers_the_strong_not_called_rows_alone():
    rows, training = frame()
    knots = [[0.25, 0.0], [0.65, 0.015], [0.875, 0.11], [0.975, 0.21]]
    weight = row_values.confidence_weight(rows, training, 1.5, knots)
    q = row_values.class_percentile(rows, training)
    label = rows["label"].to_numpy()
    assert (weight[label == 1] == 1).all() and (weight[~training] == 1).all()
    negative = (label == 0) & training
    expected = 1 - 3.0 * np.interp(q[negative], *np.asarray(knots).T)
    assert weight[negative] == pytest.approx(expected)
    assert (weight > 0).all() and weight.min() == pytest.approx(1 - 3.0 * 0.21)
    with pytest.raises(ValueError, match="0 or below"):
        row_values.confidence_weight(rows, training, 2.5, knots)


def test_held_out_scores_change_no_training_value():
    rows, training = frame()
    knots = [[0.0, 0.0], [1.0, 0.2]]
    before = (row_values.class_percentile(rows, training),
              row_values.confidence_weight(rows, training, 1.0, knots))  # fmt: skip
    changed = rows.copy()
    changed.loc[~training, "score"] = -changed.loc[~training, "score"] * 7 + 3
    after = (row_values.class_percentile(changed, training),
             row_values.confidence_weight(changed, training, 1.0, knots))  # fmt: skip
    for a, b in zip(before, after):
        assert np.array_equal(a, b, equal_nan=True)
