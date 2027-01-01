import itertools

import numpy as np
import pandas as pd

from src.experiments.sl.pair_split_feasibility import (
    design,
    encode,
    random_score_spread,
    support,
    uniform,
)


def rows():
    """Three lines, one a side: the training line T and the test line E share the
    pairs of one library; E also holds X-Y (in no training row, both genes in one)
    and X-Q (Q in no training row); the validation line V holds a part of the
    library, in the other gene order (an anchor screen)."""
    library = list(itertools.combinations([f"G{i}" for i in range(10)], 2))
    records = [("s|T", "S", "T", a, b, i % 2) for i, (a, b) in enumerate(library)]
    records += [("s|T", "S", "T", "X", "G0", 0), ("s|T", "S", "T", "Y", "G1", 1)]
    records += [("s|E", "S", "E", a, b, i % 2) for i, (a, b) in enumerate(library)]
    records += [("s|E", "S", "E", "X", "Y", 1), ("s|E", "S", "E", "Q", "X", 0)]
    records += [("r|V", "R", "V", b, a, i % 2) for i, (a, b) in enumerate(library[:20])]
    frame = pd.DataFrame(
        records,
        columns=["list_id", "study_id", "model_id", "gene_a", "gene_b", "label"],
    ).assign(design="combinatorial", condition="genetic")
    side = {"T": "train", "V": "val", "E": "test"}
    return encode(frame, side, pd.Series({m: m for m in side}), set(), set())


def test_pair_holdout_is_global_and_disjoint():
    data = rows()
    draw = uniform(data, seed=0)
    masks = design(data, ["T"], ["V"], ["E"], fractions=(0.3, 0.3), draw=draw)
    train = set(data.pair[masks["train"]])
    val, test = (
        set(data.pair[masks["val"]["unseen"]]),
        set(data.pair[masks["test"]["unseen"]]),
    )
    assert val and test and not val & test
    assert not (val | test) & train
    # the natural unseen pair X-Y is scored on test; X-Q has a gene without training
    natural = data.pair[masks["test"]["natural"]]
    assert [tuple(data.genes[data.pair_genes[p]]) for p in natural] == [("X", "Y")]
    assert masks["test"]["unseen_gene"].sum() == 1
    # a held pair of one side is neither seen nor scored on the other side
    for side in ("val", "test"):
        assert not (masks[side]["seen"] & masks[side]["unseen"]).any()
        assert set(data.pair[masks[side]["seen"]]) <= train
    assert support(data, masks["test"]["unseen"])["pairs"] == len(test)


def test_without_holdout_only_natural_pairs_are_unseen():
    data = rows()
    masks = design(data, ["T"], ["V"], ["E"])
    assert masks["train"].sum() == 47
    assert masks["test"]["unseen"].sum() == 1 and not masks["val"]["unseen"].any()
    assert np.array_equal(masks["test"]["unseen"], masks["test"]["natural"])


def test_pool_single_class_screens_before_counting_support_and_ranking():
    frame = pd.DataFrame(
        {
            "list_id": ["a", "b"],
            "study_id": "S",
            "model_id": "L",
            "gene_a": "A",
            "gene_b": ["B", "C"],
            "label": [1, 0],
            "design": ["anchor", "combinatorial"],
            "condition": "genetic",
        }
    )
    data = encode(frame, {"L": "test"}, pd.Series({"L": "P"}), set(), set())
    mask = data.flag(["L"])
    counts = support(data, mask)
    assert (counts["screens"], counts["pools"], counts["rows"]) == (2, 1, 2)
    assert random_score_spread(data, mask, minimum=1, draws=3)["lines"] == 1
    assert random_score_spread(data, mask, minimum=2, draws=3) == {"lines": 0}
