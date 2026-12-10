import numpy as np
import pandas as pd

from src.experiments.sl.components_agreement import agreement


def test_a_score_that_is_the_residual_agrees_only_in_its_own_group():
    rng = np.random.default_rng(0)
    frames = []
    for line in ("L1", "L2"):
        single = rng.normal(size=(200, 2))
        frames.append(
            pd.DataFrame(
                {
                    "list_id": f"S|{line}",
                    "model_id": line,
                    "gene_a": [f"A{i}" for i in range(200)],
                    "gene_b": "B",
                    "f_a": single[:, 0],
                    "f_b": single[:, 1],
                    "f_ab": single.sum(1) + rng.normal(size=200),
                }
            )
        )
    table = pd.concat(frames, ignore_index=True)
    residual = table["f_a"] + table["f_b"] - table["f_ab"]
    # the score is the residual in L1 and noise in L2 (the line kept out)
    score = np.where(table["model_id"] == "L1", residual, rng.normal(size=len(table)))
    scores = table[["model_id", "gene_a", "gene_b"]].assign(score=score)
    out = agreement(table, scores, {"L2"})
    assert (
        out.loc[False, "residual"] > 0.999 and out.loc[False, "residual_tail"] > 0.999
    )
    assert abs(out.loc[True, "residual"]) < 0.2
    assert out["screens"].tolist() == [1, 1]
