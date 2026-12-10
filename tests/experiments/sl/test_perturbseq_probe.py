import anndata as ad
import numpy as np
import pandas as pd

from src.data.builders.gi_sources.replogle_k562 import read_profiles
from src.experiments.sl import perturbseq_probe as probe


def test_read_profiles_gives_the_mean_response_of_each_perturbed_gene(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(9, 4)).astype(np.float32)
    targets = ["G1", "OLD2", "G2", "non-targeting", "G1", "G3", "G2", "G9", "G1"]
    data = ad.AnnData(
        x,
        obs=pd.DataFrame({"gene": pd.Categorical(targets)}, index=map(str, range(9))),
        var=pd.DataFrame({"gene_name": ["G1", "OLD2", "G3", "X"]}, index=list("abcd")),
    )
    data.write_h5ad(tmp_path / "cells.h5ad")
    alias = lambda symbol: {"OLD2": "G2"}.get(symbol, symbol)  # noqa: E731
    out = read_profiles(tmp_path / "cells.h5ad", alias, {"G1", "G2", "G5"})
    assert out["perturbations"].tolist() == ["G1", "G2"]
    assert out["measured"].tolist() == ["G1", "G2", "G3", "X"]
    assert out["cells"].tolist() == [3, 3]
    np.testing.assert_allclose(out["profiles"][0], x[[0, 4, 8]].mean(0), rtol=1e-5)
    np.testing.assert_allclose(out["profiles"][1], x[[1, 2, 6]].mean(0), rtol=1e-5)


def test_response_features_of_a_pair(monkeypatch):
    monkeypatch.setattr(probe, "COMPONENTS", 2)
    profiles = np.zeros((3, 5), dtype=np.float32)
    profiles[0, :2], profiles[1, :2] = [3.0, 4.0], [3.0, 4.0]
    profiles[2, 3:] = [1.0, 2.0]
    own = np.array([0, 1, -1])  # gene 2's own expression is not measured
    a, b = np.array([0, 0]), np.array([1, 2])
    gene, pair = probe.response_features(profiles, own, a, b)
    # each gene has 4 values (norm, own change, 2 components): 4 sums, 4 products
    assert gene.shape == (2, 8)
    np.testing.assert_allclose(gene[0, [0, 1, 4, 5]], [10.0, 7.0, 25.0, 12.0])
    np.testing.assert_allclose(gene[1, :2], [5.0 + 5**0.5, 3.0], rtol=1e-6)
    # cosine; the change of each gene after the other's knockdown: sum, minimum
    np.testing.assert_allclose(pair[0, :3], [1.0, 4.0 + 3.0, 3.0], rtol=1e-6)
    np.testing.assert_allclose(pair[1, :3], [0.0, 0.0, 0.0], atol=1e-6)


def test_the_probe_finds_a_planted_pair_signal_and_the_control_does_not():
    rng = np.random.default_rng(1)
    genes = 60
    group = rng.integers(0, 6, genes)
    centre = rng.normal(size=(6, 150))
    profiles = (centre[group] + 0.3 * rng.normal(size=(genes, 150))).astype(np.float32)
    a, b = np.triu_indices(genes, 1)
    # the pairs of one response group interact; no other block holds the group
    y = 3.0 * (group[a] == group[b]) + rng.normal(size=len(a))
    blocks = {
        "genes": rng.normal(size=(len(a), 8)),
        "relations": rng.normal(size=(len(a), 3)),
        "fitness": rng.normal(size=(len(a), 2)),
    }
    own = np.full(genes, -1)
    blocks["response_gene"], blocks["response_pair"] = probe.response_features(
        profiles, own, a, b
    )
    blocks["shuffled_gene"], blocks["shuffled_pair"] = probe.response_features(
        profiles[rng.permutation(genes)], own, a, b
    )
    result = probe.probe(blocks, y, y >= 1.5, a, b, genes, ["linear"])
    assert set(result) == {"pairs", "genes"}
    for holdout in result.values():
        models = holdout["estimators"]["linear"]
        gain = models["+ response of the pair"]["minus_base"]["tail_auprc"]
        control = models["+ response, profiles of other genes (control)"]
        assert gain["min"] > 0.1
        assert abs(control["minus_base"]["tail_auprc"]["mean"]) < 0.1
    # each held row of the gene holdout has a gene that no fit row has
    for fit, held in probe.splits(a, b, genes)["genes"]:
        seen = np.isin(np.arange(genes), np.concatenate([a[fit], b[fit]]))
        assert not (seen[a[held]] & seen[b[held]]).any()
        assert len(fit) + len(held) == len(a)
    text = probe.markdown(
        {"rows": len(a), "genes": genes, "map_rows": len(a), "map_genes": genes,
         "tail": 1.5, "holdouts": result}
    )  # fmt: skip
    assert "## Holdout of genes, linear" in text
