import numpy as np
import pytest
import torch

from src.experiments.sl import arm_diagnostics as diagnostics
from src.experiments.sl import arm_diagnostics_report as report
from src.experiments.sl import embedding
from tests.experiments.sl.test_embedding import CM_MIS, distinct_world, study_config


def trained_like(fusion: str, seed: int = 0):
    """The small world and a model of the studies whose fusion, cell token map and
    pair head are not at their start, so the line changes ``V`` and the score."""
    base = study_config(fusion)
    config = base | {
        "model": base["model"] | {"head": "decoupled"},
        "stage_two": base["stage_two"] | {"cm_mis": CM_MIS},
    }
    data = distinct_world()
    torch.manual_seed(seed)
    model = embedding.build_model(config, data)
    with torch.no_grad():
        for part in (model.fusion, model.cell_token, model.head):
            for parameter in part.parameters():
                parameter.add_(0.2 * torch.randn_like(parameter))
    return config, data, model


def test_the_subspace_overlap_is_one_for_one_subspace_and_low_for_two_others():
    rng = torch.Generator().manual_seed(0)
    basis = torch.linalg.qr(torch.randn(12, 12, generator=rng))[0]
    scale = torch.tensor([9.0, 8.0, 7.0, 1.0, 1.0, 1.0])
    first = torch.randn(200, 6, generator=rng) * scale @ basis[:, :6].T
    turned = torch.randn(200, 6, generator=rng) * scale @ basis[:, :6].T
    other = torch.randn(200, 6, generator=rng) * scale @ basis[:, 6:].T
    assert diagnostics.subspace_overlap(first, turned, 3) > 0.95
    assert diagnostics.subspace_overlap(first, other, 3) < 0.05
    assert diagnostics.energy_inside(first, basis[:, :6]) == pytest.approx(1.0)
    outside = diagnostics.energy_inside(first, basis[:, 6:])
    assert outside == pytest.approx(0.0, abs=1e-9)


def test_no_test_line_is_among_the_encoded_lines():
    _, data, _ = trained_like("adapter")
    sets = diagnostics.line_sets(data)
    names = {data.lines[i] for lines in sets.values() for i in lines}
    assert names and not any(name.startswith("test") for name in names)
    assert all(data.lines[i].startswith("val") for i in sets["val"])
    data.training_lines = torch.tensor(
        [i for i, name in enumerate(data.lines) if name.startswith("test")]
    )
    with pytest.raises(ValueError, match="test lines"):
        diagnostics.line_sets(data)


@pytest.mark.parametrize("fusion", ["adapter", "film", "multiplicative"])
def test_the_parts_of_a_state_and_its_fusion_are_read_on_both_line_sets(fusion):
    config, data, model = trained_like(fusion)
    sets = diagnostics.line_sets(data)
    draw = diagnostics.row_draw(data, sets, 40)
    genes = torch.arange(0, 30, 3)
    read = diagnostics.read_lines(model, data, config, sets["train"], genes, draw)
    taps = diagnostics.fusion_taps(model, data, sets["train"], genes)
    assert set(taps) == {"h", *diagnostics.LAYERS[fusion]}
    assert taps["h"].shape == (len(sets["train"]), len(genes), model.width)
    parts = diagnostics.part_records(read, taps["h"].mean(dim=1).numpy())
    share = {(r["quantity"], r["part"]): r["variance_share"] for r in parts
             if "variance_share" in r}  # fmt: skip
    for quantity in ("V", "V - u", "GeneEffect readout"):
        whole = sum(share[quantity, part] for part in ("gene", "line", "interaction"))
        assert whole == pytest.approx(1.0, abs=1e-6)
    # the lines change V: the fusion is not at its zero start
    assert share["V", "line"] + share["V", "interaction"] > 1e-4
    assert 0 < share["V - u", "share of the squared norm of V"] < 1
    assert read["sample"].shape == (len(sets["train"]), len(genes), model.width)
    pairs = diagnostics.pair_record(data, read, draw)
    assert pairs["scored_lines"] > 0 and 0 <= pairs["cosine_auroc"] <= 1
    # the fusion's own layers give V again
    u = model.gene_vectors()[genes].detach()
    v = read["sample"]
    if fusion == "film":
        again = (1 + taps["scale"]) * u + taps["shift"]
    else:
        again = u + taps[diagnostics.LAYERS[fusion][-1]]
    assert torch.allclose(again, v, atol=1e-5)
    centre = {k: x.mean(dim=(0, 1)) for k, x in taps.items()}
    records = diagnostics.fusion_records(model, taps, u, centre)
    values = {(r["quantity"], r["metric"]): r["value"] for r in records}
    assert all(np.isfinite(v) for v in values.values())
    # each gene weighs the cells of a line itself: h changes a little with the gene
    assert 0 <= values["basal state h", "gene_share"] < 0.01
    if fusion == "multiplicative":
        # the operator of a line gives the fusion's term of that line
        f, gate = model.fusion, taps["state"][0, 0].double()
        left, right = f["out"].weight.double(), f["gene"].weight.double()
        operator = left @ torch.diag(gate) @ right
        assert torch.allclose(u[0].double() @ operator.T, taps["out"][0, 0].double(),
                              atol=1e-5)  # fmt: skip
        assert values["multiplicative operator", "operator_norm_mean"] > 0
        assert 0 < values["multiplicative operator", "line_share"] <= 1
    if fusion == "film":
        assert values["FiLM scale", "q01"] <= values["FiLM scale", "q99"]
    between = diagnostics.between_records(read, read, [4], "cpu")
    same = {r["metric"]: r["value"] for r in between}
    assert same["subspace_overlap_top4"] == pytest.approx(1.0)
    assert same["pair_cosine_spearman"] == pytest.approx(1.0)
    assert same["relative_change"] == 0.0


@pytest.mark.parametrize("fusion", ["adapter", "film"])
def test_the_gradients_and_the_ablations_of_a_state_with_a_pair_head(fusion):
    config, data, model = trained_like(fusion)
    pairs = embedding.pair_rows(data, config)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    table = {r["group"]: r for r in diagnostics.task_gradients(
        model, data, pairs, config, 3)}  # fmt: skip
    # the readout has no SL gradient and the pair head no GeneEffect gradient
    assert "all shared" in table and "gene_encoder" in table
    assert not {"geneeffect_head", "head"} & set(table)
    assert all(-1 <= r["cosine"] <= 1 and r["norm_ratio"] > 0 for r in table.values())
    assert table["all shared"]["steps"] == 3
    again = {r["group"]: r for r in diagnostics.task_gradients(
        model, data, pairs, config, 3)}  # fmt: skip
    assert again == table  # the same steps in each call
    sets = diagnostics.line_sets(data)
    genes = torch.arange(0, 30, 3)
    read = diagnostics.read_lines(
        model,
        data,
        config,
        sets["train"],
        genes,
        diagnostics.row_draw(data, sets, 40),
    )
    at_v = diagnostics.gradients_at_v(
        model, data, config, read["sample"], model.gene_vectors()[genes].detach(), 16
    )
    values = {(r["loss"], r["metric"]): r["value"] for r in at_v}
    assert 0 <= values["both", "sl_inside_geneeffect"] <= 1 + 1e-9
    assert values["GeneEffect readout", "effective_rank"] >= 1
    rows = diagnostics.ablations(model, data, pairs, config)
    names = [r["zero"] for r in rows]
    assert names == (["none", "scale", "shift", "scale and shift"]
                     if fusion == "film" else ["none", "adapter"])  # fmt: skip
    assert rows[0]["rank_agreement"] == pytest.approx(1.0)
    assert rows[-1]["rank_agreement"] < 1.0
    # no call changes the model
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert not model.fusion[names[1]]._forward_hooks


def report_world(tmp_path):
    """Two arms at two seeds with score files in which the first arm ranks every
    line by its labels and the second by noise, and the diagnostics of one seed."""
    import json

    import pandas as pd

    from src.experiments.sl.conditional import KEYS

    data = distinct_world()
    rows = data.rows[[*diagnostics.LIST_KEYS, "gene_a", "gene_b", "label"]]
    rows = rows.reset_index(drop=True)
    rng = np.random.default_rng(0)
    arms = {
        name: {"label": label, "parent": parent, "config": "", "states": {},
               "scores": name + "_seed{seed}"}
        for name, label, parent in (("good", "Reads the label", None),
                                    ("noise", "Reads nothing", "good"))
    }  # fmt: skip
    arms["good"]["frozen_scores"] = "good_frozen_seed{seed}"
    config = {
        "output_root": str(tmp_path), "runs": str(tmp_path / "runs"), "seeds": [0, 1],
        "arms": arms, "reference": "good", "bootstrap": {"repeats": 50, "seed": 0},
        "split": str(tmp_path / "split.json"),
    }  # fmt: skip
    lines = sorted(set(rows["model_id"]))
    pd.DataFrame({"model_id": lines, "group": [
        "without_geneeffect" if m == "test0" else "with_geneeffect" for m in lines
    ]}).to_csv(tmp_path / "split.csv", index=False)  # fmt: skip
    history = [{"epoch": e, "train_loss": 1.0 / e, "val_four_metric_mean": 0.1 * e,
                **{f"val_{m}": 0.1 * e for m in diagnostics.METRICS}}
               for e in (1, 2)]  # fmt: skip
    for run in ("good", "noise", "good_frozen"):
        for seed in (0, 1):
            folder = tmp_path / "runs" / f"{run}_seed{seed}"
            (folder / "scores").mkdir(parents=True)
            base = rows["label"] if run.startswith("good") else 0 * rows["label"]
            for file in (f for files in report.INPUTS.values() for f in files):
                own = file == "embedding"
                score = base * own + 0.01 * rng.normal(size=len(rows))
                table = rows[KEYS].assign(score=score).drop_duplicates(KEYS)
                if run == "good_frozen":  # a validation-only run scores no test row
                    table = table[~table["model_id"].str.startswith("test")]
                table.to_parquet(folder / "scores" / f"{file}.parquet", index=False)
            phases = [{"phase": "frozen", "geneeffect_weight": None, "history": history,
                       "seconds": 60.0}]  # fmt: skip
            if run != "good_frozen":
                phases.append(phases[0] | {"phase": "trained further",
                                           "geneeffect_weight": 1.0})  # fmt: skip
            (folder / "metrics.json").write_text(json.dumps({
                "phases": phases, "chosen_phase": len(phases) - 1,
                "stage_one_history": [{"stop_loss": 1.0}, {"stop_loss": 0.4}],
                "stage_one": {"val": {"lines": 2, "rmse": 0.2}},
                        "provenance": {"split_sha256": "one"},
            }))  # fmt: skip
    base = tmp_path / "arm_diagnostics" / "one"
    folder = base / "good_seed0"
    folder.mkdir(parents=True)
    rows.to_parquet(folder / "rows.parquet", index=False)
    (folder / "record.json").write_text(json.dumps({"missing": {"frozen": "f.pt"}}))
    for name in report.DIAGNOSTICS:
        (folder / f"{name}.csv").write_text("\n")
    pd.DataFrame({"state": ["joint"] * 2, "group": ["fusion.scale", "all shared"],
                  "cosine": [-0.2, 0.1], "cosine_of_means": [-0.5, 0.3],
                  "norm_ratio": [3.0, 2.0]}).to_csv(
        folder / "gradients.csv", index=False)  # fmt: skip
    pd.DataFrame({"from": "stage_one", "to": "joint", "lines": "train",
                  "metric": ["cka", "relative_change"], "value": [0.9, 0.2]}).to_csv(
        folder / "between.csv", index=False)  # fmt: skip
    return config, rows


def test_the_report_reads_the_score_files_and_keeps_test_out_of_a_frozen_row(tmp_path):
    import pandas as pd

    config, rows = report_world(tmp_path)
    out = report.run(config, "one", workers=1)
    sl = pd.read_csv(out / "tables" / "sl.csv")
    value = sl.set_index(["arm", "input", "stratum", "side"])[report.MEAN_OF_FOUR]
    # the arm that reads the label is right on its own input alone
    assert value["good", "matched", "all", "test"] > 0.95
    assert value["good", "mean_input", "all", "test"] < 0.7
    assert value["good", "matched", "all", "test"] > value["noise", "matched", "all",
                                                           "test"] + 0.2  # fmt: skip
    # the frozen row has the lines that its run scored: no test line
    sides = set(sl.loc[sl["arm"] == "good@frozen", "side"])
    assert sides == {"train", "val"}
    lines = sl.set_index(["arm", "input", "stratum", "side"])["lines"]
    assert lines["good", "matched", "all", "test_without_geneeffect"] == 1
    gaps = pd.read_csv(out / "tables" / "sl_contrasts.csv")
    one = gaps[(gaps["arm"] == "noise") & (gaps["minus_arm"] == "good")
               & (gaps["side"] == "test") & (gaps["stratum"] == "all")
               & (gaps["input"] == "matched")].iloc[0]  # fmt: skip
    assert one["high"] < 0 and one["low"] <= one["difference"] <= one["high"]
    cross = pd.read_csv(out / "tables" / "cross_line.csv")
    assert set(cross["split"]) <= {"train", "val", "test"} and len(cross)
    replay = pd.read_csv(out / "tables" / "replay.csv")
    assert (replay["largest_difference"] == 0).all() and len(replay) == 4
    missing = pd.read_csv(out / "tables" / "missing.csv")
    assert ("good", 0, "frozen") in set(zip(missing["arm"], missing["seed"],
                                           missing["state"]))  # fmt: skip
    assert (missing["state"] == "every state").sum() == 3
    gradients = pd.read_csv(out / "tables" / "gradients.csv")
    assert set(gradients["measure"]) == {"cosine", "cosine_of_means", "norm_ratio"}
    between = pd.read_csv(out / "tables" / "between.csv").set_index("metric")
    assert (
        between.loc["cka", "mean"] == 0.9 and (out / "figures" / "drift.svg").exists()
    )
    # an arm without the scores of every seed is not in the tables; runs of two
    # splits are not compared
    folder = tmp_path / "runs" / "noise_seed1"
    (folder / "scores" / "embedding.parquet").rename(folder / "kept.parquet")
    partial = pd.read_csv(report.run(config, "one", workers=1) / "tables" / "sl.csv")
    assert set(partial["arm"]) == {"good", "good@frozen"}
    (folder / "kept.parquet").rename(folder / "scores" / "embedding.parquet")
    (folder / "metrics.json").write_text(
        (folder / "metrics.json").read_text().replace('"one"', '"two"')
    )
    with pytest.raises(ValueError, match="more than one split"):
        report.run(config, "one", workers=1)
    text = (out / "report.md").read_text()
    assert "Reads the label, frozen SL state" in text and "Table 1." in text
    assert (out / "figures" / "sl.svg").exists()
    assert (out / "figures" / "gradient_cosine.svg").exists()
