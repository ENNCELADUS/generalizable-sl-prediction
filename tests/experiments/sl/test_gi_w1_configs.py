from pathlib import Path

import pytest

from src.experiments.sl import embedding

CONFIGS = sorted(
    [
        *Path("configs/sl").glob("gi_w1_*.yaml"),
        *Path("configs/sl").glob("gi_static_*.yaml"),
    ]
)


def test_every_wave_1_arm_is_there():
    names = {path.stem for path in CONFIGS}
    assert names >= {
        "gi_w1_stage1b_only",
        "gi_w1_shared_multitask",
        "gi_w1_decoupled_static",
        "gi_w1_decoupled_static_max",
        "gi_w1_decoupled_context",
        "gi_w1_decoupled_full",
        "gi_w1_decoupled_full_max",
        # GI-definition design §5.3: the base plus the static term alone
        "gi_static_called",
        "gi_static_no_hap1",
    }


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_wave_1_arm_config_loads(path):
    config = embedding.load_config(path)
    assert config["model"]["second_order"] is not None


def test_the_wave_1_harness_config_names_only_scorers_the_harness_knows():
    from src.experiments.sl import benchmark_baselines

    config = benchmark_baselines.load_config(Path("configs/sl/benchmark_gi_w1.yaml"))
    tables = set(config["extra_scores"]) | set(config["scorer_means"])
    assert set(config["extra_scores"]) <= set(benchmark_baselines.NAMES)
    assert {n for pair in config["paired_differences"] for n in pair} <= tables
    assert len(config["extra_scores"]) == 8 * 3 * 5


def test_the_pair_embedding_arms_are_the_calibrated_soft_target_plus_the_term():
    from src.experiments.sl import benchmark_baselines, late_fusion

    root = Path("configs/sl")
    base = embedding.load_config(root / "objective_soft_target_calibrated.yaml")
    arms = sorted(p.stem for p in root.glob("pair_embedding_*.yaml"))
    assert len(arms) == 3
    for arm in arms:
        config = embedding.load_config(root / f"{arm}.yaml")
        assert config["model"]["second_order"] is not None
        config["model"]["second_order"] = None
        assert config == base
    harness = benchmark_baselines.load_config(root / "benchmark_pair_embedding.yaml")
    runs = {f"{arm}_s{seed}" for arm in arms for seed in range(3)}
    assert runs < set(harness["extra_scores"])
    report = late_fusion.load_config(root / "late_fusion_pair_embedding.yaml")
    assert len(report["runs"]) == 5 and report["reference"] in report["runs"]
