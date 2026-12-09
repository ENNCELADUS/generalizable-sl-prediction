from pathlib import Path

import pytest

from src.experiments.sl import embedding

CONFIGS = sorted(Path("configs/sl").glob("gi_w1_*.yaml"))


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
