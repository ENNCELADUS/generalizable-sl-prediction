import json

import pytest
import yaml

from src.experiments.sl import gi_pretrain

CONFIG = "configs/sl/gi_pretrain_w1.yaml"


def test_load_config_refuses_missing_key(tmp_path):
    config = gi_pretrain.load_config(CONFIG)
    assert config["static_variants"]["max"] == ["S1", "S2a", "S2b", "S3", "S4"]
    assert config["path"] == CONFIG
    raw = yaml.safe_load(open(CONFIG))
    del raw["loss"]["tau_static"]
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="tau_static"):
        gi_pretrain.load_config(tmp_path / "c.yaml")
    raw = yaml.safe_load(open(CONFIG))
    raw["context_variants"]["s1"]["static"] = "s2"
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="context_variants.s1.static"):
        gi_pretrain.load_config(tmp_path / "c.yaml")


def test_read_manifest_refuses_seed_or_split_mismatch(tmp_path):
    config = gi_pretrain.load_config(CONFIG)
    payload = gi_pretrain.base_payload(config, 1)
    split = json.load(open(config["split"]))
    assert payload["excluded_lines"] == sorted(split["val"] + split["test"])
    gi_pretrain.write_manifest(tmp_path, {**payload, "telemetry": {"pearson": 0.3}})
    assert gi_pretrain.read_manifest(tmp_path, payload)["telemetry"]
    with pytest.raises(ValueError, match="another seed"):
        gi_pretrain.read_manifest(tmp_path, {**payload, "seed": 2})
    with pytest.raises(ValueError, match="another split_sha256"):
        gi_pretrain.read_manifest(tmp_path, {**payload, "split_sha256": "0" * 64})
    with pytest.raises(ValueError, match="another excluded_lines"):
        gi_pretrain.read_manifest(tmp_path, {**payload, "excluded_lines": ["ACH-1"]})
    with pytest.raises(ValueError, match="missing"):
        gi_pretrain.write_manifest(tmp_path, {"seed": 1})


def test_run_step_checks_flags():
    config = gi_pretrain.load_config(CONFIG)
    with pytest.raises(ValueError, match="--seed"):
        gi_pretrain.run_step(
            config, "static", seed=None, variant="s1", holdout=False, device="cpu"
        )
    with pytest.raises(ValueError, match="--variant"):
        gi_pretrain.run_step(
            config, "context", seed=0, variant=None, holdout=False, device="cpu"
        )
    with pytest.raises(ValueError, match="seed 0"):
        gi_pretrain.run_step(
            config, "static", seed=1, variant="s1", holdout=True, device="cpu"
        )
