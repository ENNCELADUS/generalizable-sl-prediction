from pathlib import Path

import pytest
import yaml

from src.experiments.config import read_yaml
from src.experiments.sl import (
    arm_diagnostics,
    benchmark_baselines,
    cm_mis_search,
    conditional,
    embedding,
    gene_in_line,
    late_fusion,
    loss_search,
    paris,
    perturbseq_probe,
    pie_pass,
    representation_audit,
    search,
    second_order,
    slidr,
    unified,
)

ROOT = Path("configs/sl")
LOADERS = {
    "sl_benchmark_baselines": benchmark_baselines.load_config,
    "sl_cm_mis_search": cm_mis_search.load_search,
    "sl_conditional": conditional.load_config,
    "sl_embedding": embedding.load_config,
    "sl_gene_in_line": gene_in_line.load_config,
    "sl_late_fusion": late_fusion.load_config,
    "sl_loss_search": loss_search.load_search,
    "sl_pie_editor": pie_pass.load_config,
    "sl_search": search.load_search,
    "sl_second_order": second_order.load_config,
    "sl_slidr": slidr.load_config,
    "sl_unified": unified.load_config,
    # These files have no kind.
    "arm_diagnostics": arm_diagnostics.load_config,
    "paris_benchmark": paris.load_config,
    "perturbseq_probe": perturbseq_probe.load_config,
    "representation_audit": representation_audit.load_config,
}


@pytest.mark.parametrize("path", sorted(ROOT.glob("*.yaml")), ids=lambda p: p.name)
def test_sl_config_loads(path):
    kind = read_yaml(path).get("kind", path.stem)
    LOADERS[kind](path)


def test_benchmark_rejects_unknown_extra_score(tmp_path):
    config = read_yaml(ROOT / "benchmark_status_rows.yaml")
    config["extra_scores"]["unknown_score"] = "scores.parquet"
    path = tmp_path / "benchmark.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="extra_scores.*unknown_score"):
        benchmark_baselines.load_config(path)
