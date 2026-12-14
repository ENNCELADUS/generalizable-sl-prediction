# Source guide

| Task | Start here |
| --- | --- |
| Prepare data | [Preparation](experiments/prepare.py), [builders](data/builders/), [split guards](data/splits.py) |
| Predict GeneEffect | [Linear model](linear_model/), [stage one](experiments/stage_one/) |
| Rank SL pairs | [Training and scoring](experiments/sl/embedding.py), [model](model/sl_embedding.py), [baselines](experiments/sl/benchmark_baselines.py) |
| Compare runs | [Seed reports](experiments/sl/late_fusion.py), [registry](experiments/registry/) |

Use module docstrings for details and [the runbook](../hpc/README.md) for commands.
