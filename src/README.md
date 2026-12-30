# Source guide

| Task | Start here |
| --- | --- |
| Prepare data | [Preparation](experiments/prepare.py), [builders](data/builders/), [split guards](data/splits.py) |
| Predict GeneEffect | [Linear model](linear_model/), [stage one](experiments/stage_one/) |
| Rank SL pairs (default unified multitask) | [Training and scoring](experiments/sl/unified.py), [model](model/sl_unified.py), [response targets](experiments/sl/unified_response.py), [queue](experiments/sl/embedding_queue.py) |
| Rank SL pairs (two-stage and baselines) | [Training and scoring](experiments/sl/embedding.py), [model](model/sl_embedding.py), [baselines](experiments/sl/benchmark_baselines.py) |
| Sample SL training with CM-MIS | [sampler](data/cm_mis.py), [loss](training/cm_mis.py), [diagnostics](experiments/sl/cm_mis_monitor.py), [budget search](experiments/sl/cm_mis_search.py) and its [report](experiments/sl/cm_mis_report.py), [run log and W&B](experiments/sl/tracking.py) |
| Probe measured Perturb-seq responses | [Response sums](data/builders/build_perturbseq_responses.py), [response and noise](experiments/sl/perturbseq_response.py), [stage-one vectors](experiments/sl/stage_one_vectors.py), [probe](experiments/sl/perturbseq_probe.py), [cross-line contrasts](experiments/sl/perturbseq_lines.py), [historical K-562 check](experiments/sl/perturbseq_gi_check.py), [frozen Stack-Large population means](../hpc/stack/embed_perturbseq.py) |
| Audit the contextual gene representation V(g, c) | [Geometry, two-way parts, gradients and frozen readers](experiments/sl/representation_audit.py), [tables and figures](experiments/sl/representation_audit_report.py) |
| Pool saved matched SL scores for Table II | [Builder and scoring](experiments/sl/pooled_pairs.py), [protocol](../docs/04-sl-ranking-protocol.md#table-ii-pooled-pair-diagnostic) |
| Diagnose an arm of the representation studies | [Kept states: parts of V, change between states, task gradients, fusion layers](experiments/sl/arm_diagnostics.py), [SL tables from the score files and report](experiments/sl/arm_diagnostics_report.py) |
| Compare runs | [Seed reports](experiments/sl/late_fusion.py), [registry](experiments/registry/) |

Use module docstrings for details and [the runbook](../hpc/README.md) for commands.

## Standalone CM-MIS

- Unified SL runs use one CM-MIS group per line and study. The screen ID in the sampler key identifies the pooled list. The original screen sets evidence weights and identifies each saved score.
- [The sampler](data/cm_mis.py) builds a CM-MIS loader. Pass a mapping from integer `(entity_id, study_id, screen_id)` keys to `RankingScreen` records and a `CMMISConfig` to `HierarchicalRankingDataset`. Use globally unique nonnegative row IDs. Supply fixed strata and confidence weights in negative row order when enabled. Reuse `make_cm_mis_loader(dataset, seed=0)` across epochs with zero workers. The first `b_cov_t` slots give coverage.
- [The loss](training/cm_mis.py) provides `cm_mis_pairwise_loss(pos_scores, neg_scores, batch)`. Encode each ID in `batch.unique_entity_ids` once and supply flat scores in `batch.unique_pos_ids` and `batch.neg_ids` order. The loss counts each slot, including repeats. Take one optimizer step per batch.
