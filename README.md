<div align="center">

  <h1>Generalizable Synthetic Lethality Prediction Across Unseen Contexts</h1>

  <h2>Context-specific synthetic-lethality ranking in held-out cancer cell lines.</h2>

  <a href="https://www.python.org/downloads/"><img alt="Python" src="https://img.shields.io/badge/python-3.11%E2%80%933.12-blue.svg"/></a>
  <a href="https://docs.astral.sh/uv/"><img alt="uv" src="https://img.shields.io/badge/managed%20with-uv-261230.svg"/></a>
  <a href="https://docs.astral.sh/ruff/"><img alt="Ruff" src="https://img.shields.io/badge/lint-ruff-orange.svg"/></a>

</div>

> Can a dependency profile predicted from a cell line's basal single-cell profile rank the synthetic-lethal partners of a gene lost in that line, when the line was excluded from every fitting and selection step, beyond what pan-essentiality, the partner's predicted dependency alone, pair identity and a context-ablated model already achieve?

The default model trains DepMap GeneEffect regression and context-specific SL ranking jointly from the first update ([blueprint](docs/01-blueprint.md), §3; [SL protocol §26](docs/04-sl-ranking-protocol.md#26-default-model-2026-12-29)). The generalization axis is the **cell line**; genes are not held out.

## Quick start

```bash
git clone git@github.com:ENNCELADUS/generalizable-sl-prediction.git
cd generalizable-sl-prediction
uv sync --locked                                          # Python 3.11–3.12
.venv/bin/pre-commit install                               # once per clone
.venv/bin/python -m pytest -q -rs > pytest.txt 2>&1
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

The [commit hook](.pre-commit-config.yaml) fixes lint, sorts imports and formats staged
Python files. Review and stage any fixes before you retry the commit. It also checks
[imports and checkpoints](tests/test_architecture.py), [instruction length and local
links](tests/test_repository_rules.py). [CI](.github/workflows/ci.yml) runs the same lint,
with import order, and format checks on every file, and the full suite. Pytest adds the vendored
PIE source to its import path.

Running the pipeline needs the raw single-cell data, DepMap labels and model weights, which live only on the GPU host and are not in git.

## Where things are

- The [research roadmap](docs/05-research-roadmap.md) groups completed and open tasks by research question and technical approach.
- The [ISMB/ECCB manuscript](docs/ISMB-ECCB-2027) includes the CM-MIS Methods section, Supplementary Table S1 and all 24 evaluated configurations in `cm-mis-hpo.csv`.
- [Unified multitask Stack-Large LoRA](configs/sl/unified_u1.yaml) (`unified_u1`) is the default SL model. It trains SL ranking (with the [CM-MIS sampler](src/data/cm_mis.py) and [within-screen pairwise loss](src/training/cm_mis.py)) and DepMap GeneEffect regression jointly from the first update on a shared conditional adapter, with no separate GeneEffect pretraining stage. See [SL protocol §26](docs/04-sl-ranking-protocol.md#26-default-model-2026-12-29) and the [three-seed results](model-status.html).
- Two arms replace the SL head of `unified_u1` with a head that reads the pair on the line in one pass, with no reference input and no `combinatorial` flag ([roadmap §1.3.3](docs/05-research-roadmap.md#133-can-one-pass-on-the-line-replace-the-sl-head-in-two-parts)): a linear head (`configs/sl/unified_u1_sym_linear.yaml`) and an MLP head (`configs/sl/unified_u1_sym_mlp.yaml`). At seeds 0, 1 and 2 neither is above `unified_u1` on validation (four-metric mean `0.5360` linear and `0.5301` MLP, against `0.5411`). On all test lines the linear head equals the default (`0.5513`) and the MLP head has `0.5490` (`results/sl_unified_operator_20261229/three_seed_results.md`, [commands](hpc/README.md#symmetric-sl-heads-roadmap-133)). Patches of the trained models (`results/sl_unified_operator_diagnostics_20261230/diagnosis.md`) put the linear arm's gap in its head: the default head on the linear arm's backbone has `0.5439` on validation with no refit. The default head has other weights for the line part than for the reference part (cosine `0.29`); with equal weights it has `0.4840`. The flag has no SL gradient and no effect on the score.
- Two more arms replace the pair head with a state-transition operator ([roadmap §1.3.4](docs/05-research-roadmap.md#134-can-a-shared-state-transition-operator-separate-epistasis-from-main-effects)). A gene is an operator on the state of the line, one readout gives GeneEffect, and the SL score is the second difference of that readout under the two operators. `configs/sl/unified_operator.yaml` keeps the default's one-token basal state. `configs/sl/unified_operator_tokens.yaml` reads the cells of a line as 8 cell-program tokens. At seeds 0, 1 and 2 both are below `unified_u1` on validation (`0.5213`, and `0.5264` with tokens, against `0.5411`) and on all test lines (`0.5141` and `0.5158`, against `0.5513`; `results/sl_unified_operator_20261229/three_seed_results.md`, [commands](hpc/README.md#state-transition-operator-roadmap-134)). Patches of the trained models (`results/sl_unified_operator_diagnostics_20261230/diagnosis.md`) show the cause. The operator score does not use the line: with the mean state of the training lines its validation ranking is the same (rank agreement `1.00`), while the default gets `+0.0575` from the line input. In a line, `94%` of the variance of the operator score is a sum of one term for each gene and `2%` is a pair term. `62%` of the hidden values of the readout after the second step are outside the range of the first step, which is the only range that GeneEffect trains. The 8 tokens are one vector (cosine `0.9999`), and no token patch changes the score. The score of a pair with a gene without a vector is 0: no test row, 14% of the validation rows and 3% of the training rows.
- The next study replaces the hand-made blocks with stacks of a standard transformer layer ([roadmap §1.3.5](docs/05-research-roadmap.md#135-do-standard-transformer-encoders-a-centred-pair-term-and-an-operator-on-the-state-improve-sl-ranking)). Its baseline is built and has no run yet: `configs/sl/unified_encoders.yaml` is `unified_u1` with a gene encoder over the tokens of a gene's sources and a cell-state encoder that gives the mean cell token and 8 program tokens ([commands](hpc/README.md#unified-transformer-backbone-roadmap-135)). The contrast head, the operator on the state tokens and the size search are not built.
- The representation studies ([roadmap §1.2](docs/05-research-roadmap.md)) change one part of the previous two-stage model (`configs/sl/cm_mis.yaml`) in each config: the GeneEffect readout (`ge_linear`, `ge_mlp`), the fusion (`ge_mlp_multiplicative`, `ge_mlp_film`), the GeneEffect target (`ge_mlp_residual`, `ge_mlp_mean_residual`) and the shared width (`ge_mlp_width512`, `ge_mlp_width768`). Launch lines are in the [HPC guide](hpc/README.md#representation-studies-roadmap-12). The [diagnostics of these arms](hpc/README.md#diagnostics-of-the-representation-arms) read their kept states and score files, and train the joint phase of `ge_mlp` again with the SL loss alone (`ge_mlp_joint_sl_only`) and with the GeneEffect weight 0.1 (`ge_mlp_joint_ge_0p1`).
- [Roadmap §1.2](docs/05-research-roadmap.md#12-can-the-gene-representation-use-basal-data-to-improve-sl-ranking-in-unseen-lines) separates overall SL ranking, transfer to new pairs within a study and cross-line ordering of the same pair. The three MLP variants trail the previous two-stage default on new validation pairs and lead on new test pairs. Only 6 validation lines and 7 test lines qualify. See registry record `sl_representation_arm_diagnostics`.
- The unified SL multitask study ([roadmap §1.3.1](docs/05-research-roadmap.md#131-can-sl-use-auxiliary-supervision-from-the-first-update)) trained 24 configs `configs/sl/unified_<arm>.yaml` at seeds 0, 1 and 2 (72 fits, `results/sl_unified_20261218/three_seed_results.md`; [trainer](src/experiments/sl/unified.py), [models](src/model/sl_unified.py), [response targets](src/experiments/sl/unified_response.py), [commands](hpc/README.md#unified-sl-multitask-study-roadmap-131)). `unified_u1` (SL + GeneEffect on the shared adapter) led validation (`0.5411` vs `0.5337` for the previous two-stage default) with stronger basal context gain (`+0.0575` val / `+0.0204` test) and is now the default; Perturb-seq response heads did not improve over `unified_u1`. Pooled global pair-exposure scoring (Table II) for `unified_u1` is pending on the H20.
- [Table II](docs/04-sl-ranking-protocol.md#table-ii-pooled-pair-diagnostic) pools matched predictions across screens and cell lines for each split and seed. Table II groups unordered pairs by exposure in any training study. [Table III](model-status.html#t3) uses Table I averaging on all pairs in test lines without measured GeneEffect. Cell-line inputs, training and Table I selection stay fixed. See the [CPU command](hpc/README.md#pooled-sl-scores-table-ii) and [test results](model-status.html#pooled-pairs). The local registry record is `sl_pooled_pairs`.
- [`docs/01-blueprint.md`](docs/01-blueprint.md): the research statement (start here). [`docs/02-literature-review.md`](docs/02-literature-review.md): related work; [`docs/notes/2026-11-26-sl-baseline-literature-review.md`](docs/notes/2026-11-26-sl-baseline-literature-review.md): net-new 2023–2026 SL baseline audit; `docs/notes/2026-12-10-gi-definition-related-work.md` (local only): work that learns SL from the genetic-interaction definition.
- [`docs/03-geneeffect-protocol.md`](docs/03-geneeffect-protocol.md) (rules §5) and [`docs/04-sl-ranking-protocol.md`](docs/04-sl-ranking-protocol.md) (rules §3): the active executable protocols: methods, rules and the default; the history of the SL studies is in the registry. `docs/specs/` (local only, not tracked): live designs/plans (`history/` for completed designs); `docs/notes/` (local only): active literature & encoder reviews.
- [`docs/data/`](docs/data/): one card per dataset; read it before using the data.
- [`src/README.md`](src/README.md): source guide and CM-MIS usage. [`hpc/README.md`](hpc/README.md): every command, run on the H20 host.
- [`results/`](results/) (local only, not tracked): one record per finished run, and the experiment registry `results/registry.sqlite` over all of them: every study, arm, run, metric, comparison and decision, with full-text search. `uv run python -m src.experiments.registry search "soft target"` (also `show §25`, `compare §25`, `update`, `verify`; `--json` for agents).
- [`CLAUDE.md`](CLAUDE.md): project instructions for coding agents.
- `docs/repo-scan/` (local only, not tracked): repository audits, one folder per date.

## Data roles

| Source | Role |
| --- | --- |
| Basal single-cell atlases | Basal cells of each single-cell line ([split card](docs/data/cell-line-geneeffect-split.md), [atlas search](docs/data/single-cell-atlas-search.md)). |
| DepMap 26Q1 | GeneEffect labels and bulk expression, joined by ModelID ([card](docs/data/depmap-public-26q1.md)). |
| Perturb-seq anchors | Response data that the preparation still writes (K562, HepG2, Jurkat, HCT116); the joint GeneEffect model that read it is removed. |
| Perturb-seq collection | Genetic Perturb-seq of 34 datasets from 20 public deposits (14.0 million cells, 80 lines) in one form: raw-UMI cells and pseudobulk responses, HGNC targets, DepMap and Cellosaurus line IDs, single and double perturbations ([card](docs/data/perturbseq.md)). The [Perturb-seq probe](src/experiments/sl/perturbseq_probe.py) reads its measured responses beside the stage-one gene vectors ([commands](hpc/README.md#perturb-seq-probe)); the [unified study](docs/05-research-roadmap.md#131-can-sl-use-auxiliary-supervision-from-the-first-update) reads its single-gene loss-of-function responses as a training target. That study starts SL training at the first update. It compares task-specific adapters, pair gates and task weighting with two response targets in separate runs, 64 denoised principal components (PCs) and expression changes for 2,000 highly variable genes (HVGs). |
| Multi-line SL screens | Multi-study SL benchmark (rebuilt `benchmark_v2`, SL protocol §24) with Billmann, Hayward, Schoot Uiterkamp and Maric. 62 studies, 612 screens, 135 lines (15 without a ModelID join by Cellosaurus ID), 113 eligible lines. The 2026-12-13 split has 76 training, 17 validation and 20 test lines. All Perturb-seq lines stay on the training side ([methods and preprocessing](docs/data/sl-benchmark-methods.md), [benchmark rationale](docs/data/sl-benchmark-rationale.md), [design](docs/specs/history/2026-10-29-multi-study-sl-benchmark-design.md), [baselines](results/sl_study_benchmark/summary.html), [model status](model-status.html)). |
