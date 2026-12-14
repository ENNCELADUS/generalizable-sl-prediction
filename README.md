<div align="center">

  <h1>Generalizable Synthetic Lethality Prediction Across Unseen Contexts</h1>

  <h2>Context-specific synthetic-lethality ranking in held-out cancer cell lines.</h2>

  <a href="https://www.python.org/downloads/"><img alt="Python" src="https://img.shields.io/badge/python-3.11%E2%80%933.12-blue.svg"/></a>
  <a href="https://docs.astral.sh/uv/"><img alt="uv" src="https://img.shields.io/badge/managed%20with-uv-261230.svg"/></a>
  <a href="https://docs.astral.sh/ruff/"><img alt="Ruff" src="https://img.shields.io/badge/lint-ruff-orange.svg"/></a>

</div>

> Can a dependency profile predicted from a cell line's basal single-cell profile rank the synthetic-lethal partners of a gene lost in that line, when the line was excluded from every fitting and selection step, beyond what pan-essentiality, the partner's predicted dependency alone, pair identity and a context-ablated model already achieve?

Stage one predicts DepMap GeneEffect for held-out cell lines; stage two ranks SL partners against experimental SL-database labels ([blueprint](docs/01-blueprint.md), §3). The generalization axis is the **cell line**; genes are not held out.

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
- [`configs/sl/default_evidence_weighted_bce.yaml`](configs/sl/default_evidence_weighted_bce.yaml): the default SL model since 2026-12-13 (SL protocol §26): trial 39 of the structure search with the evidence-weighted binary cross-entropy; results and figure on the [model status page](model-status.html).
- [`configs/sl/cm_mis.yaml`](configs/sl/cm_mis.yaml): the default with stage two drawn by the [CM-MIS sampler](src/data/cm_mis.py) and scored by its [pairwise loss](src/training/cm_mis.py). Its sampler budgets (`b_mac` 88, `l_mac` 4, `k_blk` 104, stratified negatives) are trial 17 of the 24-trial [budget search](configs/sl/cm_mis_search.yaml) (seed 0, validation only; record `results/sl_cm_mis_hpo/`), chosen on 2026-12-14. The default SL model still uses the evidence-weighted binary cross-entropy; CM-MIS has been trained at three seeds with these budgets (same record); it has no matched comparison with the default.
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
| Perturb-seq collection | Genetic Perturb-seq of 34 datasets from 20 public deposits (14.0 million cells, 80 lines) in one form: raw-UMI cells and pseudobulk responses, HGNC targets, DepMap and Cellosaurus line IDs, single and double perturbations ([card](docs/data/perturbseq.md)). Data preparation only; no model reads it yet. |
| Multi-line SL screens | Multi-study SL benchmark (rebuilt `benchmark_v2`, SL protocol §24) with Billmann, Hayward, Schoot Uiterkamp and Maric. 62 studies, 612 screens, 135 lines (15 without a ModelID join by Cellosaurus ID), 77 lines with basal profiles and two-class genetic screens, SL split of 2026-12-13 (40 / 17 / 20 lines; every Perturb-seq line trains) ([card](docs/data/sl-preprocessing.md), [methods text](docs/data/sl-benchmark-methods.md), [design](docs/specs/history/2026-10-29-multi-study-sl-benchmark-design.md), [baselines](results/sl_study_benchmark/summary.html), [model status](model-status.html)). |
