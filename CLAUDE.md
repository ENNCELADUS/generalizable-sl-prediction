# CLAUDE.md

## Research task and document authority

The task is context-specific synthetic-lethality (SL) prediction in held-out **cell lines**, read from their basal
profiles with a single-cell foundation model: stage one predicts DepMap GeneEffect, stage two ranks SL partners against
experimental SL-database labels (`docs/01-blueprint.md` §3). **The goal is SL performance in held-out lines.** Stage one is
a means: its accuracy is no goal and no bar for SL work. Report SL first, then the stage-one numbers of the reader behind
it. Spend effort on what separates this work from Cilantro-SL (one score per pair in every line, no line held out): a
score that changes with the cell line and holds in unseen lines, not only a different foundation model.

`docs/` outranks this file. Start at `docs/01-blueprint.md` (introduction, related work, task; no modelling); `docs/02-literature-review.md`
is the extended related work; `docs/03-geneeffect-protocol.md` (rules §5) and `docs/04-sl-ranking-protocol.md` (rules §3) are the executable protocols (trimmed and renumbered 2026-12-03; full history at `git show a2bdeca:<path>`). The expression space follows
`docs/specs/2026-10-02-expression-space-and-all-pipeline-design.md`. Read the `docs/data/` card before using a dataset. Results live in `results/`, local Mac only; `docs/specs/` is local only too (not tracked since 2026-12-02).

Name every model, head, arm, variant, run and stage by what it is ("shared MLP head", "the seed-0 joint backbone"), never by a
bare internal label (`A0`, `V1`, `Tier 3`). Where code uses a label, give it once in parentheses at first use.

Two words for what the model reads of a cell line `c` (blueprint §3.2). **Basal**: its scRNA-seq input, the core input (basal cells, basal cell tokens, basal mean token, basal state). **Context inputs**: the other data of the line (text, lineage, DNA, protein; `model.context_inputs`, and `model.gene_context_inputs` for a value of each gene). Never call the scRNA-seq input "the cell line", "the line input" or "the line state".

## Current state (2026-12-10)

History and every number behind these lines: SL protocol §5–§20 (`docs/04-sl-ranking-protocol.md`), the run records in `results/`, [model status](model-status.html).

- **Default (the user's decision of 2026-12-06, SL protocol §18.2)**: the contextual gene-embedding model (code and protocols: the gene-knowledge, cell-set model) on the Tx1-alone layout with Stack-Large cell embeddings (no basal mean token; mean cell embedding, wider map, pseudo-cells for the bulk-only lines, conditional adapter) and the pair head in two parts at the fixed reference (`model.head: decoupled`), 80 training lines (`configs/sl/encoder_stack_decoupled.yaml`, `encoder_stack_decoupled_seed{0,1,2}_encoders_decoupled`). Mean of three seeds, validation / 16 test lines / 5 test lines without measured GeneEffect: mean of the four metrics 0.540 / 0.536 / 0.493; test normalized AUPRC 0.325 / 0.299, recall in the top 10% 0.535 / 0.458. **Earlier default** (`configs/sl/head_linear.yaml`, Tx1-3B basal cell tokens, linear pair head; "the default" in SL protocol §5 to §18.1 and in the late-fusion configs): 0.536 / 0.533 / 0.512. **Best Tx1-3B model** (quote it for Tx1; `configs/sl/head_decoupled_tx1.yaml`, `_reference` runs, §16–§17): 0.539 / 0.533 / 0.497. Above every published baseline (PromptCASL, one run, test normalized AUPRC 0.238 / 0.202, recall 0.447 / 0.406; no interval against the three-seed means yet). Baselines not run yet: `SLformer`, `BioPathNet`, `Struct2SL` ([review](docs/notes/2026-11-26-sl-baseline-literature-review.md)).
- **Selection and success** (the user's decisions of 2026-12-02 and 2026-12-04, SL protocol §3): the validation normalized AUPRC chooses the epoch and the phase inside a run. Arms are compared by the plain mean of the four validation metrics (normalized AUPRC, AUROC, recall and NDCG in the top 10%) with a paired line bootstrap (harness Tables 5 and 8): every arm at seed 0, then seeds 1 and 2 for an arm above the base. The test metrics on the two test sets are the result; **the 5 test lines without measured GeneEffect are reported and decide nothing**. **Reporting** (`results-report` skill): a result is the mean of three seeds (`src.experiments.sl.late_fusion`, the rows without `+`), in two tables (the mean of the four metrics on validation / 16 / 5 test lines; every metric on the 16 and the 5); a seed-0 table is for arms in development only; no two-seed ensemble in the default report. Harness config: `configs/sl/benchmark_auprc_selection.yaml` (run ids `<config>_seed0_auprc`).
- **Closed routes, no arm above the default** (each with its section): context inputs, 21 arms, and one text encoder (`Qwen/Qwen3-Embedding-8B`; the gene text stays PIE's) (§5–§6); the head study (§6); the trained default does not use its basal cells (§7); mean cell embedding and soft subgroups (§8); fusions of one basal input, and late fusion of two (§9–§10); the knowledge stream (§11); the gradient norm limit, `input_norm`, `state_norm` and `ema_decay` stay off (§12–§14); native basal routing (§13); the Tx1-alone fix study (§15); the pair head in two parts, cross-line loss and pair features (§16); the centred head: the line part is a memory of the training lines (§17); STATE SE-600M, Stack-Large and EMBER in place of Tx1-3B: the frozen encoder is not the limit (§18–§18.1). Across these, no model uses its own line (own score minus the mean score on four other lines' inputs: −0.003 to +0.006), while a ridge reads the line part of GeneEffect from each mean cell embedding (0.09 to 0.17). Two seeds of one run agree at a rank correlation of only 0.67 to 0.74 in a line, so a test difference of about 0.02 between two arms is training noise. **Second-order identification (§19, closed 2026-12-08)**: `model.pair_channels` (zero-start centred linear term per channel; `hpc/run.sh sl-second-order`; `src/experiments/sl/second_order.py`; records `results/sl_idgap_{w1,w2,r2}/`): arm minus the default −0.001 to +0.004 on validation, −0.001 to +0.001 on the 16 test lines; the DepMap natural-loss interaction route is closed (§19.4), steady-state single-gene proxies are bounded at ≤ +0.002 (§19.5), and no public static source adds to the default (HAP1 scores of Billmann 2026, yeast orthologs, other BioGRID rows: −0.000 to +0.001).
- **Current direction: the root-cause improvement plan** (`docs/specs/2026-12-09-sl-root-cause-improvement-design.md`, local; approved 2026-12-09; the study of a row's screen is accepted as a model input; the user's goal: a higher SL score from second-order signal, not the use of the own line). It replaces the GI pretraining design of 2026-12-08 (a second session's branches `feat/gi-pretrain-w1`, `feat/gi-armc`, not merged). **First wave (SL protocol §20, record `results/sl_rootcause_w1/`; ten arms, three seeds; code `src/experiments/sl/row_values.py`, `embedding.py`; configs `configs/sl/rootcause_*.yaml`):** **the user's aim (2026-12-09, changed 2026-12-10): a model that holds in unseen lines and on unseen pairs; a lookup of the pair's training labels is not a model of this work.** The pair lookup by study (`model.pair_lookup`, target encoding of the pair's labels in the other training lines) scores 0.580 / 0.568 on validation / 16 test lines against the default's 0.540 / 0.536, but the whole gain is on pairs whose label agrees with the training lines; on test it is below the default on new pairs (0.319 against 0.398) and on pairs whose label differs (−0.088 against 0.126). It stays as a control only. **The base since 2026-12-10 (the user's decision; the objective is chosen by its soundness, not by the highest score): the full soft target** (`configs/sl/objective_soft_target_full_same_line.yaml`, §20.4–§20.5): every training row with a score has a target from the rank of its score inside its class in its screen (`stage_two.soft_target: {not_called, called}`, the knots of a map for each class), calibrated on the share of rows that a second study of the same line calls SL: 0.546 / 0.533 / 0.501 (the earlier default minus it: −0.006 [−0.014, +0.002] on validation, +0.003 [−0.006, +0.013] on test). The calibrated ramp of §20.2 (0.551 / 0.539 / 0.497) has a soft label on a part of the rows only and is not the base. **The distinct row draw** (`stage_two.row_draw: distinct`, §20.6, `..._same_line_distinct.yaml`; no copy of a row in a visit of a line, fewer not-called rows in place of copies of the called rows, each row equal in a step): 0.546 / 0.529 / 0.494 (+0.000 [−0.011, +0.010], −0.004 [−0.012, +0.006] against the base); the score on the training lines falls from 0.746 to 0.669, two seeds agree more (0.749 / 0.771 against 0.699 / 0.760), the new pairs are higher in the mean (0.434 / 0.436 against 0.386 / 0.382, not established by seed); the user has not decided if it joins the base. **The pairs whose label differs between lines are not a claim and decide nothing** (the user's decision of 2026-12-10): every arm is far below a random ranking there (0.06 to 0.17 against 0.38). The user's rule for such a study: the two most promising arms, six runs, no OHEM. The focal loss (`stage_two.focal_gamma`) lowers the score over every pair (−0.001 to −0.007 on test) and moves 0.01 to 0.02 from the pairs whose label agrees with the training lines to the new pairs and the pairs whose label differs; the mining of hard not-called rows (`stage_two.mining`), OHEM without a class ratio, the GeneEffect weights and the study-balanced line draw (`stage_two.line_draw: study`) do not help. The default ranks the pairs whose label differs the wrong way round (AUROC 0.21 to 0.23), and a pair's label repeats in a second study almost as often in another line as in the same line (Jaccard 0.159 against 0.136). **Pair-embedding arms** (§20.3; the second session's GI pretraining code with `main` merged in, branch `feat/pair-embedding`, not merged; `configs/sl/pair_embedding_*.yaml` there, with the old form of `soft_target`): the static pair embedding, the context encoder and both, on the calibrated soft target, are not above it (−0.003 to −0.001 on validation, +0.000 to +0.002 on test); the static embedding gains only on pairs whose label agrees with the training lines and is below on new pairs (0.389 against 0.406 on test); its encoder does not carry to held-out genes (Spearman 0.044) and the context encoder orders a pair between held-out training lines at chance (0.51 to 0.52). **Next on the second-order signal: the GI-definition design** (`docs/specs/2026-12-10-sl-gi-definition-design.md`, local; the user approved its order of work and a screen's raw single and double LFC as extra training targets on 2026-12-10; nothing has run): the first-order share of the labels and of the score, the static pair encoder on the confident HAP1 rows with a holdout of pairs, the K-562 Perturb-seq probe (Replogle 2022 against Horlbeck 2018), a components table and head (F_A, F_B, F_AB of a screen), the Billmann label arm; the context encoder and the probe on the line's cells are on hold. Related work: `docs/notes/2026-12-10-gi-definition-related-work.md` (one Codex search, citations not checked a second time).
- **Baseline fidelity** (plan, local: `docs/specs/2026-12-02-baseline-fidelity-fixes-plan.md`): fixes for SLIdR, Kebabci, MiT4SL, KG4SL, PARIS, MVGCN-iSL and PromptCASL are in the code; their runs write to `_fidelity` folders, and the baseline rows of Table 1 stay the old ones until that harness run.
- **Benchmark** ([card](docs/data/sl-benchmark.html)): labels in `data/sl_studies/benchmark_v2` (H20); 77 lines, 44/17/16, and 36 bulk-RNA training lines (80 training lines with a two-class genetic screen). **Two test sets**: every test line (16), and the test lines without measured GeneEffect (5).
- **Stage one**: no reader beats the linear model refitted on the frame (per-line residual Spearman 0.226 / 0.227; GeneEffect protocol §8). Tx1 reads a random 2,047 of a cell's expressed genes; measure basal-cell properties on the 421 single-cell training lines, not on the lines with SL labels.
- **Code cleanups**: 2026-12-02 (`c15f2c9`: the joint GeneEffect track, cell-state telemetry, first stage-two study, PIE editor scorer, linear-model side analyses) and 2026-12-09 (the line-specificity and target-option analyses, and the first forms of the second-order channels, whose Revision 2 code is now in `second_order.py`; `git show ddc21b4:<path>`). Repo audits: `docs/repo-scan/<date>/` (local only). One config is one experiment at seed 0: train, select `best.pt` on **validation**, score it once on test. H20: ports 30757 and 30838 both work and both pull with `hpc/pull.sh` (the set-up of a new container is in the `hpc-execution` skill).

## Commands

Python 3.11–3.12, managed by `uv`, run from the repo root as modules (`-m`); imports are `src.*`. Every `hpc/run.sh`
subcommand and `python -m` entry point is in `hpc/README.md`; the module map is `src/README.md`.

```bash
uv sync                                                   # core deps + dev group (pytest, ruff)
uv run python -m pytest tests -q > pytest.txt 2>&1       # full suite; redirect — see rtk note
uv run python -m pytest tests/experiments/sl/test_embedding.py -q  # one file; -k for one test
.venv/bin/ruff check .                                    # lint (E,W,F only; import order not enforced)
.venv/bin/ruff format <files you touched>                 # never `ruff format .` — rewrites unrelated files
```

- **Local Mac has no GPU, no model weights, no raw data.** Preparation, training and evaluation run on the H20 container (`hpc-execution` skill), without a scheduler. Tests use synthetic fixtures and skip silently when gitignored data or `accelerate` is missing — an "it imports" check proves nothing about an asset-dependent path. Set `PYTHONPATH=third_party/pie/src` for vendored PIE tests.
- A global `rtk` hook rewrites Bash output: `ruff check .` prints `[]`, foreground pytest shows fake collection errors. Use `.venv/bin/ruff` and redirect pytest to a file. `rtk proxy <cmd>` when exact output matters.
- **Baseline the suite before changing code** (full run to a file) so a failure you cause is distinguishable from one you inherit.
- `tests/conftest.py` is load-bearing (`PYTORCH_ENABLE_MPS_FALLBACK`, `OMP_NUM_THREADS` before torch loads). Running a test file as a script segfaults; `-m` markers do nothing.

## Project rules

- When a change alters behaviour a doc describes, update that doc in the same change. Update this file and
  `README.md` in every conversation: replace old text (the current state holds the latest status only; history lives in
  `results/` and the protocols), and keep both short (this file under 100 lines). When a model design finishes its run, update `model-status.html` (its design, figure and SL-benchmark scores on the two test sets; test metrics only, validation stays in the run record).
- Experiment code reports results (format: `.claude/skills/results-report`); decisions are made by reading them, not in code.
- No formalism gates: do not add digest pinning, contract verifiers, eligibility ceremony or any check that blocks a run on
  model quality. Record provenance and proceed; model-quality signals are telemetry. The existing guards against silent wrong artifacts (below) fail closed and stay.
- GPU work needs the H20 container: finish everything local first (config, tests, commit, push) and end with the exact `hpc/run.sh` launch command.
- Sync code between machines through Git only: commit, push, then run `hpc/pull.sh` in the H20 checkout (HTTPS with retries, no agent forwarding). Never rsync/scp/tar working trees.
- Work done on its own branch or worktree is merged into `main` as soon as the feature is established as working — suite and
  lint pass, any required or requested review is adjudicated, and an asset-dependent path has run on the H20 host — then `main` is pushed and the branch
  deleted. Do not leave finished work on a side branch. These pushes of `main`, and the push before GPU work, are approved.
- Commits use Conventional Commits (`feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `chore`).
- Codex review is **required after each wave of implementation that follows a written spec**: one run of the code against the spec (`codex review "<prompt>"` that names the spec file and the wave's base commit; `--base` takes no prompt). A doc update or a small change gets no Codex review, unless the user asks.
  Run it from Bash (the slash commands are `disable-model-invocation`), in a fresh `CODEX_HOME` with only `auth.json` and a `config.toml` (`model = "gpt-6.1-sol"`, `model_reasoning_effort = "high"`,
  `approval_policy = "never"`; recreate it per review, or Codex loads MCP servers and hangs), in the background to a file, and adjudicate the findings against the code.

## Architecture rules

- `data` and `model` never import `training`, `eval` or `experiments`. Each track's commands live in `src/experiments/{linear_model,sl,stage_one}`;
  retired code is removed (cite `git show <sha>:<path>`). Tests mirror `src`; shared synthetic worlds live in `tests/fixtures/`.
- **Expression space.** Everything except Tx1's input is log space: whole-library `normalize_total` to a recorded target `T`,
  `log1p`, then STATE's HVG slice. Tx1 reads raw UMI, not CPM.
- **Preparation** (`src/experiments/prepare.py`) is the only place raw data is read. It writes fixed caches and a manifest
  recording `expression_space` under `data/geneeffect_joint/v2`; training opens those caches and never rebuilds them. An
  existing root grows by the lines it lacks, in the recorded space.
- `configs/benchmarks/cell_line_geneeffect_split.json` (the **final split**, [card](docs/data/cell-line-geneeffect-split.md)) is
  the sole membership authority (line counts in its card; bulk-only lines join the linear model's training side through bulk RNA).
  Gene means, selective genes, residual SD and context PCA fit on its labelled training lines; `src/data/splits.py:assert_fit_eligible` guards every fit.
- Checkpoint selection reads validation only: the normalized AUPRC for the SL model (SL protocol §3), the per-line residual
  Spearman for stage one (GeneEffect protocol §4). A run scores its chosen `best.pt` on test once.
- Only split, config, provenance files and the linear model's reference tables are tracked data.

## Pitfalls and claim boundaries

Mistakes here produce a complete-looking **wrong artifact**, not an exception.

- One null run with new data or a new foundation model does not close that route. Report it, find why it did not help
  (input, reader, training, scale), and test the next change on the same route.
- Never weaken the fail-closed loads: no `.get(key, default)` config reads, no bypass of the `expression_space` manifest
  check, no bare `load_state_dict(..., strict=False)`. Use a checkpoint only with the split it was trained on.
- Residuals: targets center on the fold-fit `mu_hat_g^(-c)`, predictions on `mu_bar`; centering a prediction on `mu_hat`
  scores Spearman +1.0 by construction.
- Join cell lines by DepMap ModelID (or the reviewed ID in `configs/benchmarks/sl_line_identities.csv`), never by names
  (`K-562` ≠ `K562`). Fit means, gene membership and normalization on labelled training lines only.
- Context claims need residual evaluation against context-blind baselines (GeneEffect protocol §5, SL protocol §3).
  Single-gene predictions are not SL evidence.