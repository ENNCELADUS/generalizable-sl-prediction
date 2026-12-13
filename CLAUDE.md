# CLAUDE.md

## Research task and document authority

The task is context-specific synthetic-lethality (SL) prediction in held-out **cell lines**, read from their basal
profiles with a single-cell foundation model: stage one predicts DepMap GeneEffect, stage two ranks SL partners against
experimental SL-database labels (`docs/01-blueprint.md` §3). **The goal is SL performance in held-out lines.** Stage one is
a means: its accuracy is no goal and no bar for SL work. Report SL first, then the stage-one numbers of the reader behind
it. 

`docs/` outranks this file. Start at `docs/01-blueprint.md` (introduction, related work, task; no modelling); `docs/02-literature-review.md`
is the extended related work; `docs/03-geneeffect-protocol.md` (rules §5) and `docs/04-sl-ranking-protocol.md` (rules §3; a living protocol: methods, rules, the default in §26) are the executable protocols. The expression space follows
`docs/specs/2026-10-02-expression-space-and-all-pipeline-design.md`. Read the `docs/data/` card before using a dataset. Results live in `results/` (local Mac only), indexed by the experiment registry `results/registry.sqlite` (`python -m src.experiments.registry`); "SL protocol §N" for N from 5 to 25 is registry study `sl-N`. `docs/specs/` is local only too (finished designs in `history/`).

Name every model, head, arm, variant, run and stage by what it is ("shared MLP head", "the seed-0 joint backbone"), never by a
bare internal label (`A0`, `V1`, `Tier 3`). Where code uses a label, give it once in parentheses at first use.

Two words for what the model reads of a cell line `c` (blueprint §3.2). **Basal**: its scRNA-seq input, the core input (basal cells, basal cell tokens, basal mean token, basal state). **Context inputs**: the other data of the line (text, lineage, DNA, protein; `model.context_inputs`, and `model.gene_context_inputs` for a value of each gene). Never call the scRNA-seq input "the cell line", "the line input" or "the line state".

## Current state (2026-12-13)

Numbers and history: the registry (`uv run python -m src.experiments.registry show §25`, `search`, `compare`; "the default" of a study is the one of its date), [model status](model-status.html).

- **Default** (SL protocol §26): `configs/sl/default_evidence_weighted_bce.yaml`, trial 39 of the structure search with the evidence-weighted binary cross-entropy (in code: the gene-knowledge, cell-set model), adopted after the loss comparison (§25) for its rationale. Mean of four metrics, three seeds, validation / 16 / 5 test lines of the split before 2026-12-13: 0.5467 / 0.5466 / 0.4906; rerun on the new split open.
- **Closed routes** (`registry list --kind study --status closed`; SL protocol, scientific boundaries): context inputs, head variants, fusions, the knowledge stream, regularizer switches, other or trained-in encoders, second-order pair channels and static pair sources, the pair lookup, objectives, samplers and mining, pair embeddings (`feat/pair-embedding`, not merged), both hyperparameter searches. No model uses its own line.
- **Current direction: second-order signal** (plan `docs/specs/2026-12-09-sl-root-cause-improvement-design.md`, local). The GI-definition design (branch `feat/gi-definition`, not merged; its section numbers are not this protocol's; record `results/sl_gi_definition/`): no arm above the default; one positive signal, the K-562 Perturb-seq probe. Open, the user's decision: the probe in hTERT RPE-1, and a predicted response in place of the measured one.
- **Benchmark** ([card](docs/data/sl-preprocessing.md)): `data/sl_studies/benchmark_v2` (§24); SL split of 2026-12-13 (card §5): every Perturb-seq line and its patient trains; 40 / 17 / 20 single-cell lines; test sets: all 20, and the 3 without measured GeneEffect. Stage one fits the SL training lines and stops on 10% of lines without an SL label. Perturb-seq: [card](docs/data/perturbseq.md); no model reads it yet.
- **Baselines**: fixes for seven published baselines are in the code (plan `docs/specs/2026-12-02-baseline-fidelity-fixes-plan.md`, local); their runs write to `_fidelity` folders, and Table 1 keeps the old rows until that harness run. Not run yet: `SLformer`, `BioPathNet`, `Struct2SL`.

## Commands

Python 3.11–3.12, managed by `uv`, run from the repo root as modules (`-m`); imports are `src.*`. Every `hpc/run.sh`
subcommand and `python -m` entry point is in `hpc/README.md`; the module map is `src/README.md`.

```bash
uv sync                                                   # core deps + dev group (pytest, ruff)
uv run python -m pytest tests -q > pytest.txt 2>&1       # full suite; redirect — see rtk note
uv run python -m pytest tests/experiments/sl/test_embedding.py -q  # one file; -k for one test
.venv/bin/ruff check .                                    # lint (E,W,F only; import order not enforced)
.venv/bin/ruff format <files you touched>                 # never `ruff format .` — rewrites unrelated files
uv run python -m src.experiments.registry search "<words>" --json   # past results; also show, compare, update, verify
```

- **Local Mac has no GPU, no model weights, no raw data.** Preparation, training and evaluation run on the H20 container (ports 30757 and 30838; `hpc-execution` skill, also for the set-up of a new container), without a scheduler. Tests use synthetic fixtures and skip silently when gitignored data or `accelerate` is missing — an "it imports" check proves nothing about an asset-dependent path. Set `PYTHONPATH=third_party/pie/src` for vendored PIE tests.
- A global `rtk` hook rewrites Bash output: `ruff check .` prints `[]`, foreground pytest shows fake collection errors. Use `.venv/bin/ruff` and redirect pytest to a file. `rtk proxy <cmd>` when exact output matters.
- **Baseline the suite before changing code** (full run to a file) so a failure you cause is distinguishable from one you inherit.
- `tests/conftest.py` is load-bearing (`PYTORCH_ENABLE_MPS_FALLBACK`, `OMP_NUM_THREADS` before torch loads). Running a test file as a script segfaults; `-m` markers do nothing.

## Project rules

- **Keep this file short**: under 100 lines and 2,000 words (`wc -lw CLAUDE.md`); the current state at most 8 bullets of at most 60 words. Update the current state and `README.md` in every conversation, and a doc in the same change as the behaviour it describes:
  - **Replace, do not append**: write a changed bullet again; remove old statuses, earlier defaults and date chains (the registry and git keep the history). At a limit, remove the oldest or least useful text before you add text.
  - **Point, do not copy**: give a fact that has a home (registry study, run record, data card, spec, `model-status.html`, `hpc/README.md`) as a pointer; the only numbers are the default's. Keep what changes the next agent's work: the default, open work and the decision it waits for, closed routes as keywords. Put a lasting rule from the user in the rule sections as one line.
  - When a model design finishes its run, update `model-status.html` (its design, figure and SL-benchmark scores on the two test sets; test metrics only, validation stays in the run record).
- Experiment code reports results (format: `.claude/skills/results-report`); decisions are made by reading them, not in code.
- A result goes to `results/<run>/` and the registry (`results-report` skill: `results/_registry/studies.yaml`, then `registry update`), not to the protocol; change a protocol only when a method, a rule or the default changes.
- No formalism gates: do not add digest pinning, contract verifiers, eligibility ceremony or any check that blocks a run on
  model quality. Record provenance and proceed; model-quality signals are telemetry. The existing guards against silent wrong artifacts (below) fail closed and stay.
- GPU work needs the H20 container: finish everything local first (config, tests, commit, push) and end with the exact `hpc/run.sh` launch command.
- Sync code between machines through Git only: commit, push, then run `hpc/pull.sh` in the H20 checkout (HTTPS with retries, no agent forwarding). Never rsync/scp/tar working trees. This checkout's `.git/info/exclude` ignores every `data` directory: `git status` does not show a new file under `src/data/`, `tests/data/` or `docs/data/`; add it with `git add -f`, or the H20 pull lacks it.
- Work done on its own branch or worktree is merged into `main` as soon as the feature is established as working — suite and
  lint pass, any required or requested review is adjudicated, and an asset-dependent path has run on the H20 host — then `main` is pushed and the branch
  deleted. Do not leave finished work on a side branch. These pushes of `main`, and the push before GPU work, are approved.
- Commits use Conventional Commits (`feat`, `fix`, `perf`, `refactor`, `docs`, `test`, `chore`).
- Codex review is **required after each wave of implementation that follows a written spec**: one run of the code against the spec (`codex review "<prompt>"` that names the spec file and the wave's base commit; `--base` takes no prompt). A doc update or a small change gets no Codex review, unless the user asks.
  Run it from Bash, in the background to a file, in a fresh `CODEX_HOME` with only `auth.json` and a `config.toml` (`model` and `model_reasoning_effort` of `.codex/config.toml`: `gpt-6.3-astra`, `medium`;
  `approval_policy = "never"`; recreate it per review, or Codex loads MCP servers and hangs); adjudicate the findings against the code.

## Architecture rules

- `data` and `model` never import `training`, `eval` or `experiments`. Each track's commands live in `src/experiments/{linear_model,sl,stage_one}`, the registry in `src/experiments/registry`;
  retired code is removed (cite `git show <sha>:<path>`; the cleanups of 2026-12-02 and 2026-12-09: `c15f2c9`, `ddc21b4`). Tests mirror `src`; shared synthetic worlds live in `tests/fixtures/`.
- **Expression space.** Everything except Tx1's input is log space: whole-library `normalize_total` to a recorded target `T`,
  `log1p`, then STATE's HVG slice. Tx1 reads raw UMI, not CPM.
- **Preparation** (`src/experiments/prepare.py`) is the only place raw data is read. It writes fixed caches and a manifest
  recording `expression_space` under `data/geneeffect_joint/v2`; training opens those caches and never rebuilds them. An
  existing root grows by the lines it lacks, in the recorded space.
- `configs/benchmarks/cell_line_geneeffect_split.json` (the **final split**, [card](docs/data/cell-line-geneeffect-split.md)) is
  the sole membership authority (line counts in its card; bulk-only lines join the linear model's training side through bulk RNA).
  Gene means, selective genes, residual SD and context PCA fit on its labelled training lines; `src/data/splits.py:assert_fit_eligible` guards every fit.
- One config is one experiment at seed 0. Checkpoint selection reads validation only: the normalized AUPRC for the SL model, the per-line residual
  Spearman for stage one (GeneEffect protocol §4). A run scores its chosen `best.pt` on test once. SL arms compare by the validation mean of four metrics (seed 0, then seeds 1 and 2 for an arm above the base); a result is the three-seed mean in the two tables of SL protocol §3 (`results-report` skill); the test lines without measured GeneEffect decide nothing. Seeds agree at a rank correlation of only 0.67 to 0.74 in a line, so a test difference of about 0.02 between two arms is training noise (§10).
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
- The aim is a model that holds in unseen lines and on unseen pairs, with gains from second-order signal (SL protocol §20); a row's screen study may be a model input. A lookup of the pair's training labels (`model.pair_lookup`) is a control, never the model. Choose an objective by its soundness, not its score. The pairs whose label differs between lines decide nothing. A new question on the objective gets at most two arms at three seeds; no new OHEM or mining arm.