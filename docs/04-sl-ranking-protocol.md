# Experiment Protocol: Held-Out-Cell-Line SL Ranking

Updated 2026-12-03. The executable protocol for **stage two (context-specific SL ranking in held-out cell lines)** under
[the research blueprint](01-blueprint.md): objective (§1), active metrics and test sets (§2), rules (§3), label
ceilings (§4), the active contextual gene-embedding model (§5), the normalized-AUPRC benchmark and text encoder (§6),
the basal input gate (§7), and the cell-embedding representation comparison (§8). The default model since 2026-12-13
is in §26; the default of an earlier section is the one of its date. Data card:
[SL benchmark card](data/sl-preprocessing.md). Commands: [runbook](../hpc/README.md).

Retired tracks (the unbuilt nine-context split, the first three-screen stage-two run, the modular conditional/buffer
backbone, co-detection inputs, the PIE editor, the ramp-target logistic head, and historical recall-selected run logs
prior to 2026-12-02) were archived; read their code at `git show c15f2c9:<path>` and their full historical protocol
text with `git show a2bdeca:docs/04-sl-ranking-protocol.md`.

## 1. Objective and prediction unit

For each held-out cell line $c$, rank canonical unordered gene pairs $(a, b)$ using its basal single-cell transcriptome
and gene features. Output a positive-is-SL score $s(a, b \mid c) = s(b, a \mid c)$ (for an anchor screen, gene $a$ is
the anchor and $b$ is the candidate partner). No measured GeneEffect or SL label from $c$ may enter the deployable
feature path.

The primary question is whether a model reading a cell line's basal profile produces a context-specific SL ranking that
generalises to **unseen cell lines** beyond pair identity, pan-essentiality, and context-ablated baselines.

## 2. Metrics and test sets

Benchmark: `data/sl_studies/benchmark_v2` ([card](data/sl-preprocessing.md)), 77 single-cell lines (44 train / 17
validation / 16 test) plus 36 bulk-RNA training lines (80 training lines with a two-class genetic screen).

- **Four ranking metrics** (computed per screen, averaged over screens, studies, then lines; `src/experiments/sl/benchmark_baselines.py`):
  1. **Normalized AUPRC** (chance-corrected AUPRC): $(\mathrm{AUPRC} - \pi) / (1 - \pi)$, where $\pi$ is the screen's
     positive rate (0 for random, 1 for perfect).
  2. **AUROC**.
  3. **Recall @ top 10%**: share of SL pairs in the top 10% of the screen, divided by $\min(\text{SL pairs}, \text{top 10\%})$
     so a perfect ranking always scores 1.
  4. **NDCG @ top 10%**: top-10% recall with each place weighted by $1/\log_2(\text{place}+1)$, divided by the ideal
     ranking (replaced recall at 10% FPR on 2026-12-02).
- **Arm-comparison score:** `four_metric_mean`, the plain mean of the four metrics per line, compared between arms via
  a 95% paired line bootstrap (`paired_differences`, harness Tables 5 and 8).
- **Two test sets** (reported in `model-status.html` Table 1 and harness Table 7):
  1. **All test lines** (16 lines).
  2. **Test lines without measured GeneEffect** (5 lines: SK-MEL-5, MeWo, HEK-293, MP41, 293T — a subset of the 16).
     Reported, and it decides nothing (§3).
- **Row sets (`training_calls`):** pairs seen in the same study in training lines split by whether no training line
  called the pair SL, training lines differ, or every training line called it SL; plus unseen (new) pairs.
- **Line-specificity diagnostics** (harness tables, not selection metrics):
  - *Basal-input controls* (no refit): `mean_input` (fit lines' mean expression, no cells — one score per pair across
    all lines), `other_line` (mean over `eval.other_lines: 4` seeded other lines' inputs), `no_cells` (own line without
    basal cell tokens; a line that reads its cells alone keeps a zero basal mean token, §12), and `pooled_cells` (soft
    subgroups collapsed to their weighted mean before the cell token map: a control of the pooled input).
  - *Cross-line ordering* (`cross_line_ordering`): over pairs $(c^+, c^-)$ of held-out lines in the same study where one
    called the pair SL and the other did not, the share with $s(c^+) > s(c^-)$ (0.5 for any line-invariant score).

## 3. Rules

Follows the [GeneEffect protocol rules](03-geneeffect-protocol.md#5-rules) plus these SL-specific rules:

- **Strict held-out isolation.** Test lines are absent from stage-one GeneEffect training, $\mu_{\text{train}}$,
  stage-two SL training, hyperparameter/checkpoint selection, scaling, calibration, and thresholding. Validation lines
  select only and are never promoted into training.
- **Epoch and phase selection (2026-12-02).** Inside a run, **validation normalized AUPRC** selects the epoch and the
  stage-two phase (`src.experiments.sl.embedding`: `SELECT`, `choose_phase`; ties go to the earlier phase). Published
  baselines keep the selection rule of their own papers.
- **Arm comparison (2026-12-02, for studies from §7 onward).** Arms are compared by the validation `four_metric_mean`
  with a paired line bootstrap: every arm runs at seed 0 first; an arm above the base then runs at seeds 1 and 2 with
  the base and replaces the base only if its three-seed mean exceeds the base's. (Studies up to §6 chose arms by
  validation normalized AUPRC.) Test metrics on the two test sets are logged for each arm and never used to choose.
- **Reporting (2026-12-04).** A reported result is the mean of three seeds (seeds 0, 1, 2; each line's metrics, the
  mean over the runs; `src.experiments.sl.late_fusion`, the rows without `+`). Two tables: the `four_metric_mean`
  on validation, the 16 test lines and the 5 test lines without measured GeneEffect; then every metric on the 16
  test lines and on the 5 test lines. A table of seed 0 alone is for arms in development only (the seed-0 screen of
  a study, named so in its caption). The two-seed ensemble of §10 is an analysis, not a part of the default report.
  The studies up to §12 gave their seed-0 screens and three-seed contrasts before this rule.
- **The 5 test lines decide nothing (the user's rule of 2026-12-04).** The 5 test lines without measured GeneEffect
  keep their columns in every report. No choice reads them: not the final model, not the default, not an arm, and
  not a statement that one model is above or below another. Five lines are too few for a stable difference. A
  choice reads validation (the rules above); the 16 test lines are the result.
- **Identity and split authority.** Join lines by DepMap ModelID or the reviewed ID in
  `configs/benchmarks/sl_line_identities.csv` (Cellosaurus accession or `SL-<study>-<line>`), never by informal name
  (`K-562` ≠ `K562`). A line needs basal scRNA and study labels to enter the single-cell SL split; measured GeneEffect
  supervises stage one only.
- **No per-context z-scoring.** Fit scalers, calibrators, and thresholds on training only. **Per-line z-scoring of
  predictions is forbidden** (consumes the test line's distribution).
- **Common universe and reporting.** Score all arms on one label-independent pair universe. For baseline adapters
  sharing `hpc/common/sl_common.py`, uncovered rows receive the median of covered held-out rows; models reading gene
  order preserve the stored order (23% of rows have `gene_a > gene_b`). Report every test line; never drop a line after
  inspecting its result.
- **Pretraining exposure and scope.** Qualify results with Tx1-3B's Tahoe-100M pretraining exposure of held-out lines.
  A sigmoid output is a ranking score, not a calibrated probability; a single-gene GeneEffect result is not SL evidence.

## 4. Label ceilings

Measured with `src/experiments/sl/line_specificity.py` and `src/experiments/sl/target_options.py` (removed 2026-12-09;
read them and their configs with `git show ddc21b4:<path>`) on the 77
SL split lines (47 studies, 1.74M values):

| Setting | Rank | Top 10% ramp | SL call |
| --- | --- | --- | --- |
| Between two studies (12 study pairs) | 0.039 [−0.017, +0.093] | 0.116 [+0.049, +0.167] | 0.060 [+0.006, +0.119] |
| Inside Harle 2025, two replicates | 0.178 [0.162, 0.196] | **0.392** [0.353, 0.427] | 0.348 [0.313, 0.381] |
| Inside Harle 2025, mean of 2 replicates vs 3rd | 0.225 [0.195, 0.255] | **0.498** [0.439, 0.549] | 0.435 [0.376, 0.490] |

Between studies, the line-specific signal repeats weakly (implying a ceiling near 0.20–0.25 across studies, stronger
between paralog libraries such as Ito/Klingbeil/Ebright). Inside Harle 2025, cross-line ordering reaches a replicate
ceiling of 0.695 across all lines (0.602 validation, 0.709 test; 0.724 for 2-replicate mean vs 3rd).

## 5. Contextual gene-embedding model

`src/model/sl_embedding.py`, `src/experiments/sl/embedding.py`, `hpc/run.sh sl-embedding` (queue:
`hpc/run.sh sl-embedding-queue`). In code and earlier records this is named the *gene-knowledge, cell-set model*. Stage
one is pretraining on GeneEffect; stage two reads the model's gene-in-line embeddings $V(g, c)$.

- **Architecture (width 32).**
  - *Gene vector:* $u_g = \sum_s P_s(k_{gs}) + r_g$, where $k_{gs}$ are frozen, mean-centred gene sources (`gene_text`,
    `esmc_600m`, `string_space`), $P_s$ are linear projections, and $r_g$ is a zero-initialised free per-gene deviation
    regularised by weight decay.
  - *Basal state:* a basal mean token $t_0$ (MLP over bridged pseudo-bulk from [GeneEffect protocol §6](03-geneeffect-protocol.md#6-linear-model),
    or DepMap bulk RNA for bulk-only lines) plus basal cell tokens $t_i$ (linear map of frozen Tx1-3B cell embeddings,
    centred on fit lines' mean cell). Up to `cells.per_step` cells are sampled per training step (dropped at rate
    `cells.dropout`); with `cells.mean_token_dropout`, a line with cells drops $t_0$ at that rate. Bulk-only lines read
    $t_0$ alone. All cells are used at scoring.
  - *Reading and fusion:* $\alpha_g = \operatorname{softmax}_i(q(u_g)\cdot t_i / \sqrt{32})$,
    $h_g(c) = t_0 + \sum_i \alpha_{gi} t_i$, $V(g, c) = u_g \odot h_g(c)$, $z(g, c) = \sum_k V_k(g, c)$. Token maps end
    in zero layers so the untrained model predicts the mean.
  - *Default pair head (`configs/sl/head_linear.yaml`):* symmetric linear head
    $w \cdot [V_A + V_B \,;\, V_A \odot V_B \,;\, \text{combinatorial}]$, with no line term and no own-expression
    shortcut. Other supported options: `model.head` (factorization, small MLP, set, full four-transform),
    `model.context_inputs` (five merge layers: added token, FiLM on basal state, attention token, gated sum, FiLM on
    pair head), `model.gene_context_inputs` (`add`, `scale`), `model.knowledge_context` (a context input that
    changes the gene vector, §11), and optional `line_term` (with `cross_line` pairwise loss
    $\operatorname{softplus}(-[s(c^+) - s(c^-)])$ across same-study lines for Gate 5).
- **Stage one (pretraining).** Direct GeneEffect target $(\text{GeneEffect} - c)/s$ with one global centre $c$ and
  scale $s$ across all fit-line values, MSE loss. Fit lines: labelled single-cell and bulk-only training lines excluding
  every line with an SL label and every patient sibling of one (928 lines). Early stopping uses lowest loss on the SL
  training lines with GeneEffect (out of sample for stage one, one shared coordinate system for all SL lines).
- **Stage two (SL training).** Trains on the **80 training lines** (`bulk_training_lines: true`: 44 single-cell + 36
  bulk-RNA lines with a two-class genetic screen; `data/sl_gene_in_line/v2` for gene-in-line caches). Weighted binary
  cross-entropy (equal weight per line, then study, screen, and class). Phase 1 trains the pair head on the frozen
  stage-one backbone; Phase 2 fine-tunes the whole model with the GeneEffect loss kept at `stage_two.geneeffect_weights`.
  Validation normalized AUPRC selects epoch and phase (§3).
- **Outputs.** `scores/embedding.parquet`, basal-input controls (`embedding_mean_input.parquet`,
  `embedding_other_line.parquet`, `embedding_no_cells.parquet`, and `embedding_pooled_cells.parquet` when using
  subgroups), `predictions.parquet`, `best.pt`, `metrics.json`, and `results.md`.
- **Context-input finding (2026-12-01, [record](../results/sl_line_context_seed0/)).** Across 21 context-input arms
  (Cellosaurus text and lineage with five merge layers, mutations, copy number, DNA signatures, RPPA, metabolites,
  miRNA, histone marks, protein abundance, promoter methylation), no context input beats the linear-head default on
  test, even though context inputs raise stage-one per-line residual Spearman from 0.049 to 0.182–0.207. (Legacy
  conditional-backbone reference: `hpc/run.sh sl-conditional`, `configs/sl/conditional_buffer.yaml`.)

## 6. Normalized AUPRC benchmark and text encoder

All 49 `sl-embedding` configs were re-trained at seed 0 under the 2026-12-02 selection rule (§3: validation normalized
AUPRC; run ids `<config>_seed0_auprc`), scored beside the 14 published baselines in `configs/sl/benchmark_auprc_selection.yaml`
([record](../results/sl_auprc_selection_seed0/), post-cleanup rerun `results/sl_auprc_selection_seed0_cleanup/`).

- **Default model (`configs/sl/head_linear.yaml`).** Normalized AUPRC **0.298** validation / **0.335** on the 16 test
  lines / **0.324** on the 5 test lines without GeneEffect; AUROC **0.797** / **0.786**; recall @ top 10% **0.538** /
  **0.538** / **0.492**; NDCG @ top 10% **0.500** / **0.465**. Above every published baseline: minus PromptCASL on the
  16 test lines +0.097 [+0.044, +0.149] normalized AUPRC and +0.091 [+0.035, +0.146] recall; minus Kebabci on predicted
  GeneEffect +0.095 [+0.056, +0.132] normalized AUPRC.
- **Head study.** Validation normalized AUPRC spans 0.289–0.311. Linear head + own expression is highest on validation
  (0.311; +0.013 [+0.002, +0.025] vs default) but not on test (−0.009 [−0.025, +0.002]). Default stays the plain linear
  head.
- **Context inputs.** The 21 arms give −0.049 to +0.013 validation and −0.066 to −0.003 test normalized AUPRC vs the
  default; none beats the default on test.
- **One text encoder.** Cellosaurus text uses the open `Qwen/Qwen3-Embedding-8B` (`1d8ad4ca`, 4,096-D last-token state,
  64 PCs; `BAAI/bge-m3` removed). Replacing PIE's `gene_text` with Qwen3 (`configs/sl/text_qwen3.yaml`) is neutral
  (−0.009 [−0.030, +0.014] val, −0.014 [−0.050, +0.015] test), so the default keeps PIE's gene text.
- **Training noise.** Two trainings of `text_qwen3.yaml` at seed 0 diverged after stage-one epoch 11 (test normalized
  AUPRC 0.270 vs 0.257; recall 0.522 vs 0.500), so a ~0.02 single-seed test difference is within training noise.
- **Naming convention (2026-12-02).** scRNA-seq input is **basal** (basal cells, basal cell tokens, basal mean token,
  basal state); non-scRNA-seq data are **context inputs** (`model.context_inputs`, `model.gene_context_inputs`).

*(Baseline fidelity fixes of 2026-12-02 for SLIdR, Kebabci, MiT4SL, KG4SL, PARIS, MVGCN-iSL and PromptCASL are tracked
in `docs/specs/2026-12-02-baseline-fidelity-fixes-plan.md` and `configs/sl/benchmark_baseline_fidelity.yaml`.)*

## 7. Basal input gate (Gate 1)

Architecture review Gate 1 ([spec](specs/2026-12-02-sl-architecture-review-design.md)): does the trained default use
its basal cell tokens, and does dropping $t_0$ during training (`cells.mean_token_dropout`) force it to?

- **Arms** (`<config>_seed0_basal`, harness `configs/sl/benchmark_basal_input.yaml`, [record](../results/sl_basal_input_seed0/summary.html)):
  - 80 training lines: `head_linear` (default), `basal_mean_token_dropout` (`mean_token_dropout: 0.5`).
  - 44 single-cell training lines (diagnostic): `basal_sc_lines_mean_token` ($t_0$ alone), `basal_sc_lines_both` ($t_0$ +
    cells), `basal_sc_lines_cells` (cells alone, `mean_token_dropout: 1.0`, no cell dropout).
- **Result** (validation 17 lines: four metrics + mean; test 16 lines: normalized AUPRC + mean of the four):

  | Run | Norm. AUPRC | AUROC | Recall @ 10% | NDCG @ 10% | Val mean | Test norm. AUPRC | Test mean |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `head_linear` | 0.298 | 0.808 | 0.538 | 0.486 | 0.533 | 0.335 | 0.543 |
  | `head_linear`, scored without cells | 0.300 | 0.809 | 0.535 | 0.486 | 0.532 | 0.340 | 0.543 |
  | `basal_mean_token_dropout` | 0.289 | 0.811 | 0.544 | 0.482 | 0.532 | 0.306 | 0.524 |
  | `basal_mean_token_dropout`, scored without cells | 0.290 | 0.814 | 0.553 | 0.485 | 0.535 | 0.312 | 0.528 |
  | `basal_sc_lines_mean_token` | 0.288 | 0.801 | 0.516 | 0.473 | 0.519 | 0.305 | 0.512 |
  | `basal_sc_lines_both` | 0.288 | 0.800 | 0.535 | 0.485 | 0.527 | 0.313 | 0.520 |
  | `basal_sc_lines_both`, scored without cells | 0.288 | 0.803 | 0.530 | 0.479 | 0.525 | 0.311 | 0.522 |
  | `basal_sc_lines_cells` | 0.266 | 0.797 | 0.508 | 0.460 | 0.508 | 0.293 | 0.514 |

- **Paired differences in `four_metric_mean` (val / test):** `head_linear` minus `no_cells` +0.000 [−0.007, +0.007] /
  −0.000 [−0.009, +0.010]; `basal_mean_token_dropout` minus `head_linear` −0.001 [−0.019, +0.016] / −0.019 [−0.044, +0.007];
  on 44 lines, cells alone minus $t_0$ alone −0.012 [−0.035, +0.014] / +0.001 [−0.016, +0.018].
- **Reading.** The trained default does not use its basal cells for SL ranking; `mean_token_dropout` does not unlock a
  gain; through the narrow cell readout (`RMSNorm → Linear(2560, 32)`, one head), cells do not beat $t_0$. Default stays
  the base.

## 8. Cell-embedding representation comparison (Gate 2, Track A1)

Architecture review Gate 2, Track A1 ([spec](specs/2026-12-02-sl-architecture-review-design.md)): on SL in held-out
lines, is a first-order read of Tx1-3B cell embeddings (mean cell embedding through a wider map) above $t_0$, and is a
second-order read (soft subgroups keeping their spread) above the first-order read?

- **Soft subgroups** (`cells.subgroups`; `subgroup_tokens` in `src.experiments.sl.embedding`, at load): unit-RMS cell
  embeddings, line mean removed, log total HVG count and detected HVG count regressed out, top 32 PCs, diagonal GMM
  (`reg_covar=1e-3`, seed 0) with $K = \min(\text{count}, \lfloor \text{cells}/25 \rfloor)$ (at least 1; subgroups under
  1 cell of weight dropped). `count: 1` is the mean cell embedding.
- **Subgroup readout** (`src/model/sl_embedding.py`, `cell_readout`; linear head, no line term):

  ```text
  t_k      = T(c_k)             T: RMSNorm → Linear(2560, 256) → GELU → Linear(256, 32), zero last layer
  a_g      = 4-head attention of q(u_g) over {t_k}, logits + log π_k
  μ        = Σ_k π_k t_k        v = Σ_k π_k (t_k − μ)²        x = max_k t_k − μ
  h_g(c)   = t_0 + a_g + S([v ; x])        S: linear, no bias
  s(c,A,B) = w · [V_A + V_B ; V_A ⊙ V_B ; u_A ⊙ u_B ⊙ v ; max_k (u_A ⊙ t_k)(u_B ⊙ t_k) − (u_A ⊙ μ)(u_B ⊙ μ) ; flag]
  ```

- **Arms** (44 single-cell training lines, seed 0, run ids `<config>_seed0_cellemb`, code `90bb034`, H20 port 30757;
  harness `configs/sl/benchmark_cell_embedding.yaml` not run by user decision of 2026-12-03):

  | Arm (config) | Val norm. AUPRC | Val AUROC | Val recall @ 10% | Val NDCG @ 10% | Val mean | Test norm. AUPRC | Test mean | Stage-one val / test |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Basal mean token alone (`basal_sc_lines_mean_token`) | **0.288** | 0.801 | 0.516 | **0.473** | **0.519** | **0.305** | 0.512 | 0.069 / 0.088 |
  | Mean cell embedding alone, wider map (`cell_embedding_mean`) | 0.282 | **0.802** | 0.515 | 0.472 | 0.518 | 0.277 | 0.494 | 0.068 / 0.087 |
  | Soft subgroups of cell embeddings (`cell_embedding_subgroups`) | 0.260 | 0.797 | **0.516** | 0.465 | 0.510 | 0.278 | 0.500 | 0.035 / 0.081 |
  | Reference: raw cells, narrow readout (`basal_sc_lines_cells`) | 0.266 | 0.797 | 0.508 | 0.460 | 0.508 | 0.294 | **0.514** | 0.018 / 0.055 |

- **Reading.** (1) The mean cell embedding through the wider map ties $t_0$ on validation (0.518 vs 0.519) and trails on
  test (0.494 vs 0.512). (2) Soft subgroups do not beat the mean cell embedding (0.510 vs 0.518 val; 0.500 vs 0.494
  test). (3) The wider map on the mean beats the narrow raw-cell readout on validation (0.518 vs 0.508) and stage one
  (0.068 vs 0.018), not on test. No arm beats $t_0$, so no seeds 1–2 run; next is Gate 2 Track B (Tx1-3B embeddings for
  bulk-only lines and fusion layers on two 80-line backbones).

## 9. Fusion of a gene vector with the basal state (Gate 2, Track B)

Architecture review Gate 2, Track B ([spec](specs/2026-12-02-sl-architecture-review-design.md)): does a fusion layer
other than $V(g, c) = u_g \odot h_g(c)$ make the Tx1 read useful, when the bulk-like read and the Tx1 read both train on
all 80 SL training lines?

- **Tx1-3B for the bulk-only lines** (`bulk_cell_embeddings`; cache `data/tx1_basal_embeddings/v2_bulk/real`, step
  `bulk_tx1` of `hpc/run.sh sl-gene-in-line`, [card](data/gene-in-line-features.md)): a bulk-only line reads the mean
  Tx1-3B embedding of 32 pseudo-cells, each a multinomial draw of 12,500 counts from the line's DepMap TPM. TPM, not
  raw read counts (user decision of 2026-12-03: the raw-count draw has the larger offset from the single-cell
  embeddings). The loader moves the pseudo-cells by the offset between the two inputs, fitted on stage one's fit lines
  that have both (`bulk_cell_centre`). Check on 110 lines with both inputs (`report.json`, telemetry): the correlation
  of a line's pseudo-cell mean with its own single-cell mean is 0.54, with another line −0.00; the own line is the
  nearest for 77%.
- **Backbones** (each is `head_linear` with the stated change; 80 training lines; linear pair head):
  - Basal mean token alone (`fusion_token_*`): `cell_embeddings: null`, $h_g(c) = t_0$.
  - Mean cell embedding alone (`fusion_cell_mean_*`): one subgroup through the wider map
    (`RMSNorm → 2560 → 256 → GELU → 32`), `mean_token_dropout: 1.0`, `bulk_cell_embeddings`; no $t_0$ on any line.
- **Fusions** (`model.fusion`, `fuse` in `src/model/sl_embedding.py`; hidden width and rank 64, adapter bottleneck 16;
  $z = \sum_k V_k$ in every form; a gene without a vector keeps $V = 0$):

  ```text
  hadamard     u ⊙ h                                             (the base)
  concat_mlp   MLP([u ; h]), one hidden layer, zero last layer
  film         (1 + γ(h)) ⊙ u + β(h)
  adaln_zero   u + α(h) ⊙ FFN((1 + γ(h)) ⊙ LN(u) + β(h))
  bilinear     W_o((P_u u) ⊙ (P_h h))
  adapter      u + W_up(GELU(W_down([u ; h]))), zero W_up
  ```

- **Runs** (run ids `<config>_seed<N>_fusion`, code `b110bff`, H20; harness `configs/sl/benchmark_fusion.yaml`, run
  `benchmark_fusion_seed0`, [record](../results/sl_fusion_seed0/summary.html)): 13 runs at seed 0; seeds 1 and 2 for the default, the Hadamard arm of each backbone,
  `fusion_token_film` and `fusion_cell_mean_adapter`.
- **Result at seed 0** (validation 17 lines: four metrics + mean; test 16 lines: normalized AUPRC + mean of the four;
  the 5 test lines without measured GeneEffect: mean of the four):

  | Run | Norm. AUPRC | AUROC | Recall @ 10% | NDCG @ 10% | Val mean | Test norm. AUPRC | Test mean | Test-5 mean |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | `head_linear` ($t_0$ and raw Tx1 cells, narrow map, Hadamard) | 0.298 | 0.808 | 0.538 | 0.486 | 0.533 | **0.335** | **0.543** | **0.517** |
  | `fusion_token_hadamard` | **0.312** | 0.813 | 0.536 | **0.494** | **0.539** | 0.323 | 0.533 | 0.499 |
  | `fusion_token_concat_mlp` | 0.239 | 0.810 | 0.527 | 0.451 | 0.507 | 0.242 | 0.487 | 0.499 |
  | `fusion_token_film` | 0.300 | 0.811 | 0.540 | 0.491 | 0.536 | 0.307 | 0.521 | 0.491 |
  | `fusion_token_adaln_zero` | 0.295 | 0.799 | 0.517 | 0.468 | 0.520 | 0.329 | 0.533 | 0.500 |
  | `fusion_token_bilinear` | 0.270 | **0.816** | 0.542 | 0.462 | 0.523 | 0.289 | 0.513 | 0.477 |
  | `fusion_token_adapter` | 0.301 | 0.804 | 0.528 | 0.488 | 0.530 | 0.316 | 0.519 | 0.492 |
  | `fusion_cell_mean_hadamard` | 0.266 | 0.809 | 0.515 | 0.460 | 0.513 | 0.290 | 0.513 | 0.487 |
  | `fusion_cell_mean_concat_mlp` | 0.277 | 0.812 | 0.533 | 0.475 | 0.524 | 0.278 | 0.515 | 0.485 |
  | `fusion_cell_mean_film` | 0.290 | 0.802 | 0.528 | 0.477 | 0.524 | 0.315 | 0.522 | 0.488 |
  | `fusion_cell_mean_adaln_zero` | 0.284 | 0.791 | 0.499 | 0.459 | 0.508 | 0.302 | 0.513 | 0.502 |
  | `fusion_cell_mean_bilinear` | 0.277 | 0.811 | 0.536 | 0.470 | 0.524 | 0.285 | 0.521 | 0.485 |
  | `fusion_cell_mean_adapter` | 0.299 | 0.815 | **0.545** | 0.490 | 0.537 | 0.318 | 0.524 | 0.480 |

- **Paired differences in `four_metric_mean` at seed 0 (val / test):**
  - Token backbone, each fusion minus Hadamard: concat and MLP −0.032 [−0.063, −0.003] / −0.046 [−0.084, −0.005]; FiLM
    −0.003 [−0.020, +0.015] / −0.012 [−0.023, +0.000]; AdaLN-Zero −0.019 [−0.041, −0.000] / +0.000 [−0.016, +0.018];
    bilinear −0.016 [−0.034, +0.002] / −0.020 [−0.037, −0.004]; adapter −0.009 [−0.025, +0.005] / −0.013 [−0.029, +0.002].
  - Cell-mean backbone, each fusion minus Hadamard: concat and MLP +0.011 [−0.014, +0.042] / +0.002 [−0.022, +0.030];
    FiLM +0.012 [−0.019, +0.047] / +0.010 [−0.014, +0.034]; AdaLN-Zero −0.004 [−0.035, +0.030] / +0.000 [−0.025, +0.025];
    bilinear +0.011 [−0.010, +0.037] / +0.008 [−0.012, +0.038]; adapter +0.025 [+0.001, +0.053] / +0.012 [−0.010, +0.035].
  - Backbones: cell-mean Hadamard minus token Hadamard −0.026 [−0.052, −0.003] / −0.020 [−0.042, −0.001]; cell-mean
    adapter minus token adapter +0.007 [−0.003, +0.019] / +0.005 [−0.011, +0.022]; token Hadamard minus `head_linear`
    +0.006 [−0.008, +0.018] / −0.010 [−0.024, +0.003]; cell-mean Hadamard minus `head_linear` −0.020 [−0.042, +0.001] /
    −0.030 [−0.053, −0.008].
- **Three seeds** (mean of seeds 0 to 2, from each run's `metrics.json`; the range is over the seeds):

  | Run | Val mean | Test norm. AUPRC | Test mean (range) | Test-5 mean |
  | --- | ---: | ---: | ---: | ---: |
  | `head_linear` | 0.533 | 0.317 | **0.532** (0.525–0.543) | **0.511** |
  | `fusion_token_hadamard` | 0.537 | 0.306 | 0.519 (0.507–0.533) | 0.487 |
  | `fusion_token_film` | **0.540** | 0.310 | 0.525 (0.521–0.531) | 0.492 |
  | `fusion_cell_mean_hadamard` | 0.527 | 0.306 | 0.521 (0.513–0.526) | 0.489 |
  | `fusion_cell_mean_adapter` | 0.532 | **0.321** | 0.531 (0.524–0.538) | 0.491 |

- **Reading.** (1) No arm with one basal input beats the default over three seeds. (2) On $t_0$ alone no fusion beats
  the Hadamard product at seed 0; on the mean cell embedding alone the conditional adapter does on validation. (3) With
  the wider map, the pseudo-cells of the bulk-only lines and the adapter, Tx1 alone ties the default on the 16 test
  lines (0.531 vs 0.532; test normalized AUPRC 0.321 vs 0.317, seeds 0.318–0.323 vs 0.297–0.335). Thus Tx1 is not
  without use: in the default the narrow map and $t_0$ hid it (§7). (4) The default stays the base.

## 10. The two basal inputs together: late fusion without training (Gate 2)

Architecture review Gate 2 ([spec](specs/2026-12-02-sl-architecture-review-design.md)): before any model that reads
$t_0$ and the wider Tx1 read together, what can the two inputs add to each other? The two are two encoders of the same
counts (pseudo-bulk and Tx1 of the same cells; on a bulk-only line, pseudo-cells drawn from the TPM that $t_0$ reads).

- **Method** (`src/experiments/sl/late_fusion.py`, `configs/sl/late_fusion.yaml`; no training): each run's score is
  scaled to zero mean and unit SD in a line; a fused score is the mean of two scaled scores. Rows: one run; two seeds
  of one arm (3 pairs); one run of each of two arms (9 pairs). A row is the mean over its members of each line's
  metrics. Agreement is the Spearman correlation of two runs' scores in a line. Runs: §9's `fusion_token_film`,
  `fusion_cell_mean_adapter` and `head_linear` at seeds 0 to 2.
- **Result** (run `late_fusion_seeds012`, code `53aab9c`, H20 `outputs/sl/late_fusion/`,
  [record](../results/sl_fusion_seed0/summary.html); mean of the four metrics):

  | Score | Val (17) | Test (16) | Test-5 | Agreement, val / test |
  | --- | ---: | ---: | ---: | ---: |
  | $t_0$ alone, FiLM: one run | 0.540 | 0.525 | 0.492 | |
  | Tx1 alone, adapter: one run | 0.532 | 0.531 | 0.491 | |
  | Default: one run | 0.533 | 0.532 | 0.511 | |
  | $t_0$ alone, two seeds | **0.555** | 0.535 | 0.501 | 0.673 / 0.713 |
  | Tx1 alone, two seeds | 0.543 | 0.542 | 0.501 | 0.670 / 0.739 |
  | Default, two seeds | 0.547 | **0.546** | **0.520** | 0.693 / 0.722 |
  | $t_0$ alone + Tx1 alone | 0.552 | 0.539 | 0.498 | 0.656 / 0.704 |
  | $t_0$ alone + default | 0.552 | 0.541 | 0.510 | 0.659 / 0.689 |
  | Tx1 alone + default | 0.549 | 0.545 | 0.508 | 0.657 / 0.697 |

- **Paired differences in `four_metric_mean` (val / test / test-5; line bootstrap, the three seeds held fixed):**
  - ($t_0$ + Tx1) minus the mean of the two two-seed rows: +0.003 [+0.001, +0.005] / +0.000 [−0.002, +0.002] /
    −0.003 [−0.005, −0.001].
  - ($t_0$ + Tx1) minus the mean of the two single runs: +0.016 [+0.012, +0.020] / +0.011 [+0.006, +0.015] /
    +0.006 [−0.001, +0.013].
  - ($t_0$ + Tx1) minus the default, two seeds: +0.005 [−0.006, +0.017] / −0.007 [−0.017, +0.006] /
    −0.022 [−0.036, −0.009].
  - Two seeds minus one run: $t_0$ alone +0.015 [+0.011, +0.019] / +0.010 [+0.006, +0.014]; Tx1 alone
    +0.011 [+0.006, +0.015] / +0.011 [+0.005, +0.016]; default +0.014 [+0.010, +0.018] / +0.013 [+0.010, +0.017].
- **Reading.** (1) The mean of the two inputs equals a two-seed mean of one input: the two inputs make the same errors,
  and a second input adds what a second seed adds. (2) Two runs with different inputs agree almost as much as two seeds
  of one run. (3) Two seeds of one run agree at only 0.67 to 0.74, and a two-seed mean is above one run by +0.010 to
  +0.015 for every arm: the seed is the largest source of error this study measured. (4) The two-seed mean of the
  default is the best row on both test sets.
- **Decision** (user, 2026-12-04): the eight runs of a joint model of the two inputs (spec, "Gate 2, the two basal
  inputs together") are not run. *Limit:* a mean of scores cannot show an interaction of the two inputs that only a
  joint model learns. The default stays the base; Gate 2 is closed.

## 11. The knowledge stream: the Cellosaurus text on the gene vector (Gate 3)

Architecture review Gate 3 ([spec](specs/2026-12-02-sl-architecture-review-design.md)): does the Cellosaurus text of a
line make the SL ranking better in held-out lines when it changes the gene vector $u_g$ as a function of that gene's
own knowledge, with the basal state $h_g(c)$ unchanged? And why does the stage-one gain of the text (§5) not reach SL?

- **Why each form reads the gene.** With the Hadamard fusion, a change of $u_g$ that is the same for every gene repeats
  a finished run: $((1 + \gamma(e)) \odot u_g + \beta(e)) \odot h = u_g \odot ((1 + \gamma(e)) \odot h) + \beta(e) \odot h$,
  the FiLM merge on the basal state plus a shift that the linear head reads as the FiLM merge on the pair head (§5–§6:
  no gain on test). Thus FiLM and an added token on $u_g$ are not arms.
- **Model** (`model.knowledge_context`: `table`, `components`, `form`, `joint`, `weight_decay`;
  `src/model/sl_embedding.py`, `KNOWLEDGE_FORMS`). $e(c) = T(x(c))$ is the context token ($x$: the text as 64 principal
  components and a presence flag; $T$: an MLP, hidden 256). $p_{gs} = P_s(k_{gs})$ are the gene's three knowledge
  tokens, the terms of $u_g$. $u_g(c) = u_g + \Delta_g(c)$ and $V(g, c) = u_g(c) \odot h_g(c)$; the cells' weights
  keep the query on $u_g$. Each form ends in a zero layer, so the untrained model is the default. A line without text
  and a gene without a vector have $\Delta = 0$.

  | `form` | $\Delta_g(c)$, or the score term | Trains on |
  | --- | --- | --- |
  | `adapter` | $A([u_g ; e]) - A([u_g ; 0])$, $A$ the conditional adapter of §9 (bottleneck 16) | 928 lines, then 80 |
  | `bilinear` | $W_o((P_u u_g) \odot (P_e e))$, rank 64 | 928 lines, then 80 |
  | `attention` | $O(\cdot)$ of the change of the context token that the gene's tokens cause (its change minus its change when it reads itself alone) in one pre-norm block (4 heads, PIE's block form) in which it reads $[e ; p_{g,\text{text}} ; p_{g,\text{protein}} ; p_{g,\text{network}}]$, a type embedding for each | 928 lines, then 80 |
  | `pair_attention` | $s = w \cdot [V_A + V_B ; V_A \odot V_B ; \text{flag}] + w_k \cdot{}$ (the change of the context token that the tokens of A and of B cause in the same block; no role embedding, so (A, B) equals (B, A)); $T$ is linear | 80 lines (a part of the pair head) |

- **Schedule.** *After the backbone* (`joint: false`, every per-gene form): stage one has two parts. Part one is the
  default's stage one (the form is frozen at zero). In part two the backbone is frozen and $T$ and the form train on
  the same GeneEffect loss with the same early stop and the weight decay `weight_decay`; its epoch 0 is the best epoch
  of part one. Stage two is the default's, but the knowledge context keeps its `weight_decay` when the whole model
  trains. Thus the text cannot take the place of the basal read in stage one, and the
  fall of the loss in part two is the part of the text that the basal read does not hold. *Joint* (`joint: true`): the
  form trains from the first step of stage one, as every context-input run of §5 did.
- **Controls** (each run, no refit): `scores/embedding_no_context.parquet`, the score with the context token removed
  ($\Delta = 0$, no pair term); the stage-one table with and without the token (`stage_one_no_context`); the loss of
  part two by epoch (`knowledge_history`, Table 6 of `results.md`). One trained control: the pair-level form with a
  constant token in place of the text (`table: null`).
- **Runs** (seed 0; harness `configs/sl/benchmark_knowledge.yaml`, reference `head_linear_seed0_fusion`):
  `knowledge_adapter` and `knowledge_bilinear` (run ids `<config>_seed0_knowledge`, code `961e48f`); the five arms that
  read the block, `knowledge_attention`, `knowledge_attention_joint` (the contrast for the schedule),
  `knowledge_attention_full_text` (the 4,096 scaled values, weight decay 0.1), `knowledge_pair_attention` and
  `knowledge_pair_attention_no_text` (run ids `<config>_seed0_review`, code `e52450e` and `f0f684f`, the block and the
  weight decay of §12). Then seeds 1 and 2 of `knowledge_attention` and `knowledge_adapter`, and the three seeds
  against the default's (`configs/sl/late_fusion_knowledge.yaml`, run `late_fusion_knowledge_seeds012_review`). H20
  ports 30757 and 30838, 2026-12-04.
- **How the result is read.** No arm above the default and each score equal to its control without the token: the
  text holds no SL information that the basal expression lacks. After the backbone above joint: the text displaced
  the basal read in the earlier runs. The pair-level form above its trained control and no per-gene form above the
  default: the text acts on the pair. An arm above the default on validation runs at seeds 1 and 2, and with the
  lineage one-hot in place of the text, before the base changes (§3).
- **Result, seed 0** (harness run `benchmark_knowledge_seed0_review`, [record](../results/sl_knowledge_seed0/summary.html);
  mean of the four metrics; differences with a 95% line bootstrap interval; "no token" is the score of the same
  weights with the context token removed, no training):

  | Model | Val (17) | Test (16) | Test-5 | Arm − default, val | Arm − default, test | Arm − no token, test |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | 0.533 | **0.543** | **0.517** | | | |
  | Text, conditional adapter | 0.538 | 0.538 | 0.504 | +0.006 [−0.006, +0.017] | −0.004 [−0.019, +0.011] | +0.014 [+0.001, +0.026] |
  | Text, low-rank bilinear | 0.535 | 0.529 | 0.494 | +0.003 [−0.006, +0.013] | −0.014 [−0.030, +0.004] | +0.014 [+0.003, +0.026] |
  | Text, attention over the gene's knowledge tokens | 0.524 | 0.529 | 0.489 | −0.009 [−0.023, +0.007] | −0.013 [−0.027, −0.002] | +0.044 [+0.024, +0.064] |
  | The same, trained jointly | 0.527 | 0.539 | 0.503 | −0.006 [−0.025, +0.013] | −0.004 [−0.021, +0.015] | +0.173 [+0.113, +0.231] |
  | The same, text as 4,096 values | **0.539** | 0.540 | 0.502 | +0.006 [−0.005, +0.019] | −0.002 [−0.016, +0.015] | +0.036 [+0.019, +0.054] |
  | Text, attention over the tokens of the pair | 0.494 | 0.465 | 0.470 | −0.039 [−0.064, −0.015] | −0.078 [−0.124, −0.033] | +0.172 [+0.080, +0.262] |
  | Constant token, attention over the tokens of the pair | 0.519 | 0.524 | 0.492 | −0.014 [−0.036, +0.007] | −0.019 [−0.036, −0.002] | +0.133 [+0.054, +0.212] |

  Between arms (val / test): attention after the backbone minus joint −0.003 [−0.020, +0.014] / −0.010 [−0.024, +0.006];
  4,096 values minus 64 components +0.015 [+0.002, +0.027] / +0.011 [−0.006, +0.030]; pair-level attention with the
  text minus its control with a constant token −0.025 [−0.048, −0.003] / −0.059 [−0.110, −0.012]. The same weights
  without the token minus the default, test: −0.019 (adapter) to −0.177 (joint attention).
- **Result, three seeds** (arm minus the default, paired by line; val / test / test-5): conditional adapter
  +0.004 [−0.002, +0.012] / +0.001 [−0.005, +0.007] / −0.007 [−0.019, +0.002]; attention −0.003 [−0.011, +0.005] /
  −0.001 [−0.005, +0.004] / −0.004 [−0.013, +0.004]. With the mean of two seeds' scores on each side: adapter
  +0.009 [+0.003, +0.016] / +0.002 [−0.005, +0.009] / −0.001 [−0.013, +0.012]; attention +0.002 [−0.005, +0.008] /
  −0.002 [−0.008, +0.003] / −0.003 [−0.008, +0.004]. One-run means of the four: default 0.533 / 0.532 / 0.511,
  adapter 0.537 / 0.533 / 0.503, attention 0.530 / 0.531 / 0.507.
- **Stage one behind the SL models** (GeneEffect loss on the SL training lines, lower is better): part one ends at
  0.2073 for every arm trained after the backbone (the default's stage one); in part two the text lowers it to 0.1967
  (4,096 values) to 0.1994 (adapter); the joint arm reaches 0.1874.
- **Reading.** (1) No text arm is above the default: on the 16 test lines every difference is zero or below at seed
  0, and over three seeds the adapter and the attention arm are equal to the default. The adapter's validation gain
  at the mean of two seeds does not reach test. (2) The trained model uses the text: each arm is above its own
  weights without the token, and those weights are below the default. In stage two the model moves a part of its
  ranking to the text and the sum is the default's score. (3) The text holds GeneEffect information that the trained
  backbone lacks (part two), and it does not reach SL. (4) The schedule is not the cause: training after the backbone
  is equal to joint training. (5) The text in the pair head lowers the held-out ranking: the term is below the
  default and below its trained control with a constant token on validation and on the 16 test lines; the control
  is near the default (below it on test by 0.019). The cause is not shown: the training recall with the text (0.791)
  is below the control's (0.928). (6) The 4,096 values are above the 64 components on validation (+0.015) and not
  on test (one seed, inside the seed effect), and no form is above the conditional adapter.
- **Not run:** the lineage one-hot in place of the text (it has a use only for an arm with a gain). **Open:** the
  base of the next gate is the user's decision; by these results it is the default.

## 12. Training and evaluation review (2026-12-04)

A code review of the model and the trainer (`src/model/sl_embedding.py`, `src/experiments/sl/embedding.py`, the code
of §9 to §11) gave five findings. Each was checked against the code and against the histories of the finished runs
(H20 `outputs/sl/embedding/<run>/metrics.json`). The review found the preparation, the split, the handoff between the
two stages, the (A, B) symmetry, the anchor rows and the `no_cells` and `no_context` controls correct.

| Finding | Verdict | What the runs show | Change |
| --- | --- | --- | --- |
| 1. The pair-level text term (§11) falls because its parameters train on the 80 lines alone and its block passes the text through the feed-forward | True in part | The schedule is §11's design. The block's change did hold a function of the text alone, but one constant in a line cannot change a ranking in the line. The trained control has the same block, schedule and learning rate, and its pair head depends on the term as much (validation mean of the four without the term: 0.403; with the text: 0.361), and it is equal to the default. The training recall with the text (0.862) is not above the control's (0.921). Thus the schedule is not the cause; the runs below test the function of the text alone and the number of components | `ContextRead` gives only what the tokens cause (it raises the term, below); one arm with 8 components of the text |
| 2. Four fusions of §9 start wrong | The facts are true; it is the design of §9 | `film`, `adaln_zero` and `adapter` start at $V = u$: the stage-one loss at epoch 0 is 3.85 to 4.05 against 1.02, and the frozen phase has a validation normalized AUPRC of 0.108 to 0.131 against 0.147 (basal mean token alone). After stage two: 0.295 to 0.301 against 0.312; on Tx1 alone the adapter (0.299) is above the product (0.266). `concat_mlp` and `adapter` give the basal map no gradient at the first step (the adapter's gene path has one); each learns from the second step | The model's docstring said $z = 0$ for every fusion: corrected. No code change |
| 3. Stage one has loss spikes and stops at epoch 1, for the lack of an RMSNorm on the basal mean token's input and of a gradient limit | The spikes are true; the cause is not shown | Default, seeds 0, 1, 2: training loss in epoch 2 of 2.01, 1.97, 1.43; best epoch 1, 1, 5. A run that reads no basal mean token has a spike also (Tx1 alone, seed 1: 0.58 in epoch 4, best epoch 1). The seed with the longest stage one has the lowest validation normalized AUPRC (0.278; 0.298 and 0.305), so a longer stage one is not shown to raise SL | `stage_one.clip_norm`, `stage_two.clip_norm`, `model.input_norm`; off in every finished config; two arms |
| 4a. Stage two drops the weight decay of the knowledge context | True; §11 gave it to part two of stage one only | It changes one arm (the 4,096 values: 0.1 against the stage's 0.01) | The knowledge context keeps its weight decay when the whole model trains |
| 4b. One subgroup gives the linear head 64 columns that are always 0 | True; no effect on an output at fixed weights | A weight on a zero input changes no output. The fan-in of the head is 129 in place of 65, so the active weights start smaller; the two arms of §8 share it, a comparison with the default's head holds it | None: a narrower head would refuse the finished checkpoints |
| 5a. The `mean_input` control keeps the constant token of the control without a text | Not a defect | The token is the same in every line: it is not an input of the line, and the control replaces the inputs of the line | None |
| 5b. The scoring functions do not set the evaluation mode | True, without effect today (the model has no dropout layer) | | `scoring`: no gradient and evaluation mode in each scoring function |

- **Options** (`configs/sl/head_linear.yaml` has each off; the default model and its checkpoints do not change):
  `stage_one.clip_norm` and `stage_two.clip_norm`, the largest gradient norm of a step (the line term reads stage
  two's); `model.input_norm`, an RMSNorm before the basal mean token map and before the context token map (on the
  values, not the presence flag).
- **Runs** (`--tag review`, code `e52450e`, H20 ports 30757 and 30838, 2026-12-04; nine runs, none failed): `review_clip`
  (limit 1 in the two stages) and `review_clip_input_norm` (the limit and the input norm) at seeds 0 to 2, against the
  default's three seeds (`configs/sl/late_fusion_review.yaml`, run `late_fusion_review_seeds012`, H20
  `outputs/sl/late_fusion/`); `knowledge_pair_attention`, `knowledge_attention` and `review_pair_attention_8pc` at
  seed 0 with the changed block.
- **Result, the two training options** (three seeds; mean of the four metrics, val / test / test-5; arm minus the
  default paired by line, 95% line bootstrap interval):

  | Model | Val (17) | Test (16) | Test-5 | Stage one: best epoch, by seed | Stage-one loss | Largest training loss of an epoch |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | **0.533** | **0.532** | **0.511** | 1, 1, 5 | 0.200 to 0.207 | 1.43 to 2.01 |
  | Gradient norm limit | 0.531 | 0.519 | 0.490 | 15, 8, 10 | 0.179 to 0.183 | 0.30 |
  | Gradient norm limit and input norm | 0.529 | 0.521 | 0.504 | 13, 10, 9 | 0.175 to 0.177 | 0.30 |

  Limit minus the default: −0.002 [−0.013, +0.009] / −0.014 [−0.028, −0.001] / −0.020 [−0.035, −0.008]. Limit and input
  norm minus the default: −0.004 [−0.015, +0.005] / −0.011 [−0.020, −0.003] / −0.007 [−0.021, +0.007]. With the mean
  of two seeds' scores on each side: −0.006 [−0.018, +0.006] / −0.018 [−0.033, −0.004] / −0.025 [−0.036, −0.013] and
  −0.008 [−0.019, +0.004] / −0.016 [−0.025, −0.007] / −0.017 [−0.035, −0.002].
- **Result, the pair-level term with the changed block** (seed 0; mean of the four metrics; the rows of §11 and one
  more arm):

  | Model | Val (17) | Test (16) | Test-5 |
  | --- | ---: | ---: | ---: |
  | Default | 0.533 | 0.543 | 0.517 |
  | Constant token, pair-level term (the trained control) | 0.519 | 0.524 | 0.492 |
  | Text, pair-level term | 0.494 | 0.465 | 0.470 |
  | Text as 8 components, pair-level term | 0.493 | 0.458 | 0.438 |

  With the block before this review (code `961e48f`, runs `knowledge_pair_attention*_seed0_knowledge`) the text arm
  had 0.447 / 0.399 / 0.367 and its control 0.527 / 0.527 / 0.477.
- **Reading.** (1) The gradient norm limit removes the spikes: stage one trains 11 to 18 epochs and its loss is lower.
  The SL score is not higher on validation and is lower on the 16 test lines, for the two arms. The two arms limit
  the two stages together; the arm with the limit in stage one alone (below) has the same stage one and a lower
  score too. A longer stage one with a lower loss does not give a better SL model. The options stay off and the
  default does not change. (2) The changed block raises the
  pair-level text term by 0.05 on validation and 0.07 on test, and it does not raise its control. A constant of each
  line cannot change a ranking when the model scores, but it changes the gradients of the training: the review was
  right on this point. The change of the block also changes the trained function, so the gain is evidence for the
  block, not for one cause. (3) The pair-level text term stays below its matched control (§11: −0.025 [−0.048,
  −0.003] validation, −0.059 [−0.110, −0.012] test). 8 components give the same score as 64, but 8 continuous
  values can still name 80 lines, so this does not reject the text as a name of each training line. (4) The new
  code leaves the default as it was: the stage one of the runs with the default's training is equal to the
  default's, epoch for epoch. *Limit:* the pair-level rows are one seed.
- **Not done:** a fusion of the form $u \odot h$ plus a residual that starts at zero (finding 2). It is a new arm of
  §9, whose gate is closed by the user's decision; the final scores of the three fusions that start at $V = u$ are
  not below the product's by more than the seed noise.

### Second review (2026-12-04)

A second review of the same code and of the verdicts above. Each finding was checked against the code; the first was
also checked on the H20 (175 finished runs of the SL model: no score table and no training history holds a value
that is not finite, so no finished result changes).

| Finding | Verdict | Change |
| --- | --- | --- |
| A score that is not finite is left out by the metrics (their rule for a baseline that does not cover a row), so a NaN in one validation line selects the epoch on the other lines | True | The model's scoring refuses such a score and names the line (`finite_scores`); a training loss that is not finite stops before the optimizer step (`finite_loss`). The harness keeps its rule for the baselines |
| `clip_norm` accepts `true`, a string and infinity; a clipped gradient with an infinite entry, or with a norm that overflows, is 0 or NaN | True | A finite number above 0 only; a gradient norm that is not finite is an error |
| The `no_cells` control gives a line that reads its cells alone (`mean_token_dropout: 1`) its basal mean token | True; the default is not such a line, so `head_linear` minus `no_cells` (§7) holds | The control keeps the line's mean-token decision and draws no random number. `pooled_cells` pools before the cell token map: named a control of the pooled input |
| One generator feeds every part of the training, so the draws of stage two change with the number of epochs of stage one | True; it is a part of the seed effect of §10 in every comparison of arms with a different stage one | One generator for each part (stage one keeps the seed's own generator). The reference of a study is the default trained again at the code of the study |
| The covariates of the soft subgroups are regressed out with a QR that removes two directions also when they have no rank; the context components are scaled to an SD of 1 also when a direction has no variance | True in the code; the effect on the lines of §8 was not measured | `without_covariates` uses the numerical rank; components without variance are refused |
| The default's expression genes are those that every held-out line measures, and late fusion scales the scores in each held-out line | True, and declared in the config: the panel reads which genes a held-out line measures, no value and no label; `space_measured_share` gives a panel from the training lines. The scaling of §10 uses a held-out line's own scores without a label: an analysis of finished runs, an exception to the scaling rule of §3 | A line with one score for every row scales to 0, not NaN. No change of the panel |
| The configs of earlier commits lack the three new keys; the weights of an attention arm from before this review load into the changed block and score in another way | True | Recorded here: use an earlier attention run by its stored scores or at its commit (`961e48f`); §11 holds only runs with the changed block |
| `scoring` sets the mode of the whole model again, not of each module | True, without effect today | The mode of each module is set again |

- **Runs after the second review** (`--tag review2`, code `4193a30`, one generator for each part of the training; six
  runs, none failed): `head_linear` and `review_clip_stage_one` (the limit of 1 in stage one alone) at seeds 0 to 2;
  `configs/sl/late_fusion_review_stage_one.yaml`, run `late_fusion_review_stage_one_seeds012`.

  | Model (three seeds, mean of the four metrics) | Val (17) | Test (16) | Test-5 | Stage one: best epoch, by seed | Agreement of two seeds, val / test |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Default, trained again at this code | **0.536** | **0.533** | **0.512** | 1, 1, 5 | 0.704 / 0.742 |
  | Gradient norm limit in stage one alone | 0.530 | 0.522 | 0.494 | 15, 8, 10 | 0.798 / 0.809 |

  Limit in stage one minus the default: −0.006 [−0.017, +0.004] / −0.011 [−0.030, +0.005] / −0.018 [−0.021, −0.016];
  with the mean of two seeds' scores on each side: −0.009 [−0.021, +0.002] / −0.015 [−0.036, +0.002] / −0.017
  [−0.021, −0.012].
- **Reading.** (1) The default at the new code is equal to the default of §9 to §11 (0.533 / 0.532 / 0.511): the
  generator of each part does not move the reference. (2) The limit in stage one alone gives the stage one of the
  two-stage arm (the same epochs and losses) and a score that is not above the default: lower by 0.011 on the 16
  test lines with an interval that holds zero, and lower on the 5 test lines without measured GeneEffect. Thus the
  lower SL of the arms above is not an effect of the limit in stage two alone. (3) Two seeds of the arm with the
  limit agree more (0.80 against 0.70) and score lower: the spikes are not the cause of the seed effect on the score.

## 13. Native basal routing with a paired alignment (2026-12-04)

Design: [spec](specs/2026-12-02-sl-architecture-review-design.md), section "Native basal routing with a paired
alignment" (the user's approval of 2026-12-04). Each line reads its measured basal input and no made input: a line
with cells reads the mean Tx1-3B cell embedding (no bridged pseudo-bulk $t_0$), a bulk-only line reads its bulk RNA
$t_0$ (no pseudo-cells). Does this model rank SL in held-out lines (all with cells) better than the default and than
Tx1 alone with pseudo-cells (§9)? Does a loss that aligns the two reads move what the bulk-only lines teach to the
lines with cells?

- **Lines** (run records of §9): stage one has 928 fit lines, 366 with cells and 562 bulk-only; stage two has 44
  training lines with cells and 37 bulk-only. 341 fit lines have cells and bulk RNA (`counts.alignment_lines` of a
  run; the 87 of §9's records are those of a check sample in the pseudo-cell cache); 39 SL training lines have
  both; 27 bulk-only SL training lines have GeneEffect.
- **Model** (`cells.mean_token_dropout: 1.0`, one subgroup, no `bulk_cell_embeddings`; `model.mean_token_fusion`;
  `model.input_norm: true`). $D = V - u$ is the part of $V$ that the line gives; $u_g$, $z$ and $w$ are shared.

  ```text
  line with cells   h_sc = T_cell(mean Tx1 embedding)     D_sc(g,c) = A([u_g ; h_sc])          conditional adapter (§9)
  bulk-only line    h_b  = T_mean(RMSNorm(bulk RNA))      D_b(g,c)  = γ(h_b) ⊙ u_g + β(h_b)    FiLM (§9)
  each line         V = u_g + D     z = Σ_k V_k     s = w · [V_A + V_B ; V_A ⊙ V_B ; flag]
  ```

  The two fusions start at $V = u$. Trained parameters of a read: cells 667,984 ($T_\text{cell}$ 666,400, adapter
  1,584); bulk RNA 1,686,939 (RMSNorm 6,523, $T_\text{mean}$ 1,678,368, FiLM 2,048).
- **Alignment loss** (`alignment: {weight}`; `dependency_loss` in `src.experiments.sl.embedding`). With `alignment`
  the expression row of a line with cells and bulk RNA is that bulk RNA (the line never reads the row as its own
  input), scaled as every row on the fit lines with bulk RNA. In a step with the gene block $G$ and the fit lines $P$
  of the line block that have the two inputs:

  ```text
  L = L_GeneEffect (each line by its own read) + λ · mean over g in G, c in P of ‖ D_b(sg(u_g), bulk RNA of c) − sg(D_sc(g, c)) ‖²
  ```

  `sg` stops the gradient: the read that scores the held-out lines sets the coordinates and the loss trains the bulk
  read alone, so it cannot lower itself by $D \to 0$ on the two reads. $V_{sc} - V_b = D_{sc} - D_b$, so this is the
  squared error of $V$. The bulk read of such a line has no GeneEffect term: the control differs by $\lambda$ alone.
  $\lambda = 1$, one value, no sweep. The term stays when the whole model trains in stage two; in the second part of
  stage one of the text arm it has no gradient (the bulk read is frozen there). No gradient norm limit (§12).
- **Arms** (each is the arm before with one change; 80 training lines, linear head):

  | Config | Change |
  | --- | --- |
  | `native_routing_shared_adapter` | `fusion_cell_mean_adapter` without the pseudo-cells, with the input norm: one adapter for the two reads, no loss |
  | `native_routing_no_alignment` | FiLM for the bulk read |
  | `native_routing` | the alignment loss, $\lambda = 1$ |
  | `native_routing_text` | the knowledge context of `knowledge_adapter` (§11); its 64 text components pass the input norm, which §11's arm did not have |

- **Telemetry** (`alignment_telemetry`, on 2,048 genes; `metrics.json` keys `alignment`, `stage_one_by_input` and the
  rows of `stage_one_history`; Tables 7 and 8 of `results.md`; no selection reads it). On the fit lines with the two
  inputs and on the SL training lines with both (never in the loss), with the mean over the lines removed from each
  read: the cosine of the two $D$ of one line and of two different lines, the share of lines whose own bulk read is
  the nearest, the correlation of the two reads' $z$. The stage-one table for the SL training lines with cells and
  for the bulk-only ones; the GeneEffect loss of the bulk-only SL training lines by epoch.
- **Runs** (run ids `<config>_seed<N>_routing`, seeds 0 to 2): the four arms, and at the same code `head_linear` and
  `fusion_cell_mean_adapter`; 18 runs. Report: `configs/sl/late_fusion_native_routing.yaml` (three-seed means, each arm
  minus the default by line). The text reference is §11's stored mean (0.537 / 0.533 / 0.503, code `961e48f`).
- **Result, first run** (no `model.state_norm`; code `45f3d03`, H20 ports 30757 and 30838, 18 runs, none failed;
  report run `late_fusion_native_routing_seeds012`; [record](../results/sl_native_routing_seed0/summary.html)). Mean
  of three seeds; mean of the four metrics, then each arm minus the default by line (95% line bootstrap interval):

  | Model | Val (17) | Test (16) | Test-5 | Arm − default, test | Arm − default, test-5 |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Default, trained again at this code | **0.536** | **0.533** | **0.512** | | |
  | Tx1 alone, pseudo-cells for the bulk-only lines (§9) | 0.532 | 0.529 | 0.489 | −0.004 [−0.019, +0.010] | −0.023 [−0.041, −0.004] |
  | Native routing, one adapter for the two reads | 0.534 | **0.533** | 0.482 | −0.000 [−0.015, +0.014] | −0.030 [−0.055, −0.002] |
  | Native routing, a fusion for each read | 0.529 | 0.528 | 0.483 | −0.005 [−0.018, +0.007] | −0.029 [−0.044, −0.012] |
  | Native routing with the alignment loss | 0.533 | 0.527 | 0.488 | −0.006 [−0.017, +0.004] | −0.024 [−0.036, −0.013] |
  | Native routing with the alignment loss and the text | 0.531 | 0.526 | 0.484 | −0.007 [−0.020, +0.004] | −0.029 [−0.042, −0.016] |

  Every metric on the 16 test lines, then on the 5 (normalized AUPRC / AUROC / recall @ 10% / NDCG @ 10%): default
  0.314 / 0.804 / 0.531 / 0.484 and 0.302 / 0.808 / 0.481 / 0.458; Tx1 alone 0.318 / 0.795 / 0.522 / 0.480 and 0.287 /
  0.787 / 0.457 / 0.427; one adapter 0.321 / 0.794 / 0.532 / 0.485 and 0.282 / 0.779 / 0.451 / 0.417; a fusion for
  each read 0.323 / 0.795 / 0.516 / 0.478 and 0.290 / 0.785 / 0.440 / 0.418; alignment 0.324 / 0.790 / 0.515 / 0.479
  and 0.296 / 0.783 / 0.448 / 0.427; alignment and text 0.318 / 0.789 / 0.520 / 0.478 and 0.286 / 0.778 / 0.447 /
  0.423.
- **The defect the first run showed: a fusion that gives a line nothing.** In 6 of the 9 routing runs without the
  text, the conditional adapter gives most lines one constant in the read of the cells (a fusion for each read:
  seeds 1 and 2; alignment: seeds 0 and 2) or in the bulk read (one adapter: seeds 0 and 2): 200 to 336 of the 341
  fit lines with the two inputs have no part of the line in $V$ (`host/checks_first_run.jsonl`). Cause, measured on
  the checkpoints: the basal state has a norm of 110 to 280 (4 in a run without the defect); its term in each of the
  16 hidden units is far below zero (median −16 to −47; the gene's term is within ±3), GELU gives exactly 0, and the
  adapter's output is its bias. A unit at zero has no gradient, so the state does not come back. At the score level,
  5 to 14 of the 16 test lines have the same score on another line's input in the four runs whose read of the
  cells has the defect. The gradient norm limit in stage one
  does not prevent it (10 runs of the four arms with `stage_one.clip_norm: 1.0`, stopped by the user's decision: 284
  and 177 of 341 lines in two of them). The alignment loss was thus not tested by the first run: in two of three
  seeds its target was a constant. No selection saw the defect: the mean of the four metrics of the alignment arm
  at its seed with 14 equal test lines is 0.527.
- **Fix** (the user's decision of 2026-12-04): `model.state_norm`, an RMSNorm on the basal state before the fusion,
  with `eps = 1`: $N(h) = g \odot h / \sqrt{\text{mean}(h^2) + 1}$. It is $h$ near zero, so the zero start of the
  token maps holds (an RMSNorm with a small `eps` has a slope near 2,900 at $h = 0$), and its RMS is at most the gain.
  On in the four routing arms; off in every other config. A run now records if its score reads the line
  (`metrics.json` key `line_dependence`: the Spearman correlation of a line's score with its score on another line's
  input, and the lines whose two scores are equal) and the share of lines without a line part in each read
  (`cells_constant`, `bulk_constant` of `alignment`).
- **Result with the fix, seed 0, development** (run ids `<config>_seed0_norm`, code `75dbf4e`; mean of the four
  metrics; the default is `head_linear_seed0_routing`):

  | Model (seed 0) | Val (17) | Test (16) | Test-5 | Lines without a line part | Largest training loss of a stage-one epoch | Score against the score on another line's input, test | Cosine of the two reads, own line / another line: fit lines | The same, SL training lines |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | **0.531** | 0.531 | **0.509** | | 2.01 | 0.921 | | |
  | Tx1 alone, pseudo-cells, with the norm | 0.533 | **0.533** | 0.499 | | 0.27 | 0.998 | | |
  | Native routing, one adapter, with the norm | 0.528 | 0.522 | 0.488 | 0 | 0.27 | 0.997 | 0.136 / 0.003 | −0.227 / −0.001 |
  | Native routing, a fusion for each read, with the norm | 0.525 | 0.523 | 0.465 | 0 | 0.28 | 0.971 | −0.013 / 0.000 | 0.006 / 0.000 |
  | Native routing with the alignment loss, with the norm | 0.528 | 0.526 | 0.478 | 0 | 0.28 | 0.991 | 0.764 / 0.000 | 0.074 / −0.000 |
  | The same with the text | 0.529 | 0.529 | 0.479 | 0 | 0.28 | 0.958 | 0.768 / 0.000 | 0.072 / −0.003 |

- **Reading.** (1) Over three seeds no routing arm is above the default on validation or on the 16 test lines. The 5
  test lines without measured GeneEffect are in the tables and decide nothing (§3). (2) The
  first run is not a test of the alignment: the adapter gave most lines a constant (above). (3) With the norm no
  line loses its part, stage one has no loss spike (0.27 to 0.28 against 1.9 to 5.1 in the arms with FiLM) and
  trains 8 to 14 epochs. (4) With the norm the alignment loss does its work on the lines in the loss (cosine 0.764
  for the own line against 0.000 for another line) and not on the SL training lines, which are never in it (0.074):
  the bulk read learned the 341 lines, not the map (the declared limit). (5) At seed 0 no arm with the norm is
  above the default (one seed: development, inside the seed effect). (6) A model that reads Tx1 through the adapter
  gives nearly one ranking for every line: its score in a test line has a rank correlation of 0.97 to 1.00 with its
  score on another line's input, with or without the norm (0.96 with the text); the default has 0.67 to 0.92. The four metrics do not
  show this.
- **Health of the models with the norm** (seed 0, `host/health.jsonl` of the record; probe code not in the repo). No
  GELU unit gives 0 for every input, in any layer of any of the five runs; the adapter has no output at 0 (in the
  first run's alignment arm at seed 0: 33% of its outputs). Every trained module has a gradient, and stage one has no
  loss spike. *Not healthy:* the token maps still give a state with a norm of 70 to 310 before the norm (the default:
  6), so the norm reads its direction alone and the gradient into the two token maps is 15 to 60 times smaller than
  in the default (cell token map 0.004 to 0.014 against 0.22). No further norm layer is indicated; the arm
  `head_linear_state_norm` tests the norm on the default.
- **Can the alignment hold outside the loss? Yes** (the same record): a ridge map from the bulk RNA to the mean Tx1
  cell embedding, fitted on four fifths of the 341 lines, gives on the fifth left out a cosine of 0.51 for the own
  line and 0.00 for another line, and the own line is the nearest of its fold (about 68 lines) for 62% (all genes,
  ridge strength 7,265) to 67% (128 components); 64 components give 0.49 and 65%. The model's bulk read had 0.07.
- **Second fix: the alignment** (code after `75dbf4e`; `alignment: {weight, components}`). (1) *A loss without a
  unit.* The first loss was a squared error of $D$, whose mean square is $10^{-5}$ to $10^{-3}$: against a GeneEffect
  loss of 0.18 it had almost no weight in stage one (cosine 0.02 to 0.06 on its own lines at the end of stage one).
  Now, on the lines of a block in the loss (two or more), with $T = \text{sg}(D_{sc})$ and $B = D_b$, each less its
  mean over those lines: $\lambda \sum \lVert B - T \rVert^2 / (\sum \lVert T \rVert^2 + \sum \lVert \text{sg}(B) \rVert^2)$,
  0 for equal parts and 1 when one read gives the lines nothing. (2) *Bulk RNA as 64 principal components*
  (`bulk_components`, fitted on the fit lines with bulk RNA): the basal mean token map has 25,120 parameters in
  place of 1,678,368. (3) *Lines held out of the loss:* every fifth fit line with the two inputs (68 of 341) is never
  in the loss, and the telemetry reads it (`held`). (4) One more arm, `native_routing_shared_adapter_alignment`: one
  adapter for the two reads with the loss; FiLM cannot give the part of the line that the adapter gives (it is linear
  in the gene vector), one fusion can.
- **Result of the second fix, seed 0, development** (run ids `<config>_seed0_align`, code `8b207cd`; mean of the four
  metrics; cosine of the two reads of one line, with that of two different lines in brackets; 273 fit lines in the
  loss, 68 held out of it, 39 SL training lines never in it; the default row is `head_linear_seed0_routing`):

  | Model (seed 0) | Val (17) | Test (16) | Test-5 | Cosine, lines in the loss | Cosine, fit lines held out | Cosine, SL training lines | Score against the score on another line's input, test |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | 0.531 | 0.531 | 0.509 | | | | 0.921 |
  | Default with the state norm | 0.519 | 0.513 | 0.474 | | | | 0.912 |
  | Native routing, one adapter | **0.536** | **0.537** | 0.503 | 0.144 (0.000) | 0.110 (0.007) | 0.137 (−0.004) | 0.999 |
  | Native routing, one adapter, alignment loss | 0.517 | 0.525 | 0.490 | 0.701 (0.023) | **0.332** (0.015) | **0.346** (−0.006) | 0.999 |
  | Native routing, a fusion for each read | 0.520 | 0.524 | 0.479 | 0.033 (0.000) | 0.052 (−0.001) | −0.025 (0.003) | 0.990 |
  | Native routing, a fusion for each read, alignment loss | 0.534 | 0.528 | 0.472 | 0.924 (0.001) | 0.248 (−0.004) | 0.190 (−0.002) | 0.978 |
  | The same with the text | 0.533 | 0.522 | 0.472 | 0.823 (−0.002) | 0.308 (−0.005) | 0.306 (−0.004) | 0.975 |

- **Reading of the second fix.** (1) The alignment now holds on lines outside the loss: a cosine of 0.25 to 0.33 on
  the held-out fit lines and 0.19 to 0.35 on the SL training lines, against 0.07 before (the ridge ceiling at the
  level of the embedding is 0.5); the lines in the loss are still learned more (0.70 to 0.92). (2) SL is not higher
  with it: no arm with the loss is above the default or above its arm without the loss on validation and on the 16
  test lines (one seed, inside the seed effect). One adapter without the loss is equal to the default (0.536 / 0.537
  against 0.531 / 0.531). Thus the alignment is not what limits native routing. (3) The state norm on the default
  raises stage one (per-line residual Spearman 0.210 / 0.169 on validation / test, loss 0.175 against 0.207) and
  lowers SL (0.519 / 0.513 against 0.531 / 0.531): the default stays without it.
- **Inspection of the training** (the user's request of 2026-12-04; scripts and records on the H20,
  `outputs/inspect/`, not in the repo: `code/inspect_train.py` trains a config again with step telemetry to Weights &
  Biases in offline mode and to `steps.parquet`; `code/inspect_nnsight.py` patches activations of a finished model with
  nnsight 0.8.4, installed beside the environment in `/2023533015/.inspect-pkgs`; copies of the summaries in the
  record's `host/inspect/`). The five routing arms at seed 0; each instrumented training gives the scores of its queue
  run to four decimals.
  - *The first step is the largest of stage one.* The untrained model has a loss of 5.6 to 6.8 (the fusions start at
    $V = u$, §9) and its first gradients are 28 to 169 times the median of the stage. There is no warm-up and no
    gradient limit.
  - *The alignment loss gives heavy gradients and does not fall in stage one with FiLM.* 9% to 10% of the steps of
    stage one have a gradient norm over 10 times the median (99th percentile 60 against a median of 0.7 to 1.4);
    without the loss 0.4%. The loss stays at 0.76 to 0.78 through stage one (learning rate $10^{-3}$) and falls to
    0.06 to 0.07 when the whole model trains in stage two (learning rate $10^{-4}$). With one adapter it falls in
    stage one (0.66 to 0.08).
  - *No dead unit, one sparse layer.* The adapter and the basal mean token map have no output at zero. In the hidden
    layer of the cell token map the share of outputs at zero rises from 0.01 to 0.25–0.65 in stage one (above one
    half with one adapter), and this map has the smallest gradient of the model (median 0.001 to 0.009; the gene
    encoder 0.3 to 0.7).
  - *Stage two is steady:* the largest gradient is 4 to 10 times the median and no step has a loss over 3 times its
    running median.
  - *Where the score reads the line* (nnsight; a held-out line's activation at one site replaced by another held-out
    line's; the wrapper gives the model's scores to $6 \times 10^{-6}$). The two lines differ at every site of the Tx1
    path (by 0.5 to 0.9 of the norm at the adapter's output, but 0.08 to 0.18 with one adapter and the loss). The
    patch changes the score by 0.02 to 0.31 of its SD and leaves the ranking (Spearman 0.993 to 1.000): the adapter's
    output has a norm of 0.10 to 0.30 for a gene and the gene vector 2 to 3, so the line is 5% to 10% of $V$. In the
    arm with the text, the text token moves the score more than the Tx1 path (0.45 to 0.60 SD against 0.11 to 0.17;
    Spearman 0.970 to 0.987) and has 6 to 14 times its gradient: that model reads the line through the text.
  - *One adapter with the loss makes the read of the cells less specific.* The loss stops the gradient at the read of
    the cells but trains the adapter that the two reads share (its gradient is 6 times that of the arm without the
    loss), and the lines then differ least at its output. A loss for one adapter must train the basal mean token map
    alone.
- **Decision (the user, 2026-12-04): the route is closed.** No routing arm is above the default over three seeds;
  with the two fixes no arm is above it at seed 0; the alignment is not the limit. A bulk-only line reads Tx1 on
  pseudo-cells again (§9). Not done by the closing: seeds 1 and 2 of the fixed arms, a loss on the state the fusion
  reads, a lower learning rate for the bulk read. Kept: `model.state_norm`, the `line_dependence` record, the
  inspection scripts. The comparison is now of three arms: the default, Tx1 alone, Tx1 alone with the text (§15).
- **Limits, declared.** One seed with the norm. The line enters $D$ through 32 values, so the loss fits 341 points
  from a 6,523-value input. §10: $t_0$ alone and Tx1 alone make the same errors, and each line reads one of them.
- **Open.** The alignment needs a form that holds on lines outside the loss (a smaller bulk map, a part of the paired
  lines held out to stop on, or the loss on $h$ with one fusion). Seeds 1 and 2 of the arms with the norm are not run
  (the user's decision: one seed first).

## 14. Weight averaging in stage two (2026-12-04)

The user's question of 2026-12-04: the seed is the largest source of error that §10 measured (two seeds of one run
agree at 0.67 to 0.74 in a line; a two-seed mean of scores is +0.010 to +0.015 above one run). Can one run come
nearer to that mean when it keeps an average of its weights and not the weights of one epoch?

- **Option** (`stage_two.ema_decay`, `null` in every other config; `fit_epochs` in `src.experiments.sl.embedding`):
  each phase of stage two keeps an exponential moving average of the weights it trains, over its steps, at the rate
  `min(decay, (1 + t) / (10 + t))`. The validation normalized AUPRC of an epoch is that of the averaged weights, the
  epoch kept holds them, and the training goes on from the weights of the last step. Stage one does not change.
- **What it can change.** The noise of the steps of stage two and the choice of one epoch on 17 validation lines.
  Not the sampling of the 16 test lines, and not the part of the seed effect that comes from stage one or from the
  start weights.
- **Runs** (run ids `<config>_seed<N>_ema`, seeds 0 to 2): `ema_stage_two` (decay 0.999, about 5 epochs of 200 steps)
  and `head_linear` at the same code; report `configs/sl/late_fusion_ema.yaml` (the three-seed means, the arm minus
  the default by line, the agreement of two seeds).
- **Result** (code `c4ccaf1`; the runs of seeds 0 and 1 finished, seed 2 was stopped by the user's decision of
  2026-12-04, so this is two seeds and development only; mean of the four metrics, val / test / test-5):

  | Model | Seed 0 | Seed 1 | Mean of the two seeds | Agreement of the two seeds, val / test |
  | --- | ---: | ---: | ---: | ---: |
  | Default | 0.531 / 0.531 / 0.509 | 0.547 / 0.540 / 0.515 | 0.539 / 0.536 / 0.512 | 0.723 / 0.751 |
  | Default with averaged stage-two weights | 0.536 / 0.533 / 0.518 | 0.549 / 0.537 / 0.510 | 0.542 / 0.535 / 0.514 | 0.705 / 0.743 |

- **Reading.** The average of the stage-two weights does not move the score (+0.003 / −0.001 / +0.002) and does not
  raise the agreement of two seeds (0.705 / 0.743 against 0.723 / 0.751). Stage one of the two arms is the same run
  for a seed, so the seed effect is not the noise of the steps of stage two or the choice of its epoch: it comes
  from stage one and the start weights. The option stays off. *Limit:* two seeds, one decay.

## 15. Tx1 alone: what the training logs show (2026-12-04)

Three arms are compared from here: the default, Tx1 alone (`fusion_cell_mean_adapter`, §9: no bulk RNA expression as
an input; a bulk-only line reads Tx1 on pseudo-cells) and Tx1 alone with the Cellosaurus text (the knowledge context
of §11 on it; no run yet). The fixing design is in the [spec](specs/2026-12-02-sl-architecture-review-design.md),
section "Tx1 alone — diagnosis and fixing design" (proposed, not approved). The measures behind it (H20
`outputs/inspect/`, record `results/sl_native_routing_seed0/host/inspect/`; the instrumented trainings give the scores
of the queue runs):

| Measure | Default | Tx1 alone |
| --- | ---: | ---: |
| Mean of the four metrics, three seeds, val / 16 test lines | 0.536 / 0.533 | 0.532 / 0.529 |
| The same on the fit lines' mean input | 0.445 / 0.436 | 0.531 / 0.528 |
| The same on another line's input | 0.520 / 0.503 | 0.530 / 0.526 |
| Another line's input minus the own input | −0.015 [−0.025, −0.005] / −0.031 [−0.052, −0.013] | −0.002 / −0.003 |
| Stage one, per-line residual Spearman, val / test (seed 0) | −0.023 / 0.010 | −0.025 / 0.052 |

- **Tx1 alone does not read the line for SL:** its score on the mean input and on another line's input is its own
  score. The default reads the line (−0.031 on the 16 test lines with another line's input).
- **The input holds more than the model learns.** A ridge from the mean Tx1 cell embedding to the line part of
  GeneEffect has a per-line residual Spearman of 0.146 (5 folds of the 928 fit lines; 0.136 on the 47 SL training
  lines); from the expression row 0.158 (0.165). The model's Tx1 path has 0.02 to 0.07. The embedding as 32 to 128
  principal components, read by least squares: 0.122 to 0.128 (0.119 on the SL training lines at 64 components).
- **The cell token map trains badly, without a dead unit.** 666,400 weights for 928 lines at a weight decay of 0.01;
  a median gradient of 0.017 to 0.023 against 0.47 to 0.50 for the gene encoder; the training loss falls for 7 epochs
  (0.268 to 0.167) and the stop loss is lowest at epoch 3 to 4.
- **The state norm is not needed in this arm:** without it the state has a norm of 2 to 4 and 7% of the cell map's
  hidden outputs are at zero; with it 9 to 17 and 45%; SL is equal (0.533 / 0.533 against 0.534 / 0.531, seed 0).
- **nnsight** (16 test lines): another line's activation on the Tx1 path moves the score by 0.17 to 0.26 of its SD and
  leaves the ranking (Spearman 0.996 to 0.999); the adapter's output has a norm of 0.15 to 0.19 for a gene, the gene
  vector 2 to 3.
- **Which fusion reads the line on the Tx1-alone backbone** (the six finished runs of §9 at seed 0, no new training;
  record `host/inspect/cell_mean_fusions_seed0_line_use.json`; mean of the four metrics, val / 16 test lines):

  | Fusion | Own input | Another line's input minus own | Score against the score on another line's input | Stage one, per-line residual Spearman |
  | --- | ---: | ---: | ---: | ---: |
  | Conditional adapter, `u + A([u ; h])` | **0.537** / **0.524** | +0.000 / −0.002 | 0.998 / 0.998 | −0.029 / 0.058 |
  | AdaLN-Zero, `u + α(h) ⊙ FFN(...)` | 0.508 / 0.513 | +0.000 / +0.002 | 0.994 / 0.995 | −0.028 / 0.002 |
  | FiLM, `(1 + γ(h)) ⊙ u + β(h)` | 0.524 / 0.522 | −0.007 / −0.006 | 0.860 / 0.830 | −0.020 / 0.015 |
  | Low-rank bilinear, `W_o((P_u u) ⊙ (P_h h))` | 0.524 / 0.521 | −0.010 / −0.010 | 0.964 / 0.954 | 0.104 / 0.114 |
  | Hadamard, `u ⊙ h` | 0.513 / 0.513 | −0.013 / −0.013 | 0.866 / 0.823 | 0.098 / 0.071 |
  | Concat and MLP | 0.524 / 0.515 | −0.050 / −0.024 | 0.818 / 0.841 | 0.003 / 0.074 |

  The two fusions that add a term to `u` with a zero start give a score that does not read the line. The four without
  that shortcut read the line, and the line helps their SL (their score on another line's input is lower); the two
  products also learn more of the line part in stage one. No fusion that reads the line is above the adapter (one
  seed; over three seeds the Hadamard product has 0.527 / 0.521 against 0.532 / 0.531).
- **Fix study of Tx1 alone** (the user's decision of 2026-12-04: "apply all fixes you recommend and launch"; seed 0,
  development; run ids `<config>_seed0_tx1`, each trained with the step telemetry of the H20 script
  `outputs/inspect/code/inspect_train.py`). Every arm is `fusion_cell_mean_adapter` with five changes of the basal
  read: the mean cell embedding as 64 principal components scaled on the fit lines (`cells.components`; the cell
  token map is then `RMSNorm → 64 → 256 → GELU → 32`, 24,928 weights in place of 666,400); a cell token map that
  does not end in a zero layer (`model.cell_token_zero_start: false`); the norm on the basal state
  (`model.state_norm`); a weight decay of 0.1 on the basal read, none on a bias or a norm gain
  (`stage_one.basal_weight_decay`; it stays when the whole model trains in stage two); a linear warm-up of 500 steps
  in stage one (`stage_one.warmup_steps`).

  | Config | Fusion of the gene vector with the basal state | Stage one |
  | --- | --- | --- |
  | `tx1_adapter` | conditional adapter, `u + A([u ; h])` (the base form) | joint |
  | `tx1_film` | FiLM, `(1 + γ(h)) ⊙ u + β(h)` | joint |
  | `tx1_bilinear` | low-rank bilinear, `W_o((P_u u) ⊙ (P_h h))` | joint |
  | `tx1_gated` | gated (new), `u + W_up(GELU(W_u u) ⊙ W_h h)`, a zero `W_up`: it keeps `u`, and its term is 0 for a zero state at every state of its weights | joint |
  | `tx1_gated_basal_part` | gated | joint, then the basal read alone on the frozen gene vectors (`stage_one.basal_part`, learning rate $3 \times 10^{-4}$, the same early stop) |
  | `tx1_gated_basal_part_fast` | gated | the same with a learning rate of $10^{-3}$ in that part |
  | `tx1_loading` (added after the six) | loading (new), `u + l_g ⊙ h`: a free weight vector of each gene on the state, zero at the start, as a ridge has a coefficient vector for each gene | joint |

  The gated form needs a state at the start: a zero state and a zero `W_up` give no gradient to either (the config
  refuses it with a zero start). Each run records the mean of the four metrics on the fit lines' mean input and on
  another line's input (`metrics.json` key `sl_controls`). *Checks, on validation:* the per-line residual Spearman of
  stage one on the SL training lines (0.10 or more; now 0.02 to 0.05; the ridge 0.136); the score on another line's
  input below the own score; the mean of the four metrics not below Tx1 alone as it is. The 5 test lines decide
  nothing.
- **Result of the fix study** (seed 0, development; code `fa0bc1b`, the loading arm `16f0686`; H20 port 30757; record
  `results/sl_tx1_fix_seed0/`). Mean of the four metrics. *Line part:* the Spearman correlation, over the genes in a
  line, of the chosen model's GeneEffect with the truth, each less its mean over the lines of the side for each gene
  (an error of the model's gene mean does not count), on the 47 SL training lines with cells / validation / test.

  | Model (seed 0) | Val (17) | Test (16) | Another line's input minus own, val / test | Score against the score on another line's input, test | Line part of GeneEffect |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Default | 0.531 | 0.531 | −0.015 / −0.031 (three seeds) | 0.921 | 0.003 / 0.019 / 0.019 |
  | Tx1 alone as it is (`fusion_cell_mean_adapter`) | 0.534 | 0.531 | −0.002 / −0.003 (three seeds) | 0.997 | 0.013 / 0.018 / 0.034 |
  | Conditional adapter with the five changes | 0.521 | **0.539** | −0.000 / −0.001 | 0.995 | 0.028 / 0.018 / −0.026 |
  | FiLM with the five changes | 0.528 | 0.526 | −0.011 / +0.000 | 0.940 | 0.027 / 0.022 / −0.004 |
  | Low-rank bilinear with the five changes | 0.521 | 0.513 | −0.008 / −0.009 | 0.975 | 0.022 / 0.036 / 0.028 |
  | Gated with the five changes | **0.536** | 0.527 | −0.002 / +0.001 | 0.999 | 0.039 / 0.016 / 0.028 |
  | Gated, then the basal read alone ($3 \times 10^{-4}$ and $10^{-3}$) | 0.536 | 0.527 | −0.002 / +0.001 | 0.999 | 0.039 / 0.016 / 0.028 |
  | Loading with the five changes | 0.531 | 0.533 | −0.001 / +0.002 | 0.999 | 0.038 / 0.041 / 0.060 |
  | *Reference: ridge from the mean Tx1 cell embedding* | | | | | 0.126 / 0.118 / 0.167 |
  | *Reference: ridge from the expression row* | | | | | 0.153 / 0.172 / 0.160 |
  | *Reference: the default with the state norm (§13)* | 0.519 | 0.513 | | 0.912 | 0.116 / 0.184 / 0.128 |

- **Reading of the fix study.** (1) *The changes made the pathway healthy and did not make it learn the line.* The
  cell token map has no hidden output at zero (7% to 65% before), the state the fusion reads stays bounded, no step
  of stage two is over 10 times the median gradient, and the cell map's step is the largest of the backbone
  against its weights ($2 \times 10^{-3}$ of their norm in stage one, the gene encoder $4 \times 10^{-4}$): the
  small gradient norm was not a slow map. The line part of GeneEffect stays at 0.02 to 0.06 in every arm, a quarter
  of the ridge on the same embedding. (2) *The part of stage one for the basal read alone does nothing:* on the
  frozen gene vectors the loss on the SL training lines does not fall (0.1839, then 0.1842 to 0.1848), so the epoch
  kept is the model as it came in and the run is the gated arm again. (3) *A free weight vector of each gene
  overfits at once:* the stop loss of the loading arm is lowest at epoch 1 (0.1897, then 0.193 to 0.202) while the
  training loss falls. The ridge reaches its line part with a strong shrinkage; the model's per-gene weights have a
  weight decay of 0.01. (4) *The three fusions that keep `u` (adapter, gated, loading) stay blind to the line* with
  every change (0.995 to 0.999, no loss on another line's input). FiLM and the bilinear form read the line (−0.008
  to −0.011 on validation) and are not above the others. (5) *SL does not move:* the seven arms have 0.521 to 0.536
  on validation and 0.513 to 0.539 on the 16 test lines, against 0.531 / 0.531 and 0.534 / 0.531 for the default
  and Tx1 alone as it is; the differences are inside the seed effect. (6) The one model of this section that holds
  the line part at the level of the ridge is the default with the state norm, and its SL is lower.
- **Not shown.** Why the default with the state norm learns the line part and no Tx1 arm does (it differs in the
  input, the fusion and the length of stage one); which of the five changes lowered the bilinear form's line part
  (0.082 on validation in §9's run without them, 0.036 with them). One seed.

## 16. Pair head in two parts and the cross-line loss on its line part (Gate 4, 2026-12-04)

The question: does a head that holds the part of the score that is the same in every line apart from the part that
the line gives make the score more specific to the line, and higher, in held-out lines? The design is in the
[spec](specs/2026-12-02-sl-architecture-review-design.md), Gate 4 (approved 2026-12-04). The earlier form of these
three parts (`line_term`: an MLP on a vector of the line, the pair-in-line features in it, a cross-line loss at
weight 0.5; `git show a2bdeca:docs/04-sl-ranking-protocol.md` §19–§21) added +0.001 to +0.013.

- **Head in two parts** (`model.head: decoupled`). With $\phi(x, y) = [x + y ; x \odot y]$ and $\bar V_g$ the
  embedding of gene $g$ on the reference input (the fit lines' mean expression, no cells, no context input: the
  `mean_input` control, the same in every line):

  $$s(A, B, c) = \underbrace{w_p \cdot [\phi(\bar V_A, \bar V_B) ; \text{flag}] + b}_{s_\text{prior}(A, B)}
  + \underbrace{w_d \cdot \big(\phi(V_A(c), V_B(c)) - \phi(\bar V_A, \bar V_B)\big)}_{\Delta s(A, B, c)}$$

  130 weights (the linear head has 66; $w_d$ adds 64). $w_d$ starts as a copy of $w_p$, so the untrained head is the
  linear head and stage one is the default's. $\Delta s$ is zero on the reference input at every state of the
  weights, so the `mean_input` control of a run is $s_\text{prior}$. The difference of the scores of one pair in two
  lines is the difference of $\Delta s$. No MLP and no vector of the line outside $V$. In a model in which no line
  reads the basal mean token (`cells.mean_token_dropout: 1` and cells for every line: Tx1 alone), the reference
  input has no token either (code `b6e449f`, 2026-12-05): it is the `no_cells` control of every line. The
  `_pairhead` runs were trained before this change (Results).
- **Cross-line loss on the model's score** (`stage_two.cross_line: {weight: 0.1, examples_per_step: 256}`): for a
  pair that one study calls SL in training line $c^+$ and not SL in training line $c^-$,
  $L = \text{BCE}(s) + 0.1 \cdot \text{mean softplus}\big(-[s(c^+) - s(c^-)]\big)$. $s_\text{prior}$ cancels, so the
  loss reaches $w_d$ and $V$ and not $w_p$.
- **Pair features of the line** (`model.pair_features: {wide_expression: data/sl_gene_in_line/v2/wide_expression}`):
  $+\, w_x \cdot (x(A, B, c) - x(A, B, \text{reference}))$, $x$ the 12 `pair_in_line` values (the line's expression
  of the paralogs and complex partners of the two genes, the silenced flags, the predicted dependency of the
  partners); $w_x$ has 12 weights from zero, and the term is zero on the reference input.
- **Runs** (seed 0, `--tag pairhead`, run ids `<config>_seed0_pairhead`):
  - *Default backbone and diagnostics (six runs):* `head_linear` (the default at this code), `head_decoupled`,
    `head_decoupled_cross_line`, `head_decoupled_pair_features`, and the head in two parts on two other backbones,
    each beside the finished run of that backbone with the linear head: `head_decoupled_tx1` (Tx1 alone,
    `fusion_cell_mean_adapter`, blind to the line with the linear head, §15) and `head_decoupled_state_norm` (the
    default with the norm on the basal state, §13, which holds the line part of GeneEffect). Harness:
    `configs/sl/benchmark_pair_head.yaml`.
  - *Tx1 alone and Tx1 with the Cellosaurus text mirror (seven new runs, added 2026-12-04):* mirrors the four head
    designs (linear, decoupled, decoupled with the cross-line loss, decoupled with the pair features of the line;
    note that `pair_features` reads `wide_expression` alongside the backbone's `V` and predicted dependency `z`) on
    Tx1 alone (`fusion_cell_mean_adapter` trained at this code, `head_decoupled_tx1` already finished,
    `head_decoupled_tx1_cross_line`, `head_decoupled_tx1_pair_features`) and on Tx1 alone with the Cellosaurus text
    (`knowledge_context` conditional adapter of §11 and §15: `head_linear_tx1_text`, `head_decoupled_tx1_text`,
    `head_decoupled_tx1_text_cross_line`, `head_decoupled_tx1_text_pair_features`). Unified 3×4 harness with
    `no_cells` and `no_context` modality controls: `configs/sl/benchmark_pair_head_tx1.yaml`.
- **Checks, in this order** (harness `configs/sl/benchmark_pair_head.yaml`, Tables 5 and 8; §3):
  1. *Does the score read the line?* The score on another line's input minus the own score (mean of four maps) is
     below zero on validation, and `line_dependence` in `metrics.json` is below 0.99.
  2. *Does the line part help in held-out lines?* The score minus the `mean_input` control ($s$ minus
     $s_\text{prior}$) is above zero on validation. A gain on the training lines alone is a memory of the lines.
  3. *Is the model above the default?* Arm minus `head_linear_seed0_pairhead` in the validation mean of the four
     metrics, paired line bootstrap. Seeds 1 and 2 only for an arm that passes 1 to 3.
  The 5 test lines without measured GeneEffect are reported and decide nothing.
- **Record of the head** (`metrics.json` `head_parts`): the norm of $w_d$ over the norm of $w_p$ and their cosine
  (1 and 1: one weight vector, the linear head; a ratio near 0: the line part of $V$ is not used for SL); with the
  pair features, $w_x$.
- **Inspection** (H20 `outputs/inspect/code/`, not in the repo; no change of the training): each run trains under
  `inspect_train_head.py` (the step telemetry of §15, and at each epoch of stage two on the validation lines: the
  two weight vectors, the share of the score's spread inside a line that $\Delta s$ gives, the rank correlation of
  $s$ with $s_\text{prior}$, the four metrics of $s_\text{prior}$ alone). `inspect_nnsight_head.py` then reads the
  finished model with nnsight: the score with the cell token, the state the fusion reads, the fused term or
  $\Delta s$ replaced by the same site of another line, and the gradient of the line's SL loss at these sites.
- **Results** (2026-12-05). Three backbones, four heads, three seeds: 36 runs `<config>_seed{0,1,2}_pairhead`
  (seeds 1 and 2 were run for every arm, not only for an arm that passed the checks). Record on the H20:
  `outputs/sl/late_fusion/late_fusion_pair_head_3x4_seeds012/results.md`; the cross-line ordering at seed 0 in
  `outputs/sl/benchmark_baselines/benchmark_pair_head_tx1_seed0/results.md` (its Table 6). No arm is different from
  the default: Gate 4 is closed with the default as the base.

  Mean of the four metrics, mean of three seeds, mean over lines (higher is better; best in bold):

  | Backbone | Head | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | --- | ---: | ---: | ---: |
  | Default | linear (`head_linear`) | 0.536 | 0.533 | **0.512** |
  | Default | two parts | 0.535 | 0.533 | 0.502 |
  | Default | two parts, cross-line loss | 0.529 | 0.526 | 0.511 |
  | Default | two parts, pair features | 0.532 | **0.536** | 0.509 |
  | Tx1 alone | linear (`fusion_cell_mean_adapter`) | 0.532 | 0.529 | 0.489 |
  | Tx1 alone | two parts | **0.540** | 0.534 | 0.497 |
  | Tx1 alone | two parts, cross-line loss | 0.539 | 0.533 | 0.496 |
  | Tx1 alone | two parts, pair features | **0.540** | **0.536** | 0.500 |
  | Tx1 alone, Cellosaurus text | linear | 0.533 | 0.528 | 0.483 |
  | Tx1 alone, Cellosaurus text | two parts | 0.533 | 0.526 | 0.484 |
  | Tx1 alone, Cellosaurus text | two parts, cross-line loss | 0.533 | 0.530 | 0.497 |
  | Tx1 alone, Cellosaurus text | two parts, pair features | 0.533 | 0.524 | 0.480 |

  The four metrics on the 16 test lines, then on the 5 test lines without measured GeneEffect (normalized AUPRC,
  AUROC, recall and NDCG in the top 10%), mean of three seeds:

  | Backbone | Head | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default | linear | 0.314 | **0.804** | 0.531 | 0.484 | 0.302 | **0.808** | 0.481 | **0.458** |
  | Default | two parts | 0.317 | 0.801 | 0.529 | 0.484 | 0.297 | 0.804 | 0.464 | 0.444 |
  | Default | two parts, cross-line loss | 0.308 | 0.799 | 0.523 | 0.474 | 0.298 | 0.802 | **0.491** | 0.455 |
  | Default | two parts, pair features | 0.319 | 0.802 | **0.536** | 0.487 | **0.306** | 0.805 | 0.475 | 0.451 |
  | Tx1 alone | linear | 0.318 | 0.795 | 0.522 | 0.480 | 0.287 | 0.787 | 0.457 | 0.427 |
  | Tx1 alone | two parts | 0.325 | 0.797 | 0.527 | 0.487 | 0.297 | 0.789 | 0.466 | 0.437 |
  | Tx1 alone | two parts, cross-line loss | 0.321 | 0.798 | 0.530 | 0.484 | 0.294 | 0.790 | 0.464 | 0.438 |
  | Tx1 alone | two parts, pair features | **0.326** | 0.798 | 0.530 | **0.489** | 0.299 | 0.790 | 0.469 | 0.441 |
  | Tx1 alone, Cellosaurus text | linear | 0.319 | 0.795 | 0.519 | 0.479 | 0.281 | 0.784 | 0.451 | 0.418 |
  | Tx1 alone, Cellosaurus text | two parts | 0.318 | 0.794 | 0.516 | 0.476 | 0.293 | 0.780 | 0.438 | 0.423 |
  | Tx1 alone, Cellosaurus text | two parts, cross-line loss | 0.317 | 0.795 | 0.528 | 0.480 | 0.296 | 0.791 | 0.465 | 0.438 |
  | Tx1 alone, Cellosaurus text | two parts, pair features | 0.318 | 0.794 | 0.510 | 0.474 | 0.291 | 0.778 | 0.433 | 0.416 |

  Differences in the mean of the four metrics, paired line bootstrap, validation / 16 test lines:
  - *Arm minus the default:* every interval holds zero, but for the cross-line loss on the default on test (−0.007
    [−0.013, −0.001]). The largest: the head in two parts on Tx1 alone, +0.005 [−0.013, +0.018] / +0.001 [−0.015,
    +0.014]; with pair features +0.004 [−0.015, +0.017] / +0.003 [−0.012, +0.016].
  - *Head in two parts minus the linear head of its backbone:* −0.001 [−0.006, +0.004] / −0.000 [−0.007, +0.005] on
    the default; +0.008 [+0.003, +0.013] / +0.005 [−0.001, +0.010] on Tx1 alone, and with pair features +0.008
    [+0.001, +0.014] / +0.007 [+0.001, +0.012].
  - *Cellosaurus text on Tx1 alone, with the head in two parts:* −0.008 [−0.014, −0.002] / −0.008 [−0.015, −0.002];
    with pair features −0.007 [−0.014, −0.001] / −0.012 [−0.019, −0.006]. The route is closed.
  - *Cross-line loss:* the ordering of two lines for one pair (seed 0) is 0.83 to 0.84 on the training lines with
    the loss (0.63 to 0.73 without it) and 0.55 on validation and 0.50 to 0.51 on test (0.53 to 0.58 and 0.43 to
    0.52 without it): it fits the training lines. Closed.
  - *Head in two parts on the default with the state norm* (`head_decoupled_state_norm`, seed 0 only): 0.529 /
    0.516, against 0.531 / 0.531 for the default at seed 0. Not continued.
- **What the record shows about the head in two parts** (2026-12-05; weights, step telemetry and the saved control
  scores of the 36 runs; the numbers and the design that follows are in the spec, Gate 5).
  1. *The reference input of Tx1 alone was not an input without the line.* No line reads the basal mean token
     there, and the reference kept the token map's output on a zero input. The map trained through the reference
     alone (norm of that output 0.32 to 1.14 in the nine runs with the head in two parts, 0 with the linear head),
     so `mean_input` was not `no_cells` (largest difference 0.76 to 0.98 logits) and $\Delta s$ held a second pair
     term. (With pair features the two controls differ by design: the features read the line's expression table,
     and `no_cells` keeps it.) Fixed in the code (above); with the seed-0 weights of `head_decoupled_tx1`
     the largest difference is now 0.0 on 109,045 rows. The test gain of that arm over the linear head is in its
     score without cells (0.533 against 0.528), not in a use of Tx1.
  2. *$\Delta s$ holds a pair term.* Inside a line, over the own input and four other lines' inputs, 0.33 of the
     variance of $s - s_\text{prior}$ is the same on the five inputs on Tx1 alone and 0.76 on the default (where
     $s_\text{prior}$ holds 4% of the score's SD inside a line). Check 2 above ($s$ minus $s_\text{prior}$) does not
     measure the gain of the line: it grows with the epochs while the score does not (Tx1 alone, seed 0, epoch 3
     to 12: +0.005 to +0.011, validation score 0.541 to 0.535).
  3. *The own line is worth +0.002 to +0.006.* Own score minus the mean score on four other lines' inputs: +0.004
     [−0.004, +0.013] / +0.004 [−0.002, +0.008] for the default, +0.004 [−0.003, +0.012] / +0.006 [+0.001, +0.011]
     with the head in two parts, +0.002 [−0.003, +0.007] / +0.004 [−0.002, +0.010] on Tx1 alone with the head in two
     parts, +0.007 [−0.001, +0.016] / +0.005 [−0.001, +0.011] with pair features. The score on one other line's
     input (check 1) overstates it (+0.009 to +0.029): one wrong line adds its own noise.
  4. *The weight of the line part is not the limit.* A weight of 0.5 on the line-specific part of the finished
     scores gives at most +0.005 [+0.000, +0.010] / +0.003 [+0.000, +0.005]; a weight of 1.5 lowers every arm that
     reads the line.
  5. *The GeneEffect loss in stage two does not interfere* (0.166 to 0.169 in the whole-model phase, 0.166 at the
     end of stage one).
- **Runs at the fixed reference** (2026-12-05): `head_decoupled_tx1` and `head_decoupled_tx1_pair_features`, three
  seeds, `--tag reference` (seed 0 under the inspection scripts); report `configs/sl/late_fusion_reference.yaml`,
  H20 `outputs/sl/late_fusion/late_fusion_reference_seeds012/results.md`. Tx1 alone, mean of three seeds, mean over
  lines (higher is better; best in bold):

  | Head | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | linear (`fusion_cell_mean_adapter`) | 0.532 | 0.529 | 0.489 |
  | two parts, before the fix | **0.540** | 0.534 | 0.497 |
  | two parts, fixed reference | 0.539 | 0.533 | 0.497 |
  | two parts, pair features, before the fix | **0.540** | **0.536** | **0.500** |
  | two parts, pair features, fixed reference | 0.539 | 0.534 | 0.498 |

  | Head | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | linear | 0.318 | 0.795 | 0.522 | 0.480 | 0.287 | 0.787 | 0.457 | 0.427 |
  | two parts, before the fix | 0.325 | 0.797 | 0.527 | 0.487 | 0.297 | 0.789 | 0.466 | 0.437 |
  | two parts, fixed reference | 0.325 | 0.797 | 0.525 | 0.487 | 0.297 | 0.788 | 0.465 | 0.437 |
  | two parts, pair features, before the fix | **0.326** | **0.798** | **0.530** | **0.489** | 0.299 | **0.790** | **0.469** | **0.441** |
  | two parts, pair features, fixed reference | 0.325 | **0.798** | 0.525 | 0.487 | **0.300** | **0.790** | 0.464 | 0.439 |

  Differences in the mean of the four metrics, paired line bootstrap, validation / 16 test lines:
  - *Fixed minus before the fix:* −0.001 [−0.002, −0.000] / −0.001 [−0.002, +0.000]; with pair features −0.000
    [−0.003, +0.003] / −0.002 [−0.005, −0.000]. The reference input equals `no_cells` at the three seeds and the
    token map has no gradient. The bug was worth about 0.001, and the results above stand.
  - *Fixed minus the linear head:* +0.007 [+0.002, +0.012] / +0.004 [−0.002, +0.009]; with pair features +0.007
    [+0.002, +0.012] / +0.005 [−0.003, +0.010]. Minus the default: +0.004 [−0.015, +0.017] / −0.000 [−0.016,
    +0.014]. The pair features add nothing to the head in two parts (+0.000 [−0.004, +0.004] / +0.000 [−0.003,
    +0.003]).
  - *The record of the head holds at the fixed reference.* The score without cells minus that of the linear head
    is +0.002 [−0.003, +0.006] / +0.004 [−0.003, +0.010]: the test gain over the linear head is the pair part. The
    own score minus the mean score on four other lines' inputs is +0.002 [−0.002, +0.006] / +0.004 [−0.003,
    +0.010]. 0.24 of the variance of $\Delta s$ inside a line is the same on five inputs (0.33 before), and on
    validation the mean score on four other lines is above $s_\text{prior}$ (+0.004 [+0.001, +0.008]): the
    reference, a line without cells, is still an input that no line has.
- **Next.** The line part centred on the training lines: §17.

## 17. Pair head centred on the training lines (Gate 5, 2026-12-05)

The question: when the line part of the score has a mean of zero over the training lines for every pair, does the
score read the line, and is it higher in held-out lines? The design is in the
[spec](specs/2026-12-02-sl-architecture-review-design.md), Gate 5 (approved by the user on 2026-12-05). It answers
two findings of §16: the line part of the head in two parts holds a term that every line's input gives, and its
reference, a line without cells, is an input that no line has.

- **Centred head** (`model.head: centered`). $R$: the 80 lines that stage two draws rows from
  (`Data.training_lines`). With $\phi(x, y) = [x + y ; x \odot y]$ and
  $\bar\phi(A, B) = \frac{1}{|R|} \sum_{r \in R} \phi(V_A(r), V_B(r))$:

  $$s(A, B, c) = \underbrace{w \cdot [\phi(V_A(c), V_B(c)) ; \text{flag}] + b}_{\text{the linear head}}
  + r \cdot \big(\phi(V_A(c), V_B(c)) - \bar\phi(A, B)\big)
  = \underbrace{w \cdot [\bar\phi(A, B) ; \text{flag}] + b}_{s_\text{pair}(A, B)}
  + \underbrace{(w + r) \cdot \big(\phi(V_A(c), V_B(c)) - \bar\phi(A, B)\big)}_{\Delta s(A, B, c)}$$

  130 weights; $r$ (64) starts at zero, so the untrained head is the linear head and stage one is that of the
  linear arm. The mean of $\Delta s$ over the lines of $R$ is zero for every pair at every state of the weights:
  $\Delta s$ holds no term that the lines share, with no penalty weight. $s_\text{pair}$ is the mean of the score
  over the training lines, and the `mean_input` control of a centred run gives it: "score minus `mean_input`" reads
  no input outside the lines. A held-out line is not in $R$; no statistic of a held-out line is read (§3).
- **Training.** The frozen phase does not train $r$: it is the frozen phase of the linear head (the same loss and
  draws). The whole-model phase trains $r$ from zero with the head. The centre is exact at each step, with its
  gradient (on Tx1 alone a line is one basal vector: the adapter on 80 states for the genes of the step).
- **The line part trains its own weights alone** (`model.head: centered_detached`): the same score with the term
  $r \cdot \text{sg}\big(\phi - \bar\phi\big)$, so the term gives a gradient to $r$ and none to the basal read
  and the gene vectors, which get the gradients of the linear head and of GeneEffect.
- **Limits of the code** (the config refuses the rest): no pair features, line term, knowledge context or FiLM
  input of the head, and one subgroup at most (there the pair spread term of the linear head is zero, so its
  centre is zero). A gene-level context input is read in the centre with each training line's own values (since
  2026-12-06, `811e2d1`; §18).
- **Runs** (Tx1 alone, `fusion_cell_mean_adapter` backbone; seeds 0 to 2, `--tag centered`, run ids
  `<config>_seed{0,1,2}_centered`): `head_centered_tx1`, `head_centered_detached_tx1`. Base: Tx1 alone with the
  linear head (`fusion_cell_mean_adapter_seed{0,1,2}_pairhead`). Report: `configs/sl/late_fusion_centered.yaml`.
- **Results** (2026-12-05; H20 `outputs/sl/late_fusion/late_fusion_centered_seeds012/results.md`). Mean of three
  seeds, the mean of the four metrics, mean over lines (higher is better; best in bold):

  | Model | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | default (`head_linear`) | 0.536 | **0.533** | **0.512** |
  | Tx1 alone, linear head | 0.532 | 0.529 | 0.489 |
  | Tx1 alone, head in two parts, fixed reference (§16) | **0.539** | **0.533** | 0.497 |
  | Tx1 alone, centred head | 0.536 | 0.528 | 0.491 |
  | Tx1 alone, centred head, the line part trains its own weights alone | 0.534 | 0.527 | 0.488 |

  | Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | default | 0.314 | **0.804** | **0.531** | 0.484 | **0.302** | **0.808** | **0.481** | **0.458** |
  | Tx1 alone, linear head | 0.318 | 0.795 | 0.522 | 0.480 | 0.287 | 0.787 | 0.457 | 0.427 |
  | Tx1 alone, two parts, fixed reference | **0.325** | 0.797 | 0.525 | **0.487** | 0.297 | 0.788 | 0.465 | 0.437 |
  | Tx1 alone, centred | 0.317 | 0.796 | 0.520 | 0.479 | 0.289 | 0.788 | 0.457 | 0.430 |
  | Tx1 alone, centred, own weights alone | 0.317 | 0.794 | 0.519 | 0.478 | 0.290 | 0.785 | 0.450 | 0.425 |

  Differences in the mean of the four metrics, paired line bootstrap, validation / 16 test lines:
  - *Centred minus the linear head of Tx1 alone:* +0.004 [+0.001, +0.007] / −0.001 [−0.005, +0.003]; with the line
    part on its own weights alone +0.002 [−0.001, +0.005] / −0.002 [−0.005, +0.001]. Minus the default: +0.001
    [−0.020, +0.016] / −0.005 [−0.020, +0.008]. Minus the head in two parts: −0.003 [−0.007, +0.001] / −0.005 [−0.009,
    −0.001]. No gain on the 16 test lines.
- **What the record shows.**
  1. *The own line is worth nothing in held-out lines, and the line part is a memory of the training lines.* Score
     minus $s_\text{pair}$: +0.001 [−0.001, +0.004] / −0.002 [−0.005, +0.002]; on the 80 training lines +0.016 (seeds
     0.019, 0.017, 0.012; from the runs' metrics, no interval). With the line part on its own weights alone: +0.000
     [−0.002, +0.003] / −0.001 [−0.002, +0.001], and +0.009 on the training lines (the linear head: +0.008 for the
     score minus the score without cells). Own score minus the mean score on four other lines' inputs: +0.002
     [−0.001, +0.006] / +0.001 [−0.003, +0.005].
  2. *The centre removes the term that the lines share.* The share of the variance of $\Delta s$ inside a line that
     is the same on five inputs is 0.13 on validation and 0.07 on test (0.24 with the head in two parts), and the mean
     score on four other lines is not above $s_\text{pair}$ (−0.001 [−0.004, +0.002] / −0.003 [−0.005, −0.001];
     +0.004 [+0.001, +0.008] on validation with the head in two parts).
  3. *The head keeps its start.* The cosine of $w + r$ with $w$ is 0.85 to 0.96 (the two vectors of the head in two
     parts: −0.03 to 0.23); $\lVert w + r \rVert / \lVert w \rVert$ is 1.32 to 1.47 and
     $\lVert r \rVert / \lVert w \rVert$ 0.45 to 0.80. Stage one and the frozen phase of the two arms are equal
     at seed 0.
  4. *The line part grows with training and does not transfer* (seed 0, whole-model phase, epoch 2 to 14): its share
     of the spread of the score in a line goes 0.03 to 0.21; the score on another line's input falls from 0.002 to
     0.017 below the own score; the validation score minus $s_\text{pair}$ goes +0.000 to −0.006, and
     $s_\text{pair}$ stays at 0.531 to 0.536. The training pair loss goes 0.463 to 0.196.
- **Reading.** The expectation of the design held: a null. A line part with no shared term, an exact centre and a
  kept start gives the same SL as the linear head, and what it learns of a line is true of the training lines
  only. The pair head and the stage-two objective are not the limit of the line-specific part: $V$ of Tx1 alone
  does not hold a part of the line that transfers for SL. The base stays the default (the user's decision), and
  "score minus $s_\text{pair}$" is the reading of a new encoder (Gate 6, §18).

## 18. Replacement transcriptome encoders (Gate 6, 2026-12-05)

The question: is the frozen encoder of the basal cells the limit? §13 to §17 give the same record for Tx1-3B: a ridge
reads 0.12 to 0.17 of the line part of GeneEffect from its mean cell embedding, the trained model holds 0.01 to 0.03,
and no reader, head or objective moves a line-specific part of the SL score into held-out lines. Three other frozen
encoders take the place of Tx1-3B on the layout of Tx1 alone (`configs/sl/fusion_cell_mean_adapter.yaml`: the mean
cell embedding through the wider cell map, the conditional adapter, pseudo-cells for the bulk-only lines, the linear
head, the 80 training lines). The plan and the facts of the four papers are in the
[spec](specs/2026-12-02-sl-architecture-review-design.md), Gate 6 (approved by the user on 2026-12-05; RegFormer is
not run).

- **Encoders.**

  | Encoder | Reads | Output used here | Pretraining |
  | --- | --- | --- | --- |
  | Tx1-3B (the base) | one cell: a random 2,047 of its expressed genes, raw UMI | cell embedding, 2,560 | (the base of §15) |
  | STATE SE-600M | one cell: its 2,047 highest genes, each an ESM-2 protein embedding; `log1p` of raw counts | `[CLS]`, 2,048 (unit norm) | 167M cells (scBaseCount, CELLxGENE, Tahoe-100M) |
  | Stack-Large | a set of 256 cells on a 15,012-gene panel; `log1p` of raw counts | 100 tokens of each cell, 1,600 | 149M scBaseCount cells |
  | EMBER (base) | one cell: 1,024 random non-zero genes and 256 zero genes; CP10K and `log1p` | a 128-wide vector of each gene token | 250,283 CELLxGENE cells and 8,000 control cells of K562, Jurkat, HepG2, RPE1; a contrastive loss on STRING edges |

  EMBER has no cell embedding, so it runs in two forms: the mean of a cell's gene vectors as a cell embedding
  ("EMBER alone"), and its vector of each gene in the line as a gene-level context input of Tx1 alone
  (`model.gene_context_inputs`, merge `add`: the encoded vector is added to the basal state the gene reads). EMBER's
  pretraining read control cells of three training lines here (K562, HepG2, RPE1) and of one test line (Jurkat,
  ACH-000995); it read no DepMap value and no SL label.
- **Caches** (`hpc/{state_se,stack,ember}/embed_lines.py`, one script for each encoder; written by Opus subagents from
  fixed briefs, tested by them on the H20 with the real weights and read here). Each writes the cells of the 455
  lines of the Tx1 cache in the same order (658,475 cells) and the 32 pseudo-cells of the 818 bulk-only and check
  lines (`gene_in_line.bulk_pseudo_lines`: the same draws for every encoder), from raw counts. Choices that change
  the embedding:
  - *SE-600M.* The package (`arc-state` 0.10.5) takes `log1p` of a cell only when it guesses that the cell holds raw
    counts (largest value above 35); it misreads shallow cells (27 of 14,651 in one line; cosine 0.81 to 0.84
    between the two readings), so every cell takes the raw-count path. Weights: `model.safetensors`, the last epoch
    (16). A cell with fewer than 2,047 expressed genes gets random padding genes (12,882 of 14,651 cells in one line), so two
    seeds of one cell agree at a cosine of 0.96 only; the generator is seeded for each line, and the line mean is
    stable. The 10-wide dataset part is stored beside the cache (`dataset_part.npy`) and the model does not read it.
  - *Stack-Large.* A set holds cells of one line: consecutive chunks of 256 in the stored order. The rest of a line
    is read in the line's last 256 cells, so each set of a line of 256 cells or more holds 256 different cells
    (Stack's own loader fills the rest with copies; its paper shows a gain of the set only above 32 different
    cells). 216 of the 455 lines have fewer than 256 cells (124 have 128 or fewer, 9 have 32 or fewer): their one
    set is filled with copies, and the 32 pseudo-cells of a line are one filled set. Copies of a cell get the same
    row (no position between cells). Another chunking of a line changes a cell's embedding (cosine 0.91 to 0.99) and
    not the line mean (0.9966 to 0.9999).
  - *EMBER.* Each cell is read `max(2, ceil(512 / cells))` times with a seed of the line, so a line has at least
    512 cell reads (0.74 to 0.91 of a line's expressed genes get 10 reads or more). The cell vector is the mean
    output of its non-zero gene tokens over its passes. The gene vector is the mean output over the reads of the
    line in which the gene has a non-zero count, with the share of the line's cells that hold the gene, in the
    layout of the `tx1_gene` cache (a gene without a read is a NaN row: absent for the model). A bulk-only line gets
    its gene vectors from its pseudo-cells.
- **Two facts of the raw files** (found in the review; they hold for every encoder, Tx1-3B included). Five of the
  455 files have no `gene_symbol` column (`src.data.basal.symbol_column` gives the column that a file has). The gene
  tables differ: 8,248 to 60,623 genes, 19,181 in 152 lines, 36,401 in 229. Of each encoder's genes a line holds
  (minimum / median / maximum): SE-600M 7,849 / 17,755 / 19,648 of 19,790; Stack-Large 5,760 / 12,998 / 15,009 of
  15,012; EMBER 7,890 / 17,770 / 22,123 of 22,172. A missing gene is a zero count for Stack and is not a token for
  the two others, so a part of the difference between two lines' embeddings is the source of the data.
- **Pseudo-cells against real cells** (`<out>/bulk/report.json`, `gene_in_line.bulk_tx1_check`; the 110 check
  lines have the two inputs): the mean Pearson correlation of a line's mean pseudo-cell embedding with its mean
  real-cell embedding, each centred on its mean over the check lines, and the share of lines whose own line is the
  nearest. Tx1-3B 0.54 and 77%; SE-600M 0.50 and 84%; Stack-Large 0.42 and 36%; EMBER 0.15 and 6%. The 36 bulk-only training lines and the 708 bulk-only lines of
  stage one give EMBER alone a weak input, and Stack a weaker one than Tx1's.
- **Ridge reading of the input** (H20 `outputs/inspect/code/encoder_line_part.py`, record
  `outputs/inspect/encoders/line_part.json`; the measure of §15). A kernel ridge from the mean cell embedding of
  each line, as the model loads it, to GeneEffect, fitted on the 928 fit lines and read on the SL lines with
  GeneEffect (12 validation, 11 test): the Spearman correlation over the genes in a line, the gene means of the side
  removed, mean over lines. The ridge weight is chosen on validation. `Tx1-3B + X`: the sum of the two kernels.

  | Input of the ridge | Validation | Test | Fit on the 366 fit lines with real cells: validation | Test |
  | --- | ---: | ---: | ---: | ---: |
  | Expression row of the line (reference) | **0.178** | **0.161** | **0.146** | 0.139 |
  | Tx1-3B | 0.126 | 0.157 | 0.110 | 0.130 |
  | SE-600M, `[CLS]` | 0.163 | 0.158 | 0.141 | 0.132 |
  | SE-600M, the 10-wide dataset part | 0.108 | 0.096 | 0.101 | 0.090 |
  | Stack-Large | 0.139 | 0.125 | 0.127 | 0.103 |
  | EMBER, the mean of a cell's gene vectors | 0.122 | 0.092 | 0.102 | 0.091 |
  | Tx1-3B + SE-600M | 0.151 | 0.158 | 0.128 | **0.140** |
  | Tx1-3B + Stack-Large | 0.149 | 0.156 | 0.132 | 0.138 |
  | Tx1-3B + EMBER | 0.145 | 0.158 | 0.126 | **0.140** |

  No encoder holds more of the line part of GeneEffect than the expression row, and none adds to Tx1-3B on test.
- **Ridge reading of EMBER's gene vectors** (H20 `outputs/inspect/code/ember_gene_line_part.py`): each gene's vector
  less its mean over the fit lines, read to the same gene's GeneEffect, 17,782 genes (64% of the entries have a
  vector). One weight vector for each gene, on the vector with the share of cells (what the model reads): 0.069
  validation / 0.077 test (the vector alone 0.067 / 0.075; the share of cells alone 0.008 / 0.019). One weight
  vector for every gene: 0.001 to 0.004 / 0.006 to 0.008. A gene's own vector holds less of the line part than a
  line-level reader of the mean embedding.
- **Runs.** `configs/sl/encoder_{se600m,stack,ember_cells,ember_gene}.yaml` at seeds 0 to 2
  (`<config>_seed{0,1,2}_encoders`, 12 runs, no failure), against Tx1 alone with the linear head
  (`fusion_cell_mean_adapter_seed{0,1,2}_pairhead`). Report: `configs/sl/late_fusion_encoders.yaml` (H20
  `outputs/sl/late_fusion/late_fusion_encoders_seeds012/results.md`); the own-line readings: H20
  `outputs/inspect/code/encoder_parts.py`.
- **Results.** Mean of three seeds, the mean of the four metrics, mean over lines (higher is better; best in bold):

  | Model | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | default (`head_linear`) | 0.536 | **0.533** | **0.512** |
  | Tx1-3B alone, head in two parts, fixed reference (the best Tx1-3B model, §16) | **0.539** | **0.533** | 0.497 |
  | Tx1-3B alone, linear head (the base of this study) | 0.532 | 0.529 | 0.489 |
  | SE-600M alone | 0.526 | 0.525 | 0.484 |
  | Stack-Large alone | 0.532 | 0.531 | 0.487 |
  | EMBER alone | 0.531 | 0.529 | 0.486 |
  | Tx1-3B alone with EMBER's gene vectors | 0.533 | 0.527 | 0.487 |

  | Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | default | 0.314 | **0.804** | **0.531** | 0.484 | **0.302** | **0.808** | **0.481** | **0.458** |
  | Tx1-3B alone, head in two parts (the best Tx1-3B model) | **0.325** | 0.797 | 0.525 | **0.487** | 0.297 | 0.788 | 0.465 | 0.437 |
  | Tx1-3B alone, linear head | 0.318 | 0.795 | 0.522 | 0.480 | 0.287 | 0.787 | 0.457 | 0.427 |
  | SE-600M alone | 0.314 | 0.791 | 0.520 | 0.475 | 0.285 | 0.773 | 0.455 | 0.423 |
  | Stack-Large alone | 0.318 | 0.793 | 0.530 | 0.482 | 0.285 | 0.774 | 0.460 | 0.431 |
  | EMBER alone | 0.323 | 0.793 | 0.520 | 0.481 | 0.297 | 0.779 | 0.444 | 0.423 |
  | Tx1-3B alone with EMBER's gene vectors | 0.321 | 0.794 | 0.515 | 0.480 | 0.289 | 0.781 | 0.453 | 0.427 |

  Differences in the mean of the four metrics, paired line bootstrap, validation / 16 test lines:

  | Arm | Minus Tx1-3B alone | Late fusion with Tx1-3B alone, minus the two-seed means of the two arms | Own score minus the mean score on four other lines' inputs |
  | --- | ---: | ---: | ---: |
  | Tx1-3B alone | | | +0.001 [−0.001, +0.003] / −0.001 [−0.003, +0.002] |
  | SE-600M alone | −0.006 [−0.012, −0.001] / −0.004 [−0.010, +0.003] | −0.000 [−0.002, +0.001] / −0.000 [−0.001, +0.002] | −0.002 [−0.003, −0.000] / −0.002 [−0.003, +0.001] |
  | Stack-Large alone | +0.000 [−0.006, +0.005] / +0.002 [−0.005, +0.010] | +0.000 [−0.001, +0.001] / −0.002 [−0.003, −0.001] | −0.001 [−0.004, +0.002] / −0.002 [−0.004, +0.000] |
  | EMBER alone | −0.001 [−0.006, +0.004] / +0.000 [−0.006, +0.006] | −0.001 [−0.003, +0.000] / −0.002 [−0.004, −0.001] | −0.000 [−0.001, +0.001] / −0.002 [−0.003, −0.001] |
  | Tx1-3B alone with EMBER's gene vectors | +0.001 [−0.005, +0.007] / −0.002 [−0.006, +0.002] | +0.000 [−0.001, +0.002] / −0.001 [−0.003, +0.001] | +0.002 [−0.001, +0.005] / −0.001 [−0.004, +0.003] |

- **What the record shows.**
  1. *No encoder is above Tx1-3B alone on SL.* Every arm is within 0.006 of Tx1-3B alone with the linear head on
     validation and on the 16 test lines, and below the best Tx1-3B model (the head in two parts, 0.539 / 0.533);
     SE-600M alone is below the linear-head base on validation.
  2. *Another encoder changes the ranking as much as another seed.* The rank correlation of the scores of a
     Tx1-3B run and an SE-600M run in a line is 0.69 on validation and 0.75 on test; of two seeds of Tx1-3B alone,
     0.67 and 0.74 (Stack-Large 0.69 and 0.76, EMBER alone 0.71 and 0.76). So the late fusion of two encoders
     equals the mean of two seeds of one arm: the encoders make the same errors, as the two basal inputs of §10.
  3. *No trained arm uses the line.* The own score is not above the mean score on four other lines' inputs in any
     arm. The rank correlation of an arm's score with its score on another line's input (`line_dependence`) is
     0.97 to 1.00 (EMBER alone: 0.997 to 0.999, its cells change nothing; its gain on the 80 training lines against
     no line input is +0.001, against +0.008 to +0.009 for Tx1-3B alone, SE-600M and Stack-Large).
  4. *The trained model holds none of the line part of GeneEffect, with every encoder.* Per-line Spearman with the
     gene means removed, validation / test, range of three seeds: Tx1-3B alone 0.018 to 0.050 / 0.001 to 0.034;
     SE-600M −0.004 to 0.010 / −0.012 to −0.001; Stack-Large 0.000 to 0.015 / −0.033 to 0.008; EMBER alone −0.009
     to 0.003 / 0.039 to 0.054; with EMBER's gene vectors −0.005 to 0.019 / −0.015 to 0.034. The ridge on the same
     input reads 0.09 to 0.16.
  5. *EMBER's gene vectors act as gene knowledge.* The arm's score minus its score with no line input is +0.0065
     [+0.0023, +0.0113] on validation and +0.0025 [−0.0025, +0.0067] on test; another line's vectors give the same
     (item 3), and about 93% of the variance of a gene's vector is the gene (smoke test, four lines).
- **Reading.** The expectation of the plan held for SL (within 0.006 of Tx1-3B alone; the plan said 0.005). For
  the ridge the plan said within 0.03 of Tx1-3B's: SE-600M is +0.037 on validation and +0.001 on test, Stack-Large
  +0.013 and −0.032, EMBER −0.004 and −0.065, and none is above the expression row. The frozen encoder of the
  basal cells is not the limit. Tx1-3B and the three encoders give one result on this layout: the mean cell
  embedding of a line holds a part of the line that a ridge reads (not more than the expression row holds), the
  trained model does not keep it, and the SL score does not use it. The open lever is the reader and its training, and what the labels of
  80 training lines can teach about a line. The base stays the default (the user's decision).
- **Limits.** One layout (the mean cell embedding, the conditional adapter, the linear head); the encoders are
  frozen; the lines differ in their gene tables, and 216 lines are smaller than a Stack set; EMBER alone reads
  pseudo-cells that are far from its real cells on the bulk-only lines; the 5 test lines without measured
  GeneEffect decide nothing (§3).

### 18.1 The encoders on the heads of Gates 4 and 5, and a nonlinear probe (2026-12-06)

The question: §18 ran the encoders with the linear head and read them with a linear ridge. Does an encoder help on
the heads of §16 and §17, or hold a nonlinear line part that a linear ridge misses? The caches of §18 are used
again; the runs of §18 are not changed.

- **Code** (`811e2d1`, written by an Opus subagent from a fixed brief, read here): the centred head reads a
  gene-level context input. The centre is the mean over the training lines of `[V_A + V_B ; V_A ⊙ V_B]`, each `V`
  read with that line's own values of the two genes (`pair_centre`; `row_scores` gives them from the reference
  block). A test shows that the mean of the score over the training lines equals `s_pair` with a gene-level input
  (merge `add` and `scale`, both centred forms).
- **Runs.** `configs/sl/encoder_{se600m,stack,ember_cells,ember_gene}_{centered,decoupled}.yaml` (the configs of
  §18 with `model.head` changed), seeds 0 to 2, `--tag encoders_centered` and `--tag encoders_decoupled` (24 runs,
  no failure). Bases: Tx1 alone on the same head (`head_centered_tx1_seed{0,1,2}_centered`,
  `head_decoupled_tx1_seed{0,1,2}_reference`). Reports: `configs/sl/late_fusion_encoders_{centered,decoupled}.yaml`
  (H20 `outputs/sl/late_fusion/late_fusion_encoders_{centered,decoupled}_seeds012/results.md`); readings: H20
  `outputs/inspect/code/encoder_head_parts.py` (`outputs/inspect/encoders/head_parts_{centered,decoupled}.{txt,json}`).
- **Results.** Mean of three seeds, the mean of the four metrics, mean over lines (higher is better; best in bold):

  | Model | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | default (linear head, `head_linear`) | 0.536 | 0.533 | **0.512** |
  | *Centred head* | | | |
  | Tx1-3B alone (base) | 0.536 | 0.528 | 0.491 |
  | SE-600M alone | 0.527 | 0.527 | 0.482 |
  | Stack-Large alone | 0.538 | **0.536** | 0.496 |
  | EMBER alone | 0.531 | 0.528 | 0.482 |
  | Tx1-3B alone with EMBER's gene vectors | 0.535 | 0.530 | 0.491 |
  | *Head in two parts, fixed reference* | | | |
  | Tx1-3B alone (base; the best Tx1-3B model) | 0.539 | 0.533 | 0.497 |
  | SE-600M alone | 0.535 | 0.528 | 0.490 |
  | Stack-Large alone | **0.540** | **0.536** | 0.493 |
  | EMBER alone | 0.532 | 0.530 | 0.485 |
  | Tx1-3B alone with EMBER's gene vectors | 0.536 | 0.531 | 0.495 |

  | Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | default | 0.314 | **0.804** | 0.531 | 0.484 | **0.302** | **0.808** | **0.481** | **0.458** |
  | *Centred head* | | | | | | | | |
  | Tx1-3B alone | 0.317 | 0.796 | 0.520 | 0.479 | 0.289 | 0.788 | 0.457 | 0.430 |
  | SE-600M alone | 0.316 | 0.791 | 0.523 | 0.479 | 0.282 | 0.774 | 0.449 | 0.422 |
  | Stack-Large alone | 0.322 | 0.795 | **0.537** | **0.489** | 0.294 | 0.777 | 0.474 | 0.442 |
  | EMBER alone | 0.323 | 0.793 | 0.516 | 0.479 | 0.297 | 0.779 | 0.435 | 0.419 |
  | Tx1-3B alone with EMBER's gene vectors | 0.323 | 0.794 | 0.522 | 0.483 | 0.290 | 0.782 | 0.458 | 0.432 |
  | *Head in two parts* | | | | | | | | |
  | Tx1-3B alone | **0.325** | 0.797 | 0.525 | 0.487 | 0.297 | 0.788 | 0.465 | 0.437 |
  | SE-600M alone | 0.320 | 0.793 | 0.521 | 0.479 | 0.289 | 0.780 | 0.461 | 0.432 |
  | Stack-Large alone | **0.325** | 0.795 | 0.535 | **0.490** | 0.299 | 0.779 | 0.458 | 0.438 |
  | EMBER alone | **0.325** | 0.792 | 0.520 | 0.482 | 0.295 | 0.776 | 0.445 | 0.424 |
  | Tx1-3B alone with EMBER's gene vectors | 0.322 | 0.794 | 0.524 | 0.483 | 0.296 | 0.783 | 0.464 | 0.437 |

  Differences in the mean of the four metrics, paired line bootstrap, validation / 16 test lines:

  | Arm | Minus Tx1-3B alone on the same head | Minus the same encoder on the linear head | Own score minus the mean score on four other lines' inputs |
  | --- | ---: | ---: | ---: |
  | *Centred head* | | | |
  | Tx1-3B alone | | +0.004 [+0.001, +0.007] / −0.001 [−0.005, +0.003] | +0.002 [−0.001, +0.006] / +0.001 [−0.003, +0.005] |
  | SE-600M alone | −0.009 [−0.016, −0.004] / −0.001 [−0.006, +0.005] | +0.001 [−0.004, +0.006] / +0.002 [−0.002, +0.005] | −0.003 [−0.005, −0.001] / −0.002 [−0.004, +0.001] |
  | Stack-Large alone | +0.002 [−0.005, +0.008] / +0.008 [+0.004, +0.012] | +0.005 [+0.003, +0.008] / +0.005 [+0.001, +0.009] | +0.003 [−0.000, +0.007] / +0.002 [−0.003, +0.007] |
  | EMBER alone | −0.005 [−0.010, −0.000] / −0.001 [−0.007, +0.007] | −0.000 [−0.002, +0.001] / −0.002 [−0.003, −0.000] | −0.000 [−0.003, +0.002] / −0.003 [−0.005, −0.001] |
  | Tx1-3B alone with EMBER's gene vectors | −0.001 [−0.008, +0.005] / +0.002 [−0.003, +0.008] | +0.002 [−0.000, +0.004] / +0.003 [+0.001, +0.005] | +0.003 [−0.000, +0.007] / +0.002 [−0.002, +0.005] |
  | *Head in two parts* | | | |
  | Tx1-3B alone | | +0.007 [+0.002, +0.012] / +0.004 [−0.002, +0.009] | +0.002 [−0.002, +0.006] / +0.004 [−0.003, +0.010] |
  | SE-600M alone | −0.004 [−0.009, +0.001] / −0.005 [−0.011, +0.002] | +0.009 [+0.004, +0.014] / +0.003 [−0.003, +0.009] | +0.001 [−0.003, +0.004] / −0.000 [−0.005, +0.003] |
  | Stack-Large alone | +0.001 [−0.007, +0.010] / +0.003 [−0.003, +0.010] | +0.008 [+0.003, +0.014] / +0.005 [−0.001, +0.012] | +0.004 [−0.003, +0.010] / +0.002 [−0.003, +0.008] |
  | EMBER alone | −0.008 [−0.013, −0.002] / −0.003 [−0.011, +0.006] | +0.001 [−0.001, +0.002] / +0.001 [−0.002, +0.004] | +0.000 [−0.001, +0.002] / −0.000 [−0.002, +0.001] |
  | Tx1-3B alone with EMBER's gene vectors | −0.004 [−0.012, +0.004] / −0.002 [−0.007, +0.003] | +0.003 [−0.001, +0.007] / +0.004 [−0.001, +0.009] | +0.001 [−0.003, +0.005] / +0.001 [−0.002, +0.004] |

  Against the default, the two Stack-Large arms are +0.002 [−0.014, +0.017] / +0.003 [−0.011, +0.015] (centred)
  and +0.004 [−0.010, +0.018] / +0.003 [−0.012, +0.017] (two parts).
- **Readings of the line part** (three seeds; held-out lines validation / test):
  - *Centred head, score minus `s_pair` (the `mean_input` control):* SE-600M −0.004 [−0.007, −0.002] / −0.003
    [−0.005, −0.001]; Stack-Large −0.000 [−0.002, +0.003] / +0.000 [−0.003, +0.004]; EMBER alone +0.000 [−0.002,
    +0.002] / −0.002 [−0.003, −0.000]; with EMBER's gene vectors −0.000 [−0.003, +0.003] / +0.000 [−0.002, +0.004].
    On the 80 training lines: +0.008, +0.015, +0.002, +0.014 (Tx1-3B alone +0.016). The share of the variance of
    $\Delta s$ inside a line that is the same on five inputs: 0.23 / 0.33, 0.11 / 0.06, 0.14 / 0.12, 0.14 / 0.11
    (Tx1-3B alone 0.13 / 0.07). $\lVert r \rVert / \lVert w \rVert$: 0.22 to 0.84.
  - *Head in two parts, score minus the score without cells (here equal to `mean_input`, except with EMBER's gene
    vectors):* SE-600M +0.021 [+0.013, +0.030] / +0.008 [+0.001, +0.015]; Stack-Large +0.009 [+0.003, +0.015] /
    +0.006 [+0.000, +0.010]; EMBER alone +0.002 [−0.000, +0.003] / +0.000 [−0.001, +0.001]; with EMBER's gene
    vectors +0.019 [+0.012, +0.027] / +0.014 [+0.007, +0.021] (Tx1-3B alone +0.007 / +0.002). The share of
    $\Delta s$ that is the same on five inputs: 0.54 / 0.63, 0.25 / 0.24, 0.25 / 0.25, 0.67 / 0.65 (Tx1-3B alone
    0.24 / 0.24). $\lVert w_d \rVert / \lVert w_p \rVert$: 1.19 to 4.24.
  - *Every arm:* `line_dependence` 0.92 to 1.00 (EMBER alone 0.996 to 0.999); the line part of GeneEffect in the
    trained model −0.02 to 0.07 (per seed); the chosen phase is 1 in every run.
  - *Late fusion* of two encoders on one head minus the two-seed means of the two arms: −0.002 to +0.002 on
    validation and on test for every pair (centred and two parts). On the centred head the rank correlation of two
    runs in a line is 0.68 to 0.76 for two encoders and 0.65 to 0.77 for two seeds of one arm.
- **Nonlinear probe** (H20 `outputs/inspect/code/encoder_line_part_nonlinear.py`, written and run by an Opus
  subagent from a fixed brief, read here; `outputs/inspect/encoders/line_part_nonlinear.{json,log}`). The line part
  of GeneEffect read from each line's mean cell embedding by a linear kernel ridge (the probe of §18; it gives back
  `line_part.json` to 1e-5), an RBF kernel ridge (bandwidth `1 / (c · median squared distance)`, `c` 0.25 to 16)
  and a one-hidden-layer MLP (256 or 512 units, GELU, dropout, weight decay, three seeds, the epoch chosen by the
  validation measure). Two designs: fit on the 928 fit lines and read on the SL lines (every choice on the 12
  validation lines); and five folds of deposits on the 415 single-cell training lines with GeneEffect (the lines
  and folds of the cell-set probe; choices on an inner split by deposit; 17,609 genes). Fit → SL lines
  (validation / test):

  | Input | Linear ridge | RBF ridge | MLP |
  | --- | ---: | ---: | ---: |
  | Expression row of the line | 0.178 / 0.161 | 0.179 / 0.162 | 0.218 / 0.137 |
  | Tx1-3B | 0.126 / 0.157 | 0.127 / 0.150 | 0.154 / 0.164 |
  | SE-600M, `[CLS]` | 0.163 / 0.158 | 0.163 / 0.154 | 0.192 / 0.151 |
  | SE-600M, `[CLS]` and the dataset part | 0.167 / 0.152 | 0.166 / 0.156 | 0.194 / 0.146 |
  | Stack-Large | 0.139 / 0.125 | 0.140 / 0.119 | 0.159 / 0.097 |
  | EMBER, cells | 0.122 / 0.092 | 0.104 / 0.112 | 0.135 / 0.111 |

  Folds (mean over lines; nonlinear minus linear, paired line bootstrap):

  | Input | Linear | RBF minus linear | MLP minus linear |
  | --- | ---: | ---: | ---: |
  | Expression row (413 lines) | 0.109 | −0.002 [−0.002, −0.001] | −0.004 [−0.007, −0.000] |
  | Tx1-3B | 0.100 | −0.001 [−0.002, −0.000] | −0.004 [−0.009, +0.002] |
  | SE-600M, `[CLS]` | 0.097 | −0.001 [−0.002, −0.000] | +0.001 [−0.004, +0.006] |
  | SE-600M, `[CLS]` and the dataset part | 0.101 | −0.002 [−0.003, −0.001] | −0.001 [−0.005, +0.004] |
  | Stack-Large | 0.092 | +0.001 [+0.000, +0.002] | −0.007 [−0.012, −0.003] |
  | EMBER, cells | 0.058 | −0.002 [−0.004, +0.002] | +0.005 [+0.001, +0.009] |

  The MLP's validation numbers above are chosen on the same 12 lines and are high by selection; read the MLP on
  test and in the folds.
- **What the record shows.**
  1. *No encoder is above Tx1-3B alone on either head on validation*, the rule that compares arms (§3). Stack-Large
     on the centred head is above it on the 16 test lines (+0.008 [+0.004, +0.012]) and not on validation (+0.002
     [−0.005, +0.008]); its score minus `s_pair` is 0.000, so the gain is in the pair part, not in the line. No arm
     differs from the default.
  2. *Neither head makes an encoder use the line.* The own score is not above the mean score on four other lines'
     inputs in any arm (−0.003 to +0.004). On the head in two parts the score with cells is above the score without
     them (SE-600M +0.021 on validation), and that gain is the same with another line's cells: a term that any
     line's cells give, as §16 found for Tx1-3B (0.54 to 0.67 of $\Delta s$ is the same on five inputs for SE-600M
     and for EMBER's gene vectors). On the centred head the line part is a memory of the training lines, as in §17.
  3. *The encoders make the same errors on every head* (late fusion −0.002 to +0.002 against a two-seed mean).
  4. *There is no nonlinear line part that the linear probe misses.* In the folds the RBF ridge and the MLP are at
     or below the linear ridge for every input (largest gains +0.001 and +0.005, Stack-Large and EMBER, the weakest
     input); on test the RBF ridge is within 0.007 of it and the MLP gains only for EMBER (+0.019) and Tx1-3B
     (+0.007), neither of which holds in the folds. No input is above the expression row with a linear ridge.
- **Reading.** The result of §18 holds on the heads of Gates 4 and 5 and with a nonlinear reader of the input: the
  frozen encoder is not the limit, and neither head gives the line a use in held-out lines. The base stays the
  default; the next direction is the user's decision.
- **Limits.** One layout of the basal read (the mean cell embedding with the conditional adapter); frozen encoders;
  the MLP grid has 12 configurations of one hidden layer; the inner split of a fold holds one large deposit; the 5
  test lines without measured GeneEffect decide nothing (§3).

### 18.2 The default since 2026-12-06: Stack-Large alone with the pair head in two parts

The user's decision of 2026-12-06: the default is Stack-Large alone with the pair head in two parts
(`configs/sl/encoder_stack_decoupled.yaml`, run ids `encoder_stack_decoupled_seed{0,1,2}_encoders_decoupled`). It has
the Tx1-alone layout of §9 (no basal mean token; the mean cell embedding with the wider map, the pseudo-cells of the
bulk-only lines, the conditional adapter) with the frozen Stack-Large cell embeddings of §18, and the head of §16 at
the fixed reference input of §17. Of the three Stack-Large arms it has the highest validation mean of the four
metrics (linear head 0.532, centred 0.538, two parts 0.540).

| Model (three seeds) | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
| --- | ---: | ---: | ---: |
| Default: Stack-Large alone, head in two parts | **0.540** | **0.536** | 0.493 |
| The best Tx1-3B model: Tx1-3B alone, head in two parts | 0.539 | 0.533 | 0.497 |
| Earlier default (`head_linear`: Tx1-3B basal cell tokens, linear head) | 0.536 | 0.533 | **0.512** |

| Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | **0.325** | 0.795 | **0.535** | **0.490** | 0.299 | 0.779 | 0.458 | 0.438 |
| The best Tx1-3B model | **0.325** | 0.797 | 0.525 | 0.487 | 0.297 | 0.788 | 0.465 | 0.437 |
| Earlier default | 0.314 | **0.804** | 0.531 | 0.484 | **0.302** | **0.808** | **0.481** | **0.458** |

The default minus the earlier default, validation / 16 test lines: +0.004 [−0.010, +0.018] / +0.003 [−0.012, +0.017];
minus the best Tx1-3B model: +0.001 [−0.007, +0.010] / +0.003 [−0.003, +0.010]. No interval excludes 0: the three
models are equal by the record, and the choice is the user's. The default does not use its own line (§18.1: own score
minus the mean score on four other lines' inputs: −0.003 to +0.004 over the arms of §18.1). Later studies take it as the base; the records of
§5 to §18.1 keep "the default" for `head_linear`.

**The default with the Cellosaurus text** (2026-12-06, `configs/sl/encoder_stack_decoupled_text.yaml`, the text read by
a conditional adapter on each gene vector in a second part of stage one, as in `head_decoupled_tx1_text.yaml`; run ids
`encoder_stack_decoupled_text_seed{0,1,2}_text`; report `configs/sl/late_fusion_stack_text.yaml`, H20
`outputs/sl/late_fusion/late_fusion_stack_text_seeds012/`): 0.537 / 0.531 / 0.489; on the 16 test lines nAUPRC 0.315,
AUROC 0.795, recall 0.530, NDCG 0.483; on the 5, 0.286 / 0.774 / 0.463 / 0.434. Minus the default, validation / 16
test lines: −0.003 [−0.007, +0.002] / −0.006 [−0.014, +0.001]. The text adds nothing, as on Tx1-3B alone (§16) and on
the earlier default (§11). Two seeds of it agree at 0.675 / 0.722 in a line, as two seeds of the default (0.676 / 0.734).

## 19. Second-order identification: line × pair structure from the stage-one fit lines (2026-12-06)

Design (local, trimmed to a record on 2026-12-10; its plan was removed): `docs/specs/2026-12-06-sl-second-order-identification-design.md`.
The question: the 80 training lines cannot teach
which pairs change with the line, so can structure that is estimated on the 928 stage-one fit lines enter
the pair score through a few scalars? The seam is `model.pair_channels` (`src/model/sl_embedding.py`,
`src/experiments/sl/embedding.py`): a named cache of line × pair values, each pair centred on its mean over the
centring lines and each column divided by one SD, read by a linear term without a bias that starts at 0, in its own
optimiser group (`weight_decay` of the config). The reference input reads 0 in every channel, an other-line control
reads the other line's table, and a config with `pair_channels: {}` gives the scores of before (checked: every
score table of the re-trained default equals the run of §18.2 at each seed). The caches are written by
`sl-second-order` (`src/experiments/sl/second_order.py`, `configs/sl/second_order.yaml`;
[card](data/gene-in-line-features.md)). On 2026-12-09 the first forms of the channels (§19.1–§19.2: the reporter, coverage,
Hallmark, DNA partner-loss and low-rank natural-loss steps) and their arm and report configs were removed, and the
Revision 2 code was merged into `second_order.py`; read the removed code with `git show ddc21b4:<path>`. Codex review of the first wave's code against the design (`ee84f34..a53760f`): no finding; of the second wave: §19.2.

**Admission of an arm** (design §2): on validation, arm minus the default has a 95% interval above 0 in the mean of
the four metrics, or in the use of the own line (the metrics of the own score minus those of the mean score on four other lines' inputs) with a point
estimate of arm minus the default of 0 or above in the mean of the four. The next step is the user's decision.

### 19.1 Reporter channels (first wave)

- **Channels.** For each of the 951,519 pair keys, the reporter genes are selective genes that are not
  the pair and not its paralogs: the genes that share a complex with the two genes (weight 1; with one gene, weight
  0.5, only when no gene shares with the two), and the at most 10 genes whose GeneEffect has a Pearson correlation of
  0.20 or above with one gene of the pair over the fit lines that lost the other (15 lines or more; a gene is lost
  with a damaging mutation, a deep copy-number loss, or an expression in the lowest 15% and below 1.0). The channel
  holds two scalars of the scored line: the weighted mean and the minimum of the reporters' GeneEffect residuals,
  with the sign changed. The residuals come from three sources: the bridged linear expression model, a ridge on the
  mean Stack-Large cell embedding (fit lines out of fold in 5 patient folds; per-line Spearman over the selective
  genes on the fit / validation / test lines: linear 0.178 /
  0.184 / 0.185, ridge
  0.143 / 0.186 /
  0.170), and the measured values (a diagnostic: it reads the GeneEffect of the
  scored line, is 0 on the 26 benchmark lines without
  measured GeneEffect, and is never a candidate). The gated arm adds one scalar: the linear mean × (1 − the share of
  the other paralogs of the pair that the line expresses). 91.0% of the
  pair keys have a reporter (98.3% of the
  8,283 with an SL call and a non-SL call among the training lines).
- **Runs.** The default and four arms at seeds 0 to 2 (`<config>_seed{0,1,2}_idgap_w1`, 15 runs, none failed; H20
  worktree `/2023533015/VCC_Project_second_order`, code `e014066`); reports
  `outputs/sl/late_fusion/late_fusion_idgap_w1_seeds012_meanscore/` (`configs/sl/late_fusion_idgap_w1.yaml`, with
  `other_lines: 4`, code `5cdf5e6`) and `outputs/sl/benchmark_baselines/benchmark_idgap_w1_seeds012_meanscore/` (code `fbce539`). Local record:
  `results/sl_idgap_w1/summary.html`.
- **Results** (mean of three seeds; mean of the four metrics):

  | Model | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.540 | 0.536 | 0.493 |
  | Reporter channel, Stack-Large ridge residuals (`idgap_reporter_stack`) | 0.545 | 0.535 | 0.498 |
  | Reporter channel, bridged linear residuals (`idgap_reporter_linear`) | 0.538 | 0.535 | 0.491 |
  | Reporter channel, bridged linear residuals, with the paralog gate (`idgap_reporter_linear_gated`) | 0.538 | 0.535 | 0.492 |
  | Diagnostic: reporter channel, measured GeneEffect residuals (`idgap_reporter_oracle`) | 0.545 | 0.532 | 0.498 |

  | Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.325 | 0.795 | 0.535 | 0.490 | 0.299 | 0.779 | 0.458 | 0.438 |
  | Reporter channel, Stack-Large ridge residuals | 0.329 | 0.795 | 0.528 | 0.490 | 0.307 | 0.780 | 0.461 | 0.443 |
  | Reporter channel, bridged linear residuals | 0.325 | 0.795 | 0.532 | 0.488 | 0.298 | 0.780 | 0.452 | 0.434 |
  | Reporter channel, bridged linear residuals, with the paralog gate | 0.325 | 0.795 | 0.533 | 0.488 | 0.299 | 0.780 | 0.455 | 0.435 |
  | Diagnostic: reporter channel, measured GeneEffect residuals | 0.325 | 0.794 | 0.524 | 0.485 | 0.307 | 0.782 | 0.462 | 0.441 |

  Paired line bootstrap, validation / 16 test lines:

  Use of the own line: a run's mean of the four metrics minus that of the mean score of the same run on four other
  lines' inputs (the control of §18.1).

  | Model | Minus the default, mean of the four | Use of the own line | Use of the own line, minus the default |
  | --- | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | | +0.004 [−0.003, +0.010] / +0.002 [−0.003, +0.008] | |
  | Reporter channel, Stack-Large ridge residuals | +0.005 [+0.000, +0.010] / −0.001 [−0.006, +0.004] | +0.004 [−0.003, +0.011] / +0.002 [−0.003, +0.009] | +0.000 [−0.002, +0.002] / −0.000 [−0.003, +0.003] |
  | Reporter channel, bridged linear residuals | −0.002 [−0.005, +0.000] / −0.001 [−0.003, +0.000] | +0.002 [−0.004, +0.007] / +0.001 [−0.004, +0.005] | −0.002 [−0.005, +0.000] / −0.001 [−0.003, +0.001] |
  | Reporter channel, bridged linear residuals, with the paralog gate | −0.002 [−0.004, −0.000] / −0.001 [−0.003, +0.001] | +0.001 [−0.005, +0.007] / +0.002 [−0.003, +0.005] | −0.003 [−0.005, −0.001] / −0.001 [−0.003, +0.002] |
  | Diagnostic: reporter channel, measured GeneEffect residuals | +0.005 [−0.000, +0.010] / −0.004 [−0.009, +0.001] | +0.005 [+0.000, +0.011] / +0.003 [−0.003, +0.009] | +0.002 [−0.001, +0.005] / +0.001 [−0.005, +0.005] |

  Held-out cross-line ordering on the raw score, mean of three seeds (each seed):

  | Model | Validation | Test |
  | --- | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.605 (0.640, 0.641, 0.533) | 0.500 (0.477, 0.432, 0.592) |
  | Reporter channel, Stack-Large ridge residuals | 0.597 (0.630, 0.639, 0.521) | 0.484 (0.484, 0.427, 0.542) |
  | Reporter channel, bridged linear residuals | 0.625 (0.644, 0.639, 0.592) | 0.474 (0.456, 0.424, 0.542) |
  | Reporter channel, bridged linear residuals, with the paralog gate | 0.624 (0.643, 0.639, 0.589) | 0.476 (0.457, 0.427, 0.543) |
  | Diagnostic: reporter channel, measured GeneEffect residuals | 0.590 (0.640, 0.627, 0.502) | 0.494 (0.471, 0.454, 0.556) |

- **Reading.**
  1. *No reporter arm raises SL in held-out lines.* On the 16 test lines every arm is at or below the default.
  2. *One arm passes the admission rule by a small margin and does not hold on test.* The Stack-Large ridge arm is
     +0.005 [+0.000, +0.010] on validation and −0.001 [−0.006, +0.004] on test. The two arms on the linear
     residuals are below the default on validation.
  3. *The ceiling of this channel is low.* With the measured GeneEffect of the reporters in the scored line the gain
     is +0.005 [−0.000, +0.010] / −0.004 [−0.009, +0.001]: a better stage-one reader cannot make this channel useful.
  4. *The model reads the channels and the score does not follow the line more.* Every channel weight leaves 0 with
     one sign at each seed (the mean scalar: +0.06 to +0.14), and no reporter arm uses its own line more than the
     default (−0.003 to +0.000 on validation, −0.001 to −0.000 on test).
  5. *The default does not use its own line* (+0.004 [−0.003, +0.010] / +0.002 [−0.003, +0.008], equal to §18.1). The
     first report of this study gave +0.011 / +0.010 because `late_fusion` then took the mean of the metrics of the
     four other-line scores; it now takes the metrics of their mean score, the control of §18.1, and the mean score of
     four inputs is an ensemble that gains about +0.007. The harness's `scorer_means` (the `_other_lines` rows) takes
     the same mean score since `fbce539`, and its run of this study equals `late_fusion` for every arm; harness
     reports before it (§5 to §18) hold the mean of the metrics, which is up to about +0.007 higher.

### 19.2 Natural loss, one Hallmark scalar and DNA partner loss (second wave)

- **Channels** (design §5 Wave 2; coverage from `coverage.json`: a gene of the pair is lost in 10 fit lines or more
  for 76.0% of the pair keys, the two genes are in one Hallmark set for 1.3%, and DNA changes the partner-loss value
  on 9.7% of the benchmark rows).
  - *Natural loss* (`natloss_lowrank_stack`, one scalar, `--steps natloss`, GPU). A shared model
    β(A, B) = W [u_A; u_B; u_A ⊙ u_B] (W without a bias, rank 8; u from a `GeneEncoder` of width 64 on the frozen gene
    sources) is fitted on 105,650,271 examples: 787,716 directed pairs (A, B) from the paralogs, the complexes and
    the benchmark, with A lost in 10 fit lines or more (14,913 genes) and B selective, in each fit line that lost A.
    The target is the out-of-fold GeneEffect residual of B (measured minus the linear expression model), centred over
    the lines that lost A. The prediction is ⟨β(A, B), h_c⟩, with h_c the 8 principal components of the mean
    Stack-Large cell embedding, fitted on the fit lines. Early stop on fold 0 of 10 patient-grouped folds of the
    fit lines (91 lines, 11,425,755 examples). The channel is the mean of the two orders on a combinatorial key and
    A = the anchor on an anchor key (0 for a drug anchor). The cache check (telemetry): on the holdout, the MSE is
    1.0036 times that of a prediction of 0, Pearson 0.0280, Spearman 0.0081 (best epoch 4 of 7); the control with the
    pairs permuted between the training examples: 1.0001, 0.0017, −0.0008 (best epoch 1 of 4).
  - *Hallmark* (`hallmark_both`, one scalar, `--steps hallmark`). The mean, over the Hallmark sets that hold both
    genes, of the set's activity in the line (the mean of the scaled expression of its genes, mean 0 and SD 1 on the
    fit lines; 50 sets). 12,398 pair keys have a shared set; the other 939,121 read 0.
  - *DNA partner loss* (`dna_partner_loss`, two scalars, `--steps dna_partner_loss`). The share of the other
    paralogs of the two genes that the line loses (damaging mutation, deep copy-number loss or silencing; silencing
    alone in a line without DNA data) and whether it loses all of them; 0 for a pair without other paralogs.
  - The natural-loss and Hallmark values are centred for each pair on the 928 fit lines, the DNA values on the 80
    SL training lines. Each arm is the default with one `model.pair_channels` entry (`weight_decay: 0.05`).
- **Runs.** Three arms at seeds 0 to 2 (`idgap_natloss_lowrank_stack`, `idgap_pathway_hallmark1`,
  `idgap_dna_partner_loss`; `<config>_seed{0,1,2}_idgap_w2`, 9 runs, none failed; H20 worktree
  `/2023533015/VCC_Project_second_order`, code `d6af13b`, the Hallmark and DNA caches at `ae2a4a3`); the base is the
  default's runs of §19.1. Reports `outputs/sl/late_fusion/late_fusion_idgap_w2_seeds012/`
  (`configs/sl/late_fusion_idgap_w2.yaml`) and `outputs/sl/benchmark_baselines/benchmark_idgap_w2_seeds012/`
  (`configs/sl/benchmark_idgap_w2.yaml`); the two give the same use of the own line to six decimals in every cell.
  Codex review of `9403e1d..1c73a31` against the design: one finding, confirmed and fixed in `d6af13b` (the
  natural-loss model read the gene sources on the data's gene axis, not on the definitions' axis; on the real data
  the two axes are the same 17,787 genes, and the first natural-loss build was stopped before it wrote a cache).
  Local record: `results/sl_idgap_w2/summary.html`.
- **Results** (mean of three seeds; mean of the four metrics):

  | Model | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.540 | 0.536 | 0.493 |
  | Natural-loss low-rank channel (`idgap_natloss_lowrank_stack`) | 0.541 | 0.536 | 0.493 |
  | One Hallmark scalar (`idgap_pathway_hallmark1`) | 0.540 | 0.537 | 0.494 |
  | DNA partner loss (`idgap_dna_partner_loss`) | 0.541 | 0.536 | 0.493 |

  | Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.325 | 0.795 | 0.535 | 0.490 | 0.299 | 0.779 | 0.458 | 0.438 |
  | Natural-loss low-rank channel | 0.325 | 0.794 | 0.536 | 0.489 | 0.300 | 0.779 | 0.457 | 0.437 |
  | One Hallmark scalar | 0.325 | 0.795 | 0.536 | 0.490 | 0.299 | 0.779 | 0.459 | 0.438 |
  | DNA partner loss | 0.325 | 0.795 | 0.535 | 0.489 | 0.299 | 0.779 | 0.457 | 0.437 |

  Paired line bootstrap, validation / 16 test lines (use of the own line as in §19.1):

  | Model | Minus the default, mean of the four | Use of the own line | Use of the own line, minus the default |
  | --- | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | | +0.004 [−0.003, +0.010] / +0.002 [−0.003, +0.008] | |
  | Natural-loss low-rank channel | +0.001 [−0.001, +0.003] / −0.000 [−0.003, +0.002] | +0.005 [−0.002, +0.012] / +0.004 [−0.002, +0.009] | +0.002 [−0.000, +0.003] / +0.001 [−0.001, +0.003] |
  | One Hallmark scalar | +0.000 [−0.000, +0.001] / +0.000 [−0.000, +0.001] | +0.004 [−0.003, +0.010] / +0.003 [−0.003, +0.008] | +0.000 [−0.001, +0.001] / +0.000 [−0.001, +0.001] |
  | DNA partner loss | +0.001 [−0.000, +0.001] / −0.000 [−0.001, +0.000] | +0.005 [−0.001, +0.011] / +0.003 [−0.003, +0.008] | +0.001 [−0.000, +0.002] / +0.000 [−0.001, +0.001] |

  Held-out cross-line ordering on the raw score, mean of three seeds (each seed):

  | Model | Validation | Test |
  | --- | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.605 (0.640, 0.641, 0.533) | 0.500 (0.477, 0.432, 0.592) |
  | Natural-loss low-rank channel | 0.586 (0.579, 0.631, 0.549) | 0.507 (0.484, 0.440, 0.596) |
  | One Hallmark scalar | 0.603 (0.640, 0.640, 0.529) | 0.500 (0.475, 0.434, 0.592) |
  | DNA partner loss | 0.598 (0.631, 0.638, 0.525) | 0.497 (0.463, 0.432, 0.596) |

  Trained channel weights, seeds 0, 1, 2: natural loss −0.064, −0.083, −0.089; Hallmark −0.054, −0.098, −0.090;
  DNA partner loss, share lost +0.056, +0.049, +0.068, all lost −0.051, −0.028, −0.044.
- **Reading.**
  1. *No arm passes the admission rule.* On validation no interval of arm minus the default is above 0. The two
     nearest are the use of the own line minus the default of the natural-loss arm (+0.0015 [−0.00003, +0.0032]) and
     of the DNA arm (+0.0010 [−0.00002, +0.0022]). On the 16 test lines every arm is within 0.001 of the default.
     With the one first-wave arm that passed (§19.1), one arm passes in two waves; the design skips the combined arm
     when fewer than two pass. The combined arm and the third wave are not run; the next step is the user's decision.
  2. *The model reads each channel and the score changes little.* Each weight leaves 0 with one sign at the three
     seeds. The agreement of an arm with the default over the nine pairs of seeds (0.82 on test) is above that of
     two seeds of one arm (0.73): at the same seed an arm ranks almost as the default does.
  3. *Natural loss* (reading rule of the design): the holdout correlation is above that of the shuffled control, so
     the coefficients are not noise and they do not transfer to the screens. The signal that they hold is very
     small: r² below 0.001, an MSE above that of a prediction of 0, and a holdout loss that is flat over the epochs
     (0.938 to 0.940).
  4. *Hallmark* (reading rule of the design): one weight gives the 50 sets one sign, so effects of opposite sign
     cancel. This null closes the one-scalar form only, not pathway states; 1.3% of the pair keys have a shared set.
  5. *DNA partner loss*: the default already reads the other paralogs' expression and silencing (`pair_in_line`).
     The two weights have opposite signs at each seed, and the score does not change.
  6. *No arm uses its own line more than the default* (+0.000 to +0.002 on validation, +0.000 to +0.001 on test).

### 19.3 Revision 2: clean stratified reporters (Wave 1R, 2026-12-07)

Revision 2 of the design (`docs/specs/2026-12-06-sl-second-order-identification-design.md`, Revision 2) repaired five
defects found in §19.1–§19.2: uncontrolled false positives in reporter discovery, pooling opposite SL mechanisms under
one scalar, non-contrastive natural-loss regression that confounded main effects with interactions, collinear DNA
scalars without Wave-1 coupling, and the 1.3%-coverage Hallmark scalar. Implementation in `src/experiments/sl/second_order_r2.py`
(re-exported from `second_order.py`, code `e659e56`, merged into `second_order.py` on 2026-12-09; Codex reviews of Tasks 1–2, 3, and 4 passed with no actionable findings).

- **Channels (`--steps reporters_v2`).** Exact Benjamini–Hochberg FDR at 0.05 over all selective genes (removing the
  single-gene co-complex fallback and raw `r >= 0.20` cutoff), combining co-complex genes shared with both pair members,
  928-line joint co-essentiality (`joint_928`), and FDR-controlled silenced-partner co-essentiality (`silenced_fdr`).
  Null-permutation check on 200 pairs: **0.1 false positives per pair** (`0.0` joint, `0.1` silenced, ~100× cleaner than
  §19.1). Real coverage (≥ 1 / ≥ 3 reporters): 62.9% / 47.8% across all 951,519 pair keys, 75.2% / 59.1% on the 8,283
  flipping training pairs, and 77.7% / 60.8% on the 19,250 `comb_paralog` pairs. Each residual source (`reporter_v2_stack`,
  `reporter_v2_linear`, and diagnostic `reporter_v2_measured`) is decomposed into three mutually exclusive mechanism
  columns (`comb_paralog`, `comb_other`, `anchor`), centred on the 928 fit lines and scaled per stratum.
- **Runs.** Three arms at seeds 0 to 2 (`idgap_w1r_reporter_{stack,linear,oracle}`, `<config>_seed{0,1,2}_idgap_w1r`, 9
  runs, 0 failed; H20 worktree `/2023533015/VCC_Project_second_order`, code `e659e56`); base is the Wave 1 default of
  §19.1. Reports: `outputs/sl/late_fusion/late_fusion_idgap_w1r_seeds012/` and
  `outputs/sl/benchmark_baselines/benchmark_idgap_w1r_seeds012/` (exact 6-decimal parity in `own − 4` across all cells).
  Local record: `results/sl_idgap_r2/summary.html`.
- **Results** (mean of three seeds; mean of the four metrics):

  | Model | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.540 | 0.536 | 0.493 |
  | Clean stratified reporter, Stack-Large ridge residuals (`idgap_w1r_reporter_stack`) | **0.544** | 0.536 | **0.499** |
  | Clean stratified reporter, bridged linear residuals (`idgap_w1r_reporter_linear`) | 0.540 | 0.535 | 0.491 |
  | Diagnostic: clean stratified reporter, measured GeneEffect residuals (`idgap_w1r_reporter_oracle`) | 0.542 | **0.538** | 0.493 |

  | Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.325 | 0.795 | 0.535 | 0.490 | 0.299 | 0.779 | 0.458 | 0.438 |
  | Clean stratified reporter, Stack-Large ridge residuals | **0.330** | 0.795 | 0.530 | 0.491 | **0.307** | 0.780 | **0.464** | **0.443** |
  | Clean stratified reporter, bridged linear residuals | 0.325 | 0.795 | 0.532 | 0.488 | 0.300 | **0.781** | 0.451 | 0.433 |
  | Diagnostic: clean stratified reporter, measured GeneEffect residuals | 0.327 | **0.796** | **0.537** | **0.492** | 0.298 | 0.779 | 0.459 | 0.437 |

  Paired line bootstrap, validation / 16 test lines:

  | Model | Minus the default, mean of the four | Use of the own line | Use of the own line, minus the default |
  | --- | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | | +0.004 [−0.003, +0.010] / +0.002 [−0.003, +0.008] | |
  | Clean stratified reporter, Stack-Large ridge residuals | +0.004 [+0.000, +0.008] / +0.000 [−0.005, +0.005] | +0.003 [−0.003, +0.010] / +0.004 [−0.004, +0.012] | −0.000 [−0.004, +0.003] / +0.001 [−0.003, +0.006] |
  | Clean stratified reporter, bridged linear residuals | −0.000 [−0.003, +0.002] / −0.001 [−0.003, +0.001] | +0.004 [−0.002, +0.011] / +0.004 [−0.002, +0.008] | +0.001 [−0.002, +0.003] / +0.001 [−0.001, +0.003] |
  | Diagnostic: clean stratified reporter, measured GeneEffect residuals | +0.002 [−0.000, +0.005] / +0.001 [−0.001, +0.004] | +0.005 [−0.003, +0.013] / +0.004 [−0.004, +0.012] | +0.001 [−0.002, +0.004] / +0.001 [−0.004, +0.007] |

  Held-out cross-line ordering on the raw score, mean of three seeds (each seed): default 0.605 (0.640, 0.641, 0.533) /
  0.500 (0.477, 0.432, 0.592); Stack-Large ridge 0.600 (0.622, 0.635, 0.545) / 0.480 (0.468, 0.432, 0.538); bridged
  linear 0.627 (0.631, 0.646, 0.604) / 0.473 (0.461, 0.431, 0.527); measured GeneEffect diagnostic 0.617 (0.642, 0.650,
  0.559) / 0.509 (0.480, 0.452, 0.594).

  Trained per-stratum channel weights (`[comb_paralog, comb_other, anchor]`, seeds 0, 1, 2): measured GeneEffect
  `[+0.233..+0.249, +0.160..+0.191, +0.033..+0.092]`; bridged linear `[+0.185..+0.234, +0.154..+0.180, +0.135..+0.150]`;
  Stack-Large ridge `[+0.168..+0.203, +0.110..+0.123, −0.183..−0.127]`.

- **Reading.**
  1. *Mechanism stratification exposed opposing signs and cleaned the oracle.* Stack-Large ridge reporters take strongly
     positive weights on combinatorial pairs (`+0.17..+0.20` paralogs, `+0.11..+0.12` other) and strongly negative weight
     on anchors (`−0.18..−0.13`), while measured GeneEffect reporters are monotonically ordered across strata (`+0.24 >
     +0.17 > +0.06`). Cleaning and stratifying removed the v1 oracle test drop (−0.004 → +0.001) and raised oracle
     cross-line ordering (0.590/0.494 → 0.617/0.509).
  2. *The true biological ceiling of single-gene GeneEffect reporters is ≤ +0.002 on held-out SL.* Even with clean
     FDR-controlled reporters and measured GeneEffect in the scored line, the test gain is +0.001 [−0.001, +0.004] and
     own-line use minus default is +0.001 [−0.004, +0.007].
  3. *Admission:* `idgap_w1r_reporter_stack` passes validation by a hairline (+0.00417 [+0.00008, +0.00828]) and does not
     replicate on the 16 test lines (+0.00020 [−0.00513, +0.00497], nAUPRC 0.330 vs 0.325, recall 0.530 vs 0.535);
     bridged linear does not pass.

### 19.4 Revision 2: contrastive natural loss and Wave-1-coupled DNA paralog loss (Wave 2R, 2026-12-07)

- **Channels.**
  - *Contrastive natural-loss interaction* (`natloss_contrast_v2`, 3 stratified columns, `--steps natloss_v2 --device cuda`).
    Fitted on 199,011,240 contrastive examples (237,994 directed pairs × 837 train lines; 91 holdout lines, 21,637,290
    examples) explicitly decomposing GeneEffect residuals into additive main effect `⟨α(B), h_c⟩`, pair shift `γ(A, B)`,
    and natural-loss interaction `loss_A × ⟨β(A, B), h_c⟩` (rank 16 Stack-Large states). Holdout cache check:
    `interaction_zero_ratio = 1.0071` (shuffled `1.0008`), `interaction_pearson = −0.0090` (shuffled `+0.0010`),
    `interaction_spearman = +0.0190` (shuffled `+0.0002`), `interaction_lost_pearson = −0.0209`, `best_epoch = 1` of 5
    (holdout MSE rises monotonically from 1.0170 to 1.0379).
  - *Wave-1-coupled DNA-gated paralog channel* (`dna_gated_v2_{stack,oracle}`, 2 non-collinear columns restricted to the
    19,250 `comb_paralog` pairs: `frac_other_lost` and `rep_mean × frac_other_lost`; 17,916 pairs with another paralog,
    14,948 with clean reporters, 13,972 coupled-eligible; `--steps dna_gated_v2`).
- **Runs.** Three arms at seeds 0 to 2 (`idgap_w2r_{natloss_contrast,dna_gated_stack,dna_gated_oracle}`,
  `<config>_seed{0,1,2}_idgap_w2r`, 9 runs, 0 failed; code `e659e56`); base is the Wave 1 default of §19.1. Reports:
  `outputs/sl/late_fusion/late_fusion_idgap_w2r_seeds012/` and
  `outputs/sl/benchmark_baselines/benchmark_idgap_w2r_seeds012/` (exact 6-decimal parity in `own − 4`). Local record:
  `results/sl_idgap_r2/summary.html`.
- **Results** (mean of three seeds; mean of the four metrics):

  | Model | Validation (17) | Test (16) | Test without measured GeneEffect (5) |
  | --- | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.540 | 0.536 | 0.493 |
  | Contrastive natural-loss interaction (`idgap_w2r_natloss_contrast`) | 0.540 | **0.537** | **0.495** |
  | DNA-gated paralog arm, clean Stack-Large reporters (`idgap_w2r_dna_gated_stack`) | **0.541** | **0.537** | 0.494 |
  | Diagnostic: DNA-gated paralog arm, measured GeneEffect reporters (`idgap_w2r_dna_gated_oracle`) | 0.540 | **0.537** | 0.493 |

  | Model | nAUPRC | AUROC | Recall | NDCG | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | 0.325 | 0.795 | 0.535 | 0.490 | 0.299 | 0.779 | 0.458 | 0.438 |
  | Contrastive natural-loss interaction | **0.326** | 0.795 | **0.536** | **0.491** | **0.302** | **0.780** | 0.458 | **0.439** |
  | DNA-gated paralog arm, clean Stack-Large reporters | **0.326** | 0.795 | **0.536** | **0.491** | 0.301 | 0.779 | **0.459** | **0.439** |
  | Diagnostic: DNA-gated paralog arm, measured GeneEffect reporters | **0.326** | 0.795 | **0.536** | **0.491** | 0.300 | 0.778 | 0.457 | 0.438 |

  Paired line bootstrap, validation / 16 test lines:

  | Model | Minus the default, mean of the four | Use of the own line | Use of the own line, minus the default |
  | --- | ---: | ---: | ---: |
  | Default: Stack-Large alone, head in two parts | | +0.004 [−0.003, +0.010] / +0.002 [−0.003, +0.008] | |
  | Contrastive natural-loss interaction | +0.000 [−0.000, +0.001] / +0.001 [−0.000, +0.002] | +0.004 [−0.002, +0.011] / +0.003 [−0.003, +0.008] | +0.000 [−0.001, +0.002] / +0.001 [−0.001, +0.002] |
  | DNA-gated paralog arm, clean Stack-Large reporters | +0.001 [−0.001, +0.002] / +0.001 [−0.001, +0.002] | +0.004 [−0.002, +0.011] / +0.002 [−0.003, +0.007] | +0.001 [−0.001, +0.002] / +0.000 [−0.001, +0.001] |
  | Diagnostic: DNA-gated paralog arm, measured GeneEffect reporters | +0.000 [−0.001, +0.001] / +0.001 [−0.001, +0.002] | +0.003 [−0.003, +0.010] / +0.003 [−0.004, +0.010] | −0.001 [−0.003, +0.002] / +0.001 [−0.004, +0.006] |

  Held-out cross-line ordering on the raw score, mean of three seeds (each seed): contrastive natural loss 0.607 (0.633,
  0.632, 0.556) / 0.501 (0.475, 0.431, 0.596); DNA-gated Stack 0.604 (0.631, 0.633, 0.547) / 0.509 (0.492, 0.434, 0.601);
  DNA-gated measured GeneEffect 0.608 (0.638, 0.640, 0.547) / 0.502 (0.471, 0.442, 0.593).

  Trained channel weights (seeds 0, 1, 2): contrastive natural loss `[+0.011/−0.018/−0.007, −0.042/−0.026/−0.039,
  +0.070/+0.018/+0.125]`; DNA-gated Stack `frac_other_lost` `+0.049, +0.055, +0.080`, coupled `rep_mean × frac_other_lost`
  `+0.193, +0.205, +0.240`; DNA-gated measured GeneEffect `frac_other_lost` `+0.035, +0.041, +0.064`, coupled
  `+0.167, +0.160, +0.200`.

- **Reading.**
  1. *No Wave 2R arm passes the admission rule.* Every validation and 16-line test 95% CI spans 0, and own-line use
     minus default is within −0.001 to +0.001 on both splits. Across Waves 1R and 2R, only one deployable arm
     (`idgap_w1r_reporter_stack`) passes validation; by the Revision 2 gate (< 2 passing arms), `idgap_combined_r2` is
     skipped and Wave 3 (dual-inhibitor drug supervision) is not started without user decision.
  2. *Contrastive natural-loss interaction is a definitive empirical null.* Once additive main effects and pair shifts
     are explicitly controlled, holdout interaction prediction is worse than 0 from epoch 1 (`MSE/zero = 1.0071`,
     `Pearson = −0.0090`), closing the DepMap natural-loss interaction route.
  3. *Wave-1-coupled DNA paralog loss recovers a clean interaction weight but has a 2.0% coverage ceiling.* Removing the
     collinear `all_other_lost` column eliminated the v1 sign cancellation: both Stack and Oracle arms put 3–4× larger
     positive weight on `rep_mean × frac_other_lost` (`+0.19..+0.24` and `+0.16..+0.20`) than on standalone
     `frac_other_lost` (`+0.04..+0.08`). Because `comb_paralog` covers only 19,250 of 951,519 pair keys (2.0%), even
     the clean oracle lifts the benchmark-wide test score by only +0.001.

### 19.5 Synthesis and first-principles verdict (Waves 1–2 and Revision 2, 2026-12-08)

Exploratory test-set stratum diagnostic from the Revision 2 benchmark harnesses (`benchmark_idgap_w1r_seeds012`,
`benchmark_idgap_w2r_seeds012`, 3-seed mean of four metrics on 16 test lines; not a selection metric):

| Model | All test (16) | With GeneEffect (11) | Seen flip (mean / AUROC) | New pair (mean / nAUPRC) |
| --- | ---: | ---: | ---: | ---: |
| Default: Stack-Large alone, head in two parts | 0.536 | 0.556 | 0.126 / 0.233 | 0.398 / 0.193 |
| Wave 1R: Clean stratified reporter, Stack-Large ridge | 0.536 | 0.554 | 0.124 / 0.233 | **0.413** / **0.206** |
| Wave 1R: Clean stratified reporter, bridged linear | 0.535 | 0.555 | **0.131** / 0.231 | 0.387 / 0.188 |
| Wave 1R Diagnostic: Clean stratified reporter, measured GeneEffect | **0.538** | **0.558** | 0.129 / 0.233 | 0.401 / 0.194 |
| Wave 2R: Contrastive natural-loss interaction | 0.537 | 0.556 | 0.127 / 0.233 | 0.402 / 0.200 |
| Wave 2R: DNA-gated paralog arm, clean Stack-Large reporters | 0.537 | 0.556 | 0.129 / 0.232 | 0.404 / 0.197 |
| Wave 2R Diagnostic: DNA-gated paralog arm, measured GeneEffect | 0.537 | 0.557 | 0.127 / 0.233 | 0.397 / 0.191 |

What the two diagnostics with measured GeneEffect (the Oracles) and the contrastive holdout show. Wording corrected on
2026-12-10: this item said "confirmed non-first-order mechanisms"; the numbers are the same, and none of them is a
held-out interval above 0.

1. **Patterns in the trained weights (a fit on the training lines; no held-out interval is above 0):**
   - *Third-party pathway/complex reporters:* excluding $A$, $B$, and their paralogs, clean measured reporters learn
     positive weights of one sign at three seeds. The test score moves `0.536 → 0.538` (+0.001 [−0.001, +0.004], §19.3)
     and the held-out cross-line ordering `0.605/0.500 → 0.617/0.509`, inside the spread of the seeds (§19.3). This does
     not establish a second-order signal in held-out lines.
   - *The weights differ by mechanism:* Oracle weights order monotonically across mechanisms (`comb_paralog` +0.24
     > `comb_other` +0.17 > `anchor` +0.06), and deployable Stack reporters flip sign on `anchor` (`−0.18..−0.13`) vs
     combinatorial pairs (`+0.11..+0.20`).
   - *The product term for paralog loss has the larger weight:* `rep_mean × frac_other_lost` receives 3.5–3.7× the
     weight of standalone DNA partner loss (`+0.16..+0.20` vs `+0.04..+0.06` Oracle; `+0.19..+0.24` vs `+0.05..+0.08`
     Stack) with zero sign cancellation. The arm's test gain is +0.001 [−0.001, +0.002] (§19.4).
   - *Multiple-testing control (BH-FDR) and stratification:* removing false positives (~10 → 0.1 FP/pair) and
     stratifying moved the Oracle on test from `−0.004` (cross-line ordering `0.590/0.494`) to `+0.001`
     (`0.617/0.509`); both intervals hold 0.
2. **Falsified hypotheses and structural limits:**
   - *Observational natural-loss in DepMap does not identify third-order `(A, B, c)` interactions:* once additive main
     effects are separated, holdout interaction prediction fails from epoch 1 (`MSE/zero = 1.0071`, `Pearson = −0.0090`),
     closing this route.
   - *Steady-state single-gene proxies have a ≤ +0.002 ceiling on held-out SL:* even zero-noise Oracle reporters move
     `seen_flip` only `0.126 → 0.129` (default `seen_flip` AUROC is `0.233`, dominated by pair-prior memorization of
     training majority labels) because post-perturbation epistasis is largely silent under intact single-gene screens.
3. **Gate status:** `idgap_combined_r2` is skipped (< 2 deployable arms passed validation), Wave 3 (dual-inhibitor drug
   supervision) is not started, and the default remains Stack-Large alone with the two-part head (§18.2). Next direction
   is the user's decision.

## 20. Root-cause improvement plan: the objective, a pair lookup and the line draw (2026-12-09)

The plan (`docs/specs/2026-12-09-sl-root-cause-improvement-design.md`, local; approved by the user on 2026-12-09)
replaces the second-order pretraining design. Its diagnostic on the validation and training lines (the default's
scores, one weight added, harness metrics): the same study's training rows add +0.029 as the training SL fraction,
+0.037 as the mean continuous score and +0.043 as both; 65% to 75% of the validation SL rows of the studies with
training labels are on pairs that most training lines do not call SL, and no lookup moves them. Nine arms on the
default and their combination (`configs/sl/rootcause_*.yaml`, each the default with one change; three seeds, `--tag rootcause`; code
`src/experiments/sl/row_values.py` and `embedding.py`):

- **Soft target** (`stage_two.soft_target: {not_called: [[0.9, 0.0], [1.0, 0.5]], called: [[0.0, 1.0]]}`; the form of the key since §20.4). The pair loss of a not-called training row has
  the target `cap` times the ramp of its oriented continuous score (robust z in the screen, with the sign that puts
  the screen's called rows high) among the not-called rows of its screen, from the 90th percentile to the top. A called row
  keeps 1. The draws, the benchmark labels and the metrics do not change.
- **Mining of hard rows** (`stage_two.mining: {pool, beta, warmup_epochs, scope}`; online hard example mining,
  Shrivastava 2016). `scope: not_called` keeps the class balance: half of a line's rows are called rows drawn as before;
  the other half are the rows with the largest `beta × loss + Gumbel noise` of a pool of `pool` times as many
  not-called rows, drawn without repeats at the benchmark's rates and scored by the current model without gradients.
  `beta: .inf` takes the top rows. `beta` rises from 0 over the warm-up epochs of each phase. A line with no more
  not-called rows than that half has no mining: its draw is the default's (19 of the 80 training lines). `scope: every_row` is
  the paper's form: a pool drawn evenly over the line's rows, the top rows by loss, no class ratio. Four configs: the
  soft target with `beta` 1 and with the top rows, the 0/1 target with `beta` 1, and the paper's form. Each epoch of
  the history reports what the mined rows are (near misses, their pairs' SL fraction in the study's other training
  lines, the share of each study).
- **Pair lookup** (`model.pair_lookup: {by_study, weight_decay}`). A zero-start linear term on what the other training
  lines say of the row's pair: its SL fraction, its mean oriented score and a flag, over every study; with `by_study`,
  also over the row's own study, with weights of their own for combinatorial paralog pairs, other combinatorial pairs
  and anchor pairs. A training row never reads its own line; a held-out row reads the training lines only. With
  `by_study` the model reads the study of a row's screen (the user's decision of 2026-12-09).
- **GeneEffect weight** (`stage_two.geneeffect_weights: [1.0, 0.1, 0.0]`): one whole-model phase for each weight;
  validation chooses.
- **Combination** (`rootcause_combined`): the pair lookup by study with the soft target and the mining at `beta` 1,
  the lookup and the objective with the highest validation mean at seed 0.
- **Study-balanced line draw** (`stage_two.line_draw: study`): a step draws a study evenly and then one of its
  training lines; the rows of the drawn line are those of all its studies.

Reports: `configs/sl/late_fusion_rootcause.yaml` (the mean of three seeds against the default's `idgap_w1` runs) and
`configs/sl/benchmark_rootcause.yaml` (each arm minus the default at the same seed); `configs/sl/late_fusion_rootcause_lookup.yaml`
gives the contrasts between the lookup arms.

### 20.1 Results (2026-12-09)

Thirty runs (ten arms at seeds 0, 1 and 2; H20 ports 30838 and 30757; code `7be77b8` to `f680c27`), no run failed. A Codex
review of the first commit found two defects, fixed before the runs of the tables (`129ee55`): the score orientation is
fitted in each screen, not in each study (no value changes on this benchmark), and a line with too few not-called rows
keeps the class balance of the mining arms. Record: `results/sl_rootcause_w1/` (local).

**Table 20.1.** Mean of the four ranking metrics, mean over lines, mean of three seeds; the paired difference to the
default with a 95% bootstrap interval over lines. Higher is better. The 5 test lines without measured GeneEffect decide nothing.

| Model | Validation (17) | Test (16) | Test (5) | Minus the default, validation | Minus the default, test (16) |
| --- | ---: | ---: | ---: | ---: | ---: |
| The default | 0.540 | 0.536 | 0.493 | — | — |
| Soft target | 0.549 | 0.537 | 0.500 | +0.009 [+0.005, +0.015] | +0.001 [−0.006, +0.006] |
| Soft target, bounded mining of not-called rows | 0.552 | 0.536 | 0.488 | +0.012 [+0.006, +0.017] | −0.000 [−0.011, +0.009] |
| Soft target, top not-called rows by loss | 0.547 | 0.527 | 0.492 | +0.007 [−0.002, +0.016] | −0.009 [−0.024, +0.002] |
| 0/1 target, bounded mining of not-called rows | 0.546 | 0.535 | 0.491 | +0.006 [−0.002, +0.015] | −0.001 [−0.011, +0.006] |
| 0/1 target, OHEM without a class ratio | 0.524 | 0.514 | 0.477 | −0.016 [−0.035, +0.001] | −0.022 [−0.039, −0.007] |
| Pair lookup over every study | 0.568 | 0.555 | 0.516 | +0.028 [+0.009, +0.047] | +0.018 [+0.004, +0.034] |
| Pair lookup over every study and the row's study | **0.580** | **0.568** | **0.528** | +0.040 [+0.021, +0.058] | +0.031 [+0.019, +0.045] |
| GeneEffect weight chosen among 1.0, 0.1 and 0.0 | 0.541 | 0.533 | 0.492 | +0.001 [−0.004, +0.007] | −0.004 [−0.008, +0.001] |
| Study-balanced line draw | 0.527 | 0.523 | 0.473 | −0.013 [−0.026, −0.001] | −0.013 [−0.022, −0.004] |
| Pair lookup by study, soft target and bounded mining | 0.579 | 0.567 | 0.528 | +0.039 [+0.021, +0.058] | +0.031 [+0.020, +0.044] |

**Table 20.2.** Every metric on the 16 test lines, then on the 5 test lines without measured GeneEffect (normalized AUPRC,
AUROC, recall and NDCG in the top 10%); mean over lines, mean of three seeds.

| Model | nAUPRC (16) | AUROC (16) | Recall (16) | NDCG (16) | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The default | 0.325 | 0.795 | 0.535 | 0.490 | 0.299 | 0.779 | 0.458 | 0.438 |
| Soft target | 0.330 | 0.796 | 0.531 | 0.491 | 0.306 | 0.782 | 0.467 | 0.445 |
| Soft target, bounded mining of not-called rows | 0.331 | 0.796 | 0.527 | 0.490 | 0.291 | 0.780 | 0.450 | 0.429 |
| Soft target, top not-called rows by loss | 0.332 | 0.780 | 0.511 | 0.486 | 0.296 | 0.778 | 0.459 | 0.438 |
| 0/1 target, bounded mining of not-called rows | 0.329 | 0.794 | 0.527 | 0.489 | 0.289 | 0.778 | 0.461 | 0.434 |
| 0/1 target, OHEM without a class ratio | 0.315 | 0.770 | 0.500 | 0.471 | 0.285 | 0.761 | 0.441 | 0.419 |
| Pair lookup over every study | 0.341 | 0.810 | 0.554 | 0.513 | 0.300 | **0.816** | 0.494 | 0.455 |
| Pair lookup over every study and the row's study | **0.364** | 0.816 | 0.564 | **0.527** | **0.326** | 0.815 | 0.499 | 0.471 |
| GeneEffect weight chosen among 1.0, 0.1 and 0.0 | 0.326 | 0.794 | 0.527 | 0.483 | 0.302 | 0.780 | 0.453 | 0.433 |
| Study-balanced line draw | 0.309 | 0.784 | 0.522 | 0.478 | 0.271 | 0.760 | 0.445 | 0.415 |
| Pair lookup by study, soft target and bounded mining | 0.361 | **0.818** | **0.565** | 0.525 | 0.326 | 0.813 | **0.501** | **0.471** |

Reading:

- **The pair lookup by study is above the default on validation and on the 16 test lines**, +0.040 [+0.021, +0.058] and
  +0.031 [+0.019, +0.045], at each of the three seeds. The plan's diagnostic gave +0.043 on validation for the same two values
  added to the default's scores. Validation chooses the frozen phase in each lookup run; the score on the training lines
  falls from about 0.76 to 0.64.
- **The study of the row carries a part of it**: the lookup over every study minus the lookup by study is −0.011 [−0.021, −0.004]
  on validation and −0.013 [−0.026, −0.001] on test. The weights of the anchor stratum stay at zero: no anchor pair of a training
  line is in a second training line of its study.
- **The soft target and the mining move validation only**: the soft target +0.009 [+0.005, +0.015] and +0.001 [−0.006, +0.006]; with the
  bounded mining +0.012 [+0.006, +0.017] and −0.000 [−0.011, +0.009]. The mined rows are what the design said (near misses 0.10 to 0.14 of
  the mined rows at hardness 1, 0.34 with the top rows; the SL fraction of their pairs in other lines 0.03 to 0.04 and
  0.08). The combination with the lookup is equal to the lookup alone (−0.001 [−0.004, +0.002], −0.001 [−0.006, +0.004]).
- **OHEM without a class ratio is the lowest arm; the GeneEffect weight and the study-balanced line draw do not help.**
- **What the lookup leaves** (validation, local): the SL rows on pairs that most training lines of the study call SL reach
  the top 10% more often (0.17 to 0.31 in the studies ranked near chance, 0.97 to 1.00 in the studies ranked well); the SL
  rows on pairs that most training lines do not call SL, 65% and 74% of the SL rows of these studies, do not move (0.11 to
  0.09, 0.42 to 0.43); the pairs without a training label do not move (0.10).
- **Probe of the line part of the labels** (labels of the training and validation lines): for the 10,598 pairs with
  labels in two studies of one line, the Jaccard index of the two SL calls is 0.159 in one line and 0.136 for the same
  pairs and studies in two lines, +0.023 [+0.001, +0.049]. The part of a label that belongs to the line and repeats is
  small.

**Table 20.3.** Where the gain of each arm is: the mean of the four metrics inside a subset of the held-out pairs, validation /
test, mean over lines, mean of three seeds (harness `benchmark_rootcause_seeds012`). New pair: no training line has a
label of the pair (7 / 9 lines). Label differs: the pair's label in the held-out line is not that of most training lines
(15 / 13 lines). Label agrees: it is (15 / 13 lines). On the pairs whose label differs the default's AUROC is 0.21 / 0.23:
it ranks them the wrong way round, and each arm with more of the pair's training labels ranks them lower.

| Model | New pair | Seen pair, label differs | Seen pair, label agrees | Every pair |
| --- | ---: | ---: | ---: | ---: |
| The default | 0.386 / 0.398 | 0.057 / 0.126 | 0.687 / 0.769 | 0.540 / 0.536 |
| Soft target | 0.397 / 0.394 | 0.054 / 0.118 | 0.689 / 0.773 | 0.549 / 0.537 |
| Soft target, bounded mining of not-called rows | 0.390 / 0.395 | 0.041 / 0.100 | 0.720 / 0.793 | 0.552 / 0.536 |
| Pair lookup by study (control: reads the training labels of the pair) | 0.393 / 0.319 | -0.109 / -0.088 | 0.931 / 0.978 | 0.580 / 0.568 |

**The user's decision (2026-12-09): the pair lookup is not a model of this work.** It is target encoding of the pair's
training labels: its whole gain is on the pairs whose label agrees with the training lines; on the test lines it is below
the default on new pairs and on the pairs whose label differs. It stays in the code as a control (`model.pair_lookup`)
and is not a row of ours in `model-status.html`. The aim is a model that holds in unseen lines, on unseen pairs and on
the pairs whose label differs between lines. The soft target is the arm that the user prefers; the next arms start from
it. No arm of this wave moves the new pairs or the pairs whose label differs (soft target minus the default on test:
about −0.004 and −0.008); the default of §18.2 stays.

### 20.2 The objective after the first wave: a calibrated soft target and the focal loss (2026-12-09)

The user's direction: a soft target with OHEM or the focal loss in place of the 0/1 label, against false negatives. The
soft target with OHEM ran in §20.1 (two strengths). Measured on the 1,512,208 training rows (80 lines, 39 studies):

- 98.9% of the rows have a continuous score (841,284 of 847,152 pairs); 45.7% have an FDR.
- The label is close to a threshold of the score: inside a screen the score separates the called rows at an AUROC of
  0.98 to 1.00 in most studies.
- Between two training lines of one study the score of a pair repeats at a mean Spearman of 0.36 (the label: phi 0.38).
- A not-called row with a high score is more often a pair that another training line of the study calls SL: 6.9% in the
  lower half of the screen's not-called rows, 11.5% at 80% to 90%, 16.2% at 95% to 98%, 19.1% in the top 1%; a called
  row: 66.8%. As the SL fraction in the other lines, over that of a called row and above the lower half: 0.05 at 80% to
  90%, 0.07 at 90% to 95%, 0.16 in the top 1%.

So the target of §20 (from the 90th percentile to 0.5) is too high and too narrow. Four arms on the default
(`configs/sl/objective_*.yaml`, `--tag objective`, three seeds):

- **Calibrated soft target** (`objective_soft_target_calibrated`): `stage_two.soft_target: {not_called: [[0.8, 0.0], [1.0, 0.2]], called: [[0.0, 1.0]]}`
  (from the 80th percentile to 0.2).
- **Focal loss** (`stage_two.focal_gamma: 2.0`; Lin 2017, and for a target between 0 and 1 the quality focal loss of
  Li 2020): a row has the weight `|target − sigmoid(score)|^gamma`, divided by the mean weight of its line, so the loss
  keeps the scale of the cross-entropy. Three arms: with the soft target of §20, with the calibrated soft target, and on
  the 0/1 target.

Reports: `configs/sl/late_fusion_objective.yaml` and `configs/sl/benchmark_objective.yaml` (each arm also on the new pairs
and on the pairs whose label differs from the training lines).

**Results (2026-12-09; twelve runs, code `be53178`, no failure; record `results/sl_rootcause_w1/objective_*`).**

**Table 20.4.** Mean of the four metrics, mean over lines, mean of three seeds; the paired difference to the default with a 95%
bootstrap interval over lines; then the same mean inside three subsets of the held-out pairs, validation / test (Table 20.3's
subsets, no interval; 7 / 9 lines have new pairs).

| Model | Validation (17) | Test (16) | Test (5) | Minus the default, validation | Minus the default, test (16) | New pair | Label differs | Label agrees |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The default | 0.540 | 0.536 | 0.493 | — | — | 0.386 / 0.398 | 0.057 / 0.126 | 0.687 / 0.769 |
| Soft target of §20 (from the 90th percentile to 0.5) | 0.549 | 0.537 | 0.500 | +0.009 [+0.005, +0.015] | +0.001 [−0.006, +0.006] | 0.397 / 0.394 | 0.054 / 0.118 | 0.689 / 0.773 |
| Soft target, calibrated ramp | 0.551 | 0.539 | 0.497 | +0.010 [+0.006, +0.016] | +0.003 [−0.001, +0.006] | 0.400 / 0.406 | 0.056 / 0.119 | 0.688 / 0.772 |
| Soft target, focal loss | 0.544 | 0.535 | 0.500 | +0.004 [−0.005, +0.014] | −0.001 [−0.008, +0.007] | 0.397 / 0.408 | 0.064 / 0.138 | 0.679 / 0.756 |
| Soft target, calibrated ramp, focal loss | 0.541 | 0.533 | 0.496 | +0.001 [−0.007, +0.010] | −0.003 [−0.011, +0.005] | 0.387 / 0.422 | 0.069 / 0.147 | 0.675 / 0.752 |
| 0/1 target, focal loss | 0.537 | 0.529 | 0.491 | −0.003 [−0.011, +0.004] | −0.007 [−0.014, +0.000] | 0.376 / 0.419 | 0.075 / 0.144 | 0.676 / 0.752 |

- **The calibrated soft target is the best objective arm**: +0.010 [+0.006, +0.016] on validation and +0.003 [−0.001, +0.006] on the 16 test
  lines, with the new pairs a little higher on both sides. It replaces the soft target of §20 as the base of the next arms
  (`configs/sl/objective_soft_target_calibrated.yaml`).
- **The focal loss lowers the score over every pair** (+0.004 [−0.005, +0.014] and −0.001 [−0.008, +0.007] with the soft target; lower on the
  0/1 target). It moves weight from the pairs whose label agrees with the training lines to the other pairs: the new pairs and
  the pairs whose label differs rise by 0.01 to 0.02 on test, and the pairs whose label agrees fall by 0.02. The pairs whose
  label differs stay the wrong way round (AUROC 0.24 against 0.23). No objective gives the model a way to tell them apart.

### 20.3 Pair-embedding arms on the calibrated soft target (2026-12-09)

The user's direction: review the pair-embedding code of the GI pretraining design (the second session's branch
`feat/gi-pretrain-w1`) against §19.5 and the root-cause plan, then run its arms: can a second-order SL signal be learned?

**Review (code read at `d80289b`).**

- **Data.** No row of a validation or test line, or of a patient sibling of one, reaches a pretraining table
  (`guard_lines`). The static table (Head S1) holds the HAP1 scores of Billmann 2026 (222 query genes), the RPE-1 scores
  of Diehl 2021 and the continuous scores of the benchmark studies with one training line. The context table holds the
  studies with two or more training lines: the score of a pair in a line minus its mean over the study's training lines.
- **Static pair embedding** (`StaticPairEncoder`): a function of the two genes' frozen gene sources and 13 pair
  relations (paralogs, CORUM, STRING). It has no parameter for a gene or a pair, so it gives a value to a new pair. It
  is the same in every line: it cannot help a pair whose label differs between lines. Its table includes training
  scores of benchmark pairs, which the default's pair head learns from too; where its gain lands is read from the
  subsets.
- **Context encoder** (`LocalNetworkContextEncoder`): the only path by which the term changes with the line. The pair
  reads 16 partner genes' values in the line (expression, the silenced flag, the predicted GeneEffect). These are the
  inputs of the closed routes of §16 and §19.5; what is new is the direct fit to the line's deviation of the score.
- **Not run:** the arms on yeast, BioGRID, SynLethDB and K-562 activation rows (the plan dropped these sources), the
  shared stage one and the term without stage one (they aim at neither limit).

**Arms** (on the branch `feat/pair-embedding`: `configs/sl/pair_embedding_{static,context,full}.yaml`, `--tag pair_embedding`, three seeds): the calibrated
soft target of §20.2 plus `model.second_order` (zero-start weights for each stratum). Reports:
`configs/sl/late_fusion_pair_embedding.yaml` and `configs/sl/benchmark_pair_embedding.yaml`, each arm against the
calibrated soft target, with the new pairs and the pairs whose label differs.

**Results (2026-12-09; H20 ports 30838 and 30757, code `fc10331` on the branch `feat/pair-embedding`; nine runs, no failure;
record `results/sl_rootcause_w1/pair_embedding_*`).** The code is the second session's branch with `main` merged in; the arm
configs, the pretraining steps and the reports are on that branch.

Pretraining telemetry. Static pair encoder: 4,196,148 rows; on the pairs of 1,779 held-out genes (719,111
rows) the loss is lowest after epoch 1, Spearman 0.044, Pearson 0.334, AUPRC of the strong negative tail
0.193 against a tail share of 0.091 (pairs shuffled: 0.005). Context encoder, on held-out
training lines, six fits: it orders a pair between two lines at 0.511 to 0.521 (chance 0.5), tail Spearman
−0.007 to +0.044 (lines shuffled: −0.045 to +0.023).

**Table 20.5.** Mean of the four metrics, mean over lines, mean of three seeds; the paired difference to the calibrated soft
target with a 95% bootstrap interval over lines; then the same mean inside the three subsets of the held-out pairs,
validation / test (no interval).

| Model | Validation (17) | Test (16) | Test (5) | Minus the base, validation | Minus the base, test (16) | New pair | Label differs | Label agrees |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The default | 0.540 | 0.536 | 0.493 | −0.010 [−0.016, −0.006] | −0.003 [−0.006, +0.001] | 0.386 / 0.398 | 0.057 / 0.126 | 0.687 / 0.769 |
| Calibrated soft target (the base of the arms) | 0.551 | 0.539 | 0.497 | — | — | 0.400 / 0.406 | 0.056 / 0.119 | 0.688 / 0.772 |
| Base and the static pair embedding | 0.548 | 0.539 | 0.492 | −0.002 [−0.008, +0.004] | +0.000 [−0.005, +0.006] | 0.383 / 0.389 | 0.068 / 0.109 | 0.699 / 0.778 |
| Base and the context encoder | 0.547 | 0.540 | 0.496 | −0.003 [−0.008, +0.002] | +0.001 [−0.005, +0.007] | 0.392 / 0.410 | 0.061 / 0.101 | 0.697 / 0.776 |
| Base, the static pair embedding and the context encoder | 0.549 | 0.541 | 0.495 | −0.001 [−0.009, +0.007] | +0.002 [−0.003, +0.008] | 0.377 / 0.397 | 0.062 / 0.095 | 0.711 / 0.781 |

- **No pair-embedding arm is above the calibrated soft target**: −0.003 to −0.001 on validation, +0.000 to +0.002 on the 16
  test lines, every interval holds 0. The model uses the term (the weights leave zero), so the null is not an unused input.
- **The static pair embedding helps only the pairs whose label agrees with the training lines** (+0.01) and is below the
  base on the new pairs (−0.017 on validation and on test). Its encoder does not carry to genes outside its table (Spearman
  0.044), and the gene-disjoint holdout stops it after one epoch.
- **The context encoder does not move the pairs whose label differs** (0.101 against 0.119 on test): in pretraining it orders a
  pair between two held-out training lines at chance.
- **Answer to the question:** these sources and inputs give no second-order signal that the default lacks. The route is not
  closed by one run: the next change on it is the epoch choice of the static encoder (a holdout of pairs, not of genes:
  96% to 99% of the held-out rows of new pairs have both genes in a training row) and a table without the HAP1 rows (the plan's arm 4).

### 20.4 The full soft target: a target on every row of both classes (2026-12-10)

The user's questions: why does the soft target change only the top 10% or 20% of the not-called rows; try a soft target
on every row; show the calibration of the raw score. The first form was a guard against false negatives with two guessed
values. The calibrated form of §20.2 read one statistic in four wide bins with the lower half of the screen as its zero,
so it could not show a rise below the 80th percentile. Neither form changed the called rows.

**Measurement** (the 723,677 training rows with a score whose pair has a row in a second training line of the study, 15
studies; record `results/sl_rootcause_w1/soft_target_calibration.csv`). A row's place is the percentile of its oriented
score inside its class in its screen. Value: the share of rows whose pair is called SL in another training line.
Normalized: (rate − 0.064) / (0.845 − 0.064), the lowest tenth of the not-called rows at 0 and the top tenth of the called
rows at 1.

| Not-called rows, percentile | 0–10 | 10–25 | 25–50 | 50–70 | 70–80 | 80–90 | 90–95 | 95–98 | 98–99 | 99–100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Called SL in another training line | 0.064 | 0.065 | 0.073 | 0.085 | 0.099 | 0.115 | 0.137 | 0.162 | 0.175 | 0.191 |
| Normalized | 0.000 | 0.001 | 0.012 | 0.027 | 0.046 | 0.065 | 0.094 | 0.126 | 0.143 | 0.163 |

| Called rows, percentile | 0–10 | 10–25 | 25–50 | 50–75 | 75–90 | 90–100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Called SL in another training line | 0.579 | 0.589 | 0.629 | 0.670 | 0.743 | 0.845 |
| Normalized | 0.659 | 0.672 | 0.724 | 0.776 | 0.869 | 1.000 |

The rate rises over the whole range in both classes (the top 5% of the not-called rows above the lower half in 14 of 15
studies; the upper half of the called rows above the lower half in 14 of 15). The rate in another line is a lower bound
of a row's reliability, because a real difference between two lines also lowers it.

**The calibration of the raw score** (`row_values.soft_target`). (1) The raw score of a row minus the median of its
screen, over 1.4826 MAD, with the sign that puts the screen's called rows high. (2) The percentile of that value inside
the row's class (called SL, not called) in the screen; the target reads the rank, so of step 1 only the sign changes it.
(3) A piecewise-linear map from the percentile to the target, one map for each class. A row without a score keeps its
label. The call decides which map a row has, the draws and the class balance; the benchmark labels and the metrics stay
0/1.

**Config form (changed).** `stage_two.soft_target: {not_called: [[percentile, target], ...], called: [[percentile, target], ...]}`,
the knots of each class's map. The form `{ramp_start: s, cap: k}` is `{not_called: [[s, 0.0], [1.0, k]], called: [[0.0, 1.0]]}`;
the seven configs with the old form are rewritten and give the same targets (largest difference on the training rows:
6 × 10⁻¹⁷). The three configs on the branch `feat/pair-embedding` have the old form.

**Arms** (the default with this change alone; three seeds, `--tag soft_full`; the user's direction of 2026-12-10: the two
most promising arms, six runs, no OHEM):

- **Full soft target** (`objective_soft_target_full`): not-called rows `[[0.25, 0.0], [0.5, 0.02], [0.75, 0.045], [0.9, 0.08], [0.97, 0.13], [1.0, 0.17]]`,
  called rows `[[0.0, 0.65], [0.5, 0.75], [1.0, 1.0]]`. 78% of the not-called training rows have a target above 0 (18% with
  the calibrated ramp); the mean target of a called row is 0.78.
- **Calibrated ramp, graded called rows** (`objective_soft_target_graded_calls`): the not-called rows as in §20.2, the
  called rows as above.

Reports: `configs/sl/late_fusion_soft_target_full.yaml` (against the calibrated soft target) and
`configs/sl/benchmark_objective.yaml` with the two arms (`benchmark_objective_soft_full_seeds012`).

**Results (2026-12-10; H20 ports 30838 and 30757, code `e51acaa`; six runs, no failure; record
`results/sl_rootcause_w1/soft_full_*`).**

**Table 20.6.** Mean of the four metrics, mean over lines, mean of three seeds; the paired difference to the calibrated soft
target with a 95% bootstrap interval over lines; then the same mean inside the three subsets of the held-out pairs,
validation / test (no interval). Higher is better. The 5 test lines without measured GeneEffect decide nothing.

| Model | Validation (17) | Test (16) | Test (5) | Minus the base, validation | Minus the base, test (16) | New pair | Label differs | Label agrees |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The default | 0.540 | 0.536 | 0.493 | −0.010 [−0.016, −0.006] | −0.003 [−0.006, +0.001] | 0.386 / 0.398 | 0.057 / 0.126 | 0.687 / 0.769 |
| Calibrated soft target (the base) | **0.551** | **0.539** | 0.497 | — | — | 0.400 / 0.406 | 0.056 / 0.119 | 0.688 / 0.772 |
| Full soft target: every row of both classes | 0.543 | 0.534 | **0.498** | −0.008 [−0.016, +0.001] | −0.005 [−0.011, +0.001] | 0.383 / 0.407 | 0.089 / 0.161 | 0.684 / 0.758 |
| Calibrated ramp, graded called rows | 0.537 | 0.534 | 0.497 | −0.014 [−0.024, −0.005] | −0.005 [−0.012, +0.001] | 0.375 / 0.379 | 0.103 / 0.170 | 0.673 / 0.754 |

**Table 20.7.** Every metric on the 16 test lines, then on the 5 test lines without measured GeneEffect; mean over lines,
mean of three seeds.

| Model | nAUPRC (16) | AUROC (16) | Recall (16) | NDCG (16) | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The default | 0.325 | 0.795 | 0.535 | 0.490 | 0.299 | 0.779 | 0.458 | 0.438 |
| Calibrated soft target (the base) | **0.332** | 0.795 | 0.536 | **0.494** | **0.307** | 0.781 | 0.461 | **0.441** |
| Full soft target: every row of both classes | 0.320 | **0.797** | **0.537** | 0.484 | 0.304 | 0.783 | **0.467** | 0.440 |
| Calibrated ramp, graded called rows | 0.323 | **0.797** | 0.531 | 0.483 | 0.306 | **0.787** | 0.461 | 0.434 |

- **No arm with graded called rows is above the calibrated soft target**: −0.008 [−0.016, +0.001] and −0.014 [−0.024, −0.005] on
  validation, −0.005 on the 16 test lines for both (the intervals hold 0). The calibrated soft target of §20.2 stays the
  base of the next arms.
- **The grading of the called rows is the cause.** The metric counts every call as SL. A weak call with a target of 0.65
  reaches the top 10% of its screen less often: of the held-out calls in the weaker half of their screen, 0.463 / 0.375
  (validation / test) with the calibrated soft target, 0.449 / 0.370 with the full soft target and 0.441 / 0.367 with graded
  called rows; the stronger half does not move as much (0.636 / 0.546, 0.634 / 0.554, 0.626 / 0.541; mean over lines, three
  seeds, `results/sl_rootcause_w1/soft_target_call_strength.txt`).
- **The target on every not-called row does not lower the score**: with the called rows graded in both arms, the full
  soft target is above the calibrated ramp on validation (0.543 against 0.537) and equal on test. An arm with the full
  not-called side and the called rows at 1 was not run.
- **The pairs whose label differs from the training lines rise**, the largest move of this subset in any arm: 0.056 /
  0.119 to 0.089 / 0.161 (full) and 0.103 / 0.170 (graded called rows), above the base in 5 and 6 of the 6 seed and side
  contrasts. The pairs whose label agrees fall by 0.004 to 0.018, and with graded called rows the new pairs fall too
  (0.375 / 0.379). These pairs stay ranked the wrong way round (AUROC on test 0.232, 0.240 and 0.253). It is the trade of
  the focal loss in §20.2: less weight on the training calls of a pair.
- **Chance on the pairs whose label differs is far above every arm.** A random ranking has a mean of the four metrics of
  0.386 / 0.378 in this subset (AUROC 0.49), and pan-essentiality 0.430 / 0.421; our arms have 0.056 to 0.103 / 0.119 to
  0.170 (harness `benchmark_objective_soft_full_seeds012`). A model that learns the pair from the training lines is below
  chance here by the definition of the subset. No arm supports a claim on these pairs: the claim needs a score above
  chance, which needs an input of the line that the model uses.
- **A reference in the same line gives the same form** (`results/sl_rootcause_w1/soft_target_same_line_reference.txt`;
  17,936 training rows whose pair has a row in a second study of the same line, 16 lines, 27 studies). The share called
  SL in that second study: not-called rows 0.036 (lower half), 0.041, 0.074, 0.069 and 0.106 (top 5%); called rows 0.220
  (weaker half) and 0.366 (stronger half). So the grading of both classes does not rest on agreement between lines, which
  would count a real difference between two lines as noise.

### 20.5 The base since 2026-12-10: the full soft target with the knots of the same-line reference

**The user's decisions (2026-12-10).** (1) The objective is chosen by its soundness for the research story, not by the
highest score. The calibrated ramp of §20.2 is not sound: only a part of the rows has a soft label. (2) The full soft
target is the base of the next arms. (3) The pairs whose label differs between lines are not a claim of the model and
decide nothing.

**Config** (`configs/sl/objective_soft_target_full_same_line.yaml`, `--tag soft_full`): the full soft target of §20.4 with
the knots from the reference in the same line (the last point of §20.4; bin centres; the lower half of the not-called rows
at 0, the stronger half of the called rows at 1): not-called rows `[[0.25, 0.0], [0.65, 0.015], [0.875, 0.11], [0.975, 0.21]]`,
called rows `[[0.25, 0.56], [0.75, 1.0]]`. The reference has 897 called rows in two bins, so the level of the weak calls
(0.56) is rough. Three seeds, H20 port 30838, code `69a272e`, no failure. Result: Tables 20.8 and 20.9.

### 20.6 The distinct row draw (2026-12-10)

**The sampler of a step** (`embedding.step_lines`, `step_rows`, `conditional.soft_weights`). A step draws 4 of the 80
training lines evenly with replacement; for each line 1,024 rows with replacement at rates that make each study of the
line, each screen of a study and the two classes of a screen equal; each line has its own forward pass on its own basal
input; the loss is the mean over a line's rows, then the mean over the lines; one optimizer step. An epoch is 200 steps.
2.3% of the training rows are called SL and the median line has 91 called rows, so a called row of the median line is in
a visit about 5.6 times and a called row of a screen with 14 calls about 37 times. A copy is a weight on the row.

**Literature search** (an Opus subagent, 2026-12-10; three papers read in full text, the others in the abstract). Balancing
by copies or by weights is the setting in which a model memorizes the small group, and its gain fades over the epochs;
subsampling the large group does not (Sagawa 2020, arXiv 2005.04345; Idrissi 2022, arXiv 2110.14503; Byrd and Lipton 2019,
arXiv 1812.03372). Groups equal up to a limit, without repeats below it: Chung 2023 (arXiv 2304.09151). Other remedies
of the search, not run: smoothed draw rates (Kang 2020; in tension with the low score of the arm without a class ratio,
§20.1), a higher weight decay, more lines in a step, a ranking loss inside a screen, weight averaging (closed in §14).

**Algorithm** (`stage_two.row_draw: distinct`; `replacement` is the draw above and the value of every other config). A screen
of a line with S studies, in a study with K screens in the line, has the quota `max(1, round(rows_per_line / (2 S K)))` rows
of each class. A visit takes `k = min(quota, called rows, not-called rows)` different rows of each class of each screen,
from a shuffled order that goes on from visit to visit, so every row of a class is used once before one is used again.
The loss of a step is the mean over every row of its lines. A Codex review of the code against the spec found no defect.

**What it changes on the training rows** (`results/sl_rootcause_w1/distinct_draw_rows_per_visit.txt`): a visit has 315 rows
in the mean (median 199, from 2 to 1,024; 5 lines have a full visit); the 40 lines with the smallest visits have 0.13 of a
step's weight (0.50 before).

**Results (2026-12-10; `configs/sl/objective_soft_target_full_same_line_distinct.yaml`, `--tag distinct`, H20 port 30838,
code `3612cce`; three runs, no failure; record `results/sl_rootcause_w1/distinct_*`).**

**Table 20.8.** Mean of the four metrics, mean over lines, mean of three seeds; the paired difference to the base with a 95%
bootstrap interval over lines; the same mean on the new pairs, validation / test (7 / 9 lines, no interval); the rank
correlation of the scores of two seeds in a line, validation / test. Higher is better. The 5 test lines without measured
GeneEffect decide nothing.

| Model | Validation (17) | Test (16) | Test (5) | Minus the base, validation | Minus the base, test (16) | New pair | Two seeds agree, validation / test |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The earlier default (0/1 target) | 0.540 | 0.536 | 0.493 | −0.006 [−0.014, +0.002] | +0.003 [−0.006, +0.013] | 0.386 / 0.398 | 0.676 / 0.734 |
| Calibrated ramp (§20.2) | **0.551** | **0.539** | 0.497 | +0.005 [−0.002, +0.012] | +0.006 [−0.003, +0.016] | 0.400 / 0.406 | 0.698 / 0.747 |
| Full soft target, knots from other lines (§20.4) | 0.543 | 0.534 | 0.498 | −0.003 [−0.008, +0.002] | +0.001 [−0.004, +0.007] | 0.383 / 0.407 | 0.702 / 0.766 |
| Full soft target, knots from the same line (the base) | 0.546 | 0.533 | **0.501** | — | — | 0.386 / 0.382 | 0.699 / 0.760 |
| The base with the distinct row draw | 0.546 | 0.529 | 0.494 | +0.000 [−0.011, +0.010] | −0.004 [−0.012, +0.006] | 0.434 / 0.436 | 0.749 / 0.771 |

**Table 20.9.** Every metric on the 16 test lines, then on the 5 test lines without measured GeneEffect.

| Model | nAUPRC (16) | AUROC (16) | Recall (16) | NDCG (16) | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The earlier default (0/1 target) | 0.325 | 0.795 | 0.535 | 0.490 | 0.299 | 0.779 | 0.458 | 0.438 |
| Calibrated ramp (§20.2) | **0.332** | 0.795 | 0.536 | **0.494** | 0.307 | 0.781 | 0.461 | **0.441** |
| Full soft target, knots from other lines (§20.4) | 0.320 | 0.797 | **0.537** | 0.484 | 0.304 | 0.783 | 0.467 | 0.440 |
| Full soft target, knots from the same line (the base) | 0.319 | 0.798 | 0.534 | 0.482 | **0.310** | 0.782 | **0.470** | **0.441** |
| The base with the distinct row draw | 0.313 | **0.802** | 0.526 | 0.475 | 0.294 | **0.793** | 0.466 | 0.423 |

- **The base is equal to the earlier default and to the calibrated ramp within the intervals** (the default minus the base
  −0.006 [−0.014, +0.002] on validation, +0.003 [−0.006, +0.013] on test).
- **The distinct row draw does not change the score over every pair**: +0.000 [−0.011, +0.010] on validation and −0.004 [−0.012, +0.006]
  on the 16 test lines. AUROC rises (0.798 to 0.802) and the three metrics of the top fall by 0.006 to 0.008 on test.
- **It lowers the memory of the training rows.** The mean of the four metrics on the training lines falls from 0.746 to
  0.669 with the same validation score, and the whole-model phase has its best epoch at 2 to 5 (8 to 13 before).
- **Two seeds agree more**: 0.749 / 0.771 against 0.699 / 0.760 for the base and 0.676 / 0.734 for the earlier default.
- **The new pairs are higher in the mean, and it is not established**: 0.434 / 0.436 against 0.386 / 0.382 (AUROC 0.69 to
  0.75 and 0.65 to 0.71). By seed the gain is positive in 4 of 6 contrasts, and one seed carries the validation gain
  (+0.166 [+0.007, +0.451]; the others −0.014 and −0.009; test +0.011, +0.095, +0.057, every interval holds 0).
- **Cost:** the lines with few called rows have less weight than in the metric's average, and a step has a third of the
  rows. The run time is the same (7 to 9 minutes).

### 20.7 The line weight of the distinct row draw, and an epoch as one pass over the lines (2026-12-10)

**The user's direction.** The distinct row draw of §20.6 changed three things together (no copies, the loss over rows, fewer
rows in a step): keep the draw without copies and each line equal. And an epoch of a fixed 200 steps has no meaning in the
data: make an epoch one pass over the data of all lines.

**The weight of a row.** A copy of a row is a weight on it. A row's weight in a step is the line's weight divided by the
line's rows of the visit, so with each line equal a called row of a small line has the weight without copies that it has
with copies; only the line weight moves it. `stage_two.row_draw` has three distinct forms with the same rows
(`embedding.LINE_WEIGHT`: the line's weight is its row count to a power): `distinct` (1, each row equal), `distinct_line_mean`
(0, each line equal), `distinct_root` (0.5). The 40 lines with the smallest visits have 0.13, 0.50 and 0.27 of a step's weight.

**An epoch as a pass** (`stage_two.steps_per_epoch: pass`; `embedding.epoch_steps`, `step_lines`). 200 steps are 10 visits of
each line in the mean, with the lines drawn with replacement. With `pass`, the lines of a step come from a shuffled order of
every training line without replacement: an epoch is one visit of each line (20 steps), and no line is twice in a step. A
pass over every row does not exist with equal classes (the not-called rows are a subsample); one visit of every line uses
12,597 of the 34,521 called rows, 63 lines use every called row in one visit, and 17 need more epochs (one needs 71). The arm
has `max_epochs: 300` and `patience: 50`, the limits of the base in steps. Needs `line_draw: line`, `mining: null`,
`line_term: null`. The other configs keep the number 200.

**Runs** (`configs/sl/objective_soft_target_full_same_line_distinct_{line_mean,root,line_pass}.yaml`, `--tag distinct`, three
seeds each; H20 ports 30838 and 30757; code `4a58019`, and `7707ea6` for the pass; the first launch of the pass arm failed on a
read of the step count as a number, fixed in `7707ea6`). Record `results/sl_rootcause_w1/pass10_*`. No Codex review (two
small changes).

**Table 20.10.** Mean of the four metrics, mean over lines, mean of three seeds; the paired difference to the base with a 95%
bootstrap interval over lines; the same mean on the training lines; the rank correlation of the scores of two seeds in a line
(validation / test); the same mean on the new pairs (validation / test, 7 / 9 lines, no interval). Higher is better. The 5
test lines without measured GeneEffect decide nothing.

| Model | Validation (17) | Test (16) | Test (5) | Minus the base, validation | Minus the base, test (16) | Training lines | Two seeds agree | New pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The base (draw with copies, each line equal, 200 steps) | 0.546 | **0.533** | 0.501 | — | — | 0.746 | 0.699 / 0.760 | 0.386 / 0.382 |
| Distinct rows, each row equal (§20.6) | 0.546 | 0.529 | 0.494 | +0.000 [−0.011, +0.010] | −0.004 [−0.012, +0.006] | 0.669 | 0.749 / 0.771 | 0.434 / 0.436 |
| Distinct rows, each line equal | 0.546 | 0.532 | 0.496 | +0.000 [−0.006, +0.008] | −0.002 [−0.006, +0.003] | 0.730 | 0.710 / 0.753 | 0.386 / 0.429 |
| Distinct rows, square-root line weight | **0.551** | **0.533** | 0.503 | +0.005 [−0.002, +0.013] | −0.001 [−0.008, +0.009] | 0.722 | 0.692 / 0.732 | 0.447 / 0.411 |
| Distinct rows, each line equal, an epoch one pass over the lines | 0.545 | 0.530 | **0.507** | −0.001 [−0.006, +0.005] | −0.003 [−0.010, +0.007] | 0.702 | 0.683 / 0.745 | 0.492 / 0.365 |

**Table 20.11.** Every metric on the 16 test lines, then on the 5 test lines without measured GeneEffect.

| Model | nAUPRC (16) | AUROC (16) | Recall (16) | NDCG (16) | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The base (draw with copies, each line equal, 200 steps) | 0.319 | 0.798 | **0.534** | **0.482** | 0.310 | 0.782 | 0.470 | 0.441 |
| Distinct rows, each row equal (§20.6) | 0.313 | **0.802** | 0.526 | 0.475 | 0.294 | **0.793** | 0.466 | 0.423 |
| Distinct rows, each line equal | **0.323** | 0.798 | 0.526 | 0.480 | 0.313 | 0.778 | 0.456 | 0.437 |
| Distinct rows, square-root line weight | **0.323** | 0.799 | 0.527 | 0.481 | 0.316 | 0.791 | 0.468 | 0.437 |
| Distinct rows, each line equal, an epoch one pass over the lines | 0.321 | 0.798 | 0.522 | 0.479 | **0.319** | 0.787 | **0.472** | **0.449** |

- **No form of the distinct draw and no form of the epoch changes the SL score**: every interval against the base holds 0.
- **Each line equal without copies is the base**, as the weights say (0.546 / 0.532 against 0.546 / 0.533; training lines 0.730
  against 0.746). The lower memory of the training rows in §20.6 came from the weight of the rows, not from the copies.
- **An epoch as a pass has the same score** (−0.001 [−0.006, +0.005] on validation, −0.003 [−0.010, +0.007] on test; by seed
  against the same arm with 200 steps +0.008, −0.015, +0.002 on test). A run takes 24 to 26 minutes in place of 7 to 9, because
  validation runs after every 20 steps; one frozen phase ended at the limit of 300 epochs.
- **The new pairs do not order the arms**: the mean moves from 0.365 to 0.436 on test and from 0.386 to 0.492 on validation
  with no pattern (7 and 9 lines; by seed the difference to the base goes from −0.062 to +0.154).

### 20.8 Validation after several passes over the lines (2026-12-10)

**The user's direction.** Validate less often, so that a run with the epoch as a pass takes the time of the base; and the
square-root line weight as a candidate.

**Config.** `stage_two.steps_per_epoch: {passes: n}` replaces `pass` of §20.7 (`{passes: 1}` is the old `pass`): the lines of a
step come from a shuffled order of every training line without replacement, and a validation check follows every `n` passes.
An epoch of the loop (`fit_epochs`) is the interval between two checks, so `max_epochs` and `patience` count checks. With
`{passes: 10}`, `max_epochs: 30` and `patience: 5` a run has the steps of the base (200 between checks, at most 6,000). In
words: an epoch is one visit of every training line; validation after every 10 epochs; stop after 5 checks without a gain.

**Runs** (`configs/sl/objective_soft_target_full_same_line_distinct_{line_mean,root}_pass10.yaml`, `--tag distinct`, three seeds
each; H20 ports 30838 and 30757, code `8539d3e`; no failure). Record `results/sl_rootcause_w1/pass10_*`. No Codex review (a
small change).

**Table 20.12.** Mean of the four metrics, mean over lines, mean of three seeds; the paired difference to the base with a 95%
bootstrap interval over lines; the same mean on the training lines; the rank correlation of the scores of two seeds in a line
(validation / test); the minutes of a run. Higher is better. The 5 test lines without measured GeneEffect decide nothing.

| Model | Validation (17) | Test (16) | Test (5) | Minus the base, validation | Minus the base, test (16) | Training lines | Two seeds agree | Minutes of a run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The base (draw with copies, each line equal, 200 steps) | 0.546 | **0.533** | 0.501 | — | — | 0.746 | 0.699 / 0.760 | 7 to 9 |
| Distinct rows, each line equal, 200 steps | 0.546 | 0.532 | 0.496 | +0.000 [−0.006, +0.008] | −0.002 [−0.006, +0.003] | 0.730 | 0.710 / 0.753 | 7 to 9 |
| Distinct rows, each line equal, validation after every 10 passes | 0.545 | 0.530 | 0.500 | −0.000 [−0.005, +0.004] | −0.004 [−0.010, +0.005] | 0.714 | 0.709 / 0.758 | 8 to 11 |
| Distinct rows, square-root line weight, 200 steps | **0.551** | **0.533** | **0.503** | +0.005 [−0.002, +0.013] | −0.001 [−0.008, +0.009] | 0.722 | 0.692 / 0.732 | 7 to 9 |
| Distinct rows, square-root line weight, validation after every 10 passes | 0.549 | 0.531 | 0.495 | +0.003 [−0.003, +0.009] | −0.002 [−0.008, +0.005] | 0.716 | 0.727 / 0.758 | 8 to 10 |

**Table 20.13.** Every metric on the 16 test lines, then on the 5 test lines without measured GeneEffect.

| Model | nAUPRC (16) | AUROC (16) | Recall (16) | NDCG (16) | nAUPRC (5) | AUROC (5) | Recall (5) | NDCG (5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| The base (draw with copies, each line equal, 200 steps) | 0.319 | 0.798 | **0.534** | **0.482** | 0.310 | 0.782 | **0.470** | **0.441** |
| Distinct rows, each line equal, 200 steps | **0.323** | 0.798 | 0.526 | 0.480 | 0.313 | 0.778 | 0.456 | 0.437 |
| Distinct rows, each line equal, validation after every 10 passes | 0.318 | **0.800** | 0.524 | 0.477 | 0.308 | 0.784 | 0.469 | 0.440 |
| Distinct rows, square-root line weight, 200 steps | **0.323** | 0.799 | 0.527 | 0.481 | **0.316** | **0.791** | 0.468 | 0.437 |
| Distinct rows, square-root line weight, validation after every 10 passes | 0.322 | 0.799 | 0.523 | 0.480 | 0.308 | 0.789 | 0.452 | 0.430 |

- **The passes with validation after every 10 give the score of the 200 random steps, at the run time of the base**: by seed
  against the same arm with 200 steps, −0.002 to −0.001 on test for each line equal and −0.003 to +0.000 for the square root.
- **The square-root line weight is not above each line equal or the base**: +0.003 [−0.003, +0.009] on validation and
  −0.002 [−0.008, +0.005] on test against the base; its first run (0.551 on validation) was inside the noise of the seeds.
- **No sampler form of §20.6 to §20.8 changes the SL score.** The choice between them is a choice of the description.

### 20.9 The default since 2026-12-10: the full soft target with distinct rows and the square-root line weight

**The user's decision (2026-12-10).** The default model is `configs/sl/objective_soft_target_full_same_line_distinct_root.yaml`
(runs `objective_soft_target_full_same_line_distinct_root_seed{0,1,2}_distinct`): the model of §18.2 with the full soft target
of §20.5, the distinct row draw with the square root of a line's rows as its weight in a step (§20.7), and 200 steps between
two validation checks with the lines drawn with replacement. Mean of three seeds, validation / 16 test lines / 5 test lines
without measured GeneEffect: 0.551 / 0.533 / 0.503; test normalized AUPRC 0.323 / 0.316, AUROC 0.799 / 0.791, recall in the
top 10% 0.527 / 0.468, NDCG 0.481 / 0.437 (Tables 20.10 to 20.13). The earlier default (§18.2, 0/1 target) minus it:
−0.011 [−0.023, +0.001] on validation and +0.004 [−0.006, +0.013] on the 16 test lines, so the two are equal within the
intervals; the choice is one of the objective and the sampler, not of the score. `configs/sl/late_fusion_soft_target_full.yaml`
takes this default as its reference (record `results/sl_rootcause_w1/default_late_fusion/`).

## 21. Stack-Large as a module of the SL model that trains (2026-12-10)

**Question.** The encoder is frozen: its cache is written once. Does the SL score rise when Stack-Large trains as a
part of the SL model? The user's decisions (2026-12-10): the encoder trains inside the SL model, not apart from it on
GeneEffect of the fit lines; one seed of two arms; two GPUs for each arm. Design:
`docs/specs/2026-12-10-sl-encoder-finetune-design.md` (local). Record: `results/sl_encoder_finetune/`.

**Method.** The config key `encoder` (`null` in every other config) loads the embedding path of Stack-Large
(`src/model/stack_encoder.py`; no output MLP) into the model as `model.encoder`. Stage one and the pair-head phase read
the frozen cache. In the whole-model phase each line of a step (the lines of the pair loss and the fit lines of the
GeneEffect loss) gets its row from one random set of 256 of its raw cells through the encoder, with gradient: the mean
cell embedding less the line's centre of the frozen cache (`src/experiments/sl/live_encoder.py`). Both losses reach the
encoder. Before each validation scoring, and after the chosen state is loaded, the rows of the lines are written again
from the encoder over every cell of the line, as the cache computes them. The raw counts come from a counts cache
(`hpc/stack/embed_lines.py --counts`, `data/stack_basal_counts/v1`, 12 GB). The encoder runs in fp32 over the visible
GPUs (`data_parallel`), with no weight decay. At the start, the run stops if a row of the pretrained encoder differs from
its cache row (cosine below 0.99); on the H20 the least cosine was 0.99999988 over the 123 SL lines.

| Arm | What trains | Learning rate | Config |
| --- | --- | --- | --- |
| LoRA | Rank 8 on `qkv` and `proj` of the cell and gene attention of the nine layers (0.7M weights) | 1e-4 | `configs/sl/encoder_stack_live_lora.yaml` |
| Every weight | The 116M weights of the embedding path | 1e-5 | `configs/sl/encoder_stack_live_full.yaml` |

Base: the full soft target with the same-line reference (§20.5), seed 0 (`objective_soft_target_full_same_line_seed0_soft_full`).
Report: `configs/sl/late_fusion_encoder_live.yaml`. A whole-model epoch takes about 3 minutes on two H20 GPUs.

**Result: no arm is above the base.** Mean of the four metrics, validation / 16 test lines / 5 test lines without
measured GeneEffect, seed 0: base 0.552 / 0.527 / 0.500; LoRA 0.549 / 0.532 / 0.504; every weight 0.540 / 0.519 / 0.500.
Arm minus base: LoRA −0.004 [−0.011, +0.004] on validation and +0.006 [−0.002, +0.013] on test; every weight
−0.013 [−0.023, −0.003] and −0.008 [−0.019, +0.005].

- The trained encoder moves the rows (median cosine with the cache 0.95 for LoRA, 0.88 for every weight), but the model
  does not use its own line more: own line minus four other lines, arm minus base, −0.005 [−0.014, +0.003] (LoRA) and
  −0.011 [−0.019, −0.003] (every weight) on validation.
- The LoRA arm fits the training lines better (mean of four 0.775 against 0.745) and keeps the held-out score: the extra
  fit is a memory of the training lines, as in §17. The arm with every weight stops at its second epoch and fits less
  (0.674).
- With §18 (other frozen encoders): neither a different frozen encoder nor a trained one moves the SL score at seed 0.
  The trained rows change, but the head does not read the change as a property of the line; this points to a limit in
  what the model reads of a line, not in the encoder weights (an inference). No seeds 1 and 2 are run, because no arm is above the base on
  validation (the user's rule of §3).

## 22. Hyperparameter search with a cross-validation over lines (2026-12-10)

**Question.** The settings of the SL model came from single studies of one setting each. Does a joint search of its
key hyperparameters raise the SL score? The user's decisions (2026-12-10): Optuna; a 3-fold cross-validation, because
one validation side is too noisy (§21: two seeds differ by about 0.02); the best configuration is the one with the
highest mean of the four metrics on the held-out lines.

**Base.** `configs/sl/encoder_stack_live_lora_distinct_root.yaml`: the default (§20.9) with Stack-Large as a module that
trains, a LoRA of rank 8 (§21). The two changes were not run together before this search.

**Folds** (`src/experiments/sl/search.py`, `fold_splits`). A fold is a split file. The lines with a labelled SL row on
the training and validation sides of the SL split (single-cell lines) go to three folds, the lines of one patient
together, the patients with the most lines first and each to the fold with the fewest lines. In a fold its lines are the
validation side, and every other line of the two sides trains, with the bulk-only training lines; a bulk-only line of a
held-out line's patient is left out of the fold. The test side does not change, and the search reads no test number. A
run of a fold is `sl-embedding` unchanged: the fold's held-out lines select its epoch and its phase (§3) and give its
score, so the score of a fold is higher than that of lines the run never read; the folds are the same for every trial.

**Value of a trial.** The mean over the three folds of the mean of the four metrics on the held-out lines (seed 0).

**Space** (`configs/sl/search_lora.yaml`; Optuna's TPE, multivariate, the first ten trials random, the base's values
first):

| Hyperparameter | Base | Range |
| --- | ---: | --- |
| `stage_two.learning_rate` (pair head) | 1e-3 | 3e-4 to 3e-3, log |
| `stage_two.backbone_learning_rate` (the SL model's backbone, whole-model phase) | 1e-4 | 2e-5 to 5e-4, log |
| `encoder.learning_rate` (the LoRA) | 1e-4 | 1e-5 to 1e-3, log |
| `encoder.rank` (the LoRA's rank; alpha is the rank) | 8 | 4, 8, 16, 32 |
| `stage_two.weight_decay` (pair head and backbone) | 0.01 | 1e-3 to 0.3, log |
| `stage_two.geneeffect_weights[0]` (GeneEffect loss, whole-model phase) | 1.0 | 0.1 to 10, log |
| `stage_two.lines_per_step` (SL lines of a step) | 4 | 2, 4, 8 |
| `stage_one.learning_rate` (GeneEffect pretraining) | 1e-3 | 3e-4 to 3e-3, log |

Not in the space: the knots of the soft target (calibrated, §20.4), the row draw (§20.9), the epoch limits and the
patience, the cells of a line in a step (memory), and the switches of the closed routes (§12–§14). `model.hidden` and
`model.head_hidden` are not read in this layout (no basal mean token, a linear head in two parts).

**After the search.** `best.yaml` of the study is the base with the best trial's values on the SL split. It runs at
three seeds, as the base does, and the result is the test metrics of the two against each other (§3). The search value
of the best trial is the highest of many noisy values, so it is not a result.

**Status (2026-12-11).** A one-trial check with one-epoch runs passed on the H20: the folds hold out 23, 23
and 24 lines (20, 20 and 21 with a scored list; 77, 77 and 76 training lines), and 2, 9 and 0 bulk-only lines are left
out as patient mates. The first launch (four workers, two GPUs for a run) was stopped after 40 minutes with no finished
trial: a profile showed one CPU thread as the limit of a run. It made the dense cell sets of a training step (36 lines
of 256 cells, 528 MiB) and the GPUs were idle for about 60% of the time (mean use 33 to 50%). The sets are now made on
the GPU from a sparse table of the counts (`LiveCells.dense`, the same values): a whole-model epoch of 200 steps takes
89 s on two GPUs and 139 s on one, against 189 s on two before. The user's decision (2026-12-11): the three folds of a
trial run at the same time, one GPU for a run, so that Optuna reads a finished trial sooner; a worker keeps two trials
at once on its four GPUs. The search runs again from its start: one worker of 24 trials on each of the ports 30757 and
30838 (48 trials, four at once; the GPU time of the search is the same). Study: `outputs/sl/search/search_lora/`.

**Result of the search (2026-12-11, 04:58 to 16:05 UTC; 48 trials, no failure; record `results/sl_search_lora/`).**
The search found no config that is above the base beyond the noise of a trial.

| | Trials | Mean of the trial values | SD | Lowest | Highest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Every trial | 48 | 0.5510 | 0.0043 | 0.5418 | 0.5639 |
| Rank 4 and 2 lines in a step, from trial 10 on (the region that TPE sampled) | 34 | 0.5505 | 0.0042 | 0.5418 | 0.5601 |

- **The base is the fifth of 48** (0.5573). Four trials are above it: trial 5 (0.5639), 45 (0.5601), 27 (0.5588), 28 (0.5581).
- **The best trial is not repeated by its neighbours.** Trial 5: head learning rate 2.6e-3, backbone 3.5e-4, LoRA 2.6e-4,
  rank 4, weight decay 0.016, GeneEffect weight 1.09, 2 lines in a step, stage one 2.8e-3. Its five nearest trials in
  the space (36, 46, 25, 47, 39) score 0.545 to 0.550, below the base. The value of a trial has an SD of about 0.004 at
  one place of the space, so 0.5639 is the highest of 48 noisy values, as expected (an inference).
- **The first three trials win on one fold.** Trial minus base on folds 0, 1, 2: trial 5 +0.002, +0.047, −0.028;
  trial 45 −0.013, +0.043, −0.021; trial 27 −0.014, +0.038, −0.019. Fold 1 has the widest spread (SD 0.013 against
  0.006 and 0.007).
- **No hyperparameter orders the trials strongly** (Spearman correlation with the value): backbone learning rate −0.42,
  head learning rate −0.36, stage one's learning rate −0.28; the LoRA's learning rate, its rank, the weight decay, the
  GeneEffect weight and the lines in a step −0.01 to +0.15. The lower learning rates of the base are not worse.
**Three-seed check of the best trial (2026-12-11; report `late_fusion_search_lora_seeds012`, record
`results/sl_search_lora/three_seed_report/`).** The base of the search and its best trial
(`configs/sl/search_lora_best.yaml`) at seeds 0, 1 and 2 on the SL split (`--tag search`), against the default with
the frozen encoder. The best trial of the search is not above the base of the search, and the LoRA is not above the
default.

**Table 22.1.** Mean of the four ranking metrics, mean over lines and over three seeds (higher is better).

| Model | Validation (17 lines) | Test (16 lines) | Test lines without measured GeneEffect (5) |
| --- | ---: | ---: | ---: |
| Default, frozen Stack-Large | **0.551** | **0.533** | 0.503 |
| LoRA rank 8, the base of the search | 0.544 | 0.530 | **0.504** |
| LoRA, the best trial of the search | 0.534 | 0.530 | 0.495 |

**Table 22.2.** The four ranking metrics on the two test sets, mean over lines and over three seeds (higher is
better).

| Model | Normalized AUPRC (16) | AUROC (16) | Recall @ top 10% (16) | NDCG @ top 10% (16) | Normalized AUPRC (5) | AUROC (5) | Recall @ top 10% (5) | NDCG @ top 10% (5) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default, frozen Stack-Large | **0.323** | **0.799** | 0.527 | **0.481** | **0.316** | **0.791** | 0.468 | 0.437 |
| LoRA rank 8, the base of the search | 0.321 | 0.798 | 0.522 | 0.478 | 0.314 | 0.790 | **0.469** | **0.442** |
| LoRA, the best trial of the search | 0.314 | 0.798 | **0.530** | 0.478 | 0.307 | 0.786 | 0.458 | 0.429 |

- **Arm minus the default, mean of the four metrics** (95% interval from a bootstrap of the lines), validation / 16
  test lines / 5 test lines: the base of the search −0.006 [−0.012, −0.001] / −0.003 [−0.009, +0.004] / +0.001
  [−0.012, +0.014]; the best trial −0.017 [−0.028, −0.007] / −0.003 [−0.012, +0.007] / −0.008 [−0.021, +0.005].
- **The search value did not carry.** The best trial was 0.0066 above the base in the search and is 0.010 below it on
  validation at three seeds (0.534 against 0.544), and equal on the 16 test lines.
- **Line use does not change**: arm minus the default −0.003 [−0.008, +0.001] and −0.003 [−0.010, +0.004] on
  validation.

### 22.2 Second search: the structure and the learning rates in one study (2026-12-11)

The user's direction of 2026-12-11: more values for the widths and the other structural hyperparameters, smaller
ranges for the less important ones, a 5-fold cross-validation with one run for a fold, and the embedding width as a
searched value. Config: `configs/sl/search_structure.yaml`, the same base
(`configs/sl/encoder_stack_live_lora_distinct_root.yaml`) and the same driver. One study holds the two kinds of
hyperparameter: TPE draws a width (one of a list) and a learning rate (a number) together, so no second stage is
necessary.

**How well the 3-fold value of the first search ordered configs (measured on its 48 trials).** The rank correlation
of two folds over the trials is −0.15, +0.08 and −0.25. The variance between trials is 0.59 times the noise inside a
trial. One fold value has a noise of 0.010 (SD), a 3-fold mean 0.0057; the highest of 48 such values with no real
difference is 0.5636 (observed 0.5639). A 5-fold mean has a noise of about 0.0045 (an estimate from these numbers), so
two configs must differ by about 0.018 before one trial each can show it.

| Hyperparameter | First search | Second search |
| --- | --- | --- |
| `model.width`: the width of a gene vector, of the basal state and of V | fixed, 32 (a constant in the code) | 8, 16, 32, 64, 128, 256 |
| `cells.subgroups.hidden`: the hidden width of the cell token map | fixed, 256 | 32, 64, 128, 256, 512, 1,024 |
| `encoder.rank`: the LoRA rank | 4, 8, 16, 32 | 2, 4, 8, 16, 32, 64 |
| `stage_two.learning_rate` | 3e-4 to 3e-3 | 3e-4 to 1.5e-3 |
| `stage_two.backbone_learning_rate` | 2e-5 to 5e-4 | 4e-5 to 2e-4 |
| `stage_one.learning_rate` | 3e-4 to 3e-3 | 4e-4 to 2e-3 |
| The LoRA's learning rate, the weight decay, the GeneEffect weight, the lines of a step | searched | the base's values |

- **`model.width` is a config value now** (`GeneLineModel(width=...)`; every config of the SL model holds
  `width: 32`, the value that the code had). The fusion layers keep twice the width and the adapter's bottleneck half
  of it: these are not searched on their own.
- **16 random trials before TPE** (`startup_trials`; Optuna's own number is 10). The first search went to one region
  (rank 4, 2 lines in a step) after 10 trials, on values with the noise of one trial.
- **GPU use.** Five folds on four GPUs: a worker keeps two trials at once, so that no GPU waits for the last fold of
  a trial. 40 trials are 200 runs, about 21 hours on the 8 GPUs.
- **Reading rule.** A config is above the base only if its value is above the base's by more than about 0.018, or if
  its neighbours in the space repeat it. Then it runs at three seeds on the SL split; the test metrics are the result.

Study: `outputs/sl/search/search_structure/` on the H20.

**Result (finished 2026-12-12, 40 trials; record `results/sl_search_structure/`): by the reading rule, no config is
above the base.** The base is 0.5648, the best trial 0.5678 (trial 39: width 256, hidden width 1,024, rank 8; +0.003,
and −0.010 to +0.016 in the five folds). TPE put 14 trials in the region of the best trial; their mean is 0.5626
(0.554 to 0.568), so the neighbours do not repeat it. Narrow embeddings are lower: width 8 and 16 give a mean of
0.544 and 0.549, width 32 to 256 0.560 to 0.564. Ranks 16 and 64 give 0.549 and 0.548, ranks 4 and 8 0.561 and 0.562.
No config goes to the three-seed check, and the search value is not a result.

## 23. The HAP1 map of Billmann 2026 in the benchmark (benchmark_v3, 2026-12-12)

The user's request of 2026-12-12: the label arm of the GI-definition design (branch `feat/gi-definition`, its
protocol §21.6) becomes a part of the standard benchmark build. `build_sl_study_benchmark` reads the 298 query screens
of Billmann 2026 (Cell 2026; Data S4, `data/sl_studies/raw/Billmann2026/`) with the reader `read_Billmann2026`
(`src/data/builders/sl_study_readers/gi_map.py`) and the rule row `Billmann2026` of `sl_label_rules.csv`, and writes
`data/sl_studies/benchmark_v3` (H20). A screen is one anchor list (as `Aregger2020`); a row keeps the qGI score, its
FDR, and the study's own call as its label (SL where the study's sheet of calls lists the row with a qGI below 0: its
standard rule, |qGI| > 0.3 and FDR < 0.1). Two rules remove overlap. The builder merges two library symbols of one gene
in a screen as the constructs of a pair (SL when either row is called; mean score, smallest FDR). A study in
`SUPPLEMENTS` (Billmann 2026) drops its row of a pair that another study labels in the same line (180,055 rows), so the
map adds pairs and no second label of a pair. The split does not change; HAP1 (ACH-002475) is a training line.

**Build check.** `benchmark_v3` has 8,011,812 rows: the 2,891,638 rows of `benchmark_v2`, equal in every column, and
5,120,174 new HAP1 rows in 298 screens (288 with both classes). The 600,505 validation and test rows are those of
`benchmark_v2`. The new rows are the rows of the label arm's file (`benchmark_v2_billmann`) with the same keys, but
66,082 are SL against the label arm's 66,011. The difference is the first rule: 17 genes of the TKOv3 library have two
symbols that map to one GeneEffect gene (4,894 rows, for example `C16orf47|ZFHX3`, `C2orf48|RRM2`); the label arm kept
the first symbol's row, the builder merges them, and 71 rows become SL. The kept training screens go from 113 to 401
and their SL pairs from 27,356 to 93,438 (92.7% of the kept SL pairs; 78.9% before).

**Runs.** The default of §20.9 with only the labels changed (`configs/sl/default_benchmark_v3.yaml`, runs
`default_benchmark_v3_seed{0,1,2}_billmann`, code `1db647cd`, H20 port 30757, the three runs on one GPU); report
`configs/sl/late_fusion_benchmark_v3.yaml` and harness `configs/sl/benchmark_v3.yaml` (run ids
`late_fusion_benchmark_v3_seeds012`, `benchmark_v3_seeds012`); record `results/sl_benchmark_v3/`.

**Table 23.1.** Mean of the four metrics, mean of three seeds, and the model on `benchmark_v3` minus the default with a
95% interval from a paired bootstrap of the lines. Higher is better; best in bold.

| Model | Validation (17 lines) | Test (16 lines) | Test lines without measured GeneEffect (5) |
| --- | ---: | ---: | ---: |
| Default, trained on `benchmark_v2` (§20.9) | **0.551** | 0.533 | **0.503** |
| Default, trained on `benchmark_v3` | 0.548 | **0.535** | 0.502 |
| `benchmark_v3` minus `benchmark_v2` | −0.003 [−0.010, +0.005] | +0.002 [−0.005, +0.010] | −0.001 [−0.012, +0.011] |

**Table 23.2.** Every metric on the two test sets, mean of three seeds (all 16 test lines / the 5 without measured
GeneEffect).

| Model | Normalized AUPRC | AUROC | Recall in the top 10% | NDCG in the top 10% |
| --- | ---: | ---: | ---: | ---: |
| Default, trained on `benchmark_v2` | **0.323** / **0.316** | 0.799 / 0.791 | 0.527 / 0.468 | 0.481 / 0.437 |
| Default, trained on `benchmark_v3` | 0.322 / 0.309 | **0.802** / **0.792** | **0.529** / **0.469** | **0.485** / **0.440** |

**Table 23.3.** Mean of the four metrics by pair stratum (harness Table 3 strata; a pair is seen when the same study
labelled it in a training line), mean of three seeds; lines in parentheses.

| Model | New pairs, validation (7) | New pairs, test (9) | Label agrees, validation (15) | Label agrees, test (13) |
| --- | ---: | ---: | ---: | ---: |
| Default, trained on `benchmark_v2` | **0.446** | **0.411** | 0.696 | **0.788** |
| Default, trained on `benchmark_v3` | 0.392 | **0.411** | **0.697** | 0.780 |

- **No gain and no loss.** Every interval holds 0; the run repeats the label arm of `feat/gi-definition` §21.6
  (−0.003 / +0.001 there).
- **New pairs.** Equal on test (0.411; seed by seed +0.016, −0.006, −0.011 against the default). On validation one seed
  of the default carries its mean (0.400, 0.531, 0.408 against 0.396, 0.391, 0.388).
- **Seeds agree more.** Two seeds on `benchmark_v3` agree at a rank correlation of 0.723 / 0.759 in a line
  (validation / test), against 0.692 / 0.732 on `benchmark_v2`. The model does not use its own line more (own score
  minus the mean on four other lines' inputs: +0.003 / −0.000).
- **Why so little.** As in §21.6: a HAP1 row of the new study exists for few SL rows of the held-out lines, and the
  study seldom calls them SL; a negative GI in HAP1 is seldom the SL call of another line's screen.
- **Configs.** The SL configs keep `benchmark_v2` (their runs and the default's numbers are on it); a config that
  trains on the map names `benchmark_v3`.

## 24. Rebuilt SL benchmark (2026-12-12)

Use `data/sl_studies/benchmark_v2/labels.parquet`. The original `benchmark/` (v1) is unchanged.
The names in §23 refer to the retired builds. Commit `5fc8e81c` holds their comparison configs.
The rebuilt v2 preserves all 8,011,812 rows of the former v3, including Billmann. The builder at
`5df6bafd` added 90,105 rows with 1,895 SL calls. The total is 8,101,917 rows across 612 screens.

| Study and source | Line | Side | Rows | SL | Rule |
|---|---|---|---:|---:|---|
| [Hayward](https://doi.org/10.1038/s41587-026-03339-2), Table 3-3 | MCF10A | Validation | 26,611 | 974 | Integrated GI z below 0 and negative FDR below 0.1 |
| Hayward, Table 3-6 | RPE-1 | Training | 26,369 | 873 | Same rule, integrated within RPE-1 |
| [Schoot Uiterkamp](https://doi.org/10.1038/s41467-026-79311-0), S1A–C | RPE-1 | Training | 18,035 | 46 | Tested genes in S1A with SL calls from S1C |
| [Maric](https://doi.org/10.1038/s41467-025-63349-7), Data 2 | eHAP | Training | 19,090 | 2 | Day 16 WT versus EXO1 KO, positive LFC and positive-tail FDR below 0.05 |

The TRIP13 workbook lists 46 SL genes including ANAPC15 and 74 synthetic-viable genes including SKA1–3.
The text reverses the counts. We use the workbook calls and leave the gene scores and FDRs missing.
For EXO1 the day-6 sheet contains only selected genes. We applied the benchmark FDR rule to day 16
because the authors gave no numeric cut. This calls ACAD10 and RMI2. FANCG and ZRSR2 do not pass that cut.
Excel date recovery left duplicate symbols for MARCH1 and MARCH2. Both pairs remain unlabelled.

The split stays fixed. All 312,012 test rows match the prior builds. Validation gains one MCF10A screen.
Do not compare validation scores across the rebuild or reuse earlier validation predictions for the new screen.
No model results in §23 or earlier use the rebuilt labels.

[Lin](https://doi.org/10.64898/2025.12.18.695201) remains pending as `Lin2025_modules`.
The [PMC supplement](https://pmc.ncbi.nlm.nih.gov/articles/PMC12724552/) lists the data separately.
The cited GitHub repository returned 404. The methods PDF supplies no per-line score tables.

## 25. Loss comparison on benchmark v2 (2026-12-12)

**Question.** Do the quantitative screen scores improve the ranking of the binary SL calls in held-out lines when
they enter the loss in another way than the full soft target? Design: `docs/specs/2026-12-12-sl-v2-losses-design.md`
(local). The user approved five objectives, three seeds for every setting, a loss-only Optuna search on the fixed
split, and no cross-validation. This study overrides the two-new-arm limit and the seed-0 promotion rule for this
comparison alone.

**Shared model.** `configs/sl/v2_losses_base.yaml`: trial 39 of the structure search (§22.2), copied at full precision
(Stack-Large with a LoRA of rank 8, width 256, a cell-token hidden width of 1,024, the pair head in two parts,
`row_draw: distinct_root`, the learning rates, phases and GeneEffect weight of the trial) on the rebuilt labels (§24).
Only the objective, the seed and the run id differ between the 96 runs. No earlier run or score is reused.

**Objectives** (q: the average rank of a training row's oriented score in its class of its screen over the finite
scores, `row_values.class_percentile`; `u`: the not-called knots of the soft target; b(z, t) = softplus(z) − tz):

| Objective | Pair loss of a visit of a line | Coefficient |
| --- | --- | --- |
| Hard cross-entropy | mean b(z, y) | — |
| Full soft target (primary baseline) | mean b(z, t), t = u(q) for not called, the called knots for called | — |
| Asymmetric soft target | mean b(z, t), t = a u(q) for not called, 1 for called | a in [0.25, 2]; presets 1, 0.5, 1.5 |
| Confidence-weighted cross-entropy | sum w b(z, y) / sum w, w = 1 − 2a u(q) for not called, 1 for called | a in [0.25, 2]; presets 1, 0.5, 1.5 |
| Cross-entropy plus ordinal term | mean b(z, y) + λ sum_g (n_g / n) R_g | λ in [0.01, 0.5], log; presets 0.10, 0.03, 0.30; gap 0.5 |

R_g is the mean softplus(z_j − z_i) over the ordered pairs of sampled rows of one screen and one class with finite q
and q_i − q_j ≥ 0.5 (0 without one). A row without q keeps its hard label and weight 1 and has no comparison. The
draws, the benchmark labels and the evaluation do not change; each objective applies in both phases of stage two.

**Search** (`src/experiments/sl/loss_search.py`, `configs/sl/v2_losses.yaml`). One Optuna study for each of the
three coefficients, TPE with three startup trials (seed 42; the sampler's random state is kept in the study's
`samplers/` folder, so the asks of a study are one seeded stream on any worker and after a restart), the three presets first and at the same time, then seven trials asked one after
the other. The value of a trial is told after its three seeds finish: the mean over the 17 validation lines of each
line's mean over seeds and the four metrics. The normalized AUPRC on validation still selects each run's epoch and
phase. Each study's best trial (the earliest on a tie) is frozen in `selected.json`; the 15 checkpoints of the five
arms are then scored on test once from `best.pt` (the restored model must give its validation metrics again), with
no retraining or ensembling. 96 training runs: 2 × 3 controls and 3 × 10 × 3 search runs.

**Result (2026-12-13).** All 96 training runs and the 15 test scorings finished without a failure (code `15e8cf2a`,
both H20 containers; record `results/sl_v2_losses/`). Validation chose asymmetric scale 1.838 (trial 8), confidence
weight scale 1.959 (trial 7) and ordinal weight 0.128 (trial 7). Mean of four metrics, three seeds, validation / 16 /
5 test lines:

| Objective | Validation (17) | Test, all 16 | Test, 5 without GeneEffect |
| --- | ---: | ---: | ---: |
| Hard binary cross-entropy | 0.541 | 0.543 | 0.489 |
| Full soft target (base) | 0.551 | 0.544 | 0.502 |
| Asymmetric soft target | 0.547 | 0.544 | 0.492 |
| Confidence-weighted cross-entropy | 0.547 | 0.547 | 0.491 |
| Cross-entropy plus ordinal term | 0.555 | 0.544 | 0.496 |

No objective is above the full soft target beyond noise: on validation the ordinal term is +0.004 (95% interval
−0.001 to +0.009), the other two new objectives −0.004; on the 16 test lines every difference to the base is at most
+0.003 with intervals across zero. Hard cross-entropy is below the base on validation (−0.010, −0.019 to −0.002).
After this result the user adopted the confidence-weighted cross-entropy as the default objective, for its rationale
(§26).

## 26. Default: evidence-weighted binary cross-entropy (2026-12-13)

**Decision.** The user adopted the confidence-weighted cross-entropy of §25 as the objective of the default model, under
the name **evidence-weighted binary cross-entropy** (in code: `stage_two.score_loss.form: weighted`). The default is
`configs/sl/default_evidence_weighted_bce.yaml`, and its result is the three runs
`v2_losses_confidence_weighted_bce_trial07_seed{0,1,2}` of the loss comparison (`outputs/sl/embedding/` on the H20,
record `results/sl_v2_losses/`). The config file equals the resolved config of each of the three runs but for the seed
(checked 2026-12-13). No run trained, searched or scored on test for this decision. The default of §20.9
(`configs/sl/objective_soft_target_full_same_line_distinct_root.yaml`: frozen Stack-Large, width 32, the full soft
target, the benchmark before §24) is historical. The full soft target, hard cross-entropy, the asymmetric soft target
and the ordinal term stay as ablations (§25).

**Model.** Trial 39 of the structure search (§22.2) at full precision. Stage one: the frozen gene sources (function
text, ESM C 600M, STRING) through their MLPs into the gene vector $u_g \in \mathbb{R}^{256}$; the line's mean Stack-Large
cell embedding (1,600 values; 32 offset-aligned pseudo-cells for a bulk-only line) through
RMSNorm, Linear(1,600 → 1,024), GELU and Linear(1,024 → 256, zero start) into the basal state $h(c)$; the conditional
adapter gives $V(g,c) = u_g + A([u_g; h(c)])$, pretrained on GeneEffect of 928 fit lines. Stage two: the pair head in two
parts (§16) on 80 training lines (44 single-cell, 36 bulk-RNA), `row_draw: distinct_root`; a frozen phase, then the
whole model, in which a LoRA of rank 8 on Stack-Large trains (learning rate $10^{-4}$; each training line reads a random
set of 256 of its cells through the encoder, §21). Learning rates: stage one $8.61 \times 10^{-4}$, the head
$6.06 \times 10^{-4}$, the backbone $4.55 \times 10^{-5}$.

**Objective.** For a training row $i$ with the experimental label $y_i \in \{0, 1\}$ and the logit $z_i$, $q_i$ is the
percentile of its oriented screen score inside its screen and class over the training rows with a finite score
(`row_values.class_percentile`), and $t(q)$ is the piecewise-linear not-called knots of the full soft target
((0.25, 0), (0.65, 0.015), (0.875, 0.11), (0.975, 0.21)). The weight is $w_i = 1 - 2a\,t(q_i)$ for a not-SL row with a
finite score and $w_i = 1$ for every other row; the pair loss of a visit of a line is
$\sum_i w_i\,\ell(z_i, y_i) / \sum_i w_i$, with $\ell$ the binary cross-entropy on the 0/1 label. Trial 7 of the
loss search gives $a = 1.9593532842199926$ (`selected.json`), so $0.177 \le w_i \le 1$; the mean weight of a not-SL
training row is 0.851 (seed 0). The draws, the labels of the benchmark and the evaluation do not change.

**Rationale.** The experimental binary call stays the target of every row: the loss does not replace a label with a
soft value. The quantitative evidence of the screen only lowers the contribution of a not-SL row whose score inside its
own screen and class lies near the SL side, that is, an uncertain negative. The weights are normalized in each visit,
so the scale of the loss does not change with the share of uncertain negatives.

**Result** (three-seed means; line means; higher is better; the record's Tables 1 to 3):

| Model | Validation (17), mean of four | Test 16: normalized AUPRC / AUROC / recall / NDCG @ 10% | Test 16, mean of four | Test 5, mean of four |
| --- | ---: | --- | ---: | ---: |
| Default: evidence-weighted cross-entropy | 0.5467 | 0.335 / 0.806 / 0.544 / 0.501 | 0.5466 | 0.4906 |
| Ablation: full soft target | 0.5509 | 0.332 / 0.808 / 0.540 / 0.497 | 0.5440 | 0.5018 |

**Claim boundary.** The objective was adopted after the comparison, for its rationale. Validation did not choose it
among the objectives: its validation mean is the fourth of five (§25), below the ordinal term, the full soft target and
the asymmetric soft target. No difference between it and the full soft target is statistically significant
(validation −0.0042, 95% interval −0.0128 to +0.0045; 16 test lines +0.0026, −0.0073 to +0.0127), and the test
difference is inside the training noise of §10. Validation chose only its coefficient $a$, inside its own study. The 5 test lines without measured GeneEffect
are reported and do not enter the decision.
