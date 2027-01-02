# Experiment Protocol: Held-Out-Cell-Line SL Ranking

Living protocol, updated 2027-01-02. It holds the current method of **context-specific SL ranking in held-out
cell lines** under [the research blueprint](01-blueprint.md): objective (§1), metrics and test sets (§2), rules (§3),
label ceilings (§4) and the default model (§26). Data documentation: [SL benchmark methods](data/sl-benchmark-methods.md) and [rationale](data/sl-benchmark-rationale.md). Commands:
[runbook](../hpc/README.md).

**History is in the experiment registry, not here.** The studies §5 to §25 (their arms, tables, readings and decisions)
are in `results/registry.sqlite`, which `src.experiments.registry` rebuilds from the records in `results/` and from
verbatim snapshots of this file (`results/_registry/sources/`; the full text is also at
`git show 19e03c75:docs/04-sl-ranking-protocol.md`, and the text before the trim of 2026-12-03 at
`git show a2bdeca:docs/04-sl-ranking-protocol.md`). A reference such as "SL protocol §19" in code, configs or docs names
the registry study `sl-19`:

```bash
uv run python -m src.experiments.registry show §19             # metadata, decisions, records, headline table
uv run python -m src.experiments.registry search "soft target" --kind decision
uv run python -m src.experiments.registry compare §25           # the arms of the study's records, with contrasts
uv run python -m src.experiments.registry list --kind study --status closed --json
```

## 1. Objective and prediction unit

For each held-out cell line $c$, rank canonical unordered gene pairs $(a, b)$ using its basal single-cell transcriptome
and gene features. Output a positive-is-SL score $s(a, b \mid c) = s(b, a \mid c)$ (for an anchor screen, gene $a$ is
the anchor and $b$ is the candidate partner). No measured GeneEffect or SL label from $c$ may enter the deployable
feature path.

The primary question is whether a model reading a cell line's basal profile produces a context-specific SL ranking that
generalises to **unseen cell lines** beyond pair identity, pan-essentiality, and context-ablated baselines.

## 2. Metrics and test sets

Benchmark: `data/sl_studies/benchmark_v2/labels.parquet` as rebuilt on 2027-01-02 (8,101,882 rows in
612 screens, labels SHA-256 `268edf40…`; [methods and preprocessing](data/sl-benchmark-methods.md)), 113 eligible lines (76 train, 17 validation and 20 test). The
split of 2026-12-13 (`configs/benchmarks/cell_line_sl_split.json`, [methods §5](data/sl-benchmark-methods.md#5-cell-line-split)) puts every Perturb-seq line and its patient
on the training side; do not compare validation or test scores across it or across the label rebuild of 2027-01-02.

- **Ranking unit for all SL benchmark runs** (`ranking_unit: line_study`). Within a split, pool the labelled genetic rows of each (cell line, study) across screens and designs. Keep each observation. Require both classes after pooling. Compute the four metrics once per pool, average pools equally per line, then average lines equally. Use this rule for validation, controls and test. This includes two-stage baselines and rescoring. Keep earlier per-screen results separate. Recompute metrics from row scores before comparing models. A change in validation ranking can also change checkpoint selection.
- **Four ranking metrics** (`src/experiments/sl/benchmark_baselines.py`)
  1. **Normalized AUPRC** (chance-corrected AUPRC): $(\mathrm{AUPRC} - \pi) / (1 - \pi)$, where $\pi$ is the ranking list's
     positive rate (0 for a tie across the list, 1 for perfect).
  2. **AUROC**.
  3. **Recall @ top 10%**: share of SL pairs in the top 10% of the ranking list, divided by $\min(\text{SL pairs}, \text{top 10\%})$
     so a perfect ranking always scores 1.
  4. **NDCG @ top 10%**: top-10% recall with each place weighted by $1/\log_2(\text{place}+1)$, divided by the ideal
     ranking (replaced recall at 10% FPR on 2026-12-02).
- **Arm-comparison score:** `four_metric_mean`, the plain mean of the four metrics per line, compared between arms via
  a 95% paired line bootstrap (`paired_differences`, harness Tables 5 and 8).
- **Two test sets** (reported in `model-status.html` Table 1 and harness Table 7):
  1. **All test lines** (20 lines).
  2. **Test lines without measured GeneEffect** (3 lines: MeWo, MP41, SK-MEL-5 — a subset of the 20).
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

### Table II. Pooled pair diagnostic

The preceding hierarchical metrics and the selection rules in §3 apply to Table I.
For [Table II](../src/experiments/sl/pooled_pairs.py), use the original split and saved
matched scores. Keep the basal input of each line. Use the exact Table I training
mask on the archived rows for each fit. Only two-class genetic line and study pools,
including eligible bulk training lines, establish SL exposure. Count eligibility, independent of sampler draws.
Use `pooled_score` for Table II. Subtract the mean SL head logit for a fixed panel of up to 1,024
unique combinatorial training pairs (sorted by gene indices, sample without replacement,
random state 0) on the same line. In an anchor screen keep the anchor and use the same
panel partners. No held-out observations enter the panel or set a scale. Report the
raw logit separately as a diagnostic. Table I and selection always use the raw score.
For validation, test and the descriptive test subset without measured GE, rank
all genetic observations together within each of five pools. The [Table II display](../model-status.html#t2)
uses only global seen and global new on test lines. The other pools remain in the diagnostic record.

[Table III](../model-status.html#t3) uses Table I scoring on all pairs in the three test lines
without measured GeneEffect. Use the same pooled lists and average studies within each line and then lines equally. This subgroup is descriptive.

| Pool | Membership |
|---|---|
| All | Every genetic observation with a label in the archived model rows |
| Study seen | Same study, gene A and gene B in a training row |
| Study new | No such row and the genes meet the coverage rule below |
| Global seen | Same unordered pair in any training study |
| Global new | No such pair and the genes meet the coverage rule below |

For new pairs require both genes in the training rows. In an anchor screen
require only the partner, as in the earlier diagnostic. The two new pools overlap.
A study-new pair can be globally seen. The same pair can occur in validation and
test. This diagnostic measures exposure to SL labels. It does not enforce a new
pair split or exclude pairs from auxiliary sources.

Keep single-class screens and repeated observations. Join by line, design and
the two gene columns. Reject missing or duplicate score keys. Compute AP and the
four §2 metrics on each pooled list at each seed. Normalize AP by the pooled
positive fraction. Keep the tie and fractional top-10% rules of Table I. Report
the mean and sample SD across seeds 0–2. Only the four original metrics enter
the four-metric mean. Record line coverage, prevalence and the largest line share.
For paired AUROC differences from the default, resample whole lines 2,000 times
with replacement and recompute pooled AUROC, including comparisons between lines.
Discard draws missing either class and report the number retained.
The scorer also writes the same metrics for the rows of each pool inside each screen
with both classes (`screens.csv`). These hold no comparison between screens. With
`--unified ARM...` it reads runs of the unified study; the first arm is the reference
of the paired differences.

Large screens can dominate. Score scales can differ across screens. Pooled
performance alone cannot establish cell-line specificity. Never use Table II
to select a model, epoch, phase or hyperparameter.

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
  on validation, all test lines and the test lines without measured GeneEffect; then every metric on both test
  sets. A table of seed 0 alone is for arms in development only (the seed-0 screen of
  a study, named so in its caption). The two-seed ensemble of §10 is an analysis, not a part of the default report.
  The studies up to §12 gave their seed-0 screens and three-seed contrasts before this rule.
- **The test lines without measured GeneEffect decide nothing (the user's rule of 2026-12-04).** They (3 lines
  since 2026-12-13, 5 before) keep their columns in every report. No choice reads them: not the final model, not the
  default, not an arm, and not a statement that one model is above or below another. So few lines are too few for a
  stable difference. A choice reads validation (the rules above); all test lines are the result.
- **Records (2026-12-13).** A result goes to `results/<run>/` and to the experiment registry
  (`results/registry.sqlite`, below); a study's status, outcome and decision go to `results/_registry/studies.yaml`.
  This protocol changes only when a method, a metric, a rule or the default changes.
- **Identity and split authority.** Join lines by DepMap ModelID or the reviewed ID in
  `configs/benchmarks/sl_line_identities.csv` (Cellosaurus accession or `SL-<study>-<line>`), never by informal name
  (`K-562` ≠ `K562`). A line needs basal scRNA and study labels to enter the single-cell SL split; measured GeneEffect
  supervises stage one only.
- **No per-context z-scoring.** Fit scalers, calibrators, and thresholds on training only. **Per-line z-scoring of
  predictions is forbidden** (consumes the test line's distribution).
- **Common universe and reporting.** Score all arms on one label-independent pair universe. For baseline adapters
  sharing `hpc/common/sl_common.py`, uncovered rows receive the median of covered held-out rows; models reading gene
  order preserve the stored order (23% of rows have `gene_a > gene_b`). Require every gene in a genetic anchor to have an index. For a composite,
  take the mean of its component vectors after encoding and keep one experimental label.
  For pair identity, a study absent in training ties at the eligible training hit rate.
  Report every test line. Never drop a line after inspecting its result.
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

## Studies §5 to §25 (in the registry)

Status: *default* or *base* (the study set the default or the base of its date), *closed* (the record closes the
route), *no-gain* (no arm above the base), *analysis* (review, diagnosis or plan), *benchmark* (a change of the labels),
*method* (a model definition). The outcome is a short summary; the registry holds the verbatim text. "Record" is the
folder under `results/`; "—" means that no local record exists (the outputs are on the H20 only).

**Scientific boundaries that the studies set.** Closed routes (not open work): context inputs (§5, §6), head variants
(§6, §16, §17), fusions (§9, §10), the knowledge stream (§11), regularizer switches (§12), weight averaging (§14), other
or trained-in encoders (§18, §21), second-order pair channels and static pair sources (§19, §20.3), the pair lookup,
objectives, samplers and mining (§20, §25), both hyperparameter searches (§22). No model uses its own line more than
four other lines' inputs (§7, §16, §18.2, §21). Seeds agree at a rank correlation of only 0.67 to 0.74 in a line, so a
test difference of about 0.02 between two arms is training noise (§10). The pair lookup of the training labels
(`model.pair_lookup`) is a control, never the model (§20.1). The pairs whose label differs between lines decide nothing
(§20.5).

| § | Date | Status | Outcome | Record |
| --- | --- | --- | --- | --- |
| §5 | — | method | The contextual gene-embedding model (first form, width 32, linear head); no context input above the linear head on test | `sl_line_context_seed0` |
| §6 | — | no-gain | Normalized AUPRC selection; head study, 21 context-input arms and the Qwen3 text encoder give no gain over the linear head | `sl_auprc_selection_seed0`, `sl_auprc_selection_seed0_cleanup` |
| §7 | — | no-gain | Basal input gate: the trained default does not use its basal cells; mean-token dropout does not change that | `sl_basal_input_seed0` |
| §8 | — | no-gain | Cell-embedding representations: no arm above the basal mean token | — |
| §9 | — | no-gain | Fusions of the gene vector with the basal state: no arm with one basal input above the default over three seeds | `sl_fusion_seed0` |
| §10 | — | closed | Late fusion of the two basal inputs equals a two-seed mean of one input; Gate 2 closed by the user (2026-12-04) | `sl_fusion_seed0` |
| §11 | — | no-gain | Knowledge stream (Cellosaurus text on the gene vector): no text arm above the default | `sl_knowledge_seed0` |
| §12 | 2026-12-04 | analysis | Training and evaluation review: gradient-norm limit and input norm do not raise SL; the default does not change | — |
| §12, second review | 2026-12-04 | analysis | Second review of the same code; one generator for each part of training | — |
| §13 | 2026-12-04 | closed | Native basal routing with a paired alignment: no routing arm above the default; route closed by the user (2026-12-04) | `sl_native_routing_seed0` |
| §14 | 2026-12-04 | no-gain | Weight averaging (EMA) in stage two does not move the score | — |
| §15 | 2026-12-04 | analysis | Tx1 alone: the fixes made the pathway healthy and did not make it learn the line | `sl_native_routing_seed0`, `sl_tx1_fix_seed0` |
| §16 | 2026-12-04 | closed | Pair head in two parts and the cross-line loss on its line part: Gate 4 closed with the default as the base | — |
| §17 | 2026-12-05 | no-gain | Pair head centred on the training lines: a null, as the design expected | — |
| §18 | 2026-12-05 | no-gain | Replacement transcriptome encoders (Stack-Large, SE-600M, EmBER): SL within 0.006 of Tx1-3B alone | — |
| §18.1 | 2026-12-06 | no-gain | The encoders on the heads of Gates 4 and 5 and a nonlinear probe: the result of §18 holds | — |
| §18.2 | 2026-12-06 | default | Default from 2026-12-06: Stack-Large alone with the pair head in two parts (encoder_stack_decoupled.yaml) | — |
| §19 | 2026-12-06 | closed | Second-order identification from the stage-one fit lines (reporter channels, natural loss, DNA partner loss) | — |
| §19.1 | 2026-12-06 | no-gain | Reporter channels: no reporter arm raises SL in held-out lines | `sl_idgap_w1` |
| §19.2 | 2026-12-06 | no-gain | Natural loss, Hallmark scalar, DNA partner loss: no arm passes the admission rule | `sl_idgap_w2` |
| §19.3 | 2026-12-07 | no-gain | Clean stratified reporters (Revision 2, Wave 1R): one deployable arm passes validation | `sl_idgap_r2` |
| §19.4 | 2026-12-07 | no-gain | Contrastive natural loss and DNA paralog loss (Wave 2R): no arm passes the admission rule | `sl_idgap_r2` |
| §19.5 | 2026-12-08 | closed | Synthesis of Waves 1-2 and Revision 2 | — |
| §20 | 2026-12-09 | analysis | Root-cause plan: the objective, a pair lookup and the line draw | — |
| §20.1 | 2026-12-09 | analysis | First wave; the user's decision: the pair lookup is a control, not a model of this work | `sl_rootcause_w1` |
| §20.2 | 2026-12-09 | no-gain | Calibrated soft target and focal loss; the calibrated ramp later judged not sound (§20.5) | `sl_rootcause_w1` |
| §20.3 | 2026-12-09 | no-gain | Pair-embedding arms (branch feat/pair-embedding): no second-order signal that the default lacks | `sl_rootcause_w1` |
| §20.4 | 2026-12-10 | analysis | The full soft target: a target on every row of both classes | `sl_rootcause_w1` |
| §20.5 | 2026-12-10 | base | Base from 2026-12-10: the full soft target with the knots of the same-line reference; objective chosen by soundness | — |
| §20.6 | 2026-12-10 | analysis | The distinct row draw | `sl_rootcause_w1` |
| §20.7 | 2026-12-10 | analysis | Line weight of the distinct row draw; an epoch as one pass over the lines | `sl_rootcause_w1` |
| §20.8 | 2026-12-10 | analysis | Validation after several passes over the lines | `sl_rootcause_w1` |
| §20.9 | 2026-12-10 | default | Default from 2026-12-10: the full soft target, distinct rows, square-root line weight | `sl_rootcause_w1` |
| §21 | 2026-12-10 | no-gain | Stack-Large trained inside the SL model (LoRA, every weight): no arm above the base | `sl_encoder_finetune` |
| §22 | 2026-12-10 | no-gain | Hyperparameter search with a cross-validation over lines: no config above the base beyond trial noise | `sl_search_lora` |
| §22.2 | 2026-12-11 | no-gain | Structure and learning-rate search: no config above the base by the reading rule; trial 39 is the best trial | `sl_search_structure` |
| §23 | 2026-12-12 | benchmark | HAP1 map of Billmann 2026 in the benchmark (v3): no gain and no loss | `sl_benchmark_v3` |
| §24 | 2026-12-12 | benchmark | Rebuilt benchmark_v2 (8,101,917 rows, 612 screens); test rows unchanged; Lin 2025 pending | — |
| §25 | 2026-12-12 | no-gain | Loss comparison on the rebuilt v2: no objective above the full soft target beyond noise | `sl_v2_losses` |

## 26. Default model (2026-12-29)

[Unified multitask Stack-Large LoRA](../configs/sl/unified_u1.yaml) (`unified_u1`) trains SL ranking and DepMap
GeneEffect regression jointly from the first update on a shared conditional adapter, using the CM-MIS sampler and
pairwise loss within a line and study ([trainer](../src/experiments/sl/unified.py), [model](../src/model/sl_unified.py)).
The [launch instructions](../hpc/README.md#the-default-sl-protocol-26) use the same configuration for each seed. It
inherits its data, encoder, sampler and optimizer settings from `configs/sl/cm_mis.yaml` (the previous two-stage
default from 2026-12-15).

- **Gene vector.** $u_g = \sum_s P_s(k_{gs}) + r_g \in \mathbb{R}^{256}$: $k_{gs}$ are the frozen, mean-centred gene
  sources (`gene_text` function text, `esmc_600m` ESM C 600M, `string_space` STRING), $P_s$ their projections, and $r_g$
  a free per-gene deviation that starts at zero.
- **Basal state.** The line's mean Stack-Large cell embedding (1,600 values; a bulk-only line reads 32 offset-aligned
  pseudo-cells from its DepMap bulk RNA) through RMSNorm, Linear(1,600 → 1,024), GELU and Linear(1,024 → 256, zero
  start) gives $h(c)$. No line reads a basal mean token (`cells.mean_token_dropout: 1`; one subgroup). A LoRA of rank 8
  on Stack-Large trains from step one (learning rate $10^{-4}$; each training line reads a random set of 256 of its
  cells through the encoder); the base Stack-Large weights stay frozen.
- **Shared fusion.** The conditional adapter $V(g, c) = u_g + W_\text{up}(\mathrm{GELU}(W_\text{down}[u_g ; h(c)]))$,
  with a zero $W_\text{up}$ at the start and a bottleneck of 128, produces the shared gene-in-line representation read by
  both task heads.
- **SL pair head in two parts** (`model.head: decoupled`, §16). With $\phi(x, y) = [x + y ; x \odot y]$ and $\bar V_g$
  the gene's embedding on the reference input (no cells, no basal mean token, no context input: the same in every line),
  $$s(A, B, c) = \underbrace{w_p \cdot [\phi(\bar V_A, \bar V_B) ; \text{flag}] + b}_{s_\text{prior}(A, B)}
  + \underbrace{w_d \cdot \big(\phi(V_A(c), V_B(c)) - \phi(\bar V_A, \bar V_B)\big)}_{\Delta s(A, B, c)},$$
  where `flag` marks a combinatorial pair and $w_d$ starts as a copy of $w_p$. The score is symmetric in $A$ and $B$.
- **Auxiliary GeneEffect readout.** A shared MLP readout ($256 \to 128 \to 1$ with GELU) maps $V(g, c)$ to the
  globally centred and scaled DepMap GeneEffect target $(\text{GeneEffect} - c_0)/s_0$ with an MSE loss over the 974
  fit lines (373 with cells, 68 of them SL training lines; 36 patient-disjoint early-stop lines held out; no validation
  or test line or patient enters the fit or statistics).
- **Single-stage joint training.** There is no separate GeneEffect pretraining stage and no frozen-head phase. Each
  update draws one CM-MIS SL batch across eligible training lines (168 coverage slots, 88 replay slots, stratified
  negatives within each line and study) and one GeneEffect block (32 lines × 512 genes) from independent seeded generators, and
  takes one AdamW step on the unit-weighted sum $\mathcal{L}_\text{SL} + \mathcal{L}_\text{GE}$. Learning rates:
  SL head $6.06 \times 10^{-4}$, remaining backbone and GE readout $4.55 \times 10^{-5}$, Stack-Large LoRA $10^{-4}$.
  Validation is scored every 200 updates (at most 30 checks, patience 5).
- **SL objective.** For each positive score $s_+$, the [pairwise loss](../src/training/cm_mis.py) compares
  negatives from the same line and study, including other screens, using $\operatorname{softplus}(s_- - s_+)$. Each term carries the
  negative's evidence weight and stratum correction. The loss averages the slot sums with their
  multiple importance weights. The evidence weight is 1 when the score is missing. For a scored negative,
  its within-class percentile $q$ in the original experimental screen gives weight $1-2a t(q)$. The config sets the scale $a$
  and the interpolation knots for $t$. The [sampler](../src/data/cm_mis.py) sets those weights.
- **Selection and outputs.** Validation normalized AUPRC selects the checkpoint (§3). A run writes `run_manifest.json`,
  `states/initial.pt`, `resume.pt`, `best.pt`, `scores/` (including `mean_input`, `other_line`, `no_cells` and
  `pooled_cells` controls), `predictions.parquet` and `metrics.json` under `outputs/sl/unified/<run_id>/`.
- **Earlier screen result.** On the 2026-12-13 split, the mean of the four metrics over seeds 0–2 is 0.5411 on validation,
  0.5513 on all 20 test lines (normalized AUPRC 0.3054, AUROC 0.8274, Recall@10% 0.5655, NDCG@10% 0.5071) and 0.6954
  on the 3 test lines without measured GeneEffect (normalized AUPRC 0.5008, AUROC 0.9262, Recall@10% 0.6791, NDCG@10%
  0.6758). Matched minus mean basal input lift is +0.0575 on validation, +0.0204 on all 20 test lines and +0.0514 on
  the 3 test lines without measured GeneEffect. The record is in `results/sl_unified_20261218/` (72-run unified study).
  The pooled Table II scores of `unified_u1` are in `results/sl_unified_pooled_pairs_20261230/`.
