# Research roadmap

**Goal** Improve synthetic lethality (SL) ranking in held-out cell lines, including on unseen gene pairs.

## 1. Can additional perturb-seq data improve SL prediction?

For §1.1–1.2, use two-stage [Stack-Large LoRA](../configs/sl/cm_mis.yaml) as the baseline; §1.3.1 promotes unified multitask [Stack-Large LoRA](../configs/sl/unified_u1.yaml) (`unified_u1`) as the default. Keep the CM-MIS sampler and pairwise loss
fixed during SL training. The split has 76 training, 17 validation and 20 test lines. Use only training data for the probes.

### 1.1 What do measured responses add to V(g,c)?

- [x] Prepare the [Perturb-seq collection](data/perturbseq.md).
- [x] Test measured responses against static gene features for strong negative genetic interactions (GI) in K-562.
- [x] Check all 34 datasets for coverage of genes, pairs, controls and experimental conditions.
- [x] Measure the noise of each response profile from disjoint halves of its cells and controls.
- [x] Compare six response representations: raw delta, highly variable genes, response PCs, denoised response PCs, reproducible response genes and the frozen Stack-Large delta.
- [x] Compare frozen stage-one V(g,c) with and without responses ([Perturb-seq probe](../src/experiments/sl/perturbseq_probe.py)) in every eligible dataset, including hTERT-RPE1 where coverage permits.
- [x] Hold out pairs and genes separately. Compare matched, other-line, pooled and shuffled responses.
- [x] Separate response magnitude, target change and profile components.

### 1.2 Can the gene representation use basal data to improve SL ranking in unseen lines?

- [x] Audit V(g,c) of Stack-Large LoRA at the start, after stage one and after stage two ([representation audit](../src/experiments/sl/representation_audit.py)): geometry, gene and line parts, gradients, and frozen readers of GeneEffect, measured responses and SL.
- [x] Compare the sum with ridge and MLP readers of frozen stage-one V. They read the lines equally, because the line part of V is in the sum direction only. The basal state h(c) holds more line information than V shows.

- [x] Implement the readouts, fusions, targets and widths of the four comparisons as one config each ([HPC guide](../hpc/README.md#representation-studies-roadmap-12)). Each run keeps the model as built, after stage one and after stage two.
- [x] **1.2.1 Readout.** Compare sum, linear and shared MLP on 974 GeneEffect (GE) fit lines at seeds 0–2. The MLP leads sum on frozen validation SL but trails after joint training. Its lower stage-one effective rank and changed pair geometry do not establish a loss of transferable information.
- [x] **1.2.2 Fusion.** Compare the adapter, multiplicative fusion and FiLM with the shared MLP. Keep the adapter for the target comparison. The default remains sum with the adapter. Validation four-metric means across seeds 0–2 were 0.534 for sum, 0.533 for linear and 0.514, 0.495 and 0.476 for the MLP with the adapter, multiplicative fusion and FiLM respectively.
- [x] **Joint training and modulation.** [Checkpoint and score diagnostics](../src/experiments/sl/arm_diagnostics.py) show no clear recovery when the adapter MLP uses SL alone or GE weight 0.1. The other fusions gain from basal data on training lines and lose on held-out lines. Removing FiLM scale recovers most of the validation loss. Cross-line ordering stays near chance on held-out lines.
- [x] **Within-screen pair transfer.** All three MLP variants trail the default on seen test pairs. On study-specific new pairs they trail on validation (6 lines) and lead on test (7 lines). Omitting one validation line changes the sign for the adapter MLP. On the 7 eligible test lines this MLP also leads sum slightly on all pairs, so line coverage matters. See registry record `sl_representation_arm_diagnostics`. Only validation informs selection.

Keep the SL pair head, CM-MIS and the ranking loss fixed. Train the SL head on frozen representations, then fine-tune jointly. The four comparisons share references and cover nine distinct configurations before the two joint loss controls.

| Question | Reference | Two new arms |
|---|---|---|
| 1.2.1 Does the GE readout change supervision? | A0 · Sum with the current adapter | A1 · Linear and A2 · shared MLP |
| 1.2.2 Does fusion retain line information? | B0 · A2 with full GE | B1 · Residual multiplicative fusion and B2 · FiLM |
| 1.2.3 Does predicting line deviations help? | C0 · Selected B fusion with full GE | C1 · Residual GE and C2 · separate mean and residual heads |
| 1.2.4 Does more width help? | D0 · Selected C model at 256 dimensions | D1 · 512 and D2 · 768 dimensions |

- [x] Launch the §1.2.3 and §1.2.4 comparisons for seeds 0–2 on 2026-12-17.
- [x] **Unseen pairs across all studies.** [Feasibility counts](../src/experiments/sl/pair_split_feasibility.py) on benchmark_v2 compare line reassignment, a hashed pair holdout and both. The training lines that are Perturb-seq lines, or lines of their patients, hold nearly all pairs of the libraries with more than one line, so reassignment alone gives 6 held-out lines with a usable unseen screen. A pair holdout on the lines of Table I (20% of the pairs on validation lines, 30% on test lines) gives unseen pairs on all 17 validation and 20 test lines and keeps 96% of the training rows. See registry record `sl_pair_split_feasibility`.
- [x] **Table II.** Use [pooled predictions](../src/experiments/sl/pooled_pairs.py) from the original Table I checkpoints. Keep each cell line's own input. Pool genetic observations across screens and lines for each split, pair subset and seed. Report globally seen and unseen unordered pairs. Keep study-specific pools for diagnostics. Table III uses Table I averaging on all pairs in test lines without measured GeneEffect. Table II has no role in selection. Defer the hashed holdout. The [pooled results](../model-status.html#pooled-pairs) include single-class screens. One line supplies 201 of 203 global-new test positives. See registry record `sl_pooled_pairs`.
- [ ] **1.2.3 GE targets.** Compare full GE with residual GE and separate mean and residual heads on the adapter MLP. Record the validation choice.
- [ ] **1.2.4 Width.** Compare 256, 512 and 768 dimensions at the same GE target. The initial width runs use full GE. If §1.2.3 selects a different target, keep the full GE comparison separate and match the selected target across widths.
- [ ] Apply the same diagnostics to §1.2.3 and §1.2.4. Report SL on all pairs and study-specific new pairs, input controls, cross-line ordering, gradient directions, variance and effective rank. Compare the same saved states on the same rows.
- [ ] **Proposed follow-up on gene representations.** Compare the adapter MLP at the sum model’s selected stage-one epoch for each seed. Separately test freezing the gene encoder during GE training. Check both frozen and joint SL before attributing the gap to rank.
- [ ] Retain sum and MLP with the adapter for §1.3. Use a matched GE-only control for any other backbone.

### 1.3 Does dual-task learning improve SL ranking?

- [x] Select two initial response targets for separate runs. Use 64 denoised response PCs or expression changes for 2,000 highly variable genes (HVGs).
- [x] Check coverage on the shared training profiles. The pooled fit profiles of the unified study (48,885 profiles in 22 lines) support 64 PCs and 2,000 HVGs. The probe supported 64 PCs in 11 of 30 strata and 128 PCs in 6. It did not test 256 PCs.
#### 1.3.1 Can SL use auxiliary supervision from the first update?

The unified training design (`docs/specs/2026-12-17-unified-sl-multitask-design.md`, local) fixes the comparisons before launch. No arm waits for another model to win. P and H denote the PC and HVG targets above.

- [x] Build the trainer, the models and the response targets (`src/experiments/sl/unified.py`, `src/model/sl_unified.py`, `src/experiments/sl/unified_response.py`) and the 24 configs `configs/sl/unified_<arm>.yaml` ([commands](../hpc/README.md#unified-sl-multitask-study-roadmap-131)).
- [x] Launch and finish all 24 configurations at seeds 0–2 on eight GPUs (72/72 fits completed 2026-12-18, `results/sl_unified_20261218/three_seed_results.md`).
- [x] Compare shared features with task-specific adapters (U0, U1, U2P/H, U3, U4P/H). `U1` (SL + GeneEffect on the shared adapter) led validation (`0.5411` val / `0.5513` test, matched minus mean input `+0.0575` val / `+0.0204` test) and was promoted to the default SL model (2026-12-29, [SL protocol §26](04-sl-ranking-protocol.md#26-default-model-2026-12-29)). Neither response target improved over `U1` on all pairs.
- [x] Compare the gene-pair prior, additive corrections, pair gates, detached branches and a capacity control (G0, G1, G2, G3P/H, G4P/H, G5P/H, GC). None exceeded `U1` on validation.
- [x] Compare fixed losses with GradNorm and two- and three-branch ForkMerge (GNP/H, FM1, FM2P/H, FM3P/H). None exceeded `U1` on validation.
- [x] Run pooled global pair-exposure scoring (Table II) on the H20 for `unified_u1` and report unseen-pair transfer alongside the finished all-pairs results (2026-12-30, `results/sl_unified_pooled_pairs_20261230/unseen_pair_results.md`). In the pooled test lists the default has a normalized AUPRC of `0.0784` and an AUROC of `0.7971` on seen pairs, and `−0.0041` and `0.5101` on pairs unseen in all studies (1,544 rows in 5 lines). Inside the one large test screen of unseen pairs (`Tang2022|22RV1`, 901 rows, 201 SL pairs) its AUROC is `0.3322`.

#### 1.3.2 Separate two-stage comparisons

Keep these comparisons outside the unified queue.

- [ ] Train separate GeneEffect and response heads on V(g,c). Retain all GeneEffect fit lines.
- [ ] Train the SL head on the frozen encoder, then fine-tune with all three tasks.
- [ ] Compare the sum and MLP with and without response supervision on held-out lines and unseen pairs.
- [ ] Compare fixed loss weights, GradNorm and ForkMerge. Report SL ranking and training cost for each. Measure the response gradients directly. The opposing GE and SL gradients in the sum and linear LoRA weights do not establish harmful interference with response supervision.
- [ ] Search the ForkMerge merge weight on the validation lines at each merge, as the paper does. Test lines choose nothing.
- [ ] Compare the 64 denoised PCs with the 2,000 HVGs on the same profiles. Compare the global and PertAdapt adaptive losses on the same HVG panel.
- [ ] Test shared response embeddings as gene inputs in a separate comparison.

#### 1.3.3 Can one pass on the line replace the SL head in two parts?

The default head reads each pair twice (the line and a reference input without cells) and a flag that is the same for every pair of a screen. Two arms change the head of `unified_u1` alone. Both read `[V_A + V_B ; V_A * V_B]` of the line once, with no reference input and no flag.

- [x] Build the linear head (`configs/sl/unified_u1_sym_linear.yaml`) and the MLP head with one hidden layer of 64 (`configs/sl/unified_u1_sym_mlp.yaml`). Every other layer and the LoRA start as in `unified_u1` at the same seed ([commands](../hpc/README.md#symmetric-sl-heads-roadmap-133)).
- [x] Run both arms at seeds 0–2 on the H20 and compare them with `unified_u1` on SL ranking and on the basal input controls (2026-12-29, `results/sl_unified_operator_20261229/three_seed_results.md`). Neither exceeded `unified_u1` on validation (four-metric mean `0.5360` linear and `0.5301` MLP, against `0.5411`); the paired line intervals include 0. On all test lines the linear head has `0.5513`, as the default, and the MLP head `0.5490`. Matched minus mean input is `+0.0533` val / `+0.0237` test for the linear head and `+0.0380` / `+0.0200` for the MLP head, against `+0.0575` / `+0.0204`.
- [x] Find where the gap of each head is, with patches of the trained models (2026-12-30, `results/sl_unified_operator_diagnostics_20261230/diagnosis.md`, validation, seeds 0–2). The default head has other weights for the line part than for the reference part (cosine `0.29`, norm ratio `1.6`); with equal weights on its own backbone it has `0.4840`, the score of the reference part alone. The default head on the backbone of the linear arm has `0.5439` with no refit, against `0.5360` for the linear head there: the gap of the linear arm is in the head. The MLP arm moves the gene vectors away from the default's (cosine `0.65`, linear arm `0.89`), gets less from the line and puts `19%` of its score variance in pair terms (default `7%`). The flag is constant in each validation list, has an SL gradient of `2e-9` and no effect on the score.
- [x] Build two heads that keep the two parts and add an MLP, each with one hidden layer of 64. With `ϕ = [V_A + V_B ; V_A * V_B]`, `ϕ_r` the same on the reference input and `Δϕ = ϕ − ϕ_r`: `s = MLP_p(ϕ_r) + MLP_d(Δϕ)` with no flag and no zero layer (`configs/sl/unified_u1_decoupled_mlp.yaml`), and the default's head plus one term, `s = w_p · ϕ_r + b + w_d · Δϕ + MLP_d(Δϕ)` (`configs/sl/unified_u1_decoupled_res_mlp.yaml`; the last layer of its `MLP_d` starts at zero, so its untrained model is `unified_u1` at the same seed) ([commands](../hpc/README.md#symmetric-sl-heads-roadmap-133)).
- [x] Run both at seeds 0–2 on the H20 and compare them with `unified_u1` on SL ranking and on the basal input controls (2026-12-30, `results/sl_unified_decoupled_mlp_20261230/three_seed_results.md`). The MLP head in two parts has a validation four-metric mean of `0.5401` and `0.5487` on all test lines, against `0.5411` and `0.5513`; the paired line intervals include 0 (`−0.0010 [−0.0082, +0.0064]` and `−0.0027 [−0.0092, +0.0033]`). Matched minus mean input is `+0.0669` val / `+0.0356` test, against `+0.0575` / `+0.0204`. The default head with a residual MLP has `0.5246` and `0.5397`; the intervals exclude 0 (`−0.0166 [−0.0241, −0.0089]` and `−0.0117 [−0.0199, −0.0031]`), and validation selects earlier checks (9, 5, 9 against 16, 18, 9).
- [x] Record the first build of the MLP head in two parts, in which the last layer of `MLP_d` started at zero (commit `9611d3c3`, three seeds). The line part does not train (last-layer norm `0.09` to `0.20`, against `0.93` to `1.07` for `MLP_p`) and the input controls are `0.0000`. This model without line input has `0.5235` on validation and `0.5511` on all test lines.
- [x] Check the MLP head in two parts on unseen pairs with the saved scores of the six runs (2026-12-30, `results/sl_unified_pooled_pairs_20261230/unseen_pair_results.md`). Inside the screens the two heads are equal on seen pairs (test `+0.0009 [−0.0067, +0.0086]`, 38 screens). On pairs unseen in their study the MLP head is lower: test `−0.0739 [−0.1273, −0.0304]` (lower in 8 of 8 screens) and validation `−0.0341 [−0.0913, +0.0020]` (6 of 9); with only the screens of 100 rows or more, `−0.0222 [−0.0447, −0.0083]` (3 of 3) and `−0.0072 [−0.0193, +0.0064]` (5 of 8). On pairs unseen in all studies the difference is `−0.0105 [−0.0275, +0.0080]` on validation (6 screens) and `−0.0061 [−0.0333, +0.0289]` on test (3 screens). In the pooled lists the MLP head has a higher AUROC on seen pairs (test `+0.0652 [+0.0131, +0.1247]`); the scores inside the screens are equal, so this comes from comparisons between screens.

#### 1.3.4 Can a shared state-transition operator separate epistasis from main effects?

A pair head on `(V_A, V_B)` can fit SL labels with single-gene effects and memory of the training pairs. In these two arms no part of the SL score reads a gene vector or a pair directly. A gene is an operator on the state of the line: `T(u_g, Z)[k] = Z[k] + tanh(a) · M([u_g ; Z[k]])`, with `M` the adapter's two layers and one scalar gate that starts at 0.1. One readout `f` scores every state. GeneEffect is `f(Z_g) − f(Z_c)`. The SL score is `−exp(t) · e`, with `e = ½(f(Z_AB) + f(Z_BA)) − f(Z_A) − f(Z_B) + f(Z_c)`. The lethality score `−(½(f(Z_AB) + f(Z_BA)) − f(Z_c))` is not in any loss: each run writes it as a record of how far main effects alone rank the pairs. The score of a pair with a gene without a vector is 0.

- [x] Build the operator on the default's one-token basal state (`configs/sl/unified_operator.yaml`): the operator, the readout and the SL score change, and the encoder path is the default's.
- [x] Build the operator on cell-program tokens (`configs/sl/unified_operator_tokens.yaml`): one self-attention block with QK-norm over the cells of a set of 256, then 8 learned queries read them. The state is the 8 tokens. Scoring takes the mean of the tokens over a line's sets. The difference from the first arm is the encoder alone.
- [x] Run both arms at seeds 0–2 on the H20. Compare each with `unified_u1` and with the two symmetric-head arms on SL ranking and on the basal input controls, and the token arm with the first arm (2026-12-29, `results/sl_unified_operator_20261229/three_seed_results.md`). Both are below `unified_u1` and below the two symmetric-head arms on validation (four-metric mean `0.5213`, and `0.5264` with tokens, against `0.5411`) and on all test lines (`0.5141` and `0.5158`, against `0.5513`; the paired line intervals exclude 0). Another line's input changes the four-metric mean by `0.000` to `0.004` (default: `+0.0351` val / `+0.0224` test). The lethality score is `0.015` to `0.017` below the SL score on validation and `0.028` to `0.035` on test. The 8 tokens have an effective rank of `1.09` at the start and `1.00` at the selected check, and the token arm is `0.005` above the first arm on validation. The median of `|e|` on validation rows is near 1 from the first check.
- [x] Find why the two arms are below the default, with reads and patches of the trained models (2026-12-30, `results/sl_unified_operator_diagnostics_20261230/diagnosis.md`, validation, seeds 0–2, [commands](../hpc/README.md#state-transition-operator-roadmap-134)). The score does not use the line: with the state of another line or the mean state of the training lines the ranking is the same (rank agreement `0.99` to `1.00`), and the default gets `+0.0575` from the line input. `e` is not small against its terms (median ratio `0.78`), but `94%` of the score variance in a line is a sum of one term for each gene and `2%` is a pair term (default `7%`). The curve of the readout alone and the state dependence of the operator alone give the same ranking (`0.5182` and `0.5190`, correlation `0.93`). The moves of two genes of a pair differ by `17%`, and `62%` of the hidden values of the readout after the second step are outside the range of the first step. The GeneEffect gradient at the adapter is `4.0` times the SL gradient (default `0.8`); the cosine of the two is between `-0.12` and `+0.24`. In the token arm the 8 queries have the same attention over the cells (cosine `0.985`) and the 8 tokens are one vector (cosine `0.9999`); a token set to the mean of the others, or to that of another line, changes the four-metric mean by at most `0.002`.
- [x] Count the benchmark rows with a gene without a vector (smoke run, 2026-12-29): no test row, 49,973 of 353,604 validation rows and 202,763 of 6,390,268 training rows. The anchor has no vector in every row of Zimmermann2018 (olaparib; training and validation), Chai2020 (C9orf72) and Tuano2023, in half of van2021 (Illudin S) and in a third of Hill2019 (the pair CDC34;UBE2R2; validation). Billmann2026 has 68,264 such rows from four library genes.
- [ ] Decide what to do with these rows: their score is 0, so the validation metric that selects the check reads them as ties.

#### 1.3.5 Do standard transformer encoders, a centred pair term and an operator on the state improve SL ranking?

The operator arms of §1.3.4 had hand-made blocks that were used one time each, and their 8 tokens were one vector. Three models replace these blocks with stacks of one standard pre-norm transformer layer (`x-transformers`: QK-norm, RMSNorm, a final norm, dropout). The baseline is `unified_u1` on two new encoders. The gene encoder is a stack over a gene token and one token for each source of the gene, with no learned vector for each gene. The cell-state encoder gives the token of the mean cell and K program tokens that read the cells less their mean; a bulk-only line has its mean cell token alone. One arm reads `[V_A + V_B ; D_A * D_B]` in the SL head, with `D_g` the gene-in-line vector less its mean over a fixed panel of genes. The other arm replaces the read and the adapter with an operator stack: the state tokens read a "no gene" token and the gene token, and the gene-in-line vector reads the change of the state against the pass without a gene. An Optuna search with a cross-validation over lines sets the width, the layers, K and the dropout of the baseline and of the operator arm.

- [x] Build the two encoders, with their sizes as config keys (`unified.encoders`: `gene_layers`, `cell_layers`, `programs`, `dropout`; the width is `model.width`), on the default's read, adapter and SL head (`configs/sl/unified_encoders.yaml`, `src/model/token_encoders.py`, [commands](../hpc/README.md#unified-transformer-backbone-roadmap-135)).
- [x] Build the flag input of zero (every model with `unified.encoders`), the panel centre and the contrast head (`unified.contrast: true`, `configs/sl/unified_encoders_contrast.yaml`). The panel is one seeded draw of 512 genes with a vector. Over the partners of the panel, the centred product has a mean of zero for each gene, so a linear read of it holds no term of one gene alone. A run also writes the score without the second half of the head input (`no_pair_term`, no refit) and the sizes of the two halves.
- [x] Build the operator on the state tokens (`unified.encoders.operator_layers`, `configs/sl/unified_encoders_operator.yaml`, `StateOperator`). The untrained operator gives the gene vector; a gene without a vector gives the pass without a gene; a line without cells gives the gene vector. A run also writes the size of the change of the state.
- [x] Make the cross-validated search (`src/experiments/sl/search.py`) run a unified config: a name under `unified.` is of the arm, a trial's table has the trained weights of its model, and the table has the mean of the trials at each choice (`configs/sl/search_encoders.yaml`, `configs/sl/search_encoders_operator.yaml`).
- [x] Run the size search of the baseline and of the operator arm on the H20 (one fit on the fixed SL split for a trial, scored on the validation lines; studies `outputs/sl/search/search_encoders_line_study`, 24 trials, and `outputs/sl/search/search_encoders_operator_line_study`, 27 trials). At seed 0 the best baseline has `0.5392` (width 256, 1 gene layer, 1 cell layer, 16 program tokens) and the best operator arm has `0.5485` (width 384, 2 gene layers, 2 cell layers, 2 program tokens, 3 operator layers).
- [x] Read and patch the selected weights of the best trial and of the start-sizes trial of each search with nnsight (`line` and `sources` in the file of `sl-unified-diagnostics`; local record `sl_unified_encoders_diagnostics_20261231`). In the operator arm `87%` of the line part of the gene-in-line vector is equal in every line, and with this part set to its mean over the validation lines the validation metric is `0.5496` against `0.5485`: the own line is not better than the mean line. The program tokens are constants in all four models. The attention over the gene token follows the essentiality of the gene, not of the line. The score without the pass without a gene is not lower.
- [ ] Run the three models at seeds 0–2 with the chosen sizes. Compare the baseline with `unified_u1`, and each arm with the baseline, on SL ranking and on the basal input controls, then run the diagnostics on these runs.
- [x] Read `unified_u1` (seed 0) and the best trial of each search under one protocol before a fit of the next model (`sl-state-checks`, validation rows, lists in a line and study; local record `sl_state_checks_20261231`). With four maps to another validation line the three models lose `0.0174`, `0.0182` and `0.0218`, and each interval of the lines excludes 0. With the line part set to its mean over the validation lines none is lower (`−0.0025`, `+0.0058`, `−0.0012`; each interval includes 0): the gain of the line path in the default and in the operator is the part that is equal in every line. The line enters through the sum term of the head, and the product of the two line parts changes no score. The lines with cells and the bulk-only lines are apart at the state of the line. A ridge from the state reads the GeneEffect residual at a selective Spearman of `0.12` to `0.15` on the early-stop lines, the level of the frozen mean cell embedding. `unified_u1` has no run under the line and study protocol (`0.5374` there at seed 0, against `0.5407` in its run record).
- [x] Build the line-contrast operator (`unified.encoders.line_contrast`, local design `docs/specs/2026-12-31-line-contrast-operator-design.md`): the mean cell token alone and no pass without a gene; the change that a gene causes in a line is read against its mean over the other lines of the same kind of basal input, so a vector of the gene alone cancels exactly; an SL head in four linear terms, with the product of the two line parts centred over lines as the interaction of the pair. An SL step has eight lines of each kind that the sampler gives it (the sampler's lines and fill lines). Two arms: the SL loss alone trains the line part (`configs/sl/unified_line_contrast.yaml`, the control), or the GeneEffect residual, centred by kind, trains it too (`configs/sl/unified_line_contrast_residual.yaml`).
- [x] Build the bound of the arm with the residual (`sl-state-checks --bound`): the validation metric of a model's score plus two terms of the measured GeneEffect residual of the two genes of a pair.
- [x] Run the bound and the size search of the arm with the residual at seed 0 (`configs/sl/search_line_contrast.yaml`, 16 trials), then one fit of each arm and of the baseline at the chosen sizes and the diagnostics (local record `sl_line_contrast_20270101`). Best sizes: width 256, 3 gene layers, dropout 0.2, learning rate `6.74e-05` for Stack-Large LoRA. Four-metric mean on validation and on test: `0.5408` and `0.5374` (with the residual), `0.5343` and `0.5391` (control), `0.5392` and `0.5447` (baseline), `0.5374` and `0.5410` (`unified_u1`, seed 0, scored with lists in a line and study); each paired interval of the lines includes 0. The static term of the head alone has `0.5465` and `0.5450`: the line part is a cost of `0.006` to `0.011` in the two arms. Another line lowers the score by `0.022` to `0.027`, but `0.83` of the squared size of the line part is equal for every gene of a line. The residual readout explains `0.026` of the squared GeneEffect residual of the fit lines, the limit of a linear readout of the line part, and has a residual Pearson of `0.04` on lines outside the fit; a ridge from the state of the line has `0.19` to `0.21`. The measured residual of the two genes beside the score adds `0.008` to `0.024` on the validation lines with weights from validation lines, and nothing with weights from the SL training rows.
- [x] Read and patch the two arms with nnsight (`sl-unified-diagnostics`, `contrast` and `gradients`; the readings of the design's §3). The centre over the lines is exact on the selected weights (the sum of the line part over the lines of a step is `1e-06` of its largest value). The line part adds `+0.126` to the four-metric mean on the 6.39 million rows of the SL training lines and `−0.006` (with the residual) and `−0.010` (control) on the validation lines: it is a fit of the training lines. That gain is in the gene-by-line part of the line part (`+0.123` alone) and in the head term of one gene in the line (`0.098` of it); the product of the two line parts has no effect. One SD along each of the first eight principal axes of the training states changes the score by `0.08` to `0.23` of its spread in a line, with no gain. The residual term has a gradient at the transition and at the cell-state encoder of the size of the SL gradient, with a cosine near 0.
- [ ] Run seeds 1 and 2 of the two arms for a result.

#### 1.3.6 Does pooling screens within a line and study reduce differences in split difficulty?

- [x] Use one list per line and study for unified CM-MIS training, validation and evaluation. Preserve the original screen for evidence weights and score keys. Keep the earlier searches separate.
- [x] Compare the same pair lookup on the five development folds and 100 patient splits under both ranking rules. The mean range across random folds changed little. Keep the official test set separate. See local record `sl_study_split_difficulty`.

### 1.4 Prediction and distillation

- [ ] Compare predicted and measured responses for SL ranking.
- [ ] Distill a response-informed model into one that needs only basal data from unseen lines.

### 1.5 Double perturbations

- [ ] Test what joint responses add beyond the two single perturbations.

## 2. Can a standalone regression model predict GI strength?

### 2.1 Regression on comparable screens

- [x] Integrate Billmann 2026 and other SL screens into the [benchmark](data/sl-benchmark-methods.md).
- [x] Compare single effects, double effects and additive residuals across five studies.
- [ ] Select screens with comparable definitions of GI strength.
- [ ] Evaluate continuous GI predictions on unseen pairs, genes and cell lines separately.

### 2.2 Transfer across studies

- [ ] Compare within-screen ranks and study-specific readouts when GI score scales differ.

## 3. How well does the SL model generalize?

### 3.1 SL training objectives

- [x] Compare SL training objectives on the expanded benchmark.
- [x] Search CM-MIS sampling budgets on validation at seed 0.
- [x] Train Stack-Large LoRA at three seeds and score the selected checkpoints on test.

### 3.2 Published baselines

- [x] Correct the implementations of seven published baselines.
- [ ] Compare the default model with the seven corrected baselines on the expanded benchmark.
- [ ] Compare the default model with SLformer, BioPathNet and Struct2SL on unseen lines and unseen pairs.
