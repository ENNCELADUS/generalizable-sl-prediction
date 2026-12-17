# Research roadmap

**Goal** Improve synthetic lethality (SL) ranking in held-out cell lines, including on unseen gene pairs.

## 1. Can additional perturb-seq data improve SL prediction?

Use [Stack-Large LoRA](../configs/sl/cm_mis.yaml) as the baseline. Keep the CM-MIS sampler and pairwise loss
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
- [x] Diagnose why the MLP readout, the multiplicative fusion and FiLM rank SL below the default ([arm diagnostics](../src/experiments/sl/arm_diagnostics.py), seeds 0–2): SL on seen and new pairs, cross-line ordering, replacement of the basal input, gradient directions, and the gene, line and interaction parts of V. The two fusions overfit to the 76 SL training lines: with the modulation layer set to zero their validation SL returns to the level of the adapter. The MLP readout changes V in stage one (lower rank and pair geometry); this is supported, not verified. Two joint-training arms of the MLP readout with the adapter (SL loss alone, and GE weight 0.1) give the same SL as the weight 1, thus gradient interference is not the cause. No model orders a pair correctly across held-out lines.

Run the four comparisons in sequence. Reuse the reference in each row. Keep the SL pair head, CM-MIS and the ranking loss fixed. The matrix has nine distinct configurations including the baseline.

| Question | Reference | Two new arms |
|---|---|---|
| 1.2.1 Does the GE readout change supervision? | A0 · Sum with the current adapter | A1 · Linear and A2 · shared MLP |
| 1.2.2 Does fusion retain line information? | B0 · A2 with full GE | B1 · Residual multiplicative fusion and B2 · FiLM |
| 1.2.3 Does predicting line deviations help? | C0 · Selected B fusion with full GE | C1 · Residual GE and C2 · separate mean and residual heads |
| 1.2.4 Does more width help? | D0 · Selected C model at 256 dimensions | D1 · 512 and D2 · 768 dimensions |

- [ ] Train each new arm on 974 GE fit lines. Train the SL head with the encoder frozen, then fine-tune jointly. Use validation for model choices. The runs of 1.2.1 and 1.2.2 are finished at seeds 0–2. On validation (four-metric mean of three seeds) the default is 0.534, the linear readout 0.533, the MLP readout with the adapter 0.514, with the multiplicative fusion 0.495 and with FiLM 0.476. The fusion for 1.2.3 is the adapter. The runs of 1.2.3 and 1.2.4 started on 2026-12-17 at seeds 0–2; the 1.2.4 runs use the full GE target.
- [ ] For the arms of 1.2.3 and 1.2.4, report SL on unseen lines and unseen pairs, cross-line ordering and the effect of replacing the basal input. Compare gradient directions and the variance and effective rank of the gene, line and interaction terms at each saved state. Add one entry for each arm to `configs/sl/arm_diagnostics.yaml`.
- [ ] Retain A0 and A2 for §1.3. Use a matched GE-only control for any other backbone.

### 1.3 Does dual-task learning improve SL ranking?

- [x] Select two initial response targets for separate runs. Use 64 denoised response PCs or expression changes for 2,000 highly variable genes (HVGs).
- [ ] Check coverage on the shared training profiles. The probe supported 64 PCs in 11 of 30 strata and 128 PCs in 6. It did not test 256 PCs.
- [ ] Train separate GeneEffect and response heads on V(g,c). Retain all GeneEffect fit lines.
- [ ] Train the SL head on the frozen encoder, then fine-tune with all three tasks.
- [ ] Compare the sum and MLP with and without response supervision on held-out lines and unseen pairs.
- [ ] Compare fixed loss weights, GradNorm and ForkMerge. Report SL ranking and training cost for each. On the MLP readout with the adapter, the GE weights 0, 0.1 and 1 of joint training give the same SL; the SL and GE gradients oppose each other only in the LoRA weights of the sum and linear readouts.
- [ ] Search the ForkMerge merge weight on the validation lines at each merge, as the paper does. Test lines choose nothing.
- [ ] Compare the 64 denoised PCs with the 2,000 HVGs on the same profiles. Compare the global and PertAdapt adaptive losses on the same HVG panel.
- [ ] Test shared response embeddings as gene inputs in a separate comparison.

### 1.4 Prediction and distillation

- [ ] Compare predicted and measured responses for SL ranking.
- [ ] Distill a response-informed model into one that needs only basal data from unseen lines.

### 1.5 Double perturbations

- [ ] Test what joint responses add beyond the two single perturbations.

## 2. Can a standalone regression model predict GI strength?

### 2.1 Regression on comparable screens

- [x] Integrate Billmann 2026 and other SL screens into the [benchmark](data/sl-preprocessing.md).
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
