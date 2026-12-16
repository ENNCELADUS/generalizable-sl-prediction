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

### 1.2 Does a shared MLP improve the GeneEffect readout?

- [x] Audit V(g,c) of Stack-Large LoRA at the start, after stage one and after stage two ([representation audit](../src/experiments/sl/representation_audit.py)): geometry, gene and line parts, gradients, and frozen readers of GeneEffect, measured responses and SL.
- [x] Compare the sum with ridge and MLP readers of frozen stage-one V. They read the lines equally, because the line part of V is in the sum direction only. The basal state h(c) holds more line information than V shows.
- [ ] Compare the sum and a shared MLP on all 974 GeneEffect fit lines. Keep the SL pair head fixed.

### 1.3 Does dual-task learning improve SL ranking?

- [x] Select two initial response targets for separate runs. Use 64 denoised response PCs or expression changes for 2,000 highly variable genes (HVGs).
- [ ] Check coverage on the shared training profiles. The probe supported 64 PCs in 11 of 30 strata and 128 PCs in 6. It did not test 256 PCs.
- [ ] Train separate GeneEffect and response heads on V(g,c). Retain all GeneEffect fit lines.
- [ ] Train the SL head on the frozen encoder, then fine-tune with all three tasks.
- [ ] Compare the sum and MLP with and without response supervision on held-out lines and unseen pairs.
- [ ] Compare fixed loss weights, GradNorm and ForkMerge. Report SL ranking and training cost for each.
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
