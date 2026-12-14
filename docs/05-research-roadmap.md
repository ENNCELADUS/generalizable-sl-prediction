# Research roadmap

**Goal** Improve synthetic lethality (SL) ranking in held-out cell lines, including on unseen gene pairs.

## 1. Can additional perturb-seq data improve SL prediction?

### 1.1 Dual-task learning with Perturb-seq

- [x] Prepare the [Perturb-seq collection](data/perturbseq.md).
- [x] Test measured responses against static gene features for strong negative genetic interactions (GI) in K-562.
- [ ] Test whether responses add information beyond the learned gene representation V(g,c).
- [ ] Train separate GeneEffect and response heads on V(g,c). Keep all GeneEffect training lines and use response targets where available.

### 1.2 MLP readout for GeneEffect

- [ ] Replace the sum over V(g,c) with a shared MLP that predicts GeneEffect. Keep the SL pair head unchanged.
- [ ] Compare the sum and MLP with and without response supervision to separate their effects on SL ranking.

### 1.3 Shared and cell-specific response inputs

- [ ] Repeat the K-562 probe in hTERT-RPE1 and other training lines.
- [ ] Compare responses of the same gene from the target line and other lines.
- [ ] Test shared response embeddings as gene inputs.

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
- [x] Search the budgets of the CM-MIS sampler (24 trials, seed 0, validation only). Trial 17 (`b_mac` 88, `l_mac` 4, `k_blk` 104) sets the sampler budgets of `configs/sl/cm_mis.yaml`.
- [x] Train the chosen CM-MIS configuration (trial 17) at three seeds, with test scored. No matched comparison with the default's draw runs (the user's decision, 2026-12-14).

### 3.2 Published baselines

- [x] Correct the implementations of seven published baselines.
- [ ] Compare the default model with the seven corrected baselines on the expanded benchmark.
- [ ] Compare the default model with SLformer, BioPathNet and Struct2SL on unseen lines and unseen pairs.
