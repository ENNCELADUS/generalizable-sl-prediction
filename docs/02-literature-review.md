# Related Work: Context, Dependency and Synthetic-Lethality Prediction

Updated 2026-10-11. The extended related work of the [research blueprint](01-blueprint.md), written as the
related-work section of a paper. The blueprint states only how this project differs; this document gives the
earlier work behind each statement. It is a focused review, not an exhaustive novelty search.

## 1. Synthetic-lethality benchmarks and their holdout settings

**The standard benchmark holds out pairs and genes.** Feng et al. compare SL predictors on pan-cancer
SynLethDB labels under three cross-validation settings, held-out pairs whose genes are seen in training,
pairs with one unseen gene and pairs with both genes unseen (CV1 to CV3 in the paper), together with
negative-sampling choices, classification and ranking, and show that scores fall as the setting tightens
([Feng et al., Nature Communications 2024](https://doi.org/10.1038/s41467-024-52900-7)). These settings test
generalization to new genes, not to new cell lines. A gene-holdout score cannot establish held-out-cell-line
performance, and a cell-line holdout cannot establish unseen-gene generalization.

**Cross-cell-line settings are explicitly defined.** The same benchmark's supplement defines a
"cross-cell-line scenario" (Supplementary Note 2.5): six methods, among them the context-specific MVGCN-iSL,
are trained on one cell line's labels and tested on another's, Jurkat → A549 and A549 → Jurkat, with
positives called at a genetic-interaction score below −3 and no pair shared between the two lines. AUROC is
0.45–0.57 for Jurkat → A549 and 0.48–0.69 for A549 → Jurkat, and the authors conclude that the task "remains
highly challenging"; in Supplementary Note 2.4, models trained on SynLethDB also perform poorly on K562
combinatorial-screen pairs
([Feng et al., Supplementary Information](https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-024-52900-7/MediaObjects/41467_2024_52900_MOESM1_ESM.pdf)).
MiT4SL makes the setting a named scenario of its benchmark: one line out of six (A375, A549, Jurkat, MeWo,
22Rv1, PK1) is held out, every labelled pair of that line is the test set and the other five lines are
training. Its released results give AUROC 0.673 with A549 held out and 0.617 with 22Rv1 held out, and the
split does not remove test pairs that also occur, with another line's label, in training
([Tao et al., bioRxiv 2025](https://doi.org/10.1101/2025.04.20.649694);
[code](https://github.com/JieZheng-ShanghaiTech/MiT4SL)). Earlier, SLWise ran a "cell-line transferable
study" among A549, A375 and HT29, with training and test pairs from different lines; transfer is uneven
across source lines, and EXP2SL transfers poorly
([Pu et al., Computational and Structural Biotechnology Journal 2023](https://doi.org/10.1016/j.csbj.2023.10.011)).
ELISL transfers between cancer types and holds out one cancer type at a time, with performance its authors call
"modest for most pairwise cancer combinations"
([Tepeli, Seale and Gonçalves, Bioinformatics 2024](https://doi.org/10.1093/bioinformatics/btad764)). For
paralog pairs, Kebabci et al. evaluate the same pairs in unseen cell lines and new pairs in unseen lines
([Kebabci et al., bioRxiv 2026](https://doi.org/10.64898/2026.01.19.700065)).

**Labels that differ between lines come from multi-line combinatorial screens.** The benchmarks above rarely
test one pair in several lines: Feng et al.'s two lines share no pair, and of MiT4SL's 5,734 pairs 1,027 occur in
two or more lines, 314 of them with different labels (computed from its released benchmark files), all from screens
merged across studies. Screens that test one pair library in every line of a panel give the line-varying labels
directly, each with a per-line score:

| Screen | Lines × pairs | Hit pairs, and how many are non-hits in another line | Cross-line agreement (computed) |
| --- | --- | --- | --- |
| [Harle et al., Genome Biology 2025](https://doi.org/10.1186/s13059-025-03737-w) | 27 × 472 | 117, all 117 (103 with neither gene single-depleted in the non-hit line) | genetic-interaction Pearson 0.77 |
| [Flister et al., Cell Reports 2025](https://doi.org/10.1101/2024.07.16.603642) | 20 × 5,116; genome-wide in NCI-H1299 and MDA-MB-231 | 780, all 780; genome-wide 117 and 51 hits, 22 shared | hit-set Jaccard 0.12 |
| [Klingbeil et al., Cancer Discovery 2024](https://doi.org/10.1158/2159-8290.CD-23-1529) | 22 × about 2,700 | 368 and 363 at FDR < 0.05 (our threshold) | score Pearson 0.37 |
| [Ito et al., Nature Genetics 2021](https://doi.org/10.1038/s41588-021-00967-z) | 11 × 4,859 | 502 of 4,170 pairs SL in one line and not in another (Kebabci et al.) | score Pearson 0.48 |
| [Fong et al., Nature Genetics 2024](https://doi.org/10.1038/s41588-024-01971-9) | 7 × 11,774 | 3,409 at score < 0 and FDR < 0.1 (our threshold) | score Pearson 0.13 |

Agreement within a screen ranges from strong (Harle) to close to noise (Fong), and calls agree poorly across studies
even for the same line, so labels are compared within one screen. These screens include five of this project's
held-out lines: NCI-H1299 (Harle, Flister, Klingbeil) and PA-TU-8988S (Ito) among the validation lines, MDA-MB-231
(Flister, Klingbeil, Fong), SK-MES-1 (Harle) and A549 (all five screens; moved to test when the split was rebuilt on 2026-10-11)
among the test lines. Kebabci et al.'s released code labels Ito, Klingbeil and Harle (with Parrish and CHyMErA),
and those three screens are this project's SL benchmark (blueprint §5).

**What these settings leave open.** The held-out line enters each of them differently: SLWise reads
line-specific L1000 knockdown signatures and DepMap gene effects, ELISL cancer-type aggregates of cell-line
and tissue profiles, MiT4SL a protein-interaction network filtered by the line's bulk expression together
with knowledge-graph and protein-sequence representations, and the paralog classifier the held-out line's own
DepMap expression, gene-effect, copy-number and mutation profiles. None reads the held-out line through its
basal single-cell transcriptome, and none also holds the line out of a dependency stage; Cilantro-sl, the
foundation-model SL method closest to the two-stage route here, holds out pairs and genes but never a cell
line (§3). Cross-cell-line SL evaluation is therefore not a contribution of this project. The proposed
contribution is the conjunction: SL ranking in lines excluded from both the dependency and the SL stage, with
the basal single-cell transcriptome as the only context input and pair features from a dependency model built
on single-cell foundation-model or perturbation-model representations, scored against matched
context-ablated, pair-identity and pan-essentiality controls. The architecture alone establishes nothing, and
the absence claim is bounded by its search: Europe PMC, Semantic Scholar, GitHub and bioRxiv abstracts up to
2026-10-09, not Google Scholar, IEEE Xplore, RECOMB or ISMB 2026 proceedings or Chinese-language venues.
MiT4SL's held-out A549 and 22Rv1 were the validation and test contexts of this project's earlier nine-context SL
split; under the nested split 22Rv1 is a training line and A549 a test line, and the multi-line screens above supply
the held-out lines.

## 2. Synthetic lethality and how it is measured

Two operational definitions identify the same phenomenon. Under the first, a pair $(A,B)$ is a candidate SL
interaction when knocking out $B$ selectively impairs viability in $A$-deficient contexts compared with
$A$-proficient ones, inferred by comparing single-gene dependencies across genetically characterised cancer
cell lines ([Tang et al., Frontiers in Genetics 2022](https://doi.org/10.3389/fgene.2022.961611);
[Haider et al., Nature Genetics 2025](https://doi.org/10.1038/s41588-025-02108-2)). Under the second, a pair is
SL when each single knockout is viable and the double knockout is lethal, an extreme negative genetic
interaction measured against the fitness expected from the two single knockouts
([O'Neil, Bailey and Hieter, Nature Reviews Genetics 2017](https://doi.org/10.1038/nrg.2017.47);
[Shen and Ideker, Journal of Molecular Biology 2018](https://doi.org/10.1016/j.jmb.2018.06.026)).

The quantities differ. GeneEffect measures a single-gene dependency. A screen hit is a pair label under a
particular assay and calling rule. A genetic-interaction estimate additionally needs a joint phenotype and an
explicit expectation under a non-interaction model. Comparing single-gene dependencies between deficient and
proficient lines yields candidates, not measured epistasis, and composing two single-gene predictions does not
estimate a double-knockout phenotype. The resources held here keep the distinction:
Horlbeck's K562 map contains fitness genetic-interaction measurements, whereas the
Jost/Replogle dual-sgRNA resource measures single-gene
knockdown efficacy.

Experimental SL labels are scarce and concentrated. Curated databases aggregate screen calls, literature
entries and computational predictions; the experimental part covers a few dozen cell lines, dominated by
combinatorial screens in a handful of them. Reliability differs sharply between literature-curated, predicted
and large-screen entries, and a screened non-hit is a negative only for the line and assay that screened it.

### 2.1 Learning the interaction term of a double knockout

Each citation of this subsection was opened and checked on 2026-12-10 (one search run and one check run; the
numbers are those of the cited figure or table).

**The interaction is a residual, and its null model is a choice.** A GI score is the double-knockout fitness minus
an expectation from the two single knockouts. Mani et al. compare four such expectations (product, additive, log,
minimum) and show that the choice changes the set of pairs that is called
([PNAS 2008](https://doi.org/10.1073/pnas.0712255105)). The screens used here differ in it: Horlbeck et al. fit, for
each guide, a quadratic curve of the double phenotypes on the partner guides' single phenotypes and score the
deviation ([Cell 2018](https://doi.org/10.1016/j.cell.2018.06.010)); Billmann et al. score a qGI from wild-type and
query-mutant HAP1 screens, 222 query genes in 298 screens and 3.9 million gene pairs, with a call at |qGI| > 0.3 and
FDR < 0.1 ([Cell 2026](https://doi.org/10.1016/j.cell.2026.03.044)). On the same five combinatorial screens, five
scoring methods agree on the top 5% of pairs at a Jaccard index of only 0.33 to 0.67
([Ajmal et al., NAR Genomics and Bioinformatics 2025](https://doi.org/10.1093/nargab/lqaf129)), and after one
uniform rescoring of published paralog screens most synthetic-lethal hits are specific to one platform
([Esmaeili Anvar et al., Nature Communications 2024](https://doi.org/10.1038/s41467-024-47795-3)).

**Most of a GI map is noise outside its confident tail.** In the HAP1 map the replicate Pearson correlation of the
qGI score is 0.29 over all replicated pairs and 0.93 for the pairs at the standard confidence rule (Billmann et
al., Fig. S5C). Norman et al. report 0.80 for gene-level fitness GI scores in K562 with CRISPR activation; in
Horlbeck et al. the similarities of guide-level GI profiles correlate between replicates at 0.75 in K562 and 0.44
in Jurkat. A model trained on every score of a map fits mostly noise; one trained on the calls fits the part that
repeats.

**Direct prediction of the residual works inside one measured map.** Norman et al. impute the fitness GI of
unmeasured pairs in K562 with a matrix factorization that reads the single-perturbation expression profiles as side
information: with 10% of the map observed, the Spearman correlation with the measured GI is about 0.5
([Science 2019](https://doi.org/10.1126/science.aax4438)). For yeast, a matrix factorization imputes all GI scores
at a Pearson correlation of 0.425, against 0.358 for DCell and 0.191 for Ontotype
([Fan et al., Bioinformatics 2020](https://doi.org/10.1093/bioinformatics/btaa818)); DCell predicts growth and GI
from the genotype through a hierarchy of cell subsystems
([Ma et al., Nature Methods 2018](https://doi.org/10.1038/nmeth.4627)). These tests hold out pairs of one map, not
a cell line.

**Across cell lines the published targets are the double phenotype or the call, seldom the residual.**
MLEC-iGeneCombo predicts the log fold change of the double knockout and tests it with one line left out of 18:
Pearson 0.603 in A549 and 0.301 in K562
([Shen et al., PLOS Computational Biology 2025](https://doi.org/10.1371/journal.pcbi.1013547)). A double phenotype
can correlate through the two single effects alone, so this number does not measure the interaction.
TL-iGeneCombo adds transfer with some labels of the target line (mean Spearman 0.47 to 0.64 for the double
phenotype in its setting with the same genes in another line;
[Gökbağ et al., Bioinformatics 2026](https://doi.org/10.1093/bioinformatics/btag760)). Flister et al. regress the
normalized GI score of paralog pairs across 49 cancer models with gradient-boosted trees, mainly to find
modifiers (only expression features were selected), and report that the most penetrant pair, HDAC1/HDAC2, is a hit
in 39 of 49 models ([Cell Reports 2025](https://doi.org/10.1016/j.celrep.2025.116512)). We found no study that
compares, with one encoder and one line holdout, training on the residual, on the double phenotype and on the
binary call.

**Expression after a double perturbation.** GEARS predicts the expression after a double perturbation and reads GI
subtypes from its predictions on the K562 data of Norman et al.
([Roohani et al., Nature Biotechnology 2024](https://doi.org/10.1038/s41587-023-01905-6)). On the same data every
deep model tested by Ahlmann-Eltze et al. had a larger error than the additive baseline
([Nature Methods 2025](https://doi.org/10.1038/s41592-025-02772-6)), a later preprint finds that GEARS is better
than the additive expectation by mean absolute error in 0 of 75 evaluations on Norman and for 0 of 44 pairs of a
second dataset ([Gao et al., arXiv 2026](https://arxiv.org/abs/2610.18880)), and TxPert reports a slightly higher
score than the additive baseline for doubles whose two single perturbations are in training
([Wenkel et al., Nature Biotechnology 2026](https://doi.org/10.1038/s41587-026-03113-4)). The link from expression
to fitness is Norman et al.'s: the joint magnitude of the two coefficients of a linear model of the measured
double transcriptome correlates with the fitness GI at −0.72 (their Fig. 4C). No work that we found tests a
predicted double-perturbation expression against a measured fitness GI in an unseen line.

**Drug synergy is the closest matched design.** DeepSynBa predicts the full dose-response matrix of a drug pair and
derives the Loewe and Bliss synergy scores from it, in place of a model trained on the scores
([Kuru et al., Bioinformatics 2026](https://doi.org/10.1093/bioinformatics/btag416)).

**Conservation limits a transfer of one map to another context.** Between yeast and human the density of negative
GIs within and between biological processes correlates at 0.63, but about 1% of the positive expression-dependency
pairs of DepMap have a negative GI in HAP1 (Billmann et al., Figs. 5A and 6B). In this work the HAP1 map adds
nothing to the SL ranking in held-out lines, as a pretraining table or as labels, and a screen's own single and
double values as extra training targets do not raise the SL score (SL protocol §21).

## 3. Computational SL prediction

**Cell-line-specific prediction.** EXP2SL predicts SL in a named cell line from L1000 shRNA expression
signatures ([Wan et al., Frontiers in Pharmacology 2020](https://doi.org/10.3389/fphar.2020.00112)). SLWise and
MiT4SL also take the line as an input and evaluate transfer to lines outside training (§1).

**SL from DepMap dependencies.** Recursive Feature Machines predict CRISPR knockout viability from bulk
expression and mutation features of DepMap lines, then derive SL candidates from feature importance and
validate them by recovery of experimentally verified pairs
([Cai, Radhakrishnan and Uhler, bioRxiv 2023](https://doi.org/10.1101/2023.12.03.569803)). It is the closest
published relative of a two-stage, definition-1 route: dependency prediction first, SL candidates second.

**Foundation-model SL.** Cilantro-sl applies Geneformer to bulk expression of cancer cell lines, simulates
single-gene knockouts in silico, supervises a viability embedding on DepMap CRISPR data and trains a pair
classifier with conformal uncertainty. It is precedent for combining foundation-model representations,
dependency supervision and SL classification; its evaluation holds out pairs and genes, within cell lines,
and never holds out a cell line
([Hua, Haber and Ma, bioRxiv 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13160162/)). Running its released
code shows how little of the context reaches the evaluation
([our reproduction](../results/cilantro_reproduction_seed0/README.md)): stage one is scored only on the rows it
trained on, where a gene mean taken from other lines matches it (Spearman 0.854 against 0.851); every SL pair
carries one database label, copied to each line where both genes are among its 2,048 most expressed; and the
gene-holdout result reproduces at two-class AP 0.54, not the reported 0.71.

## 4. Dependency prediction from molecular context

Predicting dependencies from a cell's molecular profile has earlier work. DeepDEP predicts cancer dependencies
from integrative genomic profiles and transfers them to tumours
([Chiu et al., Science Advances 2021](https://doi.org/10.1126/sciadv.abh1275)); Recursive Feature Machines do
the same from expression and mutations (§3). Stage one is therefore not new as a task; what remains open is
whether a basal single-cell profile, read by a foundation model, predicts the context-dependent part of a
dependency in lines held out from training, beyond what bulk expression and a context-blind gene mean
already give.

## 5. Single-cell foundation models and perturbation prediction

| Work | Relevant contribution | Consequence for this project |
| --- | --- | --- |
| [STATE, Arc Institute](https://arcinstitute.org/news/virtual-cell-model-state) | Models changes in cell expression under perturbations across contexts | Response prediction is an intermediate capability whose downstream dependency value must be measured |
| [Tahoe-x1, official repository](https://github.com/tahoebio/tahoe-x1) | Perturbation-trained single-cell foundation model and supplied checkpoints | Frozen embeddings are an input representation; task holdout does not erase pretraining exposure |

Expression-distribution accuracy and dependency accuracy require separate evaluations, and a predicted
single-gene response is not a simulated double knockout.

Ahlmann-Eltze, Huber and Anders found that the evaluated deep perturbation models did not consistently
outperform deliberately simple mean or linear predictors; their combination experiments also show the
importance of an additive baseline. These findings concern the datasets and metrics studied, not every future
model or task ([Nature Methods 2025](https://www.nature.com/articles/s41592-025-02772-6)).

Systema shows how systematic expression variation can dominate evaluation scores and motivates evaluating
perturbation-specific effects; its revised references have limitations of their own, including sensitivity to
weak effects and reference choice
([Viñas Torné et al., online 2025, Nature Biotechnology 2026](https://www.nature.com/articles/s41587-025-02777-8)).

The literature is not unanimous about what a baseline win implies. A subsequent preprint reports stronger
deep-model performance under metrics calibrated against biologically informative controls, challenging
conclusions drawn from conventional MSE and correlations alone. This is a reason to inspect what a metric
measures, not to change a registered selector after observing test outcomes
([Deep Learning-Based Genetic Perturbation Models Do Outperform Uninformative Baselines on Well-Calibrated Metrics, 2025 preprint](https://www.biorxiv.org/content/10.1101/2025.10.20.683304v1.full)).

The same caution applies to dependencies. Correlation across all (line, gene) entries is dominated by which
genes are essential everywhere, which a context-blind gene mean already supplies; the context-dependent part
is measured per gene across held-out lines, against the gene mean and simple context predictors.
