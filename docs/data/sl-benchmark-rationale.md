# Research Objective, Data Coverage, and Evaluation Methodology of the Synthetic Lethality Prediction Benchmark

## 1. Binary SL Prediction Task

Given genes $g_i$, $g_j$ and a cell line $c$, the binary classification task predicts whether the gene pair is synthetic lethal (SL) in that cell line:

$$
f(g_i,g_j,c)\rightarrow s_{ij}^{(c)}\in\{0,1\}.
$$

Here $s_{ij}^{(c)}$ denotes the predicted class. Evaluation uses the continuous score $r_{ij}^{(c)}$ before thresholding, where a higher score indicates higher validation priority. If discrete class predictions are needed, one can take $s_{ij}^{(c)}=\mathbf{1}[r_{ij}^{(c)}\geq\tau]$. None of the four evaluation metrics requires specifying a classification threshold $\tau$.

Experimental labels are recorded per screen. A label of $1$ indicates that the gene pair met the screen's SL calling criterion, and $0$ indicates that it was tested but did not meet the criterion. Untested or undetermined gene pairs are not treated as negatives. When the same gene pair has conflicting experimental outcomes in the same cell line across screens, the primary evaluation retains the label of each screen separately. The model assigns a single score to that gene pair and cell line; study and screen identifiers are used only for provenance and grouping.

The training, validation, and test sets are split by cell line, containing 76, 17, and 20 cell lines, respectively. Cell lines derived from the same patient are assigned to the same split. The primary task evaluates generalization to unseen cell lines. Pairs are also grouped by whether they appear in training to examine generalization to unseen gene pairs.

## 2. Four Evaluation Metrics

Each screen compares only candidates that were actually tested and carry unambiguous labels. Let $n$ be the number of candidates, $P$ the number of positives, $\pi=P/n$ the positive rate, and $k=0.1n$ the top-10% cutoff. Only screens containing both positives and negatives are included.

| Metric | Definition | Question Answered |
|:--|:--|:--|
| Normalized AUPRC | $(\mathrm{AP}-\pi)/(1-\pi)$, where AP is average precision | How much does the model improve ranking positives ahead of negatives relative to the screen's positive-rate baseline? |
| AUROC | Probability that a randomly drawn positive scores higher than a randomly drawn negative (ties count as 0.5) | How well does the model distinguish positives from negatives? |
| Recall@10% | Number of positives in the top 10% divided by $\min(P,k)$ | Within a fixed budget, what fraction of the maximum recoverable positives does the model retrieve? |
| NDCG@10% | Positives in the top 10% weighted by rank $j$ as $1/\log_2(j+1)$, divided by the ideal ranking score | Does the model place positives at the very top of the validation list? |

<sub><b>Table 1.</b> All four metrics use binary experimental labels. Continuous scores are evaluated for ranking rather than regression error on genetic interaction (GI) strength. Tied scores and non-integer cutoffs follow [Evaluation Metrics §6](sl-benchmark-methods.md#6-evaluation-metrics).</sub>

## 3. Comparison with SynLethDB 3.0 and SLKB

| Comparison Item | SynLethDB 3.0 | SLKB | This Benchmark |
|:--|:--|:--|:--|
| Scope | Human SL and non-SL archived detail tables | Dual-gene perturbation results reported by primary studies | Filtered genetic screens eligible for evaluation |
| SL / non-SL records | 37,943 / 112,246 | 16,059 / 264,424 | 109,832 / 7,089,254 |
| Total records | 150,189 | 280,483, covering 148,040 unique gene pairs | 7,199,086 |
| Study and cell-line coverage | The non-SL table spans 11 PMIDs; 43.0% of SL records leave cell line blank or marked TBD | 11 studies, 22 cell lines, published 2016–2022 | 52 studies, 113 cell lines, 504 screens |
| Recording format and granularity | Gene-pair relationships annotated with evidence; one row may list multiple PMIDs and cell lines | Retains original calls and scores by study, cell line, and gene pair; supports rescoring from sgRNA counts | Each row corresponds to one gene pair in one screen; within the same study and cell line, screens are separated by anchor gene, library, or experimental condition |
| Labels and use | Integrates experimental, text-mining, and computational evidence; suited for retrieving reported pairs | Compares five scoring methods; majority voting operates across scoring methods with no cross-study voting rule | Retains both experimental hits and non-hits, supporting ranking evaluation over each screen's original candidate set in unseen cell lines |

**Compared with SynLethDB, the main difference is whether the comparison universe of a screen can be reconstructed.** For example, the SynLethDB non-SL table lists K562, JURKAT, and two PMIDs (30033366, 31300006) on a single row for CTNNBL1–POLD3. The field documentation does not specify a one-to-one mapping between the two lists. From that row alone, one cannot determine which cell lines each study tested or recover the full candidate set of each screen.

**Compared with SLKB, the main additions are more recent studies and broader cell-line coverage.** Using the counting unit of Table S1, 26 of the 62 studies collected before filtering were published between 2023 and 2026. For instance, [Klingbeil 2024](https://doi.org/10.1158/2159-8290.CD-23-1529) and [Harle 2025](https://doi.org/10.1186/s13059-025-03737-w) cover 22 and 26 cell lines, respectively. When the same study tests the same gene pair across multiple cell lines, one can hold the study and gene pair fixed and test whether a model ranks SL-positive cell lines ahead of non-hit lines. Approximately 73.4% of observations in the final dataset come from HAP1, so assessing coverage requires considering both the number of cell lines and repeated measurements across lines.

## 4. Role of Auxiliary Modalities in the Model

SL screens provide the primary supervision labels. Expression and perturbation data support modeling, with distinct roles during training and inference.

| Data | How the Model Uses It | Research Purpose |
|:--|:--|:--|
| Basal single-cell RNA-seq (basal scRNA-seq) | 77 cell lines have unperturbed single-cell expression profiles; the model reads the expression distribution of the cell population | Compare against the mean expression of the same cells (pseudobulk) to test whether cell-to-cell heterogeneity adds information |
| Bulk RNA-seq | The remaining 36 cell lines use DepMap bulk expression as cell-line context input during training | Expand training coverage; in cell lines with both measurements, compare bulk and single-cell expression |
| Perturb-seq | In the [multitask model](../05-research-roadmap.md), measured transcriptional responses to single-gene loss of function serve as auxiliary supervision during training | Test whether learning perturbation responses improves SL ranking |

<sub><b>Table 3.</b> The [Perturb-seq collection](perturbseq.md) is curated separately from the SL screens. Cell lines with genetic Perturb-seq data remain on the training side. Predictions for a new cell line never use its measured perturbation response, GeneEffect, or SL labels.</sub>

## 5. Cross-Study Label Conflicts and Hierarchical Averaging

When the same gene pair in the same cell line is reported as SL by study A and non-SL by study B, we [retain both experimental records by study provenance](sl-benchmark-methods.md#3-harmonisation-aggregation-and-filtering), labeled $1$ and $0$ respectively. The primary evaluation keeps both records, and the model assigns the same predicted score to both.

Studies can differ in perturbation modality, assay sensitivity, and hit-calling thresholds. A non-hit in study B does not rule out the interaction. Accordingly, we neither assign a single label by cross-study majority vote nor discard conflicting records. This preserves traceability of discrepancies, though these records alone cannot establish the true underlying SL state.

**Statistical meaning of hierarchical averaging.** Aligned with SLKB's granularity of distinguishing experimental records by study and cell line, a single study within a cell line (study × cell line) serves as the smallest aggregation unit. For any metric in Table 1, let $M_{c,s}$ denote the metric value for study $s$ in cell line $c$, $\mathcal S_c$ the set of evaluable studies in that cell line, and $\mathcal C$ the set of test cell lines. We first average equally across studies within each cell line, then average equally across cell lines:

$$
M_c = \frac{1}{|\mathcal S_c|}\sum_{s\in\mathcal S_c} M_{c,s},
\qquad
M = \frac{1}{|\mathcal C|}\sum_{c\in\mathcal C} M_c.
$$

$M$ represents the expected ranking performance when first drawing a test cell line uniformly at random and then drawing an evaluable study in that cell line uniformly at random. Studies do not receive higher weight for testing more gene pairs, and cell lines do not dominate the overall score by having more studies. Hierarchical averaging combines evaluation metrics across studies while keeping experimental labels separate.

In the [current primary evaluation](sl-benchmark-methods.md#6-evaluation-metrics), if a study contains multiple screens in the same cell line, $M_{c,s}$ is the mean of the metric across its eligible screens. Pooling all candidates before recomputing metrics can yield different results.
