# Synthetic-lethality benchmark: data sources and preprocessing

## Overview

We built a benchmark of synthetic-lethal (SL) gene pairs measured by experiment in human cell lines. The task is
defined for a cell line that the model did not see in training: given the line's basal expression profile, the model
ranks the gene pairs tested by a screen in that line so that SL pairs come first. The unit of the data is one gene pair
tested in one screen of one cell line. When a pair is tested in several screens or lines, each measurement is kept
separately so that context-specific labels are preserved.

Candidate studies (2,263 records) were gathered from Europe PMC, SynLethDB, BioGRID ORCS, SLKB, and published surveys
or citation tracing. After screening and full-text curation, 62 experimental studies contributed 612 screens across 135
cell lines (8,101,917 tested pairs, after deduplicating overlapping HAP1 pairs). Excluding non-genetic screens,
unresolved pairs, single-class screens, and six cell lines without a basal expression profile leaves **52 studies, 504
screens, 113 cell lines, and 7,199,086 pairs (109,832 SL pairs; 7,089,254 non-SL pairs)** in the SL classification
benchmark: **77 single-cell lines** (466 screens; 7,043,592 all pairs) split into training, validation and test sets,
plus **36 bulk-only lines** (38 screens; 155,494 all pairs) used in training only (Table 1).

<table>
<thead>
<tr>
  <th>Stage</th>
  <th align="right">Studies</th>
  <th align="right">Screens</th>
  <th align="right">Cell lines</th>
  <th align="right">All pairs</th>
  <th align="right">SL pairs</th>
  <th align="right">Non-SL pairs</th>
</tr>
</thead>
<tbody>
<tr><td>Candidate literature (Europe PMC, SynLethDB, BioGRID ORCS, SLKB, surveys)</td><td align="right">2,263</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td>&nbsp;&nbsp;Excluded at screening &amp; curation (2,057 screening; 113 full-text; 31 no public table)</td><td align="right">−2,201</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td><b>All collected screens</b> (incl. 60,493 unresolved pairs)</td><td align="right"><b>62</b></td><td align="right"><b>612</b></td><td align="right"><b>135</b></td><td align="right"><b>8,101,917</b></td><td align="right"><b>123,124</b></td><td align="right"><b>7,918,300</b></td></tr>
<tr><td>&nbsp;&nbsp;Dropped: non-genetic screens (drug/irradiation, gain-of-function, group calls)</td><td align="right">−9</td><td align="right">−42</td><td align="right">−11</td><td align="right">−558,074</td><td align="right">−12,667</td><td align="right">−540,234</td></tr>
<tr><td>&nbsp;&nbsp;Dropped: unresolved pairs in genetic screens</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">−55,320</td><td align="right">0</td><td align="right">0</td></tr>
<tr><td>&nbsp;&nbsp;Dropped: single-class genetic screens (unrankable)</td><td align="right">0</td><td align="right">−48</td><td align="right">−5</td><td align="right">−78,001</td><td align="right">−1</td><td align="right">−78,000</td></tr>
<tr><td>&nbsp;&nbsp;Dropped: 6 lines without any basal expression profile</td><td align="right">−1</td><td align="right">−18</td><td align="right">−6</td><td align="right">−211,436</td><td align="right">−624</td><td align="right">−210,812</td></tr>
<tr><td><b>SL benchmark total (single-cell + bulk training)</b></td><td align="right"><b>52</b></td><td align="right"><b>504</b></td><td align="right"><b>113</b></td><td align="right"><b>7,199,086</b></td><td align="right"><b>109,832</b></td><td align="right"><b>7,089,254</b></td></tr>
<tr><td>&nbsp;&nbsp;Core single-cell benchmark (40 train / 17 validation / 20 test)</td><td align="right">51</td><td align="right">466</td><td align="right">77</td><td align="right">7,043,592</td><td align="right">102,667</td><td align="right">6,940,925</td></tr>
<tr><td>&nbsp;&nbsp;Bulk-only training lines (training only)</td><td align="right">10</td><td align="right">38</td><td align="right">36</td><td align="right">155,494</td><td align="right">7,165</td><td align="right">148,329</td></tr>
</tbody>
</table>

<p><sub><b>Table 1.</b> Data selection from literature candidates to the SL classification benchmark, before
model-specific gene filters. Pair counts are screen–pair measurements. All collected screens include 60,493 unresolved
pairs (5,173 in non-genetic screens and 55,320 in genetic screens), none of which enter the benchmark. Ten studies
appear in the bulk-only training lines, one of which (Neggers et al., 2020) appears only there (51 + 1 = 52
studies).</sub></p>

## 1. Data sources

### 1.1 Genetic-interaction screens

We collected published pooled CRISPR screens, and a small number of RNAi screens, that measure the fitness effect of
the joint loss of two genes in human cell lines. Candidate records (2,263 in total) came from five sources: Europe PMC
title/abstract searches (1,842), SynLethDB (360), BioGRID ORCS (114), SLKB (15), and published surveys or citation
tracing including 2026 screens (41; records can appear in multiple sources). Title/abstract screening excluded 2,057
records (746 flagged non-human, review or computational; 1,311 off-topic), leaving 206 studies for full-text and
supplement review. We excluded 113 studies at full-text review (31 non-human, 22 duplicate, 22 computational or
reanalysis, 15 method-only, 14 non-SL, 6 reviews, 3 low-throughput) and 31 eligible studies without public per-line
pair tables (including Lin et al., 2025; eight screens). All benchmark labels come from experiments; none come from
computational prediction or text mining.

The 62 ingested studies (28 combinatorial and 34 anchor studies; Supplementary Table S1) use two designs:

<dl>
<dt><b>Combinatorial screens</b> (175 screens)</dt>
<dd>A double-perturbation library (for example dual-guide Cas9, hybrid Cas9–Cas12a or multiplexed Cas12a) targets
designed gene pairs directly. The two genes of a pair have no order.</dd>
<dt><b>Anchor screens</b> (437 screens)</dt>
<dd>One gene (the anchor) is lost in an isogenic background, by knockout or by a mutation, or is inhibited by a drug.
A genome-wide or focused library then screens partner genes against the parental line. The anchor is the first gene of
each pair. Of these screens, 298 are the query screens of the HAP1 genome-scale genetic-interaction map by Billmann et
al. (2026), covering 222 query gene knockouts.</dd>
</dl>

We read the data from each publication's supplementary tables, or from BioGRID ORCS when no table was provided, and
curated each source table with its own labelling rule (149 tables in total).

### 1.2 Reference data

- **Cell-line identity.** DepMap release 26Q1 (model identifier, patient identifier, lineage) and Cellosaurus for
  lines without a DepMap model.
- **Gene nomenclature.** The HGNC complete set (approved, previous and alias symbols) and the gene names of the
  DepMap 26Q1 CRISPR gene-effect matrix.
- **Basal profiles.** Public single-cell RNA-seq profiles of unperturbed parental lines, and DepMap 26Q1 bulk RNA-seq
  for lines without usable single-cell data.

## 2. Definition of screens and labels

### 2.1 Screens

We defined a *screen* as the set of gene pairs that one study tested in one cell line under one experimental setup
(one anchor, library, drug arm or condition). Each label belongs to exactly one screen. When a study reported several
time points or analyses of one line, we used one result per line (the integrated analysis, where available), so each
line counts once. For example, for Hayward et al. (2026) we used the single integrated table for each of its two lines
(MCF 10A and hTERT RPE-1).

### 2.2 Labels

For each screen we assigned one of three labels to each tested pair:

- **SL pair (positive, 1):** the pair meets the screen's SL criterion.
- **Non-SL pair (negative, 0):** the screen tested the pair and the criterion is not met. A negative label does not prove
  that the pair has no interaction.
- **Unresolved pair (excluded):** the pair was tested, but its label could not be decided (for example, conflicting
  constructs, an ambiguous gene symbol, or single-gene lethality in wild-type cells). We kept these pairs only in the
  curated archive for inspection and excluded all of them from training and evaluation.

Pairs that a screen did not test have no label. For each table, the SL criterion comes from the first source that the
study supports (Table 2).

| Source of the SL criterion | Tables | Criterion |
|:--|--:|:--|
| Published hit list | 78 | The study's own list of SL hits. |
| Authors' thresholds | 57 | The study's score and FDR cut-offs, applied to its full results table. |
| Published benchmark cut | 2 | The cut-offs of a published benchmark on the same data (GEMINI score and log fold change). |
| Default rule | 12 | FDR < 0.05 in the direction of reduced fitness, where the study states no cut-off. |

<p><sub><b>Table 2.</b> Sources of the SL criterion over the 149 curated tables.</sub></p>

The sign convention of an SL effect was taken from each study's text. When a study flagged a gene as lethal on its own,
we left non-hit pairs of that gene unresolved rather than labelling them as negatives.

Three cases illustrate the curation:

- **Billmann et al. (2026).** We used the study's negative genetic-interaction criterion (|qGI| > 0.3 and FDR < 0.1).
- **Schoot Uiterkamp et al. (2026), TRIP13 anchor.** The supplementary workbook lists tested genes and 46 SL hits
  separately; the main text reverses the SL and synthetic-viable counts, so we followed the workbook.
- **Maric et al. (2025), EXO1 anchor.** The day-6 table holds only selected genes, so we used the complete day-16 table
  and called a pair SL at a positive log fold change (depletion in the knockout) and positive-tail FDR < 0.05.

## 3. Harmonisation of identifiers

### 3.1 Cell lines

We mapped each line name to a reviewed DepMap model identifier, or to a Cellosaurus identifier (or project identifier
where Cellosaurus has no entry) for the 15 lines without a DepMap model (e.g. hTERT RPE-1, HEK 293T, HeLa S3). Every
mapping was reviewed by hand, joining spelling variants (RPE-1, RPE1, hTERT-RPE1) and separating distinct lines with
similar names (HEK 293 vs HEK 293T).

### 3.2 Genes

We kept original symbols and mapped each symbol to the current HGNC symbol (approved symbol, then unique previous
symbol, then unique alias) and then to the corresponding DepMap 26Q1 gene-effect name where unique. Unresolved symbols
cannot enter models that require a known gene. We recovered symbols converted to dates by spreadsheet software; where
recovery produced two conflicting entries for one pair (MARCH1 and MARCH2 in Maric et al., 2025), both pairs were left
unresolved. Drug anchors kept the drug name.

## 4. Pair aggregation and benchmark filtering

**Self-pairs.** We removed pairs whose two genes mapped to the same gene.

**Pair order.** Combinatorial pairs were sorted alphabetically so A–B and B–A form one pair; in anchor screens the
anchor stayed first.

**Constructs of one pair.** Multiple constructs or library symbols of the same pair within one screen were merged into
one pair entry: SL if any construct is SL, non-SL only if every construct is non-SL, and unresolved otherwise. In the
HAP1 map, this merged duplicate library symbols for 17 genes.

**Overlap between studies in HAP1.** Because the HAP1 map of Billmann et al. (2026) re-tests pairs already screened in
HAP1 by other studies, we removed any Billmann pair whose unordered gene pair appeared in another HAP1 study (removing
180,055 pairs and keeping 5,120,174). In all other lines, screens from different studies remain separate even when they
disagree.

**Benchmark inclusion criteria.** From the 612 collected screens across 135 cell lines (8,101,917 pairs), we applied
four sequential inclusion criteria (Table 1): (i) **genetic screens only** (loss of function in the unperturbed
parental line, without drug/irradiation treatment, activating anchors, or multi-line group calls), (ii) **resolved
binary labels only**, (iii) **two-class screens** containing at least one SL pair and one non-SL pair so within-screen
ranking is defined, and (iv) **a basal expression profile** (single-cell RNA-seq or DepMap bulk RNA-seq). These filters
retain **52 studies, 504 screens, 113 cell lines, and 7,199,086 pairs** (109,832 SL pairs; 7,089,254 non-SL pairs).

## 5. Kept cell lines and benchmark composition

The **113 kept cell lines** divide by basal expression modality into two groups:

- **Core single-cell benchmark (77 lines, 51 studies, 466 screens; 7,043,592 all pairs: 102,667 SL and 6,940,925
  non-SL).** Every line has a usable single-cell RNA-seq basal profile; 64 have measured DepMap gene effect and 13 do
  not. Across these 77 lines, 29 are screened by multiple studies and 48 by a single study (Supplementary Table S2).
- **Bulk-only training lines (36 lines, 10 studies, 38 screens; 155,494 all pairs: 7,165 SL and 148,329 non-SL).**
  These lines have DepMap bulk RNA-seq profiles only (including T84, SW837 and PA-TU-8902, whose public single-cell
  data were unusable) and contribute to model training only.

**Screen design and HAP1 concentration.** Within the 77 single-cell lines, **128 screens are combinatorial** (1,421,985
all pairs: 33,395 SL, 1,388,590 non-SL) and **338 are anchor screens** (5,621,607 all pairs: 69,272 SL, 5,552,335
non-SL). Because HAP1 alone contributes 310 screens and 5,281,233 pairs (67,835 SL, driven by the 288-screen Billmann
et al. map), the remaining 76 single-cell lines contribute 156 screens and 1,762,359 pairs (34,832 SL). Among the 36
bulk-only training lines, 36 screens are combinatorial (136,047 pairs, 7,021 SL) and 2 are anchor screens (19,447 pairs,
144 SL).

**Lineage coverage.** The 77 single-cell lines span 18 tissue lineages plus HEK-293 (Table 3), led by Lung (17 lines),
Pancreas (14), Skin (8), Myeloid (7) and Bowel (7).

| Lineage | Lines | Screens | All pairs | SL pairs | Non-SL pairs |
|:--|--:|--:|--:|--:|--:|
| Lung | 17 | 31 | 217,917 | 2,866 | 215,051 |
| Pancreas | 14 | 21 | 114,426 | 5,431 | 108,995 |
| Skin | 8 | 18 | 38,416 | 2,493 | 35,923 |
| Myeloid (incl. HAP1) | 7 | 326 | 5,638,231 | 77,243 | 5,560,988 |
| Bowel | 7 | 18 | 43,258 | 3,982 | 39,276 |
| Breast | 3 | 10 | 227,332 | 1,700 | 225,632 |
| Lymphoid | 3 | 7 | 156,595 | 863 | 155,732 |
| Soft Tissue | 3 | 3 | 5,218 | 269 | 4,949 |
| Other (10 lineages + HEK-293) | 15 | 32 | 602,199 | 7,820 | 594,379 |
| **Total (core single-cell)** | **77** | **466** | **7,043,592** | **102,667** | **6,940,925** |

<p><sub><b>Table 3.</b> Tissue-lineage distribution of the 77 kept single-cell benchmark lines. "Other" comprises Eye
(2), Head and Neck (2), Cervix (2), Liver (2), Prostate (1), CNS/Brain (1), Esophagus/Stomach (1), Ovary/Fallopian
Tube (1), Kidney (1), Bladder/Urinary Tract (1), and HEK-293 (1). Per-line details are in Supplementary Table S2.</sub></p>

## 6. Cell-line split

We split the **cell lines** — never the gene pairs — into training, validation and test sets, so every evaluation is on
unseen cell lines. We placed 17 validation and 20 test single-cell lines by hand across lineages, leaving 40
single-cell SL lines in training (Table 4). Every cell line with genetic Perturb-seq data (23 of the 77 lines) and its
patient siblings (3 further lines: eHAP, DLD-1, HEK-293) are placed in training. All lines from one patient stay on the
same side, and unscreened lines sharing a patient with a held-out line are excluded from training.

We report test performance on two sets: **all 20 test lines**, and the **3 test lines without measured DepMap gene
effect** (MeWo, MP41, SK-MEL-5). Training also includes the 36 bulk-only SL lines (76 SL training lines total).

| Set | Lines | No GeneEffect | Screens | All pairs | SL pairs | Share of SL | Non-SL pairs |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Training (single-cell) | 40 | 5 | 403 | 6,441,106 | 90,988 | 88.6% | 6,350,118 |
| Validation (single-cell) | 17 | 5 | 25 | 178,248 | 5,203 | 5.1% | 173,045 |
| Test (single-cell) | 20 | 3 | 38 | 424,238 | 6,476 | 6.3% | 417,762 |
| **Single-cell benchmark** | **77** | **13** | **466** | **7,043,592** | **102,667** | **100.0%** | **6,940,925** |
| Training (bulk-only) | 36 | — | 38 | 155,494 | 7,165 | — | 148,329 |
| **Total benchmark** | **113** | — | **504** | **7,199,086** | **109,832** | — | **7,089,254** |

<p><sub><b>Table 4.</b> The cell-line split. Validation and test always evaluate against the original binary SL labels.</sub></p>

## 7. Evaluation metrics

### 7.1 Unit of evaluation

A model assigns a score to each labelled pair of a held-out cell line. We evaluate rankings **within each screen**,
never comparing scores across screens or lines. Because screens differ in library size and positive rate, within-screen
ranking requires no cross-screen calibration and does not reward predicting screen-level hit rates.

A screen enters evaluation if it is a genetic screen of a validation or test line and holds at least one SL pair and
one non-SL pair after gene-vocabulary filters (requiring both genes of a combinatorial pair and the partner gene of an
anchor pair). Unresolved pairs are never scored. Every method is evaluated on the same pair universe; pairs uncovered
by a published baseline receive the median score of its covered held-out pairs so no pair is dropped post hoc.

### 7.2 Metrics of one screen

Let a screen hold $n$ scored pairs, $P$ SL pairs and $N = n - P$ non-SL pairs, with SL fraction $\pi = P/n$. We compute
four metrics, each handling ties explicitly so a constant score equals a random ranking:

**Normalized AUPRC.** Average precision (AP, step-wise area under the precision–recall curve) rescaled so random = 0
and perfect = 1:

$$
\mathrm{AUPRC}_{\mathrm{norm}} = \frac{\mathrm{AP} - \pi}{1 - \pi}.
$$

**AUROC.** Probability that a random SL pair ranks above a random non-SL pair of the same screen (ties count as half;
random = 0.5):

$$
\mathrm{AUROC} = \frac{1}{P\,N}\sum_{i \in \mathrm{SL}}\sum_{j \in \mathrm{non\text{-}SL}}\Big(\mathbb{1}[s_i > s_j] + \tfrac12\,\mathbb{1}[s_i = s_j]\Big).
$$

**Recall in the top 10%.** Fraction of SL pairs ranked in the top $k = 0.1\,n$ places, normalized by $\min(P, k)$ so
perfect = 1 in every screen:

$$
\mathrm{Recall@10\%} = \frac{\sum_{i \in \mathrm{SL}} c_i}{\min(P,\,k)},
$$

where $c_i$ is the expected fraction of pair $i$'s tied block falling in the top $k$ places.

**NDCG in the top 10%.** Discounted cumulative gain of SL pairs over the top $k$ places, divided by the ideal ranking:

$$
\mathrm{NDCG@10\%} = \frac{\sum_{i \in \mathrm{SL}} \bar d(r_i)}{\sum_{r=1}^{P} d(r)}, \qquad d(r) = \frac{w_r}{\log_2(r+1)},
$$

where $w_r$ is the weight of place $r$ inside the top $k$ and $\bar d(r_i)$ is the mean of $d$ over pair $i$'s tied
block.

The headline summary is the **mean of the four metrics**, combining whole-ranking discrimination (AUROC),
precision–recall balance (normalized AUPRC), and top-of-list prioritization (Recall@10% and NDCG@10%).

### 7.3 Hierarchical aggregation over screens, studies and lines

We average each metric in three hierarchical steps so that no large screen or multi-screen study dominates a line, and
no cell line dominates a split:

1. **Study level:** mean of each metric across the screens of that study in a given line.
2. **Line level:** mean across all studies that screened that line.
3. **Set level:** mean across the cell lines of the validation set (17 lines), all 20 test lines, or the 3 test lines
   without measured gene effect.

A line's four-metric mean is the mean of its four line-level metrics, and the set score is the mean over cell lines,
matching the benchmark's claim of generalization to unseen cell lines.

### 7.4 Model selection, seeds and uncertainty

Model selection uses validation lines only: validation normalized AUPRC selects the checkpoint, and the validation
four-metric mean compares model variants. Reported models are trained with three random seeds; line metrics are averaged
over seeds before aggregating across lines. Test lines are scored once and never used for selection, and the 3 test
lines without measured gene effect are reported for context without deciding model choice. Pairwise model comparisons
use per-line differences with a 95% confidence interval from 1,000 paired bootstrap resamples of cell lines.

## 8. Limitations

- **Negatives are not proven non-interactions.** A non-SL pair means only that the screen did not call it SL at its
  threshold, and screens vary in statistical power.
- **Labels conflict.** A pair can be SL in one screen and non-SL in another, even in the same line; both are kept.
- **Study and line are confounded.** 48 of the 77 single-cell lines are screened by one study only, so library and
  labelling rule vary with the line.
- **Criteria differ between studies.** Binary labels follow each study's criterion where available (Table 2), so hit
  strictness varies across studies.

## Supplementary tables

<details>
<summary><b>Supplementary Table S1.</b> The 62 studies that contributed data. "Lines" counts cell lines screened in the study before selection.</summary>

| Study (first author) | Year | Design | Lines | SL criterion | Reference |
|:--|--:|:--|--:|:--|:--|
| Chan | 2025 | combinatorial | 10 | published hit list | [doi:10.1038/s41588-025-02222-1](https://doi.org/10.1038/s41588-025-02222-1) |
| Dede | 2020 | combinatorial | 3 | authors' thresholds | [doi:10.1186/s13059-020-02173-2](https://doi.org/10.1186/s13059-020-02173-2) |
| Du | 2017 | combinatorial | 1 | published hit list | [doi:10.1038/nmeth.4286](https://doi.org/10.1038/nmeth.4286) |
| Ebright | 2026 | combinatorial | 12 | authors' thresholds | [doi:10.64898/2026.09.24.754062](https://doi.org/10.64898/2026.09.24.754062) |
| Esmaeili Anvar | 2024 | combinatorial | 4 | authors' thresholds | [doi:10.1038/s41467-024-47795-3](https://doi.org/10.1038/s41467-024-47795-3) |
| Fielden | 2025 | combinatorial | 3 | authors' thresholds | [doi:10.1038/s41586-025-08815-4](https://doi.org/10.1038/s41586-025-08815-4) |
| Flister (genome-wide library) | 2025 | combinatorial | 2 | published hit list | [doi:10.1016/j.celrep.2025.116512](https://doi.org/10.1016/j.celrep.2025.116512) |
| Flister (hybrid library) | 2025 | combinatorial | 20 | published hit list | [doi:10.1016/j.celrep.2025.116512](https://doi.org/10.1016/j.celrep.2025.116512) |
| Fong | 2024 | combinatorial | 7 | authors' thresholds | [doi:10.1038/s41588-024-01971-9](https://doi.org/10.1038/s41588-024-01971-9) |
| Gonatopoulos-Pournatzis | 2020 | combinatorial | 2 | published hit list | [doi:10.1038/s41587-020-0437-z](https://doi.org/10.1038/s41587-020-0437-z) |
| Han | 2017 | combinatorial | 1 | published hit list | [doi:10.1038/nbt.3834](https://doi.org/10.1038/nbt.3834) |
| Harle | 2025 | combinatorial | 26 | published hit list | [doi:10.1186/s13059-025-03737-w](https://doi.org/10.1186/s13059-025-03737-w) |
| Hayward | 2026 | combinatorial | 2 | authors' thresholds | [doi:10.1038/s41587-026-03339-2](https://doi.org/10.1038/s41587-026-03339-2) |
| Horlbeck | 2018 | combinatorial | 2 | authors' thresholds | [doi:10.1016/j.cell.2018.06.010](https://doi.org/10.1016/j.cell.2018.06.010) |
| Ito | 2021 | combinatorial | 11 | published benchmark cut | [doi:10.1038/s41588-021-00967-z](https://doi.org/10.1038/s41588-021-00967-z) |
| Klingbeil | 2024 | combinatorial | 22 | published benchmark cut | [doi:10.1158/2159-8290.CD-23-1529](https://doi.org/10.1158/2159-8290.CD-23-1529) |
| Knoll | 2025 | combinatorial | 2 | authors' thresholds | [doi:10.1158/0008-5472.can-25-1464](https://doi.org/10.1158/0008-5472.can-25-1464) |
| Najm | 2018 | combinatorial | 6 | FDR < 0.05 | [doi:10.1038/nbt.4048](https://doi.org/10.1038/nbt.4048) |
| Najm | 2023 | combinatorial | 7 | FDR < 0.05; authors' thresholds | [doi:10.1038/s41467-023-36150-7](https://doi.org/10.1038/s41467-023-36150-7) |
| Nebenführ | 2026 | combinatorial | 1 | authors' thresholds | [doi:10.1016/j.celrep.2025.116850](https://doi.org/10.1016/j.celrep.2025.116850) |
| Parrish | 2021 | combinatorial | 2 | published hit list | [doi:10.1016/j.celrep.2021.109597](https://doi.org/10.1016/j.celrep.2021.109597) |
| Rosenbluh | 2016 | combinatorial | 4 | authors' thresholds | [doi:10.1016/j.cels.2016.09.001](https://doi.org/10.1016/j.cels.2016.09.001) |
| Shen | 2017 | combinatorial | 3 | published hit list | [doi:10.1038/nmeth.4225](https://doi.org/10.1038/nmeth.4225) |
| Tang | 2022 | combinatorial | 1 | authors' thresholds | [doi:10.1016/j.xpro.2022.101556](https://doi.org/10.1016/j.xpro.2022.101556) |
| Thompson | 2021 | combinatorial | 3 | published hit list | [doi:10.1038/s41467-021-21478-9](https://doi.org/10.1038/s41467-021-21478-9) |
| Wong | 2016 | combinatorial | 1 | authors' thresholds | [doi:10.1073/pnas.1517883113](https://doi.org/10.1073/pnas.1517883113) |
| Zhao | 2018 | combinatorial | 2 | published hit list | [doi:10.1016/j.molcel.2018.01.017](https://doi.org/10.1016/j.molcel.2018.01.017) |
| Adhikari | 2018 | anchor | 1 | authors' thresholds | [PMID 30194290](https://pubmed.ncbi.nlm.nih.gov/30194290/) |
| Alborzinia | 2023 | anchor | 2 | FDR < 0.05 | [PMID 37435859](https://pubmed.ncbi.nlm.nih.gov/37435859/) |
| Amitzi | 2024 | anchor | 1 | authors' thresholds | [doi:10.1093/g3journal/jkae052](https://doi.org/10.1093/g3journal/jkae052) |
| Aregger | 2020 | anchor | 1 | authors' thresholds | [doi:10.1038/s42255-020-0211-z](https://doi.org/10.1038/s42255-020-0211-z) |
| Baxter | 2023 | anchor | 1 | published hit list | [PMID 37866880](https://pubmed.ncbi.nlm.nih.gov/37866880/) |
| Benslimane | 2021 | anchor | 1 | authors' thresholds | [PMID 33660365](https://pubmed.ncbi.nlm.nih.gov/33660365/) |
| Billmann | 2026 | anchor | 1 | published hit list | — |
| Chai | 2020 | anchor | 1 | published hit list | [doi:10.1016/j.brainres.2019.146601](https://doi.org/10.1016/j.brainres.2019.146601) |
| Clements | 2020 | anchor | 1 | FDR < 0.05 | [PMID 33257658](https://pubmed.ncbi.nlm.nih.gov/33257658/) |
| Dhoonmoon | 2020 | anchor | 1 | authors' thresholds | [PMID 32542389](https://pubmed.ncbi.nlm.nih.gov/32542389/) |
| Drainas | 2020 | anchor | 1 | FDR < 0.05 | [PMID 32268084](https://pubmed.ncbi.nlm.nih.gov/32268084/) |
| Feng | 2022 | anchor | 1 | published hit list | [PMID 35559673](https://pubmed.ncbi.nlm.nih.gov/35559673/) |
| Feng | 2024 | anchor | 1 | authors' thresholds | [doi:10.1101/2024.02.27.582393](https://doi.org/10.1101/2024.02.27.582393) |
| Hill | 2019 | anchor | 1 | authors' thresholds | [PMID 31868589](https://pubmed.ncbi.nlm.nih.gov/31868589/) |
| Jung | 2022 | anchor | 1 | FDR < 0.05 | [doi:10.1101/2022.05.26.493623](https://doi.org/10.1101/2022.05.26.493623) |
| Ku | 2020 | anchor, combinatorial | 1 | authors' thresholds | [doi:10.1038/s41467-020-16078-y](https://doi.org/10.1038/s41467-020-16078-y) |
| Köferle | 2022 | anchor | 7 | authors' thresholds | [doi:10.1016/j.celrep.2022.110636](https://doi.org/10.1016/j.celrep.2022.110636) |
| Liang | 2020 | anchor | 1 | published hit list | [PMID 31551363](https://pubmed.ncbi.nlm.nih.gov/31551363/) |
| Liu | 2019 | anchor | 1 | authors' thresholds | [PMID 30862715](https://pubmed.ncbi.nlm.nih.gov/30862715/) |
| Maric | 2025 | anchor | 1 | FDR < 0.05 | [doi:10.1038/s41467-025-63349-7](https://doi.org/10.1038/s41467-025-63349-7) |
| Mengwasser | 2019 | anchor | 2 | authors' thresholds | [doi:10.1016/j.molcel.2018.11.008](https://doi.org/10.1016/j.molcel.2018.11.008) |
| Neggers | 2020 | anchor | 1 | published hit list | [doi:10.1016/j.celrep.2020.108493](https://doi.org/10.1016/j.celrep.2020.108493) |
| Park | 2023 | anchor | 2 | published hit list | [PMID 37047518](https://pubmed.ncbi.nlm.nih.gov/37047518/) |
| — (see reference) | 2021 | anchor | 2 | authors' thresholds | [PMID 34108663](https://pubmed.ncbi.nlm.nih.gov/34108663/) |
| — (see reference) | 2023 | anchor | 2 | authors' thresholds | [doi:10.1093/nar/gkad756](https://doi.org/10.1093/nar/gkad756) |
| Schick | 2019 | anchor | 1 | published hit list | [doi:10.1038/s41588-019-0477-9](https://doi.org/10.1038/s41588-019-0477-9) |
| Schoot Uiterkamp | 2026 | anchor | 1 | published hit list | [doi:10.1038/s41467-026-79311-0](https://doi.org/10.1038/s41467-026-79311-0) |
| Segura-Bayona | 2026 | anchor | 2 | FDR < 0.05 | [doi:10.1038/s41594-026-01827-2](https://doi.org/10.1038/s41594-026-01827-2) |
| Tuano | 2023 | anchor | 2 | published hit list | [PMID 36991492](https://pubmed.ncbi.nlm.nih.gov/36991492/) |
| Vichas | 2021 | anchor | 1 | published hit list | [PMID 34373451](https://pubmed.ncbi.nlm.nih.gov/34373451/) |
| Vizeacoumar | 2013 | anchor | 1 | published hit list | [doi:10.1038/msb.2013.54](https://doi.org/10.1038/msb.2013.54) |
| Wang | 2017 | anchor | 6 | published hit list | [doi:10.1016/j.cell.2017.01.013](https://doi.org/10.1016/j.cell.2017.01.013) |
| Zhang | 2023 | anchor | 1 | authors' thresholds | [doi:10.1101/2023.08.31.555634](https://doi.org/10.1101/2023.08.31.555634) |
| Zhang | 2026 | anchor, combinatorial | 5 | published hit list | [doi:10.1016/j.bbamcr.2025.120070](https://doi.org/10.1016/j.bbamcr.2025.120070) |
| Zimmermann | 2018 | anchor | 3 | published hit list | [doi:10.1038/s41586-018-0291-z](https://doi.org/10.1038/s41586-018-0291-z) |

</details>

<details>
<summary><b>Supplementary Table S2.</b> The 77 cell lines of the core single-cell SL benchmark. "3 of 4" means that 3 of the line's 4 screens passed selection. Pair counts are over the selected screens.</summary>

| Cell line | DepMap / Cellosaurus ID | Lineage | Set | Measured gene effect | Screens | All pairs | SL pairs | Non-SL pairs | SL fraction (%) | Studies |
|:--|:--|:--|:--|:--|--:|--:|--:|--:|--:|:--|
| HAP1 | ACH-002475 | Myeloid | training | yes | 310 of 330 | 5,281,233 | 67,835 | 5,213,398 | 1.28 | Amitzi 2024, Aregger 2020, Billmann 2026, Gonatopoulos-Pournatzis 2020, Schick 2019 |
| eHAP | — | Myeloid | training | no | 4 of 5 | 161,394 | 6,572 | 154,822 | 4.07 | Maric 2025, Nebenführ 2026, Segura-Bayona 2026 |
| hTERT-RPE1 | CVCL_4388 | Eye | training | no | 12 of 16 | 323,759 | 6,487 | 317,272 | 2.00 | Drainas 2020, Feng 2024, Fielden 2025, Gonatopoulos-Pournatzis 2020, Hayward 2026, Schoot Uiterkamp 2026, Thompson 2021, Zimmermann 2018, PMID 34108663 (2021), PMID 37702151 (2023) |
| K-562 | ACH-000551 | Myeloid | training | yes | 5 | 126,537 | 2,355 | 124,182 | 1.86 | Esmaeili Anvar 2024, Fielden 2025, Han 2017, Horlbeck 2018, Klingbeil 2024 |
| HPAF-II | ACH-000094 | Pancreas | test | yes | 3 | 12,929 | 1,963 | 10,966 | 15.18 | Ebright 2026, Harle 2025, Klingbeil 2024 |
| IPC-298 | ACH-000915 | Skin | validation | yes | 2 | 14,950 | 1,559 | 13,391 | 10.43 | Ebright 2026, Ito 2021 |
| PANC-1 | ACH-000164 | Pancreas | training | yes | 2 | 15,412 | 918 | 14,494 | 5.96 | Ebright 2026, Flister 2025 |
| Panc 02.03 | ACH-000042 | Pancreas | test | yes | 1 | 10,296 | 844 | 9,452 | 8.20 | Ebright 2026 |
| HT-29 | ACH-000552 | Bowel | training | yes | 4 | 7,102 | 834 | 6,268 | 11.74 | Dede 2020, Flister 2025, Najm 2018, Rosenbluh 2016 |
| COLO 205 | ACH-001039 | Bowel | test | yes | 1 | 10,296 | 790 | 9,506 | 7.67 | Ebright 2026 |
| A549 | ACH-000681 | Lung | training | yes | 11 | 130,022 | 775 | 129,247 | 0.60 | Dede 2020, Esmaeili Anvar 2024, Flister 2025, Fong 2024, Harle 2025, Ito 2021, Klingbeil 2024, Najm 2018, Shen 2017, Zhang 2026, Zhao 2018 |
| HCT-15 | ACH-000997 | Bowel | training | yes | 1 | 10,296 | 728 | 9,568 | 7.07 | Ebright 2026 |
| LU99 | ACH-000444 | Lung | test | yes | 1 of 2 | 7,646 | 445 | 7,201 | 5.82 | Knoll 2025 |
| PC-9 | ACH-000779 | Lung | validation | no | 1 of 7 | 1,030 | 87 | 943 | 8.45 | Köferle 2022, Parrish 2021, Vichas 2021 |
| SW 1573 | ACH-000677 | Lung | training | yes | 1 of 2 | 7,646 | 534 | 7,112 | 6.98 | Knoll 2025 |
| RKO | ACH-000943 | Bowel | training | yes | 2 | 6,409 | 557 | 5,852 | 8.69 | Flister 2025, Rosenbluh 2016 |
| PA-TU-8988T | ACH-000023 | Pancreas | validation | yes | 1 | 19,064 | 499 | 18,565 | 2.62 | Dhoonmoon 2020 |
| HCT 116 | ACH-000971 | Bowel | training | yes | 5 of 6 | 2,022 | 449 | 1,573 | 22.21 | Rosenbluh 2016, Vizeacoumar 2013 |
| SNU-410 | ACH-000517 | Pancreas | validation | yes | 1 | 10,296 | 488 | 9,808 | 4.74 | Ebright 2026 |
| DLD-1 | ACH-001061 | Bowel | training | yes | 4 | 2,017 | 464 | 1,553 | 23.00 | Mengwasser 2019, Rosenbluh 2016 |
| MCF 10A | ACH-001357 | Breast | validation | no | 4 of 6 | 58,527 | 1,280 | 57,247 | 2.19 | Baxter 2023, Fong 2024, Hayward 2026, Ku 2020 |
| JURKAT | ACH-000995 | Lymphoid | training | yes | 2 | 78,034 | 417 | 77,617 | 0.53 | Horlbeck 2018, Jung 2022 |
| MEL-JUSO | ACH-000881 | Skin | test | yes | 4 | 9,993 | 370 | 9,623 | 3.70 | Esmaeili Anvar 2024, Ito 2021, Najm 2018 |
| MDA-MB-231 | ACH-000768 | Breast | test | yes | 5 | 160,045 | 344 | 159,701 | 0.21 | Flister 2025, Fong 2024, Klingbeil 2024, Zhang 2026 |
| A-375 | ACH-000219 | Skin | training | yes | 5 | 6,071 | 326 | 5,745 | 5.37 | Alborzinia 2023, Esmaeili Anvar 2024, Harle 2025, Najm 2018, Thompson 2021 |
| THP-1 | ACH-000146 | Myeloid | training | yes | 4 of 5 | 43,970 | 310 | 43,660 | 0.71 | Klingbeil 2024, Najm 2023, Wang 2017 |
| 22Rv1 | ACH-000956 | Prostate | test | yes | 1 | 1,225 | 274 | 951 | 22.37 | Tang 2022 |
| Reh | ACH-000960 | Lymphoid | test | yes | 3 | 41,574 | 265 | 41,309 | 0.64 | Najm 2023 |
| NCI-H1299 | ACH-000510 | Lung | training | yes | 4 | 42,947 | 263 | 42,684 | 0.61 | Flister 2025, Harle 2025, Klingbeil 2024 |
| GI-1 | ACH-000756 | CNS/Brain | test | yes | 1 | 4,708 | 231 | 4,477 | 4.91 | Ito 2021 |
| HeLa | ACH-001086 | Cervix | validation | no | 3 of 6 | 4,927 | 143 | 4,784 | 2.90 | Clements 2020, Parrish 2021, Shen 2017, Zhao 2018, Zimmermann 2018 |
| NALM-6 | ACH-000938 | Lymphoid | validation | yes | 2 of 7 | 36,987 | 181 | 36,806 | 0.49 | Benslimane 2021, Hill 2019 |
| RH-30 | ACH-000833 | Soft Tissue | test | yes | 1 | 2,402 | 179 | 2,223 | 7.45 | Klingbeil 2024 |
| MIA PaCa-2 | ACH-000601 | Pancreas | training | yes | 3 of 11 | 24,546 | 167 | 24,379 | 0.68 | Flister 2025, Harle 2025, Köferle 2022, Zhang 2026 |
| LS 180 | ACH-000957 | Bowel | validation | yes | 1 | 5,116 | 160 | 4,956 | 3.13 | Flister 2025 |
| A427 | ACH-000757 | Lung | validation | yes | 1 | 8,824 | 157 | 8,667 | 1.78 | Fong 2024 |
| SNU-1 | ACH-000932 | Esophagus/Stomach | test | yes | 1 | 5,116 | 155 | 4,961 | 3.03 | Flister 2025 |
| BxPC-3 | ACH-000535 | Pancreas | training | yes | 2 | 10,641 | 149 | 10,492 | 1.40 | Ebright 2026, Harle 2025 |
| Detroit 562 | ACH-000207 | Head and Neck | test | yes | 1 | 5,116 | 144 | 4,972 | 2.81 | Flister 2025 |
| AsPC-1 | ACH-000222 | Pancreas | validation | yes | 2 | 2,699 | 135 | 2,564 | 5.00 | Harle 2025, Klingbeil 2024 |
| NCI-H209 | ACH-000290 | Lung | validation | yes | 1 | 2,361 | 116 | 2,245 | 4.91 | Klingbeil 2024 |
| MeWo | ACH-000987 | Skin | test | no | 3 | 5,971 | 106 | 5,865 | 1.78 | Harle 2025, Ito 2021, Thompson 2021 |
| NCI-H1048 | ACH-000866 | Lung | validation | yes | 1 | 2,358 | 99 | 2,259 | 4.20 | Klingbeil 2024 |
| HEK-293 | ACH-001085 | — | training | no | 1 | 6,192 | 94 | 6,098 | 1.52 | Du 2017 |
| NCI-H211 | ACH-000639 | Lung | training | yes | 1 | 2,377 | 90 | 2,287 | 3.79 | Klingbeil 2024 |
| RD | ACH-000169 | Soft Tissue | validation | yes | 1 | 2,401 | 87 | 2,314 | 3.62 | Klingbeil 2024 |
| MOLM-13 | ACH-000362 | Myeloid | test | yes | 1 | 2,388 | 80 | 2,308 | 3.35 | Klingbeil 2024 |
| Set-2 | ACH-000195 | Myeloid | validation | yes | 1 | 2,384 | 78 | 2,306 | 3.27 | Klingbeil 2024 |
| OVCAR-8 | ACH-000696 | Ovary/Fallopian Tube | test | yes | 4 | 2,424 | 77 | 2,347 | 3.18 | Dede 2020, Najm 2018, Wong 2016 |
| MCF-7 | ACH-000019 | Breast | training | yes | 1 | 8,760 | 76 | 8,684 | 0.87 | Fong 2024 |
| PA-TU-8988S | ACH-000022 | Pancreas | validation | yes | 1 | 4,782 | 73 | 4,709 | 1.53 | Ito 2021 |
| LK-2 | ACH-000769 | Lung | test | yes | 2 | 5,463 | 61 | 5,402 | 1.12 | Flister 2025, Harle 2025 |
| 293T | CVCL_0063 | Kidney | training | no | 1 | 2,628 | 59 | 2,569 | 2.25 | Shen 2017 |
| PLC/PRF/5 | ACH-001318 | Liver | test | yes | 1 | 18,931 | 58 | 18,873 | 0.31 | Liang 2020 |
| T3M-4 | ACH-000085 | Pancreas | training | yes | 1 | 2,363 | 55 | 2,308 | 2.33 | Klingbeil 2024 |
| SK-MEL-2 | ACH-001190 | Skin | training | yes | 1 | 341 | 44 | 297 | 12.90 | Harle 2025 |
| SK-MES-1 | ACH-000665 | Lung | training | yes | 1 | 342 | 42 | 300 | 12.28 | Harle 2025 |
| Capan-1 | ACH-000354 | Pancreas | training | yes | 1 | 322 | 40 | 282 | 12.42 | Harle 2025 |
| KP-4 | ACH-000265 | Pancreas | training | yes | 1 | 354 | 39 | 315 | 11.02 | Harle 2025 |
| NCI-H1975 | ACH-000587 | Lung | training | yes | 1 | 355 | 39 | 316 | 10.99 | Harle 2025 |
| EBC-1 | ACH-000563 | Lung | training | yes | 1 | 349 | 36 | 313 | 10.32 | Harle 2025 |
| NCI-H1568 | ACH-000869 | Lung | training | yes | 1 | 363 | 36 | 327 | 9.92 | Harle 2025 |
| NCI-H2087 | ACH-000841 | Lung | training | yes | 1 | 5,116 | 34 | 5,082 | 0.66 | Flister 2025 |
| SK-MEL-28 | ACH-000615 | Skin | validation | no | 1 | 377 | 33 | 344 | 8.75 | Harle 2025 |
| CFPAC-1 | ACH-000138 | Pancreas | training | yes | 1 | 374 | 33 | 341 | 8.82 | Harle 2025 |
| CAL 27 | ACH-000832 | Head and Neck | test | yes | 2 | 116,923 | 33 | 116,890 | 0.03 | Fong 2024, Zhang 2026 |
| MP41 | ACH-002010 | Eye | test | no | 1 | 416 | 30 | 386 | 7.21 | Chan 2025 |
| A2058 | ACH-000788 | Skin | training | yes | 1 | 337 | 28 | 309 | 8.31 | Harle 2025 |
| COR-L23 | ACH-000662 | Lung | training | yes | 1 | 367 | 28 | 339 | 7.63 | Harle 2025 |
| SU.86.86 | ACH-000114 | Pancreas | training | yes | 1 | 348 | 28 | 320 | 8.05 | Harle 2025 |
| HeLa S3 | CVCL_0058 | Cervix | validation | no | 1 | 1,165 | 28 | 1,137 | 2.40 | Fielden 2025 |
| SK-MEL-5 | ACH-000730 | Skin | test | no | 1 | 376 | 27 | 349 | 7.18 | Harle 2025 |
| NCI-H23 | ACH-000900 | Lung | training | yes | 1 | 351 | 24 | 327 | 6.84 | Harle 2025 |
| U-937 | ACH-000406 | Myeloid | training | yes | 1 | 20,325 | 13 | 20,312 | 0.06 | Chai 2020 |
| T24 | ACH-000018 | Bladder/Urinary Tract | training | yes | 1 | 108,665 | 6 | 108,659 | 0.01 | Zhang 2026 |
| HT-1080 | ACH-000054 | Soft Tissue | training | yes | 1 | 415 | 3 | 412 | 0.72 | Alborzinia 2023 |
| Hep 3B2.1-7 | ACH-000625 | Liver | training | no | 1 of 3 | 4 | 1 | 3 | 25.00 | Köferle 2022 |

</details>
