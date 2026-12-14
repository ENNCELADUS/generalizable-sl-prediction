# Synthetic-lethality benchmark: data sources and preprocessing

## Overview

We built a benchmark of synthetic-lethal (SL) gene pairs measured experimentally in human cell lines. The task is
defined for a cell line that the model did not see during training: given the line's unperturbed basal transcriptome,
the model ranks the gene pairs tested by a screen in that line so that the pairs classified as SL come first. The unit
of data is therefore one **gene pair tested in one screen of one cell line** (one screen–pair measurement). When the
same gene pair is tested across multiple screens or cell lines, each measurement is kept separately so that
context-specific differences are preserved.

To build the benchmark, we assembled **2,263 candidate literature records** from five sources — Europe PMC title and
abstract searches (1,842), SynLethDB (360), BioGRID ORCS (114), SLKB (15), and published surveys or citation tracing
including recent 2026 screens (41; records can appear in more than one source). After title/abstract screening
(excluding 2,057 non-human, review, computational, or off-topic records), we examined **206 studies** in full text,
excluded 113 that did not report new high-throughput human SL screens and 31 eligible studies lacking public per-line
score tables, and ingested **62 experimental studies** covering **612 screens**, **135 cell lines**, and **8,101,917
tested pairs** (after removing 180,055 overlapping HAP1 pairs from Billmann et al., 2026). We then excluded non-genetic
conditions (drug/irradiation, activating anchors, and multi-line group calls), unresolved pairs, single-class screens,
and six lines without any basal expression profile.

In total, **52 studies, 504 screens, 113 cell lines, and 7,199,086 pairs (109,832 SL pairs; 7,089,254 non-SL pairs)**
enter the SL benchmark: a **core single-cell SL benchmark** of **77 cell lines** (**466 screens; 7,043,592 all pairs:
102,667 SL pairs and 6,940,925 non-SL pairs**) split into training, validation and test sets, plus **36 bulk-only
training lines** (**38 screens; 155,494 all pairs: 7,165 SL pairs and 148,329 non-SL pairs**) used in training only.
Within the benchmark, **96.5%** of all pairs also carry a biologically meaningful continuous genetic-interaction (GI) or
knockout-versus-wild-type differential-fitness score suitable for continuous SL regression: **6,795,286 pairs** across
40 studies and 73 lines in the single-cell benchmark (**1,675,122 pairs** across 39 studies excluding the single-line
HAP1 genome-scale qGI map of Billmann et al., 2026), and **6,950,424 pairs** across 41 studies and 108 lines when
including the 36 bulk-only training lines (Table 1; full score breakdown in Section 2.3 and Table 3).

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
  <th align="right">Unresolved pairs</th>
</tr>
</thead>
<tbody>
<tr><td colspan="8"><b>A. Literature discovery and curation</b></td></tr>
<tr><td>Candidate records (Europe PMC 1,842; SynLethDB 360; BioGRID ORCS 114; SLKB 15; surveys/citations 41)</td><td align="right">2,263</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td>&nbsp;&nbsp;Excluded at title/abstract screening (746 flagged non-human/review/computational; 1,311 off-topic)</td><td align="right">−2,057</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td>Full-text and supplement curation</td><td align="right">206</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td>&nbsp;&nbsp;Excluded at full-text review (non-human 31; duplicate 22; computational/reanalysis 22; method-only 15; non-SL 14; review 6; low-throughput 3)</td><td align="right">−113</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td>&nbsp;&nbsp;Eligible studies without public per-line pair tables (e.g. Lin et al., 2025)</td><td align="right">−31</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td colspan="8"><b>B. Screen, label and cell-line selection (from collected screens to the SL benchmark)</b></td></tr>
<tr><td><b>All collected experimental screens</b> (after removing 180,055 overlapping HAP1 pairs in Billmann 2026)</td><td align="right"><b>62</b></td><td align="right"><b>612</b></td><td align="right"><b>135</b></td><td align="right"><b>8,101,917</b></td><td align="right"><b>123,124</b></td><td align="right"><b>7,918,300</b></td><td align="right"><b>60,493</b></td></tr>
<tr><td>&nbsp;&nbsp;Dropped: non-genetic conditions (25 drug/irradiation, 11 gain-of-function anchor, 6 line-group screens)</td><td align="right">−9</td><td align="right">−42</td><td align="right">−11</td><td align="right">−558,074</td><td align="right">−12,667</td><td align="right">−540,234</td><td align="right">−5,173</td></tr>
<tr><td>&nbsp;&nbsp;Dropped: unresolved pairs in genetic screens (conflicting constructs, ambiguous symbols, or WT lethality)</td><td align="right">0</td><td align="right">0</td><td align="right">0</td><td align="right">−55,320</td><td align="right">0</td><td align="right">0</td><td align="right">−55,320</td></tr>
<tr><td>&nbsp;&nbsp;Dropped: single-class genetic screens (0 SL pairs or 0 non-SL pairs; cannot be ranked)</td><td align="right">0</td><td align="right">−48</td><td align="right">−5</td><td align="right">−78,001</td><td align="right">−1</td><td align="right">−78,000</td><td align="right">0</td></tr>
<tr><td>&nbsp;&nbsp;Dropped: 6 cell lines with neither a single-cell nor a bulk basal profile (HEK293-A, CHL-1, KP-1N, MP38, OMM23, C092)</td><td align="right">−1</td><td align="right">−18</td><td align="right">−6</td><td align="right">−211,436</td><td align="right">−624</td><td align="right">−210,812</td><td align="right">0</td></tr>
<tr><td><b>Total entering the SL benchmark (single-cell + bulk training lines)</b></td><td align="right"><b>52</b></td><td align="right"><b>504</b></td><td align="right"><b>113</b></td><td align="right"><b>7,199,086</b></td><td align="right"><b>109,832</b></td><td align="right"><b>7,089,254</b></td><td align="right"><b>0</b></td></tr>
<tr><td>&nbsp;&nbsp;Core single-cell SL benchmark (40 train / 17 validation / 20 test lines)</td><td align="right">51</td><td align="right">466</td><td align="right">77</td><td align="right">7,043,592</td><td align="right">102,667</td><td align="right">6,940,925</td><td align="right">0</td></tr>
<tr><td>&nbsp;&nbsp;Bulk-only SL training lines (DepMap bulk RNA-seq only; training side only)</td><td align="right">10</td><td align="right">38</td><td align="right">36</td><td align="right">155,494</td><td align="right">7,165</td><td align="right">148,329</td><td align="right">0</td></tr>
<tr><td colspan="8"><b>C. Continuous GI / differential-fitness regression subset (within the SL benchmark)</b></td></tr>
<tr><td>Single-cell benchmark pairs with continuous GI / KO-vs-WT differential scores (all, incl. HAP1 qGI map)</td><td align="right">40</td><td align="right">443</td><td align="right">73</td><td align="right">6,795,286</td><td align="right">93,922</td><td align="right">6,701,364</td><td align="right">0</td></tr>
<tr><td>&nbsp;&nbsp;Excluding Billmann 2026 HAP1 qGI map (5,120,164 pairs in 1 line)</td><td align="right">39</td><td align="right">155</td><td align="right">73</td><td align="right">1,675,122</td><td align="right">27,840</td><td align="right">1,647,282</td><td align="right">0</td></tr>
<tr><td>All benchmark lines (77 single-cell + 36 bulk training) with continuous GI / differential scores</td><td align="right">41</td><td align="right">480</td><td align="right">108</td><td align="right">6,950,424</td><td align="right">100,969</td><td align="right">6,849,455</td><td align="right">0</td></tr>
<tr><td>&nbsp;&nbsp;Excluding Billmann 2026 HAP1 qGI map</td><td align="right">40</td><td align="right">192</td><td align="right">108</td><td align="right">1,830,260</td><td align="right">34,887</td><td align="right">1,795,373</td><td align="right">0</td></tr>
</tbody>
</table>

<p><sub><b>Table 1.</b> End-to-end data selection funnel from raw literature candidates to the SL ranking benchmark and
its continuous GI regression subset. Each pair count denotes tested gene-pair measurements (one gene pair in one screen
of one cell line) before model-specific gene-vocabulary filters. In Part B, study and line decrements count studies or
lines that become empty at that step (e.g. 9 of the 62 studies contain only non-genetic screens, and 1 study, Feng et
al., 2022, screens only HEK293-A). Ten studies appear in the bulk-only training lines, of which one (Neggers et al.,
2020) appears only there, giving 51 + 1 = 52 studies across all 113 benchmark lines. Part C counts only pairs with
biologically meaningful continuous GI or KO-versus-WT differential-fitness scores, excluding raw double-KO/mutant-arm
fitness scores, statistical-significance-only metrics (p/q/FDR), and binary-only screens (Section 2.3, Table 3).</sub></p>

## 1. Data sources

### 1.1 Genetic-interaction screens

We collected published pooled CRISPR screens, together with a small number of RNAi screens, that measure the fitness
effect of the joint loss of two genes in human cell lines. Candidate records (2,263 in total) were compiled from five
sources: systematic title and abstract searches in Europe PMC (1,842 records), SynLethDB (360), BioGRID ORCS (114),
SLKB (15), and published surveys or citation tracing including 2026 preprints and publications (41; records can be
retrieved by more than one source). Automated title/abstract screening flagged 746 non-human, review, or computational
papers and 1,311 off-topic records were filtered out, leaving 206 studies for full-text and supplementary-data review.

During full-text curation we excluded 113 studies that did not contribute new high-throughput human SL screens
(31 non-human organisms, 22 duplicate preprints or entries, 22 computational predictions or reanalyses, 15 method- or
library-only papers, 14 non-SL assays, 6 reviews, and 3 low-throughput assays). A further 31 eligible human studies
could not be ingested because their public supplements did not provide per-line pair score or hit tables (for example
Lin et al., 2025, covering eight screens). All labels in the benchmark come directly from experiments; no label comes
from computational prediction or text mining.

The 62 ingested studies (28 combinatorial and 34 anchor studies; Supplementary Table S1) use two experimental designs:

<dl>
<dt><b>Combinatorial screens</b> (175 screens)</dt>
<dd>A double-perturbation library (for example dual-guide Cas9, hybrid Cas9–Cas12a or multiplexed Cas12a) targets
designed gene pairs directly. The two genes of a pair have no order.</dd>
<dt><b>Anchor screens</b> (437 screens)</dt>
<dd>One gene (the anchor) is lost in an isogenic background, by knockout or by a mutation, or is inhibited by a drug.
A genome-wide or focused library then screens the partner genes against the parental line. The anchor is the first
gene of each pair. Of these screens, 298 are the query screens of the genome-scale genetic-interaction map of HAP1
cells by Billmann et al. (2026), which covers 222 query gene knockouts.</dd>
</dl>

We read the data from the supplementary tables of each publication, falling back to screen scores deposited in BioGRID
ORCS when a publication provided no supplementary table. Each source table or worksheet was curated with its own
explicit labelling rule (149 curated tables in total).

### 1.2 Reference data

- **Cell-line identity.** DepMap release 26Q1 (model identifier, patient identifier, lineage) and Cellosaurus for
  lines without a DepMap model.
- **Gene nomenclature.** The HGNC complete set, with approved, previous and alias symbols;
  and the gene names of the DepMap 26Q1 CRISPR gene-effect matrix.
- **Basal profiles.** Public single-cell RNA-seq profiles of the unperturbed parental lines, and DepMap 26Q1 bulk RNA-seq
  for lines without usable single-cell data. These profiles are the model input and are not described here.

## 2. Definition of screens, binary labels and continuous scores

### 2.1 Screens

We defined a *screen* as the set of gene pairs that one study tested in one cell line under one experimental setup
(one anchor, library, drug arm or condition). Each label belongs to exactly one screen. When a study reported several
time points or analyses of one line, we used one result for each line (the integrated analysis, where the study gave
one), so that each line counts once. For example, Hayward et al. (2026) reported several time points and pooled
analyses; we used the single integrated table for each of its two lines (MCF 10A and hTERT RPE-1).

### 2.2 Binary labels

For each screen we assigned one of three classes to each tested pair:

- **SL pair (positive, 1):** the pair meets the screen's SL criterion.
- **Non-SL pair (negative, 0):** the screen tested the pair and the criterion is not met. A negative label does not prove
  that the pair has no interaction.
- **Unresolved pair (excluded from training and evaluation):** the pair was tested, but its binary label could not be
  decided (for example, because of conflicting constructs, an ambiguous gene symbol, or single-gene lethality in
  wild-type cells). Across all 612 collected screens, 60,493 pairs are unresolved (55,320 in genetic screens). We retain
  them only in the raw curated archive for inspection and exclude all of them before training and evaluation (Table 1).

Pairs that a screen did not test are absent. For each table, the SL criterion comes from the first of these sources
that the study supports:

| Source of the SL criterion | Tables | Criterion |
|:--|--:|:--|
| Published hit list | 78 | The study's own list of SL hits. |
| Authors' thresholds | 57 | The study's score and FDR cut-offs, applied to its full results table. |
| Published benchmark cut | 2 | The cut-offs of a published benchmark on the same data (GEMINI score and log fold change). |
| Default rule | 12 | FDR < 0.05 in the direction of reduced fitness, where the study states no cut-off. |

<p><sub><b>Table 2.</b> Sources of the SL criterion over the 149 curated tables.</sub></p>

The sign of an SL effect depends on the comparison (for example, guide depletion in an anchor-loss clone versus the
parental line). We therefore took the sign convention of each table from the text of the study. When a study flagged a
gene as lethal on its own in wild-type cells, we left the non-hit pairs of that gene unresolved rather than labelling
them as negatives.

Three cases illustrate how curation worked:

- **Billmann et al. (2026).** We used the study's own classification of negative genetic interactions (|qGI| > 0.3 and
  FDR < 0.1) and kept the qGI score and its FDR.
- **Schoot Uiterkamp et al. (2026), TRIP13 anchor.** The supplementary workbook lists the tested genes and the 46 SL
  hits separately without a continuous score. The main text reverses the SL and synthetic-viable counts; we followed the
  workbook.
- **Maric et al. (2025), EXO1 anchor.** The study compares wild-type with EXO1-knockout cells, where a positive log fold
  change means depletion in the knockout. Because the day-6 table holds only selected genes, we used the complete day-16
  table and called a pair SL at a positive log fold change and a positive-tail FDR below 0.05.

### 2.3 Continuous interaction scores for SL regression

Alongside each binary SL call, we retained the primary continuous score reported by the study whenever available.
Because continuous scores across published screens have different biological meanings, we grouped all benchmark pairs
into four semantic categories (Table 3):

1. **Biologically meaningful GI and differential-fitness scores (eligible for continuous SL regression).** Scores that
   directly quantify either a **combinatorial genetic-interaction residual** beyond single-gene fitness expectations
   ($\epsilon_{AB} = F_{AB} - \mathbb{E}[F_A, F_B]$, e.g. GEMINI, dLFC, zdLFC, S-score, π/z-scored GI, GPS score,
   CombinatoryScore, norm\_gi) or **isogenic anchor differential fitness** in an anchor-deficient background versus wild
   type ($F_B(\text{anchor KO}) - F_B(\text{WT})$, e.g. qGI, PIScore, DrugZ normZ, dGARP, deltaPOC, casTLE Effect,
   differential RANKS, KO-vs-WT ΔLFC/fold-change, CCA, escore). Within the 77-line single-cell benchmark, this yields
   **6,795,286 pairs (96.5% of all benchmark pairs)** across 40 studies, 443 screens, and 73 lines — comprising
   **5,120,164 pairs** from the single-line HAP1 genome-scale qGI map (Billmann et al., 2026) and **1,675,122 pairs**
   (27,840 SL pairs; 1,647,282 non-SL pairs) across **39 other studies, 155 screens, and 73 lines**. Adding the 36
   bulk-only training lines brings the continuous GI regression set to **6,950,424 pairs** across 41 studies, 480
   screens, and 108 lines (**1,830,260 pairs** across 40 studies excluding Billmann 2026). By split in the 77
   single-cell lines, these pairs partition into **6,264,076 training** (1,143,912 excluding Billmann 2026; 39 lines),
   **135,900 validation** (16 lines), and **395,310 test** pairs (18 lines).
2. **Raw single-arm or double-KO fitness scores (not interaction-subtracted).** Six studies report continuous fitness in
   the double-knockout or mutant arm without subtracting single-gene or wild-type baselines (Nebenführ 2026 double-KO
   LFC, Knoll 2025 DMSO LFC, Ku 2020 plate-normalized cell-count Z, Baxter 2023 mutant-only Z, Liang 2020 KO beta, and
   the FOCAD-null anchor arm of Zhang 2026): **180,729 pairs** (7,833 SL pairs; 172,896 non-SL pairs). These reflect
   first-order essentiality plus interaction and are excluded from pure GI regression.
3. **Statistical significance only (p-value, q-value, or FDR).** Five studies report only significance values rather
   than effect-size magnitudes (Najm 2018 SynLet q-value, Thompson 2021 RRA/t FDR, Dhoonmoon 2020 RSA log p, Jung 2022
   signed log p, and Mengwasser 2019 signed log p): **27,449 pairs** in the 77 single-cell lines (**27,805 pairs** with
   bulk training lines).
4. **Binary hit list only or missing score.** Four studies lack a finite continuous score on all or part of their
   benchmark pairs — Schoot Uiterkamp 2026 (all 18,035 pairs), plus un-scored entries in Feng 2024 (16,160 pairs), Du
   2017 (5,932 pairs), and Vizeacoumar 2013 (1 pair): **40,128 pairs** total (46 SL pairs; 40,082 non-SL pairs).

Even within the 40 (or 41) GI and differential-fitness studies, scores originate from over 20 distinct statistical
estimators with different units, sign conventions, and replicate noise floors. Models using these continuous scores for
SL regression or evidence-weighted training therefore orient and standardize scores **within each screen** (for example
via within-screen robust z-scores or within-class percentiles) rather than pooling raw magnitudes across studies.

<table>
<thead>
<tr>
  <th>Continuous score category</th>
  <th align="right">Studies (77 sc / 113 all)</th>
  <th align="right">Screens (77 sc / 113 all)</th>
  <th align="right">Lines (77 sc / 113 all)</th>
  <th align="right">All pairs (77 sc)</th>
  <th align="right">SL pairs (77 sc)</th>
  <th align="right">Non-SL pairs (77 sc)</th>
  <th align="right">All pairs (113 all)</th>
</tr>
</thead>
<tbody>
<tr><td colspan="8"><b>Biologically meaningful GI / differential-fitness scores (continuous SL regression)</b></td></tr>
<tr><td>Combinatorial GI / epistasis scores (GEMINI, dLFC, zdLFC, S-score, π/Z, GPS, norm_gi, etc.)</td><td align="right">24 / 24</td><td align="right">114 / 150</td><td align="right">68 / 102</td><td align="right">1,286,629</td><td align="right">25,637</td><td align="right">1,260,992</td><td align="right">1,422,676</td></tr>
<tr><td>Anchor KO-vs-WT differential / qGI scores (excl. Billmann 2026)</td><td align="right">15 / 16</td><td align="right">41 / 42</td><td align="right">9 / 10</td><td align="right">388,493</td><td align="right">2,203</td><td align="right">386,290</td><td align="right">407,584</td></tr>
<tr><td>HAP1 genome-scale qGI map (Billmann et al., 2026; HAP1 only)</td><td align="right">1 / 1</td><td align="right">288 / 288</td><td align="right">1 / 1</td><td align="right">5,120,164</td><td align="right">66,082</td><td align="right">5,054,082</td><td align="right">5,120,164</td></tr>
<tr><td><b>Subtotal: continuous GI / differential-fitness (all)</b></td><td align="right"><b>40 / 41</b></td><td align="right"><b>443 / 480</b></td><td align="right"><b>73 / 108</b></td><td align="right"><b>6,795,286</b></td><td align="right"><b>93,922</b></td><td align="right"><b>6,701,364</b></td><td align="right"><b>6,950,424</b></td></tr>
<tr><td><b>Subtotal: continuous GI / differential-fitness (excl. Billmann 2026)</b></td><td align="right"><b>39 / 40</b></td><td align="right"><b>155 / 192</b></td><td align="right"><b>73 / 108</b></td><td align="right"><b>1,675,122</b></td><td align="right"><b>27,840</b></td><td align="right"><b>1,647,282</b></td><td align="right"><b>1,830,260</b></td></tr>
<tr><td colspan="8"><b>Other benchmark pairs (used in binary SL ranking, excluded from pure GI regression)</b></td></tr>
<tr><td>Raw double-KO or mutant-arm fitness (not interaction-subtracted)</td><td align="right">6 / 6</td><td align="right">7 / 7</td><td align="right">6 / 6</td><td align="right">180,729</td><td align="right">7,833</td><td align="right">172,896</td><td align="right">180,729</td></tr>
<tr><td>Statistical significance only (p-value, q-value, or FDR)</td><td align="right">5 / 5</td><td align="right">15 / 16</td><td align="right">10 / 11</td><td align="right">27,449</td><td align="right">866</td><td align="right">26,583</td><td align="right">27,805</td></tr>
<tr><td>Binary hit list only or missing continuous score</td><td align="right">4 / 4</td><td align="right">5 / 5</td><td align="right">3 / 3</td><td align="right">40,128</td><td align="right">46</td><td align="right">40,082</td><td align="right">40,128</td></tr>
<tr><td><b>Total SL benchmark</b></td><td align="right"><b>51 / 52</b></td><td align="right"><b>466 / 504</b></td><td align="right"><b>77 / 113</b></td><td align="right"><b>7,043,592</b></td><td align="right"><b>102,667</b></td><td align="right"><b>6,940,925</b></td><td align="right"><b>7,199,086</b></td></tr>
</tbody>
</table>

<p><sub><b>Table 3.</b> Semantic breakdown of continuous scores across the SL benchmark for the 77 single-cell lines
("77 sc") and all 113 benchmark lines including the 36 bulk-only training lines ("113 all"). Study and screen counts
across categories sum slightly above the total where a study has both a combinatorial GI arm and an anchor raw-fitness
arm (Zhang et al., 2026) or partially missing continuous scores (Du et al., 2017; Feng et al., 2024; Vizeacoumar et al.,
2013).</sub></p>

## 3. Harmonisation of identifiers

### 3.1 Cell lines

We mapped each line name of each study to a reviewed DepMap model identifier. For the 15 lines without a DepMap model
(for example hTERT RPE-1, HEK 293T and HeLa S3), we used the Cellosaurus identifier, or a project identifier where
Cellosaurus has no entry. We reviewed each mapping by hand; no line was matched by its name string alone. This step
joins the spelling variants of one line (for example RPE-1, RPE1 and hTERT-RPE1) and separates lines with similar names
(for example HEK 293 and HEK 293T).

### 3.2 Genes

We kept the original symbols of each study and mapped each symbol to the current HGNC symbol in this order: an
approved symbol, then a unique previous symbol, then a unique alias. Where the match was unique, we then used the
corresponding gene name of the DepMap 26Q1 gene-effect matrix. We kept symbols that did not resolve in the curated
archive, but they cannot enter models that require a known gene. We recovered gene symbols that spreadsheet software
had converted to dates. In one case the recovery produced two conflicting entries for the same pair (MARCH1 and MARCH2
in Maric et al., 2025); we left both pairs unresolved. Drug anchors kept the name of the drug.

## 4. Pair aggregation and removal of redundant measurements

**Self-pairs.** We removed pairs whose two genes mapped to the same gene.

**Pair order.** We placed the two genes of a combinatorial pair in alphabetical order, so that A–B and B–A form one
pair. In anchor screens the anchor stayed first.

**Constructs of one pair.** Many libraries test a pair with several guide combinations or constructs, and some
libraries contain two symbols for one gene. We merged all measurements of one pair within one screen into a single
pair entry. The merged pair is SL if any construct is SL, non-SL only if every construct is non-SL, and unresolved
otherwise. We kept the mean continuous score, the minimum FDR and the number of constructs. In the HAP1 map, this step
merged the two library symbols of 17 genes.

**Overlap between studies in HAP1.** The HAP1 map of Billmann et al. (2026) re-tests many pairs that other studies had
already screened in HAP1. A second label for these pairs would be correlated with the first. We therefore removed a
pair from the HAP1 map whenever another study had tested the same unordered pair in HAP1, regardless of that study's
label. This step removed **180,055 pairs** and retained **5,120,174 pairs**. In all other lines, screens from different
studies stay separate, even when they disagree.

After these steps, the collected archive held **8,101,917 tested pairs** (**123,124 SL**, **7,918,300 non-SL**, and
**60,493 unresolved**) across **612 screens** of **135 cell lines** (Table 1).

## 5. Selection of screens and cell lines

**Experimental condition.** The model reads the basal state of the unperturbed parental line. We therefore kept only
*genetic* screens: loss of function in the parental line without external treatment. We excluded screens under a drug
or irradiation (25 screens), screens with an activating (gain-of-function) anchor (11 screens), and hits reported for a
group of lines rather than an individual line (6 screens), removing 42 screens and 558,074 pairs in total (Table 4).

| Condition | Studies | Screens | With both classes | All pairs | SL pairs | Non-SL pairs | Unresolved pairs |
|:--|--:|--:|--:|--:|--:|--:|--:|
| **Genetic (kept)** | **53** | **570** | **522** | **7,543,843** | **110,457** | **7,378,066** | **55,320** |
| Drug or irradiation | 9 | 25 | 24 | 350,447 | 11,429 | 338,992 | 26 |
| Activating anchor | 5 | 11 | 11 | 95,949 | 1,208 | 89,594 | 5,147 |
| Hits reported for a group of lines | 1 | 6 | 6 | 111,678 | 30 | 111,648 | 0 |
| **Total collected** | **62** | **612** | **563** | **8,101,917** | **123,124** | **7,918,300** | **60,493** |

<p><sub><b>Table 4.</b> All 612 collected screens across 135 cell lines by experimental condition. "With both classes"
counts screens that hold at least one SL pair and one non-SL pair. Some studies contain screens under more than one
condition, so per-condition study counts sum above 62.</sub></p>

**Unresolved pairs and two-class requirement.** Within the 570 genetic screens, we dropped the **55,320 unresolved
pairs**, leaving 7,488,523 labelled pairs. Because within-screen ranking metrics require both classes, we then dropped
**48 single-class genetic screens** (78,001 pairs: 1 SL pair and 78,000 non-SL pairs; 5 lines had only single-class
screens), leaving **53 studies, 522 screens, 119 cell lines, and 7,410,522 labelled pairs** (110,456 SL pairs and
7,300,066 non-SL pairs).

**Basal expression profile.** A cell line enters the core single-cell benchmark only if it has a usable basal
single-cell RNA-seq profile. Across the 119 lines with rankable genetic screens:

- **77 cell lines** have usable basal single-cell profiles and form the **core single-cell SL benchmark** (51 studies,
  466 screens, 7,043,592 all pairs: 102,667 SL pairs and 6,940,925 non-SL pairs).
- **36 cell lines** have DepMap bulk RNA-seq profiles only (38 screens, 155,494 all pairs: 7,165 SL pairs and 148,329
  non-SL pairs) and are used on the **training side only**. This group includes three lines whose only public
  single-cell datasets were unusable:
  - **T84:** the authors removed it from the deposited single-cell matrix for low quality.
  - **SW837:** its only single-cell data are raw reads from a Cas9 cutting-control arm of a 21-line pool.
  - **PA-TU-8902:** its only single-cell profile comes from a sample mixed with HUVEC cells.
- **6 cell lines** have neither a usable single-cell profile nor a DepMap bulk RNA-seq profile in the split
  (**HEK293-A** [13 screens, 209,601 pairs from Feng et al., 2022], **CHL-1**, **KP-1N**, **MP38**, **OMM23**, and
  **C092**) and are excluded completely (18 screens, 211,436 all pairs: 624 SL pairs and 210,812 non-SL pairs).

## 6. Cell-line split

We split the cell lines — never the gene pairs — into training, validation and test sets, so that every validation and
test evaluation is on cell lines that the model has not seen during training or selection. We placed **17 validation**
and **20 test** single-cell lines by hand across tissue lineages, while keeping all remaining **40 single-cell SL
lines** on the training side (Table 5). Every cell line with genetic Perturb-seq data (23 of the 77 single-cell SL
lines) and every line derived from the same patient as a Perturb-seq line (3 further SL lines: eHAP, DLD-1 and HEK-293)
is placed on the training side; zero Perturb-seq lines or their patient siblings appear in validation or test. All lines
from the same patient stay on the same side, and unscreened lines sharing a patient with a held-out line are excluded
from all fitting stages.

Some lines have no measured DepMap gene effect. We report test results on two sets: **all 20 test lines**, and the **3
test lines without measured gene effect** (MeWo, MP41 and SK-MEL-5), for which no single-gene dependency data of the
line can inform stage one. Model training also uses the **36 bulk-only SL lines** (76 SL training lines in total: 40
single-cell and 36 bulk-only).

| Set | Lines | Without measured gene effect | Screens | All pairs | SL pairs | Share of single-cell SL pairs | Non-SL pairs |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Training (single-cell) | 40 | 5 | 403 | 6,441,106 | 90,988 | 88.6% | 6,350,118 |
| Validation (single-cell) | 17 | 5 | 25 | 178,248 | 5,203 | 5.1% | 173,045 |
| Test (single-cell) | 20 | 3 | 38 | 424,238 | 6,476 | 6.3% | 417,762 |
| **Core single-cell benchmark total** | **77** | **13** | **466** | **7,043,592** | **102,667** | **100.0%** | **6,940,925** |
| Training (bulk-only RNA-seq) | 36 | — | 38 | 155,494 | 7,165 | — | 148,329 |
| **Total benchmark (single-cell + bulk train)** | **113** | — | **504** | **7,199,086** | **109,832** | — | **7,089,254** |

<p><sub><b>Table 5.</b> The cell-line split of the SL benchmark (single-cell train/validation/test plus bulk-only
training lines). Validation and test always evaluate against the original binary SL labels.</sub></p>

## 7. Evaluation metrics

### 7.1 Unit of evaluation

A model gives a score to each labelled pair of a held-out cell line. We evaluated the ranking **within each screen**:
we compared the scores of one screen only with each other, never with the scores of another screen or another line.
Screens differ in their library, their number of tested pairs and their fraction of SL pairs. A ranking within the
screen therefore needs no calibration across screens. It also gives no reward to a model that only learns which screens
hold many SL pairs.

A screen entered the evaluation if it was a genetic screen of a validation or test line and held at least one SL pair
and one non-SL pair after the gene filters of the model. These filters require that the model knows both genes of a
combinatorial pair and the partner gene of an anchor pair. We did not score unresolved pairs. We evaluated every method
on the same set of pairs. Some published baselines cannot score some pairs; these pairs received the median score of
the scored held-out pairs. Thus no pair was dropped after the results were seen.

### 7.2 Metrics of one screen

Let a screen hold $n$ scored pairs, $P$ of them SL pairs and $N = n - P$ non-SL pairs, and let $\pi = P/n$ be its
fraction of SL pairs. We computed four metrics. Each metric handles tied scores explicitly, so that a constant score
gives the value of a random ranking.

**Normalized AUPRC.** The average precision (AP) is the step-wise area under the precision–recall curve, with tied
scores as one threshold. We rescaled AP so that a random ranking scores 0 and a perfect ranking scores 1:

$$
\mathrm{AUPRC}_{\mathrm{norm}} = \frac{\mathrm{AP} - \pi}{1 - \pi}.
$$

Without the rescaling, the AP of a random ranking equals the fraction of SL pairs, which ranges from below 1% to above
20% between screens.

**AUROC.** The probability that a random SL pair has a higher score than a random non-SL pair of the same screen (the
Mann–Whitney statistic), with ties counted as one half:

$$
\mathrm{AUROC} = \frac{1}{P\,N}\sum_{i \in \mathrm{SL}}\sum_{j \in \mathrm{non\text{-}SL}}\Big(\mathbb{1}[s_i > s_j] + \tfrac12\,\mathbb{1}[s_i = s_j]\Big).
$$

A random ranking scores 0.5.

**Recall in the top 10%.** The fraction of the SL pairs that the model ranks in the top $k = 0.1\,n$ places of the
screen. When $P > k$, the denominator is $k$, so that a perfect ranking scores 1 in every screen:

$$
\mathrm{Recall@10\%} = \frac{\sum_{i \in \mathrm{SL}} c_i}{\min(P,\,k)}.
$$

Here $c_i$ is the expected fraction of the block of tied scores of pair $i$ that falls in the top $k$ places (1 or 0
without ties), and a fractional last place counts in part. A random ranking scores 0.1 when $P \le k$.

**NDCG in the top 10%.** The discounted cumulative gain of the SL pairs over the top $k$ places, divided by that of a
perfect ranking:

$$
\mathrm{NDCG@10\%} = \frac{\sum_{i \in \mathrm{SL}} \bar d(r_i)}{\sum_{r=1}^{P} d(r)}, \qquad d(r) = \frac{w_r}{\log_2(r+1)},
$$

where $w_r$ is the part of place $r$ that lies in the top $k$ places (1 inside, 0 outside, a fraction for the last
place), and $\bar d(r_i)$ is the mean of $d$ over the places of the block of tied scores of pair $i$. Unlike recall,
NDCG also rewards the order of the SL pairs inside the top 10%.

The main summary is the **mean of the four metrics**. Each metric measures a different property: AUROC the whole
ranking, normalized AUPRC the precision over the ranking, and recall and NDCG in the top 10% the top of the ranking,
which is the part that an experimental follow-up would test.

### 7.3 Aggregation over screens, studies and lines

We averaged the metrics in three steps, so that no large screen and no study with many screens dominates a line, and
no line dominates a set:

1. **Study:** the mean of each metric over the screens of the study in the line.
2. **Line:** the mean over the studies that screened the line.
3. **Set:** the mean over the lines of the validation set (17 lines), of all 20 test lines, or of the 3 test lines
   without measured gene effect.

The mean of the four metrics for a line is the mean of its four line values. The value of a set is thus a mean over
cell lines. This matches the claim of the benchmark: performance in a cell line that the model has not seen.

### 7.4 Model selection, seeds and uncertainty

Model selection used validation lines only. In each training run, the validation normalized AUPRC chose the training
epoch. We compared model variants by the validation mean of the four metrics. We trained each reported model with three
random seeds, averaged the metrics of each line over the three runs, and then aggregated over lines as above. We scored
the test lines once with the selected models and used them for no choice. In particular, we did not use the 3 test
lines without measured gene effect to compare models, because three lines are too few for a stable difference. To
compare two models, we computed the difference of their values in each line and a 95% confidence interval of the mean
difference from 1,000 bootstrap resamples of the lines (a paired bootstrap over cell lines). Published baselines kept
the model-selection rule of their own publications.

## 8. Limitations

- **Negatives are not proven non-interactions.** A non-SL pair means only that the screen did not identify the pair
  as an SL hit at its threshold, and screens differ in power.
- **Labels conflict.** A pair can be SL in one screen and non-SL in another, even in the same line. We kept both
  labels.
- **Study and line are confounded.** 48 of the 77 single-cell lines have screens from one study only, so the library
  and the labelling rule change with the line.
- **Criteria and score scales differ between studies.** Binary labels follow each study's criterion where one exists
  (Table 2), and continuous scores come from heterogeneous estimators (Section 2.3), requiring within-screen
  standardization for continuous SL regression.

## Supplementary tables

<details>
<summary><b>Supplementary Table S1.</b> The 62 studies that contributed experimental screens. "Lines" counts the cell lines screened in the study before selection; "Score type / status" maps each study to Table 1 and Table 3.</summary>

| Study (first author) | Year | Design | Lines | SL criterion | Score type / status | Reference |
|:--|--:|:--|--:|:--|:--|:--|
| Chan | 2025 | combinatorial | 10 | published hit list | Combinatorial GI | [doi:10.1038/s41588-025-02222-1](https://doi.org/10.1038/s41588-025-02222-1) |
| Dede | 2020 | combinatorial | 3 | authors' thresholds | Combinatorial GI | [doi:10.1186/s13059-020-02173-2](https://doi.org/10.1186/s13059-020-02173-2) |
| Du | 2017 | combinatorial | 1 | published hit list | Combinatorial GI (partial) | [doi:10.1038/nmeth.4286](https://doi.org/10.1038/nmeth.4286) |
| Ebright | 2026 | combinatorial | 12 | authors' thresholds | Combinatorial GI | [doi:10.64898/2026.09.24.754062](https://doi.org/10.64898/2026.09.24.754062) |
| Esmaeili Anvar | 2024 | combinatorial | 4 | authors' thresholds | Combinatorial GI | [doi:10.1038/s41467-024-47795-3](https://doi.org/10.1038/s41467-024-47795-3) |
| Fielden | 2025 | combinatorial | 3 | authors' thresholds | Combinatorial GI | [doi:10.1038/s41586-025-08815-4](https://doi.org/10.1038/s41586-025-08815-4) |
| Flister (genome-wide library) | 2025 | combinatorial | 2 | published hit list | Combinatorial GI | [doi:10.1016/j.celrep.2025.116512](https://doi.org/10.1016/j.celrep.2025.116512) |
| Flister (hybrid library) | 2025 | combinatorial | 20 | published hit list | Combinatorial GI | [doi:10.1016/j.celrep.2025.116512](https://doi.org/10.1016/j.celrep.2025.116512) |
| Fong | 2024 | combinatorial | 7 | authors' thresholds | Combinatorial GI | [doi:10.1038/s41588-024-01971-9](https://doi.org/10.1038/s41588-024-01971-9) |
| Gonatopoulos-Pournatzis | 2020 | combinatorial | 2 | published hit list | Combinatorial GI | [doi:10.1038/s41587-020-0437-z](https://doi.org/10.1038/s41587-020-0437-z) |
| Han | 2017 | combinatorial | 1 | published hit list | Combinatorial GI | [doi:10.1038/nbt.3834](https://doi.org/10.1038/nbt.3834) |
| Harle | 2025 | combinatorial | 26 | published hit list | Combinatorial GI | [doi:10.1186/s13059-025-03737-w](https://doi.org/10.1186/s13059-025-03737-w) |
| Hayward | 2026 | combinatorial | 2 | authors' thresholds | Combinatorial GI | [doi:10.1038/s41587-026-03339-2](https://doi.org/10.1038/s41587-026-03339-2) |
| Horlbeck | 2018 | combinatorial | 2 | authors' thresholds | Combinatorial GI | [doi:10.1016/j.cell.2018.06.010](https://doi.org/10.1016/j.cell.2018.06.010) |
| Ito | 2021 | combinatorial | 11 | published benchmark cut | Combinatorial GI | [doi:10.1038/s41588-021-00967-z](https://doi.org/10.1038/s41588-021-00967-z) |
| Klingbeil | 2024 | combinatorial | 22 | published benchmark cut | Combinatorial GI | [doi:10.1158/2159-8290.CD-23-1529](https://doi.org/10.1158/2159-8290.CD-23-1529) |
| Knoll | 2025 | combinatorial | 2 | authors' thresholds | Raw fitness (double-KO LFC) | [doi:10.1158/0008-5472.can-25-1464](https://doi.org/10.1158/0008-5472.can-25-1464) |
| Najm | 2018 | combinatorial | 6 | FDR < 0.05 | Significance only (q-value) | [doi:10.1038/nbt.4048](https://doi.org/10.1038/nbt.4048) |
| Najm | 2023 | combinatorial | 7 | FDR < 0.05; authors' thresholds | Combinatorial GI | [doi:10.1038/s41467-023-36150-7](https://doi.org/10.1038/s41467-023-36150-7) |
| Nebenführ | 2026 | combinatorial | 1 | authors' thresholds | Raw fitness (double-KO LFC) | [doi:10.1016/j.celrep.2025.116850](https://doi.org/10.1016/j.celrep.2025.116850) |
| Parrish | 2021 | combinatorial | 2 | published hit list | Combinatorial GI | [doi:10.1016/j.celrep.2021.109597](https://doi.org/10.1016/j.celrep.2021.109597) |
| Rosenbluh | 2016 | combinatorial | 4 | authors' thresholds | Combinatorial GI | [doi:10.1016/j.cels.2016.09.001](https://doi.org/10.1016/j.cels.2016.09.001) |
| Shen | 2017 | combinatorial | 3 | published hit list | Combinatorial GI | [doi:10.1038/nmeth.4225](https://doi.org/10.1038/nmeth.4225) |
| Tang | 2022 | combinatorial | 1 | authors' thresholds | Combinatorial GI | [doi:10.1016/j.xpro.2022.101556](https://doi.org/10.1016/j.xpro.2022.101556) |
| Thompson | 2021 | combinatorial | 3 | published hit list | Significance only (FDR) | [doi:10.1038/s41467-021-21478-9](https://doi.org/10.1038/s41467-021-21478-9) |
| Wong | 2016 | combinatorial | 1 | authors' thresholds | Combinatorial GI | [doi:10.1073/pnas.1517883113](https://doi.org/10.1073/pnas.1517883113) |
| Zhao | 2018 | combinatorial | 2 | published hit list | Combinatorial GI | [doi:10.1016/j.molcel.2018.01.017](https://doi.org/10.1016/j.molcel.2018.01.017) |
| Adhikari | 2018 | anchor | 1 | authors' thresholds | Excluded (non-genetic) | [PMID 30194290](https://pubmed.ncbi.nlm.nih.gov/30194290/) |
| Alborzinia | 2023 | anchor | 2 | FDR < 0.05 | Anchor differential | [PMID 37435859](https://pubmed.ncbi.nlm.nih.gov/37435859/) |
| Amitzi | 2024 | anchor | 1 | authors' thresholds | Anchor differential (PIScore) | [doi:10.1093/g3journal/jkae052](https://doi.org/10.1093/g3journal/jkae052) |
| Aregger | 2020 | anchor | 1 | authors' thresholds | Anchor qGI | [doi:10.1038/s42255-020-0211-z](https://doi.org/10.1038/s42255-020-0211-z) |
| Baxter | 2023 | anchor | 1 | published hit list | Raw fitness (mutant-arm Z) | [PMID 37866880](https://pubmed.ncbi.nlm.nih.gov/37866880/) |
| Benslimane | 2021 | anchor | 1 | authors' thresholds | Anchor differential (GI score) | [PMID 33660365](https://pubmed.ncbi.nlm.nih.gov/33660365/) |
| Billmann | 2026 | anchor | 1 | published hit list | HAP1 qGI map | — |
| Chai | 2020 | anchor | 1 | published hit list | Anchor differential (casTLE) | [doi:10.1016/j.brainres.2019.146601](https://doi.org/10.1016/j.brainres.2019.146601) |
| Clements | 2020 | anchor | 1 | FDR < 0.05 | Excluded (non-genetic) | [PMID 33257658](https://pubmed.ncbi.nlm.nih.gov/33257658/) |
| Dhoonmoon | 2020 | anchor | 1 | authors' thresholds | Significance only (RSA log p) | [PMID 32542389](https://pubmed.ncbi.nlm.nih.gov/32542389/) |
| Drainas | 2020 | anchor | 1 | FDR < 0.05 | Anchor differential (KO/WT FC) | [PMID 32268084](https://pubmed.ncbi.nlm.nih.gov/32268084/) |
| Feng | 2022 | anchor | 1 | published hit list | Excluded (no basal profile) | [PMID 35559673](https://pubmed.ncbi.nlm.nih.gov/35559673/) |
| Feng | 2024 | anchor | 1 | authors' thresholds | Anchor differential (CCA, partial) | [doi:10.1101/2024.02.27.582393](https://doi.org/10.1101/2024.02.27.582393) |
| Hill | 2019 | anchor | 1 | authors' thresholds | Anchor differential (RANKS) | [PMID 31868589](https://pubmed.ncbi.nlm.nih.gov/31868589/) |
| Jung | 2022 | anchor | 1 | FDR < 0.05 | Significance only (signed log p) | [doi:10.1101/2022.05.26.493623](https://doi.org/10.1101/2022.05.26.493623) |
| Ku | 2020 | anchor, combinatorial | 1 | authors' thresholds | Raw fitness (plate Z) | [doi:10.1038/s41467-020-16078-y](https://doi.org/10.1038/s41467-020-16078-y) |
| Köferle | 2022 | anchor | 7 | authors' thresholds | Anchor differential (escore) | [doi:10.1016/j.celrep.2022.110636](https://doi.org/10.1016/j.celrep.2022.110636) |
| Liang | 2020 | anchor | 1 | published hit list | Raw fitness (KO beta) | [PMID 31551363](https://pubmed.ncbi.nlm.nih.gov/31551363/) |
| Liu | 2019 | anchor | 1 | authors' thresholds | Excluded (non-genetic) | [PMID 30862715](https://pubmed.ncbi.nlm.nih.gov/30862715/) |
| Maric | 2025 | anchor | 1 | FDR < 0.05 | Anchor differential (KO vs WT LFC) | [doi:10.1038/s41467-025-63349-7](https://doi.org/10.1038/s41467-025-63349-7) |
| Mengwasser | 2019 | anchor | 2 | authors' thresholds | Significance only (signed log p) | [doi:10.1016/j.molcel.2018.11.008](https://doi.org/10.1016/j.molcel.2018.11.008) |
| Neggers | 2020 | anchor | 1 | published hit list | Anchor differential (bulk train only) | [doi:10.1016/j.celrep.2020.108493](https://doi.org/10.1016/j.celrep.2020.108493) |
| Park | 2023 | anchor | 2 | published hit list | Excluded (non-genetic) | [PMID 37047518](https://pubmed.ncbi.nlm.nih.gov/37047518/) |
| — (see reference) | 2021 | anchor | 2 | authors' thresholds | Anchor differential (DrugZ normZ) | [PMID 34108663](https://pubmed.ncbi.nlm.nih.gov/34108663/) |
| — (see reference) | 2023 | anchor | 2 | authors' thresholds | Anchor differential (DrugZ normZ) | [doi:10.1093/nar/gkad756](https://doi.org/10.1093/nar/gkad756) |
| Schick | 2019 | anchor | 1 | published hit list | Anchor differential (deltaPOC) | [doi:10.1038/s41588-019-0477-9](https://doi.org/10.1038/s41588-019-0477-9) |
| Schoot Uiterkamp | 2026 | anchor | 1 | published hit list | Binary only (no score) | [doi:10.1038/s41467-026-79311-0](https://doi.org/10.1038/s41467-026-79311-0) |
| Segura-Bayona | 2026 | anchor | 2 | FDR < 0.05 | Anchor differential (KO vs WT LFC) | [doi:10.1038/s41594-026-01827-2](https://doi.org/10.1038/s41594-026-01827-2) |
| Tuano | 2023 | anchor | 2 | published hit list | Excluded (non-genetic) | [PMID 36991492](https://pubmed.ncbi.nlm.nih.gov/36991492/) |
| Vichas | 2021 | anchor | 1 | published hit list | Excluded (non-genetic) | [PMID 34373451](https://pubmed.ncbi.nlm.nih.gov/34373451/) |
| Vizeacoumar | 2013 | anchor | 1 | published hit list | Anchor differential (dGARP) | [doi:10.1038/msb.2013.54](https://doi.org/10.1038/msb.2013.54) |
| Wang | 2017 | anchor | 6 | published hit list | Excluded (non-genetic) | [doi:10.1016/j.cell.2017.01.013](https://doi.org/10.1016/j.cell.2017.01.013) |
| Zhang | 2023 | anchor | 1 | authors' thresholds | Excluded (non-genetic) | [doi:10.1101/2023.08.31.555634](https://doi.org/10.1101/2023.08.31.555634) |
| Zhang | 2026 | anchor, combinatorial | 5 | published hit list | Combinatorial GI; anchor raw fitness | [doi:10.1016/j.bbamcr.2025.120070](https://doi.org/10.1016/j.bbamcr.2025.120070) |
| Zimmermann | 2018 | anchor | 3 | published hit list | Excluded (non-genetic) | [doi:10.1038/s41586-018-0291-z](https://doi.org/10.1038/s41586-018-0291-z) |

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
