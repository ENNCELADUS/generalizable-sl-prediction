# Synthetic-lethality benchmark: data sources and preprocessing

## Overview

We built a benchmark of synthetic-lethal (SL) gene pairs measured by experiment in human cell lines. The task is
defined for a cell line that the model did not see in training. In that line, the model must rank the gene pairs that
one screen tested, so that the pairs that the screen identified as SL come first. The unit of the data is therefore one
gene pair, as one screen classified it in one cell line. A pair can have different labels in different screens and
different lines. We kept these differences and did not combine them into one label for each pair.

<table>
<thead><tr><th>Level</th><th align="right">Studies</th><th align="right">Screens</th><th align="right">Cell lines</th><th align="right">Screen–pair rows</th><th align="right">SL pairs (positives)</th><th align="right">Non-SL pairs (negatives)</th></tr></thead>
<tbody>
<tr><td>All collected screens</td><td align="right">62</td><td align="right">612</td><td align="right">135</td><td align="right">8,101,917</td><td align="right">—</td><td align="right">—</td></tr>
<tr><td>Benchmark (after selection)</td><td align="right">—</td><td align="right">466</td><td align="right">77</td><td align="right">7,043,592</td><td align="right">102,667</td><td align="right">6,940,925</td></tr>
</tbody>
</table>

<p><sub><b>Table 1.</b> Size of the data before and after the selection of screens and cell lines (Section 5). The
benchmark counts are before the gene filters of individual models. The first row includes unresolved pairs.</sub></p>

## 1. Data sources

### 1.1 Genetic-interaction screens

We collected published pooled CRISPR screens, and a small number of RNAi screens, that measure the fitness effect of
the joint loss of two genes in human cell lines. Candidate studies came from three sources: published surveys, searches
of titles and abstracts in Europe PMC, and the databases SynLethDB, SLKB and BioGRID ORCS. We examined the full text and
supplementary data of each candidate. We kept a study when its data gave a score or a hit classification for each
tested pair. All labels in the benchmark come from experiments; we used no labels from computational prediction or
text mining.

The screens are of two designs:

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

In total, 62 studies contributed data (28 combinatorial and 34 anchor studies; Supplementary Table S1). We read the
data from the supplementary tables of each publication. When a publication gave no table, we used the screen scores
deposited in BioGRID ORCS. We curated each source table or worksheet with its own labelling rule (149 tables in total).
One further study (Lin et al., 2025; eight screens) had a suitable design but contributed no data, because its public
supplement holds no score tables for individual lines.

### 1.2 Reference data

- **Cell-line identity.** DepMap release 26Q1 (model identifier, patient identifier, lineage) and Cellosaurus for
  lines without a DepMap model.
- **Gene nomenclature.** The HGNC complete set, with approved, previous and alias symbols;
  and the gene names of the DepMap 26Q1 CRISPR gene-effect matrix.
- **Basal profiles.** Public single-cell RNA-seq profiles of the unperturbed parental lines, and DepMap 26Q1 bulk RNA-seq
  for lines without single-cell data. These profiles are the model input and are not described here.

## 2. Definition of screens and labels

### 2.1 Screens

We defined a *screen* as the set of gene pairs that one study tested in one cell line under one experimental setup
(one anchor, library, drug arm or condition). Each label belongs to exactly one screen. Some studies reported several
time points or analyses of one line. For these, we used one result for each line (the integrated analysis, where the
study gave one), so that each line counts once. For example, Hayward et al. (2026) reported several time points and
pooled analyses; we used the one integrated table of each of its two lines (MCF 10A and hTERT RPE-1).

### 2.2 Labels

For each screen we assigned one of three labels to each tested pair:

- **SL pair (positive, 1):** the pair meets the screen's SL criterion.
- **Non-SL pair (negative, 0):** the screen tested the pair and the criterion is not met. A negative label does not prove
  that the pair has no interaction.
- **Unresolved pair:** the pair was tested, but its label could not be decided (for example, because of conflicting
  constructs or an ambiguous gene symbol). We kept these pairs for inspection and did not use them for training or
  evaluation.

Pairs that a screen did not test have no label. For each table, the SL criterion comes from the first of these sources
that the study supports:

| Source of the SL criterion | Tables | Criterion |
|:--|--:|:--|
| Published hit list | 78 | The study's own list of SL hits. |
| Authors' thresholds | 57 | The study's score and FDR cut-offs, applied to its full results table. |
| Published benchmark cut | 2 | The cut-offs of a published benchmark on the same data (GEMINI score and log fold change). |
| Default rule | 12 | FDR < 0.05 in the direction of reduced fitness, where the study states no cut-off. |

<p><sub><b>Table 2.</b> Sources of the SL criterion over the 149 curated tables.</sub></p>

The direction of an SL effect depends on the comparison, for example the depletion of a guide in the anchor-loss line
compared with the parental line. We therefore took the sign convention of each table from the text of the study. When a
study flagged a gene as lethal on its own, we did not label the pairs of that gene as negatives.

Three cases show how the curation worked:

- **Billmann et al. (2026).** We used the study's own classification of negative genetic interactions (|qGI| > 0.3 and
  FDR < 0.1) and kept the qGI score and its FDR.
- **Schoot Uiterkamp et al. (2026), TRIP13 anchor.** The supplementary workbook lists the tested genes and the 46 SL
  hits separately. We used this hit list without a score. The main text gives the numbers of SL and synthetic-viable
  genes in reverse; we followed the workbook.
- **Maric et al. (2025), EXO1 anchor.** The study compares wild-type with EXO1-knockout cells, and a positive log fold
  change means depletion in the knockout. The day-6 table holds only selected genes. We therefore used the complete
  day-16 table and called a pair SL at a positive log fold change and a positive-tail FDR below 0.05.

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
corresponding gene name of the DepMap 26Q1 gene-effect matrix. We kept the symbols that did not resolve, but they
cannot enter models that need a known gene. We recovered the gene symbols that spreadsheet software had converted to
dates. In one case the recovery gave two rows for one pair (MARCH1 and MARCH2 in Maric et al., 2025); we left both
rows unresolved. Drug anchors kept the name of the drug.

## 4. Pair aggregation and removal of redundant measurements

**Self-pairs.** We removed pairs whose two genes mapped to the same gene.

**Pair order.** We put the two genes of a combinatorial pair in alphabetical order, so that A–B and B–A are one pair.
In anchor screens the anchor stayed first.

**Constructs of one pair.** Many libraries test a pair with several guide combinations or constructs, and some
libraries hold two symbols of one gene. We merged all measurements of one pair within one screen into one row. The
merged pair is SL if any construct is SL, negative only if every construct is negative, and unresolved otherwise. We
kept the mean score, the minimum FDR and the number of constructs. In the HAP1 map, this step merged the two library
symbols of 17 genes.

**Overlap between studies in HAP1.** The HAP1 map of Billmann et al. (2026) tests again many pairs that other studies
had already screened in HAP1. A second label for these pairs would be correlated with the first. We therefore removed
a pair from the HAP1 map when another study had tested the same unordered pair in HAP1, whatever the label of that
study. This step removed 180,055 rows and kept 5,120,174. In all other lines, the screens of different studies stay
separate, even when they disagree.

After these steps, the collection held 8,101,917 labelled or unresolved pairs in 612 screens of 135 cell lines.

## 5. Selection of screens and cell lines

**Experimental condition.** The model reads the basal state of the unperturbed parental line. We therefore kept only
*genetic* screens: loss of function in the parental line, without other treatment. We excluded screens under a drug
or irradiation, screens with an activating (gain-of-function) anchor, and hits that a study reported for a group of
lines and not for one line.

| Condition | Screens | With both classes | SL pairs |
|:--|--:|--:|--:|
| **Genetic (kept)** | **570** | **522** | **110,457** |
| Drug or irradiation | 25 | 24 | 11,429 |
| Activating anchor | 11 | 11 | 1,208 |
| Hits reported for a group of lines | 6 | 6 | 30 |

<p><sub><b>Table 3.</b> Screens of all 135 lines by condition. "With both classes" counts the screens that hold at
least one SL pair and one non-SL pair.</sub></p>

**Classes.** A ranking metric needs both classes. We therefore kept only the screens with at least one SL pair and one
non-SL pair (522 of the 570 genetic screens).

**Basal profile.** We kept a cell line only if it had a basal expression profile. In total, 77 lines met all criteria.
We excluded three lines that had eligible screens but no usable profile:

- T84: the authors of its only single-cell data set removed it for low quality.
- SW837: its only data are raw reads from a Cas9 cutting-control arm of a 21-line pool.
- PA-TU-8902: its only profile comes from a sample mixed with HUVEC cells, and it adds one screen to a study of many
  lines.

## 6. Cell-line split

We split the cell lines, not the pairs, into training, validation and test sets, so that every evaluation is on lines
that the model has not seen. We placed 17 validation and 16 test lines by hand, across lineages. Before we added the
HAP1 map, training, validation and test held about 80%, 10% and 10% of the SL pairs. The HAP1 map is in a training
line, so the final shares are 91.9%, 4.6% and 3.5%. All lines from one patient are in the same set. We removed from
training the lines that have no screen and share a patient with a held-out line.

Some lines have no measured DepMap gene effect. We report the test results on two sets: all 16 test lines, and the 5
test lines without measured gene effect. For these 5 lines, no single-gene dependency data of the line can inform the
model.

| Set | Lines | Without measured gene effect | Screens | SL pairs | Share of SL pairs | Non-SL pairs |
|:--|--:|--:|--:|--:|--:|--:|
| Training | 44 | 3 | 404 | 94,359 | 91.9% | 6,446,011 |
| Validation | 17 | 5 | 30 | 4,736 | 4.6% | 191,533 |
| Test | 16 | 5 | 32 | 3,572 | 3.5% | 303,381 |

<p><sub><b>Table 4.</b> The cell-line split. Model training also uses 36 further SL lines that have only bulk
RNA-seq profiles.</sub></p>

Validation and test always use the original binary labels.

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
3. **Set:** the mean over the lines of the validation set, of all 16 test lines, or of the 5 test lines without
   measured gene effect.

The mean of the four metrics for a line is the mean of its four line values. The value of a set is thus a mean over
cell lines. This matches the claim of the benchmark: performance in a cell line that the model has not seen.

### 7.4 Model selection, seeds and uncertainty

Model selection used validation lines only. In each training run, the validation normalized AUPRC chose the training
epoch. We compared model variants by the validation mean of the four metrics. We trained each reported model with three
random seeds, averaged the metrics of each line over the three runs, and then aggregated over lines as above. We scored
the test lines once with the selected models and used them for no choice. In particular, we did not use the 5 test
lines without measured gene effect to compare models, because five lines are too few for a stable difference. To
compare two models, we computed the difference of their values in each line and a 95% confidence interval of the mean
difference from 1,000 bootstrap resamples of the lines (a paired bootstrap over cell lines). Published baselines kept
the model-selection rule of their own publications.

## 8. Limitations

- **Negatives are not proven non-interactions.** A non-SL pair means only that the screen did not identify the pair
  as an SL hit at its threshold, and screens differ in power.
- **Labels conflict.** A pair can be SL in one screen and negative in another, even in the same line. We kept both
  labels.
- **One line dominates training.** HAP1 holds 72% of the training SL pairs (67,835 of 94,359).
- **Study and line are confounded.** 48 of the 77 lines have screens from one study only, so the library and the
  labelling rule change with the line.
- **Criteria differ between studies.** Labels follow the criterion of each study where one exists (Table 2), so the
  strictness of an SL hit differs between studies.

## Supplementary tables

<details>
<summary><b>Supplementary Table S1.</b> The 62 studies that contributed data. "Lines" counts the cell lines screened in the study before selection.</summary>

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
<summary><b>Supplementary Table S2.</b> The 77 cell lines of the benchmark. "3 of 4" means that 3 of the line's 4 screens passed the selection. Counts are over the selected screens.</summary>

| Cell line | DepMap / Cellosaurus ID | Lineage | Set | Measured gene effect | Screens | SL pairs | Non-SL pairs | SL fraction (%) | Studies |
|:--|:--|:--|:--|:--|--:|--:|--:|--:|:--|
| HAP1 | ACH-002475 | Myeloid | training | yes | 310 of 330 | 67,835 | 5,213,398 | 1.28 | Amitzi 2024, Aregger 2020, Billmann 2026, Gonatopoulos-Pournatzis 2020, Schick 2019 |
| eHAP | — | Myeloid | training | no | 4 of 5 | 6,572 | 154,822 | 4.07 | Maric 2025, Nebenführ 2026, Segura-Bayona 2026 |
| hTERT-RPE1 | CVCL_4388 | Eye | training | no | 12 of 16 | 6,487 | 317,272 | 2.00 | Drainas 2020, Feng 2024, Fielden 2025, Gonatopoulos-Pournatzis 2020, Hayward 2026, Schoot Uiterkamp 2026, Thompson 2021, Zimmermann 2018, PMID 34108663 (2021), PMID 37702151 (2023) |
| K-562 | ACH-000551 | Myeloid | training | yes | 5 | 2,355 | 124,182 | 1.86 | Esmaeili Anvar 2024, Fielden 2025, Han 2017, Horlbeck 2018, Klingbeil 2024 |
| HPAF-II | ACH-000094 | Pancreas | training | yes | 3 | 1,963 | 10,966 | 15.18 | Ebright 2026, Harle 2025, Klingbeil 2024 |
| IPC-298 | ACH-000915 | Skin | training | yes | 2 | 1,559 | 13,391 | 10.43 | Ebright 2026, Ito 2021 |
| PANC-1 | ACH-000164 | Pancreas | training | yes | 2 | 918 | 14,494 | 5.96 | Ebright 2026, Flister 2025 |
| Panc 02.03 | ACH-000042 | Pancreas | test | yes | 1 | 844 | 9,452 | 8.20 | Ebright 2026 |
| HT-29 | ACH-000552 | Bowel | training | yes | 4 | 834 | 6,268 | 11.74 | Dede 2020, Flister 2025, Najm 2018, Rosenbluh 2016 |
| COLO 205 | ACH-001039 | Bowel | training | yes | 1 | 790 | 9,506 | 7.67 | Ebright 2026 |
| A549 | ACH-000681 | Lung | training | yes | 11 | 775 | 129,247 | 0.60 | Dede 2020, Esmaeili Anvar 2024, Flister 2025, Fong 2024, Harle 2025, Ito 2021, Klingbeil 2024, Najm 2018, Shen 2017, Zhang 2026, Zhao 2018 |
| HCT-15 | ACH-000997 | Bowel | validation | yes | 1 | 728 | 9,568 | 7.07 | Ebright 2026 |
| LU99 | ACH-000444 | Lung | training | yes | 1 of 2 | 445 | 7,201 | 5.82 | Knoll 2025 |
| PC-9 | ACH-000779 | Lung | validation | no | 1 of 7 | 87 | 943 | 8.45 | Köferle 2022, Parrish 2021, Vichas 2021 |
| SW 1573 | ACH-000677 | Lung | training | yes | 1 of 2 | 534 | 7,112 | 6.98 | Knoll 2025 |
| RKO | ACH-000943 | Bowel | test | yes | 2 | 557 | 5,852 | 8.69 | Flister 2025, Rosenbluh 2016 |
| PA-TU-8988T | ACH-000023 | Pancreas | validation | yes | 1 | 499 | 18,565 | 2.62 | Dhoonmoon 2020 |
| HCT 116 | ACH-000971 | Bowel | test | yes | 5 of 6 | 449 | 1,573 | 22.21 | Rosenbluh 2016, Vizeacoumar 2013 |
| SNU-410 | ACH-000517 | Pancreas | validation | yes | 1 | 488 | 9,808 | 4.74 | Ebright 2026 |
| DLD-1 | ACH-001061 | Bowel | validation | yes | 4 | 464 | 1,553 | 23.00 | Mengwasser 2019, Rosenbluh 2016 |
| MCF 10A | ACH-001357 | Breast | validation | no | 4 of 6 | 1,280 | 57,247 | 2.19 | Baxter 2023, Fong 2024, Hayward 2026, Ku 2020 |
| JURKAT | ACH-000995 | Lymphoid | test | yes | 2 | 417 | 77,617 | 0.53 | Horlbeck 2018, Jung 2022 |
| MEL-JUSO | ACH-000881 | Skin | training | yes | 4 | 370 | 9,623 | 3.70 | Esmaeili Anvar 2024, Ito 2021, Najm 2018 |
| MDA-MB-231 | ACH-000768 | Breast | test | yes | 5 | 344 | 159,701 | 0.21 | Flister 2025, Fong 2024, Klingbeil 2024, Zhang 2026 |
| A-375 | ACH-000219 | Skin | test | yes | 5 | 326 | 5,745 | 5.37 | Alborzinia 2023, Esmaeili Anvar 2024, Harle 2025, Najm 2018, Thompson 2021 |
| THP-1 | ACH-000146 | Myeloid | training | yes | 4 of 5 | 310 | 43,660 | 0.71 | Klingbeil 2024, Najm 2023, Wang 2017 |
| 22Rv1 | ACH-000956 | Prostate | training | yes | 1 | 274 | 951 | 22.37 | Tang 2022 |
| Reh | ACH-000960 | Lymphoid | training | yes | 3 | 265 | 41,309 | 0.64 | Najm 2023 |
| NCI-H1299 | ACH-000510 | Lung | validation | yes | 4 | 263 | 42,684 | 0.61 | Flister 2025, Harle 2025, Klingbeil 2024 |
| GI-1 | ACH-000756 | CNS/Brain | training | yes | 1 | 231 | 4,477 | 4.91 | Ito 2021 |
| HeLa | ACH-001086 | Cervix | validation | no | 3 of 6 | 143 | 4,784 | 2.90 | Clements 2020, Parrish 2021, Shen 2017, Zhao 2018, Zimmermann 2018 |
| NALM-6 | ACH-000938 | Lymphoid | training | yes | 2 of 7 | 181 | 36,806 | 0.49 | Benslimane 2021, Hill 2019 |
| RH-30 | ACH-000833 | Soft Tissue | training | yes | 1 | 179 | 2,223 | 7.45 | Klingbeil 2024 |
| MIA PaCa-2 | ACH-000601 | Pancreas | validation | yes | 3 of 11 | 167 | 24,379 | 0.68 | Flister 2025, Harle 2025, Köferle 2022, Zhang 2026 |
| LS 180 | ACH-000957 | Bowel | training | yes | 1 | 160 | 4,956 | 3.13 | Flister 2025 |
| A427 | ACH-000757 | Lung | validation | yes | 1 | 157 | 8,667 | 1.78 | Fong 2024 |
| SNU-1 | ACH-000932 | Esophagus/Stomach | training | yes | 1 | 155 | 4,961 | 3.03 | Flister 2025 |
| BxPC-3 | ACH-000535 | Pancreas | training | yes | 2 | 149 | 10,492 | 1.40 | Ebright 2026, Harle 2025 |
| Detroit 562 | ACH-000207 | Head and Neck | test | yes | 1 | 144 | 4,972 | 2.81 | Flister 2025 |
| AsPC-1 | ACH-000222 | Pancreas | training | yes | 2 | 135 | 2,564 | 5.00 | Harle 2025, Klingbeil 2024 |
| NCI-H209 | ACH-000290 | Lung | validation | yes | 1 | 116 | 2,245 | 4.91 | Klingbeil 2024 |
| MeWo | ACH-000987 | Skin | test | no | 3 | 106 | 5,865 | 1.78 | Harle 2025, Ito 2021, Thompson 2021 |
| NCI-H1048 | ACH-000866 | Lung | validation | yes | 1 | 99 | 2,259 | 4.20 | Klingbeil 2024 |
| HEK-293 | ACH-001085 | — | test | no | 1 | 94 | 6,098 | 1.52 | Du 2017 |
| NCI-H211 | ACH-000639 | Lung | training | yes | 1 | 90 | 2,287 | 3.79 | Klingbeil 2024 |
| RD | ACH-000169 | Soft Tissue | validation | yes | 1 | 87 | 2,314 | 3.62 | Klingbeil 2024 |
| MOLM-13 | ACH-000362 | Myeloid | test | yes | 1 | 80 | 2,308 | 3.35 | Klingbeil 2024 |
| Set-2 | ACH-000195 | Myeloid | training | yes | 1 | 78 | 2,306 | 3.27 | Klingbeil 2024 |
| OVCAR-8 | ACH-000696 | Ovary/Fallopian Tube | training | yes | 4 | 77 | 2,347 | 3.18 | Dede 2020, Najm 2018, Wong 2016 |
| MCF-7 | ACH-000019 | Breast | training | yes | 1 | 76 | 8,684 | 0.87 | Fong 2024 |
| PA-TU-8988S | ACH-000022 | Pancreas | validation | yes | 1 | 73 | 4,709 | 1.53 | Ito 2021 |
| LK-2 | ACH-000769 | Lung | training | yes | 2 | 61 | 5,402 | 1.12 | Flister 2025, Harle 2025 |
| 293T | CVCL_0063 | Kidney | test | no | 1 | 59 | 2,569 | 2.25 | Shen 2017 |
| PLC/PRF/5 | ACH-001318 | Liver | training | yes | 1 | 58 | 18,873 | 0.31 | Liang 2020 |
| T3M-4 | ACH-000085 | Pancreas | training | yes | 1 | 55 | 2,308 | 2.33 | Klingbeil 2024 |
| SK-MEL-2 | ACH-001190 | Skin | training | yes | 1 | 44 | 297 | 12.90 | Harle 2025 |
| SK-MES-1 | ACH-000665 | Lung | test | yes | 1 | 42 | 300 | 12.28 | Harle 2025 |
| Capan-1 | ACH-000354 | Pancreas | test | yes | 1 | 40 | 282 | 12.42 | Harle 2025 |
| KP-4 | ACH-000265 | Pancreas | training | yes | 1 | 39 | 315 | 11.02 | Harle 2025 |
| NCI-H1975 | ACH-000587 | Lung | training | yes | 1 | 39 | 316 | 10.99 | Harle 2025 |
| EBC-1 | ACH-000563 | Lung | training | yes | 1 | 36 | 313 | 10.32 | Harle 2025 |
| NCI-H1568 | ACH-000869 | Lung | training | yes | 1 | 36 | 327 | 9.92 | Harle 2025 |
| NCI-H2087 | ACH-000841 | Lung | training | yes | 1 | 34 | 5,082 | 0.66 | Flister 2025 |
| SK-MEL-28 | ACH-000615 | Skin | validation | no | 1 | 33 | 344 | 8.75 | Harle 2025 |
| CFPAC-1 | ACH-000138 | Pancreas | training | yes | 1 | 33 | 341 | 8.82 | Harle 2025 |
| CAL 27 | ACH-000832 | Head and Neck | training | yes | 2 | 33 | 116,890 | 0.03 | Fong 2024, Zhang 2026 |
| MP41 | ACH-002010 | Eye | test | no | 1 | 30 | 386 | 7.21 | Chan 2025 |
| A2058 | ACH-000788 | Skin | training | yes | 1 | 28 | 309 | 8.31 | Harle 2025 |
| COR-L23 | ACH-000662 | Lung | training | yes | 1 | 28 | 339 | 7.63 | Harle 2025 |
| SU.86.86 | ACH-000114 | Pancreas | training | yes | 1 | 28 | 320 | 8.05 | Harle 2025 |
| HeLa S3 | CVCL_0058 | Cervix | validation | no | 1 | 28 | 1,137 | 2.40 | Fielden 2025 |
| SK-MEL-5 | ACH-000730 | Skin | test | no | 1 | 27 | 349 | 7.18 | Harle 2025 |
| NCI-H23 | ACH-000900 | Lung | validation | yes | 1 | 24 | 327 | 6.84 | Harle 2025 |
| U-937 | ACH-000406 | Myeloid | test | yes | 1 | 13 | 20,312 | 0.06 | Chai 2020 |
| T24 | ACH-000018 | Bladder/Urinary Tract | training | yes | 1 | 6 | 108,659 | 0.01 | Zhang 2026 |
| HT-1080 | ACH-000054 | Soft Tissue | training | yes | 1 | 3 | 412 | 0.72 | Alborzinia 2023 |
| Hep 3B2.1-7 | ACH-000625 | Liver | training | no | 1 of 3 | 1 | 3 | 25.00 | Köferle 2022 |

</details>
