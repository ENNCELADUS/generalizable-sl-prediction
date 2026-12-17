# SL benchmark: source data and preprocessing

<p>
<b>Release</b>: <code>data/sl_studies/benchmark_v2/</code> on the H20, rebuilt 2026-12-12 (<a href="../04-sl-ranking-protocol.md#studies-5-to-25-in-the-registry">SL protocol §24</a>, registry study <code>sl-24</code>; the original <code>benchmark/</code> folder holds v1).<br>
<b>Builders</b>: <a href="../../src/data/builders/build_sl_study_benchmark.py"><code>build_sl_study_benchmark</code></a> (labels), <a href="../../src/data/builders/build_sl_split.py"><code>build_sl_split</code></a> (split).<br>
<b>Tracked inputs</b>: <a href="../../configs/benchmarks/sl_label_rules.csv"><code>sl_label_rules.csv</code></a>, <a href="../../configs/benchmarks/sl_study_tables.csv"><code>sl_study_tables.csv</code></a>, <a href="../../configs/benchmarks/sl_line_identities.csv"><code>sl_line_identities.csv</code></a>, <a href="../../configs/benchmarks/sl_split_placements.csv"><code>sl_split_placements.csv</code></a>.<br>
<b>Split</b>: <a href="../../configs/benchmarks/cell_line_sl_split.json"><code>cell_line_sl_split.json</code></a> (stage two only).<br>
<b>Manuscript text</b>: <a href="sl-benchmark-methods.md">sl-benchmark-methods.md</a> (the same method as a paper section, without paths or code).
</p>

> **Unit of the data.** One row records how one screen classified one gene pair in one cell line. A pair can have
> different labels in different screens. The benchmark keeps these differences, so that a model can rank the pairs of
> a screen in a held-out line from the basal profile of that line.

**Key figures.**

| Level | Studies | Screens | Cell lines | Rows | SL pairs (positives) | Non-SL pairs (negatives) |
|:--|--:|--:|--:|--:|--:|--:|
| Label file (`labels.parquet`) | 62 | 612 | 135 | 8,101,917 | — | — |
| Benchmark (genetic, two classes, basal profile, split) | 52 | 504 | 113 | 7,199,086 | 109,832 | 7,089,254 |

## 1. Overview

The benchmark has two levels. The **label file** keeps all the evidence that the readers extract: every screen, every
condition and every unresolved row. The **ranking task** selects from it the rows that a basal profile can explain:
genetic screens with both classes, on lines with a basal profile, on one side of the split.

```mermaid
flowchart LR
  A["Supplementary tables<br/>62 studies, 149 rules"] --> B["Study readers<br/>one per rule"]
  B --> C["Line and gene mapping<br/>ModelID, HGNC, DepMap 26Q1"]
  C --> D["Pair keys and construct merge<br/>one row per screen and pair"]
  D --> E["HAP1 overlap removal<br/>Billmann 2026"]
  E --> F["labels.parquet<br/>612 screens, 135 lines"]
  F --> G["Screen selection<br/>genetic, two classes"]
  G --> H["SL split<br/>76 / 17 / 20 lines"]
```

## 2. Source data

### 2.1 Screen studies

The sources are published CRISPR (and some RNAi) screens that test gene pairs in human cell lines. All labels come
from experiments; no label comes from a database prediction or from text mining.

<dl>
<dt>Combinatorial screen (175 screens)</dt>
<dd>A double-knockout library tests designed gene pairs directly, for example with a dual-guide library.
The two genes of a pair have no order.</dd>
<dt>Anchor screen (437 screens)</dt>
<dd>One gene is lost (by knockout, a mutation or a drug) and a genome-wide or focused library screens the partners.
The anchor is the first gene of the pair. 298 of these screens are the query screens of the HAP1 genome-scale genetic
interaction (GI) map of Billmann 2026 (222 query knockouts).</dd>
</dl>

62 studies have at least one rule with the status `ready`: 28 combinatorial and 34 anchor studies. One study is
pending: `Lin2025_modules` (eight screens) has no per-line score tables in its supplement (SL protocol §24). The
candidate catalogue, [`sl_studies.csv`](../../configs/benchmarks/sl_studies.csv), lists every study that was
examined, with its curation decision.

<details>
<summary><b>Table S1.</b> The 62 studies with ready rules (from <code>sl_label_rules.csv</code> and <code>sl_studies.csv</code>). "Lines" counts the line names in the rules, before identity mapping and before any filter.</summary>

| Study | Year | Design | Condition | Label rule | Rules | Lines |
|:--|--:|:--|:--|:--|--:|--:|
| [Chan2025](https://doi.org/10.1038/s41588-025-02222-1) | 2025 | combinatorial | genetic | published hit list | 1 | 10 |
| [Dede2020](https://doi.org/10.1186/s13059-020-02173-2) | 2020 | combinatorial | genetic | authors' cut | 1 | 3 |
| [Du2017](https://doi.org/10.1038/nmeth.4286) | 2017 | combinatorial | genetic | published hit list | 1 | 1 |
| [Ebright2026](https://doi.org/10.64898/2026.09.24.754062) | 2026 | combinatorial | genetic | authors' cut | 1 | 12 |
| [EsmaeiliAnvar2024](https://doi.org/10.1038/s41467-024-47795-3) | 2024 | combinatorial | genetic | authors' cut | 1 | 4 |
| [Fielden2025](https://doi.org/10.1038/s41586-025-08815-4) | 2025 | combinatorial | genetic | authors' cut | 2 | 3 |
| [Flister2025_genomewide](https://doi.org/10.1016/j.celrep.2025.116512) | 2025 | combinatorial | genetic | published hit list | 1 | 2 |
| [Flister2025_hybrid](https://doi.org/10.1016/j.celrep.2025.116512) | 2025 | combinatorial | genetic | published hit list | 1 | 20 |
| [Fong2024](https://doi.org/10.1038/s41588-024-01971-9) | 2024 | combinatorial | genetic | authors' cut | 1 | 7 |
| [GonatopoulosPournatzis2020](https://doi.org/10.1038/s41587-020-0437-z) | 2020 | combinatorial | genetic | published hit list | 1 | 2 |
| [Han2017](https://doi.org/10.1038/nbt.3834) | 2017 | combinatorial | genetic | published hit list | 1 | 1 |
| [Harle2025](https://doi.org/10.1186/s13059-025-03737-w) | 2025 | combinatorial | genetic | published hit list | 1 | 26 |
| [Hayward2026](https://doi.org/10.1038/s41587-026-03339-2) | 2026 | combinatorial | genetic | authors' cut | 1 | 2 |
| [Horlbeck2018](https://doi.org/10.1016/j.cell.2018.06.010) | 2018 | combinatorial | genetic | authors' cut | 1 | 2 |
| [Ito2021](https://doi.org/10.1038/s41588-021-00967-z) | 2021 | combinatorial | genetic | published benchmark rule | 1 | 11 |
| [Klingbeil2024](https://doi.org/10.1158/2159-8290.CD-23-1529) | 2024 | combinatorial | genetic | published benchmark rule | 1 | 22 |
| [Knoll2025](https://doi.org/10.1158/0008-5472.can-25-1464) | 2025 | combinatorial | genetic, treatment | authors' cut | 2 | 2 |
| [Najm2018](https://doi.org/10.1038/nbt.4048) | 2018 | combinatorial | genetic | FDR < 0.05 (project) | 2 | 6 |
| [Najm2023](https://doi.org/10.1038/s41467-023-36150-7) | 2023 | combinatorial | genetic | FDR < 0.05 (project); authors' cut | 3 | 7 |
| [Nebenfuehr2026](https://doi.org/10.1016/j.celrep.2025.116850) | 2026 | combinatorial | genetic, treatment | authors' cut | 2 | 1 |
| [Parrish2021](https://doi.org/10.1016/j.celrep.2021.109597) | 2021 | combinatorial | genetic | published hit list | 1 | 2 |
| [Rosenbluh2016](https://doi.org/10.1016/j.cels.2016.09.001) | 2016 | combinatorial | genetic | authors' cut | 1 | 4 |
| [Shen2017](https://doi.org/10.1038/nmeth.4225) | 2017 | combinatorial | genetic | published hit list | 1 | 3 |
| [Tang2022](https://doi.org/10.1016/j.xpro.2022.101556) | 2022 | combinatorial | genetic | authors' cut | 1 | 1 |
| [Thompson2021](https://doi.org/10.1038/s41467-021-21478-9) | 2021 | combinatorial | genetic | published hit list | 1 | 3 |
| [Wong2016](https://doi.org/10.1073/pnas.1517883113) | 2016 | combinatorial | genetic | authors' cut | 1 | 1 |
| [Zhang2026](https://doi.org/10.1016/j.bbamcr.2025.120070) | 2026 | anchor, combinatorial | genetic | published hit list | 2 | 5 |
| [Zhao2018](https://doi.org/10.1016/j.molcel.2018.01.017) | 2018 | combinatorial | genetic | published hit list | 1 | 2 |
| Adhikari2018 | 2018 | anchor | gain | authors' cut | 3 | 1 |
| Alborzinia2023 | 2023 | anchor | genetic | FDR < 0.05 (project) | 2 | 2 |
| [Amitzi2024](https://doi.org/10.1093/g3journal/jkae052) | 2024 | anchor | genetic | authors' cut | 1 | 1 |
| [Aregger2020](https://doi.org/10.1038/s42255-020-0211-z) | 2020 | anchor | genetic | authors' cut | 8 | 1 |
| Baxter2023 | 2023 | anchor | genetic | published hit list | 1 | 1 |
| Benslimane2021 | 2021 | anchor | genetic, treatment | authors' cut | 2 | 1 |
| Billmann2026 | 2026 | anchor | genetic | published hit list | 1 | 1 |
| [Chai2020](https://doi.org/10.1016/j.brainres.2019.146601) | 2020 | anchor | genetic | published hit list | 1 | 1 |
| Clements2020 | 2020 | anchor | treatment | FDR < 0.05 (project) | 2 | 1 |
| Dhoonmoon2020 | 2020 | anchor | genetic | authors' cut | 1 | 1 |
| Drainas2020 | 2020 | anchor | genetic | FDR < 0.05 (project) | 1 | 1 |
| Feng2022 | 2022 | anchor | genetic | published hit list | 13 | 1 |
| [Feng2024_2](https://doi.org/10.1101/2024.02.27.582393) | 2024 | anchor | genetic | authors' cut | 2 | 1 |
| Hill2019 | 2019 | anchor | genetic | authors' cut | 5 | 1 |
| [Jung2022](https://doi.org/10.1101/2022.05.26.493623) | 2022 | anchor | genetic | FDR < 0.05 (project) | 1 | 1 |
| [Koferle2022](https://doi.org/10.1016/j.celrep.2022.110636) | 2022 | anchor | genetic | authors' cut | 1 | 7 |
| [Ku2020](https://doi.org/10.1038/s41467-020-16078-y) | 2020 | anchor, combinatorial | gain, genetic | authors' cut | 3 | 1 |
| Liang2020 | 2020 | anchor | genetic | published hit list | 1 | 1 |
| Liu2019 | 2019 | anchor | treatment | authors' cut | 1 | 1 |
| [Maric2025](https://doi.org/10.1038/s41467-025-63349-7) | 2025 | anchor | genetic | FDR fallback | 1 | 1 |
| [Mengwasser2019](https://doi.org/10.1016/j.molcel.2018.11.008) | 2019 | anchor | genetic | authors' cut | 4 | 2 |
| [Neggers2020](https://doi.org/10.1016/j.celrep.2020.108493) | 2020 | anchor | genetic | published hit list | 1 | 1 |
| Park2023 | 2023 | anchor | treatment | published hit list | 2 | 2 |
| [Schick2019](https://doi.org/10.1038/s41588-019-0477-9) | 2019 | anchor | genetic | published hit list | 22 | 1 |
| [SchootUiterkamp2026](https://doi.org/10.1038/s41467-026-79311-0) | 2026 | anchor | genetic | published hit list | 1 | 1 |
| [SeguraBayona2026](https://doi.org/10.1038/s41594-026-01827-2) | 2026 | anchor | genetic | FDR < 0.05 (project) | 2 | 2 |
| Tuano2023 | 2023 | anchor | treatment | published hit list | 10 | 2 |
| van2021 | 2021 | anchor | genetic, treatment | authors' cut | 4 | 2 |
| [van2023_2](https://doi.org/10.1093/nar/gkad756) | 2023 | anchor | genetic | authors' cut | 3 | 2 |
| Vichas2021 | 2021 | anchor | gain | published hit list | 3 | 1 |
| [Vizeacoumar2013](https://doi.org/10.1038/msb.2013.54) | 2013 | anchor | gain, genetic | published hit list | 5 | 1 |
| [Wang2017_2](https://doi.org/10.1016/j.cell.2017.01.013) | 2017 | anchor | group | published hit list | 1 | 6 |
| [Zhang2023](https://doi.org/10.1101/2023.08.31.555634) | 2023 | anchor | gain | authors' cut | 2 | 1 |
| [Zimmermann2018](https://doi.org/10.1038/s41586-018-0291-z) | 2018 | anchor | treatment | published hit list | 3 | 3 |

</details>

### 2.2 Files and provenance

| File | Content |
|:--|:--|
| [`sl_study_tables.csv`](../../configs/benchmarks/sl_study_tables.csv) | One row for each supplementary file: URL, size in bytes, SHA-256, path on the H20 (`data/sl_screens/raw/<study>/`), and the sheets and headers found in it. |
| [`sl_label_rules.csv`](../../configs/benchmarks/sl_label_rules.csv) | One row for each rule (149 ready): the reader, file, sheet, header row, line and gene columns, score and FDR columns, the positive, negative and unlabelled rules, the source of the rule, and the expected row counts. |
| [`sl_line_identities.csv`](../../configs/benchmarks/sl_line_identities.csv) | The reviewed identity of each screened line that has no DepMap ModelID (15 lines; Cellosaurus ID, patient, lineage, spellings per study). |
| DepMap 26Q1 `Model.csv`, `CRISPRGeneEffect.csv` | Line identities (ModelID, PatientID, lineage) and the gene names of the GeneEffect matrix ([card](depmap-public-26q1.md)). |
| HGNC complete set (2026-07-22) | Approved, previous and alias symbols (`data/sl_dependency_v0/raw/horlbeck_2018/hgnc_complete_set_20260722.txt`). |

### 2.3 Basal profiles of the screened lines

A line enters the ranking task only if it has a basal profile. The single-cell profiles and their sources are in the
[single-cell extra lines card](single-cell-atlas-search.md) and the [final split card](cell-line-geneeffect-split.md).
For the conversion of bulk RNA to pseudo-cells, see the [gene-in-line card](gene-in-line-features.md#cell-embedding-cache-of-the-bulk-only-lines-bulk_tx1-2026-12-03).
The [Perturb-seq card](perturbseq.md) lists the benchmark lines that also have a genetic Perturb-seq screen.

## 3. Preprocessing of the labels

### 3.1 Readers

The builder runs one reader for each `ready` rule. A reader is a function in
[`src/data/builders/sl_study_readers/`](../../src/data/builders/sl_study_readers/) that reads the supplementary file
and returns rows in one fixed schema (`study_id`, `list_id`, `line`, `anchor_gene`, `anchor_genotype`, `gene_a`,
`gene_b`, `score`, `fdr`, `label`, `unlabelled_reason`). The builder stops if a reader returns other columns. A study
can have several rules, for example one for each sheet or each library.

### 3.2 Screen definition

A **screen** (`list_id`) is the set of pairs that one study tested in one line under one setup. The unit of a study's
rule (`list_unit`) sets the setup: the line alone, the line and an anchor, the line and a library, condition or drug
arm. Each label belongs to exactly one screen.

*Example.* Hayward 2026 reports several time points and pooled results. The reader takes the one integrated sheet of
each line (MCF10A, RPE-1), so each line counts once and the two lines stay separate.

### 3.3 Label assignment

Each rule gives the label by the first method that the study supports:

| Rule kind | Rules | Method |
|:--|--:|:--|
| Published hit list | 78 | The study's own list of SL hits. |
| Authors' cut | 57 | The study's own score and FDR thresholds, applied to its table. |
| Project rule | 11 | FDR < 0.05 in the SL direction of the score. |
| Published benchmark rule | 2 | The cut of a published benchmark on the same data (Kebabci 2026: GEMINI score and log fold change; Ito 2021, Klingbeil 2024). |
| FDR fallback | 1 | FDR < 0.05 on the only complete sheet (Maric 2025, see below). |

Each row gets one of three values:

<dl>
<dt><code>1</code>: SL pair (positive)</dt><dd>The pair meets the screen's rule.</dd>
<dt><code>0</code>: non-SL pair (negative)</dt><dd>The screen tested the pair and the rule gives a negative. A zero does not prove that no interaction exists.</dd>
<dt>missing: unresolved pair</dt><dd>The row stays for inspection (<code>unlabelled_reason</code>) and is not used to fit or to score. An untested pair gets no row.</dd>
</dl>

Where a study marks a gene as lethal alone, the reader leaves that gene's negatives unlabelled. The sign of the score
depends on the comparison, so each rule records its SL direction (`sl_direction`).

*Examples.*
- **Billmann 2026 (HAP1 GI map).** The label is the study's classification of a negative GI (|qGI| > 0.3 and FDR < 0.1). The row
  keeps the qGI score and its FDR.
- **Schoot Uiterkamp 2026 (TRIP13 anchor).** Sheet S1A gives the tested genes; sheet S1C lists 46 SL hits. The reader
  uses this hit list and leaves the score and FDR empty. The text of the paper reverses the SL and synthetic-viable
  counts, so the workbook sets the labels.
- **Maric 2025 (EXO1 anchor in eHAP).** The study compares wild type with EXO1 knockout, and a positive log fold
  change means depletion in the knockout. The day-6 sheet has only selected genes, so the reader uses the complete
  day-16 sheet: a positive log fold change and a positive-tail FDR below 0.05.

### 3.4 Cell-line mapping

Each study's line name maps to its reviewed DepMap ModelID, or to the project line ID in
[`sl_line_identities.csv`](../../configs/benchmarks/sl_line_identities.csv) (a Cellosaurus ID or `SL-<study>-<line>`)
when DepMap has no model. For example, RPE-1, RPE1 and hTERT-RPE1 all map to `CVCL_4388`. The builder never joins by
an unreviewed name, and it stops if a spelling has both a ModelID and a line ID. Spelling variants of one line thus
stay together, and the split reads these IDs.

### 3.5 Gene mapping

The builder keeps the original symbols (`screen_gene_a`, `screen_gene_b`) and maps each symbol in this order: the
approved HGNC symbol, then a unique previous symbol, then a unique alias. It then uses the matching DepMap 26Q1
GeneEffect name when the match is unique. A symbol that does not resolve stays in the label file as it is. The
manifest counts the renamed symbols (`renamed_symbols`). An anchor that is not a gene (`drug:<name>`) keeps its name.

*Example.* Excel converted some Maric symbols to dates. After the recovery, MARCH1 and MARCH2 each occur twice, so
the reader leaves both pairs unlabelled.

### 3.6 Pair keys and merge of constructs

1. Remove self-pairs (both genes the same after mapping).
2. Sort the two genes of a combinatorial pair alphabetically, so that A–B and B–A have one key. In an anchor screen,
   the anchor stays first.
3. Group the rows by screen and the two mapped genes (several guides, constructs or library symbols of one pair).
   The merged label is `1` if any construct is `1`, `0` only if every construct is `0`, and missing otherwise. For
   example, two constructs with `0` and missing stay unresolved. The row keeps the mean score, the minimum FDR, the
   original symbols (joined by `|`) and the construct count (`n_constructs`). In the Billmann map, two library
   symbols of one gene merge in this way (17 genes).

### 3.7 Removal of the HAP1 overlap

Billmann 2026 supplements the other HAP1 studies. The builder drops a Billmann row when another study tested the same
unordered pair in HAP1, even if that study's label is missing. This removes **180,055 rows** and keeps
**5,120,174**. The map thus adds pairs but no second label to a pair. Other studies keep their separate labels, also
when they disagree.

### 3.8 Output

| File | Content |
|:--|:--|
| `labels.parquet` | One row for each screen and pair (8,101,917 rows): `study_id`, `design`, `condition`, `list_id`, `line`, `model_id`, `anchor_gene`, `anchor_genotype`, `gene_a`, `gene_b`, `screen_gene_a`, `screen_gene_b`, `score`, `fdr`, `label`, `unlabelled_reason`, `n_constructs`. |
| `lists.csv` | One row for each screen: study, design, condition, line, ModelID, and the counts of SL, negative and unlabelled rows. |
| `manifest.json` | The input paths, the row total, the renamed symbols, the counts of each study, the dropped Billmann rows and the rules that are not ready. |

## 4. Selection of screens for the ranking task

### 4.1 Condition

The basal profile describes the unperturbed parental line. The task therefore keeps the **genetic** screens: loss of
function in the parental line. It drops screens under a drug or irradiation, screens with an activating anchor, and
hits that a study copied from a group of lines.

| Condition | Screens | With both classes | SL pairs |
|:--|--:|--:|--:|
| **Genetic (kept)** | **570** | **522** | **110,457** |
| Drug or irradiation | 25 | 24 | 11,429 |
| Activating anchor | 11 | 11 | 1,208 |
| Hits copied from a group of lines | 6 | 6 | 30 |

### 4.2 Classes and lines

A screen stays only if it has both SL and negative pairs (522 of the 570 genetic screens, counted before the split
and the gene filters). The ranking benchmark retains 113 lines with an expression profile and at least one
eligible screen. See [Table 1](sl-benchmark-methods.md) for the exclusions.

Examples of lines excluded from the single-cell data follow.

- **T84**: the authors removed it from the deposited single-cell matrix for low quality.
- **SW837**: only raw reads exist, as a Cas9 cutting control in a 21-line pool.
- **PA-TU-8902**: one basal profile exists (GSE160915, DMSO, mixed with HUVEC), but the line adds only one screen to a
  study with many lines.

### 4.3 Filters at run time

At run time, the code keeps the labelled rows on lines of the split. The
[scoring code](../../src/experiments/sl/benchmark_baselines.py) requires both genes of a combinatorial pair in the
scoring vocabulary, and the partner gene of an anchor pair. The main ranking metrics require both classes in a screen
after these filters. The counts in this card are before the model-specific gene filters.

## 5. Cell-line split

The SL split is fixed and independent of the stage-one split. The 17 validation and 20 test lines were placed by hand
([`sl_split_placements.csv`](../../configs/benchmarks/sl_split_placements.csv); rebuilt 2026-12-13): no Perturb-seq
line of [`perturbseq_sources.json`](../../configs/data/perturbseq_sources.json) and no line of its patient is held
out, and the test lines are lines with many SL pairs across lineages. The table below counts all 113 eligible lines. Every other line of the final split is a training line. All lines of one
patient are on one side; a held-out line's unscreened patient siblings are excluded (19 lines). The builder fails if a
held-out line is a Perturb-seq line or of its patient, or if one patient has lines on two sides.

Each line is in one of two groups: **with GeneEffect** (stage one can read its measured DepMap GeneEffect) or
**without GeneEffect**. The results are reported on two test sets: all 20 test lines, and the 3 test lines without
GeneEffect (MeWo, MP41, SK-MEL-5).

| Side | Lines | Screens | SL pairs | Share of SL pairs | Non-SL pairs |
|:--|--:|--:|--:|--:|--:|
| Training | 76 | 441 | 98,153 | 89.4% | 6,498,447 |
| Validation | 17 | 25 | 5,203 | 4.7% | 173,045 |
| Test | 20 | 38 | 6,476 | 5.9% | 417,762 |

The split of 2026-12-13 moved the Perturb-seq lines (for example HCT 116, RKO, JURKAT, A-375, U-937, 293T, NCI-H1299,
MIA PaCa-2, HCT-15) to training. Do not compare validation or test scores across this rebuild.

<details>
<summary><b>Table S2.</b> The 77 lines with single-cell measurements. "3 of 4" means that the benchmark keeps 3 of the line's 4 screens. Counts are over the kept screens. Every line has a prepared basal profile.</summary>

| Line | ID | Lineage | Side | GeneEffect | Screens (kept) | SL pairs | Non-SL pairs | SL fraction (%) | Studies |
|:--|:--|:--|:--|:--|--:|--:|--:|--:|:--|
| HAP1 | `ACH-002475` | Myeloid | train | yes | 310 of 330 | 67,835 | 5,213,398 | 1.28 | Amitzi2024, Aregger2020, Billmann2026, GonatopoulosPournatzis2020, Schick2019 |
| eHAP | `SL-Nebenfuehr2026-eHAP` | Myeloid | train | no | 4 of 5 | 6,572 | 154,822 | 4.07 | Maric2025, Nebenfuehr2026, SeguraBayona2026 |
| hTERT-RPE1 | `CVCL_4388` | Eye | train | no | 12 of 16 | 6,487 | 317,272 | 2.00 | Drainas2020, Feng2024_2, Fielden2025, GonatopoulosPournatzis2020, Hayward2026, SchootUiterkamp2026, Thompson2021, Zimmermann2018, van2021, van2023_2 |
| K-562 | `ACH-000551` | Myeloid | train | yes | 5 | 2,355 | 124,182 | 1.86 | EsmaeiliAnvar2024, Fielden2025, Han2017, Horlbeck2018, Klingbeil2024 |
| HPAF-II | `ACH-000094` | Pancreas | test | yes | 3 | 1,963 | 10,966 | 15.18 | Ebright2026, Harle2025, Klingbeil2024 |
| IPC-298 | `ACH-000915` | Skin | val | yes | 2 | 1,559 | 13,391 | 10.43 | Ebright2026, Ito2021 |
| PANC-1 | `ACH-000164` | Pancreas | train | yes | 2 | 918 | 14,494 | 5.96 | Ebright2026, Flister2025_hybrid |
| Panc 02.03 | `ACH-000042` | Pancreas | test | yes | 1 | 844 | 9,452 | 8.20 | Ebright2026 |
| HT-29 | `ACH-000552` | Bowel | train | yes | 4 | 834 | 6,268 | 11.74 | Dede2020, Flister2025_hybrid, Najm2018, Rosenbluh2016 |
| COLO 205 | `ACH-001039` | Bowel | test | yes | 1 | 790 | 9,506 | 7.67 | Ebright2026 |
| A549 | `ACH-000681` | Lung | train | yes | 11 | 775 | 129,247 | 0.60 | Dede2020, EsmaeiliAnvar2024, Flister2025_hybrid, Fong2024, Harle2025, Ito2021, Klingbeil2024, Najm2018, Shen2017, Zhang2026, Zhao2018 |
| HCT-15 | `ACH-000997` | Bowel | train | yes | 1 | 728 | 9,568 | 7.07 | Ebright2026 |
| LU99 | `ACH-000444` | Lung | test | yes | 1 of 2 | 445 | 7,201 | 5.82 | Knoll2025 |
| PC-9 | `ACH-000779` | Lung | val | no | 1 of 7 | 87 | 943 | 8.45 | Koferle2022, Parrish2021, Vichas2021 |
| SW 1573 | `ACH-000677` | Lung | train | yes | 1 of 2 | 534 | 7,112 | 6.98 | Knoll2025 |
| RKO | `ACH-000943` | Bowel | train | yes | 2 | 557 | 5,852 | 8.69 | Flister2025_hybrid, Rosenbluh2016 |
| PA-TU-8988T | `ACH-000023` | Pancreas | val | yes | 1 | 499 | 18,565 | 2.62 | Dhoonmoon2020 |
| HCT 116 | `ACH-000971` | Bowel | train | yes | 5 of 6 | 449 | 1,573 | 22.21 | Rosenbluh2016, Vizeacoumar2013 |
| SNU-410 | `ACH-000517` | Pancreas | val | yes | 1 | 488 | 9,808 | 4.74 | Ebright2026 |
| DLD-1 | `ACH-001061` | Bowel | train | yes | 4 | 464 | 1,553 | 23.00 | Mengwasser2019, Rosenbluh2016 |
| MCF 10A | `ACH-001357` | Breast | val | no | 4 of 6 | 1,280 | 57,247 | 2.19 | Baxter2023, Fong2024, Hayward2026, Ku2020 |
| JURKAT | `ACH-000995` | Lymphoid | train | yes | 2 | 417 | 77,617 | 0.53 | Horlbeck2018, Jung2022 |
| MEL-JUSO | `ACH-000881` | Skin | test | yes | 4 | 370 | 9,623 | 3.70 | EsmaeiliAnvar2024, Ito2021, Najm2018 |
| MDA-MB-231 | `ACH-000768` | Breast | test | yes | 5 | 344 | 159,701 | 0.21 | Flister2025_genomewide, Flister2025_hybrid, Fong2024, Klingbeil2024, Zhang2026 |
| A-375 | `ACH-000219` | Skin | train | yes | 5 | 326 | 5,745 | 5.37 | Alborzinia2023, EsmaeiliAnvar2024, Harle2025, Najm2018, Thompson2021 |
| THP-1 | `ACH-000146` | Myeloid | train | yes | 4 of 5 | 310 | 43,660 | 0.71 | Klingbeil2024, Najm2023, Wang2017_2 |
| 22Rv1 | `ACH-000956` | Prostate | test | yes | 1 | 274 | 951 | 22.37 | Tang2022 |
| Reh | `ACH-000960` | Lymphoid | test | yes | 3 | 265 | 41,309 | 0.64 | Najm2023 |
| NCI-H1299 | `ACH-000510` | Lung | train | yes | 4 | 263 | 42,684 | 0.61 | Flister2025_genomewide, Flister2025_hybrid, Harle2025, Klingbeil2024 |
| GI-1 | `ACH-000756` | CNS/Brain | test | yes | 1 | 231 | 4,477 | 4.91 | Ito2021 |
| HeLa | `ACH-001086` | Cervix | val | no | 3 of 6 | 143 | 4,784 | 2.90 | Clements2020, Parrish2021, Shen2017, Zhao2018, Zimmermann2018 |
| NALM-6 | `ACH-000938` | Lymphoid | val | yes | 2 of 7 | 181 | 36,806 | 0.49 | Benslimane2021, Hill2019 |
| RH-30 | `ACH-000833` | Soft Tissue | test | yes | 1 | 179 | 2,223 | 7.45 | Klingbeil2024 |
| MIA PaCa-2 | `ACH-000601` | Pancreas | train | yes | 3 of 11 | 167 | 24,379 | 0.68 | Flister2025_hybrid, Harle2025, Koferle2022, Zhang2026 |
| LS 180 | `ACH-000957` | Bowel | val | yes | 1 | 160 | 4,956 | 3.13 | Flister2025_hybrid |
| A427 | `ACH-000757` | Lung | val | yes | 1 | 157 | 8,667 | 1.78 | Fong2024 |
| SNU-1 | `ACH-000932` | Esophagus/Stomach | test | yes | 1 | 155 | 4,961 | 3.03 | Flister2025_hybrid |
| BxPC-3 | `ACH-000535` | Pancreas | train | yes | 2 | 149 | 10,492 | 1.40 | Ebright2026, Harle2025 |
| Detroit 562 | `ACH-000207` | Head and Neck | test | yes | 1 | 144 | 4,972 | 2.81 | Flister2025_hybrid |
| AsPC-1 | `ACH-000222` | Pancreas | val | yes | 2 | 135 | 2,564 | 5.00 | Harle2025, Klingbeil2024 |
| NCI-H209 | `ACH-000290` | Lung | val | yes | 1 | 116 | 2,245 | 4.91 | Klingbeil2024 |
| MeWo | `ACH-000987` | Skin | test | no | 3 | 106 | 5,865 | 1.78 | Harle2025, Ito2021, Thompson2021 |
| NCI-H1048 | `ACH-000866` | Lung | val | yes | 1 | 99 | 2,259 | 4.20 | Klingbeil2024 |
| HEK-293 | `ACH-001085` | — | train | no | 1 | 94 | 6,098 | 1.52 | Du2017 |
| NCI-H211 | `ACH-000639` | Lung | train | yes | 1 | 90 | 2,287 | 3.79 | Klingbeil2024 |
| RD | `ACH-000169` | Soft Tissue | val | yes | 1 | 87 | 2,314 | 3.62 | Klingbeil2024 |
| MOLM-13 | `ACH-000362` | Myeloid | test | yes | 1 | 80 | 2,308 | 3.35 | Klingbeil2024 |
| Set-2 | `ACH-000195` | Myeloid | val | yes | 1 | 78 | 2,306 | 3.27 | Klingbeil2024 |
| OVCAR-8 | `ACH-000696` | Ovary/Fallopian Tube | test | yes | 4 | 77 | 2,347 | 3.18 | Dede2020, Najm2018, Wong2016 |
| MCF-7 | `ACH-000019` | Breast | train | yes | 1 | 76 | 8,684 | 0.87 | Fong2024 |
| PA-TU-8988S | `ACH-000022` | Pancreas | val | yes | 1 | 73 | 4,709 | 1.53 | Ito2021 |
| LK-2 | `ACH-000769` | Lung | test | yes | 2 | 61 | 5,402 | 1.12 | Flister2025_hybrid, Harle2025 |
| 293T | `CVCL_0063` | Kidney | train | no | 1 | 59 | 2,569 | 2.25 | Shen2017 |
| PLC/PRF/5 | `ACH-001318` | Liver | test | yes | 1 | 58 | 18,873 | 0.31 | Liang2020 |
| T3M-4 | `ACH-000085` | Pancreas | train | yes | 1 | 55 | 2,308 | 2.33 | Klingbeil2024 |
| SK-MEL-2 | `ACH-001190` | Skin | train | yes | 1 | 44 | 297 | 12.90 | Harle2025 |
| SK-MES-1 | `ACH-000665` | Lung | train | yes | 1 | 42 | 300 | 12.28 | Harle2025 |
| Capan-1 | `ACH-000354` | Pancreas | train | yes | 1 | 40 | 282 | 12.42 | Harle2025 |
| KP-4 | `ACH-000265` | Pancreas | train | yes | 1 | 39 | 315 | 11.02 | Harle2025 |
| NCI-H1975 | `ACH-000587` | Lung | train | yes | 1 | 39 | 316 | 10.99 | Harle2025 |
| EBC-1 | `ACH-000563` | Lung | train | yes | 1 | 36 | 313 | 10.32 | Harle2025 |
| NCI-H1568 | `ACH-000869` | Lung | train | yes | 1 | 36 | 327 | 9.92 | Harle2025 |
| NCI-H2087 | `ACH-000841` | Lung | train | yes | 1 | 34 | 5,082 | 0.66 | Flister2025_hybrid |
| SK-MEL-28 | `ACH-000615` | Skin | val | no | 1 | 33 | 344 | 8.75 | Harle2025 |
| CFPAC-1 | `ACH-000138` | Pancreas | train | yes | 1 | 33 | 341 | 8.82 | Harle2025 |
| CAL 27 | `ACH-000832` | Head and Neck | test | yes | 2 | 33 | 116,890 | 0.03 | Fong2024, Zhang2026 |
| MP41 | `ACH-002010` | Eye | test | no | 1 | 30 | 386 | 7.21 | Chan2025 |
| A2058 | `ACH-000788` | Skin | train | yes | 1 | 28 | 309 | 8.31 | Harle2025 |
| COR-L23 | `ACH-000662` | Lung | train | yes | 1 | 28 | 339 | 7.63 | Harle2025 |
| SU.86.86 | `ACH-000114` | Pancreas | train | yes | 1 | 28 | 320 | 8.05 | Harle2025 |
| HeLa S3 | `CVCL_0058` | Cervix | val | no | 1 | 28 | 1,137 | 2.40 | Fielden2025 |
| SK-MEL-5 | `ACH-000730` | Skin | test | no | 1 | 27 | 349 | 7.18 | Harle2025 |
| NCI-H23 | `ACH-000900` | Lung | train | yes | 1 | 24 | 327 | 6.84 | Harle2025 |
| U-937 | `ACH-000406` | Myeloid | train | yes | 1 | 13 | 20,312 | 0.06 | Chai2020 |
| T24 | `ACH-000018` | Bladder/Urinary Tract | train | yes | 1 | 6 | 108,659 | 0.01 | Zhang2026 |
| HT-1080 | `ACH-000054` | Soft Tissue | train | yes | 1 | 3 | 412 | 0.72 | Alborzinia2023 |
| Hep 3B2.1-7 | `ACH-000625` | Liver | train | no | 1 of 3 | 1 | 3 | 25.00 | Koferle2022 |
</details>

## 6. Use of the labels

Validation and test use the original binary labels (`label`). Stack-Large LoRA uses CM-MIS to compare
positive and negative rows within each training screen. The loss gives less weight to uncertain negatives.
A missing score has evidence weight 1 ([SL protocol §26](../04-sl-ranking-protocol.md#26-default-model-2026-12-15)).
Validation selects the model, and test is scored once (SL protocol §3; metrics and results on the
[model status page](../../model-status.html)). The metric rules (per screen, then study, line and set) are in
[the methods text, Section 6](sl-benchmark-methods.md#6-evaluation-metrics).

Table II uses the same model rows and training split. Its [pooled diagnostic](sl-benchmark-methods.md#65-pooled-diagnostic-on-held-out-lines) includes single-class genetic screens. Its counts can differ from Table I and from the label file before gene mapping.

*Worked example.* Hayward's MCF10A screen adds 26,611 validation pairs. A negative integrated interaction z-score and
a negative-tail FDR below 0.10 give 974 SL pairs; the other 25,637 pairs are non-SL pairs.

## 7. Known limitations

- **Negatives are not proven.** A `0` means that the screen tested the pair and did not identify it as an SL hit.
- **Labels conflict between screens.** A pair can be SL in one screen and negative in another, also in the same line.
  Both rows stay; the model handles the conflict.
- **Pending study.** Lin 2025 contributes no rows until per-line score tables are available.
- **Lab and line are confounded.** 48 of the 77 lines have screens from one study only, so a study's rule and
  library vary with the line.

## 8. Reproduction

Run on the H20 from the repo root. The output folder of the label build must not exist.

```bash
uv run python -m src.data.builders.build_sl_study_benchmark \
    --rules configs/benchmarks/sl_label_rules.csv \
    --raw data \
    --gene-effect data/sl_dependency_v0/raw/depmap/CRISPRGeneEffect.csv \
    --hgnc data/sl_dependency_v0/raw/horlbeck_2018/hgnc_complete_set_20260722.txt \
    --out data/sl_studies/benchmark_v2

uv run python -m src.data.builders.build_sl_split \
    --final configs/benchmarks/cell_line_geneeffect_split.json \
    --lists data/sl_studies/benchmark_v2/lists.csv \
    --model data/sl_dependency_v0/raw/depmap/Model.csv \
    --placements configs/benchmarks/sl_split_placements.csv \
    --perturbseq configs/data/perturbseq_sources.json \
    --out configs/benchmarks/cell_line_sl_split.json
```
