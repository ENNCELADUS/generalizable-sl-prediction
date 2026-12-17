# Perturb-seq collection

**Authority:** `configs/data/perturbseq_sources.json` (every dataset, its deposit files, URLs, published MD5s and line IDs).
**Builder:** `src/data/builders/build_perturbseq.py` with one reader for each deposit form in
`src/data/builders/perturbseq_readers.py`. **Output (H20 only):** `data/perturbseq/v1/`. Commands: `hpc/README.md`
("Perturb-seq collection").

Public genetic Perturb-seq data (CRISPRi, CRISPRa, CRISPR cutting, Cas13d) in one form, for the SL work. The
Perturb-seq probe (`src/experiments/sl/perturbseq_probe.py`) reads `responses/`. The unified SL multitask study
(`src/experiments/sl/unified_response.py`) reads the single-gene loss-of-function responses of `responses/` as a
training target, from the manifest `unified_response/` that it builds once. The manifest of 2026-12-17 holds 54,244 profiles (48,885 for the fit, 5,359 of the held targets) of 17,323 targets in 22 lines and 17 source groups; the 64 components hold 73.6% of the variance of the shrunk fit responses.

## Layout

| Path | Content |
| --- | --- |
| `cells/<dataset>.h5ad` | One row for each cell barcode of the deposit: raw UMI counts (CSR float32, gzip), standard cell columns, source columns with the prefix `src_`. |
| `pseudobulk/<dataset>.h5ad` | One row for each (cell line, condition, perturbation), or (…, guide) where `pseudobulk_by` is `guides`. `X`: mean of `log1p(normalize_total(10,000))`; layer `counts`: summed UMI; layer `delta`: `X` minus the control row of the same line and condition. |
| `datasets.csv`, `coverage.md` | One row for each dataset: cells by class, target sets, pairs, median cells per profile, median target change; coverage by cell line. |
| `perturbations.parquet` | The pseudobulk `obs` of every dataset (one table of all profiles). |
| `source_checksums.csv` | MD5 and SHA-256 of every source file; a published MD5 must match. |
| `responses/<dataset>/` | Per-population sums for the response and its noise (`src/data/builders/build_perturbseq_responses.py`). A population is the control cells, or the cells of one single target and target modality, of one line and condition (guide QC passed, guides pooled, five-cell minimum for a target). `populations.parquet` (cells, batches, guides, batches shared with the control, cells in the first half of each split), `genes.parquet`, `sum_log.npy` and `sumsq_log.npy` (`log1p` of the counts normalized to 10,000), `sum_norm.npy` and `sumsq_norm.npy` (normalized counts), `half_log.npy` (five seeded splits of each population into two disjoint halves, balanced by batch and guide: the sum of the first half), `manifest.json` (written last). `hpc/stack/embed_perturbseq.py` adds `stack_mean.npy` (the mean frozen Stack-Large embedding of each population, 1,600 wide, from sets of 256 cells of that population alone) and `stack.json`. |

## Standard columns

Cell `obs` (in this order): `dataset`, `cell_line`, `depmap_model_id`, `cellosaurus_id`, `modality`, `condition`,
`batch`, `guides` (the source's guide string), `perturbation` (the key of the profile: `control`, `GENE`,
`GENE_A+GENE_B`, with `(CRISPRa)` or `(CRISPRi)` after a gene when one dataset uses both), `targets` (HGNC symbols,
sorted, joined by `+`), `target_ensembl`, `target_modality`, `n_targets`, `perturbation_class`, `control_type`,
`guide_qc_pass`, `n_umi`. The cell ID is `<dataset>:<source barcode>`.

`var`: `ensembl_id` and `symbol` (HGNC current), `source_symbol`, `source_ensembl`. Genes keep the deposit's order;
a gene that HGNC does not know keeps its source name and an empty `ensembl_id` (for example the SARS-CoV-2 and vector
transcripts of Sunshine 2023).

Pseudobulk `obs`: the line, condition and target columns above, `guide`, `n_cells`, `n_guides`, `mean_umi`,
`has_control`, `target_delta` (the mean `delta` of the profile's own targets).

## Rules

- **Genes.** Source symbols and Ensembl IDs go to the current HGNC symbol through the HGNC table of
  `data/sl_dependency_v0/raw/horlbeck_2018/` (previous symbols and aliases included; `GNB2L1` becomes `RACK1`).
- **Cell lines.** Every line has its DepMap 26Q1 ModelID and Cellosaurus ID; the builder fails when the ModelID's RRID
  in `Model.csv` differs from the spec. hTERT-RPE1 and HEK293T have no DepMap model (empty ModelID; HEK293T is not
  HEK-293, ACH-001085). Join lines by ModelID, never by name.
- **Classes.** `control`: only control guides (non-targeting, safe-targeting, `ROSA`, the olfactory-receptor cutting
  controls that Maffa 2026 flags); `single`: one target gene; `double`: two; `multiple`: three or more; `unassigned`:
  no guide call. A control guide beside a gene guide does not count as a target, so gene + control is `single`.
  `double` includes designed pairs (Norman 2019, Replogle 2020 pairs, Pacalin 2024, Wessels 2023) and cells that
  received two vectors (Dixit 2016, El-Brolosy 2026, Sunshine 2023 recombined pairs); `datasets.csv` keeps both.
- **QC.** `guide_qc_pass` is the source's own call (for example one guide identity in the droplet,
  `number_of_cells == 1`, Maffa's `pass_qc`, X-Atlas `pass_guide_filter`). Pseudobulk uses cells that pass and are
  assigned; a profile of fewer than 5 cells is dropped from the pseudobulk file (its cells stay in the cells file;
  `uns` records the count). Control rows are always kept.
- **Counts.** Every chunk must be non-negative integers (`require_raw_counts`); after the write the builder reads the
  cells file again and checks the cell count, the UMI total and that the pseudobulk holds every included UMI, before
  the files take their final names. The pseudobulk file is written last: its presence marks a dataset as built.

## Datasets

Built 2026-12-12 (the build code of `build_perturbseq.py` unchanged from `f78f3dac`; later commits add the Jiang reader and the summary's target remaining; summary at `5b41d80e`; MIX-seq added at `466a2ae2`, GSE206490 at `fcaddb72`) from 20 deposits: 34 datasets, 14,030,806 cells, 80 cell lines (78
with a DepMap ModelID; K-562 in 19 datasets), 159,549 cells with two target genes. On disk: `cells/` 136 GB,
`pseudobulk/` 11 GB. `coverage.md` on the H20 has the table by cell line.

"Target remaining" is the median, over single-target profiles, of the target's share of the UMIs over its share in
the control row (`target_remaining` in `build_perturbseq.py`); CRISPRa values above 1 are a gain. "Target log change"
is the median `target_delta`; it is small where a deposit keeps lowly expressed genes (X-Atlas). Pacalin 2024 mixes
CRISPRa and CRISPRi, so its medians mean little.

5b41d80e
exit 0
| hTERT-RPE1 |  | 1 | 2387 | 1 |

| Dataset | Source | Modality | Lines | Conditions | Cells | Control / single / double / more / unassigned | Target sets (pairs) | Median cells a profile | Target remaining | Target log change |
| --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `replogle2022_k562_gwps` | plus.figshare 20029387 | CRISPRi | K-562 |  | 1,989,578 | 75,328 / 1,914,250 / 0 / 0 / 0 | 9,862 (0) | 178 | 0.17 | -0.17 |
| `replogle2022_k562_essential` | plus.figshare 20029387 | CRISPRi | K-562 |  | 310,385 | 10,691 / 299,694 / 0 / 0 / 0 | 2,057 (0) | 121 | 0.18 | -0.33 |
| `replogle2022_rpe1_essential` | plus.figshare 20029387 | CRISPRi | hTERT-RPE1 |  | 247,914 | 11,485 / 236,429 / 0 / 0 / 0 | 2,387 (0) | 72 | 0.09 | -0.27 |
| `nadig2025_jurkat` | GEO GSE264667 | CRISPRi | Jurkat |  | 262,956 | 12,013 / 250,943 / 0 / 0 / 0 | 2,377 (0) | 83 | 0.14 | -0.32 |
| `nadig2025_hepg2` | GEO GSE264667 | CRISPRi | Hep G2 |  | 145,473 | 4,976 / 140,497 / 0 / 0 / 0 | 2,383 (0) | 45 | 0.12 | -0.28 |
| `xatlas_orion_hct116` | Hugging Face Xaira-Therapeutics/X-Atlas-Orion | CRISPRi | HCT 116 |  | 3,409,169 | 165,777 / 3,243,392 / 0 / 0 / 0 | 18,198 (0) | 150.5 | 0.28 | -0.03 |
| `xatlas_orion_hek293t` | Hugging Face Xaira-Therapeutics/X-Atlas-Orion | CRISPRi | HEK293T |  | 4,534,299 | 218,838 / 4,315,461 / 0 / 0 / 0 | 18,261 (0) | 200 | 0.49 | -0.04 |
| `norman2019_k562` | GEO GSE133344 | CRISPRa | K-562 |  | 111,668 | 11,855 / 57,831 / 41,759 / 0 / 223 | 236 (131) | 281.5 | 6.39 | +0.33 |
| `adamson2016_pilot` | GEO GSE90546 | CRISPRi | K-562 |  | 5,768 | 1,769 / 3,983 / 0 / 0 / 16 | 7 (0) | 557 | 0.18 | -0.15 |
| `adamson2016_upr_perturb_seq` | GEO GSE90546 | CRISPRi | K-562 |  | 65,337 | 7,295 / 55,328 / 0 / 0 / 2,714 | 90 (0) | 588.5 | 0.18 | -0.24 |
| `adamson2016_upr_epistasis` | GEO GSE90546 | CRISPRi | K-562 |  | 15,006 | 3,366 / 4,957 / 4,681 / 1,693 / 309 | 8 (3) | 1616 | 0.20 | -0.11 |
| `dixit2016_k562` | GEO GSE90063 | CRISPRko | K-562 |  | 99,722 | 17,266 / 65,657 / 7,178 / 743 / 8,878 | 122 (45) | 13.5 | 0.96 | -0.00 |
| `maffa2026_16_lines` | figshare 33273600 | CRISPRko | 16 lines |  | 382,757 | 32,907 / 342,167 / 0 / 0 / 7,683 | 90 (0) | 80 | 0.66 | -0.10 |
| `gse217779_u937` | GEO GSE217779 | CRISPRko | U-937 |  | 7,243 | 606 / 6,637 / 0 / 0 / 0 | 13 (0) | 495 | 0.76 | -0.05 |
| `gse229062_t3m4` | GEO GSE229062 | CRISPRko | T3M-4 |  | 11,056 | 5,605 / 5,451 / 0 / 0 / 0 | 2 (0) | 2725.5 | 0.57 | -0.14 |
| `gse229062_bxpc3` | GEO GSE229062 | CRISPRko | BxPC-3 |  | 8,935 | 3,701 / 5,234 / 0 / 0 / 0 | 2 (0) | 2617 | 0.45 | -0.16 |
| `pacalin2024_k562_crisprai` | GEO GSE220974 | CRISPRa+CRISPRi | K-562 |  | 24,661 | 3,944 / 14,110 / 6,607 / 0 / 0 | 92 (54) | 195 | 1.08 | +0.01 |
| `jost2020_k562_titration` | GEO GSE132080 | CRISPRi | K-562 |  | 23,633 | 2,446 / 21,162 / 0 / 0 / 25 | 26 (0) | 118 | 0.30 | -0.43 |
| `elbrolosy2026_k562_ilf3` | GEO GSE256096 | CRISPRko | K-562 | ILF3-knockout; wild-type | 119,514 | 813 / 53,191 / 29,129 / 26,630 / 9,751 | 1,705 (1,101) | 7 | 0.44 | -0.23 |
| `datlinger2017_jurkat` | GEO GSE92872 | CRISPRko | Jurkat | stimulated; unstimulated | 5,905 | 1,320 / 4,585 / 0 / 0 / 0 | 32 (0) | 74.5 | 0.85 | -0.00 |
| `papalexi2021_thp1` | GEO GSE153056 (GSM4633614) | CRISPRko | THP-1 | IFN-gamma | 20,729 | 2,386 / 18,343 / 0 / 0 / 0 | 25 (0) | 662 | 0.74 | -0.13 |
| `wessels2023_thp1_pairs` | GEO GSE213957 | Cas13d | THP-1 |  | 30,707 | 7 / 2,343 / 28,357 / 0 / 0 | 192 (161) | 136.5 | 0.49 | -0.10 |
| `sunshine2023_calu3_sarscov2` | GEO GSE208240 | CRISPRi | Calu-3 | SARS-CoV-2 exposed | 90,380 | 3,536 / 32,169 / 21,077 / 17,207 / 16,391 | 528 (345) | 7 | 0.23 | -0.16 |
| `replogle2020_k562_single_guides` | GEO GSE146194 (GSM4367979) | CRISPRi | K-562 |  | 40,997 | 7,720 / 26,683 / 0 / 0 / 6,594 | 30 (0) | 843 | 0.08 | -0.28 |
| `replogle2020_k562_gene_pairs` | GEO GSE146194 (GSM4367984) | CRISPRi | K-562 |  | 75,348 | 4,563 / 14,174 / 18,501 / 0 / 38,110 | 78 (37) | 254.5 | 0.20 | -0.32 |
| `replogle2020_k562_crispri_dual_guides` | GEO GSE146194 (GSM4367985) | CRISPRi | K-562 |  | 211,103 | 6,407 / 108,241 / 0 / 0 / 96,455 | 104 (0) | 908 | 0.31 | -0.39 |
| `replogle2020_k562_crispra_dual_guides` | GEO GSE146194 (GSM4367986) | CRISPRa | K-562 |  | 110,462 | 5,126 / 55,599 / 0 / 0 / 49,737 | 63 (0) | 850 | 2.74 | +0.21 |
| `jiang2025_ifnb` | GEO GSE281048 | CRISPRko | A549; BxPC-3; HAP1; HT-29; K-562; MCF-7 | IFNB | 328,542 | 14,582 / 313,960 / 0 / 0 / 0 | 61 (0) | 723.5 | 0.37 | -0.13 |
| `jiang2025_ifng` | GEO GSE281048 | CRISPRko | A549; BxPC-3; HAP1; HT-29; K-562; MCF-7 | IFNG | 245,240 | 12,780 / 232,460 / 0 / 0 / 0 | 59 (0) | 477.5 | 0.41 | -0.09 |
| `jiang2025_ins` | GEO GSE281048 | CRISPRko | A549; BxPC-3; HAP1; HT-29; K-562; MCF-7 | INS | 431,457 | 26,001 / 405,456 / 0 / 0 / 0 | 44 (0) | 1208.5 | 0.54 | -0.07 |
| `jiang2025_tgfb` | GEO GSE281048 | CRISPRko | A549; BxPC-3; HAP1; HT-29; K-562; MCF-7 | TGFB1 | 236,606 | 9,809 / 226,797 / 0 / 0 / 0 | 52 (0) | 509.5 | 0.50 | -0.13 |
| `jiang2025_tnfa` | GEO GSE281048 | CRISPRko | A549; BxPC-3; HAP1; HT-29; K-562; MCF-7 | TNFA | 386,631 | 21,097 / 365,534 / 0 / 0 / 0 | 55 (0) | 1035 | 0.39 | -0.10 |
| `mcfarland2020_mixseq_gpx4` | figshare 10298696 | CRISPRko | 49 lines |  | 24,516 | 12,852 / 11,664 / 0 / 0 / 0 | 1 (0) | 101 | 0.44 | -0.82 |
| `gse206490_mcf7` | GEO GSE206490; SRA PRJNA851065 | CRISPRko | MCF-7 |  | 17,109 | 888 / 9,119 / 2,260 / 159 / 4,683 | 262 (232) | 7 | 0.68 | -0.03 |
| **All** | | | | | **14,030,806** | 719,755 / 12,863,501 / 159,549 / 46,432 / 241,569 | | | | |

## Integrity checks (2026-12-12)

- Published checksums: the three figshare files (Replogle 2022 K-562 genome-wide and essential, RPE1) and the four
  MIX-seq experiment 2 files match their MD5; the two GSE206490 guide-read files from ENA match ENA's MD5; the 332 X-Atlas shards match the SHA-256 of the Hugging Face repository. GEO publishes no checksum; the GEO
  files downloaded in parts match GEO's sizes, and `source_checksums.csv` records MD5 and SHA-256 of all 391 source
  files (290 GB).
- Every build re-read its cells file (cell count, UMI total) and its pseudobulk (included UMI) before the files took
  their final names; every chunk passed the raw-count check.
- Knockdown: X-Atlas HCT116 keeps 0.28 and HEK293T 0.49 of the target, where Xaira reports 75.4% and 51.5% knockdown.

## Not in the collection

| Data | Reason |
| --- | --- |
| Replogle 2020 experiments 9 to 11 (GSE146194) | Experiments 9 and 10 have only raw (unfiltered) guide identities; experiment 11 has none. Experiments 1 to 8 are in the collection. |
| Papalexi 2021 arrayed library, Wessels 2023 HEK293FT RNA-stability arm, Datlinger 2017 bulk table | Not single-cell pooled genetic perturbation of a gene list; the pooled single-cell arms are in the collection. |
| X-Atlas/Orion Figshare+ release (DOI 10.25452/figshare.plus.29190726) | The same cells as the Hugging Face copy, which is used. |
| X-Cell / Pisces (Xaira) | Not released: the Hugging Face repository `Xaira-Therapeutics/X-Atlas-Pisces` holds only README, LICENSE and `.gitattributes` (last commit 2026-03-25); its README marks the data "Coming Soon", though the X-Cell docs page says the test sets are there (checked 2026-12-12). Its HCT116 and HEK293T cells are those of X-Atlas/Orion, which is in the collection. |
| McFarland 2020 MIX-seq, drug experiments | Drug treatments, not genetic perturbations; the GPX4 knockout pools of experiment 2 are in the collection. |
| GSE205310 | Two guides against the same gene, not two genes. |
| Gasperini 2019, Schraivogel 2020, IGVF HCASMC (GSE347104) | Enhancer targets or targeted gene panels. |
| Ursu 2022, Yao 2023, McFaline-Figueroa 2024, Nan 2026 | Variant ORFs, random composite pools, a drug-by-gene design (12.5 GB), a pancreatic beta line; outside this collection. |

## Limits

- Deposits differ in their gene sets: Replogle 2022 and Nadig 2025 release only genes expressed in their screen
  (8,749 to 9,624); others keep the whole 10x reference (up to 36,722). Compare datasets on shared genes.
- Control rows differ in size: Wessels 2023 has 7 cells with two non-targeting guides, so its `delta` is noisy; most
  of its single-gene cells have a gene guide beside a non-targeting guide.
- For CRISPR cutting the target's own mRNA changes little (Dixit 2016 and Datlinger 2017 keep 0.96 and 0.85 of it),
  so a small target change is no QC failure there.
- Many cells have no guide call where the deposit lists every barcode (Replogle 2020 experiments 6 to 8: 38,110 to
  96,455 cells); they are `unassigned` and stay out of the pseudobulk.
- MIX-seq has one guide for each 10x run, so a run is both the guide and the batch: a GPX4 profile and its control
  come from different runs. The line of a cell is from SNPs (`DepMap_ID` of the deposit); only the deposit's QC-passing
  singlets (`cell_quality == "normal"`) are in the cells file (3,649 doublets and low-quality cells left out).
- GSE206490 has no guide calls on GEO; ours come from the raw guide reads (`src/data/builders/guide_reads.py`,
  steps in `hpc/README.md`). A read gives the cell barcode, UMI and spacer; spacers that differ by one base at an end
  are one guide. A guide's label is from its most-read spacer: the gene of its sites before an NGG PAM in GRCh38
  (GENCODE v44; coding exons first), or a non-targeting control when it is not in the genome and not within 3 bases
  of a targeting spacer (else it is a read error and gets no label). A cell has a guide at 10 or more UMIs and 20% or
  more of its labelled guide UMIs (guide UMIs per cell are bimodal: an ambient mode at 1 to 3, a flat mode from 8). The
  30 library genes have several guides each; 10 of them (for example GDF2, IRGC, MEP1A) have no reads in MCF-7, so their
  cells are in effect cutting controls, but they keep the gene label. Of the 20 expressed targets, 18 keep 0.41 to
  0.88 of their mRNA (MYC 1.16). Two guide calls make a `double` (2,260 cells, two vectors or doublets; the design is
  single-guide). Four more genes with one weak guide each (for example CEACAM5) have 1 or 2 single cells: chance
  genome hits of read errors; no profile keeps them (fewer than 5 cells).
- Jiang 2025's five files differ in their gene lists (33,525 or 34,025 genes), so each stimulus is one dataset; the
  files hold no unstimulated cells. The modality (Cas9 cutting) is from the study record; the target change
  (0.37 to 0.54 remaining) agrees with it.
- `condition` is the deposit's condition (stimulus, genetic background, infection), not a time point.
  Sunshine 2023 cells were all exposed to SARS-CoV-2; the matrix's viral transcripts tell infected cells from bystanders.
