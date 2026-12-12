# Perturb-seq collection

**Authority:** `configs/data/perturbseq_sources.json` (every dataset, its deposit files, URLs, published MD5s and line IDs).
**Builder:** `src/data/builders/build_perturbseq.py` with one reader for each deposit form in
`src/data/builders/perturbseq_readers.py`. **Output (H20 only):** `data/perturbseq/v1/`. Commands: `hpc/README.md`
("Perturb-seq collection").

Public genetic Perturb-seq data (CRISPRi, CRISPRa, CRISPR cutting, Cas13d) in one form, for the SL work. Data
preparation only: no SL benchmark, model or training code reads it yet.

## Layout

| Path | Content |
| --- | --- |
| `cells/<dataset>.h5ad` | One row for each cell barcode of the deposit: raw UMI counts (CSR float32, gzip), standard cell columns, source columns with the prefix `src_`. |
| `pseudobulk/<dataset>.h5ad` | One row for each (cell line, condition, perturbation), or (…, guide) where `pseudobulk_by` is `guides`. `X`: mean of `log1p(normalize_total(10,000))`; layer `counts`: summed UMI; layer `delta`: `X` minus the control row of the same line and condition. |
| `datasets.csv`, `coverage.md` | One row for each dataset: cells by class, target sets, pairs, median cells per profile, median target change; coverage by cell line. |
| `perturbations.parquet` | The pseudobulk `obs` of every dataset (one table of all profiles). |
| `source_checksums.csv` | MD5 and SHA-256 of every source file; a published MD5 must match. |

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

COVERAGE_TABLE

## Not in the collection

| Data | Reason |
| --- | --- |
| GSE206490 (MCF-7, frameshift-driven guide design) | Downloaded (`data/perturbseq/raw/gse206490/`); the processed files hold no per-cell guide calls (genes-only count tables, an unfiltered barcode list), so cells have no perturbation label without a new alignment of the guide reads. |
| Replogle 2020 experiments 9 to 11 (GSE146194) | Experiments 9 and 10 have only raw (unfiltered) guide identities; experiment 11 has none. Experiments 1 to 8 are in the collection. |
| Papalexi 2021 arrayed library, Wessels 2023 HEK293FT RNA-stability arm, Datlinger 2017 bulk table | Not single-cell pooled genetic perturbation of a gene list; the pooled single-cell arms are in the collection. |
| X-Atlas/Orion Figshare+ release (DOI 10.25452/figshare.plus.29190726) | The same cells as the Hugging Face copy, which is used. |
| X-Cell / Pisces (Xaira) | Not released: its Hugging Face repository holds only README, LICENSE and `.gitattributes` (checked 2026-12-12). |
| McFarland 2020 MIX-seq | Control cells only in the copy on the H20; no genetic perturbation. |
| GSE205310 | Two guides against the same gene, not two genes. |
| Gasperini 2019, Schraivogel 2020, IGVF HCASMC (GSE347104) | Enhancer targets or targeted gene panels. |
| Ursu 2022, Yao 2023, McFaline-Figueroa 2024, Nan 2026 | Variant ORFs, random composite pools, a drug-by-gene design (12.5 GB), a pancreatic beta line; outside this collection. |

## Limits

- Deposits differ in their gene sets: Replogle 2022 and Nadig 2025 release only genes expressed in their screen
  (8,749 to 9,624); others keep the whole 10x reference (up to 36,722). Compare datasets on shared genes.
- Control rows differ in size: Wessels 2023 has 7 cells with two non-targeting guides, so its `delta` is noisy; most
  of its single-gene cells have a gene guide beside a non-targeting guide.
- For CRISPR cutting the target's own mRNA changes little (`median_target_delta_single` near 0), so a small target
  change is no QC failure there.
- `condition` is the deposit's condition (stimulus, genetic background, infection), not a time point.
  Sunshine 2023 cells were all exposed to SARS-CoV-2; the matrix's viral transcripts tell infected cells from bystanders.
