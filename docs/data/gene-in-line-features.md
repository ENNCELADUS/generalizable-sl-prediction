# Gene-in-Line and Context-Input Caches

**Location (H20):** `data/sl_gene_in_line/v2/` (active root; `v1/` preserved for pre-2026-11-25 runs). Built by `hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps STEP` (`src/experiments/sl/gene_in_line.py`).

## Line Context Tables (`v2/line_inputs/`)

| Table | Step | Source | Shape | SL Coverage (train / val / test) |
| --- | --- | --- | --- | --- |
| `lineage` | `line_lineage` | DepMap `Model.csv` `OncotreeLineage` one-hot | 2,141 × 34 | 86/90 · 16/17 · 14/16 |
| `cellosaurus_text` | `line_cellosaurus_text` | Cellosaurus 57.0 text (`ladder/context_descriptions.json`) embedded with `Qwen/Qwen3-Embedding-8B` (`1d8ad4ca`, 4,096-D last token) | 1,120 × 4,096 | 88/90 · 17/17 · 16/16 |
| `dna_signatures`, `rppa`, `metabolites`, `mirna`, `histone` | `line_<name>` | DepMap/CCLE files | See [DepMap and CCLE context sources](#depmap-and-ccle-context-sources) | See that table |

## Gene-in-Line Caches (`v2/<name>/`)

Format: `genes.json` (sorted `gene_a`/`gene_b` of `benchmark_v2/labels.parquet`, 25,861 genes) and `<ModelID>.npy` (`genes × width`, float16; NaN where absent).

| Cache | Features per `(line, gene)` | Width | Scope |
| --- | --- | ---: | --- |
| `tx1_gene/` | Mean Tx1-3B contextual gene embedding (≤256 cells, 2,048-gene window) + detected share (linked from `v1`) | 2,561 | 86 SL lines |
| `pie_change/` | Frozen PIE predicted profile delta in 64 PCs fitted on SL train lines (linked from `v1`) | 64 | 86 SL lines |
| `wide_expression/` | Pseudo-bulk `log1p(CP10K)` + silenced flag (≤10th percentile across measuring SL train lines) | 2 | SL lines + 37 bulk-RNA lines (mapped via OLS) |
| `cell_spread/` | Detected cell fraction + expression SD minus depth-expected SD | 2 | SL single-cell lines (absent for bulk) |
| `paralog_buffer/`, `complex_buffer/`, `partner_low/` | Paralog min/sum/closest, complex mean, and low-partner share on wide expression | 3 / 1 / 1 | SL lines + 37 bulk-RNA lines |
| `depmap_mutation/` | Damaging and hotspot mutation calls (0/1/2) | 2 | All 1,724 split lines (1,641 covered) |
| `depmap_copy_number/` | `log2(relative CN + 1)` + deep-loss flag (`2^v - 1 < 2^-0.8`) | 2 | All 1,724 split lines (1,102 covered) |
| `protein_abundance/`, `promoter_methylation/` | Sanger DIA protein level; CCLE RRBS 1 kb TSS mean | 1 / 1 | All split lines ([sources](#depmap-and-ccle-context-sources)) |

## DepMap and CCLE context sources

Raw files in `data/sl_dependency_v0/raw/depmap_context/` (H20), fetched through the Mac on 2026-12-01. Each source is
one `--steps` value of `sl-gene-in-line`. Study results: SL protocol §5–§6 (no gain on test; a closed route).

| Name | Step | Raw file | Output | Join to `ModelID` (`Model.csv`) | Val / test coverage (17 / 16) |
| --- | --- | --- | --- | --- | --- |
| `dna_signatures` | `line_dna_signatures` | `OmicsSignatures_24Q4.csv` | `line_inputs/` (6 cols) | Column 1 (`ModelID`) | 15 / 14 |
| `rppa` | `line_rppa` | `CCLE_RPPA_20181003.csv` | `line_inputs/` (214 cols) | `CCLEName` | 10 / 12 |
| `metabolites` | `line_metabolites` | `CCLE_metabolomics_20190502.csv` | `line_inputs/` (225 cols) | `CCLEName` (ignores aliased `DepMap_ID`) | 11 / 13 |
| `mirna` | `line_mirna` | `CCLE_miRNA_20181103.gct` | `line_inputs/` (734 cols, `log2(1+x)`) | `CCLEName` | 11 / 13 |
| `histone` | `line_histone` | `CCLE_GlobalChromatinProfiling_20181130.csv` | `line_inputs/` (42 cols) | Column 2 (`ModelID`) | 9 / 13 |
| `protein_abundance` | `protein_abundance` | `ProCan-DepMapSanger_protein_matrix_8498_averaged.txt` | Gene cache (float16) | `SangerModelID`; UniProt → symbol via `esmc_600m.npz` | 11 / 12 |
| `promoter_methylation` | `promoter_methylation` | `CCLE_RRBS_TSS1kb_20181022.txt.gz` | Gene cache (float16) | `CCLEName`; mean over the gene's 1 kb TSS windows | 9 / 12 |

- Joins (`by_model`) keep unique `ACH-` ModelIDs only; ambiguous or missing keys are dropped.
- The builds fit nothing. At model load (`src/experiments/sl/embedding.py`), scaling and PCA (32 PCs for RPPA,
  metabolites, miRNA and histone; raw columns for DNA signatures) fit on the stage-one fit lines only.
- **Limits:** older CCLE/DepMap releases. The 26Q1 global signatures and the harmonized DepMap protein table need a
  browser download and were not used.

## Second-Order Pair-Channel Caches (`v2/second_order/`, 2026-12-06; Wave 2 caches 2026-12-07)

Written by `sl-second-order` (`src.experiments.sl.second_order`), read by `model.pair_channels`. The root holds
`manifest.json` (the SHA-256 of the split file, the fit lines, the record of each step), `residuals/` and `coverage.json`.
The first forms (`reporter_*` without `v2`, `reporter_gate_linear`, `natloss_lowrank_stack`, `hallmark_both`,
`dna_partner_loss`, `coverage.json`) stay on disk; the code that writes them is removed (2026-12-09, `git show
ddc21b4:src/experiments/sl/second_order.py`).

Format of a channel `<name>/`: `values.npy` (benchmark lines × pair keys × width, float16), `pairs.parquet`
(`gene_a`, `gene_b`, `combinatorial`; a combinatorial pair has one key for the two gene orders), `lines.json`,
`report.json` (width, column SD, `lines_without_value`).

| Cache | Values per `(line, pair)` | Width | Centring lines |
| --- | --- | ---: | --- |
| `residuals/{linear,stack,measured}.parquet` | GeneEffect residual `(y − mu_fit) / sigma_fit` of each gene: bridged linear model, ridge on the mean Stack-Large cell embedding, measured value. Not a channel. | — | — |
| `reporter_measured/` | `−Σ w·r` and `−min r` over the pair's reporter genes, on the measured residuals (diagnostic: reads the GeneEffect of the scored line) | 2 | fit lines |
| `reporter_linear/` | the same on the bridged linear residuals | 2 | fit lines |
| `reporter_stack/` | the same on the Stack-Large ridge residuals | 2 | fit lines |
| `reporter_gate_linear/` | the first `reporter_linear` scalar × (1 − share of the other paralogs of the pair that the line expresses) | 1 | 80 SL training lines |
| `natloss_lowrank_stack/` | `⟨β(A, B), h_c⟩`: `h_c`, 8 components of the line's mean Stack-Large cell embedding (fitted on the fit lines); `β = W · [u_A ; u_B ; u_A ⊙ u_B]` with `u` from the frozen gene sources, fitted on the residual of B (measured − linear, centred in the lines that lose A) in the fit lines that lose A, early stop on 10% of the fit patients. Mean of the two orders on a combinatorial pair; anchor first on an anchor pair | 1 | fit lines |
| `hallmark_both/` | mean over the Hallmark sets that hold both genes of the line's set activity (mean scaled expression of the set's genes, then mean 0 and SD 1 on the fit lines); 0 when no set holds both genes | 1 | fit lines |
| `dna_partner_loss/` | share of the other paralogs of the pair (held in `wide_expression`) that the line loses by a damaging mutation, a deep copy-number loss or silencing, and 1 if it loses all of them; a line without DNA reads silencing alone | 2 | 80 SL training lines |
| `reporter_v2_{measured,linear,stack}/` | `--steps reporters_v2`: weighted mean residual over clean FDR-controlled reporters (`cocomplex_both`, `joint_928`, `silenced_fdr`; sets saved at `reporters_v2/sets.npz`), stratified across `[comb_paralog, comb_other, anchor]` with independent per-stratum SD scaling; `reporter_v2_measured` is a diagnostic zeroed after centring on lines without measured GeneEffect | 3 | fit lines |
| `natloss_contrast_v2/` | `--steps natloss_v2`: contrastive natural-loss second-order interaction `⟨β(A, B), h_c⟩` over 32 Stack-Large PCs trained on both lost-A and intact-A fit lines (target `measured − stack`), stratified across `[comb_paralog, comb_other, anchor]` | 3 | fit lines |
| `dna_gated_v2_{stack,oracle}/` | `--steps dna_gated_v2`: `comb_paralog`-only `[frac_other_lost, rep_mean × frac_other_lost]` coupling the DNA/RNA partner loss (collinear `all_other_lost` dropped) with the FDR-controlled reporter essentiality from `stack` or `measured` residuals; `dna_gated_v2_oracle` is a diagnostic zeroed after centring on lines without measured GeneEffect | 2 | 80 SL training lines |

Rules: every fit (linear model, ridge, natural loss, reporter sets) reads the fit lines only; a fit line's residual is
out of fold (5 patient folds). Each pair is centred on its mean over the centring lines and each column is divided by
one SD, so a channel holds only the difference between lines. `reporter_measured` is 0 on a benchmark line without
measured GeneEffect, and `report.json` lists those lines. A drug anchor and a pair without a reporter read 0. The step
record of `natloss_v2` (and of the removed `natloss`) in `manifest.json` holds the cache check on the holdout lines: the squared error as a ratio to a
zero predictor, and the Pearson and Spearman correlations of the model and of a model fitted on shuffled pairs.

## Fit Rules & Known Limits

- 10th-percentile thresholds (`v2`) fit on SL training lines that measure the gene; model-time standardisation/PCA fits on stage-one fit lines (`read_context_input`, `read_in_line`); missing values read 0 with presence flag 0.
- `read_basal_source` strips Ensembl version suffixes (repaired `ACH-000696` on 2026-11-23).
- `tx1_gene` covers only genes sampled within Tx1-3B's 2,048-gene window; PIE was trained on 42 project lines (including A549).

## Cell-Embedding Cache of the Bulk-Only Lines (`bulk_tx1`, 2026-12-03)

`data/tx1_basal_embeddings/v2_bulk/real/<ModelID>/{embeddings.npy, hvg.npy, obs.parquet}` (H20), in the layout of the
single-cell Tx1 cache. Written by `hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps bulk_tx1` (SL
protocol §9); an SL config reads it through `bulk_cell_embeddings`.

- **A row is a pseudo-cell, not a cell.** A line has 32, each a multinomial draw of 12,500 integer counts with the gene
  probabilities of the line's DepMap 26Q1 TPM (`2^value − 1` of `OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`),
  encoded by Tx1-3B as a real cell is. The config seed and the ModelID fix the draw. `obs.source` is `depmap_bulk_tpm`.
- **Lines (818):** the split file's bulk-only labelled lines, the bulk-only lines with an SL label, and each fourth
  single-cell line of the SL split with bulk RNA (110 check lines, which also have real cells in `v2_all`).
- **Limits.** Protein-coding genes only; no cell-to-cell state. TPM, not raw read counts: a draw from raw read counts
  gives embeddings with a larger offset from the single-cell ones (probe `outputs/probes/tpm_vs_rawcount_tx1.json`).
  The two inputs have a constant offset near to the spread of the lines; the SL model removes it on the fit lines with
  both inputs (`bulk_cell_centre`). `report.json` holds the check on the 110 lines (own line nearest for 77% after
  centring). `v2_bulk_counts/real` holds 193 lines of a stopped raw-count job; no config reads it.
