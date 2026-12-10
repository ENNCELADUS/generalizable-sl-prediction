# Replogle 2022 K-562 genome-wide Perturb-seq (normalized single cells)

## Role

The measured single-gene expression responses of K-562 (DepMap `ACH-000551`, a training line of the SL split) for
the K-562 Perturb-seq probe (`src.experiments.sl.perturbseq_probe`, GI-definition design §5.4, SL protocol §21.3).
It is no input of the SL model and of no training run.

## File

- Path on the H20: `data/sl_dependency_v0/raw/replogle/K562_gwps_normalized_singlecell_01.h5ad`, 65,830,941,948
  bytes, on the host since 2026-06-17. No SHA-256 is recorded for this file (the raw-count file beside it,
  `K562_gwps_raw_singlecell_01.h5ad`, has one). The download source is not recorded on the host; the file name is that
  of the study's release (Replogle et al., Cell 2022, CRISPRi; figshare 20029387).
- 1,989,578 cells x 8,248 genes, dense `float32`. A value is the cell's expression as a z-score against the
  non-targeting cells of its gem group.
- `obs["gene"]`: the target gene of the cell's guide, 9,867 labels; `non-targeting`: 75,328 control cells.
  `var["gene_name"]`: the symbol of each expression column.

## How the probe reads it

`src.data.builders.gi_sources.replogle_k562.read_profiles` takes the cells of the perturbations that the GI map of
Horlbeck 2018 names (symbols mapped with the HGNC table, as in the SL benchmark) and gives the mean over the cells
of each perturbation: 422 of the map's 430 genes have cells (median 129 cells for a gene, minimum 5). The probe leaves
out the 146 expression columns with a non-finite value in a profile (a gem group whose control cells have no
variance for the gene) and keeps 8,102.

## Limits

- CRISPRi knockdown, not knockout; one line; 8 days after transduction.
- A gene with few cells has a noisy profile (the minimum is 5 cells).
