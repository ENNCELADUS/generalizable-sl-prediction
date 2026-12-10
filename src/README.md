# Module map

One line per module, from its header. Commands are in [`hpc/README.md`](../hpc/README.md), rules in
[`CLAUDE.md`](../CLAUDE.md). `data` and `model` never import `training`, `eval` or `experiments`; each research
track's commands live in `experiments/<track>/`. Retired scripts are removed from the tree; the docs that cite them give `git show <sha>:<path>`.

### `data/`

- `basal`: Raw-count helpers and memory-bounded readers of Perturb-seq sources.
- `context_pca`: Train-fit, eigen-scaled principal components of one row of features per line ``z_c`` (numpy only).
- `depmap`: Pinned DepMap matrices as ModelID x gene-symbol frames, Model.csv, and the reviewed identity table of the lines without a ModelID (`configs/benchmarks/sl_line_identities.csv`).
- `embeddings`: Precomputed ESM2 gene embeddings keyed by upper-case symbol.
- `expression`: STATE's expression space, as arc-state's ``preprocess_train``, and the per-cell scaling and log moments that the cell summaries share.
- `extra_lines`: DepMap lines outside the 226 that join the training side.
- `gene_sources`: Gene sources of the stage-one gene encoder (ladder design §4.4), aligned to the GeneEffect gene axis.
- `io`: Atomic file writes every step shares, and plain-JSON conversion.
- `labels`: DepMap GeneEffect labels by ModelID and what the training lines fit from them.
- `ladder_cells`: Per-line cell inputs of the stage-one ladder (PIE's input, pseudo-bulk, per-gene spread, per-cell QC, HVG cells), each over every raw basal cell of the line.
- `ladder_reader`: Readers of the stage-one inputs (``data/geneeffect_joint/v2/ladder/``, GeneEffect protocol §7) and their GPU-resident form, each array checked against ``lines.parquet`` and the decode panel; numpy, pandas and torch only, so ``.venv-pie`` reads them too.
- `noise_inputs`: Per-line cell draws and per-cell program scores from a line's raw basal cells (the stage-one summaries read the program scores).
- `prepared`: Prepared inputs (``lines/<ModelID>.npz``, ``response/`` and the ``prepared_inputs.json`` manifest, written last): one line's arrays and the manifest.
- `pseudobulk`: Per-line pseudo-bulk.
- `q_sc`: Per-gene basal expression summaries ``q_sc`` of one cell line.
- `response`: The response anchors' observed perturbation responses, from source to prepared targets.
- `splits`: The fixed train/validation/test split of cell lines and the guard that keeps held-out and unlabelled lines out of every fit.
- `tx1_cache`: Tx1-3B basal embedding cache, ``<ModelID>/{embeddings,hvg}.npy, obs.parquet``.

### `data/builders/`

- `build_cell_line_geneeffect_226_split`: Build the 226-context GeneEffect split (the final split's single-cell core).
- `build_cell_line_geneeffect_split`: Build the final cell-line split (docs/data/cell-line-geneeffect-split.md), its JSON and ``.csv`` table, from the 226 split and the two extra-line files, which stay its provenance and enter no fit.
- `build_context_reference`: Fetch and pin the linear model's reference tables, committed under configs/linear_model/reference/ because the H20 cannot fetch them.
- `build_exp13_esm2_universe`: The Exp13 ESM2 gene universe.
- `build_extra_bulk_lines`: Build configs/benchmarks/extra_bulk_lines_26Q1.json from the 26Q1 files (docs/data/extra-bulk-lines-26q1.md).
- `build_extra_single_cell_lines`: The frozen single-cell identity map and the extra single-cell membership built from it (docs/data/single-cell-atlas-search.md).
- `build_extra_single_cell_sources`: Build the extra single-cell lines' raw-UMI h5ad from their public deposits, one wave of ``configs/data/extra_single_cell_sources_26Q1.json`` per run.
- `build_sl_screen_benchmark`: Build the SL screen benchmark (docs/data/sl-benchmark.html, blueprint §5).
- `build_sl_split`: Build the SL split from the final split and the multi-study SL benchmark's lists; a reviewed placement (``configs/benchmarks/sl_split_placements.csv``) keeps a line and its patient on the training side.
- `build_sl_study_benchmark`: Build the multi-study SL benchmark's labels from configs/benchmarks/sl_label_rules.csv (docs/data/sl-benchmark.html).
- `gi_sources/`: The readers of the genetic-interaction (GI) sources of the second-order pretraining. A positive `y` is SL. `common`: the GI table columns, pair canonicalisation, robust scale, fixed gene holdout, and `guard_lines`, which refuses a validation or test line or a patient sibling of one. `billmann2026` (HAP1, Head S1), `extra_human` (Diehl2021 from SLKB, Head S1, with the additive single-gene fit subtracted), `yeast_orthologs` (Costanzo 2016 and Ryan 2012 through Ensembl Compara orthologs, Heads S2a/S2b), `biogrid_synleth` (BioGRID and SynLethDB experimental rows with degree-matched background pairs, Head S3), `comb_perturbseq` (the K-562 non-additive response of Norman 2019, Head S4) and `train_continuous` (the training lines' signed GI: multi-line pairs to C1, single-line pairs to Head S1).
- `sl_study_readers/`: One reader per ready label rule of the multi-study SL benchmark (core screens, combinatorial screens, anchor screens).
- `build_state_programs`: Fetch and pin the noise diagnosis's reference cell-state programs under configs/linear_model/reference/.
- `cellosaurus_context`: Cellosaurus text of the labelled lines as PIE's ``context_text``, keyed by ModelID.
- `demultiplex`: Naming each called cell's line in a deposited library.
- `embed_protein_sources`: Protein gene sources for the stage-one gene encoder (ladder design §4.4).
- `embed_texts`: Text vectors from an open causal text encoder of Hugging Face (Qwen/Qwen3-Embedding-8B): one normalised vector for each text, written as a PIE dense source dir that `src.data.gene_sources` reads.
- `plan_second_sources`: Plan one second deposit per labelled single-cell training line for the archived noise diagnosis's deposit swap (`git show a2bdeca:docs/03-geneeffect-protocol.md` §14), from tracked files only; the plan is what ``build_extra_single_cell_sources --second-source`` builds.
- `prepare_cell_line_atlas_raw_umi`: Convert the 27 Breast/CCLA raw-UMI lines to audited Tx1-contract h5ad.
- `prepare_kinker_umi_h5ad`: Build per-line raw-UMI Kinker h5ads that pass the Tx1 input contract from Broad SCP542's ``UMIcount_data.txt``, since published CPM cannot be turned back into counts.
- `recount_extra_single_cell_sources`: Re-count the extra single-cell libraries whose deposits hold no raw counts.
- `single_cell_readers`: Readers for the extra single-cell deposits' counts.

### `model/`

- `losses`: GeneEffect training objectives on residual-unit predictions.
- `sl_second_order`: The second-order modules of GI pretraining: the static pair encoder (`z_pair`, symmetric, no per-gene parameter), the local-network context encoder (`Δz_ctx`, exactly 0 at the reference input, also with dropout) the tail-weighted Huber and cross-line ranking losses, and `SecondOrderTerm`, the zero-start term per stratum that `model.second_order` of `embedding` adds to the SL score (`model.head: none`: that term alone).
- `sl_embedding`: The gene-knowledge, cell-set model (SL protocol §5): a gene vector from frozen gene sources plus a free deviation, a line as its basal mean token plus a set of basal cell tokens, a reading in which each gene weights the line's cells in its own way, and a pair head on the gene-in-line embeddings; a knowledge context (SL protocol §11) changes the gene vector by the line's text and the gene's knowledge tokens.
- `stage_one`: Stage-one architecture arms (PIE stage-one design §3.3; GeneEffect protocol §8) and the per-gene reader (GeneEffect protocol §8).
- `tx1`: Tx1-3B (Tahoe-x1) loaded from its released safetensors without flash-attn, its basal-cell ``EncoderFn``, and its encoder of each gene's mean contextual embedding.

### `training/`

- `checkpoint`: Epoch-boundary training state, selective-gene Spearman selection and checkpoints.
- `schedule`: The learning-rate schedule of the stage-one trainer: linear warmup, then cosine to zero.
- `stage_one_trainer`: The stage-one training loop (PIE stage-one design §4.1; GeneEffect protocol §8), plain torch on one device for ``.venv-pie``.

### `eval/`

- `accuracy`: GeneEffect scoring.
- `metrics`: Per-unit correlations (NaN, never 0, where undefined), the paired line bootstrap of the selective Spearman, the line bootstrap of a mean, and the calibration slope.

### `linear_model/`

- `bridge`: The per-gene affine bridge from quantile-normalised pseudo-bulk to bulk, and the linear model's inputs through it (`affine_inputs`, the only bridge kind; the other remedies of GeneEffect protocol §6 are removed: `git show a313239:src/linear_model/remedies/`).
- `folds`: Patient-grouped, seeded folds of training-side lines.
- `gene_features`: Features of gene g in line c.
- `noise`: Statistics that the stage-one inputs and report use (program features, cell-cluster shares, within-gene R²).
- `linear_model`: The linear model.
- `reference`: The pinned reference tables of the linear model.
- `ridge`: Closed-form ridge stages of the linear model, each with a per-gene intercept.
- `space`: One expression space for bulk and pseudo-bulk.
- `targets`: The metric's fixed definitions, fitted on the labelled training lines only.
- `views`: Context views a query line can supply, computed identically from bulk and bridged pseudo-bulk.

### `experiments/`

- `config`: What every track's strict config loader shares.
- `joint_config`: The joint config (`configs/geneeffect_joint.yaml`): data paths, features and preparation that every track reads through its ``joint_config`` key.
- `prepare`: Prepare fixed joint-training inputs once, in STATE's log expression space (``log1p(x * T / L_cell)``, Tx1 on raw UMI); the only reader of raw data.
- `run_dir`: What every experiment command does with its run directory.

### `experiments/linear_model/`

- `base`: The fitted linear model every linear model command shares.
- `config`: The linear model's configs.
- `linear_model`: Linear model experiments.

### `experiments/stage_one/` (`python -m` runs `run`)

- `config`: The stage-one configs.
- `ladder_inputs`: The stage-one inputs under ``ladder_root`` (PIE stage-one design §5 Task 2; GeneEffect protocol §7).
- `pie`: The frozen PIE as the ladder runs it.
- `pie_decode`: PIE's decode as it runs it (``PieModel._decode_group``, step for step), with what does not change across genes hoisted, the gene pass over every line, and the check that it agrees with PIE's own data path.
- `pie_precompute`: The frozen PIE's deltas for every line x panel gene (PIE stage-one design §3.2; GeneEffect protocol §7), in ``.venv-pie``, with PIE's ``depmap_gene_effect`` token never served.
- `pie_reproduction`: PIE reproduction (PIE stage-one design Task 1).
- `linear_model_reference`: The default linear model's reference row refitted on the stage-one frame's mean channel, the like-for-like linear reference (PIE stage-one design Task 3; GeneEffect protocol §8), with its out-of-fold predictions, each fold's own predictions (the fold runs' input) and the expression components the components reader reads.
- `report`: A stage-one report.
- `resident`: What a stage-one run keeps on the device.
- `ridge`: The per-gene ridge on the decoder-feature delta (a report row).
- `run`: Stage-one training runs, their queue over GPUs, and the report entry point (PIE stage-one design §3.3, §4, Task 3; GeneEffect protocol §8), in ``.venv-pie``.
- `setup`: A ladder config and everything it names.

### `experiments/sl/`

- `benchmark_baselines`: Baselines on the multi-study SL benchmark: pair identity, pan-essentiality, stage one's predicted GeneEffect, the measured GeneEffect (lines with GeneEffect only) and other harnesses' scores; headline recall in the top 10% of each list, reported for all lines, each GeneEffect group, cancer and non-cancer lines, each stratum and subset (partner pairs, no gene a dependency alone), with the paired differences named in the config and the label-agreement ceiling; also the benchmark metrics of one score (`sl_metrics`) that the SL models select and report with.
- `late_fusion`: Late fusion of finished SL runs, with no training: the mean of two runs' scores, each scaled in a line, for two seeds of one arm and for two arms, with per-line differences (each arm also against the reference arm) and the agreement of two runs (SL protocol §10, §11); with `other_lines: N`, the three-seed own-line difference of each arm (the metrics of the own score minus those of the mean other-line score), its contrast with the reference arm and the cross-line ordering.
- `first_order`: The first-order share of the SL labels and of a model's score, with no training (GI-definition design §5.2): from one finished harness run, the four metrics of the scores that hold only single-gene effects (stage one's predicted GeneEffect, the measured GeneEffect, the training-line mean) beside a model's, by screen design and by study, and the rank correlation of the model's score with each inside a screen; training and validation lines only.
- `embedding`: The gene-knowledge, cell-set model (SL protocol §5; `src/model/sl_embedding.py`): stage one pretrains it on GeneEffect itself (one centre and one scale for every gene) of the training-side lines without an SL label (early stop on the SL training lines), stage two trains the pair head on its gene-in-line embeddings and then the whole model, and the line term (`line_term`) trains last: a line head on the gene-in-line features (the line's own expression and the caches of `gene_in_line`), added to the model's own score in the line as a deviation from its mean over the SL training lines; the validation normalized AUPRC selects (`SELECT`), and the score table goes to the benchmark harness, with two tables of the same weights on a replaced basal input (the fit lines' mean; another line) and, with a line term, the score with the line term in the line and with the model and the line term read in another line. With `model.head: decoupled` (SL protocol §16) the linear head has two parts with their own weights: the score on the reference input (`reference_line`, the `mean_input` control; without a basal mean token, so equal to `no_cells`, in a model whose lines all read their cells alone) and the line part; `stage_two.cross_line` adds a cross-line loss on the model's score and `model.pair_features` the pair-in-line features as a difference from the reference input; `head_parts` records the two weight vectors. With `model.head: centered` (SL protocol §17) the linear head gets a second weight vector `r`, from zero, on the pair's sum and product minus their mean over the SL training lines (`Data.training_lines`; `reference_line` gives that block of lines): the mean of the score over those lines is the `mean_input` control at every state of the weights, and `r` does not train in the frozen phase; `centered_detached` gives the gradient of that term to `r` alone.
- `embedding_queue`: A queue of `embedding` runs, one process for each listed GPU; a finished run is skipped, and `--shard I/N` splits one list between two containers.
- `conditional`: The legacy modular SL backbone (archived SL protocol `git show a2bdeca:docs/04-sl-ranking-protocol.md` §11, §12): the reader of a linear model config (the default linear expression model, or the buffer-aware reader with the partner block) fitted on the SL split's training side, the conditional score (B's predicted change when A is lost, read from each line's edited rows), its context-ablated version, a logistic head, the partner flag and the stage-one ceiling of two DepMap screens; also the score-table writer and the training rows that both SL models use.
- `pie_pass`: PIE's side of the PIE editor, in ``.venv-pie``: the PIE root's tables for the screened SL lines, the frozen PIE's predicted change after each lost gene, which the `pie_change` step of `gene_in_line` reads.
- `row_values`: Values of a benchmark row from the training rows alone, for the root-cause plan (SL protocol §20): the oriented continuous score of a row in its screen, the soft target of the pair loss (`stage_two.soft_target`) and the pair lookup (`model.pair_lookup`). No command of its own; `embedding` reads it.
- `second_order`: The second-order pair-channel caches of the SL model (`model.pair_channels` of `embedding`, SL protocol §19): GeneEffect residuals of the stage-one fit lines and the benchmark lines from the bridged linear model, a ridge on the mean Stack-Large cell embedding and the measured values (`residuals`); mechanism strata (`comb_paralog`, `comb_other`, `anchor`) and BH-FDR 0.05 reporter channels with a null-permutation check (`reporters_v2`); the contrastive natural-loss interaction model on 32 Stack-Large components (`natloss_v2`); the `comb_paralog` DNA partner loss gated by reporter essentiality (`dna_gated_v2`). `read_pair_channel` is the fail-closed read (split, fit lines, lines, pair keys).
- `gi_pretrain`: Second-order GI pretraining, Wave 1 (`hpc/run.sh sl-gi-pretrain`): the strict config, the manifest of every cache and checkpoint (split SHA-256, excluded lines, seed; `read_manifest` refuses a mismatch) and the step dispatch (`sources`, `relations`, `node_tables`, `static`, `context`).
- `gi_sources`: The `sources` step: every GI reader on the GeneEffect gene axis with one fixed 10% gene holdout, written to `<out>/gi_sources/` with one manifest.
- `pair_relations`: The `relations` step: the 13 pair relation columns (paralog, CORUM, STRING) and the 16-slot local neighbourhood of every benchmark and GI key (reporter slots, or STRING slots for the stage-one-free control).
- `gi_node_tables`: The `node_tables` step: one stage-one-only run per seed and its gene-level line table (expression, silenced flag, `D_hat_stack`, `V_1A(c) − V_1A(ref)`; centred on the 80 SL training lines), and the 64-PC gene PCA.
- `gi_static`: The `static` step: the static pair encoder on the GI heads of a variant (`s1`, `max`), the seed-0 gene-holdout run that sets the epoch count, the refit of each seed and its `z_pair` table of the benchmark, C1 and C2 keys. `s1_tables` step (`gi_sources.s1_tables`) and the variants `called` and `no_hap1` (GI-definition design §5.3): Head S1 without the HAP1 rows, or with a HAP1 pair's target at 0 unless the study calls a GI; the epoch count comes from a holdout of pairs, the gene holdout is telemetry.
- `gi_base_check`: A check with no training (GI-definition design §5.3): the rows of Head S1 that touch a holdout gene, scored by the pair head of a finished `sl-embedding` run on the reference input; Spearman, Pearson and the AUPRC of the SL tail for every row, the HAP1 rows and the other studies, on the full and the called target.
- `perturbseq_probe`: The K-562 Perturb-seq probe, with no SL training (GI-definition design §5.4): the response profiles of Replogle 2022 (`src/data/builders/gi_sources/replogle_k562.py`) against the GI map of Horlbeck 2018; linear and boosted-tree models on gene sources and pair relations, then with the response features, on a holdout of pairs and of genes, with a permuted-profile control and the measured GeneEffect as a diagnostic.
- `components`: The components table (GI-definition design §5.5): F_A, F_B and F_AB of the benchmark rows of the training lines from each screen's raw file (`src/data/builders/sl_components.py`), with its telemetry; the trainer reads it with `stage_two.screen_components` (the components head, `ScreenComponents` in `src/model/sl_second_order.py`)
- `components_agreement`: A report with no training (GI-definition design §5.6): how the SL score of finished runs follows the additive residual, the double value and the single values of the screens in the components table, apart for the lines kept out of the extra loss
- `gi_context`: The `context` step: the local-network context encoder on the cross-line deviation of the training lines' continuous GI (tail-Huber plus the cross-line rank loss, patient-grouped line holdout); `gi_reg_batch`, the GI loss of stage two's whole-model phase.
- `gi_shared`: Arm C of Wave 1: one stage one that trains GeneEffect, Head S1 and the context loss on the model's own gene encoder (no free per-gene offset), and its `z_pair` table (`model.second_order.shared`).
- `gene_in_line`: The gene-in-line caches of the SL model and its context-input tables (the `line_*` steps: Cellosaurus text, lineage): for each gene of the SL labels in each line, Tx1-3B's mean contextual embedding and the share of cells that hold the gene, and PIE's predicted change after the gene's loss in components fitted on the SL training lines.
- `paris`: Python port of PARIS (`third_party/paris`): random forests of each dependency gene's GeneEffect on the expression of the training-side lines; with `sl_split`, it scores the held-out rows of the multi-study SL benchmark (selected pair's importance, else 0), in shards that `--merge` joins.
- `slidr`: Python port of SLIdR (`third_party/slidr`): per lineage of the training-side lines, the rank-sum test of a gene's GeneEffect in the lines with a driver altered against the wild-type lines; it scores the held-out rows of the multi-study SL benchmark by the held line's lineage.
