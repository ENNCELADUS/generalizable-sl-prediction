# Running on the H20

Run from the repository root on an H20 container (the `hpc-execution` skill holds ports, Git-only sync and launch
rules). `hpc/run.sh` runs `.venv-tx1/bin/python` unless `PYTHON_BIN` names another; the PIE and stage-one commands run
`.venv-pie` (`hpc/pie/setup.sh`). `hpc/run.sh --help`
prints every command's arguments.

## Commands

See [stage one](#the-stage-one-model), [SL](#sl-benchmark-baselines) or
[the linear model](#the-linear-model-command) for examples.

GPU use, measured on 30838 in October 2026 (one H20 per job unless noted; SM is `nvidia-smi dmon`'s busy share):

| Command, job | Before | After | GPU while computing |
| --- | --- | --- | --- |
| `stage-one`, `film_linear_model_dE` for 3 epochs | 258 s; a training epoch 14.9 s, its validation ~14 s of pandas | 114 s; a training epoch 2.2 s (the first 22 s, compiling), validation 2.3 s | a step 2.0 ms, 1.6 ms of it on the GPU (was ~12 ms of launches against ~0.4 ms) |
| `stage-one`, a PIE-trunk arm (`direct_readout`) | 109 s an epoch | unchanged, eager (106 s compiled) | GPU-bound |
| `stage-one`, a full-panel arm (`film_dE_full`) | frame-mean pass 1058–1349 s; 134–163 s an epoch | pass 46–53 s; 151 s an epoch, streaming from the page cache | |
| `stage-one-queue`, four 3-epoch runs on one GPU | 417 s, one at a time | 227 s, two at a time | |
| `ladder-inputs --steps tx1`, row T1 | | unchanged | SM 96% mean, ≥85% in 1163 of 1211 s |

Validation scoring in one pass and the threaded frame-mean pass leave every number as it was; the CUDA-graph step,
fused AdamW and the masked dependency term move them at rounding level, so the stage-one rows trained before
2026-10-23 were rerun (`results/stage_one_architecture/`, `results/stage_one_linear_model_input/`).

Direct entry points, `python -m src.<module>` from the repository root (`.venv-tx1` unless noted):

| Module | Does | Documented in |
| --- | --- | --- |
| `experiments.prepare` | preparation alone, or growing the prepared root by new lines | [Extra single-cell lines](#extra-single-cell-lines) |
| `data.builders.build_extra_single_cell_sources`, `recount_extra_single_cell_sources`, `build_extra_single_cell_lines`, `plan_second_sources`, `build_cell_line_geneeffect_split` | the single-cell extras and the final split | [Extra single-cell lines](#extra-single-cell-lines) |
| `data.builders.cellosaurus_context`, `embed_protein_sources`; `data.gene_sources` | the stage-one context text and gene sources | [Stage-one inputs](#the-stage-one-inputs) |
| `data.builders.build_extra_bulk_lines`, `build_cell_line_geneeffect_226_split`, `build_sl_screen_benchmark`, `build_sl_study_benchmark`, `build_sl_split` | tracked membership files and benchmarks | their cards: [bulk lines](../docs/data/extra-bulk-lines-26q1.md), [226](../docs/data/cell-line-geneeffect-226.md), [SL benchmark](../docs/data/sl-benchmark-methods.md) |
| `data.builders.build_context_reference`, `build_state_programs` | the linear model's reference tables and pinned cell-state programs (on the Mac) | [context-generalization design](../docs/specs/history/2026-10-04-context-generalization-design.md), [noise-diagnosis design](../docs/specs/history/2026-10-12-noise-diagnosis-design.md) |
| `experiments.registry` | the experiment registry `results/registry.sqlite` (on the Mac): `build`, `update`, `verify`, `list`, `search`, `show`, `compare`, `metrics`, each with `--json` | [SL protocol](../docs/04-sl-ranking-protocol.md), `src/experiments/registry/__main__.py` |
| `data.builders.prepare_kinker_umi_h5ad`, `prepare_cell_line_atlas_raw_umi`, `build_exp13_esm2_universe` | the 226 benchmark's raw-UMI basal h5ad and ESM2 table | [226 card](../docs/data/cell-line-geneeffect-226.md), [Tx1 input record](../results/exp13_stage0/README.md) |

## The joint GeneEffect model

The joint GeneEffect model (STATE and a head; the commands `all`, `revision` and `test`) is removed. Its results stay
in the [GeneEffect protocol](../docs/03-geneeffect-protocol.md). Read its code and its run instructions with
`git show c15f2c9:<path>` (for example `hpc/README.md` and `src/experiments/joint/`).

## The Cilantro-SL harness

`hpc/cilantro/` runs the released Cilantro-SL code (phase 1 of
`docs/specs/history/2026-10-08-cilantro-sl-reproduction-design.md`) in its own environment,
`.venv-cilantro` (Python 3.9.20), not `.venv-tx1`; its scripts are plain files run by that
interpreter, not `src.*` modules. The released code is not tracked here. The H20 cannot reach
GitHub, so from the laptop, with clones at the pinned commits:

```bash
ssh -p 30838 root@10.15.171.204 'cd /2023533015/VCC_Project && git init -q third_party/cilantro_sl && git init -q third_party/geneformer_cilantro'
git -C <clone of kaileyhh/Cilantro-SL> push ssh://root@10.15.171.204:30838/2023533015/VCC_Project/third_party/cilantro_sl c674b55e6fb126b3630502fbe8eb8ab49c5c9bc8:refs/heads/pinned
git -C <clone of kaileyhh/geneformer> push ssh://root@10.15.171.204:30838/2023533015/VCC_Project/third_party/geneformer_cilantro 0e2bf2acbfdbc070a595d4ee66f5cda654dc624a:refs/heads/pinned
```

then on the H20 `git -C third_party/<name> checkout pinned` and `hpc/cilantro/setup.sh`, which checks
the commits, applies `official.patch` and `geneformer.patch`, builds the environment and fetches Geneformer from
ModelScope's copy, checked against the Hugging Face hashes. The four small official data files sit in `data/cilantro/official/`.

`hpc/cilantro/run.sh RUN_ID --dictionary gc95M|gc30M --benchmark [--gpus 0,1,2,3] [--procs-per-gpu 2]` runs
the released steps up to the deletion embeddings, then `benchmark.py` (below), for one run under
`outputs/cilantro_reproduction/RUN_ID/`. The deletion step runs one shard per process, `--procs-per-gpu` per GPU.
A step is skipped once its `done.json` exists, so rerunning the same RUN_ID resumes; `run.json` fixes the run's
settings at first launch. Logs are in `logs/<step>.log`.

The reproduction of the original paper also ran the released input, negative-sampling, stage-one and classifier
steps (each fold of the pair-holdout and gene-holdout splits as its own process, then a merge and conformal
prediction on fold 0) and a report. That code is removed; its outputs on the H20 stay. Read it with
`git show c15f2c9:<path>`: `hpc/cilantro/run.sh` (the mode without `--benchmark`), `generate_inputs.py`,
`sample_negatives.py`, `setup_input.py`, `pretrain.py`, `classify.py` and `report.py` under `hpc/cilantro/`.

The deletion, stage one and classifier steps run the harness's fast paths by default
(`hpc/cilantro/fast_perturb.py`, `fast_classifier.py`, `fast_core.py`): the released computation
with its per-gene process pools, repeated model loads, discarded forward passes and per-item data
loaders removed, byte-identical outputs (design §4.4). `perturb.py` takes `--released` to run the
released code instead. `hpc/cilantro/check_equivalence.py --reference <finished reproduction run> --out <dir>`
recomputes a few genes and one fold of stage one and the classifier both ways and compares them
(`equivalence.json`); run it after any change to the fast paths (2026-10-09, smoke run: five genes
byte-identical, two classifier folds and stage one equal in weights, losses, predictions,
probabilities, conformal p-values and RNG state; released deletion 464 s for the five genes against
97 s, released classifier epoch 4.3 s against 0.7 s on the smoke fold; 2026-10-10: the fold replay
leaves every RNG where a trained fold does, and the fold-per-process classifier reproduces the smoke
run's sequential weights, test scores, metrics pickle and conformal outputs for all ten folds,
`outputs/cilantro_reproduction/check_fold_parallel_smoke40/`). A run interrupted on the released
path resumes on the fast path unchanged: the gene files are the same, and `perturb.py` first
removes any gene whose files are incomplete.

`hpc/cilantro/run.sh RUN_ID --dictionary gc95M --benchmark` runs Cilantro-SL on the multi-study SL benchmark
(`benchmark_gc95M`, 2026-11-05). The token set is the 500 HVGs and the benchmark's genes (18,729 genes) in place of
the SynLethDB genes, and only the SL split's lines are tokenized (1,144). The released deletion step runs as above
(about 4 h on four H20s). Then `benchmark.py` refits the released stage one, with the released settings, on the
rows of the split's single-cell training and bulk labelled lines that have GeneEffect. It trains the released classifier on
the training lines' genetic pairs, with each line's own label (SL when half or more of its rows are SL). It writes the SL
probability of each held-out (line, pair) to `benchmark/scores.parquet`. A pair whose genes are not both in the line's
top 2,048 tokens gets the median score of the covered held-out rows, so these pairs tie. `--gene-subset 200 --epochs 2`
makes a smoke run (`benchmark_smoke`, 5 min).
`mean_input.py` gives the control of the "recall: own − mean input" column: the saved stage one and classifier score
each held-out row again with each gene's deletion embedding replaced by its mean over the fit lines
(`benchmark/scores_mean_input.parquet`). It also scores the own input again and stops if the covered rows differ from
`benchmark/scores.parquet`; `benchmark/mean_input.json` records the largest score difference.

```bash
.venv-cilantro/bin/python hpc/cilantro/mean_input.py --run-dir outputs/cilantro_reproduction/benchmark_gc95M
```

The port's coverage report (step 0) was `src/experiments/historical/cilantro_coverage.py` (removed; `git show a313239:<path>`).

## The PIE harness

PIE (Arc Institute, [ArcInstitute/pie](https://github.com/ArcInstitute/pie)) is vendored and tracked in
`third_party/pie/` at `21a526a` ([VENDORED.md](../third_party/pie/VENDORED.md); CC BY-NC-SA 4.0, which our additions
there share), so it arrives with `git pull`. It runs in its own environment, `.venv-pie` (Python 3.12, `torch==2.10.0`
from the cu128 index, pandas 3), built from PIE's `uv.lock` by `hpc/pie/setup.sh`, which ends with a CUDA check (a
bf16 matmul and scaled-dot-product attention on `cuda:0`; the cu128 wheels run on the H20's driver 550, CUDA 12.4, through
minor-version compatibility). PIE's own tests run from its directory (814 passed on the H20, 2026-10-16):
`(cd third_party/pie && ../../.venv-pie/bin/python -m pytest tests -q -p no:cacheprovider)`.

`hpc/run.sh pie-reproduce --run-id ID [--device cuda] [--steps fetch,download,evaluate,compare]` is Task 1 of the
[stage-one design](../docs/specs/history/2026-10-16-pie-geneeffect-ladder-design.md): PIE's released checkpoints
(`PIE_replogle_xdataset` on Replogle `test_seen` and `test_unseen`, the four `PIE_replogle_wdataset` folds on
`unseen_ctx`) re-scored by the vendored code and compared with the metric files released with them. It exports
`PIE_DATA_ROOT=data/pie` and `PIE_CACHE_DIR=data/pie/cache` and, unless set, `HF_ENDPOINT=https://hf-mirror.com`;
the runner sets `PIE_RUNS_ROOT` to the run's `runs/`. Steps, each skipped once its outputs exist (rerun the same id to
resume): `fetch` (checkpoints and released tables at pinned revisions into `data/pie/released/`), `download` (every split,
dataset and source the checkpoints pin, through PIE's resolver, each retried up to 100 times with backoff: the H20's
connections to hf-mirror's CDN redirect drop for minutes at a time), `evaluate`
(`pie.evaluate.run_eval` per target, from the target's run directory so the checkpoints' legacy relative paths
`data/splits/…` and `data/sources/aliases.yaml` map to PIE's Hugging Face copies, as PIE intends), `compare`
(`comparison.csv`, `granular_comparison.csv`, `results.md`). Evaluation reads the data config saved in each
checkpoint and rebuilds same-perturbation evidence from its training data, so `download` fetches every dataset and
source the checkpoints pin (all five cross-dataset training sets; `ncbi_text` alone is 43 GB) into
`data/pie/hf/`; PIE checks each array against its `meta.json` SHA-256. Output: `outputs/pie_reproduction/<id>/`
(`run.json` with pins, environment and step times).

## The stage-one inputs

Task 2 of the stage-one design ([GeneEffect protocol §7](../docs/03-geneeffect-protocol.md#7-stage-one-inputs),
[data card](../docs/data/ladder-inputs.md)) writes under `data/geneeffect_joint/v2/ladder/` from
`configs/stage_one/ladder_inputs.yaml`. Every step skips what exists, so a rerun resumes; shards on one host share the
reference pass and `run.json` through a lock file (`pie/.lock`). Launch each with `setsid nohup … > outputs/launches/<name>.log 2>&1 < /dev/null &`.

```bash
CFG=configs/stage_one/ladder_inputs.yaml
OMP_NUM_THREADS=32 hpc/run.sh ladder-inputs $CFG --steps lines,cells,mean,programs,summaries   # CPU, ~20 min
CUDA_VISIBLE_DEVICES=$i hpc/run.sh ladder-inputs $CFG --steps tx1 --shard $i/4            # one per GPU, ~7 cells/s each
SRC=data/pie/hf/datasets/arcinstitute/pie_sources/cb1aaa4e7655605bdc70a9bd77bbd62016b8c7d7
OUT=data/geneeffect_joint/v2/ladder/gene_sources
hpc/run.sh gene-sources proteins --pie-sources $SRC --out $OUT/protein                    # .venv-pie, CPU
hpc/run.sh gene-sources afdb --afdb-dir data/afdb --out $OUT/protein                      # EBI FTP, 5.2 GB
CUDA_VISIBLE_DEVICES=0 hpc/run.sh gene-sources esm --out $OUT/protein                       # ESM C, ESM3 (afdb.json), 1 GPU
hpc/run.sh gene-sources align --genes data/geneeffect_joint/v2/ladder/genes.parquet --pie-sources $SRC \
  --protein $OUT/protein --gene2vec data/cilantro/official/gene2vec_embs.pt \
  --gene-names data/cilantro/geneformer/geneformer/gene_dictionaries_30m/gene_name_id_dict_gc30M.pkl --out $OUT
hpc/run.sh pie-precompute $CFG --steps rescore                                            # 1 GPU
CUDA_VISIBLE_DEVICES=$i hpc/run.sh pie-precompute $CFG --steps pilot --shard $i/N         # then --steps basis: pilot/pilot.md
CUDA_VISIBLE_DEVICES=$i hpc/run.sh pie-precompute $CFG --steps full --shard $i/N          # after pilot.md is read
hpc/run.sh pie-precompute $CFG --steps assemble
```

The ESM steps run in `ESM_PYTHON` (default the H20's
`/2023533015/ppi-mutation-ddg/.venv`, `esm` 3.2.1) with `ESM_HF_HOME` (default `/2023533015/.cache/huggingface`) offline;
`hpc/esm/setup.sh` builds an own `.venv-esm` should that environment go. The Cellosaurus text is built on the Mac
(`uv run --isolated --no-project --python 3.12 --with-editable 'third_party/pie[sources]' python -m
src.data.builders.cellosaurus_context --out DIR`, with `OPENAI_API_KEY` and optionally `OPENAI_BASE_URL` set on that
command line only; a SOCKS `ALL_PROXY` in the shell needs `--with socksio`) and copied to `ladder/context_text/` with a
SHA-256 check.

## The stage-one model

Task 3 of the stage-one design ([GeneEffect protocol §8](../docs/03-geneeffect-protocol.md#8-stage-one-model)) trains the
architecture arms on the ladder inputs, one config per run under `configs/stage_one/architecture/`. Training, the
queue and the report run in `.venv-pie` (re-sync it after a pull that changes `third_party/pie/uv.lock`:
`hpc/pie/setup.sh` syncs the `geneeffect` group, scikit-learn, which the project scorer reads); the linear model reference runs
in the project environment. A run directory is `outputs/stage_one/<task>/<config stem>[__fold<K>]/` (`--run-id`
overrides the stem); a run whose `row.json` exists is skipped, an interrupted one resumes from `last.pt`, and a run
directory refuses another config.

```bash
A=configs/stage_one/architecture
.venv-pie/bin/python -c "import src.eval.accuracy, src.eval.metrics, src.linear_model.targets"   # import check
hpc/run.sh stage-one-linear-model $A/linear_model_reference.yaml --run-id linear_model_reference_seed0        # CPU; components_reader needs it
CUDA_VISIBLE_DEVICES=0 hpc/run.sh stage-one $A/film_dH.yaml [--fold K]                    # one run, 1 GPU
setsid nohup hpc/run.sh stage-one-queue --gpus 0,1,2,3,0,1,2,3 --folds main,0,1,2,3,4 $A/*.yaml \
  > outputs/launches/stage_one_3a.log 2>&1 < /dev/null &   # two runs per GPU; skips linear_model_reference and report_3a
CUDA_VISIBLE_DEVICES=0 hpc/run.sh stage-one-report $A/report_3a.yaml                      # results.md; the dH ridge on 1 GPU
P=configs/stage_one/linear_model_input   # GeneEffect protocol §8's linear model input
setsid nohup hpc/run.sh stage-one-queue --gpus 0,1,2,3,0,1,2,3 --folds main,0,1,2,3,4 $P/*.yaml \
  > outputs/launches/stage_one_linear_model_input.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=0 hpc/run.sh stage-one-report $P/report_linear_model_input.yaml
G=configs/stage_one/gene_reader   # GeneEffect protocol §8's per-gene reader
OMP_NUM_THREADS=32 hpc/run.sh stage-one-linear-model $G/linear_model_reference.yaml --run-id linear_model_reference_20261113
setsid nohup hpc/run.sh stage-one-queue --gpus 0,1,2,3,0,1,2,3 --folds main,0,1,2,3,4 $G/*gene_reader*.yaml \
  > outputs/launches/stage_one_gene_reader.log 2>&1 < /dev/null &
CUDA_VISIBLE_DEVICES=0 hpc/run.sh stage-one-report $G/report_gene_reader.yaml
```

Each run holds its delta on the GPU in bf16 (ΔH is 28 GB, ΔE 19 GB), copied by gene chunk from the memory-mapped
fp32 file. A run peaks at about 21 GB on ΔE, 30 GB on ΔH and 35 GB on ΔH with the multi-encoder, so two share an
H20 and three ΔH runs do not; listing a GPU twice in `--gpus` runs two jobs on it. A training step is a few ms of
kernel launches, so a lone run leaves its GPU mostly idle through setup, validation and the final writes; a second
run fills them. Without a PIE trunk the step runs as CUDA graphs (`torch.compile`, `reduce-overhead`) on the block
gathered before it, and the first epoch carries the compilation (about 20 s, a few once the inductor cache under
`/tmp` holds it); a trunk arm trains eager. The exceptions are `film_dE_full` and `multi_dE_full`, which stream the
full-panel predicted change (~311 GB under `pie/full/`) from its memory maps every epoch: they want it in the host
page cache (1.5 TB on the H20; the frame-mean pass at their start fills it), and each epoch's `epoch_seconds` in the
log shows whether they read from memory (about 1–1.5 min) or from disk. The queue logs each run to `outputs/stage_one/<task>/logs/<run>.log`, where the
epoch-0 line (before any update) shows validation within-gene R² equal to the base row's in the report, and the
base's per-line residual Spearman, the selector (GeneEffect protocol §4).

## SL benchmark baselines

Stage one and stage two are separate (decision 2026-11-04). The stage-one benchmark keeps the final split. Since
2026-11-12, stage two reads the SL backbone's GeneEffect table, fitted without the SL held-out lines (below).
`configs/sl/benchmark_auprc_selection.yaml` is the harness config of every run below under the selection
rule of 2026-12-02; `configs/sl/benchmark_basal_input.yaml` is the one of the basal input gate (SL protocol §7);
`configs/sl/benchmark_cell_embedding.yaml` is the one of the cell-embedding representation comparison (SL protocol §8)
and `configs/sl/benchmark_fusion.yaml` the one of the fusion study (SL protocol §9).
The harness compares arms by the mean of the four validation metrics (Tables 5 and 8 of its report, SL protocol
§3). The harness configs of the earlier studies are removed; read one with
`git show c15f2c9:configs/sl/<name>.yaml`.

`sl-conditional` (`src.experiments.sl.conditional`, archived SL protocol `git show a2bdeca:docs/04-sl-ranking-protocol.md` §11 and §12) is the legacy modular SL backbone. It fits
the reader of its linear model config on the SL split's training side (training lines out of fold) and writes
`predictions.parquet` (GeneEffect of every SL line), `scores/{conditional,conditional_ablated,head,head_ablated}.parquet`
(with the columns `covered` and `partner`), `metrics.json` and `results.md` (stage-one metrics beside the ceiling of
two DepMap screens of one line, the head's penalties) to `outputs/sl/conditional/<run id>/`.
`configs/sl/conditional.yaml` reads the default linear expression model (round zero); `configs/sl/conditional_buffer.yaml`
reads the buffer-aware reader (the partner block added). The terms come from each line's edited rows; a full run
queries each line and each lost gene once.

`sl-pie-pass` (`src.experiments.sl.pie_pass`, `.venv-pie`, archived SL protocol `git show a2bdeca:docs/04-sl-ranking-protocol.md` §14) writes PIE's predicted profile changes.
`configs/sl/pie_editor.yaml` names the PIE root (`data/sl_pie/v1`, not the ladder root). The pass's steps: `tables`
writes `lines.parquet`, `genes.parquet` and `mean/pie_input.parquet` for the 86 screened SL lines from the ladder's cell
files (the panel is the reader's 6,523 expression genes); `pass` writes PIE's predicted change of every screened line
after each lost gene, `pie/change/<gene>.npy` (lines x panel, float16), one process per GPU with `--shard I/4`. Each
step records into `pie/run.json`. The `pie_change` step of `sl-gene-in-line` reads the changes. The context text of
the SL split's lines is built on the Mac (`src.data.builders.cellosaurus_context --split
configs/benchmarks/cell_line_sl_split.json`, with `--cellosaurus-release` set to the release the API serves) and
copied to `data/sl_pie/v1/context_text/` with a SHA-256 check. The editor that scored the changes, and the steps
`measured`, `rescore` and `own_task`, are removed (`git show c15f2c9:src/experiments/sl/pie_editor.py`).

```bash
hpc/run.sh sl-pie-pass configs/sl/pie_editor.yaml --steps tables
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=8 setsid nohup hpc/run.sh sl-pie-pass \
  configs/sl/pie_editor.yaml --steps pass --shard $i/4 > outputs/launches/sl_pie_pass_$i.log 2>&1 < /dev/null & done
```

`sl-baselines` (`src.experiments.sl.benchmark_baselines`) reads the multi-study SL benchmark's labels, the SL split
and the backbone's GeneEffect table ([benchmark methods](../docs/data/sl-benchmark-methods.md)). It scores each validation and test
list with pair identity, pan-essentiality, the predicted and the measured GeneEffect (a reference, on lines with
GeneEffect only). It also scores the training lists, in sample and for all pairs only, with every scorer whose table
covers them (Table 1's Training column). It writes `scores.parquet`, `lists.csv`, `lines.csv`, `summary.csv` (normalized AUPRC, AUROC, and recall and NDCG in the top 10% of every row, row set and line group), `metrics.json` and `results.md` to
`outputs/sl/benchmark_baselines/<run id>/`. The harness pools scores by split, condition, study, line and scorer in `lists.csv`.
The headline uses genetic pools with both classes. Average studies within each line, then average lines equally.
The `pools` field in `metrics.json` counts the pools by split and condition. Only `scores.parquet` keeps the
original screen and design for each row. Table 3 applies each pair subset before ranking within a pool. It includes
a seen pair (the same study labelled it in a training line) whose label agrees with the
majority of those labels, a seen pair whose label differs, and a new pair whose genes the training rows have. The
labels as the score (the ceiling) and a seeded random score (about 0.10) check the code. Table 3 also gives
subsets. Four of them read no label of the held-out line: the seen pairs, and the seen pairs that no, some or
every training line of the study called SL (inside the first and the last the training SL fraction is constant).
Two more: the partner pairs (the `partner` column of a score table) and the rows where no gene of the pair is a
dependency alone (measured GeneEffect at or above −0.5). Table 5 gives the per-line difference of each (scorer,
control) pair in the config's `paired_differences`, with the same line bootstrap.

```bash
OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 nohup hpc/run.sh sl-conditional configs/sl/conditional.yaml \
  --run-id conditional_seed0 > outputs/launches/conditional_seed0.log 2>&1 &
# the buffer-aware reader (archived SL protocol §12)
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 nohup hpc/run.sh sl-conditional configs/sl/conditional_buffer.yaml \
  --run-id conditional_buffer_seed0 > outputs/launches/conditional_buffer_seed0.log 2>&1 &
```

The gene-knowledge, cell-set model (SL protocol §5) is one run on one GPU: `sl-embedding` pretrains the model on the
GeneEffect of the lines without an SL label, trains the pair head on its gene-in-line embeddings, then the whole
model, and writes `scores/embedding.parquet`, `predictions.parquet`, `metrics.json` and `results.md` under
`outputs/sl/embedding/<run id>/`. It also writes the basal-input controls, the same weights with each line's input
replaced: `scores/embedding_mean_input.parquet` (the fit lines' mean input, no cells: the context-ablated row) and
`scores/embedding_other_line.parquet` (another line's input). It reads the gene sources of the stage-one inputs (`ladder/gene_sources/`) and the
cache of every cell's embedding (`cell_embeddings`: Tx1's, or CellNet's), and stops if a line with cells is not in it. Two inputs are built first when they are
absent: the three gene sources (function text, ESM C, STRING space; `--sources` leaves out ESM3 and Gene2vec) and the
Tx1 cache of the SL split's lines that the stage-one inputs did not embed (`--tx1-split`; `--tx1-kinds real` leaves
out the count-shuffled cells). The harness then scores the model's table beside the baselines:

```bash
SRC=data/pie/hf/datasets/arcinstitute/pie_sources/cb1aaa4e7655605bdc70a9bd77bbd62016b8c7d7
OUT=data/geneeffect_joint/v2/ladder/gene_sources
hpc/run.sh gene-sources proteins --pie-sources $SRC --out $OUT/protein                     # .venv-pie, CPU
CUDA_VISIBLE_DEVICES=0 HF_HOME=/2023533015/.cache/huggingface HF_HUB_OFFLINE=1 \
  /2023533015/ppi-mutation-ddg/.venv/bin/python -m src.data.builders.embed_protein_sources --steps esmc --out $OUT/protein
hpc/run.sh gene-sources align --genes data/geneeffect_joint/v2/ladder/genes.parquet --pie-sources $SRC \
  --protein $OUT/protein --gene2vec data/cilantro/official/gene2vec_embs.pt \
  --gene-names data/cilantro/geneformer/geneformer/gene_dictionaries_30m/gene_name_id_dict_gc30M.pkl --out $OUT \
  --sources gene_text,esmc_600m,string_space
for i in 0 1 2 3; do                                                                        # ~7 cells/s on one GPU
  CUDA_VISIBLE_DEVICES=$i setsid nohup hpc/run.sh ladder-inputs configs/stage_one/ladder_inputs.yaml --steps tx1 \
    --shard $i/4 --tx1-split configs/benchmarks/cell_line_sl_split.json --tx1-kinds real \
    > outputs/launches/tx1_sl_split_$i.log 2>&1 < /dev/null &
done
CUDA_VISIBLE_DEVICES=0 setsid nohup hpc/run.sh sl-embedding configs/sl/embedding.yaml --run-id embedding_seed0 \
  > outputs/launches/embedding_seed0.log 2>&1 < /dev/null &
# the same model with CellNet's cell embeddings: CellNet's clone (weights by Git LFS, or from
# media.githubusercontent.com, checked against its SHA256SUMS) and timm 1.0.22 beside the project environment
CN=data/models/cellnet
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i PYTHONPATH=$CN/CellNet:$CN/site:. setsid nohup .venv-tx1/bin/python hpc/cellnet/embed_lines.py \
    --release $CN/CellNet --split configs/benchmarks/cell_line_sl_split.json \
    --raw data/sl_dependency_v0/processed/basal_raw_umi --out data/cellnet_basal_embeddings/v1 --shard $i/4 \
    > outputs/launches/cellnet_embed_$i.log 2>&1 < /dev/null &
done
CUDA_VISIBLE_DEVICES=2 setsid nohup hpc/run.sh sl-embedding configs/sl/embedding_cellnet.yaml \
  --run-id embedding_cellnet_seed0 > outputs/launches/embedding_cellnet_seed0.log 2>&1 < /dev/null &
# the same model without its basal cell tokens (needs no Tx1 cache)
CUDA_VISIBLE_DEVICES=1 setsid nohup hpc/run.sh sl-embedding configs/sl/embedding_mean_token.yaml \
  --run-id embedding_mean_token_seed0 > outputs/launches/embedding_mean_token_seed0.log 2>&1 < /dev/null &
```

`sl-gene-in-line` (`src.experiments.sl.gene_in_line`) writes the gene-in-line caches of the line term
([card](../docs/data/gene-in-line-features.md)) under `data/sl_gene_in_line/v1/`: `tx1_gene` (Tx1-3B's mean
contextual embedding of each gene and the share of cells that hold it, at most 256 cells of each SL line, one process
for each GPU) and `pie_change` (PIE's predicted changes from `sl-pie-pass`, in 64 components fitted on the SL
training lines, CPU). Each call runs one step. `tx1_gene` skips a line whose file exists; `pie_change` writes every
line again when one line's file is missing (one basis for all lines):

```bash
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$i setsid nohup hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps tx1_gene \
    --shard $i/4 > outputs/launches/gene_in_line_tx1_$i.log 2>&1 < /dev/null &
done
hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps pie_change
```

The study of the direct GeneEffect target and the line term (SL protocol §5; full history at `git show a2bdeca:docs/04-sl-ranking-protocol.md` §19) is four `sl-embedding` runs, one GPU
each, then the harness. A config with a `line_term` section also writes `scores/embedding_line_term.parquet` (the
model's own score in the line plus the line term) and `scores/embedding_line_term_other_line.parquet` (the model and
the line term read in another line). The run ids end in `_seed0_v2`: the `_seed0` runs of 2026-11-20 added the
line term to the pair score on the mean input.
`embedding_direct_pie_change` and `embedding_direct_tx1_gene` read the caches above, so those caches come first:

```bash
i=0
for NAME in embedding_direct embedding_direct_mean_token embedding_direct_pie_change embedding_direct_tx1_gene; do
  CUDA_VISIBLE_DEVICES=$i setsid nohup hpc/run.sh sl-embedding configs/sl/$NAME.yaml --run-id ${NAME}_seed0_v2 \
    > outputs/launches/${NAME}_seed0_v2.log 2>&1 < /dev/null &
  i=$((i + 1))
done
```

The study of the cross-line loss and the local gene-in-line data (SL protocol §5; history `a2bdeca` §20) is seven CPU cache steps, then five
`sl-embedding` runs (one GPU each). With
`eval.other_lines: N` a run writes one score table for each other line (`embedding_other_line.parquet`,
`embedding_other_line_2.parquet`, ...; the same for `embedding_line_term_other_line`). `cross_line_wide` and
`cross_line_depmap_dna` read the new caches, so the caches come first:

```bash
for STEP in wide_expression cell_spread paralog_buffer complex_buffer partner_low depmap_mutation depmap_copy_number; do
  OMP_NUM_THREADS=16 hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps $STEP
done
i=0
for NAME in cross_line_frozen cross_line_joint cross_line_genes_input cross_line_wide cross_line_depmap_dna; do
  CUDA_VISIBLE_DEVICES=$((i % 4)) setsid nohup hpc/run.sh sl-embedding configs/sl/$NAME.yaml --run-id ${NAME}_seed0 \
    > outputs/launches/${NAME}_seed0.log 2>&1 < /dev/null &
  i=$((i + 1))
done
```

The rows of the 2026-11-25 context study (SL protocol §5; history `a2bdeca` §21) are the wide row on the v2 caches (`cross_line_wide_v2`), then that row with one change
each: the bulk-RNA training lines (`cross_line_80_lines`), the wide basal mean token (`cross_line_wide_token`) and the
pair-in-line features (`cross_line_pair_in_line`). The cache root is `data/sl_gene_in_line/v2` since 2026-11-25
(each gene's 10th percentile is over the SL training lines that measure it); `v1` keeps the caches of the earlier
runs, and `tx1_gene` and `pie_change` of `v2` are links to `v1`. The CPU cache steps also write the split file's
bulk-only lines with a labelled row (bulk RNA mapped onto the pseudo-bulk; `bulk_expression` in the config). The
seven CPU caches first, then four `sl-embedding` runs and the harness:

```bash
mkdir -p data/sl_gene_in_line/v2
for STEP in tx1_gene pie_change; do ln -sfn ../v1/$STEP data/sl_gene_in_line/v2/$STEP; done
for STEP in wide_expression cell_spread paralog_buffer complex_buffer partner_low depmap_mutation depmap_copy_number; do
  OMP_NUM_THREADS=16 hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps $STEP
done
i=0
for NAME in cross_line_wide_v2 cross_line_80_lines cross_line_wide_token cross_line_pair_in_line; do
  CUDA_VISIBLE_DEVICES=$i setsid nohup hpc/run.sh sl-embedding configs/sl/$NAME.yaml --run-id ${NAME}_seed0 \
    > outputs/launches/${NAME}_seed0.log 2>&1 < /dev/null &
  i=$((i + 1))
done
```

Since 2026-12-01 the bulk-RNA training lines are default (SL protocol §5). The default model is the model of
§19 with these lines; its run needs the Tx1-3B cell cache and no gene-in-line cache:

```bash
CUDA_VISIBLE_DEVICES=0 setsid nohup hpc/run.sh sl-embedding configs/sl/embedding_direct_bulk_lines.yaml \
  --run-id embedding_direct_bulk_lines_seed0 > outputs/launches/embedding_direct_bulk_lines_seed0.log 2>&1 < /dev/null &
```

The head study and the context input study (SL protocol §5–§6,
[design](../docs/specs/history/2026-12-01-line-context-inputs-design.md) §8 to §10) run on a branch worktree of the H20
(`/2023533015/VCC_Project_line_context`, with links to the shared `data`, `outputs` and environments) when the
shared checkout must stay on `main`. First the CPU steps: the context-input tables, and the two DepMap caches for
every line of the split file (a gene-level context input is read for stage one's fit lines too):

```bash
for STEP in line_lineage depmap_mutation depmap_copy_number; do
  OMP_NUM_THREADS=16 hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps $STEP
done
```

Then the head study: twelve trainings, one for each GPU at a time, and the harness. With two containers, give
both the same list, `--shard 0/2` in one and `--shard 1/2` in the other:

```bash
setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 configs/sl/head_*.yaml \
  configs/sl/embedding_direct_bulk_lines.yaml > outputs/launches/head_study_queue.log 2>&1 < /dev/null &
```

The head study chose the linear head (`configs/sl/head_linear.yaml`), the default model until 2026-12-06 (the
default is now Unified multitask Stack-Large LoRA (`unified_u1`), SL protocol §26; its launch is near the end of
this file). The input arms are
that config with one more input: the text and the lineage with five merge layers, mutations and copy number with
two, then the seven context sources ([card](../docs/data/gene-in-line-features.md)). Their caches first (CPU, except the
text encoder, which uses a GPU when there is one; `Qwen/Qwen3-Embedding-8B` is in
`HF_HOME=/2023533015/.cache/huggingface`, see "One text encoder" below), then the trainings, three for each GPU, and the harness:

```bash
HF_HOME=/2023533015/.cache/huggingface HF_HUB_OFFLINE=1 hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml \
  --steps line_cellosaurus_text
for STEP in line_dna_signatures line_rppa line_metabolites line_mirna line_histone protein_abundance \
    promoter_methylation; do
  OMP_NUM_THREADS=16 hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps $STEP
done
setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3,0,1,2,3,0,1,2,3 configs/sl/context_text_*.yaml \
  configs/sl/lineage_*.yaml configs/sl/depmap_mutation_*.yaml configs/sl/depmap_copy_number_*.yaml \
  configs/sl/*_gate.yaml configs/sl/protein_abundance_add.yaml configs/sl/promoter_methylation_add.yaml \
  > outputs/launches/line_context_queue.log 2>&1 < /dev/null &
hpc/run.sh sl-embedding-queue --gpus 0,1 --seed 1 configs/sl/head_linear.yaml configs/sl/protein_abundance_add.yaml
```

The text of each line is built on the Mac without a key (`... -m src.data.builders.cellosaurus_context --out DIR
--split SPLIT --texts-only`, as the Cellosaurus text above) and copied to
`data/geneeffect_joint/v2/ladder/context_descriptions.json` with a SHA-256 check.

Each run's log is `outputs/sl/embedding/logs/<run id>.log`. A training under one seed gives the same numbers again on
this host (the default trained two times on 2026-12-01: every metric equal), so the spread between trainings is read
from a second seed: `hpc/run.sh sl-embedding-queue --gpus 0 --seed 1 CONFIG`.

**One text encoder** (SL protocol §6): the two texts the model reads come from one open encoder,
`Qwen/Qwen3-Embedding-8B` (Apache-2.0, 15 GB; through the mirror into `HF_HOME=/2023533015/.cache/huggingface`; the
mirror answers 429 at times, so try again). The context text of the five text arms is its table; the arm
`configs/sl/text_qwen3.yaml` reads the gene text from it also. One GPU for the two encodings (16 GB), then the gene
axis (CPU), then the trainings.

```bash
export HF_HOME=/2023533015/.cache/huggingface HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0
SRC=data/pie/hf/datasets/arcinstitute/pie_sources/cb1aaa4e7655605bdc70a9bd77bbd62016b8c7d7
OUT=data/geneeffect_joint/v2/ladder/gene_sources
hpc/run.sh sl-gene-in-line configs/sl/gene_in_line.yaml --steps line_cellosaurus_text
hpc/run.sh gene-sources text --texts $SRC/gene_text/descriptions.json --source gene_text \
  --model Qwen/Qwen3-Embedding-8B --revision 1d8ad4ca9b3dd8059ad90a75d4983776a23d44af \
  --max-tokens 8192 --batch 16 --out data/pie/qwen3_sources/gene_text
hpc/run.sh gene-sources align --genes data/geneeffect_joint/v2/ladder/genes.parquet \
  --pie-sources data/pie/qwen3_sources --protein $OUT/protein --gene2vec data/cilantro/official/gene2vec_embs.pt \
  --gene-names data/cilantro/geneformer/geneformer/gene_dictionaries_30m/gene_name_id_dict_gc30M.pkl \
  --out ${OUT}_qwen3 --sources gene_text
hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --tag auprc configs/sl/context_text_*.yaml configs/sl/text_qwen3.yaml
```

**Every variant under the selection rule of 2026-12-02** (the validation normalized AUPRC, SL protocol §3): each
`sl_embedding` config trained again as `<config>_seed0_auprc`, one half of the list in each container, then the
earlier logistic-regression model, then one harness run for every variant and every published baseline. Put each
launch in its own `ssh` command with all three streams of the whole command redirected, or the `ssh` does not
return.

```bash
CONFIGS=$(grep -l "kind: sl_embedding" configs/sl/*.yaml | sort | tr "\n" " ")
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --shard 0/2 --tag auprc $CONFIGS) \
  > outputs/launches/sl_embedding_auprc_shard0.log 2>&1 < /dev/null &      # port 30838; --shard 1/2 on port 30757
OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 hpc/run.sh sl-conditional configs/sl/conditional_buffer.yaml \
  --run-id conditional_buffer_seed0_auprc
hpc/run.sh sl-baselines configs/sl/benchmark_auprc_selection.yaml --run-id benchmark_auprc_selection_seed0
```

The basal input gate (SL protocol §7): the default trained again, the arm that drops the basal mean token at a
rate of 0.5 (`cells.mean_token_dropout`) and three arms on the 44 single-cell training lines, each with the
control `scores/embedding_no_cells.parquet` (the run scored without its cells), then their harness:

```bash
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --tag basal \
  configs/sl/head_linear.yaml configs/sl/basal_*.yaml) > outputs/launches/sl_embedding_basal.log 2>&1 < /dev/null &
hpc/run.sh sl-baselines configs/sl/benchmark_basal_input.yaml --run-id benchmark_basal_input_seed0
```

The cell-embedding representation comparison (SL protocol §8), on the 44 single-cell training lines: the basal mean
token alone, the mean cell embedding alone, soft subgroups of the cell embeddings alone (`cells.subgroups`; it also
writes the control `scores/embedding_pooled_cells.parquet`) and the raw cells through the narrow readout, then their
harness. The soft subgroups read `hvg.npy` beside each line's `embeddings.npy` in the cell cache:

```bash
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --tag cellemb \
  configs/sl/basal_sc_lines_mean_token.yaml configs/sl/cell_embedding_mean.yaml \
  configs/sl/cell_embedding_subgroups.yaml configs/sl/basal_sc_lines_cells.yaml) \
  > outputs/launches/sl_embedding_cellemb.log 2>&1 < /dev/null &
hpc/run.sh sl-baselines configs/sl/benchmark_cell_embedding.yaml --run-id benchmark_cell_embedding_seed0
```

The fusion study (SL protocol §9), on the 80 training lines. First the cell-embedding cache of the bulk-only lines
(`data/tx1_basal_embeddings/v2_bulk/real`: Tx1-3B on 32 pseudo-cells drawn from each line's DepMap TPM; one process
for each GPU; a line in the cache is skipped; the last shard to end writes `report.json`, the check against the
single-cell embeddings of the same lines), then the default and six fusions on each of two backbones, then their
harness:

```bash
for i in 0 1 2 3; do (CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=8 setsid nohup hpc/run.sh sl-gene-in-line \
  configs/sl/gene_in_line.yaml --steps bulk_tx1 --shard $i/4) > outputs/launches/bulk_tx1_shard$i.log 2>&1 < /dev/null & done
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --tag fusion \
  configs/sl/head_linear.yaml configs/sl/fusion_*.yaml) > outputs/launches/sl_embedding_fusion.log 2>&1 < /dev/null &
hpc/run.sh sl-baselines configs/sl/benchmark_fusion.yaml --run-id benchmark_fusion_seed0
```

The knowledge stream (SL protocol §11), seven arms on the default, one for each GPU of the two containers, then
their harness (CPU, on one port). The adapter and the bilinear arm have the tag `knowledge`; the five arms that read
the block `ContextRead` were trained again with the block of SL protocol §12 and have the tag `review`:

```bash
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --tag knowledge configs/sl/knowledge_adapter.yaml \
  configs/sl/knowledge_bilinear.yaml > outputs/launches/sl_embedding_knowledge.log 2>&1 < /dev/null &)
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --tag review configs/sl/knowledge_*attention*.yaml \
  > outputs/launches/sl_embedding_review_block.log 2>&1 < /dev/null &)
hpc/run.sh sl-baselines configs/sl/benchmark_knowledge.yaml --run-id benchmark_knowledge_seed0_review
# seeds 1 and 2 of two arms (--tag knowledge for the adapter, --tag review for attention), then the three seeds
# against the default's (CPU)
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0 --seed 1 --tag review configs/sl/knowledge_attention.yaml \
  > outputs/launches/sl_embedding_review_attention_seed1.log 2>&1 < /dev/null &)
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_knowledge.yaml --run-id late_fusion_knowledge_seeds012_review
```

The training review (SL protocol §12): the default with a gradient norm limit, and with the limit and the input norm,
at seeds 0 to 2 (one seed on each GPU set); the pair-level arm with 8 components and the two attention arms again with
the changed block; then the three seeds against the default's (CPU):

```bash
for s in 0 1 2; do (setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1 --seed $s --tag review \
  configs/sl/review_clip.yaml configs/sl/review_clip_input_norm.yaml \
  > outputs/launches/sl_embedding_review_seed$s.log 2>&1 < /dev/null &); done   # seeds 0 and 1 on port 30757 (--gpus 0,1 and 2,3), seed 2 on port 30838
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 2,3 --tag review configs/sl/review_pair_attention_8pc.yaml \
  configs/sl/knowledge_pair_attention.yaml configs/sl/knowledge_attention.yaml \
  > outputs/launches/sl_embedding_review_block.log 2>&1 < /dev/null &)           # port 30838
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_review.yaml --run-id late_fusion_review_seeds012
# the limit in stage one alone, against the default trained again at the same code (seeds 0 to 2)
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1 --seed 0 --tag review2 configs/sl/head_linear.yaml \
  configs/sl/review_clip_stage_one.yaml > outputs/launches/sl_embedding_review2_seed0.log 2>&1 < /dev/null &)
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_review_stage_one.yaml --run-id late_fusion_review_stage_one_seeds012
```

Native basal routing (SL protocol §13): the four arms, Tx1 alone with pseudo-cells and the default at the same code,
at seeds 0 to 2 (one seed on each queue); then the three-seed report (CPU):

```bash
CONFIGS="configs/sl/native_routing*.yaml configs/sl/head_linear.yaml configs/sl/fusion_cell_mean_adapter.yaml"
# seed 0 on port 30757, seed 1 on port 30838; seed 2 in two shards (0/2 on port 30757, 1/2 on port 30838)
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --seed 0 --tag routing $CONFIGS \
  > outputs/launches/sl_embedding_routing_seed0.log 2>&1 < /dev/null &)
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2 --seed 2 --shard 0/2 --tag routing $CONFIGS \
  > outputs/launches/sl_embedding_routing_seed2_shard0.log 2>&1 < /dev/null &)
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_native_routing.yaml --run-id late_fusion_native_routing_seeds012
```

The routing arms with the RMSNorm on the basal state (`model.state_norm`; SL protocol §13, second run), seed 0, and the
default with an average of the stage-two weights (SL protocol §14):

```bash
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --seed 0 --tag norm configs/sl/native_routing*.yaml \
  configs/sl/fusion_cell_mean_adapter_state_norm.yaml > outputs/launches/sl_embedding_norm_seed0.log 2>&1 < /dev/null &)
# the fix study of Tx1 alone (SL protocol §15), seed 0
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3,0,1 --seed 0 --tag tx1 configs/sl/tx1_*.yaml \
  > outputs/launches/sl_embedding_tx1_seed0.log 2>&1 < /dev/null &)
# the alignment with the loss without a unit, 64 components of the bulk RNA and held-out lines; the default with the norm
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3,0,1 --seed 0 --tag align configs/sl/native_routing*.yaml \
  configs/sl/head_linear_state_norm.yaml > outputs/launches/sl_embedding_align_seed0.log 2>&1 < /dev/null &)
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1 --seed $s --tag ema configs/sl/head_linear.yaml \
  configs/sl/ema_stage_two.yaml; done
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_ema.yaml --run-id late_fusion_ema_seeds012
```

The runs of 2026-11-26 chose the phase of stage two by the rule of that date (line specificity within one
standard error of the best validation recall; since 2026-12-01 the phase has the highest validation recall, SL
protocol §3). The eleven runs of the 2026-11-24/25 cross-line studies (archived `a2bdeca` §20–§21) were
trained again under it, as `<config>_seed0_select`, three or two runs on each GPU:

```bash
i=0
for NAME in embedding_direct_mean_token embedding_direct_pie_change cross_line_frozen cross_line_joint \
    cross_line_genes_input cross_line_wide cross_line_depmap_dna cross_line_wide_v2 cross_line_80_lines \
    cross_line_wide_token cross_line_pair_in_line; do
  OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=$((i % 4)) setsid nohup hpc/run.sh sl-embedding configs/sl/$NAME.yaml \
    --run-id ${NAME}_seed0_select > outputs/launches/${NAME}_seed0_select.log 2>&1 < /dev/null &
  i=$((i + 1))
done
```

The two single-cell options of the backbone (archived `a2bdeca` §13: each line in its own genes, the co-detection inputs of
the head) and the head trained on the rank as a ramp (archived `a2bdeca` §17) are removed, with the `sl-codetection` command;
read them with `git show c15f2c9:src/experiments/sl/conditional.py`.

The config's `extra_scores` adds scores from other harnesses, per (gene A, gene B), with the line and the design
when the table has `model_id` and `design`; the run stops if a held-out row is missing from a table, and a NaN score
leaves the row unranked by that scorer. KG4SL makes one (`hpc/kg4sl/`, its own environment `.venv-kg4sl`, Python 3.11 and
TensorFlow 2.15 on CPU). The released code (commit `be3626a`) needs TensorFlow 1.15 and Python 3.6, which the H20
cannot install, so `official.patch` runs it in TensorFlow 2's `compat.v1` graph mode: the import line and Xavier as
`glorot_uniform` (the same initializer). Send the code from the laptop, then build:

```bash
ssh -p 30838 root@10.15.171.204 'cd /2023533015/VCC_Project && git init -q third_party/kg4sl'
git -C <clone of JieZheng-ShanghaiTech/KG4SL> push ssh://root@10.15.171.204:30838/2023533015/VCC_Project/third_party/kg4sl be3626a6970479affb95fdf6b1d84a6244e52637:refs/heads/pinned
# on the H20
git -C third_party/kg4sl checkout pinned && hpc/kg4sl/setup.sh
PYTHONPATH=third_party/kg4sl/src .venv-kg4sl/bin/python hpc/kg4sl/train.py --out outputs/sl/kg4sl/seed0   # ~1 min
```

`train.py` uses the official SynLethKG without its SL, non-SL and SR edges and without every edge between the two
genes of a benchmark pair. It trains the official model with the official settings on the training lines' genetic
pairs (one label for the unordered pair: SL when half or more of its rows in either gene order are SL), with one
tested non-SL pair for each SL pair (the official ratio; with all tested pairs, which are 1% SL, the score became one
constant). It keeps the epoch with the best mean AUROC over the complete batches of 512 of a balanced, shuffled
sample of the validation pairs (the official `ctr_eval` rule). A pair with a gene outside the graph (5% of the held-out rows) gets the median score of the covered
held-out rows, so these pairs tie.

`sl-slidr` (`src.experiments.sl.slidr`, a Python port of the official R code, `third_party/slidr/PROVENANCE.md`) runs
SLIdR's rank test per lineage (R runs per cancer type) on the training-side lines of the SL split in the held-out line's
lineage (at least five). Each gene of a held-out pair with at least two
mutated (damaging or hotspot call, or 0 copies) and two wild-type lines is a driver. A pair scores -log10 of the
smaller mutated-lines p-value of its two orientations, 0 when the wild-type test rejects it (p < 0.1), and -log10 0.5
when no orientation can be tested (`covered` false); the scores are per (line, pair). The hotspot matrix came from the laptop (SHA-256 `a86cd8c9…`).

```bash
hpc/run.sh sl-slidr configs/sl/slidr.yaml --run-id seed0_fidelity   # outputs/sl/slidr/seed0_fidelity/scores.parquet
```

SLIdR with the line in its lineage's test (`configs/sl/slidr_own_line.yaml`, archived `a2bdeca` §22): a held-out line joins
the fitted lines of its lineage for its own tests, with stage one's predicted GeneEffect where it has no measured one
and the silenced flag of the wide-expression cache where it has no mutation calls:

```bash
hpc/run.sh sl-slidr configs/sl/slidr_own_line.yaml --run-id own_line_seed0_fidelity
```

PARIS on the benchmark (`configs/sl/paris_benchmark.yaml`) fits each gene of a held-out pair on DepMap 26Q1
GeneEffect against the bulk expression of every protein-coding gene, on the SL split's training-side lines. A pair
scores the larger importance of a selected pair with r > 0, in either orientation, else 0. A gene takes about 290 s
on one thread, so the 18,435 genes run as four shards (two on each container, `n_jobs` 60) and a merge:

```bash
for i in 0 1; do OMP_NUM_THREADS=1 hpc/run.sh sl-paris configs/sl/paris_benchmark.yaml --run-id seed0_shard${i}of4 --shard $i/4; done   # 30757
for i in 2 3; do OMP_NUM_THREADS=1 hpc/run.sh sl-paris configs/sl/paris_benchmark.yaml --run-id seed0_shard${i}of4 --shard $i/4; done   # 30838
hpc/run.sh sl-paris configs/sl/paris_benchmark.yaml --run-id seed0 --merge seed0_shard{0,1,2,3}of4
```

The two paralog classifiers run in `.venv-tx1` (scikit-learn 1.7). `hpc/paralog/dekegel_scores.py` looks up De Kegel
2021's released score of each held-out pair in Table S8 (`data/sl_baselines/dekegel/`, from
cancergd.org/static/paralogs, SHA-256 checked); a pair outside the 36,648 paralog pairs gets the median score of the
covered held-out rows.
`hpc/paralog/kebabci.py` refits Kebabci 2026's contextualised random forest (the official 16 features and settings,
commit `f966551`) on the training-side lines' paralog rows. Its inputs: DepMap 26Q1 (GeneEffect ranks, expression, copy
number); mutations (joined by Entrez ID, as the official notebooks) and common essentials of DepMap 24Q4 (`data/sl_baselines/depmap24q4/`, from figshare through the
laptop: the H20 reaches neither figshare nor DepMap's bucket, and 26Q1's links need a browser); STRING v11.5
(`data/sl_baselines/string/`); GOA human release 218 (`data/sl_baselines/go/`). By default its features read the
held-out line's measured GeneEffect, so that run is a reference row. With `--held-gene-effect`, the held-out lines read
stage one's predicted GeneEffect (the SL backbone's `predictions.parquet`), and the fit keeps the training-side lines'
measured GeneEffect, both on the predicted genes: that run is a baseline row. With `--mean-input`, each held-out line
reads the training-side lines' mean of every line input (GeneEffect, expression, copy number, mutations): the
context-ablated control of the same run.

```bash
.venv-tx1/bin/python hpc/paralog/dekegel_scores.py --out outputs/sl/dekegel   # seconds
OMP_NUM_THREADS=32 .venv-tx1/bin/python hpc/paralog/kebabci.py --out outputs/sl/kebabci/seed0_fidelity
OMP_NUM_THREADS=32 .venv-tx1/bin/python hpc/paralog/kebabci.py --out outputs/sl/kebabci/predicted_seed0_fidelity \
  --held-gene-effect outputs/sl/conditional/conditional_seed0/predictions.parquet
OMP_NUM_THREADS=32 .venv-tx1/bin/python hpc/paralog/kebabci.py --out outputs/sl/kebabci/predicted_mean_input_seed0_fidelity \
  --held-gene-effect outputs/sl/conditional/conditional_seed0/predictions.parquet --mean-input
```

MiT4SL (`hpc/mit4sl/`, `.venv-mit4sl`: torch 2.6 on CUDA 12.4, PyG 2.6.1, torch-sparse built from source; the released
torch 1.12 has no Hopper kernels) needs the released `data.zip` (1,030,474,683 bytes, SHA-256 `d06124f2…`) from the
authors' Google Drive, which the H20 cannot reach: download it on the laptop, check the SHA-256, copy it to
`data/mit4sl/official/` and unzip it (Python `zipfile`; the H20 has no `unzip`). `prepare.py` builds each line's
contextualised PPI graph from DepMap TPM (the tutorial's threshold 400 and 32 neighbours; 106 lines) and the train,
validation and test rows, and removes every PrimeKG and PPI edge inside a benchmark pair (about 5 min). `train.py` runs
the official model and training step (cross-cell-line protocol, 20 epochs of one full-batch step each, as released) for
one run and keeps the epoch with the best validation AUROC (about 35 min on one GPU). Two changes let the released code
run: the official `HGTConv(..., group='sum')` is the layer of PyG 2.3.1 (`third_party/pyg_hgt_conv/`: one softmax in
each relation, then the sum; PyG 2.4+ uses one softmax over all relations and has no `group`), and each line's 64-layer graph
encoder is checkpointed (the same outputs and gradients; 106 graphs do not fit on one GPU otherwise).
For the mean-input control, `prepare.py` also builds one graph from the fit lines' mean log2(TPM + 1), with the last
cell id, and `train.py` scores the validation and test rows on it with the chosen weights
(`scores_mean_input.parquet`).

```bash
hpc/mit4sl/setup.sh
PYTHONPATH=third_party/mit4sl/src .venv-mit4sl/bin/python hpc/mit4sl/prepare.py --out data/mit4sl/benchmark_fidelity
PYTHONPATH=third_party/mit4sl/src .venv-mit4sl/bin/python hpc/mit4sl/train.py --data data/mit4sl/benchmark_fidelity \
  --out outputs/sl/mit4sl/seed0_fidelity --device 0
```

### The published baselines of 2026-11-26

Five more published models run on the benchmark with their official code, vendored under `third_party/<model>/`
(each with a `VENDORED.md`: source, commit, licence, local changes). Design and decisions:
`docs/specs/history/2026-11-26-published-baselines-plan.md`; shared rows and score writers: `hpc/common/sl_common.py`. Each
model fits on the training lines and the labelled bulk-only lines (MuSL: the training lines; it needs single cells)
and writes `scores.parquet` under `outputs/sl/<model>/seed0/`. `setup.sh` builds the model's own environment and
fetches the released files that the H20 reaches (SHA-256 checked). The folders with `_fidelity` hold the runs after the
fidelity fixes of 2026-12-02 (SL protocol §6); the folders without it hold the runs before them. PromptCASL also
reads the mutation records of DepMap 24Q4 (`data/sl_baselines/depmap24q4/OmicsSomaticMutations.csv`). On port 30757 start a long run with
`setsid nohup ... > outputs/launches/<id>.log 2>&1 < /dev/null &`.

| Model | Environment | Runs on | Measured cost (2026-11-26) |
| --- | --- | --- | --- |
| SLMGAE | `.venv-slmgae` (TensorFlow 2.15, `compat.v1`) | CPU, peak about 75 GB | 13 to 20 s for each of 300 epochs |
| ESM4SL | `.venv-esm4sl` (torch 2.6, Lightning) | 1 GPU, about 25 GB | embeddings 56 GB; about 20 h |
| MVGCN-iSL | `.venv-mvgcn` (torch 2.6, PyG 2.6.1) | 1 GPU, about 4 GB | 12 to 24 s for each epoch, 500 at most |
| MuSL | `.venv-musl` (torch 2.6, PyG, magic-impute) | 1 GPU, about 8 GB | inputs 267 s; 17 s for each epoch |
| PromptCASL | `.venv-promptcasl` (torch 2.6, pykeen) | 1 GPU | inputs about 45 min; about 21 min for each epoch |

Files that come from the laptop (the H20 does not reach their hosts), with SHA-256:
- ESM-2 weights to `/2023533015/.cache/torch/hub/checkpoints/`: `esm2_t33_650M_UR50D.pt` `ea9d0522…168c`,
  `esm2_t33_650M_UR50D-contact-regression.pt` `8ffe6edb…3575` (run with `TORCH_HOME=/2023533015/.cache/torch`).
- MuSL's `protein_embeddings.pt` (Zenodo 17098066) to `data/musl/official/`: `84b57628…76f4`.
- GenePT's `GenePT_gene_protein_embedding_model_3_text.pickle` (Zenodo 10833191) to `data/promptcasl/official/`:
  `cd64611e…6618`.

```bash
# SLMGAE (CPU)
hpc/slmgae/setup.sh
.venv-slmgae/bin/python hpc/slmgae/prepare.py --out data/slmgae/benchmark                     # about 1 min
PYTHONPATH=third_party/slmgae/code .venv-slmgae/bin/python hpc/slmgae/train.py \
  --data data/slmgae/benchmark --out outputs/sl/slmgae/seed0 --check-official-go

# ESM4SL: sequences and pair files, per-residue ESM-2 for each gene, the official command line, then the table.
# TRAIN.NUM_WORKERS 0: the container has 4 GB of /dev/shm. One GPU: each process writes test_logits.csv.
hpc/esm4sl/setup.sh
.venv-esm4sl/bin/python hpc/esm4sl/prepare.py --out data/esm4sl
cd third_party/esm4sl
TORCH_HOME=/2023533015/.cache/torch ../../.venv-esm4sl/bin/python data_preprocess/esm2_gen.py \
  --root ../../data/esm4sl --gpu_id 1 --batch_size 4                                          # about 85 min
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 ../../.venv-esm4sl/bin/python train.py \
  --config-file esm4sl/configuration/attn/new.yaml --num-gpus 1 SEED 0 OUTPUT_DIR ../../outputs/sl/esm4sl/seed0 \
  DATALOADER.TRAIN.NUM_WORKERS 0 DATASET.ESM_ROOT ../../data/esm4sl/pretrained_emb/esm2 \
  DATASET.TRAIN_FILE ../../data/esm4sl/benchmark/sl_train.csv DATASET.VAL_FILE ../../data/esm4sl/benchmark/sl_val.csv \
  DATASET.TEST_FILE ../../data/esm4sl/benchmark/sl_test.csv
cd ../.. && .venv-esm4sl/bin/python hpc/esm4sl/collect.py --run outputs/sl/esm4sl/seed0 --out outputs/sl/esm4sl/seed0

# MVGCN-iSL (also writes scores_mean_input.parquet)
hpc/mvgcn_isl/setup.sh
PYTHONPATH=third_party/mvgcn_isl/code MPLBACKEND=Agg .venv-mvgcn/bin/python hpc/mvgcn_isl/prepare.py \
  --out data/mvgcn_isl/benchmark_fidelity --held-gene-effect outputs/sl/conditional/conditional_seed0/predictions.parquet
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=third_party/mvgcn_isl/code OMP_NUM_THREADS=16 .venv-mvgcn/bin/python \
  hpc/mvgcn_isl/train.py --data data/mvgcn_isl/benchmark_fidelity --out outputs/sl/mvgcn_isl/seed0_fidelity --device 0

# MuSL (also writes scores_pooled_input.parquet)
hpc/musl/setup.sh
OMP_NUM_THREADS=1 .venv-musl/bin/python hpc/musl/prepare.py --out data/musl/benchmark --workers 64
OMP_NUM_THREADS=16 .venv-musl/bin/python hpc/musl/train.py --data data/musl/benchmark \
  --out outputs/sl/musl/seed0 --device 2 --workers 16

# PromptCASL (also writes scores_mean_input.parquet)
hpc/promptcasl/setup.sh
.venv-promptcasl/bin/python hpc/promptcasl/prepare.py --out data/promptcasl/benchmark_fidelity --device 3
OMP_NUM_THREADS=16 .venv-promptcasl/bin/python hpc/promptcasl/train.py --data data/promptcasl/benchmark_fidelity \
  --out outputs/sl/promptcasl/seed0_fidelity --device 3

# KG4SL on the fit lines
PYTHONPATH=third_party/kg4sl/src .venv-kg4sl/bin/python hpc/kg4sl/train.py --out outputs/sl/kg4sl/fit_lines_seed0_fidelity
```

`src.experiments.sl.late_fusion` (no `hpc/run.sh` command) fuses finished SL runs without training: the mean of two
runs' scores, each scaled in a line. It reports each arm's single runs, the mean of two seeds of an arm and the mean of
two arms, with per-line differences and the agreement of two runs (SL protocol §10). It reads a harness run's `scores.parquet` for the held-out rows. Outputs:
`outputs/sl/late_fusion/<run id>/results.md` and `metrics.json`.

```bash
OMP_NUM_THREADS=4 .venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion.yaml \
    --run-id late_fusion_seeds012
```

## The `linear-model` command

`hpc/run.sh linear-model CONFIG [--run-id <id>] [--experiments A,B]` runs the experiment runner of the linear model
([GeneEffect protocol §6](../docs/03-geneeffect-protocol.md#6-linear-model); `configs/linear_model/default_linear_model.yaml`).
The run id defaults to a timestamp, and the route needs no GPU. The config lists experiments, each a bridge kind (only `affine` is left)
with its settings and block sets; the runner first prepares pseudo-bulk into `prepared_root` (summing the raw UMI of
each line's basal cells; the one step that reads raw data; the prepared root of `all` is reused), then for every
setting builds the bridged inputs, fits the linear model for every block set and penalty, and scores validation and test
(and the bulk-input oracle on validation). It decides nothing: gains are measured against the reference row the config
pins, and the table is read by a person. `configs/linear_model/default_linear_model.yaml` holds the default linear model alone;
it reads the final split through its joint config (single-cell training lines, then the bulk-only lines; lymphoid and
myeloid lines of either kind leave its training side). Run it with `linear-model`:

```bash
R=default_linear_model_final_split_20261012
OMP_NUM_THREADS=32 nohup hpc/run.sh linear-model configs/linear_model/default_linear_model.yaml --run-id $R \
  > outputs/launches/$R.log 2>&1 &
```

The run directory is `outputs/linear_model/<run_id>/{run_config.json, rows/<experiment>__<n>.json, results.md}`.
Each setting writes its row file when finished and is skipped when the file exists, so an interrupted run resumes by
rerunning the same command with the same run id; `results.md` is rewritten from whatever rows exist on every run.
`--experiments` restricts a process to the named experiments (all of them by default), so several processes can
share one run directory: rows are per setting and never shared. A run directory is bound to the config it started
with; another config needs a new run id. The reference tables it reads are committed under
`configs/linear_model/reference/`; the lines come from the final split (`configs/benchmarks/cell_line_geneeffect_split.json`).
The H20 reaches GitHub, PyPI, EBI/ENA/BioStudies and hf-mirror, but not NCBI GEO, figshare, Zenodo, the 10x CDN or
Cellosaurus: files from those hosts are downloaded on the Mac and copied to the H20 data directory with their SHA-256.

## Extra single-cell lines

Labelled DepMap lines outside the 226 with public basal single cells, and SL benchmark lines without GeneEffect (as
`unlabeled_train`; a line without a ModelID has its ID from `configs/benchmarks/sl_line_identities.csv`), join the
prepared root as raw-UMI h5ad
([card](../docs/data/single-cell-atlas-search.md)), then the final split as training lines
([card](../docs/data/cell-line-geneeffect-split.md)). One wave of the source spec at a time, on CPU; after the
membership file changes, rebuild the final split (on the Mac; it reads tracked files only) and commit it before
`prepare`, which reads the lines from it:

```bash
S=configs/data/extra_single_cell_sources_26Q1.json
.venv-tx1/bin/python -m src.data.builders.build_extra_single_cell_sources --spec $S --wave 1 --print-downloads \
  | while IFS=$'\t' read url path; do mkdir -p "$(dirname "$path")"; wget -c -O "$path" "$url"; done
OMP_NUM_THREADS=16 nohup .venv-tx1/bin/python -m src.data.builders.build_extra_single_cell_sources --spec $S --wave 1 \
  --output-dir data/sl_dependency_v0/processed/basal_raw_umi > outputs/launches/extras_wave1.log 2>&1 &
.venv-tx1/bin/python -m src.data.builders.build_extra_single_cell_lines build \
  --candidates configs/benchmarks/single_cell_atlas_candidates.csv --model data/sl_dependency_v0/raw/depmap/Model.csv \
  --gene-effect data/sl_dependency_v0/raw/depmap/CRISPRGeneEffect.csv \
  --split configs/benchmarks/cell_line_geneeffect_226_split.json --sl-rules configs/benchmarks/sl_label_rules.csv \
  --qc-dir data/sl_dependency_v0/processed/basal_raw_umi/qc --out configs/benchmarks/extra_single_cell_lines_26Q1.json
uv run python -m src.data.builders.build_cell_line_geneeffect_split \
  --split-226 configs/benchmarks/cell_line_geneeffect_226_split.json \
  --single-cell configs/benchmarks/extra_single_cell_lines_26Q1.json \
  --bulk configs/benchmarks/extra_bulk_lines_26Q1.json --out configs/benchmarks/cell_line_geneeffect_split.json
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 nohup .venv-tx1/bin/python -m src.experiments.prepare configs/geneeffect_joint.yaml \
  --pseudobulk-genes data/sl_dependency_v0/raw/depmap/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv \
  > outputs/launches/prepare_extras.log 2>&1 &
```

The download step lists the files the wave lacks; files on hosts the H20 cannot reach are fetched on the Mac and
copied to the same paths. The builder skips a source whose `qc/<source>.json` exists and refuses to overwrite an
h5ad; an h5ad without its source's report (an interrupted run) stops it. The membership file is committed after the
build. The last command grows `data/geneeffect_joint/v2` and its pseudo-bulk by the new lines (Tx1 encodes them on
the visible GPU); the 226's files are left as written. To re-prepare one line, delete its h5ad, `lines/<ModelID>.npz`,
Tx1 cache directory and pseudo-bulk row.

Wave 3 (2026-11-04) adds SL benchmark lines (the sources are in the
[atlas card](../docs/data/single-cell-atlas-search.md)). Its files come from the Mac (GEO, figshare+
and 10x), copied to the same paths with their SHA-256; `kinker_scp542` reads the 226's `UMIcount_data.txt` in place, so
`--print-downloads` lists nothing for wave 3 once the copies are there. It also needs `gse311521` and `emtab13204`
built again, for MeWo, MP41 and PL-21: delete their `qc/<source>.json` and the h5ad of each line they wrote before the
build.

Wave 2 adds sources whose libraries are re-counted from SRA runs. Before building, the GENCODE reference is indexed
once and each re-counted library is counted (sratoolkit's `fasterq-dump` and kb-python, installed outside the
checkout under `/2023533015/tools/`; `pysam` from the `data` extra is in `.venv-tx1`):

```bash
K="--kb /2023533015/tools/kb-venv/bin/kb --fasterq-dump /2023533015/tools/sratoolkit/bin/fasterq-dump"
.venv-tx1/bin/python -m src.data.builders.recount_extra_single_cell_sources --spec $S --wave 2 $K index
.venv-tx1/bin/python -m src.data.builders.recount_extra_single_cell_sources --spec $S --wave 2 $K count \
  [--sources gse142750_recount]
```

The `.sra` runs and Cell Ranger BAMs come from SRA's public AWS bucket (`sra-pub-run-odp`, `sra-pub-src-1`), whose
single-stream rate from the H20 is a few MB/s; parallel ranged requests (about eight at once) are several times
faster, while ENA's FASTQ host was slower still and drops the barcode reads of some runs. A line whose chosen source
changes (a wave-2 source with more or better cells than its wave-1 one) is re-prepared: its h5ad, prepared npz, Tx1
cache directory and pseudo-bulk row are moved under `data/superseded/` before the new source is built.

**Second deposits** for the noise diagnosis's `deposit_swap`: `configs/data/second_source_lines_26Q1.json` (written on
the Mac by `plan_second_sources.py`) names, for 99 labelled training lines, a second source of the extras spec. The
builder's `--second-source` mode builds those lines, lines of the 226 included, into a directory of its own, one wave at a
time; the training caches are not touched:

```bash
S=configs/data/extra_single_cell_sources_26Q1.json; P=configs/data/second_source_lines_26Q1.json
O=data/sl_dependency_v0/processed/basal_raw_umi_second_source
for W in 1 2; do OMP_NUM_THREADS=16 .venv-tx1/bin/python -m src.data.builders.build_extra_single_cell_sources --spec $S \
  --wave $W --second-source $P --output-dir $O; done > outputs/launches/second_sources.log 2>&1
```

## Perturb-seq collection

The collection ([card](../docs/data/perturbseq.md)) is built on CPU from the deposits listed in
`configs/data/perturbseq_sources.json` (paths, URLs, published MD5s). One process for each large dataset; each writes
`data/perturbseq/v1/cells/<dataset>.h5ad`, then `pseudobulk/<dataset>.h5ad` last, and skips a dataset whose pseudobulk
file exists (`--rebuild` builds it again). `summary` writes `datasets.csv`, `perturbations.parquet` and `coverage.md`;
`checksums` writes `source_checksums.csv` and fails on a published MD5 that does not match.

```bash
B=".venv-tx1/bin/python -m src.data.builders.build_perturbseq --spec configs/data/perturbseq_sources.json --root /2023533015/VCC_Project"
OMP_NUM_THREADS=4 nohup $B build --dataset replogle2022_k562_gwps > outputs/launches/perturbseq_build_replogle2022_k562_gwps.log 2>&1 &
$B summary
$B checksums
```

`perturbseq-responses` reads `cells/<dataset>.h5ad` and writes the per-population sums of `responses/<dataset>/`
(CPU, one process for each dataset; a dataset with a `manifest.json` is skipped). The two X-Atlas datasets use about
35 GB of memory each and take the longest.

```bash
OMP_NUM_THREADS=2 nohup hpc/run.sh perturbseq-responses --spec configs/data/perturbseq_sources.json \
  --dataset replogle2022_k562_gwps > outputs/launches/perturbseq_responses_replogle2022_k562_gwps.log 2>&1 &
```

GSE206490 (MCF-7) has no guide calls on GEO. Its two guide-library runs come from ENA
(`data/perturbseq/raw/gse206490/sra/`, SRR19754372 for replicate 1 and SRR19754371 for replicate 2;
`outputs/launches/gse206490_guide_fetch.sh` fetches a file in resumable FTP ranges and checks ENA's MD5). Before its
`build`, make the UMI table of each replicate and the spacer map (GENCODE v44 genome and GTF; about 10 minutes):

```bash
G=data/references/gencode_v44; R=data/perturbseq/raw/gse206490
.venv-tx1/bin/python -m src.data.builders.guide_reads count --fastq $R/sra/SRR19754372.fastq.gz \
  --cells $R/GSE206490_RAW/GSM6255273_rep1_counts.csv.gz --out $R/derived/guide_umis_rep1.csv.gz
.venv-tx1/bin/python -m src.data.builders.guide_reads count --fastq $R/sra/SRR19754371.fastq.gz \
  --cells $R/GSE206490_RAW/GSM6255275_rep2_counts.csv.gz --out $R/derived/guide_umis_rep2.csv.gz
.venv-tx1/bin/python -m src.data.builders.guide_reads map --umis $R/derived/guide_umis_rep{1,2}.csv.gz \
  --min-reads 1000 --genome $G/GRCh38.primary_assembly.genome.fa.gz \
  --gtf $G/gencode.v44.primary_assembly.annotation.gtf.gz --processes 8 --out $R/derived/spacer_genes.csv
```

## Configuration and inputs

All configuration fields are explicit in `configs/geneeffect_joint.yaml`; unknown or
missing keys are errors. Input paths are relative to the repository root. Preparation
requires one raw-UMI h5ad per line of the split at `paths.basal_raw_umi/<ModelID>.h5ad` (the 226 and the built
single-cell extras), the GeneEffect CSV, supplied ESM2 table, STATE checkpoint and
gene order, and the response sources. Missing Tx1 caches additionally need the
configured local Tx1 model and a GPU; newly encoded cells use collation seed 0, and the Tx1
cache's existing on-disk format is read, never rewritten. Tx1 reads raw UMI counts; every
other expression quantity is log-normalised by whole-library size to `T`, the median
library size of the non-targeting cells in the Nadig Jurkat and HepG2 sources. Response
sampling seed 42 is a preparation setting. Training
only opens prepared caches and never rebuilds raw inputs; a prepared root
from before the expression-space change is refused for lacking `expression_space`.

The pair head in two parts (SL protocol §16; architecture review, Gate 4): six runs at seed 0 (the default at this
code, the head in two parts, the same with the cross-line loss and with the pair features of the line, and the head in
two parts on Tx1 alone and on the default with the norm on the basal state), then the report (CPU). The pair
features read `data/sl_gene_in_line/v2/wide_expression`:

```bash
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --tag pairhead configs/sl/head_linear.yaml \
  configs/sl/head_decoupled*.yaml > outputs/launches/sl_embedding_pairhead.log 2>&1 < /dev/null &)
hpc/run.sh sl-baselines configs/sl/benchmark_pair_head.yaml --run-id benchmark_pair_head_seed0
# Tx1 alone and Tx1 + Cellosaurus text mirror (7 runs; head_decoupled_tx1 already in the set above), then unified 3x4 report
(setsid nohup hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --tag pairhead \
  configs/sl/fusion_cell_mean_adapter.yaml configs/sl/head_decoupled_tx1_cross_line.yaml \
  configs/sl/head_decoupled_tx1_pair_features.yaml configs/sl/head_linear_tx1_text.yaml \
  configs/sl/head_decoupled_tx1_text*.yaml > outputs/launches/sl_embedding_pairhead_tx1.log 2>&1 < /dev/null &)
hpc/run.sh sl-baselines configs/sl/benchmark_pair_head_tx1.yaml --run-id benchmark_pair_head_tx1_seed0
```

The runs of 2026-12-04 were trained under the inspection scripts in place of the queue (H20 `outputs/inspect/code/`,
not in the repo; the same training, with step and epoch logs and an nnsight record of the finished head; one run on
each GPU of the two ports):

```bash
PYTHONPATH=.:/2023533015/.inspect-pkgs CUDA_VISIBLE_DEVICES=$i setsid nohup sh -c ".venv-tx1/bin/python \
  outputs/inspect/code/inspect_train_head.py configs/sl/$NAME.yaml ${NAME}_seed0_pairhead outputs/sl && \
  .venv-tx1/bin/python outputs/inspect/code/inspect_nnsight_head.py outputs/sl/embedding/${NAME}_seed0_pairhead" \
  > outputs/inspect/pairhead/$NAME.log 2>&1 < /dev/null &
```

The head in two parts on Tx1 alone at the fixed reference input (SL protocol §16; code `b6e449f`): two configs at
three seeds with `--tag reference` (seed 0 under the inspection scripts, as `<config>_seed0_reference`), then the
three-seed report against the runs before the fix (CPU):

```bash
for s in 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1 --seed $s --tag reference \
  configs/sl/head_decoupled_tx1.yaml configs/sl/head_decoupled_tx1_pair_features.yaml; done
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_reference.yaml --run-id late_fusion_reference_seeds012
```

The centred pair head on Tx1 alone (SL protocol §17): two configs at three seeds with `--tag centered` (run ids
`<config>_seed{0,1,2}_centered`), then the three-seed report against Tx1 alone with the linear head (CPU):

```bash
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1 --seed $s --tag centered \
  configs/sl/head_centered_tx1.yaml configs/sl/head_centered_detached_tx1.yaml; done
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_centered.yaml --run-id late_fusion_centered_seeds012
```

Replacement transcriptome encoders (SL protocol §18): STATE SE-600M, Stack-Large and EMBER, each a cache of the cells
of the 455 lines of the Tx1 cache (`<out>/real/<ModelID>/embeddings.npy`, 658,475 cells) and of the 32 pseudo-cells of
the 818 bulk-only and check lines (`<out>/bulk/`, the draws of `gene_in_line.bulk_pseudo_lines`: the same for every
encoder). The weights are in `data/models/{se600m,stack,ember}/` with a `SOURCE.json` (file, bytes, SHA-256, URL). A
script skips a finished line; build the real cells first (the record `<out>/bulk/report.json` reads them and is written
by the last `--bulk` shard that finds every line; if no shard wrote it, run one `--bulk` shard again). A new SL split
can add bulk-only lines (the split of 2026-12-13 added A-375's three patient siblings): run the `--bulk` embeddings
and the `--counts --bulk` cache below again.

```bash
# weights, once, through the mirror (no install into .venv-tx1; arc-state 0.10.5 is there)
HF_ENDPOINT=https://hf-mirror.com .venv-tx1/bin/python -c "from huggingface_hub import hf_hub_download as d
for f in ['config.yaml', 'README.md', 'protein_embeddings.pt', 'model.safetensors']:
    d('arcinstitute/SE-600M', f, revision='5a9a80f44f7ce32ce57059933ef0d735d7c10ce5', local_dir='data/models/se600m')"
.venv-tx1/bin/python -m pip install --target data/models/stack/site --no-deps arc-stack   # 0.1.3
for f in bc_large.ckpt basecount_1000per_15000max.pkl; do
  wget -O data/models/stack/$f https://hf-mirror.com/arcinstitute/Stack-Large/resolve/main/$f; done
/usr/local/bin/git clone https://github.com/ma-compbio-lab/EMBER.git data/models/ember/EMBER   # commit 5b5b001
# EMBER's checkpoint: checkpoints/ember_base/{ember_base.pt,config.yaml,gene_vocab.tsv} of the dataset
# NickDST/EMBER-data, into data/models/ember/ (the mirror refuses Python's default User-Agent for the small files)

# the caches, one process for each GPU: `--shard i/4`, then the same with `--bulk`
#   SE-600M (about 40 cells/s on one H20: 75 minutes on 4 GPUs)   -> data/se600m_basal_embeddings/v1 (2,048 wide)
PYTHONPATH=. .venv-tx1/bin/python hpc/state_se/embed_lines.py --shard 0/4 [--bulk]
#   Stack-Large (about 4,000 cells/s: 5 minutes)                  -> data/stack_basal_embeddings/v1 (1,600 wide)
PYTHONPATH=data/models/stack/site:. .venv-tx1/bin/python hpc/stack/embed_lines.py --shard 0/4 [--bulk]
#   EMBER (about 800 cell reads/s: 15 minutes)                    -> data/ember_basal_embeddings/v1 (128 wide) and
#   the gene-in-line cache data/sl_gene_in_line/v2/ember_gene (axis genes x 129, the `tx1_gene` layout)
PYTHONPATH=data/models/ember/EMBER:. .venv-tx1/bin/python hpc/ember/embed_lines.py --shard 0/4 [--bulk]

# the four arms at three seeds (run ids `<config>_seed{0,1,2}_encoders`), then the three-seed report (CPU)
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --seed $s --tag encoders configs/sl/encoder_se600m.yaml \
  configs/sl/encoder_stack.yaml configs/sl/encoder_ember_cells.yaml configs/sl/encoder_ember_gene.yaml; done
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_encoders.yaml --run-id late_fusion_encoders_seeds012

# the same arms on the centred head and on the head in two parts (SL protocol §18.1), then the two reports
for h in centered decoupled; do for s in 0 1 2; do
  hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --seed $s --tag encoders_$h configs/sl/encoder_*_$h.yaml; done; done
for h in centered decoupled; do .venv-pie/bin/python -m src.experiments.sl.late_fusion \
  configs/sl/late_fusion_encoders_$h.yaml --run-id late_fusion_encoders_${h}_seeds012; done

# the default from 2026-12-06 to 2026-12-10 (SL protocol §18.2): Stack-Large alone with the pair head in two parts, one seed
CUDA_VISIBLE_DEVICES=0 hpc/run.sh sl-embedding configs/sl/encoder_stack_decoupled.yaml --run-id encoder_stack_decoupled_seed0
```

Stack-Large as a module of the SL model that trains (SL protocol §21; `encoder` in the config,
`src/model/stack_encoder.py`, `src/experiments/sl/live_encoder.py`). The run reads the raw counts of each line's cells on
Stack's 15,012 genes from a counts cache (`<out>/{real,bulk}/<ModelID>/counts.npz`, the lines and the cell order of
the embedding cache; no GPU), and holds them in memory. A run uses every visible GPU for the encoder (the sets of a step
are split between them); the SL model stays on the first. Stack's package must be on the path.

```bash
# the counts cache, once: 8 processes for the real cells, then the pseudo-cells of the bulk-only lines
for i in 0 1 2 3 4 5 6 7; do PYTHONPATH=data/models/stack/site:. .venv-tx1/bin/python hpc/stack/embed_lines.py \
  --counts --out data/stack_basal_counts/v1 --shard $i/8 > outputs/launches/stack_counts_$i.log 2>&1 & done; wait
for i in 0 1 2 3 4 5 6 7; do PYTHONPATH=data/models/stack/site:. .venv-tx1/bin/python hpc/stack/embed_lines.py \
  --counts --bulk --out data/stack_basal_counts/v1 --shard $i/8 > outputs/launches/stack_counts_bulk_$i.log 2>&1 & done; wait
# the two arms at seed 0, two GPUs each: a LoRA on the attention layers, and every weight of the embedding path
PYTHONPATH=data/models/stack/site CUDA_VISIBLE_DEVICES=0,1 hpc/run.sh sl-embedding \
  configs/sl/encoder_stack_live_lora.yaml --run-id encoder_stack_live_lora_seed0
PYTHONPATH=data/models/stack/site CUDA_VISIBLE_DEVICES=2,3 hpc/run.sh sl-embedding \
  configs/sl/encoder_stack_live_full.yaml --run-id encoder_stack_live_full_seed0
# the report: each arm against the seed-0 base, with the line bootstrap and the other-line controls (CPU)
OMP_NUM_THREADS=4 .venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_encoder_live.yaml \
  --run-id late_fusion_encoder_live_seed0
```

### Second-order pair channels

`sl-second-order` (`src.experiments.sl.second_order`, `configs/sl/second_order.yaml`) writes the channel caches that
`model.pair_channels` reads ([card](../docs/data/gene-in-line-features.md)) under
`data/sl_gene_in_line/v2/second_order/`. Each step reads the data of the default of 2026-12-06 (`configs/sl/encoder_stack_decoupled.yaml`)
on CPU and adds its record to `manifest.json`. Run `residuals` first: the other steps read its tables. `dna_gated_v2`
reads `reporters_v2/sets.npz`. `natloss_v2` fits a model (GPU with `--device cuda`) and records its cache check in the
manifest. Each arm runs at three seeds against the default's runs with the tag `idgap_w1`; then the two reports (CPU).
The first forms of the channels and their arms are removed (SL protocol §19; `git show ddc21b4:<path>`).

```bash
OMP_NUM_THREADS=16 hpc/run.sh sl-second-order configs/sl/second_order.yaml --steps residuals
OMP_NUM_THREADS=16 hpc/run.sh sl-second-order configs/sl/second_order.yaml --steps reporters_v2
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 hpc/run.sh sl-second-order configs/sl/second_order.yaml --steps natloss_v2 --device cuda
OMP_NUM_THREADS=16 hpc/run.sh sl-second-order configs/sl/second_order.yaml --steps dna_gated_v2

# the default of 2026-12-06 at three seeds (run ids `encoder_stack_decoupled_seed{0,1,2}_idgap_w1`): the base of both reports
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0 --seed $s --tag idgap_w1 configs/sl/encoder_stack_decoupled.yaml; done

# the FDR-controlled reporter arms (SL protocol §19.3)
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1,2 --seed $s --tag idgap_w1r \
  configs/sl/idgap_w1r_reporter_oracle.yaml configs/sl/idgap_w1r_reporter_stack.yaml configs/sl/idgap_w1r_reporter_linear.yaml; done
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_idgap_w1r.yaml --run-id late_fusion_idgap_w1r_seeds012
hpc/run.sh sl-baselines configs/sl/benchmark_idgap_w1r.yaml --run-id benchmark_idgap_w1r_seeds012

# the contrastive natural-loss and the gated DNA partner-loss arms (SL protocol §19.4)
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1,2 --seed $s --tag idgap_w2r \
  configs/sl/idgap_w2r_natloss_contrast.yaml configs/sl/idgap_w2r_dna_gated_stack.yaml configs/sl/idgap_w2r_dna_gated_oracle.yaml; done
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_idgap_w2r.yaml --run-id late_fusion_idgap_w2r_seeds012
hpc/run.sh sl-baselines configs/sl/benchmark_idgap_w2r.yaml --run-id benchmark_idgap_w2r_seeds012
```

### Root-cause improvement plan (SL protocol §20)

Nine arms on the default and their combination (`configs/sl/rootcause_*.yaml`: the soft target, four mining configs,
two pair lookups, the GeneEffect weights, the study-balanced line draw, and `rootcause_combined`). No cache step: every value comes from the training rows at load
time. Each arm runs at three seeds against the default's runs with the tag `idgap_w1`; then the two reports (CPU).

```bash
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --seed $s --tag rootcause configs/sl/rootcause_*.yaml; done
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_rootcause.yaml --run-id late_fusion_rootcause_seeds012
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_rootcause_lookup.yaml --run-id late_fusion_rootcause_lookup_seeds012
hpc/run.sh sl-baselines configs/sl/benchmark_rootcause.yaml --run-id benchmark_rootcause_seeds012
```

The objective after the first wave (SL protocol §20.2): the calibrated soft target and the focal loss
(`stage_two.focal_gamma`), four arms against the default and the soft target of the first wave.

```bash
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --seed $s --tag objective configs/sl/objective_{soft_target_calibrated,soft_target_focal,soft_target_calibrated_focal,focal_hard_labels}.yaml; done
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_objective.yaml --run-id late_fusion_objective_seeds012
hpc/run.sh sl-baselines configs/sl/benchmark_objective.yaml --run-id benchmark_objective_seeds012
```

The full soft target (SL protocol §20.4): a target from the continuous score on every training row of both classes
(`stage_two.soft_target: {not_called, called}`, the knots of each class's map), two arms against the calibrated soft
target. The harness config is the one above, with the new arms.

```bash
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --seed $s --tag soft_full configs/sl/objective_soft_target_{full,graded_calls,full_same_line}.yaml; done
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --seed $s --tag distinct configs/sl/objective_soft_target_full_same_line_distinct.yaml; done   # the distinct row draw (§20.6)
for s in 0 1 2; do hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --seed $s --tag distinct configs/sl/objective_soft_target_full_same_line_distinct_{line_mean,root,line_pass,line_mean_pass10,root_pass10}.yaml; done   # its line weight, and an epoch as one pass over the lines (§20.7)
.venv-pie/bin/python -m src.experiments.sl.late_fusion configs/sl/late_fusion_soft_target_full.yaml --run-id late_fusion_soft_target_default_seeds012
hpc/run.sh sl-baselines configs/sl/benchmark_objective.yaml --run-id benchmark_objective_pass10_seeds012
```

A late-fusion config with `other_lines: N` also reads each run's score tables on `N` other lines' inputs and reports,
for each arm, the metrics of the own score minus those of the mean of the `N` other-line scores (SL protocol §18.1), over three seeds, that difference minus the reference arm's, and the
cross-line ordering on the raw scores (`metrics.json`: `line_use`, `line_use_differences`, `cross_line_ordering`).

### Hyperparameter search (SL protocol §22)

`configs/sl/search_lora.yaml`: eight hyperparameters of the default with the trained Stack-Large LoRA
(`configs/sl/encoder_stack_live_lora_distinct_root.yaml`), a 3-fold cross-validation over the training and validation
lines, no test number read. One process is one worker of the study; it runs `--trials` trials on its `--gpus`, one GPU
for a run. The three folds of a trial run at the same time, and a worker keeps enough trials at once that no GPU
waits for the last fold of a trial (two trials for four GPUs; a run waits for a free GPU). One GPU for a run gives the most runs in a day: a whole-model
epoch of 200 steps takes 139 s on one H20 and 89 s on two (measured 2026-12-11), a run about 50 minutes on one. Every
worker, on either container, reads and writes the study's `journal.log`. Start the second worker one minute after the
first, which writes the fold split files. A worker that stops leaves its trials as running; a new worker goes on with
new trials. One worker on each container:

```bash
mkdir -p outputs/launches
PYTHONPATH=data/models/stack/site setsid nohup hpc/run.sh sl-search configs/sl/search_lora.yaml --gpus 0,1,2,3 --trials 24 \
  > outputs/launches/search_lora_$(hostname).log 2>&1 &
```

`outputs/sl/search/search_lora/results.md` holds every finished trial (written again after each one), and `best.yaml`
the base config with the best trial's values. Then the best config at three seeds, against the base:

```bash
cp outputs/sl/search/search_lora/best.yaml configs/sl/<name>.yaml   # on the Mac, through Git
```

`configs/sl/search_structure.yaml` (SL protocol §22.2): the structure (`model.width`, the hidden width of the cell
token map, the LoRA rank) and three learning rates in one study, a 5-fold cross-validation, 16 random trials before
TPE. A worker keeps two trials at once on four GPUs (ten runs for four GPUs: no GPU waits for the last fold of a
trial). 20 trials on each container are 200 runs, about 21 hours:

```bash
PYTHONPATH=data/models/stack/site setsid nohup hpc/run.sh sl-search configs/sl/search_structure.yaml --gpus 0,1,2,3 --trials 20 \
  > outputs/launches/search_structure_$(hostname).log 2>&1 &
```

### Loss comparison on benchmark v2 (SL protocol §25)

`configs/sl/v2_losses.yaml`: five objectives of the pair loss on `configs/sl/v2_losses_base.yaml` (trial 39 of the
structure search, full precision). Hard cross-entropy and the full soft target are fixed controls; the asymmetric
soft target, the confidence-weighted cross-entropy and the ordinal term are one Optuna study each (three presets,
then TPE, 10 trials). Every setting runs at seeds 0, 1 and 2 on the fixed SL split, with no fold and no test row
(`sl-embedding --validation-only`); a trial's value is told after its three seeds finish. Then `selected.json`
freezes each study's best trial, its three checkpoints and the controls' six are scored on test once
(`sl-embedding --score-test`: the checkpoint is restored and must give the run's validation metrics again), and
`report/results.md` is written. A worker runs whichever job is next on its free GPUs; workers on both containers
share the study through its files. A worker that starts again goes on from where the study stands: a finished run
does not run again (the claims of a stopped worker are free after 10 minutes). One worker on each container:

```bash
mkdir -p outputs/launches
PYTHONPATH=data/models/stack/site setsid nohup hpc/run.sh sl-loss-search configs/sl/v2_losses.yaml --gpus 0,1,2,3 \
  > outputs/launches/v2_losses_$(hostname).log 2>&1 < /dev/null &
```

The study is `outputs/sl/loss_search/v2_losses/`: `benchmark.json` (the labels' checksum and the rebuild checks),
`search/<study>.md` (every told trial), `trials/`, `selected.json`, `report/` and `logs/<run id>.<train|test>.log`.
The runs are `outputs/sl/embedding/v2_losses_<arm>[_trial<NN>]_seed<N>/` with `best.pt` (with the LoRA).

### Rebuild the SL labels

Run this once from the repository root in a new output directory. Check the manifest, line membership,
label counts and the source tables before replacing the active files in `data/sl_studies/benchmark_v2`.
Keep the reviewed 2026-12-13 split. Start new runs with empty output directories.

```bash
.venv-tx1/bin/python -m src.data.builders.build_sl_study_benchmark \
  --rules configs/benchmarks/sl_label_rules.csv --raw data \
  --gene-effect data/sl_dependency_v0/raw/depmap/CRISPRGeneEffect.csv \
  --hgnc data/sl_screens/raw/hgnc/hgnc_complete_set.txt --out data/sl_studies/rebuild
```

### The default (SL protocol §26)

Unified multitask Stack-Large LoRA (`unified_u1`) trains SL ranking (CM-MIS sampling and the within-study, within-line pairwise
loss) and DepMap GeneEffect regression jointly from the first update on a shared conditional adapter. Use the same
config for all seeds.

```bash
for s in 0 1 2; do
  PYTHONPATH=data/models/stack/site hpc/run.sh sl-unified configs/sl/unified_u1.yaml --seed "$s" --run-id "unified_u1_seed${s}"
done
```

### Symmetric SL heads (roadmap §1.3.3)

Two arms are `unified_u1` with another SL head (`unified.head`). `sym_linear` is one linear layer and `sym_mlp` is an
MLP with one hidden layer of `model.head_hidden` (64). Both read `[V_A + V_B ; V_A * V_B]` of the line in one pass:
no reference input and no `combinatorial` flag. Every other layer and the LoRA start as in `unified_u1` at the same
seed. Six runs:

```bash
for head in sym_linear sym_mlp; do
  for s in 0 1 2; do
    PYTHONPATH=data/models/stack/site hpc/run.sh sl-unified "configs/sl/unified_u1_${head}.yaml" --seed "$s" --run-id "unified_u1_${head}_seed${s}"
  done
done
```

Two more arms keep the two parts of the default's head and add an MLP with one hidden layer of `model.head_hidden`.
`decoupled_mlp` is `MLP_p(phi2(Vr)) + MLP_d(phi2(V) - phi2(Vr))` with no flag and no zero layer. `decoupled_res_mlp`
is the default's head plus `MLP_d(phi2(V) - phi2(Vr))`, whose last layer starts at zero. Six runs, one for each GPU
(2026-12-30; a second container, port 30757, has four more GPUs on the same files):

```bash
for head in decoupled_mlp decoupled_res_mlp; do
  for s in 0 1 2; do
    PYTHONPATH=data/models/stack/site hpc/run.sh sl-unified "configs/sl/unified_u1_${head}.yaml" --seed "$s" --run-id "unified_u1_${head}_seed${s}"
  done
done
```

The three runs `unified_u1_decoupled_mlp_zero_start_seed{0,1,2}` are of commit `9611d3c3`, in which the last layer of
`MLP_d` of `decoupled_mlp` started at zero.

### State-transition operator (roadmap §1.3.4)

Two arms replace the pair head of `unified_u1` with an operator form (`unified.form: operator`): a gene moves the
state of the line, one readout gives GeneEffect, and the SL score is the second difference of the readout under the
two genes. `unified_operator` keeps the default's one-token state. `unified_operator_tokens` (`unified.tokens: 8`)
loads a row for each cell and reads the cells of a line as 8 tokens. A run also writes
`scores/embedding_lethality.parquet` (the main effects with the epistasis, in no loss) and, in `metrics.json`,
`operator` (the gate, the scale of the score, the size of the epistasis, the SL metrics of the lethality score
and the rows with a gene without a vector for each split). A run needs 56 GiB of GPU memory with one token and
60 GiB with 8 (a row for each of the 677,095 cells is on the GPU). Six runs:

```bash
for arm in operator operator_tokens; do
  for s in 0 1 2; do
    PYTHONPATH=data/models/stack/site hpc/run.sh sl-unified "configs/sl/unified_${arm}.yaml" --seed "$s" --run-id "unified_${arm}_seed${s}"
  done
done
```

The twelve runs of §1.3.3 and §1.3.4, one for each GPU, a seed at a time (port 30838, 2026-12-29):

```bash
(PYTHONPATH=data/models/stack/site setsid nohup sh -c 'for s in 0 1 2; do hpc/run.sh sl-embedding-queue \
  --gpus 0,1,2,3 --seed $s configs/sl/unified_u1_sym_linear.yaml configs/sl/unified_u1_sym_mlp.yaml \
  configs/sl/unified_operator.yaml configs/sl/unified_operator_tokens.yaml; done' \
  > outputs/launches/operator_and_symmetric_heads_f543877b.log 2>&1 < /dev/null &)
```

The diagnostics of these runs (`src.experiments.sl.unified_diagnostics`) read and patch the selected weights of the
five runs of a seed with nnsight. They train no model and score the validation rows only. One call takes one GPU and
about 60 GiB of its memory. The token arm has other inputs, so it comes after the four runs that share one load of
the data. Each run gets `<out>/<run>.json`, and the runs of the shared form `<out>/swap.json`.

```bash
for s in 0 1 2; do (CUDA_VISIBLE_DEVICES=$s PYTHONPATH=data/models/stack/site setsid nohup hpc/run.sh \
  sl-unified-diagnostics --out outputs/sl/unified_diagnostics/seed$s \
  outputs/sl/unified/unified_u1_seed$s outputs/sl/unified/unified_u1_sym_linear_seed$s \
  outputs/sl/unified/unified_u1_sym_mlp_seed$s outputs/sl/unified/unified_operator_seed$s \
  outputs/sl/unified/unified_operator_tokens_seed$s \
  > outputs/launches/unified_diagnostics_seed$s.log 2>&1 < /dev/null &); done
```

### Unified transformer backbone (roadmap §1.3.5)

`unified_encoders` is `unified_u1` with the two token encoders (`unified.encoders`): the gene vector is the output of
a stack over the tokens of the gene's sources, and a line is the token of its mean cell and `programs` program tokens.
Its SL head has a flag input of zero. `unified_encoders_contrast` (`unified.contrast: true`) centres the pair term of
the head over a fixed panel of 512 genes. `unified_encoders_operator` (`unified.encoders.operator_layers`) has an
operator on the state tokens in the place of the read and the adapter. Like `unified_operator_tokens`, each loads a
row for each cell. At the sizes of the configs, on one H20 GPU (20 updates, 2026-12-30): the baseline and the
contrast arm train at 1.1 updates a second with 63 GiB of GPU memory, and their scoring takes 9 and 15 minutes;
the operator arm trains at 0.7 updates a second with 79 GiB (88 GiB in scoring), and its scoring takes 30
minutes. A run writes `scores/embedding_no_pair_term.parquet`
and, in `metrics.json` under `representation` and under `sizes` of each check of `history`, `tokens` (effective
rank and cosine of the program tokens), `head_input` and, for the operator, `state_change`.

The encoders need `x-transformers` (2.35.31 in `uv.lock`). `.venv-tx1` reads the packages of `.venv`, so install it
without its dependencies, then install only those that the import reports as missing (`assoc-scan`,
`accelerated-scan`, `einops`, `einx`, `frozendict`, `loguru`, `torch-einops-utils`). It needs torch 2.5 or later.

```bash
UV_HTTP_TIMEOUT=300 uv pip install --python .venv-tx1/bin/python --no-deps x-transformers==2.35.31
.venv-tx1/bin/python -c "from x_transformers import Encoder"
```

Use a separate checkout for new runs while older search workers still start fold processes.
New unified searches use `outputs/sl/search/<config stem>_line_study/`. Keep the old journals and
checkpoints separate. Use a new run ID or queue tag for training with pooled studies.

The three configs have `unified.bf16: true`: the transformer layers (Stack-Large, the two token encoders, the
operator) run in bfloat16 on a GPU, and the weights, the scores and the losses stay float32. The Stack-Large
pass with the LoRA gradients holds 2.6 GiB for 4 sets of cells in bfloat16 and 4.7 GiB in float32. In float32 a fit
holds 63 to 88 GiB, and an operator of width 384 with 4 layers and 9 state tokens does not fit in an H20 GPU.

The size search comes first: one study for the baseline and one for the operator arm, 24 trials each. A trial is
one fit on the fixed SL split (`folds: 1`), scored on the validation lines, so a worker runs one trial on each GPU
(a worker runs `--trials` trials; more workers on the same study share its journal). `results.md` of a study has
each trial, the trained weights of its model, and the mean of the trials at each choice of a name; `best.yaml` has
the best trial's values as a config that `sl-unified` runs (with `best_base.yaml`). A trial's run ends after its fit
(`sl-unified --fit-only`): the selected check has the validation metrics, and the run writes no score and reads no test line. The baseline study starts from three sizes: the base's and the next two best of the stopped 5-fold study
(`outputs/sl/search/search_encoders`, trials 6 and 3), put in the new journal with `study.enqueue_trial` before
the worker starts. A person chooses the sizes from the table and writes them into the three configs (the
contrast arm takes the baseline's).

```bash
PYTHONPATH=data/models/stack/site hpc/run.sh sl-search configs/sl/search_encoders.yaml --gpus 0,1,2,3 --trials 24
PYTHONPATH=data/models/stack/site hpc/run.sh sl-search configs/sl/search_encoders_operator.yaml --gpus 0,1,2,3 --trials 24
```

Then the nine runs:

```bash
for arm in encoders encoders_contrast encoders_operator; do
  for s in 0 1 2; do
    PYTHONPATH=data/models/stack/site hpc/run.sh sl-unified "configs/sl/unified_${arm}.yaml" --seed "$s" --run-id "unified_${arm}_seed${s}"
  done
done
```

The diagnostics (`sl-unified-diagnostics`, above) read these runs too. For a model with the token encoders, the file
of a run also has `line` and `sources`. `line` has the validation metric with a patch of the state tokens of the
line, of one token, of the pass without a gene, of a layer of the operator or of the line part of `V`, and the reads
of 64 genes in every validation line. `sources` has the attention of the gene token over the sources and the metric
without each source. A folder without `best.pt` (a fit of the search) gives the selected weights of its `resume.pt`.
One call takes one GPU.

```bash
for s in 0 1 2; do (CUDA_VISIBLE_DEVICES=$s PYTHONPATH=data/models/stack/site setsid nohup hpc/run.sh \
  sl-unified-diagnostics --out outputs/sl/unified_diagnostics_encoders/seed$s \
  outputs/sl/unified/unified_encoders_seed$s outputs/sl/unified/unified_encoders_operator_seed$s \
  > outputs/launches/unified_diagnostics_encoders_seed$s.log 2>&1 < /dev/null &); done
```

The checks of the state of the line (`src.experiments.sl.state_checks`) read one run, or one fit of the search, in
a call: patches of the line part of the gene-in-line vector on the validation rows, the distance of the lines with
cells from the bulk-only lines at the state, and a ridge from the state to the GeneEffect residual. They train no
model and read no test line. A call takes one GPU and about 7 minutes and writes `<out>/<run>.json`.

```bash
i=0; for r in unified_u1_seed0 search_encoders_line_study_trial015_fold0 \
  search_encoders_operator_line_study_trial024_fold0; do
  (CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=data/models/stack/site setsid nohup \
  hpc/run.sh sl-state-checks --out outputs/sl/state_checks/$(git rev-parse --short HEAD) outputs/sl/unified/$r \
  > outputs/launches/state_checks_$r.log 2>&1 < /dev/null &); i=$((i+1)); done
```

With `--bound` a call writes the bound alone: the validation metric of the run's score plus two terms of the
measured GeneEffect residual of the two genes of a pair, on the validation lines with GeneEffect.

```bash
(CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=data/models/stack/site setsid nohup \
  hpc/run.sh sl-state-checks --bound --out outputs/sl/state_checks/bound_$(git rev-parse --short HEAD) \
  outputs/sl/unified/search_encoders_line_study_trial015_fold0 \
  > outputs/launches/state_checks_bound.log 2>&1 < /dev/null &)
```

The line-contrast operator (`unified.encoders.line_contrast`, with `programs: 0`) has one state token of a line.
An SL step reads `line_contrast` lines of each kind (with cells, or bulk-only) that the CM-MIS sampler gives it:
the sampler's lines and fill lines from the other SL training lines of the kind. A check also writes the cells of
the SL training lines again from the encoder, and the scoring step those of the GeneEffect fit lines.
`unified_line_contrast_residual` has the gene-mean term and the residual term of GeneEffect in its loss
(`unified.geneeffect: mean_residual`); `unified_line_contrast`, the control, has the gene-mean term alone. The size
search is of the arm with the residual, one fit at seed 0 for a trial.

```bash
PYTHONPATH=data/models/stack/site hpc/run.sh sl-search configs/sl/search_line_contrast.yaml --gpus 0,1,2,3 --trials 16
for arm in line_contrast line_contrast_residual; do
  PYTHONPATH=data/models/stack/site hpc/run.sh sl-unified configs/sl/unified_$arm.yaml --run-id unified_${arm}_seed0
done
```

The two tracked configs have the start sizes. The fits at the chosen sizes (2027-01-01) ran the search's
`best.yaml`, and for the control a copy of it with `geneeffect: mean`. A fit is 63 minutes and 74 minutes with
scoring, at a peak of 56 GiB on one GPU; the search of 16 trials took 4.2 hours on four GPUs. A fit is
deterministic, so the run of `best.yaml` repeats the best trial.

```bash
S=outputs/sl/search/search_line_contrast_line_study
sed 's/geneeffect: mean_residual/geneeffect: mean/' $S/best.yaml > outputs/launches/line_contrast_control_best.yaml
PYTHONPATH=data/models/stack/site hpc/run.sh sl-unified $S/best.yaml --run-id line_contrast_residual_best_seed0
PYTHONPATH=data/models/stack/site hpc/run.sh sl-unified outputs/launches/line_contrast_control_best.yaml --run-id line_contrast_control_best_seed0
```

For a run of the line-contrast operator `sl-state-checks` writes the patches by the terms of its head
(`protocol`), the model's GeneEffect on the early-stop and validation lines (`geneeffect`), and the same with a
ridge from the line part in the place of the residual readout (`geneeffect_ridge`, `ridge_explained_on_fit`).

`sl-unified-diagnostics` reads a run of the line-contrast operator with nnsight (`contrast`, for the validation
rows and for the SL training rows): the metric with the state of the line patched (another line, the mean state,
the first principal axes of the states of the SL training lines), with a part of the line part patched (its mean
over the lines for each gene, the part that is equal for every gene of a line, the gene-by-line rest) and without
each term of the head; the shares of those parts in the layers of the transition; and the gradient of the SL
loss and of each GeneEffect term at the gene encoder, the transition and the cell-state encoder (`gradients`).
One call takes one GPU and 11 minutes for a run.

```bash
i=0; for r in line_contrast_residual_best_seed0 line_contrast_control_best_seed0; do
  (CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=data/models/stack/site setsid nohup \
  hpc/run.sh sl-unified-diagnostics --out outputs/sl/unified_diagnostics_line_contrast/$r outputs/sl/unified/$r \
  > outputs/launches/unified_diagnostics_$r.log 2>&1 < /dev/null &); i=$((i+1)); done
```

### Representation studies (roadmap §1.2)

Eight configs change one part of Stack-Large LoRA each (`model.representation`; `src.experiments.sl.embedding`). The
run id is `<config stem>_seed<N>`. A run takes one GPU and keeps its states in `states/` (`initial.pt`,
`stage_one.pt`, `frozen.pt`, and `whole_model.pt` when the frozen phase is chosen) and its target statistics in
`geneeffect_statistics.npz`. The runs of §1.2.1 to §1.2.4 were made before `frozen.pt` was kept.

| Question | Config | Change | Direct comparison |
|---|---|---|---|
| §1.2.1 | `ge_linear` | Learned linear GeneEffect readout | `stack_lora` |
| §1.2.1 | `ge_mlp` | MLP GeneEffect readout | `stack_lora` |
| §1.2.2 | `ge_mlp_multiplicative` | Multiplicative fusion | `ge_mlp` |
| §1.2.2 | `ge_mlp_film` | FiLM fusion | `ge_mlp` |
| §1.2.3 | `ge_mlp_residual` | Residual GeneEffect target | `ge_mlp` (the adapter, chosen in §1.2.2) |
| §1.2.3 | `ge_mlp_mean_residual` | Mean and residual readouts | `ge_mlp` (the adapter, chosen in §1.2.2) |
| §1.2.4 | `ge_mlp_width512` | Shared width 512 | The model chosen in §1.2.3 |
| §1.2.4 | `ge_mlp_width768` | Shared width 768 | The model chosen in §1.2.3 |

The configs of §1.2.4 have the full target. If §1.2.3 selects another target, set `target` and `parent` in them and run them again. Run the two halves of a
question on the two containers. The same list with `--shard 0/2` and `--shard 1/2` gives each container half of the
runs.

```bash
for s in 0 1 2; do
  PYTHONPATH=data/models/stack/site hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --shard 0/2 --seed "$s" \
    configs/sl/ge_linear.yaml configs/sl/ge_mlp.yaml configs/sl/ge_mlp_multiplicative.yaml configs/sl/ge_mlp_film.yaml
done
```

The states of the default model come from a replay that scores no test row:

```bash
PYTHONPATH=data/models/stack/site CUDA_VISIBLE_DEVICES=0 hpc/run.sh sl-embedding configs/sl/cm_mis.yaml \
  --seed 0 --run-id stack_lora_seed0_replay --validation-only --keep-states
```

### Unified SL multitask study (roadmap §1.3.1)

`sl-unified` trains SL ranking with GeneEffect and the measured Perturb-seq response from the first update
(`src/experiments/sl/unified.py`; no frozen phase and no checkpoint of another run). Each of the 24 configs
`configs/sl/unified_<arm>.yaml` inherits the base model settings (`base: configs/sl/cm_mis.yaml`) with one arm. `unified_u1` is the default SL model (SL protocol §26). P is the target of
64 response components and H the response on 2,000 variable genes.

| Arms | Model | Losses |
|---|---|---|
| `u0`, `u1`, `u2p`, `u2h` | One shared adapter | SL; SL and GeneEffect; the three tasks |
| `u3`, `u4p`, `u4h` | A private adapter for each task | SL and GeneEffect; the three tasks |
| `g0` | The score of the gene vectors alone (no encoder) | SL |
| `g1`, `g3p`, `g3h` | The gene-vector score plus a bounded change from each branch | SL and GeneEffect; the three tasks |
| `g2`, `g4p`, `g4h` | The same with a gate on each branch | SL and GeneEffect; the three tasks |
| `g5p`, `g5h` | `g4` with the branches read without a gradient from SL | The three tasks |
| `gc` | The model of `g4` | SL alone: no decoder and no auxiliary batch |
| `gnp`, `gnh` | `u2` with GradNorm task weights | The three tasks |
| `fm1`, `fm2p`, `fm2h`, `fm3p`, `fm3h` | `u1` or `u2` with ForkMerge | Two or three branches of 200 updates, merged on validation |

The response targets are built once on a CPU and never written again. Every run with a response loss checks their
digests (`record.json`), and their split must be the run's split. The manifest of 2026-12-17 holds 54,244 profiles (48,885 for the fit, 5,359 of the held targets) of 17,323 targets in 22 lines and 17 source groups; the 64 components hold 73.6% of the variance of the shrunk fit responses. The build took 28 minutes and 155 GiB of host memory at most.

```bash
hpc/run.sh sl-unified-response configs/sl/cm_mis.yaml --out data/perturbseq/v1/unified_response
```

A run writes `outputs/sl/unified/<run id>/`: `run_manifest.json` (the digests of the config, the inputs and the
weights as built, with the code revision of the first start), `states/initial.pt`, `resume.pt` (the state after each check of 200 updates), `best.pt`, `scores/`,
`predictions.parquet` (an arm with GeneEffect) and `metrics.json`. A run that stopped goes on from `resume.pt` under
the same digests. `--smoke N` checks the code path with two checks of `N` updates under `outputs/sl/unified_smoke/`.

```bash
PYTHONPATH=data/models/stack/site CUDA_VISIBLE_DEVICES=0 hpc/run.sh sl-unified configs/sl/unified_fm3h.yaml \
  --run-id unified_fm3h_smoke --smoke 10
```

`configs/sl/unified_queue.txt` holds the 24 configs in the launch order. The same list with `--shard 0/2` on one
container and `--shard 1/2` on the other gives each 12 runs for a seed, four at a time. A failed run does not stop
the queue; the same command again passes over the finished runs and goes on with the others.

Measured on the H20 with four runs in each container (2026-12-17, 20 updates in each check): a run takes 56 GiB of
GPU memory and 23 GiB of host memory at most (19 GiB of GPU memory with SL alone), and 9 minutes for the load and the
scoring.

| Run | Updates in a second | Time of 30 checks |
|---|---|---|
| SL alone with the encoder (`u0`, `gc`) | 5.0 | 0.5 h |
| SL and GeneEffect | 1.4 | 1.4 h |
| The three tasks | 1.2 | 1.6 h |
| ForkMerge with three branches (`fm3p`, `fm3h`) | 2.6 (branch updates) | 2.5 h |

`g0` takes 10 minutes. A run stops before 30 checks after five checks without a better validation score. The 12 runs
of a seed in one container are at most 20 GPU hours, so a seed takes 5 hours at most and the three seeds 15 hours.

```bash
for s in 0 1 2; do
  PYTHONPATH=data/models/stack/site hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 --shard 0/2 --seed "$s" \
    $(cat configs/sl/unified_queue.txt)
done
```

### Perturb-seq probe

`sl-stage-one-vectors` runs stage one alone of an `sl-embedding` config (the same seed and draws as a full run) and
writes the model before any SL update and its gene vectors V(g, c) of the SL training lines to
`outputs/sl/stage_one_vectors/<id>/` (`stage_one.pt`, `vectors.npz`, `record.json`; one GPU, about 15 minutes).
`hpc/stack/embed_perturbseq.py` writes the mean frozen Stack-Large embedding of each population beside the response
sums (`stack_mean.npy`, `stack.json`; one GPU, about 4,000 cells a second after the dataset is read into memory); a
dataset without it has no `stack_delta` setting in the probe.
`sl-perturbseq-probe` (`src.experiments.sl.perturbseq_probe`, `configs/sl/perturbseq_probe.yaml`) then fits the readers
of measured responses against V on one GPU. It writes pooled metrics in `studies.parquet` and retains the source
screen counts in `coverage.csv`. Use a new run ID for probes and representation audits if the previous run stored
per-screen metrics. The probe writes each source stratum under
`outputs/sl/perturbseq_probe/<id>/strata/` as it ends and skips a finished stratum. With `--datasets`, several calls
share one run id; the call without `--datasets` runs what remains, then the cross-line contrasts
(`src.experiments.sl.perturbseq_lines`, into `lines/`) and the historical K-562 check
(`src.experiments.sl.perturbseq_gi_check`, into `gi_check/`), and writes the tables.

```bash
PYTHONPATH=data/models/stack/site CUDA_VISIBLE_DEVICES=0 hpc/run.sh sl-stage-one-vectors configs/sl/cm_mis.yaml \
  --run-id stack_lora_seed0 --device cuda
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=data/models/stack/site:. .venv-tx1/bin/python hpc/stack/embed_perturbseq.py \
  --spec configs/data/perturbseq_sources.json --dataset replogle2022_k562_gwps
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 hpc/run.sh sl-perturbseq-probe configs/sl/perturbseq_probe.yaml \
  --run-id perturbseq_probe --device cuda --datasets replogle2022_k562_gwps
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 hpc/run.sh sl-perturbseq-probe configs/sl/perturbseq_probe.yaml \
  --run-id perturbseq_probe --device cuda
```

### Representation audit

`sl-representation-audit` (`src.experiments.sl.representation_audit`, `configs/sl/representation_audit.yaml`) reads
V(g, c) of one seed at three states: the model as built, the model after stage one (`sl-stage-one-vectors`) and the
`best.pt` of the full run. It trains no model and encodes no validation or test line. It needs `nnsight` in
`.venv-tx1` (`uv pip install --no-deps nnsight==0.8.4 greenlet websocket-client zstandard httpx httpcore sniffio`).
The `extract` step writes V in float32 (about 19 GB a state, 30 GB of GPU memory, 8 minutes) and the gradients; the
other steps read its files. The `sl` step has one task for each state and SL training line: `--shard I/N` splits
them, several shards share a GPU, and the call without `--shard` runs what remains, then the held-line readers.
Output: `outputs/sl/representation_audit/<id>/` (`tables/`, `figures/`, `audit.md`).

```bash
PYTHONPATH=data/models/stack/site CUDA_VISIBLE_DEVICES=0 hpc/run.sh sl-representation-audit \
  configs/sl/representation_audit.yaml --run-id stack_lora_seed0_float32 --device cuda \
  --steps extract,geometry,geneeffect,responses
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$((i % 4)) OMP_NUM_THREADS=6 hpc/run.sh sl-representation-audit \
    configs/sl/representation_audit.yaml --run-id stack_lora_seed0_float32 --device cuda --steps sl --shard $i/8 &
done; wait
CUDA_VISIBLE_DEVICES=0 hpc/run.sh sl-representation-audit configs/sl/representation_audit.yaml \
  --run-id stack_lora_seed0_float32 --device cuda --steps sl,report
```

### Diagnostics of the representation arms

These commands find why the learned readouts and fusions of §1.2 rank SL pairs worse than Stack-Large LoRA
(`configs/sl/arm_diagnostics.yaml`). No stage one trains again.

1. `sl-embedding --start RUN_DIR` starts a run from the kept state of a finished run: `states/frozen.pt`, or without
   it `states/stage_one.pt`. The two configs can differ in `stage_two.geneeffect_weights` only.
   `ge_mlp_frozen` trains the frozen phase of `ge_mlp` again (about 3 minutes, no test row). It is valid when
   `tables/replay.csv` of the report shows no difference from the recorded validation history.
2. `ge_mlp_joint_sl_only` and `ge_mlp_joint_ge_0p1` train the whole-model phase of `ge_mlp` from that frozen state,
   with the GeneEffect weight 0 and 0.1. The draws are those of `ge_mlp`. A run takes one GPU and about 60 GB.
3. `sl-arm-diagnostics` (`src.experiments.sl.arm_diagnostics`) reads the kept states of one arm and seed on the SL
   training lines and the validation lines. It needs `nnsight`, one GPU and about 60 GB. It encodes no test line.
4. `sl-arm-diagnostics-report` (`src.experiments.sl.arm_diagnostics_report`, CPU) reads the score files of the runs
   and the diagnostics. Output: `outputs/sl/arm_diagnostics/<id>/report/` (`report.md`, `tables/`, `figures/`).

```bash
export PYTHONPATH=data/models/stack/site
for s in 0 1 2; do
  CUDA_VISIBLE_DEVICES=$s hpc/run.sh sl-embedding configs/sl/ge_mlp_frozen.yaml --seed $s \
    --run-id ge_mlp_frozen_seed$s --start outputs/sl/embedding/ge_mlp_seed$s --validation-only &
done; wait
for s in 0 1 2; do for arm in ge_mlp_joint_sl_only ge_mlp_joint_ge_0p1; do
  hpc/run.sh sl-embedding configs/sl/$arm.yaml --seed $s --run-id ${arm}_seed$s \
    --start outputs/sl/embedding/ge_mlp_frozen_seed$s      # one GPU each: set CUDA_VISIBLE_DEVICES
done; done
CUDA_VISIBLE_DEVICES=0 hpc/run.sh sl-arm-diagnostics configs/sl/arm_diagnostics.yaml \
  --run-id arm_diagnostics --arm ge_mlp --seed 0           # each arm of the config at seeds 0, 1 and 2
hpc/run.sh sl-arm-diagnostics-report configs/sl/arm_diagnostics.yaml --run-id arm_diagnostics
```

### Pooled SL scores (Table II)

Run on CPU from a clean checkout. Use a new output directory. The scorer checks
the archived row digest under `arm_diagnostics/arm_diagnostics/stack_lora_seed0`,
the split and each run identity. It needs the original `embedding` folders for
the 11 models in [the scorer](../src/experiments/sl/pooled_pairs.py) at seeds 0–2.
Use the original line-specific predictions. Training and Table I selection do not change.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-tx1/bin/python -m src.experiments.sl.pooled_pairs \
    --root outputs/sl --out outputs/sl/pooled_pairs/v1
```

Check `manifest.json` for completion. The run writes the observation masks,
coverage by pool and screen, seed scores, means, sample SDs, paired AUROC
intervals and the scores inside each screen with both classes (`screens.csv`).
See [pool definitions](../docs/04-sl-ranking-protocol.md#table-ii-pooled-pair-diagnostic).

To score arms of the unified study, name them. The run reads
`unified/<arm>_seed{0,1,2}/scores/embedding.parquet`; the first arm is the reference
of the paired AUROC differences. It takes less than one minute for two arms.

```bash
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 .venv-tx1/bin/python -m src.experiments.sl.pooled_pairs \
    --root outputs/sl --out outputs/sl/pooled_pairs/unified_decoupled_mlp \
    --unified unified_u1 unified_u1_decoupled_mlp
```

### Deferred pair-holdout feasibility study

CPU only, about 18 minutes. It reads the labels and the SL split and changes neither. It writes the pair overlap of
studies and lines, the line-reassignment paths, the pair-holdout counts for seeds 0 to 9 and the random-score spread
(design: `docs/specs/2026-12-17-unseen-pair-benchmark-design.md`, local).

```bash
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 .venv/bin/python -m src.experiments.sl.pair_split_feasibility \
    --out outputs/sl/pair_split_feasibility
```

## CM-MIS budget search

`sl-cm-mis-search` runs the adaptive TPE search of the CM-MIS sampler's `b_mac`,
`l_mac` and `k_blk` (`sl.cm_mis_search`, `configs/sl/cm_mis_search.yaml`). Each trial is
one `sl-embedding --validation-only --wandb` run at seed 0. Check packing and GPU memory
on one GPU first, then start one worker for the four GPUs:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=data/models/stack/site setsid nohup hpc/run.sh sl-cm-mis-search configs/sl/cm_mis_search.yaml --preflight > outputs/launches/cm_mis_search_preflight.log 2>&1 &
PYTHONPATH=data/models/stack/site setsid nohup hpc/run.sh sl-cm-mis-search configs/sl/cm_mis_search.yaml --gpus 0,1,2,3 > outputs/launches/cm_mis_search_worker.log 2>&1 &
.venv-tx1/bin/python -m src.experiments.sl.cm_mis_report outputs/sl/cm_mis_search/cm_mis_search --baseline outputs/sl/embedding/<default run>
```

The study is `outputs/sl/cm_mis_search/<config stem>/` (`leaderboard.md`, `trials/`,
`report/`). A worker that starts again goes on from the journal. W&B runs are offline under
each run's `wandb/` (the H20 has no W&B key): sync them with `wandb sync <dir>` where a key is set.

