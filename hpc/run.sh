#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: hpc/run.sh linear-model CONFIG [--run-id ID] [--experiments A,B]   (linear model, CPU)
       hpc/run.sh pie-reproduce --run-id ID [--device cuda] [--steps fetch,download,evaluate,compare]   (PIE's released checkpoints, GPU)
       hpc/run.sh ladder-inputs CONFIG [--steps lines,cells,mean,programs,summaries|tx1] [--shard I/N]   (stage-one inputs; tx1 on a GPU)
       hpc/run.sh pie-precompute CONFIG --steps rescore|pilot|basis|full|assemble [--shard I/N] [--device cuda]   (frozen-PIE deltas, GPU)
       hpc/run.sh gene-sources proteins|afdb|esm|align|text ARGS   (the gene encoder's sources; text: texts in an open encoder's space)
       hpc/run.sh stage-one CONFIG [--run-id ID] [--fold K] [--device cuda]   (one stage-one run, 1 GPU)
       hpc/run.sh stage-one-queue --gpus 0,1,2,3 [--folds main,0,1,2,3,4] CONFIG...   (stage-one runs, one per listed GPU)
       hpc/run.sh stage-one-report CONFIG [--device cuda]   (a stage-one report over runs, 1 GPU)
       hpc/run.sh stage-one-linear-model CONFIG --run-id ID   (the default linear model refitted on the stage-one frame, CPU)
       hpc/run.sh sl-paris CONFIG --run-id ID [--genes N]   (PARIS, ported to Python, CPU, .venv-pie)
       hpc/run.sh sl-slidr CONFIG --run-id ID   (SLIdR, ported to Python, CPU)
       hpc/run.sh sl-baselines CONFIG --run-id ID   (baselines on the multi-study SL benchmark, CPU, .venv-pie)
       hpc/run.sh sl-conditional CONFIG --run-id ID   (the SL backbone: held-out reader, conditional score, head, CPU)
       hpc/run.sh sl-embedding CONFIG --run-id ID [--device cuda] [--seed N] [--keep-states]   (the gene-knowledge, cell-set SL model: GeneEffect pretraining, then the pair head, one GPU; --keep-states: also the model as built, after stage one and the best whole-model state)
       hpc/run.sh sl-embedding-queue --gpus 0,1,2,3 [--shard I/N] [--seed N] CONFIG...   (sl-embedding and sl-unified runs, one per listed GPU, run id <config stem>_seed<N>)
       hpc/run.sh sl-unified CONFIG --run-id ID [--device cuda] [--seed N] [--smoke UPDATES]   (one run of the unified SL multitask study: SL, GeneEffect and the response from the first update, one GPU, into outputs/sl/unified/<id>/; a run that stopped goes on from its resume.pt)
       hpc/run.sh sl-unified-diagnostics RUN_DIR... --out DIR [--gradient-steps N]   (reads and patches of the selected weights of finished unified runs of one seed, or of fits of the search, with nnsight, validation rows only, one GPU)
       hpc/run.sh sl-state-checks RUN_DIR... --out DIR   (what the selected weights of unified runs, or of fits of the search, take from the state of the line: patches on the validation rows, the two kinds of basal input and a ridge probe of the GeneEffect residual, one GPU, .venv-tx1 with nnsight)
       hpc/run.sh sl-unified-response CONFIG --out DIR   (CPU: the response targets of the unified study for the SL model of CONFIG, written once)
       hpc/run.sh sl-search CONFIG --gpus 0,1,2,3 --trials N   (one worker of an Optuna search of the SL model's hyperparameters, a cross-validation over lines with the folds of the config, the folds of a trial at once, one GPU for a run; study outputs/sl/search/<config stem>)
       hpc/run.sh sl-loss-search CONFIG --gpus 0,1,2,3   (one worker of the SL loss comparison: fixed-split Optuna studies of three losses and two controls at three seeds, validation-only runs, then the test scoring of the chosen checkpoints and the report; study outputs/sl/loss_search/<config stem>)
       hpc/run.sh sl-cm-mis-search CONFIG [--preflight | --gpus 0,1,2,3]   (one worker of the CM-MIS sampler search: a 24-trial TPE study of b_mac, l_mac, k_blk, validation-only runs logged to W&B offline; study outputs/sl/cm_mis_search/<config stem>)
       hpc/run.sh sl-pie-pass CONFIG --steps tables|pass [--shard I/N] [--device cuda]   (PIE's profile changes for the pie_change cache, GPU, .venv-pie)
       hpc/run.sh sl-gene-in-line CONFIG --steps tx1_gene|pie_change|wide_expression|cell_spread|paralog_buffer|complex_buffer|partner_low|depmap_mutation|depmap_copy_number|line_cellosaurus_text|line_lineage|line_dna_signatures|line_rppa|line_metabolites|line_mirna|line_histone|protein_abundance|promoter_methylation|bulk_tx1 [--shard I/N]   (the gene-in-line caches and the context-input tables of the SL model, one step for each call: Tx1-3B on a GPU, the other steps on CPU)
       hpc/run.sh sl-second-order CONFIG --steps residuals|reporters_v2|dna_gated_v2|natloss_v2 [--device cuda]   (the second-order pair-channel caches of the SL model: natloss_v2 on a GPU, the other steps on CPU)
       hpc/run.sh perturbseq-responses --spec configs/data/perturbseq_sources.json [--dataset NAME ...] [--rebuild]   (the per-population sums of the Perturb-seq cells that the response and its noise need, CPU, into data/perturbseq/v1/responses/)
       hpc/run.sh sl-stage-one-vectors CONFIG --run-id ID [--device cuda]   (stage one alone of an sl-embedding config: the model before any SL update and its gene vectors V(g, c), into outputs/sl/stage_one_vectors/<id>/)
       hpc/run.sh sl-perturbseq-probe CONFIG --run-id ID [--device cuda]   (what measured Perturb-seq responses add to V for SL: the coverage audit, the noise summaries and the reader fits, into outputs/sl/perturbseq_probe/<id>/)
       hpc/run.sh sl-representation-audit CONFIG --run-id ID [--steps extract,geometry,geneeffect,responses,sl,report] [--shard I/N] [--device cuda]   (what V(g, c) holds at the start, after stage one and after stage two: geometry, two-way parts, gradients and frozen readers, into outputs/sl/representation_audit/<id>/)
       hpc/run.sh sl-arm-diagnostics CONFIG --run-id ID --arm ARM --seed N [--device cuda]   (the kept states of one arm of the representation studies at one seed: parts of V, change between states, SL and GeneEffect gradients, fusion layers; no test line; into outputs/sl/arm_diagnostics/<id>/<arm>_seed<N>/)
       hpc/run.sh sl-arm-diagnostics-report CONFIG --run-id ID   (CPU: the SL tables of the arms from their score files, with the diagnostics, into outputs/sl/arm_diagnostics/<id>/report/)
PYTHON_BIN overrides the H20 .venv-tx1/bin/python environment; pie-reproduce,
pie-precompute and the stage-one commands except stage-one-linear-model always run in
.venv-pie.
`linear-model` runs the named experiments (default: all) of a linear model
config: every bridge setting, block set and penalty, scored on validation and
test, into outputs/linear_model/<id>/ (rows/, results.md).
`pie-reproduce` fetches PIE's released checkpoints, scores them with the
vendored PIE on their test splits and compares the released metrics, into
outputs/pie_reproduction/<id>/ (results.md); PIE's assets go to data/pie/
(HF_ENDPOINT defaults to https://hf-mirror.com).
`ladder-inputs` writes the stage-one inputs of a configs/stage_one config under
its ladder_root; `pie-precompute` the frozen PIE's deltas beside them (one
process per --shard; the pilot report is read before `full`). `gene-sources`
runs one step of the gene sources: `proteins` (.venv-pie), `afdb` and `esm`
(ESM_PYTHON, default the H20's existing esm environment, with ESM_HF_HOME its
shared Hugging Face cache; hpc/esm/setup.sh builds .venv-esm), `align` (this
environment).
`stage-one` trains a configs/stage_one config (kind: train) into
outputs/stage_one/<task>/<run id, default the config stem>[__fold<K>]/ (best.pt,
predictions.parquet, V.npy, row.json); --fold K trains without frame fold K.
`stage-one-queue` runs every training config x fold lacking row.json, one
process per listed GPU, a GPU listed twice running two (other kinds of config are
skipped); `stage-one-report`
scores a report config's rows into outputs/stage_one/<task>/<config stem>/
(results.md); `stage-one-linear-model` writes the linear model reference the report and the
components reader read.
EOF
}

if [[ $# == 0 || $1 == --help || $1 == -h ]]; then
  usage
  exit 0
fi
command=$1
shift
case "$command" in linear-model|pie-reproduce|ladder-inputs|pie-precompute|gene-sources|stage-one|stage-one-queue|stage-one-report|stage-one-linear-model|sl-paris|sl-slidr|sl-baselines|sl-conditional|sl-embedding|sl-embedding-queue|sl-unified|sl-unified-diagnostics|sl-state-checks|sl-unified-response|sl-search|sl-loss-search|sl-cm-mis-search|sl-pie-pass|sl-gene-in-line|sl-second-order|perturbseq-responses|sl-stage-one-vectors|sl-perturbseq-probe|sl-representation-audit|sl-arm-diagnostics|sl-arm-diagnostics-report) ;; *) usage >&2; exit 2 ;; esac
if [[ $# == 0 ]]; then usage >&2; exit 2; fi
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
python_bin=${PYTHON_BIN:-"$repo_root/.venv-tx1/bin/python"}
# The ESM steps reuse the H20's existing esm environment and shared Hugging Face cache
# (ESM C 600M and ESM3-open at the pinned revisions); hpc/esm/setup.sh builds .venv-esm instead.
esm_python=${ESM_PYTHON:-/2023533015/ppi-mutation-ddg/.venv/bin/python}
esm_hf_home=${ESM_HF_HOME:-/2023533015/.cache/huggingface}
pie_environment() {
  export PIE_DATA_ROOT="$repo_root/data/pie" PIE_CACHE_DIR="$repo_root/data/pie/cache"
  export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
  # TLS handshakes from the H20 to hf-mirror's Xet redirect can exceed the 10 s default.
  export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-60} HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-60}
}
case "$command" in
  linear-model) exec "$python_bin" -m src.experiments.linear_model.linear_model "$@" ;;
  pie-reproduce)
    pie_environment
    exec "$repo_root/.venv-pie/bin/python" -m src.experiments.stage_one.pie_reproduction "$@" ;;
  ladder-inputs) exec "$python_bin" -m src.experiments.stage_one.ladder_inputs "$@" ;;
  pie-precompute)
    pie_environment
    exec "$repo_root/.venv-pie/bin/python" -m src.experiments.stage_one.pie_precompute "$@" ;;
  stage-one)
    pie_environment
    exec "$repo_root/.venv-pie/bin/python" -m src.experiments.stage_one run "$@" ;;
  stage-one-queue)
    pie_environment
    exec "$repo_root/.venv-pie/bin/python" -m src.experiments.stage_one queue "$@" ;;
  stage-one-report)
    pie_environment
    exec "$repo_root/.venv-pie/bin/python" -m src.experiments.stage_one report "$@" ;;
  stage-one-linear-model) exec "$python_bin" -m src.experiments.stage_one.linear_model_reference "$@" ;;
  sl-paris) exec "$repo_root/.venv-pie/bin/python" -m src.experiments.sl.paris "$@" ;;
  sl-slidr) exec "$python_bin" -m src.experiments.sl.slidr "$@" ;;
  sl-baselines) exec "$repo_root/.venv-pie/bin/python" -m src.experiments.sl.benchmark_baselines "$@" ;;
  sl-conditional) exec "$python_bin" -m src.experiments.sl.conditional "$@" ;;
  sl-embedding) exec "$python_bin" -m src.experiments.sl.embedding "$@" ;;
  sl-embedding-queue) exec "$python_bin" -m src.experiments.sl.embedding_queue "$@" ;;
  sl-unified) exec "$python_bin" -m src.experiments.sl.unified "$@" ;;
  sl-unified-diagnostics) exec "$python_bin" -m src.experiments.sl.unified_diagnostics "$@" ;;
  sl-state-checks) exec "$python_bin" -m src.experiments.sl.state_checks "$@" ;;
  sl-unified-response) exec "$python_bin" -m src.experiments.sl.unified_response "$@" ;;
  sl-search) exec "$python_bin" -m src.experiments.sl.search "$@" ;;
  sl-loss-search) exec "$python_bin" -m src.experiments.sl.loss_search "$@" ;;
  sl-cm-mis-search) exec "$python_bin" -m src.experiments.sl.cm_mis_search "$@" ;;
  sl-pie-pass)
    pie_environment
    exec "$repo_root/.venv-pie/bin/python" -m src.experiments.sl.pie_pass "$@" ;;
  sl-gene-in-line) exec "$python_bin" -m src.experiments.sl.gene_in_line "$@" ;;
  sl-second-order) exec "$python_bin" -m src.experiments.sl.second_order "$@" ;;
  perturbseq-responses) exec "$python_bin" -m src.data.builders.build_perturbseq_responses "$@" ;;
  sl-stage-one-vectors) exec "$python_bin" -m src.experiments.sl.stage_one_vectors "$@" ;;
  sl-perturbseq-probe) exec "$python_bin" -m src.experiments.sl.perturbseq_probe "$@" ;;
  sl-representation-audit) exec "$python_bin" -m src.experiments.sl.representation_audit "$@" ;;
  sl-arm-diagnostics) exec "$python_bin" -m src.experiments.sl.arm_diagnostics "$@" ;;
  sl-arm-diagnostics-report) exec "$python_bin" -m src.experiments.sl.arm_diagnostics_report "$@" ;;
  gene-sources)
    step=$1; shift
    case "$step" in
      proteins) exec "$repo_root/.venv-pie/bin/python" -m src.data.builders.embed_protein_sources --steps proteins "$@" ;;
      afdb) exec "$esm_python" -m src.data.builders.embed_protein_sources --steps afdb "$@" ;;
      esm)
        export HF_HOME="$esm_hf_home" HF_HUB_OFFLINE=1
        exec "$esm_python" -m src.data.builders.embed_protein_sources --steps esmc,esm3 "$@" ;;
      align) exec "$python_bin" -m src.data.gene_sources "$@" ;;
      text) exec "$python_bin" -m src.data.builders.embed_texts "$@" ;;
      *) usage >&2; exit 2 ;;
    esac ;;
esac
