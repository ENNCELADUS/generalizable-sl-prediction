"""The gene-knowledge, cell-set model on the multi-study SL benchmark (SL protocol
§5; git show c42e5d26^:docs/specs/2026-11-19-embedding-transfer-plan.md). One model
(``src/model/sl_embedding.py``), two stages:

1. Stage one, pretraining: GeneEffect itself of the fit lines, which are the labelled
   training-side lines, SL training lines included, but the early-stop lines, on one
   scale for every gene: ``(GeneEffect - centre) / scale``, with the mean and the SD of
   all the fit lines' values (``target_scale``). Thus the untrained model predicts one
   value for every gene, and a trained epoch can lower the loss. The epoch kept has
   the lowest loss on the early-stop lines: a fixed draw of patients of about 10% of
   the labelled single-cell training lines without an SL label (``stage_one_lines``).
   No held-out or excluded SL line, or line of its patient, enters stage one.
2. Stage two: the pair head on the frozen stage-one model, then the whole model with
   the GeneEffect loss kept at each weight of ``stage_two.geneeffect_weights``. Rows
   are the SL training lines' genetic screens with both classes, drawn as the benchmark
   weighs them (each line equal, then its studies, a study's screens, a screen's two
   classes). The validation normalized AUPRC (``SELECT``) selects the epoch of each
   phase and the phase (``choose_phase``). Test is scored once.

The pair head has the form ``model.head`` (``src.model.sl_embedding.HEADS``). Two config
sections add context inputs (design
docs/specs/history/2026-12-01-line-context-inputs-design.md). ``model.context_inputs``
maps a
name to a table of the lines (``table``: a parquet, ModelID x values; hpc/run.sh
sl-gene-in-line, the ``line_*`` steps), the number of principal ``components`` it is
read as (``null``: its columns) and its ``merge`` layer; ``read_context_input`` fits the
scale and the components on stage one's fit lines. ``model.gene_context_inputs`` maps a
name to a gene-in-line ``cache`` and its ``merge``; the name ``expression`` (``cache:
null``) is the line's own expression of the gene. A gene-level context input is read for
every line of the model, scaled on the fit lines; both kinds train in stage one and in
stage two. A line without a source reads zeros and a presence flag of 0.

A line with cells reads its basal mean token (bridged pseudo-bulk, as the SL backbone)
and one token for each cell (its cached Tx1-3B embedding): a random subset at each
training step (or none, at ``cells.dropout``), all of them at scoring. A bulk-only line
has the basal mean token alone. With ``cells.mean_token_dropout`` a line that has cells
at a training step loses its basal mean token at that rate and reads its cells alone
(at 1, at scoring too): the token cannot stand in for the cells (SL protocol §7).
``cell_embeddings`` names the cache of the cells'
embeddings (``<ModelID>/embeddings.npy``): Tx1-3B's, or another frozen model's
(CellNet's, ``hpc/cellnet/embed_lines.py``). The run stops if a line with cells is not
in it. With ``cell_embeddings: null`` no line reads a cell: the same model on the basal
mean token alone. With ``cells.subgroups`` (``count``, ``hidden``, ``heads``) the cells
of a line are replaced at load by its soft subgroups (``subgroup_tokens``: at most
``count`` centroids with weights; one subgroup is the mean cell embedding) and the
model reads them with the subgroup readout (``src/model/sl_embedding.py``; SL protocol
§8). ``bulk_cell_embeddings`` names a second cache, of the bulk-only lines (Tx1-3B on
pseudo-cells drawn from the line's bulk RNA; ``hpc/run.sh sl-gene-in-line --steps
bulk_tx1``): with it every bulk-only line of the model reads cells too, moved by the
constant offset between the two inputs on the fit lines that have both
(``bulk_cell_centre``; SL protocol §9). ``model.fusion`` is the
form of the fusion of a gene vector with the basal state
(``src.model.sl_embedding.FUSIONS``).

``model.knowledge_context`` (``null`` for none; SL protocol §11) is a context input that
changes the gene vector and not the basal state (``src.model.sl_embedding``,
``KNOWLEDGE_FORMS``): its ``table`` and ``components`` (as a context input; ``table:
null`` with an attention form: no input, a constant token, the trained control), its
``form``, and its schedule. ``joint: true``: the form trains with the backbone from the
first step of stage one. ``joint: false``: stage one has two parts, the model without
the form, then the context token map and the form alone on the frozen backbone, with
the weight decay ``weight_decay`` and the same early stop; the knowledge context keeps
that weight decay when the whole model trains in stage two. The pair-level form is a
part of the pair head: it trains in stage two alone (``joint: false``, ``weight_decay:
null``). A knowledge context needs ``line_term: null``.

Native basal routing (SL protocol §13): with ``cells.mean_token_dropout: 1``, no
``bulk_cell_embeddings`` and no cell dropout, a line with cells reads its cells alone
and a bulk-only line its bulk RNA alone. ``model.mean_token_fusion`` (``null``: one
fusion) gives the bulk-only lines a fusion of their own. ``alignment`` (``null`` for
none) holds the ``weight`` of the alignment loss and ``components``. With it, the
expression row of a line with cells and bulk RNA is that bulk RNA (its bulk read: the
line itself never reads the row), and the rows are scaled on the fit lines with bulk
RNA. ``components`` (``null``: the genes): the rows are read as that number of
principal components, fitted on the same lines (``principal_components``): a map from
6,523 genes learns the lines of the loss and not the map (SL protocol §13). Stage
one's loss adds, on the lines of a block that are in ``Data.paired`` (two or more),

    weight * sum || B - T ||^2 / (sum || T ||^2 + sum || sg(B) ||^2)
    T = sg(D_cells) - its mean over those lines      B = D_bulk - its mean over them

``D = V - u_g(c)`` is the part of ``V`` that the line gives (``GeneLineModel.read``);
the sums are over the genes and those lines. The loss has no unit: 0 when the two
reads give a line the same part, 1 when one of them gives the lines nothing, so its
weight does not change with the size of ``D``. ``sg`` stops the gradient, and the bulk
read's ``u_g(c)`` has none: the loss trains the bulk read alone (the basal mean token
map, its fusion and the gain of the state norm) to the coordinates of the cells' read.
The bulk read of such a line has no GeneEffect term. ``Data.paired`` holds the fit
lines with the two inputs but every ``HELD_PAIRED``-th (``Data.paired_held``): those
are never in the loss, and their two reads show if the alignment holds on a line
outside it. A weight of 0 gives no loss and keeps the telemetry
(``alignment_telemetry``, by epoch of stage one and at the chosen model; the
GeneEffect loss of the bulk-only SL training lines by epoch).

The basal read of a model that reads Tx1 alone (SL protocol §15).
``cells.components`` (``null``: the embedding; with one subgroup): the line's mean
cell embedding is read as that number of principal components, fitted on the fit
lines and scaled on them (``principal_components``). ``model.cell_token_zero_start:
false``: the cell token map does not end in a zero layer. ``stage_one.warmup_steps``:
the learning rate of each part of stage one rises in a line over its first steps (0:
none). ``stage_one.basal_weight_decay`` (``null``: the stage's): the weight decay of
the basal read (``GeneLineModel.basal_parameters``; none on a bias or a norm gain), in
stage one and when the whole model trains in stage two. ``stage_one.basal_part``
(``null``: none): after the backbone, the basal read trains alone on the same
GeneEffect loss, with every other weight frozen (the gene vectors stay as the
backbone's part left them, so the loss can fall only by the part of the line), at its
``learning_rate`` and with the same early stop; a knowledge context that trains after
the backbone trains after it.

``model.input_norm`` puts an RMSNorm before the basal mean token map and the context
token map. ``model.state_norm``: the fusion reads the basal state through an RMSNorm
with ``eps = 1`` (``src.model.sl_embedding``). ``stage_one.clip_norm`` and
``stage_two.clip_norm`` (``null`` for none)
limit the gradient norm of each step of the stage (the line term reads stage two's).
``stage_two.ema_decay`` (``null`` for none; SL protocol §14): each phase of stage two
keeps an exponential moving average of the weights it trains, over its steps; the
validation metric of an epoch is that of the averaged weights, and the epoch kept
holds them (``fit_epochs``).
Each scoring function runs the model in evaluation mode (``scoring``).

The line term (config section ``line_term``; ``null`` for none) trains last, on the
chosen phase; with ``line_term.joint`` it trains with the whole model in each
whole-model phase of stage two instead. The score of a row (line c, pair A, B) is

    s(c, A, B) = f(c, A, B) + D(c, A, B) - mean over r in R of D(r, A, B)

``f(c, A, B)``: the model's own score, the pair head of the chosen phase read in line
c (``pair_scores``). ``D(r, A, B)``: the line head on the pair read in line r (its
tokens) and on the gene-in-line features of A and B in line r (the line's own
expression with ``own_expression``, and the caches of ``gene_in_line``). ``R``: the SL
training lines with training rows (genetic screens with both classes); at a training
step, a draw of ``reference_lines`` of them. ``f`` and ``D`` of a line read the same
tokens. In the line-term phase only the line head and its input maps train, so ``f``
does not change, and the gene pair alone cannot fill the line term. Validation recall
in the top 10% of ``s`` selects the epoch (``max_epochs``, ``patience``,
``learning_rate``). ``line_term.input`` names what the line head reads: ``model``,
the pair head's input; ``genes``, the gene vectors of the frozen sources alone, so the
line term changes with the line only through the gene-in-line features. With
``line_term.cross_line``, the loss adds ``weight`` times a loss between two training
lines of one study for one pair, one with the SL call and one without it:
``softplus(-(s(c+) - s(c-)))``. A score that is the same in every line gives log 2.

The pair head in two parts and the stage-two objective (SL protocol §16).
``model.head: decoupled``: the score is the linear head on the reference input (the
fit lines' mean expression, no cells, no context input; ``reference_line``) plus a
line part with weights of its own (``src.model.sl_embedding``). The
``mean_input`` control of such a run is the first part exactly. ``stage_two.cross_line``
(``null`` for none; ``weight``, ``examples_per_step``): the pair loss of stage two
adds ``weight`` times the cross-line loss above on the model's own score
(``cross_line_loss``); with the head in two parts the first part is the same in the
two lines, so the loss trains the line part alone. ``model.pair_features`` (``null``
for none; ``wide_expression``, that gene-in-line cache): the score adds a linear term
on the pair-in-line features of the line minus the same features on the reference
input (``line_features``: there the scaled expression is 0, no gene is silenced and
the predicted dependency is the model's on the reference input). Both need
``line_term: null``.

``model.pair_channels`` (``{}`` for none; mapping ``{name: {cache, weight_decay}}``):
each channel's cache (``src.experiments.sl.second_order.read_pair_channel``) holds
per-pair-centred line x pair values, attached to ``Line.channels`` in ``one_line``
(and zeros in ``reference_line``, so ``mean_input`` reads 0 in every channel and each
``other_line`` control reads the other line's table; ``other_lines`` draws from the
benchmark lines that hold a value in every channel). Each channel trains a
zero-initialised bias-free linear term in its own optimizer group with its
``weight_decay`` in both phases of stage two, recorded in ``head_parts`` and
``counts``. Needs ``model.head: decoupled`` and ``line_term: null``.

The root-cause plan (``docs/specs/2026-12-09-sl-root-cause-improvement-design.md``
§4 and §4.1; the row values are in ``src.experiments.sl.row_values``, each from the
training rows alone). ``model.pair_lookup`` (``null`` for none; ``by_study``,
``weight_decay``): the score adds a zero-start linear term, as a pair channel named
``pair_lookup``, on what the other training lines say of the row's pair: its SL
fraction, its mean oriented continuous score and a flag, over every study; with
``by_study``, also over the row's own study, with weights of their own for each
stratum (``second_order.key_strata``). A training row never reads its own line; the
term is the same on every input of a line, so every control keeps it.
``stage_two.soft_target`` (``null`` for none; ``not_called``, ``called``): the target
of the pair loss of a training row is a piecewise-linear map of its oriented
continuous score's percentile inside its class in its screen, with the knots
(percentile, target) of each class (``row_values.soft_target``;
``called: [[0.0, 1.0]]``: a called row keeps 1); the draws and the benchmark labels
do not change. ``stage_two.mining`` (``null`` for none;
``pool``, ``beta``, ``warmup_epochs``, ``scope``): online hard example mining
(``mined_rows``), with its telemetry in each epoch of the history
(``mining_telemetry``); the warm-up starts again in each phase of stage two.
``stage_two.line_draw``: ``line``, a step draws its lines evenly; ``study``, it draws
a study evenly and then one of the study's training lines (the rows of the drawn line
are still those of all its studies). ``stage_two.row_draw``: ``replacement``, the
rows of a drawn line at the benchmark's rates with replacement; ``distinct``, a
quota of different rows of each class of each screen, with no copy of a row in a
visit, and the loss of a step the mean over every row of its lines
(``distinct_rows``; needs ``mining: null`` and ``line_term: null``);
``distinct_line_mean`` and ``distinct_root``, the same rows with each line equal
in the loss of a step, or with a line's weight the square root of its row count
(``LINE_WEIGHT``). ``stage_two.steps_per_epoch``, the steps between two validation
checks (an epoch of ``fit_epochs``, which ``max_epochs`` and ``patience`` count): a
number, or ``{passes: n}``: ``n`` passes, each one visit of every training line in a
shuffled order without replacement (``epoch_steps``; needs ``line_draw: line``,
``mining: null`` and ``line_term: null``).
``stage_two.focal_gamma`` (``null`` for none): the
focal loss on the target, 0/1 or soft (``target_loss``). The soft target, the mining
and the focal loss need ``line_term: null``.
``stage_two.score_loss`` (``null`` for none; the design
``docs/specs/history/2026-12-12-sl-v2-losses-design.md``): the pair loss reads each
training
row's class percentile q (``row_values.class_percentile``) with the 0/1 label as its
target, in both phases of stage two (``score_loss``); the draws do not change.
``{form: weighted, scale, not_called}``: the confidence-weighted cross-entropy, each
not-called row with q at the weight ``1 - 2 scale u(q)`` (``u``: the knots
``not_called``; ``row_values.confidence_weight``), the loss of a visit of a line
``sum(w b) / sum(w)``. ``{form: ordinal, weight, gap}``: the cross-entropy plus
``weight`` times the ordinal term of the visit (``ordinal_term``). It needs
``soft_target``, ``mining``, ``focal_gamma`` and ``line_term`` null.
``stage_two.cm_mis`` (``null`` for none; the keys ``CM_MIS``; the design
``docs/specs/2026-12-13-coverage-macro-mis-sampler.md``): Coverage-Macro Multiple
Importance Sampling in both phases of stage two. Entity the line, study the study,
screen a screen of the training rows; each step has every called row once in a pass
(``b_cov`` of them a step) and ``b_mac`` replay rows at the hierarchical target, at
most ``l_max`` lines, and the not-called rows of its screens from cyclic queues; the
loss is the importance-weighted within-screen pairwise softplus
(``cm_mis_loss``). ``line_draw``, ``row_draw``, ``lines_per_step`` and
``rows_per_line`` are not read. ``confidence_weighted: true`` weighs each negative by
the row weight of ``score_loss: {form: weighted}``; false needs ``score_loss: null``.
It needs ``soft_target``, ``mining``, ``focal_gamma``, ``cross_line`` and
``line_term`` null. Each epoch of the history gets the mean counts of its steps
(``cm_mis_record``).

The centred pair head (SL protocol §17). ``model.head: centered`` adds a centred
line-deviation term ``r . (phi2(c) - centre)`` to the linear head, where ``centre``
is the mean of ``phi2`` over the SL training lines (``Data.training_lines``, every
cell and no draw, each line with its own gene-level inputs; ``reference_line``), and
``r`` starts at zero and stays frozen in the frozen phase of stage two. The mean of
the score over the SL training lines equals ``s_pair``, which is the ``mean_input``
control. ``centered_detached`` detaches ``phi2(c) - centre`` in the ``r`` term, so
that term trains ``r`` alone and gives no gradient to the backbone.

Three options widen what the model reads of a line (design
docs/specs/history/2026-11-24-context-specific-sl-architecture-design.md, §5.4 and §6).
``space_measured_share``: the basal mean token reads the bulk genes that at least that
share of the labelled single-cell training lines measure (an unmeasured value takes the
training mean), not only the genes that every held-out line measures (``null``).
``bulk_training_lines``: the split file's bulk-only lines with a labelled row join stage
two's training lines; such a line reads its DepMap bulk RNA as the basal mean token's
input and has no cells, and stage one's fit lines do not change (they hold no line with
an SL label). ``line_term.pair_in_line``: the line head also reads the pair-in-line
features (``src.model.sl_embedding.pair_in_line``), from the line's wide expression (the
``wide_expression`` gene-in-line cache), the paralog and complex tables of the linear
model's reference and the model's own predicted dependency of each gene in the line (no
gradient).

``encoder`` (``null`` for none: the model reads the frozen cache alone; SL protocol
§21) makes Stack-Large a module of the model that trains
(``src/model/stack_encoder.py``, ``src/experiments/sl/live_encoder.py``):
``weights``, the folder of ``bc_large.ckpt``; ``counts``, the counts cache
(``hpc/stack/embed_lines.py --counts``; ``real`` and ``bulk``, as the embedding
caches); ``train``, ``lora`` (with ``rank``) or ``full``; ``learning_rate``. It needs
the two embedding caches, ``cells.subgroups.count: 1`` and ``cells.components:
null``: each line is one row, its mean cell embedding. Stage one and the first
phase of stage two read the frozen cache. In the whole-model phase the encoder is
one more trained part: each line of a training step (the lines of the pair loss
and the fit lines of the GeneEffect loss) is one random set of 256 of its cells
through the encoder, and both losses reach the encoder. Each validation scoring
reads the validation lines through the encoder's present weights, and after the
phase is chosen every row is written again from the chosen encoder, so the scores,
the controls and the report read one encoder. Before stage two the run checks that
the pretrained encoder gives the rows of the frozen cache for the SL lines
(``live_record``); ``metrics.json`` holds that cosine and the cosine for the chosen
encoder (``encoder``). The encoder's weights are in ``best.pt``.

The representation studies (``model.representation``, a section a config may leave
out: the model and the run are then as before the studies; design
``docs/specs/2026-12-15-geneeffect-readout-design.md``). ``parent``: the config stem of
the run's direct comparison. ``readout`` (``sum``, ``linear``, ``mlp``) and
``readout_hidden``: the GeneEffect readout (``GeneLineModel.readout``).
``fusion_hidden``: the adapter's bottleneck or the channels of the ``multiplicative``
fusion (``null`` for ``film``). ``target``: what the readout is trained on. ``full``:
the scaled GeneEffect, as before. ``residual``: ``(y - m_g - c_r) / s_r``, with ``m_g``
the gene's mean over its fit values, and ``c_r``, ``s_r`` the mean and the SD of
``y - m_g`` over the fit values. ``mean_residual``: two MLPs and two losses of weight
1, ``(m_g - c_m) / s_m`` read from ``u_g`` (each gene of the block with a value in it,
once; ``c_m``, ``s_m`` over the genes) and the residual read from ``V - u_g``. Each
prediction is put back in GeneEffect units before a sum, and stage one's early stop,
``predictions.parquet`` and the stage-one metrics read that GeneEffect (``geneeffect``).
With the section, a gene without a vector or without a fit value has no target, the
readout and a fusion other than the adapter start from streams of their own (every
other layer starts as in the adapter model with the sum readout under the same seed),
and the run keeps its states (``states/``: ``initial.pt``, ``stage_one.pt`` before any
SL update, ``frozen.pt``, the best state of the frozen phase, and ``whole_model.pt``,
the best whole-model state, when the frozen phase is chosen) and
``geneeffect_statistics.npz`` (the genes, ``m_g``, the number of fit values of each
gene and the four scales). ``--keep-states`` keeps the states of a
run without the section. The section needs ``line_term``, ``alignment``,
``model.pair_features``, ``model.knowledge_context``, ``model.mean_token_fusion``
and ``stage_one.basal_part`` null.

Outputs: ``scores/embedding.parquet`` for the benchmark harness (``extra_scores``);
the basal-input controls ``scores/embedding_mean_input.parquet`` (the fit lines' mean
input), ``scores/embedding_other_line.parquet`` (another line's input; with
``eval.other_lines`` above 1 also ``embedding_other_line_2.parquet`` and on, one for
each other line) and ``scores/embedding_no_cells.parquet`` (the line's own input
without its cells); with ``cells.subgroups``,
``scores/embedding_pooled_cells.parquet`` (the subgroups of each line pooled to their
weighted mean); with a knowledge context, ``scores/embedding_no_context.parquet`` (the
line's own input without its context token); with a line term,
``scores/embedding_line_term.parquet`` (``s``) and
``scores/embedding_line_term_other_line.parquet`` (``s`` with ``f`` and ``D`` read in
another line; also ``_2`` and on); ``predictions.parquet`` (the model's GeneEffect of
the SL lines), ``best.pt``, ``metrics.json`` and ``results.md``."""

from __future__ import annotations

import argparse
import copy
import functools
import hashlib
import itertools
import json
import logging
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from torch import Tensor
from torch.nn import functional as F

from src.data.cm_mis import (
    CMMISBatch,
    CMMISConfig,
    HierarchicalRankingDataset,
    RankingScreen,
    make_cm_mis_loader,
)
from src.data.io import jsonable, write_json, write_text
from src.eval.accuracy import wide_accuracy
from src.experiments.config import read_yaml, require_keys
from src.experiments.run_dir import bind, git_revision
from src.experiments.sl.benchmark_baselines import (
    LIST_KEYS,
    METRICS,
    STUDY_KEYS,
    line_records,
    list_records,
    sl_metrics,
    study_lists,
)
from src.experiments.sl.cm_mis_monitor import CMMISMonitor, gradient_cosine
from src.experiments.sl.conditional import (
    KEYS,
    soft_weights,
    training_rows,
    write_scores,
)
from src.experiments.sl.live_encoder import LiveCells, read_counts
from src.experiments.sl.row_values import (
    KEEP_CALLS,
    class_percentile,
    confidence_weight,
    lookup_width,
    other_line_values,
    pair_lookup,
    soft_target,
)
from src.experiments.sl.tracking import Tracker
from src.linear_model.targets import Definitions, residual_frame
from src.model.sl_embedding import (
    CENTERED,
    CONTEXT_MERGES,
    FUSIONS,
    GENE_MERGES,
    HEADS,
    KNOWLEDGE_FORMS,
    PAIR_WIDTH,
    TWO_PART,
    GeneLineModel,
    Line,
    pair_in_line,
)
from src.model.stack_encoder import SET_SIZE, TRAIN, load_stack
from src.training.cm_mis import cm_mis_slot_losses
from src.training.stage_one_trainer import masked_mse

#: The validation metric that selects the epoch and the phase (SL protocol §3).
SELECT = "auprc_corrected"
log = logging.getLogger(__name__)

SCORER = "embedding"
SECTIONS = {
    "model": {"width", "hidden", "head_hidden", "head", "fusion", "mean_token_fusion",
              "input_norm", "state_norm", "cell_token_zero_start",
              "gene_context_inputs", "context_inputs", "knowledge_context",
              "pair_features", "pair_channels", "pair_lookup"},
    "cells": {"per_step", "dropout", "mean_token_dropout", "subgroups", "components"},
    "stage_one": {"max_epochs", "patience", "learning_rate", "weight_decay",
                  "clip_norm", "warmup_steps", "basal_weight_decay", "basal_part",
                  "lines_per_step", "genes_per_step"},
    "stage_two": {"max_epochs", "patience", "steps_per_epoch", "lines_per_step",
                  "rows_per_line", "learning_rate", "backbone_learning_rate",
                  "weight_decay", "clip_norm", "ema_decay", "cross_line",
                  "soft_target", "mining", "line_draw", "row_draw", "focal_gamma",
                  "score_loss", "cm_mis", "geneeffect_weights"},
    "eval": {"rows_per_chunk", "genes_per_chunk", "other_lines"},
}  # fmt: skip
#: The keys of ``model.representation`` (optional) and the forms of its ``target``.
REPRESENTATION = {"parent", "readout", "readout_hidden", "target", "fusion_hidden"}
TARGETS = ("full", "residual", "mean_residual", "kind_residual")
#: The targets with a gene-mean output and a residual output (the two-part readout).
TWO_OUTPUTS = ("mean_residual", "kind_residual")
#: The least scale of a target of ``model.representation``.
SCALE_FLOOR = 1e-6
#: The name of the pair lookup's term among the model's pair channel terms.
LOOKUP = "pair_lookup"
#: ``stage_two.mining.scope``: the not-called half of a line's rows, or every row
#: of the line with no class ratio (OHEM as in Shrivastava 2016).
MINING_SCOPES = ("not_called", "every_row")
#: The mining telemetry counts a not-called row as a near miss above this percentile
#: of the oriented score among the not-called rows of its screen.
NEAR_MISS = 0.9
#: The rounding allowed below the ordinal term's gap (``ordinal_term``).
GAP_TOLERANCE = 1e-9
#: The keys of each form of ``stage_two.score_loss``.
SCORE_FORMS = {"weighted": {"form", "scale", "not_called"},
               "ordinal": {"form", "weight", "gap"}}  # fmt: skip
#: The keys of ``stage_two.cm_mis`` (``src.data.cm_mis.CMMISConfig``).
CM_MIS = {"b_cov", "b_mac", "b_blk", "l_cov", "l_mac", "l_max", "k_blk", "k_total",
          "tau", "stratified_negatives", "confidence_weighted"}  # fmt: skip
#: With ``stratified_negatives``: the fixed strata of a screen's not-called rows, by
#: their class percentile q (the knots of the evidence weights); a row without q is
#: a stratum of its own.
STRATA_EDGES = (0.25, 0.65, 0.875, 0.975)
#: Each ``ALIGN_EVERY`` steps of a CM-MIS phase the monitor reads the cosine of the
#: head's gradients of the coverage and the replay parts of the loss.
ALIGN_EVERY = 25
#: The largest difference of a validation metric between a run and the scoring of its
#: checkpoint again (``score_test``): GPU sums in another order, no other change.
REPRODUCED = 1e-3
#: The name of the wide expression among a line's gene-level tables (``Line.genes``).
WIDE = "wide_expression"
#: The cells of one soft subgroup, on average, at the least (``subgroup_tokens``).
SUBGROUP_CELLS = 25
#: The keys of ``encoder``: Stack-Large as a module of the model that trains.
ENCODER = {"weights", "counts", "train", "rank", "learning_rate"}
LINE_TERM = {"reference_lines", "max_epochs", "patience", "learning_rate",
             "own_expression", "gene_in_line", "joint", "input",
             "cross_line", "pair_in_line"}  # fmt: skip


def knots_valid(knots: Any) -> bool:
    """Knots [percentile, target] in [0, 1] with rising percentiles."""
    knots = np.asarray(knots, dtype=float)
    return bool(
        knots.ndim == 2
        and knots.shape[1] == 2
        and ((knots >= 0) & (knots <= 1)).all()
        and (np.diff(knots[:, 0]) > 0).all()
    )


def positive_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


def check_score_loss(spec: Any, term: Any) -> None:
    """``stage_two.score_loss``: null, or one form of ``SCORE_FORMS`` with its keys."""
    if spec is None:
        return
    if (
        not isinstance(spec, Mapping)
        or "form" not in spec
        or spec["form"] not in SCORE_FORMS
    ):
        raise ValueError(f"stage_two.score_loss: null or a form of {[*SCORE_FORMS]}")
    require_keys(spec, SCORE_FORMS[spec["form"]], "stage_two.score_loss")
    if spec["form"] == "weighted":
        if not positive_number(spec["scale"]) or not knots_valid(spec["not_called"]):
            raise ValueError(
                "stage_two.score_loss: scale above 0, not_called knots [percentile, "
                "target] in [0, 1] with rising percentiles"
            )
        top = float(np.asarray(spec["not_called"], dtype=float)[:, 1].max())
        if 2 * float(spec["scale"]) * top >= 1:
            raise ValueError("stage_two.score_loss: a weight 1 - 2 scale u(q) is 0")
    elif not positive_number(spec["weight"]) or not (
        positive_number(spec["gap"]) and spec["gap"] <= 1
    ):
        raise ValueError("stage_two.score_loss: weight above 0, gap in (0, 1]")
    if term is not None:
        raise ValueError("stage_two.score_loss needs line_term: null")


def whole(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def check_representation(config: Mapping[str, Any]) -> None:
    """``model.representation``: absent, or the keys ``REPRESENTATION`` of a model
    that the studies compare (the module docstring)."""
    model = config["model"]
    spec = model.get("representation")
    if spec is None:
        if "representation" in model:
            raise ValueError("model.representation: a mapping, or leave the key out")
        return
    require_keys(spec, REPRESENTATION, "model.representation")
    readout, target, fusion = spec["readout"], spec["target"], model["fusion"]
    if not isinstance(spec["parent"], str) or not spec["parent"]:
        raise ValueError("model.representation.parent: the parent's config stem")
    if readout not in ("sum", "linear", "mlp") or target not in TARGETS:
        raise ValueError(
            f"model.representation: readout sum, linear or mlp, target one of {TARGETS}"
        )
    if (spec["readout_hidden"] is None) == (readout == "mlp") or not (
        spec["readout_hidden"] is None or whole(spec["readout_hidden"])
    ):
        raise ValueError(
            "model.representation.readout_hidden: a width for the mlp readout, null "
            "for another"
        )
    if target != "full" and readout != "mlp":
        raise ValueError("model.representation: a residual target needs readout: mlp")
    sized = {"adapter": True, "multiplicative": True, "film": False}
    hidden = spec["fusion_hidden"]
    if fusion not in sized or not (whole(hidden) if sized[fusion] else hidden is None):
        raise ValueError(
            "model.representation: model.fusion adapter or multiplicative with a "
            "fusion_hidden width, or film with fusion_hidden: null"
        )
    others = {
        "line_term": config["line_term"], "alignment": config["alignment"],
        "model.pair_features": model["pair_features"],
        "model.knowledge_context": model["knowledge_context"],
        "model.mean_token_fusion": model["mean_token_fusion"],
        "stage_one.basal_part": config["stage_one"]["basal_part"],
    }  # fmt: skip
    if any(value is not None for value in others.values()):
        raise ValueError(f"model.representation needs {', '.join(others)} null")


def load_config(path: Path) -> dict[str, Any]:
    config = read_yaml(path)
    require_keys(
        config,
        {"kind", "seed", "output_root", "task", "linear_model", "labels", "split",
         "gene_sources", "cell_embeddings", "bulk_cell_embeddings", "top_k",
         "line_term", "alignment", "encoder",
         "space_measured_share", "bulk_training_lines", *SECTIONS},
        "config",
    )  # fmt: skip
    if config["kind"] != "sl_embedding":
        raise ValueError(f"{path} is a {config['kind']} config")
    for name, keys in SECTIONS.items():
        optional = {"representation"} if name == "model" else set()
        require_keys(config[name], keys | (optional & set(config[name])), name)
    check_representation(config)
    term = config["line_term"]
    if term is not None:
        require_keys(term, LINE_TERM, "line_term")
        if term["input"] not in ("model", "genes"):
            raise ValueError(f"line_term.input: model or genes, not {term['input']!r}")
        if term["cross_line"] is not None:
            require_keys(
                term["cross_line"], {"weight", "examples_per_step"},
                "line_term.cross_line",
            )  # fmt: skip
        if term["pair_in_line"] and "wide_expression" not in term["gene_in_line"]:
            raise ValueError(
                "line_term.pair_in_line reads the wide_expression gene-in-line cache"
            )
    model = config["model"]
    if model["head"] not in HEADS:
        raise ValueError(f"model.head: one of {HEADS}, not {model['head']!r}")
    if model["fusion"] not in FUSIONS:
        raise ValueError(f"model.fusion: one of {FUSIONS}, not {model['fusion']!r}")
    if model["mean_token_fusion"] not in (None, *FUSIONS):
        raise ValueError(f"model.mean_token_fusion: null or one of {FUSIONS}")
    for key in ("input_norm", "state_norm", "cell_token_zero_start"):
        if not isinstance(model[key], bool):
            raise ValueError(f"model.{key}: true or false")
    for stage in ("stage_one", "stage_two"):
        limit = config[stage]["clip_norm"]
        if limit is not None and not (
            isinstance(limit, (int, float))
            and not isinstance(limit, bool)
            and 0 < limit < float("inf")
        ):
            raise ValueError(f"{stage}.clip_norm: null or a finite number above 0")
    decay = config["stage_two"]["ema_decay"]
    if decay is not None and not (
        isinstance(decay, float) and 0 < decay < 1
    ):  # fmt: skip
        raise ValueError("stage_two.ema_decay: null or a number between 0 and 1")
    cross, features = config["stage_two"]["cross_line"], model["pair_features"]
    if cross is not None:
        require_keys(cross, {"weight", "examples_per_step"}, "stage_two.cross_line")
    if features is not None:
        require_keys(features, {WIDE}, "model.pair_features")
    if term is not None and (cross is not None or features is not None):
        raise ValueError(
            "stage_two.cross_line and model.pair_features need line_term: null (the "
            "line term has its own cross-line loss and pair-in-line features)"
        )
    channels = model["pair_channels"]
    if not isinstance(channels, Mapping):
        raise ValueError("model.pair_channels: a mapping")
    for name, spec in channels.items():
        require_keys(spec, {"cache", "weight_decay"}, f"model.pair_channels.{name}")
        decay = spec["weight_decay"]
        if (
            isinstance(decay, bool)
            or not isinstance(decay, (int, float))
            or not 0 <= decay < float("inf")
        ):
            raise ValueError(
                f"model.pair_channels.{name}.weight_decay: a finite number, 0 or above"
            )
    if channels and (model["head"] != "decoupled" or term is not None):
        raise ValueError(
            "model.pair_channels needs model.head: decoupled and line_term: null"
        )
    if LOOKUP in channels:
        raise ValueError(f"model.pair_channels: {LOOKUP} names model.pair_lookup")
    lookup, two = model["pair_lookup"], config["stage_two"]
    if lookup is not None:
        require_keys(lookup, {"by_study", "weight_decay"}, "model.pair_lookup")
        rate = lookup["weight_decay"]
        if (
            not isinstance(lookup["by_study"], bool)
            or isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not 0 <= rate < float("inf")
        ):
            raise ValueError(
                "model.pair_lookup: by_study true or false, weight_decay a finite "
                "number, 0 or above"
            )
        if model["head"] != "decoupled" or term is not None:
            raise ValueError(
                "model.pair_lookup needs model.head: decoupled and line_term: null"
            )
    soft, mining = two["soft_target"], two["mining"]
    if soft is not None:
        require_keys(soft, {"not_called", "called"}, "stage_two.soft_target")
        for side in ("not_called", "called"):
            knots = np.asarray(soft[side], dtype=float)
            if (
                knots.ndim != 2
                or knots.shape[1] != 2
                or not ((knots >= 0) & (knots <= 1)).all()
                or (np.diff(knots[:, 0]) <= 0).any()
            ):
                raise ValueError(
                    f"stage_two.soft_target.{side}: knots [percentile, target] in "
                    "[0, 1] with rising percentiles"
                )
    if mining is not None:
        require_keys(
            mining, {"pool", "beta", "warmup_epochs", "scope"}, "stage_two.mining"
        )
        if mining["scope"] not in MINING_SCOPES:
            raise ValueError(f"stage_two.mining.scope: one of {MINING_SCOPES}")
        if (
            not isinstance(mining["pool"], int)
            or mining["pool"] < 2
            or not isinstance(mining["warmup_epochs"], int)
            or mining["warmup_epochs"] < 0
            or isinstance(mining["beta"], bool)
            or not mining["beta"] > 0
        ):
            raise ValueError(
                "stage_two.mining: pool a whole number of 2 or more, beta above 0 "
                "(.inf: the top rows), warmup_epochs a whole number, 0 or above"
            )
    if two["line_draw"] not in ("line", "study"):
        raise ValueError("stage_two.line_draw: line or study")
    steps = two["steps_per_epoch"]
    if isinstance(steps, Mapping):
        require_keys(steps, {"passes"}, "stage_two.steps_per_epoch")
        count = steps["passes"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("stage_two.steps_per_epoch.passes: a whole number >= 1")
        if two["line_draw"] != "line" or two["mining"] is not None or term is not None:
            raise ValueError(
                "stage_two.steps_per_epoch: passes need stage_two.line_draw: line, "
                "mining: null and line_term: null"
            )
    elif isinstance(steps, bool) or not isinstance(steps, int):
        raise ValueError("stage_two.steps_per_epoch: a number of steps or {passes: n}")
    if two["row_draw"] not in ("replacement", *LINE_WEIGHT):
        raise ValueError(f"stage_two.row_draw: replacement or one of {[*LINE_WEIGHT]}")
    if two["row_draw"] in LINE_WEIGHT and (mining is not None or term is not None):
        raise ValueError(
            "stage_two.row_draw: a distinct draw needs stage_two.mining: null and "
            "line_term: null"
        )
    gamma = two["focal_gamma"]
    if gamma is not None and (
        isinstance(gamma, bool)
        or not isinstance(gamma, (int, float))
        or not math.isfinite(gamma)
        or gamma <= 0
    ):
        raise ValueError("stage_two.focal_gamma: null or a number above 0")
    if gamma is not None and term is not None:
        raise ValueError("stage_two.focal_gamma needs model.line_term: null")
    if term is not None and (soft is not None or mining is not None):
        raise ValueError(
            "stage_two.soft_target and stage_two.mining need line_term: null (the "
            "line term has a loss of its own)"
        )
    check_score_loss(two["score_loss"], term)
    if two["score_loss"] is not None and (
        soft is not None or mining is not None or gamma is not None
    ):
        raise ValueError(
            "stage_two.score_loss needs soft_target, mining and focal_gamma null"
        )
    cm_mis = two["cm_mis"]
    if cm_mis is not None:
        require_keys(cm_mis, CM_MIS, "stage_two.cm_mis")
        CMMISConfig(**cm_mis)  # its own checks of the budgets
        score = two["score_loss"]
        weighted = score is not None and score["form"] == "weighted"
        others = (soft, mining, gamma, two["cross_line"], term)
        if any(v is not None for v in others) or isinstance(steps, Mapping):
            raise ValueError(
                "stage_two.cm_mis needs soft_target, mining, focal_gamma, cross_line "
                "and line_term null, and a number of steps_per_epoch"
            )
        if (score is not None and not weighted) or cm_mis["confidence_weighted"] != (
            weighted
        ):
            raise ValueError(
                "stage_two.cm_mis: confidence_weighted true needs score_loss form "
                "weighted (its row weights weigh the negatives), false score_loss null"
            )
    encoder = config["encoder"]
    if encoder is not None:
        require_keys(encoder, ENCODER, "encoder")
        if encoder["train"] not in TRAIN:
            raise ValueError(f"encoder.train: one of {TRAIN}")
        subgroups = config["cells"]["subgroups"]
        if (
            config["cell_embeddings"] is None
            or config["bulk_cell_embeddings"] is None
            or subgroups is None
            or int(subgroups["count"]) != 1
            or config["cells"]["components"] is not None
        ):
            raise ValueError(
                "encoder: the model reads one mean cell embedding of each line "
                "(cell_embeddings, bulk_cell_embeddings, cells.subgroups.count: 1, "
                "cells.components: null)"
            )
    for name, spec in model["gene_context_inputs"].items():
        require_keys(spec, {"cache", "merge"}, f"model.gene_context_inputs.{name}")
        if spec["merge"] not in GENE_MERGES:
            raise ValueError(
                f"model.gene_context_inputs.{name}.merge: one of {GENE_MERGES}"
            )
        if (spec["cache"] is None) != (name == "expression"):
            raise ValueError(
                "model.gene_context_inputs: `expression` (the line's own expression) "
                "has no cache; every other input names its gene-in-line cache"
            )
    for name, spec in model["context_inputs"].items():
        require_keys(
            spec, {"table", "components", "merge"}, f"model.context_inputs.{name}"
        )
        if spec["merge"] not in CONTEXT_MERGES:
            raise ValueError(
                f"model.context_inputs.{name}.merge: one of {CONTEXT_MERGES}"
            )
    knowledge = model["knowledge_context"]
    if knowledge is not None:
        require_keys(
            knowledge, {"table", "components", "form", "joint", "weight_decay"},
            "model.knowledge_context",
        )  # fmt: skip
        form = knowledge["form"]
        if form not in KNOWLEDGE_FORMS:
            raise ValueError(
                f"model.knowledge_context.form: one of {KNOWLEDGE_FORMS}, not {form!r}"
            )
        two_parts = form != "pair_attention" and not knowledge["joint"]
        if (
            term is not None
            or (knowledge["table"] is None and form not in ("attention",
                                                            "pair_attention"))
            or (form == "pair_attention" and knowledge["joint"])
            or (knowledge["weight_decay"] is None) == two_parts
        ):  # fmt: skip
            raise ValueError(
                "model.knowledge_context needs no line term; a table, but for an "
                "attention form; joint: false for the pair-level form; and a "
                "weight_decay (of the knowledge context, in the second part of stage "
                "one and in stage two) only when stage one has that part (a per-gene "
                "form with joint: false)"
            )
    if int(config["eval"]["other_lines"]) < 1:
        raise ValueError("eval.other_lines: 1 or more")
    rate = float(config["cells"]["mean_token_dropout"])
    if not 0.0 <= rate <= 1.0:
        raise ValueError("cells.mean_token_dropout: a rate from 0 to 1")
    if rate and config["cell_embeddings"] is None:
        raise ValueError(
            "cells.mean_token_dropout above 0 needs cell_embeddings: only a line "
            "with cells loses its basal mean token"
        )
    alignment = config["alignment"]
    if alignment is not None:
        require_keys(alignment, {"weight", "components"}, "alignment")
        count = alignment["components"]
        if count is not None and (
            not isinstance(count, int) or isinstance(count, bool) or count < 1
        ):
            raise ValueError("alignment.components: null or a number, 1 or above")
        if count is not None and (
            term is not None or "expression" in model["gene_context_inputs"]
        ):
            raise ValueError(
                "alignment.components: no line term and no `expression` gene-level "
                "context input (they read the genes of the expression row)"
            )
        weight = alignment["weight"]
        if (
            isinstance(weight, bool)
            or not isinstance(weight, (int, float))
            or not 0 <= weight < float("inf")
        ):
            raise ValueError("alignment.weight: a finite number, 0 or above")
    if (alignment is not None or model["mean_token_fusion"] is not None) and (
        rate != 1.0
        or float(config["cells"]["dropout"])
        or config["bulk_cell_embeddings"] is not None
    ):
        raise ValueError(
            "alignment and model.mean_token_fusion need a model in which a line "
            "reads one basal input: cells.mean_token_dropout: 1, cells.dropout: 0 "
            "and no bulk_cell_embeddings"
        )
    subgroups = config["cells"]["subgroups"]
    if subgroups is not None:
        require_keys(subgroups, {"count", "hidden", "heads"}, "cells.subgroups")
        if (
            config["cell_embeddings"] is None
            or term is not None
            or model["head"] not in ("linear", "decoupled", *CENTERED)
            or not 1 <= int(subgroups["count"]) <= int(config["cells"]["per_step"])
        ):
            raise ValueError(
                "cells.subgroups needs cell_embeddings, the linear, decoupled or "
                "centred head, no line term, and a count from 1 to cells.per_step"
            )
    # shortcut: the centre of the pair spread term is not computed; upgrade when the
    # default backbone runs with this head
    if model["head"] in CENTERED and (
        term is not None
        or features is not None
        or knowledge is not None
        or any(
            spec["merge"] == "head_film" for spec in model["context_inputs"].values()
        )
        or (subgroups is not None and int(subgroups["count"]) != 1)
    ):
        raise ValueError(
            "a centred head needs line_term: null, model.pair_features: null, "
            "model.knowledge_context: null, no context input with merge head_film, "
            "and cells.subgroups null or count 1"
        )
    if model["fusion"] in ("gated", "loading") and (
        model["cell_token_zero_start"] or rate != 1.0
    ):  # fmt: skip
        raise ValueError(
            "model.fusion: gated and loading need model.cell_token_zero_start: false "
            "and cells.mean_token_dropout: 1 (a zero basal state gives them no "
            "gradient, and the basal mean token starts at zero)"
        )
    if model["fusion"] == "loading" and term is not None:
        raise ValueError("model.fusion: loading needs line_term: null")
    one = config["stage_one"]
    warm, decay = one["warmup_steps"], one["basal_weight_decay"]
    part = one["basal_part"]
    if isinstance(warm, bool) or not isinstance(warm, int) or warm < 0:
        raise ValueError("stage_one.warmup_steps: a whole number, 0 or above")
    if decay is not None and (
        isinstance(decay, bool) or not isinstance(decay, (int, float))
        or not 0 <= decay < float("inf")
    ):  # fmt: skip
        raise ValueError("stage_one.basal_weight_decay: null or a number, 0 or above")
    if part is not None:
        require_keys(part, {"learning_rate"}, "stage_one.basal_part")
        if not 0 < float(part["learning_rate"]) < float("inf"):
            raise ValueError("stage_one.basal_part.learning_rate: a number above 0")
    count = config["cells"]["components"]
    if count is not None and (
        isinstance(count, bool) or not isinstance(count, int) or count < 1
        or subgroups is None or int(subgroups["count"]) != 1
    ):  # fmt: skip
        raise ValueError(
            "cells.components: null, or a number of components of the mean cell "
            "embedding (cells.subgroups.count: 1)"
        )
    if config["bulk_cell_embeddings"] is not None and (
        config["cell_embeddings"] is None
        or (subgroups is not None and int(subgroups["count"]) != 1)
    ):
        raise ValueError(
            "bulk_cell_embeddings needs cell_embeddings, and raw cells or one "
            "subgroup: the soft subgroups read the HVG counts of real cells"
        )
    if not config["gene_sources"]:
        raise ValueError("gene_sources: one source or more")
    return config


class GeneMeans(NamedTuple):
    """The frozen statistics of the targets of ``model.representation``, from the fit
    values alone (``gene_means``): ``mean`` (genes,), each gene's mean GeneEffect (the
    mean of the means for a gene without a fit value, which has no target);
    ``support`` (genes,), its number of fit values; ``mean_scale``, the mean and the
    SD of the means over the genes with a value; ``residual_scale``, those of
    ``GeneEffect - mean`` over the fit values. No SD is below ``SCALE_FLOOR``. With
    the target ``kind_residual``, ``kind_shift`` (2, genes): each gene's mean over
    the fit lines of a kind (row 1: the lines with cells; row 0: the bulk-only
    lines) less ``mean``, and the residual is also less the shift of its line."""

    mean: Tensor
    support: Tensor
    mean_scale: tuple[float, float]
    residual_scale: tuple[float, float]
    kind_shift: Tensor | None = None


def gene_means(fit: pd.DataFrame, real: np.ndarray | None = None) -> GeneMeans:
    """``GeneMeans`` of the fit lines' GeneEffect (lines x genes, NaN: no value);
    ``real`` (lines, bool): the lines with cells, for ``kind_shift``."""
    values = fit.to_numpy(np.float64)
    support = np.isfinite(values).sum(axis=0)
    mean = np.nansum(values, axis=0) / np.maximum(support, 1)
    centred, shift = values - mean, None
    if real is not None:
        shift = np.stack([
            np.nansum(centred[real == kind], axis=0)
            / np.maximum(np.isfinite(centred[real == kind]).sum(axis=0), 1)
            for kind in (False, True)
        ])  # fmt: skip
        centred = centred - shift[real.astype(int)]
    residual = centred[np.isfinite(values)]
    centre = float(mean[support > 0].mean())
    return GeneMeans(
        torch.tensor(np.where(support > 0, mean, centre), dtype=torch.float32),
        torch.tensor(support),
        (centre, max(float(mean[support > 0].std()), SCALE_FLOOR)),
        (float(residual.mean()), max(float(residual.std()), SCALE_FLOOR)),
        None if shift is None else torch.tensor(shift, dtype=torch.float32),
    )


@dataclass
class Data:
    """Everything the model reads, on one device. ``lines`` orders the line-level
    tensors; a line's cells are ``cells[offsets[i] : offsets[i + 1]]`` (none for a
    bulk-only line). ``targets`` (lines x genes) holds GeneEffect on one scale
    (``(GeneEffect - centre) / scale``) of the fit lines and of the early-stop lines
    only, NaN elsewhere. ``rows`` are the benchmark's rows with ``line`` (position in
    ``lines``), ``a`` and ``b`` (positions in ``genes``; -1 for an anchor without a gene
    vector). ``in_line`` holds each source's gene-in-line features (feature lines x
    genes + 1 x width, float16; the last column is the presence flag, the last gene row
    is zero); the feature lines are the lines with benchmark rows, and ``in_line_at``
    gives each line's row in them (-1 for a line without rows). ``pair_index``
    (``pair_index``; None without ``line_term.pair_in_line`` and without
    ``model.pair_features``) holds the paralog and partner tables on the gene axis.
    ``pair_wide`` (None without ``model.pair_features``) holds the wide expression of
    the feature lines, as an entry of ``in_line``. ``pair_channels`` holds each named
    pair channel (feature lines x pairs x width, float16, indexed by ``in_line_at``;
    when non-empty, ``rows["pair"]`` gives each row's pair-key position);
    ``channel_missing`` holds the positions in ``lines`` of benchmark lines without a
    value in some channel.
    ``gene_context_inputs`` holds each gene input of
    the model (lines x genes + 1 x width, float16, as ``in_line`` but for every line);
    ``context_inputs`` each context input (lines x width; the last value is the presence
    flag). ``mean_token_dropout`` is the config's ``cells.mean_token_dropout``
    (``mean_token_kept``). With ``cells.subgroups``, ``cells`` holds each line's
    subgroup centroids and ``prior`` their weights (``subgroup_tokens``).
    ``knowledge`` (lines x width; the last value is the presence flag) is the input of
    the knowledge context (None: none, or the form reads no input). With the config's
    ``alignment``: its weight (``alignment``); ``paired``, the fit lines with cells
    and bulk RNA that are in the loss, ``paired_held``, those that are not, and
    ``paired_check``, the SL training lines with both that are not in
    ``paired`` (never in the loss), whose ``expression`` row is the bulk RNA;
    ``bulk_stop``, the bulk-only SL training lines with GeneEffect (``targets`` holds
    theirs too). ``training_lines`` (sorted CPU ``LongTensor``): the positions in
    ``lines`` of the SL training lines (those with a row of ``training_rows``).
    ``gene_means``: with the config's ``model.representation``, the statistics of
    its targets (``GeneMeans``); then ``targets`` holds no value of a gene without
    a vector or without a fit value."""

    genes: list[str]
    lines: list[str]
    expression: Tensor
    cells: Tensor
    offsets: Tensor
    targets: Tensor
    fit: Tensor
    stop: Tensor
    rows: pd.DataFrame
    sources: dict[str, tuple[Tensor, Tensor]]
    m_g: np.ndarray
    centre: float
    scale: float
    in_line: dict[str, Tensor]
    in_line_at: Tensor
    pair_index: dict[str, Tensor] | None = None
    pair_wide: Tensor | None = None
    pair_channels: dict[str, Tensor] = field(default_factory=dict)
    channel_missing: frozenset[int] = frozenset()
    gene_context_inputs: dict[str, Tensor] = field(default_factory=dict)
    context_inputs: dict[str, Tensor] = field(default_factory=dict)
    mean_token_dropout: float = 0.0
    prior: Tensor | None = None
    knowledge: Tensor | None = None
    alignment: float = 0.0
    paired: Tensor | None = None
    paired_held: Tensor | None = None
    paired_check: Tensor | None = None
    bulk_stop: Tensor | None = None
    #: (lines, bool) the lines whose cells are real cells, not pseudo-cells of a
    #: bulk profile; None: no line has pseudo-cells
    real: Tensor | None = None
    live: LiveCells | None = None
    tracker: Tracker | None = None
    gene_means: GeneMeans | None = None
    anchors: tuple[tuple[int, ...], ...] = ()

    @property
    def device(self) -> torch.device:
        return self.expression.device

    @functools.cached_property
    def training_lines(self) -> Tensor:
        """The positions in ``lines`` of the SL training lines (those with a row of
        ``training_rows``), sorted, on the CPU."""
        lines = sorted(set(self.rows.loc[training_rows(self.rows), "line"].tolist()))
        return torch.tensor(lines, dtype=torch.long)


def study_targets(
    data: Data, fit: pd.DataFrame, by_kind: bool = False
) -> dict[str, int]:
    """The targets of a config with ``model.representation``: sets
    ``Data.gene_means`` from the fit lines' GeneEffect ``fit`` (lines x genes; the
    index: the lines) and removes the targets of each gene without a vector or
    without a fit value. ``by_kind``: with ``GeneMeans.kind_shift``. Returns the
    genes and the early-stop values that the GeneEffect comparison loses."""
    real = None
    if by_kind:
        at = {line: i for i, line in enumerate(data.lines)}
        real = data.real[[at[line] for line in fit.index]].cpu().numpy()
    means = gene_means(fit, real)
    data.gene_means = means._replace(
        mean=means.mean.to(data.device),
        kind_shift=None if real is None else means.kind_shift.to(data.device),
    )
    present = torch.stack([p for _, p in data.sources.values()]).any(dim=0)
    supported = (means.support > 0).to(data.device)
    valued = int(torch.isfinite(data.targets[data.stop]).sum())
    data.targets[:, ~(present & supported)] = torch.nan
    return {
        "genes_without_a_vector": int((~present).sum()),
        "genes_without_a_fit_value": int((~supported).sum()),
        "stop_values": valued,
        "stop_values_kept": int(torch.isfinite(data.targets[data.stop]).sum()),
    }


def compared(data: Data, gene_effect: pd.DataFrame) -> pd.DataFrame:
    """The GeneEffect that a run's stage-one metrics read: ``gene_effect``; with
    ``model.representation``, without the values of each gene that has no target
    (``study_targets``), so every model of the studies is scored on the same genes."""
    if data.gene_means is None:
        return gene_effect
    kept = torch.isfinite(data.targets[data.fit]).any(dim=0).tolist()
    lost = {gene for gene, has in zip(data.genes, kept) if not has}
    out = gene_effect.copy()
    out.loc[:, out.columns.isin(lost)] = np.nan
    return out


def build_model(
    config: Mapping[str, Any],
    data: Data,
    model_type: type[GeneLineModel] = GeneLineModel,
    **more: Any,
) -> GeneLineModel:
    """The config's model for ``data``; ``model_type``: a subclass in its place,
    built with the arguments ``more`` too."""
    term, knowledge = config["line_term"], config["model"]["knowledge_context"]
    study = config["model"].get("representation")
    options = {} if study is None else {
        "fusion_hidden": study["fusion_hidden"],
        "readout": "two_mlps" if study["target"] in TWO_OUTPUTS
        else study["readout"],
        "readout_hidden": study["readout_hidden"],
        "own_seed": int(config["seed"]),
    }  # fmt: skip
    model = model_type(
        data.sources,
        expression_dim=data.expression.shape[1],
        cell_dim=data.cells.shape[1],
        width=int(config["model"]["width"]),
        hidden=int(config["model"]["hidden"]),
        head_hidden=int(config["model"]["head_hidden"]),
        head=config["model"]["head"],
        gene_context_inputs={
            name: (t.shape[2], config["model"]["gene_context_inputs"][name]["merge"])
            for name, t in data.gene_context_inputs.items()
        },
        context_inputs={
            name: (t.shape[1], config["model"]["context_inputs"][name]["merge"])
            for name, t in data.context_inputs.items()
        },
        gene_in_line={name: t.shape[2] for name, t in data.in_line.items()},
        line_input="model" if term is None else term["input"],
        pair_in_line=PAIR_WIDTH if term is not None and term["pair_in_line"] else 0,
        pair_features=data.pair_wide is not None,
        pair_channels={
            **{n: t.shape[2] for n, t in data.pair_channels.items()},
            **(
                {}
                if config["model"]["pair_lookup"] is None
                else {LOOKUP: lookup_width(config["model"]["pair_lookup"]["by_study"])}
            ),
        },
        fusion=config["model"]["fusion"],
        mean_fusion=config["model"]["mean_token_fusion"],
        input_norm=config["model"]["input_norm"],
        state_norm=config["model"]["state_norm"],
        cell_token_zero_start=config["model"]["cell_token_zero_start"],
        knowledge=None if knowledge is None else (
            knowledge["form"],
            None if data.knowledge is None else data.knowledge.shape[1],
        ),
        cell_readout=None if data.prior is None else (
            int(config["cells"]["subgroups"]["hidden"]),
            int(config["cells"]["subgroups"]["heads"]),
        ),
        **options,
        **more,
    ).to(data.device)  # fmt: skip
    encoder = config["encoder"]
    if encoder is not None:
        # the encoder's own draws (its first weights) leave the generator as it was:
        # the model before the whole-model phase is the model of the run without it
        with torch.random.fork_rng():
            model.encoder = load_stack(
                Path(encoder["weights"]), encoder["train"], encoder["rank"],
                data.device,
            )  # fmt: skip
    return model


def cell_batch(
    data: Data,
    lines: Tensor,
    per_line: int | None,
    generator: torch.Generator | None,
    dropout: float = 0.0,
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    """The padded cells of ``lines`` (lines, k, cell_dim), their mask and, when the
    cells are soft subgroups, their weights (0 at a pad; else None): all of a line's
    cells, or ``per_line`` of them drawn without replacement; with ``dropout``, a
    line loses all its cells at that rate. (None, None, None) when no line of the
    block has a cell left."""
    lines = lines.cpu()
    starts = data.offsets[lines].tolist()
    counts = (data.offsets[lines + 1] - data.offsets[lines]).tolist()
    picks = []
    for start, count in zip(starts, counts):
        if dropout and torch.rand((), generator=generator).item() < dropout:
            count = 0
        if per_line is None or count <= per_line:
            picks.append(start + torch.arange(count))
        else:
            picks.append(start + torch.randperm(count, generator=generator)[:per_line])
    width = max(len(pick) for pick in picks)
    if width == 0:
        return None, None, None
    index = torch.zeros(len(picks), width, dtype=torch.long)
    mask = torch.zeros(len(picks), width, dtype=torch.bool)
    for i, pick in enumerate(picks):
        index[i, : len(pick)] = pick
        mask[i, : len(pick)] = True
    index, mask = index.to(data.device), mask.to(data.device)
    prior = None if data.prior is None else data.prior[index] * mask
    return data.cells[index], mask, prior


def scoring(function: Callable[..., Any]) -> Callable[..., Any]:
    """A function that scores with a model, its first argument: no gradient, and the
    model in evaluation mode for the call (a dropout layer is off); the mode of each
    of its modules before the call is set again."""

    @functools.wraps(function)
    def scored(model: GeneLineModel, *args: Any, **kwargs: Any) -> Any:
        modes = [(module, module.training) for module in model.modules()]
        model.eval()
        try:
            with torch.no_grad():
                return function(model, *args, **kwargs)
        finally:
            for module, training in modes:
                module.training = training

    return scored


def clip(parameters: Sequence[torch.nn.Parameter], norm: float | None) -> None:
    """Limits the gradient norm of one step to ``norm`` (None: no limit). A gradient
    norm that is not finite (a NaN or infinite entry, or a norm that overflows) is
    an error: a clipped step from it would be 0 or NaN."""
    if norm is not None:
        torch.nn.utils.clip_grad_norm_(parameters, float(norm), error_if_nonfinite=True)


def finite_loss(loss: Tensor, where: str) -> Tensor:
    """``loss``, or an error that names the part of the training when it is not
    finite: no optimizer step is made from it."""
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError(f"{where}: the training loss is {float(loss)}")
    return loss


def finite_scores(scores: np.ndarray, lines: np.ndarray, what: str) -> np.ndarray:
    """``scores``, or an error that names the lines (``lines``: the line of each
    score) with a score that is not finite. The benchmark's metrics leave such a row
    out (a baseline that does not cover it), so a model with a NaN in one line would
    be scored, and its epoch selected, on the other lines."""
    bad = ~np.isfinite(scores)
    if bad.any():
        raise FloatingPointError(
            f"{what}: {int(bad.sum())} of {len(scores)} scores are not finite, in "
            f"the lines {sorted(set(np.asarray(lines)[bad].tolist()))[:10]}"
        )
    return scores


def mean_token_kept(
    mask: Tensor | None, rate: float, generator: torch.Generator | None
) -> Tensor | None:
    """The lines of a block that keep their basal mean token (lines, bool); None
    when every line keeps it. At a training step (``generator`` is given) a line
    that has cells in ``mask`` loses the token at ``rate``, so no line loses the
    token and its cells together. At scoring every line keeps it; but at a rate of 1
    a line with cells never reads it, in training and at scoring. No random draw at
    a rate of 0."""
    if not rate or mask is None or (rate < 1 and generator is None):
        return None
    lost = mask.any(dim=1)
    if rate < 1:
        draws = torch.rand(len(lost), generator=generator)
        lost = lost & (draws < rate).to(lost.device)
    return ~lost


def line_tokens(
    model: GeneLineModel,
    data: Data,
    lines: Tensor,
    per_line: int | None,
    generator: torch.Generator | None,
    dropout: float = 0.0,
    pooled: bool = False,
    with_cells: bool = True,
    bulk_read: bool = False,
) -> Line:
    """What the model reads of the block ``lines``: their tokens, with the line
    inputs merged, and their gene-level context inputs. ``pooled``: the soft
    subgroups of each line are replaced by their weighted mean before the cell
    token map, one subgroup (a control of the pooled input: with a cell token map
    that is not linear, the mapped mean changes with the spread). ``with_cells``
    false: the lines read no cell, and each keeps or loses its basal mean token as
    it does with its cells (a control). ``bulk_read``: the lines read no cell and
    each keeps its basal mean token (the bulk read of a line with the two inputs).
    In a training step (``per_line`` is set) of the whole-model phase with the
    config's ``encoder`` (``Data.live`` is active), the row of each line comes from
    the encoder with gradient (``LiveCells.rows``), not from ``Data.cells``; with a
    row for each cell (``LiveCells.each``), the cells of one set of the line
    (``LiveCells.cells``). ``pooled`` with a row for each cell: each cell is
    replaced by the mean cell of its set of ``SET_SIZE``."""
    cells = mask = prior = kept = None
    if not bulk_read:
        cells, mask, prior = cell_batch(data, lines, per_line, generator, dropout)
        kept = mean_token_kept(mask, data.mean_token_dropout, generator)
        live = data.live
        training = live is not None and live.active and per_line is not None
        if training and cells is not None:
            # a training step of the whole-model phase: the row of each line that
            # has one comes from the encoder, with gradient
            has = mask[:, 0].cpu()
            if live.each:
                rows, some = live.cells(model.encoder, lines.cpu()[has], generator)
                cells = rows.new_zeros(len(lines), *rows.shape[1:])
                mask = torch.zeros(
                    cells.shape[:2], dtype=torch.bool, device=rows.device
                )
                cells[has.to(rows.device)], mask[has.to(rows.device)] = rows, some
            else:
                rows = live.rows(model.encoder, lines.cpu()[has], generator)
                cells = torch.zeros(cells.shape, device=cells.device)
                cells[has.to(cells.device), 0] = rows
    if not with_cells:
        cells = mask = prior = None
    if pooled and prior is not None:
        cells = (prior.unsqueeze(-1) * cells.float()).sum(dim=1, keepdim=True)
        mask = mask.any(dim=1, keepdim=True)
        prior = mask.to(prior.dtype)
    elif pooled and cells is not None:
        sets = []
        for x, m in zip(cells.split(SET_SIZE, dim=1), mask.split(SET_SIZE, dim=1)):
            m = m.unsqueeze(-1)
            mean = (x.float() * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True)
            sets.append(mean.nan_to_num().expand_as(x) * m)
        cells = torch.cat(sets, dim=1)
    at = lines.to(data.device)
    block = model.tokens(
        data.expression[at], cells, mask,
        {name: table[at] for name, table in data.context_inputs.items()},
        kept,
        prior,
        None if data.knowledge is None else data.knowledge[at],
        real=None if data.real is None else data.real[at],
    )  # fmt: skip
    return block._replace(genes={n: t[at] for n, t in data.gene_context_inputs.items()})


def contrast_reference(
    model: GeneLineModel, data: Data, line: int, pool: Tensor
) -> Line:
    """The reference of ``line`` for a model with the line contrast: a block that
    holds the state of each line of ``pool`` (line positions) of the kind of
    ``line`` (with cells, or bulk-only; ``Data.real``), each read with every cell."""
    pool = pool.to(data.device)
    if data.real is not None:
        pool = pool[data.real[pool] == data.real[line]]
    # in parts: a block of every cell of many lines does not fit
    return Line(torch.cat([
        model.line_state(line_tokens(model, data, part, None, None))
        for part in pool.split(32)
    ]))  # fmt: skip


def one_line(
    model: GeneLineModel,
    data: Data,
    line: int,
    per_line: int | None,
    generator: torch.Generator | None,
    dropout: float = 0.0,
    pooled: bool = False,
    with_cells: bool = True,
) -> Line:
    """What the model reads of one line; with ``model.pair_features``, also its wide
    expression (among the gene-level tables); with ``model.pair_channels``, also its
    channel tables; with the head in two parts or a centred head, also the reference
    input; with the line contrast and every cell (no draw: not a training step),
    also the SL training lines of its kind (``contrast_reference``)."""
    tokens = line_tokens(
        model, data, torch.tensor([line]), per_line, generator, dropout, pooled,
        with_cells,
    ).one(0)  # fmt: skip
    if data.pair_wide is not None:
        at = int(data.in_line_at[line])
        if at < 0:
            raise ValueError(f"line {data.lines[line]} has no wide expression")
        tokens = tokens._replace(genes={**tokens.genes, WIDE: data.pair_wide[at]})
    if data.pair_channels:
        at = int(data.in_line_at[line])
        if at < 0:
            raise ValueError(f"line {data.lines[line]} has no pair channels")
        tokens = tokens._replace(
            channels={n: t[at] for n, t in data.pair_channels.items()}
        )
    if model.head_form in (*TWO_PART, *CENTERED):
        tokens = tokens._replace(reference=reference_line(model, data))
    if getattr(model, "line_contrast", False) and per_line is None:
        tokens = tokens._replace(
            reference=contrast_reference(model, data, line, data.training_lines)
        )
    return tokens


def reference_line(model: GeneLineModel, data: Data) -> Line:
    """The reference input: the fit lines' mean expression (a zero row of the scaled
    expression), no cells, and no context input, gene-level input, wide expression
    (zeros with a presence flag of 0) or pair channels (zeros of the same shapes).
    The score on it reads the genes alone. With
    the head in two parts it is its own reference. In a model in which no line reads
    the basal mean token (a mean token dropout of 1 and cells for every line) the
    reference has none either: it is the ``no_cells`` control of every line, and
    the token map has no gradient. For a centred head, it is instead the block of
    the SL training lines (``Data.training_lines``) with every cell, no draw and their
    own gene-level inputs."""
    if model.head_form in CENTERED:
        return line_tokens(model, data, data.training_lines, None, None)

    def absent(tables: Mapping[str, Tensor]) -> dict[str, Tensor]:
        return {name: torch.zeros_like(table[:1]) for name, table in tables.items()}

    # else the token map trains through the reference alone, on an input no line has
    cells_alone = data.mean_token_dropout == 1.0 and bool(
        (data.offsets[1:] > data.offsets[:-1]).all()
    )
    line = model.tokens(
        torch.zeros_like(data.expression[:1]), None, None, absent(data.context_inputs),
        torch.zeros(1, dtype=torch.bool, device=data.device) if cells_alone else None,
    )  # fmt: skip
    genes = absent(data.gene_context_inputs)
    if data.pair_wide is not None:
        genes[WIDE] = torch.zeros_like(data.pair_wide[:1])
    line = line._replace(genes=genes).one(0)
    if data.pair_channels:
        line = line._replace(
            channels={n: torch.zeros_like(t[0]) for n, t in data.pair_channels.items()}
        )
    if getattr(model, "line_contrast", False):
        # it has no state: a block of itself is its reference, and no line part
        return line._replace(reference=line.block())
    return line._replace(reference=line) if model.head_form in TWO_PART else line


def line_features(
    model: GeneLineModel,
    data: Data,
    u: Tensor,
    tokens: Line,
    config: Mapping[str, Any],
) -> Callable[[Tensor, Tensor, Tensor], Tensor] | None:
    """With ``model.pair_features``: the function of rows (``a``, ``b``: gene
    positions; ``combinatorial``) that gives ``pair_in_line`` of the line of
    ``tokens`` minus ``pair_in_line`` on the reference input (rows, ``PAIR_WIDTH``).
    On the reference the scaled expression is 0, no gene is silenced, the presence
    flags are the line's own and the predicted dependency is the model's on
    ``reference_line``; so the difference is zero for the reference input itself.
    The predicted dependency (on the rows ``u`` of ``gene_vectors``) has no
    gradient. None without the features."""
    if data.pair_wide is None:
        return None
    wide = tokens.genes[WIDE].float()
    # value, silenced flag (the scaled flag is above 0 only where it is 1), presence
    value, silenced, present = wide[:, 0], (wide[:, 1] > 0).float(), wide[:, -1].bool()
    chunk = int(config["eval"]["genes_per_chunk"])

    def dependency(line: Line) -> Tensor:
        block = line.block()
        with torch.no_grad():
            return torch.cat([
                model.dependency(u[part], block, block.of(part))[0]
                for part in torch.arange(len(u), device=u.device).split(chunk)
            ])  # fmt: skip

    own, base = dependency(tokens), dependency(reference_line(model, data))
    none = torch.zeros_like(value)

    def features(a: Tensor, b: Tensor, combinatorial: Tensor) -> Tensor:
        return pair_in_line(
            a, b, combinatorial, value, silenced, present, own, **data.pair_index
        ) - pair_in_line(a, b, combinatorial, none, none, present, base,
                         **data.pair_index)  # fmt: skip

    return features


def row_scores(
    model: GeneLineModel,
    pairs: PairRows,
    u: Tensor,
    at: Tensor,
    tokens: Line,
    features: Callable[[Tensor, Tensor, Tensor], Tensor] | None,
) -> Tensor:
    """The SL logit of the row positions ``at`` read on ``tokens``; ``features``:
    ``line_features`` of those tokens; with ``tokens.channels``, also each channel's
    rows at ``pairs.pair[at]``; with ``pairs.lookup``, also the pair lookup of the
    rows (the same on every input of the line, so every control keeps it). A centred
    head on one line also reads the two
    genes' gene-level inputs in the training lines of its reference block."""
    a, b, flag = pairs.a[at], pairs.b[at], pairs.combinatorial[at]
    reference = tokens.reference if model.head_form in CENTERED else None
    channels = (
        None
        if tokens.channels is None
        else {n: t[pairs.pair[at]].float() for n, t in tokens.channels.items()}
    )
    if pairs.lookup is not None:
        channels = {**(channels or {}), LOOKUP: pairs.lookup[at]}
    return model.pair(
        u[a], u[b], flag, tokens, tokens.of(a), tokens.of(b),
        None if features is None else features(a, b, flag),
        *(() if reference is None else (reference.of(a), reference.of(b))),
        **({} if channels is None else {"channels": channels}),
    )  # fmt: skip


def target_form(config: Mapping[str, Any]) -> str:
    """The ``target`` of ``model.representation``; ``full`` without the section."""
    return (config["model"].get("representation") or {"target": "full"})["target"]


def geneeffect(data: Data, form: str, genes: Tensor, out: Tensor) -> Tensor:
    """The model's GeneEffect (lines, genes) on the scale of ``Data.targets`` from
    the readout's outputs ``out`` (``GeneLineModel.readout``) of the gene positions
    ``genes``, for the target ``form`` (``TARGETS``): each output is put back in
    GeneEffect units before a sum."""
    if form == "full":
        return out[..., 0]
    means = data.gene_means
    (mean_centre, mean_sd), (centre, sd) = means.mean_scale, means.residual_scale
    mean = means.mean[genes]
    if form in TWO_OUTPUTS:
        mean = mean_centre + mean_sd * out[..., 0]
    return (mean + centre + sd * out[..., -1] - data.centre) / data.scale


def geneeffect_terms(
    model: GeneLineModel,
    data: Data,
    form: str,
    genes: Tensor,
    lines: Tensor,
    gene: Tensor,
    v: Tensor,
) -> dict[str, Tensor]:
    """The terms of the GeneEffect loss of a block (``gene``, ``v``: ``read`` of the
    block), by name, each a masked MSE on its own standardized target: ``full``; or
    ``residual``, over the block's values; with two outputs (``TWO_OUTPUTS``) also
    ``mean``, over the genes with a value in the block, each once. With
    ``kind_residual`` the residual is less the shift of the line's kind."""
    target, out = data.targets[lines][:, genes], model.readout(gene, v)
    if form == "full":
        return {"full": masked_mse(out[..., 0], target)}
    means = data.gene_means
    (mean_centre, mean_sd), (centre, sd) = means.mean_scale, means.residual_scale
    mean = means.mean[genes]
    residual = target * data.scale + data.centre - mean - centre
    if form == "kind_residual":
        residual = residual - means.kind_shift[data.real[lines].long()][:, genes]
    terms = {"residual": masked_mse(out[..., -1], residual / sd)}
    if form in TWO_OUTPUTS:
        some = torch.isfinite(target).any(dim=0)
        error = out[0, :, 0] - (mean - mean_centre) / mean_sd
        terms["mean"] = (error.square() * some).sum() / some.sum()
    return terms


def dependency_loss(
    model: GeneLineModel,
    data: Data,
    genes: Tensor,
    lines: Tensor,
    config: Mapping[str, Any],
    generator: torch.Generator,
    parts: dict[str, list[Tensor]] | None = None,
) -> Tensor:
    """The GeneEffect loss of a block of genes by fit lines (it has a label): the
    sum of ``geneeffect_terms`` (``parts`` gets each term); with ``Data.alignment``,
    plus the alignment loss of the block's lines with the two inputs (the module
    docstring)."""
    cells = config["cells"]
    tokens = line_tokens(
        model, data, lines, int(cells["per_step"]), generator, float(cells["dropout"])
    )
    u = model.gene_vectors()[genes]
    gene, v = model.read(u, tokens, tokens.of(genes))
    terms = geneeffect_terms(model, data, target_form(config), genes, lines, gene, v)
    loss = sum(terms.values())
    for name, term in terms.items() if parts is not None else ():
        parts.setdefault(name, []).append(term.detach())
    if not data.alignment:
        return loss
    both = torch.isin(lines, data.paired)
    if both.sum() < 2:
        return loss
    bulk = line_tokens(model, data, lines[both], None, None, bulk_read=True)
    gene_bulk, v_bulk = model.read(u, bulk, bulk.of(genes), fixed=True)
    target = (v - gene)[both].detach()
    target = target - target.mean(dim=0, keepdim=True)
    read = v_bulk - gene_bulk
    read = read - read.mean(dim=0, keepdim=True)
    size = target.square().sum() + read.detach().square().sum()
    gap = (read - target).square().sum() / size.clamp_min(1e-12)
    return loss + data.alignment * gap


#: Of the fit lines with the two inputs, every one in this many stays out of the
#: alignment loss (``Data.paired_held``).
HELD_PAIRED = 5
#: The genes ``alignment_telemetry`` reads: a fixed draw of at most this many.
TELEMETRY_GENES = 2048


@scoring
def alignment_telemetry(
    model: GeneLineModel, data: Data, lines: Tensor
) -> dict[str, Any] | None:
    """How near the bulk read of each of ``lines`` (they have cells and bulk RNA) is
    to the read of its cells, on a fixed draw of genes; None with fewer than two
    lines. ``D`` is the part of ``V`` that the line gives, as one vector for a line
    (genes x width). ``cosine``: of the two ``D`` of a line. With the mean over the
    lines removed from each read: ``own``, the cosine of the two ``D`` of a line;
    ``other``, of the ``D`` of two different lines; ``nearest``, the share of lines
    whose own bulk read has the highest cosine. ``z``: the Pearson correlation,
    over the genes, of the two reads' ``z`` of a line, each less its mean over the
    lines. Each is the mean over the lines. ``cells_constant`` and
    ``bulk_constant``: the share of lines whose ``D`` in that read is the median
    ``D`` of the lines, so the read gives the line nothing of its own (a fusion
    whose hidden units are all at zero)."""
    if len(lines) < 2:
        return None
    draw = torch.Generator().manual_seed(0)
    genes = torch.randperm(len(data.genes), generator=draw)[:TELEMETRY_GENES]
    genes = genes.to(data.device)
    u = model.gene_vectors()[genes]
    reads = []
    for bulk_read in (False, True):
        tokens = line_tokens(model, data, lines, None, None, bulk_read=bulk_read)
        gene, v = model.read(u, tokens, tokens.of(genes))
        reads.append(((v - gene).flatten(1), model.readout(gene, v).sum(-1)))
    (d_cells, z_cells), (d_bulk, z_bulk) = reads

    def centred(t: Tensor, dim: int = 0) -> Tensor:
        return t - t.mean(dim=dim, keepdim=True)

    cosine = (
        F.normalize(centred(d_cells), dim=1) @ F.normalize(centred(d_bulk), dim=1).T
    )

    def constant(d: Tensor) -> float:
        off = (d - d.median(dim=0).values).norm(dim=1)
        return float((off <= 1e-6 * d.norm(dim=1).clamp_min(1e-12)).float().mean())

    count = len(lines)
    own = cosine.diagonal()
    at = torch.arange(count, device=cosine.device)
    return {
        "lines": count,
        "cosine": float(F.cosine_similarity(d_cells, d_bulk, dim=1).mean()),
        "own": float(own.mean()),
        "other": float((cosine.sum() - own.sum()) / (count * (count - 1))),
        "nearest": float((cosine.argmax(dim=1) == at).float().mean()),
        "cells_constant": constant(d_cells),
        "bulk_constant": constant(d_bulk),
        "z": float(
            F.cosine_similarity(
                centred(centred(z_cells), 1), centred(centred(z_bulk), 1), dim=1
            ).mean()
        ),
    }


def stage_one_telemetry(
    model: GeneLineModel, data: Data, config: Mapping[str, Any]
) -> dict[str, Any]:
    """With the config's ``alignment``: ``alignment_telemetry`` on the fit lines
    with the two inputs in the loss (``fit``) and out of it (``held``) and on the SL
    training lines with both, and the GeneEffect loss of the bulk-only SL training
    lines; else nothing."""
    if data.paired is None:
        return {}
    bulk_loss = None
    if len(data.bulk_stop):
        z = predict_dependency(model, data, data.bulk_stop, config)
        bulk_loss = float(masked_mse(z, data.targets[data.bulk_stop].cpu()))
    return {
        "bulk_stop_loss": bulk_loss,
        "alignment": {
            "fit": alignment_telemetry(model, data, data.paired),
            "held": alignment_telemetry(model, data, data.paired_held),
            "sl_train": alignment_telemetry(model, data, data.paired_check),
        },
    }


@scoring
def predict_dependency(
    model: GeneLineModel,
    data: Data,
    lines: Tensor,
    config: Mapping[str, Any],
    context: bool = True,
) -> Tensor:
    """The model's GeneEffect on the scale of ``Data.targets`` (``geneeffect``;
    lines x genes, on the CPU) with every cell of each line; without the context
    token of the knowledge context when ``context`` is false. With the line
    contrast, the reference of a line is the fit lines of its kind."""
    u = model.gene_vectors()[:-1]
    chunk, form = int(config["eval"]["genes_per_chunk"]), target_form(config)
    out = torch.empty(len(lines), len(u))
    references: dict[bool, Line] = {}
    for i, line in enumerate(lines.tolist()):
        tokens = line_tokens(model, data, torch.tensor([line]), None, None)
        if getattr(model, "line_contrast", False):
            kind = data.real is None or bool(data.real[line])
            if kind not in references:
                references[kind] = contrast_reference(model, data, line, data.fit)
            tokens = tokens._replace(reference=references[kind])
        if not context:
            tokens = tokens._replace(context=None)
        for part in torch.arange(len(u), device=u.device).split(chunk):
            read = model.readout(*model.read(u[part], tokens, tokens.of(part)))
            out[i, part.cpu()] = geneeffect(data, form, part, read)[0].cpu()
    return out


def stop_loss(model: GeneLineModel, data: Data, config: Mapping[str, Any]) -> float:
    z = predict_dependency(model, data, data.stop, config)
    return float(masked_mse(z, data.targets[data.stop].cpu()))


def basal_groups(
    model: GeneLineModel,
    parameters: Sequence[torch.nn.Parameter],
    decay: float | None,
    **options: Any,
) -> list[dict[str, Any]]:
    """The optimizer's groups of ``parameters`` (each with ``options``): one group
    without ``decay``; with it, the basal read (``basal_parameters``) has that weight
    decay, but for a bias or a norm gain (one dimension), which has none, and the
    other parameters keep the optimizer's."""
    if decay is None:
        return [{"params": list(parameters), **options}]
    basal = {id(p) for p in model.basal_parameters()}
    own = [p for p in parameters if id(p) in basal]
    groups = [
        {"params": [p for p in parameters if id(p) not in basal], **options},
        {"params": [p for p in own if p.ndim > 1], "weight_decay": float(decay),
         **options},
        {"params": [p for p in own if p.ndim <= 1], "weight_decay": 0.0, **options},
    ]  # fmt: skip
    return [group for group in groups if group["params"]]


def blocks(count: int, size: int, generator: torch.Generator) -> list[Tensor]:
    return list(torch.split(torch.randperm(count, generator=generator), size))


def fit_dependency(
    model: GeneLineModel,
    data: Data,
    config: Mapping[str, Any],
    generator: torch.Generator,
    parameters: Sequence[torch.nn.Parameter] | None = None,
    weight_decay: float | None = None,
    learning_rate: float | None = None,
) -> list[dict[str, Any]]:
    """Stage one. Leaves ``model`` at the epoch with the lowest loss on the SL
    training lines (epoch 0, the model as it comes in, is a candidate).
    ``parameters``: what trains (default: the backbone), with ``weight_decay`` and
    ``learning_rate`` (default: the stage's); every other parameter is frozen. The
    basal read has ``stage_one.basal_weight_decay`` when it is set (``basal_groups``),
    and the learning rate rises in a line over ``stage_one.warmup_steps`` steps."""
    train = config["stage_one"]
    parameters = model.backbone() if parameters is None else list(parameters)
    trained = {id(p) for p in parameters}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in trained)
    rate = train["learning_rate"] if learning_rate is None else learning_rate
    optimizer = torch.optim.AdamW(
        basal_groups(model, parameters, train["basal_weight_decay"]), lr=rate,
        weight_decay=train["weight_decay"] if weight_decay is None else weight_decay,
    )  # fmt: skip
    warm, done = int(train["warmup_steps"]), 0
    best = stop_loss(model, data, config)
    state, bad = copy.deepcopy(model.state_dict()), 0
    history = [{"epoch": 0, "train_loss": None, "stop_loss": best}
               | stage_one_telemetry(model, data, config)]  # fmt: skip
    for epoch in range(1, int(train["max_epochs"]) + 1):
        losses, parts, began = [], {}, time.monotonic()
        lines = [data.fit[b] for b in blocks(len(data.fit), train["lines_per_step"],
                                            generator)]  # fmt: skip
        genes = blocks(len(data.genes), train["genes_per_step"], generator)
        steps = [(g, c) for g in genes for c in lines]
        for index in torch.randperm(len(steps), generator=generator).tolist():
            block, fit_lines = steps[index]
            block = block.to(data.device)
            if not torch.isfinite(data.targets[fit_lines][:, block]).any():
                continue
            loss = dependency_loss(
                model, data, block, fit_lines, config, generator, parts
            )
            finite_loss(loss, f"stage one, epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            clip(parameters, train["clip_norm"])
            if done < warm:
                for group in optimizer.param_groups:
                    group["lr"] = rate * (done + 1) / warm
            done += 1
            optimizer.step()
            losses.append(loss.detach())
        held = stop_loss(model, data, config)
        history.append(
            {"epoch": epoch, "train_loss": float(torch.stack(losses).mean()),
             "stop_loss": held, "steps": len(losses),
             "seconds": time.monotonic() - began,
             # the terms of a loss with more than one
             **{f"train_{name}_loss": float(torch.stack(terms).mean())
                for name, terms in parts.items() if len(parts) > 1}}
            | stage_one_telemetry(model, data, config)
        )  # fmt: skip
        log.info(
            "stage one, epoch %d: training loss %.4f, loss on the early-stop lines "
            "%.4f (epoch 0: %.4f)",
            epoch, history[-1]["train_loss"], held, history[0]["stop_loss"],
        )  # fmt: skip
        if held < best:
            best, state, bad = held, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= int(train["patience"]):
                break
    model.load_state_dict(state)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return history


def cross_line_examples(rows: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """The cross-line examples of the training rows (``training_rows``): a row with
    the SL call and a row without it, of one study, design and pair (``gene_a``,
    ``gene_b``) in two different lines. One entry for each study with an example,
    studies in sorted order: the row positions (with the call, without it)."""
    keep = np.flatnonzero(training_rows(rows))
    keys = ["study_id", "design", "gene_a", "gene_b"]
    frame = rows.iloc[keep][[*keys, "model_id", "label"]].assign(position=keep)
    both = frame[frame["label"] == 1].merge(
        frame[frame["label"] == 0], on=keys, suffixes=("_pos", "_neg")
    )
    both = both[both["model_id_pos"] != both["model_id_neg"]]
    return [
        (study["position_pos"].to_numpy(), study["position_neg"].to_numpy())
        for _, study in both.groupby("study_id", sort=True)
    ]


@dataclass
class MiningRows:
    """With ``stage_two.mining``: each training line's called rows and not-called
    rows with their draw rates (CPU), and what the telemetry of the mined rows
    reads, for each row on the device: ``near``, a not-called row above the
    ``NEAR_MISS`` percentile of the oriented score among the not-called rows of its
    screen; ``other``, the SL fraction of
    its pair in its study's other training lines (0 without one); ``study``, its
    study's position in ``studies``."""

    sides: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]]
    near: Tensor
    other: Tensor
    study: Tensor
    studies: list[str]


#: The distinct forms of ``stage_two.row_draw``: the power of a line's row count
#: that is its weight in the loss of a step (1: each row equal; 0: each line equal).
LINE_WEIGHT = {"distinct": 1.0, "distinct_line_mean": 0.0, "distinct_root": 0.5}


@dataclass
class ClassOrder:
    """The training rows of one class of one screen in a line, for
    ``stage_two.row_draw: distinct``: ``take`` of them in each visit of the line,
    from ``order``, the rows of the current shuffled pass not used yet (CPU)."""

    rows: Tensor
    take: int
    order: Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))


@dataclass
class PairRows:
    """Row-level tensors on the device, each training line's rows with the
    benchmark's weights as draw rates, and each study's cross-line examples
    (``cross_line_examples``; empty without a cross-line loss). ``target``: the
    target of the pair loss with ``stage_two.soft_target`` (None: the label).
    ``lookup``: the pair lookup of each row with ``model.pair_lookup``.
    ``line_rates``: with ``stage_two.line_draw: study``, the draw rate of each line
    of ``draws`` in sorted order (None: every line equal). ``mining``:
    ``MiningRows``. ``orders``: with ``stage_two.row_draw: distinct``, the
    ``ClassOrder`` of each class of each screen of each line (None: the draw at
    ``draws``). ``line_pass``: with ``stage_two.steps_per_epoch: {passes: n}``, the
    lines
    of the current pass not visited yet. With ``stage_two.score_loss``: ``weight``,
    each row's confidence weight (form ``weighted``); ``percentile``, each row's class
    percentile q (float64, NaN without one) and ``screen``, its screen's code (form
    ``ordinal``)."""

    line: Tensor
    a: Tensor
    b: Tensor
    combinatorial: Tensor
    label: Tensor
    draws: dict[int, tuple[Tensor, Tensor]]  # line -> (row positions, rates), CPU
    cross: list[tuple[Tensor, Tensor]]  # study -> (positions with the call, without)
    pair: Tensor | None = None
    target: Tensor | None = None
    lookup: Tensor | None = None
    line_rates: Tensor | None = None
    mining: MiningRows | None = None
    orders: dict[int, list[ClassOrder]] | None = None
    line_pass: list[int] = field(default_factory=list)
    weight: Tensor | None = None
    percentile: Tensor | None = None
    screen: Tensor | None = None
    cm_mis: HierarchicalRankingDataset | None = None
    anchors: tuple[tuple[int, ...], ...] = ()

    def vectors(self, u: Tensor) -> Tensor:
        """Insert one differentiable mean per composite before the missing-gene row."""
        if not self.anchors:
            return u
        means = [u[list(members)].mean(0, keepdim=True) for members in self.anchors]
        return torch.cat([u[:-1], *means, u[-1:]])


def cm_mis_screens(
    rows: pd.DataFrame,
    keep: np.ndarray,
    weight: np.ndarray | None,
    strata: np.ndarray | None = None,
) -> dict[tuple[int, int, int], RankingScreen]:
    """The CM-MIS hierarchy of the training rows: entity the line, study the study,
    screen one screen of the benchmark (``LIST_KEYS``); the positives its called rows
    and the negatives its not-called rows, by row position; with ``weight``, each
    negative's weight; with ``strata``, each negative's stratum."""
    chosen = rows[keep]
    frame = pd.DataFrame({
        "line": chosen["line"].to_numpy(),
        "study": pd.factorize(chosen["study_id"])[0],
        "screen": chosen.groupby(LIST_KEYS, sort=False).ngroup().to_numpy(),
        "at": np.flatnonzero(keep),
        "called": chosen["label"].to_numpy() == 1,
    })  # fmt: skip
    screens = {}
    for (line, study, screen), part in frame.groupby(["line", "study", "screen"]):
        at, called = part["at"].to_numpy(), part["called"].to_numpy()
        negatives = at[~called]
        screens[(int(line), int(study), int(screen))] = RankingScreen(
            positives=at[called].tolist(),
            negatives=negatives.tolist(),
            weights=None if weight is None else weight[negatives].tolist(),
            strata=None if strata is None else strata[negatives].tolist(),
        )
    return screens


def negative_strata(rows: pd.DataFrame, keep: np.ndarray) -> np.ndarray:
    """The stratum of each row (``STRATA_EDGES`` of its class percentile q)."""
    q = class_percentile(rows, keep)
    return np.where(
        np.isnan(q), len(STRATA_EDGES) + 1, np.digitize(q, STRATA_EDGES)
    ).astype(np.int64)


def pair_rows(data: Data, config: Mapping[str, Any]) -> PairRows:
    rows, device = data.rows, data.device
    term = config["line_term"]
    cross = []
    if config["stage_two"]["cross_line"] is not None or (
        term is not None and term["cross_line"] is not None
    ):
        cross = [
            (torch.from_numpy(p), torch.from_numpy(n))
            for p, n in cross_line_examples(rows)
        ]
        if not cross:
            raise ValueError(
                "a cross_line loss is set, but no study has two training lines "
                "that differ on a pair: no cross-line example"
            )
    ranking = study_lists(rows) if "unified" in config else rows
    keep = training_rows(ranking)
    chosen = ranking[keep]
    positive, negative = soft_weights(chosen, chosen["label"].to_numpy(float))
    weight = pd.Series(positive + negative, index=np.flatnonzero(keep))
    draws = {
        int(line): (torch.tensor(at.index.to_numpy()), torch.tensor(at.to_numpy()))
        for line, at in weight.groupby(chosen["line"].to_numpy())
    }
    two, spec = config["stage_two"], config["model"]["pair_lookup"]
    target = lookup = line_rates = mining = orders = None
    weight = percentile = screen_code = None
    score = two["score_loss"]
    if score is not None and score["form"] == "weighted":
        weight = torch.tensor(
            confidence_weight(rows, keep, float(score["scale"]), score["not_called"]),
            dtype=torch.float32, device=device,
        )  # fmt: skip
    cm_mis = None
    if two["cm_mis"] is not None:
        sampler = two["cm_mis"]
        cm_mis = HierarchicalRankingDataset(
            cm_mis_screens(
                ranking, keep,
                weight.cpu().double().numpy() if sampler["confidence_weighted"]
                else None,
                negative_strata(rows, keep) if sampler["stratified_negatives"]
                else None,
            ),
            CMMISConfig(**sampler),
        )  # fmt: skip
    if score is not None and score["form"] == "ordinal":
        percentile = torch.tensor(
            class_percentile(rows, keep), dtype=torch.float64, device=device
        )
        screen_code = torch.tensor(pd.factorize(rows["list_id"])[0], device=device)
    if two["row_draw"] in LINE_WEIGHT:
        # the quota of a screen: its share of rows_per_line at the benchmark's rates
        orders = {}
        for line, part in chosen.assign(at=np.flatnonzero(keep)).groupby("line"):
            orders[int(line)] = []
            for _, study in part.groupby("study_id"):
                share = 2 * part["study_id"].nunique() * study["list_id"].nunique()
                quota = max(1, round(int(two["rows_per_line"]) / share))
                for _, screen in study.groupby("list_id"):
                    sides = [
                        torch.tensor(screen["at"][screen["label"] == c].to_numpy())
                        for c in (1, 0)
                    ]
                    take = min(quota, len(sides[0]), len(sides[1]))
                    orders[int(line)] += [ClassOrder(side, take) for side in sides]
    if two["soft_target"] is not None:
        target = torch.tensor(
            soft_target(
                rows, keep, two["soft_target"]["not_called"],
                two["soft_target"]["called"],
            ).astype(np.float32),
            device=device,
        )  # fmt: skip
    if spec is not None:
        lookup = torch.tensor(
            pair_lookup(
                rows, keep, spec["by_study"],
                rows["stratum"].to_numpy() if spec["by_study"] else None,
            ),
            device=device,
        )  # fmt: skip
    if two["line_draw"] == "study":
        # a study drawn evenly, then one of its training lines evenly
        rate = pd.Series(0.0, index=sorted(draws))
        for members in chosen.groupby("study_id")["line"].unique():
            rate[members] += 1 / len(members)
        line_rates = torch.tensor((rate / rate.sum()).to_numpy())
    if two["mining"] is not None:
        called = torch.from_numpy(rows["label"].to_numpy() == 1)
        study, studies = pd.factorize(rows["study_id"])
        ramp = soft_target(rows, keep, [[NEAR_MISS, 0.0], [1.0, 1.0]], KEEP_CALLS)
        near = (ramp > 0) & ~called.numpy()
        mining = MiningRows(
            sides={
                line: (at[called[at]], rates[called[at]],
                       at[~called[at]], rates[~called[at]])
                for line, (at, rates) in draws.items()
            },
            near=torch.tensor(near, device=device),
            other=torch.tensor(
                other_line_values(rows, keep, True)[:, 0], device=device
            ),
            study=torch.tensor(study, device=device),
            studies=[str(s) for s in studies],
        )  # fmt: skip
    return PairRows(
        line=torch.tensor(rows["line"].to_numpy(), device=device),
        a=torch.tensor(rows["a"].to_numpy(), device=device),
        b=torch.tensor(rows["b"].to_numpy(), device=device),
        combinatorial=torch.tensor(
            (rows["design"] != "anchor").to_numpy(), device=device
        ),
        label=torch.tensor(rows["label"].to_numpy(np.float32), device=device),
        draws=draws,
        cross=cross,
        pair=torch.tensor(rows["pair"].to_numpy(), dtype=torch.long, device=device)
        if data.pair_channels
        else None,
        target=target,
        lookup=lookup,
        line_rates=line_rates,
        mining=mining,
        orders=orders,
        weight=weight,
        percentile=percentile,
        screen=screen_code,
        cm_mis=cm_mis,
        anchors=data.anchors,
    )


def step_lines(
    pairs: PairRows, config: Mapping[str, Any], generator: torch.Generator
) -> list[int]:
    """The ``lines_per_step`` training lines of one step: drawn evenly, or at
    ``pairs.line_rates`` (``stage_two.line_draw: study``); with
    ``stage_two.steps_per_epoch: {passes: n}``, the next lines of a shuffled order of
    every
    line (the last step of a pass has the lines that are left)."""
    lines = sorted(pairs.draws)
    count = int(config["stage_two"]["lines_per_step"])
    if isinstance(config["stage_two"]["steps_per_epoch"], Mapping):
        if not pairs.line_pass:
            order = torch.randperm(len(lines), generator=generator).tolist()
            pairs.line_pass = [lines[at] for at in order]
        picks, pairs.line_pass = pairs.line_pass[:count], pairs.line_pass[count:]
        return picks
    if pairs.line_rates is None:
        picks = torch.randint(len(lines), (count,), generator=generator)
    else:
        picks = torch.multinomial(
            pairs.line_rates, count, replacement=True, generator=generator
        )
    return [lines[pick] for pick in picks.tolist()]


def epoch_steps(pairs: PairRows, config: Mapping[str, Any]) -> int:
    """The steps of one epoch (the steps between two validation checks):
    ``stage_two.steps_per_epoch``, or with ``{passes: n}`` the steps of ``n`` visits
    of every training line."""
    train, steps = config["stage_two"], config["stage_two"]["steps_per_epoch"]
    if isinstance(steps, Mapping):
        one_pass = -(-len(pairs.draws) // int(train["lines_per_step"]))
        return int(steps["passes"]) * one_pass
    return int(steps)


def step_rows(
    data: Data, pairs: PairRows, config: Mapping[str, Any], generator: torch.Generator
) -> Iterator[tuple[int, Tensor]]:
    """The lines and row positions of one step: the lines of ``step_lines``,
    ``rows_per_line`` rows of each drawn at the benchmark's weights, or with
    ``stage_two.row_draw: distinct``, the ``distinct_rows`` of each class of each
    screen of the line."""
    train = config["stage_two"]
    for line in step_lines(pairs, config, generator):
        if pairs.orders is not None:
            at = [distinct_rows(order, generator) for order in pairs.orders[line]]
            yield line, torch.cat(at).to(data.device)
            continue
        positions, rates = pairs.draws[line]
        yield line, positions[
            torch.multinomial(
                rates, int(train["rows_per_line"]), replacement=True,
                generator=generator,
            )
        ].to(data.device)  # fmt: skip


def distinct_rows(order: ClassOrder, generator: torch.Generator) -> Tensor:
    """``order.take`` different rows of one class of a screen, the next ones of its
    shuffled pass; a pass that ends starts a new shuffled pass, so every row is used
    once before one is used again. The rows of this visit from the old pass go to
    the end of the new pass, so a visit has no row twice."""
    head = order.order[: order.take]
    more = order.take - len(head)
    if more == 0:
        order.order = order.order[order.take :]
        return head
    fresh = order.rows[torch.randperm(len(order.rows), generator=generator)]
    used = torch.isin(fresh, head)
    fresh = torch.cat([fresh[~used], fresh[used]])
    order.order = fresh[more:]
    return torch.cat([head, fresh[:more]])


def mining_beta(mining: Mapping[str, Any], epoch: int) -> float:
    """The hardness weight of ``mined_rows`` after ``epoch`` finished epochs of the
    phase: it rises evenly from 0 to ``beta`` over ``warmup_epochs``; an infinite
    ``beta`` (the top rows) starts after them."""
    beta, warm = float(mining["beta"]), int(mining["warmup_epochs"])
    if epoch >= warm:
        return beta
    return 0.0 if math.isinf(beta) else beta * epoch / warm


def mined_rows(
    pairs: PairRows,
    line: int,
    config: Mapping[str, Any],
    generator: torch.Generator,
    beta: float,
    loss_of: Callable[[Tensor], Tensor],
) -> tuple[Tensor, Tensor]:
    """The row positions of one line of a mining step, and those of them that were
    mined (CPU). Online hard example mining (Shrivastava 2016) with a bounded
    hardness: a pool of candidate rows without repeats, the loss of each from the
    current model (``loss_of``, no gradient), and the rows with the largest
    ``beta * loss + Gumbel noise`` kept; ``beta`` 0 is an even draw from the pool
    (the model is not read), an infinite ``beta`` the top rows by loss.
    ``scope: not_called`` keeps the benchmark's class balance: half of
    ``rows_per_line`` is called rows drawn as in ``step_rows``, and the other half
    is mined from ``pool`` times as many not-called rows drawn at the benchmark's
    rates. ``scope: every_row`` has no class ratio: ``rows_per_line`` rows mined
    from ``pool`` times as many rows of the line drawn evenly. A line with too few
    rows for a pool has no mining: with ``not_called``, its not-called half is the
    draw of ``step_rows`` (the class balance stays); with ``every_row``, each of
    its rows once."""
    train, mining = config["stage_two"], config["stage_two"]["mining"]
    rows = int(train["rows_per_line"])
    called, called_rates, other, other_rates = pairs.mining.sides[line]
    if mining["scope"] == "every_row":
        keep, fixed = rows, called[:0]
        every = torch.cat([called, other])
        pool = every[torch.randperm(len(every), generator=generator)]
        pool = pool[: int(mining["pool"]) * keep]
    else:
        keep = rows // 2
        fixed = called[
            torch.multinomial(
                called_rates, rows - keep, replacement=True, generator=generator
            )
        ]
        if len(other) <= keep:
            at = torch.multinomial(other_rates, keep, True, generator=generator)
            return torch.cat([fixed, other[at]]), other[at]
        pool = other[
            torch.multinomial(
                other_rates, min(len(other), int(mining["pool"]) * keep),
                replacement=False, generator=generator,
            )
        ]  # fmt: skip
    if len(pool) > keep:
        draw = torch.rand(len(pool), generator=generator).clamp(1e-12, 1 - 1e-7)
        noise = -torch.log(-torch.log(draw))  # Gumbel
        if beta == 0:
            value = noise
        else:
            loss = loss_of(pool).detach().cpu().double()
            value = loss if math.isinf(beta) else beta * loss + noise
        pool = pool[value.topk(keep).indices]
    return torch.cat([fixed, pool]), pool


def pair_loss(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
    step: int = 0,
    telemetry: list[dict[str, Any]] | None = None,
    visits: list[dict[str, Any]] | None = None,
) -> Tensor:
    """Binary cross-entropy of one step (``step_rows``), each line equal (with a
    distinct ``stage_two.row_draw``, the mean of the lines' losses weighted by their
    row counts to the power ``LINE_WEIGHT``: 1, each row equal), on the
    label or, with ``stage_two.soft_target``, on ``pairs.target``; with
    ``stage_two.focal_gamma``, the focal form of ``target_loss``. With
    ``stage_two.mining``, the rows of each line are those of ``mined_rows`` at the
    ``mining_beta`` of the epoch of ``step`` (the count of steps of the phase before
    this one), read on the cells of the step, and ``telemetry`` gets one record of
    the mined rows for each line. With ``stage_two.cross_line``, plus its ``weight``
    times ``cross_line_loss`` of the model's score. With ``stage_two.score_loss``,
    each line's loss is ``score_loss``. Without mining, ``visits`` gets one record of
    each visit of a line (``visit_record``)."""
    cells, train = config["cells"], config["stage_two"]
    u = pairs.vectors(model.gene_vectors())
    target = pairs.label if pairs.target is None else pairs.target

    def score(at: Tensor, tokens: Line) -> Tensor:
        features = line_features(model, data, u, tokens, config)
        return row_scores(model, pairs, u, at, tokens, features)

    def tokens_of(line: int) -> Line:
        return one_line(
            model, data, line, int(cells["per_step"]), generator,
            float(cells["dropout"]),
        )  # fmt: skip

    losses, counts = [], []
    if train["mining"] is None:
        for line, at in step_rows(data, pairs, config, generator):
            scores = score(at, tokens_of(line))
            parts: dict[str, Any] = {}
            if train["score_loss"] is None:
                losses.append(target_loss(scores, target[at], train["focal_gamma"]))
            else:
                losses.append(score_loss(scores, at, pairs, train["score_loss"], parts))
            counts.append(len(at))
            if visits is not None:
                visits.append(visit_record(pairs, line, at, step, losses[-1], parts))
    else:
        beta = mining_beta(train["mining"], step // int(train["steps_per_epoch"]))
        chunk = int(config["eval"]["rows_per_chunk"])
        for line in step_lines(pairs, config, generator):
            tokens = tokens_of(line)

            def loss_of(at: Tensor) -> Tensor:
                with torch.no_grad():
                    return torch.cat([
                        F.binary_cross_entropy_with_logits(
                            score(part, tokens), target[part], reduction="none"
                        )
                        for part in at.to(data.device).split(chunk)
                    ])  # fmt: skip

            at, mined = mined_rows(pairs, line, config, generator, beta, loss_of)
            at = at.to(data.device)
            scores = score(at, tokens)
            losses.append(target_loss(scores, target[at], train["focal_gamma"]))
            if telemetry is not None:
                telemetry.append(mining_record(pairs, mined.to(data.device), target))
    if train["row_draw"] in LINE_WEIGHT:
        rows = torch.tensor(counts, dtype=losses[0].dtype, device=losses[0].device)
        rows = rows ** LINE_WEIGHT[train["row_draw"]]
        loss = (torch.stack(losses) * rows).sum() / rows.sum()
    else:
        loss = torch.stack(losses).mean()
    cross = train["cross_line"]
    if cross is None:
        return loss
    return loss + float(cross["weight"]) * cross_line_loss(
        model, data, pairs, config, generator, int(cross["examples_per_step"]),
        lambda at, line, tokens: score(at, tokens),
    )  # fmt: skip


def cm_mis_loss(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
    batch: CMMISBatch,
    read: Mapping[int, Line] | None = None,
) -> Tensor:
    """The pair loss of one CM-MIS step (``stage_two.cm_mis``; the design
    ``docs/specs/2026-12-13-coverage-macro-mis-sampler.md``): each line of the batch
    read once on its cells of the step, its positive and negative rows scored on it,
    and each slot's loss (``cm_mis_slot_losses``; the loss of the step is their mean
    weighted by ``batch.mis_weights``). ``read``: what the model reads of each line
    of the batch, in the place of ``one_line``."""
    cells = config["cells"]
    u = pairs.vectors(model.gene_vectors())
    at = torch.cat([batch.unique_pos_ids, batch.neg_ids]).to(data.device)
    line = pairs.line[at]
    parts, order = [], []
    for c in batch.unique_entity_ids.tolist():
        mine = (line == c).nonzero().flatten()
        tokens = (
            read[c]
            if read is not None
            else one_line(
                model,
                data,
                c,
                int(cells["per_step"]),
                generator,
                float(cells["dropout"]),
            )
        )
        features = line_features(model, data, u, tokens, config)
        parts.append(row_scores(model, pairs, u, at[mine], tokens, features))
        order.append(mine)
    scores = torch.cat(parts)[torch.argsort(torch.cat(order))]
    first = len(batch.unique_pos_ids)
    return cm_mis_slot_losses(scores[:first], scores[first:], batch)


def target_loss(scores: Tensor, target: Tensor, gamma: float | None) -> Tensor:
    """Mean binary cross-entropy of the rows of one line. With ``gamma``, the focal
    loss for a target between 0 and 1 (Lin 2017; the quality focal loss of Li 2020):
    each row has the weight ``|target - sigmoid(score)| ** gamma``, so a row the
    model already fits counts little. The weights are divided by their mean in the
    line (no gradient through that mean): the loss keeps the scale of the plain
    cross-entropy beside the GeneEffect loss and the weight decay."""
    loss = F.binary_cross_entropy_with_logits(scores, target, reduction="none")
    if gamma is None:
        return loss.mean()
    weight = (target - torch.sigmoid(scores)).abs().pow(gamma)
    return (weight * loss).sum() / weight.sum().detach().clamp_min(1e-12)


def score_loss(
    scores: Tensor,
    at: Tensor,
    pairs: PairRows,
    spec: Mapping[str, Any],
    parts: dict[str, Any] | None = None,
) -> Tensor:
    """The loss of one visit of a line with ``stage_two.score_loss`` on the 0/1 label:
    form ``weighted``, ``sum(w b) / sum(w)`` with each row's confidence weight ``w``
    (``pairs.weight``) and ``b`` its cross-entropy, so the loss keeps the scale of the
    plain cross-entropy; form ``ordinal``, the mean cross-entropy plus ``weight``
    times ``ordinal_term``. ``parts`` gets the cross-entropy, the ordinal term and its
    counts."""
    label = pairs.label[at]
    bce = F.binary_cross_entropy_with_logits(scores, label, reduction="none")
    out = {} if parts is None else parts
    if spec["form"] == "weighted":
        weight = pairs.weight[at]
        out["weight"] = float(weight.mean())
        out["bce"] = float(bce.detach().mean())
        return (weight * bce).sum() / weight.sum()
    term, used, comparisons = ordinal_term(
        scores, pairs.percentile[at], pairs.screen[at], label, float(spec["gap"])
    )
    out.update(
        bce=float(bce.detach().mean()), ordinal=float(term.detach()),
        comparisons=int(comparisons),
        used_called=int((used & (label == 1)).sum()),
        used_not_called=int((used & (label == 0)).sum()),
    )  # fmt: skip
    return bce.mean() + float(spec["weight"]) * term


def ordinal_term(
    scores: Tensor, q: Tensor, screen: Tensor, label: Tensor, gap: float
) -> tuple[Tensor, Tensor, int]:
    """The ordinal term of one visit: the rows in groups of one screen and one class;
    in group g every ordered comparison (i, j) of two rows with a finite q and
    ``q_i - q_j >= gap``, once, with i the stronger row; ``R_g`` the mean of
    ``softplus(z_j - z_i)`` over them (0 for none); the term
    ``sum_g (n_g / n) R_g``, with ``n_g`` the rows of g (with those without q) and
    ``n`` the rows of the visit. Returns the term, the rows in a comparison and the
    count of comparisons."""
    group = screen * 2 + label.long()
    finite = torch.isfinite(q)
    value = torch.where(finite, q, torch.zeros_like(q))
    pairs = (
        (group[:, None] == group[None, :])
        & finite[:, None]
        & finite[None, :]
        # q is a rank over a count: a difference of exactly ``gap`` may round below it
        & (value[:, None] - value[None, :] >= gap - GAP_TOLERANCE)
    )
    codes, inverse, sizes = torch.unique(group, return_inverse=True, return_counts=True)
    loss = F.softplus(scores[None, :] - scores[:, None]) * pairs
    count = torch.zeros(len(codes), device=scores.device, dtype=scores.dtype)
    count = count.index_add(0, inverse, pairs.sum(1).to(scores.dtype))
    total = torch.zeros(len(codes), device=scores.device, dtype=scores.dtype)
    total = total.index_add(0, inverse, loss.sum(1))
    mean = torch.where(count > 0, total / count.clamp_min(1), torch.zeros_like(total))
    term = (sizes.to(scores.dtype) / len(scores) * mean).sum()
    return term, pairs.any(1) | pairs.any(0), int(pairs.sum())


def visit_record(
    pairs: PairRows,
    line: int,
    at: Tensor,
    step: int,
    loss: Tensor,
    parts: Mapping[str, Any],
) -> dict[str, Any]:
    """One visit of a line in a step: its line, rows, called rows and loss, the parts
    of ``score_loss``, and on the first step of a phase the row positions (the draw
    that ``draw_digest`` compares between runs)."""
    label = pairs.label[at]
    record = {"line": line, "step": step, "rows": len(at),
              "called": int((label == 1).sum()), "loss": float(loss.detach()),
              **parts}  # fmt: skip
    if step == 0:
        record["at"] = at.cpu().tolist()
    return record


def visit_totals(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The sums of the counts of ``visit_record`` over ``records``, and the means of
    the loss and of the parts of ``score_loss`` over the visits; ``empty_visits``,
    the visits of the ordinal term with no comparison."""
    out: dict[str, Any] = {"visits": len(records)}
    for key in ("rows", "called", "comparisons", "used_called", "used_not_called"):
        if records and key in records[0]:
            out[key] = int(sum(r[key] for r in records))
    for key in ("loss", "bce", "ordinal", "weight"):
        if records and key in records[0]:
            out[key] = float(np.mean([r[key] for r in records]))
    if records and "comparisons" in records[0]:
        out["empty_visits"] = int(sum(r["comparisons"] == 0 for r in records))
    return out


def draw_digest(records: Sequence[Mapping[str, Any]]) -> str | None:
    """A digest of the row positions of the first step of a phase: two runs with one
    seed draw the same rows when their digests are equal."""
    first = [(r["line"], r["at"]) for r in records if "at" in r]
    if not first:
        return None
    return hashlib.sha256(json.dumps(first).encode()).hexdigest()


def mining_record(pairs: PairRows, mined: Tensor, target: Tensor) -> dict[str, Any]:
    """Sums over the mined rows of one line of one step (``mining_telemetry``)."""
    rows = pairs.mining
    plain = mined[pairs.label[mined] == 0]
    return {
        "rows": len(mined),
        "not_called": len(plain),
        "near": int(rows.near[plain].sum()),
        "other": float(rows.other[plain].sum()),
        "target": float(target[plain].sum()),
        "study": torch.bincount(rows.study[mined], minlength=len(rows.studies)).cpu(),
    }


def mining_telemetry(
    records: Sequence[Mapping[str, Any]], studies: Sequence[str]
) -> dict[str, Any]:
    """What the mined rows of one epoch are (a report, no rule reads it):
    ``mined_called``, the share of called rows among them; of the not-called ones,
    ``mined_near_miss`` (the share in the top of their screen by oriented score),
    ``mined_other_lines`` (the mean SL fraction of their pairs in the study's other
    training lines) and ``mined_target`` (their mean target); ``mined_studies``,
    the share of each study with a mined row."""
    rows = sum(r["rows"] for r in records)
    plain = max(sum(r["not_called"] for r in records), 1)
    study = torch.stack([r["study"] for r in records]).sum(0) / max(rows, 1)
    return {
        "mined_called": 1 - sum(r["not_called"] for r in records) / max(rows, 1),
        "mined_near_miss": sum(r["near"] for r in records) / plain,
        "mined_other_lines": sum(r["other"] for r in records) / plain,
        "mined_target": sum(r["target"] for r in records) / plain,
        "mined_studies": {
            studies[i]: round(float(share), 4)
            for i, share in enumerate(study)
            if share > 0
        },
    }


@scoring
def pair_scores(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    rows: np.ndarray,
    config: Mapping[str, Any],
    tokens_of: Callable[[int], Line] | None = None,
) -> np.ndarray:
    """The SL logit of each row position in ``rows``, with every cell of its line;
    ``tokens_of`` gives a line other tokens than its own (``basal_input_controls``)."""
    u = pairs.vectors(model.gene_vectors())
    chunk = int(config["eval"]["rows_per_chunk"])
    at = torch.tensor(rows, device=data.device)
    out = torch.empty(len(at))
    line_of = pairs.line[at]

    def own(line: int) -> Line:
        return one_line(model, data, line, None, None)

    for line in line_of.unique().tolist():
        tokens = (tokens_of or own)(line)
        features = line_features(model, data, u, tokens, config)
        mine = torch.nonzero(line_of == line).squeeze(1)
        for start in range(0, len(mine), chunk):
            part = at[mine[start : start + chunk]]
            out[mine[start : start + chunk].cpu()] = row_scores(
                model, pairs, u, part, tokens, features
            ).cpu()
    lines = np.asarray(data.lines)[line_of.cpu().numpy()]
    return finite_scores(out.numpy().astype(np.float64), lines, "the SL score")


def other_lines(data: Data, config: Mapping[str, Any]) -> list[dict[int, int]]:
    """``eval.other_lines`` maps of each benchmark line to another line: the pool is
    the benchmark lines not in ``Data.channel_missing``. Map ``k`` gives a pool line
    the line ``k + 1`` places before it in a seeded pool order, and a line outside the
    pool the ``k``-th line of that order, so no map gives the line itself or a missing
    line and no two maps give the same line."""
    lines = np.unique(data.rows["line"])
    pool = np.array(
        [line for line in lines.tolist() if line not in data.channel_missing],
        dtype=lines.dtype,
    )
    outside = [line for line in lines.tolist() if line in data.channel_missing]
    order = np.random.default_rng(int(config["seed"])).permutation(pool)
    count = int(config["eval"]["other_lines"])
    if count >= len(order):
        raise ValueError(
            f"eval.other_lines: {count}, but the other-line pool has {len(order)} lines"
        )
    ordered = order.tolist()
    return [
        dict(zip(ordered, np.roll(order, k + 1).tolist()))
        | {line: ordered[k] for line in outside}
        for k in range(count)
    ]


def other_line_name(k: int) -> str:
    """The name of the control on map ``k`` of ``other_lines``: ``other_line``, then
    ``other_line_2``, ``other_line_3``, ..."""
    return "other_line" if k == 0 else f"other_line_{k + 1}"


@scoring
def basal_input_controls(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    every: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """The SL logit of every row with the line's input replaced (no refit):
    ``mean_input``, the fit lines' mean expression, no cells and no line or gene
    input (``reference_line``), so the score reads the genes alone (with the head in
    two parts: its first part; with a centred head: ``s_pair``, the mean over the SL
    training lines); ``other_line``, ``other_line_2``, ...:
    everything the model reads of another benchmark line, one for each map of
    ``other_lines``; ``no_cells``, the line's own input without its cells (a line that
    reads its cells alone keeps a zero basal mean token), so the difference from the
    score is what the cells add; with soft subgroups,
    ``pooled_cells``, the subgroups of each line pooled to their weighted mean
    before the cell token map, so the difference from the score is what the model
    reads beyond the pooled input (the spread terms, and the change of the mapped
    mean when the map is not linear), and with cell-program tokens, each cell
    replaced by the mean cell of its set; with a knowledge
    context, ``no_context``, the line's own input without its context token, so the
    difference from the score is what the knowledge context adds. ``every``: the row
    positions to score (None: every row)."""
    every = np.arange(len(data.rows)) if every is None else every
    mean = reference_line(model, data)
    out = {
        "mean_input": pair_scores(model, data, pairs, every, config, lambda line: mean)
    }
    for k, other in enumerate(other_lines(data, config)):
        out[other_line_name(k)] = pair_scores(
            model, data, pairs, every, config,
            lambda line: one_line(model, data, other[line], None, None),
        )  # fmt: skip
    out["no_cells"] = pair_scores(
        model, data, pairs, every, config,
        lambda line: one_line(model, data, line, None, None, with_cells=False),
    )  # fmt: skip
    if data.prior is not None or getattr(model, "programs", 0):
        out["pooled_cells"] = pair_scores(
            model, data, pairs, every, config,
            lambda line: one_line(model, data, line, None, None, pooled=True),
        )  # fmt: skip
    if model.knowledge_form is not None:
        out["no_context"] = pair_scores(
            model, data, pairs, every, config,
            lambda line: one_line(model, data, line, None, None)._replace(context=None),
        )  # fmt: skip
    return out


def fit_epochs(
    model: GeneLineModel,
    data: Data,
    config: Mapping[str, Any],
    optimizer: torch.optim.Optimizer,
    step: Callable[[], Tensor],
    scores: Callable[[np.ndarray], np.ndarray],
    steps_per_epoch: int,
    epochs: int,
    patience: int,
    name: str,
) -> tuple[dict[str, Tensor], float, list[dict[str, Any]]]:
    """The epoch loop of stage two and of the line term: ``step`` gives the loss of
    one step of the ``steps_per_epoch`` of an epoch (``epoch_steps``; its gradient
    norm limited to ``stage_two.clip_norm``); the validation
    ``SELECT`` metric of ``scores`` (of the validation row positions) selects the
    epoch, and the history holds every validation metric of each epoch. Returns the
    weights, that validation metric and history of the best epoch; the model is left
    at its last epoch, with every parameter trainable again (also on an error).
    With ``stage_two.ema_decay``, the weights scored and returned are the exponential
    moving average, over the steps, of the trained weights; the rate of a step is
    ``min(decay, (1 + t) / (10 + t))``, so the first steps do not hold the average
    at the start weights. The training itself goes on from the weights of the last
    step."""
    val = np.flatnonzero((data.rows["split"] == "val").to_numpy())
    val_rows = data.rows.iloc[val]
    trained = [p for group in optimizer.param_groups for p in group["params"]]
    decay = config["stage_two"]["ema_decay"]
    average = None if decay is None else [p.detach().clone() for p in trained]
    steps = 0
    best, state, bad, history = -np.inf, None, 0, []
    tracker = data.tracker
    try:
        for epoch in range(1, epochs + 1):
            losses, began = [], time.monotonic()
            for _ in range(steps_per_epoch):
                loss = finite_loss(step(), f"{name}, epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                clip(trained, config["stage_two"]["clip_norm"])
                if tracker is not None:
                    tracker.log("train", {"phase": name, "epoch": epoch,
                                          "loss": float(loss.detach()),
                                          **group_readings(optimizer)})  # fmt: skip
                    tracker.step += 1
                optimizer.step()
                losses.append(loss.detach())
                if average is not None:
                    steps += 1
                    rate = min(float(decay), (1 + steps) / (10 + steps))
                    for mean, parameter in zip(average, trained):
                        mean.lerp_(parameter.detach(), 1 - rate)
            if average is not None:  # score and keep the averaged weights
                last = [p.detach().clone() for p in trained]
                with torch.no_grad():
                    for parameter, mean in zip(trained, average):
                        parameter.copy_(mean)
            seconds = time.monotonic() - began
            held = sl_metrics(val_rows, scores(val), int(config["top_k"]))["val"]
            history.append(
                {"epoch": epoch, "train_loss": float(torch.stack(losses).mean()),
                 **{f"val_{m}": held[m] for m in METRICS},
                 "val_four_metric_mean": float(np.mean([held[m] for m in METRICS])),
                 "seconds": seconds, "steps_per_second": steps_per_epoch / seconds,
                 # the peak of the run so far
                 "peak_gpu_gb": torch.cuda.max_memory_allocated(data.device) / 2**30
                 if data.device.type == "cuda" else None}
            )  # fmt: skip
            if tracker is not None:
                tracker.log("epoch", {"phase": name, **history[-1]})
            log.info(
                "%s, epoch %d: training loss %.4f, validation normalized AUPRC %.4f, "
                "recall in the top 10%% %.4f", name, epoch, history[-1]["train_loss"],
                held[SELECT], held["recall_top10"],
            )  # fmt: skip
            stop = False
            if held[SELECT] > best:
                best, state, bad = held[SELECT], copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                stop = bad >= patience
            if average is not None:
                with torch.no_grad():
                    for parameter, weights in zip(trained, last):
                        parameter.copy_(weights)
            if stop:
                break
    finally:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    if state is None:
        raise RuntimeError("no epoch had a validation normalized AUPRC")
    return state, float(best), history


def group_readings(optimizer: torch.optim.Optimizer) -> dict[str, float]:
    """The learning rate and gradient norm of each parameter group of a step (after
    its backward), by the group's ``name`` (its place without one)."""
    out = {}
    for k, group in enumerate(optimizer.param_groups):
        name = group.get("name", "group")
        if f"lr_{name}" in out:  # a name of two groups
            name = f"{name}{k}"
        grads = [
            p.grad.detach().flatten() for p in group["params"] if p.grad is not None
        ]
        out[f"lr_{name}"] = float(group["lr"])
        out[f"grad_norm_{name}"] = (
            float(torch.linalg.vector_norm(torch.cat(grads))) if grads else 0.0
        )
    return out


def pair_groups(
    model: GeneLineModel, config: Mapping[str, Any], joint: bool, with_line_term: bool
) -> list[dict[str, Any]]:
    """The optimizer's parameter groups of stage two: the pair head (and the line
    term) at the stage's learning rate, with each pair channel in its own group at
    the ``weight_decay`` of its config; with ``joint``, the backbone at
    ``backbone_learning_rate``. A knowledge context with its own ``weight_decay``
    keeps it: its parameters are a group of their own. The basal read keeps
    ``stage_one.basal_weight_decay`` (``basal_groups``)."""
    train, knowledge = config["stage_two"], config["model"]["knowledge_context"]
    channels = {
        **config["model"]["pair_channels"],
        LOOKUP: config["model"]["pair_lookup"],
    }
    channel_ids = {id(p) for p in model.pair_channel_terms.parameters()}
    heads = [p for p in model.head_parameters() if id(p) not in channel_ids]
    groups = [{"params": heads + (model.line_parameters() if with_line_term else []),
               "name": "head"}]  # fmt: skip
    for name, term in model.pair_channel_terms.items():
        groups.append(
            {
                "params": list(term.parameters()),
                "weight_decay": float(channels[name]["weight_decay"]),
                "name": f"channel_{name}",
            }
        )
    if not joint:
        return groups
    backbone = model.backbone()
    if knowledge is not None and knowledge["weight_decay"] is not None:
        own = model.knowledge_parameters()
        ids = {id(p) for p in own}
        backbone = [p for p in backbone if id(p) not in ids]
        groups.append({"params": own, "lr": train["backbone_learning_rate"],
                       "weight_decay": float(knowledge["weight_decay"])})  # fmt: skip
    groups += basal_groups(
        model, backbone, config["stage_one"]["basal_weight_decay"],
        lr=train["backbone_learning_rate"], name="backbone",
    )  # fmt: skip
    if model.encoder is not None:
        # no weight decay: it pulls a pretrained weight to zero
        groups.append({"params": model.encoder.trained, "weight_decay": 0.0,
                       "lr": float(config["encoder"]["learning_rate"]),
                       "name": "encoder"})  # fmt: skip
    return groups


def fit_pairs(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
    geneeffect_weight: float | None,
    with_line_term: bool = False,
    record: dict[str, Any] | None = None,
) -> tuple[dict[str, Tensor], float, list[dict[str, Any]]]:
    """Stage two from the model's present weights. ``geneeffect_weight`` None: the
    stage-one model is frozen and the head alone trains (for a centred head, ``r``
    does not train in the frozen phase); a number: the whole model
    trains, with the GeneEffect loss at that weight. With ``with_line_term``, the
    line term trains with the pair head: the loss is ``line_term_loss`` with the
    gradient into ``f``, and validation reads ``line_term_scores``. Returns the
    weights, validation ``SELECT`` metric and history of the best epoch; the
    model is left at its last epoch. With the config's ``encoder``, the encoder's
    ``trained`` weights train in the whole-model phase at ``encoder.learning_rate``:
    the lines of a step read ``LiveCells.rows``, and each validation scoring first
    writes the rows of the validation lines again from the encoder
    (``LiveCells.refresh``). ``record`` gets the phase's steps, seconds, the digest
    of its first draw (``draw_digest``) and the ``visit_totals`` of each line; each
    epoch of the history gets the ``visit_totals`` of its steps (``visits``)."""
    train, one = config["stage_two"], config["stage_one"]
    joint = geneeffect_weight is not None
    for parameter in model.backbone():
        parameter.requires_grad_(joint)
    if model.head_form in CENTERED:
        model.head[1].weight.requires_grad_(joint)
    # the encoder trains in the whole-model phase alone, and only its ``trained``
    live = data.live if joint else None
    if model.encoder is not None:
        trained = {id(p) for p in model.encoder.trained}
        for parameter in model.encoder.parameters():
            parameter.requires_grad_(joint and id(parameter) in trained)
    optimizer = torch.optim.AdamW(
        pair_groups(model, config, joint, with_line_term),
        lr=train["learning_rate"], weight_decay=train["weight_decay"],
    )  # fmt: skip

    steps, telemetry, visits = itertools.count(), [], []
    started = time.monotonic()
    batches = monitor = None
    phase = "whole_model" if joint else "frozen"
    if pairs.cm_mis is not None:
        # one loader for the phase, so its negative queues go on between epochs
        seed = int(torch.randint(2**62, (), generator=generator))
        loader = make_cm_mis_loader(pairs.cm_mis, seed=seed)
        batches = (batch for _ in itertools.count() for batch in loader)
        monitor = CMMISMonitor(pairs.cm_mis, len(data.rows))
        head = [p for p in model.head_parameters() if p.requires_grad]
        log.info(
            "CM-MIS: %d positives of %d screens in %d lines; %d steps a coverage pass",
            pairs.cm_mis.N, len(pairs.cm_mis.screens), pairs.cm_mis.C, len(loader),
        )  # fmt: skip

    def step() -> Tensor:
        if with_line_term:
            loss = line_term_loss(model, data, pairs, config, generator, train_f=True)
        elif batches is not None:
            batch, at = next(batches), next(steps)
            slot = cm_mis_loss(model, data, pairs, config, generator, batch)
            w = batch.mis_weights.to(slot.device, slot.dtype) / len(slot)
            cover = batch.b_cov_t
            loss = (w * slot).sum()
            seen = monitor.observe(batch, slot)
            if at % ALIGN_EVERY == 0 and head:
                seen["coverage_replay_cosine"] = gradient_cosine(
                    (w[:cover] * slot[:cover]).sum(), (w[cover:] * slot[cover:]).sum(),
                    head,
                )  # fmt: skip
            telemetry.append(seen)
            if data.tracker is not None:
                data.tracker.log(f"cm_mis_{phase}", seen)
            rows = torch.cat([batch.unique_pos_ids, batch.neg_ids]).to(data.device)
            for line in batch.unique_entity_ids.tolist():
                mine = rows[pairs.line[rows] == line]
                visits.append(visit_record(pairs, line, mine, at, loss, {}))
        else:
            loss = pair_loss(
                model, data, pairs, config, generator, next(steps), telemetry, visits
            )
        if joint:
            genes = torch.randperm(len(data.genes), generator=generator)
            lines = torch.randperm(len(data.fit), generator=generator)
            genes = genes[: one["genes_per_step"]].to(data.device)
            lines = data.fit[lines[: one["lines_per_step"]].to(data.device)]
            # a block without a value has no GeneEffect term: the SL step stays
            if torch.isfinite(data.targets[lines][:, genes]).any():
                loss = loss + geneeffect_weight * dependency_loss(
                    model, data, genes, lines, config, generator
                )
        return loss

    scores = line_term_scores if with_line_term else pair_scores

    def validation(val: np.ndarray) -> np.ndarray:
        if live is not None:  # the rows of the validation lines, from the encoder
            lines = sorted(set(data.rows["line"].iloc[val].tolist()))
            live.refresh(model.encoder, data, lines)
        return scores(model, data, pairs, val, config)

    if live is not None:
        live.active = True
    try:
        state, best, history = fit_epochs(
            model, data, config, optimizer, step, validation,
            epoch_steps(pairs, config), int(train["max_epochs"]),
            int(train["patience"]),
            f"stage two, {'whole model' if joint else 'frozen stage one'}"
            + (" with the line term" if with_line_term else ""),
        )  # fmt: skip
    finally:
        if live is not None:
            live.active = False
    per_epoch = epoch_steps(pairs, config) * int(train["lines_per_step"])
    if batches is not None:
        per_epoch = epoch_steps(pairs, config)
        for at, entry in enumerate(history):
            part = telemetry[at * per_epoch : (at + 1) * per_epoch]
            entry["cm_mis"] = {
                key: float(np.mean(seen))
                if (seen := [r[key] for r in part if key in r])
                else None
                for key in part[0] | {"coverage_replay_cosine": None}
            } | {"mis_weight_max": max(r["mis_weight_max"] for r in part)}
        telemetry = []
        summary, screens, by_line = monitor.summary()
        if record is not None:
            record["cm_mis"] = summary
        if data.tracker is not None:
            data.tracker.log(f"cm_mis_{phase}_phase", {
                k: v for k, v in summary.items() if k != "passes"
            })  # fmt: skip
            data.tracker.table(f"cm_mis_{phase}_screens", screens)
            data.tracker.table(f"cm_mis_{phase}_lines", by_line)
    for at, entry in enumerate(history if telemetry else []):
        entry.update(
            mining_telemetry(
                telemetry[at * per_epoch : (at + 1) * per_epoch], pairs.mining.studies
            )
        )
    every = epoch_steps(pairs, config)
    for at, entry in enumerate(history if visits else []):
        entry["visits"] = visit_totals([v for v in visits if v["step"] // every == at])
    if record is not None:
        names = np.asarray(data.lines)
        record.update(
            steps=len(history) * epoch_steps(pairs, config),
            seconds=time.monotonic() - started,
            first_draw=draw_digest(visits),
            lines={
                str(names[line]): visit_totals([v for v in visits if v["line"] == line])
                for line in sorted({v["line"] for v in visits})
            },
        )  # fmt: skip
    return state, best, history


def line_term_of(
    model: GeneLineModel,
    data: Data,
    u: Tensor,
    line_u: Tensor,
    a: Tensor,
    b: Tensor,
    combinatorial: Tensor,
    line: int,
    tokens: Line,
) -> Tensor:
    """``D`` (rows,) of the pairs (``a``, ``b``: gene positions, -1 reads the zero
    row) read in ``line``: the line's ``tokens`` and its gene-in-line features of
    the two genes. ``line_u`` holds the rows of ``model.line_vectors()``. With
    ``data.pair_index``, also the pair-in-line features, from the line's wide
    expression and the model's predicted dependency of every gene in the line (on
    the rows ``u`` of ``gene_vectors`` and the same ``tokens``; no gradient)."""
    feature = int(data.in_line_at[line])
    if feature < 0:
        raise ValueError(f"line {data.lines[line]} has no gene-in-line features")

    def of(genes: Tensor) -> dict[str, Tensor]:
        return {n: t[feature, genes].float() for n, t in data.in_line.items()}

    pair = line_u.new_zeros(len(a), 0)
    if data.pair_index is not None:
        # value, silenced flag, presence; scaled columns (``read_in_line``)
        wide = data.in_line["wide_expression"][feature].float()
        block = tokens.block()
        with torch.no_grad():
            every = torch.arange(len(u), device=u.device)
            z = model.dependency(u, block, block.of(every))[0]
        pair = pair_in_line(
            # the scaled flag is above 0 only where the flag is 1
            a, b, combinatorial, wide[:, 0], (wide[:, 1] > 0).float(),
            wide[:, -1].bool(), z, **data.pair_index,
        )  # fmt: skip
    return model.line_term(
        line_u[a], line_u[b], combinatorial, of(a), of(b), pair, tokens,
        tokens.of(a), tokens.of(b),
    )  # fmt: skip


def line_score(
    model: GeneLineModel,
    data: Data,
    u: Tensor,
    line_u: Tensor,
    a: Tensor,
    b: Tensor,
    combinatorial: Tensor,
    line: int,
    tokens: Line,
    train_f: bool = False,
) -> Tensor:
    """``f + D`` (rows,) of the pairs read in ``line``: the model's own score (the
    pair head, on the rows ``u`` of ``gene_vectors``; no gradient unless
    ``train_f``) and the line term (on the rows ``line_u`` of ``line_vectors``), on
    the same ``tokens``."""
    with torch.set_grad_enabled(train_f and torch.is_grad_enabled()):
        f = model.pair(u[a], u[b], combinatorial, tokens, tokens.of(a), tokens.of(b))
    return f + line_term_of(model, data, u, line_u, a, b, combinatorial, line, tokens)


@scoring
def line_term_scores(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    rows: np.ndarray,
    config: Mapping[str, Any],
    read: Callable[[int], int] | None = None,
) -> np.ndarray:
    """The score ``s = f(c) + D(c) - mean over R of D(r)`` of each row position in
    ``rows``, with every cell of each line: ``f(c)``, the model's own score (the
    pair head) in the row's line ``c``; ``D(c)``, the line term in ``c``; ``R``, the
    SL training lines with training rows. ``read(line)`` names the line whose tokens
    and gene-in-line features stand in for ``line`` in ``f`` and ``D``; ``R`` does
    not change with it. The mean over ``R`` depends on the pair alone, so each
    distinct pair gets it once."""
    u = pairs.vectors(model.gene_vectors())
    line_u = pairs.vectors(model.line_vectors())
    chunk = int(config["eval"]["rows_per_chunk"])
    at = torch.tensor(rows, device=data.device)
    unique, inverse = torch.unique(
        torch.stack([pairs.a[at], pairs.b[at], pairs.combinatorial[at].long()], 1),
        dim=0,
        return_inverse=True,
    )
    reference = [(r, one_line(model, data, r, None, None)) for r in sorted(pairs.draws)]
    shared = torch.empty(len(unique), device=data.device)
    for start in range(0, len(unique), chunk):
        a, b, combinatorial = unique[start : start + chunk].T
        combinatorial = combinatorial.bool()
        deviations = [
            line_term_of(model, data, u, line_u, a, b, combinatorial, r, tokens)
            for r, tokens in reference
        ]
        shared[start : start + chunk] = torch.stack(deviations).mean(0)
    out = -shared[inverse]
    line_of = pairs.line[at]
    for line in line_of.unique().tolist():
        source = line if read is None else read(line)
        tokens = one_line(model, data, source, None, None)
        mine = torch.nonzero(line_of == line).squeeze(1)
        for start in range(0, len(mine), chunk):
            part = mine[start : start + chunk]
            row = at[part]
            out[part] += line_score(
                model, data, u, line_u, pairs.a[row], pairs.b[row],
                pairs.combinatorial[row], source, tokens,
            )  # fmt: skip
    lines = np.asarray(data.lines)[line_of.cpu().numpy()]
    return finite_scores(
        out.cpu().numpy().astype(np.float64), lines, "the score with the line term"
    )


def line_term_loss(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
    train_f: bool = False,
) -> Tensor:
    """Binary cross-entropy of ``s`` at one step: the rows of ``step_rows``, with
    ``f`` and ``D`` of a row's line on the same drawn tokens; ``R``,
    ``line_term.reference_lines`` SL training lines drawn with replacement, one
    draw for the step. With ``line_term.cross_line``, plus its ``weight`` times
    ``cross_line_loss``. ``f`` gets the gradient only with ``train_f``."""
    cells = config["cells"]
    per_line, dropout = int(cells["per_step"]), float(cells["dropout"])
    u = pairs.vectors(model.gene_vectors())
    line_u = pairs.vectors(model.line_vectors())
    lines = sorted(pairs.draws)
    drawn = torch.randint(
        len(lines), (int(config["line_term"]["reference_lines"]),), generator=generator
    ).tolist()
    reference = [
        (lines[i], one_line(model, data, lines[i], per_line, generator, dropout))
        for i in drawn
    ]
    steps = [
        (line, at, one_line(model, data, line, per_line, generator, dropout))
        for line, at in step_rows(data, pairs, config, generator)
    ]
    at = torch.cat([part for _, part, _ in steps])
    a, b, combinatorial = pairs.a[at], pairs.b[at], pairs.combinatorial[at]
    own = torch.cat([
        line_score(model, data, u, line_u, pairs.a[part], pairs.b[part],
                   pairs.combinatorial[part], line, tokens, train_f)
        for line, part, tokens in steps
    ])  # fmt: skip
    deviations = [
        line_term_of(model, data, u, line_u, a, b, combinatorial, r, tokens)
        for r, tokens in reference
    ]
    # every line has rows_per_line rows: the mean over rows weighs each line equally
    loss = F.binary_cross_entropy_with_logits(
        own - torch.stack(deviations).mean(0), pairs.label[at]
    )
    cross = config["line_term"]["cross_line"]
    if cross is None:
        return loss
    return loss + float(cross["weight"]) * cross_line_loss(
        model, data, pairs, config, generator, int(cross["examples_per_step"]),
        lambda rows, line, tokens: line_score(
            model, data, u, line_u, pairs.a[rows], pairs.b[rows],
            pairs.combinatorial[rows], line, tokens, train_f,
        ),
    )  # fmt: skip


def cross_line_loss(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
    count: int,
    score: Callable[[Tensor, int, Line], Tensor],
) -> Tensor:
    """The cross-line loss of one step: ``count`` examples, each from a study drawn
    evenly and then one of its examples drawn evenly; the mean of
    ``softplus(-(g+ - g-))``, with ``g = score(rows, line, tokens)`` of the row
    positions ``rows`` of ``line`` on its ``tokens``: the model's score
    (``pair_loss``), or ``f + D`` with the line term (the mean of ``D`` over ``R``
    is the same in the two lines, so it is left out). The rows of one line read one
    draw of its tokens."""
    cells = config["cells"]
    per_line, dropout = int(cells["per_step"]), float(cells["dropout"])
    picked = []
    for study in torch.randint(len(pairs.cross), (count,), generator=generator):
        positive, negative = pairs.cross[int(study)]
        k = int(torch.randint(len(positive), (), generator=generator))
        picked.append((int(positive[k]), int(negative[k])))
    at = torch.tensor(picked).T.reshape(-1).to(data.device)  # with the call first
    line_of = pairs.line[at]
    g = torch.zeros(len(at), device=data.device)
    for line in line_of.unique().tolist():
        mine = torch.nonzero(line_of == line).squeeze(1)
        tokens = one_line(model, data, line, per_line, generator, dropout)
        g = g.index_put((mine,), score(at[mine], line, tokens))
    return F.softplus(-(g[:count] - g[count:])).mean()


def fit_line_term(
    model: GeneLineModel,
    data: Data,
    pairs: PairRows,
    config: Mapping[str, Any],
    generator: torch.Generator,
) -> tuple[dict[str, Tensor], float, list[dict[str, Any]]]:
    """The line term from the model's present weights. Only the line head and the
    gene-in-line maps train, so ``f`` does not change. Returns the weights,
    validation ``SELECT`` metric of ``line_term_scores`` and history of the best
    epoch; the model is left at its last epoch."""
    term, train = config["line_term"], config["stage_two"]
    trained = model.line_parameters()
    ids = {id(p) for p in trained}
    for parameter in model.parameters():
        parameter.requires_grad_(id(parameter) in ids)
    optimizer = torch.optim.AdamW(
        trained, lr=term["learning_rate"], weight_decay=train["weight_decay"]
    )
    return fit_epochs(
        model, data, config, optimizer,
        lambda: line_term_loss(model, data, pairs, config, generator),
        lambda val: line_term_scores(model, data, pairs, val, config),
        epoch_steps(pairs, config), int(term["max_epochs"]), int(term["patience"]),
        "line term",
    )  # fmt: skip


#: The live encoder with its pretrained weights gives the rows of the frozen cache: a
#: cosine below this is another input (other genes, cells or centres), not rounding.
LIVE_COSINE = 0.99


def live_record(
    model: GeneLineModel, data: Data, refresh: bool = True
) -> dict[str, float]:
    """The cosine of each SL line's row of ``Data.cells`` with its row of the frozen
    cache (the least and the median over the lines). With ``refresh``, the check of
    the live encoder before it trains: the rows are first written from the encoder,
    the run stops when a cosine is below ``LIVE_COSINE``, and the rows of the cache
    are put back (the phases before the whole-model phase read the cache)."""
    lines = sorted(set(data.rows["line"].tolist()))
    if refresh:
        data.live.refresh(model.encoder, data, lines)
    cosine = data.live.cache_cosine(data, lines)
    if refresh:
        data.cells.copy_(data.live.cache)
        if cosine.min() < LIVE_COSINE:
            raise ValueError(
                f"the pretrained encoder gives another row than the frozen cache for "
                f"{data.lines[lines[int(cosine.argmin())]]}: cosine {cosine.min():.4f}"
            )
    return {"lines": len(lines), "least_cosine": float(cosine.min()),
            "median_cosine": float(np.median(cosine))}  # fmt: skip


def score_values(
    rows: pd.DataFrame, pairs: PairRows
) -> dict[str, list[dict[str, Any]]] | None:
    """The score coverage of the training rows (``conditional.training_rows``) by
    study and class and by line and class: the rows, those with an oriented score,
    the mean target of the pair loss (the label without a soft target) and the mean
    confidence weight (1 without one); None for rows without a ``score`` column.
    Telemetry: it selects nothing."""
    if "score" not in rows:
        return None
    keep = training_rows(rows)
    target = pairs.label if pairs.target is None else pairs.target
    weight = torch.ones_like(target) if pairs.weight is None else pairs.weight
    frame = rows.loc[keep, ["study_id", "model_id", "label"]].assign(
        scored=np.isfinite(class_percentile(rows, keep))[keep],
        target=target.cpu().numpy()[keep],
        weight=weight.cpu().numpy()[keep],
    )
    out = {}
    for name, by in (("by_study", "study_id"), ("by_line", "model_id")):
        table = frame.groupby([by, "label"]).agg(
            rows=("label", "size"), scored=("scored", "sum"),
            mean_target=("target", "mean"), mean_weight=("weight", "mean"),
        )  # fmt: skip
        out[name] = table.reset_index().to_dict("records")
    return out


def choose_phase(phases: Sequence[Mapping[str, Any]]) -> int:
    """The phase with the highest validation ``SELECT`` metric (the normalized
    AUPRC); the earlier phase wins a tie."""
    return max(range(len(phases)), key=lambda i: phases[i][f"val_{SELECT}"])


def scored_rows(data: Data, validation_only: bool) -> np.ndarray:
    """The row positions a run scores: every row, or with ``validation_only`` the
    rows of the training and validation lines (no test row is scored)."""
    split = data.rows["split"].to_numpy()
    return np.flatnonzero(split != "test") if validation_only else np.arange(len(split))


def part_generator(seed: int, part: int) -> torch.Generator:
    """A generator of its own for each part of a training: the draws of a part do
    not change with the number of epochs of the parts before it."""
    return torch.Generator().manual_seed(seed + 1_000_003 * part)


def start_state(run_dir: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    """The kept state of the finished run ``run_dir`` that a run starts from
    (``train``): ``state`` and ``weights`` of its ``states/frozen.pt`` (the run trains
    its whole-model phases alone) or, without that file, of its ``states/stage_one.pt``
    (the run trains stage two alone), and that run's ``metrics``, which hold the
    histories of the parts the run does not train. The two configs may differ in
    ``stage_two.geneeffect_weights`` alone."""

    def fixed(of: Mapping[str, Any]) -> dict[str, Any]:
        two = {k: v for k, v in of["stage_two"].items() if k != "geneeffect_weights"}
        return {**of, "stage_two": two}

    state = "frozen" if (run_dir / "states" / "frozen.pt").exists() else "stage_one"
    kept = torch.load(run_dir / "states" / f"{state}.pt", map_location="cpu")
    if fixed(kept["config"]) != fixed(jsonable(config)):
        raise ValueError(f"{run_dir}: {state}.pt was trained with another config")
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    return {"state": state, "weights": kept["weights"], "metrics": metrics}


def train(
    model: GeneLineModel,
    data: Data,
    config: Mapping[str, Any],
    validation_only: bool = False,
    states_dir: Path | None = None,
    start: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Stage one (in two parts with a knowledge context that trains after the
    backbone: the model without the form, then the context token map and the form
    alone; with ``stage_one.basal_part``, the basal read alone between the two), then
    stage two's phases; picks the phase by ``choose_phase``. With
    a ``line_term`` config, the line term then trains on that phase, and ``model`` is
    left at its best epoch. With ``line_term.joint``, the line term trains in each
    whole-model phase instead (the frozen phase is as without it: the untrained line
    term is 0), and no line-term phase follows. With ``validation_only``, the scores
    and the controls are of the rows of ``scored_rows`` alone (no line term).
    ``states_dir``: the run keeps there the model as built (``initial.pt``), after
    stage one and before any SL update (``stage_one.pt``), the best state of the
    frozen phase (``frozen.pt``) and, when the frozen phase is chosen, the best state
    of the first whole-model phase (``whole_model.pt``), each as ``best.pt``.
    ``start`` (``start_state``): the kept state of another run in place of the parts
    before it, which do not train and are not kept again; a part of its own
    generator draws as in a run without ``start``."""
    seed = int(config["seed"])

    def generator(part: int) -> torch.Generator:
        return part_generator(seed, part)

    def keep(name: str, weights: Mapping[str, Tensor]) -> None:
        if states_dir is not None:
            states_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"weights": weights, "config": jsonable(config)},
                       states_dir / f"{name}.pt")  # fmt: skip

    if start is None:
        keep("initial", model.state_dict())

    term = config["line_term"]
    joint = term is not None and term["joint"]
    pairs = pair_rows(data, config)
    knowledge = config["model"]["knowledge_context"]
    # the second part of stage one: a per-gene form that does not train jointly
    second = [] if knowledge is None or knowledge["joint"] else [
        p for p in model.knowledge_parameters()
        if id(p) not in {id(q) for q in model.head_parameters()}
    ]  # fmt: skip
    later = {id(p) for p in second}
    basal_history, part = None, config["stage_one"]["basal_part"]
    knowledge_history = None
    if start is not None:
        model.load_state_dict(start["weights"])
        stage_one, basal_history, knowledge_history = (
            start["metrics"][k]
            for k in ("stage_one_history", "basal_history", "knowledge_history")
        )
    else:
        stage_one = fit_dependency(
            model, data, config, generator(0),
            [p for p in model.backbone() if id(p) not in later],
        )  # fmt: skip
    # the basal read alone, on the gene vectors that the backbone's part left
    if part is not None and start is None:
        basal_history = fit_dependency(
            model, data, config, generator(7),
            [p for p in model.basal_parameters() if id(p) not in later],
            learning_rate=float(part["learning_rate"]),
        )  # fmt: skip
    if second and start is None:
        knowledge_history = fit_dependency(
            model, data, config, generator(1), second,
            float(knowledge["weight_decay"]),
        )  # fmt: skip
    encoder = None if data.live is None else {"pretrained": live_record(model, data)}
    digest = weights_digest(model.backbone())
    log.info("stage-one weights: sha256 %s", digest)
    if start is None:
        keep("stage_one", model.state_dict())
    elif digest != start["metrics"]["stage_one_digest"]:
        raise ValueError(
            "the kept state does not hold the stage-one weights of its run"
        )
    if data.tracker is not None:
        data.tracker.summary({"stage_one_digest": digest})
    phases, record = [], {}
    if start is not None and start["state"] == "frozen":
        frozen = start["weights"]
        phases.append(start["metrics"]["phases"][0])
    else:
        frozen, score, history = fit_pairs(
            model, data, pairs, config, generator(2), None, False, record
        )
        model.load_state_dict(frozen)
        phases.append({"phase": "frozen", "geneeffect_weight": None,
                       f"val_{SELECT}": score, "history": history,
                       **record})  # fmt: skip
        keep("frozen", frozen)
    states = [frozen]
    weights = config["stage_two"]["geneeffect_weights"]
    for phase, weight in enumerate(weights):
        model.load_state_dict(frozen)
        record = {}
        state, score, history = fit_pairs(
            model, data, pairs, config, generator(3 + phase), float(weight), joint,
            record,
        )  # fmt: skip
        phases.append({"phase": "trained further", "geneeffect_weight": float(weight),
                       f"val_{SELECT}": score, "history": history,
                       **record})  # fmt: skip
        states.append(state)
    chosen = choose_phase(phases)
    if chosen == 0 and len(states) > 1:
        keep("whole_model", states[1])
    model.load_state_dict(states[chosen])
    if encoder is not None:
        # every row from the chosen encoder: the scores, the controls and the report
        data.live.refresh(model.encoder, data, range(len(data.live.counts)))
        encoder["chosen"] = live_record(model, data, refresh=False)
    every = scored_rows(data, validation_only)
    result = {
        "score_values": score_values(data.rows, pairs),
        "encoder": encoder,
        "stage_one": stage_one,
        "knowledge_history": knowledge_history,
        "basal_history": basal_history,
        "phases": phases,
        "chosen": chosen,
        "scores": pair_scores(model, data, pairs, every, config),
        "controls": basal_input_controls(model, data, pairs, config, every),
        "line_term": None,
        "stage_one_digest": digest,
    }
    if term is None:
        return result
    if validation_only:
        raise ValueError("a validation-only run has no line term")
    if joint:
        score, history = phases[chosen][f"val_{SELECT}"], phases[chosen]["history"]
    else:
        state, score, history = fit_line_term(
            model, data, pairs, config, generator(3 + len(weights))
        )
        model.load_state_dict(state)
    result["line_term"] = {
        f"val_{SELECT}": score,
        "history": history,
        "scores": line_term_scores(model, data, pairs, every, config),
    }
    for k, other in enumerate(other_lines(data, config)):
        result["line_term"][other_line_name(k)] = line_term_scores(
            model, data, pairs, every, config, other.__getitem__
        )
    return result


def weights_digest(parameters: Sequence[torch.nn.Parameter]) -> str:
    """The sha256 of the values of ``parameters`` (the stage-one weights that stage
    two starts from: two runs with the same digest start stage two the same)."""
    digest = hashlib.sha256()
    for parameter in parameters:
        digest.update(parameter.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()


def geneeffect_table(
    model: GeneLineModel,
    data: Data,
    lines: Sequence[str],
    config: Mapping[str, Any],
    context: bool = True,
) -> pd.DataFrame:
    """The model's GeneEffect of ``lines`` (lines x genes): ``centre + z scale``;
    ``context``: as ``predict_dependency``."""
    position = {m: i for i, m in enumerate(data.lines)}
    z = predict_dependency(
        model, data, torch.tensor([position[m] for m in lines]), config, context
    ).numpy()
    return pd.DataFrame(
        data.centre + z * data.scale, index=list(lines), columns=data.genes
    )


def stage_one_metrics(
    predicted: pd.DataFrame,
    gene_effect: pd.DataFrame,
    definitions: Definitions,
    sides: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """The accepted stage-one metrics of the model's GeneEffect on each side's lines
    with GeneEffect."""
    scale, out = definitions.residual_scale, {}
    for name, lines in sides.items():
        lines = [m for m in lines if m in gene_effect.index]
        if not lines:
            out[name] = {"lines": 0}
            continue
        guess = residual_frame(predicted, lines, definitions).div(scale, axis=1)
        truth = residual_frame(gene_effect, lines, definitions).div(scale, axis=1)
        out[name] = {"lines": len(lines)} | wide_accuracy(guess, truth, definitions)
    return out


def read_sources(
    paths: Mapping[str, str], genes: Sequence[str]
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each gene source (an npz of ``axis``, ``vectors``, ``present``) on ``genes``,
    centred on its mean over the genes it covers; an absent gene is zero."""
    from src.experiments.stage_one.resident import centred

    out = {}
    for name, path in paths.items():
        with np.load(path) as payload:
            at = {str(g): i for i, g in enumerate(payload["axis"])}
            vectors = np.asarray(payload["vectors"], dtype=np.float32)
            listed = np.asarray(payload["present"], dtype=bool)
        index = np.array([at.get(g, -1) for g in genes])
        present = (index >= 0) & listed[index]
        aligned = np.where(present[:, None], vectors[index], 0.0)
        if not present.any():
            raise ValueError(f"{path} covers no gene of the model")
        out[name] = (centred(aligned, present, aligned[present].mean(axis=0)), present)
    return out


def fit_centre(
    parts: Sequence[np.ndarray], lines: Sequence[str], fit: set[str]
) -> np.ndarray:
    """The mean over the fit lines of each line's mean cell embedding (``parts``: the
    cell embeddings of ``lines``)."""
    return np.mean(
        [np.asarray(part, dtype=np.float32).mean(axis=0)
         for m, part in zip(lines, parts) if m in fit],
        axis=0,
    )  # fmt: skip


def read_cells(
    cache: Path | None,
    lines: Sequence[str],
    fit: set[str],
    centre: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The cell embeddings of ``lines`` (``<cache>/<ModelID>/embeddings.npy``) stacked
    (float16) and each line's count, centred on the mean over the fit lines of each
    line's mean cell, or on ``centre`` when it is given. Without a ``cache`` (the
    basal-mean-token variant), no line has a cell."""
    if cache is None:
        return np.zeros((0, 1), np.float16), np.zeros(len(lines), dtype=np.int64)
    missing = [m for m in lines if not (Path(cache) / m / "embeddings.npy").is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} lines with cells have no embeddings in {cache}: "
            f"{missing[:10]}"
        )
    parts = [np.load(Path(cache) / m / "embeddings.npy", mmap_mode="r") for m in lines]
    if centre is None:
        centre = fit_centre(parts, lines, fit)
    cells = np.concatenate(
        [(np.asarray(part, dtype=np.float32) - centre).astype(np.float16)
         for part in parts]
    )  # fmt: skip
    return cells, np.array([len(part) for part in parts])


def without_covariates(values: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    """``values`` (cells, width) with the centred ``covariates`` (cells, n) regressed
    out: only the directions the covariates span (their numerical rank), so a
    constant or a repeated covariate removes nothing more."""
    centred = covariates - covariates.mean(axis=0)
    u, size, _ = np.linalg.svd(centred, full_matrices=False)
    floor = (
        max(centred.shape)
        * np.finfo(size.dtype).eps
        * max(float(np.abs(covariates).max(initial=0.0)), 1.0)
    )
    q = u[:, size > floor]
    return values - q @ (q.T @ values)


def soft_subgroups(cells: np.ndarray, covariates: np.ndarray, count: int) -> np.ndarray:
    """The responsibilities (cells, ``count``) of a line's cells in ``count`` soft
    subgroups, by the rule of the stage-one probe (SL protocol §8): each cell
    embedding at unit RMS, the line mean and the ``covariates`` (cells, n; depth)
    removed, the line's first 32 principal components, a diagonal Gaussian mixture.
    The mixture's seed is 0 in every run: the subgroups are an input and do not change
    with the training seed."""
    e = cells / np.sqrt((cells**2).mean(axis=1, keepdims=True))
    e = without_covariates(e - e.mean(axis=0), covariates)
    p = PCA(min(32, len(e) - 1, e.shape[1]), random_state=0).fit_transform(e)
    mixture = GaussianMixture(
        count, covariance_type="diag", reg_covar=1e-3, random_state=0
    )
    return mixture.fit(p).predict_proba(p)


def subgroup_tokens(
    cache: Path,
    lines: Sequence[str],
    cells: np.ndarray,
    counts: np.ndarray,
    count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Each line's cells (``read_cells``) replaced by its soft subgroups: the
    centroids stacked (float16; the responsibility-weighted means of the cell
    embeddings), their weights (the mean responsibilities; they sum to 1 in a line),
    each line's number of subgroups, and each line's mean largest responsibility of a
    cell (1: every cell is in one subgroup). A line has ``min(count, cells //
    SUBGROUP_CELLS)`` subgroups and one at the least: its mean cell embedding. The
    depth covariates are the log total count and the number of detected genes on the
    cache's HVG counts (``<cache>/<ModelID>/hvg.npy``). A subgroup with less than one
    cell of weight is dropped: the readout's largest-subgroup terms do not weight a
    subgroup, so they must not read an empty one."""
    centroids, weights, sizes, sharp = [], [], [], []
    start = 0
    for line, n in zip(lines, counts.tolist()):
        x = cells[start : start + n].astype(np.float32)
        start += n
        k = min(count, n // SUBGROUP_CELLS)
        resp = np.ones((n, 1), np.float32)
        if k > 1:
            hvg = np.load(Path(cache) / line / "hvg.npy", mmap_mode="r")
            if len(hvg) != n:
                raise ValueError(f"{line}: {len(hvg)} rows of HVG counts, {n} cells")
            depth = np.stack(
                [np.log1p(hvg.sum(axis=1)), (np.asarray(hvg) > 0).sum(axis=1)], axis=1
            )
            resp = soft_subgroups(x, depth.astype(np.float64), k)
            resp = resp[:, resp.sum(axis=0) >= 1.0]
            resp = (resp / resp.sum(axis=1, keepdims=True)).astype(np.float32)
        mass = resp.sum(axis=0)
        centroids.append(((resp.T @ x) / mass[:, None]).astype(np.float16))
        weights.append(mass / n)
        sizes.append(len(mass))
        sharp.append(float(resp.max(axis=1).mean()))
    return (
        np.concatenate(centroids),
        np.concatenate(weights).astype(np.float32),
        np.array(sizes),
        np.array(sharp),
    )


def principal_components(
    expression: pd.DataFrame, lines: Sequence[str], count: int
) -> pd.DataFrame:
    """A table of the lines (lines x values: the scaled expression, or the mean cell
    embedding) as its first ``count`` principal components, fitted on ``lines`` and
    scaled to an SD of 1 on them (``ddof=0``)."""
    if count > min(len(lines), expression.shape[1]):
        raise ValueError(
            f"components: {count}, but the components are fitted on "
            f"{len(lines)} lines of {expression.shape[1]} values"
        )
    pca = PCA(n_components=count, random_state=0).fit(expression.loc[list(lines)])
    scores = pd.DataFrame(
        pca.transform(expression), index=expression.index,
        columns=[f"component_{i + 1}" for i in range(count)],
    )  # fmt: skip
    return scores / scores.loc[list(lines)].std(axis=0, ddof=0)


def bulk_cell_centre(
    bulk_cache: Path,
    cell_lines: Sequence[str],
    cells: np.ndarray,
    counts: np.ndarray,
    fit: set[str],
) -> tuple[np.ndarray, int]:
    """The centre that puts the pseudo-cells of a bulk-only line (``bulk_cache``) in
    the space of the centred real ``cells`` (``read_cells`` of ``cell_lines``), and
    the number of lines it is fitted on: the fit lines with both inputs. It is their
    mean pseudo-cell minus their mean centred real cell (each line equal), so a
    pseudo-cell minus this centre is ``e_bulk - mean(e_bulk) + mean(e_cell)`` in the
    centred space: the constant offset between the two inputs is removed (SL protocol
    §9)."""
    starts = np.concatenate([[0], np.cumsum(counts)])
    pseudo, real = [], []
    for i, m in enumerate(cell_lines):
        path = Path(bulk_cache) / m / "embeddings.npy"
        if m in fit and path.is_file():
            pseudo.append(np.load(path, mmap_mode="r").mean(axis=0))
            real.append(
                cells[starts[i] : starts[i + 1]].astype(np.float32).mean(axis=0)
            )
    if not pseudo:
        raise FileNotFoundError(
            f"no fit line with cells has pseudo-cells in {bulk_cache}: the offset "
            "between the two inputs cannot be fitted"
        )
    return (np.mean(pseudo, axis=0) - np.mean(real, axis=0)).astype(np.float32), len(
        pseudo
    )


def read_in_line(
    cache: Path, lines: Sequence[str], genes: Sequence[str], fit: Sequence[str]
) -> np.ndarray:
    """The gene-in-line features of ``lines`` (``<cache>/<ModelID>.npy``, genes x
    width on the axis of ``<cache>/genes.json``) on ``genes``: (lines, genes + 1,
    width + 1), float16. An entry is present when all its values are finite. Each
    column is centred and scaled (SD, ``ddof=0``) on the present entries of the
    ``fit`` lines; an absent entry is zero. The last column is the presence flag; the
    last gene row is zero. A scaled value outside the float16 range raises."""
    cache = Path(cache)
    missing = [m for m in lines if not (cache / f"{m}.npy").is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} lines have no gene-in-line features in {cache}: "
            f"{missing[:10]}"
        )
    at = {g: i for i, g in enumerate(json.loads((cache / "genes.json").read_text()))}
    index = np.array([at.get(g, -1) for g in genes])
    on_axis = np.flatnonzero(index >= 0)

    def one(model_id: str) -> tuple[np.ndarray, np.ndarray]:
        values = np.load(cache / f"{model_id}.npy", mmap_mode="r")[index[on_axis]]
        values = values.astype(np.float64)
        return values, np.isfinite(values).all(axis=1)

    width = np.load(cache / f"{lines[0]}.npy", mmap_mode="r").shape[1]
    total, squares, count = np.zeros(width), np.zeros(width), 0
    for model_id in fit:
        values, present = one(model_id)
        total += values[present].sum(axis=0)
        squares += np.square(values[present]).sum(axis=0)
        count += int(present.sum())
    mean = total / count
    sd = np.sqrt(np.maximum(squares / count - mean**2, 0.0))
    sd = np.where(sd > 0, sd, 1.0)
    # filled line by line: the whole array exists only in float16
    out = np.zeros((len(lines), len(genes) + 1, width + 1), np.float16)
    for i, model_id in enumerate(lines):
        values, present = one(model_id)
        with np.errstate(over="ignore"):
            out[i, on_axis, :width] = np.where(
                present[:, None], (values - mean) / sd, 0.0
            )
        if not np.isfinite(out[i]).all():
            raise ValueError(
                f"{cache}: a scaled value of {model_id} is outside float16"
            )
        out[i, on_axis, width] = present
    return out


def read_context_input(
    table: Path, lines: Sequence[str], fit: Sequence[str], components: int | None
) -> np.ndarray:
    """A context input (a parquet, ModelID x values) of ``lines``: (lines, width + 1),
    float32. A column that is constant over the ``fit`` lines in the table is dropped;
    every other column is centred and scaled (SD, ``ddof=0``) on them, but a column of
    zeros and ones is read as it is; a missing value is the fit mean. With
    ``components``, the scaled columns are read as that number of principal components
    of the fit lines, each with SD 1 there. A line outside the table is zero; the last
    column is the presence flag."""
    frame = pd.read_parquet(table)
    frame.index = frame.index.astype(str)
    if not frame.index.is_unique:
        raise ValueError(f"{table}: a line has two rows")
    inside = [m for m in fit if m in frame.index]
    if len(inside) < 2:
        raise ValueError(f"{table}: {len(inside)} fit lines have the input")
    fitted = frame.loc[inside].to_numpy(np.float64)
    count = np.isfinite(fitted).sum(axis=0)
    total = np.nansum(fitted, axis=0)
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    sd = np.sqrt(np.nansum(np.square(fitted - mean), axis=0) / np.maximum(count, 1))
    keep = sd > 0
    flags = np.isin(fitted, (0.0, 1.0)).all(axis=0)
    centre, scale = np.where(flags, 0.0, mean)[keep], np.where(flags, 1.0, sd)[keep]

    def scaled(values: np.ndarray) -> np.ndarray:
        return np.nan_to_num((values[:, keep] - centre) / scale)

    project = np.eye(int(keep.sum()))
    if components is not None:
        if components > min(len(inside), project.shape[0]):
            raise ValueError(
                f"{table}: {components} components from {len(inside)} fit lines and "
                f"{project.shape[0]} columns"
            )
        _, _, directions = np.linalg.svd(scaled(fitted), full_matrices=False)
        project = directions[:components].T
        spread = (scaled(fitted) @ project).std(axis=0)
        if not (spread > 1e-8 * spread.max()).all():
            raise ValueError(
                f"{table}: only {int((spread > 1e-8 * spread.max()).sum())} of "
                f"{components} components have a variance on the fit lines"
            )
        project = project / spread
    present = np.array([m in frame.index for m in lines])
    out = np.zeros((len(lines), project.shape[1] + 1), np.float32)
    held = frame.loc[[m for m in lines if m in frame.index]].to_numpy(np.float64)
    out[present, :-1] = scaled(held) @ project
    out[:, -1] = present
    return out


def own_expression(
    expression: pd.DataFrame, lines: Sequence[str], genes: Sequence[str]
) -> np.ndarray:
    """The line's own value of each gene in the scaled expression frame and the
    presence flag: (lines, genes + 1, 2), float16. A gene that is not an expression
    column is absent (zero); the last gene row is zero. A value outside the float16
    range raises."""
    frame = expression.loc[list(lines)].reindex(columns=list(genes))
    out = np.zeros((len(lines), len(genes) + 1, 2), np.float16)
    with np.errstate(over="ignore"):
        out[:, :-1, 0] = frame.fillna(0.0).to_numpy()
    if not np.isfinite(out).all():
        raise ValueError("the expression: a scaled value is outside float16")
    out[:, :-1, 1] = frame.notna().to_numpy()
    return out


def pair_index(genes: Sequence[str], reference: Any) -> dict[str, np.ndarray]:
    """The tables of ``pair_in_line`` on ``genes`` (and one last row for "no gene"),
    from the linear model's reference: ``paralogs`` (genes + 1, k; each gene's
    paralogs, closest first) and ``partners`` (its paralogs and complex co-members),
    padded with the last row's position, and ``member`` (genes + 1, genes + 1, bool),
    the partner relation in both directions."""
    from src.linear_model.gene_features import partner_index

    index = partner_index(genes, genes, reference)
    count = len(genes)
    member = np.zeros((count + 1, count + 1), bool)
    for gene, partners in enumerate(index.partners):
        member[gene, partners] = True
    member |= member.T
    np.fill_diagonal(member, False)

    def padded(lists: Sequence[np.ndarray]) -> np.ndarray:
        out = np.full((count + 1, max(1, *map(len, lists))), count)
        for gene, listed in enumerate(lists):
            out[gene, : len(listed)] = listed
        return out

    return {
        "paralogs": padded(index.paralogs),
        "partners": padded([np.flatnonzero(row) for row in member[:-1]]),
        "member": member,
    }


def seen_only_in(rows: pd.DataFrame, lines: Sequence[str]) -> dict[str, int]:
    """Per held-out side, the rows whose pair (study, ``gene_a``, ``gene_b``) has a
    training row in ``lines`` and in no other training line: pairs that the model saw
    in training and that the benchmark harness, which reads the split's training
    lines alone, counts as new."""
    keys = ["study_id", "gene_a", "gene_b"]
    train = rows[rows["split"] == "train"]
    inside = train["model_id"].isin(set(lines))
    only = (
        train.loc[inside, keys]
        .drop_duplicates()
        .merge(train.loc[~inside, keys].drop_duplicates(), how="left", indicator=True)
    )
    only = pd.MultiIndex.from_frame(only.loc[only["_merge"] == "left_only", keys])
    return {
        side: int(
            pd.MultiIndex.from_frame(rows.loc[rows["split"] == side, keys])
            .isin(only)
            .sum()
        )
        for side in ("val", "test")
    }


#: Stage one's early-stop lines: a draw with this seed of about this share of the
#: labelled single-cell training lines without an SL label, one patient at a time.
STOP_SHARE, STOP_SEED = 0.1, 0


def stage_one_lines(
    split: Any,
    excluded: set[str],
    bulk_labelled: Sequence[str],
    patient: pd.Series,
    sl_lines: set[str],
    with_geneeffect: set[str],
    with_cells: set[str],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Stage one's fit lines and early-stop lines. The candidates are the labelled
    training-side lines with GeneEffect: the split's labelled single-cell training
    lines (every lineage, as the stage-one frame, SL training lines included) and the
    labelled bulk-only lines (``bulk_labelled``, the linear model's, without its
    dropped lineages). The early-stop lines are the candidates of a seeded draw
    (``STOP_SEED``) of patients until about ``STOP_SHARE`` of the eligible lines: a
    patient is eligible when each of its candidates is a single-cell line with cells
    and no line of the patient has an SL label (``sl_lines``). Every other candidate is
    a fit line, so no patient has a fit line and an early-stop line. A held-out SL line
    (``split.val``, ``split.test``) or a line of its patient, or an ``excluded`` line,
    in either set raises. Also the counts of the draw."""
    from src.data.splits import assert_fit_eligible

    candidates = [
        m for m in (*split.supervised_train, *bulk_labelled) if m in with_geneeffect
    ]
    sl_patients = set(patient.reindex(sorted(sl_lines)).dropna())
    single = set(split.supervised_train) & with_cells
    groups: dict[str, list[str]] = {}
    for m in candidates:
        groups.setdefault(patient[m], []).append(m)
    eligible = sorted(
        p for p, members in groups.items()
        if p not in sl_patients and all(m in single for m in members)
    )  # fmt: skip
    goal = max(1, round(STOP_SHARE * sum(len(groups[p]) for p in eligible)))
    drawn: set[str] = set()
    for p in np.random.default_rng(STOP_SEED).permutation(eligible):
        if sum(len(groups[q]) for q in drawn) >= goal:
            break
        drawn.add(str(p))
    stop = [m for m in candidates if patient[m] in drawn]
    fit = [m for m in candidates if patient[m] not in drawn]
    if not stop:
        raise ValueError("no training line without an SL label: nothing to stop on")
    for model_id in [*fit, *stop]:
        if model_id in split.all_model_ids:
            assert_fit_eligible(model_id, split)
    held = {*split.val, *split.test, *excluded}
    # excluded by membership only: the final split's excluded lines are patient
    # siblings of its stage-one held-out lines, which are SL training lines
    held_patients = set(patient.reindex(sorted({*split.val, *split.test})).dropna())
    leaked = sorted(
        m for m in {*fit, *stop} if m in held or patient[m] in held_patients
    )
    if leaked:
        raise ValueError(
            f"held-out or excluded lines or patients in stage one: {leaked}"
        )
    if set(stop) & sl_lines or {patient[m] for m in fit} & drawn:
        raise ValueError("the early-stop lines hold an SL line or a fit line's patient")
    return (
        fit,
        stop,
        {
            "sl_training_lines_in_fit": len(set(fit) & sl_lines),
            "stop_patients": len(drawn),
        },
    )


def check_targets(targets: Tensor, lines: Sequence[str], held: set[str]) -> None:
    """Raise if a ``held`` line (held-out or excluded) has a finite target."""
    finite = torch.isfinite(targets).any(dim=1).tolist()
    leaked = sorted(m for m, f in zip(lines, finite) if f and m in held)
    if leaked:
        raise ValueError(
            f"held-out or excluded lines with a GeneEffect target: {leaked}"
        )


def target_scale(labelled: pd.DataFrame) -> tuple[float, float]:
    """The mean and the SD (``ddof=0``) of every finite GeneEffect value of
    ``labelled`` (lines x genes): one centre and one scale for every gene."""
    values = labelled.to_numpy(np.float64)
    values = values[np.isfinite(values)]
    return float(values.mean()), float(values.std())


def load_data(
    config: Mapping[str, Any], device: torch.device
) -> tuple[Data, Any, dict[str, Any]]:
    """The model's inputs on the SL split, the linear-model base they come from (for
    the definitions and GeneEffect) and the counts."""
    from src.data.depmap import read_depmap_matrix
    from src.data.extra_lines import load_bulk_lines
    from src.data.splits import load_geneeffect_split
    from src.experiments.linear_model.base import base_on
    from src.experiments.linear_model.config import load_linear_model_config
    from src.experiments.sl.benchmark_baselines import benchmark_rows
    from src.experiments.sl.conditional import bridged_rows
    from src.experiments.sl.gene_in_line import bulk_only_lines
    from src.linear_model.space import quantile_normalize

    split_path = Path(config["split"])
    split = load_geneeffect_split(split_path)
    share = config["space_measured_share"]
    base = base_on(
        load_linear_model_config(Path(config["linear_model"])),
        split,
        load_bulk_lines(split_path, split),
        [*split.val, *split.test] if share is None else list(split.supervised_train),
        other_split=True,
        space_share=1.0 if share is None else float(share),
    )
    genes = list(base.definitions.genes)
    labels = pd.read_parquet(config["labels"])
    bulk_sl = []
    if config["bulk_training_lines"]:
        bulk_sl = bulk_only_lines(
            split_path, split, set(labels.loc[labels["label"].notna(), "model_id"])
        )
    rows, dropped = benchmark_rows(labels, split, set(genes), bulk_sl)
    bulk_sl = [m for m in bulk_sl if m in set(rows["model_id"])]
    _, bridged, _ = bridged_rows(base)
    with_cells = set(bridged.index)
    aligned = config["alignment"] is not None
    # the lines with bulk RNA in the linear model's space
    native = set(base.bridge.bulk.index) if aligned else set()
    excluded = set(json.loads(split_path.read_text())["excluded"])
    fit, stop, left_out = stage_one_lines(
        split,
        excluded,
        [m for m in base.labelled if m not in with_cells],
        base.models["patient_id"],
        set(labels["model_id"]),
        set(base.gene_effect.index),
        with_cells,
    )
    cell_lines = [m for m in bridged.index
                  if m in {*fit, *stop, *rows["model_id"]}]  # fmt: skip
    bulk_lines = [m for m in fit if m not in with_cells]
    # A bulk-only SL line with GeneEffect can already have a fit row.
    extra_sl = sorted(set(bulk_sl).difference(bulk_lines))
    lines = [*cell_lines, *bulk_lines, *extra_sl]
    position = {m: i for i, m in enumerate(lines)}
    parts = [bridged.loc[cell_lines].copy(), base.bridge.bulk.loc[bulk_lines]]
    sl_train = set(rows.loc[rows["split"] == "train", "model_id"])
    paired = [m for m in fit if m in with_cells and m in native]
    paired_held = paired[HELD_PAIRED - 1 :: HELD_PAIRED]
    paired = [m for m in paired if m not in set(paired_held)]
    paired_check = [
        m for m in cell_lines if m in sl_train and m in native and m not in set(paired)
    ]
    bulk_stop = [
        m for m in bulk_sl
        if aligned and m in sl_train and m in base.gene_effect.index
    ]  # fmt: skip
    if aligned:
        if not paired:
            raise ValueError("alignment: no fit line has cells and bulk RNA")
        # a line with cells does not read this row (the routing): the row of one
        # with bulk RNA is that RNA, its bulk read
        both = [m for m in cell_lines if m in native]
        parts[0].loc[both] = base.bridge.bulk.loc[both, list(parts[0].columns)]
    if extra_sl:
        # the linear model's training side leaves some lineages out, so these lines'
        # bulk RNA is read here and normalised as the training side's
        bulk = read_depmap_matrix(Path(base.config["paths"]["bulk_expression"]))
        parts.append(
            quantile_normalize(bulk.loc[extra_sl, list(bridged.columns)], base.profile)
        )
    expression = pd.concat(parts)
    # with the alignment, the rows a line reads are bulk RNA: scaled on the fit
    # lines that have it
    scaled_on = [m for m in fit if m in native] if aligned else fit
    centre = expression.loc[scaled_on].mean(axis=0)
    scale = expression.loc[scaled_on].std(axis=0)
    expression = (expression - centre) / scale.where(scale > 0, 1.0)
    expression_genes = expression.shape[1]
    if aligned and config["alignment"]["components"] is not None:
        expression = principal_components(
            expression, scaled_on, int(config["alignment"]["components"])
        )
    labelled = base.gene_effect.reindex(
        index=dict.fromkeys([*fit, *stop, *bulk_stop]), columns=genes
    )
    m_g = labelled.loc[fit].mean(axis=0)
    target_centre, target_sd = target_scale(labelled.loc[fit])
    targets = torch.full((len(lines), len(genes)), torch.nan)
    targets[[position[m] for m in labelled.index]] = torch.tensor(
        ((labelled - target_centre) / target_sd).to_numpy(np.float32)
    )
    check_targets(targets, lines, {*split.val, *split.test, *excluded})
    cache = config["cell_embeddings"]
    cell_centre = None
    if config["encoder"] is not None:
        # the live encoder subtracts the centres that the frozen cache subtracts
        cell_centre = fit_centre(
            [np.load(Path(cache) / m / "embeddings.npy", mmap_mode="r")
             for m in cell_lines],
            cell_lines, set(fit),
        )  # fmt: skip
    cells, counts = read_cells(
        None if cache is None else Path(cache), cell_lines, set(fit), cell_centre
    )
    bulk_cache = config["bulk_cell_embeddings"]
    token_lines, both_inputs = cell_lines, 0
    if bulk_cache is not None:
        # the bulk-only lines' pseudo-cells, moved by the offset between the two
        # inputs on the fit lines that have both
        token_lines = lines
        centre, both_inputs = bulk_cell_centre(
            Path(bulk_cache), cell_lines, cells, counts, set(fit)
        )
        more, more_counts = read_cells(
            Path(bulk_cache), token_lines[len(cell_lines) :], set(fit), centre
        )
        cells, counts = (
            np.concatenate([cells, more]),
            np.concatenate([counts, more_counts]),
        )
    total = int(counts.sum())
    live_counts = live_centres = None
    if config["encoder"] is not None:
        real, root = len(cell_lines), Path(config["encoder"]["counts"])
        live_counts = [
            *read_counts(root / "real", cell_lines, counts[:real]),
            *read_counts(root / "bulk", token_lines[real:], counts[real:]),
        ]
        live_centres = np.concatenate(
            [np.tile(cell_centre, (real, 1)),
             np.tile(centre, (len(token_lines) - real, 1))]
        )  # fmt: skip
    subgroups, prior, tokens = config["cells"]["subgroups"], None, counts
    if subgroups is not None:
        cells, prior, tokens, sharp = subgroup_tokens(
            Path(cache), token_lines, cells, counts, int(subgroups["count"])
        )
    if config["cells"]["components"] is not None:
        # one subgroup: one row, the mean cell embedding, for each line with cells
        cells = principal_components(
            pd.DataFrame(cells.astype(np.float32), index=token_lines),
            [m for m in token_lines if m in set(fit)],
            int(config["cells"]["components"]),
        ).to_numpy(np.float32)
    # a line after the lines with cells has none
    offsets = np.concatenate(
        [[0], np.cumsum(tokens),
         [int(tokens.sum())] * (len(lines) - len(token_lines))]
    ).astype(np.int64)  # fmt: skip
    with_rows = set(rows["model_id"])
    feature_lines = [m for m in lines if m in with_rows]
    in_line = {}
    if config["line_term"] is not None:
        train = [m for m in feature_lines if m in sl_train]
        if config["line_term"]["own_expression"]:
            in_line["expression"] = own_expression(expression, feature_lines, genes)
        for name, path in config["line_term"]["gene_in_line"].items():
            in_line[name] = read_in_line(Path(path), feature_lines, genes, train)
    in_line_at = torch.full((len(lines),), -1)
    in_line_at[[position[m] for m in feature_lines]] = torch.arange(len(feature_lines))
    gene_context_inputs = {
        name: own_expression(expression, lines, genes) if spec["cache"] is None
        else read_in_line(Path(spec["cache"]), lines, genes, fit)
        for name, spec in config["model"]["gene_context_inputs"].items()
    }  # fmt: skip
    context_inputs = {
        name: read_context_input(Path(spec["table"]), lines, fit, spec["components"])
        for name, spec in config["model"]["context_inputs"].items()
    }
    spec, knowledge = config["model"]["knowledge_context"], None
    if spec is not None and spec["table"] is not None:
        knowledge = read_context_input(
            Path(spec["table"]), lines, fit, spec["components"]
        )
    gene_at = {g: i for i, g in enumerate(genes)}
    composites = sorted(
        g
        for g in rows.loc[rows.design.eq("anchor"), "gene_a"].unique()
        if ";" in g and set(g.split(";")) <= gene_at.keys()
    )
    anchors = tuple(tuple(gene_at[g] for g in a.split(";")) for a in composites)
    gene_at.update({a: len(genes) + i for i, a in enumerate(composites)})
    pairs = wide = None
    if config["model"]["pair_features"] is not None:
        wide = read_in_line(
            Path(config["model"]["pair_features"][WIDE]), feature_lines, genes,
            [m for m in feature_lines if m in sl_train],
        )  # fmt: skip
    if wide is not None or (
        config["line_term"] is not None and config["line_term"]["pair_in_line"]
    ):
        pairs = {
            name: torch.from_numpy(table).to(device)
            for name, table in pair_index([*genes, *composites], base.reference).items()
        }
    pair_channels: dict[str, np.ndarray] = {}
    channel_missing: set[int] = set()
    channel_counts: dict[str, dict[str, Any]] = {}
    pair_pos: np.ndarray | None = None
    if config["model"]["pair_channels"]:
        from src.experiments.sl.second_order import read_pair_channel

        feature_set = set(feature_lines)
        for name, spec in config["model"]["pair_channels"].items():
            values, row_positions, without = read_pair_channel(
                Path(spec["cache"]), feature_lines, rows, fit, split_path
            )
            if pair_pos is None:
                pair_pos = row_positions
            elif not np.array_equal(pair_pos, row_positions):
                raise ValueError(
                    f"model.pair_channels.{name}: row pair positions do not match"
                )
            pair_channels[name] = values
            without_here = [m for m in without if m in feature_set]
            channel_missing.update(position[m] for m in without_here)
            channel_counts[name] = {
                "width": int(values.shape[2]),
                "lines_without_value": without_here,
            }
    if anchors:

        def extend(values):
            extra = [values[:, list(group)].mean(1, keepdims=True) for group in anchors]
            return np.concatenate([values[:, :-1], *extra, values[:, -1:]], axis=1)

        for tables in (in_line, gene_context_inputs):
            for key, values in tables.items():
                tables[key] = extend(values)
        if wide is not None:
            wide = extend(wide)
    rows = rows.assign(
        line=rows["model_id"].map(position),
        a=[gene_at.get(g, -1) for g in rows["gene_a"]],
        b=rows["gene_b"].map(gene_at),
        **({} if pair_pos is None else {"pair": pair_pos}),
    )
    lookup = config["model"]["pair_lookup"]
    if lookup is not None and lookup["by_study"]:
        from src.experiments.sl.second_order import key_strata

        rows = rows.assign(
            stratum=key_strata(
                rows.assign(combinatorial=rows["design"] != "anchor"), base.reference
            )
        )
    data = Data(
        anchors=anchors,
        genes=genes,
        lines=lines,
        expression=torch.tensor(expression.to_numpy(np.float32), device=device),
        cells=torch.from_numpy(cells).to(device),
        offsets=torch.tensor(offsets),
        real=torch.arange(len(lines), device=device) < len(cell_lines),
        targets=targets.to(device),
        fit=torch.tensor([position[m] for m in fit], device=device),
        stop=torch.tensor([position[m] for m in stop], device=device),
        rows=rows,
        sources={
            name: (torch.from_numpy(v).to(device), torch.from_numpy(p).to(device))
            for name, (v, p) in read_sources(config["gene_sources"], genes).items()
        },
        m_g=m_g.to_numpy(np.float64),
        centre=target_centre,
        scale=target_sd,
        mean_token_dropout=float(config["cells"]["mean_token_dropout"]),
        prior=None if prior is None else torch.from_numpy(prior).to(device),
        in_line={n: torch.from_numpy(a).to(device) for n, a in in_line.items()},
        in_line_at=in_line_at.to(device),
        pair_index=pairs,
        pair_wide=None if wide is None else torch.from_numpy(wide).to(device),
        pair_channels={
            n: torch.from_numpy(a).to(device) for n, a in pair_channels.items()
        },
        channel_missing=frozenset(channel_missing),
        gene_context_inputs={
            n: torch.from_numpy(a).to(device) for n, a in gene_context_inputs.items()
        },
        context_inputs={
            n: torch.from_numpy(a).to(device) for n, a in context_inputs.items()
        },
        knowledge=None if knowledge is None else torch.from_numpy(knowledge).to(device),
        **(
            {
                "alignment": float(config["alignment"]["weight"]),
                "paired": torch.tensor([position[m] for m in paired], device=device),
                "paired_held": torch.tensor(
                    [position[m] for m in paired_held], device=device
                ),
                "paired_check": torch.tensor(
                    [position[m] for m in paired_check], device=device
                ),
                "bulk_stop": torch.tensor(
                    [position[m] for m in bulk_stop], device=device
                ),
            }
            if aligned
            else {}
        ),
    )
    sides = {"fit": fit} | {
        s: sorted(set(rows.loc[rows["split"] == s, "model_id"]))
        for s in ("train", "val", "test")
    }

    def with_input(present: np.ndarray) -> dict[str, int]:
        return {s: int(present[[position[m] for m in members]].sum())
                for s, members in sides.items()}  # fmt: skip

    counts_record = {
        "fit_lines": len(fit),
        "fit_lines_with_cells": sum(m in with_cells for m in fit),
        "stop_lines": len(stop),
        **left_out,
        "cells": total,
        "cell_width": int(cells.shape[1]),
        "lines_with_bulk_cells": len(token_lines) - len(cell_lines),
        "fit_lines_with_both_cell_inputs": both_inputs,
        # with the alignment: the fit lines and the SL training lines with cells
        # and bulk RNA, and the bulk-only SL training lines with GeneEffect
        "alignment_lines": {
            "fit": len(paired),
            "held": len(paired_held),
            "sl_train": len(paired_check),
            "bulk_stop": len(bulk_stop),
        }
        if aligned
        else None,
        # telemetry of the soft subgroups: the lines of each side at each number of
        # subgroups, and the mean over lines of a cell's largest responsibility
        "subgroups": None
        if prior is None
        else {
            s: {
                "lines_at_each_count": {
                    int(k): int(n)
                    for k, n in zip(
                        *np.unique(
                            [tokens[position[m]] for m in members if m in with_cells],
                            return_counts=True,
                        )
                    )
                },
                "largest_responsibility": float(
                    np.mean([sharp[position[m]] for m in members if m in with_cells])
                ),
            }
            for s, members in sides.items()
        },
        "genes": len(genes),
        "expression_genes": expression_genes,
        "expression_width": expression.shape[1],
        "gene_source_coverage": {n: int(p.sum()) for n, (_, p) in data.sources.items()},
        "rows": {s: int((rows["split"] == s).sum()) for s in ("train", "val", "test")}
        | dropped,
        "training_rows": int(
            training_rows(study_lists(rows) if "unified" in config else rows).sum()
        ),
        "bulk_training_lines": len(bulk_sl),
        "held_rows_seen_only_in_bulk_training_lines": seen_only_in(rows, bulk_sl),
        "in_line_coverage": {
            n: int(np.count_nonzero(a[:, :, -1])) for n, a in in_line.items()
        },
        # the lines of each side with the input (a gene-level context input: with one
        # gene or more)
        "lines_with_gene_context_input": {
            n: with_input(a[:, :, -1].any(axis=1))
            for n, a in gene_context_inputs.items()
        },
        "lines_with_context_input": {
            n: with_input(a[:, -1] > 0) for n, a in context_inputs.items()
        },
        "context_input_width": {n: a.shape[1] - 1 for n, a in context_inputs.items()},
        "lines_with_knowledge_context": None
        if knowledge is None
        else with_input(knowledge[:, -1] > 0),
        "knowledge_context_width": None
        if knowledge is None
        else knowledge.shape[1] - 1,
    }
    if channel_counts:
        counts_record["pair_channels"] = channel_counts
    if config["model"].get("representation") is not None:
        counts_record["geneeffect_mask"] = study_targets(
            data, labelled.loc[fit], target_form(config) == "kind_residual"
        )
    if live_counts is not None:
        if subgroups is not None and len(data.cells) != len(token_lines):
            raise ValueError("encoder: a line does not have one row of cells")
        data.live = LiveCells(
            counts=live_counts,
            names=list(token_lines),
            centres=torch.from_numpy(live_centres).to(device),
            cache=data.cells.clone(),
            each=subgroups is None,
        )
    return data, base, counts_record


def line_dependence(
    rows: pd.DataFrame, scores: np.ndarray, other: np.ndarray
) -> dict[str, dict[str, Any]]:
    """Does the score change with the line? For each side of ``rows``: the number of
    ``lines``; ``spearman``, the mean over the lines of the Spearman correlation of
    a line's ``scores`` with its scores on another line's input (``other``, the
    ``other_line`` control; 1 for a line whose two scores are equal); and
    ``equal_lines``, the lines whose two scores are equal: the model reads nothing
    of such a line."""
    out = {}
    for side, part in rows.assign(own=scores, other=other).groupby("split"):
        rho, equal = [], 0
        for _, line in part.groupby("model_id"):
            same = bool(np.allclose(line["own"], line["other"], rtol=0, atol=1e-5))
            equal += same
            rho.append(1.0 if same else line["own"].corr(line["other"], "spearman"))
        out[side] = {"lines": len(rho), "spearman": float(np.nanmean(rho)),
                     "equal_lines": equal}  # fmt: skip
    return out


def head_parts(model: GeneLineModel) -> dict[str, Any] | None:
    """The two weight vectors of the head in two parts or of a centred head (None
    for another head): for ``decoupled``, ``w_p`` (on the sum and the product of
    the reference input) and ``w_d`` (on the line part); for a centred head, ``w``
    (the first ``2 * WIDTH`` weights of ``head[0]``) and ``w + r`` (with ``r``,
    ``head[1].weight``, on the centred deviation). ``line_part_ratio``: the norm of
    the line-part weight over the norm of the pair weight (near 0: the score does
    not read the line part). ``cosine``: of the two (1 with a ratio of 1: one
    weight vector, the linear head). A centred head also gives ``residual_ratio``
    (``|r| / |w|``). With pair features, ``pair_features``: their weights. With pair
    channels, ``pair_channels``: each channel's weights."""
    if model.head_form not in ("decoupled", *CENTERED):
        return None
    second = model.head[1].weight.detach()[0]
    first = model.head[0].weight.detach()[0, : len(second)]
    if model.head_form in CENTERED:
        line = first + second
        return {
            "line_part_ratio": float(line.norm() / first.norm()),
            "cosine": float(F.cosine_similarity(line, first, dim=0)),
            "residual_ratio": float(second.norm() / first.norm()),
        }
    out = {
        "line_part_ratio": float(second.norm() / first.norm()),
        "cosine": float(F.cosine_similarity(second, first, dim=0)),
    }
    if model.pair_term is not None:
        out["pair_features"] = model.pair_term.weight.detach()[0].tolist()
    if model.pair_channel_terms:
        out["pair_channels"] = {
            name: term.weight.detach()[0].tolist()
            for name, term in model.pair_channel_terms.items()
        }
    return out


def controls_named(controls: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {f"{SCORER}_{name}": score for name, score in controls.items()}


def line_table(
    rows: pd.DataFrame, scores: np.ndarray, top_k: int
) -> list[dict[str, Any]]:
    """Average study metrics in each line and split."""
    frame = rows[[*STUDY_KEYS, "label"]].assign(scorer=SCORER, score=scores)
    table = line_records(list_records(frame, top_k))
    return table.drop(columns="scorer").to_dict("records")


def run(
    config: Mapping[str, Any],
    run_id: str,
    device: str,
    validation_only: bool = False,
    wandb: str | None = None,
    group: str | None = None,
    keep_states: bool = False,
    start: Path | None = None,
) -> Path:
    """One run. With ``validation_only`` (a run of a search) no test row is scored:
    the scores, controls and SL metrics are of the training and validation lines
    (``scored_rows``), the stage-one metrics of their lines, and ``metrics.json``
    holds ``validation_only`` and each validation line's metrics (``sl_lines``);
    ``score_test`` scores its ``best.pt`` on test later. The run's ``Tracker`` writes
    ``telemetry/`` (and with ``wandb``, a W&B run of that project in ``group``). With
    ``keep_states`` or the config's ``model.representation``, the run keeps its
    states (``train``). ``start``: the finished run whose kept state the run starts
    from (``start_state``)."""
    run_dir = Path(config["output_root"]) / config["task"] / run_id
    if (run_dir / "metrics.json").exists():
        raise FileExistsError(f"{run_dir} is finished; use a new --run-id")
    if validation_only and config["line_term"] is not None:
        raise ValueError("a validation-only run has no line term")
    source = None if start is None else start_state(start, config)
    run_dir.mkdir(parents=True, exist_ok=True)
    bind(run_dir, config)
    started = time.monotonic()
    torch.manual_seed(int(config["seed"]))
    data, base, counts = load_data(config, torch.device(device))
    log.info("inputs: %s", counts)
    model = build_model(config, data)
    means = data.gene_means
    if means is not None:
        np.savez(
            run_dir / "geneeffect_statistics.npz", genes=np.array(data.genes),
            mean=means.mean.cpu().numpy(), support=means.support.numpy(),
            mean_scale=means.mean_scale, residual_scale=means.residual_scale,
            full_scale=(data.centre, data.scale),
        )  # fmt: skip
    kept = keep_states or means is not None
    data.tracker = Tracker(run_dir, run_id, config, wandb, group)
    try:
        result = train(
            model, data, config, validation_only,
            run_dir / "states" if kept else None, source,
        )  # fmt: skip
    except BaseException:
        data.tracker.close(failed=True)
        raise
    torch.save({"weights": model.state_dict(), "config": jsonable(config)},
               run_dir / "best.pt")  # fmt: skip
    every = scored_rows(data, validation_only)
    rows, top_k = data.rows.iloc[every], int(config["top_k"])
    line_term = result["line_term"]
    measured = None if validation_only else list(base.gene_effect.index)
    write_scores(run_dir, rows[KEYS], {SCORER: result["scores"]})
    write_scores(run_dir, rows[KEYS], controls_named(result["controls"]))
    if validation_only:  # each validation row of each screen, for the search report
        val = (rows["split"] == "val").to_numpy()
        columns = [*LIST_KEYS, "gene_a", "gene_b", "label", "score"]
        rows.loc[val, columns].assign(logit=result["scores"][val]).to_parquet(
            run_dir / "scores" / "validation_rows.parquet", index=False
        )
    sl_line_term = line_record = None
    if line_term is not None:
        line_scores = {"line_term": line_term["scores"]} | {
            f"line_term_{k}": v for k, v in line_term.items()
            if k.startswith("other_line")
        }  # fmt: skip
        write_scores(run_dir, rows[KEYS], controls_named(line_scores))
        # the model on the mean input, with the line term, and the line term on
        # the first other line's input
        with_mean = {"mean_input": result["controls"]["mean_input"]} | {
            k: line_scores[k] for k in ("line_term", "line_term_other_line")
        }
        sl_line_term = {
            k: sl_metrics(rows, v, top_k, measured) for k, v in with_mean.items()
        }
        line_record = {k: line_term[k] for k in (f"val_{SELECT}", "history")}
    sides = {s: sorted(set(rows.loc[rows["split"] == s, "model_id"]))
             for s in ("train", "val", "test")}  # fmt: skip
    if validation_only:
        del sides["test"]
    labelled = [m for group in sides.values() for m in group
                if m in base.gene_effect.index]  # fmt: skip
    predicted = geneeffect_table(model, data, labelled, config)
    predicted.astype("float32").to_parquet(run_dir / "predictions.parquet")
    truth = compared(data, base.gene_effect)
    # a per-gene form of the knowledge context: the same reading without the token
    no_context = None
    if model.knowledge_form not in (None, "pair_attention"):
        no_context = stage_one_metrics(
            geneeffect_table(model, data, labelled, config, context=False),
            truth, base.definitions, sides,
        )  # fmt: skip
    # with the alignment: the two reads at the chosen model, and the stage-one numbers
    # of the SL training lines by the basal input they read
    telemetry, by_input = stage_one_telemetry(model, data, config), None
    if telemetry:
        some = (data.offsets[1:] > data.offsets[:-1]).tolist()
        cells = {m for m, has in zip(data.lines, some) if has}
        by_input = stage_one_metrics(
            predicted, truth, base.definitions,
            {"cells": [m for m in sides["train"] if m in cells],
             "bulk_only": [m for m in sides["train"] if m not in cells]},
        )  # fmt: skip
    metrics = {
        "run_id": run_id,
        "counts": counts,
        "sl": sl_metrics(rows, result["scores"], top_k, measured),
        "sl_line_term": sl_line_term,
        "line_term": line_record,
        "stage_one": stage_one_metrics(predicted, truth, base.definitions, sides),
        # the gene mean of the fit lines alone: the reference row of the report
        "stage_one_base": stage_one_metrics(
            predicted * 0 + data.m_g, truth, base.definitions, sides
        ),
        "stage_one_no_context": no_context,
        "line_dependence": line_dependence(
            rows, result["scores"], result["controls"]["other_line"]
        ),
        "stage_one_by_input": by_input,
        "alignment": telemetry["alignment"] if telemetry else None,
        "stage_one_history": result["stage_one"],
        "knowledge_history": result["knowledge_history"],
        "basal_history": result["basal_history"],
        # the score with the line's input replaced: the fit lines' mean input, and
        # another line's input
        "sl_controls": {
            name: sl_metrics(rows, result["controls"][name], top_k, measured)
            for name in ("mean_input", "other_line")
        },
        "phases": result["phases"],
        "chosen_phase": result["chosen"],
        "head_parts": head_parts(model),
        # with ``encoder``: the cosine of the SL lines' rows with the frozen cache,
        # for the pretrained encoder (the check) and for the chosen one
        "encoder": result["encoder"],
        "validation_only": validation_only,
        "sl_lines": [
            r for r in line_table(rows, result["scores"], top_k) if r["split"] == "val"
        ],
        "score_values": result["score_values"],
        "resources": resources(started, device),
        "provenance": provenance(config) | {"start": start and str(start)},
        "stage_one_digest": result["stage_one_digest"],
        "parameters": parameter_counts(model),
    }
    metrics["provenance"]["best_pt_sha256"] = hashlib.sha256(
        (run_dir / "best.pt").read_bytes()
    ).hexdigest()
    write_json(run_dir / "metrics.json", jsonable(metrics))
    val = metrics["sl"]["val"]
    data.tracker.summary({
        "stage_one_digest": result["stage_one_digest"],
        "chosen_phase": result["chosen"],
        **{f"val_{m}": val[m] for m in METRICS},
        "val_four_metric_mean": float(np.mean([val[m] for m in METRICS])),
        "seconds": metrics["resources"]["seconds"],
    })  # fmt: skip
    data.tracker.close()
    if not validation_only:  # the report's tables read the test side
        write_text(run_dir / "results.md", results_markdown(metrics))
    return run_dir


def parameter_counts(model: GeneLineModel) -> dict[str, int]:
    """The number of weights of the model's parts: the GeneEffect readout and the
    fusion (both in ``backbone``), the backbone, the pair head and what trains of
    the encoder."""

    def count(parameters: Any) -> int:
        return sum(p.numel() for p in parameters)

    return {
        "geneeffect_readout": count(model.geneeffect_head.parameters()),
        "fusion": count(model.fusion.parameters()),
        "backbone": count(model.backbone()),
        "pair_head": count(model.head_parameters()),
        "encoder_trained": 0 if model.encoder is None else count(model.encoder.trained),
    }


def resources(started: float, device: str) -> dict[str, Any]:
    """The run's seconds and its peak GPU memory (GiB; None on another device)."""
    peak = None
    if torch.device(device).type == "cuda":
        peak = torch.cuda.max_memory_allocated() / 2**30
    return {"seconds": time.monotonic() - started, "peak_memory_gib": peak}


def provenance(config: Mapping[str, Any]) -> dict[str, Any]:
    """The code revision and the split file's digest of a run: ``score_test``
    restores a checkpoint only with the split membership it was trained on."""
    split = Path(config["split"]).read_bytes()
    return {
        "git_revision": git_revision(),
        "split_sha256": hashlib.sha256(split).hexdigest(),
    }


def score_test(config: Mapping[str, Any], run_id: str, device: str) -> Path:
    """The test scoring of a finished validation-only run (``run``) from its
    ``best.pt``, with no training: the run's model and encoder are restored, every
    row of the encoder's lines is written again from the restored encoder (as at the
    end of ``train``), and every row is scored. The validation metrics must equal the
    run's ``metrics.json`` within ``REPRODUCED``, or the scoring stops. Writes
    ``test/scores/embedding.parquet`` and ``test_metrics.json``: the SL metrics of
    every side (with ``test_without_geneeffect``), each line's metrics
    (``sl_lines``), the stage-one metrics of every side and the validation
    difference (``reproduced``)."""
    run_dir = Path(config["output_root"]) / config["task"] / run_id
    out = run_dir / "test_metrics.json"
    if out.exists():
        raise FileExistsError(f"{out} exists: a run is scored on test once")
    stored = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    if stored["validation_only"] is not True:
        raise ValueError(f"{run_dir} is not a validation-only run")
    checkpoint = torch.load(run_dir / "best.pt", map_location=device)
    if checkpoint["config"] != jsonable(config):
        raise ValueError(f"{run_dir}/best.pt was trained with another config")
    now = provenance(config)
    if now["split_sha256"] != stored["provenance"]["split_sha256"]:
        raise ValueError(f"{config['split']} changed after {run_dir} was trained")
    torch.manual_seed(int(config["seed"]))
    data, base, counts = load_data(config, torch.device(device))
    model = build_model(config, data)
    model.load_state_dict(checkpoint["weights"])
    if data.live is not None:
        data.live.refresh(model.encoder, data, range(len(data.live.counts)))
    pairs = pair_rows(data, config)
    rows, top_k = data.rows, int(config["top_k"])
    measured = list(base.gene_effect.index)
    # validation is scored and checked first: a failed restoration scores no test row
    val = np.flatnonzero((rows["split"] == "val").to_numpy())
    again = sl_metrics(
        rows.iloc[val], pair_scores(model, data, pairs, val, config), top_k
    )
    reproduced = {m: again["val"][m] - stored["sl"]["val"][m] for m in METRICS}
    if max(abs(v) for v in reproduced.values()) > REPRODUCED:
        raise ValueError(
            f"{run_dir}: the restored checkpoint does not give the run's validation "
            f"metrics (differences {reproduced})"
        )
    scores = pair_scores(model, data, pairs, np.arange(len(rows)), config)
    sl = sl_metrics(rows, scores, top_k, measured)
    sides = {s: sorted(set(rows.loc[rows["split"] == s, "model_id"]))
             for s in ("train", "val", "test")}  # fmt: skip
    labelled = [m for group in sides.values() for m in group
                if m in base.gene_effect.index]  # fmt: skip
    predicted = geneeffect_table(model, data, labelled, config)
    write_scores(run_dir / "test", rows[KEYS], {SCORER: scores})
    metrics = {
        "run_id": run_id,
        "counts": counts,
        "sl": sl,
        "sl_lines": line_table(rows, scores, top_k),
        "stage_one": stage_one_metrics(
            predicted, compared(data, base.gene_effect), base.definitions, sides
        ),
        "reproduced": reproduced,
        "test_without_geneeffect": [m for m in sides["test"] if m not in measured],
        "provenance": now,
    }
    write_json(out, jsonable(metrics))
    return run_dir


def results_markdown(metrics: Mapping[str, Any]) -> str:
    """Table 1, SL on the benchmark; Table 2, the line term; Table 3, the stage-one
    numbers; Table 4, the phases of stage two and the line term; Table 5, the epochs
    of stage one; Table 6, with a knowledge context that trains after the backbone,
    the epochs of the second part of stage one; Tables 7 and 8, with the config's
    ``alignment``, the two reads of a line with cells and bulk RNA."""
    sl, one, counts = metrics["sl"], metrics["stage_one"], metrics["counts"]
    base = metrics["stage_one_base"]
    line_sl, line_term = metrics["sl_line_term"], metrics["line_term"]
    names = {"auprc_corrected": "Normalized AUPRC", "auroc": "AUROC",
             "recall_top10": "Recall @ top 10%",
             "ndcg_top10": "NDCG @ top 10%"}  # fmt: skip
    keys = [("line_spearman", "per-line residual Spearman"),
            ("selective_spearman", "per-gene residual Spearman"),
            ("within_gene_r2", "residual skill score"),
            ("absolute_pearson", "whole-line Pearson")]  # fmt: skip

    second = "test_without_geneeffect"
    sides = ("train", "val", "test", second)

    def cell(value: Any) -> str:
        return "—" if value is None else f"{value:.4f}"

    def epochs(history: Sequence[Mapping[str, Any]], key: str, best) -> str:
        chosen = best(history, key=lambda r: r[key])
        return f"{chosen['epoch']} / {history[-1]['epoch']}"

    def bold(value: float, best: float) -> str:
        return f"**{value:.4f}**" if value == best else f"{value:.4f}"

    side_names = {"val": "validation", "test": "test",
                  second: "test without GeneEffect"}  # fmt: skip
    line_table = ["**Table 2.** No line term in this config.", ""]
    if line_sl is not None:
        models = (("Gene-knowledge, cell-set model", sl),
                  ("The model on the mean input", line_sl["mean_input"]),
                  ("The model with the line term", line_sl["line_term"]),
                  ("The model and the line term on another line's input",
                   line_sl["line_term_other_line"]))  # fmt: skip
        columns = [(m, s) for m in names for s in ("val", "test", second)]
        best = {c: max(table[c[1]][c[0]] for _, table in models) for c in columns}
        line_table = [
            "**Table 2.** The line term on the multi-study SL benchmark, mean over "
            "lines. The score with the line term is the model's score in the line "
            "plus the line term's deviation from its mean over the SL training lines "
            "with training rows. The last row reads the model and the line term with "
            "another line's tokens and gene-in-line features (no refit). The model on "
            "the mean input is the context-ablated reference. Higher is better; the "
            "best of each "
            "column is in bold. Validation selected the epoch; test was scored once.",
            "",
            "| Model |" + "".join(
                f" {names[m]}, {side_names[s]} |" for m, s in columns
            ),
            "| --- |" + " ---: |" * len(columns),
            *(f"| {name} | " + " | ".join(bold(table[s][m], best[(m, s)])
                                          for m, s in columns) + " |"
              for name, table in models),
            "",
        ]  # fmt: skip
    chosen = metrics["phases"][metrics["chosen_phase"]]
    lines = [
        f"# Gene-knowledge, cell-set model: {metrics['run_id']}",
        "",
        "**Table 1.** The model on the multi-study SL benchmark, mean over lines "
        f"({sl['val']['lines']} validation, {sl['test']['lines']} test, "
        f"{sl[second]['lines']} of them without measured GeneEffect; training lines "
        "in sample). Higher is better. Validation selected the epoch and the phase; "
        "test was scored once.",
        "",
        "| Metric | Training | Validation | Test | Test, lines without GeneEffect |",
        "| --- | ---: | ---: | ---: | ---: |",
        *(f"| {name} | " + " | ".join(cell(sl[s].get(m)) for s in sides) + " |"
          for m, name in names.items()),
        "",
        *line_table,
        "**Table 3.** Stage-one numbers on the SL lines with GeneEffect ("
        + " / ".join(str(one[s]["lines"]) for s in ("val", "test"))
        + " lines, validation / test; out of sample for stage one), as every "
        "stage-one reader is scored: the predicted GeneEffect as a residual over the "
        "training gene mean. The second row is the fit lines' gene mean alone. Higher "
        "is better. They decide nothing.",
        "",
        "| Model |" + "".join(f" {name}, {s} |" for _, name in keys
                              for s in ("validation", "test")),
        "| --- |" + " ---: |" * (2 * len(keys)),
        *(f"| {name} | " + " | ".join(cell(table[s].get(k)) for k, _ in keys
                                      for s in ("val", "test")) + " |"
          for name, table in (
              ("Gene-knowledge, cell-set model", one),
              *([] if metrics["stage_one_no_context"] is None else
                [("The model without its context token",
                  metrics["stage_one_no_context"])]),
              ("Gene mean of the fit lines", base))),
        "",
        "**Table 4.** Stage two: validation normalized AUPRC of each phase at its "
        "best epoch. The chosen phase (bold) has the highest. The line term, when the "
        "config has one, trains last on the chosen phase.",
        "",
        "| Phase | GeneEffect loss weight | Best epoch / epochs run | Validation |",
        "| --- | ---: | ---: | ---: |",
        *(f"| {phase['phase']} | "
          + ("—" if phase["geneeffect_weight"] is None
             else f"{phase['geneeffect_weight']:g}")
          + f" | {epochs(phase['history'], f'val_{SELECT}', max)} | "
          + (f"**{phase[f'val_{SELECT}']:.4f}**" if phase is chosen
             else f"{phase[f'val_{SELECT}']:.4f}") + " |"
          for phase in metrics["phases"]),
        *([] if line_term is None else
          [f"| line term | — | {epochs(line_term['history'], f'val_{SELECT}', max)}"
           f" | {line_term[f'val_{SELECT}']:.4f} |"]),
        "",
        "**Table 5.** Stage one: the GeneEffect loss on the early-stop lines (out of "
        "sample, without an SL label; lower is better). Epoch 0 is the untrained "
        "model, which predicts one value for every gene.",
        "",
        "| Epoch | Training loss | Loss on the SL training lines |",
        "| ---: | ---: | ---: |",
        *(f"| {r['epoch']} | {cell(r['train_loss'])} | {r['stop_loss']:.4f} |"
          for r in metrics["stage_one_history"]),
        "",
        *([] if metrics["basal_history"] is None else [
            "**Stage one, the basal read alone:** every other weight is frozen; the "
            "same loss (lower is better). Epoch 0 is the model of Table 5's best "
            "epoch.",
            "",
            "| Epoch | Training loss | Loss on the SL training lines |",
            "| ---: | ---: | ---: |",
            *(f"| {r['epoch']} | {cell(r['train_loss'])} | {r['stop_loss']:.4f} |"
              for r in metrics["basal_history"]),
            "",
        ]),
        *([] if metrics["knowledge_history"] is None else [
            "**Table 6.** Stage one, second part: the context token map and the "
            "knowledge form train alone on the frozen backbone; the same loss "
            "(lower is better). Epoch 0 is the model of Table 5's best epoch.",
            "",
            "| Epoch | Training loss | Loss on the SL training lines |",
            "| ---: | ---: | ---: |",
            *(f"| {r['epoch']} | {cell(r['train_loss'])} | {r['stop_loss']:.4f} |"
              for r in metrics["knowledge_history"]),
            "",
        ]),
        *alignment_tables(metrics),
        "Does the score change with the line? The Spearman correlation of a line's "
        "score with its score on another line's input, mean over lines (1: the "
        "score does not read the line), and the lines whose two scores are equal: "
        + "; ".join(
            f"{side_names[s]} {metrics['line_dependence'][s]['spearman']:.4f}, "
            f"{metrics['line_dependence'][s]['equal_lines']} of "
            f"{metrics['line_dependence'][s]['lines']} lines"
            for s in ("val", "test")
        )
        + ".",
        "",
        *([] if metrics["encoder"] is None else [
            "The cell encoder trains in the whole-model phase of stage two. Cosine "
            "of an SL line's row with its row of the frozen cache, the least / the "
            "median over the lines: the pretrained encoder "
            + " / ".join(f"{metrics['encoder']['pretrained'][k]:.4f}"
                         for k in ("least_cosine", "median_cosine"))
            + ", the chosen encoder "
            + " / ".join(f"{metrics['encoder']['chosen'][k]:.4f}"
                         for k in ("least_cosine", "median_cosine"))
            + ".",
            "",
        ]),
        f"Stage-one fit lines: {counts['fit_lines']:,} "
        f"({counts['fit_lines_with_cells']:,} with cells; "
        f"{counts['sl_training_lines_in_fit']} SL training lines). Early-stop "
        f"lines (without an SL label): {counts['stop_lines']} of "
        f"{counts['stop_patients']} patients. Cells: {counts['cells']:,}. Genes: "
        f"{counts['genes']:,}; with each source: "
        + ", ".join(f"{n} {c:,}" for n, c in counts["gene_source_coverage"].items())
        + f". Stage-two training rows: {counts['training_rows']:,}; bulk-RNA "
        f"training lines: {counts['bulk_training_lines']}; held-out rows (validation "
        "/ test) of a pair with a training row in those lines only: "
        + " / ".join(
            f"{counts['held_rows_seen_only_in_bulk_training_lines'][s]:,}"
            for s in ("val", "test")
        )
        + ".",
        "",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def alignment_tables(metrics: Mapping[str, Any]) -> list[str]:
    """Tables 7 and 8 of ``results_markdown``; nothing without the alignment."""
    if metrics["alignment"] is None:
        return []
    keys = ("own", "other", "nearest", "z", "cosine", "cells_constant",
            "bulk_constant")  # fmt: skip
    sets = (("fit", "Fit lines in the loss"),
            ("held", "Fit lines held out of the loss"),
            ("sl_train", "SL training lines (never in the loss)"))  # fmt: skip

    def cell(value: Any) -> str:
        return "—" if value is None else f"{value:.4f}"

    def read(record: Mapping[str, Any] | None, key: str) -> str:
        return cell(None if record is None else record[key])

    by_input = metrics["stage_one_by_input"]
    return [
        "**Table 7.** The two reads of a line with cells and bulk RNA at the chosen "
        "model. `D` is the part of `V` that the line gives. With the mean over the "
        "lines removed: the cosine of the two `D` of one line, of two different "
        "lines, and the share of lines whose own bulk read is the nearest; the "
        "correlation of the two reads' `z`. Then the cosine of the two `D` as they "
        "are, and the share of lines whose `D` is the same as the median line's in "
        "the read of the cells and in the bulk read (0 is right: above it, the "
        "fusion gives those lines nothing of their own). Higher is better for the "
        "first, third and fourth columns. They decide nothing.",
        "",
        "| Lines | Count | Cosine, own line | Cosine, another line | Own line is "
        "nearest | Correlation of `z` | Cosine, mean kept | Lines without a line "
        "part, cells | Lines without a line part, bulk |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *(f"| {name} | "
          + ("—" if metrics["alignment"][k] is None
             else str(metrics["alignment"][k]["lines"]))
          + " | " + " | ".join(read(metrics["alignment"][k], key) for key in keys)
          + " |" for k, name in sets),
        "",
        "Per-line residual Spearman of stage one on the SL training lines with "
        f"GeneEffect: {cell(by_input['cells'].get('line_spearman'))} on the "
        f"{by_input['cells']['lines']} with cells, "
        f"{cell(by_input['bulk_only'].get('line_spearman'))} on the "
        f"{by_input['bulk_only']['lines']} bulk-only.",
        "",
        "**Table 8.** Stage one by epoch: the GeneEffect loss on the bulk-only SL "
        "training lines (lower is better; the early stop does not read it) and the "
        "cosines of Table 7, own line / another line.",
        "",
        "| Epoch | Loss, bulk-only SL training lines | Fit lines in the loss | Fit "
        "lines held out | SL training lines |",
        "| ---: | ---: | ---: | ---: | ---: |",
        *(f"| {r['epoch']} | {cell(r['bulk_stop_loss'])} | "
          + " | ".join(f"{read(r['alignment'][k], 'own')} / "
                       f"{read(r['alignment'][k], 'other')}" for k, _ in sets)
          + " |" for r in metrics["stage_one_history"]),
        "",
    ]  # fmt: skip


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="replace the config's seed: a training is the same again under one seed, "
        "so the spread between trainings needs a second seed",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--validation-only", action="store_true",
        help="score no test row (a run of a search); --score-test scores it later",
    )  # fmt: skip
    mode.add_argument(
        "--score-test", action="store_true",
        help="score the finished validation-only run's best.pt on test, no training",
    )  # fmt: skip
    parser.add_argument(
        "--wandb", metavar="PROJECT",
        help="also log the run to this W&B project (WANDB_MODE=offline: no network)",
    )  # fmt: skip
    parser.add_argument("--wandb-group", help="the W&B group of the run")
    parser.add_argument(
        "--keep-states", action="store_true",
        help="keep the model as built, after stage one and the best whole-model state",
    )  # fmt: skip
    parser.add_argument(
        "--start", type=Path, metavar="RUN_DIR",
        help="start from the kept state of this finished run (states/frozen.pt, or "
        "without it states/stage_one.pt): the parts before it do not train",
    )  # fmt: skip
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.score_test:
        out = score_test(config, args.run_id, args.device)
    else:
        out = run(
            config, args.run_id, args.device, args.validation_only, args.wandb,
            args.wandb_group, args.keep_states, args.start,
        )  # fmt: skip
    print(f"gene-knowledge, cell-set model: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
