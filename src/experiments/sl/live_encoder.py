"""The cells of each line as a Stack-Large that trains gives them (SL protocol §21;
``src/model/stack_encoder.py``): what the gene-knowledge, cell-set model reads in
place of a row of the frozen cache when ``encoder`` is set in its config
(``src/experiments/sl/embedding.py``).

``Data.cells`` holds one row for each line, its mean cell embedding less a centre.
In a training step of the whole-model phase of stage two each line's row is
``rows``: one set of 256 of its cells from the raw counts, through the encoder, with
gradient. Before a scoring ``refresh`` writes the rows of ``Data.cells`` again from
the encoder's present weights: every cell of the line, in the sets of the frozen
cache. With ``LiveCells.each`` (the model reads the cells as tokens)
``Data.cells`` holds one row for each cell, less the line's centre: a training step
reads the set's cells (``cells``) and ``refresh`` writes every cell's row.

The encoder runs over every visible GPU: the sets of a call do not read each other,
so they are split between the GPUs and the gradient returns to the one copy of the
weights on the first.

The counts of every line are on the encoder's device as one sparse table
(``LiveCells.dense``): a dense set made on one CPU thread and copied to the GPU was
two thirds of a training step (0.63 s of 0.95 s for 36 lines, H20, 2026-12-11).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import sparse
from torch import Tensor, nn
from torch.nn import functional as F

from src.data.ladder_cells import line_rng
from src.model.stack_encoder import SET_SIZE, first_copies, line_sets

#: The sets of one pass of ``refresh`` on each GPU (the frozen cache's batch).
SETS_PER_PASS = 16


def embed(encoder: nn.Module, x: Tensor) -> Tensor:
    """The encoder's output for the counts ``x`` (sets, 256, genes), on its device."""
    gpus = torch.cuda.device_count() if x.is_cuda else 0
    if gpus > 1 and len(x) > 1:
        return nn.parallel.data_parallel(encoder, x, list(range(gpus)))
    return encoder(x)


@dataclass
class LiveCells:
    """``counts``: the raw counts of each line that reads cells (cells x the encoder's
    genes), in the order of ``Data.lines``; ``names``: their ModelIDs; ``centres``
    (lines, width): what the frozen cache subtracts from a line's mean cell
    (``read_cells``; for a bulk-only line, ``bulk_cell_centre``); ``cache``: the rows of
    ``Data.cells`` from the frozen cache. ``active``: the training steps read
    ``rows`` (the whole-model phase of stage two). ``each``: ``Data.cells`` holds a
    row for each cell, not one for each line."""

    counts: list[Any]
    names: list[str]
    centres: Tensor
    cache: Tensor
    active: bool = False
    each: bool = False

    def __post_init__(self) -> None:
        """The counts as one CSR table on the device of ``centres``: ``first``, the
        first cell row of each line; ``pointers``, ``columns`` and ``values``."""
        device = self.centres.device
        cells = np.cumsum([0, *(x.shape[0] for x in self.counts)])
        self.first = torch.from_numpy(cells)
        ends = np.cumsum([x.nnz for x in self.counts])
        pointers = [np.zeros(1, np.int64)] + [
            x.indptr[1:].astype(np.int64) + start
            for x, start in zip(self.counts, [0, *ends[:-1]])
        ]
        self.pointers = torch.from_numpy(np.concatenate(pointers)).to(device)
        self.columns = torch.from_numpy(
            np.concatenate([x.indices for x in self.counts])
        ).to(device)
        self.values = torch.from_numpy(
            np.concatenate([x.data for x in self.counts]).astype(np.float32, copy=False)
        ).to(device)
        self.genes = self.counts[0].shape[1]

    def dense(self, rows: Tensor) -> Tensor:
        """The counts of the cell rows ``rows`` (rows, genes) on the device, as
        ``toarray`` gives them."""
        rows = rows.to(self.pointers.device)
        start = self.pointers[rows]
        count = self.pointers[rows + 1] - start
        cell = torch.repeat_interleave(
            torch.arange(len(rows), device=rows.device), count
        )
        # the place of a value in the table: the start of its row and its rank in it
        rank = (
            torch.arange(len(cell), device=rows.device)
            - (count.cumsum(0) - count)[cell]
        )
        at = start[cell] + rank
        out = torch.zeros(len(rows), self.genes, device=rows.device)
        return out.index_put_(
            (cell, self.columns[at].long()), self.values[at], accumulate=True
        )

    def sets(
        self, encoder: nn.Module, lines: Tensor, generator: torch.Generator | None
    ) -> tuple[Tensor, list[int]]:
        """One set of each line of ``lines`` through the encoder (lines, 256, width),
        with gradient: 256 of its cells drawn without replacement (a smaller line:
        its cells, then draws with replacement from them); and the number of
        different cells of each set, which are its first."""
        sets, different = [], []
        for line in lines.tolist():
            n = self.counts[line].shape[0]
            if n >= SET_SIZE:
                ids = torch.randperm(n, generator=generator)[:SET_SIZE]
            else:
                fill = torch.randint(n, (SET_SIZE - n,), generator=generator)
                ids = torch.cat([torch.arange(n), fill])
            sets.append(self.first[line] + ids)
            different.append(min(n, SET_SIZE))
        out = embed(encoder, self.dense(torch.cat(sets)).view(len(sets), SET_SIZE, -1))
        return out, different

    def rows(
        self, encoder: nn.Module, lines: Tensor, generator: torch.Generator | None
    ) -> Tensor:
        """The row of each line of ``lines`` (lines, width), with gradient: the mean
        over the different cells of its set (``sets``), less the line's centre."""
        out, different = self.sets(encoder, lines, generator)
        means = torch.stack([row[:k].mean(dim=0) for row, k in zip(out, different)])
        return means - self.centres[lines.to(self.centres.device)]

    def cells(
        self, encoder: nn.Module, lines: Tensor, generator: torch.Generator | None
    ) -> tuple[Tensor, Tensor]:
        """The cells of the set of each line of ``lines`` (lines, 256, width), with
        gradient, each less the line's centre, and the mask of the different cells."""
        out, different = self.sets(encoder, lines, generator)
        count = torch.tensor(different, device=out.device)
        mask = torch.arange(SET_SIZE, device=out.device) < count[:, None]
        return out - self.centres[lines.to(self.centres.device)][:, None], mask

    @torch.no_grad()
    def refresh(self, encoder: nn.Module, data: Any, lines: Sequence[int]) -> None:
        """Writes the row of ``Data.cells`` of each line of ``lines`` again from the
        encoder's present weights, as the frozen cache computes it: every cell of the
        line in the sets of ``line_sets``, the first copy of a cell, the mean over the
        cells, less the line's centre; with ``each``, the row of every cell."""
        gpus = max(1, torch.cuda.device_count() if data.cells.is_cuda else 1)
        for line in lines:
            n = self.counts[line].shape[0]
            sets = line_sets(n, line_rng(self.names[line], 0, "stack_set_fill"))
            rows = []
            for first in range(0, len(sets), SETS_PER_PASS * gpus):
                ids = sets[first : first + SETS_PER_PASS * gpus]
                dense = self.dense(self.first[line] + torch.from_numpy(ids.ravel()))
                out = embed(encoder, dense.view(len(ids), SET_SIZE, -1))
                rows.append(out.reshape(-1, out.shape[-1]).cpu().numpy())
            cells = first_copies(np.concatenate(rows), sets.ravel(), n)
            if not self.each:
                cells = cells.mean(axis=0, keepdims=True)
            row = torch.from_numpy(cells).to(self.centres.device) - self.centres[line]
            first = int(data.offsets[line])
            data.cells[first : first + len(row)] = row.to(data.cells.dtype)

    def cache_cosine(self, data: Any, lines: Sequence[int]) -> np.ndarray:
        """The cosine of each line's row of ``Data.cells`` with its row of the frozen
        cache; with ``each``, of the means of its cells' rows."""

        def mean(cells: Tensor, line: int) -> Tensor:
            # offsets are float64 when every line has cells (np.concatenate with [])
            rows = cells[int(data.offsets[line]) : int(data.offsets[line + 1])]
            return rows.float().mean(dim=0)

        return np.array([
            float(F.cosine_similarity(mean(data.cells, m), mean(self.cache, m), dim=0))
            for m in lines
        ])  # fmt: skip


def read_counts(root: Path, lines: Sequence[str], cells: np.ndarray) -> list[Any]:
    """The counts cache of ``lines`` (``<root>/<ModelID>/counts.npz``, written by
    ``hpc/stack/embed_lines.py --counts``); each must hold the ``cells`` of the line
    in the embedding cache."""
    missing = [m for m in lines if not (Path(root) / m / "counts.npz").is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} lines have no counts in {root}: {missing[:10]}"
        )
    out = []
    for model_id, n in zip(lines, cells.tolist()):
        x = sparse.load_npz(Path(root) / model_id / "counts.npz").tocsr()
        if x.shape[0] != n:
            raise ValueError(
                f"{model_id}: {x.shape[0]} cells of counts, the embedding cache {n}"
            )
        out.append(x)
    return out
