import gzip

import numpy as np
import pandas as pd
import pytest
from scipy import io, sparse

from src.data.builders.gi_sources.comb_perturbseq import (
    FILES,
    K562,
    N_COMPONENTS,
    read_comb_perturbseq,
)

N_SINGLES = N_COMPONENTS + 2  # the PCA needs more fit profiles than components
GENES = [f"G{i:02d}" for i in range(N_SINGLES)]
ALIAS = {"OLD05": "G05"}


def _counts(shifts: dict[int, tuple[int, int]]) -> np.ndarray:
    """One cell: 5 UMI on each of two readouts per perturbation gene; a shift of
    perturbation ``i`` moves UMI between its two readouts (the library stays 5 F)."""
    row = np.full(2 * N_SINGLES, 5)
    for i, (a, b) in shifts.items():
        row[2 * i], row[2 * i + 1] = a, b
    return row


def _write_world(root, cells):
    """``cells``: (guide_identity, good_coverage, number_of_cells, counts) rows, in
    the GEO file layout (genes x cells matrix; identities in another order)."""
    counts = np.stack([c[3] for c in cells])
    barcodes = [f"BC{i:04d}-1" for i in range(len(cells))]
    with gzip.open(root / FILES["matrix"], "wb") as handle:
        io.mmwrite(handle, sparse.coo_matrix(counts.T))
    pd.DataFrame(
        {"id": [f"ENSG{i:05d}" for i in range(counts.shape[1])], "name": "R"}
    ).to_csv(root / FILES["genes"], sep="\t", header=False, index=False)
    pd.Series(barcodes).to_csv(
        root / FILES["barcodes"], sep="\t", header=False, index=False
    )
    identities = pd.DataFrame(
        {
            "cell_barcode": barcodes,
            "guide_identity": [c[0] for c in cells],
            "read_count": 100,
            "UMI_count": 50,
            "coverage": 2.0,
            "gemgroup": 1,
            "good_coverage": [c[1] for c in cells],
            "number_of_cells": [c[2] for c in cells],
        }
    )
    identities.iloc[::-1].to_csv(root / FILES["identities"], index=False)


def _guide(a: str, b: str) -> str:
    return f"{a}_{b}__{a}_{b}"


SHIFT = (1, 9)


@pytest.fixture
def world(tmp_path):
    cells = []
    for _ in range(3):
        cells.append((_guide("NegCtrl0", "NegCtrl0"), True, 1, _counts({})))
        cells.append((_guide("NegCtrl10", "NegCtrl0"), True, 1, _counts({})))
    # not a control (the authors drop it), a multiplet and a low-coverage cell
    cells.append((_guide("NegCtrl1", "NegCtrl0"), True, 1, _counts({7: (0, 10)})))
    cells.append((_guide("NegCtrl0", "NegCtrl0"), True, 2, _counts({8: (0, 10)})))
    cells.append((_guide("NegCtrl0", "NegCtrl0"), False, 1, _counts({9: (0, 10)})))
    for i, gene in enumerate(GENES[:-1]):  # the last gene has no single
        name = "OLD05" if gene == "G05" else gene
        for order in ((name, "NegCtrl0"), ("NegCtrl0", name)):
            cells.append((_guide(*order), True, 1, _counts({i: SHIFT})))
    # additive doubles, one in both orientations; one non-additive double
    for a, b in ((1, 3), (3, 1), (2, 5), (10, 20)):
        cells.append(
            (_guide(GENES[a], GENES[b]), True, 1, _counts({a: SHIFT, b: SHIFT}))
        )
    cells.append((_guide("G00", "G04"), True, 1, _counts({0: (0, 10)})))
    # a double without its second single, and an unmapped gene
    cells.append((_guide("G00", GENES[-1]), True, 1, _counts({0: SHIFT})))
    cells.append((_guide("G00", "GX"), True, 1, _counts({0: SHIFT})))
    _write_world(tmp_path, cells)
    return tmp_path


def _read(root, model_id=K562):
    return read_comb_perturbseq(root, lambda s: ALIAS.get(s, s), GENES, model_id)


def test_residual_is_zero_for_additive_pairs(world):
    keys, residuals = _read(world)
    assert list(keys.columns) == ["gene_a", "gene_b"]
    assert residuals.shape == (len(keys), N_COMPONENTS)
    assert residuals.dtype == np.float32
    pairs = list(zip(keys["gene_a"], keys["gene_b"]))
    assert pairs == [("G00", "G04"), ("G01", "G03"), ("G02", "G05"), ("G10", "G20")]
    by_pair = dict(zip(pairs, residuals))
    for pair in (("G01", "G03"), ("G02", "G05"), ("G10", "G20")):
        np.testing.assert_allclose(by_pair[pair], 0.0, atol=1e-5)
    assert np.linalg.norm(by_pair[("G00", "G04")]) > 0.5
    assert keys.attrs["doubles_without_singles"] == 1
    assert keys.attrs["unmapped_symbols"] == ["GX"]
    assert keys.attrs["target_sum"] == 10.0 * N_SINGLES


def test_refuses_non_k562(world):
    with pytest.raises(ValueError, match="ACH-000551"):
        _read(world, model_id="ACH-000001")
