"""Pair relations ``e_AB`` and local neighbourhoods ``G_AB`` of the second-order GI
pretraining (design ``docs/specs/2026-12-08-sl-second-order-pretraining-design.md``
§5.2 C and D, plan Task 6; both local): the ``relations`` step.

A pair key is ``(gene_a, gene_b, combinatorial)`` as ``second_order.pair_keys`` makes
it: sorted genes on a combinatorial key, the stored order (A is the anchor) on an
anchor key. The relations read paralogs (``paralogs.tsv.gz``), CORUM complexes
(``complexes.tsv``), STRING edges and the ``string_space`` gene source; they are the
same for (A, B) and (B, A). A neighbourhood is 16 node slots on the gene axis:
slot 0 = A, slot 1 = B, slots 2-5 the other paralogs of A or B (highest identity
first), slots 6-9 the genes that share a complex with both A and B (not a paralog;
smallest shared complex first, then the name), slots 10-15 the pair's reporters (by
weight) or, for the stage-one-free arm, the shared high-confidence STRING neighbours
(by the sum of the two scores). A later slot skips a node an earlier slot holds. A
slot without a node holds ``len(genes)`` (the "no gene" row of ``Line.genes``) and
is masked.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.data.depmap import depmap_symbol
from src.data.io import write_npy, write_npz, write_parquet
from src.experiments.config import read_yaml
from src.experiments.sl.second_order import KEY_COLUMNS, PaddedReporters

log = logging.getLogger(__name__)

RELATION_COLUMNS = [
    "is_paralog",
    "paralog_identity",
    "log_family_size",
    "share_complex",
    "log1p_shared_complexes",
    "complex_jaccard",
    "log_min_shared_complex",
    "string_score",
    "string_space_cosine",
    "string_space_present",
    "log1p_shared_string",
    "string_jaccard",
    "log1p_adamic_adar",
]
K_MAX = 16
ROLE_MEMBER, ROLE_TARGET, ROLE_PARALOG, ROLE_COMPLEX, ROLE_REPORTER = range(5)
ROLES = np.array(
    [ROLE_MEMBER, ROLE_TARGET]
    + [ROLE_PARALOG] * 4
    + [ROLE_COMPLEX] * 4
    + [ROLE_REPORTER] * 6
)
#: The GI tables of the sources step whose keys get relations. C1 keeps the benchmark
#: orientation and its ``combinatorial`` column; the others are combinatorial.
GI_TABLES = ("S1", "S2a", "S2b", "S3", "C1", "C2")
CHUNK = 100_000


@dataclass(frozen=True)
class Neighbourhoods:
    nodes: np.ndarray  # int64 (keys, 16) gene positions; len(genes) = no node
    roles: np.ndarray  # int64 (keys, 16)
    mask: np.ndarray  # bool (keys, 16)


@dataclass(frozen=True)
class _Graph:
    """Every symbol of the gene axis and the reference tables as one node index (the
    axis first, in its order); row and column ``nodes`` of each matrix is an empty
    "no gene" node."""

    genes: int
    nodes: int
    index: pd.Index
    rank: np.ndarray  # (nodes + 1,) name order, the tie-break
    paralog: sp.csr_matrix  # (nodes + 1, nodes + 1) identity, both directions
    member: sp.csr_matrix  # (nodes + 1, complexes) 0/1
    member_t: sp.csr_matrix  # (complexes, nodes + 1)
    size: np.ndarray  # (complexes,) members
    score: sp.csr_matrix  # (nodes + 1, nodes + 1) STRING combined score
    strong: sp.csr_matrix  # (nodes + 1, nodes + 1) the scores >= min_score
    degree: np.ndarray  # (nodes + 1,) strong neighbours


def _first(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """The first entry of each (row, col) run of sorted entries."""
    first = np.ones(len(rows), dtype=bool)
    first[1:] = (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])
    return first


def _symmetric(rows: np.ndarray, cols: np.ndarray, values: np.ndarray, n: int):
    """A symmetric (n + 1, n + 1) matrix: the largest value of each unordered pair,
    no self-pair."""
    r, c, v = np.r_[rows, cols], np.r_[cols, rows], np.r_[values, values]
    keep = (r != c) & (r < n) & (c < n)
    r, c, v = r[keep], c[keep], v[keep].astype(np.float64)
    order = np.lexsort((-v, c, r))
    r, c, v = r[order], c[order], v[order]
    first = _first(r, c)
    return sp.csr_matrix((v[first], (r[first], c[first])), shape=(n + 1, n + 1))


def _graph(
    reference: Any, string_edges: pd.DataFrame, genes: Sequence[str], min_score: int
) -> _Graph:
    paralogs, complexes = reference.paralogs, reference.complexes
    for frame, columns, name in (
        (paralogs, {"gene", "paralog", "identity"}, "paralogs"),
        (complexes, {"complex_id", "gene"}, "complexes"),
        (string_edges, {"gene_a", "gene_b", "score"}, "string_edges"),
    ):
        missing = columns - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing columns {sorted(missing)}")
    others = set(paralogs["gene"]) | set(paralogs["paralog"]) | set(complexes["gene"])
    others |= set(string_edges["gene_a"]) | set(string_edges["gene_b"])
    symbols = [*genes, *sorted(set(map(str, others)) - set(genes))]
    index = pd.Index(symbols)
    if not index.is_unique:
        raise ValueError("the gene axis holds a symbol twice")
    n = len(symbols)

    def at(values: pd.Series) -> np.ndarray:
        return index.get_indexer(values.astype(str))

    paralog = _symmetric(
        at(paralogs["gene"]),
        at(paralogs["paralog"]),
        paralogs["identity"].to_numpy(),
        n,
    )
    if not (paralog.data > 0).all():
        raise ValueError("paralogs: an identity <= 0")
    complex_code, complex_ids = pd.factorize(complexes["complex_id"])
    member = sp.csr_matrix(
        (np.ones(len(complexes)), (at(complexes["gene"]), complex_code)),
        shape=(n + 1, len(complex_ids)),
    )
    member.data[:] = 1.0  # a gene listed twice in one complex
    score = _symmetric(
        at(string_edges["gene_a"]),
        at(string_edges["gene_b"]),
        string_edges["score"].to_numpy(),
        n,
    )
    strong = score.multiply(score >= min_score).tocsr()
    strong.eliminate_zeros()
    rank = np.empty(n + 1, dtype=np.int64)
    rank[np.argsort(np.asarray(symbols, dtype=object), kind="stable")] = np.arange(n)
    rank[n] = n
    return _Graph(
        genes=len(genes),
        nodes=n,
        index=index,
        rank=rank,
        paralog=paralog,
        member=member,
        member_t=member.T.tocsr(),
        size=np.asarray(member.sum(axis=0)).ravel(),
        score=score,
        strong=strong,
        degree=np.diff(strong.indptr),
    )


def _positions(keys: pd.DataFrame, graph: _Graph) -> tuple[np.ndarray, np.ndarray]:
    missing = {"gene_a", "gene_b", "combinatorial"} - set(keys.columns)
    if missing:
        raise ValueError(f"keys: missing columns {sorted(missing)}")
    a = graph.index.get_indexer(keys["gene_a"].astype(str))
    b = graph.index.get_indexer(keys["gene_b"].astype(str))
    return np.where(a < 0, graph.nodes, a), np.where(b < 0, graph.nodes, b)


def _row_sum(matrix: sp.spmatrix) -> np.ndarray:
    return np.asarray(matrix.sum(axis=1)).ravel()


def _pair_values(matrix: sp.csr_matrix, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(matrix[a, b]).ravel()


def relations(
    keys: pd.DataFrame,
    reference: Any,
    string_edges: pd.DataFrame,
    string_space: np.ndarray,
    genes: Sequence[str],
    *,
    min_score: int,
) -> np.ndarray:
    """``(keys, 13)`` float32 in ``RELATION_COLUMNS`` order; ``string_space`` is
    ``(genes, d)`` on ``genes`` (zero rows for absent genes); a STRING edge is high
    confidence at a combined score >= ``min_score``. A symbol outside every table
    (a drug anchor) has no relation."""
    if string_space.shape[0] != len(genes):
        raise ValueError(
            f"string_space: {string_space.shape[0]} rows, {len(genes)} genes"
        )
    graph = _graph(reference, string_edges, genes, min_score)
    norm = np.linalg.norm(string_space, axis=1, keepdims=True)
    unit = np.zeros((graph.nodes + 1, string_space.shape[1]), dtype=np.float32)
    unit[: len(genes)] = np.divide(
        string_space, norm, out=np.zeros_like(string_space), where=norm > 0
    )
    has_space = np.linalg.norm(unit, axis=1) > 0
    weight = np.where(graph.degree > 1, 1.0 / np.log(np.maximum(graph.degree, 2)), 0.0)
    a_all, b_all = _positions(keys, graph)
    out = np.zeros((len(keys), len(RELATION_COLUMNS)), dtype=np.float32)
    for lo in range(0, len(keys), CHUNK):
        a, b = a_all[lo : lo + CHUNK], b_all[lo : lo + CHUNK]
        identity = _pair_values(graph.paralog, a, b)
        is_paralog = (identity > 0).astype(np.float64)
        pa, pb = graph.paralog[a] > 0, graph.paralog[b] > 0
        family = (
            np.diff(pa.indptr) + np.diff(pb.indptr) - _row_sum(pa.multiply(pb))
            - 2 * is_paralog
        )  # fmt: skip
        ma, mb = graph.member[a], graph.member[b]
        shared = ma.multiply(mb).tocsr()
        n_shared = _row_sum(shared)
        union = np.diff(ma.indptr) + np.diff(mb.indptr) - n_shared
        smallest = np.asarray(
            shared.multiply(1.0 / graph.size[None, :]).tocsr().max(axis=1).todense()
        ).ravel()
        common = (graph.strong[a] > 0).multiply(graph.strong[b] > 0).astype(np.float64)
        n_common = _row_sum(common)
        reach = graph.degree[a] + graph.degree[b] - n_common
        out[lo : lo + CHUNK] = np.column_stack(
            [
                is_paralog,
                identity / 100.0,  # percent identity of the Ensembl paralog table
                np.log1p(family),
                n_shared > 0,
                np.log1p(n_shared),
                np.divide(n_shared, union, out=np.zeros(len(a)), where=union > 0),
                np.where(smallest > 0, -np.log(np.where(smallest > 0, smallest, 1)), 0),
                _pair_values(graph.score, a, b) / 1000.0,
                (unit[a] * unit[b]).sum(axis=1),
                has_space[a] & has_space[b],  # a cosine of 0 can mean "no vector"
                np.log1p(n_common),
                np.divide(n_common, reach, out=np.zeros(len(a)), where=reach > 0),
                np.log1p(common @ weight),  # the raw sum has a heavy tail (max ~150)
            ]
        )
    return out


def _top(
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    graph: _Graph,
    used: np.ndarray,
    k: int,
    exclude: np.ndarray | None = None,
) -> np.ndarray:
    """``(len(used), k)`` nodes: per row the ``k`` candidates on the gene axis with
    the largest value (ties by name), none in ``used`` (row's nodes) or ``exclude``
    (codes ``row * (nodes + 1) + col``); ``graph.genes`` fills a slot without one."""
    out = np.full((len(used), k), graph.genes, dtype=np.int64)
    keep = (cols < graph.genes) & ~(used[rows] == cols[:, None]).any(axis=1)
    if exclude is not None:
        keep &= ~np.isin(rows * (graph.nodes + 1) + cols, exclude)
    rows, cols, values = rows[keep], cols[keep], values[keep]
    order = np.lexsort((-values, cols, rows))
    rows, cols, values = rows[order], cols[order], values[order]
    first = _first(rows, cols)
    rows, cols, values = rows[first], cols[first], values[first]
    order = np.lexsort((graph.rank[cols], -values, rows))
    rows, cols = rows[order], cols[order]
    place = np.arange(len(rows)) - np.searchsorted(rows, rows)
    take = place < k
    out[rows[take], place[take]] = cols[take]
    return out


def _triples(matrix: sp.spmatrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coo = matrix.tocoo()
    return coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data


def _expand(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """The positions ``starts[i]:ends[i]`` of every segment, concatenated."""
    counts = ends - starts
    return np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(
        counts.sum()
    )


def neighbourhoods(
    keys: pd.DataFrame,
    reference: Any,
    reporters: PaddedReporters | None,
    string_edges: pd.DataFrame,
    genes: Sequence[str],
    *,
    reporter_slots: Literal["reporters", "string"],
    min_score: int,
) -> Neighbourhoods:
    """The 16 node slots of each key (module docstring). ``reporters`` is aligned to
    ``keys`` (``align_reporters``) for ``reporter_slots="reporters"`` and ``None`` for
    ``"string"``."""
    if (reporter_slots == "reporters") != (reporters is not None):
        raise ValueError("reporters are given for reporter_slots='reporters' only")
    if reporter_slots not in ("reporters", "string"):
        raise ValueError(f"reporter_slots: reporters or string, not {reporter_slots!r}")
    if reporters is not None and len(reporters.has_reporters) != len(keys):
        raise ValueError(
            f"reporter sets cover {len(reporters.has_reporters)} keys, not {len(keys)}"
        )
    graph = _graph(reference, string_edges, genes, min_score)
    pad = graph.genes
    a_all, b_all = _positions(keys, graph)
    nodes = np.full((len(keys), K_MAX), pad, dtype=np.int64)
    if reporters is not None:
        segment = np.full(len(keys), -1, dtype=np.int64)
        segment[reporters.pair_at] = np.arange(len(reporters.pair_at))
        ends = np.r_[reporters.starts[1:], len(reporters.indices)].astype(np.int64)
    width = graph.nodes + 1
    for lo in range(0, len(keys), CHUNK):
        a, b = a_all[lo : lo + CHUNK], b_all[lo : lo + CHUNK]
        part = nodes[lo : lo + CHUNK]
        part[:, 0] = np.where(a < pad, a, pad)
        part[:, 1] = np.where(b < pad, b, pad)
        ra, ca, va = _triples(graph.paralog[a])
        rb, cb, vb = _triples(graph.paralog[b])
        rows, cols = np.r_[ra, rb], np.r_[ca, cb]
        part[:, 2:6] = _top(rows, cols, np.r_[va, vb], graph, part[:, :2], 4)
        paralog_codes = rows * width + cols
        r, k, _ = _triples(graph.member[a].multiply(graph.member[b]))
        at = _expand(graph.member_t.indptr[k], graph.member_t.indptr[k + 1])
        counts = np.diff(graph.member_t.indptr)[k]
        part[:, 6:10] = _top(
            np.repeat(r, counts),
            graph.member_t.indices[at].astype(np.int64),
            np.repeat(1.0 / graph.size[k], counts),
            graph,
            part[:, :6],
            4,
            exclude=paralog_codes,
        )
        if reporters is not None:
            seg = segment[lo : lo + CHUNK]
            held = np.flatnonzero(seg >= 0)
            span = ends[seg[held]] - reporters.starts[seg[held]]
            at = _expand(reporters.starts[seg[held]], ends[seg[held]])
            rows = np.repeat(held, span)
            cols, values = reporters.indices[at], reporters.weights[at]
        else:
            sa, sb = graph.strong[a], graph.strong[b]
            rows, cols, values = _triples((sa + sb).multiply((sa > 0).multiply(sb > 0)))
        part[:, 10:16] = _top(rows, cols, values, graph, part[:, :10], 6)
    roles = np.tile(ROLES, (len(keys), 1))
    roles[keys["combinatorial"].to_numpy(dtype=bool), 1] = ROLE_MEMBER
    return Neighbourhoods(nodes=nodes, roles=roles, mask=nodes != pad)


def align_reporters(
    reporters: PaddedReporters, reporter_keys: pd.DataFrame, keys: pd.DataFrame
) -> PaddedReporters:
    """``reporters`` (aligned to ``reporter_keys``) aligned to ``keys``; a key
    outside ``reporter_keys`` has no reporter. Raises when a reporter key is not in
    ``keys``."""
    if len(reporter_keys) != len(reporters.has_reporters):
        raise ValueError(
            f"{len(reporter_keys)} reporter keys for "
            f"{len(reporters.has_reporters)} reporter sets"
        )
    lookup = pd.Series(
        np.arange(len(keys), dtype=np.int64),
        index=pd.MultiIndex.from_frame(keys[KEY_COLUMNS]),
    )
    found = lookup.reindex(pd.MultiIndex.from_frame(reporter_keys[KEY_COLUMNS]))
    lost = found.isna().to_numpy()
    if lost.any():
        raise ValueError(
            f"{int(lost.sum())} reporter keys are not among the keys: "
            f"{reporter_keys[lost].head(5).values.tolist()}"
        )
    position = found.to_numpy(dtype=np.int64)
    has = np.zeros(len(keys), dtype=bool)
    pair_at = position[reporters.pair_at]
    has[pair_at] = True
    return PaddedReporters(
        reporters.indices, reporters.weights, reporters.starts, pair_at, has
    )


def read_string_edges(
    links: Path, info: Path, mapper: Callable[[str], str]
) -> pd.DataFrame:
    """STRING ``protein.links`` as ``gene_a, gene_b, score`` (the combined score):
    each protein named by its ``protein.info`` preferred name through ``mapper``."""
    names = pd.read_csv(
        info, sep="\t", usecols=["#string_protein_id", "preferred_name"]
    )
    symbol = dict(
        zip(
            names["#string_protein_id"],
            (mapper(str(s).upper()) for s in names["preferred_name"]),
        )
    )
    edges = pd.read_csv(
        links,
        sep=" ",
        dtype={
            "protein1": "category",
            "protein2": "category",
            "combined_score": "int32",
        },
    )
    out = {}
    for column, side in (("protein1", "gene_a"), ("protein2", "gene_b")):
        categories = edges[column].cat.categories
        unnamed = [p for p in categories if p not in symbol]
        if unnamed:
            raise ValueError(
                f"{links}: {len(unnamed)} proteins without a name: {unnamed[:5]}"
            )
        out[side] = np.asarray([symbol[p] for p in categories], dtype=object)[
            edges[column].cat.codes.to_numpy()
        ]
    return pd.DataFrame({**out, "score": edges["combined_score"].to_numpy()})


def _mapper(paths: Mapping[str, Any]) -> Callable[[str], str]:
    from src.data.builders.build_sl_screen_benchmark import (
        geneeffect_namer,
        symbol_mapper,
    )

    hgnc = pd.read_csv(
        paths["hgnc"],
        sep="\t",
        usecols=["symbol", "prev_symbol", "alias_symbol"],
        dtype=str,
    )
    geneeffect = {
        depmap_symbol(c) for c in pd.read_csv(paths["gene_effect"], nrows=0).columns[1:]
    }
    return geneeffect_namer(symbol_mapper(hgnc), geneeffect)


def build(config: Mapping[str, Any]) -> None:
    """The ``relations`` step: ``<paths.out>/pair_relations/{keys.parquet,
    relations.npy, nodes_reporters.npz, nodes_string.npz, manifest.json}`` for the
    union of the benchmark keys and the keys of every GI table of the sources step.
    A key whose gene B, or whose gene A on a combinatorial key, is off the gene axis
    is left out (the benchmark rows the SL model reads leave it out too)."""
    from src.experiments.sl.gi_pretrain import (
        base_payload,
        check_second_order,
        read_manifest,
        write_manifest,
    )
    from src.experiments.sl.second_order import pair_keys
    from src.experiments.sl.second_order_r2 import key_strata, load_reporter_sets
    from src.experiments.sl.embedding import read_sources
    from src.linear_model.reference import load_reference

    paths, train = config["paths"], config["train"]
    if train["k_max"] != K_MAX:
        raise ValueError(f"train.k_max: the slot layout has {K_MAX} slots")
    min_score = int(train["string_min_score"])
    out = Path(paths["out"]) / "pair_relations"
    payload = base_payload(config, None)
    check_second_order(config)
    sources = Path(paths["out"]) / "gi_sources"
    read_manifest(sources, payload)

    with np.load(paths["reporters"], allow_pickle=False) as stored:
        genes = stored["genes"].astype(str).tolist()
    reporters = load_reporter_sets(Path(paths["reporters"]), genes)
    reference = load_reference(
        Path(paths["reference"]), blocked=payload["excluded_lines"], drop=True
    )
    string_edges = read_string_edges(
        Path(paths["string_edges"]), Path(paths["string_info"]), _mapper(paths)
    )
    space_path = read_yaml(Path(config["embedding"]))["gene_sources"]["string_space"]
    string_space = read_sources({"string_space": space_path}, genes)["string_space"][0]

    labels = pd.read_parquet(
        config["labels"], columns=["gene_a", "gene_b", "design", "label"]
    )
    frames = {"benchmark": pair_keys(labels[labels["label"].notna()])[0]}
    for name in (*GI_TABLES, "S4"):
        file = sources / (f"{name}_keys.parquet" if name == "S4" else f"{name}.parquet")
        if name == "C1":
            table = pd.read_parquet(file, columns=["gene_a", "gene_b", "combinatorial"])
        else:
            table = pd.read_parquet(file, columns=["gene_a", "gene_b"])
            table = table.assign(combinatorial=True)
        unsorted = table["combinatorial"] & (table["gene_a"] >= table["gene_b"])
        if unsorted.any():
            raise ValueError(
                f"{file}: {int(unsorted.sum())} pairs not sorted: "
                f"{table[unsorted].head(5).values.tolist()}"
            )
        frames[name] = table.drop_duplicates()
    keys = (
        pd.concat(frames.values(), ignore_index=True)
        .drop_duplicates()
        .sort_values(KEY_COLUMNS, kind="mergesort")
        .reset_index(drop=True)
    )
    on_axis = keys["gene_b"].isin(genes) & (
        ~keys["combinatorial"] | keys["gene_a"].isin(genes)
    )
    dropped = int((~on_axis).sum())
    keys = keys[on_axis].reset_index(drop=True)
    keys["stratum"] = key_strata(keys, reference)
    log.info("relations: %d keys (%d off the gene axis left out)", len(keys), dropped)

    out.mkdir(parents=True, exist_ok=True)
    write_parquet(out / "keys.parquet", keys)
    write_npy(
        out / "relations.npy",
        relations(
            keys, reference, string_edges, string_space, genes, min_score=min_score
        ),
    )
    aligned = align_reporters(reporters, pd.read_parquet(paths["reporter_keys"]), keys)
    filled = {}
    for slots, sets in (("reporters", aligned), ("string", None)):
        found = neighbourhoods(
            keys, reference, sets, string_edges, genes,
            reporter_slots=slots, min_score=min_score,
        )  # fmt: skip
        write_npz(
            out / f"nodes_{slots}.npz",
            nodes=found.nodes,
            roles=found.roles,
            mask=found.mask,
            genes=np.asarray(genes, dtype=str),
        )
        filled[slots] = {
            "paralog": int(found.mask[:, 2].sum()),
            "complex": int(found.mask[:, 6].sum()),
            slots: int(found.mask[:, 10].sum()),
        }
    write_manifest(
        out,
        {
            **payload,
            "keys": len(keys),
            "dropped_off_axis": dropped,
            "outside_reporters": int((~aligned.has_reporters).sum()),
            "source_keys": {name: len(frame) for name, frame in frames.items()},
            "strata": {
                str(k): int(v) for k, v in keys["stratum"].value_counts().items()
            },
            "keys_with_a_slot_filled": filled,
            "string_edges": len(string_edges),
            "string_min_score": min_score,
            "genes": len(genes),
        },
    )
