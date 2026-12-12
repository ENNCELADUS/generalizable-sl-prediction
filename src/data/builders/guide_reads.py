"""Guide UMI counts for each cell from raw guide-library reads, and the genome
target of each spacer (GSE206490, MCF-7 ECCITE-seq; GEO has no guide calls).

ENA keeps one read of each guide fragment of a 10x 5' library. Read 5' to 3', it
is the reverse complement of the captured molecule: scaffold start, spacer, the
guide's +1 G, the template-switch oligo, the UMI (10) and the cell barcode (16).

    python -m src.data.builders.guide_reads count --fastq R.fastq.gz \
        --cells counts.csv.gz --sample rep1 --out guide_umis_rep1.csv.gz
    python -m src.data.builders.guide_reads map --umis a.csv.gz b.csv.gz \
        --min-reads 1000 --genome genome.fa.gz --gtf annotation.gtf.gz \
        --processes 8 --out spacer_genes.csv
"""

from __future__ import annotations

import argparse
import gzip
import logging
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

SCAFFOLD_RC = "GCTCTAAAAC"  # reverse complement of the scaffold start
TSO_RC = "CCCATATAAGAAA"  # reverse complement of the 10x 5' template-switch oligo
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def reverse_complement(sequence: str) -> str:
    return sequence.translate(_COMPLEMENT)[::-1]


def parse_read(read: str) -> tuple[str, str, str] | None:
    """(cell barcode, UMI, spacer) of one read, or None when a part is missing."""
    start = read.find(SCAFFOLD_RC)
    if start < 0:
        return None
    start += len(SCAFFOLD_RC)
    tso = read.find(TSO_RC, start)
    if tso < 0:
        return None
    segment = read[start:tso]
    if segment.endswith("C"):  # the guide's +1 G
        segment = segment[:-1]
    tail = read[tso + len(TSO_RC) :]
    if len(tail) < 26 or not segment:
        return None
    return (
        reverse_complement(tail[10:26]),
        reverse_complement(tail[:10]),
        reverse_complement(segment),
    )


def count(fastq: Path, cells: set[str]) -> pd.DataFrame:
    """UMIs and reads of each (cell, spacer); barcodes must match a cell exactly."""
    molecules: set[tuple[str, str, str]] = set()
    reads: Counter = Counter()
    seen = parsed = 0
    with gzip.open(fastq, "rt") as handle:
        for i, line in enumerate(handle):
            if i % 4 != 1:
                continue
            seen += 1
            parts = parse_read(line.strip())
            if parts is None or parts[0] not in cells:
                continue
            parsed += 1
            molecules.add(parts)
            reads[(parts[0], parts[2])] += 1
    logging.info("%s: %d reads, %d in a cell with all parts", fastq, seen, parsed)
    umis = Counter((cell, spacer) for cell, _, spacer in molecules)
    table = pd.DataFrame(
        [
            (cell, spacer, n, reads[(cell, spacer)])
            for (cell, spacer), n in umis.items()
        ],
        columns=["barcode", "spacer", "umis", "reads"],
    )
    return table.sort_values(["barcode", "umis"], ascending=[True, False])


def _genome(path: Path):
    name, chunks = None, []
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(chunks).upper()
                name, chunks = line[1:].split()[0], []
            else:
                chunks.append(line.strip())
    if name is not None:
        yield name, "".join(chunks).upper()


MAX_SITES = 20  # per chromosome; a spacer above it (a base run, a repeat) is no guide


_BASE = np.full(256, 4, dtype=np.uint8)
_BASE[np.frombuffer(b"ACGT", dtype=np.uint8)] = np.arange(4, dtype=np.uint8)


def _code(sequence: str) -> int:
    value = 0
    for base in sequence:
        value = value * 4 + "ACGT".index(base)
    return value


def _search(item: tuple[str, str, list[str]]) -> list[tuple]:
    """Sites of every spacer on one chromosome: the 2-bit code of the k-mer at each
    position, looked up in the sorted codes of the probes of length k."""
    chrom, sequence, spacers = item
    bases = _BASE[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]
    unknown = np.concatenate([[0], np.cumsum(bases == 4, dtype=np.int64)])
    bases = (bases & 3).astype(np.uint64)
    probes: dict[int, dict[int, tuple[str, str]]] = {}
    for spacer in spacers:
        for strand, probe in (("+", spacer), ("-", reverse_complement(spacer))):
            probes.setdefault(len(probe), {})[_code(probe)] = (spacer, strand)
    rows = []
    for k, wanted in probes.items():
        n = len(bases) - k + 1
        if n <= 0:
            continue
        code = np.zeros(n, dtype=np.uint64)
        for j in range(k):
            code = (code << np.uint64(2)) | bases[j : j + n]
        targets = np.array(sorted(wanted), dtype=np.uint64)
        index = np.minimum(np.searchsorted(targets, code), len(targets) - 1)
        clean = unknown[k : k + n] == unknown[:n]
        starts = np.flatnonzero((targets[index] == code) & clean)
        found: dict[tuple[str, str], list[int]] = {}
        for at, value in zip(starts.tolist(), code[starts].tolist()):
            found.setdefault(wanted[value], []).append(at)
        for (spacer, strand), sites in found.items():
            if len(sites) > MAX_SITES:
                rows.append((spacer, chrom, -1, strand, "many"))
                continue
            for at in sites:
                if strand == "+":
                    pam = sequence[at + k : at + k + 3]
                    cut = at + k - 3
                else:
                    pam = reverse_complement(sequence[max(at - 3, 0) : at])
                    cut = at + 3
                rows.append((spacer, chrom, cut, strand, pam))
    return rows


def genome_hits(spacers: list[str], genome: Path, processes: int = 1) -> pd.DataFrame:
    """Every exact genome site of each spacer on either strand, with the three bases
    after it (``pam``; NGG for a designed site, other bases for a guide read that
    lost its last base). ``cut`` is 0-based, 3 bases from the PAM side. A spacer
    with more than ``MAX_SITES`` sites on a chromosome gets one row there with
    ``pam`` "many" and ``cut`` -1."""
    items = ((chrom, sequence, spacers) for chrom, sequence in _genome(genome))
    with Pool(processes) as pool:
        rows = []
        for part in pool.imap(_search, items):
            rows += part
            logging.info("searched %s", part[0][1] if part else "a sequence")
    return pd.DataFrame(rows, columns=["spacer", "chrom", "cut", "strand", "pam"])


def group_spacers(reads: pd.Series) -> pd.Series:
    """The guide of each spacer: spacers that differ by one base at an end (a
    substitution, a lost or an extra base) are one guide, named after its spacer
    with the most reads. Guide reads carry such end variants of every spacer."""
    parent = {s: s for s in reads.index}

    def root(s: str) -> str:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for s in reads.index:
        near = {s[1:], s[:-1]}
        for base in "ACGT":
            near |= {base + s[1:], s[:-1] + base, base + s, s + base}
        for other in near - {s}:
            if other in parent:
                a, b = root(s), root(other)
                if a != b:
                    keep, drop = sorted(
                        (a, b), key=lambda x: (reads[x], x), reverse=True
                    )
                    parent[drop] = keep
    return pd.Series({s: root(s) for s in reads.index}, name="guide")


def _genes(gtf: Path) -> pd.DataFrame:
    table = pd.read_csv(
        gtf,
        sep="\t",
        comment="#",
        header=None,
        usecols=[0, 2, 3, 4, 8],
        names=["chrom", "feature", "start", "end", "attributes"],
    )
    table = table[table["feature"].isin(["gene", "exon"])]
    for key in ("gene_id", "gene_name", "gene_type"):
        table[key] = table["attributes"].str.extract(f'{key} "([^"]+)"')[0]
    return table.drop(columns="attributes")


def annotate(hits: pd.DataFrame, gtf: Path) -> pd.DataFrame:
    """The gene of each cut site: an exon of a protein-coding gene first, then any
    exon, then any gene body; empty when none holds it."""
    features = _genes(gtf)
    rows = []
    for spacer, chrom, cut, strand, pam in hits.itertuples(index=False):
        if pam == "many":
            rows.append((spacer, chrom, cut, strand, pam, "", "", "many_sites"))
            continue
        here = features[
            (features["chrom"] == chrom)
            & (features["start"] <= cut + 1)
            & (features["end"] >= cut + 1)
        ]
        for rank, chosen in enumerate(
            (
                here[
                    (here["feature"] == "exon")
                    & (here["gene_type"] == "protein_coding")
                ],
                here[here["feature"] == "exon"],
                here[here["feature"] == "gene"],
            )
        ):
            if len(chosen):
                row = chosen.iloc[0]
                site = ("coding_exon", "exon", "gene_body")[rank]
                rows.append(
                    (spacer, chrom, cut, strand, pam)
                    + (row["gene_name"], row["gene_id"], site)
                )
                break
        else:
            rows.append((spacer, chrom, cut, strand, pam, "", "", "intergenic"))
    return pd.DataFrame(
        rows,
        columns=hits.columns.tolist() + ["gene_name", "gene_id", "site"],
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("count")
    one.add_argument("--fastq", type=Path, required=True)
    one.add_argument("--cells", type=Path, required=True, help="counts.csv.gz of GEO")
    one.add_argument("--out", type=Path, required=True)
    two = sub.add_parser("map")
    two.add_argument("--umis", type=Path, nargs="+", required=True)
    two.add_argument("--min-reads", type=int, required=True)
    two.add_argument("--genome", type=Path, required=True)
    two.add_argument("--gtf", type=Path, required=True)
    two.add_argument("--processes", type=int, required=True)
    two.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.command == "count":
        header = pd.read_csv(args.cells, nrows=0).columns
        cells = {b.removesuffix("-1") for b in header.astype(str)}
        count(args.fastq, cells).to_csv(args.out, index=False)
        return 0
    reads = (
        pd.concat(pd.read_csv(p) for p in args.umis).groupby("spacer")["reads"].sum()
    )
    reads = reads[reads >= args.min_reads]
    guides = group_spacers(reads)
    logging.info(
        "%d spacers with at least %d reads in %d guides",
        len(reads),
        args.min_reads,
        guides.nunique(),
    )
    table = annotate(
        genome_hits(sorted(reads.index), args.genome, args.processes), args.gtf
    )
    unmapped = sorted(set(reads.index) - set(table["spacer"]))
    table = pd.concat(
        [table, pd.DataFrame({"spacer": unmapped, "site": "not_in_genome"})]
    )
    table["guide"] = table["spacer"].map(guides)
    table["reads"] = table["spacer"].map(reads)
    table.sort_values(["guide", "reads"], ascending=[True, False]).to_csv(
        args.out, index=False
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
