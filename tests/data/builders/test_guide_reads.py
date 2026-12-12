from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd

from src.data.builders.guide_reads import (
    SCAFFOLD_RC,
    TSO_RC,
    annotate,
    count,
    genome_hits,
    group_spacers,
    parse_read,
    reverse_complement,
)
from src.data.builders.perturbseq_readers import call_guides, guide_labels

SPACER = "ACGTTGCAAGGCTTACCGAT"


def _read(barcode: str, umi: str, spacer: str) -> str:
    # The read is the reverse complement of BC + UMI + TSO + G + spacer + scaffold.
    return (
        "TATTTCTA"
        + SCAFFOLD_RC
        + reverse_complement(spacer)
        + "C"
        + TSO_RC
        + reverse_complement(umi)
        + reverse_complement(barcode)
        + "AGATCGGAAGAGC"
    )


def test_a_read_gives_barcode_umi_and_spacer(tmp_path: Path) -> None:
    barcode, umi = "AAACCTGAGAAACCAT", "GGTTCCAAGT"
    assert parse_read(_read(barcode, umi, SPACER)) == (barcode, umi, SPACER)
    assert parse_read("ACGT" * 20) is None

    reads = [
        _read(barcode, umi, SPACER),
        _read(barcode, umi, SPACER),  # the same molecule again
        _read(barcode, "TTTTTTTTTT", SPACER),
        _read("CCCCCCCCCCCCCCCC", umi, SPACER),  # not a cell
    ]
    fastq = tmp_path / "r.fastq.gz"
    with gzip.open(fastq, "wt") as handle:
        for i, read in enumerate(reads):
            handle.write(f"@r{i}\n{read}\n+\n{'F' * len(read)}\n")
    table = count(fastq, {barcode})
    assert table.to_dict("records") == [
        {"barcode": barcode, "spacer": SPACER, "umis": 2, "reads": 3}
    ]


def test_spacers_map_to_the_gene_at_their_cut_site(tmp_path: Path) -> None:
    left = "T" * 50
    # SPACER + TGG on the plus strand at 50; CCA + its reverse complement at 200.
    chrom = (
        left
        + SPACER
        + "TGG"
        + "A" * 127
        + "CCA"
        + reverse_complement(SPACER)
        + "C" * 30
    )
    genome = tmp_path / "g.fa.gz"
    with gzip.open(genome, "wt") as handle:
        handle.write(f">chr1 test\n{chrom[:60]}\n{chrom[60:]}\n")
    other = "GGGGCCCCAAAATTTTGGGG"
    hits = genome_hits([SPACER, other], genome)
    assert sorted(zip(hits["strand"], hits["cut"], hits["pam"])) == [
        ("+", 67, "TGG"),
        ("-", 206, "TGG"),
    ]
    run = genome_hits(
        ["A" * 19], genome
    )  # the A run, and the T run on the minus strand
    assert sorted(run[["strand", "cut", "pam"]].values.tolist()) == [
        ["+", -1, "many"],
        ["-", -1, "many"],
    ]

    gtf = tmp_path / "a.gtf.gz"
    rows = [
        (
            "chr1",
            "gene",
            60,
            80,
            'gene_id "G1"; gene_name "GPX4"; gene_type "protein_coding";',
        ),
        (
            "chr1",
            "exon",
            60,
            80,
            'gene_id "G1"; gene_name "GPX4"; gene_type "protein_coding";',
        ),
    ]
    with gzip.open(gtf, "wt") as handle:
        for c, f, s, e, a in rows:
            handle.write(f"{c}\tx\t{f}\t{s}\t{e}\t.\t+\t.\t{a}\n")
    table = annotate(hits, gtf)
    assert table.set_index("cut")["site"].to_dict() == {
        67: "coding_exon",
        206: "intergenic",
    }

    # The head's coding-exon site wins over its intergenic one. A head not in the
    # genome is a control, unless it is a read error of a mapped spacer.
    error = SPACER[:5] + "T" + SPACER[6:10] + "T" + SPACER[11:]
    assert error != SPACER
    mapped = pd.concat(
        [table, pd.DataFrame({"spacer": [other, error], "site": "not_in_genome"})]
    )
    mapped["guide"] = mapped["spacer"]
    assert guide_labels(mapped) == {SPACER: "GPX4", other: "control:non-targeting"}
    short = mapped.assign(
        spacer=mapped["spacer"].str[:17], guide=mapped["guide"].str[:17]
    )
    assert guide_labels(short) == {}
    intergenic = mapped[mapped["cut"] == 206]
    assert guide_labels(intergenic) == {SPACER: "control:intergenic-cutting"}


def test_end_variants_of_a_spacer_are_one_guide() -> None:
    reads = pd.Series(
        {
            SPACER: 100,
            SPACER[:-1] + "T": 60,  # last base changed
            SPACER[1:]: 30,  # first base lost
            "GGGGCCCCAAAATTTTGGGG": 50,
            "GGGGCCCCAATAATTTGGGG": 5,  # an inner change is another guide
        }
    )
    guides = group_spacers(reads)
    assert guides[SPACER[:-1] + "T"] == guides[SPACER[1:]] == SPACER
    assert guides["GGGGCCCCAATAATTTGGGG"] == "GGGGCCCCAATAATTTGGGG"


def test_a_guide_is_called_by_umis_and_share() -> None:
    umis = pd.DataFrame(
        {
            "barcode": ["a", "a", "b", "b", "c"],
            "guide": ["s1", "s2", "s1", "s2", "s1"],
            "umis": [40, 2, 10, 10, 1],
        }
    )
    called = call_guides(umis, min_umis=3, min_fraction=0.2)
    assert called.to_dict() == {"a": ["s1"], "b": ["s1", "s2"]}
