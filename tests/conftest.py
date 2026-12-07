from __future__ import annotations

import gzip
from pathlib import Path
from typing import Sequence

import pytest

ADAPTER = "AGATCGGAAGAGCACACGTCT"
FULL_TRUSEQ_ADAPTER = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCAC"

# Shared 20-bp synthetic test k-mers (non-palindromic except KMER_PAL)
KMER_A = "ACGTTCGAGCATCGATCGTA"
KMER_B = "TTCAGGCATGCGATCAGTTC"
KMER_C = "GCTAGCTAGCATGCATGCTA"
KMER_D = "CGATCGATCGTAGCTAGCTA"
KMER_PAL = "AACGTTGCCATGGCAACGTT"
KMER_SOFT = "cgatcgatcgtagctagcta"
KMER_FILLER = "ATGCATGCATGCATGCATGC"

_COMP_TABLE = str.maketrans("ACGTacgt", "TGCAtgca")


def revcomp(seq: str) -> str:
    """Return the reverse complement of a DNA sequence string."""
    return seq.translate(_COMP_TABLE)[::-1]


def write_bed(
    path: Path,
    rows: Sequence[tuple[object, ...]],
    gzipped: bool = False,
) -> Path:
    """Write a plain or gzipped BED file from row tuples."""
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join("\t".join(str(x) for x in row) for row in rows) + ("\n" if rows else "")
    if gzipped:
        with gzip.open(path, "wt", encoding="ascii") as fh:
            fh.write(content)
    else:
        path.write_text(content, encoding="ascii")
    return path


def write_fai(
    fasta_path: Path,
    contigs: Sequence[tuple[str, str]],
    line_bases: int | None = None,
    newline: str = "\n",
) -> Path:
    """Write a standard samtools .fai index matching unwrapped or fixed-width wrapped FASTA."""
    nl_len = len(newline)
    lines: list[str] = []
    offset = 0
    for name, seq in contigs:
        offset += len(f">{name}") + nl_len
        seq_len = len(seq)
        lb = seq_len if line_bases is None else line_bases
        lw = (lb + nl_len) if lb > 0 else 0
        lines.append(f"{name}\t{seq_len}\t{offset}\t{lb}\t{lw}")
        if seq_len > 0:
            n_full, rem = divmod(seq_len, lb)
            offset += n_full * lw + (rem + nl_len if rem else 0)
    fai_path = Path(str(fasta_path) + ".fai")
    fai_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="ascii")
    return fai_path


@pytest.fixture
def fastq_writer(tmp_path: Path):
    """Return a helper that writes plain or gzipped FASTQ files under tmp_path."""

    def _write(
        filename: str,
        records: list[tuple[str, str, str]],
        gzipped: bool = True,
    ) -> Path:
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(f"{h}\n{s}\n+\n{q}\n" for h, s, q in records)
        if gzipped:
            with gzip.open(path, "wt", encoding="ascii") as fh:
                fh.write(content)
        else:
            path.write_text(content, encoding="ascii")
        return path

    return _write


@pytest.fixture
def fasta_writer(tmp_path: Path):
    """Return a helper that writes plain or gzipped FASTA files under tmp_path."""

    def _write(
        filename: str,
        contigs: list[tuple[str, str]],
        gzipped: bool = False,
    ) -> Path:
        path = tmp_path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        content = "".join(f">{name}\n{seq}\n" for name, seq in contigs)
        if gzipped:
            with gzip.open(path, "wt", encoding="ascii") as fh:
                fh.write(content)
        else:
            path.write_text(content, encoding="ascii")
        return path

    return _write


@pytest.fixture
def bed_writer(tmp_path: Path):
    """Return a helper that writes plain or gzipped BED files under tmp_path."""

    def _write(
        filename: str,
        rows: Sequence[tuple[object, ...]],
        gzipped: bool = False,
    ) -> Path:
        return write_bed(tmp_path / filename, rows, gzipped=gzipped)

    return _write
