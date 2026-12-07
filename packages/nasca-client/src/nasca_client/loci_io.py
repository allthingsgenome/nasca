"""Pure-Python BED and FASTA parsing + local flanked-sequence extraction (zero Rust)."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
from typing import Any, Iterator

import numpy as np


@dataclass(frozen=True)
class _FaiEntry:
    name: str
    length: int
    offset: int
    line_bases: int
    line_width: int


def _is_gzip_file(path: Path) -> bool:
    with path.open("rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def _open_text_auto(path: Path):
    if _is_gzip_file(path):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def parse_bed_file(bed_path: Path | str) -> list[dict[str, Any]]:
    """Parse a `.bed` or `.bed.gz` file into disambiguated interval dicts matching `nasca.fasta`."""
    bed_p = Path(bed_path)
    if not bed_p.is_file():
        raise FileNotFoundError(f"BED file not found: {bed_p}")

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with _open_text_auto(bed_p) as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if (
                not line
                or line.startswith("#")
                or line.startswith("track ")
                or line.startswith("browser ")
            ):
                continue
            fields = line.split("\t") if "\t" in line else line.split()
            if len(fields) < 3:
                raise ValueError(
                    f"BED line {line_no} in {bed_p} has fewer than 3 columns: {raw_line!r}"
                )
            chrom = fields[0].strip()
            if not chrom:
                raise ValueError(f"Empty chrom on BED line {line_no} in {bed_p}")
            try:
                start = int(fields[1])
                end = int(fields[2])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid BED coordinates on line {line_no} in {bed_p}: {fields[1:3]!r}"
                ) from exc
            if start < 0 or end < start:
                raise ValueError(f"Invalid BED interval [{start}, {end}) on line {line_no}")

            raw_name = fields[3].strip() if len(fields) >= 4 else ""
            name = raw_name if raw_name and raw_name != "." else None
            raw_strand = fields[5].strip() if len(fields) >= 6 else ""
            strand = raw_strand if raw_strand else None

            base_id = name if name is not None else f"{chrom}:{start}-{end}"
            locus_id = base_id
            if locus_id in seen_ids:
                if name is None and strand in {"+", "-"}:
                    candidate = f"{chrom}:{start}-{end}:{strand}"
                    if candidate not in seen_ids:
                        locus_id = candidate
                if locus_id in seen_ids:
                    suffix = 1
                    while f"{base_id}_{suffix}" in seen_ids:
                        suffix += 1
                    locus_id = f"{base_id}_{suffix}"
            seen_ids.add(locus_id)

            records.append(
                {
                    "chrom": chrom,
                    "start": start,
                    "end": end,
                    "name": locus_id,
                    "strand": strand,
                }
            )
    return records


def _iter_fasta_records(fasta_path: Path) -> Iterator[tuple[str, str]]:
    if not fasta_path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {fasta_path}")

    seen_names: set[str] = set()
    current_name: str | None = None
    chunks: list[str] = []
    with _open_text_auto(fasta_path) as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith(">"):
                if current_name is not None:
                    yield current_name, "".join(chunks)
                header = stripped[1:].strip()
                name = header.split()[0] if header else ""
                if not name:
                    raise ValueError(f"Empty contig name in FASTA header: {fasta_path}")
                if name in seen_names:
                    raise ValueError(f"Duplicate contig name {name!r} in FASTA: {fasta_path}")
                seen_names.add(name)
                current_name = name
                chunks = []
            else:
                if current_name is None:
                    raise ValueError(f"FASTA sequence data before header line: {fasta_path}")
                chunks.append("".join(stripped.split()))
    if current_name is None:
        raise ValueError(f"FASTA file contains no contigs: {fasta_path}")
    yield current_name, "".join(chunks)


def parse_fasta_file(fasta_path: Path | str) -> list[tuple[str, str]]:
    """Read a plain or gzipped FASTA file into `(locus_id, sequence)` tuples."""
    return list(_iter_fasta_records(Path(fasta_path)))


def _load_fai(fai_path: Path) -> dict[str, _FaiEntry]:
    entries: dict[str, _FaiEntry] = {}
    with fai_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                raise ValueError(f"Malformed .fai line {line_no} in {fai_path}")
            name = parts[0].strip()
            if not name or name in entries:
                raise ValueError(f"Invalid or duplicate contig {name!r} in {fai_path}")
            length = int(parts[1])
            offset = int(parts[2])
            line_bases = int(parts[3])
            line_width = int(parts[4])
            if length < 0 or offset < 0 or line_bases < 0 or line_width < 0:
                raise ValueError(f"Negative values in .fai line {line_no} of {fai_path}")
            if length > 0 and (line_bases == 0 or line_width < line_bases):
                raise ValueError(f"Invalid line geometry in .fai line {line_no} of {fai_path}")
            entries[name] = _FaiEntry(
                name=name,
                length=length,
                offset=offset,
                line_bases=line_bases,
                line_width=line_width,
            )
    if not entries:
        raise ValueError(f"Empty .fai index: {fai_path}")
    return entries


def _slice_fai(fh, entry: _FaiEntry, start: int, end: int) -> str:
    if start < 0 or end < start or end > entry.length:
        raise ValueError(
            f"Slice [{start}, {end}) out of bounds for contig {entry.name!r} of length {entry.length}"
        )
    if start == end:
        return ""
    start_row, start_col = divmod(start, entry.line_bases)
    end_row, end_col = divmod(end - 1, entry.line_bases)
    byte_start = entry.offset + start_row * entry.line_width + start_col
    byte_end = entry.offset + end_row * entry.line_width + end_col + 1
    fh.seek(byte_start)
    raw = fh.read(byte_end - byte_start)
    seq = raw.replace(b"\n", b"").replace(b"\r", b"").decode("ascii")
    if len(seq) != end - start:
        raise ValueError(
            f"FASTA index slice length mismatch for {entry.name!r} [{start}, {end}): "
            f"expected {end - start}, got {len(seq)} (stale .fai?)"
        )
    return seq


def extract_bed_columnar_local(
    bed_path: Path | str,
    fasta_path: Path | str,
    *,
    k: int,
    stranded: bool = False,
) -> tuple[dict[str, bytes | None], list[dict[str, Any]]]:
    """Extract flanked BED loci locally in pure Python into columnar byte buffers."""
    records = parse_bed_file(bed_path)
    fasta_p = Path(fasta_path)
    if not fasta_p.is_file():
        raise FileNotFoundError(f"FASTA file not found: {fasta_p}")

    locus_meta = [
        {
            "locus_id": rec["name"],
            "chrom": rec["chrom"],
            "start": rec["start"],
            "end": rec["end"],
            "strand": rec["strand"],
            "seq_len": rec["end"] - rec["start"],
        }
        for rec in records
    ]
    n = len(records)
    if n == 0:
        return (
            {
                "sequences": b"",
                "seq_offsets": np.zeros(1, dtype="<u8").tobytes(),
                "plus_starts": b"",
                "plus_ends": b"",
                "minus_starts": b"",
                "minus_ends": b"",
                "strand_flags": b"",
                "plus_masks": None,
                "plus_mask_offsets": None,
                "minus_masks": None,
                "minus_mask_offsets": None,
            },
            locus_meta,
        )

    flank = k - 1
    fai_p = Path(str(fasta_p) + ".fai")
    extracted: list[tuple[str, int, int] | None] = [None] * n

    if not _is_gzip_file(fasta_p) and fai_p.is_file():
        fai = _load_fai(fai_p)
        with fasta_p.open("rb") as fh:
            for i, rec in enumerate(records):
                entry = fai.get(rec["chrom"])
                if entry is None:
                    raise ValueError(f"Contig {rec['chrom']!r} not found in FASTA: {fasta_p}")
                if rec["end"] > entry.length:
                    raise ValueError(
                        f"BED interval {rec['chrom']}:{rec['start']}-{rec['end']} "
                        f"exceeds contig length {entry.length}"
                    )
                f_start = max(0, rec["start"] - flank)
                f_end = min(entry.length, rec["end"] + flank)
                seq_slice = _slice_fai(fh, entry, f_start, f_end)
                extracted[i] = (seq_slice, rec["start"] - f_start, rec["end"] - f_start)
    else:
        by_chrom: dict[str, list[int]] = {}
        for i, rec in enumerate(records):
            by_chrom.setdefault(rec["chrom"], []).append(i)
        for chrom, seq in _iter_fasta_records(fasta_p):
            idxs = by_chrom.get(chrom)
            if not idxs:
                continue
            clen = len(seq)
            for i in idxs:
                rec = records[i]
                if rec["end"] > clen:
                    raise ValueError(
                        f"BED interval {chrom}:{rec['start']}-{rec['end']} exceeds contig length {clen}"
                    )
                f_start = max(0, rec["start"] - flank)
                f_end = min(clen, rec["end"] + flank)
                extracted[i] = (seq[f_start:f_end], rec["start"] - f_start, rec["end"] - f_start)
        for i, slot in enumerate(extracted):
            if slot is None:
                raise ValueError(f"Contig {records[i]['chrom']!r} not found in FASTA: {fasta_p}")

    seq_bytes_list: list[bytes] = []
    offs = np.empty(n, dtype="<u4")
    off_ends = np.empty(n, dtype="<u4")
    strand_flags = np.empty(n, dtype=np.uint8)
    for i, rec in enumerate(records):
        slot = extracted[i]
        assert slot is not None
        seq_slice, off, off_end = slot
        seq_bytes_list.append(seq_slice.encode("ascii", errors="replace"))
        offs[i] = off
        off_ends[i] = off_end
        qp = not (stranded and rec["strand"] == "-")
        qm = not (stranded and rec["strand"] == "+")
        strand_flags[i] = (1 if qp else 0) | (2 if qm else 0)

    seq_lens = np.fromiter((len(b) for b in seq_bytes_list), dtype=np.uint64, count=n)
    seq_offsets = np.empty(n + 1, dtype="<u8")
    seq_offsets[0] = 0
    np.cumsum(seq_lens, out=seq_offsets[1:])

    columnar: dict[str, bytes | None] = {
        "sequences": b"".join(seq_bytes_list),
        "seq_offsets": seq_offsets.tobytes(),
        "plus_starts": offs.tobytes(),
        "plus_ends": off_ends.tobytes(),
        "minus_starts": offs.tobytes(),
        "minus_ends": off_ends.tobytes(),
        "strand_flags": strand_flags.tobytes(),
        "plus_masks": None,
        "plus_mask_offsets": None,
        "minus_masks": None,
        "minus_mask_offsets": None,
    }
    return columnar, locus_meta
