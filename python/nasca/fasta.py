"""FASTA and BED+FASTA locus extraction with boundary extension, soft-masking, and `.nmap` masks."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from nasca._core import PreparedLoci, PyMappabilityReader, extract_bed_loci_from_fasta
from nasca.config import MAX_K, MIN_K, _validate_int_range


@dataclass(frozen=True)
class _FastaContigEntry:
    name: str
    length: int
    offset: int
    line_bases: int
    line_width: int


@dataclass(frozen=True)
class _BedRecord:
    idx: int
    locus_id: str
    chrom: str
    start: int
    end: int
    name: str | None
    score: str | None
    strand: str | None


def _is_gzip_file(path: Path) -> bool:
    with path.open("rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def _open_text_auto(path: Path):
    if _is_gzip_file(path):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _parse_raw_sequences(
    sequences: str | Sequence[str] | Sequence[tuple[str, str]],
) -> list[tuple[str, str]]:
    if isinstance(sequences, bytes):
        raise ValueError("sequences must be a str or sequence of strings / (id, seq) pairs")
    items: Sequence[str] | Sequence[tuple[str, str]]
    if isinstance(sequences, str):
        items = [sequences]
    else:
        items = sequences

    parsed: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if isinstance(item, str):
            locus_id = f"locus_{idx}"
            seq = "".join(item.split())
        elif isinstance(item, tuple) and len(item) == 2:
            raw_id, raw_seq = item
            if not isinstance(raw_id, str) or not isinstance(raw_seq, str):
                raise ValueError(f"Sequence tuple at index {idx} must be (str, str)")
            locus_id = raw_id.strip()
            if not locus_id:
                raise ValueError(f"Empty locus_id at index {idx}")
            seq = "".join(raw_seq.split())
        else:
            raise ValueError(
                f"Invalid sequence entry at index {idx}: expected str or (locus_id, seq) tuple"
            )

        if locus_id in seen_ids:
            raise ValueError(f"Duplicate locus_id: {locus_id!r}")
        seen_ids.add(locus_id)
        parsed.append((locus_id, seq))
    return parsed


def _empty_prepared_loci(k: int, mask_softmasked: bool) -> PreparedLoci:
    return PreparedLoci.from_columnar(
        b"",
        np.zeros(1, dtype="<u8").tobytes(),
        b"",
        b"",
        b"",
        b"",
        b"",
        mask_softmasked=mask_softmasked,
        k=k,
    )


def prepare_loci_from_sequences(
    sequences: str | Sequence[str] | Sequence[tuple[str, str]],
    k: int,
    mask_softmasked: bool = False,
) -> tuple[PreparedLoci, list[dict[str, Any]]]:
    """Build an opaque `PreparedLoci` batch from raw DNA strings or `(locus_id, seq)` pairs."""
    _validate_int_range(k, "k", MIN_K, MAX_K)
    parsed = _parse_raw_sequences(sequences)
    n = len(parsed)
    locus_meta = [{"locus_id": lid, "seq_len": len(seq)} for lid, seq in parsed]
    if n == 0:
        return _empty_prepared_loci(k, mask_softmasked), locus_meta

    seq_bytes_list = [seq.encode("ascii", errors="replace") for _, seq in parsed]
    seq_lens = np.fromiter((len(b) for b in seq_bytes_list), dtype=np.uint64, count=n)
    seq_offsets = np.empty(n + 1, dtype="<u8")
    seq_offsets[0] = 0
    np.cumsum(seq_lens, out=seq_offsets[1:])
    sequences_buf = b"".join(seq_bytes_list)

    has_kmer = seq_lens >= k
    plus_starts = np.zeros(n, dtype="<u4")
    plus_ends = np.where(has_kmer, seq_lens - k + 1, 0).astype("<u4")
    minus_starts = np.where(has_kmer, k - 1, 0).astype("<u4")
    minus_ends = np.where(has_kmer, seq_lens, 0).astype("<u4")
    strand_flags = np.full(n, 0b11, dtype=np.uint8)

    prepared = PreparedLoci.from_columnar(
        sequences_buf,
        seq_offsets.tobytes(),
        plus_starts.tobytes(),
        plus_ends.tobytes(),
        minus_starts.tobytes(),
        minus_ends.tobytes(),
        strand_flags.tobytes(),
        mask_softmasked=mask_softmasked,
        k=k,
    )
    return prepared, locus_meta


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


def prepare_loci_from_fasta(
    fasta_path: Path | str,
    k: int,
    mask_softmasked: bool = False,
) -> tuple[PreparedLoci, list[dict[str, Any]]]:
    """Load an opaque `PreparedLoci` batch from a plain or gzipped FASTA file."""
    _validate_int_range(k, "k", MIN_K, MAX_K)
    records = list(_iter_fasta_records(Path(fasta_path)))
    return prepare_loci_from_sequences(records, k=k, mask_softmasked=mask_softmasked)


def _load_fai_index(fai_path: Path) -> list[_FastaContigEntry]:
    entries: list[_FastaContigEntry] = []
    seen: set[str] = set()
    with fai_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 5:
                raise ValueError(f"Malformed .fai line {line_no} in {fai_path}")
            name = parts[0].strip()
            if not name or name in seen:
                raise ValueError(f"Invalid or duplicate contig {name!r} in {fai_path}")
            seen.add(name)
            length = int(parts[1])
            offset = int(parts[2])
            line_bases = int(parts[3])
            line_width = int(parts[4])
            if length < 0 or offset < 0 or line_bases < 0 or line_width < 0:
                raise ValueError(f"Negative values in .fai line {line_no} of {fai_path}")
            if length > 0 and (line_bases == 0 or line_width < line_bases):
                raise ValueError(f"Invalid line geometry in .fai line {line_no} of {fai_path}")
            entries.append(
                _FastaContigEntry(
                    name=name,
                    length=length,
                    offset=offset,
                    line_bases=line_bases,
                    line_width=line_width,
                )
            )
    if not entries:
        raise ValueError(f"Empty .fai index: {fai_path}")
    return entries


def _slice_fasta_entry(fh, entry: _FastaContigEntry, start: int, end: int) -> str:
    if start < 0 or end < start or end > entry.length:
        raise ValueError(
            f"Slice [{start}, {end}) out of bounds for contig {entry.name!r} of length {entry.length}"
        )
    if start == end:
        return ""

    lb = entry.line_bases
    lw = entry.line_width
    start_row, start_col = divmod(start, lb)
    end_row, end_col = divmod(end - 1, lb)
    byte_start = entry.offset + start_row * lw + start_col
    byte_end = entry.offset + end_row * lw + end_col + 1
    fh.seek(byte_start)
    raw = fh.read(byte_end - byte_start)
    seq = raw.replace(b"\n", b"").replace(b"\r", b"").decode("ascii")
    if len(seq) != end - start:
        raise ValueError(
            f"FASTA index slice length mismatch for {entry.name!r} [{start}, {end}): "
            f"expected {end - start}, got {len(seq)} (stale .fai?)"
        )
    return seq


def _parse_bed(bed_path: Path) -> list[_BedRecord]:
    if not bed_path.is_file():
        raise FileNotFoundError(f"BED file not found: {bed_path}")

    records: list[_BedRecord] = []
    seen_ids: set[str] = set()

    with _open_text_auto(bed_path) as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("track ") or line.startswith("browser "):
                continue
            fields = line.split("\t") if "\t" in line else line.split()
            if len(fields) < 3:
                raise ValueError(
                    f"BED line {line_no} in {bed_path} has fewer than 3 columns: {raw_line!r}"
                )
            chrom = fields[0].strip()
            if not chrom:
                raise ValueError(f"Empty chrom on BED line {line_no} in {bed_path}")
            try:
                start = int(fields[1])
                end = int(fields[2])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid BED coordinates on line {line_no} in {bed_path}: {fields[1:3]!r}"
                ) from exc
            if start < 0 or end < start:
                raise ValueError(
                    f"Invalid BED interval [{start}, {end}) on line {line_no} in {bed_path}"
                )

            raw_name = fields[3].strip() if len(fields) >= 4 else ""
            name = raw_name if raw_name and raw_name != "." else None
            raw_score = fields[4].strip() if len(fields) >= 5 else ""
            score = raw_score if raw_score and raw_score != "." else None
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
                _BedRecord(
                    idx=len(records),
                    locus_id=locus_id,
                    chrom=chrom,
                    start=start,
                    end=end,
                    name=name,
                    score=score,
                    strand=strand,
                )
            )

    return records


def _bed_strand_flags(rec: _BedRecord, stranded: bool) -> tuple[bool, bool]:
    if stranded and rec.strand == "+":
        return True, False
    if stranded and rec.strand == "-":
        return False, True
    return True, True


def _batch_nmap_masks(
    reader: PyMappabilityReader | None,
    records: list[_BedRecord],
    flags: list[tuple[bool, bool]],
) -> tuple[tuple[bytes, bytes] | None, tuple[bytes, bytes] | None]:
    if reader is None or not records:
        return None, None

    plus_pair: tuple[bytes, bytes] | None = None
    if any(qp for qp, _ in flags):
        plus_reqs = [
            (rec.chrom, rec.start, rec.end, True) if qp else (rec.chrom, rec.start, rec.start, True)
            for rec, (qp, _) in zip(records, flags)
        ]
        plus_pair = reader.masked_positions_batch(plus_reqs)

    minus_pair: tuple[bytes, bytes] | None = None
    if any(qm for _, qm in flags):
        minus_reqs = [
            (rec.chrom, rec.start, rec.end, False) if qm else (rec.chrom, rec.start, rec.start, False)
            for rec, (_, qm) in zip(records, flags)
        ]
        minus_pair = reader.masked_positions_batch(minus_reqs)

    return plus_pair, minus_pair


def _open_mappability_reader(
    mappability_path: Path | str | None,
    k: int,
) -> PyMappabilityReader | None:
    if mappability_path is None:
        return None
    nmap_p = Path(mappability_path)
    if not nmap_p.is_file():
        raise FileNotFoundError(f"Mappability file not found: {nmap_p}")
    reader = PyMappabilityReader(str(nmap_p))
    nmap_k = int(reader.header()["k"])
    if nmap_k != k:
        raise ValueError(f"Mappability k={nmap_k} does not match query k={k}")
    return reader


def _build_bed_meta(rec: _BedRecord) -> dict[str, Any]:
    return {
        "locus_id": rec.locus_id,
        "chrom": rec.chrom,
        "start": rec.start,
        "end": rec.end,
        "strand": rec.strand,
        "seq_len": rec.end - rec.start,
    }


def _extract_indexed_bed_slices(
    fasta_p: Path,
    entries: list[_FastaContigEntry],
    records: list[_BedRecord],
    k: int,
    reader: PyMappabilityReader | None,
) -> list[tuple[str, int, int]]:
    entry_by_name = {e.name: e for e in entries}

    if reader is not None:
        reader.validate_contigs([(e.name, e.length) for e in entries])

    for rec in records:
        entry = entry_by_name.get(rec.chrom)
        if entry is None:
            raise ValueError(f"Contig {rec.chrom!r} from BED not found in FASTA: {fasta_p}")
        if rec.end > entry.length:
            raise ValueError(
                f"BED interval {rec.chrom}:{rec.start}-{rec.end} exceeds contig length {entry.length}"
            )

    if not records:
        return []

    extracted_slices: list[tuple[str, int, int]] = []
    with fasta_p.open("rb") as fh:
        for rec in records:
            entry = entry_by_name[rec.chrom]
            fetch_start = max(0, rec.start - (k - 1))
            fetch_end = min(entry.length, rec.end + (k - 1))
            seq_slice = _slice_fasta_entry(fh, entry, fetch_start, fetch_end)
            extracted_slices.append(
                (seq_slice, rec.start - fetch_start, rec.end - fetch_start)
            )
    return extracted_slices


def prepare_loci_from_bed(
    bed_path: Path | str,
    fasta_path: Path | str,
    k: int,
    mappability_path: Path | str | None = None,
    stranded: bool = False,
    mask_softmasked: bool = False,
) -> tuple[PreparedLoci, list[dict[str, Any]]]:
    """Build an opaque `PreparedLoci` batch for BED intervals with flank extension and masking."""
    _validate_int_range(k, "k", MIN_K, MAX_K)
    bed_p = Path(bed_path)
    fasta_p = Path(fasta_path)
    if not fasta_p.is_file():
        raise FileNotFoundError(f"FASTA file not found: {fasta_p}")

    records = _parse_bed(bed_p)
    reader = _open_mappability_reader(mappability_path, k)
    locus_meta = [_build_bed_meta(rec) for rec in records]
    flags = [_bed_strand_flags(rec, stranded) for rec in records]

    fai_p = Path(str(fasta_p) + ".fai")
    if _is_gzip_file(fasta_p) or not fai_p.is_file():
        # Stream .fa.gz or unindexed plain FASTA in compiled Rust (GIL released), applying
        # .nmap validation/masking and softmasking without Python dict/string overhead.
        intervals = [
            (rec.chrom, rec.start, rec.end, qp, qm)
            for rec, (qp, qm) in zip(records, flags)
        ]
        prepared = extract_bed_loci_from_fasta(
            fasta_p,
            intervals,
            k,
            mappability_reader=reader,
            mask_softmasked=mask_softmasked,
        )
        return prepared, locus_meta

    # Plain FASTA with .fai: O(1) random access via .fai + batched .nmap + columnar PreparedLoci.
    entries = _load_fai_index(fai_p)
    extracted_slices = _extract_indexed_bed_slices(fasta_p, entries, records, k, reader)

    n = len(records)
    if n == 0:
        return _empty_prepared_loci(k, mask_softmasked), locus_meta

    seq_bytes_list: list[bytes] = []
    offs = np.empty(n, dtype="<u4")
    off_ends = np.empty(n, dtype="<u4")
    strand_flags = np.empty(n, dtype=np.uint8)

    for i, ((seq_slice, off, off_end), (qp, qm)) in enumerate(zip(extracted_slices, flags)):
        seq_bytes_list.append(seq_slice.encode("ascii", errors="replace"))
        offs[i] = off
        off_ends[i] = off_end
        strand_flags[i] = (1 if qp else 0) | (2 if qm else 0)

    seq_lens = np.fromiter((len(b) for b in seq_bytes_list), dtype=np.uint64, count=n)
    seq_offsets = np.empty(n + 1, dtype="<u8")
    seq_offsets[0] = 0
    np.cumsum(seq_lens, out=seq_offsets[1:])
    sequences_buf = b"".join(seq_bytes_list)

    plus_pair, minus_pair = _batch_nmap_masks(reader, records, flags)
    offs_bytes = offs.tobytes()
    off_ends_bytes = off_ends.tobytes()

    prepared = PreparedLoci.from_columnar(
        sequences_buf,
        seq_offsets.tobytes(),
        offs_bytes,
        off_ends_bytes,
        offs_bytes,
        off_ends_bytes,
        strand_flags.tobytes(),
        plus_masks=plus_pair[0] if plus_pair is not None else None,
        plus_mask_offsets=plus_pair[1] if plus_pair is not None else None,
        minus_masks=minus_pair[0] if minus_pair is not None else None,
        minus_mask_offsets=minus_pair[1] if minus_pair is not None else None,
        mask_softmasked=mask_softmasked,
        k=k,
    )
    return prepared, locus_meta


class HostedGenomeIndex:
    """Persistent server-side reference genome holding cached `.fai` entries and optional `.nmap`."""

    def __init__(
        self,
        genome_id: str,
        fasta_path: Path | str,
        k: int,
        mappability_path: Path | str | None = None,
    ) -> None:
        _validate_int_range(k, "k", MIN_K, MAX_K)
        fasta_p = Path(fasta_path)
        if not fasta_p.is_file():
            raise FileNotFoundError(f"Hosted genome {genome_id!r} FASTA not found: {fasta_p}")
        if _is_gzip_file(fasta_p):
            raise ValueError(
                f"Hosted genome {genome_id!r} FASTA must be uncompressed (.fa + .fai), "
                f"not gzipped: {fasta_p}"
            )
        fai_p = Path(str(fasta_p) + ".fai")
        if not fai_p.is_file():
            raise FileNotFoundError(
                f"Hosted genome {genome_id!r} requires a .fai index alongside FASTA: {fai_p}"
            )

        self.genome_id = genome_id
        self.fasta_path = fasta_p
        self.k = k
        self.entries = _load_fai_index(fai_p)
        self._entry_by_name = {e.name: e for e in self.entries}
        self.mappability_reader = _open_mappability_reader(mappability_path, k)
        if self.mappability_reader is not None:
            self.mappability_reader.validate_contigs([(e.name, e.length) for e in self.entries])

    @property
    def has_mappability(self) -> bool:
        return self.mappability_reader is not None

    @property
    def n_contigs(self) -> int:
        return len(self.entries)

    def contig_length(self, chrom: str) -> int | None:
        """Return contig length in bases for `chrom`, or `None` if absent."""
        entry = self._entry_by_name.get(str(chrom).strip())
        return entry.length if entry is not None else None

    def slice_sequence(
        self,
        chrom: str,
        start: int,
        end: int,
        *,
        max_bp: int = 25_000,
    ) -> str:
        """Return the exact DNA slice `[start, end)` (0-based, half-open) from the `.fai`-indexed FASTA."""
        chrom_clean = str(chrom).strip()
        if not chrom_clean:
            raise ValueError("chrom must be non-empty")
        entry = self._entry_by_name.get(chrom_clean)
        if entry is None:
            raise ValueError(
                f"Contig {chrom_clean!r} not found in hosted genome {self.genome_id!r}"
            )
        if start < 0 or end < start:
            raise ValueError(f"Invalid slice [{start}, {end}) for contig {chrom_clean!r}")
        if end > entry.length:
            raise ValueError(
                f"Slice {chrom_clean}:{start}-{end} exceeds contig length {entry.length}"
            )
        if (end - start) > max_bp:
            raise ValueError(
                f"Sequence slice length ({end - start} bp) exceeds maximum allowed ({max_bp} bp)"
            )
        if start == end:
            return ""
        with self.fasta_path.open("rb") as fh:
            return _slice_fasta_entry(fh, entry, start, end)

    def slice_mappability_runs(
        self,
        chrom: str,
        start: int,
        end: int,
        *,
        max_bp: int = 25_000,
    ) -> tuple[list[list[int]], list[list[int]]] | None:
        """Return relative 0-based half-open `[a, b)` masked runs for `(+ , -)` strands from `.nmap`."""
        if self.mappability_reader is None:
            return None
        chrom_clean = str(chrom).strip()
        entry = self._entry_by_name.get(chrom_clean)
        if entry is None:
            raise ValueError(
                f"Contig {chrom_clean!r} not found in hosted genome {self.genome_id!r}"
            )
        if start < 0 or end < start or end > entry.length:
            raise ValueError(f"Invalid slice [{start}, {end}) for contig {chrom_clean!r}")
        if (end - start) > max_bp:
            raise ValueError(
                f"Slice length ({end - start} bp) exceeds maximum allowed ({max_bp} bp)"
            )
        if start == end:
            return ([], [])

        def _bytes_to_runs(raw: bytes) -> list[list[int]]:
            runs: list[list[int]] = []
            run_start: int | None = None
            for i, b in enumerate(raw):
                if b:
                    if run_start is None:
                        run_start = i
                elif run_start is not None:
                    runs.append([run_start, i])
                    run_start = None
            if run_start is not None:
                runs.append([run_start, len(raw)])
            return runs

        plus_raw = self.mappability_reader.masked_positions_bytes(chrom_clean, start, end, True)
        minus_raw = self.mappability_reader.masked_positions_bytes(chrom_clean, start, end, False)
        return (_bytes_to_runs(plus_raw), _bytes_to_runs(minus_raw))

    def prepare_intervals(
        self,
        intervals: Sequence[dict[str, Any]],
        *,
        use_mappability: bool | None = None,
        stranded: bool = False,
        mask_softmasked: bool = False,
    ) -> tuple[PreparedLoci, list[dict[str, Any]]]:
        """Extract `PreparedLoci` for BED interval dicts using cached `.fai` and `.nmap`."""
        if use_mappability is True and self.mappability_reader is None:
            raise ValueError(
                f"Hosted genome {self.genome_id!r} does not have a configured .nmap mappability sidecar"
            )
        apply_map = self.has_mappability if use_mappability is None else bool(use_mappability)
        reader = self.mappability_reader if apply_map else None

        records: list[_BedRecord] = []
        seen_ids: set[str] = set()
        for idx, iv in enumerate(intervals):
            chrom = str(iv["chrom"]).strip()
            start = int(iv["start"])
            end = int(iv["end"])
            if not chrom:
                raise ValueError(f"Empty chrom at BED interval index {idx}")
            if start < 0 or end < start:
                raise ValueError(f"Invalid BED interval [{start}, {end}) at index {idx}")
            entry = self._entry_by_name.get(chrom)
            if entry is None:
                raise ValueError(
                    f"Contig {chrom!r} not found in hosted genome {self.genome_id!r}"
                )
            if end > entry.length:
                raise ValueError(
                    f"BED interval {chrom}:{start}-{end} exceeds contig length {entry.length}"
                )
            raw_name = iv.get("name")
            name = str(raw_name).strip() if raw_name is not None and str(raw_name).strip() not in {"", "."} else None
            raw_strand = iv.get("strand")
            strand = str(raw_strand).strip() if raw_strand is not None and str(raw_strand).strip() else None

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
                _BedRecord(
                    idx=idx,
                    locus_id=locus_id,
                    chrom=chrom,
                    start=start,
                    end=end,
                    name=name,
                    score=None,
                    strand=strand,
                )
            )

        locus_meta = [_build_bed_meta(rec) for rec in records]
        n = len(records)
        if n == 0:
            return _empty_prepared_loci(self.k, mask_softmasked), locus_meta

        flags = [_bed_strand_flags(rec, stranded) for rec in records]
        extracted_slices: list[tuple[str, int, int]] = []
        with self.fasta_path.open("rb") as fh:
            for rec in records:
                entry = self._entry_by_name[rec.chrom]
                fetch_start = max(0, rec.start - (self.k - 1))
                fetch_end = min(entry.length, rec.end + (self.k - 1))
                seq_slice = _slice_fasta_entry(fh, entry, fetch_start, fetch_end)
                extracted_slices.append(
                    (seq_slice, rec.start - fetch_start, rec.end - fetch_start)
                )

        seq_bytes_list: list[bytes] = []
        offs = np.empty(n, dtype="<u4")
        off_ends = np.empty(n, dtype="<u4")
        strand_flags = np.empty(n, dtype=np.uint8)
        for i, ((seq_slice, off, off_end), (qp, qm)) in enumerate(zip(extracted_slices, flags)):
            seq_bytes_list.append(seq_slice.encode("ascii", errors="replace"))
            offs[i] = off
            off_ends[i] = off_end
            strand_flags[i] = (1 if qp else 0) | (2 if qm else 0)

        seq_lens = np.fromiter((len(b) for b in seq_bytes_list), dtype=np.uint64, count=n)
        seq_offsets = np.empty(n + 1, dtype="<u8")
        seq_offsets[0] = 0
        np.cumsum(seq_lens, out=seq_offsets[1:])
        sequences_buf = b"".join(seq_bytes_list)

        plus_pair, minus_pair = _batch_nmap_masks(reader, records, flags)
        offs_bytes = offs.tobytes()
        off_ends_bytes = off_ends.tobytes()

        prepared = PreparedLoci.from_columnar(
            sequences_buf,
            seq_offsets.tobytes(),
            offs_bytes,
            off_ends_bytes,
            offs_bytes,
            off_ends_bytes,
            strand_flags.tobytes(),
            plus_masks=plus_pair[0] if plus_pair is not None else None,
            plus_mask_offsets=plus_pair[1] if plus_pair is not None else None,
            minus_masks=minus_pair[0] if minus_pair is not None else None,
            minus_mask_offsets=minus_pair[1] if minus_pair is not None else None,
            mask_softmasked=mask_softmasked,
            k=self.k,
        )
        return prepared, locus_meta
