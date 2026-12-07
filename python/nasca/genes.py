"""Compact GENCODE GTF -> canonical TSS gene index and fast in-memory lookup."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import gzip
import heapq
import os
from pathlib import Path
import re
import tempfile
from typing import Any

from nasca.fasta import _load_fai_index, _open_text_auto

GENE_INDEX_HEADER_V1 = "#nasca_genes_v1"
GENE_INDEX_HEADER_V2 = "#nasca_genes_v2"
GENE_INDEX_HEADER = GENE_INDEX_HEADER_V2
GENE_INDEX_COLUMNS_V1 = (
    "gene_id",
    "symbol",
    "biotype",
    "chrom",
    "tss",
    "strand",
    "start",
    "end",
    "transcript_id",
)
GENE_INDEX_COLUMNS_V2 = (
    *GENE_INDEX_COLUMNS_V1,
    "cds_start",
    "cds_end",
    "exons",
    "alt_tss",
)
GENE_INDEX_COLUMNS = GENE_INDEX_COLUMNS_V2

_ATTR_RE = re.compile(r'([A-Za-z0-9_]+)\s+"([^"]*)"')
_TX_ID_RE = re.compile(r'transcript_id\s+"([^"]+)"')
_MAX_ALT_TSS = 32

_BIOTYPE_PRIORITY: dict[str, int] = {
    "protein_coding": 0,
    "lncRNA": 1,
    "lincRNA": 1,
    "antisense": 1,
    "miRNA": 2,
    "snRNA": 2,
    "snoRNA": 2,
    "rRNA": 2,
    "misc_RNA": 2,
    "scaRNA": 2,
}


@dataclass(frozen=True)
class GeneRecord:
    """Canonical TSS, span, and exon/CDS model metadata for one gene (0-based half-open)."""

    gene_id: str
    symbol: str
    biotype: str
    chrom: str
    tss: int
    strand: str
    start: int
    end: int
    transcript_id: str
    cds_start: int | None = None
    cds_end: int | None = None
    exons: tuple[tuple[int, int], ...] = ()
    alt_tss: tuple[int, ...] = ()

    @property
    def tx_start(self) -> int:
        return self.exons[0][0] if self.exons else self.start

    @property
    def tx_end(self) -> int:
        return self.exons[-1][1] if self.exons else self.end

    def to_dict(
        self,
        *,
        include_model: bool = False,
        region_start: int | None = None,
        region_end: int | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "gene_id": self.gene_id,
            "symbol": self.symbol,
            "biotype": self.biotype,
            "chrom": self.chrom,
            "tss": self.tss,
            "strand": self.strand,
            "start": self.start,
            "end": self.end,
            "transcript_id": self.transcript_id,
        }
        if include_model:
            if region_start is not None and region_end is not None:
                exons = [[s, e] for s, e in self.exons if e > region_start and s < region_end]
                alt_tss = [p for p in self.alt_tss if region_start <= p < region_end]
            else:
                exons = [[s, e] for s, e in self.exons]
                alt_tss = list(self.alt_tss)
            out["tx_start"] = self.tx_start
            out["tx_end"] = self.tx_end
            out["cds_start"] = self.cds_start
            out["cds_end"] = self.cds_end
            out["exons"] = exons
            out["alt_tss"] = alt_tss
        return out


def _strip_version(identifier: str) -> str:
    base, dot, ver = identifier.partition(".")
    if dot and ver.isdigit():
        return base
    return identifier


def _biotype_rank(biotype: str) -> int:
    return _BIOTYPE_PRIORITY.get(biotype, 3)


def _parse_gtf_attributes(raw_attrs: str) -> tuple[dict[str, str], set[str]]:
    """Parse GTF attribute column, collecting repeated `tag` values into a set."""
    attrs: dict[str, str] = {}
    tags: set[str] = set()
    for key, val in _ATTR_RE.findall(raw_attrs):
        if key == "tag":
            tags.add(val)
        elif key not in attrs:
            attrs[key] = val
    return attrs, tags


def _transcript_priority(tags: set[str]) -> int:
    if "MANE_Select" in tags:
        return 0
    if "Ensembl_canonical" in tags:
        return 1
    if "appris_principal_1" in tags:
        return 2
    if any(t.startswith("appris_principal") for t in tags):
        return 3
    if "basic" in tags:
        return 4
    return 5


def build_gene_index_from_gtf(
    gtf_path: Path | str,
    out_path: Path | str,
    *,
    fasta_path: Path | str | None = None,
) -> dict[str, Any]:
    """Compile a GENCODE/Ensembl `.gtf` or `.gtf.gz` into a compact `.genes.tsv.gz` TSS index.

    For each gene, selects a single canonical representative transcript TSS using priority:
    `MANE_Select` > `Ensembl_canonical` > `appris_principal_1` > `appris_principal_*` > `basic`
    > longest transcript (falling back to the `gene` feature if no `transcript` rows exist).
    Coordinates are stored as 0-based half-open `[start, end)` with 0-based `tss`
    (`start` on `+`, `end - 1` on `-`).
    """
    gtf_p = Path(gtf_path)
    if not gtf_p.is_file():
        raise FileNotFoundError(f"GTF annotation file not found: {gtf_p}")

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    valid_contigs: set[str] | None = None
    if fasta_path is not None:
        fa_p = Path(fasta_path)
        fai_p = fa_p if fa_p.suffix == ".fai" else Path(str(fa_p) + ".fai")
        if not fai_p.is_file():
            raise FileNotFoundError(f"FASTA index (.fai) not found: {fai_p}")
        valid_contigs = {e.name for e in _load_fai_index(fai_p)}

    # Per-gene fallback metadata from `gene` rows:
    # gene_id -> (symbol, biotype, chrom, strand, start0, end0)
    gene_rows: dict[str, tuple[str, str, str, str, int, int]] = {}
    # Best canonical transcript per gene:
    # gene_id -> (prio, -span, tx_id, tss0, start0, end0, symbol, biotype, chrom, strand)
    best_tx: dict[str, tuple[int, int, str, int, int, int, str, str, str, str]] = {}
    # Deduplicated alternative TSS positions from GENCODE basic / principal transcripts per gene
    basic_tss_by_gene: dict[str, set[int]] = {}
    all_tss_by_gene: dict[str, set[int]] = {}

    # Pass 1: select canonical transcript and collect alternative TSS positions per gene.
    with _open_text_auto(gtf_p) as fh:
        for raw_line in fh:
            if not raw_line or raw_line.startswith("#"):
                continue
            parts = raw_line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            feature = parts[2]
            if feature != "gene" and feature != "transcript":
                continue

            chrom = parts[0].strip()
            if valid_contigs is not None and chrom not in valid_contigs:
                continue
            strand = parts[6].strip()
            if strand not in ("+", "-"):
                continue

            try:
                start1 = int(parts[3])
                end1 = int(parts[4])
            except ValueError:
                continue
            if start1 < 1 or end1 < start1:
                continue

            start0 = start1 - 1
            end0 = end1
            attrs, tags = _parse_gtf_attributes(parts[8])
            gene_id = attrs.get("gene_id", "").strip()
            if not gene_id:
                continue
            symbol = (attrs.get("gene_name") or gene_id).strip()
            biotype = (
                attrs.get("gene_type") or attrs.get("gene_biotype") or "unknown"
            ).strip()

            if feature == "gene":
                gene_rows[gene_id] = (symbol, biotype, chrom, strand, start0, end0)
                continue

            tx_id = (attrs.get("transcript_id") or "").strip()
            tss0 = start0 if strand == "+" else end0 - 1
            prio = _transcript_priority(tags)
            span = end0 - start0
            all_tss_by_gene.setdefault(gene_id, set()).add(tss0)
            if prio <= 4:
                basic_tss_by_gene.setdefault(gene_id, set()).add(tss0)
            candidate = (prio, -span, tx_id, tss0, start0, end0, symbol, biotype, chrom, strand)
            prev = best_tx.get(gene_id)
            if prev is None or candidate[:3] < prev[:3]:
                best_tx[gene_id] = candidate

    # Pass 2: stream exon & CDS intervals ONLY for selected canonical transcripts.
    canonical_tx_ids = {tinfo[2] for tinfo in best_tx.values() if tinfo[2]}
    tx_exons: dict[str, list[tuple[int, int]]] = {}
    tx_cds: dict[str, list[int]] = {}  # tx_id -> [min_cds_start, max_cds_end]

    if canonical_tx_ids:
        with _open_text_auto(gtf_p) as fh:
            for raw_line in fh:
                if not raw_line or raw_line.startswith("#"):
                    continue
                parts = raw_line.rstrip("\r\n").split("\t")
                if len(parts) < 9:
                    continue
                feature = parts[2]
                if feature != "exon" and feature != "CDS":
                    continue
                chrom = parts[0].strip()
                if valid_contigs is not None and chrom not in valid_contigs:
                    continue
                m = _TX_ID_RE.search(parts[8])
                if m is None:
                    continue
                tx_id = m.group(1)
                if tx_id not in canonical_tx_ids:
                    continue
                try:
                    start1 = int(parts[3])
                    end1 = int(parts[4])
                except ValueError:
                    continue
                if start1 < 1 or end1 < start1:
                    continue
                start0 = start1 - 1
                end0 = end1
                if feature == "exon":
                    tx_exons.setdefault(tx_id, []).append((start0, end0))
                else:
                    bounds = tx_cds.get(tx_id)
                    if bounds is None:
                        tx_cds[tx_id] = [start0, end0]
                    else:
                        if start0 < bounds[0]:
                            bounds[0] = start0
                        if end0 > bounds[1]:
                            bounds[1] = end0

    def _merge_exons(raw_exons: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
        if not raw_exons:
            return ()
        sorted_ex = sorted(raw_exons)
        merged: list[tuple[int, int]] = [sorted_ex[0]]
        for s, e in sorted_ex[1:]:
            ps, pe = merged[-1]
            if s <= pe:
                merged[-1] = (ps, max(pe, e))
            else:
                merged.append((s, e))
        return tuple(merged)

    records: list[GeneRecord] = []
    all_gene_ids = set(gene_rows.keys()) | set(best_tx.keys())
    for gid in all_gene_ids:
        ginfo = gene_rows.get(gid)
        tinfo = best_tx.get(gid)
        if tinfo is not None:
            _, _, tx_id, tss0, tx_start, tx_end, t_sym, t_bio, t_chrom, t_strand = tinfo
            if ginfo is not None:
                sym, bio, chrom, strand, g_start, g_end = ginfo
            else:
                sym, bio, chrom, strand, g_start, g_end = t_sym, t_bio, t_chrom, t_strand, tx_start, tx_end
            exons = _merge_exons(tx_exons.get(tx_id, []))
            if not exons and tx_end > tx_start:
                exons = ((tx_start, tx_end),)
            cds_bounds = tx_cds.get(tx_id)
            cds_start = cds_bounds[0] if cds_bounds is not None else None
            cds_end = cds_bounds[1] if cds_bounds is not None else None
            alt_pool = (basic_tss_by_gene.get(gid) or all_tss_by_gene.get(gid) or set()) - {tss0}
            if len(alt_pool) > _MAX_ALT_TSS:
                alt_sorted = tuple(sorted(sorted(alt_pool, key=lambda p: (abs(p - tss0), p))[:_MAX_ALT_TSS]))
            else:
                alt_sorted = tuple(sorted(alt_pool))
            records.append(
                GeneRecord(
                    gene_id=gid,
                    symbol=sym,
                    biotype=bio,
                    chrom=chrom,
                    tss=tss0,
                    strand=strand,
                    start=g_start,
                    end=g_end,
                    transcript_id=tx_id,
                    cds_start=cds_start,
                    cds_end=cds_end,
                    exons=exons,
                    alt_tss=alt_sorted,
                )
            )
        elif ginfo is not None:
            sym, bio, chrom, strand, g_start, g_end = ginfo
            tss0 = g_start if strand == "+" else g_end - 1
            records.append(
                GeneRecord(
                    gene_id=gid,
                    symbol=sym,
                    biotype=bio,
                    chrom=chrom,
                    tss=tss0,
                    strand=strand,
                    start=g_start,
                    end=g_end,
                    transcript_id="",
                    exons=((g_start, g_end),) if g_end > g_start else (),
                )
            )

    records.sort(key=lambda r: (r.chrom, r.tss, r.start, r.symbol, r.gene_id))

    # Write atomically via sibling temp file.
    fd, tmp_name = tempfile.mkstemp(dir=out_p.parent, prefix=".nasca_genes_", suffix=".tmp")
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        with gzip.open(tmp_p, "wt", encoding="utf-8", compresslevel=6) as out_fh:
            out_fh.write(GENE_INDEX_HEADER_V2 + "\n")
            out_fh.write("\t".join(GENE_INDEX_COLUMNS_V2) + "\n")
            for rec in records:
                cds_s = "" if rec.cds_start is None else str(rec.cds_start)
                cds_e = "" if rec.cds_end is None else str(rec.cds_end)
                ex_str = ",".join(f"{s}-{e}" for s, e in rec.exons)
                alt_str = ",".join(str(p) for p in rec.alt_tss)
                out_fh.write(
                    f"{rec.gene_id}\t{rec.symbol}\t{rec.biotype}\t{rec.chrom}\t"
                    f"{rec.tss}\t{rec.strand}\t{rec.start}\t{rec.end}\t{rec.transcript_id}\t"
                    f"{cds_s}\t{cds_e}\t{ex_str}\t{alt_str}\n"
                )
        os.chmod(tmp_p, 0o644)
        os.replace(tmp_p, out_p)
    except Exception:
        tmp_p.unlink(missing_ok=True)
        raise

    n_protein_coding = sum(1 for r in records if r.biotype == "protein_coding")
    n_exons = sum(len(r.exons) for r in records)
    return {
        "out_path": str(out_p),
        "n_genes": len(records),
        "n_protein_coding": n_protein_coding,
        "n_exons": n_exons,
        "out_bytes": out_p.stat().st_size,
    }


class GeneAnnotationIndex:
    """In-memory gene/TSS index supporting sub-millisecond symbol search and region overlap."""

    def __init__(self, path: Path | str) -> None:
        idx_p = Path(path)
        if not idx_p.is_file():
            raise FileNotFoundError(f"Gene annotation index not found: {idx_p}")
        self.path = idx_p

        records: list[GeneRecord] = []
        with _open_text_auto(idx_p) as fh:
            first = fh.readline().strip()
            if first == GENE_INDEX_HEADER_V1:
                version = 1
                expected_cols = GENE_INDEX_COLUMNS_V1
            elif first == GENE_INDEX_HEADER_V2:
                version = 2
                expected_cols = GENE_INDEX_COLUMNS_V2
            else:
                raise ValueError(
                    f"Invalid gene annotation index header in {idx_p}: expected {GENE_INDEX_HEADER_V1!r} "
                    f"or {GENE_INDEX_HEADER_V2!r}, got {first!r}"
                )
            header_cols = fh.readline().rstrip("\r\n").split("\t")
            if tuple(header_cols) != expected_cols:
                raise ValueError(f"Unexpected columns in gene annotation index {idx_p}: {header_cols!r}")
            min_cols = 13 if version == 2 else 9
            for line_no, raw_line in enumerate(fh, start=3):
                line = raw_line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < min_cols:
                    raise ValueError(f"Malformed gene index line {line_no} in {idx_p}")
                cds_start: int | None = None
                cds_end: int | None = None
                exons: tuple[tuple[int, int], ...] = ()
                alt_tss: tuple[int, ...] = ()
                if version == 2:
                    if parts[9] and parts[10]:
                        cds_start = int(parts[9])
                        cds_end = int(parts[10])
                    if parts[11]:
                        ex_list: list[tuple[int, int]] = []
                        for tok in parts[11].split(","):
                            a, _, b = tok.partition("-")
                            ex_list.append((int(a), int(b)))
                        exons = tuple(ex_list)
                    if parts[12]:
                        alt_tss = tuple(int(tok) for tok in parts[12].split(","))
                records.append(
                    GeneRecord(
                        gene_id=parts[0],
                        symbol=parts[1],
                        biotype=parts[2],
                        chrom=parts[3],
                        tss=int(parts[4]),
                        strand=parts[5],
                        start=int(parts[6]),
                        end=int(parts[7]),
                        transcript_id=parts[8],
                        cds_start=cds_start,
                        cds_end=cds_end,
                        exons=exons,
                        alt_tss=alt_tss,
                    )
                )

        self.records: list[GeneRecord] = records
        self._sym_lower: list[str] = [r.symbol.lower() for r in records]
        self._id_lower: list[str] = [_strip_version(r.gene_id).lower() for r in records]
        self._biotype_ranks: list[int] = [_biotype_rank(r.biotype) for r in records]

        # Build per-chrom sorted start arrays + prefix max end for fast interval overlap.
        grouped: dict[str, list[GeneRecord]] = {}
        for rec in records:
            grouped.setdefault(rec.chrom, []).append(rec)

        self._by_chrom: dict[str, tuple[list[int], list[int], list[GeneRecord]]] = {}
        for chrom, recs in grouped.items():
            recs.sort(key=lambda r: (r.start, r.tss, r.symbol))
            starts = [r.start for r in recs]
            prefix_max_end: list[int] = []
            cur_max = 0
            for r in recs:
                if r.end > cur_max:
                    cur_max = r.end
                prefix_max_end.append(cur_max)
            self._by_chrom[chrom] = (starts, prefix_max_end, recs)

    def __len__(self) -> int:
        return len(self.records)

    def search(self, query: str, *, limit: int = 15) -> list[dict[str, Any]]:
        """Search genes by symbol or Ensembl gene ID with relevance & biotype ranking."""
        q = query.strip().lower()
        if not q or limit <= 0:
            return []
        q_stripped = _strip_version(q)
        allow_substring = len(q) >= 2

        scored: list[tuple[int, int, int, str, str, int, GeneRecord]] = []
        for idx, rec in enumerate(self.records):
            sym = self._sym_lower[idx]
            gid = self._id_lower[idx]
            tier: int | None = None
            if sym == q:
                tier = 0
            elif sym.startswith(q):
                tier = 1
            elif gid == q_stripped:
                tier = 2
            elif gid.startswith(q_stripped):
                tier = 3
            elif allow_substring and q in sym:
                tier = 4

            if tier is not None:
                scored.append(
                    (tier, self._biotype_ranks[idx], len(sym), sym, rec.chrom, rec.tss, rec)
                )

        top = heapq.nsmallest(limit, scored, key=lambda item: item[:6])
        return [item[6].to_dict() for item in top]

    def query_region(
        self,
        chrom: str,
        start: int,
        end: int,
        *,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Return genes overlapping `[start, end)` on `chrom`, prioritizing genes with TSS inside."""
        if start < 0 or end < start:
            raise ValueError(f"Invalid genomic region [{start}, {end})")
        if limit <= 0 or start == end:
            return []
        bucket = self._by_chrom.get(chrom.strip())
        if bucket is None:
            return []

        starts, prefix_max_end, recs = bucket
        # Only records with rec.start < end can overlap [start, end).
        hi = bisect_right(starts, end - 1)
        mid = (start + end) // 2
        hits: list[tuple[int, int, int, int, str, GeneRecord]] = []
        for i in range(hi - 1, -1, -1):
            if prefix_max_end[i] <= start:
                break
            rec = recs[i]
            if rec.end > start:
                tss_inside = 0 if (start <= rec.tss < end) else 1
                alt_inside = 0 if any(start <= p < end for p in rec.alt_tss) else 1
                hits.append(
                    (
                        tss_inside,
                        alt_inside,
                        _biotype_rank(rec.biotype),
                        abs(rec.tss - mid),
                        rec.symbol,
                        rec,
                    )
                )

        top = heapq.nsmallest(limit, hits, key=lambda item: item[:5])
        return [
            item[5].to_dict(include_model=True, region_start=start, region_end=end)
            for item in top
        ]
