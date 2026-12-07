#!/usr/bin/env python3
"""End-to-end validation and benchmark suite for Nasca on GSE199431.

Verifies Acceptance Criteria 1-4:
1. Full 36-library GSE199431 ingestion, metadata isolation, <10% storage ratio,
   and exact byte-identical query invariance across chunk compaction.
2. Biological enrichment signals (uncapped miRNAs enriched in csRNA-seq_input,
   canonical human promoter TSSs enriched in csRNA-seq, 1-bp TSS profile peak,
   and species specificity across human, mouse SPRET, and green monkey).
3. Alignment concordance (bowtie2 + samtools MAPQ>=20 5' start counts vs Nasca
   --mappability counts and 1-bp TSS profiles, on a self-contained multi-contig
   synthetic genome and optionally on a user-supplied reference genome FASTA).
4. 20,000-peak x 200-bp batch query performance (<15s wall time, <8 GB peak RSS)
   across both the real 36-library GSE199431 corpus and a scaled 500-library DB.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import gzip
import io
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.stats import pearsonr, spearmanr

import nasca._core as core
from nasca.catalog import Catalog
from nasca.query import NascaDB, ProfileResult, QueryResult

_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from conftest import (
    ADAPTER as DEFAULT_ADAPTER,
    FULL_TRUSEQ_ADAPTER,
    revcomp as _revcomp,
)

def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw) if raw else None


DEFAULT_MANIFEST: Path | None = _env_path("NASCA_VALIDATION_MANIFEST")
DEFAULT_ROOT_DIR: Path | None = _env_path("NASCA_VALIDATION_ROOT_DIR")
DEFAULT_BOWTIE2_SIF: Path | None = _env_path("NASCA_BOWTIE2_SIF")
DEFAULT_SAMTOOLS_SIF: Path | None = _env_path("NASCA_SAMTOOLS_SIF")

# Canonical human mature miRNAs (uncapped small RNAs -> strongly enriched in csRNA-seq_input)
HUMAN_MIRNAS: dict[str, str] = {
    "hsa-miR-21-5p": "TAGCTTATCAGACTGATGTTGA",
    "hsa-let-7a-5p": "TGAGGTAGTAGGTTGTATAGTT",
    "hsa-miR-191-5p": "CAACGGAATCCCAAAAGCAGCTG",
    "hsa-miR-100-5p": "AACCCGTAGATCCGAACTTGTG",
    "hsa-miR-222-3p": "AGCTACATCTGGCTACTGGGTC",
}

# Canonical GRCh38 301-bp promoter windows centered on Ensembl canonical TSS (pos=150)
HUMAN_PROMOTERS: dict[str, str] = {
    "EEF1A1": (
        "GAGAAGTTGGGGGGAGGGGTCGGCAATTGAACCGGTGCCTAGAGAAGGTGGCGCGGGGTAAACTGGGAAAGTGATGTCGTGTACTGGCTCCGCCTTTTTCCCG"
        "AGGGTGGGGGAGAACCGTATATAAGTGCAGTAGTCGCCGTGAACGTTCTTTTTCGCAACGGGTTTGCCGCCAGAACACAGGTAAGTGCCGTGTGTGGTTCCCG"
        "CGGGCCTGGCCTCTTTACGGGTTATGGCCCTTGCGTGCCTTGAATTACTTCCACGCCCCTGGCTGCAGTACGTGATTCTTGATCCCGAGCTTCGG"
    ),
    "NPM1": (
        "GAGGTAGAAAGGAGTGGGGTTGAAAAGCGCTTGCGCAGGACGGCTACGGTACGGGGGTGGGAGGGCTTCGGAGCACGCGCGCGGAGGCGGGACTTGGGAAGCG"
        "CTCGCGAGATCTTCAGGGTCTATATATAAGCGCGGGGAGCCTGCGTCCTTTCCCTGGTGTGATTCCGTCCTGCGCGGTTGTTCTCTGGAGCAGCGTTCTTTTA"
        "TCTCCGTCCGCCTTCTCTCCTACCTAAGTGCGTGCCGCCACCCGATGGAAGATTCGATGGACATGGACATGAGCCCCCTGAGGCCCCAGAACTAT"
    ),
    "GAPDH": (
        "CCCGGCTACTAGCGGTTTTACGGGCGCACGTAGCTCAGGCCTCAAGACCTTGGGCTGGGACTGGCTGAGCCTGGCGGGAGGCGGGGTCCGAGTCACCGCCTGC"
        "CGCCGCGCCCCCGGTTTCTATAAATTGAGCCCGCAGCCTCCCGCTTCGCTCTCTGCTCCTCCTGTTCGACAGTCAGCCGCATCTTCTTTTGCGTCGCCAGGTG"
        "AAGACGGGCGGAGAGAAACCCGGGAGGCTAGGGACGGCCTGAAGGCGGCAGGGGCGGGCGCAGGCCGGATGTGTTCGCGCCGCTGCGGGGTGGGC"
    ),
    "RPL13A": (
        "GGAAGAGGGCCCGCCTTCCCTGGGGAATCTCTGCGCACGCGCAGAACGCTTCGACCAATGAAAACACAGGAAGCCGTCCGCGCAACCGCGTTGCGTCACTTCT"
        "GCCGCCCCTGTTTCAAGGGATAAGAAACCCTGCGACAAAACCTCCTCCTTTTCCAAGCGGCTGCCGAAGATGGCGGAGGTGCAGGTATGGGCTCCGCGCGGGC"
        "CGGGGCGGCAAGGGGCCGGGTGGGATCCAGGCCGGAATGGGGTCGCACCCTCTCTGTCTTGCATGTTTTGCGGAGCTTAACATCCATAATGAAGC"
    ),
    "MALAT1": (
        "TTAAGAAAAATCTAGAAAAGTAAAACTAGAACCTATTTTTAACCGAAGAACTACTTTTTGCCTCCCTCACAAAGGCGGCGGAAGGTGATCGAATTCCGGTGAT"
        "GCGAGTTGTTCTCCGTCTATAAATACGCCTCGCCCGAGCTGTGCGGTAGGCATTGAGGCAGCCAGCGCAGGGGCTTCTGCTGAGGGGGCAGGCGGAGCTTGAG"
        "GAAACCGCAGATAAGTTTTTTTCTCTTTGAAAGATAGAGATTAATACAACTACTTAAAAAATATAGTCAATAGGTTACTAAGATATTGCTTAGCG"
    ),
    "RPS6": (
        "ACCCACACCCAACCGACTTTACCTCCCAGGCCCTGATTAATCTCGCCCGGAAGTACCGCCCACCCATGCTCACTTCCGCTATCCCGTACTTCTGCTCATCTCG"
        "CGAGAACTGAAAGCGCCTATGTGACCTGCGCTAAGCGGAAGTTGGCCCTCTTTTCCGTGGCGCCTCGGAGGCGTTCAGCTGCTTCAAGATGAAGGTAGGTGAT"
        "GGTGGCGAGTGTTAGACTGGGTTTGGGGAACGTGAATCGAGTCCCAGAACGCGGCATTGCCTCAGTTCCAGCACTCCAGGATCCTGGCTTTAGGT"
    ),
    "B2M": (
        "CTCTAAGAAAAGGAAACTGAAAACGGGAAAGTCCCTCTCTCTAACCTGGCACTGCGTCGCTGGCTTGGAGACAGGTGACGGTCCCTGCGGGCCTTGTCCTGAT"
        "TGGCTGGGCACGCGTTTAATATAAGTGGAGGCGTCGCGCTGGCGGGCATTCCTGAAGCTGACAGCATTCGGGCCGAGATGTCTCGCTCCGTGGCCTTAGCTGT"
        "GCTCGCGCTACTCTCTCTTTCTGGCCTGGAGGCTATCCAGCGTGAGTCTCTCCTACCCTCCCGCTCTGGTCCTTCCTCTCCCGCTCTGCACCCTC"
    ),
    "RPLP0": (
        "CTGGAGTGGCAGCGATATTATCCAATGGTTGCCTGTATTCGTTCAGCTTTGTCTGACGGGCGATGGCGCAGCCAATAGACAGGAGCGCTATCCGCGGTTTCTG"
        "ATTGGCTACTTTGTTCGCATTATAAAAGGCACGCGCGGGCGCGAGGCCCTTCTCTCGCCAGGCGTCCTCGTGGAAGGTTCGTGTGCTAGTTAGATGGGCGCCA"
        "GGGGTCGCCGGCGGGAAGCATGGAGGGGTCTTTGGGGGCCTTTGGGAACATGGAGTCCTATTCTGTTCCGCCTGGGGCCTCGGTGGCGGCTTGCA"
    ),
    "TUBA1B": (
        "TCGGGGCTCGGAGCCCGCCTCTGCGGCGGCCAGGCCGGGCGCGGAGTGGGCGCGCGGGGCCGGAGGAGGGGCCAGCGACCGCGGCACCGCCTGTGCCCGCCCG"
        "CCCCTCCGCAGCCGCTACTTAAGAGGCTCCAGCGCCGGCCCCGCCCTAGTGCGTTACTTACCTCGACTCTTAGCTTGTCGGGGACGGTAACCGGGACCCGGTG"
        "TCTGCTCCTGTCGCCTTCGCCTCCTAATCCCTAGCCACTATGGTGAGTAAGCCGTGCGGCTCCCGGCTGCTTTCAGGGAAGCAGGGAAAAGCGAG"
    ),
}

# Canonical GRCm39 301-bp mouse promoter windows centered on Ensembl canonical TSS (pos=150)
MOUSE_PROMOTERS: dict[str, str] = {
    "mm_Actb": (
        "CTTTTTTTTTTTTTTTTTCAAAAGGAGGGGAGAGGGGGTAAAAAAATGCTGCACTGTGCGGCGAGGCCGGTGAGTGAGCGACGCGGAGCCAATCAGCGCCCGCC"
        "GTTCCGAAAGTTGCCTTTTATGGCTCGAGTGGCCGCTGTGGCGTCCTATAAAACCCGGCGGCGCAACGCGCAGCCACTGTCGAGTCGCGTCCACCCGCGAGCA"
        "CAGCTTCTTTGCAGCTCCTTCGTTGCCGGTCCACACCCGCCACCAGGTAAGCAGGGACGCCGGGCCCAGCGGGCCTTCGCTCTCTCGTGGCTAG"
    ),
    "mm_Rpl13a": (
        "CAAGAGCCAACTCAGGCGACATTCTGATTGGACAAAATAAAAATGGCCCGCCTCGATAGACGCGCACTCACCGCTTCGACCAATTAGAAGACGGAAACTCTTC"
        "GGTTCGAGCCGTCTGCGTCACTTCCTCCGCCCCTGCAGCAAGGGATAAGAAACCCTGCGACAAGACCTCCTCCTTTCCCAGGCGGCTGCCGAAGATGGCGGAG"
        "GGGCAGGTTCGGACTCTGCGCGCGCCGGGCGGTGTGGGGTCGGGTGGGTGCCAGGCGGGAGCGCAGTGAGGGGCCACTGCTCCCCGCCGCTTGTG"
    ),
    "mm_Tnf": (
        "GAAACCGAGACAGAGGTGTAGGGCCACTACCGCTTCCTCCACATGAGATCATGGTTTTCTCCACCAAGGAAGTTTTCCGAGGGTTGAATGAGAGCTTTTCCCC"
        "GCCCTCTTCCCCAAGGGCTATAAAGGCGGCCGTCTGCACAGCCAGCCAGCAGAAGCTCCCTCAGCGAGGACAGCAAGGGACTAGCCAGGAGGGAGAACAGAAA"
        "CTCCAGAACATCTTGGAAATAGCTCCCAGAAAAGCAAGCAGCCAACCAGGCAGGTTCTGTCCCTTTCACTCACTGGCCCAAGGCGCCACATCTCC"
    ),
}

# Real green monkey (Vero) signal-enriched 20-mers from GSE199431 SRR18485986
VERO_SPECIFIC_LOCI: dict[str, str] = {
    "vero_1": "AACCAGGTGGCCGCGTGGCC",
    "vero_2": "AGTGCCGCTGGGACTGTTGG",
    "vero_3": "ACTTTCTCACTTAGGTCACA",
}

# Ubiquitous multi-species abundant 5' sequences in GSE199431 (exercise max_runs_fraction)
UBIQUITOUS_LOCI: dict[str, str] = {
    "ubiq_1": "ATACTCTGGTTTCTCTTCAGATCGG",
    "ubiq_2": "ATCGCTTCTCGGCCTTTTGGCTAAG",
    "ubiq_3": "AAGACTATACTTTCAGGGATCAGAT",
}


def _peak_rss_mb() -> float:
    """Return process lifetime peak resident set size in MiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _load_manifest_rows(manifest_path: Path) -> list[dict[str, str]]:
    """Read a tab-separated sample manifest into row dicts."""
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _resolve_fastq(row: dict[str, str], manifest_path: Path, root_dir: Path | None) -> Path:
    """Resolve a manifest row's fastq_path against root_dir or manifest directory."""
    p = Path(row["fastq_path"].strip())
    if p.is_absolute():
        return p
    base = root_dir if root_dir is not None else manifest_path.parent
    return base / p


_ACGT_SET = frozenset("ACGT")


def _require(condition: bool, message: str) -> None:
    """Enforce a runtime validation gate that remains active even under `python -O`."""
    if not condition:
        raise RuntimeError(message)


def _open_fastq_text(path: Path):
    """Open a plain or gzipped FASTQ file in text mode using gzip magic-byte detection."""
    with path.open("rb") as probe:
        is_gz = probe.read(2) == b"\x1f\x8b"
    if is_gz:
        return gzip.open(path, "rt", encoding="ascii", errors="ignore")
    return path.open("r", encoding="ascii", errors="ignore")


def _preflight_checks(
    manifest_path: Path | None,
    bowtie2_sif: Path | None,
    samtools_sif: Path | None,
    genome_fasta: Path | None = None,
) -> None:
    """Validate manifest, Apptainer, container images, and optional genome FASTA upfront."""
    if manifest_path is None or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest file not found (pass --manifest or set NASCA_VALIDATION_MANIFEST): {manifest_path}"
        )
    if shutil.which("apptainer") is None:
        raise RuntimeError("Required 'apptainer' executable not found in PATH")
    if bowtie2_sif is None or not bowtie2_sif.is_file():
        raise FileNotFoundError(
            f"Bowtie2 Apptainer image not found (pass --bowtie2-sif or set NASCA_BOWTIE2_SIF): {bowtie2_sif}"
        )
    if samtools_sif is None or not samtools_sif.is_file():
        raise FileNotFoundError(
            f"Samtools Apptainer image not found (pass --samtools-sif or set NASCA_SAMTOOLS_SIF): {samtools_sif}"
        )
    if genome_fasta is not None and not genome_fasta.is_file():
        raise FileNotFoundError(f"Reference genome FASTA not found: {genome_fasta}")


def _find_3p_adapter(
    seq: str,
    adapter: str = DEFAULT_ADAPTER,
    min_overlap: int = 8,
    max_mismatches: int = 1,
) -> int | None:
    """Return 0-based start index of a 3' adapter match matching Rust `trim_3p_adapter`.

    Scans internal positions left-to-right requiring `>= min(min_overlap, len(adapter))`
    overlapping bases and `<= max_mismatches` (0 mismatches when `len(adapter) < min_overlap`,
    counting N/non-ACGT as a mismatch), then falls back to exact 3' overhangs of length
    `eff_min_overlap - 1` down to 4.
    """
    if not adapter or not seq or min_overlap <= 0:
        return None

    seq_u = seq.upper()
    adp_u = adapter.upper()
    seq_len = len(seq_u)
    adp_len = len(adp_u)
    eff_min_overlap = min(min_overlap, adp_len)
    eff_max_mismatches = 0 if adp_len < min_overlap else max_mismatches

    if seq_len >= eff_min_overlap:
        max_pos = seq_len - eff_min_overlap
        if (
            eff_max_mismatches == 1
            and eff_min_overlap == 8
            and all(ch in _ACGT_SET for ch in adp_u[:8])
        ):
            # Pigeonhole seed filter: any 8-bp window with <= 1 mismatch matches half1 or half2 exactly.
            half1 = adp_u[:4]
            half2 = adp_u[4:8]
            candidates: set[int] = set()
            pos = seq_u.find(half1)
            while pos != -1 and pos <= max_pos:
                candidates.add(pos)
                pos = seq_u.find(half1, pos + 1)
            pos = seq_u.find(half2, 4)
            while pos != -1:
                cand = pos - 4
                if cand > max_pos:
                    break
                candidates.add(cand)
                pos = seq_u.find(half2, pos + 1)
            for cand in sorted(candidates):
                cmp_len = min(adp_len, seq_len - cand)
                mismatches = 0
                for i in range(cmp_len):
                    sb = seq_u[cand + i]
                    if sb != adp_u[i] or sb not in _ACGT_SET:
                        mismatches += 1
                        if mismatches > 1:
                            break
                if mismatches <= 1:
                    return cand
        elif eff_max_mismatches == 0 and all(ch in _ACGT_SET for ch in adp_u[:eff_min_overlap]):
            seed = adp_u[:eff_min_overlap]
            pos = seq_u.find(seed)
            while pos != -1 and pos <= max_pos:
                cmp_len = min(adp_len, seq_len - pos)
                ok = True
                for i in range(eff_min_overlap, cmp_len):
                    sb = seq_u[pos + i]
                    if sb != adp_u[i] or sb not in _ACGT_SET:
                        ok = False
                        break
                if ok:
                    return pos
                pos = seq_u.find(seed, pos + 1)
        else:
            for pos in range(0, max_pos + 1):
                cmp_len = min(adp_len, seq_len - pos)
                mismatches = 0
                for i in range(cmp_len):
                    sb = seq_u[pos + i]
                    if sb != adp_u[i] or sb not in _ACGT_SET:
                        mismatches += 1
                        if mismatches > eff_max_mismatches:
                            break
                if mismatches <= eff_max_mismatches:
                    return pos

    max_overhang = min(eff_min_overlap - 1, adp_len, seq_len)
    for overhang_len in range(max_overhang, 3, -1):
        start = seq_len - overhang_len
        tail = seq_u[start:]
        if tail == adp_u[:overhang_len] and all(ch in _ACGT_SET for ch in tail):
            return start

    return None


def _trim_read_prefix(
    seq: str,
    adapter: str = DEFAULT_ADAPTER,
    min_overlap: int = 8,
    max_mismatches: int = 1,
) -> str:
    """Trim 3' adapter prefix (1-mismatch internal + 4..7 bp overhang) matching Rust `trim_3p_adapter`."""
    idx = _find_3p_adapter(seq, adapter=adapter, min_overlap=min_overlap, max_mismatches=max_mismatches)
    return seq[:idx] if idx is not None else seq


def _sample_real_5p_sequences(
    manifest_rows: list[dict[str, str]],
    manifest_path: Path,
    root_dir: Path | None,
    max_files: int = 6,
    reads_per_file: int = 30_000,
    min_len: int = 25,
    max_seqs: int = 6_000,
) -> list[str]:
    """Sample real adapter-trimmed 5' sequences from diverse GSE199431 FASTQs."""
    # Pick representative human, mouse, and green monkey libraries deterministically.
    chosen_rows: list[dict[str, str]] = []
    seen_species_assay: set[tuple[str, str]] = set()
    for row in manifest_rows:
        key = (row.get("species", ""), row.get("assay_type", ""))
        if key not in seen_species_assay:
            seen_species_assay.add(key)
            chosen_rows.append(row)
        if len(chosen_rows) >= max_files:
            break

    sampled: list[str] = []
    seen_seqs: set[str] = set()
    for row in chosen_rows:
        fq_path = _resolve_fastq(row, manifest_path, root_dir)
        with _open_fastq_text(fq_path) as fh:
            for line_idx, line in enumerate(fh):
                if line_idx >= reads_per_file * 4:
                    break
                if line_idx % 4 != 1:
                    continue
                trimmed = _trim_read_prefix(line.strip())
                if len(trimmed) < min_len:
                    continue
                if any(ch not in _ACGT_SET for ch in trimmed):
                    continue
                if len(set(trimmed[:20])) <= 1:
                    continue
                if trimmed not in seen_seqs:
                    seen_seqs.add(trimmed)
                    sampled.append(trimmed)
                    if len(sampled) >= max_seqs:
                        return sampled
    if not sampled:
        raise RuntimeError(f"Failed to sample any valid >={min_len}-bp 5' sequences from {manifest_path}")
    return sampled


def _build_200_locus_panel(real_seqs: list[str]) -> list[tuple[str, str]]:
    """Build a deterministic 200-locus validation panel covering real hits, promoters, miRNAs, and zero-hit controls."""
    if not real_seqs:
        raise RuntimeError("real_seqs must be non-empty when building the 200-locus panel")
    panel: list[tuple[str, str]] = []
    for name, seq in HUMAN_PROMOTERS.items():
        panel.append((f"prom_{name}", seq))
    for name, seq in MOUSE_PROMOTERS.items():
        panel.append((f"prom_{name}", seq))
    for name, seq in HUMAN_MIRNAS.items():
        panel.append((f"mirna_{name}", seq))
    for name, seq in VERO_SPECIFIC_LOCI.items():
        panel.append((name, seq))
    for name, seq in UBIQUITOUS_LOCI.items():
        panel.append((name, seq))

    rng = np.random.default_rng(20261201)
    bases = np.array(list("ACGT"))

    # Add zero-hit synthetic random loci (5 loci)
    for i in range(5):
        rand_seq = "".join(rng.choice(bases, size=200))
        panel.append((f"zero_ctrl_{i}", rand_seq))

    # Add palindrome locus built from a real 20-mer + its reverse complement
    pal_half = "AACGTTGCCATGGCAACGTT"
    panel.append(("pal_test", pal_half + "CCCCC" + real_seqs[0]))

    # Fill up to 200 with real 5' sequences and flanked/paired composite loci
    idx = 0
    while len(panel) < 200:
        s1 = real_seqs[idx % len(real_seqs)]
        s2 = real_seqs[(idx * 7 + 13) % len(real_seqs)]
        flank = "".join(rng.choice(bases, size=24))
        if idx % 3 == 0:
            seq = f"{s1}{flank}{_revcomp(s2)}"
        elif idx % 3 == 1:
            seq = f"{flank}{s1}"
        else:
            seq = s1 if len(s1) >= 40 else f"{s1}{flank}{s2}"
        panel.append((f"real_panel_{len(panel)}", seq))
        idx += 1

    _require(len(panel) == 200, f"Expected 200 panel loci, got {len(panel)}")
    return panel


def _polars_ipc_bytes(df: pl.DataFrame) -> bytes:
    """Serialize a Polars DataFrame to canonical Arrow IPC bytes."""
    buf = io.BytesIO()
    df.write_ipc(buf)
    return buf.getvalue()


def _assert_sparse_bytes_equal(a: sp.csr_matrix, b: sp.csr_matrix, label: str) -> None:
    """Verify two CSR sparse matrices have byte-identical structure and buffers."""
    _require(a.shape == b.shape, f"{label} shape mismatch: {a.shape} != {b.shape}")
    _require(a.dtype == b.dtype, f"{label} dtype mismatch: {a.dtype} != {b.dtype}")
    _require(a.indptr.tobytes() == b.indptr.tobytes(), f"{label} CSR indptr bytes differ")
    _require(a.indices.tobytes() == b.indices.tobytes(), f"{label} CSR indices bytes differ")
    _require(a.data.tobytes() == b.data.tobytes(), f"{label} CSR data bytes differ")


def _assert_query_byte_identical(
    res_a: QueryResult,
    res_b: QueryResult,
    prof_a: ProfileResult | None = None,
    prof_b: ProfileResult | None = None,
) -> None:
    """Verify Polars, AnnData CSR arrays, diagnostics, and Profile outputs are byte-identical."""
    df_a = res_a.to_polars(dense=False)
    df_b = res_b.to_polars(dense=False)
    _require(df_a.schema == df_b.schema, "Polars schema mismatch across compaction")
    _require(_polars_ipc_bytes(df_a) == _polars_ipc_bytes(df_b), "Polars IPC bytes differ across compaction")

    _require(_polars_ipc_bytes(res_a.obs) == _polars_ipc_bytes(res_b.obs), "obs metadata differs across compaction")
    _require(_polars_ipc_bytes(res_a.var) == _polars_ipc_bytes(res_b.var), "var diagnostics differ across compaction")

    ad_a = res_a.to_anndata()
    ad_b = res_b.to_anndata()
    _require(ad_a.obs.equals(ad_b.obs), "AnnData obs differs across compaction")
    _require(ad_a.var.equals(ad_b.var), "AnnData var differs across compaction")
    _assert_sparse_bytes_equal(ad_a.X, ad_b.X, "AnnData.X")
    keys_a = {k for k in ad_a.layers.keys() if k is not None}
    keys_b = {k for k in ad_b.layers.keys() if k is not None}
    _require(keys_a == keys_b, "AnnData layer keys differ")
    for key in sorted(keys_a):
        _assert_sparse_bytes_equal(ad_a.layers[key], ad_b.layers[key], f"AnnData.layers[{key}]")

    if prof_a is not None and prof_b is not None:
        pa_df = prof_a.to_polars()
        pb_df = prof_b.to_polars()
        _require(pa_df.schema == pb_df.schema, "Profile Polars schema differs across compaction")
        _require(_polars_ipc_bytes(pa_df) == _polars_ipc_bytes(pb_df), "Profile IPC bytes differ across compaction")


def run_check1_ingest_and_compaction(
    work_dir: Path,
    manifest_path: Path,
    root_dir: Path | None,
    threads: int | None,
) -> dict[str, Any]:
    """Ingest all 36 GSE199431 libraries, check metadata/compression, compact, and assert invariance."""
    print("\n=== Check 1: Full 36-Library GSE199431 Ingestion & Compaction Invariance ===")
    manifest_rows = _load_manifest_rows(manifest_path)
    unique_fastqs = sorted({_resolve_fastq(r, manifest_path, root_dir) for r in manifest_rows})
    raw_fastq_bytes = sum(p.stat().st_size for p in unique_fastqs)

    db_dir = work_dir / "gse199431_db"
    if db_dir.exists():
        shutil.rmtree(db_dir)

    db = NascaDB(db_dir)
    db.init(k=20, chunk_target_libraries=12)

    t0 = time.perf_counter()
    ingest_res = db.ingest_manifest(manifest_path, root_dir=root_dir, threads=threads)
    ingest_elapsed = time.perf_counter() - t0

    _require(ingest_res["n_ingested"] == 36, f"Expected 36 ingested, got {ingest_res}")
    _require(ingest_res["n_skipped"] == 0, f"Expected 0 skipped, got {ingest_res}")
    _require(ingest_res["n_paired"] == 18, f"Expected 18 paired, got {ingest_res}")
    _require(len(ingest_res["chunk_ids"]) == 3, f"Expected 3 chunks, got {ingest_res['chunk_ids']}")

    info_pre = db.info()
    _require(info_pre["n_active_libraries"] == 36, f"Expected 36 active libraries, got {info_pre['n_active_libraries']}")
    _require(info_pre["n_active_chunks"] == 3, f"Expected 3 active chunks, got {info_pre['n_active_chunks']}")
    _require(info_pre["assays"] == {"csRNA-seq": 18, "csRNA-seq_input": 18}, f"Unexpected assays: {info_pre['assays']}")
    _require(info_pre["species"] == {"green_monkey": 2, "human": 26, "mouse": 8}, f"Unexpected species: {info_pre['species']}")

    with Catalog(db_dir) as cat:
        libs = cat.query_libraries()
        by_id = {int(l["library_id"]): l for l in libs}
        sig_libs = [l for l in libs if l["assay_type"] == "csRNA-seq"]
        inp_libs = [l for l in libs if l["assay_type"] == "csRNA-seq_input"]
        _require(len(sig_libs) == 18 and len(inp_libs) == 18, f"Expected 18 sig & 18 inp libs, got {len(sig_libs)} & {len(inp_libs)}")
        for s in sig_libs:
            ctrl_id = s["paired_control_library_id"]
            _require(
                ctrl_id is not None and by_id[int(ctrl_id)]["assay_type"] == "csRNA-seq_input",
                f"Signal library {s['external_id']!r} missing valid paired input control",
            )
        for inp in inp_libs:
            _require(
                inp["paired_control_library_id"] is None,
                f"Input library {inp['external_id']!r} unexpectedly has paired_control_library_id",
            )

        u2os_libs = [l for l in libs if l["cell_type"] == "U2OS cell line"]
        _require(len(u2os_libs) == 18, f"Expected 18 U2OS libraries, got {len(u2os_libs)}")
        for u in u2os_libs:
            _require(u["tissue"] is None, f"U2OS tissue corrupted: {u['tissue']!r}")
            _require(u["extra_meta"].get("enriched.tissue") == "Brain", f"Missing enriched.tissue='Brain' on {u['external_id']!r}")

    pre_chunk_bytes = sum(p.stat().st_size for p in (db_dir / "chunks").glob("*.nsc"))
    _require(pre_chunk_bytes == info_pre["total_chunk_bytes"], "Pre-compaction chunk bytes mismatch")
    pre_ratio = pre_chunk_bytes / raw_fastq_bytes
    _require(pre_ratio < 0.10, f"Pre-compaction chunk bytes ratio {pre_ratio:.4f} >= 0.10")

    # Verify idempotent re-ingestion skips all 36 without error
    reingest = db.ingest_manifest(manifest_path, root_dir=root_dir, threads=threads)
    _require(reingest["n_ingested"] == 0 and reingest["n_skipped"] == 36, f"Re-ingestion not idempotent: {reingest}")

    # Build 200-locus panel and query BEFORE compaction
    real_seqs = _sample_real_5p_sequences(manifest_rows, manifest_path, root_dir)
    panel = _build_200_locus_panel(real_seqs)

    res_before = db.query(
        sequences=panel,
        max_runs_fraction=0.9,
        max_kmer_cpm=500_000.0,
        include_input=True,
    )
    prof_before = db.profile(
        sequences=panel[:5],
        max_runs_fraction=0.9,
        max_kmer_cpm=500_000.0,
        include_input=True,
    )
    _require(res_before.total_counts.nnz > 0, "Expected nonzero query hits on 200-locus panel")
    _require(
        int(res_before.var["n_kmers_masked"].sum()) > 0,
        "Expected max_runs_fraction/max_kmer_cpm to mask ubiquitous k-mers across chunks",
    )

    t_comp0 = time.perf_counter()
    compact_res = db.compact()
    compact_elapsed = time.perf_counter() - t_comp0
    _require(compact_res["compacted"] is True, f"Expected compaction to run, got {compact_res}")
    _require(len(compact_res["old_chunk_ids"]) == 3, f"Expected 3 compacted chunks, got {compact_res['old_chunk_ids']}")

    info_post = db.info()
    _require(info_post["n_active_chunks"] == 1, f"Expected 1 active chunk post-compact, got {info_post['n_active_chunks']}")
    _require(info_post["n_active_libraries"] == 36, f"Expected 36 active libs post-compact, got {info_post['n_active_libraries']}")
    post_chunk_bytes = sum(p.stat().st_size for p in (db_dir / "chunks").glob("*.nsc"))
    _require(post_chunk_bytes == info_post["total_chunk_bytes"], "Post-compaction chunk bytes mismatch")
    post_ratio = post_chunk_bytes / raw_fastq_bytes
    _require(post_ratio < 0.10, f"Post-compaction chunk bytes ratio {post_ratio:.4f} >= 0.10")

    compacted_nsc = db_dir / "chunks" / compact_res["new_chunk_filename"]
    verified = core.verify_chunk(compacted_nsc)
    _require(len(verified["library_ids"]) == 36, f"Expected 36 libraries in compacted chunk, got {len(verified['library_ids'])}")

    res_after = db.query(
        sequences=panel,
        max_runs_fraction=0.9,
        max_kmer_cpm=500_000.0,
        include_input=True,
    )
    prof_after = db.profile(
        sequences=panel[:5],
        max_runs_fraction=0.9,
        max_kmer_cpm=500_000.0,
        include_input=True,
    )
    _assert_query_byte_identical(res_before, res_after, prof_before, prof_after)

    print(
        f"  Ingested 36 libs in {ingest_elapsed:.2f}s | "
        f"Raw FASTQ.GZ: {raw_fastq_bytes / 1e9:.3f} GB | "
        f"Pre-compact (3 chunks): {pre_chunk_bytes / 1e6:.1f} MB ({pre_ratio * 100:.2f}%) | "
        f"Compacted (1 chunk, {compact_elapsed:.2f}s): {post_chunk_bytes / 1e6:.1f} MB ({post_ratio * 100:.2f}%) | "
        f"Byte-identical before vs after compaction: PASS"
    )

    return {
        "db_dir": db_dir,
        "manifest_rows": manifest_rows,
        "real_seqs": real_seqs,
        "raw_fastq_bytes": raw_fastq_bytes,
        "ingest_elapsed_s": ingest_elapsed,
        "compact_elapsed_s": compact_elapsed,
        "pre_chunk_bytes": pre_chunk_bytes,
        "post_chunk_bytes": post_chunk_bytes,
        "pre_ratio": pre_ratio,
        "post_ratio": post_ratio,
        "total_effective_reads": info_post["total_effective_reads"],
        "total_postings": info_post["total_postings"],
        "n_kmers_compacted": compact_res["n_kmers"],
    }


def run_check2_biological_signals(db_dir: Path) -> dict[str, Any]:
    """Validate input-enriched miRNAs, capped promoter TSSs, 1-bp profiles, and species specificity."""
    print("\n=== Check 2: Biological Signal & Species Specificity on GSE199431 ===")
    db = NascaDB(db_dir)

    # 1) Uncapped small RNAs / miRNAs enriched in csRNA-seq_input
    mirna_loci = list(HUMAN_MIRNAS.items())
    mir_res = db.query(
        sequences=mirna_loci,
        where={"species": "human", "assay_type": "csRNA-seq"},
        include_input=True,
    )
    _require(mir_res.obs.height == 13, f"Expected 13 human csRNA-seq obs, got {mir_res.obs.height}")
    mir_med = mir_res.aggregate_by(["species"], metric="log2fc_over_input", agg="median")
    mir_lfcs = dict(zip(mir_med["locus_id"].to_list(), mir_med["log2fc_over_input"].to_list()))
    for name in ("hsa-miR-21-5p", "hsa-let-7a-5p", "hsa-miR-191-5p", "hsa-miR-222-3p"):
        val = float(mir_lfcs[name])
        _require(val < -1.0, f"Expected {name} strongly depleted in csRNA-seq vs input, got median log2fc={val:.3f}")

    # 2) Canonical human promoter TSS regions enriched in human csRNA-seq
    prom_loci = list(HUMAN_PROMOTERS.items())
    prom_res = db.query(
        sequences=prom_loci,
        where={"species": "human", "assay_type": "csRNA-seq"},
        include_input=True,
    )
    prom_med = prom_res.aggregate_by(["species"], metric="log2fc_over_input", agg="median")
    prom_lfcs = dict(zip(prom_med["locus_id"].to_list(), prom_med["log2fc_over_input"].to_list()))
    for name in HUMAN_PROMOTERS:
        val = float(prom_lfcs[name])
        _require(val > 1.0, f"Expected human promoter {name} enriched (>1.0), got median log2fc={val:.3f}")

    # 1-bp TSS profile check on EEF1A1 and GAPDH in human csRNA-seq
    prof = db.profile(
        sequences=[("EEF1A1", HUMAN_PROMOTERS["EEF1A1"]), ("GAPDH", HUMAN_PROMOTERS["GAPDH"])],
        where={"species": "human", "assay_type": "csRNA-seq"},
        include_input=True,
    ).to_polars()
    prof_stats: dict[str, dict[str, Any]] = {}
    for sym in ("EEF1A1", "GAPDH"):
        sub = (
            prof.filter(pl.col("locus_id") == sym)
            .group_by("pos")
            .agg(
                pl.col("plus_count").sum().alias("sig_plus"),
                pl.col("input_plus_count").sum().alias("inp_plus"),
            )
            .sort("sig_plus", descending=True)
        )
        _require(sub.height > 0, f"Expected non-empty profile for {sym}")
        top_pos = int(sub["pos"][0])
        top_sig = int(sub["sig_plus"][0])
        top_inp = int(sub["inp_plus"][0])
        _require(125 <= top_pos <= 175, f"{sym} summit pos={top_pos} unexpectedly far from canonical TSS pos=150")
        _require(top_sig > top_inp * 3, f"{sym} TSS summit pos={top_pos} lacks signal>input enrichment ({top_sig} vs {top_inp})")
        prof_stats[sym] = {"summit_pos": top_pos, "sig_plus": top_sig, "inp_plus": top_inp}

    # 3) Species specificity across human, mouse SPRET, and green monkey
    species_loci: list[tuple[str, str]] = [
        ("GAPDH", HUMAN_PROMOTERS["GAPDH"]),
        ("RPL13A", HUMAN_PROMOTERS["RPL13A"]),
        ("B2M", HUMAN_PROMOTERS["B2M"]),
        ("mm_Actb", MOUSE_PROMOTERS["mm_Actb"]),
        ("mm_Rpl13a", MOUSE_PROMOTERS["mm_Rpl13a"]),
        ("mm_Tnf", MOUSE_PROMOTERS["mm_Tnf"]),
        *list(VERO_SPECIFIC_LOCI.items()),
    ]
    sp_res = db.query(
        sequences=species_loci,
        where={"assay_type": "csRNA-seq"},
        include_input=True,
    )
    sp_net = sp_res.aggregate_by(["species"], metric="net_cpm", agg="mean")
    net_map = {
        (r["locus_id"], r["species"]): float(r["net_cpm"])
        for r in sp_net.to_dicts()
    }
    for loc in ("GAPDH", "RPL13A", "B2M"):
        h, m, g = net_map[(loc, "human")], net_map[(loc, "mouse")], net_map[(loc, "green_monkey")]
        _require(h > 2.0 and h > 10.0 * m and h > 10.0 * g, f"Human specificity failed for {loc}: H={h:.2f}, M={m:.2f}, GM={g:.2f}")
    for loc in ("mm_Actb", "mm_Rpl13a", "mm_Tnf"):
        h, m, g = net_map[(loc, "human")], net_map[(loc, "mouse")], net_map[(loc, "green_monkey")]
        _require(m > 2.0 and m > 10.0 * h and m > 10.0 * g, f"Mouse specificity failed for {loc}: H={h:.2f}, M={m:.2f}, GM={g:.2f}")
    for loc in VERO_SPECIFIC_LOCI:
        h, m, g = net_map[(loc, "human")], net_map[(loc, "mouse")], net_map[(loc, "green_monkey")]
        _require(g > 10.0 and g > 10.0 * h and g > 10.0 * m, f"Vero specificity failed for {loc}: H={h:.2f}, M={m:.2f}, GM={g:.2f}")

    print(
        f"  miRNA median log2FC (human): { {k: round(float(v), 2) for k, v in mir_lfcs.items()} }\n"
        f"  Promoter median log2FC (human): { {k: round(float(v), 2) for k, v in prom_lfcs.items()} }\n"
        f"  1-bp TSS summits: {prof_stats}\n"
        f"  Species specificity (human / mouse / green_monkey): PASS"
    )

    return {
        "mirna_median_log2fc": {k: float(v) for k, v in mir_lfcs.items()},
        "promoter_median_log2fc": {k: float(v) for k, v in prom_lfcs.items()},
        "profile_summits": prof_stats,
        "species_net_cpm": {f"{loc}:{sp}": val for (loc, sp), val in net_map.items()},
    }


def _run_apptainer(sif: Path, bind_dirs: Sequence[Path], cmd: list[str]) -> subprocess.CompletedProcess[str]:
    """Execute a command inside an Apptainer .sif image with explicit directory bind mounts."""
    unique_binds = []
    seen = set()
    for d in bind_dirs:
        resolved = str(d.resolve())
        if resolved not in seen:
            seen.add(resolved)
            unique_binds.extend(["--bind", f"{resolved}:{resolved}"])
    full_cmd = ["apptainer", "exec", *unique_binds, str(sif), *cmd]
    proc = subprocess.run(full_cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Apptainer command failed (rc={proc.returncode}): {' '.join(full_cmd)}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def _cigar_ref_len(cigar: str) -> int:
    """Compute reference alignment span length from a SAM CIGAR string."""
    total = 0
    num = 0
    for ch in cigar:
        if "0" <= ch <= "9":
            num = num * 10 + (ord(ch) - 48)
        else:
            if ch in ("M", "D", "N", "=", "X"):
                total += num
            num = 0
    return total


def _trim_fastq_for_bowtie2(
    in_fq: Path,
    out_fq: Path,
    adapter: str = DEFAULT_ADAPTER,
    min_len: int = 20,
    min_overlap: int = 8,
    max_mismatches: int = 1,
) -> int:
    """Trim 3' adapter prefix from a plain or gzipped FASTQ and write >=min_len reads for bowtie2."""
    kept = 0
    with _open_fastq_text(in_fq) as fin, out_fq.open("w", encoding="ascii") as fout:
        while True:
            h = fin.readline()
            if not h:
                break
            seq = fin.readline().rstrip("\r\n")
            plus = fin.readline()
            qual = fin.readline().rstrip("\r\n")
            idx = _find_3p_adapter(
                seq,
                adapter=adapter,
                min_overlap=min_overlap,
                max_mismatches=max_mismatches,
            )
            if idx is not None:
                seq = seq[:idx]
                qual = qual[:idx]
            if len(seq) >= min_len:
                fout.write(f"{h}{seq}\n{plus}{qual}\n")
                kept += 1
    return kept


def _align_and_count_5p_starts(
    trimmed_fq: Path,
    bt2_index_prefix: Path,
    out_bam: Path,
    bowtie2_sif: Path,
    samtools_sif: Path,
    bind_dirs: Sequence[Path],
    threads: int,
    mapq_min: int = 20,
) -> tuple[dict[tuple[str, str], dict[int, int]], int]:
    """Align trimmed reads with bowtie2, filter MAPQ>=20, and tally exact 0-based 5' starts."""
    sam_tmp = out_bam.with_suffix(".sam")
    _run_apptainer(
        bowtie2_sif,
        bind_dirs,
        [
            "bowtie2",
            "--end-to-end",
            "--sensitive",
            "-p",
            str(threads),
            "-x",
            str(bt2_index_prefix),
            "-U",
            str(trimmed_fq),
            "-S",
            str(sam_tmp),
        ],
    )
    _run_apptainer(
        samtools_sif,
        bind_dirs,
        [
            "samtools",
            "sort",
            "-@",
            str(min(threads, 4)),
            "-o",
            str(out_bam),
            str(sam_tmp),
        ],
    )
    sam_tmp.unlink(missing_ok=True)
    _run_apptainer(samtools_sif, bind_dirs, ["samtools", "index", str(out_bam)])

    # Stream MAPQ>=20 primary alignments (-F 2308 = unmapped | secondary | supplementary)
    view_proc = _run_apptainer(
        samtools_sif,
        bind_dirs,
        ["samtools", "view", "-F", "2308", "-q", str(mapq_min), str(out_bam)],
    )
    counts: dict[tuple[str, str], dict[int, int]] = {}
    n_unique = 0
    for line in view_proc.stdout.splitlines():
        if not line or line.startswith("@"):
            continue
        fields = line.split("\t", 7)
        flag = int(fields[1])
        rname = fields[2]
        pos1 = int(fields[3])
        cigar = fields[5]
        ref_len = _cigar_ref_len(cigar)
        if ref_len <= 0:
            continue
        if (flag & 16) == 0:
            tss0 = pos1 - 1
            strand = "+"
        else:
            tss0 = (pos1 - 1) + ref_len - 1
            strand = "-"
        bucket = counts.setdefault((rname, strand), {})
        bucket[tss0] = bucket.get(tss0, 0) + 1
        n_unique += 1
    return counts, n_unique


def _sum_5p_in_bed(
    counts: dict[tuple[str, str], dict[int, int]],
    bed_rows: list[tuple[str, int, int, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum strand-resolved 5' alignment start counts within each BED interval."""
    plus_arr = np.zeros(len(bed_rows), dtype=np.int64)
    minus_arr = np.zeros(len(bed_rows), dtype=np.int64)
    for i, (chrom, start, end, _) in enumerate(bed_rows):
        p_map = counts.get((chrom, "+"))
        if p_map:
            plus_arr[i] = sum(c for pos, c in p_map.items() if start <= pos < end)
        m_map = counts.get((chrom, "-"))
        if m_map:
            minus_arr[i] = sum(c for pos, c in m_map.items() if start <= pos < end)
    return plus_arr, minus_arr, plus_arr + minus_arr


def _pearson_spearman(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Return Pearson and Spearman correlation coefficients between two 1D arrays."""
    r_p = float(pearsonr(a, b).statistic)
    r_s = float(spearmanr(a, b).statistic)
    return r_p, r_s


def _check_1bp_profile_concordance(
    db: NascaDB,
    out_dir: Path,
    bed_name: str,
    top_rows: list[tuple[str, int, int, str]],
    fasta_path: Path,
    nmap_path: Path,
    sig_5p: dict[tuple[str, str], dict[int, int]],
    where: dict[str, Any] | None = None,
) -> float:
    """Verify 1-bp stranded TSS profile Pearson r > 0.90 against aligned 5' starts."""
    if not top_rows:
        raise RuntimeError("top_rows must be non-empty for 1-bp profile concordance")
    top_bed = out_dir / bed_name
    top_bed.write_text(
        "\n".join(f"{c}\t{s}\t{e}\t{name}" for c, s, e, name in top_rows) + "\n",
        encoding="ascii",
    )
    prof_df = db.profile(
        bed=top_bed,
        fasta=fasta_path,
        mappability=nmap_path,
        where=where,
        include_input=False,
    ).to_polars()

    spans = [e - s for _, s, e, _ in top_rows]
    offsets: list[int] = []
    acc = 0
    for sp_len in spans:
        offsets.append(acc)
        acc += 2 * sp_len

    nasca_pos_vec = np.zeros(acc, dtype=np.float64)
    bt_pos_vec = np.zeros(acc, dtype=np.float64)
    loc_idx_map = {name: idx for idx, (_, _, _, name) in enumerate(top_rows)}

    for r in prof_df.to_dicts():
        li = loc_idx_map[r["locus_id"]]
        pos = int(r["pos"])
        sp_len = spans[li]
        _require(0 <= pos < sp_len, f"Profile pos={pos} out of bounds [0, {sp_len}) for locus {r['locus_id']!r}")
        base = offsets[li]
        nasca_pos_vec[base + pos] += float(r["plus_count"])
        nasca_pos_vec[base + sp_len + pos] += float(r["minus_count"])

    for li, (cname, s, e, _) in enumerate(top_rows):
        sp_len = spans[li]
        base = offsets[li]
        p_map = sig_5p.get((cname, "+"), {})
        m_map = sig_5p.get((cname, "-"), {})
        for pos in range(sp_len):
            bt_pos_vec[base + pos] = float(p_map.get(s + pos, 0))
            bt_pos_vec[base + sp_len + pos] = float(m_map.get(s + pos, 0))

    rp_1bp, _ = _pearson_spearman(nasca_pos_vec, bt_pos_vec)
    _require(rp_1bp > 0.90, f"1-bp TSS shape Pearson r={rp_1bp:.4f} <= 0.90")
    return rp_1bp


def _run_synthetic_concordance(
    work_dir: Path,
    bowtie2_sif: Path,
    samtools_sif: Path,
    threads: int,
) -> dict[str, Any]:
    """Benchmark Nasca --mappability counts and 1-bp TSS profiles against bowtie2 on a synthetic genome."""
    print("\n=== Check 3a: Self-Contained Multi-Contig Synthetic Alignment Concordance ===")
    rng = np.random.default_rng(1337)
    bases = np.array(list("ACGT"))

    contigs = {
        "chr1": list(rng.choice(bases, size=80_000)),
        "chr2": list(rng.choice(bases, size=70_000)),
        "chr3": list(rng.choice(bases, size=50_000)),
    }

    # Inject identical 1,500-bp decoy repeat block onto chr1[60000:61500] and chr2[55000:56500]
    repeat_block = list(rng.choice(bases, size=1_500))
    contigs["chr1"][60_000:61_500] = repeat_block
    contigs["chr2"][55_000:56_500] = repeat_block
    contig_strs = {k: "".join(v) for k, v in contigs.items()}

    synth_dir = work_dir / "synth_concordance"
    synth_dir.mkdir(parents=True, exist_ok=True)
    genome_fa = synth_dir / "synth_genome.fa"
    with genome_fa.open("w", encoding="ascii") as fh:
        for cname, seq in contig_strs.items():
            fh.write(f">{cname}\n")
            for off in range(0, len(seq), 80):
                fh.write(seq[off : off + 80] + "\n")

    # Define 100 unique 200-bp peak loci across chr1..chr3 + 4 repeat loci
    peak_rows: list[tuple[str, int, int, str]] = []
    specs = [("chr1", 40, 1000, 1200), ("chr2", 35, 1000, 1200), ("chr3", 25, 1000, 1200)]
    for cname, n_peaks, start0, step in specs:
        for idx in range(n_peaks):
            s = start0 + idx * step
            peak_rows.append((cname, s, s + 200, f"{cname}_peak_{idx}"))

    repeat_rows = [
        ("chr1", 60_200, 60_400, "rep_chr1_0"),
        ("chr1", 60_800, 61_000, "rep_chr1_1"),
        ("chr2", 55_200, 55_400, "rep_chr2_0"),
        ("chr2", 55_800, 56_000, "rep_chr2_1"),
    ]

    peaks_bed = synth_dir / "peaks.bed"
    peaks_bed.write_text(
        "\n".join(f"{c}\t{s}\t{e}\t{name}" for c, s, e, name in peak_rows) + "\n",
        encoding="ascii",
    )
    repeat_bed = synth_dir / "repeats.bed"
    repeat_bed.write_text(
        "\n".join(f"{c}\t{s}\t{e}\t{name}" for c, s, e, name in repeat_rows) + "\n",
        encoding="ascii",
    )

    def _mutate_and_append_adapter(seq: str) -> str:
        arr = list(seq)
        for j in range(len(arr)):
            if rng.random() < 0.002:  # 0.2% per-base sequencing error
                alts = [b for b in ("A", "C", "G", "T") if b != arr[j]]
                arr[j] = alts[int(rng.integers(0, 3))]
        read = "".join(arr) + FULL_TRUSEQ_ADAPTER
        return read[:75]

    sig_reads: list[str] = []
    inp_reads: list[str] = []

    # Simulate realistic csRNA-seq signal (TSS-peaked) & input (broad/variable) across the 100 peaks
    for i, (cname, s, e, _) in enumerate(peak_rows):
        gseq = contig_strs[cname]
        if i >= 85:
            # 15 zero/background-only loci
            n_sig = 0
            n_inp = int(rng.integers(2, 20))
        else:
            n_sig = int(rng.integers(15, 600))
            n_inp = int(rng.integers(3, 120))
        strand_plus = (i % 2 == 0)
        for _ in range(n_sig):
            # Sharp 1-bp TSS peak shape around center (pos ~ 100)
            offset = int(np.clip(round(100 + rng.normal(0.0, 6.0)), 10, 190))
            ins_len = int(rng.integers(24, 52))
            tss_pos = s + offset
            if strand_plus:
                frag = gseq[tss_pos : tss_pos + ins_len]
            else:
                frag = _revcomp(gseq[tss_pos + 1 - ins_len : tss_pos + 1])
            sig_reads.append(_mutate_and_append_adapter(frag))
        for _ in range(n_inp):
            offset = int(rng.integers(5, 195))
            ins_len = int(rng.integers(24, 52))
            tss_pos = s + offset
            if i % 3 == 0:
                frag = gseq[tss_pos : tss_pos + ins_len]
            else:
                frag = _revcomp(gseq[tss_pos + 1 - ins_len : tss_pos + 1])
            inp_reads.append(_mutate_and_append_adapter(frag))

    # Add 400 reads originating from the duplicated decoy block (multi-mappers!)
    for c_rep, s_rep, _, _ in repeat_rows[:2]:
        gseq = contig_strs[c_rep]
        for _ in range(200):
            pos = s_rep + int(rng.integers(20, 160))
            ins_len = int(rng.integers(26, 46))
            sig_reads.append(_mutate_and_append_adapter(gseq[pos : pos + ins_len]))

    def _write_gz_fq(path: Path, seqs: list[str], prefix: str) -> None:
        with gzip.open(path, "wt", encoding="ascii") as fh:
            for idx, rseq in enumerate(seqs):
                fh.write(f"@{prefix}_{idx}\n{rseq}\n+\n{'I' * len(rseq)}\n")

    sig_fq_gz = synth_dir / "synth_sig.fastq.gz"
    inp_fq_gz = synth_dir / "synth_inp.fastq.gz"
    _write_gz_fq(sig_fq_gz, sig_reads, "sig")
    _write_gz_fq(inp_fq_gz, inp_reads, "inp")

    # Nasca DB + .nmap mappability
    db_dir = synth_dir / "db"
    db = NascaDB(db_dir)
    db.init(k=20)
    db.index_library([inp_fq_gz], external_id="SYNTH_INP", assay_type="csRNA-seq_input", flavor="csrna_input_se")
    db.index_library(
        [sig_fq_gz],
        external_id="SYNTH_SIG",
        assay_type="csRNA-seq",
        flavor="csrna_se",
        paired_control_id="SYNTH_INP",
    )
    nmap_path = synth_dir / "synth.k20.nmap"
    db.build_mappability(genome_fa, nmap_path)

    # Confirm repeat decoy inflation disappears with --mappability
    rep_unmasked = db.query(bed=repeat_bed, fasta=genome_fa, include_input=False).to_polars(dense=True)
    rep_masked = db.query(bed=repeat_bed, fasta=genome_fa, mappability=nmap_path, include_input=False).to_polars(dense=True)
    _require(int(rep_unmasked["total_count"].sum()) >= 350, "Expected unmasked repeat decoy sum >= 350")
    _require(int(rep_masked["total_count"].sum()) == 0, "Expected .nmap to mask duplicated repeat decoy completely")

    # Query unique peaks with Nasca --mappability
    nasca_res = db.query(bed=peaks_bed, fasta=genome_fa, mappability=nmap_path, include_input=True)
    nasca_df = nasca_res.to_polars(dense=True)
    nasca_by_id = {r["locus_id"]: r for r in nasca_df.to_dicts()}
    n_plus = np.array([nasca_by_id[name]["plus_count"] for _, _, _, name in peak_rows], dtype=np.float64)
    n_minus = np.array([nasca_by_id[name]["minus_count"] for _, _, _, name in peak_rows], dtype=np.float64)
    n_total = np.array([nasca_by_id[name]["total_count"] for _, _, _, name in peak_rows], dtype=np.float64)
    n_lfc = np.array([nasca_by_id[name]["log2fc_over_input"] for _, _, _, name in peak_rows], dtype=np.float64)

    # Align trimmed reads via bowtie2_2.5.5.sif + samtools_1.25.sif
    bt2_dir = synth_dir / "bt2"
    bt2_dir.mkdir(parents=True, exist_ok=True)
    bt2_prefix = bt2_dir / "synth_idx"
    _run_apptainer(
        bowtie2_sif,
        [synth_dir],
        ["bowtie2-build", str(genome_fa), str(bt2_prefix)],
    )

    sig_trimmed = bt2_dir / "sig_trimmed.fastq"
    inp_trimmed = bt2_dir / "inp_trimmed.fastq"
    _trim_fastq_for_bowtie2(sig_fq_gz, sig_trimmed)
    _trim_fastq_for_bowtie2(inp_fq_gz, inp_trimmed)

    sig_5p, n_sig_mapped = _align_and_count_5p_starts(
        sig_trimmed, bt2_prefix, bt2_dir / "sig.bam", bowtie2_sif, samtools_sif, [synth_dir], threads
    )
    inp_5p, n_inp_mapped = _align_and_count_5p_starts(
        inp_trimmed, bt2_prefix, bt2_dir / "inp.bam", bowtie2_sif, samtools_sif, [synth_dir], threads
    )

    bt_plus, bt_minus, bt_total = _sum_5p_in_bed(sig_5p, peak_rows)
    _, _, bt_inp_total = _sum_5p_in_bed(inp_5p, peak_rows)
    _, _, bt_rep_total = _sum_5p_in_bed(sig_5p, repeat_rows)
    _require(
        int(bt_rep_total.sum()) <= 20,
        f"Expected repeat decoy reads to fail MAPQ >= 20 in bowtie2, got {int(bt_rep_total.sum())}",
    )

    # Compute bowtie2 log2FC using total mapped reads as effective denominator
    bt_sig_cpm = (bt_total.astype(np.float64) / max(n_sig_mapped, 1)) * 1_000_000.0
    bt_inp_cpm = (bt_inp_total.astype(np.float64) / max(n_inp_mapped, 1)) * 1_000_000.0
    bt_lfc = np.log2((bt_sig_cpm + 0.5) / (bt_inp_cpm + 0.5))

    rp_tot, rs_tot = _pearson_spearman(n_total, bt_total.astype(np.float64))
    rp_plus, rs_plus = _pearson_spearman(n_plus, bt_plus.astype(np.float64))
    rp_minus, rs_minus = _pearson_spearman(n_minus, bt_minus.astype(np.float64))
    rp_lfc, rs_lfc = _pearson_spearman(n_lfc, bt_lfc)

    _require(rp_tot > 0.90 and rs_tot > 0.90, f"Low total concordance: Pearson={rp_tot:.4f}, Spearman={rs_tot:.4f}")
    _require(rp_plus > 0.90 and rp_minus > 0.90, f"Low strand concordance: +={rp_plus:.4f}, -={rp_minus:.4f}")
    _require(rp_lfc > 0.90 and rs_lfc > 0.90, f"Low log2FC concordance: Pearson={rp_lfc:.4f}, Spearman={rs_lfc:.4f}")

    # 1-bp TSS peak shape correlation on top 10 active peaks (5 '+', 5 '-')
    top_indices = np.argsort(-bt_total)[:10]
    top_rows = [peak_rows[int(i)] for i in top_indices]
    rp_1bp = _check_1bp_profile_concordance(
        db, synth_dir, "top10.bed", top_rows, genome_fa, nmap_path, sig_5p
    )

    print(
        f"  Synthetic concordance (100 peaks, MAPQ>=20): "
        f"total Pearson r={rp_tot:.4f}, Spearman r={rs_tot:.4f} | "
        f"plus/minus Pearson={rp_plus:.4f}/{rp_minus:.4f} | "
        f"log2FC Pearson={rp_lfc:.4f}, Spearman={rs_lfc:.4f} | "
        f"1-bp TSS shape Pearson r={rp_1bp:.4f}"
    )

    return {
        "total_pearson": rp_tot,
        "total_spearman": rs_tot,
        "plus_pearson": rp_plus,
        "minus_pearson": rp_minus,
        "log2fc_pearson": rp_lfc,
        "log2fc_spearman": rs_lfc,
        "tss_1bp_pearson": rp_1bp,
        "repeat_unmasked_sum": int(rep_unmasked["total_count"].sum()),
        "repeat_masked_sum": int(rep_masked["total_count"].sum()),
    }


def _run_real_genome_concordance(
    work_dir: Path,
    genome_fasta: Path,
    gse_db_dir: Path,
    manifest_path: Path,
    root_dir: Path | None,
    bowtie2_sif: Path,
    samtools_sif: Path,
    threads: int,
    signal_external_id: str = "GSM5972732",
    signal_srr: str = "SRR18485969",
    input_srr: str = "SRR18485993",
) -> dict[str, Any]:
    """Run alignment concordance on a user-supplied reference genome FASTA for HepG2 rep1."""
    print(f"\n=== Check 3b: Real Genome Alignment Concordance ({genome_fasta}) ===")
    resolved_fasta = genome_fasta.resolve()
    real_dir = work_dir.resolve() / "real_concordance"
    real_dir.mkdir(parents=True, exist_ok=True)
    db = NascaDB(gse_db_dir)

    nmap_path = real_dir / f"{resolved_fasta.stem}.k20.nmap"
    nmap_hdr = db.build_mappability(resolved_fasta, nmap_path, tmp_dir=real_dir / "nmap_tmp")
    contig_lengths = {c["name"]: int(c["length"]) for c in nmap_hdr["contigs"]}

    # Locate prebuilt bowtie2 index alongside either symlink path or resolved FASTA target
    bt2_candidates: list[tuple[Path, str]] = []
    for fvar in dict.fromkeys((genome_fasta.absolute(), resolved_fasta)):
        bt2_candidates.extend(
            [
                (Path(str(fvar) + ".1.bt2"), ".1.bt2"),
                (Path(str(fvar.with_suffix("")) + ".1.bt2"), ".1.bt2"),
                (Path(str(fvar) + ".1.bt2l"), ".1.bt2l"),
                (Path(str(fvar.with_suffix("")) + ".1.bt2l"), ".1.bt2l"),
            ]
        )

    bt2_prefix: Path | None = None
    bind_dirs: list[Path] = [real_dir, genome_fasta.absolute().parent, resolved_fasta.parent]
    for cand, suffix in bt2_candidates:
        if cand.is_file():
            resolved_cand = cand.resolve()
            bt2_prefix = Path(str(resolved_cand).removesuffix(suffix))
            bind_dirs.append(resolved_cand.parent)
            break
    if bt2_prefix is None:
        bt2_prefix = real_dir / "bt2_idx"
        _run_apptainer(
            bowtie2_sif,
            bind_dirs,
            ["bowtie2-build", "--threads", str(threads), str(resolved_fasta), str(bt2_prefix)],
        )

    rows = _load_manifest_rows(manifest_path)
    by_srr = {r["srr"]: r for r in rows}
    sig_fq_gz = _resolve_fastq(by_srr[signal_srr], manifest_path, root_dir).resolve()
    inp_fq_gz = _resolve_fastq(by_srr[input_srr], manifest_path, root_dir).resolve()

    sig_trimmed = real_dir / f"{signal_srr}_trimmed.fastq"
    inp_trimmed = real_dir / f"{input_srr}_trimmed.fastq"
    _trim_fastq_for_bowtie2(sig_fq_gz, sig_trimmed)
    _trim_fastq_for_bowtie2(inp_fq_gz, inp_trimmed)

    sig_5p, n_sig_mapped = _align_and_count_5p_starts(
        sig_trimmed, bt2_prefix, real_dir / "sig.bam", bowtie2_sif, samtools_sif, bind_dirs, threads
    )
    inp_5p, n_inp_mapped = _align_and_count_5p_starts(
        inp_trimmed, bt2_prefix, real_dir / "inp.bam", bowtie2_sif, samtools_sif, bind_dirs, threads
    )

    # Bin aligned 5' starts into 200-bp windows, clamping end to contig length and skipping <20-bp tail stubs
    sig_bin_counts: dict[tuple[str, int], int] = {}
    for (chrom, _), pos_map in sig_5p.items():
        for pos, cnt in pos_map.items():
            b = (pos // 200) * 200
            sig_bin_counts[(chrom, b)] = sig_bin_counts.get((chrom, b), 0) + cnt

    inp_bin_counts: dict[tuple[str, int], int] = {}
    for (chrom, _), pos_map in inp_5p.items():
        for pos, cnt in pos_map.items():
            b = (pos // 200) * 200
            inp_bin_counts[(chrom, b)] = inp_bin_counts.get((chrom, b), 0) + cnt

    candidate_specs: list[tuple[str, int, bool]] = []
    seen_bins: set[tuple[str, int]] = set()
    for (chrom, b), _ in sorted(sig_bin_counts.items(), key=lambda kv: -kv[1])[:1200]:
        if (chrom, b) not in seen_bins:
            seen_bins.add((chrom, b))
            candidate_specs.append((chrom, b, True))
    for (chrom, b), _ in sorted(inp_bin_counts.items(), key=lambda kv: -kv[1])[:300]:
        if (chrom, b) not in seen_bins:
            seen_bins.add((chrom, b))
            candidate_specs.append((chrom, b, False))

    cand_bed_rows: list[tuple[str, int, int, str]] = []
    cand_is_sig: list[bool] = []
    for chrom, b, is_sig in candidate_specs:
        contig_len = contig_lengths.get(chrom)
        if contig_len is None or b >= contig_len:
            continue
        end = min(b + 200, contig_len)
        if end - b < 20:
            continue
        cand_bed_rows.append((chrom, b, end, f"win_{len(cand_bed_rows)}"))
        cand_is_sig.append(is_sig)

    cand_bed = real_dir / "real_candidates.bed"
    cand_bed.write_text(
        "\n".join(f"{c}\t{s}\t{e}\t{name}" for c, s, e, name in cand_bed_rows) + "\n",
        encoding="ascii",
    )

    cand_res = db.query(
        bed=cand_bed,
        fasta=resolved_fasta,
        mappability=nmap_path,
        where={"external_id": signal_external_id},
        include_input=True,
    )
    var_by_id = {r["locus_id"]: r for r in cand_res.var.to_dicts()}

    mappable_sig: list[int] = []
    mappable_inp: list[int] = []
    for idx, (_, _, _, name) in enumerate(cand_bed_rows):
        v = var_by_id[name]
        n_tot_k = int(v["n_kmers_total"])
        n_mask_k = int(v["n_kmers_masked"])
        if n_tot_k > 0 and (n_mask_k / n_tot_k) <= 0.05:
            if cand_is_sig[idx]:
                mappable_sig.append(idx)
            else:
                mappable_inp.append(idx)

    selected_indices = mappable_sig[:400] + mappable_inp[:100]
    n_filtered_masked = len(cand_bed_rows) - (len(mappable_sig) + len(mappable_inp))
    _require(
        len(selected_indices) >= 10,
        f"Expected >= 10 uniquely mappable windows, got {len(selected_indices)}",
    )

    bed_rows = [cand_bed_rows[idx] for idx in selected_indices]
    cand_by_id = {r["locus_id"]: r for r in cand_res.to_polars(dense=True).to_dicts()}
    n_tot = np.array([cand_by_id[name]["total_count"] for _, _, _, name in bed_rows], dtype=np.float64)
    n_lfc = np.array([cand_by_id[name]["log2fc_over_input"] for _, _, _, name in bed_rows], dtype=np.float64)
    _, _, bt_tot = _sum_5p_in_bed(sig_5p, bed_rows)
    _, _, bt_inp_tot = _sum_5p_in_bed(inp_5p, bed_rows)
    bt_sig_cpm = (bt_tot.astype(np.float64) / max(n_sig_mapped, 1)) * 1_000_000.0
    bt_inp_cpm = (bt_inp_tot.astype(np.float64) / max(n_inp_mapped, 1)) * 1_000_000.0
    bt_lfc = np.log2((bt_sig_cpm + 0.5) / (bt_inp_cpm + 0.5))

    rp, rs = _pearson_spearman(n_tot, bt_tot.astype(np.float64))
    rp_lfc, rs_lfc = _pearson_spearman(n_lfc, bt_lfc)
    _require(rp > 0.90 and rs > 0.90, f"Real genome concordance failed: Pearson={rp:.4f}, Spearman={rs:.4f}")
    _require(
        rp_lfc > 0.90 and rs_lfc > 0.90,
        f"Real genome log2FC concordance failed: Pearson={rp_lfc:.4f}, Spearman={rs_lfc:.4f}",
    )

    top_k = min(10, len(bed_rows))
    top_indices = np.argsort(-bt_tot)[:top_k]
    top_rows = [bed_rows[int(i)] for i in top_indices]
    rp_1bp = _check_1bp_profile_concordance(
        db,
        real_dir,
        "real_top_1bp.bed",
        top_rows,
        resolved_fasta,
        nmap_path,
        sig_5p,
        where={"external_id": signal_external_id},
    )

    print(
        f"  Real genome {signal_external_id} concordance ({len(bed_rows)} uniquely mappable peaks, "
        f"{n_filtered_masked} masked filtered): Pearson r={rp:.4f}, Spearman r={rs:.4f} | "
        f"log2FC Pearson={rp_lfc:.4f}, Spearman={rs_lfc:.4f} | 1-bp TSS shape Pearson r={rp_1bp:.4f}"
    )
    return {
        "real_pearson": rp,
        "real_spearman": rs,
        "real_log2fc_pearson": rp_lfc,
        "real_log2fc_spearman": rs_lfc,
        "real_tss_1bp_pearson": rp_1bp,
        "n_windows": len(bed_rows),
        "n_candidates": len(cand_bed_rows),
        "n_filtered_masked": n_filtered_masked,
    }


def run_check3_alignment_concordance(
    work_dir: Path,
    bowtie2_sif: Path,
    samtools_sif: Path,
    genome_fasta: Path | None,
    gse_db_dir: Path,
    manifest_path: Path,
    root_dir: Path | None,
    threads: int | None,
) -> dict[str, Any]:
    """Run synthetic alignment concordance and optional real-genome alignment concordance."""
    n_threads = threads if threads is not None else 8
    out = _run_synthetic_concordance(work_dir, bowtie2_sif, samtools_sif, n_threads)
    if genome_fasta is not None:
        real_stats = _run_real_genome_concordance(
            work_dir,
            genome_fasta,
            gse_db_dir,
            manifest_path,
            root_dir,
            bowtie2_sif,
            samtools_sif,
            n_threads,
        )
        out["real_genome"] = real_stats
    return out


def _generate_20k_loci_fasta(out_fa: Path, real_seqs: list[str], n_loci: int = 20_000) -> None:
    """Generate 20,000 x 200-bp realistic loci mixing real GSE199431 5' sequences with random genomic flanks."""
    if not real_seqs:
        raise RuntimeError("real_seqs must be non-empty when generating the 20k-loci FASTA")
    rng = np.random.default_rng(42)
    base_bytes = np.frombuffer(b"ACGT", dtype=np.uint8)
    promoter_list = list(HUMAN_PROMOTERS.values()) + list(MOUSE_PROMOTERS.values())

    with out_fa.open("w", encoding="ascii") as fh:
        # Pre-generate bulk random DNA buffer for speed
        rand_matrix = base_bytes[rng.integers(0, 4, size=(n_loci, 200), dtype=np.uint8)]
        for i in range(n_loci):
            if i < len(promoter_list):
                seq = promoter_list[i][:200]
            else:
                row = bytearray(rand_matrix[i].tobytes())
                # Embed 2 real GSE199431 5' sequences (+ and - orientations) inside most loci
                if i % 10 != 0:
                    s1 = real_seqs[i % len(real_seqs)][:45].encode("ascii")
                    pos1 = int(rng.integers(5, 60))
                    row[pos1 : pos1 + len(s1)] = s1
                    s2 = _revcomp(real_seqs[(i * 13 + 5) % len(real_seqs)][:45]).encode("ascii")
                    pos2 = int(rng.integers(110, 150))
                    row[pos2 : pos2 + len(s2)] = s2
                seq = row.decode("ascii")
            fh.write(f">peak_{i}\n{seq}\n")


def _build_scaled_500_db(
    scaled_dir: Path,
    manifest_rows: list[dict[str, str]],
    manifest_path: Path,
    root_dir: Path | None,
    threads: int | None,
) -> float:
    """Build a realistic 500-library Nasca DB across 4 x 125-library .nsc chunks from 12 real GSE199431 libraries."""
    t0 = time.perf_counter()
    if scaled_dir.exists():
        shutil.rmtree(scaled_dir)

    db = NascaDB(scaled_dir)
    db.init(k=20, chunk_target_libraries=125)

    # Group manifest rows by GSM (preserving all lanes for multi-lane GSMs).
    by_gsm: dict[str, list[dict[str, str]]] = {}
    for row in manifest_rows:
        gsm = row.get("gsm", "").strip()
        if gsm:
            by_gsm.setdefault(gsm, []).append(row)

    selected_pair_gsms = [
        ("GSM5972708", "GSM5972709"),  # human U2OS rep1
        ("GSM5972726", "GSM5972727"),  # human U2OS EGFP
        ("GSM5972732", "GSM5972733"),  # human HepG2 rep1
        ("GSM5972736", "GSM5972737"),  # human HEK293T rep1
        ("GSM5972744", "GSM5972745"),  # mouse BMDM SPRET rep1
        ("GSM5972740", "GSM5972741"),  # green_monkey Vero rep1
    ]
    template_groups: list[list[dict[str, str]]] = []
    for sig_g, inp_g in selected_pair_gsms:
        _require(sig_g in by_gsm and inp_g in by_gsm, f"Missing template GSM pair ({sig_g}, {inp_g}) in manifest")
        template_groups.extend([by_gsm[sig_g], by_gsm[inp_g]])

    max_workers = min(len(template_groups), threads) if threads is not None else min(len(template_groups), 8)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(
                core.count_library_fastqs,
                [str(_resolve_fastq(r, manifest_path, root_dir)) for r in rows],
                20,
                "csrna_input_se" if rows[0]["assay_type"] == "csRNA-seq_input" else "csrna_se",
                None,
                1,
            )
            for rows in template_groups
        ]
        counted_pool = [f.result() for f in futs]
    qc_pool = [c.qc_dict() for c in counted_pool]

    def _build_scaled_entry(global_idx: int, lid: int) -> tuple[int, Any, dict[str, Any]]:
        pair_idx, is_input = divmod(global_idx, 2)
        tpl_pair_idx = pair_idx % len(selected_pair_gsms)
        tpl_idx = tpl_pair_idx * 2 + is_input
        rows = template_groups[tpl_idx]
        row = rows[0]
        counted = counted_pool[tpl_idx]
        qc = qc_pool[tpl_idx]
        ext = f"SCALED_INP_{pair_idx:03d}" if is_input else f"SCALED_SIG_{pair_idx:03d}"
        flavor = "csrna_input_se" if is_input else "csrna_se"
        files = [
            {
                "run_accession": r.get("srr"),
                "mate": "R1",
                "fastq_path": str(_resolve_fastq(r, manifest_path, root_dir)),
                "fastq_bytes": int(r["fastq_bytes"]) if r.get("fastq_bytes") else None,
                "fastq_md5": r.get("fastq_md5"),
            }
            for r in rows
        ]
        rec = {
            "library_id": lid,
            "external_id": ext,
            "study_accession": "GSE199431_SCALED",
            "assay_type": row["assay_type"],
            "flavor": flavor,
            "adapter_seq": counted.adapter_seq,
            "umi_len": int(counted.umi_len),
            "sample_title": row.get("sample_title"),
            "species": row.get("species"),
            "organism": row.get("organism"),
            "taxonomy_id": int(row["taxonomy_id"]) if row.get("taxonomy_id") else None,
            "cell_type": row.get("cell_type"),
            "tissue": None,
            "disease": row.get("disease"),
            "genetic_perturbation": row.get("genetic_perturbation"),
            "treatment": row.get("treatment"),
            "strain": row.get("mouse_strain"),
            "replicate": row.get("replicate"),
            "library_layout": row.get("library_layout"),
            "platform": row.get("platform"),
            "extra_meta": {},
            "files": files,
            "qc": qc,
        }
        return lid, counted, rec

    # Build 500 libraries (250 signal + 250 paired controls) lazily across 4 chunks of 125 libraries each.
    with Catalog(scaled_dir) as cat:
        lib_ids = cat.reserve_library_ids(500)
        _require(lib_ids == list(range(1, 501)), f"Unexpected reserved lib_ids range: {lib_ids[:5]}..{lib_ids[-5:]}")

        studies = {"GSE199431_SCALED": {"title": "Scaled 500-library GSE199431 benchmark"}}
        chunks_payload: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
        pairs = [(f"SCALED_SIG_{pair_idx:03d}", f"SCALED_INP_{pair_idx:03d}") for pair_idx in range(250)]

        for start in range(0, 500, 125):
            slice_items = [
                _build_scaled_entry(global_idx, lib_ids[global_idx])
                for global_idx in range(start, start + 125)
            ]
            _, chunk_filename = cat.next_chunk_filename()
            chunk_path = cat.chunks_dir / chunk_filename
            chunk_meta = core.write_chunk(
                chunk_path,
                20,
                [(lid, counted) for lid, counted, _ in slice_items],
            )
            chunks_payload.append((chunk_filename, chunk_meta, [rec for _, _, rec in slice_items]))
            del slice_items

        _, n_paired = cat.register_batch(studies=studies, chunks=chunks_payload, pairs=pairs)
        _require(n_paired == 250, f"Expected 250 paired libraries in scaled DB, got {n_paired}")

    del counted_pool
    gc.collect()

    info = db.info()
    _require(info["n_active_libraries"] == 500, f"Expected 500 active libs, got {info['n_active_libraries']}")
    _require(info["n_active_chunks"] == 4, f"Expected 4 active chunks, got {info['n_active_chunks']}")
    _require(info["assays"] == {"csRNA-seq": 250, "csRNA-seq_input": 250}, f"Unexpected scaled assays: {info['assays']}")
    return time.perf_counter() - t0


def _run_query_worker(db_dir: Path, loci_fa: Path) -> dict[str, Any]:
    """Execute 20,000-peak query + AnnData + Polars serialization in a clean process and print JSON metrics."""
    db = NascaDB(db_dir)

    t0 = time.perf_counter()
    res = db.query(fasta=loci_fa, include_input=True)
    t_query = time.perf_counter() - t0

    t1 = time.perf_counter()
    adata = res.to_anndata()
    t_anndata = time.perf_counter() - t1

    t2 = time.perf_counter()
    df = res.to_polars(dense=False)
    t_polars = time.perf_counter() - t2

    end_to_end_s = t_query + t_anndata
    peak_rss_mb = _peak_rss_mb()

    return {
        "n_obs": int(adata.shape[0]),
        "n_vars": int(adata.shape[1]),
        "counts_nnz": int(res.total_counts.nnz),
        "input_nnz": int(res.input_counts.nnz) if res.input_counts is not None else 0,
        "polars_rows": int(df.height),
        "query_s": t_query,
        "anndata_s": t_anndata,
        "polars_s": t_polars,
        "end_to_end_s": end_to_end_s,
        "peak_rss_mb": peak_rss_mb,
    }


def _spawn_query_benchmark(db_dir: Path, loci_fa: Path) -> dict[str, Any]:
    """Run 20,000-peak query benchmark in a clean subprocess for isolated peak RSS measurement."""
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--internal-query-worker",
            "--worker-db",
            str(db_dir),
            "--worker-fasta",
            str(loci_fa),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Query benchmark worker failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def run_check4_20k_performance(
    work_dir: Path,
    gse_db_dir: Path,
    manifest_rows: list[dict[str, str]],
    manifest_path: Path,
    root_dir: Path | None,
    real_seqs: list[str],
    threads: int | None,
) -> dict[str, Any]:
    """Benchmark 20,000 x 200-bp query latency and peak RSS on 36-lib and scaled 500-lib DBs."""
    print("\n=== Check 4: 20,000-Peak (x 200 bp) Batch Performance Benchmark ===")
    loci_fa = work_dir / "loci_20k.fa"
    _generate_20k_loci_fasta(loci_fa, real_seqs, n_loci=20_000)

    # 1) 36-library real GSE199431 corpus
    m36 = _spawn_query_benchmark(gse_db_dir, loci_fa)
    _require(m36["n_obs"] == 18 and m36["n_vars"] == 20_000, f"Unexpected 36-lib shape: {m36}")
    _require(m36["counts_nnz"] > 0, "Expected nonzero hits in 36-lib 20k benchmark")
    _require(
        m36["end_to_end_s"] < 15.0,
        f"36-lib 20k-peak query exceeded 15s SLA: {m36['end_to_end_s']:.3f}s",
    )
    _require(
        m36["peak_rss_mb"] < 8192.0,
        f"36-lib 20k-peak query exceeded 8 GB RAM SLA: {m36['peak_rss_mb']:.1f} MB",
    )
    print(
        f"  36-lib GSE199431 (18 signal + 18 paired input x 20,000 loci): "
        f"query={m36['query_s']:.3f}s, anndata={m36['anndata_s']:.3f}s, "
        f"end_to_end={m36['end_to_end_s']:.3f}s (<15s), "
        f"polars={m36['polars_s']:.3f}s ({m36['polars_rows']:,} rows), "
        f"peak_rss={m36['peak_rss_mb']:.1f} MB (<8192 MB)"
    )

    # 2) Scaled 500-library DB (4 x 125-library chunks)
    scaled_dir = work_dir / "scaled_500_db"
    build_500_s = _build_scaled_500_db(scaled_dir, manifest_rows, manifest_path, root_dir, threads)
    scaled_chunk_bytes = sum(p.stat().st_size for p in (scaled_dir / "chunks").glob("*.nsc"))

    m500 = _spawn_query_benchmark(scaled_dir, loci_fa)
    _require(m500["n_obs"] == 250 and m500["n_vars"] == 20_000, f"Unexpected 500-lib shape: {m500}")
    _require(m500["counts_nnz"] > 0, "Expected nonzero hits in 500-lib 20k benchmark")
    _require(
        m500["end_to_end_s"] < 15.0,
        f"500-lib 20k-peak query exceeded 15s SLA: {m500['end_to_end_s']:.3f}s",
    )
    _require(
        m500["peak_rss_mb"] < 8192.0,
        f"500-lib 20k-peak query exceeded 8 GB RAM SLA: {m500['peak_rss_mb']:.1f} MB",
    )
    print(
        f"  500-lib scaled DB (250 signal + 250 paired input across 4 chunks, "
        f"{scaled_chunk_bytes / 1e6:.1f} MB, built in {build_500_s:.2f}s): "
        f"query={m500['query_s']:.3f}s, anndata={m500['anndata_s']:.3f}s, "
        f"end_to_end={m500['end_to_end_s']:.3f}s (<15s), "
        f"polars={m500['polars_s']:.3f}s ({m500['polars_rows']:,} rows), "
        f"peak_rss={m500['peak_rss_mb']:.1f} MB (<8192 MB)"
    )

    return {
        "bench_36_libs": m36,
        "bench_500_libs": m500,
        "scaled_500_build_s": build_500_s,
        "scaled_500_chunk_bytes": scaled_chunk_bytes,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the GSE199431 validation and benchmark script."""
    parser = argparse.ArgumentParser(description="End-to-end validation and benchmarks on GSE199431.")
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Working directory for validation DBs (defaults to an isolated TemporaryDirectory; cleaned up unless --keep).",
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Keep the working directory after validation finishes.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to GSE199431 meta.tsv (or set NASCA_VALIDATION_MANIFEST).",
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=DEFAULT_ROOT_DIR,
        help="Root directory for FASTQ paths (defaults to manifest parent dir, or set NASCA_VALIDATION_ROOT_DIR).",
    )
    parser.add_argument(
        "--genome-fasta",
        type=Path,
        default=None,
        help="Optional hg38 reference FASTA for real GSE199431 alignment concordance.",
    )
    parser.add_argument(
        "--bowtie2-sif",
        type=Path,
        default=DEFAULT_BOWTIE2_SIF,
        help="Path to bowtie2 Apptainer .sif (or set NASCA_BOWTIE2_SIF).",
    )
    parser.add_argument(
        "--samtools-sif",
        type=Path,
        default=DEFAULT_SAMTOOLS_SIF,
        help="Path to samtools Apptainer .sif (or set NASCA_SAMTOOLS_SIF).",
    )
    parser.add_argument("--threads", type=int, default=None, help="Worker thread count for ingestion and bowtie2.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON summary.")

    # Internal worker mode for isolated RSS benchmarking
    parser.add_argument("--internal-query-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-db", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--worker-fasta", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute end-to-end GSE199431 validation checks and clean up temporary work directory."""
    args = parse_args(argv)

    if args.internal_query_worker:
        _require(
            args.worker_db is not None and args.worker_fasta is not None,
            "--internal-query-worker requires --worker-db and --worker-fasta",
        )
        metrics = _run_query_worker(args.worker_db, args.worker_fasta)
        print(json.dumps(metrics))
        return 0

    _preflight_checks(
        manifest_path=args.manifest,
        bowtie2_sif=args.bowtie2_sif,
        samtools_sif=args.samtools_sif,
        genome_fasta=args.genome_fasta,
    )

    tmp_dir_ctx: tempfile.TemporaryDirectory[str] | None = None
    if args.work_dir is not None:
        work_dir = args.work_dir.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)
    elif args.keep:
        work_dir = Path(tempfile.mkdtemp(prefix="nasca_gse199431_validation_")).resolve()
    else:
        tmp_dir_ctx = tempfile.TemporaryDirectory(prefix="nasca_gse199431_validation_")
        work_dir = Path(tmp_dir_ctx.name).resolve()

    t_total0 = time.perf_counter()

    root_dir = args.root_dir if args.root_dir is not None else args.manifest.parent
    try:
        c1 = run_check1_ingest_and_compaction(
            work_dir=work_dir,
            manifest_path=args.manifest,
            root_dir=root_dir,
            threads=args.threads,
        )
        c2 = run_check2_biological_signals(c1["db_dir"])
        c3 = run_check3_alignment_concordance(
            work_dir=work_dir,
            bowtie2_sif=args.bowtie2_sif,
            samtools_sif=args.samtools_sif,
            genome_fasta=args.genome_fasta,
            gse_db_dir=c1["db_dir"],
            manifest_path=args.manifest,
            root_dir=root_dir,
            threads=args.threads,
        )
        c4 = run_check4_20k_performance(
            work_dir=work_dir,
            gse_db_dir=c1["db_dir"],
            manifest_rows=c1["manifest_rows"],
            manifest_path=args.manifest,
            root_dir=root_dir,
            real_seqs=c1["real_seqs"],
            threads=args.threads,
        )
        total_elapsed = time.perf_counter() - t_total0
        summary = {
            "total_validation_s": total_elapsed,
            "parent_peak_rss_mb": _peak_rss_mb(),
            "check1": {k: v for k, v in c1.items() if k not in ("db_dir", "manifest_rows", "real_seqs")},
            "check2": c2,
            "check3": c3,
            "check4": c4,
        }
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\nALL GSE199431 VALIDATION CHECKS PASSED in {total_elapsed:.2f}s "
            f"(parent peak RSS: {summary['parent_peak_rss_mb']:.1f} MB)"
        )
        return 0
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()
            print(f"Cleaned up temporary validation directory: {work_dir}")
        elif not args.keep and work_dir.exists():
            shutil.rmtree(work_dir)
            print(f"Cleaned up temporary validation directory: {work_dir}")


if __name__ == "__main__":
    raise SystemExit(main())
