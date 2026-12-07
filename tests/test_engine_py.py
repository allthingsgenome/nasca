"""Tests for persistent PyO3 QueryEngine and PreparedLoci columnar serialization."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
from pathlib import Path

import pytest

from nasca import NascaDB, _core
from nasca.catalog import Catalog
from nasca.fasta import prepare_loci_from_bed, prepare_loci_from_sequences


def _write_fastq_gz(path: Path, reads: list[str]) -> None:
    with gzip.open(path, "wt", encoding="ascii") as fh:
        for i, seq in enumerate(reads):
            fh.write(f"@r{i}\n{seq}\n+\n{'I' * len(seq)}\n")


def test_py_query_engine_parity_hot_reload_and_concurrency(tmp_path: Path) -> None:
    db_path = tmp_path / "db"
    db = NascaDB(db_path)
    db.init(k=20, chunk_target_libraries=2)

    adapter = "AGATCGGAAGAGCACACGTCT"
    seq1 = "ACGTTCGAGCATCGATCGTAGCTAGCTA"
    seq2 = "TGCATGCAACGTTCGAGCATCGATCGTA"

    fq1 = tmp_path / "lib1.fastq.gz"
    fq2 = tmp_path / "lib2.fastq.gz"
    _write_fastq_gz(fq1, [seq1 + adapter] * 5)
    _write_fastq_gz(fq2, [seq2 + adapter] * 3 + [seq1 + adapter] * 2)

    db.index_library([fq1], external_id="LIB_1", assay_type="csRNA-seq", study_accession="S1")
    db.index_library([fq2], external_id="LIB_2", assay_type="csRNA-seq", study_accession="S1")

    engine = _core.QueryEngine(20, interactive_threads=2, batch_threads=2, cache_blocks=8)
    assert engine.chunk_count() == 0
    assert engine.generation() == 0

    with Catalog(db_path, read_only=True) as cat:
        chunks = cat.get_active_chunks()
        libs = cat.query_libraries()

    specs = [
        (db_path / "chunks" / c["filename"], int(c["file_bytes"]), int(c["checksum_xxh64"], 16))
        for c in chunks
    ]
    stats = engine.reload_chunks(specs)
    assert stats["chunks_loaded"] == len(specs)
    assert stats["chunks_opened"] == len(specs)
    assert stats["chunks_reused"] == 0
    assert stats["generation"] == 1
    assert engine.chunk_count() == len(specs)

    # Re-reload unchanged chunks -> all reused.
    stats2 = engine.reload_chunks(specs)
    assert stats2["chunks_reused"] == len(specs)
    assert stats2["chunks_opened"] == 0
    assert stats2["generation"] == 2

    loci, _ = prepare_loci_from_sequences([("l1", seq1), ("l2", seq2)], k=20)
    scan_libs = [(int(r["library_id"]), int(r["effective_reads"]), True) for r in libs]
    opts = {"k": 20}
    chunk_paths = [s[0] for s in specs]

    expected_agg = _core.query_aggregate(chunk_paths, loci, scan_libs, opts)
    expected_prof = _core.query_profile(chunk_paths, loci, scan_libs, opts)

    for lane in ("interactive", "batch"):
        assert engine.query_aggregate(loci, scan_libs, opts, lane=lane) == expected_agg
        assert engine.query_profile(loci, scan_libs, opts, lane=lane) == expected_prof

    with pytest.raises(ValueError, match="lane"):
        engine.query_aggregate(loci, scan_libs, opts, lane="unknown")

    # Compact DB on disk (unlinking old chunk files), verify concurrent queries + reload.
    db.compact()
    with Catalog(db_path, read_only=True) as cat:
        new_chunks = cat.get_active_chunks()
    new_specs = [
        (db_path / "chunks" / c["filename"], int(c["file_bytes"]), int(c["checksum_xxh64"], 16))
        for c in new_chunks
    ]

    def _run_query(idx: int) -> dict:
        lane = "interactive" if idx % 2 == 0 else "batch"
        return engine.query_aggregate(loci, scan_libs, opts, lane=lane)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_run_query, i) for i in range(8)]
        reload_stats = engine.reload_chunks(new_specs)
        for fut in futs:
            assert fut.result() == expected_agg

    assert reload_stats["chunks_loaded"] == 1
    assert reload_stats["chunks_opened"] == 1
    assert reload_stats["chunks_removed"] == len(specs)
    assert engine.query_aggregate(loci, scan_libs, opts, lane="interactive") == expected_agg


def test_prepared_loci_columnar_roundtrip_with_nmap_and_softmask(tmp_path: Path) -> None:
    fa = tmp_path / "ref.fa"
    seq = "ACGTTCGAGCATCGATCGTAGCTAGCTAccggTTAAGGCCAAACGTTCGAGCATCGATCGTAGCTAGCTA"
    fa.write_text(f">chr1\n{seq}\n", encoding="ascii")
    nmap = tmp_path / "ref.k20.nmap"
    _core.build_mappability(fa, 20, nmap)

    bed = tmp_path / "peaks.bed"
    bed.write_text("chr1\t5\t35\tp1\t0\t+\nchr1\t20\t60\tp2\t0\t.\n", encoding="ascii")

    prepared, _ = prepare_loci_from_bed(
        bed, fa, k=20, mappability_path=nmap, stranded=True, mask_softmasked=True
    )
    packed = prepared.to_columnar_bytes()
    rebuilt = _core.PreparedLoci.from_columnar(
        packed["sequences"],
        packed["seq_offsets"],
        packed["plus_starts"],
        packed["plus_ends"],
        packed["minus_starts"],
        packed["minus_ends"],
        packed["strand_flags"],
        plus_masks=packed["plus_masks"],
        plus_mask_offsets=packed["plus_mask_offsets"],
        minus_masks=packed["minus_masks"],
        minus_mask_offsets=packed["minus_mask_offsets"],
        mask_softmasked=False,
        k=20,
    )
    assert len(rebuilt) == len(prepared) == 2

    # Run a query against a real DB using both prepared and rebuilt -> byte-identical output.
    db_path = tmp_path / "db"
    db = NascaDB(db_path)
    db.init(k=20)
    fq = tmp_path / "r.fastq.gz"
    _write_fastq_gz(fq, [seq[5:35].upper() + "AGATCGGAAGAGCACACGTCT"] * 4)
    db.index_library([fq], external_id="L1", assay_type="csRNA-seq")
    with Catalog(db_path, read_only=True) as cat:
        c = cat.get_active_chunks()[0]
        lib = cat.query_libraries()[0]
    chunk_paths = [db_path / "chunks" / c["filename"]]
    scan_libs = [(int(lib["library_id"]), int(lib["effective_reads"]), True)]

    out1 = _core.query_aggregate(chunk_paths, prepared, scan_libs, {"k": 20})
    out2 = _core.query_aggregate(chunk_paths, rebuilt, scan_libs, {"k": 20})
    assert out1 == out2
