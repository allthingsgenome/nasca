from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sqlite3
import stat
import tomllib

import numpy as np
import pytest

from conftest import ADAPTER, KMER_A, KMER_B, KMER_C, KMER_SOFT, revcomp


def test_init_db_and_config_validation(tmp_path: Path) -> None:
    from nasca.config import NascaConfig, init_db, load_config

    db_path = tmp_path / "nasca_db"
    cfg = init_db(db_path, k=20, chunk_target_libraries=64)
    assert isinstance(cfg, NascaConfig)
    assert cfg.format_version == 1
    assert cfg.k == 20
    assert cfg.chunk_target_libraries == 64

    toml_path = db_path / "nasca.toml"
    sqlite_path = db_path / "catalog.sqlite"
    chunks_dir = db_path / "chunks"

    assert toml_path.is_file()
    assert sqlite_path.is_file()
    assert chunks_dir.is_dir()

    parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    assert parsed == {
        "format_version": 1,
        "k": 20,
        "chunk_target_libraries": 64,
    }

    loaded = load_config(db_path)
    assert loaded == cfg

    conn = sqlite3.connect(sqlite_path)
    try:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(journal_mode).lower() == "wal"
    finally:
        conn.close()

    # Re-initializing an existing non-empty DB must fail.
    with pytest.raises(FileExistsError):
        init_db(db_path)

    # Initializing inside an existing empty directory is clean and allowed.
    empty_dir = tmp_path / "empty_clean_dir"
    empty_dir.mkdir()
    cfg_empty = init_db(empty_dir)
    assert cfg_empty.k == 20
    assert cfg_empty.chunk_target_libraries == 128

    # Invalid k values and chunk_target_libraries must raise ValueError.
    for bad_k in (15, 33, 0, -1):
        with pytest.raises(ValueError):
            init_db(tmp_path / f"bad_k_{bad_k}", k=bad_k)

    for bad_target in (0, 65536):
        with pytest.raises(ValueError):
            init_db(tmp_path / f"bad_t_{bad_target}", chunk_target_libraries=bad_target)

    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing_db")


def test_catalog_study_multifile_pairing_and_queries(tmp_path: Path) -> None:
    from nasca.catalog import Catalog
    from nasca.config import init_db

    db_path = tmp_path / "db"
    init_db(db_path, k=20, chunk_target_libraries=128)

    with Catalog(db_path) as cat:
        study_id = cat.upsert_study(
            accession="GSE199431",
            srp="SRP365800",
            bioproject="PRJNA820000",
            pmid="36000000",
            title="Nascent csRNA-seq across species",
        )
        # Upsert is idempotent and updates non-None fields cleanly.
        study_id_again = cat.upsert_study(accession="GSE199431", doi="10.1000/nasca")
        assert study_id_again == study_id

        study2_id = cat.upsert_study(accession="GSE200000", title="Secondary mouse study")
        assert study2_id != study_id

        reserved = cat.reserve_library_ids(3)
        assert reserved == [1, 2, 3]
        assert cat.reserve_library_ids(0) == []

        cid_seq, chunk_fn = cat.next_chunk_filename()
        assert cid_seq == 1
        assert chunk_fn == "chunk_000001.nsc"

        # Use an unsigned 64-bit checksum > i64::MAX to verify SQLite text storage.
        high_u64_checksum = (1 << 63) + 0x123456789ABCDEF

        chunk_id = cat.register_chunk_and_libraries(
            chunk_filename=chunk_fn,
            chunk_meta={
                "k": 20,
                "n_libraries": 3,
                "n_kmers": 1500,
                "n_postings": 2100,
                "file_bytes": 4096,
                "checksum_xxh64": high_u64_checksum,
                "library_ids": [1, 2, 3],
            },
            library_records=[
                {
                    "library_id": 1,
                    "external_id": "GSM5972708",
                    "study_id": study_id,
                    "sample_title": "U2OS csRNA-seq",
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                    "species": "human",
                    "organism": "Homo sapiens",
                    "taxonomy_id": 9606,
                    "cell_type": "U2OS",
                    "treatment": "DMSO",
                    "extra_meta": {"enriched.tissue": "Brain"},
                    "files": [
                        {
                            "run_accession": "SRR18486002",
                            "mate": "R1",
                            "fastq_path": "/data/SRR18486002_L001.fastq.gz",
                            "fastq_bytes": 1000,
                            "fastq_md5": "aaa111",
                        },
                        {
                            "run_accession": "SRR18486003",
                            "mate": "R1",
                            "fastq_path": "/data/SRR18486002_L002.fastq.gz",
                            "fastq_bytes": 1100,
                            "fastq_md5": "bbb222",
                        },
                    ],
                    "qc": {
                        "total_reads": 100,
                        "kept_reads": 85,
                        "effective_reads": 85,
                        "adapter_trimmed_reads": 80,
                        "too_short_reads": 10,
                        "filtered_reads": 5,
                        "unique_kmers": 60,
                        "singleton_kmers": 40,
                        "median_insert_len": 29,
                    },
                },
                {
                    "library_id": 2,
                    "external_id": "GSM5972709",
                    "study_id": study_id,
                    "sample_title": "U2OS csRNA-seq input",
                    "assay_type": "csRNA-seq_input",
                    "flavor": "csrna_input_se",
                    "species": "human",
                    "organism": "Homo sapiens",
                    "taxonomy_id": 9606,
                    "cell_type": "U2OS",
                    "treatment": "DMSO",
                    "files": [
                        {
                            "run_accession": "SRR18485984",
                            "mate": "R1",
                            "fastq_path": "/data/SRR18485984.fastq.gz",
                            "fastq_bytes": 900,
                            "fastq_md5": "ccc333",
                        }
                    ],
                    "qc": {
                        "total_reads": 120,
                        "kept_reads": 110,
                        "effective_reads": 110,
                        "adapter_trimmed_reads": 115,
                        "too_short_reads": 8,
                        "filtered_reads": 2,
                        "unique_kmers": 70,
                        "singleton_kmers": 35,
                        "median_insert_len": 23,
                    },
                },
                {
                    "library_id": 3,
                    "external_id": "GSM6000001",
                    "study_id": study2_id,
                    "sample_title": "BMDM csRNA-seq",
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                    "species": "mouse",
                    "organism": "Mus musculus",
                    "taxonomy_id": 10090,
                    "cell_type": "BMDM",
                    "files": [
                        {
                            "run_accession": "SRR20000001",
                            "mate": "R1",
                            "fastq_path": "/data/SRR20000001.fastq.gz",
                        }
                    ],
                    "qc": {
                        "total_reads": 50,
                        "kept_reads": 45,
                        "effective_reads": 45,
                        "adapter_trimmed_reads": 40,
                        "too_short_reads": 3,
                        "filtered_reads": 2,
                        "unique_kmers": 30,
                        "singleton_kmers": 15,
                        "median_insert_len": 31,
                    },
                },
            ],
        )
        assert chunk_id == 1

        # Link signal -> control strictly.
        linked = cat.resolve_paired_controls([("GSM5972708", "GSM5972709")])
        assert linked == 1

        # Reversed control -> signal link must be rejected.
        with pytest.raises(ValueError):
            cat.resolve_paired_controls([("GSM5972709", "GSM5972708")])

        # Verify multi-file registration & QC persistence.
        files_lib1 = cat.get_library_files(1)
        assert len(files_lib1) == 2
        assert [f["run_accession"] for f in files_lib1] == ["SRR18486002", "SRR18486003"]

        qc_lib1 = cat.get_library_qc(1)
        assert qc_lib1 is not None
        assert qc_lib1["effective_reads"] == 85
        assert qc_lib1["median_insert_len"] == 29

        # Verify pairing direction and metadata queries.
        human_signal = cat.query_libraries(
            {"species": "human", "assay_type": "csRNA-seq", "study_gse": "GSE199431"}
        )
        assert len(human_signal) == 1
        assert human_signal[0]["external_id"] == "GSM5972708"
        assert human_signal[0]["paired_control_library_id"] == 2
        assert human_signal[0]["cell_type"] == "U2OS"
        assert human_signal[0]["effective_reads"] == 85

        controls = cat.query_libraries({"assay_type": "csRNA-seq_input"})
        assert len(controls) == 1
        assert controls[0]["paired_control_library_id"] is None

        multi_cell = cat.query_libraries({"cell_type": ["U2OS", "BMDM"]})
        assert [r["external_id"] for r in multi_cell] == [
            "GSM5972708",
            "GSM5972709",
            "GSM6000001",
        ]
        assert cat.query_libraries({"cell_type": []}) == []

        with pytest.raises(ValueError):
            cat.query_libraries({"bad_col; DROP TABLE libraries": "x"})

        chunks = cat.get_active_chunks()
        assert len(chunks) == 1
        assert chunks[0]["filename"] == "chunk_000001.nsc"
        assert chunks[0]["library_ids"] == [1, 2, 3]
        assert chunks[0]["checksum_xxh64"] == f"{high_u64_checksum:016x}"
        assert cat.get_active_chunks(library_ids=[2]) == chunks
        assert cat.get_active_chunks(library_ids=[999]) == []

        # Atomic transaction rollback check: invalid study_id on 2nd library rolls back all.
        bad_ids = cat.reserve_library_ids(2)
        _, bad_fn = cat.next_chunk_filename()
        with pytest.raises(sqlite3.IntegrityError):
            cat.register_chunk_and_libraries(
                chunk_filename=bad_fn,
                chunk_meta={
                    "k": 20,
                    "n_libraries": 2,
                    "n_kmers": 10,
                    "n_postings": 10,
                    "file_bytes": 128,
                    "checksum_xxh64": 12345,
                    "library_ids": bad_ids,
                },
                library_records=[
                    {
                        "library_id": bad_ids[0],
                        "external_id": "SHOULD_ROLLBACK_1",
                        "study_id": study_id,
                        "assay_type": "csRNA-seq",
                        "flavor": "csrna_se",
                    },
                    {
                        "library_id": bad_ids[1],
                        "external_id": "SHOULD_ROLLBACK_2",
                        "study_id": 999999,  # Invalid FK
                        "assay_type": "csRNA-seq",
                        "flavor": "csrna_se",
                    },
                ],
            )
        assert cat.query_libraries({"external_id": "SHOULD_ROLLBACK_1"}) == []
        assert len(cat.get_active_chunks()) == 1

    # Reopening Catalog persists monotonic sequences cleanly.
    with Catalog(db_path) as cat2:
        next_ids = cat2.reserve_library_ids(1)
        assert next_ids == [6]
        _, next_fn = cat2.next_chunk_filename()
        assert next_fn == "chunk_000003.nsc"


def test_update_metadata_soft_delete_and_swap_chunks(tmp_path: Path) -> None:
    from nasca.catalog import Catalog
    from nasca.config import init_db

    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    with Catalog(db_path) as cat:
        sid = cat.upsert_study("GSE999999")
        lib_ids = cat.reserve_library_ids(2)
        _, fn1 = cat.next_chunk_filename()
        c1 = cat.register_chunk_and_libraries(
            fn1,
            {
                "k": 20,
                "n_libraries": 2,
                "n_kmers": 100,
                "n_postings": 150,
                "file_bytes": 1024,
                "checksum_xxh64": 111,
                "library_ids": lib_ids,
            },
            [
                {
                    "library_id": lib_ids[0],
                    "external_id": "LIB_SIG",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                    "cell_type": "HeLa",
                    "extra_meta": {"note": "initial"},
                },
                {
                    "library_id": lib_ids[1],
                    "external_id": "LIB_CTRL",
                    "study_id": sid,
                    "assay_type": "csRNA-seq_input",
                    "flavor": "csrna_input_se",
                    "cell_type": "HeLa",
                },
            ],
        )
        cat.resolve_paired_controls([("LIB_SIG", "LIB_CTRL")])

        chunks_before = cat.get_active_chunks()
        cat.update_metadata(
            "LIB_SIG",
            {
                "cell_type": "U2OS",
                "treatment": "IFN_gamma",
                "extra_meta": {"curated_by": "test"},
            },
        )
        assert cat.get_active_chunks() == chunks_before
        updated = cat.query_libraries({"external_id": "LIB_SIG"})[0]
        assert updated["cell_type"] == "U2OS"
        assert updated["treatment"] == "IFN_gamma"
        assert updated["extra_meta"] == {"note": "initial", "curated_by": "test"}

        with pytest.raises(ValueError):
            cat.update_metadata("LIB_SIG", {"flavor": "csrna_input_se"})
        with pytest.raises(ValueError):
            cat.update_metadata("LIB_SIG", {"nonexistent_column": "x"})

        # Soft-delete control: hides it from query_libraries, clears paired link, preserves chunk.
        cat.soft_delete_library("LIB_CTRL")
        assert cat.query_libraries({"external_id": "LIB_CTRL"}) == []
        assert len(cat.query_libraries({"external_id": "LIB_CTRL"}, include_inactive=True)) == 1
        assert cat.query_libraries({"external_id": "LIB_SIG"})[0]["paired_control_library_id"] is None
        assert len(cat.get_active_chunks()) == 1
        assert cat.get_active_chunks()[0]["library_ids"] == lib_ids

        # Re-ingesting a library with the same external_id after soft-delete works cleanly.
        new_id = cat.reserve_library_ids(1)[0]
        _, fn2 = cat.next_chunk_filename()
        c2 = cat.register_chunk_and_libraries(
            fn2,
            {
                "k": 20,
                "n_libraries": 1,
                "n_kmers": 80,
                "n_postings": 80,
                "file_bytes": 512,
                "checksum_xxh64": 222,
                "library_ids": [new_id],
            },
            [
                {
                    "library_id": new_id,
                    "external_id": "LIB_CTRL",
                    "study_id": sid,
                    "assay_type": "csRNA-seq_input",
                    "flavor": "csrna_input_se",
                    "cell_type": "U2OS",
                }
            ],
        )

        # Swap compacted chunks.
        _, fn_compact = cat.next_chunk_filename()
        c_compact = cat.swap_compacted_chunks(
            old_chunk_ids=[c1, c2],
            new_chunk_filename=fn_compact,
            new_chunk_meta={
                "k": 20,
                "n_libraries": 2,
                "n_kmers": 140,
                "n_postings": 190,
                "file_bytes": 900,
                "checksum_xxh64": 333,
                "library_ids": [lib_ids[0], new_id],
            },
        )
        active_chunks = cat.get_active_chunks()
        assert len(active_chunks) == 1
        assert active_chunks[0]["chunk_id"] == c_compact
        assert active_chunks[0]["filename"] == fn_compact
        assert active_chunks[0]["library_ids"] == [lib_ids[0], new_id]

        summary = cat.summary()
        assert summary["n_studies"] == 1
        assert summary["n_active_libraries"] == 2
        assert summary["n_inactive_libraries"] == 1
        assert summary["n_active_chunks"] == 1
        assert summary["n_inactive_chunks"] == 2
        assert summary["total_chunk_bytes"] == 900


def test_core_bindings_roundtrip_and_queries(tmp_path: Path, fastq_writer, fasta_writer) -> None:
    import nasca._core as core

    kmer_a = KMER_A
    kmer_b = KMER_B
    adapter = ADAPTER

    fq1 = fastq_writer(
        "lib1_L1.fastq.gz",
        [
            ("@r1", kmer_a + adapter, "I" * (20 + len(adapter))),
            ("@r2", kmer_a + "AGATC", "I" * 25),
            ("@r3", "ACGTACGTAC" + adapter, "I" * (10 + len(adapter))),  # too short
        ],
    )
    fq2 = fastq_writer(
        "lib1_L2.fastq.gz",
        [
            ("@r4", kmer_b + "AAAAA", "I" * 25),
        ],
    )
    fq_ctrl = fastq_writer(
        "ctrl.fastq.gz",
        [
            ("@c1", kmer_b + adapter, "I" * (20 + len(adapter))),
            ("@c2", kmer_b + adapter, "I" * (20 + len(adapter))),
        ],
    )

    counted_sig = core.count_library_fastqs([str(fq1), str(fq2)], 20, "csrna_se")
    assert counted_sig.k == 20
    qc_sig = counted_sig.qc_dict()
    assert qc_sig["total_reads"] == 4
    assert qc_sig["kept_reads"] == 3
    assert qc_sig["effective_reads"] == 3
    assert qc_sig["adapter_trimmed_reads"] == 3
    assert qc_sig["too_short_reads"] == 1
    assert qc_sig["filtered_reads"] == 0
    assert qc_sig["unique_kmers"] == 2
    assert qc_sig["singleton_kmers"] == 1

    counted_ctrl = core.count_library_fastqs([str(fq_ctrl)], 20, "csrna_input_se")
    assert counted_ctrl.qc_dict()["kept_reads"] == 2

    # Error mapping checks.
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq1)], 15, "csrna_se")
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq1)], 20, "unknown_flavor")
    with pytest.raises(OSError):
        core.count_library_fastqs([str(tmp_path / "missing.fastq.gz")], 20, "csrna_se")

    chunk1_path = tmp_path / "chunk_1.nsc"
    meta1 = core.write_chunk(str(chunk1_path), 20, [(10, counted_sig), (20, counted_ctrl)])
    expected_keys = {
        "version",
        "k",
        "block_size",
        "posting_block_size",
        "page_size",
        "n_kmers",
        "n_postings",
        "n_libraries",
        "library_ids",
        "checksum_xxh64",
        "file_bytes",
    }
    assert expected_keys.issubset(meta1.keys())
    assert meta1["k"] == 20
    assert meta1["n_libraries"] == 2
    assert meta1["library_ids"] == [10, 20]
    assert meta1["n_kmers"] == 2
    assert meta1["n_postings"] == 3

    verified = core.verify_chunk(str(chunk1_path))
    assert verified["k"] == 20
    assert verified["library_ids"] == [10, 20]
    assert verified["checksum_xxh64"] == meta1["checksum_xxh64"]

    # Mismatched k between write_chunk and CountedLibrary raises ValueError.
    with pytest.raises(ValueError):
        core.write_chunk(str(tmp_path / "bad_k.nsc"), 21, [(10, counted_sig)])

    # Corrupt chunk triggers RuntimeError (ChecksumMismatch).
    corrupt_path = tmp_path / "corrupt.nsc"
    raw_bytes = bytearray(chunk1_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    corrupt_path.write_bytes(raw_bytes)
    with pytest.raises(RuntimeError):
        core.verify_chunk(str(corrupt_path))

    # Compact keeping only library 10.
    compacted_path = tmp_path / "compacted.nsc"
    meta_c = core.compact_chunks([str(chunk1_path)], str(compacted_path), [10], 20)
    assert expected_keys.issubset(meta_c.keys())
    assert meta_c["library_ids"] == [10]
    assert meta_c["n_libraries"] == 1

    # Mappability build & reader round-trip.
    # chr1 has kmer_a once and kmer_b twice -> kmer_a unique (+), kmer_b non-unique.
    fasta_path = fasta_writer(
        "genome.fa",
        [("chr1", f"{kmer_a}NNNNN{kmer_b}CCCCC{kmer_b}")],
    )
    nmap_path = tmp_path / "genome.k20.nmap"
    nmap_header = core.build_mappability(str(fasta_path), 20, str(nmap_path))
    assert nmap_header["k"] == 20
    assert nmap_header["total_bases"] == 70
    assert nmap_header["unique_plus"] == 25
    assert nmap_header["unique_minus"] == 25

    reader = core.PyMappabilityReader(str(nmap_path))
    assert reader.header()["contig_digest_xxh64"] == nmap_header["contig_digest_xxh64"]
    contig_len = nmap_header["contigs"][0]["length"]
    reader.validate_contigs([("chr1", contig_len)])
    with pytest.raises(ValueError):
        reader.validate_contigs([("chr1", contig_len + 1)])

    mask_plus = reader.masked_positions("chr1", 0, 26, True)
    assert mask_plus[0] is False  # kmer_a at pos 0 is unique
    assert mask_plus[25] is True  # kmer_b at pos 25 is duplicated

    # query_aggregate + query_profile returning flat little-endian bytes buffers.
    seq = f"{kmer_a}CCCCC{kmer_b}"
    loci = [
        {
            "sequence": seq,
            "plus_start": 0,
            "plus_end": len(seq) - 20 + 1,
            "minus_start": 19,
            "minus_end": len(seq),
            "query_plus": True,
            "query_minus": True,
        }
    ]
    libs = [(10, 3, True), (20, 2, False)]
    agg = core.query_aggregate([str(chunk1_path)], loci, libs, {"k": 20})

    plus_rows = np.frombuffer(agg["plus_rows"], dtype="<u4")
    plus_cols = np.frombuffer(agg["plus_cols"], dtype="<u4")
    plus_vals = np.frombuffer(agg["plus_vals"], dtype="<u4")
    total_vals = np.frombuffer(agg["total_vals"], dtype="<u4")
    n_kmers_hit_any = np.frombuffer(agg["n_kmers_hit_any"], dtype="<u4")

    assert list(zip(plus_rows.tolist(), plus_cols.tolist(), plus_vals.tolist())) == [
        (0, 0, 3),  # lib 10: kmer_a (2) + kmer_b (1)
        (1, 0, 2),  # lib 20: kmer_b (2)
    ]
    assert total_vals.tolist() == [3, 2]
    assert n_kmers_hit_any.tolist() == [2]

    prof = core.query_profile([str(chunk1_path)], loci, libs, {"k": 20})
    p_locus = np.frombuffer(prof["locus_idx"], dtype="<u4")
    p_pos = np.frombuffer(prof["pos"], dtype="<u4")
    p_lib = np.frombuffer(prof["library_idx"], dtype="<u4")
    p_plus = np.frombuffer(prof["plus_count"], dtype="<u4")
    p_minus = np.frombuffer(prof["minus_count"], dtype="<u4")
    p_mult_p = np.frombuffer(prof["locus_multiplicity_plus"], dtype="<u2")
    p_mask_p = np.frombuffer(prof["is_masked_plus"], dtype="u1")

    assert p_locus.tolist() == [0, 0, 0]
    assert p_pos.tolist() == [0, 25, 25]
    assert p_lib.tolist() == [0, 0, 1]
    assert p_plus.tolist() == [2, 1, 2]
    assert p_minus.tolist() == [0, 0, 0]
    assert p_mult_p.tolist() == [1, 1, 1]
    assert p_mask_p.tolist() == [0, 0, 0]


def test_edge_cases_and_validation_guards(tmp_path: Path, fasta_writer) -> None:
    import nasca._core as core
    from nasca.catalog import Catalog
    from nasca.config import init_db

    # Negative inputs in PyO3 bindings map cleanly to ValueError (not OverflowError).
    fasta_path = fasta_writer("g.fa", [("chr1", "ACGTTCGAGCATCGATCGTA")])
    nmap_path = tmp_path / "g.k20.nmap"
    core.build_mappability(str(fasta_path), 20, str(nmap_path))
    reader = core.PyMappabilityReader(str(nmap_path))
    with pytest.raises(ValueError):
        reader.validate_contigs([("chr1", -1)])
    with pytest.raises(ValueError):
        reader.masked_positions("chr1", -1, 5, True)
    with pytest.raises(ValueError):
        core.query_aggregate([], [], [(-1, 10, True)], {"k": 20})
    with pytest.raises(ValueError):
        core.query_aggregate([], [], [(1, -5, True)], {"k": 20})
    with pytest.raises(ValueError):
        core.query_aggregate([], [], [], {"k": 20, "min_run_count": -1})
    with pytest.raises(ValueError):
        core.query_aggregate([], [], [], {"k": 20, "unknown_opt": True})

    # Catalog pairing & compaction k-mismatch guards + replace_existing=True.
    db_path = tmp_path / "db"
    init_db(db_path, k=20)
    with Catalog(db_path) as cat:
        sid = cat.upsert_study("GSE111111")
        ids = cat.reserve_library_ids(2)
        _, fn1 = cat.next_chunk_filename()
        c1 = cat.register_chunk_and_libraries(
            fn1,
            {
                "k": 20,
                "n_libraries": 2,
                "n_kmers": 10,
                "n_postings": 10,
                "file_bytes": 256,
                "checksum_xxh64": 777,
                "library_ids": ids,
            },
            [
                {
                    "library_id": ids[0],
                    "external_id": "SIG_A",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                },
                {
                    "library_id": ids[1],
                    "external_id": "SIG_B",
                    "study_id": sid,
                    "assay_type": "PRO-cap",
                    "flavor": "csrna_se",
                },
            ],
        )
        with pytest.raises(ValueError):
            cat.resolve_paired_controls([("SIG_A", "SIG_B")])

        with pytest.raises(ValueError):
            cat.swap_compacted_chunks(
                [c1],
                "chunk_000002.nsc",
                {
                    "k": 21,
                    "n_libraries": 0,
                    "n_kmers": 0,
                    "n_postings": 0,
                    "file_bytes": 80,
                    "checksum_xxh64": 888,
                    "library_ids": [],
                },
            )

        # replace_existing=True atomically soft-deletes old active external_id row.
        rep_id = cat.reserve_library_ids(1)[0]
        _, fn2 = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn2,
            {
                "k": 20,
                "n_libraries": 1,
                "n_kmers": 5,
                "n_postings": 5,
                "file_bytes": 128,
                "checksum_xxh64": 999,
                "library_ids": [rep_id],
            },
            [
                {
                    "library_id": rep_id,
                    "external_id": "SIG_A",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                    "cell_type": "K562",
                }
            ],
            replace_existing=True,
        )
        active = cat.query_libraries({"external_id": "SIG_A"})
        assert len(active) == 1
        assert active[0]["library_id"] == rep_id
        assert active[0]["cell_type"] == "K562"
        all_rows = cat.query_libraries({"external_id": "SIG_A"}, include_inactive=True)
        assert len(all_rows) == 2


def test_swap_compacted_chunks_enforces_library_set_invariants(tmp_path: Path) -> None:
    from nasca.catalog import Catalog
    from nasca.config import init_db

    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    with Catalog(db_path) as cat:
        sid = cat.upsert_study("GSE222222")
        ids1 = cat.reserve_library_ids(2)
        _, fn1 = cat.next_chunk_filename()
        c1 = cat.register_chunk_and_libraries(
            fn1,
            {
                "k": 20,
                "n_libraries": 2,
                "n_kmers": 10,
                "n_postings": 12,
                "file_bytes": 256,
                "checksum_xxh64": 101,
                "library_ids": ids1,
            },
            [
                {
                    "library_id": ids1[0],
                    "external_id": "LIB_1",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                },
                {
                    "library_id": ids1[1],
                    "external_id": "LIB_2",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                },
            ],
        )

        ids2 = cat.reserve_library_ids(1)
        _, fn2 = cat.next_chunk_filename()
        c2 = cat.register_chunk_and_libraries(
            fn2,
            {
                "k": 20,
                "n_libraries": 1,
                "n_kmers": 5,
                "n_postings": 5,
                "file_bytes": 128,
                "checksum_xxh64": 202,
                "library_ids": ids2,
            },
            [
                {
                    "library_id": ids2[0],
                    "external_id": "LIB_3",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                }
            ],
        )

        # Uncompacted third chunk holding external library LIB_EXT.
        ids_ext = cat.reserve_library_ids(1)
        _, fn_ext = cat.next_chunk_filename()
        c_ext = cat.register_chunk_and_libraries(
            fn_ext,
            {
                "k": 20,
                "n_libraries": 1,
                "n_kmers": 3,
                "n_postings": 3,
                "file_bytes": 96,
                "checksum_xxh64": 303,
                "library_ids": ids_ext,
            },
            [
                {
                    "library_id": ids_ext[0],
                    "external_id": "LIB_EXT",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                }
            ],
        )

        # Soft-delete LIB_2 so c1+c2 active set is {LIB_1, LIB_3} and full set is {LIB_1, LIB_2, LIB_3}.
        cat.soft_delete_library("LIB_2")

        # (a) Duplicate library_ids in new_chunk_meta must be rejected.
        with pytest.raises(ValueError, match="duplicate"):
            cat.swap_compacted_chunks(
                [c1, c2],
                "chunk_bad_dup.nsc",
                {
                    "k": 20,
                    "n_libraries": 3,
                    "n_kmers": 10,
                    "n_postings": 10,
                    "file_bytes": 200,
                    "checksum_xxh64": 401,
                    "library_ids": [ids1[0], ids1[0], ids2[0]],
                },
            )

        # (b) Dropping an active library (LIB_3 from c2) must be rejected.
        with pytest.raises(ValueError, match="active"):
            cat.swap_compacted_chunks(
                [c1, c2],
                "chunk_bad_drop.nsc",
                {
                    "k": 20,
                    "n_libraries": 1,
                    "n_kmers": 10,
                    "n_postings": 10,
                    "file_bytes": 200,
                    "checksum_xxh64": 402,
                    "library_ids": [ids1[0]],
                },
            )

        # (c) Introducing an external library_id from uncompacted chunk c_ext must be rejected.
        with pytest.raises(ValueError, match="outside"):
            cat.swap_compacted_chunks(
                [c1, c2],
                "chunk_bad_ext.nsc",
                {
                    "k": 20,
                    "n_libraries": 3,
                    "n_kmers": 10,
                    "n_postings": 10,
                    "file_bytes": 200,
                    "checksum_xxh64": 403,
                    "library_ids": [ids1[0], ids2[0], ids_ext[0]],
                },
            )

        # Database state remains completely unchanged after all rejections.
        assert [c["chunk_id"] for c in cat.get_active_chunks()] == [c1, c2, c_ext]

        # Valid swap retaining a soft-deleted library (e.g. deleted mid-compaction) succeeds.
        _, fn_keep_inactive = cat.next_chunk_filename()
        c_mid = cat.swap_compacted_chunks(
            [c1, c2],
            fn_keep_inactive,
            {
                "k": 20,
                "n_libraries": 3,
                "n_kmers": 12,
                "n_postings": 14,
                "file_bytes": 240,
                "checksum_xxh64": 404,
                "library_ids": [ids1[0], ids1[1], ids2[0]],
            },
        )
        assert [c["chunk_id"] for c in cat.get_active_chunks()] == [c_ext, c_mid]

        # Valid swap pruning all soft-deleted libraries when none are active succeeds too.
        cat.soft_delete_library("LIB_EXT")
        _, fn_empty = cat.next_chunk_filename()
        c_empty = cat.swap_compacted_chunks(
            [c_ext],
            fn_empty,
            {
                "k": 20,
                "n_libraries": 0,
                "n_kmers": 0,
                "n_postings": 0,
                "file_bytes": 80,
                "checksum_xxh64": 405,
                "library_ids": [],
            },
        )
        active_chunks = cat.get_active_chunks()
        assert [c["chunk_id"] for c in active_chunks] == [c_mid, c_empty]
        assert active_chunks[1]["library_ids"] == []




def test_core_constants_flavor_defaults_and_counted_library_props(
    tmp_path: Path, fastq_writer
) -> None:
    import nasca._core as core
    from nasca import config as cfg_mod

    assert core.MIN_K == 16
    assert core.MAX_K == 32
    assert core.DEFAULT_K == 20
    assert (cfg_mod.MIN_K, cfg_mod.MAX_K, cfg_mod.DEFAULT_K) == (
        core.MIN_K,
        core.MAX_K,
        core.DEFAULT_K,
    )

    for flav in ("csrna_se", "csrna_input_se"):
        d = core.flavor_defaults(flav)
        assert d["flavor"] == flav
        assert d["adapter_seq"] == ADAPTER
        assert d["umi_len"] == 0
        assert d["min_adapter_overlap"] == 8
        assert d["max_adapter_mismatches"] == 1

    with pytest.raises(ValueError):
        core.flavor_defaults("not_a_real_flavor")

    fq = fastq_writer("p.fastq", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))], gzipped=False)
    c_default = core.count_library_fastqs([str(fq)], 20, "csrna_se")
    assert c_default.k == 20
    assert c_default.flavor == "csrna_se"
    assert c_default.adapter_seq == ADAPTER
    assert c_default.umi_len == 0
    assert "CountedLibrary(" in repr(c_default)

    c_custom = core.count_library_fastqs([str(fq)], 20, "csrna_input_se", adapter="GTACG")
    assert c_custom.flavor == "csrna_input_se"
    assert c_custom.adapter_seq == "GTACG"
    assert c_custom.umi_len == 0


def test_core_negative_integers_and_count_library_edge_cases(
    tmp_path: Path, fastq_writer
) -> None:
    import nasca._core as core

    # Short custom adapter (<8 bp) regression: internal match with trailing bases MUST be trimmed.
    short_adp = "GTACG"
    # Read 1: 20-bp KMER_A + short_adp + trailing bases -> insert_len=20, adapter trimmed, kept!
    # Read 2: 15-bp prefix + short_adp + trailing bases -> trimmed to 15 bp -> too_short_reads!
    # Read 3: 20-bp KMER_B + 4-bp overhang "GTAC" at 3' end -> trimmed to 20 bp -> kept!
    # Read 4: 20-bp KMER_A + short_adp + trailing bases (2nd copy for min_count=2 test)
    # Read 5: contains 'N' in first 20 bp -> filtered_reads!
    # Read 6: 20-bp homopolymer "A"*20 -> filtered_reads!
    fq_plain = fastq_writer(
        "plain_short_adp.fastq",
        [
            ("@r1", KMER_A + short_adp + "TTTTTTTTTT", "I" * 35),
            ("@r2", KMER_A[:15] + short_adp + "TTTTTTTTTT", "I" * 30),
            ("@r3", KMER_B + "GTAC", "I" * 24),
            ("@r4", KMER_A + short_adp + "CCCCCCCCCC", "I" * 35),
            ("@r5", "ACGTTCGAGCNTCGATCGTA" + short_adp, "I" * 25),
            ("@r6", "A" * 20 + short_adp, "I" * 25),
        ],
        gzipped=False,
    )
    counted_mc1 = core.count_library_fastqs([str(fq_plain)], 20, "csrna_se", adapter=short_adp, min_count=1)
    qc1 = counted_mc1.qc_dict()
    assert qc1["total_reads"] == 6
    assert qc1["kept_reads"] == 3
    assert qc1["too_short_reads"] == 1
    assert qc1["filtered_reads"] == 2
    assert qc1["adapter_trimmed_reads"] == 6
    assert qc1["unique_kmers"] == 2
    assert qc1["singleton_kmers"] == 1

    # min_count=2 filters out singleton KMER_B while preserving singleton_kmers QC count.
    counted_mc2 = core.count_library_fastqs([str(fq_plain)], 20, "csrna_se", adapter=short_adp, min_count=2)
    qc2 = counted_mc2.qc_dict()
    assert qc2["kept_reads"] == 3
    assert qc2["singleton_kmers"] == 1
    assert qc2["unique_kmers"] == 1

    # paths=[] -> ValueError; corrupt gzip -> OSError.
    with pytest.raises(ValueError):
        core.count_library_fastqs([], 20, "csrna_se")
    corrupt_gz = tmp_path / "corrupt.fastq.gz"
    corrupt_gz.write_bytes(b"\x1f\x8b\x08\x00not-valid-gzip")
    with pytest.raises(OSError):
        core.count_library_fastqs([str(corrupt_gz)], 20, "csrna_se")

    # Negative / >u32::MAX integer inputs across ALL PyO3 functions raise ValueError (not OverflowError).
    for bad_u32 in (-1, 1 << 33):
        with pytest.raises(ValueError):
            core.count_library_fastqs([str(fq_plain)], 20, "csrna_se", min_count=bad_u32)
        with pytest.raises(ValueError):
            core.write_chunk(str(tmp_path / "neg.nsc"), 20, [(bad_u32, counted_mc1)])
        with pytest.raises(ValueError):
            core.compact_chunks([], str(tmp_path / "neg_c.nsc"), [bad_u32], 20)


def test_core_chunk_unified_schema_verify_compact_and_k16_k32_boundaries(
    tmp_path: Path, fastq_writer, fasta_writer
) -> None:
    import nasca._core as core

    unified_keys = {
        "version",
        "k",
        "block_size",
        "posting_block_size",
        "page_size",
        "n_kmers",
        "n_postings",
        "n_libraries",
        "flags",
        "footer_offset",
        "library_ids",
        "checksum_xxh64",
        "file_bytes",
    }

    # Test k=16 and k=32 full end-to-end FFI roundtrip (count -> write -> verify -> compact -> nmap -> agg -> profile).
    for k_val in (16, 32):
        kmer1 = ("ACGTTCGAGCATCGATCGTAGCATCGATCGTA")[:k_val]
        kmer2 = ("TTCAGGCATGCGATCAGTTCCGTACGTACGTA")[:k_val]
        assert len(kmer1) == k_val and len(kmer2) == k_val
        fq1 = fastq_writer(
            f"k{k_val}_1.fq.gz",
            [
                ("@a1", kmer1 + ADAPTER, "I" * (k_val + len(ADAPTER))),
                ("@a2", kmer1 + ADAPTER, "I" * (k_val + len(ADAPTER))),
            ],
        )
        fq2 = fastq_writer(
            f"k{k_val}_2.fq.gz",
            [("@b1", kmer2 + ADAPTER, "I" * (k_val + len(ADAPTER)))],
        )
        c1 = core.count_library_fastqs([str(fq1)], k_val, "csrna_se")
        c2 = core.count_library_fastqs([str(fq2)], k_val, "csrna_input_se")

        ch1 = tmp_path / f"k{k_val}_ch1.nsc"
        ch2 = tmp_path / f"k{k_val}_ch2.nsc"
        m1 = core.write_chunk(str(ch1), k_val, [(1, c1)])
        m2 = core.write_chunk(str(ch2), k_val, [(2, c2)])
        v1 = core.verify_chunk(str(ch1))
        assert set(m1.keys()) == unified_keys
        assert set(v1.keys()) == unified_keys
        assert v1 == m1

        comp = tmp_path / f"k{k_val}_comp.nsc"
        mc = core.compact_chunks([str(ch1), str(ch2)], str(comp), [1, 2], k_val)
        assert set(mc.keys()) == unified_keys
        assert core.verify_chunk(str(comp)) == mc
        assert mc["k"] == k_val
        assert mc["library_ids"] == [1, 2]

        fa = fasta_writer(f"k{k_val}_g.fa", [("chr1", f"{kmer1}CCCCC{kmer2}")])
        nmap_out = tmp_path / f"nested_k{k_val}" / f"g.k{k_val}.nmap"
        nmap_tmp = tmp_path / f"tmp_k{k_val}"
        nmap_tmp.mkdir()
        # Regression for #7: build_mappability with tmp_dir=Some(...) creates missing out_path parent dir.
        hdr = core.build_mappability(str(fa), k_val, str(nmap_out), str(nmap_tmp))
        assert hdr["k"] == k_val
        assert nmap_out.is_file()

        seq = f"{kmer1}CCCCC{kmer2}"
        loci = [
            {
                "sequence": seq,
                "plus_start": 0,
                "plus_end": len(seq) - k_val + 1,
                "minus_start": k_val - 1,
                "minus_end": len(seq),
                "query_plus": True,
                "query_minus": True,
            }
        ]
        libs = [(1, 2, True), (2, 1, False)]
        agg = core.query_aggregate([str(comp)], loci, libs, {"k": k_val})
        assert np.frombuffer(agg["total_vals"], dtype="<u4").tolist() == [2, 1]
        prof = core.query_profile([str(comp)], loci, libs, {"k": k_val})
        assert np.frombuffer(prof["pos"], dtype="<u4").tolist() == [0, k_val + 5]
        assert np.frombuffer(prof["plus_count"], dtype="<u4").tolist() == [2, 1]

    # verify_chunk OSError (missing) & RuntimeError (truncated/bad magic).
    with pytest.raises(OSError):
        core.verify_chunk(str(tmp_path / "does_not_exist.nsc"))
    bad_hdr = tmp_path / "bad_hdr.nsc"
    bad_hdr.write_bytes(b"NOT_A_VALID_NSC_FILE")
    with pytest.raises(RuntimeError):
        core.verify_chunk(str(bad_hdr))

    # compact_chunks error paths: duplicate library_id across input chunks, k mismatch, missing, corrupt.
    ch16_1 = tmp_path / "k16_ch1.nsc"
    ch32_1 = tmp_path / "k32_ch1.nsc"
    with pytest.raises(ValueError):
        core.compact_chunks([str(ch16_1), str(ch16_1)], str(tmp_path / "dup.nsc"), [1], 16)
    with pytest.raises(ValueError):
        core.compact_chunks([str(ch16_1)], str(tmp_path / "kmis.nsc"), [1], 20)
    with pytest.raises(ValueError):
        core.compact_chunks([str(ch16_1), str(ch32_1)], str(tmp_path / "kmix.nsc"), [1], 16)
    with pytest.raises(OSError):
        core.compact_chunks([str(tmp_path / "missing.nsc")], str(tmp_path / "mo.nsc"), [1], 16)
    corrupt_c = tmp_path / "corrupt_in.nsc"
    raw = bytearray(ch16_1.read_bytes())
    raw[-1] ^= 0xFF
    corrupt_c.write_bytes(raw)
    with pytest.raises(RuntimeError):
        core.compact_chunks([str(corrupt_c)], str(tmp_path / "co.nsc"), [1], 16)


def test_core_query_options_and_query_profile_ffi_errors(
    tmp_path: Path, fastq_writer
) -> None:
    import nasca._core as core

    low_comp = "ACACACACACACACACACAC"  # 20-bp dinucleotide repeat (DUST ~ 4.24)
    fq = fastq_writer(
        "opt.fq.gz",
        [
            ("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r2", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r3", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r4", low_comp + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    c = core.count_library_fastqs([str(fq)], 20, "csrna_se")
    ch = tmp_path / "opt.nsc"
    core.write_chunk(str(ch), 20, [(1, c)])

    loci = [
        {
            "sequence": KMER_A,
            "plus_start": 0,
            "plus_end": 1,
            "minus_start": 19,
            "minus_end": 20,
            "query_plus": True,
            "query_minus": True,
        },
        {
            "sequence": KMER_B,
            "plus_start": 0,
            "plus_end": 1,
            "minus_start": 19,
            "minus_end": 20,
            "query_plus": True,
            "query_minus": True,
        },
        {
            "sequence": low_comp,
            "plus_start": 0,
            "plus_end": 1,
            "minus_start": 19,
            "minus_end": 20,
            "query_plus": True,
            "query_minus": True,
        },
    ]
    libs = [(1, 4, True)]

    # min_run_count=2 retains KMER_A (count 2) and drops KMER_B / low_comp (count 1).
    agg_mc = core.query_aggregate([str(ch)], loci, libs, {"k": 20, "min_run_count": 2})
    assert np.frombuffer(agg_mc["total_cols"], dtype="<u4").tolist() == [0]
    assert np.frombuffer(agg_mc["total_vals"], dtype="<u4").tolist() == [2]

    # mask_low_complexity with default dust_threshold=2.0 masks low_comp; dust_threshold=10.0 keeps it.
    agg_lc = core.query_aggregate(
        [str(ch)], loci, libs, {"k": 20, "mask_low_complexity": True, "dust_threshold": 2.0}
    )
    assert np.frombuffer(agg_lc["n_kmers_masked"], dtype="<u4").tolist() == [0, 0, 2]
    assert np.frombuffer(agg_lc["total_cols"], dtype="<u4").tolist() == [0, 1]

    agg_lc_high = core.query_aggregate(
        [str(ch)], loci, libs, {"k": 20, "mask_low_complexity": True, "dust_threshold": 10.0}
    )
    assert np.frombuffer(agg_lc_high["n_kmers_masked"], dtype="<u4").tolist() == [0, 0, 0]
    assert np.frombuffer(agg_lc_high["total_cols"], dtype="<u4").tolist() == [0, 1, 2]

    # Option validation errors on BOTH query_aggregate and query_profile.
    bad_options = [
        {"k": 15},
        {"k": 33},
        {"k": 20, "batch_size": 0},
        {"k": 20, "batch_size": -1},
        {"k": 20, "cache_blocks": -1},
        {"k": 20, "min_run_count": -1},
        {"k": 20, "max_runs_fraction": float("nan")},
        {"k": 20, "max_runs_fraction": -0.1},
        {"k": 20, "max_runs_fraction": 1.1},
        {"k": 20, "max_kmer_cpm": float("nan")},
        {"k": 20, "max_kmer_cpm": -1.0},
        {"k": 20, "mask_low_complexity": True, "dust_threshold": float("nan")},
        {"k": 20, "unknown_option": 1},
    ]
    for fn in (core.query_aggregate, core.query_profile):
        for opts in bad_options:
            with pytest.raises(ValueError):
                fn([str(ch)], loci[:1], libs, opts)

    # query_profile specific FFI error paths: bad locus dicts, out-of-bounds spans, mask length
    # mismatches, duplicate library_ids, negative library fields, chunk k mismatch, missing chunk.
    bad_loci_cases = [
        [{"plus_start": 0, "plus_end": 1, "minus_start": 0, "minus_end": 0}],  # missing sequence
        [{"sequence": KMER_A, "plus_end": 1, "minus_start": 0, "minus_end": 0}],  # missing plus_start
        [{"sequence": KMER_A, "plus_start": -1, "plus_end": 1, "minus_start": 0, "minus_end": 0}],
        [{"sequence": KMER_A, "plus_start": 5, "plus_end": 2, "minus_start": 0, "minus_end": 0}],
        [{"sequence": KMER_A, "plus_start": 0, "plus_end": 25, "minus_start": 0, "minus_end": 0}],
        [{"sequence": KMER_A, "plus_start": 0, "plus_end": 1, "minus_start": 10, "minus_end": 5}],
        [{"sequence": KMER_A, "plus_start": 0, "plus_end": 1, "minus_start": 0, "minus_end": 25}],
        [
            {
                "sequence": KMER_A,
                "plus_start": 0,
                "plus_end": 1,
                "minus_start": 19,
                "minus_end": 20,
                "plus_masked": b"\x00\x00",  # expected len 1
            }
        ],
        [
            {
                "sequence": KMER_A,
                "plus_start": 0,
                "plus_end": 1,
                "minus_start": 19,
                "minus_end": 20,
                "minus_masked": [False, True],  # expected len 1
            }
        ],
    ]
    for bad_loci in bad_loci_cases:
        with pytest.raises(ValueError):
            core.query_profile([str(ch)], bad_loci, libs, {"k": 20})

    with pytest.raises(ValueError):
        core.query_profile([str(ch)], loci[:1], [(1, 4, True), (1, 4, True)], {"k": 20})
    with pytest.raises(ValueError):
        core.query_profile([str(ch)], loci[:1], [(-1, 4, True)], {"k": 20})
    with pytest.raises(ValueError):
        core.query_profile([str(ch)], loci[:1], [(1, -4, True)], {"k": 20})
    with pytest.raises(ValueError):
        core.query_profile([str(ch)], loci[:1], libs, {"k": 21})  # chunk k mismatch
    with pytest.raises(OSError):
        core.query_profile([str(tmp_path / "missing.nsc")], loci[:1], libs, {"k": 20})


def test_core_mappability_reader_prepared_loci_and_extract_bed_ffi(
    tmp_path: Path, fastq_writer, fasta_writer
) -> None:
    import nasca._core as core

    # chr1 has KMER_A unique (+ and -), KMER_B duplicated (+ and -), and softmasked KMER_SOFT.
    chr1_seq = f"{KMER_A}NNNNN{KMER_B}CCCCC{KMER_B}GGGGG{KMER_SOFT}"
    chr2_seq = f"TTTTT{KMER_C}AAAAA"
    fa_plain = fasta_writer("g.fa", [("chr1", chr1_seq), ("chr2", chr2_seq)])
    fa_gz = fasta_writer("g.fa.gz", [("chr1", chr1_seq), ("chr2", chr2_seq)], gzipped=True)

    nmap_path = tmp_path / "g.k20.nmap"
    hdr = core.build_mappability(str(fa_plain), 20, str(nmap_path))
    reader = core.PyMappabilityReader(str(nmap_path))

    # validate_contigs error cases: missing, extra, reordered, wrong length.
    reader.validate_contigs([("chr1", len(chr1_seq)), ("chr2", len(chr2_seq))])
    with pytest.raises(ValueError):
        reader.validate_contigs([("chr1", len(chr1_seq))])
    with pytest.raises(ValueError):
        reader.validate_contigs([("chr1", len(chr1_seq)), ("chr2", len(chr2_seq)), ("chr3", 10)])
    with pytest.raises(ValueError):
        reader.validate_contigs([("chr2", len(chr2_seq)), ("chr1", len(chr1_seq))])
    with pytest.raises(ValueError):
        reader.validate_contigs([("chr1", len(chr1_seq) + 1), ("chr2", len(chr2_seq))])

    # strand_plus=False, masked_positions_bytes, and masked_positions_batch parity.
    # For KMER_A at [0..20): minus 5' TSS is at pos 19 (unique), pos 0..18 cannot form 20-mer -> masked.
    # For KMER_B at [25..45) and [50..70): minus 5' TSS at pos 44 and pos 69 -> repeated -> masked!
    m_minus_list = reader.masked_positions("chr1", 18, 46, False)
    m_minus_bytes = reader.masked_positions_bytes("chr1", 18, 46, False)
    assert list(m_minus_bytes) == [1 if b else 0 for b in m_minus_list]
    assert m_minus_list[0] is True   # pos 18 (< k-1)
    assert m_minus_list[1] is False  # pos 19 (revcomp(KMER_A), unique)
    assert m_minus_list[44 - 18] is True  # pos 44 (revcomp(KMER_B), duplicated)

    batch_reqs = [
        ("chr1", 0, 26, True),
        ("chr1", 18, 46, False),
        ("chr2", 5, 5, True),  # zero-length interval
    ]
    packed, offs_bytes = reader.masked_positions_batch(batch_reqs)
    offs = np.frombuffer(offs_bytes, dtype="<u8").tolist()
    assert offs == [0, 26, 54, 54]
    assert packed[0:26] == reader.masked_positions_bytes("chr1", 0, 26, True)
    assert packed[26:54] == m_minus_bytes

    # Empty batch succeeds with single 0 offset.
    empty_packed, empty_offs = reader.masked_positions_batch([])
    assert empty_packed == b""
    assert np.frombuffer(empty_offs, dtype="<u8").tolist() == [0]

    # Bounds and unknown contig errors across all three PyMappabilityReader query methods.
    for bad_args in (
        ("no_such_chr", 0, 5, True),
        ("chr1", 10, 5, True),
        ("chr1", 0, len(chr1_seq) + 1, True),
        ("chr1", -1, 5, True),
        ("chr1", 0, -1, False),
    ):
        with pytest.raises(ValueError):
            reader.masked_positions(*bad_args)
        with pytest.raises(ValueError):
            reader.masked_positions_bytes(*bad_args)
        with pytest.raises(ValueError):
            reader.masked_positions_batch([bad_args])

    # PreparedLoci.from_columnar & query_*_columnar parity vs list[dict].
    fq = fastq_writer(
        "prep.fq.gz",
        [
            ("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r3", KMER_SOFT.upper() + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r4", revcomp(KMER_A) + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    counted = core.count_library_fastqs([str(fq)], 20, "csrna_se")
    ch = tmp_path / "prep.nsc"
    core.write_chunk(str(ch), 20, [(1, counted)])

    seqs = [KMER_A.encode("ascii"), KMER_SOFT.encode("ascii")]
    seq_buf = b"".join(seqs)
    seq_offs = np.array([0, 20, 40], dtype="<u8").tobytes()
    ps = np.array([0, 0], dtype="<u4").tobytes()
    pe = np.array([1, 1], dtype="<u4").tobytes()
    ms = np.array([19, 19], dtype="<u4").tobytes()
    me = np.array([20, 20], dtype="<u4").tobytes()
    sf = np.array([0b11, 0b11], dtype=np.uint8).tobytes()

    prepared = core.PreparedLoci.from_columnar(
        seq_buf, seq_offs, ps, pe, ms, me, sf, mask_softmasked=True, k=20
    )
    assert len(prepared) == 2
    assert repr(prepared) == "PreparedLoci(n_loci=2)"

    libs = [(1, 4, True)]
    agg_prep = core.query_aggregate([str(ch)], prepared, libs, {"k": 20})
    agg_col = core.query_aggregate_columnar(
        [str(ch)], seq_buf, seq_offs, ps, pe, ms, me, sf, libs, mask_softmasked=True, options={"k": 20}
    )
    assert agg_prep == agg_col
    assert np.frombuffer(agg_prep["n_kmers_masked"], dtype="<u4").tolist() == [0, 2]
    assert np.frombuffer(agg_prep["total_vals"], dtype="<u4").tolist() == [2]

    prof_prep = core.query_profile([str(ch)], prepared, libs, {"k": 20})
    prof_col = core.query_profile_columnar(
        [str(ch)], seq_buf, seq_offs, ps, pe, ms, me, sf, libs, mask_softmasked=True, options={"k": 20}
    )
    assert prof_prep == prof_col

    # PreparedLoci.from_columnar validation errors.
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(seq_buf, seq_offs, ps, pe, ms, me, sf, mask_softmasked=True)
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(seq_buf, b"\x00\x01\x02", ps, pe, ms, me, sf)
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(seq_buf, seq_offs, ps[:4], pe, ms, me, sf)
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(seq_buf, seq_offs, ps, pe, ms, me, sf, plus_masks=b"\x00\x00")
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(seq_buf, seq_offs, ps, pe, ms, me, sf, minus_mask_offsets=seq_offs)
    bad_offs = np.array([0, 20, 999], dtype="<u8").tobytes()
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(seq_buf, bad_offs, ps, pe, ms, me, sf)

    # extract_bed_loci_from_fasta (plain and .fa.gz parity, .nmap + softmask, empty intervals, errors).
    soft_start = len(f"{KMER_A}NNNNN{KMER_B}CCCCC{KMER_B}GGGGG")
    intervals = [
        ("chr1", 0, 1, True, False),
        ("chr1", 25, 26, True, False),
        ("chr1", soft_start, soft_start + 1, True, False),
    ]
    prep_plain = core.extract_bed_loci_from_fasta(
        str(fa_plain), intervals, 20, mappability_reader=reader, mask_softmasked=True
    )
    prep_gz = core.extract_bed_loci_from_fasta(
        str(fa_gz), intervals, 20, mappability_reader=reader, mask_softmasked=True
    )
    assert len(prep_plain) == 3 and len(prep_gz) == 3
    res_plain = core.query_aggregate([str(ch)], prep_plain, libs, {"k": 20})
    res_gz = core.query_aggregate([str(ch)], prep_gz, libs, {"k": 20})
    assert res_plain == res_gz
    assert np.frombuffer(res_plain["n_kmers_masked"], dtype="<u4").tolist() == [0, 1, 1]
    assert np.frombuffer(res_plain["total_cols"], dtype="<u4").tolist() == [0]

    # Empty intervals still validate contigs against mappability_reader.
    empty_prep = core.extract_bed_loci_from_fasta(str(fa_plain), [], 20, mappability_reader=reader)
    assert len(empty_prep) == 0
    wrong_fa = fasta_writer("wrong.fa", [("chrX", "A" * 30)])
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(str(wrong_fa), [], 20, mappability_reader=reader)

    # extract_bed_loci_from_fasta error paths.
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(str(fa_plain), intervals, 15)
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(str(fa_plain), [("chr1", -1, 5, True, True)], 20)
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(str(fa_plain), [("chr1", 5, 2, True, True)], 20)
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(str(fa_plain), [("chr99", 0, 5, True, True)], 20)
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(str(fa_plain), [("chr1", 0, len(chr1_seq) + 1, True, True)], 20)
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(str(fa_plain), intervals, 21, mappability_reader=reader)
    with pytest.raises(OSError):
        core.extract_bed_loci_from_fasta(str(tmp_path / "no_such.fa"), intervals, 20)


def test_config_and_catalog_error_branches_and_wal_concurrency(tmp_path: Path) -> None:
    from nasca.catalog import Catalog, _format_checksum_xxh64
    from nasca.config import init_db, load_config

    # Config error paths: existing regular file, bool k/target, malformed TOML, missing key, bad version.
    regular_file = tmp_path / "already_a_file"
    regular_file.write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError):
        init_db(regular_file)

    with pytest.raises(ValueError):
        init_db(tmp_path / "bool_k", k=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        init_db(tmp_path / "bool_t", chunk_target_libraries=True)  # type: ignore[arg-type]

    bad_toml_dir = tmp_path / "bad_toml"
    bad_toml_dir.mkdir()
    (bad_toml_dir / "nasca.toml").write_text("not = [valid toml", encoding="utf-8")
    with pytest.raises(tomllib.TOMLDecodeError):
        load_config(bad_toml_dir)

    missing_key_dir = tmp_path / "missing_key"
    missing_key_dir.mkdir()
    (missing_key_dir / "nasca.toml").write_text("format_version = 1\nk = 20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing key"):
        load_config(missing_key_dir)

    bad_ver_dir = tmp_path / "bad_ver"
    bad_ver_dir.mkdir()
    (bad_ver_dir / "nasca.toml").write_text(
        "format_version = 2\nk = 20\nchunk_target_libraries = 128\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="format_version"):
        load_config(bad_ver_dir)

    # Checksum helper validation.
    with pytest.raises(ValueError):
        _format_checksum_xxh64(True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _format_checksum_xxh64(-1)
    with pytest.raises(ValueError):
        _format_checksum_xxh64(1 << 64)
    with pytest.raises(ValueError):
        _format_checksum_xxh64("abc")
    with pytest.raises(ValueError):
        _format_checksum_xxh64(3.14)  # type: ignore[arg-type]
    assert _format_checksum_xxh64("0x00000000000000ff") == "00000000000000ff"

    db_path = tmp_path / "db"
    init_db(db_path, k=20)
    with Catalog(db_path) as cat:
        with pytest.raises(ValueError):
            cat.upsert_study("   ")
        assert cat.get_study("NONEXISTENT") is None
        sid = cat.upsert_study("GSE_ERR", title="Error Branch Study")
        st = cat.get_study("GSE_ERR")
        assert st is not None and st["study_id"] == sid and st["title"] == "Error Branch Study"

        # reserve_library_ids error guards.
        for bad_n in (-1, True, "2"):
            with pytest.raises(ValueError):
                cat.reserve_library_ids(bad_n)  # type: ignore[arg-type]

        # register_chunk_and_libraries validation guards.
        with pytest.raises(ValueError):
            cat.register_chunk_and_libraries("", {"k": 20, "checksum_xxh64": 1}, [])
        with pytest.raises(ValueError):
            cat.register_chunk_and_libraries(
                "c.nsc",
                {"k": 20, "n_libraries": 1, "n_kmers": 0, "n_postings": 0, "file_bytes": 64, "checksum_xxh64": 1, "library_ids": [1, 2]},
                [{"library_id": 1, "external_id": "X", "study_id": sid, "assay_type": "csRNA-seq", "flavor": "csrna_se"}],
            )
        with pytest.raises(ValueError):
            cat.register_chunk_and_libraries(
                "c.nsc",
                {"k": 20, "n_libraries": 2, "n_kmers": 0, "n_postings": 0, "file_bytes": 64, "checksum_xxh64": 1, "library_ids": [1, 1]},
                [
                    {"library_id": 1, "external_id": "X1", "study_id": sid, "assay_type": "csRNA-seq", "flavor": "csrna_se"},
                    {"library_id": 1, "external_id": "X2", "study_id": sid, "assay_type": "csRNA-seq", "flavor": "csrna_se"},
                ],
            )
        with pytest.raises(ValueError):
            cat.register_chunk_and_libraries(
                "c.nsc",
                {"k": 20, "n_libraries": 1, "n_kmers": 0, "n_postings": 0, "file_bytes": 64, "checksum_xxh64": 1, "library_ids": [1]},
                [
                    {
                        "library_id": 1,
                        "external_id": "X",
                        "study_id": sid,
                        "assay_type": "csRNA-seq",
                        "flavor": "csrna_se",
                        "extra_meta": {"a": 1},
                        "extra_meta_json": '{"a": 1}',
                    }
                ],
            )

        # Register two libraries (one with treatment=None, one with treatment="DMSO") to test None filters.
        ids = cat.reserve_library_ids(2)
        _, fn1 = cat.next_chunk_filename()
        c1 = cat.register_chunk_and_libraries(
            fn1,
            {"k": 20, "n_libraries": 2, "n_kmers": 10, "n_postings": 10, "file_bytes": 128, "checksum_xxh64": 10, "library_ids": ids},
            [
                {"library_id": ids[0], "external_id": "L_NONE", "study_id": sid, "assay_type": "csRNA-seq", "flavor": "csrna_se", "treatment": None},
                {"library_id": ids[1], "external_id": "L_DMSO", "study_id": sid, "assay_type": "csRNA-seq", "flavor": "csrna_se", "treatment": "DMSO"},
            ],
        )
        assert [r["external_id"] for r in cat.query_libraries({"treatment": None})] == ["L_NONE"]
        assert [r["external_id"] for r in cat.query_libraries({"treatment": [None, "DMSO"]})] == ["L_NONE", "L_DMSO"]

        # soft_delete_library guard for unknown and already-deleted libraries.
        with pytest.raises(ValueError, match="not found"):
            cat.soft_delete_library("DOES_NOT_EXIST")
        cat.soft_delete_library("L_NONE")
        with pytest.raises(ValueError, match="not found"):
            cat.soft_delete_library("L_NONE")

        # swap_compacted_chunks guards.
        valid_meta = {"k": 20, "n_libraries": 1, "n_kmers": 5, "n_postings": 5, "file_bytes": 96, "checksum_xxh64": 11, "library_ids": [ids[1]]}
        with pytest.raises(ValueError, match="non-empty"):
            cat.swap_compacted_chunks([], "new.nsc", valid_meta)
        with pytest.raises(ValueError, match="duplicate"):
            cat.swap_compacted_chunks([c1, c1], "new.nsc", valid_meta)
        with pytest.raises(ValueError, match="non-empty"):
            cat.swap_compacted_chunks([c1], "", valid_meta)
        with pytest.raises(ValueError, match="n_libraries"):
            cat.swap_compacted_chunks([c1], "new.nsc", {**valid_meta, "n_libraries": 2})
        with pytest.raises(ValueError, match="Unknown"):
            cat.swap_compacted_chunks([9999], "new.nsc", valid_meta)
        c2 = cat.swap_compacted_chunks([c1], "chunk_000002.nsc", valid_meta)
        assert c2 != c1
        with pytest.raises(ValueError, match="Inactive"):
            cat.swap_compacted_chunks([c1], "chunk_000003.nsc", valid_meta)

    # Concurrent WAL readers + writers across threads.
    def _writer(idx: int) -> int:
        with Catalog(db_path) as wcat:
            return wcat.upsert_study(f"GSE_WAL_{idx}", title=f"Study {idx}")

    def _reader() -> int:
        with Catalog(db_path, read_only=True) as rcat:
            return rcat.summary()["n_studies"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        write_futs = [pool.submit(_writer, i) for i in range(8)]
        read_futs = [pool.submit(_reader) for _ in range(8)]
        written_ids = [f.result() for f in write_futs]
        read_counts = [f.result() for f in read_futs]

    assert len(set(written_ids)) == 8
    assert all(c >= 1 for c in read_counts)
    with Catalog(db_path, read_only=True) as rcat:
        assert rcat.summary()["n_studies"] == 9


def test_catalog_regressions_readonly_update_invariants_case_insensitive_and_replace(
    tmp_path: Path, fastq_writer
) -> None:
    from nasca.catalog import Catalog, _is_control_assay, _is_signal_assay
    from nasca.query import NascaDB

    # 1) Case-insensitive control/signal assay checks.
    assert _is_control_assay("GRO-cap_TAP-minus") is True
    assert _is_control_assay("tap-minus") is True
    assert _is_control_assay("  CSRNA-SEQ_INPUT ") is True
    assert _is_control_assay("csRNA-seq") is False
    assert _is_signal_assay("csrna-seq") is True
    assert _is_signal_assay("  GRO-CAP ") is True
    assert _is_signal_assay("pro-cap") is True
    assert _is_signal_assay("csRNA-seq_input") is False

    # 2) Build a real NascaDB for read-only + update_metadata + replace_existing regression checks.
    db_path = tmp_path / "ro_db"
    db = NascaDB(db_path)
    db.init(k=20)
    fq_ctrl = fastq_writer("c.fq.gz", [("@c1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_sig = fastq_writer("s.fq.gz", [("@s1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    db.index_library([fq_ctrl], external_id="CTRL1", assay_type="GRO-cap_TAP-minus", flavor="csrna_input_se")
    db.index_library(
        [fq_sig],
        external_id="SIG1",
        assay_type="csrna-seq",
        flavor="csrna_se",
        paired_control_id="CTRL1",
    )

    # Missing catalog.sqlite on read_only=True raises FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        Catalog(tmp_path / "no_db_here", read_only=True)

    # Regression for #9: Catalog(..., read_only=True) and NascaDB.info/query/profile work on chmod 0555/0444 DB.
    # Checkpoint WAL first so no pending -wal write is required on read-only filesystem.
    conn = sqlite3.connect(db_path / "catalog.sqlite")
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    finally:
        conn.close()

    chmod_targets: list[tuple[Path, int]] = []
    try:
        for root, dirs, files in os.walk(db_path):
            rp = Path(root)
            for f in files:
                fp = rp / f
                chmod_targets.append((fp, stat.S_IMODE(fp.stat().st_mode)))
                os.chmod(fp, 0o444)
        for root, dirs, _ in os.walk(db_path, topdown=False):
            rp = Path(root)
            chmod_targets.append((rp, stat.S_IMODE(rp.stat().st_mode)))
            os.chmod(rp, 0o555)

        info = db.info()
        assert info["n_active_libraries"] == 2
        q_res = db.query(sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)], include_input=True)
        assert q_res.obs["external_id"].to_list() == ["SIG1"]
        assert q_res.obs["has_paired_input"].to_list() == [True]
        p_res = db.profile(sequences=[("loc_a", KMER_A)], include_input=True).to_polars()
        assert p_res.height == 1 and p_res["plus_count"].to_list() == [1]
    finally:
        # Restore write permissions in reverse order (dirs before files).
        for p, mode in reversed(chmod_targets):
            if p.exists():
                os.chmod(p, mode)

    # 3) update_metadata invariant checks & case-insensitive control/signal guards.
    with Catalog(db_path) as cat:
        libs = {l["external_id"]: l for l in cat.query_libraries()}
        sig1_id = libs["SIG1"]["library_id"]
        ctrl1_id = libs["CTRL1"]["library_id"]
        sid = libs["SIG1"]["study_id"]

        # Add a second signal (lowercase "gro-cap"), an inactive control, and two custom non-signal/non-control libs for cycle test.
        extra_ids = cat.reserve_library_ids(4)
        _, fn_extra = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn_extra,
            {"k": 20, "n_libraries": 4, "n_kmers": 0, "n_postings": 0, "file_bytes": 64, "checksum_xxh64": 55, "library_ids": extra_ids},
            [
                {"library_id": extra_ids[0], "external_id": "SIG2", "study_id": sid, "assay_type": "gro-cap", "flavor": "csrna_se"},
                {"library_id": extra_ids[1], "external_id": "CTRL_INACTIVE", "study_id": sid, "assay_type": "tap-minus", "flavor": "csrna_input_se", "is_active": 0},
                {"library_id": extra_ids[2], "external_id": "CUSTOM_A", "study_id": sid, "assay_type": "custom_assay", "flavor": "csrna_se"},
                {"library_id": extra_ids[3], "external_id": "CUSTOM_B", "study_id": sid, "assay_type": "custom_assay", "flavor": "csrna_se"},
            ],
        )

        # Case-insensitive resolve_paired_controls rejects linking to lowercase signal "gro-cap",
        # linking from control "GRO-cap_TAP-minus", self-pairing, and accepts whitespace-padded IDs.
        with pytest.raises(ValueError, match="another signal"):
            cat.resolve_paired_controls([("SIG1", "SIG2")])
        with pytest.raises(ValueError, match="control library"):
            cat.resolve_paired_controls([("CTRL1", "CUSTOM_A")])
        with pytest.raises(ValueError, match="itself"):
            cat.resolve_paired_controls([("  CTRL1  ", "CTRL1")])
        assert cat.resolve_paired_controls([("  SIG1  ", "  CTRL1  ")]) == 1

        # Self-pairing rejected.
        with pytest.raises(ValueError, match="itself"):
            cat.update_metadata("SIG1", {"paired_control_library_id": sig1_id})
        # Linking to inactive/unknown library rejected.
        with pytest.raises(ValueError, match="not found"):
            cat.update_metadata("SIG1", {"paired_control_library_id": extra_ids[1]})
        with pytest.raises(ValueError, match="not found"):
            cat.update_metadata("SIG1", {"paired_control_library_id": 999999})
        # Linking to a signal library (even lowercase "gro-cap") rejected.
        with pytest.raises(ValueError, match="signal library"):
            cat.update_metadata("SIG1", {"paired_control_library_id": extra_ids[0]})
        # Attaching control to a control library ("GRO-cap_TAP-minus") rejected.
        with pytest.raises(ValueError, match="control library"):
            cat.update_metadata("CTRL1", {"paired_control_library_id": extra_ids[2]})
        # Changing a referenced control (CTRL1) to a signal assay rejected.
        with pytest.raises(ValueError, match="referenced as paired_control_library_id"):
            cat.update_metadata("CTRL1", {"assay_type": "csRNA-seq"})
        # Changing a signal with paired_control_library_id to a control assay without clearing link rejected.
        with pytest.raises(ValueError, match="control library"):
            cat.update_metadata("SIG1", {"assay_type": "tap-minus"})
        # Invalid assay_type (None / empty) and invalid paired_control_library_id (bool / str) rejected.
        with pytest.raises(ValueError, match="assay_type"):
            cat.update_metadata("SIG1", {"assay_type": None})
        with pytest.raises(ValueError, match="assay_type"):
            cat.update_metadata("SIG1", {"assay_type": "   "})
        with pytest.raises(ValueError, match="paired_control_library_id"):
            cat.update_metadata("SIG1", {"paired_control_library_id": True})
        with pytest.raises(ValueError, match="paired_control_library_id"):
            cat.update_metadata("SIG1", {"paired_control_library_id": "1"})
        # Pairing cycle rejected: CUSTOM_A -> CUSTOM_B, then CUSTOM_B -> CUSTOM_A.
        cat.update_metadata("CUSTOM_A", {"paired_control_library_id": extra_ids[3]})
        with pytest.raises(ValueError, match="cycle"):
            cat.update_metadata("CUSTOM_B", {"paired_control_library_id": extra_ids[2]})
        # Unknown library with empty/non-empty updates and conflicting extra_meta/extra_meta_json.
        with pytest.raises(ValueError, match="not found"):
            cat.update_metadata("NO_SUCH_LIB", {})
        with pytest.raises(ValueError, match="not found"):
            cat.update_metadata("NO_SUCH_LIB", {"cell_type": "HeLa"})
        with pytest.raises(ValueError):
            cat.update_metadata("SIG1", {"extra_meta": {"a": 1}, "extra_meta_json": '{"a": 1}'})

        # 4) Regression: unstripped external_id on replace_existing=True & control re-pointing.
        rep_ctrl_id = cat.reserve_library_ids(1)[0]
        _, fn_rep_ctrl = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn_rep_ctrl,
            {"k": 20, "n_libraries": 1, "n_kmers": 1, "n_postings": 1, "file_bytes": 64, "checksum_xxh64": 66, "library_ids": [rep_ctrl_id]},
            [
                {
                    "library_id": rep_ctrl_id,
                    "external_id": "  CTRL1  ",  # whitespace-padded!
                    "study_id": sid,
                    "assay_type": "GRO-cap_TAP-minus",
                    "flavor": "csrna_input_se",
                }
            ],
            replace_existing=True,
        )
        # SIG1 must now point to the new CTRL1 library_id (re-pointed, not cleared to NULL!).
        sig1_after = cat.query_libraries({"external_id": "SIG1"})[0]
        ctrl1_after = cat.query_libraries({"external_id": "CTRL1"})[0]
        assert ctrl1_after["library_id"] == rep_ctrl_id
        assert ctrl1_after["library_id"] != ctrl1_id
        assert sig1_after["paired_control_library_id"] == rep_ctrl_id

        # Replacing a control with a signal assay clears incoming paired_control_library_id links.
        rep_as_sig_id = cat.reserve_library_ids(1)[0]
        _, fn_rep_sig = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn_rep_sig,
            {"k": 20, "n_libraries": 1, "n_kmers": 1, "n_postings": 1, "file_bytes": 64, "checksum_xxh64": 67, "library_ids": [rep_as_sig_id]},
            [
                {
                    "library_id": rep_as_sig_id,
                    "external_id": " CTRL1 ",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                }
            ],
            replace_existing=True,
        )
        sig1_cleared = cat.query_libraries({"external_id": "SIG1"})[0]
        assert sig1_cleared["paired_control_library_id"] is None


def test_paired_end_flavor_defaults_and_counted_library_properties(fastq_writer) -> None:
    import nasca._core as core

    se_defs = core.flavor_defaults("csrna_se")
    assert se_defs["flavor"] == "csrna_se"
    assert se_defs["layout"] == "SINGLE"
    assert se_defs["tss_mate"] == "R1"
    assert se_defs["orientation"] == "sense"

    pe_defs = core.flavor_defaults("csrna_pe_r1")
    assert pe_defs["flavor"] == "csrna_pe_r1"
    assert pe_defs["layout"] == "PAIRED"
    assert pe_defs["tss_mate"] == "R1"
    assert pe_defs["orientation"] == "sense"
    assert pe_defs["adapter_seq"] == ADAPTER

    pe_inp_defs = core.flavor_defaults("csrna_input_pe_r1")
    assert pe_inp_defs["flavor"] == "csrna_input_pe_r1"
    assert pe_inp_defs["layout"] == "PAIRED"
    assert pe_inp_defs["tss_mate"] == "R1"
    assert pe_inp_defs["orientation"] == "sense"

    fq = fastq_writer("pe_r1.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    counted = core.count_library_fastqs([str(fq)], 20, "csrna_pe_r1")
    assert counted.flavor == "csrna_pe_r1"
    assert counted.layout == "PAIRED"
    assert counted.tss_mate == "R1"
    assert counted.qc_dict()["kept_reads"] == 1


def test_catalog_pe_assay_classification_and_summary_layouts_flavors(tmp_path: Path) -> None:
    from nasca.catalog import Catalog, _is_control_assay, _is_signal_assay
    from nasca.config import init_db

    assert _is_signal_assay("csrna_pe_r1") is True
    assert _is_control_assay("csrna_pe_r1") is False
    assert _is_control_assay("csrna_input_pe_r1") is True
    assert _is_signal_assay("csrna_input_pe_r1") is False

    db_path = tmp_path / "cat_pe_summary_db"
    init_db(db_path, k=20)
    with Catalog(db_path) as cat:
        sid = cat.upsert_study("GSE_PE_CAT")
        lib_ids = cat.reserve_library_ids(2)
        _, fn = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn,
            {
                "k": 20,
                "n_libraries": 2,
                "n_kmers": 10,
                "n_postings": 12,
                "file_bytes": 128,
                "checksum_xxh64": 42,
                "library_ids": lib_ids,
            },
            [
                {
                    "library_id": lib_ids[0],
                    "external_id": "SE_1",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                    "library_layout": "SINGLE",
                },
                {
                    "library_id": lib_ids[1],
                    "external_id": "PE_1",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_pe_r1",
                    "library_layout": "PAIRED",
                },
            ],
        )
        summary = cat.summary()
        assert summary["layouts"] == {"PAIRED": 1, "SINGLE": 1}
        assert summary["flavors"] == {"csrna_pe_r1": 1, "csrna_se": 1}


def test_grocap_flavor_defaults_autodetect_and_catalog_classification(fastq_writer) -> None:
    import nasca._core as core
    from nasca.catalog import _is_control_assay, _is_signal_assay

    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    truseq = "AGATCGGAAGAGCACACGTCT"
    v15 = "TCGTATGCCGTCTTCTGCTTG"

    expected_flavors = [
        ("grocap_se", "SINGLE", "R1", True),
        ("grocap_tap_minus_se", "SINGLE", "R1", False),
        ("grocap_pe_r1", "PAIRED", "R1", True),
        ("grocap_tap_minus_pe_r1", "PAIRED", "R1", False),
        ("grocap_pe_r2", "PAIRED", "R2", True),
        ("grocap_tap_minus_pe_r2", "PAIRED", "R2", False),
    ]
    for name, layout, mate, is_signal in expected_flavors:
        defs = core.flavor_defaults(name)
        assert defs["flavor"] == name
        assert defs["layout"] == layout
        assert defs["tss_mate"] == mate
        assert defs["orientation"] == "sense"
        assert defs["adapter_seq"] == ra3
        assert defs["candidate_adapters"] == [ra3, truseq, v15]
        assert defs["umi_len"] == 0
        assert _is_signal_assay(name) is is_signal
        assert _is_control_assay(name) is (not is_signal)

    assert core.flavor_defaults("csrna_se")["candidate_adapters"] == []

    # PyO3 count_library_fastqs propagates auto-detected adapter_seq and respects explicit adapter=""
    fq_ts = fastq_writer(
        "grocap_ts.fastq.gz",
        [
            ("@r1", KMER_A + truseq, "I" * (20 + len(truseq))),
            ("@r2", KMER_A[:15] + truseq, "I" * (15 + len(truseq))),
        ],
    )
    counted_auto = core.count_library_fastqs([str(fq_ts)], 20, "grocap_se")
    assert counted_auto.adapter_seq == truseq
    assert counted_auto.layout == "SINGLE"
    assert counted_auto.tss_mate == "R1"
    assert counted_auto.qc_dict()["kept_reads"] == 1
    assert counted_auto.qc_dict()["too_short_reads"] == 1

    counted_disabled = core.count_library_fastqs([str(fq_ts)], 20, "grocap_se", adapter="")
    assert counted_disabled.adapter_seq == ""
    assert counted_disabled.qc_dict()["adapter_trimmed_reads"] == 0
    assert counted_disabled.qc_dict()["kept_reads"] == 2


def test_catalog_m2_custom_assay_control_flavor_classification_and_pairing(tmp_path: Path) -> None:
    from nasca.catalog import (
        Catalog,
        _is_control_library,
        _is_signal_library,
    )
    from nasca.config import init_db

    # M2 truth table: control flavor marks custom assay_type as control; explicit assay_type takes precedence.
    for ctrl_flavor in (
        "csrna_input_se",
        "csrna_input_pe_r1",
        "grocap_tap_minus_se",
        "grocap_tap_minus_pe_r1",
        "grocap_tap_minus_pe_r2",
    ):
        assert _is_control_library("mock_ctrl", ctrl_flavor) is True
        assert _is_signal_library("mock_ctrl", ctrl_flavor) is False

    assert _is_control_library("custom_assay", "csrna_se") is False
    assert _is_signal_library("custom_assay", "csrna_se") is False
    assert _is_control_library("custom_assay", None) is False
    assert _is_signal_library("custom_assay", None) is False
    assert _is_control_library("GRO-cap_TAP-minus", "csrna_se") is True
    assert _is_signal_library("GRO-cap_TAP-minus", "csrna_se") is False
    assert _is_control_library("csRNA-seq", "csrna_input_se") is False
    assert _is_signal_library("csRNA-seq", "csrna_input_se") is True

    db_path = tmp_path / "m2_catalog_db"
    init_db(db_path, k=20)
    with Catalog(db_path) as cat:
        sid = cat.upsert_study("GSE_M2")
        lib_ids = cat.reserve_library_ids(4)
        _, fn = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn,
            {
                "k": 20,
                "n_libraries": 4,
                "n_kmers": 0,
                "n_postings": 0,
                "file_bytes": 64,
                "checksum_xxh64": 101,
                "library_ids": lib_ids,
            },
            [
                {
                    "library_id": lib_ids[0],
                    "external_id": "SIG_MAIN",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                    "library_layout": "SINGLE",
                },
                {
                    "library_id": lib_ids[1],
                    "external_id": "MOCK_INP",
                    "study_id": sid,
                    "assay_type": "mock_ctrl",
                    "flavor": "csrna_input_se",
                    "library_layout": "SINGLE",
                },
                {
                    "library_id": lib_ids[2],
                    "external_id": "MOCK_TAP",
                    "study_id": sid,
                    "assay_type": "mock_background",
                    "flavor": "grocap_tap_minus_se",
                    "library_layout": "SINGLE",
                },
                {
                    "library_id": lib_ids[3],
                    "external_id": "OTHER_CTRL",
                    "study_id": sid,
                    "assay_type": "csRNA-seq_input",
                    "flavor": "csrna_input_se",
                    "library_layout": "SINGLE",
                },
            ],
        )

        # Control-flavor custom libraries cannot receive a paired_control_library_id.
        with pytest.raises(ValueError, match="control library"):
            cat.resolve_paired_controls([("MOCK_INP", "OTHER_CTRL")])
        with pytest.raises(ValueError, match="control library"):
            cat.resolve_paired_controls([("MOCK_TAP", "OTHER_CTRL")])
        with pytest.raises(ValueError, match="control library"):
            cat.update_metadata("MOCK_INP", {"paired_control_library_id": lib_ids[3]})
        with pytest.raises(ValueError, match="control library"):
            cat.update_metadata("MOCK_TAP", {"paired_control_library_id": lib_ids[3]})

        # Signal library can pair to a custom-assay control-flavor library.
        assert cat.resolve_paired_controls([("SIG_MAIN", "MOCK_TAP")]) == 1
        assert cat.query_libraries({"external_id": "SIG_MAIN"})[0]["paired_control_library_id"] == lib_ids[2]

        # Replacing MOCK_TAP with another control-flavor custom library re-points SIG_MAIN.
        rep_ctrl_id = cat.reserve_library_ids(1)[0]
        _, fn_rep = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn_rep,
            {
                "k": 20,
                "n_libraries": 1,
                "n_kmers": 0,
                "n_postings": 0,
                "file_bytes": 64,
                "checksum_xxh64": 102,
                "library_ids": [rep_ctrl_id],
            },
            [
                {
                    "library_id": rep_ctrl_id,
                    "external_id": "MOCK_TAP",
                    "study_id": sid,
                    "assay_type": "mock_background",
                    "flavor": "grocap_tap_minus_se",
                    "library_layout": "SINGLE",
                }
            ],
            replace_existing=True,
        )
        assert cat.query_libraries({"external_id": "SIG_MAIN"})[0]["paired_control_library_id"] == rep_ctrl_id

        # Replacing MOCK_TAP with a signal assay clears incoming paired_control_library_id links.
        rep_sig_id = cat.reserve_library_ids(1)[0]
        _, fn_sig = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn_sig,
            {
                "k": 20,
                "n_libraries": 1,
                "n_kmers": 0,
                "n_postings": 0,
                "file_bytes": 64,
                "checksum_xxh64": 103,
                "library_ids": [rep_sig_id],
            },
            [
                {
                    "library_id": rep_sig_id,
                    "external_id": "MOCK_TAP",
                    "study_id": sid,
                    "assay_type": "GRO-cap",
                    "flavor": "grocap_se",
                    "library_layout": "SINGLE",
                }
            ],
            replace_existing=True,
        )
        assert cat.query_libraries({"external_id": "SIG_MAIN"})[0]["paired_control_library_id"] is None


def test_catalog_m3_m4_layout_and_taxonomy_validation(tmp_path: Path) -> None:
    from nasca.catalog import Catalog
    from nasca.config import init_db

    db_path = tmp_path / "m3_m4_db"
    init_db(db_path, k=20)
    with Catalog(db_path) as cat:
        sid = cat.upsert_study("GSE_M3M4")
        lib_ids = cat.reserve_library_ids(2)
        _, fn = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn,
            {
                "k": 20,
                "n_libraries": 2,
                "n_kmers": 0,
                "n_postings": 0,
                "file_bytes": 64,
                "checksum_xxh64": 201,
                "library_ids": lib_ids,
            },
            [
                {
                    "library_id": lib_ids[0],
                    "external_id": "LIB_SE",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                    "library_layout": "SINGLE",
                    "taxonomy_id": "9606",
                },
                {
                    "library_id": lib_ids[1],
                    "external_id": "LIB_PE",
                    "study_id": sid,
                    "assay_type": "GRO-cap",
                    "flavor": "grocap_pe_r2",
                    "library_layout": "PAIRED",
                    "taxonomy_id": 10090,
                },
            ],
        )

        # Numeric string taxonomy_id coerced to int on registration.
        se_row = cat.query_libraries({"external_id": "LIB_SE"})[0]
        assert se_row["taxonomy_id"] == 9606
        assert type(se_row["taxonomy_id"]) is int

        # M3: valid layout aliases normalize to canonical layout matching immutable flavor.
        for alias in ("se", "single-end", "SINGLE_END", "  single  "):
            cat.update_metadata("LIB_SE", {"library_layout": alias})
            assert cat.query_libraries({"external_id": "LIB_SE"})[0]["library_layout"] == "SINGLE"

        for alias in ("pe", "paired-end", "PAIRED_END", " paired "):
            cat.update_metadata("LIB_PE", {"library_layout": alias})
            assert cat.query_libraries({"external_id": "LIB_PE"})[0]["library_layout"] == "PAIRED"

        # M3: mismatched layout against flavor or invalid/empty/non-string layout raises ValueError.
        for bad_se in ("PAIRED", "pe", "bogus", None, "", "   ", 123):
            with pytest.raises(ValueError, match="library_layout"):
                cat.update_metadata("LIB_SE", {"library_layout": bad_se})
        for bad_pe in ("SINGLE", "se", "mate_pair", None, "", True):
            with pytest.raises(ValueError, match="library_layout"):
                cat.update_metadata("LIB_PE", {"library_layout": bad_pe})
        assert cat.query_libraries({"external_id": "LIB_SE"})[0]["library_layout"] == "SINGLE"
        assert cat.query_libraries({"external_id": "LIB_PE"})[0]["library_layout"] == "PAIRED"

        # M4: update_metadata taxonomy_id accepts int, numeric string, or None; rejects bool/invalid/float.
        cat.update_metadata("LIB_SE", {"taxonomy_id": " 10090 "})
        assert cat.query_libraries({"external_id": "LIB_SE"})[0]["taxonomy_id"] == 10090
        cat.update_metadata("LIB_SE", {"taxonomy_id": 7227})
        assert cat.query_libraries({"external_id": "LIB_SE"})[0]["taxonomy_id"] == 7227
        cat.update_metadata("LIB_SE", {"taxonomy_id": None})
        assert cat.query_libraries({"external_id": "LIB_SE"})[0]["taxonomy_id"] is None

        for bad_tax in (True, False, "bad", "", "   ", "9606.0", 9606.5):
            with pytest.raises(ValueError, match="taxonomy_id"):
                cat.update_metadata("LIB_SE", {"taxonomy_id": bad_tax})

        # M4: register_chunk_and_libraries rejects invalid taxonomy_id and rolls back atomically.
        for idx, bad_tax in enumerate((True, False, "not_int", "", 9606.5)):
            bad_id = cat.reserve_library_ids(1)[0]
            with pytest.raises(ValueError, match="taxonomy_id"):
                cat.register_chunk_and_libraries(
                    f"bad_tax_{idx}.nsc",
                    {
                        "k": 20,
                        "n_libraries": 1,
                        "n_kmers": 0,
                        "n_postings": 0,
                        "file_bytes": 64,
                        "checksum_xxh64": 300 + idx,
                        "library_ids": [bad_id],
                    },
                    [
                        {
                            "library_id": bad_id,
                            "external_id": f"BAD_TAX_{idx}",
                            "study_id": sid,
                            "assay_type": "csRNA-seq",
                            "flavor": "csrna_se",
                            "taxonomy_id": bad_tax,
                        }
                    ],
                )
            assert cat.query_libraries({"external_id": f"BAD_TAX_{idx}"}) == []


def test_catalog_l8_resolve_paired_controls_cycle_and_l16_readonly_wal(tmp_path: Path) -> None:
    from nasca.catalog import Catalog
    from nasca.config import init_db

    # L8: resolve_paired_controls rejects pairing cycles sequentially and within a single batch (atomic rollback).
    db_path = tmp_path / "cycle_db"
    init_db(db_path, k=20)
    with Catalog(db_path) as cat:
        sid = cat.upsert_study("GSE_CYCLE")
        ids = cat.reserve_library_ids(3)
        _, fn = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn,
            {
                "k": 20,
                "n_libraries": 3,
                "n_kmers": 0,
                "n_postings": 0,
                "file_bytes": 64,
                "checksum_xxh64": 401,
                "library_ids": ids,
            },
            [
                {
                    "library_id": ids[i],
                    "external_id": name,
                    "study_id": sid,
                    "assay_type": "custom_assay",
                    "flavor": "csrna_se",
                    "library_layout": "SINGLE",
                }
                for i, name in enumerate(("CYC_A", "CYC_B", "CYC_C"))
            ],
        )

        # Single multi-pair batch containing a 3-node cycle must fail and roll back all writes.
        with pytest.raises(ValueError, match="cycle"):
            cat.resolve_paired_controls([("CYC_A", "CYC_B"), ("CYC_B", "CYC_C"), ("CYC_C", "CYC_A")])
        for name in ("CYC_A", "CYC_B", "CYC_C"):
            assert cat.query_libraries({"external_id": name})[0]["paired_control_library_id"] is None

        # Sequential pairing cycle A -> B, then B -> A must raise ValueError.
        assert cat.resolve_paired_controls([("CYC_A", "CYC_B")]) == 1
        with pytest.raises(ValueError, match="cycle"):
            cat.resolve_paired_controls([("CYC_B", "CYC_A")])
        assert cat.query_libraries({"external_id": "CYC_A"})[0]["paired_control_library_id"] == ids[1]
        assert cat.query_libraries({"external_id": "CYC_B"})[0]["paired_control_library_id"] is None

    # L16: Catalog(..., read_only=True) must NOT silently use immutable=1 when a non-empty -wal exists on a read-only DB.
    ro_wal_db = tmp_path / "ro_wal_db"
    init_db(ro_wal_db, k=20)
    with Catalog(ro_wal_db) as cat:
        cat.upsert_study("GSE_WAL_TEST")

    sqlite_file = ro_wal_db / "catalog.sqlite"
    wal_file = ro_wal_db / "catalog.sqlite-wal"
    shm_file = ro_wal_db / "catalog.sqlite-shm"

    # Keep a reader open while writing so SQLite leaves uncheckpointed frames in catalog.sqlite-wal.
    reader_conn = sqlite3.connect(sqlite_file)
    try:
        reader_conn.execute("BEGIN DEFERRED;")
        reader_conn.execute("SELECT COUNT(*) FROM studies;").fetchone()
        with Catalog(ro_wal_db) as writer_cat:
            writer_cat.upsert_study("GSE_WAL_UNCHECKPOINTED")
        assert wal_file.exists() and wal_file.stat().st_size > 0
        wal_bytes = wal_file.read_bytes()
    finally:
        reader_conn.close()

    # Recreate a non-empty -wal without -shm and freeze permissions to 0444/0555.
    wal_file.write_bytes(wal_bytes)
    if shm_file.exists():
        shm_file.unlink()

    chmod_targets: list[tuple[Path, int]] = []
    try:
        for root, _, files in os.walk(ro_wal_db):
            rp = Path(root)
            for fname in files:
                fp = rp / fname
                chmod_targets.append((fp, stat.S_IMODE(fp.stat().st_mode)))
                os.chmod(fp, 0o444)
        for root, _, _ in os.walk(ro_wal_db, topdown=False):
            rp = Path(root)
            chmod_targets.append((rp, stat.S_IMODE(rp.stat().st_mode)))
            os.chmod(rp, 0o555)

        with pytest.raises(sqlite3.OperationalError):
            Catalog(ro_wal_db, read_only=True)
    finally:
        for p, mode in reversed(chmod_targets):
            if p.exists():
                os.chmod(p, mode)


def test_ffi_m12_prepared_loci_softmask_k_mismatch(tmp_path: Path, fastq_writer, fasta_writer) -> None:
    import nasca._core as core

    fq = fastq_writer("sig.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    counted = core.count_library_fastqs([str(fq)], 20, "csrna_se")
    chunk_path = tmp_path / "chunk_000001.nsc"
    core.write_chunk(str(chunk_path), 20, [(1, counted)])

    seq_bytes = (f"AAAA{KMER_A}{KMER_SOFT}TTTT").encode("ascii")
    n_seq = len(seq_bytes)
    seq_offsets = np.array([0, n_seq], dtype="<u8").tobytes()
    plus_starts = np.array([0], dtype="<u4").tobytes()
    plus_ends = np.array([n_seq - 20 + 1], dtype="<u4").tobytes()
    minus_starts = np.array([19], dtype="<u4").tobytes()
    minus_ends = np.array([n_seq], dtype="<u4").tobytes()
    strand_flags = np.array([0b11], dtype=np.uint8).tobytes()

    prep_col = core.PreparedLoci.from_columnar(
        seq_bytes,
        seq_offsets,
        plus_starts,
        plus_ends,
        minus_starts,
        minus_ends,
        strand_flags,
        mask_softmasked=True,
        k=20,
    )

    fa = fasta_writer("genome.fa", [("chr1", f"AAAA{KMER_A}{KMER_SOFT}TTTT")])
    prep_bed = core.extract_bed_loci_from_fasta(
        fa,
        [("chr1", 0, n_seq, True, True)],
        20,
        mask_softmasked=True,
    )

    libs = [(1, 1, True)]
    for prep in (prep_col, prep_bed):
        # Matching k=20 succeeds in both query_aggregate and query_profile.
        agg_ok = core.query_aggregate([chunk_path], prep, libs, options={"k": 20})
        assert len(agg_ok["locus_len"]) == 4
        assert np.frombuffer(agg_ok["total_vals"], dtype="<u4").tolist() == [1]
        prof_ok = core.query_profile([chunk_path], prep, libs, options={"k": 20})
        assert np.frombuffer(prof_ok["plus_count"], dtype="<u4").tolist() == [1]

        # Mismatched k=24 raises ValueError in both query_aggregate and query_profile.
        with pytest.raises(ValueError, match="softmasked.*k=20.*k=24"):
            core.query_aggregate([chunk_path], prep, libs, options={"k": 24})
        with pytest.raises(ValueError, match="softmasked.*k=20.*k=24"):
            core.query_profile([chunk_path], prep, libs, options={"k": 24})


def test_ffi_m17_and_l10_error_paths_counted_library_bool_and_empty_columnar(
    tmp_path: Path, fastq_writer, fasta_writer
) -> None:
    import nasca._core as core

    # M17: Malformed FASTQ raises RuntimeError (NascaError::Format -> PyRuntimeError).
    bad_fq_header = tmp_path / "bad_header.fastq"
    bad_fq_header.write_text("NOT_AT_HEADER\n" + KMER_A + "\n+\n" + ("I" * 20) + "\n", encoding="ascii")
    with pytest.raises(RuntimeError):
        core.count_library_fastqs([str(bad_fq_header)], 20, "csrna_se")

    bad_fq_len = tmp_path / "bad_qual_len.fastq"
    bad_fq_len.write_text("@r1\n" + KMER_A + "\n+\nIII\n", encoding="ascii")
    with pytest.raises(RuntimeError):
        core.count_library_fastqs([str(bad_fq_len)], 20, "csrna_se")

    bad_fq_trunc = tmp_path / "truncated.fastq"
    bad_fq_trunc.write_text("@r1\n" + KMER_A + "\n", encoding="ascii")
    with pytest.raises(RuntimeError):
        core.count_library_fastqs([str(bad_fq_trunc)], 20, "csrna_se")

    # M17: CountedLibrary.layout and tss_mate across csrna_se, csrna_pe_r1, csrna_input_pe_r1, grocap_pe_r2.
    fq_ok = fastq_writer("ok.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    for flavor_name, exp_layout, exp_mate in (
        ("csrna_se", "SINGLE", "R1"),
        ("csrna_pe_r1", "PAIRED", "R1"),
        ("csrna_input_pe_r1", "PAIRED", "R1"),
        ("grocap_pe_r2", "PAIRED", "R2"),
    ):
        counted = core.count_library_fastqs([str(fq_ok)], 20, flavor_name)
        assert counted.flavor == flavor_name
        assert counted.layout == exp_layout
        assert counted.tss_mate == exp_mate

    counted_se = core.count_library_fastqs([str(fq_ok)], 20, "csrna_se")
    chunk_path = tmp_path / "chunk_ffi.nsc"
    core.write_chunk(str(chunk_path), 20, [(1, counted_se)])
    libs = [(1, 1, True)]

    # M17: PreparedLoci.from_columnar with n_loci=0 (both mask_softmasked=False and True).
    zero_off = np.zeros(1, dtype="<u8").tobytes()
    for sm in (False, True):
        prep_empty = core.PreparedLoci.from_columnar(
            b"", zero_off, b"", b"", b"", b"", b"", mask_softmasked=sm, k=20
        )
        assert len(prep_empty) == 0
        assert repr(prep_empty) == "PreparedLoci(n_loci=0)"
        agg_empty = core.query_aggregate([chunk_path], prep_empty, libs, options={"k": 20})
        assert agg_empty["locus_len"] == b""
        assert agg_empty["total_vals"] == b""
        prof_empty = core.query_profile([chunk_path], prep_empty, libs, options={"k": 20})
        assert prof_empty["locus_idx"] == b""

    # M17: Direct validation errors on query_aggregate_columnar and query_profile_columnar.
    valid_seq = KMER_A.encode("ascii")
    valid_off = np.array([0, 20], dtype="<u8").tobytes()
    valid_ps = np.array([0], dtype="<u4").tobytes()
    valid_pe = np.array([1], dtype="<u4").tobytes()
    valid_ms = np.array([19], dtype="<u4").tobytes()
    valid_me = np.array([20], dtype="<u4").tobytes()
    valid_sf = np.array([0b11], dtype=np.uint8).tobytes()

    for query_col_fn in (core.query_aggregate_columnar, core.query_profile_columnar):
        # seq_offsets not a multiple of 8 bytes
        with pytest.raises(ValueError, match="multiple of 8"):
            query_col_fn([chunk_path], b"", b"\x00\x00\x00", b"", b"", b"", b"", b"", libs, options={"k": 20})
        # Empty seq_offsets with non-empty sequences
        with pytest.raises(ValueError, match="seq_offsets"):
            query_col_fn([chunk_path], b"ACGT", b"", b"", b"", b"", b"", b"", libs, options={"k": 20})
        # plus_masks without plus_mask_offsets
        with pytest.raises(ValueError):
            query_col_fn(
                [chunk_path],
                valid_seq,
                valid_off,
                valid_ps,
                valid_pe,
                valid_ms,
                valid_me,
                valid_sf,
                libs,
                plus_masks=b"\x00",
                options={"k": 20},
            )
        # minus_mask_offsets without minus_masks
        with pytest.raises(ValueError):
            query_col_fn(
                [chunk_path],
                valid_seq,
                valid_off,
                valid_ps,
                valid_pe,
                valid_ms,
                valid_me,
                valid_sf,
                libs,
                minus_mask_offsets=np.array([0, 1], dtype="<u8").tobytes(),
                options={"k": 20},
            )
        # Out-of-bounds plus_end > seq_len
        with pytest.raises(ValueError):
            query_col_fn(
                [chunk_path],
                valid_seq,
                valid_off,
                valid_ps,
                np.array([25], dtype="<u4").tobytes(),
                valid_ms,
                valid_me,
                valid_sf,
                libs,
                options={"k": 20},
            )
        # Unknown query option
        with pytest.raises(ValueError, match="unknown query option"):
            query_col_fn(
                [chunk_path],
                valid_seq,
                valid_off,
                valid_ps,
                valid_pe,
                valid_ms,
                valid_me,
                valid_sf,
                libs,
                options={"k": 20, "bogus_option": 1},
            )

    # L10: Residual non-empty sequences/masks or non-zero initial offset when n_loci == 0 rejected.
    nonzero_off = np.array([1], dtype="<u8").tobytes()
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(b"ACGT", zero_off, b"", b"", b"", b"", b"")
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(b"", nonzero_off, b"", b"", b"", b"", b"")
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(
            b"", zero_off, b"", b"", b"", b"", b"", plus_masks=b"\x01", plus_mask_offsets=zero_off
        )
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(
            b"", zero_off, b"", b"", b"", b"", b"", minus_masks=b"", minus_mask_offsets=nonzero_off
        )
    for query_col_fn in (core.query_aggregate_columnar, core.query_profile_columnar):
        with pytest.raises(ValueError):
            query_col_fn([chunk_path], b"ACGT", zero_off, b"", b"", b"", b"", b"", libs, options={"k": 20})
        with pytest.raises(ValueError):
            query_col_fn(
                [chunk_path],
                b"",
                zero_off,
                b"",
                b"",
                b"",
                b"",
                b"",
                libs,
                plus_masks=b"\x00",
                plus_mask_offsets=zero_off,
                options={"k": 20},
            )

    # L10: Python bool rejected on integer and float FFI parameters across nasca._core.
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq_ok)], True, "csrna_se")
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq_ok)], 20, "csrna_se", min_count=True)
    with pytest.raises(ValueError):
        core.write_chunk(str(tmp_path / "bad_k.nsc"), True, [(1, counted_se)])
    with pytest.raises(ValueError):
        core.write_chunk(str(tmp_path / "bad_lib.nsc"), 20, [(True, counted_se)])
    with pytest.raises(ValueError):
        core.PreparedLoci.from_columnar(b"", zero_off, b"", b"", b"", b"", b"", mask_softmasked=True, k=True)

    fa = fasta_writer("l10.fa", [("chr1", KMER_A + KMER_B)])
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(fa, [("chr1", 0, 20, True, True)], True)
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(fa, [("chr1", False, 20, True, True)], 20)
    with pytest.raises(ValueError):
        core.extract_bed_loci_from_fasta(fa, [("chr1", 0, True, True, True)], 20)

    valid_locus_dict = {
        "sequence": KMER_A,
        "plus_start": 0,
        "plus_end": 1,
        "minus_start": 19,
        "minus_end": 20,
        "query_plus": True,
        "query_minus": True,
    }
    for query_fn in (core.query_aggregate, core.query_profile):
        with pytest.raises(ValueError):
            query_fn([chunk_path], [valid_locus_dict], [(True, 1, True)], options={"k": 20})
        with pytest.raises(ValueError):
            query_fn([chunk_path], [valid_locus_dict], [(1, False, True)], options={"k": 20})
        with pytest.raises(ValueError):
            query_fn([chunk_path], [{**valid_locus_dict, "plus_start": False}], libs, options={"k": 20})
        with pytest.raises(ValueError):
            query_fn([chunk_path], [{**valid_locus_dict, "minus_end": True}], libs, options={"k": 20})
        for opt_key, bad_val in (
            ("k", True),
            ("min_run_count", True),
            ("batch_size", True),
            ("cache_blocks", False),
            ("max_runs_fraction", True),
            ("max_kmer_cpm", False),
            ("dust_threshold", True),
        ):
            with pytest.raises(ValueError):
                query_fn([chunk_path], [valid_locus_dict], libs, options={opt_key: bad_val})


def test_procap_flavor_defaults_and_umi_ffi_bindings(fastq_writer) -> None:
    import nasca._core as core

    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    ra5rc = "GATCGTCGGACTGTAGAACTCTGAAC"
    truseq = "AGATCGGAAGAGCACACGTCT"
    v15 = "TCGTATGCCGTCTTCTGCTTG"

    expected_flavors = [
        ("procap_se", "SINGLE", "R1"),
        ("procap_tap_minus_se", "SINGLE", "R1"),
        ("procap_pe_r1", "PAIRED", "R1"),
        ("procap_tap_minus_pe_r1", "PAIRED", "R1"),
        ("procap_pe_r2", "PAIRED", "R2"),
        ("procap_tap_minus_pe_r2", "PAIRED", "R2"),
    ]
    for name, layout, mate in expected_flavors:
        defs = core.flavor_defaults(name)
        assert defs["flavor"] == name
        assert defs["layout"] == layout
        assert defs["tss_mate"] == mate
        assert defs["orientation"] == "sense"
        assert defs["adapter_seq"] == ra3
        assert defs["candidate_adapters"] == [ra3, ra5rc, truseq, v15]
        assert defs["umi_len"] == 0
        assert defs["umi_3p_len"] == 0
        assert defs["umi_dedup"] == "directional"

    # Single-mate 5' UMI directional vs exact + rc(RA5) auto-detection
    fq_5p = fastq_writer(
        "procap_5p_umi.fastq.gz",
        [
            ("@r1", "AAAAAA" + KMER_A + ra5rc, "I" * (6 + 20 + len(ra5rc))),
            ("@r2", "AAAAAA" + KMER_A + ra5rc, "I" * (6 + 20 + len(ra5rc))),
            ("@r3", "AAAAAC" + KMER_A + ra5rc, "I" * (6 + 20 + len(ra5rc))),
            ("@r4", "TTTTTT" + KMER_A + ra5rc, "I" * (6 + 20 + len(ra5rc))),
        ],
    )
    c_dir = core.count_library_fastqs(
        [str(fq_5p)], 20, "procap_se", umi_len=6, umi_dedup="directional"
    )
    assert c_dir.adapter_seq == ra5rc
    assert c_dir.umi_len == 6
    assert c_dir.umi_3p_len == 0
    assert c_dir.umi_dedup == "directional"
    assert c_dir.qc_dict()["kept_reads"] == 4
    assert c_dir.qc_dict()["effective_reads"] == 2  # AAAAAA(2)+AAAAAC(1) -> 1, TTTTTT(1) -> 1

    c_exact = core.count_library_fastqs(
        [str(fq_5p)], 20, "procap_se", umi_len=6, umi_dedup="exact"
    )
    assert c_exact.umi_dedup == "exact"
    assert c_exact.qc_dict()["kept_reads"] == 4
    assert c_exact.qc_dict()["effective_reads"] == 3

    # Lockstep PE dual-UMI on procap_pe_r2
    fq_r2 = fastq_writer(
        "procap_R2.fastq.gz",
        [
            ("@p1/2", "AAAAAA" + KMER_A + "GGGG", "I" * 30),
            ("@p2/2", "AAAAAA" + KMER_A + "CCCC", "I" * 30),
            ("@p3/2", "AAAAAA" + KMER_A + "TTTT", "I" * 30),
        ],
    )
    fq_r1 = fastq_writer(
        "procap_R1.fastq.gz",
        [
            ("@p1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@p2/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@p3/1", "GGGGGGACTGACTGACTG", "I" * 18),
        ],
    )
    c_dual = core.count_library_fastqs(
        [str(fq_r2)],
        20,
        "procap_pe_r2",
        mate_paths=[str(fq_r1)],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    assert c_dual.umi_len == 6
    assert c_dual.umi_3p_len == 6
    assert c_dual.umi_dedup == "directional"
    assert c_dual.qc_dict()["kept_reads"] == 3
    assert c_dual.qc_dict()["effective_reads"] == 2

    # Validation errors: bool, negative, >32 combined, invalid mode, desync mate
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq_5p)], 20, "procap_se", umi_len=True)
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq_5p)], 20, "procap_se", umi_3p_len=False)
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq_5p)], 20, "procap_se", umi_len=-1)
    with pytest.raises(ValueError):
        core.count_library_fastqs(
            [str(fq_r2)], 20, "procap_pe_r2", mate_paths=[str(fq_r1)], umi_len=20, umi_3p_len=13
        )
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq_5p)], 20, "procap_se", umi_len=6, umi_dedup="hamming")

    fq_r1_desync = fastq_writer(
        "procap_R1_bad.fastq.gz",
        [("@wrong/1", "CCCCCCACTGACTGACTG", "I" * 18)],
    )
    with pytest.raises(RuntimeError):
        core.count_library_fastqs(
            [str(fq_r2)],
            20,
            "procap_pe_r2",
            mate_paths=[str(fq_r1_desync)],
            umi_len=6,
            umi_3p_len=6,
        )


def test_procap_catalog_classification_family_and_pairing(tmp_path: Path) -> None:
    from nasca.catalog import (
        Catalog,
        _assay_family,
        _is_control_assay,
        _is_control_library,
        _is_signal_assay,
        _is_signal_library,
    )
    from nasca.config import init_db

    for sig in ("PRO-cap", "pro-cap", "procap_se", "procap_pe_r1", "procap_pe_r2"):
        assert _assay_family(sig) == "procap"
        assert _is_signal_assay(sig) is True
        assert _is_control_assay(sig) is False

    for ctrl in (
        "PRO-cap_TAP-minus",
        "PRO-cap_tap_minus",
        "procap_tap_minus_se",
        "procap_tap_minus_pe_r1",
        "procap_tap_minus_pe_r2",
    ):
        assert _assay_family(ctrl) == "procap"
        assert _is_control_assay(ctrl) is True
        assert _is_signal_assay(ctrl) is False
        assert _is_control_library("custom_ctrl", ctrl) is True
        assert _is_signal_library("custom_ctrl", ctrl) is False

    db_path = tmp_path / "procap_cat_db"
    init_db(db_path, k=20)
    with Catalog(db_path) as cat:
        sid = cat.upsert_study("GSE_PROCAP_CAT")
        ids = cat.reserve_library_ids(3)
        _, fn = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn,
            {
                "k": 20,
                "n_libraries": 3,
                "n_kmers": 0,
                "n_postings": 0,
                "file_bytes": 64,
                "checksum_xxh64": 501,
                "library_ids": ids,
            },
            [
                {
                    "library_id": ids[0],
                    "external_id": "PC_SIG_1",
                    "study_id": sid,
                    "assay_type": "PRO-cap",
                    "flavor": "procap_pe_r2",
                    "umi_len": 6,
                    "library_layout": "PAIRED",
                    "extra_meta": {"umi_3p_len": 6, "umi_dedup": "directional"},
                },
                {
                    "library_id": ids[1],
                    "external_id": "PC_SIG_2",
                    "study_id": sid,
                    "assay_type": "PRO-cap",
                    "flavor": "procap_pe_r1",
                    "library_layout": "PAIRED",
                },
                {
                    "library_id": ids[2],
                    "external_id": "PC_CTRL_1",
                    "study_id": sid,
                    "assay_type": "PRO-cap_TAP-minus",
                    "flavor": "procap_tap_minus_pe_r2",
                    "library_layout": "PAIRED",
                },
            ],
        )

        assert cat.resolve_paired_controls([("PC_SIG_1", "PC_CTRL_1")]) == 1
        with pytest.raises(ValueError, match="control library"):
            cat.resolve_paired_controls([("PC_CTRL_1", "PC_SIG_1")])
        with pytest.raises(ValueError, match="signal library"):
            cat.resolve_paired_controls([("PC_SIG_1", "PC_SIG_2")])


def test_update_metadata_guards_immutable_umi_extra_meta(tmp_path: Path) -> None:
    import json

    from nasca.catalog import Catalog
    from nasca.config import init_db

    db_path = tmp_path / "umi_meta_guard_db"
    init_db(db_path, k=20)

    with Catalog(db_path) as cat:
        sid = cat.upsert_study("GSE_UMI_GUARD")
        ids = cat.reserve_library_ids(3)
        _, fn = cat.next_chunk_filename()
        cat.register_chunk_and_libraries(
            fn,
            {
                "k": 20,
                "n_libraries": 3,
                "n_kmers": 0,
                "n_postings": 0,
                "file_bytes": 64,
                "checksum_xxh64": 601,
                "library_ids": ids,
            },
            [
                {
                    "library_id": ids[0],
                    "external_id": "LIB_UMI",
                    "study_id": sid,
                    "assay_type": "PRO-cap",
                    "flavor": "procap_pe_r2",
                    "library_layout": "PAIRED",
                    "umi_len": 6,
                    "cell_type": "K562",
                    "extra_meta": {"umi_3p_len": 6, "umi_dedup": "directional", "note": "orig"},
                },
                {
                    "library_id": ids[1],
                    "external_id": "LIB_UMI_ONE",
                    "study_id": sid,
                    "assay_type": "PRO-cap",
                    "flavor": "procap_pe_r2",
                    "library_layout": "PAIRED",
                    "umi_len": 4,
                    "extra_meta": {"umi_3p_len": 1, "umi_dedup": "exact"},
                },
                {
                    "library_id": ids[2],
                    "external_id": "LIB_NO_UMI",
                    "study_id": sid,
                    "assay_type": "csRNA-seq",
                    "flavor": "csrna_se",
                    "library_layout": "SINGLE",
                    "extra_meta": {"note": "plain"},
                },
            ],
        )

        # 1. Adding immutable UMI keys via extra_meta or extra_meta_json is rejected atomically.
        for bad_update in (
            {"extra_meta": {"umi_3p_len": 6}},
            {"extra_meta": {"umi_dedup": "directional"}},
            {"extra_meta": {"umi_3p_len": 0, "umi_dedup": "exact"}},
            {"extra_meta_json": json.dumps({"note": "plain", "umi_3p_len": 6})},
            {"extra_meta_json": json.dumps({"note": "plain", "umi_dedup": "directional"})},
        ):
            with pytest.raises(ValueError, match="immutable UMI"):
                cat.update_metadata("LIB_NO_UMI", {"cell_type": "HeLa", **bad_update})
        no_umi_row = cat.query_libraries({"external_id": "LIB_NO_UMI"})[0]
        assert no_umi_row["cell_type"] is None
        assert no_umi_row["extra_meta"] == {"note": "plain"}

        # 2. Modifying values or changing types via extra_meta or extra_meta_json is rejected.
        for bad_update in (
            {"extra_meta": {"umi_3p_len": 8}},
            {"extra_meta": {"umi_dedup": "exact"}},
            {"extra_meta": {"umi_3p_len": "6"}},
            {"extra_meta": {"umi_3p_len": 6.0}},
            {"extra_meta": {"umi_3p_len": None}},
            {"extra_meta": {"umi_dedup": 1}},
            {"extra_meta_json": json.dumps({"umi_3p_len": 8, "umi_dedup": "directional"})},
            {"extra_meta_json": json.dumps({"umi_3p_len": 6, "umi_dedup": "exact"})},
            {"extra_meta_json": json.dumps({"umi_3p_len": "6", "umi_dedup": "directional"})},
            {"extra_meta_json": json.dumps({"umi_3p_len": 6.0, "umi_dedup": "directional"})},
        ):
            with pytest.raises(ValueError, match="immutable UMI"):
                cat.update_metadata("LIB_UMI", {"cell_type": "U2OS", **bad_update})
        # Also verify int(1) -> bool(True) type change is rejected despite 1 == True in Python.
        for bad_bool_update in (
            {"extra_meta": {"umi_3p_len": True}},
            {"extra_meta_json": json.dumps({"umi_3p_len": True, "umi_dedup": "exact"})},
        ):
            with pytest.raises(ValueError, match="immutable UMI"):
                cat.update_metadata("LIB_UMI_ONE", bad_bool_update)

        # 3. Deleting umi_3p_len, umi_dedup, or both via extra_meta_json is rejected.
        for del_json in (
            json.dumps({"umi_dedup": "directional", "note": "orig"}),
            json.dumps({"umi_3p_len": 6, "note": "orig"}),
            json.dumps({"note": "orig"}),
            "{}",
        ):
            with pytest.raises(ValueError, match="immutable UMI"):
                cat.update_metadata("LIB_UMI", {"cell_type": "U2OS", "extra_meta_json": del_json})

        # Confirm failed updates left LIB_UMI completely unmodified.
        unchanged = cat.query_libraries({"external_id": "LIB_UMI"})[0]
        assert unchanged["cell_type"] == "K562"
        assert unchanged["extra_meta"] == {
            "umi_3p_len": 6,
            "umi_dedup": "directional",
            "note": "orig",
        }

        # 4. Unrelated updates and exact-same-type/value no-ops are allowed.
        cat.update_metadata("LIB_UMI", {"cell_type": "HeLa", "extra_meta": {"curator": "alice"}})
        after_unrelated = cat.query_libraries({"external_id": "LIB_UMI"})[0]
        assert after_unrelated["cell_type"] == "HeLa"
        assert after_unrelated["extra_meta"] == {
            "umi_3p_len": 6,
            "umi_dedup": "directional",
            "note": "orig",
            "curator": "alice",
        }

        cat.update_metadata(
            "LIB_UMI",
            {"extra_meta": {"umi_3p_len": 6, "umi_dedup": "directional", "note": "noop_ok"}},
        )
        assert cat.query_libraries({"external_id": "LIB_UMI"})[0]["extra_meta"]["note"] == "noop_ok"

        cat.update_metadata(
            "LIB_UMI",
            {
                "extra_meta_json": json.dumps(
                    {"umi_3p_len": 6, "umi_dedup": "directional", "replaced": True}
                )
            },
        )
        assert cat.query_libraries({"external_id": "LIB_UMI"})[0]["extra_meta"] == {
            "umi_3p_len": 6,
            "umi_dedup": "directional",
            "replaced": True,
        }

        cat.update_metadata("LIB_NO_UMI", {"extra_meta_json": json.dumps({"note": "replaced"})})
        assert cat.query_libraries({"external_id": "LIB_NO_UMI"})[0]["extra_meta"] == {
            "note": "replaced"
        }


def test_procap_umi_ffi_error_paths_adapter_and_exports(fastq_writer) -> None:
    import nasca._core as core

    # [LOW-02]: MAX_TOTAL_UMI_LEN export and CountedLibrary.orientation getter.
    assert core.MAX_TOTAL_UMI_LEN == 32
    assert type(core.MAX_TOTAL_UMI_LEN) is int

    ra5rc = "GATCGTCGGACTGTAGAACTCTGAAC"
    fq_se = fastq_writer(
        "procap_adp_se.fastq.gz",
        [
            ("@r1", KMER_A + ra5rc, "I" * (20 + len(ra5rc))),
            # 10bp insert + 26bp RA5 revcomp = 36bp total: trimmed -> <20bp (too_short),
            # but with adapter="" (trimming disabled) stays 36bp >= 20bp and is kept.
            ("@r2", "ACGTACGTAC" + ra5rc, "I" * (10 + len(ra5rc))),
        ],
    )
    fq_r2_a = fastq_writer("pe_r2_a.fastq.gz", [("@p1/2", "AAAAAA" + KMER_A + ra5rc, "I" * (6 + 20 + len(ra5rc)))])
    fq_r2_b = fastq_writer("pe_r2_b.fastq.gz", [("@p2/2", "TTTTTT" + KMER_B + ra5rc, "I" * (6 + 20 + len(ra5rc)))])
    fq_r1_a = fastq_writer("pe_r1_a.fastq.gz", [("@p1/1", "CCCCCCACTGACTGACTG", "I" * 18)])
    fq_r1_b = fastq_writer("pe_r1_b.fastq.gz", [("@p2/1", "GGGGGGACTGACTGACTG", "I" * 18)])

    # Default auto-detection on procap_se detects ra5rc and drops short @r2.
    c_auto = core.count_library_fastqs([str(fq_se)], 20, "procap_se")
    assert c_auto.orientation == "sense"
    assert c_auto.adapter_seq == ra5rc
    assert c_auto.qc_dict()["kept_reads"] == 1
    assert c_auto.qc_dict()["too_short_reads"] == 1
    assert c_auto.qc_dict()["adapter_trimmed_reads"] == 2

    # Explicit adapter="" disables adapter trimming and candidate auto-detection on procap_*.
    c_no_trim = core.count_library_fastqs([str(fq_se)], 20, "procap_se", adapter="")
    assert c_no_trim.orientation == "sense"
    assert c_no_trim.adapter_seq == ""
    assert c_no_trim.qc_dict()["kept_reads"] == 2
    assert c_no_trim.qc_dict()["too_short_reads"] == 0
    assert c_no_trim.qc_dict()["adapter_trimmed_reads"] == 0

    c_pe_no_trim = core.count_library_fastqs(
        [str(fq_r2_a)],
        20,
        "procap_pe_r2",
        adapter="",
        mate_paths=[str(fq_r1_a)],
        umi_len=6,
        umi_3p_len=6,
    )
    assert c_pe_no_trim.orientation == "sense"
    assert c_pe_no_trim.adapter_seq == ""
    assert c_pe_no_trim.qc_dict()["adapter_trimmed_reads"] == 0
    assert c_pe_no_trim.qc_dict()["kept_reads"] == 1
    assert c_pe_no_trim.qc_dict()["effective_reads"] == 1

    # Also verify CountedLibrary.orientation across csRNA-seq and GRO-cap flavors.
    for flav in ("csrna_se", "grocap_se"):
        assert core.count_library_fastqs([str(fq_se)], 20, flav).orientation == "sense"

    # [MED-09] FFI error paths:
    # 1. mate_paths passed with single-end flavor (procap_se) -> ValueError.
    with pytest.raises(ValueError, match="mate_paths"):
        core.count_library_fastqs([str(fq_se)], 20, "procap_se", mate_paths=[str(fq_r1_a)])
    with pytest.raises(ValueError, match="paired-end"):
        core.count_library_fastqs(
            [str(fq_se)], 20, "procap_se", mate_paths=[str(fq_r1_a)], umi_3p_len=6
        )

    # 2. mate_paths=None with umi_3p_len > 0 on paired flavor -> ValueError.
    with pytest.raises(ValueError, match="mate_paths"):
        core.count_library_fastqs([str(fq_r2_a)], 20, "procap_pe_r2", mate_paths=None, umi_3p_len=6)

    # 3. mate_paths length mismatch vs paths -> ValueError.
    with pytest.raises(ValueError, match="length"):
        core.count_library_fastqs(
            [str(fq_r2_a), str(fq_r2_b)],
            20,
            "procap_pe_r2",
            mate_paths=[str(fq_r1_a)],
            umi_len=6,
            umi_3p_len=6,
        )
    with pytest.raises(ValueError, match="length"):
        core.count_library_fastqs(
            [str(fq_r2_a)],
            20,
            "procap_pe_r2",
            mate_paths=[str(fq_r1_a), str(fq_r1_b)],
            umi_len=6,
            umi_3p_len=6,
        )

    # 4. [MED-08] FFI: min_count=0 and bool min_count -> ValueError.
    with pytest.raises(ValueError, match="min_count"):
        core.count_library_fastqs([str(fq_se)], 20, "procap_se", min_count=0)
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq_se)], 20, "procap_se", min_count=True)
    with pytest.raises(ValueError):
        core.count_library_fastqs([str(fq_se)], 20, "procap_se", min_count=False)






