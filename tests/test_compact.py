from __future__ import annotations

from pathlib import Path

import pytest

from conftest import ADAPTER, KMER_A, KMER_B, KMER_C, KMER_D, revcomp
import nasca._core as core
from nasca.catalog import Catalog
from nasca.config import init_db
from nasca.ingest import compact_db, index_library
from nasca.query import NascaDB


def _build_locus(kmer: str) -> dict:
    seq = f"AAAA{kmer}TTTT"
    return {
        "sequence": seq,
        "plus_start": 4,
        "plus_end": 4 + len(kmer),
        "minus_start": 0,
        "minus_end": 0,
        "query_plus": True,
        "query_minus": False,
    }


def _run_aggregate(db_path: Path) -> dict[str, bytes]:
    with Catalog(db_path) as cat:
        chunks = cat.get_active_chunks()
        libs = cat.query_libraries()
        chunk_paths = [str(cat.chunks_dir / c["filename"]) for c in chunks]
        lib_tuples = [
            (
                int(lib["library_id"]),
                int(lib["effective_reads"]),
                lib["assay_type"] != "csRNA-seq_input",
            )
            for lib in libs
        ]
    loci = [_build_locus(KMER_A), _build_locus(KMER_B), _build_locus(KMER_C), _build_locus(KMER_D)]
    return core.query_aggregate(chunk_paths, loci, lib_tuples, {"k": 20})


def test_compact_db_merges_three_chunks_strips_deleted_and_preserves_queries(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    fq1 = fastq_writer(
        "b1.fastq.gz",
        [
            ("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq2 = fastq_writer(
        "b2.fastq.gz",
        [
            ("@r3", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r4", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq3 = fastq_writer(
        "b3.fastq.gz",
        [
            ("@r5", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )

    r1 = index_library(db_path, [fq1], external_id="LIB_1", study_accession="S1")
    r2 = index_library(db_path, [fq2], external_id="LIB_2", study_accession="S1")
    r3 = index_library(
        db_path,
        [fq3],
        external_id="LIB_3",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
        study_accession="S1",
    )

    with Catalog(db_path) as cat:
        old_chunks = cat.get_active_chunks()
        assert len(old_chunks) == 3
        old_files = [cat.chunks_dir / c["filename"] for c in old_chunks]
        assert all(p.is_file() for p in old_files)

        cat.soft_delete_library("LIB_2")

    before_query = _run_aggregate(db_path)

    compact_res = compact_db(db_path)
    assert compact_res["compacted"] is True
    assert len(compact_res["old_chunk_ids"]) == 3

    for old_p in old_files:
        assert not old_p.exists()

    nsc_files = list((db_path / "chunks").glob("*.nsc"))
    assert len(nsc_files) == 1

    with Catalog(db_path) as cat:
        active_chunks = cat.get_active_chunks()
        assert len(active_chunks) == 1
        compacted_chunk = active_chunks[0]
        assert compacted_chunk["chunk_id"] == compact_res["new_chunk_id"]
        assert compacted_chunk["library_ids"] == [r1["library_id"], r3["library_id"]]
        assert r2["library_id"] not in compacted_chunk["library_ids"]

        verified = core.verify_chunk(str(cat.chunks_dir / compacted_chunk["filename"]))
        assert verified["library_ids"] == [r1["library_id"], r3["library_id"]]
        assert r2["library_id"] not in verified["library_ids"]

    after_query = _run_aggregate(db_path)
    assert after_query == before_query


def test_compact_db_noop_and_single_chunk_with_deleted(tmp_path: Path, fastq_writer) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    # Empty DB -> no-op
    res_empty = compact_db(db_path)
    assert res_empty["compacted"] is False

    fq1 = fastq_writer(
        "s1.fastq.gz",
        [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    index_library(db_path, [fq1], external_id="ONLY_LIB")

    with Catalog(db_path) as cat:
        orig_chunk = cat.get_active_chunks()[0]
        orig_path = cat.chunks_dir / orig_chunk["filename"]

    # 1 active chunk with 0 inactive libraries -> no-op
    res_single_clean = compact_db(db_path)
    assert res_single_clean["compacted"] is False
    assert orig_path.is_file()

    # Soft-delete the library in that single chunk -> MUST compact to strip it
    with Catalog(db_path) as cat:
        cat.soft_delete_library("ONLY_LIB")

    res_single_dirty = compact_db(db_path)
    assert res_single_dirty["compacted"] is True
    assert not orig_path.exists()
    with Catalog(db_path) as cat:
        chunks = cat.get_active_chunks()
        assert len(chunks) == 1
        assert chunks[0]["n_libraries"] == 0
        assert chunks[0]["library_ids"] == []
        verified = core.verify_chunk(str(cat.chunks_dir / chunks[0]["filename"]))
        assert verified["library_ids"] == []
        assert cat.summary()["n_active_libraries"] == 0

    # Post-compaction 0-library NascaDB.query() and profile() succeed cleanly
    db = NascaDB(db_path)
    q_empty = db.query(sequences=[("loc_a", KMER_A)])
    assert q_empty.shape == (0, 1)
    assert q_empty.obs.height == 0
    assert q_empty.var.height == 1
    assert q_empty.total_counts.nnz == 0
    assert q_empty.has_paired_input is False
    p_empty = db.profile(sequences=[("loc_a", KMER_A)])
    assert p_empty.df.height == 0


def test_compact_db_swap_failure_preserves_old_chunks_and_cleans_new_chunk(
    tmp_path: Path, fastq_writer, monkeypatch
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    fq1 = fastq_writer("a.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq2 = fastq_writer("b.fastq.gz", [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    index_library(db_path, [fq1], external_id="L1")
    index_library(db_path, [fq2], external_id="L2")

    with Catalog(db_path) as cat:
        old_files = [cat.chunks_dir / c["filename"] for c in cat.get_active_chunks()]

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated swap failure")

    monkeypatch.setattr(Catalog, "swap_compacted_chunks", _boom)

    with pytest.raises(RuntimeError, match="simulated swap failure"):
        compact_db(db_path)

    # Old chunks remain untouched and no orphaned new .nsc exists
    assert all(p.is_file() for p in old_files)
    assert sorted((db_path / "chunks").glob("*.nsc")) == sorted(old_files)


def test_compact_db_subset_chunk_ids_leaves_other_chunks_untouched(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    fq1 = fastq_writer("c1.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq2 = fastq_writer("c2.fastq.gz", [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq3 = fastq_writer("c3.fastq.gz", [("@r3", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))])

    r1 = index_library(db_path, [fq1], external_id="L1")
    r2 = index_library(db_path, [fq2], external_id="L2")
    r3 = index_library(db_path, [fq3], external_id="L3")

    res = compact_db(db_path, chunk_ids=[r1["chunk_id"], r2["chunk_id"]])
    assert res["compacted"] is True
    assert res["old_chunk_ids"] == [r1["chunk_id"], r2["chunk_id"]]

    with Catalog(db_path) as cat:
        active_chunks = cat.get_active_chunks()
        assert len(active_chunks) == 2
        assert not (cat.chunks_dir / r1["chunk_filename"]).exists()
        assert not (cat.chunks_dir / r2["chunk_filename"]).exists()
        assert (cat.chunks_dir / r3["chunk_filename"]).is_file()
        assert [c["library_ids"] for c in active_chunks] == [
            [r3["library_id"]],
            [r1["library_id"], r2["library_id"]],
        ]



def test_compact_db_preserves_filtered_paired_query_and_profile_invariance(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db_invar"
    db = NascaDB(db_path)
    db.init(k=20)

    low_comp = "ACACACACACACACACACAC"
    # 5 separate chunks: 2 paired signal+input sets, 1 unpaired signal to be soft-deleted.
    fq_c1 = fastq_writer(
        "c1.fq.gz",
        [
            ("@c1a", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@c1b", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_s1 = fastq_writer(
        "s1.fq.gz",
        [
            ("@s1a1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s1a2", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s1b1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s1d1", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s1lc", low_comp + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_c2 = fastq_writer(
        "c2.fq.gz",
        [
            ("@c2c", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_s2 = fastq_writer(
        "s2.fq.gz",
        [
            ("@s2a", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s2c1", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s2c2", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s2c3", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s2lc", low_comp + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_del = fastq_writer(
        "del.fq.gz",
        [("@del1", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )

    db.index_library([fq_c1], external_id="C1", assay_type="csRNA-seq_input", flavor="csrna_input_se")
    db.index_library([fq_s1], external_id="S1", paired_control_id="C1", metadata={"cell_type": "U2OS"})
    db.index_library([fq_c2], external_id="C2", assay_type="csRNA-seq_input", flavor="csrna_input_se")
    db.index_library([fq_s2], external_id="S2", paired_control_id="C2", metadata={"cell_type": "HepG2"})
    db.index_library([fq_del], external_id="S_DEL", metadata={"cell_type": "U2OS"})

    with Catalog(db_path) as cat:
        cat.soft_delete_library("S_DEL")
        assert len(cat.get_active_chunks()) == 5

    loci = [
        ("loc_ab", f"{revcomp(KMER_B)}CCCCC{KMER_A}"),
        ("loc_c", KMER_C),
        ("loc_d", KMER_D),
        ("loc_lc", low_comp),
    ]
    filter_kwargs = dict(
        sequences=loci,
        include_input=True,
        max_runs_fraction=0.75,
        max_kmer_cpm=500_000.0,
        mask_low_complexity=True,
        min_run_count=1,
    )

    q_before = db.query(**filter_kwargs)
    p_before = db.profile(**filter_kwargs)
    assert q_before.obs["external_id"].to_list() == ["S1", "S2"]
    assert q_before.var["n_kmers_masked"].sum() > 0
    assert q_before.var["n_kmers_masked"].to_list() == [1, 1, 0, 2]
    # Verify exact per-locus filtered counts:
    # - loc_ab: KMER_A (+ strand) masked by max_runs_fraction (== 0), KMER_B (- strand) kept in S1/C1 (== 1)
    # - loc_c: KMER_C masked by max_kmer_cpm (== 0)
    # - loc_d: KMER_D kept in S1 (== 1 > 0; soft-deleted S_DEL excluded from n_signal_runs)
    # - loc_lc: low_comp masked by mask_low_complexity (== 0)
    assert q_before.plus_counts.toarray().tolist() == [[0, 0, 1, 0], [0, 0, 0, 0]]
    assert q_before.minus_counts.toarray().tolist() == [[1, 0, 0, 0], [0, 0, 0, 0]]
    assert q_before.total_counts.toarray().tolist() == [[1, 0, 1, 0], [0, 0, 0, 0]]
    assert q_before.input_counts.toarray().tolist() == [[1, 0, 0, 0], [0, 0, 0, 0]]

    comp = db.compact()
    assert comp["compacted"] is True
    assert len(comp["old_chunk_ids"]) == 5

    q_after = db.query(**filter_kwargs)
    p_after = db.profile(**filter_kwargs)

    assert q_before.to_polars(dense=True).equals(q_after.to_polars(dense=True))
    assert q_before.to_polars(dense=False).equals(q_after.to_polars(dense=False))
    assert q_before.var.equals(q_after.var)
    assert q_before.obs.equals(q_after.obs)
    ad_b, ad_a = q_before.to_anndata(), q_after.to_anndata()
    assert (ad_b.X - ad_a.X).nnz == 0
    for layer_name in ad_b.layers:
        assert (ad_b.layers[layer_name] - ad_a.layers[layer_name]).nnz == 0
    assert p_before.to_polars().equals(p_after.to_polars())


def test_compact_db_validation_error_paths_and_verify_failure_cleanup(
    tmp_path: Path, fastq_writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nasca.ingest as ingest_mod

    db_path = tmp_path / "db_err"
    init_db(db_path, k=20)
    fq1 = fastq_writer("a.fq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq2 = fastq_writer("b.fq.gz", [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    r1 = index_library(db_path, [fq1], external_id="L1")
    r2 = index_library(db_path, [fq2], external_id="L2")
    cid1, cid2 = r1["chunk_id"], r2["chunk_id"]

    # Empty, duplicate, and unknown chunk_ids must raise ValueError.
    with pytest.raises(ValueError, match="non-empty"):
        compact_db(db_path, chunk_ids=[])
    with pytest.raises(ValueError, match="duplicate"):
        compact_db(db_path, chunk_ids=[cid1, cid1])
    with pytest.raises(ValueError, match="Unknown or inactive"):
        compact_db(db_path, chunk_ids=[9999])

    # verify_chunk failure cleans up the newly written .nsc and leaves old chunks intact.
    with Catalog(db_path, read_only=True) as cat:
        old_files = [cat.chunks_dir / c["filename"] for c in cat.get_active_chunks()]

    def _boom_verify(path: str):
        raise RuntimeError("simulated verify_chunk failure")

    monkeypatch.setattr(ingest_mod, "verify_chunk", _boom_verify)
    with pytest.raises(RuntimeError, match="simulated verify_chunk failure"):
        compact_db(db_path)
    assert sorted((db_path / "chunks").glob("*.nsc")) == sorted(old_files)
    monkeypatch.undo()

    # Compact cleanly, then passing now-inactive chunk_id must raise ValueError.
    res = compact_db(db_path)
    assert res["compacted"] is True
    with pytest.raises(ValueError, match="Unknown or inactive"):
        compact_db(db_path, chunk_ids=[cid1])

    # Missing .nsc file on disk raises FileNotFoundError before writing anything.
    fq3 = fastq_writer("c.fq.gz", [("@r3", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))])
    r3 = index_library(db_path, [fq3], external_id="L3")
    missing_nsc = db_path / "chunks" / r3["chunk_filename"]
    missing_nsc.unlink()
    with pytest.raises(FileNotFoundError, match="Chunk file missing"):
        compact_db(db_path)


def test_compact_db_partitions_batches_when_active_libraries_exceed_max_chunk_libraries(
    tmp_path: Path, fastq_writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nasca.ingest as ingest_mod

    db_path = tmp_path / "db_batched"
    db = NascaDB(db_path)
    db.init(k=20)

    kmers = [KMER_A, KMER_B, KMER_C, KMER_D, KMER_A]
    results = []
    for i, kmer in enumerate(kmers, start=1):
        fq = fastq_writer(
            f"lib{i}.fastq.gz",
            [(f"@r{i}", kmer + ADAPTER, "I" * (20 + len(ADAPTER)))],
        )
        results.append(index_library(db_path, [fq], external_id=f"L{i}"))

    # Add a 6th library and soft-delete it so batching also exercises stripping an inactive library
    fq_del = fastq_writer("del.fastq.gz", [("@rd", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER)))])
    r_del = index_library(db_path, [fq_del], external_id="L_DEL")
    with Catalog(db_path) as cat:
        cat.soft_delete_library("L_DEL")
        assert len(cat.get_active_chunks()) == 6

    loci = [("a", KMER_A), ("b", KMER_B), ("c", KMER_C), ("d", KMER_D)]
    q_before = db.query(sequences=loci)

    monkeypatch.setattr(ingest_mod, "MAX_CHUNK_LIBRARIES", 2)

    # Explicit chunk_ids exceeding MAX_CHUNK_LIBRARIES raises ValueError
    with pytest.raises(ValueError, match="MAX_CHUNK_LIBRARIES"):
        compact_db(db_path, chunk_ids=[results[0]["chunk_id"], results[1]["chunk_id"], results[2]["chunk_id"]])

    # chunk_ids=None partitions 5 active + 1 deleted chunks into batches of <= 2 active libraries:
    # bin 0: [c1, c2, c_del] (2 active, has_inactive=True) -> compacted
    # bin 1: [c3, c4] (2 active) -> compacted
    # bin 2: [c5] (1 active, clean singleton) -> left untouched
    comp = compact_db(db_path)
    assert comp["compacted"] is True
    assert len(comp["new_chunk_ids"]) == 2
    assert len(comp["new_chunk_filenames"]) == 2
    assert set(comp["old_chunk_ids"]) == {
        results[0]["chunk_id"],
        results[1]["chunk_id"],
        results[2]["chunk_id"],
        results[3]["chunk_id"],
        r_del["chunk_id"],
    }
    assert len(comp["removed_files"]) == 5

    with Catalog(db_path, read_only=True) as cat:
        active_chunks = cat.get_active_chunks()
        assert len(active_chunks) == 3
        assert sorted(len(c["library_ids"]) for c in active_chunks) == [1, 2, 2]
        assert all(len(c["library_ids"]) <= 2 for c in active_chunks)
        for ch in active_chunks:
            verified = core.verify_chunk(str(cat.chunks_dir / ch["filename"]))
            assert verified["library_ids"] == ch["library_ids"]
            assert r_del["library_id"] not in verified["library_ids"]

    q_after = db.query(sequences=loci)
    assert q_before.to_polars(dense=True).equals(q_after.to_polars(dense=True))

    # Second run has no eligible batches (sizes [1, 2, 2], 0 inactive) -> no-op
    comp_noop = compact_db(db_path)
    assert comp_noop["compacted"] is False
    assert comp_noop["new_chunk_ids"] == []


def test_compact_db_umi_dedup_max_kmer_cpm_invariance(
    tmp_path: Path, fastq_writer
) -> None:
    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    db_path = tmp_path / "db_umi_cpm_compact"
    db = NascaDB(db_path)
    db.init(k=20)

    def _pair_records(specs: list[tuple[str, str, str, str]]):
        r2_recs = [
            (f"@{rid} 2:N:0:1", f"{u5}{kmer}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3)))
            for rid, u5, _u3, kmer in specs
        ]
        r1_recs = [
            (f"@{rid} 1:N:0:1", f"{u3}{'A' * 25}", "I" * 31)
            for rid, _u5, u3, _kmer in specs
        ]
        return r2_recs, r1_recs

    # 1) Paired control PC_CTRL (procap_tap_minus_pe_r2, dual 6+6 UMI):
    #    KMER_A: 2 raw -> 1 dedup; KMER_B: 2 raw -> 1 dedup (kept_reads=4, effective_reads=2).
    ctrl_r2_recs, ctrl_r1_recs = _pair_records(
        [
            ("ca1", "AAAAAA", "CCCCCC", KMER_A),
            ("ca2", "AAAAAA", "CCCCCC", KMER_A),
            ("cb1", "TTTTTT", "GGGGGG", KMER_B),
            ("cb2", "TTTTTT", "GGGGGG", KMER_B),
        ]
    )
    ctrl_r2 = fastq_writer("ctrl_R2.fastq.gz", ctrl_r2_recs)
    ctrl_r1 = fastq_writer("ctrl_R1.fastq.gz", ctrl_r1_recs)

    # 2) Paired signal PC_SIG1 (procap_pe_r2, dual 6+6 UMI, directional):
    #    KMER_A: 4x (AAAAAA,CCCCCC) + 1x child (AAAAAC,CCCCCC) + 1x (TTTTTT,GGGGGG) -> 2 dedup (6 raw)
    #    KMER_B: 3 distinct UMIs -> 3 dedup (3 raw)
    #    kept_reads=9, effective_reads=5 (effective_reads != kept_reads):
    #    - Using effective_reads=5: KMER_A = 400k CPM (<= 500k kept), KMER_B = 600k CPM (> 500k MASKED!).
    #    - Using kept_reads=9 (wrong): KMER_B would be 333k CPM (would NOT be masked!).
    sig1_r2_recs, sig1_r1_recs = _pair_records(
        [
            ("s1a1", "AAAAAA", "CCCCCC", KMER_A),
            ("s1a2", "AAAAAA", "CCCCCC", KMER_A),
            ("s1a3", "AAAAAA", "CCCCCC", KMER_A),
            ("s1a4", "AAAAAA", "CCCCCC", KMER_A),
            ("s1a5", "AAAAAC", "CCCCCC", KMER_A),
            ("s1a6", "TTTTTT", "GGGGGG", KMER_A),
            ("s1b1", "GGGGGG", "AAAAAA", KMER_B),
            ("s1b2", "CCCCCC", "TTTTTT", KMER_B),
            ("s1b3", "ACACAC", "GTGTGT", KMER_B),
        ]
    )
    sig1_r2 = fastq_writer("sig1_R2.fastq.gz", sig1_r2_recs)
    sig1_r1 = fastq_writer("sig1_R1.fastq.gz", sig1_r1_recs)

    # 3) Single-end UMI signal PC_SIG2 (procap_se, 5' 6bp UMI, exact):
    #    KMER_C: 4 raw -> 1 dedup; KMER_D: 1 raw -> 1 dedup; KMER_A: 1 raw -> 1 dedup
    #    kept_reads=6, effective_reads=3 (all k-mers 333.3k CPM <= 500k).
    sig2_fq = fastq_writer(
        "sig2_se.fastq.gz",
        [
            ("@s2c1", f"AAAAAA{KMER_C}{ra3}", "I" * (6 + 20 + len(ra3))),
            ("@s2c2", f"AAAAAA{KMER_C}{ra3}", "I" * (6 + 20 + len(ra3))),
            ("@s2c3", f"AAAAAA{KMER_C}{ra3}", "I" * (6 + 20 + len(ra3))),
            ("@s2c4", f"AAAAAA{KMER_C}{ra3}", "I" * (6 + 20 + len(ra3))),
            ("@s2d1", f"TTTTTT{KMER_D}{ra3}", "I" * (6 + 20 + len(ra3))),
            ("@s2a1", f"GGGGGG{KMER_A}{ra3}", "I" * (6 + 20 + len(ra3))),
        ],
    )

    # 4) Soft-deleted UMI signal PC_DEL (100% KMER_C = 1M CPM if active; must be excluded before & after compact).
    del_fq = fastq_writer(
        "del_se.fastq.gz",
        [
            ("@d1", f"AAAAAA{KMER_C}{ra3}", "I" * (6 + 20 + len(ra3))),
            ("@d2", f"AAAAAA{KMER_C}{ra3}", "I" * (6 + 20 + len(ra3))),
        ],
    )

    db.index_library(
        [ctrl_r2],
        external_id="PC_CTRL",
        assay_type="PRO-cap_TAP-minus",
        flavor="procap_tap_minus_pe_r2",
        mate_fastq_paths=[ctrl_r1],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    db.index_library(
        [sig1_r2],
        external_id="PC_SIG1",
        assay_type="PRO-cap",
        flavor="procap_pe_r2",
        paired_control_id="PC_CTRL",
        mate_fastq_paths=[sig1_r1],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    db.index_library(
        [sig2_fq],
        external_id="PC_SIG2",
        assay_type="PRO-cap",
        flavor="procap_se",
        umi_len=6,
        umi_3p_len=0,
        umi_dedup="exact",
    )
    db.index_library(
        [del_fq],
        external_id="PC_DEL",
        assay_type="PRO-cap",
        flavor="procap_se",
        umi_len=6,
        umi_3p_len=0,
        umi_dedup="directional",
    )

    with Catalog(db_path) as cat:
        cat.soft_delete_library("PC_DEL")
        assert len(cat.get_active_chunks()) == 4
        libs_by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        assert libs_by_ext["PC_CTRL"]["kept_reads"] == 4
        assert libs_by_ext["PC_CTRL"]["effective_reads"] == 2
        assert libs_by_ext["PC_SIG1"]["kept_reads"] == 9
        assert libs_by_ext["PC_SIG1"]["effective_reads"] == 5
        assert libs_by_ext["PC_SIG2"]["kept_reads"] == 6
        assert libs_by_ext["PC_SIG2"]["effective_reads"] == 3

    loci = [
        ("loc_ab", f"{revcomp(KMER_B)}CCCCC{KMER_A}"),
        ("loc_c", KMER_C),
        ("loc_d", KMER_D),
    ]

    # Sanity check: with max_kmer_cpm=700_000 (above 600k), KMER_B is NOT masked.
    q_unmasked = db.query(sequences=loci, include_input=True, max_kmer_cpm=700_000.0)
    assert q_unmasked.var["n_kmers_masked"].to_list() == [0, 0, 0]
    assert q_unmasked.minus_counts.toarray().tolist() == [[3, 0, 0], [0, 0, 0]]
    assert q_unmasked.input_counts.toarray().tolist() == [[2, 0, 0], [0, 0, 0]]

    # With max_kmer_cpm=500_000: KMER_B (600k CPM via effective_reads=5) IS masked; KMER_A/C/D kept.
    filter_kwargs = dict(sequences=loci, include_input=True, max_kmer_cpm=500_000.0)
    q_before = db.query(**filter_kwargs)
    p_before = db.profile(**filter_kwargs)

    assert q_before.obs["external_id"].to_list() == ["PC_SIG1", "PC_SIG2"]
    assert q_before.var["n_kmers_masked"].to_list() == [1, 0, 0]
    assert q_before.plus_counts.toarray().tolist() == [[2, 0, 0], [1, 1, 1]]
    assert q_before.minus_counts.toarray().tolist() == [[0, 0, 0], [0, 0, 0]]
    assert q_before.total_counts.toarray().tolist() == [[2, 0, 0], [1, 1, 1]]
    assert q_before.input_counts.toarray().tolist() == [[1, 0, 0], [0, 0, 0]]

    # Profile also masks KMER_B (pos=19 '-') and retains KMER_A (pos=25 '+'), KMER_C, and KMER_D.
    p_before_df = p_before.to_polars()
    p_before_by_key = {
        (r["locus_id"], r["external_id"], r["pos"]): (
            r["plus_count"],
            r["minus_count"],
            r["input_plus_count"],
            r["input_minus_count"],
        )
        for r in p_before_df.to_dicts()
    }
    assert p_before_by_key == {
        ("loc_ab", "PC_SIG1", 25): (2, 0, 1, 0),
        ("loc_ab", "PC_SIG2", 25): (1, 0, None, None),
        ("loc_c", "PC_SIG2", 0): (1, 0, None, None),
        ("loc_d", "PC_SIG2", 0): (1, 0, None, None),
    }

    comp = compact_db(db_path)
    assert comp["compacted"] is True
    assert len(comp["old_chunk_ids"]) == 4

    q_after = db.query(**filter_kwargs)
    p_after = db.profile(**filter_kwargs)

    assert q_before.to_polars(dense=True).equals(q_after.to_polars(dense=True))
    assert q_before.to_polars(dense=False).equals(q_after.to_polars(dense=False))
    assert q_before.var.equals(q_after.var)
    assert q_before.obs.equals(q_after.obs)
    ad_b, ad_a = q_before.to_anndata(), q_after.to_anndata()
    assert (ad_b.X - ad_a.X).nnz == 0
    for layer_name in ad_b.layers:
        assert (ad_b.layers[layer_name] - ad_a.layers[layer_name]).nnz == 0
    assert p_before_df.equals(p_after.to_polars())


def test_compact_db_rejects_single_chunk_exceeding_max_chunk_libraries(
    tmp_path: Path, fastq_writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[F18] _partition_chunks_for_compaction raises when a single chunk exceeds MAX_CHUNK_LIBRARIES."""
    import nasca.ingest as ingest_mod

    db_path = tmp_path / "db_oversized_chunk"
    db = NascaDB(db_path)
    db.init(k=20)

    fq1 = fastq_writer("o1.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq2 = fastq_writer("o2.fastq.gz", [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq3 = fastq_writer("o3.fastq.gz", [("@r3", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))])

    r1 = index_library(db_path, [fq1], external_id="L1")
    r2 = index_library(db_path, [fq2], external_id="L2")
    r3 = index_library(db_path, [fq3], external_id="L3")

    # Merge L1, L2, L3 into one active chunk with 3 active libraries.
    merged = compact_db(db_path)
    assert merged["compacted"] is True
    big_chunk_id = merged["new_chunk_id"]
    assert big_chunk_id is not None

    monkeypatch.setattr(ingest_mod, "MAX_CHUNK_LIBRARIES", 2)

    # Pure single-chunk DB with 3 active libraries exceeds MAX_CHUNK_LIBRARIES=2 -> ValueError.
    with pytest.raises(
        ValueError,
        match=rf"Chunk {big_chunk_id} contains 3 active libraries, exceeding MAX_CHUNK_LIBRARIES=2",
    ):
        compact_db(db_path)

    # Add a 4th library in its own chunk so multi-chunk partitioning is also exercised.
    fq4 = fastq_writer("o4.fastq.gz", [("@r4", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER)))])
    r4 = index_library(db_path, [fq4], external_id="L4")

    with Catalog(db_path, read_only=True) as cat:
        pre_chunks = cat.get_active_chunks()
        pre_files = sorted((db_path / "chunks").glob("*.nsc"))
        assert len(pre_chunks) == 2

    # Still rejected with 2 active chunks when one chunk exceeds MAX_CHUNK_LIBRARIES=2; DB untouched.
    with pytest.raises(
        ValueError,
        match=rf"Chunk {big_chunk_id} contains 3 active libraries, exceeding MAX_CHUNK_LIBRARIES=2",
    ):
        compact_db(db_path)

    with Catalog(db_path, read_only=True) as cat:
        assert cat.get_active_chunks() == pre_chunks
        assert sorted((db_path / "chunks").glob("*.nsc")) == pre_files

    # Soft-deleting L3 reduces big_chunk's active count to 2 (<= MAX_CHUNK_LIBRARIES=2);
    # total active libraries is 3 (> 2), so compaction partitions and strips L3 cleanly.
    with Catalog(db_path) as cat:
        cat.soft_delete_library("L3")

    comp_after_del = compact_db(db_path)
    assert comp_after_del["compacted"] is True
    assert comp_after_del["old_chunk_ids"] == [big_chunk_id]
    with Catalog(db_path, read_only=True) as cat:
        active_chunks = cat.get_active_chunks()
        assert len(active_chunks) == 2
        assert sorted(c["library_ids"] for c in active_chunks) == sorted(
            [[r1["library_id"], r2["library_id"]], [r4["library_id"]]]
        )
        for ch in active_chunks:
            verified = core.verify_chunk(str(cat.chunks_dir / ch["filename"]))
            assert verified["library_ids"] == ch["library_ids"]
            assert r3["library_id"] not in verified["library_ids"]


@pytest.mark.parametrize(
    "fail_stage",
    ["compact_chunks", "verify_chunk", "swap_compacted_chunks"],
)
def test_compact_db_multibatch_batch2_failure_cleans_up_and_preserves_batch1(
    tmp_path: Path,
    fastq_writer,
    monkeypatch: pytest.MonkeyPatch,
    fail_stage: str,
) -> None:
    """[F18] Batch-2 failure cleans up partial batch-2 .nsc while keeping batch-1 commit & queries intact."""
    import nasca.ingest as ingest_mod

    db_path = tmp_path / f"db_b2_fail_{fail_stage}"
    db = NascaDB(db_path)
    db.init(k=20)

    kmers = [KMER_A, KMER_B, KMER_C, KMER_D]
    indexed = []
    for i, kmer in enumerate(kmers, start=1):
        fq = fastq_writer(
            f"mb_{fail_stage}_lib{i}.fastq.gz",
            [(f"@r{i}", kmer + ADAPTER, "I" * (20 + len(ADAPTER)))],
        )
        indexed.append(index_library(db_path, [fq], external_id=f"L{i}"))

    loci = [("a", KMER_A), ("b", KMER_B), ("c", KMER_C), ("d", KMER_D)]
    q_before = db.query(sequences=loci)

    c1_id, c2_id, c3_id, c4_id = [r["chunk_id"] for r in indexed]
    c1_path = db_path / "chunks" / indexed[0]["chunk_filename"]
    c2_path = db_path / "chunks" / indexed[1]["chunk_filename"]
    c3_path = db_path / "chunks" / indexed[2]["chunk_filename"]
    c4_path = db_path / "chunks" / indexed[3]["chunk_filename"]

    monkeypatch.setattr(ingest_mod, "MAX_CHUNK_LIBRARIES", 2)

    orig_compact_chunks = ingest_mod.compact_chunks
    orig_verify_chunk = ingest_mod.verify_chunk
    orig_swap = Catalog.swap_compacted_chunks
    calls = 0

    if fail_stage == "compact_chunks":
        def _fail_compact_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                Path(args[1]).write_bytes(b"partial-batch2-chunk")
                raise RuntimeError("simulated batch 2 compact_chunks failure")
            return orig_compact_chunks(*args, **kwargs)

        monkeypatch.setattr(ingest_mod, "compact_chunks", _fail_compact_second)
    elif fail_stage == "verify_chunk":
        def _fail_verify_second(path: str):
            nonlocal calls
            calls += 1
            if calls == 2:
                assert Path(path).is_file()
                raise RuntimeError("simulated batch 2 verify_chunk failure")
            return orig_verify_chunk(path)

        monkeypatch.setattr(ingest_mod, "verify_chunk", _fail_verify_second)
    else:
        def _fail_swap_second(self, old_chunk_ids, new_chunk_filename, new_chunk_meta):
            nonlocal calls
            calls += 1
            if calls == 2:
                assert (self.chunks_dir / new_chunk_filename).is_file()
                raise RuntimeError("simulated batch 2 swap_compacted_chunks failure")
            return orig_swap(self, old_chunk_ids, new_chunk_filename, new_chunk_meta)

        monkeypatch.setattr(Catalog, "swap_compacted_chunks", _fail_swap_second)

    with pytest.raises(RuntimeError, match=f"simulated batch 2 {fail_stage} failure"):
        compact_db(db_path)

    assert calls == 2
    # Batch 1 committed and unlinked its superseded files; batch 2 inputs stay on disk.
    assert not c1_path.exists()
    assert not c2_path.exists()
    assert c3_path.is_file()
    assert c4_path.is_file()

    with Catalog(db_path, read_only=True) as cat:
        active_chunks = cat.get_active_chunks()
        assert len(active_chunks) == 3
        active_files = sorted(cat.chunks_dir / c["filename"] for c in active_chunks)
        # Zero orphaned batch-2 .nsc files left on disk.
        assert sorted((db_path / "chunks").glob("*.nsc")) == active_files
        assert sorted(c["library_ids"] for c in active_chunks) == sorted(
            [
                [indexed[0]["library_id"], indexed[1]["library_id"]],
                [indexed[2]["library_id"]],
                [indexed[3]["library_id"]],
            ]
        )
        batch1_chunk = next(
            c
            for c in active_chunks
            if c["library_ids"] == [indexed[0]["library_id"], indexed[1]["library_id"]]
        )
        assert c1_id not in {c["chunk_id"] for c in active_chunks}
        assert c2_id not in {c["chunk_id"] for c in active_chunks}
        assert {c3_id, c4_id}.issubset({c["chunk_id"] for c in active_chunks})
        for ch in active_chunks:
            verified = core.verify_chunk(str(cat.chunks_dir / ch["filename"]))
            assert verified["library_ids"] == ch["library_ids"]

    # Queries stay invariant immediately after partial batch-2 failure.
    q_mid = db.query(sequences=loci)
    assert q_before.to_polars(dense=True).equals(q_mid.to_polars(dense=True))

    # Restore hook and retry compaction: completes batch 2 cleanly without touching batch 1's chunk.
    monkeypatch.setattr(ingest_mod, "compact_chunks", orig_compact_chunks)
    monkeypatch.setattr(ingest_mod, "verify_chunk", orig_verify_chunk)
    monkeypatch.setattr(Catalog, "swap_compacted_chunks", orig_swap)

    res_retry = compact_db(db_path)
    assert res_retry["compacted"] is True
    assert res_retry["old_chunk_ids"] == [c3_id, c4_id]
    assert len(res_retry["new_chunk_ids"]) == 1
    assert not c3_path.exists()
    assert not c4_path.exists()

    with Catalog(db_path, read_only=True) as cat:
        final_chunks = cat.get_active_chunks()
        assert len(final_chunks) == 2
        assert batch1_chunk["chunk_id"] in {c["chunk_id"] for c in final_chunks}
        final_files = sorted(cat.chunks_dir / c["filename"] for c in final_chunks)
        assert sorted((db_path / "chunks").glob("*.nsc")) == final_files
        assert sorted(c["library_ids"] for c in final_chunks) == sorted(
            [
                [indexed[0]["library_id"], indexed[1]["library_id"]],
                [indexed[2]["library_id"], indexed[3]["library_id"]],
            ]
        )
        for ch in final_chunks:
            verified = core.verify_chunk(str(cat.chunks_dir / ch["filename"]))
            assert verified["library_ids"] == ch["library_ids"]

    q_after = db.query(sequences=loci)
    assert q_before.to_polars(dense=True).equals(q_after.to_polars(dense=True))


