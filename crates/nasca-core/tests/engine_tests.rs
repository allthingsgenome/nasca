use std::collections::HashSet;
use std::sync::{Arc, Barrier};
use std::thread;

use nasca_core::chunk::write_chunk;
use nasca_core::compact::compact_chunks;
use nasca_core::engine::{ChunkSpec, QueryEngine, QueryLane};
use nasca_core::kmer::{encode_kmer, revcomp_kmer};
use nasca_core::query::{
    query_aggregate, query_profile, ActiveLibrary, QueryLocus, QueryOptions,
};
use tempfile::tempdir;

fn make_raw_locus(seq: &[u8], k: u8) -> QueryLocus {
    let k_usize = k as usize;
    let len = seq.len();
    QueryLocus {
        sequence: seq.to_vec(),
        plus_start: 0,
        plus_end: len.saturating_sub(k_usize) + 1,
        minus_start: k_usize - 1,
        minus_end: len,
        plus_masked: None,
        minus_masked: None,
        query_plus: true,
        query_minus: true,
    }
}

#[test]
fn engine_matches_path_queries_across_lanes_and_reloads_incrementally() {
    let dir = tempdir().unwrap();
    let k: u8 = 20;
    let seq = b"ACGTTCGAGCATCGATCGTAGCTAGCTA";
    let plus_k0 = encode_kmer(&seq[0..20], k).unwrap();
    let minus_k0 = revcomp_kmer(encode_kmer(&seq[1..21], k).unwrap(), k);

    let c1 = dir.path().join("chunk_000001.nsc");
    let m1 = write_chunk(&c1, k, &[(1, vec![(plus_k0, 12), (minus_k0, 4)])]).unwrap();

    let c2 = dir.path().join("chunk_000002.nsc");
    let m2 = write_chunk(&c2, k, &[(2, vec![(plus_k0, 7)])]).unwrap();

    let engine = QueryEngine::new(k, 2, 2, 8).unwrap();
    assert_eq!(engine.chunk_count(), 0);
    assert_eq!(engine.generation(), 0);

    // Load chunk 1 first.
    let s1 = engine
        .reload_chunks(&[ChunkSpec {
            path: c1.clone(),
            file_bytes: m1.file_bytes,
            checksum_xxh64: m1.checksum_xxh64,
        }])
        .unwrap();
    assert_eq!(s1.chunks_loaded, 1);
    assert_eq!(s1.chunks_opened, 1);
    assert_eq!(s1.chunks_reused, 0);
    assert_eq!(s1.chunks_removed, 0);
    assert_eq!(s1.generation, 1);

    // Reload adding chunk 2 -> chunk 1 reused, chunk 2 opened.
    let s2 = engine
        .reload_chunks(&[
            ChunkSpec {
                path: c1.clone(),
                file_bytes: m1.file_bytes,
                checksum_xxh64: m1.checksum_xxh64,
            },
            ChunkSpec {
                path: c2.clone(),
                file_bytes: m2.file_bytes,
                checksum_xxh64: m2.checksum_xxh64,
            },
        ])
        .unwrap();
    assert_eq!(s2.chunks_loaded, 2);
    assert_eq!(s2.chunks_reused, 1);
    assert_eq!(s2.chunks_opened, 1);
    assert_eq!(s2.chunks_removed, 0);
    assert_eq!(s2.generation, 2);

    let loci = vec![make_raw_locus(seq, k)];
    let libs = vec![
        ActiveLibrary {
            library_id: 1,
            effective_reads: 1_000,
            is_signal: true,
        },
        ActiveLibrary {
            library_id: 2,
            effective_reads: 2_000,
            is_signal: true,
        },
    ];
    let opts = QueryOptions {
        k,
        ..QueryOptions::default()
    };

    let expected_agg = query_aggregate(&[c1.clone(), c2.clone()], &loci, &libs, &opts).unwrap();
    let expected_prof = query_profile(&[c1.clone(), c2.clone()], &loci, &libs, &opts).unwrap();

    for lane in [QueryLane::Interactive, QueryLane::Batch] {
        let got_agg = engine.query_aggregate(&loci, &libs, &opts, lane).unwrap();
        let got_prof = engine.query_profile(&loci, &libs, &opts, lane).unwrap();
        assert_eq!(got_agg, expected_agg);
        assert_eq!(got_prof, expected_prof);
    }

    // Compact c1 + c2 into c3, remove old files from disk, and reload.
    let c3 = dir.path().join("chunk_000003.nsc");
    let active: HashSet<u32> = [1, 2].into_iter().collect();
    let m3 = compact_chunks(&[c1.clone(), c2.clone()], &c3, &active, k).unwrap();
    std::fs::remove_file(&c1).unwrap();
    std::fs::remove_file(&c2).unwrap();

    // Queries still succeed on the previous Arc<ChunkSnapshot> even after files are unlinked.
    let still_ok = engine
        .query_aggregate(&loci, &libs, &opts, QueryLane::Interactive)
        .unwrap();
    assert_eq!(still_ok, expected_agg);

    // Reload swaps to c3 and drops unlinked c1/c2 readers.
    let s3 = engine
        .reload_chunks(&[ChunkSpec {
            path: c3.clone(),
            file_bytes: m3.file_bytes,
            checksum_xxh64: m3.checksum_xxh64,
        }])
        .unwrap();
    assert_eq!(s3.chunks_loaded, 1);
    assert_eq!(s3.chunks_reused, 0);
    assert_eq!(s3.chunks_opened, 1);
    assert_eq!(s3.chunks_removed, 2);
    assert_eq!(s3.generation, 3);

    let after_compact = engine
        .query_aggregate(&loci, &libs, &opts, QueryLane::Batch)
        .unwrap();
    assert_eq!(after_compact, expected_agg);
}

#[test]
fn engine_reload_rejects_invalid_snapshot_without_corrupting_active_state() {
    let dir = tempdir().unwrap();
    let k: u8 = 20;
    let seq = b"ACGTTCGAGCATCGATCGTAGCTAGCTA";
    let k0 = encode_kmer(&seq[0..20], k).unwrap();

    let c1 = dir.path().join("chunk_1.nsc");
    let m1 = write_chunk(&c1, k, &[(1, vec![(k0, 5)])]).unwrap();

    let dup = dir.path().join("chunk_dup.nsc");
    let md = write_chunk(&dup, k, &[(1, vec![(k0, 9)])]).unwrap();

    let engine = QueryEngine::new(k, 2, 2, 8).unwrap();
    engine
        .reload_chunks(&[ChunkSpec {
            path: c1.clone(),
            file_bytes: m1.file_bytes,
            checksum_xxh64: m1.checksum_xxh64,
        }])
        .unwrap();

    // Attempt to load two chunks with overlapping library_id=1 must fail and preserve gen=1.
    let err = engine.reload_chunks(&[
        ChunkSpec {
            path: c1.clone(),
            file_bytes: m1.file_bytes,
            checksum_xxh64: m1.checksum_xxh64,
        },
        ChunkSpec {
            path: dup,
            file_bytes: md.file_bytes,
            checksum_xxh64: md.checksum_xxh64,
        },
    ]);
    assert!(err.is_err());
    assert_eq!(engine.chunk_count(), 1);
    assert_eq!(engine.generation(), 1);
}

#[test]
fn engine_supports_concurrent_queries_during_hot_reload() {
    let dir = tempdir().unwrap();
    let k: u8 = 20;
    let seq = b"ACGTTCGAGCATCGATCGTAGCTAGCTA";
    let k0 = encode_kmer(&seq[0..20], k).unwrap();

    let c1 = dir.path().join("chunk_1.nsc");
    let m1 = write_chunk(&c1, k, &[(1, vec![(k0, 10)])]).unwrap();
    let c2 = dir.path().join("chunk_2.nsc");
    let active: HashSet<u32> = [1].into_iter().collect();
    let m2 = compact_chunks(std::slice::from_ref(&c1), &c2, &active, k).unwrap();

    let engine = Arc::new(QueryEngine::new(k, 2, 2, 8).unwrap());
    engine
        .reload_chunks(&[ChunkSpec {
            path: c1,
            file_bytes: m1.file_bytes,
            checksum_xxh64: m1.checksum_xxh64,
        }])
        .unwrap();

    let barrier = Arc::new(Barrier::new(5));
    let mut handles = Vec::new();
    for i in 0..4 {
        let eng = Arc::clone(&engine);
        let bar = Arc::clone(&barrier);
        let lane = if i % 2 == 0 {
            QueryLane::Interactive
        } else {
            QueryLane::Batch
        };
        handles.push(thread::spawn(move || {
            let loci = vec![make_raw_locus(seq, k)];
            let libs = vec![ActiveLibrary {
                library_id: 1,
                effective_reads: 1_000,
                is_signal: true,
            }];
            let opts = QueryOptions {
                k,
                ..QueryOptions::default()
            };
            bar.wait();
            for _ in 0..10 {
                let out = eng.query_aggregate(&loci, &libs, &opts, lane).unwrap();
                assert_eq!(out.total.vals, vec![10]);
            }
        }));
    }

    let eng = Arc::clone(&engine);
    let bar = Arc::clone(&barrier);
    handles.push(thread::spawn(move || {
        bar.wait();
        eng.reload_chunks(&[ChunkSpec {
            path: c2,
            file_bytes: m2.file_bytes,
            checksum_xxh64: m2.checksum_xxh64,
        }])
        .unwrap();
    }));

    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(engine.generation(), 2);
}
