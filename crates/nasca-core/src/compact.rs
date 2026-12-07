use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use crate::chunk::{open_and_validate_chunks, ChunkCursor, ChunkMeta, ChunkStreamWriter};
use crate::kmer::validate_k;
use crate::{NascaError, Result};

const COMPACT_CURSOR_CACHE_BLOCKS: usize = 8;

struct ChunkMergeState<'a> {
    cursor: ChunkCursor<'a>,
    n_kmers: u64,
    ptr: u64,
    local_to_out: Vec<Option<u16>>,
}

/// Compact multiple `.nsc` chunks into a single sorted `.nsc` chunk using a bounded-memory
/// k-way streaming cursor merge.
pub fn compact_chunks(
    input_paths: &[PathBuf],
    output_path: &Path,
    active_library_ids: &HashSet<u32>,
    k: u8,
) -> Result<ChunkMeta> {
    validate_k(k)?;

    let readers = open_and_validate_chunks(input_paths, k, true)?;

    let mut output_library_ids = Vec::new();
    for reader in &readers {
        for &lib_id in reader.library_ids() {
            if active_library_ids.contains(&lib_id) {
                output_library_ids.push(lib_id);
            }
        }
    }

    output_library_ids.sort_unstable();
    if output_library_ids.len() > u16::MAX as usize {
        return Err(NascaError::InvalidInput(format!(
            "too many merged active libraries: {} (max {})",
            output_library_ids.len(),
            u16::MAX
        )));
    }
    let lib_to_local: HashMap<u32, u16> = output_library_ids
        .iter()
        .enumerate()
        .map(|(idx, &lib_id)| (lib_id, idx as u16))
        .collect();

    let mut writer = ChunkStreamWriter::new(output_path, k, &output_library_ids)?;

    {
        let mut states: Vec<ChunkMergeState<'_>> = Vec::with_capacity(readers.len());
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::with_capacity(readers.len());

        for r in &readers {
            if r.header().n_kmers == 0 {
                continue;
            }
            let local_to_out: Vec<Option<u16>> = r
                .library_ids()
                .iter()
                .map(|id| lib_to_local.get(id).copied())
                .collect();
            if !local_to_out.iter().any(Option::is_some) {
                continue;
            }
            let mut cursor = r.cursor(COMPACT_CURSOR_CACHE_BLOCKS)?;
            let first_kmer = cursor.kmer_at(0)?;
            let st_idx = states.len();
            states.push(ChunkMergeState {
                cursor,
                n_kmers: r.header().n_kmers,
                ptr: 0,
                local_to_out,
            });
            heap.push(Reverse((first_kmer, st_idx)));
        }

        let mut kmer_postings: Vec<(u16, u32)> =
            Vec::with_capacity(output_library_ids.len().min(64));

        while let Some(&Reverse((kmer, _))) = heap.peek() {
            kmer_postings.clear();
            while let Some(&Reverse((top_kmer, st_idx))) = heap.peek() {
                if top_kmer != kmer {
                    break;
                }
                heap.pop();
                let st = &mut states[st_idx];
                st.cursor.append_mapped_postings_at(
                    st.ptr,
                    &st.local_to_out,
                    &mut kmer_postings,
                )?;
                st.ptr += 1;
                if st.ptr < st.n_kmers {
                    let next_kmer = st.cursor.kmer_at(st.ptr)?;
                    heap.push(Reverse((next_kmer, st_idx)));
                }
            }

            if !kmer_postings.is_empty() {
                if kmer_postings.len() > 1 {
                    kmer_postings.sort_unstable_by_key(|&(local_lib_idx, _)| local_lib_idx);
                }
                writer.push_kmer(kmer, &kmer_postings)?;
            }
        }
    }

    drop(readers);
    writer.finish()
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet};
    use std::path::PathBuf;

    use tempfile::tempdir;

    use super::*;
    use crate::chunk::{write_chunk, ChunkReader};
    use crate::NascaError;

    #[test]
    fn merge_four_overlapping_chunks_filtering_inactive_libraries() {
        let dir = tempdir().unwrap();

        type ChunkLibraries = Vec<(u32, Vec<(u64, u32)>)>;

        // 8 libraries distributed across 4 chunks with unsorted global library IDs.
        // Libraries 20 and 70 will be marked inactive.
        let active_library_ids: HashSet<u32> = [10, 30, 40, 50, 60, 80].into_iter().collect();

        let mut chunk_libs: Vec<ChunkLibraries> = vec![
            vec![(80, Vec::new()), (10, Vec::new())],
            vec![(50, Vec::new()), (20, Vec::new())], // 20 inactive
            vec![(70, Vec::new()), (30, Vec::new())], // 70 inactive
            vec![(60, Vec::new()), (40, Vec::new())],
        ];

        let mut oracle_active: BTreeMap<u64, Vec<(u32, u32)>> = BTreeMap::new();
        let mut inactive_only_kmers: Vec<u64> = Vec::new();
        let mut all_kmers: Vec<u64> = Vec::new();

        // Generate 4,800 unique k-mers spanning multiple B=512, B_p=4096, and P=1024 blocks.
        for i in 0u64..4_800 {
            let kmer = 10_000 + i * 11;
            all_kmers.push(kmer);

            // Every 6th k-mer appears ONLY in inactive libraries (20 and/or 70) -> must be stripped.
            if i % 6 == 0 {
                if i % 12 == 0 {
                    chunk_libs[1][1].1.push((kmer, (i as u32 % 50) + 1)); // lib 20
                }
                if i % 18 == 0 || i % 12 != 0 {
                    chunk_libs[2][0].1.push((kmer, (i as u32 % 70) + 2)); // lib 70
                }
                inactive_only_kmers.push(kmer);
                continue;
            }

            let mut expected_postings: Vec<(u32, u32)> = Vec::new();

            // Active library postings distributed across all 4 chunks.
            if i % 2 == 0 {
                let c = (i as u32 % 100) + 1;
                chunk_libs[0][1].1.push((kmer, c)); // lib 10
                expected_postings.push((10, c));
            }
            if i % 3 == 0 {
                let c = (i as u32 % 200) + 2;
                chunk_libs[2][1].1.push((kmer, c)); // lib 30
                expected_postings.push((30, c));
            }
            if i % 4 == 1 {
                let c = (i as u32 % 300) + 3;
                chunk_libs[3][1].1.push((kmer, c)); // lib 40
                expected_postings.push((40, c));
            }
            if i % 5 == 0 {
                let c = (i as u32 % 400) + 4;
                chunk_libs[1][0].1.push((kmer, c)); // lib 50
                expected_postings.push((50, c));
            }
            if i % 7 == 0 {
                let c = (i as u32 % 500) + 5;
                chunk_libs[3][0].1.push((kmer, c)); // lib 60
                expected_postings.push((60, c));
            }
            if i % 2 == 1 {
                let c = (i as u32 % 600) + 6;
                chunk_libs[0][0].1.push((kmer, c)); // lib 80
                expected_postings.push((80, c));
            }

            // Also sprinkle inactive library postings onto shared k-mers.
            if i % 3 == 1 {
                chunk_libs[1][1].1.push((kmer, 999)); // lib 20 (inactive)
            }
            if i % 5 == 2 {
                chunk_libs[2][0].1.push((kmer, 888)); // lib 70 (inactive)
            }

            if !expected_postings.is_empty() {
                expected_postings.sort_unstable_by_key(|&(lib_id, _)| lib_id);
                oracle_active.insert(kmer, expected_postings);
            } else {
                // Ensure every non-inactive-only kmer has at least one active library.
                chunk_libs[0][1].1.push((kmer, 42));
                oracle_active.insert(kmer, vec![(10, 42)]);
            }
        }

        assert!(oracle_active.len() >= 4_000);
        assert!(!inactive_only_kmers.is_empty());

        let mut input_paths: Vec<PathBuf> = Vec::with_capacity(4);
        for (idx, libs) in chunk_libs.iter().enumerate() {
            let p = dir.path().join(format!("chunk_{idx}.nsc"));
            write_chunk(&p, 20, libs).unwrap();
            input_paths.push(p);
        }

        // Compute pre-compaction union directly from input ChunkReaders as independent oracle check.
        let mut pre_union: BTreeMap<u64, Vec<(u32, u32)>> = BTreeMap::new();
        for p in &input_paths {
            let r = ChunkReader::open(p).unwrap();
            let active_local: Vec<bool> = r
                .library_ids()
                .iter()
                .map(|id| active_library_ids.contains(id))
                .collect();
            let mut c = r.cursor(8).unwrap();
            for (q_idx, postings) in c.lookup_sorted_batch(&all_kmers, &active_local).unwrap() {
                pre_union
                    .entry(all_kmers[q_idx])
                    .or_default()
                    .extend(postings);
            }
        }
        for postings in pre_union.values_mut() {
            postings.sort_unstable_by_key(|&(lib_id, _)| lib_id);
        }
        assert_eq!(pre_union, oracle_active);

        let out_path = dir.path().join("compacted.nsc");
        let meta = compact_chunks(&input_paths, &out_path, &active_library_ids, 20).unwrap();

        assert_eq!(meta.header.k, 20);
        assert_eq!(meta.library_ids, vec![10, 30, 40, 50, 60, 80]);
        assert_eq!(meta.header.n_libraries, 6);
        assert_eq!(meta.header.n_kmers, oracle_active.len() as u64);

        let reader = ChunkReader::open(&out_path).unwrap();
        reader.verify_checksum().unwrap();
        assert_eq!(reader.header(), &meta.header);
        assert_eq!(reader.library_ids(), &[10, 30, 40, 50, 60, 80]);

        let mut cursor = reader.cursor(8).unwrap();
        for (idx, (&expected_kmer, expected_postings)) in oracle_active.iter().enumerate() {
            assert_eq!(cursor.kmer_at(idx as u64).unwrap(), expected_kmer);
            assert_eq!(cursor.postings_at(idx as u64).unwrap(), *expected_postings);
        }

        // Batch lookup over all original k-mers must return exact pre-compaction active union,
        // with all inactive-only k-mers completely stripped.
        let all_active = vec![true; 6];
        let hits = cursor.lookup_sorted_batch(&all_kmers, &all_active).unwrap();
        let expected_hits: Vec<(usize, Vec<(u32, u32)>)> = all_kmers
            .iter()
            .enumerate()
            .filter_map(|(i, kmer)| oracle_active.get(kmer).map(|p| (i, p.clone())))
            .collect();
        assert_eq!(hits, expected_hits);
    }

    #[test]
    fn duplicate_library_id_across_chunks_fails_with_invalid_input() {
        let dir = tempdir().unwrap();

        let p1 = dir.path().join("c1.nsc");
        let p2 = dir.path().join("c2.nsc");
        write_chunk(&p1, 20, &[(1, vec![(100, 1)]), (2, vec![(200, 1)])]).unwrap();
        write_chunk(&p2, 20, &[(2, vec![(300, 1)]), (3, vec![(400, 1)])]).unwrap();

        // Duplicate active library_id = 2.
        let active: HashSet<u32> = [1, 2, 3].into_iter().collect();
        let out = dir.path().join("out_active_dup.nsc");
        let err = compact_chunks(&[p1.clone(), p2.clone()], &out, &active, 20).unwrap_err();
        assert!(matches!(err, NascaError::InvalidInput(_)), "got {err:?}");

        // Duplicate inactive library_id = 2 must still fail with InvalidInput.
        let active_without_dup: HashSet<u32> = [1, 3].into_iter().collect();
        let out2 = dir.path().join("out_inactive_dup.nsc");
        let err2 = compact_chunks(&[p1, p2], &out2, &active_without_dup, 20).unwrap_err();
        assert!(matches!(err2, NascaError::InvalidInput(_)), "got {err2:?}");
    }

    #[test]
    fn mismatched_k_fails_with_invalid_k() {
        let dir = tempdir().unwrap();

        let p1 = dir.path().join("k20.nsc");
        let p2 = dir.path().join("k21.nsc");
        write_chunk(&p1, 20, &[(1, vec![(100, 1)])]).unwrap();
        write_chunk(&p2, 21, &[(2, vec![(200, 1)])]).unwrap();

        let active: HashSet<u32> = [1, 2].into_iter().collect();
        let out = dir.path().join("out.nsc");
        let err = compact_chunks(&[p1.clone(), p2], &out, &active, 20).unwrap_err();
        assert!(matches!(err, NascaError::InvalidK(_)), "got {err:?}");

        // Also invalid target k fails with InvalidK.
        let err_bad_k = compact_chunks(&[p1], &out, &active, 15).unwrap_err();
        assert!(
            matches!(err_bad_k, NascaError::InvalidK(_)),
            "got {err_bad_k:?}"
        );
    }

    #[test]
    fn all_libraries_inactive_and_empty_chunks_produce_valid_empty_chunk() {
        let dir = tempdir().unwrap();

        let p1 = dir.path().join("c1.nsc");
        let p2 = dir.path().join("c2.nsc");
        write_chunk(&p1, 20, &[(1, vec![(100, 2), (200, 3)])]).unwrap();
        write_chunk(&p2, 20, &[(2, vec![(150, 4)])]).unwrap();

        // 1. All libraries inactive.
        let out_inactive = dir.path().join("empty_inactive.nsc");
        let empty_active: HashSet<u32> = HashSet::new();
        let meta =
            compact_chunks(&[p1.clone(), p2.clone()], &out_inactive, &empty_active, 20).unwrap();
        assert_eq!(meta.header.k, 20);
        assert_eq!(meta.header.n_kmers, 0);
        assert_eq!(meta.header.n_postings, 0);
        assert_eq!(meta.header.n_libraries, 0);
        assert!(meta.library_ids.is_empty());

        let reader = ChunkReader::open(&out_inactive).unwrap();
        reader.verify_checksum().unwrap();
        assert!(reader
            .cursor(4)
            .unwrap()
            .lookup_sorted_batch(&[100], &[])
            .unwrap()
            .is_empty());

        // 2. Empty input_paths.
        let out_no_inputs = dir.path().join("empty_inputs.nsc");
        let meta_empty =
            compact_chunks(&[], &out_no_inputs, &[1, 2].into_iter().collect(), 20).unwrap();
        assert_eq!(meta_empty.header.n_kmers, 0);
        assert_eq!(meta_empty.header.n_libraries, 0);
        ChunkReader::open(&out_no_inputs)
            .unwrap()
            .verify_checksum()
            .unwrap();

        // 3. Input chunk with n_kmers == 0 combined with non-empty chunk (and standalone empty chunk).
        let p_empty = dir.path().join("zero_kmers.nsc");
        write_chunk(&p_empty, 20, &[(3, Vec::new())]).unwrap();

        let out_mixed = dir.path().join("mixed_with_empty.nsc");
        let active: HashSet<u32> = [1, 3].into_iter().collect();
        let meta_mixed = compact_chunks(&[p_empty.clone(), p1], &out_mixed, &active, 20).unwrap();
        assert_eq!(meta_mixed.library_ids, vec![1, 3]);
        assert_eq!(meta_mixed.header.n_kmers, 2);
        let r_mixed = ChunkReader::open(&out_mixed).unwrap();
        r_mixed.verify_checksum().unwrap();
        assert_eq!(
            r_mixed
                .cursor(4)
                .unwrap()
                .lookup_sorted_batch(&[100, 200], &[true, true])
                .unwrap(),
            vec![(0, vec![(1, 2)]), (1, vec![(1, 3)])]
        );

        let out_only_empty = dir.path().join("only_empty_chunk.nsc");
        let meta_oe = compact_chunks(&[p_empty], &out_only_empty, &active, 20).unwrap();
        assert_eq!(meta_oe.header.n_kmers, 0);
        assert_eq!(meta_oe.library_ids, vec![3]);
        ChunkReader::open(&out_only_empty)
            .unwrap()
            .verify_checksum()
            .unwrap();
    }

    #[test]
    fn merged_active_libraries_exceeding_u16_max_fails_with_invalid_input() {
        let dir = tempdir().unwrap();

        let libs_a: Vec<(u32, Vec<(u64, u32)>)> =
            (0u32..40_000).map(|id| (id, Vec::new())).collect();
        let libs_b: Vec<(u32, Vec<(u64, u32)>)> =
            (40_000u32..80_000).map(|id| (id, Vec::new())).collect();

        let p1 = dir.path().join("libs_a.nsc");
        let p2 = dir.path().join("libs_b.nsc");
        write_chunk(&p1, 20, &libs_a).unwrap();
        write_chunk(&p2, 20, &libs_b).unwrap();

        let active: HashSet<u32> = (0u32..80_000).collect();
        let out = dir.path().join("too_many_libs.nsc");
        let err = compact_chunks(&[p1, p2], &out, &active, 20).unwrap_err();
        assert!(matches!(err, NascaError::InvalidInput(_)), "got {err:?}");
    }

    #[test]
    fn corrupted_input_chunk_triggers_checksum_mismatch() {
        let dir = tempdir().unwrap();
        let p = dir.path().join("corrupt.nsc");
        write_chunk(&p, 20, &[(1, vec![(100, 3), (200, 5)])]).unwrap();

        let mut bytes = std::fs::read(&p).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        std::fs::write(&p, &bytes).unwrap();

        let active: HashSet<u32> = [1].into_iter().collect();
        let out = dir.path().join("out.nsc");
        let err = compact_chunks(&[p], &out, &active, 20).unwrap_err();
        assert!(
            matches!(err, NascaError::ChecksumMismatch { .. }),
            "expected ChecksumMismatch, got {err:?}"
        );
    }

    #[test]
    fn non_empty_all_inactive_chunk_alongside_active_chunk_is_skipped() {
        let dir = tempdir().unwrap();
        let p_inactive = dir.path().join("all_inactive.nsc");
        let p_active = dir.path().join("active.nsc");

        write_chunk(
            &p_inactive,
            20,
            &[
                (90, vec![(50, 10), (100, 20), (300, 30)]),
                (91, vec![(100, 5)]),
            ],
        )
        .unwrap();
        write_chunk(&p_active, 20, &[(10, vec![(100, 7), (200, 9)])]).unwrap();

        let active: HashSet<u32> = [10].into_iter().collect();
        let out = dir.path().join("compacted.nsc");
        let meta = compact_chunks(&[p_inactive, p_active], &out, &active, 20).unwrap();
        assert_eq!(meta.library_ids, vec![10]);
        assert_eq!(meta.header.n_kmers, 2);
        assert_eq!(meta.header.n_postings, 2);

        let reader = ChunkReader::open(&out).unwrap();
        reader.verify_checksum().unwrap();
        let mut cursor = reader.cursor(4).unwrap();
        assert_eq!(
            cursor
                .lookup_sorted_batch(&[50, 100, 200, 300], &[true])
                .unwrap(),
            vec![(1, vec![(10, 7)]), (2, vec![(10, 9)])]
        );
    }

    #[test]
    fn post_writer_error_cleans_up_temp_file_and_preserves_existing_output() {
        let dir = tempdir().unwrap();

        // Build a valid chunk with 600 k-mers so I spans 2 blocks (B=512).
        let input_path = dir.path().join("corrupt_i_block1.nsc");
        let entries: Vec<(u64, u32)> = (0u64..600).map(|i| (1_000 + i * 3, 1)).collect();
        write_chunk(&input_path, 20, &[(1, entries)]).unwrap();

        // Corrupt the compressed payload of I block 1 and recompute the trailing xxHash64 checksum
        // so open_and_validate_chunks(..., true) succeeds and the failure triggers mid-merge
        // after ChunkStreamWriter::new has created and written to the sibling `.nsc.tmp` file.
        let mut bytes = std::fs::read(&input_path).unwrap();
        let footer_off = u64::from_le_bytes(bytes[48..56].try_into().unwrap()) as usize;
        let i_count = u64::from_le_bytes(bytes[footer_off + 8..footer_off + 16].try_into().unwrap());
        assert_eq!(i_count, 2);
        let i_block1_span_off = footer_off + 8 + 8 + 16;
        let i_block1_data_off = u64::from_le_bytes(
            bytes[i_block1_span_off..i_block1_span_off + 8]
                .try_into()
                .unwrap(),
        ) as usize;
        bytes[i_block1_data_off] ^= 0xFF;
        let payload_end = bytes.len() - 8;
        let checksum = xxhash_rust::xxh64::xxh64(&bytes[..payload_end], 0);
        bytes[payload_end..].copy_from_slice(&checksum.to_le_bytes());
        std::fs::write(&input_path, &bytes).unwrap();

        // Confirm header + checksum validation pass before compact_chunks runs.
        let precheck = ChunkReader::open(&input_path).unwrap();
        precheck.verify_checksum().unwrap();
        drop(precheck);

        // Pre-populate an existing output file that must remain untouched on error.
        let out_path = dir.path().join("existing_output.nsc");
        write_chunk(&out_path, 20, &[(99, vec![(777, 42)])]).unwrap();
        let existing_bytes = std::fs::read(&out_path).unwrap();

        let active: HashSet<u32> = [1].into_iter().collect();
        let err = compact_chunks(&[input_path], &out_path, &active, 20).unwrap_err();
        assert!(matches!(err, NascaError::Format(_)), "got {err:?}");

        // Existing output file must be preserved byte-for-byte.
        assert_eq!(std::fs::read(&out_path).unwrap(), existing_bytes);

        // TempFileGuard must have removed any sibling `.nsc.tmp` file.
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "expected no leftover temp files, found: {leftovers:?}"
        );
    }
}
