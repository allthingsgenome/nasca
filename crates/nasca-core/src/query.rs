use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use rayon::prelude::*;

use crate::chunk::{
    open_and_validate_chunks, validate_chunk_readers, BatchHit, ChunkCursor, ChunkReader,
};
use crate::io_util::{stream_fasta, FastaEvent};
use crate::kmer::{dust_score, is_homopolymer, validate_k, RollingKmer, DEFAULT_K};
use crate::mappability::MappabilityReader;
use crate::{NascaError, Result};

const FASTA_IO_BUF_BYTES: usize = 256 * 1024;

#[derive(Default)]
struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517c_c1b7_2722_0a95;

    #[inline]
    fn add_to_hash(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let (head, rest) = bytes.split_at(8);
            self.add_to_hash(u64::from_ne_bytes([
                head[0], head[1], head[2], head[3], head[4], head[5], head[6], head[7],
            ]));
            bytes = rest;
        }
        if bytes.len() >= 4 {
            let (head, rest) = bytes.split_at(4);
            self.add_to_hash(u32::from_ne_bytes([head[0], head[1], head[2], head[3]]) as u64);
            bytes = rest;
        }
        if bytes.len() >= 2 {
            let (head, rest) = bytes.split_at(2);
            self.add_to_hash(u16::from_ne_bytes([head[0], head[1]]) as u64);
            bytes = rest;
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(b as u64);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }
}

type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// A genomic or raw sequence locus to evaluate in [`query_aggregate`] or [`query_profile`].
///
/// `plus_start..plus_end` and `minus_start..minus_end` specify the 0-based TSS positions within
/// `sequence` to evaluate. Raw sequence queries typically use `0..=(len - k)` on `+` and
/// `(k - 1)..len` on `−`, whereas BED boundary-extended queries restrict initiation to bases
/// inside `[bed_start, bed_end)` while still reading the downstream `k - 1` flank bases.
///
/// In `plus_masked` / `minus_masked`, `true` means **masked/excluded**, matching
/// [`crate::mappability::MappabilityReader::masked_positions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueryLocus {
    pub sequence: Vec<u8>,
    pub plus_start: usize,
    pub plus_end: usize,
    pub minus_start: usize,
    pub minus_end: usize,
    pub plus_masked: Option<Vec<bool>>,
    pub minus_masked: Option<Vec<bool>>,
    pub query_plus: bool,
    pub query_minus: bool,
}

/// Active library descriptor passed to [`query_aggregate`] and [`query_profile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ActiveLibrary {
    pub library_id: u32,
    pub effective_reads: u64,
    pub is_signal: bool,
}

/// Query configuration options controlling filtering, masking, batching, and block caching.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryOptions {
    pub k: u8,
    pub min_run_count: u32,
    pub max_runs_fraction: Option<f64>,
    pub max_kmer_cpm: Option<f64>,
    pub mask_low_complexity: bool,
    pub dust_threshold: f64,
    pub batch_size: usize,
    pub cache_blocks: usize,
}

impl Default for QueryOptions {
    fn default() -> Self {
        Self {
            k: DEFAULT_K,
            min_run_count: 1,
            max_runs_fraction: None,
            max_kmer_cpm: None,
            mask_low_complexity: false,
            dust_threshold: 2.0,
            batch_size: 65_536,
            cache_blocks: 64,
        }
    }
}

/// Per-locus diagnostic accounting returned alongside aggregate query results.
///
/// Always satisfies `n_kmers_masked <= n_kmers_total` and
/// `n_kmers_hit_any <= n_kmers_total - n_kmers_masked`.
///
/// `locus_len` stores the logical query span width across active non-empty queried strands
/// (`max_active_end - min_active_start`, or `0` when no active strand span is non-empty).
/// For BED boundary-extended queries this equals the exact BED interval length `end - start`,
/// and for single-strand raw sequences `0..=(L - k)` it equals `L - k + 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LocusDiag {
    pub locus_len: u32,
    pub n_kmers_total: u32,
    pub n_kmers_masked: u32,
    pub n_kmers_hit_any: u32,
}

/// COO sparse matrix triplets where `row = library_idx` in `libraries` and `col = locus_idx` in
/// `loci`, sorted deterministically by `(row, col)`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SparseMatrixTriplets {
    pub rows: Vec<u32>,
    pub cols: Vec<u32>,
    pub vals: Vec<u32>,
}

/// Aggregate strand-resolved and deduplicated total query counts across `libraries` and `loci`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AggregateOutput {
    pub plus: SparseMatrixTriplets,
    pub minus: SparseMatrixTriplets,
    pub total: SparseMatrixTriplets,
    pub diags: Vec<LocusDiag>,
}

/// Per-position strand-resolved count point emitted by [`query_profile`] when
/// `plus_count > 0 || minus_count > 0`.
///
/// `pos` is the 0-based position relative to `locus_start = min_active_start` (so for BED
/// boundary-extended queries `pos` runs over `0..(bed_end - bed_start)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfilePoint {
    pub locus_idx: u32,
    pub pos: u32,
    pub library_idx: u32,
    pub plus_count: u32,
    pub minus_count: u32,
    pub locus_multiplicity_plus: u16,
    pub locus_multiplicity_minus: u16,
    pub is_masked_plus: bool,
    pub is_masked_minus: bool,
}

struct ActiveChunk {
    reader: Arc<ChunkReader>,
    active_local: Vec<bool>,
}

struct QueryContext {
    active_chunks: Vec<ActiveChunk>,
    lib_id_to_idx: FastHashMap<u32, u32>,
    n_signal_runs: usize,
    min_run_count: u32,
}

/// BED interval specification for [`extract_bed_loci_from_fasta`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BedInterval {
    pub chrom: String,
    pub start: u64,
    pub end: u64,
    pub query_plus: bool,
    pub query_minus: bool,
}

fn validate_locus_bounds_and_masks(locus: &QueryLocus, idx: Option<usize>) -> Result<()> {
    let fmt_err = |msg: String| match idx {
        Some(i) => NascaError::InvalidInput(format!("locus {i}: {msg}")),
        None => NascaError::InvalidInput(msg),
    };
    let seq_len = locus.sequence.len();
    if locus.plus_start > locus.plus_end || locus.plus_end > seq_len {
        return Err(fmt_err(format!(
            "invalid plus range {}..{} for sequence length {seq_len}",
            locus.plus_start, locus.plus_end
        )));
    }
    if locus.minus_start > locus.minus_end || locus.minus_end > seq_len {
        return Err(fmt_err(format!(
            "invalid minus range {}..{} for sequence length {seq_len}",
            locus.minus_start, locus.minus_end
        )));
    }
    if let Some(mask) = &locus.plus_masked {
        let expected = locus.plus_end - locus.plus_start;
        if mask.len() != expected {
            return Err(fmt_err(format!(
                "plus_masked length {} != plus span length {expected}",
                mask.len()
            )));
        }
    }
    if let Some(mask) = &locus.minus_masked {
        let expected = locus.minus_end - locus.minus_start;
        if mask.len() != expected {
            return Err(fmt_err(format!(
                "minus_masked length {} != minus span length {expected}",
                mask.len()
            )));
        }
    }
    Ok(())
}

/// Apply lowercase softmasking (`a`/`c`/`g`/`t`) in-place onto `locus`, OR-ing into any existing
/// `plus_masked`/`minus_masked` masks.
pub fn apply_softmask_to_locus(locus: &mut QueryLocus, k: u8) -> Result<()> {
    validate_k(k)?;
    validate_locus_bounds_and_masks(locus, None)?;
    if !locus.query_plus && !locus.query_minus {
        return Ok(());
    }

    let seq_len = locus.sequence.len();
    let k_usize = k as usize;
    let mut csum = Vec::with_capacity(seq_len + 1);
    csum.push(0usize);
    let mut acc = 0usize;
    for &b in &locus.sequence {
        if matches!(b, b'a' | b'c' | b'g' | b't') {
            acc += 1;
        }
        csum.push(acc);
    }

    if locus.query_plus {
        let span = locus.plus_end - locus.plus_start;
        let mask = locus.plus_masked.get_or_insert_with(|| vec![false; span]);
        for (i, slot) in mask.iter_mut().enumerate() {
            let p = locus.plus_start + i;
            if p + k_usize <= seq_len && csum[p + k_usize] > csum[p] {
                *slot = true;
            }
        }
    }

    if locus.query_minus {
        let span = locus.minus_end - locus.minus_start;
        let mask = locus.minus_masked.get_or_insert_with(|| vec![false; span]);
        for (i, slot) in mask.iter_mut().enumerate() {
            let m = locus.minus_start + i;
            if m + 1 >= k_usize && csum[m + 1] > csum[m + 1 - k_usize] {
                *slot = true;
            }
        }
    }

    Ok(())
}

struct ExtractedSlice {
    sequence: Vec<u8>,
    off: usize,
    off_end: usize,
}

fn slice_contig_intervals(
    cur_seq: &[u8],
    cur_len: u64,
    intervals: &[BedInterval],
    idxs: &[usize],
    flank: u64,
    slots: &mut [Option<ExtractedSlice>],
) -> Result<()> {
    for &idx in idxs {
        let iv = &intervals[idx];
        if iv.end > cur_len {
            return Err(NascaError::InvalidInput(format!(
                "BED interval {}:{}-{} exceeds contig length {cur_len}",
                iv.chrom, iv.start, iv.end
            )));
        }
        let fetch_start = iv.start.saturating_sub(flank);
        let fetch_end = iv.end.saturating_add(flank).min(cur_len);
        let fs_usize = usize::try_from(fetch_start)
            .map_err(|_| NascaError::InvalidInput("BED start exceeds usize::MAX".into()))?;
        let fe_usize = usize::try_from(fetch_end)
            .map_err(|_| NascaError::InvalidInput("BED end exceeds usize::MAX".into()))?;
        let off = usize::try_from(iv.start - fetch_start)
            .map_err(|_| NascaError::InvalidInput("BED offset exceeds usize::MAX".into()))?;
        let off_end = usize::try_from(iv.end - fetch_start)
            .map_err(|_| NascaError::InvalidInput("BED offset exceeds usize::MAX".into()))?;
        slots[idx] = Some(ExtractedSlice {
            sequence: cur_seq[fs_usize..fe_usize].to_vec(),
            off,
            off_end,
        });
    }
    Ok(())
}

fn build_bed_query_locus(
    iv: &BedInterval,
    ext: ExtractedSlice,
    k: u8,
    mappability: Option<&MappabilityReader>,
    mask_softmasked: bool,
) -> Result<QueryLocus> {
    let plus_masked = match (mappability, iv.query_plus) {
        (Some(nmap), true) => Some(nmap.masked_positions(&iv.chrom, iv.start, iv.end, true)?),
        _ => None,
    };
    let minus_masked = match (mappability, iv.query_minus) {
        (Some(nmap), true) => Some(nmap.masked_positions(&iv.chrom, iv.start, iv.end, false)?),
        _ => None,
    };

    let mut locus = QueryLocus {
        sequence: ext.sequence,
        plus_start: ext.off,
        plus_end: ext.off_end,
        minus_start: ext.off,
        minus_end: ext.off_end,
        plus_masked,
        minus_masked,
        query_plus: iv.query_plus,
        query_minus: iv.query_minus,
    };
    if mask_softmasked {
        apply_softmask_to_locus(&mut locus, k)?;
    }
    Ok(locus)
}

/// Stream a plain or gzipped FASTA file and build flank-extended [`QueryLocus`] entries for all
/// `intervals`, optionally validating contigs against `mappability` and applying `.nmap` and/or
/// softmasking in Rust.
pub fn extract_bed_loci_from_fasta(
    fasta_path: &Path,
    intervals: &[BedInterval],
    k: u8,
    mappability: Option<&MappabilityReader>,
    mask_softmasked: bool,
) -> Result<Vec<QueryLocus>> {
    validate_k(k)?;
    if let Some(reader) = mappability {
        let nmap_k = reader.header().k;
        if nmap_k != k {
            return Err(NascaError::InvalidK(format!(
                "mappability k={nmap_k} does not match query k={k}"
            )));
        }
    }

    let mut by_chrom: HashMap<&str, Vec<usize>> = HashMap::new();
    for (idx, iv) in intervals.iter().enumerate() {
        if iv.start > iv.end {
            return Err(NascaError::InvalidInput(format!(
                "invalid BED interval {}:{}-{}",
                iv.chrom, iv.start, iv.end
            )));
        }
        by_chrom.entry(iv.chrom.as_str()).or_default().push(idx);
    }

    let mut slots: Vec<Option<ExtractedSlice>> = (0..intervals.len()).map(|_| None).collect();
    let mut fasta_contigs: Vec<(String, u64)> = Vec::new();
    let mut cur_need_seq = false;
    let mut cur_len: u64 = 0;
    let mut cur_seq: Vec<u8> = Vec::new();
    let flank = u64::from(k - 1);

    stream_fasta(
        fasta_path,
        FASTA_IO_BUF_BYTES,
        NascaError::InvalidInput,
        |event| {
            match event {
                FastaEvent::StartContig(name) => {
                    cur_need_seq = by_chrom.contains_key(name);
                    cur_len = 0;
                    cur_seq.clear();
                }
                FastaEvent::SeqLine(trimmed) => {
                    if cur_need_seq {
                        for &b in trimmed {
                            if !b.is_ascii_whitespace() {
                                cur_seq.push(b);
                                cur_len = cur_len.checked_add(1).ok_or_else(|| {
                                    NascaError::InvalidInput(
                                        "contig length exceeds u64::MAX".into(),
                                    )
                                })?;
                            }
                        }
                    } else {
                        let count =
                            trimmed.iter().filter(|b| !b.is_ascii_whitespace()).count() as u64;
                        cur_len = cur_len.checked_add(count).ok_or_else(|| {
                            NascaError::InvalidInput("contig length exceeds u64::MAX".into())
                        })?;
                    }
                }
                FastaEvent::EndContig(name) => {
                    if let Some(idxs) = by_chrom.get(name.as_str()) {
                        slice_contig_intervals(&cur_seq, cur_len, intervals, idxs, flank, &mut slots)?;
                    }
                    cur_seq.clear();
                    fasta_contigs.push((name, cur_len));
                }
            }
            Ok(())
        },
    )?;

    if let Some(nmap) = mappability {
        nmap.validate_contigs(&fasta_contigs)?;
    }

    let mut out = Vec::with_capacity(intervals.len());
    for (iv, slot) in intervals.iter().zip(slots) {
        let Some(ext) = slot else {
            return Err(NascaError::ContigMismatch(format!(
                "Contig '{}' from BED not found in FASTA: {}",
                iv.chrom,
                fasta_path.display()
            )));
        };
        out.push(build_bed_query_locus(
            iv,
            ext,
            k,
            mappability,
            mask_softmasked,
        )?);
    }

    Ok(out)
}

fn validate_query_inputs_with_readers(
    readers: &[Arc<ChunkReader>],
    loci: &[QueryLocus],
    libraries: &[ActiveLibrary],
    opts: &QueryOptions,
) -> Result<QueryContext> {
    validate_k(opts.k)?;
    if opts.batch_size == 0 {
        return Err(NascaError::InvalidInput("batch_size must be > 0".into()));
    }
    if let Some(f) = opts.max_runs_fraction {
        if f.is_nan() || !(0.0..=1.0).contains(&f) {
            return Err(NascaError::InvalidInput(format!(
                "invalid max_runs_fraction {f}: expected [0.0, 1.0]"
            )));
        }
    }
    if let Some(m) = opts.max_kmer_cpm {
        if m.is_nan() || m < 0.0 {
            return Err(NascaError::InvalidInput(format!(
                "invalid max_kmer_cpm {m}: expected >= 0.0"
            )));
        }
    }
    if opts.mask_low_complexity && opts.dust_threshold.is_nan() {
        return Err(NascaError::InvalidInput(
            "dust_threshold must not be NaN".into(),
        ));
    }

    u32::try_from(loci.len())
        .map_err(|_| NascaError::InvalidInput("locus count exceeds u32::MAX".into()))?;
    u32::try_from(libraries.len())
        .map_err(|_| NascaError::InvalidInput("library count exceeds u32::MAX".into()))?;

    for (idx, locus) in loci.iter().enumerate() {
        validate_locus_bounds_and_masks(locus, Some(idx))?;
        if let Some((start, end)) = locus_span(locus) {
            u32::try_from(end - start)
                .map_err(|_| NascaError::InvalidInput(format!("locus {idx}: span exceeds u32")))?;
        }
        let plus_span = if locus.query_plus {
            locus.plus_end - locus.plus_start
        } else {
            0
        };
        let minus_span = if locus.query_minus {
            locus.minus_end - locus.minus_start
        } else {
            0
        };
        plus_span
            .checked_add(minus_span)
            .and_then(|total| u32::try_from(total).ok())
            .ok_or_else(|| {
                NascaError::InvalidInput(format!(
                    "locus {idx}: total queried strand positions exceed u32::MAX"
                ))
            })?;
    }

    let mut lib_id_to_idx: FastHashMap<u32, u32> =
        FastHashMap::with_capacity_and_hasher(libraries.len(), Default::default());
    let mut n_signal_runs = 0usize;
    for (idx, lib) in libraries.iter().enumerate() {
        if lib_id_to_idx.insert(lib.library_id, idx as u32).is_some() {
            return Err(NascaError::InvalidInput(format!(
                "duplicate library_id {} in active libraries",
                lib.library_id
            )));
        }
        if lib.is_signal {
            n_signal_runs += 1;
        }
    }

    validate_chunk_readers(readers, opts.k)?;
    let mut active_chunks = Vec::new();
    for reader in readers {
        let active_local: Vec<bool> = reader
            .library_ids()
            .iter()
            .map(|id| lib_id_to_idx.contains_key(id))
            .collect();
        if reader.header().n_kmers > 0 && active_local.iter().any(|&a| a) {
            active_chunks.push(ActiveChunk {
                reader: Arc::clone(reader),
                active_local,
            });
        }
    }

    Ok(QueryContext {
        active_chunks,
        lib_id_to_idx,
        n_signal_runs,
        min_run_count: opts.min_run_count.max(1),
    })
}

fn validate_query_inputs(
    chunk_paths: &[PathBuf],
    loci: &[QueryLocus],
    libraries: &[ActiveLibrary],
    opts: &QueryOptions,
) -> Result<QueryContext> {
    validate_k(opts.k)?;
    let readers = open_and_validate_chunks(chunk_paths, opts.k, false)?;
    validate_query_inputs_with_readers(&readers, loci, libraries, opts)
}

fn locus_span(locus: &QueryLocus) -> Option<(usize, usize)> {
    let plus = (locus.query_plus && locus.plus_start < locus.plus_end)
        .then_some((locus.plus_start, locus.plus_end));
    let minus = (locus.query_minus && locus.minus_start < locus.minus_end)
        .then_some((locus.minus_start, locus.minus_end));
    match (plus, minus) {
        (Some((ps, pe)), Some((ms, me))) => Some((ps.min(ms), pe.max(me))),
        (Some(span), None) | (None, Some(span)) => Some(span),
        (None, None) => None,
    }
}

enum StrandVisit {
    Valid {
        pos_abs: usize,
        is_plus: bool,
        code: u64,
        pre_masked: bool,
    },
    MaskedInvalid {
        pos_abs: usize,
        is_plus: bool,
    },
}

fn for_each_locus_position(
    locus: &QueryLocus,
    opts: &QueryOptions,
    mut on_visit: impl FnMut(StrandVisit),
) {
    let k_usize = opts.k as usize;
    let seq = &locus.sequence;
    let seq_len = seq.len();

    if locus.query_plus && locus.plus_start < locus.plus_end {
        let plus_mask = locus.plus_masked.as_deref();
        let valid_end = locus
            .plus_end
            .min(seq_len.saturating_add(1).saturating_sub(k_usize));
        if locus.plus_start < valid_end {
            let mut rolling = RollingKmer::new(opts.k);
            for &b in &seq[locus.plus_start..locus.plus_start + k_usize - 1] {
                let _ = rolling.push(b);
            }
            for p in locus.plus_start..valid_end {
                let user_masked = plus_mask.is_some_and(|m| m[p - locus.plus_start]);
                if let Some((code, _)) = rolling.push(seq[p + k_usize - 1]) {
                    let pre_masked = user_masked
                        || is_homopolymer(code, opts.k)
                        || (opts.mask_low_complexity
                            && dust_score(&seq[p..p + k_usize]) > opts.dust_threshold);
                    on_visit(StrandVisit::Valid {
                        pos_abs: p,
                        is_plus: true,
                        code,
                        pre_masked,
                    });
                } else if user_masked {
                    on_visit(StrandVisit::MaskedInvalid {
                        pos_abs: p,
                        is_plus: true,
                    });
                }
            }
        }
        for p in valid_end.max(locus.plus_start)..locus.plus_end {
            if plus_mask.is_some_and(|m| m[p - locus.plus_start]) {
                on_visit(StrandVisit::MaskedInvalid {
                    pos_abs: p,
                    is_plus: true,
                });
            }
        }
    }

    if locus.query_minus && locus.minus_start < locus.minus_end {
        let minus_mask = locus.minus_masked.as_deref();
        let valid_start = locus.minus_start.max(k_usize - 1).min(locus.minus_end);
        for p in locus.minus_start..valid_start {
            if minus_mask.is_some_and(|m| m[p - locus.minus_start]) {
                on_visit(StrandVisit::MaskedInvalid {
                    pos_abs: p,
                    is_plus: false,
                });
            }
        }
        if valid_start < locus.minus_end {
            let mut rolling = RollingKmer::new(opts.k);
            for &b in &seq[valid_start + 1 - k_usize..valid_start] {
                let _ = rolling.push(b);
            }
            for p in valid_start..locus.minus_end {
                let user_masked = minus_mask.is_some_and(|m| m[p - locus.minus_start]);
                if let Some((_, code)) = rolling.push(seq[p]) {
                    let pre_masked = user_masked
                        || is_homopolymer(code, opts.k)
                        || (opts.mask_low_complexity
                            && dust_score(&seq[p + 1 - k_usize..=p]) > opts.dust_threshold);
                    on_visit(StrandVisit::Valid {
                        pos_abs: p,
                        is_plus: false,
                        code,
                        pre_masked,
                    });
                } else if user_masked {
                    on_visit(StrandVisit::MaskedInvalid {
                        pos_abs: p,
                        is_plus: false,
                    });
                }
            }
        }
    }
}

fn group_sorted_kmers<T>(
    items: &[T],
    mut kmer_of: impl FnMut(&T) -> u64,
) -> (Vec<u64>, Vec<usize>) {
    let mut unique_kmers = Vec::new();
    let mut offsets = Vec::with_capacity(1);
    offsets.push(0);
    let mut i = 0usize;
    while i < items.len() {
        let kmer = kmer_of(&items[i]);
        unique_kmers.push(kmer);
        let mut j = i + 1;
        while j < items.len() && kmer_of(&items[j]) == kmer {
            j += 1;
        }
        offsets.push(j);
        i = j;
    }
    (unique_kmers, offsets)
}

enum KmerFilterOutcome {
    QueryMasked,
    Survived,
}

fn evaluate_and_filter_postings(
    postings: &mut Vec<(u32, u32)>,
    libraries: &[ActiveLibrary],
    n_signal_runs: usize,
    min_run_count: u32,
    opts: &QueryOptions,
) -> KmerFilterOutcome {
    if n_signal_runs > 0 {
        let mut signal_df = 0usize;
        let mut cpm_exceeded = false;
        for &(lib_idx, count) in postings.iter() {
            if count < min_run_count {
                continue;
            }
            let lib = &libraries[lib_idx as usize];
            if lib.is_signal {
                signal_df += 1;
                if let Some(max_cpm) = opts.max_kmer_cpm {
                    let cpm = if lib.effective_reads > 0 {
                        (count as f64 / lib.effective_reads as f64) * 1_000_000.0
                    } else {
                        0.0
                    };
                    if cpm > max_cpm {
                        cpm_exceeded = true;
                    }
                }
            }
        }
        let frac_exceeded = opts
            .max_runs_fraction
            .is_some_and(|max_frac| (signal_df as f64 / n_signal_runs as f64) > max_frac);
        if cpm_exceeded || frac_exceeded {
            return KmerFilterOutcome::QueryMasked;
        }
    }

    postings.retain(|&(_, count)| count >= min_run_count);
    KmerFilterOutcome::Survived
}

#[allow(clippy::too_many_arguments)]
fn run_batches_parallel<A: Send>(
    unique_kmers: &[u64],
    ctx: &QueryContext,
    libraries: &[ActiveLibrary],
    opts: &QueryOptions,
    make_acc: impl Fn() -> A + Sync,
    merge_acc: impl Fn(A, A) -> A + Sync,
    on_masked: impl Fn(&mut A, usize) + Sync,
    on_hit: impl Fn(&mut A, usize, &[(u32, u32)]) + Sync,
) -> Result<A> {
    if unique_kmers.is_empty() || ctx.active_chunks.is_empty() {
        return Ok(make_acc());
    }

    let n_chunks = ctx.active_chunks.len();
    let batch_ranges: Vec<(usize, usize)> = (0..unique_kmers.len())
        .step_by(opts.batch_size)
        .map(|start| (start, (start + opts.batch_size).min(unique_kmers.len())))
        .collect();

    let n_workers = rayon::current_num_threads().max(1).min(batch_ranges.len());
    let next_batch = AtomicUsize::new(0);
    let has_err = AtomicBool::new(false);

    let worker_accs: Vec<A> = (0..n_workers)
        .into_par_iter()
        .map(|_| -> Result<A> {
            let mut cursors: Vec<ChunkCursor<'_>> = ctx
                .active_chunks
                .iter()
                .map(|c| c.reader.cursor(opts.cache_blocks))
                .collect::<Result<Vec<_>>>()?;
            let mut chunk_hits: Vec<Vec<BatchHit>> = vec![Vec::new(); n_chunks];
            let mut chunk_pos: Vec<usize> = vec![0; n_chunks];
            let mut heap: BinaryHeap<Reverse<(usize, usize)>> = BinaryHeap::with_capacity(n_chunks);
            let mut merged_postings: Vec<(u32, u32)> = Vec::with_capacity(libraries.len().min(64));
            let mut acc = make_acc();

            loop {
                if has_err.load(Ordering::Relaxed) {
                    break;
                }
                let batch_idx = next_batch.fetch_add(1, Ordering::Relaxed);
                if batch_idx >= batch_ranges.len() {
                    break;
                }
                let (k_start, k_end) = batch_ranges[batch_idx];
                let batch_kmers = &unique_kmers[k_start..k_end];
                heap.clear();
                for (c_idx, (chunk, cursor)) in
                    ctx.active_chunks.iter().zip(cursors.iter_mut()).enumerate()
                {
                    match cursor.lookup_sorted_batch(batch_kmers, &chunk.active_local) {
                        Ok(hits) => {
                            chunk_hits[c_idx] = hits;
                        }
                        Err(e) => {
                            has_err.store(true, Ordering::Relaxed);
                            return Err(e);
                        }
                    }
                    chunk_pos[c_idx] = 0;
                    if let Some(&(local_idx, _)) = chunk_hits[c_idx].first() {
                        heap.push(Reverse((local_idx, c_idx)));
                    }
                }

                while let Some(&Reverse((local_idx, _))) = heap.peek() {
                    merged_postings.clear();
                    while let Some(&Reverse((top_local, c_idx))) = heap.peek() {
                        if top_local != local_idx {
                            break;
                        }
                        heap.pop();
                        let pos = chunk_pos[c_idx];
                        for &(global_lib_id, count) in &chunk_hits[c_idx][pos].1 {
                            let lib_idx = ctx.lib_id_to_idx[&global_lib_id];
                            merged_postings.push((lib_idx, count));
                        }
                        let next_pos = pos + 1;
                        chunk_pos[c_idx] = next_pos;
                        if let Some(&(next_local, _)) = chunk_hits[c_idx].get(next_pos) {
                            heap.push(Reverse((next_local, c_idx)));
                        }
                    }

                    let global_k_idx = k_start + local_idx;
                    match evaluate_and_filter_postings(
                        &mut merged_postings,
                        libraries,
                        ctx.n_signal_runs,
                        ctx.min_run_count,
                        opts,
                    ) {
                        KmerFilterOutcome::QueryMasked => {
                            on_masked(&mut acc, global_k_idx);
                        }
                        KmerFilterOutcome::Survived => {
                            if !merged_postings.is_empty() {
                                on_hit(&mut acc, global_k_idx, &merged_postings);
                            }
                        }
                    }
                }
            }

            Ok(acc)
        })
        .collect::<Result<Vec<A>>>()?;

    let mut iter = worker_accs.into_iter();
    let Some(mut final_acc) = iter.next() else {
        return Ok(make_acc());
    };
    for other in iter {
        final_acc = merge_acc(final_acc, other);
    }
    Ok(final_acc)
}

#[derive(Clone, Copy)]
struct KmerLocusRef {
    kmer: u64,
    locus_idx: u32,
    strand_bits: u8,
}

#[derive(Default, Clone, Copy)]
struct Counts3 {
    plus: u32,
    minus: u32,
    total: u32,
}

struct AggregateAcc {
    counts: FastHashMap<(u32, u32), Counts3>,
    extra_masked: Vec<u32>,
    hit_counts: Vec<u32>,
}

fn merge_count_maps<K: Eq + std::hash::Hash, V, S: std::hash::BuildHasher>(
    dst: &mut HashMap<K, V, S>,
    src: HashMap<K, V, S>,
    mut combine: impl FnMut(&mut V, V),
) {
    if dst.len() < src.len() {
        let mut owned = src;
        for (k, v) in dst.drain() {
            match owned.entry(k) {
                std::collections::hash_map::Entry::Occupied(mut e) => combine(e.get_mut(), v),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(v);
                }
            }
        }
        *dst = owned;
    } else {
        for (k, v) in src {
            match dst.entry(k) {
                std::collections::hash_map::Entry::Occupied(mut e) => combine(e.get_mut(), v),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(v);
                }
            }
        }
    }
}

fn add_counts3(dst: &mut Counts3, src: Counts3) {
    dst.plus = dst.plus.saturating_add(src.plus);
    dst.minus = dst.minus.saturating_add(src.minus);
    dst.total = dst.total.saturating_add(src.total);
}

fn counts3_map_to_triplets(
    map: FastHashMap<(u32, u32), Counts3>,
) -> (
    SparseMatrixTriplets,
    SparseMatrixTriplets,
    SparseMatrixTriplets,
) {
    let mut entries: Vec<((u32, u32), Counts3)> = map
        .into_iter()
        .filter(|&(_, c)| c.plus > 0 || c.minus > 0 || c.total > 0)
        .collect();
    entries.sort_unstable_by_key(|&(key, _)| key);

    let mut plus = SparseMatrixTriplets::default();
    let mut minus = SparseMatrixTriplets::default();
    let mut total = SparseMatrixTriplets {
        rows: Vec::with_capacity(entries.len()),
        cols: Vec::with_capacity(entries.len()),
        vals: Vec::with_capacity(entries.len()),
    };

    for ((row, col), c) in entries {
        if c.plus > 0 {
            plus.rows.push(row);
            plus.cols.push(col);
            plus.vals.push(c.plus);
        }
        if c.minus > 0 {
            minus.rows.push(row);
            minus.cols.push(col);
            minus.vals.push(c.minus);
        }
        if c.total > 0 {
            total.rows.push(row);
            total.cols.push(col);
            total.vals.push(c.total);
        }
    }

    (plus, minus, total)
}

fn collect_aggregate_locus_refs(
    loci: &[QueryLocus],
    opts: &QueryOptions,
) -> Result<(Vec<LocusDiag>, Vec<KmerLocusRef>)> {
    let mut diags: Vec<LocusDiag> = Vec::with_capacity(loci.len());
    let mut all_refs: Vec<KmerLocusRef> = Vec::new();
    let mut locus_kmers: Vec<(u64, u8)> = Vec::new();

    for (locus_idx, locus) in loci.iter().enumerate() {
        let locus_len = locus_span(locus).map_or(0, |(s, e)| (e - s) as u32);
        locus_kmers.clear();

        for_each_locus_position(locus, opts, |visit| {
            if let StrandVisit::Valid {
                is_plus,
                code,
                pre_masked,
                ..
            } = visit
            {
                let bits = if pre_masked {
                    0
                } else if is_plus {
                    0b01
                } else {
                    0b10
                };
                locus_kmers.push((code, bits));
            }
        });

        locus_kmers.sort_unstable_by_key(|&(code, _)| code);
        let mut n_kmers_total = 0u64;
        let mut n_kmers_pre_masked = 0u64;
        let mut i = 0usize;
        while i < locus_kmers.len() {
            let kmer = locus_kmers[i].0;
            let mut strand_bits = locus_kmers[i].1;
            let mut j = i + 1;
            while j < locus_kmers.len() && locus_kmers[j].0 == kmer {
                strand_bits |= locus_kmers[j].1;
                j += 1;
            }
            n_kmers_total += 1;
            if strand_bits == 0 {
                n_kmers_pre_masked += 1;
            } else {
                all_refs.push(KmerLocusRef {
                    kmer,
                    locus_idx: locus_idx as u32,
                    strand_bits,
                });
            }
            i = j;
        }

        diags.push(LocusDiag {
            locus_len,
            n_kmers_total: u32::try_from(n_kmers_total)
                .map_err(|_| NascaError::InvalidInput("n_kmers_total exceeds u32::MAX".into()))?,
            n_kmers_masked: u32::try_from(n_kmers_pre_masked)
                .map_err(|_| NascaError::InvalidInput("n_kmers_masked exceeds u32::MAX".into()))?,
            n_kmers_hit_any: 0,
        });
    }

    Ok((diags, all_refs))
}

fn merge_aggregate_acc(mut left: AggregateAcc, right: AggregateAcc) -> AggregateAcc {
    merge_count_maps(&mut left.counts, right.counts, add_counts3);
    for (d, s) in left.extra_masked.iter_mut().zip(right.extra_masked) {
        *d = d.saturating_add(s);
    }
    for (d, s) in left.hit_counts.iter_mut().zip(right.hit_counts) {
        *d = d.saturating_add(s);
    }
    left
}

fn record_aggregate_hit(acc: &mut AggregateAcc, refs: &[KmerLocusRef], postings: &[(u32, u32)]) {
    for r in refs {
        acc.hit_counts[r.locus_idx as usize] += 1;
        let add_plus = (r.strand_bits & 0b01) != 0;
        let add_minus = (r.strand_bits & 0b10) != 0;
        for &(lib_idx, count) in postings {
            let c = acc.counts.entry((lib_idx, r.locus_idx)).or_default();
            if add_plus {
                c.plus = c.plus.saturating_add(count);
            }
            if add_minus {
                c.minus = c.minus.saturating_add(count);
            }
            c.total = c.total.saturating_add(count);
        }
    }
}

/// Execute a *k*-mer-batched aggregate query over pre-opened [`ChunkReader`] handles.
pub fn query_aggregate_with_readers(
    readers: &[Arc<ChunkReader>],
    loci: &[QueryLocus],
    libraries: &[ActiveLibrary],
    opts: &QueryOptions,
) -> Result<AggregateOutput> {
    let ctx = validate_query_inputs_with_readers(readers, loci, libraries, opts)?;
    run_aggregate_with_context(&ctx, loci, libraries, opts)
}

/// Execute a *k*-mer-batched aggregate query across `.nsc` chunks, deduplicating repeated
/// *k*-mers within each locus and resolving `+`, `−`, and deduplicated `total` counts.
pub fn query_aggregate(
    chunk_paths: &[PathBuf],
    loci: &[QueryLocus],
    libraries: &[ActiveLibrary],
    opts: &QueryOptions,
) -> Result<AggregateOutput> {
    let ctx = validate_query_inputs(chunk_paths, loci, libraries, opts)?;
    run_aggregate_with_context(&ctx, loci, libraries, opts)
}

fn run_aggregate_with_context(
    ctx: &QueryContext,
    loci: &[QueryLocus],
    libraries: &[ActiveLibrary],
    opts: &QueryOptions,
) -> Result<AggregateOutput> {
    if loci.is_empty() {
        return Ok(AggregateOutput::default());
    }

    let n_loci = loci.len();
    let (mut diags, mut all_refs) = collect_aggregate_locus_refs(loci, opts)?;

    all_refs.sort_unstable_by_key(|r| (r.kmer, r.locus_idx));
    let (unique_kmers, ref_offsets) = group_sorted_kmers(&all_refs, |r| r.kmer);

    let acc = run_batches_parallel(
        &unique_kmers,
        ctx,
        libraries,
        opts,
        || AggregateAcc {
            counts: FastHashMap::default(),
            extra_masked: vec![0u32; n_loci],
            hit_counts: vec![0u32; n_loci],
        },
        merge_aggregate_acc,
        |acc, global_k_idx| {
            let refs = &all_refs[ref_offsets[global_k_idx]..ref_offsets[global_k_idx + 1]];
            for r in refs {
                acc.extra_masked[r.locus_idx as usize] += 1;
            }
        },
        |acc, global_k_idx, postings| {
            let refs = &all_refs[ref_offsets[global_k_idx]..ref_offsets[global_k_idx + 1]];
            record_aggregate_hit(acc, refs, postings);
        },
    )?;

    for ((diag, m), h) in diags.iter_mut().zip(acc.extra_masked).zip(acc.hit_counts) {
        diag.n_kmers_masked = diag.n_kmers_masked.saturating_add(m);
        diag.n_kmers_hit_any = h;
    }

    let (plus, minus, total) = counts3_map_to_triplets(acc.counts);
    Ok(AggregateOutput {
        plus,
        minus,
        total,
        diags,
    })
}

#[derive(Clone, Copy)]
struct ProfileOcc {
    kmer: u64,
    locus_idx: u32,
    pos: u32,
    is_plus: bool,
}

#[derive(Default, Clone, Copy)]
struct PosMeta {
    plus_mult: u16,
    minus_mult: u16,
    is_masked_plus: bool,
    is_masked_minus: bool,
}

#[derive(Default, Clone, Copy)]
struct PartialProfileCounts {
    plus_count: u32,
    minus_count: u32,
}

#[derive(Default)]
struct ProfileAcc {
    counts: FastHashMap<(u32, u32, u32), PartialProfileCounts>,
    query_masked: Vec<(u32, u32, bool)>,
}

fn mark_pos_masked(
    pos_meta: &mut FastHashMap<(u32, u32), PosMeta>,
    locus_idx: u32,
    pos: u32,
    is_plus: bool,
) {
    let meta = pos_meta.entry((locus_idx, pos)).or_default();
    if is_plus {
        meta.is_masked_plus = true;
        meta.plus_mult = 0;
    } else {
        meta.is_masked_minus = true;
        meta.minus_mult = 0;
    }
}

fn assign_strand_multiplicities(
    strand_occs: &mut [(u64, u32)],
    locus_idx: u32,
    is_plus: bool,
    pos_meta: &mut FastHashMap<(u32, u32), PosMeta>,
    all_occs: &mut Vec<ProfileOcc>,
) {
    strand_occs.sort_unstable_by_key(|&(kmer, pos)| (kmer, pos));
    let mut i = 0usize;
    while i < strand_occs.len() {
        let kmer = strand_occs[i].0;
        let mut j = i + 1;
        while j < strand_occs.len() && strand_occs[j].0 == kmer {
            j += 1;
        }
        let mult = u16::try_from(j - i).unwrap_or(u16::MAX);
        for &(_, pos) in &strand_occs[i..j] {
            let meta = pos_meta.entry((locus_idx, pos)).or_default();
            if is_plus {
                meta.plus_mult = mult;
            } else {
                meta.minus_mult = mult;
            }
            all_occs.push(ProfileOcc {
                kmer,
                locus_idx,
                pos,
                is_plus,
            });
        }
        i = j;
    }
}

fn collect_profile_occurrences(
    loci: &[QueryLocus],
    opts: &QueryOptions,
) -> (FastHashMap<(u32, u32), PosMeta>, Vec<ProfileOcc>) {
    let mut pos_meta: FastHashMap<(u32, u32), PosMeta> = FastHashMap::default();
    let mut all_occs: Vec<ProfileOcc> = Vec::new();
    let mut plus_scratch: Vec<(u64, u32)> = Vec::new();
    let mut minus_scratch: Vec<(u64, u32)> = Vec::new();

    for (locus_idx, locus) in loci.iter().enumerate() {
        let Some((locus_start, _)) = locus_span(locus) else {
            continue;
        };
        let locus_idx_u32 = locus_idx as u32;
        plus_scratch.clear();
        minus_scratch.clear();

        for_each_locus_position(locus, opts, |visit| match visit {
            StrandVisit::Valid {
                pos_abs,
                is_plus,
                code,
                pre_masked,
            } => {
                let pos = (pos_abs - locus_start) as u32;
                if pre_masked {
                    mark_pos_masked(&mut pos_meta, locus_idx_u32, pos, is_plus);
                } else if is_plus {
                    plus_scratch.push((code, pos));
                } else {
                    minus_scratch.push((code, pos));
                }
            }
            StrandVisit::MaskedInvalid { pos_abs, is_plus } => {
                let pos = (pos_abs - locus_start) as u32;
                mark_pos_masked(&mut pos_meta, locus_idx_u32, pos, is_plus);
            }
        });

        assign_strand_multiplicities(
            &mut plus_scratch,
            locus_idx_u32,
            true,
            &mut pos_meta,
            &mut all_occs,
        );
        assign_strand_multiplicities(
            &mut minus_scratch,
            locus_idx_u32,
            false,
            &mut pos_meta,
            &mut all_occs,
        );
    }

    (pos_meta, all_occs)
}

fn merge_profile_acc(mut left: ProfileAcc, right: ProfileAcc) -> ProfileAcc {
    merge_count_maps(&mut left.counts, right.counts, |dst, src| {
        dst.plus_count = dst.plus_count.saturating_add(src.plus_count);
        dst.minus_count = dst.minus_count.saturating_add(src.minus_count);
    });
    left.query_masked.extend(right.query_masked);
    left
}

fn record_profile_hit(acc: &mut ProfileAcc, occs: &[ProfileOcc], postings: &[(u32, u32)]) {
    for occ in occs {
        for &(lib_idx, count) in postings {
            let entry = acc
                .counts
                .entry((occ.locus_idx, occ.pos, lib_idx))
                .or_default();
            if occ.is_plus {
                entry.plus_count = entry.plus_count.saturating_add(count);
            } else {
                entry.minus_count = entry.minus_count.saturating_add(count);
            }
        }
    }
}

fn finalize_profile_points(
    acc: ProfileAcc,
    pos_meta: &mut FastHashMap<(u32, u32), PosMeta>,
) -> Vec<ProfilePoint> {
    for (locus_idx, pos, is_plus) in acc.query_masked {
        mark_pos_masked(pos_meta, locus_idx, pos, is_plus);
    }

    let mut points: Vec<ProfilePoint> = acc
        .counts
        .into_iter()
        .filter_map(|((locus_idx, pos, library_idx), counts)| {
            if counts.plus_count == 0 && counts.minus_count == 0 {
                return None;
            }
            let meta = pos_meta.get(&(locus_idx, pos)).copied().unwrap_or_default();
            Some(ProfilePoint {
                locus_idx,
                pos,
                library_idx,
                plus_count: counts.plus_count,
                minus_count: counts.minus_count,
                locus_multiplicity_plus: meta.plus_mult,
                locus_multiplicity_minus: meta.minus_mult,
                is_masked_plus: meta.is_masked_plus,
                is_masked_minus: meta.is_masked_minus,
            })
        })
        .collect();

    points.sort_unstable_by_key(|p| (p.locus_idx, p.pos, p.library_idx));
    points
}

/// Execute a *k*-mer-batched per-position profile query over pre-opened [`ChunkReader`] handles.
pub fn query_profile_with_readers(
    readers: &[Arc<ChunkReader>],
    loci: &[QueryLocus],
    libraries: &[ActiveLibrary],
    opts: &QueryOptions,
) -> Result<Vec<ProfilePoint>> {
    let ctx = validate_query_inputs_with_readers(readers, loci, libraries, opts)?;
    run_profile_with_context(&ctx, loci, libraries, opts)
}

/// Execute a *k*-mer-batched per-position profile query across `.nsc` chunks, returning
/// deterministic `(locus_idx, pos, library_idx)`-sorted [`ProfilePoint`] entries.
pub fn query_profile(
    chunk_paths: &[PathBuf],
    loci: &[QueryLocus],
    libraries: &[ActiveLibrary],
    opts: &QueryOptions,
) -> Result<Vec<ProfilePoint>> {
    let ctx = validate_query_inputs(chunk_paths, loci, libraries, opts)?;
    run_profile_with_context(&ctx, loci, libraries, opts)
}

fn run_profile_with_context(
    ctx: &QueryContext,
    loci: &[QueryLocus],
    libraries: &[ActiveLibrary],
    opts: &QueryOptions,
) -> Result<Vec<ProfilePoint>> {
    if loci.is_empty() {
        return Ok(Vec::new());
    }

    let (mut pos_meta, mut all_occs) = collect_profile_occurrences(loci, opts);
    all_occs.sort_unstable_by_key(|o| (o.kmer, o.locus_idx, o.pos, o.is_plus));
    let (unique_kmers, occ_offsets) = group_sorted_kmers(&all_occs, |o| o.kmer);

    let acc = run_batches_parallel(
        &unique_kmers,
        ctx,
        libraries,
        opts,
        ProfileAcc::default,
        merge_profile_acc,
        |acc, global_k_idx| {
            let occs = &all_occs[occ_offsets[global_k_idx]..occ_offsets[global_k_idx + 1]];
            for occ in occs {
                acc.query_masked.push((occ.locus_idx, occ.pos, occ.is_plus));
            }
        },
        |acc, global_k_idx, postings| {
            let occs = &all_occs[occ_offsets[global_k_idx]..occ_offsets[global_k_idx + 1]];
            record_profile_hit(acc, occs, postings);
        },
    )?;

    Ok(finalize_profile_points(acc, &mut pos_meta))
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::slice::from_ref;

    use tempfile::tempdir;

    use super::*;
    use crate::chunk::write_chunk;
    use crate::compact::compact_chunks;
    use crate::kmer::{encode_kmer, revcomp_kmer};
    use crate::NascaError;

    fn make_raw_locus(seq: &[u8], k: u8, query_plus: bool, query_minus: bool) -> QueryLocus {
        let k_usize = k as usize;
        let len = seq.len();
        let plus_end = if len >= k_usize { len - k_usize + 1 } else { 0 };
        let minus_start = if len >= k_usize { k_usize - 1 } else { 0 };
        let minus_end = if len >= k_usize { len } else { 0 };
        QueryLocus {
            sequence: seq.to_vec(),
            plus_start: 0,
            plus_end,
            minus_start,
            minus_end,
            plus_masked: None,
            minus_masked: None,
            query_plus,
            query_minus,
        }
    }

    fn triplet_vec(t: &SparseMatrixTriplets) -> Vec<(u32, u32, u32)> {
        assert_eq!(t.rows.len(), t.cols.len());
        assert_eq!(t.rows.len(), t.vals.len());
        t.rows
            .iter()
            .copied()
            .zip(t.cols.iter().copied())
            .zip(t.vals.iter().copied())
            .map(|((r, c), v)| (r, c, v))
            .collect()
    }

    #[test]
    fn tandem_repeat_and_palindrome_deduplication() {
        let dir = tempdir().unwrap();
        let chunk_path = dir.path().join("c0.nsc");

        let tandem_kmer_seq = b"ACGTTGCATGCAATGCATGC"; // 20 bp, non-palindromic
        let tandem_code = encode_kmer(tandem_kmer_seq, 20).unwrap();
        assert_ne!(revcomp_kmer(tandem_code, 20), tandem_code);

        let pal_seq = b"AACGTTGCCATGGCAACGTT"; // 20 bp exact palindrome
        let pal_code = encode_kmer(pal_seq, 20).unwrap();
        assert_eq!(revcomp_kmer(pal_code, 20), pal_code);

        // Two distinct k-mers meeting at exact same TSS position p=19 for profile merge check.
        let both_strand_seq = b"CCGGAATTCCGGAATTCCGAGGCCAATTGGCCAATTGGC"; // 39 bp
        let plus_at_19 = encode_kmer(&both_strand_seq[19..39], 20).unwrap();
        let minus_at_19 = revcomp_kmer(encode_kmer(&both_strand_seq[0..20], 20).unwrap(), 20);
        assert_ne!(plus_at_19, minus_at_19);

        write_chunk(
            &chunk_path,
            20,
            &[
                (
                    1,
                    vec![
                        (tandem_code, 17),
                        (pal_code, 23),
                        (plus_at_19, 11),
                        (minus_at_19, 13),
                    ],
                ),
                (2, vec![(pal_code, 5)]),
            ],
        )
        .unwrap();

        let libs = vec![
            ActiveLibrary {
                library_id: 1,
                effective_reads: 100_000,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 2,
                effective_reads: 100_000,
                is_signal: true,
            },
        ];

        // Locus 0: 3 consecutive tandem copies of tandem_kmer_seq on + strand only.
        let mut tandem_seq = Vec::with_capacity(60);
        for _ in 0..3 {
            tandem_seq.extend_from_slice(tandem_kmer_seq);
        }
        let locus0 = make_raw_locus(&tandem_seq, 20, true, false);

        // Locus 1: 20-bp palindrome queried on both + and -.
        let locus1 = make_raw_locus(pal_seq, 20, true, true);

        // Locus 2: single TSS position p=19 queried on both + and - strands.
        let locus2 = QueryLocus {
            sequence: both_strand_seq.to_vec(),
            plus_start: 19,
            plus_end: 20,
            minus_start: 19,
            minus_end: 20,
            plus_masked: None,
            minus_masked: None,
            query_plus: true,
            query_minus: true,
        };

        let opts = QueryOptions {
            k: 20,
            ..Default::default()
        };
        let loci = vec![locus0, locus1, locus2];
        let agg = query_aggregate(from_ref(&chunk_path), &loci, &libs, &opts).unwrap();

        assert_eq!(
            agg.diags,
            vec![
                LocusDiag {
                    locus_len: 41,
                    n_kmers_total: 20,
                    n_kmers_masked: 0,
                    n_kmers_hit_any: 1,
                },
                LocusDiag {
                    locus_len: 20,
                    n_kmers_total: 1,
                    n_kmers_masked: 0,
                    n_kmers_hit_any: 1,
                },
                LocusDiag {
                    locus_len: 1,
                    n_kmers_total: 2,
                    n_kmers_masked: 0,
                    n_kmers_hit_any: 2,
                },
            ]
        );

        // Tandem repeat counted ONCE in plus and ONCE in total; palindrome ONCE in plus, ONCE in
        // minus, and ONCE (not twice!) in total.
        assert_eq!(
            triplet_vec(&agg.plus),
            vec![(0, 0, 17), (0, 1, 23), (0, 2, 11), (1, 1, 5)]
        );
        assert_eq!(
            triplet_vec(&agg.minus),
            vec![(0, 1, 23), (0, 2, 13), (1, 1, 5)]
        );
        assert_eq!(
            triplet_vec(&agg.total),
            vec![(0, 0, 17), (0, 1, 23), (0, 2, 24), (1, 1, 5)]
        );

        let prof = query_profile(&[chunk_path], &loci, &libs, &opts).unwrap();
        assert_eq!(
            prof,
            vec![
                ProfilePoint {
                    locus_idx: 0,
                    pos: 0,
                    library_idx: 0,
                    plus_count: 17,
                    minus_count: 0,
                    locus_multiplicity_plus: 3,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 0,
                    pos: 20,
                    library_idx: 0,
                    plus_count: 17,
                    minus_count: 0,
                    locus_multiplicity_plus: 3,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 0,
                    pos: 40,
                    library_idx: 0,
                    plus_count: 17,
                    minus_count: 0,
                    locus_multiplicity_plus: 3,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 1,
                    pos: 0,
                    library_idx: 0,
                    plus_count: 23,
                    minus_count: 0,
                    locus_multiplicity_plus: 1,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 1,
                    pos: 0,
                    library_idx: 1,
                    plus_count: 5,
                    minus_count: 0,
                    locus_multiplicity_plus: 1,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 1,
                    pos: 19,
                    library_idx: 0,
                    plus_count: 0,
                    minus_count: 23,
                    locus_multiplicity_plus: 0,
                    locus_multiplicity_minus: 1,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 1,
                    pos: 19,
                    library_idx: 1,
                    plus_count: 0,
                    minus_count: 5,
                    locus_multiplicity_plus: 0,
                    locus_multiplicity_minus: 1,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 2,
                    pos: 0,
                    library_idx: 0,
                    plus_count: 11,
                    minus_count: 13,
                    locus_multiplicity_plus: 1,
                    locus_multiplicity_minus: 1,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
            ]
        );
    }

    #[test]
    fn chunk_layout_invariance_with_filters_and_compaction() {
        let dir = tempdir().unwrap();

        // 7 distinct 20-mers with low DUST scores.
        let k_seqs: [&[u8; 20]; 7] = [
            b"ACGTACGTATCGATCGATCG", // k0: passes df=3/4 (0.75 <= 0.75) & CPM <= 500k & min_run_count=2
            b"GCTAGCTATGCAATGCATGC", // k1: masked by max_runs_fraction (df=4/4 = 1.0 > 0.75)
            b"TTGGCCAACCGGAATTGGCC", // k2: masked by max_kmer_cpm (> 500k in signal lib 10)
            b"CGTACGTAGCATCGATCGAT", // k3: high CPM/df in controls ONLY -> NOT masked
            b"AATTAAGGCCGGAATTCCGG", // k4: borderline CPM == 500_000.0 + below min_run_count in one lib -> passes
            b"ACACACACACACACACACAC", // k5: low complexity dinucleotide repeat -> DUST masked
            b"GGATCCTAGCATGCTAGCTA", // k6: pre-masked via plus_masked
        ];
        let codes: Vec<u64> = k_seqs
            .iter()
            .map(|s| encode_kmer(*s, 20).unwrap())
            .collect();

        // Active libraries: 4 signal (10, 20, 30, 40) + 4 controls (100, 200, 300, 400).
        // Inactive libraries: 901, 902 (tested for chunk pruning and compaction filtering).
        let c0 = dir.path().join("chunk_0.nsc");
        let c1 = dir.path().join("chunk_1.nsc");
        let c2 = dir.path().join("chunk_2.nsc");
        let c3 = dir.path().join("chunk_3.nsc");
        let c4 = dir.path().join("chunk_4_inactive_only.nsc");

        // Chunk 0: libs [901 (inactive), 40 (sig), 100 (ctrl)]
        write_chunk(
            &c0,
            20,
            &[
                (901, vec![(codes[0], 999), (codes[1], 999)]),
                (
                    40,
                    vec![(codes[0], 3), (codes[1], 2), (codes[4], 1), (codes[5], 7)],
                ),
                (
                    100,
                    vec![
                        (codes[0], 10),
                        (codes[1], 20),
                        (codes[2], 30),
                        (codes[3], 900),
                        (codes[6], 15),
                    ],
                ),
            ],
        )
        .unwrap();

        // Chunk 1: libs [200 (ctrl), 10 (sig)]
        write_chunk(
            &c1,
            20,
            &[
                (
                    200,
                    vec![
                        (codes[0], 1),
                        (codes[1], 20),
                        (codes[3], 800),
                        (codes[4], 4),
                    ],
                ),
                (
                    10,
                    vec![
                        (codes[0], 2),
                        (codes[1], 2),
                        (codes[2], 51), // 51 / 100 * 1e6 = 510_000 > 500_000 -> masked
                        (codes[4], 50), // 50 / 100 * 1e6 = 500_000 <= 500_000 -> passes
                    ],
                ),
            ],
        )
        .unwrap();

        // Chunk 2: libs [30 (sig), 300 (ctrl)]
        write_chunk(
            &c2,
            20,
            &[
                (30, vec![(codes[0], 1), (codes[1], 2), (codes[3], 2)]),
                (300, vec![(codes[2], 40), (codes[3], 700), (codes[5], 9)]),
            ],
        )
        .unwrap();

        // Chunk 3: libs [400 (ctrl), 20 (sig)]
        write_chunk(
            &c3,
            20,
            &[
                (400, vec![(codes[0], 5), (codes[3], 600), (codes[4], 8)]),
                (20, vec![(codes[0], 4), (codes[1], 2), (codes[6], 25)]),
            ],
        )
        .unwrap();

        // Chunk 4: purely inactive library 902 (pruned at open time)
        write_chunk(&c4, 20, &[(902, vec![(codes[0], 500)])]).unwrap();

        let libs = vec![
            ActiveLibrary {
                library_id: 10,
                effective_reads: 100,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 20,
                effective_reads: 1000,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 30,
                effective_reads: 10_000,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 40,
                effective_reads: 100_000,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 100,
                effective_reads: 1_000,
                is_signal: false,
            },
            ActiveLibrary {
                library_id: 200,
                effective_reads: 1_000,
                is_signal: false,
            },
            ActiveLibrary {
                library_id: 300,
                effective_reads: 1_000,
                is_signal: false,
            },
            ActiveLibrary {
                library_id: 400,
                effective_reads: 1_000,
                is_signal: false,
            },
        ];

        // Build loci using 'N' between 20-mers so exact k-mer sets are crystal clear.
        let mut seq_a = Vec::new();
        for (idx, kseq) in k_seqs[..5].iter().enumerate() {
            if idx > 0 {
                seq_a.push(b'N');
            }
            seq_a.extend_from_slice(*kseq);
        }
        let locus_a = make_raw_locus(&seq_a, 20, true, false);

        // Locus B contains low-complexity k5 and pre-masked k6, plus passing k0.
        let mut seq_b = Vec::new();
        seq_b.extend_from_slice(k_seqs[5]);
        seq_b.push(b'N');
        seq_b.extend_from_slice(k_seqs[6]);
        seq_b.push(b'N');
        seq_b.extend_from_slice(k_seqs[0]);
        let mut locus_b = make_raw_locus(&seq_b, 20, true, false);
        let mut mask_b = vec![false; locus_b.plus_end - locus_b.plus_start];
        mask_b[21] = true; // pre-mask k6
        locus_b.plus_masked = Some(mask_b);

        let loci = vec![locus_a, locus_b];
        let opts = QueryOptions {
            k: 20,
            min_run_count: 2,
            max_runs_fraction: Some(0.75),
            max_kmer_cpm: Some(500_000.0),
            mask_low_complexity: true,
            dust_threshold: 2.0,
            batch_size: 2, // force multiple parallel batches
            cache_blocks: 4,
        };

        let split_paths = vec![c0, c1, c2, c3, c4];
        let agg_split = query_aggregate(&split_paths, &loci, &libs, &opts).unwrap();
        let prof_split = query_profile(&split_paths, &loci, &libs, &opts).unwrap();

        // Compact all 5 chunks into 1 chunk with only active libraries and re-run exact query.
        let compacted_path = dir.path().join("compacted.nsc");
        let active_set: HashSet<u32> = libs.iter().map(|l| l.library_id).collect();
        compact_chunks(&split_paths, &compacted_path, &active_set, 20).unwrap();

        let agg_compact = query_aggregate(from_ref(&compacted_path), &loci, &libs, &opts).unwrap();
        let prof_compact = query_profile(&[compacted_path], &loci, &libs, &opts).unwrap();

        assert_eq!(agg_split, agg_compact);
        assert_eq!(prof_split, prof_compact);

        // Verify expected diagnostic counts:
        // Locus A: 5 valid kmers (k0..k4), 2 masked at query time (k1 by df, k2 by cpm), 3 hit (k0, k3, k4).
        // Locus B: 3 valid kmers (k5, k6, k0), 2 pre-masked (k5 by DUST, k6 by plus_masked), 1 hit (k0).
        assert_eq!(
            agg_split.diags,
            vec![
                LocusDiag {
                    locus_len: seq_a.len() as u32 - 20 + 1,
                    n_kmers_total: 5,
                    n_kmers_masked: 2,
                    n_kmers_hit_any: 3,
                },
                LocusDiag {
                    locus_len: seq_b.len() as u32 - 20 + 1,
                    n_kmers_total: 3,
                    n_kmers_masked: 2,
                    n_kmers_hit_any: 1,
                },
            ]
        );
        assert!(!prof_split.is_empty());
    }

    #[test]
    fn paired_control_exemption_and_signal_mask_propagation() {
        let dir = tempdir().unwrap();
        let chunk_path = dir.path().join("paired.nsc");

        let k_ctrl_high = b"ACGTACGTATCGATCGATCG"; // high CPM & 4/4 in controls ONLY -> NOT masked
        let k_sig_df = b"GCTAGCTATGCAATGCATGC"; // 3/4 > 0.5 in signal -> masked everywhere
        let k_sig_cpm = b"TTGGCCAACCGGAATTGGCC"; // > 100k CPM in 1 signal -> masked everywhere
        let k_zero_eff = b"CGTACGTAGCATCGATCGAT"; // signal lib has effective_reads=0 -> cpm=0.0 -> NOT masked

        let c_ctrl_high = encode_kmer(k_ctrl_high, 20).unwrap();
        let c_sig_df = encode_kmer(k_sig_df, 20).unwrap();
        let c_sig_cpm = encode_kmer(k_sig_cpm, 20).unwrap();
        let c_zero_eff = encode_kmer(k_zero_eff, 20).unwrap();

        // 4 signal libs (1..=4) + 4 control libs (11..=14)
        write_chunk(
            &chunk_path,
            20,
            &[
                (1, vec![(c_ctrl_high, 2), (c_sig_df, 2)]),
                (2, vec![(c_sig_df, 2), (c_sig_cpm, 150_000)]),
                (3, vec![(c_sig_df, 2)]),
                (4, vec![(c_zero_eff, 999)]),
                (
                    11,
                    vec![(c_ctrl_high, 500), (c_sig_df, 500), (c_sig_cpm, 10)],
                ),
                (12, vec![(c_ctrl_high, 500), (c_sig_df, 500)]),
                (13, vec![(c_ctrl_high, 500), (c_sig_df, 500)]),
                (14, vec![(c_ctrl_high, 500), (c_sig_df, 500)]),
            ],
        )
        .unwrap();

        let libs = vec![
            ActiveLibrary {
                library_id: 1,
                effective_reads: 1_000_000,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 2,
                effective_reads: 1_000_000,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 3,
                effective_reads: 1_000_000,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 4,
                effective_reads: 0,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 11,
                effective_reads: 1_000,
                is_signal: false,
            },
            ActiveLibrary {
                library_id: 12,
                effective_reads: 1_000,
                is_signal: false,
            },
            ActiveLibrary {
                library_id: 13,
                effective_reads: 1_000,
                is_signal: false,
            },
            ActiveLibrary {
                library_id: 14,
                effective_reads: 1_000,
                is_signal: false,
            },
        ];

        let loci = vec![
            make_raw_locus(k_ctrl_high, 20, true, false),
            make_raw_locus(k_sig_df, 20, true, false),
            make_raw_locus(k_sig_cpm, 20, true, false),
            make_raw_locus(k_zero_eff, 20, true, false),
        ];

        let opts = QueryOptions {
            k: 20,
            min_run_count: 1,
            max_runs_fraction: Some(0.5),
            max_kmer_cpm: Some(100_000.0),
            mask_low_complexity: false,
            dust_threshold: 2.0,
            batch_size: 65_536,
            cache_blocks: 16,
        };

        let agg = query_aggregate(from_ref(&chunk_path), &loci, &libs, &opts).unwrap();
        assert_eq!(
            agg.diags,
            vec![
                LocusDiag {
                    locus_len: 1,
                    n_kmers_total: 1,
                    n_kmers_masked: 0,
                    n_kmers_hit_any: 1,
                },
                LocusDiag {
                    locus_len: 1,
                    n_kmers_total: 1,
                    n_kmers_masked: 1,
                    n_kmers_hit_any: 0,
                },
                LocusDiag {
                    locus_len: 1,
                    n_kmers_total: 1,
                    n_kmers_masked: 1,
                    n_kmers_hit_any: 0,
                },
                LocusDiag {
                    locus_len: 1,
                    n_kmers_total: 1,
                    n_kmers_masked: 0,
                    n_kmers_hit_any: 1,
                },
            ]
        );

        // Only locus 0 (k_ctrl_high) and locus 3 (k_zero_eff) survive; k_sig_df and k_sig_cpm are
        // completely suppressed across BOTH signal and control libraries.
        assert_eq!(
            triplet_vec(&agg.plus),
            vec![
                (0, 0, 2),
                (3, 3, 999),
                (4, 0, 500),
                (5, 0, 500),
                (6, 0, 500),
                (7, 0, 500),
            ]
        );
        assert_eq!(agg.total, agg.plus);

        let prof = query_profile(&[chunk_path], &loci, &libs, &opts).unwrap();
        assert_eq!(prof.len(), 6);
        assert!(prof.iter().all(|p| p.locus_idx == 0 || p.locus_idx == 3));
    }

    #[test]
    fn low_complexity_homopolymer_and_pre_masking() {
        let dir = tempdir().unwrap();
        let chunk_path = dir.path().join("masking.nsc");

        let dinuc = b"ACACACACACACACACACAC"; // DUST > 4.0
        let homo = b"AAAAAAAAAAAAAAAAAAAA"; // homopolymer (always masked)
        let normal = b"GCTAGCTATGCAATGCATGC";
        let normal_rc_src = b"AGTCAGTCGTACGATCGTAG";
        let normal_rc = revcomp_kmer(encode_kmer(normal_rc_src, 20).unwrap(), 20);
        let pal = b"AACGTTGCCATGGCAACGTT"; // palindrome for strand-partial mask check

        let c_dinuc = encode_kmer(dinuc, 20).unwrap();
        let c_homo = encode_kmer(homo, 20).unwrap();
        let c_normal = encode_kmer(normal, 20).unwrap();
        let c_pal = encode_kmer(pal, 20).unwrap();

        write_chunk(
            &chunk_path,
            20,
            &[(
                1,
                vec![
                    (c_dinuc, 50),
                    (c_homo, 99),
                    (c_normal, 12),
                    (normal_rc, 19),
                    (c_pal, 31),
                ],
            )],
        )
        .unwrap();

        let libs = vec![ActiveLibrary {
            library_id: 1,
            effective_reads: 10_000,
            is_signal: true,
        }];

        // Locus 0: dinuc + N + homo + N + normal (with mask_low_complexity toggled)
        let mut seq0 = Vec::new();
        seq0.extend_from_slice(dinuc);
        seq0.push(b'N');
        seq0.extend_from_slice(homo);
        seq0.push(b'N');
        seq0.extend_from_slice(normal);
        let locus0 = make_raw_locus(&seq0, 20, true, false);

        // Locus 1: 39-bp sequence where p=19 has + masked by plus_masked and - unmasked & hitting.
        let mut seq1 = Vec::with_capacity(39);
        seq1.extend_from_slice(normal_rc_src); // ends with 'G', same as normal[0]!
        seq1.extend_from_slice(&normal[1..20]);
        assert_eq!(&seq1[19..39], normal);
        let locus1 = QueryLocus {
            sequence: seq1,
            plus_start: 19,
            plus_end: 20,
            minus_start: 19,
            minus_end: 20,
            plus_masked: Some(vec![true]),
            minus_masked: Some(vec![false]),
            query_plus: true,
            query_minus: true,
        };

        // Locus 2: partial masking on same strand: `normal` repeated twice, first masked, second unmasked.
        let mut seq2 = Vec::new();
        seq2.extend_from_slice(normal);
        seq2.push(b'N');
        seq2.extend_from_slice(normal);
        let mut locus2 = make_raw_locus(&seq2, 20, true, false);
        let mut mask2 = vec![false; locus2.plus_end - locus2.plus_start];
        mask2[0] = true;
        locus2.plus_masked = Some(mask2);

        // Locus 3: strand-partial masking on palindrome (`+` masked, `-` unmasked).
        let locus3 = QueryLocus {
            sequence: pal.to_vec(),
            plus_start: 0,
            plus_end: 1,
            minus_start: 19,
            minus_end: 20,
            plus_masked: Some(vec![true]),
            minus_masked: Some(vec![false]),
            query_plus: true,
            query_minus: true,
        };

        let loci = vec![locus0, locus1, locus2, locus3];

        // 1. mask_low_complexity = true
        let opts_masked = QueryOptions {
            k: 20,
            mask_low_complexity: true,
            dust_threshold: 2.0,
            ..Default::default()
        };
        let agg_masked =
            query_aggregate(from_ref(&chunk_path), &loci, &libs, &opts_masked).unwrap();
        assert_eq!(
            agg_masked.diags,
            vec![
                LocusDiag {
                    locus_len: 43,
                    n_kmers_total: 3,
                    n_kmers_masked: 2, // dinuc + homo
                    n_kmers_hit_any: 1,
                },
                LocusDiag {
                    locus_len: 1,
                    n_kmers_total: 2,
                    n_kmers_masked: 1, // + masked
                    n_kmers_hit_any: 1,
                },
                LocusDiag {
                    locus_len: 22,
                    n_kmers_total: 1,
                    n_kmers_masked: 0, // second occurrence unmasked
                    n_kmers_hit_any: 1,
                },
                LocusDiag {
                    locus_len: 20,
                    n_kmers_total: 1,
                    n_kmers_masked: 0, // - unmasked
                    n_kmers_hit_any: 1,
                },
            ]
        );
        assert_eq!(triplet_vec(&agg_masked.plus), vec![(0, 0, 12), (0, 2, 12)]);
        assert_eq!(triplet_vec(&agg_masked.minus), vec![(0, 1, 19), (0, 3, 31)]);
        assert_eq!(
            triplet_vec(&agg_masked.total),
            vec![(0, 0, 12), (0, 1, 19), (0, 2, 12), (0, 3, 31)]
        );

        let prof_masked = query_profile(from_ref(&chunk_path), &loci, &libs, &opts_masked).unwrap();
        // Locus 1 at pos=0 must show is_masked_plus=true alongside minus_count=19!
        // Locus 2 must emit only the unmasked occurrence at pos=21 with multiplicity=1!
        assert_eq!(
            prof_masked,
            vec![
                ProfilePoint {
                    locus_idx: 0,
                    pos: 42,
                    library_idx: 0,
                    plus_count: 12,
                    minus_count: 0,
                    locus_multiplicity_plus: 1,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 1,
                    pos: 0,
                    library_idx: 0,
                    plus_count: 0,
                    minus_count: 19,
                    locus_multiplicity_plus: 0,
                    locus_multiplicity_minus: 1,
                    is_masked_plus: true,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 2,
                    pos: 21,
                    library_idx: 0,
                    plus_count: 12,
                    minus_count: 0,
                    locus_multiplicity_plus: 1,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 3,
                    pos: 19,
                    library_idx: 0,
                    plus_count: 0,
                    minus_count: 31,
                    locus_multiplicity_plus: 0,
                    locus_multiplicity_minus: 1,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
            ]
        );

        // 2. mask_low_complexity = false: dinuc is NOT masked, homo STILL masked.
        let opts_unmasked = QueryOptions {
            k: 20,
            mask_low_complexity: false,
            dust_threshold: 2.0,
            ..Default::default()
        };
        let agg_unmasked = query_aggregate(&[chunk_path], &loci, &libs, &opts_unmasked).unwrap();
        assert_eq!(agg_unmasked.diags[0].n_kmers_masked, 1); // homo only
        assert_eq!(agg_unmasked.diags[0].n_kmers_hit_any, 2); // dinuc + normal
        assert_eq!(
            triplet_vec(&agg_unmasked.plus),
            vec![(0, 0, 62), (0, 2, 12)]
        );
    }

    #[test]
    fn bed_extension_deterministic_order_empty_zero_hit_and_validation() {
        let dir = tempdir().unwrap();
        let chunk_a = dir.path().join("a.nsc");
        let chunk_b = dir.path().join("b.nsc");
        let chunk_k21 = dir.path().join("k21.nsc");

        let k1 = b"ACGTACGTATCGATCGATCG";
        let k2 = b"GCTAGCTATGCAATGCATGC";
        let k3 = b"TTGGCCAACCGGAATTGGCA";
        let c1 = encode_kmer(k1, 20).unwrap();
        let c2 = encode_kmer(k2, 20).unwrap();
        let c3 = encode_kmer(k3, 20).unwrap();

        write_chunk(
            &chunk_a,
            20,
            &[(10, vec![(c1, 5), (c3, 9)]), (20, vec![(c2, 7)])],
        )
        .unwrap();
        write_chunk(&chunk_b, 20, &[(20, vec![(c1, 3)])]).unwrap(); // duplicate lib_id 20 across chunks
        write_chunk(&chunk_k21, 21, &[(30, vec![(100, 1)])]).unwrap();

        let libs = vec![
            ActiveLibrary {
                library_id: 20,
                effective_reads: 1_000,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 10,
                effective_reads: 1_000,
                is_signal: true,
            },
        ];
        let opts = QueryOptions {
            k: 20,
            batch_size: 1,
            ..Default::default()
        };

        // BED boundary-extended interval of width 22 with k1 at p=19 (+0) and k2 at p=40 (+21).
        let mut bed_seq = vec![b'N'; 19 + 22 + 19];
        bed_seq[19..39].copy_from_slice(k1); // p=19 -> pos=0 (plus=k1; minus at p=38 -> revcomp(k1))
        bed_seq[40..60].copy_from_slice(k2); // p=40 -> pos=21 (plus=k2; minus at p=59 >= 41 ignored)
        let bed_locus = QueryLocus {
            sequence: bed_seq,
            plus_start: 19,
            plus_end: 41, // BED width = 22
            minus_start: 19,
            minus_end: 41,
            plus_masked: None,
            minus_masked: None,
            query_plus: true,
            query_minus: true,
        };
        // Flank-only k3 at p=0 (outside [19, 41)) must be ignored completely.
        let mut flank_seq = vec![b'N'; 60];
        flank_seq[0..20].copy_from_slice(k3);
        let flank_locus = QueryLocus {
            sequence: flank_seq,
            plus_start: 19,
            plus_end: 41,
            minus_start: 19,
            minus_end: 41,
            plus_masked: None,
            minus_masked: None,
            query_plus: true,
            query_minus: false,
        };
        let short_locus = make_raw_locus(b"ACGTACGT", 20, true, true);
        let n_only_locus = make_raw_locus(&[b'N'; 30], 20, true, true);
        let miss_locus = make_raw_locus(b"TGCATGCATGCATGCATGCA", 20, true, false);

        let loci = vec![
            bed_locus,
            flank_locus,
            short_locus,
            n_only_locus,
            miss_locus,
        ];
        let agg1 = query_aggregate(from_ref(&chunk_a), &loci, &libs, &opts).unwrap();
        let agg2 = query_aggregate(from_ref(&chunk_a), &loci, &libs, &opts).unwrap();
        assert_eq!(agg1, agg2);
        assert_eq!(agg1.diags[0].locus_len, 22);
        assert_eq!(agg1.diags[0].n_kmers_total, 3);
        assert_eq!(agg1.diags[0].n_kmers_hit_any, 2);
        assert_eq!(agg1.diags[1].locus_len, 22);
        assert_eq!(agg1.diags[1].n_kmers_total, 0);
        assert_eq!(agg1.diags[1].n_kmers_hit_any, 0);
        assert_eq!(agg1.diags[2], LocusDiag::default());
        assert_eq!(agg1.diags[3].n_kmers_total, 0);
        assert_eq!(agg1.diags[4].n_kmers_total, 1);
        assert_eq!(agg1.diags[4].n_kmers_hit_any, 0);
        assert_eq!(triplet_vec(&agg1.plus), vec![(0, 0, 7), (1, 0, 5)]);

        let prof = query_profile(from_ref(&chunk_a), &loci, &libs, &opts).unwrap();
        assert_eq!(
            prof,
            vec![
                ProfilePoint {
                    locus_idx: 0,
                    pos: 0,
                    library_idx: 1, // lib 10 is at index 1 in `libs`
                    plus_count: 5,
                    minus_count: 0,
                    locus_multiplicity_plus: 1,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 0,
                    pos: 21,
                    library_idx: 0, // lib 20 is at index 0 in `libs`
                    plus_count: 7,
                    minus_count: 0,
                    locus_multiplicity_plus: 1,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
            ]
        );

        // Empty loci / empty libraries / empty chunk_paths edge cases.
        let empty_loci_agg = query_aggregate(from_ref(&chunk_a), &[], &libs, &opts).unwrap();
        assert_eq!(empty_loci_agg, AggregateOutput::default());
        assert!(query_profile(from_ref(&chunk_a), &[], &libs, &opts)
            .unwrap()
            .is_empty());

        let empty_libs_agg = query_aggregate(from_ref(&chunk_a), &loci, &[], &opts).unwrap();
        assert!(empty_libs_agg.total.vals.is_empty());
        assert_eq!(empty_libs_agg.diags[0].n_kmers_total, 3);
        assert_eq!(empty_libs_agg.diags[0].n_kmers_hit_any, 0);

        let empty_chunks_agg = query_aggregate(&[], &loci, &libs, &opts).unwrap();
        assert_eq!(empty_chunks_agg, empty_libs_agg);

        // Validation errors.
        assert!(matches!(
            query_aggregate(
                from_ref(&chunk_a),
                &loci,
                &libs,
                &QueryOptions {
                    k: 15,
                    ..opts.clone()
                }
            ),
            Err(NascaError::InvalidK(_))
        ));
        assert!(matches!(
            query_aggregate(&[chunk_a.clone(), chunk_k21], &loci, &libs, &opts),
            Err(NascaError::InvalidK(_))
        ));
        assert!(matches!(
            query_aggregate(&[chunk_a.clone(), chunk_b], &loci, &libs, &opts),
            Err(NascaError::InvalidInput(_))
        ));
        assert!(matches!(
            query_aggregate(from_ref(&chunk_a), &loci, &[libs[0], libs[0]], &opts),
            Err(NascaError::InvalidInput(_))
        ));
        assert!(matches!(
            query_aggregate(
                from_ref(&chunk_a),
                &loci,
                &libs,
                &QueryOptions {
                    batch_size: 0,
                    ..opts.clone()
                }
            ),
            Err(NascaError::InvalidInput(_))
        ));
        assert!(matches!(
            query_aggregate(
                from_ref(&chunk_a),
                &loci,
                &libs,
                &QueryOptions {
                    max_runs_fraction: Some(1.5),
                    ..opts.clone()
                }
            ),
            Err(NascaError::InvalidInput(_))
        ));
        assert!(matches!(
            query_aggregate(
                from_ref(&chunk_a),
                &loci,
                &libs,
                &QueryOptions {
                    max_kmer_cpm: Some(-1.0),
                    ..opts.clone()
                }
            ),
            Err(NascaError::InvalidInput(_))
        ));
        let mut bad_mask_locus = make_raw_locus(k1, 20, true, false);
        bad_mask_locus.plus_masked = Some(vec![false, false]); // wrong length (expected 1)
        assert!(matches!(
            query_aggregate(from_ref(&chunk_a), &[bad_mask_locus], &libs, &opts),
            Err(NascaError::InvalidInput(_))
        ));
        let mut bad_span_locus = make_raw_locus(k1, 20, true, false);
        bad_span_locus.plus_end = 25; // > seq.len()
        assert!(matches!(
            query_aggregate(from_ref(&chunk_a), &[bad_span_locus], &libs, &opts),
            Err(NascaError::InvalidInput(_))
        ));
    }

    #[test]
    fn query_time_mask_in_profile_minus_masked_and_k32() {
        let dir = tempdir().unwrap();

        // 1. Query-time masking on + strand while - strand survives at exact same pos, plus minus_masked.
        let chunk20 = dir.path().join("qmask20.nsc");
        let seq_both = b"CCGGAATTCCGGAATTCCGAGGCCAATTGGCCAATTGGC"; // 39 bp: at p=19, + and - both exist
        let k_plus = encode_kmer(&seq_both[19..39], 20).unwrap();
        let k_minus = revcomp_kmer(encode_kmer(&seq_both[0..20], 20).unwrap(), 20);

        // k_plus exceeds max_kmer_cpm in signal lib 1; k_minus stays below threshold.
        write_chunk(
            &chunk20,
            20,
            &[
                (1, vec![(k_plus, 800), (k_minus, 10)]),
                (2, vec![(k_plus, 5)]),
            ],
        )
        .unwrap();

        let libs = vec![
            ActiveLibrary {
                library_id: 1,
                effective_reads: 1_000,
                is_signal: true,
            },
            ActiveLibrary {
                library_id: 2,
                effective_reads: 1_000,
                is_signal: true,
            },
        ];

        let locus_qmask = QueryLocus {
            sequence: seq_both.to_vec(),
            plus_start: 19,
            plus_end: 20,
            minus_start: 19,
            minus_end: 20,
            plus_masked: None,
            minus_masked: None,
            query_plus: true,
            query_minus: true,
        };
        // Second locus masks `-` explicitly via `minus_masked` while `+` survives if below threshold:
        let locus_mmask = QueryLocus {
            sequence: seq_both.to_vec(),
            plus_start: 19,
            plus_end: 20,
            minus_start: 19,
            minus_end: 20,
            plus_masked: None,
            minus_masked: Some(vec![true]),
            query_plus: true,
            query_minus: true,
        };

        let opts = QueryOptions {
            k: 20,
            max_kmer_cpm: Some(500_000.0), // 800/1000*1e6 = 800k > 500k -> masks k_plus
            ..Default::default()
        };
        let agg = query_aggregate(
            from_ref(&chunk20),
            &[locus_qmask.clone(), locus_mmask],
            &libs,
            &opts,
        )
        .unwrap();
        assert_eq!(
            agg.diags,
            vec![
                LocusDiag {
                    locus_len: 1,
                    n_kmers_total: 2,
                    n_kmers_masked: 1, // k_plus masked at query time
                    n_kmers_hit_any: 1,
                },
                LocusDiag {
                    locus_len: 1,
                    n_kmers_total: 2,
                    n_kmers_masked: 2, // k_minus pre-masked + k_plus query-masked
                    n_kmers_hit_any: 0,
                },
            ]
        );
        assert_eq!(triplet_vec(&agg.minus), vec![(0, 0, 10)]);
        assert!(agg.plus.vals.is_empty());

        let prof = query_profile(&[chunk20], &[locus_qmask], &libs, &opts).unwrap();
        assert_eq!(
            prof,
            vec![ProfilePoint {
                locus_idx: 0,
                pos: 0,
                library_idx: 0,
                plus_count: 0,
                minus_count: 10,
                locus_multiplicity_plus: 0,
                locus_multiplicity_minus: 1,
                is_masked_plus: true,
                is_masked_minus: false,
            }]
        );

        // 2. Non-default k=32 end-to-end check.
        let chunk32 = dir.path().join("k32.nsc");
        let seq32 = b"ACGTACGTATCGATCGATCGTTGGCCAATTCG"; // 32 bp
        let code32 = encode_kmer(seq32, 32).unwrap();
        let rc32 = revcomp_kmer(code32, 32);
        assert_ne!(code32, rc32);
        write_chunk(&chunk32, 32, &[(1, vec![(code32, 42), (rc32, 7)])]).unwrap();

        let locus32 = make_raw_locus(seq32, 32, true, true);
        let opts32 = QueryOptions {
            k: 32,
            ..Default::default()
        };
        let agg32 =
            query_aggregate(from_ref(&chunk32), from_ref(&locus32), &libs[..1], &opts32).unwrap();
        assert_eq!(
            agg32.diags,
            vec![LocusDiag {
                locus_len: 32,
                n_kmers_total: 2,
                n_kmers_masked: 0,
                n_kmers_hit_any: 2,
            }]
        );
        assert_eq!(triplet_vec(&agg32.plus), vec![(0, 0, 42)]);
        assert_eq!(triplet_vec(&agg32.minus), vec![(0, 0, 7)]);
        assert_eq!(triplet_vec(&agg32.total), vec![(0, 0, 49)]);

        let prof32 = query_profile(&[chunk32], &[locus32], &libs[..1], &opts32).unwrap();
        assert_eq!(prof32.len(), 2);
        assert_eq!(prof32[0].pos, 0);
        assert_eq!(prof32[0].plus_count, 42);
        assert_eq!(prof32[1].pos, 31);
        assert_eq!(prof32[1].minus_count, 7);
    }

    #[test]
    fn edge_validation_zero_signal_empty_span_and_boundary_masked_invalid() {
        let dir = tempdir().unwrap();
        let chunk_path = dir.path().join("edge.nsc");

        let k_fwd = b"ACGTACGTATCGATCGATCG"; // 20 bp
        let c_fwd = encode_kmer(k_fwd, 20).unwrap();
        let c_rev = revcomp_kmer(c_fwd, 20);
        assert_ne!(c_fwd, c_rev);
        write_chunk(&chunk_path, 20, &[(1, vec![(c_fwd, 15), (c_rev, 9)])]).unwrap();

        // 1. n_signal_runs == 0 with max_runs_fraction & max_kmer_cpm enabled -> controls NOT masked!
        let ctrl_only_libs = vec![ActiveLibrary {
            library_id: 1,
            effective_reads: 100,
            is_signal: false,
        }];
        let opts_filters = QueryOptions {
            k: 20,
            max_runs_fraction: Some(0.0),
            max_kmer_cpm: Some(0.0),
            ..Default::default()
        };
        let locus_basic = make_raw_locus(k_fwd, 20, true, false);
        let agg_ctrl = query_aggregate(
            from_ref(&chunk_path),
            from_ref(&locus_basic),
            &ctrl_only_libs,
            &opts_filters,
        )
        .unwrap();
        assert_eq!(agg_ctrl.diags[0].n_kmers_masked, 0);
        assert_eq!(agg_ctrl.diags[0].n_kmers_hit_any, 1);
        assert_eq!(triplet_vec(&agg_ctrl.total), vec![(0, 0, 15)]);

        // 2. NaN / negative float option validation.
        for bad_opts in [
            QueryOptions {
                max_runs_fraction: Some(f64::NAN),
                ..Default::default()
            },
            QueryOptions {
                max_runs_fraction: Some(-0.01),
                ..Default::default()
            },
            QueryOptions {
                max_kmer_cpm: Some(f64::NAN),
                ..Default::default()
            },
            QueryOptions {
                mask_low_complexity: true,
                dust_threshold: f64::NAN,
                ..Default::default()
            },
        ] {
            assert!(matches!(
                query_aggregate(
                    from_ref(&chunk_path),
                    from_ref(&locus_basic),
                    &ctrl_only_libs,
                    &bad_opts
                ),
                Err(NascaError::InvalidInput(_))
            ));
        }
        // dust_threshold = NaN with mask_low_complexity = false is allowed.
        assert!(query_aggregate(
            from_ref(&chunk_path),
            from_ref(&locus_basic),
            &ctrl_only_libs,
            &QueryOptions {
                mask_low_complexity: false,
                dust_threshold: f64::NAN,
                ..Default::default()
            }
        )
        .is_ok());

        // 3. Invalid minus_start > minus_end, minus_end > seq_len, plus_start > plus_end, minus_masked len.
        let base_opts = QueryOptions::default();
        let bad_loci = [
            QueryLocus {
                sequence: k_fwd.to_vec(),
                plus_start: 5,
                plus_end: 4,
                minus_start: 0,
                minus_end: 0,
                plus_masked: None,
                minus_masked: None,
                query_plus: true,
                query_minus: false,
            },
            QueryLocus {
                sequence: k_fwd.to_vec(),
                plus_start: 0,
                plus_end: 0,
                minus_start: 10,
                minus_end: 9,
                plus_masked: None,
                minus_masked: None,
                query_plus: false,
                query_minus: true,
            },
            QueryLocus {
                sequence: k_fwd.to_vec(),
                plus_start: 0,
                plus_end: 0,
                minus_start: 19,
                minus_end: 21,
                plus_masked: None,
                minus_masked: None,
                query_plus: false,
                query_minus: true,
            },
            QueryLocus {
                sequence: k_fwd.to_vec(),
                plus_start: 0,
                plus_end: 1,
                minus_start: 19,
                minus_end: 20,
                plus_masked: None,
                minus_masked: Some(vec![false, true]), // expected len 1
                query_plus: true,
                query_minus: true,
            },
        ];
        for bad in &bad_loci {
            assert!(matches!(
                query_aggregate(
                    from_ref(&chunk_path),
                    from_ref(bad),
                    &ctrl_only_libs,
                    &base_opts
                ),
                Err(NascaError::InvalidInput(_))
            ));
        }

        // 4. Empty-span locus (`query_plus = false && query_minus = false`) in aggregate & profile.
        let empty_span = QueryLocus {
            sequence: k_fwd.to_vec(),
            plus_start: 0,
            plus_end: 1,
            minus_start: 19,
            minus_end: 20,
            plus_masked: None,
            minus_masked: None,
            query_plus: false,
            query_minus: false,
        };
        let agg_empty = query_aggregate(
            from_ref(&chunk_path),
            from_ref(&empty_span),
            &ctrl_only_libs,
            &base_opts,
        )
        .unwrap();
        assert_eq!(agg_empty.diags, vec![LocusDiag::default()]);
        assert!(agg_empty.total.vals.is_empty());
        assert!(query_profile(
            from_ref(&chunk_path),
            from_ref(&empty_span),
            &ctrl_only_libs,
            &base_opts
        )
        .unwrap()
        .is_empty());

        // 5. StrandVisit::MaskedInvalid at contig boundaries:
        //    - At p=0 on a 20-bp sequence: `+` is valid (hits c_fwd=15), `-` has p < k-1 (invalid) with minus_masked=true!
        //    - At p=19 on a 20-bp sequence: `-` is valid (hits c_rev=9), `+` has p + k > len (invalid) with plus_masked=true!
        let mut pmask = vec![false; 20];
        pmask[19] = true; // p=19 has p+20 > 20 -> MaskedInvalid on +
        let mut mmask = vec![false; 20];
        mmask[0] = true; // p=0 has p+1 < 20 -> MaskedInvalid on -
        let boundary_locus = QueryLocus {
            sequence: k_fwd.to_vec(),
            plus_start: 0,
            plus_end: 20,
            minus_start: 0,
            minus_end: 20,
            plus_masked: Some(pmask),
            minus_masked: Some(mmask),
            query_plus: true,
            query_minus: true,
        };
        let prof_b = query_profile(
            from_ref(&chunk_path),
            from_ref(&boundary_locus),
            &ctrl_only_libs,
            &base_opts,
        )
        .unwrap();
        assert_eq!(
            prof_b,
            vec![
                ProfilePoint {
                    locus_idx: 0,
                    pos: 0,
                    library_idx: 0,
                    plus_count: 15,
                    minus_count: 0,
                    locus_multiplicity_plus: 1,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: true,
                },
                ProfilePoint {
                    locus_idx: 0,
                    pos: 19,
                    library_idx: 0,
                    plus_count: 0,
                    minus_count: 9,
                    locus_multiplicity_plus: 0,
                    locus_multiplicity_minus: 1,
                    is_masked_plus: true,
                    is_masked_minus: false,
                },
            ]
        );
    }

    #[test]
    fn extract_bed_loci_from_plain_and_gz_fasta_with_nmap_and_softmask() {
        use std::fs::{self, File};
        use std::io::Write;

        use flate2::write::GzEncoder;
        use flate2::Compression;

        use crate::mappability::{build_mappability, MappabilityReader};

        let dir = tempdir().unwrap();
        let kmer_u = "ACGTTCGAGCATCGATCGTA"; // 20 bp unique
        let kmer_r = "GCTAGCTAGCATGCATGCTA"; // 20 bp repeated
        let kmer_s = "cgatcgatcgtagctagcta"; // 20 bp softmasked
        let chr1 = format!(
            "{}{kmer_u}{}{kmer_r}{}{kmer_s}{}",
            "A".repeat(25),
            "C".repeat(15),
            "G".repeat(15),
            "T".repeat(25)
        );
        let chr2 = format!("{}{kmer_r}{}", "T".repeat(20), "A".repeat(20));
        let chr_unused = "ACGT".repeat(30);
        let fasta_text =
            format!(">chr1 primary\n{chr1}\n>chr2\n{chr2}\n>chrUnused\n{chr_unused}\n");

        let plain_fa = dir.path().join("genome.fa");
        let gz_fa = dir.path().join("genome.fa.gz");
        fs::write(&plain_fa, &fasta_text).unwrap();
        {
            let f = File::create(&gz_fa).unwrap();
            let mut enc = GzEncoder::new(f, Compression::default());
            enc.write_all(fasta_text.as_bytes()).unwrap();
            enc.finish().unwrap();
        }

        let nmap_path = dir.path().join("genome.k20.nmap");
        build_mappability(&plain_fa, 20, &nmap_path, None).unwrap();
        let nmap = MappabilityReader::open(&nmap_path).unwrap();

        let soft_start = (25 + 20 + 15 + 20 + 15) as u64;
        let intervals = vec![
            BedInterval {
                chrom: "chr1".into(),
                start: 25,
                end: 26,
                query_plus: true,
                query_minus: false,
            },
            BedInterval {
                chrom: "chr1".into(),
                start: 60,
                end: 61,
                query_plus: true,
                query_minus: true,
            },
            BedInterval {
                chrom: "chr1".into(),
                start: soft_start,
                end: soft_start + 1,
                query_plus: true,
                query_minus: false,
            },
        ];

        let loci_plain =
            extract_bed_loci_from_fasta(&plain_fa, &intervals, 20, Some(&nmap), true).unwrap();
        let loci_gz =
            extract_bed_loci_from_fasta(&gz_fa, &intervals, 20, Some(&nmap), true).unwrap();
        assert_eq!(loci_plain, loci_gz);
        assert_eq!(loci_plain.len(), 3);
        // Unique peak: unmasked on +, minus_masked is None (query_minus=false).
        assert_eq!(loci_plain[0].plus_masked, Some(vec![false]));
        assert_eq!(loci_plain[0].minus_masked, None);
        // Repeated peak: masked by .nmap on +.
        assert_eq!(loci_plain[1].plus_masked, Some(vec![true]));
        // Softmasked peak: masked by softmask on +.
        assert_eq!(loci_plain[2].plus_masked, Some(vec![true]));

        // Empty intervals still validate contigs against .nmap.
        assert!(
            extract_bed_loci_from_fasta(&gz_fa, &[], 20, Some(&nmap), false)
                .unwrap()
                .is_empty()
        );
        let wrong_fa = dir.path().join("wrong.fa");
        fs::write(&wrong_fa, ">chrOther\nACGTACGTACGTACGTACGT\n").unwrap();
        assert!(matches!(
            extract_bed_loci_from_fasta(&wrong_fa, &[], 20, Some(&nmap), false),
            Err(NascaError::ContigMismatch(_))
        ));

        // Missing BED chrom & out-of-bounds BED interval & malformed FASTA.
        assert!(matches!(
            extract_bed_loci_from_fasta(
                &plain_fa,
                &[BedInterval {
                    chrom: "chrMissing".into(),
                    start: 0,
                    end: 1,
                    query_plus: true,
                    query_minus: false
                }],
                20,
                None,
                false
            ),
            Err(NascaError::ContigMismatch(_))
        ));
        assert!(matches!(
            extract_bed_loci_from_fasta(
                &plain_fa,
                &[BedInterval {
                    chrom: "chr2".into(),
                    start: 0,
                    end: 10_000,
                    query_plus: true,
                    query_minus: false
                }],
                20,
                None,
                false
            ),
            Err(NascaError::InvalidInput(_))
        ));
        let bad_fa = dir.path().join("bad.fa");
        fs::write(&bad_fa, "NO_HEADER\nACGT\n").unwrap();
        assert!(matches!(
            extract_bed_loci_from_fasta(&bad_fa, &[], 20, None, false),
            Err(NascaError::InvalidInput(_))
        ));
    }

    #[test]
    fn k16_end_to_end_aggregate_and_profile_with_nmap_and_softmask() {
        use std::fs;

        use crate::chunk::write_chunk;
        use crate::kmer::{encode_kmer, revcomp_kmer};
        use crate::mappability::{build_mappability, MappabilityReader};

        let dir = tempdir().unwrap();
        let k = 16u8;
        let kmer_plus = b"ACGTTCGAGCATCGAT"; // 16 bp unique
        let kmer_minus_fwd = b"GCTAGCATGCATGCTA"; // 16 bp unique; minus strand queries its RC
        let kmer_soft = b"cgatcgatcgtagcta"; // 16 bp lowercase
        let chr1 = format!(
            "{}{}{}{}{}{}{}",
            "A".repeat(20),
            std::str::from_utf8(kmer_plus).unwrap(),
            "C".repeat(16),
            std::str::from_utf8(kmer_minus_fwd).unwrap(),
            "G".repeat(16),
            std::str::from_utf8(kmer_soft).unwrap(),
            "T".repeat(20)
        );
        let fa_path = dir.path().join("k16.fa");
        fs::write(&fa_path, format!(">chr1\n{chr1}\n")).unwrap();

        let nmap_path = dir.path().join("k16.nmap");
        build_mappability(&fa_path, k, &nmap_path, None).unwrap();
        let nmap = MappabilityReader::open(&nmap_path).unwrap();

        let code_p = encode_kmer(kmer_plus, k).unwrap();
        let code_m = revcomp_kmer(encode_kmer(kmer_minus_fwd, k).unwrap(), k);
        let code_s = encode_kmer(kmer_soft, k).unwrap();
        let chunk_path = dir.path().join("k16.nsc");
        let mut entries = vec![(code_p, 11u32), (code_m, 7u32), (code_s, 19u32)];
        entries.sort_unstable_by_key(|&(c, _)| c);
        write_chunk(&chunk_path, k, &[(1, entries)]).unwrap();

        let plus_pos = 20u64;
        let minus_tss = (20 + 16 + 16 + 16 - 1) as u64; // last base of kmer_minus_fwd
        let soft_pos = (20 + 16 + 16 + 16 + 16) as u64;
        let intervals = vec![
            BedInterval {
                chrom: "chr1".into(),
                start: plus_pos,
                end: plus_pos + 1,
                query_plus: true,
                query_minus: false,
            },
            BedInterval {
                chrom: "chr1".into(),
                start: minus_tss,
                end: minus_tss + 1,
                query_plus: false,
                query_minus: true,
            },
            BedInterval {
                chrom: "chr1".into(),
                start: soft_pos,
                end: soft_pos + 1,
                query_plus: true,
                query_minus: false,
            },
        ];

        let loci = extract_bed_loci_from_fasta(&fa_path, &intervals, k, Some(&nmap), true).unwrap();
        let libs = vec![ActiveLibrary {
            library_id: 1,
            effective_reads: 1_000_000,
            is_signal: true,
        }];
        let opts = QueryOptions {
            k,
            mask_low_complexity: false,
            ..Default::default()
        };

        let agg = query_aggregate(from_ref(&chunk_path), &loci, &libs, &opts).unwrap();
        assert_eq!(agg.plus.rows, vec![0]);
        assert_eq!(agg.plus.cols, vec![0]);
        assert_eq!(agg.plus.vals, vec![11]);
        assert_eq!(agg.minus.rows, vec![0]);
        assert_eq!(agg.minus.cols, vec![1]);
        assert_eq!(agg.minus.vals, vec![7]);
        assert_eq!(agg.total.rows, vec![0, 0]);
        assert_eq!(agg.total.cols, vec![0, 1]);
        assert_eq!(agg.total.vals, vec![11, 7]);
        assert_eq!(agg.diags[2].n_kmers_masked, 1);
        assert_eq!(agg.diags[2].n_kmers_hit_any, 0);

        let prof = query_profile(from_ref(&chunk_path), &loci, &libs, &opts).unwrap();
        assert_eq!(
            prof,
            vec![
                ProfilePoint {
                    locus_idx: 0,
                    pos: 0,
                    library_idx: 0,
                    plus_count: 11,
                    minus_count: 0,
                    locus_multiplicity_plus: 1,
                    locus_multiplicity_minus: 0,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
                ProfilePoint {
                    locus_idx: 1,
                    pos: 0,
                    library_idx: 0,
                    plus_count: 0,
                    minus_count: 7,
                    locus_multiplicity_plus: 0,
                    locus_multiplicity_minus: 1,
                    is_masked_plus: false,
                    is_masked_minus: false,
                },
            ]
        );
    }

    #[test]
    fn apply_softmask_to_locus_boundaries_or_semantics_and_errors() {
        // Sequence: 20 uppercase + 1 lowercase 'a' at index 20 + 20 uppercase = 41 bp.
        let mut seq = vec![b'A'; 41];
        seq[20] = b'a';

        // Plus k-mers of length 20 overlapping index 20 are starts p in [1..=20]; p=0 and p=21 do not overlap.
        // Minus k-mers of length 20 overlapping index 20 are ends m in [20..=39]; m=19 and m=40 do not overlap.
        let mut locus = QueryLocus {
            sequence: seq,
            plus_start: 0,
            plus_end: 22,
            minus_start: 19,
            minus_end: 41,
            plus_masked: Some({
                let mut m = vec![false; 22];
                m[0] = true; // pre-existing mask must be preserved via OR
                m
            }),
            minus_masked: None,
            query_plus: true,
            query_minus: true,
        };
        apply_softmask_to_locus(&mut locus, 20).unwrap();

        let pm = locus.plus_masked.as_ref().unwrap();
        assert!(pm[0], "pre-existing plus mask bit must be preserved");
        for (i, &flag) in pm.iter().enumerate().take(21).skip(1) {
            assert!(flag, "plus pos {i} overlaps lowercase index 20");
        }
        assert!(!pm[21], "plus pos 21 starts after lowercase index 20");

        let mm = locus.minus_masked.as_ref().unwrap();
        assert!(!mm[0], "minus pos 19 ends before lowercase index 20");
        for (i, &flag) in mm.iter().enumerate().take(21).skip(1) {
            assert!(flag, "minus pos {} overlaps lowercase index 20", 19 + i);
        }
        assert!(!mm[21], "minus pos 40 starts after lowercase index 20");

        // Lowercase 'n' is not treated as softmasked a/c/g/t; disabled strands leave masks untouched.
        let mut n_locus = QueryLocus {
            sequence: b"ACGTACGTACGTACGTACnT".to_vec(),
            plus_start: 0,
            plus_end: 1,
            minus_start: 19,
            minus_end: 20,
            plus_masked: None,
            minus_masked: None,
            query_plus: true,
            query_minus: true,
        };
        apply_softmask_to_locus(&mut n_locus, 20).unwrap();
        assert_eq!(n_locus.plus_masked, Some(vec![false]));
        assert_eq!(n_locus.minus_masked, Some(vec![false]));

        let mut inactive = QueryLocus {
            sequence: b"acgtacgtacgtacgtacgt".to_vec(),
            plus_start: 0,
            plus_end: 1,
            minus_start: 19,
            minus_end: 20,
            plus_masked: None,
            minus_masked: None,
            query_plus: false,
            query_minus: false,
        };
        apply_softmask_to_locus(&mut inactive, 20).unwrap();
        assert_eq!(inactive.plus_masked, None);
        assert_eq!(inactive.minus_masked, None);

        // Error checks: invalid k, out-of-bounds spans, mismatched existing masks.
        assert!(matches!(
            apply_softmask_to_locus(&mut n_locus, 15),
            Err(NascaError::InvalidK(_))
        ));
        let mut bad_range = QueryLocus {
            sequence: b"ACGT".to_vec(),
            plus_start: 3,
            plus_end: 2,
            minus_start: 0,
            minus_end: 0,
            plus_masked: None,
            minus_masked: None,
            query_plus: true,
            query_minus: false,
        };
        assert!(matches!(
            apply_softmask_to_locus(&mut bad_range, 20),
            Err(NascaError::InvalidInput(_))
        ));
        let mut bad_mask = QueryLocus {
            sequence: b"acgtacgtacgtacgtacgt".to_vec(),
            plus_start: 0,
            plus_end: 1,
            minus_start: 19,
            minus_end: 20,
            plus_masked: Some(vec![false, false]),
            minus_masked: None,
            query_plus: true,
            query_minus: false,
        };
        assert!(matches!(
            apply_softmask_to_locus(&mut bad_mask, 20),
            Err(NascaError::InvalidInput(_))
        ));
    }

    #[test]
    fn profile_locus_multiplicity_saturates_at_u16_max() {
        use crate::chunk::write_chunk;
        use crate::kmer::encode_kmer;

        let dir = tempdir().unwrap();
        let k = 20u8;
        let repeats = (u16::MAX as usize) + 5; // 65,540 > u16::MAX
        let mut seq = Vec::with_capacity(repeats * 4 + 16);
        for _ in 0..repeats {
            seq.extend_from_slice(b"ACGT");
        }
        seq.extend_from_slice(b"ACGTACGTACGTACGT");

        let target_kmer = encode_kmer(b"ACGTACGTACGTACGTACGT", k).unwrap();
        let chunk_path = dir.path().join("mult_sat.nsc");
        write_chunk(&chunk_path, k, &[(1, vec![(target_kmer, 3)])]).unwrap();

        let locus = QueryLocus {
            sequence: seq,
            plus_start: 0,
            plus_end: repeats * 4,
            minus_start: 0,
            minus_end: 0,
            plus_masked: None,
            minus_masked: None,
            query_plus: true,
            query_minus: false,
        };
        let libs = vec![ActiveLibrary {
            library_id: 1,
            effective_reads: 1_000_000,
            is_signal: true,
        }];
        let opts = QueryOptions {
            k,
            mask_low_complexity: false,
            ..Default::default()
        };

        let prof = query_profile(from_ref(&chunk_path), from_ref(&locus), &libs, &opts).unwrap();
        assert_eq!(prof.len(), repeats);
        assert_eq!(prof[0].locus_multiplicity_plus, u16::MAX);
        assert_eq!(prof.last().unwrap().locus_multiplicity_plus, u16::MAX);
        assert_eq!(prof[0].plus_count, 3);
    }

    #[test]
    fn dust_threshold_boundary_strict_gt_and_nan_validation() {
        use crate::chunk::write_chunk;
        use crate::kmer::{dust_score, encode_kmer, revcomp_kmer};

        let dir = tempdir().unwrap();
        let k = 20u8;
        let seq = b"ACGTACGTACGTACGTACGT"; // periodic 4-mer: non-homopolymer, dust_score = 32/17
        let exact_dust = dust_score(seq);
        assert!(exact_dust > 1.0);

        let code_p = encode_kmer(seq, k).unwrap();
        let code_m = revcomp_kmer(code_p, k);
        assert_eq!(code_p, code_m); // palindrome: same code on both strands

        let chunk_path = dir.path().join("dust_boundary.nsc");
        write_chunk(&chunk_path, k, &[(1, vec![(code_p, 13)])]).unwrap();

        let locus = QueryLocus {
            sequence: seq.to_vec(),
            plus_start: 0,
            plus_end: 1,
            minus_start: 19,
            minus_end: 20,
            plus_masked: None,
            minus_masked: None,
            query_plus: true,
            query_minus: true,
        };
        let libs = vec![ActiveLibrary {
            library_id: 1,
            effective_reads: 1_000_000,
            is_signal: true,
        }];

        // Strict `>`: dust_score == dust_threshold is NOT masked.
        let opts_eq = QueryOptions {
            k,
            mask_low_complexity: true,
            dust_threshold: exact_dust,
            ..Default::default()
        };
        let agg_eq =
            query_aggregate(from_ref(&chunk_path), from_ref(&locus), &libs, &opts_eq).unwrap();
        assert_eq!(agg_eq.diags[0].n_kmers_masked, 0);
        assert_eq!(agg_eq.total.vals, vec![13]);

        // Just below exact_dust: dust_score > dust_threshold IS masked.
        let opts_below = QueryOptions {
            k,
            mask_low_complexity: true,
            dust_threshold: exact_dust - 1e-9,
            ..Default::default()
        };
        let agg_below =
            query_aggregate(from_ref(&chunk_path), from_ref(&locus), &libs, &opts_below).unwrap();
        assert_eq!(agg_below.diags[0].n_kmers_masked, 1);
        assert!(agg_below.total.vals.is_empty());
        let prof_below =
            query_profile(from_ref(&chunk_path), from_ref(&locus), &libs, &opts_below).unwrap();
        assert!(prof_below.is_empty());

        // NaN dust_threshold fails when mask_low_complexity=true, but is ignored when false.
        let opts_nan_on = QueryOptions {
            k,
            mask_low_complexity: true,
            dust_threshold: f64::NAN,
            ..Default::default()
        };
        assert!(matches!(
            query_aggregate(from_ref(&chunk_path), from_ref(&locus), &libs, &opts_nan_on),
            Err(NascaError::InvalidInput(_))
        ));

        let opts_nan_off = QueryOptions {
            k,
            mask_low_complexity: false,
            dust_threshold: f64::NAN,
            ..Default::default()
        };
        let agg_off = query_aggregate(
            from_ref(&chunk_path),
            from_ref(&locus),
            &libs,
            &opts_nan_off,
        )
        .unwrap();
        assert_eq!(agg_off.total.vals, vec![13]);
    }
}
