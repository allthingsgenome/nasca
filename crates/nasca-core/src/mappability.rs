use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Condvar, Mutex};

use memmap2::Mmap;
use rayon::prelude::*;
use xxhash_rust::xxh64::{xxh64, Xxh64};

use crate::io_util::{
    create_sibling_temp_file, finalize_hashed_temp_file, mmap_file_min_len, next_temp_seq,
    parent_or_dot, read_u32_le, read_u64_le, stream_fasta, FastaEvent,
};
use crate::kmer::{validate_k, RollingKmer, MAX_K, MIN_K};
use crate::{NascaError, Result};

pub const NMAP_MAGIC: &[u8; 8] = b"NMAP0001";
pub const NMAP_VERSION: u16 = 1;

const FIXED_HEADER_SIZE: usize = 64;
const CHECKSUM_SIZE: usize = 8;
const MIN_CONTIG_RECORD_BYTES: usize = 4 + 1 + 8 + 8;
const NUM_BUCKETS: usize = 256;
const SUB_BITS: u32 = 13;
const NUM_SUB_BUCKETS: usize = 1 << SUB_BITS;
const BUCKET_BUF_BYTES: usize = 256 * 1024;
const BUCKET_SORT_SOFT_MEM_BUDGET_BYTES: u64 = 2 * 1024 * 1024 * 1024;
const PASS2_BATCH_BASES: usize = 64 * 1024 * 1024;
const PASS2_SUB_CHUNK_BASES: usize = 1024 * 1024;
const IO_BUF_BYTES: usize = 256 * 1024;

/// Per-contig metadata recorded in a `.nmap` mappability sidecar header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContigInfo {
    pub name: String,
    pub length: u64,
    pub bit_offset: u64,
}

/// Header metadata stored in a `.nmap` reference-genome mappability sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NmapHeader {
    pub version: u16,
    pub k: u8,
    pub contigs: Vec<ContigInfo>,
    pub contig_digest_xxh64: u64,
    pub total_bases: u64,
    pub unique_plus: u64,
    pub unique_minus: u64,
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new_in(base_dir: &Path) -> Result<Self> {
        fs::create_dir_all(base_dir)?;
        let pid = std::process::id();
        for _ in 0..64 {
            let seq = next_temp_seq();
            let dir_path = base_dir.join(format!(".nasca_nmap_{pid}_{seq}"));
            match fs::create_dir(&dir_path) {
                Ok(()) => return Ok(Self { path: dir_path }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(NascaError::Io(e)),
            }
        }
        Err(NascaError::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "failed to allocate unique temporary bucket directory",
        )))
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn compute_contig_digest<'a, I>(contigs: I) -> u64
where
    I: IntoIterator<Item = (&'a str, u64)>,
{
    let mut hasher = Xxh64::new(0);
    for (name, length) in contigs {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&length.to_le_bytes());
    }
    hasher.digest()
}

fn encode_fixed_header(
    h: &NmapHeader,
    payload_offset: u64,
    payload_bytes: u64,
) -> Result<[u8; FIXED_HEADER_SIZE]> {
    let n_contigs = u32::try_from(h.contigs.len())
        .map_err(|_| NascaError::InvalidInput("contig count exceeds u32::MAX".into()))?;
    let mut buf = [0u8; FIXED_HEADER_SIZE];
    buf[0..8].copy_from_slice(NMAP_MAGIC);
    buf[8..10].copy_from_slice(&h.version.to_le_bytes());
    buf[10] = h.k;
    buf[11] = 0;
    buf[12..16].copy_from_slice(&n_contigs.to_le_bytes());
    buf[16..24].copy_from_slice(&h.contig_digest_xxh64.to_le_bytes());
    buf[24..32].copy_from_slice(&h.total_bases.to_le_bytes());
    buf[32..40].copy_from_slice(&h.unique_plus.to_le_bytes());
    buf[40..48].copy_from_slice(&h.unique_minus.to_le_bytes());
    buf[48..56].copy_from_slice(&payload_offset.to_le_bytes());
    buf[56..64].copy_from_slice(&payload_bytes.to_le_bytes());
    Ok(buf)
}

fn encode_contig_table(contigs: &[ContigInfo]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    for c in contigs {
        let name_bytes = c.name.as_bytes();
        let name_len = u32::try_from(name_bytes.len()).map_err(|_| {
            NascaError::InvalidInput(format!("contig name '{}' exceeds u32::MAX bytes", c.name))
        })?;
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&c.length.to_le_bytes());
        out.extend_from_slice(&c.bit_offset.to_le_bytes());
    }
    Ok(out)
}

trait FastaVisitor {
    fn start_contig(&mut self, name: &str) -> Result<()>;
    fn visit_base(&mut self, pos: u64, kmers: Option<(u64, u64)>) -> Result<()>;
    fn finish_contig(&mut self, name: &str, length: u64) -> Result<()>;
}

fn scan_fasta<V: FastaVisitor>(fasta_path: &Path, k: u8, visitor: &mut V) -> Result<()> {
    let mut current_len: u64 = 0;
    let mut rolling = RollingKmer::new(k);

    stream_fasta(fasta_path, IO_BUF_BYTES, NascaError::Format, |event| {
        match event {
            FastaEvent::StartContig(name) => {
                current_len = 0;
                rolling.reset();
                visitor.start_contig(name)?;
            }
            FastaEvent::SeqLine(trimmed) => {
                for &byte in trimmed {
                    if byte.is_ascii_whitespace() {
                        continue;
                    }
                    let kmers = rolling.push(byte);
                    visitor.visit_base(current_len, kmers)?;
                    current_len = current_len.checked_add(1).ok_or_else(|| {
                        NascaError::Format("contig length exceeds u64::MAX".into())
                    })?;
                }
            }
            FastaEvent::EndContig(name) => {
                visitor.finish_contig(&name, current_len)?;
            }
        }
        Ok(())
    })
}

#[inline]
fn bucket_index(code: u64, bucket_shift: u32) -> usize {
    ((code >> bucket_shift) as usize) & (NUM_BUCKETS - 1)
}

struct BucketWriters {
    dir: PathBuf,
    bufs: Vec<Vec<u8>>,
    bucket_shift: u32,
}

impl BucketWriters {
    fn new(dir: &Path, k: u8) -> Self {
        Self {
            dir: dir.to_path_buf(),
            bufs: vec![Vec::new(); NUM_BUCKETS],
            bucket_shift: 2 * u32::from(k) - 8,
        }
    }

    fn flush_bucket(dir: &Path, bucket: usize, buf: &mut Vec<u8>) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let path = dir.join(format!("bucket_{bucket:03}.bin"));
        let mut file = OpenOptions::new().create(true).append(true).open(&path)?;
        file.write_all(buf)?;
        buf.clear();
        Ok(())
    }

    #[inline]
    fn push(&mut self, code: u64) -> Result<()> {
        let bucket = bucket_index(code, self.bucket_shift);
        let buf = &mut self.bufs[bucket];
        buf.extend_from_slice(&code.to_le_bytes());
        if buf.len() >= BUCKET_BUF_BYTES {
            Self::flush_bucket(&self.dir, bucket, buf)?;
        }
        Ok(())
    }

    fn flush_all(mut self) -> Result<()> {
        for (bucket, buf) in self.bufs.iter_mut().enumerate() {
            Self::flush_bucket(&self.dir, bucket, buf)?;
        }
        Ok(())
    }
}

struct Pass1Visitor {
    contigs: Vec<(String, u64)>,
    writers: BucketWriters,
}

impl FastaVisitor for Pass1Visitor {
    fn start_contig(&mut self, _name: &str) -> Result<()> {
        Ok(())
    }

    #[inline]
    fn visit_base(&mut self, _pos: u64, kmers: Option<(u64, u64)>) -> Result<()> {
        if let Some((fwd, rev)) = kmers {
            self.writers.push(fwd)?;
            self.writers.push(rev)?;
        }
        Ok(())
    }

    fn finish_contig(&mut self, name: &str, length: u64) -> Result<()> {
        self.contigs.push((name.to_string(), length));
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct BucketSortStats {
    #[cfg_attr(not(test), allow(dead_code))]
    peak_in_flight_multi_worker: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    ran_solo_over_budget: bool,
}

#[derive(Debug, Default)]
struct BudgetState {
    in_flight_bytes: u64,
    active_workers: usize,
    stats: BucketSortStats,
}

struct MemoryBudget {
    soft_limit_bytes: u64,
    state: Mutex<BudgetState>,
    cv: Condvar,
}

impl MemoryBudget {
    fn new(soft_limit_bytes: u64) -> Self {
        Self {
            soft_limit_bytes,
            state: Mutex::new(BudgetState::default()),
            cv: Condvar::new(),
        }
    }

    fn acquire(&self, needed_bytes: u64) -> BudgetPermit<'_> {
        let mut st = self.state.lock().unwrap();
        loop {
            let projected = st.in_flight_bytes.saturating_add(needed_bytes);
            if st.active_workers == 0 || projected <= self.soft_limit_bytes {
                st.in_flight_bytes = projected;
                st.active_workers += 1;
                if st.active_workers > 1 {
                    st.stats.peak_in_flight_multi_worker =
                        st.stats.peak_in_flight_multi_worker.max(projected);
                } else if projected > self.soft_limit_bytes {
                    st.stats.ran_solo_over_budget = true;
                }
                return BudgetPermit {
                    budget: self,
                    in_flight_bytes: needed_bytes,
                };
            }
            st = self.cv.wait(st).unwrap();
        }
    }

    fn stats(&self) -> BucketSortStats {
        self.state.lock().unwrap().stats
    }
}

struct BudgetPermit<'a> {
    budget: &'a MemoryBudget,
    in_flight_bytes: u64,
}

impl Drop for BudgetPermit<'_> {
    fn drop(&mut self) {
        let mut st = self.budget.state.lock().unwrap();
        st.in_flight_bytes = st.in_flight_bytes.saturating_sub(self.in_flight_bytes);
        st.active_workers -= 1;
        self.budget.cv.notify_all();
    }
}

fn compact_duplicates_in_place(kmers: &mut Vec<u64>) {
    let n = kmers.len();
    let mut read = 0usize;
    let mut write = 0usize;
    while read < n {
        let val = kmers[read];
        let mut next = read + 1;
        while next < n && kmers[next] == val {
            next += 1;
        }
        if next - read >= 2 {
            kmers[write] = val;
            write += 1;
        }
        read = next;
    }
    kmers.truncate(write);
    kmers.shrink_to_fit();
}

fn collect_bucket_duplicates_with_budget(
    bucket_dir: &Path,
    soft_budget_bytes: u64,
) -> Result<(Vec<Vec<u64>>, BucketSortStats)> {
    let mut bucket_jobs: Vec<(usize, PathBuf, u64)> = Vec::with_capacity(NUM_BUCKETS);
    for b in 0..NUM_BUCKETS {
        let path = bucket_dir.join(format!("bucket_{b:03}.bin"));
        let len = match fs::metadata(&path) {
            Ok(meta) => meta.len(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => 0,
            Err(e) => return Err(NascaError::Io(e)),
        };
        if len % 8 != 0 {
            return Err(NascaError::Format(format!(
                "corrupted bucket file {} (length {len} not divisible by 8)",
                path.display()
            )));
        }
        bucket_jobs.push((b, path, len));
    }
    // Sort largest buckets first to avoid rayon tail latency on skewed AT/GC buckets.
    bucket_jobs.sort_unstable_by_key(|a| std::cmp::Reverse(a.2));

    let budget = MemoryBudget::new(soft_budget_bytes);
    let results: Vec<(usize, Vec<u64>)> = bucket_jobs
        .into_par_iter()
        .map(|(b, path, len)| -> Result<(usize, Vec<u64>)> {
            if len == 0 {
                let _ = fs::remove_file(&path);
                return Ok((b, Vec::new()));
            }

            let permit = budget.acquire(len);
            let count = usize::try_from(len / 8)
                .map_err(|_| NascaError::Format("bucket size exceeds usize::MAX".into()))?;
            let mut kmers = Vec::with_capacity(count);
            {
                let mut file = File::open(&path)?;
                let read_buf_len = len.clamp(8, 64 * 1024) as usize;
                let mut buf = vec![0u8; read_buf_len];
                let mut leftover = 0usize;
                loop {
                    let read_n = file.read(&mut buf[leftover..])?;
                    if read_n == 0 {
                        if leftover != 0 {
                            return Err(NascaError::Format(
                                "unexpected EOF in temp bucket file".into(),
                            ));
                        }
                        break;
                    }
                    let valid = leftover + read_n;
                    let full_words = valid / 8;
                    let consumed = full_words * 8;
                    let (chunks, _) = buf[..consumed].as_chunks::<8>();
                    for &chunk in chunks {
                        kmers.push(u64::from_le_bytes(chunk));
                    }
                    leftover = valid - consumed;
                    if leftover > 0 {
                        buf.copy_within(consumed..valid, 0);
                    }
                }
            }
            let _ = fs::remove_file(&path);

            kmers.sort_unstable();
            compact_duplicates_in_place(&mut kmers);
            drop(permit);
            Ok((b, kmers))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut ordered = vec![Vec::new(); NUM_BUCKETS];
    for (b, dups) in results {
        ordered[b] = dups;
    }
    Ok((ordered, budget.stats()))
}

fn collect_bucket_duplicates(bucket_dir: &Path) -> Result<Vec<Vec<u64>>> {
    let (dups, _) =
        collect_bucket_duplicates_with_budget(bucket_dir, BUCKET_SORT_SOFT_MEM_BUDGET_BYTES)?;
    Ok(dups)
}

struct BitPacker<W: Write> {
    writer: W,
    cur_byte: u8,
    phase: u8,
    bases_written: u64,
    bytes_written: u64,
}

impl<W: Write> BitPacker<W> {
    fn new(writer: W) -> Self {
        Self {
            writer,
            cur_byte: 0,
            phase: 0,
            bases_written: 0,
            bytes_written: 0,
        }
    }

    #[inline]
    fn push_base(&mut self, bits: u8) -> Result<()> {
        debug_assert!(bits <= 0b11);
        self.cur_byte |= bits << (self.phase * 2);
        self.phase += 1;
        self.bases_written += 1;
        if self.phase == 4 {
            self.writer.write_all(&[self.cur_byte])?;
            self.bytes_written += 1;
            self.cur_byte = 0;
            self.phase = 0;
        }
        Ok(())
    }

    fn push_slice(&mut self, mut bits_slice: &[u8]) -> Result<()> {
        while self.phase != 0 && !bits_slice.is_empty() {
            self.push_base(bits_slice[0])?;
            bits_slice = &bits_slice[1..];
        }

        let (quads, rem) = bits_slice.as_chunks::<4>();
        if !quads.is_empty() {
            let mut packed = [0u8; 8192];
            for group in quads.chunks(packed.len()) {
                for (dst, &[b0, b1, b2, b3]) in packed.iter_mut().zip(group.iter()) {
                    debug_assert!(b0 <= 0b11 && b1 <= 0b11 && b2 <= 0b11 && b3 <= 0b11);
                    *dst = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
                }
                self.writer.write_all(&packed[..group.len()])?;
                self.bases_written += (group.len() as u64) * 4;
                self.bytes_written += group.len() as u64;
            }
        }

        for &bits in rem {
            self.push_base(bits)?;
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(W, u64, u64)> {
        if self.phase > 0 {
            self.writer.write_all(&[self.cur_byte])?;
            self.bytes_written += 1;
            self.cur_byte = 0;
            self.phase = 0;
        }
        self.writer.flush()?;
        Ok((self.writer, self.bases_written, self.bytes_written))
    }
}

/// Prefix-indexed lookup structure over the 256 sorted duplicate *k*-mer buckets.
///
/// Narrows each binary search from an entire top-8-bit bucket (~1M entries on GRCh38)
/// to a small top-(8 + `SUB_BITS`)-bit sub-slice (~135 entries / ~1 KB, L1/L2 cache resident)
/// while remaining 100% identical to full-bucket binary search.
struct DuplicateIndex {
    bucket_shift: u32,
    sub_shift: u32,
    dups: Vec<Vec<u64>>,
    sub_offsets: Vec<Vec<u32>>,
}

impl DuplicateIndex {
    fn from_dups(dups: Vec<Vec<u64>>, k: u8) -> Result<Self> {
        validate_k(k)?;
        let bucket_shift = 2 * u32::from(k) - 8;
        let sub_shift = 2 * u32::from(k) - (8 + SUB_BITS);
        let sub_offsets: Vec<Vec<u32>> = dups
            .par_iter()
            .map(|list| -> Result<Vec<u32>> {
                u32::try_from(list.len()).map_err(|_| {
                    NascaError::Format("duplicate bucket exceeds u32::MAX entries".into())
                })?;
                let mut offsets = vec![0u32; NUM_SUB_BUCKETS + 1];
                for &code in list {
                    let sub = ((code >> sub_shift) as usize) & (NUM_SUB_BUCKETS - 1);
                    offsets[sub + 1] += 1;
                }
                for i in 1..=NUM_SUB_BUCKETS {
                    offsets[i] += offsets[i - 1];
                }
                Ok(offsets)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            bucket_shift,
            sub_shift,
            dups,
            sub_offsets,
        })
    }

    #[inline]
    fn contains(&self, code: u64) -> bool {
        let bucket = bucket_index(code, self.bucket_shift);
        let sub = ((code >> self.sub_shift) as usize) & (NUM_SUB_BUCKETS - 1);
        let offsets = &self.sub_offsets[bucket];
        let lo = offsets[sub] as usize;
        let hi = offsets[sub + 1] as usize;
        if lo == hi {
            return false;
        }
        self.dups[bucket][lo..hi].binary_search(&code).is_ok()
    }
}

fn eval_pass2_subchunk(
    slice: &[u8],
    left_len: usize,
    target_len: usize,
    k: u8,
    dup_index: &DuplicateIndex,
) -> (Vec<u8>, u64, u64) {
    let mut out = vec![0u8; target_len];
    if target_len == 0 {
        return (out, 0, 0);
    }
    let k_usize = k as usize;
    let target_end = left_len + target_len;
    let mut rolling = RollingKmer::new(k);
    let mut unique_plus = 0u64;
    let mut unique_minus = 0u64;

    for (idx, &byte) in slice.iter().enumerate() {
        if let Some((fwd_code, rev_code)) = rolling.push(byte) {
            let plus_idx = idx + 1 - k_usize;
            if plus_idx >= left_len && plus_idx < target_end && !dup_index.contains(fwd_code) {
                out[plus_idx - left_len] |= 0b01;
                unique_plus += 1;
            }
            if idx >= left_len && idx < target_end && !dup_index.contains(rev_code) {
                out[idx - left_len] |= 0b10;
                unique_minus += 1;
            }
        }
    }

    (out, unique_plus, unique_minus)
}

struct Pass2Writer<'a, W: Write> {
    k: u8,
    sub_chunk_bases: usize,
    dup_index: &'a DuplicateIndex,
    packer: BitPacker<W>,
    unique_plus: u64,
    unique_minus: u64,
}

impl<'a, W: Write> Pass2Writer<'a, W> {
    fn new(k: u8, sub_chunk_bases: usize, dup_index: &'a DuplicateIndex, writer: W) -> Self {
        Self {
            k,
            sub_chunk_bases: sub_chunk_bases.max(1),
            dup_index,
            packer: BitPacker::new(writer),
            unique_plus: 0,
            unique_minus: 0,
        }
    }

    fn flush_batch(
        &mut self,
        contig_buf: &[u8],
        emitted_prefix_len: usize,
        target_len: usize,
    ) -> Result<()> {
        if target_len == 0 {
            return Ok(());
        }
        let k = self.k;
        let k_minus_1 = (k as usize) - 1;
        let step = self.sub_chunk_bases;
        let dup_index = self.dup_index;
        let num_sub = target_len.div_ceil(step);
        let sub_results: Vec<(Vec<u8>, u64, u64)> = (0..num_sub)
            .into_par_iter()
            .map(|s_idx| {
                let t_start = s_idx * step;
                let t_end = (t_start + step).min(target_len);
                let abs_start = emitted_prefix_len + t_start;
                let abs_end = emitted_prefix_len + t_end;
                let slice_start = abs_start.saturating_sub(k_minus_1);
                let slice_end = (abs_end + k_minus_1).min(contig_buf.len());
                let local_left = abs_start - slice_start;
                let local_target = abs_end - abs_start;
                eval_pass2_subchunk(
                    &contig_buf[slice_start..slice_end],
                    local_left,
                    local_target,
                    k,
                    dup_index,
                )
            })
            .collect();

        for (bits, up, um) in sub_results {
            self.packer.push_slice(&bits)?;
            self.unique_plus += up;
            self.unique_minus += um;
        }
        Ok(())
    }
}

fn write_pass2_parallel<W: Write>(
    fasta_path: &Path,
    k: u8,
    expected_contigs: &[ContigInfo],
    dup_index: &DuplicateIndex,
    writer: W,
    batch_bases: usize,
    sub_chunk_bases: usize,
) -> Result<(BitPacker<W>, u64, u64)> {
    let mut pass2 = Pass2Writer::new(k, sub_chunk_bases, dup_index, writer);

    let k_minus_1 = (k as usize) - 1;
    let batch_bases = batch_bases.max(1);
    let mut contig_idx = 0usize;
    let mut current_len = 0u64;
    let mut contig_buf: Vec<u8> =
        Vec::with_capacity(batch_bases.min(PASS2_BATCH_BASES) + 2 * k_minus_1);
    let mut emitted_prefix_len = 0usize;

    stream_fasta(fasta_path, IO_BUF_BYTES, NascaError::Format, |event| {
        match event {
            FastaEvent::StartContig(name) => {
                let expected = expected_contigs.get(contig_idx).ok_or_else(|| {
                    NascaError::Format(
                        "FASTA changed during mappability build (extra contig)".into(),
                    )
                })?;
                if expected.name != name {
                    return Err(NascaError::Format(format!(
                        "FASTA changed during mappability build (expected '{}', got '{name}')",
                        expected.name
                    )));
                }
                current_len = 0;
                contig_buf.clear();
                emitted_prefix_len = 0;
            }
            FastaEvent::SeqLine(trimmed) => {
                for &byte in trimmed {
                    if byte.is_ascii_whitespace() {
                        continue;
                    }
                    contig_buf.push(byte);
                    current_len = current_len.checked_add(1).ok_or_else(|| {
                        NascaError::Format("contig length exceeds u64::MAX".into())
                    })?;
                }

                let flush_threshold = emitted_prefix_len + batch_bases + k_minus_1;
                if contig_buf.len() >= flush_threshold {
                    let target_len = contig_buf.len() - emitted_prefix_len - k_minus_1;
                    pass2.flush_batch(&contig_buf, emitted_prefix_len, target_len)?;
                    let new_emitted_end = emitted_prefix_len + target_len;
                    let keep_start = new_emitted_end.saturating_sub(k_minus_1);
                    let new_left_ctx = new_emitted_end - keep_start;
                    contig_buf.copy_within(keep_start.., 0);
                    contig_buf.truncate(contig_buf.len() - keep_start);
                    emitted_prefix_len = new_left_ctx;
                }
            }
            FastaEvent::EndContig(name) => {
                let expected = expected_contigs.get(contig_idx).ok_or_else(|| {
                    NascaError::Format(
                        "FASTA changed during mappability build (extra contig)".into(),
                    )
                })?;
                if expected.name != name || expected.length != current_len {
                    return Err(NascaError::Format(format!(
                        "FASTA contig '{name}' length changed during mappability build ({} != {current_len})",
                        expected.length
                    )));
                }
                let target_len = contig_buf.len() - emitted_prefix_len;
                pass2.flush_batch(&contig_buf, emitted_prefix_len, target_len)?;
                contig_buf.clear();
                emitted_prefix_len = 0;
                contig_idx += 1;
            }
        }
        Ok(())
    })?;

    if contig_idx != expected_contigs.len() {
        return Err(NascaError::Format(
            "FASTA contig count changed during mappability build".into(),
        ));
    }

    Ok((pass2.packer, pass2.unique_plus, pass2.unique_minus))
}

#[cfg(test)]
struct Pass2Visitor<'a, W: Write> {
    k: u8,
    bucket_shift: u32,
    expected_contigs: &'a [ContigInfo],
    contig_idx: usize,
    dups: &'a [Vec<u64>],
    ring: [u8; MAX_K as usize],
    packer: BitPacker<W>,
    unique_plus: u64,
    unique_minus: u64,
}

#[cfg(test)]
impl<'a, W: Write> Pass2Visitor<'a, W> {
    fn new(k: u8, expected_contigs: &'a [ContigInfo], dups: &'a [Vec<u64>], writer: W) -> Self {
        Self {
            k,
            bucket_shift: 2 * u32::from(k) - 8,
            expected_contigs,
            contig_idx: 0,
            dups,
            ring: [0u8; MAX_K as usize],
            packer: BitPacker::new(writer),
            unique_plus: 0,
            unique_minus: 0,
        }
    }

    #[inline]
    fn is_duplicate(&self, code: u64) -> bool {
        let bucket = bucket_index(code, self.bucket_shift);
        let list = &self.dups[bucket];
        !list.is_empty() && list.binary_search(&code).is_ok()
    }
}

#[cfg(test)]
impl<'a, W: Write> FastaVisitor for Pass2Visitor<'a, W> {
    fn start_contig(&mut self, name: &str) -> Result<()> {
        let expected = self.expected_contigs.get(self.contig_idx).ok_or_else(|| {
            NascaError::Format("FASTA changed during mappability build (extra contig)".into())
        })?;
        if expected.name != name {
            return Err(NascaError::Format(format!(
                "FASTA changed during mappability build (expected '{}', got '{name}')",
                expected.name
            )));
        }
        self.ring = [0u8; MAX_K as usize];
        Ok(())
    }

    #[inline]
    fn visit_base(&mut self, pos: u64, kmers: Option<(u64, u64)>) -> Result<()> {
        let k_u64 = self.k as u64;
        let slot = (pos % k_u64) as usize;
        self.ring[slot] = 0;

        if let Some((fwd_code, rev_code)) = kmers {
            let plus_pos = pos + 1 - k_u64;
            let plus_slot = (plus_pos % k_u64) as usize;
            if !self.is_duplicate(fwd_code) {
                self.ring[plus_slot] |= 0b01;
                self.unique_plus += 1;
            }
            if !self.is_duplicate(rev_code) {
                self.ring[slot] |= 0b10;
                self.unique_minus += 1;
            }
        }

        if pos + 1 >= k_u64 {
            let emit_pos = pos + 1 - k_u64;
            let emit_slot = (emit_pos % k_u64) as usize;
            self.packer.push_base(self.ring[emit_slot])?;
        }
        Ok(())
    }

    fn finish_contig(&mut self, name: &str, length: u64) -> Result<()> {
        let expected = &self.expected_contigs[self.contig_idx];
        if expected.name != name || expected.length != length {
            return Err(NascaError::Format(format!(
                "FASTA contig '{name}' length changed during mappability build ({} != {length})",
                expected.length
            )));
        }
        let k_u64 = self.k as u64;
        let tail_start = length.saturating_sub(k_u64 - 1);
        for emit_pos in tail_start..length {
            let emit_slot = (emit_pos % k_u64) as usize;
            self.packer.push_base(self.ring[emit_slot])?;
        }
        self.contig_idx += 1;
        Ok(())
    }
}

/// Build an immutable 2-bit-per-base `.nmap` genome mappability sidecar from a plain or `.gz` FASTA.
pub fn build_mappability(
    fasta_path: &Path,
    k: u8,
    out_path: &Path,
    tmp_dir: Option<&Path>,
) -> Result<NmapHeader> {
    build_mappability_with_pass2_params(
        fasta_path,
        k,
        out_path,
        tmp_dir,
        PASS2_BATCH_BASES,
        PASS2_SUB_CHUNK_BASES,
    )
}

fn build_mappability_with_pass2_params(
    fasta_path: &Path,
    k: u8,
    out_path: &Path,
    tmp_dir: Option<&Path>,
    batch_bases: usize,
    sub_chunk_bases: usize,
) -> Result<NmapHeader> {
    validate_k(k)?;
    fs::create_dir_all(parent_or_dot(out_path))?;

    let bucket_base = tmp_dir.unwrap_or_else(|| parent_or_dot(out_path));
    let bucket_dir_guard = TempDirGuard::new_in(bucket_base)?;

    // Pass 1: stream FASTA once into 256 prefix bucket files keyed by top 8 bits of k-mer.
    let raw_contigs = {
        let writers = BucketWriters::new(bucket_dir_guard.path(), k);
        let mut pass1 = Pass1Visitor {
            contigs: Vec::new(),
            writers,
        };
        scan_fasta(fasta_path, k, &mut pass1)?;
        pass1.writers.flush_all()?;
        pass1.contigs
    };

    let mut contigs = Vec::with_capacity(raw_contigs.len());
    let mut total_bases = 0u64;
    for (name, length) in raw_contigs {
        contigs.push(ContigInfo {
            name,
            length,
            bit_offset: total_bases,
        });
        total_bases = total_bases
            .checked_add(length)
            .ok_or_else(|| NascaError::Format("total genome bases overflow u64".into()))?;
    }
    total_bases
        .checked_mul(2)
        .ok_or_else(|| NascaError::Format("total genome bits overflow u64".into()))?;

    let contig_digest_xxh64 =
        compute_contig_digest(contigs.iter().map(|c| (c.name.as_str(), c.length)));

    // Sort buckets in parallel and keep only k-mers with global multiplicity >= 2.
    let dups = collect_bucket_duplicates(bucket_dir_guard.path())?;
    drop(bucket_dir_guard);

    let dup_index = DuplicateIndex::from_dups(dups, k)?;

    let contig_table = encode_contig_table(&contigs)?;
    let payload_offset = (FIXED_HEADER_SIZE as u64)
        .checked_add(contig_table.len() as u64)
        .ok_or_else(|| NascaError::Format("payload_offset overflow".into()))?;
    let payload_bytes = total_bases.div_ceil(4);

    let mut header = NmapHeader {
        version: NMAP_VERSION,
        k,
        contigs,
        contig_digest_xxh64,
        total_bases,
        unique_plus: 0,
        unique_minus: 0,
    };

    let (file, out_temp_guard) = create_sibling_temp_file(out_path, ".nmap.tmp")?;
    let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, file);
    writer.write_all(&encode_fixed_header(
        &header,
        payload_offset,
        payload_bytes,
    )?)?;
    writer.write_all(&contig_table)?;

    // Pass 2: stream FASTA in contig batches and evaluate uniqueness in parallel across cores.
    let (packer, unique_plus, unique_minus) = write_pass2_parallel(
        fasta_path,
        k,
        &header.contigs,
        &dup_index,
        writer,
        batch_bases,
        sub_chunk_bases,
    )?;
    header.unique_plus = unique_plus;
    header.unique_minus = unique_minus;

    let (writer, bases_written, bytes_written) = packer.finish()?;
    if bases_written != total_bases || bytes_written != payload_bytes {
        return Err(NascaError::Format(format!(
            "internal mappability payload size mismatch: wrote {bases_written} bases / {bytes_written} bytes, expected {total_bases} / {payload_bytes}"
        )));
    }

    let header_bytes = encode_fixed_header(&header, payload_offset, payload_bytes)?;
    let payload_end = payload_offset + payload_bytes;
    finalize_hashed_temp_file(
        writer,
        &header_bytes,
        payload_end,
        IO_BUF_BYTES,
        out_temp_guard,
        out_path,
    )?;

    Ok(header)
}

#[cfg(test)]
fn build_mappability_sequential_oracle(
    fasta_path: &Path,
    k: u8,
    out_path: &Path,
) -> Result<NmapHeader> {
    validate_k(k)?;
    fs::create_dir_all(parent_or_dot(out_path))?;
    let bucket_dir_guard = TempDirGuard::new_in(parent_or_dot(out_path))?;

    let raw_contigs = {
        let writers = BucketWriters::new(bucket_dir_guard.path(), k);
        let mut pass1 = Pass1Visitor {
            contigs: Vec::new(),
            writers,
        };
        scan_fasta(fasta_path, k, &mut pass1)?;
        pass1.writers.flush_all()?;
        pass1.contigs
    };

    let mut contigs = Vec::with_capacity(raw_contigs.len());
    let mut total_bases = 0u64;
    for (name, length) in raw_contigs {
        contigs.push(ContigInfo {
            name,
            length,
            bit_offset: total_bases,
        });
        total_bases += length;
    }
    let contig_digest_xxh64 =
        compute_contig_digest(contigs.iter().map(|c| (c.name.as_str(), c.length)));
    let dups = collect_bucket_duplicates(bucket_dir_guard.path())?;
    drop(bucket_dir_guard);

    let contig_table = encode_contig_table(&contigs)?;
    let payload_offset = (FIXED_HEADER_SIZE as u64) + (contig_table.len() as u64);
    let payload_bytes = total_bases.div_ceil(4);
    let mut header = NmapHeader {
        version: NMAP_VERSION,
        k,
        contigs,
        contig_digest_xxh64,
        total_bases,
        unique_plus: 0,
        unique_minus: 0,
    };

    let (file, out_temp_guard) = create_sibling_temp_file(out_path, ".nmap.tmp")?;
    let mut writer = BufWriter::with_capacity(IO_BUF_BYTES, file);
    writer.write_all(&encode_fixed_header(
        &header,
        payload_offset,
        payload_bytes,
    )?)?;
    writer.write_all(&contig_table)?;

    let mut pass2 = Pass2Visitor::new(k, &header.contigs, &dups, writer);
    scan_fasta(fasta_path, k, &mut pass2)?;
    header.unique_plus = pass2.unique_plus;
    header.unique_minus = pass2.unique_minus;

    let (writer, _, _) = pass2.packer.finish()?;
    let header_bytes = encode_fixed_header(&header, payload_offset, payload_bytes)?;
    let payload_end = payload_offset + payload_bytes;
    finalize_hashed_temp_file(
        writer,
        &header_bytes,
        payload_end,
        IO_BUF_BYTES,
        out_temp_guard,
        out_path,
    )?;
    Ok(header)
}

struct FixedNmapHeader {
    version: u16,
    k: u8,
    n_contigs: usize,
    contig_digest_xxh64: u64,
    total_bases: u64,
    unique_plus: u64,
    unique_minus: u64,
    payload_offset: usize,
    payload_end: usize,
}

fn decode_fixed_header(bytes: &[u8]) -> Result<FixedNmapHeader> {
    if &bytes[0..8] != NMAP_MAGIC {
        return Err(NascaError::Format("invalid .nmap magic header".into()));
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != NMAP_VERSION {
        return Err(NascaError::Format(format!(
            "unsupported .nmap version {version}"
        )));
    }
    let k = bytes[10];
    if !(MIN_K..=MAX_K).contains(&k) {
        return Err(NascaError::Format(format!(
            "invalid k={k} in .nmap header (expected [{MIN_K}, {MAX_K}])"
        )));
    }
    if bytes[11] != 0 {
        return Err(NascaError::Format(
            "invalid reserved byte in .nmap header".into(),
        ));
    }

    let n_contigs = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let contig_digest_xxh64 = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    let total_bases = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    let unique_plus = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
    let unique_minus = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
    let payload_offset_u64 = u64::from_le_bytes(bytes[48..56].try_into().unwrap());
    let payload_bytes_u64 = u64::from_le_bytes(bytes[56..64].try_into().unwrap());

    if total_bases.checked_mul(2).is_none() {
        return Err(NascaError::Format("total_bases bit count overflow".into()));
    }
    if payload_bytes_u64 != total_bases.div_ceil(4) {
        return Err(NascaError::Format(format!(
            "payload_bytes {payload_bytes_u64} does not match total_bases {total_bases}"
        )));
    }

    let payload_end_u64 = (bytes.len() - CHECKSUM_SIZE) as u64;
    if payload_offset_u64 < FIXED_HEADER_SIZE as u64 || payload_offset_u64 > payload_end_u64 {
        return Err(NascaError::Format(format!(
            "invalid payload_offset {payload_offset_u64}"
        )));
    }
    let expected_end = payload_offset_u64
        .checked_add(payload_bytes_u64)
        .ok_or_else(|| NascaError::Format("payload end offset overflow".into()))?;
    if expected_end != payload_end_u64 {
        return Err(NascaError::Format(format!(
            ".nmap file length mismatch: expected {} bytes, got {}",
            expected_end + CHECKSUM_SIZE as u64,
            bytes.len()
        )));
    }

    let payload_offset = usize::try_from(payload_offset_u64)
        .map_err(|_| NascaError::Format("payload_offset exceeds usize::MAX".into()))?;
    let payload_end = usize::try_from(payload_end_u64)
        .map_err(|_| NascaError::Format("payload_end exceeds usize::MAX".into()))?;

    let table_bytes = payload_offset - FIXED_HEADER_SIZE;
    let max_contigs = table_bytes / MIN_CONTIG_RECORD_BYTES;
    if n_contigs > max_contigs {
        return Err(NascaError::Format(format!(
            "contig count {n_contigs} exceeds maximum possible entries ({max_contigs}) for {table_bytes}-byte contig table"
        )));
    }

    Ok(FixedNmapHeader {
        version,
        k,
        n_contigs,
        contig_digest_xxh64,
        total_bases,
        unique_plus,
        unique_minus,
        payload_offset,
        payload_end,
    })
}

fn parse_contig_table(
    table_slice: &[u8],
    fixed: &FixedNmapHeader,
) -> Result<(Vec<ContigInfo>, HashMap<String, usize>)> {
    let mut cursor = FIXED_HEADER_SIZE;
    let mut contigs = Vec::with_capacity(fixed.n_contigs);
    let mut contig_map = HashMap::with_capacity(fixed.n_contigs);
    let mut running_bases = 0u64;

    for idx in 0..fixed.n_contigs {
        let name_len = read_u32_le(table_slice, &mut cursor)? as usize;
        if name_len == 0 {
            return Err(NascaError::Format(
                "empty contig name in .nmap table".into(),
            ));
        }
        let name_end = cursor
            .checked_add(name_len)
            .ok_or_else(|| NascaError::Format("contig name offset overflow".into()))?;
        let name_bytes = table_slice
            .get(cursor..name_end)
            .ok_or_else(|| NascaError::Format("truncated contig name in .nmap table".into()))?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| NascaError::Format("invalid UTF-8 contig name in .nmap table".into()))?
            .to_string();
        cursor = name_end;

        let length = read_u64_le(table_slice, &mut cursor)?;
        let bit_offset = read_u64_le(table_slice, &mut cursor)?;
        if bit_offset != running_bases {
            return Err(NascaError::Format(format!(
                "contig '{name}' bit_offset {bit_offset} != expected {running_bases}"
            )));
        }
        running_bases = running_bases
            .checked_add(length)
            .ok_or_else(|| NascaError::Format("contig lengths overflow total_bases".into()))?;

        if contig_map.insert(name.clone(), idx).is_some() {
            return Err(NascaError::Format(format!(
                "duplicate contig name '{name}' in .nmap table"
            )));
        }
        contigs.push(ContigInfo {
            name,
            length,
            bit_offset,
        });
    }

    if cursor != fixed.payload_offset {
        return Err(NascaError::Format(
            "trailing bytes in .nmap contig table".into(),
        ));
    }
    if running_bases != fixed.total_bases {
        return Err(NascaError::Format(format!(
            "contig lengths sum {running_bases} != total_bases {}",
            fixed.total_bases
        )));
    }
    if fixed.unique_plus > fixed.total_bases || fixed.unique_minus > fixed.total_bases {
        return Err(NascaError::Format(
            "unique strand count exceeds total_bases".into(),
        ));
    }

    let computed_digest =
        compute_contig_digest(contigs.iter().map(|c| (c.name.as_str(), c.length)));
    if computed_digest != fixed.contig_digest_xxh64 {
        return Err(NascaError::Format(format!(
            "header contig_digest_xxh64 {:#018x} does not match contig table {computed_digest:#018x}",
            fixed.contig_digest_xxh64
        )));
    }

    Ok((contigs, contig_map))
}

/// Immutable, lock-free memory-mapped `.nmap` mappability reader (`Send + Sync`).
pub struct MappabilityReader {
    mmap: Mmap,
    header: NmapHeader,
    payload_offset: usize,
    contig_map: HashMap<String, usize>,
}

impl MappabilityReader {
    /// Open and validate a `.nmap` mappability sidecar file.
    pub fn open(path: &Path) -> Result<Self> {
        let mmap = mmap_file_min_len(path, FIXED_HEADER_SIZE + CHECKSUM_SIZE, ".nmap")?;
        let fixed = decode_fixed_header(&mmap)?;
        let (contigs, contig_map) = parse_contig_table(&mmap[..fixed.payload_offset], &fixed)?;

        let expected_checksum =
            u64::from_le_bytes(mmap[fixed.payload_end..mmap.len()].try_into().unwrap());
        let actual_checksum = xxh64(&mmap[..fixed.payload_end], 0);
        if actual_checksum != expected_checksum {
            return Err(NascaError::ChecksumMismatch {
                expected: expected_checksum,
                actual: actual_checksum,
            });
        }

        Ok(Self {
            mmap,
            header: NmapHeader {
                version: fixed.version,
                k: fixed.k,
                contigs,
                contig_digest_xxh64: fixed.contig_digest_xxh64,
                total_bases: fixed.total_bases,
                unique_plus: fixed.unique_plus,
                unique_minus: fixed.unique_minus,
            },
            payload_offset: fixed.payload_offset,
            contig_map,
        })
    }

    /// Return the parsed `.nmap` header metadata.
    pub fn header(&self) -> &NmapHeader {
        &self.header
    }

    /// Validate that `contigs` `(name, length)` pairs match this `.nmap` file in order and digest.
    pub fn validate_contigs(&self, contigs: &[(String, u64)]) -> Result<()> {
        if contigs.len() != self.header.contigs.len() {
            return Err(NascaError::ContigMismatch(format!(
                "contig count mismatch: .nmap has {}, query FASTA has {}",
                self.header.contigs.len(),
                contigs.len()
            )));
        }
        for (idx, (expected, (name, length))) in
            self.header.contigs.iter().zip(contigs.iter()).enumerate()
        {
            if expected.name != *name {
                return Err(NascaError::ContigMismatch(format!(
                    "contig {idx} name mismatch: .nmap has '{}', query FASTA has '{name}'",
                    expected.name
                )));
            }
            if expected.length != *length {
                return Err(NascaError::ContigMismatch(format!(
                    "contig '{name}' length mismatch: .nmap has {}, query FASTA has {length}",
                    expected.length
                )));
            }
        }
        let digest = compute_contig_digest(contigs.iter().map(|(n, l)| (n.as_str(), *l)));
        if digest != self.header.contig_digest_xxh64 {
            return Err(NascaError::ContigMismatch(format!(
                "contig digest mismatch: expected {:#018x}, got {digest:#018x}",
                self.header.contig_digest_xxh64
            )));
        }
        Ok(())
    }

    #[inline]
    fn lookup_contig(&self, contig: &str) -> Result<&ContigInfo> {
        let &idx = self
            .contig_map
            .get(contig)
            .ok_or_else(|| NascaError::ContigMismatch(format!("unknown contig '{contig}'")))?;
        Ok(&self.header.contigs[idx])
    }

    #[inline]
    fn bit_is_unique(&self, bit_offset: u64, pos: u64, strand_plus: bool) -> bool {
        let bit_idx = (bit_offset + pos) * 2 + if strand_plus { 0 } else { 1 };
        let byte_idx = self.payload_offset + (bit_idx / 8) as usize;
        let bit_in_byte = (bit_idx % 8) as u8;
        (self.mmap[byte_idx] >> bit_in_byte) & 1 != 0
    }

    /// Return `true` iff the *k*-mer at `(contig, pos, strand_plus)` is valid and genome-wide unique.
    pub fn is_unique(&self, contig: &str, pos: u64, strand_plus: bool) -> Result<bool> {
        let info = self.lookup_contig(contig)?;
        if pos >= info.length {
            return Err(NascaError::InvalidInput(format!(
                "position {pos} out of bounds for contig '{contig}' of length {}",
                info.length
            )));
        }
        Ok(self.bit_is_unique(info.bit_offset, pos, strand_plus))
    }

    #[inline]
    fn resolve_interval(&self, contig: &str, start: u64, end: u64) -> Result<(u64, usize)> {
        let info = self.lookup_contig(contig)?;
        if start > end || end > info.length {
            return Err(NascaError::InvalidInput(format!(
                "invalid interval [{start}, {end}) for contig '{contig}' of length {}",
                info.length
            )));
        }
        let len = usize::try_from(end - start)
            .map_err(|_| NascaError::InvalidInput("interval length exceeds usize::MAX".into()))?;
        Ok((info.bit_offset, len))
    }

    #[inline]
    fn push_masked_bytes(
        &self,
        bit_offset: u64,
        start: u64,
        end: u64,
        strand_plus: bool,
        out: &mut Vec<u8>,
    ) {
        for pos in start..end {
            out.push(u8::from(!self.bit_is_unique(bit_offset, pos, strand_plus)));
        }
    }

    /// Return a boolean mask over `[start, end)` where `true` means masked/non-unique (`!is_unique`).
    pub fn masked_positions(
        &self,
        contig: &str,
        start: u64,
        end: u64,
        strand_plus: bool,
    ) -> Result<Vec<bool>> {
        let (bit_offset, len) = self.resolve_interval(contig, start, end)?;
        let mut mask = Vec::with_capacity(len);
        for pos in start..end {
            mask.push(!self.bit_is_unique(bit_offset, pos, strand_plus));
        }
        Ok(mask)
    }

    /// Return a byte mask over `[start, end)` where `1u8` means masked/non-unique and `0u8` means unique.
    pub fn masked_positions_bytes(
        &self,
        contig: &str,
        start: u64,
        end: u64,
        strand_plus: bool,
    ) -> Result<Vec<u8>> {
        let (bit_offset, len) = self.resolve_interval(contig, start, end)?;
        let mut mask = Vec::with_capacity(len);
        self.push_masked_bytes(bit_offset, start, end, strand_plus, &mut mask);
        Ok(mask)
    }

    /// Extract masked-position byte masks (`1u8` = masked, `0u8` = unique) for a batch of
    /// `(contig, start, end, strand_plus)` intervals in one pass.
    ///
    /// Returns `(packed_masks, offsets)` where `offsets.len() == intervals.len() + 1` and
    /// interval `i` occupies `packed_masks[offsets[i] as usize..offsets[i + 1] as usize]`.
    pub fn masked_positions_batch<S: AsRef<str>>(
        &self,
        intervals: &[(S, u64, u64, bool)],
    ) -> Result<(Vec<u8>, Vec<u64>)> {
        let mut resolved = Vec::with_capacity(intervals.len());
        let mut total_len: usize = 0;
        let mut offsets = Vec::with_capacity(intervals.len() + 1);
        offsets.push(0u64);

        for (contig_s, start, end, strand_plus) in intervals {
            let (bit_offset, len) = self.resolve_interval(contig_s.as_ref(), *start, *end)?;
            total_len = total_len.checked_add(len).ok_or_else(|| {
                NascaError::InvalidInput("batched mask length exceeds usize::MAX".into())
            })?;
            offsets.push(total_len as u64);
            resolved.push((bit_offset, *start, *end, *strand_plus));
        }

        let mut packed = Vec::with_capacity(total_len);
        for (bit_offset, start, end, strand_plus) in resolved {
            self.push_masked_bytes(bit_offset, start, end, strand_plus, &mut packed);
        }
        Ok((packed, offsets))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::fs::{self, File};
    use std::io::Write;

    use flate2::write::GzEncoder;
    use flate2::Compression;
    use tempfile::TempDir;

    use super::*;
    use crate::kmer::{encode_kmer, revcomp_kmer, revcomp_seq};
    use crate::NascaError;

    fn parse_fasta_for_oracle(fasta: &str) -> Vec<(String, Vec<u8>)> {
        let mut out: Vec<(String, Vec<u8>)> = Vec::new();
        for raw_line in fasta.lines() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix('>') {
                let name = rest.split_whitespace().next().unwrap().to_string();
                out.push((name, Vec::new()));
            } else {
                let seq = &mut out.last_mut().unwrap().1;
                for b in line.bytes() {
                    if !b.is_ascii_whitespace() {
                        seq.push(b);
                    }
                }
            }
        }
        out
    }

    type OracleResult = (HashMap<String, Vec<(bool, bool)>>, u64, u64);

    fn brute_force_oracle(contigs: &[(String, Vec<u8>)], k: u8) -> OracleResult {
        let k_usize = k as usize;
        let mut counts: HashMap<u64, u32> = HashMap::new();

        for (_, seq) in contigs {
            let len = seq.len();
            for pos in 0..len {
                if pos + k_usize <= len {
                    if let Some(code) = encode_kmer(&seq[pos..pos + k_usize], k) {
                        *counts.entry(code).or_default() += 1;
                    }
                }
                if pos + 1 >= k_usize {
                    if let Some(fwd) = encode_kmer(&seq[pos + 1 - k_usize..=pos], k) {
                        let rc = revcomp_kmer(fwd, k);
                        *counts.entry(rc).or_default() += 1;
                    }
                }
            }
        }

        let mut expected = HashMap::new();
        let mut total_unique_plus = 0u64;
        let mut total_unique_minus = 0u64;

        for (name, seq) in contigs {
            let len = seq.len();
            let mut flags = Vec::with_capacity(len);
            for pos in 0..len {
                let uniq_plus = if pos + k_usize <= len {
                    encode_kmer(&seq[pos..pos + k_usize], k)
                        .map(|c| counts.get(&c).copied().unwrap_or(0) == 1)
                        .unwrap_or(false)
                } else {
                    false
                };
                let uniq_minus = if pos + 1 >= k_usize {
                    encode_kmer(&seq[pos + 1 - k_usize..=pos], k)
                        .map(|fwd| {
                            let rc = revcomp_kmer(fwd, k);
                            counts.get(&rc).copied().unwrap_or(0) == 1
                        })
                        .unwrap_or(false)
                } else {
                    false
                };
                if uniq_plus {
                    total_unique_plus += 1;
                }
                if uniq_minus {
                    total_unique_minus += 1;
                }
                flags.push((uniq_plus, uniq_minus));
            }
            expected.insert(name.clone(), flags);
        }

        (expected, total_unique_plus, total_unique_minus)
    }

    fn build_synthetic_genome() -> (String, usize, usize, usize, usize, usize) {
        // Construct deterministic, well-separated genomic elements on chrA and chrB for k = 20.
        let k = 20usize;
        let unique_prefix = "ACGTTGCATGCAACTGGATCAGTCCTAGAC"; // 30 bp
        let direct_repeat = "TGACCTGACTGGATCATGCA"; // 20 bp non-palindromic repeat
        let spacer1 = "CTAGATCGGATCCAAGCTTAGTCGATCGAT"; // 30 bp
        let rc_target = "GATTACAGATTACAGATTAC"; // 20 bp on chrA (+)
        let spacer2 = "NNNNN"; // 5 N bases
                               // 20-bp non-periodic palindrome: 10 bp + revcomp(10 bp)
        let pal_half = b"AGTCCTAGAC";
        let pal_rc = revcomp_seq(pal_half);
        let palindrome = format!(
            "{}{}",
            std::str::from_utf8(pal_half).unwrap(),
            std::str::from_utf8(&pal_rc).unwrap()
        );
        assert_eq!(palindrome.len(), k);
        assert_eq!(revcomp_seq(palindrome.as_bytes()), palindrome.as_bytes());
        let softmasked_unique = "acgttagcctagagtcctagactgga"; // 26 bp lowercase unique
        let softmasked_repeat_src = "TGCATGCAACCGGTTAACCG"; // 20 bp uppercase on chrA
        let tail_a = "CCAATTGGCCAATTGGCCAATT";

        let chr_a = format!(
            "{unique_prefix}{direct_repeat}{spacer1}{direct_repeat}{rc_target}{spacer2}{palindrome}{softmasked_unique}{softmasked_repeat_src}{tail_a}"
        );
        let direct_pos_1 = unique_prefix.len();
        let direct_pos_2 = direct_pos_1 + direct_repeat.len() + spacer1.len();
        let rc_pos_a = direct_pos_2 + direct_repeat.len();
        let n_pos_a = rc_pos_a + rc_target.len();
        let pal_pos_a = n_pos_a + spacer2.len();

        let chr_b_head = "ATGGATCCATAGCTAGCTAGTCAGTCAATG"; // 30 bp unique
        let rc_target_revcomp = String::from_utf8(revcomp_seq(rc_target.as_bytes())).unwrap();
        let chr_b_mid = "TCAGTCAGTCAGTCAGTCAGTCAGT"; // 25 bp unique
        let softmasked_repeat_lc = softmasked_repeat_src.to_ascii_lowercase();
        let chr_b_tail = "GGATCCTTAAGGCCATGG";
        let chr_b =
            format!("{chr_b_head}{rc_target_revcomp}{chr_b_mid}{softmasked_repeat_lc}{chr_b_tail}");
        let rc_pos_b = chr_b_head.len();

        // Format with multi-line wrapping and CRLF + FASTA description to exercise parser.
        let mut fasta = String::new();
        fasta.push_str(">chrA synthetic primary contig\r\n");
        for chunk in chr_a.as_bytes().chunks(37) {
            fasta.push_str(std::str::from_utf8(chunk).unwrap());
            fasta.push_str("\r\n");
        }
        fasta.push_str("\n>chrB   secondary_contig\n");
        for chunk in chr_b.as_bytes().chunks(41) {
            fasta.push_str(std::str::from_utf8(chunk).unwrap());
            fasta.push('\n');
        }

        (
            fasta,
            direct_pos_1,
            direct_pos_2,
            rc_pos_a,
            rc_pos_b,
            pal_pos_a,
        )
    }

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn synthetic_two_contig_matches_bruteforce_oracle() {
        assert_send_sync::<MappabilityReader>();

        let dir = TempDir::new().unwrap();
        let fasta_path = dir.path().join("genome.fa");
        let nmap_path = dir.path().join("genome.k20.nmap");
        let tmp_bucket_dir = dir.path().join("buckets");

        let (fasta, direct_pos_1, direct_pos_2, rc_pos_a, rc_pos_b, pal_pos_a) =
            build_synthetic_genome();
        fs::write(&fasta_path, &fasta).unwrap();

        let contigs = parse_fasta_for_oracle(&fasta);
        let (oracle, exp_plus, exp_minus) = brute_force_oracle(&contigs, 20);

        let built_header = build_mappability(&fasta_path, 20, &nmap_path, Some(&tmp_bucket_dir))
            .expect("build_mappability should succeed");
        assert!(
            fs::read_dir(&tmp_bucket_dir)
                .map(|mut d| d.next().is_none())
                .unwrap_or(true),
            "temp bucket directory contents must be cleaned up"
        );

        let reader = MappabilityReader::open(&nmap_path).expect("open should succeed");
        let header = reader.header();
        assert_eq!(*header, built_header);
        assert_eq!(header.version, NMAP_VERSION);
        assert_eq!(header.k, 20);
        assert_eq!(header.contigs.len(), 2);
        assert_eq!(header.contigs[0].name, "chrA");
        assert_eq!(header.contigs[0].length, contigs[0].1.len() as u64);
        assert_eq!(header.contigs[0].bit_offset, 0);
        assert_eq!(header.contigs[1].name, "chrB");
        assert_eq!(header.contigs[1].length, contigs[1].1.len() as u64);
        assert_eq!(header.contigs[1].bit_offset, contigs[0].1.len() as u64);
        assert_eq!(
            header.total_bases,
            (contigs[0].1.len() + contigs[1].1.len()) as u64
        );
        assert_eq!(header.unique_plus, exp_plus);
        assert_eq!(header.unique_minus, exp_minus);

        // Every single (contig, pos, strand) bit must match brute-force oracle 100%.
        for (name, seq) in &contigs {
            let expected_flags = &oracle[name];
            let len = seq.len() as u64;

            let mask_plus = reader.masked_positions(name, 0, len, true).unwrap();
            let mask_minus = reader.masked_positions(name, 0, len, false).unwrap();
            assert_eq!(mask_plus.len(), seq.len());
            assert_eq!(mask_minus.len(), seq.len());

            for (pos, &(exp_p, exp_m)) in expected_flags.iter().enumerate() {
                let got_p = reader.is_unique(name, pos as u64, true).unwrap();
                let got_m = reader.is_unique(name, pos as u64, false).unwrap();
                assert_eq!(got_p, exp_p, "{name}:{pos} (+) mismatch");
                assert_eq!(got_m, exp_m, "{name}:{pos} (-) mismatch");
                assert_eq!(mask_plus[pos], !exp_p, "{name}:{pos} (+) mask mismatch");
                assert_eq!(mask_minus[pos], !exp_m, "{name}:{pos} (-) mask mismatch");
            }
        }

        // Spot-check key biological invariants explicitly:
        // 1. Direct repeat: both copies non-unique on + and at TSS + 19 on -
        assert!(!reader.is_unique("chrA", direct_pos_1 as u64, true).unwrap());
        assert!(!reader.is_unique("chrA", direct_pos_2 as u64, true).unwrap());
        assert!(!reader
            .is_unique("chrA", (direct_pos_1 + 19) as u64, false)
            .unwrap());
        assert!(!reader
            .is_unique("chrA", (direct_pos_2 + 19) as u64, false)
            .unwrap());

        // 2. Cross-contig reverse-complement repeat: + at chrA matches - at chrB (TSS = rc_pos_b + 19),
        //    and - at chrA (TSS = rc_pos_a + 19) matches + at chrB -> ALL FOUR non-unique!
        assert!(!reader.is_unique("chrA", rc_pos_a as u64, true).unwrap());
        assert!(!reader
            .is_unique("chrA", (rc_pos_a + 19) as u64, false)
            .unwrap());
        assert!(!reader.is_unique("chrB", rc_pos_b as u64, true).unwrap());
        assert!(!reader
            .is_unique("chrB", (rc_pos_b + 19) as u64, false)
            .unwrap());

        // 3. 20-bp palindrome: + and - at locus share exact same k-mer -> multiplicity 2 -> non-unique!
        assert!(!reader.is_unique("chrA", pal_pos_a as u64, true).unwrap());
        assert!(!reader
            .is_unique("chrA", (pal_pos_a + 19) as u64, false)
            .unwrap());

        // 4. Unique region at start of chrA and chrB, plus softmasked unique vs softmasked repeat & N.
        assert!(reader.is_unique("chrA", 0, true).unwrap());
        assert!(!reader.is_unique("chrA", 0, false).unwrap());
        assert!(reader.is_unique("chrA", 19, false).unwrap());
        assert!(reader.is_unique("chrB", 0, true).unwrap());
        assert!(!reader
            .is_unique("chrA", (pal_pos_a - 5) as u64, true)
            .unwrap()); // N stretch
        assert!(reader
            .is_unique("chrA", (pal_pos_a + 20) as u64, true)
            .unwrap()); // lowercase unique
        assert!(!reader
            .is_unique("chrA", (pal_pos_a + 46) as u64, true)
            .unwrap()); // uppercase copy
        assert!(!reader.is_unique("chrB", 75, true).unwrap()); // lowercase copy of same 20-mer

        // 5. Sub-range masked_positions slice check.
        let sub_mask = reader
            .masked_positions("chrA", direct_pos_1 as u64, (direct_pos_1 + 5) as u64, true)
            .unwrap();
        assert_eq!(sub_mask, vec![true, false, false, false, false]);
    }

    #[test]
    fn gzipped_fasta_produces_byte_identical_nmap() {
        let dir = TempDir::new().unwrap();
        let plain_fa = dir.path().join("genome.fa");
        let gz_fa = dir.path().join("genome.fa.gz");
        let out_plain = dir.path().join("plain.nmap");
        let out_gz = dir.path().join("gz.nmap");

        let (fasta, ..) = build_synthetic_genome();
        fs::write(&plain_fa, fasta.as_bytes()).unwrap();

        let gz_file = File::create(&gz_fa).unwrap();
        let mut encoder = GzEncoder::new(gz_file, Compression::default());
        encoder.write_all(fasta.as_bytes()).unwrap();
        encoder.finish().unwrap();

        let h_plain = build_mappability(&plain_fa, 20, &out_plain, None).unwrap();
        let h_gz = build_mappability(&gz_fa, 20, &out_gz, None).unwrap();

        assert_eq!(h_plain, h_gz);
        assert_eq!(fs::read(&out_plain).unwrap(), fs::read(&out_gz).unwrap());
    }

    #[test]
    fn validate_contigs_rejects_mismatches() {
        let dir = TempDir::new().unwrap();
        let fasta_path = dir.path().join("genome.fa");
        let nmap_path = dir.path().join("genome.nmap");
        let (fasta, ..) = build_synthetic_genome();
        fs::write(&fasta_path, &fasta).unwrap();

        let contigs = parse_fasta_for_oracle(&fasta);
        let expected: Vec<(String, u64)> = contigs
            .iter()
            .map(|(n, s)| (n.clone(), s.len() as u64))
            .collect();

        build_mappability(&fasta_path, 20, &nmap_path, None).unwrap();
        let reader = MappabilityReader::open(&nmap_path).unwrap();

        assert!(reader.validate_contigs(&expected).is_ok());

        // Different length
        let mut wrong_len = expected.clone();
        wrong_len[0].1 += 1;
        assert!(matches!(
            reader.validate_contigs(&wrong_len),
            Err(NascaError::ContigMismatch(_))
        ));

        // Different name
        let mut wrong_name = expected.clone();
        wrong_name[1].0 = "chrX".to_string();
        assert!(matches!(
            reader.validate_contigs(&wrong_name),
            Err(NascaError::ContigMismatch(_))
        ));

        // Swapped order
        let swapped = vec![expected[1].clone(), expected[0].clone()];
        assert!(matches!(
            reader.validate_contigs(&swapped),
            Err(NascaError::ContigMismatch(_))
        ));

        // Extra contig
        let mut extra = expected.clone();
        extra.push(("chrM".to_string(), 100));
        assert!(matches!(
            reader.validate_contigs(&extra),
            Err(NascaError::ContigMismatch(_))
        ));

        // Missing contig
        let missing = vec![expected[0].clone()];
        assert!(matches!(
            reader.validate_contigs(&missing),
            Err(NascaError::ContigMismatch(_))
        ));
    }

    #[test]
    fn k16_k32_bounds_errors_and_parallel_reads() {
        let dir = TempDir::new().unwrap();
        let fasta_path = dir.path().join("k32.fa");
        // Include a 40-bp contig with a 32-bp repeat, a tiny 10-bp contig (< k), and a 0-bp contig.
        let seq1 = "ACGTACGTACGTACGTACGTACGTACGTACGTGGGGGGGG";
        let seq2 = "ACGTACGTACGTACGTACGTACGTACGTACGTCCCCCCCC";
        let seq3 = "ACGTTGCATG";
        let fasta = format!(">empty\n>c1\n{seq1}\n>c2\n{seq2}\n>tiny\n{seq3}\n");
        fs::write(&fasta_path, &fasta).unwrap();
        let parsed = parse_fasta_for_oracle(&fasta);

        // Out-of-range k fails with InvalidK.
        assert!(matches!(
            build_mappability(&fasta_path, 15, &dir.path().join("bad15.nmap"), None),
            Err(NascaError::InvalidK(_))
        ));
        assert!(matches!(
            build_mappability(&fasta_path, 33, &dir.path().join("bad33.nmap"), None),
            Err(NascaError::InvalidK(_))
        ));

        for k in [16u8, 32u8] {
            let out = dir.path().join(format!("k{k}.nmap"));
            build_mappability(&fasta_path, k, &out, None).unwrap();
            let reader = MappabilityReader::open(&out).unwrap();
            let (oracle, exp_plus, exp_minus) = brute_force_oracle(&parsed, k);
            assert_eq!(reader.header().unique_plus, exp_plus);
            assert_eq!(reader.header().unique_minus, exp_minus);

            // Parallel concurrent reads via rayon (tests Send + Sync).
            parsed.par_iter().for_each(|(name, seq)| {
                let flags = &oracle[name];
                for (pos, &(ep, em)) in flags.iter().enumerate() {
                    let _ = seq;
                    assert_eq!(reader.is_unique(name, pos as u64, true).unwrap(), ep);
                    assert_eq!(reader.is_unique(name, pos as u64, false).unwrap(), em);
                }
            });

            // Boundary and error checks on tiny contig and coordinates.
            assert_eq!(
                reader.masked_positions("tiny", 0, 10, true).unwrap(),
                vec![true; 10]
            );
            assert_eq!(
                reader.masked_positions("tiny", 10, 10, true).unwrap(),
                Vec::<bool>::new()
            );
            assert_eq!(
                reader.masked_positions("empty", 0, 0, true).unwrap(),
                Vec::<bool>::new()
            );
            assert!(matches!(
                reader.is_unique("empty", 0, true),
                Err(NascaError::InvalidInput(_))
            ));
            assert!(matches!(
                reader.is_unique("missing", 0, true),
                Err(NascaError::ContigMismatch(_))
            ));
            assert!(matches!(
                reader.is_unique("tiny", 10, true),
                Err(NascaError::InvalidInput(_))
            ));
            assert!(matches!(
                reader.masked_positions("tiny", 5, 4, true),
                Err(NascaError::InvalidInput(_))
            ));
            assert!(matches!(
                reader.masked_positions("tiny", 0, 11, true),
                Err(NascaError::InvalidInput(_))
            ));
            assert!(matches!(
                reader.masked_positions("missing", 0, 1, false),
                Err(NascaError::ContigMismatch(_))
            ));
        }
    }

    #[test]
    fn corrupted_and_truncated_nmap_fail_cleanly_and_cleanup_on_error() {
        let dir = TempDir::new().unwrap();
        let fasta_path = dir.path().join("genome.fa");
        let nmap_path = dir.path().join("genome.nmap");
        let (fasta, ..) = build_synthetic_genome();
        fs::write(&fasta_path, &fasta).unwrap();

        build_mappability(&fasta_path, 20, &nmap_path, None).unwrap();
        let valid_bytes = fs::read(&nmap_path).unwrap();

        // 1. Truncated files at multiple cut points
        for cut in [
            0usize,
            4,
            63,
            72,
            valid_bytes.len() - 9,
            valid_bytes.len() - 1,
        ] {
            let bad = dir.path().join(format!("trunc_{cut}.nmap"));
            fs::write(&bad, &valid_bytes[..cut]).unwrap();
            assert!(
                matches!(MappabilityReader::open(&bad), Err(NascaError::Format(_))),
                "truncation at {cut} should yield Format error"
            );
        }

        // 2. Trailing garbage bytes
        let mut extra = valid_bytes.clone();
        extra.push(0xAA);
        let extra_path = dir.path().join("extra.nmap");
        fs::write(&extra_path, &extra).unwrap();
        assert!(matches!(
            MappabilityReader::open(&extra_path),
            Err(NascaError::Format(_))
        ));

        // 3. Bad magic, bad version, invalid k, corrupted digest
        let mut bad_magic = valid_bytes.clone();
        bad_magic[0] = b'X';
        let bad_magic_path = dir.path().join("bad_magic.nmap");
        fs::write(&bad_magic_path, &bad_magic).unwrap();
        assert!(matches!(
            MappabilityReader::open(&bad_magic_path),
            Err(NascaError::Format(_))
        ));

        let mut bad_ver = valid_bytes.clone();
        bad_ver[8] = 99;
        let bad_ver_path = dir.path().join("bad_ver.nmap");
        fs::write(&bad_ver_path, &bad_ver).unwrap();
        assert!(matches!(
            MappabilityReader::open(&bad_ver_path),
            Err(NascaError::Format(_))
        ));

        let mut bad_k = valid_bytes.clone();
        bad_k[10] = 33;
        let bad_k_path = dir.path().join("bad_k.nmap");
        fs::write(&bad_k_path, &bad_k).unwrap();
        assert!(matches!(
            MappabilityReader::open(&bad_k_path),
            Err(NascaError::Format(_))
        ));

        let mut bad_digest = valid_bytes.clone();
        bad_digest[16] ^= 0x01;
        let bad_digest_path = dir.path().join("bad_digest.nmap");
        fs::write(&bad_digest_path, &bad_digest).unwrap();
        assert!(matches!(
            MappabilityReader::open(&bad_digest_path),
            Err(NascaError::Format(_))
        ));

        // 4. Bit-flip in payload -> ChecksumMismatch
        let mut bad_payload = valid_bytes.clone();
        let mid_payload = valid_bytes.len() - 12;
        bad_payload[mid_payload] ^= 0xFF;
        let bad_payload_path = dir.path().join("bad_payload.nmap");
        fs::write(&bad_payload_path, &bad_payload).unwrap();
        assert!(matches!(
            MappabilityReader::open(&bad_payload_path),
            Err(NascaError::ChecksumMismatch { .. })
        ));

        // 5. Temp dir cleanup on FASTA error
        let bad_fasta = dir.path().join("bad.fa");
        fs::write(&bad_fasta, "NOT_A_FASTA_HEADER\nACGT\n").unwrap();
        let err_tmp_dir = dir.path().join("err_tmp");
        let err_out = dir.path().join("never_created.nmap");
        assert!(matches!(
            build_mappability(&bad_fasta, 20, &err_out, Some(&err_tmp_dir)),
            Err(NascaError::Format(_))
        ));
        assert!(!err_out.exists());
        assert!(
            fs::read_dir(&err_tmp_dir)
                .map(|mut d| d.next().is_none())
                .unwrap_or(true),
            "temp bucket files must be removed on error"
        );
        // Ensure no leftover sibling .tmp file next to err_out
        let leftovers: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
    }

    #[test]
    fn corrupted_huge_n_contigs_fails_with_format_without_oom() {
        let dir = TempDir::new().unwrap();
        let fasta_path = dir.path().join("small.fa");
        let nmap_path = dir.path().join("small.nmap");
        fs::write(&fasta_path, ">chr1\nACGTACGTACGTACGTACGTACGT\n").unwrap();
        build_mappability(&fasta_path, 20, &nmap_path, None).unwrap();

        let valid_bytes = fs::read(&nmap_path).unwrap();
        let payload_offset = u64::from_le_bytes(valid_bytes[48..56].try_into().unwrap()) as usize;
        let max_contigs = (payload_offset - FIXED_HEADER_SIZE) / 21;
        assert_eq!(max_contigs, 1);

        for bad_count in [2u32, 0x8000_0002u32, u32::MAX] {
            let mut mutated = valid_bytes.clone();
            mutated[12..16].copy_from_slice(&bad_count.to_le_bytes());
            let bad_path = dir.path().join(format!("bad_n_contigs_{bad_count}.nmap"));
            fs::write(&bad_path, &mutated).unwrap();
            let res = MappabilityReader::open(&bad_path);
            assert!(
                matches!(res, Err(NascaError::Format(_))),
                "expected Format error for n_contigs={bad_count:#x}, got {:?}",
                res.err()
            );
        }
    }

    #[test]
    fn in_place_dedup_and_bounded_memory_bucket_sort() {
        // 1. Direct unit check of compact_duplicates_in_place (including capacity shrink).
        let mut empty: Vec<u64> = Vec::with_capacity(64);
        compact_duplicates_in_place(&mut empty);
        assert!(empty.is_empty());
        assert_eq!(empty.capacity(), 0);

        let mut no_dups = vec![10, 20, 30, 40, 50, 60, 70, 80];
        no_dups.sort_unstable();
        compact_duplicates_in_place(&mut no_dups);
        assert!(no_dups.is_empty());
        assert_eq!(no_dups.capacity(), 0);

        let mut mixed = Vec::with_capacity(256);
        mixed.extend_from_slice(&[5, 5, 10, 20, 20, 20, 30, 40, 40, 40, 40, 40, 99]);
        mixed.sort_unstable();
        compact_duplicates_in_place(&mut mixed);
        assert_eq!(mixed, vec![5, 20, 40]);
        assert_eq!(mixed.capacity(), 3);

        // 2. Bounded-memory bucket sort with multiple concurrent buckets + 1 oversized solo bucket.
        let dir = TempDir::new().unwrap();
        let mut oracle: HashMap<u64, usize> = HashMap::new();
        let mut expected_per_bucket = vec![Vec::<u64>::new(); NUM_BUCKETS];

        // 6 buckets of 4 KiB (512 u64s each) so up to 2 workers fit concurrently within 12 KiB budget
        for b in 0..6usize {
            let bucket_path = dir.path().join(format!("bucket_{b:03}.bin"));
            let mut f = File::create(&bucket_path).unwrap();
            let base = (b as u64) << 32;
            for i in 0..512u64 {
                // Create multiplicity 1, 2, and 3 keys deterministically.
                let key = match i % 4 {
                    0 | 1 => base + (i / 2),       // even pairs share key -> dup
                    2 => base + 10_000 + i,        // singleton
                    _ => base + 20_000 + (i / 12), // multiplicity >= 2
                };
                *oracle.entry(key).or_default() += 1;
                f.write_all(&key.to_le_bytes()).unwrap();
            }
        }

        // 1 oversized bucket of 16 KiB (2048 u64s > 12 KiB soft budget -> must run solo!)
        let big_b = 42usize;
        let big_path = dir.path().join(format!("bucket_{big_b:03}.bin"));
        {
            let mut f = File::create(&big_path).unwrap();
            let base = (big_b as u64) << 32;
            for i in 0..2048u64 {
                let key = if i < 600 {
                    base + (i / 3) // multiplicity 3
                } else {
                    base + 50_000 + i // singletons
                };
                *oracle.entry(key).or_default() += 1;
                f.write_all(&key.to_le_bytes()).unwrap();
            }
        }

        for (kmer, count) in oracle {
            if count >= 2 {
                let b = (kmer >> 32) as usize;
                expected_per_bucket[b].push(kmer);
            }
        }
        for list in &mut expected_per_bucket {
            list.sort_unstable();
        }

        let soft_budget = 12 * 1024u64;
        let (dups, stats) = collect_bucket_duplicates_with_budget(dir.path(), soft_budget).unwrap();
        assert_eq!(dups, expected_per_bucket);
        assert!(
            stats.peak_in_flight_multi_worker <= soft_budget,
            "multi-worker scratch in-flight {} exceeded soft budget {soft_budget}",
            stats.peak_in_flight_multi_worker
        );
        assert!(
            stats.ran_solo_over_budget,
            "oversized 16 KiB bucket should have executed cleanly as a solo worker"
        );
        assert!(
            fs::read_dir(dir.path()).unwrap().next().is_none(),
            "all bucket files should be deleted after sorting"
        );

        // 3. MemoryBudget gates on scratch in-flight bytes, not cumulative retained duplicates:
        // two concurrent 4 KiB permits fit within an 8 KiB budget regardless of earlier buckets,
        // and a solo 16 KiB permit runs over budget cleanly.
        let budget = MemoryBudget::new(8 * 1024);
        {
            let _solo = budget.acquire(16 * 1024);
        }
        {
            let _p1 = budget.acquire(4 * 1024);
            let _p2 = budget.acquire(4 * 1024);
        }
        let bstats = budget.stats();
        assert_eq!(bstats.peak_in_flight_multi_worker, 8 * 1024);
        assert!(bstats.ran_solo_over_budget);
    }

    #[test]
    fn fasta_errors_tmp_dir_missing_parent_and_corrupted_nmap_headers() {
        let dir = TempDir::new().unwrap();

        // 1. Non-UTF-8 FASTA header -> Format.
        let non_utf8 = dir.path().join("non_utf8.fa");
        fs::write(&non_utf8, b">chr\xFF\nACGTACGTACGTACGTACGT\n").unwrap();
        assert!(matches!(
            build_mappability(&non_utf8, 20, &dir.path().join("o1.nmap"), None),
            Err(NascaError::Format(_))
        ));

        // 2. Empty contig name (`>` / `>   `) -> Format.
        let empty_name = dir.path().join("empty_name.fa");
        fs::write(&empty_name, ">   \nACGTACGTACGTACGTACGT\n").unwrap();
        assert!(matches!(
            build_mappability(&empty_name, 20, &dir.path().join("o2.nmap"), None),
            Err(NascaError::Format(_))
        ));

        // 3. 0-contig empty FASTA (empty and whitespace-only) -> Format.
        let zero_fa = dir.path().join("empty.fa");
        fs::write(&zero_fa, "   \n\n").unwrap();
        assert!(matches!(
            build_mappability(&zero_fa, 20, &dir.path().join("o3.nmap"), None),
            Err(NascaError::Format(_))
        ));

        // 4. Duplicate contig names -> Format.
        let dup_fa = dir.path().join("dup.fa");
        fs::write(
            &dup_fa,
            ">chr1\nACGTACGTACGTACGTACGT\n>chr1\nTGCATGCATGCATGCATGCA\n",
        )
        .unwrap();
        assert!(matches!(
            build_mappability(&dup_fa, 20, &dir.path().join("o4.nmap"), None),
            Err(NascaError::Format(_))
        ));

        // 5. tmp_dir = Some(...) with missing out_path parent directory succeeds!
        let ok_fa = dir.path().join("ok.fa");
        fs::write(
            &ok_fa,
            ">chr1\nACGTTGCATGCAACTGGATCAGTCCTAGAC\n>chr2\nTGCATGCATGCAACTGGATCAGTCCTAGAC\n",
        )
        .unwrap();
        let custom_tmp = dir.path().join("custom_tmp");
        let nested_out = dir.path().join("deep/nested/out/genome.nmap");
        let hdr = build_mappability(&ok_fa, 20, &nested_out, Some(&custom_tmp)).unwrap();
        assert!(nested_out.is_file());
        let valid_bytes = fs::read(&nested_out).unwrap();

        // Helper to write mutated `.nmap` bytes with recomputed trailing checksum so header checks are reached.
        let write_mutated = |name: &str, mut bytes: Vec<u8>| -> PathBuf {
            let payload_end = bytes.len() - CHECKSUM_SIZE;
            let cksum = xxh64(&bytes[..payload_end], 0);
            bytes[payload_end..].copy_from_slice(&cksum.to_le_bytes());
            let p = dir.path().join(name);
            fs::write(&p, &bytes).unwrap();
            p
        };

        // 6. Corrupted reserved byte mmap[11] != 0.
        let mut bad_res = valid_bytes.clone();
        bad_res[11] = 1;
        assert!(matches!(
            MappabilityReader::open(&write_mutated("bad_res.nmap", bad_res)),
            Err(NascaError::Format(_))
        ));

        // 7. Corrupted payload_bytes mismatch.
        let mut bad_pbytes = valid_bytes.clone();
        let orig_pb = u64::from_le_bytes(bad_pbytes[56..64].try_into().unwrap());
        bad_pbytes[56..64].copy_from_slice(&(orig_pb + 1).to_le_bytes());
        assert!(matches!(
            MappabilityReader::open(&write_mutated("bad_pbytes.nmap", bad_pbytes)),
            Err(NascaError::Format(_))
        ));

        // 8. Corrupted unique_plus > total_bases and unique_minus > total_bases.
        let mut bad_up = valid_bytes.clone();
        bad_up[32..40].copy_from_slice(&(hdr.total_bases + 1).to_le_bytes());
        assert!(matches!(
            MappabilityReader::open(&write_mutated("bad_up.nmap", bad_up)),
            Err(NascaError::Format(_))
        ));
        let mut bad_um = valid_bytes.clone();
        bad_um[40..48].copy_from_slice(&(hdr.total_bases + 1).to_le_bytes());
        assert!(matches!(
            MappabilityReader::open(&write_mutated("bad_um.nmap", bad_um)),
            Err(NascaError::Format(_))
        ));

        // 9. Corrupted contig table: empty contig name (name_len == 0).
        let mut bad_empty_contig = valid_bytes.clone();
        // First contig record starts at FIXED_HEADER_SIZE (64): name_len(4) | name(4) | len(8) | bit_offset(8).
        bad_empty_contig[FIXED_HEADER_SIZE..FIXED_HEADER_SIZE + 4]
            .copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(
            MappabilityReader::open(&write_mutated("bad_empty_contig.nmap", bad_empty_contig)),
            Err(NascaError::Format(_))
        ));

        // 10. Corrupted contig table: duplicate contig name (`chr2` -> `chr1`).
        let mut bad_dup_contig = valid_bytes.clone();
        // Second contig starts at 64 + 4 + 4 + 8 + 8 = 88; its name bytes are 92..96 ("chr2").
        assert_eq!(&bad_dup_contig[92..96], b"chr2");
        bad_dup_contig[92..96].copy_from_slice(b"chr1");
        assert!(matches!(
            MappabilityReader::open(&write_mutated("bad_dup_contig.nmap", bad_dup_contig)),
            Err(NascaError::Format(_))
        ));

        // 11. Corrupted contig table: bit_offset mismatch on second contig.
        let mut bad_bit_off = valid_bytes.clone();
        // Second contig bit_offset is at 88 + 4 + 4 + 8 = 104..112.
        bad_bit_off[104..112].copy_from_slice(&999u64.to_le_bytes());
        assert!(matches!(
            MappabilityReader::open(&write_mutated("bad_bit_off.nmap", bad_bit_off)),
            Err(NascaError::Format(_))
        ));
    }

    #[test]
    fn masked_positions_bytes_and_batch_match_bool_api() {
        let dir = TempDir::new().unwrap();
        let fasta_path = dir.path().join("g.fa");
        let nmap_path = dir.path().join("g.nmap");
        let (fasta, ..) = build_synthetic_genome();
        fs::write(&fasta_path, &fasta).unwrap();
        build_mappability(&fasta_path, 20, &nmap_path, None).unwrap();

        let reader = MappabilityReader::open(&nmap_path).unwrap();
        let len_a = reader.header().contigs[0].length;
        let len_b = reader.header().contigs[1].length;

        let intervals = vec![
            ("chrA", 0, len_a, true),
            ("chrA", 5, 5, true), // empty interval
            ("chrA", 10, 45, false),
            ("chrB", 0, len_b, false),
        ];
        let (packed, offsets) = reader.masked_positions_batch(&intervals).unwrap();
        assert_eq!(offsets.len(), intervals.len() + 1);
        assert_eq!(offsets[0], 0);
        assert_eq!(*offsets.last().unwrap() as usize, packed.len());

        for (i, &(contig, s, e, strand_plus)) in intervals.iter().enumerate() {
            let expected_bool = reader.masked_positions(contig, s, e, strand_plus).unwrap();
            let expected_u8: Vec<u8> = expected_bool.iter().map(|&b| u8::from(b)).collect();
            let got_single = reader
                .masked_positions_bytes(contig, s, e, strand_plus)
                .unwrap();
            assert_eq!(got_single, expected_u8);
            let slice = &packed[offsets[i] as usize..offsets[i + 1] as usize];
            assert_eq!(slice, expected_u8.as_slice());
        }

        // Empty batch.
        let (empty_p, empty_o) = reader.masked_positions_batch::<&str>(&[]).unwrap();
        assert!(empty_p.is_empty());
        assert_eq!(empty_o, vec![0]);

        // Error checks on batch/bytes APIs.
        assert!(matches!(
            reader.masked_positions_bytes("missing", 0, 1, true),
            Err(NascaError::ContigMismatch(_))
        ));
        assert!(matches!(
            reader.masked_positions_batch(&[("chrA", 10, 5, true)]),
            Err(NascaError::InvalidInput(_))
        ));
        assert!(matches!(
            reader.masked_positions_batch(&[("chrA", 0, len_a + 1, true)]),
            Err(NascaError::InvalidInput(_))
        ));
    }

    #[test]
    fn duplicate_index_matches_full_binary_search_across_k16_k20_k32() {
        for k in [16u8, 20u8, 32u8] {
            let bucket_shift = 2 * u32::from(k) - 8;
            let k_mask = u64::MAX >> (64 - 2 * u32::from(k));
            let mut dups = vec![Vec::<u64>::new(); NUM_BUCKETS];

            // Populate sparse & dense sub-buckets including 0, max, and boundary crossings.
            let mut seeds: Vec<u64> = vec![0, 1, 2, k_mask - 1, k_mask];
            let mut x = 0x9E37_79B9_7F4A_7C15u64;
            for _ in 0..4000 {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                seeds.push(x & k_mask);
            }
            for &code in &seeds {
                let b = bucket_index(code, bucket_shift);
                dups[b].push(code);
            }
            for list in &mut dups {
                list.sort_unstable();
                list.dedup();
            }

            let oracle = dups.clone();
            let idx = DuplicateIndex::from_dups(dups, k).unwrap();

            // Check every inserted k-mer plus neighbors (-1, +1) and fresh misses.
            for &code in &seeds {
                let b = bucket_index(code, bucket_shift);
                assert!(idx.contains(code), "missing inserted code {code} for k={k}");
                assert_eq!(idx.contains(code), oracle[b].binary_search(&code).is_ok());

                for neighbor in [code.saturating_sub(1), code.saturating_add(1) & k_mask] {
                    let nb = bucket_index(neighbor, bucket_shift);
                    assert_eq!(
                        idx.contains(neighbor),
                        oracle[nb].binary_search(&neighbor).is_ok(),
                        "mismatch on neighbor {neighbor} for k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn parallel_pass2_matches_sequential_pass2_byte_for_byte() {
        let dir = TempDir::new().unwrap();
        let fasta_path = dir.path().join("chunked.fa");
        let (base_fasta, ..) = build_synthetic_genome();
        // Append an empty contig, a <k short contig, an N-boundary contig, and a longer contig
        // with non-4-aligned lengths to stress chunk boundaries and BitPacker phase carry-over.
        let mut full_fasta = base_fasta;
        full_fasta.push_str(">chrEmpty\n");
        full_fasta.push_str(">chrShort\nACGTACGTACGTA\n");
        full_fasta.push_str(">chrBoundaryN\n");
        full_fasta.push_str("ACGTTGCATGCAACTGGATCAGTCCTAGACNN");
        full_fasta.push_str("TGCATGCATGCAACTGGATCAGTCCTAGAC");
        full_fasta.push_str("ACGTTGCATGCAACTGGATCAGTCCTAGACN");
        full_fasta.push_str("CGTACGTTAGCCTAGGAATTCGATCGAAGTCCCTAGG\n");
        fs::write(&fasta_path, &full_fasta).unwrap();

        for k in [16u8, 20u8, 32u8] {
            let seq_out = dir.path().join(format!("seq_k{k}.nmap"));
            let seq_hdr = build_mappability_sequential_oracle(&fasta_path, k, &seq_out).unwrap();
            let seq_bytes = fs::read(&seq_out).unwrap();

            for &(batch_bases, sub_chunk_bases) in &[
                (7usize, 3usize),
                (19, 19),
                (20, 20),
                (21, 7),
                (64, 16),
                (4096, 512),
            ] {
                let par_out = dir
                    .path()
                    .join(format!("par_k{k}_{batch_bases}_{sub_chunk_bases}.nmap"));
                let par_hdr = build_mappability_with_pass2_params(
                    &fasta_path,
                    k,
                    &par_out,
                    None,
                    batch_bases,
                    sub_chunk_bases,
                )
                .unwrap();
                let par_bytes = fs::read(&par_out).unwrap();

                assert_eq!(
                    par_hdr, seq_hdr,
                    "header mismatch for k={k} batch={batch_bases} sub={sub_chunk_bases}"
                );
                assert_eq!(
                    par_bytes, seq_bytes,
                    "byte mismatch for k={k} batch={batch_bases} sub={sub_chunk_bases}"
                );
            }
        }
    }

    #[test]
    fn empty_contig_only_nmap_and_corrupt_bucket_file() {
        let dir = TempDir::new().unwrap();

        // 1. FASTA with only zero-length contigs builds and opens cleanly.
        let empty_fa = dir.path().join("empty_contigs.fa");
        let empty_nmap = dir.path().join("empty_contigs.nmap");
        fs::write(&empty_fa, ">chrEmpty1\n>chrEmpty2\n").unwrap();

        let hdr = build_mappability(&empty_fa, 20, &empty_nmap, None).unwrap();
        assert_eq!(hdr.total_bases, 0);
        assert_eq!(hdr.unique_plus, 0);
        assert_eq!(hdr.unique_minus, 0);
        assert_eq!(hdr.contigs.len(), 2);
        assert_eq!(hdr.contigs[0].name, "chrEmpty1");
        assert_eq!(hdr.contigs[0].length, 0);
        assert_eq!(hdr.contigs[0].bit_offset, 0);
        assert_eq!(hdr.contigs[1].name, "chrEmpty2");
        assert_eq!(hdr.contigs[1].length, 0);
        assert_eq!(hdr.contigs[1].bit_offset, 0);

        let reader = MappabilityReader::open(&empty_nmap).unwrap();
        reader
            .validate_contigs(&[("chrEmpty1".into(), 0), ("chrEmpty2".into(), 0)])
            .unwrap();
        assert!(reader
            .masked_positions("chrEmpty1", 0, 0, true)
            .unwrap()
            .is_empty());
        assert!(reader
            .masked_positions_bytes("chrEmpty2", 0, 0, false)
            .unwrap()
            .is_empty());
        let (packed, offsets) = reader
            .masked_positions_batch(&[("chrEmpty1", 0, 0, true), ("chrEmpty2", 0, 0, false)])
            .unwrap();
        assert!(packed.is_empty());
        assert_eq!(offsets, vec![0, 0, 0]);
        assert!(matches!(
            reader.is_unique("chrEmpty1", 0, true),
            Err(NascaError::InvalidInput(_))
        ));
        assert!(matches!(
            reader.masked_positions("chrEmpty1", 0, 1, true),
            Err(NascaError::InvalidInput(_))
        ));

        // 2. Corrupt bucket file whose byte length is not divisible by 8 returns Format error.
        let bad_bucket_dir = dir.path().join("bad_buckets");
        fs::create_dir_all(&bad_bucket_dir).unwrap();
        fs::write(
            bad_bucket_dir.join("bucket_000.bin"),
            [1u8, 2, 3, 4, 5, 6, 7],
        )
        .unwrap();
        assert!(matches!(
            collect_bucket_duplicates_with_budget(&bad_bucket_dir, 64 * 1024),
            Err(NascaError::Format(_))
        ));
    }
}
