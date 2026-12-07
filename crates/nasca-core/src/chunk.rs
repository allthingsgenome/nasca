use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use lru::LruCache;
use memmap2::Mmap;
use xxhash_rust::xxh64::xxh64;
use zstd::bulk::{Compressor, Decompressor};

use crate::io_util::{
    create_sibling_temp_file, finalize_hashed_temp_file, mmap_file_min_len, read_u32_le,
    read_u64_le, TempFileGuard,
};
use crate::kmer::{validate_k, MAX_K, MIN_K};
use crate::{NascaError, Result};

pub const NSC_MAGIC: &[u8; 8] = b"NASCA001";
pub const NSC_VERSION: u16 = 1;
pub const DEFAULT_BLOCK_SIZE: u32 = 512;
pub const DEFAULT_POSTING_BLOCK_SIZE: u32 = 4096;
pub const DEFAULT_PAGE_SIZE: u32 = 1024;
pub const MAX_BLOCK_SIZE: u32 = 1 << 20;

const HEADER_SIZE: usize = 64;
const CHECKSUM_SIZE: usize = 8;
const ZSTD_LEVEL: i32 = 3;
const CHECKSUM_BUF_BYTES: usize = 256 * 1024;

/// Fixed metadata header stored in the first 64 bytes of a `.nsc` chunk file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkHeader {
    pub version: u16,
    pub k: u8,
    pub block_size: u32,
    pub posting_block_size: u32,
    pub page_size: u32,
    pub n_kmers: u64,
    pub n_postings: u64,
    pub n_libraries: u32,
    pub flags: u32,
    pub footer_offset: u64,
}

/// Summary metadata returned after writing a `.nsc` chunk file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkMeta {
    pub header: ChunkHeader,
    pub library_ids: Vec<u32>,
    pub checksum_xxh64: u64,
    pub file_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BlockSpan {
    offset: u64,
    compressed_len: u32,
    uncompressed_len: u32,
}

fn encode_header(h: &ChunkHeader) -> [u8; HEADER_SIZE] {
    let mut buf = [0u8; HEADER_SIZE];
    buf[0..8].copy_from_slice(NSC_MAGIC);
    buf[8..10].copy_from_slice(&h.version.to_le_bytes());
    buf[10] = h.k;
    buf[11] = 0;
    buf[12..16].copy_from_slice(&h.block_size.to_le_bytes());
    buf[16..20].copy_from_slice(&h.posting_block_size.to_le_bytes());
    buf[20..24].copy_from_slice(&h.page_size.to_le_bytes());
    buf[24..32].copy_from_slice(&h.n_kmers.to_le_bytes());
    buf[32..40].copy_from_slice(&h.n_postings.to_le_bytes());
    buf[40..44].copy_from_slice(&h.n_libraries.to_le_bytes());
    buf[44..48].copy_from_slice(&h.flags.to_le_bytes());
    buf[48..56].copy_from_slice(&h.footer_offset.to_le_bytes());
    buf
}

fn decode_header(bytes: &[u8]) -> Result<ChunkHeader> {
    if bytes.len() < HEADER_SIZE {
        return Err(NascaError::Format(
            "file smaller than 64-byte header".into(),
        ));
    }
    if &bytes[0..8] != NSC_MAGIC {
        return Err(NascaError::Format("invalid .nsc magic header".into()));
    }
    let version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if version != NSC_VERSION {
        return Err(NascaError::Format(format!(
            "unsupported .nsc version {version}"
        )));
    }
    let k = bytes[10];
    if !(MIN_K..=MAX_K).contains(&k) {
        return Err(NascaError::Format(format!(
            "invalid k={k} in .nsc header (expected [{MIN_K}, {MAX_K}])"
        )));
    }
    if bytes[11] != 0 {
        return Err(NascaError::Format(
            "invalid reserved byte in .nsc header".into(),
        ));
    }
    let block_size = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
    let posting_block_size = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let page_size = u32::from_le_bytes(bytes[20..24].try_into().unwrap());
    if block_size == 0
        || block_size > MAX_BLOCK_SIZE
        || posting_block_size == 0
        || posting_block_size > MAX_BLOCK_SIZE
        || page_size < 2
    {
        return Err(NascaError::Format(format!(
            "invalid block/page parameters: B={block_size}, B_p={posting_block_size}, P={page_size} (max block size {MAX_BLOCK_SIZE})"
        )));
    }
    let n_kmers = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
    let n_postings = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
    let n_libraries = u32::from_le_bytes(bytes[40..44].try_into().unwrap());
    if n_libraries > u16::MAX as u32 {
        return Err(NascaError::Format(format!(
            "n_libraries={n_libraries} exceeds u16::MAX"
        )));
    }
    if n_kmers == u64::MAX {
        return Err(NascaError::Format("n_kmers overflow".into()));
    }
    if n_kmers == 0 && n_postings != 0 {
        return Err(NascaError::Format(
            "non-zero postings in empty chunk header".into(),
        ));
    }
    if n_kmers > n_postings {
        return Err(NascaError::Format(format!(
            "n_kmers={n_kmers} exceeds n_postings={n_postings}"
        )));
    }
    if n_kmers > 0 && n_libraries == 0 {
        return Err(NascaError::Format(
            "non-empty chunk header has 0 libraries".into(),
        ));
    }
    let flags = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    if flags != 0 {
        return Err(NascaError::Format(format!("unsupported flags={flags}")));
    }
    let footer_offset = u64::from_le_bytes(bytes[48..56].try_into().unwrap());
    if bytes[56..64] != [0u8; 8] {
        return Err(NascaError::Format(
            "invalid reserved bytes in .nsc header".into(),
        ));
    }

    Ok(ChunkHeader {
        version,
        k,
        block_size,
        posting_block_size,
        page_size,
        n_kmers,
        n_postings,
        n_libraries,
        flags,
        footer_offset,
    })
}

#[inline]
fn encode_uleb128_u64(mut val: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

#[inline]
fn encode_uleb128_u32(val: u32, out: &mut Vec<u8>) {
    encode_uleb128_u64(val as u64, out);
}

#[inline]
fn decode_uleb128_u64(bytes: &[u8], pos: &mut usize) -> Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let byte = *bytes
            .get(*pos)
            .ok_or_else(|| NascaError::Format("truncated varint".into()))?;
        *pos += 1;
        if shift == 63 && byte > 1 {
            return Err(NascaError::Format("varint u64 overflow".into()));
        }
        val |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift > 63 {
            return Err(NascaError::Format("varint u64 overflow".into()));
        }
    }
}

#[inline]
fn decode_uleb128_u32(bytes: &[u8], pos: &mut usize) -> Result<u32> {
    let v = decode_uleb128_u64(bytes, pos)?;
    u32::try_from(v).map_err(|_| NascaError::Format("varint u32 overflow".into()))
}

#[inline]
fn zigzag_encode_i32(n: i32) -> u32 {
    ((n << 1) ^ (n >> 31)) as u32
}

#[inline]
fn zigzag_decode_i32(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

#[inline]
fn max_u64_delta_block_bytes(block_len: usize) -> usize {
    8usize.saturating_add(block_len.saturating_sub(1).saturating_mul(10))
}

#[inline]
fn max_d_libs_block_bytes(block_len: usize) -> usize {
    2usize.saturating_add(block_len.saturating_sub(1).saturating_mul(3))
}

#[inline]
fn max_d_counts_block_bytes(block_len: usize) -> usize {
    block_len.saturating_mul(5)
}

fn encode_u64_delta_block(
    values: &[u64],
    raw_buf: &mut Vec<u8>,
    compressor: &mut Compressor<'_>,
) -> Result<(Vec<u8>, usize)> {
    debug_assert!(!values.is_empty());
    raw_buf.clear();
    raw_buf.extend_from_slice(&values[0].to_le_bytes());
    for w in values.windows(2) {
        encode_uleb128_u64(w[1] - w[0], raw_buf);
    }
    let compressed = compressor.compress(raw_buf).map_err(NascaError::Io)?;
    Ok((compressed, raw_buf.len()))
}

fn decode_u64_delta_block(
    decompressor: &mut Decompressor<'_>,
    compressed: &[u8],
    uncompressed_len: usize,
    expected_count: usize,
    strictly_increasing: bool,
) -> Result<Vec<u64>> {
    let min_bytes = 8usize.saturating_add(expected_count.saturating_sub(1));
    if expected_count == 0
        || uncompressed_len < min_bytes
        || uncompressed_len > max_u64_delta_block_bytes(expected_count)
    {
        return Err(NascaError::Format(
            "invalid u64 delta block metadata".into(),
        ));
    }
    let decompressed = decompressor
        .decompress(compressed, uncompressed_len)
        .map_err(|e| NascaError::Format(format!("zstd decompress u64 block failed: {e}")))?;
    if decompressed.len() != uncompressed_len {
        return Err(NascaError::Format(
            "decompressed u64 block length mismatch".into(),
        ));
    }

    let mut out = Vec::with_capacity(expected_count);
    let mut cur = u64::from_le_bytes(decompressed[0..8].try_into().unwrap());
    out.push(cur);

    let mut pos = 8usize;
    for _ in 1..expected_count {
        let delta = decode_uleb128_u64(&decompressed, &mut pos)?;
        if strictly_increasing && delta == 0 {
            return Err(NascaError::Format(
                "non-increasing k-mer delta in I block".into(),
            ));
        }
        cur = cur
            .checked_add(delta)
            .ok_or_else(|| NascaError::Format("u64 delta overflow in block".into()))?;
        out.push(cur);
    }
    if pos != decompressed.len() {
        return Err(NascaError::Format(
            "trailing bytes in u64 delta block".into(),
        ));
    }
    Ok(out)
}

fn encode_d_libs_block(
    libs: &[u16],
    raw_buf: &mut Vec<u8>,
    compressor: &mut Compressor<'_>,
) -> Result<(Vec<u8>, usize)> {
    debug_assert!(!libs.is_empty());
    raw_buf.clear();
    raw_buf.extend_from_slice(&libs[0].to_le_bytes());
    for w in libs.windows(2) {
        let delta = (w[1] as i32) - (w[0] as i32);
        encode_uleb128_u32(zigzag_encode_i32(delta), raw_buf);
    }
    let compressed = compressor.compress(raw_buf).map_err(NascaError::Io)?;
    Ok((compressed, raw_buf.len()))
}

fn decode_d_libs_block(
    decompressor: &mut Decompressor<'_>,
    compressed: &[u8],
    uncompressed_len: usize,
    expected_count: usize,
    n_libraries: u32,
) -> Result<Vec<u16>> {
    let min_bytes = 2usize.saturating_add(expected_count.saturating_sub(1));
    if expected_count == 0
        || uncompressed_len < min_bytes
        || uncompressed_len > max_d_libs_block_bytes(expected_count)
    {
        return Err(NascaError::Format("invalid D_libs block metadata".into()));
    }
    let decompressed = decompressor
        .decompress(compressed, uncompressed_len)
        .map_err(|e| NascaError::Format(format!("zstd decompress D_libs block failed: {e}")))?;
    if decompressed.len() != uncompressed_len {
        return Err(NascaError::Format(
            "decompressed D_libs block length mismatch".into(),
        ));
    }

    let mut out = Vec::with_capacity(expected_count);
    let first = u16::from_le_bytes([decompressed[0], decompressed[1]]);
    if (first as u32) >= n_libraries {
        return Err(NascaError::Format(
            "D_libs entry exceeds n_libraries".into(),
        ));
    }
    out.push(first);

    let mut prev = first as i32;
    let mut pos = 2usize;
    for _ in 1..expected_count {
        let z = decode_uleb128_u32(&decompressed, &mut pos)?;
        let next = prev
            .checked_add(zigzag_decode_i32(z))
            .ok_or_else(|| NascaError::Format("decoded D_libs delta overflow".into()))?;
        if next < 0 || (next as u32) >= n_libraries {
            return Err(NascaError::Format(
                "decoded D_libs index out of library bounds".into(),
            ));
        }
        out.push(next as u16);
        prev = next;
    }
    if pos != decompressed.len() {
        return Err(NascaError::Format("trailing bytes in D_libs block".into()));
    }
    Ok(out)
}

fn encode_d_counts_block(
    counts: &[u32],
    raw_buf: &mut Vec<u8>,
    compressor: &mut Compressor<'_>,
) -> Result<(Vec<u8>, usize)> {
    debug_assert!(!counts.is_empty());
    raw_buf.clear();
    for &c in counts {
        encode_uleb128_u32(c, raw_buf);
    }
    let compressed = compressor.compress(raw_buf).map_err(NascaError::Io)?;
    Ok((compressed, raw_buf.len()))
}

fn decode_d_counts_block(
    decompressor: &mut Decompressor<'_>,
    compressed: &[u8],
    uncompressed_len: usize,
    expected_count: usize,
) -> Result<Vec<u32>> {
    if expected_count == 0
        || uncompressed_len < expected_count
        || uncompressed_len > max_d_counts_block_bytes(expected_count)
    {
        return Err(NascaError::Format("invalid D_counts block metadata".into()));
    }
    let decompressed = decompressor
        .decompress(compressed, uncompressed_len)
        .map_err(|e| NascaError::Format(format!("zstd decompress D_counts block failed: {e}")))?;
    if decompressed.len() != uncompressed_len {
        return Err(NascaError::Format(
            "decompressed D_counts block length mismatch".into(),
        ));
    }

    let mut out = Vec::with_capacity(expected_count);
    let mut pos = 0usize;
    for _ in 0..expected_count {
        let c = decode_uleb128_u32(&decompressed, &mut pos)?;
        if c == 0 {
            return Err(NascaError::Format("zero count in D_counts block".into()));
        }
        out.push(c);
    }
    if pos != decompressed.len() {
        return Err(NascaError::Format(
            "trailing bytes in D_counts block".into(),
        ));
    }
    Ok(out)
}

fn validate_library_ids(library_ids: &[u32]) -> Result<()> {
    if library_ids.len() > u16::MAX as usize {
        return Err(NascaError::InvalidInput(format!(
            "too many libraries: {} (max {})",
            library_ids.len(),
            u16::MAX
        )));
    }
    let mut seen = HashSet::with_capacity(library_ids.len());
    for &id in library_ids {
        if !seen.insert(id) {
            return Err(NascaError::InvalidInput(format!(
                "duplicate library_id {id}"
            )));
        }
    }
    Ok(())
}

fn build_page_levels(level0: Vec<u64>, page_size: usize) -> Vec<Vec<u64>> {
    if level0.is_empty() {
        return Vec::new();
    }
    let mut levels = Vec::new();
    levels.push(level0);
    while levels.last().unwrap().len() >= page_size {
        let prev = levels.last().unwrap();
        let next: Vec<u64> = prev.chunks(page_size).map(|c| *c.last().unwrap()).collect();
        levels.push(next);
    }
    // Store root-first so searches descend `page_levels[0..]`.
    levels.reverse();
    levels
}

fn write_all_u64_le<W: Write>(w: &mut W, pos: &mut u64, val: u64) -> Result<()> {
    w.write_all(&val.to_le_bytes())?;
    *pos += 8;
    Ok(())
}

fn write_all_u32_le<W: Write>(w: &mut W, pos: &mut u64, val: u32) -> Result<()> {
    w.write_all(&val.to_le_bytes())?;
    *pos += 4;
    Ok(())
}

fn write_block_table<W: Write>(w: &mut W, pos: &mut u64, spans: &[BlockSpan]) -> Result<()> {
    write_all_u64_le(w, pos, spans.len() as u64)?;
    for s in spans {
        write_all_u64_le(w, pos, s.offset)?;
        write_all_u32_le(w, pos, s.compressed_len)?;
        write_all_u32_le(w, pos, s.uncompressed_len)?;
    }
    Ok(())
}

fn read_block_table(
    bytes: &[u8],
    cursor: &mut usize,
    expected_count: u64,
    data_start: u64,
    data_end: u64,
    max_block_uncompressed: usize,
) -> Result<Vec<BlockSpan>> {
    let count = read_u64_le(bytes, cursor)?;
    if count != expected_count {
        return Err(NascaError::Format(format!(
            "block table length mismatch: expected {expected_count}, got {count}"
        )));
    }
    let remaining = bytes.len().saturating_sub(*cursor);
    let required = usize::try_from(count)
        .ok()
        .and_then(|c| c.checked_mul(16))
        .ok_or_else(|| NascaError::Format("block table byte count overflow".into()))?;
    if required > remaining {
        return Err(NascaError::Format("truncated block offset table".into()));
    }

    let mut spans = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let offset = read_u64_le(bytes, cursor)?;
        let compressed_len = read_u32_le(bytes, cursor)?;
        let uncompressed_len = read_u32_le(bytes, cursor)?;
        let end = offset
            .checked_add(compressed_len as u64)
            .ok_or_else(|| NascaError::Format("block span end overflow".into()))?;
        if offset < data_start || end > data_end {
            return Err(NascaError::Format(
                "block span points outside data section".into(),
            ));
        }
        if uncompressed_len == 0 || (uncompressed_len as usize) > max_block_uncompressed {
            return Err(NascaError::Format(format!(
                "invalid block uncompressed length {uncompressed_len} (max {max_block_uncompressed})"
            )));
        }
        spans.push(BlockSpan {
            offset,
            compressed_len,
            uncompressed_len,
        });
    }
    Ok(spans)
}

/// Streaming atomic `.nsc` chunk writer accepting strictly increasing *k*-mers.
pub(crate) struct ChunkStreamWriter {
    target_path: PathBuf,
    temp_guard: TempFileGuard,
    writer: BufWriter<File>,
    pos: u64,
    k: u8,
    block_size: u32,
    posting_block_size: u32,
    page_size: u32,
    library_ids: Vec<u32>,
    n_kmers: u64,
    n_postings: u64,
    last_kmer: Option<u64>,
    last_page_kmer: u64,
    i_buf: Vec<u64>,
    p_buf: Vec<u64>,
    d_libs_buf: Vec<u16>,
    d_counts_buf: Vec<u32>,
    raw_scratch: Vec<u8>,
    compressor: Compressor<'static>,
    i_spans: Vec<BlockSpan>,
    p_spans: Vec<BlockSpan>,
    d_libs_spans: Vec<BlockSpan>,
    d_counts_spans: Vec<BlockSpan>,
    page_level0: Vec<u64>,
}

impl ChunkStreamWriter {
    /// Create a new streaming writer for `library_ids` and *k*-mer length `k`.
    pub(crate) fn new(path: &Path, k: u8, library_ids: &[u32]) -> Result<Self> {
        Self::with_params(
            path,
            k,
            library_ids,
            DEFAULT_BLOCK_SIZE,
            DEFAULT_POSTING_BLOCK_SIZE,
            DEFAULT_PAGE_SIZE,
        )
    }

    pub(crate) fn with_params(
        path: &Path,
        k: u8,
        library_ids: &[u32],
        block_size: u32,
        posting_block_size: u32,
        page_size: u32,
    ) -> Result<Self> {
        validate_k(k)?;
        validate_library_ids(library_ids)?;
        if block_size == 0
            || block_size > MAX_BLOCK_SIZE
            || posting_block_size == 0
            || posting_block_size > MAX_BLOCK_SIZE
            || page_size < 2
        {
            return Err(NascaError::InvalidInput(format!(
                "invalid chunk framing parameters: B={block_size}, B_p={posting_block_size}, P={page_size} (max block size {MAX_BLOCK_SIZE})"
            )));
        }

        let (file, temp_guard) = create_sibling_temp_file(path, ".nsc.tmp")?;
        let mut writer = BufWriter::new(file);

        // Write 64-byte placeholder header; patched in `finish()`.
        writer.write_all(&[0u8; HEADER_SIZE])?;
        let mut pos = HEADER_SIZE as u64;

        // Section 1: Library Table.
        for &lib_id in library_ids {
            write_all_u32_le(&mut writer, &mut pos, lib_id)?;
        }

        let compressor = Compressor::new(ZSTD_LEVEL).map_err(NascaError::Io)?;
        let mut p_buf = Vec::with_capacity(block_size as usize);
        p_buf.push(0); // P[0] = 0

        let mut sw = Self {
            target_path: path.to_path_buf(),
            temp_guard,
            writer,
            pos,
            k,
            block_size,
            posting_block_size,
            page_size,
            library_ids: library_ids.to_vec(),
            n_kmers: 0,
            n_postings: 0,
            last_kmer: None,
            last_page_kmer: 0,
            i_buf: Vec::with_capacity(block_size as usize),
            p_buf,
            d_libs_buf: Vec::with_capacity(posting_block_size as usize),
            d_counts_buf: Vec::with_capacity(posting_block_size as usize),
            raw_scratch: Vec::with_capacity(max_d_counts_block_bytes(posting_block_size as usize)),
            compressor,
            i_spans: Vec::new(),
            p_spans: Vec::new(),
            d_libs_spans: Vec::new(),
            d_counts_spans: Vec::new(),
            page_level0: Vec::new(),
        };
        if block_size == 1 {
            sw.flush_p_block()?;
        }
        Ok(sw)
    }

    fn write_block(&mut self, compressed: &[u8], uncompressed_len: usize) -> Result<BlockSpan> {
        let offset = self.pos;
        let compressed_len = u32::try_from(compressed.len())
            .map_err(|_| NascaError::Format("compressed block length exceeds u32".into()))?;
        let uncompressed_len = u32::try_from(uncompressed_len)
            .map_err(|_| NascaError::Format("uncompressed block length exceeds u32".into()))?;
        self.writer.write_all(compressed)?;
        self.pos += compressed.len() as u64;
        Ok(BlockSpan {
            offset,
            compressed_len,
            uncompressed_len,
        })
    }

    fn flush_i_block(&mut self) -> Result<()> {
        if self.i_buf.is_empty() {
            return Ok(());
        }
        let (compressed, raw_len) =
            encode_u64_delta_block(&self.i_buf, &mut self.raw_scratch, &mut self.compressor)?;
        let span = self.write_block(&compressed, raw_len)?;
        self.i_spans.push(span);
        self.i_buf.clear();
        Ok(())
    }

    fn flush_p_block(&mut self) -> Result<()> {
        if self.p_buf.is_empty() {
            return Ok(());
        }
        let (compressed, raw_len) =
            encode_u64_delta_block(&self.p_buf, &mut self.raw_scratch, &mut self.compressor)?;
        let span = self.write_block(&compressed, raw_len)?;
        self.p_spans.push(span);
        self.p_buf.clear();
        Ok(())
    }

    fn flush_d_blocks(&mut self) -> Result<()> {
        if self.d_libs_buf.is_empty() {
            return Ok(());
        }
        let (libs_comp, libs_raw_len) = encode_d_libs_block(
            &self.d_libs_buf,
            &mut self.raw_scratch,
            &mut self.compressor,
        )?;
        let libs_span = self.write_block(&libs_comp, libs_raw_len)?;
        self.d_libs_spans.push(libs_span);

        let (cnt_comp, cnt_raw_len) = encode_d_counts_block(
            &self.d_counts_buf,
            &mut self.raw_scratch,
            &mut self.compressor,
        )?;
        let cnt_span = self.write_block(&cnt_comp, cnt_raw_len)?;
        self.d_counts_spans.push(cnt_span);

        self.d_libs_buf.clear();
        self.d_counts_buf.clear();
        Ok(())
    }

    /// Append one unique `kmer` and its strictly-increasing `(local_lib_idx, count)` postings.
    pub(crate) fn push_kmer(&mut self, kmer: u64, postings: &[(u16, u32)]) -> Result<()> {
        if postings.is_empty() {
            return Err(NascaError::InvalidInput(
                "push_kmer postings must not be empty".into(),
            ));
        }
        if let Some(prev) = self.last_kmer {
            if kmer <= prev {
                return Err(NascaError::InvalidInput(format!(
                    "k-mers must be strictly increasing (got {kmer} after {prev})"
                )));
            }
        }
        let n_libs = self.library_ids.len();
        let mut prev_lib: Option<u16> = None;
        for &(lib_idx, count) in postings {
            if (lib_idx as usize) >= n_libs {
                return Err(NascaError::InvalidInput(format!(
                    "local_lib_idx {lib_idx} out of bounds for {n_libs} libraries"
                )));
            }
            if let Some(p) = prev_lib {
                if lib_idx <= p {
                    return Err(NascaError::InvalidInput(format!(
                        "posting local_lib_idx must be strictly increasing (got {lib_idx} after {p})"
                    )));
                }
            }
            if count == 0 {
                return Err(NascaError::InvalidInput("posting count must be > 0".into()));
            }
            prev_lib = Some(lib_idx);
        }

        self.last_kmer = Some(kmer);
        self.last_page_kmer = kmer;
        self.n_kmers += 1;
        if self.n_kmers.is_multiple_of(self.page_size as u64) {
            self.page_level0.push(kmer);
        }

        self.i_buf.push(kmer);
        if self.i_buf.len() == self.block_size as usize {
            self.flush_i_block()?;
        }

        for &(lib_idx, count) in postings {
            self.d_libs_buf.push(lib_idx);
            self.d_counts_buf.push(count);
            self.n_postings += 1;
            if self.d_libs_buf.len() == self.posting_block_size as usize {
                self.flush_d_blocks()?;
            }
        }

        self.p_buf.push(self.n_postings);
        if self.p_buf.len() == self.block_size as usize {
            self.flush_p_block()?;
        }

        Ok(())
    }

    /// Finalize blocks, page index `H`, footer, `xxHash64` checksum, `sync_all`, and atomic rename.
    pub(crate) fn finish(mut self) -> Result<ChunkMeta> {
        self.flush_i_block()?;
        self.flush_p_block()?;
        self.flush_d_blocks()?;

        if self.n_kmers > 0 && !self.n_kmers.is_multiple_of(self.page_size as u64) {
            self.page_level0.push(self.last_page_kmer);
        }

        let page_index_offset = self.pos;
        let page_levels = build_page_levels(
            std::mem::take(&mut self.page_level0),
            self.page_size as usize,
        );
        write_all_u32_le(&mut self.writer, &mut self.pos, page_levels.len() as u32)?;
        for lvl in &page_levels {
            write_all_u64_le(&mut self.writer, &mut self.pos, lvl.len() as u64)?;
            for &entry in lvl {
                write_all_u64_le(&mut self.writer, &mut self.pos, entry)?;
            }
        }

        let footer_offset = self.pos;
        write_all_u64_le(&mut self.writer, &mut self.pos, page_index_offset)?;
        write_block_table(&mut self.writer, &mut self.pos, &self.i_spans)?;
        write_block_table(&mut self.writer, &mut self.pos, &self.p_spans)?;
        write_block_table(&mut self.writer, &mut self.pos, &self.d_libs_spans)?;
        write_block_table(&mut self.writer, &mut self.pos, &self.d_counts_spans)?;
        let payload_end = self.pos;

        let header = ChunkHeader {
            version: NSC_VERSION,
            k: self.k,
            block_size: self.block_size,
            posting_block_size: self.posting_block_size,
            page_size: self.page_size,
            n_kmers: self.n_kmers,
            n_postings: self.n_postings,
            n_libraries: self.library_ids.len() as u32,
            flags: 0,
            footer_offset,
        };

        let header_bytes = encode_header(&header);
        // Compute xxHash64 over exact bytes [0..payload_end] so it matches verify_checksum().
        let checksum_xxh64 = finalize_hashed_temp_file(
            self.writer,
            &header_bytes,
            payload_end,
            CHECKSUM_BUF_BYTES,
            self.temp_guard,
            &self.target_path,
        )?;

        Ok(ChunkMeta {
            header,
            library_ids: self.library_ids,
            checksum_xxh64,
            file_bytes: payload_end + CHECKSUM_SIZE as u64,
        })
    }
}

fn normalize_library_entries(entries: &[(u64, u32)]) -> Cow<'_, [(u64, u32)]> {
    let is_strictly_sorted_positive =
        entries.iter().all(|&(_, c)| c > 0) && entries.windows(2).all(|w| w[0].0 < w[1].0);
    if is_strictly_sorted_positive {
        return Cow::Borrowed(entries);
    }

    let mut filtered: Vec<(u64, u32)> = entries.iter().copied().filter(|&(_, c)| c > 0).collect();
    filtered.sort_unstable_by_key(|&(kmer, _)| kmer);
    let mut coalesced: Vec<(u64, u32)> = Vec::with_capacity(filtered.len());
    for (kmer, count) in filtered {
        if let Some((last_k, last_c)) = coalesced.last_mut() {
            if *last_k == kmer {
                *last_c = last_c.saturating_add(count);
                continue;
            }
        }
        coalesced.push((kmer, count));
    }
    Cow::Owned(coalesced)
}

/// Write an immutable `.nsc` CSR chunk atomically from per-library `(kmer, count)` slices.
pub fn write_chunk_slices<S: AsRef<[(u64, u32)]>>(
    path: &Path,
    k: u8,
    libraries: &[(u32, S)],
) -> Result<ChunkMeta> {
    validate_k(k)?;
    let library_ids: Vec<u32> = libraries.iter().map(|(id, _)| *id).collect();
    validate_library_ids(&library_ids)?;

    let normalized: Vec<Cow<'_, [(u64, u32)]>> = libraries
        .iter()
        .map(|(_, entries)| normalize_library_entries(entries.as_ref()))
        .collect();

    let mut positions = vec![0usize; normalized.len()];
    let mut heap: BinaryHeap<Reverse<(u64, u16)>> = BinaryHeap::with_capacity(normalized.len());
    for (lib_idx, slice) in normalized.iter().enumerate() {
        if let Some(&(kmer, _)) = slice.first() {
            heap.push(Reverse((kmer, lib_idx as u16)));
        }
    }

    let mut writer = ChunkStreamWriter::new(path, k, &library_ids)?;
    let mut postings_buf: Vec<(u16, u32)> = Vec::with_capacity(normalized.len().min(64));

    while let Some(&Reverse((kmer, _))) = heap.peek() {
        postings_buf.clear();
        while let Some(&Reverse((top_kmer, lib_idx))) = heap.peek() {
            if top_kmer != kmer {
                break;
            }
            heap.pop();
            let idx = lib_idx as usize;
            let pos = positions[idx];
            let (_, count) = normalized[idx][pos];
            postings_buf.push((lib_idx, count));

            let next_pos = pos + 1;
            positions[idx] = next_pos;
            if let Some(&(next_kmer, _)) = normalized[idx].get(next_pos) {
                heap.push(Reverse((next_kmer, lib_idx)));
            }
        }
        writer.push_kmer(kmer, &postings_buf)?;
    }

    writer.finish()
}

/// Write an immutable `.nsc` CSR chunk atomically from per-library `(kmer, count)` vectors.
pub fn write_chunk(path: &Path, k: u8, libraries: &[(u32, Vec<(u64, u32)>)]) -> Result<ChunkMeta> {
    write_chunk_slices(path, k, libraries)
}

fn parse_page_index(bytes: &[u8], header: &ChunkHeader) -> Result<Vec<Vec<u64>>> {
    let mut cursor = 0usize;
    let num_levels = read_u32_le(bytes, &mut cursor)? as usize;

    if header.n_kmers == 0 {
        if num_levels != 0 || cursor != bytes.len() {
            return Err(NascaError::Format(
                "non-empty page index in empty chunk".into(),
            ));
        }
        return Ok(Vec::new());
    }
    if num_levels == 0 {
        return Err(NascaError::Format(
            "missing page index in non-empty chunk".into(),
        ));
    }
    let min_required = num_levels
        .checked_mul(16)
        .ok_or_else(|| NascaError::Format("page index level count overflow".into()))?;
    if min_required > bytes.len().saturating_sub(cursor) {
        return Err(NascaError::Format("truncated page index levels".into()));
    }

    let mut levels = Vec::with_capacity(num_levels);
    for _ in 0..num_levels {
        let len = read_u64_le(bytes, &mut cursor)?;
        if len == 0 {
            return Err(NascaError::Format("empty page index level".into()));
        }
        let remaining = bytes.len().saturating_sub(cursor);
        let required = usize::try_from(len)
            .ok()
            .and_then(|l| l.checked_mul(8))
            .ok_or_else(|| NascaError::Format("page index level size overflow".into()))?;
        if required > remaining {
            return Err(NascaError::Format("truncated page index level".into()));
        }
        let mut level = Vec::with_capacity(len as usize);
        let mut prev: Option<u64> = None;
        for _ in 0..len {
            let v = read_u64_le(bytes, &mut cursor)?;
            if let Some(p) = prev {
                if v <= p {
                    return Err(NascaError::Format(
                        "non-increasing entries in page index".into(),
                    ));
                }
            }
            prev = Some(v);
            level.push(v);
        }
        levels.push(level);
    }

    if cursor != bytes.len() {
        return Err(NascaError::Format(
            "trailing bytes in page index section".into(),
        ));
    }

    let page_size = header.page_size as usize;
    if levels[0].len() >= page_size {
        return Err(NascaError::Format(
            "page index root level exceeds page_size".into(),
        ));
    }
    let expected_leaf = usize::try_from(header.n_kmers.div_ceil(page_size as u64))
        .map_err(|_| NascaError::Format("page index leaf level size overflow".into()))?;
    if levels.last().unwrap().len() != expected_leaf {
        return Err(NascaError::Format(
            "page index leaf level length mismatch".into(),
        ));
    }
    for w in levels.windows(2) {
        let expected_parent = w[1].len().div_ceil(page_size);
        if w[0].len() != expected_parent {
            return Err(NascaError::Format(
                "inconsistent parent/child lengths in page index".into(),
            ));
        }
        for (&parent, children) in w[0].iter().zip(w[1].chunks(page_size)) {
            if parent != *children.last().unwrap() {
                return Err(NascaError::Format(
                    "page index parent key does not match child span maximum".into(),
                ));
            }
        }
    }

    Ok(levels)
}

struct ParsedChunkFooter {
    page_index_offset: u64,
    i_blocks: Vec<BlockSpan>,
    p_blocks: Vec<BlockSpan>,
    d_libs_blocks: Vec<BlockSpan>,
    d_counts_blocks: Vec<BlockSpan>,
}

fn parse_library_table(bytes: &[u8], n_libraries: u32) -> Result<Vec<u32>> {
    let mut cursor = HEADER_SIZE;
    let mut library_ids = Vec::with_capacity(n_libraries as usize);
    let mut seen_libs = HashSet::with_capacity(n_libraries as usize);
    for _ in 0..n_libraries {
        let id = read_u32_le(bytes, &mut cursor)?;
        if !seen_libs.insert(id) {
            return Err(NascaError::Format(format!(
                "duplicate library_id {id} in chunk library table"
            )));
        }
        library_ids.push(id);
    }
    Ok(library_ids)
}

fn parse_chunk_footer(
    footer_bytes: &[u8],
    header: &ChunkHeader,
    data_start: u64,
) -> Result<ParsedChunkFooter> {
    let mut f_cursor = 0usize;
    let page_index_offset = read_u64_le(footer_bytes, &mut f_cursor)?;
    if page_index_offset < data_start || page_index_offset > header.footer_offset {
        return Err(NascaError::Format(format!(
            "invalid page_index_offset {page_index_offset}"
        )));
    }

    let expected_i = if header.n_kmers == 0 {
        0
    } else {
        header.n_kmers.div_ceil(header.block_size as u64)
    };
    let expected_p = (header.n_kmers + 1).div_ceil(header.block_size as u64);
    let expected_d = if header.n_postings == 0 {
        0
    } else {
        header.n_postings.div_ceil(header.posting_block_size as u64)
    };

    let max_ip_bytes = max_u64_delta_block_bytes(header.block_size as usize);
    let max_dl_bytes = max_d_libs_block_bytes(header.posting_block_size as usize);
    let max_dc_bytes = max_d_counts_block_bytes(header.posting_block_size as usize);

    let i_blocks = read_block_table(
        footer_bytes,
        &mut f_cursor,
        expected_i,
        data_start,
        page_index_offset,
        max_ip_bytes,
    )?;
    let p_blocks = read_block_table(
        footer_bytes,
        &mut f_cursor,
        expected_p,
        data_start,
        page_index_offset,
        max_ip_bytes,
    )?;
    let d_libs_blocks = read_block_table(
        footer_bytes,
        &mut f_cursor,
        expected_d,
        data_start,
        page_index_offset,
        max_dl_bytes,
    )?;
    let d_counts_blocks = read_block_table(
        footer_bytes,
        &mut f_cursor,
        expected_d,
        data_start,
        page_index_offset,
        max_dc_bytes,
    )?;

    if f_cursor != footer_bytes.len() {
        return Err(NascaError::Format("trailing bytes in footer".into()));
    }

    Ok(ParsedChunkFooter {
        page_index_offset,
        i_blocks,
        p_blocks,
        d_libs_blocks,
        d_counts_blocks,
    })
}

/// Immutable, lock-free memory-mapped `.nsc` chunk reader (`Send + Sync`).
pub struct ChunkReader {
    mmap: Mmap,
    header: ChunkHeader,
    library_ids: Vec<u32>,
    page_levels: Vec<Vec<u64>>,
    i_blocks: Vec<BlockSpan>,
    p_blocks: Vec<BlockSpan>,
    d_libs_blocks: Vec<BlockSpan>,
    d_counts_blocks: Vec<BlockSpan>,
    checksum_xxh64: u64,
}

impl ChunkReader {
    /// Open and validate a `.nsc` chunk file, loading header, library table, footer, and page index `H`.
    pub fn open(path: &Path) -> Result<Self> {
        let mmap = mmap_file_min_len(path, HEADER_SIZE + CHECKSUM_SIZE, ".nsc")?;
        let header = decode_header(&mmap)?;
        let payload_end = (mmap.len() - CHECKSUM_SIZE) as u64;
        let lib_table_bytes = (header.n_libraries as u64) * 4;
        let data_start = (HEADER_SIZE as u64)
            .checked_add(lib_table_bytes)
            .ok_or_else(|| NascaError::Format("library table offset overflow".into()))?;

        if header.footer_offset < data_start || header.footer_offset > payload_end {
            return Err(NascaError::Format(format!(
                "invalid footer_offset {} (valid range [{data_start}, {payload_end}])",
                header.footer_offset
            )));
        }

        // Section 1: Library Table.
        let library_ids = parse_library_table(&mmap, header.n_libraries)?;

        // Footer: page_index_offset + block offset tables.
        let footer_bytes = &mmap[header.footer_offset as usize..payload_end as usize];
        let footer = parse_chunk_footer(footer_bytes, &header, data_start)?;

        // Section 5: Hierarchical Page Index H.
        let page_bytes = &mmap[footer.page_index_offset as usize..header.footer_offset as usize];
        let page_levels = parse_page_index(page_bytes, &header)?;

        let checksum_xxh64 =
            u64::from_le_bytes(mmap[payload_end as usize..mmap.len()].try_into().unwrap());

        Ok(Self {
            mmap,
            header,
            library_ids,
            page_levels,
            i_blocks: footer.i_blocks,
            p_blocks: footer.p_blocks,
            d_libs_blocks: footer.d_libs_blocks,
            d_counts_blocks: footer.d_counts_blocks,
            checksum_xxh64,
        })
    }

    /// Verify the trailing `xxHash64` checksum over all preceding bytes of the mapped file.
    pub fn verify_checksum(&self) -> Result<()> {
        let payload = &self.mmap[..self.mmap.len() - CHECKSUM_SIZE];
        let actual = xxh64(payload, 0);
        if actual != self.checksum_xxh64 {
            return Err(NascaError::ChecksumMismatch {
                expected: self.checksum_xxh64,
                actual,
            });
        }
        Ok(())
    }

    /// Return the parsed chunk header.
    pub fn header(&self) -> &ChunkHeader {
        &self.header
    }

    /// Return the slice mapping `local_lib_idx -> global_library_id`.
    pub fn library_ids(&self) -> &[u32] {
        &self.library_ids
    }

    /// Return the trailing `xxHash64` checksum stored in the chunk file.
    pub fn checksum_xxh64(&self) -> u64 {
        self.checksum_xxh64
    }

    /// Return the total mapped file size in bytes.
    pub fn file_bytes(&self) -> u64 {
        self.mmap.len() as u64
    }

    /// Build a [`ChunkMeta`] snapshot from this open reader.
    pub fn meta(&self) -> ChunkMeta {
        ChunkMeta {
            header: self.header.clone(),
            library_ids: self.library_ids.clone(),
            checksum_xxh64: self.checksum_xxh64,
            file_bytes: self.file_bytes(),
        }
    }

    /// Create a thread-local cursor with an independent `LruCache` of `cache_blocks` decompressed blocks.
    pub fn cursor(&self, cache_blocks: usize) -> Result<ChunkCursor<'_>> {
        let cap = NonZeroUsize::new(cache_blocks).unwrap_or(NonZeroUsize::MIN);
        let decompressor = Decompressor::new().map_err(NascaError::Io)?;
        Ok(ChunkCursor {
            reader: self,
            cache: LruCache::new(cap),
            decompressor,
        })
    }

    #[cfg(test)]
    pub(crate) fn page_index_levels(&self) -> usize {
        self.page_levels.len()
    }

    fn locate_page(&self, kmer: u64) -> Option<usize> {
        if self.page_levels.is_empty() {
            return None;
        }
        let page_size = self.header.page_size as usize;
        let mut idx = self.page_levels[0].partition_point(|&m| m < kmer);
        if idx == self.page_levels[0].len() {
            return None;
        }
        for lvl in &self.page_levels[1..] {
            let start = idx.checked_mul(page_size)?;
            if start >= lvl.len() {
                return None;
            }
            let end = (start + page_size).min(lvl.len());
            let local = lvl[start..end].partition_point(|&m| m < kmer);
            if local >= end - start {
                return None;
            }
            idx = start + local;
        }
        Some(idx)
    }

    fn page_max_kmer(&self, page_idx: usize) -> u64 {
        self.page_levels.last().unwrap()[page_idx]
    }

    fn max_kmer(&self) -> Option<u64> {
        self.page_levels
            .first()
            .and_then(|root| root.last().copied())
    }

    fn block_slice(&self, span: BlockSpan) -> &[u8] {
        let start = span.offset as usize;
        let end = start + (span.compressed_len as usize);
        &self.mmap[start..end]
    }
}

/// Validate that a slice of open [`ChunkReader`] handles all match `k` and have disjoint
/// `library_id` sets across chunks.
pub(crate) fn validate_chunk_readers(readers: &[Arc<ChunkReader>], k: u8) -> Result<()> {
    let mut seen_library_ids = HashSet::new();
    for reader in readers {
        let chunk_k = reader.header().k;
        if chunk_k != k {
            return Err(NascaError::InvalidK(format!(
                "chunk has k={chunk_k}, expected k={k}"
            )));
        }
        for &lib_id in reader.library_ids() {
            if !seen_library_ids.insert(lib_id) {
                return Err(NascaError::InvalidInput(format!(
                    "duplicate library_id {lib_id} across chunks"
                )));
            }
        }
    }
    Ok(())
}

/// Open `.nsc` chunks, optionally verify checksums, and validate `k` and cross-chunk `library_id` uniqueness.
pub(crate) fn open_and_validate_chunks(
    paths: &[PathBuf],
    k: u8,
    verify_checksums: bool,
) -> Result<Vec<Arc<ChunkReader>>> {
    let mut readers = Vec::with_capacity(paths.len());
    let mut seen_library_ids = HashSet::new();
    for path in paths {
        let reader = ChunkReader::open(path)?;
        if verify_checksums {
            reader.verify_checksum()?;
        }
        let chunk_k = reader.header().k;
        if chunk_k != k {
            return Err(NascaError::InvalidK(format!(
                "chunk {} has k={chunk_k}, expected k={k}",
                path.display()
            )));
        }
        for &lib_id in reader.library_ids() {
            if !seen_library_ids.insert(lib_id) {
                return Err(NascaError::InvalidInput(format!(
                    "duplicate library_id {lib_id} across chunks"
                )));
            }
        }
        readers.push(Arc::new(reader));
    }
    Ok(readers)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BlockKey {
    I(usize),
    P(usize),
    DLibs(usize),
    DCounts(usize),
}

enum CachedBlock {
    U64(Arc<Vec<u64>>),
    U16(Arc<Vec<u16>>),
    U32(Arc<Vec<u32>>),
}

/// Result entry `(query_idx, [(global_library_id, count)])` from `lookup_sorted_batch`.
pub type BatchHit = (usize, Vec<(u32, u32)>);

/// Per-thread cursor owning an independent `LruCache` of decompressed `.nsc` blocks.
pub struct ChunkCursor<'a> {
    reader: &'a ChunkReader,
    cache: LruCache<BlockKey, CachedBlock>,
    decompressor: Decompressor<'static>,
}

impl<'a> ChunkCursor<'a> {
    fn expected_block_len(total: u64, block_size: u32, block_idx: usize) -> usize {
        let start = (block_idx as u64) * (block_size as u64);
        (total - start).min(block_size as u64) as usize
    }

    fn load_i_block(&mut self, block_idx: usize) -> Result<Arc<Vec<u64>>> {
        if let Some(CachedBlock::U64(v)) = self.cache.get(&BlockKey::I(block_idx)) {
            return Ok(Arc::clone(v));
        }
        let span = *self
            .reader
            .i_blocks
            .get(block_idx)
            .ok_or_else(|| NascaError::Format("I block index out of bounds".into()))?;
        let expected_count = Self::expected_block_len(
            self.reader.header.n_kmers,
            self.reader.header.block_size,
            block_idx,
        );
        let compressed = self.reader.block_slice(span);
        let decoded = Arc::new(decode_u64_delta_block(
            &mut self.decompressor,
            compressed,
            span.uncompressed_len as usize,
            expected_count,
            true,
        )?);
        self.cache.put(
            BlockKey::I(block_idx),
            CachedBlock::U64(Arc::clone(&decoded)),
        );
        Ok(decoded)
    }

    fn load_p_block(&mut self, block_idx: usize) -> Result<Arc<Vec<u64>>> {
        if let Some(CachedBlock::U64(v)) = self.cache.get(&BlockKey::P(block_idx)) {
            return Ok(Arc::clone(v));
        }
        let span = *self
            .reader
            .p_blocks
            .get(block_idx)
            .ok_or_else(|| NascaError::Format("P block index out of bounds".into()))?;
        let expected_count = Self::expected_block_len(
            self.reader.header.n_kmers + 1,
            self.reader.header.block_size,
            block_idx,
        );
        let compressed = self.reader.block_slice(span);
        let decoded = decode_u64_delta_block(
            &mut self.decompressor,
            compressed,
            span.uncompressed_len as usize,
            expected_count,
            false,
        )?;
        if block_idx == 0 && decoded.first().copied() != Some(0) {
            return Err(NascaError::Format(format!(
                "first P offset must be 0, got {}",
                decoded[0]
            )));
        }
        if block_idx + 1 == self.reader.p_blocks.len()
            && decoded.last().copied() != Some(self.reader.header.n_postings)
        {
            return Err(NascaError::Format(format!(
                "last P offset {} does not equal n_postings {}",
                decoded[decoded.len() - 1],
                self.reader.header.n_postings
            )));
        }
        let decoded = Arc::new(decoded);
        self.cache.put(
            BlockKey::P(block_idx),
            CachedBlock::U64(Arc::clone(&decoded)),
        );
        Ok(decoded)
    }

    fn load_d_libs_block(&mut self, block_idx: usize) -> Result<Arc<Vec<u16>>> {
        if let Some(CachedBlock::U16(v)) = self.cache.get(&BlockKey::DLibs(block_idx)) {
            return Ok(Arc::clone(v));
        }
        let span = *self
            .reader
            .d_libs_blocks
            .get(block_idx)
            .ok_or_else(|| NascaError::Format("D_libs block index out of bounds".into()))?;
        let expected_count = Self::expected_block_len(
            self.reader.header.n_postings,
            self.reader.header.posting_block_size,
            block_idx,
        );
        let compressed = self.reader.block_slice(span);
        let decoded = Arc::new(decode_d_libs_block(
            &mut self.decompressor,
            compressed,
            span.uncompressed_len as usize,
            expected_count,
            self.reader.header.n_libraries,
        )?);
        self.cache.put(
            BlockKey::DLibs(block_idx),
            CachedBlock::U16(Arc::clone(&decoded)),
        );
        Ok(decoded)
    }

    fn load_d_counts_block(&mut self, block_idx: usize) -> Result<Arc<Vec<u32>>> {
        if let Some(CachedBlock::U32(v)) = self.cache.get(&BlockKey::DCounts(block_idx)) {
            return Ok(Arc::clone(v));
        }
        let span = *self
            .reader
            .d_counts_blocks
            .get(block_idx)
            .ok_or_else(|| NascaError::Format("D_counts block index out of bounds".into()))?;
        let expected_count = Self::expected_block_len(
            self.reader.header.n_postings,
            self.reader.header.posting_block_size,
            block_idx,
        );
        let compressed = self.reader.block_slice(span);
        let decoded = Arc::new(decode_d_counts_block(
            &mut self.decompressor,
            compressed,
            span.uncompressed_len as usize,
            expected_count,
        )?);
        self.cache.put(
            BlockKey::DCounts(block_idx),
            CachedBlock::U32(Arc::clone(&decoded)),
        );
        Ok(decoded)
    }

    fn p_at(&mut self, idx: u64) -> Result<u64> {
        let bs = self.reader.header.block_size as u64;
        let block_idx = (idx / bs) as usize;
        let in_block = (idx % bs) as usize;
        let block = self.load_p_block(block_idx)?;
        block
            .get(in_block)
            .copied()
            .ok_or_else(|| NascaError::Format("P offset index out of block bounds".into()))
    }

    fn visit_postings_range(
        &mut self,
        start: u64,
        end: u64,
        mut on_posting: impl FnMut(u16, u32),
    ) -> Result<()> {
        if start > end || end > self.reader.header.n_postings {
            return Err(NascaError::Format(format!(
                "invalid posting range [{start}, {end}) for n_postings={}",
                self.reader.header.n_postings
            )));
        }
        if start == end {
            return Ok(());
        }

        let pb = self.reader.header.posting_block_size as u64;
        let first_b = (start / pb) as usize;
        let last_b = ((end - 1) / pb) as usize;

        for b in first_b..=last_b {
            let libs = self.load_d_libs_block(b)?;
            let counts = self.load_d_counts_block(b)?;
            if libs.len() != counts.len() {
                return Err(NascaError::Format(
                    "D_libs and D_counts block length mismatch".into(),
                ));
            }
            let b_base = (b as u64) * pb;
            let lo = start.saturating_sub(b_base) as usize;
            let raw_hi = (end - b_base) as usize;
            if b == last_b && raw_hi > libs.len() {
                return Err(NascaError::Format(
                    "posting slice exceeds decoded block length".into(),
                ));
            }
            let hi = raw_hi.min(libs.len());
            if lo >= hi {
                return Err(NascaError::Format(
                    "invalid posting slice bounds within block".into(),
                ));
            }
            for (&local_idx, &count) in libs[lo..hi].iter().zip(&counts[lo..hi]) {
                on_posting(local_idx, count);
            }
        }
        Ok(())
    }

    fn read_postings_range(
        &mut self,
        start: u64,
        end: u64,
        active_local: Option<&[bool]>,
    ) -> Result<Vec<(u32, u32)>> {
        if start > end || end > self.reader.header.n_postings {
            return Err(NascaError::Format(format!(
                "invalid posting range [{start}, {end}) for n_postings={}",
                self.reader.header.n_postings
            )));
        }
        if start == end {
            return Ok(Vec::new());
        }

        let mut out =
            Vec::with_capacity(((end - start) as usize).min(self.reader.library_ids.len()));
        let library_ids = &self.reader.library_ids;
        self.visit_postings_range(start, end, |local_idx, count| {
            let l = local_idx as usize;
            if let Some(active) = active_local {
                if !active[l] {
                    return;
                }
            }
            out.push((library_ids[l], count));
        })?;
        Ok(out)
    }

    fn find_kmer_in_page(&mut self, page_idx: usize, kmer: u64) -> Result<Option<u64>> {
        let page_size = self.reader.header.page_size as u64;
        let block_size = self.reader.header.block_size as u64;
        let page_start = (page_idx as u64) * page_size;
        let page_end = (page_start + page_size).min(self.reader.header.n_kmers);
        let first_block = (page_start / block_size) as usize;
        let last_block = ((page_end - 1) / block_size) as usize;
        let mut prev_block_max = (page_idx > 0).then(|| self.reader.page_max_kmer(page_idx - 1));
        let page_max = self.reader.page_max_kmer(page_idx);

        for b in first_block..=last_block {
            let block = self.load_i_block(b)?;
            let b_base = (b as u64) * block_size;
            let sub_start = page_start.saturating_sub(b_base) as usize;
            let raw_end = (page_end - b_base) as usize;
            if b == last_block && raw_end > block.len() {
                return Err(NascaError::Format(
                    "I block slice out of bounds during page search".into(),
                ));
            }
            let sub_end = raw_end.min(block.len());
            if sub_start >= sub_end {
                return Err(NascaError::Format(
                    "I block slice empty during page search".into(),
                ));
            }
            let slice = &block[sub_start..sub_end];
            if let Some(prev_max) = prev_block_max {
                if slice[0] <= prev_max {
                    return Err(NascaError::Format(
                        "non-increasing k-mer across I block boundary".into(),
                    ));
                }
            }
            if b == last_block && slice[slice.len() - 1] != page_max {
                return Err(NascaError::Format(
                    "I page maximum does not match page index".into(),
                ));
            }
            if kmer < slice[0] {
                return Ok(None);
            }
            if kmer <= slice[slice.len() - 1] {
                return Ok(slice
                    .binary_search(&kmer)
                    .ok()
                    .map(|off| b_base + (sub_start + off) as u64));
            }
            prev_block_max = Some(slice[slice.len() - 1]);
        }
        Ok(None)
    }

    /// Return the `idx`-th *k*-mer in `I`.
    pub fn kmer_at(&mut self, idx: u64) -> Result<u64> {
        if idx >= self.reader.header.n_kmers {
            return Err(NascaError::InvalidInput(format!(
                "kmer index {idx} out of range (n_kmers={})",
                self.reader.header.n_kmers
            )));
        }
        let bs = self.reader.header.block_size as u64;
        let block_idx = (idx / bs) as usize;
        let in_block = (idx % bs) as usize;
        let block = self.load_i_block(block_idx)?;
        block
            .get(in_block)
            .copied()
            .ok_or_else(|| NascaError::Format("k-mer offset out of block bounds".into()))
    }

    /// Return all `(global_library_id, count)` postings for the `idx`-th *k*-mer.
    pub fn postings_at(&mut self, idx: u64) -> Result<Vec<(u32, u32)>> {
        if idx >= self.reader.header.n_kmers {
            return Err(NascaError::InvalidInput(format!(
                "kmer index {idx} out of range (n_kmers={})",
                self.reader.header.n_kmers
            )));
        }
        let start = self.p_at(idx)?;
        let end = self.p_at(idx + 1)?;
        self.read_postings_range(start, end, None)
    }

    /// Append active postings for the `idx`-th *k*-mer into `out`, mapping `local_lib_idx`
    /// via `local_to_out` and skipping `None` (inactive) libraries without temporary allocations.
    pub(crate) fn append_mapped_postings_at(
        &mut self,
        idx: u64,
        local_to_out: &[Option<u16>],
        out: &mut Vec<(u16, u32)>,
    ) -> Result<()> {
        if idx >= self.reader.header.n_kmers {
            return Err(NascaError::InvalidInput(format!(
                "kmer index {idx} out of range (n_kmers={})",
                self.reader.header.n_kmers
            )));
        }
        debug_assert_eq!(local_to_out.len(), self.reader.library_ids.len());
        let start = self.p_at(idx)?;
        let end = self.p_at(idx + 1)?;
        self.visit_postings_range(start, end, |local_idx, count| {
            if let Some(out_idx) = local_to_out[local_idx as usize] {
                out.push((out_idx, count));
            }
        })
    }

    /// Look up sorted *k*-mers sequentially via page index `H`, filtering to `active_local`.
    pub fn lookup_sorted_batch(
        &mut self,
        sorted_kmers: &[u64],
        active_local: &[bool],
    ) -> Result<Vec<BatchHit>> {
        if active_local.len() != self.reader.library_ids.len() {
            return Err(NascaError::InvalidInput(format!(
                "active_local length {} does not match chunk n_libraries {}",
                active_local.len(),
                self.reader.library_ids.len()
            )));
        }
        if !sorted_kmers.windows(2).all(|w| w[0] <= w[1]) {
            return Err(NascaError::InvalidInput(
                "sorted_kmers must be sorted in non-decreasing order".into(),
            ));
        }

        if sorted_kmers.is_empty()
            || self.reader.header.n_kmers == 0
            || !active_local.iter().any(|&a| a)
        {
            return Ok(Vec::new());
        }

        let chunk_max = match self.reader.max_kmer() {
            Some(m) => m,
            None => return Ok(Vec::new()),
        };

        let mut results: Vec<BatchHit> = Vec::new();
        let mut cached_page: Option<(usize, u64)> = None;
        let mut last_lookup: Option<(u64, bool)> = None;

        for (query_idx, &kmer) in sorted_kmers.iter().enumerate() {
            if kmer > chunk_max {
                break;
            }
            if let Some((prev_kmer, had_hit)) = last_lookup {
                if prev_kmer == kmer {
                    if had_hit {
                        if let Some((_, prev_postings)) = results.last() {
                            let cloned = prev_postings.clone();
                            results.push((query_idx, cloned));
                        }
                    }
                    continue;
                }
            }

            let page_idx = match cached_page {
                Some((p, p_max)) if kmer <= p_max => p,
                _ => {
                    let Some(p) = self.reader.locate_page(kmer) else {
                        break;
                    };
                    let p_max = self.reader.page_max_kmer(p);
                    cached_page = Some((p, p_max));
                    p
                }
            };

            let had_hit = if let Some(idx) = self.find_kmer_in_page(page_idx, kmer)? {
                let start = self.p_at(idx)?;
                let end = self.p_at(idx + 1)?;
                let p = self.read_postings_range(start, end, Some(active_local))?;
                if p.is_empty() {
                    false
                } else {
                    results.push((query_idx, p));
                    true
                }
            } else {
                false
            };
            last_lookup = Some((kmer, had_hit));
        }

        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs::{self, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};

    use rayon::prelude::*;
    use tempfile::tempdir;

    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn chunk_reader_is_send_and_sync() {
        assert_send_sync::<ChunkReader>();
    }

    #[test]
    fn roundtrip_multi_block_posting_boundaries_and_missing_kmers() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("multi_block.nsc");

        // Build >5,000 unique k-mers across 3 libraries (IDs 101, 205, 999)
        // totaling >10,000 postings so I/P have >11 blocks (B=512) and D_libs/D_counts
        // span >=3 posting blocks (B_p=4096) with crossing boundaries and u32::MAX counts.
        let mut lib0 = Vec::new();
        let mut lib1 = Vec::new();
        let mut lib2 = Vec::new();
        let mut oracle: BTreeMap<u64, Vec<(u32, u32)>> = BTreeMap::new();

        for i in 0u64..5_500 {
            let kmer = 1_000 + i * 7;
            let mut postings = Vec::new();
            if i % 2 == 0 || i % 5 == 0 || i == 2048 || i == 2049 {
                let c = if i == 0 {
                    u32::MAX
                } else {
                    (i as u32 % 500) + 1
                };
                lib0.push((kmer, c));
                postings.push((101, c));
            }
            if i % 2 == 1 || i % 3 == 0 || i == 2048 {
                let c = if i == 4095 {
                    u32::MAX
                } else {
                    (i as u32 % 1_000) + 10
                };
                lib1.push((kmer, c));
                postings.push((205, c));
            }
            if i % 5 == 0 || i % 2 == 1 {
                let c = (i as u32 * 13) + 1;
                lib2.push((kmer, c));
                postings.push((999, c));
            }
            oracle.insert(kmer, postings);
        }
        // Explicitly insert a zero-count entry that write_chunk must skip cleanly.
        lib0.push((999_999_999, 0));

        let libraries = vec![(101u32, lib0), (205u32, lib1), (999u32, lib2)];
        let meta = write_chunk(&path, 20, &libraries).unwrap();
        assert_eq!(meta.header.version, NSC_VERSION);
        assert_eq!(meta.header.k, 20);
        assert_eq!(meta.header.block_size, DEFAULT_BLOCK_SIZE);
        assert_eq!(meta.header.posting_block_size, DEFAULT_POSTING_BLOCK_SIZE);
        assert_eq!(meta.header.page_size, DEFAULT_PAGE_SIZE);
        assert_eq!(meta.header.n_kmers, 5_500);
        assert!(meta.header.n_postings > 10_000);
        assert_eq!(meta.header.n_libraries, 3);
        assert_eq!(meta.library_ids, vec![101, 205, 999]);
        assert_eq!(meta.file_bytes, fs::metadata(&path).unwrap().len());

        let reader = ChunkReader::open(&path).unwrap();
        reader.verify_checksum().unwrap();
        assert_eq!(reader.header(), &meta.header);
        assert_eq!(reader.library_ids(), &[101, 205, 999]);

        let mut cursor = reader.cursor(4).unwrap();
        let expected_kmers: Vec<u64> = oracle.keys().copied().collect();
        for (idx, &kmer) in expected_kmers.iter().enumerate() {
            assert_eq!(cursor.kmer_at(idx as u64).unwrap(), kmer);
            assert_eq!(cursor.postings_at(idx as u64).unwrap(), oracle[&kmer]);
        }
        assert!(matches!(
            cursor.kmer_at(5_500),
            Err(NascaError::InvalidInput(_))
        ));
        assert!(matches!(
            cursor.postings_at(5_500),
            Err(NascaError::InvalidInput(_))
        ));

        // Batch query with missing k-mers before first, between blocks, at boundaries, and after last.
        let mut query = vec![
            0u64,
            999, // before first
            expected_kmers[0],
            expected_kmers[511],
            expected_kmers[511] + 1, // between B=512 blocks
            expected_kmers[512],
            expected_kmers[1023],
            expected_kmers[1023] + 3, // between P=1024 pages
            expected_kmers[1024],
            expected_kmers[2048],
            expected_kmers[2048], // duplicate query
            expected_kmers[4095],
            expected_kmers[5499],
            expected_kmers[5499] + 1, // after last
            999_999_999,              // zero-count skipped key
            u64::MAX,
        ];
        query.sort_unstable();

        let all_active = [true, true, true];
        let hits = cursor.lookup_sorted_batch(&query, &all_active).unwrap();
        let expected_hits: Vec<(usize, Vec<(u32, u32)>)> = query
            .iter()
            .enumerate()
            .filter_map(|(i, k)| oracle.get(k).map(|v| (i, v.clone())))
            .collect();
        assert_eq!(hits, expected_hits);

        // Concurrent Rayon scan across independent cursors on the same ChunkReader.
        let par_results: Vec<_> = (0..4)
            .into_par_iter()
            .map(|_| {
                let mut c = reader.cursor(2).unwrap();
                c.lookup_sorted_batch(&query, &all_active).unwrap()
            })
            .collect();
        for res in par_results {
            assert_eq!(res, expected_hits);
        }
    }

    #[test]
    fn multilevel_page_index_with_default_p1024_and_small_params() {
        let dir = tempdir().unwrap();

        // 1. Real DEFAULT_PAGE_SIZE=1024 with 1,049,000 k-mers -> >=2 levels in H.
        let big_path = dir.path().join("two_level_p1024.nsc");
        let lib_ids = [10u32, 20u32];
        let mut writer = ChunkStreamWriter::new(&big_path, 20, &lib_ids).unwrap();
        let total = 1_049_000u64;
        for i in 0..total {
            let kmer = i * 3 + 5;
            if i % 2 == 0 {
                writer.push_kmer(kmer, &[(0, 1)]).unwrap();
            } else {
                writer.push_kmer(kmer, &[(1, 2)]).unwrap();
            }
        }
        let meta = writer.finish().unwrap();
        assert_eq!(meta.header.n_kmers, total);

        let reader = ChunkReader::open(&big_path).unwrap();
        reader.verify_checksum().unwrap();
        assert!(
            reader.page_index_levels() >= 2,
            "expected >=2 levels in H for {} k-mers with P=1024, got {}",
            total,
            reader.page_index_levels()
        );

        let mut cursor = reader.cursor(8).unwrap();
        let probes = [
            0u64,
            5,
            1023 * 3 + 5,
            1024 * 3 + 5,
            (1024 * 1024 - 1) * 3 + 5,
            (1024 * 1024) * 3 + 5,
            (total - 1) * 3 + 5,
            total * 3 + 99,
        ];
        let hits = cursor.lookup_sorted_batch(&probes, &[true, true]).unwrap();
        assert_eq!(
            hits,
            vec![
                (1, vec![(10, 1)]),
                (2, vec![(20, 2)]),
                (3, vec![(10, 1)]),
                (4, vec![(20, 2)]),
                (5, vec![(10, 1)]),
                (6, vec![(20, 2)]),
            ]
        );

        // 2. Small custom parameters (B=4, B_p=6, P=3) exercising 4-level H and frequent D_libs wraps.
        let small_path = dir.path().join("deep_h.nsc");
        let small_libs = [1u32, 2, 3, 4];
        let mut sw = ChunkStreamWriter::with_params(&small_path, 20, &small_libs, 4, 6, 3).unwrap();
        let mut oracle = BTreeMap::new();
        for i in 0u64..60 {
            let kmer = i * 11 + 100;
            let mut postings = Vec::new();
            if i % 2 == 0 {
                postings.push((0u16, (i as u32) + 1));
            }
            if i % 3 != 0 {
                postings.push((1u16, (i as u32) + 2));
            }
            postings.push((3u16, u32::MAX - (i as u32)));
            sw.push_kmer(kmer, &postings).unwrap();
            let mapped: Vec<(u32, u32)> = postings
                .iter()
                .map(|&(l, c)| (small_libs[l as usize], c))
                .collect();
            oracle.insert(kmer, mapped);
        }
        sw.finish().unwrap();

        let sr = ChunkReader::open(&small_path).unwrap();
        sr.verify_checksum().unwrap();
        assert_eq!(sr.page_index_levels(), 4);
        let mut sc = sr.cursor(1).unwrap();
        for (idx, (&kmer, exp)) in oracle.iter().enumerate() {
            assert_eq!(sc.kmer_at(idx as u64).unwrap(), kmer);
            assert_eq!(sc.postings_at(idx as u64).unwrap(), *exp);
        }
        let all_keys: Vec<u64> = oracle.keys().copied().collect();
        let all_hits = sc
            .lookup_sorted_batch(&all_keys, &[true, true, true, true])
            .unwrap();
        assert_eq!(all_hits.len(), all_keys.len());
    }

    #[test]
    fn active_local_filtering_excludes_inactive_libraries_and_empty_hits() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("filter.nsc");

        let libraries = vec![
            (10u32, vec![(100u64, 5u32), (200, 7)]),
            (20u32, vec![(200u64, 9u32), (300, 11)]),
            (30u32, vec![(100u64, 13u32), (400, 15)]),
        ];
        write_chunk(&path, 20, &libraries).unwrap();

        let reader = ChunkReader::open(&path).unwrap();
        let mut cursor = reader.cursor(4).unwrap();
        let query = [100u64, 200, 300, 400];

        let hits = cursor
            .lookup_sorted_batch(&query, &[true, false, true])
            .unwrap();
        assert_eq!(
            hits,
            vec![
                (0, vec![(10, 5), (30, 13)]),
                (1, vec![(10, 7)]),
                (3, vec![(30, 15)]),
            ]
        );

        let hits_only_mid = cursor
            .lookup_sorted_batch(&query, &[false, true, false])
            .unwrap();
        assert_eq!(hits_only_mid, vec![(1, vec![(20, 9)]), (2, vec![(20, 11)])]);

        let hits_none = cursor
            .lookup_sorted_batch(&query, &[false, false, false])
            .unwrap();
        assert!(hits_none.is_empty());
    }

    #[test]
    fn empty_chunk_roundtrips_cleanly() {
        let dir = tempdir().unwrap();

        let empty_path = dir.path().join("empty0.nsc");
        let meta0 = write_chunk(&empty_path, 20, &[]).unwrap();
        assert_eq!(meta0.header.n_kmers, 0);
        assert_eq!(meta0.header.n_postings, 0);
        assert_eq!(meta0.header.n_libraries, 0);
        assert!(meta0.library_ids.is_empty());

        let r0 = ChunkReader::open(&empty_path).unwrap();
        r0.verify_checksum().unwrap();
        let mut c0 = r0.cursor(4).unwrap();
        assert!(c0.lookup_sorted_batch(&[100, 200], &[]).unwrap().is_empty());
        assert!(matches!(c0.kmer_at(0), Err(NascaError::InvalidInput(_))));
        assert!(matches!(
            c0.postings_at(0),
            Err(NascaError::InvalidInput(_))
        ));

        let empty_libs_path = dir.path().join("empty2.nsc");
        let meta2 = write_chunk(&empty_libs_path, 20, &[(7, vec![]), (8, vec![(42, 0)])]).unwrap();
        assert_eq!(meta2.header.n_kmers, 0);
        assert_eq!(meta2.header.n_postings, 0);
        assert_eq!(meta2.header.n_libraries, 2);
        assert_eq!(meta2.library_ids, vec![7, 8]);

        let r2 = ChunkReader::open(&empty_libs_path).unwrap();
        r2.verify_checksum().unwrap();
        let mut c2 = r2.cursor(4).unwrap();
        assert!(c2
            .lookup_sorted_batch(&[42, 100], &[true, true])
            .unwrap()
            .is_empty());
    }

    #[test]
    fn checksum_corruption_and_truncation_fail_cleanly() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("corrupt.nsc");
        let libs = vec![
            (1u32, (0..1_200u64).map(|i| (i * 5 + 1, 3)).collect()),
            (2u32, (0..1_200u64).map(|i| (i * 5 + 2, 7)).collect()),
        ];
        write_chunk(&path, 20, &libs).unwrap();

        let payload_corrupt = dir.path().join("payload_corrupt.nsc");
        fs::copy(&path, &payload_corrupt).unwrap();
        let orig_len = fs::metadata(&payload_corrupt).unwrap().len();
        {
            let mut f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&payload_corrupt)
                .unwrap();
            let offset = orig_len / 2;
            f.seek(SeekFrom::Start(offset)).unwrap();
            let mut byte = [0u8; 1];
            f.read_exact(&mut byte).unwrap();
            byte[0] ^= 0xFF;
            f.seek(SeekFrom::Start(offset)).unwrap();
            f.write_all(&byte).unwrap();
        }
        let bad_reader = ChunkReader::open(&payload_corrupt).unwrap();
        assert!(matches!(
            bad_reader.verify_checksum(),
            Err(NascaError::ChecksumMismatch { .. })
        ));

        for trunc_len in [
            0u64,
            8,
            63,
            64,
            71,
            orig_len / 2,
            orig_len - 9,
            orig_len - 1,
        ] {
            let trunc_path = dir.path().join(format!("trunc_{trunc_len}.nsc"));
            let mut bytes = fs::read(&path).unwrap();
            bytes.truncate(trunc_len as usize);
            fs::write(&trunc_path, &bytes).unwrap();
            let err = ChunkReader::open(&trunc_path).err().expect("must fail");
            assert!(
                matches!(err, NascaError::Format(_)),
                "trunc_len={trunc_len} expected Format, got {err:?}"
            );
        }

        let bad_magic = dir.path().join("bad_magic.nsc");
        let mut bytes = fs::read(&path).unwrap();
        bytes[0] = b'X';
        fs::write(&bad_magic, &bytes).unwrap();
        assert!(matches!(
            ChunkReader::open(&bad_magic),
            Err(NascaError::Format(_))
        ));

        // Corrupt version and footer_offset cleanly fail with Format.
        let bad_ver = dir.path().join("bad_ver.nsc");
        let mut bytes = fs::read(&path).unwrap();
        bytes[8] = 99;
        fs::write(&bad_ver, &bytes).unwrap();
        assert!(matches!(
            ChunkReader::open(&bad_ver),
            Err(NascaError::Format(_))
        ));

        let bad_footer = dir.path().join("bad_footer.nsc");
        let mut bytes = fs::read(&path).unwrap();
        bytes[48..56].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&bad_footer, &bytes).unwrap();
        assert!(matches!(
            ChunkReader::open(&bad_footer),
            Err(NascaError::Format(_))
        ));

        // Crafted n_kmers = u64::MAX or n_kmers > n_postings or num_levels = u32::MAX fail without panic/OOM.
        let bad_nkmers = dir.path().join("bad_nkmers.nsc");
        let mut bytes = fs::read(&path).unwrap();
        bytes[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        fs::write(&bad_nkmers, &bytes).unwrap();
        assert!(matches!(
            ChunkReader::open(&bad_nkmers),
            Err(NascaError::Format(_))
        ));

        let bad_postings = dir.path().join("bad_postings.nsc");
        let mut bytes = fs::read(&path).unwrap();
        bytes[32..40].copy_from_slice(&1u64.to_le_bytes());
        fs::write(&bad_postings, &bytes).unwrap();
        assert!(matches!(
            ChunkReader::open(&bad_postings),
            Err(NascaError::Format(_))
        ));

        let bad_levels = dir.path().join("bad_levels.nsc");
        let mut bytes = fs::read(&path).unwrap();
        let footer_off = u64::from_le_bytes(bytes[48..56].try_into().unwrap()) as usize;
        let page_off =
            u64::from_le_bytes(bytes[footer_off..footer_off + 8].try_into().unwrap()) as usize;
        bytes[page_off..page_off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(&bad_levels, &bytes).unwrap();
        assert!(matches!(
            ChunkReader::open(&bad_levels),
            Err(NascaError::Format(_))
        ));
    }

    #[test]
    fn writer_and_reader_validate_inputs() {
        let dir = tempdir().unwrap();

        assert!(matches!(
            write_chunk(&dir.path().join("bad_k.nsc"), 15, &[]),
            Err(NascaError::InvalidK(_))
        ));
        assert!(matches!(
            write_chunk(&dir.path().join("bad_k2.nsc"), 33, &[]),
            Err(NascaError::InvalidK(_))
        ));

        assert!(matches!(
            write_chunk(
                &dir.path().join("dup_lib.nsc"),
                20,
                &[(5, vec![]), (5, vec![])]
            ),
            Err(NascaError::InvalidInput(_))
        ));

        // Too many libraries (> 65_535).
        let too_many: Vec<(u32, Vec<(u64, u32)>)> = (0u32..=u16::MAX as u32)
            .map(|id| (id, Vec::new()))
            .collect();
        assert!(matches!(
            write_chunk(&dir.path().join("too_many.nsc"), 20, &too_many),
            Err(NascaError::InvalidInput(_))
        ));

        // Unsorted + duplicate k-mers within one library normalize safely and coalesce counts.
        let unsorted_path = dir.path().join("unsorted.nsc");
        write_chunk(
            &unsorted_path,
            20,
            &[(1, vec![(30, 4), (10, 2), (30, 5), (20, 0)])],
        )
        .unwrap();
        let ur = ChunkReader::open(&unsorted_path).unwrap();
        ur.verify_checksum().unwrap();
        let mut uc = ur.cursor(2).unwrap();
        assert_eq!(
            uc.lookup_sorted_batch(&[10, 20, 30], &[true]).unwrap(),
            vec![(0, vec![(1, 2)]), (2, vec![(1, 9)])]
        );

        // Stream writer invariant enforcement.
        let stream_path = dir.path().join("stream_check.nsc");
        {
            let mut sw = ChunkStreamWriter::new(&stream_path, 20, &[10, 20]).unwrap();
            assert!(matches!(
                sw.push_kmer(100, &[]),
                Err(NascaError::InvalidInput(_))
            ));
            assert!(matches!(
                sw.push_kmer(100, &[(0, 0)]),
                Err(NascaError::InvalidInput(_))
            ));
            assert!(matches!(
                sw.push_kmer(100, &[(2, 1)]),
                Err(NascaError::InvalidInput(_))
            ));
            assert!(matches!(
                sw.push_kmer(100, &[(1, 1), (0, 1)]),
                Err(NascaError::InvalidInput(_))
            ));
            sw.push_kmer(100, &[(0, 1)]).unwrap();
            assert!(matches!(
                sw.push_kmer(100, &[(0, 1)]),
                Err(NascaError::InvalidInput(_))
            ));
            assert!(matches!(
                sw.push_kmer(99, &[(0, 1)]),
                Err(NascaError::InvalidInput(_))
            ));
            // Drop without finish() cleans up sibling temp file.
        }
        assert!(!stream_path.exists());
        let leftovers: Vec<_> = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".nsc.tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "temp file leaked on drop: {leftovers:?}"
        );

        // Unsorted queries & mismatched active_local length.
        let valid_path = dir.path().join("valid.nsc");
        write_chunk(&valid_path, 20, &[(1, vec![(10, 2)]), (2, vec![(20, 3)])]).unwrap();
        let reader = ChunkReader::open(&valid_path).unwrap();
        let mut cursor = reader.cursor(4).unwrap();
        assert!(matches!(
            cursor.lookup_sorted_batch(&[20, 10], &[true, true]),
            Err(NascaError::InvalidInput(_))
        ));
        assert!(matches!(
            cursor.lookup_sorted_batch(&[10, 20], &[true]),
            Err(NascaError::InvalidInput(_))
        ));
    }

    #[test]
    fn corrupted_multilevel_page_index_parent_key_fails_open_cleanly() {
        let dir = tempdir().unwrap();

        // 2-level H (P=3, 12 k-mers -> leaf len 4, root len 2: [150, 210]).
        let path2 = dir.path().join("corrupt_h_2lvl.nsc");
        let mut sw2 = ChunkStreamWriter::with_params(&path2, 20, &[1], 4, 6, 3).unwrap();
        for i in 0u64..12 {
            sw2.push_kmer(100 + i * 10, &[(0, 1)]).unwrap();
        }
        sw2.finish().unwrap();

        let mut bytes2 = fs::read(&path2).unwrap();
        let footer_off2 = u64::from_le_bytes(bytes2[48..56].try_into().unwrap()) as usize;
        let page_off2 =
            u64::from_le_bytes(bytes2[footer_off2..footer_off2 + 8].try_into().unwrap()) as usize;
        // Layout at page_off2: num_levels(4) | root_len(8) | root[0](8) | root[1](8) | ...
        // Bump root[0] from 150 -> 151 (still < root[1]=210, so strictly increasing).
        let corrupted_key = 151u64.to_le_bytes();
        bytes2[page_off2 + 12..page_off2 + 20].copy_from_slice(&corrupted_key);
        fs::write(&path2, &bytes2).unwrap();

        assert!(
            matches!(ChunkReader::open(&path2), Err(NascaError::Format(_))),
            "corrupted 2-level H parent key must fail open() with Format"
        );

        // 3-level H (P=3, 28 k-mers -> leaf len 10, mid len 4, root len 2).
        let path3 = dir.path().join("corrupt_h_3lvl.nsc");
        let mut sw3 = ChunkStreamWriter::with_params(&path3, 20, &[1], 4, 6, 3).unwrap();
        for i in 0u64..28 {
            sw3.push_kmer(100 + i * 10, &[(0, 1)]).unwrap();
        }
        sw3.finish().unwrap();

        let mut bytes3 = fs::read(&path3).unwrap();
        let footer_off3 = u64::from_le_bytes(bytes3[48..56].try_into().unwrap()) as usize;
        let page_off3 =
            u64::from_le_bytes(bytes3[footer_off3..footer_off3 + 8].try_into().unwrap()) as usize;
        // Root has len=2 (4 + 8 + 16 = 28 bytes); middle level starts at page_off3 + 28 (len=8, mid[0]=8).
        let mid0_off = page_off3 + 28 + 8;
        let orig_mid0 = u64::from_le_bytes(bytes3[mid0_off..mid0_off + 8].try_into().unwrap());
        bytes3[mid0_off..mid0_off + 8].copy_from_slice(&(orig_mid0 + 1).to_le_bytes());
        fs::write(&path3, &bytes3).unwrap();

        assert!(
            matches!(ChunkReader::open(&path3), Err(NascaError::Format(_))),
            "corrupted 3-level H middle key must fail open() with Format"
        );
    }

    #[test]
    fn corrupted_d_libs_delta_overflow_fails_without_panic() {
        // 1. Direct codec test with crafted z = 0xFFFF_FFFE (zigzag i32::MAX) + first = 1.
        let mut crafted_raw = Vec::new();
        crafted_raw.extend_from_slice(&1u16.to_le_bytes());
        encode_uleb128_u32(0xFFFF_FFFE, &mut crafted_raw);
        encode_uleb128_u32(0, &mut crafted_raw);
        assert_eq!(crafted_raw.len(), 8);

        let mut comp = Compressor::new(ZSTD_LEVEL).unwrap();
        let crafted_comp = comp.compress(&crafted_raw).unwrap();
        let mut decomp = Decompressor::new().unwrap();
        let direct_err = decode_d_libs_block(&mut decomp, &crafted_comp, 8, 3, 500)
            .expect_err("signed delta overflow must return Format error");
        assert!(matches!(direct_err, NascaError::Format(_)));

        // 2. End-to-end file corruption test exercising ChunkReader::open -> postings_at(0).
        let dir = tempdir().unwrap();
        let path = dir.path().join("corrupt_dlibs_overflow.nsc");
        let n_libs = 200u32;
        let mut libs: Vec<(u32, Vec<(u64, u32)>)> =
            (0..n_libs).map(|id| (id + 1, vec![])).collect();
        // Select 36 libraries with non-uniform gaps so original compressed D_libs > crafted RLE block.
        let mut chosen = Vec::new();
        let mut idx = 1usize;
        for step in 1usize..=36 {
            chosen.push(idx);
            idx += (step % 7) + 1;
        }
        for &l in &chosen {
            libs[l].1.push((1000, 1));
        }
        write_chunk(&path, 20, &libs).unwrap();

        let mut e2e_raw = Vec::new();
        e2e_raw.extend_from_slice(&1u16.to_le_bytes());
        encode_uleb128_u32(0xFFFF_FFFE, &mut e2e_raw);
        for _ in 2..chosen.len() {
            encode_uleb128_u32(0, &mut e2e_raw);
        }
        let e2e_comp = comp.compress(&e2e_raw).unwrap();

        let mut bytes = fs::read(&path).unwrap();
        let footer_off = u64::from_le_bytes(bytes[48..56].try_into().unwrap()) as usize;
        // Footer layout: page_index_offset(8) | i_count(8)+1*16 | p_count(8)+1*16 | d_libs_count(8)+span(16)
        let d_libs_span_off = footer_off + 8 + (8 + 16) + (8 + 16) + 8;
        let span_offset = u64::from_le_bytes(
            bytes[d_libs_span_off..d_libs_span_off + 8]
                .try_into()
                .unwrap(),
        ) as usize;
        let orig_comp_len = u32::from_le_bytes(
            bytes[d_libs_span_off + 8..d_libs_span_off + 12]
                .try_into()
                .unwrap(),
        ) as usize;
        assert!(
            e2e_comp.len() <= orig_comp_len,
            "crafted block ({}) must fit in original span ({})",
            e2e_comp.len(),
            orig_comp_len
        );
        bytes[span_offset..span_offset + e2e_comp.len()].copy_from_slice(&e2e_comp);
        bytes[d_libs_span_off + 8..d_libs_span_off + 12]
            .copy_from_slice(&(e2e_comp.len() as u32).to_le_bytes());
        bytes[d_libs_span_off + 12..d_libs_span_off + 16]
            .copy_from_slice(&(e2e_raw.len() as u32).to_le_bytes());
        fs::write(&path, &bytes).unwrap();

        let reader = ChunkReader::open(&path).unwrap();
        let mut cursor = reader.cursor(4).unwrap();
        let err = cursor
            .postings_at(0)
            .expect_err("corrupted D_libs overflow must fail cleanly without panic");
        assert!(matches!(err, NascaError::Format(_)));
    }

    #[test]
    fn block_size_one_roundtrip_and_reader_getters() {
        let dir = tempdir().unwrap();

        // 1. Empty chunk with block_size == 1.
        let empty_path = dir.path().join("b1_empty.nsc");
        let sw_empty = ChunkStreamWriter::with_params(&empty_path, 20, &[1], 1, 2, 2).unwrap();
        let meta_empty = sw_empty.finish().unwrap();
        let r_empty = ChunkReader::open(&empty_path).unwrap();
        r_empty.verify_checksum().unwrap();
        assert_eq!(r_empty.checksum_xxh64(), meta_empty.checksum_xxh64);
        assert_eq!(r_empty.file_bytes(), meta_empty.file_bytes);
        assert_eq!(r_empty.meta(), meta_empty);
        assert!(r_empty
            .cursor(2)
            .unwrap()
            .lookup_sorted_batch(&[100], &[true])
            .unwrap()
            .is_empty());

        // 2. Non-empty chunk with block_size == 1 across multiple pages and posting blocks.
        let path = dir.path().join("b1_multi.nsc");
        let libs = [10u32, 20, 30];
        let mut sw = ChunkStreamWriter::with_params(&path, 20, &libs, 1, 2, 2).unwrap();
        sw.push_kmer(100, &[(0, 5), (2, 7)]).unwrap();
        sw.push_kmer(200, &[(1, 11)]).unwrap();
        sw.push_kmer(300, &[(0, 13), (1, 17), (2, 19)]).unwrap();
        let meta = sw.finish().unwrap();

        let reader = ChunkReader::open(&path).unwrap();
        reader.verify_checksum().unwrap();
        assert_eq!(reader.checksum_xxh64(), meta.checksum_xxh64);
        assert_eq!(reader.file_bytes(), meta.file_bytes);
        assert_eq!(reader.meta(), meta);

        let mut cursor = reader.cursor(2).unwrap();
        assert_eq!(cursor.kmer_at(0).unwrap(), 100);
        assert_eq!(cursor.kmer_at(1).unwrap(), 200);
        assert_eq!(cursor.kmer_at(2).unwrap(), 300);
        assert_eq!(cursor.postings_at(0).unwrap(), vec![(10, 5), (30, 7)]);
        assert_eq!(cursor.postings_at(1).unwrap(), vec![(20, 11)]);
        assert_eq!(
            cursor.postings_at(2).unwrap(),
            vec![(10, 13), (20, 17), (30, 19)]
        );
        // Consecutive duplicate hits AND consecutive duplicate misses.
        let hits = cursor
            .lookup_sorted_batch(
                &[50, 50, 100, 100, 250, 250, 300, 300],
                &[true, false, true],
            )
            .unwrap();
        assert_eq!(
            hits,
            vec![
                (2, vec![(10, 5), (30, 7)]),
                (3, vec![(10, 5), (30, 7)]),
                (6, vec![(10, 13), (30, 19)]),
                (7, vec![(10, 13), (30, 19)]),
            ]
        );

        // 3. write_chunk_slices directly with borrowed slices.
        let slices_path = dir.path().join("slices.nsc");
        let a = [(10u64, 2u32), (20, 4)];
        let b = [(20u64, 6u32)];
        let sm =
            write_chunk_slices(&slices_path, 20, &[(1, a.as_slice()), (2, b.as_slice())]).unwrap();
        assert_eq!(sm.header.n_kmers, 2);
        assert_eq!(sm.header.n_postings, 3);
    }

    #[test]
    fn header_flags_n_libraries_reserved_and_p_d_counts_corruption() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("base.nsc");
        let mut sw = ChunkStreamWriter::with_params(&path, 20, &[1, 2], 1, 4, 2).unwrap();
        sw.push_kmer(100, &[(0, 5), (1, 9)]).unwrap();
        sw.push_kmer(200, &[(0, 3)]).unwrap();
        sw.finish().unwrap();
        let valid = fs::read(&path).unwrap();

        // 1. decode_header rejects flags != 0.
        let mut bad_flags = valid.clone();
        bad_flags[44..48].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            decode_header(&bad_flags),
            Err(NascaError::Format(_))
        ));

        // 2. decode_header rejects n_libraries > u16::MAX.
        let mut bad_nlibs = valid.clone();
        bad_nlibs[40..44].copy_from_slice(&((u16::MAX as u32) + 1).to_le_bytes());
        assert!(matches!(
            decode_header(&bad_nlibs),
            Err(NascaError::Format(_))
        ));

        // 3. decode_header rejects non-zero reserved bytes[11] and bytes[56..64].
        let mut bad_res11 = valid.clone();
        bad_res11[11] = 1;
        assert!(matches!(
            decode_header(&bad_res11),
            Err(NascaError::Format(_))
        ));

        let mut bad_res56 = valid.clone();
        bad_res56[60] = 0xAA;
        assert!(matches!(
            decode_header(&bad_res56),
            Err(NascaError::Format(_))
        ));

        // 4. Corrupted P block: non-monotonic P (P[0]=2, P[1]=1) -> start > end Format error,
        //    and P exceeding n_postings (P[1]=999 > 3) -> Format error.
        let footer_off = u64::from_le_bytes(valid[48..56].try_into().unwrap()) as usize;
        // Footer: page_index_offset(8) | i_count(8)+2*16 | p_count(8)+3*16 | d_libs(8)+1*16 | d_counts(8)+1*16
        let p_spans_off = footer_off + 8 + (8 + 2 * 16) + 8;
        let mut comp = Compressor::new(ZSTD_LEVEL).unwrap();

        // Patch P[0] block to contain 2 (> P[1]=2? make P[0]=3 so P[0]=3 > P[1]=2).
        let mut patch_block = |mut bytes: Vec<u8>, span_off: usize, raw: &[u8]| -> Vec<u8> {
            let compressed = comp.compress(raw).unwrap();
            let data_off =
                u64::from_le_bytes(bytes[span_off..span_off + 8].try_into().unwrap()) as usize;
            let orig_comp_len =
                u32::from_le_bytes(bytes[span_off + 8..span_off + 12].try_into().unwrap()) as usize;
            assert!(compressed.len() <= orig_comp_len);
            bytes[data_off..data_off + compressed.len()].copy_from_slice(&compressed);
            bytes[span_off + 8..span_off + 12]
                .copy_from_slice(&(compressed.len() as u32).to_le_bytes());
            bytes[span_off + 12..span_off + 16].copy_from_slice(&(raw.len() as u32).to_le_bytes());
            bytes
        };

        let p_nonmono_bytes = patch_block(valid.clone(), p_spans_off, &3u64.to_le_bytes());
        let p_nonmono_path = dir.path().join("p_nonmono.nsc");
        fs::write(&p_nonmono_path, &p_nonmono_bytes).unwrap();
        let r_nm = ChunkReader::open(&p_nonmono_path).unwrap();
        assert!(matches!(
            r_nm.cursor(4).unwrap().postings_at(0),
            Err(NascaError::Format(_))
        ));

        let p_oob_bytes = patch_block(valid.clone(), p_spans_off + 16, &999u64.to_le_bytes());
        let p_oob_path = dir.path().join("p_oob.nsc");
        fs::write(&p_oob_path, &p_oob_bytes).unwrap();
        let r_oob = ChunkReader::open(&p_oob_path).unwrap();
        assert!(matches!(
            r_oob.cursor(4).unwrap().postings_at(0),
            Err(NascaError::Format(_))
        ));

        // 5. Corrupted D_counts block: corrupted zstd payload and direct decode_d_counts_block trailing/mismatch checks.
        let d_counts_span_off = p_spans_off + 3 * 16 + (8 + 16) + 8;
        let dc_off = u64::from_le_bytes(
            valid[d_counts_span_off..d_counts_span_off + 8]
                .try_into()
                .unwrap(),
        ) as usize;
        let mut bad_dc = valid.clone();
        bad_dc[dc_off] ^= 0xFF;
        let bad_dc_path = dir.path().join("bad_dc.nsc");
        fs::write(&bad_dc_path, &bad_dc).unwrap();
        let r_dc = ChunkReader::open(&bad_dc_path).unwrap();
        assert!(matches!(
            r_dc.cursor(4).unwrap().postings_at(0),
            Err(NascaError::Format(_))
        ));

        let mut decomp = Decompressor::new().unwrap();
        // Raw buffer with 4 single-byte varints when expected_count=3 -> trailing bytes error.
        let raw_extra = [1u8, 2, 3, 4];
        let comp_extra = comp.compress(&raw_extra).unwrap();
        assert!(matches!(
            decode_d_counts_block(&mut decomp, &comp_extra, raw_extra.len(), 3),
            Err(NascaError::Format(_))
        ));
        // Wrong uncompressed_len metadata -> length mismatch error.
        let raw_ok = [1u8, 2, 3];
        let comp_ok = comp.compress(&raw_ok).unwrap();
        assert!(matches!(
            decode_d_counts_block(&mut decomp, &comp_ok, 4, 3),
            Err(NascaError::Format(_))
        ));
    }

    fn replace_block_in_chunk(
        valid: &[u8],
        footer_rel_span_off: usize,
        raw: &[u8],
        comp: &mut Compressor<'_>,
    ) -> Vec<u8> {
        let compressed = comp.compress(raw).unwrap();
        let footer_off = u64::from_le_bytes(valid[48..56].try_into().unwrap()) as usize;
        let page_index_off =
            u64::from_le_bytes(valid[footer_off..footer_off + 8].try_into().unwrap()) as usize;
        let payload_end = valid.len() - CHECKSUM_SIZE;

        let new_block_off = page_index_off as u64;
        let new_page_index_off = (page_index_off + compressed.len()) as u64;
        let new_footer_off = (footer_off + compressed.len()) as u64;

        let mut out = Vec::with_capacity(valid.len() + compressed.len());
        out.extend_from_slice(&valid[..page_index_off]);
        out.extend_from_slice(&compressed);
        out.extend_from_slice(&valid[page_index_off..payload_end]);

        // Update header.footer_offset, footer.page_index_offset, and the targeted BlockSpan.
        out[48..56].copy_from_slice(&new_footer_off.to_le_bytes());
        let nf = new_footer_off as usize;
        out[nf..nf + 8].copy_from_slice(&new_page_index_off.to_le_bytes());
        let span_off = nf + footer_rel_span_off;
        out[span_off..span_off + 8].copy_from_slice(&new_block_off.to_le_bytes());
        out[span_off + 8..span_off + 12].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
        out[span_off + 12..span_off + 16].copy_from_slice(&(raw.len() as u32).to_le_bytes());

        let cksum = xxh64(&out, 0);
        out.extend_from_slice(&cksum.to_le_bytes());
        out
    }

    #[test]
    fn corrupt_delta_cross_block_i_p_bounds_zero_count_and_page_index() {
        let dir = tempdir().unwrap();
        let mut comp = Compressor::new(ZSTD_LEVEL).unwrap();
        let mut decomp = Decompressor::new().unwrap();

        // 1. Direct decode_u64_delta_block error paths: zero delta (strict), overflow, trailing bytes, truncated varint.
        let mut raw_dup = Vec::new();
        raw_dup.extend_from_slice(&100u64.to_le_bytes());
        encode_uleb128_u64(0, &mut raw_dup);
        let comp_dup = comp.compress(&raw_dup).unwrap();
        assert!(matches!(
            decode_u64_delta_block(&mut decomp, &comp_dup, raw_dup.len(), 2, true),
            Err(NascaError::Format(_))
        ));
        assert_eq!(
            decode_u64_delta_block(&mut decomp, &comp_dup, raw_dup.len(), 2, false).unwrap(),
            vec![100, 100]
        );

        let mut raw_ovf = Vec::new();
        raw_ovf.extend_from_slice(&u64::MAX.to_le_bytes());
        encode_uleb128_u64(1, &mut raw_ovf);
        let comp_ovf = comp.compress(&raw_ovf).unwrap();
        assert!(matches!(
            decode_u64_delta_block(&mut decomp, &comp_ovf, raw_ovf.len(), 2, true),
            Err(NascaError::Format(_))
        ));

        let mut raw_trunc = Vec::new();
        raw_trunc.extend_from_slice(&10u64.to_le_bytes());
        raw_trunc.push(0x80); // continuation bit set with EOF
        let comp_trunc = comp.compress(&raw_trunc).unwrap();
        assert!(matches!(
            decode_u64_delta_block(&mut decomp, &comp_trunc, raw_trunc.len(), 2, true),
            Err(NascaError::Format(_))
        ));

        let mut raw_trail = Vec::new();
        raw_trail.extend_from_slice(&10u64.to_le_bytes());
        encode_uleb128_u64(5, &mut raw_trail);
        raw_trail.push(0x01);
        let comp_trail = comp.compress(&raw_trail).unwrap();
        assert!(matches!(
            decode_u64_delta_block(&mut decomp, &comp_trail, raw_trail.len(), 2, true),
            Err(NascaError::Format(_))
        ));

        // 2. Direct decode_d_counts_block rejects zero count.
        let raw_zero = [1u8, 0, 2];
        let comp_zero = comp.compress(&raw_zero).unwrap();
        assert!(matches!(
            decode_d_counts_block(&mut decomp, &comp_zero, raw_zero.len(), 3),
            Err(NascaError::Format(_))
        ));

        // 3. Multi-block chunk (B=2, B_p=4, P=4): 6 k-mers -> 3 I blocks, 4 P blocks, 2 pages.
        // Page 0: I blocks 0=[100,200] and 1=[300,400]; Page 1: I block 2=[500,600].
        let base_path = dir.path().join("inv_base.nsc");
        let mut sw = ChunkStreamWriter::with_params(&base_path, 20, &[1, 2], 2, 4, 4).unwrap();
        for (idx, kmer) in [100u64, 200, 300, 400, 500, 600].into_iter().enumerate() {
            sw.push_kmer(kmer, &[(0, (idx as u32) + 1)]).unwrap();
        }
        sw.finish().unwrap();
        let valid = fs::read(&base_path).unwrap();
        // Footer layout:
        // page_index_off(8) | i_count(8)+3*16 | p_count(8)+4*16 | d_libs(8)+2*16 | d_counts(8)+2*16
        let i_span0_rel = 8 + 8;
        let i_span1_rel = i_span0_rel + 16;
        let i_span2_rel = i_span0_rel + 2 * 16;
        let p_span0_rel = i_span0_rel + 3 * 16 + 8;
        let p_last_rel = p_span0_rel + 3 * 16;
        let dc_span0_rel = p_span0_rel + 4 * 16 + (8 + 2 * 16) + 8;

        let encode_delta = |vals: &[u64]| -> Vec<u8> {
            let mut buf = Vec::new();
            buf.extend_from_slice(&vals[0].to_le_bytes());
            for w in vals.windows(2) {
                encode_uleb128_u64(w[1] - w[0], &mut buf);
            }
            buf
        };

        // 3a. Cross-block I non-monotonicity inside page 0: block 1 starts at 150 <= block 0 max 200.
        let bad_cross_i =
            replace_block_in_chunk(&valid, i_span1_rel, &encode_delta(&[150, 400]), &mut comp);
        let p_cross = dir.path().join("cross_i.nsc");
        fs::write(&p_cross, &bad_cross_i).unwrap();
        let r_cross = ChunkReader::open(&p_cross).unwrap();
        assert!(matches!(
            r_cross
                .cursor(4)
                .unwrap()
                .lookup_sorted_batch(&[350], &[true, true]),
            Err(NascaError::Format(_))
        ));

        // 3b. Cross-page I non-monotonicity: page 1 starts at 400 <= page 0 max 400.
        let bad_page_i =
            replace_block_in_chunk(&valid, i_span2_rel, &encode_delta(&[400, 600]), &mut comp);
        let p_page_i = dir.path().join("cross_page_i.nsc");
        fs::write(&p_page_i, &bad_page_i).unwrap();
        let r_page_i = ChunkReader::open(&p_page_i).unwrap();
        assert!(matches!(
            r_page_i
                .cursor(4)
                .unwrap()
                .lookup_sorted_batch(&[550], &[true, true]),
            Err(NascaError::Format(_))
        ));

        // 3c. Page maximum mismatch against H: block 1 ends at 399 != page_max 400.
        let bad_pmax =
            replace_block_in_chunk(&valid, i_span1_rel, &encode_delta(&[300, 399]), &mut comp);
        let p_pmax = dir.path().join("pmax_mismatch.nsc");
        fs::write(&p_pmax, &bad_pmax).unwrap();
        let r_pmax = ChunkReader::open(&p_pmax).unwrap();
        assert!(matches!(
            r_pmax
                .cursor(4)
                .unwrap()
                .lookup_sorted_batch(&[350], &[true, true]),
            Err(NascaError::Format(_))
        ));

        // 3d. P[0] != 0 rejected when loading first P block.
        let bad_p0 = replace_block_in_chunk(&valid, p_span0_rel, &encode_delta(&[1, 1]), &mut comp);
        let p_p0 = dir.path().join("bad_p0.nsc");
        fs::write(&p_p0, &bad_p0).unwrap();
        let r_p0 = ChunkReader::open(&p_p0).unwrap();
        assert!(matches!(
            r_p0.cursor(4).unwrap().postings_at(0),
            Err(NascaError::Format(_))
        ));

        // 3e. *P.last() != header.n_postings rejected when loading last P block (P[6] = 5 instead of 6).
        let bad_plast = replace_block_in_chunk(&valid, p_last_rel, &encode_delta(&[5]), &mut comp);
        let p_plast = dir.path().join("bad_plast.nsc");
        fs::write(&p_plast, &bad_plast).unwrap();
        let r_plast = ChunkReader::open(&p_plast).unwrap();
        assert!(matches!(
            r_plast.cursor(4).unwrap().postings_at(5),
            Err(NascaError::Format(_))
        ));

        // 3f. Zero count inside on-disk D_counts block rejected during query.
        let bad_zero_dc = replace_block_in_chunk(&valid, dc_span0_rel, &[1, 0, 3, 4], &mut comp);
        let p_zdc = dir.path().join("zero_dc.nsc");
        fs::write(&p_zdc, &bad_zero_dc).unwrap();
        let r_zdc = ChunkReader::open(&p_zdc).unwrap();
        assert!(matches!(
            r_zdc.cursor(4).unwrap().postings_at(0),
            Err(NascaError::Format(_))
        ));

        // 4. Corrupt page index H parsing checks.
        let hdr = ChunkReader::open(&base_path).unwrap().header().clone();
        // 4a. Non-increasing leaf entries: [400, 400].
        let mut pi_noninc = Vec::new();
        pi_noninc.extend_from_slice(&1u32.to_le_bytes());
        pi_noninc.extend_from_slice(&2u64.to_le_bytes());
        pi_noninc.extend_from_slice(&400u64.to_le_bytes());
        pi_noninc.extend_from_slice(&400u64.to_le_bytes());
        assert!(matches!(
            parse_page_index(&pi_noninc, &hdr),
            Err(NascaError::Format(_))
        ));

        // 4b. Leaf length mismatch (1 instead of 2).
        let mut pi_len = Vec::new();
        pi_len.extend_from_slice(&1u32.to_le_bytes());
        pi_len.extend_from_slice(&1u64.to_le_bytes());
        pi_len.extend_from_slice(&600u64.to_le_bytes());
        assert!(matches!(
            parse_page_index(&pi_len, &hdr),
            Err(NascaError::Format(_))
        ));

        // 4c. Trailing bytes after valid page index.
        let mut pi_trail = Vec::new();
        pi_trail.extend_from_slice(&1u32.to_le_bytes());
        pi_trail.extend_from_slice(&2u64.to_le_bytes());
        pi_trail.extend_from_slice(&400u64.to_le_bytes());
        pi_trail.extend_from_slice(&600u64.to_le_bytes());
        pi_trail.push(0x42);
        assert!(matches!(
            parse_page_index(&pi_trail, &hdr),
            Err(NascaError::Format(_))
        ));

        // 4d. Multi-level parent key mismatch against child span maximum.
        let mut hdr_2lvl = hdr.clone();
        hdr_2lvl.page_size = 2;
        hdr_2lvl.n_kmers = 6; // 3 leaves -> root len 2 (child spans [0..2], [2..3])
        let mut pi_parent = Vec::new();
        pi_parent.extend_from_slice(&2u32.to_le_bytes());
        // Level 0 (root): wrong parent key 250 instead of 400.
        pi_parent.extend_from_slice(&2u64.to_le_bytes());
        pi_parent.extend_from_slice(&250u64.to_le_bytes());
        pi_parent.extend_from_slice(&600u64.to_le_bytes());
        // Level 1 (leaves): [200, 400, 600].
        pi_parent.extend_from_slice(&3u64.to_le_bytes());
        pi_parent.extend_from_slice(&200u64.to_le_bytes());
        pi_parent.extend_from_slice(&400u64.to_le_bytes());
        pi_parent.extend_from_slice(&600u64.to_le_bytes());
        assert!(matches!(
            parse_page_index(&pi_parent, &hdr_2lvl),
            Err(NascaError::Format(_))
        ));

        // 4e. Non-empty page index in empty chunk.
        let mut hdr_empty = hdr;
        hdr_empty.n_kmers = 0;
        hdr_empty.n_postings = 0;
        assert!(matches!(
            parse_page_index(&pi_len, &hdr_empty),
            Err(NascaError::Format(_))
        ));
    }

    #[test]
    fn u16_max_library_boundary_roundtrip_and_overflow_rejection() {
        let dir = tempdir().unwrap();
        let max_libs = u16::MAX as usize;
        let lib_ids: Vec<u32> = (0..max_libs as u32).map(|i| i + 1000).collect();

        // 65,536 libraries (> u16::MAX) must be rejected cleanly.
        let mut too_many = lib_ids.clone();
        too_many.push(999_999);
        assert!(matches!(
            ChunkStreamWriter::new(&dir.path().join("overflow.nsc"), 20, &too_many),
            Err(NascaError::InvalidInput(_))
        ));

        // Exact u16::MAX (65,535) libraries succeeds and handles worst-case D_libs zigzag jumps.
        let path = dir.path().join("max_libs.nsc");
        let last_local = (max_libs - 1) as u16;
        let mid_local = (max_libs / 2) as u16;
        let mut sw = ChunkStreamWriter::new(&path, 20, &lib_ids).unwrap();
        sw.push_kmer(100, &[(0, 10), (mid_local, 20), (last_local, 30)])
            .unwrap();
        sw.push_kmer(200, &[(0, 40), (last_local, 50)]).unwrap();
        let meta = sw.finish().unwrap();
        assert_eq!(meta.header.n_libraries, u16::MAX as u32);
        assert_eq!(meta.header.n_kmers, 2);
        assert_eq!(meta.header.n_postings, 5);

        let reader = ChunkReader::open(&path).unwrap();
        reader.verify_checksum().unwrap();
        assert_eq!(reader.library_ids().len(), max_libs);
        let mut cursor = reader.cursor(4).unwrap();
        assert_eq!(
            cursor.postings_at(0).unwrap(),
            vec![
                (lib_ids[0], 10),
                (lib_ids[mid_local as usize], 20),
                (lib_ids[last_local as usize], 30),
            ]
        );
        assert_eq!(
            cursor.postings_at(1).unwrap(),
            vec![(lib_ids[0], 40), (lib_ids[last_local as usize], 50)]
        );
    }

    #[test]
    fn block_size_upper_bound_and_max_block_bytes_saturation() {
        let dir = tempdir().unwrap();

        // 1. Writer rejects block_size and posting_block_size exceeding MAX_BLOCK_SIZE.
        for (bs, pbs) in [
            (MAX_BLOCK_SIZE + 1, DEFAULT_POSTING_BLOCK_SIZE),
            (u32::MAX, DEFAULT_POSTING_BLOCK_SIZE),
            (DEFAULT_BLOCK_SIZE, MAX_BLOCK_SIZE + 1),
            (DEFAULT_BLOCK_SIZE, u32::MAX),
        ] {
            let err = ChunkStreamWriter::with_params(
                &dir.path().join("bad_bs.nsc"),
                20,
                &[1],
                bs,
                pbs,
                DEFAULT_PAGE_SIZE,
            )
            .err()
            .expect("oversized block parameters must fail");
            assert!(matches!(err, NascaError::InvalidInput(_)), "got {err:?}");
        }

        // 2. decode_header accepts MAX_BLOCK_SIZE boundary and rejects > MAX_BLOCK_SIZE.
        let valid_path = dir.path().join("valid.nsc");
        write_chunk(&valid_path, 20, &[(1, vec![(100, 3), (200, 5)])]).unwrap();
        let valid = fs::read(&valid_path).unwrap();

        let mut at_max = valid.clone();
        at_max[12..16].copy_from_slice(&MAX_BLOCK_SIZE.to_le_bytes());
        at_max[16..20].copy_from_slice(&MAX_BLOCK_SIZE.to_le_bytes());
        let decoded = decode_header(&at_max).unwrap();
        assert_eq!(decoded.block_size, MAX_BLOCK_SIZE);
        assert_eq!(decoded.posting_block_size, MAX_BLOCK_SIZE);

        for bad in [MAX_BLOCK_SIZE + 1, u32::MAX] {
            let mut bad_bs = valid.clone();
            bad_bs[12..16].copy_from_slice(&bad.to_le_bytes());
            assert!(matches!(
                decode_header(&bad_bs),
                Err(NascaError::Format(_))
            ));

            let mut bad_pbs = valid.clone();
            bad_pbs[16..20].copy_from_slice(&bad.to_le_bytes());
            assert!(matches!(
                decode_header(&bad_pbs),
                Err(NascaError::Format(_))
            ));
        }

        // 3. Crafted .nsc file with block_size = u32::MAX and huge uncompressed_len fails at open.
        let mut crafted = valid.clone();
        crafted[12..16].copy_from_slice(&u32::MAX.to_le_bytes());
        let footer_off = u64::from_le_bytes(crafted[48..56].try_into().unwrap()) as usize;
        // Footer layout: page_index_offset(8) | i_count(8) | i_span0(offset:8, comp:4, uncomp:4)
        let i_span0_uncomp_off = footer_off + 8 + 8 + 12;
        crafted[i_span0_uncomp_off..i_span0_uncomp_off + 4]
            .copy_from_slice(&50_000_000u32.to_le_bytes());
        let crafted_path = dir.path().join("crafted_block_size.nsc");
        fs::write(&crafted_path, &crafted).unwrap();
        assert!(matches!(
            ChunkReader::open(&crafted_path),
            Err(NascaError::Format(_))
        ));

        let mut crafted_pbs = valid;
        crafted_pbs[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        let crafted_pbs_path = dir.path().join("crafted_posting_block_size.nsc");
        fs::write(&crafted_pbs_path, &crafted_pbs).unwrap();
        assert!(matches!(
            ChunkReader::open(&crafted_pbs_path),
            Err(NascaError::Format(_))
        ));

        // 4. max_*_block_bytes saturate cleanly instead of overflowing usize.
        assert_eq!(max_u64_delta_block_bytes(usize::MAX), usize::MAX);
        assert_eq!(max_d_libs_block_bytes(usize::MAX), usize::MAX);
        assert_eq!(max_d_counts_block_bytes(usize::MAX), usize::MAX);
    }
}
