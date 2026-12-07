use std::collections::{BTreeMap, HashMap};
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use crate::io_util::open_auto_buf_reader;
use crate::kmer::{encode_kmer, is_homopolymer, revcomp_kmer, validate_k, BASE_LUT};
use crate::{NascaError, Result};

/// Default 3′ Illumina TruSeq / csRNA-seq small RNA adapter prefix.
pub const DEFAULT_CSRNA_ADAPTER: &[u8] = b"AGATCGGAAGAGCACACGTCT";
/// Default 3′ Illumina TruSeq Small RNA RA3 adapter prefix used by classic GRO-cap.
pub const DEFAULT_GROCAP_ADAPTER: &[u8] = b"TGGAATTCTCGGGTGCCAAGG";
/// Default 3′ Illumina TruSeq Small RNA RA3/VRA3 adapter prefix used by PRO-cap.
pub const DEFAULT_PROCAP_ADAPTER: &[u8] = DEFAULT_GROCAP_ADAPTER;
/// Reverse complement of Illumina RA5/VRA5 5′ RNA adapter (`GTTCAGAGTTCTACAGTCCGACGATC`),
/// encountered as the 3′ read-through adapter on R2-TSS / reverse-oriented PRO-cap libraries.
pub const ILLUMINA_RA5_REVCOMP_ADAPTER: &[u8] = b"GATCGTCGGACTGTAGAACTCTGAAC";
/// Legacy Illumina Small RNA v1.5 3′ adapter prefix used by older GRO-cap/PRO-cap libraries.
pub const ILLUMINA_SMALL_RNA_V15_ADAPTER: &[u8] = b"TCGTATGCCGTCTTCTGCTTG";
/// Illumina TruSeq / RA3 i7 index linker preceding the universal P7 flowcell tail
/// (`TCGTATGCCGTCTTCTGCTTG`), used during 3′ adapter detection to distinguish downstream P7
/// read-through from legacy Small RNA v1.5 3′ adapters.
const ILLUMINA_I7_LINKER: &[u8] = b"AACTCCAGTCAC";
/// Priority-ordered candidate 3′ adapters for GRO-cap auto-detection.
pub const GROCAP_CANDIDATE_ADAPTERS: &[&[u8]] = &[
    DEFAULT_GROCAP_ADAPTER,
    DEFAULT_CSRNA_ADAPTER,
    ILLUMINA_SMALL_RNA_V15_ADAPTER,
];
/// Priority-ordered candidate 3′ adapters for PRO-cap auto-detection.
pub const PROCAP_CANDIDATE_ADAPTERS: &[&[u8]] = &[
    DEFAULT_PROCAP_ADAPTER,
    ILLUMINA_RA5_REVCOMP_ADAPTER,
    DEFAULT_CSRNA_ADAPTER,
    ILLUMINA_SMALL_RNA_V15_ADAPTER,
];
/// Maximum combined UMI length (`umi_len + umi_3p_len`) packed into a 2-bit `u64`.
pub const MAX_TOTAL_UMI_LEN: u8 = 32;
/// Maximum FASTQ reads sampled for 3′ adapter auto-detection.
pub const DEFAULT_ADAPTER_DETECT_SAMPLE_READS: usize = 20_000;

/// Sequencing library layout associated with an assay flavor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibraryLayout {
    Single,
    Paired,
}

impl LibraryLayout {
    /// Return the canonical uppercase layout string (`"SINGLE"` or `"PAIRED"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            LibraryLayout::Single => "SINGLE",
            LibraryLayout::Paired => "PAIRED",
        }
    }
}

/// Read mate carrying the 5′ TSS anchor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadMate {
    R1,
    R2,
}

impl ReadMate {
    /// Return the canonical mate identifier (`"R1"` or `"R2"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            ReadMate::R1 => "R1",
            ReadMate::R2 => "R2",
        }
    }
}

/// Orientation of the TSS-bearing mate relative to the nascent RNA sense strand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadOrientation {
    Sense,
    Antisense,
}

impl ReadOrientation {
    /// Return the canonical orientation string (`"sense"` or `"antisense"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            ReadOrientation::Sense => "sense",
            ReadOrientation::Antisense => "antisense",
        }
    }
}

/// UMI deduplication algorithm applied per 5′-anchored *k*-mer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UmiDedupMode {
    /// Smith et al. (2017) `umi_tools` directional adjacency:
    /// collapse `u_child` into `u_parent` when `hamming(u_parent, u_child) == 1`
    /// and `count(u_parent) >= 2 * count(u_child) - 1`.
    #[default]
    Directional,
    /// Collapse only identical `(kmer, umi)` pairs.
    Exact,
}

impl UmiDedupMode {
    /// Return the canonical lowercase identifier (`"directional"` or `"exact"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            UmiDedupMode::Directional => "directional",
            UmiDedupMode::Exact => "exact",
        }
    }
}

impl FromStr for UmiDedupMode {
    type Err = NascaError;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "directional" => Ok(UmiDedupMode::Directional),
            "exact" => Ok(UmiDedupMode::Exact),
            other => Err(NascaError::InvalidInput(format!(
                "unsupported umi_dedup mode '{other}'; expected 'directional' or 'exact'"
            ))),
        }
    }
}

/// Supported assay flavors for library counting and index metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssayFlavor {
    CsrnaSe,
    CsrnaInputSe,
    CsrnaPeR1,
    CsrnaInputPeR1,
    GrocapSe,
    GrocapTapMinusSe,
    GrocapPeR1,
    GrocapTapMinusPeR1,
    GrocapPeR2,
    GrocapTapMinusPeR2,
    ProcapSe,
    ProcapTapMinusSe,
    ProcapPeR1,
    ProcapTapMinusPeR1,
    ProcapPeR2,
    ProcapTapMinusPeR2,
}

impl AssayFlavor {
    /// Return the canonical string identifier for this assay flavor.
    pub fn as_str(&self) -> &'static str {
        match self {
            AssayFlavor::CsrnaSe => "csrna_se",
            AssayFlavor::CsrnaInputSe => "csrna_input_se",
            AssayFlavor::CsrnaPeR1 => "csrna_pe_r1",
            AssayFlavor::CsrnaInputPeR1 => "csrna_input_pe_r1",
            AssayFlavor::GrocapSe => "grocap_se",
            AssayFlavor::GrocapTapMinusSe => "grocap_tap_minus_se",
            AssayFlavor::GrocapPeR1 => "grocap_pe_r1",
            AssayFlavor::GrocapTapMinusPeR1 => "grocap_tap_minus_pe_r1",
            AssayFlavor::GrocapPeR2 => "grocap_pe_r2",
            AssayFlavor::GrocapTapMinusPeR2 => "grocap_tap_minus_pe_r2",
            AssayFlavor::ProcapSe => "procap_se",
            AssayFlavor::ProcapTapMinusSe => "procap_tap_minus_se",
            AssayFlavor::ProcapPeR1 => "procap_pe_r1",
            AssayFlavor::ProcapTapMinusPeR1 => "procap_tap_minus_pe_r1",
            AssayFlavor::ProcapPeR2 => "procap_pe_r2",
            AssayFlavor::ProcapTapMinusPeR2 => "procap_tap_minus_pe_r2",
        }
    }
}

impl FromStr for AssayFlavor {
    type Err = NascaError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "csrna_se" => Ok(AssayFlavor::CsrnaSe),
            "csrna_input_se" => Ok(AssayFlavor::CsrnaInputSe),
            "csrna_pe_r1" => Ok(AssayFlavor::CsrnaPeR1),
            "csrna_input_pe_r1" => Ok(AssayFlavor::CsrnaInputPeR1),
            "grocap_se" => Ok(AssayFlavor::GrocapSe),
            "grocap_tap_minus_se" => Ok(AssayFlavor::GrocapTapMinusSe),
            "grocap_pe_r1" => Ok(AssayFlavor::GrocapPeR1),
            "grocap_tap_minus_pe_r1" => Ok(AssayFlavor::GrocapTapMinusPeR1),
            "grocap_pe_r2" => Ok(AssayFlavor::GrocapPeR2),
            "grocap_tap_minus_pe_r2" => Ok(AssayFlavor::GrocapTapMinusPeR2),
            "procap_se" => Ok(AssayFlavor::ProcapSe),
            "procap_tap_minus_se" => Ok(AssayFlavor::ProcapTapMinusSe),
            "procap_pe_r1" => Ok(AssayFlavor::ProcapPeR1),
            "procap_tap_minus_pe_r1" => Ok(AssayFlavor::ProcapTapMinusPeR1),
            "procap_pe_r2" => Ok(AssayFlavor::ProcapPeR2),
            "procap_tap_minus_pe_r2" => Ok(AssayFlavor::ProcapTapMinusPeR2),
            other => Err(NascaError::InvalidFlavor(format!(
                "unsupported assay flavor '{other}'"
            ))),
        }
    }
}

/// Configuration controlling layout, mate selection, orientation, adapter trimming, and UMI handling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlavorConfig {
    pub flavor: AssayFlavor,
    pub layout: LibraryLayout,
    pub tss_mate: ReadMate,
    pub orientation: ReadOrientation,
    /// Fallback/fixed 3′ adapter prefix used for trimming when [`Self::candidate_adapters`] is
    /// empty or auto-detection finds no dominant candidate.
    pub adapter_prefix: Vec<u8>,
    /// Candidate 3′ adapter prefixes for automatic detection before counting.
    ///
    /// Precedence: when non-empty, [`count_library_fastqs_with_options`] samples reads and, if a
    /// candidate passes support and separation thresholds, uses that detected adapter instead of
    /// [`Self::adapter_prefix`]. Use [`FlavorConfig::with_adapter`] (or clear
    /// `candidate_adapters`) to pin an explicit adapter or disable trimming with an empty slice.
    pub candidate_adapters: Vec<Vec<u8>>,
    /// 5′ UMI length (in nt) at the start of the TSS-bearing mate.
    pub umi_len: u8,
    /// 3′ RNA-end / companion-mate UMI length (in nt; paired-end flavors only). When `> 0`,
    /// requires lockstep streaming of the companion mate; on short read-through inserts,
    /// `umi_3p_len` bases upstream of any matched 3′ adapter are also trimmed before checking
    /// `insert_len >= k`.
    pub umi_3p_len: u8,
    /// UMI collapsing algorithm applied per 5′-anchored *k*-mer when UMI deduplication is active.
    pub umi_dedup: UmiDedupMode,
    pub min_adapter_overlap: usize,
    pub max_adapter_mismatches: usize,
}

impl FlavorConfig {
    /// Construct the default configuration for the given assay flavor.
    pub fn from_flavor(flavor: AssayFlavor) -> Self {
        let (layout, tss_mate, orientation, adapter_prefix, candidate_adapters) = match flavor {
            AssayFlavor::CsrnaSe | AssayFlavor::CsrnaInputSe => (
                LibraryLayout::Single,
                ReadMate::R1,
                ReadOrientation::Sense,
                DEFAULT_CSRNA_ADAPTER.to_vec(),
                Vec::new(),
            ),
            AssayFlavor::CsrnaPeR1 | AssayFlavor::CsrnaInputPeR1 => (
                LibraryLayout::Paired,
                ReadMate::R1,
                ReadOrientation::Sense,
                DEFAULT_CSRNA_ADAPTER.to_vec(),
                Vec::new(),
            ),
            AssayFlavor::GrocapSe | AssayFlavor::GrocapTapMinusSe => (
                LibraryLayout::Single,
                ReadMate::R1,
                ReadOrientation::Sense,
                DEFAULT_GROCAP_ADAPTER.to_vec(),
                GROCAP_CANDIDATE_ADAPTERS
                    .iter()
                    .map(|s| s.to_vec())
                    .collect(),
            ),
            AssayFlavor::GrocapPeR1 | AssayFlavor::GrocapTapMinusPeR1 => (
                LibraryLayout::Paired,
                ReadMate::R1,
                ReadOrientation::Sense,
                DEFAULT_GROCAP_ADAPTER.to_vec(),
                GROCAP_CANDIDATE_ADAPTERS
                    .iter()
                    .map(|s| s.to_vec())
                    .collect(),
            ),
            AssayFlavor::GrocapPeR2 | AssayFlavor::GrocapTapMinusPeR2 => (
                LibraryLayout::Paired,
                ReadMate::R2,
                ReadOrientation::Sense,
                DEFAULT_GROCAP_ADAPTER.to_vec(),
                GROCAP_CANDIDATE_ADAPTERS
                    .iter()
                    .map(|s| s.to_vec())
                    .collect(),
            ),
            AssayFlavor::ProcapSe | AssayFlavor::ProcapTapMinusSe => (
                LibraryLayout::Single,
                ReadMate::R1,
                ReadOrientation::Sense,
                DEFAULT_PROCAP_ADAPTER.to_vec(),
                PROCAP_CANDIDATE_ADAPTERS
                    .iter()
                    .map(|s| s.to_vec())
                    .collect(),
            ),
            AssayFlavor::ProcapPeR1 | AssayFlavor::ProcapTapMinusPeR1 => (
                LibraryLayout::Paired,
                ReadMate::R1,
                ReadOrientation::Sense,
                DEFAULT_PROCAP_ADAPTER.to_vec(),
                PROCAP_CANDIDATE_ADAPTERS
                    .iter()
                    .map(|s| s.to_vec())
                    .collect(),
            ),
            AssayFlavor::ProcapPeR2 | AssayFlavor::ProcapTapMinusPeR2 => (
                LibraryLayout::Paired,
                ReadMate::R2,
                ReadOrientation::Sense,
                DEFAULT_PROCAP_ADAPTER.to_vec(),
                PROCAP_CANDIDATE_ADAPTERS
                    .iter()
                    .map(|s| s.to_vec())
                    .collect(),
            ),
        };
        Self {
            flavor,
            layout,
            tss_mate,
            orientation,
            adapter_prefix,
            candidate_adapters,
            umi_len: 0,
            umi_3p_len: 0,
            umi_dedup: UmiDedupMode::Directional,
            min_adapter_overlap: 8,
            max_adapter_mismatches: 1,
        }
    }

    /// Pin an explicit 3′ adapter prefix (or pass empty to disable trimming) and clear
    /// [`Self::candidate_adapters`] so auto-detection cannot override it.
    pub fn with_adapter(mut self, adapter_prefix: impl Into<Vec<u8>>) -> Self {
        self.adapter_prefix = adapter_prefix.into();
        self.candidate_adapters.clear();
        self
    }

    /// Configure 5′ TSS-mate UMI length, 3′/companion-mate UMI length, and deduplication mode.
    pub fn with_umi(mut self, umi_len: u8, umi_3p_len: u8, umi_dedup: UmiDedupMode) -> Self {
        self.umi_len = umi_len;
        self.umi_3p_len = umi_3p_len;
        self.umi_dedup = umi_dedup;
        self
    }

    /// Return `true` when counting requires lockstep streaming of the companion paired-end mate.
    pub fn needs_paired_mate(&self) -> bool {
        self.layout == LibraryLayout::Paired && self.umi_3p_len > 0
    }
}

/// Quality-control summary statistics produced while streaming library FASTQs.
///
/// Invariants:
/// - `total_reads == kept_reads + too_short_reads + filtered_reads`
/// - `effective_reads == kept_reads` when UMI deduplication is inactive, or the sum of
///   collapsed molecule counts (before `min_count` filtering) when UMI deduplication is active
/// - `unique_kmers` is the count of returned unique *k*-mers (after `min_count` filtering)
/// - `singleton_kmers` is the count of unique *k*-mers with `count == 1` before `min_count` filtering
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LibraryQcStats {
    pub total_reads: u64,
    pub kept_reads: u64,
    pub effective_reads: u64,
    pub adapter_trimmed_reads: u64,
    pub too_short_reads: u64,
    pub filtered_reads: u64,
    pub unique_kmers: u64,
    pub singleton_kmers: u64,
    pub median_insert_len: u32,
}

const ADAPTER_INVALID_BASE: u8 = 0xFE;

#[inline]
fn encode_adapter_base(b: u8) -> u8 {
    let bits = BASE_LUT[b as usize];
    if bits == 0xFF {
        ADAPTER_INVALID_BASE
    } else {
        bits
    }
}

fn encode_adapter_bits(adapter: &[u8]) -> Vec<u8> {
    adapter.iter().map(|&b| encode_adapter_base(b)).collect()
}

fn trim_3p_adapter_internal_bits(
    seq: &[u8],
    adapter_bits: &[u8],
    min_overlap: usize,
    max_mismatches: usize,
) -> Option<usize> {
    if adapter_bits.is_empty() || seq.is_empty() || min_overlap == 0 {
        return None;
    }

    let eff_min_overlap = min_overlap.min(adapter_bits.len());
    let eff_max_mismatches = if adapter_bits.len() < min_overlap {
        0
    } else {
        max_mismatches
    };

    if seq.len() >= eff_min_overlap {
        for pos in 0..=seq.len() - eff_min_overlap {
            let cmp_len = adapter_bits.len().min(seq.len() - pos);
            let mut mismatches = 0usize;
            for i in 0..cmp_len {
                if BASE_LUT[seq[pos + i] as usize] != adapter_bits[i] {
                    mismatches += 1;
                    if mismatches > eff_max_mismatches {
                        break;
                    }
                }
            }
            if mismatches <= eff_max_mismatches {
                return Some(pos);
            }
        }
    }

    None
}

fn trim_3p_adapter_bits(
    seq: &[u8],
    adapter_bits: &[u8],
    min_overlap: usize,
    max_mismatches: usize,
) -> Option<usize> {
    if adapter_bits.is_empty() || seq.is_empty() || min_overlap == 0 {
        return None;
    }

    if let Some(pos) = trim_3p_adapter_internal_bits(seq, adapter_bits, min_overlap, max_mismatches)
    {
        return Some(pos);
    }

    let eff_min_overlap = min_overlap.min(adapter_bits.len());
    let max_overhang = (eff_min_overlap - 1).min(adapter_bits.len()).min(seq.len());
    for overhang_len in (4..=max_overhang).rev() {
        let start = seq.len() - overhang_len;
        if (0..overhang_len).all(|i| BASE_LUT[seq[start + i] as usize] == adapter_bits[i]) {
            return Some(start);
        }
    }

    None
}

/// Detect and return the 0-based start index of a 3′ adapter match in `seq`.
///
/// Scans internal positions left-to-right requiring `>= min(min_overlap, adapter.len())`
/// overlapping bases and `<= max_mismatches` (requiring `0` mismatches when
/// `adapter.len() < min_overlap`, with `N`/non-ACGT counted as a mismatch). If no internal
/// match is found, falls back to exact trailing overhangs at the 3′ end of length
/// `eff_min_overlap - 1` down to `4`.
pub fn trim_3p_adapter(
    seq: &[u8],
    adapter: &[u8],
    min_overlap: usize,
    max_mismatches: usize,
) -> Option<usize> {
    if adapter.is_empty() || seq.is_empty() || min_overlap == 0 {
        return None;
    }
    if adapter.len() <= 64 {
        let mut stack_buf = [ADAPTER_INVALID_BASE; 64];
        for (dst, &b) in stack_buf.iter_mut().zip(adapter.iter()) {
            *dst = encode_adapter_base(b);
        }
        trim_3p_adapter_bits(
            seq,
            &stack_buf[..adapter.len()],
            min_overlap,
            max_mismatches,
        )
    } else {
        let bits = encode_adapter_bits(adapter);
        trim_3p_adapter_bits(seq, &bits, min_overlap, max_mismatches)
    }
}

/// Sample up to `max_sample_reads` validated FASTQ reads across `paths` and detect the dominant
/// 3′ adapter from `candidates` via strong internal matches (`>= 10 bp`, `<= 1` mismatch),
/// skipping `skip_5p` leading bases (such as a 5′ UMI) before scanning each read.
///
/// Each read credits only its 5′-most matching candidate (breaking exact position ties by
/// candidate priority order), and downstream Illumina P7 tail matches
/// (`ILLUMINA_SMALL_RNA_V15_ADAPTER`) preceded by the TruSeq/RA3 i7 linker (`AACTCCAGTCAC`) are
/// ignored so long read-through or 5′-truncated TruSeq dimers do not suppress the true 3′ adapter.
///
/// Returns `Ok(None)` when no candidate meets minimum support and 2× separation over the runner-up,
/// signalling callers to fall back to `FlavorConfig::adapter_prefix`.
pub fn detect_3p_adapter_with_offset(
    paths: &[PathBuf],
    candidates: &[Vec<u8>],
    max_sample_reads: usize,
    skip_5p: usize,
) -> Result<Option<Vec<u8>>> {
    if candidates.is_empty() || paths.is_empty() || max_sample_reads == 0 {
        return Ok(None);
    }

    let encoded_candidates: Vec<(usize, Vec<u8>, bool)> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| !c.is_empty())
        .map(|(idx, c)| {
            let is_v15 = c.eq_ignore_ascii_case(ILLUMINA_SMALL_RNA_V15_ADAPTER);
            (idx, encode_adapter_bits(c), is_v15)
        })
        .collect();
    if encoded_candidates.is_empty() {
        return Ok(None);
    }
    let i7_linker_bits = encode_adapter_bits(ILLUMINA_I7_LINKER);

    let mut hits = vec![0u64; encoded_candidates.len()];
    let mut sampled_reads: u64 = 0;

    let mut header = Vec::with_capacity(128);
    let mut seq = Vec::with_capacity(256);
    let mut plus = Vec::with_capacity(16);
    let mut qual = Vec::with_capacity(256);

    for path in paths {
        if sampled_reads >= max_sample_reads as u64 {
            break;
        }
        let mut reader = open_auto_buf_reader(path, 64 * 1024)?;
        let mut record_idx: u64 = 0;
        while sampled_reads < max_sample_reads as u64 {
            if !read_fastq_record(
                &mut *reader,
                path,
                &mut record_idx,
                &mut header,
                &mut seq,
                &mut plus,
                &mut qual,
            )? {
                break;
            }
            sampled_reads += 1;
            if seq.len() <= skip_5p {
                continue;
            }
            let scan_seq = &seq[skip_5p..];
            let mut earliest: Option<(usize, usize)> = None;
            for (slot, (_, cand_bits, is_v15)) in encoded_candidates.iter().enumerate() {
                let det_min_overlap = 10usize.min(cand_bits.len());
                let det_max_mm = if cand_bits.len() < 10 { 0 } else { 1 };
                if let Some(pos) =
                    trim_3p_adapter_internal_bits(scan_seq, cand_bits, det_min_overlap, det_max_mm)
                {
                    if *is_v15
                        && trim_3p_adapter_internal_bits(
                            &scan_seq[..pos],
                            &i7_linker_bits,
                            ILLUMINA_I7_LINKER.len(),
                            1,
                        )
                        .is_some()
                    {
                        continue;
                    }
                    if earliest.is_none_or(|(best_pos, _)| pos < best_pos) {
                        earliest = Some((pos, slot));
                    }
                }
            }
            if let Some((_, winning_slot)) = earliest {
                hits[winning_slot] += 1;
            }
        }
    }

    if sampled_reads == 0 {
        return Ok(None);
    }

    let mut best_slot = 0usize;
    let mut best_hits = 0u64;
    let mut second_hits = 0u64;
    for (slot, &count) in hits.iter().enumerate() {
        if count > best_hits {
            second_hits = best_hits;
            best_hits = count;
            best_slot = slot;
        } else if count > second_hits {
            second_hits = count;
        }
    }

    let min_hits = if sampled_reads <= 50 {
        sampled_reads.min(2)
    } else {
        5u64
    };
    let hit_rate = (best_hits as f64) / (sampled_reads as f64);
    let separated = second_hits == 0 || best_hits >= second_hits.saturating_mul(2);
    if best_hits >= min_hits && hit_rate >= 0.005 && separated {
        let orig_idx = encoded_candidates[best_slot].0;
        Ok(Some(candidates[orig_idx].clone()))
    } else {
        Ok(None)
    }
}

/// Sample up to `max_sample_reads` validated FASTQ reads across `paths` and detect the dominant
/// 3′ adapter from `candidates` via strong internal matches (`>= 10 bp`, `<= 1` mismatch).
pub fn detect_3p_adapter(
    paths: &[PathBuf],
    candidates: &[Vec<u8>],
    max_sample_reads: usize,
) -> Result<Option<Vec<u8>>> {
    detect_3p_adapter_with_offset(paths, candidates, max_sample_reads, 0)
}

#[inline]
fn encode_umi(seq: &[u8]) -> Option<u64> {
    if seq.len() > usize::from(MAX_TOTAL_UMI_LEN) {
        return None;
    }
    let mut code = 0u64;
    for &b in seq {
        let bits = BASE_LUT[b as usize];
        if bits == 0xFF {
            return None;
        }
        code = (code << 2) | u64::from(bits);
    }
    Some(code)
}

#[inline]
fn pack_umi(umi5: u64, umi3: u64, umi3_len: u8) -> u64 {
    if umi3_len == 0 {
        umi5
    } else if umi3_len >= MAX_TOTAL_UMI_LEN {
        umi3
    } else {
        (umi5 << (2 * u32::from(umi3_len))) | umi3
    }
}

#[inline]
fn fastq_read_id(header: &[u8]) -> &[u8] {
    let s = header.strip_prefix(b"@").unwrap_or(header);
    let end = s
        .iter()
        .position(|&b| b == b' ' || b == b'\t')
        .unwrap_or(s.len());
    let token = &s[..end];
    token
        .strip_suffix(b"/1")
        .or_else(|| token.strip_suffix(b"/2"))
        .unwrap_or(token)
}

#[inline]
fn is_hamming_1_2bit(a: u64, b: u64) -> bool {
    let diff = a ^ b;
    let base_diff = (diff | (diff >> 1)) & 0x5555_5555_5555_5555;
    base_diff.count_ones() == 1
}

fn collapse_directional_pairwise(entries: &[(u64, u32)]) -> u32 {
    let n = entries.len();
    if n <= 1 {
        return n as u32;
    }
    let mut visited = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut clusters: u32 = 0;

    for root in 0..n {
        if visited[root] {
            continue;
        }
        clusters = clusters.saturating_add(1);
        visited[root] = true;
        stack.push(root);
        while let Some(u) = stack.pop() {
            let (umi_u, count_u) = entries[u];
            let count_u64 = u64::from(count_u);
            for (v, &(umi_v, count_v)) in entries.iter().enumerate() {
                if visited[v] {
                    continue;
                }
                let threshold = u64::from(count_v).saturating_mul(2).saturating_sub(1);
                if count_u64 >= threshold && is_hamming_1_2bit(umi_u, umi_v) {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
    }

    clusters
}

fn collapse_directional_neighbor_map(entries: &[(u64, u32)], total_umi_len: u8) -> u32 {
    let n = entries.len();
    if n <= 1 {
        return n as u32;
    }
    let mut index_by_umi: HashMap<u64, usize> = HashMap::with_capacity(n);
    for (idx, &(umi, _)) in entries.iter().enumerate() {
        index_by_umi.insert(umi, idx);
    }

    let mut visited = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    let mut clusters: u32 = 0;
    let umi_bases = usize::from(total_umi_len);

    for root in 0..n {
        if visited[root] {
            continue;
        }
        clusters = clusters.saturating_add(1);
        visited[root] = true;
        stack.push(root);
        while let Some(u) = stack.pop() {
            let (umi_u, count_u) = entries[u];
            let count_u64 = u64::from(count_u);
            for pos in 0..umi_bases {
                let shift = 2 * pos;
                for xor_bits in [1u64, 2u64, 3u64] {
                    let cand = umi_u ^ (xor_bits << shift);
                    if let Some(&v) = index_by_umi.get(&cand) {
                        if visited[v] {
                            continue;
                        }
                        let count_v = entries[v].1;
                        let threshold = u64::from(count_v).saturating_mul(2).saturating_sub(1);
                        if count_u64 >= threshold {
                            visited[v] = true;
                            stack.push(v);
                        }
                    }
                }
            }
        }
    }

    clusters
}

fn collapse_kmer_umis(entries: &[(u64, u32)], total_umi_len: u8, mode: UmiDedupMode) -> u32 {
    match mode {
        UmiDedupMode::Exact => u32::try_from(entries.len()).unwrap_or(u32::MAX),
        UmiDedupMode::Directional => {
            if entries.len() <= 64 {
                collapse_directional_pairwise(entries)
            } else {
                collapse_directional_neighbor_map(entries, total_umi_len)
            }
        }
    }
}

/// Result of counting a library's FASTQ files, including the resolved 3′ adapter prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CountedFastqs {
    pub counts: Vec<(u64, u32)>,
    pub stats: LibraryQcStats,
    pub resolved_adapter: Vec<u8>,
}

enum CountAccumulator {
    Direct(HashMap<u64, u32>),
    Umi(HashMap<(u64, u64), u32>),
}

/// Stream one or more plain or gzipped FASTQ files (and optional paired companion-mate files
/// when `config.needs_paired_mate()` is true), count valid 5′-anchored *k*-mers with optional
/// UMI deduplication, and return the resolved 3′ adapter prefix.
pub fn count_library_fastqs_with_options(
    paths: &[PathBuf],
    mate_paths: Option<&[PathBuf]>,
    k: u8,
    config: &FlavorConfig,
    min_count: u32,
) -> Result<CountedFastqs> {
    validate_k(k)?;
    let total_umi_len = config
        .umi_len
        .checked_add(config.umi_3p_len)
        .filter(|&tot| tot <= MAX_TOTAL_UMI_LEN)
        .ok_or_else(|| {
            NascaError::InvalidInput(format!(
                "combined UMI length umi_len ({}) + umi_3p_len ({}) exceeds maximum {}",
                config.umi_len, config.umi_3p_len, MAX_TOTAL_UMI_LEN
            ))
        })?;
    if config.layout == LibraryLayout::Single && config.umi_3p_len > 0 {
        return Err(NascaError::InvalidInput(format!(
            "umi_3p_len ({}) requires a paired-end flavor, got single-end flavor '{}'",
            config.umi_3p_len,
            config.flavor.as_str()
        )));
    }
    if paths.is_empty() {
        return Err(NascaError::InvalidInput(
            "at least one FASTQ path is required".to_string(),
        ));
    }

    let needs_mate = config.needs_paired_mate();
    let paired_mates: Option<&[PathBuf]> = match (needs_mate, mate_paths) {
        (true, Some(mp)) => {
            if mp.len() != paths.len() {
                return Err(NascaError::InvalidInput(format!(
                    "mate_paths length ({}) must match paths length ({}) for dual-mate UMI streaming",
                    mp.len(),
                    paths.len()
                )));
            }
            Some(mp)
        }
        (true, None) => {
            return Err(NascaError::InvalidInput(format!(
                "mate_paths is required for paired-end flavor '{}' with umi_3p_len={}",
                config.flavor.as_str(),
                config.umi_3p_len
            )));
        }
        (false, Some(mp)) if !mp.is_empty() => {
            return Err(NascaError::InvalidInput(format!(
                "mate_paths is only supported for paired-end flavors with umi_3p_len > 0 (got layout={}, umi_3p_len={})",
                config.layout.as_str(),
                config.umi_3p_len
            )));
        }
        (false, _) => None,
    };

    let resolved_adapter = if !config.candidate_adapters.is_empty() {
        detect_3p_adapter_with_offset(
            paths,
            &config.candidate_adapters,
            DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
            usize::from(config.umi_len),
        )?
        .unwrap_or_else(|| config.adapter_prefix.clone())
    } else {
        config.adapter_prefix.clone()
    };

    let dedup_umi_len = total_umi_len;
    let adapter_bits = encode_adapter_bits(&resolved_adapter);
    let mut acc = if dedup_umi_len == 0 {
        CountAccumulator::Direct(HashMap::new())
    } else {
        CountAccumulator::Umi(HashMap::new())
    };
    let mut hist = [0u64; 512];
    let mut overflow_lens: BTreeMap<u32, u64> = BTreeMap::new();
    let mut stats = LibraryQcStats::default();

    if let Some(mp) = paired_mates {
        for (tss_path, mate_path) in paths.iter().zip(mp.iter()) {
            stream_fastq_pair(
                tss_path,
                mate_path,
                k,
                config,
                &adapter_bits,
                &mut acc,
                &mut hist,
                &mut overflow_lens,
                &mut stats,
            )?;
        }
    } else {
        for path in paths {
            stream_fastq_file(
                path,
                k,
                config,
                &adapter_bits,
                &mut acc,
                &mut hist,
                &mut overflow_lens,
                &mut stats,
            )?;
        }
    }

    stats.median_insert_len = median_from_histogram(&hist, &overflow_lens, stats.total_reads);
    let threshold = min_count.max(1);

    let pairs: Vec<(u64, u32)> = match acc {
        CountAccumulator::Direct(counts) => {
            stats.effective_reads = stats.kept_reads;
            stats.singleton_kmers = counts.values().filter(|&&c| c == 1).count() as u64;
            let mut pairs: Vec<(u64, u32)> = counts
                .into_iter()
                .filter(|&(_, count)| count >= threshold)
                .collect();
            pairs.sort_unstable_by_key(|&(kmer, _)| kmer);
            pairs
        }
        CountAccumulator::Umi(umi_counts) => {
            let mut flat: Vec<(u64, u64, u32)> = umi_counts
                .into_iter()
                .map(|((kmer, umi), count)| (kmer, umi, count))
                .collect();
            flat.sort_unstable_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.1.cmp(&b.1))
            });

            let mut pairs: Vec<(u64, u32)> = Vec::new();
            let mut run_buf: Vec<(u64, u32)> = Vec::new();
            let mut effective_reads: u64 = 0;
            let mut singleton_kmers: u64 = 0;

            let mut i = 0usize;
            while i < flat.len() {
                let kmer = flat[i].0;
                run_buf.clear();
                while i < flat.len() && flat[i].0 == kmer {
                    run_buf.push((flat[i].1, flat[i].2));
                    i += 1;
                }
                let dedup_count = collapse_kmer_umis(&run_buf, dedup_umi_len, config.umi_dedup);
                effective_reads = effective_reads.saturating_add(u64::from(dedup_count));
                if dedup_count == 1 {
                    singleton_kmers += 1;
                }
                if dedup_count >= threshold {
                    pairs.push((kmer, dedup_count));
                }
            }

            stats.effective_reads = effective_reads;
            stats.singleton_kmers = singleton_kmers;
            pairs
        }
    };
    stats.unique_kmers = pairs.len() as u64;

    Ok(CountedFastqs {
        counts: pairs,
        stats,
        resolved_adapter,
    })
}

/// Stream one or more plain or gzipped FASTQ files and count valid 5′-anchored *k*-mers,
/// also returning the exact 3′ adapter prefix used (after optional candidate auto-detection).
pub fn count_library_fastqs_with_adapter(
    paths: &[PathBuf],
    k: u8,
    config: &FlavorConfig,
    min_count: u32,
) -> Result<CountedFastqs> {
    count_library_fastqs_with_options(paths, None, k, config, min_count)
}

/// Stream one or more plain or gzipped FASTQ files and count valid 5′-anchored *k*-mers.
///
/// Returns lexicographically sorted `(kmer, count)` pairs for `count >= min_count.max(1)`
/// along with library QC statistics.
pub fn count_library_fastqs(
    paths: &[PathBuf],
    k: u8,
    config: &FlavorConfig,
    min_count: u32,
) -> Result<(Vec<(u64, u32)>, LibraryQcStats)> {
    let out = count_library_fastqs_with_options(paths, None, k, config, min_count)?;
    Ok((out.counts, out.stats))
}

fn read_trimmed_line(reader: &mut dyn BufRead, buf: &mut Vec<u8>) -> Result<bool> {
    buf.clear();
    let n = reader.read_until(b'\n', buf)?;
    if n == 0 {
        return Ok(false);
    }
    if buf.ends_with(b"\n") {
        buf.pop();
        if buf.ends_with(b"\r") {
            buf.pop();
        }
    }
    Ok(true)
}

fn read_fastq_record(
    reader: &mut dyn BufRead,
    path: &Path,
    record_idx: &mut u64,
    header: &mut Vec<u8>,
    seq: &mut Vec<u8>,
    plus: &mut Vec<u8>,
    qual: &mut Vec<u8>,
) -> Result<bool> {
    if !read_trimmed_line(reader, header)? {
        return Ok(false);
    }
    *record_idx += 1;
    let idx = *record_idx;
    if !header.starts_with(b"@") {
        return Err(NascaError::Format(format!(
            "{}: FASTQ record {} header does not start with '@'",
            path.display(),
            idx
        )));
    }
    if !read_trimmed_line(reader, seq)? {
        return Err(NascaError::Format(format!(
            "{}: truncated FASTQ record {} (missing sequence line)",
            path.display(),
            idx
        )));
    }
    if seq.is_empty() {
        return Err(NascaError::Format(format!(
            "{}: empty sequence in FASTQ record {}",
            path.display(),
            idx
        )));
    }
    if !read_trimmed_line(reader, plus)? {
        return Err(NascaError::Format(format!(
            "{}: truncated FASTQ record {} (missing '+' line)",
            path.display(),
            idx
        )));
    }
    if !plus.starts_with(b"+") {
        return Err(NascaError::Format(format!(
            "{}: FASTQ record {} separator does not start with '+'",
            path.display(),
            idx
        )));
    }
    if !read_trimmed_line(reader, qual)? {
        return Err(NascaError::Format(format!(
            "{}: truncated FASTQ record {} (missing quality line)",
            path.display(),
            idx
        )));
    }
    if qual.len() != seq.len() {
        return Err(NascaError::Format(format!(
            "{}: FASTQ record {} sequence length ({}) != quality length ({})",
            path.display(),
            idx,
            seq.len(),
            qual.len()
        )));
    }
    Ok(true)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn process_read_record(
    tss_seq: &[u8],
    mate_seq: Option<&[u8]>,
    k: u8,
    config: &FlavorConfig,
    adapter_bits: &[u8],
    acc: &mut CountAccumulator,
    hist: &mut [u64; 512],
    overflow_lens: &mut BTreeMap<u32, u64>,
    stats: &mut LibraryQcStats,
) {
    stats.total_reads += 1;

    let umi5_len = usize::from(config.umi_len);
    let umi3_len = usize::from(config.umi_3p_len);

    if tss_seq.len() < umi5_len {
        hist[0] += 1;
        stats.too_short_reads += 1;
        return;
    }

    let umi5_slice = &tss_seq[..umi5_len];
    let post_umi5 = &tss_seq[umi5_len..];

    let insert_len = match trim_3p_adapter_bits(
        post_umi5,
        adapter_bits,
        config.min_adapter_overlap,
        config.max_adapter_mismatches,
    ) {
        Some(pos) => {
            stats.adapter_trimmed_reads += 1;
            pos.saturating_sub(umi3_len)
        }
        None => post_umi5.len(),
    };

    if insert_len < hist.len() {
        hist[insert_len] += 1;
    } else {
        let len_u32 = u32::try_from(insert_len).unwrap_or(u32::MAX);
        *overflow_lens.entry(len_u32).or_insert(0) += 1;
    }

    let trimmed = &post_umi5[..insert_len];
    if trimmed.len() < usize::from(k) || mate_seq.is_some_and(|m| m.len() < umi3_len) {
        stats.too_short_reads += 1;
        return;
    }

    let encoded_kmer = match config.orientation {
        ReadOrientation::Sense => encode_kmer(trimmed, k),
        ReadOrientation::Antisense => {
            let start = trimmed.len() - usize::from(k);
            encode_kmer(&trimmed[start..], k).map(|code| revcomp_kmer(code, k))
        }
    };

    let Some(code) = encoded_kmer.filter(|&c| !is_homopolymer(c, k)) else {
        stats.filtered_reads += 1;
        return;
    };

    match acc {
        CountAccumulator::Direct(counts) => {
            stats.kept_reads += 1;
            let entry = counts.entry(code).or_insert(0);
            *entry = entry.saturating_add(1);
        }
        CountAccumulator::Umi(umi_counts) => {
            let Some(umi5_bits) = encode_umi(umi5_slice) else {
                stats.filtered_reads += 1;
                return;
            };
            let packed_umi = if let Some(mseq) = mate_seq {
                let Some(umi3_bits) = encode_umi(&mseq[..umi3_len]) else {
                    stats.filtered_reads += 1;
                    return;
                };
                pack_umi(umi5_bits, umi3_bits, config.umi_3p_len)
            } else {
                umi5_bits
            };
            stats.kept_reads += 1;
            let entry = umi_counts.entry((code, packed_umi)).or_insert(0);
            *entry = entry.saturating_add(1);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn stream_fastq_file(
    path: &Path,
    k: u8,
    config: &FlavorConfig,
    adapter_bits: &[u8],
    acc: &mut CountAccumulator,
    hist: &mut [u64; 512],
    overflow_lens: &mut BTreeMap<u32, u64>,
    stats: &mut LibraryQcStats,
) -> Result<()> {
    let mut reader = open_auto_buf_reader(path, 64 * 1024)?;
    let mut header = Vec::with_capacity(128);
    let mut seq = Vec::with_capacity(256);
    let mut plus = Vec::with_capacity(16);
    let mut qual = Vec::with_capacity(256);
    let mut record_idx: u64 = 0;

    while read_fastq_record(
        &mut *reader,
        path,
        &mut record_idx,
        &mut header,
        &mut seq,
        &mut plus,
        &mut qual,
    )? {
        process_read_record(
            &seq,
            None,
            k,
            config,
            adapter_bits,
            acc,
            hist,
            overflow_lens,
            stats,
        );
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn stream_fastq_pair(
    tss_path: &Path,
    mate_path: &Path,
    k: u8,
    config: &FlavorConfig,
    adapter_bits: &[u8],
    acc: &mut CountAccumulator,
    hist: &mut [u64; 512],
    overflow_lens: &mut BTreeMap<u32, u64>,
    stats: &mut LibraryQcStats,
) -> Result<()> {
    let mut tss_reader = open_auto_buf_reader(tss_path, 64 * 1024)?;
    let mut mate_reader = open_auto_buf_reader(mate_path, 64 * 1024)?;
    let mut tss_header = Vec::with_capacity(128);
    let mut tss_seq = Vec::with_capacity(256);
    let mut tss_plus = Vec::with_capacity(16);
    let mut tss_qual = Vec::with_capacity(256);
    let mut mate_header = Vec::with_capacity(128);
    let mut mate_seq = Vec::with_capacity(256);
    let mut mate_plus = Vec::with_capacity(16);
    let mut mate_qual = Vec::with_capacity(256);
    let mut tss_idx: u64 = 0;
    let mut mate_idx: u64 = 0;

    loop {
        let tss_ok = read_fastq_record(
            &mut *tss_reader,
            tss_path,
            &mut tss_idx,
            &mut tss_header,
            &mut tss_seq,
            &mut tss_plus,
            &mut tss_qual,
        )?;
        let mate_ok = read_fastq_record(
            &mut *mate_reader,
            mate_path,
            &mut mate_idx,
            &mut mate_header,
            &mut mate_seq,
            &mut mate_plus,
            &mut mate_qual,
        )?;

        match (tss_ok, mate_ok) {
            (false, false) => break,
            (true, false) | (false, true) => {
                return Err(NascaError::Format(format!(
                    "paired FASTQ record count mismatch between {} (record {}) and {} (record {})",
                    tss_path.display(),
                    tss_idx,
                    mate_path.display(),
                    mate_idx
                )));
            }
            (true, true) => {
                let tss_id = fastq_read_id(&tss_header);
                let mate_id = fastq_read_id(&mate_header);
                if tss_id != mate_id {
                    return Err(NascaError::Format(format!(
                        "paired FASTQ read ID mismatch at record {} between {} ('{}') and {} ('{}')",
                        tss_idx,
                        tss_path.display(),
                        String::from_utf8_lossy(tss_id),
                        mate_path.display(),
                        String::from_utf8_lossy(mate_id),
                    )));
                }
                process_read_record(
                    &tss_seq,
                    Some(&mate_seq),
                    k,
                    config,
                    adapter_bits,
                    acc,
                    hist,
                    overflow_lens,
                    stats,
                );
            }
        }
    }

    Ok(())
}

fn nth_insert_len(hist: &[u64; 512], overflow_lens: &BTreeMap<u32, u64>, target_idx: u64) -> u32 {
    let mut cum = 0u64;
    for (len, &count) in hist.iter().enumerate() {
        if count == 0 {
            continue;
        }
        cum += count;
        if cum > target_idx {
            return len as u32;
        }
    }
    for (&len, &count) in overflow_lens {
        if count == 0 {
            continue;
        }
        cum += count;
        if cum > target_idx {
            return len;
        }
    }
    0
}

fn median_from_histogram(hist: &[u64; 512], overflow_lens: &BTreeMap<u32, u64>, total: u64) -> u32 {
    if total == 0 {
        return 0;
    }
    let lo_idx = (total - 1) / 2;
    let hi_idx = total / 2;
    let lo = nth_insert_len(hist, overflow_lens, lo_idx) as u64;
    let hi = nth_insert_len(hist, overflow_lens, hi_idx) as u64;
    ((lo + hi) / 2) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kmer::decode_kmer;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn write_plain_fastq(records: &[(&str, &str, &str)]) -> NamedTempFile {
        let mut f = NamedTempFile::new().unwrap();
        for (h, s, q) in records {
            writeln!(f, "{h}\n{s}\n+\n{q}").unwrap();
        }
        f.flush().unwrap();
        f
    }

    fn write_gz_fastq(records: &[(&str, &str, &str)]) -> NamedTempFile {
        let f = NamedTempFile::new().unwrap();
        let mut enc = GzEncoder::new(f, Compression::default());
        for (h, s, q) in records {
            writeln!(enc, "{h}\n{s}\n+\n{q}").unwrap();
        }
        enc.finish().unwrap()
    }

    #[test]
    fn assay_flavor_roundtrip_and_config_defaults() {
        assert_eq!(
            "csrna_se".parse::<AssayFlavor>().unwrap(),
            AssayFlavor::CsrnaSe
        );
        assert_eq!(
            "csrna_input_se".parse::<AssayFlavor>().unwrap(),
            AssayFlavor::CsrnaInputSe
        );
        assert_eq!(AssayFlavor::CsrnaSe.as_str(), "csrna_se");
        assert_eq!(AssayFlavor::CsrnaInputSe.as_str(), "csrna_input_se");
        assert!(matches!(
            "unknown_flavor".parse::<AssayFlavor>(),
            Err(NascaError::InvalidFlavor(_))
        ));

        let cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaSe);
        assert_eq!(cfg.adapter_prefix, DEFAULT_CSRNA_ADAPTER);
        assert_eq!(cfg.umi_len, 0);
        assert_eq!(cfg.min_adapter_overlap, 8);
        assert_eq!(cfg.max_adapter_mismatches, 1);
    }

    #[test]
    fn trim_internal_adapter_exact_and_one_mismatch() {
        let insert = b"ACGTACGTACGTACGTACGT"; // 20 bp
        let mut exact = insert.to_vec();
        exact.extend_from_slice(DEFAULT_CSRNA_ADAPTER);
        assert_eq!(
            trim_3p_adapter(&exact, DEFAULT_CSRNA_ADAPTER, 8, 1),
            Some(20)
        );

        // Real GSE199431-style read with N in adapter (`AGATCGGAANAG...`)
        let mut one_mismatch = insert.to_vec();
        one_mismatch.extend_from_slice(b"AGATCGGAANAGCACACGTCT");
        assert_eq!(
            trim_3p_adapter(&one_mismatch, DEFAULT_CSRNA_ADAPTER, 8, 1),
            Some(20)
        );

        // 2 mismatches should NOT match when max_mismatches = 1
        let mut two_mismatches = insert.to_vec();
        two_mismatches.extend_from_slice(b"AGATCGGAANNACACACGTCT");
        assert_eq!(
            trim_3p_adapter(&two_mismatches, DEFAULT_CSRNA_ADAPTER, 8, 1),
            None
        );

        // 8-bp internal prefix match at end of read
        let mut prefix8 = insert.to_vec();
        prefix8.extend_from_slice(b"AGATCGGA");
        assert_eq!(
            trim_3p_adapter(&prefix8, DEFAULT_CSRNA_ADAPTER, 8, 1),
            Some(20)
        );

        // Empty adapter or sequence returns None
        assert_eq!(trim_3p_adapter(insert, b"", 8, 1), None);
        assert_eq!(trim_3p_adapter(b"", DEFAULT_CSRNA_ADAPTER, 8, 1), None);
    }

    #[test]
    fn trim_trailing_overhang_requires_exact_match_and_ignores_internal_short() {
        // "A"*40 + "AGATC" (5-bp exact trailing overhang) -> trimmed at 40
        let mut exact_overhang = vec![b'A'; 40];
        exact_overhang.extend_from_slice(b"AGATC");
        assert_eq!(
            trim_3p_adapter(&exact_overhang, DEFAULT_CSRNA_ADAPTER, 8, 1),
            Some(40)
        );

        // "A"*40 + "AGAT" (4-bp exact trailing overhang) -> trimmed at 40
        let mut exact_overhang_4 = vec![b'A'; 40];
        exact_overhang_4.extend_from_slice(b"AGAT");
        assert_eq!(
            trim_3p_adapter(&exact_overhang_4, DEFAULT_CSRNA_ADAPTER, 8, 1),
            Some(40)
        );

        // "A"*40 + "AGA" (3-bp < 4) -> NOT trimmed
        let mut short_overhang_3 = vec![b'A'; 40];
        short_overhang_3.extend_from_slice(b"AGA");
        assert_eq!(
            trim_3p_adapter(&short_overhang_3, DEFAULT_CSRNA_ADAPTER, 8, 1),
            None
        );

        // "A"*40 + "AGATG" (5-bp trailing overhang with 1 mismatch) -> NOT trimmed
        let mut mismatch_overhang = vec![b'A'; 40];
        mismatch_overhang.extend_from_slice(b"AGATG");
        assert_eq!(
            trim_3p_adapter(&mismatch_overhang, DEFAULT_CSRNA_ADAPTER, 8, 1),
            None
        );

        // Internal 5-mer "AGATC" in middle of biological sequence -> NOT trimmed
        let internal_short = b"CCCCCCCCCCAGATCGGGGGGGGGGCCCCCCCCCC";
        assert_eq!(
            trim_3p_adapter(internal_short, DEFAULT_CSRNA_ADAPTER, 8, 1),
            None
        );
    }

    #[test]
    fn count_multi_fastq_gz_streaming_and_qc_stats() {
        let kmer1 = "ACGTACGTACGTACGTACGT"; // 20 bp
        let kmer2 = "TGCATGCATGCATGCATGCA"; // 20 bp
        let kmer3 = "CCAATTGGCCAATTGGCCAA"; // 20 bp

        // File 1 (.fastq.gz):
        // - r1: kmer1 + 1-mismatch adapter (trimmed to 20, kept)
        // - r2: kmer1 + 5bp trailing overhang (trimmed to 20, kept)
        // - r3: 15bp + adapter (trimmed to 15 < 20 -> too_short)
        // - r4: N in first 20bp, len 25 (filtered)
        let f1 = write_gz_fastq(&[
            (
                "@r1",
                "ACGTACGTACGTACGTACGTAGATCGGAANAGCACAC",
                "IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII",
            ),
            (
                "@r2",
                "ACGTACGTACGTACGTACGTAGATC",
                "IIIIIIIIIIIIIIIIIIIIIIIII",
            ),
            (
                "@r3",
                "ACGTACGTACGTACGAGATCGGAAGAGC",
                "IIIIIIIIIIIIIIIIIIIIIIIIIIII",
            ),
            (
                "@r4",
                "ACGTACGTACNTACGTACGTACCCC",
                "IIIIIIIIIIIIIIIIIIIIIIIII",
            ),
        ]);

        // File 2 (.fastq.gz):
        // - r5: kmer2 + extra 10bp (len 30, kept)
        // - r6: kmer2 + extra 5bp (len 25, kept)
        // - r7: kmer3 + extra 2bp (len 22, kept, singleton)
        // - r8: homopolymer A*24 (len 24, filtered)
        let f2 = write_gz_fastq(&[
            (
                "@r5",
                "TGCATGCATGCATGCATGCACCCCCGGGGG",
                "IIIIIIIIIIIIIIIIIIIIIIIIIIIIII",
            ),
            (
                "@r6",
                "TGCATGCATGCATGCATGCAACCCC",
                "IIIIIIIIIIIIIIIIIIIIIIIII",
            ),
            ("@r7", "CCAATTGGCCAATTGGCCAAAT", "IIIIIIIIIIIIIIIIIIIIII"),
            (
                "@r8",
                "AAAAAAAAAAAAAAAAAAAAAAAA",
                "IIIIIIIIIIIIIIIIIIIIIIII",
            ),
        ]);

        let paths = vec![f1.path().to_path_buf(), f2.path().to_path_buf()];
        let cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaSe);

        // With min_count = 1: all 3 unique k-mers returned in lexicographical order
        let (counts_all, stats_all) = count_library_fastqs(&paths, 20, &cfg, 1).unwrap();
        let code1 = encode_kmer(kmer1.as_bytes(), 20).unwrap();
        let code2 = encode_kmer(kmer2.as_bytes(), 20).unwrap();
        let code3 = encode_kmer(kmer3.as_bytes(), 20).unwrap();

        let mut expected = vec![(code1, 2), (code2, 2), (code3, 1)];
        expected.sort_by_key(|&(k, _)| k);
        assert_eq!(counts_all, expected);
        assert_eq!(decode_kmer(counts_all[0].0, 20), kmer1.as_bytes());

        // Insert lengths after trimming across all 8 reads:
        // [15, 20, 20, 22, 24, 25, 25, 30] -> middle two are 22 and 24 -> median = 23
        assert_eq!(stats_all.total_reads, 8);
        assert_eq!(stats_all.kept_reads, 5);
        assert_eq!(stats_all.effective_reads, 5);
        assert_eq!(stats_all.adapter_trimmed_reads, 3);
        assert_eq!(stats_all.too_short_reads, 1);
        assert_eq!(stats_all.filtered_reads, 2);
        assert_eq!(stats_all.unique_kmers, 3);
        assert_eq!(stats_all.singleton_kmers, 1);
        assert_eq!(stats_all.median_insert_len, 23);

        // min_count = 0 is treated as 1
        let (counts_zero, stats_zero) = count_library_fastqs(&paths, 20, &cfg, 0).unwrap();
        assert_eq!(counts_zero, counts_all);
        assert_eq!(stats_zero, stats_all);

        // With min_count = 2: singleton kmer3 filtered from returned vec,
        // unique_kmers reflects returned k-mers (2), singleton_kmers still reports 1 pre-filter.
        let (counts_min2, stats_min2) = count_library_fastqs(&paths, 20, &cfg, 2).unwrap();
        let mut expected_min2 = vec![(code1, 2), (code2, 2)];
        expected_min2.sort_by_key(|&(k, _)| k);
        assert_eq!(counts_min2, expected_min2);
        assert_eq!(stats_min2.unique_kmers, 2);
        assert_eq!(stats_min2.singleton_kmers, 1);
    }

    #[test]
    fn plain_empty_multi_gz_and_long_read_median() {
        let cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaInputSe);

        // Empty 0-byte file yields 0 reads and median_insert_len = 0
        let empty = NamedTempFile::new().unwrap();
        let (counts, stats) =
            count_library_fastqs(&[empty.path().to_path_buf()], 20, &cfg, 1).unwrap();
        assert!(counts.is_empty());
        assert_eq!(stats, LibraryQcStats::default());

        // Plain FASTQ + long reads (>= 512 bp) + CRLF line endings
        let long_seq = "ACGT".repeat(150); // 600 bp
        let long_qual = "I".repeat(600);
        let mut plain = NamedTempFile::new().unwrap();
        write!(
            plain,
            "@r1\r\n{}\r\n+\r\n{}\r\n@r2\r\nACGTACGTACGTACGTACGT\r\n+\r\nIIIIIIIIIIIIIIIIIIII\r\n@r3\r\n{}\r\n+\r\n{}\r\n",
            long_seq, long_qual, long_seq, long_qual
        )
        .unwrap();
        plain.flush().unwrap();

        let (counts, stats) =
            count_library_fastqs(&[plain.path().to_path_buf()], 20, &cfg, 1).unwrap();
        assert_eq!(stats.total_reads, 3);
        assert_eq!(stats.kept_reads, 3);
        // Sorted insert lengths: [20, 600, 600] -> median = 600
        assert_eq!(stats.median_insert_len, 600);
        assert_eq!(counts.len(), 1);
        assert_eq!(counts[0].1, 3);

        // Concatenated multi-member gzip stream
        let multi_gz = NamedTempFile::new().unwrap();
        {
            let mut enc1 = GzEncoder::new(multi_gz.reopen().unwrap(), Compression::default());
            writeln!(enc1, "@a\nACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIII").unwrap();
            enc1.finish().unwrap();

            let mut file = multi_gz.reopen().unwrap();
            std::io::Seek::seek(&mut file, std::io::SeekFrom::End(0)).unwrap();
            let mut enc2 = GzEncoder::new(file, Compression::default());
            writeln!(enc2, "@b\nACGTACGTACGTACGTACGT\n+\nIIIIIIIIIIIIIIIIIIII").unwrap();
            enc2.finish().unwrap();
        }
        let (mgz_counts, mgz_stats) =
            count_library_fastqs(&[multi_gz.path().to_path_buf()], 20, &cfg, 1).unwrap();
        assert_eq!(mgz_stats.total_reads, 2);
        assert_eq!(
            mgz_counts,
            vec![(encode_kmer(b"ACGTACGTACGTACGTACGT", 20).unwrap(), 2)]
        );
    }

    #[test]
    fn rejects_total_umi_len_gt_32() {
        let f = write_plain_fastq(&[("@r1", "ACGTACGTACGTACGTACGT", "IIIIIIIIIIIIIIIIIIII")]);
        let cfg_5p = FlavorConfig::from_flavor(AssayFlavor::ProcapSe).with_umi(
            33,
            0,
            UmiDedupMode::Directional,
        );
        assert!(matches!(
            count_library_fastqs(&[f.path().to_path_buf()], 20, &cfg_5p, 1),
            Err(NascaError::InvalidInput(_))
        ));

        let cfg_sum = FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(
            20,
            13,
            UmiDedupMode::Exact,
        );
        assert!(matches!(
            count_library_fastqs_with_options(
                &[f.path().to_path_buf()],
                Some(&[f.path().to_path_buf()]),
                20,
                &cfg_sum,
                1,
            ),
            Err(NascaError::InvalidInput(_))
        ));
    }

    #[test]
    fn rejects_empty_paths_invalid_k_and_malformed_fastqs() {
        let cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaSe);

        // Empty paths slice
        assert!(matches!(
            count_library_fastqs(&[], 20, &cfg, 1),
            Err(NascaError::InvalidInput(_))
        ));

        // Invalid k
        let valid = write_plain_fastq(&[("@r1", "ACGTACGTACGTACGTACGT", "IIIIIIIIIIIIIIIIIIII")]);
        assert!(matches!(
            count_library_fastqs(&[valid.path().to_path_buf()], 15, &cfg, 1),
            Err(NascaError::InvalidK(_))
        ));

        // Header not starting with '@'
        let bad_header =
            write_plain_fastq(&[("r1", "ACGTACGTACGTACGTACGT", "IIIIIIIIIIIIIIIIIIII")]);
        assert!(matches!(
            count_library_fastqs(&[bad_header.path().to_path_buf()], 20, &cfg, 1),
            Err(NascaError::Format(_))
        ));

        // Missing '+' separator
        let mut bad_plus = NamedTempFile::new().unwrap();
        writeln!(
            bad_plus,
            "@r1\nACGTACGTACGTACGTACGT\n-\nIIIIIIIIIIIIIIIIIIII"
        )
        .unwrap();
        bad_plus.flush().unwrap();
        assert!(matches!(
            count_library_fastqs(&[bad_plus.path().to_path_buf()], 20, &cfg, 1),
            Err(NascaError::Format(_))
        ));

        // Truncated record (missing quality line)
        let mut truncated = NamedTempFile::new().unwrap();
        writeln!(truncated, "@r1\nACGTACGTACGTACGTACGT\n+").unwrap();
        truncated.flush().unwrap();
        assert!(matches!(
            count_library_fastqs(&[truncated.path().to_path_buf()], 20, &cfg, 1),
            Err(NascaError::Format(_))
        ));

        // Sequence / quality length mismatch
        let mismatch = write_plain_fastq(&[("@r1", "ACGTACGTACGTACGTACGT", "IIIIIIIIII")]);
        assert!(matches!(
            count_library_fastqs(&[mismatch.path().to_path_buf()], 20, &cfg, 1),
            Err(NascaError::Format(_))
        ));

        // Empty sequence record
        let empty_seq = write_plain_fastq(&[("@r1", "", "")]);
        assert!(matches!(
            count_library_fastqs(&[empty_seq.path().to_path_buf()], 20, &cfg, 1),
            Err(NascaError::Format(_))
        ));
    }

    #[test]
    fn trim_short_custom_adapter_and_lowercase_inputs() {
        let insert = b"AACCAATTAACCAATTAACC"; // 20 bp (no 'G', so cannot contain "GTACG")

        // Custom adapter shorter than default min_overlap (len 5 < 8):
        // internal exact occurrence must be trimmed.
        let mut with_internal = insert.to_vec();
        with_internal.extend_from_slice(b"GTACGTTTTT");
        assert_eq!(trim_3p_adapter(&with_internal, b"GTACG", 8, 1), Some(20));

        // 1 mismatch inside short custom adapter (< min_overlap) must NOT trim.
        let mut with_mismatch = insert.to_vec();
        with_mismatch.extend_from_slice(b"GTACCTTTTT");
        assert_eq!(trim_3p_adapter(&with_mismatch, b"GTACG", 8, 1), None);

        // Exact 4-bp trailing overhang of 5-bp adapter trims; 3-bp does not.
        let mut overhang4 = insert.to_vec();
        overhang4.extend_from_slice(b"GTAC");
        assert_eq!(trim_3p_adapter(&overhang4, b"GTACG", 8, 1), Some(20));
        let mut overhang3 = insert.to_vec();
        overhang3.extend_from_slice(b"GTA");
        assert_eq!(trim_3p_adapter(&overhang3, b"GTACG", 8, 1), None);

        // Lowercase adapter + lowercase sequence work identically, and 'N' never matches 'N'.
        let lower_seq = b"aaccaattaaccaattaaccgtacgttttt";
        assert_eq!(trim_3p_adapter(lower_seq, b"gtacg", 8, 1), Some(20));
        let n_seq = b"AACCAATTAACCAATTAACCNNNNN";
        assert_eq!(trim_3p_adapter(n_seq, b"NNNNN", 8, 1), None);

        // End-to-end count_library_fastqs with short lowercase custom adapter.
        let fq = write_plain_fastq(&[
            (
                "@r1",
                "aaccaattaaccaattaaccgtacgttttt",
                "IIIIIIIIIIIIIIIIIIIIIIIIIIIIII",
            ),
            (
                "@r2",
                "aaccaattaaccaatgtacgttttt",
                "IIIIIIIIIIIIIIIIIIIIIIIII",
            ), // trimmed to 15 < 20 -> too_short
        ]);
        let cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaSe).with_adapter(*b"gtacg");
        let (counts, stats) =
            count_library_fastqs(&[fq.path().to_path_buf()], 20, &cfg, 1).unwrap();
        assert_eq!(stats.total_reads, 2);
        assert_eq!(stats.adapter_trimmed_reads, 2);
        assert_eq!(stats.kept_reads, 1);
        assert_eq!(stats.too_short_reads, 1);
        assert_eq!(
            counts,
            vec![(encode_kmer(b"AACCAATTAACCAATTAACC", 20).unwrap(), 1)]
        );
    }

    #[test]
    fn corrupted_fastq_gz_returns_io_error() {
        let mut bad_gz = NamedTempFile::new().unwrap();
        // Gzip magic bytes followed by corrupted deflate payload.
        bad_gz
            .write_all(&[0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF])
            .unwrap();
        bad_gz.flush().unwrap();

        let cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaSe);
        let err = count_library_fastqs(&[bad_gz.path().to_path_buf()], 20, &cfg, 1).unwrap_err();
        assert!(matches!(err, NascaError::Io(_)), "expected Io, got {err:?}");
    }

    #[test]
    fn median_from_histogram_straddling_512_boundary() {
        // Direct boundary checks around hist.len() == 512.
        let mut hist = [0u64; 512];
        let mut overflow = BTreeMap::new();
        hist[511] = 1;
        overflow.insert(512, 1);
        // [511, 512] -> (511 + 512) / 2 = 511
        assert_eq!(median_from_histogram(&hist, &overflow, 2), 511);

        let mut hist2 = [0u64; 512];
        let mut overflow2 = BTreeMap::new();
        hist2[510] = 1;
        overflow2.insert(514, 1);
        // [510, 514] -> (510 + 514) / 2 = 512
        assert_eq!(median_from_histogram(&hist2, &overflow2, 2), 512);

        // Odd count landing right on 512 in overflow.
        let mut hist3 = [0u64; 512];
        let mut overflow3 = BTreeMap::new();
        hist3[511] = 1;
        overflow3.insert(512, 1);
        overflow3.insert(600, 1);
        assert_eq!(median_from_histogram(&hist3, &overflow3, 3), 512);

        // End-to-end FASTQ check straddling 511 and 515 bp -> median 513.
        let seq_511 = format!("ACGTACGTACGTACGTACGT{}", "C".repeat(511 - 20));
        let seq_515 = format!("ACGTACGTACGTACGTACGT{}", "G".repeat(515 - 20));
        let fq = write_plain_fastq(&[
            ("@r511", &seq_511, &"I".repeat(511)),
            ("@r515", &seq_515, &"I".repeat(515)),
        ]);
        let cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaSe);
        let (_, stats) = count_library_fastqs(&[fq.path().to_path_buf()], 20, &cfg, 1).unwrap();
        assert_eq!(stats.median_insert_len, 513);
    }

    #[test]
    fn paired_end_flavors_and_mate_orientation_config() {
        assert_eq!(
            "csrna_pe_r1".parse::<AssayFlavor>().unwrap(),
            AssayFlavor::CsrnaPeR1
        );
        assert_eq!(
            "csrna_input_pe_r1".parse::<AssayFlavor>().unwrap(),
            AssayFlavor::CsrnaInputPeR1
        );
        assert_eq!(AssayFlavor::CsrnaPeR1.as_str(), "csrna_pe_r1");
        assert_eq!(AssayFlavor::CsrnaInputPeR1.as_str(), "csrna_input_pe_r1");

        let se_cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaSe);
        assert_eq!(se_cfg.layout, LibraryLayout::Single);
        assert_eq!(se_cfg.layout.as_str(), "SINGLE");
        assert_eq!(se_cfg.tss_mate, ReadMate::R1);
        assert_eq!(se_cfg.tss_mate.as_str(), "R1");
        assert_eq!(se_cfg.orientation, ReadOrientation::Sense);
        assert_eq!(se_cfg.orientation.as_str(), "sense");

        let pe_cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaPeR1);
        assert_eq!(pe_cfg.layout, LibraryLayout::Paired);
        assert_eq!(pe_cfg.layout.as_str(), "PAIRED");
        assert_eq!(pe_cfg.tss_mate, ReadMate::R1);
        assert_eq!(pe_cfg.orientation, ReadOrientation::Sense);
        assert_eq!(pe_cfg.adapter_prefix, DEFAULT_CSRNA_ADAPTER);

        let pe_inp_cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaInputPeR1);
        assert_eq!(pe_inp_cfg.layout, LibraryLayout::Paired);
        assert_eq!(pe_inp_cfg.tss_mate, ReadMate::R1);
        assert_eq!(pe_inp_cfg.orientation, ReadOrientation::Sense);

        assert_eq!(ReadMate::R2.as_str(), "R2");
        assert_eq!(ReadOrientation::Antisense.as_str(), "antisense");
    }

    #[test]
    fn csrna_pe_r1_matches_se_and_antisense_orientation_revcomps_trimmed_end() {
        let sense_tss = b"ACGTACGTACGTACGTACGA"; // 20 bp
        let sense_read = format!(
            "{}GGCCA{}",
            std::str::from_utf8(sense_tss).unwrap(),
            std::str::from_utf8(DEFAULT_CSRNA_ADAPTER).unwrap()
        );
        let fq_sense = write_plain_fastq(&[("@r1", &sense_read, &"I".repeat(sense_read.len()))]);

        let se_cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaSe);
        let pe_cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaPeR1);
        let (se_counts, se_stats) =
            count_library_fastqs(&[fq_sense.path().to_path_buf()], 20, &se_cfg, 1).unwrap();
        let (pe_counts, pe_stats) =
            count_library_fastqs(&[fq_sense.path().to_path_buf()], 20, &pe_cfg, 1).unwrap();
        assert_eq!(pe_counts, se_counts);
        assert_eq!(pe_stats, se_stats);

        // Antisense read: reverse complement of (sense_tss + "GGCCA") followed by 3' adapter.
        let mut insert_sense = sense_tss.to_vec();
        insert_sense.extend_from_slice(b"GGCCA");
        let insert_antisense = crate::kmer::revcomp_seq(&insert_sense);
        let antisense_read = format!(
            "{}{}",
            std::str::from_utf8(&insert_antisense).unwrap(),
            std::str::from_utf8(DEFAULT_CSRNA_ADAPTER).unwrap()
        );
        let fq_anti =
            write_plain_fastq(&[("@r1", &antisense_read, &"I".repeat(antisense_read.len()))]);
        let mut anti_cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaPeR1);
        anti_cfg.orientation = ReadOrientation::Antisense;
        let (anti_counts, anti_stats) =
            count_library_fastqs(&[fq_anti.path().to_path_buf()], 20, &anti_cfg, 1).unwrap();
        assert_eq!(anti_stats.kept_reads, 1);
        assert_eq!(anti_counts, vec![(encode_kmer(sense_tss, 20).unwrap(), 1)]);
    }

    #[test]
    fn grocap_flavors_parse_and_defaults() {
        let cases = [
            (
                "grocap_se",
                AssayFlavor::GrocapSe,
                LibraryLayout::Single,
                ReadMate::R1,
            ),
            (
                "grocap_tap_minus_se",
                AssayFlavor::GrocapTapMinusSe,
                LibraryLayout::Single,
                ReadMate::R1,
            ),
            (
                "grocap_pe_r1",
                AssayFlavor::GrocapPeR1,
                LibraryLayout::Paired,
                ReadMate::R1,
            ),
            (
                "grocap_tap_minus_pe_r1",
                AssayFlavor::GrocapTapMinusPeR1,
                LibraryLayout::Paired,
                ReadMate::R1,
            ),
            (
                "grocap_pe_r2",
                AssayFlavor::GrocapPeR2,
                LibraryLayout::Paired,
                ReadMate::R2,
            ),
            (
                "grocap_tap_minus_pe_r2",
                AssayFlavor::GrocapTapMinusPeR2,
                LibraryLayout::Paired,
                ReadMate::R2,
            ),
        ];

        for (name, expected_variant, expected_layout, expected_mate) in cases {
            assert_eq!(name.parse::<AssayFlavor>().unwrap(), expected_variant);
            assert_eq!(expected_variant.as_str(), name);
            let cfg = FlavorConfig::from_flavor(expected_variant);
            assert_eq!(cfg.layout, expected_layout);
            assert_eq!(cfg.tss_mate, expected_mate);
            assert_eq!(cfg.orientation, ReadOrientation::Sense);
            assert_eq!(cfg.adapter_prefix, DEFAULT_GROCAP_ADAPTER);
            assert_eq!(cfg.umi_len, 0);
            assert_eq!(
                cfg.candidate_adapters,
                vec![
                    DEFAULT_GROCAP_ADAPTER.to_vec(),
                    DEFAULT_CSRNA_ADAPTER.to_vec(),
                    ILLUMINA_SMALL_RNA_V15_ADAPTER.to_vec(),
                ]
            );
        }

        // csRNA flavors keep fixed TruSeq adapter with no auto-detection candidates.
        assert!(FlavorConfig::from_flavor(AssayFlavor::CsrnaSe)
            .candidate_adapters
            .is_empty());
        assert!(FlavorConfig::from_flavor(AssayFlavor::CsrnaPeR1)
            .candidate_adapters
            .is_empty());
    }

    #[test]
    fn grocap_adapter_autodetect_ra3_truseq_v15_and_fallbacks() {
        let kmer = "ACGTACGTACGTACGTACGT"; // 20 bp
        let short_insert = "ACGTACGTACGTACG"; // 15 bp (< 20 -> must become too_short once trimmed)
        let ra3 = std::str::from_utf8(DEFAULT_GROCAP_ADAPTER).unwrap();
        let truseq = std::str::from_utf8(DEFAULT_CSRNA_ADAPTER).unwrap();
        let v15 = std::str::from_utf8(ILLUMINA_SMALL_RNA_V15_ADAPTER).unwrap();

        let cfg = FlavorConfig::from_flavor(AssayFlavor::GrocapSe);

        // 1. TruSeq Small RNA RA3 (classic GRO-cap, gzipped)
        let fq_ra3 = write_gz_fastq(&[
            ("@r1", &format!("{kmer}{ra3}"), &"I".repeat(20 + ra3.len())),
            (
                "@r2",
                &format!("{short_insert}{ra3}"),
                &"I".repeat(15 + ra3.len()),
            ),
        ]);
        let out =
            count_library_fastqs_with_adapter(&[fq_ra3.path().to_path_buf()], 20, &cfg, 1).unwrap();
        assert_eq!(out.resolved_adapter, DEFAULT_GROCAP_ADAPTER);
        assert_eq!(out.stats.kept_reads, 1);
        assert_eq!(out.stats.too_short_reads, 1);
        assert_eq!(out.stats.adapter_trimmed_reads, 2);
        assert_eq!(
            out.counts,
            vec![(encode_kmer(kmer.as_bytes(), 20).unwrap(), 1)]
        );

        // 2. Illumina TruSeq (5'-GRO-seq / NEBNext GRO-cap) auto-detected without --adapter
        let fq_truseq = write_plain_fastq(&[
            (
                "@t1",
                &format!("{kmer}AGATCGGAANAGCACACGTCT"), // 1-mismatch TruSeq
                &"I".repeat(20 + truseq.len()),
            ),
            (
                "@t2",
                &format!("{short_insert}{truseq}"),
                &"I".repeat(15 + truseq.len()),
            ),
            ("@t3", &format!("{kmer}CCAATTGGCC"), &"I".repeat(30)),
        ]);
        let out_ts =
            count_library_fastqs_with_adapter(&[fq_truseq.path().to_path_buf()], 20, &cfg, 1)
                .unwrap();
        assert_eq!(out_ts.resolved_adapter, DEFAULT_CSRNA_ADAPTER);
        assert_eq!(out_ts.stats.kept_reads, 2);
        assert_eq!(out_ts.stats.too_short_reads, 1);
        assert_eq!(out_ts.stats.adapter_trimmed_reads, 2);
        assert_eq!(
            out_ts.counts,
            vec![(encode_kmer(kmer.as_bytes(), 20).unwrap(), 2)]
        );

        // 3. Legacy Small RNA v1.5 auto-detected
        let fq_v15 = write_plain_fastq(&[
            ("@v1", &format!("{kmer}{v15}"), &"I".repeat(20 + v15.len())),
            (
                "@v2",
                &format!("{short_insert}{v15}"),
                &"I".repeat(15 + v15.len()),
            ),
        ]);
        let out_v15 =
            count_library_fastqs_with_adapter(&[fq_v15.path().to_path_buf()], 20, &cfg, 1).unwrap();
        assert_eq!(out_v15.resolved_adapter, ILLUMINA_SMALL_RNA_V15_ADAPTER);
        assert_eq!(out_v15.stats.kept_reads, 1);
        assert_eq!(out_v15.stats.too_short_reads, 1);
        assert_eq!(
            out_v15.counts,
            vec![(encode_kmer(kmer.as_bytes(), 20).unwrap(), 1)]
        );

        // 4. No adapter read-through -> falls back to RA3 default
        let fq_none = write_plain_fastq(&[(
            "@n1",
            "ACGTACGTACGTACGTACGTCCAATTGGCCAATTGG",
            "IIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIIII",
        )]);
        let out_none =
            count_library_fastqs_with_adapter(&[fq_none.path().to_path_buf()], 20, &cfg, 1)
                .unwrap();
        assert_eq!(out_none.resolved_adapter, DEFAULT_GROCAP_ADAPTER);
        assert_eq!(out_none.stats.adapter_trimmed_reads, 0);
        assert_eq!(out_none.stats.kept_reads, 1);

        // 5. Empty file -> falls back to RA3 default
        let fq_empty = NamedTempFile::new().unwrap();
        let out_e =
            count_library_fastqs_with_adapter(&[fq_empty.path().to_path_buf()], 20, &cfg, 1)
                .unwrap();
        assert!(out_e.counts.is_empty());
        assert_eq!(out_e.stats.total_reads, 0);
        assert_eq!(out_e.resolved_adapter, DEFAULT_GROCAP_ADAPTER);

        // 6. Tied adapters (1 RA3, 1 TruSeq) lack 2x separation -> falls back to RA3 default
        let fq_tied = write_plain_fastq(&[
            ("@a1", &format!("{kmer}{ra3}"), &"I".repeat(20 + ra3.len())),
            (
                "@a2",
                &format!("{kmer}{truseq}"),
                &"I".repeat(20 + truseq.len()),
            ),
        ]);
        let detected_tied = detect_3p_adapter(
            &[fq_tied.path().to_path_buf()],
            &cfg.candidate_adapters,
            DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
        )
        .unwrap();
        assert_eq!(detected_tied, None);

        // 7. Explicit override via `with_adapter` disables auto-detection (including empty adapter)
        let explicit_cfg =
            FlavorConfig::from_flavor(AssayFlavor::GrocapSe).with_adapter(*b"CUSTOMADAPTER");
        assert!(explicit_cfg.candidate_adapters.is_empty());
        let out_exp = count_library_fastqs_with_adapter(
            &[fq_truseq.path().to_path_buf()],
            20,
            &explicit_cfg,
            1,
        )
        .unwrap();
        assert_eq!(out_exp.resolved_adapter, b"CUSTOMADAPTER");
        assert_eq!(out_exp.stats.adapter_trimmed_reads, 0);

        let disabled_cfg = FlavorConfig::from_flavor(AssayFlavor::GrocapSe).with_adapter([]);
        assert!(disabled_cfg.candidate_adapters.is_empty());
        let out_dis = count_library_fastqs_with_adapter(
            &[fq_truseq.path().to_path_buf()],
            20,
            &disabled_cfg,
            1,
        )
        .unwrap();
        assert!(out_dis.resolved_adapter.is_empty());
        assert_eq!(out_dis.stats.adapter_trimmed_reads, 0);

        // 8. csRNA-seq does NOT auto-switch when fed RA3 reads
        let csrna_cfg = FlavorConfig::from_flavor(AssayFlavor::CsrnaSe);
        let out_cs =
            count_library_fastqs_with_adapter(&[fq_ra3.path().to_path_buf()], 20, &csrna_cfg, 1)
                .unwrap();
        assert_eq!(out_cs.resolved_adapter, DEFAULT_CSRNA_ADAPTER);
        assert_eq!(out_cs.stats.adapter_trimmed_reads, 0);
    }

    #[test]
    fn detect_3p_adapter_small_sample_rejects_single_spurious_hit() {
        let kmer = "ACGTACGTACGTACGTACGT";
        let bg_seq = "ACGTACGTACGTACGTACGTCCAATTGGCCAATTGG";
        let truseq = std::str::from_utf8(DEFAULT_CSRNA_ADAPTER).unwrap();
        let cfg = FlavorConfig::from_flavor(AssayFlavor::GrocapSe);

        // 1 spurious TruSeq hit out of 30 reads must fall back to None (requires >= 2 hits).
        let mut owned_reads: Vec<(String, String, String)> = Vec::with_capacity(30);
        owned_reads.push((
            "@spurious".to_string(),
            format!("{kmer}{truseq}"),
            "I".repeat(20 + truseq.len()),
        ));
        for i in 1..30 {
            owned_reads.push((
                format!("@bg{i}"),
                bg_seq.to_string(),
                "I".repeat(bg_seq.len()),
            ));
        }
        let read_refs: Vec<(&str, &str, &str)> = owned_reads
            .iter()
            .map(|(h, s, q)| (h.as_str(), s.as_str(), q.as_str()))
            .collect();
        let fq_one_hit = write_plain_fastq(&read_refs);
        let detected = detect_3p_adapter(
            &[fq_one_hit.path().to_path_buf()],
            &cfg.candidate_adapters,
            DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
        )
        .unwrap();
        assert_eq!(detected, None);

        // 2 supporting hits out of 30 reads are accepted.
        owned_reads[1] = (
            "@hit2".to_string(),
            format!("{kmer}{truseq}"),
            "I".repeat(20 + truseq.len()),
        );
        let read_refs2: Vec<(&str, &str, &str)> = owned_reads
            .iter()
            .map(|(h, s, q)| (h.as_str(), s.as_str(), q.as_str()))
            .collect();
        let fq_two_hits = write_plain_fastq(&read_refs2);
        let detected2 = detect_3p_adapter(
            &[fq_two_hits.path().to_path_buf()],
            &cfg.candidate_adapters,
            DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
        )
        .unwrap();
        assert_eq!(detected2, Some(DEFAULT_CSRNA_ADAPTER.to_vec()));

        // Single-read fixture (sampled_reads == 1) still succeeds with 1 hit.
        let fq_single = write_plain_fastq(&[(
            "@only",
            &format!("{kmer}{truseq}"),
            &"I".repeat(20 + truseq.len()),
        )]);
        let detected_single = detect_3p_adapter(
            &[fq_single.path().to_path_buf()],
            &cfg.candidate_adapters,
            DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
        )
        .unwrap();
        assert_eq!(detected_single, Some(DEFAULT_CSRNA_ADAPTER.to_vec()));
    }

    #[test]
    fn detect_3p_adapter_handles_long_readthrough_and_truncated_truseq_dimers() {
        let kmer = "ACGTACGTACGTACGTACGT";
        let cfg = FlavorConfig::from_flavor(AssayFlavor::GrocapSe);

        // 1. Long 120bp TruSeq reads reading through into the universal P7 tail
        //    (`TCGTATGCCGTCTTCTGCTTG` == ILLUMINA_SMALL_RNA_V15_ADAPTER), plus a noisy read
        //    where `AGATCGGAAG` has too many Ns to match TruSeq directly.
        let truseq_full = "AGATCGGAAGAGCACACGTCTGAACTCCAGTCACATCACGATCTCGTATGCCGTCTTCTGCTTGAAAAAA";
        let truseq_noisy = "NNNNNNNNNNGCACACGTCTGAANTCCAGTCACATCACGATCTCGTATGCCGTCTTCTGCTTGAAAAAA";
        let long_truseq_reads = [
            ("@r1".to_string(), format!("{kmer}{truseq_full}")),
            ("@r2".to_string(), format!("{kmer}{truseq_full}")),
            ("@r3".to_string(), format!("{kmer}{truseq_full}")),
            ("@r4".to_string(), format!("{kmer}{truseq_noisy}")),
            ("@r5".to_string(), format!("{kmer}{truseq_noisy}")),
        ];
        let long_ts_refs: Vec<(&str, &str, String)> = long_truseq_reads
            .iter()
            .map(|(h, s)| (h.as_str(), s.as_str(), "I".repeat(s.len())))
            .collect();
        let long_ts_tuples: Vec<(&str, &str, &str)> = long_ts_refs
            .iter()
            .map(|(h, s, q)| (*h, *s, q.as_str()))
            .collect();
        let fq_long_ts = write_plain_fastq(&long_ts_tuples);
        let det_long_ts = detect_3p_adapter(
            &[fq_long_ts.path().to_path_buf()],
            &cfg.candidate_adapters,
            DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
        )
        .unwrap();
        assert_eq!(det_long_ts, Some(DEFAULT_CSRNA_ADAPTER.to_vec()));

        // 2. Library dominated (>50%) by 5'-truncated TruSeq dimers (`GGAAGAGCACACGTCT...`)
        //    carrying the downstream P7 tail alongside real TruSeq-tailed reads.
        let trunc_dimer = "GGAAGAGCACACGTCTGAACTCCAGTCACAGTCAAATCTCGTATGCCGTCTTCTGCTTGAAAAAAAAAAAA";
        let mut dimer_reads: Vec<(String, String)> = Vec::new();
        for i in 0..8 {
            dimer_reads.push((format!("@dimer{i}"), trunc_dimer.to_string()));
        }
        for i in 0..4 {
            dimer_reads.push((format!("@real{i}"), format!("{kmer}{truseq_full}")));
        }
        let dimer_refs: Vec<(&str, &str, String)> = dimer_reads
            .iter()
            .map(|(h, s)| (h.as_str(), s.as_str(), "I".repeat(s.len())))
            .collect();
        let dimer_tuples: Vec<(&str, &str, &str)> = dimer_refs
            .iter()
            .map(|(h, s, q)| (*h, *s, q.as_str()))
            .collect();
        let fq_dimer = write_plain_fastq(&dimer_tuples);
        let det_dimer = detect_3p_adapter(
            &[fq_dimer.path().to_path_buf()],
            &cfg.candidate_adapters,
            DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
        )
        .unwrap();
        assert_eq!(det_dimer, Some(DEFAULT_CSRNA_ADAPTER.to_vec()));

        // 3. Long RA3 read reading through into P7 tail still detects RA3.
        let ra3_full = "TGGAATTCTCGGGTGCCAAGGAACTCCAGTCACATCACGATCTCGTATGCCGTCTTCTGCTTGAAAA";
        let ra3_seq = format!("{kmer}{ra3_full}");
        let ra3_qual = "I".repeat(ra3_seq.len());
        let fq_long_ra3 = write_plain_fastq(&[
            ("@ra1", &ra3_seq, &ra3_qual),
            ("@ra2", &ra3_seq, &ra3_qual),
            ("@ra3", &ra3_seq, &ra3_qual),
        ]);
        let det_long_ra3 = detect_3p_adapter(
            &[fq_long_ra3.path().to_path_buf()],
            &cfg.candidate_adapters,
            DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
        )
        .unwrap();
        assert_eq!(det_long_ra3, Some(DEFAULT_GROCAP_ADAPTER.to_vec()));
    }

    #[test]
    fn procap_flavor_defaults_and_roundtrip() {
        assert_eq!(
            "directional".parse::<UmiDedupMode>().unwrap(),
            UmiDedupMode::Directional
        );
        assert_eq!(
            "EXACT".parse::<UmiDedupMode>().unwrap(),
            UmiDedupMode::Exact
        );
        assert_eq!(UmiDedupMode::Directional.as_str(), "directional");
        assert_eq!(UmiDedupMode::Exact.as_str(), "exact");
        assert!(matches!(
            "invalid".parse::<UmiDedupMode>(),
            Err(NascaError::InvalidInput(_))
        ));

        let cases = [
            (
                "procap_se",
                AssayFlavor::ProcapSe,
                LibraryLayout::Single,
                ReadMate::R1,
            ),
            (
                "procap_tap_minus_se",
                AssayFlavor::ProcapTapMinusSe,
                LibraryLayout::Single,
                ReadMate::R1,
            ),
            (
                "procap_pe_r1",
                AssayFlavor::ProcapPeR1,
                LibraryLayout::Paired,
                ReadMate::R1,
            ),
            (
                "procap_tap_minus_pe_r1",
                AssayFlavor::ProcapTapMinusPeR1,
                LibraryLayout::Paired,
                ReadMate::R1,
            ),
            (
                "procap_pe_r2",
                AssayFlavor::ProcapPeR2,
                LibraryLayout::Paired,
                ReadMate::R2,
            ),
            (
                "procap_tap_minus_pe_r2",
                AssayFlavor::ProcapTapMinusPeR2,
                LibraryLayout::Paired,
                ReadMate::R2,
            ),
        ];

        for (name, expected_variant, expected_layout, expected_mate) in cases {
            assert_eq!(name.parse::<AssayFlavor>().unwrap(), expected_variant);
            assert_eq!(expected_variant.as_str(), name);
            let cfg = FlavorConfig::from_flavor(expected_variant);
            assert_eq!(cfg.layout, expected_layout);
            assert_eq!(cfg.tss_mate, expected_mate);
            assert_eq!(cfg.orientation, ReadOrientation::Sense);
            assert_eq!(cfg.adapter_prefix, DEFAULT_PROCAP_ADAPTER);
            assert_eq!(cfg.umi_len, 0);
            assert_eq!(cfg.umi_3p_len, 0);
            assert_eq!(cfg.umi_dedup, UmiDedupMode::Directional);
            assert!(!cfg.needs_paired_mate());
            assert_eq!(
                cfg.candidate_adapters,
                vec![
                    DEFAULT_PROCAP_ADAPTER.to_vec(),
                    ILLUMINA_RA5_REVCOMP_ADAPTER.to_vec(),
                    DEFAULT_CSRNA_ADAPTER.to_vec(),
                    ILLUMINA_SMALL_RNA_V15_ADAPTER.to_vec(),
                ]
            );
        }

        assert!(!FlavorConfig::from_flavor(AssayFlavor::ProcapSe)
            .with_umi(6, 6, UmiDedupMode::Directional)
            .needs_paired_mate());
        assert!(FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2)
            .with_umi(6, 6, UmiDedupMode::Directional)
            .needs_paired_mate());
        assert!(!FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2)
            .with_umi(6, 0, UmiDedupMode::Directional)
            .needs_paired_mate());
    }

    #[test]
    fn procap_autodetects_ra3_ra5rc_truseq_v15_with_5p_umi_offset() {
        let umi = "ACGTAC"; // 6 nt 5' UMI
        let kmer = "GCTAGCTAGCTAGCTAGCTA"; // 20 bp
        let short_insert = "GCTAGCTAGCTAGCT"; // 15 bp (< 20 -> too_short)
        let ra3 = std::str::from_utf8(DEFAULT_PROCAP_ADAPTER).unwrap();
        let ra5rc = std::str::from_utf8(ILLUMINA_RA5_REVCOMP_ADAPTER).unwrap();
        let truseq = std::str::from_utf8(DEFAULT_CSRNA_ADAPTER).unwrap();
        let v15 = std::str::from_utf8(ILLUMINA_SMALL_RNA_V15_ADAPTER).unwrap();

        let cfg_umi = FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(
            6,
            0,
            UmiDedupMode::Exact,
        );

        // 1. rc(RA5/VRA5) auto-detected after skipping 6-nt 5' UMI
        let fq_ra5rc = write_plain_fastq(&[
            (
                "@r1",
                &format!("{umi}{kmer}{ra5rc}"),
                &"I".repeat(6 + 20 + ra5rc.len()),
            ),
            (
                "@r2",
                &format!("TTTTAA{short_insert}{ra5rc}"),
                &"I".repeat(6 + 15 + ra5rc.len()),
            ),
        ]);
        let out_ra5 = count_library_fastqs_with_options(
            &[fq_ra5rc.path().to_path_buf()],
            None,
            20,
            &cfg_umi,
            1,
        )
        .unwrap();
        assert_eq!(out_ra5.resolved_adapter, ILLUMINA_RA5_REVCOMP_ADAPTER);
        assert_eq!(out_ra5.stats.adapter_trimmed_reads, 2);
        assert_eq!(out_ra5.stats.kept_reads, 1);
        assert_eq!(out_ra5.stats.too_short_reads, 1);
        assert_eq!(out_ra5.stats.effective_reads, 1);
        assert_eq!(
            out_ra5.counts,
            vec![(encode_kmer(kmer.as_bytes(), 20).unwrap(), 1)]
        );

        // 2. RA3, TruSeq, and v1.5 (plus TruSeq+P7 guard) all resolve cleanly under ProcapSe.
        for (adapter_str, expected_bytes) in [
            (ra3, DEFAULT_PROCAP_ADAPTER),
            (truseq, DEFAULT_CSRNA_ADAPTER),
            (v15, ILLUMINA_SMALL_RNA_V15_ADAPTER),
        ] {
            let fq = write_plain_fastq(&[
                (
                    "@a1",
                    &format!("{umi}{kmer}{adapter_str}"),
                    &"I".repeat(6 + 20 + adapter_str.len()),
                ),
                (
                    "@a2",
                    &format!("CGTACG{kmer}{adapter_str}"),
                    &"I".repeat(6 + 20 + adapter_str.len()),
                ),
            ]);
            let detected = detect_3p_adapter_with_offset(
                &[fq.path().to_path_buf()],
                &cfg_umi.candidate_adapters,
                DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
                6,
            )
            .unwrap();
            assert_eq!(detected.as_deref(), Some(expected_bytes));
        }

        // 3. Skipping 5' UMI prevents a 5' UMI containing partial adapter prefix from interfering.
        let fake_prefix_umi = "TGGAAT"; // 6 bp matching RA3 start!
        let fq_offset = write_plain_fastq(&[
            (
                "@o1",
                &format!("{fake_prefix_umi}{kmer}{ra5rc}"),
                &"I".repeat(6 + 20 + ra5rc.len()),
            ),
            (
                "@o2",
                &format!("{fake_prefix_umi}{kmer}{ra5rc}"),
                &"I".repeat(6 + 20 + ra5rc.len()),
            ),
        ]);
        let detected = detect_3p_adapter_with_offset(
            &[fq_offset.path().to_path_buf()],
            &cfg_umi.candidate_adapters,
            DEFAULT_ADAPTER_DETECT_SAMPLE_READS,
            6,
        )
        .unwrap();
        assert_eq!(detected.as_deref(), Some(ILLUMINA_RA5_REVCOMP_ADAPTER));
    }

    #[test]
    fn umi_5p_single_mate_exact_and_directional() {
        let kmer_a = "ACGTACGTACGTACGTACGA"; // 20 bp
        let kmer_b = "TGCATGCATGCATGCATGCA"; // 20 bp
        let mut records: Vec<(String, String, String)> = Vec::new();
        let mut add = |id: &str, umi: &str, seq: &str, n: usize| {
            let full = format!("{umi}{seq}");
            let qual = "I".repeat(full.len());
            for i in 0..n {
                records.push((format!("@{id}_{i}"), full.clone(), qual.clone()));
            }
        };

        // kmer_a: directional chain A(10) -> B(3) -> C(1) (Hamming 1 each step)
        // A = AAAAAA (10), B = AAAAAC (3, 10 >= 2*3-1=5), C = AAAACC (1, 3 >= 2*1-1=1)
        add("a_root", "AAAAAA", kmer_a, 10);
        add("a_mid", "AAAAAC", kmer_a, 3);
        add("a_leaf", "AAAACC", kmer_a, 1);
        // Independent molecule far away (Hamming >= 2 from all above)
        add("a_indep", "TTTTTT", kmer_a, 4);

        // kmer_b: exact boundary test for directional rule `count(parent) >= 2 * count(child) - 1`
        // P1 = GGGGGG (9) and C1 = GGGGGA (5): 9 >= 2*5 - 1 = 9 -> MERGE (1 cluster)
        add("b_p1", "GGGGGG", kmer_b, 9);
        add("b_c1", "GGGGGA", kmer_b, 5);
        // P2 = CCCCCC (8) and C2 = CCCCCA (5): 8 < 2*5 - 1 = 9 -> SEPARATE (2 clusters)
        add("b_p2", "CCCCCC", kmer_b, 8);
        add("b_c2", "CCCCCA", kmer_b, 5);

        // Filtered reads: N in UMI, homopolymer k-mer, and too-short read (< umi_len)
        records.push((
            "@bad_umi_n".to_string(),
            format!("AANAAA{kmer_a}"),
            "I".repeat(26),
        ));
        records.push((
            "@homopol".to_string(),
            "ACGTACAAAAAAAAAAAAAAAAAAAA".to_string(),
            "I".repeat(26),
        ));
        records.push(("@short_umi".to_string(), "ACG".to_string(), "III".to_string()));

        let refs: Vec<(&str, &str, &str)> = records
            .iter()
            .map(|(h, s, q)| (h.as_str(), s.as_str(), q.as_str()))
            .collect();
        let fq = write_plain_fastq(&refs);

        // 1. Directional mode (default)
        let cfg_dir = FlavorConfig::from_flavor(AssayFlavor::ProcapSe).with_umi(
            6,
            0,
            UmiDedupMode::Directional,
        );
        let out_dir = count_library_fastqs_with_options(
            &[fq.path().to_path_buf()],
            None,
            20,
            &cfg_dir,
            1,
        )
        .unwrap();
        let code_a = encode_kmer(kmer_a.as_bytes(), 20).unwrap();
        let code_b = encode_kmer(kmer_b.as_bytes(), 20).unwrap();
        assert_eq!(out_dir.stats.total_reads, 48);
        assert_eq!(out_dir.stats.kept_reads, 45);
        assert_eq!(out_dir.stats.too_short_reads, 1);
        assert_eq!(out_dir.stats.filtered_reads, 2);
        assert_eq!(
            out_dir.stats.total_reads,
            out_dir.stats.kept_reads
                + out_dir.stats.too_short_reads
                + out_dir.stats.filtered_reads
        );
        // kmer_a -> 2 molecules (chain + indep); kmer_b -> 3 molecules (merged P1/C1 + P2 + C2)
        assert_eq!(out_dir.stats.effective_reads, 5);
        assert_eq!(out_dir.stats.singleton_kmers, 0);
        assert_eq!(out_dir.counts, vec![(code_a, 2), (code_b, 3)]);

        // 2. Exact mode: kmer_a -> 4 distinct UMIs; kmer_b -> 4 distinct UMIs
        let cfg_exact = FlavorConfig::from_flavor(AssayFlavor::ProcapSe).with_umi(
            6,
            0,
            UmiDedupMode::Exact,
        );
        let out_exact = count_library_fastqs_with_options(
            &[fq.path().to_path_buf()],
            None,
            20,
            &cfg_exact,
            1,
        )
        .unwrap();
        assert_eq!(out_exact.stats.kept_reads, 45);
        assert_eq!(out_exact.stats.effective_reads, 8);
        assert_eq!(out_exact.counts, vec![(code_a, 4), (code_b, 4)]);

        // 3. min_count filters post-dedup counts while effective_reads remains pre-min_count sum
        let out_min3 = count_library_fastqs_with_options(
            &[fq.path().to_path_buf()],
            None,
            20,
            &cfg_dir,
            3,
        )
        .unwrap();
        assert_eq!(out_min3.stats.effective_reads, 5);
        assert_eq!(out_min3.stats.unique_kmers, 1);
        assert_eq!(out_min3.counts, vec![(code_b, 3)]);
    }

    #[test]
    fn umi_directional_dense_gt_64_matches_pairwise() {
        // Construct >64 distinct 6-nt UMIs with multi-hop chains, equal-count pairs, and isolated nodes.
        let mut entries: Vec<(u64, u32)> = Vec::new();
        // 20 independent hub clusters, each with 4 UMIs (root=50, child1=10, grandchild=2, sibling=50)
        // Use distinct top-4 bases (`hub << 4`) so hubs are separated by Hamming >= 2 where needed,
        // and vary last 2 bases inside each hub.
        for hub in 0u64..20 {
            let base = (hub * 17) & 0xFF; // spreads bits across upper 4 bases
            let root = base << 4;
            let child1 = root ^ 0b01; // Hamming 1 from root
            let grandchild = child1 ^ (0b01 << 2); // Hamming 1 from child1, Hamming 2 from root
            let equal_sib = root ^ 0b10; // Hamming 1 from root, equal count 50 -> separate cluster!
            entries.push((root, 50));
            entries.push((child1, 10));
            entries.push((grandchild, 2));
            entries.push((equal_sib, 50));
        }
        // Sort as expected by collapse_kmer_umis: (Reverse(count), umi)
        entries.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        assert!(entries.len() > 64);

        let via_pairwise = collapse_directional_pairwise(&entries);
        let via_neighbor = collapse_directional_neighbor_map(&entries, 6);
        let via_dispatch = collapse_kmer_umis(&entries, 6, UmiDedupMode::Directional);
        assert_eq!(via_neighbor, via_pairwise);
        assert_eq!(via_dispatch, via_pairwise);
    }

    #[test]
    fn umi_3p_short_insert_trimming_prevents_bleedthrough() {
        let ra3 = std::str::from_utf8(DEFAULT_PROCAP_ADAPTER).unwrap();
        let umi5 = "ACGTAC"; // 6 nt
        let umi3 = "TTGGCC"; // 6 nt
        let short_18 = "GCTAGCTAGCTAGCTAGC"; // 18 bp (< 20): with 6-nt 3' UMI it is 24 bp before RA3!
        let exact_20 = "GCTAGCTAGCTAGCTAGCTA"; // 20 bp: exact k=20 RNA insert

        let fq_tss = write_plain_fastq(&[
            (
                "@short18/2",
                &format!("{umi5}{short_18}{umi3}{ra3}"),
                &"I".repeat(6 + 18 + 6 + ra3.len()),
            ),
            (
                "@exact20/2",
                &format!("{umi5}{exact_20}{umi3}{ra3}"),
                &"I".repeat(6 + 20 + 6 + ra3.len()),
            ),
            (
                "@dimer/2",
                &format!("{umi5}ACG{ra3}"),
                &"I".repeat(6 + 3 + ra3.len()),
            ),
        ]);
        let fq_mate = write_plain_fastq(&[
            ("@short18/1", "GGCCAAACTGACTGACTGACTG", &"I".repeat(22)),
            ("@exact20/1", "GGCCAAACTGACTGACTGACTG", &"I".repeat(22)),
            ("@dimer/1", "GGCCAAACTGACTGACTGACTG", &"I".repeat(22)),
        ]);

        let cfg = FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(
            6,
            6,
            UmiDedupMode::Directional,
        );
        let out = count_library_fastqs_with_options(
            &[fq_tss.path().to_path_buf()],
            Some(&[fq_mate.path().to_path_buf()]),
            20,
            &cfg,
            1,
        )
        .unwrap();
        assert_eq!(out.stats.total_reads, 3);
        assert_eq!(out.stats.adapter_trimmed_reads, 3);
        assert_eq!(out.stats.too_short_reads, 2); // short18 (18 < 20) + dimer (0 < 20)
        assert_eq!(out.stats.kept_reads, 1);
        assert_eq!(out.stats.effective_reads, 1);
        // Sorted insert lengths are [0, 18, 20] -> median 18
        assert_eq!(out.stats.median_insert_len, 18);
        assert_eq!(
            out.counts,
            vec![(encode_kmer(exact_20.as_bytes(), 20).unwrap(), 1)]
        );
    }

    #[test]
    fn paired_lockstep_dual_umi_and_opposite_mate_only_umi() {
        let kmer = "ACGTACGTACGTACGTACGA"; // 20 bp
        // Three header conventions: Casava 1.8, /2 + /1, and SRA fasterq-dump
        let fq_r2 = write_plain_fastq(&[
            // Read 1 & 2 share identical 5' UMI (AAAAAA) and 3' UMI (CCCCCC) -> collapse to 1
            (
                "@INST:1:FC:1:1101:1000:2000 2:N:0:ATCACG",
                &format!("AAAAAA{kmer}TTGG"),
                &"I".repeat(30),
            ),
            (
                "@READ_TWO/2",
                &format!("AAAAAA{kmer}CCAA"),
                &"I".repeat(30),
            ),
            // Read 3 shares 5' UMI (AAAAAA) but has distinct 3' UMI (TTTTTT) -> distinct molecule!
            (
                "@SRR12345.3 2 length=30",
                &format!("AAAAAA{kmer}GGTT"),
                &"I".repeat(30),
            ),
            // Read 4 has N in 3' UMI on mate 1 -> filtered_reads
            ("@READ_FOUR/2", &format!("GGGGGG{kmer}GGTT"), &"I".repeat(30)),
            // Read 5 has mate 1 shorter than umi_3p_len -> too_short_reads
            ("@READ_FIVE/2", &format!("TTTTTT{kmer}GGTT"), &"I".repeat(30)),
        ]);
        let fq_r1 = write_plain_fastq(&[
            (
                "@INST:1:FC:1:1101:1000:2000 1:N:0:ATCACG",
                "CCCCCCACTGACTGACTGACTG",
                &"I".repeat(22),
            ),
            ("@READ_TWO/1", "CCCCCCACTGACTGACTGACTG", &"I".repeat(22)),
            (
                "@SRR12345.3 1 length=22",
                "TTTTTTACTGACTGACTGACTG",
                &"I".repeat(22),
            ),
            ("@READ_FOUR/1", "CCNNCCACTGACTGACTGACTG", &"I".repeat(22)),
            ("@READ_FIVE/1", "ACG", "III"),
        ]);

        // 1. Dual 6+6 UMI on procap_pe_r2
        let cfg_dual = FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(
            6,
            6,
            UmiDedupMode::Directional,
        );
        let out_dual = count_library_fastqs_with_options(
            &[fq_r2.path().to_path_buf()],
            Some(&[fq_r1.path().to_path_buf()]),
            20,
            &cfg_dual,
            1,
        )
        .unwrap();
        assert_eq!(out_dual.stats.total_reads, 5);
        assert_eq!(out_dual.stats.kept_reads, 3);
        assert_eq!(out_dual.stats.filtered_reads, 1);
        assert_eq!(out_dual.stats.too_short_reads, 1);
        assert_eq!(out_dual.stats.effective_reads, 2);
        assert_eq!(
            out_dual.counts,
            vec![(encode_kmer(kmer.as_bytes(), 20).unwrap(), 2)]
        );

        // 2. Opposite-mate-only UMI (umi_len=0, umi_3p_len=6): R2 starts directly at TSS k-mer
        let fq_r2_no5 = write_plain_fastq(&[
            ("@r1/2", &format!("{kmer}AAAA"), &"I".repeat(24)),
            ("@r2/2", &format!("{kmer}CCCC"), &"I".repeat(24)),
            ("@r3/2", &format!("{kmer}GGGG"), &"I".repeat(24)),
        ]);
        let fq_r1_umi = write_plain_fastq(&[
            ("@r1/1", "CCCCCCACTGACTG", &"I".repeat(14)),
            ("@r2/1", "CCCCCCACTGACTG", &"I".repeat(14)), // dup of r1
            ("@r3/1", "TTTTTTACTGACTG", &"I".repeat(14)), // distinct
        ]);
        let cfg_opp = FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(
            0,
            6,
            UmiDedupMode::Exact,
        );
        let out_opp = count_library_fastqs_with_options(
            &[fq_r2_no5.path().to_path_buf()],
            Some(&[fq_r1_umi.path().to_path_buf()]),
            20,
            &cfg_opp,
            1,
        )
        .unwrap();
        assert_eq!(out_opp.stats.kept_reads, 3);
        assert_eq!(out_opp.stats.effective_reads, 2);
        assert_eq!(
            out_opp.counts,
            vec![(encode_kmer(kmer.as_bytes(), 20).unwrap(), 2)]
        );

        // 3. Error cases: missing mate_paths, lane mismatch, mate_paths on SINGLE, EOF mismatch, ID mismatch
        assert!(matches!(
            count_library_fastqs_with_options(&[fq_r2.path().to_path_buf()], None, 20, &cfg_dual, 1),
            Err(NascaError::InvalidInput(_))
        ));
        assert!(matches!(
            count_library_fastqs_with_options(
                &[fq_r2.path().to_path_buf(), fq_r2.path().to_path_buf()],
                Some(&[fq_r1.path().to_path_buf()]),
                20,
                &cfg_dual,
                1,
            ),
            Err(NascaError::InvalidInput(_))
        ));
        let cfg_se = FlavorConfig::from_flavor(AssayFlavor::ProcapSe).with_umi(
            6,
            0,
            UmiDedupMode::Directional,
        );
        assert!(matches!(
            count_library_fastqs_with_options(
                &[fq_r2.path().to_path_buf()],
                Some(&[fq_r1.path().to_path_buf()]),
                20,
                &cfg_se,
                1,
            ),
            Err(NascaError::InvalidInput(_))
        ));
        // Single-end flavor with umi_3p_len > 0 is rejected as invalid input.
        let cfg_se_bad_u3 = FlavorConfig::from_flavor(AssayFlavor::ProcapSe).with_umi(
            6,
            6,
            UmiDedupMode::Directional,
        );
        assert!(matches!(
            count_library_fastqs_with_options(
                &[fq_r2.path().to_path_buf()],
                None,
                20,
                &cfg_se_bad_u3,
                1,
            ),
            Err(NascaError::InvalidInput(_))
        ));

        let fq_short_mate = write_plain_fastq(&[("@r1/1", "CCCCCCACTGACTG", &"I".repeat(14))]);
        assert!(matches!(
            count_library_fastqs_with_options(
                &[fq_r2_no5.path().to_path_buf()],
                Some(&[fq_short_mate.path().to_path_buf()]),
                20,
                &cfg_opp,
                1,
            ),
            Err(NascaError::Format(_))
        ));

        let fq_bad_id = write_plain_fastq(&[
            ("@r1/1", "CCCCCCACTGACTG", &"I".repeat(14)),
            ("@WRONG_ID/1", "CCCCCCACTGACTG", &"I".repeat(14)),
            ("@r3/1", "TTTTTTACTGACTG", &"I".repeat(14)),
        ]);
        assert!(matches!(
            count_library_fastqs_with_options(
                &[fq_r2_no5.path().to_path_buf()],
                Some(&[fq_bad_id.path().to_path_buf()]),
                20,
                &cfg_opp,
                1,
            ),
            Err(NascaError::Format(_))
        ));
    }

    #[test]
    fn umi_max_total_len_32_boundary_configs() {
        let kmer = "ACGTACGTACGTACGTACGA"; // 20 bp
        let code = encode_kmer(kmer.as_bytes(), 20).unwrap();

        // 32-nt UMIs exercising MSB (base 0 -> bit shift 62), LSB (base 31 -> bit shift 0),
        // and a Hamming-2 independent molecule (mutated at bases 10 and 20).
        let umi_root = "ACGTACGTACGTACGTACGTACGTACGTACGT";
        let umi_msb = "TCGTACGTACGTACGTACGTACGTACGTACGT"; // base 0: A -> T (shift 62)
        let umi_lsb = "ACGTACGTACGTACGTACGTACGTACGTACGA"; // base 31: T -> A (shift 0)
        let umi_indep = "ACGTACGTACTTACGTACGTTCGTACGTACGT"; // bases 10 (G->T) & 20 (A->T)
        assert_eq!(umi_root.len(), usize::from(MAX_TOTAL_UMI_LEN));
        assert_eq!(umi_msb.len(), usize::from(MAX_TOTAL_UMI_LEN));
        assert_eq!(umi_lsb.len(), usize::from(MAX_TOTAL_UMI_LEN));
        assert_eq!(umi_indep.len(), usize::from(MAX_TOTAL_UMI_LEN));

        let build_32_records = |prefix_on_tss: bool| {
            let mut tss_recs: Vec<(String, String, String)> = Vec::new();
            let mut mate_recs: Vec<(String, String, String)> = Vec::new();
            let mut add = |label: &str, umi: &str, n: usize| {
                for i in 0..n {
                    let id = format!("@{label}_{i}");
                    if prefix_on_tss {
                        let seq = format!("{umi}{kmer}AACC");
                        let q = "I".repeat(seq.len());
                        tss_recs.push((format!("{id}/1"), seq, q));
                    } else {
                        let tseq = format!("{kmer}AACC");
                        let mseq = format!("{umi}AACC");
                        tss_recs.push((format!("{id}/2"), tseq.clone(), "I".repeat(tseq.len())));
                        mate_recs.push((format!("{id}/1"), mseq.clone(), "I".repeat(mseq.len())));
                    }
                }
            };
            add("root", umi_root, 5);
            add("msb", umi_msb, 2);
            add("lsb", umi_lsb, 2);
            add("indep", umi_indep, 1);
            (tss_recs, mate_recs)
        };

        // 1. (32, 0) boundary: full 32-nt 5' UMI on single-end flavor.
        let (recs_5p, _) = build_32_records(true);
        let refs_5p: Vec<(&str, &str, &str)> = recs_5p
            .iter()
            .map(|(h, s, q)| (h.as_str(), s.as_str(), q.as_str()))
            .collect();
        let fq_5p = write_plain_fastq(&refs_5p);

        let cfg_32_0_dir =
            FlavorConfig::from_flavor(AssayFlavor::ProcapSe).with_umi(32, 0, UmiDedupMode::Directional);
        let out_32_0_dir = count_library_fastqs_with_options(
            &[fq_5p.path().to_path_buf()],
            None,
            20,
            &cfg_32_0_dir,
            1,
        )
        .unwrap();
        assert_eq!(out_32_0_dir.stats.kept_reads, 10);
        assert_eq!(out_32_0_dir.stats.effective_reads, 2);
        assert_eq!(out_32_0_dir.counts, vec![(code, 2)]);

        let cfg_32_0_exact =
            FlavorConfig::from_flavor(AssayFlavor::ProcapSe).with_umi(32, 0, UmiDedupMode::Exact);
        let out_32_0_exact = count_library_fastqs_with_options(
            &[fq_5p.path().to_path_buf()],
            None,
            20,
            &cfg_32_0_exact,
            1,
        )
        .unwrap();
        assert_eq!(out_32_0_exact.stats.kept_reads, 10);
        assert_eq!(out_32_0_exact.stats.effective_reads, 4);
        assert_eq!(out_32_0_exact.counts, vec![(code, 4)]);

        // 2. (0, 32) boundary: full 32-nt 3' UMI on companion mate (umi3_len >= MAX_TOTAL_UMI_LEN).
        let root_bits = encode_umi(umi_root.as_bytes()).unwrap();
        assert_eq!(pack_umi(0, root_bits, 32), root_bits);

        let (tss_0_32, mate_0_32) = build_32_records(false);
        let tss_refs: Vec<(&str, &str, &str)> = tss_0_32
            .iter()
            .map(|(h, s, q)| (h.as_str(), s.as_str(), q.as_str()))
            .collect();
        let mate_refs: Vec<(&str, &str, &str)> = mate_0_32
            .iter()
            .map(|(h, s, q)| (h.as_str(), s.as_str(), q.as_str()))
            .collect();
        let fq_tss_0_32 = write_plain_fastq(&tss_refs);
        let fq_mate_0_32 = write_plain_fastq(&mate_refs);

        let cfg_0_32_dir = FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(
            0,
            32,
            UmiDedupMode::Directional,
        );
        let out_0_32_dir = count_library_fastqs_with_options(
            &[fq_tss_0_32.path().to_path_buf()],
            Some(&[fq_mate_0_32.path().to_path_buf()]),
            20,
            &cfg_0_32_dir,
            1,
        )
        .unwrap();
        assert_eq!(out_0_32_dir.stats.kept_reads, 10);
        assert_eq!(out_0_32_dir.stats.effective_reads, 2);
        assert_eq!(out_0_32_dir.counts, vec![(code, 2)]);

        let cfg_0_32_exact =
            FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(0, 32, UmiDedupMode::Exact);
        let out_0_32_exact = count_library_fastqs_with_options(
            &[fq_tss_0_32.path().to_path_buf()],
            Some(&[fq_mate_0_32.path().to_path_buf()]),
            20,
            &cfg_0_32_exact,
            1,
        )
        .unwrap();
        assert_eq!(out_0_32_exact.stats.kept_reads, 10);
        assert_eq!(out_0_32_exact.stats.effective_reads, 4);
        assert_eq!(out_0_32_exact.counts, vec![(code, 4)]);

        // 3. (16, 16) boundary: 16-nt 5' + 16-nt 3' UMI (32-bit shift in pack_umi).
        let u5 = "ACGTACGTACGTACGT";
        let u3 = "TGCATGCATGCATGCA";
        let u5_msb = "TCGTACGTACGTACGT"; // packed bit shift 62
        let u5_lsb = "ACGTACGTACGTACGA"; // packed bit shift 32
        let u3_msb = "AGCATGCATGCATGCA"; // packed bit shift 30
        let u3_lsb = "TGCATGCATGCATGCT"; // packed bit shift 0
        let u5_indep = "ACGTAAGTACGTACGT"; // base 5 of u5 mutated (C->A)
        let u3_indep = "TGCATCCATGCATGCA"; // base 5 of u3 mutated (G->C)
        assert_eq!(
            pack_umi(
                encode_umi(u5.as_bytes()).unwrap(),
                encode_umi(u3.as_bytes()).unwrap(),
                16,
            ),
            encode_umi(format!("{u5}{u3}").as_bytes()).unwrap()
        );

        let mut tss_16: Vec<(String, String, String)> = Vec::new();
        let mut mate_16: Vec<(String, String, String)> = Vec::new();
        let mut add_pair = |label: &str, a5: &str, a3: &str, n: usize| {
            for i in 0..n {
                let tseq = format!("{a5}{kmer}GGTT");
                let mseq = format!("{a3}ACTGACTG");
                tss_16.push((format!("@{label}_{i}/2"), tseq.clone(), "I".repeat(tseq.len())));
                mate_16.push((format!("@{label}_{i}/1"), mseq.clone(), "I".repeat(mseq.len())));
            }
        };
        add_pair("root", u5, u3, 6);
        add_pair("u5_msb", u5_msb, u3, 2);
        add_pair("u5_lsb", u5_lsb, u3, 2);
        add_pair("u3_msb", u5, u3_msb, 2);
        add_pair("u3_lsb", u5, u3_lsb, 2);
        add_pair("indep", u5_indep, u3_indep, 1);

        let t16_refs: Vec<(&str, &str, &str)> = tss_16
            .iter()
            .map(|(h, s, q)| (h.as_str(), s.as_str(), q.as_str()))
            .collect();
        let m16_refs: Vec<(&str, &str, &str)> = mate_16
            .iter()
            .map(|(h, s, q)| (h.as_str(), s.as_str(), q.as_str()))
            .collect();
        let fq_tss_16 = write_plain_fastq(&t16_refs);
        let fq_mate_16 = write_plain_fastq(&m16_refs);

        let cfg_16_dir = FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(
            16,
            16,
            UmiDedupMode::Directional,
        );
        let out_16_dir = count_library_fastqs_with_options(
            &[fq_tss_16.path().to_path_buf()],
            Some(&[fq_mate_16.path().to_path_buf()]),
            20,
            &cfg_16_dir,
            1,
        )
        .unwrap();
        assert_eq!(out_16_dir.stats.kept_reads, 15);
        assert_eq!(out_16_dir.stats.effective_reads, 2);
        assert_eq!(out_16_dir.counts, vec![(code, 2)]);

        let cfg_16_exact =
            FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(16, 16, UmiDedupMode::Exact);
        let out_16_exact = count_library_fastqs_with_options(
            &[fq_tss_16.path().to_path_buf()],
            Some(&[fq_mate_16.path().to_path_buf()]),
            20,
            &cfg_16_exact,
            1,
        )
        .unwrap();
        assert_eq!(out_16_exact.stats.kept_reads, 15);
        assert_eq!(out_16_exact.stats.effective_reads, 6);
        assert_eq!(out_16_exact.counts, vec![(code, 6)]);
    }

    #[test]
    fn umi_directional_l32_neighbor_map_matches_pairwise_at_pos31() {
        // 20 independent hubs x 5 UMIs = 100 distinct 32-nt UMIs (>64 threshold).
        // Each hub is tagged twice in disjoint middle base bands (bases 4..7 and 16..19) so
        // distinct hubs are at least Hamming 2 apart, while edits target base 31 (shift = 62),
        // base 15 (shift = 30), and base 0 (shift = 0).
        let mut entries: Vec<(u64, u32)> = Vec::new();
        for hub in 0u64..20 {
            let root = (hub << 8) | (hub << 32);
            let child_pos31 = root ^ (0b01u64 << 62); // Hamming 1 at base 31 (shift = 62)
            let grandchild_pos0 = child_pos31 ^ 0b01u64; // Hamming 1 from child_pos31 at base 0
            let child_pos15 = root ^ (0b10u64 << 30); // Hamming 1 at base 15 (shift = 30)
            let equal_sib_pos31 = root ^ (0b11u64 << 62); // Hamming 1 at base 31, equal count -> separate
            entries.push((root, 50));
            entries.push((child_pos31, 10));
            entries.push((grandchild_pos0, 2));
            entries.push((child_pos15, 8));
            entries.push((equal_sib_pos31, 50));
        }
        entries.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        assert_eq!(entries.len(), 100);

        let via_pairwise = collapse_directional_pairwise(&entries);
        let via_neighbor = collapse_directional_neighbor_map(&entries, MAX_TOTAL_UMI_LEN);
        let via_dispatch =
            collapse_kmer_umis(&entries, MAX_TOTAL_UMI_LEN, UmiDedupMode::Directional);
        assert_eq!(via_pairwise, 40);
        assert_eq!(via_neighbor, via_pairwise);
        assert_eq!(via_dispatch, via_pairwise);
    }

    #[test]
    fn paired_streaming_multi_lane_gzip_eof_and_truncated_mate() {
        let kmer1 = "ACGTACGTACGTACGTACGA"; // 20 bp
        let kmer2 = "TGCATGCATGCATGCATGCT"; // 20 bp
        let code1 = encode_kmer(kmer1.as_bytes(), 20).unwrap();
        let code2 = encode_kmer(kmer2.as_bytes(), 20).unwrap();

        // 1. Multi-lane gzipped paired streaming (paths.len() == 2) with cross-lane collapse.
        let l1_tss = write_gz_fastq(&[
            ("@l1_r1/2", &format!("AAAAAA{kmer1}TTGG"), &"I".repeat(30)),
            ("@l1_r2/2", &format!("AAAAAA{kmer1}CCAA"), &"I".repeat(30)),
            ("@l1_r3/2", &format!("GGGGGG{kmer1}GGTT"), &"I".repeat(30)),
        ]);
        let l1_mate = write_gz_fastq(&[
            ("@l1_r1/1", "CCCCCCACTGACTGACTGACTG", &"I".repeat(22)),
            ("@l1_r2/1", "CCCCCCACTGACTGACTGACTG", &"I".repeat(22)),
            ("@l1_r3/1", "TTTTTTACTGACTGACTGACTG", &"I".repeat(22)),
        ]);
        let l2_tss = write_gz_fastq(&[
            ("@l2_r1/2", &format!("AAAAAA{kmer1}AACC"), &"I".repeat(30)),
            ("@l2_r2/2", &format!("AAAAAA{kmer1}GGCC"), &"I".repeat(30)),
            ("@l2_r3/2", &format!("ACACAC{kmer2}TTAA"), &"I".repeat(30)),
        ]);
        let l2_mate = write_gz_fastq(&[
            ("@l2_r1/1", "CCCCCCACTGACTGACTGACTG", &"I".repeat(22)), // dup of lane 1 parent -> count 3
            ("@l2_r2/1", "CCCCCAACTGACTGACTGACTG", &"I".repeat(22)), // Hamming-1 child (count 1) -> merges into parent
            ("@l2_r3/1", "TGTGTGACTGACTGACTGACTG", &"I".repeat(22)),
        ]);

        let tss_lanes = vec![l1_tss.path().to_path_buf(), l2_tss.path().to_path_buf()];
        let mate_lanes = vec![l1_mate.path().to_path_buf(), l2_mate.path().to_path_buf()];

        let cfg_dir = FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(
            6,
            6,
            UmiDedupMode::Directional,
        );
        let out_dir = count_library_fastqs_with_options(
            &tss_lanes,
            Some(&mate_lanes),
            20,
            &cfg_dir,
            1,
        )
        .unwrap();
        let mut expected_dir = vec![(code1, 2), (code2, 1)];
        expected_dir.sort_by_key(|&(k, _)| k);
        assert_eq!(out_dir.stats.total_reads, 6);
        assert_eq!(out_dir.stats.kept_reads, 6);
        assert_eq!(out_dir.stats.effective_reads, 3);
        assert_eq!(out_dir.counts, expected_dir);

        let cfg_exact =
            FlavorConfig::from_flavor(AssayFlavor::ProcapPeR2).with_umi(6, 6, UmiDedupMode::Exact);
        let out_exact = count_library_fastqs_with_options(
            &tss_lanes,
            Some(&mate_lanes),
            20,
            &cfg_exact,
            1,
        )
        .unwrap();
        let mut expected_exact = vec![(code1, 3), (code2, 1)];
        expected_exact.sort_by_key(|&(k, _)| k);
        assert_eq!(out_exact.stats.kept_reads, 6);
        assert_eq!(out_exact.stats.effective_reads, 4);
        assert_eq!(out_exact.counts, expected_exact);

        // 2. 0-vs-0 EOF: both empty files succeed with default stats.
        let empty_tss = NamedTempFile::new().unwrap();
        let empty_mate = NamedTempFile::new().unwrap();
        let out_empty = count_library_fastqs_with_options(
            &[empty_tss.path().to_path_buf()],
            Some(&[empty_mate.path().to_path_buf()]),
            20,
            &cfg_dir,
            1,
        )
        .unwrap();
        assert!(out_empty.counts.is_empty());
        assert_eq!(out_empty.stats, LibraryQcStats::default());

        // 3. 0-vs-1 EOF in both directions returns Format error.
        let one_tss = write_plain_fastq(&[("@r1/2", &format!("AAAAAA{kmer1}"), &"I".repeat(26))]);
        let one_mate = write_plain_fastq(&[("@r1/1", "CCCCCCACTGACTG", &"I".repeat(14))]);
        assert!(matches!(
            count_library_fastqs_with_options(
                &[empty_tss.path().to_path_buf()],
                Some(&[one_mate.path().to_path_buf()]),
                20,
                &cfg_dir,
                1,
            ),
            Err(NascaError::Format(_))
        ));
        assert!(matches!(
            count_library_fastqs_with_options(
                &[one_tss.path().to_path_buf()],
                Some(&[empty_mate.path().to_path_buf()]),
                20,
                &cfg_dir,
                1,
            ),
            Err(NascaError::Format(_))
        ));

        // 4. Truncated 4-line record in mate_path (missing quality line and missing '+' line).
        let two_tss = write_plain_fastq(&[
            ("@r1/2", &format!("AAAAAA{kmer1}"), &"I".repeat(26)),
            ("@r2/2", &format!("GGGGGG{kmer1}"), &"I".repeat(26)),
        ]);
        let mut trunc_qual_mate = NamedTempFile::new().unwrap();
        writeln!(
            trunc_qual_mate,
            "@r1/1\nCCCCCCACTGACTG\n+\nIIIIIIIIIIIIII\n@r2/1\nTTTTTTACTGACTG\n+"
        )
        .unwrap();
        trunc_qual_mate.flush().unwrap();
        assert!(matches!(
            count_library_fastqs_with_options(
                &[two_tss.path().to_path_buf()],
                Some(&[trunc_qual_mate.path().to_path_buf()]),
                20,
                &cfg_dir,
                1,
            ),
            Err(NascaError::Format(_))
        ));

        let mut trunc_plus_mate = NamedTempFile::new().unwrap();
        writeln!(trunc_plus_mate, "@r1/1\nCCCCCCACTGACTG").unwrap();
        trunc_plus_mate.flush().unwrap();
        assert!(matches!(
            count_library_fastqs_with_options(
                &[one_tss.path().to_path_buf()],
                Some(&[trunc_plus_mate.path().to_path_buf()]),
                20,
                &cfg_dir,
                1,
            ),
            Err(NascaError::Format(_))
        ));
    }

    #[test]
    fn paired_umi_3p_across_procap_grocap_and_csrna_flavors() {
        let kmer = "GCTAGCTAGCTAGCTAGCTA"; // 20 bp
        let short_18 = "GCTAGCTAGCTAGCTAGC"; // 18 bp (< 20 once 6-nt 3' UMI is trimmed before adapter)
        let code = encode_kmer(kmer.as_bytes(), 20).unwrap();

        let cases = [
            (AssayFlavor::ProcapPeR1, DEFAULT_PROCAP_ADAPTER, "/1", "/2"),
            (AssayFlavor::GrocapPeR1, DEFAULT_GROCAP_ADAPTER, "/1", "/2"),
            (AssayFlavor::GrocapPeR2, DEFAULT_GROCAP_ADAPTER, "/2", "/1"),
            (AssayFlavor::CsrnaPeR1, DEFAULT_CSRNA_ADAPTER, "/1", "/2"),
        ];

        for (flavor, adapter_bytes, tss_sfx, mate_sfx) in cases {
            let adapter = std::str::from_utf8(adapter_bytes).unwrap();
            let fq_tss = write_plain_fastq(&[
                (
                    &format!("@r1{tss_sfx}"),
                    &format!("AAAAAA{kmer}TTGGCC"),
                    &"I".repeat(32),
                ),
                (
                    &format!("@r2{tss_sfx}"),
                    &format!("AAAAAA{kmer}CCAATT"),
                    &"I".repeat(32),
                ),
                (
                    &format!("@r3{tss_sfx}"),
                    &format!("AAAAAA{kmer}GGTTAA"),
                    &"I".repeat(32),
                ),
                (
                    &format!("@r4{tss_sfx}"),
                    &format!("AAAAAA{short_18}GGCCAA{adapter}"),
                    &"I".repeat(6 + 18 + 6 + adapter.len()),
                ),
            ]);
            let fq_mate = write_plain_fastq(&[
                (&format!("@r1{mate_sfx}"), "CCCCCCACTGACTGACTG", &"I".repeat(18)),
                (&format!("@r2{mate_sfx}"), "CCCCCCACTGACTGACTG", &"I".repeat(18)),
                (&format!("@r3{mate_sfx}"), "TTTTTTACTGACTGACTG", &"I".repeat(18)),
                (&format!("@r4{mate_sfx}"), "TTGGCCACTGACTGACTG", &"I".repeat(18)),
            ]);

            let cfg = FlavorConfig::from_flavor(flavor).with_umi(6, 6, UmiDedupMode::Directional);
            assert!(cfg.needs_paired_mate(), "expected needs_paired_mate for {flavor:?}");

            let out = count_library_fastqs_with_options(
                &[fq_tss.path().to_path_buf()],
                Some(&[fq_mate.path().to_path_buf()]),
                20,
                &cfg,
                1,
            )
            .unwrap();
            assert_eq!(out.stats.total_reads, 4, "flavor={flavor:?}");
            assert_eq!(out.stats.kept_reads, 3, "flavor={flavor:?}");
            assert_eq!(out.stats.adapter_trimmed_reads, 1, "flavor={flavor:?}");
            assert_eq!(out.stats.too_short_reads, 1, "flavor={flavor:?}");
            assert_eq!(out.stats.filtered_reads, 0, "flavor={flavor:?}");
            assert_eq!(out.stats.effective_reads, 2, "flavor={flavor:?}");
            assert_eq!(out.counts, vec![(code, 2)], "flavor={flavor:?}");
        }
    }
}
