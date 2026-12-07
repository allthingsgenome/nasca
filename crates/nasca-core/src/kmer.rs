use crate::{NascaError, Result};

pub const MIN_K: u8 = 16;
pub const MAX_K: u8 = 32;
pub const DEFAULT_K: u8 = 20;

/// 2-bit base lookup table (`A/a=0, C/c=1, G/g=2, T/t=3`, all other bytes `0xFF`).
pub(crate) const BASE_LUT: [u8; 256] = {
    let mut lut = [0xFFu8; 256];
    lut[b'A' as usize] = 0;
    lut[b'a' as usize] = 0;
    lut[b'C' as usize] = 1;
    lut[b'c' as usize] = 1;
    lut[b'G' as usize] = 2;
    lut[b'g' as usize] = 2;
    lut[b'T' as usize] = 3;
    lut[b't' as usize] = 3;
    lut
};

/// Rolling 2-bit forward and reverse-complement *k*-mer encoder over ASCII DNA bases.
pub(crate) struct RollingKmer {
    k: usize,
    k_mask: u64,
    rev_shift: u32,
    valid_run: usize,
    fwd: u64,
    rev: u64,
}

impl RollingKmer {
    #[inline]
    pub(crate) fn new(k: u8) -> Self {
        debug_assert!((1..=MAX_K).contains(&k));
        let k_u32 = u32::from(k);
        Self {
            k: k as usize,
            k_mask: u64::MAX >> (64 - 2 * k_u32),
            rev_shift: 2 * (k_u32 - 1),
            valid_run: 0,
            fwd: 0,
            rev: 0,
        }
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        self.valid_run = 0;
        self.fwd = 0;
        self.rev = 0;
    }

    #[inline]
    pub(crate) fn push(&mut self, byte: u8) -> Option<(u64, u64)> {
        let bits = BASE_LUT[byte as usize];
        if bits == 0xFF {
            self.valid_run = 0;
            self.fwd = 0;
            self.rev = 0;
            return None;
        }
        let b = bits as u64;
        self.fwd = ((self.fwd << 2) | b) & self.k_mask;
        self.rev = (self.rev >> 2) | ((b ^ 0b11) << self.rev_shift);
        self.valid_run += 1;
        if self.valid_run >= self.k {
            Some((self.fwd, self.rev))
        } else {
            None
        }
    }
}

/// Validate that `k` is within `[MIN_K, MAX_K]`.
pub fn validate_k(k: u8) -> Result<()> {
    if (MIN_K..=MAX_K).contains(&k) {
        Ok(())
    } else {
        Err(NascaError::InvalidK(format!(
            "k={k} out of valid range [{MIN_K}, {MAX_K}]"
        )))
    }
}

/// Encode the first `k` bases of `seq` into an MSB-first 2-bit `u64` (`A=0, C=1, G=2, T=3`).
///
/// Returns `None` if `k == 0`, `k > MAX_K`, `seq.len() < k as usize`, or any base in `seq[..k]`
/// is not A/C/G/T (case-insensitive).
pub fn encode_kmer(seq: &[u8], k: u8) -> Option<u64> {
    if k == 0 || k > MAX_K || seq.len() < k as usize {
        return None;
    }
    let mut code: u64 = 0;
    for &b in &seq[..k as usize] {
        let bits = BASE_LUT[b as usize];
        if bits == 0xFF {
            return None;
        }
        code = (code << 2) | (bits as u64);
    }
    Some(code)
}

/// Decode a 2-bit MSB-first `u64` `k`-mer code into uppercase ASCII bases.
#[cfg(test)]
pub(crate) fn decode_kmer(code: u64, k: u8) -> Vec<u8> {
    const BASES: [u8; 4] = *b"ACGT";
    assert!(k <= MAX_K, "k={k} exceeds MAX_K={MAX_K}");
    let mut out = Vec::with_capacity(k as usize);
    for i in 0..k {
        let shift = 2 * (k - 1 - i);
        let idx = ((code >> shift) & 0b11) as usize;
        out.push(BASES[idx]);
    }
    out
}

/// Return the reverse-complement of a 2-bit encoded `k`-mer.
///
/// # Panics
///
/// Panics if `k > MAX_K` (`32`).
pub fn revcomp_kmer(code: u64, k: u8) -> u64 {
    assert!(k <= MAX_K, "k={k} exceeds MAX_K={MAX_K}");
    if k == 0 {
        return 0;
    }
    // Complement all bits, reverse 2-bit pairs within each byte, then reverse bytes.
    let comp = !code;
    let swap_pairs = ((comp & 0x3333_3333_3333_3333) << 2) | ((comp >> 2) & 0x3333_3333_3333_3333);
    let swap_nibbles =
        ((swap_pairs & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((swap_pairs >> 4) & 0x0F0F_0F0F_0F0F_0F0F);
    let rev = swap_nibbles.swap_bytes();
    rev >> (64 - 2 * k)
}

/// Return the uppercase reverse-complement of a DNA sequence, preserving `N` as `N`.
#[cfg(test)]
pub(crate) fn revcomp_seq(seq: &[u8]) -> Vec<u8> {
    seq.iter()
        .rev()
        .map(|&b| match b {
            b'A' | b'a' => b'T',
            b'C' | b'c' => b'G',
            b'G' | b'g' => b'C',
            b'T' | b't' => b'A',
            _ => b'N',
        })
        .collect()
}

/// Return `true` if all `k` bases of `code` are identical.
///
/// # Panics
///
/// Panics if `k > MAX_K` (`32`).
pub fn is_homopolymer(code: u64, k: u8) -> bool {
    assert!(k <= MAX_K, "k={k} exceeds MAX_K={MAX_K}");
    if k == 0 {
        return false;
    }
    let mask = u64::MAX >> (64 - 2 * k);
    let base = code & 0b11;
    let expected = (0x5555_5555_5555_5555u64 * base) & mask;
    code == expected
}

/// Compute the NCBI DUST triplet-frequency complexity score over `seq`.
///
/// Counts occurrences `c_i` of all 64 ACGT 3-mers across `seq` and returns
/// `sum(c_i * (c_i - 1)) / (2 * (L - 3))`, or `0.0` when `seq.len() < 4`.
pub fn dust_score(seq: &[u8]) -> f64 {
    let len = seq.len();
    if len < 4 {
        return 0.0;
    }
    let mut counts = [0u32; 64];
    let mut triplet: usize = 0;
    let mut valid_run: usize = 0;
    for &b in seq {
        let bits = BASE_LUT[b as usize];
        if bits == 0xFF {
            valid_run = 0;
            continue;
        }
        triplet = ((triplet << 2) | (bits as usize)) & 0x3F;
        valid_run += 1;
        if valid_run >= 3 {
            counts[triplet] += 1;
        }
    }
    let sum: u64 = counts
        .iter()
        .map(|&c| {
            let c = c as u64;
            c * c.saturating_sub(1)
        })
        .sum();
    (sum as f64) / (2.0 * (len - 3) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_decode_roundtrip_and_lex_order() {
        let a = encode_kmer(b"AAAAAAAAAAAAAAAAAAAA", 20).unwrap();
        let b = encode_kmer(b"AAAAAAAAAAAAAAAAAAAC", 20).unwrap();
        let c = encode_kmer(b"ACGTACGTACGTACGTACGT", 20).unwrap();
        let d = encode_kmer(b"tttttttttttttttttttt", 20).unwrap();
        assert!(a < b && b < c && c < d);
        assert_eq!(decode_kmer(c, 20), b"ACGTACGTACGTACGTACGT");
        assert!(encode_kmer(b"ACGTNACGTACGTACGTACG", 20).is_none());
        assert!(encode_kmer(b"ACGT", 20).is_none());
    }

    #[test]
    fn revcomp_and_homopolymer_and_dust() {
        let fwd = encode_kmer(b"AACCGGTTAACCGGTTAACG", 20).unwrap();
        let rc = revcomp_kmer(fwd, 20);
        assert_eq!(decode_kmer(rc, 20), b"CGTTAACCGGTTAACCGGTT");
        assert_eq!(revcomp_seq(b"ACGtn"), b"naCGT".to_ascii_uppercase());
        assert!(is_homopolymer(
            encode_kmer(b"GGGGGGGGGGGGGGGGGGGG", 20).unwrap(),
            20
        ));
        assert!(!is_homopolymer(
            encode_kmer(b"GGGGGGGGGGGGGGGGGGGA", 20).unwrap(),
            20
        ));
        assert!(dust_score(b"ACACACACACACACACACAC") > 4.0);
        assert!(dust_score(b"AGTCGTACGATCGTAGCTGA") < 1.5);
    }

    #[test]
    fn validate_k_bounds() {
        assert!(validate_k(15).is_err());
        assert!(validate_k(16).is_ok());
        assert!(validate_k(20).is_ok());
        assert!(validate_k(32).is_ok());
        assert!(validate_k(33).is_err());
    }

    #[test]
    fn k32_no_overflow() {
        let seq_a = b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        let seq_t = b"TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT";
        let seq_mix = b"ACGTACGTACGTACGTACGTACGTACGTACGT";
        let code_a = encode_kmer(seq_a, 32).unwrap();
        let code_t = encode_kmer(seq_t, 32).unwrap();
        let code_mix = encode_kmer(seq_mix, 32).unwrap();
        assert_eq!(code_a, 0);
        assert_eq!(code_t, u64::MAX);
        assert_eq!(decode_kmer(code_a, 32), seq_a);
        assert_eq!(decode_kmer(code_t, 32), seq_t);
        assert_eq!(decode_kmer(code_mix, 32), seq_mix);
        assert_eq!(decode_kmer(revcomp_kmer(code_mix, 32), 32), seq_mix);
        assert_eq!(revcomp_kmer(code_a, 32), code_t);
        assert!(is_homopolymer(code_a, 32));
        assert!(is_homopolymer(code_t, 32));
        assert!(is_homopolymer(
            encode_kmer(b"CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC", 32).unwrap(),
            32
        ));
        assert!(is_homopolymer(
            encode_kmer(b"GGGGGGGGGGGGGGGGGGGGGGGGGGGGGGGG", 32).unwrap(),
            32
        ));
        assert!(!is_homopolymer(code_mix, 32));
        assert!(!is_homopolymer(
            encode_kmer(b"TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTA", 32).unwrap(),
            32
        ));
    }

    #[test]
    fn dust_edge_cases() {
        assert_eq!(dust_score(b""), 0.0);
        assert_eq!(dust_score(b"ACG"), 0.0);
        assert_eq!(dust_score(b"NNNNNNNNNN"), 0.0);
        assert!((dust_score(b"AAAA") - 1.0).abs() < 1e-12);
    }

    #[test]
    fn k16_and_out_of_range_k() {
        let seq16 = b"ACGTACGTACGTACGT";
        let code16 = encode_kmer(seq16, 16).unwrap();
        assert_eq!(decode_kmer(code16, 16), seq16);
        assert_eq!(decode_kmer(revcomp_kmer(code16, 16), 16), seq16);
        assert!(is_homopolymer(
            encode_kmer(b"CCCCCCCCCCCCCCCC", 16).unwrap(),
            16
        ));
        assert!(!is_homopolymer(code16, 16));

        assert!(encode_kmer(b"ACGT", 0).is_none());
        assert!(encode_kmer(b"ACGTACGTACGTACGTACGTACGTACGTACGTAC", 33).is_none());
        assert_eq!(revcomp_kmer(0, 0), 0);
        assert!(!is_homopolymer(0, 0));
    }

    #[test]
    fn rolling_kmer_matches_direct_encode_and_revcomp() {
        let seq = b"acgtACGTTGCATGCAATGCATGCNccggAATTCCGGTTAACCGGTTAACCGGTTAA";
        for k in [16u8, 20u8, 32u8] {
            let k_usize = k as usize;
            let mut rolling = RollingKmer::new(k);
            for (i, &b) in seq.iter().enumerate() {
                let got = rolling.push(b);
                let expected = if i + 1 >= k_usize {
                    encode_kmer(&seq[i + 1 - k_usize..=i], k).map(|fwd| (fwd, revcomp_kmer(fwd, k)))
                } else {
                    None
                };
                assert_eq!(got, expected, "mismatch at k={k} pos={i}");
            }
            rolling.reset();
            assert_eq!(rolling.push(b'A'), None);
        }
    }
}
