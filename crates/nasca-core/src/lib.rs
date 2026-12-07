pub mod chunk;
pub mod compact;
pub mod engine;
pub mod flavor;
pub(crate) mod io_util;
pub mod kmer;
pub mod mappability;
pub mod query;

use thiserror::Error;

/// Errors returned by `nasca-core`.
#[derive(Debug, Error)]
pub enum NascaError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid k-mer length: {0}")]
    InvalidK(String),

    #[error("invalid binary format: {0}")]
    Format(String),

    #[error("checksum mismatch: expected {expected:#018x}, actual {actual:#018x}")]
    ChecksumMismatch { expected: u64, actual: u64 },

    #[error("contig mismatch: {0}")]
    ContigMismatch(String),

    #[error("invalid index flavor: {0}")]
    InvalidFlavor(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),
}

pub type Result<T> = std::result::Result<T, NascaError>;
