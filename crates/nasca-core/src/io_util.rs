use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use flate2::read::MultiGzDecoder;
use memmap2::Mmap;
use xxhash_rust::xxh64::Xxh64;

use crate::{NascaError, Result};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn next_temp_seq() -> u64 {
    TEMP_SEQ.fetch_add(1, Ordering::Relaxed)
}

pub(crate) struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub(crate) fn parent_or_dot(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

pub(crate) fn create_sibling_temp_file(
    target_path: &Path,
    suffix: &str,
) -> Result<(File, TempFileGuard)> {
    let parent = parent_or_dot(target_path);
    let pid = std::process::id();

    for _ in 0..64 {
        let seq = next_temp_seq();
        let tmp_path = parent.join(format!(".nasca_tmp_{pid}_{seq}{suffix}"));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((file, TempFileGuard::new(tmp_path))),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(NascaError::Io(e)),
        }
    }

    Err(NascaError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        format!("failed to allocate unique temporary {suffix} file"),
    )))
}

#[inline]
pub(crate) fn read_u32_le(bytes: &[u8], cursor: &mut usize) -> Result<u32> {
    let end = cursor
        .checked_add(4)
        .ok_or_else(|| NascaError::Format("offset overflow".into()))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| NascaError::Format("unexpected EOF reading u32".into()))?;
    *cursor = end;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
pub(crate) fn read_u64_le(bytes: &[u8], cursor: &mut usize) -> Result<u64> {
    let end = cursor
        .checked_add(8)
        .ok_or_else(|| NascaError::Format("offset overflow".into()))?;
    let slice = bytes
        .get(*cursor..end)
        .ok_or_else(|| NascaError::Format("unexpected EOF reading u64".into()))?;
    *cursor = end;
    Ok(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

pub(crate) fn open_auto_buf_reader(path: &Path, capacity: usize) -> Result<Box<dyn BufRead>> {
    let file = File::open(path)?;
    let mut buf_reader = BufReader::with_capacity(capacity, file);
    let magic = buf_reader.fill_buf()?;
    if magic.len() >= 2 && magic[0] == 0x1f && magic[1] == 0x8b {
        Ok(Box::new(BufReader::with_capacity(
            capacity,
            MultiGzDecoder::new(buf_reader),
        )))
    } else {
        Ok(Box::new(buf_reader))
    }
}

pub(crate) enum FastaEvent<'a> {
    StartContig(&'a str),
    SeqLine(&'a [u8]),
    EndContig(String),
}

pub(crate) fn stream_fasta(
    fasta_path: &Path,
    buf_capacity: usize,
    make_err: impl Fn(String) -> NascaError,
    mut on_event: impl FnMut(FastaEvent<'_>) -> Result<()>,
) -> Result<()> {
    let mut reader = open_auto_buf_reader(fasta_path, buf_capacity)?;
    let mut line = Vec::with_capacity(1024);
    let mut current_name: Option<String> = None;
    let mut seen_names: HashSet<String> = HashSet::new();

    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim_ascii();
        if trimmed.is_empty() {
            continue;
        }

        if let Some(header_bytes) = trimmed.strip_prefix(b">") {
            if let Some(prev_name) = current_name.take() {
                on_event(FastaEvent::EndContig(prev_name))?;
            }
            let header_str = std::str::from_utf8(header_bytes)
                .map_err(|_| make_err("FASTA header is not valid UTF-8".into()))?;
            let name = header_str.split_whitespace().next().unwrap_or("");
            if name.is_empty() {
                return Err(make_err(format!(
                    "empty contig name in FASTA header: {}",
                    fasta_path.display()
                )));
            }
            if !seen_names.insert(name.to_string()) {
                return Err(make_err(format!(
                    "duplicate contig name '{name}' in FASTA: {}",
                    fasta_path.display()
                )));
            }
            on_event(FastaEvent::StartContig(name))?;
            current_name = Some(name.to_string());
            continue;
        }

        if current_name.is_none() {
            return Err(make_err(format!(
                "FASTA sequence data encountered before header line: {}",
                fasta_path.display()
            )));
        }

        on_event(FastaEvent::SeqLine(trimmed))?;
    }

    let Some(last_name) = current_name else {
        return Err(make_err(format!(
            "FASTA file contains no contigs: {}",
            fasta_path.display()
        )));
    };
    on_event(FastaEvent::EndContig(last_name))?;
    Ok(())
}

pub(crate) fn hash_file_prefix_xxh64(file: &mut File, len: u64, buf_size: usize) -> Result<u64> {
    assert!(buf_size > 0, "buf_size must be > 0");
    file.seek(SeekFrom::Start(0))?;
    let mut hasher = Xxh64::new(0);
    let mut reader = BufReader::with_capacity(buf_size, &*file);
    let mut buf = vec![0u8; buf_size];
    let mut remaining = len;
    while remaining > 0 {
        let to_read = usize::try_from(remaining)
            .unwrap_or(usize::MAX)
            .min(buf.len());
        reader.read_exact(&mut buf[..to_read])?;
        hasher.update(&buf[..to_read]);
        remaining -= to_read as u64;
    }
    Ok(hasher.digest())
}

pub(crate) fn finalize_hashed_temp_file(
    writer: BufWriter<File>,
    header_bytes: &[u8],
    payload_end: u64,
    hash_buf_bytes: usize,
    mut temp_guard: TempFileGuard,
    target_path: &Path,
) -> Result<u64> {
    let mut file = writer
        .into_inner()
        .map_err(|e| NascaError::Io(e.into_error()))?;
    file.seek(SeekFrom::Start(0))?;
    file.write_all(header_bytes)?;
    file.flush()?;

    let checksum_xxh64 = hash_file_prefix_xxh64(&mut file, payload_end, hash_buf_bytes)?;

    file.seek(SeekFrom::Start(payload_end))?;
    file.write_all(&checksum_xxh64.to_le_bytes())?;
    file.sync_all()?;
    drop(file);

    fs::rename(temp_guard.path(), target_path)?;
    temp_guard.disarm();

    Ok(checksum_xxh64)
}

pub(crate) fn mmap_file_min_len(path: &Path, min_len: usize, format_label: &str) -> Result<Mmap> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < min_len as u64 {
        return Err(NascaError::Format(format!(
            "file too short ({file_len} bytes) for {format_label} header and checksum"
        )));
    }

    // SAFETY: `{format_label}` files are immutable once atomically renamed into place.
    let mmap = unsafe { Mmap::map(&file)? };
    if mmap.len() < min_len {
        return Err(NascaError::Format(format!(
            "mapped {format_label} file truncated"
        )));
    }
    Ok(mmap)
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use tempfile::NamedTempFile;

    use super::*;

    #[test]
    #[should_panic(expected = "buf_size must be > 0")]
    fn hash_file_prefix_xxh64_rejects_zero_buf_size() {
        let mut tmp = NamedTempFile::new().unwrap();
        tmp.write_all(b"ACGT").unwrap();
        let _ = hash_file_prefix_xxh64(tmp.as_file_mut(), 4, 0);
    }
}
