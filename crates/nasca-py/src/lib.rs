use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyString};

use nasca_core::chunk::{ChunkMeta, ChunkReader};
use nasca_core::engine::{ChunkSpec, QueryEngine as CoreQueryEngine, QueryLane};
use nasca_core::flavor::{
    AssayFlavor, FlavorConfig, LibraryQcStats, UmiDedupMode, MAX_TOTAL_UMI_LEN,
};
use nasca_core::kmer::{validate_k, DEFAULT_K, MAX_K, MIN_K};
use nasca_core::mappability::{MappabilityReader, NmapHeader};
use nasca_core::query::{
    apply_softmask_to_locus, ActiveLibrary, AggregateOutput, BedInterval, ProfilePoint, QueryLocus,
    QueryOptions,
};
use nasca_core::NascaError;

fn to_py_err(err: NascaError) -> PyErr {
    match err {
        NascaError::InvalidK(_)
        | NascaError::InvalidInput(_)
        | NascaError::InvalidFlavor(_)
        | NascaError::ContigMismatch(_) => PyValueError::new_err(err.to_string()),
        NascaError::Io(e) => PyErr::from(e),
        NascaError::Format(_) | NascaError::ChecksumMismatch { .. } => {
            PyRuntimeError::new_err(err.to_string())
        }
    }
}

/// Integer extractor that rejects Python `bool` (`isinstance(True, int) == True`).
#[derive(Clone, Copy, Debug)]
struct StrictInt(i64);

impl<'py> FromPyObject<'py> for StrictInt {
    fn extract_bound(ob: &Bound<'py, PyAny>) -> PyResult<Self> {
        if ob.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(
                "boolean value is not valid for integer parameter",
            ));
        }
        Ok(Self(ob.extract::<i64>()?))
    }
}

fn extract_strict_f64(ob: &Bound<'_, PyAny>, label: &str) -> PyResult<f64> {
    if ob.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{label} must be a number, not bool"
        )));
    }
    ob.extract::<f64>()
}

fn extract_strict_u64(ob: &Bound<'_, PyAny>, label: &str) -> PyResult<u64> {
    if ob.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{label} must be a non-negative integer, not bool"
        )));
    }
    ob.extract::<u64>()
        .map_err(|_| PyValueError::new_err(format!("{label} must be an integer in 0..=u64::MAX")))
}

fn parse_k(k: StrictInt) -> PyResult<u8> {
    let k = k.0;
    let k_u8 = u8::try_from(k).map_err(|_| {
        to_py_err(NascaError::InvalidK(format!(
            "k={k} out of valid range [{MIN_K}, {MAX_K}]"
        )))
    })?;
    validate_k(k_u8).map_err(to_py_err)?;
    Ok(k_u8)
}

fn parse_umi_len(val: StrictInt, label: &str) -> PyResult<u8> {
    let v = val.0;
    let v_u8 = u8::try_from(v).map_err(|_| {
        PyValueError::new_err(format!(
            "{label} must be in 0..={MAX_TOTAL_UMI_LEN}, got {v}"
        ))
    })?;
    if v_u8 > MAX_TOTAL_UMI_LEN {
        return Err(PyValueError::new_err(format!(
            "{label} must be in 0..={MAX_TOTAL_UMI_LEN}, got {v}"
        )));
    }
    Ok(v_u8)
}

fn parse_nonneg_u32(val: StrictInt, label: &str) -> PyResult<u32> {
    let val = val.0;
    u32::try_from(val)
        .map_err(|_| PyValueError::new_err(format!("{label} must be in 0..=u32::MAX, got {val}")))
}

fn parse_positive_u32(val: StrictInt, label: &str) -> PyResult<u32> {
    let val = val.0;
    if val < 1 {
        return Err(PyValueError::new_err(format!(
            "{label} must be an integer >= 1, got {val}"
        )));
    }
    u32::try_from(val)
        .map_err(|_| PyValueError::new_err(format!("{label} must be in 1..=u32::MAX, got {val}")))
}

fn parse_nonneg_u64(val: StrictInt, label: &str) -> PyResult<u64> {
    let val = val.0;
    u64::try_from(val)
        .map_err(|_| PyValueError::new_err(format!("{label} must be >= 0, got {val}")))
}

fn parse_nonneg_usize(val: StrictInt, label: &str) -> PyResult<usize> {
    let val = val.0;
    usize::try_from(val)
        .map_err(|_| PyValueError::new_err(format!("{label} must be >= 0, got {val}")))
}

fn map_le_bytes_to_pybytes<'py, T, const N: usize>(
    py: Python<'py>,
    items: &[T],
    mut f: impl FnMut(&T) -> [u8; N],
) -> PyResult<Bound<'py, PyBytes>> {
    let n_bytes = items
        .len()
        .checked_mul(N)
        .ok_or_else(|| PyRuntimeError::new_err("buffer size overflow"))?;
    PyBytes::new_with(py, n_bytes, |buf| {
        for (dst, item) in buf.as_chunks_mut::<N>().0.iter_mut().zip(items.iter()) {
            *dst = f(item);
        }
        Ok(())
    })
}

fn map_u32_to_pybytes<'py, T>(
    py: Python<'py>,
    items: &[T],
    mut f: impl FnMut(&T) -> u32,
) -> PyResult<Bound<'py, PyBytes>> {
    map_le_bytes_to_pybytes(py, items, |item| f(item).to_le_bytes())
}

fn map_u16_to_pybytes<'py, T>(
    py: Python<'py>,
    items: &[T],
    mut f: impl FnMut(&T) -> u16,
) -> PyResult<Bound<'py, PyBytes>> {
    map_le_bytes_to_pybytes(py, items, |item| f(item).to_le_bytes())
}

fn map_u8_to_pybytes<'py, T>(
    py: Python<'py>,
    items: &[T],
    mut f: impl FnMut(&T) -> u8,
) -> PyResult<Bound<'py, PyBytes>> {
    map_le_bytes_to_pybytes(py, items, |item| [f(item)])
}

fn u32_slice_to_pybytes<'py>(py: Python<'py>, vals: &[u32]) -> PyResult<Bound<'py, PyBytes>> {
    map_u32_to_pybytes(py, vals, |&v| v)
}

fn u64_slice_to_pybytes<'py>(py: Python<'py>, vals: &[u64]) -> PyResult<Bound<'py, PyBytes>> {
    map_le_bytes_to_pybytes(py, vals, |&v| v.to_le_bytes())
}

fn chunk_meta_to_pydict<'py>(py: Python<'py>, meta: &ChunkMeta) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("version", meta.header.version)?;
    d.set_item("k", meta.header.k)?;
    d.set_item("block_size", meta.header.block_size)?;
    d.set_item("posting_block_size", meta.header.posting_block_size)?;
    d.set_item("page_size", meta.header.page_size)?;
    d.set_item("n_kmers", meta.header.n_kmers)?;
    d.set_item("n_postings", meta.header.n_postings)?;
    d.set_item("n_libraries", meta.header.n_libraries)?;
    d.set_item("flags", meta.header.flags)?;
    d.set_item("footer_offset", meta.header.footer_offset)?;
    d.set_item("library_ids", &meta.library_ids)?;
    d.set_item("checksum_xxh64", meta.checksum_xxh64)?;
    d.set_item("file_bytes", meta.file_bytes)?;
    Ok(d)
}

fn nmap_header_to_pydict<'py>(py: Python<'py>, hdr: &NmapHeader) -> PyResult<Bound<'py, PyDict>> {
    let mut contig_dicts = Vec::with_capacity(hdr.contigs.len());
    for c in &hdr.contigs {
        let cd = PyDict::new(py);
        cd.set_item("name", &c.name)?;
        cd.set_item("length", c.length)?;
        cd.set_item("bit_offset", c.bit_offset)?;
        contig_dicts.push(cd);
    }
    let d = PyDict::new(py);
    d.set_item("version", hdr.version)?;
    d.set_item("k", hdr.k)?;
    d.set_item("contigs", contig_dicts)?;
    d.set_item("contig_digest_xxh64", hdr.contig_digest_xxh64)?;
    d.set_item("total_bases", hdr.total_bases)?;
    d.set_item("unique_plus", hdr.unique_plus)?;
    d.set_item("unique_minus", hdr.unique_minus)?;
    Ok(d)
}

fn aggregate_output_to_pydict<'py>(
    py: Python<'py>,
    out: &AggregateOutput,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("plus_rows", u32_slice_to_pybytes(py, &out.plus.rows)?)?;
    d.set_item("plus_cols", u32_slice_to_pybytes(py, &out.plus.cols)?)?;
    d.set_item("plus_vals", u32_slice_to_pybytes(py, &out.plus.vals)?)?;
    d.set_item("minus_rows", u32_slice_to_pybytes(py, &out.minus.rows)?)?;
    d.set_item("minus_cols", u32_slice_to_pybytes(py, &out.minus.cols)?)?;
    d.set_item("minus_vals", u32_slice_to_pybytes(py, &out.minus.vals)?)?;
    d.set_item("total_rows", u32_slice_to_pybytes(py, &out.total.rows)?)?;
    d.set_item("total_cols", u32_slice_to_pybytes(py, &out.total.cols)?)?;
    d.set_item("total_vals", u32_slice_to_pybytes(py, &out.total.vals)?)?;
    d.set_item(
        "locus_len",
        map_u32_to_pybytes(py, &out.diags, |diag| diag.locus_len)?,
    )?;
    d.set_item(
        "n_kmers_total",
        map_u32_to_pybytes(py, &out.diags, |diag| diag.n_kmers_total)?,
    )?;
    d.set_item(
        "n_kmers_masked",
        map_u32_to_pybytes(py, &out.diags, |diag| diag.n_kmers_masked)?,
    )?;
    d.set_item(
        "n_kmers_hit_any",
        map_u32_to_pybytes(py, &out.diags, |diag| diag.n_kmers_hit_any)?,
    )?;
    Ok(d)
}

fn profile_points_to_pydict<'py>(
    py: Python<'py>,
    points: &[ProfilePoint],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "locus_idx",
        map_u32_to_pybytes(py, points, |p| p.locus_idx)?,
    )?;
    d.set_item("pos", map_u32_to_pybytes(py, points, |p| p.pos)?)?;
    d.set_item(
        "library_idx",
        map_u32_to_pybytes(py, points, |p| p.library_idx)?,
    )?;
    d.set_item(
        "plus_count",
        map_u32_to_pybytes(py, points, |p| p.plus_count)?,
    )?;
    d.set_item(
        "minus_count",
        map_u32_to_pybytes(py, points, |p| p.minus_count)?,
    )?;
    d.set_item(
        "locus_multiplicity_plus",
        map_u16_to_pybytes(py, points, |p| p.locus_multiplicity_plus)?,
    )?;
    d.set_item(
        "locus_multiplicity_minus",
        map_u16_to_pybytes(py, points, |p| p.locus_multiplicity_minus)?,
    )?;
    d.set_item(
        "is_masked_plus",
        map_u8_to_pybytes(py, points, |p| u8::from(p.is_masked_plus))?,
    )?;
    d.set_item(
        "is_masked_minus",
        map_u8_to_pybytes(py, points, |p| u8::from(p.is_masked_minus))?,
    )?;
    Ok(d)
}

/// Return default layout, mate, orientation, adapter, UMI, and trimming parameters for an assay flavor.
#[pyfunction]
fn flavor_defaults<'py>(py: Python<'py>, flavor: &str) -> PyResult<Bound<'py, PyDict>> {
    let parsed: AssayFlavor = flavor.parse().map_err(to_py_err)?;
    let cfg = FlavorConfig::from_flavor(parsed);
    let adapter_seq = String::from_utf8(cfg.adapter_prefix)
        .map_err(|_| PyRuntimeError::new_err("default flavor adapter is not valid UTF-8"))?;
    let candidate_adapters: Vec<String> = cfg
        .candidate_adapters
        .into_iter()
        .map(|bytes| {
            String::from_utf8(bytes)
                .map_err(|_| PyRuntimeError::new_err("candidate flavor adapter is not valid UTF-8"))
        })
        .collect::<PyResult<_>>()?;
    let d = PyDict::new(py);
    d.set_item("flavor", parsed.as_str())?;
    d.set_item("layout", cfg.layout.as_str())?;
    d.set_item("tss_mate", cfg.tss_mate.as_str())?;
    d.set_item("orientation", cfg.orientation.as_str())?;
    d.set_item("adapter_seq", adapter_seq)?;
    d.set_item("candidate_adapters", candidate_adapters)?;
    d.set_item("umi_len", cfg.umi_len)?;
    d.set_item("umi_3p_len", cfg.umi_3p_len)?;
    d.set_item("umi_dedup", cfg.umi_dedup.as_str())?;
    d.set_item("min_adapter_overlap", cfg.min_adapter_overlap)?;
    d.set_item("max_adapter_mismatches", cfg.max_adapter_mismatches)?;
    Ok(d)
}

type SharedCounts = Arc<Vec<(u64, u32)>>;

/// Opaque Rust handle storing sorted 5'-anchored `(kmer, count)` pairs and QC stats.
#[pyclass]
pub struct CountedLibrary {
    counts: SharedCounts,
    k: u8,
    flavor: String,
    layout: String,
    tss_mate: String,
    orientation: String,
    adapter_seq: String,
    umi_len: u8,
    umi_3p_len: u8,
    umi_dedup: String,
    stats: LibraryQcStats,
}

#[pymethods]
impl CountedLibrary {
    #[getter]
    fn k(&self) -> u8 {
        self.k
    }

    #[getter]
    fn flavor(&self) -> &str {
        &self.flavor
    }

    #[getter]
    fn layout(&self) -> &str {
        &self.layout
    }

    #[getter]
    fn tss_mate(&self) -> &str {
        &self.tss_mate
    }

    #[getter]
    fn orientation(&self) -> &str {
        &self.orientation
    }

    #[getter]
    fn adapter_seq(&self) -> &str {
        &self.adapter_seq
    }

    #[getter]
    fn umi_len(&self) -> u8 {
        self.umi_len
    }

    #[getter]
    fn umi_3p_len(&self) -> u8 {
        self.umi_3p_len
    }

    #[getter]
    fn umi_dedup(&self) -> &str {
        &self.umi_dedup
    }

    fn qc_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("total_reads", self.stats.total_reads)?;
        d.set_item("kept_reads", self.stats.kept_reads)?;
        d.set_item("effective_reads", self.stats.effective_reads)?;
        d.set_item("adapter_trimmed_reads", self.stats.adapter_trimmed_reads)?;
        d.set_item("too_short_reads", self.stats.too_short_reads)?;
        d.set_item("filtered_reads", self.stats.filtered_reads)?;
        d.set_item("unique_kmers", self.stats.unique_kmers)?;
        d.set_item("singleton_kmers", self.stats.singleton_kmers)?;
        d.set_item("median_insert_len", self.stats.median_insert_len)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "CountedLibrary(k={}, flavor={:?}, unique_kmers={}, kept_reads={}, effective_reads={})",
            self.k,
            self.flavor,
            self.stats.unique_kmers,
            self.stats.kept_reads,
            self.stats.effective_reads
        )
    }
}

/// Stream one or more plain or gzipped FASTQ files (plus optional paired companion-mate files
/// when `umi_3p_len > 0` on paired-end flavors) and return a `CountedLibrary`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (paths, k, flavor, adapter=None, min_count=StrictInt(1), mate_paths=None, umi_len=None, umi_3p_len=None, umi_dedup=None))]
fn count_library_fastqs(
    py: Python<'_>,
    paths: Vec<PathBuf>,
    k: StrictInt,
    flavor: &str,
    adapter: Option<&str>,
    min_count: StrictInt,
    mate_paths: Option<Vec<PathBuf>>,
    umi_len: Option<StrictInt>,
    umi_3p_len: Option<StrictInt>,
    umi_dedup: Option<&str>,
) -> PyResult<CountedLibrary> {
    let k_u8 = parse_k(k)?;
    let min_count_u32 = parse_positive_u32(min_count, "min_count")?;
    let parsed_flavor: AssayFlavor = flavor.parse().map_err(to_py_err)?;
    let mut cfg = FlavorConfig::from_flavor(parsed_flavor);
    if let Some(adp) = adapter {
        cfg = cfg.with_adapter(adp.as_bytes());
    }
    if let Some(u5) = umi_len {
        cfg.umi_len = parse_umi_len(u5, "umi_len")?;
    }
    if let Some(u3) = umi_3p_len {
        cfg.umi_3p_len = parse_umi_len(u3, "umi_3p_len")?;
    }
    if let Some(mode_str) = umi_dedup {
        cfg.umi_dedup = mode_str.parse::<UmiDedupMode>().map_err(to_py_err)?;
    }

    let resolved_umi_len = cfg.umi_len;
    let resolved_umi_3p_len = cfg.umi_3p_len;
    let resolved_umi_dedup = cfg.umi_dedup.as_str().to_string();
    let layout = cfg.layout.as_str().to_string();
    let tss_mate = cfg.tss_mate.as_str().to_string();
    let orientation = cfg.orientation.as_str().to_string();

    let counted = py
        .allow_threads(|| {
            nasca_core::flavor::count_library_fastqs_with_options(
                &paths,
                mate_paths.as_deref(),
                k_u8,
                &cfg,
                min_count_u32,
            )
        })
        .map_err(to_py_err)?;
    let adapter_seq = String::from_utf8(counted.resolved_adapter)
        .map_err(|_| PyRuntimeError::new_err("resolved adapter sequence is not valid UTF-8"))?;

    Ok(CountedLibrary {
        counts: Arc::new(counted.counts),
        k: k_u8,
        flavor: parsed_flavor.as_str().to_string(),
        layout,
        tss_mate,
        orientation,
        adapter_seq,
        umi_len: resolved_umi_len,
        umi_3p_len: resolved_umi_3p_len,
        umi_dedup: resolved_umi_dedup,
        stats: counted.stats,
    })
}

/// Write an immutable `.nsc` chunk from `(library_id, CountedLibrary)` pairs without cloning counts.
#[pyfunction]
fn write_chunk<'py>(
    py: Python<'py>,
    path: PathBuf,
    k: StrictInt,
    libraries: Vec<(StrictInt, PyRef<'_, CountedLibrary>)>,
) -> PyResult<Bound<'py, PyDict>> {
    let k_u8 = parse_k(k)?;
    let mut shared_libs: Vec<(u32, SharedCounts)> = Vec::with_capacity(libraries.len());
    for (raw_lib_id, lib) in &libraries {
        let lib_id = parse_nonneg_u32(*raw_lib_id, "library_id")?;
        if lib.k != k_u8 {
            return Err(PyValueError::new_err(format!(
                "library {lib_id} has k={}, expected k={k_u8}",
                lib.k
            )));
        }
        shared_libs.push((lib_id, Arc::clone(&lib.counts)));
    }

    let meta = py
        .allow_threads(|| {
            let slices: Vec<(u32, &[(u64, u32)])> = shared_libs
                .iter()
                .map(|(id, arc)| (*id, arc.as_slice()))
                .collect();
            nasca_core::chunk::write_chunk_slices(&path, k_u8, &slices)
        })
        .map_err(to_py_err)?;

    chunk_meta_to_pydict(py, &meta)
}

/// Open a `.nsc` chunk, verify its `xxHash64` checksum, and return header + library metadata.
#[pyfunction]
fn verify_chunk(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyDict>> {
    let meta = py
        .allow_threads(|| -> nasca_core::Result<ChunkMeta> {
            let reader = ChunkReader::open(&path)?;
            reader.verify_checksum()?;
            Ok(reader.meta())
        })
        .map_err(to_py_err)?;

    chunk_meta_to_pydict(py, &meta)
}

/// Compact multiple `.nsc` chunks into one sorted chunk containing only `active_library_ids`.
#[pyfunction]
fn compact_chunks<'py>(
    py: Python<'py>,
    input_paths: Vec<PathBuf>,
    output_path: PathBuf,
    active_library_ids: Vec<StrictInt>,
    k: StrictInt,
) -> PyResult<Bound<'py, PyDict>> {
    let k_u8 = parse_k(k)?;
    let mut active_set: HashSet<u32> = HashSet::with_capacity(active_library_ids.len());
    for raw_id in active_library_ids {
        active_set.insert(parse_nonneg_u32(raw_id, "library_id")?);
    }

    let meta = py
        .allow_threads(|| {
            nasca_core::compact::compact_chunks(&input_paths, &output_path, &active_set, k_u8)
        })
        .map_err(to_py_err)?;

    chunk_meta_to_pydict(py, &meta)
}

/// Build an immutable `.nmap` genome mappability sidecar from a FASTA file.
#[pyfunction]
#[pyo3(signature = (fasta_path, k, out_path, tmp_dir=None))]
fn build_mappability<'py>(
    py: Python<'py>,
    fasta_path: PathBuf,
    k: StrictInt,
    out_path: PathBuf,
    tmp_dir: Option<PathBuf>,
) -> PyResult<Bound<'py, PyDict>> {
    let k_u8 = parse_k(k)?;
    let header = py
        .allow_threads(|| {
            nasca_core::mappability::build_mappability(
                &fasta_path,
                k_u8,
                &out_path,
                tmp_dir.as_deref(),
            )
        })
        .map_err(to_py_err)?;

    nmap_header_to_pydict(py, &header)
}

/// Memory-mapped `.nmap` mappability sidecar reader.
#[pyclass(name = "PyMappabilityReader")]
pub struct PyMappabilityReader {
    inner: Arc<MappabilityReader>,
}

#[pymethods]
impl PyMappabilityReader {
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let inner = py
            .allow_threads(|| MappabilityReader::open(&path))
            .map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn header<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        nmap_header_to_pydict(py, self.inner.header())
    }

    fn validate_contigs(&self, py: Python<'_>, contigs: Vec<(String, StrictInt)>) -> PyResult<()> {
        let mut parsed = Vec::with_capacity(contigs.len());
        for (name, len) in contigs {
            let len_u64 = parse_nonneg_u64(len, &format!("contig '{name}' length"))?;
            parsed.push((name, len_u64));
        }
        let inner = Arc::clone(&self.inner);
        py.allow_threads(move || inner.validate_contigs(&parsed))
            .map_err(to_py_err)
    }

    fn masked_positions(
        &self,
        py: Python<'_>,
        contig: &str,
        start: StrictInt,
        end: StrictInt,
        strand_plus: bool,
    ) -> PyResult<Vec<bool>> {
        let start_u64 = parse_nonneg_u64(start, "start")?;
        let end_u64 = parse_nonneg_u64(end, "end")?;
        let inner = Arc::clone(&self.inner);
        py.allow_threads(|| inner.masked_positions(contig, start_u64, end_u64, strand_plus))
            .map_err(to_py_err)
    }

    fn masked_positions_bytes<'py>(
        &self,
        py: Python<'py>,
        contig: &str,
        start: StrictInt,
        end: StrictInt,
        strand_plus: bool,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let start_u64 = parse_nonneg_u64(start, "start")?;
        let end_u64 = parse_nonneg_u64(end, "end")?;
        let inner = Arc::clone(&self.inner);
        let bytes = py
            .allow_threads(|| inner.masked_positions_bytes(contig, start_u64, end_u64, strand_plus))
            .map_err(to_py_err)?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn masked_positions_batch<'py>(
        &self,
        py: Python<'py>,
        intervals: Vec<(String, StrictInt, StrictInt, bool)>,
    ) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>)> {
        let mut parsed = Vec::with_capacity(intervals.len());
        for (contig, start, end, strand_plus) in intervals {
            let start_u64 = parse_nonneg_u64(start, "start")?;
            let end_u64 = parse_nonneg_u64(end, "end")?;
            parsed.push((contig, start_u64, end_u64, strand_plus));
        }
        let inner = Arc::clone(&self.inner);
        let (packed, offsets) = py
            .allow_threads(|| inner.masked_positions_batch(&parsed))
            .map_err(to_py_err)?;
        Ok((
            PyBytes::new(py, &packed),
            u64_slice_to_pybytes(py, &offsets)?,
        ))
    }
}

struct ColumnarLociBuffers {
    sequences: Vec<u8>,
    seq_offsets: Vec<u8>,
    plus_starts: Vec<u8>,
    plus_ends: Vec<u8>,
    minus_starts: Vec<u8>,
    minus_ends: Vec<u8>,
    strand_flags: Vec<u8>,
    plus_masks: Option<(Vec<u8>, Vec<u8>)>,
    minus_masks: Option<(Vec<u8>, Vec<u8>)>,
}

fn read_le_u64_at(bytes: &[u8], idx: usize) -> u64 {
    let off = idx * 8;
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn read_le_u32_at(bytes: &[u8], idx: usize) -> u32 {
    let off = idx * 4;
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn validate_columnar_mask_buffer(
    masks: Option<&(Vec<u8>, Vec<u8>)>,
    n_loci: usize,
    label: &str,
) -> nasca_core::Result<()> {
    let Some((m, mo)) = masks else {
        return Ok(());
    };
    if n_loci == 0 {
        if !m.is_empty() {
            return Err(NascaError::InvalidInput(format!(
                "{label}_masks must be empty when n_loci=0, got {} bytes",
                m.len()
            )));
        }
        if !mo.is_empty() && (mo.len() != 8 || read_le_u64_at(mo, 0) != 0) {
            return Err(NascaError::InvalidInput(format!(
                "{label}_mask_offsets must be empty or [0] when n_loci=0"
            )));
        }
        return Ok(());
    }
    let expected_off_bytes = (n_loci + 1) * 8;
    if mo.len() != expected_off_bytes {
        return Err(NascaError::InvalidInput(format!(
            "{label}_mask_offsets length {} != expected {expected_off_bytes}",
            mo.len()
        )));
    }
    Ok(())
}

fn slice_columnar_mask(
    masks: Option<&(Vec<u8>, Vec<u8>)>,
    locus_idx: usize,
    query_strand: bool,
    start: usize,
    end: usize,
    label: &str,
) -> nasca_core::Result<Option<Vec<bool>>> {
    let Some((m, mo)) = masks else {
        return Ok(None);
    };
    let m0 = read_le_u64_at(mo, locus_idx);
    let m1 = read_le_u64_at(mo, locus_idx + 1);
    if m0 > m1 || m1 > m.len() as u64 {
        return Err(NascaError::InvalidInput(format!(
            "locus {locus_idx}: invalid {label}_mask offset slice [{m0}, {m1}) for length {}",
            m.len()
        )));
    }
    let slice = &m[m0 as usize..m1 as usize];
    if slice.is_empty() && (!query_strand || start == end) {
        Ok(None)
    } else {
        Ok(Some(slice.iter().map(|&b| b != 0).collect()))
    }
}

fn extract_optional_mask_pair(
    masks: Option<&Bound<'_, PyBytes>>,
    mask_offsets: Option<&Bound<'_, PyBytes>>,
    label: &str,
) -> PyResult<Option<(Vec<u8>, Vec<u8>)>> {
    match (masks, mask_offsets) {
        (Some(m), Some(mo)) => Ok(Some((m.as_bytes().to_vec(), mo.as_bytes().to_vec()))),
        (None, None) => Ok(None),
        _ => Err(PyValueError::new_err(format!(
            "{label}_masks and {label}_mask_offsets must be provided together"
        ))),
    }
}

fn build_loci_from_columnar_buffers(
    bufs: &ColumnarLociBuffers,
    softmask_k: Option<u8>,
) -> nasca_core::Result<Vec<QueryLocus>> {
    if bufs.seq_offsets.is_empty() {
        if bufs.sequences.is_empty()
            && bufs.plus_starts.is_empty()
            && bufs.plus_ends.is_empty()
            && bufs.minus_starts.is_empty()
            && bufs.minus_ends.is_empty()
            && bufs.strand_flags.is_empty()
            && bufs
                .plus_masks
                .as_ref()
                .is_none_or(|(m, o)| m.is_empty() && o.is_empty())
            && bufs
                .minus_masks
                .as_ref()
                .is_none_or(|(m, o)| m.is_empty() && o.is_empty())
        {
            return Ok(Vec::new());
        }
        return Err(NascaError::InvalidInput(
            "seq_offsets must contain (n_loci + 1) * 8 bytes".into(),
        ));
    }

    if !bufs.seq_offsets.len().is_multiple_of(8) {
        return Err(NascaError::InvalidInput(format!(
            "seq_offsets length {} is not a multiple of 8",
            bufs.seq_offsets.len()
        )));
    }
    let n_loci = (bufs.seq_offsets.len() / 8) - 1;
    let u32_bytes = n_loci
        .checked_mul(4)
        .ok_or_else(|| NascaError::InvalidInput("n_loci overflow".into()))?;
    if bufs.plus_starts.len() != u32_bytes
        || bufs.plus_ends.len() != u32_bytes
        || bufs.minus_starts.len() != u32_bytes
        || bufs.minus_ends.len() != u32_bytes
        || bufs.strand_flags.len() != n_loci
    {
        return Err(NascaError::InvalidInput(format!(
            "columnar locus buffer length mismatch for n_loci={n_loci}"
        )));
    }

    validate_columnar_mask_buffer(bufs.plus_masks.as_ref(), n_loci, "plus")?;
    validate_columnar_mask_buffer(bufs.minus_masks.as_ref(), n_loci, "minus")?;

    if n_loci == 0 {
        if !bufs.sequences.is_empty() {
            return Err(NascaError::InvalidInput(format!(
                "sequences must be empty when n_loci=0, got {} bytes",
                bufs.sequences.len()
            )));
        }
        if read_le_u64_at(&bufs.seq_offsets, 0) != 0 {
            return Err(NascaError::InvalidInput(
                "seq_offsets[0] must be 0 when n_loci=0".into(),
            ));
        }
        return Ok(Vec::new());
    }

    let seq_total = bufs.sequences.len() as u64;
    let mut out = Vec::with_capacity(n_loci);
    for i in 0..n_loci {
        let s0 = read_le_u64_at(&bufs.seq_offsets, i);
        let s1 = read_le_u64_at(&bufs.seq_offsets, i + 1);
        if s0 > s1 || s1 > seq_total {
            return Err(NascaError::InvalidInput(format!(
                "locus {i}: invalid sequence offset slice [{s0}, {s1}) for total length {seq_total}"
            )));
        }
        let sequence = bufs.sequences[s0 as usize..s1 as usize].to_vec();
        let plus_start = read_le_u32_at(&bufs.plus_starts, i) as usize;
        let plus_end = read_le_u32_at(&bufs.plus_ends, i) as usize;
        let minus_start = read_le_u32_at(&bufs.minus_starts, i) as usize;
        let minus_end = read_le_u32_at(&bufs.minus_ends, i) as usize;
        let flags = bufs.strand_flags[i];
        let query_plus = (flags & 0b01) != 0;
        let query_minus = (flags & 0b10) != 0;

        let plus_masked = slice_columnar_mask(
            bufs.plus_masks.as_ref(),
            i,
            query_plus,
            plus_start,
            plus_end,
            "plus",
        )?;
        let minus_masked = slice_columnar_mask(
            bufs.minus_masks.as_ref(),
            i,
            query_minus,
            minus_start,
            minus_end,
            "minus",
        )?;

        let mut locus = QueryLocus {
            sequence,
            plus_start,
            plus_end,
            minus_start,
            minus_end,
            plus_masked,
            minus_masked,
            query_plus,
            query_minus,
        };
        if let Some(k) = softmask_k {
            apply_softmask_to_locus(&mut locus, k)?;
        }
        out.push(locus);
    }

    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn extract_columnar_buffers(
    sequences: &Bound<'_, PyBytes>,
    seq_offsets: &Bound<'_, PyBytes>,
    plus_starts: &Bound<'_, PyBytes>,
    plus_ends: &Bound<'_, PyBytes>,
    minus_starts: &Bound<'_, PyBytes>,
    minus_ends: &Bound<'_, PyBytes>,
    strand_flags: &Bound<'_, PyBytes>,
    plus_masks: Option<&Bound<'_, PyBytes>>,
    plus_mask_offsets: Option<&Bound<'_, PyBytes>>,
    minus_masks: Option<&Bound<'_, PyBytes>>,
    minus_mask_offsets: Option<&Bound<'_, PyBytes>>,
) -> PyResult<ColumnarLociBuffers> {
    let plus_masks_pair = extract_optional_mask_pair(plus_masks, plus_mask_offsets, "plus")?;
    let minus_masks_pair = extract_optional_mask_pair(minus_masks, minus_mask_offsets, "minus")?;

    Ok(ColumnarLociBuffers {
        sequences: sequences.as_bytes().to_vec(),
        seq_offsets: seq_offsets.as_bytes().to_vec(),
        plus_starts: plus_starts.as_bytes().to_vec(),
        plus_ends: plus_ends.as_bytes().to_vec(),
        minus_starts: minus_starts.as_bytes().to_vec(),
        minus_ends: minus_ends.as_bytes().to_vec(),
        strand_flags: strand_flags.as_bytes().to_vec(),
        plus_masks: plus_masks_pair,
        minus_masks: minus_masks_pair,
    })
}

/// Opaque Rust batch of prepared [`QueryLocus`] values for zero-marshal queries.
#[pyclass]
pub struct PreparedLoci {
    loci: Arc<Vec<QueryLocus>>,
    softmask_k: Option<u8>,
}

#[pymethods]
impl PreparedLoci {
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        sequences,
        seq_offsets,
        plus_starts,
        plus_ends,
        minus_starts,
        minus_ends,
        strand_flags,
        plus_masks=None,
        plus_mask_offsets=None,
        minus_masks=None,
        minus_mask_offsets=None,
        mask_softmasked=false,
        k=None,
    ))]
    fn from_columnar(
        py: Python<'_>,
        sequences: &Bound<'_, PyBytes>,
        seq_offsets: &Bound<'_, PyBytes>,
        plus_starts: &Bound<'_, PyBytes>,
        plus_ends: &Bound<'_, PyBytes>,
        minus_starts: &Bound<'_, PyBytes>,
        minus_ends: &Bound<'_, PyBytes>,
        strand_flags: &Bound<'_, PyBytes>,
        plus_masks: Option<&Bound<'_, PyBytes>>,
        plus_mask_offsets: Option<&Bound<'_, PyBytes>>,
        minus_masks: Option<&Bound<'_, PyBytes>>,
        minus_mask_offsets: Option<&Bound<'_, PyBytes>>,
        mask_softmasked: bool,
        k: Option<StrictInt>,
    ) -> PyResult<Self> {
        let softmask_k = if mask_softmasked {
            let raw_k =
                k.ok_or_else(|| PyValueError::new_err("k is required when mask_softmasked=True"))?;
            Some(parse_k(raw_k)?)
        } else {
            if let Some(raw_k) = k {
                let _ = parse_k(raw_k)?;
            }
            None
        };

        let bufs = extract_columnar_buffers(
            sequences,
            seq_offsets,
            plus_starts,
            plus_ends,
            minus_starts,
            minus_ends,
            strand_flags,
            plus_masks,
            plus_mask_offsets,
            minus_masks,
            minus_mask_offsets,
        )?;
        let loci = py
            .allow_threads(|| build_loci_from_columnar_buffers(&bufs, softmask_k))
            .map_err(to_py_err)?;
        Ok(Self {
            loci: Arc::new(loci),
            softmask_k,
        })
    }

    fn __len__(&self) -> usize {
        self.loci.len()
    }

    fn __repr__(&self) -> String {
        format!("PreparedLoci(n_loci={})", self.loci.len())
    }

    /// Serialize this prepared batch back into columnar little-endian `bytes` buffers suitable
    /// for wire transfer and reconstruction via [`PreparedLoci::from_columnar`].
    fn to_columnar_bytes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.loci.len();
        let total_seq_len: usize = self.loci.iter().map(|l| l.sequence.len()).sum();
        let has_plus_masks = self.loci.iter().any(|l| l.plus_masked.is_some());
        let has_minus_masks = self.loci.iter().any(|l| l.minus_masked.is_some());

        let mut sequences = Vec::with_capacity(total_seq_len);
        let mut seq_offsets = Vec::with_capacity((n + 1) * 8);
        let mut plus_starts = Vec::with_capacity(n * 4);
        let mut plus_ends = Vec::with_capacity(n * 4);
        let mut minus_starts = Vec::with_capacity(n * 4);
        let mut minus_ends = Vec::with_capacity(n * 4);
        let mut strand_flags = Vec::with_capacity(n);

        let mut plus_masks = Vec::new();
        let mut plus_mask_offsets = Vec::with_capacity(if has_plus_masks { (n + 1) * 8 } else { 0 });
        let mut minus_masks = Vec::new();
        let mut minus_mask_offsets =
            Vec::with_capacity(if has_minus_masks { (n + 1) * 8 } else { 0 });

        seq_offsets.extend_from_slice(&0u64.to_le_bytes());
        if has_plus_masks {
            plus_mask_offsets.extend_from_slice(&0u64.to_le_bytes());
        }
        if has_minus_masks {
            minus_mask_offsets.extend_from_slice(&0u64.to_le_bytes());
        }

        for locus in self.loci.iter() {
            sequences.extend_from_slice(&locus.sequence);
            seq_offsets.extend_from_slice(&(sequences.len() as u64).to_le_bytes());
            let ps = u32::try_from(locus.plus_start)
                .map_err(|_| PyValueError::new_err("plus_start exceeds u32"))?;
            let pe = u32::try_from(locus.plus_end)
                .map_err(|_| PyValueError::new_err("plus_end exceeds u32"))?;
            let ms = u32::try_from(locus.minus_start)
                .map_err(|_| PyValueError::new_err("minus_start exceeds u32"))?;
            let me = u32::try_from(locus.minus_end)
                .map_err(|_| PyValueError::new_err("minus_end exceeds u32"))?;
            plus_starts.extend_from_slice(&ps.to_le_bytes());
            plus_ends.extend_from_slice(&pe.to_le_bytes());
            minus_starts.extend_from_slice(&ms.to_le_bytes());
            minus_ends.extend_from_slice(&me.to_le_bytes());
            let flag = (u8::from(locus.query_plus)) | (u8::from(locus.query_minus) << 1);
            strand_flags.push(flag);

            if has_plus_masks {
                if let Some(mask) = &locus.plus_masked {
                    plus_masks.extend(mask.iter().map(|&b| u8::from(b)));
                } else if locus.query_plus && locus.plus_start < locus.plus_end {
                    plus_masks.resize(plus_masks.len() + (locus.plus_end - locus.plus_start), 0);
                }
                plus_mask_offsets.extend_from_slice(&(plus_masks.len() as u64).to_le_bytes());
            }
            if has_minus_masks {
                if let Some(mask) = &locus.minus_masked {
                    minus_masks.extend(mask.iter().map(|&b| u8::from(b)));
                } else if locus.query_minus && locus.minus_start < locus.minus_end {
                    minus_masks.resize(minus_masks.len() + (locus.minus_end - locus.minus_start), 0);
                }
                minus_mask_offsets.extend_from_slice(&(minus_masks.len() as u64).to_le_bytes());
            }
        }

        let dict = PyDict::new(py);
        dict.set_item("sequences", PyBytes::new(py, &sequences))?;
        dict.set_item("seq_offsets", PyBytes::new(py, &seq_offsets))?;
        dict.set_item("plus_starts", PyBytes::new(py, &plus_starts))?;
        dict.set_item("plus_ends", PyBytes::new(py, &plus_ends))?;
        dict.set_item("minus_starts", PyBytes::new(py, &minus_starts))?;
        dict.set_item("minus_ends", PyBytes::new(py, &minus_ends))?;
        dict.set_item("strand_flags", PyBytes::new(py, &strand_flags))?;
        if has_plus_masks {
            dict.set_item("plus_masks", PyBytes::new(py, &plus_masks))?;
            dict.set_item("plus_mask_offsets", PyBytes::new(py, &plus_mask_offsets))?;
        } else {
            dict.set_item("plus_masks", py.None())?;
            dict.set_item("plus_mask_offsets", py.None())?;
        }
        if has_minus_masks {
            dict.set_item("minus_masks", PyBytes::new(py, &minus_masks))?;
            dict.set_item("minus_mask_offsets", PyBytes::new(py, &minus_mask_offsets))?;
        } else {
            dict.set_item("minus_masks", py.None())?;
            dict.set_item("minus_mask_offsets", py.None())?;
        }
        Ok(dict)
    }
}

fn parse_query_lane(lane: &str) -> PyResult<QueryLane> {
    match lane {
        "interactive" => Ok(QueryLane::Interactive),
        "batch" => Ok(QueryLane::Batch),
        other => Err(PyValueError::new_err(format!(
            "invalid query lane {other:?}: expected 'interactive' or 'batch'"
        ))),
    }
}

/// Persistent thread-safe Rust query engine holding open mmap'd `.nsc` chunks across requests
/// with isolated interactive and batch Rayon thread pools and atomic chunk hot-reloading.
#[pyclass(name = "QueryEngine")]
struct PyQueryEngine {
    inner: Arc<CoreQueryEngine>,
}

#[pymethods]
impl PyQueryEngine {
    #[new]
    #[pyo3(signature = (k, interactive_threads=StrictInt(4), batch_threads=StrictInt(4), cache_blocks=StrictInt(8)))]
    fn new(
        k: StrictInt,
        interactive_threads: StrictInt,
        batch_threads: StrictInt,
        cache_blocks: StrictInt,
    ) -> PyResult<Self> {
        let k_u8 = parse_k(k)?;
        let inter = parse_nonneg_usize(interactive_threads, "interactive_threads")?;
        let batch = parse_nonneg_usize(batch_threads, "batch_threads")?;
        let cache = parse_nonneg_usize(cache_blocks, "cache_blocks")?;
        let engine = CoreQueryEngine::new(k_u8, inter, batch, cache).map_err(to_py_err)?;
        Ok(Self {
            inner: Arc::new(engine),
        })
    }

    fn chunk_count(&self) -> usize {
        self.inner.chunk_count()
    }

    fn generation(&self) -> u64 {
        self.inner.generation()
    }

    fn loaded_library_ids(&self) -> Vec<u32> {
        self.inner.loaded_library_ids()
    }

    fn has_all_libraries(&self, library_ids: Vec<StrictInt>) -> PyResult<bool> {
        let mut ids = Vec::with_capacity(library_ids.len());
        for raw in library_ids {
            ids.push(parse_nonneg_u32(raw, "library_id")?);
        }
        Ok(self.inner.has_all_libraries(&ids))
    }

    fn reload_chunks<'py>(
        &self,
        py: Python<'py>,
        specs: Vec<(PathBuf, Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let mut rust_specs = Vec::with_capacity(specs.len());
        for (path, size_obj, csum_obj) in specs {
            let file_bytes = extract_strict_u64(&size_obj, "file_bytes")?;
            let checksum_xxh64 = extract_strict_u64(&csum_obj, "checksum_xxh64")?;
            rust_specs.push(ChunkSpec {
                path,
                file_bytes,
                checksum_xxh64,
            });
        }
        let inner = Arc::clone(&self.inner);
        let stats = py
            .allow_threads(move || inner.reload_chunks(&rust_specs))
            .map_err(to_py_err)?;
        let dict = PyDict::new(py);
        dict.set_item("chunks_loaded", stats.chunks_loaded)?;
        dict.set_item("chunks_reused", stats.chunks_reused)?;
        dict.set_item("chunks_opened", stats.chunks_opened)?;
        dict.set_item("chunks_removed", stats.chunks_removed)?;
        dict.set_item("generation", stats.generation)?;
        Ok(dict)
    }

    #[pyo3(signature = (loci, libraries, options=None, lane="interactive"))]
    fn query_aggregate<'py>(
        &self,
        py: Python<'py>,
        loci: &Bound<'py, PyAny>,
        libraries: Vec<(StrictInt, StrictInt, bool)>,
        options: Option<Bound<'py, PyDict>>,
        lane: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let has_cache_override = options
            .as_ref()
            .and_then(|d| d.get_item("cache_blocks").ok().flatten())
            .is_some_and(|v| !v.is_none());
        let (rust_loci, softmask_k) = parse_loci_arg(loci)?;
        let rust_libs = parse_libraries(libraries)?;
        let mut opts = parse_query_options(options)?;
        if !has_cache_override {
            opts.cache_blocks = self.inner.default_cache_blocks();
        }
        validate_prepared_softmask_k(softmask_k, opts.k)?;
        let rust_lane = parse_query_lane(lane)?;

        let inner = Arc::clone(&self.inner);
        let out = py
            .allow_threads(move || {
                inner.query_aggregate(&rust_loci, &rust_libs, &opts, rust_lane)
            })
            .map_err(to_py_err)?;

        aggregate_output_to_pydict(py, &out)
    }

    #[pyo3(signature = (loci, libraries, options=None, lane="interactive"))]
    fn query_profile<'py>(
        &self,
        py: Python<'py>,
        loci: &Bound<'py, PyAny>,
        libraries: Vec<(StrictInt, StrictInt, bool)>,
        options: Option<Bound<'py, PyDict>>,
        lane: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let has_cache_override = options
            .as_ref()
            .and_then(|d| d.get_item("cache_blocks").ok().flatten())
            .is_some_and(|v| !v.is_none());
        let (rust_loci, softmask_k) = parse_loci_arg(loci)?;
        let rust_libs = parse_libraries(libraries)?;
        let mut opts = parse_query_options(options)?;
        if !has_cache_override {
            opts.cache_blocks = self.inner.default_cache_blocks();
        }
        validate_prepared_softmask_k(softmask_k, opts.k)?;
        let rust_lane = parse_query_lane(lane)?;

        let inner = Arc::clone(&self.inner);
        let points = py
            .allow_threads(move || inner.query_profile(&rust_loci, &rust_libs, &opts, rust_lane))
            .map_err(to_py_err)?;

        profile_points_to_pydict(py, &points)
    }
}

/// Stream a plain or gzipped FASTA file in Rust and build a [`PreparedLoci`] batch for BED
/// intervals, optionally validating contigs and applying `.nmap` and/or softmasking.
#[pyfunction]
#[pyo3(signature = (fasta_path, intervals, k, mappability_reader=None, mask_softmasked=false))]
fn extract_bed_loci_from_fasta(
    py: Python<'_>,
    fasta_path: PathBuf,
    intervals: Vec<(String, StrictInt, StrictInt, bool, bool)>,
    k: StrictInt,
    mappability_reader: Option<PyRef<'_, PyMappabilityReader>>,
    mask_softmasked: bool,
) -> PyResult<PreparedLoci> {
    let k_u8 = parse_k(k)?;
    let mut parsed = Vec::with_capacity(intervals.len());
    for (chrom, start, end, query_plus, query_minus) in intervals {
        let start_u64 = parse_nonneg_u64(start, "start")?;
        let end_u64 = parse_nonneg_u64(end, "end")?;
        if start_u64 > end_u64 {
            return Err(PyValueError::new_err(format!(
                "invalid BED interval {chrom}:{start_u64}-{end_u64}"
            )));
        }
        parsed.push(BedInterval {
            chrom,
            start: start_u64,
            end: end_u64,
            query_plus,
            query_minus,
        });
    }
    let nmap_arc = mappability_reader.map(|r| Arc::clone(&r.inner));

    let loci = py
        .allow_threads(|| {
            nasca_core::query::extract_bed_loci_from_fasta(
                &fasta_path,
                &parsed,
                k_u8,
                nmap_arc.as_deref(),
                mask_softmasked,
            )
        })
        .map_err(to_py_err)?;

    Ok(PreparedLoci {
        loci: Arc::new(loci),
        softmask_k: mask_softmasked.then_some(k_u8),
    })
}

fn extract_optional_mask(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Vec<bool>>> {
    let Some(val) = dict.get_item(key)? else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if let Ok(py_bytes) = val.downcast::<PyBytes>() {
        return Ok(Some(py_bytes.as_bytes().iter().map(|&b| b != 0).collect()));
    }
    Ok(Some(val.extract::<Vec<bool>>()?))
}

fn extract_optional_bool(dict: &Bound<'_, PyDict>, key: &str, default: bool) -> PyResult<bool> {
    match dict.get_item(key)? {
        None => Ok(default),
        Some(val) if val.is_none() => Ok(default),
        Some(val) => val.extract::<bool>(),
    }
}

fn extract_required_usize(dict: &Bound<'_, PyDict>, key: &str, idx: usize) -> PyResult<usize> {
    let val = dict.get_item(key)?.ok_or_else(|| {
        PyValueError::new_err(format!("locus {idx} missing required key '{key}'"))
    })?;
    let raw = val.extract::<StrictInt>()?;
    parse_nonneg_usize(raw, &format!("locus {idx} {key}"))
}

fn parse_loci(loci: Vec<Bound<'_, PyDict>>) -> PyResult<Vec<QueryLocus>> {
    let mut out = Vec::with_capacity(loci.len());
    for (idx, dict) in loci.iter().enumerate() {
        let seq_obj = dict.get_item("sequence")?.ok_or_else(|| {
            PyValueError::new_err(format!("locus {idx} missing required key 'sequence'"))
        })?;
        let sequence: Vec<u8> = if let Ok(py_bytes) = seq_obj.downcast::<PyBytes>() {
            py_bytes.as_bytes().to_vec()
        } else if let Ok(py_str) = seq_obj.downcast::<PyString>() {
            py_str.to_str()?.as_bytes().to_vec()
        } else {
            seq_obj.extract::<Vec<u8>>()?
        };

        let plus_start = extract_required_usize(dict, "plus_start", idx)?;
        let plus_end = extract_required_usize(dict, "plus_end", idx)?;
        let minus_start = extract_required_usize(dict, "minus_start", idx)?;
        let minus_end = extract_required_usize(dict, "minus_end", idx)?;
        let plus_masked = extract_optional_mask(dict, "plus_masked")?;
        let minus_masked = extract_optional_mask(dict, "minus_masked")?;
        let query_plus = extract_optional_bool(dict, "query_plus", true)?;
        let query_minus = extract_optional_bool(dict, "query_minus", true)?;

        out.push(QueryLocus {
            sequence,
            plus_start,
            plus_end,
            minus_start,
            minus_end,
            plus_masked,
            minus_masked,
            query_plus,
            query_minus,
        });
    }
    Ok(out)
}

fn parse_loci_arg(loci: &Bound<'_, PyAny>) -> PyResult<(Arc<Vec<QueryLocus>>, Option<u8>)> {
    if let Ok(prepared) = loci.extract::<PyRef<'_, PreparedLoci>>() {
        return Ok((Arc::clone(&prepared.loci), prepared.softmask_k));
    }
    let dicts = loci.extract::<Vec<Bound<'_, PyDict>>>()?;
    Ok((Arc::new(parse_loci(dicts)?), None))
}

fn validate_prepared_softmask_k(softmask_k: Option<u8>, query_k: u8) -> PyResult<()> {
    if let Some(sk) = softmask_k {
        if sk != query_k {
            return Err(PyValueError::new_err(format!(
                "PreparedLoci was softmasked with k={sk}, which does not match query k={query_k}"
            )));
        }
    }
    Ok(())
}

fn parse_libraries(libraries: Vec<(StrictInt, StrictInt, bool)>) -> PyResult<Vec<ActiveLibrary>> {
    let mut out = Vec::with_capacity(libraries.len());
    for (library_id, effective_reads, is_signal) in libraries {
        out.push(ActiveLibrary {
            library_id: parse_nonneg_u32(library_id, "library_id")?,
            effective_reads: parse_nonneg_u64(effective_reads, "effective_reads")?,
            is_signal,
        });
    }
    Ok(out)
}

fn parse_query_options(options: Option<Bound<'_, PyDict>>) -> PyResult<QueryOptions> {
    let mut opts = QueryOptions::default();
    let Some(dict) = options else {
        return Ok(opts);
    };

    for (k_obj, v_obj) in dict.iter() {
        let key: String = k_obj.extract()?;
        match key.as_str() {
            "k" => {
                if !v_obj.is_none() {
                    opts.k = parse_k(v_obj.extract::<StrictInt>()?)?;
                }
            }
            "min_run_count" => {
                if !v_obj.is_none() {
                    opts.min_run_count =
                        parse_nonneg_u32(v_obj.extract::<StrictInt>()?, "min_run_count")?;
                }
            }
            "max_runs_fraction" => {
                opts.max_runs_fraction = if v_obj.is_none() {
                    None
                } else {
                    Some(extract_strict_f64(&v_obj, "max_runs_fraction")?)
                };
            }
            "max_kmer_cpm" => {
                opts.max_kmer_cpm = if v_obj.is_none() {
                    None
                } else {
                    Some(extract_strict_f64(&v_obj, "max_kmer_cpm")?)
                };
            }
            "mask_low_complexity" => {
                if !v_obj.is_none() {
                    opts.mask_low_complexity = v_obj.extract::<bool>()?;
                }
            }
            "dust_threshold" => {
                if !v_obj.is_none() {
                    opts.dust_threshold = extract_strict_f64(&v_obj, "dust_threshold")?;
                }
            }
            "batch_size" => {
                if !v_obj.is_none() {
                    opts.batch_size =
                        parse_nonneg_usize(v_obj.extract::<StrictInt>()?, "batch_size")?;
                }
            }
            "cache_blocks" => {
                if !v_obj.is_none() {
                    opts.cache_blocks =
                        parse_nonneg_usize(v_obj.extract::<StrictInt>()?, "cache_blocks")?;
                }
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown query option '{other}'"
                )));
            }
        }
    }

    Ok(opts)
}

/// Execute a k-mer-batched aggregate query and return little-endian flat `bytes` buffers.
///
/// `loci` accepts either a [`PreparedLoci`] batch (zero dict marshalling) or a `list[dict]`.
#[pyfunction]
#[pyo3(signature = (chunk_paths, loci, libraries, options=None))]
fn query_aggregate<'py>(
    py: Python<'py>,
    chunk_paths: Vec<PathBuf>,
    loci: &Bound<'py, PyAny>,
    libraries: Vec<(StrictInt, StrictInt, bool)>,
    options: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (rust_loci, softmask_k) = parse_loci_arg(loci)?;
    let rust_libs = parse_libraries(libraries)?;
    let opts = parse_query_options(options)?;
    validate_prepared_softmask_k(softmask_k, opts.k)?;

    let out = py
        .allow_threads(|| {
            nasca_core::query::query_aggregate(&chunk_paths, &rust_loci, &rust_libs, &opts)
        })
        .map_err(to_py_err)?;

    aggregate_output_to_pydict(py, &out)
}

struct ColumnarRawBuffers<'a, 'py> {
    sequences: &'a Bound<'py, PyBytes>,
    seq_offsets: &'a Bound<'py, PyBytes>,
    plus_starts: &'a Bound<'py, PyBytes>,
    plus_ends: &'a Bound<'py, PyBytes>,
    minus_starts: &'a Bound<'py, PyBytes>,
    minus_ends: &'a Bound<'py, PyBytes>,
    strand_flags: &'a Bound<'py, PyBytes>,
    plus_masks: Option<&'a Bound<'py, PyBytes>>,
    plus_mask_offsets: Option<&'a Bound<'py, PyBytes>>,
    minus_masks: Option<&'a Bound<'py, PyBytes>>,
    minus_mask_offsets: Option<&'a Bound<'py, PyBytes>>,
}

struct PreparedColumnarQueryInputs {
    bufs: ColumnarLociBuffers,
    libraries: Vec<ActiveLibrary>,
    options: QueryOptions,
    softmask_k: Option<u8>,
}

fn prepare_columnar_query_inputs(
    raw: &ColumnarRawBuffers<'_, '_>,
    libraries: Vec<(StrictInt, StrictInt, bool)>,
    mask_softmasked: bool,
    options: Option<Bound<'_, PyDict>>,
) -> PyResult<PreparedColumnarQueryInputs> {
    let bufs = extract_columnar_buffers(
        raw.sequences,
        raw.seq_offsets,
        raw.plus_starts,
        raw.plus_ends,
        raw.minus_starts,
        raw.minus_ends,
        raw.strand_flags,
        raw.plus_masks,
        raw.plus_mask_offsets,
        raw.minus_masks,
        raw.minus_mask_offsets,
    )?;
    let libraries = parse_libraries(libraries)?;
    let options = parse_query_options(options)?;
    let softmask_k = mask_softmasked.then_some(options.k);
    Ok(PreparedColumnarQueryInputs {
        bufs,
        libraries,
        options,
        softmask_k,
    })
}

/// Execute a k-mer-batched aggregate query from columnar little-endian `bytes` buffers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    chunk_paths,
    sequences,
    seq_offsets,
    plus_starts,
    plus_ends,
    minus_starts,
    minus_ends,
    strand_flags,
    libraries,
    plus_masks=None,
    plus_mask_offsets=None,
    minus_masks=None,
    minus_mask_offsets=None,
    mask_softmasked=false,
    options=None,
))]
fn query_aggregate_columnar<'py>(
    py: Python<'py>,
    chunk_paths: Vec<PathBuf>,
    sequences: &Bound<'py, PyBytes>,
    seq_offsets: &Bound<'py, PyBytes>,
    plus_starts: &Bound<'py, PyBytes>,
    plus_ends: &Bound<'py, PyBytes>,
    minus_starts: &Bound<'py, PyBytes>,
    minus_ends: &Bound<'py, PyBytes>,
    strand_flags: &Bound<'py, PyBytes>,
    libraries: Vec<(StrictInt, StrictInt, bool)>,
    plus_masks: Option<&Bound<'py, PyBytes>>,
    plus_mask_offsets: Option<&Bound<'py, PyBytes>>,
    minus_masks: Option<&Bound<'py, PyBytes>>,
    minus_mask_offsets: Option<&Bound<'py, PyBytes>>,
    mask_softmasked: bool,
    options: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let prepared = prepare_columnar_query_inputs(
        &ColumnarRawBuffers {
            sequences,
            seq_offsets,
            plus_starts,
            plus_ends,
            minus_starts,
            minus_ends,
            strand_flags,
            plus_masks,
            plus_mask_offsets,
            minus_masks,
            minus_mask_offsets,
        },
        libraries,
        mask_softmasked,
        options,
    )?;

    let out = py
        .allow_threads(|| {
            let rust_loci =
                build_loci_from_columnar_buffers(&prepared.bufs, prepared.softmask_k)?;
            nasca_core::query::query_aggregate(
                &chunk_paths,
                &rust_loci,
                &prepared.libraries,
                &prepared.options,
            )
        })
        .map_err(to_py_err)?;

    aggregate_output_to_pydict(py, &out)
}

/// Execute a k-mer-batched per-position profile query and return columnar little-endian `bytes`.
///
/// `loci` accepts either a [`PreparedLoci`] batch (zero dict marshalling) or a `list[dict]`.
#[pyfunction]
#[pyo3(signature = (chunk_paths, loci, libraries, options=None))]
fn query_profile<'py>(
    py: Python<'py>,
    chunk_paths: Vec<PathBuf>,
    loci: &Bound<'py, PyAny>,
    libraries: Vec<(StrictInt, StrictInt, bool)>,
    options: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let (rust_loci, softmask_k) = parse_loci_arg(loci)?;
    let rust_libs = parse_libraries(libraries)?;
    let opts = parse_query_options(options)?;
    validate_prepared_softmask_k(softmask_k, opts.k)?;

    let points = py
        .allow_threads(|| {
            nasca_core::query::query_profile(&chunk_paths, &rust_loci, &rust_libs, &opts)
        })
        .map_err(to_py_err)?;

    profile_points_to_pydict(py, &points)
}

/// Execute a k-mer-batched per-position profile query from columnar little-endian `bytes` buffers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    chunk_paths,
    sequences,
    seq_offsets,
    plus_starts,
    plus_ends,
    minus_starts,
    minus_ends,
    strand_flags,
    libraries,
    plus_masks=None,
    plus_mask_offsets=None,
    minus_masks=None,
    minus_mask_offsets=None,
    mask_softmasked=false,
    options=None,
))]
fn query_profile_columnar<'py>(
    py: Python<'py>,
    chunk_paths: Vec<PathBuf>,
    sequences: &Bound<'py, PyBytes>,
    seq_offsets: &Bound<'py, PyBytes>,
    plus_starts: &Bound<'py, PyBytes>,
    plus_ends: &Bound<'py, PyBytes>,
    minus_starts: &Bound<'py, PyBytes>,
    minus_ends: &Bound<'py, PyBytes>,
    strand_flags: &Bound<'py, PyBytes>,
    libraries: Vec<(StrictInt, StrictInt, bool)>,
    plus_masks: Option<&Bound<'py, PyBytes>>,
    plus_mask_offsets: Option<&Bound<'py, PyBytes>>,
    minus_masks: Option<&Bound<'py, PyBytes>>,
    minus_mask_offsets: Option<&Bound<'py, PyBytes>>,
    mask_softmasked: bool,
    options: Option<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let prepared = prepare_columnar_query_inputs(
        &ColumnarRawBuffers {
            sequences,
            seq_offsets,
            plus_starts,
            plus_ends,
            minus_starts,
            minus_ends,
            strand_flags,
            plus_masks,
            plus_mask_offsets,
            minus_masks,
            minus_mask_offsets,
        },
        libraries,
        mask_softmasked,
        options,
    )?;

    let points = py
        .allow_threads(|| {
            let rust_loci =
                build_loci_from_columnar_buffers(&prepared.bufs, prepared.softmask_k)?;
            nasca_core::query::query_profile(
                &chunk_paths,
                &rust_loci,
                &prepared.libraries,
                &prepared.options,
            )
        })
        .map_err(to_py_err)?;

    profile_points_to_pydict(py, &points)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("MIN_K", MIN_K)?;
    m.add("MAX_K", MAX_K)?;
    m.add("DEFAULT_K", DEFAULT_K)?;
    m.add("MAX_TOTAL_UMI_LEN", MAX_TOTAL_UMI_LEN)?;
    m.add_class::<CountedLibrary>()?;
    m.add_class::<PyMappabilityReader>()?;
    m.add_class::<PreparedLoci>()?;
    m.add_class::<PyQueryEngine>()?;
    m.add_function(wrap_pyfunction!(flavor_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(count_library_fastqs, m)?)?;
    m.add_function(wrap_pyfunction!(write_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(verify_chunk, m)?)?;
    m.add_function(wrap_pyfunction!(compact_chunks, m)?)?;
    m.add_function(wrap_pyfunction!(build_mappability, m)?)?;
    m.add_function(wrap_pyfunction!(extract_bed_loci_from_fasta, m)?)?;
    m.add_function(wrap_pyfunction!(query_aggregate, m)?)?;
    m.add_function(wrap_pyfunction!(query_aggregate_columnar, m)?)?;
    m.add_function(wrap_pyfunction!(query_profile, m)?)?;
    m.add_function(wrap_pyfunction!(query_profile_columnar, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_u64s(vals: &[u64]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn pack_u32s(vals: &[u32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn columnar_loci_roundtrip_softmask_and_validation() {
        let seq0 = b"ACGTTCGAGCATCGATCGTA"; // 20 bp uppercase
        let seq1 = b"cgatcgatcgtagctagcta"; // 20 bp lowercase
        let mut seqs = Vec::new();
        seqs.extend_from_slice(seq0);
        seqs.extend_from_slice(seq1);

        let bufs = ColumnarLociBuffers {
            sequences: seqs,
            seq_offsets: pack_u64s(&[0, 20, 40]),
            plus_starts: pack_u32s(&[0, 0]),
            plus_ends: pack_u32s(&[1, 1]),
            minus_starts: pack_u32s(&[19, 19]),
            minus_ends: pack_u32s(&[20, 20]),
            strand_flags: vec![0b01, 0b11], // locus 0: plus only; locus 1: both
            plus_masks: Some((vec![1, 0], pack_u64s(&[0, 1, 2]))),
            minus_masks: Some((vec![0], pack_u64s(&[0, 0, 1]))), // locus 0 disabled -> empty slice -> None
        };

        let loci = build_loci_from_columnar_buffers(&bufs, Some(20)).unwrap();
        assert_eq!(loci.len(), 2);
        assert!(loci[0].query_plus && !loci[0].query_minus);
        assert_eq!(loci[0].plus_masked, Some(vec![true]));
        assert_eq!(loci[0].minus_masked, None);
        assert!(loci[1].query_plus && loci[1].query_minus);
        // Softmask OR'd into locus 1 masks turns 0 -> true.
        assert_eq!(loci[1].plus_masked, Some(vec![true]));
        assert_eq!(loci[1].minus_masked, Some(vec![true]));

        // Empty buffers succeed.
        let empty = ColumnarLociBuffers {
            sequences: Vec::new(),
            seq_offsets: pack_u64s(&[0]),
            plus_starts: Vec::new(),
            plus_ends: Vec::new(),
            minus_starts: Vec::new(),
            minus_ends: Vec::new(),
            strand_flags: Vec::new(),
            plus_masks: None,
            minus_masks: None,
        };
        assert!(build_loci_from_columnar_buffers(&empty, None)
            .unwrap()
            .is_empty());

        // Residual non-empty sequences or mask bytes when n_loci == 0 fail cleanly.
        let empty_with_seq = ColumnarLociBuffers {
            sequences: b"ACGT".to_vec(),
            seq_offsets: pack_u64s(&[0]),
            plus_starts: Vec::new(),
            plus_ends: Vec::new(),
            minus_starts: Vec::new(),
            minus_ends: Vec::new(),
            strand_flags: Vec::new(),
            plus_masks: None,
            minus_masks: None,
        };
        assert!(matches!(
            build_loci_from_columnar_buffers(&empty_with_seq, None),
            Err(NascaError::InvalidInput(_))
        ));

        let empty_with_nonzero_off = ColumnarLociBuffers {
            sequences: Vec::new(),
            seq_offsets: pack_u64s(&[4]),
            plus_starts: Vec::new(),
            plus_ends: Vec::new(),
            minus_starts: Vec::new(),
            minus_ends: Vec::new(),
            strand_flags: Vec::new(),
            plus_masks: None,
            minus_masks: None,
        };
        assert!(matches!(
            build_loci_from_columnar_buffers(&empty_with_nonzero_off, None),
            Err(NascaError::InvalidInput(_))
        ));

        let empty_with_plus_mask = ColumnarLociBuffers {
            sequences: Vec::new(),
            seq_offsets: pack_u64s(&[0]),
            plus_starts: Vec::new(),
            plus_ends: Vec::new(),
            minus_starts: Vec::new(),
            minus_ends: Vec::new(),
            strand_flags: Vec::new(),
            plus_masks: Some((vec![1], pack_u64s(&[0]))),
            minus_masks: None,
        };
        assert!(matches!(
            build_loci_from_columnar_buffers(&empty_with_plus_mask, None),
            Err(NascaError::InvalidInput(_))
        ));

        let empty_with_minus_mask = ColumnarLociBuffers {
            sequences: Vec::new(),
            seq_offsets: pack_u64s(&[0]),
            plus_starts: Vec::new(),
            plus_ends: Vec::new(),
            minus_starts: Vec::new(),
            minus_ends: Vec::new(),
            strand_flags: Vec::new(),
            plus_masks: None,
            minus_masks: Some((vec![0], Vec::new())),
        };
        assert!(matches!(
            build_loci_from_columnar_buffers(&empty_with_minus_mask, None),
            Err(NascaError::InvalidInput(_))
        ));

        // Out-of-bounds offset fails cleanly.
        let bad = ColumnarLociBuffers {
            sequences: b"ACGT".to_vec(),
            seq_offsets: pack_u64s(&[0, 10]),
            plus_starts: pack_u32s(&[0]),
            plus_ends: pack_u32s(&[1]),
            minus_starts: pack_u32s(&[0]),
            minus_ends: pack_u32s(&[0]),
            strand_flags: vec![0b01],
            plus_masks: None,
            minus_masks: None,
        };
        assert!(matches!(
            build_loci_from_columnar_buffers(&bad, None),
            Err(NascaError::InvalidInput(_))
        ));
    }
}
