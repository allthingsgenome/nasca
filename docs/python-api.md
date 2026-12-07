# Python API Reference

The `nasca` Python package wraps the compiled Rust engine (`nasca._core`) and SQLite catalog (`catalog.sqlite`) with a high-level `NascaDB` interface (supporting both local database directories and remote HTTP(S) `nasca serve` instances via `RemoteNascaDB`) and sparse result containers interoperable with `polars`, `pandas`, `scipy.sparse`, and `anndata`.

## Table of Contents

- [Top-Level Exports](#top-level-exports)
- [`NascaDB`](#nascadb)
- [`RemoteNascaDB` and Client Exceptions](#remotenascadb-and-client-exceptions)
- [`QueryResult`](#queryresult)
- [`ProfileResult`](#profileresult)
- [`Catalog`](#catalog)
- [`NascaConfig` and Standalone Helpers](#nascaconfig-and-standalone-helpers)
- [Locus Preparation Helpers (`nasca.fasta`)](#locus-preparation-helpers-nascafasta)
- [Gene Annotation Index (`nasca.genes`)](#gene-annotation-index-nascagenes)
- [Low-Level Rust Bindings (`nasca._core`)](#low-level-rust-bindings-nasca_core)

---

## Top-Level Exports

```python
from nasca import (
    __version__,
    NascaDB,
    RemoteNascaDB,
    QueryResult,
    ProfileResult,
    Catalog,
    NascaConfig,
    init_db,
    load_config,
    ingest_manifest,
    index_library,
    compact_db,
)
```

Submodules also re-exported at top level: `nasca._core`, `nasca.catalog`, `nasca.config`, `nasca.fasta`, `nasca.ingest`, `nasca.query`.

For lightweight collaborator environments without Rust bindings, the pure-Python `nasca_client` package exports `RemoteNascaDB`, `QueryResult`, `ProfileResult`, `build_query_result`, `build_profile_result`, and all typed remote exceptions from `nasca_client.exceptions`.

---

## `NascaDB`

```python
NascaDB(
    db_path: Path | str,
    *,
    api_key: str | None = None,
    timeout: float = 60.0,
    max_wait: float = 600.0,
    http_client: Any | None = None,
)
```

`NascaDB` is the primary entry point for creating, populating, inspecting, and querying a local Nasca database directory—or querying a remote `nasca serve` instance when `db_path` is an `http://` or `https://` URL (detected by `nasca.query.is_remote_url`).

In remote mode, `db.is_remote` is `True`, `db.remote_url` holds the normalized base URL, and `info()`, `facets()`, `studies()`, `libraries()`, `query()`, and `profile()` delegate to an internal [`RemoteNascaDB`](#remotenascadb-and-client-exceptions) (if `api_key` is `None`, it falls back to the `NASCA_TOKEN` environment variable). `NascaDB` supports the context manager protocol (`with NascaDB(...) as db:`) and explicit `db.close()`. Write and local-only operations (`config`, `init`, `ingest_manifest`, `index_library`, `update_metadata`, `compact`, `build_mappability`) raise `NotImplementedError` when `db.is_remote` is `True`.

### Properties & Database Management

| Method / Property | Signature & Return | Description |
|---|---|---|
| `db.is_remote` | `bool` | `True` when constructed with an `http://` or `https://` URL; `False` for a local database directory. |
| `db.remote_url` | `str \| None` | Normalized base URL (trailing `/` stripped) in remote mode; `None` in local mode. |
| `db.config` | `-> NascaConfig` | Load and validate `<db_path>/nasca.toml` (local only). |
| `db.close()` | `-> None` | Close the underlying HTTP client when `db.is_remote` is `True` (no-op in local mode; also called on context manager exit). |
| `db.init(...)` | `(k: int = 20, chunk_target_libraries: int = 128) -> NascaConfig` | Initialize a new empty database directory (`16 <= k <= 32`, `1 <= chunk_target_libraries <= 65535`; local only). |
| `db.info()` | `-> dict[str, Any]` | Read-only summary of config, studies, active libraries/chunks, chunk bytes, postings, effective reads, assays, layouts, flavors, and species. Local mode also includes `db_path`, `chunk_target_libraries`, `n_inactive_libraries`, and `n_inactive_chunks`; remote mode calls `GET /v1/info` and includes `api_version`, `limits`, and `genomes`. |
| `db.facets()` | `-> dict[str, list[dict[str, Any]]]` | Distinct active-library metadata values and counts (`[{"value": str, "count": int}]`) keyed by `species`, `organism`, `assay_type`, `cell_type`, `tissue`, `disease`, `genetic_perturbation`, `treatment`, and `study_accession` (local read-only or remote). |
| `db.studies(...)` | `(*, limit: int = 100, offset: int = 0) -> dict[str, Any]` | Paginated active studies: returns `{"studies": list[dict], "total": int, "limit": int, "offset": int}` (local read-only or remote). |
| `db.libraries(...)` | `(*, where: dict[str, Any] \| None = None, limit: int = 100, offset: int = 0) -> dict[str, Any]` | Paginated active libraries matching optional `where` filters: returns `{"libraries": list[dict], "limit": int, "offset": int}` (local read-only or remote; remote responses apply public catalog sanitization). |
| `db.ingest_manifest(...)` | `(manifest_path, root_dir=None, flavor="auto", adapter=None, min_count=1, replace=False, threads=None, umi_len=None, umi_3p_len=None, umi_dedup=None) -> dict[str, Any]` | Stream and atomically ingest a TSV manifest (single-end or paired-end, optional 5′/3′ UMI deduplication) in chunk windows (local only). Returns `ingested_libraries`, `skipped_libraries`, `n_ingested`, `n_skipped`, `chunk_ids`, `n_paired`. |
| `db.index_library(...)` | `(fastq_paths, external_id, assay_type="csRNA-seq", flavor="auto", study_accession="private", paired_control_id=None, metadata=None, adapter=None, min_count=1, replace=False, mate_fastq_paths=None, umi_len=None, umi_3p_len=None, umi_dedup=None) -> dict[str, Any]` | Index one logical library from 1+ FASTQ(`.gz`) files (auto-resolves flavor from `(assay_type, library_layout)` when `flavor="auto"` and UMI defaults from `flavor_defaults` when `None`; supply `mate_fastq_paths` when `umi_3p_len > 0`; local only). Returns `library_id`, `external_id`, `chunk_id`, `chunk_filename`, `skipped`, `qc`. |
| `db.update_metadata(...)` | `(external_id: str, updates: dict[str, Any]) -> None` | Patch curated or `extra_meta` metadata fields in `catalog.sqlite` with invariant validation (local only). |
| `db.compact(...)` | `(chunk_ids: list[int] \| None = None) -> dict[str, Any]` | Merge active `.nsc` chunks and strip soft-deleted libraries (local only). Returns `compacted`, `old_chunk_ids`, `new_chunk_id`, `new_chunk_ids`, `new_chunk_filename`, `new_chunk_filenames`, `removed_files`, `active_library_ids` (plus `n_libraries`, `n_kmers`, `n_postings`, `file_bytes` when compacted). |
| `db.build_mappability(...)` | `(fasta_path, out_path, k=None, tmp_dir=None) -> dict[str, Any]` | Build a `.nmap` mappability sidecar (`k` defaults to `db.config.k`; local only). Returns `.nmap` header metadata (`version`, `k`, `contigs`, `contig_digest_xxh64`, `total_bases`, `unique_plus`, `unique_minus`). |

### Query Methods

#### `db.query(...) -> QueryResult`

```python
res = db.query(
    sequences=None,             # str | Sequence[str] | Sequence[tuple[str, str]]
    fasta=None,                 # Path | str (raw FASTA, or reference FASTA with bed=)
    bed=None,                   # Path | str (.bed or .bed.gz; requires fasta= or remote genome=)
    mappability=None,           # Path | str (.nmap; only with bed= + fasta=)
    where=None,                 # dict[str, Any], e.g. {"species": "human", "cell_type": ["U2OS", "HepG2"]}
    include_input=True,         # attach linked paired controls to signal rows
    stranded=False,             # restrict BED queries to column-6 strand
    min_run_count=1,            # per-(kmer, library) count cutoff
    max_runs_fraction=None,     # signal-only ubiquity mask in [0.0, 1.0]
    max_kmer_cpm=None,          # signal-only high-CPM mask (>= 0.0)
    mask_low_complexity=False,  # enable NCBI DUST masking (threshold 2.0)
    mask_softmasked=False,      # mask lowercase bases in sequences/FASTA
    pseudocount=0.5,            # CPM pseudocount for log2fc_over_input (finite, > 0)
    *,
    genome=None,                # str | None; server-hosted genome ID (remote bed= queries only)
    use_mappability=None,       # bool | None; override hosted .nmap masking (remote genome= only; None = on if hosted)
)
```

In local mode, opens `catalog.sqlite` with `read_only=True`; passing `genome` or `use_mappability` on a local database raises `ValueError`. In remote mode, delegates to `RemoteNascaDB.query(...)`. See [Query Semantics](query-semantics.md) for strand, BED extension, masking, and paired-control rules.

#### `db.profile(...) -> ProfileResult`

```python
prof = db.profile(
    sequences=None,
    fasta=None,
    bed=None,
    mappability=None,
    where=None,
    include_input=True,
    stranded=False,
    min_run_count=1,
    max_runs_fraction=None,
    max_kmer_cpm=None,
    mask_low_complexity=False,
    mask_softmasked=False,
    *,
    genome=None,
    use_mappability=None,
)
```

Returns a 1-bp stranded initiation profile wrapped in [`ProfileResult`](#profileresult). As with `db.query(...)`, `genome` and `use_mappability` are valid only in remote mode (`ValueError` on local databases).

---

## `RemoteNascaDB` and Client Exceptions

`RemoteNascaDB` (defined in `nasca_client.client` and re-exported by both `nasca` and `nasca_client`) is the pure-Python HTTP client for querying a hosted `nasca serve` instance.

```python
RemoteNascaDB(
    url: str,
    *,
    api_key: str | None = None,               # falls back to $NASCA_TOKEN if None
    timeout: float = 60.0,                    # per-HTTP-request timeout (seconds)
    poll_interval: float = 0.25,              # initial 202 job poll interval (seconds; backs off up to 2.0s)
    max_wait: float = 600.0,                  # maximum total wait for async 202 jobs (seconds)
    http_client: httpx.Client | None = None,  # optional preconfigured client (caller retains ownership)
)
```

```python
from nasca_client import RemoteNascaDB  # or: from nasca import RemoteNascaDB

with RemoteNascaDB("https://nasca.example.org") as db:
    status = db.health()
    info = db.info()
    res = db.query(bed="promoters.bed", genome="hg38", where={"species": "human"})
```

`url` must start with `http://` or `https://` (otherwise raises `NascaValidationError`). Attributes: `base_url: str` (trailing `/` stripped), `api_key: str | None`, `timeout: float`, `poll_interval: float`, `max_wait: float`. Supports `with RemoteNascaDB(...) as db:` and `db.close()`.

### Methods

| Method | Signature & Return | Description |
|---|---|---|
| `db.health()` | `-> dict[str, Any]` | `GET /v1/health`: server liveness snapshot (`status`, `api_version`, `db_k`, `n_chunks_loaded`, `generation`, `active_jobs`, `queued_jobs`). |
| `db.info()` | `-> dict[str, Any]` | `GET /v1/info`: public catalog summary, `api_version`, caller `limits`, and hosted `genomes` list; caches `k` internally. |
| `db.facets()` | `-> dict[str, list[dict[str, Any]]]` | `GET /v1/catalog/facets`: distinct active-library filter values and counts. |
| `db.studies(...)` | `(*, limit: int = 100, offset: int = 0) -> dict[str, Any]` | `GET /v1/catalog/studies`: returns `{"studies": list[dict], "total": int, "limit": int, "offset": int}`. |
| `db.libraries(...)` | `(*, where: dict[str, Any] \| None = None, limit: int = 100, offset: int = 0) -> dict[str, Any]` | `GET /v1/catalog/libraries`: returns sanitized `{"libraries": list[dict], "limit": int, "offset": int}`. |
| `db.query(...)` | `-> QueryResult` | `POST /v1/query` (`format="nasca-bin"`); transparently polls `202 Accepted` async jobs until completion and decodes into [`QueryResult`](#queryresult). |
| `db.profile(...)` | `-> ProfileResult` | `POST /v1/profile` (`format="parquet"`); transparently polls `202 Accepted` async jobs and decodes into [`ProfileResult`](#profileresult). |
| `db.close()` | `-> None` | Close the owned `httpx.Client` (no-op if an external `http_client` was passed). |

Exact `query` and `profile` signatures on `RemoteNascaDB`:

```python
res = db.query(
    sequences=None,
    fasta=None,
    bed=None,
    genome=None,
    mappability=None,
    use_mappability=None,
    where=None,
    include_input=True,
    stranded=False,
    min_run_count=1,
    max_runs_fraction=None,
    max_kmer_cpm=None,
    mask_low_complexity=False,
    mask_softmasked=False,
    pseudocount=0.5,
    prefer_async=False,  # force server-side background job submission (HTTP 202)
)

prof = db.profile(
    sequences=None,
    fasta=None,
    bed=None,
    genome=None,
    mappability=None,
    use_mappability=None,
    where=None,
    include_input=True,
    stranded=False,
    min_run_count=1,
    max_runs_fraction=None,
    max_kmer_cpm=None,
    mask_low_complexity=False,
    mask_softmasked=False,
    prefer_async=False,
)
```

Supported remote locus sources: `sequences=`, `fasta=`, `bed=` + hosted `genome=` (with optional `use_mappability=True/False`; `None` applies hosted `.nmap` when available), or `bed=` + local `fasta=` (extracts flanked intervals locally via pure-Python `nasca_client.loci_io` and uploads `prepared_loci`). Passing local `mappability=<.nmap>` with `bed=` + `fasta=` requires the full `nasca` package (`nasca._core`) and raises `NascaValidationError` in pure-Python `nasca-client`-only installs.

### Exceptions (`nasca_client.exceptions`)

All remote exceptions are defined in `nasca_client.exceptions` and re-exported from `nasca_client`:

| Exception | Base Class(es) | Extra Attributes | When Raised |
|---|---|---|---|
| `NascaRemoteError` | `RuntimeError` | `status_code: int \| None` | Base class for remote API, unexpected content-type, and `httpx` transport errors. |
| `NascaAuthError` | `NascaRemoteError` | `status_code` | HTTP `401` / `403` authentication or authorization failure. |
| `NascaValidationError` | `NascaRemoteError`, `ValueError` | `status_code` | Client-side input validation errors (bad URL, conflicting locus arguments, invalid `pseudocount`, local `.nmap` without `nasca._core`) or HTTP `400` / `422`. |
| `NascaPayloadTooLargeError` | `NascaRemoteError` | `status_code` | HTTP `413` when request loci/body or response exceeds server limits. |
| `NascaRateLimitError` | `NascaRemoteError` | `status_code` (`429`), `retry_after: float \| None` | HTTP `429` when an IP or API-key RPM or batch/hour quota is exceeded. |
| `NascaServerBusyError` | `NascaRemoteError` | `status_code` (`503`), `retry_after: float \| None` | HTTP `503` when the server interactive lane or async job queue is saturated. |
| `NascaJobFailedError` | `NascaRemoteError` | `status_code` | Asynchronous server job finished with `failed` or `expired` status. |
| `NascaTimeoutError` | `NascaRemoteError`, `TimeoutError` | `status_code` | HTTP request timed out or async job polling exceeded `max_wait`. |

---

## `QueryResult`

Returned by `NascaDB.query(...)` and `RemoteNascaDB.query(...)`. Stores matched libraries (`obs`), locus metadata + diagnostics (`var`), and sparse `scipy.sparse.csr_matrix` arrays of shape `(n_obs, n_loci)`.

### Attributes

- `res.shape -> tuple[int, int]`: `(n_obs, n_loci)`.
- `res.k: int`, `res.pseudocount: float`, `res.has_paired_input: bool`.
- `res.obs: pl.DataFrame`: 1 row per observation library with catalog metadata, pairing flags (`has_paired_input`, `paired_control_external_id`), QC counts (`total_reads`, `kept_reads`, `effective_reads`, `unique_kmers`, `median_insert_len`, …), and `extra_meta_json`.
- `res.var: pl.DataFrame`: 1 row per locus (`locus_id`, optional BED columns `chrom`, `start`, `end`, `strand`, plus diagnostics `locus_len`, `n_kmers_total`, `n_kmers_masked`, `n_kmers_hit_any`).
- **Always-present CSR matrices (`uint32` counts / `float32` CPM):**
  - `plus_counts`, `minus_counts`, `total_counts`
  - `plus_cpm`, `minus_cpm`, `total_cpm`
- **Present when `has_paired_input` is `True` (else `None`):**
  - `input_plus_counts`, `input_minus_counts`, `input_counts`
  - `input_plus_cpm`, `input_minus_cpm`, `input_cpm`
  - `net_cpm`, `plus_net_cpm`, `minus_net_cpm`
  - `log2fc_over_input`, `plus_log2fc_over_input`, `minus_log2fc_over_input`

### Methods

#### `res.to_polars(dense: bool = False) -> pl.DataFrame`

Returns a tidy long-format Polars DataFrame with columns:
- Locus columns: `locus_id` (and `chrom`, `start`, `end`, `strand` for BED queries).
- Library identifiers: `library_id`, `external_id`.
- Signal metrics: `plus_count`, `minus_count`, `total_count`, `plus_cpm`, `minus_cpm`, `total_cpm`.
- Paired control metrics (when `has_paired_input=True`, nullable for unpaired rows): `input_plus_count`, `input_minus_count`, `input_total_count`, `input_plus_cpm`, `input_minus_cpm`, `input_total_cpm`, `net_cpm`, `plus_net_cpm`, `minus_net_cpm`, `log2fc_over_input`, `plus_log2fc_over_input`, `minus_log2fc_over_input`.
- Key library metadata columns: `study_accession`, `assay_type`, `species`, `cell_type`, `tissue`, `disease`, `genetic_perturbation`, `treatment`, `strain`, `replicate`, `has_paired_input`, `paired_control_external_id`.

When `dense=False` (default), rows where both `total_count == 0` and (if paired) `input_total_count == 0` are omitted.

#### `res.to_pandas(dense: bool = False) -> pd.DataFrame`

Converts `res.to_polars(dense=dense)` to a Pandas DataFrame.

#### `res.to_anndata() -> anndata.AnnData`

Builds an `AnnData` object where:
- `X` is `total_cpm` (sparse CSR `float32`).
- `obs` is indexed by `external_id` and `var` is indexed by `locus_id`.
- `layers` contains sparse CSR matrices: `counts`, `plus_counts`, `minus_counts`, `plus_cpm`, `minus_cpm`, plus all 12 paired input/enrichment layers (`input_counts`, `input_plus_counts`, `input_minus_counts`, `input_cpm`, `input_plus_cpm`, `input_minus_cpm`, `net_cpm`, `plus_net_cpm`, `minus_net_cpm`, `log2fc_over_input`, `plus_log2fc_over_input`, `minus_log2fc_over_input`) when `has_paired_input=True`.
- `uns["nasca"]` stores `{"k", "pseudocount", "has_paired_input"}`.

#### `res.aggregate_by(columns: list[str], metric: str = "cpm", agg: str = "mean") -> pl.DataFrame`

Groups libraries by `obs` metadata `columns` and computes exact `mean`, `median`, `sum`, or `max` per locus—correctly incorporating implicit zero-count libraries in the group denominator and median order statistics.

Supported `metric` values:
- Unpaired/signal: `"cpm"` / `"total_cpm"`, `"counts"` / `"total_counts"` / `"total_count"`, `"plus_cpm"`, `"minus_cpm"`, `"plus_counts"` / `"plus_count"`, `"minus_counts"` / `"minus_count"`.
- Paired-only (requires `has_paired_input=True`; aggregates strictly over libraries with `has_paired_input == True`): `"input_cpm"` / `"input_total_cpm"`, `"input_plus_cpm"`, `"input_minus_cpm"`, `"input_counts"` / `"input_total_count"`, `"input_plus_counts"` / `"input_plus_count"`, `"input_minus_counts"` / `"input_minus_count"`, `"net_cpm"`, `"plus_net_cpm"`, `"minus_net_cpm"`, `"log2fc_over_input"`, `"plus_log2fc_over_input"`, `"minus_log2fc_over_input"`.

Returns columns: `locus_id`, `*columns`, `n_libraries`, `<metric>`. If a group has zero eligible paired libraries for a paired metric, `n_libraries == 0` and `<metric>` is `null`.

#### `res.write(path: Path | str, dense: bool = False) -> None`

Writes results based on file extension: `.parquet`, `.tsv`, `.csv`, or `.h5ad` (creates parent directories automatically).

---

## `ProfileResult`

Returned by `NascaDB.profile(...)` and `RemoteNascaDB.profile(...)`. Wraps a Polars DataFrame (`prof.df`) with 1-bp stranded initiation tracks.

### Columns

| Column | Type | Presence | Description |
|---|---|---|---|
| `locus_id` | `String` | Always | Locus identifier. |
| `chrom` | `String` | BED queries | Reference contig name. |
| `genomic_pos` | `Int64` | BED queries | 0-based genomic coordinate (`start + pos`). |
| `pos` | `UInt32` | Always | 0-based offset within the locus (`0 <= pos < locus_len`). |
| `library_id` | `Int64` | Always | Internal Nasca library ID. |
| `external_id` | `String` | Always | Logical library accession/ID. |
| `plus_count` | `UInt32` | Always | 5′ initiation count on the `+` strand at `pos`. |
| `minus_count` | `UInt32` | Always | 5′ initiation count on the `−` strand at `pos`. |
| `locus_multiplicity_plus` | `UInt16` | Always | Number of times the `+` *k*-mer at `pos` appears within this locus (`0` if masked/invalid). |
| `locus_multiplicity_minus` | `UInt16` | Always | Number of times the `−` *k*-mer at `pos` appears within this locus (`0` if masked/invalid). |
| `is_masked_plus` | `Boolean` | Always | Whether the `+` *k*-mer at `pos` was masked or invalid. |
| `is_masked_minus` | `Boolean` | Always | Whether the `−` *k*-mer at `pos` was masked or invalid. |
| `input_plus_count` | `UInt32` (nullable) | `has_paired_input=True` | Paired control `+` count (`null` for unpaired libraries). |
| `input_minus_count` | `UInt32` (nullable) | `has_paired_input=True` | Paired control `−` count (`null` for unpaired libraries). |

### Methods

- `prof.to_polars() -> pl.DataFrame`
- `prof.to_pandas() -> pd.DataFrame`
- `prof.write(path: Path | str) -> None`: supports `.parquet`, `.tsv`, `.csv`.

---

## `Catalog`

Direct access to `catalog.sqlite` (context manager):

```python
from nasca import Catalog

with Catalog("./nasca_db", read_only=True) as cat:
    libs = cat.query_libraries(
        filters={"species": "human", "cell_type": ["U2OS", "HepG2"]},
        include_files=True,
    )
    chunks = cat.get_active_chunks()
    stats = cat.summary()
```

Key methods:
- `Catalog(db_path, read_only: bool = False)`: opens SQLite in URI `mode=ro` when `read_only=True` (no directory creation, WAL pragma, or DDL writes; falls back to `immutable=1` when no non-empty WAL exists).
- `query_libraries(filters=None, include_inactive=False, include_files=False, limit=None, offset=0, sanitize_public=False, strip_extra_meta_keys=()) -> list[dict[str, Any]]`: query libraries with optional SQL `LIMIT`/`OFFSET` pagination; `sanitize_public=True` forces active-only rows (`is_active = 1`), omits file paths (`include_files=False`), and removes keys listed in `strip_extra_meta_keys` from both `extra_meta` and `extra_meta_json`.
- `list_studies(*, limit: int = 100, offset: int = 0) -> tuple[list[dict[str, Any]], int]`: paginated list of studies with at least one active library (including `n_libraries`) and the total active study count.
- `get_facets() -> dict[str, list[dict[str, Any]]]`: distinct active-library values and counts (`[{"value": str, "count": int}]`) for `species`, `organism`, `assay_type`, `cell_type`, `tissue`, `disease`, `genetic_perturbation`, `treatment`, and `study_accession`.
- `get_chunk_signature() -> tuple[tuple[int, str, int, str], ...]`: deterministic `(chunk_id, filename, file_bytes, checksum_xxh64)` tuple for all active `.nsc` chunks ordered by `chunk_id` (used for hot-reload change detection).
- `get_study(accession: str) -> dict | None`
- `get_library_files(library_id: int) -> list[dict]`
- `get_library_qc(library_id: int) -> dict | None`
- `get_active_chunks(library_ids: list[int] | None = None) -> list[dict]`
- `update_metadata(external_id: str, updates: dict[str, Any]) -> None`
- `soft_delete_library(external_id: str) -> None`
- `summary() -> dict[str, Any]`

---

## `NascaConfig` and Standalone Helpers

- `NascaConfig(format_version: int, k: int, chunk_target_libraries: int)` (frozen dataclass).
- `init_db(db_path, k=20, chunk_target_libraries=128) -> NascaConfig`
- `load_config(db_path) -> NascaConfig`
- `ingest_manifest(db_path, manifest_path, ...) -> dict[str, Any]`
- `index_library(db_path, fastq_paths, external_id, ...) -> dict[str, Any]`
- `compact_db(db_path, chunk_ids=None) -> dict[str, Any]`
- **Query helpers (`nasca.query`):**
  - `nasca.query.resolve_scan_libraries(cat: Catalog, where: dict[str, Any] | None, include_input: bool, *, sanitize_public: bool = False, strip_extra_meta_keys: Sequence[str] = ()) -> tuple[list[dict[str, Any]], list[tuple[int, int, bool]], list[int | None], np.ndarray, list[str]]`: resolves matching active libraries, attaches linked paired controls when `include_input=True`, and returns `(obs_records, scan_libs, ctrl_scan_indices, ctrl_effective_reads, chunk_paths)` where `scan_libs` entries are `(library_id, effective_reads, is_signal)` tuples ready for `nasca._core` / `QueryEngine`.
  - `nasca.query.is_remote_url(target: Path | str) -> bool`: returns `True` when `target` is an `http://` or `https://` string.

---

## Locus Preparation Helpers (`nasca.fasta`)

For advanced callers invoking `nasca._core` directly:

- `prepare_loci_from_sequences(sequences, k, mask_softmasked=False) -> tuple[PreparedLoci, list[dict]]`
- `prepare_loci_from_fasta(fasta_path, k, mask_softmasked=False) -> tuple[PreparedLoci, list[dict]]`
- `prepare_loci_from_bed(bed_path, fasta_path, k, mappability_path=None, stranded=False, mask_softmasked=False) -> tuple[PreparedLoci, list[dict]]`
- `HostedGenomeIndex(genome_id: str, fasta_path: Path | str, k: int, mappability_path: Path | str | None = None)`: persistent reference genome index caching `.fai` contig offsets and an optional memory-mapped `PyMappabilityReader` (requires an uncompressed `.fa` with an adjacent `.fai` index; validates `.nmap` `k` and contigs on initialization).
  - Properties: `has_mappability -> bool`, `n_contigs -> int` (plus attributes `genome_id`, `fasta_path`, `k`, `mappability_reader`).
  - Methods:
    - `contig_length(chrom: str) -> int | None`: return contig length in bp (or `None` if absent).
    - `slice_sequence(chrom: str, start: int, end: int, *, max_bp: int = 25_000) -> str`: return 0-based half-open `[start, end)` DNA sequence from the `.fai`-indexed FASTA.
    - `slice_mappability_runs(chrom: str, start: int, end: int, *, max_bp: int = 25_000) -> tuple[list[list[int]], list[list[int]]] | None`: return relative 0-based half-open masked `[a, b)` intervals for `(+ strand, - strand)` (or `None` if no `.nmap` is loaded).
    - `prepare_intervals(intervals: Sequence[dict[str, Any]], *, use_mappability: bool | None = None, stranded: bool = False, mask_softmasked: bool = False) -> tuple[PreparedLoci, list[dict[str, Any]]]` where each interval dict has `chrom`, `start`, `end` and optional `name`, `strand`. `use_mappability=None` defaults to `has_mappability`; `use_mappability=True` raises `ValueError` if no `.nmap` is configured.

`prepare_loci_from_bed` automatically selects the fastest path: `.fa.gz` and unindexed plain FASTAs stream directly in Rust via `extract_bed_loci_from_fasta`; `.fai`-indexed plain FASTAs perform random access with batched `PyMappabilityReader.masked_positions_batch` and build a zero-dict `PreparedLoci` buffer.

---

## Gene Annotation Index (`nasca.genes`)

Utilities powering `nasca build-gene-index` and `GET /v1/genomes/{genome}/genes`:

- `build_gene_index_from_gtf(gtf_path: Path | str, out_path: Path | str, *, fasta_path: Path | str | None = None) -> dict[str, Any]`: compiles a GENCODE/Ensembl `.gtf` / `.gtf.gz` file into a `#nasca_genes_v2` gzipped TSV (canonical transcript per gene with merged exons, CDS bounds, and up to 32 alternative TSSs); accepts an optional FASTA or `.fai` path to filter contigs. Returns `{"n_genes", "n_protein_coding", "n_exons", "out_bytes", "out_path"}`.
- `GeneRecord`: frozen dataclass (`gene_id`, `symbol`, `biotype`, `chrom`, `strand`, `tss`, `tx_start`, `tx_end`, `cds_start`, `cds_end`, `exons`, `transcript_id`, `alt_tss`) with `.to_dict(include_model=False, region=None)` serialization.
- `GeneAnnotationIndex.load(path: Path | str) -> GeneAnnotationIndex`: in-memory index supporting `search(query: str, *, limit: int = 15) -> list[dict[str, Any]]` (prefix/exact/substring symbol or Ensembl gene ID autocomplete) and `query_region(chrom: str, start: int, end: int, *, limit: int = 40) -> list[dict[str, Any]]` (0-based half-open transcript-span overlap with clipped exons and in-region `alt_tss`).

---

## Low-Level Rust Bindings (`nasca._core`)

Exposed from `crates/nasca-py`:

- **Constants:** `MIN_K` (`16`), `MAX_K` (`32`), `DEFAULT_K` (`20`), `MAX_TOTAL_UMI_LEN` (`32`).
- **Flavors & counting:**
  - `flavor_defaults(flavor: str) -> dict` (`flavor`, `layout`, `tss_mate`, `orientation`, `adapter_seq`, `candidate_adapters`, `umi_len`, `umi_3p_len`, `umi_dedup`, `min_adapter_overlap`, `max_adapter_mismatches`).
  - `count_library_fastqs(paths, k, flavor, adapter=None, min_count=1, mate_paths=None, umi_len=None, umi_3p_len=None, umi_dedup=None) -> CountedLibrary`.
  - `CountedLibrary`: read-only properties `k`, `flavor`, `layout`, `tss_mate`, `orientation`, `adapter_seq`, `umi_len`, `umi_3p_len`, `umi_dedup`, and method `qc_dict()`.
- **Chunks:**
  - `write_chunk(path, k, libraries: list[tuple[int, CountedLibrary]]) -> dict` (zero-clone via `Arc`).
  - `verify_chunk(path) -> dict` (validates header, page index, and full `xxHash64` checksum).
  - `compact_chunks(input_paths, output_path, active_library_ids, k) -> dict`.
- **Mappability & locus preparation:**
  - `build_mappability(fasta_path, k, out_path, tmp_dir=None) -> dict`.
  - `PyMappabilityReader(path)`: methods `header() -> dict[str, Any]` (returns `version`, `k`, `contigs` as `[{"name", "length", "bit_offset"}, ...]`, `contig_digest_xxh64`, `total_bases`, `unique_plus`, `unique_minus`), `validate_contigs(contigs)`, `masked_positions(contig, start, end, strand_plus) -> list[bool]`, `masked_positions_bytes(contig, start, end, strand_plus) -> bytes`, `masked_positions_batch(intervals) -> tuple[bytes, bytes]`.
  - `PreparedLoci`: `PreparedLoci.from_columnar(sequences, seq_offsets, plus_starts, plus_ends, minus_starts, minus_ends, strand_flags, plus_masks=None, plus_mask_offsets=None, minus_masks=None, minus_mask_offsets=None, mask_softmasked=False, k=None) -> PreparedLoci`, `len(prepared) -> int` (`__len__`), and `to_columnar_bytes() -> dict[str, bytes | None]` (returns little-endian buffers keyed by `sequences`, `seq_offsets`, `plus_starts`, `plus_ends`, `minus_starts`, `minus_ends`, `strand_flags`, `plus_masks`, `plus_mask_offsets`, `minus_masks`, `minus_mask_offsets`; mask keys are `None` when absent).
  - `extract_bed_loci_from_fasta(fasta_path, intervals, k, mappability_reader=None, mask_softmasked=False) -> PreparedLoci`.
- **Queries & persistent engine:**
  - `QueryEngine(k, interactive_threads=4, batch_threads=4, cache_blocks=8)`: persistent thread-safe engine holding open mmap'd `.nsc` chunks across requests with isolated `"interactive"` and `"batch"` Rayon thread pools and atomic chunk hot-reloading (`interactive_threads`, `batch_threads`, and `cache_blocks` must each be `>= 1`):
    - `chunk_count() -> int`, `generation() -> int`, `loaded_library_ids() -> list[int]`, `has_all_libraries(library_ids: list[int]) -> bool`.
    - `reload_chunks(specs: list[tuple[Path | str, int, int]]) -> dict[str, int]`: reconciles loaded chunks against `(path, file_bytes, checksum_xxh64)` specs, reusing unchanged open chunks and atomically swapping the snapshot; returns `chunks_loaded`, `chunks_reused`, `chunks_opened`, `chunks_removed`, `generation`.
    - `query_aggregate(loci, libraries, options=None, lane="interactive") -> dict[str, bytes]` (`loci` accepts `PreparedLoci` or `list[dict]`; `lane` is `"interactive"` or `"batch"`; `options["cache_blocks"]` defaults to the engine's `cache_blocks` if omitted).
    - `query_profile(loci, libraries, options=None, lane="interactive") -> dict[str, bytes]` (same `loci`, `options`, and `lane` semantics).
  - Stateless per-call functions:
    - `query_aggregate(chunk_paths, loci, libraries, options=None) -> dict[str, bytes]` (`loci` accepts `PreparedLoci` or `list[dict]`).
    - `query_profile(chunk_paths, loci, libraries, options=None) -> dict[str, bytes]`.
    - `query_aggregate_columnar(...)` and `query_profile_columnar(...)`.
