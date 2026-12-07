# Manifests, Metadata, and Catalog Schema

Nasca decouples biological and provenance metadata (`catalog.sqlite`) from sequence counts (`.nsc` chunks) so metadata edits, pairing corrections, and ontology updates never require re-indexing raw FASTQ files.

## Table of Contents

- [TSV Manifests](#tsv-manifests)
- [Curated Metadata Isolation](#curated-metadata-isolation)
- [Assay Types and Paired Controls](#assay-types-and-paired-controls)
- [Idempotency and `--replace`](#idempotency-and---replace)
- [`catalog.sqlite` Schema](#catalogsqlite-schema)
- [Filtering and Updating Metadata](#filtering-and-updating-metadata)
- [Read-Only Database Access](#read-only-database-access)

---

## TSV Manifests

`nasca ingest-manifest <meta.tsv> --db <db> [--root <dir>]` ingests tab-separated sample manifests (for example, `GSE199431/meta/meta.tsv`).

### Grouping Multi-Lane Runs

- Rows are grouped into logical libraries by `external_id`, falling back to `gsm` and then `srr` when empty (priority: `external_id` > `gsm` > `srr`).
- Every row must provide at least one of `external_id`, `gsm`, or `srr`, and no run accession (`run_accession`, `mate_run_accession`, or `srr`) may map to two different libraries. File-level run accessions resolve with priority `run_accession` > `srr` (with optional `mate_run_accession` for distinct companion-mate file IDs such as ENCODE `ENCFF...` pairs).
- All rows belonging to one library must share a single non-empty `assay_type`, must not have conflicting non-empty `paired_sample_external_id` / `paired_sample_gsm` values (these aliases must agree if both appear), and must not have conflicting non-empty `paired_sample_srr` values.
- Each row's `fastq_path` is resolved as-is if absolute, or relative to `--root` (defaulting to the manifest file's parent directory). For paired-end libraries (`library_layout = PAIRED`), manifests may supply single TSS-mate rows, companion `mate_fastq_path` columns (with optional `mate_fastq_bytes`/`mate_fastq_md5` and `mate_run_accession`), explicit `mate` (`R1`/`R2`) multi-row entries matched by `run_accession` / `srr` (or linked via `mate_run_accession`, checked symmetrically when specified on both rows), or semicolon-delimited `R1;R2` `fastq_path` entries (with parallel semicolon-delimited `fastq_bytes`/`fastq_md5`). When `umi_3p_len == 0`, Nasca selects only the flavor's `tss_mate` files; when `umi_3p_len > 0`, Nasca resolves both the TSS mate and its companion non-TSS mate across all three paired manifest forms, streams them in lockstep, and registers both mates in `library_files` tagged with `mate`.

### Recognized Manifest Columns

| Column(s) | Target | Notes |
|---|---|---|
| `external_id`, `gsm`, `run_accession`, `mate_run_accession`, `srr` | `libraries.external_id`, `library_files.run_accession` | Library ID priority: `external_id` > `gsm` > `srr`. File run accession priority: `run_accession` > `srr` (with optional `mate_run_accession` for distinct companion-mate file IDs such as ENCODE `ENCFF...` pairs). |
| `study_gse`, `study_accession`, `bioproject`, `study_srp`, `pmid`, `doi`, `study_title` | `studies` | Study accession priority: `study_gse` > `study_accession` > `bioproject` > `study_srp` > `"unknown"`. |
| `assay_type` | `libraries.assay_type` | Required (exactly 1 distinct non-empty value per library). |
| `fastq_path`, `fastq_bytes`, `fastq_md5`, `mate`, `mate_fastq_path`, `mate_fastq_bytes`, `mate_fastq_md5` | `library_files` | `fastq_path` required and must exist on disk for the flavor's TSS mate (`R1`/`R2`). Companion `mate_fastq_*` columns (or `;`-delimited `R1;R2` or separate `mate=R1`/`R2` rows) are required for paired-end libraries when `umi_3p_len > 0`. Optional external download/staging columns (`fastq_file`, `fastq_url`, `fastq_fallback_url`, `mate_fastq_file`, `mate_fastq_url`, `mate_fastq_fallback_url`) are ignored during ingestion and excluded from `extra_meta_json`. |
| `flavor`, `umi_len`, `umi_3p_len`, `umi_dedup` | `libraries.flavor`, `libraries.umi_len`, `libraries.extra_meta_json` | Optional per-library overrides (must be consistent across lanes of a library). CLI/API parameters override manifest values when explicitly set; `umi_3p_len` (when `> 0`) and `umi_dedup` (when any UMI is enabled) are persisted in `extra_meta_json`. |
| `paired_sample_external_id`, `paired_sample_gsm`, `paired_sample_srr` | `libraries.paired_control_library_id` | Used on signal libraries to resolve linked control libraries (`paired_sample_external_id` / `paired_sample_gsm` take precedence over `paired_sample_srr`); not duplicated into `extra_meta_json`. |
| `sample_title`, `species`, `organism`, `taxonomy_id`, `cell_type`, `tissue`, `disease`, `genetic_perturbation`, `treatment`, `strain` / `mouse_strain`, `replicate`, `library_layout`, `platform` | `libraries` primary columns | `mouse_strain` maps into `strain`. `taxonomy_id` must parse as an integer when non-empty. |
| Any other columns (including `enriched.*`) | `libraries.extra_meta_json` | Preserved verbatim as JSON (single string or list if values differ across lanes). |

---

## Curated Metadata Isolation

Auto-enriched columns (such as `enriched.tissue` or `enriched.cell_type` emitted by LLM metadata pipelines) **never overwrite primary columns** in `libraries`. For example, if `tissue` is empty in a manifest while `enriched.tissue` is populated, `libraries.tissue` remains `NULL` and `enriched.tissue` is stored safely inside `extra_meta_json`. This prevents noisy automated annotations from silently corrupting `--where` filters.

---

## Assay Types and Paired Controls

Nasca distinguishes **signal assays** from **control assays** case-insensitively (after stripping whitespace):

- **Control assays (`_is_control_assay`):** `csRNA-seq_input`, `csrna_input_se`, `csrna_input_pe_r1`, `GRO-cap_tap_minus`, `GRO-cap_TAP-minus`, `grocap_tap_minus_se`, `grocap_tap_minus_pe_r1`, `grocap_tap_minus_pe_r2`, `PRO-cap_tap_minus`, `PRO-cap_TAP-minus`, `procap_tap_minus_se`, `procap_tap_minus_pe_r1`, `procap_tap_minus_pe_r2`, `TAP-minus`, `TAP_minus`, `input`, or any assay ending in `_input`, `_tap_minus`, or `_tap-minus`.
- **Signal assays (`_is_signal_assay`):** `csRNA-seq`, `PRO-cap`, `GRO-cap`, `csrna_se`, `csrna_pe_r1`, `procap_se`, `procap_pe_r1`, `procap_pe_r2`, `grocap_se`, `grocap_pe_r1`, `grocap_pe_r2`.

### Flavor Auto-Resolution (`flavor="auto"`)

When `flavor="auto"`, Nasca first honors an optional per-row manifest `flavor` column if present; otherwise it matches `(assay_type, library_layout)` case-insensitively (when `library_layout` is omitted in a manifest, Nasca automatically infers `PAIRED` if `mate=R2`, `mate_fastq_path`, or a semicolon-delimited `fastq_path` is present, else `SINGLE`):

| `assay_type` | `library_layout` | Resolved `flavor` |
|---|---|---|
| `csRNA-seq` / `csrna_se` | `SINGLE` (or omitted) | `csrna_se` |
| `csRNA-seq_input` / `csrna_input_se` | `SINGLE` (or omitted) | `csrna_input_se` |
| `csRNA-seq` / `csrna_pe_r1` | `PAIRED` | `csrna_pe_r1` |
| `csRNA-seq_input` / `csrna_input_pe_r1` | `PAIRED` | `csrna_input_pe_r1` |
| `GRO-cap` / `grocap_se` | `SINGLE` (or omitted) | `grocap_se` |
| `GRO-cap_TAP-minus` / `GRO-cap_TAP_minus` / `TAP-minus` / `TAP_minus` / `grocap_tap_minus_se` | `SINGLE` (or omitted) | `grocap_tap_minus_se` |
| `GRO-cap` / `grocap_pe_r1` | `PAIRED` | `grocap_pe_r1` |
| `GRO-cap_TAP-minus` / `GRO-cap_TAP_minus` / `TAP-minus` / `TAP_minus` / `grocap_tap_minus_pe_r1` | `PAIRED` | `grocap_tap_minus_pe_r1` |
| `grocap_pe_r2` | `PAIRED` | `grocap_pe_r2` |
| `grocap_tap_minus_pe_r2` | `PAIRED` | `grocap_tap_minus_pe_r2` |
| `PRO-cap` / `procap_se` | `SINGLE` (or omitted) | `procap_se` |
| `PRO-cap_TAP-minus` / `PRO-cap_TAP_minus` / `procap_tap_minus_se` | `SINGLE` (or omitted) | `procap_tap_minus_se` |
| `PRO-cap` / `procap_pe_r2` | `PAIRED` | `procap_pe_r2` |
| `PRO-cap_TAP-minus` / `PRO-cap_TAP_minus` / `procap_tap_minus_pe_r2` | `PAIRED` | `procap_tap_minus_pe_r2` |
| `procap_pe_r1` | `PAIRED` | `procap_pe_r1` |
| `procap_tap_minus_pe_r1` | `PAIRED` | `procap_tap_minus_pe_r1` |

For R2-sense paired-end GRO-cap libraries, pass `--flavor grocap_pe_r2` (or `grocap_tap_minus_pe_r2`) explicitly. Conversely, paired-end PRO-cap defaults to `procap_pe_r2` / `procap_tap_minus_pe_r2` (standard CoPRO / ENCODE orientation); for R1-sense paired-end PRO-cap libraries, pass `--flavor procap_pe_r1` / `procap_tap_minus_pe_r1` or set the per-row manifest `flavor` column. Passing an explicit `--flavor` whose layout contradicts `library_layout` raises `ValueError`. Other assay names require passing `--flavor` explicitly.

### Pairing Invariants

`paired_control_library_id` is directed strictly **signal → control**:
- A library cannot pair with itself, and pairing links must be acyclic (`_validate_no_pairing_cycle` rejects any link that would create a cycle through `paired_control_library_id`).
- A control library cannot have a `paired_control_library_id`.
- A signal library cannot pair with another signal library or an inactive library.
- During `ingest_manifest`, pairing resolves `paired_sample_external_id` / `paired_sample_gsm` first (matching active library `external_id`s), then falls back to `paired_sample_srr` (matching manifest `run_accession` / `mate_run_accession` / `srr` or existing active `library_files.run_accession` entries across both newly ingested and existing active catalog libraries).
- Updating `assay_type` or `paired_control_library_id` via `update_metadata` enforces the same invariants and blocks converting a referenced control library into a signal assay.

---

## Idempotency and `--replace`

Both `ingest_manifest` and `index_library` are idempotent by default:
- If an active library with the same `external_id` already exists and its file set, `flavor`, `library_layout`, and UMI configuration (`umi_len`, `umi_3p_len`, and `umi_dedup` when UMIs are enabled) all match, the library is **skipped**.
- If the file set, `flavor`, `library_layout`, or UMI configuration differs and `replace=False`, ingestion raises `ValueError` instead of silently overwriting data.
- With `replace=True` (`--replace`), the old library is soft-deleted (`is_active = 0`) and the new library is registered atomically:
  - If a replaced library was a control and the replacement is still a non-signal control, incoming `paired_control_library_id` links from existing active signal libraries are automatically re-pointed to the new `library_id`.
  - Otherwise, incoming links to the deactivated control are cleared to `NULL`.
  - Run `nasca compact` later to physically strip soft-deleted libraries from `.nsc` chunks.

---

## `catalog.sqlite` Schema

Stored in SQLite WAL mode with foreign keys enabled (`PRAGMA foreign_keys = ON`):

| Table | Purpose & Key Columns |
|---|---|
| `sequences` | Monotonic ID allocators (`library_id`, `chunk_id`) so soft-deleted IDs are never reused. |
| `studies` | `study_id` (PK), `accession` (UNIQUE), `srp`, `bioproject`, `pmid`, `doi`, `title`, `created_at`. |
| `libraries` | `library_id` (PK), `external_id` (UNIQUE where `is_active = 1`), `study_id` (FK), `assay_type`, `flavor`, `adapter_seq`, `umi_len`, `paired_control_library_id` (FK), curated metadata columns, `is_active`, `ingested_at`, `extra_meta_json` (stores `umi_3p_len` when `> 0` and `umi_dedup` when any UMI is enabled without altering the SQLite schema). |
| `library_files` | 1-to-many FASTQ provenance per library (`file_id`, `library_id`, `run_accession`, `mate`, `fastq_path`, `fastq_bytes`, `fastq_md5`). |
| `library_qc` | Exact counting QC per library (`total_reads`, `kept_reads`, `effective_reads`, `adapter_trimmed_reads`, `too_short_reads`, `filtered_reads`, `unique_kmers`, `singleton_kmers`, `median_insert_len`). |
| `chunks` | Active/inactive `.nsc` files (`chunk_id`, `filename`, `k`, `n_libraries`, `n_kmers`, `n_postings`, `file_bytes`, `checksum_xxh64`, `is_active`, `created_at`). |
| `chunk_libraries` | Maps `(chunk_id, local_lib_idx) -> library_id`. |

---

## Filtering and Updating Metadata

### Filterable Keys (`where` / `--where`)

`study_gse` (alias for `study_accession`), `study_accession`, `study_id`, `library_id`, `external_id`, `sample_title`, `assay_type`, `flavor`, `species`, `organism`, `taxonomy_id`, `cell_type`, `tissue`, `disease`, `genetic_perturbation`, `treatment`, `strain`, `replicate`, `library_layout`, `platform`, `is_active`, `paired_control_library_id`.

In Python, pass a scalar for equality (`{"species": "human"}`), a list/tuple/set for `IN` matching (`{"cell_type": ["U2OS", "HepG2"]}`), or `None` for `IS NULL`.

### Updatable Keys (`update_metadata` / `nasca metadata update --set`)

`sample_title`, `assay_type`, `species`, `organism`, `taxonomy_id`, `cell_type`, `tissue`, `disease`, `genetic_perturbation`, `treatment`, `strain`, `replicate`, `library_layout`, `platform`, `paired_control_library_id`, `extra_meta` (merged into `extra_meta_json`), and `extra_meta_json`.

Within `extra_meta` / `extra_meta_json`, the UMI provenance keys `umi_3p_len` and `umi_dedup` are immutable on active libraries (adding, removing, or changing their value or type raises `ValueError`; re-index with `replace=True` / `--replace` to change UMI configuration).

---

## Read-Only Database Access

`NascaDB.info()`, `NascaDB.facets()`, `NascaDB.studies()`, `NascaDB.libraries()`, `NascaDB.query()`, `NascaDB.profile()`, and `nasca serve` (`ServerState` and catalog/query API endpoints) open `catalog.sqlite` with `Catalog(db_path, read_only=True)` (`sqlite3.connect("file:<path>?mode=ro", uri=True)`), skipping directory creation, WAL setup, and schema DDL. Databases mounted on read-only filesystems or `0555`/`0444` directories can be queried safely.
