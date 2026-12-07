# Architecture, Binary Formats, and Development

Nasca pairs a Rust indexing and query engine (`nasca-core`) with PyO3 Python bindings (`nasca-py`), a SQLite WAL metadata catalog, a Python/Typer user layer and FastAPI query server (`nasca`), and a pure-Python remote client (`nasca-client`), adapting the chunked CSR inverted *k*-mer index design of **Malva** (*León-Periñán, Karaiskos, & Rajewsky, Nature 2026*) for quantitative, strand-specific 5′ nascent RNA initiation sequencing.

## Table of Contents

- [Repository Layout](#repository-layout)
- [Database Directory Layout](#database-directory-layout)
- [Assay Flavors and Read Preprocessing](#assay-flavors-and-read-preprocessing)
- [Chunk Binary Format (`.nsc`)](#chunk-binary-format-nsc)
- [Mappability Sidecar Format (`.nmap`)](#mappability-sidecar-format-nmap)
- [Parallel Query Execution and Compaction](#parallel-query-execution-and-compaction)
- [Development, Testing, and Benchmarks](#development-testing-and-benchmarks)

---

## Repository Layout

```text
nasca/
├── Cargo.toml                         # Rust workspace manifest
├── pyproject.toml                     # Python package & maturin config
├── pixi.toml                          # Reproducible linux-64 pixi environment & tasks
├── LICENSE                            # MIT License
├── .github/workflows/ci.yml           # GitHub Actions CI (Rust, Python, standalone nasca-client)
├── assets/
│   └── logo.png                       # Project logo
├── crates/
│   ├── nasca-core/
│   │   ├── src/
│   │   │   ├── lib.rs                 # NascaError enum & module exports
│   │   │   ├── kmer.rs                # 2-bit MSB-first encoding, RollingKmer, homopolymer, DUST
│   │   │   ├── flavor.rs              # Assay flavors, 3' adapter trimming, FASTQ streaming counter
│   │   │   ├── chunk.rs               # .nsc writer, mmap ChunkReader, LRU block cache, ChunkCursor
│   │   │   ├── compact.rs             # Windowed multi-chunk lexicographic compaction
│   │   │   ├── mappability.rs         # External-sort .nmap builder & mmap MappabilityReader
│   │   │   ├── query.rs               # Batched parallel query_aggregate, query_profile, Rust FASTA/BED loader
│   │   │   ├── engine.rs              # Persistent QueryEngine (QueryLane, ChunkSpec, ReloadStats) & hot-reload
│   │   │   └── io_util.rs             # Atomic temp files, auto-gzip reader, streaming xxHash64
│   │   └── tests/
│   │       └── engine_tests.rs        # Rust integration tests for QueryEngine lanes & concurrent reload
│   └── nasca-py/src/lib.rs            # PyO3 module (nasca._core) with GIL release
├── python/nasca/
│   ├── __init__.py                    # Public exports
│   ├── config.py                      # nasca.toml validation & init_db
│   ├── catalog.py                     # SQLite WAL catalog (read-write & read-only)
│   ├── fasta.py                       # BED/FASTA/sequence locus preparation & HostedGenomeIndex
│   ├── genes.py                       # GENCODE/Ensembl canonical TSS & exon gene index builder/reader
│   ├── ingest.py                      # Windowed manifest ingestion, private indexing, compaction
│   ├── query.py                       # NascaDB (local & remote delegation), resolve_scan_libraries, result re-exports
│   ├── cli.py                         # Typer CLI (`nasca`)
│   └── server/
│       ├── __init__.py                # FastAPI + Uvicorn query server package (`nasca serve`)
│       ├── app.py                     # FastAPI app factory (`create_app`) & HTTP endpoints
│       ├── auth.py                    # API key verification, proxy IP handling & rate limits
│       ├── config.py                  # `nasca serve` TOML configuration dataclasses & loader
│       ├── jobs.py                    # Bounded in-process async job queue & TTL-managed storage
│       ├── schemas.py                 # Pydantic v2 request schemas
│       └── state.py                   # ServerState (QueryEngine, hosted genomes, request-driven reload)
├── packages/nasca-client/
│   ├── LICENSE                        # MIT License
│   ├── README.md                      # Pure-Python client guide
│   ├── pyproject.toml                 # Pure-Python `nasca-client` subpackage manifest
│   └── src/nasca_client/
│       ├── __init__.py                # Public exports (`RemoteNascaDB`, results, exceptions)
│       ├── client.py                  # Pure-Python HTTP client (`RemoteNascaDB`)
│       ├── cli.py                     # Pure-Python Typer CLI (`nasca-client`)
│       ├── exceptions.py              # Typed remote client exception hierarchy
│       ├── loci_io.py                 # Pure-Python BED/FASTA parsing & local flanked extraction
│       ├── results.py                 # Shared QueryResult, ProfileResult, sparse enrichment & exports
│       └── wire.py                    # `nasca-bin` (NSCBIN01 zstd), JSON & `prepared_loci` wire codecs
├── examples/
│   └── nasca-server.example.toml      # Example `nasca serve` configuration
├── docs/                              # User, API, semantics, serving, and architecture docs
└── tests/                             # Pytest suite + GSE199431 validation & microbenchmarks
```

---

## Database Directory Layout

A Nasca database is a self-contained directory:

```text
<nasca_db>/
├── nasca.toml          # Immutable DB config (format_version=1, k=20, chunk_target_libraries=128)
├── catalog.sqlite      # Studies, libraries, files, pairings, QC stats, and chunk registry (WAL)
└── chunks/
    ├── chunk_000001.nsc
    ├── chunk_000002.nsc
    └── ...
```

Optional `.nmap` reference-genome mappability sidecars are stored outside the `.nsc` index (for example next to reference genomes) and passed at query time so the sequence index itself stays completely reference-free.

---

## Assay Flavors and Read Preprocessing

### Supported Flavors

| Flavor | Layout | 5′ TSS Mate & Orientation | Default UMIs (5′ / 3′) | Default 3′ Adapter Prefix |
|---|---|---|---|---|
| `csrna_se` | Single-end (`SINGLE`) | R1, sense (as-is) | `0` / `0` | `AGATCGGAAGAGCACACGTCT` |
| `csrna_input_se` | Single-end (`SINGLE`) | R1, sense (as-is) | `0` / `0` | `AGATCGGAAGAGCACACGTCT` |
| `csrna_pe_r1` | Paired-end (`PAIRED`) | R1, sense (as-is) | `0` / `0` | `AGATCGGAAGAGCACACGTCT` |
| `csrna_input_pe_r1` | Paired-end (`PAIRED`) | R1, sense (as-is) | `0` / `0` | `AGATCGGAAGAGCACACGTCT` |
| `grocap_se` | Single-end (`SINGLE`) | R1, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / TruSeq / v1.5) |
| `grocap_tap_minus_se` | Single-end (`SINGLE`) | R1, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / TruSeq / v1.5) |
| `grocap_pe_r1` | Paired-end (`PAIRED`) | R1, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / TruSeq / v1.5) |
| `grocap_tap_minus_pe_r1` | Paired-end (`PAIRED`) | R1, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / TruSeq / v1.5) |
| `grocap_pe_r2` | Paired-end (`PAIRED`) | R2, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / TruSeq / v1.5) |
| `grocap_tap_minus_pe_r2` | Paired-end (`PAIRED`) | R2, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / TruSeq / v1.5) |
| `procap_se` | Single-end (`SINGLE`) | R1, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / rc(RA5) / TruSeq / v1.5) |
| `procap_tap_minus_se` | Single-end (`SINGLE`) | R1, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / rc(RA5) / TruSeq / v1.5) |
| `procap_pe_r1` | Paired-end (`PAIRED`) | R1, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / rc(RA5) / TruSeq / v1.5) |
| `procap_tap_minus_pe_r1` | Paired-end (`PAIRED`) | R1, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / rc(RA5) / TruSeq / v1.5) |
| `procap_pe_r2` | Paired-end (`PAIRED`) | R2, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / rc(RA5) / TruSeq / v1.5) |
| `procap_tap_minus_pe_r2` | Paired-end (`PAIRED`) | R2, sense (as-is) | `0` / `0` | `TGGAATTCTCGGGTGCCAAGG` (auto-detects RA3 / rc(RA5) / TruSeq / v1.5) |

`FlavorConfig` records `layout` (`SINGLE` / `PAIRED`), `tss_mate` (`R1` / `R2`), `orientation` (`sense` / `antisense`), `umi_len` (5′ TSS-mate UMI length), `umi_3p_len` (3′ non-TSS-mate UMI length), `umi_dedup` (`directional` / `exact`), default `adapter_prefix`, and optional `candidate_adapters`, exposed to Python via `nasca._core.flavor_defaults(flavor)`. Orthogonal UMI options (`--umi-len`, `--umi-3p-len`, `--umi-dedup`) work with any flavor subject to `umi_len + umi_3p_len <= 32` (with `umi_3p_len > 0` requiring a `PAIRED` flavor). Whenever `layout == SINGLE` or `umi_3p_len == 0`, paired-end flavors use **TSS-mate-only streaming**: only the TSS-bearing mate (`R1` or `R2`) is streamed through the Rust *k*-mer counter and registered in `library_files`. When `umi_3p_len > 0`, Nasca streams both mates in strict lockstep, verifying equal read counts and matching normalized base read IDs across R1 and R2.

### Per-Read Counting Pipeline (`crates/nasca-core/src/flavor.rs`)

1. **Multi-lane streaming & optional 3′ adapter auto-detection:** All FASTQ / `.fastq.gz` lane files for a logical library stream sequentially (auto-detecting gzip magic bytes and supporting multi-member gzip streams). When `--adapter` is omitted on flavors with `candidate_adapters`, Nasca skips the leading `umi_len` bases and samples up to 20,000 reads to detect the dominant 3′ adapter using strong internal matches (`>= 10 bp`, `<= 1` mismatch, `>= 0.5%` hit rate, `>= 2×` separation over runner-up, with an i7-linker P7 guard on Small RNA v1.5):
   - `grocap_*`: RA3 (`TGGAATTCTCGGGTGCCAAGG`, fallback), TruSeq (`AGATCGGAAGAGCACACGTCT`), Small RNA v1.5 (`TCGTATGCCGTCTTCTGCTTG`).
   - `procap_*`: RA3 (`TGGAATTCTCGGGTGCCAAGG`, fallback), reverse-complement RA5/VRA5 (`GATCGTCGGACTGTAGAACTCTGAAC`), TruSeq (`AGATCGGAAGAGCACACGTCT`), Small RNA v1.5 (`TCGTATGCCGTCTTCTGCTTG`).
   The resolved `adapter_seq` is persisted in `catalog.sqlite`. Passing an explicit `--adapter` bypasses auto-detection.
2. **5′ / 3′ UMI extraction & 3′ adapter trimming:**
   - When `umi_len > 0`, the leading `umi_len` bases on the TSS mate are stripped and 2-bit encoded into a `u64` UMI key; reads shorter than `umi_len` increment `too_short_reads`, and non-ACGT bases (`N`) in the 5′ UMI increment `filtered_reads`.
   - When `umi_3p_len > 0`, the companion non-TSS mate streams in lockstep; its leading `umi_3p_len` bases are packed alongside the 5′ UMI into the same 2-bit `u64` (`umi_len + umi_3p_len <= 32`), with too-short or non-ACGT 3′ UMIs incrementing `too_short_reads` / `filtered_reads`.
   - The post-5′-UMI sequence is scanned for the resolved 3′ adapter prefix (`min_adapter_overlap = 8`, `max_adapter_mismatches = 1`; custom adapters shorter than 8 bp use exact internal matching of length `adapter.len()`) plus exact trailing 4–7 bp overhangs at the 3′ end. When an adapter match is found and `umi_3p_len > 0`, `umi_3p_len` additional bases are subtracted upstream of the adapter start to prevent 3′-UMI bleed-through into short inserts (`< k`).
3. **Length & quality filtering:**
   - Trimmed biological inserts shorter than `k` increment `too_short_reads`.
   - 5′-anchored `insert[0..k]` containing any non-ACGT base (`N`) or forming a pure homopolymer increments `filtered_reads`.
   - Surviving *k*-mers are 2-bit MSB-first encoded (`A=00, C=01, G=10, T=11`) into `u64` so numeric order equals DNA lexicographic order.
4. **UMI deduplication, lossless counting & QC invariants:**
   - Without UMIs (`umi_len == 0 && umi_3p_len == 0`), counts accumulate directly into `HashMap<u64, u32>`, saturating at `u32::MAX` (default `min_count = 1`, retaining singletons), and `effective_reads == kept_reads`.
   - With UMIs enabled (`umi_len > 0 || umi_3p_len > 0`), reads accumulate into `HashMap<(u64, u64), u32>` keyed by `(kmer, packed_umi)`, sorted flat by `kmer`, and collapsed per *k*-mer using either:
     - `directional` (default; Smith et al. 2017 `umi_tools` rule: edges from parent UMI to Hamming-1 child UMI whenever `count(parent) >= 2 * count(child) - 1`, grouped transitively into connected molecules via pairwise scan for `m <= 64` or an $O(m \cdot L)$ neighbor map for `m > 64`), or
     - `exact` (distinct packed UMI count per *k*-mer).
   - `total_reads == kept_reads + too_short_reads + filtered_reads` always holds (pre-deduplication read accounting).
   - `effective_reads` stores the **post-deduplication molecule sum** across all surviving *k*-mers (computed before `min_count` filtering), serving as the exact CPM denominator in queries.

---

## Chunk Binary Format (`.nsc`)

Each `.nsc` file is an immutable, little-endian, memory-mapped CSR inverted index supporting up to `65,535` libraries per chunk (default target: `128`):

```text
+--------------------------------------------------------------------------+
| Fixed Header (64 bytes): magic "NASCA001", version=1, k, B=512,          |
|   B_p=4096, P=1024, n_kmers (N), n_postings (Z), n_libraries (R),        |
|   flags=0, footer_offset, reserved zeros                                 |
+--------------------------------------------------------------------------+
| Library Table: R * u32 mapping local_lib_idx (0..R-1) -> library_id      |
+--------------------------------------------------------------------------+
| Sequence Array I: N sorted u64 k-mers in zstd delta blocks (B=512)       |
+--------------------------------------------------------------------------+
| Pointer Array P: N+1 u64 posting offsets in zstd delta blocks (B=512)    |
+--------------------------------------------------------------------------+
| Postings Array D (blocks of B_p=4096, zstd level 3):                     |
|   - D_libs:   u16 local_lib_idx (block-level zigzag-delta ULEB128)       |
|   - D_counts: u32 exact counts (ULEB128 varint)                          |
+--------------------------------------------------------------------------+
| Hierarchical Page Index H: multi-level max-k-mer index (P=1024)          |
+--------------------------------------------------------------------------+
| Footer: page_index_offset (u64, 8 B) + block offset tables               |
|   (I, P, D_libs, D_counts) + xxHash64 (8 B)                              |
+--------------------------------------------------------------------------+
```

Chunk writes are atomic (sibling temp file -> `fsync` -> `rename`), and `verify_chunk` validates the header, reserved bytes, page directory, and streaming `xxHash64` checksum.

---

## Mappability Sidecar Format (`.nmap`)

`nasca build-mappability` builds a compact genome-wide uniqueness bitset in bounded RAM using a two-pass external bucket sort:

1. **Pass 1:** Streams the reference FASTA (plain or `.fa.gz`) on both `+` and `−` strands using `RollingKmer`, partitioning valid *k*-mers into 256 top-8-bit temporary disk buckets.
2. **Parallel bucket sort:** Sorts each bucket in parallel under a 2 GiB soft memory budget and extracts all *k*-mers with total genome-wide multiplicity $\ge 2$.
3. **Pass 2:** Re-streams the FASTA and packs 2 bits per genomic base (`bit 0` = `+` strand unique, `bit 1` = `−` strand unique), writing atomically with magic `"NMAP0001"`, contig table `(name, length, bit_offset)`, `contig_digest_xxh64`, and trailing `xxHash64` checksum.

At query time, `MappabilityReader` memory-maps the `.nmap` file, validates `k` and the FASTA contig table, and resolves position masks in $O(1)$ per base.

Optional `.genes.tsv.gz` sidecars (`#nasca_genes_v2`, built via `nasca build-gene-index`) store 13-column canonical gene models (`gene_id`, `symbol`, `biotype`, `chrom`, `strand`, `tss`, `tx_start`, `tx_end`, `cds_start`, `cds_end`, merged `exons`, `transcript_id`, and up to 32 deduplicated `alt_tss` sites) for `GET /v1/genomes/{id}/genes` symbol autocomplete and region-overlap annotation queries.

---

## Parallel Query Execution and Compaction

- **Batched parallel query (`crates/nasca-core/src/query.rs`):**
  1. Deduplicates all surviving query *k*-mers across loci into a sorted `Vec<u64>` with locus/strand/position back-references.
  2. Partitions sorted *k*-mers into batches (default `batch_size = 65,536`) processed by persistent Rayon worker threads, each maintaining hot `ChunkCursor`s (reusing `LruCache` and `zstd::bulk::Decompressor` instances across batches) and a single `FxHasher`-backed accumulator `HashMap<(u32, u32), [u32; 3]>`.
  3. Merges postings across all active chunks per *k*-mer before applying `min_run_count`, `max_runs_fraction`, and `max_kmer_cpm`, ensuring 100% chunk-layout invariance.
- **Persistent `QueryEngine` (`crates/nasca-core/src/engine.rs`):** Holds an immutable `Arc<ChunkSnapshot>` of open `Arc<ChunkReader>` instances behind an `RwLock` and dispatches queries onto two isolated Rayon thread pools (`QueryLane::Interactive` and `QueryLane::Batch`), preventing large batch scans from starving short interactive lookups (applying `default_cache_blocks` when `cache_blocks == 0`; `nasca serve` defaults to `8` blocks per cursor vs. `64` locally). `reload_chunks(specs)` is serialized by a mutex, reuses unchanged open chunks keyed by `(path, file_bytes, checksum_xxh64)`, opens and verifies only new `.nsc` files, and swaps the `Arc<ChunkSnapshot>` atomically so in-flight queries complete safely on their retained snapshot without downtime. In `nasca serve`, `ServerState` (`python/nasca/server/state.py`) drives request-throttled catalog checks and on-demand `ensure_libraries_loaded` reloads; see [Serving & Remote API](serving.md).
- **Windowed compaction (`crates/nasca-core/src/compact.rs`):** Merges selected chunks lexicographically in posting-budgeted windows, reusing posting buffers via direct `local_to_out` lookup tables and stripping soft-deleted libraries (`is_active = 0`).

---

## Development, Testing, and Benchmarks

All Linux (`linux-64`) builds and tests use [`pixi.toml`](../pixi.toml) (on macOS, install `./packages/nasca-client` and build via `maturin develop --release --extras dev,server`):

```bash
# Rebuild the compiled Rust extension (release profile, editable install)
pixi run build-ext

# Run Rust linter and unit tests
pixi run cargo clippy --workspace --all-targets -- -D warnings
pixi run test-rust

# Run Python test suite
pixi run test-py
```

### Benchmarks and End-to-End Validation

- **Synthetic microbenchmark** (parallel `query_aggregate`, irregular FASTA slicing, vectorized `profile()`, batched mappability, Rust `.fa.gz` `PreparedLoci`, and sparse `to_polars()`):
  ```bash
  pixi run python tests/benchmarks/bench_review_fixes.py
  ```
- **End-to-end GSE199431 validation suite** (36-library ingest & byte-identical compaction, biological promoter/miRNA signals, bowtie2 + samtools MAPQ $\ge 20$ alignment concordance, and 20,000-peak × 200-bp 36-lib / 500-lib throughput & RSS benchmarks; requires local GSE199431 FASTQs and bowtie2/samtools Apptainer images):
  ```bash
  pixi run python tests/benchmarks/validate_gse199431.py --help
  ```
