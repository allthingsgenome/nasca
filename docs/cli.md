# CLI Reference

The `nasca` command-line interface (powered by Typer) manages self-contained Nasca databases, indexes raw nascent 5′ RNA initiation FASTQs, builds optional genome mappability sidecars, serves public HTTP Query API instances, and runs local or remote aggregate and 1-bp stranded initiation queries.

```bash
nasca --help
```

## Table of Contents

- [Global Conventions](#global-conventions)
- [`nasca init`](#nasca-init)
- [`nasca info`](#nasca-info)
- [`nasca ingest-manifest`](#nasca-ingest-manifest)
- [`nasca index`](#nasca-index)
- [`nasca metadata update`](#nasca-metadata-update)
- [`nasca compact`](#nasca-compact)
- [`nasca build-mappability`](#nasca-build-mappability)
- [`nasca build-gene-index`](#nasca-build-gene-index)
- [`nasca query`](#nasca-query)
- [`nasca profile`](#nasca-profile)
- [`nasca serve`](#nasca-serve)
- [`nasca api-key generate`](#nasca-api-key-generate)
- [Exit Codes and Error Handling](#exit-codes-and-error-handling)

---

## Global Conventions

- **Database and remote target selection (`--db` / `NASCA_DB` vs. `--remote` / `NASCA_URL`):**
  - Local database management/ingestion commands (`init`, `ingest-manifest`, `index`, `metadata update`, `compact`, plus optional `--db` on `build-mappability`) accept `--db <PATH>` and fall back to the `NASCA_DB` environment variable. `nasca init` also accepts an optional positional path (`nasca init ./db`).
  - Query/inspection commands (`nasca info`, `nasca query`, `nasca profile`) accept either a local database directory or an `http://` / `https://` server URL via `--db <PATH|URL>` (or positional `DB_ARG` for `nasca info`), **or** a remote server URL via `--remote <URL>` (must start with `http://` or `https://`). `--db` (or positional `DB_ARG`) and `--remote` are mutually exclusive, and passing both a positional `DB_ARG` and a different `--db` fails with a parameter error. When neither is given, fallback order is `NASCA_DB` (path or HTTP(S) URL), then `NASCA_URL` (HTTP(S) URL). Remote requests also accept `--api-key <TOKEN>` (falling back to `NASCA_TOKEN`).
  - `nasca serve --config <PATH>` reads `server.db_path` from the TOML config and ignores ambient `NASCA_DB` unless `--db <PATH>` is passed explicitly; when `--config` is omitted, `nasca serve` uses `--db <PATH>` or falls back to `NASCA_DB`.
  - `nasca api-key generate` and `nasca build-gene-index` do not take `--db` or `--remote`.
- **Repeatable `KEY=VALUE` options:**
  - `--where KEY=VAL` (filter libraries in `query`/`profile`): repeat the flag for `AND` across keys; use commas (`--where cell_type=U2OS,HepG2`) or repeat the same key for `IN` matching. Integer columns (`library_id`, `study_id`, `taxonomy_id`, `is_active`, `paired_control_library_id`) are parsed as integers.
  - `--seq [NAME=]SEQ`: repeat to query multiple sequences; omitting `NAME=` auto-names entries `seq_0`, `seq_1`, …
  - `--meta KEY=VALUE` (in `index`): sets library metadata columns; unknown keys are stored in `extra_meta_json`.
  - `--set KEY=VALUE` (in `metadata update`): updates curated columns or nested custom keys via `--set extra_meta.KEY=VALUE`.
- **Read-only SQLite access:** local `nasca info`, `nasca query`, `nasca profile`, and `nasca serve` open `catalog.sqlite` in read-only mode (`mode=ro`) and do not write to the database directory.

```bash
export NASCA_DB=/path/to/nasca_db
nasca info
```

---

## `nasca init`

Initialize a new self-contained Nasca database directory containing `nasca.toml`, `catalog.sqlite`, and `chunks/`.

```bash
nasca init [DB_ARG] [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `DB_ARG` (positional) | `None` | Database directory path (alternative to `--db`). |
| `--db PATH` | `$NASCA_DB` | Database directory path. Must be absent or an empty directory. |
| `--k INT` | `20` | 5′-anchored *k*-mer length (`16..32`). Immutable after initialization. |
| `--chunk-target-libraries INT` | `128` | Target number of libraries per `.nsc` chunk during batch ingestion (`1..65535`). |

**Example:**

```bash
nasca init ./nasca_db --k 20 --chunk-target-libraries 128
```

---

## `nasca info`

Display summary statistics for a local or remote Nasca database (local targets open SQLite read-only; remote targets query `GET /v1/info`).

```bash
nasca info [DB_ARG] [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `DB_ARG` (positional) | `None` | Local database directory path or HTTP(S) server URL (alternative to `--db`; mutually exclusive with `--remote`). |
| `--db PATH \| URL` | `$NASCA_DB` (then `$NASCA_URL`) | Local database directory path or HTTP(S) server URL. |
| `--remote URL` | `$NASCA_URL` (if `--db` / `$NASCA_DB` unset) | Remote Nasca server URL (`http://` or `https://`). Mutually exclusive with `--db` / `DB_ARG`. |
| `--api-key TEXT` | `$NASCA_TOKEN` | Optional Bearer API key for remote servers. |
| `--json` | `False` | Emit the database summary as formatted JSON. |

**Reported fields:**
- **Local database:** `db_path`, `format_version`, `k`, `chunk_target_libraries`, `n_studies`, `n_active_libraries`, `n_inactive_libraries`, `n_active_chunks`, `n_inactive_chunks`, `total_chunk_bytes`, `total_postings`, `total_effective_reads`, `assays`, `layouts`, `flavors`, `species`. (`n_inactive_chunks` counts historical `is_active = 0` rows retained in `catalog.sqlite` after compaction; `nasca compact` already removes superseded `.nsc` files from disk, and `total_chunk_bytes` counts active chunks only.)
- **Remote server (`GET /v1/info`):** `api_version`, `format_version`, `k`, `n_studies` (active studies only), `n_active_libraries`, `n_active_chunks`, `total_chunk_bytes`, `total_postings`, `total_effective_reads`, `assays`, `layouts`, `flavors`, `species`, `genomes` (hosted reference genome IDs, `has_mappability`, `has_annotations`, `n_contigs`), and `limits` (caller tier, sync/hard locus and base-pair caps, payload byte limits, and rate/batch quotas). Local/internal fields (`db_path`, `chunk_target_libraries`, `n_inactive_libraries`, `n_inactive_chunks`) are omitted.

**Examples:**

```bash
nasca info ./nasca_db --json
nasca info --remote https://nasca.example.org --json
```

---

## `nasca ingest-manifest`

Ingest libraries, metadata, and paired controls from a tab-separated manifest (see [Manifests & Metadata](manifests-and-metadata.md)). Libraries are streamed and written in windows of `chunk_target_libraries` while catalog registration and control pairing commit atomically.

```bash
nasca ingest-manifest MANIFEST [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `MANIFEST` (required) | — | Path to a tab-separated manifest file (`meta.tsv`). |
| `--db PATH` | `$NASCA_DB` | Database directory path. |
| `--root PATH` | Manifest directory | Base directory for resolving relative `fastq_path` entries. |
| `--flavor TEXT` | `auto` | Assay flavor (`auto`, `csrna_se`, `csrna_input_se`, `csrna_pe_r1`, `csrna_input_pe_r1`, `grocap_se`, `grocap_tap_minus_se`, `grocap_pe_r1`, `grocap_tap_minus_pe_r1`, `grocap_pe_r2`, `grocap_tap_minus_pe_r2`, `procap_se`, `procap_tap_minus_se`, `procap_pe_r1`, `procap_tap_minus_pe_r1`, `procap_pe_r2`, `procap_tap_minus_pe_r2`). With `auto`, resolves from a per-row manifest `flavor` column if present, otherwise from `(assay_type, library_layout)` (where paired-end PRO-cap defaults to `procap_pe_r2` / `procap_tap_minus_pe_r2`). |
| `--adapter TEXT` | Flavor default | Override 3′ adapter prefix (`csrna_*` defaults to `AGATCGGAAGAGCACACGTCT`; `grocap_*` auto-detects from RA3, TruSeq, and Small RNA v1.5; `procap_*` auto-detects from RA3 `TGGAATTCTCGGGTGCCAAGG`, rc(RA5) `GATCGTCGGACTGTAGAACTCTGAAC`, TruSeq `AGATCGGAAGAGCACACGTCT`, and Small RNA v1.5 `TCGTATGCCGTCTTCTGCTTG`, falling back to RA3). |
| `--min-count INT` | `1` | Minimum per-library *k*-mer count to retain in the index (`>= 1`). |
| `--replace` | `False` | Soft-delete and replace active libraries with matching `external_id`. Without `--replace`, unchanged libraries (matching file MD5s/paths, flavor, and UMI settings) are skipped and changed ones raise an error. |
| `--threads INT` | `min(window, 8)` | Maximum parallel worker threads for FASTQ counting (`>= 1`). |
| `--umi-len INT` | `None` (manifest or `0`) | 5′ (TSS-mate) UMI length in bases (`0..32`; overrides manifest `umi_len` when set). |
| `--umi-3p-len INT` | `None` (manifest or `0`) | 3′ (non-TSS mate) UMI length in bases (`0..32`, paired-end only, `umi_len + umi_3p_len <= 32`; overrides manifest `umi_3p_len` when set). |
| `--umi-dedup TEXT` | `None` (manifest or `directional`) | UMI deduplication mode: `directional` (Smith et al. 2017 `umi_tools` rule) or `exact` (overrides manifest `umi_dedup` when set). |

**Example:**

```bash
nasca ingest-manifest /data/GSE199431/meta/meta.tsv \
  --db ./nasca_db \
  --root /data/GSE199431 \
  --threads 8
```

---

## `nasca index`

Index a single private or standalone library from one or more FASTQ (plain or `.fastq.gz`) lane files.

```bash
nasca index FASTQ [FASTQ ...] --id EXTERNAL_ID [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `FASTQ...` (required) | — | One or more FASTQ or gzipped FASTQ files belonging to the same logical library. |
| `--db PATH` | `$NASCA_DB` | Database directory path. |
| `--id TEXT` (required) | — | Logical library `external_id` (unique among active libraries). |
| `--assay TEXT` | `csRNA-seq` | Assay type (e.g., `csRNA-seq`, `csRNA-seq_input`, `GRO-cap`, `GRO-cap_TAP-minus`, `PRO-cap`, `PRO-cap_TAP-minus`). |
| `--flavor TEXT` | `auto` | Assay flavor (`auto`, `csrna_*`, `grocap_*`, `procap_*`). With `auto`, resolves from `(--assay, library_layout)` (automatically inferring `PAIRED` when `--mate-fastq` is passed and `library_layout` is omitted; otherwise defaults to `SINGLE` unless `--meta library_layout=PAIRED` is set). For paired-end flavors, pass the TSS-mate FASTQ lane files (`R1` for `*_pe_r1`, `R2` for `*_pe_r2`). |
| `--study TEXT` | `private` | Study accession to associate the library with. |
| `--paired-control TEXT` | `None` | `external_id` of an existing active non-signal control library to link. |
| `--adapter TEXT` | Flavor default | Custom 3′ adapter prefix. |
| `--min-count INT` | `1` | Minimum per-library *k*-mer count to index (`>= 1`). |
| `--replace` | `False` | Replace an existing active library with the same `--id`. |
| `--mate-fastq PATH` | `None` | Repeatable companion non-TSS mate FASTQ(`.gz`) lane file(s) aligned 1:1 with `FASTQ...`; required when `--umi-3p-len > 0`. Passing `--mate-fastq` with `--flavor auto` (and no explicit `--meta library_layout=...`) automatically infers `PAIRED` layout. |
| `--umi-len INT` | `0` | 5′ (TSS-mate) UMI length in bases (`0..32`). |
| `--umi-3p-len INT` | `0` | 3′ (non-TSS mate) UMI length in bases (`0..32`, paired-end only, `umi_len + umi_3p_len <= 32`). |
| `--umi-dedup TEXT` | `directional` | UMI deduplication mode: `directional` or `exact`. |
| `--meta KEY=VALUE` | `None` | Repeatable metadata entries (`species`, `cell_type`, `tissue`, `treatment`, `taxonomy_id`, `mouse_strain`/`strain`, etc.; non-schema keys go into `extra_meta_json`). |

**Example:**

```bash
# Index the input control first, then link the paired csRNA-seq sample
nasca index ctrl_L1.fastq.gz ctrl_L2.fastq.gz \
  --db ./nasca_db \
  --id MY_CTRL_1 \
  --assay csRNA-seq_input \
  --flavor csrna_input_se \
  --study MY_STUDY \
  --meta species=human --meta cell_type=K562

nasca index sig_L1.fastq.gz sig_L2.fastq.gz \
  --db ./nasca_db \
  --id MY_SIG_1 \
  --assay csRNA-seq \
  --flavor csrna_se \
  --study MY_STUDY \
  --paired-control MY_CTRL_1 \
  --meta species=human --meta cell_type=K562 --meta treatment=IFN

# Index a paired-end PRO-cap library with dual 6+6 bp UMIs (R2 TSS mate + R1 companion mate)
nasca index procap_R2.fastq.gz \
  --mate-fastq procap_R1.fastq.gz \
  --db ./nasca_db \
  --id MY_PROCAP_1 \
  --assay PRO-cap \
  --flavor procap_pe_r2 \
  --umi-len 6 --umi-3p-len 6 --umi-dedup directional \
  --study MY_STUDY \
  --meta species=human --meta cell_type=K562
```

---

## `nasca metadata update`

Patch curated or custom metadata fields in `catalog.sqlite` for an active library without re-indexing any FASTQs or rewriting `.nsc` chunks.

```bash
nasca metadata update [EXTERNAL_ID] [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `EXTERNAL_ID` (positional) | `None` | Active library `external_id` (alternative to `--id`). |
| `--db PATH` | `$NASCA_DB` | Database directory path. |
| `--id TEXT` | `None` | Active library `external_id`. |
| `--set KEY=VALUE` | `None` | Repeatable updates. Supports all updatable primary columns (`sample_title`, `assay_type`, `species`, `organism`, `taxonomy_id`, `cell_type`, `tissue`, `disease`, `genetic_perturbation`, `treatment`, `strain`, `replicate`, `library_layout`, `platform`, `paired_control_library_id`) and nested custom keys via `extra_meta.KEY=VALUE`. Nullable integer columns (`taxonomy_id`, `paired_control_library_id`) can be cleared to `NULL` by passing `""`, `none`, or `null` (case-insensitive). |

Pairing and assay invariants are enforced on update (no self-pairing, no linking to inactive or signal libraries, no attaching a control to a control library, and no changing an assay referenced as a control into a signal assay).

**Example:**

```bash
nasca metadata update GSM5972708 \
  --db ./nasca_db \
  --set treatment=IFN_gamma \
  --set cell_type=U2OS \
  --set extra_meta.batch=plate_2
```

---

## `nasca compact`

Merge active `.nsc` chunks into lexicographically sorted chunk(s) (one chunk for up to `65,535` active libraries, or partitioned into `<= 65,535`-library chunks above that limit) and physically strip soft-deleted libraries (`is_active = 0`). Query results are guaranteed byte-identical before and after compaction.

```bash
nasca compact [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--db PATH` | `$NASCA_DB` | Database directory path. |
| `--chunk-id INT` | All active chunks | Repeatable active chunk IDs to compact selectively. |

Compaction writes the new `.nsc` chunk, verifies its `xxHash64` checksum, swaps chunk pointers atomically in `catalog.sqlite`, and unlinks superseded chunk files only after SQLite commits.

**Example:**

```bash
# Compact all active chunks
nasca compact --db ./nasca_db

# Compact a subset of chunks
nasca compact --db ./nasca_db --chunk-id 1 --chunk-id 2
```

---

## `nasca build-mappability`

Build a reusable 2-bit-per-base `.nmap` genome mappability sidecar for a reference FASTA (plain or `.fa.gz`). At query time, passing `--mappability` in BED + FASTA mode masks non-unique genomic *k*-mers in $O(1)$ per base while keeping `.nsc` chunks 100% reference-free.

```bash
nasca build-mappability FASTA --out PATH [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `FASTA` (required) | — | Reference genome FASTA (`.fa`, `.fasta`, or `.fa.gz`). |
| `--out, -o PATH` (required) | — | Output `.nmap` file path. |
| `--k INT` | DB `k` if `--db` set, else `20` | *k*-mer length (`16..32`); must match the target database's `k`. |
| `--db PATH` | `$NASCA_DB` | Optional database directory used to infer `k` when `--k` is omitted. |
| `--tmp-dir PATH` | Output parent directory | Temporary directory for 256 external-sort prefix buckets (cleaned up automatically). |

**Example:**

```bash
nasca build-mappability hg38.fa.gz --db ./nasca_db --out ./hg38.k20.nmap
```

---

## `nasca build-gene-index`

Compile a GENCODE or Ensembl `.gtf` / `.gtf.gz` annotation file into a compact v2 gzipped TSV gene/exon/TSS index (`#nasca_genes_v2`, `.genes.tsv.gz`) for `GET /v1/genomes/{id}/genes` symbol autocomplete and genomic region-overlap queries in `nasca serve`. Selects one canonical representative transcript per gene (`MANE_Select` > `Ensembl_canonical` > `appris_principal_1` > `appris_principal_*` > `basic` > longest transcript) and stores merged canonical exons, CDS bounds (`cds_start`/`cds_end`), and up to 32 alternative TSS coordinates (`alt_tss`).

```bash
nasca build-gene-index --gtf PATH --out PATH [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--gtf PATH` (required) | — | Path to GENCODE/Ensembl `.gtf` or `.gtf.gz` file. |
| `--out PATH` (required) | — | Output `.genes.tsv.gz` path. |
| `--fasta PATH` | `None` | Optional reference FASTA (with adjacent `.fai`) or `.fai` file directly to filter annotations to hosted contigs. |
| `--json` | `False` | Emit build summary (`n_genes`, `n_protein_coding`, `n_exons`, `out_bytes`, `out_path`) as JSON. |

**Example:**

```bash
nasca build-gene-index \
  --gtf gencode.v50.basic.annotation.gtf.gz \
  --fasta hg38.fa \
  --out hg38.genes.tsv.gz
```

---

## `nasca query`

Execute an aggregate 5′-anchored *k*-mer query across matching libraries (against a local database or a remote `nasca serve` URL). Specify exactly one locus source: `--seq`, `--fasta`, `--bed` + `--fasta`, or (on remote servers) `--bed` + `--genome`.

```bash
nasca query [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--db PATH \| URL` | `$NASCA_DB` (then `$NASCA_URL`) | Local database directory path or HTTP(S) server URL. |
| `--remote URL` | `$NASCA_URL` (if `--db` / `$NASCA_DB` unset) | Remote Nasca server URL (`http://` or `https://`). Mutually exclusive with `--db`. |
| `--api-key TEXT` | `$NASCA_TOKEN` | Optional Bearer API key for remote servers. |
| `--seq [NAME=]SEQ` | `None` | Repeatable raw DNA sequence (optionally named). |
| `--fasta PATH` | `None` | FASTA file (`.fa` or `.fa.gz`): queried directly when `--bed` is omitted, or used as the local reference genome when `--bed` is set. |
| `--bed PATH` | `None` | BED file (`.bed` or `.bed.gz`, 3+ columns; requires `--fasta` locally, or either `--genome` or `--fasta` against a remote server). |
| `--genome TEXT` | `None` | Server-hosted reference genome ID (e.g., `hg38`) for remote BED queries without a local `--fasta`. Valid only with `--bed` against a remote server; mutually exclusive with `--fasta` and `--mappability`. |
| `--mappability PATH` | `None` | Optional local `.nmap` sidecar (supported only with local `--bed` + `--fasta`, both locally and against remote servers). |
| `--use-mappability / --no-mappability` | `None` (server default) | Override hosted genome `.nmap` mappability masking; valid only with remote `--bed` + `--genome` queries (defaults ON when the hosted genome provides `.nmap`; passing `--use-mappability` on a genome without `.nmap` fails with HTTP `422`). |
| `--where KEY=VAL[,VAL2...]` | All active libraries | Repeatable metadata filters (see [Global Conventions](#global-conventions)). |
| `--include-input / --no-include-input` | `--include-input` | Attach linked paired controls as sibling columns/layers on signal rows rather than standalone rows. |
| `--stranded / --no-stranded` | `--no-stranded` | Restrict BED queries to the column-6 strand (`+` or `-`; `.` still queries both strands). |
| `--min-run-count INT` | `1` | Minimum count per `(k-mer, library)` posting to include. |
| `--max-runs-fraction FLOAT` | `None` | Mask *k*-mers appearing in strictly more than this fraction of matched signal libraries `[0.0, 1.0]`. |
| `--max-kmer-cpm FLOAT` | `None` | Mask *k*-mers exceeding this CPM in any matched signal library `(>= 0.0)`. |
| `--mask-low-complexity / --no-mask-low-complexity` | `--no-mask-low-complexity` | Enable NCBI DUST low-complexity *k*-mer masking. |
| `--mask-softmasked / --no-mask-softmasked` | `--no-mask-softmasked` | Mask lowercase (`a`/`c`/`g`/`t`) bases in input sequences or FASTA windows. |
| `--pseudocount FLOAT` | `0.5` | CPM pseudocount used for `log2fc_over_input`. |
| `--dense / --no-dense` | `--no-dense` | Include zero-count `(library, locus)` rows in tabular output (`.parquet`, `.tsv`, `.csv`, stdout). |
| `--out, -o PATH` | stdout (TSV) | Output path: `.parquet`, `.tsv`, `.csv`, or `.h5ad` (sparse `AnnData`). |

**Examples:**

```bash
# Score BED peaks locally with genome mappability and export AnnData
nasca query \
  --db ./nasca_db \
  --bed promoters.bed \
  --fasta hg38.fa \
  --mappability hg38.k20.nmap \
  --where species=human \
  --where assay_type=csRNA-seq \
  --out promoters.h5ad

# Query BED peaks against a remote server using its hosted hg38 genome + .nmap
nasca query \
  --remote https://nasca.example.org \
  --bed promoters.bed \
  --genome hg38 \
  --where species=human \
  --out promoters.parquet

# Query raw allele-specific sequences and stream TSV to stdout
nasca query \
  --db ./nasca_db \
  --seq ref=ACGTACGTACGTACGTACGTACGT \
  --seq alt=ACGTACGTACGTACGTACGTACGG \
  --where cell_type=U2OS,HepG2
```

---

## `nasca profile`

Execute a 1-bp position-resolved stranded initiation profile query across loci (against a local database or a remote `nasca serve` URL). Returns per-base `(plus_count, minus_count)`, within-locus *k*-mer multiplicities, mask flags, and (when paired controls exist) `(input_plus_count, input_minus_count)`.

```bash
nasca profile [OPTIONS]
```

Accepts the same target (`--db`, `--remote`, `--api-key`), locus (`--seq`, `--fasta`, `--bed` + `--fasta` or `--genome`, `--mappability`, `--use-mappability / --no-mappability`), `--where`, `--include-input`, `--stranded`, and masking/filter options as [`nasca query`](#nasca-query), except `--pseudocount` and `--dense` do not apply, and `--out, -o` supports `.parquet`, `.tsv`, or `.csv` (defaulting to TSV on stdout).

**Examples:**

```bash
# Local BED + FASTA + mappability profile
nasca profile \
  --db ./nasca_db \
  --bed tss_windows.bed \
  --fasta hg38.fa \
  --mappability hg38.k20.nmap \
  --where cell_type=U2OS \
  --out tss_profiles.parquet

# Remote hosted-genome profile
nasca profile \
  --remote https://nasca.example.org \
  --bed tss_windows.bed \
  --genome hg38 \
  --where cell_type=U2OS \
  --out tss_profiles.parquet
```

---

## `nasca serve`

Start the single-process FastAPI + Uvicorn HTTP Query API server (`workers=1`) backed by a persistent Rust `QueryEngine`. Opens `catalog.sqlite` in read-only mode (`mode=ro`). Requires the optional `nasca[server]` dependencies (`fastapi>=0.115`, `pydantic>=2.9`, `uvicorn>=0.32`). See [Serving Nasca Publicly](serving.md) for configuration and hosting details.

```bash
nasca serve [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--config, -c PATH` | `None` | Path to a `nasca-server.toml` configuration file (see [`examples/nasca-server.example.toml`](../examples/nasca-server.example.toml)). |
| `--db PATH` | Config `server.db_path`, else `$NASCA_DB` | Public Nasca database directory. When `--config` is passed, `--db` overrides `server.db_path` and ambient `NASCA_DB` is **ignored**. When `--config` is omitted, either `--db` or `NASCA_DB` is required (using default server, engine, and limit settings). |
| `--host TEXT` | `127.0.0.1` (or config `server.host`) | Bind host override. |
| `--port INT` | `8765` (or config `server.port`) | Bind TCP port override. |
| `--web-dir PATH` | Config `server.web_dir` | Optional external built static frontend (SPA) directory (must contain `index.html`) to serve alongside `/v1/*`; forces `serve_web = true` and is mutually exclusive with `--no-web`. |
| `--no-web` | `False` | Disable static frontend (SPA) serving (API-only mode); mutually exclusive with `--web-dir`. |

**Examples:**

```bash
# Start with a full TOML server config (recommended)
nasca serve --config ~/nasca-server.toml

# Quick local server without a TOML config (binds 127.0.0.1:8765)
nasca serve --db ./public_nasca_db --port 8765
```

---

## `nasca api-key generate`

Generate a random `nsc_...` Bearer token and print both the one-time `NASCA_TOKEN=...` export and its SHA-256 hashed `[[keys]]` TOML block for `auth.keys_file` (never commit tokens or `keys.toml` to git). Does not require `--db`.

```bash
nasca api-key generate --id KEY_ID [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--id TEXT` (required) | — | Non-empty human-readable identifier for the API key (must be unique across configured keys). |
| `--tier TEXT` | `collaborator` | Access tier: `collaborator` (higher locus/bp ceilings and rate/batch quotas) or `admin` (collaborator ceilings, exempt from rate/batch throttling, and authorized for `POST /v1/admin/reload` and viewing any job). |

**Examples:**

```bash
nasca api-key generate --id alice --tier collaborator
nasca api-key generate --id ops_admin --tier admin
```

---

## Exit Codes and Error Handling

- Exit code `0`: command succeeded.
- Exit code `1`: operational, validation, remote API, I/O, SQLite, or Polars error (prints `Error: <message>` to `stderr`).
- Exit code `2`: invalid CLI arguments or usage error (Typer/Click parameter validation).
