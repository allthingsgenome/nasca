<p align="center">
  <img src="assets/logo.png" alt="Nasca" width="560" />
</p>

<p align="center">
  <strong>Reference-free, 5′-anchored <em>k</em>-mer indexing engine for bulk nascent RNA initiation sequencing.</strong>
</p>

<p align="center">
  <a href="https://nasca.allthingsgenome.org"><strong>Web Portal &amp; Public Atlas</strong></a> ·
  <a href="https://nasca.allthingsgenome.org/docs"><strong>Interactive OpenAPI Docs</strong></a> ·
  <a href="packages/nasca-client/README.md"><strong>Pure-Python Client</strong></a> ·
  <a href="docs/cli.md"><strong>CLI &amp; API Docs</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://github.com/allthingsgenome/nasca/actions/workflows/ci.yml"><img src="https://github.com/allthingsgenome/nasca/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
</p>

Nasca indexes raw trimmed nascent 5′ initiation FASTQs directly into compact, memory-mapped, chunked CSR binary indices (`.nsc`) paired with a decoupled SQLite metadata catalog (`catalog.sqlite`). Score thousands to tens of thousands of candidate loci, genomic BED intervals, or arbitrary DNA sequences across hundreds of libraries—with strand-specific 1-bp TSS resolution and first-class paired input-control normalization—in seconds on a single workstation.

Nasca powers the live [**Nasca Atlas**](https://nasca.allthingsgenome.org) (**1,290+ libraries** across **270+ studies**, **29 species**, and **>30B effective reads** of `csRNA-seq`, `PRO-cap`, `GRO-cap`, and paired controls with hosted `hg38` and `mm39` genomes), openly queryable from the browser or programmatically over HTTP(S) with no API key required.

## Table of Contents

| Section | Contents |
| --- | --- |
| [**Overview**](#overview) | Design overview, 5′-anchored *k*-mers, paired controls, mappability, public serving, and workstation performance |
| [**Public Nasca Atlas (Web & API)**](#public-nasca-atlas-web--api) | Live web portal (`nasca.allthingsgenome.org`) and querying via `nasca-client`, Python (`RemoteNascaDB`), or `curl` |
| [**Installation**](#installation) | Prerequisites, `pixi` setup (recommended), `maturin` / `pip` source builds, and pure-Python `nasca-client` |
| [**Quick Start**](#quick-start) | End-to-end workflow from `nasca init` and `ingest-manifest` / `index` to aggregate queries and 1-bp TSS profiles |
| [**Using the CLI**](#using-the-cli) | [Initialize and Inspect a Database](#initialize-and-inspect-a-database) · [Ingest Manifests and Index Libraries](#ingest-manifests-and-index-libraries) · [Update Metadata and Compact Chunks](#update-metadata-and-compact-chunks) · [Build Genome Sidecars](#build-genome-sidecars-nmap-mappability--genestsvgz-gene-index) · [Run Aggregate Queries and 1-bp TSS Profiles](#run-aggregate-queries-and-1-bp-tss-profiles) · [Serve a Public Query API and Query Remotely](#serve-a-public-query-api-and-query-remotely) |
| [**Using the Python API**](#using-the-python-api) | [Initialize, Ingest, and Inspect](#initialize-ingest-and-inspect) · [Aggregate Queries and Exports](#aggregate-queries-and-exports) · [Group Aggregation Across Metadata](#group-aggregation-across-metadata) · [1-bp Stranded Initiation Profiles](#1-bp-stranded-initiation-profiles) · [Read-Only Catalog Inspection](#read-only-catalog-inspection) · [Remote Querying and Catalog Discovery](#remote-querying-and-catalog-discovery) |
| [**Documentation**](#documentation) | [CLI Reference](docs/cli.md) · [Python API](docs/python-api.md) · [Serving & Public API](docs/serving.md) · [Pure-Python Client](packages/nasca-client/README.md) · [Manifests & Metadata](docs/manifests-and-metadata.md) · [Query Semantics](docs/query-semantics.md) · [Architecture & Formats](docs/architecture.md) |
| [**Development and Testing**](#development-and-testing) | Building the Rust extension, Clippy linting, Rust/Python test suites, and microbenchmarks |

---

## Overview

Measuring transcription initiation across hundreds of public and private nascent RNA datasets normally requires storing terabytes of BAMs/BigWigs, looping over files sample by sample, manually normalizing library sizes, and re-aligning raw FASTQs whenever querying non-reference alleles, divergent strains, viruses, or synthetic constructs.

Nasca adapts the chunked CSR inverted *k*-mer index design of **Malva** (*León-Periñán, Karaiskos, & Rajewsky, Nature 2026*) specifically for quantitative 5′ nascent RNA initiation:

- **Exact 5′-anchored, strand-preserving *k*-mers:** Trims 3′ Illumina adapters and indexes the exact 5′ `insert[0..k]` (default `k = 20`, configurable `16..32`), preserving single-nucleotide TSS coordinates and `+` / `−` strand specificity without genome alignment.
- **Quantitative bulk counts, UMI deduplication & paired controls:** Stores exact per-library counts (with optional 5′/3′ UMI `directional` or `exact` deduplication) and `effective_reads` for instant CPM normalization, automatically attaching linked controls (`csRNA-seq_input`, `GRO-cap_TAP-minus`, `PRO-cap_TAP-minus`) to compute stranded and total `net_cpm` and `log2fc_over_input`.
- **Optional exact genome mappability (`.nmap`):** Build a reusable 2-bit-per-base mappability sidecar per reference FASTA (`nasca build-mappability`) to mask non-unique genomic *k*-mers in $O(1)$ during BED + FASTA queries while keeping `.nsc` indices 100% reference-free.
- **Incremental, chunk-invariant, read-only-safe:** Append new studies as independent `.nsc` chunks, edit curated metadata in SQLite without re-indexing, compact chunks anytime with byte-identical query outputs, and query read-only database directories safely.
- **Public Query API & zero-Rust client (`nasca serve` / `nasca-client`):** Serve a public-only database over HTTP(S) with a persistent Rust `QueryEngine`, optional hosted reference genomes (`--genome`), API-key access tiers, and zero-downtime hot-reload, while collaborators query via unified `NascaDB("https://...")`, `nasca --remote`, or the standalone pure-Python [`nasca-client`](packages/nasca-client/README.md) package (no Rust toolchain required).
- **Fast workstation throughput:** On a 16-core workstation (validated against `GSE199431`), Nasca compresses raw FASTQs to **< 1% of gzipped input size**, achieves **`r > 0.999` Pearson/Spearman concordance** against `bowtie2` (`MAPQ >= 20`) 5′ start counts, and scores **20,000 × 200 bp loci in ~0.9 s (36 libraries) / ~9.7 s (500 libraries, ~2.8 GB peak RSS)** into sparse `AnnData` (`.h5ad`), `Polars`, `Pandas`, or Parquet.

See [Architecture & Binary Formats](docs/architecture.md), [Query Semantics](docs/query-semantics.md), and [Serving & Public API](docs/serving.md) for details.

---

## Public Nasca Atlas (Web & API)

Explore nascent transcription initiation across **1,290+ public `csRNA-seq`, `PRO-cap`, and `GRO-cap` libraries** (270+ studies, 29 species, hosted `hg38` and `mm39` reference genomes with `.nmap` mappability and v2 gene/exon/TSS annotations) directly at:

- **Web Portal:** [`https://nasca.allthingsgenome.org`](https://nasca.allthingsgenome.org)
- **Public Query API Base URL:** `https://nasca.allthingsgenome.org` (interactive Swagger/OpenAPI spec at [`/docs`](https://nasca.allthingsgenome.org/docs))

No account or API key is required for anonymous public queries (`60 req/min`, up to `10,000` aggregate query loci or `200` 1-bp profile loci per request; large scans transparently run as async `202 Accepted` jobs).

### 1. Query with the Pure-Python CLI (`nasca-client`, No Rust Needed)

```bash
pip install "nasca-client[anndata] @ git+https://github.com/allthingsgenome/nasca.git#subdirectory=packages/nasca-client"

export NASCA_URL="https://nasca.allthingsgenome.org"

# Inspect corpus stats, hosted genomes (hg38, mm39), and filterable facets
nasca-client info --json
nasca-client facets

# Score BED intervals on hosted hg38 (server-side FASTA + .nmap mappability by default)
nasca-client query \
  --bed promoters.bed \
  --genome hg38 \
  --where species=human \
  --where assay_type=csRNA-seq \
  --out promoters.parquet

# Reference-free allele / enhancer / viral sequence query
nasca-client query \
  --seq ref=ACTGGCTAGCATGCTAGCATGCTAGC \
  --seq alt=ACTGGCTAGCATGCTAGCATGCTAGG \
  --where cell_type=K562,U2OS

# Extract 1-bp stranded TSS initiation profiles
nasca-client profile \
  --bed top_promoters.bed \
  --genome hg38 \
  --where cell_type=K562 \
  --out profiles.parquet
```

### 2. Query from Python (`RemoteNascaDB` or `NascaDB`)

```python
from nasca_client import RemoteNascaDB  # or: from nasca import NascaDB

with RemoteNascaDB("https://nasca.allthingsgenome.org") as db:
    print(db.info()["n_active_libraries"], db.info()["genomes"])

    # Hosted hg38 BED query -> QueryResult (Polars, Pandas, SciPy CSR, or AnnData)
    res = db.query(
        bed="promoters.bed",
        genome="hg38",
        where={"species": "human", "assay_type": "csRNA-seq"},
        include_input=True,
    )
    by_cell = res.aggregate_by(["cell_type"], metric="log2fc_over_input", agg="median")
    res.write("promoters.h5ad")

    # 1-bp stranded initiation profile
    prof = db.profile(bed="top_promoters.bed", genome="hg38", where={"cell_type": "K562"})
    prof.write("profiles.parquet")
```

### 3. Query Directly over HTTP (`curl` / R / Any Language)

```bash
# Corpus summary, hosted genomes, and request limits
curl -fsS https://nasca.allthingsgenome.org/v1/info | python3 -m json.tool

# Gene symbol autocomplete (hosted hg38 v2 gene/exon/TSS index)
curl -fsS "https://nasca.allthingsgenome.org/v1/genomes/hg38/genes?q=MYC&limit=5"

# Hosted-genome aggregate query (supports format: "json", "parquet", or "nasca-bin")
curl -fsS -X POST https://nasca.allthingsgenome.org/v1/query \
  -H "Content-Type: application/json" \
  -d '{
    "genome": "hg38",
    "bed_intervals": [{"chrom": "chr8", "start": 127735400, "end": 127736400, "name": "MYC_prom"}],
    "where": {"species": "human", "cell_type": "K562"},
    "format": "json"
  }'
```

See [`packages/nasca-client/README.md`](packages/nasca-client/README.md) and [`docs/serving.md`](docs/serving.md) for all endpoints (`/v1/query`, `/v1/profile`, `/v1/catalog/*`, `/v1/genomes/{id}/{sequence,genes}`, async `/v1/jobs/*`), Parquet responses, and self-hosting instructions.

---

## Installation

### Prerequisites

- **Recommended (Linux `linux-64`):** [`pixi`](https://pixi.sh) (manages Python 3.11–3.12, the Rust toolchain, C compiler, `maturin`, and all scientific Python dependencies reproducibly from [`pixi.toml`](pixi.toml)). On macOS (`osx-arm64`), use Option 2 (`maturin` / `pip`) or install pure-Python `nasca-client`.
- **Alternative (pip / maturin — Linux & macOS):** Python `>=3.11,<3.13`, Rust toolchain (`cargo`/`rustc`), C compiler, and `maturin>=1.8.3,<2.0`.

### Option 1: Install with `pixi` (Recommended)

From the cloned repository root:

```bash
# Create the environment and compile the Rust extension (release mode, editable install)
pixi run build-ext

# Verify CLI and test suites
pixi run nasca --help
pixi run test-rust
pixi run test-py
```

### Option 2: Build from Source with `maturin` / `pip`

Inside an existing Python 3.11–3.12 virtual environment with a Rust toolchain installed, install the local [`packages/nasca-client`](packages/nasca-client/README.md) subpackage first (it is a workspace dependency not published on PyPI):

```bash
pip install "maturin>=1.8.3,<2.0"
pip install -e ./packages/nasca-client
maturin develop --release

# Include optional [server] dependencies when hosting `nasca serve`:
# maturin develop --release --extras server
# Or non-editable install:
# pip install ./packages/nasca-client && pip install ".[server]"

nasca --help
```

Runtime Python dependencies declared in [`pyproject.toml`](pyproject.toml): `anndata`, `httpx`, `nasca-client` (local subpackage at [`packages/nasca-client`](packages/nasca-client/README.md)), `numpy`, `pandas`, `polars`, `pyarrow`, `scipy`, `tomli-w`, and `typer`. Optional extras: `[server]` (`fastapi`, `pydantic`, `uvicorn`, required for `nasca serve`) and `[dev]` (`pytest`).

For client-only machines querying a remote `nasca serve` instance (no Rust toolchain required), install [`packages/nasca-client`](packages/nasca-client/README.md) directly:

```bash
pip install "git+https://github.com/allthingsgenome/nasca.git#subdirectory=packages/nasca-client"
# Include optional [anndata] extra for .to_pandas(), .to_anndata(), and .h5ad export:
pip install "nasca-client[anndata] @ git+https://github.com/allthingsgenome/nasca.git#subdirectory=packages/nasca-client"
# Or from a local clone:
pip install "./packages/nasca-client[anndata]"
```

---

## Quick Start

A typical end-to-end workflow initializes a database, ingests a local TSV manifest or standalone FASTQs, optionally builds a genome mappability sidecar, and runs aggregate and 1-bp profile queries:

```bash
# 1. Initialize a new database (default k=20, 128 libraries/chunk)
export NASCA_DB=./nasca_db
nasca init

# 2. Ingest a TSV manifest (auto-classifies & links paired input controls)
nasca ingest-manifest /path/to/GSE199431/meta/meta.tsv --root /path/to/GSE199431 --threads 8
# Or index individual FASTQ files directly:
# nasca index sample_R1.fastq.gz --id SAMPLE_1 --assay csRNA-seq --meta species=human --meta cell_type=U2OS

# 3. (Optional, one-time per reference genome) Build a .nmap mappability sidecar
nasca build-mappability hg38.fa.gz --out hg38.k20.nmap

# 4. Score candidate BED peaks across human csRNA-seq libraries -> sparse AnnData
nasca query \
  --bed candidate_peaks.bed \
  --fasta hg38.fa.gz \
  --mappability hg38.k20.nmap \
  --where species=human \
  --where assay_type=csRNA-seq \
  --out peak_scores.h5ad

# 5. Extract 1-bp stranded TSS initiation profiles -> Parquet
nasca profile \
  --bed top_promoters.bed \
  --fasta hg38.fa.gz \
  --mappability hg38.k20.nmap \
  --where cell_type=U2OS \
  --out promoter_profiles.parquet
```

---

## Using the CLI

Local database subcommands accept `--db <PATH>` or read the `NASCA_DB` environment variable. Read/query subcommands (`info`, `query`, `profile`) also accept HTTP(S) server URLs via `--db` or `--remote <URL>` / `NASCA_URL` (with optional `--api-key` / `NASCA_TOKEN`). When `nasca serve --config <TOML>` is used, ambient `NASCA_DB` is ignored unless `--db` is passed explicitly (`nasca api-key generate` and `nasca build-gene-index` take no `--db`). For complete flag tables and edge cases, see the [CLI Reference](docs/cli.md).

### Initialize and Inspect a Database

```bash
# Create an empty database directory (k must be in 16..32 and is immutable per DB)
nasca init ./nasca_db --k 20 --chunk-target-libraries 128

# Print summary counts, active chunks, assays, and species (opens read-only)
nasca info ./nasca_db
nasca info ./nasca_db --json
```

### Ingest Manifests and Index Libraries

**Batch ingestion from a TSV manifest** (groups multi-lane rows by `external_id`/`gsm`/`srr`, isolates `enriched.*` columns inside `extra_meta_json`, resolves `paired_sample_external_id`/`paired_sample_gsm`/`paired_sample_srr`, and skips unchanged libraries on re-run):

```bash
nasca ingest-manifest meta.tsv \
  --db ./nasca_db \
  --root /data/GSE199431 \
  --threads 8
```

**Index a standalone/private library** (supports multiple lane FASTQ or `.fastq.gz` files, custom 3′ adapters, and linking to an existing control library):

```bash
# Index input control first
nasca index ctrl_R1.fastq.gz \
  --db ./nasca_db \
  --id CTRL_01 \
  --assay csRNA-seq_input \
  --flavor csrna_input_se \
  --study MY_STUDY \
  --meta species=human --meta cell_type=K562

# Index paired csRNA-seq signal library
nasca index sig_L1.fastq.gz sig_L2.fastq.gz \
  --db ./nasca_db \
  --id SIG_01 \
  --assay csRNA-seq \
  --flavor csrna_se \
  --study MY_STUDY \
  --paired-control CTRL_01 \
  --meta species=human --meta cell_type=K562 --meta treatment=IFN

# Index paired-end private library (pass the TSS-bearing R1 mate FASTQ(s))
nasca index sig_pe_R1.fastq.gz \
  --db ./nasca_db \
  --id SIG_PE_01 \
  --assay csRNA-seq \
  --flavor csrna_pe_r1 \
  --study MY_STUDY \
  --meta species=human --meta cell_type=K562

# Index GRO-cap + paired TAP-minus control (auto-resolves flavor and 3' adapter)
nasca index grocap_ctrl.fastq.gz \
  --db ./nasca_db \
  --id GC_CTRL_01 \
  --assay GRO-cap_TAP-minus \
  --study MY_GROCAP \
  --meta species=human --meta cell_type=K562

nasca index grocap_sig.fastq.gz \
  --db ./nasca_db \
  --id GC_SIG_01 \
  --assay GRO-cap \
  --paired-control GC_CTRL_01 \
  --study MY_GROCAP \
  --meta species=human --meta cell_type=K562

# Index paired-end PRO-cap with dual 6+6 bp UMIs (R2 TSS mate + R1 companion mate)
nasca index procap_R2.fastq.gz \
  --mate-fastq procap_R1.fastq.gz \
  --db ./nasca_db \
  --id PC_SIG_01 \
  --assay PRO-cap \
  --flavor procap_pe_r2 \
  --umi-len 6 --umi-3p-len 6 --umi-dedup directional \
  --study MY_PROCAP \
  --meta species=human --meta cell_type=K562
```

See [Manifests, Metadata & Catalog Schema](docs/manifests-and-metadata.md) for the full TSV column specification and `--replace` semantics.

### Update Metadata and Compact Chunks

```bash
# Patch curated or custom extra_meta fields without re-indexing FASTQs
nasca metadata update SIG_01 \
  --db ./nasca_db \
  --set treatment=IFN_gamma \
  --set extra_meta.batch=plate_2

# Merge active .nsc chunks and physically strip soft-deleted libraries
nasca compact --db ./nasca_db

# Or compact specific chunk IDs only
nasca compact --db ./nasca_db --chunk-id 1 --chunk-id 2
```

### Build Genome Sidecars (`.nmap` Mappability & `.genes.tsv.gz` Gene Index)

Build a `.nmap` mappability sidecar once per reference genome FASTA (`.fa` or `.fa.gz`) matching your database's `k`, and optionally compile a GENCODE/Ensembl GTF into a compact v2 canonical gene/exon/TSS index (`.genes.tsv.gz`) for `nasca serve`'s `/v1/genomes/{id}/genes` endpoint:

```bash
nasca build-mappability hg38.fa.gz --db ./nasca_db --out hg38.k20.nmap

# Optional: compile GENCODE/Ensembl GTF -> compact v2 gene/exon/TSS index for hosted genomes
nasca build-gene-index --gtf gencode.v50.basic.annotation.gtf.gz --fasta hg38.fa --out hg38.genes.tsv.gz
```

### Run Aggregate Queries and 1-bp TSS Profiles

`nasca query` and `nasca profile` support three local locus input modes: `--seq [NAME=]SEQ`, `--fasta <file>`, or `--bed <file> --fasta <genome> [--mappability <file.nmap>]`. When querying a remote server, they also support `--bed <file> --genome <id> [--use-mappability/--no-mappability]` using server-hosted reference genomes.

```bash
# Raw DNA sequences (reference-free: alleles, viral elements, synthetic constructs)
nasca query \
  --db ./nasca_db \
  --seq ref=ACTGGCTAGCATGCTAGCATGCTAGC \
  --seq alt=ACTGGCTAGCATGCTAGCATGCTAGG \
  --where cell_type=U2OS,HepG2 \
  --out allele_counts.parquet

# BED + FASTA with mappability, softmasking, DUST, and signal-only ubiquity filtering
nasca query \
  --db ./nasca_db \
  --bed enhancers.bed \
  --fasta hg38.fa.gz \
  --mappability hg38.k20.nmap \
  --where species=human \
  --stranded \
  --mask-softmasked \
  --mask-low-complexity \
  --min-run-count 2 \
  --max-runs-fraction 0.5 \
  --out enhancers.h5ad

# 1-bp stranded TSS initiation profile (writes TSV to stdout if --out is omitted)
nasca profile \
  --db ./nasca_db \
  --bed promoters.bed \
  --fasta hg38.fa.gz \
  --mappability hg38.k20.nmap \
  --where cell_type=U2OS \
  --out profiles.tsv
```

Supported output extensions:
- `nasca query --out`: `.parquet`, `.tsv`, `.csv`, `.h5ad` (pass `--dense` to include zero rows in tabular formats).
- `nasca profile --out`: `.parquet`, `.tsv`, `.csv`.

### Serve a Public Query API and Query Remotely

Host a public-only Nasca database over HTTP with `nasca serve` (requires the `[server]` extra outside `pixi`) and optionally generate Bearer API keys:

```bash
# Optional: generate a hashed API key snippet for keys.toml (--tier collaborator|admin)
nasca api-key generate --id alice --tier collaborator

# Start the persistent FastAPI + Uvicorn server (default bind: 127.0.0.1:8765)
nasca serve --config nasca-server.toml
# Or serve directly without a config file:
# nasca serve --db ./public_nasca_db --host 127.0.0.1 --port 8765
```

Query a remote server from full `nasca` using `--remote <URL>` (or `NASCA_URL` / an HTTP(S) `--db` URL, plus optional `--api-key` / `NASCA_TOKEN`):

```bash
nasca info --remote https://nasca.allthingsgenome.org --json

# Hosted-genome BED query (server-side FASTA + .nmap mappability by default; pass --no-mappability to disable)
nasca query \
  --remote https://nasca.allthingsgenome.org \
  --bed promoters.bed \
  --genome hg38 \
  --where species=human \
  --out promoters.parquet

# Remote 1-bp stranded TSS profile
nasca profile \
  --remote https://nasca.allthingsgenome.org \
  --bed top_promoters.bed \
  --genome hg38 \
  --where cell_type=K562 \
  --out profile.parquet
```

On client machines without a Rust toolchain, install the standalone pure-Python [`nasca-client`](packages/nasca-client/README.md) CLI (`info`, `facets`, `studies`, `libraries`, `query`, `profile`). See [Serving & Public API](docs/serving.md) and [`examples/nasca-server.example.toml`](examples/nasca-server.example.toml) for configuration, hosted genomes, and hot-reload details.

---

## Using the Python API

`NascaDB` exposes the complete workflow against local databases (`NascaDB("./nasca_db")`) and remote Query API servers (`NascaDB("https://...")`, or standalone `RemoteNascaDB`), returning sparse `QueryResult` and `ProfileResult` objects that interoperate directly with `polars`, `pandas`, `scipy.sparse`, and `anndata`. See the [Python API Reference](docs/python-api.md) for every method and schema.

### Initialize, Ingest, and Inspect

```python
from nasca import NascaDB

db = NascaDB("./nasca_db")
db.init(k=20, chunk_target_libraries=128)

# Batch ingest a local TSV manifest
summary = db.ingest_manifest(
    "meta.tsv",
    root_dir="/data/GSE199431",
    threads=8,
)
print(summary)

# Or index a standalone library directly
db.index_library(
    fastq_paths=["sig_L1.fastq.gz", "sig_L2.fastq.gz"],
    external_id="SIG_01",
    assay_type="csRNA-seq",
    paired_control_id="CTRL_01",
    metadata={"species": "human", "cell_type": "K562", "treatment": "IFN"},
)

# Inspect database metadata (read-only) and optionally compact chunks
print(db.info())
db.compact()

# Optional one-time genome mappability sidecar
db.build_mappability("hg38.fa.gz", "hg38.k20.nmap")
```

### Aggregate Queries and Exports

```python
from nasca import NascaDB

db = NascaDB("./nasca_db")

# Score BED intervals against human csRNA-seq libraries with paired input controls
res = db.query(
    bed="promoters.bed",
    fasta="hg38.fa.gz",
    mappability="hg38.k20.nmap",
    where={"species": "human", "assay_type": "csRNA-seq"},
    include_input=True,
    mask_softmasked=True,
    pseudocount=0.5,
)

print(res.shape)            # (n_obs, n_loci)
print(res.obs.head())       # Library metadata, pairing flags, and QC metrics
print(res.var.head())       # Locus coordinates + n_kmers_total / masked / hit_any

# Access sparse SciPy CSR matrices directly
cpm_csr = res.total_cpm                 # float32 CSR
lfc_csr = res.log2fc_over_input         # float32 CSR (when has_paired_input=True)

# Export to Polars, Pandas, AnnData, or disk (.parquet, .tsv, .csv, .h5ad)
df_pl = res.to_polars()                 # Sparse tidy long table (dense=True includes zeros)
df_pd = res.to_pandas()
adata = res.to_anndata()                # X=total_cpm, layers=counts/plus/minus/input/net/log2fc
res.write("promoters.h5ad")
```

You can also query raw DNA sequences directly without any reference genome:

```python
res_alleles = db.query(
    sequences=[
        ("enhancer_ref", "ACTGGCTAGCATGCTAGCATGCTAGC"),
        ("enhancer_alt", "ACTGGCTAGCATGCTAGCATGCTAGG"),
    ],
    where={"cell_type": ["U2OS", "HepG2"]},
)
```

### Group Aggregation Across Metadata

Use `QueryResult.aggregate_by(...)` to summarize across metadata groups without losing implicit zero-count libraries from the group denominator or median:

```python
by_cell = res.aggregate_by(
    columns=["cell_type", "treatment"],
    metric="log2fc_over_input",  # or "cpm", "net_cpm", "plus_cpm", "minus_cpm", "counts", ...
    agg="median",                # "mean", "median", "sum", or "max"
)
print(by_cell)
```

### 1-bp Stranded Initiation Profiles

```python
prof = db.profile(
    bed="top_promoters.bed",
    fasta="hg38.fa.gz",
    mappability="hg38.k20.nmap",
    where={"cell_type": "U2OS"},
    include_input=True,
)

prof_df = prof.to_polars()
# Columns: locus_id, chrom, genomic_pos, pos, library_id, external_id,
#          plus_count, minus_count, locus_multiplicity_plus/minus,
#          is_masked_plus/minus, input_plus_count, input_minus_count
prof.write("top_promoters_profile.parquet")
```

### Read-Only Catalog Inspection

```python
from nasca import Catalog

with Catalog("./nasca_db", read_only=True) as cat:
    human_libs = cat.query_libraries(filters={"species": "human"}, include_files=True)
    active_chunks = cat.get_active_chunks()
```

### Remote Querying and Catalog Discovery

Pass an `http://` or `https://` URL to `NascaDB` (or import `RemoteNascaDB` directly from `nasca` or pure-Python [`nasca-client`](packages/nasca-client/README.md)) to inspect metadata and run queries over HTTP(S). The catalog discovery methods (`facets()`, `studies()`, `libraries()`) work identically on both local and remote `NascaDB` instances; local/write methods (`init`, `index_library`, `compact`, etc.) raise `NotImplementedError` in remote mode.

```python
from nasca import NascaDB  # or: from nasca_client import RemoteNascaDB

with NascaDB("https://nasca.allthingsgenome.org") as db:  # reads NASCA_TOKEN if api_key=None
    print(db.info())
    print(db.facets()["cell_type"][:10])
    print(db.studies(limit=20, offset=0))
    print(db.libraries(where={"species": "human"}, limit=50, offset=0))

    # Hosted-genome BED query (server-side FASTA + .nmap by default; use_mappability=False to disable)
    res = db.query(
        bed="promoters.bed",
        genome="hg38",
        where={"species": "human", "assay_type": "csRNA-seq"},
    )
    prof = db.profile(
        bed="top_promoters.bed",
        genome="hg38",
        where={"cell_type": "K562"},
    )
```

---

## Documentation

| Guide | Contents |
|---|---|
| [CLI Reference](docs/cli.md) | Every `nasca` subcommand, option default, repeatable flag syntax, and exit code. |
| [Python API Reference](docs/python-api.md) | Full reference for `NascaDB`, `RemoteNascaDB`, `QueryResult`, `ProfileResult`, `Catalog`, `NascaConfig`, `nasca.fasta`, `nasca.genes`, and `nasca._core`. |
| [Serving & Public API](docs/serving.md) | Hosting a headless Query API (`nasca serve`), pure-Python `nasca-client`, API keys, hosted reference genomes, and live hot-reload. |
| [Pure-Python Client (`nasca-client`)](packages/nasca-client/README.md) | Standalone zero-Rust client installation, `nasca-client` CLI commands, `RemoteNascaDB`, local `.nmap` note, and client exceptions. |
| [Manifests & Metadata](docs/manifests-and-metadata.md) | TSV manifest columns, curated vs. `enriched.*` isolation, control pairing invariants, `catalog.sqlite` schema, and read-only access. |
| [Query Semantics](docs/query-semantics.md) | 5′-anchored strand geometry, BED flank extension, masking/filter rules, CPM/`net_cpm`/`log2fc_over_input` formulas, and `aggregate_by` zero handling. |
| [Architecture & Formats](docs/architecture.md) | Crate/module layout, assay flavors & 3′ trimming, `.nsc` and `.nmap` binary formats, parallel execution, compaction, and benchmarks. |

---

## Development and Testing

```bash
# Build/update the Rust extension
pixi run build-ext

# Lint and run Rust unit tests
pixi run cargo clippy --workspace --all-targets -- -D warnings
pixi run test-rust

# Run Python test suite
pixi run test-py

# Run synthetic performance microbenchmark
pixi run python tests/benchmarks/bench_review_fixes.py
```

See [Architecture & Development](docs/architecture.md#development-testing-and-benchmarks) for the full `GSE199431` alignment concordance and 500-library benchmark harness.

---

## License

Nasca and `nasca-client` are released under the [MIT License](LICENSE).
