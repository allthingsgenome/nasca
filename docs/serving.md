# Serving Nasca (`nasca serve` + `nasca-client`)

This guide explains how to expose a **public-only** Nasca database over HTTP(S) from a workstation or server so collaborators and external tools can query it with zero Rust compiler required on client machines.

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [1. Prepare a Public-Only Database & Optional Hosted Genomes](#1-prepare-a-public-only-database--optional-hosted-genomes)
- [2. Configure `nasca-server.toml` & Optional API Keys](#2-configure-nasca-servertoml--optional-api-keys)
- [3. Run `nasca serve` Locally & Smoke-Test](#3-run-nasca-serve-locally--smoke-test)
- [4. Fronting with a Reverse Proxy or Tunnel](#4-fronting-with-a-reverse-proxy-or-tunnel)
- [5. Querying from Collaborator Machines (`nasca-client` & `nasca --remote`)](#5-querying-from-collaborator-machines-nasca-client--nasca---remote)
- [6. Live Updates & Hot-Reload](#6-live-updates--hot-reload)

---

## Architecture Overview

- **`nasca serve`** runs a single-process FastAPI + Uvicorn HTTP server bound to `127.0.0.1:8765`, backed by a persistent Rust `QueryEngine` (`Arc<ChunkReader>` handles + isolated interactive & batch Rayon thread pools).
- **Zero-downtime live hot-reload:** You can continue running `nasca ingest-manifest`, `nasca index`, `nasca metadata update`, and `nasca compact` on the live DB; `nasca serve` checks for chunk/catalog changes automatically on incoming catalog and query requests (and forces an immediate reload if newly ingested libraries are queried), swapping open chunk snapshots safely while in-flight queries finish.
- **Sync + Async HTTP execution:** Small interactive queries return `200 OK` immediately; large multi-thousand-locus BED queries return `202 Accepted` and run in a bounded in-process background queue so traffic stays inside reverse-proxy timeout and payload limits.
- **Zero-Rust client (`nasca-client`):** External collaborators install the pure-Python `packages/nasca-client` package on macOS, Linux, Windows, or Colab in seconds and receive the exact same `QueryResult` and `ProfileResult` objects as local `NascaDB`.

---

## 1. Prepare a Public-Only Database & Optional Hosted Genomes

> **Privacy boundary:** Keep unpublished or private lab libraries in a separate local Nasca database directory. Serve only a public-only database directory with `nasca serve`.

The server automatically omits local filesystem paths (`db_path`, `library_files.fastq_path`), excludes soft-deleted `is_active = 0` libraries/studies, and strips internal keys listed in `strip_extra_meta_keys`.

### Optional: Prepare Hosted Reference Genomes (`--genome hg38`)

Hosting uncompressed reference genomes lets collaborators upload tiny BED files (~100 KB) without downloading multi-GB FASTAs or `.nmap` files:

```bash
# 1. Decompress reference FASTA (nasca serve rejects .fa.gz to prevent per-query decompression)
gzip -dc hg38.fa.gz > /data/genomes/hg38.fa

# 2. Create .fai index (samtools faidx)
samtools faidx /data/genomes/hg38.fa

# 3. Build matching .nmap mappability sidecar once per k
pixi run nasca build-mappability /data/genomes/hg38.fa --db /path/to/public_nasca_db --out /data/genomes/hg38.k20.nmap

# 4. Optional: build compact v2 GENCODE gene/exon/TSS index for /v1/genomes/{id}/genes search & region annotations
pixi run nasca build-gene-index --gtf gencode.v50.basic.annotation.gtf.gz --fasta /data/genomes/hg38.fa --out /data/genomes/hg38.genes.tsv.gz
```

When a hosted genome includes a `.nmap` sidecar, remote BED queries enable mappability masking **by default** (`use_mappability=True`). Callers can opt out with `--no-mappability` / `use_mappability=False`; requesting `use_mappability=True` on a genome without `.nmap` returns HTTP `422`. When `annotations` is configured under `[genomes.<id>]`, `GET /v1/info` advertises `"has_annotations": true` and enables `GET /v1/genomes/{id}/genes` (symbol autocomplete & genomic region TSS overlap) alongside `GET /v1/genomes/{id}/sequence`.

---

## 2. Configure `nasca-server.toml` & Optional API Keys

Copy [`examples/nasca-server.example.toml`](../examples/nasca-server.example.toml) and adjust paths:

```bash
cp examples/nasca-server.example.toml ~/nasca-server.toml
```

### Access Control Modes

- **Open public URL (default):** `require_api_key = false`. Anyone with the URL can query immediately, protected by IP rate limits (`60 req/min`, `10 batch jobs/hour`) and fail-fast locus caps (`10,000` query loci / `200` profile loci).
- **Optional higher-quota collaborator keys & admin reload keys:** Generate hashed tokens (never commit `keys.toml` to git):

```bash
pixi run nasca api-key generate --id alice --tier collaborator
pixi run nasca api-key generate --id ops_admin --tier admin
```

Paste the `[[keys]]` blocks into a `chmod 600` file (e.g., `~/nasca-keys.toml`) and set `keys_file = "/path/to/nasca-keys.toml"` under `[auth]`. Flip `require_api_key = true` at any time if you want instant invite-only mode.

---

## 3. Run `nasca serve` Locally & Smoke-Test

In a `pixi` environment, the server dependencies are already installed. In non-`pixi` Python environments (`pip`/virtualenv), install the local client subpackage and optional `nasca[server]` extra (`fastapi>=0.115`, `pydantic>=2.9`, `uvicorn>=0.32`) first:

```bash
pip install ./packages/nasca-client
pip install ".[server]"
```

Start the server with a TOML config file (recommended) or directly against a public DB directory:

```bash
pixi run nasca serve --config ~/nasca-server.toml

# Quick local run without a TOML file (uses default 127.0.0.1:8765 and default limits):
# pixi run nasca serve --db /path/to/public_nasca_db --host 127.0.0.1 --port 8765
```

**CLI overrides & `NASCA_DB` precedence:** `nasca serve` accepts `--config / -c <PATH>`, `--db <PATH>`, `--host <TEXT>`, `--port <INT>`, `--web-dir <PATH>`, and `--no-web` (see [`docs/cli.md#nasca-serve`](cli.md#nasca-serve)). When `--config` is passed, `--db` overrides `server.db_path` and ambient `NASCA_DB` is **ignored** (preventing a shell `NASCA_DB` pointing at a private DB from leaking into a configured public server). When `--config` is omitted, `--db` or `NASCA_DB` is required.

Verify locally:

```bash
curl -s http://127.0.0.1:8765/v1/health | python -m json.tool
curl -s http://127.0.0.1:8765/v1/info | python -m json.tool
curl -s http://127.0.0.1:8765/v1/catalog/facets | python -m json.tool
```

> **Invite-only mode (`require_api_key = true`):** `/v1/health` always remains unauthenticated, but `/v1/info`, `/v1/catalog/*`, `/v1/genomes/*`, `/v1/query`, `/v1/profile`, and `/v1/jobs/*` return HTTP `401` without a valid Bearer key. Pass `-H "Authorization: Bearer $NASCA_TOKEN"` when smoke-testing with `require_api_key = true`.

Interactive OpenAPI docs are served automatically at `http://127.0.0.1:8765/docs`.

### Optional: Serving an External Static Frontend (`--web-dir`)

`nasca serve` runs headless (API-only) when no static frontend directory is configured. If you build an external single-page application, pass `--web-dir /path/to/dist` (or set `serve_web = true` and `web_dir = "/path/to/dist"` under `[server]`) to serve `index.html` and static assets on the same origin while reserving `/v1/*`, `/health`, `/docs`, `/redoc`, and `/openapi.json` for FastAPI. Pass `--no-web` or set `serve_web = false` to disable static file serving.

---

## 4. Fronting with a Reverse Proxy or Tunnel

Bind `nasca serve` strictly to loopback (`host = "127.0.0.1"`, `port = 8765`) and terminate TLS in front of it using Caddy, Nginx, or an outbound tunnel (`cloudflared tunnel --url http://127.0.0.1:8765`). Note that `server.trust_cloudflare_headers` defaults to `true` in code (reading `CF-Connecting-IP` only when the peer socket is loopback); explicitly set `trust_cloudflare_headers = false` (as shown in [`examples/nasca-server.example.toml`](../examples/nasca-server.example.toml)) when fronting with Nginx/Caddy without Cloudflare so spoofed headers cannot bypass per-IP rate limiting.

---

## 5. Querying from Collaborator Machines (`nasca-client` & `nasca --remote`)

### Pure-Python Collaborator Install (Zero Rust Compiler Needed)

On any macOS, Linux, Windows, or Google Colab environment:

```bash
pip install "git+https://github.com/allthingsgenome/nasca.git#subdirectory=packages/nasca-client"
# Add '[anndata]' if you want .to_anndata() / .h5ad export:
pip install "nasca-client[anndata] @ git+https://github.com/allthingsgenome/nasca.git#subdirectory=packages/nasca-client"
```

**CLI (`nasca-client`):**

`nasca-client` provides six subcommands—`info`, `facets`, `studies`, `libraries`, `query`, and `profile`—each accepting `--url` (default `$NASCA_URL`) and optional `--api-key` (default `$NASCA_TOKEN`). Both `query` and `profile` accept `--seq [NAME=]SEQ`, `--fasta`, `--bed` + `--genome` (with `--use-mappability` / `--no-mappability`), or `--bed` + local `--fasta`:

```bash
export NASCA_URL="https://nasca.example.org"
# Optional higher-quota collaborator token:
# export NASCA_TOKEN="nsc_..."

nasca-client info --json
nasca-client facets
nasca-client studies --limit 50 --offset 0
nasca-client libraries --where species=human --limit 50 --offset 0
nasca-client query --bed promoters.bed --genome hg38 --where species=human --out promoters.parquet
nasca-client query --seq ref=ACTGGCTAGCATGCTAGCATGCTAGC --seq alt=ACTGGCTAGCATGCTAGCATGCTAGG
nasca-client profile --bed top_promoters.bed --genome hg38 --where cell_type=K562 --out profile.parquet
```

> **Local `.nmap` note:** In a standalone pure-Python `nasca-client` install, passing a local `--mappability <.nmap>` with local `--bed` + `--fasta` raises `NascaValidationError` because `.nmap` readers live in `nasca._core`. Use a server-hosted `--genome` (which applies the server's `.nmap` automatically) or install the full `nasca` package.

**Python (`RemoteNascaDB` or unified `NascaDB`):**

`RemoteNascaDB(url, *, api_key=None, timeout=60.0, poll_interval=0.25, max_wait=600.0)` exposes `.health()`, `.info()`, `.facets()`, `.studies(limit=100, offset=0)`, `.libraries(where=None, limit=100, offset=0)`, `.query(..., prefer_async=False)`, and `.profile(..., prefer_async=False)`, automatically reading `NASCA_TOKEN` when `api_key=None` and polling HTTP `202` jobs transparently. Failures raise typed exceptions from `nasca_client.exceptions` (`NascaRemoteError`, `NascaAuthError`, `NascaValidationError`, `NascaPayloadTooLargeError`, `NascaRateLimitError`, `NascaServerBusyError`, `NascaJobFailedError`, `NascaTimeoutError`). See [`docs/python-api.md`](python-api.md) for complete signatures and exception details.

```python
from nasca_client import RemoteNascaDB

with RemoteNascaDB("https://nasca.example.org") as db:  # reads $NASCA_TOKEN if api_key omitted
    print(db.health())
    print(db.info())
    print(db.facets()["cell_type"][:10])
    print(db.studies(limit=20)["total"])
    print(len(db.libraries(where={"species": "human"}, limit=20)["libraries"]))

    # Hosted genome BED query (uses server-side hg38 .fa + .nmap by default)
    res = db.query(bed="promoters.bed", genome="hg38", where={"species": "human"})
    print(res.shape)
    by_cell = res.aggregate_by(["cell_type"], metric="log2fc_over_input", agg="median")

    # 1-bp stranded initiation profile
    prof = db.profile(bed="top_promoters.bed", genome="hg38", where={"cell_type": "K562"})

    # Reference-free allele / enhancer / viral sequence query
    alleles = db.query(
        sequences=[
            ("ref", "ACTGGCTAGCATGCTAGCATGCTAGC"),
            ("alt", "ACTGGCTAGCATGCTAGCATGCTAGG"),
        ]
    )
```

Full `nasca` installations also support remote targets directly on `nasca info`, `nasca query`, and `nasca profile` via `--remote <URL>` (or an HTTP(S) `--db` / `NASCA_URL`) and `--api-key <TOKEN>`, as well as unified `NascaDB("https://nasca.example.org", api_key=...)` for `.info()`, `.facets()`, `.studies()`, `.libraries()`, `.query()`, and `.profile()` (see [`docs/cli.md`](cli.md) and [`docs/python-api.md`](python-api.md)):

```bash
nasca info --remote https://nasca.example.org --json
nasca query --remote https://nasca.example.org --bed promoters.bed --genome hg38 --out promoters.parquet
nasca profile --remote https://nasca.example.org --bed top_promoters.bed --genome hg38 --out profile.parquet
```

**Direct `curl` / R / Non-Python Callers:**

- **Catalog endpoints:** `GET /v1/health`, `GET /v1/info`, `GET /v1/catalog/facets`, `GET /v1/catalog/studies?limit=100&offset=0`, and `GET /v1/catalog/libraries?where_json=%7B%22species%22%3A%22human%22%7D&limit=100&offset=0`.
- **Hosted genome sequence & gene annotation endpoints:**
  - `GET /v1/genomes/{genome}/sequence?chrom=chr8&start=127735000&end=127736000&include_mappability=true`: slices 0-based half-open `[start, end)` DNA (`<= 25,000` bp) from a hosted genome FASTA, returning `{genome, chrom, start, end, sequence}` plus `masked_plus_runs` and `masked_minus_runs` (relative `[a, b)` masked runs or `null`) when `include_mappability=true` (`404` for unknown genome, `422` for invalid contig/bounds).
  - `GET /v1/genomes/{genome}/genes`: requires `[genomes.<id>].annotations` (`404` if genome or annotations are unavailable). Accepts two mutually exclusive query modes (mixing or omitting both returns `422`), plus `limit` (`1..100`, default `15`):
    - Symbol / Ensembl ID autocomplete: `?q=MYC&limit=15` (`q` up to 128 chars) -> `{"genome": "...", "genes": [{gene_id, symbol, biotype, chrom, strand, tss, tx_start, tx_end, transcript_id}, ...]}`.
    - Genomic region overlap: `?chrom=chr8&start=127735000&end=127742000&limit=40` -> returns full v2 exon/CDS gene models including `cds_start`, `cds_end`, region-clipped `exons` (`[[start, end], ...]`), and in-region `alt_tss` coordinates.
- **`POST /v1/query` & `POST /v1/profile` locus schemas** (specify exactly one locus source; unknown keys are rejected with HTTP `422`):
  - `"sequences": [["locus_id", "ACGT..."], ...]`
  - Hosted genome BED: `"genome": "hg38"` plus either `"bed_intervals": [{"chrom": "chr1", "start": 1000, "end": 1200, "name": "p1", "strand": "+"}]` (`name`/`strand` optional) or `"bed_text": "chr1\t1000\t1200\tp1\t0\t+\n"`, with optional `"use_mappability": true | false`.
  - `"prepared_loci"`: zstd+base64 columnar buffers (`{encoding: "zstd+base64", mask_softmasked, buffer_lengths, data_b64, locus_meta}`), used automatically by `RemoteNascaDB` for local `bed=` + `fasta=`.
- **Response formats:**
  - `POST /v1/query` defaults to `"format": "json"` (`{k, pseudocount, has_paired_input, obs, var, entries}`), and also supports `"format": "parquet"` (`application/vnd.apache.parquet`, tidy non-zero rows for Polars/DuckDB/R `arrow::read_parquet()`) and `"format": "nasca-bin"` (`application/vnd.nasca.result+zstd`, compact `NSCBIN01` framed zstd used by `RemoteNascaDB`).
  - `POST /v1/profile` defaults to `"format": "json"` (`{"rows": [...]}`) and also supports `"format": "parquet"`.
- **Asynchronous `202 Accepted` jobs:** Requests with `"prefer_async": true` or exceeding sync thresholds (defaults: `> 500` loci or `> 200,000` bp for `/v1/query`; `> 25` loci or `> 15,000` bp for `/v1/profile`) return HTTP `202` with `{job_id, kind, status, status_url, result_url, ...}`. Poll `GET /v1/jobs/{job_id}` until `status` is `"completed"` (or `"failed"` / `"expired"`), then download the payload from `GET /v1/jobs/{job_id}/result` (returns `409` while running, `410` after `job_ttl_seconds`, `422` if failed; API-key-submitted jobs require the same Bearer token or an `admin` key).

```bash
# Synchronous sequence query (JSON)
curl -s -X POST https://nasca.example.org/v1/query \
  -H "Content-Type: application/json" \
  -d '{"sequences": [["enh1", "ACTGGCTAGCATGCTAGCATGCTAGC"]], "where": {"species": "human"}}'

# Hosted-genome BED query returning Parquet (or POST /v1/profile for 1-bp profiles)
curl -s -X POST https://nasca.example.org/v1/query \
  -H "Content-Type: application/json" \
  -d '{"genome": "hg38", "bed_intervals": [{"chrom": "chr1", "start": 1000, "end": 1200, "name": "p1"}], "where": {"species": "human"}, "format": "parquet"}' \
  -o result.parquet

# Polling a 202 Accepted async job
curl -s https://nasca.example.org/v1/jobs/<job_id>
curl -s https://nasca.example.org/v1/jobs/<job_id>/result -o result.parquet
```

---

## 6. Live Updates & Hot-Reload

- **Automatic request-driven reload:** There is no background reload timer. After you run `nasca ingest-manifest`, `nasca index`, `nasca metadata update`, or `nasca compact`, the next request to `/v1/info`, `/v1/catalog/*`, `/v1/query`, or `/v1/profile` once `reload_check_interval_seconds` (default `5.0`s) has elapsed checks `catalog.sqlite`, opens only new `.nsc` chunks, swaps snapshots atomically, and lets in-flight queries finish before releasing unlinked compacted chunks. In addition, if a query matches newly ingested `library_id`s not yet in the loaded snapshot, `ensure_libraries_loaded` forces an immediate reload so queries never return false zeros.
- **Immediate manual reload (admin key):**
  ```bash
  curl -X POST https://nasca.example.org/v1/admin/reload \
    -H "Authorization: Bearer $NASCA_ADMIN_TOKEN"
  ```
- **Health & status:** `GET /v1/health` reports the current in-memory engine snapshot (`n_chunks_loaded`, `generation`, `active_jobs`, `queued_jobs`) without querying SQLite or triggering a reload check. To verify a recent `nasca compact` or ingest has reloaded, call `/v1/info` (after `reload_check_interval_seconds`) or `POST /v1/admin/reload` first, then inspect `/v1/health`:
  ```bash
  curl -s http://127.0.0.1:8765/v1/info | python -m json.tool
  curl -s http://127.0.0.1:8765/v1/health | python -m json.tool
  ```
