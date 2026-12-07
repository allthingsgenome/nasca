# `nasca-client`

Pure-Python HTTP client (`RemoteNascaDB`), CLI (`nasca-client`), and result models (`QueryResult`, `ProfileResult`) for querying the public [**Nasca Atlas**](https://nasca.allthingsgenome.org) (`https://nasca.allthingsgenome.org`) or any self-hosted `nasca serve` Query API server. No Rust toolchain is required—install on Linux, macOS, Windows, or Google Colab.

## Installation

Requires Python `>=3.11`.

Install directly from GitHub:

```bash
pip install "git+https://github.com/allthingsgenome/nasca.git#subdirectory=packages/nasca-client"

# Include optional pandas / AnnData support for .to_pandas(), .to_anndata(), and .h5ad export:
pip install "nasca-client[anndata] @ git+https://github.com/allthingsgenome/nasca.git#subdirectory=packages/nasca-client"
```

Or from a local clone of the Nasca repository root:

```bash
pip install ./packages/nasca-client
pip install "./packages/nasca-client[anndata]"
```

(If running from inside `packages/nasca-client/`, use `pip install .` or `pip install ".[anndata]"`.)

- **Core dependencies:** `httpx>=0.27`, `numpy`, `polars`, `pyarrow`, `scipy`, `typer`.
- **Optional `[anndata]` extra:** `anndata`, `pandas`.

## Configuration

| Environment Variable | Used By | Description |
| --- | --- | --- |
| `NASCA_URL` | `nasca-client` CLI (`--url`) | Base `http://` or `https://` URL of the remote Nasca server. |
| `NASCA_TOKEN` | `nasca-client` CLI (`--api-key`) and `RemoteNascaDB` | Optional Bearer API key (`nsc_...`) for higher quotas or invite-only servers. |

`RemoteNascaDB(url)` always takes `url` explicitly and automatically falls back to `NASCA_TOKEN` when `api_key=None`.

## CLI Usage (`nasca-client`)

| Command | Description | Key Options |
| --- | --- | --- |
| `nasca-client info` | Server summary, active counts, hosted genomes, and request limits | `--url`, `--api-key`, `--json` |
| `nasca-client facets` | Filterable metadata facet values and library counts (JSON) | `--url`, `--api-key` |
| `nasca-client studies` | Paginated list of active studies (JSON) | `--url`, `--api-key`, `--limit` (`100`), `--offset` (`0`) |
| `nasca-client libraries` | Paginated list of matching active libraries (JSON) | `--url`, `--api-key`, `--where KEY=VAL[,VAL2]`, `--limit` (`100`), `--offset` (`0`) |
| `nasca-client query` | Aggregate 5′-anchored *k*-mer query across matching libraries | `--url`, `--api-key`, `--seq`, `--fasta`, `--bed` + `--genome` / `--fasta`, `--use-mappability/--no-mappability`, `--mappability`, `--where`, `--include-input/--no-include-input`, `--stranded/--no-stranded`, `--min-run-count`, `--max-runs-fraction`, `--max-kmer-cpm`, `--mask-low-complexity/--no-mask-low-complexity`, `--mask-softmasked/--no-mask-softmasked`, `--pseudocount`, `--dense/--no-dense`, `--out` |
| `nasca-client profile` | 1-bp position-resolved stranded initiation profile query | Same connection, locus, filter, and masking options as `query` (without `--pseudocount` / `--dense`), plus `--out` |

```bash
export NASCA_URL="https://nasca.allthingsgenome.org"
# Optional Bearer token for collaborator/admin quotas:
# export NASCA_TOKEN="nsc_..."

# Discover server metadata, hosted genomes, and filterable catalog values
nasca-client info --json
nasca-client facets
nasca-client studies --limit 25 --offset 0
nasca-client libraries --where species=human --where assay_type=csRNA-seq --limit 50

# Hosted-genome BED query (server-side FASTA + .nmap mappability by default)
nasca-client query \
  --bed promoters.bed \
  --genome hg38 \
  --where species=human \
  --where assay_type=csRNA-seq \
  --out promoters.parquet

# Reference-free raw DNA sequence query (writes TSV to stdout when --out is omitted)
nasca-client query \
  --seq ref=ACTGGCTAGCATGCTAGCATGCTAGC \
  --seq alt=ACTGGCTAGCATGCTAGCATGCTAGG \
  --where cell_type=K562,U2OS

# 1-bp stranded TSS initiation profile
nasca-client profile \
  --bed top_promoters.bed \
  --genome hg38 \
  --where cell_type=K562 \
  --out top_promoters_profile.parquet
```

Notes:
- `--where KEY=VAL[,VAL2]` is repeatable (AND across keys, OR across comma-separated or repeated values for the same key). Integer coercion is applied automatically to `library_id`, `study_id`, `taxonomy_id`, `is_active`, and `paired_control_library_id`.
- Output extensions: `nasca-client query --out` supports `.parquet`, `.tsv`, `.csv`, and `.h5ad` (`.h5ad` requires `nasca-client[anndata]`; pass `--dense` to include zero rows in tabular output). `nasca-client profile --out` supports `.parquet`, `.tsv`, and `.csv`. Omitting `--out` writes TSV to stdout.

## Python API (`RemoteNascaDB`)

```python
from nasca_client import RemoteNascaDB

with RemoteNascaDB(
    "https://nasca.allthingsgenome.org",
    api_key=None,         # Defaults to NASCA_TOKEN env var
    timeout=60.0,         # Per-request HTTP timeout (seconds)
    poll_interval=0.25,   # Initial async job poll interval (seconds, backs off to 2.0s)
    max_wait=600.0,       # Max wait time for async 202 jobs (seconds)
) as db:
    print(db.health())
    print(db.info())
    print(db.facets()["cell_type"][:10])
    print(db.studies(limit=20, offset=0)["total"])
    libs = db.libraries(where={"species": "human"}, limit=50, offset=0)

    # Hosted-genome BED query (uses server-side hg38 .fa + .nmap by default)
    res = db.query(
        bed="promoters.bed",
        genome="hg38",
        where={"species": "human", "assay_type": "csRNA-seq"},
        include_input=True,
    )
    print(res.shape)            # (n_obs, n_loci)
    print(res.obs.head())       # Library metadata and pairing flags
    print(res.var.head())       # Locus coordinates and k-mer diagnostics
    by_cell = res.aggregate_by(["cell_type"], metric="log2fc_over_input", agg="median")
    res.write("promoters.parquet")

    # Reference-free sequence query
    alleles = db.query(
        sequences=[
            ("ref", "ACTGGCTAGCATGCTAGCATGCTAGC"),
            ("alt", "ACTGGCTAGCATGCTAGCATGCTAGG"),
        ],
    )

    # 1-bp stranded initiation profile
    prof = db.profile(
        bed="top_promoters.bed",
        genome="hg38",
        where={"cell_type": "K562"},
    )
    prof_df = prof.to_polars()
    prof.write("top_promoters_profile.parquet")
```

### `RemoteNascaDB` Methods

| Method | Endpoint | Returns |
| --- | --- | --- |
| `health()` | `GET /v1/health` | `dict[str, Any]` (engine readiness, generation, loaded chunks, job stats) |
| `info()` | `GET /v1/info` | `dict[str, Any]` (`k`, active counts, `api_version`, `limits`, `genomes`) |
| `facets()` | `GET /v1/catalog/facets` | `dict[str, list[dict[str, Any]]]` (distinct values & counts per filterable column) |
| `studies(*, limit=100, offset=0)` | `GET /v1/catalog/studies` | `dict[str, Any]` (`studies`, `total`, `limit`, `offset`) |
| `libraries(*, where=None, limit=100, offset=0)` | `GET /v1/catalog/libraries` | `dict[str, Any]` (`libraries`, `limit`, `offset`) |
| `query(..., prefer_async=False)` | `POST /v1/query` | `QueryResult` (transparently polls `202 Accepted` jobs) |
| `profile(..., prefer_async=False)` | `POST /v1/profile` | `ProfileResult` (transparently polls `202 Accepted` jobs) |
| `close()` | — | Closes the underlying `httpx.Client` if owned (also called by `with` block exit) |

### Locus Input Modes & Local `.nmap` Restriction

Pass exactly one locus source to `query()` or `profile()`:

1. `sequences=` — a single DNA string, sequence of DNA strings, or sequence of `(locus_id, sequence)` tuples.
2. `fasta=` — local `.fa` / `.fa.gz` file of query sequences.
3. `bed=` + `genome=` — local `.bed` / `.bed.gz` intervals resolved against a server-hosted reference genome (see `db.info()["genomes"]`). If the hosted genome provides a `.nmap` sidecar, mappability masking defaults **ON**; pass `use_mappability=False` to disable, or `use_mappability=True` to require it (raises `NascaValidationError` from HTTP `422` if no `.nmap` is hosted).
4. `bed=` + local `fasta=` — flanked locus sequences are extracted locally in pure Python (using `.fai` random access when an uncompressed `.fa` + `.fai` exist) and uploaded as compressed `prepared_loci` buffers.
   - **Local `.nmap` mappability restriction:** passing a local `mappability="...nmap"` file requires the full `nasca` package (`nasca._core`). In a standalone pure-Python `nasca-client` environment, passing `mappability=` raises `NascaValidationError`; use a server-hosted `genome=` (with server-side `.nmap`) or install full `nasca` instead.

### Result Models

`QueryResult` and `ProfileResult` match the exact result classes returned by local `NascaDB`:

- **`QueryResult`:** `.shape`, `.obs`, `.var`, sparse SciPy CSR matrices (`.total_counts`, `.plus_counts`, `.minus_counts`, `.total_cpm`, `.plus_cpm`, `.minus_cpm`, plus paired-control `.input_*`, `.net_cpm`, `.plus_net_cpm`, `.minus_net_cpm`, `.log2fc_over_input`, `.plus_log2fc_over_input`, `.minus_log2fc_over_input`), `.aggregate_by(columns, metric="cpm", agg="mean")`, `.to_polars(dense=False)`, `.to_pandas(dense=False)` (requires `[anndata]`), `.to_anndata()` (requires `[anndata]`), and `.write(path, dense=False)`.
- **`ProfileResult`:** `.df` (`pl.DataFrame`), `.to_polars()`, `.to_pandas()` (requires `[anndata]`), and `.write(path)`.

## Exceptions

All exceptions are exported from both `nasca_client` and `nasca_client.exceptions`:

| Exception | Base Class(es) | When Raised | Extra Attributes |
| --- | --- | --- | --- |
| `NascaRemoteError` | `RuntimeError` | Base class for all remote client errors, HTTP transport errors, and other 4xx/5xx responses | `status_code: int \| None` |
| `NascaAuthError` | `NascaRemoteError` | HTTP `401` / `403` authentication or authorization failure | `status_code` |
| `NascaValidationError` | `NascaRemoteError`, `ValueError` | Client-side input validation errors or HTTP `400` / `422` responses | `status_code` |
| `NascaPayloadTooLargeError` | `NascaRemoteError` | HTTP `413` when loci/body or response exceeds server limits | `status_code` |
| `NascaRateLimitError` | `NascaRemoteError` | HTTP `429` when an IP or API-key rate/batch quota is exceeded | `status_code`, `retry_after: float \| None` |
| `NascaServerBusyError` | `NascaRemoteError` | HTTP `503` when the server job queue or interactive lane is saturated | `status_code`, `retry_after: float \| None` |
| `NascaJobFailedError` | `NascaRemoteError` | Asynchronous server job ended with `failed` or `expired` status | `status_code` |
| `NascaTimeoutError` | `NascaRemoteError`, `TimeoutError` | HTTP request timed out or async job polling exceeded `max_wait` | `status_code` |

## Related Documentation

- [Nasca Repository Overview](../../README.md)
- [Serving & Public API Guide](../../docs/serving.md)
- [Python API Reference](../../docs/python-api.md)
- [Query Semantics](../../docs/query-semantics.md)
