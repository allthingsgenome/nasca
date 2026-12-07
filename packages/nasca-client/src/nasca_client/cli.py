"""Lightweight pure-Python CLI (`nasca-client`) for querying remote Nasca API servers."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any, Iterator, Optional

import typer

from nasca_client.client import RemoteNascaDB
from nasca_client.exceptions import NascaRemoteError

app = typer.Typer(
    name="nasca-client",
    help="Pure-Python CLI for querying remote Nasca Query API servers.",
    no_args_is_help=True,
)

_INT_FILTER_COLUMNS = frozenset(
    {"library_id", "study_id", "taxonomy_id", "is_active", "paired_control_library_id"}
)


def _require_url(url: str | None) -> str:
    if not url:
        raise typer.BadParameter("Missing '--url' option (or NASCA_URL environment variable)")
    return url


def _parse_where(where_items: list[str] | None) -> dict[str, Any] | None:
    if not where_items:
        return None
    filters: dict[str, list[Any]] = {}
    for item in where_items:
        if "=" not in item:
            raise typer.BadParameter(f"Expected KEY=VALUE for --where, got {item!r}")
        key, raw_val = item.split("=", 1)
        key = key.strip()
        parts = [p.strip() for p in raw_val.split(",")] if "," in raw_val else [raw_val.strip()]
        coerced: list[Any] = []
        for p in parts:
            if not p:
                continue
            if key in _INT_FILTER_COLUMNS:
                try:
                    coerced.append(int(p))
                except ValueError as exc:
                    raise typer.BadParameter(f"Expected integer for --where {key}=..., got {p!r}") from exc
            else:
                coerced.append(p)
        if not coerced:
            raise typer.BadParameter(f"Empty value in --where {item!r}")
        filters.setdefault(key, []).extend(coerced)
    return {k: (vals[0] if len(vals) == 1 else vals) for k, vals in filters.items()}


def _parse_sequences(seq_items: list[str] | None) -> list[tuple[str, str]] | None:
    if not seq_items:
        return None
    out: list[tuple[str, str]] = []
    for idx, item in enumerate(seq_items):
        if "=" in item:
            name, seq = item.split("=", 1)
            out.append((name.strip(), seq.strip()))
        else:
            out.append((f"seq_{idx}", item.strip()))
    return out


@contextmanager
def _handle_errors() -> Iterator[None]:
    try:
        yield
    except (NascaRemoteError, ValueError, FileNotFoundError, ImportError) as exc:
        typer.secho(f"Error: {exc}", err=True, fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc


@app.command("info")
def cmd_info(
    url: Optional[str] = typer.Option(None, "--url", envvar="NASCA_URL", help="Remote Nasca API URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar="NASCA_TOKEN", help="Optional Bearer API key."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Display summary information, hosted genomes, and limits for a remote Nasca server."""
    with _handle_errors():
        with RemoteNascaDB(_require_url(url), api_key=api_key) as db:
            summary = db.info()
    if as_json:
        typer.echo(json.dumps(summary, indent=2, sort_keys=True))
    else:
        for k, v in summary.items():
            typer.echo(f"{k}: {v}")


@app.command("facets")
def cmd_facets(
    url: Optional[str] = typer.Option(None, "--url", envvar="NASCA_URL", help="Remote Nasca API URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar="NASCA_TOKEN", help="Optional Bearer API key."),
) -> None:
    """List filterable metadata facet values and library counts on a remote Nasca server."""
    with _handle_errors():
        with RemoteNascaDB(_require_url(url), api_key=api_key) as db:
            data = db.facets()
    typer.echo(json.dumps(data, indent=2, sort_keys=True))


@app.command("studies")
def cmd_studies(
    url: Optional[str] = typer.Option(None, "--url", envvar="NASCA_URL", help="Remote Nasca API URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar="NASCA_TOKEN", help="Optional Bearer API key."),
    limit: int = typer.Option(100, "--limit", help="Maximum studies to return."),
    offset: int = typer.Option(0, "--offset", help="Pagination offset."),
) -> None:
    """List active studies indexed on a remote Nasca server."""
    with _handle_errors():
        with RemoteNascaDB(_require_url(url), api_key=api_key) as db:
            data = db.studies(limit=limit, offset=offset)
    typer.echo(json.dumps(data, indent=2, sort_keys=True))


@app.command("libraries")
def cmd_libraries(
    url: Optional[str] = typer.Option(None, "--url", envvar="NASCA_URL", help="Remote Nasca API URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar="NASCA_TOKEN", help="Optional Bearer API key."),
    where: Optional[list[str]] = typer.Option(None, "--where", help="Repeatable KEY=VAL[,VAL2] filter."),
    limit: int = typer.Option(100, "--limit", help="Maximum libraries to return."),
    offset: int = typer.Option(0, "--offset", help="Pagination offset."),
) -> None:
    """List matching libraries on a remote Nasca server."""
    with _handle_errors():
        with RemoteNascaDB(_require_url(url), api_key=api_key) as db:
            data = db.libraries(where=_parse_where(where), limit=limit, offset=offset)
    typer.echo(json.dumps(data, indent=2, sort_keys=True))


@app.command("query")
def cmd_query(
    url: Optional[str] = typer.Option(None, "--url", envvar="NASCA_URL", help="Remote Nasca API URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar="NASCA_TOKEN", help="Optional Bearer API key."),
    seq: Optional[list[str]] = typer.Option(None, "--seq", help="Repeatable DNA sequence (or NAME=SEQ)."),
    fasta: Optional[Path] = typer.Option(None, "--fasta", help="Local FASTA file (raw or BED reference)."),
    bed: Optional[Path] = typer.Option(None, "--bed", help="BED file of genomic intervals."),
    genome: Optional[str] = typer.Option(None, "--genome", help="Server-hosted reference genome ID (e.g. hg38)."),
    mappability: Optional[Path] = typer.Option(None, "--mappability", help="Local .nmap sidecar (requires full nasca)."),
    use_mappability: Optional[bool] = typer.Option(
        None,
        "--use-mappability/--no-mappability",
        help="Override hosted genome mappability masking (defaults ON when hosted .nmap exists).",
    ),
    where: Optional[list[str]] = typer.Option(None, "--where", help="Repeatable KEY=VAL[,VAL2] filter."),
    include_input: bool = typer.Option(True, "--include-input/--no-include-input", help="Attach paired input controls."),
    stranded: bool = typer.Option(False, "--stranded/--no-stranded", help="Restrict BED queries to column-6 strand."),
    min_run_count: int = typer.Option(1, "--min-run-count", help="Minimum per-library count."),
    max_runs_fraction: Optional[float] = typer.Option(None, "--max-runs-fraction", help="Signal ubiquity filter."),
    max_kmer_cpm: Optional[float] = typer.Option(None, "--max-kmer-cpm", help="Signal max k-mer CPM filter."),
    mask_low_complexity: bool = typer.Option(False, "--mask-low-complexity/--no-mask-low-complexity", help="DUST mask."),
    mask_softmasked: bool = typer.Option(False, "--mask-softmasked/--no-mask-softmasked", help="Softmask lowercase bases."),
    pseudocount: float = typer.Option(0.5, "--pseudocount", help="CPM pseudocount for log2FC."),
    dense: bool = typer.Option(False, "--dense/--no-dense", help="Emit zero rows in tabular output."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output path (.parquet, .tsv, .csv, or .h5ad)."),
) -> None:
    """Execute an aggregate 5'-anchored k-mer query against a remote Nasca server."""
    with _handle_errors():
        with RemoteNascaDB(_require_url(url), api_key=api_key) as db:
            res = db.query(
                sequences=_parse_sequences(seq),
                fasta=fasta,
                bed=bed,
                genome=genome,
                mappability=mappability,
                use_mappability=use_mappability,
                where=_parse_where(where),
                include_input=include_input,
                stranded=stranded,
                min_run_count=min_run_count,
                max_runs_fraction=max_runs_fraction,
                max_kmer_cpm=max_kmer_cpm,
                mask_low_complexity=mask_low_complexity,
                mask_softmasked=mask_softmasked,
                pseudocount=pseudocount,
            )
        if out is not None:
            res.write(out, dense=dense)
            typer.echo(f"Wrote query result ({res.shape[0]} obs x {res.shape[1]} loci) to {out}")
        else:
            typer.echo(res.to_polars(dense=dense).write_csv(separator="\t").rstrip("\n"))


@app.command("profile")
def cmd_profile(
    url: Optional[str] = typer.Option(None, "--url", envvar="NASCA_URL", help="Remote Nasca API URL."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar="NASCA_TOKEN", help="Optional Bearer API key."),
    seq: Optional[list[str]] = typer.Option(None, "--seq", help="Repeatable DNA sequence (or NAME=SEQ)."),
    fasta: Optional[Path] = typer.Option(None, "--fasta", help="Local FASTA file (raw or BED reference)."),
    bed: Optional[Path] = typer.Option(None, "--bed", help="BED file of genomic intervals."),
    genome: Optional[str] = typer.Option(None, "--genome", help="Server-hosted reference genome ID (e.g. hg38)."),
    mappability: Optional[Path] = typer.Option(None, "--mappability", help="Local .nmap sidecar (requires full nasca)."),
    use_mappability: Optional[bool] = typer.Option(
        None,
        "--use-mappability/--no-mappability",
        help="Override hosted genome mappability masking (defaults ON when hosted .nmap exists).",
    ),
    where: Optional[list[str]] = typer.Option(None, "--where", help="Repeatable KEY=VAL[,VAL2] filter."),
    include_input: bool = typer.Option(True, "--include-input/--no-include-input", help="Attach paired input controls."),
    stranded: bool = typer.Option(False, "--stranded/--no-stranded", help="Restrict BED queries to column-6 strand."),
    min_run_count: int = typer.Option(1, "--min-run-count", help="Minimum per-library count."),
    max_runs_fraction: Optional[float] = typer.Option(None, "--max-runs-fraction", help="Signal ubiquity filter."),
    max_kmer_cpm: Optional[float] = typer.Option(None, "--max-kmer-cpm", help="Signal max k-mer CPM filter."),
    mask_low_complexity: bool = typer.Option(False, "--mask-low-complexity/--no-mask-low-complexity", help="DUST mask."),
    mask_softmasked: bool = typer.Option(False, "--mask-softmasked/--no-mask-softmasked", help="Softmask lowercase bases."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Output path (.parquet, .tsv, or .csv)."),
) -> None:
    """Execute a 1-bp stranded initiation profile query against a remote Nasca server."""
    with _handle_errors():
        with RemoteNascaDB(_require_url(url), api_key=api_key) as db:
            res = db.profile(
                sequences=_parse_sequences(seq),
                fasta=fasta,
                bed=bed,
                genome=genome,
                mappability=mappability,
                use_mappability=use_mappability,
                where=_parse_where(where),
                include_input=include_input,
                stranded=stranded,
                min_run_count=min_run_count,
                max_runs_fraction=max_runs_fraction,
                max_kmer_cpm=max_kmer_cpm,
                mask_low_complexity=mask_low_complexity,
                mask_softmasked=mask_softmasked,
            )
        if out is not None:
            res.write(out)
            typer.echo(f"Wrote {res.to_polars().height} profile rows to {out}")
        else:
            typer.echo(res.to_polars().write_csv(separator="\t").rstrip("\n"))
