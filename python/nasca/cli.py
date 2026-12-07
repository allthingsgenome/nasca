"""Typer CLI entry point (`nasca`) for indexing, managing, and querying Nasca databases."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Optional

import polars as pl
import typer

from nasca.config import DEFAULT_CHUNK_TARGET_LIBRARIES, DEFAULT_K, load_config
from nasca.query import NascaDB, is_remote_url

app = typer.Typer(
    name="nasca",
    help="Reference-free 5'-anchored k-mer indexing engine for nascent RNA initiation.",
    no_args_is_help=True,
)
metadata_app = typer.Typer(
    help="Inspect and update sample metadata in catalog.sqlite.",
    no_args_is_help=True,
)
api_key_app = typer.Typer(
    help="Generate API keys for `nasca serve`.",
    no_args_is_help=True,
)
app.add_typer(metadata_app, name="metadata")
app.add_typer(api_key_app, name="api-key")

_INT_FILTER_COLUMNS = frozenset(
    {"library_id", "study_id", "taxonomy_id", "is_active", "paired_control_library_id"}
)
_INT_META_COLUMNS = frozenset({"taxonomy_id", "paired_control_library_id"})
_NULL_META_VALUES = frozenset({"", "none", "null"})
_FLAVOR_HELP = (
    "Assay flavor ('auto', 'csrna_se', 'csrna_input_se', 'csrna_pe_r1', "
    "'csrna_input_pe_r1', 'grocap_se', 'grocap_tap_minus_se', 'grocap_pe_r1', "
    "'grocap_tap_minus_pe_r1', 'grocap_pe_r2', 'grocap_tap_minus_pe_r2', "
    "'procap_se', 'procap_tap_minus_se', 'procap_pe_r1', 'procap_tap_minus_pe_r1', "
    "'procap_pe_r2', 'procap_tap_minus_pe_r2')."
)


def _resolve_db(db_opt: Path | None, db_arg: Path | None = None) -> Path:
    if db_arg is not None and db_opt is not None and db_arg.resolve() != db_opt.resolve():
        raise typer.BadParameter(
            f"Conflicting database paths provided: positional {db_arg} vs --db {db_opt}"
        )
    resolved = db_arg if db_arg is not None else db_opt
    if resolved is None:
        raise typer.BadParameter("Missing '--db' option (or NASCA_DB environment variable)")
    return resolved


def _resolve_query_target(
    db_opt: str | None,
    remote_opt: str | None,
    db_arg: str | None = None,
) -> Path | str:
    """Resolve either a local database directory or a remote HTTP(S) Nasca server URL."""
    explicit_local = db_arg if db_arg is not None else db_opt
    if db_arg is not None and db_opt is not None:
        same = (
            db_arg.strip().rstrip("/") == db_opt.strip().rstrip("/")
            if (is_remote_url(db_arg) or is_remote_url(db_opt))
            else Path(db_arg).resolve() == Path(db_opt).resolve()
        )
        if not same:
            raise typer.BadParameter(
                f"Conflicting database targets provided: positional {db_arg} vs --db {db_opt}"
            )
    if remote_opt is not None and explicit_local is not None:
        raise typer.BadParameter("Specify either '--db' or '--remote', not both")
    if remote_opt is not None:
        cleaned = remote_opt.strip()
        if not is_remote_url(cleaned):
            raise typer.BadParameter(
                f"--remote URL must start with http:// or https://, got {remote_opt!r}"
            )
        return cleaned
    if explicit_local is not None:
        return explicit_local.strip() if is_remote_url(explicit_local) else Path(explicit_local)

    env_db = os.environ.get("NASCA_DB")
    if env_db:
        return env_db.strip() if is_remote_url(env_db) else Path(env_db)
    env_url = os.environ.get("NASCA_URL")
    if env_url:
        cleaned_env = env_url.strip()
        if not is_remote_url(cleaned_env):
            raise typer.BadParameter(
                f"NASCA_URL must start with http:// or https://, got {env_url!r}"
            )
        return cleaned_env
    raise typer.BadParameter(
        "Missing '--db' (NASCA_DB) or '--remote' (NASCA_URL) target"
    )


def _parse_kv_pairs(items: list[str] | None, flag_name: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for item in items or []:
        if "=" not in item:
            raise typer.BadParameter(f"Expected KEY=VALUE for {flag_name}, got {item!r}")
        key, val = item.split("=", 1)
        key = key.strip()
        if not key:
            raise typer.BadParameter(f"Empty key in {flag_name} item: {item!r}")
        out.append((key, val.strip()))
    return out


def _coerce_where_value(key: str, raw_val: str) -> Any:
    if key in _INT_FILTER_COLUMNS:
        try:
            return int(raw_val)
        except ValueError as exc:
            raise typer.BadParameter(f"Expected integer value for --where {key}=..., got {raw_val!r}") from exc
    return raw_val


def _parse_where(where_items: list[str] | None) -> dict[str, Any] | None:
    if not where_items:
        return None
    filters: dict[str, list[Any]] = {}
    for key, val in _parse_kv_pairs(where_items, "--where"):
        parts = [p.strip() for p in val.split(",")] if "," in val else [val]
        coerced = [_coerce_where_value(key, p) for p in parts if p != ""]
        if not coerced:
            raise typer.BadParameter(f"Empty value in --where {key}={val!r}")
        filters.setdefault(key, []).extend(coerced)
    return {
        key: (vals[0] if len(vals) == 1 else vals)
        for key, vals in filters.items()
    }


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


def _parse_meta(meta_items: list[str] | None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for key, val in _parse_kv_pairs(meta_items, "--meta"):
        if key in _INT_META_COLUMNS:
            try:
                meta[key] = int(val)
            except ValueError as exc:
                raise typer.BadParameter(f"Expected integer for {key}, got {val!r}") from exc
        else:
            meta[key] = val
    return meta


_CLI_ERRORS = (
    ValueError,
    OSError,
    RuntimeError,
    OverflowError,
    sqlite3.Error,
    pl.exceptions.PolarsError,
)


def _exit_with_error(exc: Exception) -> None:
    typer.echo(f"Error: {exc}", err=True)
    raise typer.Exit(code=1) from exc


@contextmanager
def _handle_cli_errors() -> Iterator[None]:
    try:
        yield
    except _CLI_ERRORS as exc:
        _exit_with_error(exc)


@app.command("init")
def cmd_init(
    db_arg: Optional[Path] = typer.Argument(None, help="Database directory path (or pass --db)."),
    db: Optional[Path] = typer.Option(
        None, "--db", envvar="NASCA_DB", help="Database directory path."
    ),
    k: int = typer.Option(DEFAULT_K, "--k", help="5'-anchored k-mer length (16..32)."),
    chunk_target_libraries: int = typer.Option(
        DEFAULT_CHUNK_TARGET_LIBRARIES,
        "--chunk-target-libraries",
        help="Target libraries per chunk during batch ingestion.",
    ),
) -> None:
    """Initialize a new self-contained Nasca database directory."""
    with _handle_cli_errors():
        target = _resolve_db(db, db_arg)
        cfg = NascaDB(target).init(k=k, chunk_target_libraries=chunk_target_libraries)
    typer.echo(
        f"Initialized Nasca database at {target} "
        f"(k={cfg.k}, chunk_target_libraries={cfg.chunk_target_libraries})"
    )


@app.command("ingest-manifest")
def cmd_ingest_manifest(
    manifest: Path = typer.Argument(..., help="Path to TSV sample manifest."),
    db: Optional[Path] = typer.Option(
        None, "--db", envvar="NASCA_DB", help="Database directory path."
    ),
    root: Optional[Path] = typer.Option(
        None, "--root", help="Base directory for relative fastq_path entries."
    ),
    flavor: str = typer.Option(
        "auto",
        "--flavor",
        help=_FLAVOR_HELP,
    ),
    adapter: Optional[str] = typer.Option(None, "--adapter", help="Custom 3' adapter prefix."),
    min_count: int = typer.Option(1, "--min-count", help="Minimum k-mer count to index."),
    replace: bool = typer.Option(False, "--replace", help="Replace existing active libraries."),
    threads: Optional[int] = typer.Option(None, "--threads", help="Parallel ingestion workers."),
    umi_len: Optional[int] = typer.Option(
        None, "--umi-len", help="5' (TSS-mate) UMI length in bases (overrides manifest when set)."
    ),
    umi_3p_len: Optional[int] = typer.Option(
        None,
        "--umi-3p-len",
        help="3' (non-TSS mate) UMI length in bases (paired-end only; overrides manifest when set).",
    ),
    umi_dedup: Optional[str] = typer.Option(
        None,
        "--umi-dedup",
        help="UMI deduplication mode ('directional' or 'exact'; overrides manifest when set).",
    ),
) -> None:
    """Ingest libraries and paired controls from a TSV sample manifest."""
    with _handle_cli_errors():
        target = _resolve_db(db)
        summary = NascaDB(target).ingest_manifest(
            manifest,
            root_dir=root,
            flavor=flavor,
            adapter=adapter,
            min_count=min_count,
            replace=replace,
            threads=threads,
            umi_len=umi_len,
            umi_3p_len=umi_3p_len,
            umi_dedup=umi_dedup,
        )
    typer.echo(
        f"Ingested {summary['n_ingested']} libraries "
        f"(skipped={summary['n_skipped']}, chunks={len(summary['chunk_ids'])}, "
        f"paired={summary['n_paired']})"
    )


@app.command("index")
def cmd_index(
    fastqs: list[Path] = typer.Argument(..., help="One or more FASTQ(.gz) files for one library."),
    db: Optional[Path] = typer.Option(
        None, "--db", envvar="NASCA_DB", help="Database directory path."
    ),
    external_id: str = typer.Option(..., "--id", help="Logical library external ID."),
    assay: str = typer.Option(
        "csRNA-seq",
        "--assay",
        help=(
            "Assay type (e.g., 'csRNA-seq', 'csRNA-seq_input', 'GRO-cap', "
            "'GRO-cap_TAP-minus', 'PRO-cap', 'PRO-cap_TAP-minus')."
        ),
    ),
    flavor: str = typer.Option(
        "auto",
        "--flavor",
        help=_FLAVOR_HELP,
    ),
    study: str = typer.Option("private", "--study", help="Study accession."),
    paired_control: Optional[str] = typer.Option(
        None, "--paired-control", help="External ID of paired control library."
    ),
    adapter: Optional[str] = typer.Option(None, "--adapter", help="Custom 3' adapter prefix."),
    min_count: int = typer.Option(1, "--min-count", help="Minimum k-mer count to index."),
    replace: bool = typer.Option(False, "--replace", help="Replace existing active library."),
    mate_fastq: Optional[list[Path]] = typer.Option(
        None,
        "--mate-fastq",
        help="Repeatable companion non-TSS mate FASTQ(.gz) file(s) required when --umi-3p-len > 0.",
    ),
    umi_len: int = typer.Option(0, "--umi-len", help="5' (TSS-mate) UMI length in bases."),
    umi_3p_len: int = typer.Option(
        0, "--umi-3p-len", help="3' (non-TSS mate) UMI length in bases (paired-end only)."
    ),
    umi_dedup: str = typer.Option(
        "directional", "--umi-dedup", help="UMI deduplication mode ('directional' or 'exact')."
    ),
    meta: Optional[list[str]] = typer.Option(
        None, "--meta", help="Repeatable KEY=VALUE metadata entries."
    ),
) -> None:
    """Index a single private or standalone library from one or more FASTQ files."""
    with _handle_cli_errors():
        target = _resolve_db(db)
        parsed_meta = _parse_meta(meta)
        res = NascaDB(target).index_library(
            fastq_paths=fastqs,
            external_id=external_id,
            assay_type=assay,
            flavor=flavor,
            study_accession=study,
            paired_control_id=paired_control,
            metadata=parsed_meta or None,
            adapter=adapter,
            min_count=min_count,
            replace=replace,
            mate_fastq_paths=mate_fastq,
            umi_len=umi_len,
            umi_3p_len=umi_3p_len,
            umi_dedup=umi_dedup,
        )
    status = "skipped (unchanged)" if res["skipped"] else f"chunk={res['chunk_filename']}"
    typer.echo(f"Library {res['external_id']} (library_id={res['library_id']}): {status}")


@app.command("compact")
def cmd_compact(
    db: Optional[Path] = typer.Option(
        None, "--db", envvar="NASCA_DB", help="Database directory path."
    ),
    chunk_id: Optional[list[int]] = typer.Option(
        None, "--chunk-id", help="Specific active chunk IDs to compact."
    ),
) -> None:
    """Compact active .nsc chunks and strip soft-deleted libraries."""
    with _handle_cli_errors():
        target = _resolve_db(db)
        res = NascaDB(target).compact(chunk_ids=chunk_id)
    if res["compacted"]:
        typer.echo(
            f"Compacted {len(res['old_chunk_ids'])} chunks into {res['new_chunk_filename']} "
            f"(libraries={res['n_libraries']}, kmers={res['n_kmers']}, postings={res['n_postings']})"
        )
    else:
        typer.echo("Nothing to compact.")


@app.command("build-mappability")
def cmd_build_mappability(
    fasta: Path = typer.Argument(..., help="Reference genome FASTA (.fa or .fa.gz)."),
    out: Path = typer.Option(..., "--out", "-o", help="Output .nmap mappability path."),
    k: Optional[int] = typer.Option(
        None, "--k", help="k-mer length (16..32; defaults to DB config k or 20)."
    ),
    db: Optional[Path] = typer.Option(
        None, "--db", envvar="NASCA_DB", help="Optional DB path to infer k when --k is omitted."
    ),
    tmp_dir: Optional[Path] = typer.Option(
        None, "--tmp-dir", help="Temporary directory for external sort buckets."
    ),
) -> None:
    """Build a 2-bit-per-base .nmap reference genome mappability sidecar."""
    from nasca._core import build_mappability

    with _handle_cli_errors():
        if k is not None:
            k_val = k
        elif db is not None:
            k_val = load_config(db).k
        else:
            k_val = DEFAULT_K
        hdr = build_mappability(
            fasta,
            k_val,
            out,
            tmp_dir,
        )
    typer.echo(
        f"Built {out} (k={hdr['k']}, contigs={len(hdr['contigs'])}, "
        f"total_bases={hdr['total_bases']})"
    )


@app.command("query")
def cmd_query(
    db: Optional[str] = typer.Option(
        None, "--db", help="Local database directory path or HTTP(S) server URL (or NASCA_DB)."
    ),
    remote: Optional[str] = typer.Option(
        None, "--remote", help="Remote Nasca server URL (or NASCA_URL)."
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar="NASCA_TOKEN", help="Optional Bearer API key for remote servers."
    ),
    seq: Optional[list[str]] = typer.Option(
        None, "--seq", help="Repeatable DNA sequence (or NAME=SEQ)."
    ),
    fasta: Optional[Path] = typer.Option(None, "--fasta", help="FASTA file (raw or BED reference)."),
    bed: Optional[Path] = typer.Option(None, "--bed", help="BED file of genomic intervals."),
    genome: Optional[str] = typer.Option(
        None, "--genome", help="Server-hosted reference genome ID for remote BED queries (e.g. hg38)."
    ),
    mappability: Optional[Path] = typer.Option(
        None, "--mappability", help="Optional local .nmap sidecar for BED+FASTA queries."
    ),
    use_mappability: Optional[bool] = typer.Option(
        None,
        "--use-mappability/--no-mappability",
        help="Override hosted genome mappability masking on remote BED queries.",
    ),
    where: Optional[list[str]] = typer.Option(
        None, "--where", help="Repeatable KEY=VAL[,VAL2...] metadata filter."
    ),
    include_input: bool = typer.Option(
        True, "--include-input/--no-include-input", help="Attach linked paired input controls."
    ),
    stranded: bool = typer.Option(
        False, "--stranded/--no-stranded", help="Restrict BED queries to column-6 strand."
    ),
    min_run_count: int = typer.Option(1, "--min-run-count", help="Minimum per-library count."),
    max_runs_fraction: Optional[float] = typer.Option(
        None, "--max-runs-fraction", help="Mask k-mers present in > fraction of signal runs."
    ),
    max_kmer_cpm: Optional[float] = typer.Option(
        None, "--max-kmer-cpm", help="Mask k-mers exceeding CPM in any signal run."
    ),
    mask_low_complexity: bool = typer.Option(
        False, "--mask-low-complexity/--no-mask-low-complexity", help="Enable DUST masking."
    ),
    mask_softmasked: bool = typer.Option(
        False, "--mask-softmasked/--no-mask-softmasked", help="Mask lowercase FASTA windows."
    ),
    pseudocount: float = typer.Option(0.5, "--pseudocount", help="CPM pseudocount for log2FC."),
    dense: bool = typer.Option(
        False, "--dense/--no-dense", help="Emit zero rows in tabular output."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output path (.parquet, .tsv, .csv, or .h5ad)."
    ),
) -> None:
    """Execute an aggregate 5'-anchored k-mer query across matching libraries."""
    with _handle_cli_errors():
        target = _resolve_query_target(db, remote)
        sequences = _parse_sequences(seq)
        where_dict = _parse_where(where)
        with NascaDB(target, api_key=api_key) as ndb:
            res = ndb.query(
                sequences=sequences,
                fasta=fasta,
                bed=bed,
                mappability=mappability,
                genome=genome,
                use_mappability=use_mappability,
                where=where_dict,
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
            typer.echo(
                f"Wrote query result ({res.shape[0]} obs x {res.shape[1]} loci) to {out}"
            )
        else:
            typer.echo(res.to_polars(dense=dense).write_csv(separator="\t").rstrip("\n"))


@app.command("profile")
def cmd_profile(
    db: Optional[str] = typer.Option(
        None, "--db", help="Local database directory path or HTTP(S) server URL (or NASCA_DB)."
    ),
    remote: Optional[str] = typer.Option(
        None, "--remote", help="Remote Nasca server URL (or NASCA_URL)."
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar="NASCA_TOKEN", help="Optional Bearer API key for remote servers."
    ),
    seq: Optional[list[str]] = typer.Option(
        None, "--seq", help="Repeatable DNA sequence (or NAME=SEQ)."
    ),
    fasta: Optional[Path] = typer.Option(None, "--fasta", help="FASTA file (raw or BED reference)."),
    bed: Optional[Path] = typer.Option(None, "--bed", help="BED file of genomic intervals."),
    genome: Optional[str] = typer.Option(
        None, "--genome", help="Server-hosted reference genome ID for remote BED queries (e.g. hg38)."
    ),
    mappability: Optional[Path] = typer.Option(
        None, "--mappability", help="Optional local .nmap sidecar for BED+FASTA queries."
    ),
    use_mappability: Optional[bool] = typer.Option(
        None,
        "--use-mappability/--no-mappability",
        help="Override hosted genome mappability masking on remote BED queries.",
    ),
    where: Optional[list[str]] = typer.Option(
        None, "--where", help="Repeatable KEY=VAL[,VAL2...] metadata filter."
    ),
    include_input: bool = typer.Option(
        True, "--include-input/--no-include-input", help="Attach linked paired input controls."
    ),
    stranded: bool = typer.Option(
        False, "--stranded/--no-stranded", help="Restrict BED queries to column-6 strand."
    ),
    min_run_count: int = typer.Option(1, "--min-run-count", help="Minimum per-library count."),
    max_runs_fraction: Optional[float] = typer.Option(
        None, "--max-runs-fraction", help="Mask k-mers present in > fraction of signal runs."
    ),
    max_kmer_cpm: Optional[float] = typer.Option(
        None, "--max-kmer-cpm", help="Mask k-mers exceeding CPM in any signal run."
    ),
    mask_low_complexity: bool = typer.Option(
        False, "--mask-low-complexity/--no-mask-low-complexity", help="Enable DUST masking."
    ),
    mask_softmasked: bool = typer.Option(
        False, "--mask-softmasked/--no-mask-softmasked", help="Mask lowercase FASTA windows."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output path (.parquet, .tsv, or .csv)."
    ),
) -> None:
    """Execute a 1-bp position-resolved stranded initiation profile query."""
    with _handle_cli_errors():
        target = _resolve_query_target(db, remote)
        sequences = _parse_sequences(seq)
        where_dict = _parse_where(where)
        with NascaDB(target, api_key=api_key) as ndb:
            res = ndb.profile(
                sequences=sequences,
                fasta=fasta,
                bed=bed,
                mappability=mappability,
                genome=genome,
                use_mappability=use_mappability,
                where=where_dict,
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


@metadata_app.command("update")
def cmd_metadata_update(
    external_id_arg: Optional[str] = typer.Argument(
        None, help="Active library external_id (or pass --id)."
    ),
    db: Optional[Path] = typer.Option(
        None, "--db", envvar="NASCA_DB", help="Database directory path."
    ),
    external_id_opt: Optional[str] = typer.Option(
        None, "--id", help="Active library external_id."
    ),
    set_items: Optional[list[str]] = typer.Option(
        None, "--set", help="Repeatable KEY=VALUE updates (supports extra_meta.KEY=VALUE)."
    ),
) -> None:
    """Update curated metadata fields for an active library without re-indexing."""
    with _handle_cli_errors():
        target = _resolve_db(db)
        if external_id_arg is not None and external_id_opt is not None and external_id_arg != external_id_opt:
            raise typer.BadParameter("Conflicting library IDs provided via positional arg and --id")
        ext_id = external_id_arg if external_id_arg is not None else external_id_opt
        if not ext_id:
            raise typer.BadParameter("Missing library external_id (pass positional ID or --id)")

        updates: dict[str, Any] = {}
        extra_updates: dict[str, Any] = {}
        for key, val in _parse_kv_pairs(set_items, "--set"):
            if key.startswith("extra_meta."):
                sub_key = key.removeprefix("extra_meta.").strip()
                if not sub_key:
                    raise typer.BadParameter(f"Empty extra_meta key in {key!r}")
                extra_updates[sub_key] = val
            elif key in _INT_META_COLUMNS:
                if val.strip().lower() in _NULL_META_VALUES:
                    updates[key] = None
                else:
                    try:
                        updates[key] = int(val)
                    except ValueError as exc:
                        raise typer.BadParameter(f"Expected integer for {key}, got {val!r}") from exc
            else:
                updates[key] = val
        if extra_updates:
            updates["extra_meta"] = extra_updates

        NascaDB(target).update_metadata(ext_id, updates)
    typer.echo(f"Updated metadata for {ext_id}")


@app.command("info")
def cmd_info(
    db_arg: Optional[str] = typer.Argument(
        None, help="Database directory path or HTTP(S) server URL (or pass --db / --remote)."
    ),
    db: Optional[str] = typer.Option(
        None, "--db", help="Database directory path or HTTP(S) server URL (or NASCA_DB)."
    ),
    remote: Optional[str] = typer.Option(
        None, "--remote", help="Remote Nasca server URL (or NASCA_URL)."
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar="NASCA_TOKEN", help="Optional Bearer API key for remote servers."
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit database summary as JSON."),
) -> None:
    """Display summary statistics for a local or remote Nasca database."""
    with _handle_cli_errors():
        target = _resolve_query_target(db, remote, db_arg)
        with NascaDB(target, api_key=api_key) as ndb:
            summary = ndb.info()
    if as_json:
        typer.echo(json.dumps(summary, indent=2, sort_keys=True))
    else:
        for k, v in summary.items():
            typer.echo(f"{k}: {v}")


@api_key_app.command("generate")
def cmd_api_key_generate(
    key_id: str = typer.Option(..., "--id", help="Human-readable identifier for this API key."),
    tier: str = typer.Option(
        "collaborator", "--tier", help="Access tier: 'collaborator' or 'admin'."
    ),
) -> None:
    """Generate a new `nsc_...` Bearer token and print its `keys.toml` SHA-256 snippet."""
    with _handle_cli_errors():
        cleaned_id = key_id.strip()
        cleaned_tier = tier.strip().lower()
        if not cleaned_id:
            raise ValueError("--id must be non-empty")
        if cleaned_tier not in ("collaborator", "admin"):
            raise ValueError(f"--tier must be 'collaborator' or 'admin', got {tier!r}")
        from nasca.server.auth import generate_api_key

        token, digest = generate_api_key()
    typer.echo(f"# Give this Bearer token to the user (shown once — do not commit to git):")
    typer.echo(f"NASCA_TOKEN={token}")
    typer.echo("")
    typer.echo("# Paste this hashed entry into your keys.toml (chmod 600):")
    typer.echo("[[keys]]")
    typer.echo(f"id = {json.dumps(cleaned_id)}")
    typer.echo(f'sha256 = "{digest}"')
    typer.echo(f'tier = "{cleaned_tier}"')


@app.command("build-gene-index")
def cmd_build_gene_index(
    gtf: Path = typer.Option(
        ..., "--gtf", help="Path to GENCODE/Ensembl .gtf or .gtf.gz annotation file."
    ),
    out: Path = typer.Option(
        ..., "--out", help="Output path for the compact gzipped TSV gene index (e.g. hg38.genes.tsv.gz)."
    ),
    fasta: Optional[Path] = typer.Option(
        None,
        "--fasta",
        help="Optional reference FASTA (with adjacent .fai) to filter annotations to hosted contigs.",
    ),
    as_json: bool = typer.Option(False, "--json", help="Emit build summary as JSON."),
) -> None:
    """Compile a GENCODE/Ensembl GTF into a compact canonical TSS index for `nasca serve`."""
    with _handle_cli_errors():
        from nasca.genes import build_gene_index_from_gtf

        stats = build_gene_index_from_gtf(gtf, out, fasta_path=fasta)
    if as_json:
        typer.echo(json.dumps(stats, indent=2, sort_keys=True))
    else:
        typer.echo(
            f"Wrote {stats['n_genes']:,} genes ({stats['n_protein_coding']:,} protein-coding) "
            f"to {stats['out_path']} ({stats['out_bytes'] / (1024 * 1024):.2f} MiB)"
        )


@app.command("serve")
def cmd_serve(
    config_path: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Path to nasca-server.toml configuration file."
    ),
    db: Optional[Path] = typer.Option(
        None,
        "--db",
        help="Public Nasca database directory (overrides config; does not read ambient NASCA_DB when --config is passed).",
    ),
    host: Optional[str] = typer.Option(
        None, "--host", help="Bind host (default 127.0.0.1 from config)."
    ),
    port: Optional[int] = typer.Option(
        None, "--port", help="Bind TCP port (default 8765 from config)."
    ),
    web_dir: Optional[Path] = typer.Option(
        None, "--web-dir", help="Optional path to built static frontend directory (containing index.html)."
    ),
    no_web: bool = typer.Option(
        False, "--no-web", help="Disable static frontend (SPA) serving (API-only mode)."
    ),
) -> None:
    """Start the FastAPI + Uvicorn Nasca Query API server (single-process persistent engine)."""
    with _handle_cli_errors():
        try:
            import uvicorn
            from nasca.server.app import create_app
            from nasca.server.config import ServerConfig, ServerSettings, load_server_config
        except ImportError as exc:
            raise RuntimeError(
                "Server dependencies are not installed; install `nasca[server]` (fastapi, uvicorn, pydantic)."
            ) from exc

        if config_path is not None:
            cfg = load_server_config(config_path)
            if db is not None:
                cfg.server.db_path = db.expanduser().resolve()
        else:
            resolved_db = db
            if resolved_db is None:
                env_db = os.environ.get("NASCA_DB")
                if env_db:
                    resolved_db = Path(env_db)
            if resolved_db is None:
                raise typer.BadParameter("Provide either '--config <toml>' or '--db <path>' (or NASCA_DB)")
            cfg = ServerConfig(server=ServerSettings(db_path=resolved_db.expanduser().resolve()))

        if host is not None:
            cfg.server.host = host
        if port is not None:
            cfg.server.port = int(port)
        if web_dir is not None and no_web:
            raise typer.BadParameter("Cannot specify both '--web-dir' and '--no-web'")
        if web_dir is not None:
            cfg.server.web_dir = web_dir.expanduser().resolve()
            cfg.server.serve_web = True
        if no_web:
            cfg.server.serve_web = False

        app_instance = create_app(cfg)
        uvicorn.run(
            app_instance,
            host=cfg.server.host,
            port=cfg.server.port,
            workers=1,
            log_level="info",
        )
