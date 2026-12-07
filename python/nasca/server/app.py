"""FastAPI application factory (`create_app`) for `nasca serve`."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
import json
import logging
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import numpy as np
from starlette.background import BackgroundTask
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from nasca._core import PreparedLoci
from nasca.catalog import Catalog
from nasca.fasta import prepare_loci_from_sequences
from nasca.query import resolve_scan_libraries
from nasca.server.auth import AccessController, CallerContext
from nasca.server.config import ServerConfig, resolve_web_dir
from nasca.server.jobs import JobManager, JobRecord
from nasca.server.schemas import BaseQueryRequest, ProfileRequest, QueryRequest
from nasca.server.state import ServerState
from nasca_client.results import build_profile_result, build_query_result
from nasca_client.wire import (
    NASCA_BIN_CONTENT_TYPE,
    PARQUET_CONTENT_TYPE,
    decode_prepared_loci_payload,
    encode_query_result_bin,
    encode_query_result_json,
)

logger = logging.getLogger("nasca.server")
API_VERSION = "1"


class MaxBodySizeMiddleware:
    """Reject HTTP request bodies exceeding `max_bytes` (handles both Content-Length and chunked)."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = int(max_bytes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                if int(raw_cl.decode("ascii")) > self.max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"Request body exceeds max_request_bytes={self.max_bytes}. "
                                "Reduce the number of loci or upload BED coordinates with a hosted genome."
                            )
                        },
                    )
                    await resp(scope, receive, send)
                    return
            except ValueError:
                pass

        received_total = 0

        async def limited_receive() -> Message:
            nonlocal received_total
            msg = await receive()
            if msg["type"] == "http.request":
                received_total += len(msg.get("body", b""))
                if received_total > self.max_bytes:
                    raise _BodyTooLargeError()
            return msg

        try:
            await self.app(scope, limited_receive, send)
        except _BodyTooLargeError:
            resp = JSONResponse(
                status_code=413,
                content={
                    "detail": (
                        f"Request body exceeds max_request_bytes={self.max_bytes}. "
                        "Reduce the number of loci or upload BED coordinates with a hosted genome."
                    )
                },
            )
            await resp(scope, receive, send)


class _BodyTooLargeError(Exception):
    pass


class SecurityHeadersMiddleware:
    """Attach baseline browser security headers (CSP skipped on Swagger/ReDoc UI paths)."""

    _CSP_VALUE = (
        b"default-src 'self'; "
        b"script-src 'self'; "
        b"style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        b"font-src 'self' https://fonts.gstatic.com; "
        b"img-src 'self' data: blob:; "
        b"connect-src 'self'; "
        b"frame-ancestors 'none'; "
        b"base-uri 'self'"
    )

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path") or "")
        skip_csp = path in ("/docs", "/redoc") or path.startswith(("/docs/", "/redoc/"))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers") or [])
                existing = {k.lower() for k, _ in headers}
                if b"x-content-type-options" not in existing:
                    headers.append((b"x-content-type-options", b"nosniff"))
                if b"x-frame-options" not in existing:
                    headers.append((b"x-frame-options", b"DENY"))
                if b"referrer-policy" not in existing:
                    headers.append((b"referrer-policy", b"no-referrer"))
                if not skip_csp and b"content-security-policy" not in existing:
                    headers.append((b"content-security-policy", self._CSP_VALUE))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _parse_bed_text(bed_text: str) -> list[dict[str, Any]]:
    intervals: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(bed_text.splitlines(), start=1):
        line = raw_line.strip()
        if (
            not line
            or line.startswith("#")
            or line.startswith("track ")
            or line.startswith("browser ")
        ):
            continue
        fields = line.split("\t") if "\t" in line else line.split()
        if len(fields) < 3:
            raise ValueError(f"BED line {line_no} has fewer than 3 columns")
        try:
            start = int(fields[1])
            end = int(fields[2])
        except ValueError as exc:
            raise ValueError(f"Invalid BED coordinates on line {line_no}") from exc
        if start < 0 or end < start:
            raise ValueError(f"Invalid BED interval [{start}, {end}) on line {line_no}")
        name = fields[3].strip() if len(fields) >= 4 else None
        strand = fields[5].strip() if len(fields) >= 6 else None
        intervals.append(
            {
                "chrom": fields[0].strip(),
                "start": start,
                "end": end,
                "name": name if name and name != "." else None,
                "strand": strand if strand else None,
            }
        )
    return intervals


def _validate_and_prepare_loci(
    req: BaseQueryRequest,
    state: ServerState,
    caller: CallerContext,
    *,
    is_profile: bool,
) -> tuple[PreparedLoci, list[dict[str, Any]], int, int]:
    """Validate locus mode and caller size limits, returning `(PreparedLoci, locus_meta, n_loci, total_bp)`."""
    has_seq = req.sequences is not None
    has_bed = req.bed_intervals is not None or req.bed_text is not None
    has_prep = req.prepared_loci is not None

    n_modes = int(has_seq) + int(has_bed) + int(has_prep)
    if n_modes != 1:
        raise HTTPException(
            status_code=422,
            detail="Specify exactly one locus source: 'sequences', 'bed_intervals'/'bed_text' + 'genome', or 'prepared_loci'",
        )
    if req.bed_intervals is not None and req.bed_text is not None:
        raise HTTPException(status_code=422, detail="Specify either 'bed_intervals' or 'bed_text', not both")
    if has_bed and not req.genome:
        raise HTTPException(status_code=422, detail="'genome' is required when querying BED intervals")
    if req.genome and not has_bed:
        raise HTTPException(status_code=422, detail="'genome' is only valid with BED intervals")
    if req.use_mappability is not None and not has_bed:
        raise HTTPException(status_code=422, detail="'use_mappability' is only valid with hosted genome BED queries")

    max_loci = caller.max_profile_loci if is_profile else caller.max_loci
    max_bp = caller.max_profile_total_bp if is_profile else caller.max_total_bp
    kind = "profile" if is_profile else "query"

    def _check_caps(n_loci: int, total_bp: int) -> None:
        if n_loci > max_loci:
            raise HTTPException(
                status_code=413,
                detail={
                    "error": f"{kind} locus count ({n_loci}) exceeds server limit ({max_loci}) for tier '{caller.tier}'",
                    "limit": max_loci,
                    "actual": n_loci,
                    "hint": "Split your BED/FASTA into smaller chunks or use a collaborator API key.",
                },
            )
        if total_bp > max_bp:
            raise HTTPException(
                status_code=413,
                detail={
                    "error": f"{kind} total bases ({total_bp}) exceeds server limit ({max_bp}) for tier '{caller.tier}'",
                    "limit": max_bp,
                    "actual": total_bp,
                    "hint": "Reduce interval width/count or use a collaborator API key.",
                },
            )

    k = state.db_config.k

    if has_seq:
        assert req.sequences is not None
        n_loci = len(req.sequences)
        total_bp = sum(len("".join(seq.split())) for _, seq in req.sequences)
        _check_caps(n_loci, total_bp)
        try:
            prepared, locus_meta = prepare_loci_from_sequences(
                req.sequences, k=k, mask_softmasked=req.mask_softmasked
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return prepared, locus_meta, n_loci, total_bp

    if has_bed:
        assert req.genome is not None
        genome_idx = state.genomes.get(req.genome)
        if genome_idx is None:
            available = sorted(state.genomes.keys())
            raise HTTPException(
                status_code=422,
                detail=f"Unknown hosted genome {req.genome!r}; available genomes: {available}",
            )
        try:
            if req.bed_intervals is not None:
                intervals = [iv.model_dump() for iv in req.bed_intervals]
            else:
                assert req.bed_text is not None
                intervals = _parse_bed_text(req.bed_text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        n_loci = len(intervals)
        total_bp = sum(max(0, int(iv["end"]) - int(iv["start"])) for iv in intervals)
        _check_caps(n_loci, total_bp)

        try:
            prepared, locus_meta = genome_idx.prepare_intervals(
                intervals,
                use_mappability=req.use_mappability,
                stranded=req.stranded,
                mask_softmasked=req.mask_softmasked,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return prepared, locus_meta, n_loci, total_bp

    # Client-prepared columnar loci payload: validate locus_meta and caps BEFORE decoding zstd!
    assert req.prepared_loci is not None
    raw_meta = [m.model_dump(exclude_none=True) for m in req.prepared_loci.locus_meta]
    n_loci = len(raw_meta)
    seen_lids: set[str] = set()
    for m in raw_meta:
        lid = str(m["locus_id"]).strip()
        if not lid:
            raise HTTPException(status_code=422, detail="prepared_loci locus_id must be non-empty")
        if lid in seen_lids:
            raise HTTPException(status_code=422, detail=f"Duplicate locus_id in prepared_loci: {lid!r}")
        seen_lids.add(lid)
        if ("start" in m and "end" in m) and int(m["end"]) < int(m["start"]):
            raise HTTPException(status_code=422, detail=f"Invalid locus_meta interval for {lid!r}")
    _check_caps(n_loci, 0)

    # Tight uncompressed byte ceiling derived directly from caller's max_loci & max_bp budget.
    max_flanked_bp = max_bp + 2 * (k - 1) * n_loci
    # sequences + optional 2 masks + offsets (3 * 8B * (n+1)) + 4 * 4B * n + 1B * n
    tight_uncompressed_cap = 3 * max_flanked_bp + 41 * (n_loci + 1) + 4096

    payload_dict = req.prepared_loci.model_dump()
    payload_dict["locus_meta"] = raw_meta
    try:
        bufs, locus_meta, payload_softmask = decode_prepared_loci_payload(
            payload_dict,
            max_uncompressed_bytes=min(tight_uncompressed_cap, max(state.config.limits.max_request_bytes * 4, 4 * 1024 * 1024)),
            max_loci=max_loci,
            max_total_bp=max_bp,
            k=k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    total_bp = len(bufs["sequences"] or b"")
    if total_bp > max_flanked_bp:
        _check_caps(n_loci, total_bp)

    try:
        prepared = PreparedLoci.from_columnar(
            bufs["sequences"] or b"",
            bufs["seq_offsets"] or b"",
            bufs["plus_starts"] or b"",
            bufs["plus_ends"] or b"",
            bufs["minus_starts"] or b"",
            bufs["minus_ends"] or b"",
            bufs["strand_flags"] or b"",
            plus_masks=bufs["plus_masks"],
            plus_mask_offsets=bufs["plus_mask_offsets"],
            minus_masks=bufs["minus_masks"],
            minus_mask_offsets=bufs["minus_mask_offsets"],
            mask_softmasked=bool(payload_softmask or req.mask_softmasked),
            k=k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if len(prepared) != len(locus_meta):
        raise HTTPException(
            status_code=422,
            detail=f"prepared_loci count ({len(prepared)}) != locus_meta count ({len(locus_meta)})",
        )
    return prepared, locus_meta, n_loci, total_bp


def _resolve_public_libraries(
    state: ServerState,
    where: dict[str, Any] | None,
    include_input: bool,
) -> tuple[list[dict[str, Any]], list[tuple[int, int, bool]], list[int | None], np.ndarray]:
    try:
        with Catalog(state.db_path, read_only=True) as cat:
            obs_records, scan_libs, ctrl_scan_indices, ctrl_effective_reads, _ = (
                resolve_scan_libraries(
                    cat,
                    where,
                    include_input,
                    sanitize_public=True,
                    strip_extra_meta_keys=state.config.server.strip_extra_meta_keys,
                )
            )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    clean_obs = [{k: v for k, v in rec.items() if k != "extra_meta"} for rec in obs_records]
    return clean_obs, scan_libs, ctrl_scan_indices, ctrl_effective_reads


def _check_job_access(rec: JobRecord, caller: CallerContext) -> None:
    """Protect API-key-submitted jobs from being read by other principals."""
    if rec.owner_is_key and caller.tier != "admin" and caller.principal != rec.owner_principal:
        raise HTTPException(status_code=404, detail=f"Job {rec.job_id!r} not found")


def create_app(config: ServerConfig) -> FastAPI:
    """Construct the FastAPI application bound to `config`."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = ServerState(config)
        access = AccessController(
            config.auth,
            config.limits,
            config.rate_limit,
            trust_cloudflare_headers=config.server.trust_cloudflare_headers,
        )
        jobs = JobManager(config.limits, max_workers=config.engine.max_concurrent_batch)
        await jobs.start()
        app.state.nasca = state
        app.state.access = access
        app.state.jobs = jobs
        app.state.interactive_sem = asyncio.Semaphore(
            max(1, config.engine.max_concurrent_interactive)
        )
        try:
            yield
        finally:
            await jobs.stop()

    app = FastAPI(
        title="Nasca Query API",
        version=API_VERSION,
        description=(
            "Public HTTP API for reference-free 5'-anchored nascent RNA initiation queries "
            "(csRNA-seq, GRO-cap, PRO-cap)."
        ),
        lifespan=lifespan,
    )
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=config.limits.max_request_bytes)
    app.add_middleware(SecurityHeadersMiddleware)
    if config.server.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=config.server.cors_origins,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type"],
            expose_headers=["Retry-After", "X-RateLimit-Limit", "X-RateLimit-Remaining"],
        )

    def _get_state() -> ServerState:
        return app.state.nasca

    def _get_access() -> AccessController:
        return app.state.access

    def _get_jobs() -> JobManager:
        return app.state.jobs

    def _caller_limits_dict(caller: CallerContext) -> dict[str, Any]:
        lim = config.limits
        return {
            "tier": caller.tier,
            "sync_max_loci": lim.sync_max_loci,
            "sync_max_total_bp": lim.sync_max_total_bp,
            "sync_max_profile_loci": lim.sync_max_profile_loci,
            "sync_max_profile_bp": lim.sync_max_profile_bp,
            "max_loci": caller.max_loci,
            "max_total_bp": caller.max_total_bp,
            "max_profile_loci": caller.max_profile_loci,
            "max_profile_total_bp": caller.max_profile_total_bp,
            "max_request_bytes": lim.max_request_bytes,
            "max_response_bytes": lim.max_response_bytes,
            "rpm_limit": caller.rpm_limit,
            "batch_per_hour_limit": caller.batch_per_hour_limit,
        }

    @app.api_route("/health", methods=["GET", "HEAD"], include_in_schema=False)
    @app.api_route("/v1/health", methods=["GET", "HEAD"])
    async def health() -> dict[str, Any]:
        state = _get_state()
        jobs = _get_jobs()
        return {
            "status": "ok",
            "api_version": API_VERSION,
            "db_k": state.db_config.k,
            "n_chunks_loaded": state.engine.chunk_count(),
            "generation": state.engine.generation(),
            "active_jobs": jobs.active_count,
            "queued_jobs": jobs.queued_count,
        }

    @app.get("/v1/info")
    async def info(request: Request, response: Response) -> dict[str, Any]:
        access = _get_access()
        caller = access.authenticate(request)
        for hk, hv in access.enforce_rpm(caller).items():
            response.headers[hk] = hv
        state = _get_state()
        summary = await asyncio.to_thread(state.get_public_summary)
        summary["api_version"] = API_VERSION
        summary["limits"] = _caller_limits_dict(caller)
        return summary

    @app.get("/v1/catalog/facets")
    async def catalog_facets(request: Request, response: Response) -> dict[str, list[dict[str, Any]]]:
        access = _get_access()
        caller = access.authenticate(request)
        for hk, hv in access.enforce_rpm(caller).items():
            response.headers[hk] = hv
        return await asyncio.to_thread(_get_state().get_facets)

    @app.get("/v1/catalog/studies")
    async def catalog_studies(
        request: Request,
        response: Response,
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        access = _get_access()
        caller = access.authenticate(request)
        for hk, hv in access.enforce_rpm(caller).items():
            response.headers[hk] = hv
        state = _get_state()

        def _fetch() -> tuple[list[dict[str, Any]], int]:
            state.reload(force=False, strict=False)
            with Catalog(state.db_path, read_only=True) as cat:
                return cat.list_studies(limit=limit, offset=offset)

        studies, total = await asyncio.to_thread(_fetch)
        return {"studies": studies, "total": total, "limit": limit, "offset": offset}

    @app.get("/v1/catalog/libraries")
    async def catalog_libraries(
        request: Request,
        response: Response,
        where_json: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        access = _get_access()
        caller = access.authenticate(request)
        for hk, hv in access.enforce_rpm(caller).items():
            response.headers[hk] = hv
        where: dict[str, Any] | None = None
        if where_json:
            try:
                parsed = json.loads(where_json)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=422, detail=f"Invalid where_json: {exc}") from exc
            if not isinstance(parsed, dict):
                raise HTTPException(status_code=422, detail="where_json must be a JSON object")
            where = parsed
        state = _get_state()

        def _fetch() -> list[dict[str, Any]]:
            state.reload(force=False, strict=False)
            with Catalog(state.db_path, read_only=True) as cat:
                return cat.query_libraries(
                    filters=where,
                    limit=limit,
                    offset=offset,
                    sanitize_public=True,
                    strip_extra_meta_keys=state.config.server.strip_extra_meta_keys,
                )

        try:
            libs = await asyncio.to_thread(_fetch)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"libraries": libs, "limit": limit, "offset": offset}

    def _run_aggregate_bytes(
        state: ServerState,
        req: QueryRequest,
        prepared: PreparedLoci,
        locus_meta: list[dict[str, Any]],
        lane: str,
        resolved_libs: tuple[
            list[dict[str, Any]],
            list[tuple[int, int, bool]],
            list[int | None],
            np.ndarray,
        ]
        | None = None,
    ) -> tuple[bytes, str]:
        if resolved_libs is None:
            obs_records, scan_libs, ctrl_scan_indices, ctrl_effective_reads = (
                _resolve_public_libraries(state, req.where, req.include_input)
            )
        else:
            obs_records, scan_libs, ctrl_scan_indices, ctrl_effective_reads = resolved_libs

        scan_ids = [int(lib_id) for lib_id, _, _ in scan_libs]
        if not state.ensure_libraries_loaded(scan_ids):
            raise HTTPException(
                status_code=503,
                detail="Database chunks are reloading; please retry shortly",
                headers={"Retry-After": "2"},
            )

        opts = {
            "k": state.db_config.k,
            "min_run_count": req.min_run_count,
            "max_runs_fraction": req.max_runs_fraction,
            "max_kmer_cpm": req.max_kmer_cpm,
            "mask_low_complexity": req.mask_low_complexity,
        }
        raw = state.engine.query_aggregate(prepared, scan_libs, opts, lane=lane)

        if req.format == "nasca-bin":
            blob = encode_query_result_bin(
                k=state.db_config.k,
                obs_records=obs_records,
                locus_meta=locus_meta,
                n_scan=len(scan_libs),
                ctrl_scan_indices=ctrl_scan_indices,
                ctrl_effective_reads=ctrl_effective_reads,
                raw=raw,
            )
            return blob, NASCA_BIN_CONTENT_TYPE

        res = build_query_result(
            k=state.db_config.k,
            pseudocount=req.pseudocount,
            obs_records=obs_records,
            locus_meta=locus_meta,
            n_scan=len(scan_libs),
            ctrl_scan_indices=ctrl_scan_indices,
            ctrl_effective_reads=ctrl_effective_reads,
            raw=raw,
        )
        if req.format == "parquet":
            buf = io.BytesIO()
            res.to_polars(dense=False).write_parquet(buf)
            return buf.getvalue(), PARQUET_CONTENT_TYPE

        js_bytes = json.dumps(encode_query_result_json(res), separators=(",", ":")).encode("utf-8")
        return js_bytes, "application/json"

    def _run_profile_bytes(
        state: ServerState,
        req: ProfileRequest,
        prepared: PreparedLoci,
        locus_meta: list[dict[str, Any]],
        lane: str,
        resolved_libs: tuple[
            list[dict[str, Any]],
            list[tuple[int, int, bool]],
            list[int | None],
            np.ndarray,
        ]
        | None = None,
    ) -> tuple[bytes, str]:
        if resolved_libs is None:
            obs_records, scan_libs, ctrl_scan_indices, _ = _resolve_public_libraries(
                state, req.where, req.include_input
            )
        else:
            obs_records, scan_libs, ctrl_scan_indices, _ = resolved_libs

        scan_ids = [int(lib_id) for lib_id, _, _ in scan_libs]
        if not state.ensure_libraries_loaded(scan_ids):
            raise HTTPException(
                status_code=503,
                detail="Database chunks are reloading; please retry shortly",
                headers={"Retry-After": "2"},
            )

        opts = {
            "k": state.db_config.k,
            "min_run_count": req.min_run_count,
            "max_runs_fraction": req.max_runs_fraction,
            "max_kmer_cpm": req.max_kmer_cpm,
            "mask_low_complexity": req.mask_low_complexity,
        }
        raw = state.engine.query_profile(prepared, scan_libs, opts, lane=lane)
        prof = build_profile_result(
            obs_records=obs_records,
            locus_meta=locus_meta,
            ctrl_scan_indices=ctrl_scan_indices,
            raw=raw,
        )
        if req.format == "parquet":
            buf = io.BytesIO()
            prof.to_polars().write_parquet(buf)
            return buf.getvalue(), PARQUET_CONTENT_TYPE

        payload = {"rows": prof.to_polars().to_dicts()}
        return json.dumps(payload, separators=(",", ":")).encode("utf-8"), "application/json"

    async def _dispatch_sync_or_async(
        *,
        kind: str,
        caller: CallerContext,
        rl_headers: dict[str, str],
        use_async: bool,
        sync_runner: Callable[[], tuple[bytes, str]],
        async_runner: Callable[[], tuple[bytes, str]],
    ) -> Response:
        jobs = _get_jobs()
        if use_async:
            if not jobs.has_capacity():
                raise HTTPException(
                    status_code=503,
                    detail="Job queue is full; please retry shortly",
                    headers={"Retry-After": "10"},
                )
            _get_access().enforce_batch_quota(caller)
            try:
                rec = jobs.submit(
                    kind,  # type: ignore[arg-type]
                    async_runner,
                    owner_principal=caller.principal,
                    owner_is_key=caller.key_id is not None,
                )
            except OverflowError as exc:
                raise HTTPException(
                    status_code=503,
                    detail=str(exc),
                    headers={"Retry-After": "10"},
                ) from exc
            return JSONResponse(
                status_code=202,
                content=jobs.to_status_dict(rec),
                headers=rl_headers,
            )

        sem: asyncio.Semaphore = app.state.interactive_sem
        await sem.acquire()
        task = asyncio.create_task(asyncio.to_thread(sync_runner))
        # Release the semaphore only when the thread task actually completes (even after timeout).
        task.add_done_callback(lambda _t: sem.release())
        try:
            payload, content_type = await asyncio.wait_for(
                asyncio.shield(task),
                timeout=config.limits.sync_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            raise HTTPException(
                status_code=503,
                detail="Interactive query timed out; retry with prefer_async=true or fewer loci",
                headers={"Retry-After": "5"},
            ) from exc
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Sync %s failed", kind)
            raise HTTPException(status_code=500, detail="Internal query execution error") from exc

        if len(payload) > config.limits.max_response_bytes:
            raise HTTPException(
                status_code=413,
                detail=(
                    f"Result payload ({len(payload)} bytes) exceeds max_response_bytes="
                    f"{config.limits.max_response_bytes}; narrow --where filters or split BED intervals"
                ),
            )
        return Response(content=payload, media_type=content_type, headers=rl_headers)

    @app.post("/v1/query")
    async def post_query(req: QueryRequest, request: Request) -> Response:
        access = _get_access()
        caller = access.authenticate(request)
        rl_headers = access.enforce_rpm(caller)
        state = _get_state()

        def _prep():
            state.reload(force=False, strict=False)
            prepared, locus_meta, n_loci, total_bp = _validate_and_prepare_loci(
                req, state, caller, is_profile=False
            )
            resolved_libs = _resolve_public_libraries(state, req.where, req.include_input)
            return prepared, locus_meta, n_loci, total_bp, resolved_libs

        prepared, locus_meta, n_loci, total_bp, resolved_libs = await asyncio.to_thread(_prep)

        use_async = (
            req.prefer_async
            or n_loci > config.limits.sync_max_loci
            or total_bp > config.limits.sync_max_total_bp
        )
        return await _dispatch_sync_or_async(
            kind="query",
            caller=caller,
            rl_headers=rl_headers,
            use_async=use_async,
            sync_runner=lambda: _run_aggregate_bytes(
                state, req, prepared, locus_meta, "interactive", resolved_libs=resolved_libs
            ),
            # Re-resolve libraries when batch worker executes so fresh ingests/hot-reloads match.
            async_runner=lambda: _run_aggregate_bytes(
                state, req, prepared, locus_meta, "batch", resolved_libs=None
            ),
        )

    @app.post("/v1/profile")
    async def post_profile(req: ProfileRequest, request: Request) -> Response:
        access = _get_access()
        caller = access.authenticate(request)
        rl_headers = access.enforce_rpm(caller)
        state = _get_state()

        def _prep():
            state.reload(force=False, strict=False)
            prepared, locus_meta, n_loci, total_bp = _validate_and_prepare_loci(
                req, state, caller, is_profile=True
            )
            resolved_libs = _resolve_public_libraries(state, req.where, req.include_input)
            return prepared, locus_meta, n_loci, total_bp, resolved_libs

        prepared, locus_meta, n_loci, total_bp, resolved_libs = await asyncio.to_thread(_prep)

        use_async = (
            req.prefer_async
            or n_loci > config.limits.sync_max_profile_loci
            or total_bp > config.limits.sync_max_profile_bp
        )
        return await _dispatch_sync_or_async(
            kind="profile",
            caller=caller,
            rl_headers=rl_headers,
            use_async=use_async,
            sync_runner=lambda: _run_profile_bytes(
                state, req, prepared, locus_meta, "interactive", resolved_libs=resolved_libs
            ),
            async_runner=lambda: _run_profile_bytes(
                state, req, prepared, locus_meta, "batch", resolved_libs=None
            ),
        )

    @app.get("/v1/jobs/{job_id}")
    async def get_job_status(job_id: str, request: Request, response: Response) -> dict[str, Any]:
        access = _get_access()
        caller = access.authenticate(request)
        for hk, hv in access.enforce_rpm(caller).items():
            response.headers[hk] = hv
        jobs = _get_jobs()
        rec = jobs.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
        _check_job_access(rec, caller)
        return jobs.to_status_dict(rec)

    @app.get("/v1/jobs/{job_id}/result")
    async def get_job_result(job_id: str, request: Request) -> Response:
        access = _get_access()
        caller = access.authenticate(request)
        rl_headers = access.enforce_rpm(caller)
        jobs = _get_jobs()
        rec = jobs.get(job_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
        _check_job_access(rec, caller)
        if rec.status in ("queued", "running"):
            raise HTTPException(status_code=409, detail=f"Job {job_id!r} is still {rec.status}")
        if rec.status == "expired":
            raise HTTPException(status_code=410, detail=rec.error or "Job result expired")
        if rec.status == "failed":
            raise HTTPException(status_code=422, detail=rec.error or "Job failed")
        pinned = jobs.acquire_download(rec)
        if pinned is None:
            raise HTTPException(status_code=410, detail=rec.error or "Job result expired")
        return FileResponse(
            path=pinned,
            media_type=rec.content_type or "application/octet-stream",
            headers=rl_headers,
            background=BackgroundTask(jobs.release_download, rec),
        )

    @app.get("/v1/genomes/{genome}/sequence")
    async def genome_sequence(
        genome: str,
        request: Request,
        response: Response,
        chrom: str = Query(..., min_length=1, max_length=128),
        start: int = Query(..., ge=0),
        end: int = Query(..., ge=0),
        include_mappability: bool = Query(default=False),
    ) -> dict[str, Any]:
        access = _get_access()
        caller = access.authenticate(request)
        for hk, hv in access.enforce_rpm(caller).items():
            response.headers[hk] = hv
        state = _get_state()
        genome_idx = state.genomes.get(genome)
        if genome_idx is None:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown hosted genome {genome!r}; available genomes: {sorted(state.genomes.keys())}",
            )

        def _fetch_slice() -> tuple[str, tuple[list[list[int]], list[list[int]]] | None]:
            seq_val = genome_idx.slice_sequence(chrom, start, end, max_bp=25_000)
            runs = (
                genome_idx.slice_mappability_runs(chrom, start, end, max_bp=25_000)
                if include_mappability
                else None
            )
            return seq_val, runs

        try:
            seq, map_runs = await asyncio.to_thread(_fetch_slice)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        body: dict[str, Any] = {
            "genome": genome,
            "chrom": chrom.strip(),
            "start": start,
            "end": end,
            "sequence": seq,
        }
        if include_mappability:
            body["masked_plus_runs"] = map_runs[0] if map_runs is not None else None
            body["masked_minus_runs"] = map_runs[1] if map_runs is not None else None
        return body

    @app.get("/v1/genomes/{genome}/genes")
    async def genome_genes(
        genome: str,
        request: Request,
        response: Response,
        q: str | None = Query(default=None, max_length=128),
        chrom: str | None = Query(default=None, max_length=128),
        start: int | None = Query(default=None, ge=0),
        end: int | None = Query(default=None, ge=0),
        limit: int = Query(default=15, ge=1, le=100),
    ) -> dict[str, Any]:
        access = _get_access()
        caller = access.authenticate(request)
        for hk, hv in access.enforce_rpm(caller).items():
            response.headers[hk] = hv
        state = _get_state()
        if genome not in state.genomes:
            raise HTTPException(
                status_code=404,
                detail=f"Unknown hosted genome {genome!r}; available genomes: {sorted(state.genomes.keys())}",
            )
        gene_idx = state.gene_indices.get(genome)
        if gene_idx is None:
            raise HTTPException(
                status_code=404,
                detail=f"Gene annotations are not configured for hosted genome {genome!r}",
            )
        has_region_param = chrom is not None or start is not None or end is not None
        if q is not None and has_region_param:
            raise HTTPException(
                status_code=422,
                detail="Specify either 'q' or 'chrom'/'start'/'end', not both",
            )
        if q is not None:
            if not q.strip():
                raise HTTPException(status_code=422, detail="Query parameter 'q' must be non-empty")
            genes = await asyncio.to_thread(gene_idx.search, q, limit=limit)
            return {"genome": genome, "genes": genes}
        if chrom is not None and start is not None and end is not None:
            if not chrom.strip():
                raise HTTPException(status_code=422, detail="Query parameter 'chrom' must be non-empty")
            if end < start:
                raise HTTPException(status_code=422, detail=f"Invalid genomic region [{start}, {end})")
            genes = await asyncio.to_thread(gene_idx.query_region, chrom, start, end, limit=limit)
            return {"genome": genome, "genes": genes}
        raise HTTPException(
            status_code=422,
            detail="Provide either 'q' for gene symbol search or 'chrom', 'start', and 'end' for region overlap",
        )

    @app.post("/v1/admin/reload")
    async def admin_reload(request: Request) -> dict[str, Any]:
        _get_access().authenticate(request, require_admin=True)
        return await asyncio.to_thread(_get_state().reload, force=True, strict=True)

    resolved_web_dir = resolve_web_dir(config.server)
    if resolved_web_dir is not None:
        web_root = resolved_web_dir.resolve()
        assets_root = (web_root / "assets").resolve()
        index_html = (web_root / "index.html").resolve()
        _reserved_prefixes = frozenset({"v1", "health", "docs", "redoc", "openapi.json"})

        @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
        async def serve_spa_root() -> Response:
            return FileResponse(index_html, headers={"Cache-Control": "no-cache"})

        @app.api_route("/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
        async def serve_spa_path(full_path: str) -> Response:
            if "\x00" in full_path:
                raise HTTPException(status_code=404, detail="Not Found")
            cleaned = full_path.lstrip("/")
            first_seg = cleaned.split("/", 1)[0].lower()
            if first_seg in _reserved_prefixes:
                raise HTTPException(status_code=404, detail="Not Found")

            if cleaned:
                rel_path = Path(cleaned)
                if any(part.startswith(".") for part in rel_path.parts):
                    raise HTTPException(status_code=404, detail="Not Found")
                try:
                    candidate = (web_root / rel_path).resolve()
                    is_allowed = candidate.is_relative_to(web_root)
                    is_file = is_allowed and candidate.is_file()
                except (ValueError, OSError):
                    raise HTTPException(status_code=404, detail="Not Found") from None
                if not is_allowed:
                    raise HTTPException(status_code=404, detail="Not Found")
                if is_file:
                    if candidate == index_html:
                        cache_ctrl = "no-cache"
                    elif candidate.is_relative_to(assets_root):
                        cache_ctrl = "public, max-age=31536000, immutable"
                    else:
                        cache_ctrl = "public, max-age=3600"
                    return FileResponse(candidate, headers={"Cache-Control": cache_ctrl})
                if first_seg == "assets" or "." in rel_path.name:
                    raise HTTPException(status_code=404, detail="Not Found")

            return FileResponse(index_html, headers={"Cache-Control": "no-cache"})

    return app
