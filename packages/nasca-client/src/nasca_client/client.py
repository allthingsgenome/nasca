"""Pure-Python HTTP client (`RemoteNascaDB`) for querying a hosted Nasca Query API."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import time
from typing import Any, Sequence
from urllib.parse import urlparse

import httpx
import polars as pl

from nasca_client.exceptions import (
    NascaAuthError,
    NascaJobFailedError,
    NascaPayloadTooLargeError,
    NascaRateLimitError,
    NascaRemoteError,
    NascaServerBusyError,
    NascaTimeoutError,
    NascaValidationError,
)
from nasca_client.loci_io import extract_bed_columnar_local, parse_bed_file, parse_fasta_file
from nasca_client.results import ProfileResult, QueryResult
from nasca_client.wire import (
    NASCA_BIN_CONTENT_TYPE,
    PARQUET_CONTENT_TYPE,
    decode_query_result_bin,
    encode_prepared_loci_payload,
)


def _normalize_sequences(
    sequences: str | Sequence[str] | Sequence[tuple[str, str]],
) -> list[list[str]]:
    if isinstance(sequences, bytes):
        raise NascaValidationError("sequences must be a str or sequence of str / (id, seq) pairs")
    items: Sequence[str] | Sequence[tuple[str, str]]
    if isinstance(sequences, str):
        items = [sequences]
    else:
        items = sequences

    out: list[list[str]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(items):
        if isinstance(item, str):
            lid = f"locus_{idx}"
            seq = "".join(item.split())
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            raw_id, raw_seq = item
            if not isinstance(raw_id, str) or not isinstance(raw_seq, str):
                raise NascaValidationError(f"Sequence entry at index {idx} must be (str, str)")
            lid = raw_id.strip()
            if not lid:
                raise NascaValidationError(f"Empty locus_id at index {idx}")
            seq = "".join(raw_seq.split())
        else:
            raise NascaValidationError(
                f"Invalid sequence entry at index {idx}: expected str or (locus_id, seq)"
            )
        if lid in seen_ids:
            raise NascaValidationError(f"Duplicate locus_id: {lid!r}")
        seen_ids.add(lid)
        out.append([lid, seq])
    return out


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict):
            detail = body.get("detail") or body.get("error") or body.get("message")
            if isinstance(detail, dict):
                return json.dumps(detail)
            if detail is not None:
                return str(detail)
    except Exception:
        pass
    text = resp.text.strip()
    return text or f"HTTP {resp.status_code}"


def _parse_retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("retry-after")
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _raise_for_response(resp: httpx.Response) -> None:
    if resp.status_code < 400:
        return
    detail = _extract_error_detail(resp)
    code = resp.status_code
    if code in (401, 403):
        raise NascaAuthError(detail, status_code=code)
    if code in (400, 422):
        raise NascaValidationError(detail, status_code=code)
    if code == 413:
        raise NascaPayloadTooLargeError(detail, status_code=code)
    if code == 429:
        raise NascaRateLimitError(detail, status_code=code, retry_after=_parse_retry_after(resp))
    if code == 503:
        raise NascaServerBusyError(detail, status_code=code, retry_after=_parse_retry_after(resp))
    raise NascaRemoteError(f"HTTP {code}: {detail}", status_code=code)


class RemoteNascaDB:
    """High-level pure-Python client for querying a remote Nasca Query API server."""

    def __init__(
        self,
        url: str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        poll_interval: float = 0.25,
        max_wait: float = 600.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        cleaned = url.strip().rstrip("/")
        if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            raise NascaValidationError(f"Remote Nasca URL must start with http:// or https://, got {url!r}")
        self.base_url = cleaned
        self.api_key = api_key if api_key is not None else os.environ.get("NASCA_TOKEN")
        self.timeout = float(timeout)
        self.poll_interval = float(poll_interval)
        self.max_wait = float(max_wait)
        self._owns_client = http_client is None
        parsed_host = (urlparse(self.base_url).hostname or "").lower()
        is_loopback = parsed_host in {"127.0.0.1", "localhost", "::1"}
        self._client = (
            http_client
            if http_client is not None
            else httpx.Client(
                base_url=self.base_url + "/",
                timeout=self.timeout,
                trust_env=not is_loopback,
            )
        )
        self._cached_k: int | None = None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> RemoteNascaDB:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "*/*"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        try:
            resp = self._client.request(
                method,
                path,
                params=params,
                json=json_body,
                headers=self._headers(),
            )
        except httpx.TimeoutException as exc:
            raise NascaTimeoutError(f"Request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise NascaRemoteError(f"HTTP transport error: {exc}") from exc
        _raise_for_response(resp)
        return resp

    def health(self) -> dict[str, Any]:
        return dict(self._request("GET", "v1/health").json())

    def info(self) -> dict[str, Any]:
        data = dict(self._request("GET", "v1/info").json())
        if "k" in data:
            self._cached_k = int(data["k"])
        return data

    def facets(self) -> dict[str, list[dict[str, Any]]]:
        return dict(self._request("GET", "v1/catalog/facets").json())

    def studies(self, *, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        return dict(
            self._request(
                "GET", "v1/catalog/studies", params={"limit": limit, "offset": offset}
            ).json()
        )

    def libraries(
        self,
        *,
        where: dict[str, Any] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if where:
            params["where_json"] = json.dumps(where)
        return dict(self._request("GET", "v1/catalog/libraries", params=params).json())

    def _get_k(self) -> int:
        if self._cached_k is None:
            info = self.info()
            self._cached_k = int(info["k"])
        return self._cached_k

    def _build_locus_payload(
        self,
        *,
        sequences: str | Sequence[str] | Sequence[tuple[str, str]] | None,
        fasta: Path | str | None,
        bed: Path | str | None,
        genome: str | None,
        mappability: Path | str | None,
        use_mappability: bool | None,
        stranded: bool,
        mask_softmasked: bool,
    ) -> dict[str, Any]:
        has_seq = sequences is not None
        has_bed = bed is not None
        has_fasta = fasta is not None
        has_genome = genome is not None

        if has_seq and (has_bed or has_fasta or has_genome):
            raise NascaValidationError("Pass at most one locus source: sequences, fasta, or bed")
        if not has_seq and not has_bed and not has_fasta:
            raise NascaValidationError(
                "Must provide one of: sequences, fasta, bed + genome, or bed + fasta"
            )
        if has_genome and not has_bed:
            raise NascaValidationError("genome=... requires bed=...")
        if has_bed and has_genome and has_fasta:
            raise NascaValidationError("Pass either genome=... OR local fasta=..., not both")
        if has_bed and not has_genome and not has_fasta:
            raise NascaValidationError(
                "BED queries require either a hosted genome='...' or a local fasta='...'"
            )
        if mappability is not None and (not has_bed or has_genome):
            raise NascaValidationError(
                "Local mappability=... is only valid with local bed + fasta; "
                "for hosted genomes use use_mappability=True/False"
            )
        if use_mappability is not None and not has_genome:
            raise NascaValidationError("use_mappability is only valid with a hosted genome='...'")

        if has_seq:
            assert sequences is not None
            return {
                "sequences": _normalize_sequences(sequences),
                "mask_softmasked": bool(mask_softmasked),
            }

        if has_fasta and not has_bed:
            assert fasta is not None
            records = parse_fasta_file(fasta)
            return {
                "sequences": [[lid, seq] for lid, seq in records],
                "mask_softmasked": bool(mask_softmasked),
            }

        assert bed is not None
        if has_genome:
            intervals = parse_bed_file(bed)
            payload: dict[str, Any] = {
                "genome": str(genome),
                "bed_intervals": intervals,
                "stranded": bool(stranded),
                "mask_softmasked": bool(mask_softmasked),
            }
            if use_mappability is not None:
                payload["use_mappability"] = bool(use_mappability)
            return payload

        # Local BED + local FASTA (+ optional local .nmap via nasca._core if installed)
        assert fasta is not None
        k = self._get_k()
        if mappability is not None:
            try:
                from nasca.fasta import prepare_loci_from_bed  # type: ignore[import-not-found]
            except ImportError as exc:
                raise NascaValidationError(
                    "Local .nmap mappability files require the full `nasca` package (`nasca._core`). "
                    "For pure-Python `nasca-client`, use a server-hosted genome (genome='hg38') "
                    "or install full `nasca`."
                ) from exc
            prepared, locus_meta = prepare_loci_from_bed(
                bed,
                fasta,
                k=k,
                mappability_path=mappability,
                stranded=stranded,
                mask_softmasked=mask_softmasked,
            )
            columnar = prepared.to_columnar_bytes()
            # Softmasking is already baked into prepared masks if mask_softmasked=True.
            return {
                "prepared_loci": encode_prepared_loci_payload(
                    columnar, locus_meta, mask_softmasked=False
                ),
                "mask_softmasked": False,
            }

        columnar, locus_meta = extract_bed_columnar_local(bed, fasta, k=k, stranded=stranded)
        return {
            "prepared_loci": encode_prepared_loci_payload(
                columnar, locus_meta, mask_softmasked=mask_softmasked
            ),
            "mask_softmasked": bool(mask_softmasked),
        }

    def _safe_job_relpath(self, raw_url: str | None, fallback: str) -> str:
        """Ensure server-returned job poll/result paths cannot redirect Bearer tokens off-origin."""
        if not raw_url:
            return fallback
        parsed = urlparse(str(raw_url))
        if parsed.scheme or parsed.netloc:
            raise NascaRemoteError(
                f"Refusing off-origin job URL from server: {raw_url!r}"
            )
        rel = parsed.path.lstrip("/")
        if not rel.startswith("v1/jobs/") or ".." in rel.split("/"):
            raise NascaRemoteError(f"Unexpected job path from server: {raw_url!r}")
        return rel

    def _wait_for_job(self, accepted_body: dict[str, Any]) -> httpx.Response:
        job_id = str(accepted_body["job_id"])
        if not job_id or "/" in job_id or ".." in job_id:
            raise NascaRemoteError(f"Invalid job_id returned by server: {job_id!r}")
        status_url = self._safe_job_relpath(accepted_body.get("status_url"), f"v1/jobs/{job_id}")
        result_url = self._safe_job_relpath(
            accepted_body.get("result_url"), f"v1/jobs/{job_id}/result"
        )

        deadline = time.monotonic() + self.max_wait
        delay = max(0.01, self.poll_interval)
        while True:
            st_resp = self._request("GET", status_url)
            st = st_resp.json()
            state = st.get("status")
            if state == "completed":
                return self._request("GET", result_url)
            if state in ("failed", "expired"):
                raise NascaJobFailedError(
                    f"Remote job {job_id} {state}: {st.get('error') or 'unknown error'}"
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise NascaTimeoutError(
                    f"Timed out waiting {self.max_wait:.1f}s for remote job {job_id} (last status={state!r})"
                )
            time.sleep(min(delay, remaining))
            delay = min(delay * 1.5, 2.0)

    def query(
        self,
        sequences: str | Sequence[str] | Sequence[tuple[str, str]] | None = None,
        fasta: Path | str | None = None,
        bed: Path | str | None = None,
        genome: str | None = None,
        mappability: Path | str | None = None,
        use_mappability: bool | None = None,
        where: dict[str, Any] | None = None,
        include_input: bool = True,
        stranded: bool = False,
        min_run_count: int = 1,
        max_runs_fraction: float | None = None,
        max_kmer_cpm: float | None = None,
        mask_low_complexity: bool = False,
        mask_softmasked: bool = False,
        pseudocount: float = 0.5,
        prefer_async: bool = False,
    ) -> QueryResult:
        if pseudocount <= 0.0 or not (pseudocount < float("inf")):
            raise NascaValidationError(f"pseudocount must be finite and > 0, got {pseudocount!r}")

        body = self._build_locus_payload(
            sequences=sequences,
            fasta=fasta,
            bed=bed,
            genome=genome,
            mappability=mappability,
            use_mappability=use_mappability,
            stranded=stranded,
            mask_softmasked=mask_softmasked,
        )
        body.update(
            {
                "where": where,
                "include_input": bool(include_input),
                "min_run_count": int(min_run_count),
                "max_runs_fraction": max_runs_fraction,
                "max_kmer_cpm": max_kmer_cpm,
                "mask_low_complexity": bool(mask_low_complexity),
                "pseudocount": float(pseudocount),
                "format": "nasca-bin",
                "prefer_async": bool(prefer_async),
            }
        )

        resp = self._request("POST", "v1/query", json_body=body)
        if resp.status_code == 202:
            resp = self._wait_for_job(resp.json())

        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype != NASCA_BIN_CONTENT_TYPE:
            raise NascaRemoteError(
                f"Unexpected Content-Type {ctype!r} from /v1/query (expected {NASCA_BIN_CONTENT_TYPE!r})"
            )
        return decode_query_result_bin(resp.content, pseudocount=pseudocount)

    def profile(
        self,
        sequences: str | Sequence[str] | Sequence[tuple[str, str]] | None = None,
        fasta: Path | str | None = None,
        bed: Path | str | None = None,
        genome: str | None = None,
        mappability: Path | str | None = None,
        use_mappability: bool | None = None,
        where: dict[str, Any] | None = None,
        include_input: bool = True,
        stranded: bool = False,
        min_run_count: int = 1,
        max_runs_fraction: float | None = None,
        max_kmer_cpm: float | None = None,
        mask_low_complexity: bool = False,
        mask_softmasked: bool = False,
        prefer_async: bool = False,
    ) -> ProfileResult:
        body = self._build_locus_payload(
            sequences=sequences,
            fasta=fasta,
            bed=bed,
            genome=genome,
            mappability=mappability,
            use_mappability=use_mappability,
            stranded=stranded,
            mask_softmasked=mask_softmasked,
        )
        body.update(
            {
                "where": where,
                "include_input": bool(include_input),
                "min_run_count": int(min_run_count),
                "max_runs_fraction": max_runs_fraction,
                "max_kmer_cpm": max_kmer_cpm,
                "mask_low_complexity": bool(mask_low_complexity),
                "format": "parquet",
                "prefer_async": bool(prefer_async),
            }
        )

        resp = self._request("POST", "v1/profile", json_body=body)
        if resp.status_code == 202:
            resp = self._wait_for_job(resp.json())

        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if ctype != PARQUET_CONTENT_TYPE:
            raise NascaRemoteError(
                f"Unexpected Content-Type {ctype!r} from /v1/profile (expected {PARQUET_CONTENT_TYPE!r})"
            )
        df = pl.read_parquet(io.BytesIO(resp.content))
        return ProfileResult(df=df)
