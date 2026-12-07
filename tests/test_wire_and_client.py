"""Tests for pure-Python nasca-client: results, NSCBIN01 wire codec, loci_io, and RemoteNascaDB."""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import pytest

from nasca_client import (
    NascaAuthError,
    NascaPayloadTooLargeError,
    NascaRateLimitError,
    NascaValidationError,
    ProfileResult,
    QueryResult,
    RemoteNascaDB,
)
from nasca_client.loci_io import (
    extract_bed_columnar_local,
    parse_bed_file,
    parse_fasta_file,
)
from nasca_client.results import build_profile_result, build_query_result
from nasca_client.wire import (
    NASCA_BIN_CONTENT_TYPE,
    PARQUET_CONTENT_TYPE,
    decode_prepared_loci_payload,
    decode_query_result_bin,
    encode_prepared_loci_payload,
    encode_query_result_bin,
    encode_query_result_json,
)


def _sample_obs_and_raw():
    obs_records = [
        {
            "library_id": 1,
            "external_id": "SIG_1",
            "study_id": 1,
            "study_accession": "GSE1",
            "study_gse": "GSE1",
            "study_title": "Test",
            "sample_title": "S1",
            "assay_type": "csRNA-seq",
            "flavor": "csrna_se",
            "adapter_seq": "AGATCG",
            "umi_len": 0,
            "paired_control_library_id": 2,
            "has_paired_input": True,
            "paired_control_external_id": "CTRL_1",
            "species": "human",
            "organism": "Homo sapiens",
            "taxonomy_id": 9606,
            "cell_type": "K562",
            "tissue": None,
            "disease": None,
            "genetic_perturbation": None,
            "treatment": "mock",
            "strain": None,
            "replicate": "1",
            "library_layout": "SINGLE",
            "platform": "ILLUMINA",
            "is_active": 1,
            "ingested_at": "2026-12-01T00:00:00Z",
            "total_reads": 1_000_000,
            "kept_reads": 1_000_000,
            "effective_reads": 1_000_000,
            "adapter_trimmed_reads": 0,
            "too_short_reads": 0,
            "filtered_reads": 0,
            "unique_kmers": 100,
            "singleton_kmers": 10,
            "median_insert_len": 30,
            "extra_meta_json": "{}",
        },
        {
            "library_id": 3,
            "external_id": "SIG_2",
            "study_id": 1,
            "study_accession": "GSE1",
            "study_gse": "GSE1",
            "study_title": "Test",
            "sample_title": "S2",
            "assay_type": "csRNA-seq",
            "flavor": "csrna_se",
            "adapter_seq": "AGATCG",
            "umi_len": 0,
            "paired_control_library_id": None,
            "has_paired_input": False,
            "paired_control_external_id": None,
            "species": "human",
            "organism": "Homo sapiens",
            "taxonomy_id": 9606,
            "cell_type": "K562",
            "tissue": None,
            "disease": None,
            "genetic_perturbation": None,
            "treatment": "mock",
            "strain": None,
            "replicate": "2",
            "library_layout": "SINGLE",
            "platform": "ILLUMINA",
            "is_active": 1,
            "ingested_at": "2026-12-01T00:00:00Z",
            "total_reads": 500_000,
            "kept_reads": 500_000,
            "effective_reads": 500_000,
            "adapter_trimmed_reads": 0,
            "too_short_reads": 0,
            "filtered_reads": 0,
            "unique_kmers": 50,
            "singleton_kmers": 5,
            "median_insert_len": 30,
            "extra_meta_json": "{}",
        },
    ]
    locus_meta = [
        {"locus_id": "prom1", "chrom": "chr1", "start": 100, "end": 300, "strand": "+", "seq_len": 200},
        {"locus_id": "prom2", "chrom": "chr1", "start": 500, "end": 700, "strand": ".", "seq_len": 200},
    ]
    # n_scan = 3: [SIG_1 (0), SIG_2 (1), CTRL_1 (2)]
    raw = {
        "plus_rows": np.array([0, 2], dtype="<u4").tobytes(),
        "plus_cols": np.array([0, 0], dtype="<u4").tobytes(),
        "plus_vals": np.array([20, 4], dtype="<u4").tobytes(),
        "minus_rows": np.array([0], dtype="<u4").tobytes(),
        "minus_cols": np.array([1], dtype="<u4").tobytes(),
        "minus_vals": np.array([10], dtype="<u4").tobytes(),
        "total_rows": np.array([0, 0, 2], dtype="<u4").tobytes(),
        "total_cols": np.array([0, 1, 0], dtype="<u4").tobytes(),
        "total_vals": np.array([20, 10, 4], dtype="<u4").tobytes(),
        "locus_len": np.array([200, 200], dtype="<u4").tobytes(),
        "n_kmers_total": np.array([180, 360], dtype="<u4").tobytes(),
        "n_kmers_masked": np.array([10, 20], dtype="<u4").tobytes(),
        "n_kmers_hit_any": np.array([2, 1], dtype="<u4").tobytes(),
    }
    ctrl_scan_indices = [2, None]
    ctrl_effective_reads = np.array([2_000_000, 0], dtype=np.int64)
    return obs_records, locus_meta, 3, ctrl_scan_indices, ctrl_effective_reads, raw


def test_wire_nasca_bin_and_json_roundtrip() -> None:
    obs_records, locus_meta, n_scan, ctrl_idx, ctrl_eff, raw = _sample_obs_and_raw()
    expected = build_query_result(
        k=20,
        pseudocount=0.5,
        obs_records=obs_records,
        locus_meta=locus_meta,
        n_scan=n_scan,
        ctrl_scan_indices=ctrl_idx,
        ctrl_effective_reads=ctrl_eff,
        raw=raw,
    )

    blob = encode_query_result_bin(
        k=20,
        obs_records=obs_records,
        locus_meta=locus_meta,
        n_scan=n_scan,
        ctrl_scan_indices=ctrl_idx,
        ctrl_effective_reads=ctrl_eff,
        raw=raw,
    )
    decoded = decode_query_result_bin(blob, pseudocount=0.5)
    assert decoded.shape == expected.shape == (2, 2)
    assert decoded.has_paired_input is True
    assert np.allclose(decoded.total_cpm.toarray(), expected.total_cpm.toarray())
    assert np.allclose(decoded.net_cpm.toarray(), expected.net_cpm.toarray())
    assert np.allclose(
        decoded.log2fc_over_input.toarray(), expected.log2fc_over_input.toarray()
    )
    assert decoded.to_polars().equals(expected.to_polars())
    assert decoded.aggregate_by(["cell_type"], metric="cpm", agg="mean").equals(
        expected.aggregate_by(["cell_type"], metric="cpm", agg="mean")
    )

    # Corrupted payload fails cleanly.
    with pytest.raises(ValueError):
        decode_query_result_bin(b"not-valid-zstd", pseudocount=0.5)

    # Normalized JSON payload contract.
    js = encode_query_result_json(expected)
    assert js["k"] == 20
    assert js["has_paired_input"] is True
    assert len(js["obs"]) == 2
    assert len(js["var"]) == 2
    assert len(js["entries"]) == 2
    first = js["entries"][0]
    assert first["obs_idx"] == 0
    assert first["locus_idx"] == 0
    assert first["total_count"] == 20
    assert first["input_total_count"] == 4
    assert first["net_cpm"] == pytest.approx(18.0)


def test_prepared_loci_wire_payload_and_local_bed_extraction(tmp_path: Path) -> None:
    fa = tmp_path / "mini.fa"
    seq = "ACGTTCGAGCATCGATCGTAGCTAGCTAGCATCGATCGATCGATCGATCGATCGATCGAT"
    fa.write_text(f">chr1\n{seq}\n", encoding="ascii")
    bed = tmp_path / "peaks.bed.gz"
    with gzip.open(bed, "wt", encoding="ascii") as fh:
        fh.write("chr1\t10\t40\tp1\t0\t+\n")
        fh.write("chr1\t15\t45\tp1\t0\t-\n")

    intervals = parse_bed_file(bed)
    assert len(intervals) == 2
    assert intervals[0]["name"] == "p1"
    assert intervals[1]["name"] == "p1_1"

    fa_records = parse_fasta_file(fa)
    assert fa_records == [("chr1", seq)]

    columnar, meta = extract_bed_columnar_local(bed, fa, k=20, stranded=True)
    assert len(meta) == 2
    assert meta[0]["locus_id"] == "p1"
    assert meta[1]["locus_id"] == "p1_1"

    encoded = encode_prepared_loci_payload(columnar, meta, mask_softmasked=True)
    decoded_bufs, decoded_meta, decoded_softmask = decode_prepared_loci_payload(encoded)
    assert decoded_softmask is True
    assert decoded_meta == meta
    assert decoded_bufs["sequences"] == columnar["sequences"]
    assert decoded_bufs["strand_flags"] == columnar["strand_flags"]


def test_remote_nasca_db_sync_async_and_errors() -> None:
    obs_records, locus_meta, n_scan, ctrl_idx, ctrl_eff, raw = _sample_obs_and_raw()
    bin_blob = encode_query_result_bin(
        k=20,
        obs_records=obs_records,
        locus_meta=locus_meta,
        n_scan=n_scan,
        ctrl_scan_indices=ctrl_idx,
        ctrl_effective_reads=ctrl_eff,
        raw=raw,
    )
    prof_df = pl.DataFrame(
        {
            "locus_id": ["prom1"],
            "pos": pl.Series([5], dtype=pl.UInt32),
            "library_id": pl.Series([1], dtype=pl.Int64),
            "external_id": ["SIG_1"],
            "plus_count": pl.Series([12], dtype=pl.UInt32),
            "minus_count": pl.Series([0], dtype=pl.UInt32),
            "locus_multiplicity_plus": pl.Series([1], dtype=pl.UInt16),
            "locus_multiplicity_minus": pl.Series([1], dtype=pl.UInt16),
            "is_masked_plus": [False],
            "is_masked_minus": [False],
        }
    )
    prof_buf = io.BytesIO()
    prof_df.write_parquet(prof_buf)
    prof_bytes = prof_buf.getvalue()

    poll_count = {"n": 0}
    seen_auth: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("authorization"))
        path = request.url.path
        if path == "/v1/health":
            return httpx.Response(200, json={"status": "ok", "db_k": 20})
        if path == "/v1/info":
            return httpx.Response(200, json={"k": 20, "n_libraries": 2, "genomes": [{"id": "hg38", "has_mappability": True}]})
        if path == "/v1/catalog/facets":
            return httpx.Response(200, json={"species": [{"value": "human", "count": 2}]})
        if path == "/v1/query":
            body = json.loads(request.content.decode("utf-8"))
            assert body["format"] == "nasca-bin"
            if body.get("sequences") == [["oversized", "A" * 30]]:
                return httpx.Response(413, json={"detail": "exceeds max_loci=10000"})
            if body.get("sequences") == [["rate_limited", "A" * 30]]:
                return httpx.Response(429, headers={"Retry-After": "12"}, json={"detail": "rate limit"})
            if body.get("sequences") == [["unauth", "A" * 30]]:
                return httpx.Response(401, json={"detail": "API key required"})
            if body.get("sequences") == [["async_case", "ACGTTCGAGCATCGATCGTAGCTAGCTA"]]:
                return httpx.Response(
                    202,
                    json={
                        "job_id": "job_123",
                        "status": "queued",
                        "status_url": "/v1/jobs/job_123",
                        "result_url": "/v1/jobs/job_123/result",
                    },
                )
            return httpx.Response(
                200,
                headers={"Content-Type": NASCA_BIN_CONTENT_TYPE},
                content=bin_blob,
            )
        if path == "/v1/jobs/job_123":
            poll_count["n"] += 1
            status = "running" if poll_count["n"] == 1 else "completed"
            return httpx.Response(200, json={"job_id": "job_123", "status": status})
        if path == "/v1/jobs/job_123/result":
            return httpx.Response(
                200,
                headers={"Content-Type": NASCA_BIN_CONTENT_TYPE},
                content=bin_blob,
            )
        if path == "/v1/profile":
            body = json.loads(request.content.decode("utf-8"))
            assert body["format"] == "parquet"
            return httpx.Response(
                200,
                headers={"Content-Type": PARQUET_CONTENT_TYPE},
                content=prof_bytes,
            )
        return httpx.Response(404, json={"detail": f"not found: {path}"})

    http_client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://nasca.test")
    with RemoteNascaDB("https://nasca.test", api_key="nsc_secret", http_client=http_client, poll_interval=0.01) as db:
        assert db.health()["status"] == "ok"
        assert db.info()["k"] == 20
        assert db.facets()["species"][0]["value"] == "human"

        # Sync query
        res = db.query(sequences=[("prom1", "ACGTTCGAGCATCGATCGTAGCTAGCTA")])
        assert isinstance(res, QueryResult)
        assert res.shape == (2, 2)

        # Async query (202 -> poll -> result)
        res_async = db.query(sequences=[("async_case", "ACGTTCGAGCATCGATCGTAGCTAGCTA")])
        assert poll_count["n"] == 2
        assert res_async.shape == (2, 2)

        # Profile query
        prof = db.profile(sequences=[("prom1", "ACGTTCGAGCATCGATCGTAGCTAGCTA")])
        assert isinstance(prof, ProfileResult)
        assert prof.to_polars().height == 1

        # Typed errors
        with pytest.raises(NascaPayloadTooLargeError):
            db.query(sequences=[("oversized", "A" * 30)])
        with pytest.raises(NascaRateLimitError) as rl_exc:
            db.query(sequences=[("rate_limited", "A" * 30)])
        assert rl_exc.value.retry_after == 12.0
        with pytest.raises(NascaAuthError):
            db.query(sequences=[("unauth", "A" * 30)])
        with pytest.raises(NascaValidationError):
            db.query()  # neither sequences, fasta, nor bed

    assert all(h == "Bearer nsc_secret" for h in seen_auth)


def test_nasca_client_works_without_rust_core_and_gives_clear_local_nmap_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    fa = tmp_path / "mini.fa"
    fa.write_text(">chr1\nACGTTCGAGCATCGATCGTAGCTAGCTAGCATCGAT\n", encoding="ascii")
    bed = tmp_path / "p.bed"
    bed.write_text("chr1\t0\t25\tp1\n", encoding="ascii")
    fake_nmap = tmp_path / "fake.nmap"
    fake_nmap.write_bytes(b"NMAP0001")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/info":
            return httpx.Response(200, json={"k": 20})
        return httpx.Response(404)

    monkeypatch.setitem(sys.modules, "nasca", None)
    monkeypatch.setitem(sys.modules, "nasca.fasta", None)
    monkeypatch.setitem(sys.modules, "nasca._core", None)

    http_client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://nasca.test")
    with RemoteNascaDB("https://nasca.test", http_client=http_client) as db:
        with pytest.raises(NascaValidationError, match="full `nasca` package"):
            db.query(bed=bed, fasta=fa, mappability=fake_nmap)


def test_remote_nasca_db_refuses_off_origin_job_redirect_urls() -> None:
    from nasca_client.exceptions import NascaRemoteError

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/v1/query":
            return httpx.Response(
                202,
                json={
                    "job_id": "abc123",
                    "status_url": "https://evil.example/steal-token",
                    "result_url": "https://evil.example/result",
                },
            )
        return httpx.Response(500)

    http_client = httpx.Client(transport=httpx.MockTransport(handler), base_url="https://nasca.test")
    with RemoteNascaDB("https://nasca.test", api_key="nsc_topsecret", http_client=http_client) as db:
        with pytest.raises(NascaRemoteError, match="off-origin"):
            db.query(sequences=[("p1", "ACGTTCGAGCATCGATCGTAGCTAGCTA")])
    assert seen_urls == ["https://nasca.test/v1/query"]


