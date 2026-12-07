"""Compact `nasca-bin` (NSCBIN01 zstd), normalized JSON, and `prepared_loci` wire codecs."""

from __future__ import annotations

import base64
import json
import struct
from typing import Any

import numpy as np
import pyarrow as pa

from nasca_client.results import (
    QueryResult,
    _csr_flat_keys,
    _extract_csr_at_sorted_keys,
    build_query_result,
)

NASCA_BIN_MAGIC = b"NSCBIN01"
NASCA_ZST_MAGIC = b"NSCZST01"
NASCA_BIN_CONTENT_TYPE = "application/vnd.nasca.result+zstd"
PARQUET_CONTENT_TYPE = "application/vnd.apache.parquet"

DEFAULT_MAX_UNCOMPRESSED_BYTES = 512 * 1024 * 1024  # 512 MiB zip-bomb safety cap

_RAW_AGG_BUFFER_KEYS: tuple[str, ...] = (
    "plus_rows",
    "plus_cols",
    "plus_vals",
    "minus_rows",
    "minus_cols",
    "minus_vals",
    "total_rows",
    "total_cols",
    "total_vals",
    "locus_len",
    "n_kmers_total",
    "n_kmers_masked",
    "n_kmers_hit_any",
)

_PREPARED_LOCI_KEYS: tuple[str, ...] = (
    "sequences",
    "seq_offsets",
    "plus_starts",
    "plus_ends",
    "minus_starts",
    "minus_ends",
    "strand_flags",
    "plus_masks",
    "plus_mask_offsets",
    "minus_masks",
    "minus_mask_offsets",
)


def compress_zstd_framed(raw: bytes, *, magic: bytes = NASCA_ZST_MAGIC) -> bytes:
    """Wrap raw bytes in `[8B magic][8B LE uncompressed_len][zstd frame]`."""
    if len(magic) != 8:
        raise ValueError("magic must be exactly 8 bytes")
    compressed = pa.compress(raw, codec="zstd", asbytes=True)
    return magic + struct.pack("<Q", len(raw)) + compressed


def decompress_zstd_framed(
    payload: bytes,
    *,
    expected_magic: bytes = NASCA_ZST_MAGIC,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    expected_uncompressed_bytes: int | None = None,
) -> bytes:
    """Validate framed zstd header and stream-decompress with strict cap (no blind upfront allocation)."""
    if len(payload) < 16 or payload[:8] != expected_magic:
        raise ValueError(f"Invalid framed zstd payload header (expected {expected_magic!r})")
    (uncompressed_len,) = struct.unpack("<Q", payload[8:16])
    if uncompressed_len > max_uncompressed_bytes:
        raise ValueError(
            f"Compressed payload declares {uncompressed_len} bytes, "
            f"exceeding safety limit {max_uncompressed_bytes}"
        )
    if expected_uncompressed_bytes is not None and uncompressed_len != expected_uncompressed_bytes:
        raise ValueError(
            f"Compressed payload header length ({uncompressed_len}) does not match "
            f"expected buffer sum ({expected_uncompressed_bytes})"
        )
    if uncompressed_len == 0:
        if len(payload) == 16:
            return b""
        # Verify empty zstd frame decodes to 0 bytes.
    chunks: list[bytes] = []
    total = 0
    chunk_size = 64 * 1024
    try:
        with pa.CompressedInputStream(pa.BufferReader(payload[16:]), "zstd") as stream:
            while True:
                to_read = min(chunk_size, max_uncompressed_bytes - total + 1)
                part = stream.read(to_read)
                if not part:
                    break
                total += len(part)
                if total > max_uncompressed_bytes:
                    raise ValueError(
                        f"Decompressed payload exceeds safety limit {max_uncompressed_bytes}"
                    )
                chunks.append(part)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Failed to decompress zstd payload: {exc}") from exc
    if total != uncompressed_len:
        raise ValueError(
            f"Decompressed length mismatch: expected {uncompressed_len}, got {total}"
        )
    return b"".join(chunks)


def encode_query_result_bin(
    *,
    k: int,
    obs_records: list[dict[str, Any]],
    locus_meta: list[dict[str, Any]],
    n_scan: int,
    ctrl_scan_indices: list[int | None],
    ctrl_effective_reads: np.ndarray | list[int],
    raw: dict[str, bytes],
) -> bytes:
    """Encode raw aggregate COO buffers + metadata into a single `NSCBIN01` zstd payload."""
    buffers: list[bytes] = []
    lengths: dict[str, int] = {}
    for key in _RAW_AGG_BUFFER_KEYS:
        buf = bytes(raw[key])
        buffers.append(buf)
        lengths[key] = len(buf)

    header = {
        "schema_version": 1,
        "k": int(k),
        "n_scan": int(n_scan),
        "obs_records": obs_records,
        "locus_meta": locus_meta,
        "ctrl_scan_indices": [int(i) if i is not None else None for i in ctrl_scan_indices],
        "ctrl_effective_reads": [int(v) for v in ctrl_effective_reads],
        "buffer_lengths": lengths,
    }
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    inner = struct.pack("<I", len(header_bytes)) + header_bytes + b"".join(buffers)
    return compress_zstd_framed(inner, magic=NASCA_BIN_MAGIC)


def decode_query_result_bin(
    payload: bytes,
    *,
    pseudocount: float = 0.5,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
) -> QueryResult:
    """Decode a `NSCBIN01` zstd payload and reconstruct the full `QueryResult` locally."""
    inner = decompress_zstd_framed(
        payload,
        expected_magic=NASCA_BIN_MAGIC,
        max_uncompressed_bytes=max_uncompressed_bytes,
    )
    if len(inner) < 4:
        raise ValueError("Truncated NSCBIN01 payload: missing header length")
    (header_len,) = struct.unpack("<I", inner[:4])
    if 4 + header_len > len(inner):
        raise ValueError("Truncated NSCBIN01 payload: header exceeds payload length")
    try:
        header = json.loads(inner[4 : 4 + header_len].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Malformed NSCBIN01 JSON header: {exc}") from exc

    if header.get("schema_version") != 1:
        raise ValueError(f"Unsupported NSCBIN01 schema_version={header.get('schema_version')!r}")

    lengths = header.get("buffer_lengths")
    if not isinstance(lengths, dict):
        raise ValueError("Missing buffer_lengths in NSCBIN01 header")

    pos = 4 + header_len
    raw: dict[str, bytes] = {}
    for key in _RAW_AGG_BUFFER_KEYS:
        if key not in lengths:
            raise ValueError(f"Missing buffer length for {key!r} in NSCBIN01 header")
        blen = int(lengths[key])
        if blen < 0 or pos + blen > len(inner):
            raise ValueError(f"Truncated NSCBIN01 buffer for {key!r}")
        raw[key] = inner[pos : pos + blen]
        pos += blen
    if pos != len(inner):
        raise ValueError(f"Unexpected trailing bytes ({len(inner) - pos}) in NSCBIN01 payload")

    return build_query_result(
        k=int(header["k"]),
        pseudocount=pseudocount,
        obs_records=list(header["obs_records"]),
        locus_meta=list(header["locus_meta"]),
        n_scan=int(header["n_scan"]),
        ctrl_scan_indices=list(header["ctrl_scan_indices"]),
        ctrl_effective_reads=np.array(header["ctrl_effective_reads"], dtype=np.int64),
        raw=raw,
    )


def encode_query_result_json(res: QueryResult) -> dict[str, Any]:
    """Serialize `QueryResult` into the compact lossless normalized JSON contract."""
    n_obs, n_loci = res.shape
    obs_list = res.obs.to_dicts()
    var_list = res.var.to_dicts()
    entries: list[dict[str, Any]] = []

    if n_obs > 0 and n_loci > 0:
        if res.has_paired_input and res.input_counts is not None:
            keys = np.union1d(
                _csr_flat_keys(res.total_counts, n_loci, nonzero_only=True),
                _csr_flat_keys(res.input_counts, n_loci, nonzero_only=True),
            )
        else:
            keys = _csr_flat_keys(res.total_counts, n_loci, nonzero_only=True)

        if len(keys) > 0:
            rows = (keys // np.int64(n_loci)).astype(np.int32)
            cols = (keys % np.int64(n_loci)).astype(np.int32)
            p_cnt = _extract_csr_at_sorted_keys(res.plus_counts, keys, n_loci)
            m_cnt = _extract_csr_at_sorted_keys(res.minus_counts, keys, n_loci)
            t_cnt = _extract_csr_at_sorted_keys(res.total_counts, keys, n_loci)
            p_cpm = _extract_csr_at_sorted_keys(res.plus_cpm, keys, n_loci)
            m_cpm = _extract_csr_at_sorted_keys(res.minus_cpm, keys, n_loci)
            t_cpm = _extract_csr_at_sorted_keys(res.total_cpm, keys, n_loci)

            if res.has_paired_input:
                assert res.input_plus_counts is not None
                assert res.input_minus_counts is not None
                assert res.input_counts is not None
                assert res.input_plus_cpm is not None
                assert res.input_minus_cpm is not None
                assert res.input_cpm is not None
                assert res.net_cpm is not None
                assert res.plus_net_cpm is not None
                assert res.minus_net_cpm is not None
                assert res.log2fc_over_input is not None
                assert res.plus_log2fc_over_input is not None
                assert res.minus_log2fc_over_input is not None

                paired_obs = res.obs["has_paired_input"].to_numpy()
                ip_cnt = _extract_csr_at_sorted_keys(res.input_plus_counts, keys, n_loci)
                im_cnt = _extract_csr_at_sorted_keys(res.input_minus_counts, keys, n_loci)
                it_cnt = _extract_csr_at_sorted_keys(res.input_counts, keys, n_loci)
                ip_cpm = _extract_csr_at_sorted_keys(res.input_plus_cpm, keys, n_loci)
                im_cpm = _extract_csr_at_sorted_keys(res.input_minus_cpm, keys, n_loci)
                it_cpm = _extract_csr_at_sorted_keys(res.input_cpm, keys, n_loci)
                net = _extract_csr_at_sorted_keys(res.net_cpm, keys, n_loci)
                p_net = _extract_csr_at_sorted_keys(res.plus_net_cpm, keys, n_loci)
                m_net = _extract_csr_at_sorted_keys(res.minus_net_cpm, keys, n_loci)
                lfc = _extract_csr_at_sorted_keys(res.log2fc_over_input, keys, n_loci)
                p_lfc = _extract_csr_at_sorted_keys(res.plus_log2fc_over_input, keys, n_loci)
                m_lfc = _extract_csr_at_sorted_keys(res.minus_log2fc_over_input, keys, n_loci)

                for i in range(len(keys)):
                    r = int(rows[i])
                    is_paired = bool(paired_obs[r])
                    entries.append(
                        {
                            "obs_idx": r,
                            "locus_idx": int(cols[i]),
                            "plus_count": int(p_cnt[i]),
                            "minus_count": int(m_cnt[i]),
                            "total_count": int(t_cnt[i]),
                            "plus_cpm": float(p_cpm[i]),
                            "minus_cpm": float(m_cpm[i]),
                            "total_cpm": float(t_cpm[i]),
                            "input_plus_count": int(ip_cnt[i]) if is_paired else None,
                            "input_minus_count": int(im_cnt[i]) if is_paired else None,
                            "input_total_count": int(it_cnt[i]) if is_paired else None,
                            "input_plus_cpm": float(ip_cpm[i]) if is_paired else None,
                            "input_minus_cpm": float(im_cpm[i]) if is_paired else None,
                            "input_total_cpm": float(it_cpm[i]) if is_paired else None,
                            "net_cpm": float(net[i]) if is_paired else None,
                            "plus_net_cpm": float(p_net[i]) if is_paired else None,
                            "minus_net_cpm": float(m_net[i]) if is_paired else None,
                            "log2fc_over_input": float(lfc[i]) if is_paired else None,
                            "plus_log2fc_over_input": float(p_lfc[i]) if is_paired else None,
                            "minus_log2fc_over_input": float(m_lfc[i]) if is_paired else None,
                        }
                    )
            else:
                for i in range(len(keys)):
                    entries.append(
                        {
                            "obs_idx": int(rows[i]),
                            "locus_idx": int(cols[i]),
                            "plus_count": int(p_cnt[i]),
                            "minus_count": int(m_cnt[i]),
                            "total_count": int(t_cnt[i]),
                            "plus_cpm": float(p_cpm[i]),
                            "minus_cpm": float(m_cpm[i]),
                            "total_cpm": float(t_cpm[i]),
                        }
                    )

    return {
        "k": int(res.k),
        "pseudocount": float(res.pseudocount),
        "has_paired_input": bool(res.has_paired_input),
        "obs": obs_list,
        "var": var_list,
        "entries": entries,
    }


def encode_prepared_loci_payload(
    columnar: dict[str, bytes | None],
    locus_meta: list[dict[str, Any]],
    *,
    mask_softmasked: bool = False,
) -> dict[str, Any]:
    """Pack columnar `QueryLocus` byte buffers + metadata into a zstd+base64 JSON dict."""
    lengths: dict[str, int | None] = {}
    chunks: list[bytes] = []
    for key in _PREPARED_LOCI_KEYS:
        val = columnar.get(key)
        if val is None:
            lengths[key] = None
        else:
            b = bytes(val)
            lengths[key] = len(b)
            chunks.append(b)
    framed = compress_zstd_framed(b"".join(chunks), magic=NASCA_ZST_MAGIC)
    return {
        "encoding": "zstd+base64",
        "mask_softmasked": bool(mask_softmasked),
        "buffer_lengths": lengths,
        "data_b64": base64.b64encode(framed).decode("ascii"),
        "locus_meta": locus_meta,
    }


def _strict_nonneg_int(val: Any, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0:
        raise ValueError(f"buffer_lengths[{label!r}] must be a non-negative integer")
    return val


def decode_prepared_loci_payload(
    payload: dict[str, Any],
    *,
    max_uncompressed_bytes: int = 128 * 1024 * 1024,
    max_loci: int | None = None,
    max_total_bp: int | None = None,
    k: int = 32,
) -> tuple[dict[str, bytes | None], list[dict[str, Any]], bool]:
    """Decode a zstd+base64 `prepared_loci` JSON payload with strict pre-decompression bounds checks."""
    if payload.get("encoding") != "zstd+base64":
        raise ValueError(f"Unsupported prepared_loci encoding: {payload.get('encoding')!r}")
    lengths = payload.get("buffer_lengths")
    if not isinstance(lengths, dict):
        raise ValueError("Missing buffer_lengths in prepared_loci payload")
    raw_b64 = payload.get("data_b64")
    if not isinstance(raw_b64, str):
        raise ValueError("Missing data_b64 in prepared_loci payload")
    locus_meta = list(payload.get("locus_meta") or [])
    n_loci = len(locus_meta)
    if max_loci is not None and n_loci > max_loci:
        raise ValueError(f"prepared_loci count ({n_loci}) exceeds max_loci ({max_loci})")

    # Validate exact structural buffer lengths BEFORE base64 decoding or zstd decompression.
    req_exact: dict[str, int] = {
        "seq_offsets": (n_loci + 1) * 8,
        "plus_starts": n_loci * 4,
        "plus_ends": n_loci * 4,
        "minus_starts": n_loci * 4,
        "minus_ends": n_loci * 4,
        "strand_flags": n_loci,
    }
    parsed_lengths: dict[str, int | None] = {}
    for key in _PREPARED_LOCI_KEYS:
        raw_len = lengths.get(key)
        if key in req_exact:
            if raw_len is None:
                raise ValueError(f"Missing required buffer_lengths[{key!r}]")
            val = _strict_nonneg_int(raw_len, key)
            if val != req_exact[key]:
                raise ValueError(
                    f"prepared_loci buffer_lengths[{key!r}]={val} does not match expected "
                    f"{req_exact[key]} for n_loci={n_loci}"
                )
            parsed_lengths[key] = val
        elif key == "sequences":
            if raw_len is None:
                raise ValueError("Missing required buffer_lengths['sequences']")
            val = _strict_nonneg_int(raw_len, key)
            if max_total_bp is not None:
                max_flanked_bp = max_total_bp + 2 * max(0, k - 1) * n_loci
                if val > max_flanked_bp:
                    raise ValueError(
                        f"prepared_loci sequences length ({val}) exceeds limit ({max_flanked_bp})"
                    )
            parsed_lengths[key] = val
        else:
            parsed_lengths[key] = None if raw_len is None else _strict_nonneg_int(raw_len, key)

    for mask_key, off_key in (
        ("plus_masks", "plus_mask_offsets"),
        ("minus_masks", "minus_mask_offsets"),
    ):
        mlen = parsed_lengths[mask_key]
        olen = parsed_lengths[off_key]
        if (mlen is None) != (olen is None):
            raise ValueError(f"{mask_key} and {off_key} must both be set or both be null")
        if olen is not None and olen != (n_loci + 1) * 8:
            raise ValueError(
                f"prepared_loci buffer_lengths[{off_key!r}]={olen} != {(n_loci + 1) * 8}"
            )
        if mlen is not None and max_total_bp is not None and mlen > max_total_bp + 2 * max(0, k - 1) * n_loci:
            raise ValueError(f"prepared_loci {mask_key} length ({mlen}) exceeds sequence budget")

    expected_total = sum(v for v in parsed_lengths.values() if v is not None)
    effective_cap = min(max_uncompressed_bytes, expected_total)
    if expected_total > max_uncompressed_bytes:
        raise ValueError(
            f"prepared_loci uncompressed size ({expected_total}) exceeds cap ({max_uncompressed_bytes})"
        )

    try:
        framed = base64.b64decode(raw_b64.encode("ascii"), validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 in prepared_loci payload: {exc}") from exc

    blob = decompress_zstd_framed(
        framed,
        expected_magic=NASCA_ZST_MAGIC,
        max_uncompressed_bytes=effective_cap,
        expected_uncompressed_bytes=expected_total,
    )
    pos = 0
    bufs: dict[str, bytes | None] = {}
    for key in _PREPARED_LOCI_KEYS:
        blen = parsed_lengths[key]
        if blen is None:
            bufs[key] = None
        else:
            bufs[key] = blob[pos : pos + blen]
            pos += blen

    mask_softmasked = bool(payload.get("mask_softmasked", False))
    return bufs, locus_meta, mask_softmasked
