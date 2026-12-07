"""Shared pure-Python `QueryResult` and `ProfileResult` models, normalization, and exports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pyarrow as pa
import scipy.sparse as sp

if TYPE_CHECKING:
    import anndata as ad
    import pandas as pd


_OBS_COLUMNS_AND_TYPES: list[tuple[str, pl.DataType]] = [
    ("library_id", pl.Int64),
    ("external_id", pl.String),
    ("study_id", pl.Int64),
    ("study_accession", pl.String),
    ("study_gse", pl.String),
    ("study_title", pl.String),
    ("sample_title", pl.String),
    ("assay_type", pl.String),
    ("flavor", pl.String),
    ("adapter_seq", pl.String),
    ("umi_len", pl.Int64),
    ("paired_control_library_id", pl.Int64),
    ("has_paired_input", pl.Boolean),
    ("paired_control_external_id", pl.String),
    ("species", pl.String),
    ("organism", pl.String),
    ("taxonomy_id", pl.Int64),
    ("cell_type", pl.String),
    ("tissue", pl.String),
    ("disease", pl.String),
    ("genetic_perturbation", pl.String),
    ("treatment", pl.String),
    ("strain", pl.String),
    ("replicate", pl.String),
    ("library_layout", pl.String),
    ("platform", pl.String),
    ("is_active", pl.Int64),
    ("ingested_at", pl.String),
    ("total_reads", pl.Int64),
    ("kept_reads", pl.Int64),
    ("effective_reads", pl.Int64),
    ("adapter_trimmed_reads", pl.Int64),
    ("too_short_reads", pl.Int64),
    ("filtered_reads", pl.Int64),
    ("unique_kmers", pl.Int64),
    ("singleton_kmers", pl.Int64),
    ("median_insert_len", pl.Int64),
    ("extra_meta_json", pl.String),
]

_TIDY_OBS_META_COLS: list[tuple[str, pl.DataType]] = [
    ("study_accession", pl.String),
    ("assay_type", pl.String),
    ("species", pl.String),
    ("cell_type", pl.String),
    ("tissue", pl.String),
    ("disease", pl.String),
    ("genetic_perturbation", pl.String),
    ("treatment", pl.String),
    ("strain", pl.String),
    ("replicate", pl.String),
    ("has_paired_input", pl.Boolean),
    ("paired_control_external_id", pl.String),
]

_SUPPORTED_AGGS = frozenset({"mean", "median", "sum", "max"})

_METRIC_ALIASES: dict[str, tuple[str, bool]] = {
    "cpm": ("total_cpm", False),
    "total_cpm": ("total_cpm", False),
    "counts": ("total_counts", False),
    "total_counts": ("total_counts", False),
    "total_count": ("total_counts", False),
    "plus_cpm": ("plus_cpm", False),
    "minus_cpm": ("minus_cpm", False),
    "plus_counts": ("plus_counts", False),
    "plus_count": ("plus_counts", False),
    "minus_counts": ("minus_counts", False),
    "minus_count": ("minus_counts", False),
    "input_cpm": ("input_cpm", True),
    "input_total_cpm": ("input_cpm", True),
    "input_plus_cpm": ("input_plus_cpm", True),
    "input_minus_cpm": ("input_minus_cpm", True),
    "input_counts": ("input_counts", True),
    "input_total_count": ("input_counts", True),
    "input_plus_counts": ("input_plus_counts", True),
    "input_plus_count": ("input_plus_counts", True),
    "input_minus_counts": ("input_minus_counts", True),
    "input_minus_count": ("input_minus_counts", True),
    "net_cpm": ("net_cpm", True),
    "plus_net_cpm": ("plus_net_cpm", True),
    "minus_net_cpm": ("minus_net_cpm", True),
    "log2fc_over_input": ("log2fc_over_input", True),
    "plus_log2fc_over_input": ("plus_log2fc_over_input", True),
    "minus_log2fc_over_input": ("minus_log2fc_over_input", True),
}


def _import_pandas():
    try:
        import pandas as pd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "pandas is required for .to_pandas() / .to_anndata(); "
            "install with `pip install 'nasca-client[anndata]'`"
        ) from exc
    return pd


def _import_anndata():
    try:
        import anndata as ad  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "anndata is required for .to_anndata() and .h5ad export; "
            "install with `pip install 'nasca-client[anndata]'`"
        ) from exc
    return ad


def _triplets_to_csr(
    rows_bytes: bytes,
    cols_bytes: bytes,
    vals_bytes: bytes,
    shape: tuple[int, int],
) -> sp.csr_matrix:
    n_rows, n_cols = shape
    if not rows_bytes or n_rows == 0 or n_cols == 0:
        return sp.csr_matrix(shape, dtype=np.uint32)
    rows = np.frombuffer(rows_bytes, dtype="<u4").astype(np.int32, copy=False)
    cols = np.frombuffer(cols_bytes, dtype="<u4").astype(np.int32, copy=False)
    vals = np.frombuffer(vals_bytes, dtype="<u4").copy()
    mat = sp.csr_matrix((vals, (rows, cols)), shape=shape, dtype=np.uint32)
    mat.eliminate_zeros()
    mat.sort_indices()
    return mat


def _scale_csr_cpm(counts_csr: sp.csr_matrix, effective_reads: np.ndarray) -> sp.csr_matrix:
    n_obs, n_loci = counts_csr.shape
    if counts_csr.nnz == 0 or n_obs == 0 or n_loci == 0:
        return sp.csr_matrix((n_obs, n_loci), dtype=np.float32)
    row_nnz = np.diff(counts_csr.indptr)
    row_ids = np.repeat(np.arange(n_obs, dtype=np.int32), row_nnz)
    denom = effective_reads[row_ids].astype(np.float64)
    data = counts_csr.data.astype(np.float64)
    scaled = np.zeros(len(data), dtype=np.float64)
    positive = denom > 0.0
    scaled[positive] = (data[positive] / denom[positive]) * 1_000_000.0
    out = sp.csr_matrix(
        (scaled.astype(np.float32), counts_csr.indices.copy(), counts_csr.indptr.copy()),
        shape=(n_obs, n_loci),
        dtype=np.float32,
    )
    out.eliminate_zeros()
    return out


def _gather_paired_rows(
    full_csr: sp.csr_matrix,
    ctrl_scan_indices: list[int | None],
    n_loci: int,
) -> sp.csr_matrix:
    n_obs = len(ctrl_scan_indices)
    if n_obs == 0 or n_loci == 0 or full_csr.nnz == 0:
        return sp.csr_matrix((n_obs, n_loci), dtype=full_csr.dtype)
    indptr = np.zeros(n_obs + 1, dtype=np.int64)
    idx_chunks: list[np.ndarray] = []
    data_chunks: list[np.ndarray] = []
    full_indptr = full_csr.indptr
    for i, scan_idx in enumerate(ctrl_scan_indices):
        if scan_idx is not None:
            start, end = int(full_indptr[scan_idx]), int(full_indptr[scan_idx + 1])
            if end > start:
                idx_chunks.append(full_csr.indices[start:end])
                data_chunks.append(full_csr.data[start:end])
                indptr[i + 1] = indptr[i] + (end - start)
                continue
        indptr[i + 1] = indptr[i]
    if not idx_chunks:
        return sp.csr_matrix((n_obs, n_loci), dtype=full_csr.dtype)
    indices = np.concatenate(idx_chunks)
    data = np.concatenate(data_chunks)
    if indptr[-1] <= np.iinfo(np.int32).max:
        indptr = indptr.astype(np.int32)
    out = sp.csr_matrix((data, indices, indptr), shape=(n_obs, n_loci), dtype=full_csr.dtype)
    out.sort_indices()
    return out


def _csr_flat_keys(
    mat: sp.csr_matrix,
    n_cols: int,
    nonzero_only: bool = False,
) -> np.ndarray:
    """Return strictly sorted `int64` flattened `row * n_cols + col` keys for stored CSR entries."""
    if mat.nnz == 0:
        return np.empty(0, dtype=np.int64)
    if not mat.has_canonical_format:
        mat.sum_duplicates()
    if not mat.has_sorted_indices:
        mat.sort_indices()
    mat_rows = np.repeat(np.arange(mat.shape[0], dtype=np.int64), np.diff(mat.indptr))
    mat_cols = mat.indices.astype(np.int64, copy=False)
    if nonzero_only:
        nz = mat.data != 0
        if not np.all(nz):
            return mat_rows[nz] * np.int64(n_cols) + mat_cols[nz]
    return mat_rows * np.int64(n_cols) + mat_cols


def _extract_csr_at_sorted_keys(
    mat: sp.csr_matrix,
    target_keys: np.ndarray,
    n_cols: int,
) -> np.ndarray:
    """Vectorized CSR value extraction at strictly sorted flattened `row * n_cols + col` keys."""
    n_target = len(target_keys)
    out = np.zeros(n_target, dtype=mat.dtype)
    if mat.nnz == 0 or n_target == 0:
        return out
    mat_keys = _csr_flat_keys(mat, n_cols)
    if len(mat_keys) == n_target and np.array_equal(mat_keys, target_keys):
        return mat.data.copy()
    if len(mat_keys) <= n_target:
        idx = np.searchsorted(target_keys, mat_keys)
        valid = idx < n_target
        if np.any(valid):
            v_idx = idx[valid]
            eq = target_keys[v_idx] == mat_keys[valid]
            out[v_idx[eq]] = mat.data[valid][eq]
    else:
        idx = np.searchsorted(mat_keys, target_keys)
        valid = idx < len(mat_keys)
        if np.any(valid):
            v_idx = idx[valid]
            eq = mat_keys[v_idx] == target_keys[valid]
            out[np.flatnonzero(valid)[eq]] = mat.data[v_idx[eq]]
    return out


def _compute_paired_enrichment(
    sig_counts: sp.csr_matrix,
    sig_cpm: sp.csr_matrix,
    inp_counts: sp.csr_matrix,
    inp_cpm: sp.csr_matrix,
    paired_mask: np.ndarray,
    pseudocount: float,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    n_obs, n_loci = sig_counts.shape
    if n_obs == 0 or n_loci == 0 or not np.any(paired_mask):
        empty = sp.csr_matrix((n_obs, n_loci), dtype=np.float32)
        return empty, empty.copy()

    if sig_counts.nnz > 0:
        if not sig_counts.has_canonical_format:
            sig_counts.sum_duplicates()
        if not sig_counts.has_sorted_indices:
            sig_counts.sort_indices()
        sig_rows = np.repeat(np.arange(n_obs, dtype=np.int64), np.diff(sig_counts.indptr))
        sig_keep = paired_mask[sig_rows] & (sig_counts.data != 0)
        sig_keys = (
            sig_rows[sig_keep] * np.int64(n_loci)
            + sig_counts.indices[sig_keep].astype(np.int64, copy=False)
        )
    else:
        sig_keys = np.empty(0, dtype=np.int64)

    inp_keys = _csr_flat_keys(inp_counts, n_loci, nonzero_only=True)
    union_keys = np.union1d(sig_keys, inp_keys)
    if len(union_keys) == 0:
        empty = sp.csr_matrix((n_obs, n_loci), dtype=np.float32)
        return empty, empty.copy()

    rows_u = (union_keys // np.int64(n_loci)).astype(np.int32)
    cols_u = (union_keys % np.int64(n_loci)).astype(np.int32)
    row_counts = np.bincount(rows_u, minlength=n_obs)
    indptr_dtype = np.int32 if len(union_keys) <= np.iinfo(np.int32).max else np.int64
    indptr = np.zeros(n_obs + 1, dtype=indptr_dtype)
    np.cumsum(row_counts, out=indptr[1:])

    s_vals = _extract_csr_at_sorted_keys(sig_cpm, union_keys, n_loci).astype(np.float64, copy=False)
    i_vals = _extract_csr_at_sorted_keys(inp_cpm, union_keys, n_loci).astype(np.float64, copy=False)

    net_vals = np.maximum(0.0, s_vals - i_vals).astype(np.float32)
    log2fc_vals = np.log2((s_vals + pseudocount) / (i_vals + pseudocount)).astype(np.float32)

    net_csr = sp.csr_matrix(
        (net_vals, cols_u.copy(), indptr.copy()),
        shape=(n_obs, n_loci),
        dtype=np.float32,
    )
    net_csr.eliminate_zeros()
    log2fc_csr = sp.csr_matrix(
        (log2fc_vals, cols_u.copy(), indptr.copy()),
        shape=(n_obs, n_loci),
        dtype=np.float32,
    )
    log2fc_csr.eliminate_zeros()
    return net_csr, log2fc_csr


def _polars_df_to_anndata_pandas(df: pl.DataFrame, index_col: str) -> pd.DataFrame:
    """Convert a Polars DataFrame to a Pandas DataFrame safe for AnnData `.write_h5ad`."""
    pd = _import_pandas()
    index_vals = df[index_col].to_list()
    data: dict[str, Any] = {}
    for col_name, dtype in df.schema.items():
        if col_name == index_col:
            continue
        series = df[col_name]
        if dtype == pl.String:
            data[col_name] = pd.Series(series.to_list(), index=index_vals, dtype="string")
        elif dtype == pl.Boolean:
            if series.null_count() == 0:
                data[col_name] = series.to_numpy()
            else:
                data[col_name] = pd.Series(series.to_list(), index=index_vals, dtype="boolean")
        elif dtype in (pl.Int64, pl.Int32, pl.UInt32, pl.UInt64):
            if series.null_count() == 0:
                data[col_name] = series.to_numpy()
            else:
                data[col_name] = pd.Series(
                    [np.nan if v is None else float(v) for v in series.to_list()],
                    index=index_vals,
                    dtype="float64",
                )
        else:
            data[col_name] = pd.Series(series.to_list(), index=index_vals)
    return pd.DataFrame(data, index=pd.Index(index_vals, name=index_col))


def _build_obs_df(obs_records: list[dict[str, Any]]) -> pl.DataFrame:
    if not obs_records:
        return pl.DataFrame(schema={name: dtype for name, dtype in _OBS_COLUMNS_AND_TYPES})
    rows = [
        {name: rec.get(name) for name, _ in _OBS_COLUMNS_AND_TYPES}
        for rec in obs_records
    ]
    return pl.DataFrame(rows, schema={name: dtype for name, dtype in _OBS_COLUMNS_AND_TYPES})


def _build_var_df(
    locus_meta: list[dict[str, Any]],
    diags: dict[str, bytes],
) -> pl.DataFrame:
    has_bed = any("chrom" in m for m in locus_meta)
    schema: dict[str, pl.DataType] = {"locus_id": pl.String}
    if has_bed:
        schema.update(
            {
                "chrom": pl.String,
                "start": pl.Int64,
                "end": pl.Int64,
                "strand": pl.String,
            }
        )
    schema.update(
        {
            "locus_len": pl.UInt32,
            "n_kmers_total": pl.UInt32,
            "n_kmers_masked": pl.UInt32,
            "n_kmers_hit_any": pl.UInt32,
        }
    )

    if not locus_meta:
        return pl.DataFrame(schema=schema)

    locus_len = np.frombuffer(diags["locus_len"], dtype="<u4")
    n_kmers_total = np.frombuffer(diags["n_kmers_total"], dtype="<u4")
    n_kmers_masked = np.frombuffer(diags["n_kmers_masked"], dtype="<u4")
    n_kmers_hit_any = np.frombuffer(diags["n_kmers_hit_any"], dtype="<u4")

    cols: dict[str, Any] = {
        "locus_id": pl.Series("locus_id", [m["locus_id"] for m in locus_meta], dtype=pl.String)
    }
    if has_bed:
        cols["chrom"] = pl.Series("chrom", [m.get("chrom") for m in locus_meta], dtype=pl.String)
        cols["start"] = pl.Series("start", [m.get("start") for m in locus_meta], dtype=pl.Int64)
        cols["end"] = pl.Series("end", [m.get("end") for m in locus_meta], dtype=pl.Int64)
        cols["strand"] = pl.Series("strand", [m.get("strand") for m in locus_meta], dtype=pl.String)

    cols["locus_len"] = pl.Series("locus_len", locus_len.copy(), dtype=pl.UInt32)
    cols["n_kmers_total"] = pl.Series("n_kmers_total", n_kmers_total.copy(), dtype=pl.UInt32)
    cols["n_kmers_masked"] = pl.Series("n_kmers_masked", n_kmers_masked.copy(), dtype=pl.UInt32)
    cols["n_kmers_hit_any"] = pl.Series("n_kmers_hit_any", n_kmers_hit_any.copy(), dtype=pl.UInt32)
    return pl.DataFrame(cols)


def _nullable_arrow_series(name: str, values: np.ndarray, valid_mask: np.ndarray) -> pl.Series:
    return pl.from_arrow(pa.array(values, mask=~valid_mask)).alias(name)  # type: ignore[return-value]


def _sparse_column_medians(csc: sp.csr_matrix | sp.csc_matrix, n_rows: int) -> np.ndarray:
    """Compute exact column medians including implicit structural zeros across `n_rows`."""
    mat = csc.tocsc() if not isinstance(csc, sp.csc_matrix) else csc
    n_cols = mat.shape[1]
    out = np.zeros(n_cols, dtype=np.float64)
    if n_rows <= 0 or n_cols == 0 or mat.nnz == 0:
        return out

    indptr = mat.indptr
    data = mat.data
    mid_hi = n_rows // 2
    mid_lo = (n_rows - 1) // 2

    def _order_stat(neg: np.ndarray, n_zero: int, pos: np.ndarray, rank: int) -> float:
        n_neg = len(neg)
        if rank < n_neg:
            return float(neg[rank])
        if rank < n_neg + n_zero:
            return 0.0
        return float(pos[rank - n_neg - n_zero])

    for col in range(n_cols):
        start, end = int(indptr[col]), int(indptr[col + 1])
        k = end - start
        if k == 0:
            continue
        col_vals = data[start:end].astype(np.float64)
        neg = np.sort(col_vals[col_vals < 0.0])
        pos = np.sort(col_vals[col_vals > 0.0])
        n_zero = n_rows - len(neg) - len(pos)
        if mid_lo == mid_hi:
            out[col] = _order_stat(neg, n_zero, pos, mid_hi)
        else:
            v1 = _order_stat(neg, n_zero, pos, mid_lo)
            v2 = _order_stat(neg, n_zero, pos, mid_hi)
            out[col] = 0.5 * (v1 + v2)
    return out


class QueryResult:
    """Sparse CSR aggregate query result with normalization, paired enrichment, and exports."""

    def __init__(
        self,
        k: int,
        pseudocount: float,
        obs: pl.DataFrame,
        var: pl.DataFrame,
        plus_counts: sp.csr_matrix,
        minus_counts: sp.csr_matrix,
        total_counts: sp.csr_matrix,
        plus_cpm: sp.csr_matrix,
        minus_cpm: sp.csr_matrix,
        total_cpm: sp.csr_matrix,
        has_paired_input: bool,
        input_plus_counts: sp.csr_matrix | None = None,
        input_minus_counts: sp.csr_matrix | None = None,
        input_counts: sp.csr_matrix | None = None,
        input_plus_cpm: sp.csr_matrix | None = None,
        input_minus_cpm: sp.csr_matrix | None = None,
        input_cpm: sp.csr_matrix | None = None,
        net_cpm: sp.csr_matrix | None = None,
        plus_net_cpm: sp.csr_matrix | None = None,
        minus_net_cpm: sp.csr_matrix | None = None,
        log2fc_over_input: sp.csr_matrix | None = None,
        plus_log2fc_over_input: sp.csr_matrix | None = None,
        minus_log2fc_over_input: sp.csr_matrix | None = None,
    ) -> None:
        self.k = k
        self.pseudocount = pseudocount
        self.obs = obs
        self.var = var
        self.plus_counts = plus_counts
        self.minus_counts = minus_counts
        self.total_counts = total_counts
        self.plus_cpm = plus_cpm
        self.minus_cpm = minus_cpm
        self.total_cpm = total_cpm
        self.has_paired_input = has_paired_input
        self.input_plus_counts = input_plus_counts
        self.input_minus_counts = input_minus_counts
        self.input_counts = input_counts
        self.input_plus_cpm = input_plus_cpm
        self.input_minus_cpm = input_minus_cpm
        self.input_cpm = input_cpm
        self.net_cpm = net_cpm
        self.plus_net_cpm = plus_net_cpm
        self.minus_net_cpm = minus_net_cpm
        self.log2fc_over_input = log2fc_over_input
        self.plus_log2fc_over_input = plus_log2fc_over_input
        self.minus_log2fc_over_input = minus_log2fc_over_input

    @property
    def shape(self) -> tuple[int, int]:
        return (self.obs.height, self.var.height)

    def _tabular_schema(self) -> dict[str, pl.DataType]:
        schema: dict[str, pl.DataType] = {"locus_id": pl.String}
        for col in ("chrom", "start", "end", "strand"):
            if col in self.var.columns:
                schema[col] = self.var.schema[col]
        schema.update(
            {
                "library_id": pl.Int64,
                "external_id": pl.String,
                "plus_count": pl.UInt32,
                "minus_count": pl.UInt32,
                "total_count": pl.UInt32,
                "plus_cpm": pl.Float32,
                "minus_cpm": pl.Float32,
                "total_cpm": pl.Float32,
            }
        )
        if self.has_paired_input:
            schema.update(
                {
                    "input_plus_count": pl.UInt32,
                    "input_minus_count": pl.UInt32,
                    "input_total_count": pl.UInt32,
                    "input_plus_cpm": pl.Float32,
                    "input_minus_cpm": pl.Float32,
                    "input_total_cpm": pl.Float32,
                    "net_cpm": pl.Float32,
                    "plus_net_cpm": pl.Float32,
                    "minus_net_cpm": pl.Float32,
                    "log2fc_over_input": pl.Float32,
                    "plus_log2fc_over_input": pl.Float32,
                    "minus_log2fc_over_input": pl.Float32,
                }
            )
        for col, dtype in _TIDY_OBS_META_COLS:
            schema[col] = dtype
        return schema

    def to_polars(self, dense: bool = False) -> pl.DataFrame:
        n_obs, n_loci = self.shape
        schema = self._tabular_schema()
        if n_obs == 0 or n_loci == 0:
            return pl.DataFrame(schema=schema)

        target_keys: np.ndarray | None = None
        if dense:
            rows = np.repeat(np.arange(n_obs, dtype=np.int32), n_loci)
            cols = np.tile(np.arange(n_loci, dtype=np.int32), n_obs)
        else:
            if self.has_paired_input and self.input_counts is not None:
                target_keys = np.union1d(
                    _csr_flat_keys(self.total_counts, n_loci, nonzero_only=True),
                    _csr_flat_keys(self.input_counts, n_loci, nonzero_only=True),
                )
            else:
                target_keys = _csr_flat_keys(self.total_counts, n_loci, nonzero_only=True)
            if len(target_keys) == 0:
                return pl.DataFrame(schema=schema)
            rows = (target_keys // np.int64(n_loci)).astype(np.int32)
            cols = (target_keys % np.int64(n_loci)).astype(np.int32)

        def _extract(mat: sp.csr_matrix) -> np.ndarray:
            if dense:
                return mat.toarray().ravel()
            assert target_keys is not None
            return _extract_csr_at_sorted_keys(mat, target_keys, n_loci)

        data: dict[str, Any] = {}
        data["locus_id"] = self.var["locus_id"].gather(cols)
        for bed_col in ("chrom", "start", "end", "strand"):
            if bed_col in self.var.columns:
                data[bed_col] = self.var[bed_col].gather(cols)

        data["library_id"] = self.obs["library_id"].gather(rows)
        data["external_id"] = self.obs["external_id"].gather(rows)
        data["plus_count"] = pl.Series("plus_count", _extract(self.plus_counts), dtype=pl.UInt32)
        data["minus_count"] = pl.Series("minus_count", _extract(self.minus_counts), dtype=pl.UInt32)
        data["total_count"] = pl.Series("total_count", _extract(self.total_counts), dtype=pl.UInt32)
        data["plus_cpm"] = pl.Series("plus_cpm", _extract(self.plus_cpm), dtype=pl.Float32)
        data["minus_cpm"] = pl.Series("minus_cpm", _extract(self.minus_cpm), dtype=pl.Float32)
        data["total_cpm"] = pl.Series("total_cpm", _extract(self.total_cpm), dtype=pl.Float32)

        if self.has_paired_input:
            paired_obs_mask = self.obs["has_paired_input"].to_numpy()
            valid = paired_obs_mask[rows]
            assert self.input_plus_counts is not None
            assert self.input_minus_counts is not None
            assert self.input_counts is not None
            assert self.input_plus_cpm is not None
            assert self.input_minus_cpm is not None
            assert self.input_cpm is not None
            assert self.net_cpm is not None
            assert self.plus_net_cpm is not None
            assert self.minus_net_cpm is not None
            assert self.log2fc_over_input is not None
            assert self.plus_log2fc_over_input is not None
            assert self.minus_log2fc_over_input is not None

            paired_fields: list[tuple[str, sp.csr_matrix]] = [
                ("input_plus_count", self.input_plus_counts),
                ("input_minus_count", self.input_minus_counts),
                ("input_total_count", self.input_counts),
                ("input_plus_cpm", self.input_plus_cpm),
                ("input_minus_cpm", self.input_minus_cpm),
                ("input_total_cpm", self.input_cpm),
                ("net_cpm", self.net_cpm),
                ("plus_net_cpm", self.plus_net_cpm),
                ("minus_net_cpm", self.minus_net_cpm),
                ("log2fc_over_input", self.log2fc_over_input),
                ("plus_log2fc_over_input", self.plus_log2fc_over_input),
                ("minus_log2fc_over_input", self.minus_log2fc_over_input),
            ]
            for col_name, mat in paired_fields:
                data[col_name] = _nullable_arrow_series(col_name, _extract(mat), valid)

        for col, _ in _TIDY_OBS_META_COLS:
            data[col] = self.obs[col].gather(rows)

        return pl.DataFrame(data)

    def to_pandas(self, dense: bool = False) -> pd.DataFrame:
        _import_pandas()
        return self.to_polars(dense=dense).to_pandas()

    def to_anndata(self) -> ad.AnnData:
        ad = _import_anndata()
        obs_pd = _polars_df_to_anndata_pandas(self.obs, "external_id")
        var_pd = _polars_df_to_anndata_pandas(self.var, "locus_id")
        layers: dict[str, sp.csr_matrix] = {
            "counts": self.total_counts,
            "plus_counts": self.plus_counts,
            "minus_counts": self.minus_counts,
            "plus_cpm": self.plus_cpm,
            "minus_cpm": self.minus_cpm,
        }
        if self.has_paired_input:
            assert self.input_counts is not None
            assert self.input_plus_counts is not None
            assert self.input_minus_counts is not None
            assert self.input_cpm is not None
            assert self.input_plus_cpm is not None
            assert self.input_minus_cpm is not None
            assert self.net_cpm is not None
            assert self.plus_net_cpm is not None
            assert self.minus_net_cpm is not None
            assert self.log2fc_over_input is not None
            assert self.plus_log2fc_over_input is not None
            assert self.minus_log2fc_over_input is not None
            layers.update(
                {
                    "input_counts": self.input_counts,
                    "input_plus_counts": self.input_plus_counts,
                    "input_minus_counts": self.input_minus_counts,
                    "input_cpm": self.input_cpm,
                    "input_plus_cpm": self.input_plus_cpm,
                    "input_minus_cpm": self.input_minus_cpm,
                    "net_cpm": self.net_cpm,
                    "plus_net_cpm": self.plus_net_cpm,
                    "minus_net_cpm": self.minus_net_cpm,
                    "log2fc_over_input": self.log2fc_over_input,
                    "plus_log2fc_over_input": self.plus_log2fc_over_input,
                    "minus_log2fc_over_input": self.minus_log2fc_over_input,
                }
            )
        return ad.AnnData(
            X=self.total_cpm,
            obs=obs_pd,
            var=var_pd,
            layers=layers,
            uns={
                "nasca": {
                    "k": int(self.k),
                    "pseudocount": float(self.pseudocount),
                    "has_paired_input": bool(self.has_paired_input),
                }
            },
        )

    def aggregate_by(
        self,
        columns: list[str],
        metric: str = "cpm",
        agg: str = "mean",
    ) -> pl.DataFrame:
        if not columns:
            raise ValueError("columns must be non-empty")
        unknown = [c for c in columns if c not in self.obs.columns]
        if unknown:
            raise ValueError(f"Unknown obs metadata column(s): {unknown}")
        if agg not in _SUPPORTED_AGGS:
            raise ValueError(f"Unsupported agg={agg!r}; expected one of {sorted(_SUPPORTED_AGGS)}")
        spec = _METRIC_ALIASES.get(metric)
        if spec is None:
            raise ValueError(
                f"Unsupported metric={metric!r}; expected one of {sorted(_METRIC_ALIASES)}"
            )
        attr_name, requires_paired = spec
        if requires_paired and not self.has_paired_input:
            raise ValueError(
                f"Metric {metric!r} requires paired input controls (include_input=True with linked controls)"
            )
        mat: sp.csr_matrix = getattr(self, attr_name)

        n_obs, n_loci = self.shape
        schema: dict[str, pl.DataType] = {"locus_id": pl.String}
        for col in columns:
            schema[col] = self.obs.schema[col]
        schema["n_libraries"] = pl.Int64
        schema[metric] = pl.Float64

        if n_obs == 0 or n_loci == 0:
            return pl.DataFrame(schema=schema)

        indexed_obs = self.obs.with_row_index("_row_idx")
        if requires_paired:
            indexed_obs = indexed_obs.with_columns(pl.col("has_paired_input").alias("_elig"))
        else:
            indexed_obs = indexed_obs.with_columns(pl.lit(True).alias("_elig"))

        groups = (
            indexed_obs.group_by(columns, maintain_order=True)
            .agg(pl.col("_row_idx").filter(pl.col("_elig")).alias("_elig_rows"))
            .to_dicts()
        )

        locus_ids = self.var["locus_id"]
        frames: list[pl.DataFrame] = []
        for g in groups:
            elig_rows = [int(r) for r in g["_elig_rows"]]
            n_group = len(elig_rows)
            col_dict: dict[str, Any] = {"locus_id": locus_ids}
            for col in columns:
                col_dict[col] = pl.repeat(g[col], n_loci, dtype=self.obs.schema[col], eager=True)
            col_dict["n_libraries"] = pl.repeat(n_group, n_loci, dtype=pl.Int64, eager=True)

            if n_group == 0:
                col_dict[metric] = pl.Series(metric, [None] * n_loci, dtype=pl.Float64)
            else:
                sub = mat[elig_rows, :]
                if agg == "sum":
                    vals = np.asarray(sub.sum(axis=0), dtype=np.float64).ravel()
                elif agg == "mean":
                    vals = np.asarray(sub.sum(axis=0), dtype=np.float64).ravel() / float(n_group)
                elif agg == "max":
                    vals = np.asarray(sub.max(axis=0).toarray(), dtype=np.float64).ravel()
                else:  # median
                    vals = _sparse_column_medians(sub, n_group)
                col_dict[metric] = pl.Series(metric, vals, dtype=pl.Float64)
            frames.append(pl.DataFrame(col_dict))

        return pl.concat(frames) if frames else pl.DataFrame(schema=schema)

    def write(self, path: Path | str, dense: bool = False) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        if suffix == ".h5ad":
            ad = _import_anndata()
            if getattr(ad.settings, "allow_write_nullable_strings", None) is None:
                with ad.settings.override(allow_write_nullable_strings=True):
                    self.to_anndata().write_h5ad(out_path)
            else:
                self.to_anndata().write_h5ad(out_path)
        elif suffix == ".parquet":
            self.to_polars(dense=dense).write_parquet(out_path)
        elif suffix == ".tsv":
            self.to_polars(dense=dense).write_csv(out_path, separator="\t")
        elif suffix == ".csv":
            self.to_polars(dense=dense).write_csv(out_path, separator=",")
        else:
            raise ValueError(
                f"Unsupported output file extension {suffix!r}; expected .parquet, .tsv, .csv, or .h5ad"
            )


@dataclass
class ProfileResult:
    """Per-position 1-bp stranded initiation profile returned by `NascaDB.profile`."""

    df: pl.DataFrame

    def to_polars(self) -> pl.DataFrame:
        return self.df

    def to_pandas(self) -> pd.DataFrame:
        _import_pandas()
        return self.df.to_pandas()

    def write(self, path: Path | str) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        suffix = out_path.suffix.lower()
        if suffix == ".parquet":
            self.df.write_parquet(out_path)
        elif suffix == ".tsv":
            self.df.write_csv(out_path, separator="\t")
        elif suffix == ".csv":
            self.df.write_csv(out_path, separator=",")
        else:
            raise ValueError(
                f"Unsupported profile output extension {suffix!r}; expected .parquet, .tsv, or .csv"
            )


def build_query_result(
    *,
    k: int,
    pseudocount: float,
    obs_records: list[dict[str, Any]],
    locus_meta: list[dict[str, Any]],
    n_scan: int,
    ctrl_scan_indices: list[int | None],
    ctrl_effective_reads: np.ndarray,
    raw: dict[str, bytes],
) -> QueryResult:
    """Assemble a full `QueryResult` (CPM + paired enrichment) from raw Rust COO buffers."""
    if pseudocount <= 0.0 or not np.isfinite(pseudocount):
        raise ValueError(f"pseudocount must be finite and > 0, got {pseudocount!r}")

    obs_df = _build_obs_df(obs_records)
    var_df = _build_var_df(locus_meta, raw)

    n_obs = len(obs_records)
    n_loci = len(locus_meta)

    full_plus = _triplets_to_csr(raw["plus_rows"], raw["plus_cols"], raw["plus_vals"], (n_scan, n_loci))
    full_minus = _triplets_to_csr(raw["minus_rows"], raw["minus_cols"], raw["minus_vals"], (n_scan, n_loci))
    full_total = _triplets_to_csr(raw["total_rows"], raw["total_cols"], raw["total_vals"], (n_scan, n_loci))

    plus_counts = full_plus[:n_obs, :]
    minus_counts = full_minus[:n_obs, :]
    total_counts = full_total[:n_obs, :]

    sig_effective_reads = np.array(
        [int(r.get("effective_reads") or 0) for r in obs_records], dtype=np.int64
    )
    plus_cpm = _scale_csr_cpm(plus_counts, sig_effective_reads)
    minus_cpm = _scale_csr_cpm(minus_counts, sig_effective_reads)
    total_cpm = _scale_csr_cpm(total_counts, sig_effective_reads)

    has_paired = any(idx is not None for idx in ctrl_scan_indices)
    if not has_paired:
        return QueryResult(
            k=k,
            pseudocount=pseudocount,
            obs=obs_df,
            var=var_df,
            plus_counts=plus_counts,
            minus_counts=minus_counts,
            total_counts=total_counts,
            plus_cpm=plus_cpm,
            minus_cpm=minus_cpm,
            total_cpm=total_cpm,
            has_paired_input=False,
        )

    input_plus_counts = _gather_paired_rows(full_plus, ctrl_scan_indices, n_loci)
    input_minus_counts = _gather_paired_rows(full_minus, ctrl_scan_indices, n_loci)
    input_counts = _gather_paired_rows(full_total, ctrl_scan_indices, n_loci)

    ctrl_eff_arr = np.asarray(ctrl_effective_reads, dtype=np.int64)
    input_plus_cpm = _scale_csr_cpm(input_plus_counts, ctrl_eff_arr)
    input_minus_cpm = _scale_csr_cpm(input_minus_counts, ctrl_eff_arr)
    input_cpm = _scale_csr_cpm(input_counts, ctrl_eff_arr)

    paired_mask = np.array([idx is not None for idx in ctrl_scan_indices], dtype=bool)
    net_cpm, log2fc_over_input = _compute_paired_enrichment(
        total_counts, total_cpm, input_counts, input_cpm, paired_mask, pseudocount
    )
    plus_net_cpm, plus_log2fc_over_input = _compute_paired_enrichment(
        plus_counts, plus_cpm, input_plus_counts, input_plus_cpm, paired_mask, pseudocount
    )
    minus_net_cpm, minus_log2fc_over_input = _compute_paired_enrichment(
        minus_counts, minus_cpm, input_minus_counts, input_minus_cpm, paired_mask, pseudocount
    )

    return QueryResult(
        k=k,
        pseudocount=pseudocount,
        obs=obs_df,
        var=var_df,
        plus_counts=plus_counts,
        minus_counts=minus_counts,
        total_counts=total_counts,
        plus_cpm=plus_cpm,
        minus_cpm=minus_cpm,
        total_cpm=total_cpm,
        has_paired_input=True,
        input_plus_counts=input_plus_counts,
        input_minus_counts=input_minus_counts,
        input_counts=input_counts,
        input_plus_cpm=input_plus_cpm,
        input_minus_cpm=input_minus_cpm,
        input_cpm=input_cpm,
        net_cpm=net_cpm,
        plus_net_cpm=plus_net_cpm,
        minus_net_cpm=minus_net_cpm,
        log2fc_over_input=log2fc_over_input,
        plus_log2fc_over_input=plus_log2fc_over_input,
        minus_log2fc_over_input=minus_log2fc_over_input,
    )


def build_profile_result(
    *,
    obs_records: list[dict[str, Any]],
    locus_meta: list[dict[str, Any]],
    ctrl_scan_indices: list[int | None],
    raw: dict[str, bytes],
) -> ProfileResult:
    """Assemble a `ProfileResult` from raw Rust profile point byte buffers."""
    has_paired = any(idx is not None for idx in ctrl_scan_indices)
    has_bed = any("chrom" in m for m in locus_meta)

    schema: dict[str, pl.DataType] = {"locus_id": pl.String}
    if has_bed:
        schema["chrom"] = pl.String
        schema["genomic_pos"] = pl.Int64
    schema.update(
        {
            "pos": pl.UInt32,
            "library_id": pl.Int64,
            "external_id": pl.String,
            "plus_count": pl.UInt32,
            "minus_count": pl.UInt32,
            "locus_multiplicity_plus": pl.UInt16,
            "locus_multiplicity_minus": pl.UInt16,
            "is_masked_plus": pl.Boolean,
            "is_masked_minus": pl.Boolean,
        }
    )
    if has_paired:
        schema["input_plus_count"] = pl.UInt32
        schema["input_minus_count"] = pl.UInt32

    n_obs = len(obs_records)
    p_locus = np.frombuffer(raw["locus_idx"], dtype="<u4")
    if len(p_locus) == 0 or n_obs == 0 or not locus_meta:
        return ProfileResult(pl.DataFrame(schema=schema))

    p_pos = np.frombuffer(raw["pos"], dtype="<u4")
    p_lib = np.frombuffer(raw["library_idx"], dtype="<u4")
    p_plus = np.frombuffer(raw["plus_count"], dtype="<u4")
    p_minus = np.frombuffer(raw["minus_count"], dtype="<u4")
    p_mult_p = np.frombuffer(raw["locus_multiplicity_plus"], dtype="<u2")
    p_mult_m = np.frombuffer(raw["locus_multiplicity_minus"], dtype="<u2")
    p_mask_p = np.frombuffer(raw["is_masked_plus"], dtype="u1").astype(bool)
    p_mask_m = np.frombuffer(raw["is_masked_minus"], dtype="u1").astype(bool)

    raw_df = pl.DataFrame(
        {
            "locus_idx": p_locus,
            "pos": p_pos,
            "library_idx": p_lib,
            "plus_count": p_plus,
            "minus_count": p_minus,
            "locus_multiplicity_plus": p_mult_p,
            "locus_multiplicity_minus": p_mult_m,
            "is_masked_plus": p_mask_p,
            "is_masked_minus": p_mask_m,
        }
    )

    if not has_paired:
        joined = raw_df.filter(pl.col("library_idx") < n_obs).rename({"library_idx": "obs_idx"})
    else:
        sig_df = raw_df.filter(pl.col("library_idx") < n_obs).rename({"library_idx": "obs_idx"})
        paired_obs_idx = [i for i, c in enumerate(ctrl_scan_indices) if c is not None]
        paired_ctrl_scan = [c for c in ctrl_scan_indices if c is not None]
        ctrl_map_df = pl.DataFrame(
            {
                "obs_idx": pl.Series("obs_idx", paired_obs_idx, dtype=pl.UInt32),
                "ctrl_scan_idx": pl.Series("ctrl_scan_idx", paired_ctrl_scan, dtype=pl.UInt32),
            }
        )
        ctrl_df = (
            raw_df.filter(pl.col("library_idx") >= n_obs)
            .join(ctrl_map_df, left_on="library_idx", right_on="ctrl_scan_idx", how="inner")
            .select(
                "locus_idx",
                "pos",
                "obs_idx",
                pl.col("plus_count").alias("input_plus_count"),
                pl.col("minus_count").alias("input_minus_count"),
                "locus_multiplicity_plus",
                "locus_multiplicity_minus",
                "is_masked_plus",
                "is_masked_minus",
            )
        )
        joined = (
            sig_df.join(ctrl_df, on=["locus_idx", "pos", "obs_idx"], how="full", coalesce=True)
            .select(
                "locus_idx",
                "pos",
                "obs_idx",
                pl.col("plus_count").fill_null(0).cast(pl.UInt32),
                pl.col("minus_count").fill_null(0).cast(pl.UInt32),
                pl.coalesce("locus_multiplicity_plus", "locus_multiplicity_plus_right").alias(
                    "locus_multiplicity_plus"
                ),
                pl.coalesce("locus_multiplicity_minus", "locus_multiplicity_minus_right").alias(
                    "locus_multiplicity_minus"
                ),
                pl.coalesce("is_masked_plus", "is_masked_plus_right").alias("is_masked_plus"),
                pl.coalesce("is_masked_minus", "is_masked_minus_right").alias("is_masked_minus"),
                "input_plus_count",
                "input_minus_count",
            )
            .sort(["locus_idx", "pos", "obs_idx"])
        )
        if joined.height > 0:
            obs_has_paired = pl.Series(
                "_obs_has_paired", [c is not None for c in ctrl_scan_indices], dtype=pl.Boolean
            )
            is_paired_s = pl.lit(obs_has_paired.gather(joined["obs_idx"]))
            joined = joined.with_columns(
                pl.when(is_paired_s)
                .then(pl.col("input_plus_count").fill_null(0))
                .otherwise(None)
                .cast(pl.UInt32)
                .alias("input_plus_count"),
                pl.when(is_paired_s)
                .then(pl.col("input_minus_count").fill_null(0))
                .otherwise(None)
                .cast(pl.UInt32)
                .alias("input_minus_count"),
            )

    if joined.height == 0:
        return ProfileResult(pl.DataFrame(schema=schema))

    loc_idx_s = joined["locus_idx"]
    obs_idx_s = joined["obs_idx"]

    locus_ids_s = pl.Series("locus_id", [m["locus_id"] for m in locus_meta], dtype=pl.String)
    obs_lib_ids_s = pl.Series(
        "library_id", [int(r["library_id"]) for r in obs_records], dtype=pl.Int64
    )
    obs_ext_ids_s = pl.Series(
        "external_id", [str(r["external_id"]) for r in obs_records], dtype=pl.String
    )

    col_data: dict[str, Any] = {
        "locus_id": locus_ids_s.gather(loc_idx_s),
    }
    if has_bed:
        chroms_s = pl.Series("chrom", [m.get("chrom") for m in locus_meta], dtype=pl.String)
        starts_s = pl.Series("start", [m.get("start") for m in locus_meta], dtype=pl.Int64)
        col_data["chrom"] = chroms_s.gather(loc_idx_s)
        col_data["genomic_pos"] = (
            starts_s.gather(loc_idx_s) + joined["pos"].cast(pl.Int64)
        ).alias("genomic_pos")
    col_data.update(
        {
            "pos": joined["pos"],
            "library_id": obs_lib_ids_s.gather(obs_idx_s),
            "external_id": obs_ext_ids_s.gather(obs_idx_s),
            "plus_count": joined["plus_count"],
            "minus_count": joined["minus_count"],
            "locus_multiplicity_plus": joined["locus_multiplicity_plus"],
            "locus_multiplicity_minus": joined["locus_multiplicity_minus"],
            "is_masked_plus": joined["is_masked_plus"],
            "is_masked_minus": joined["is_masked_minus"],
        }
    )
    if has_paired:
        col_data["input_plus_count"] = joined["input_plus_count"]
        col_data["input_minus_count"] = joined["input_minus_count"]

    return ProfileResult(pl.DataFrame(col_data))
