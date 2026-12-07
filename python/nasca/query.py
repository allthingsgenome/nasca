"""High-level `NascaDB` query, normalization, paired-input enrichment, and export API."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from nasca._core import PreparedLoci, build_mappability, query_aggregate, query_profile
from nasca.catalog import Catalog, _is_control_library
from nasca.config import (
    DEFAULT_CHUNK_TARGET_LIBRARIES,
    DEFAULT_K,
    NascaConfig,
    init_db,
    load_config,
)
from nasca.fasta import (
    prepare_loci_from_bed,
    prepare_loci_from_fasta,
    prepare_loci_from_sequences,
)
from nasca.ingest import compact_db, index_library, ingest_manifest
from nasca_client.client import RemoteNascaDB
from nasca_client.results import (
    ProfileResult,
    QueryResult,
    _METRIC_ALIASES,
    _OBS_COLUMNS_AND_TYPES,
    _SUPPORTED_AGGS,
    _TIDY_OBS_META_COLS,
    _build_obs_df,
    _build_var_df,
    _compute_paired_enrichment,
    _csr_flat_keys,
    _extract_csr_at_sorted_keys,
    _gather_paired_rows,
    _nullable_arrow_series,
    _polars_df_to_anndata_pandas,
    _scale_csr_cpm,
    _sparse_column_medians,
    _triplets_to_csr,
    build_profile_result,
    build_query_result,
)


def is_remote_url(target: Path | str) -> bool:
    """Return True if `target` is an HTTP(S) remote Nasca server URL."""
    if isinstance(target, Path):
        return False
    s = str(target).strip()
    return s.startswith("http://") or s.startswith("https://")


def resolve_scan_libraries(
    cat: Catalog,
    where: dict[str, Any] | None,
    include_input: bool,
    *,
    sanitize_public: bool = False,
    strip_extra_meta_keys: Sequence[str] = (),
) -> tuple[
    list[dict[str, Any]],
    list[tuple[int, int, bool]],
    list[int | None],
    np.ndarray,
    list[str],
]:
    """Resolve matching signal/control libraries and active chunk paths from `Catalog`."""
    matched = cat.query_libraries(
        filters=where,
        sanitize_public=sanitize_public,
        strip_extra_meta_keys=list(strip_extra_meta_keys),
    )
    if not include_input:
        obs_records: list[dict[str, Any]] = []
        scan_libs: list[tuple[int, int, bool]] = []
        for lib in matched:
            rec = dict(lib)
            rec["has_paired_input"] = False
            rec["paired_control_external_id"] = None
            obs_records.append(rec)
            scan_libs.append(
                (
                    int(rec["library_id"]),
                    int(rec.get("effective_reads") or 0),
                    not _is_control_library(str(rec["assay_type"]), rec.get("flavor")),
                )
            )
        chunk_paths = [
            str(cat.chunks_dir / c["filename"])
            for c in cat.get_active_chunks(library_ids=[int(r["library_id"]) for r in obs_records])
        ]
        return (
            obs_records,
            scan_libs,
            [None] * len(obs_records),
            np.zeros(len(obs_records), dtype=np.int64),
            chunk_paths,
        )

    matched_by_id = {int(lib["library_id"]): lib for lib in matched}
    attached_ctrl_ids: set[int] = set()
    for lib in matched:
        ctrl_id = lib.get("paired_control_library_id")
        if ctrl_id is not None:
            attached_ctrl_ids.add(int(ctrl_id))

    missing_ctrl_ids = sorted(cid for cid in attached_ctrl_ids if cid not in matched_by_id)
    ctrl_by_id = dict(matched_by_id)
    if missing_ctrl_ids:
        for ctrl in cat.query_libraries(
            filters={"library_id": missing_ctrl_ids},
            sanitize_public=sanitize_public,
            strip_extra_meta_keys=list(strip_extra_meta_keys),
        ):
            ctrl_by_id[int(ctrl["library_id"])] = ctrl

    active_attached_ctrl_ids = {cid for cid in attached_ctrl_ids if cid in ctrl_by_id}
    obs_libs = [
        lib for lib in matched if int(lib["library_id"]) not in active_attached_ctrl_ids
    ]
    obs_id_set = {int(lib["library_id"]) for lib in obs_libs}

    scan_libs = [
        (
            int(lib["library_id"]),
            int(lib.get("effective_reads") or 0),
            not _is_control_library(str(lib["assay_type"]), lib.get("flavor")),
        )
        for lib in obs_libs
    ]
    ctrl_scan_idx_by_id: dict[int, int] = {}
    for lib in obs_libs:
        ctrl_id = lib.get("paired_control_library_id")
        if ctrl_id is None:
            continue
        cid = int(ctrl_id)
        ctrl_rec = ctrl_by_id.get(cid)
        if ctrl_rec is None or cid in obs_id_set:
            continue
        if cid not in ctrl_scan_idx_by_id:
            ctrl_scan_idx_by_id[cid] = len(scan_libs)
            scan_libs.append((cid, int(ctrl_rec.get("effective_reads") or 0), False))

    obs_records = []
    ctrl_scan_indices: list[int | None] = []
    ctrl_effective_reads = np.zeros(len(obs_libs), dtype=np.int64)
    for i, lib in enumerate(obs_libs):
        rec = dict(lib)
        ctrl_id = lib.get("paired_control_library_id")
        if ctrl_id is not None and int(ctrl_id) in ctrl_scan_idx_by_id:
            cid = int(ctrl_id)
            ctrl_rec = ctrl_by_id[cid]
            rec["has_paired_input"] = True
            rec["paired_control_external_id"] = str(ctrl_rec["external_id"])
            ctrl_scan_indices.append(ctrl_scan_idx_by_id[cid])
            ctrl_effective_reads[i] = int(ctrl_rec.get("effective_reads") or 0)
        else:
            rec["has_paired_input"] = False
            rec["paired_control_external_id"] = None
            ctrl_scan_indices.append(None)
        obs_records.append(rec)

    scan_lib_ids = [lib_id for lib_id, _, _ in scan_libs]
    chunks = cat.get_active_chunks(library_ids=scan_lib_ids)
    chunk_paths = [str(cat.chunks_dir / c["filename"]) for c in chunks]
    return obs_records, scan_libs, ctrl_scan_indices, ctrl_effective_reads, chunk_paths


class NascaDB:
    """High-level interface to a local Nasca database directory or remote HTTP(S) Nasca server."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_wait: float = 600.0,
        http_client: Any | None = None,
    ) -> None:
        if is_remote_url(db_path):
            self.is_remote = True
            self.remote_url: str | None = str(db_path).strip().rstrip("/")
            self.db_path = Path(str(db_path))
            self._remote: RemoteNascaDB | None = RemoteNascaDB(
                str(db_path),
                api_key=api_key,
                timeout=timeout,
                max_wait=max_wait,
                http_client=http_client,
            )
        else:
            self.is_remote = False
            self.remote_url = None
            self.db_path = Path(db_path)
            self._remote = None

    def close(self) -> None:
        if self._remote is not None:
            self._remote.close()

    def __enter__(self) -> NascaDB:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _require_local(self, op_name: str) -> None:
        if self.is_remote:
            raise NotImplementedError(
                f"Write/local operation {op_name!r} requires a local Nasca database directory"
            )

    @property
    def config(self) -> NascaConfig:
        self._require_local("config")
        return load_config(self.db_path)

    def init(
        self,
        k: int = DEFAULT_K,
        chunk_target_libraries: int = DEFAULT_CHUNK_TARGET_LIBRARIES,
    ) -> NascaConfig:
        self._require_local("init")
        return init_db(self.db_path, k=k, chunk_target_libraries=chunk_target_libraries)

    def ingest_manifest(
        self,
        manifest_path: Path | str,
        root_dir: Path | str | None = None,
        flavor: str = "auto",
        adapter: str | None = None,
        min_count: int = 1,
        replace: bool = False,
        threads: int | None = None,
        umi_len: int | None = None,
        umi_3p_len: int | None = None,
        umi_dedup: str | None = None,
    ) -> dict[str, Any]:
        self._require_local("ingest_manifest")
        return ingest_manifest(
            self.db_path,
            manifest_path,
            root_dir=root_dir,
            flavor=flavor,
            adapter=adapter,
            min_count=min_count,
            replace=replace,
            threads=threads,
            umi_len=umi_len,
            umi_3p_len=umi_3p_len,
            umi_dedup=umi_dedup,
        )

    def index_library(
        self,
        fastq_paths: list[Path | str],
        external_id: str,
        assay_type: str = "csRNA-seq",
        flavor: str = "auto",
        study_accession: str = "private",
        paired_control_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        adapter: str | None = None,
        min_count: int = 1,
        replace: bool = False,
        mate_fastq_paths: list[Path | str] | None = None,
        umi_len: int | None = None,
        umi_3p_len: int | None = None,
        umi_dedup: str | None = None,
    ) -> dict[str, Any]:
        self._require_local("index_library")
        return index_library(
            self.db_path,
            fastq_paths=fastq_paths,
            external_id=external_id,
            assay_type=assay_type,
            flavor=flavor,
            study_accession=study_accession,
            paired_control_id=paired_control_id,
            metadata=metadata,
            adapter=adapter,
            min_count=min_count,
            replace=replace,
            mate_fastq_paths=mate_fastq_paths,
            umi_len=umi_len,
            umi_3p_len=umi_3p_len,
            umi_dedup=umi_dedup,
        )

    def compact(self, chunk_ids: list[int] | None = None) -> dict[str, Any]:
        self._require_local("compact")
        return compact_db(self.db_path, chunk_ids=chunk_ids)

    def update_metadata(self, external_id: str, updates: dict[str, Any]) -> None:
        self._require_local("update_metadata")
        load_config(self.db_path)
        with Catalog(self.db_path) as cat:
            cat.update_metadata(external_id, updates)

    def info(self) -> dict[str, Any]:
        if self._remote is not None:
            return self._remote.info()
        cfg = load_config(self.db_path)
        with Catalog(self.db_path, read_only=True) as cat:
            summary = cat.summary()
        return {
            "db_path": str(self.db_path),
            "format_version": cfg.format_version,
            "k": cfg.k,
            "chunk_target_libraries": cfg.chunk_target_libraries,
            **summary,
        }

    def facets(self) -> dict[str, list[dict[str, Any]]]:
        if self._remote is not None:
            return self._remote.facets()
        with Catalog(self.db_path, read_only=True) as cat:
            return cat.get_facets()

    def studies(self, *, limit: int = 100, offset: int = 0) -> dict[str, Any]:
        if self._remote is not None:
            return self._remote.studies(limit=limit, offset=offset)
        with Catalog(self.db_path, read_only=True) as cat:
            items, total = cat.list_studies(limit=limit, offset=offset)
        return {"studies": items, "total": total, "limit": limit, "offset": offset}

    def libraries(
        self,
        *,
        where: dict[str, Any] | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        if self._remote is not None:
            return self._remote.libraries(where=where, limit=limit, offset=offset)
        with Catalog(self.db_path, read_only=True) as cat:
            items = cat.query_libraries(filters=where, limit=limit, offset=offset)
        return {"libraries": items, "limit": limit, "offset": offset}

    def build_mappability(
        self,
        fasta_path: Path | str,
        out_path: Path | str,
        k: int | None = None,
        tmp_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        self._require_local("build_mappability")
        k_val = self.config.k if k is None else k
        return build_mappability(
            Path(fasta_path),
            k_val,
            Path(out_path),
            Path(tmp_dir) if tmp_dir is not None else None,
        )

    def _prepare_loci(
        self,
        k: int,
        sequences: str | Sequence[str] | Sequence[tuple[str, str]] | None,
        fasta: Path | str | None,
        bed: Path | str | None,
        mappability: Path | str | None,
        stranded: bool,
        mask_softmasked: bool,
    ) -> tuple[PreparedLoci, list[dict[str, Any]]]:
        if bed is not None:
            if sequences is not None:
                raise ValueError("Specify either 'sequences', 'fasta', or 'bed' + 'fasta', not multiple")
            if fasta is None:
                raise ValueError("'fasta' is required when querying 'bed'")
            return prepare_loci_from_bed(
                bed,
                fasta,
                k=k,
                mappability_path=mappability,
                stranded=stranded,
                mask_softmasked=mask_softmasked,
            )

        if mappability is not None:
            raise ValueError("'mappability' is only supported with 'bed' + 'fasta' queries")

        if sequences is not None and fasta is not None:
            raise ValueError("Specify either 'sequences' or 'fasta', not both")
        if sequences is not None:
            return prepare_loci_from_sequences(sequences, k=k, mask_softmasked=mask_softmasked)
        if fasta is not None:
            return prepare_loci_from_fasta(fasta, k=k, mask_softmasked=mask_softmasked)
        raise ValueError("Must specify 'sequences', 'fasta', or 'bed' + 'fasta'")

    def _resolve_scan_libraries(
        self,
        cat: Catalog,
        where: dict[str, Any] | None,
        include_input: bool,
    ) -> tuple[
        list[dict[str, Any]],
        list[tuple[int, int, bool]],
        list[int | None],
        np.ndarray,
        list[str],
    ]:
        return resolve_scan_libraries(cat, where, include_input)

    def query(
        self,
        sequences: str | Sequence[str] | Sequence[tuple[str, str]] | None = None,
        fasta: Path | str | None = None,
        bed: Path | str | None = None,
        mappability: Path | str | None = None,
        where: dict[str, Any] | None = None,
        include_input: bool = True,
        stranded: bool = False,
        min_run_count: int = 1,
        max_runs_fraction: float | None = None,
        max_kmer_cpm: float | None = None,
        mask_low_complexity: bool = False,
        mask_softmasked: bool = False,
        pseudocount: float = 0.5,
        *,
        genome: str | None = None,
        use_mappability: bool | None = None,
    ) -> QueryResult:
        if self._remote is not None:
            return self._remote.query(
                sequences=sequences,
                fasta=fasta,
                bed=bed,
                genome=genome,
                mappability=mappability,
                use_mappability=use_mappability,
                where=where,
                include_input=include_input,
                stranded=stranded,
                min_run_count=min_run_count,
                max_runs_fraction=max_runs_fraction,
                max_kmer_cpm=max_kmer_cpm,
                mask_low_complexity=mask_low_complexity,
                mask_softmasked=mask_softmasked,
                pseudocount=pseudocount,
            )

        if genome is not None or use_mappability is not None:
            raise ValueError(
                "'genome' and 'use_mappability' are only valid for remote Nasca servers; "
                "for local queries pass fasta=... and mappability=..."
            )
        if pseudocount <= 0.0 or not np.isfinite(pseudocount):
            raise ValueError(f"pseudocount must be finite and > 0, got {pseudocount!r}")

        cfg = self.config
        rust_loci, locus_meta = self._prepare_loci(
            cfg.k, sequences, fasta, bed, mappability, stranded, mask_softmasked
        )

        with Catalog(self.db_path, read_only=True) as cat:
            obs_records, scan_libs, ctrl_scan_indices, ctrl_effective_reads, chunk_paths = (
                resolve_scan_libraries(cat, where, include_input)
            )

        options: dict[str, Any] = {
            "k": cfg.k,
            "min_run_count": min_run_count,
            "max_runs_fraction": max_runs_fraction,
            "max_kmer_cpm": max_kmer_cpm,
            "mask_low_complexity": mask_low_complexity,
        }
        raw = query_aggregate(chunk_paths, rust_loci, scan_libs, options)

        return build_query_result(
            k=cfg.k,
            pseudocount=pseudocount,
            obs_records=obs_records,
            locus_meta=locus_meta,
            n_scan=len(scan_libs),
            ctrl_scan_indices=ctrl_scan_indices,
            ctrl_effective_reads=ctrl_effective_reads,
            raw=raw,
        )

    def profile(
        self,
        sequences: str | Sequence[str] | Sequence[tuple[str, str]] | None = None,
        fasta: Path | str | None = None,
        bed: Path | str | None = None,
        mappability: Path | str | None = None,
        where: dict[str, Any] | None = None,
        include_input: bool = True,
        stranded: bool = False,
        min_run_count: int = 1,
        max_runs_fraction: float | None = None,
        max_kmer_cpm: float | None = None,
        mask_low_complexity: bool = False,
        mask_softmasked: bool = False,
        *,
        genome: str | None = None,
        use_mappability: bool | None = None,
    ) -> ProfileResult:
        if self._remote is not None:
            return self._remote.profile(
                sequences=sequences,
                fasta=fasta,
                bed=bed,
                genome=genome,
                mappability=mappability,
                use_mappability=use_mappability,
                where=where,
                include_input=include_input,
                stranded=stranded,
                min_run_count=min_run_count,
                max_runs_fraction=max_runs_fraction,
                max_kmer_cpm=max_kmer_cpm,
                mask_low_complexity=mask_low_complexity,
                mask_softmasked=mask_softmasked,
            )

        if genome is not None or use_mappability is not None:
            raise ValueError(
                "'genome' and 'use_mappability' are only valid for remote Nasca servers; "
                "for local queries pass fasta=... and mappability=..."
            )

        cfg = self.config
        rust_loci, locus_meta = self._prepare_loci(
            cfg.k, sequences, fasta, bed, mappability, stranded, mask_softmasked
        )

        with Catalog(self.db_path, read_only=True) as cat:
            obs_records, scan_libs, ctrl_scan_indices, _, chunk_paths = (
                resolve_scan_libraries(cat, where, include_input)
            )

        options: dict[str, Any] = {
            "k": cfg.k,
            "min_run_count": min_run_count,
            "max_runs_fraction": max_runs_fraction,
            "max_kmer_cpm": max_kmer_cpm,
            "mask_low_complexity": mask_low_complexity,
        }
        raw = query_profile(chunk_paths, rust_loci, scan_libs, options)

        return build_profile_result(
            obs_records=obs_records,
            locus_meta=locus_meta,
            ctrl_scan_indices=ctrl_scan_indices,
            raw=raw,
        )


__all__ = [
    "NascaDB",
    "RemoteNascaDB",
    "QueryResult",
    "ProfileResult",
    "build_query_result",
    "build_profile_result",
    "resolve_scan_libraries",
    "is_remote_url",
    "_OBS_COLUMNS_AND_TYPES",
    "_TIDY_OBS_META_COLS",
    "_SUPPORTED_AGGS",
    "_METRIC_ALIASES",
    "_triplets_to_csr",
    "_scale_csr_cpm",
    "_gather_paired_rows",
    "_csr_flat_keys",
    "_extract_csr_at_sorted_keys",
    "_compute_paired_enrichment",
    "_polars_df_to_anndata_pandas",
    "_build_obs_df",
    "_build_var_df",
    "_nullable_arrow_series",
    "_sparse_column_medians",
]
