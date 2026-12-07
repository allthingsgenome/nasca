"""Persistent server state: Rust `QueryEngine`, hosted genomes, and zero-downtime hot-reload."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
import time
from typing import Any

from nasca._core import QueryEngine
from nasca.catalog import Catalog
from nasca.config import NascaConfig, load_config
from nasca.fasta import HostedGenomeIndex
from nasca.genes import GeneAnnotationIndex
from nasca.server.config import ServerConfig

logger = logging.getLogger("nasca.server")


def _catalog_file_stamp(db_path: Path) -> tuple[int, int, int, int]:
    """Return a cheap `(sqlite_mtime_ns, sqlite_size, wal_mtime_ns, wal_size)` tuple."""
    main_p = db_path / "catalog.sqlite"
    wal_p = db_path / "catalog.sqlite-wal"
    st_main = main_p.stat()
    try:
        st_wal = wal_p.stat()
        wal_pair = (st_wal.st_mtime_ns, st_wal.st_size)
    except FileNotFoundError:
        wal_pair = (0, 0)
    return (st_main.st_mtime_ns, st_main.st_size, wal_pair[0], wal_pair[1])


class ServerState:
    """Holds long-lived mmap readers, hosted reference genomes, and cached catalog summaries."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.db_path = config.server.db_path
        self.db_config: NascaConfig = load_config(self.db_path)

        self.engine = QueryEngine(
            self.db_config.k,
            interactive_threads=config.engine.interactive_threads,
            batch_threads=config.engine.batch_threads,
            cache_blocks=config.engine.cache_blocks,
        )

        self.genomes: dict[str, HostedGenomeIndex] = {}
        self.gene_indices: dict[str, GeneAnnotationIndex] = {}
        for gname, gcfg in config.genomes.items():
            self.genomes[gname] = HostedGenomeIndex(
                genome_id=gname,
                fasta_path=gcfg.fasta,
                k=self.db_config.k,
                mappability_path=gcfg.mappability,
            )
            if gcfg.annotations is not None:
                self.gene_indices[gname] = GeneAnnotationIndex(gcfg.annotations)

        self._reload_lock = threading.Lock()
        self._last_check_monotonic: float = 0.0
        self._loaded_chunk_sig: tuple[tuple[int, str, int, str], ...] = ()
        self._cached_stamp: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._cached_summary: dict[str, Any] | None = None
        self._cached_facets: dict[str, list[dict[str, Any]]] | None = None

        # Perform initial strict load at startup so invalid chunks fail fast.
        self.reload(force=True, strict=True)

    def _build_chunk_specs(
        self, sig: tuple[tuple[int, str, int, str], ...]
    ) -> list[tuple[Path, int, int]]:
        chunks_dir = self.db_path / "chunks"
        return [
            (chunks_dir / filename, int(file_bytes), int(checksum_hex, 16))
            for _, filename, file_bytes, checksum_hex in sig
        ]

    def reload(self, *, force: bool = False, strict: bool = False) -> dict[str, Any]:
        """Check catalog for updated chunks/metadata and atomically hot-reload if changed."""
        now = time.monotonic()
        interval = self.config.server.reload_check_interval_seconds
        if not force and interval > 0.0 and (now - self._last_check_monotonic) < interval:
            return {
                "reloaded": False,
                "chunks_loaded": self.engine.chunk_count(),
                "chunks_reused": self.engine.chunk_count(),
                "chunks_opened": 0,
                "chunks_removed": 0,
                "generation": self.engine.generation(),
            }

        with self._reload_lock:
            now = time.monotonic()
            if not force and interval > 0.0 and (now - self._last_check_monotonic) < interval:
                return {
                    "reloaded": False,
                    "chunks_loaded": self.engine.chunk_count(),
                    "chunks_reused": self.engine.chunk_count(),
                    "chunks_opened": 0,
                    "chunks_removed": 0,
                    "generation": self.engine.generation(),
                }
            self._last_check_monotonic = now

            try:
                stamp = _catalog_file_stamp(self.db_path)
                if stamp != self._cached_stamp:
                    self._cached_summary = None
                    self._cached_facets = None
                    self._cached_stamp = stamp

                with Catalog(self.db_path, read_only=True) as cat:
                    sig = cat.get_chunk_signature()

                if sig == self._loaded_chunk_sig and not force:
                    return {
                        "reloaded": False,
                        "chunks_loaded": self.engine.chunk_count(),
                        "chunks_reused": self.engine.chunk_count(),
                        "chunks_opened": 0,
                        "chunks_removed": 0,
                        "generation": self.engine.generation(),
                    }

                stats = self.engine.reload_chunks(self._build_chunk_specs(sig))
                self._loaded_chunk_sig = sig
                self._cached_summary = None
                self._cached_facets = None
                return {"reloaded": True, **stats}
            except Exception as exc:
                if strict:
                    raise
                logger.warning(
                    "Hot-reload check encountered transient error (keeping generation %d): %s",
                    self.engine.generation(),
                    exc,
                )
                return {
                    "reloaded": False,
                    "chunks_loaded": self.engine.chunk_count(),
                    "chunks_reused": self.engine.chunk_count(),
                    "chunks_opened": 0,
                    "chunks_removed": 0,
                    "generation": self.engine.generation(),
                }

    def ensure_libraries_loaded(self, library_ids: list[int]) -> bool:
        """Guarantee every requested `library_id` is in the loaded engine snapshot (avoiding false zeros)."""
        if not library_ids:
            return True
        if self.engine.has_all_libraries(library_ids):
            return True
        self.reload(force=True, strict=False)
        return self.engine.has_all_libraries(library_ids)

    def get_public_summary(self) -> dict[str, Any]:
        self.reload(force=False, strict=False)
        with self._reload_lock:
            if self._cached_summary is not None:
                return dict(self._cached_summary)
            with Catalog(self.db_path, read_only=True) as cat:
                summary = cat.summary()
                _, active_studies = cat.list_studies(limit=0, offset=0)
            built = {
                "format_version": self.db_config.format_version,
                "k": self.db_config.k,
                "n_studies": active_studies,
                "n_active_libraries": summary["n_active_libraries"],
                "n_active_chunks": summary["n_active_chunks"],
                "total_chunk_bytes": summary["total_chunk_bytes"],
                "total_postings": summary["total_postings"],
                "total_effective_reads": summary["total_effective_reads"],
                "assays": summary["assays"],
                "layouts": summary["layouts"],
                "flavors": summary["flavors"],
                "species": summary["species"],
                "genomes": [
                    {
                        "id": g.genome_id,
                        "has_mappability": g.has_mappability,
                        "has_annotations": g.genome_id in self.gene_indices,
                        "n_contigs": g.n_contigs,
                    }
                    for g in self.genomes.values()
                ],
            }
            self._cached_summary = built
            return dict(built)

    def get_facets(self) -> dict[str, list[dict[str, Any]]]:
        self.reload(force=False, strict=False)
        with self._reload_lock:
            if self._cached_facets is not None:
                return self._cached_facets
            with Catalog(self.db_path, read_only=True) as cat:
                built = cat.get_facets()
            self._cached_facets = built
            return built
