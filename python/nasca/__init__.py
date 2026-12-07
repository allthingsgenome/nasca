"""Nasca: reference-free 5'-anchored k-mer indexing engine for nascent RNA initiation."""

from __future__ import annotations

from nasca import _core, catalog, config, fasta, ingest, query
from nasca.catalog import Catalog
from nasca.config import NascaConfig, init_db, load_config
from nasca.ingest import compact_db, index_library, ingest_manifest
from nasca.query import NascaDB, ProfileResult, QueryResult, RemoteNascaDB

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "_core",
    "catalog",
    "config",
    "fasta",
    "ingest",
    "query",
    "Catalog",
    "NascaConfig",
    "NascaDB",
    "RemoteNascaDB",
    "ProfileResult",
    "QueryResult",
    "init_db",
    "load_config",
    "ingest_manifest",
    "index_library",
    "compact_db",
]
