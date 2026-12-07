"""SQLite WAL-mode metadata and chunk registry (`catalog.sqlite`)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Mapping, Sequence

from nasca._core import flavor_defaults

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sequences (
    name TEXT PRIMARY KEY,
    next_val INTEGER NOT NULL
);

INSERT OR IGNORE INTO sequences (name, next_val) VALUES ('library_id', 1);
INSERT OR IGNORE INTO sequences (name, next_val) VALUES ('chunk_id', 1);

CREATE TABLE IF NOT EXISTS studies (
    study_id INTEGER PRIMARY KEY,
    accession TEXT UNIQUE NOT NULL,
    srp TEXT,
    bioproject TEXT,
    pmid TEXT,
    doi TEXT,
    title TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS libraries (
    library_id INTEGER PRIMARY KEY,
    external_id TEXT NOT NULL,
    study_id INTEGER NOT NULL REFERENCES studies(study_id),
    sample_title TEXT,
    assay_type TEXT NOT NULL,
    flavor TEXT NOT NULL,
    adapter_seq TEXT,
    umi_len INTEGER NOT NULL DEFAULT 0,
    paired_control_library_id INTEGER REFERENCES libraries(library_id),
    species TEXT,
    organism TEXT,
    taxonomy_id INTEGER,
    cell_type TEXT,
    tissue TEXT,
    disease TEXT,
    genetic_perturbation TEXT,
    treatment TEXT,
    strain TEXT,
    replicate TEXT,
    library_layout TEXT,
    platform TEXT,
    is_active INTEGER NOT NULL DEFAULT 1,
    ingested_at TEXT NOT NULL,
    extra_meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_libraries_active_ext
    ON libraries(external_id) WHERE is_active = 1;
CREATE INDEX IF NOT EXISTS idx_libraries_study_id ON libraries(study_id);
CREATE INDEX IF NOT EXISTS idx_libraries_assay_type ON libraries(assay_type);
CREATE INDEX IF NOT EXISTS idx_libraries_species ON libraries(species);
CREATE INDEX IF NOT EXISTS idx_libraries_cell_type ON libraries(cell_type);
CREATE INDEX IF NOT EXISTS idx_libraries_paired_ctrl ON libraries(paired_control_library_id);

CREATE TABLE IF NOT EXISTS library_files (
    file_id INTEGER PRIMARY KEY,
    library_id INTEGER NOT NULL REFERENCES libraries(library_id),
    run_accession TEXT,
    mate TEXT NOT NULL DEFAULT 'R1',
    fastq_path TEXT NOT NULL,
    fastq_bytes INTEGER,
    fastq_md5 TEXT
);

CREATE INDEX IF NOT EXISTS idx_library_files_lib ON library_files(library_id);

CREATE TABLE IF NOT EXISTS library_qc (
    library_id INTEGER PRIMARY KEY REFERENCES libraries(library_id),
    total_reads INTEGER NOT NULL,
    kept_reads INTEGER NOT NULL,
    effective_reads INTEGER NOT NULL,
    adapter_trimmed_reads INTEGER NOT NULL,
    too_short_reads INTEGER NOT NULL,
    filtered_reads INTEGER NOT NULL,
    unique_kmers INTEGER NOT NULL,
    singleton_kmers INTEGER NOT NULL,
    median_insert_len INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY,
    filename TEXT UNIQUE NOT NULL,
    k INTEGER NOT NULL,
    n_libraries INTEGER NOT NULL,
    n_kmers INTEGER NOT NULL,
    n_postings INTEGER NOT NULL,
    file_bytes INTEGER NOT NULL,
    checksum_xxh64 TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chunks_active ON chunks(is_active);

CREATE TABLE IF NOT EXISTS chunk_libraries (
    chunk_id INTEGER NOT NULL REFERENCES chunks(chunk_id),
    local_lib_idx INTEGER NOT NULL,
    library_id INTEGER NOT NULL REFERENCES libraries(library_id),
    PRIMARY KEY (chunk_id, local_lib_idx)
);

CREATE INDEX IF NOT EXISTS idx_chunk_libraries_lib ON chunk_libraries(library_id);
"""

_FILTER_COLUMN_MAP: dict[str, str] = {
    "study_gse": "s.accession",
    "study_accession": "s.accession",
    "study_id": "l.study_id",
    "library_id": "l.library_id",
    "external_id": "l.external_id",
    "sample_title": "l.sample_title",
    "assay_type": "l.assay_type",
    "flavor": "l.flavor",
    "species": "l.species",
    "organism": "l.organism",
    "taxonomy_id": "l.taxonomy_id",
    "cell_type": "l.cell_type",
    "tissue": "l.tissue",
    "disease": "l.disease",
    "genetic_perturbation": "l.genetic_perturbation",
    "treatment": "l.treatment",
    "strain": "l.strain",
    "replicate": "l.replicate",
    "library_layout": "l.library_layout",
    "platform": "l.platform",
    "is_active": "l.is_active",
    "paired_control_library_id": "l.paired_control_library_id",
}

_UPDATABLE_METADATA_COLUMNS = frozenset(
    {
        "sample_title",
        "assay_type",
        "species",
        "organism",
        "taxonomy_id",
        "cell_type",
        "tissue",
        "disease",
        "genetic_perturbation",
        "treatment",
        "strain",
        "replicate",
        "library_layout",
        "platform",
        "paired_control_library_id",
        "extra_meta",
        "extra_meta_json",
    }
)

_IMMUTABLE_EXTRA_META_KEYS = frozenset({"umi_3p_len", "umi_dedup"})

_CONTROL_ASSAY_TYPES = frozenset(
    {
        "csRNA-seq_input",
        "csrna_input_se",
        "csrna_input_pe_r1",
        "GRO-cap_tap_minus",
        "GRO-cap_TAP-minus",
        "grocap_tap_minus_se",
        "grocap_tap_minus_pe_r1",
        "grocap_tap_minus_pe_r2",
        "PRO-cap_tap_minus",
        "PRO-cap_TAP-minus",
        "procap_tap_minus_se",
        "procap_tap_minus_pe_r1",
        "procap_tap_minus_pe_r2",
        "TAP-minus",
        "TAP_minus",
        "input",
    }
)
_CONTROL_ASSAY_TYPES_LOWER = frozenset(a.lower() for a in _CONTROL_ASSAY_TYPES)

_SIGNAL_ASSAY_TYPES = frozenset(
    {
        "csRNA-seq",
        "PRO-cap",
        "GRO-cap",
        "csrna_se",
        "csrna_pe_r1",
        "procap_se",
        "procap_pe_r1",
        "procap_pe_r2",
        "grocap_se",
        "grocap_pe_r1",
        "grocap_pe_r2",
    }
)
_SIGNAL_ASSAY_TYPES_LOWER = frozenset(a.lower() for a in _SIGNAL_ASSAY_TYPES)

_LAYOUT_ALIASES: dict[str, str] = {
    "SINGLE": "SINGLE",
    "SE": "SINGLE",
    "SINGLE-END": "SINGLE",
    "SINGLE_END": "SINGLE",
    "PAIRED": "PAIRED",
    "PE": "PAIRED",
    "PAIRED-END": "PAIRED",
    "PAIRED_END": "PAIRED",
}

_CSRNA_FAMILY_ASSAYS = frozenset(
    {
        "csrna-seq",
        "csrna-seq_input",
        "csrna_se",
        "csrna_input_se",
        "csrna_pe_r1",
        "csrna_input_pe_r1",
    }
)

_GROCAP_FAMILY_ASSAYS = frozenset(
    {
        "gro-cap",
        "gro-cap_tap-minus",
        "gro-cap_tap_minus",
        "tap-minus",
        "tap_minus",
        "grocap_se",
        "grocap_tap_minus_se",
        "grocap_pe_r1",
        "grocap_tap_minus_pe_r1",
        "grocap_pe_r2",
        "grocap_tap_minus_pe_r2",
    }
)

_PROCAP_FAMILY_ASSAYS = frozenset(
    {
        "pro-cap",
        "pro-cap_tap-minus",
        "pro-cap_tap_minus",
        "procap_se",
        "procap_tap_minus_se",
        "procap_pe_r1",
        "procap_tap_minus_pe_r1",
        "procap_pe_r2",
        "procap_tap_minus_pe_r2",
    }
)

_STUDY_ACCESSION_KEYS = ("study_gse", "study_accession", "bioproject", "study_srp")

_QC_FIELDS = (
    "total_reads",
    "kept_reads",
    "effective_reads",
    "adapter_trimmed_reads",
    "too_short_reads",
    "filtered_reads",
    "unique_kmers",
    "singleton_kmers",
    "median_insert_len",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_cell(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, str):
        stripped = val.strip()
        return stripped if stripped else None
    if isinstance(val, (list, tuple)):
        parts = [str(v).strip() for v in val if v is not None and str(v).strip()]
        joined = "; ".join(parts)
        return joined if joined else None
    stripped = str(val).strip()
    return stripped if stripped else None


def _normalize_layout(raw: str | None) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ValueError(f"library_layout must be a string, got {type(raw).__name__}")
    cleaned = _clean_cell(raw)
    if cleaned is None:
        return None
    normalized = _LAYOUT_ALIASES.get(cleaned.upper())
    if normalized is None:
        raise ValueError(
            f"Unsupported library_layout={raw!r}; expected SINGLE or PAIRED"
        )
    return normalized


def _assay_family(assay_type: str | None) -> str | None:
    norm = (_clean_cell(assay_type) or "").lower()
    if norm in _CSRNA_FAMILY_ASSAYS:
        return "csrna"
    if norm in _GROCAP_FAMILY_ASSAYS:
        return "grocap"
    if norm in _PROCAP_FAMILY_ASSAYS:
        return "procap"
    return None


def _resolve_external_id(row: Mapping[str, Any]) -> str | None:
    return (
        _clean_cell(row.get("external_id"))
        or _clean_cell(row.get("gsm"))
        or _clean_cell(row.get("srr"))
    )


def _resolve_study_accession(
    row_or_rows: Mapping[str, Any] | Sequence[Mapping[str, Any]],
) -> str:
    rows: Sequence[Mapping[str, Any]] = (
        (row_or_rows,) if isinstance(row_or_rows, Mapping) else row_or_rows
    )
    for key in _STUDY_ACCESSION_KEYS:
        for row in rows:
            val = _clean_cell(row.get(key))
            if val is not None:
                return val
    return "unknown"


def _parse_optional_int(
    val: Any,
    field: str = "value",
    external_id: str | None = None,
) -> int | None:
    if val is None:
        return None
    ctx = f" on {external_id!r}" if external_id is not None else ""
    if isinstance(val, bool):
        raise ValueError(f"Invalid integer for {field}{ctx}: {val!r}")
    if isinstance(val, int):
        return int(val)
    if isinstance(val, str):
        cleaned = val.strip()
        if not cleaned:
            raise ValueError(f"Invalid integer for {field}{ctx}: {val!r}")
        try:
            return int(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid integer for {field}{ctx}: {val!r}") from exc
    raise ValueError(f"Invalid integer for {field}{ctx}: {val!r}")


def _validate_taxonomy_id(val: Any, external_id: str | None = None) -> int | None:
    return _parse_optional_int(val, "taxonomy_id", external_id)


def _is_control_assay(assay_type: str) -> bool:
    norm = assay_type.strip().lower()
    return (
        norm in _CONTROL_ASSAY_TYPES_LOWER
        or norm.endswith("_input")
        or norm.endswith("_tap_minus")
        or norm.endswith("_tap-minus")
    )


def _is_signal_assay(assay_type: str) -> bool:
    return assay_type.strip().lower() in _SIGNAL_ASSAY_TYPES_LOWER


def _is_control_library(assay_type: str, flavor: str | None = None) -> bool:
    if _is_control_assay(assay_type):
        return True
    if _is_signal_assay(assay_type):
        return False
    return flavor is not None and _is_control_assay(flavor)


def _is_signal_library(assay_type: str, flavor: str | None = None) -> bool:
    if _is_control_library(assay_type, flavor):
        return False
    return _is_signal_assay(assay_type)


def _validate_no_pairing_cycle(
    conn: sqlite3.Connection,
    library_id: int,
    external_id: str,
    ctrl_library_id: int,
    ctrl_paired_control_id: int | None,
) -> None:
    cur_id = ctrl_paired_control_id
    visited = {library_id, ctrl_library_id}
    while cur_id is not None:
        cur_int = int(cur_id)
        if cur_int == library_id:
            raise ValueError(
                f"Linking library {external_id!r} to library_id="
                f"{ctrl_library_id} would create a pairing cycle"
            )
        if cur_int in visited:
            break
        visited.add(cur_int)
        next_row = conn.execute(
            "SELECT paired_control_library_id FROM libraries "
            "WHERE library_id = ? AND is_active = 1;",
            (cur_int,),
        ).fetchone()
        cur_id = (
            next_row["paired_control_library_id"]
            if next_row is not None
            else None
        )


def validate_pairing_link(
    conn_or_catalog: sqlite3.Connection | Catalog,
    *,
    source_external_id: str,
    source_assay_type: str,
    source_flavor: str | None = None,
    source_library_id: int | None = None,
    target_external_id: str | None = None,
    target_library_id: int | None = None,
) -> int:
    """Validate a signal->control pairing link and return the active target `library_id`.

    Enforces non-empty IDs, non-self-pairing, the control-cannot-pair guard on the source,
    active target lookup (by `target_external_id` or `target_library_id`), the
    target-must-be-non-signal guard, and (when `source_library_id` is given) acyclicity.
    """
    if (target_external_id is None) == (target_library_id is None):
        raise ValueError("Specify exactly one of target_external_id or target_library_id")

    if not isinstance(source_external_id, str) or not source_external_id.strip():
        raise ValueError(
            f"Source library external_id must be a non-empty string, got {source_external_id!r}"
        )
    src_ext = source_external_id.strip()

    if source_library_id is not None and (
        isinstance(source_library_id, bool) or not isinstance(source_library_id, int)
    ):
        raise ValueError(
            f"source_library_id must be an integer or None, got {source_library_id!r}"
        )

    tgt_ext: str | None = None
    if target_external_id is not None:
        if not isinstance(target_external_id, str) or not target_external_id.strip():
            raise ValueError(
                f"Paired control external_id must be non-empty, got {target_external_id!r}"
            )
        tgt_ext = target_external_id.strip()
        if tgt_ext == src_ext:
            raise ValueError(f"Library {src_ext!r} cannot be paired with itself")
    else:
        if isinstance(target_library_id, bool) or not isinstance(target_library_id, int):
            raise ValueError(
                f"paired_control_library_id must be an integer, got {target_library_id!r}"
            )
        if source_library_id is not None and target_library_id == source_library_id:
            raise ValueError(f"Library {src_ext!r} cannot be paired with itself")

    if _is_control_library(source_assay_type, source_flavor):
        raise ValueError(
            f"Cannot set paired_control_library_id on control library "
            f"{src_ext!r} (assay_type={source_assay_type!r}, flavor={source_flavor!r})"
        )

    conn = conn_or_catalog._conn if isinstance(conn_or_catalog, Catalog) else conn_or_catalog
    if tgt_ext is not None:
        ctrl = conn.execute(
            "SELECT library_id, external_id, assay_type, flavor, paired_control_library_id "
            "FROM libraries WHERE external_id = ? AND is_active = 1;",
            (tgt_ext,),
        ).fetchone()
        if ctrl is None:
            raise ValueError(f"Active control library not found: {tgt_ext!r}")
    else:
        ctrl = conn.execute(
            "SELECT library_id, external_id, assay_type, flavor, paired_control_library_id "
            "FROM libraries WHERE library_id = ? AND is_active = 1;",
            (target_library_id,),
        ).fetchone()
        if ctrl is None:
            raise ValueError(
                f"Active control library not found for library_id={target_library_id}"
            )

    ctrl_id = int(ctrl["library_id"])
    ctrl_ext = str(ctrl["external_id"])
    if (source_library_id is not None and ctrl_id == source_library_id) or ctrl_ext == src_ext:
        raise ValueError(f"Library {src_ext!r} cannot be paired with itself")

    if _is_signal_library(str(ctrl["assay_type"]), ctrl["flavor"]):
        raise ValueError(
            f"Cannot link library {src_ext!r} to another signal library "
            f"{ctrl_ext!r} (assay_type={ctrl['assay_type']!r})"
        )

    if source_library_id is not None:
        _validate_no_pairing_cycle(
            conn,
            source_library_id,
            src_ext,
            ctrl_id,
            ctrl["paired_control_library_id"],
        )

    return ctrl_id


def _validate_immutable_extra_meta(
    existing_extra: Mapping[str, Any],
    updated_extra: Mapping[str, Any],
    external_id: str,
) -> None:
    changed: list[str] = []
    for key in sorted(_IMMUTABLE_EXTRA_META_KEYS):
        in_existing = key in existing_extra
        in_updated = key in updated_extra
        if in_existing != in_updated:
            changed.append(key)
        elif in_existing:
            old_val = existing_extra[key]
            new_val = updated_extra[key]
            if type(old_val) is not type(new_val) or old_val != new_val:
                changed.append(key)
    if changed:
        raise ValueError(
            f"Cannot modify immutable UMI extra_meta keys {changed} on active library "
            f"{external_id!r}; re-index with replace=True to change UMI configuration"
        )


def _format_checksum_xxh64(val: int | str) -> str:
    if isinstance(val, bool):
        raise ValueError("checksum_xxh64 cannot be a bool")
    if isinstance(val, int):
        if val < 0 or val >= (1 << 64):
            raise ValueError(f"checksum_xxh64 out of unsigned 64-bit range: {val}")
        return f"{val:016x}"
    if isinstance(val, str):
        cleaned = val.strip().lower().removeprefix("0x")
        if len(cleaned) != 16:
            raise ValueError(f"checksum_xxh64 hex string must have 16 hex chars, got {val!r}")
        int(cleaned, 16)
        return cleaned
    raise ValueError(f"Invalid checksum_xxh64 type: {type(val).__name__}")


def _serialize_extra_meta(record: dict[str, Any]) -> str:
    if "extra_meta" in record and "extra_meta_json" in record:
        raise ValueError("Specify at most one of 'extra_meta' or 'extra_meta_json'")
    if "extra_meta" in record and record["extra_meta"] is not None:
        return json.dumps(record["extra_meta"], sort_keys=True)
    if "extra_meta_json" in record and record["extra_meta_json"] is not None:
        raw = record["extra_meta_json"]
        if not isinstance(raw, str):
            raise ValueError("extra_meta_json must be a JSON string")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("extra_meta_json must encode a JSON object")
        return json.dumps(parsed, sort_keys=True)
    return "{}"


class Catalog:
    """SQLite WAL-mode catalog storing studies, libraries, files, QC stats, and chunks."""

    def __init__(self, db_path: Path | str, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        self.chunks_dir = self.db_path / "chunks"
        self.sqlite_path = self.db_path / "catalog.sqlite"
        if read_only:
            if not self.sqlite_path.is_file():
                raise FileNotFoundError(f"Catalog database not found: {self.sqlite_path}")
            uri = f"{self.sqlite_path.resolve().as_uri()}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True, timeout=30.0, isolation_level=None)
            self._conn.row_factory = sqlite3.Row
            try:
                self._conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
            except sqlite3.OperationalError:
                wal_path = Path(f"{self.sqlite_path}-wal")
                self._conn.close()
                if not wal_path.exists() or wal_path.stat().st_size == 0:
                    self._conn = sqlite3.connect(
                        f"{uri}&immutable=1", uri=True, timeout=30.0, isolation_level=None
                    )
                    self._conn.row_factory = sqlite3.Row
                    try:
                        self._conn.execute("SELECT 1 FROM sqlite_master LIMIT 1;").fetchone()
                    except BaseException:
                        self._conn.close()
                        raise
                else:
                    raise
            except BaseException:
                self._conn.close()
                raise
        else:
            self.db_path.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.sqlite_path, timeout=30.0, isolation_level=None)
            self._conn.row_factory = sqlite3.Row
            try:
                self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA foreign_keys=ON;")
                self._conn.executescript(_SCHEMA_SQL)
            except BaseException:
                self._conn.close()
                raise

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Catalog:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        owns_tx = not self._conn.in_transaction
        if owns_tx:
            self._conn.execute("BEGIN IMMEDIATE;")
        try:
            yield self._conn
        except BaseException:
            if owns_tx and self._conn.in_transaction:
                self._conn.execute("ROLLBACK;")
            raise
        else:
            if owns_tx and self._conn.in_transaction:
                self._conn.execute("COMMIT;")

    def upsert_study(
        self,
        accession: str,
        srp: str | None = None,
        bioproject: str | None = None,
        pmid: str | None = None,
        doi: str | None = None,
        title: str | None = None,
    ) -> int:
        if not accession or not accession.strip():
            raise ValueError("Study accession must be non-empty")
        accession = accession.strip()
        now = _utc_now_iso()

        with self._transaction() as conn:
            row = conn.execute(
                "SELECT study_id FROM studies WHERE accession = ?;", (accession,)
            ).fetchone()
            if row is None:
                cur = conn.execute(
                    """
                    INSERT INTO studies (accession, srp, bioproject, pmid, doi, title, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (accession, srp, bioproject, pmid, doi, title, now),
                )
                return int(cur.lastrowid)

            study_id = int(row["study_id"])
            conn.execute(
                """
                UPDATE studies
                SET srp = COALESCE(?, srp),
                    bioproject = COALESCE(?, bioproject),
                    pmid = COALESCE(?, pmid),
                    doi = COALESCE(?, doi),
                    title = COALESCE(?, title)
                WHERE study_id = ?;
                """,
                (srp, bioproject, pmid, doi, title, study_id),
            )
            return study_id

    def get_study(self, accession: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM studies WHERE accession = ?;", (accession,)
        ).fetchone()
        return dict(row) if row is not None else None

    def reserve_library_ids(self, n: int) -> list[int]:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ValueError(f"n must be a non-negative integer, got {n!r}")
        if n == 0:
            return []

        with self._transaction() as conn:
            seq_row = conn.execute(
                "SELECT next_val FROM sequences WHERE name = 'library_id';"
            ).fetchone()
            max_row = conn.execute(
                "SELECT COALESCE(MAX(library_id), 0) AS max_id FROM libraries;"
            ).fetchone()
            start = max(int(seq_row["next_val"]), int(max_row["max_id"]) + 1)
            conn.execute(
                "UPDATE sequences SET next_val = ? WHERE name = 'library_id';",
                (start + n,),
            )
            return list(range(start, start + n))

    def next_chunk_filename(self) -> tuple[int, str]:
        with self._transaction() as conn:
            seq_row = conn.execute(
                "SELECT next_val FROM sequences WHERE name = 'chunk_id';"
            ).fetchone()
            max_row = conn.execute(
                "SELECT COALESCE(MAX(chunk_id), 0) AS max_id FROM chunks;"
            ).fetchone()
            cid = max(int(seq_row["next_val"]), int(max_row["max_id"]) + 1)
            while True:
                filename = f"chunk_{cid:06d}.nsc"
                exists = conn.execute(
                    "SELECT 1 FROM chunks WHERE filename = ?;", (filename,)
                ).fetchone()
                if exists is None and not (self.chunks_dir / filename).exists():
                    break
                cid += 1
            conn.execute(
                "UPDATE sequences SET next_val = ? WHERE name = 'chunk_id';",
                (cid + 1,),
            )
            return cid, filename

    def register_chunk_and_libraries(
        self,
        chunk_filename: str,
        chunk_meta: dict[str, Any],
        library_records: list[dict[str, Any]],
        replace_existing: bool = False,
    ) -> int:
        if not chunk_filename:
            raise ValueError("chunk_filename must be non-empty")
        if "library_ids" in chunk_meta and chunk_meta["library_ids"] is not None:
            chunk_library_ids = [int(x) for x in chunk_meta["library_ids"]]
        else:
            chunk_library_ids = [int(rec["library_id"]) for rec in library_records]

        if len(chunk_library_ids) != len(library_records):
            raise ValueError(
                f"chunk library_ids count ({len(chunk_library_ids)}) != "
                f"library_records count ({len(library_records)})"
            )
        if len(set(chunk_library_ids)) != len(chunk_library_ids):
            raise ValueError("duplicate library_id in chunk_meta['library_ids']")

        n_libraries = int(chunk_meta.get("n_libraries", len(chunk_library_ids)))
        if n_libraries != len(chunk_library_ids):
            raise ValueError(
                f"chunk_meta n_libraries ({n_libraries}) != len(library_ids) ({len(chunk_library_ids)})"
            )

        checksum_hex = _format_checksum_xxh64(chunk_meta["checksum_xxh64"])
        now = _utc_now_iso()

        with self._transaction() as conn:
            resolved_recs: list[tuple[int, dict[str, Any]]] = []
            seen_rec_ids: set[int] = set()
            for idx, rec in enumerate(library_records):
                lib_id = int(rec.get("library_id", chunk_library_ids[idx]))
                if lib_id in seen_rec_ids:
                    raise ValueError(f"Duplicate library_id {lib_id} in library_records")
                seen_rec_ids.add(lib_id)
                resolved_recs.append((lib_id, rec))

            if seen_rec_ids != set(chunk_library_ids):
                raise ValueError("library_records IDs do not match chunk_meta['library_ids']")

            repoint_controls: list[tuple[int, int]] = []
            if replace_existing:
                for lib_id, rec in resolved_recs:
                    ext_id = str(rec["external_id"]).strip()
                    if not ext_id:
                        raise ValueError("Library external_id must be non-empty")
                    old_rows = conn.execute(
                        "SELECT library_id FROM libraries WHERE external_id = ? AND is_active = 1;",
                        (ext_id,),
                    ).fetchall()
                    rec_flavor = str(rec["flavor"]) if rec.get("flavor") is not None else None
                    can_repoint = (
                        int(rec.get("is_active", 1)) == 1
                        and not _is_signal_library(str(rec["assay_type"]), rec_flavor)
                        and rec.get("paired_control_library_id") is None
                    )
                    for old_row in old_rows:
                        old_id = int(old_row["library_id"])
                        if can_repoint:
                            repoint_controls.append((old_id, lib_id))
                        else:
                            conn.execute(
                                "UPDATE libraries SET paired_control_library_id = NULL "
                                "WHERE paired_control_library_id = ?;",
                                (old_id,),
                            )
                        conn.execute(
                            "UPDATE libraries SET is_active = 0 WHERE library_id = ?;",
                            (old_id,),
                        )

            max_inserted_lib_id = 0
            for lib_id, rec in resolved_recs:
                max_inserted_lib_id = max(max_inserted_lib_id, lib_id)
                ext_id = str(rec["external_id"]).strip()
                if not ext_id:
                    raise ValueError("Library external_id must be non-empty")
                extra_json = _serialize_extra_meta(rec)
                ingested_at = str(rec.get("ingested_at") or now)
                taxonomy_id = _validate_taxonomy_id(rec.get("taxonomy_id"), ext_id)

                conn.execute(
                    """
                    INSERT INTO libraries (
                        library_id, external_id, study_id, sample_title, assay_type, flavor,
                        adapter_seq, umi_len, paired_control_library_id, species, organism,
                        taxonomy_id, cell_type, tissue, disease, genetic_perturbation,
                        treatment, strain, replicate, library_layout, platform,
                        is_active, ingested_at, extra_meta_json
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    );
                    """,
                    (
                        lib_id,
                        ext_id,
                        int(rec["study_id"]),
                        rec.get("sample_title"),
                        str(rec["assay_type"]),
                        str(rec["flavor"]),
                        rec.get("adapter_seq"),
                        int(rec.get("umi_len", 0)),
                        rec.get("paired_control_library_id"),
                        rec.get("species"),
                        rec.get("organism"),
                        taxonomy_id,
                        rec.get("cell_type"),
                        rec.get("tissue"),
                        rec.get("disease"),
                        rec.get("genetic_perturbation"),
                        rec.get("treatment"),
                        rec.get("strain"),
                        rec.get("replicate"),
                        rec.get("library_layout"),
                        rec.get("platform"),
                        int(rec.get("is_active", 1)),
                        ingested_at,
                        extra_json,
                    ),
                )

                for file_rec in rec.get("files", []):
                    conn.execute(
                        """
                        INSERT INTO library_files (
                            library_id, run_accession, mate, fastq_path, fastq_bytes, fastq_md5
                        ) VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        (
                            lib_id,
                            file_rec.get("run_accession"),
                            str(file_rec.get("mate", "R1")),
                            str(file_rec["fastq_path"]),
                            file_rec.get("fastq_bytes"),
                            file_rec.get("fastq_md5"),
                        ),
                    )

                qc = rec.get("qc")
                if qc is not None:
                    conn.execute(
                        """
                        INSERT INTO library_qc (
                            library_id, total_reads, kept_reads, effective_reads,
                            adapter_trimmed_reads, too_short_reads, filtered_reads,
                            unique_kmers, singleton_kmers, median_insert_len
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (lib_id, *(int(qc[field]) for field in _QC_FIELDS)),
                    )

            for old_id, new_lib_id in repoint_controls:
                conn.execute(
                    "UPDATE libraries SET paired_control_library_id = ? "
                    "WHERE paired_control_library_id = ? AND is_active = 1 AND library_id != ?;",
                    (new_lib_id, old_id, new_lib_id),
                )
                conn.execute(
                    "UPDATE libraries SET paired_control_library_id = NULL "
                    "WHERE paired_control_library_id = ? AND is_active = 0;",
                    (old_id,),
                )

            if max_inserted_lib_id > 0:
                seq_row = conn.execute(
                    "SELECT next_val FROM sequences WHERE name = 'library_id';"
                ).fetchone()
                if int(seq_row["next_val"]) <= max_inserted_lib_id:
                    conn.execute(
                        "UPDATE sequences SET next_val = ? WHERE name = 'library_id';",
                        (max_inserted_lib_id + 1,),
                    )

            cur = conn.execute(
                """
                INSERT INTO chunks (
                    filename, k, n_libraries, n_kmers, n_postings, file_bytes,
                    checksum_xxh64, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?);
                """,
                (
                    chunk_filename,
                    int(chunk_meta["k"]),
                    n_libraries,
                    int(chunk_meta["n_kmers"]),
                    int(chunk_meta["n_postings"]),
                    int(chunk_meta["file_bytes"]),
                    checksum_hex,
                    now,
                ),
            )
            chunk_id = int(cur.lastrowid)

            conn.executemany(
                "INSERT INTO chunk_libraries (chunk_id, local_lib_idx, library_id) VALUES (?, ?, ?);",
                [(chunk_id, local_idx, lib_id) for local_idx, lib_id in enumerate(chunk_library_ids)],
            )

            return chunk_id

    def register_batch(
        self,
        studies: dict[str, dict[str, Any]],
        chunks: list[tuple[str, dict[str, Any], list[dict[str, Any]]]],
        pairs: list[tuple[str, str]] | None = None,
        replace_existing: bool = False,
    ) -> tuple[list[int], int]:
        """Register studies, chunks/libraries, and paired controls in one atomic transaction."""
        with self._transaction():
            study_ids = {
                acc: self.upsert_study(acc, **meta)
                for acc, meta in studies.items()
            }
            chunk_ids: list[int] = []
            for chunk_filename, chunk_meta, library_records in chunks:
                resolved_records = [
                    rec
                    if "study_id" in rec
                    else {**rec, "study_id": study_ids[rec["study_accession"]]}
                    for rec in library_records
                ]
                cid = self.register_chunk_and_libraries(
                    chunk_filename=chunk_filename,
                    chunk_meta=chunk_meta,
                    library_records=resolved_records,
                    replace_existing=replace_existing,
                )
                chunk_ids.append(cid)
            n_paired = self.resolve_paired_controls(pairs or [])
            return chunk_ids, n_paired

    def resolve_paired_controls(self, pairs: list[tuple[str, str]]) -> int:
        if not pairs:
            return 0

        with self._transaction() as conn:
            updated = 0
            for raw_signal_ext_id, raw_control_ext_id in pairs:
                signal_ext_id = raw_signal_ext_id.strip()
                control_ext_id = raw_control_ext_id.strip()
                if not signal_ext_id or not control_ext_id:
                    raise ValueError(
                        f"Paired library external_ids must be non-empty, got "
                        f"({raw_signal_ext_id!r}, {raw_control_ext_id!r})"
                    )

                sig = conn.execute(
                    "SELECT library_id, assay_type, flavor, paired_control_library_id "
                    "FROM libraries WHERE external_id = ? AND is_active = 1;",
                    (signal_ext_id,),
                ).fetchone()
                if sig is None:
                    raise ValueError(f"Active signal library not found: {signal_ext_id!r}")

                sig_id = int(sig["library_id"])
                ctrl_id = validate_pairing_link(
                    conn,
                    source_external_id=signal_ext_id,
                    source_assay_type=str(sig["assay_type"]),
                    source_flavor=sig["flavor"],
                    source_library_id=sig_id,
                    target_external_id=control_ext_id,
                )

                if sig["paired_control_library_id"] != ctrl_id:
                    conn.execute(
                        "UPDATE libraries SET paired_control_library_id = ? WHERE library_id = ?;",
                        (ctrl_id, sig_id),
                    )
                updated += 1

            return updated

    def query_libraries(
        self,
        filters: dict[str, Any] | None = None,
        include_inactive: bool = False,
        include_files: bool = False,
        limit: int | None = None,
        offset: int = 0,
        sanitize_public: bool = False,
        strip_extra_meta_keys: tuple[str, ...] | list[str] = (),
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        filters_dict = dict(filters or {})
        if sanitize_public:
            include_inactive = False
            include_files = False
            filters_dict.pop("is_active", None)
        for key, value in filters_dict.items():
            col = _FILTER_COLUMN_MAP.get(key)
            if col is None:
                raise ValueError(f"Unsupported library filter column: {key!r}")

            if value is None:
                clauses.append(f"{col} IS NULL")
            elif isinstance(value, (list, tuple, set, frozenset)):
                items = list(value)
                if len(items) > 500:
                    raise ValueError(
                        f"Filter list for {key!r} has {len(items)} items (max 500)"
                    )
                for item in items:
                    if item is not None and not isinstance(item, (str, int, float, bool)):
                        raise ValueError(
                            f"Filter list element for {key!r} must be a scalar, got {type(item).__name__}"
                        )
                if not items:
                    clauses.append("1 = 0")
                    continue
                non_null = [int(v) if isinstance(v, bool) else v for v in items if v is not None]
                has_null = any(v is None for v in items)
                parts: list[str] = []
                if non_null:
                    placeholders = ", ".join("?" for _ in non_null)
                    parts.append(f"{col} IN ({placeholders})")
                    params.extend(non_null)
                if has_null:
                    parts.append(f"{col} IS NULL")
                clauses.append("(" + " OR ".join(parts) + ")")
            else:
                if not isinstance(value, (str, int, float, bool)):
                    raise ValueError(
                        f"Filter value for {key!r} must be a scalar or list of scalars, "
                        f"got {type(value).__name__}"
                    )
                scalar = int(value) if isinstance(value, bool) else value
                clauses.append(f"{col} = ?")
                params.append(scalar)

        if sanitize_public or (not include_inactive and "is_active" not in filters_dict):
            clauses.append("l.is_active = 1")

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = ""
        if limit is not None:
            if limit < 0 or offset < 0:
                raise ValueError("limit and offset must be non-negative")
            limit_sql = "LIMIT ? OFFSET ?"
            params.extend([int(limit), int(offset)])

        sql = f"""
            SELECT
                l.*,
                s.accession AS study_accession,
                s.accession AS study_gse,
                s.title AS study_title,
                q.total_reads,
                q.kept_reads,
                q.effective_reads,
                q.adapter_trimmed_reads,
                q.too_short_reads,
                q.filtered_reads,
                q.unique_kmers,
                q.singleton_kmers,
                q.median_insert_len
            FROM libraries l
            JOIN studies s ON l.study_id = s.study_id
            LEFT JOIN library_qc q ON l.library_id = q.library_id
            {where_sql}
            ORDER BY l.library_id ASC
            {limit_sql};
        """
        rows = self._conn.execute(sql, params).fetchall()
        strip_keys = set(strip_extra_meta_keys)
        results: list[dict[str, Any]] = []
        lib_ids: list[int] = []
        for row in rows:
            item = dict(row)
            extra = json.loads(item["extra_meta_json"])
            if sanitize_public and strip_keys:
                extra = {k: v for k, v in extra.items() if k not in strip_keys}
                item["extra_meta_json"] = json.dumps(extra, sort_keys=True)
            item["extra_meta"] = extra
            results.append(item)
            lib_ids.append(int(item["library_id"]))

        if include_files and lib_ids:
            placeholders = ", ".join("?" for _ in lib_ids)
            file_rows = self._conn.execute(
                f"SELECT * FROM library_files WHERE library_id IN ({placeholders}) ORDER BY file_id ASC;",
                lib_ids,
            ).fetchall()
            files_by_lib: dict[int, list[dict[str, Any]]] = {}
            for fr in file_rows:
                fd = dict(fr)
                files_by_lib.setdefault(int(fd["library_id"]), []).append(fd)
            for item in results:
                item["files"] = files_by_lib.get(int(item["library_id"]), [])

        return results

    def get_chunk_signature(self) -> tuple[tuple[int, str, int, str], ...]:
        """Return a deterministic signature of all active `.nsc` chunks for hot-reload checks."""
        rows = self._conn.execute(
            "SELECT chunk_id, filename, file_bytes, checksum_xxh64 "
            "FROM chunks WHERE is_active = 1 ORDER BY chunk_id ASC;"
        ).fetchall()
        return tuple(
            (int(r["chunk_id"]), str(r["filename"]), int(r["file_bytes"]), str(r["checksum_xxh64"]))
            for r in rows
        )

    def list_studies(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        """List studies that have at least one active library, with total count."""
        if limit < 0 or offset < 0:
            raise ValueError("limit and offset must be non-negative")
        total = int(
            self._conn.execute(
                """
                SELECT COUNT(DISTINCT s.study_id)
                FROM studies s
                JOIN libraries l ON l.study_id = s.study_id
                WHERE l.is_active = 1;
                """
            ).fetchone()[0]
        )
        rows = self._conn.execute(
            """
            SELECT
                s.study_id,
                s.accession,
                s.srp,
                s.bioproject,
                s.pmid,
                s.doi,
                s.title,
                s.created_at,
                COUNT(l.library_id) AS n_libraries
            FROM studies s
            JOIN libraries l ON l.study_id = s.study_id
            WHERE l.is_active = 1
            GROUP BY s.study_id
            ORDER BY s.study_id ASC
            LIMIT ? OFFSET ?;
            """,
            (int(limit), int(offset)),
        ).fetchall()
        return [dict(r) for r in rows], total

    def get_facets(self) -> dict[str, list[dict[str, Any]]]:
        """Return distinct active-library values and counts for discoverable metadata filters."""
        facet_queries: list[tuple[str, str]] = [
            ("species", "SELECT l.species AS val, COUNT(*) AS cnt FROM libraries l WHERE l.is_active = 1 AND l.species IS NOT NULL GROUP BY l.species ORDER BY cnt DESC, val ASC;"),
            ("organism", "SELECT l.organism AS val, COUNT(*) AS cnt FROM libraries l WHERE l.is_active = 1 AND l.organism IS NOT NULL GROUP BY l.organism ORDER BY cnt DESC, val ASC;"),
            ("assay_type", "SELECT l.assay_type AS val, COUNT(*) AS cnt FROM libraries l WHERE l.is_active = 1 AND l.assay_type IS NOT NULL GROUP BY l.assay_type ORDER BY cnt DESC, val ASC;"),
            ("cell_type", "SELECT l.cell_type AS val, COUNT(*) AS cnt FROM libraries l WHERE l.is_active = 1 AND l.cell_type IS NOT NULL GROUP BY l.cell_type ORDER BY cnt DESC, val ASC;"),
            ("tissue", "SELECT l.tissue AS val, COUNT(*) AS cnt FROM libraries l WHERE l.is_active = 1 AND l.tissue IS NOT NULL GROUP BY l.tissue ORDER BY cnt DESC, val ASC;"),
            ("disease", "SELECT l.disease AS val, COUNT(*) AS cnt FROM libraries l WHERE l.is_active = 1 AND l.disease IS NOT NULL GROUP BY l.disease ORDER BY cnt DESC, val ASC;"),
            ("genetic_perturbation", "SELECT l.genetic_perturbation AS val, COUNT(*) AS cnt FROM libraries l WHERE l.is_active = 1 AND l.genetic_perturbation IS NOT NULL GROUP BY l.genetic_perturbation ORDER BY cnt DESC, val ASC;"),
            ("treatment", "SELECT l.treatment AS val, COUNT(*) AS cnt FROM libraries l WHERE l.is_active = 1 AND l.treatment IS NOT NULL GROUP BY l.treatment ORDER BY cnt DESC, val ASC;"),
            ("study_accession", "SELECT s.accession AS val, COUNT(*) AS cnt FROM libraries l JOIN studies s ON l.study_id = s.study_id WHERE l.is_active = 1 GROUP BY s.accession ORDER BY cnt DESC, val ASC;"),
        ]
        out: dict[str, list[dict[str, Any]]] = {}
        for name, sql in facet_queries:
            rows = self._conn.execute(sql).fetchall()
            out[name] = [{"value": str(r["val"]), "count": int(r["cnt"])} for r in rows]
        return out

    def get_library_files(self, library_id: int) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM library_files WHERE library_id = ? ORDER BY file_id ASC;",
            (library_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_library_qc(self, library_id: int) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM library_qc WHERE library_id = ?;", (library_id,)
        ).fetchone()
        return dict(row) if row is not None else None

    def get_active_chunks(self, library_ids: list[int] | None = None) -> list[dict[str, Any]]:
        if library_ids is not None:
            if len(library_ids) == 0:
                return []
            unique_ids = sorted(set(int(x) for x in library_ids))
            placeholders = ", ".join("?" for _ in unique_ids)
            chunk_rows = self._conn.execute(
                f"""
                SELECT DISTINCT c.*
                FROM chunks c
                JOIN chunk_libraries cl ON c.chunk_id = cl.chunk_id
                WHERE c.is_active = 1 AND cl.library_id IN ({placeholders})
                ORDER BY c.chunk_id ASC;
                """,
                unique_ids,
            ).fetchall()
        else:
            chunk_rows = self._conn.execute(
                "SELECT * FROM chunks WHERE is_active = 1 ORDER BY chunk_id ASC;"
            ).fetchall()

        if not chunk_rows:
            return []

        chunk_ids = [int(r["chunk_id"]) for r in chunk_rows]
        placeholders = ", ".join("?" for _ in chunk_ids)
        member_rows = self._conn.execute(
            f"""
            SELECT chunk_id, library_id
            FROM chunk_libraries
            WHERE chunk_id IN ({placeholders})
            ORDER BY chunk_id ASC, local_lib_idx ASC;
            """,
            chunk_ids,
        ).fetchall()
        members_by_chunk: dict[int, list[int]] = {}
        for mr in member_rows:
            members_by_chunk.setdefault(int(mr["chunk_id"]), []).append(int(mr["library_id"]))

        out: list[dict[str, Any]] = []
        for cr in chunk_rows:
            d = dict(cr)
            d["library_ids"] = members_by_chunk.get(int(d["chunk_id"]), [])
            out.append(d)
        return out

    def update_metadata(self, external_id: str, updates: dict[str, Any]) -> None:
        if not updates:
            row = self._conn.execute(
                "SELECT library_id FROM libraries WHERE external_id = ? AND is_active = 1;",
                (external_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Active library not found: {external_id!r}")
            return

        unknown = [k for k in updates if k not in _UPDATABLE_METADATA_COLUMNS]
        if unknown:
            raise ValueError(f"Unsupported or immutable metadata columns: {unknown}")
        if "extra_meta" in updates and "extra_meta_json" in updates:
            raise ValueError("Specify at most one of 'extra_meta' or 'extra_meta_json'")

        with self._transaction() as conn:
            row = conn.execute(
                "SELECT library_id, assay_type, flavor, paired_control_library_id, extra_meta_json "
                "FROM libraries WHERE external_id = ? AND is_active = 1;",
                (external_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Active library not found: {external_id!r}")

            library_id = int(row["library_id"])
            row_flavor = str(row["flavor"])

            if "assay_type" in updates:
                raw_assay = updates["assay_type"]
                if not isinstance(raw_assay, str) or not raw_assay.strip():
                    raise ValueError(
                        f"assay_type must be a non-empty string, got {raw_assay!r}"
                    )
                effective_assay_type = raw_assay.strip()
            else:
                effective_assay_type = str(row["assay_type"])

            effective_layout: str | None = None
            if "library_layout" in updates:
                effective_layout = _normalize_layout(updates["library_layout"])
                if effective_layout is None:
                    raise ValueError(
                        f"library_layout must be a non-empty string, got {updates['library_layout']!r}"
                    )
                expected_layout = str(flavor_defaults(row_flavor)["layout"])
                if effective_layout != expected_layout:
                    raise ValueError(
                        f"library_layout={effective_layout!r} does not match flavor "
                        f"{row_flavor!r} (expected {expected_layout!r})"
                    )

            effective_taxonomy_id: int | None = None
            if "taxonomy_id" in updates:
                effective_taxonomy_id = _validate_taxonomy_id(
                    updates["taxonomy_id"], external_id
                )

            if "paired_control_library_id" in updates:
                raw_ctrl = updates["paired_control_library_id"]
                if raw_ctrl is None:
                    effective_ctrl_id: int | None = None
                elif isinstance(raw_ctrl, bool) or not isinstance(raw_ctrl, int):
                    raise ValueError(
                        f"paired_control_library_id must be an integer or None, got {raw_ctrl!r}"
                    )
                else:
                    effective_ctrl_id = int(raw_ctrl)
            else:
                effective_ctrl_id = (
                    int(row["paired_control_library_id"])
                    if row["paired_control_library_id"] is not None
                    else None
                )

            if "assay_type" in updates and _is_signal_library(effective_assay_type, row_flavor):
                linked_sigs = conn.execute(
                    "SELECT external_id FROM libraries "
                    "WHERE paired_control_library_id = ? AND is_active = 1;",
                    (library_id,),
                ).fetchall()
                if linked_sigs:
                    linked_ids = [str(r["external_id"]) for r in linked_sigs]
                    raise ValueError(
                        f"Cannot change library {external_id!r} to signal assay_type="
                        f"{effective_assay_type!r} while referenced as paired_control_library_id "
                        f"by active libraries: {linked_ids}"
                    )

            if effective_ctrl_id is not None and (
                "paired_control_library_id" in updates or "assay_type" in updates
            ):
                validate_pairing_link(
                    conn,
                    source_external_id=external_id,
                    source_assay_type=effective_assay_type,
                    source_flavor=row_flavor,
                    source_library_id=library_id,
                    target_library_id=effective_ctrl_id,
                )

            set_clauses: list[str] = []
            params: list[Any] = []

            for key, val in updates.items():
                if key == "extra_meta":
                    if val is None:
                        continue
                    if not isinstance(val, dict):
                        raise ValueError("extra_meta update must be a dict")
                    existing_extra = json.loads(row["extra_meta_json"])
                    merged = dict(existing_extra)
                    merged.update(val)
                    _validate_immutable_extra_meta(existing_extra, merged, external_id)
                    set_clauses.append("extra_meta_json = ?")
                    params.append(json.dumps(merged, sort_keys=True))
                elif key == "extra_meta_json":
                    if not isinstance(val, str):
                        raise ValueError("extra_meta_json must be a string")
                    parsed = json.loads(val)
                    if not isinstance(parsed, dict):
                        raise ValueError("extra_meta_json must encode a JSON object")
                    existing_extra = json.loads(row["extra_meta_json"])
                    _validate_immutable_extra_meta(existing_extra, parsed, external_id)
                    set_clauses.append("extra_meta_json = ?")
                    params.append(json.dumps(parsed, sort_keys=True))
                elif key == "assay_type":
                    set_clauses.append("assay_type = ?")
                    params.append(effective_assay_type)
                elif key == "library_layout":
                    set_clauses.append("library_layout = ?")
                    params.append(effective_layout)
                elif key == "taxonomy_id":
                    set_clauses.append("taxonomy_id = ?")
                    params.append(effective_taxonomy_id)
                elif key == "paired_control_library_id":
                    set_clauses.append("paired_control_library_id = ?")
                    params.append(effective_ctrl_id)
                else:
                    set_clauses.append(f"{key} = ?")
                    params.append(val)

            if set_clauses:
                params.append(library_id)
                conn.execute(
                    f"UPDATE libraries SET {', '.join(set_clauses)} WHERE library_id = ?;",
                    params,
                )

    def soft_delete_library(self, external_id: str) -> None:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT library_id FROM libraries WHERE external_id = ? AND is_active = 1;",
                (external_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Active library not found: {external_id!r}")

            library_id = int(row["library_id"])
            conn.execute(
                "UPDATE libraries SET paired_control_library_id = NULL "
                "WHERE paired_control_library_id = ?;",
                (library_id,),
            )
            conn.execute(
                "UPDATE libraries SET is_active = 0 WHERE library_id = ?;",
                (library_id,),
            )

    def swap_compacted_chunks(
        self,
        old_chunk_ids: list[int],
        new_chunk_filename: str,
        new_chunk_meta: dict[str, Any],
    ) -> int:
        if not old_chunk_ids:
            raise ValueError("old_chunk_ids must be non-empty")
        unique_old = [int(c) for c in dict.fromkeys(old_chunk_ids)]
        if len(unique_old) != len(old_chunk_ids):
            raise ValueError("duplicate chunk_id in old_chunk_ids")
        if not new_chunk_filename:
            raise ValueError("new_chunk_filename must be non-empty")

        new_library_ids = [int(x) for x in new_chunk_meta["library_ids"]]
        if len(set(new_library_ids)) != len(new_library_ids):
            raise ValueError("duplicate library_id in new_chunk_meta['library_ids']")
        n_libraries = int(new_chunk_meta.get("n_libraries", len(new_library_ids)))
        if n_libraries != len(new_library_ids):
            raise ValueError(
                f"new_chunk_meta n_libraries ({n_libraries}) != len(library_ids) ({len(new_library_ids)})"
            )
        checksum_hex = _format_checksum_xxh64(new_chunk_meta["checksum_xxh64"])
        now = _utc_now_iso()

        new_k = int(new_chunk_meta["k"])

        with self._transaction() as conn:
            placeholders = ", ".join("?" for _ in unique_old)
            existing = conn.execute(
                f"SELECT chunk_id, k, is_active FROM chunks WHERE chunk_id IN ({placeholders});",
                unique_old,
            ).fetchall()
            if len(existing) != len(unique_old):
                found = {int(r["chunk_id"]) for r in existing}
                missing = [cid for cid in unique_old if cid not in found]
                raise ValueError(f"Unknown chunk_id(s) in swap_compacted_chunks: {missing}")
            inactive = [int(r["chunk_id"]) for r in existing if int(r["is_active"]) != 1]
            if inactive:
                raise ValueError(f"Inactive chunk_id(s) cannot be compacted: {inactive}")
            mismatched_k = [int(r["chunk_id"]) for r in existing if int(r["k"]) != new_k]
            if mismatched_k:
                raise ValueError(
                    f"Chunk k mismatch in swap_compacted_chunks: chunks {mismatched_k} do not match k={new_k}"
                )

            lib_rows = conn.execute(
                f"""
                SELECT cl.library_id, l.is_active
                FROM chunk_libraries cl
                JOIN libraries l ON cl.library_id = l.library_id
                WHERE cl.chunk_id IN ({placeholders});
                """,
                unique_old,
            ).fetchall()
            old_lib_ids = {int(r["library_id"]) for r in lib_rows}
            active_old_lib_ids = {
                int(r["library_id"]) for r in lib_rows if int(r["is_active"]) == 1
            }
            new_lib_set = set(new_library_ids)
            missing_active = sorted(active_old_lib_ids - new_lib_set)
            if missing_active:
                raise ValueError(
                    f"swap_compacted_chunks cannot drop active library_id(s): {missing_active}"
                )
            foreign_libs = sorted(new_lib_set - old_lib_ids)
            if foreign_libs:
                raise ValueError(
                    f"swap_compacted_chunks cannot include library_id(s) outside old_chunk_ids: {foreign_libs}"
                )

            conn.execute(
                f"UPDATE chunks SET is_active = 0 WHERE chunk_id IN ({placeholders});",
                unique_old,
            )

            cur = conn.execute(
                """
                INSERT INTO chunks (
                    filename, k, n_libraries, n_kmers, n_postings, file_bytes,
                    checksum_xxh64, is_active, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?);
                """,
                (
                    new_chunk_filename,
                    int(new_chunk_meta["k"]),
                    n_libraries,
                    int(new_chunk_meta["n_kmers"]),
                    int(new_chunk_meta["n_postings"]),
                    int(new_chunk_meta["file_bytes"]),
                    checksum_hex,
                    now,
                ),
            )
            new_chunk_id = int(cur.lastrowid)

            conn.executemany(
                "INSERT INTO chunk_libraries (chunk_id, local_lib_idx, library_id) VALUES (?, ?, ?);",
                [
                    (new_chunk_id, local_idx, lib_id)
                    for local_idx, lib_id in enumerate(new_library_ids)
                ],
            )
            return new_chunk_id

    def summary(self) -> dict[str, Any]:
        conn = self._conn
        n_studies = int(conn.execute("SELECT COUNT(*) FROM studies;").fetchone()[0])
        n_active_libraries = int(
            conn.execute("SELECT COUNT(*) FROM libraries WHERE is_active = 1;").fetchone()[0]
        )
        n_inactive_libraries = int(
            conn.execute("SELECT COUNT(*) FROM libraries WHERE is_active = 0;").fetchone()[0]
        )
        chunk_agg = conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN is_active = 1 THEN 1 ELSE 0 END), 0) AS n_active,
                COALESCE(SUM(CASE WHEN is_active = 0 THEN 1 ELSE 0 END), 0) AS n_inactive,
                COALESCE(SUM(CASE WHEN is_active = 1 THEN file_bytes ELSE 0 END), 0) AS active_bytes,
                COALESCE(SUM(CASE WHEN is_active = 1 THEN n_postings ELSE 0 END), 0) AS active_postings
            FROM chunks;
            """
        ).fetchone()
        total_effective_reads = int(
            conn.execute(
                """
                SELECT COALESCE(SUM(q.effective_reads), 0)
                FROM libraries l
                JOIN library_qc q ON l.library_id = q.library_id
                WHERE l.is_active = 1;
                """
            ).fetchone()[0]
        )
        assay_rows = conn.execute(
            "SELECT assay_type, COUNT(*) AS cnt FROM libraries "
            "WHERE is_active = 1 GROUP BY assay_type ORDER BY assay_type ASC;"
        ).fetchall()
        layout_rows = conn.execute(
            "SELECT COALESCE(library_layout, 'unknown') AS lay, COUNT(*) AS cnt FROM libraries "
            "WHERE is_active = 1 GROUP BY lay ORDER BY lay ASC;"
        ).fetchall()
        flavor_rows = conn.execute(
            "SELECT flavor, COUNT(*) AS cnt FROM libraries "
            "WHERE is_active = 1 GROUP BY flavor ORDER BY flavor ASC;"
        ).fetchall()
        species_rows = conn.execute(
            "SELECT COALESCE(species, 'unknown') AS sp, COUNT(*) AS cnt FROM libraries "
            "WHERE is_active = 1 GROUP BY sp ORDER BY sp ASC;"
        ).fetchall()

        return {
            "n_studies": n_studies,
            "n_active_libraries": n_active_libraries,
            "n_inactive_libraries": n_inactive_libraries,
            "n_active_chunks": int(chunk_agg["n_active"]),
            "n_inactive_chunks": int(chunk_agg["n_inactive"]),
            "total_chunk_bytes": int(chunk_agg["active_bytes"]),
            "total_postings": int(chunk_agg["active_postings"]),
            "total_effective_reads": total_effective_reads,
            "assays": {str(r["assay_type"]): int(r["cnt"]) for r in assay_rows},
            "layouts": {str(r["lay"]): int(r["cnt"]) for r in layout_rows},
            "flavors": {str(r["flavor"]): int(r["cnt"]) for r in flavor_rows},
            "species": {str(r["sp"]): int(r["cnt"]) for r in species_rows},
        }
