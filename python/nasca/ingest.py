"""Ingestion (TSV manifests & standalone libraries) and chunk compaction workflows."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Any, Iterable, Iterator

from nasca._core import (
    MAX_TOTAL_UMI_LEN,
    compact_chunks,
    count_library_fastqs,
    flavor_defaults,
    verify_chunk,
    write_chunk,
)
from nasca.catalog import (
    Catalog,
    _clean_cell,
    _is_control_library,
    _normalize_layout,
    _parse_optional_int,
    _resolve_external_id,
    _resolve_study_accession,
    _validate_taxonomy_id,
    validate_pairing_link,
)
from nasca.config import MAX_CHUNK_LIBRARIES, load_config

_ASSAY_LAYOUT_TO_FLAVOR: dict[tuple[str, str], str] = {
    ("csrna-seq", "SINGLE"): "csrna_se",
    ("csrna-seq_input", "SINGLE"): "csrna_input_se",
    ("csrna-seq", "PAIRED"): "csrna_pe_r1",
    ("csrna-seq_input", "PAIRED"): "csrna_input_pe_r1",
    ("csrna_se", "SINGLE"): "csrna_se",
    ("csrna_input_se", "SINGLE"): "csrna_input_se",
    ("csrna_pe_r1", "PAIRED"): "csrna_pe_r1",
    ("csrna_input_pe_r1", "PAIRED"): "csrna_input_pe_r1",
    ("gro-cap", "SINGLE"): "grocap_se",
    ("gro-cap", "PAIRED"): "grocap_pe_r1",
    ("gro-cap_tap-minus", "SINGLE"): "grocap_tap_minus_se",
    ("gro-cap_tap_minus", "SINGLE"): "grocap_tap_minus_se",
    ("tap-minus", "SINGLE"): "grocap_tap_minus_se",
    ("tap_minus", "SINGLE"): "grocap_tap_minus_se",
    ("gro-cap_tap-minus", "PAIRED"): "grocap_tap_minus_pe_r1",
    ("gro-cap_tap_minus", "PAIRED"): "grocap_tap_minus_pe_r1",
    ("tap-minus", "PAIRED"): "grocap_tap_minus_pe_r1",
    ("tap_minus", "PAIRED"): "grocap_tap_minus_pe_r1",
    ("grocap_se", "SINGLE"): "grocap_se",
    ("grocap_tap_minus_se", "SINGLE"): "grocap_tap_minus_se",
    ("grocap_pe_r1", "PAIRED"): "grocap_pe_r1",
    ("grocap_tap_minus_pe_r1", "PAIRED"): "grocap_tap_minus_pe_r1",
    ("grocap_pe_r2", "PAIRED"): "grocap_pe_r2",
    ("grocap_tap_minus_pe_r2", "PAIRED"): "grocap_tap_minus_pe_r2",
    ("pro-cap", "SINGLE"): "procap_se",
    ("pro-cap", "PAIRED"): "procap_pe_r2",
    ("pro-cap_tap-minus", "SINGLE"): "procap_tap_minus_se",
    ("pro-cap_tap_minus", "SINGLE"): "procap_tap_minus_se",
    ("pro-cap_tap-minus", "PAIRED"): "procap_tap_minus_pe_r2",
    ("pro-cap_tap_minus", "PAIRED"): "procap_tap_minus_pe_r2",
    ("procap_se", "SINGLE"): "procap_se",
    ("procap_tap_minus_se", "SINGLE"): "procap_tap_minus_se",
    ("procap_pe_r1", "PAIRED"): "procap_pe_r1",
    ("procap_tap_minus_pe_r1", "PAIRED"): "procap_tap_minus_pe_r1",
    ("procap_pe_r2", "PAIRED"): "procap_pe_r2",
    ("procap_tap_minus_pe_r2", "PAIRED"): "procap_tap_minus_pe_r2",
}

VALID_UMI_DEDUP_MODES: tuple[str, str] = ("directional", "exact")

_MATE_ALIASES: dict[str, str] = {
    "R1": "R1",
    "1": "R1",
    "R2": "R2",
    "2": "R2",
}

_MATE_R1_RE = re.compile(
    r"(?i)(?:^|[._-])(?:r1|1)(?=(?:[._-]001)?\.(?:fastq|fq)(?:\.gz)?$)"
)
_MATE_R2_RE = re.compile(
    r"(?i)(?:^|[._-])(?:r2|2)(?=(?:[._-]001)?\.(?:fastq|fq)(?:\.gz)?$)"
)

_DIRECT_LIBRARY_METADATA_KEYS = frozenset(
    {
        "sample_title",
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
    }
)

_CONSUMED_MANIFEST_COLUMNS = frozenset(
    {
        "study_gse",
        "study_accession",
        "study_srp",
        "bioproject",
        "pmid",
        "doi",
        "study_title",
        "external_id",
        "gsm",
        "run_accession",
        "mate_run_accession",
        "srr",
        "assay_type",
        "flavor",
        "umi_len",
        "umi_3p_len",
        "umi_dedup",
        "fastq_file",
        "fastq_path",
        "fastq_bytes",
        "fastq_md5",
        "fastq_url",
        "fastq_fallback_url",
        "mate_fastq_file",
        "mate_fastq_path",
        "mate_fastq_bytes",
        "mate_fastq_md5",
        "mate_fastq_url",
        "mate_fastq_fallback_url",
        "mate",
        "mouse_strain",
        "paired_sample_external_id",
        "paired_sample_gsm",
        "paired_sample_srr",
        *_DIRECT_LIBRARY_METADATA_KEYS,
    }
)


@dataclass(frozen=True)
class _ManifestLibrary:
    external_id: str
    study_accession: str
    study_meta: dict[str, str | None]
    assay_type: str
    flavor: str
    umi_len: int
    umi_3p_len: int
    umi_dedup: str
    library_meta: dict[str, Any]
    extra_meta: dict[str, Any]
    files: list[dict[str, Any]]
    fastq_paths: list[Path]
    mate_fastq_paths: list[Path] | None
    paired_sample_gsm: str | None
    paired_sample_srr: str | None


def _first_nonempty(rows: list[dict[str, str]], *keys: str) -> str | None:
    for key in keys:
        for row in rows:
            val = _clean_cell(row.get(key))
            if val is not None:
                return val
    return None


def _normalize_mate(raw: str | None) -> str | None:
    cleaned = _clean_cell(raw)
    if cleaned is None:
        return None
    normalized = _MATE_ALIASES.get(cleaned.upper())
    if normalized is None:
        raise ValueError(f"Unsupported mate={raw!r}; expected R1 or R2")
    return normalized


def _detect_mate_from_filename(entry: str) -> str | None:
    name = entry.strip().rstrip("/").rsplit("/", 1)[-1]
    if not name:
        return None
    if _MATE_R1_RE.search(name):
        return "R1"
    if _MATE_R2_RE.search(name):
        return "R2"
    return None


def _select_mate_index(entries: list[str], mate: str) -> int:
    norm_mate = _normalize_mate(mate)
    if norm_mate is None:
        raise ValueError(f"Invalid target mate: {mate!r}")
    if not entries:
        raise ValueError("Cannot select mate from an empty file list")

    if len(entries) == 1:
        detected = _detect_mate_from_filename(entries[0])
        if detected is not None and detected != norm_mate:
            raise ValueError(
                f"FASTQ entry {entries[0]!r} appears to be mate {detected}, "
                f"expected {norm_mate}"
            )
        return 0

    detected = [_detect_mate_from_filename(e) for e in entries]
    matches = [i for i, mate_tag in enumerate(detected) if mate_tag == norm_mate]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous mate {norm_mate} entries in multi-mate list: {entries!r}"
        )
    if len(entries) == 2 and all(mate_tag is None for mate_tag in detected):
        return 0 if norm_mate == "R1" else 1
    raise ValueError(
        f"Cannot identify mate {norm_mate} among {len(entries)} entries: {entries!r}"
    )


def _select_parallel_field(raw: str | None, idx: int, expected_len: int) -> str | None:
    cleaned = _clean_cell(raw)
    if cleaned is None:
        return None
    parts = [p.strip() for p in cleaned.split(";")]
    if len(parts) != expected_len:
        raise ValueError(
            f"Semicolon-delimited metadata length mismatch: got {len(parts)} part(s), "
            f"expected {expected_len} ({raw!r})"
        )
    val = parts[idx]
    return val if val else None


def _validate_min_count(min_count: int) -> int:
    if isinstance(min_count, bool) or not isinstance(min_count, int) or min_count < 1:
        raise ValueError(f"min_count must be an integer >= 1, got {min_count!r}")
    return min_count


def _parse_optional_umi_len(
    raw: Any,
    field: str = "umi_len",
    external_id: str | None = None,
) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    val = _parse_optional_int(raw, field, external_id)
    if val is None:
        return None
    if val < 0 or val > MAX_TOTAL_UMI_LEN:
        ctx = f" on {external_id!r}" if external_id is not None else ""
        raise ValueError(
            f"{field}{ctx} must be in 0..={MAX_TOTAL_UMI_LEN}, got {val}"
        )
    return val


def _validate_umi_pair(
    umi_len: int,
    umi_3p_len: int,
    external_id: str | None = None,
    layout: str | None = None,
) -> None:
    if umi_len + umi_3p_len > MAX_TOTAL_UMI_LEN:
        ctx = f" on {external_id!r}" if external_id is not None else ""
        raise ValueError(
            f"Combined UMI length umi_len ({umi_len}) + umi_3p_len ({umi_3p_len}){ctx} "
            f"exceeds maximum {MAX_TOTAL_UMI_LEN}"
        )
    if layout == "SINGLE" and umi_3p_len > 0:
        ctx = f" on {external_id!r}" if external_id is not None else ""
        raise ValueError(
            f"umi_3p_len={umi_3p_len}{ctx} requires a paired-end library layout, got SINGLE"
        )


def _normalize_umi_dedup(
    raw: Any,
    external_id: str | None = None,
) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        ctx = f" on {external_id!r}" if external_id is not None else ""
        raise ValueError(f"umi_dedup{ctx} must be a string, got {type(raw).__name__}")
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    if cleaned not in VALID_UMI_DEDUP_MODES:
        ctx = f" on {external_id!r}" if external_id is not None else ""
        raise ValueError(
            f"Unsupported umi_dedup={raw!r}{ctx}; expected one of {VALID_UMI_DEDUP_MODES}"
        )
    return cleaned


def _resolve_umi_from_defaults(
    u5: int | None,
    u3: int | None,
    dedup: str | None,
    fdefaults: dict[str, Any],
    external_id: str,
    layout: str,
) -> tuple[int, int, str]:
    resolved_u5 = (
        u5
        if u5 is not None
        else _parse_optional_umi_len(fdefaults["umi_len"], "umi_len", external_id)
    )
    resolved_u3 = (
        u3
        if u3 is not None
        else _parse_optional_umi_len(fdefaults["umi_3p_len"], "umi_3p_len", external_id)
    )
    resolved_dedup = (
        dedup
        if dedup is not None
        else _normalize_umi_dedup(fdefaults["umi_dedup"], external_id)
    )
    if resolved_u5 is None or resolved_u3 is None or resolved_dedup is None:
        raise ValueError(
            f"Incomplete UMI defaults from flavor_defaults({fdefaults.get('flavor')!r})"
        )
    _validate_umi_pair(resolved_u5, resolved_u3, external_id, layout=layout)
    return resolved_u5, resolved_u3, resolved_dedup


def _umi_config_matches(
    existing: dict[str, Any],
    umi_len: int,
    umi_3p_len: int,
    umi_dedup: str,
) -> bool:
    existing_u5 = int(existing.get("umi_len") or 0)
    existing_extra = existing.get("extra_meta") or {}
    existing_u3 = int(existing_extra.get("umi_3p_len") or 0)
    if (existing_u5, existing_u3) != (umi_len, umi_3p_len):
        return False
    if umi_len > 0 or umi_3p_len > 0:
        existing_dedup = (_clean_cell(existing_extra.get("umi_dedup")) or "directional").lower()
        if existing_dedup != umi_dedup.lower():
            return False
    return True


def _attach_umi_extra_meta(
    extra_meta: dict[str, Any],
    umi_len: int,
    umi_3p_len: int,
    umi_dedup: str,
) -> dict[str, Any]:
    out = dict(extra_meta)
    out.pop("umi_3p_len", None)
    out.pop("umi_dedup", None)
    if umi_3p_len > 0:
        out["umi_3p_len"] = int(umi_3p_len)
    if umi_len > 0 or umi_3p_len > 0:
        out["umi_dedup"] = umi_dedup
    return out


def _resolve_flavor(
    assay_type: str,
    flavor: str,
    library_layout: str | None = None,
    row_flavor: str | None = None,
) -> str:
    norm_layout = _normalize_layout(library_layout)
    chosen_explicit: str | None = None
    if flavor != "auto":
        chosen_explicit = flavor
    else:
        cleaned_row = _clean_cell(row_flavor)
        if cleaned_row is not None and cleaned_row.lower() != "auto":
            chosen_explicit = cleaned_row

    if chosen_explicit is not None:
        defaults = flavor_defaults(chosen_explicit)
        expected_layout = str(defaults["layout"])
        if norm_layout is not None and norm_layout != expected_layout:
            raise ValueError(
                f"Flavor {chosen_explicit!r} requires library_layout={expected_layout!r}, "
                f"got library_layout={norm_layout!r}"
            )
        return str(defaults["flavor"])

    effective_layout = norm_layout or "SINGLE"
    assay_key = assay_type.strip().lower()
    resolved = _ASSAY_LAYOUT_TO_FLAVOR.get((assay_key, effective_layout))
    if resolved is None:
        raise ValueError(
            f"Cannot auto-resolve flavor for assay_type={assay_type!r} "
            f"and library_layout={effective_layout!r}"
        )
    return resolved


def _resolve_fastq_path(raw_path: str, manifest_dir: Path, root_dir: Path | None) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    base = root_dir if root_dir is not None else manifest_dir
    return base / candidate


def _md5_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "md5").hexdigest()


def _files_match(existing_files: list[dict[str, Any]], incoming_files: list[dict[str, Any]]) -> bool:
    if len(existing_files) != len(incoming_files):
        return False
    existing_mates = [_normalize_mate(f.get("mate")) or "R1" for f in existing_files]
    incoming_mates = [_normalize_mate(f.get("mate")) or "R1" for f in incoming_files]
    existing_md5s = [
        m.lower() if (m := _clean_cell(f.get("fastq_md5"))) is not None else None
        for f in existing_files
    ]
    incoming_md5s = [
        m.lower() if (m := _clean_cell(f.get("fastq_md5"))) is not None else None
        for f in incoming_files
    ]
    if all(m is not None for m in existing_md5s) and all(m is not None for m in incoming_md5s):
        return sorted(
            (mate, m) for mate, m in zip(existing_mates, existing_md5s) if m is not None
        ) == sorted(
            (mate, m) for mate, m in zip(incoming_mates, incoming_md5s) if m is not None
        )
    existing_sig = sorted(
        (mate, m or "", str(Path(f["fastq_path"]).resolve()))
        for f, mate, m in zip(existing_files, existing_mates, existing_md5s)
    )
    incoming_sig = sorted(
        (mate, m or "", str(Path(f["fastq_path"]).resolve()))
        for f, mate, m in zip(incoming_files, incoming_mates, incoming_md5s)
    )
    return existing_sig == incoming_sig


def _parse_manifest(
    manifest_path: Path,
    root_dir: Path | None,
    flavor: str,
    umi_len: int | None = None,
    umi_3p_len: int | None = None,
    umi_dedup: str | None = None,
) -> tuple[list[_ManifestLibrary], dict[str, str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    explicit_u5 = _parse_optional_umi_len(umi_len, "umi_len")
    explicit_u3 = _parse_optional_umi_len(umi_3p_len, "umi_3p_len")
    explicit_dedup = _normalize_umi_dedup(umi_dedup)
    if explicit_u5 is not None and explicit_u3 is not None:
        _validate_umi_pair(explicit_u5, explicit_u3)

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"Empty or malformed TSV manifest: {manifest_path}")
        fieldnames = list(reader.fieldnames)
        grouped_rows: dict[str, list[dict[str, str]]] = {}
        srr_to_ext_id: dict[str, str] = {}

        for line_no, row in enumerate(reader, start=2):
            external_id = _resolve_external_id(row)
            if external_id is None:
                raise ValueError(
                    f"Manifest row {line_no} in {manifest_path} missing 'external_id' "
                    f"(and missing both 'gsm' and 'srr')"
                )
            for run_key in ("run_accession", "mate_run_accession", "srr"):
                run_acc = _clean_cell(row.get(run_key))
                if run_acc is not None:
                    prev = srr_to_ext_id.get(run_acc)
                    if prev is not None and prev != external_id:
                        raise ValueError(
                            f"Run accession {run_acc!r} mapped to multiple libraries: "
                            f"{prev!r} and {external_id!r}"
                        )
                    srr_to_ext_id[run_acc] = external_id
            grouped_rows.setdefault(external_id, []).append(row)

    libraries: list[_ManifestLibrary] = []
    manifest_dir = manifest_path.parent

    for external_id, rows in grouped_rows.items():
        assay_values = {v for r in rows if (v := _clean_cell(r.get("assay_type"))) is not None}
        if len(assay_values) != 1:
            raise ValueError(
                f"Library {external_id!r} must have exactly one non-empty assay_type, got {sorted(assay_values)}"
            )
        assay_type = next(iter(assay_values))

        row_flavor_values = {
            v for r in rows if (v := _clean_cell(r.get("flavor"))) is not None
        }
        if len(row_flavor_values) > 1:
            raise ValueError(
                f"Library {external_id!r} has conflicting flavor values: "
                f"{sorted(row_flavor_values)}"
            )
        row_flavor = next(iter(row_flavor_values), None)

        row_u5_vals = {
            val
            for r in rows
            if (val := _parse_optional_umi_len(r.get("umi_len"), "umi_len", external_id))
            is not None
        }
        if len(row_u5_vals) > 1:
            raise ValueError(
                f"Library {external_id!r} has conflicting umi_len values: {sorted(row_u5_vals)}"
            )
        row_u3_vals = {
            val
            for r in rows
            if (val := _parse_optional_umi_len(r.get("umi_3p_len"), "umi_3p_len", external_id))
            is not None
        }
        if len(row_u3_vals) > 1:
            raise ValueError(
                f"Library {external_id!r} has conflicting umi_3p_len values: {sorted(row_u3_vals)}"
            )
        row_dedup_vals = {
            val
            for r in rows
            if (val := _normalize_umi_dedup(r.get("umi_dedup"), external_id)) is not None
        }
        if len(row_dedup_vals) > 1:
            raise ValueError(
                f"Library {external_id!r} has conflicting umi_dedup values: {sorted(row_dedup_vals)}"
            )

        candidate_u5 = explicit_u5 if explicit_u5 is not None else next(iter(row_u5_vals), None)
        candidate_u3 = explicit_u3 if explicit_u3 is not None else next(iter(row_u3_vals), None)
        candidate_dedup = (
            explicit_dedup
            if explicit_dedup is not None
            else next(iter(row_dedup_vals), None)
        )

        layout_values = {
            norm
            for r in rows
            if (norm := _normalize_layout(r.get("library_layout"))) is not None
        }
        if len(layout_values) > 1:
            raise ValueError(
                f"Library {external_id!r} has conflicting library_layout values: "
                f"{sorted(layout_values)}"
            )
        norm_layout = next(iter(layout_values), None)
        row_mates = [_normalize_mate(r.get("mate")) for r in rows]
        if norm_layout is None:
            has_paired_evidence = False
            for r, row_mate in zip(rows, row_mates):
                if row_mate == "R2" or _clean_cell(r.get("mate_fastq_path")) is not None:
                    has_paired_evidence = True
                    break
                raw_fq = _clean_cell(r.get("fastq_path"))
                if raw_fq is not None and len([p.strip() for p in raw_fq.split(";") if p.strip()]) > 1:
                    has_paired_evidence = True
                    break
            if has_paired_evidence:
                norm_layout = "PAIRED"

        resolved_flavor = _resolve_flavor(
            assay_type,
            flavor,
            library_layout=norm_layout,
            row_flavor=row_flavor,
        )
        fdefaults = flavor_defaults(resolved_flavor)
        effective_layout = norm_layout or str(fdefaults["layout"])
        resolved_u5, resolved_u3, resolved_dedup = _resolve_umi_from_defaults(
            candidate_u5,
            candidate_u3,
            candidate_dedup,
            fdefaults,
            external_id,
            effective_layout,
        )
        target_mate = str(fdefaults["tss_mate"])
        other_mate = "R2" if target_mate == "R1" else "R1"
        needs_paired_mate = effective_layout == "PAIRED" and resolved_u3 > 0

        study_accession = _resolve_study_accession(rows)
        study_meta = {
            "srp": _first_nonempty(rows, "study_srp"),
            "bioproject": _first_nonempty(rows, "bioproject"),
            "pmid": _first_nonempty(rows, "pmid"),
            "doi": _first_nonempty(rows, "doi"),
            "title": _first_nonempty(rows, "study_title"),
        }

        library_meta: dict[str, Any] = {
            "sample_title": _first_nonempty(rows, "sample_title"),
            "species": _first_nonempty(rows, "species"),
            "organism": _first_nonempty(rows, "organism"),
            "taxonomy_id": _validate_taxonomy_id(
                _first_nonempty(rows, "taxonomy_id"), external_id
            ),
            "cell_type": _first_nonempty(rows, "cell_type"),
            # Curated/submitted columns only — never fall back to enriched.* columns.
            "tissue": _first_nonempty(rows, "tissue"),
            "disease": _first_nonempty(rows, "disease"),
            "genetic_perturbation": _first_nonempty(rows, "genetic_perturbation"),
            "treatment": _first_nonempty(rows, "treatment"),
            "strain": _first_nonempty(rows, "mouse_strain", "strain"),
            "replicate": _first_nonempty(rows, "replicate"),
            "library_layout": effective_layout,
            "platform": _first_nonempty(rows, "platform"),
        }

        files: list[dict[str, Any]] = []
        fastq_paths: list[Path] = []
        mate_fastq_paths: list[Path] | None = [] if needs_paired_mate else None
        selected_rows: list[dict[str, str]] = []

        if needs_paired_mate and any(rm == other_mate for rm in row_mates):
            # Form 3: separate explicit mate=R1 and mate=R2 rows per lane/SRR.
            if any(rm is None for rm in row_mates):
                raise ValueError(
                    f"Library {external_id!r} mixes explicit mate rows with untagged rows "
                    f"for dual-mate UMI ingestion"
                )
            target_rows = [r for r, rm in zip(rows, row_mates) if rm == target_mate]
            companion_rows = [r for r, rm in zip(rows, row_mates) if rm == other_mate]
            if len(target_rows) != len(companion_rows) or not target_rows:
                raise ValueError(
                    f"Library {external_id!r} requires 1:1 {target_mate} and companion mate "
                    f"{other_mate} rows for umi_3p_len={resolved_u3}, got "
                    f"{len(target_rows)} {target_mate} vs {len(companion_rows)} {other_mate}"
                )

            target_srrs = [
                _clean_cell(r.get("run_accession")) or _clean_cell(r.get("srr"))
                for r in target_rows
            ]
            comp_srrs = [
                _clean_cell(r.get("run_accession")) or _clean_cell(r.get("srr"))
                for r in companion_rows
            ]
            if all(s is not None for s in target_srrs) and all(s is not None for s in comp_srrs):
                target_runs = [s for s in target_srrs if s is not None]
                comp_runs = [s for s in comp_srrs if s is not None]
                if len(set(target_runs)) != len(target_runs) or len(set(comp_runs)) != len(
                    comp_runs
                ):
                    raise ValueError(
                        f"Library {external_id!r} has duplicate SRR entries across mate rows"
                    )
                comp_by_srr = {s: (s, r) for s, r in zip(comp_runs, companion_rows)}
                comp_by_mate_ref: dict[str, tuple[str, dict[str, str]]] = {}
                for m_srr, m_row in zip(comp_runs, companion_rows):
                    m_ref = _clean_cell(m_row.get("mate_run_accession"))
                    if m_ref is not None:
                        if m_ref in comp_by_mate_ref:
                            raise ValueError(
                                f"Library {external_id!r} has duplicate mate_run_accession "
                                f"{m_ref!r} across companion mate {other_mate} rows"
                            )
                        comp_by_mate_ref[m_ref] = (m_srr, m_row)
                paired_row_tuples: list[tuple[dict[str, str], dict[str, str]]] = []
                used_comp_ids: set[int] = set()
                for t_row, srr in zip(target_rows, target_runs):
                    t_mate_ref = _clean_cell(t_row.get("mate_run_accession"))
                    match: tuple[str, dict[str, str]] | None = None
                    if t_mate_ref is not None:
                        match = comp_by_srr.get(t_mate_ref)
                        if match is None:
                            raise ValueError(
                                f"Library {external_id!r} run {srr!r} declares "
                                f"mate_run_accession={t_mate_ref!r}, which does not match any "
                                f"companion mate {other_mate} row for umi_3p_len={resolved_u3}"
                            )
                    else:
                        match = comp_by_srr.get(srr)
                        if match is None:
                            match = comp_by_mate_ref.get(srr)
                    if match is None:
                        raise ValueError(
                            f"Library {external_id!r} run {srr!r} is missing companion mate "
                            f"{other_mate} row for umi_3p_len={resolved_u3}"
                        )
                    m_srr, m_row = match
                    m_mate_ref = _clean_cell(m_row.get("mate_run_accession"))
                    if m_mate_ref is not None and m_mate_ref != srr:
                        raise ValueError(
                            f"Library {external_id!r} run {srr!r} has mismatched companion mate "
                            f"{other_mate} run {m_srr!r}: mate_run_accession={m_mate_ref!r} "
                            f"does not match {srr!r}"
                        )
                    if id(m_row) in used_comp_ids:
                        raise ValueError(
                            f"Library {external_id!r} run {srr!r} is missing companion mate "
                            f"{other_mate} row for umi_3p_len={resolved_u3} "
                            f"(companion run {m_srr!r} already paired)"
                        )
                    used_comp_ids.add(id(m_row))
                    paired_row_tuples.append((t_row, m_row))
            elif any(s is not None for s in target_srrs) or any(s is not None for s in comp_srrs):
                raise ValueError(
                    f"Library {external_id!r} has partially populated 'srr' values across "
                    f"explicit {target_mate}/{other_mate} mate rows; provide 'srr' on all rows or none"
                )
            else:
                paired_row_tuples = list(zip(target_rows, companion_rows))

            assert mate_fastq_paths is not None
            for t_row, m_row in paired_row_tuples:
                raw_t = _clean_cell(t_row.get("fastq_path"))
                raw_m = _clean_cell(m_row.get("fastq_path"))
                if raw_t is None or raw_m is None:
                    raise ValueError(f"Missing fastq_path for library {external_id!r}")
                t_path = _resolve_fastq_path(raw_t, manifest_dir, root_dir)
                m_path = _resolve_fastq_path(raw_m, manifest_dir, root_dir)
                if not t_path.is_file():
                    raise FileNotFoundError(f"FASTQ file not found for {external_id!r}: {t_path}")
                if not m_path.is_file():
                    raise FileNotFoundError(f"FASTQ file not found for {external_id!r}: {m_path}")
                t_run = _clean_cell(t_row.get("run_accession")) or _clean_cell(t_row.get("srr"))
                m_run = (
                    _clean_cell(m_row.get("run_accession"))
                    or _clean_cell(m_row.get("srr"))
                    or t_run
                )
                files.append(
                    {
                        "run_accession": t_run,
                        "mate": target_mate,
                        "fastq_path": str(t_path),
                        "fastq_bytes": _parse_optional_int(
                            _clean_cell(t_row.get("fastq_bytes")), "fastq_bytes", external_id
                        ),
                        "fastq_md5": _clean_cell(t_row.get("fastq_md5")),
                    }
                )
                files.append(
                    {
                        "run_accession": m_run,
                        "mate": other_mate,
                        "fastq_path": str(m_path),
                        "fastq_bytes": _parse_optional_int(
                            _clean_cell(m_row.get("fastq_bytes")), "fastq_bytes", external_id
                        ),
                        "fastq_md5": _clean_cell(m_row.get("fastq_md5")),
                    }
                )
                fastq_paths.append(t_path)
                mate_fastq_paths.append(m_path)
                selected_rows.append(t_row)
        else:
            for r, row_mate in zip(rows, row_mates):
                if row_mate is not None and row_mate != target_mate:
                    continue

                raw_fq = _clean_cell(r.get("fastq_path"))
                if raw_fq is None:
                    raise ValueError(f"Missing fastq_path for library {external_id!r}")

                fq_parts = [p.strip() for p in raw_fq.split(";") if p.strip()]
                if not fq_parts:
                    raise ValueError(f"Missing fastq_path for library {external_id!r}")

                chosen_mate_fq: str | None = None
                raw_mate_bytes: str | None = None
                mate_bytes_col = "mate_fastq_bytes"
                mate_md5: str | None = None

                if len(fq_parts) > 1:
                    if effective_layout != "PAIRED":
                        raise ValueError(
                            f"Library {external_id!r} has multi-mate fastq_path ({raw_fq!r}) "
                            f"with library_layout={effective_layout!r}; expected PAIRED"
                        )
                    mate_idx = _select_mate_index(fq_parts, target_mate)
                    chosen_fq = fq_parts[mate_idx]
                    raw_bytes = _select_parallel_field(
                        r.get("fastq_bytes"), mate_idx, len(fq_parts)
                    )
                    fq_md5 = _select_parallel_field(r.get("fastq_md5"), mate_idx, len(fq_parts))
                    if needs_paired_mate:
                        other_idx = _select_mate_index(fq_parts, other_mate)
                        chosen_mate_fq = fq_parts[other_idx]
                        raw_mate_bytes = _select_parallel_field(
                            r.get("fastq_bytes"), other_idx, len(fq_parts)
                        )
                        mate_bytes_col = "fastq_bytes"
                        mate_md5 = _select_parallel_field(
                            r.get("fastq_md5"), other_idx, len(fq_parts)
                        )
                else:
                    chosen_fq = fq_parts[0]
                    if effective_layout == "PAIRED" and row_mate is None:
                        detected = _detect_mate_from_filename(chosen_fq)
                        if detected is not None and detected != target_mate:
                            raise ValueError(
                                f"FASTQ {chosen_fq!r} for library {external_id!r} appears to be "
                                f"mate {detected}, expected {target_mate} for flavor={resolved_flavor!r}"
                            )
                    raw_bytes = _clean_cell(r.get("fastq_bytes"))
                    fq_md5 = _clean_cell(r.get("fastq_md5"))
                    if needs_paired_mate:
                        chosen_mate_fq = _clean_cell(r.get("mate_fastq_path"))
                        if chosen_mate_fq is None:
                            raise ValueError(
                                f"Library {external_id!r} requires companion mate {other_mate} "
                                f"FASTQ (mate_fastq_path, semicolon-delimited fastq_path, or "
                                f"mate={other_mate} row) when umi_3p_len={resolved_u3}"
                            )
                        detected_m = _detect_mate_from_filename(chosen_mate_fq)
                        if detected_m is not None and detected_m != other_mate:
                            raise ValueError(
                                f"Companion FASTQ {chosen_mate_fq!r} for library {external_id!r} "
                                f"appears to be mate {detected_m}, expected {other_mate}"
                            )
                        raw_mate_bytes = _clean_cell(r.get("mate_fastq_bytes"))
                        mate_md5 = _clean_cell(r.get("mate_fastq_md5"))

                fq_path = _resolve_fastq_path(chosen_fq, manifest_dir, root_dir)
                if not fq_path.is_file():
                    raise FileNotFoundError(f"FASTQ file not found for {external_id!r}: {fq_path}")
                fq_bytes = _parse_optional_int(raw_bytes, "fastq_bytes", external_id)
                row_run = _clean_cell(r.get("run_accession")) or _clean_cell(r.get("srr"))
                mate_run = _clean_cell(r.get("mate_run_accession")) or row_run
                files.append(
                    {
                        "run_accession": row_run,
                        "mate": target_mate,
                        "fastq_path": str(fq_path),
                        "fastq_bytes": fq_bytes,
                        "fastq_md5": fq_md5,
                    }
                )
                fastq_paths.append(fq_path)
                if needs_paired_mate:
                    assert chosen_mate_fq is not None and mate_fastq_paths is not None
                    m_path = _resolve_fastq_path(chosen_mate_fq, manifest_dir, root_dir)
                    if not m_path.is_file():
                        raise FileNotFoundError(
                            f"Companion FASTQ file not found for {external_id!r}: {m_path}"
                        )
                    m_bytes = _parse_optional_int(raw_mate_bytes, mate_bytes_col, external_id)
                    files.append(
                        {
                            "run_accession": mate_run,
                            "mate": other_mate,
                            "fastq_path": str(m_path),
                            "fastq_bytes": m_bytes,
                            "fastq_md5": mate_md5,
                        }
                    )
                    mate_fastq_paths.append(m_path)
                selected_rows.append(r)

        if not files:
            raise ValueError(
                f"Library {external_id!r} has no {target_mate} FASTQ entries "
                f"for flavor={resolved_flavor!r}"
            )

        extra_meta: dict[str, Any] = {}
        for col in fieldnames:
            if col in _CONSUMED_MANIFEST_COLUMNS:
                continue
            vals = list(
                dict.fromkeys(
                    v for r in selected_rows if (v := _clean_cell(r.get(col))) is not None
                )
            )
            if len(vals) == 1:
                extra_meta[col] = vals[0]
            elif len(vals) > 1:
                extra_meta[col] = vals
        extra_meta = _attach_umi_extra_meta(
            extra_meta, resolved_u5, resolved_u3, resolved_dedup
        )

        paired_gsm_vals = {
            v
            for r in rows
            for col in ("paired_sample_external_id", "paired_sample_gsm")
            if (v := _clean_cell(r.get(col))) is not None
        }
        if len(paired_gsm_vals) > 1:
            raise ValueError(
                f"Library {external_id!r} has conflicting paired_sample_gsm / "
                f"paired_sample_external_id values: {sorted(paired_gsm_vals)}"
            )
        paired_sample_gsm = next(iter(paired_gsm_vals), None)

        paired_srr_vals = {
            v for r in rows if (v := _clean_cell(r.get("paired_sample_srr"))) is not None
        }
        if len(paired_srr_vals) > 1:
            raise ValueError(
                f"Library {external_id!r} has conflicting paired_sample_srr values: "
                f"{sorted(paired_srr_vals)}"
            )
        paired_sample_srr = next(iter(paired_srr_vals), None)

        libraries.append(
            _ManifestLibrary(
                external_id=external_id,
                study_accession=study_accession,
                study_meta=study_meta,
                assay_type=assay_type,
                flavor=resolved_flavor,
                umi_len=resolved_u5,
                umi_3p_len=resolved_u3,
                umi_dedup=resolved_dedup,
                library_meta=library_meta,
                extra_meta=extra_meta,
                files=files,
                fastq_paths=fastq_paths,
                mate_fastq_paths=mate_fastq_paths,
                paired_sample_gsm=paired_sample_gsm,
                paired_sample_srr=paired_sample_srr,
            )
        )

    return libraries, srr_to_ext_id


def _count_libraries_parallel(
    items: list[_ManifestLibrary],
    k: int,
    adapter: str | None,
    min_count: int,
    threads: int | None,
) -> list[Any]:
    if threads is not None and (isinstance(threads, bool) or threads < 1):
        raise ValueError(f"threads must be >= 1, got {threads}")
    if not items:
        return []
    max_workers = min(len(items), threads) if threads is not None else min(len(items), 8)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(
                count_library_fastqs,
                [str(p) for p in item.fastq_paths],
                k,
                item.flavor,
                adapter,
                min_count,
                [str(p) for p in item.mate_fastq_paths]
                if item.mate_fastq_paths is not None
                else None,
                item.umi_len,
                item.umi_3p_len,
                item.umi_dedup,
            )
            for item in items
        ]
        return [fut.result() for fut in futures]


def _build_library_record(
    lib_id: int,
    external_id: str,
    study_accession: str,
    assay_type: str,
    flavor: str,
    adapter_seq: str,
    umi_len: int,
    library_meta: dict[str, Any],
    extra_meta: dict[str, Any],
    files: list[dict[str, Any]],
    qc: dict[str, Any],
) -> dict[str, Any]:
    return {
        "library_id": lib_id,
        "external_id": external_id,
        "study_accession": study_accession,
        "assay_type": assay_type,
        "flavor": flavor,
        "adapter_seq": adapter_seq,
        "umi_len": umi_len,
        **library_meta,
        "extra_meta": extra_meta,
        "files": files,
        "qc": qc,
    }


def _merge_study_meta(
    studies: dict[str, dict[str, Any]],
    study_accession: str,
    study_meta: dict[str, Any],
) -> None:
    existing = studies.get(study_accession)
    if existing is None:
        studies[study_accession] = dict(study_meta)
        return
    for key, val in study_meta.items():
        if existing.get(key) is None and val is not None:
            existing[key] = val


def _write_chunks_and_register(
    cat: Catalog,
    k: int,
    studies: dict[str, dict[str, Any]],
    chunk_windows: Iterable[tuple[list[tuple[int, Any]], list[dict[str, Any]]]],
    pairs: list[tuple[str, str]] | None = None,
    replace_existing: bool = False,
) -> tuple[list[int], list[str], int]:
    """Write `.nsc` chunk windows and register them atomically, unlinking partial files on error."""
    pending_paths: list[Path] = []
    chunks_payload: list[tuple[str, dict[str, Any], list[dict[str, Any]]]] = []
    chunk_filenames: list[str] = []
    try:
        for counted_pairs, records in chunk_windows:
            _, chunk_filename = cat.next_chunk_filename()
            chunk_path = cat.chunks_dir / chunk_filename
            pending_paths.append(chunk_path)
            chunk_meta = write_chunk(str(chunk_path), k, counted_pairs)
            del counted_pairs
            chunks_payload.append((chunk_filename, chunk_meta, records))
            chunk_filenames.append(chunk_filename)

        if not chunks_payload and not pairs:
            return [], [], 0

        chunk_ids, n_paired = cat.register_batch(
            studies=studies,
            chunks=chunks_payload,
            pairs=pairs,
            replace_existing=replace_existing,
        )
        return chunk_ids, chunk_filenames, n_paired
    except BaseException:
        for path in pending_paths:
            path.unlink(missing_ok=True)
        raise


def ingest_manifest(
    db_path: Path | str,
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
    """Ingest a tab-separated sample manifest into a Nasca database."""
    _validate_min_count(min_count)
    db_root = Path(db_path)
    manifest = Path(manifest_path)
    raw_root = Path(root_dir) if root_dir is not None else None
    config = load_config(db_root)

    parsed_libs, manifest_srr_to_ext = _parse_manifest(
        manifest,
        raw_root,
        flavor,
        umi_len=umi_len,
        umi_3p_len=umi_3p_len,
        umi_dedup=umi_dedup,
    )

    with Catalog(db_root) as cat:
        existing_by_ext = {
            lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)
        }

        to_ingest: list[_ManifestLibrary] = []
        skipped_libraries: list[str] = []

        for item in parsed_libs:
            existing = existing_by_ext.get(item.external_id)
            if existing is not None and not replace:
                existing_layout = _normalize_layout(existing.get("library_layout")) or "SINGLE"
                incoming_layout = (
                    _normalize_layout(item.library_meta.get("library_layout")) or "SINGLE"
                )
                if (
                    existing.get("flavor") == item.flavor
                    and existing_layout == incoming_layout
                    and _umi_config_matches(existing, item.umi_len, item.umi_3p_len, item.umi_dedup)
                    and _files_match(existing.get("files", []), item.files)
                ):
                    skipped_libraries.append(item.external_id)
                    continue
                raise ValueError(
                    f"Active library {item.external_id!r} already exists with different "
                    f"FASTQ files, flavor, library_layout, or UMI configuration; "
                    f"pass replace=True to replace"
                )
            to_ingest.append(item)

        if threads is not None and (isinstance(threads, bool) or threads < 1):
            raise ValueError(f"threads must be >= 1, got {threads}")

        # Build signal -> control pairings before committing so chunks + pairings are atomic.
        replacing_exts = {item.external_id for item in to_ingest} if replace else set()
        srr_to_ext: dict[str, str] = {}
        for ext_id, lib in existing_by_ext.items():
            if ext_id in replacing_exts:
                continue
            for file_rec in lib.get("files", []):
                run_acc = _clean_cell(file_rec.get("run_accession"))
                if run_acc is not None:
                    srr_to_ext.setdefault(run_acc, ext_id)
        srr_to_ext.update(manifest_srr_to_ext)

        to_ingest_exts = {item.external_id for item in to_ingest}
        active_ext_ids = set(existing_by_ext.keys()) | to_ingest_exts
        pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for item in parsed_libs:
            if _is_control_library(item.assay_type, item.flavor):
                continue
            ctrl_ext: str | None = None
            if item.paired_sample_gsm is not None:
                ctrl_ext = item.paired_sample_gsm
            elif item.paired_sample_srr is not None:
                ctrl_ext = srr_to_ext.get(item.paired_sample_srr)
            if ctrl_ext is None or ctrl_ext not in active_ext_ids:
                continue
            pair = (item.external_id, ctrl_ext)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            if (
                not replace
                and item.external_id not in to_ingest_exts
                and ctrl_ext not in to_ingest_exts
            ):
                existing_sig = existing_by_ext.get(item.external_id)
                existing_ctrl = existing_by_ext.get(ctrl_ext)
                if (
                    existing_sig is not None
                    and existing_ctrl is not None
                    and existing_sig.get("paired_control_library_id")
                    == int(existing_ctrl["library_id"])
                ):
                    continue
            pairs.append(pair)

        # Stream in windows of chunk_target_libraries so CountedLibrary buffers are released
        # after each chunk write while keeping catalog registration atomic via register_batch.
        studies: dict[str, dict[str, Any]] = {}
        ingested_libraries: list[str] = []
        chunk_size = config.chunk_target_libraries

        def _iter_manifest_windows() -> (
            Iterator[tuple[list[tuple[int, Any]], list[dict[str, Any]]]]
        ):
            for start in range(0, len(to_ingest), chunk_size):
                window_items = to_ingest[start : start + chunk_size]
                counted_window = _count_libraries_parallel(
                    window_items, config.k, adapter, min_count, threads
                )
                window_lib_ids = cat.reserve_library_ids(len(window_items))

                window_records: list[dict[str, Any]] = []
                for lib_id, item, counted in zip(window_lib_ids, window_items, counted_window):
                    _merge_study_meta(studies, item.study_accession, item.study_meta)
                    rec = _build_library_record(
                        lib_id=lib_id,
                        external_id=item.external_id,
                        study_accession=item.study_accession,
                        assay_type=item.assay_type,
                        flavor=item.flavor,
                        adapter_seq=counted.adapter_seq,
                        umi_len=int(counted.umi_len),
                        library_meta=item.library_meta,
                        extra_meta=item.extra_meta,
                        files=item.files,
                        qc=counted.qc_dict(),
                    )
                    window_records.append(rec)
                    ingested_libraries.append(item.external_id)

                yield list(zip(window_lib_ids, counted_window)), window_records
                del counted_window

        chunk_ids, _, n_paired = _write_chunks_and_register(
            cat=cat,
            k=config.k,
            studies=studies,
            chunk_windows=_iter_manifest_windows(),
            pairs=pairs,
            replace_existing=replace,
        )

    return {
        "ingested_libraries": ingested_libraries,
        "skipped_libraries": skipped_libraries,
        "n_ingested": len(ingested_libraries),
        "n_skipped": len(skipped_libraries),
        "chunk_ids": chunk_ids,
        "n_paired": n_paired,
    }


def index_library(
    db_path: Path | str,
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
    """Index a single private or standalone library from one or more FASTQ files."""
    ext_id = external_id.strip()
    if not ext_id:
        raise ValueError("external_id must be non-empty")
    if not fastq_paths:
        raise ValueError("fastq_paths must be non-empty")
    _validate_min_count(min_count)

    parsed_u5 = _parse_optional_umi_len(umi_len, "umi_len", ext_id)
    parsed_u3 = _parse_optional_umi_len(umi_3p_len, "umi_3p_len", ext_id)
    parsed_dedup = _normalize_umi_dedup(umi_dedup, ext_id)
    if parsed_u5 is not None and parsed_u3 is not None:
        _validate_umi_pair(parsed_u5, parsed_u3, ext_id)

    paths = [Path(p) for p in fastq_paths]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"FASTQ file not found: {p}")

    db_root = Path(db_path)
    config = load_config(db_root)

    meta_in = dict(metadata or {})
    norm_layout = _normalize_layout(meta_in.get("library_layout"))
    if norm_layout is None and mate_fastq_paths:
        norm_layout = "PAIRED"
    if "taxonomy_id" in meta_in:
        meta_in["taxonomy_id"] = _validate_taxonomy_id(meta_in["taxonomy_id"], ext_id)

    resolved_flavor = _resolve_flavor(assay_type, flavor, library_layout=norm_layout)
    fdefaults = flavor_defaults(resolved_flavor)
    flavor_layout = str(fdefaults["layout"])
    target_mate = str(fdefaults["tss_mate"])
    other_mate = "R2" if target_mate == "R1" else "R1"
    effective_layout = norm_layout or flavor_layout
    resolved_u5, resolved_u3, resolved_dedup = _resolve_umi_from_defaults(
        parsed_u5,
        parsed_u3,
        parsed_dedup,
        fdefaults,
        ext_id,
        effective_layout,
    )
    needs_paired_mate = effective_layout == "PAIRED" and resolved_u3 > 0

    if effective_layout == "PAIRED":
        for p in paths:
            detected = _detect_mate_from_filename(p.name)
            if detected is not None and detected != target_mate:
                raise ValueError(
                    f"FASTQ {p.name!r} appears to be mate {detected}, expected {target_mate} "
                    f"for flavor={resolved_flavor!r}"
                )
    elif flavor == "auto":
        detected_mates = [_detect_mate_from_filename(p.name) for p in paths]
        if {"R1", "R2"}.issubset(set(detected_mates)):
            raise ValueError(
                f"Mixed R1 and R2 FASTQ files are not allowed with auto-resolved "
                f"single-end flavor={resolved_flavor!r}; pass an explicit paired-end flavor "
                f"or library_layout='PAIRED' with only the TSS mate"
            )
        for p, detected in zip(paths, detected_mates):
            if detected == "R2":
                raise ValueError(
                    f"FASTQ {p.name!r} appears to be paired-end mate R2, which is not allowed "
                    f"with auto-resolved single-end flavor={resolved_flavor!r}; pass an explicit "
                    f"paired-end flavor or library_layout='PAIRED' with only the TSS mate"
                )

    mate_paths_resolved: list[Path] | None = None
    if needs_paired_mate:
        if not mate_fastq_paths:
            raise ValueError(
                f"mate_fastq_paths is required for paired-end flavor={resolved_flavor!r} "
                f"when umi_3p_len={resolved_u3}"
            )
        mate_paths_resolved = [Path(p) for p in mate_fastq_paths]
        if len(mate_paths_resolved) != len(paths):
            raise ValueError(
                f"mate_fastq_paths length ({len(mate_paths_resolved)}) must match "
                f"fastq_paths length ({len(paths)})"
            )
        for mp in mate_paths_resolved:
            if not mp.is_file():
                raise FileNotFoundError(f"Companion mate FASTQ file not found: {mp}")
            detected_m = _detect_mate_from_filename(mp.name)
            if detected_m is not None and detected_m != other_mate:
                raise ValueError(
                    f"Companion mate FASTQ {mp.name!r} appears to be mate {detected_m}, "
                    f"expected {other_mate} for flavor={resolved_flavor!r}"
                )
    elif mate_fastq_paths:
        raise ValueError(
            f"mate_fastq_paths is only supported for paired-end libraries with umi_3p_len > 0 "
            f"(got layout={effective_layout!r}, umi_3p_len={resolved_u3})"
        )

    incoming_files = [
        {
            "run_accession": None,
            "mate": target_mate,
            "fastq_path": str(p),
            "fastq_bytes": p.stat().st_size,
            "fastq_md5": _md5_file(p),
        }
        for p in paths
    ]
    if mate_paths_resolved is not None:
        incoming_files.extend(
            {
                "run_accession": None,
                "mate": other_mate,
                "fastq_path": str(mp),
                "fastq_bytes": mp.stat().st_size,
                "fastq_md5": _md5_file(mp),
            }
            for mp in mate_paths_resolved
        )

    with Catalog(db_root) as cat:
        existing_list = cat.query_libraries({"external_id": ext_id}, include_files=True)
        if existing_list and not replace:
            existing = existing_list[0]
            existing_layout = _normalize_layout(existing.get("library_layout")) or "SINGLE"
            if (
                existing.get("flavor") == resolved_flavor
                and existing_layout == effective_layout
                and _umi_config_matches(existing, resolved_u5, resolved_u3, resolved_dedup)
                and _files_match(existing.get("files", []), incoming_files)
            ):
                if paired_control_id is not None:
                    if (
                        isinstance(paired_control_id, str)
                        and paired_control_id.strip()
                        and paired_control_id.strip() != ext_id
                        and _is_control_library(assay_type, resolved_flavor)
                    ):
                        raise ValueError(
                            f"Cannot set paired_control_library_id on control library "
                            f"{ext_id!r} (assay_type={assay_type!r}, flavor={resolved_flavor!r})"
                        )
                    cat.resolve_paired_controls([(ext_id, paired_control_id)])
                return {
                    "library_id": int(existing["library_id"]),
                    "external_id": ext_id,
                    "chunk_id": None,
                    "chunk_filename": None,
                    "skipped": True,
                    "qc": cat.get_library_qc(int(existing["library_id"])),
                }
            raise ValueError(
                f"Active library {ext_id!r} already exists with different "
                f"FASTQ files, flavor, library_layout, or UMI configuration; "
                f"pass replace=True to replace"
            )

        paired_ctrl_lib_id: int | None = None
        if paired_control_id is not None:
            paired_ctrl_lib_id = validate_pairing_link(
                cat,
                source_external_id=ext_id,
                source_assay_type=assay_type,
                source_flavor=resolved_flavor,
                target_external_id=paired_control_id,
            )

        counted = count_library_fastqs(
            [str(p) for p in paths],
            config.k,
            resolved_flavor,
            adapter=adapter,
            min_count=min_count,
            mate_paths=(
                [str(mp) for mp in mate_paths_resolved]
                if mate_paths_resolved is not None
                else None
            ),
            umi_len=resolved_u5,
            umi_3p_len=resolved_u3,
            umi_dedup=resolved_dedup,
        )

        if "mouse_strain" in meta_in and "strain" not in meta_in:
            meta_in["strain"] = meta_in.pop("mouse_strain")
        library_meta = {
            key: meta_in.pop(key)
            for key in list(meta_in.keys())
            if key in _DIRECT_LIBRARY_METADATA_KEYS
        }
        library_meta["library_layout"] = effective_layout
        extra_meta = _attach_umi_extra_meta(
            meta_in, resolved_u5, resolved_u3, resolved_dedup
        )

        lib_id = cat.reserve_library_ids(1)[0]
        qc = counted.qc_dict()
        record = _build_library_record(
            lib_id=lib_id,
            external_id=ext_id,
            study_accession=study_accession,
            assay_type=assay_type,
            flavor=resolved_flavor,
            adapter_seq=counted.adapter_seq,
            umi_len=int(counted.umi_len),
            library_meta=library_meta,
            extra_meta=extra_meta,
            files=incoming_files,
            qc=qc,
        )
        if paired_ctrl_lib_id is not None:
            record["paired_control_library_id"] = paired_ctrl_lib_id

        chunk_ids, chunk_filenames, _ = _write_chunks_and_register(
            cat=cat,
            k=config.k,
            studies={study_accession: {}},
            chunk_windows=[([(lib_id, counted)], [record])],
            pairs=None,
            replace_existing=replace,
        )

    return {
        "library_id": lib_id,
        "external_id": ext_id,
        "chunk_id": chunk_ids[0],
        "chunk_filename": chunk_filenames[0],
        "skipped": False,
        "qc": qc,
    }


def _partition_chunks_for_compaction(
    target_chunks: list[dict[str, Any]],
    active_lib_id_set: set[int],
    max_libs: int,
) -> list[tuple[list[dict[str, Any]], list[int], bool]]:
    """Partition chunks into batches each having <= max_libs active libraries."""
    bins: list[tuple[list[dict[str, Any]], list[int], bool]] = []
    for chunk in target_chunks:
        c_libs = [int(lid) for lid in chunk["library_ids"]]
        c_active = [lid for lid in c_libs if lid in active_lib_id_set]
        c_has_inactive = len(c_active) < len(c_libs)
        if len(c_active) > max_libs:
            raise ValueError(
                f"Chunk {chunk['chunk_id']} contains {len(c_active)} active libraries, "
                f"exceeding MAX_CHUNK_LIBRARIES={max_libs}"
            )
        placed = False
        for idx, (b_chunks, b_active, b_has_inactive) in enumerate(bins):
            if len(b_active) + len(c_active) <= max_libs:
                b_chunks.append(chunk)
                b_active.extend(c_active)
                bins[idx] = (b_chunks, b_active, b_has_inactive or c_has_inactive)
                placed = True
                break
        if not placed:
            bins.append(([chunk], c_active, c_has_inactive))
    return bins


def compact_db(
    db_path: Path | str,
    chunk_ids: list[int] | None = None,
) -> dict[str, Any]:
    """Compact active `.nsc` chunks into sorted chunk(s), stripping soft-deleted libraries."""
    db_root = Path(db_path)
    config = load_config(db_root)

    with Catalog(db_root) as cat:
        active_chunks = cat.get_active_chunks()
        active_by_id = {int(c["chunk_id"]): c for c in active_chunks}

        if chunk_ids is not None:
            if not chunk_ids:
                raise ValueError("chunk_ids must be non-empty when specified")
            unique_ids = [int(cid) for cid in dict.fromkeys(chunk_ids)]
            if len(unique_ids) != len(chunk_ids):
                raise ValueError("duplicate chunk_id in chunk_ids")
            missing = [cid for cid in unique_ids if cid not in active_by_id]
            if missing:
                raise ValueError(f"Unknown or inactive chunk_id(s): {missing}")
            target_chunks = [active_by_id[cid] for cid in unique_ids]
        else:
            target_chunks = active_chunks

        if not target_chunks:
            return {
                "compacted": False,
                "old_chunk_ids": [],
                "new_chunk_id": None,
                "new_chunk_ids": [],
                "new_chunk_filename": None,
                "new_chunk_filenames": [],
                "removed_files": [],
                "active_library_ids": [],
            }

        active_lib_id_set = {int(lib["library_id"]) for lib in cat.query_libraries()}
        chunk_lib_ids = [int(lid) for c in target_chunks for lid in c["library_ids"]]
        target_active_lib_ids = [lid for lid in chunk_lib_ids if lid in active_lib_id_set]
        has_inactive = len(target_active_lib_ids) < len(chunk_lib_ids)

        old_chunk_ids = [int(c["chunk_id"]) for c in target_chunks]
        if chunk_ids is None and len(target_active_lib_ids) > MAX_CHUNK_LIBRARIES:
            candidate_batches = _partition_chunks_for_compaction(
                target_chunks, active_lib_id_set, MAX_CHUNK_LIBRARIES
            )
        else:
            if len(target_active_lib_ids) > MAX_CHUNK_LIBRARIES:
                raise ValueError(
                    f"Cannot compact {len(target_active_lib_ids)} active libraries into a single "
                    f"chunk (MAX_CHUNK_LIBRARIES={MAX_CHUNK_LIBRARIES})"
                )
            candidate_batches = [(target_chunks, target_active_lib_ids, has_inactive)]

        eligible_batches = [
            (b_chunks, b_active)
            for b_chunks, b_active, b_has_inactive in candidate_batches
            if len(b_chunks) >= 2 or b_has_inactive
        ]
        if not eligible_batches:
            return {
                "compacted": False,
                "old_chunk_ids": old_chunk_ids,
                "new_chunk_id": None,
                "new_chunk_ids": [],
                "new_chunk_filename": None,
                "new_chunk_filenames": [],
                "removed_files": [],
                "active_library_ids": target_active_lib_ids,
            }

        for b_chunks, _ in eligible_batches:
            for c in b_chunks:
                old_p = cat.chunks_dir / str(c["filename"])
                if not old_p.is_file():
                    raise FileNotFoundError(f"Chunk file missing on disk: {old_p}")

        compacted_old_chunk_ids: list[int] = []
        new_chunk_ids: list[int] = []
        new_filenames: list[str] = []
        removed_files: list[str] = []
        compacted_active_lib_ids: list[int] = []
        total_libraries = 0
        total_kmers = 0
        total_postings = 0
        total_file_bytes = 0

        for b_chunks, b_active in eligible_batches:
            b_old_ids = [int(c["chunk_id"]) for c in b_chunks]
            b_old_paths = [cat.chunks_dir / str(c["filename"]) for c in b_chunks]
            _, new_filename = cat.next_chunk_filename()
            new_path = cat.chunks_dir / new_filename
            try:
                new_meta = compact_chunks(
                    [str(p) for p in b_old_paths],
                    str(new_path),
                    b_active,
                    config.k,
                )
                verify_chunk(str(new_path))
                new_chunk_id = cat.swap_compacted_chunks(
                    old_chunk_ids=b_old_ids,
                    new_chunk_filename=new_filename,
                    new_chunk_meta=new_meta,
                )
            except BaseException:
                new_path.unlink(missing_ok=True)
                raise

            # Unlink superseded .nsc files only AFTER swap_compacted_chunks commits.
            for old_p in b_old_paths:
                if old_p.exists():
                    old_p.unlink()
                    removed_files.append(str(old_p))

            compacted_old_chunk_ids.extend(b_old_ids)
            new_chunk_ids.append(new_chunk_id)
            new_filenames.append(new_filename)
            compacted_active_lib_ids.extend(int(lid) for lid in new_meta["library_ids"])
            total_libraries += int(new_meta["n_libraries"])
            total_kmers += int(new_meta["n_kmers"])
            total_postings += int(new_meta["n_postings"])
            total_file_bytes += int(new_meta["file_bytes"])

    return {
        "compacted": True,
        "old_chunk_ids": compacted_old_chunk_ids,
        "new_chunk_id": new_chunk_ids[0] if len(new_chunk_ids) == 1 else None,
        "new_chunk_ids": new_chunk_ids,
        "new_chunk_filename": (
            new_filenames[0] if len(new_filenames) == 1 else ", ".join(new_filenames)
        ),
        "new_chunk_filenames": new_filenames,
        "removed_files": removed_files,
        "active_library_ids": compacted_active_lib_ids,
        "n_libraries": total_libraries,
        "n_kmers": total_kmers,
        "n_postings": total_postings,
        "file_bytes": total_file_bytes,
    }
