"""Database configuration (`nasca.toml`) and initialization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib

import tomli_w

from nasca._core import DEFAULT_K, MAX_K, MIN_K
from nasca.catalog import Catalog

FORMAT_VERSION = 1
DEFAULT_CHUNK_TARGET_LIBRARIES = 128
MAX_CHUNK_LIBRARIES = 65535


@dataclass(frozen=True)
class NascaConfig:
    """Immutable Nasca database configuration stored in `<db_path>/nasca.toml`."""

    format_version: int
    k: int
    chunk_target_libraries: int


def _validate_int_range(value: int, name: str, min_val: int, max_val: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < min_val or value > max_val:
        raise ValueError(f"{name}={value} out of valid range [{min_val}, {max_val}]")
    return value


def init_db(
    db_path: Path | str,
    k: int = DEFAULT_K,
    chunk_target_libraries: int = DEFAULT_CHUNK_TARGET_LIBRARIES,
) -> NascaConfig:
    """Initialize a new self-contained Nasca database directory."""
    _validate_int_range(k, "k", MIN_K, MAX_K)
    _validate_int_range(
        chunk_target_libraries, "chunk_target_libraries", 1, MAX_CHUNK_LIBRARIES
    )

    root = Path(db_path)
    if root.exists():
        if not root.is_dir():
            raise FileExistsError(f"Database path exists and is not a directory: {root}")
        if any(root.iterdir()):
            raise FileExistsError(
                f"Cannot initialize database in non-empty directory: {root}"
            )
    else:
        root.mkdir(parents=True, exist_ok=True)

    (root / "chunks").mkdir(exist_ok=True)

    with Catalog(root):
        pass

    config = NascaConfig(
        format_version=FORMAT_VERSION,
        k=k,
        chunk_target_libraries=chunk_target_libraries,
    )
    toml_payload = {
        "format_version": config.format_version,
        "k": config.k,
        "chunk_target_libraries": config.chunk_target_libraries,
    }
    (root / "nasca.toml").write_text(tomli_w.dumps(toml_payload), encoding="utf-8")

    return config


def load_config(db_path: Path | str) -> NascaConfig:
    """Load and validate `<db_path>/nasca.toml`."""
    root = Path(db_path)
    toml_path = root / "nasca.toml"
    if not toml_path.is_file():
        raise FileNotFoundError(f"Missing nasca.toml in database directory: {root}")

    with toml_path.open("rb") as fh:
        raw = tomllib.load(fh)

    try:
        format_version = raw["format_version"]
        k = raw["k"]
        chunk_target_libraries = raw["chunk_target_libraries"]
    except KeyError as exc:
        raise ValueError(f"Malformed nasca.toml missing key {exc}") from exc

    _validate_int_range(format_version, "format_version", FORMAT_VERSION, FORMAT_VERSION)
    _validate_int_range(k, "k", MIN_K, MAX_K)
    _validate_int_range(
        chunk_target_libraries, "chunk_target_libraries", 1, MAX_CHUNK_LIBRARIES
    )

    return NascaConfig(
        format_version=format_version,
        k=k,
        chunk_target_libraries=chunk_target_libraries,
    )
