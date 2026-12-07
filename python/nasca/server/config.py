"""Configuration dataclasses and TOML loader for `nasca serve`."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import tomllib
from typing import Literal


KeyTier = Literal["collaborator", "admin"]


@dataclass
class ServerSettings:
    db_path: Path
    host: str = "127.0.0.1"
    port: int = 8765
    trust_cloudflare_headers: bool = True
    cors_origins: list[str] = field(default_factory=list)
    reload_check_interval_seconds: float = 5.0
    strip_extra_meta_keys: list[str] = field(default_factory=lambda: ["pull_ephemeral"])
    web_dir: Path | None = None
    serve_web: bool = True


@dataclass
class EngineConfig:
    interactive_threads: int = 4
    batch_threads: int = 4
    cache_blocks: int = 8
    max_concurrent_interactive: int = 4
    max_concurrent_batch: int = 1


@dataclass
class LimitsConfig:
    # Sync lane thresholds
    sync_max_loci: int = 500
    sync_max_total_bp: int = 200_000
    sync_max_profile_loci: int = 25
    sync_max_profile_bp: int = 15_000
    sync_timeout_seconds: float = 45.0
    # Anonymous hard caps
    max_loci: int = 10_000
    max_total_bp: int = 5_000_000
    max_profile_loci: int = 200
    max_profile_total_bp: int = 100_000
    # Collaborator / admin hard caps
    collaborator_max_loci: int = 20_000
    collaborator_max_total_bp: int = 10_000_000
    collaborator_max_profile_loci: int = 500
    collaborator_max_profile_total_bp: int = 250_000
    # Payload & async job caps
    max_request_bytes: int = 25 * 1024 * 1024
    max_response_bytes: int = 90 * 1024 * 1024
    max_queued_jobs: int = 16
    job_ttl_seconds: float = 900.0
    job_disk_quota_bytes: int = 2 * 1024 * 1024 * 1024
    job_dir: Path | None = None


@dataclass
class ApiKeyEntry:
    id: str
    sha256: str
    tier: KeyTier = "collaborator"


@dataclass
class AuthConfig:
    require_api_key: bool = False
    keys_file: Path | None = None
    api_keys: list[ApiKeyEntry] = field(default_factory=list)


@dataclass
class RateLimitConfig:
    anonymous_rpm: int = 60
    anonymous_batch_per_hour: int = 10
    collaborator_rpm: int = 240
    collaborator_batch_per_hour: int = 60


@dataclass
class GenomeConfig:
    fasta: Path
    mappability: Path | None = None
    annotations: Path | None = None


@dataclass
class ServerConfig:
    server: ServerSettings
    engine: EngineConfig = field(default_factory=EngineConfig)
    limits: LimitsConfig = field(default_factory=LimitsConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    genomes: dict[str, GenomeConfig] = field(default_factory=dict)


def _resolve_path(raw: str | Path, base_dir: Path) -> Path:
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


def resolve_web_dir(settings: ServerSettings) -> Path | None:
    """Resolve an optional built static frontend (SPA) directory if serving is enabled.

    - If `settings.serve_web` is False, returns None.
    - If `settings.web_dir` is explicitly configured, validates that `index.html` exists and returns it.
    - Otherwise returns `<repo_root>/web/dist` only if present alongside an editable checkout.
    """
    if not settings.serve_web:
        return None
    if settings.web_dir is not None:
        resolved = settings.web_dir.expanduser().resolve()
        if not (resolved / "index.html").is_file():
            raise FileNotFoundError(
                f"Configured server.web_dir does not contain index.html: {resolved}"
            )
        return resolved

    # Auto-detect sibling `<repo>/web/dist` in source/editable checkouts.
    parents = Path(__file__).resolve().parents
    if len(parents) > 3:
        repo_candidate = parents[3] / "web" / "dist"
        if (repo_candidate / "index.html").is_file():
            return repo_candidate
    return None


def _parse_api_keys(raw_entries: list[dict]) -> list[ApiKeyEntry]:
    out: list[ApiKeyEntry] = []
    seen_ids: set[str] = set()
    for entry in raw_entries:
        kid = str(entry["id"]).strip()
        digest = str(entry["sha256"]).strip().lower()
        tier = str(entry.get("tier", "collaborator")).strip().lower()
        if not kid:
            raise ValueError("API key entry 'id' must be non-empty")
        if kid in seen_ids:
            raise ValueError(f"Duplicate API key id {kid!r}")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"API key {kid!r} sha256 must be a 64-char hex digest")
        if tier not in ("collaborator", "admin"):
            raise ValueError(f"API key {kid!r} tier must be 'collaborator' or 'admin', got {tier!r}")
        seen_ids.add(kid)
        out.append(ApiKeyEntry(id=kid, sha256=digest, tier=tier))  # type: ignore[arg-type]
    return out


def load_server_config(config_path: Path | str) -> ServerConfig:
    """Load and validate a `nasca-server.toml` configuration file."""
    cfg_p = Path(config_path).expanduser().resolve()
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Server config file not found: {cfg_p}")
    base_dir = cfg_p.parent
    with cfg_p.open("rb") as fh:
        raw = tomllib.load(fh)

    srv_raw = dict(raw.get("server") or {})
    if "db_path" not in srv_raw:
        raise ValueError("Missing required 'server.db_path' in server config")
    web_dir_raw = srv_raw.get("web_dir")
    server = ServerSettings(
        db_path=_resolve_path(srv_raw["db_path"], base_dir),
        host=str(srv_raw.get("host", "127.0.0.1")),
        port=int(srv_raw.get("port", 8765)),
        trust_cloudflare_headers=bool(srv_raw.get("trust_cloudflare_headers", True)),
        cors_origins=[str(x) for x in srv_raw.get("cors_origins", [])],
        reload_check_interval_seconds=float(srv_raw.get("reload_check_interval_seconds", 5.0)),
        strip_extra_meta_keys=[
            str(x) for x in srv_raw.get("strip_extra_meta_keys", ["pull_ephemeral"])
        ],
        web_dir=_resolve_path(web_dir_raw, base_dir) if web_dir_raw else None,
        serve_web=bool(srv_raw.get("serve_web", True)),
    )

    eng_raw = dict(raw.get("engine") or {})
    engine = EngineConfig(
        interactive_threads=int(eng_raw.get("interactive_threads", 4)),
        batch_threads=int(eng_raw.get("batch_threads", 4)),
        cache_blocks=int(eng_raw.get("cache_blocks", 8)),
        max_concurrent_interactive=int(eng_raw.get("max_concurrent_interactive", 4)),
        max_concurrent_batch=int(eng_raw.get("max_concurrent_batch", 1)),
    )

    lim_raw = dict(raw.get("limits") or {})
    job_dir_raw = lim_raw.get("job_dir")
    limits = LimitsConfig(
        sync_max_loci=int(lim_raw.get("sync_max_loci", 500)),
        sync_max_total_bp=int(lim_raw.get("sync_max_total_bp", 200_000)),
        sync_max_profile_loci=int(lim_raw.get("sync_max_profile_loci", 25)),
        sync_max_profile_bp=int(lim_raw.get("sync_max_profile_bp", 15_000)),
        sync_timeout_seconds=float(lim_raw.get("sync_timeout_seconds", 45.0)),
        max_loci=int(lim_raw.get("max_loci", 10_000)),
        max_total_bp=int(lim_raw.get("max_total_bp", 5_000_000)),
        max_profile_loci=int(lim_raw.get("max_profile_loci", 200)),
        max_profile_total_bp=int(lim_raw.get("max_profile_total_bp", 100_000)),
        collaborator_max_loci=int(lim_raw.get("collaborator_max_loci", 20_000)),
        collaborator_max_total_bp=int(lim_raw.get("collaborator_max_total_bp", 10_000_000)),
        collaborator_max_profile_loci=int(lim_raw.get("collaborator_max_profile_loci", 500)),
        collaborator_max_profile_total_bp=int(
            lim_raw.get("collaborator_max_profile_total_bp", 250_000)
        ),
        max_request_bytes=int(lim_raw.get("max_request_bytes", 25 * 1024 * 1024)),
        max_response_bytes=int(lim_raw.get("max_response_bytes", 90 * 1024 * 1024)),
        max_queued_jobs=int(lim_raw.get("max_queued_jobs", 16)),
        job_ttl_seconds=float(lim_raw.get("job_ttl_seconds", 900.0)),
        job_disk_quota_bytes=int(lim_raw.get("job_disk_quota_bytes", 2 * 1024 * 1024 * 1024)),
        job_dir=_resolve_path(job_dir_raw, base_dir) if job_dir_raw else None,
    )

    auth_raw = dict(raw.get("auth") or {})
    keys_file_raw = auth_raw.get("keys_file")
    keys_file = _resolve_path(keys_file_raw, base_dir) if keys_file_raw else None
    inline_keys = list(auth_raw.get("keys") or [])
    if keys_file is not None:
        if not keys_file.is_file():
            raise FileNotFoundError(f"Configured auth.keys_file not found: {keys_file}")
        with keys_file.open("rb") as kfh:
            kdata = tomllib.load(kfh)
        inline_keys.extend(list(kdata.get("keys") or []))
    auth = AuthConfig(
        require_api_key=bool(auth_raw.get("require_api_key", False)),
        keys_file=keys_file,
        api_keys=_parse_api_keys(inline_keys),
    )

    rl_raw = dict(raw.get("rate_limit") or {})
    rate_limit = RateLimitConfig(
        anonymous_rpm=int(rl_raw.get("anonymous_rpm", 60)),
        anonymous_batch_per_hour=int(rl_raw.get("anonymous_batch_per_hour", 10)),
        collaborator_rpm=int(rl_raw.get("collaborator_rpm", 240)),
        collaborator_batch_per_hour=int(rl_raw.get("collaborator_batch_per_hour", 60)),
    )

    genomes: dict[str, GenomeConfig] = {}
    for gname, graw in (raw.get("genomes") or {}).items():
        if not isinstance(graw, dict) or "fasta" not in graw:
            raise ValueError(f"Hosted genome {gname!r} must specify 'fasta'")
        nmap_raw = graw.get("mappability")
        ann_raw = graw.get("annotations")
        genomes[str(gname)] = GenomeConfig(
            fasta=_resolve_path(graw["fasta"], base_dir),
            mappability=_resolve_path(nmap_raw, base_dir) if nmap_raw else None,
            annotations=_resolve_path(ann_raw, base_dir) if ann_raw else None,
        )

    return ServerConfig(
        server=server,
        engine=engine,
        limits=limits,
        auth=auth,
        rate_limit=rate_limit,
        genomes=genomes,
    )
