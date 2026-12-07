"""End-to-end tests for FastAPI `nasca serve` API, auth, rate limits, async jobs, and hot-reload."""

from __future__ import annotations

import gzip
import hashlib
import io
from pathlib import Path
import time

from fastapi.testclient import TestClient
import httpx
import numpy as np
import polars as pl
import pytest

from nasca import NascaDB, RemoteNascaDB, _core
from nasca.server.app import create_app
from nasca.server.auth import generate_api_key
from nasca.server.config import (
    ApiKeyEntry,
    AuthConfig,
    EngineConfig,
    GenomeConfig,
    LimitsConfig,
    RateLimitConfig,
    ServerConfig,
    ServerSettings,
)
from nasca_client.exceptions import (
    NascaAuthError,
    NascaPayloadTooLargeError,
    NascaRateLimitError,
    NascaValidationError,
)


def _write_fastq_gz(path: Path, reads: list[str]) -> None:
    with gzip.open(path, "wt", encoding="ascii") as fh:
        for i, seq in enumerate(reads):
            fh.write(f"@r{i}\n{seq}\n+\n{'I' * len(seq)}\n")


def _write_indexed_fasta(fa_path: Path, contigs: list[tuple[str, str]]) -> Path:
    """Write an uncompressed FASTA + matching `.fai` index."""
    fai_lines: list[str] = []
    offset = 0
    with fa_path.open("wb") as fh:
        for name, seq in contigs:
            hdr = f">{name}\n".encode("ascii")
            fh.write(hdr)
            offset += len(hdr)
            seq_bytes = seq.encode("ascii")
            fh.write(seq_bytes + b"\n")
            fai_lines.append(f"{name}\t{len(seq)}\t{offset}\t{len(seq)}\t{len(seq) + 1}\n")
            offset += len(seq_bytes) + 1
    fai_path = Path(str(fa_path) + ".fai")
    fai_path.write_text("".join(fai_lines), encoding="ascii")
    return fai_path


def _build_fixture_db(tmp_path: Path):
    """Create a real Nasca DB with signal + paired control + soft-deleted lib + hosted genomes."""
    adapter = "AGATCGGAAGAGCACACGTCT"
    # Unique prefix + repeated k-mer region to make .nmap masking observable!
    repeat_20 = "ACGTACGTACGTTGCATGCA"
    chr1_seq = (
        "GCTAGCTA"
        + "TTACGATCGATCGATCGATCGATCGATCGA"  # unique locus 1 (8..38)
        + "CCCCCCCC"
        + repeat_20  # repeated occurrence 1 (46..66)
        + "GGTTAACCGG"
        + repeat_20  # repeated occurrence 2 (76..96)
        + "aaccggtt"
        + "CATGCATGCATGCATGCTAGCTAGCTAGCT"  # unique locus 2 (104..134)
    )
    fa_path = tmp_path / "hg38.fa"
    _write_indexed_fasta(fa_path, [("chr1", chr1_seq)])
    nmap_path = tmp_path / "hg38.k20.nmap"
    _core.build_mappability(fa_path, 20, nmap_path)

    nomap_fa = tmp_path / "nomap.fa"
    _write_indexed_fasta(nomap_fa, [("chr1", chr1_seq)])

    db_path = tmp_path / "public_db"
    db = NascaDB(db_path)
    db.init(k=20, chunk_target_libraries=4)

    fq_ctrl = tmp_path / "ctrl.fastq.gz"
    fq_sig1 = tmp_path / "sig1.fastq.gz"
    fq_sig2 = tmp_path / "sig2.fastq.gz"
    fq_del = tmp_path / "deleted.fastq.gz"

    _write_fastq_gz(fq_ctrl, [chr1_seq[10:40].upper() + adapter] * 2 + [repeat_20 + adapter] * 3)
    _write_fastq_gz(
        fq_sig1,
        [chr1_seq[10:40].upper() + adapter] * 10
        + [repeat_20 + adapter] * 6
        + [chr1_seq[105:134].upper() + adapter] * 4,
    )
    _write_fastq_gz(fq_sig2, [chr1_seq[105:134].upper() + adapter] * 8)
    _write_fastq_gz(fq_del, [chr1_seq[10:40].upper() + adapter] * 5)

    db.index_library(
        [fq_ctrl],
        external_id="CTRL_1",
        assay_type="csRNA-seq_input",
        study_accession="GSE100",
        metadata={"species": "human", "cell_type": "K562", "pull_ephemeral": True, "note": "public"},
    )
    db.index_library(
        [fq_sig1],
        external_id="SIG_1",
        assay_type="csRNA-seq",
        study_accession="GSE100",
        paired_control_id="CTRL_1",
        metadata={"species": "human", "cell_type": "K562", "pull_ephemeral": True},
    )
    db.index_library(
        [fq_sig2],
        external_id="SIG_2",
        assay_type="csRNA-seq",
        study_accession="GSE200",
        metadata={"species": "human", "cell_type": "HepG2"},
    )
    # Ingest and replace (soft-delete) a library in an orphaned study to verify sanitization.
    db.index_library(
        [fq_del],
        external_id="TMP_DEL",
        assay_type="csRNA-seq",
        study_accession="GSE_ORPHAN",
        metadata={"species": "mouse", "cell_type": "ESC"},
    )
    # Soft-delete TMP_DEL directly in catalog to simulate historical deleted rows.
    from nasca.catalog import Catalog

    with Catalog(db_path) as cat:
        cat._conn.execute("UPDATE libraries SET is_active = 0 WHERE external_id = 'TMP_DEL';")
        cat._conn.commit()

    bed_path = tmp_path / "loci.bed"
    bed_path.write_text(
        "chr1\t8\t38\tunique_prom\t0\t+\n"
        "chr1\t46\t66\trepeat_prom\t0\t+\n"
        "chr1\t104\t134\tdistal_enh\t0\t.\n",
        encoding="ascii",
    )

    return {
        "db_path": db_path,
        "db": db,
        "fa_path": fa_path,
        "nmap_path": nmap_path,
        "nomap_fa": nomap_fa,
        "bed_path": bed_path,
        "chr1_seq": chr1_seq,
        "adapter": adapter,
    }


def _make_config(
    fx: dict,
    tmp_path: Path,
    *,
    require_api_key: bool = False,
    api_keys: list[ApiKeyEntry] | None = None,
    sync_max_loci: int = 500,
    max_loci: int = 10_000,
    collaborator_max_loci: int = 20_000,
    anonymous_rpm: int = 60,
    max_request_bytes: int = 25 * 1024 * 1024,
    reload_check_interval_seconds: float = 0.0,
    job_ttl_seconds: float = 900.0,
) -> ServerConfig:
    return ServerConfig(
        server=ServerSettings(
            db_path=fx["db_path"],
            reload_check_interval_seconds=reload_check_interval_seconds,
            strip_extra_meta_keys=["pull_ephemeral"],
        ),
        engine=EngineConfig(
            interactive_threads=2,
            batch_threads=2,
            cache_blocks=8,
            max_concurrent_interactive=2,
            max_concurrent_batch=1,
        ),
        limits=LimitsConfig(
            sync_max_loci=sync_max_loci,
            max_loci=max_loci,
            collaborator_max_loci=collaborator_max_loci,
            max_request_bytes=max_request_bytes,
            job_ttl_seconds=job_ttl_seconds,
            job_dir=tmp_path / "jobs",
        ),
        auth=AuthConfig(
            require_api_key=require_api_key,
            api_keys=api_keys or [],
        ),
        rate_limit=RateLimitConfig(
            anonymous_rpm=anonymous_rpm,
            anonymous_batch_per_hour=10,
            collaborator_rpm=240,
            collaborator_batch_per_hour=60,
        ),
        genomes={
            "hg38": GenomeConfig(fasta=fx["fa_path"], mappability=fx["nmap_path"]),
            "nomap": GenomeConfig(fasta=fx["nomap_fa"], mappability=None),
        },
    )


def test_server_discovery_sanitization_and_hosted_genome_validation(tmp_path: Path) -> None:
    fx = _build_fixture_db(tmp_path)

    # Reject gzipped hosted genome FASTA at startup.
    gz_fa = tmp_path / "bad.fa.gz"
    with gzip.open(gz_fa, "wt", encoding="ascii") as fh:
        fh.write(">chr1\nACGT\n")
    bad_cfg = _make_config(fx, tmp_path)
    bad_cfg.genomes["bad_gz"] = GenomeConfig(fasta=gz_fa, mappability=None)
    with pytest.raises(ValueError, match="uncompressed"):
        with TestClient(create_app(bad_cfg)):
            pass

    cfg = _make_config(fx, tmp_path)
    with TestClient(create_app(cfg)) as client:
        health = client.get("/v1/health").json()
        assert health["status"] == "ok"
        assert health["db_k"] == 20
        assert health["n_chunks_loaded"] >= 1
        assert "db_path" not in health

        info = client.get("/v1/info").json()
        assert "db_path" not in info
        assert info["k"] == 20
        assert info["n_active_libraries"] == 3
        genomes_by_id = {g["id"]: g for g in info["genomes"]}
        assert genomes_by_id["hg38"]["has_mappability"] is True
        assert genomes_by_id["nomap"]["has_mappability"] is False

        # Active studies only (GSE_ORPHAN has only soft-deleted TMP_DEL -> excluded).
        studies = client.get("/v1/catalog/studies").json()
        study_accs = {s["accession"] for s in studies["studies"]}
        assert study_accs == {"GSE100", "GSE200"}

        # Libraries sanitized: no TMP_DEL even if is_active=0 requested, no fastq_path, pull_ephemeral stripped.
        libs_resp = client.get(
            "/v1/catalog/libraries", params={"where_json": '{"is_active": 0}'}
        ).json()
        ext_ids = {lib["external_id"] for lib in libs_resp["libraries"]}
        assert ext_ids == {"CTRL_1", "SIG_1", "SIG_2"}
        for lib in libs_resp["libraries"]:
            assert "files" not in lib
            assert "fastq_path" not in lib
            assert "pull_ephemeral" not in lib["extra_meta"]

        facets = client.get("/v1/catalog/facets").json()
        species_vals = {x["value"] for x in facets["species"]}
        assert species_vals == {"human"}  # mouse TMP_DEL excluded


def test_server_query_profile_parity_mappability_and_formats(tmp_path: Path) -> None:
    fx = _build_fixture_db(tmp_path)
    cfg = _make_config(fx, tmp_path)
    local_db = fx["db"]

    with TestClient(create_app(cfg)) as tc:
        remote = NascaDB("http://testserver", http_client=tc)

        # 1. Hosted BED + hg38 defaults use_mappability ON -> matches local mappability=nmap_path!
        local_masked = local_db.query(
            bed=fx["bed_path"],
            fasta=fx["fa_path"],
            mappability=fx["nmap_path"],
            where={"assay_type": "csRNA-seq"},
            stranded=True,
        )
        remote_default = remote.query(
            bed=fx["bed_path"],
            genome="hg38",
            where={"assay_type": "csRNA-seq"},
            stranded=True,
        )
        assert remote_default.to_polars().equals(local_masked.to_polars())
        assert np.allclose(remote_default.net_cpm.toarray(), local_masked.net_cpm.toarray())
        assert np.allclose(
            remote_default.log2fc_over_input.toarray(),
            local_masked.log2fc_over_input.toarray(),
        )
        # Repeat locus must be masked when mappability defaults ON.
        assert remote_default.total_counts[:, 1].sum() == 0

        # 2. Explicit use_mappability=False -> unmasked, matches local mappability=None!
        local_unmasked = local_db.query(
            bed=fx["bed_path"],
            fasta=fx["fa_path"],
            where={"assay_type": "csRNA-seq"},
            stranded=True,
        )
        remote_unmasked = remote.query(
            bed=fx["bed_path"],
            genome="hg38",
            use_mappability=False,
            where={"assay_type": "csRNA-seq"},
            stranded=True,
        )
        assert remote_unmasked.to_polars().equals(local_unmasked.to_polars())
        assert remote_unmasked.total_counts[:, 1].sum() > 0

        # 3. Hosted genome without .nmap: default runs unmasked, use_mappability=True returns 422!
        remote_nomap = remote.query(
            bed=fx["bed_path"],
            genome="nomap",
            where={"assay_type": "csRNA-seq"},
            stranded=True,
        )
        assert remote_nomap.to_polars().equals(local_unmasked.to_polars())
        with pytest.raises(NascaValidationError, match="mappability"):
            remote.query(
                bed=fx["bed_path"],
                genome="nomap",
                use_mappability=True,
                where={"assay_type": "csRNA-seq"},
            )

        # 4. Local BED + local FASTA (+ optional local .nmap) via prepared_loci upload!
        remote_local_nmap = remote.query(
            bed=fx["bed_path"],
            fasta=fx["fa_path"],
            mappability=fx["nmap_path"],
            where={"assay_type": "csRNA-seq"},
            stranded=True,
        )
        assert remote_local_nmap.to_polars().equals(local_masked.to_polars())

        remote_local_nomap = remote.query(
            bed=fx["bed_path"],
            fasta=fx["fa_path"],
            where={"assay_type": "csRNA-seq"},
            stranded=True,
        )
        assert remote_local_nomap.to_polars().equals(local_unmasked.to_polars())

        # 5. Profile parity (hosted BED + genome vs local).
        local_prof = local_db.profile(
            bed=fx["bed_path"],
            fasta=fx["fa_path"],
            mappability=fx["nmap_path"],
            where={"assay_type": "csRNA-seq"},
            stranded=True,
        )
        remote_prof = remote.profile(
            bed=fx["bed_path"],
            genome="hg38",
            where={"assay_type": "csRNA-seq"},
            stranded=True,
        )
        assert remote_prof.to_polars().equals(local_prof.to_polars())

        # 6. Raw HTTP format=json (default) and format=parquet.
        r_json = tc.post(
            "/v1/query",
            json={
                "sequences": [["s1", fx["chr1_seq"][8:38]]],
                "where": {"assay_type": "csRNA-seq"},
            },
        )
        assert r_json.status_code == 200
        jdata = r_json.json()
        assert jdata["k"] == 20
        assert jdata["has_paired_input"] is True
        assert len(jdata["obs"]) == 2
        assert len(jdata["var"]) == 1
        assert len(jdata["entries"]) >= 1

        r_pq = tc.post(
            "/v1/query",
            json={
                "sequences": [["s1", fx["chr1_seq"][8:38]]],
                "where": {"assay_type": "csRNA-seq"},
                "format": "parquet",
            },
        )
        assert r_pq.status_code == 200
        pq_df = pl.read_parquet(io.BytesIO(r_pq.content))
        assert pq_df.height >= 1

        # Write methods on remote NascaDB raise NotImplementedError.
        with pytest.raises(NotImplementedError):
            remote.compact()


def test_server_async_jobs_limits_auth_rate_limit_and_hot_reload(tmp_path: Path) -> None:
    fx = _build_fixture_db(tmp_path)
    collab_tok, collab_hash = generate_api_key()
    admin_tok, admin_hash = generate_api_key()

    cfg = _make_config(
        fx,
        tmp_path,
        require_api_key=False,
        api_keys=[
            ApiKeyEntry(id="collab1", sha256=collab_hash, tier="collaborator"),
            ApiKeyEntry(id="admin1", sha256=admin_hash, tier="admin"),
        ],
        sync_max_loci=1,  # 2+ loci triggers async 202
        max_loci=2,       # 3+ loci fails fast with 413 for anonymous
        collaborator_max_loci=4,  # collaborator can submit 3 loci
        anonymous_rpm=10,
        reload_check_interval_seconds=0.0,
    )

    with TestClient(create_app(cfg)) as tc:
        # 1. Async 202 job flow via RemoteNascaDB (2 loci > sync_max_loci=1).
        anon = RemoteNascaDB("http://testserver", http_client=tc, poll_interval=0.01)
        res_async = anon.query(
            sequences=[("a", fx["chr1_seq"][8:38]), ("b", fx["chr1_seq"][104:134])],
            where={"assay_type": "csRNA-seq"},
        )
        assert res_async.shape == (2, 2)

        # 2. Fail-fast 413 for anonymous 3 loci (> max_loci=2), succeeds for collaborator!
        three_seqs = [
            ("a", fx["chr1_seq"][8:38]),
            ("b", fx["chr1_seq"][104:134]),
            ("c", fx["chr1_seq"][10:40]),
        ]
        with pytest.raises(NascaPayloadTooLargeError):
            anon.query(sequences=three_seqs, where={"assay_type": "csRNA-seq"})

        collab = RemoteNascaDB(
            "http://testserver", api_key=collab_tok, http_client=tc, poll_interval=0.01
        )
        res_collab = collab.query(sequences=three_seqs, where={"assay_type": "csRNA-seq"})
        assert res_collab.shape == (2, 3)

        # 3. Admin reload endpoint requires admin key.
        assert tc.post("/v1/admin/reload").status_code == 401
        assert (
            tc.post("/v1/admin/reload", headers={"Authorization": f"Bearer {collab_tok}"}).status_code
            == 403
        )
        r_admin = tc.post(
            "/v1/admin/reload", headers={"Authorization": f"Bearer {admin_tok}"}
        )
        assert r_admin.status_code == 200
        assert r_admin.json()["chunks_loaded"] >= 1

        # 4. Automatic live hot-reload: ingest new library + compact live DB while server runs!
        fq_new = tmp_path / "sig3.fastq.gz"
        _write_fastq_gz(fq_new, [fx["chr1_seq"][10:40].upper() + fx["adapter"]] * 15)
        fx["db"].index_library(
            [fq_new],
            external_id="SIG_3",
            assay_type="csRNA-seq",
            study_accession="GSE300",
            metadata={"species": "human", "cell_type": "U2OS"},
        )
        fx["db"].compact()

        # Next query automatically reloads and returns 3 signal libraries (including SIG_3)!
        after_reload = collab.query(
            sequences=[("a", fx["chr1_seq"][8:38])],
            where={"assay_type": "csRNA-seq"},
        )
        assert set(after_reload.obs["external_id"].to_list()) == {"SIG_1", "SIG_2", "SIG_3"}

    # 5. require_api_key=True rejects anonymous with 401; tight RPM triggers 429 with Retry-After.
    cfg_locked = _make_config(
        fx,
        tmp_path,
        require_api_key=True,
        api_keys=[ApiKeyEntry(id="collab1", sha256=collab_hash, tier="collaborator")],
    )
    with TestClient(create_app(cfg_locked)) as tc:
        anon_locked = RemoteNascaDB("http://testserver", http_client=tc)
        with pytest.raises(NascaAuthError):
            anon_locked.info()
        collab_ok = RemoteNascaDB("http://testserver", api_key=collab_tok, http_client=tc)
        assert collab_ok.info()["k"] == 20

    cfg_rl = _make_config(fx, tmp_path, anonymous_rpm=2)
    with TestClient(create_app(cfg_rl)) as tc:
        r_db = RemoteNascaDB("http://testserver", http_client=tc)
        assert r_db.info()["k"] == 20
        assert r_db.info()["k"] == 20
        with pytest.raises(NascaRateLimitError) as exc_info:
            r_db.info()
        assert exc_info.value.retry_after is not None and exc_info.value.retry_after > 0


def test_server_body_cap_cf_ip_job_ttl_bed_text_and_toml_loader(tmp_path: Path) -> None:
    fx = _build_fixture_db(tmp_path)
    tok, digest = generate_api_key()

    # 1. TOML config loader + separate keys_file
    keys_toml = tmp_path / "keys.toml"
    keys_toml.write_text(
        f'[[keys]]\nid = "lab_collab"\nsha256 = "{digest}"\ntier = "collaborator"\n',
        encoding="utf-8",
    )
    server_toml = tmp_path / "nasca-server.toml"
    server_toml.write_text(
        f"""
[server]
db_path = "{fx['db_path']}"
host = "127.0.0.1"
port = 8765
trust_cloudflare_headers = true

[auth]
require_api_key = false
keys_file = "keys.toml"

[limits]
max_request_bytes = 512
sync_max_profile_loci = 0
job_ttl_seconds = 0.5
job_dir = "{tmp_path / 'toml_jobs'}"

[rate_limit]
anonymous_rpm = 1

[genomes.hg38]
fasta = "{fx['fa_path']}"
mappability = "{fx['nmap_path']}"
""",
        encoding="utf-8",
    )
    from nasca.server.config import load_server_config

    loaded = load_server_config(server_toml)
    assert loaded.auth.api_keys[0].id == "lab_collab"
    assert "hg38" in loaded.genomes

    with TestClient(create_app(loaded)) as tc:
        # 2. Request body > max_request_bytes (512 B) rejected with 413.
        big_resp = tc.post(
            "/v1/query",
            json={"sequences": [["big", "A" * 1000]]},
        )
        assert big_resp.status_code == 413

        # 3. CF-Connecting-IP separates anonymous rate-limit buckets on loopback peer.
        assert tc.get("/v1/info", headers={"CF-Connecting-IP": "203.0.113.10"}).status_code == 200
        assert tc.get("/v1/info", headers={"CF-Connecting-IP": "203.0.113.10"}).status_code == 429
        assert tc.get("/v1/info", headers={"CF-Connecting-IP": "203.0.113.11"}).status_code == 200

        # 4. bed_text + async profile (sync_max_profile_loci=0) + JSON format + job TTL expiry!
        headers = {"Authorization": f"Bearer {tok}"}
        r_prof = tc.post(
            "/v1/profile",
            headers=headers,
            json={
                "genome": "hg38",
                "bed_text": "chr1\t8\t38\tunique_prom\t0\t+\n",
                "where": {"assay_type": "csRNA-seq"},
                "stranded": True,
                "format": "json",
            },
        )
        assert r_prof.status_code == 202
        job_id = r_prof.json()["job_id"]

        # Wait for job to complete.
        for _ in range(50):
            st = tc.get(f"/v1/jobs/{job_id}", headers=headers).json()
            if st["status"] == "completed":
                break
            time.sleep(0.01)
        assert st["status"] == "completed"
        res_ok = tc.get(f"/v1/jobs/{job_id}/result", headers=headers)
        assert res_ok.status_code == 200
        assert len(res_ok.json()["rows"]) >= 1

        # Wait past job_ttl_seconds=0.5 -> status becomes expired and /result returns 410.
        time.sleep(0.6)
        st_exp = tc.get(f"/v1/jobs/{job_id}", headers=headers).json()
        assert st_exp["status"] == "expired"
        assert tc.get(f"/v1/jobs/{job_id}/result", headers=headers).status_code == 410


def test_cli_api_key_generate_and_live_uvicorn_nasca_and_nasca_client_cli(tmp_path: Path) -> None:
    import json
    import socket
    import threading
    from typer.testing import CliRunner
    import uvicorn

    from nasca.cli import app as nasca_cli_app
    from nasca_client.cli import app as client_cli_app

    runner = CliRunner()

    # 1. `nasca api-key generate` produces matching token + sha256 TOML snippet.
    gen_res = runner.invoke(nasca_cli_app, ["api-key", "generate", "--id", "alice", "--tier", "collaborator"])
    assert gen_res.exit_code == 0, gen_res.output
    token_line = [ln for ln in gen_res.stdout.splitlines() if ln.startswith("NASCA_TOKEN=")][0]
    sha_line = [ln for ln in gen_res.stdout.splitlines() if ln.startswith('sha256 = "')][0]
    token = token_line.split("=", 1)[1].strip()
    digest = sha_line.split('"', 2)[1]
    assert token.startswith("nsc_")
    assert hashlib.sha256(token.encode("utf-8")).hexdigest() == digest

    # 2. Boot a real Uvicorn TCP server on an ephemeral loopback port and exercise both CLIs!
    fx = _build_fixture_db(tmp_path)
    cfg = _make_config(
        fx,
        tmp_path,
        api_keys=[ApiKeyEntry(id="alice", sha256=digest, tier="collaborator")],
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    uv_cfg = uvicorn.Config(create_app(cfg), host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(uv_cfg)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        # Wait until live server responds on /v1/health (bypass env proxies for loopback).
        with httpx.Client(trust_env=False, timeout=0.5) as probe:
            for _ in range(100):
                try:
                    if probe.get(f"{base_url}/v1/health").status_code == 200:
                        break
                except Exception:
                    pass
                time.sleep(0.05)
            else:
                pytest.fail("Live uvicorn server did not become ready in time")

        # `nasca info --remote` & `nasca query --remote` & `nasca profile --remote`
        r_info = runner.invoke(nasca_cli_app, ["info", "--remote", base_url, "--json"])
        assert r_info.exit_code == 0, r_info.output
        assert json.loads(r_info.stdout)["k"] == 20

        q_out = tmp_path / "nasca_remote_q.parquet"
        r_q = runner.invoke(
            nasca_cli_app,
            [
                "query",
                "--remote",
                base_url,
                "--api-key",
                token,
                "--bed",
                str(fx["bed_path"]),
                "--genome",
                "hg38",
                "--where",
                "assay_type=csRNA-seq",
                "--stranded",
                "--out",
                str(q_out),
            ],
        )
        assert r_q.exit_code == 0, r_q.output
        assert pl.read_parquet(q_out).height >= 1

        p_out = tmp_path / "nasca_remote_p.parquet"
        r_p = runner.invoke(
            nasca_cli_app,
            [
                "profile",
                "--remote",
                base_url,
                "--bed",
                str(fx["bed_path"]),
                "--genome",
                "hg38",
                "--where",
                "assay_type=csRNA-seq",
                "--stranded",
                "--out",
                str(p_out),
            ],
        )
        assert r_p.exit_code == 0, r_p.output
        assert pl.read_parquet(p_out).height >= 1

        # Pure-Python `nasca-client` CLI (`info`, `facets`, `query`, `profile`)
        rc_info = runner.invoke(client_cli_app, ["info", "--url", base_url, "--json"])
        assert rc_info.exit_code == 0, rc_info.output
        assert json.loads(rc_info.stdout)["k"] == 20

        rc_facets = runner.invoke(client_cli_app, ["facets", "--url", base_url])
        assert rc_facets.exit_code == 0, rc_facets.output
        assert "human" in rc_facets.stdout

        cq_out = tmp_path / "client_q.parquet"
        rc_q = runner.invoke(
            client_cli_app,
            [
                "query",
                "--url",
                base_url,
                "--bed",
                str(fx["bed_path"]),
                "--genome",
                "hg38",
                "--where",
                "assay_type=csRNA-seq",
                "--stranded",
                "--out",
                str(cq_out),
            ],
        )
        assert rc_q.exit_code == 0, rc_q.output
        assert pl.read_parquet(cq_out).equals(pl.read_parquet(q_out))
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def test_review_hardening_regressions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression suite covering all Critical & Important security/correctness review findings."""
    import base64
    import struct
    from typer.testing import CliRunner

    from nasca.cli import app as nasca_cli_app
    from nasca.server.auth import SlidingWindowLimiter
    from nasca_client.wire import NASCA_ZST_MAGIC

    fx = _build_fixture_db(tmp_path)
    tok_a, hash_a = generate_api_key()
    tok_b, hash_b = generate_api_key()
    tok_admin, hash_admin = generate_api_key()

    # 1. Critical #1: Ambient NASCA_DB must NOT override `nasca serve --config` db_path!
    server_toml = tmp_path / "public.toml"
    server_toml.write_text(f'[server]\ndb_path = "{fx["db_path"]}"\n', encoding="utf-8")
    monkeypatch.setenv("NASCA_DB", str(tmp_path / "private_secret_db"))
    seen_cfg: dict = {}

    def _fake_uvicorn_run(app_obj, **kwargs):
        seen_cfg["db_path"] = app_obj.title  # ensure create_app succeeded with public DB!

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", _fake_uvicorn_run)
    runner = CliRunner()
    r_serve = runner.invoke(nasca_cli_app, ["serve", "--config", str(server_toml)])
    assert r_serve.exit_code == 0, r_serve.output
    assert seen_cfg["db_path"] == "Nasca Query API"

    # 2. Important #11: `--remote` without http(s):// must fail with BadParameter, not open local path!
    r_bad_remote = runner.invoke(
        nasca_cli_app, ["info", "--remote", "nasca.allthingsgenome.org"]
    )
    assert r_bad_remote.exit_code != 0
    assert "http://" in r_bad_remote.output or "https://" in r_bad_remote.output

    # 3. Important #6: SlidingWindowLimiter enforces bounded bucket count.
    limiter = SlidingWindowLimiter(max_buckets=16, prune_interval=4)
    for i in range(50):
        limiter.check_and_record("rpm", f"ip:10.0.0.{i}", 10, 60.0)
    assert len(limiter._buckets) <= 16

    # 4. Critical #2 (throttled reload skew), Critical #3 (forged zstd/locus_meta),
    #    Important #7 (job ownership + RPM), Important #9 (non-scalar where -> 422).
    cfg = _make_config(
        fx,
        tmp_path,
        api_keys=[
            ApiKeyEntry(id="collab_a", sha256=hash_a, tier="collaborator"),
            ApiKeyEntry(id="collab_b", sha256=hash_b, tier="collaborator"),
            ApiKeyEntry(id="admin", sha256=hash_admin, tier="admin"),
        ],
        sync_max_loci=1,
        reload_check_interval_seconds=3600.0,  # Huge throttle window!
    )
    with TestClient(create_app(cfg)) as tc:
        # Critical #2: Ingest brand-new library while reload throttle is 3600s -> must NOT return 0!
        fq_fresh = tmp_path / "fresh.fastq.gz"
        _write_fastq_gz(fq_fresh, [fx["chr1_seq"][10:40].upper() + fx["adapter"]] * 25)
        fx["db"].index_library(
            [fq_fresh],
            external_id="FRESH_LIB",
            assay_type="csRNA-seq",
            study_accession="GSE_FRESH",
            metadata={"species": "human", "cell_type": "HeLa"},
        )
        remote = RemoteNascaDB("http://testserver", http_client=tc)
        res_fresh = remote.query(
            sequences=[("prom", fx["chr1_seq"][8:38])],
            where={"external_id": "FRESH_LIB"},
        )
        assert res_fresh.obs["external_id"].to_list() == ["FRESH_LIB"]
        assert int(res_fresh.total_counts[0, 0]) == 25

        # Critical #3a: Forged 100 MiB zstd header rejected with 422 (zero 100 MiB allocation).
        forged_zstd = NASCA_ZST_MAGIC + struct.pack("<Q", 100 * 1024 * 1024) + b"\x00"
        r_forged = tc.post(
            "/v1/query",
            json={
                "prepared_loci": {
                    "encoding": "zstd+base64",
                    "buffer_lengths": {
                        "sequences": 20,
                        "seq_offsets": 16,
                        "plus_starts": 4,
                        "plus_ends": 4,
                        "minus_starts": 4,
                        "minus_ends": 4,
                        "strand_flags": 1,
                        "plus_masks": None,
                        "plus_mask_offsets": None,
                        "minus_masks": None,
                        "minus_mask_offsets": None,
                    },
                    "data_b64": base64.b64encode(forged_zstd).decode("ascii"),
                    "locus_meta": [{"locus_id": "p1"}],
                }
            },
        )
        assert r_forged.status_code == 422

        # Critical #3b: Malformed locus_meta (extra key or missing locus_id) rejected with 422.
        r_bad_meta = tc.post(
            "/v1/query",
            json={
                "prepared_loci": {
                    "encoding": "zstd+base64",
                    "buffer_lengths": {},
                    "data_b64": "",
                    "locus_meta": [{"wrong_key": 1}],
                }
            },
        )
        assert r_bad_meta.status_code == 422

        # Critical #3c: seq_offsets mismatching locus_meta count rejected with 422 before Rust call.
        r_bypass = tc.post(
            "/v1/query",
            json={
                "prepared_loci": {
                    "encoding": "zstd+base64",
                    "buffer_lengths": {
                        "sequences": 20,
                        "seq_offsets": 8 * 100_000,  # claims 99,999 loci for 1 locus_meta!
                        "plus_starts": 4,
                        "plus_ends": 4,
                        "minus_starts": 4,
                        "minus_ends": 4,
                        "strand_flags": 1,
                    },
                    "data_b64": "",
                    "locus_meta": [{"locus_id": "p1"}],
                }
            },
        )
        assert r_bypass.status_code == 422

        # Important #9: Non-scalar where value returns 422 (never 500 sqlite3.InterfaceError).
        r_bad_where = tc.post(
            "/v1/query",
            json={
                "sequences": [["p1", fx["chr1_seq"][8:38]]],
                "where": {"species": {"nested": 1}},
            },
        )
        assert r_bad_where.status_code == 422

        # Important #7: Key-owned async job cannot be read by anonymous or another collaborator key.
        r_job = tc.post(
            "/v1/query",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={
                "sequences": [("a", fx["chr1_seq"][8:38]), ("b", fx["chr1_seq"][104:134])],
                "prefer_async": True,
            },
        )
        assert r_job.status_code == 202
        jid = r_job.json()["job_id"]
        assert tc.get(f"/v1/jobs/{jid}").status_code == 404
        assert (
            tc.get(f"/v1/jobs/{jid}", headers={"Authorization": f"Bearer {tok_b}"}).status_code
            == 404
        )
        assert (
            tc.get(f"/v1/jobs/{jid}", headers={"Authorization": f"Bearer {tok_a}"}).status_code
            == 200
        )
        assert (
            tc.get(f"/v1/jobs/{jid}", headers={"Authorization": f"Bearer {tok_admin}"}).status_code
            == 200
        )

        # Important #6: Malformed CF-Connecting-IP falls back cleanly without crashing.
        r_bad_ip = tc.get("/v1/info", headers={"CF-Connecting-IP": "not-an-ip-address"})
        assert r_bad_ip.status_code == 200


def test_genome_sequence_genes_and_static_web_portal(tmp_path: Path) -> None:
    fx = _build_fixture_db(tmp_path)

    # Compile a tiny gene annotation index matching chr1 in the fixture FASTA.
    from nasca.genes import build_gene_index_from_gtf

    gtf_p = tmp_path / "mini.gtf"
    gtf_p.write_text(
        'chr1\tHAVANA\tgene\t9\t38\t.\t+\t.\tgene_id "ENSG00000001.1"; gene_type "protein_coding"; gene_name "MYC";\n'
        'chr1\tHAVANA\ttranscript\t9\t38\t.\t+\t.\tgene_id "ENSG00000001.1"; transcript_id "ENST00000001.1"; gene_type "protein_coding"; gene_name "MYC"; tag "MANE_Select";\n'
        'chr1\tHAVANA\tgene\t105\t134\t.\t-\t.\tgene_id "ENSG00000002.1"; gene_type "lncRNA"; gene_name "MYC-ENH";\n',
        encoding="utf-8",
    )
    ann_p = tmp_path / "hg38.genes.tsv.gz"
    build_gene_index_from_gtf(gtf_p, ann_p, fasta_path=fx["fa_path"])

    # Create a mock built Vite web/dist directory.
    web_dir = tmp_path / "web_dist"
    (web_dir / "assets").mkdir(parents=True)
    (web_dir / "index.html").write_text("<!doctype html><html><body>NASCA_SPA</body></html>", encoding="utf-8")
    (web_dir / "assets" / "app-abc123.js").write_text("console.log('nasca');", encoding="utf-8")
    (web_dir / "favicon.svg").write_text("<svg></svg>", encoding="utf-8")

    cfg = ServerConfig(
        server=ServerSettings(db_path=fx["db_path"], web_dir=web_dir, serve_web=True),
        genomes={
            "hg38": GenomeConfig(
                fasta=fx["fa_path"],
                mappability=fx["nmap_path"],
                annotations=ann_p,
            ),
            "nomap": GenomeConfig(fasta=fx["nomap_fa"], mappability=None, annotations=None),
        },
    )
    app = create_app(cfg)
    with TestClient(app) as tc:
        # /v1/info advertises has_annotations per genome
        info = tc.get("/v1/info").json()
        by_id = {g["id"]: g for g in info["genomes"]}
        assert by_id["hg38"]["has_annotations"] is True
        assert by_id["nomap"]["has_annotations"] is False

        # GET /v1/genomes/{id}/sequence (including optional .nmap masked runs)
        r_seq = tc.get(
            "/v1/genomes/hg38/sequence",
            params={"chrom": "chr1", "start": 8, "end": 100, "include_mappability": True},
        )
        assert r_seq.status_code == 200
        seq_body = r_seq.json()
        assert seq_body["sequence"] == fx["chr1_seq"][8:100]
        assert isinstance(seq_body["masked_plus_runs"], list) and len(seq_body["masked_plus_runs"]) > 0
        assert isinstance(seq_body["masked_minus_runs"], list) and len(seq_body["masked_minus_runs"]) > 0
        # nomap genome returns None for masked runs when requested
        r_nomap_seq = tc.get(
            "/v1/genomes/nomap/sequence",
            params={"chrom": "chr1", "start": 8, "end": 38, "include_mappability": True},
        )
        assert r_nomap_seq.status_code == 200
        assert r_nomap_seq.json()["masked_plus_runs"] is None
        assert tc.get("/v1/genomes/unknown/sequence", params={"chrom": "chr1", "start": 0, "end": 10}).status_code == 404
        assert tc.get("/v1/genomes/hg38/sequence", params={"chrom": "chr1", "start": 0, "end": 99999}).status_code == 422
        assert tc.get("/v1/genomes/hg38/sequence", params={"chrom": "chrZ", "start": 0, "end": 10}).status_code == 422

        # GET /v1/genomes/{id}/genes (search, region, and validation guards)
        r_gene = tc.get("/v1/genomes/hg38/genes", params={"q": "MYC"})
        assert r_gene.status_code == 200
        assert [g["symbol"] for g in r_gene.json()["genes"]] == ["MYC", "MYC-ENH"]
        assert r_gene.json()["genes"][0]["tss"] == 8

        r_reg = tc.get("/v1/genomes/hg38/genes", params={"chrom": "chr1", "start": 0, "end": 50})
        assert r_reg.status_code == 200
        assert [g["symbol"] for g in r_reg.json()["genes"]] == ["MYC"]

        assert tc.get("/v1/genomes/nomap/genes", params={"q": "MYC"}).status_code == 404
        assert tc.get("/v1/genomes/hg38/genes").status_code == 422
        assert tc.get("/v1/genomes/hg38/genes", params={"q": "   "}).status_code == 422
        assert tc.get("/v1/genomes/hg38/genes", params={"q": "a" * 200}).status_code == 422
        assert tc.get("/v1/genomes/hg38/genes", params={"q": "MYC", "chrom": "chr1", "start": 0, "end": 50}).status_code == 422

        # Static SPA serving, security headers, route isolation, and traversal/DoS hardening
        (web_dir / ".env").write_text("SECRET=1", encoding="utf-8")
        outside_secret = tmp_path / "outside.txt"
        outside_secret.write_text("TOP_SECRET", encoding="utf-8")
        (web_dir / "escape_link.txt").symlink_to(outside_secret)

        r_root = tc.get("/")
        assert r_root.status_code == 200
        assert "NASCA_SPA" in r_root.text
        assert r_root.headers["cache-control"] == "no-cache"
        assert r_root.headers["x-content-type-options"] == "nosniff"
        assert r_root.headers["x-frame-options"] == "DENY"
        assert r_root.headers["referrer-policy"] == "no-referrer"
        assert "script-src 'self'" in r_root.headers["content-security-policy"]
        assert tc.head("/").status_code == 200
        assert tc.head("/v1/health").status_code == 200
        assert tc.head("/health").status_code == 200

        r_spa = tc.get("/catalog")
        assert r_spa.status_code == 200
        assert "NASCA_SPA" in r_spa.text

        r_asset = tc.get("/assets/app-abc123.js")
        assert r_asset.status_code == 200
        assert "immutable" in r_asset.headers["cache-control"]

        # Direct index.html gets no-cache; traversal & dotfiles & NUL & overlong paths return 404 (never 500 or immutable!)
        r_idx = tc.get("/index.html")
        assert r_idx.status_code == 200
        assert r_idx.headers["cache-control"] == "no-cache"
        assert tc.get("/assets/%2e%2e/index.html").status_code == 404
        assert tc.get("/.env").status_code == 404
        assert tc.get("/escape_link.txt").status_code == 404
        assert tc.get("/foo%00bar").status_code == 404
        assert tc.get("/" + "a" * 300).status_code == 404
        assert tc.get("/V1/health").status_code == 404

        # Missing assets and unknown /v1/* routes must return real 404 (not index.html)
        assert tc.get("/assets/missing.js").status_code == 404
        assert tc.get("/v1/does-not-exist").status_code == 404
        assert tc.get("/favicon.svg").status_code == 200

    # Auth enforcement on new /v1/genomes/* endpoints when require_api_key=True
    tok_c, dig_c = generate_api_key()
    cfg_auth = ServerConfig(
        server=ServerSettings(db_path=fx["db_path"], serve_web=False),
        auth=AuthConfig(
            require_api_key=True,
            api_keys=[ApiKeyEntry(id="collab", sha256=dig_c, tier="collaborator")],
        ),
        genomes={
            "hg38": GenomeConfig(fasta=fx["fa_path"], mappability=fx["nmap_path"], annotations=ann_p),
        },
    )
    with TestClient(create_app(cfg_auth)) as tc_auth:
        assert tc_auth.get("/v1/genomes/hg38/genes", params={"q": "MYC"}).status_code == 401
        assert tc_auth.get("/v1/genomes/hg38/sequence", params={"chrom": "chr1", "start": 0, "end": 10}).status_code == 401
        assert tc_auth.get(
            "/v1/genomes/hg38/genes",
            params={"q": "MYC"},
            headers={"Authorization": f"Bearer {tok_c}"},
        ).status_code == 200

    # serve_web=False disables SPA serving completely
    cfg_noweb = ServerConfig(
        server=ServerSettings(db_path=fx["db_path"], web_dir=web_dir, serve_web=False),
    )
    with TestClient(create_app(cfg_noweb)) as tc_noweb:
        assert tc_noweb.get("/").status_code == 404
        assert tc_noweb.get("/v1/health").status_code == 200




