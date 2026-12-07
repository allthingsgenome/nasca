from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import pytest

from conftest import ADAPTER, KMER_A, KMER_B, KMER_C, KMER_D
import nasca._core as core
from nasca.catalog import Catalog
from nasca.config import init_db
from nasca.ingest import index_library, ingest_manifest

SEQOUT_COLUMNS = [
    "study_gse",
    "study_srp",
    "bioproject",
    "pmid",
    "doi",
    "gsm",
    "srx",
    "srs",
    "srr",
    "run_alias",
    "sample_title",
    "assay_type",
    "submitted_assay",
    "paired_sample_gsm",
    "paired_sample_srr",
    "species",
    "organism",
    "taxonomy_id",
    "cell_type",
    "genetic_perturbation",
    "treatment",
    "mouse_strain",
    "replicate",
    "molecule",
    "source_name",
    "description",
    "geo_platform",
    "platform",
    "instrument_model",
    "library_strategy",
    "library_source",
    "library_selection",
    "library_layout",
    "submission_accession",
    "published_at",
    "updated_at",
    "fastq_file",
    "fastq_path",
    "fastq_bytes",
    "fastq_md5",
    "fastq_url",
    "fastq_ftp",
    "sra_bytes",
    "sra_md5",
    "sra_ftp",
    "ncbi_sra_odp_url",
    "enriched.tissue",
    "enriched.disease",
    "enriched.assay",
    "enriched.cell_line",
    "enriched.treatment",
    "enriched.development_stage",
    "enriched.sample_type",
    "enriched.genetic_modification",
    "enriched.organism",
    "enriched.taxid",
    "enriched.disease_ontology_name",
    "enriched.tissue_ontology_id",
    "enriched.tissue_ontology_name",
    "enriched.development_stage_ontology_id",
    "enriched.development_stage_ontology_name",
]


def _write_manifest(path: Path, columns: list[str], rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})
    return path


def _make_seqout_row(**overrides: str) -> dict[str, str]:
    base = {
        "study_gse": "GSE199431",
        "study_srp": "SRP365949",
        "bioproject": "PRJNA819990",
        "pmid": "39020164",
        "doi": "10.1038/s41586-024-07662-z",
        "species": "human",
        "organism": "Homo sapiens",
        "taxonomy_id": "9606",
        "cell_type": "U2OS cell line",
        "genetic_perturbation": "GFP (Control) siRNA",
        "treatment": "none",
        "mouse_strain": "none",
        "replicate": "rep1",
        "molecule": "total RNA",
        "platform": "ILLUMINA",
        "instrument_model": "NextSeq 500",
        "library_strategy": "RNA-Seq",
        "library_layout": "SINGLE",
        "enriched.tissue": "Brain",
        "enriched.disease": "osteosarcoma",
        "enriched.cell_line": "HeLa",
        "enriched.organism": "Homo sapiens",
        "enriched.taxid": "9606",
        "enriched.tissue_ontology_id": "UBERON:0000955",
        "enriched.tissue_ontology_name": "brain",
    }
    base.update(overrides)
    return base


def test_ingest_manifest_multilane_pairing_enriched_isolation_and_replace(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20, chunk_target_libraries=2)

    raw_root = tmp_path / "raw"
    fq_sig1_l1 = fastq_writer(
        "raw/fastqs/SRR18486002.fastq.gz",
        [
            ("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r2", KMER_A + "AGATC", "I" * 25),
        ],
    )
    fq_sig1_l2 = fastq_writer(
        "raw/fastqs/SRR18486003.fastq.gz",
        [
            ("@r3", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_ctrl1 = fastq_writer(
        "raw/fastqs/SRR18485984.fastq.gz",
        [
            ("@r4", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_sig2 = fastq_writer(
        "raw/fastqs/SRR18485983.fastq.gz",
        [
            ("@r5", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_ctrl2 = fastq_writer(
        "raw/fastqs/SRR18485982.fastq.gz",
        [
            ("@r6", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )

    rows = [
        # Multi-lane GSM signal library (2 SRRs -> 1 library, 2 library_files)
        _make_seqout_row(
            gsm="GSM5972708",
            srr="SRR18486002",
            run_alias="GSM5972708_r1",
            sample_title="U2OS csRNA-seq GFP(Ctrl) siRNA rep1",
            assay_type="csRNA-seq",
            paired_sample_gsm="GSM5972709",
            paired_sample_srr="SRR18485984",
            fastq_file="SRR18486002.fastq.gz",
            fastq_path="fastqs/SRR18486002.fastq.gz",
            fastq_bytes=str(fq_sig1_l1.stat().st_size),
            fastq_md5="md5_sig1_l1",
        ),
        _make_seqout_row(
            gsm="GSM5972708",
            srr="SRR18486003",
            run_alias="GSM5972708_r2",
            sample_title="U2OS csRNA-seq GFP(Ctrl) siRNA rep1",
            assay_type="csRNA-seq",
            paired_sample_gsm="GSM5972709",
            paired_sample_srr="SRR18485984",
            fastq_file="SRR18486003.fastq.gz",
            fastq_path="fastqs/SRR18486003.fastq.gz",
            fastq_bytes=str(fq_sig1_l2.stat().st_size),
            fastq_md5="md5_sig1_l2",
        ),
        # Paired control pointing back to GSM5972708 symmetrically in manifest
        _make_seqout_row(
            gsm="GSM5972709",
            srr="SRR18485984",
            run_alias="GSM5972709_r1",
            sample_title="U2OS csRNAinput-seq GFP(Ctrl) siRNA rep1",
            assay_type="csRNA-seq_input",
            paired_sample_gsm="GSM5972708",
            paired_sample_srr="SRR18486002",
            fastq_file="SRR18485984.fastq.gz",
            fastq_path="fastqs/SRR18485984.fastq.gz",
            fastq_bytes=str(fq_ctrl1.stat().st_size),
            fastq_md5="md5_ctrl1",
        ),
        # Second pair testing paired_sample_srr fallback (paired_sample_gsm empty)
        _make_seqout_row(
            gsm="GSM5972710",
            srr="SRR18485983",
            run_alias="GSM5972710_r1",
            sample_title="U2OS csRNA-seq GFP(Ctrl) siRNA rep2",
            assay_type="csRNA-seq",
            replicate="rep2",
            paired_sample_gsm="",
            paired_sample_srr="SRR18485982",
            fastq_file="SRR18485983.fastq.gz",
            fastq_path="fastqs/SRR18485983.fastq.gz",
            fastq_bytes=str(fq_sig2.stat().st_size),
            fastq_md5="md5_sig2",
        ),
        _make_seqout_row(
            gsm="GSM5972711",
            srr="SRR18485982",
            run_alias="GSM5972711_r1",
            sample_title="U2OS csRNAinput-seq GFP(Ctrl) siRNA rep2",
            assay_type="csRNA-seq_input",
            replicate="rep2",
            paired_sample_gsm="",
            paired_sample_srr="SRR18485983",
            fastq_file="SRR18485982.fastq.gz",
            fastq_path="fastqs/SRR18485982.fastq.gz",
            fastq_bytes=str(fq_ctrl2.stat().st_size),
            fastq_md5="md5_ctrl2",
        ),
    ]
    manifest_path = _write_manifest(raw_root / "meta" / "meta.tsv", SEQOUT_COLUMNS, rows)

    res = ingest_manifest(db_path, manifest_path, root_dir=raw_root, threads=2)
    assert res["n_ingested"] == 4
    assert res["n_skipped"] == 0
    assert res["skipped_libraries"] == []
    assert len(res["chunk_ids"]) == 2  # 4 libs / chunk_target_libraries=2 -> 2 chunks

    with Catalog(db_path) as cat:
        chunks = cat.get_active_chunks()
        assert len(chunks) == 2
        for ch in chunks:
            verified = core.verify_chunk(str(cat.chunks_dir / ch["filename"]))
            assert verified["library_ids"] == ch["library_ids"]

        libs = cat.query_libraries(include_files=True)
        assert len(libs) == 4
        by_ext = {lib["external_id"]: lib for lib in libs}

        sig1 = by_ext["GSM5972708"]
        ctrl1 = by_ext["GSM5972709"]
        sig2 = by_ext["GSM5972710"]
        ctrl2 = by_ext["GSM5972711"]

        # Multi-lane file rows & summed read QC
        assert [f["run_accession"] for f in sig1["files"]] == ["SRR18486002", "SRR18486003"]
        assert sig1["total_reads"] == 3
        assert sig1["effective_reads"] == 3
        assert sig1["flavor"] == "csrna_se"
        assert ctrl1["flavor"] == "csrna_input_se"

        # Strictly signal -> control pairing
        assert sig1["paired_control_library_id"] == ctrl1["library_id"]
        assert ctrl1["paired_control_library_id"] is None
        assert sig2["paired_control_library_id"] == ctrl2["library_id"]
        assert ctrl2["paired_control_library_id"] is None

        # enriched.* NEVER overwrites curated cell_type/tissue/disease and omits empty strings
        assert sig1["cell_type"] == "U2OS cell line"
        assert sig1["tissue"] is None
        assert sig1["disease"] is None
        assert sig1["strain"] == "none"
        assert sig1["extra_meta"]["enriched.tissue"] == "Brain"
        assert sig1["extra_meta"]["enriched.disease"] == "osteosarcoma"
        assert sig1["extra_meta"]["enriched.cell_line"] == "HeLa"
        assert "enriched.development_stage" not in sig1["extra_meta"]

    # Idempotency: re-running with identical MD5s skips all libraries and reports n_paired == 0
    res_skip = ingest_manifest(db_path, manifest_path, root_dir=raw_root)
    assert res_skip["n_ingested"] == 0
    assert res_skip["n_skipped"] == 4
    assert res_skip["n_paired"] == 0
    assert res_skip["skipped_libraries"] == [
        "GSM5972708",
        "GSM5972709",
        "GSM5972710",
        "GSM5972711",
    ]

    # Changed MD5 without replace=True must raise ValueError and leave DB untouched
    rows_changed = [dict(r) for r in rows]
    rows_changed[2]["fastq_md5"] = "md5_ctrl1_modified"
    changed_manifest = _write_manifest(raw_root / "meta" / "meta_changed.tsv", SEQOUT_COLUMNS, rows_changed)
    with pytest.raises(ValueError, match="replace"):
        ingest_manifest(db_path, changed_manifest, root_dir=raw_root, replace=False)

    # With replace=True: soft-deletes prior active rows and re-links pairing
    res_replace = ingest_manifest(db_path, changed_manifest, root_dir=raw_root, replace=True)
    assert res_replace["n_ingested"] == 4
    with Catalog(db_path) as cat:
        active = {lib["external_id"]: lib for lib in cat.query_libraries()}
        all_rows = cat.query_libraries(include_inactive=True)
        assert len(active) == 4
        assert len(all_rows) == 8
        assert active["GSM5972708"]["paired_control_library_id"] == active["GSM5972709"]["library_id"]


def test_ingest_manifest_preserves_non_enriched_tissue_and_disease(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)
    fq = fastq_writer(
        "data/sample.fastq.gz",
        [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    cols = SEQOUT_COLUMNS + ["tissue", "disease"]
    manifest_path = _write_manifest(
        tmp_path / "data" / "meta.tsv",
        cols,
        [
            {
                **_make_seqout_row(
                    gsm="GSM1000001",
                    srr="SRR1000001",
                    sample_title="Liver sample",
                    assay_type="csRNA-seq",
                    fastq_path="sample.fastq.gz",
                    fastq_md5="md5_1",
                ),
                "cell_type": "",
                "tissue": "Liver",
                "disease": "healthy",
            }
        ],
    )
    ingest_manifest(db_path, manifest_path)
    with Catalog(db_path) as cat:
        lib = cat.query_libraries()[0]
        assert lib["tissue"] == "Liver"
        assert lib["disease"] == "healthy"
        assert lib["cell_type"] is None
        assert lib["extra_meta"]["enriched.tissue"] == "Brain"
        assert lib["extra_meta"]["enriched.disease"] == "osteosarcoma"


def test_ingest_manifest_falls_back_to_srr_when_gsm_empty(tmp_path: Path, fastq_writer) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)
    fq_sig = fastq_writer(
        "srr/sig.fastq.gz",
        [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq_ctrl = fastq_writer(
        "srr/ctrl.fastq.gz",
        [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    manifest_path = _write_manifest(
        tmp_path / "srr" / "meta.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="",
                srr="SRR9000001",
                assay_type="csRNA-seq",
                paired_sample_gsm="",
                paired_sample_srr="SRR9000002",
                fastq_path="sig.fastq.gz",
                fastq_md5="md5_s",
            ),
            _make_seqout_row(
                gsm="",
                srr="SRR9000002",
                assay_type="csRNA-seq_input",
                paired_sample_gsm="",
                paired_sample_srr="SRR9000001",
                fastq_path="ctrl.fastq.gz",
                fastq_md5="md5_c",
            ),
        ],
    )
    res = ingest_manifest(db_path, manifest_path)
    assert res["ingested_libraries"] == ["SRR9000001", "SRR9000002"]
    assert res["n_paired"] == 1
    with Catalog(db_path) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        assert by_ext["SRR9000001"]["paired_control_library_id"] == by_ext["SRR9000002"]["library_id"]
        assert by_ext["SRR9000002"]["paired_control_library_id"] is None


def test_ingest_manifest_atomic_on_missing_or_corrupt_fastq(
    tmp_path: Path, fastq_writer, monkeypatch
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    fq_good = fastq_writer(
        "raw/good.fastq.gz",
        [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    corrupt_fq = tmp_path / "raw" / "corrupt.fastq.gz"
    corrupt_fq.write_bytes(b"\x1f\x8b\x08\x00not-a-valid-gzip-stream")

    # 1) Missing FASTQ mid-batch -> FileNotFoundError, zero chunks, zero SQLite rows
    missing_manifest = _write_manifest(
        tmp_path / "raw" / "missing.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_GOOD",
                srr="SRR_GOOD",
                assay_type="csRNA-seq",
                fastq_path=str(fq_good),
                fastq_md5="m1",
            ),
            _make_seqout_row(
                gsm="GSM_MISSING",
                srr="SRR_MISSING",
                assay_type="csRNA-seq",
                fastq_path=str(tmp_path / "raw" / "does_not_exist.fastq.gz"),
                fastq_md5="m2",
            ),
        ],
    )
    with pytest.raises(FileNotFoundError):
        ingest_manifest(db_path, missing_manifest)

    assert list((db_path / "chunks").glob("*.nsc")) == []
    with Catalog(db_path) as cat:
        summary = cat.summary()
        assert summary["n_active_chunks"] == 0
        assert summary["n_active_libraries"] == 0
        assert summary["n_studies"] == 0

    # 2) Corrupt FASTQ mid-batch -> raises, zero chunks, zero SQLite rows
    corrupt_manifest = _write_manifest(
        tmp_path / "raw" / "corrupt.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_GOOD",
                srr="SRR_GOOD",
                assay_type="csRNA-seq",
                fastq_path=str(fq_good),
                fastq_md5="m1",
            ),
            _make_seqout_row(
                gsm="GSM_CORRUPT",
                srr="SRR_CORRUPT",
                assay_type="csRNA-seq",
                fastq_path=str(corrupt_fq),
                fastq_md5="m2",
            ),
        ],
    )
    with pytest.raises((OSError, ValueError, RuntimeError)):
        ingest_manifest(db_path, corrupt_manifest)

    assert list((db_path / "chunks").glob("*.nsc")) == []
    with Catalog(db_path) as cat:
        summary = cat.summary()
        assert summary["n_active_chunks"] == 0
        assert summary["n_active_libraries"] == 0
        assert summary["n_studies"] == 0

    # 3) SQLite registration failure after write_chunk -> orphaned .nsc file unlinked
    good_only_manifest = _write_manifest(
        tmp_path / "raw" / "good.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_GOOD",
                srr="SRR_GOOD",
                assay_type="csRNA-seq",
                fastq_path=str(fq_good),
                fastq_md5="m1",
            )
        ],
    )

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated sqlite failure")

    monkeypatch.setattr(Catalog, "register_chunk_and_libraries", _boom)
    with pytest.raises(RuntimeError, match="simulated sqlite failure"):
        ingest_manifest(db_path, good_only_manifest)

    assert list((db_path / "chunks").glob("*.nsc")) == []


def test_index_library_private_multilane_and_replace(tmp_path: Path, fastq_writer) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    fq_ctrl = fastq_writer(
        "priv/ctrl.fastq.gz",
        [("@c1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq_l1 = fastq_writer(
        "priv/sig_L1.fastq.gz",
        [("@s1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq_l2 = fastq_writer(
        "priv/sig_L2.fastq.gz",
        [("@s2", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )

    res_ctrl = index_library(
        db_path=db_path,
        fastq_paths=[fq_ctrl],
        external_id="PRIV_CTRL_1",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
        study_accession="private_pilot",
        metadata={"cell_type": "HEK293T", "species": "human"},
    )
    assert res_ctrl["skipped"] is False

    res_sig = index_library(
        db_path=db_path,
        fastq_paths=[fq_l1, fq_l2],
        external_id="PRIV_SIG_1",
        assay_type="csRNA-seq",
        flavor="csrna_se",
        study_accession="private_pilot",
        paired_control_id="PRIV_CTRL_1",
        metadata={"cell_type": "HEK293T", "species": "human", "batch_note": "lane1+2"},
    )
    assert res_sig["skipped"] is False
    assert res_sig["qc"]["total_reads"] == 2

    with Catalog(db_path) as cat:
        sig = cat.query_libraries({"external_id": "PRIV_SIG_1"}, include_files=True)[0]
        ctrl = cat.query_libraries({"external_id": "PRIV_CTRL_1"})[0]
        assert sig["study_accession"] == "private_pilot"
        assert sig["cell_type"] == "HEK293T"
        assert sig["paired_control_library_id"] == ctrl["library_id"]
        assert sig["extra_meta"] == {"batch_note": "lane1+2"}
        assert len(sig["files"]) == 2
        assert all(f["fastq_md5"] for f in sig["files"])

    # Idempotent repeat with same files skips cleanly
    res_skip = index_library(
        db_path=db_path,
        fastq_paths=[fq_l1, fq_l2],
        external_id="PRIV_SIG_1",
        study_accession="private_pilot",
    )
    assert res_skip["skipped"] is True

    # Different FASTQ content without replace=True raises ValueError
    fq_sig_v2 = fastq_writer(
        "priv/sig_v2.fastq.gz",
        [("@s3", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    with pytest.raises(ValueError, match="replace"):
        index_library(
            db_path=db_path,
            fastq_paths=[fq_sig_v2],
            external_id="PRIV_SIG_1",
            study_accession="private_pilot",
            replace=False,
        )

    # With replace=True updates cleanly
    res_rep = index_library(
        db_path=db_path,
        fastq_paths=[fq_sig_v2],
        external_id="PRIV_SIG_1",
        study_accession="private_pilot",
        paired_control_id="PRIV_CTRL_1",
        replace=True,
    )
    assert res_rep["skipped"] is False
    with Catalog(db_path) as cat:
        active = cat.query_libraries({"external_id": "PRIV_SIG_1"}, include_files=True)
        assert len(active) == 1
        assert len(active[0]["files"]) == 1
        assert len(cat.query_libraries({"external_id": "PRIV_SIG_1"}, include_inactive=True)) == 2


def test_ingest_manifest_multichunk_rollback_on_second_chunk_registration_failure(
    tmp_path: Path, fastq_writer, monkeypatch
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20, chunk_target_libraries=1)

    fq1 = fastq_writer(
        "raw/l1.fastq.gz",
        [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq2 = fastq_writer(
        "raw/l2.fastq.gz",
        [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    manifest_path = _write_manifest(
        tmp_path / "raw" / "meta.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_1",
                srr="SRR_1",
                assay_type="csRNA-seq",
                fastq_path=str(fq1),
                fastq_md5="m1",
            ),
            _make_seqout_row(
                gsm="GSM_2",
                srr="SRR_2",
                assay_type="csRNA-seq",
                fastq_path=str(fq2),
                fastq_md5="m2",
            ),
        ],
    )

    orig_register = Catalog.register_chunk_and_libraries
    calls = 0

    def _fail_on_second_chunk(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("chunk 2 registration failed")
        return orig_register(self, *args, **kwargs)

    monkeypatch.setattr(Catalog, "register_chunk_and_libraries", _fail_on_second_chunk)

    with pytest.raises(RuntimeError, match="chunk 2 registration failed"):
        ingest_manifest(db_path, manifest_path)

    assert calls == 2
    assert list((db_path / "chunks").glob("*.nsc")) == []
    with Catalog(db_path) as cat:
        summary = cat.summary()
        assert summary["n_active_chunks"] == 0
        assert summary["n_inactive_chunks"] == 0
        assert summary["n_active_libraries"] == 0
        assert summary["n_inactive_libraries"] == 0
        assert summary["n_studies"] == 0


def test_ingest_manifest_multichunk_rollback_on_pairing_failure(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20, chunk_target_libraries=1)

    fq1 = fastq_writer(
        "raw/sig1.fastq.gz",
        [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq2 = fastq_writer(
        "raw/sig2.fastq.gz",
        [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    manifest_path = _write_manifest(
        tmp_path / "raw" / "meta.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_SIG1",
                srr="SRR_SIG1",
                assay_type="csRNA-seq",
                paired_sample_gsm="GSM_SIG2",  # Invalid: signal -> signal
                fastq_path=str(fq1),
                fastq_md5="m1",
            ),
            _make_seqout_row(
                gsm="GSM_SIG2",
                srr="SRR_SIG2",
                assay_type="csRNA-seq",
                paired_sample_gsm="",
                fastq_path=str(fq2),
                fastq_md5="m2",
            ),
        ],
    )

    with pytest.raises(ValueError, match="another signal"):
        ingest_manifest(db_path, manifest_path)

    assert list((db_path / "chunks").glob("*.nsc")) == []
    with Catalog(db_path) as cat:
        summary = cat.summary()
        assert summary["n_active_chunks"] == 0
        assert summary["n_inactive_chunks"] == 0
        assert summary["n_active_libraries"] == 0
        assert summary["n_inactive_libraries"] == 0
        assert summary["n_studies"] == 0


def test_ingest_manifest_and_index_library_unlink_partial_nsc_when_write_chunk_fails(
    tmp_path: Path, fastq_writer, monkeypatch
) -> None:
    import nasca.ingest as ingest_mod

    db_manifest = tmp_path / "db_manifest"
    init_db(db_manifest, k=20, chunk_target_libraries=1)

    fq1 = fastq_writer(
        "raw/w1.fastq.gz",
        [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq2 = fastq_writer(
        "raw/w2.fastq.gz",
        [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    manifest_path = _write_manifest(
        tmp_path / "raw" / "meta.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_W1",
                srr="SRR_W1",
                assay_type="csRNA-seq",
                fastq_path=str(fq1),
                fastq_md5="m1",
            ),
            _make_seqout_row(
                gsm="GSM_W2",
                srr="SRR_W2",
                assay_type="csRNA-seq",
                fastq_path=str(fq2),
                fastq_md5="m2",
            ),
        ],
    )

    orig_write_chunk = ingest_mod.write_chunk
    manifest_calls = 0

    def _fail_second_write(path, k, libs):
        nonlocal manifest_calls
        manifest_calls += 1
        if manifest_calls == 2:
            Path(path).write_bytes(b"partial-chunk-bytes")
            raise RuntimeError("simulated write_chunk failure on chunk 2")
        return orig_write_chunk(path, k, libs)

    monkeypatch.setattr(ingest_mod, "write_chunk", _fail_second_write)
    with pytest.raises(RuntimeError, match="simulated write_chunk failure on chunk 2"):
        ingest_manifest(db_manifest, manifest_path)

    assert list((db_manifest / "chunks").glob("*.nsc")) == []
    with Catalog(db_manifest) as cat:
        summary = cat.summary()
        assert summary["n_active_chunks"] == 0
        assert summary["n_active_libraries"] == 0
        assert summary["n_studies"] == 0

    db_single = tmp_path / "db_single"
    init_db(db_single, k=20)

    def _fail_first_write(path, k, libs):
        Path(path).write_bytes(b"partial-single-chunk-bytes")
        raise RuntimeError("simulated single write_chunk failure")

    monkeypatch.setattr(ingest_mod, "write_chunk", _fail_first_write)
    with pytest.raises(RuntimeError, match="simulated single write_chunk failure"):
        index_library(db_single, [fq1], external_id="PRIV_FAIL", study_accession="private_fail")

    assert list((db_single / "chunks").glob("*.nsc")) == []
    with Catalog(db_single) as cat:
        summary = cat.summary()
        assert summary["n_active_chunks"] == 0
        assert summary["n_active_libraries"] == 0
        assert summary["n_studies"] == 0



def test_ingest_manifest_validation_errors_and_consumed_paired_columns(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    fq1 = fastq_writer("raw/l1.fastq", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))], gzipped=False)
    fq2 = fastq_writer("raw/l2.fastq", [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))], gzipped=False)

    # 1) Missing manifest file -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        ingest_manifest(db_path, tmp_path / "no_such.tsv")

    # 2) Empty TSV -> ValueError
    empty_tsv = tmp_path / "empty.tsv"
    empty_tsv.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty or malformed"):
        ingest_manifest(db_path, empty_tsv)

    # 3) Missing both gsm and srr -> ValueError
    m_noid = _write_manifest(
        tmp_path / "noid.tsv",
        SEQOUT_COLUMNS,
        [_make_seqout_row(gsm="", srr="", assay_type="csRNA-seq", fastq_path=str(fq1))],
    )
    with pytest.raises(ValueError, match="missing both 'gsm' and 'srr'"):
        ingest_manifest(db_path, m_noid)

    # 4) Same srr mapped to two different gsms -> ValueError
    m_dupsrr = _write_manifest(
        tmp_path / "dupsrr.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(gsm="GSM_1", srr="SRR_DUP", assay_type="csRNA-seq", fastq_path=str(fq1)),
            _make_seqout_row(gsm="GSM_2", srr="SRR_DUP", assay_type="csRNA-seq", fastq_path=str(fq2)),
        ],
    )
    with pytest.raises(ValueError, match="mapped to multiple libraries"):
        ingest_manifest(db_path, m_dupsrr)

    # 5) Missing assay_type & conflicting assay_type across lanes -> ValueError
    m_noassay = _write_manifest(
        tmp_path / "noassay.tsv",
        SEQOUT_COLUMNS,
        [_make_seqout_row(gsm="GSM_1", srr="SRR_1", assay_type="", fastq_path=str(fq1))],
    )
    with pytest.raises(ValueError, match="assay_type"):
        ingest_manifest(db_path, m_noassay)

    m_conflict_assay = _write_manifest(
        tmp_path / "conflict_assay.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(gsm="GSM_1", srr="SRR_1", assay_type="csRNA-seq", fastq_path=str(fq1)),
            _make_seqout_row(gsm="GSM_1", srr="SRR_2", assay_type="csRNA-seq_input", fastq_path=str(fq2)),
        ],
    )
    with pytest.raises(ValueError, match="assay_type"):
        ingest_manifest(db_path, m_conflict_assay)

    # 6) Unknown assay_type with flavor="auto" -> ValueError
    m_unk_assay = _write_manifest(
        tmp_path / "unk_assay.tsv",
        SEQOUT_COLUMNS,
        [_make_seqout_row(gsm="GSM_1", srr="SRR_1", assay_type="ATAC-seq", fastq_path=str(fq1))],
    )
    with pytest.raises(ValueError, match="auto-resolve flavor"):
        ingest_manifest(db_path, m_unk_assay, flavor="auto")

    # 7) Missing fastq_path -> ValueError
    m_nofq = _write_manifest(
        tmp_path / "nofq.tsv",
        SEQOUT_COLUMNS,
        [_make_seqout_row(gsm="GSM_1", srr="SRR_1", assay_type="csRNA-seq", fastq_path="")],
    )
    with pytest.raises(ValueError, match="Missing fastq_path"):
        ingest_manifest(db_path, m_nofq)

    # 8) Invalid integers (taxonomy_id, fastq_bytes) -> ValueError
    m_bad_tax = _write_manifest(
        tmp_path / "bad_tax.tsv",
        SEQOUT_COLUMNS,
        [_make_seqout_row(gsm="GSM_1", srr="SRR_1", assay_type="csRNA-seq", taxonomy_id="not_int", fastq_path=str(fq1))],
    )
    with pytest.raises(ValueError, match="taxonomy_id"):
        ingest_manifest(db_path, m_bad_tax)

    m_bad_bytes = _write_manifest(
        tmp_path / "bad_bytes.tsv",
        SEQOUT_COLUMNS,
        [_make_seqout_row(gsm="GSM_1", srr="SRR_1", assay_type="csRNA-seq", fastq_bytes="abc", fastq_path=str(fq1))],
    )
    with pytest.raises(ValueError, match="fastq_bytes"):
        ingest_manifest(db_path, m_bad_bytes)

    # 9) Conflicting paired_sample_gsm and paired_sample_srr across lanes of same GSM -> ValueError
    m_conflict_pgsm = _write_manifest(
        tmp_path / "conflict_pgsm.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(gsm="GSM_1", srr="SRR_1", assay_type="csRNA-seq", paired_sample_gsm="GSM_C1", fastq_path=str(fq1)),
            _make_seqout_row(gsm="GSM_1", srr="SRR_2", assay_type="csRNA-seq", paired_sample_gsm="GSM_C2", fastq_path=str(fq2)),
        ],
    )
    with pytest.raises(ValueError, match="conflicting paired_sample_gsm"):
        ingest_manifest(db_path, m_conflict_pgsm)

    m_conflict_psrr = _write_manifest(
        tmp_path / "conflict_psrr.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(gsm="GSM_1", srr="SRR_1", assay_type="csRNA-seq", paired_sample_srr="SRR_C1", fastq_path=str(fq1)),
            _make_seqout_row(gsm="GSM_1", srr="SRR_2", assay_type="csRNA-seq", paired_sample_srr="SRR_C2", fastq_path=str(fq2)),
        ],
    )
    with pytest.raises(ValueError, match="conflicting paired_sample_srr"):
        ingest_manifest(db_path, m_conflict_psrr)

    # 10) Invalid threads (<= 0 or bool) -> ValueError
    m_valid = _write_manifest(
        tmp_path / "valid_multilane.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_ML",
                srr="SRR_ML1",
                run_alias="lane_1",
                assay_type="csRNA-seq",
                paired_sample_gsm="GSM_CTRL_MISSING",
                paired_sample_srr="SRR_CTRL_MISSING",
                fastq_path=str(fq1),
                fastq_md5="md5_1",
            ),
            _make_seqout_row(
                gsm="GSM_ML",
                srr="SRR_ML2",
                run_alias="lane_2",
                assay_type="csRNA-seq",
                paired_sample_gsm="GSM_CTRL_MISSING",
                paired_sample_srr="SRR_CTRL_MISSING",
                fastq_path=str(fq2),
                fastq_md5="md5_2",
            ),
        ],
    )
    for bad_threads in (0, -2, True):
        with pytest.raises(ValueError, match="threads"):
            ingest_manifest(db_path, m_valid, threads=bad_threads)  # type: ignore[arg-type]

    # 11) Plain FASTQs + multi-valued extra_meta + _CONSUMED_MANIFEST_COLUMNS excluding paired_sample_*
    res = ingest_manifest(db_path, m_valid)
    assert res["n_ingested"] == 1
    with Catalog(db_path, read_only=True) as cat:
        lib = cat.query_libraries({"external_id": "GSM_ML"})[0]
        assert lib["extra_meta"]["run_alias"] == ["lane_1", "lane_2"]
        assert "paired_sample_gsm" not in lib["extra_meta"]
        assert "paired_sample_srr" not in lib["extra_meta"]
        assert "paired_sample_gsm" not in lib["extra_meta_json"]
        assert "paired_sample_srr" not in lib["extra_meta_json"]


def test_index_library_guards_plain_fastq_short_adapter_min_count_and_strain(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db"
    init_db(db_path, k=20)

    short_adp = "GTACG"
    # Plain (uncompressed) FASTQ with custom short (<8 bp) adapter and duplicate + singleton k-mers
    fq_plain = fastq_writer(
        "plain.fastq",
        [
            ("@r1", KMER_A + short_adp + "TTTTTTTT", "I" * 33),
            ("@r2", KMER_A + short_adp + "CCCCCCCC", "I" * 33),
            ("@r3", KMER_B + short_adp + "GGGGGGGG", "I" * 33),
        ],
        gzipped=False,
    )
    fq_ctrl = fastq_writer(
        "ctrl.fastq",
        [("@c1", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))],
        gzipped=False,
    )

    # Guards: empty external_id, empty fastq_paths, missing file
    with pytest.raises(ValueError, match="external_id"):
        index_library(db_path, [fq_plain], external_id="   ")
    with pytest.raises(ValueError, match="fastq_paths"):
        index_library(db_path, [], external_id="LIB_X")
    with pytest.raises(FileNotFoundError):
        index_library(db_path, [tmp_path / "missing.fastq"], external_id="LIB_X")

    # Index control (with lowercase/mixed-case control assay) and another signal (lowercase "gro-cap")
    index_library(
        db_path,
        [fq_ctrl],
        external_id="CTRL_1",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
    )
    index_library(
        db_path,
        [fq_plain],
        external_id="SIG_OTHER",
        assay_type="gro-cap",
        flavor="csrna_se",
        adapter=short_adp,
        min_count=2,
        metadata={"mouse_strain": "C57BL/6J", "extra_key": "v1"},
    )

    with Catalog(db_path, read_only=True) as cat:
        sig_other = cat.query_libraries({"external_id": "SIG_OTHER"})[0]
        # Verify short adapter persisted from CountedLibrary, umi_len=0, min_count=2 kept only KMER_A,
        # and mouse_strain normalized into strain column (not extra_meta).
        assert sig_other["adapter_seq"] == short_adp
        assert sig_other["umi_len"] == 0
        assert sig_other["unique_kmers"] == 1
        assert sig_other["singleton_kmers"] == 1
        assert sig_other["kept_reads"] == 3
        assert sig_other["strain"] == "C57BL/6J"
        assert "mouse_strain" not in sig_other["extra_meta"]
        assert sig_other["extra_meta"] == {"extra_key": "v1"}

    # Pairing guards: whitespace-only, whitespace-padded self-pairing, control-to-control,
    # signal-to-signal (case-insensitive "gro-cap"), unknown control ID.
    with pytest.raises(ValueError, match="non-empty"):
        index_library(db_path, [fq_plain], external_id="SIG_BAD", paired_control_id="   ")
    with pytest.raises(ValueError, match="itself"):
        index_library(db_path, [fq_plain], external_id="SIG_SELF", paired_control_id="  SIG_SELF  ")
    with pytest.raises(ValueError, match="control library"):
        index_library(
            db_path,
            [fq_ctrl],
            external_id="CTRL_2",
            assay_type="GRO-cap_TAP-minus",
            flavor="csrna_input_se",
            paired_control_id="CTRL_1",
        )
    with pytest.raises(ValueError, match="another signal"):
        index_library(
            db_path,
            [fq_plain],
            external_id="SIG_TO_SIG",
            paired_control_id="SIG_OTHER",
        )
    with pytest.raises(ValueError, match="not found"):
        index_library(
            db_path,
            [fq_plain],
            external_id="SIG_UNK",
            paired_control_id="NO_SUCH_CTRL",
        )

    # Whitespace-padded paired_control_id resolves cleanly after .strip().
    res_ok = index_library(
        db_path,
        [fq_plain],
        external_id="  SIG_OK  ",
        paired_control_id="  CTRL_1  ",
        adapter=short_adp,
        min_count=2,
        metadata={"strain": "SPRET/EiJ", "mouse_strain": "ignored_when_strain_present"},
    )
    assert res_ok["external_id"] == "SIG_OK"
    with Catalog(db_path, read_only=True) as cat:
        sig_ok = cat.query_libraries({"external_id": "SIG_OK"})[0]
        ctrl1 = cat.query_libraries({"external_id": "CTRL_1"})[0]
        assert sig_ok["paired_control_library_id"] == ctrl1["library_id"]
        assert sig_ok["strain"] == "SPRET/EiJ"


def test_ingest_manifest_cross_batch_pairing_short_adapter_and_windowed_streaming(
    tmp_path: Path, fastq_writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    import nasca.ingest as ingest_mod

    db_path = tmp_path / "db_stream"
    init_db(db_path, k=20, chunk_target_libraries=1)

    short_adp = "GTACG"
    fq_c1 = fastq_writer("c1.fastq", [("@c1", KMER_A + short_adp + "TTTT", "I" * 29)], gzipped=False)
    fq_c2 = fastq_writer("c2.fastq", [("@c2", KMER_B + short_adp + "TTTT", "I" * 29)], gzipped=False)
    fq_s1 = fastq_writer(
        "s1.fastq",
        [
            ("@s1a", KMER_C + short_adp + "TTTT", "I" * 29),
            ("@s1b", KMER_C + short_adp + "CCCC", "I" * 29),
            ("@s1c", KMER_D + short_adp + "GGGG", "I" * 29),
        ],
        gzipped=False,
    )
    fq_s2 = fastq_writer(
        "s2.fastq",
        [
            ("@s2a", KMER_D + short_adp + "TTTT", "I" * 29),
            ("@s2b", KMER_D + short_adp + "CCCC", "I" * 29),
        ],
        gzipped=False,
    )

    # Batch 1: ingest two control libraries only (chunk_target_libraries=1 -> 2 streaming windows).
    m_batch1 = _write_manifest(
        tmp_path / "batch1.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(gsm="GSM_C1", srr="SRR_C1", assay_type="csRNA-seq_input", fastq_path=str(fq_c1), fastq_md5="c1"),
            _make_seqout_row(gsm="GSM_C2", srr="SRR_C2", assay_type="csRNA-seq_input", fastq_path=str(fq_c2), fastq_md5="c2"),
        ],
    )

    # Instrument count_library_fastqs and write_chunk to verify windowed streaming order:
    # chunk 1 MUST be written before window 2 starts counting!
    events: list[str] = []
    orig_count = ingest_mod.count_library_fastqs
    orig_write = ingest_mod.write_chunk

    def _traced_count(*args, **kwargs):
        events.append("count")
        return orig_count(*args, **kwargs)

    def _traced_write(*args, **kwargs):
        events.append("write")
        return orig_write(*args, **kwargs)

    monkeypatch.setattr(ingest_mod, "count_library_fastqs", _traced_count)
    monkeypatch.setattr(ingest_mod, "write_chunk", _traced_write)

    res1 = ingest_manifest(db_path, m_batch1, adapter=short_adp, min_count=1, threads=1)
    assert res1["n_ingested"] == 2
    assert len(res1["chunk_ids"]) == 2
    assert events == ["count", "write", "count", "write"]
    monkeypatch.undo()

    # Batch 2: ingest two signal libraries pairing cross-batch to Batch 1 controls
    # (one via paired_sample_gsm, one via paired_sample_srr) with custom short adapter & min_count=2.
    m_batch2 = _write_manifest(
        tmp_path / "batch2.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_S1",
                srr="SRR_S1",
                assay_type="csRNA-seq",
                paired_sample_gsm="GSM_C1",
                paired_sample_srr="",
                fastq_path=str(fq_s1),
                fastq_md5="s1",
            ),
            _make_seqout_row(
                gsm="GSM_S2",
                srr="SRR_S2",
                assay_type="csRNA-seq",
                paired_sample_gsm="",
                paired_sample_srr="SRR_C2",
                fastq_path=str(fq_s2),
                fastq_md5="s2",
            ),
        ],
    )
    res2 = ingest_manifest(db_path, m_batch2, adapter=short_adp, min_count=2, threads=1)
    assert res2["n_ingested"] == 2
    assert res2["n_paired"] == 2

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {l["external_id"]: l for l in cat.query_libraries()}
        assert by_ext["GSM_S1"]["paired_control_library_id"] == by_ext["GSM_C1"]["library_id"]
        assert by_ext["GSM_S2"]["paired_control_library_id"] == by_ext["GSM_C2"]["library_id"]
        assert by_ext["GSM_S1"]["adapter_seq"] == short_adp
        assert by_ext["GSM_S1"]["unique_kmers"] == 1  # KMER_D singleton filtered by min_count=2
        assert by_ext["GSM_S2"]["unique_kmers"] == 1


def test_paired_end_mate_selection_helpers() -> None:
    from nasca.ingest import (
        _detect_mate_from_filename,
        _normalize_layout,
        _normalize_mate,
        _resolve_flavor,
        _select_mate_index,
        _select_parallel_field,
    )

    assert _normalize_layout("SINGLE") == "SINGLE"
    assert _normalize_layout("se") == "SINGLE"
    assert _normalize_layout("single-end") == "SINGLE"
    assert _normalize_layout("PAIRED") == "PAIRED"
    assert _normalize_layout("pe") == "PAIRED"
    assert _normalize_layout("paired_end") == "PAIRED"
    assert _normalize_layout("  ") is None
    assert _normalize_layout(None) is None
    with pytest.raises(ValueError, match="layout"):
        _normalize_layout("MATE_PAIR")

    assert _normalize_mate("r1") == "R1"
    assert _normalize_mate("1") == "R1"
    assert _normalize_mate("R2") == "R2"
    assert _normalize_mate("2") == "R2"
    assert _normalize_mate("") is None
    with pytest.raises(ValueError, match="mate"):
        _normalize_mate("R3")

    assert _detect_mate_from_filename("SRR30750280_1.fastq.gz") == "R1"
    assert _detect_mate_from_filename("SRR30750280_2.fastq.gz") == "R2"
    assert _detect_mate_from_filename("sample_L001_R1_001.fastq.gz") == "R1"
    assert _detect_mate_from_filename("sample_L001_R2_001.fq.gz") == "R2"
    assert _detect_mate_from_filename("SRR18486002.fastq.gz") is None
    assert _detect_mate_from_filename("SRR123451.fastq.gz") is None

    # 2-file normal, reversed, 3-file ENA with orphan, and generic positional fallback.
    assert _select_mate_index(["SRR_1.fastq.gz", "SRR_2.fastq.gz"], "R1") == 0
    assert _select_mate_index(["SRR_1.fastq.gz", "SRR_2.fastq.gz"], "R2") == 1
    assert _select_mate_index(["SRR_2.fastq.gz", "SRR_1.fastq.gz"], "R1") == 1
    assert _select_mate_index(["SRR.fastq.gz", "SRR_1.fastq.gz", "SRR_2.fastq.gz"], "R1") == 1
    assert _select_mate_index(["SRR.fastq.gz", "SRR_1.fastq.gz", "SRR_2.fastq.gz"], "R2") == 2
    assert _select_mate_index(["fwd.fastq.gz", "rev.fastq.gz"], "R1") == 0
    assert _select_mate_index(["fwd.fastq.gz", "rev.fastq.gz"], "R2") == 1

    # Single-file contradiction must raise ValueError.
    with pytest.raises(ValueError, match="R1"):
        _select_mate_index(["SRR_2.fastq.gz"], "R1")
    with pytest.raises(ValueError, match="R2"):
        _select_mate_index(["SRR_1.fastq.gz"], "R2")

    # 3+ files without recognizable mate suffixes must raise ValueError.
    with pytest.raises(ValueError):
        _select_mate_index(["a.fastq.gz", "b.fastq.gz", "c.fastq.gz"], "R1")

    # Parallel semicolon field alignment.
    assert _select_parallel_field("10;20;30", 1, 3) == "20"
    assert _select_parallel_field("aaa;bbb", 0, 2) == "aaa"
    assert _select_parallel_field("", 0, 2) is None
    with pytest.raises(ValueError, match="mismatch"):
        _select_parallel_field("10;20", 1, 3)

    # Flavor auto-resolution & layout contradiction checks.
    assert _resolve_flavor("csRNA-seq", "auto", "SINGLE") == "csrna_se"
    assert _resolve_flavor("csRNA-seq", "auto", None) == "csrna_se"
    assert _resolve_flavor("csRNA-seq", "auto", "PAIRED") == "csrna_pe_r1"
    assert _resolve_flavor("csRNA-seq_input", "auto", "PAIRED") == "csrna_input_pe_r1"
    assert _resolve_flavor("csRNA-seq", "csrna_pe_r1", "PAIRED") == "csrna_pe_r1"
    with pytest.raises(ValueError, match="layout"):
        _resolve_flavor("csRNA-seq", "csrna_pe_r1", "SINGLE")
    with pytest.raises(ValueError, match="layout"):
        _resolve_flavor("csRNA-seq", "csrna_se", "PAIRED")


def test_ingest_manifest_paired_end_formats_pairing_and_guards(
    tmp_path: Path, fastq_writer
) -> None:
    from nasca.ingest import _files_match

    db_path = tmp_path / "pe_db"
    init_db(db_path, k=20)

    # Distinct k-mers in R1 vs R2 so we prove only R1 is counted (never R2!).
    fq_sig1_r1 = fastq_writer("pe/SRR1_1.fastq.gz", [("@s1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_sig1_r2 = fastq_writer("pe/SRR1_2.fastq.gz", [("@s1", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_inp1_r1 = fastq_writer("pe/SRR2_1.fastq.gz", [("@c1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_inp1_r2 = fastq_writer("pe/SRR2_2.fastq.gz", [("@c1", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_sig2_orphan = fastq_writer("pe/SRR3.fastq.gz", [("@o1", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_sig2_r1 = fastq_writer("pe/SRR3_1.fastq.gz", [("@s2", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_sig2_r2 = fastq_writer("pe/SRR3_2.fastq.gz", [("@s2", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_se = fastq_writer("pe/SRR4.fastq.gz", [("@se1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])

    cols = [*SEQOUT_COLUMNS, "mate"]
    rows = [
        # Format 1: explicit mate=R1 + mate=R2 multi-row manifest for same GSM/SRR
        _make_seqout_row(
            gsm="GSM_PE_SIG1",
            srr="SRR1",
            assay_type="csRNA-seq",
            library_layout="PAIRED",
            mate="R1",
            paired_sample_gsm="GSM_PE_INP1",
            fastq_path=str(fq_sig1_r1),
            fastq_bytes=str(fq_sig1_r1.stat().st_size),
            fastq_md5="md5_s1_r1",
        ),
        _make_seqout_row(
            gsm="GSM_PE_SIG1",
            srr="SRR1",
            assay_type="csRNA-seq",
            library_layout="PAIRED",
            mate="R2",
            paired_sample_gsm="GSM_PE_INP1",
            fastq_path=str(fq_sig1_r2),
            fastq_bytes=str(fq_sig1_r2.stat().st_size),
            fastq_md5="md5_s1_r2",
        ),
        # Format 2: single TSS-mate row with library_layout=PAIRED
        _make_seqout_row(
            gsm="GSM_PE_INP1",
            srr="SRR2",
            assay_type="csRNA-seq_input",
            library_layout="PAIRED",
            mate="",
            paired_sample_gsm="GSM_PE_SIG1",
            fastq_path=str(fq_inp1_r1),
            fastq_bytes=str(fq_inp1_r1.stat().st_size),
            fastq_md5="md5_i1_r1",
        ),
        # Format 3: 3-file ENA semicolon-delimited orphan;R1;R2 with parallel bytes/md5
        _make_seqout_row(
            gsm="GSM_PE_SIG2",
            srr="SRR3",
            assay_type="csRNA-seq",
            library_layout="PAIRED",
            mate="",
            fastq_path=f"{fq_sig2_orphan};{fq_sig2_r1};{fq_sig2_r2}",
            fastq_bytes=f"111;{fq_sig2_r1.stat().st_size};333",
            fastq_md5="md5_orphan;md5_s2_r1;md5_s2_r2",
        ),
        # Mixed SE library in same manifest
        _make_seqout_row(
            gsm="GSM_SE_1",
            srr="SRR4",
            assay_type="csRNA-seq",
            library_layout="SINGLE",
            mate="",
            fastq_path=str(fq_se),
            fastq_bytes=str(fq_se.stat().st_size),
            fastq_md5="md5_se1",
        ),
    ]
    manifest = _write_manifest(tmp_path / "mixed_pe.tsv", cols, rows)
    res = ingest_manifest(db_path, manifest, threads=2)
    assert res["n_ingested"] == 4
    assert res["n_paired"] == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        sig1 = by_ext["GSM_PE_SIG1"]
        inp1 = by_ext["GSM_PE_INP1"]
        sig2 = by_ext["GSM_PE_SIG2"]
        se1 = by_ext["GSM_SE_1"]

        assert sig1["assay_type"] == "csRNA-seq"
        assert sig1["flavor"] == "csrna_pe_r1"
        assert sig1["library_layout"] == "PAIRED"
        assert sig1["paired_control_library_id"] == inp1["library_id"]
        assert len(sig1["files"]) == 1
        assert sig1["files"][0]["mate"] == "R1"
        assert sig1["files"][0]["fastq_md5"] == "md5_s1_r1"
        assert "mate" not in sig1["extra_meta"]

        assert inp1["assay_type"] == "csRNA-seq_input"
        assert inp1["flavor"] == "csrna_input_pe_r1"
        assert inp1["library_layout"] == "PAIRED"
        assert inp1["files"][0]["mate"] == "R1"

        assert sig2["flavor"] == "csrna_pe_r1"
        assert sig2["library_layout"] == "PAIRED"
        assert sig2["files"][0]["fastq_path"] == str(fq_sig2_r1)
        assert sig2["files"][0]["fastq_md5"] == "md5_s2_r1"
        assert sig2["files"][0]["fastq_bytes"] == fq_sig2_r1.stat().st_size
        assert sig2["files"][0]["mate"] == "R1"

        assert se1["flavor"] == "csrna_se"
        assert se1["library_layout"] == "SINGLE"

        # Confirm KMER_D (from R2 / orphan files) was NEVER indexed!
        from nasca.query import NascaDB

        q = NascaDB(db_path).query(
            sequences=[("k_a", KMER_A), ("k_b", KMER_B), ("k_c", KMER_C), ("k_d", KMER_D)],
            where={"library_layout": "PAIRED"},
            include_input=False,
        )
        assert q.shape == (3, 4)
        assert q.total_counts[:, 3].sum() == 0  # KMER_D never indexed
        assert q.total_counts[:, 0].sum() == 1  # KMER_A from SRR1_1
        assert q.total_counts[:, 1].sum() == 1  # KMER_B from SRR2_1
        assert q.total_counts[:, 2].sum() == 1  # KMER_C from SRR3_1

    # Re-ingest is idempotent
    res_skip = ingest_manifest(db_path, manifest)
    assert res_skip["n_ingested"] == 0
    assert res_skip["n_skipped"] == 4

    # Mate-aware _files_match detects R1 vs R2 swap even with identical MD5!
    assert _files_match(
        [{"mate": "R1", "fastq_md5": "same", "fastq_path": "/a"}],
        [{"mate": "R1", "fastq_md5": "same", "fastq_path": "/b"}],
    )
    assert not _files_match(
        [{"mate": "R1", "fastq_md5": "same", "fastq_path": "/a"}],
        [{"mate": "R2", "fastq_md5": "same", "fastq_path": "/a"}],
    )

    # Error guards:
    # 1. SINGLE layout with semicolon-delimited multi-mate fastq_path
    bad_se_multi = _write_manifest(
        tmp_path / "bad_se_multi.tsv",
        cols,
        [
            _make_seqout_row(
                gsm="GSM_BAD1",
                srr="SRR_B1",
                assay_type="csRNA-seq",
                library_layout="SINGLE",
                fastq_path=f"{fq_sig1_r1};{fq_sig1_r2}",
            )
        ],
    )
    with pytest.raises(ValueError, match="PAIRED"):
        ingest_manifest(db_path, bad_se_multi)

    # 2. Only mate=R2 rows for an R1 flavor
    bad_r2_only = _write_manifest(
        tmp_path / "bad_r2_only.tsv",
        cols,
        [
            _make_seqout_row(
                gsm="GSM_BAD2",
                srr="SRR_B2",
                assay_type="csRNA-seq",
                library_layout="PAIRED",
                mate="R2",
                fastq_path=str(fq_sig1_r2),
            )
        ],
    )
    with pytest.raises(ValueError, match="R1"):
        ingest_manifest(db_path, bad_r2_only)

    # 3. Single _2.fastq.gz passed for csrna_pe_r1 without mate column
    bad_r2_filename = _write_manifest(
        tmp_path / "bad_r2_fn.tsv",
        cols,
        [
            _make_seqout_row(
                gsm="GSM_BAD3",
                srr="SRR_B3",
                assay_type="csRNA-seq",
                library_layout="PAIRED",
                mate="",
                fastq_path=str(fq_sig1_r2),
            )
        ],
    )
    with pytest.raises(ValueError, match="R1"):
        ingest_manifest(db_path, bad_r2_filename)

    # 4. Conflicting library_layout across lanes of same GSM
    bad_mixed_lay = _write_manifest(
        tmp_path / "bad_mixed_lay.tsv",
        cols,
        [
            _make_seqout_row(gsm="GSM_BAD4", srr="SRR_B4A", assay_type="csRNA-seq", library_layout="SINGLE", fastq_path=str(fq_se)),
            _make_seqout_row(gsm="GSM_BAD4", srr="SRR_B4B", assay_type="csRNA-seq", library_layout="PAIRED", fastq_path=str(fq_sig1_r1)),
        ],
    )
    with pytest.raises(ValueError, match="library_layout"):
        ingest_manifest(db_path, bad_mixed_lay)


def test_index_library_paired_end_flavor_layout_and_guard(tmp_path: Path, fastq_writer) -> None:
    db_path = tmp_path / "idx_pe_db"
    init_db(db_path, k=20)
    fq_r1 = fastq_writer("priv_R1.fastq.gz", [("@p1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_r2 = fastq_writer("priv_R2.fastq.gz", [("@p2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])

    # Explicit csrna_pe_r1 auto-populates library_layout="PAIRED" and mate="R1"
    r1 = index_library(db_path, [fq_r1], external_id="PE_PRIV_1", assay_type="csRNA-seq", flavor="csrna_pe_r1")
    assert r1["skipped"] is False

    # flavor="auto" + metadata library_layout="PAIRED" resolves csrna_input_pe_r1
    r2 = index_library(
        db_path,
        [fq_r1],
        external_id="PE_PRIV_CTRL",
        assay_type="csRNA-seq_input",
        flavor="auto",
        metadata={"library_layout": "PAIRED"},
    )
    assert r2["skipped"] is False

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {l["external_id"]: l for l in cat.query_libraries(include_files=True)}
        assert by_ext["PE_PRIV_1"]["flavor"] == "csrna_pe_r1"
        assert by_ext["PE_PRIV_1"]["library_layout"] == "PAIRED"
        assert by_ext["PE_PRIV_1"]["files"][0]["mate"] == "R1"
        assert by_ext["PE_PRIV_CTRL"]["flavor"] == "csrna_input_pe_r1"
        assert by_ext["PE_PRIV_CTRL"]["library_layout"] == "PAIRED"
        assert by_ext["PE_PRIV_CTRL"]["files"][0]["mate"] == "R1"

    # Contradictory layout or _R2 filename for csrna_pe_r1 fails cleanly
    with pytest.raises(ValueError, match="layout"):
        index_library(
            db_path,
            [fq_r1],
            external_id="PE_BAD_LAY",
            assay_type="csRNA-seq",
            flavor="csrna_pe_r1",
            metadata={"library_layout": "SINGLE"},
        )
    with pytest.raises(ValueError, match="R1"):
        index_library(
            db_path,
            [fq_r2],
            external_id="PE_BAD_MATE",
            assay_type="csRNA-seq",
            flavor="csrna_pe_r1",
        )


def test_review_select_mate_index_rejects_opposite_mate_in_two_entry_list() -> None:
    from nasca.ingest import _select_mate_index

    with pytest.raises(ValueError, match="R1"):
        _select_mate_index(["SRR_2.fastq.gz", "SRR.fastq.gz"], "R1")
    with pytest.raises(ValueError, match="R1"):
        _select_mate_index(["SRR_2.fastq.gz", "SRR_2.fastq.gz"], "R1")
    with pytest.raises(ValueError, match="R2"):
        _select_mate_index(["SRR.fastq.gz", "SRR_1.fastq.gz"], "R2")


def test_review_idempotency_detects_flavor_and_layout_changes(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "idem_lay_db"
    init_db(db_path, k=20)
    fq_r1 = fastq_writer("same_R1.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])

    # 1. index_library: SE -> PE with identical R1 file must NOT silently skip when replace=False
    index_library(db_path, [fq_r1], external_id="LIB_IDX", assay_type="csRNA-seq", flavor="csrna_se")
    with pytest.raises(ValueError, match="replace"):
        index_library(
            db_path,
            [fq_r1],
            external_id="LIB_IDX",
            assay_type="csRNA-seq",
            flavor="csrna_pe_r1",
            replace=False,
        )
    rep_idx = index_library(
        db_path,
        [fq_r1],
        external_id="LIB_IDX",
        assay_type="csRNA-seq",
        flavor="csrna_pe_r1",
        replace=True,
    )
    assert rep_idx["skipped"] is False

    # 2. ingest_manifest: SE -> PE with identical R1 file/MD5 must NOT silently skip when replace=False
    m_se = _write_manifest(
        tmp_path / "m_se.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_IDEM",
                srr="SRR_IDEM",
                assay_type="csRNA-seq",
                library_layout="SINGLE",
                fastq_path=str(fq_r1),
                fastq_md5="md5_same",
            )
        ],
    )
    m_pe = _write_manifest(
        tmp_path / "m_pe.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_IDEM",
                srr="SRR_IDEM",
                assay_type="csRNA-seq",
                library_layout="PAIRED",
                fastq_path=str(fq_r1),
                fastq_md5="md5_same",
            )
        ],
    )
    assert ingest_manifest(db_path, m_se)["n_ingested"] == 1
    with pytest.raises(ValueError, match="replace"):
        ingest_manifest(db_path, m_pe, replace=False)
    assert ingest_manifest(db_path, m_pe, replace=True)["n_ingested"] == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {l["external_id"]: l for l in cat.query_libraries()}
        assert by_ext["LIB_IDX"]["flavor"] == "csrna_pe_r1"
        assert by_ext["LIB_IDX"]["library_layout"] == "PAIRED"
        assert by_ext["GSM_IDEM"]["flavor"] == "csrna_pe_r1"
        assert by_ext["GSM_IDEM"]["library_layout"] == "PAIRED"


def test_grocap_index_manifest_autodetect_pe_r2_and_paired_queries(
    tmp_path: Path, fastq_writer
) -> None:
    from nasca.query import NascaDB

    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    truseq = "AGATCGGAAGAGCACACGTCT"
    v15 = "TCGTATGCCGTCTTCTGCTTG"

    db_path = tmp_path / "grocap_db"
    db = NascaDB(db_path)
    db.init(k=20)

    # 1. index_library default flavor="auto" resolves GRO-cap & TAP-minus and persists detected adapters
    fq_ctrl = fastq_writer(
        "ctrl_ra3.fastq.gz",
        [
            ("@c1", KMER_B + ra3, "I" * (20 + len(ra3))),
            ("@c2", KMER_A[:14] + ra3, "I" * (14 + len(ra3))),
        ],
    )
    fq_sig_ts = fastq_writer(
        "sig_truseq.fastq.gz",
        [
            ("@s1", KMER_A + truseq, "I" * (20 + len(truseq))),
            ("@s2", KMER_A + truseq, "I" * (20 + len(truseq))),
            ("@s3", KMER_A[:12] + truseq, "I" * (12 + len(truseq))),
        ],
    )
    fq_sig_v15 = fastq_writer(
        "sig_v15.fastq.gz",
        [
            ("@v1", KMER_A + v15, "I" * (20 + len(v15))),
            ("@v2", KMER_B[:15] + v15, "I" * (15 + len(v15))),
        ],
    )

    r_ctrl = index_library(
        db_path,
        [fq_ctrl],
        external_id="GC_CTRL",
        assay_type="GRO-cap_TAP-minus",
        study_accession="GSE_GROCAP_IDX",
        metadata={"species": "human", "cell_type": "K562"},
    )
    assert r_ctrl["skipped"] is False

    # Pair TWO GRO-cap replicates to ONE shared TAP-minus control (many-to-one)
    index_library(
        db_path,
        [fq_sig_ts],
        external_id="GC_SIG_REP1",
        assay_type="GRO-cap",
        study_accession="GSE_GROCAP_IDX",
        paired_control_id="GC_CTRL",
        metadata={"species": "human", "cell_type": "K562", "replicate": "rep1"},
    )
    index_library(
        db_path,
        [fq_sig_v15],
        external_id="GC_SIG_REP2",
        assay_type="GRO-cap",
        study_accession="GSE_GROCAP_IDX",
        paired_control_id="GC_CTRL",
        metadata={"species": "human", "cell_type": "K562", "replicate": "rep2"},
    )

    # Explicit adapter override disables auto-detection
    index_library(
        db_path,
        [fq_sig_ts],
        external_id="GC_EXPLICIT_ADP",
        assay_type="GRO-cap",
        adapter="CUSTOMSEQ",
        study_accession="GSE_GROCAP_IDX",
    )

    # Unknown custom assay fails fast with default flavor="auto"
    with pytest.raises(ValueError, match="Cannot auto-resolve flavor"):
        index_library(db_path, [fq_ctrl], external_id="UNKNOWN_ASSAY", assay_type="custom_assay")

    # 2. Manifest ingestion: PE R1 (auto) + PE R2 (explicit grocap_pe_r2 selecting R2 and rejecting R1)
    fq_pe_r1 = fastq_writer("gc_pe_R1.fastq.gz", [("@p1", KMER_A + ra3, "I" * (20 + len(ra3)))])
    fq_pe_r2 = fastq_writer("gc_pe_R2.fastq.gz", [("@p2", KMER_B + truseq, "I" * (20 + len(truseq)))])

    m_pe_r1 = _write_manifest(
        tmp_path / "grocap_pe_r1.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                study_gse="GSE_GROCAP_PE",
                gsm="GSM_GC_PE1",
                srr="SRR_GC_PE1",
                assay_type="GRO-cap",
                library_layout="PAIRED",
                fastq_path=f"{fq_pe_r1};{fq_pe_r2}",
                fastq_bytes=f"{fq_pe_r1.stat().st_size};{fq_pe_r2.stat().st_size}",
                fastq_md5="md5_r1;md5_r2",
            ),
            _make_seqout_row(
                study_gse="GSE_GROCAP_PE",
                gsm="GSM_GC_PE1_CTRL",
                srr="SRR_GC_PE1_CTRL",
                assay_type="GRO-cap_TAP-minus",
                library_layout="PAIRED",
                fastq_path=f"{fq_pe_r1};{fq_pe_r2}",
                fastq_bytes=f"{fq_pe_r1.stat().st_size};{fq_pe_r2.stat().st_size}",
                fastq_md5="md5_r1;md5_r2",
                paired_sample_gsm="GSM_GC_PE1",
            ),
        ],
    )
    res_pe1 = ingest_manifest(db_path, m_pe_r1)
    assert res_pe1["n_ingested"] == 2

    m_pe_r2 = _write_manifest(
        tmp_path / "grocap_pe_r2.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                study_gse="GSE_GROCAP_PE2",
                gsm="GSM_GC_PE2",
                srr="SRR_GC_PE2",
                assay_type="GRO-cap",
                library_layout="PAIRED",
                fastq_path=f"{fq_pe_r1};{fq_pe_r2}",
                fastq_bytes=f"{fq_pe_r1.stat().st_size};{fq_pe_r2.stat().st_size}",
                fastq_md5="md5_r1;md5_r2",
            ),
        ],
    )
    res_pe2 = ingest_manifest(db_path, m_pe_r2, flavor="grocap_pe_r2")
    assert res_pe2["n_ingested"] == 1

    # Passing _R1 file to index_library with grocap_pe_r2 raises mate mismatch
    with pytest.raises(ValueError, match="R2"):
        index_library(
            db_path,
            [fq_pe_r1],
            external_id="GC_PE2_BAD",
            assay_type="GRO-cap",
            flavor="grocap_pe_r2",
        )

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        assert by_ext["GC_CTRL"]["flavor"] == "grocap_tap_minus_se"
        assert by_ext["GC_CTRL"]["adapter_seq"] == ra3
        assert by_ext["GC_SIG_REP1"]["flavor"] == "grocap_se"
        assert by_ext["GC_SIG_REP1"]["adapter_seq"] == truseq
        assert by_ext["GC_SIG_REP2"]["flavor"] == "grocap_se"
        assert by_ext["GC_SIG_REP2"]["adapter_seq"] == v15
        assert by_ext["GC_EXPLICIT_ADP"]["adapter_seq"] == "CUSTOMSEQ"
        assert by_ext["GSM_GC_PE1"]["flavor"] == "grocap_pe_r1"
        assert by_ext["GSM_GC_PE1"]["files"][0]["mate"] == "R1"
        assert by_ext["GSM_GC_PE1"]["adapter_seq"] == ra3
        assert by_ext["GSM_GC_PE1_CTRL"]["flavor"] == "grocap_tap_minus_pe_r1"
        assert by_ext["GSM_GC_PE2"]["flavor"] == "grocap_pe_r2"
        assert by_ext["GSM_GC_PE2"]["files"][0]["mate"] == "R2"
        assert by_ext["GSM_GC_PE2"]["adapter_seq"] == truseq

    # 3. Query & profile with shared TAP-minus control verifies paired enrichment
    qres = db.query(
        sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)],
        where={"study_gse": "GSE_GROCAP_IDX", "assay_type": "GRO-cap"},
        include_input=True,
    )
    obs_by_ext = {r["external_id"]: r for r in qres.obs.to_dicts()}
    assert obs_by_ext["GC_SIG_REP1"]["has_paired_input"] is True
    assert obs_by_ext["GC_SIG_REP2"]["has_paired_input"] is True
    assert obs_by_ext["GC_SIG_REP1"]["paired_control_external_id"] == "GC_CTRL"
    assert obs_by_ext["GC_SIG_REP2"]["paired_control_external_id"] == "GC_CTRL"
    assert obs_by_ext["GC_EXPLICIT_ADP"]["has_paired_input"] is False
    df_q = qres.to_polars()
    rep1_a = df_q.filter((df_q["external_id"] == "GC_SIG_REP1") & (df_q["locus_id"] == "loc_a"))
    assert rep1_a["total_count"].to_list() == [2]
    assert rep1_a["input_total_count"].to_list() == [0]
    expected_log2fc_a = math.log2((1_000_000.0 + 0.5) / 0.5)
    assert rep1_a["log2fc_over_input"].to_list()[0] > 0.0
    assert rep1_a["log2fc_over_input"].to_list()[0] == pytest.approx(expected_log2fc_a, rel=1e-5)
    rep1_b = df_q.filter((df_q["external_id"] == "GC_SIG_REP1") & (df_q["locus_id"] == "loc_b"))
    assert rep1_b["total_count"].to_list() == [0]
    assert rep1_b["input_total_count"].to_list() == [1]
    assert rep1_b["log2fc_over_input"].to_list()[0] == pytest.approx(-expected_log2fc_a, rel=1e-5)

    prof = db.profile(
        sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)],
        where={"external_id": ["GC_SIG_REP1", "GC_SIG_REP2"]},
        include_input=True,
    ).to_polars()
    assert prof.height == 4
    assert set(prof["external_id"].to_list()) == {"GC_SIG_REP1", "GC_SIG_REP2"}


def test_grocap_tap_minus_underscore_alias_se_and_pe(tmp_path: Path, fastq_writer) -> None:
    from nasca.ingest import _resolve_flavor

    assert _resolve_flavor("GRO-cap_tap_minus", "auto", "SINGLE") == "grocap_tap_minus_se"
    assert _resolve_flavor("GRO-cap_tap_minus", "auto", "PAIRED") == "grocap_tap_minus_pe_r1"

    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    db_path = tmp_path / "tap_minus_alias_db"
    init_db(db_path, k=20)

    fq_se = fastq_writer("tm_se.fastq.gz", [("@c1", KMER_A + ra3, "I" * (20 + len(ra3)))])
    fq_r1 = fastq_writer("tm_pe_R1.fastq.gz", [("@c2", KMER_B + ra3, "I" * (20 + len(ra3)))])
    fq_r2 = fastq_writer("tm_pe_R2.fastq.gz", [("@c3", KMER_C + ra3, "I" * (20 + len(ra3)))])

    r_se = index_library(
        db_path,
        [fq_se],
        external_id="TM_SE",
        assay_type="GRO-cap_tap_minus",
        flavor="auto",
    )
    assert r_se["skipped"] is False

    manifest = _write_manifest(
        tmp_path / "tm_pe.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_TM_PE",
                srr="SRR_TM_PE",
                assay_type="GRO-cap_tap_minus",
                library_layout="PAIRED",
                fastq_path=f"{fq_r1};{fq_r2}",
                fastq_bytes=f"{fq_r1.stat().st_size};{fq_r2.stat().st_size}",
                fastq_md5="m1;m2",
            )
        ],
    )
    res_pe = ingest_manifest(db_path, manifest)
    assert res_pe["n_ingested"] == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        assert by_ext["TM_SE"]["flavor"] == "grocap_tap_minus_se"
        assert by_ext["TM_SE"]["library_layout"] == "SINGLE"
        assert by_ext["GSM_TM_PE"]["flavor"] == "grocap_tap_minus_pe_r1"
        assert by_ext["GSM_TM_PE"]["library_layout"] == "PAIRED"
        assert by_ext["GSM_TM_PE"]["files"][0]["mate"] == "R1"


def test_omitted_layout_paired_inference_and_auto_se_r2_guards(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "m1_db"
    init_db(db_path, k=20)

    fq_r1 = fastq_writer("lib_R1.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_r2 = fastq_writer("lib_R2.fastq.gz", [("@r2", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_2 = fastq_writer("SRR555_2.fastq.gz", [("@r2b", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))])

    cols = [*SEQOUT_COLUMNS, "mate"]

    # 1. Manifest with omitted library_layout + mate=R1/R2 rows infers PAIRED under flavor="auto"
    m_mates = _write_manifest(
        tmp_path / "m_mates.tsv",
        cols,
        [
            _make_seqout_row(
                gsm="GSM_INF_MATES",
                srr="SRR_IM1",
                assay_type="csRNA-seq",
                library_layout="",
                mate="R1",
                fastq_path=str(fq_r1),
                fastq_md5="md5_r1",
            ),
            _make_seqout_row(
                gsm="GSM_INF_MATES",
                srr="SRR_IM1",
                assay_type="csRNA-seq",
                library_layout="",
                mate="R2",
                fastq_path=str(fq_r2),
                fastq_md5="md5_r2",
            ),
        ],
    )
    # Explicit SE flavor conflicts with inferred PAIRED layout
    with pytest.raises(ValueError, match="PAIRED"):
        ingest_manifest(db_path, m_mates, flavor="csrna_se")

    res_mates = ingest_manifest(db_path, m_mates, flavor="auto")
    assert res_mates["n_ingested"] == 1

    # 2. Manifest with omitted library_layout + semicolon-delimited fastq_path infers PAIRED
    m_semi = _write_manifest(
        tmp_path / "m_semi.tsv",
        cols,
        [
            _make_seqout_row(
                gsm="GSM_INF_SEMI",
                srr="SRR_IS1",
                assay_type="csRNA-seq_input",
                library_layout="",
                mate="",
                fastq_path=f"{fq_r1};{fq_r2}",
                fastq_bytes=f"{fq_r1.stat().st_size};{fq_r2.stat().st_size}",
                fastq_md5="md5_s_r1;md5_s_r2",
            ),
        ],
    )
    with pytest.raises(ValueError, match="PAIRED"):
        ingest_manifest(db_path, m_semi, flavor="csrna_input_se")

    res_semi = ingest_manifest(db_path, m_semi, flavor="auto")
    assert res_semi["n_ingested"] == 1

    # 3. Manifest with omitted library_layout + ONLY mate=R2 row under flavor="auto" raises
    m_r2_only = _write_manifest(
        tmp_path / "m_r2_only.tsv",
        cols,
        [
            _make_seqout_row(
                gsm="GSM_R2_ONLY",
                srr="SRR_R2O",
                assay_type="csRNA-seq",
                library_layout="",
                mate="R2",
                fastq_path=str(fq_r2),
                fastq_md5="md5_r2_only",
            ),
        ],
    )
    with pytest.raises(ValueError, match="no R1 FASTQ"):
        ingest_manifest(db_path, m_r2_only, flavor="auto")

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        assert by_ext["GSM_INF_MATES"]["library_layout"] == "PAIRED"
        assert by_ext["GSM_INF_MATES"]["flavor"] == "csrna_pe_r1"
        assert len(by_ext["GSM_INF_MATES"]["files"]) == 1
        assert by_ext["GSM_INF_MATES"]["files"][0]["fastq_path"] == str(fq_r1)
        assert by_ext["GSM_INF_SEMI"]["library_layout"] == "PAIRED"
        assert by_ext["GSM_INF_SEMI"]["flavor"] == "csrna_input_pe_r1"
        assert by_ext["GSM_INF_SEMI"]["files"][0]["fastq_path"] == str(fq_r1)

    # 4. index_library with omitted layout (SINGLE) + flavor="auto" rejects _R2, _2, and mixed R1/R2
    with pytest.raises(ValueError, match="R2"):
        index_library(db_path, [fq_r2], external_id="IDX_R2", assay_type="csRNA-seq", flavor="auto")
    with pytest.raises(ValueError, match="R2"):
        index_library(db_path, [fq_2], external_id="IDX_2", assay_type="csRNA-seq", flavor="auto")
    with pytest.raises(ValueError, match="Mixed R1 and R2"):
        index_library(
            db_path,
            [fq_r1, fq_r2],
            external_id="IDX_MIXED",
            assay_type="csRNA-seq",
            flavor="auto",
        )

    # Single _R1 file is still accepted for auto SE (standard Illumina SE naming)
    res_se_r1 = index_library(
        db_path,
        [fq_r1],
        external_id="IDX_SE_R1_OK",
        assay_type="csRNA-seq",
        flavor="auto",
    )
    assert res_se_r1["skipped"] is False


def test_custom_assay_with_control_flavor_pairing_and_query_is_signal(
    tmp_path: Path, fastq_writer
) -> None:
    from nasca.query import NascaDB

    db_path = tmp_path / "m2_db"
    db = NascaDB(db_path)
    db.init(k=20)

    fq_sig = fastq_writer("sig.fastq.gz", [("@s1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_ctrl_cs = fastq_writer(
        "ctrl_cs.fastq.gz", [("@c1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))]
    )
    fq_ctrl_gc = fastq_writer(
        "ctrl_gc.fastq.gz", [("@c2", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))]
    )

    # 1. Manifest with custom assay_type + explicit control flavor (csrna_input_se) and reciprocal
    # paired_sample_gsm must NOT emit the control as a signal in pairs.
    index_library(db_path, [fq_sig], external_id="GSM_SIG", assay_type="csRNA-seq", flavor="csrna_se")
    m_ctrl = _write_manifest(
        tmp_path / "custom_ctrl.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_CUSTOM_CTRL_CS",
                srr="SRR_CC1",
                assay_type="mock_ctrl",
                paired_sample_gsm="GSM_SIG",
                fastq_path=str(fq_ctrl_cs),
                fastq_md5="md5_cc1",
            ),
        ],
    )
    res_m = ingest_manifest(db_path, m_ctrl, flavor="csrna_input_se")
    assert res_m["n_ingested"] == 1
    assert res_m["n_paired"] == 0

    # 2. index_library rejects paired_control_id on custom assay_type + control flavor
    with pytest.raises(ValueError, match="control library"):
        index_library(
            db_path,
            [fq_ctrl_gc],
            external_id="CUSTOM_CTRL_GC_BAD",
            assay_type="mock_tap_ctrl",
            flavor="grocap_tap_minus_se",
            paired_control_id="GSM_CUSTOM_CTRL_CS",
        )

    # Index unlinked custom-assay control with grocap_tap_minus_se
    index_library(
        db_path,
        [fq_ctrl_gc],
        external_id="CUSTOM_CTRL_GC",
        assay_type="mock_tap_ctrl",
        flavor="grocap_tap_minus_se",
    )

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        assert by_ext["GSM_CUSTOM_CTRL_CS"]["paired_control_library_id"] is None

        # 3. NascaDB._resolve_scan_libraries marks custom-assay control flavors is_signal=False
        for include_input in (False, True):
            obs_records, scan_libs, _, _, _ = db._resolve_scan_libraries(
                cat, where=None, include_input=include_input
            )
            is_signal_by_ext = {
                rec["external_id"]: sig_flag
                for rec, (_, _, sig_flag) in zip(obs_records, scan_libs)
            }
            assert is_signal_by_ext["GSM_SIG"] is True
            assert is_signal_by_ext["GSM_CUSTOM_CTRL_CS"] is False
            assert is_signal_by_ext["CUSTOM_CTRL_GC"] is False

    # 4. End-to-end query filter verification: only GSM_SIG counts toward n_signal_runs (1, not 3),
    # so KMER_A (present in 1/1 signal run = 1.0 > 0.6) MUST be masked by max_runs_fraction=0.6!
    q_filtered = db.query(
        sequences=[("loc_a", KMER_A)],
        include_input=False,
        max_runs_fraction=0.6,
    )
    assert q_filtered.var["n_kmers_masked"].to_list() == [1]
    assert int(q_filtered.total_counts.sum()) == 0


def test_index_library_taxonomy_id_validation_and_coercion(tmp_path: Path, fastq_writer) -> None:
    from nasca.query import NascaDB

    db_path = tmp_path / "m4_db"
    db = NascaDB(db_path)
    db.init(k=20)

    fq = fastq_writer("tax.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])

    # Invalid taxonomy_id types/values raise ValueError before indexing
    for bad_tax in (True, False, "not_an_int", "", "  ", 9606.5):
        with pytest.raises(ValueError, match="taxonomy_id"):
            index_library(
                db_path,
                [fq],
                external_id="TAX_BAD",
                metadata={"taxonomy_id": bad_tax},
            )

    # Numeric string is coerced to int; None is accepted; NascaDB.query() builds Int64 obs cleanly
    r_str = index_library(
        db_path,
        [fq],
        external_id="TAX_STR",
        metadata={"taxonomy_id": " 9606 "},
    )
    assert r_str["skipped"] is False
    r_none = index_library(
        db_path,
        [fq],
        external_id="TAX_NONE",
        metadata={"taxonomy_id": None},
    )
    assert r_none["skipped"] is False

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        assert by_ext["TAX_STR"]["taxonomy_id"] == 9606
        assert type(by_ext["TAX_STR"]["taxonomy_id"]) is int
        assert by_ext["TAX_NONE"]["taxonomy_id"] is None

    q = db.query(sequences=[("loc_a", KMER_A)])
    assert q.obs["taxonomy_id"].to_list() == [9606, None]


def test_index_library_and_manifest_pairing_on_unchanged_libraries(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "l4_db"
    init_db(db_path, k=20)

    fq_s = fastq_writer("s.fastq.gz", [("@s1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_c1 = fastq_writer("c1.fastq.gz", [("@c1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_c2 = fastq_writer("c2.fastq.gz", [("@c2", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))])

    index_library(
        db_path, [fq_c1], external_id="CTRL_1", assay_type="csRNA-seq_input", flavor="csrna_input_se"
    )
    index_library(
        db_path, [fq_c2], external_id="CTRL_2", assay_type="csRNA-seq_input", flavor="csrna_input_se"
    )
    # Index signal initially unpaired
    r0 = index_library(db_path, [fq_s], external_id="SIG_1", assay_type="csRNA-seq")
    assert r0["skipped"] is False

    # Re-running on unchanged file with invalid paired_control_id raises instead of silently skipping
    with pytest.raises(ValueError, match="not found"):
        index_library(db_path, [fq_s], external_id="SIG_1", paired_control_id="NO_SUCH_CTRL")
    with pytest.raises(ValueError, match="itself"):
        index_library(db_path, [fq_s], external_id="SIG_1", paired_control_id="SIG_1")
    with pytest.raises(ValueError, match="control library"):
        index_library(
            db_path,
            [fq_c1],
            external_id="CTRL_1",
            assay_type="csRNA-seq_input",
            paired_control_id="CTRL_2",
        )

    # Re-running on unchanged file with valid paired_control_id applies the link while skipping re-count
    r1 = index_library(db_path, [fq_s], external_id="SIG_1", paired_control_id="CTRL_1")
    assert r1["skipped"] is True
    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        assert by_ext["SIG_1"]["paired_control_library_id"] == by_ext["CTRL_1"]["library_id"]

    # Re-running on unchanged file with a different valid control updates the pairing
    r2 = index_library(db_path, [fq_s], external_id="SIG_1", paired_control_id="CTRL_2")
    assert r2["skipped"] is True
    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        assert by_ext["SIG_1"]["paired_control_library_id"] == by_ext["CTRL_2"]["library_id"]

    # Re-running on unchanged file with same already-linked control is a clean idempotent skip
    r3 = index_library(db_path, [fq_s], external_id="SIG_1", paired_control_id="CTRL_2")
    assert r3["skipped"] is True

    # Pairing cycle check on unchanged custom libraries
    index_library(db_path, [fq_s], external_id="CUST_A", assay_type="custom_a", flavor="csrna_se")
    index_library(
        db_path,
        [fq_c1],
        external_id="CUST_B",
        assay_type="custom_b",
        flavor="csrna_se",
        paired_control_id="CUST_A",
    )
    with pytest.raises(ValueError, match="cycle"):
        index_library(
            db_path,
            [fq_s],
            external_id="CUST_A",
            assay_type="custom_a",
            flavor="csrna_se",
            paired_control_id="CUST_B",
        )

    # Manifest no-op rerun reports n_paired == 0, while newly added pairing reports n_paired == 1
    m_unpaired = _write_manifest(
        tmp_path / "m_unpaired.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_M_SIG",
                srr="SRR_MS",
                assay_type="csRNA-seq",
                paired_sample_gsm="",
                fastq_path=str(fq_s),
                fastq_md5="md5_ms",
            ),
            _make_seqout_row(
                gsm="GSM_M_CTRL",
                srr="SRR_MC",
                assay_type="csRNA-seq_input",
                paired_sample_gsm="",
                fastq_path=str(fq_c1),
                fastq_md5="md5_mc",
            ),
        ],
    )
    res_init = ingest_manifest(db_path, m_unpaired)
    assert res_init["n_ingested"] == 2
    assert res_init["n_paired"] == 0

    m_paired = _write_manifest(
        tmp_path / "m_paired.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_M_SIG",
                srr="SRR_MS",
                assay_type="csRNA-seq",
                paired_sample_gsm="GSM_M_CTRL",
                fastq_path=str(fq_s),
                fastq_md5="md5_ms",
            ),
            _make_seqout_row(
                gsm="GSM_M_CTRL",
                srr="SRR_MC",
                assay_type="csRNA-seq_input",
                paired_sample_gsm="GSM_M_SIG",
                fastq_path=str(fq_c1),
                fastq_md5="md5_mc",
            ),
        ],
    )
    res_link = ingest_manifest(db_path, m_paired)
    assert res_link["n_ingested"] == 0
    assert res_link["n_skipped"] == 2
    assert res_link["n_paired"] == 1

    res_noop = ingest_manifest(db_path, m_paired)
    assert res_noop["n_ingested"] == 0
    assert res_noop["n_skipped"] == 2
    assert res_noop["n_paired"] == 0


def test_ingest_manifest_merges_study_metadata_across_libraries(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "l5_db"
    init_db(db_path, k=20)

    fq1 = fastq_writer("st1.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq2 = fastq_writer("st2.fastq.gz", [("@r2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])

    cols = [*SEQOUT_COLUMNS, "study_title"]
    manifest = _write_manifest(
        tmp_path / "study_merge.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_MERGE_1",
                study_srp="SRP_FIRST",
                bioproject="",
                pmid="",
                doi="",
                study_title="",
                gsm="GSM_ST1",
                srr="SRR_ST1",
                assay_type="csRNA-seq",
                fastq_path=str(fq1),
                fastq_md5="m1",
            ),
            _make_seqout_row(
                study_gse="GSE_MERGE_1",
                study_srp="SRP_SECOND_IGNORED",
                bioproject="PRJNA_LATER",
                pmid="12345678",
                doi="10.1000/merged",
                study_title="Merged Study Title",
                gsm="GSM_ST2",
                srr="SRR_ST2",
                assay_type="csRNA-seq_input",
                fastq_path=str(fq2),
                fastq_md5="m2",
            ),
        ],
    )
    res = ingest_manifest(db_path, manifest)
    assert res["n_ingested"] == 2

    with Catalog(db_path, read_only=True) as cat:
        study = cat.get_study("GSE_MERGE_1")
        assert study is not None
        assert study["srp"] == "SRP_FIRST"
        assert study["bioproject"] == "PRJNA_LATER"
        assert study["pmid"] == "12345678"
        assert study["doi"] == "10.1000/merged"
        assert study["title"] == "Merged Study Title"


def test_grocap_tap_minus_pe_r2_pairing_and_query(tmp_path: Path, fastq_writer) -> None:
    from nasca.query import NascaDB

    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    truseq = "AGATCGGAAGAGCACACGTCT"

    db_path = tmp_path / "grocap_pe_r2_pair_db"
    db = NascaDB(db_path)
    db.init(k=20)

    fq_ctrl_r1 = fastq_writer("ctrl_R1.fastq.gz", [("@c1r1", KMER_D + ra3, "I" * (20 + len(ra3)))])
    fq_ctrl_r2 = fastq_writer("ctrl_R2.fastq.gz", [("@c1r2", KMER_B + ra3, "I" * (20 + len(ra3)))])
    fq_sig_r2 = fastq_writer(
        "sig_R2.fastq.gz",
        [
            ("@s1a", KMER_A + truseq, "I" * (20 + len(truseq))),
            ("@s1b", KMER_A + truseq, "I" * (20 + len(truseq))),
            ("@s1c", KMER_B + truseq, "I" * (20 + len(truseq))),
        ],
    )

    # _R1 file rejected for grocap_tap_minus_pe_r2
    with pytest.raises(ValueError, match="R2"):
        index_library(
            db_path,
            [fq_ctrl_r1],
            external_id="GC_TM_R2_BAD",
            assay_type="GRO-cap_TAP-minus",
            flavor="grocap_tap_minus_pe_r2",
        )

    # Ingest grocap_tap_minus_pe_r2 control via manifest with R1;R2 semicolon entry (must pick R2)
    m_ctrl = _write_manifest(
        tmp_path / "tm_pe_r2.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                study_gse="GSE_GC_R2",
                gsm="GSM_TM_R2",
                srr="SRR_TM_R2",
                assay_type="GRO-cap_TAP-minus",
                library_layout="PAIRED",
                fastq_path=f"{fq_ctrl_r1};{fq_ctrl_r2}",
                fastq_bytes=f"{fq_ctrl_r1.stat().st_size};{fq_ctrl_r2.stat().st_size}",
                fastq_md5="md5_c_r1;md5_c_r2",
            )
        ],
    )
    assert ingest_manifest(db_path, m_ctrl, flavor="grocap_tap_minus_pe_r2")["n_ingested"] == 1

    # Pair grocap_pe_r2 signal to grocap_tap_minus_pe_r2 control
    index_library(
        db_path,
        [fq_sig_r2],
        external_id="GSM_SIG_R2",
        assay_type="GRO-cap",
        flavor="grocap_pe_r2",
        study_accession="GSE_GC_R2",
        paired_control_id="GSM_TM_R2",
    )

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        ctrl = by_ext["GSM_TM_R2"]
        sig = by_ext["GSM_SIG_R2"]
        assert ctrl["flavor"] == "grocap_tap_minus_pe_r2"
        assert ctrl["library_layout"] == "PAIRED"
        assert ctrl["files"][0]["mate"] == "R2"
        assert ctrl["files"][0]["fastq_path"] == str(fq_ctrl_r2)
        assert sig["flavor"] == "grocap_pe_r2"
        assert sig["paired_control_library_id"] == ctrl["library_id"]

    # Query confirms R2-only counts (KMER_D from R1 is 0) and exact paired log2fc
    qres = db.query(
        sequences=[("loc_a", KMER_A), ("loc_b", KMER_B), ("loc_d", KMER_D)],
        include_input=True,
    )
    assert qres.has_paired_input is True
    assert qres.obs["external_id"].to_list() == ["GSM_SIG_R2"]
    assert qres.obs["paired_control_external_id"].to_list() == ["GSM_TM_R2"]
    assert qres.total_counts.toarray().tolist() == [[2, 1, 0]]
    assert qres.input_counts.toarray().tolist() == [[0, 1, 0]]
    sig_cpm_a = 2 / 3 * 1_000_000.0
    sig_cpm_b = 1 / 3 * 1_000_000.0
    inp_cpm_b = 1_000_000.0
    assert float(qres.log2fc_over_input[0, 0]) == pytest.approx(
        math.log2((sig_cpm_a + 0.5) / 0.5), rel=1e-5
    )
    assert float(qres.log2fc_over_input[0, 1]) == pytest.approx(
        math.log2((sig_cpm_b + 0.5) / (inp_cpm_b + 0.5)), rel=1e-5
    )


def test_procap_auto_flavor_and_per_row_manifest_flavor_override(
    tmp_path: Path, fastq_writer
) -> None:
    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    ra5rc = "GATCGTCGGACTGTAGAACTCTGAAC"
    db_path = tmp_path / "procap_auto_db"
    init_db(db_path, k=20)

    fq_se = fastq_writer("pc_se.fastq.gz", [("@s1", KMER_A + ra3, "I" * (20 + len(ra3)))])
    fq_se_ctrl = fastq_writer(
        "pc_se_ctrl.fastq.gz", [("@c1", KMER_B + ra3, "I" * (20 + len(ra3)))]
    )
    fq_pe_r1 = fastq_writer(
        "pc_pe_R1.fastq.gz", [("@p1/1", KMER_C + ra3, "I" * (20 + len(ra3)))]
    )
    fq_pe_r2 = fastq_writer(
        "pc_pe_R2.fastq.gz", [("@p1/2", KMER_A + ra5rc, "I" * (20 + len(ra5rc)))]
    )
    fq_pe_ctrl_r1 = fastq_writer(
        "pc_pe_ctrl_R1.fastq.gz", [("@pc1/1", KMER_D + ra3, "I" * (20 + len(ra3)))]
    )
    fq_pe_ctrl_r2 = fastq_writer(
        "pc_pe_ctrl_R2.fastq.gz", [("@pc1/2", KMER_B + ra5rc, "I" * (20 + len(ra5rc)))]
    )

    cols = [*SEQOUT_COLUMNS, "flavor"]
    manifest = _write_manifest(
        tmp_path / "procap_auto.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_PC_AUTO",
                gsm="GSM_PC_SE",
                srr="SRR_PC_SE",
                assay_type="PRO-cap",
                library_layout="SINGLE",
                paired_sample_gsm="GSM_PC_SE_CTRL",
                fastq_path=str(fq_se),
                fastq_md5="md5_se",
                flavor="",
            ),
            _make_seqout_row(
                study_gse="GSE_PC_AUTO",
                gsm="GSM_PC_SE_CTRL",
                srr="SRR_PC_SE_CTRL",
                assay_type="PRO-cap_TAP-minus",
                library_layout="SINGLE",
                fastq_path=str(fq_se_ctrl),
                fastq_md5="md5_se_ctrl",
                flavor="",
            ),
            # Auto + PAIRED defaults to procap_pe_r2 (selects R2)
            _make_seqout_row(
                study_gse="GSE_PC_AUTO",
                gsm="GSM_PC_PE_R2",
                srr="SRR_PC_PE_R2",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                paired_sample_gsm="GSM_PC_PE_CTRL",
                fastq_path=f"{fq_pe_r1};{fq_pe_r2}",
                fastq_bytes=f"{fq_pe_r1.stat().st_size};{fq_pe_r2.stat().st_size}",
                fastq_md5="md5_r1;md5_r2",
                flavor="",
            ),
            _make_seqout_row(
                study_gse="GSE_PC_AUTO",
                gsm="GSM_PC_PE_CTRL",
                srr="SRR_PC_PE_CTRL",
                assay_type="PRO-cap_TAP-minus",
                library_layout="PAIRED",
                fastq_path=f"{fq_pe_ctrl_r1};{fq_pe_ctrl_r2}",
                fastq_bytes=f"{fq_pe_ctrl_r1.stat().st_size};{fq_pe_ctrl_r2.stat().st_size}",
                fastq_md5="md5_cr1;md5_cr2",
                flavor="",
            ),
            # Per-row flavor column overrides auto to procap_pe_r1 (selects R1)
            _make_seqout_row(
                study_gse="GSE_PC_AUTO",
                gsm="GSM_PC_PE_R1",
                srr="SRR_PC_PE_R1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                fastq_path=f"{fq_pe_r1};{fq_pe_r2}",
                fastq_bytes=f"{fq_pe_r1.stat().st_size};{fq_pe_r2.stat().st_size}",
                fastq_md5="md5_r1;md5_r2",
                flavor="procap_pe_r1",
            ),
        ],
    )
    res = ingest_manifest(db_path, manifest)
    assert res["n_ingested"] == 5
    assert res["n_paired"] == 2

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        assert by_ext["GSM_PC_SE"]["flavor"] == "procap_se"
        assert by_ext["GSM_PC_SE_CTRL"]["flavor"] == "procap_tap_minus_se"
        assert by_ext["GSM_PC_PE_R2"]["flavor"] == "procap_pe_r2"
        assert by_ext["GSM_PC_PE_R2"]["files"][0]["mate"] == "R2"
        assert by_ext["GSM_PC_PE_R2"]["files"][0]["fastq_path"] == str(fq_pe_r2)
        assert by_ext["GSM_PC_PE_R2"]["adapter_seq"] == ra5rc
        assert by_ext["GSM_PC_PE_CTRL"]["flavor"] == "procap_tap_minus_pe_r2"
        assert by_ext["GSM_PC_PE_R1"]["flavor"] == "procap_pe_r1"
        assert by_ext["GSM_PC_PE_R1"]["files"][0]["mate"] == "R1"
        assert by_ext["GSM_PC_PE_R1"]["files"][0]["fastq_path"] == str(fq_pe_r1)
        # Non-UMI libraries do not store spurious umi_3p_len / umi_dedup keys in extra_meta
        assert "umi_3p_len" not in by_ext["GSM_PC_SE"]["extra_meta"]
        assert "umi_dedup" not in by_ext["GSM_PC_SE"]["extra_meta"]

    # Conflicting per-row flavor across lanes of one library fails fast
    bad_manifest = _write_manifest(
        tmp_path / "procap_conflict_flavor.tsv",
        cols,
        [
            _make_seqout_row(
                gsm="GSM_CONF",
                srr="SRR_C1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                fastq_path=str(fq_pe_r1),
                flavor="procap_pe_r1",
            ),
            _make_seqout_row(
                gsm="GSM_CONF",
                srr="SRR_C2",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                fastq_path=str(fq_pe_r2),
                flavor="procap_pe_r2",
            ),
        ],
    )
    with pytest.raises(ValueError, match="conflicting flavor"):
        ingest_manifest(db_path, bad_manifest)


def test_procap_dual_mate_manifest_three_forms_umi_dedup_and_effective_cpm(
    tmp_path: Path, fastq_writer
) -> None:
    from nasca.query import NascaDB

    db_path = tmp_path / "procap_dual_manifest_db"
    db = NascaDB(db_path)
    db.init(k=20)

    # 4 reads total:
    # - r1 & r2: KMER_A with identical 5'+3' UMI (AAAAAA + CCCCCC) -> collapses to 1
    # - r3: KMER_A with Hamming-1 3' UMI (AAAAAA + CCCCCA) -> collapses into r1/r2 under directional
    # - r4: KMER_B with distinct UMI (TTTTTT + GGGGGG) -> 1 molecule
    # kept_reads = 4, directional effective_reads = 2 (KMER_A=1, KMER_B=1 -> 500,000 CPM each!)
    fq_l1_r2 = fastq_writer(
        "dual_L1_R2.fastq.gz",
        [
            ("@r1/2", "AAAAAA" + KMER_A + "GGGG", "I" * 30),
            ("@r2/2", "AAAAAA" + KMER_A + "CCCC", "I" * 30),
            ("@r3/2", "AAAAAA" + KMER_A + "TTTT", "I" * 30),
        ],
    )
    fq_l1_r1 = fastq_writer(
        "dual_L1_R1.fastq.gz",
        [
            ("@r1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@r2/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@r3/1", "CCCCCAACTGACTGACTG", "I" * 18),
        ],
    )
    fq_l2_r2 = fastq_writer(
        "dual_L2_R2.fastq.gz",
        [("@r4/2", "TTTTTT" + KMER_B + "AAAA", "I" * 30)],
    )
    fq_l2_r1 = fastq_writer(
        "dual_L2_R1.fastq.gz",
        [("@r4/1", "GGGGGGACTGACTGACTG", "I" * 18)],
    )

    cols = [
        *SEQOUT_COLUMNS,
        "mate",
        "umi_len",
        "umi_3p_len",
        "umi_dedup",
        "mate_fastq_path",
        "mate_fastq_bytes",
        "mate_fastq_md5",
    ]
    manifest = _write_manifest(
        tmp_path / "dual_three_forms.tsv",
        cols,
        [
            # Form 1: companion mate_fastq_path columns (2 lanes)
            _make_seqout_row(
                study_gse="GSE_DUAL",
                gsm="GSM_FORM1",
                srr="SRR_F1_L1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R2",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l1_r2),
                fastq_bytes=str(fq_l1_r2.stat().st_size),
                fastq_md5="md5_f1_l1_r2",
                mate_fastq_path=str(fq_l1_r1),
                mate_fastq_bytes=str(fq_l1_r1.stat().st_size),
                mate_fastq_md5="md5_f1_l1_r1",
            ),
            _make_seqout_row(
                study_gse="GSE_DUAL",
                gsm="GSM_FORM1",
                srr="SRR_F1_L2",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R2",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l2_r2),
                fastq_bytes=str(fq_l2_r2.stat().st_size),
                fastq_md5="md5_f1_l2_r2",
                mate_fastq_path=str(fq_l2_r1),
                mate_fastq_bytes=str(fq_l2_r1.stat().st_size),
                mate_fastq_md5="md5_f1_l2_r1",
            ),
            # Form 2: semicolon-delimited R1;R2 in fastq_path
            _make_seqout_row(
                study_gse="GSE_DUAL",
                gsm="GSM_FORM2",
                srr="SRR_F2_L1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=f"{fq_l1_r1};{fq_l1_r2}",
                fastq_bytes=f"{fq_l1_r1.stat().st_size};{fq_l1_r2.stat().st_size}",
                fastq_md5="md5_f2_l1_r1;md5_f2_l1_r2",
                mate_fastq_path="",
                mate_fastq_bytes="",
                mate_fastq_md5="",
            ),
            _make_seqout_row(
                study_gse="GSE_DUAL",
                gsm="GSM_FORM2",
                srr="SRR_F2_L2",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=f"{fq_l2_r1};{fq_l2_r2}",
                fastq_bytes=f"{fq_l2_r1.stat().st_size};{fq_l2_r2.stat().st_size}",
                fastq_md5="md5_f2_l2_r1;md5_f2_l2_r2",
                mate_fastq_path="",
                mate_fastq_bytes="",
                mate_fastq_md5="",
            ),
            # Form 3: separate mate=R1 and mate=R2 rows per SRR
            _make_seqout_row(
                study_gse="GSE_DUAL",
                gsm="GSM_FORM3",
                srr="SRR_F3_L1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R1",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l1_r1),
                fastq_bytes=str(fq_l1_r1.stat().st_size),
                fastq_md5="md5_f3_l1_r1",
                mate_fastq_path="",
                mate_fastq_bytes="",
                mate_fastq_md5="",
            ),
            _make_seqout_row(
                study_gse="GSE_DUAL",
                gsm="GSM_FORM3",
                srr="SRR_F3_L1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R2",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l1_r2),
                fastq_bytes=str(fq_l1_r2.stat().st_size),
                fastq_md5="md5_f3_l1_r2",
                mate_fastq_path="",
                mate_fastq_bytes="",
                mate_fastq_md5="",
            ),
            _make_seqout_row(
                study_gse="GSE_DUAL",
                gsm="GSM_FORM3",
                srr="SRR_F3_L2",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R1",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l2_r1),
                fastq_bytes=str(fq_l2_r1.stat().st_size),
                fastq_md5="md5_f3_l2_r1",
                mate_fastq_path="",
                mate_fastq_bytes="",
                mate_fastq_md5="",
            ),
            _make_seqout_row(
                study_gse="GSE_DUAL",
                gsm="GSM_FORM3",
                srr="SRR_F3_L2",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R2",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l2_r2),
                fastq_bytes=str(fq_l2_r2.stat().st_size),
                fastq_md5="md5_f3_l2_r2",
                mate_fastq_path="",
                mate_fastq_bytes="",
                mate_fastq_md5="",
            ),
        ],
    )

    res = ingest_manifest(db_path, manifest)
    assert res["n_ingested"] == 3

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        for ext in ("GSM_FORM1", "GSM_FORM2", "GSM_FORM3"):
            lib = by_ext[ext]
            assert lib["flavor"] == "procap_pe_r2"
            assert lib["umi_len"] == 6
            assert lib["extra_meta"]["umi_3p_len"] == 6
            assert lib["extra_meta"]["umi_dedup"] == "directional"
            assert lib["kept_reads"] == 4
            assert lib["effective_reads"] == 2
            mates = sorted(f["mate"] for f in lib["files"])
            assert mates == ["R1", "R1", "R2", "R2"]

    qres = db.query(sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)])
    assert qres.total_counts.toarray().tolist() == [[1, 1], [1, 1], [1, 1]]
    # CPM must use effective_reads (=2), giving 500,000 CPM rather than 1/4 * 1e6 = 250,000
    assert qres.total_cpm.toarray().ravel().tolist() == pytest.approx(
        [500_000.0] * 6, rel=1e-5
    )

    # Re-ingest unchanged manifest -> skips all 3
    res_skip = ingest_manifest(db_path, manifest)
    assert res_skip["n_ingested"] == 0
    assert res_skip["n_skipped"] == 3

    # Re-ingest with changed umi_dedup override fails without replace=True, succeeds with replace=True
    with pytest.raises(ValueError, match="UMI"):
        ingest_manifest(db_path, manifest, umi_dedup="exact")
    res_rep = ingest_manifest(db_path, manifest, umi_dedup="exact", replace=True)
    assert res_rep["n_ingested"] == 3
    qres_exact = db.query(sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)])
    # In exact mode: KMER_A has 2 distinct UMIs (AAAAAA+CCCCCC, AAAAAA+CCCCCA), KMER_B has 1 -> effective=3
    assert qres_exact.total_counts.toarray().tolist() == [[2, 1], [2, 1], [2, 1]]

    # Missing companion mate when umi_3p_len > 0 raises ValueError
    m_missing_mate = _write_manifest(
        tmp_path / "dual_missing_mate.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_DUAL",
                gsm="GSM_MISSING_M",
                srr="SRR_MM",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R2",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l1_r2),
                mate_fastq_path="",
            ),
        ],
    )
    with pytest.raises(ValueError, match="companion mate"):
        ingest_manifest(db_path, m_missing_mate)


def test_procap_index_library_dual_umi_pairing_and_umi_idempotency(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "procap_index_db"
    init_db(db_path, k=20)

    fq_sig_r2 = fastq_writer(
        "idx_sig_R2.fastq.gz",
        [
            ("@s1/2", "AAAAAA" + KMER_A + "TTTT", "I" * 30),
            ("@s2/2", "AAAAAA" + KMER_A + "GGGG", "I" * 30),
            ("@s3/2", "AAAAAC" + KMER_A + "CCCC", "I" * 30),
        ],
    )
    fq_sig_r1 = fastq_writer(
        "idx_sig_R1.fastq.gz",
        [
            ("@s1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@s2/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@s3/1", "CCCCCCACTGACTGACTG", "I" * 18),
        ],
    )
    fq_ctrl_r2 = fastq_writer(
        "idx_ctrl_R2.fastq.gz",
        [("@c1/2", "GGGGGG" + KMER_B + "AAAA", "I" * 30)],
    )
    fq_ctrl_r1 = fastq_writer(
        "idx_ctrl_R1.fastq.gz",
        [("@c1/1", "TTTTTTACTGACTGACTG", "I" * 18)],
    )

    # Validation errors on mate_fastq_paths
    with pytest.raises(ValueError, match="mate_fastq_paths"):
        index_library(
            db_path,
            [fq_sig_r2],
            external_id="BAD_NO_MATE",
            assay_type="PRO-cap",
            flavor="procap_pe_r2",
            umi_len=6,
            umi_3p_len=6,
        )
    with pytest.raises(ValueError, match="mate_fastq_paths"):
        index_library(
            db_path,
            [fq_sig_r2],
            external_id="BAD_EXTRA_MATE",
            assay_type="PRO-cap",
            flavor="procap_pe_r2",
            mate_fastq_paths=[fq_sig_r1],
            umi_len=6,
            umi_3p_len=0,
        )
    with pytest.raises(ValueError, match="R1"):
        index_library(
            db_path,
            [fq_sig_r2],
            external_id="BAD_MATE_TAG",
            assay_type="PRO-cap",
            flavor="procap_pe_r2",
            mate_fastq_paths=[fq_ctrl_r2],  # wrong mate tag (_R2 instead of _R1)
            umi_len=6,
            umi_3p_len=6,
        )

    # Index paired PRO-cap_TAP-minus control and PRO-cap signal with dual 6+6 UMI
    r_ctrl = index_library(
        db_path,
        [fq_ctrl_r2],
        external_id="PC_IDX_CTRL",
        assay_type="PRO-cap_TAP-minus",
        flavor="procap_tap_minus_pe_r2",
        mate_fastq_paths=[fq_ctrl_r1],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    assert r_ctrl["skipped"] is False
    assert r_ctrl["qc"]["effective_reads"] == 1

    r_sig = index_library(
        db_path,
        [fq_sig_r2],
        external_id="PC_IDX_SIG",
        assay_type="PRO-cap",
        flavor="procap_pe_r2",
        paired_control_id="PC_IDX_CTRL",
        mate_fastq_paths=[fq_sig_r1],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    assert r_sig["skipped"] is False
    assert r_sig["qc"]["kept_reads"] == 3
    assert r_sig["qc"]["effective_reads"] == 1  # AAAAAA(2) absorbs AAAAAC(1)

    # Unchanged re-index skips
    r_skip = index_library(
        db_path,
        [fq_sig_r2],
        external_id="PC_IDX_SIG",
        assay_type="PRO-cap",
        flavor="procap_pe_r2",
        paired_control_id="PC_IDX_CTRL",
        mate_fastq_paths=[fq_sig_r1],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    assert r_skip["skipped"] is True

    # Changed umi_dedup without replace raises; with replace succeeds
    with pytest.raises(ValueError, match="UMI"):
        index_library(
            db_path,
            [fq_sig_r2],
            external_id="PC_IDX_SIG",
            assay_type="PRO-cap",
            flavor="procap_pe_r2",
            mate_fastq_paths=[fq_sig_r1],
            umi_len=6,
            umi_3p_len=6,
            umi_dedup="exact",
        )
    r_rep = index_library(
        db_path,
        [fq_sig_r2],
        external_id="PC_IDX_SIG",
        assay_type="PRO-cap",
        flavor="procap_pe_r2",
        paired_control_id="PC_IDX_CTRL",
        mate_fastq_paths=[fq_sig_r1],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="exact",
        replace=True,
    )
    assert r_rep["skipped"] is False
    assert r_rep["qc"]["effective_reads"] == 2


def test_procap_review_fixes_single_u3_rejected_no_extra_meta_leak_and_u3_toggle(
    tmp_path: Path, fastq_writer
) -> None:
    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    db_path = tmp_path / "procap_review_db"
    init_db(db_path, k=20)

    fq_se = fastq_writer("se.fastq.gz", [("@r1", f"AAAAAA{KMER_A}{ra3}", "I" * (6 + 20 + len(ra3)))])
    fq_r2 = fastq_writer(
        "pe_R2.fastq.gz",
        [
            ("@r1 2:N:0:1", f"AAAAAA{KMER_A}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3))),
            ("@r2 2:N:0:1", f"AAAAAA{KMER_A}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3))),
        ],
    )
    fq_r1 = fastq_writer(
        "pe_R1.fastq.gz",
        [
            ("@r1 1:N:0:1", f"CCCCCC{'G' * 25}", "I" * 31),
            ("@r2 1:N:0:1", f"TTTTTT{'G' * 25}", "I" * 31),
        ],
    )

    # 1. Single-end library with umi_3p_len > 0 is rejected in both index_library and ingest_manifest
    with pytest.raises(ValueError, match="paired-end"):
        index_library(
            db_path,
            [fq_se],
            external_id="SE_BAD_U3",
            assay_type="PRO-cap",
            flavor="procap_se",
            umi_len=6,
            umi_3p_len=6,
        )

    m_se_bad = _write_manifest(
        tmp_path / "se_bad_u3.tsv",
        [*SEQOUT_COLUMNS, "umi_len", "umi_3p_len"],
        [
            {
                **_make_seqout_row(
                    study_gse="GSE_REV",
                    gsm="GSM_SE_BAD",
                    srr="SRR_SE_BAD",
                    assay_type="PRO-cap",
                    library_layout="SINGLE",
                    fastq_path=str(fq_se),
                ),
                "umi_len": "6",
                "umi_3p_len": "6",
            }
        ],
    )
    with pytest.raises(ValueError, match="paired-end"):
        ingest_manifest(db_path, m_se_bad)

    # 2. Switching umi_3p_len 0 -> 6 -> 0 updates library_files (1 mate <-> 2 mates) and
    #    never leaks flavor/umi_*/mate_fastq_* into extra_meta_json.
    cols = [
        *SEQOUT_COLUMNS,
        "flavor",
        "umi_len",
        "umi_3p_len",
        "umi_dedup",
        "mate",
        "mate_fastq_file",
        "mate_fastq_path",
        "mate_fastq_bytes",
        "mate_fastq_md5",
        "mate_fastq_url",
    ]
    m_pe = _write_manifest(
        tmp_path / "pe_toggle.tsv",
        cols,
        [
            {
                **_make_seqout_row(
                    study_gse="GSE_REV",
                    gsm="GSM_PE_TOGGLE",
                    srr="SRR_PE_TOGGLE",
                    assay_type="PRO-cap",
                    library_layout="PAIRED",
                    fastq_path=str(fq_r2),
                ),
                "flavor": "procap_pe_r2",
                "umi_len": "6",
                "umi_3p_len": "0",
                "umi_dedup": "directional",
                "mate": "R2",
                "mate_fastq_file": "pe_R1.fastq.gz",
                "mate_fastq_path": str(fq_r1),
                "mate_fastq_bytes": str(fq_r1.stat().st_size),
                "mate_fastq_md5": "md5_r1",
                "mate_fastq_url": "https://example.org/pe_R1.fastq.gz",
            }
        ],
    )
    res0 = ingest_manifest(db_path, m_pe)
    assert res0["n_ingested"] == 1
    with Catalog(db_path, read_only=True) as cat:
        lib0 = cat.query_libraries({"external_id": "GSM_PE_TOGGLE"}, include_files=True)[0]
        assert [f["mate"] for f in lib0["files"]] == ["R2"]
        assert lib0["effective_reads"] == 1  # both reads share 5' UMI AAAAAA
        for leaked in (
            "flavor",
            "umi_len",
            "umi_3p_len",
            "mate_fastq_file",
            "mate_fastq_path",
            "mate_fastq_bytes",
            "mate_fastq_md5",
            "mate_fastq_url",
        ):
            assert leaked not in lib0["extra_meta"]
        assert lib0["extra_meta"]["umi_dedup"] == "directional"

    # Toggle umi_3p_len 0 -> 6 without replace raises; with replace=True indexes both R1 & R2
    with pytest.raises(ValueError, match="UMI"):
        ingest_manifest(db_path, m_pe, umi_3p_len=6)

    res6 = ingest_manifest(db_path, m_pe, umi_3p_len=6, replace=True)
    assert res6["n_ingested"] == 1
    with Catalog(db_path, read_only=True) as cat:
        lib6 = cat.query_libraries({"external_id": "GSM_PE_TOGGLE"}, include_files=True)[0]
        assert sorted(f["mate"] for f in lib6["files"]) == ["R1", "R2"]
        assert lib6["effective_reads"] == 2  # distinct 3' UMIs CCCCCC vs TTTTTT
        assert lib6["extra_meta"]["umi_3p_len"] == 6
        assert "mate_fastq_file" not in lib6["extra_meta"]
        assert "mate_fastq_url" not in lib6["extra_meta"]

    # Toggle umi_3p_len 6 -> 0 with replace=True returns to 1 mate (R2 only)
    res_back = ingest_manifest(db_path, m_pe, umi_3p_len=0, replace=True)
    assert res_back["n_ingested"] == 1
    with Catalog(db_path, read_only=True) as cat:
        lib_back = cat.query_libraries({"external_id": "GSM_PE_TOGGLE"}, include_files=True)[0]
        assert [f["mate"] for f in lib_back["files"]] == ["R2"]
        assert "umi_3p_len" not in lib_back["extra_meta"]


def test_form3_out_of_order_multilane_srr_matching_and_partial_srr_rejection(
    tmp_path: Path, fastq_writer
) -> None:
    """[MED-03] / [MED-10] Form 3 matches lanes by SRR out-of-order and rejects partial SRRs."""
    from nasca.query import NascaDB

    db_path = tmp_path / "form3_srr_db"
    db = NascaDB(db_path)
    db.init(k=20)

    # Distinct read IDs per lane (@l1_* vs @l2_*) guarantee positional mismatch would fail in Rust.
    fq_l1_r2 = fastq_writer(
        "f3_L1_R2.fastq.gz",
        [
            ("@l1_r1/2", "AAAAAA" + KMER_A + "GGGG", "I" * 30),
            ("@l1_r2/2", "AAAAAA" + KMER_A + "TTTT", "I" * 30),
        ],
    )
    fq_l1_r1 = fastq_writer(
        "f3_L1_R1.fastq.gz",
        [
            ("@l1_r1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@l1_r2/1", "CCCCCAACTGACTGACTG", "I" * 18),
        ],
    )
    fq_l2_r2 = fastq_writer(
        "f3_L2_R2.fastq.gz",
        [("@l2_r1/2", "TTTTTT" + KMER_B + "AAAA", "I" * 30)],
    )
    fq_l2_r1 = fastq_writer(
        "f3_L2_R1.fastq.gz",
        [("@l2_r1/1", "GGGGGGACTGACTGACTG", "I" * 18)],
    )

    cols = [*SEQOUT_COLUMNS, "mate", "umi_len", "umi_3p_len", "umi_dedup"]

    # 1. Out-of-order multi-lane SRR matching: R2 rows are [L1, L2], R1 rows are [L2, L1].
    m_ooo = _write_manifest(
        tmp_path / "form3_ooo.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_F3",
                gsm="GSM_F3_OOO",
                srr="SRR_L1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R2",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l1_r2),
                fastq_md5="m_l1_r2",
            ),
            _make_seqout_row(
                study_gse="GSE_F3",
                gsm="GSM_F3_OOO",
                srr="SRR_L2",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R2",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l2_r2),
                fastq_md5="m_l2_r2",
            ),
            _make_seqout_row(
                study_gse="GSE_F3",
                gsm="GSM_F3_OOO",
                srr="SRR_L2",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R1",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l2_r1),
                fastq_md5="m_l2_r1",
            ),
            _make_seqout_row(
                study_gse="GSE_F3",
                gsm="GSM_F3_OOO",
                srr="SRR_L1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R1",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l1_r1),
                fastq_md5="m_l1_r1",
            ),
        ],
    )
    res_ooo = ingest_manifest(db_path, m_ooo)
    assert res_ooo["n_ingested"] == 1
    with Catalog(db_path, read_only=True) as cat:
        lib = cat.query_libraries({"external_id": "GSM_F3_OOO"}, include_files=True)[0]
        assert lib["kept_reads"] == 3
        assert lib["effective_reads"] == 2
        file_pairs = [(f["run_accession"], f["mate"], f["fastq_path"]) for f in lib["files"]]
        assert file_pairs == [
            ("SRR_L1", "R2", str(fq_l1_r2)),
            ("SRR_L1", "R1", str(fq_l1_r1)),
            ("SRR_L2", "R2", str(fq_l2_r2)),
            ("SRR_L2", "R1", str(fq_l2_r1)),
        ]
    qres = db.query(sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)])
    assert qres.total_counts.toarray().tolist() == [[1, 1]]

    # 2. Partial SRR values across mate rows must raise ValueError (never silently zip).
    partial_cases = [
        # Companion missing SRR on one lane (target=["SRR_P1","SRR_P2"], comp=["SRR_P2",""])
        [("SRR_P1", "R2", fq_l1_r2), ("SRR_P2", "R2", fq_l2_r2), ("SRR_P2", "R1", fq_l2_r1), ("", "R1", fq_l1_r1)],
        # Target missing SRR on one lane
        [("", "R2", fq_l1_r2), ("SRR_P2", "R2", fq_l2_r2), ("SRR_P1", "R1", fq_l1_r1), ("SRR_P2", "R1", fq_l2_r1)],
        # Single-lane partial SRR
        [("SRR_P1", "R2", fq_l1_r2), ("", "R1", fq_l1_r1)],
    ]
    for idx, spec in enumerate(partial_cases):
        m_partial = _write_manifest(
            tmp_path / f"form3_partial_{idx}.tsv",
            cols,
            [
                _make_seqout_row(
                    study_gse="GSE_F3",
                    gsm=f"GSM_F3_PARTIAL_{idx}",
                    srr=srr_val,
                    assay_type="PRO-cap",
                    library_layout="PAIRED",
                    mate=mate_val,
                    umi_len="6",
                    umi_3p_len="6",
                    umi_dedup="directional",
                    fastq_path=str(fq_val),
                )
                for srr_val, mate_val, fq_val in spec
            ],
        )
        with pytest.raises(ValueError, match="partially populated 'srr'"):
            ingest_manifest(db_path, m_partial)

    # 3. All-empty SRR (GSM-only Form 3) still pairs positionally and succeeds.
    m_nosrr = _write_manifest(
        tmp_path / "form3_nosrr.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_F3",
                gsm="GSM_F3_NOSRR",
                srr="",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R2",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l1_r2),
                fastq_md5="m_ns_l1_r2",
            ),
            _make_seqout_row(
                study_gse="GSE_F3",
                gsm="GSM_F3_NOSRR",
                srr="",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R1",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_l1_r1),
                fastq_md5="m_ns_l1_r1",
            ),
        ],
    )
    res_nosrr = ingest_manifest(db_path, m_nosrr)
    assert res_nosrr["n_ingested"] == 1


def test_index_library_auto_infers_paired_layout_from_mate_fastq_paths(
    tmp_path: Path, fastq_writer
) -> None:
    """[MED-04] index_library infers PAIRED layout when mate_fastq_paths is non-empty."""
    db_path = tmp_path / "auto_mate_db"
    init_db(db_path, k=20)

    fq_r2 = fastq_writer(
        "auto_sig_R2.fastq.gz",
        [
            ("@r1/2", "AAAAAA" + KMER_A + "GGGG", "I" * 30),
            ("@r2/2", "AAAAAA" + KMER_A + "TTTT", "I" * 30),
            ("@r3/2", "TTTTTT" + KMER_B + "CCCC", "I" * 30),
        ],
    )
    fq_r1 = fastq_writer(
        "auto_sig_R1.fastq.gz",
        [
            ("@r1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@r2/1", "CCCCCAACTGACTGACTG", "I" * 18),
            ("@r3/1", "GGGGGGACTGACTGACTG", "I" * 18),
        ],
    )
    fq_ctrl_r2 = fastq_writer(
        "auto_ctrl_R2.fastq.gz",
        [("@c1/2", "AAAAAA" + KMER_C + "GGGG", "I" * 30)],
    )
    fq_ctrl_r1 = fastq_writer(
        "auto_ctrl_R1.fastq.gz",
        [("@c1/1", "CCCCCCACTGACTGACTG", "I" * 18)],
    )

    # No metadata={"library_layout": "PAIRED"} passed; flavor="auto" must infer PAIRED -> procap_pe_r2.
    res = index_library(
        db_path,
        [fq_r2],
        external_id="AUTO_MATE_SIG",
        assay_type="PRO-cap",
        flavor="auto",
        mate_fastq_paths=[fq_r1],
        umi_len=6,
        umi_3p_len=6,
    )
    assert res["skipped"] is False
    assert res["qc"]["kept_reads"] == 3
    assert res["qc"]["effective_reads"] == 2

    res_ctrl = index_library(
        db_path,
        [fq_ctrl_r2],
        external_id="AUTO_MATE_CTRL",
        assay_type="PRO-cap_TAP-minus",
        flavor="auto",
        mate_fastq_paths=[fq_ctrl_r1],
        umi_len=6,
        umi_3p_len=6,
    )
    assert res_ctrl["skipped"] is False

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        sig = by_ext["AUTO_MATE_SIG"]
        ctrl = by_ext["AUTO_MATE_CTRL"]
        assert sig["flavor"] == "procap_pe_r2"
        assert sig["library_layout"] == "PAIRED"
        assert sig["umi_len"] == 6
        assert sig["extra_meta"]["umi_3p_len"] == 6
        assert sorted(f["mate"] for f in sig["files"]) == ["R1", "R2"]
        assert ctrl["flavor"] == "procap_tap_minus_pe_r2"
        assert ctrl["library_layout"] == "PAIRED"

    # Explicit SE flavor with mate_fastq_paths conflicts with inferred PAIRED layout.
    with pytest.raises(ValueError, match="SINGLE"):
        index_library(
            db_path,
            [fq_r2],
            external_id="AUTO_MATE_SE_CONFLICT",
            assay_type="PRO-cap",
            flavor="procap_se",
            mate_fastq_paths=[fq_r1],
            umi_len=6,
            umi_3p_len=6,
        )


def test_index_library_umi_none_empty_safe_handling_and_flavor_defaults_parity(
    tmp_path: Path, fastq_writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[MED-05] / [LOW-02] Safe UMI None/'' handling, MAX_TOTAL_UMI_LEN export, flavor_defaults fallback."""
    import nasca.ingest as ingest_mod

    assert ingest_mod.MAX_TOTAL_UMI_LEN == core.MAX_TOTAL_UMI_LEN == 32

    db_path = tmp_path / "umi_none_defaults_db"
    init_db(db_path, k=20)

    fq_plain = fastq_writer(
        "plain_se.fastq.gz",
        [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq_r2 = fastq_writer(
        "u3_only_R2.fastq.gz",
        [
            ("@p1/2", KMER_A + "GGGG", "I" * 24),
            ("@p2/2", KMER_A + "TTTT", "I" * 24),
        ],
    )
    fq_r1 = fastq_writer(
        "u3_only_R1.fastq.gz",
        [
            ("@p1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@p2/1", "CCCCCCACTGACTGACTG", "I" * 18),
        ],
    )

    # 1. None and empty/whitespace strings default safely (never AssertionError or TypeError).
    r_none = index_library(
        db_path,
        [fq_plain],
        external_id="UMI_NONE",
        assay_type="csRNA-seq",
        umi_len=None,
        umi_3p_len=None,
        umi_dedup=None,
    )
    assert r_none["skipped"] is False

    empty_u5: Any = ""
    empty_u3: Any = "   "
    r_empty = index_library(
        db_path,
        [fq_plain],
        external_id="UMI_EMPTY",
        assay_type="csRNA-seq",
        umi_len=empty_u5,
        umi_3p_len=empty_u3,
        umi_dedup="",
    )
    assert r_empty["skipped"] is False

    r_u5_none_u3_set = index_library(
        db_path,
        [fq_r2],
        external_id="UMI_U5_NONE_U3_6",
        assay_type="PRO-cap",
        flavor="auto",
        mate_fastq_paths=[fq_r1],
        umi_len=None,
        umi_3p_len=6,
        umi_dedup=None,
    )
    assert r_u5_none_u3_set["skipped"] is False
    assert r_u5_none_u3_set["qc"]["effective_reads"] == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        for ext in ("UMI_NONE", "UMI_EMPTY"):
            assert by_ext[ext]["umi_len"] == 0
            assert "umi_3p_len" not in by_ext[ext]["extra_meta"]
            assert "umi_dedup" not in by_ext[ext]["extra_meta"]
        u3_lib = by_ext["UMI_U5_NONE_U3_6"]
        assert u3_lib["umi_len"] == 0
        assert u3_lib["extra_meta"]["umi_3p_len"] == 6
        assert u3_lib["extra_meta"]["umi_dedup"] == "directional"

    # Invalid UMI arguments raise ValueError cleanly.
    bad_umi_cases: tuple[dict[str, Any], ...] = (
        {"umi_len": True},
        {"umi_3p_len": False},
        {"umi_len": -1},
        {"umi_len": 33},
        {"umi_len": "not_an_int"},
        {"umi_dedup": "unknown"},
    )
    for kwargs in bad_umi_cases:
        with pytest.raises(ValueError):
            index_library(db_path, [fq_plain], external_id="UMI_BAD", **kwargs)

    # 2. [LOW-02] Fallback UMI defaults derive from flavor_defaults(resolved_flavor) and validate after resolution.
    fq_4bp_umi = fastq_writer(
        "fdef_4bp.fastq.gz",
        [
            ("@d1", "AAAA" + KMER_A + ADAPTER, "I" * (4 + 20 + len(ADAPTER))),
            ("@d2", "AAAC" + KMER_A + ADAPTER, "I" * (4 + 20 + len(ADAPTER))),
        ],
    )
    orig_flavor_defaults = ingest_mod.flavor_defaults

    def _custom_umi_defaults(name: str) -> dict[str, object]:
        d = dict(orig_flavor_defaults(name))
        if name == "procap_se":
            d["umi_len"] = 4
            d["umi_3p_len"] = 0
            d["umi_dedup"] = "exact"
        return d

    monkeypatch.setattr(ingest_mod, "flavor_defaults", _custom_umi_defaults)

    res_idx_def = index_library(
        db_path,
        [fq_4bp_umi],
        external_id="FDEF_IDX",
        assay_type="PRO-cap",
        flavor="procap_se",
    )
    assert res_idx_def["qc"]["effective_reads"] == 2  # 4-bp UMI + exact mode keeps AAAA & AAAC distinct

    m_fdef = _write_manifest(
        tmp_path / "fdef.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                study_gse="GSE_FDEF",
                gsm="GSM_FDEF_MANIFEST",
                srr="SRR_FDEF",
                assay_type="PRO-cap",
                library_layout="SINGLE",
                fastq_path=str(fq_4bp_umi),
                fastq_md5="md5_fdef",
            )
        ],
    )
    res_man_def = ingest_manifest(db_path, m_fdef)
    assert res_man_def["n_ingested"] == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        for ext in ("FDEF_IDX", "GSM_FDEF_MANIFEST"):
            assert by_ext[ext]["umi_len"] == 4
            assert by_ext[ext]["extra_meta"]["umi_dedup"] == "exact"
            assert by_ext[ext]["effective_reads"] == 2

    # Post-flavor validation rejects invalid combined UMI defaults from flavor_defaults.
    def _overflow_umi_defaults(name: str) -> dict[str, object]:
        d = dict(orig_flavor_defaults(name))
        if name == "procap_se":
            d["umi_len"] = 20
            d["umi_3p_len"] = 15
        return d

    monkeypatch.setattr(ingest_mod, "flavor_defaults", _overflow_umi_defaults)
    with pytest.raises(ValueError, match="exceeds maximum"):
        index_library(db_path, [fq_4bp_umi], external_id="FDEF_BAD_IDX", assay_type="PRO-cap")
    with pytest.raises(ValueError, match="exceeds maximum"):
        ingest_manifest(db_path, m_fdef, replace=True)


def test_min_count_upfront_validation_in_ingest_manifest_and_index_library(
    tmp_path: Path, fastq_writer
) -> None:
    """[MED-08] Upfront min_count >= 1 validation (rejecting 0, <0, bool, non-int)."""
    db_path = tmp_path / "min_count_db"
    init_db(db_path, k=20)

    fq = fastq_writer("mc.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    manifest = _write_manifest(
        tmp_path / "mc.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_MC1",
                srr="SRR_MC1",
                assay_type="csRNA-seq",
                fastq_path=str(fq),
                fastq_md5="md5_mc1",
            )
        ],
    )

    bad_values: tuple[Any, ...] = (0, -1, True, False, 1.5, "1")
    for bad in bad_values:
        with pytest.raises(ValueError, match="min_count must be an integer >= 1"):
            index_library(db_path, [fq], external_id="IDX_MC_BAD", min_count=bad)
        with pytest.raises(ValueError, match="min_count must be an integer >= 1"):
            ingest_manifest(db_path, manifest, min_count=bad)

    # Ingest once, then verify 0-new-library (all-skipped) manifest STILL validates min_count upfront.
    assert ingest_manifest(db_path, manifest, min_count=1)["n_ingested"] == 1
    for bad in bad_values:
        with pytest.raises(ValueError, match="min_count must be an integer >= 1"):
            ingest_manifest(db_path, manifest, min_count=bad)
        with pytest.raises(ValueError, match="min_count must be an integer >= 1"):
            index_library(db_path, [fq], external_id="GSM_MC1", min_count=bad)


def test_index_library_single_pass_pairing_validation_via_catalog_helper(
    tmp_path: Path, fastq_writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """[LOW-10] index_library uses validate_pairing_link / resolve_paired_controls without redundant update_metadata."""
    import nasca.catalog as catalog_mod
    import nasca.ingest as ingest_mod

    db_path = tmp_path / "low10_db"
    init_db(db_path, k=20)

    fq_ctrl = fastq_writer("c.fastq.gz", [("@c1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_sig = fastq_writer("s.fastq.gz", [("@s1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])

    index_library(
        db_path, [fq_ctrl], external_id="CTRL_L10", assay_type="csRNA-seq_input", flavor="csrna_input_se"
    )
    index_library(db_path, [fq_sig], external_id="SIG_L10", assay_type="csRNA-seq", flavor="csrna_se")

    validate_calls = 0
    orig_validate = catalog_mod.validate_pairing_link

    def _counting_validate(*args, **kwargs):
        nonlocal validate_calls
        validate_calls += 1
        return orig_validate(*args, **kwargs)

    def _forbid_update_metadata(*args, **kwargs):
        raise AssertionError("index_library should not invoke redundant Catalog.update_metadata")

    monkeypatch.setattr(catalog_mod, "validate_pairing_link", _counting_validate)
    monkeypatch.setattr(ingest_mod, "validate_pairing_link", _counting_validate)
    monkeypatch.setattr(Catalog, "update_metadata", _forbid_update_metadata)

    # Unchanged re-link validates pairing ONCE (not twice via _resolve_paired_control_id + update_metadata).
    res = index_library(
        db_path,
        [fq_sig],
        external_id="SIG_L10",
        assay_type="csRNA-seq",
        flavor="csrna_se",
        paired_control_id="CTRL_L10",
    )
    assert res["skipped"] is True
    assert validate_calls == 1

    # New paired library also validates pairing ONCE before counting.
    validate_calls = 0
    res_new = index_library(
        db_path,
        [fq_sig],
        external_id="SIG_L10_NEW",
        assay_type="csRNA-seq",
        flavor="csrna_se",
        paired_control_id="CTRL_L10",
    )
    assert res_new["skipped"] is False
    assert validate_calls == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        ctrl_id = by_ext["CTRL_L10"]["library_id"]
        assert by_ext["SIG_L10"]["paired_control_library_id"] == ctrl_id
        assert by_ext["SIG_L10_NEW"]["paired_control_library_id"] == ctrl_id


def test_nascadb_wrappers_forward_umi_and_mate_fastq_paths(
    tmp_path: Path, fastq_writer
) -> None:
    """[MED-10] NascaDB.index_library and NascaDB.ingest_manifest forward UMI & mate_fastq_paths."""
    from nasca.query import NascaDB

    db_path = tmp_path / "nascadb_umi_db"
    db = NascaDB(db_path)
    db.init(k=20)

    # r1 & r2 share exact 5'+3' UMI; r3 differs by Hamming-1 on 3' UMI (collapses in directional, kept in exact).
    fq_r2 = fastq_writer(
        "wrap_R2.fastq.gz",
        [
            ("@r1/2", "AAAAAA" + KMER_A + "GGGG", "I" * 30),
            ("@r2/2", "AAAAAA" + KMER_A + "CCCC", "I" * 30),
            ("@r3/2", "AAAAAA" + KMER_A + "TTTT", "I" * 30),
            ("@r4/2", "TTTTTT" + KMER_B + "AAAA", "I" * 30),
        ],
    )
    fq_r1 = fastq_writer(
        "wrap_R1.fastq.gz",
        [
            ("@r1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@r2/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@r3/1", "CCCCCAACTGACTGACTG", "I" * 18),
            ("@r4/1", "GGGGGGACTGACTGACTG", "I" * 18),
        ],
    )

    res_idx = db.index_library(
        fastq_paths=[fq_r2],
        external_id="DB_IDX_EXACT",
        assay_type="PRO-cap",
        flavor="procap_pe_r2",
        mate_fastq_paths=[fq_r1],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="exact",
    )
    assert res_idx["skipped"] is False
    assert res_idx["qc"]["kept_reads"] == 4
    assert res_idx["qc"]["effective_reads"] == 3  # KMER_A=2 (exact), KMER_B=1

    cols = [*SEQOUT_COLUMNS, "mate", "mate_fastq_path"]
    manifest = _write_manifest(
        tmp_path / "wrap_manifest.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_WRAP",
                gsm="DB_MAN_DIR",
                srr="SRR_WRAP1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                mate="R2",
                fastq_path=str(fq_r2),
                fastq_md5="md5_wrap_r2",
                mate_fastq_path=str(fq_r1),
            ),
        ],
    )
    res_man = db.ingest_manifest(
        manifest,
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    assert res_man["n_ingested"] == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        idx_lib = by_ext["DB_IDX_EXACT"]
        man_lib = by_ext["DB_MAN_DIR"]
        assert idx_lib["umi_len"] == 6
        assert idx_lib["extra_meta"]["umi_3p_len"] == 6
        assert idx_lib["extra_meta"]["umi_dedup"] == "exact"
        assert sorted(f["mate"] for f in idx_lib["files"]) == ["R1", "R2"]
        assert man_lib["umi_len"] == 6
        assert man_lib["extra_meta"]["umi_3p_len"] == 6
        assert man_lib["extra_meta"]["umi_dedup"] == "directional"
        assert man_lib["effective_reads"] == 2  # KMER_A=1 (directional), KMER_B=1
        assert sorted(f["mate"] for f in man_lib["files"]) == ["R1", "R2"]

    qres = db.query(sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)])
    rows = {
        ext: qres.total_counts[i].toarray().ravel().tolist()
        for i, ext in enumerate(qres.obs["external_id"].to_list())
    }
    assert rows["DB_IDX_EXACT"] == [2, 1]
    assert rows["DB_MAN_DIR"] == [1, 1]


def test_umi_3p_only_and_32bp_boundaries_through_ingest_and_index(
    tmp_path: Path, fastq_writer
) -> None:
    """[MED-10] 3'-only (0, 6) and 32-bp (16, 16) / (32, 0) UMI boundaries."""
    from nasca.query import NascaDB

    db_path = tmp_path / "umi_bounds_db"
    db = NascaDB(db_path)
    db.init(k=20)

    # 1. 3'-only UMI (umi_len=0, umi_3p_len=6): TSS begins immediately at base 0 of R2.
    fq_u3_r2 = fastq_writer(
        "u3_R2.fastq.gz",
        [
            ("@a1/2", KMER_A + "GGGG", "I" * 24),
            ("@a2/2", KMER_A + "CCCC", "I" * 24),
            ("@a3/2", KMER_A + "TTTT", "I" * 24),
            ("@b1/2", KMER_B + "AAAA", "I" * 24),
        ],
    )
    fq_u3_r1 = fastq_writer(
        "u3_R1.fastq.gz",
        [
            ("@a1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@a2/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@a3/1", "CCCCCAACTGACTGACTG", "I" * 18),
            ("@b1/1", "GGGGGGACTGACTGACTG", "I" * 18),
        ],
    )

    # 2. 16+16 = 32-bp dual UMI boundary (Hamming-1 at base 15 of 3' UMI -> total bit pos 31).
    u16_5p = "ACGTACGTACGTACGT"
    u16_3p_a = "CCCCCCCCCCCCCCCC"
    u16_3p_b = "CCCCCCCCCCCCCCCA"
    u16_3p_c = "TTTTTTTTTTTTTTTT"
    fq_16_r2 = fastq_writer(
        "u16_R2.fastq.gz",
        [
            ("@m1/2", u16_5p + KMER_A + "GGGG", "I" * 40),
            ("@m2/2", u16_5p + KMER_A + "CCCC", "I" * 40),
            ("@m3/2", u16_5p + KMER_A + "TTTT", "I" * 40),
            ("@m4/2", u16_5p + KMER_B + "AAAA", "I" * 40),
        ],
    )
    fq_16_r1 = fastq_writer(
        "u16_R1.fastq.gz",
        [
            ("@m1/1", u16_3p_a + "ACGTACGT", "I" * 24),
            ("@m2/1", u16_3p_a + "ACGTACGT", "I" * 24),
            ("@m3/1", u16_3p_b + "ACGTACGT", "I" * 24),
            ("@m4/1", u16_3p_c + "ACGTACGT", "I" * 24),
        ],
    )

    # 3. 32+0 = 32-bp 5'-only UMI boundary (Hamming-1 at base 31).
    u32_a = "ACGTACGTACGTACGTACGTACGTACGTACGT"
    u32_b = "ACGTACGTACGTACGTACGTACGTACGTACGA"
    u32_c = "TTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT"
    fq_32_se = fastq_writer(
        "u32_se.fastq.gz",
        [
            ("@s1", u32_a + KMER_A + "GGGG", "I" * 56),
            ("@s2", u32_a + KMER_A + "CCCC", "I" * 56),
            ("@s3", u32_b + KMER_A + "TTTT", "I" * 56),
            ("@s4", u32_c + KMER_B + "AAAA", "I" * 56),
        ],
    )

    # Index via index_library
    r_idx_u3 = index_library(
        db_path,
        [fq_u3_r2],
        external_id="IDX_U0_U6",
        assay_type="PRO-cap",
        flavor="procap_pe_r2",
        mate_fastq_paths=[fq_u3_r1],
        umi_len=0,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    assert r_idx_u3["qc"]["effective_reads"] == 2

    r_idx_16 = index_library(
        db_path,
        [fq_16_r2],
        external_id="IDX_U16_U16",
        assay_type="PRO-cap",
        flavor="procap_pe_r2",
        mate_fastq_paths=[fq_16_r1],
        umi_len=16,
        umi_3p_len=16,
        umi_dedup="directional",
    )
    assert r_idx_16["qc"]["effective_reads"] == 2

    r_idx_32 = index_library(
        db_path,
        [fq_32_se],
        external_id="IDX_U32_U0",
        assay_type="PRO-cap",
        flavor="procap_se",
        umi_len=32,
        umi_3p_len=0,
        umi_dedup="directional",
    )
    assert r_idx_32["qc"]["effective_reads"] == 2

    # Ingest all three boundary configs via ingest_manifest as well
    cols = [*SEQOUT_COLUMNS, "umi_len", "umi_3p_len", "umi_dedup", "mate_fastq_path"]
    manifest = _write_manifest(
        tmp_path / "umi_bounds.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_BOUNDS",
                gsm="MAN_U0_U6",
                srr="SRR_B1",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                umi_len="0",
                umi_3p_len="6",
                umi_dedup="exact",
                fastq_path=str(fq_u3_r2),
                fastq_md5="mb1",
                mate_fastq_path=str(fq_u3_r1),
            ),
            _make_seqout_row(
                study_gse="GSE_BOUNDS",
                gsm="MAN_U16_U16",
                srr="SRR_B2",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                umi_len="16",
                umi_3p_len="16",
                umi_dedup="exact",
                fastq_path=str(fq_16_r2),
                fastq_md5="mb2",
                mate_fastq_path=str(fq_16_r1),
            ),
            _make_seqout_row(
                study_gse="GSE_BOUNDS",
                gsm="MAN_U32_U0",
                srr="SRR_B3",
                assay_type="PRO-cap",
                library_layout="SINGLE",
                umi_len="32",
                umi_3p_len="0",
                umi_dedup="exact",
                fastq_path=str(fq_32_se),
                fastq_md5="mb3",
                mate_fastq_path="",
            ),
        ],
    )
    res_m = ingest_manifest(db_path, manifest)
    assert res_m["n_ingested"] == 3

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        assert by_ext["IDX_U0_U6"]["umi_len"] == 0
        assert by_ext["IDX_U0_U6"]["extra_meta"]["umi_3p_len"] == 6
        assert by_ext["IDX_U16_U16"]["umi_len"] == 16
        assert by_ext["IDX_U16_U16"]["extra_meta"]["umi_3p_len"] == 16
        assert by_ext["IDX_U32_U0"]["umi_len"] == 32
        assert "umi_3p_len" not in by_ext["IDX_U32_U0"]["extra_meta"]
        assert by_ext["MAN_U0_U6"]["effective_reads"] == 3
        assert by_ext["MAN_U16_U16"]["effective_reads"] == 3
        assert by_ext["MAN_U32_U0"]["effective_reads"] == 3

    qres = db.query(sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)])
    counts = {
        ext: qres.total_counts[i].toarray().ravel().tolist()
        for i, ext in enumerate(qres.obs["external_id"].to_list())
    }
    assert counts["IDX_U0_U6"] == [1, 1]
    assert counts["IDX_U16_U16"] == [1, 1]
    assert counts["IDX_U32_U0"] == [1, 1]
    assert counts["MAN_U0_U6"] == [2, 1]
    assert counts["MAN_U16_U16"] == [2, 1]
    assert counts["MAN_U32_U0"] == [2, 1]

    # Boundary rejection at total UMI length 33
    with pytest.raises(ValueError, match="exceeds maximum 32"):
        index_library(
            db_path,
            [fq_16_r2],
            external_id="OVERFLOW_33",
            assay_type="PRO-cap",
            flavor="procap_pe_r2",
            mate_fastq_paths=[fq_16_r1],
            umi_len=17,
            umi_3p_len=16,
        )


def test_non_procap_paired_flavors_with_3p_umi(tmp_path: Path, fastq_writer) -> None:
    """[MED-10] csrna_pe_r1, grocap_pe_r1, and grocap_pe_r2 support umi_3p_len > 0 end-to-end."""
    from nasca.query import NascaDB

    db_path = tmp_path / "non_procap_u3_db"
    db = NascaDB(db_path)
    db.init(k=20)

    # TSS-mate reads (R1 for csrna_pe_r1 / grocap_pe_r1; R2 for grocap_pe_r2):
    # Include the 6-bp 3' UMI upstream of the 3' adapter so read-through trimming leaves the 20-bp k-mer.
    # r1 & r2 share 5' UMI AAAAAA on KMER_A, distinct 3' UMI CCCCCC vs TTTTTT on companion mate -> 2 molecules!
    # r3 shares 5' UMI AAAAAA and Hamming-1 3' UMI CCCCCA -> collapses into r1 under directional (kept in exact).
    tss_records = [
        ("@r1/1", "AAAAAA" + KMER_A + "GGGGGG" + ADAPTER, "I" * (6 + 20 + 6 + len(ADAPTER))),
        ("@r2/1", "AAAAAA" + KMER_A + "AAAAAA" + ADAPTER, "I" * (6 + 20 + 6 + len(ADAPTER))),
        ("@r3/1", "AAAAAA" + KMER_A + "TGGGGG" + ADAPTER, "I" * (6 + 20 + 6 + len(ADAPTER))),
        ("@r4/1", "GGGGGG" + KMER_B + "TTTTTT" + ADAPTER, "I" * (6 + 20 + 6 + len(ADAPTER))),
    ]
    comp_records = [
        ("@r1/2", "CCCCCCACTGACTGACTG", "I" * 18),
        ("@r2/2", "TTTTTTACTGACTGACTG", "I" * 18),
        ("@r3/2", "CCCCCAACTGACTGACTG", "I" * 18),
        ("@r4/2", "AAAAAAACTGACTGACTG", "I" * 18),
    ]

    fq_r1_tss = fastq_writer("r1tss_R1.fastq.gz", tss_records)
    fq_r2_comp = fastq_writer("r1tss_R2.fastq.gz", comp_records)
    fq_r2_tss = fastq_writer(
        "r2tss_R2.fastq.gz",
        [(hdr.replace("/1", "/2"), seq, qual) for hdr, seq, qual in tss_records],
    )
    fq_r1_comp = fastq_writer(
        "r2tss_R1.fastq.gz",
        [(hdr.replace("/2", "/1"), seq, qual) for hdr, seq, qual in comp_records],
    )

    # 1. csrna_pe_r1 via index_library (TSS=R1, companion=R2)
    r_cs = index_library(
        db_path,
        [fq_r1_tss],
        external_id="CSRNA_PE_R1_U3",
        assay_type="csRNA-seq",
        flavor="csrna_pe_r1",
        mate_fastq_paths=[fq_r2_comp],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    assert r_cs["qc"]["kept_reads"] == 4
    assert r_cs["qc"]["effective_reads"] == 3  # KMER_A: CCCCCC(absorbs CCCCCA) + TTTTTT = 2; KMER_B = 1

    # 2. grocap_pe_r1 (TSS=R1, companion=R2) and grocap_pe_r2 (TSS=R2, companion=R1) via ingest_manifest
    cols = [*SEQOUT_COLUMNS, "flavor", "umi_len", "umi_3p_len", "umi_dedup"]
    manifest = _write_manifest(
        tmp_path / "non_procap_u3.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_NP_U3",
                gsm="GROCAP_PE_R1_U3",
                srr="SRR_G1",
                assay_type="GRO-cap",
                library_layout="PAIRED",
                flavor="grocap_pe_r1",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=f"{fq_r1_tss};{fq_r2_comp}",
                fastq_bytes=f"{fq_r1_tss.stat().st_size};{fq_r2_comp.stat().st_size}",
                fastq_md5="mg1_r1;mg1_r2",
            ),
            _make_seqout_row(
                study_gse="GSE_NP_U3",
                gsm="GROCAP_PE_R2_U3",
                srr="SRR_G2",
                assay_type="GRO-cap",
                library_layout="PAIRED",
                flavor="grocap_pe_r2",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="exact",
                fastq_path=f"{fq_r1_comp};{fq_r2_tss}",
                fastq_bytes=f"{fq_r1_comp.stat().st_size};{fq_r2_tss.stat().st_size}",
                fastq_md5="mg2_r1;mg2_r2",
            ),
        ],
    )
    res_m = ingest_manifest(db_path, manifest)
    assert res_m["n_ingested"] == 2

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        assert by_ext["CSRNA_PE_R1_U3"]["flavor"] == "csrna_pe_r1"
        assert sorted(f["mate"] for f in by_ext["CSRNA_PE_R1_U3"]["files"]) == ["R1", "R2"]
        assert by_ext["GROCAP_PE_R1_U3"]["flavor"] == "grocap_pe_r1"
        assert by_ext["GROCAP_PE_R1_U3"]["effective_reads"] == 3
        assert sorted(f["mate"] for f in by_ext["GROCAP_PE_R1_U3"]["files"]) == ["R1", "R2"]
        assert by_ext["GROCAP_PE_R2_U3"]["flavor"] == "grocap_pe_r2"
        assert by_ext["GROCAP_PE_R2_U3"]["effective_reads"] == 4  # exact mode keeps CCCCCA separate
        assert sorted(f["mate"] for f in by_ext["GROCAP_PE_R2_U3"]["files"]) == ["R1", "R2"]

    qres = db.query(sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)])
    counts = {
        ext: qres.total_counts[i].toarray().ravel().tolist()
        for i, ext in enumerate(qres.obs["external_id"].to_list())
    }
    assert counts["CSRNA_PE_R1_U3"] == [2, 1]
    assert counts["GROCAP_PE_R1_U3"] == [2, 1]
    assert counts["GROCAP_PE_R2_U3"] == [3, 1]


def test_ingest_manifest_replace_paired_control_umi_repoints_linked_signal(
    tmp_path: Path, fastq_writer
) -> None:
    """[MED-10] Replacing a paired control with altered umi_3p_len/umi_dedup re-points linked signals."""
    from nasca.query import NascaDB

    db_path = tmp_path / "replace_ctrl_repoint_db"
    db = NascaDB(db_path)
    db.init(k=20)

    fq_sig_r2 = fastq_writer(
        "rp_sig_R2.fastq.gz",
        [
            ("@s1/2", "AAAAAA" + KMER_A + "GGGG", "I" * 30),
            ("@s2/2", "TTTTTT" + KMER_B + "CCCC", "I" * 30),
        ],
    )
    fq_sig_r1 = fastq_writer(
        "rp_sig_R1.fastq.gz",
        [
            ("@s1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@s2/1", "GGGGGGACTGACTGACTG", "I" * 18),
        ],
    )
    # Control has 3 reads on KMER_B with identical 5' UMI AAAAAA:
    # - c1/c2: 3' UMI CCCCCC vs CCCCCA (Hamming-1) -> directional(6+6) gives 1; exact(6+6) gives 2;
    #   umi_3p_len=0 (5'-only) collapses all 3 into 1!
    fq_ctrl_r2 = fastq_writer(
        "rp_ctrl_R2.fastq.gz",
        [
            ("@c1/2", "AAAAAA" + KMER_B + "GGGG", "I" * 30),
            ("@c2/2", "AAAAAA" + KMER_B + "CCCC", "I" * 30),
            ("@c3/2", "AAAAAA" + KMER_B + "TTTT", "I" * 30),
        ],
    )
    fq_ctrl_r1 = fastq_writer(
        "rp_ctrl_R1.fastq.gz",
        [
            ("@c1/1", "CCCCCCACTGACTGACTG", "I" * 18),
            ("@c2/1", "CCCCCAACTGACTGACTG", "I" * 18),
            ("@c3/1", "TTTTTTACTGACTGACTG", "I" * 18),
        ],
    )

    cols = [*SEQOUT_COLUMNS, "umi_len", "umi_3p_len", "umi_dedup", "mate_fastq_path"]
    m_init = _write_manifest(
        tmp_path / "rp_init.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_RP",
                gsm="GSM_RP_SIG",
                srr="SRR_RP_SIG",
                assay_type="PRO-cap",
                library_layout="PAIRED",
                paired_sample_gsm="GSM_RP_CTRL",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_sig_r2),
                fastq_md5="md5_rp_sig",
                mate_fastq_path=str(fq_sig_r1),
            ),
            _make_seqout_row(
                study_gse="GSE_RP",
                gsm="GSM_RP_CTRL",
                srr="SRR_RP_CTRL",
                assay_type="PRO-cap_TAP-minus",
                library_layout="PAIRED",
                paired_sample_gsm="GSM_RP_SIG",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="directional",
                fastq_path=str(fq_ctrl_r2),
                fastq_md5="md5_rp_ctrl",
                mate_fastq_path=str(fq_ctrl_r1),
            ),
        ],
    )
    res_init = ingest_manifest(db_path, m_init)
    assert res_init["n_ingested"] == 2
    assert res_init["n_paired"] == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        sig_id_before = by_ext["GSM_RP_SIG"]["library_id"]
        old_ctrl_id = by_ext["GSM_RP_CTRL"]["library_id"]
        assert by_ext["GSM_RP_SIG"]["paired_control_library_id"] == old_ctrl_id
        assert by_ext["GSM_RP_CTRL"]["effective_reads"] == 2  # CCCCCC(absorbs CCCCCA) + TTTTTT

    # Replace ONLY the paired control with umi_dedup="exact" (effective_reads=3), then umi_3p_len=0 (=1).
    m_ctrl_exact = _write_manifest(
        tmp_path / "rp_ctrl_exact.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_RP",
                gsm="GSM_RP_CTRL",
                srr="SRR_RP_CTRL",
                assay_type="PRO-cap_TAP-minus",
                library_layout="PAIRED",
                umi_len="6",
                umi_3p_len="6",
                umi_dedup="exact",
                fastq_path=str(fq_ctrl_r2),
                fastq_md5="md5_rp_ctrl",
                mate_fastq_path=str(fq_ctrl_r1),
            ),
        ],
    )
    res_rep1 = ingest_manifest(db_path, m_ctrl_exact, replace=True)
    assert res_rep1["n_ingested"] == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        ctrl_exact = by_ext["GSM_RP_CTRL"]
        sig_after1 = by_ext["GSM_RP_SIG"]
        assert ctrl_exact["library_id"] != old_ctrl_id
        assert sig_after1["library_id"] == sig_id_before  # Signal library was NOT replaced
        assert sig_after1["paired_control_library_id"] == ctrl_exact["library_id"]  # Re-pointed!
        assert ctrl_exact["extra_meta"]["umi_3p_len"] == 6
        assert ctrl_exact["extra_meta"]["umi_dedup"] == "exact"
        assert ctrl_exact["effective_reads"] == 3

    q1 = db.query(sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)], include_input=True)
    assert q1.obs["paired_control_external_id"].to_list() == ["GSM_RP_CTRL"]
    assert q1.input_counts.toarray().tolist() == [[0, 3]]

    # Replace control again toggling umi_3p_len 6 -> 0 (5'-only UMI) and verify re-pointing again.
    m_ctrl_u3_zero = _write_manifest(
        tmp_path / "rp_ctrl_u3_zero.tsv",
        cols,
        [
            _make_seqout_row(
                study_gse="GSE_RP",
                gsm="GSM_RP_CTRL",
                srr="SRR_RP_CTRL",
                assay_type="PRO-cap_TAP-minus",
                library_layout="PAIRED",
                umi_len="6",
                umi_3p_len="0",
                umi_dedup="directional",
                fastq_path=str(fq_ctrl_r2),
                fastq_md5="md5_rp_ctrl",
                mate_fastq_path="",
            ),
        ],
    )
    res_rep2 = ingest_manifest(db_path, m_ctrl_u3_zero, replace=True)
    assert res_rep2["n_ingested"] == 1

    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries(include_files=True)}
        ctrl_u0 = by_ext["GSM_RP_CTRL"]
        sig_after2 = by_ext["GSM_RP_SIG"]
        assert ctrl_u0["library_id"] != ctrl_exact["library_id"]
        assert sig_after2["library_id"] == sig_id_before
        assert sig_after2["paired_control_library_id"] == ctrl_u0["library_id"]
        assert "umi_3p_len" not in ctrl_u0["extra_meta"]
        assert [f["mate"] for f in ctrl_u0["files"]] == ["R2"]
        assert ctrl_u0["effective_reads"] == 1

    q2 = db.query(sequences=[("loc_a", KMER_A), ("loc_b", KMER_B)], include_input=True)
    assert q2.obs["paired_control_external_id"].to_list() == ["GSM_RP_CTRL"]
    assert q2.input_counts.toarray().tolist() == [[0, 1]]


def test_ingest_manifest_encode_external_id_and_distinct_mate_run_accessions(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db_encode_ids"
    init_db(db_path, k=20)

    r2_adp = "GATCGTCGGACTGTAGAACTCTGAAC"
    fq_r2 = fastq_writer(
        "ENCFF145DNB.fastq.gz",
        [
            ("@r1", "AAACCC" + KMER_A + "GGGTTT" + r2_adp, "I" * (6 + 20 + 6 + len(r2_adp))),
            ("@r2", "AAACCC" + KMER_A + "CCCAAA" + r2_adp, "I" * (6 + 20 + 6 + len(r2_adp))),
        ],
    )
    fq_r1 = fastq_writer(
        "ENCFF811OJB.fastq.gz",
        [
            ("@r1", "TTTGGG" + KMER_B, "I" * 26),
            ("@r2", "GGGTTT" + KMER_B, "I" * 26),
        ],
    )

    cols = [
        "study_accession",
        "external_id",
        "run_accession",
        "mate_run_accession",
        "sample_title",
        "study_title",
        "assay_type",
        "flavor",
        "umi_len",
        "umi_3p_len",
        "umi_dedup",
        "species",
        "organism",
        "taxonomy_id",
        "tissue",
        "replicate",
        "library_layout",
        "mate",
        "platform",
        "fastq_path",
        "fastq_bytes",
        "fastq_md5",
        "mate_fastq_path",
        "mate_fastq_bytes",
        "mate_fastq_md5",
        "encode_lab",
    ]
    manifest = _write_manifest(
        tmp_path / "encode.tsv",
        cols,
        [
            {
                "study_accession": "ENCSR500IHG",
                "external_id": "ENCLB019STD",
                "run_accession": "ENCFF145DNB",
                "mate_run_accession": "ENCFF811OJB",
                "sample_title": "PRO-cap breast tissue (ENCLB019STD)",
                "study_title": "PRO-cap from Homo sapiens breast tissue",
                "assay_type": "PRO-cap",
                "flavor": "procap_pe_r2",
                "umi_len": "6",
                "umi_3p_len": "6",
                "umi_dedup": "directional",
                "species": "human",
                "organism": "Homo sapiens",
                "taxonomy_id": "9606",
                "tissue": "breast",
                "replicate": "bio1_tech2",
                "library_layout": "PAIRED",
                "mate": "R2",
                "platform": "Illumina NovaSeq 6000",
                "fastq_path": str(fq_r2),
                "fastq_bytes": str(fq_r2.stat().st_size),
                "fastq_md5": "md5_r2",
                "mate_fastq_path": str(fq_r1),
                "mate_fastq_bytes": str(fq_r1.stat().st_size),
                "mate_fastq_md5": "md5_r1",
                "encode_lab": "Haiyuan Yu, Cornell",
            }
        ],
    )

    res = ingest_manifest(db_path, manifest)
    assert res["n_ingested"] == 1
    assert res["ingested_libraries"] == ["ENCLB019STD"]

    with Catalog(db_path, read_only=True) as cat:
        libs = cat.query_libraries(include_files=True)
        assert len(libs) == 1
        lib = libs[0]
        assert lib["external_id"] == "ENCLB019STD"
        assert lib["study_accession"] == "ENCSR500IHG"
        assert lib["flavor"] == "procap_pe_r2"
        assert lib["umi_len"] == 6
        assert lib["effective_reads"] == 2
        file_tuples = sorted((f["run_accession"], f["mate"], f["fastq_md5"]) for f in lib["files"])
        assert file_tuples == [
            ("ENCFF145DNB", "R2", "md5_r2"),
            ("ENCFF811OJB", "R1", "md5_r1"),
        ]
        # Generalized ID columns must be consumed, not leaked into extra_meta_json.
        for consumed in ("external_id", "run_accession", "mate_run_accession", "paired_sample_external_id"):
            assert consumed not in lib["extra_meta"]
        assert lib["extra_meta"]["encode_lab"] == "Haiyuan Yu, Cornell"
        assert lib["extra_meta"]["umi_3p_len"] == 6


def test_ingest_manifest_paired_sample_external_id_and_conflict(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db_encode_pair"
    init_db(db_path, k=20)

    fq_sig = fastq_writer("ENCFF_SIG.fastq.gz", [("@s1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_ctrl = fastq_writer("ENCFF_CTRL.fastq.gz", [("@c1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])

    cols = [
        "study_accession",
        "external_id",
        "run_accession",
        "assay_type",
        "paired_sample_external_id",
        "library_layout",
        "fastq_path",
        "fastq_md5",
    ]
    manifest = _write_manifest(
        tmp_path / "encode_pair.tsv",
        cols,
        [
            {
                "study_accession": "ENCSR_CTRL",
                "external_id": "ENCLB_CTRL",
                "run_accession": "ENCFF_CTRL",
                "assay_type": "GRO-cap_TAP-minus",
                "paired_sample_external_id": "",
                "library_layout": "SINGLE",
                "fastq_path": str(fq_ctrl),
                "fastq_md5": "md5_ctrl",
            },
            {
                "study_accession": "ENCSR_SIG",
                "external_id": "ENCLB_SIG",
                "run_accession": "ENCFF_SIG",
                "assay_type": "GRO-cap",
                "paired_sample_external_id": "ENCLB_CTRL",
                "library_layout": "SINGLE",
                "fastq_path": str(fq_sig),
                "fastq_md5": "md5_sig",
            },
        ],
    )
    res = ingest_manifest(db_path, manifest)
    assert res["n_ingested"] == 2
    assert res["n_paired"] == 1
    with Catalog(db_path, read_only=True) as cat:
        by_ext = {l["external_id"]: l for l in cat.query_libraries()}
        assert by_ext["ENCLB_SIG"]["paired_control_library_id"] == by_ext["ENCLB_CTRL"]["library_id"]

    # Conflicting paired_sample_external_id vs paired_sample_gsm must fail.
    bad_pair = _write_manifest(
        tmp_path / "bad_pair.tsv",
        [*cols, "paired_sample_gsm"],
        [
            {
                "study_accession": "ENCSR_SIG2",
                "external_id": "ENCLB_SIG2",
                "run_accession": "ENCFF_SIG2",
                "assay_type": "GRO-cap",
                "paired_sample_external_id": "ENCLB_CTRL",
                "paired_sample_gsm": "GSM_OTHER",
                "library_layout": "SINGLE",
                "fastq_path": str(fq_sig),
                "fastq_md5": "md5_sig",
            },
        ],
    )
    with pytest.raises(ValueError, match="conflicting paired"):
        ingest_manifest(db_path, bad_pair)

    # Duplicate run_accession mapped to two different external_ids must fail.
    dup_run = _write_manifest(
        tmp_path / "dup_run.tsv",
        cols,
        [
            {
                "study_accession": "ENCSR_A",
                "external_id": "ENCLB_A",
                "run_accession": "ENCFF_SHARED",
                "assay_type": "GRO-cap",
                "paired_sample_external_id": "",
                "library_layout": "SINGLE",
                "fastq_path": str(fq_sig),
                "fastq_md5": "md5_a",
            },
            {
                "study_accession": "ENCSR_B",
                "external_id": "ENCLB_B",
                "run_accession": "ENCFF_SHARED",
                "assay_type": "GRO-cap",
                "paired_sample_external_id": "",
                "library_layout": "SINGLE",
                "fastq_path": str(fq_ctrl),
                "fastq_md5": "md5_b",
            },
        ],
    )
    with pytest.raises(ValueError, match="mapped to multiple libraries"):
        ingest_manifest(db_path, dup_run)


def test_ingest_manifest_form3_distinct_per_mate_run_accessions(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db_form3_encode"
    init_db(db_path, k=20)

    r2_adp = "GATCGTCGGACTGTAGAACTCTGAAC"
    fq_r2_l1 = fastq_writer(
        "ENCFF_L1_R2.fastq.gz",
        [("@r1", "AAACCC" + KMER_A + "GGGTTT" + r2_adp, "I" * (6 + 20 + 6 + len(r2_adp)))],
    )
    fq_r1_l1 = fastq_writer("ENCFF_L1_R1.fastq.gz", [("@r1", "TTTGGG" + KMER_B, "I" * 26)])
    fq_r2_l2 = fastq_writer(
        "ENCFF_L2_R2.fastq.gz",
        [("@r2", "GGGAAA" + KMER_A + "CCCAAA" + r2_adp, "I" * (6 + 20 + 6 + len(r2_adp)))],
    )
    fq_r1_l2 = fastq_writer("ENCFF_L2_R1.fastq.gz", [("@r2", "CCCAAA" + KMER_B, "I" * 26)])

    cols = [
        "study_accession",
        "external_id",
        "run_accession",
        "mate_run_accession",
        "assay_type",
        "flavor",
        "umi_len",
        "umi_3p_len",
        "library_layout",
        "mate",
        "fastq_path",
        "fastq_md5",
    ]
    manifest = _write_manifest(
        tmp_path / "form3_encode.tsv",
        cols,
        [
            {
                "study_accession": "ENCSR_F3",
                "external_id": "ENCLB_F3",
                "run_accession": "ENCFF_L1_R2",
                "mate_run_accession": "ENCFF_L1_R1",
                "assay_type": "PRO-cap",
                "flavor": "procap_pe_r2",
                "umi_len": "6",
                "umi_3p_len": "6",
                "library_layout": "PAIRED",
                "mate": "R2",
                "fastq_path": str(fq_r2_l1),
                "fastq_md5": "md5_l1_r2",
            },
            {
                "study_accession": "ENCSR_F3",
                "external_id": "ENCLB_F3",
                "run_accession": "ENCFF_L2_R1",
                "mate_run_accession": "ENCFF_L2_R2",
                "assay_type": "PRO-cap",
                "flavor": "procap_pe_r2",
                "umi_len": "6",
                "umi_3p_len": "6",
                "library_layout": "PAIRED",
                "mate": "R1",
                "fastq_path": str(fq_r1_l2),
                "fastq_md5": "md5_l2_r1",
            },
            {
                "study_accession": "ENCSR_F3",
                "external_id": "ENCLB_F3",
                "run_accession": "ENCFF_L2_R2",
                "mate_run_accession": "ENCFF_L2_R1",
                "assay_type": "PRO-cap",
                "flavor": "procap_pe_r2",
                "umi_len": "6",
                "umi_3p_len": "6",
                "library_layout": "PAIRED",
                "mate": "R2",
                "fastq_path": str(fq_r2_l2),
                "fastq_md5": "md5_l2_r2",
            },
            {
                "study_accession": "ENCSR_F3",
                "external_id": "ENCLB_F3",
                "run_accession": "ENCFF_L1_R1",
                "mate_run_accession": "ENCFF_L1_R2",
                "assay_type": "PRO-cap",
                "flavor": "procap_pe_r2",
                "umi_len": "6",
                "umi_3p_len": "6",
                "library_layout": "PAIRED",
                "mate": "R1",
                "fastq_path": str(fq_r1_l1),
                "fastq_md5": "md5_l1_r1",
            },
        ],
    )
    res = ingest_manifest(db_path, manifest)
    assert res["n_ingested"] == 1
    with Catalog(db_path, read_only=True) as cat:
        lib = cat.query_libraries(include_files=True)[0]
        assert lib["effective_reads"] == 2
        assert sorted((f["run_accession"], f["mate"]) for f in lib["files"]) == [
            ("ENCFF_L1_R1", "R1"),
            ("ENCFF_L1_R2", "R2"),
            ("ENCFF_L2_R1", "R1"),
            ("ENCFF_L2_R2", "R2"),
        ]


def test_form3_negative_fallback_and_asymmetric_mate_run_accession_branches(
    tmp_path: Path, fastq_writer
) -> None:
    """Cover Form-3 fallback pairing, negative guards (F18), and symmetric mate_run_accession (F12)."""
    db_path = tmp_path / "db_form3_branches"
    init_db(db_path, k=20)

    r2_adp = "GATCGTCGGACTGTAGAACTCTGAAC"
    # Distinct read IDs per lane (@l1_* vs @l2_*) ensure Rust fails if lanes are mis-paired.
    fq_l1_r2 = fastq_writer(
        "F3_L1_R2.fastq.gz",
        [("@l1_r1/2", "AAACCC" + KMER_A + "GGGTTT" + r2_adp, "I" * (6 + 20 + 6 + len(r2_adp)))],
    )
    fq_l1_r1 = fastq_writer("F3_L1_R1.fastq.gz", [("@l1_r1/1", "TTTGGG" + KMER_B, "I" * 26)])
    fq_l2_r2 = fastq_writer(
        "F3_L2_R2.fastq.gz",
        [("@l2_r1/2", "GGGAAA" + KMER_C + "CCCAAA" + r2_adp, "I" * (6 + 20 + 6 + len(r2_adp)))],
    )
    fq_l2_r1 = fastq_writer("F3_L2_R1.fastq.gz", [("@l2_r1/1", "CCCAAA" + KMER_D, "I" * 26)])

    cols = [
        "study_accession",
        "external_id",
        "run_accession",
        "mate_run_accession",
        "srr",
        "assay_type",
        "flavor",
        "umi_len",
        "umi_3p_len",
        "library_layout",
        "mate",
        "fastq_path",
        "fastq_md5",
    ]

    def _row(
        ext_id: str,
        mate: str,
        fq: Path,
        *,
        run_acc: str = "",
        mate_run_acc: str = "",
        srr: str = "",
        md5: str = "",
    ) -> dict[str, str]:
        return {
            "study_accession": "ENCSR_F3_EDGE",
            "external_id": ext_id,
            "run_accession": run_acc,
            "mate_run_accession": mate_run_acc,
            "srr": srr,
            "assay_type": "PRO-cap",
            "flavor": "procap_pe_r2",
            "umi_len": "6",
            "umi_3p_len": "6",
            "library_layout": "PAIRED",
            "mate": mate,
            "fastq_path": str(fq),
            "fastq_md5": md5,
        }

    # 1. Valid one-sided mate_run_accession on target (R2) rows only, out-of-order across 2 lanes.
    m_t_only = _write_manifest(
        tmp_path / "f3_t_only.tsv",
        cols,
        [
            _row("ENCLB_T_ONLY", "R2", fq_l1_r2, run_acc="ENCFF_T1_R2", mate_run_acc="ENCFF_T1_R1", md5="m_t1_r2"),
            _row("ENCLB_T_ONLY", "R1", fq_l2_r1, run_acc="ENCFF_T2_R1", mate_run_acc="", md5="m_t2_r1"),
            _row("ENCLB_T_ONLY", "R2", fq_l2_r2, run_acc="ENCFF_T2_R2", mate_run_acc="ENCFF_T2_R1", md5="m_t2_r2"),
            _row("ENCLB_T_ONLY", "R1", fq_l1_r1, run_acc="ENCFF_T1_R1", mate_run_acc="", md5="m_t1_r1"),
        ],
    )
    res_t = ingest_manifest(db_path, m_t_only)
    assert res_t["n_ingested"] == 1
    with Catalog(db_path, read_only=True) as cat:
        lib_t = cat.query_libraries({"external_id": "ENCLB_T_ONLY"}, include_files=True)[0]
        assert lib_t["effective_reads"] == 2
        assert [(f["run_accession"], f["mate"], f["fastq_path"]) for f in lib_t["files"]] == [
            ("ENCFF_T1_R2", "R2", str(fq_l1_r2)),
            ("ENCFF_T1_R1", "R1", str(fq_l1_r1)),
            ("ENCFF_T2_R2", "R2", str(fq_l2_r2)),
            ("ENCFF_T2_R1", "R1", str(fq_l2_r1)),
        ]

    # 2. Valid one-sided mate_run_accession on companion (R1) rows only (reverse fallback), out-of-order.
    m_m_only = _write_manifest(
        tmp_path / "f3_m_only.tsv",
        cols,
        [
            _row("ENCLB_M_ONLY", "R2", fq_l1_r2, run_acc="ENCFF_M1_R2", mate_run_acc="", md5="m_m1_r2"),
            _row("ENCLB_M_ONLY", "R1", fq_l2_r1, run_acc="ENCFF_M2_R1", mate_run_acc="ENCFF_M2_R2", md5="m_m2_r1"),
            _row("ENCLB_M_ONLY", "R2", fq_l2_r2, run_acc="ENCFF_M2_R2", mate_run_acc="", md5="m_m2_r2"),
            _row("ENCLB_M_ONLY", "R1", fq_l1_r1, run_acc="ENCFF_M1_R1", mate_run_acc="ENCFF_M1_R2", md5="m_m1_r1"),
        ],
    )
    res_m = ingest_manifest(db_path, m_m_only)
    assert res_m["n_ingested"] == 1
    with Catalog(db_path, read_only=True) as cat:
        lib_m = cat.query_libraries({"external_id": "ENCLB_M_ONLY"}, include_files=True)[0]
        assert lib_m["effective_reads"] == 2
        assert [(f["run_accession"], f["mate"], f["fastq_path"]) for f in lib_m["files"]] == [
            ("ENCFF_M1_R2", "R2", str(fq_l1_r2)),
            ("ENCFF_M1_R1", "R1", str(fq_l1_r1)),
            ("ENCFF_M2_R2", "R2", str(fq_l2_r2)),
            ("ENCFF_M2_R1", "R1", str(fq_l2_r1)),
        ]

    # 3. Mixed explicit mate rows + untagged rows -> ValueError.
    m_mixed = _write_manifest(
        tmp_path / "f3_mixed_untagged.tsv",
        cols,
        [
            _row("ENCLB_MIXED", "R2", fq_l1_r2, run_acc="ENCFF_X1_R2"),
            _row("ENCLB_MIXED", "R1", fq_l1_r1, run_acc="ENCFF_X1_R1"),
            _row("ENCLB_MIXED", "", fq_l2_r2, run_acc="ENCFF_X2_R2"),
        ],
    )
    with pytest.raises(ValueError, match="mixes explicit mate rows with untagged rows"):
        ingest_manifest(db_path, m_mixed)

    # 4. Duplicate run_accession / srr across same-mate rows (both target and companion).
    m_dup_target = _write_manifest(
        tmp_path / "f3_dup_target.tsv",
        cols,
        [
            _row("ENCLB_DUP_T", "R2", fq_l1_r2, run_acc="ENCFF_DUP"),
            _row("ENCLB_DUP_T", "R2", fq_l2_r2, run_acc="ENCFF_DUP"),
            _row("ENCLB_DUP_T", "R1", fq_l1_r1, run_acc="ENCFF_C1"),
            _row("ENCLB_DUP_T", "R1", fq_l2_r1, run_acc="ENCFF_C2"),
        ],
    )
    with pytest.raises(ValueError, match="has duplicate SRR entries across mate rows"):
        ingest_manifest(db_path, m_dup_target)

    m_dup_comp = _write_manifest(
        tmp_path / "f3_dup_comp.tsv",
        cols,
        [
            _row("ENCLB_DUP_C", "R2", fq_l1_r2, srr="SRR_T1"),
            _row("ENCLB_DUP_C", "R2", fq_l2_r2, srr="SRR_T2"),
            _row("ENCLB_DUP_C", "R1", fq_l1_r1, srr="SRR_DUP"),
            _row("ENCLB_DUP_C", "R1", fq_l2_r1, srr="SRR_DUP"),
        ],
    )
    with pytest.raises(ValueError, match="has duplicate SRR entries across mate rows"):
        ingest_manifest(db_path, m_dup_comp)

    # 5. Partially populated run_accession across Form-3 mate rows -> ValueError.
    m_partial_run = _write_manifest(
        tmp_path / "f3_partial_run.tsv",
        cols,
        [
            _row("ENCLB_PARTIAL", "R2", fq_l1_r2, run_acc="ENCFF_P1_R2"),
            _row("ENCLB_PARTIAL", "R1", fq_l1_r1, run_acc=""),
        ],
    )
    with pytest.raises(ValueError, match="partially populated 'srr'"):
        ingest_manifest(db_path, m_partial_run)

    # 6. Missing companion when neither side declares mate_run_accession and runs differ.
    m_unlinked = _write_manifest(
        tmp_path / "f3_unlinked.tsv",
        cols,
        [
            _row("ENCLB_UNLINKED", "R2", fq_l1_r2, run_acc="ENCFF_U1_R2"),
            _row("ENCLB_UNLINKED", "R1", fq_l1_r1, run_acc="ENCFF_U1_R1"),
        ],
    )
    with pytest.raises(
        ValueError,
        match=r"is missing companion mate R1 row for umi_3p_len=6",
    ):
        ingest_manifest(db_path, m_unlinked)

    # 7. Mismatched target mate_run_accession pointing to nonexistent companion run.
    m_bad_t_ref = _write_manifest(
        tmp_path / "f3_bad_t_ref.tsv",
        cols,
        [
            _row("ENCLB_BAD_T", "R2", fq_l1_r2, run_acc="ENCFF_B1_R2", mate_run_acc="ENCFF_NOPE"),
            _row("ENCLB_BAD_T", "R1", fq_l1_r1, run_acc="ENCFF_B1_R1", mate_run_acc=""),
        ],
    )
    with pytest.raises(
        ValueError,
        match=r"declares mate_run_accession='ENCFF_NOPE', which does not match any companion mate R1 row for umi_3p_len=6",
    ):
        ingest_manifest(db_path, m_bad_t_ref)

    # 8. [F12] Asymmetric m_row mate_run_accession (t_row -> m_row, m_row -> wrong/other).
    m_asym = _write_manifest(
        tmp_path / "f3_asym.tsv",
        cols,
        [
            _row("ENCLB_ASYM", "R2", fq_l1_r2, run_acc="ENCFF_A1_R2", mate_run_acc="ENCFF_A1_R1"),
            _row("ENCLB_ASYM", "R1", fq_l1_r1, run_acc="ENCFF_A1_R1", mate_run_acc="ENCFF_WRONG"),
        ],
    )
    with pytest.raises(
        ValueError,
        match=r"has mismatched companion mate R1 run 'ENCFF_A1_R1': mate_run_accession='ENCFF_WRONG' does not match 'ENCFF_A1_R2'",
    ):
        ingest_manifest(db_path, m_asym)

    # 9. [F12] Reverse-fallback bypass blocked when t_row declares nonexistent mate_run_accession
    #    even though m_row points back to t_row.
    m_bypass = _write_manifest(
        tmp_path / "f3_reverse_bypass.tsv",
        cols,
        [
            _row("ENCLB_BYPASS", "R2", fq_l1_r2, run_acc="ENCFF_BY_R2", mate_run_acc="ENCFF_MISSING"),
            _row("ENCLB_BYPASS", "R1", fq_l1_r1, run_acc="ENCFF_BY_R1", mate_run_acc="ENCFF_BY_R2"),
        ],
    )
    with pytest.raises(
        ValueError,
        match=r"declares mate_run_accession='ENCFF_MISSING', which does not match any companion mate R1 row for umi_3p_len=6",
    ):
        ingest_manifest(db_path, m_bypass)

    # 10. [F12] Duplicate mate_run_accession across companion rows.
    m_dup_comp_ref = _write_manifest(
        tmp_path / "f3_dup_comp_ref.tsv",
        cols,
        [
            _row("ENCLB_DUP_CREF", "R2", fq_l1_r2, run_acc="ENCFF_DC1_R2"),
            _row("ENCLB_DUP_CREF", "R2", fq_l2_r2, run_acc="ENCFF_DC2_R2"),
            _row("ENCLB_DUP_CREF", "R1", fq_l1_r1, run_acc="ENCFF_DC1_R1", mate_run_acc="ENCFF_DC1_R2"),
            _row("ENCLB_DUP_CREF", "R1", fq_l2_r1, run_acc="ENCFF_DC2_R1", mate_run_acc="ENCFF_DC1_R2"),
        ],
    )
    with pytest.raises(
        ValueError,
        match=r"has duplicate mate_run_accession 'ENCFF_DC1_R2' across companion mate R1 rows",
    ):
        ingest_manifest(db_path, m_dup_comp_ref)

    # 11. [F12] Duplicate mate_run_accession across target rows (companion ref empty).
    m_dup_target_ref = _write_manifest(
        tmp_path / "f3_dup_target_ref.tsv",
        cols,
        [
            _row("ENCLB_DUP_TREF", "R2", fq_l1_r2, run_acc="ENCFF_DT1_R2", mate_run_acc="ENCFF_DT1_R1"),
            _row("ENCLB_DUP_TREF", "R2", fq_l2_r2, run_acc="ENCFF_DT2_R2", mate_run_acc="ENCFF_DT1_R1"),
            _row("ENCLB_DUP_TREF", "R1", fq_l1_r1, run_acc="ENCFF_DT1_R1"),
            _row("ENCLB_DUP_TREF", "R1", fq_l2_r1, run_acc="ENCFF_DT2_R1"),
        ],
    )
    with pytest.raises(
        ValueError,
        match=r"is missing companion mate R1 row for umi_3p_len=6 \(companion run 'ENCFF_DT1_R1' already paired\)",
    ):
        ingest_manifest(db_path, m_dup_target_ref)

    # 12. [F12] Shared-SRR with contradictory mate_run_accession on t_row or m_row.
    m_shared_bad_t = _write_manifest(
        tmp_path / "f3_shared_bad_t.tsv",
        cols,
        [
            _row("ENCLB_SH_T", "R2", fq_l1_r2, srr="SRR_SH1", mate_run_acc="SRR_OTHER"),
            _row("ENCLB_SH_T", "R1", fq_l1_r1, srr="SRR_SH1", mate_run_acc=""),
        ],
    )
    with pytest.raises(
        ValueError,
        match=r"declares mate_run_accession='SRR_OTHER', which does not match any companion mate R1 row for umi_3p_len=6",
    ):
        ingest_manifest(db_path, m_shared_bad_t)

    m_shared_bad_m = _write_manifest(
        tmp_path / "f3_shared_bad_m.tsv",
        cols,
        [
            _row("ENCLB_SH_M", "R2", fq_l1_r2, srr="SRR_SH2", mate_run_acc=""),
            _row("ENCLB_SH_M", "R1", fq_l1_r1, srr="SRR_SH2", mate_run_acc="SRR_OTHER"),
        ],
    )
    with pytest.raises(
        ValueError,
        match=r"has mismatched companion mate R1 run 'SRR_SH2': mate_run_accession='SRR_OTHER' does not match 'SRR_SH2'",
    ):
        ingest_manifest(db_path, m_shared_bad_m)


def test_files_match_case_insensitive_md5_and_idempotent_reingest(
    tmp_path: Path, fastq_writer
) -> None:
    """[F12] _files_match compares MD5 case-insensitively across all/partial-MD5 paths and re-ingest."""
    from nasca.ingest import _files_match

    # All-MD5 path: case-insensitive match even with different fastq_path; mate swap still fails.
    assert _files_match(
        [{"mate": "R1", "fastq_md5": "0123456789abcdef0123456789abcdef", "fastq_path": "/old/a.fq.gz"}],
        [{"mate": "R1", "fastq_md5": "0123456789ABCDEF0123456789ABCDEF", "fastq_path": "/new/b.fq.gz"}],
    )
    assert not _files_match(
        [{"mate": "R1", "fastq_md5": "0123456789abcdef0123456789abcdef", "fastq_path": "/a.fq.gz"}],
        [{"mate": "R2", "fastq_md5": "0123456789ABCDEF0123456789ABCDEF", "fastq_path": "/a.fq.gz"}],
    )
    assert not _files_match(
        [{"mate": "R1", "fastq_md5": "0123456789abcdef0123456789abcdef", "fastq_path": "/a.fq.gz"}],
        [{"mate": "R1", "fastq_md5": "FEDCBA9876543210FEDCBA9876543210", "fastq_path": "/a.fq.gz"}],
    )

    # Partial-MD5 path (one file has MD5, another has None): case-insensitive on the present MD5.
    p1 = str(tmp_path / "lane1.fastq.gz")
    p2 = str(tmp_path / "lane2.fastq.gz")
    assert _files_match(
        [
            {"mate": "R2", "fastq_md5": "aabbccdd00112233", "fastq_path": p1},
            {"mate": "R1", "fastq_md5": None, "fastq_path": p2},
        ],
        [
            {"mate": "R2", "fastq_md5": "AABBCCDD00112233", "fastq_path": p1},
            {"mate": "R1", "fastq_md5": "", "fastq_path": p2},
        ],
    )
    assert not _files_match(
        [
            {"mate": "R2", "fastq_md5": "aabbccdd00112233", "fastq_path": p1},
            {"mate": "R1", "fastq_md5": None, "fastq_path": p2},
        ],
        [
            {"mate": "R1", "fastq_md5": "AABBCCDD00112233", "fastq_path": p1},
            {"mate": "R2", "fastq_md5": None, "fastq_path": p2},
        ],
    )

    # End-to-end idempotent re-ingest when manifest supplies uppercase MD5s.
    db_path = tmp_path / "db_md5_case"
    init_db(db_path, k=20)
    fq = fastq_writer("sample.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])

    m_lower = _write_manifest(
        tmp_path / "lower.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_MD5_CASE",
                srr="SRR_MD5_CASE",
                assay_type="csRNA-seq",
                fastq_path=str(fq),
                fastq_md5="deadbeef0123456789abcdef01234567",
            )
        ],
    )
    res1 = ingest_manifest(db_path, m_lower)
    assert res1["n_ingested"] == 1

    m_upper = _write_manifest(
        tmp_path / "upper.tsv",
        SEQOUT_COLUMNS,
        [
            _make_seqout_row(
                gsm="GSM_MD5_CASE",
                srr="SRR_MD5_CASE",
                assay_type="csRNA-seq",
                fastq_path=str(fq),
                fastq_md5="DEADBEEF0123456789ABCDEF01234567",
            )
        ],
    )
    res2 = ingest_manifest(db_path, m_upper, replace=False)
    assert res2["n_ingested"] == 0
    assert res2["n_skipped"] == 1
    assert res2["skipped_libraries"] == ["GSM_MD5_CASE"]


def test_ingest_manifest_excludes_encode_staging_columns_from_extra_meta(
    tmp_path: Path, fastq_writer
) -> None:
    """[F14] ENCODE/seqout staging URL and filename columns must not leak into extra_meta."""
    db_path = tmp_path / "db_staging_cols"
    init_db(db_path, k=20)

    r2_adp = "GATCGTCGGACTGTAGAACTCTGAAC"
    fq_r2 = fastq_writer(
        "ENCFF_STG_R2.fastq.gz",
        [("@r1/2", "AAACCC" + KMER_A + "GGGTTT" + r2_adp, "I" * (6 + 20 + 6 + len(r2_adp)))],
    )
    fq_r1 = fastq_writer("ENCFF_STG_R1.fastq.gz", [("@r1/1", "TTTGGG" + KMER_B, "I" * 26)])

    staging_cols = (
        "fastq_file",
        "fastq_url",
        "fastq_fallback_url",
        "mate_fastq_file",
        "mate_fastq_url",
        "mate_fastq_fallback_url",
    )
    cols = [
        "study_accession",
        "external_id",
        "run_accession",
        "mate_run_accession",
        "assay_type",
        "flavor",
        "umi_len",
        "umi_3p_len",
        "library_layout",
        "mate",
        "fastq_path",
        "mate_fastq_path",
        *staging_cols,
        "encode_lab",
    ]
    manifest = _write_manifest(
        tmp_path / "encode_staging.tsv",
        cols,
        [
            {
                "study_accession": "ENCSR_STG",
                "external_id": "ENCLB_STG",
                "run_accession": "ENCFF_STG_R2",
                "mate_run_accession": "ENCFF_STG_R1",
                "assay_type": "PRO-cap",
                "flavor": "procap_pe_r2",
                "umi_len": "6",
                "umi_3p_len": "6",
                "library_layout": "PAIRED",
                "mate": "R2",
                "fastq_path": str(fq_r2),
                "mate_fastq_path": str(fq_r1),
                "fastq_file": "ENCFF_STG_R2.fastq.gz",
                "fastq_url": "https://encode-public.s3.amazonaws.com/ENCFF_STG_R2.fastq.gz",
                "fastq_fallback_url": "https://www.encodeproject.org/files/ENCFF_STG_R2/@@download/ENCFF_STG_R2.fastq.gz",
                "mate_fastq_file": "ENCFF_STG_R1.fastq.gz",
                "mate_fastq_url": "https://encode-public.s3.amazonaws.com/ENCFF_STG_R1.fastq.gz",
                "mate_fastq_fallback_url": "https://www.encodeproject.org/files/ENCFF_STG_R1/@@download/ENCFF_STG_R1.fastq.gz",
                "encode_lab": "j-michael-cherry",
            }
        ],
    )

    res = ingest_manifest(db_path, manifest)
    assert res["n_ingested"] == 1
    with Catalog(db_path, read_only=True) as cat:
        lib = cat.query_libraries({"external_id": "ENCLB_STG"})[0]
        for col in staging_cols:
            assert col not in lib["extra_meta"]
        assert lib["extra_meta"]["encode_lab"] == "j-michael-cherry"


def test_tap_minus_underscore_assay_family_and_flavor_parity(
    tmp_path: Path, fastq_writer
) -> None:
    """[F4] Guard assay-family and flavor resolution parity for PRO-cap_tap_minus and GRO-cap_tap_minus."""
    from nasca.catalog import _assay_family, _is_control_assay
    from nasca.ingest import _resolve_flavor

    assert _assay_family("PRO-cap_tap_minus") == "procap"
    assert _assay_family("PRO-cap_TAP-minus") == "procap"
    assert _assay_family("GRO-cap_tap_minus") == "grocap"
    assert _assay_family("GRO-cap_TAP-minus") == "grocap"
    assert _is_control_assay("PRO-cap_tap_minus") is True
    assert _is_control_assay("GRO-cap_tap_minus") is True

    assert _resolve_flavor("PRO-cap_tap_minus", "auto", "SINGLE") == "procap_tap_minus_se"
    assert _resolve_flavor("PRO-cap_tap_minus", "auto", "PAIRED") == "procap_tap_minus_pe_r2"
    assert _resolve_flavor("GRO-cap_tap_minus", "auto", "SINGLE") == "grocap_tap_minus_se"
    assert _resolve_flavor("GRO-cap_tap_minus", "auto", "PAIRED") == "grocap_tap_minus_pe_r1"

    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    db_path = tmp_path / "db_procap_tap_minus"
    init_db(db_path, k=20)

    fq_se = fastq_writer("pc_tm_se.fastq.gz", [("@c1", KMER_A + ra3, "I" * (20 + len(ra3)))])
    fq_r2 = fastq_writer("pc_tm_R2.fastq.gz", [("@c2", KMER_B + ra3, "I" * (20 + len(ra3)))])

    r_se = index_library(
        db_path,
        [fq_se],
        external_id="PC_TM_SE",
        assay_type="PRO-cap_tap_minus",
        flavor="auto",
    )
    r_pe = index_library(
        db_path,
        [fq_r2],
        external_id="PC_TM_PE",
        assay_type="PRO-cap_tap_minus",
        flavor="auto",
        metadata={"library_layout": "PAIRED"},
    )
    assert r_se["skipped"] is False
    assert r_pe["skipped"] is False
    with Catalog(db_path, read_only=True) as cat:
        by_ext = {lib["external_id"]: lib for lib in cat.query_libraries()}
        assert by_ext["PC_TM_SE"]["flavor"] == "procap_tap_minus_se"
        assert by_ext["PC_TM_PE"]["flavor"] == "procap_tap_minus_pe_r2"









