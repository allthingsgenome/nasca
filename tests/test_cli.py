from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import anndata as ad
import polars as pl
import pytest
from typer.testing import CliRunner

from conftest import ADAPTER, KMER_A, KMER_B, KMER_C, KMER_SOFT, revcomp
from nasca.catalog import Catalog
from nasca.cli import app
from nasca.query import NascaDB


def test_cli_end_to_end_workflow(tmp_path: Path, fastq_writer, fasta_writer, bed_writer) -> None:
    runner = CliRunner()
    db_path = tmp_path / "cli_db"

    # 1. init
    res = runner.invoke(app, ["init", "--db", str(db_path), "--k", "20"])
    assert res.exit_code == 0, res.output
    assert (db_path / "nasca.toml").is_file()

    # 2. ingest-manifest (paired signal + input across 2 cell types)
    fq_s1 = fastq_writer("s1.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_c1 = fastq_writer("c1.fastq.gz", [("@c1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_s2 = fastq_writer("s2.fastq.gz", [("@r2", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])

    manifest_path = tmp_path / "meta.tsv"
    cols = ["study_gse", "gsm", "srr", "assay_type", "paired_sample_gsm", "species", "cell_type", "fastq_path"]
    rows = [
        {"study_gse": "GSE1", "gsm": "GSM_C1", "srr": "SRR_C1", "assay_type": "csRNA-seq_input", "paired_sample_gsm": "", "species": "human", "cell_type": "U2OS", "fastq_path": str(fq_c1)},
        {"study_gse": "GSE1", "gsm": "GSM_S1", "srr": "SRR_S1", "assay_type": "csRNA-seq", "paired_sample_gsm": "GSM_C1", "species": "human", "cell_type": "U2OS", "fastq_path": str(fq_s1)},
        {"study_gse": "GSE1", "gsm": "GSM_S2", "srr": "SRR_S2", "assay_type": "csRNA-seq", "paired_sample_gsm": "", "species": "human", "cell_type": "HepG2", "fastq_path": str(fq_s2)},
    ]
    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    res = runner.invoke(app, ["ingest-manifest", str(manifest_path), "--db", str(db_path)])
    assert res.exit_code == 0, res.output

    # 3. index private library (creates a 2nd chunk so compact has work to do)
    fq_priv = fastq_writer("priv.fastq.gz", [("@p1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    res = runner.invoke(
        app,
        [
            "index",
            str(fq_priv),
            "--db",
            str(db_path),
            "--id",
            "PRIV_1",
            "--assay",
            "csRNA-seq",
            "--meta",
            "cell_type=U2OS",
        ],
    )
    assert res.exit_code == 0, res.output

    # 4. build-mappability
    genome_fa = fasta_writer("genome.fa", [("chr1", f"{'A' * 20}{KMER_A}{'C' * 20}{KMER_B}{'G' * 20}")])
    nmap_path = tmp_path / "genome.k20.nmap"
    res = runner.invoke(app, ["build-mappability", str(genome_fa), "--k", "20", "--out", str(nmap_path)])
    assert res.exit_code == 0, res.output
    assert nmap_path.is_file()

    # 5. query (.parquet and .h5ad) with comma-separated --where
    bed_path = bed_writer(
        "loci.bed",
        [
            ("chr1", 20, 21, "pk_a", 0, "+"),
            ("chr1", 60, 61, "pk_b", 0, "+"),
        ],
    )

    out_pq = tmp_path / "q.parquet"
    res = runner.invoke(
        app,
        [
            "query",
            "--db",
            str(db_path),
            "--bed",
            str(bed_path),
            "--fasta",
            str(genome_fa),
            "--mappability",
            str(nmap_path),
            "--where",
            "cell_type=U2OS,HepG2",
            "--out",
            str(out_pq),
        ],
    )
    assert res.exit_code == 0, res.output
    df_pq = pl.read_parquet(out_pq).sort(["external_id", "locus_id"])
    assert set(df_pq["external_id"].to_list()) == {"GSM_S1", "GSM_S2", "PRIV_1"}
    pq_by_key = {
        (r["external_id"], r["locus_id"]): (r["total_count"], r["input_total_count"])
        for r in df_pq.to_dicts()
    }
    assert pq_by_key == {
        ("GSM_S1", "pk_a"): (1, 0),
        ("GSM_S1", "pk_b"): (0, 1),
        ("GSM_S2", "pk_a"): (1, None),
        ("PRIV_1", "pk_a"): (1, None),
    }

    out_h5ad = tmp_path / "q.h5ad"
    res = runner.invoke(
        app,
        [
            "query",
            "--db",
            str(db_path),
            "--bed",
            str(bed_path),
            "--fasta",
            str(genome_fa),
            "--mappability",
            str(nmap_path),
            "--where",
            "cell_type=U2OS",
            "--out",
            str(out_h5ad),
        ],
    )
    assert res.exit_code == 0, res.output
    adata = ad.read_h5ad(out_h5ad)
    assert adata.shape == (2, 2)
    assert adata.obs_names.tolist() == ["GSM_S1", "PRIV_1"]
    assert adata.var_names.tolist() == ["pk_a", "pk_b"]
    assert adata.layers["counts"].toarray().tolist() == [[1, 0], [1, 0]]
    assert adata.layers["input_counts"].toarray().tolist() == [[0, 1], [0, 0]]

    # 6. profile (parse and assert exact TSV rows and columns)
    out_prof = tmp_path / "prof.tsv"
    res = runner.invoke(
        app,
        [
            "profile",
            "--db",
            str(db_path),
            "--bed",
            str(bed_path),
            "--fasta",
            str(genome_fa),
            "--out",
            str(out_prof),
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_prof.is_file()
    prof_df = pl.read_csv(out_prof, separator="\t").sort(["locus_id", "external_id"])
    assert prof_df.height == 4
    prof_by_key = {
        (r["locus_id"], r["external_id"]): (
            r["chrom"],
            r["genomic_pos"],
            r["pos"],
            r["plus_count"],
            r["minus_count"],
            r["input_plus_count"],
            r["input_minus_count"],
        )
        for r in prof_df.to_dicts()
    }
    assert prof_by_key == {
        ("pk_a", "GSM_S1"): ("chr1", 20, 0, 1, 0, 0, 0),
        ("pk_a", "GSM_S2"): ("chr1", 20, 0, 1, 0, None, None),
        ("pk_a", "PRIV_1"): ("chr1", 20, 0, 1, 0, None, None),
        ("pk_b", "GSM_S1"): ("chr1", 60, 0, 0, 0, 1, 0),
    }

    # 7. metadata update (including extra_meta.KEY=VAL and persistence check for treatment=IFN)
    res = runner.invoke(
        app,
        [
            "metadata",
            "update",
            "--db",
            str(db_path),
            "--id",
            "PRIV_1",
            "--set",
            "cell_type=HeLa",
            "--set",
            "treatment=IFN",
            "--set",
            "extra_meta.curator=alice",
        ],
    )
    assert res.exit_code == 0, res.output
    with Catalog(db_path, read_only=True) as cat:
        priv = cat.query_libraries({"external_id": "PRIV_1"})[0]
        assert priv["cell_type"] == "HeLa"
        assert priv["treatment"] == "IFN"
        assert priv["extra_meta"]["curator"] == "alice"

    # 8. compact
    res = runner.invoke(app, ["compact", "--db", str(db_path)])
    assert res.exit_code == 0, res.output
    assert len(list((db_path / "chunks").glob("*.nsc"))) == 1

    # 9. info (plain and --json, plus NASCA_DB envvar & --seq query with --where treatment=IFN)
    res = runner.invoke(app, ["info", "--db", str(db_path)])
    assert res.exit_code == 0, res.output
    plain_info = dict(
        line.split(": ", 1) for line in res.output.strip().splitlines() if ": " in line
    )
    assert plain_info["n_active_libraries"] == "4"
    assert plain_info["n_active_chunks"] == "1"
    assert plain_info["k"] == "20"

    res_json = runner.invoke(app, ["info", "--json"], env={"NASCA_DB": str(db_path)})
    assert res_json.exit_code == 0, res_json.output
    parsed_json = json.loads(res_json.output)
    assert parsed_json["n_active_libraries"] == 4
    assert parsed_json["n_active_chunks"] == 1
    assert parsed_json["k"] == 20
    assert parsed_json["assays"] == {"csRNA-seq": 3, "csRNA-seq_input": 1}

    res_seq = runner.invoke(
        app,
        ["query", "--seq", f"test_a={KMER_A}", "--where", "cell_type=HeLa", "--where", "treatment=IFN"],
        env={"NASCA_DB": str(db_path)},
    )
    assert res_seq.exit_code == 0, res_seq.output
    assert "PRIV_1" in res_seq.output
    assert "test_a" in res_seq.output
    assert "IFN" in res_seq.output


def test_build_mappability_db_k_resolution_and_errors(tmp_path: Path, fasta_writer) -> None:
    runner = CliRunner()
    genome_fa = fasta_writer("genome.fa", [("chr1", f"{'A' * 25}{KMER_A}{'C' * 25}")])

    # 1. Nonexistent --db without --k must fail cleanly (not silently fall back to k=20).
    missing_nmap = tmp_path / "missing.nmap"
    res_missing = runner.invoke(
        app,
        [
            "build-mappability",
            str(genome_fa),
            "--db",
            str(tmp_path / "no_such_db"),
            "--out",
            str(missing_nmap),
        ],
    )
    assert res_missing.exit_code != 0
    assert "Error:" in res_missing.output
    assert not missing_nmap.exists()

    # 2. Malformed nasca.toml in --db without --k must fail cleanly inside error handling.
    bad_db = tmp_path / "bad_db"
    bad_db.mkdir()
    (bad_db / "nasca.toml").write_text("not valid toml = =", encoding="utf-8")
    bad_nmap = tmp_path / "bad.nmap"
    res_bad = runner.invoke(
        app,
        [
            "build-mappability",
            str(genome_fa),
            "--db",
            str(bad_db),
            "--out",
            str(bad_nmap),
        ],
    )
    assert res_bad.exit_code != 0
    assert "Error:" in res_bad.output
    assert not bad_nmap.exists()

    # 3. Neither --db nor --k defaults cleanly to k=20.
    default_nmap = tmp_path / "default.nmap"
    res_default = runner.invoke(
        app,
        ["build-mappability", str(genome_fa), "--out", str(default_nmap)],
    )
    assert res_default.exit_code == 0, res_default.output
    assert "k=20" in res_default.output
    assert default_nmap.is_file()

    # 4. Valid --db without --k infers k from nasca.toml.
    valid_db = tmp_path / "db_k21"
    res_init = runner.invoke(app, ["init", "--db", str(valid_db), "--k", "21"])
    assert res_init.exit_code == 0, res_init.output
    inferred_nmap = tmp_path / "inferred.nmap"
    res_inferred = runner.invoke(
        app,
        ["build-mappability", str(genome_fa), "--db", str(valid_db), "--out", str(inferred_nmap)],
    )
    assert res_inferred.exit_code == 0, res_inferred.output
    assert "k=21" in res_inferred.output
    assert inferred_nmap.is_file()

    # 5. Explicit --k works even without --db (or overrides).
    explicit_nmap = tmp_path / "explicit.nmap"
    res_explicit = runner.invoke(
        app,
        ["build-mappability", str(genome_fa), "--k", "22", "--out", str(explicit_nmap)],
    )
    assert res_explicit.exit_code == 0, res_explicit.output
    assert "k=22" in res_explicit.output
    assert explicit_nmap.is_file()


def test_cli_flags_coverage_query_profile_compact_and_metadata(
    tmp_path: Path, fastq_writer, fasta_writer, bed_writer
) -> None:
    runner = CliRunner()
    db_path = tmp_path / "flags_db"
    assert runner.invoke(app, ["init", "--db", str(db_path), "--k", "20"]).exit_code == 0

    low_comp = "ACACACACACACACACACAC"  # DUST > 2.0
    # 3 libraries -> 3 chunks so we can also test `compact --chunk-id` subset compaction.
    fq_c1 = fastq_writer("c1.fq.gz", [("@c1", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_s1 = fastq_writer(
        "s1.fq.gz",
        [
            ("@a1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@b1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@b2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@b3", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@lc1", low_comp + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@sf1", KMER_SOFT.upper() + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_s2 = fastq_writer(
        "s2.fq.gz",
        [
            ("@a2", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@c2", KMER_C + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )

    assert (
        runner.invoke(
            app,
            ["index", str(fq_c1), "--db", str(db_path), "--id", "CTRL1", "--assay", "csRNA-seq_input", "--flavor", "csrna_input_se"],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(
            app,
            ["index", str(fq_s1), "--db", str(db_path), "--id", "SIG1", "--paired-control", "CTRL1"],
        ).exit_code
        == 0
    )
    assert (
        runner.invoke(app, ["index", str(fq_s2), "--db", str(db_path), "--id", "SIG2"]).exit_code
        == 0
    )

    # Genome with KMER_A on + at 20, revcomp(KMER_B) on - at 60..80 (minus TSS=79), softmasked at 100.
    minus_rc = revcomp(KMER_B)
    chr1 = f"{'A' * 20}{KMER_A}{'T' * 20}{minus_rc}{'G' * 20}{KMER_SOFT}{'T' * 20}"
    genome_fa = fasta_writer("g.fa", [("chr1", chr1)])
    bed_path = bed_writer(
        "loci.bed",
        [
            ("chr1", 20, 21, "plus_a", 0, "+"),
            ("chr1", 79, 80, "minus_b_plus_strand", 0, "+"),
            ("chr1", 79, 80, "minus_b_neg_strand", 0, "-"),
            ("chr1", 100, 101, "soft_loc", 0, "+"),
        ],
    )

    # --dense + --no-include-input + --stranded + --mask-softmasked
    out_dense = tmp_path / "dense.parquet"
    res = runner.invoke(
        app,
        [
            "query",
            "--db",
            str(db_path),
            "--bed",
            str(bed_path),
            "--fasta",
            str(genome_fa),
            "--dense",
            "--no-include-input",
            "--stranded",
            "--mask-softmasked",
            "--out",
            str(out_dense),
        ],
    )
    assert res.exit_code == 0, res.output
    df_dense = pl.read_parquet(out_dense)
    # 3 libraries (CTRL1, SIG1, SIG2) x 4 loci = 12 rows, no input_* columns
    assert df_dense.height == 12
    assert "input_total_count" not in df_dense.columns
    sig1_rows = {
        r["locus_id"]: r["total_count"]
        for r in df_dense.filter(pl.col("external_id") == "SIG1").to_dicts()
    }
    assert sig1_rows == {
        "plus_a": 1,
        "minus_b_plus_strand": 0,  # stranded '+' ignores minus-strand KMER_B!
        "minus_b_neg_strand": 3,   # stranded '-' hits minus-strand KMER_B!
        "soft_loc": 0,             # --mask-softmasked masks lowercase KMER_SOFT!
    }

    # --max-runs-fraction (KMER_A in 2/2 signals=1.0 > 0.6 -> masked; KMER_B in 1/2=0.5 -> kept)
    out_mrf = tmp_path / "mrf.parquet"
    res_mrf = runner.invoke(
        app,
        [
            "query",
            "--db",
            str(db_path),
            "--seq",
            f"loc_a={KMER_A}",
            "--seq",
            f"loc_b={KMER_B}",
            "--max-runs-fraction",
            "0.6",
            "--out",
            str(out_mrf),
        ],
    )
    assert res_mrf.exit_code == 0, res_mrf.output
    assert pl.read_parquet(out_mrf)["locus_id"].to_list() == ["loc_b"]

    # --max-kmer-cpm (in SIG1: KMER_B is 3/6 = 500k CPM, KMER_A is 1/6 = 166.7k CPM; in SIG2: KMER_A is 1/2 = 500k CPM)
    # Wait: filter at 400_000 masks both A (500k in SIG2) and B (500k in SIG1); at 200_000 with --where external_id=SIG1 masks B (500k) and keeps A (166.7k)!
    out_cpm = tmp_path / "cpm.parquet"
    res_cpm = runner.invoke(
        app,
        [
            "query",
            "--db",
            str(db_path),
            "--seq",
            f"loc_a={KMER_A}",
            "--seq",
            f"loc_b={KMER_B}",
            "--where",
            "external_id=SIG1",
            "--max-kmer-cpm",
            "200000",
            "--out",
            str(out_cpm),
        ],
    )
    assert res_cpm.exit_code == 0, res_cpm.output
    assert pl.read_parquet(out_cpm)["locus_id"].to_list() == ["loc_a"]

    # --mask-low-complexity masks dinucleotide low_comp while preserving KMER_A
    out_lc = tmp_path / "lc.parquet"
    res_lc = runner.invoke(
        app,
        [
            "query",
            "--db",
            str(db_path),
            "--seq",
            f"loc_a={KMER_A}",
            "--seq",
            f"loc_lc={low_comp}",
            "--where",
            "external_id=SIG1",
            "--mask-low-complexity",
            "--out",
            str(out_lc),
        ],
    )
    assert res_lc.exit_code == 0, res_lc.output
    assert pl.read_parquet(out_lc)["locus_id"].to_list() == ["loc_a"]

    # profile with --stranded, --no-include-input, --mask-softmasked
    out_p = tmp_path / "p_flags.tsv"
    res_p = runner.invoke(
        app,
        [
            "profile",
            "--db",
            str(db_path),
            "--bed",
            str(bed_path),
            "--fasta",
            str(genome_fa),
            "--stranded",
            "--no-include-input",
            "--mask-softmasked",
            "--out",
            str(out_p),
        ],
    )
    assert res_p.exit_code == 0, res_p.output
    p_df = pl.read_csv(out_p, separator="\t")
    assert "input_plus_count" not in p_df.columns
    assert set(p_df["locus_id"].to_list()) == {"plus_a", "minus_b_neg_strand"}

    # compact --chunk-id (compact only first 2 of 3 chunks -> 2 active chunks remain)
    with Catalog(db_path, read_only=True) as cat:
        cids = [c["chunk_id"] for c in cat.get_active_chunks()]
    assert len(cids) == 3
    res_sub = runner.invoke(
        app,
        ["compact", "--db", str(db_path), "--chunk-id", str(cids[0]), "--chunk-id", str(cids[1])],
    )
    assert res_sub.exit_code == 0, res_sub.output
    with Catalog(db_path, read_only=True) as cat:
        remaining = cat.get_active_chunks()
    assert len(remaining) == 2
    assert cids[2] in [c["chunk_id"] for c in remaining]


def test_cli_failure_exit_codes_across_all_subcommands(
    tmp_path: Path, fastq_writer, fasta_writer, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    db_path = tmp_path / "err_db"
    assert runner.invoke(app, ["init", "--db", str(db_path), "--k", "20"]).exit_code == 0
    fq = fastq_writer("ok.fq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    assert runner.invoke(app, ["index", str(fq), "--db", str(db_path), "--id", "L1"]).exit_code == 0

    # 1. init errors: existing non-empty DB (OSError/FileExistsError), bad k, missing --db, conflicting DBs.
    for args in (
        ["init", "--db", str(db_path)],
        ["init", "--db", str(tmp_path / "bad_k"), "--k", "15"],
        ["init"],
        ["init", str(tmp_path / "a"), "--db", str(tmp_path / "b")],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code != 0, f"expected failure for {args}"
        assert r.exception is None or isinstance(r.exception, SystemExit)

    # 2. ingest-manifest errors: missing manifest (OSError), negative --min-count -1, bad --threads.
    manifest_ok = tmp_path / "ok.tsv"
    manifest_ok.write_text(
        f"study_gse\tgsm\tsrr\tassay_type\tfastq_path\nGSE1\tG1\tS1\tcsRNA-seq\t{fq}\n",
        encoding="utf-8",
    )
    for args in (
        ["ingest-manifest", str(tmp_path / "missing.tsv"), "--db", str(db_path)],
        ["ingest-manifest", str(manifest_ok), "--db", str(db_path), "--min-count", "-1"],
        ["ingest-manifest", str(manifest_ok), "--db", str(db_path), "--threads", "0"],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code == 1, f"expected clean exit 1 for {args}, got {r.exit_code}: {r.output}"
        assert "Error:" in r.output

    # 3. index errors: missing FASTQ (OSError), negative --min-count -1, bad --meta, self-pairing.
    for args in (
        ["index", str(tmp_path / "nope.fq.gz"), "--db", str(db_path), "--id", "L2"],
        ["index", str(fq), "--db", str(db_path), "--id", "L2", "--min-count", "-1"],
        ["index", str(fq), "--db", str(db_path), "--id", "L2", "--paired-control", "L2"],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code == 1, f"expected clean exit 1 for {args}, got {r.exit_code}: {r.output}"
        assert "Error:" in r.output
    for bad_meta in ("no_equals_sign", "taxonomy_id=not_an_int"):
        r = runner.invoke(app, ["index", str(fq), "--db", str(db_path), "--id", "L2", "--meta", bad_meta])
        assert r.exit_code != 0

    # 4. compact errors: unknown --chunk-id, missing DB (OSError), missing .nsc on disk (OSError).
    for args in (
        ["compact", "--db", str(db_path), "--chunk-id", "999"],
        ["compact", "--db", str(tmp_path / "no_db")],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code == 1, f"expected clean exit 1 for {args}, got {r.exit_code}: {r.output}"
        assert "Error:" in r.output

    # 5. build-mappability errors: missing FASTA (OSError) & invalid --k.
    for args in (
        ["build-mappability", str(tmp_path / "missing.fa"), "--out", str(tmp_path / "x.nmap")],
        ["build-mappability", str(fasta_writer("g.fa", [("c", KMER_A)])), "--k", "10", "--out", str(tmp_path / "x.nmap")],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code == 1, f"expected clean exit 1 for {args}, got {r.exit_code}: {r.output}"
        assert "Error:" in r.output

    # 6. query errors: no loci, --bed without --fasta, missing BED (OSError), bad extension, bad --where.
    for args in (
        ["query", "--db", str(db_path)],
        ["query", "--db", str(db_path), "--bed", str(tmp_path / "x.bed")],
        ["query", "--db", str(db_path), "--bed", str(tmp_path / "missing.bed"), "--fasta", str(tmp_path / "g.fa")],
        ["query", "--db", str(db_path), "--seq", KMER_A, "--out", str(tmp_path / "bad.xyz")],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code == 1, f"expected clean exit 1 for {args}, got {r.exit_code}: {r.output}"
        assert "Error:" in r.output
    for bad_where in ("library_id=not_int", "missing_eq", "cell_type=,"):
        r = runner.invoke(app, ["query", "--db", str(db_path), "--seq", KMER_A, "--where", bad_where])
        assert r.exit_code != 0

    # 7. profile errors: no loci, missing FASTA (OSError), unsupported extension (.h5ad).
    for args in (
        ["profile", "--db", str(db_path)],
        ["profile", "--db", str(db_path), "--fasta", str(tmp_path / "missing.fa")],
        ["profile", "--db", str(db_path), "--seq", KMER_A, "--out", str(tmp_path / "bad.h5ad")],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code == 1, f"expected clean exit 1 for {args}, got {r.exit_code}: {r.output}"
        assert "Error:" in r.output

    # 8. metadata update errors: unknown ID, immutable column, self-pairing, missing DB (OSError), bad --set.
    for args in (
        ["metadata", "update", "--db", str(db_path), "--id", "NO_SUCH", "--set", "cell_type=HeLa"],
        ["metadata", "update", "--db", str(db_path), "--id", "L1", "--set", "flavor=csrna_input_se"],
        ["metadata", "update", "--db", str(db_path), "--id", "L1", "--set", "paired_control_library_id=1"],
        ["metadata", "update", "--db", str(tmp_path / "no_db"), "--id", "L1", "--set", "cell_type=HeLa"],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code == 1, f"expected clean exit 1 for {args}, got {r.exit_code}: {r.output}"
        assert "Error:" in r.output
    for args in (
        ["metadata", "update", "--db", str(db_path), "--id", "L1", "--set", "taxonomy_id=abc"],
        ["metadata", "update", "--db", str(db_path), "--id", "L1", "--set", "extra_meta.=val"],
        ["metadata", "update", "A", "--db", str(db_path), "--id", "B", "--set", "cell_type=HeLa"],
        ["metadata", "update", "--db", str(db_path), "--set", "cell_type=HeLa"],
    ):
        r = runner.invoke(app, args)
        assert r.exit_code != 0

    # 9. info errors: missing DB (OSError) & corrupted catalog.sqlite (sqlite3.Error -> clean exit 1).
    r_info_missing = runner.invoke(app, ["info", "--db", str(tmp_path / "no_such_db")])
    assert r_info_missing.exit_code == 1
    assert "Error:" in r_info_missing.output

    corrupt_db = tmp_path / "corrupt_sqlite_db"
    assert runner.invoke(app, ["init", "--db", str(corrupt_db)]).exit_code == 0
    (corrupt_db / "catalog.sqlite").write_bytes(b"definitely-not-a-sqlite-database")
    r_corrupt = runner.invoke(app, ["info", "--db", str(corrupt_db)])
    assert r_corrupt.exit_code == 1
    assert "Error:" in r_corrupt.output

    # PolarsError caught cleanly inside _handle_cli_errors.
    def _boom_polars(*args, **kwargs):
        raise pl.exceptions.ComputeError("simulated polars failure")

    monkeypatch.setattr(NascaDB, "query", _boom_polars)
    r_pl = runner.invoke(app, ["query", "--db", str(db_path), "--seq", KMER_A])
    assert r_pl.exit_code == 1
    assert "Error: simulated polars failure" in r_pl.output


def test_cli_index_and_query_paired_end_library(tmp_path: Path, fastq_writer) -> None:
    runner = CliRunner()
    db_path = tmp_path / "cli_pe_idx_db"
    assert runner.invoke(app, ["init", "--db", str(db_path), "--k", "20"]).exit_code == 0

    fq_r1 = fastq_writer("sample_R1.fastq.gz", [("@p1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    r_idx = runner.invoke(
        app,
        [
            "index",
            str(fq_r1),
            "--db",
            str(db_path),
            "--id",
            "PE_PRIV",
            "--assay",
            "csRNA-seq",
            "--flavor",
            "csrna_pe_r1",
        ],
    )
    assert r_idx.exit_code == 0, r_idx.output

    r_info = runner.invoke(app, ["info", "--db", str(db_path), "--json"])
    assert r_info.exit_code == 0, r_info.output
    payload = json.loads(r_info.output)
    assert payload["layouts"] == {"PAIRED": 1}
    assert payload["flavors"] == {"csrna_pe_r1": 1}

    r_q = runner.invoke(
        app,
        [
            "query",
            "--db",
            str(db_path),
            "--seq",
            f"hit={KMER_A}",
            "--where",
            "library_layout=PAIRED",
        ],
    )
    assert r_q.exit_code == 0, r_q.output
    assert "PE_PRIV" in r_q.output


def test_cli_grocap_index_flavors(
    tmp_path: Path, fastq_writer
) -> None:
    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    truseq = "AGATCGGAAGAGCACACGTCT"
    runner = CliRunner()
    db_path = tmp_path / "cli_grocap_db"
    assert runner.invoke(app, ["init", "--db", str(db_path), "--k", "20"]).exit_code == 0

    fq_ctrl = fastq_writer("ctrl_ra3.fastq.gz", [("@c1", KMER_B + ra3, "I" * (20 + len(ra3)))])
    fq_sig = fastq_writer("sig_ts.fastq.gz", [("@s1", KMER_A + truseq, "I" * (20 + len(truseq)))])
    fq_r2 = fastq_writer("pe_R2.fastq.gz", [("@r2", KMER_A + ra3, "I" * (20 + len(ra3)))])

    # Default --flavor auto resolves GRO-cap_TAP-minus -> grocap_tap_minus_se and GRO-cap -> grocap_se
    r_ctrl = runner.invoke(
        app,
        [
            "index",
            str(fq_ctrl),
            "--db",
            str(db_path),
            "--id",
            "GC_CTRL",
            "--assay",
            "GRO-cap_TAP-minus",
        ],
    )
    assert r_ctrl.exit_code == 0, r_ctrl.output
    r_sig = runner.invoke(
        app,
        [
            "index",
            str(fq_sig),
            "--db",
            str(db_path),
            "--id",
            "GC_SIG",
            "--assay",
            "GRO-cap",
            "--paired-control",
            "GC_CTRL",
        ],
    )
    assert r_sig.exit_code == 0, r_sig.output
    r_pe2 = runner.invoke(
        app,
        [
            "index",
            str(fq_r2),
            "--db",
            str(db_path),
            "--id",
            "GC_PE2",
            "--assay",
            "GRO-cap",
            "--flavor",
            "grocap_pe_r2",
        ],
    )
    assert r_pe2.exit_code == 0, r_pe2.output

    r_info = runner.invoke(app, ["info", "--db", str(db_path), "--json"])
    assert r_info.exit_code == 0, r_info.output
    payload = json.loads(r_info.output)
    assert payload["assays"] == {"GRO-cap": 2, "GRO-cap_TAP-minus": 1}
    assert payload["flavors"] == {"grocap_pe_r2": 1, "grocap_se": 1, "grocap_tap_minus_se": 1}


def test_cli_profile_stdout_and_malformed_set(
    tmp_path: Path, fastq_writer, fasta_writer, bed_writer
) -> None:
    runner = CliRunner()
    db_path = tmp_path / "cli_m16_db"
    assert runner.invoke(app, ["init", "--db", str(db_path), "--k", "20"]).exit_code == 0

    # Seed one library for profile stdout mode and metadata update malformed --set checks
    fq_seed = fastq_writer("seed.fastq.gz", [("@r1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])
    assert (
        runner.invoke(
            app,
            ["index", str(fq_seed), "--db", str(db_path), "--id", "SEED_1"],
        ).exit_code
        == 0
    )

    # 1. profile stdout mode (--out omitted) emits valid TSV to stdout
    genome_fa = fasta_writer("g.fa", [("chr1", f"{'A' * 20}{KMER_A}{'C' * 20}")])
    bed_path = bed_writer("loci.bed", [("chr1", 20, 21, "pk_a", 0, "+")])
    r_prof_stdout = runner.invoke(
        app,
        [
            "profile",
            "--db",
            str(db_path),
            "--bed",
            str(bed_path),
            "--fasta",
            str(genome_fa),
        ],
    )
    assert r_prof_stdout.exit_code == 0, r_prof_stdout.output
    prof_df = pl.read_csv(io.StringIO(r_prof_stdout.output), separator="\t")
    assert prof_df.height == 1
    row0 = prof_df.to_dicts()[0]
    assert (row0["locus_id"], row0["external_id"], row0["pos"], row0["plus_count"], row0["minus_count"]) == (
        "pk_a",
        "SEED_1",
        0,
        1,
        0,
    )

    # 2. metadata update malformed --set (missing '=' and empty key)
    for bad_set in ("no_equals_sign", "=missing_key"):
        r_bad_set = runner.invoke(
            app,
            ["metadata", "update", "--db", str(db_path), "--id", "SEED_1", "--set", bad_set],
        )
        assert r_bad_set.exit_code != 0


def test_cli_procap_index_and_ingest_manifest_umi(
    tmp_path: Path, fastq_writer
) -> None:
    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    runner = CliRunner()
    db_path = tmp_path / "cli_procap_db"
    assert runner.invoke(app, ["init", "--db", str(db_path), "--k", "20"]).exit_code == 0

    # 1. `nasca index` with paired-end PRO-cap (`procap_pe_r2`), dual 6+6 UMI, directional dedup,
    #    paired with `PRO-cap_TAP-minus` (`procap_tap_minus_pe_r2`).
    #    Read structure on R2 when reading through to 3' adapter: [5'-UMI (6)] [insert (>=20)] [3'-UMI (6)] [RA3].
    #    Signal has 3 full-length reads at KMER_A (2x AAAAAA/CCCCCC + 1x 1-bp child AAAAAC/CCCCCC -> collapses to 1)
    #    plus 1 short read-through where adapter starts right after 20bp (14bp insert + 6bp 3'-UMI -> filtered as <k).
    sig_r2 = fastq_writer(
        "sig_R2.fastq.gz",
        [
            ("@r1 2:N:0:1", f"AAAAAA{KMER_A}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3))),
            ("@r2 2:N:0:1", f"AAAAAA{KMER_A}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3))),
            ("@r3 2:N:0:1", f"AAAAAC{KMER_A}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3))),
            ("@r4 2:N:0:1", f"ACACAC{KMER_A}{ra3}", "I" * (6 + 20 + len(ra3))),
        ],
    )
    sig_r1 = fastq_writer(
        "sig_R1.fastq.gz",
        [
            ("@r1 1:N:0:1", f"CCCCCC{'G' * 25}", "I" * 31),
            ("@r2 1:N:0:1", f"CCCCCC{'G' * 25}", "I" * 31),
            ("@r3 1:N:0:1", f"CCCCCC{'G' * 25}", "I" * 31),
            ("@r4 1:N:0:1", f"TGTGTG{'G' * 25}", "I" * 31),
        ],
    )
    ctrl_r2 = fastq_writer(
        "ctrl_R2.fastq.gz",
        [
            ("@c1 2:N:0:1", f"TTTTTT{KMER_B}CCCCCC{ra3}", "I" * (6 + 20 + 6 + len(ra3))),
        ],
    )
    ctrl_r1 = fastq_writer(
        "ctrl_R1.fastq.gz",
        [
            ("@c1 1:N:0:1", f"GGGGGG{'A' * 25}", "I" * 31),
        ],
    )

    r_ctrl = runner.invoke(
        app,
        [
            "index",
            str(ctrl_r2),
            "--mate-fastq",
            str(ctrl_r1),
            "--db",
            str(db_path),
            "--id",
            "PC_CTRL",
            "--assay",
            "PRO-cap_TAP-minus",
            "--flavor",
            "procap_tap_minus_pe_r2",
            "--umi-len",
            "6",
            "--umi-3p-len",
            "6",
            "--umi-dedup",
            "directional",
        ],
    )
    assert r_ctrl.exit_code == 0, r_ctrl.output

    r_sig = runner.invoke(
        app,
        [
            "index",
            str(sig_r2),
            "--mate-fastq",
            str(sig_r1),
            "--db",
            str(db_path),
            "--id",
            "PC_SIG",
            "--assay",
            "PRO-cap",
            "--flavor",
            "procap_pe_r2",
            "--paired-control",
            "PC_CTRL",
            "--umi-len",
            "6",
            "--umi-3p-len",
            "6",
            "--umi-dedup",
            "directional",
        ],
    )
    assert r_sig.exit_code == 0, r_sig.output

    r_info = runner.invoke(app, ["info", "--db", str(db_path), "--json"])
    assert r_info.exit_code == 0, r_info.output
    payload = json.loads(r_info.output)
    assert payload["assays"] == {"PRO-cap": 1, "PRO-cap_TAP-minus": 1}
    assert payload["flavors"] == {"procap_pe_r2": 1, "procap_tap_minus_pe_r2": 1}

    r_q = runner.invoke(
        app,
        [
            "query",
            "--db",
            str(db_path),
            "--seq",
            f"a={KMER_A}",
            "--seq",
            f"b={KMER_B}",
        ],
    )
    assert r_q.exit_code == 0, r_q.output
    q_df = pl.read_csv(io.StringIO(r_q.output), separator="\t")
    rows_by_locus = {row["locus_id"]: row for row in q_df.to_dicts()}
    assert rows_by_locus["a"]["external_id"] == "PC_SIG"
    assert rows_by_locus["a"]["total_count"] == 1
    assert rows_by_locus["a"]["total_cpm"] == pytest.approx(1_000_000.0, rel=1e-5)
    assert rows_by_locus["a"]["input_total_count"] == 0
    assert rows_by_locus["a"]["net_cpm"] == pytest.approx(1_000_000.0, rel=1e-5)
    assert rows_by_locus["b"]["total_count"] == 0
    assert rows_by_locus["b"]["input_total_count"] == 1
    assert rows_by_locus["b"]["input_total_cpm"] == pytest.approx(1_000_000.0, rel=1e-5)

    # 2. `nasca ingest-manifest` with CLI `--umi-len` / `--umi-3p-len` / `--umi-dedup exact`
    se_fq = fastq_writer(
        "se_procap.fastq.gz",
        [
            ("@s1", f"AAAAAA{KMER_A}{ra3}", "I" * (6 + 20 + len(ra3))),
            ("@s2", f"AAAAAA{KMER_A}{ra3}", "I" * (6 + 20 + len(ra3))),
            ("@s3", f"AAAAAC{KMER_A}{ra3}", "I" * (6 + 20 + len(ra3))),
        ],
    )
    man_path = tmp_path / "procap_se.tsv"
    with man_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["gsm", "srr", "study_gse", "assay_type", "library_layout", "fastq_path"],
            delimiter="\t",
        )
        w.writeheader()
        w.writerow(
            {
                "gsm": "PC_SE_EXACT",
                "srr": "SRR_PC_SE",
                "study_gse": "GSE_PC",
                "assay_type": "PRO-cap",
                "library_layout": "SINGLE",
                "fastq_path": str(se_fq),
            }
        )
    r_man = runner.invoke(
        app,
        [
            "ingest-manifest",
            str(man_path),
            "--db",
            str(db_path),
            "--umi-len",
            "6",
            "--umi-3p-len",
            "0",
            "--umi-dedup",
            "exact",
        ],
    )
    assert r_man.exit_code == 0, r_man.output
    assert "Ingested 1 libraries" in r_man.output
    with Catalog(db_path, read_only=True) as cat:
        lib = cat.query_libraries({"external_id": "PC_SE_EXACT"})[0]
        assert lib["flavor"] == "procap_se"
        assert lib["umi_len"] == 6
        assert lib["extra_meta"]["umi_dedup"] == "exact"
        assert lib["kept_reads"] == 3
        assert lib["effective_reads"] == 2  # exact keeps AAAAAA and AAAAAC distinct

    # 3. Invalid UMI CLI args exit cleanly with code 1 and Error:
    for bad_args in (
        ["index", str(sig_r2), "--db", str(db_path), "--id", "BAD1", "--umi-dedup", "bogus"],
        ["index", str(sig_r2), "--db", str(db_path), "--id", "BAD2", "--umi-len", "33"],
    ):
        r_bad = runner.invoke(app, bad_args)
        assert r_bad.exit_code == 1, f"expected exit 1 for {bad_args}, got {r_bad.exit_code}: {r_bad.output}"
        assert "Error:" in r_bad.output


def test_cli_metadata_update_clears_nullable_int_columns(
    tmp_path: Path, fastq_writer
) -> None:
    runner = CliRunner()
    db_path = tmp_path / "cli_null_meta_db"
    assert runner.invoke(app, ["init", "--db", str(db_path), "--k", "20"]).exit_code == 0

    fq_ctrl = fastq_writer("ctrl.fastq.gz", [("@c1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_sig = fastq_writer("sig.fastq.gz", [("@s1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))])

    r_ctrl = runner.invoke(
        app,
        [
            "index",
            str(fq_ctrl),
            "--db",
            str(db_path),
            "--id",
            "CTRL_NULL",
            "--assay",
            "csRNA-seq_input",
            "--flavor",
            "csrna_input_se",
            "--meta",
            "taxonomy_id=9606",
        ],
    )
    assert r_ctrl.exit_code == 0, r_ctrl.output

    r_sig = runner.invoke(
        app,
        [
            "index",
            str(fq_sig),
            "--db",
            str(db_path),
            "--id",
            "SIG_NULL",
            "--assay",
            "csRNA-seq",
            "--paired-control",
            "CTRL_NULL",
            "--meta",
            "taxonomy_id=9606",
        ],
    )
    assert r_sig.exit_code == 0, r_sig.output

    with Catalog(db_path, read_only=True) as cat:
        ctrl_id = int(cat.query_libraries({"external_id": "CTRL_NULL"})[0]["library_id"])
        sig_row = cat.query_libraries({"external_id": "SIG_NULL"})[0]
        assert sig_row["taxonomy_id"] == 9606
        assert sig_row["paired_control_library_id"] == ctrl_id

    # Clearing both taxonomy_id and paired_control_library_id with "", "none", and "null" (case-insensitive, stripped).
    for null_tax, null_ctrl in (("", "null"), ("None", "  NONE  "), ("  Null  ", "")):
        r_clear = runner.invoke(
            app,
            [
                "metadata",
                "update",
                "SIG_NULL",
                "--db",
                str(db_path),
                "--set",
                f"taxonomy_id={null_tax}",
                "--set",
                f"paired_control_library_id={null_ctrl}",
            ],
        )
        assert r_clear.exit_code == 0, r_clear.output
        with Catalog(db_path, read_only=True) as cat:
            sig_cleared = cat.query_libraries({"external_id": "SIG_NULL"})[0]
            assert sig_cleared["taxonomy_id"] is None
            assert sig_cleared["paired_control_library_id"] is None

        # Restore integer values before testing the next null literal variant.
        r_restore = runner.invoke(
            app,
            [
                "metadata",
                "update",
                "SIG_NULL",
                "--db",
                str(db_path),
                "--set",
                "taxonomy_id=9606",
                "--set",
                f"paired_control_library_id={ctrl_id}",
            ],
        )
        assert r_restore.exit_code == 0, r_restore.output
        with Catalog(db_path, read_only=True) as cat:
            sig_restored = cat.query_libraries({"external_id": "SIG_NULL"})[0]
            assert sig_restored["taxonomy_id"] == 9606
            assert sig_restored["paired_control_library_id"] == ctrl_id

    # Non-integer strings like 'abc' must still fail with non-zero exit code.
    for bad_set in ("taxonomy_id=abc", "paired_control_library_id=abc"):
        r_bad = runner.invoke(
            app,
            ["metadata", "update", "SIG_NULL", "--db", str(db_path), "--set", bad_set],
        )
        assert r_bad.exit_code != 0


def test_cli_procap_auto_paired_3p_only_min_count_zero_and_umi_errors(
    tmp_path: Path, fastq_writer
) -> None:
    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    runner = CliRunner()
    db_path = tmp_path / "cli_procap_wave2_db"
    assert runner.invoke(app, ["init", "--db", str(db_path), "--k", "20"]).exit_code == 0

    # Dual 6+6 UMI paired FASTQs
    dual_r2 = fastq_writer(
        "auto_R2.fastq.gz",
        [
            ("@a1 2:N:0:1", f"AAAAAA{KMER_A}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3))),
            ("@a2 2:N:0:1", f"AAAAAA{KMER_A}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3))),
            ("@a3 2:N:0:1", f"AAAAAC{KMER_A}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3))),
        ],
    )
    dual_r1 = fastq_writer(
        "auto_R1.fastq.gz",
        [
            ("@a1 1:N:0:1", f"CCCCCC{'G' * 25}", "I" * 31),
            ("@a2 1:N:0:1", f"CCCCCC{'G' * 25}", "I" * 31),
            ("@a3 1:N:0:1", f"CCCCCC{'G' * 25}", "I" * 31),
        ],
    )

    # 1. [MED-04]: `nasca index` with default `--flavor auto` + `--mate-fastq` (NO `--meta library_layout=PAIRED`).
    r_auto_pe = runner.invoke(
        app,
        [
            "index",
            str(dual_r2),
            "--mate-fastq",
            str(dual_r1),
            "--db",
            str(db_path),
            "--id",
            "PC_AUTO_PE",
            "--assay",
            "PRO-cap",
            "--umi-len",
            "6",
            "--umi-3p-len",
            "6",
        ],
    )
    assert r_auto_pe.exit_code == 0, r_auto_pe.output
    with Catalog(db_path, read_only=True) as cat:
        lib_auto = cat.query_libraries({"external_id": "PC_AUTO_PE"})[0]
        assert lib_auto["flavor"] == "procap_pe_r2"
        assert lib_auto["library_layout"] == "PAIRED"
        assert lib_auto["umi_len"] == 6
        assert lib_auto["extra_meta"]["umi_3p_len"] == 6
        assert lib_auto["extra_meta"]["umi_dedup"] == "directional"
        assert lib_auto["kept_reads"] == 3
        assert lib_auto["effective_reads"] == 1

    # 2. [MED-10]: 3'-only UMI (`--umi-len 0 --umi-3p-len 6`) via `nasca index`.
    #    R2 starts directly at KMER_A (no 5' UMI) followed by 6bp 3' UMI copy + RA3; R1 carries 3' UMI.
    u3_r2 = fastq_writer(
        "u3only_R2.fastq.gz",
        [
            ("@u1 2:N:0:1", f"{KMER_A}GGGGGG{ra3}", "I" * (20 + 6 + len(ra3))),
            ("@u2 2:N:0:1", f"{KMER_A}GGGGGG{ra3}", "I" * (20 + 6 + len(ra3))),
            ("@u3 2:N:0:1", f"{KMER_A}GGGGGG{ra3}", "I" * (20 + 6 + len(ra3))),
            ("@u4 2:N:0:1", f"{KMER_A}GGGGGG{ra3}", "I" * (20 + 6 + len(ra3))),
        ],
    )
    u3_r1 = fastq_writer(
        "u3only_R1.fastq.gz",
        [
            ("@u1 1:N:0:1", f"CCCCCC{'G' * 25}", "I" * 31),
            ("@u2 1:N:0:1", f"CCCCCC{'G' * 25}", "I" * 31),
            ("@u3 1:N:0:1", f"CCCCCT{'G' * 25}", "I" * 31),  # Hamming-1 child -> collapses
            ("@u4 1:N:0:1", f"GGGGGG{'G' * 25}", "I" * 31),  # distinct molecule
        ],
    )
    r_u3 = runner.invoke(
        app,
        [
            "index",
            str(u3_r2),
            "--mate-fastq",
            str(u3_r1),
            "--db",
            str(db_path),
            "--id",
            "PC_3P_ONLY",
            "--assay",
            "PRO-cap",
            "--umi-len",
            "0",
            "--umi-3p-len",
            "6",
            "--umi-dedup",
            "directional",
        ],
    )
    assert r_u3.exit_code == 0, r_u3.output
    with Catalog(db_path, read_only=True) as cat:
        lib_u3 = cat.query_libraries({"external_id": "PC_3P_ONLY"})[0]
        assert lib_u3["flavor"] == "procap_pe_r2"
        assert lib_u3["umi_len"] == 0
        assert lib_u3["extra_meta"]["umi_3p_len"] == 6
        assert lib_u3["kept_reads"] == 4
        assert lib_u3["effective_reads"] == 2

    # 3. [MED-08]: `--min-count 0` fails cleanly (exit 1, "Error:") across ingest-manifest and index.
    se_fq = fastq_writer("se_mc.fastq.gz", [("@s1", KMER_A + ra3, "I" * (20 + len(ra3)))])
    man_mc = tmp_path / "mc_zero.tsv"
    man_mc.write_text(
        f"study_gse\tgsm\tsrr\tassay_type\tlibrary_layout\tfastq_path\n"
        f"GSE_MC\tGSM_MC1\tSRR_MC1\tPRO-cap\tSINGLE\t{se_fq}\n",
        encoding="utf-8",
    )
    pe_man = tmp_path / "pe_err.tsv"
    pe_man.write_text(
        f"study_gse\tgsm\tsrr\tassay_type\tlibrary_layout\tfastq_path\tmate_fastq_path\n"
        f"GSE_PE\tGSM_PE1\tSRR_PE1\tPRO-cap\tPAIRED\t{dual_r2}\t{dual_r1}\n",
        encoding="utf-8",
    )

    for mc_args in (
        ["ingest-manifest", str(man_mc), "--db", str(db_path), "--min-count", "0"],
        ["index", str(se_fq), "--db", str(db_path), "--id", "BAD_MC0", "--min-count", "0"],
    ):
        r_mc = runner.invoke(app, mc_args)
        assert r_mc.exit_code == 1, f"expected exit 1 for {mc_args}, got {r_mc.exit_code}: {r_mc.output}"
        assert "Error:" in r_mc.output

    # 4. [MED-10]: CLI `--umi-3p-len` error exit codes across index and ingest-manifest.
    for bad_umi_args in (
        # SINGLE + --umi-3p-len 6
        ["index", str(se_fq), "--db", str(db_path), "--id", "BAD_SE_U3", "--assay", "PRO-cap", "--flavor", "procap_se", "--umi-3p-len", "6"],
        ["index", str(se_fq), "--db", str(db_path), "--id", "BAD_SE_META_U3", "--assay", "PRO-cap", "--meta", "library_layout=SINGLE", "--umi-3p-len", "6"],
        # PAIRED + --umi-3p-len 6 without --mate-fastq
        ["index", str(dual_r2), "--db", str(db_path), "--id", "BAD_NO_MATE", "--assay", "PRO-cap", "--flavor", "procap_pe_r2", "--umi-3p-len", "6"],
        # --umi-len 20 --umi-3p-len 20 (> 32)
        ["index", str(dual_r2), "--mate-fastq", str(dual_r1), "--db", str(db_path), "--id", "BAD_OVER32", "--assay", "PRO-cap", "--flavor", "procap_pe_r2", "--umi-len", "20", "--umi-3p-len", "20"],
        ["ingest-manifest", str(pe_man), "--db", str(db_path), "--umi-len", "20", "--umi-3p-len", "20"],
    ):
        r_err = runner.invoke(app, bad_umi_args)
        assert r_err.exit_code == 1, f"expected exit 1 for {bad_umi_args}, got {r_err.exit_code}: {r_err.output}"
        assert "Error:" in r_err.output


def test_public_surface_excludes_internal_pull_bridges() -> None:
    import nasca

    for removed in ("pull_seqout", "search_encode", "pull_encode", "seqout_bridge", "encode_bridge"):
        assert removed not in nasca.__all__
        assert not hasattr(nasca, removed)
        assert not hasattr(NascaDB, removed)

    runner = CliRunner()
    r_help = runner.invoke(app, ["--help"])
    assert r_help.exit_code == 0, r_help.output
    for cmd_name in ("pull-seqout", "search-encode", "pull-encode"):
        assert cmd_name not in r_help.output






