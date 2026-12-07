from __future__ import annotations

import math
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy.sparse as sp

from conftest import (
    ADAPTER,
    KMER_A as KMER_PLUS,
    KMER_B as KMER_MINUS_SENSE,
    KMER_C as KMER_CTRL,
    KMER_D as KMER_AGG,
    KMER_FILLER,
    KMER_PAL,
    revcomp as _revcomp,
    write_bed as _write_bed,
)
from nasca.query import NascaDB


def test_raw_sequence_query_stranded_cpm_paired_input_and_anndata(
    tmp_path: Path, fastq_writer
) -> None:
    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    # Signal library: 10 effective reads -> KMER_PLUS (2 reads), KMER_MINUS_SENSE (3 reads),
    # KMER_PAL (1 read), filler (4 reads).
    # Input library: 5 effective reads -> KMER_PLUS (1 read), KMER_CTRL (4 reads).
    filler = "ATGCATGCATGCATGCATGC"
    sig_reads = (
        [("@sp" + str(i), KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(2)]
        + [("@sm" + str(i), KMER_MINUS_SENSE + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(3)]
        + [("@spal", KMER_PAL + ADAPTER, "I" * (20 + len(ADAPTER)))]
        + [("@sf" + str(i), filler + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(4)]
    )
    ctrl_reads = [("@cp", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER)))] + [
        ("@cc" + str(i), KMER_CTRL + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(4)
    ]

    fq_sig = fastq_writer("sig.fastq.gz", sig_reads)
    fq_ctrl = fastq_writer("ctrl.fastq.gz", ctrl_reads)

    db.index_library(
        [fq_ctrl],
        external_id="CTRL1",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
        metadata={"cell_type": "U2OS"},
    )
    db.index_library(
        [fq_sig],
        external_id="SIG1",
        assay_type="csRNA-seq",
        flavor="csrna_se",
        paired_control_id="CTRL1",
        metadata={"cell_type": "U2OS"},
    )

    # Locus 0: + has KMER_PLUS and - has revcomp(KMER_MINUS_SENSE)
    seq_both = f"{_revcomp(KMER_MINUS_SENSE)}CCCCC{KMER_PLUS}"
    # Locus 1: palindrome queried on both strands -> deduplicated in total!
    # Locus 2: zero hits in both signal and input -> tests zero/zero sparsity pattern!
    seq_zero = "ACTGACTGACTGACTGACTGACTG"
    res = db.query(
        sequences=[
            ("loc_both", seq_both),
            ("loc_pal", KMER_PAL),
            ("loc_zero", seq_zero),
        ],
        pseudocount=0.5,
    )

    df = res.to_polars(dense=False).sort("locus_id")
    assert df["locus_id"].to_list() == ["loc_both", "loc_pal"]
    assert df["external_id"].to_list() == ["SIG1", "SIG1"]

    by_loc = {r["locus_id"]: r for r in df.to_dicts()}
    b = by_loc["loc_both"]
    assert b["plus_count"] == 2
    assert b["minus_count"] == 3
    assert b["total_count"] == 5
    assert b["plus_cpm"] == pytest.approx(200_000.0)
    assert b["minus_cpm"] == pytest.approx(300_000.0)
    assert b["total_cpm"] == pytest.approx(500_000.0)
    assert b["input_plus_count"] == 1
    assert b["input_minus_count"] == 0
    assert b["input_total_count"] == 1
    assert b["input_plus_cpm"] == pytest.approx(200_000.0)
    assert b["input_minus_cpm"] == pytest.approx(0.0)
    assert b["input_total_cpm"] == pytest.approx(200_000.0)
    assert b["net_cpm"] == pytest.approx(300_000.0)
    assert b["plus_net_cpm"] == pytest.approx(0.0)
    assert b["minus_net_cpm"] == pytest.approx(300_000.0)
    assert b["log2fc_over_input"] == pytest.approx(math.log2((500_000.0 + 0.5) / (200_000.0 + 0.5)), rel=1e-5)
    assert b["plus_log2fc_over_input"] == pytest.approx(0.0, abs=1e-5)
    assert b["minus_log2fc_over_input"] == pytest.approx(math.log2((300_000.0 + 0.5) / 0.5), rel=1e-5)

    p = by_loc["loc_pal"]
    assert p["plus_count"] == 1
    assert p["minus_count"] == 1
    assert p["total_count"] == 1  # Palindrome deduplicated across strands

    # AnnData sparse CSR contract & var diagnostics.
    adata = res.to_anndata()
    assert adata.shape == (1, 3)
    assert adata.obs_names.tolist() == ["SIG1"]
    assert adata.var_names.tolist() == ["loc_both", "loc_pal", "loc_zero"]
    assert sp.issparse(adata.X) and adata.X.format == "csr"
    expected_layers = {
        "counts",
        "plus_counts",
        "minus_counts",
        "plus_cpm",
        "minus_cpm",
        "input_counts",
        "input_plus_counts",
        "input_minus_counts",
        "input_cpm",
        "input_plus_cpm",
        "input_minus_cpm",
        "net_cpm",
        "plus_net_cpm",
        "minus_net_cpm",
        "log2fc_over_input",
        "plus_log2fc_over_input",
        "minus_log2fc_over_input",
    }
    assert expected_layers.issubset(set(adata.layers.keys()))
    for name, mat in adata.layers.items():
        assert sp.issparse(mat) and mat.format == "csr", f"layer {name} must be CSR"
    # loc_zero (col 2) must stay structural zero in net_cpm and log2fc_over_input
    assert adata.layers["log2fc_over_input"][:, 2].nnz == 0
    assert adata.layers["net_cpm"][:, 2].nnz == 0

    for col in ("locus_len", "n_kmers_total", "n_kmers_masked", "n_kmers_hit_any"):
        assert col in adata.var.columns

    # Write & reload roundtrips (.parquet, .tsv, .csv, .h5ad)
    for ext in (".parquet", ".tsv", ".csv", ".h5ad"):
        out_p = tmp_path / f"out{ext}"
        res.write(out_p)
        assert out_p.is_file()
    reloaded = ad.read_h5ad(tmp_path / "out.h5ad")
    assert reloaded.shape == (1, 3)
    assert pl.read_parquet(tmp_path / "out.parquet").height == 2


def test_bed_1bp_tss_and_chromosome_edge_clamping(
    tmp_path: Path, fastq_writer, fasta_writer
) -> None:
    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    # Construct a 150-bp contig where:
    # - TSS at pos=100 has KMER_PLUS starting at [100..120) on +
    #   and revcomp(KMER_MINUS_SENSE) on [81..101) so 5' - TSS at pos=100 is KMER_MINUS_SENSE.
    # - Neighboring positions 99 and 101 have distinct k-mers that are NOT in the library (or have
    #   distractor reads to ensure 1-bp BED doesn't shift/spill into neighbors!).
    contig_list = list("A" * 150)
    minus_5p_window = _revcomp(KMER_MINUS_SENSE)  # 20 bp at [81..101)
    # Wait: pos 100 is shared as last base of [81..101) and first base of [100..120)!
    # Make sure minus_5p_window[19] == KMER_PLUS[0] by adjusting or putting distinct flanking seq:
    # Check: KMER_PLUS[0] = 'A', KMER_MINUS_SENSE = "TTCAGGCATGCGATCAGTTC" -> revcomp starts with 'G', ends with 'A'!
    assert minus_5p_window[-1] == KMER_PLUS[0]
    contig_list[81:101] = list(minus_5p_window)
    contig_list[100:120] = list(KMER_PLUS)

    # Edge k-mers near chromosome start (pos 5..25 -> + TSS at pos=5) and end (pos 125..145 -> - TSS at pos=144)
    edge_start_plus = "CGATCGATCGATCGATCGAT"  # 20 bp
    edge_end_minus_sense = "GCATGCATGCATGCATGCAT"  # 20 bp
    contig_list[5:25] = list(edge_start_plus)
    contig_list[125:145] = list(_revcomp(edge_end_minus_sense))
    contig_seq = "".join(contig_list)
    L = len(contig_seq)

    # Distractor k-mer shifted by 1 bp at pos 101 (+ strand) to prove 1-bp BED [100, 101) doesn't spill!
    distractor_plus_101 = contig_seq[101:121]

    fq = fastq_writer(
        "sig.fastq.gz",
        [
            ("@p1", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@m1", KMER_MINUS_SENSE + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@d1", distractor_plus_101 + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@es", edge_start_plus + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@ee", edge_end_minus_sense + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    db.index_library([fq], external_id="SIG1")
    fasta_path = fasta_writer("chr1.fa", [("chr1", contig_seq)])

    bed_path = _write_bed(
        tmp_path / "edge.bed",
        [
            ("chr1", 100, 101, "tss_1bp"),
            ("chr1", 3, 15, "left_edge"),
            ("chr1", L - 10, L, "right_edge"),
        ],
    )

    res = db.query(bed=bed_path, fasta=fasta_path)
    df = res.to_polars(dense=True).sort("locus_id")
    rows = {r["locus_id"]: r for r in df.to_dicts()}
    var_rows = {r["locus_id"]: r for r in res.var.to_dicts()}

    # 1-bp TSS: exact 1 + and 1 - k-mer, distractor at 101 NOT counted!
    assert var_rows["tss_1bp"]["locus_len"] == 1
    assert var_rows["tss_1bp"]["n_kmers_total"] == 2
    assert rows["tss_1bp"]["plus_count"] == 1
    assert rows["tss_1bp"]["minus_count"] == 1
    assert rows["tss_1bp"]["total_count"] == 2

    # Left edge [3, 15): clamped cleanly at 0, detects + initiation at pos=5
    assert var_rows["left_edge"]["locus_len"] == 12
    assert rows["left_edge"]["plus_count"] == 1
    assert rows["left_edge"]["minus_count"] == 0

    # Right edge [L-10, L): clamped cleanly at L, detects - initiation at pos=144
    assert var_rows["right_edge"]["locus_len"] == 10
    assert rows["right_edge"]["plus_count"] == 0
    assert rows["right_edge"]["minus_count"] == 1


def test_paired_control_attachment_unpaired_and_orphan_controls(
    tmp_path: Path, fastq_writer
) -> None:
    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    fq_ctrl_paired = fastq_writer(
        "ctrl_paired.fastq.gz",
        [("@c1", KMER_CTRL + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq_sig_paired = fastq_writer(
        "sig_paired.fastq.gz",
        [("@s1", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq_sig_unpaired = fastq_writer(
        "sig_unpaired.fastq.gz",
        [("@s2", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq_ctrl_orphan = fastq_writer(
        "ctrl_orphan.fastq.gz",
        [("@co", KMER_CTRL + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq_sig_other = fastq_writer(
        "sig_other.fastq.gz",
        [("@so", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )

    db.index_library(
        [fq_ctrl_paired],
        external_id="CTRL_PAIRED",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
        metadata={"cell_type": "U2OS"},
    )
    db.index_library(
        [fq_sig_paired],
        external_id="SIG_PAIRED",
        assay_type="csRNA-seq",
        flavor="csrna_se",
        paired_control_id="CTRL_PAIRED",
        metadata={"cell_type": "U2OS"},
    )
    db.index_library(
        [fq_sig_unpaired],
        external_id="SIG_UNPAIRED",
        assay_type="csRNA-seq",
        flavor="csrna_se",
        metadata={"cell_type": "U2OS"},
    )
    db.index_library(
        [fq_ctrl_orphan],
        external_id="CTRL_ORPHAN",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
        metadata={"cell_type": "U2OS"},
    )
    db.index_library(
        [fq_sig_other],
        external_id="SIG_HEPG2",
        assay_type="csRNA-seq",
        flavor="csrna_se",
        paired_control_id="CTRL_ORPHAN",
        metadata={"cell_type": "HepG2"},
    )

    # Filter to U2OS: SIG_PAIRED (paired with CTRL_PAIRED), SIG_UNPAIRED (unpaired),
    # and CTRL_ORPHAN (its paired signal SIG_HEPG2 was filtered out -> stays standalone!).
    res = db.query(
        sequences=[("loc_p", KMER_PLUS), ("loc_c", KMER_CTRL)],
        where={"cell_type": "U2OS"},
        include_input=True,
    )
    obs_ids = res.obs["external_id"].to_list()
    assert obs_ids == ["SIG_PAIRED", "SIG_UNPAIRED", "CTRL_ORPHAN"]
    assert res.obs["has_paired_input"].to_list() == [True, False, False]
    assert res.obs["paired_control_external_id"].to_list() == ["CTRL_PAIRED", None, None]

    tidy = res.to_polars(dense=False)
    paired_rows = tidy.filter(pl.col("external_id") == "SIG_PAIRED").sort("locus_id")
    # Notice loc_c has 0 signal count but 1 input_total_count -> emitted in sparse tidy!
    assert paired_rows["locus_id"].to_list() == ["loc_c", "loc_p"]
    assert paired_rows["total_count"].to_list() == [0, 1]
    assert paired_rows["input_total_count"].to_list() == [1, 0]

    unpaired_rows = tidy.filter(pl.col("external_id") == "SIG_UNPAIRED")
    assert unpaired_rows["input_total_count"].null_count() == unpaired_rows.height
    assert unpaired_rows["net_cpm"].null_count() == unpaired_rows.height

    orphan_rows = tidy.filter(pl.col("external_id") == "CTRL_ORPHAN")
    assert orphan_rows["locus_id"].to_list() == ["loc_c"]
    assert orphan_rows["total_count"].to_list() == [1]
    assert orphan_rows["input_total_count"].null_count() == 1

    # Explicit control assay query returns all input libraries as standalone rows.
    ctrl_only = db.query(
        sequences=[("loc_c", KMER_CTRL)],
        where={"assay_type": "csRNA-seq_input"},
        include_input=True,
    )
    assert ctrl_only.obs["external_id"].to_list() == ["CTRL_PAIRED", "CTRL_ORPHAN"]
    assert ctrl_only.to_polars()["total_count"].to_list() == [1, 1]


def test_aggregate_by_includes_zero_count_libraries_in_mean_and_median(
    tmp_path: Path, fastq_writer
) -> None:
    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    filler = KMER_FILLER
    # 4 U2OS libraries:
    # - U1: 1 count of KMER_AGG out of 25 effective reads -> exact 40_000.0 CPM
    # - U2..U4: 0 counts of KMER_AGG out of 25 effective reads -> 0.0 CPM
    reads_hit = [("@h0", KMER_AGG + ADAPTER, "I" * (20 + len(ADAPTER)))] + [
        (f"@f{i}", filler + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(24)
    ]
    reads_zero = [(f"@z{i}", filler + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(25)]

    fq_hit = fastq_writer("u1.fastq.gz", reads_hit)
    fq_z1 = fastq_writer("u2.fastq.gz", reads_zero)
    fq_z2 = fastq_writer("u3.fastq.gz", reads_zero)
    fq_z3 = fastq_writer("u4.fastq.gz", reads_zero)
    fq_hepg2 = fastq_writer("h1.fastq.gz", reads_zero)

    db.index_library([fq_hit], external_id="U1", metadata={"cell_type": "U2OS"})
    db.index_library([fq_z1], external_id="U2", metadata={"cell_type": "U2OS"})
    db.index_library([fq_z2], external_id="U3", metadata={"cell_type": "U2OS"})
    db.index_library([fq_z3], external_id="U4", metadata={"cell_type": "U2OS"})
    db.index_library([fq_hepg2], external_id="H1", metadata={"cell_type": "HepG2"})

    res = db.query(sequences=[("loc_agg", KMER_AGG)])

    agg_mean = res.aggregate_by(["cell_type"], metric="cpm", agg="mean")
    u2os_mean = agg_mean.filter(pl.col("cell_type") == "U2OS")["cpm"].to_list()[0]
    hepg2_mean = agg_mean.filter(pl.col("cell_type") == "HepG2")["cpm"].to_list()[0]
    assert u2os_mean == pytest.approx(10_000.0)
    assert hepg2_mean == pytest.approx(0.0)

    agg_median = res.aggregate_by(["cell_type"], metric="cpm", agg="median")
    u2os_med = agg_median.filter(pl.col("cell_type") == "U2OS")["cpm"].to_list()[0]
    assert u2os_med == pytest.approx(0.0)

    agg_sum = res.aggregate_by(["cell_type"], metric="cpm", agg="sum")
    u2os_sum = agg_sum.filter(pl.col("cell_type") == "U2OS")["cpm"].to_list()[0]
    assert u2os_sum == pytest.approx(40_000.0)

    agg_max = res.aggregate_by(["cell_type"], metric="cpm", agg="max")
    u2os_max = agg_max.filter(pl.col("cell_type") == "U2OS")["cpm"].to_list()[0]
    assert u2os_max == pytest.approx(40_000.0)

    # Empty query result (0 matching libraries) stays well-typed across exports.
    empty_res = db.query(sequences=[("loc_agg", KMER_AGG)], where={"cell_type": "NO_SUCH_CELL"})
    assert empty_res.shape == (0, 1)
    assert empty_res.to_polars().height == 0
    assert empty_res.to_anndata().shape == (0, 1)
    assert empty_res.aggregate_by(["cell_type"]).height == 0
    with pytest.raises(ValueError):
        empty_res.aggregate_by(["cell_type"], metric="net_cpm")


def test_paired_negative_log2fc_aggregate_and_signal_only_filters(
    tmp_path: Path, fastq_writer
) -> None:
    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    filler = "ATGCATGCATGCATGCATGC"
    # L1 (U2OS): signal=10 reads (1 KMER_PLUS), input=10 reads (4 KMER_PLUS) -> negative log2fc
    # L2 (U2OS): signal=10 reads (4 KMER_PLUS), input=10 reads (1 KMER_PLUS) -> positive log2fc
    # L3 (U2OS): signal=10 reads (0 KMER_PLUS), input=10 reads (0 KMER_PLUS) -> log2fc == 0.0
    # L4 (U2OS): unpaired signal (1 KMER_PLUS) -> excluded from paired metric denominator!
    # Also KMER_CTRL appears in 10/10 reads in input only (100% of input, 0% of signal):
    # max_runs_fraction=0.5 MUST NOT mask KMER_CTRL because filters evaluate strictly on signal runs!
    def _mk_reads(prefix: str, target_kmer: str, n_target: int, n_total: int) -> list[tuple[str, str, str]]:
        return [(f"@{prefix}t{i}", target_kmer + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(n_target)] + [
            (f"@{prefix}f{i}", filler + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(n_total - n_target)
        ]

    fq_c1 = fastq_writer("c1.fq.gz", _mk_reads("c1", KMER_PLUS, 4, 9) + [("@ck1", KMER_CTRL + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_s1 = fastq_writer("s1.fq.gz", _mk_reads("s1", KMER_PLUS, 1, 10))
    fq_c2 = fastq_writer("c2.fq.gz", _mk_reads("c2", KMER_PLUS, 1, 9) + [("@ck2", KMER_CTRL + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_s2 = fastq_writer("s2.fq.gz", _mk_reads("s2", KMER_PLUS, 4, 10))
    fq_c3 = fastq_writer("c3.fq.gz", _mk_reads("c3", KMER_PLUS, 0, 9) + [("@ck3", KMER_CTRL + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_s3 = fastq_writer("s3.fq.gz", _mk_reads("s3", KMER_PLUS, 0, 10))
    fq_s4 = fastq_writer("s4.fq.gz", _mk_reads("s4", KMER_PLUS, 1, 10))

    for cid, fq in [("C1", fq_c1), ("C2", fq_c2), ("C3", fq_c3)]:
        db.index_library([fq], external_id=cid, assay_type="csRNA-seq_input", flavor="csrna_input_se", metadata={"cell_type": "U2OS"})
    db.index_library([fq_s1], external_id="S1", paired_control_id="C1", metadata={"cell_type": "U2OS"})
    db.index_library([fq_s2], external_id="S2", paired_control_id="C2", metadata={"cell_type": "U2OS"})
    db.index_library([fq_s3], external_id="S3", paired_control_id="C3", metadata={"cell_type": "U2OS"})
    db.index_library([fq_s4], external_id="S4", metadata={"cell_type": "U2OS"})

    res = db.query(
        sequences=[("loc_p", KMER_PLUS), ("loc_ctrl", KMER_CTRL)],
        max_runs_fraction=0.6,
        pseudocount=0.5,
    )
    # KMER_PLUS appears in 3/4 signal runs (0.75 > 0.6) -> masked globally!
    # KMER_CTRL appears in 0/4 signal runs (only in input controls!) -> NOT masked!
    var_by_id = {r["locus_id"]: r for r in res.var.to_dicts()}
    assert var_by_id["loc_p"]["n_kmers_masked"] == 1
    assert var_by_id["loc_ctrl"]["n_kmers_masked"] == 0
    assert res.to_polars().filter(pl.col("locus_id") == "loc_ctrl").height == 3

    # Unfiltered query checks negative log2fc median/mean over the 3 paired U2OS libraries.
    res_unfiltered = db.query(sequences=KMER_PLUS, pseudocount=0.5)
    lfc1 = math.log2((100_000.0 + 0.5) / (400_000.0 + 0.5))
    lfc2 = math.log2((400_000.0 + 0.5) / (100_000.0 + 0.5))
    lfc3 = 0.0
    med = res_unfiltered.aggregate_by(["cell_type"], metric="log2fc_over_input", agg="median")
    assert med["n_libraries"].to_list() == [3]
    assert med["log2fc_over_input"].to_list()[0] == pytest.approx(0.0, abs=1e-5)
    mean = res_unfiltered.aggregate_by(["cell_type"], metric="log2fc_over_input", agg="mean")
    assert mean["log2fc_over_input"].to_list()[0] == pytest.approx((lfc1 + lfc2 + lfc3) / 3.0, abs=1e-5)
    mx = res_unfiltered.aggregate_by(["cell_type"], metric="log2fc_over_input", agg="max")
    assert mx["log2fc_over_input"].to_list()[0] == pytest.approx(lfc2, rel=1e-5)


def test_orphan_control_not_treated_as_signal_in_filters_and_direct_control_query(
    tmp_path: Path, fastq_writer
) -> None:
    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    filler = "ATGCATGCATGCATGCATGC"

    def _mk_reads(prefix: str, kmers: list[tuple[str, int]], n_total: int) -> list[tuple[str, str, str]]:
        reads: list[tuple[str, str, str]] = []
        for k_idx, (kmer, count) in enumerate(kmers):
            for i in range(count):
                reads.append((f"@{prefix}_{k_idx}_{i}", kmer + ADAPTER, "I" * (20 + len(ADAPTER))))
        n_used = len(reads)
        for i in range(n_total - n_used):
            reads.append((f"@{prefix}_f_{i}", filler + ADAPTER, "I" * (20 + len(ADAPTER))))
        return reads

    # S1 (10 reads): KMER_CTRL=1 (100k CPM), KMER_AGG=1, KMER_PAL=1
    # S2 (10 reads): KMER_PAL=1
    # CTRL_ORPHAN (10 reads, csRNA-seq_input, unlinked): KMER_CTRL=9 (900k CPM), KMER_AGG=1
    fq_s1 = fastq_writer(
        "s1.fq.gz",
        _mk_reads("s1", [(KMER_CTRL, 1), (KMER_AGG, 1), (KMER_PAL, 1)], 10),
    )
    fq_s2 = fastq_writer(
        "s2.fq.gz",
        _mk_reads("s2", [(KMER_PAL, 1)], 10),
    )
    fq_ctrl = fastq_writer(
        "ctrl_orphan.fq.gz",
        _mk_reads("co", [(KMER_CTRL, 9), (KMER_AGG, 1)], 10),
    )

    db.index_library([fq_s1], external_id="S1", assay_type="csRNA-seq", flavor="csrna_se")
    db.index_library([fq_s2], external_id="S2", assay_type="csRNA-seq", flavor="csrna_se")
    db.index_library(
        [fq_ctrl],
        external_id="CTRL_ORPHAN",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
    )

    loci = [
        ("loc_ctrl", KMER_CTRL),
        ("loc_agg", KMER_AGG),
        ("loc_pal", KMER_PAL),
    ]

    for include_input in (True, False):
        # max_kmer_cpm=200_000: CTRL_ORPHAN has 900k CPM of KMER_CTRL, S1 has 100k CPM.
        # Only signal runs count -> KMER_CTRL must NOT be masked.
        res_cpm = db.query(
            sequences=loci,
            where=None,
            include_input=include_input,
            max_kmer_cpm=200_000.0,
        )
        var_cpm = {r["locus_id"]: r for r in res_cpm.var.to_dicts()}
        assert var_cpm["loc_ctrl"]["n_kmers_masked"] == 0
        df_cpm = res_cpm.to_polars()
        assert (
            df_cpm.filter((pl.col("external_id") == "S1") & (pl.col("locus_id") == "loc_ctrl"))[
                "total_count"
            ].to_list()
            == [1]
        )

        # max_runs_fraction=0.5:
        # - KMER_AGG is in 1/2 signals (0.5 <= 0.5) and 1 orphan control -> MUST NOT be masked.
        # - KMER_PAL is in 2/2 signals (1.0 > 0.5) -> MUST be masked (and if n_signal_runs were
        #   inflated by CTRL_ORPHAN to 3, 2/3 > 0.75 test below catches it too).
        res_frac50 = db.query(
            sequences=loci,
            where=None,
            include_input=include_input,
            max_runs_fraction=0.5,
        )
        var_frac50 = {r["locus_id"]: r for r in res_frac50.var.to_dicts()}
        assert var_frac50["loc_agg"]["n_kmers_masked"] == 0
        assert var_frac50["loc_pal"]["n_kmers_masked"] == 1

        # max_runs_fraction=0.75: real n_signal_runs=2 => 2/2=1.0 > 0.75 => KMER_PAL masked.
        # (If CTRL_ORPHAN inflated n_signal_runs to 3, 2/3=0.667 <= 0.75 would wrongly survive!)
        res_frac75 = db.query(
            sequences=loci,
            where=None,
            include_input=include_input,
            max_runs_fraction=0.75,
        )
        var_frac75 = {r["locus_id"]: r for r in res_frac75.var.to_dicts()}
        assert var_frac75["loc_pal"]["n_kmers_masked"] == 1

        # Explicit control query: n_signal_runs == 0 disables signal-only masking in Rust.
        res_ctrl_only = db.query(
            sequences=loci,
            where={"assay_type": "csRNA-seq_input"},
            include_input=include_input,
            max_kmer_cpm=1.0,
            max_runs_fraction=0.1,
        )
        var_ctrl_only = {r["locus_id"]: r for r in res_ctrl_only.var.to_dicts()}
        assert var_ctrl_only["loc_ctrl"]["n_kmers_masked"] == 0
        assert var_ctrl_only["loc_agg"]["n_kmers_masked"] == 0
        df_ctrl_only = res_ctrl_only.to_polars().sort("locus_id")
        assert df_ctrl_only["external_id"].to_list() == ["CTRL_ORPHAN", "CTRL_ORPHAN"]
        assert df_ctrl_only["locus_id"].to_list() == ["loc_agg", "loc_ctrl"]
        assert df_ctrl_only["total_count"].to_list() == [1, 9]


def test_aggregate_by_singular_input_count_aliases(tmp_path: Path, fastq_writer) -> None:
    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    fq_ctrl = fastq_writer(
        "ctrl.fq.gz",
        [
            ("@cp0", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@cp1", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@cm0", KMER_MINUS_SENSE + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@cm1", KMER_MINUS_SENSE + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@cm2", KMER_MINUS_SENSE + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_sig = fastq_writer(
        "sig.fq.gz",
        [("@sp0", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )

    db.index_library(
        [fq_ctrl],
        external_id="C1",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
        metadata={"cell_type": "U2OS"},
    )
    db.index_library(
        [fq_sig],
        external_id="S1",
        paired_control_id="C1",
        metadata={"cell_type": "U2OS"},
    )

    seq_both = f"{_revcomp(KMER_MINUS_SENSE)}CCCCC{KMER_PLUS}"
    res = db.query(sequences=[("loc_both", seq_both)])

    agg_in_plus = res.aggregate_by(["cell_type"], metric="input_plus_count", agg="sum")
    agg_in_minus = res.aggregate_by(["cell_type"], metric="input_minus_count", agg="sum")
    assert agg_in_plus["input_plus_count"].to_list() == [2]
    assert agg_in_minus["input_minus_count"].to_list() == [3]




def test_sparse_column_medians_even_and_odd_with_neg_zero_pos() -> None:
    from nasca.query import _sparse_column_medians

    # 4 rows (even n) across 6 columns covering all combinations of negative, implicit zero, and positive values:
    # col 0: [-4, -2, -1, 0]  -> median = (-2 + -1) / 2 = -1.5
    # col 1: [-4,  0,  0, 6]  -> median = (0 + 0) / 2 = 0.0
    # col 2: [-4, -2,  2, 6]  -> median = (-2 + 2) / 2 = 0.0
    # col 3: [ 0,  0,  2, 6]  -> median = (0 + 2) / 2 = 1.0
    # col 4: [-6, -2,  0, 4]  -> median = (-2 + 0) / 2 = -1.0
    # col 5: [ 0,  0,  0, 0]  -> median = 0.0 (all structural zeros)
    dense_even = np.array(
        [
            [-4.0, -4.0, -4.0, 0.0, -6.0, 0.0],
            [-2.0,  0.0, -2.0, 0.0, -2.0, 0.0],
            [-1.0,  0.0,  2.0, 2.0,  0.0, 0.0],
            [ 0.0,  6.0,  6.0, 6.0,  4.0, 0.0],
        ],
        dtype=np.float32,
    )
    med_even = _sparse_column_medians(sp.csr_matrix(dense_even), n_rows=4)
    np.testing.assert_allclose(med_even, np.median(dense_even, axis=0), atol=1e-6)
    np.testing.assert_allclose(med_even, [-1.5, 0.0, 0.0, 1.0, -1.0, 0.0], atol=1e-6)

    # n=2 even cases: [-3, 5] -> 1.0, [0, 4] -> 2.0, [-4, 0] -> -2.0
    dense_2 = np.array([[-3.0, 0.0, -4.0], [5.0, 4.0, 0.0]], dtype=np.float32)
    med_2 = _sparse_column_medians(sp.csc_matrix(dense_2), n_rows=2)
    np.testing.assert_allclose(med_2, [1.0, 2.0, -2.0], atol=1e-6)

    # Empty / n_rows=0 edge case
    empty = sp.csr_matrix((0, 3), dtype=np.float32)
    np.testing.assert_allclose(_sparse_column_medians(empty, n_rows=0), [0.0, 0.0, 0.0])


def test_query_aggregate_edge_cases_validation_pandas_filters_and_empty_paired(
    tmp_path: Path, fastq_writer
) -> None:
    from nasca.query import _scale_csr_cpm

    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    low_comp = "ACACACACACACACACACAC"
    fq_c1 = fastq_writer("c1.fq.gz", [("@c1", KMER_CTRL + ADAPTER, "I" * (20 + len(ADAPTER)))])
    fq_s1 = fastq_writer(
        "s1.fq.gz",
        [
            ("@s1a", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s1b", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s1c", KMER_AGG + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@s1lc", low_comp + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    # Unpaired HepG2 library so HepG2 has n_libraries == 0 for paired metrics!
    fq_s2 = fastq_writer("s2.fq.gz", [("@s2a", KMER_PLUS + ADAPTER, "I" * (20 + len(ADAPTER)))])
    # Library with 0 kept reads (effective_reads == 0)
    fq_zero_eff = fastq_writer("z_eff.fq.gz", [("@short", "ACGTACGT" + ADAPTER, "I" * (8 + len(ADAPTER)))])

    db.index_library(
        [fq_c1],
        external_id="C1",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
        metadata={"cell_type": "U2OS"},
    )
    db.index_library([fq_s1], external_id="S1", paired_control_id="C1", metadata={"cell_type": "U2OS"})
    db.index_library([fq_s2], external_id="S2", metadata={"cell_type": "HepG2"})
    db.index_library([fq_zero_eff], external_id="S_ZERO_EFF", metadata={"cell_type": "HeLa"})

    # 1) pseudocount <= 0 / NaN / inf raises ValueError.
    for bad_pc in (0.0, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="pseudocount"):
            db.query(sequences=KMER_PLUS, pseudocount=bad_pc)

    # 2) effective_reads == 0 produces 0.0 CPM safely (both via _scale_csr_cpm and end-to-end query).
    counts_mat = sp.csr_matrix(np.array([[5], [3]], dtype=np.uint32))
    scaled = _scale_csr_cpm(counts_mat, np.array([0, 10], dtype=np.int64))
    assert scaled.toarray().ravel().tolist() == pytest.approx([0.0, 300_000.0])
    res_zero_eff = db.query(sequences=[("loc_p", KMER_PLUS)], where={"external_id": "S_ZERO_EFF"})
    assert res_zero_eff.obs["effective_reads"].to_list() == [0]
    assert res_zero_eff.to_polars(dense=True)["total_cpm"].to_list() == [0.0]

    # 3) min_run_count > 1 filters singleton KMER_AGG while retaining KMER_PLUS (count=2 in S1).
    res_mc2 = db.query(
        sequences=[("loc_p", KMER_PLUS), ("loc_agg", KMER_AGG)],
        where={"external_id": "S1"},
        min_run_count=2,
    )
    assert res_mc2.to_polars(dense=False)["locus_id"].to_list() == ["loc_p"]
    assert res_mc2.to_polars(dense=False)["total_count"].to_list() == [2]

    # 4) mask_low_complexity=True masks low_comp while keeping KMER_PLUS.
    res_lc = db.query(
        sequences=[("loc_p", KMER_PLUS), ("loc_lc", low_comp)],
        where={"external_id": "S1"},
        mask_low_complexity=True,
    )
    var_lc = {r["locus_id"]: r["n_kmers_masked"] for r in res_lc.var.to_dicts()}
    assert var_lc == {"loc_p": 0, "loc_lc": 2}
    assert res_lc.to_polars(dense=False)["locus_id"].to_list() == ["loc_p"]

    # 5) aggregate_by empty paired group (HepG2 has only unpaired S2 -> n_libraries=0, value=None)
    #    plus aggregate_by input validation errors, to_pandas(), and write() invalid extension.
    res_mix = db.query(
        sequences=[("loc_p", KMER_PLUS), ("loc_c", KMER_CTRL)],
        where={"cell_type": ["U2OS", "HepG2"]},
        include_input=True,
    )
    agg_paired = res_mix.aggregate_by(["cell_type"], metric="net_cpm", agg="mean")
    hepg2_rows = agg_paired.filter(pl.col("cell_type") == "HepG2")
    assert hepg2_rows["n_libraries"].to_list() == [0, 0]
    assert hepg2_rows["net_cpm"].to_list() == [None, None]
    u2os_rows = agg_paired.filter(pl.col("cell_type") == "U2OS")
    assert u2os_rows["n_libraries"].to_list() == [1, 1]
    assert u2os_rows["net_cpm"].null_count() == 0

    with pytest.raises(ValueError, match="non-empty"):
        res_mix.aggregate_by([])
    with pytest.raises(ValueError, match="Unknown obs"):
        res_mix.aggregate_by(["not_a_col"])
    with pytest.raises(ValueError, match="Unsupported agg"):
        res_mix.aggregate_by(["cell_type"], agg="std")
    with pytest.raises(ValueError, match="Unsupported metric"):
        res_mix.aggregate_by(["cell_type"], metric="bogus_metric")

    res_no_inp = db.query(sequences=[("loc_p", KMER_PLUS)], include_input=False)
    with pytest.raises(ValueError, match="requires paired input"):
        res_no_inp.aggregate_by(["cell_type"], metric="log2fc_over_input")

    # to_pandas() matches to_polars() for both sparse and dense modes.
    pd_sparse = res_mix.to_pandas(dense=False)
    pd_dense = res_mix.to_pandas(dense=True)
    assert isinstance(pd_sparse, pd.DataFrame)
    assert len(pd_sparse) == res_mix.to_polars(dense=False).height
    assert len(pd_dense) == res_mix.to_polars(dense=True).height
    assert list(pd_sparse.columns) == res_mix.to_polars(dense=False).columns

    # QueryResult.write() invalid extension raises ValueError.
    with pytest.raises(ValueError, match="Unsupported output file extension"):
        res_mix.write(tmp_path / "bad.json")

    # 6) Empty pattern (nnz == 0 in BOTH signal and paired input) paired to_polars(dense=False)
    #    returns well-typed 0-row DataFrame with full paired schema.
    seq_nohit = "ACTGACTGACTGACTGACTGACTG"
    res_empty_paired = db.query(
        sequences=[("loc_none", seq_nohit)],
        where={"cell_type": "U2OS"},
        include_input=True,
    )
    assert res_empty_paired.has_paired_input is True
    assert res_empty_paired.total_counts.nnz == 0
    assert res_empty_paired.input_counts is not None and res_empty_paired.input_counts.nnz == 0
    df_ep_sparse = res_empty_paired.to_polars(dense=False)
    assert df_ep_sparse.height == 0
    assert "input_total_count" in df_ep_sparse.columns
    assert "log2fc_over_input" in df_ep_sparse.columns
    df_ep_dense = res_empty_paired.to_polars(dense=True)
    assert df_ep_dense.height == 1
    assert df_ep_dense["total_count"].to_list() == [0]
    assert df_ep_dense["input_total_count"].to_list() == [0]
    assert df_ep_dense["log2fc_over_input"].to_list() == pytest.approx([0.0])
