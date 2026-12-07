from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from conftest import (
    ADAPTER,
    KMER_A,
    KMER_B,
    KMER_C as KMER_TANDEM,
    KMER_D,
    revcomp as _revcomp,
)
from nasca.query import NascaDB


def test_profile_1bp_stranded_tss_with_paired_input_and_multiplicity(
    tmp_path: Path, fastq_writer, fasta_writer
) -> None:
    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    # Contig layout:
    # - pos=100 (1-bp TSS): + has KMER_A, - has revcomp(KMER_B) -> signal has +:4, -:2; input has +:1, -:5
    # - pos=105 (input-only hit at pos=5 relative to [100, 110)): input has +:3, signal has 0!
    # - Tandem locus: KMER_TANDEM repeated twice on + at pos=0 and pos=20 -> locus_multiplicity_plus == 2.
    contig = list("A" * 200)
    minus_win = _revcomp(KMER_B)
    assert minus_win[-1] == KMER_A[0]
    contig[81:101] = list(minus_win)
    contig[100:120] = list(KMER_A)
    kmer_pos5 = "CGATCGATCGATCGATCGAT"
    contig[125:145] = list(kmer_pos5)
    contig_seq = "".join(contig)

    fasta_path = fasta_writer("g.fa", [("chr1", contig_seq)])

    fq_ctrl = fastq_writer(
        "ctrl.fastq.gz",
        [("@ca", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))]
        + [("@cb" + str(i), KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(5)]
        + [("@c5" + str(i), kmer_pos5 + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(3)],
    )
    fq_sig = fastq_writer(
        "sig.fastq.gz",
        [("@sa" + str(i), KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(4)]
        + [("@sb" + str(i), KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))) for i in range(2)]
        + [("@st", KMER_TANDEM + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )

    db.index_library(
        [fq_ctrl],
        external_id="CTRL1",
        assay_type="csRNA-seq_input",
        flavor="csrna_input_se",
    )
    db.index_library(
        [fq_sig],
        external_id="SIG1",
        assay_type="csRNA-seq",
        flavor="csrna_se",
        paired_control_id="CTRL1",
    )

    bed_1bp = tmp_path / "tss_1bp.bed"
    bed_1bp.write_text("chr1\t100\t101\ttss_1bp\t0\t+\n", encoding="ascii")

    prof_1bp = db.profile(bed=bed_1bp, fasta=fasta_path, include_input=True)
    df_1bp = prof_1bp.to_polars()
    assert df_1bp.height == 1
    row = df_1bp.to_dicts()[0]
    assert row["locus_id"] == "tss_1bp"
    assert row["chrom"] == "chr1"
    assert row["genomic_pos"] == 100
    assert row["pos"] == 0
    assert row["external_id"] == "SIG1"
    assert row["plus_count"] == 4
    assert row["minus_count"] == 2
    assert row["input_plus_count"] == 1
    assert row["input_minus_count"] == 5
    assert row["locus_multiplicity_plus"] == 1
    assert row["locus_multiplicity_minus"] == 1
    assert row["is_masked_plus"] is False
    assert row["is_masked_minus"] is False

    # Window BED [100, 130) includes pos=0 (signal + input) and pos=25 (input-only!)
    bed_win = tmp_path / "win.bed"
    bed_win.write_text("chr1\t100\t130\twin\t0\t.\n", encoding="ascii")
    prof_win = db.profile(bed=bed_win, fasta=fasta_path, include_input=True)
    win_by_pos = {r["pos"]: r for r in prof_win.to_polars().to_dicts()}
    assert win_by_pos[0]["chrom"] == "chr1"
    assert win_by_pos[0]["genomic_pos"] == 100
    assert win_by_pos[0]["plus_count"] == 4
    assert win_by_pos[0]["minus_count"] == 2
    assert win_by_pos[0]["input_plus_count"] == 1
    assert win_by_pos[0]["input_minus_count"] == 5
    assert win_by_pos[25]["chrom"] == "chr1"
    assert win_by_pos[25]["genomic_pos"] == 125
    assert win_by_pos[25]["plus_count"] == 0
    assert win_by_pos[25]["minus_count"] == 0
    assert win_by_pos[25]["input_plus_count"] == 3
    assert win_by_pos[25]["input_minus_count"] == 0

    # Tandem repeat multiplicity + pandas + file export
    prof_tandem = db.profile(
        sequences=[("tandem", f"{KMER_TANDEM}CCCCCC{KMER_TANDEM}")],
        include_input=True,
    )
    t_df = prof_tandem.to_pandas()
    assert len(t_df) == 2
    assert t_df["pos"].tolist() == [0, 26]
    assert t_df["locus_multiplicity_plus"].tolist() == [2, 2]

    out_tsv = tmp_path / "profile.tsv"
    out_pq = tmp_path / "profile.parquet"
    out_csv = tmp_path / "profile.csv"
    prof_win.write(out_tsv)
    prof_win.write(out_pq)
    prof_win.write(out_csv)
    assert out_tsv.is_file()
    assert out_csv.is_file()
    assert pl.read_parquet(out_pq).height == prof_win.to_polars().height

    # Mappability masking in profile mode marks repeated k-mers as masked.
    nmap_path = tmp_path / "g.k20.nmap"
    db.build_mappability(fasta_path, nmap_path)
    # Create a genome with a duplicated KMER_A so it becomes masked in profile.
    dup_fa = fasta_writer("dup.fa", [("chr1", contig_seq), ("chr2", KMER_A + "TTTT")])
    dup_nmap = tmp_path / "dup.k20.nmap"
    db.build_mappability(dup_fa, dup_nmap)
    prof_masked = db.profile(bed=bed_1bp, fasta=dup_fa, mappability=dup_nmap, include_input=True)
    m_row = prof_masked.to_polars().to_dicts()[0]
    assert m_row["is_masked_plus"] is True
    assert m_row["is_masked_minus"] is False
    assert m_row["plus_count"] == 0
    assert m_row["minus_count"] == 2
    assert m_row["input_plus_count"] == 0
    assert m_row["input_minus_count"] == 5



def test_profile_multilibrary_merging_empty_schema_stranded_masking_and_write_errors(
    tmp_path: Path, fastq_writer, fasta_writer, bed_writer
) -> None:
    db = NascaDB(tmp_path / "db_multi")
    db.init(k=20)

    low_comp = "ACACACACACACACACACAC"
    soft_kmer = "catgctagtcagtcatgcat"  # 20 bp lowercase, distinct from KMER_A/B/D and high-complexity
    # Contig layout:
    # - pos 20..40: KMER_A on '+' (plus TSS at 20)
    # - pos 40..60: revcomp(KMER_B) on '-' (minus TSS at 59)
    # - pos 60..80: KMER_D on '+' (plus TSS at 60)
    # - pos 80..100: low_comp on '+' (plus TSS at 80)
    # - pos 100..120: soft_kmer (lowercase) on '+' (plus TSS at 100)
    contig = (
        "G" * 20
        + KMER_A
        + _revcomp(KMER_B)
        + KMER_D
        + low_comp
        + soft_kmer
        + "T" * 20
    )
    fasta_path = fasta_writer("g.fa", [("chr1", contig)])

    # CTRL_SHARED paired with BOTH SIG_P1 and SIG_P2; SIG_UNPAIRED has no paired control.
    # - CTRL_SHARED hits KMER_B (pos 59 '-') and KMER_D (pos 60 '+')
    # - SIG_P1 hits KMER_A (pos 20 '+') x2, KMER_B (pos 59 '-') x1, low_comp (pos 80 '+') x1, soft_kmer (pos 100 '+') x1
    # - SIG_P2 hits KMER_A (pos 20 '+') x1 (does NOT hit KMER_D, so pos 60 is input-only for SIG_P2!)
    # - SIG_UNPAIRED hits KMER_A (pos 20 '+') x3 and KMER_D (pos 60 '+') x1 -> input_*_count MUST be None!
    fq_ctrl = fastq_writer(
        "ctrl.fq.gz",
        [
            ("@cb1", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@cb2", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@cd1", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_p1 = fastq_writer(
        "p1.fq.gz",
        [
            ("@p1a1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@p1a2", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@p1b", KMER_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@p1lc", low_comp + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@p1sm", soft_kmer.upper() + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    fq_p2 = fastq_writer(
        "p2.fq.gz",
        [("@p2a", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER)))],
    )
    fq_unp = fastq_writer(
        "unp.fq.gz",
        [
            ("@ua1", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@ua2", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@ua3", KMER_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@ud", KMER_D + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )

    db.index_library([fq_ctrl], external_id="CTRL_SHARED", assay_type="csRNA-seq_input", flavor="csrna_input_se")
    db.index_library([fq_p1], external_id="SIG_P1", paired_control_id="CTRL_SHARED")
    db.index_library([fq_p2], external_id="SIG_P2", paired_control_id="CTRL_SHARED")
    db.index_library([fq_unp], external_id="SIG_UNPAIRED")

    # 1) Multi-library active_obs merging (mixed paired + unpaired + shared paired control).
    bed_win = bed_writer("win.bed", [("chr1", 20, 70, "win_all", 0, ".")])
    prof_all = db.profile(bed=bed_win, fasta=fasta_path, include_input=True)
    df_all = prof_all.to_polars()
    by_pos_ext = {
        (r["pos"], r["external_id"]): (
            r["chrom"],
            r["genomic_pos"],
            r["plus_count"],
            r["minus_count"],
            r["input_plus_count"],
            r["input_minus_count"],
        )
        for r in df_all.to_dicts()
    }
    # pos=0 (genomic 20): signal-only for all 3 obs; paired get 0 input, unpaired gets None input!
    assert by_pos_ext[(0, "SIG_P1")] == ("chr1", 20, 2, 0, 0, 0)
    assert by_pos_ext[(0, "SIG_P2")] == ("chr1", 20, 1, 0, 0, 0)
    assert by_pos_ext[(0, "SIG_UNPAIRED")] == ("chr1", 20, 3, 0, None, None)
    # pos=39 (genomic 59): minus-strand hit in SIG_P1 (1) and CTRL_SHARED (2); SIG_P2 gets input-only row (0, 2)!
    assert by_pos_ext[(39, "SIG_P1")] == ("chr1", 59, 0, 1, 0, 2)
    assert by_pos_ext[(39, "SIG_P2")] == ("chr1", 59, 0, 0, 0, 2)
    assert (39, "SIG_UNPAIRED") not in by_pos_ext
    # pos=40 (genomic 60): input-only for SIG_P1 & SIG_P2, signal-only for SIG_UNPAIRED!
    assert by_pos_ext[(40, "SIG_P1")] == ("chr1", 60, 0, 0, 1, 0)
    assert by_pos_ext[(40, "SIG_P2")] == ("chr1", 60, 0, 0, 1, 0)
    assert by_pos_ext[(40, "SIG_UNPAIRED")] == ("chr1", 60, 1, 0, None, None)

    # 2) Empty ProfileResult schema with bed= + include_input=True (0 hits and 0 matching libraries).
    bed_nohit = bed_writer("nohit.bed", [("chr1", 0, 10, "empty_win", 0, "+")])
    empty_hits = db.profile(bed=bed_nohit, fasta=fasta_path, include_input=True).to_polars()
    assert empty_hits.height == 0
    assert empty_hits.schema == {
        "locus_id": pl.String,
        "chrom": pl.String,
        "genomic_pos": pl.Int64,
        "pos": pl.UInt32,
        "library_id": pl.Int64,
        "external_id": pl.String,
        "plus_count": pl.UInt32,
        "minus_count": pl.UInt32,
        "locus_multiplicity_plus": pl.UInt16,
        "locus_multiplicity_minus": pl.UInt16,
        "is_masked_plus": pl.Boolean,
        "is_masked_minus": pl.Boolean,
        "input_plus_count": pl.UInt32,
        "input_minus_count": pl.UInt32,
    }

    # 3) stranded=True restricts '+' to plus hits and '-' to minus hits while '.' keeps both.
    bed_str = bed_writer(
        "str.bed",
        [
            ("chr1", 20, 60, "plus_only", 0, "+"),
            ("chr1", 20, 60, "minus_only", 0, "-"),
            ("chr1", 20, 60, "both_dot", 0, "."),
        ],
    )
    df_str = db.profile(
        bed=bed_str,
        fasta=fasta_path,
        where={"external_id": "SIG_P1"},
        include_input=False,
        stranded=True,
    ).to_polars()
    by_loc_pos = {
        (r["locus_id"], r["pos"]): (r["plus_count"], r["minus_count"])
        for r in df_str.to_dicts()
    }
    assert by_loc_pos == {
        ("plus_only", 0): (2, 0),
        ("minus_only", 39): (0, 1),
        ("both_dot", 0): (2, 0),
        ("both_dot", 39): (0, 1),
    }

    # 4) Query-time masking in profile(): mask_low_complexity, mask_softmasked, max_runs_fraction, min_run_count.
    bed_mask = bed_writer("mask.bed", [("chr1", 20, 120, "all_mask", 0, "+")])
    df_unmasked = db.profile(
        bed=bed_mask,
        fasta=fasta_path,
        where={"external_id": "SIG_P1"},
        include_input=False,
        stranded=True,
    ).to_polars()
    assert sorted(df_unmasked["genomic_pos"].to_list()) == [20, 80, 100]

    df_masked = db.profile(
        bed=bed_mask,
        fasta=fasta_path,
        where={"external_id": "SIG_P1"},
        include_input=False,
        stranded=True,
        mask_low_complexity=True,
        mask_softmasked=True,
    ).to_polars()
    assert df_masked["genomic_pos"].to_list() == [20]

    # max_runs_fraction=0.5 across all 3 signals masks KMER_A (3/3=1.0 > 0.5) but keeps KMER_D (1/3 <= 0.5).
    # With include_input=False and no where filter, both CTRL_SHARED (is_signal=False) and SIG_UNPAIRED hit pos 60.
    df_mrf = db.profile(
        bed=bed_mask,
        fasta=fasta_path,
        include_input=False,
        stranded=True,
        max_runs_fraction=0.5,
        mask_low_complexity=True,
        mask_softmasked=True,
    ).to_polars().sort("external_id")
    assert df_mrf["genomic_pos"].to_list() == [60, 60]
    assert df_mrf["external_id"].to_list() == ["CTRL_SHARED", "SIG_UNPAIRED"]

    # min_run_count=2 filters out SIG_P2 (count=1) at genomic_pos=20, keeping SIG_P1 (2) and SIG_UNPAIRED (3).
    df_mc2 = db.profile(
        bed=bed_mask,
        fasta=fasta_path,
        include_input=False,
        stranded=True,
        min_run_count=2,
    ).to_polars().sort("external_id")
    assert df_mc2["external_id"].to_list() == ["SIG_P1", "SIG_UNPAIRED"]
    assert df_mc2["plus_count"].to_list() == [2, 3]

    # 5) ProfileResult.write() extension errors.
    for bad_name in ("prof.h5ad", "prof.json"):
        with pytest.raises(ValueError, match="Unsupported profile output extension"):
            prof_all.write(tmp_path / bad_name)


def test_profile_procap_umi_dedup_signal_and_paired_tap_minus_input(
    tmp_path: Path, fastq_writer, fasta_writer, bed_writer
) -> None:
    from nasca.catalog import Catalog

    ra3 = "TGGAATTCTCGGGTGCCAAGG"
    db_path = tmp_path / "db_procap_prof"
    db = NascaDB(db_path)
    db.init(k=20)

    # Contig layout:
    # - genomic pos 100: '+' has KMER_A, '-' has revcomp(KMER_B) (overlap at index 100: revcomp(KMER_B)[-1] == KMER_A[0])
    # - genomic pos 125: '+' has KMER_D (control-only input hit)
    contig = list("A" * 200)
    minus_win = _revcomp(KMER_B)
    assert minus_win[-1] == KMER_A[0]
    contig[81:101] = list(minus_win)
    contig[100:120] = list(KMER_A)
    contig[125:145] = list(KMER_D)
    fasta_path = fasta_writer("procap.fa", [("chr1", "".join(contig))])

    def _pair_records(specs: list[tuple[str, str, str, str]]):
        r2_recs = [
            (f"@{rid} 2:N:0:1", f"{u5}{kmer}GGGGGG{ra3}", "I" * (6 + 20 + 6 + len(ra3)))
            for rid, u5, _u3, kmer in specs
        ]
        r1_recs = [
            (f"@{rid} 1:N:0:1", f"{u3}{'A' * 25}", "I" * 31)
            for rid, _u5, u3, _kmer in specs
        ]
        return r2_recs, r1_recs

    # Signal (procap_pe_r2, dual 6+6 UMI, directional):
    # - KMER_A (+ @100): 3x (AAAAAA,CCCCCC) + 1x Hamming-1 child (AAAAAC,CCCCCC) -> 1; + 1x (TTTTTT,GGGGGG) -> 2 dedup (5 raw)
    # - KMER_B (- @100): 2x (GGGGGG,AAAAAA) -> 1; + 1x (CCCCCC,TTTTTT) -> 1; + 1x (ACACAC,GTGTGT) -> 3 dedup (4 raw)
    sig_r2_recs, sig_r1_recs = _pair_records(
        [
            ("sa1", "AAAAAA", "CCCCCC", KMER_A),
            ("sa2", "AAAAAA", "CCCCCC", KMER_A),
            ("sa3", "AAAAAA", "CCCCCC", KMER_A),
            ("sa4", "AAAAAC", "CCCCCC", KMER_A),
            ("sa5", "TTTTTT", "GGGGGG", KMER_A),
            ("sb1", "GGGGGG", "AAAAAA", KMER_B),
            ("sb2", "GGGGGG", "AAAAAA", KMER_B),
            ("sb3", "CCCCCC", "TTTTTT", KMER_B),
            ("sb4", "ACACAC", "GTGTGT", KMER_B),
        ]
    )
    # Control (procap_tap_minus_pe_r2, dual 6+6 UMI, directional):
    # - KMER_A (+ @100): 2x (AAAAAA,CCCCCC) + 1x Hamming-1 3' child (AAAAAA,CCCCCT) -> 1 dedup (3 raw)
    # - KMER_B (- @100): 2x (TTTTTT,GGGGGG) -> 1; + 2x (CCCCCC,AAAAAA) -> 2 dedup (4 raw)
    # - KMER_D (+ @125, input-only): 3x (ACACAC,TGTGTG) -> 1 dedup (3 raw)
    ctrl_r2_recs, ctrl_r1_recs = _pair_records(
        [
            ("ca1", "AAAAAA", "CCCCCC", KMER_A),
            ("ca2", "AAAAAA", "CCCCCC", KMER_A),
            ("ca3", "AAAAAA", "CCCCCT", KMER_A),
            ("cb1", "TTTTTT", "GGGGGG", KMER_B),
            ("cb2", "TTTTTT", "GGGGGG", KMER_B),
            ("cb3", "CCCCCC", "AAAAAA", KMER_B),
            ("cb4", "CCCCCC", "AAAAAA", KMER_B),
            ("cd1", "ACACAC", "TGTGTG", KMER_D),
            ("cd2", "ACACAC", "TGTGTG", KMER_D),
            ("cd3", "ACACAC", "TGTGTG", KMER_D),
        ]
    )

    sig_r2 = fastq_writer("pc_sig_R2.fastq.gz", sig_r2_recs)
    sig_r1 = fastq_writer("pc_sig_R1.fastq.gz", sig_r1_recs)
    ctrl_r2 = fastq_writer("pc_ctrl_R2.fastq.gz", ctrl_r2_recs)
    ctrl_r1 = fastq_writer("pc_ctrl_R1.fastq.gz", ctrl_r1_recs)

    db.index_library(
        [ctrl_r2],
        external_id="PC_CTRL",
        assay_type="PRO-cap_TAP-minus",
        flavor="procap_tap_minus_pe_r2",
        mate_fastq_paths=[ctrl_r1],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )
    db.index_library(
        [sig_r2],
        external_id="PC_SIG",
        assay_type="PRO-cap",
        flavor="procap_pe_r2",
        paired_control_id="PC_CTRL",
        mate_fastq_paths=[sig_r1],
        umi_len=6,
        umi_3p_len=6,
        umi_dedup="directional",
    )

    with Catalog(db_path, read_only=True) as cat:
        sig_meta = cat.query_libraries({"external_id": "PC_SIG"})[0]
        ctrl_meta = cat.query_libraries({"external_id": "PC_CTRL"})[0]
        assert sig_meta["kept_reads"] == 9
        assert sig_meta["effective_reads"] == 5
        assert ctrl_meta["kept_reads"] == 10
        assert ctrl_meta["effective_reads"] == 4

    bed_win = bed_writer("procap_win.bed", [("chr1", 100, 130, "pc_win", 0, ".")])
    prof = db.profile(bed=bed_win, fasta=fasta_path, include_input=True)
    by_pos = {r["pos"]: r for r in prof.to_polars().to_dicts()}
    assert set(by_pos.keys()) == {0, 25}

    # pos=0 (genomic 100): deduplicated signal (+:2, -:3) and control (+:1, -:2), NOT raw (5/4 and 3/4).
    assert by_pos[0]["external_id"] == "PC_SIG"
    assert by_pos[0]["chrom"] == "chr1"
    assert by_pos[0]["genomic_pos"] == 100
    assert by_pos[0]["plus_count"] == 2
    assert by_pos[0]["minus_count"] == 3
    assert by_pos[0]["input_plus_count"] == 1
    assert by_pos[0]["input_minus_count"] == 2

    # pos=25 (genomic 125): input-only deduplicated hit (1, NOT raw 3).
    assert by_pos[25]["external_id"] == "PC_SIG"
    assert by_pos[25]["genomic_pos"] == 125
    assert by_pos[25]["plus_count"] == 0
    assert by_pos[25]["minus_count"] == 0
    assert by_pos[25]["input_plus_count"] == 1
    assert by_pos[25]["input_minus_count"] == 0

    # include_input=False emits separate signal and control rows with exact deduplicated counts.
    prof_sep = db.profile(bed=bed_win, fasta=fasta_path, include_input=False).to_polars()
    sep_by_key = {
        (r["external_id"], r["pos"]): (r["plus_count"], r["minus_count"])
        for r in prof_sep.to_dicts()
    }
    assert sep_by_key == {
        ("PC_SIG", 0): (2, 3),
        ("PC_CTRL", 0): (1, 2),
        ("PC_CTRL", 25): (1, 0),
    }
