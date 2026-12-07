from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from conftest import (
    ADAPTER,
    KMER_A as KMER_UNIQ_A,
    KMER_B as KMER_UNIQ_B,
    KMER_C as KMER_REPEAT,
    KMER_SOFT,
    revcomp,
    write_bed as _write_bed,
    write_fai as _write_fai,
)
from nasca.query import NascaDB


def test_build_mappability_masks_repeats_and_validates_contigs(
    tmp_path: Path, fastq_writer, fasta_writer
) -> None:
    db_path = tmp_path / "db"
    db = NascaDB(db_path)
    db.init(k=20)

    # Genome has KMER_UNIQ_A once on chr1, and KMER_REPEAT twice (once on chr1, once on chr2).
    chr1_seq = f"{'A' * 30}{KMER_UNIQ_A}{'C' * 20}{KMER_REPEAT}{'G' * 20}"
    chr2_seq = f"{'T' * 20}{KMER_REPEAT}{'A' * 20}"
    fasta_path = fasta_writer("genome.fa", [("chr1", chr1_seq), ("chr2", chr2_seq)])

    fq_sig = fastq_writer(
        "sig.fastq.gz",
        [
            ("@r1", KMER_UNIQ_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r2", KMER_UNIQ_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r3", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r4", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r5", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r6", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r7", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    db.index_library([fq_sig], external_id="SIG1", assay_type="csRNA-seq", metadata={"cell_type": "U2OS"})

    bed_path = _write_bed(
        tmp_path / "peaks.bed",
        [
            ("chr1", 30, 31, "uniq_peak", 0, "+"),
            ("chr1", 70, 71, "repeat_peak", 0, "+"),
        ],
    )

    unmasked = db.query(bed=bed_path, fasta=fasta_path, stranded=True)
    unmasked_df = unmasked.to_polars(dense=True).sort("locus_id")
    counts_unmasked = dict(zip(unmasked_df["locus_id"].to_list(), unmasked_df["total_count"].to_list()))
    assert counts_unmasked == {"repeat_peak": 5, "uniq_peak": 2}
    assert unmasked.var["n_kmers_masked"].to_list() == [0, 0]

    nmap_path = tmp_path / "genome.k20.nmap"
    hdr = db.build_mappability(fasta_path, nmap_path)
    assert hdr["k"] == 20
    assert nmap_path.is_file()

    masked = db.query(bed=bed_path, fasta=fasta_path, mappability=nmap_path, stranded=True)
    masked_df = masked.to_polars(dense=True).sort("locus_id")
    counts_masked = dict(zip(masked_df["locus_id"].to_list(), masked_df["total_count"].to_list()))
    assert counts_masked == {"repeat_peak": 0, "uniq_peak": 2}

    var_by_id = {r["locus_id"]: r for r in masked.var.to_dicts()}
    assert var_by_id["uniq_peak"]["n_kmers_masked"] == 0
    assert var_by_id["uniq_peak"]["n_kmers_hit_any"] == 1
    assert var_by_id["repeat_peak"]["n_kmers_masked"] == 1
    assert var_by_id["repeat_peak"]["n_kmers_hit_any"] == 0

    # Sparse output omits the zero-count repeat peak completely once masked.
    sparse_df = masked.to_polars(dense=False)
    assert sparse_df["locus_id"].to_list() == ["uniq_peak"]

    # Mismatched FASTA fails fast with ValueError.
    bad_fasta = fasta_writer("bad_genome.fa", [("chr1", chr1_seq + "AAAA"), ("chr2", chr2_seq)])
    with pytest.raises(ValueError):
        db.query(bed=bed_path, fasta=bad_fasta, mappability=nmap_path)


def test_bed_fai_random_access_gzip_fasta_and_softmasking(
    tmp_path: Path, fastq_writer
) -> None:
    db_path = tmp_path / "db"
    db = NascaDB(db_path)
    db.init(k=20)

    chr1_seq = f"{'A' * 25}{KMER_UNIQ_B}{'T' * 15}{KMER_SOFT}{'G' * 25}"
    # Wrapped 40-bp lines for plain FASTA without .fai, plus an explicit .fai plain FASTA, plus .fa.gz.
    plain_fa = tmp_path / "wrapped.fa"
    wrapped_lines = [chr1_seq[i : i + 40] for i in range(0, len(chr1_seq), 40)]
    plain_fa.write_text(">chr1\n" + "\n".join(wrapped_lines) + "\n", encoding="ascii")

    fai_fa = tmp_path / "indexed.fa"
    fai_fa.write_text(f">chr1\n{chr1_seq}\n", encoding="ascii")
    _write_fai(fai_fa, [("chr1", chr1_seq)])

    gz_fa = tmp_path / "genome.fa.gz"
    with gzip.open(gz_fa, "wt", encoding="ascii") as fh:
        fh.write(f">chr1\n{chr1_seq}\n")

    fq = fastq_writer(
        "s.fastq.gz",
        [
            ("@r1", KMER_UNIQ_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r2", KMER_SOFT.upper() + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    db.index_library([fq], external_id="SIG1")

    soft_start = 25 + 20 + 15
    bed_path = _write_bed(
        tmp_path / "loci.bed",
        [
            ("chr1", 25, 26, "upper_tss", 0, "+"),
            ("chr1", soft_start, soft_start + 1, "soft_tss", 0, "+"),
        ],
    )

    for fa in (plain_fa, fai_fa, gz_fa):
        res_unmasked = db.query(bed=bed_path, fasta=fa, stranded=True, mask_softmasked=False)
        unmasked_map = dict(
            zip(res_unmasked.to_polars()["locus_id"].to_list(), res_unmasked.to_polars()["total_count"].to_list())
        )
        assert unmasked_map == {"upper_tss": 1, "soft_tss": 1}

        res_soft = db.query(bed=bed_path, fasta=fa, stranded=True, mask_softmasked=True)
        soft_df = res_soft.to_polars(dense=True).sort("locus_id")
        soft_map = dict(zip(soft_df["locus_id"].to_list(), soft_df["total_count"].to_list()))
        assert soft_map == {"soft_tss": 0, "upper_tss": 1}

    # Irregular line widths in plain FASTA without .fai + empty BED mismatched .nmap guard.
    irreg_fa = tmp_path / "irreg.fa"
    irreg_fa.write_text(
        f">chr1\n{chr1_seq[:17]}\n{chr1_seq[17:45]}  \n{chr1_seq[45:61]}\n{chr1_seq[61:]}\n",
        encoding="ascii",
    )
    res_irreg = db.query(bed=bed_path, fasta=irreg_fa, stranded=True, mask_softmasked=True)
    irreg_df = res_irreg.to_polars(dense=True).sort("locus_id")
    assert dict(zip(irreg_df["locus_id"].to_list(), irreg_df["total_count"].to_list())) == {
        "soft_tss": 0,
        "upper_tss": 1,
    }

    # Empty BED still validates FASTA against .nmap.
    empty_bed = tmp_path / "empty.bed"
    empty_bed.write_text("# comment only\n", encoding="ascii")
    good_nmap = tmp_path / "good.nmap"
    db.build_mappability(plain_fa, good_nmap)
    empty_res = db.query(bed=empty_bed, fasta=plain_fa, mappability=good_nmap)
    assert empty_res.shape == (1, 0)

    wrong_fa = tmp_path / "wrong.fa"
    wrong_fa.write_text(">chr_other\n" + chr1_seq + "\n", encoding="ascii")
    with pytest.raises(ValueError):
        db.query(bed=empty_bed, fasta=wrong_fa, mappability=good_nmap)


def test_in_memory_fasta_index_preserves_uniform_wrapped_lf_and_crlf_without_fai(
    tmp_path: Path, fastq_writer
) -> None:
    from nasca.fasta import _load_fai_index, _slice_fasta_entry, prepare_loci_from_bed

    # 95 bp = 40 + 40 + 15 (two full wrapped lines + shorter final line), across two contigs.
    seq1 = f"{'A' * 30}{KMER_UNIQ_A}{'C' * 30}{KMER_UNIQ_B[:15]}"  # 95 bp; KMER_UNIQ_A spans 30..50!
    seq2 = f"{'G' * 40}{'T' * 40}{KMER_UNIQ_B}"  # 100 bp = 40 + 40 + 20 (ends on KMER_UNIQ_B!)
    assert len(seq1) == 95
    assert len(seq2) == 100

    def _wrap(seq: str, width: int, nl: bytes, trailing_nl: bool = True) -> bytes:
        chunks = [seq[i : i + width].encode("ascii") for i in range(0, len(seq), width)]
        joined = nl.join(chunks)
        return joined + nl if trailing_nl else joined

    lf_bytes = b">chr1\n" + _wrap(seq1, 40, b"\n") + b">chr2\n" + _wrap(seq2, 40, b"\n")
    lf_fa = tmp_path / "wrapped_lf.fa"
    lf_fa.write_bytes(lf_bytes)

    lf_fai_fa = tmp_path / "wrapped_lf_indexed.fa"
    lf_fai_fa.write_bytes(lf_bytes)
    lf_fai_path = _write_fai(lf_fai_fa, [("chr1", seq1), ("chr2", seq2)], line_bases=40, newline="\n")
    lf_entries = _load_fai_index(lf_fai_path)
    assert [(e.name, e.length, e.line_bases, e.line_width) for e in lf_entries] == [
        ("chr1", 95, 40, 41),
        ("chr2", 100, 40, 41),
    ]
    with lf_fai_fa.open("rb") as fh:
        assert _slice_fasta_entry(fh, lf_entries[0], 0, 95) == seq1
        assert _slice_fasta_entry(fh, lf_entries[0], 30, 50) == KMER_UNIQ_A
        assert _slice_fasta_entry(fh, lf_entries[0], 75, 95) == seq1[75:95]
        assert _slice_fasta_entry(fh, lf_entries[1], 70, 100) == seq2[70:100]

    # CRLF wrapped FASTA (including final short line without trailing newline at EOF).
    crlf_bytes = (
        b">chr1\r\n"
        + _wrap(seq1, 40, b"\r\n", trailing_nl=True)
        + b">chr2\r\n"
        + _wrap(seq2, 40, b"\r\n", trailing_nl=False)
    )
    crlf_fa = tmp_path / "wrapped_crlf.fa"
    crlf_fa.write_bytes(crlf_bytes)

    crlf_fai_fa = tmp_path / "wrapped_crlf_indexed.fa"
    crlf_fai_fa.write_bytes(crlf_bytes)
    crlf_fai_path = _write_fai(
        crlf_fai_fa, [("chr1", seq1), ("chr2", seq2)], line_bases=40, newline="\r\n"
    )
    crlf_entries = _load_fai_index(crlf_fai_path)
    assert [(e.name, e.length, e.line_bases, e.line_width) for e in crlf_entries] == [
        ("chr1", 95, 40, 42),
        ("chr2", 100, 40, 42),
    ]
    with crlf_fai_fa.open("rb") as fh:
        assert _slice_fasta_entry(fh, crlf_entries[0], 30, 50) == KMER_UNIQ_A
        assert _slice_fasta_entry(fh, crlf_entries[0], 75, 95) == seq1[75:95]
        assert _slice_fasta_entry(fh, crlf_entries[1], 35, 100) == seq2[35:100]

    # Mid-contig short line & mixed newline widths without .fai stream cleanly via Rust.
    mid_short_fa = tmp_path / "mid_short.fa"
    mid_short_fa.write_bytes(
        b">chr1\n" + seq1[:40].encode("ascii") + b"\n" + seq1[40:55].encode("ascii") + b"\n" + seq1[55:].encode("ascii") + b"\n"
    )
    mixed_nl_fa = tmp_path / "mixed_nl.fa"
    mixed_nl_fa.write_bytes(
        b">chr1\n" + seq1[:40].encode("ascii") + b"\n" + seq1[40:80].encode("ascii") + b"\r\n" + seq1[80:].encode("ascii") + b"\n"
    )

    # End-to-end BED query on wrapped LF/CRLF (with & without .fai), mid-short, and mixed-newline FASTAs.
    db = NascaDB(tmp_path / "db_wrapped")
    db.init(k=20)
    fq = fastq_writer(
        "wrapped.fq.gz",
        [
            ("@r1", KMER_UNIQ_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r2", KMER_UNIQ_B + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    db.index_library([fq], external_id="SIG_W")
    bed_path = _write_bed(
        tmp_path / "wrapped.bed",
        [
            ("chr1", 30, 31, "wrap_span", 0, "+"),
            ("chr2", 80, 81, "final_line", 0, "+"),
        ],
    )
    for fa in (lf_fa, crlf_fa, lf_fai_fa, crlf_fai_fa):
        res = db.query(bed=bed_path, fasta=fa, stranded=True)
        df = res.to_polars(dense=True).sort("locus_id")
        assert dict(zip(df["locus_id"].to_list(), df["total_count"].to_list())) == {
            "final_line": 1,
            "wrap_span": 1,
        }

    chr1_bed = _write_bed(tmp_path / "chr1_only.bed", [("chr1", 30, 31, "wrap_span", 0, "+")])
    for fa in (mid_short_fa, mixed_nl_fa):
        prep, meta = prepare_loci_from_bed(chr1_bed, fa, k=20, stranded=True)
        assert len(prep) == 1
        assert meta[0]["locus_id"] == "wrap_span"
        res = db.query(bed=chr1_bed, fasta=fa, stranded=True)
        df = res.to_polars(dense=True)
        assert dict(zip(df["locus_id"].to_list(), df["total_count"].to_list())) == {"wrap_span": 1}


def test_raw_fasta_query_plain_and_gzip_and_softmask_non_ascii(
    tmp_path: Path, fastq_writer, fasta_writer
) -> None:
    from nasca.fasta import (
        prepare_loci_from_fasta,
        prepare_loci_from_sequences,
    )

    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    fq = fastq_writer(
        "s.fq.gz",
        [
            ("@r1", KMER_UNIQ_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r2", KMER_SOFT.upper() + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    db.index_library([fq], external_id="SIG1")

    contigs = [
        ("loc_upper", f"AAAA{KMER_UNIQ_A}TTTT"),
        ("loc_soft", f"AAAA{KMER_SOFT}TTTT"),
    ]
    fa_plain = fasta_writer("queries.fa", contigs, gzipped=False)
    fa_gz = fasta_writer("queries.fa.gz", contigs, gzipped=True)

    # prepare_loci_from_fasta plain & .fa.gz parity
    prep_p, meta_p = prepare_loci_from_fasta(fa_plain, k=20, mask_softmasked=True)
    prep_g, meta_g = prepare_loci_from_fasta(fa_gz, k=20, mask_softmasked=True)
    assert len(prep_p) == len(prep_g) == 2
    assert meta_p == meta_g
    assert [m["locus_id"] for m in meta_p] == ["loc_upper", "loc_soft"]

    # db.query(fasta=...) plain and .fa.gz with mask_softmasked=False and True
    for fa in (fa_plain, fa_gz):
        res_unm = db.query(fasta=fa, mask_softmasked=False)
        df_unm = res_unm.to_polars(dense=True).sort("locus_id")
        assert dict(zip(df_unm["locus_id"].to_list(), df_unm["total_count"].to_list())) == {
            "loc_soft": 1,
            "loc_upper": 1,
        }

        res_sm = db.query(fasta=fa, mask_softmasked=True)
        df_sm = res_sm.to_polars(dense=True).sort("locus_id")
        assert dict(zip(df_sm["locus_id"].to_list(), df_sm["total_count"].to_list())) == {
            "loc_soft": 0,
            "loc_upper": 1,
        }

    # prepare_loci_from_sequences(..., mask_softmasked=True) & non-ASCII regression (no UnicodeEncodeError).
    non_ascii_seq = f"{KMER_UNIQ_A}\u00e9{KMER_SOFT}"
    prep_sm, lm_sm = prepare_loci_from_sequences([("non_ascii", non_ascii_seq)], k=20, mask_softmasked=True)
    assert lm_sm == [{"locus_id": "non_ascii", "seq_len": len(non_ascii_seq)}]
    assert len(prep_sm) == 1

    # End-to-end db.query & db.profile with non-ASCII under mask_softmasked=False and True:
    # first position (uppercase KMER_UNIQ_A) stays unmasked; trailing lowercase KMER_SOFT at pos 21 is masked.
    q_na_off = db.query(sequences=[("na", non_ascii_seq)], mask_softmasked=False)
    q_na_on = db.query(sequences=[("na", non_ascii_seq)], mask_softmasked=True)
    assert q_na_off.to_polars()["total_count"].to_list() == [2]
    assert q_na_on.to_polars()["total_count"].to_list() == [1]
    assert q_na_off.var["n_kmers_masked"].to_list() == [0]
    assert q_na_on.var["n_kmers_masked"].to_list()[0] > 0

    prof_na_off = db.profile(sequences=[("na", non_ascii_seq)], mask_softmasked=False).to_polars().sort("pos")
    prof_na_on = db.profile(sequences=[("na", non_ascii_seq)], mask_softmasked=True).to_polars().sort("pos")
    assert prof_na_off["pos"].to_list() == [0, 21]
    assert prof_na_off["plus_count"].to_list() == [1, 1]
    assert prof_na_on["pos"].to_list() == [0]
    assert prof_na_on["plus_count"].to_list() == [1]
    assert prof_na_on["is_masked_plus"].to_list() == [False]


def test_stranded_minus_dot_nmap_and_combined_softmasking_across_formats(
    tmp_path: Path, fastq_writer, bed_writer
) -> None:
    from nasca.fasta import prepare_loci_from_bed

    db = NascaDB(tmp_path / "db")
    db.init(k=20)

    # Build a genome with non-repetitive 20-bp spacers so only rc_repeat is duplicated:
    # - pos 20..40: revcomp(KMER_UNIQ_A) -> unique on '+' and '-' (minus TSS at pos 39)
    # - pos 60..80: revcomp(KMER_REPEAT) -> repeated on chr2 -> masked on '-' by .nmap (minus TSS at pos 79)
    # - pos 100..120: revcomp(KMER_SOFT) (lowercase) -> unique in .nmap, masked on '-' by softmasking (minus TSS at pos 119)
    # - pos 140..160: KMER_UNIQ_B on '+' (plus TSS at pos 140)
    rc_uniq_a = revcomp(KMER_UNIQ_A)
    rc_repeat = revcomp(KMER_REPEAT)
    rc_soft = revcomp(KMER_SOFT)
    sp0 = "CATGCTAGTCAGTCATGCAT"
    sp1 = "GTACGTCAATGCTAGCGTAC"
    sp2 = "TGACTGACGTAACGTAGTCG"
    sp3 = "AGTCAGCTGATCGTAGCTGA"
    sp4 = "CTAGCATGCTAGTCAGCTAG"
    chr1_seq = f"{sp0}{rc_uniq_a}{sp1}{rc_repeat}{sp2}{rc_soft}{sp3}{KMER_UNIQ_B}{sp4}"
    chr2_seq = f"GTCAGTCAGTCAGTCAGTCA{rc_repeat}ACTGACTGACTGACTGACTG"

    fa_plain = tmp_path / "plain.fa"
    fa_plain.write_text(f">chr1\n{chr1_seq}\n>chr2\n{chr2_seq}\n", encoding="ascii")

    fa_fai = tmp_path / "indexed.fa"
    fa_fai.write_text(f">chr1\n{chr1_seq}\n>chr2\n{chr2_seq}\n", encoding="ascii")
    _write_fai(fa_fai, [("chr1", chr1_seq), ("chr2", chr2_seq)])

    fa_gz = tmp_path / "genome.fa.gz"
    with gzip.open(fa_gz, "wt", encoding="ascii") as fh:
        fh.write(f">chr1\n{chr1_seq}\n>chr2\n{chr2_seq}\n")

    fq = fastq_writer(
        "s.fq.gz",
        [
            ("@a", KMER_UNIQ_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r1", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@r2", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@sm", KMER_SOFT.upper() + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@b", KMER_UNIQ_B + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    db.index_library([fq], external_id="SIG1")

    nmap_path = tmp_path / "genome.k20.nmap"
    db.build_mappability(fa_plain, nmap_path)

    # Also test .bed.gz with track/browser directives and strand in {'+', '-', '.'}
    bed_gz = tmp_path / "stranded.bed.gz"
    bed_lines = [
        "browser position chr1:1-200",
        'track name="test_peaks" description="stranded"',
        "# comment line",
        "chr1\t39\t40\tminus_uniq\t0\t-",
        "chr1\t39\t40\tplus_ignores_minus\t0\t+",
        "chr1\t39\t40\tdot_both_strands\t0\t.",
        "chr1\t79\t80\tminus_repeat\t0\t-",
        "chr1\t119\t120\tminus_soft\t0\t-",
        "chr1\t140\t141\tplus_uniq\t0\t+",
    ]
    with gzip.open(bed_gz, "wt", encoding="ascii") as fh:
        fh.write("\n".join(bed_lines) + "\n")

    # Verify exact equivalence across plain (unindexed), plain+.fai, and .fa.gz with combined .nmap + mask_softmasked=True.
    expected_counts = {
        "dot_both_strands": (0, 1, 1),   # '.' queries both strands even with stranded=True -> hits minus_uniq!
        "minus_repeat": (0, 0, 0),       # masked by minus-strand .nmap
        "minus_soft": (0, 0, 0),         # masked by combined mask_softmasked=True
        "minus_uniq": (0, 1, 1),         # unique minus-strand hit survives!
        "plus_ignores_minus": (0, 0, 0), # '+' ignores minus-strand initiation at pos 39
        "plus_uniq": (1, 0, 1),          # unique plus-strand hit survives!
    }
    expected_masked = {
        "dot_both_strands": 0,
        "minus_repeat": 1,
        "minus_soft": 1,
        "minus_uniq": 0,
        "plus_ignores_minus": 0,
        "plus_uniq": 0,
    }
    results_per_format = []
    metas_per_format = []
    for fa in (fa_plain, fa_fai, fa_gz):
        res = db.query(
            bed=bed_gz,
            fasta=fa,
            mappability=nmap_path,
            stranded=True,
            mask_softmasked=True,
        )
        df = res.to_polars(dense=True).sort("locus_id")
        got_counts = {
            r["locus_id"]: (r["plus_count"], r["minus_count"], r["total_count"])
            for r in df.to_dicts()
        }
        got_masked = {r["locus_id"]: r["n_kmers_masked"] for r in res.var.to_dicts()}
        assert got_counts == expected_counts
        assert got_masked == expected_masked
        results_per_format.append(df)

        # Verify prepare_loci_from_bed returns identical metadata and locus count across all formats.
        prep_loci, prep_meta = prepare_loci_from_bed(
            bed_gz, fa, k=20, mappability_path=nmap_path, stranded=True, mask_softmasked=True
        )
        assert len(prep_loci) == 6
        metas_per_format.append(prep_meta)

    assert metas_per_format[0] == metas_per_format[1] == metas_per_format[2]
    assert results_per_format[0].equals(results_per_format[1])
    assert results_per_format[0].equals(results_per_format[2])


def test_irregular_fasta_whitespace_cached_starts_and_bed_disambiguation_errors(
    tmp_path: Path, bed_writer, fastq_writer
) -> None:
    from nasca.fasta import (
        _load_fai_index,
        _parse_bed,
        _slice_fasta_entry,
        prepare_loci_from_bed,
    )
    import nasca._core as core

    # 1) Irregular FASTA with whitespace-only line BEFORE first '>' header, leading/internal/trailing spaces & tabs.
    seq1 = f"{KMER_UNIQ_A}{KMER_UNIQ_B}{KMER_REPEAT}"  # 60 bp
    irreg_fa = tmp_path / "irreg_ws.fa"
    irreg_fa.write_bytes(
        b"   \t  \n\n"
        b">chr1 description text\n"
        + b"  " + seq1[:10].encode("ascii") + b" \t " + seq1[10:25].encode("ascii") + b"  \n"
        + b"\n"
        + seq1[25:43].encode("ascii") + b"\r\n"
        + b"\t" + seq1[43:].encode("ascii") + b"\n"
    )
    bed_ok = bed_writer("ok.bed", [("chr1", 20, 21, "p1", 0, "+")])
    prep, meta_prep = prepare_loci_from_bed(bed_ok, irreg_fa, k=20, stranded=True)
    assert len(prep) == 1
    assert meta_prep == [
        {"locus_id": "p1", "chrom": "chr1", "start": 20, "end": 21, "strand": "+", "seq_len": 1}
    ]

    # Verify end-to-end Rust extraction on irregular whitespace/blank-line/CRLF FASTA across all 3 k-mers.
    db_irreg = NascaDB(tmp_path / "db_irreg")
    db_irreg.init(k=20)
    fq_irreg = fastq_writer(
        "irreg.fq.gz",
        [
            ("@a", KMER_UNIQ_A + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@b1", KMER_UNIQ_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@b2", KMER_UNIQ_B + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@c1", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@c2", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
            ("@c3", KMER_REPEAT + ADAPTER, "I" * (20 + len(ADAPTER))),
        ],
    )
    db_irreg.index_library([fq_irreg], external_id="SIG_IRREG")
    bed_all = bed_writer(
        "all_irreg.bed",
        [
            ("chr1", 0, 1, "p0", 0, "+"),
            ("chr1", 20, 21, "p1", 0, "+"),
            ("chr1", 40, 41, "p2", 0, "+"),
        ],
    )
    irreg_res = db_irreg.query(bed=bed_all, fasta=irreg_fa, stranded=True).to_polars(dense=True).sort("locus_id")
    assert dict(zip(irreg_res["locus_id"].to_list(), irreg_res["total_count"].to_list())) == {
        "p0": 1,
        "p1": 2,
        "p2": 3,
    }

    # 2) 3-col BED disambiguation and strand-based disambiguation.
    disambig_bed = bed_writer(
        "disambig.bed",
        [
            ("chr1", 0, 10),
            ("chr1", 0, 10),
            ("chr1", 0, 10),
            ("chr1", 20, 30, ".", "0", "+"),
            ("chr1", 20, 30, ".", "0", "-"),
            ("chr1", 20, 30, ".", "0", "-"),
        ],
    )
    recs = _parse_bed(disambig_bed)
    assert [r.locus_id for r in recs] == [
        "chr1:0-10",
        "chr1:0-10_1",
        "chr1:0-10_2",
        "chr1:20-30",
        "chr1:20-30:-",
        "chr1:20-30_1",
    ]

    # 3) Valid .fai slicing + malformed and stale .fai error paths.
    clean_fa = tmp_path / "clean.fa"
    clean_fa.write_text(f">chr1\n{seq1}\n", encoding="ascii")
    fai_path = _write_fai(clean_fa, [("chr1", seq1)])
    clean_entries = _load_fai_index(fai_path)
    assert len(clean_entries) == 1
    with clean_fa.open("rb") as fh:
        assert _slice_fasta_entry(fh, clean_entries[0], 0, len(seq1)) == seq1
        assert _slice_fasta_entry(fh, clean_entries[0], 5, 35) == seq1[5:35]
        assert _slice_fasta_entry(fh, clean_entries[0], 20, 40) == KMER_UNIQ_B
        assert _slice_fasta_entry(fh, clean_entries[0], 40, 60) == KMER_REPEAT
        assert _slice_fasta_entry(fh, clean_entries[0], 10, 10) == ""

    for bad_fai in (
        "",                                  # empty .fai
        "chr1\t60\t6\t60\n",                 # fewer than 5 columns
        "chr1\t60\t6\t60\t61\nchr1\t60\t6\t60\t61\n",  # duplicate contig
        "chr1\t-1\t6\t60\t61\n",             # negative length
        "chr1\t60\t6\t60\t50\n",             # line_width < line_bases
        "chr1\t60\t6\t0\t1\n",               # line_bases == 0 for length > 0
        "chr1\t60\t500\t60\t61\n",           # stale offset past EOF -> slice mismatch
    ):
        fai_path.write_text(bad_fai, encoding="ascii")
        with pytest.raises(ValueError):
            prepare_loci_from_bed(bed_ok, clean_fa, k=20)
    fai_path.unlink()

    # 4) .nmap k mismatch error.
    nmap_k21 = tmp_path / "clean.k21.nmap"
    core.build_mappability(str(clean_fa), 21, str(nmap_k21))
    with pytest.raises(ValueError, match="does not match"):
        prepare_loci_from_bed(bed_ok, clean_fa, k=20, mappability_path=nmap_k21)

    # 5) Invalid BED coordinates & unknown/out-of-bounds intervals.
    bad_beds = [
        "chr1\t10\n",             # < 3 cols
        "chr1\tabc\t20\n",        # non-integer start
        "chr1\t-5\t10\n",         # negative start
        "chr1\t20\t10\n",         # end < start
        "chr_missing\t0\t10\n",   # unknown contig
        "chr1\t0\t999\n",         # end > contig length
    ]
    for idx, content in enumerate(bad_beds):
        bp = tmp_path / f"bad_{idx}.bed"
        bp.write_text(content, encoding="ascii")
        with pytest.raises(ValueError):
            prepare_loci_from_bed(bp, clean_fa, k=20)
