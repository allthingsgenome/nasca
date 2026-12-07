from __future__ import annotations

import ast
import gzip
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from conftest import FULL_TRUSEQ_ADAPTER as ADAPTER, revcomp as _revcomp
from nasca.query import NascaDB

_BOWTIE2_ENV = os.environ.get("NASCA_BOWTIE2_SIF", "").strip()
_SAMTOOLS_ENV = os.environ.get("NASCA_SAMTOOLS_SIF", "").strip()
BOWTIE2_SIF = Path(_BOWTIE2_ENV) if _BOWTIE2_ENV else None
SAMTOOLS_SIF = Path(_SAMTOOLS_ENV) if _SAMTOOLS_ENV else None
VALIDATE_SCRIPT = Path(__file__).resolve().parent / "benchmarks" / "validate_gse199431.py"

_HAS_CONTAINERS = (
    shutil.which("apptainer") is not None
    and BOWTIE2_SIF is not None
    and BOWTIE2_SIF.is_file()
    and SAMTOOLS_SIF is not None
    and SAMTOOLS_SIF.is_file()
)


def _load_validate_module():
    spec = importlib.util.spec_from_file_location("validate_gse199431", VALIDATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup_synthetic_real_concordance_fixture(tmp_path: Path):
    rng = np.random.default_rng(777)
    bases = np.array(list("ACGT"))

    chr_m = list(rng.choice(bases, size=16_569))  # non-200-aligned like hg38 chrM
    chr_stub = list(rng.choice(bases, size=10_015))  # final <20-bp tail [10000, 10015)
    chr_main = list(rng.choice(bases, size=60_000))

    # Duplicated 1,500-bp repeat block starting at 50,040 so bin [50000, 50200) is ~80% masked
    # while reads in [50005, 50035) still map uniquely in bowtie2 and enter candidate bins.
    rep_block = list(rng.choice(bases, size=1_500))
    chr_main[50_040:51_540] = rep_block
    chr_main[53_000:54_500] = rep_block

    contigs = {
        "chrM": "".join(chr_m),
        "chrStub": "".join(chr_stub),
        "chrMain": "".join(chr_main),
    }

    physical_root = tmp_path / "physical_storage"
    physical_root.mkdir()
    target_fa = physical_root / "hg38_target.fa"
    with target_fa.open("w", encoding="ascii") as fh:
        for cname, seq in contigs.items():
            fh.write(f">{cname}\n")
            for off in range(0, len(seq), 80):
                fh.write(seq[off : off + 80] + "\n")

    # Symlinked directory + symlinked FASTA filename
    link_target_dir = tmp_path / "linked_dir_target"
    link_target_dir.mkdir()
    symlinked_dir = tmp_path / "symlink_dir"
    symlinked_dir.symlink_to(link_target_dir)
    alias_fa = symlinked_dir / "hg38_alias.fa"
    alias_fa.symlink_to(target_fa)

    sig_reads: list[str] = []
    inp_reads: list[str] = []

    def _add_read(dst: list[str], frag: str) -> None:
        arr = list(frag)
        for j in range(len(arr)):
            if rng.random() < 0.002:
                alts = [b for b in ("A", "C", "G", "T") if b != arr[j]]
                arr[j] = alts[int(rng.integers(0, 3))]
        dst.append(("".join(arr) + ADAPTER)[:75])

    # 1) High-depth peak inside chrM final <200-bp tail [16400, 16569)
    for _ in range(180):
        off = int(np.clip(round(16_460 + rng.normal(0.0, 5.0)), 16_410, 16_520))
        _add_read(sig_reads, contigs["chrM"][off : off + 30])
    for _ in range(10):
        off = int(rng.integers(16_410, 16_520))
        _add_read(inp_reads, contigs["chrM"][off : off + 30])

    # 2) Minus-strand 5' starts landing in chrStub final <20-bp tail [10000, 10015)
    for _ in range(40):
        tss_pos = int(rng.integers(10_002, 10_014))
        _add_read(sig_reads, _revcomp(contigs["chrStub"][tss_pos + 1 - 30 : tss_pos + 1]))

    # 3) 20 unique peaks across chrMain with wide signal & input dynamic range (+ and - strands)
    for idx in range(20):
        s = 1_000 + idx * 1_600
        if idx < 5:
            # Input-enriched (negative log2FC) loci
            n_sig, n_inp = int(rng.integers(5, 25)), int(rng.integers(120, 300))
        else:
            n_sig, n_inp = int(rng.integers(25, 350)), int(rng.integers(3, 50))
        strand_plus = idx % 2 == 0
        for _ in range(n_sig):
            pos = s + int(np.clip(round(100 + rng.normal(0.0, 5.0)), 25, 175))
            frag = contigs["chrMain"][pos : pos + 32] if strand_plus else _revcomp(contigs["chrMain"][pos - 31 : pos + 1])
            _add_read(sig_reads, frag)
        for _ in range(n_inp):
            pos = s + int(rng.integers(25, 175))
            frag = contigs["chrMain"][pos : pos + 32] if idx % 3 == 0 else _revcomp(contigs["chrMain"][pos - 31 : pos + 1])
            _add_read(inp_reads, frag)

    # 4) Unique-edge reads inside partially-masked bin chrMain[50000, 50200)
    for _ in range(120):
        pos = int(rng.integers(50_005, 50_035))
        _add_read(sig_reads, contigs["chrMain"][pos : pos + 30])

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    sig_fq = raw_dir / "SRR18485969.fastq.gz"
    inp_fq = raw_dir / "SRR18485993.fastq.gz"
    for fq, reads, pfx in ((sig_fq, sig_reads, "sig"), (inp_fq, inp_reads, "inp")):
        with gzip.open(fq, "wt", encoding="ascii") as fh:
            for i, r in enumerate(reads):
                fh.write(f"@{pfx}_{i}\n{r}\n+\n{'I' * len(r)}\n")

    manifest = raw_dir / "meta.tsv"
    cols = [
        "study_gse", "gsm", "srr", "assay_type", "paired_sample_gsm", "paired_sample_srr",
        "species", "organism", "taxonomy_id", "cell_type", "fastq_path",
    ]
    rows = [
        ["GSE199431", "GSM5972732", "SRR18485969", "csRNA-seq", "GSM5972733", "SRR18485993", "human", "Homo sapiens", "9606", "HepG2 cell line", sig_fq.name],
        ["GSE199431", "GSM5972733", "SRR18485993", "csRNA-seq_input", "GSM5972732", "SRR18485969", "human", "Homo sapiens", "9606", "HepG2 cell line", inp_fq.name],
    ]
    manifest.write_text(
        "\t".join(cols) + "\n" + "\n".join("\t".join(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    db_dir = tmp_path / "db"
    db = NascaDB(db_dir)
    db.init(k=20)
    db.ingest_manifest(manifest, root_dir=raw_dir)
    return target_fa, alias_fa, db_dir, manifest, raw_dir


@pytest.mark.skipif(not _HAS_CONTAINERS, reason="Apptainer bowtie2/samtools containers not available")
def test_real_genome_concordance_handles_tail_clamping_symlinks_and_mappability(tmp_path: Path) -> None:
    mod = _load_validate_module()
    _, alias_fa, db_dir, manifest, raw_dir = _setup_synthetic_real_concordance_fixture(tmp_path)

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    stats = mod._run_real_genome_concordance(
        work_dir=work_dir,
        genome_fasta=alias_fa,
        gse_db_dir=db_dir,
        manifest_path=manifest,
        root_dir=raw_dir,
        bowtie2_sif=BOWTIE2_SIF,
        samtools_sif=SAMTOOLS_SIF,
        threads=4,
    )
    assert stats["real_pearson"] > 0.90
    assert stats["real_spearman"] > 0.90
    assert stats["real_log2fc_pearson"] > 0.90
    assert stats["real_log2fc_spearman"] > 0.90
    assert stats["real_tss_1bp_pearson"] > 0.90
    assert stats["n_windows"] >= 10
    assert stats["n_filtered_masked"] >= 1


@pytest.mark.skipif(not _HAS_CONTAINERS, reason="Apptainer bowtie2/samtools containers not available")
def test_real_genome_concordance_reuses_prebuilt_bt2_beside_symlink_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_validate_module()
    target_fa, alias_fa, db_dir, manifest, raw_dir = _setup_synthetic_real_concordance_fixture(tmp_path)

    # Prebuild bowtie2 index directly beside resolved target_fa (not beside alias_fa)
    mod._run_apptainer(
        BOWTIE2_SIF,
        [target_fa.parent],
        ["bowtie2-build", str(target_fa), str(target_fa)],
    )
    assert Path(str(target_fa) + ".1.bt2").is_file()
    assert not Path(str(alias_fa) + ".1.bt2").exists()

    orig_run_apptainer = mod._run_apptainer

    def _forbid_bowtie2_build(sif, bind_dirs, cmd):
        if cmd and cmd[0] == "bowtie2-build":
            raise AssertionError("Should reuse prebuilt .bt2 index beside resolved symlink target")
        return orig_run_apptainer(sif, bind_dirs, cmd)

    monkeypatch.setattr(mod, "_run_apptainer", _forbid_bowtie2_build)

    monkeypatch.chdir(tmp_path)
    work_dir = Path("work_prebuilt")
    work_dir.mkdir()
    stats = mod._run_real_genome_concordance(
        work_dir=work_dir,
        genome_fasta=Path("symlink_dir/hg38_alias.fa"),
        gse_db_dir=db_dir,
        manifest_path=manifest,
        root_dir=raw_dir,
        bowtie2_sif=BOWTIE2_SIF,
        samtools_sif=SAMTOOLS_SIF,
        threads=4,
    )
    assert stats["real_pearson"] > 0.90
    assert stats["real_log2fc_pearson"] > 0.90
    assert stats["real_tss_1bp_pearson"] > 0.90



def _build_mock_sam_aligner(fasta_path: Path):
    """Build an in-memory exact-kmer SAM generator mimicking unique MAPQ>=20 bowtie2 alignments."""
    contigs: dict[str, str] = {}
    cur_name: str | None = None
    chunks: list[str] = []
    for line in fasta_path.read_text(encoding="ascii").splitlines():
        if line.startswith(">"):
            if cur_name is not None:
                contigs[cur_name] = "".join(chunks)
            cur_name = line[1:].strip().split()[0]
            chunks = []
        elif line.strip():
            chunks.append(line.strip().upper())
    if cur_name is not None:
        contigs[cur_name] = "".join(chunks)

    # Index 20-mers on + and - strands to simulate unique vs multi-mapping alignments.
    kmer_hits: dict[str, list[tuple[str, int, bool]]] = {}
    for cname, seq in contigs.items():
        for pos in range(len(seq) - 20 + 1):
            kmer_p = seq[pos : pos + 20]
            kmer_hits.setdefault(kmer_p, []).append((cname, pos, True))
            kmer_m = _revcomp(kmer_p)
            # Minus-strand 5' start is at pos + 19, alignment 0-based start depends on read len.
            kmer_hits.setdefault(kmer_m, []).append((cname, pos + 19, False))

    def _align_trimmed_fq_to_sam(fq_path: Path) -> str:
        sam_lines: list[str] = []
        lines = fq_path.read_text(encoding="ascii").splitlines()
        for i in range(0, len(lines), 4):
            qname = lines[i][1:].split()[0]
            seq = lines[i + 1].upper()
            if len(seq) < 20:
                continue
            hits = kmer_hits.get(seq[:20], [])
            # Keep only uniquely mapping reads (simulating MAPQ>=20 filtering of repeats).
            if len(hits) != 1:
                continue
            cname, tss0, is_plus = hits[0]
            rlen = len(seq)
            if is_plus:
                pos1 = tss0 + 1
                flag = 0
                cigar = f"{rlen}M"
            else:
                start0 = tss0 - rlen + 1
                if start0 < 0:
                    continue
                pos1 = start0 + 1
                flag = 16
                cigar = f"{rlen}M"
            sam_lines.append(f"{qname}\t{flag}\t{cname}\t{pos1}\t42\t{cigar}\t*\t0\t0\t{seq}\t{'I' * rlen}")
        return "\n".join(sam_lines) + ("\n" if sam_lines else "")

    return _align_trimmed_fq_to_sam


def test_real_genome_concordance_container_free_mocked_binning_tail_clamp_stub_and_bt2_symlink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_validate_module()
    target_fa, alias_fa, db_dir, manifest, raw_dir = _setup_synthetic_real_concordance_fixture(tmp_path)
    align_fq = _build_mock_sam_aligner(target_fa)

    # Create dummy .1.bt2 beside resolved target_fa (not beside alias_fa) to test symlink discovery.
    prebuilt_bt2 = Path(str(target_fa) + ".1.bt2")
    prebuilt_bt2.write_bytes(b"mock-bt2-index")
    assert not Path(str(alias_fa) + ".1.bt2").exists()

    recorded_cmds: list[list[str]] = []
    sam_by_path: dict[str, str] = {}

    def _mock_run_apptainer(sif, bind_dirs, cmd):
        recorded_cmds.append(list(cmd))
        exe = cmd[0]
        if exe == "bowtie2-build":
            raise AssertionError("Should reuse prebuilt .bt2 beside resolved symlink target")
        if exe == "bowtie2":
            x_idx = cmd[cmd.index("-x") + 1]
            assert Path(x_idx) == target_fa.resolve(), f"Expected resolved bt2 prefix {target_fa.resolve()}, got {x_idx}"
            fq_in = Path(cmd[cmd.index("-U") + 1])
            sam_out = Path(cmd[cmd.index("-S") + 1])
            sam_text = align_fq(fq_in)
            sam_out.write_text(sam_text, encoding="ascii")
            sam_by_path[str(sam_out)] = sam_text
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if exe == "samtools":
            sub = cmd[1]
            if sub == "sort":
                bam_out = Path(cmd[cmd.index("-o") + 1])
                sam_in = str(Path(cmd[-1]))
                bam_out.write_bytes(b"mock-bam")
                sam_by_path[str(bam_out)] = sam_by_path[sam_in]
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if sub == "index":
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            if sub == "view":
                bam_in = str(Path(cmd[-1]))
                return subprocess.CompletedProcess(cmd, 0, stdout=sam_by_path[bam_in], stderr="")
        raise AssertionError(f"Unexpected mocked command: {cmd}")

    monkeypatch.setattr(mod, "_run_apptainer", _mock_run_apptainer)

    work_dir = tmp_path / "work_mock"
    work_dir.mkdir()
    stats = mod._run_real_genome_concordance(
        work_dir=work_dir,
        genome_fasta=alias_fa,
        gse_db_dir=db_dir,
        manifest_path=manifest,
        root_dir=raw_dir,
        bowtie2_sif=tmp_path / "fake_bt2.sif",
        samtools_sif=tmp_path / "fake_sam.sif",
        threads=2,
    )

    assert stats["real_pearson"] > 0.90
    assert stats["real_spearman"] > 0.90
    assert stats["real_log2fc_pearson"] > 0.90
    assert stats["real_log2fc_spearman"] > 0.90
    assert stats["real_tss_1bp_pearson"] > 0.90
    assert stats["n_windows"] >= 10
    assert stats["n_filtered_masked"] >= 1

    # Inspect real_candidates.bed to verify exact tail clamping (<200-bp) and <20-bp stub filtering!
    cand_lines = (work_dir / "real_concordance" / "real_candidates.bed").read_text(encoding="ascii").splitlines()
    cand_intervals = [(p[0], int(p[1]), int(p[2])) for p in (ln.split("\t") for ln in cand_lines)]
    # chrM length is 16_569 -> final tail bin MUST be clamped to (16400, 16569), never (16400, 16600).
    assert ("chrM", 16_400, 16_569) in cand_intervals
    assert all(end <= 16_569 for chrom, _, end in cand_intervals if chrom == "chrM")
    # chrStub length is 10_015 -> [10000, 10015) is 15 bp (< 20 bp) and MUST be filtered out!
    assert all(not (chrom == "chrStub" and start == 10_000) for chrom, start, _ in cand_intervals)

    # Also verify fallback to bowtie2-build when no prebuilt .bt2 exists.
    prebuilt_bt2.unlink()
    build_calls: list[list[str]] = []

    def _mock_run_with_build(sif, bind_dirs, cmd):
        if cmd[0] == "bowtie2-build":
            build_calls.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[0] == "bowtie2":
            fq_in = Path(cmd[cmd.index("-U") + 1])
            sam_out = Path(cmd[cmd.index("-S") + 1])
            sam_text = align_fq(fq_in)
            sam_out.write_text(sam_text, encoding="ascii")
            sam_by_path[str(sam_out)] = sam_text
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return _mock_run_apptainer(sif, bind_dirs, cmd)

    monkeypatch.setattr(mod, "_run_apptainer", _mock_run_with_build)
    work_dir2 = tmp_path / "work_mock_build"
    work_dir2.mkdir()
    stats2 = mod._run_real_genome_concordance(
        work_dir=work_dir2,
        genome_fasta=alias_fa,
        gse_db_dir=db_dir,
        manifest_path=manifest,
        root_dir=raw_dir,
        bowtie2_sif=tmp_path / "fake_bt2.sif",
        samtools_sif=tmp_path / "fake_sam.sif",
        threads=2,
    )
    assert len(build_calls) == 1
    assert Path(build_calls[0][-2]) == target_fa.resolve()
    assert stats2["n_windows"] == stats["n_windows"]


def test_validate_script_preflight_trimming_parity_work_dir_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fastq_writer
) -> None:
    import nasca._core as core
    from conftest import KMER_A, KMER_B

    mod = _load_validate_module()

    # 1) Zero runtime `assert` statements remain in validate_gse199431.py (python -O safe).
    tree = ast.parse(VALIDATE_SCRIPT.read_text(encoding="utf-8"))
    assert_nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    assert assert_nodes == [], f"Found runtime assert statements at lines {[n.lineno for n in assert_nodes]}"

    # 2) parse_args defaults --work-dir to None while preserving explicit --work-dir.
    default_args = mod.parse_args([])
    assert default_args.work_dir is None
    explicit_dir = tmp_path / "explicit_work"
    explicit_args = mod.parse_args(["--work-dir", str(explicit_dir)])
    assert explicit_args.work_dir == explicit_dir

    # 3) Upfront preflight checks catch missing manifest, apptainer, .sif, and --genome-fasta.
    fake_manifest = tmp_path / "meta.tsv"
    fake_manifest.write_text("gsm\tsrr\n", encoding="utf-8")
    fake_bt2 = tmp_path / "bt2.sif"
    fake_bt2.write_bytes(b"sif")
    fake_sam = tmp_path / "sam.sif"
    fake_sam.write_bytes(b"sif")
    fake_fa = tmp_path / "hg38.fa"
    fake_fa.write_text(">chr1\nACGT\n", encoding="ascii")

    monkeypatch.setattr(mod.shutil, "which", lambda name: "/usr/bin/apptainer" if name == "apptainer" else None)
    mod._preflight_checks(fake_manifest, fake_bt2, fake_sam, fake_fa)

    with pytest.raises(FileNotFoundError, match="Manifest"):
        mod._preflight_checks(tmp_path / "missing.tsv", fake_bt2, fake_sam)
    with pytest.raises(FileNotFoundError, match="Bowtie2"):
        mod._preflight_checks(fake_manifest, tmp_path / "missing.sif", fake_sam)
    with pytest.raises(FileNotFoundError, match="Samtools"):
        mod._preflight_checks(fake_manifest, fake_bt2, tmp_path / "missing.sif")
    with pytest.raises(FileNotFoundError, match="FASTA"):
        mod._preflight_checks(fake_manifest, fake_bt2, fake_sam, tmp_path / "missing.fa")
    monkeypatch.setattr(mod.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="apptainer"):
        mod._preflight_checks(fake_manifest, fake_bt2, fake_sam)
    monkeypatch.undo()

    # 4) Unified adapter trimming matches Rust trim_3p_adapter (1-mismatch internal + 4..7 overhang + short adapter + plain/gz).
    adp = mod.DEFAULT_ADAPTER
    # 1-mismatch in first 4 bp of adapter ("TGATCGGA...") and 1-mismatch in bases 4..8 ("AGATAGGA...")
    adp_mm1 = "T" + adp[1:]
    adp_mm2 = adp[:4] + "A" + adp[5:]
    assert mod._trim_read_prefix(KMER_A + adp) == KMER_A
    assert mod._trim_read_prefix(KMER_A + adp_mm1) == KMER_A
    assert mod._trim_read_prefix(KMER_A + adp_mm2) == KMER_A
    assert mod._trim_read_prefix(KMER_A + adp[:5]) == KMER_A          # 5-bp overhang
    assert mod._trim_read_prefix(KMER_A + adp[:3]) == KMER_A + adp[:3]  # 3-bp overhang (<4) NOT trimmed
    assert mod._trim_read_prefix(KMER_A + "GTACG" + "TTTT", adapter="GTACG") == KMER_A  # short <8bp internal adapter

    # Verify _trim_fastq_for_bowtie2 works identically on plain & gzipped FASTQs and matches Rust kept_reads!
    records = [
        ("@r1", KMER_A + adp_mm1, "I" * (20 + len(adp_mm1))),       # 1-mismatch adapter -> trimmed to 20 bp (kept)
        ("@r2", KMER_A[:15] + adp_mm2, "I" * (15 + len(adp_mm2))),  # 1-mismatch adapter -> trimmed to 15 bp (too short!)
        ("@r3", KMER_B + adp[:4], "I" * 24),                        # 4-bp overhang -> trimmed to 20 bp (kept)
        ("@r4", KMER_B + "CCCCC", "I" * 25),                        # no adapter -> 25 bp (kept)
    ]
    fq_plain = fastq_writer("trim_in.fastq", records, gzipped=False)
    fq_gz = fastq_writer("trim_in.fastq.gz", records, gzipped=True)
    rust_kept = core.count_library_fastqs([str(fq_gz)], 20, "csrna_se").qc_dict()["kept_reads"]

    out_plain = tmp_path / "trimmed_plain.fastq"
    out_gz = tmp_path / "trimmed_gz.fastq"
    kept_plain = mod._trim_fastq_for_bowtie2(fq_plain, out_plain)
    kept_gz = mod._trim_fastq_for_bowtie2(fq_gz, out_gz)
    assert kept_plain == kept_gz == rust_kept == 3
    assert out_plain.read_text(encoding="ascii") == out_gz.read_text(encoding="ascii")

    # 5) Empty-panel guards and _check_1bp_profile_concordance guards.
    with pytest.raises(RuntimeError, match="non-empty"):
        mod._build_200_locus_panel([])
    with pytest.raises(RuntimeError, match="non-empty"):
        mod._generate_20k_loci_fasta(tmp_path / "empty20k.fa", [])
    with pytest.raises(RuntimeError, match="non-empty"):
        mod._check_1bp_profile_concordance(
            NascaDB(tmp_path / "unused_db"),
            tmp_path,
            "empty.bed",
            [],
            fake_fa,
            tmp_path / "unused.nmap",
            {},
        )
