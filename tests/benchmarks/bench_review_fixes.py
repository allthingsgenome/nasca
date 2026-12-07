#!/usr/bin/env python3
"""Standalone synthetic microbenchmark covering core Nasca query and I/O hot paths.

Benchmarks:
1. Parallel `query_aggregate` (single-map `AggregateAcc` + persistent per-worker cursors)
2. Irregular vs regular wrapped FASTA BED streaming (`prepare_loci_from_bed` in Rust)
3. Vectorized `NascaDB.profile` (Polars/NumPy paired join + `.gather()`)
4. Batched mappability (`masked_positions_batch`), `PreparedLoci`, and Rust `.fa.gz` BED extraction
5. Sparse `QueryResult.to_polars(dense=False)` (vectorized `np.searchsorted` CSR alignment)
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any, Callable

import numpy as np
import polars as pl

import nasca._core as core
from nasca.catalog import Catalog, _is_control_library
from nasca.fasta import prepare_loci_from_bed
from nasca.query import NascaDB

_TESTS_DIR = str(Path(__file__).resolve().parents[1])
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from conftest import ADAPTER, revcomp as _revcomp, write_fai as _write_fai


def _bench(fn: Callable[[], Any], repeats: int = 3, warmup: int = 1) -> tuple[float, Any]:
    """Run warmup calls and return (median_ms, last_result) over `repeats` timed runs."""
    result: Any = None
    for _ in range(warmup):
        result = fn()
    times_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times_ms.append((time.perf_counter() - t0) * 1_000.0)
    return statistics.median(times_ms), result


def _write_wrapped_fasta(path: Path, contigs: list[tuple[str, str]], width: int = 80, gzipped: bool = False) -> None:
    chunks: list[str] = []
    for name, seq in contigs:
        chunks.append(f">{name}\n")
        for i in range(0, len(seq), width):
            chunks.append(seq[i : i + width] + "\n")
    content = "".join(chunks)
    if gzipped:
        with gzip.open(path, "wt", encoding="ascii") as fh:
            fh.write(content)
    else:
        path.write_text(content, encoding="ascii")


def _write_irregular_fasta(path: Path, contigs: list[tuple[str, str]]) -> None:
    """Write a plain FASTA with irregular line lengths."""
    widths = [43, 57, 61, 73, 51, 67]
    with path.open("w", encoding="ascii") as fh:
        for name, seq in contigs:
            fh.write(f">{name}\n")
            pos = 0
            idx = 0
            n = len(seq)
            while pos < n:
                w = widths[idx % len(widths)]
                fh.write(seq[pos : pos + w] + "\n")
                pos += w
                idx += 1


def _build_synthetic_corpus(work_dir: Path, n_pairs: int = 8, n_loci: int = 2_000) -> dict[str, Any]:
    rng = np.random.default_rng(20261202)
    bases = np.array(list("ACGT"))

    # Two 160-kb contigs (~320 kb total, ~5,500 irregular lines, with softmasked patches & repeats).
    chr1_arr = rng.choice(bases, size=160_000)
    chr2_arr = rng.choice(bases, size=160_000)
    # Inject a duplicated 2-kb repeat block across chr1 and chr2.
    rep = rng.choice(bases, size=2_000)
    chr1_arr[150_000:152_000] = rep
    chr2_arr[150_000:152_000] = rep
    chr1_seq = "".join(chr1_arr)
    chr2_seq = "".join(chr2_arr)
    # Lowercase a small slice on chr1 to exercise softmasking.
    chr1_seq = chr1_seq[:10_000] + chr1_seq[10_000:12_000].lower() + chr1_seq[12_000:]
    contigs = [("chr1", chr1_seq), ("chr2", chr2_seq)]

    fa_plain = work_dir / "genome_plain.fa"
    fa_fai = work_dir / "genome_indexed.fa"
    fa_gz = work_dir / "genome.fa.gz"
    fa_irreg = work_dir / "genome_irregular.fa"

    _write_wrapped_fasta(fa_plain, contigs, width=80, gzipped=False)
    _write_wrapped_fasta(fa_fai, contigs, width=80, gzipped=False)
    _write_fai(fa_fai, contigs, line_bases=80)
    _write_wrapped_fasta(fa_gz, contigs, width=80, gzipped=True)
    _write_irregular_fasta(fa_irreg, contigs)

    # 2,000 non-overlapping/evenly-spaced 200-bp BED loci across chr1 and chr2.
    bed_rows: list[tuple[str, int, int, str, int, str]] = []
    half = n_loci // 2
    for i in range(half):
        s = 100 + i * 150
        strand = "+" if i % 3 == 0 else ("-" if i % 3 == 1 else ".")
        bed_rows.append(("chr1", s, s + 200, f"loc_c1_{i}", 0, strand))
    for i in range(n_loci - half):
        s = 100 + i * 150
        strand = "+" if i % 3 == 0 else ("-" if i % 3 == 1 else ".")
        bed_rows.append(("chr2", s, s + 200, f"loc_c2_{i}", 0, strand))

    bed_path = work_dir / "loci_2k.bed"
    bed_path.write_text(
        "\n".join(f"{c}\t{s}\t{e}\t{name}\t{sc}\t{st}" for c, s, e, name, sc, st in bed_rows) + "\n",
        encoding="ascii",
    )
    bed_prof_path = work_dir / "loci_500.bed"
    bed_prof_path.write_text(
        "\n".join(f"{c}\t{s}\t{e}\t{name}\t{sc}\t{st}" for c, s, e, name, sc, st in bed_rows[:500]) + "\n",
        encoding="ascii",
    )

    # Build NascaDB with `n_pairs` signal+input pairs distributed across 4 chunks (chunk_target_libraries=4).
    db_dir = work_dir / "db"
    db = NascaDB(db_dir)
    db.init(k=20, chunk_target_libraries=4)

    nmap_path = work_dir / "genome.k20.nmap"
    db.build_mappability(fa_plain, nmap_path)

    # Sample realistic 5' reads from active subsets of the BED loci (+ and - strands).
    fq_dir = work_dir / "fastqs"
    fq_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[str] = [
        "study_gse\tgsm\tsrr\tassay_type\tpaired_sample_gsm\tspecies\tcell_type\tfastq_path"
    ]
    contig_map = dict(contigs)
    reads_per_lib = 3_000
    qual = "I" * (28 + len(ADAPTER))

    for p_idx in range(n_pairs):
        sig_gsm = f"GSM_S{p_idx:02d}"
        inp_gsm = f"GSM_C{p_idx:02d}"
        for is_inp, gsm, assay in ((True, inp_gsm, "csRNA-seq_input"), (False, sig_gsm, "csRNA-seq")):
            fq_path = fq_dir / f"{gsm}.fastq"
            chosen_loci = rng.integers(0, n_loci, size=reads_per_lib)
            offsets = rng.integers(25, 175, size=reads_per_lib)
            strands = rng.integers(0, 2, size=reads_per_lib)
            lines: list[str] = []
            for r_i in range(reads_per_lib):
                chrom, s, _, _, _, _ = bed_rows[int(chosen_loci[r_i])]
                pos = s + int(offsets[r_i])
                gseq = contig_map[chrom]
                if strands[r_i] == 0:
                    frag = gseq[pos : pos + 28].upper()
                else:
                    frag = _revcomp(gseq[pos - 27 : pos + 1]).upper()
                lines.append(f"@r{r_i}\n{frag}{ADAPTER}\n+\n{qual}\n")
            fq_path.write_text("".join(lines), encoding="ascii")
            paired = "" if is_inp else inp_gsm
            cell = "U2OS" if p_idx % 2 == 0 else "HepG2"
            manifest_rows.append(
                f"GSE_BENCH\t{gsm}\tSRR_{gsm}\t{assay}\t{paired}\thuman\t{cell}\t{fq_path}"
            )

    manifest_path = work_dir / "manifest.tsv"
    manifest_path.write_text("\n".join(manifest_rows) + "\n", encoding="utf-8")
    db.ingest_manifest(manifest_path, threads=4)

    return {
        "db": db,
        "db_dir": db_dir,
        "fa_plain": fa_plain,
        "fa_fai": fa_fai,
        "fa_gz": fa_gz,
        "fa_irreg": fa_irreg,
        "bed_path": bed_path,
        "bed_prof_path": bed_prof_path,
        "bed_rows": bed_rows,
        "nmap_path": nmap_path,
    }


def run_benchmarks(repeats: int = 3) -> dict[str, Any]:
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="nasca_bench_review_") as tmp_str:
        work_dir = Path(tmp_str)
        t_setup0 = time.perf_counter()
        env = _build_synthetic_corpus(work_dir, n_pairs=8, n_loci=2_000)
        setup_ms = (time.perf_counter() - t_setup0) * 1_000.0
        results["setup_ms"] = round(setup_ms, 2)

        db: NascaDB = env["db"]
        bed_path: Path = env["bed_path"]
        bed_prof_path: Path = env["bed_prof_path"]
        bed_rows = env["bed_rows"]
        fa_plain: Path = env["fa_plain"]
        fa_fai: Path = env["fa_fai"]
        fa_gz: Path = env["fa_gz"]
        fa_irreg: Path = env["fa_irreg"]
        nmap_path: Path = env["nmap_path"]

        # ------------------------------------------------------------------
        # 1. Parallel query_aggregate (4 chunks, 16 libraries, 2,000 loci)
        # ------------------------------------------------------------------
        agg_ms, agg_res = _bench(
            lambda: db.query(
                bed=bed_path,
                fasta=fa_fai,
                mappability=nmap_path,
                include_input=True,
                mask_softmasked=True,
            ),
            repeats=repeats,
        )
        if agg_res.total_counts.nnz <= 0 or agg_res.input_counts is None or agg_res.input_counts.nnz <= 0:
            raise RuntimeError(
                f"Expected non-empty aggregate counts, got total_nnz={agg_res.total_counts.nnz}, "
                f"input_nnz={agg_res.input_counts.nnz if agg_res.input_counts is not None else None}"
            )
        results["parallel_query_aggregate"] = {
            "median_ms": round(agg_ms, 2),
            "n_obs": agg_res.shape[0],
            "n_loci": agg_res.shape[1],
            "total_counts_nnz": int(agg_res.total_counts.nnz),
            "input_counts_nnz": int(agg_res.input_counts.nnz),
        }

        # ------------------------------------------------------------------
        # 2. Irregular vs regular wrapped FASTA BED streaming (Rust)
        # ------------------------------------------------------------------
        irreg_ms, (prep_irreg, _) = _bench(
            lambda: prepare_loci_from_bed(
                bed_path, fa_irreg, k=20, mappability_path=nmap_path, mask_softmasked=True
            ),
            repeats=repeats,
        )
        plain_ms, (prep_plain, _) = _bench(
            lambda: prepare_loci_from_bed(
                bed_path, fa_plain, k=20, mappability_path=nmap_path, mask_softmasked=True
            ),
            repeats=repeats,
        )
        if len(prep_irreg) != len(prep_plain) or len(prep_irreg) != len(bed_rows):
            raise RuntimeError(
                f"Irregular vs plain FASTA PreparedLoci count mismatch: {len(prep_irreg)} vs {len(prep_plain)}"
            )
        results["irregular_fasta_slicing"] = {
            "n_slices": len(bed_rows),
            "irregular_ms": round(irreg_ms, 2),
            "plain_ms": round(plain_ms, 2),
        }

        # ------------------------------------------------------------------
        # 3. Vectorized NascaDB.profile (500 loci x 8 paired signal+input)
        # ------------------------------------------------------------------
        prof_ms, prof_res = _bench(
            lambda: db.profile(
                bed=bed_prof_path,
                fasta=fa_fai,
                mappability=nmap_path,
                include_input=True,
                mask_softmasked=True,
            ),
            repeats=repeats,
        )
        n_profile_rows = int(prof_res.to_polars().height)
        if n_profile_rows <= 0:
            raise RuntimeError("Expected non-empty profile result (n_profile_rows > 0)")
        results["vectorized_profile"] = {
            "median_ms": round(prof_ms, 2),
            "n_profile_rows": n_profile_rows,
        }

        # ------------------------------------------------------------------
        # 4. Batched mappability & PreparedLoci / Rust .fa.gz BED extraction
        # ------------------------------------------------------------------
        reader = core.PyMappabilityReader(str(nmap_path))
        reqs = [(c, s, e, True) for c, s, e, _, _, _ in bed_rows] + [
            (c, s, e, False) for c, s, e, _, _, _ in bed_rows
        ]
        batch_nmap_ms, (packed, packed_offsets) = _bench(
            lambda: reader.masked_positions_batch(reqs), repeats=repeats
        )
        per_locus_nmap_ms, per_locus_list = _bench(
            lambda: [reader.masked_positions(c, s, e, sp) for c, s, e, sp in reqs],
            repeats=repeats,
        )
        expected_packed = b"".join(bytes(x) for x in per_locus_list)
        expected_offsets = np.empty(len(per_locus_list) + 1, dtype="<u8")
        expected_offsets[0] = 0
        np.cumsum(
            np.fromiter((len(x) for x in per_locus_list), dtype=np.uint64, count=len(per_locus_list)),
            out=expected_offsets[1:],
        )
        if packed != expected_packed or packed_offsets != expected_offsets.tobytes():
            raise RuntimeError("Batched vs per-locus mappability exact byte parity mismatch")

        prep_fai_ms, (prep_fai, _) = _bench(
            lambda: prepare_loci_from_bed(bed_path, fa_fai, k=20, mappability_path=nmap_path, mask_softmasked=True),
            repeats=repeats,
        )
        prep_gz_ms, (prep_gz, _) = _bench(
            lambda: prepare_loci_from_bed(bed_path, fa_gz, k=20, mappability_path=nmap_path, mask_softmasked=True),
            repeats=repeats,
        )
        if len(prep_fai) != len(prep_gz) or len(prep_gz) != len(prep_irreg):
            raise RuntimeError("PreparedLoci count mismatch across .fai, .fa.gz, and irregular FASTA")

        with Catalog(env["db_dir"], read_only=True) as cat:
            all_libs = cat.query_libraries()
            scan_libs = [
                (
                    int(lib["library_id"]),
                    int(lib.get("effective_reads") or 0),
                    not _is_control_library(str(lib["assay_type"]), lib.get("flavor")),
                )
                for lib in all_libs
            ]
            chunk_paths = [str(cat.chunks_dir / c["filename"]) for c in cat.get_active_chunks()]

        raw_fai = core.query_aggregate(chunk_paths, prep_fai, scan_libs, {"k": 20})
        raw_plain = core.query_aggregate(chunk_paths, prep_plain, scan_libs, {"k": 20})
        raw_irreg = core.query_aggregate(chunk_paths, prep_irreg, scan_libs, {"k": 20})
        raw_gz = core.query_aggregate(chunk_paths, prep_gz, scan_libs, {"k": 20})
        if raw_fai != raw_plain or raw_plain != raw_irreg or raw_irreg != raw_gz:
            raise RuntimeError(
                "Exact query_aggregate parity mismatch across prep_fai, prep_plain, prep_irreg, and prep_gz"
            )

        agg_res_gz = db.query(
            bed=bed_path,
            fasta=fa_gz,
            mappability=nmap_path,
            include_input=True,
            mask_softmasked=True,
        )
        if not agg_res.to_polars(dense=False).equals(agg_res_gz.to_polars(dense=False)):
            raise RuntimeError("QueryResult parity mismatch between .fai and .fa.gz")

        results["batched_mappability_and_prepared_loci"] = {
            "n_intervals": len(reqs),
            "masked_positions_batch_ms": round(batch_nmap_ms, 2),
            "masked_positions_per_locus_ms": round(per_locus_nmap_ms, 2),
            "mappability_batch_speedup_x": round(per_locus_nmap_ms / max(batch_nmap_ms, 1e-6), 2),
            "prepare_bed_fai_ms": round(prep_fai_ms, 2),
            "prepare_bed_plain_rust_ms": round(plain_ms, 2),
            "prepare_bed_fagz_rust_ms": round(prep_gz_ms, 2),
        }

        # ------------------------------------------------------------------
        # 5. Sparse QueryResult.to_polars(dense=False)
        # ------------------------------------------------------------------
        polars_sparse_ms, df_sparse = _bench(lambda: agg_res.to_polars(dense=False), repeats=repeats)
        polars_dense_ms, df_dense = _bench(lambda: agg_res.to_polars(dense=True), repeats=repeats)
        if df_sparse.height <= 0 or df_dense.height != agg_res.shape[0] * agg_res.shape[1]:
            raise RuntimeError(
                f"Unexpected to_polars row counts: sparse={df_sparse.height}, dense={df_dense.height}"
            )
        df_dense_nz = df_dense.filter(
            (pl.col("total_count") > 0) | (pl.col("input_total_count").fill_null(0) > 0)
        )
        if not df_sparse.equals(df_dense_nz):
            raise RuntimeError("Sparse vs dense to_polars parity mismatch")
        results["sparse_to_polars"] = {
            "sparse_median_ms": round(polars_sparse_ms, 2),
            "sparse_rows": int(df_sparse.height),
            "dense_median_ms": round(polars_dense_ms, 2),
            "dense_rows": int(df_dense.height),
        }

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthetic microbenchmark covering core Nasca query and I/O hot paths.")
    parser.add_argument("--repeats", type=int, default=3, help="Timed repeats per benchmark (default: 3).")
    parser.add_argument("--json", action="store_true", help="Emit JSON output only.")
    args = parser.parse_args()

    res = run_benchmarks(repeats=args.repeats)
    if args.json:
        print(json.dumps(res, indent=2))
        return 0

    print("=== Nasca Synthetic Query & I/O Microbenchmark ===")
    print(f"Setup (320 kb genome, 16 paired libs across 4 chunks, 2,000 loci): {res['setup_ms']:.2f} ms")
    qa = res["parallel_query_aggregate"]
    print(
        f"1. Parallel query_aggregate ({qa['n_obs']} obs x {qa['n_loci']} loci, "
        f"nnz={qa['total_counts_nnz']}+{qa['input_counts_nnz']}): {qa['median_ms']:.2f} ms"
    )
    ir = res["irregular_fasta_slicing"]
    print(
        f"2. Rust FASTA BED streaming ({ir['n_slices']} slices): "
        f"irregular={ir['irregular_ms']:.2f} ms vs regular_plain={ir['plain_ms']:.2f} ms"
    )
    pr = res["vectorized_profile"]
    print(
        f"3. Vectorized NascaDB.profile (500 loci x 8 paired libs, {pr['n_profile_rows']:,} rows): "
        f"{pr['median_ms']:.2f} ms"
    )
    bm = res["batched_mappability_and_prepared_loci"]
    print(
        f"4a. Batched mappability ({bm['n_intervals']} intervals): "
        f"batch={bm['masked_positions_batch_ms']:.2f} ms vs per-locus={bm['masked_positions_per_locus_ms']:.2f} ms "
        f"({bm['mappability_batch_speedup_x']:.2f}x speedup)"
    )
    print(
        f"4b. BED+FASTA PreparedLoci: .fai+batch={bm['prepare_bed_fai_ms']:.2f} ms | "
        f"plain Rust={bm['prepare_bed_plain_rust_ms']:.2f} ms | "
        f".fa.gz Rust={bm['prepare_bed_fagz_rust_ms']:.2f} ms"
    )
    sp_res = res["sparse_to_polars"]
    print(
        f"5. Sparse to_polars(dense=False): {sp_res['sparse_median_ms']:.2f} ms ({sp_res['sparse_rows']:,} rows) | "
        f"dense=True: {sp_res['dense_median_ms']:.2f} ms ({sp_res['dense_rows']:,} rows)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
