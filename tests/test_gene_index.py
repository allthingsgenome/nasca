"""Tests for GENCODE GTF -> canonical TSS gene index building and fast lookup."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from typer.testing import CliRunner

from nasca.cli import app as cli_app
from nasca.genes import GeneAnnotationIndex, build_gene_index_from_gtf


def _write_sample_gtf_gz(path: Path) -> None:
    lines = [
        "#!genome-build GRCh38.p14",
        # Plus-strand gene MYC: MANE_Select starts at 1001 (0-based TSS 1000) beats longer basic tx at 901
        'chr8\tHAVANA\tgene\t901\t6000\t.\t+\t.\tgene_id "ENSG00000136997.22"; gene_type "protein_coding"; gene_name "MYC";',
        'chr8\tHAVANA\ttranscript\t901\t6000\t.\t+\t.\tgene_id "ENSG00000136997.22"; transcript_id "ENST00000000001.1"; gene_type "protein_coding"; gene_name "MYC"; tag "basic";',
        'chr8\tHAVANA\ttranscript\t1001\t5500\t.\t+\t.\tgene_id "ENSG00000136997.22"; transcript_id "ENST00000621592.8"; gene_type "protein_coding"; gene_name "MYC"; tag "basic"; tag "Ensembl_canonical"; tag "MANE_Select";',
        'chr8\tHAVANA\texon\t1001\t1400\t.\t+\t.\tgene_id "ENSG00000136997.22"; transcript_id "ENST00000621592.8";',
        'chr8\tHAVANA\texon\t3001\t3800\t.\t+\t.\tgene_id "ENSG00000136997.22"; transcript_id "ENST00000621592.8";',
        'chr8\tHAVANA\texon\t5001\t5500\t.\t+\t.\tgene_id "ENSG00000136997.22"; transcript_id "ENST00000621592.8";',
        'chr8\tHAVANA\tCDS\t1301\t1400\t.\t+\t0\tgene_id "ENSG00000136997.22"; transcript_id "ENST00000621592.8";',
        'chr8\tHAVANA\tCDS\t3001\t3800\t.\t+\t0\tgene_id "ENSG00000136997.22"; transcript_id "ENST00000621592.8";',
        'chr8\tHAVANA\tCDS\t5001\t5200\t.\t+\t0\tgene_id "ENSG00000136997.22"; transcript_id "ENST00000621592.8";',
        # Non-canonical exon should be ignored for canonical model
        'chr8\tHAVANA\texon\t901\t1200\t.\t+\t.\tgene_id "ENSG00000136997.22"; transcript_id "ENST00000000001.1";',
        # Minus-strand gene TP53: Ensembl_canonical ends at 9000 (0-based TSS 8999)
        'chr17\tHAVANA\tgene\t5001\t9500\t.\t-\t.\tgene_id "ENSG00000141510.18"; gene_type "protein_coding"; gene_name "TP53";',
        'chr17\tHAVANA\ttranscript\t5001\t9500\t.\t-\t.\tgene_id "ENSG00000141510.18"; transcript_id "ENST00000000002.1"; gene_type "protein_coding"; gene_name "TP53"; tag "basic";',
        'chr17\tHAVANA\ttranscript\t5201\t9000\t.\t-\t.\tgene_id "ENSG00000141510.18"; transcript_id "ENST00000269305.9"; gene_type "protein_coding"; gene_name "TP53"; tag "Ensembl_canonical";',
        # lncRNA with prefix MYC* (should rank below exact MYC and protein-coding MYCL)
        'chr8\tHAVANA\tgene\t1100\t2000\t.\t-\t.\tgene_id "ENSG00000200001.1"; gene_type "lncRNA"; gene_name "MYC-AS1";',
        'chr8\tHAVANA\ttranscript\t1100\t2000\t.\t-\t.\tgene_id "ENSG00000200001.1"; transcript_id "ENST00000200001.1"; gene_type "lncRNA"; gene_name "MYC-AS1"; tag "basic";',
        # Protein-coding MYCL
        'chr1\tHAVANA\tgene\t201\t800\t.\t-\t.\tgene_id "ENSG00000116990.15"; gene_type "protein_coding"; gene_name "MYCL";',
        'chr1\tHAVANA\ttranscript\t201\t800\t.\t-\t.\tgene_id "ENSG00000116990.15"; transcript_id "ENST00000397332.5"; gene_type "protein_coding"; gene_name "MYCL"; tag "MANE_Select";',
        # Pseudogene matching substring MYC
        'chr2\tHAVANA\tgene\t101\t500\t.\t+\t.\tgene_id "ENSG00000999999.1"; gene_type "processed_pseudogene"; gene_name "PSEUDOMYCP1";',
        # Unplaced contig gene (filtered out when .fai lacks chrUn)
        'chrUn_test\tHAVANA\tgene\t101\t500\t.\t+\t.\tgene_id "ENSG00000888888.1"; gene_type "protein_coding"; gene_name "UNPLACED1";',
    ]
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def test_build_and_query_gene_index(tmp_path: Path) -> None:
    gtf = tmp_path / "sample.gtf.gz"
    _write_sample_gtf_gz(gtf)
    fai = tmp_path / "genome.fa.fai"
    fai.write_text(
        "chr1\t10000\t0\t50\t51\nchr2\t10000\t0\t50\t51\nchr8\t10000\t0\t50\t51\nchr17\t10000\t0\t50\t51\n",
        encoding="ascii",
    )
    out = tmp_path / "hg38.genes.tsv.gz"

    stats = build_gene_index_from_gtf(gtf, out, fasta_path=fai)
    assert stats["n_genes"] == 5  # chrUn_test filtered out
    assert stats["n_protein_coding"] == 3
    assert out.is_file()

    idx = GeneAnnotationIndex(out)
    assert len(idx) == 5

    # Exact symbol match first, then protein_coding prefix, then lncRNA prefix, then substring
    hits = idx.search("myc", limit=10)
    symbols = [h["symbol"] for h in hits]
    assert symbols == ["MYC", "MYCL", "MYC-AS1", "PSEUDOMYCP1"]

    # Canonical MANE_Select TSS on '+' strand: 1001 - 1 = 1000
    myc = hits[0]
    assert myc["chrom"] == "chr8"
    assert myc["tss"] == 1000
    assert myc["strand"] == "+"
    assert myc["transcript_id"] == "ENST00000621592.8"

    # Ensembl_canonical TSS on '-' strand: 9000 - 1 = 8999
    tp53 = idx.search("ENSG00000141510")[0]
    assert tp53["symbol"] == "TP53"
    assert tp53["tss"] == 8999
    assert tp53["strand"] == "-"

    # Exact Ensembl ID outranks prefix Ensembl ID even when prefix gene has shorter symbol
    gtf_tie = tmp_path / "tie.gtf"
    gtf_tie.write_text(
        'chr1\tHAVANA\tgene\t101\t500\t.\t+\t.\tgene_id "ENSG0000010.1"; gene_type "protein_coding"; gene_name "LONGERSYM";\n'
        'chr1\tHAVANA\tgene\t601\t900\t.\t+\t.\tgene_id "ENSG00000100.1"; gene_type "protein_coding"; gene_name "A";\n',
        encoding="utf-8",
    )
    out_tie = tmp_path / "tie.genes.tsv.gz"
    build_gene_index_from_gtf(gtf_tie, out_tie)
    tie_idx = GeneAnnotationIndex(out_tie)
    assert [g["gene_id"] for g in tie_idx.search("ENSG0000010")] == ["ENSG0000010.1", "ENSG00000100.1"]

    # Region overlap prioritizes genes whose TSS lies inside the window and includes canonical exon/CDS/alt_tss
    reg = idx.query_region("chr8", 850, 1500)
    assert [g["symbol"] for g in reg] == ["MYC", "MYC-AS1"]
    myc_reg = reg[0]
    assert myc_reg["tx_start"] == 1000
    assert myc_reg["tx_end"] == 5500
    assert myc_reg["cds_start"] == 1300
    assert myc_reg["cds_end"] == 5200
    assert myc_reg["exons"] == [[1000, 1400]]  # clipped to overlapping [850, 1500)
    assert myc_reg["alt_tss"] == [900]  # basic alt transcript TSS inside [850, 1500)
    # Autocomplete search stays lean without exon arrays
    assert "exons" not in myc

    # Intronic query inside MYC still returns MYC with full tx_start..tx_end and empty exons
    intron_reg = idx.query_region("chr8", 2100, 2600)
    assert [g["symbol"] for g in intron_reg] == ["MYC"]
    assert intron_reg[0]["exons"] == []
    assert intron_reg[0]["tx_start"] == 1000
    assert intron_reg[0]["tx_end"] == 5500

    assert idx.query_region("chr99", 0, 1000) == []


def test_gene_index_v1_backward_compatibility(tmp_path: Path) -> None:
    v1_path = tmp_path / "legacy.genes.tsv.gz"
    with gzip.open(v1_path, "wt", encoding="utf-8") as fh:
        fh.write("#nasca_genes_v1\n")
        fh.write("gene_id\tsymbol\tbiotype\tchrom\ttss\tstrand\tstart\tend\ttranscript_id\n")
        fh.write("ENSG1.1\tMYC\tprotein_coding\tchr8\t1000\t+\t1000\t5000\tENST1.1\n")
    idx = GeneAnnotationIndex(v1_path)
    reg = idx.query_region("chr8", 900, 1500)
    assert len(reg) == 1
    assert reg[0]["symbol"] == "MYC"
    assert reg[0]["tx_start"] == 1000
    assert reg[0]["tx_end"] == 5000
    assert reg[0]["cds_start"] is None
    assert reg[0]["exons"] == []
    assert reg[0]["alt_tss"] == []


def test_cli_build_gene_index(tmp_path: Path) -> None:
    gtf = tmp_path / "sample.gtf.gz"
    _write_sample_gtf_gz(gtf)
    out = tmp_path / "all.genes.tsv.gz"

    runner = CliRunner()
    res = runner.invoke(cli_app, ["build-gene-index", "--gtf", str(gtf), "--out", str(out), "--json"])
    assert res.exit_code == 0, res.output
    payload = json.loads(res.output)
    assert payload["n_genes"] == 6
    assert out.is_file()
