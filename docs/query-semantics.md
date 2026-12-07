# Query Semantics, Masking, and Normalization

This guide details how Nasca maps raw DNA sequences or genomic BED intervals to 5′-anchored stranded *k*-mers, applies masking and filtering, attaches paired input controls, and computes normalized enrichment metrics.

## Table of Contents

- [5′-Anchored Strand Geometry](#5-anchored-strand-geometry)
- [Input Modes and BED Flank Extension](#input-modes-and-bed-flank-extension)
- [Within-Locus Deduplication (`query` vs. `profile`)](#within-locus-deduplication-query-vs-profile)
- [Masking and Filtering Pipeline](#masking-and-filtering-pipeline)
- [Normalization and Paired-Input Enrichment](#normalization-and-paired-input-enrichment)
- [Paired-Control Row Semantics](#paired-control-row-semantics)
- [Sparsity and `aggregate_by` Semantics](#sparsity-and-aggregate_by-semantics)

---

## 5′-Anchored Strand Geometry

Nasca indexes the exact first $k$ bases (`insert[0..k]`, default $k = 20$) from the 5′ end of each sense-oriented nascent RNA read without canonicalizing reverse complements. Position `0` of every indexed *k*-mer is therefore the exact transcription start site (TSS) nucleotide on its native strand.

When querying a DNA sequence `seq` of length $L$:
- **`+` strand initiation at 0-based position `p`** matches the forward *k*-mer `seq[p : p + k]` (requiring `p + k <= L`).
- **`−` strand initiation at 0-based position `p`** matches the reverse-complement *k*-mer `revcomp(seq[p - k + 1 : p + 1])` (requiring `p >= k - 1`).

---

## Input Modes and BED Flank Extension

Nasca supports three mutually exclusive local query locus sources, plus a fourth hosted-genome BED mode when querying a remote `nasca serve` instance (`NascaDB("https://...")`, `RemoteNascaDB`, `nasca query`/`profile --remote`, or `nasca-client query`/`profile`):

1. **Raw sequences (`sequences=` / `--seq`):** Single string, list of sequences, or list of `(locus_id, sequence)` tuples. Works on arbitrary non-reference sequences (alleles, viral elements, synthetic promoters, divergent strains) without a genome FASTA. Valid initiation spans cover `0..(L - k + 1)` on `+` and `(k - 1)..L` on `−`.
2. **Raw FASTA (`fasta=` / `--fasta` without `bed=`):** Streams plain or `.fa.gz` FASTA records directly as raw sequences.
3. **BED + Reference FASTA (`bed=` + `fasta=`):** Supports 3+ column `.bed` / `.bed.gz` files (ignoring `track`/`browser` header lines and comment lines; duplicate or missing BED names are automatically disambiguated).
   - **Flank extension:** To detect initiation up to the exact boundaries of `[start, end)`, Nasca fetches `[max(0, start - (k - 1)), min(chrom_len, end + (k - 1)))` from the FASTA:
     - `+` strand initiation evaluates every position $p \in [\text{start}, \text{end})$ whose downstream *k*-mer fits inside the contig (`p + k <= chrom_len`).
     - `−` strand initiation evaluates every position $p \in [\text{start}, \text{end})$ whose upstream *k*-mer fits inside the contig (`p >= k - 1`).
   - **Strandedness (`stranded=` / `--stranded`):** By default (`stranded=False`), BED queries score **both** `+` and `−` strands to capture divergent transcription. With `stranded=True`, BED records with `+` in column 6 score only `+`, records with `-` score only `−`, and records with `.` (or missing column 6) still score both strands.
   - **FASTA access paths (local):** Plain FASTAs with a `.fai` index use random access + batched mappability; `.fa.gz` and unindexed plain FASTAs stream directly in Rust (`extract_bed_loci_from_fasta`).
   - **Remote `bed=` + local `fasta=`:** When targeting a remote server without a local `.nmap` sidecar, `RemoteNascaDB` extracts flanked BED sequences locally in pure Python (`nasca_client.loci_io.extract_bed_columnar_local`)—supporting `.fai` random access as well as streaming `.fa.gz` and unindexed FASTAs with identical flank extension, BED name disambiguation, and `stranded=` semantics—and uploads a zstd-compressed columnar `prepared_loci` payload. Supplying a local `mappability=` `.nmap` file with remote `bed=` + `fasta=` delegates to `nasca.fasta.prepare_loci_from_bed` (requiring the full `nasca` package / `nasca._core`; pure-Python `nasca-client` raises `NascaValidationError`) and uploads the masked `prepared_loci` buffers.
4. **Remote BED + Hosted Reference Genome (`bed=` + `genome=` / `--bed` + `--genome`, remote servers only):** Parses `.bed` / `.bed.gz` locally (`nasca_client.loci_io.parse_bed_file`) and sends only the interval list (direct HTTP callers may pass `bed_intervals` or `bed_text`) plus the server-hosted `genome` ID—no local reference FASTA or `.nmap` download is required.
   - **Server-side extraction:** `HostedGenomeIndex` (`python/nasca/fasta.py`) slices the exact same `[max(0, start - (k - 1)), min(chrom_len, end + (k - 1)))` flanked windows from a pre-indexed uncompressed `.fa` + `.fai` and applies identical `stranded=` and `mask_softmasked=` rules.
   - **Hosted mappability (`use_mappability=` / `--use-mappability` / `--no-mappability`):** Defaults to **enabled** (`use_mappability=None`) whenever the hosted genome has a configured `.nmap` sidecar; pass `use_mappability=False` (`--no-mappability`) to disable it. Passing `use_mappability=True` (`--use-mappability`) against a hosted genome without `.nmap` fails with HTTP `422` (`NascaValidationError`). Passing `genome=` or `use_mappability=` to a local `NascaDB` raises `ValueError`.

---

## Within-Locus Deduplication (`query` vs. `profile`)

- **Aggregate scoring (`NascaDB.query` / `nasca query`):**
  - Identical *k*-mers appearing multiple times within the same `(locus, strand)` are **deduplicated** so a tandem repeat appearing $m$ times inside one peak is counted **once**, not $m$ times.
  - `total_counts` sums over the **deduplicated union** of `+` and `−` unique *k*-mers in the locus, preventing double-counting of palindromic *k*-mers across strands.
  - Per-locus diagnostics in `res.var` (`n_kmers_total`, `n_kmers_masked`, `n_kmers_hit_any`) count unique *k*-mers in the locus and always satisfy:
    - `n_kmers_masked <= n_kmers_total`
    - `n_kmers_hit_any <= n_kmers_total - n_kmers_masked`
- **1-bp profiling (`NascaDB.profile` / `nasca profile`):**
  - Reports every position `pos` with non-zero counts along the locus, alongside `locus_multiplicity_plus`, `locus_multiplicity_minus`, `is_masked_plus`, and `is_masked_minus`, making tandem repeats and masked bases explicit at single-base resolution.

---

## Masking and Filtering Pipeline

All query-time filters are evaluated over the **complete cross-chunk posting list** for each *k*-mer, guaranteeing **byte-identical results before and after `nasca compact`**.

### Sequence-Level Masks (Before Lookup)

1. **Invalid bases & homopolymers (always active):** Any *k*-mer containing non-ACGT bases (`N`, non-ASCII) or consisting of a single repeated base (`A*k`, `C*k`, `G*k`, `T*k`) is excluded.
2. **Genome mappability (`mappability=` / `--mappability <.nmap>` for BED + FASTA, or `use_mappability=` / `--use-mappability` / `--no-mappability` for remote BED + hosted `genome=`):** Masks any `(contig, pos, strand)` whose *k*-mer occurs more than once anywhere on either strand of the reference genome. Fails fast if the `.nmap` `k` or contig table does not match the FASTA. For remote hosted genomes, mappability masking defaults to ON whenever a `.nmap` sidecar is configured for that genome (and requesting `use_mappability=True` when none is configured returns HTTP `422`).
3. **Soft-masked bases (`mask_softmasked=True` / `--mask-softmasked`):** Masks any *k*-mer window overlapping a lowercase (`a`/`c`/`g`/`t`) base in the input sequence or FASTA.
4. **Low-complexity DUST (`mask_low_complexity=True` / `--mask-low-complexity`):** Masks *k*-mers whose NCBI DUST triplet complexity score exceeds `dust_threshold` (default `2.0`).

### Corpus-Level Filters (During Lookup)

| Option | Default | Scope & Behavior |
|---|---|---|
| `min_run_count` | `1` | Per-`(k-mer, library)` cutoff: postings with `count < min_run_count` are ignored independently in each library (e.g., `2` suppresses singletons). |
| `max_runs_fraction` | `None` | Evaluated **strictly over matched signal libraries** (excluding linked control libraries). Any *k*-mer present (with `count >= min_run_count`) in strictly more than `max_runs_fraction * n_signal_libraries` signal runs is **masked globally** across both signal and paired control libraries in that query. |
| `max_kmer_cpm` | `None` | Evaluated **strictly over matched signal libraries**. Any *k*-mer whose per-library CPM exceeds `max_kmer_cpm` in any matched signal run is **masked globally** across both signal and paired control libraries. |

> **Why signal-only evaluation matters:** Paired control libraries (`csRNA-seq_input`, `GRO-cap_TAP-minus`, `PRO-cap_TAP-minus`) contain abundant uncapped RNAs (miRNAs, tRNA/rRNA fragments). Evaluating ubiquity or high-CPM thresholds on input controls would strip out the exact background signal that paired controls are meant to subtract.

---

## Normalization and Paired-Input Enrichment

For each library, CPM uses `library_qc.effective_reads` (which equals `kept_reads` for non-UMI libraries, and equals the post-UMI-deduplication molecule sum across all surviving *k*-mers when `umi_len > 0` or `umi_3p_len > 0`; if `effective_reads == 0`, CPM is `0.0`):

$$\text{CPM} = \frac{\text{count}}{\text{effective\_reads}} \times 10^6$$

Computed independently for `plus`, `minus`, and `total` (and for `input_plus`, `input_minus`, `input` when paired controls are attached).

Whenever `include_input=True` and at least one matched library has an active `paired_control_library_id`, Nasca computes strand-specific (`plus_*`, `minus_*`) and combined paired enrichment metrics (`float32` CSR matrices):

$$\text{net\_cpm} = \max\left(0.0,\; \text{CPM}_{\text{signal}} - \text{CPM}_{\text{input}}\right)$$

$$\text{log2fc\_over\_input} = \log_2\left(\frac{\text{CPM}_{\text{signal}} + p}{\text{CPM}_{\text{input}} + p}\right)$$

where $p = \text{pseudocount}$ (default `0.5` CPM; must be finite and `> 0`). In tabular exports (`to_polars()`, `to_pandas()`), paired columns are `null` for any matched signal library that lacks a linked control.

---

## Paired-Control Row Semantics

- **`include_input=True` (default):**
  - Linked control libraries are automatically fetched (even if excluded by `--where assay_type=csRNA-seq`) and attached as sibling columns/layers on their paired signal library's row.
  - Controls actively attached to another matched library are **not duplicated** as standalone observation rows.
  - Orphan controls (matched by `--where` and not linked to any matched signal library) remain standalone rows with `has_paired_input=False`.
- **`include_input=False` (`--no-include-input`):**
  - No control libraries are auto-attached; every library matching `--where` is returned as a standalone row.

---

## Sparsity and `aggregate_by` Semantics

- **Sparse matrices (`QueryResult`, `AnnData`):** All count, CPM, and enrichment matrices are stored as `scipy.sparse.csr_matrix` (`(n_obs, n_loci)`), keeping peak RAM low even at tens of thousands of loci across hundreds or thousands of libraries.
- **Tabular exports (`to_polars()`, `to_pandas()`, `.parquet`/`.tsv`/`.csv`):**
  - Default `dense=False` emits only rows where `total_count > 0` (or `input_total_count > 0` when paired).
  - Pass `dense=True` (`--dense`) to emit all `n_obs * n_loci` rows including zeros.
- **Zero-aware grouping (`QueryResult.aggregate_by`):**
  - Never compute group means or medians directly over a sparse `to_polars(dense=False)` table—omitted zero-count libraries would bias the denominator and median upward.
  - Use `res.aggregate_by(columns=[...], metric="cpm", agg="mean" | "median" | "sum" | "max")`, which includes all implicit structural zeros across every eligible library in each group (`n_libraries`).
