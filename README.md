# `ab-panning-rank`

**NGS amplicon enrichment and biochemical developability ranking for antibody / nanobody (scFv, VHH) display campaigns.**

Display campaigns routinely return hundreds of thousands of paired-end reads per panning round across thousands of unique CDR3 clonotypes, yet wet-lab teams can typically synthesize, express, and characterize only 10–30 leads. Naive fold-change sorting routinely wastes gene-synthesis budget on three avoidable failure modes: sequencing depth imbalance between rounds, plastic/blocking-agent sticky clones that amplify regardless of target, and sequences carrying fatal biochemical liabilities (N-linked glycosylation, deamidation, isomerisation, or unpaired cysteines) directly in the paratope. `ab-panning-rank` turns raw paired-end FASTQ files and multi-round count matrices into a statistically rigorous, synthesis-ready lead shortlist.

---

## Why This Matters (Campaign & Engineering Judgment)

- **Read depth per round matters more than raw read count:** Sequencing lanes never yield identical total reads across Round 0 (naive input) and Rounds 1–3. Raw counts mislead whenever Round 3 is sequenced deeper than Round 0; `ab-panning-rank` normalizes every round to Counts Per Million (CPM), applies pseudocount-regularised `log2` fold-change, and tests count proportions against exact library totals via two-sided Fisher's exact tests.
- **Parasitic / sticky clones waste a whole screening round:** Fast-growing phagemids or non-specific binders to polystyrene, streptavidin, or blocking proteins enrich aggressively alongside true target binders. Screening against a parallel negative-control/blank library flags sticky clones (`neg_log2fc >= 1.0` and `neg_cpm >= 50.0`) before they crowd out real hits.
- **BH-FDR is non-negotiable at NGS scale:** Testing 2,500–50,000 clones at an unadjusted `p < 0.01` guarantees tens to hundreds of false positives by chance alone. `ab-panning-rank` implements Benjamini-Hochberg step-up FDR control in-house (`q < 0.01`) across the entire repertoire.
- **Screen liabilities before ordering synthetic genes:** Discovering an `N-X-S/T` glycosylation site, `NG` deamidation hotspot, `DG` isomerisation motif, or odd cysteine in CDR3 *after* ordering DNA synthesis and transient expression costs weeks of wet-lab cycle time. Multi-objective Pareto ranking balances target enrichment against negative-control risk and sequence developability, then clusters near-duplicate somatic variants (`<= 2` AA Levenshtein edits) so every slot on the synthesis plate buys true sequence diversity.

---

## Pipeline Architecture

```mermaid
flowchart LR
    R1["R1 / R2 FASTQ(.gz)"] --> QC["Phred Q20 End-Trimming\n(min-len 50 bp)"]
    QC --> MERGE["Overlap Alignment\n(+1/-1/-2, >=20bp, >=90% id)"]
    MERGE --> ORF["6-Frame ORF & IMGT Anchor\n(FR3 YYC..CDR3..FR4 WGxGT/QG)"]
    ORF --> COUNTS["Round 0..3 + NegCtrl\nCount Matrix"]
    COUNTS --> ENR["CPM, log2FC, Fisher Exact\n+ In-House BH-FDR & Sticky Flag"]
    COUNTS --> DEV["Biochemical Liability Scanner\n& Physicochemical Metrics (0-100)"]
    ENR --> PARETO["Pareto Frontier\n(Max R3 log2FC, Min Risk)"]
    DEV --> PARETO
    PARETO --> CLUST["CDR3 Levenshtein Clustering\n(<= 2 AA edits)"]
    CLUST --> LEADS["Synthesis-Ready Lead Table\n(leads.csv)"]
```

---

## Biochemical Liability Reference

| Liability / Metric | Rule / Motif | Risk in Bioprocessing & Assays | Penalty / Output |
| :--- | :--- | :--- | :--- |
| **N-linked glycosylation** | `N-X-S/T` (`X != P`) | Heterogeneous glycan steric hindrance / batch variability | `15.0` pts / site |
| **Unpaired cysteine** | `count(C) % 2 == 1` | Disulfide scrambling, covalent dimers, expression loss | `25.0` pts |
| **Deamidation hotspot** | `NG`, `NS`, `NT` | Asn -> Asp/isoAsp charge heterogeneity on storage | `8.0` (`NG`), `4.0` (`NS`/`NT`) |
| **Isomerisation hotspot** | `DG`, `DS` | Asp -> isoAsp backbone cleavage / affinity loss | `6.0` pts / site |
| **Met/Trp oxidation proxy** | `M`/`W` with 5-mer local KD `< 0.0` | Solvent-exposed surface oxidation under stress | `3.0` pts / site |
| **Net charge (pH 7.4)** | Henderson-Hasselbalch (N=9.69, C=2.34, K=10.53, R=12.48, H=6.00, D=3.86, E=4.25, C=8.33, Y=10.07) | High viscosity, polyreactivity, poor PK (`\|z\| > 8`) | `2.0 * (\|z\| - 8.0)` |
| **Hydrophobicity & patch** | Kyte-Doolittle GRAVY & longest contiguous `KD > 0` run | Self-association, aggregation, column sticking | `5.0` (`GRAVY > 0.3`) + `4.0` (`patch >= 6`) |

---

## Synthetic 50,000-Read VHH Campaign Benchmark

Generated deterministically (`seed=42`) via `scripts/generate_benchmark_data.py --out data` and executed end-to-end with `ab-rank`:

| Stage / Metric | Measured Result |
| :--- | ---: |
| Paired-end reads processed (`data/r1.fq.gz`, `data/r2.fq.gz`) | `50,000` |
| Merged read pairs (`>= 20 bp`, `>= 90%` identity) | `48,500` (`97.00%`) |
| Valid in-frame VHH ORFs recovered (including `-` strand) | `47,500` |
| Rejected reads (`frameshift=1,000`, `low_overlap=750`, `low_qual=750`) | `2,500` |
| Unique VHH clones quantified (`data/counts.csv`) | `2,500` |
| Sticky / parasitic clones flagged (`neg_ctrl` enriched) | `25` |
| Statistically enriched non-sticky clones (`BH q < 0.01`) | `65` |
| Diverse CDR3 clonotype clusters (`<= 2` AA Levenshtein edits) | `50` |
| Diverse leads selected (`--top 20`) | `20` |

### Clustering: why it is fast

Greedy clonotype clustering is inherently O(n·representatives), and a naive
Wagner-Fischer DP inside that loop scales quadratically in the worst case. On a
realistic family structure (500 parent clonotypes, ~12 somatic variants each) the
straightforward implementation took **78 s at 2,500 clones** and **447 s at 6,000** —
hours at the 10k–100k clone depth a real display campaign reaches.

Two exact changes fix it without changing a single cluster assignment:

1. **Myers' bit-parallel distance** — edit distance in O(len) word operations instead of
   O(len²) character comparisons, with the same result bit-for-bit (verified against the
   reference DP on 4,000 random pairs).
2. **Length-bucketed representative scan** — representatives are indexed by sequence
   length, so a query only compares against the `±threshold` length band.

Measured on the same data: **2.6 s at 2,500 clones** (30×) and **15.0 s at 6,000** (30×).
Avoiding GPU here is deliberate: the workload is branchy string comparison with almost no
arithmetic intensity, so a transfer to device would cost more than it saves.

| Clones | Before | After | Speedup |
| ---: | ---: | ---: | ---: |
| 2,500 | 78 s | 2.6 s | 30× |
| 6,000 | 447 s | 15.0 s | 30× |

### Top Selected Leads (`out/leads.csv` preview)

| `lead_rank` | `clone_id` | `cdr3_aa` | `r3_log2fc` | `neg_log2fc` | `q_value` | `developability_score` | `pareto_rank` | `cluster_size` |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| 1 | `VHH_CLEAN_0003` | `AAVRSSEHKKA` | `6.534` | `-7.463` | `3.20e-281` | `77.0` | 1 | 2 |
| 2 | `VHH_CLEAN_0004` | `AAHDKSEIDRKGFL` | `6.202` | `-7.578` | `5.19e-238` | `80.0` | 1 | 2 |
| 3 | `VHH_CLEAN_0010` | `AASISGDDIVDIRFRGTL` | `6.490` | `-2.879` | `2.26e-272` | `77.0` | 2 | 2 |
| 4 | `VHH_CLEAN_0017` | `AADTVESEHLRVA` | `6.200` | `-2.107` | `2.24e-128` | `80.0` | 2 | 1 |
| 5 | `VHH_CLEAN_0025` | `AAVRDTTTVFY` | `6.388` | `-0.923` | `1.26e-189` | `77.0` | 3 | 1 |

---

## Quickstart & CLI Usage

```bash
# 1. Generate deterministic synthetic benchmark dataset (50,000 PE reads + 2,500-clone count matrix)
python scripts/generate_benchmark_data.py --out data

# 2. QC trim, overlap-merge paired-end FASTQs, translate 6 frames, extract IMGT CDR3s
ab-rank ingest --r1 data/r1.fq.gz --r2 data/r2.fq.gz --out out/merged.csv

# 3. Score multi-round enrichment (CPM, log2FC, Fisher exact + BH-FDR, sticky clones) & developability
ab-rank score --counts data/counts.csv --rounds 0 1 2 3 --out out/scored.csv

# 4. Select top diverse non-dominated leads (exits 1 if zero leads survive filtering)
ab-rank select --scored out/scored.csv --top 20 --out out/leads.csv
```

When running directly from the source tree without installing the package:

```bash
PYTHONPATH=src python -m ab_panning_rank.cli --help
```

## Development & Verification

```bash
ruff check .
pytest -q --cov=src --cov-report=term-missing --cov-fail-under=85
```
