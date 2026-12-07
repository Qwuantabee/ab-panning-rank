# ab-panning-rank

Amplicon quality control, differential enrichment scoring, sequence-liability developability screening, and multi-objective Pareto lead selection for display-panning NGS campaigns.

## Overview

Phage and yeast display panning campaigns generate paired-end amplicon reads across successive selection rounds. Identifying synthesis-ready antibody or nanobody (VHH) candidates requires separating genuine target-driven enrichment from four recurring confounders: sequencing and frameshift artefacts, multiple-testing false positives, nonspecific (sticky/parasitic) binders that enrich in blank controls, and sequence-level biochemical liabilities.

`ab-panning-rank` implements a reproducible command-line pipeline covering read merging, ORF/CDR3 extraction, contingency-table enrichment testing with negative-control filtering, physicochemical liability scanning, and Pareto-ranked clonotype clustering. All figures and counts below are generated deterministically from the repository's synthetic VHH benchmark (`seed=42`, `50,000` paired-end reads and `2,500` quantified clonotypes across rounds `0–3` plus a negative-control library).

## Amplicon Ingestion and Attrition

Paired-end reads are quality-trimmed at Phred Q20 (`min_length=50 bp`), merged via gapless k-mer seeding with semi-global overlap alignment fallback (`+1` match, `-1` mismatch, `-2` gap; `min_overlap=20 bp`, `min_identity=0.90`), translated across all six reading frames, and filtered for stop-free VHH/scFv ORFs carrying conserved IMGT FR3 (`[YFH][YFC]C`) and FR4 (`WG[A-Z](?:GT|QG)`) boundary motifs.

![Amplicon QC and clone selection attrition funnel](figures/discovery-funnel.png)

| Stage | Input | Retained | Retention | Filter Criterion |
| :--- | ---: | ---: | ---: | :--- |
| Paired-end reads | 50,000 | 50,000 | 100.0% | Raw `2 × 240 bp` FASTQ pairs |
| Quality trimming | 50,000 | 49,250 | 98.5% | Phred ≥ 20 end trim, length ≥ 50 bp |
| Overlap merging | 49,250 | 48,500 | 97.0% | Overlap ≥ 20 bp, identity ≥ 90% |
| In-frame VHH ORFs | 48,500 | 47,500 | 95.0% | 6-frame translation, intact FR3/FR4 anchors |
| Unique CDR3 clonotypes | 47,500 | 2,500 | — | Collapsed by CDR3 amino-acid sequence (19.0× mean depth) |
| Enriched, non-sticky | 2,500 | 65 | 2.6% | BH `q < 0.01`, Round 3 `log2FC > 0`, not sticky |
| CDR3 families (`d ≤ 2`) | 65 | 50 | 2.0% | Greedy-centroid Levenshtein clustering |
| Selected Pareto leads | 50 | 20 | 0.8% | Top 20 non-dominated / peeled cluster representatives |

## Differential Enrichment and Negative-Control Filtering

Read counts are normalized to counts per million (CPM) per library. Fold changes are computed as `log2((CPM_target + 1) / (CPM_round0 + 1))`. Statistical significance between the final round (`Round 3`) and baseline (`Round 0`) is evaluated per clone via a two-sided Fisher's exact test on the `2 × 2` library contingency table, followed by an in-house step-up Benjamini-Hochberg FDR adjustment.

Two-sided testing flags both enrichment and depletion. In this campaign, `1,341` of `2,500` clones pass `q < 0.01`, of which `1,251` are depleted (`log2FC ≤ 0`) and `25` enrich in the negative control (`neg_log2fc ≥ 1.0` and `neg_cpm ≥ 50.0`). Requiring positive directionality and negative-control specificity isolates `65` target-specific candidates (`65 + 1,251 + 25 = 1,341`).

![Enrichment volcano and negative-control specificity](figures/enrichment-volcano.png)

| Classification | Count | Fraction | Definition |
| :--- | ---: | ---: | :--- |
| Quantified clonotypes | 2,500 | 100.0% | All clones in count matrix |
| Not significant | 1,159 | 46.4% | BH `q ≥ 0.01` |
| Significantly depleted | 1,251 | 50.0% | BH `q < 0.01`, `r3_log2fc ≤ 0`, not sticky |
| Sticky / parasitic | 25 | 1.0% | `neg_log2fc ≥ 1.0` and `neg_cpm ≥ 50.0` |
| Enriched, target-specific | 65 | 2.6% | BH `q < 0.01`, `r3_log2fc > 0`, not sticky |

## Developability Liability Screening

Each clone sequence is evaluated for seven sequence-based biophysical risk factors, scored on a `0–100` scale by subtracting additive risk penalties from `100`:

| Liability | Detection Rule | Penalty | Biophysical Risk |
| :--- | :--- | ---: | :--- |
| Unpaired cysteine | Odd total Cys count | −25 pt | Intermolecular disulfide scrambling, aggregation |
| N-glycosylation | `N-X-S/T` (`X ≠ P`) | −15 pt / site | Product heterogeneity in eukaryotic expression |
| Deamidation | `NG` (−8 pt), `NS`/`NT` (−4 pt) | −4 to −8 pt / site | Chemical degradation, charge heterogeneity |
| Asp isomerisation | `DG`, `DS` | −6 pt / site | Conformational instability, potency loss |
| Exposed oxidation | `M`/`W` in 5-aa window with mean Kyte-Doolittle `< 0` | −3 pt / site | Oxidative loss of binding or stability |
| Hydrophobicity | `GRAVY > 0.3` (−5 pt), contiguous KD `> 0` run ≥ 6 (−4 pt) | up to −9 pt | Self-association and poor solubility |
| Extreme net charge | Henderson-Hasselbalch `|z| > 8.0` at pH 7.4 | −2 pt / unit | Viscosity, polyspecificity, expression yield |

Because the synthetic camelid VHH scaffold carries constant framework motifs (capping clean full-length sequences at score `80.0`), candidate discrimination occurs primarily across CDR3 liabilities. Across the `65` enriched non-sticky clones, Pareto selection reduces CDR3 liability prevalence from `46.7%` (`21/45`) in non-selected enriched clones to `5.0%` (`1/20`) in selected leads, increasing mean full-VHH developability score from `71.5` to `77.5`.

![CDR3 liability prevalence and developability score distribution](figures/developability.png)

## Multi-Objective Pareto Selection and Clonotype Clustering

Target enrichment and biochemical risk are optimized jointly without collapsing them into arbitrary linear weights. Candidates passing significance and specificity filters are ordered by iterative `O(n log n)` Pareto frontier peeling, maximizing Round 3 `log2FC` while minimizing `combined_risk = max(0, neg_log2fc) * 10 + liability_penalty`.

To prevent redundant variants from occupying multiple synthesis slots, ranked candidates undergo greedy-centroid CDR3 Levenshtein clustering (`edit distance ≤ 2`). Only the highest-ranked representative of each cluster is retained. In the benchmark campaign, clustering collapses `65` enriched clones into `50` unique CDR3 families (removing `15` somatic variants, including `2` variants on Pareto shells `6–7`) and selects `20` distinct leads across Pareto shells `1–14`.

![Pareto frontier and iterative shell peeling](figures/pareto-frontier.png)

## Clustering Performance

Naive greedy-centroid clustering using pure-Python Wagner-Fischer dynamic programming and an unbucketed scan over all representatives scales poorly on larger repertoires. The implementation in `ab_panning_rank/pareto.py` applies three exact optimizations that preserve cluster assignments identically:

1. **Myers' bit-parallel edit distance** (`O(len)` word operations for sequences up to 63 residues, with Wagner-Fischer fallback for longer sequences).
2. **Character-histogram lower bound** rejecting dissimilar pairs in `O(alphabet)` prior to running edit distance.
3. **Length-bucketed representative indexing**, scanning only representatives within `[len - threshold, len + threshold]`.

Both implementations are timed directly on identical inputs by `scripts/measure_clustering_speedup.py`, asserting exact equivalence of cluster IDs and representative flags (`ids == True`) at every size. Across realistic family-structured repertoires and uniform random worst-case sets, the measured speedup is **~7.4×** (note: an earlier draft reported `30×` due to comparing a random-sequence baseline against family-structured timings; the table and figure below reflect strictly matched inputs).

![Clustering runtime scaling and measured speedup](figures/clustering-scaling.png)

| Workload | Clones | Representatives | Original (s) | Current (s) | Speedup | Identical IDs |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Realistic families | 1,000 | 271 | 3.45 | 0.46 | 7.4× | `True` |
| Realistic families | 2,500 | 667 | 20.70 | 2.74 | 7.6× | `True` |
| Random (worst case) | 2,500 | 2,500 | 77.10 | 10.40 | 7.4× | `True` |

*Exact wall-clock times vary slightly with host CPU load; the speedup ratio remains consistent (~7–8×) across repeated runs of `scripts/measure_clustering_speedup.py`.*

## Architecture

```mermaid
flowchart LR
    R1[R1 FASTQ] --> A[amplicon.py<br/>Q20 trim, overlap merge,<br/>6-frame ORF & CDR3]
    R2[R2 FASTQ] --> A
    A --> E[enrichment.py<br/>CPM, log2FC, Fisher exact,<br/>BH-FDR, sticky flag]
    E --> D[developability.py<br/>Motif liabilities, charge,<br/>GRAVY, 0-100 score]
    D --> P[pareto.py<br/>Pareto shell peeling &<br/>Myers CDR3 clustering]
    P --> L[Ranked lead table]
```

## Quickstart

```bash
pip install -e ".[dev]"

ab-rank ingest --r1 data/r1.fq.gz --r2 data/r2.fq.gz --out out/merged.csv
ab-rank score  --counts data/counts.csv --rounds 0 1 2 3 --out out/scored.csv
ab-rank select --scored out/scored.csv --top 20 --out out/leads.csv
```

## Reproducibility

```bash
# Regenerate synthetic benchmark FASTQ files and round count matrix (seed=42)
python scripts/generate_benchmark_data.py --out data

# Regenerate all five 300 DPI figures in figures/
python scripts/make_figures.py

# Re-run matched-input clustering benchmark (Wagner-Fischer vs Myers + length buckets)
python scripts/measure_clustering_speedup.py

# Run full test suite with coverage (21 tests, 93% coverage)
python -m pytest -q --cov=src --cov-report=term-missing
```

## Scope and Limitations

- **Synthetic benchmark data.** The included FASTQ reads and count matrix (`seed=42`) use injected enrichment trajectories, somatic variants, liabilities, and sticky clones to validate the statistical and algorithmic pipeline; observed counts illustrate method behavior rather than wet-lab recovery rates.
- **Negative-control heuristic.** Sticky-clone flagging relies on fixed thresholds (`neg_log2fc ≥ 1.0`, `neg_cpm ≥ 50.0`) against a single negative-control library rather than a variance-stabilized generalized linear model across replicated blank/bead controls.
- **Sequence-only developability proxies.** Liability penalties capture primary-sequence motifs and linear hydropathy/charge heuristics; they do not incorporate 3D surface exposure, structural aggregation patches, or empirical expression-titer models.
- **Framework anchor assumptions.** CDR3 extraction depends on conserved IMGT FR3 and FR4 anchor motifs (with single-substitution and upstream-Cys fallbacks); non-canonical frameworks require extending the anchor patterns in `amplicon.py`.
- **Greedy-centroid clustering.** Centroid assignment depends on priority order and can split elongated chains of variants that each differ by `1–2` edits from neighbors while exceeding radius `d = 2` from the initial centroid.

## License

MIT
