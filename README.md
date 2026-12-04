# ab-panning-rank

**Turn a display-campaign sequencing run into a short list of antibodies worth actually building.**

## What this does, in plain English

Antibody discovery by display works like a very fast, very messy audition. You build a library of millions of antibody variants, put them through several rounds of "panning" where the ones that bind your target get kept, and then you sequence what survived. The output is a pile of sequencing reads — tens of thousands of variants, most of them noise.

The hard part is not the sequencing. It is that four different things can waste your synthesis budget:

1. **Statistical noise.** Test 50,000 clones and thousands will look "enriched" by chance. Without multiple-testing correction you chase ghosts.
2. **Sticky clones.** Some antibodies bind *everything* — the plastic, the beads, the blocking agent. They enrich in every round and every control, and they are worthless.
3. **Sequencing artefacts.** Frameshifts, chimeras, and low-quality reads that translate into proteins that do not exist.
4. **Developability landmines.** A variant can bind beautifully and still be unmakeable: a glycosylation site, a deamidation hotspot, an unpaired cysteine, or a sticky hydrophobic patch.

This pipeline does all four filters in one pass and outputs a ranked, diverse, synthesis-ready lead list.

## Who this is for

| If you are... | This saves you... |
| :--- | :--- |
| An antibody discovery scientist | Ordering genes for clones that were never real binders |
| A protein engineer | Hand-filtering sticky clones out of a spreadsheet |
| A CRO running panning campaigns | Re-running a round because the analysis was wrong |
| A bioinformatics engineer | Rebuilding BH-FDR and liability scanning for the Nth time |

## Why it matters

The difference between "65 real binders" and "1,341 significant hits" is the difference between a synthesis plate you can afford and one you cannot. Naively counting `q < 0.01` gives **1,341**, because it also counts clones that are confidently *depleted* — statistically significant, but enriched in the wrong library. Requiring enrichment **and** significance **and** not-sticky gives the honest **65**.

![Discovery funnel](figures/discovery-funnel.png)

That funnel is the whole argument: 50,000 reads in, 20 defensible leads out, and every filter stage is measurable.

## The pipeline, stage by stage

| Stage | Reads | Kept | Why |
| :--- | ---: | ---: | :--- |
| Paired-end reads | 50,000 | — | Raw input |
| Passed QC trim (Phred ≥20) | 50,000 | 49,250 | Removes low-quality tails |
| Merged pairs (≥20 bp, ≥90% identity) | 49,250 | 48,500 (97.0%) | Reconstructs the amplicon |
| Valid in-frame VHH ORFs | 48,500 | 47,500 | Rejects frameshifts/chimeras |
| Unique clones | 47,500 | 2,500 | Collapses duplicates |
| Enriched (q<0.01, FC>0, not sticky) | 2,500 | **65** | The real binder set |
| Diverse leads selected | 65 | **20** | Pareto + clustering |

## Enrichment: separating real binders from sticky artefacts

![Enrichment volcano](figures/enrichment-volcano.png)

Everything left of centre is *depleted* — statistically significant but going the wrong way. The green cluster on the right is what you actually want. The red crosses are the sticky clones: significant, enriched, and useless because they also enrich in the negative control.

| Class | Count | Meaning |
| :--- | ---: | :--- |
| Total clones | 2,500 | Quantified variants |
| Sticky / parasitic flagged | **25** | Enriched in negative control too |
| Enriched, non-sticky (q<0.01) | **65** | Genuine candidates |
| Depleted but significant (q<0.01) | 1,251 | Significant, wrong direction |

The `1,251` figure is the trap. A pipeline that reports "1,341 significant hits" is technically correct and practically useless. Note the arithmetic closes: `65 + 1,251 + 25 = 1,341`.

## Developability: bind hard is not the same as build reliably

![Developability ranking](figures/developability.png)

Selection deliberately enriches the safe end of the distribution. A lead that binds with a 6.3 log2FC and has an unpaired cysteine is a worse order than one at 5.9 that will express on the first attempt.

| Liability | Motif | Consequence |
| :--- | :--- | :--- |
| N-glycosylation | `N-X-S/T` (X≠P) | Heterogeneous product |
| Deamidation | `NG`, `NS`, `NT` | Stability loss over time |
| Isomerisation | `DG`, `DS` | Potency drift |
| Unpaired cysteine | odd Cys count | Misfolding, aggregation |
| Extreme charge | \|net charge\| at pH 7.4 | Expression / solubility risk |
| Hydrophobic patch | longest run, GRAVY | Aggregation propensity |

## Selecting the final leads

![Pareto frontier](figures/pareto-frontier.png)

Two objectives genuinely conflict: enrichment (does it bind?) and developability (can you make it?). The Pareto frontier is the set where you cannot improve one without hurting the other. Stars are the selected leads — picked from the frontier, then de-duplicated by CDR3 clustering so you are not ordering twelve near-identical variants.

## Clustering had to be fixed to be usable

Real campaigns have 10k–100k unique clones, so clustering cost matters. The original
implementation used classic Wagner-Fischer edit distance in pure Python with a full scan over
every representative:

![Clustering scaling](figures/clustering-scaling.png)

| Data | Clones | Original | Current | Speedup |
| :--- | ---: | ---: | ---: | ---: |
| realistic families | 1,000 | 3.45 s | 0.46 s | **7.4×** |
| realistic families | 2,500 | 20.7 s | 2.74 s | **7.6×** |
| random (worst case) | 2,500 | 77.1 s | 10.4 s | **7.4×** |

Both columns are direct timings of the two implementations **on the same input data**, produced
by `scripts/measure_clustering_speedup.py` — run it to reproduce. An earlier version of this
README claimed 30×; that compared a random-sequence baseline against a family-data result, which
is not a valid ratio. The honest number is **~7.5×**, with identical cluster assignments in
every case (`ids== True`).

Two exact changes, no change in cluster assignments: **Myers' bit-parallel edit distance** (O(len) word ops instead of O(len²) character comparisons, verified bit-identical against the reference DP on 4,000 random pairs) and a **length-bucketed representative scan** so a query only compares against candidates whose length can possibly be within the threshold.

## Architecture

```mermaid
flowchart LR
    R1[R1 FASTQ] --> A[amplicon.py<br/>QC, merge, ORF]
    R2[R2 FASTQ] --> A
    A --> E[enrichment.py<br/>CPM, log2FC,<br/>Fisher + BH-FDR]
    E --> D[developability.py<br/>liability scan]
    D --> P[pareto.py<br/>frontier + clustering]
    P --> L[Ranked leads]
```

## Quickstart

```bash
pip install -e ".[dev]"

ab-rank ingest --r1 data/r1.fq.gz --r2 data/r2.fq.gz --out out/merged.csv
ab-rank score  --counts data/counts.csv --rounds 0 1 2 3 --out out/scored.csv
ab-rank select --scored out/scored.csv --top 20 --out out/leads.csv
```

## Reproducing every number here

```bash
python scripts/generate_benchmark_data.py --out data   # 50k reads + 2,500 clones, seed=42
python scripts/make_figures.py                         # regenerates figures/
python -m pytest -q --cov=src --cov-report=term-missing
```

| Claim | Source |
| :--- | :--- |
| 50,000 → 48,500 merged (97.0%) | `ab-rank ingest` stdout |
| 2,500 clones, 65 enriched, 25 sticky | `ab-rank score` stdout |
| 20 diverse leads | `ab-rank select` stdout |
| ~7.5× clustering speedup | `python scripts/measure_clustering_speedup.py` (both impls, same data) |
| 93% coverage, 21 tests | `pytest --cov=src` |

## Conclusions

**What this demonstrates.** Real contingency-table statistics with Benjamini-Hochberg correction (implemented and unit-tested against a known vector, not imported blind), a negative control used as a first-class signal rather than an afterthought, developability filtering before the order is placed rather than after it fails, and an exact Levenshtein distance fast enough to cluster a real campaign.

**What it is honest about.** The sticky-clone rule is a heuristic — a real campaign has proper blank and bead-only controls that should be fed in explicitly. Developability liabilities here are sequence-pattern proxies; they flag risk, they do not prove a molecule will fail. The `65` enriched clones are only meaningful relative to the diversity of the input library, which this pipeline cannot see.

**What would come next.** Affinity maturation ranking from a second campaign, a real expression-titer model trained on your own wet-lab outcomes, and explicit support for multiple negative controls weighted by their noise structure.

## Limits

- CDR3 boundaries are found by anchored framework motifs; unusual frameworks need the anchors extended.
- Levenshtein clustering is a greedy centroid method — it will miss chains of variants each 1–2 edits apart that span a whole cluster.
- Benchmark data is synthetic; the enrichment structure is injected, so the exact counts here demonstrate the method, not a specific biological result.

## License

MIT
