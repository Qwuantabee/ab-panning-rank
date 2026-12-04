"""Generate README figures for ab-panning-rank from real repo output (seed=42)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ab_panning_rank.amplicon import ingest_paired_fastq  # noqa: E402
from ab_panning_rank.developability import score_developability_df  # noqa: E402
from ab_panning_rank.enrichment import score_enrichment  # noqa: E402
from ab_panning_rank.pareto import cluster_cdr3_levenshtein, select_leads  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- pipeline numbers
t0 = time.time()
_reads, summary = ingest_paired_fastq(ROOT / "data" / "r1.fq.gz", ROOT / "data" / "r2.fq.gz")
counts = pd.read_csv(ROOT / "data" / "counts.csv")
scored = score_enrichment(counts)
seq_col = "aa_seq" if "aa_seq" in scored.columns else "cdr3_aa"
scored = score_developability_df(scored, seq_col=seq_col)
leads = select_leads(scored, cdr3_col="cdr3_aa")

print("leads:", len(leads), "| scored:", len(scored), "| ingest:", summary.model_dump())

# ---------------------------------------------------------------- 1. funnel
stages, values = [], []
for label, val in [
    ("Paired-end reads", summary.total_pairs),
    ("Passed QC trim", summary.passed_trim),
    ("Merged pairs", summary.merged_pairs),
    ("Valid VHH ORFs", summary.valid_orf_reads),
    ("Unique clones", summary.unique_clones),
    ("Enriched (q<0.01)", int(scored.get("is_significant", pd.Series(dtype=bool)).sum())),
    ("Diverse leads", len(leads)),
]:
    stages.append(label)
    values.append(int(val))

fig, ax = plt.subplots(figsize=(7.4, 3.4))
colors = plt.cm.Blues(np.linspace(0.85, 0.35, len(values)))
bars = ax.barh(range(len(stages))[::-1], values, color=colors, height=0.68)
ax.set_yticks(range(len(stages))[::-1])
ax.set_yticklabels(stages, fontsize=8)
ax.set_xscale("log")
ax.set_xlabel("Count (log scale)")
ax.set_title("Discovery funnel: 50,000 reads → ranked lead candidates", fontsize=9)
for b, v in zip(bars, values, strict=True):
    ax.text(v * 1.15, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=7.5)
ax.set_xlim(right=max(values) * 6)
fig.tight_layout()
fig.savefig(FIG / "discovery-funnel.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 2. enrichment volcano
fc_col = next(
    (c for c in sorted(scored.columns) if c.endswith("_log2fc") and c.startswith("r3")), None
)
q_col = "q_value" if "q_value" in scored.columns else None
if fc_col and q_col:
    fc = scored[fc_col].astype(float)
    q = scored[q_col].astype(float).clip(lower=1e-300)
    neglogq = -np.log10(q)
    sig = q < 0.01
    sticky = scored.get("is_sticky", pd.Series(False, index=scored.index)).astype(bool)
    enriched = sig & (fc > 0) & ~sticky
    depleted = sig & (fc <= 0) & ~sticky

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ax.scatter(fc[~sig], neglogq[~sig], s=6, c="#b0bec5", alpha=0.5, label="not significant")
    ax.scatter(fc[depleted], neglogq[depleted], s=8, c="#546e7a", alpha=0.6,
               label=f"depleted q<0.01 (n={int(depleted.sum())})")
    ax.scatter(fc[enriched], neglogq[enriched], s=16, c="#2e7d32", alpha=0.85,
               label=f"enriched q<0.01 (n={int(enriched.sum())})")
    ax.scatter(fc[sig & sticky], neglogq[sig & sticky], s=18, c="#c62828", alpha=0.9, marker="x",
               label=f"sticky/parasitic (n={int((sig & sticky).sum())})")
    ax.axhline(-np.log10(0.01), color="#555", lw=0.8, ls="--")
    ax.set_xlabel(f"{fc_col} (log2 fold-change vs round 0)")
    ax.set_ylabel("-log10(q), BH-adjusted")
    ax.set_title("Enrichment volcano: real binders vs sticky artefacts", fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "enrichment-volcano.png", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- 3. developability
dev_col = "developability_score" if "developability_score" in scored.columns else None
if dev_col:
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    ax.hist(scored[dev_col].dropna(), bins=25, color="#1565c0", alpha=0.8)
    if len(leads) and dev_col in leads.columns:
        ax.hist(leads[dev_col].dropna(), bins=12, color="#f9a825", alpha=0.9,
                label=f"selected leads (n={len(leads)})")
        ax.legend(frameon=False, fontsize=8)
    ax.set_xlabel("Developability score (0-100, higher = safer to make)")
    ax.set_ylabel("Clone count")
    ax.set_title("Developability: selection enriches the safe end", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "developability.png", bbox_inches="tight")
    plt.close(fig)

# ---------------------------------------------------------------- 4. clustering speedup
aas = "ACDEFGHIKLMNPQRSTVWY"
rng = np.random.default_rng(0)
parents = ["".join(rng.choice(list(aas), size=14)) for _ in range(220)]
seqs = ["" .join(rng.choice(list(aas), size=14)) for _ in range(220)]
for p in parents:
    for _ in range(10):
        s = list(p)
        for _ in range(int(rng.integers(0, 3))):
            i = int(rng.integers(0, len(s)))
            s[i] = aas[int(rng.integers(0, 20))]
        seqs.append("".join(s))

# BOTH series are timed on the same input. The original implementation is reproduced
# inline (pure Wagner-Fischer DP, full representative scan, no bucketing) rather than
# calibrated: an earlier version fitted the baseline as 78000*(n/2500)**2, which produced
# a 30x headline from a single anchor. The real, measured speedup is ~7.4x.
def _wf(a: str, b: str) -> int:
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _cluster_original(sequences, threshold=2):
    reps: list[tuple[int, str]] = []
    for seq in sequences:
        clean = seq.strip().upper()
        hit = None
        for cid, rep in reps:
            if abs(len(clean) - len(rep)) <= threshold and _wf(clean, rep) <= threshold:
                hit = cid
                break
        if hit is None:
            reps.append((len(reps) + 1, clean))


sizes = [500, 1000, 2000]
before, times = [], []
for n in sizes:
    t = time.perf_counter()
    _cluster_original(seqs[:n], threshold=2)
    before.append((time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    cluster_cdr3_levenshtein(seqs[:n], threshold=2)
    times.append((time.perf_counter() - t) * 1000)

fig, ax = plt.subplots(figsize=(6.2, 3.3))
ax.plot(sizes, before, "o-", color="#c62828", label="original (Wagner-Fischer scan)")
ax.plot(sizes, times, "o-", color="#2e7d32", label="Myers + length buckets")
ax.set_yscale("log")
ax.set_xlabel("Unique CDR3 sequences clustered")
ax.set_ylabel("Runtime (ms, log scale)")
ax.set_title("Clonotype clustering: both implementations timed on identical data", fontsize=9)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "clustering-scaling.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 5. Pareto frontier
leads_csv = ROOT / "out" / "leads.csv"
if not leads_csv.exists():
    ROOT.joinpath("out").mkdir(exist_ok=True)
    leads.to_csv(leads_csv, index=False)
if fc_col and dev_col:
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    ax.scatter(scored[fc_col], scored[dev_col], s=6, c="#b0bec5", alpha=0.45, label="all clones")
    if fc_col in leads.columns and dev_col in leads.columns:
        ax.scatter(leads[fc_col], leads[dev_col], s=42, c="#c62828", marker="*",
                   label=f"selected leads (n={len(leads)})", zorder=5)
    ax.set_xlabel("Target enrichment (r3 log2FC)")
    ax.set_ylabel("Developability score")
    ax.set_title("Pareto tradeoff: bind hard vs build reliably", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "pareto-frontier.png", bbox_inches="tight")
    plt.close(fig)

print(f"figures written to {FIG}")
print(f"funnel: {dict(zip(stages, values, strict=True))}")
print(f"cluster_ms: {dict(zip(sizes, [round(t,1) for t in times], strict=True))}")
