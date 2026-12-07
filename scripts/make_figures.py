"""Generate publication-grade README figures for ab-panning-rank from real repo output (seed=42)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from ab_panning_rank.amplicon import ingest_paired_fastq  # noqa: E402
from ab_panning_rank.developability import (  # noqa: E402
    assess_developability,
    score_developability_df,
)
from ab_panning_rank.enrichment import score_enrichment  # noqa: E402
from ab_panning_rank.pareto import (  # noqa: E402
    assign_pareto_ranks,
    cluster_cdr3_levenshtein,
    compute_combined_risk,
    select_leads,
)
from scripts.measure_clustering_speedup import (  # noqa: E402
    cluster_original,
    family_dataset,
    random_dataset,
)

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# Colorblind-safe muted publication palette
SLATE = "#1E293B"
INK = "#0F172A"
SUBTITLE = "#475569"
MUTED_SLATE = "#64748B"
GRAY = "#94A3B8"
LIGHT_GRAY = "#CBD5E1"
GRID = "#E2E8F0"
BLUE = "#2563EB"
LIGHT_BLUE = "#60A5FA"
TEAL = "#0D9488"
LIGHT_TEAL = "#5EEAD4"
AMBER = "#D97706"
CRIMSON = "#DC2626"
SOFT_CRIMSON = "#FEE2E2"
SOFT_TEAL = "#CCFBF1"


def configure_style() -> None:
    """Apply cohesive publication typography and clean axis defaults."""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.facecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 8.2,
            "axes.edgecolor": LIGHT_GRAY,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": SLATE,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.7,
            "grid.alpha": 1.0,
        }
    )


def add_header(fig: plt.Figure, title: str, subtitle: str, *, y_title: float = 0.985) -> None:
    """Place a left-aligned bold title and muted gray descriptive subtitle."""
    fig.text(
        0.015,
        y_title,
        title,
        ha="left",
        va="top",
        fontsize=11.8,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.015,
        y_title - 0.062,
        subtitle,
        ha="left",
        va="top",
        fontsize=8.8,
        color=SUBTITLE,
    )


def save_fig(fig: plt.Figure, name: str) -> None:
    out_path = FIG / name
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


def plot_discovery_funnel(
    summary,
    scored: pd.DataFrame,
    n_clusters: int,
    n_leads: int,
) -> dict[str, int]:
    """Horizontal attrition chart from raw paired-end reads to clustered synthesis leads."""
    n_enr = int(scored["is_significant"].sum())
    n_sticky = int(scored["is_sticky"].sum())
    n_reads = int(summary.total_pairs)
    n_clones = int(summary.unique_clones)
    mean_depth = summary.valid_orf_reads / max(1, n_clones)

    rows = [
        ("Raw paired-end reads", n_reads, "100.0% of reads", SLATE),
        (
            "Passed Phred Q20 trim",
            int(summary.passed_trim),
            (
                f"{summary.passed_trim / n_reads * 100:.1f}% of reads · "
                f"−{n_reads - summary.passed_trim:,}"
            ),
            "#334155",
        ),
        (
            "Merged pairs (≥20 bp, ≥90% id)",
            int(summary.merged_pairs),
            (
                f"{summary.merged_pairs / n_reads * 100:.1f}% of reads · "
                f"{summary.merged_pairs / summary.passed_trim * 100:.1f}% step"
            ),
            BLUE,
        ),
        (
            "Valid in-frame VHH ORFs",
            int(summary.valid_orf_reads),
            (
                f"{summary.valid_orf_reads / n_reads * 100:.1f}% of reads · "
                f"{summary.valid_orf_reads / summary.merged_pairs * 100:.1f}% step"
            ),
            "#3B82F6",
        ),
        (
            "Unique CDR3 clonotypes",
            n_clones,
            f"100.0% of clones · {mean_depth:.1f}× mean depth",
            "#0F766E",
        ),
        (
            "Enriched, non-sticky (q < 0.01)",
            n_enr,
            f"{n_enr / n_clones * 100:.1f}% of clones · excl. {n_sticky} sticky",
            TEAL,
        ),
        (
            "CDR3 families (edit dist. ≤ 2)",
            n_clusters,
            f"{n_clusters / n_clones * 100:.1f}% of clones · {n_clusters / n_enr * 100:.1f}% step",
            "#14B8A6",
        ),
        (
            "Selected Pareto leads",
            n_leads,
            (
                f"{n_leads / n_clones * 100:.1f}% of clones · "
                f"{n_leads / n_clusters * 100:.1f}% of families"
            ),
            AMBER,
        ),
    ]

    # Put a visual gap between read-level stages (top 4) and clone-level stages (bottom 4)
    y_positions = [8.3, 7.3, 6.3, 5.3, 3.4, 2.4, 1.4, 0.4]
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    notes = [r[2] for r in rows]
    colors = [r[3] for r in rows]

    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    fig.subplots_adjust(left=0.28, right=0.97, top=0.80, bottom=0.13)

    bars = ax.barh(y_positions, values, height=0.62, color=colors, edgecolor="none", zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(10, max(values) * 95)
    ax.set_ylim(-0.35, 9.25)

    # Subtle separator between read-level QC and clone-level selection
    ax.axhline(4.55, color=LIGHT_GRAY, ls="--", lw=1.0, zorder=1)
    ax.text(
        11.8,
        8.88,
        "READ-LEVEL QC & ORF EXTRACTION",
        fontsize=7.3,
        fontweight="bold",
        color=MUTED_SLATE,
        va="bottom",
    )
    ax.text(
        11.8,
        3.98,
        "CLONE-LEVEL STATISTICAL SELECTION & CLUSTERING",
        fontsize=7.3,
        fontweight="bold",
        color=MUTED_SLATE,
        va="bottom",
    )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=8.7, color=SLATE)
    ax.xaxis.grid(True, which="major", color=GRID, lw=0.7, zorder=0)
    ax.yaxis.grid(False)
    ax.set_xlabel("Count (log10 scale)", labelpad=6)
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}" if x >= 1 else "")
    )

    for bar, val, note in zip(bars, values, notes, strict=True):
        cy = bar.get_y() + bar.get_height() / 2.0
        # Single text call so count and retention breakdown can never overlap
        ax.annotate(
            f"{val:,}   ({note})",
            xy=(val, cy),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=8.2,
            color=SLATE,
        )

    add_header(
        fig,
        "Amplicon QC and clone selection attrition funnel",
        (
            f"Synthetic VHH panning campaign (seed = 42): {n_reads:,} read pairs yield "
            f"{n_clones:,} unique clonotypes, {n_enr} enriched binders, "
            f"and {n_leads} clustered leads."
        ),
    )
    save_fig(fig, "discovery-funnel.png")
    return dict(zip(labels, values, strict=True))


def plot_enrichment_volcano(scored: pd.DataFrame) -> None:
    """Two-panel enrichment volcano (symlog y) + negative-control specificity scatter."""
    fc = scored["r3_log2fc"].astype(float)
    neg_fc = scored["neg_log2fc"].astype(float)
    q = scored["q_value"].astype(float).clip(lower=1e-300)
    neglogq = -np.log10(q)

    sig = q < 0.01
    sticky = scored["is_sticky"].astype(bool)
    enriched = sig & (fc > 0) & ~sticky
    depleted = sig & (fc <= 0) & ~sticky
    sticky_sig = sig & sticky
    non_sig = ~sig

    n_total = len(scored)
    n_enr = int(enriched.sum())
    n_dep = int(depleted.sum())
    n_stk = int(sticky_sig.sum())
    n_ns = int(non_sig.sum())

    fig, (ax_vol, ax_neg) = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.8),
        gridspec_kw={"width_ratios": [1.35, 1.0], "wspace": 0.25},
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.73, bottom=0.13)

    # --- Panel A: symlog volcano so depleted clones (y=2..7) are not crushed against y=300
    ax_vol.axvline(0.0, color=LIGHT_GRAY, ls="--", lw=0.9, zorder=1)
    ax_vol.axhline(2.0, color=SLATE, ls="--", lw=0.9, alpha=0.75, zorder=2)

    ax_vol.scatter(
        fc[non_sig],
        neglogq[non_sig],
        s=10,
        c=LIGHT_GRAY,
        alpha=0.65,
        edgecolors="none",
        label=f"Not significant (n = {n_ns:,})",
        zorder=2,
    )
    ax_vol.scatter(
        fc[depleted],
        neglogq[depleted],
        s=11,
        c=MUTED_SLATE,
        alpha=0.55,
        edgecolors="none",
        label=f"Depleted, q < 0.01 (n = {n_dep:,})",
        zorder=3,
    )
    ax_vol.scatter(
        fc[enriched],
        neglogq[enriched],
        s=24,
        c=TEAL,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.35,
        label=f"Enriched binders (n = {n_enr})",
        zorder=4,
    )
    ax_vol.scatter(
        fc[sticky_sig],
        neglogq[sticky_sig],
        s=32,
        c=CRIMSON,
        marker="x",
        linewidths=1.2,
        alpha=0.92,
        label=f"Sticky / parasitic (n = {n_stk})",
        zorder=5,
    )

    ax_vol.set_yscale("symlog", linthresh=10.0, linscale=1.2)
    ax_vol.set_yticks([0, 2, 5, 10, 30, 100, 300])
    ax_vol.yaxis.set_major_formatter(mticker.ScalarFormatter())
    ax_vol.set_ylim(-0.6, 460)
    ax_vol.set_xlim(-9.4, 7.2)
    ax_vol.set_xlabel("Round 3 vs Round 0 log2 Fold Change", labelpad=5)
    ax_vol.set_ylabel("-log10(BH-adjusted q)  [linear ≤ 10, log > 10]", labelpad=5)
    ax_vol.set_title("A. Full-campaign significance volcano", loc="left", fontweight="bold", pad=8)

    # Clean direct callouts in open whitespace
    ax_vol.text(
        -9.1,
        2.35,
        "FDR q = 0.01",
        fontsize=7.6,
        color=SLATE,
        fontweight="bold",
        va="bottom",
    )
    ax_vol.annotate(
        f"Depleted, q < 0.01\nn = {n_dep:,} (wrong direction)",
        xy=(-3.5, 5.2),
        xytext=(-6.8, 28.0),
        fontsize=7.9,
        color=SLATE,
        ha="left",
        arrowprops={
            "arrowstyle": "->",
            "color": MUTED_SLATE,
            "lw": 0.85,
            "shrinkA": 2,
            "shrinkB": 4,
        },
    )
    ax_vol.annotate(
        f"Enriched binders\nn = {n_enr}",
        xy=(6.18, 282),
        xytext=(0.75, 295),
        fontsize=7.9,
        fontweight="bold",
        color=TEAL,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.9, "shrinkA": 2, "shrinkB": 5},
    )
    ax_vol.annotate(
        f"Sticky / parasitic\nn = {n_stk} (flagged)",
        xy=(4.90, 124),
        xytext=(0.75, 92),
        fontsize=7.9,
        fontweight="bold",
        color=CRIMSON,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": CRIMSON, "lw": 0.9, "shrinkA": 2, "shrinkB": 5},
    )

    # --- Panel B: Negative-control specificity filter on the 90 enriched clones
    ax_neg.axhspan(1.0, 7.0, color=SOFT_CRIMSON, alpha=0.55, zorder=0)
    ax_neg.axhline(1.0, color=CRIMSON, ls="--", lw=1.0, zorder=2)

    ax_neg.scatter(
        fc[enriched],
        neg_fc[enriched],
        s=28,
        c=TEAL,
        alpha=0.88,
        edgecolors="white",
        linewidths=0.4,
        zorder=4,
    )
    ax_neg.scatter(
        fc[sticky_sig],
        neg_fc[sticky_sig],
        s=36,
        c=CRIMSON,
        marker="x",
        linewidths=1.3,
        alpha=0.95,
        zorder=5,
    )

    ax_neg.set_xlim(3.3, 6.9)
    ax_neg.set_ylim(-9.6, 6.8)
    ax_neg.set_xlabel("Target Round 3 log2 Fold Change", labelpad=5)
    ax_neg.set_ylabel("Negative-Control vs Round 0 log2 Fold Change", labelpad=5)
    ax_neg.set_title(
        f"B. Negative-control specificity (n = {n_enr + n_stk} enriched)",
        loc="left",
        fontweight="bold",
        pad=8,
    )

    ax_neg.text(
        3.42,
        1.28,
        "Sticky cutoff (neg. log2FC ≥ 1.0 & CPM ≥ 50)",
        fontsize=7.5,
        color=CRIMSON,
        fontweight="bold",
        va="bottom",
    )
    ax_neg.text(
        3.42,
        6.25,
        f"Excluded sticky / parasitic (n = {n_stk})",
        fontsize=7.9,
        color=CRIMSON,
        va="top",
    )
    ax_neg.text(
        3.42,
        -9.20,
        (
            f"Target-specific binders (n = {n_enr}) · "
            f"neg. log2FC: {neg_fc[enriched].min():.1f} to {neg_fc[enriched].max():.1f}"
        ),
        fontsize=7.7,
        color=TEAL,
        va="bottom",
    )

    # Shared clean legend centered above panels
    handles, labels = ax_vol.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.862),
        ncol=4,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.3,
    )

    add_header(
        fig,
        "Differential enrichment separates genuine binders from depleted and sticky clones",
        (
            f"n = {n_total:,} quantified clones; {n_enr + n_dep + n_stk:,} reach BH q < 0.01 — "
            f"{n_dep:,} depleted, {n_stk} sticky in negative control, "
            f"and {n_enr} target-specific binders."
        ),
    )
    save_fig(fig, "enrichment-volcano.png")


def plot_developability(scored: pd.DataFrame, leads: pd.DataFrame) -> None:
    """Two-panel developability figure: CDR3 liability prevalence + enriched score distribution."""
    enr = scored[scored["is_significant"]].copy()
    lead_ids = set(leads["clone_id"])
    enr["is_lead"] = enr["clone_id"].isin(lead_ids)

    non_leads = enr[~enr["is_lead"]].copy()
    sel_leads = enr[enr["is_lead"]].copy()
    n_enr = len(enr)
    n_nl = len(non_leads)
    n_ld = len(sel_leads)

    # Scan CDR3 sequences specifically for sequence-motif liabilities (excluding constant scaffold)
    cdr3_rep = {
        cid: assess_developability(seq)
        for cid, seq in zip(enr["clone_id"], enr["cdr3_aa"], strict=True)
    }
    enr["cdr3_glyc"] = [len(cdr3_rep[c].glycosylation_sites) > 0 for c in enr["clone_id"]]
    enr["cdr3_deam"] = [len(cdr3_rep[c].deamidation_sites) > 0 for c in enr["clone_id"]]
    enr["cdr3_iso"] = [len(cdr3_rep[c].isomerisation_sites) > 0 for c in enr["clone_id"]]
    enr["cdr3_ox"] = [len(cdr3_rep[c].exposed_oxidation_sites) > 0 for c in enr["clone_id"]]
    enr["cdr3_cys"] = [cdr3_rep[c].unpaired_cys for c in enr["clone_id"]]
    enr["hyd_patch"] = enr["longest_hydrophobic_patch"] >= 6
    enr["ext_charge"] = enr["net_charge_ph74"].abs() > 8.0

    liab_defs = [
        ("Isomerisation (DG, DS)", "cdr3_iso"),
        ("N-glycosylation (N-X-S/T)", "cdr3_glyc"),
        ("Hydrophobic patch (≥6 res.)", "hyd_patch"),
        ("Deamidation (NG, NS, NT)", "cdr3_deam"),
        ("Exposed oxidation (M, W)", "cdr3_ox"),
        ("Unpaired cysteine (odd Cys)", "cdr3_cys"),
        ("Extreme charge (|z| > 8)", "ext_charge"),
    ]

    nl_df = enr[~enr["is_lead"]]
    ld_df = enr[enr["is_lead"]]
    any_cols = [
        "cdr3_iso",
        "cdr3_glyc",
        "hyd_patch",
        "cdr3_deam",
        "cdr3_ox",
        "cdr3_cys",
        "ext_charge",
    ]
    nl_any = int(nl_df[any_cols].any(axis=1).sum())
    ld_any = int(ld_df[any_cols].any(axis=1).sum())

    fig, (ax_liab, ax_score) = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.8),
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.28},
    )
    fig.subplots_adjust(left=0.20, right=0.98, top=0.74, bottom=0.13)

    # --- Panel A: Grouped horizontal bar chart of CDR3 liability prevalence
    y = np.arange(len(liab_defs))[::-1]
    h = 0.36
    nl_pcts = [float(nl_df[col].mean() * 100.0) for _, col in liab_defs]
    ld_pcts = [float(ld_df[col].mean() * 100.0) for _, col in liab_defs]
    nl_cnts = [int(nl_df[col].sum()) for _, col in liab_defs]
    ld_cnts = [int(ld_df[col].sum()) for _, col in liab_defs]

    ax_liab.barh(
        y + h / 2,
        nl_pcts,
        height=h,
        color=AMBER,
        alpha=0.88,
        label=f"Non-selected enriched (n = {n_nl})",
        zorder=3,
    )
    ax_liab.barh(
        y - h / 2,
        ld_pcts,
        height=h,
        color=TEAL,
        alpha=0.92,
        label=f"Selected Pareto leads (n = {n_ld})",
        zorder=3,
    )

    for yi, p_nl, c_nl, p_ld, c_ld in zip(y, nl_pcts, nl_cnts, ld_pcts, ld_cnts, strict=True):
        ax_liab.text(
            p_nl + 0.55,
            yi + h / 2,
            f"{p_nl:.1f}% ({c_nl}/{n_nl})",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#92400E" if c_nl > 0 else MUTED_SLATE,
        )
        ax_liab.text(
            p_ld + 0.55,
            yi - h / 2,
            f"{p_ld:.1f}% ({c_ld}/{n_ld})",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#0F766E" if c_ld > 0 else MUTED_SLATE,
        )

    ax_liab.set_yticks(y)
    ax_liab.set_yticklabels([lbl for lbl, _ in liab_defs], fontsize=8.4, color=SLATE)
    ax_liab.set_xlim(0, 27.5)
    ax_liab.xaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax_liab.yaxis.grid(False)
    ax_liab.set_xlabel("Prevalence among enriched clones (%)", labelpad=5)
    ax_liab.set_title(
        "A. CDR3 sequence liabilities (enriched set)", loc="left", fontweight="bold", pad=8
    )

    # Clean summary box in bottom right open area of Panel A
    ax_liab.text(
        26.8,
        0.15,
        f"Any CDR3 liability:\nNon-selected: {nl_any}/{n_nl} ({nl_any / n_nl * 100:.1f}%)\n"
        f"Selected leads: {ld_any}/{n_ld} ({ld_any / n_ld * 100:.1f}%)",
        ha="right",
        va="bottom",
        fontsize=7.7,
        color=SLATE,
        bbox={
            "boxstyle": "round,pad=0.38",
            "facecolor": "#F8FAFC",
            "edgecolor": LIGHT_GRAY,
            "lw": 0.8,
        },
    )

    # --- Panel B: Full-VHH developability score distribution across the 65 enriched clones
    bins = np.arange(46, 84, 3)
    ax_score.hist(
        nl_df["developability_score"],
        bins=bins,
        color=AMBER,
        alpha=0.72,
        edgecolor="white",
        linewidth=0.6,
        label=f"Non-selected (mean {nl_df['developability_score'].mean():.1f})",
        zorder=3,
    )
    ax_score.hist(
        ld_df["developability_score"],
        bins=bins,
        color=TEAL,
        alpha=0.90,
        edgecolor="white",
        linewidth=0.6,
        label=f"Selected leads (mean {ld_df['developability_score'].mean():.1f})",
        zorder=4,
    )

    ax_score.axvline(80.0, color=SLATE, ls="--", lw=0.9, alpha=0.75, zorder=2)
    ax_score.text(
        79.3,
        26.5,
        "VHH scaffold\nceiling (80)",
        ha="right",
        va="top",
        fontsize=7.5,
        color=SLATE,
    )

    # Annotate key penalty regimes pointing directly at populated histogram bars
    ax_score.annotate(
        "Unpaired Cys\n(−25 pt)",
        xy=(53.5, 2.2),
        xytext=(47.5, 11.2),
        fontsize=7.5,
        color=SUBTITLE,
        ha="left",
        arrowprops={"arrowstyle": "->", "color": MUTED_SLATE, "lw": 0.85, "shrinkB": 3},
    )
    ax_score.annotate(
        "N-glyc / motifs\n(−6 to −15 pt)",
        xy=(56.5, 3.2),
        xytext=(57.0, 17.5),
        fontsize=7.5,
        color=SUBTITLE,
        ha="left",
        arrowprops={"arrowstyle": "->", "color": MUTED_SLATE, "lw": 0.85, "shrinkB": 3},
    )

    ax_score.set_xlim(45.5, 83.0)
    ax_score.set_ylim(0, 27.5)
    ax_score.set_xlabel("Full-VHH Developability Score (0–100, higher is safer)", labelpad=5)
    ax_score.set_ylabel("Enriched clone count", labelpad=5)
    ax_score.set_title(
        f"B. Full-VHH score distribution (n = {n_enr} enriched)",
        loc="left",
        fontweight="bold",
        pad=8,
    )
    ax_score.legend(frameon=False, loc="upper left", fontsize=7.8)

    # Panel A legend in header band well above subplot title
    h_a, l_a = ax_liab.get_legend_handles_labels()
    fig.legend(
        h_a,
        l_a,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.868),
        ncol=2,
        frameon=False,
        handletextpad=0.4,
        columnspacing=1.4,
    )

    add_header(
        fig,
        "Biochemical liability screening removes 20 of 21 compromised enriched binders",
        (
            f"n = {n_enr} enriched non-sticky clones: CDR3 liabilities drop from "
            f"{nl_any / n_nl * 100:.1f}% ({nl_any}/{n_nl}) in non-selected clones to "
            f"{ld_any / n_ld * 100:.1f}% ({ld_any}/{n_ld}) in leads; mean score "
            f"{nl_df['developability_score'].mean():.1f} → "
            f"{ld_df['developability_score'].mean():.1f}."
        ),
    )
    save_fig(fig, "developability.png")


def plot_pareto_frontier(scored: pd.DataFrame, leads: pd.DataFrame) -> None:
    """Two-panel Pareto selection plot: candidate space + shell peeling & cluster deduplication."""
    sticky = scored[scored["is_sticky"].astype(bool)].copy()
    enr = scored[scored["is_significant"].astype(bool)].copy()
    lead_ids = set(leads["clone_id"])

    enr["combined_risk"] = compute_combined_risk(enr["neg_log2fc"], enr["liability_penalty"])
    pts = list(zip(enr["r3_log2fc"].astype(float), enr["combined_risk"].astype(float), strict=True))
    enr["pareto_rank"] = assign_pareto_ranks(pts)
    enr = enr.sort_values(
        ["pareto_rank", "r3_log2fc", "developability_score", "q_value"],
        ascending=[True, False, False, True],
    ).reset_index(drop=True)
    cids, is_rep = cluster_cdr3_levenshtein(enr["cdr3_aa"].astype(str).tolist(), threshold=2)
    enr["cluster_id"] = cids
    enr["is_cluster_rep"] = is_rep
    enr["is_lead"] = enr["clone_id"].isin(lead_ids)

    front1 = enr[enr["pareto_rank"] == 1].sort_values("r3_log2fc")
    leads_other = enr[enr["is_lead"] & (enr["pareto_rank"] > 1)]
    cl_dups = enr[~enr["is_cluster_rep"]]
    dom_other = enr[enr["is_cluster_rep"] & ~enr["is_lead"]]

    fig, (ax_obj, ax_shell) = plt.subplots(
        1,
        2,
        figsize=(10.6, 5.2),
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.25},
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.69, bottom=0.12)

    # --- Panel A: Enriched candidate space (Enrichment vs Developability)
    # Exact Pareto-optimal step curve for Rank-1 frontier
    fx = front1["r3_log2fc"].to_numpy()
    fy = front1["developability_score"].to_numpy()
    # Step frontier (maximize both x and y): connect Rank-1 vertices with axis extensions
    step_x = [3.4, fx[0], fx[0], fx[1], fx[1]]
    step_y = [fy[0], fy[0], fy[1], fy[1], 45.0]
    ax_obj.plot(step_x[:2], step_y[:2], color=TEAL, ls="--", lw=1.1, alpha=0.65, zorder=2)
    ax_obj.plot(
        step_x[1:4],
        step_y[1:4],
        color=TEAL,
        ls="-",
        lw=1.8,
        zorder=3,
        label="Rank-1 Pareto frontier",
    )
    ax_obj.plot(step_x[3:], step_y[3:], color=TEAL, ls="--", lw=1.1, alpha=0.65, zorder=2)

    ax_obj.scatter(
        sticky["r3_log2fc"],
        sticky["developability_score"],
        s=28,
        c=CRIMSON,
        marker="x",
        linewidths=1.15,
        alpha=0.78,
        label=f"Sticky / parasitic, excluded (n = {len(sticky)})",
        zorder=3,
    )
    ax_obj.scatter(
        dom_other["r3_log2fc"],
        dom_other["developability_score"],
        s=24,
        c=GRAY,
        alpha=0.78,
        edgecolors="white",
        linewidths=0.35,
        label=f"Dominated enriched (n = {len(dom_other)})",
        zorder=4,
    )
    ax_obj.scatter(
        cl_dups["r3_log2fc"],
        cl_dups["developability_score"],
        s=34,
        facecolors="none",
        edgecolors=AMBER,
        linewidths=1.35,
        label=f"CDR3 cluster duplicates, d ≤ 2 (n = {len(cl_dups)})",
        zorder=5,
    )
    ax_obj.scatter(
        leads_other["r3_log2fc"],
        leads_other["developability_score"],
        s=38,
        c=BLUE,
        alpha=0.92,
        edgecolors="white",
        linewidths=0.5,
        label=f"Selected leads, shells 2–14 (n = {len(leads_other)})",
        zorder=6,
    )
    ax_obj.scatter(
        front1["r3_log2fc"],
        front1["developability_score"],
        s=72,
        c=TEAL,
        marker="D",
        edgecolors=INK,
        linewidths=0.8,
        label=f"Rank-1 Pareto leads (n = {len(front1)})",
        zorder=7,
    )

    # Clean non-overlapping callouts
    c4 = front1.iloc[0]  # VHH_CLEAN_0004 (6.20, 80)
    c3 = front1.iloc[1]  # VHH_CLEAN_0003 (6.53, 77)
    c4_lbl = (
        f"{c4['clone_id'].replace('VHH_', '')}\n"
        f"(FC {c4['r3_log2fc']:.2f}, score {c4['developability_score']:.0f})"
    )
    c3_lbl = (
        f"{c3['clone_id'].replace('VHH_', '')}\n"
        f"(FC {c3['r3_log2fc']:.2f}, score {c3['developability_score']:.0f})"
    )
    ax_obj.annotate(
        c4_lbl,
        xy=(c4["r3_log2fc"], c4["developability_score"]),
        xytext=(4.90, 82.2),
        fontsize=7.5,
        fontweight="bold",
        color=TEAL,
        ha="right",
        va="center",
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.9, "shrinkB": 5},
    )
    ax_obj.annotate(
        c3_lbl,
        xy=(c3["r3_log2fc"], c3["developability_score"]),
        xytext=(6.02, 65.5),
        fontsize=7.5,
        fontweight="bold",
        color=TEAL,
        ha="center",
        va="top",
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 0.9, "shrinkB": 5},
    )
    liab_low = enr.loc[enr["developability_score"].idxmin()]
    ax_obj.annotate(
        f"{liab_low['clone_id'].replace('VHH_', '')}\n(unpaired Cys + hyd. patch)",
        xy=(liab_low["r3_log2fc"], liab_low["developability_score"]),
        xytext=(3.55, 52.8),
        fontsize=7.4,
        color=SUBTITLE,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": MUTED_SLATE, "lw": 0.8, "shrinkB": 4},
    )
    ax_obj.text(
        3.50,
        45.8,
        "2,410 background clones (log2FC ≤ 0.2) excluded prior to ranking",
        fontsize=7.2,
        color=MUTED_SLATE,
        style="italic",
    )

    ax_obj.set_xlim(3.4, 6.85)
    ax_obj.set_ylim(45.0, 84.8)
    ax_obj.set_xlabel("Round 3 vs Round 0 log2 Fold Change", labelpad=5)
    ax_obj.set_ylabel("Full-VHH Developability Score (0–100)", labelpad=5)
    ax_obj.set_title(
        f"A. Enriched candidate space (n = {len(enr) + len(sticky)})",
        loc="left",
        fontweight="bold",
        pad=8,
    )

    # --- Panel B: Iterative Pareto peeling & CDR3 cluster deduplication (n = 65)
    max_lead_rank = int(enr.loc[enr["is_lead"], "pareto_rank"].max())
    cutoff_y = max_lead_rank + 0.5
    ax_shell.axhspan(0.0, cutoff_y, color=SOFT_TEAL, alpha=0.45, zorder=0)
    ax_shell.axhline(cutoff_y, color=TEAL, ls="--", lw=1.0, zorder=2)

    ax_shell.scatter(
        dom_other["r3_log2fc"],
        dom_other["pareto_rank"],
        s=24,
        c=GRAY,
        alpha=0.78,
        edgecolors="white",
        linewidths=0.35,
        zorder=3,
    )
    ax_shell.scatter(
        cl_dups["r3_log2fc"],
        cl_dups["pareto_rank"],
        s=36,
        facecolors="none",
        edgecolors=AMBER,
        linewidths=1.4,
        zorder=5,
    )
    ax_shell.scatter(
        leads_other["r3_log2fc"],
        leads_other["pareto_rank"],
        s=38,
        c=BLUE,
        alpha=0.92,
        edgecolors="white",
        linewidths=0.5,
        zorder=6,
    )
    ax_shell.scatter(
        front1["r3_log2fc"],
        front1["pareto_rank"],
        s=72,
        c=TEAL,
        marker="D",
        edgecolors=INK,
        linewidths=0.8,
        zorder=7,
    )

    # Annotate the two high-rank somatic variants collapsed by clustering
    hi_dups = cl_dups[cl_dups["pareto_rank"] <= max_lead_rank]
    if not hi_dups.empty:
        first_dup = hi_dups.iloc[0]
        ax_shell.annotate(
            "Somatic variants\nskipped (d ≤ 2)",
            xy=(first_dup["r3_log2fc"], first_dup["pareto_rank"]),
            xytext=(3.52, 2.4),
            fontsize=7.5,
            fontweight="bold",
            color="#B45309",
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "->", "color": AMBER, "lw": 0.9, "shrinkB": 5},
        )

    ax_shell.text(
        3.52,
        cutoff_y - 0.8,
        f"Top {len(leads)} unique CDR3 families (shells 1–{max_lead_rank})",
        fontsize=7.6,
        fontweight="bold",
        color="#0F766E",
        va="bottom",
    )
    ax_shell.text(
        3.52,
        cutoff_y + 1.1,
        f"Lower shells & variants not selected (n = {len(enr) - len(leads)})",
        fontsize=7.5,
        color=SUBTITLE,
        va="top",
    )

    ax_shell.set_xlim(3.4, 6.85)
    ax_shell.set_ylim(38.0, -0.5)
    ax_shell.set_xlabel("Round 3 vs Round 0 log2 Fold Change", labelpad=5)
    ax_shell.set_ylabel("Pareto Shell Rank (1 = non-dominated frontier)", labelpad=5)
    ax_shell.set_title(
        f"B. Iterative shell peeling & deduplication (n = {len(enr)})",
        loc="left",
        fontweight="bold",
        pad=8,
    )

    # Unified 2-row legend in dedicated top band well above subplot titles
    handles, labels = ax_obj.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.870),
        ncol=3,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.1,
        fontsize=7.9,
    )

    add_header(
        fig,
        "Multi-objective Pareto peeling and CDR3 clustering select 20 diverse leads",
        (
            f"n = {len(enr)} non-sticky enriched clones ({len(sticky)} sticky excluded): "
            f"peeling Pareto shells 1–{max_lead_rank} while skipping {len(cl_dups)} "
            f"CDR3 cluster duplicates yields {len(leads)} distinct families."
        ),
    )
    save_fig(fig, "pareto-frontier.png")


def plot_clustering_scaling() -> dict[str, dict[int, tuple[float, float, float]]]:
    """Two-panel runtime scaling & speedup chart on exact benchmark workloads."""
    fam_sizes = [250, 500, 1000, 1500, 2000, 2500]
    rnd_sizes = [250, 500, 1000]

    results: dict[str, dict[int, tuple[float, float, float]]] = {"family": {}, "random": {}}

    for label, builder, sizes in (
        ("family", family_dataset, fam_sizes),
        ("random", random_dataset, rnd_sizes),
    ):
        for n in sizes:
            data = builder(n, seed=0)

            # Use process CPU time to eliminate host scheduler contention noise
            t0 = time.process_time()
            o_ids, o_reps, _ = cluster_original(data, threshold=2)
            orig_s = time.process_time() - t0

            t0 = time.process_time()
            c_ids, c_reps = cluster_cdr3_levenshtein(data, threshold=2)
            cur_s = time.process_time() - t0

            if o_ids != c_ids or o_reps != c_reps:
                raise AssertionError(f"Cluster assignment mismatch for {label} n={n}")

            results[label][n] = (orig_s, cur_s, orig_s / cur_s)

    fam_orig = np.array([results["family"][n][0] for n in fam_sizes])
    fam_cur = np.array([results["family"][n][1] for n in fam_sizes])

    bar_specs = [
        ("Family\n500", results["family"][500][2], BLUE),
        ("Family\n1,000", results["family"][1000][2], BLUE),
        ("Family\n2,000", results["family"][2000][2], BLUE),
        ("Family\n2,500", results["family"][2500][2], BLUE),
        ("Random\n500", results["random"][500][2], SLATE),
        ("Random\n1,000", results["random"][1000][2], SLATE),
    ]
    b_vals = [b[1] for b in bar_specs]
    mean_speedup = float(np.mean(b_vals))

    fig, (ax_scale, ax_sp) = plt.subplots(
        1,
        2,
        figsize=(10.5, 4.7),
        gridspec_kw={"width_ratios": [1.22, 1.0], "wspace": 0.25},
    )
    fig.subplots_adjust(left=0.07, right=0.98, top=0.73, bottom=0.13)

    # --- Panel A: Log-log runtime scaling on realistic clonotype families
    ax_scale.plot(
        fam_sizes,
        fam_orig,
        "o-",
        color=CRIMSON,
        lw=1.9,
        markersize=5.5,
        label="Original (Wagner-Fischer DP, full scan)",
        zorder=4,
    )
    ax_scale.plot(
        fam_sizes,
        fam_cur,
        "s-",
        color=BLUE,
        lw=1.9,
        markersize=5.5,
        label="Current (Myers bit-parallel + length buckets)",
        zorder=5,
    )

    # Subtle O(n^2) quadratic slope guide anchored cleanly between curves
    n_ref = np.array([350.0, 2300.0])
    y_ref = fam_cur[0] * 1.65 * (n_ref / fam_sizes[0]) ** 2
    ax_scale.plot(n_ref, y_ref, ls=":", color=GRAY, lw=1.1, zorder=2)
    ax_scale.text(
        980,
        y_ref[0] * (980 / n_ref[0]) ** 2 * 1.18,
        "O(n²) slope",
        fontsize=7.6,
        color=MUTED_SLATE,
        rotation=31,
        ha="center",
    )

    # Direct vertical speedup callout at n=2,500
    n_hi = fam_sizes[-1]
    o_hi, c_hi, s_hi = results["family"][n_hi]
    ax_scale.annotate(
        "",
        xy=(n_hi * 1.06, c_hi),
        xytext=(n_hi * 1.06, o_hi),
        arrowprops={"arrowstyle": "<->", "color": SLATE, "lw": 1.0},
    )
    ax_scale.text(
        n_hi * 1.12,
        np.sqrt(o_hi * c_hi),
        f"{s_hi:.1f}× faster\n({o_hi:.1f} s → {c_hi:.2f} s)",
        va="center",
        ha="left",
        fontsize=7.8,
        fontweight="bold",
        color=SLATE,
    )

    ax_scale.set_xscale("log")
    ax_scale.set_yscale("log")
    ax_scale.set_xticks([250, 500, 1000, 1500, 2500])
    ax_scale.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax_scale.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_scale.set_xlim(215, 4400)
    ax_scale.set_ylim(fam_cur[0] * 0.55, fam_orig[-1] * 1.8)
    ax_scale.set_xlabel("Unique CDR3 Sequences Clustered (n, log scale)", labelpad=5)
    ax_scale.set_ylabel("Process CPU Time (s, log scale)", labelpad=5)
    ax_scale.set_title(
        "A. Runtime scaling (realistic clonotype families)", loc="left", fontweight="bold", pad=8
    )

    # --- Panel B: Measured speedup ratio across both workloads
    bx = np.arange(len(bar_specs))
    b_cols = [b[2] for b in bar_specs]
    b_lbls = [b[0] for b in bar_specs]

    ax_sp.bar(bx, b_vals, width=0.56, color=b_cols, alpha=0.90, edgecolor="none", zorder=3)
    ax_sp.axhline(mean_speedup, color=TEAL, ls="--", lw=1.2, zorder=4)

    for xi, val in zip(bx, b_vals, strict=True):
        ax_sp.text(
            xi,
            val + 0.22,
            f"{val:.1f}×",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=INK,
            zorder=5,
            bbox={
                "boxstyle": "square,pad=0.08",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.88,
            },
        )

    # Place mean badge cleanly in upper-right empty space well above all bars
    ax_sp.text(
        len(bar_specs) - 0.52,
        max(b_vals) * 1.24,
        f"Mean speedup: {mean_speedup:.1f}× (dashed line)",
        ha="right",
        va="top",
        fontsize=7.9,
        fontweight="bold",
        color=TEAL,
        bbox={
            "boxstyle": "round,pad=0.32",
            "facecolor": "#F0FDFA",
            "edgecolor": LIGHT_TEAL,
            "lw": 0.9,
        },
    )

    ax_sp.set_xticks(bx)
    ax_sp.set_xticklabels(b_lbls, fontsize=8.0, color=SLATE)
    ax_sp.set_ylim(0, max(b_vals) * 1.35)
    ax_sp.xaxis.grid(False)
    ax_sp.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax_sp.set_ylabel("Measured Speedup (Original / Current)", labelpad=5)
    ax_sp.set_xlabel("Workload and Library Size (CDR3 edit radius d ≤ 2)", labelpad=5)
    ax_sp.set_title(
        "B. Speedup across workloads (identical cluster IDs)", loc="left", fontweight="bold", pad=8
    )

    # Legend in header band well above subplot title
    handles, labels = ax_scale.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.862),
        ncol=2,
        frameon=False,
        handletextpad=0.45,
        columnspacing=1.6,
    )

    add_header(
        fig,
        f"Myers bit-parallel edit distance accelerates CDR3 clustering by ~{mean_speedup:.1f}×",
        (
            "Both implementations timed via process CPU time on identical inputs "
            "(seed = 0, threshold = 2); cluster IDs and representatives verified "
            "100% identical at every size."
        ),
    )
    save_fig(fig, "clustering-scaling.png")
    return results


def main() -> None:
    configure_style()

    _reads, summary = ingest_paired_fastq(ROOT / "data" / "r1.fq.gz", ROOT / "data" / "r2.fq.gz")
    counts = pd.read_csv(ROOT / "data" / "counts.csv")
    scored = score_enrichment(counts)
    seq_col = "aa_seq" if "aa_seq" in scored.columns else "cdr3_aa"
    scored = score_developability_df(scored, seq_col=seq_col)
    leads = select_leads(scored, cdr3_col="cdr3_aa")

    # Compute exact cluster count on the enriched set for the funnel
    enr = scored[scored["is_significant"]].copy()
    enr["combined_risk"] = compute_combined_risk(enr["neg_log2fc"], enr["liability_penalty"])
    enr["pareto_rank"] = assign_pareto_ranks(
        list(zip(enr["r3_log2fc"].astype(float), enr["combined_risk"].astype(float), strict=True))
    )
    enr = enr.sort_values(
        ["pareto_rank", "r3_log2fc", "developability_score", "q_value"],
        ascending=[True, False, False, True],
    )
    cids, _ = cluster_cdr3_levenshtein(enr["cdr3_aa"].astype(str).tolist(), threshold=2)
    n_clusters = len(set(cids))

    leads_csv = ROOT / "out" / "leads.csv"
    if not leads_csv.exists():
        ROOT.joinpath("out").mkdir(exist_ok=True)
        leads.to_csv(leads_csv, index=False)

    funnel = plot_discovery_funnel(summary, scored, n_clusters=n_clusters, n_leads=len(leads))
    plot_enrichment_volcano(scored)
    plot_developability(scored, leads)
    plot_pareto_frontier(scored, leads)
    cluster_res = plot_clustering_scaling()

    print(f"figures written to {FIG}")
    print(f"funnel: {funnel}")
    print(
        "clustering_speedup:",
        {
            k: {n: (round(v[0], 3), round(v[1], 3), round(v[2], 2)) for n, v in d.items()}
            for k, d in cluster_res.items()
        },
    )


if __name__ == "__main__":
    main()
