"""Typer CLI for ab-panning-rank: ingest / score / select."""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer

from ab_panning_rank.amplicon import ingest_paired_fastq
from ab_panning_rank.developability import score_developability_df
from ab_panning_rank.enrichment import EnrichmentConfig, score_enrichment
from ab_panning_rank.pareto import select_leads

app = typer.Typer(
    name="ab-rank",
    help="NGS amplicon enrichment and biochemical developability ranking for antibody panning.",
    no_args_is_help=True,
)


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@app.callback()
def main(
    verbose: Annotated[
        bool, typer.Option("--verbose", "-v", help="Enable debug logging.")
    ] = False,
) -> None:
    """Configure CLI logging."""
    _configure_logging(verbose=verbose)


@app.command()
def ingest(
    r1: Annotated[
        Path, typer.Option("--r1", exists=True, readable=True, help="Forward R1 FASTQ(.gz).")
    ],
    r2: Annotated[
        Path, typer.Option("--r2", exists=True, readable=True, help="Reverse R2 FASTQ(.gz).")
    ],
    out: Annotated[Path, typer.Option("--out", help="Output CSV path for merged amplicons.")],
    min_qual: Annotated[
        int, typer.Option("--min-qual", help="Phred quality trim cutoff.")
    ] = 20,
    min_len: Annotated[
        int, typer.Option("--min-len", help="Minimum read length after trimming.")
    ] = 50,
    min_overlap: Annotated[
        int, typer.Option("--min-overlap", help="Minimum PE overlap length (bp).")
    ] = 20,
    min_identity: Annotated[
        float, typer.Option("--min-identity", help="Minimum PE overlap sequence identity.")
    ] = 0.90,
) -> None:
    """QC trim, overlap-merge paired-end FASTQ reads, translate ORFs, and extract CDR3s."""
    records, summary = ingest_paired_fastq(
        r1,
        r2,
        q_threshold=min_qual,
        min_length=min_len,
        min_overlap=min_overlap,
        min_identity=min_identity,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(rec) for rec in records])
    df.to_csv(out, index=False)

    typer.echo(
        f"Ingested {summary.total_pairs} pairs -> "
        f"merged={summary.merged_pairs} ({summary.merge_rate * 100:.2f}%), "
        f"valid_orf={summary.valid_orf_reads}, unique_clones={summary.unique_clones}. "
        f"Wrote {out}"
    )


@app.command()
def score(
    counts: Annotated[
        Path, typer.Option("--counts", exists=True, readable=True, help="Round count table CSV.")
    ],
    out: Annotated[Path, typer.Option("--out", help="Output CSV path for scored clones.")],
    rounds: Annotated[
        tuple[int, int, int, int],
        typer.Option("--rounds", help="Four ordered round indices (baseline then targets)."),
    ] = (0, 1, 2, 3),
    q_threshold: Annotated[
        float, typer.Option("--q-threshold", help="BH-FDR significance cutoff.")
    ] = 0.01,
    pseudocount: Annotated[
        float, typer.Option("--pseudocount", help="CPM log2FC pseudocount.")
    ] = 1.0,
    seq_col: Annotated[
        str, typer.Option("--seq-col", help="Amino-acid sequence column for developability.")
    ] = "aa_seq",
) -> None:
    """Compute enrichment statistics (CPM, log2FC, Fisher + BH-FDR) and developability."""
    counts_df = pd.read_csv(counts)
    cfg = EnrichmentConfig(
        rounds=list(rounds),
        pseudocount=pseudocount,
        q_threshold=q_threshold,
    )
    scored = score_enrichment(counts_df, config=cfg)

    active_seq_col = seq_col if seq_col in scored.columns else "cdr3_aa"
    if active_seq_col in scored.columns:
        scored = score_developability_df(scored, seq_col=active_seq_col)

    out.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out, index=False)

    typer.echo(
        f"Scored {len(scored)} clones -> "
        f"significant(q<{q_threshold})={int(scored['is_significant'].sum())}, "
        f"sticky={int(scored['is_sticky'].sum())}. "
        f"Wrote {out}"
    )


@app.command()
def select(
    scored: Annotated[
        Path,
        typer.Option("--scored", exists=True, readable=True, help="Scored clones CSV."),
    ],
    out: Annotated[Path, typer.Option("--out", help="Output CSV path for selected leads.")],
    top: Annotated[
        int, typer.Option("--top", help="Maximum number of diverse leads to select.")
    ] = 20,
    q_threshold: Annotated[
        float, typer.Option("--q-threshold", help="BH-FDR significance cutoff.")
    ] = 0.01,
    min_dev_score: Annotated[
        float, typer.Option("--min-dev-score", help="Minimum developability score filter.")
    ] = 0.0,
    edit_threshold: Annotated[
        int, typer.Option("--edit-threshold", help="CDR3 Levenshtein clustering radius (AA edits).")
    ] = 2,
) -> None:
    """Filter non-sticky significant binders, rank Pareto frontier, cluster CDR3s, and select."""
    scored_df = pd.read_csv(scored)
    leads = select_leads(
        scored_df,
        top_n=top,
        q_threshold=q_threshold,
        min_dev_score=min_dev_score,
        edit_threshold=edit_threshold,
    )

    out.parent.mkdir(parents=True, exist_ok=True)
    leads.to_csv(out, index=False)

    if leads.empty:
        typer.echo("No leads survived filtering criteria.")
        raise typer.Exit(code=1)

    preferred_cols = [
        "lead_rank",
        "clone_id",
        "cdr3_aa",
        "r3_log2fc",
        "neg_log2fc",
        "q_value",
        "developability_score",
        "pareto_rank",
        "cluster_size",
    ]
    display_cols = [c for c in preferred_cols if c in leads.columns]
    if not display_cols:
        display_cols = list(leads.columns[:8])

    typer.echo(leads[display_cols].to_string(index=False))
    typer.echo(f"\nSelected {len(leads)} diverse leads -> {out}")


if __name__ == "__main__":
    app()
