"""CLI integration tests for `ab-rank ingest`, `score`, and `select`."""

from __future__ import annotations

import gzip
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from ab_panning_rank.amplicon import reverse_complement
from ab_panning_rank.cli import app

runner = CliRunner()

AA_TO_CODON = {
    "A": "GCC", "C": "TGC", "D": "GAC", "E": "GAG", "F": "TTC",
    "G": "GGC", "H": "CAC", "I": "ATC", "K": "AAG", "L": "CTG",
    "M": "ATG", "N": "AAC", "P": "CCG", "Q": "CAG", "R": "CGC",
    "S": "AGC", "T": "ACC", "V": "GTG", "W": "TGG", "Y": "TAC",
}


def test_cli_help_and_end_to_end_pipeline(tmp_path: Path) -> None:
    help_res = runner.invoke(app, ["--help"])
    assert help_res.exit_code == 0
    assert "ingest" in help_res.output
    assert "score" in help_res.output
    assert "select" in help_res.output

    # 1. Test `ingest`
    vhh_aa = (
        "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYC"
        "AARDYGGYTWYFDYWGQGTQVTVSS"
    )
    dna = "".join(AA_TO_CODON[c] for c in vhh_aa)
    r1_seq = dna[:220]
    r2_seq = reverse_complement(dna[-220:])

    r1_path = tmp_path / "r1.fq.gz"
    r2_path = tmp_path / "r2.fq.gz"
    with gzip.open(r1_path, "wt", encoding="ascii") as f1, gzip.open(
        r2_path, "wt", encoding="ascii"
    ) as f2:
        f1.write(f"@r1/1\n{r1_seq}\n+\n{'I'*len(r1_seq)}\n")
        f2.write(f"@r1/2\n{r2_seq}\n+\n{'I'*len(r2_seq)}\n")

    merged_out = tmp_path / "out" / "merged.csv"
    ingest_res = runner.invoke(
        app, ["ingest", "--r1", str(r1_path), "--r2", str(r2_path), "--out", str(merged_out)]
    )
    assert ingest_res.exit_code == 0, ingest_res.output
    assert merged_out.exists()
    merged_df = pd.read_csv(merged_out)
    assert len(merged_df) == 1
    assert merged_df.loc[0, "cdr3_aa"] == "AARDYGGYTWYFDY"

    # 2. Test `score` with `--rounds 0 1 2 3`
    counts_path = tmp_path / "counts.csv"
    rows = [
        {
            "clone_id": "CLONE_TOP",
            "aa_seq": vhh_aa,
            "cdr3_aa": "AARDYGGYTWYFDY",
            "round_0": 10,
            "round_1": 50,
            "round_2": 250,
            "round_3": 1200,
            "neg_ctrl": 5,
        },
        *[
            {
                "clone_id": f"BKG_{i}",
                "aa_seq": vhh_aa,
                "cdr3_aa": f"AABKG{i:04d}",
                "round_0": 100,
                "round_1": 90,
                "round_2": 80,
                "round_3": 70,
                "neg_ctrl": 90,
            }
            for i in range(30)
        ],
    ]
    pd.DataFrame(rows).to_csv(counts_path, index=False)

    scored_out = tmp_path / "out" / "scored.csv"
    score_res = runner.invoke(
        app,
        [
            "score",
            "--counts",
            str(counts_path),
            "--rounds",
            "0",
            "1",
            "2",
            "3",
            "--out",
            str(scored_out),
        ],
    )
    assert score_res.exit_code == 0, score_res.output
    assert scored_out.exists()

    # 3. Test `select` happy path and exit code 1 when no lead survives
    leads_out = tmp_path / "out" / "leads.csv"
    select_res = runner.invoke(
        app,
        ["select", "--scored", str(scored_out), "--top", "20", "--out", str(leads_out)],
    )
    assert select_res.exit_code == 0, select_res.output
    assert "CLONE_TOP" in select_res.output
    assert leads_out.exists()

    empty_leads_out = tmp_path / "out" / "empty_leads.csv"
    fail_res = runner.invoke(
        app,
        [
            "select",
            "--scored",
            str(scored_out),
            "--top",
            "20",
            "--min-dev-score",
            "100.0",
            "--out",
            str(empty_leads_out),
        ],
    )
    assert fail_res.exit_code == 1
    assert "No leads survived" in fail_res.output
