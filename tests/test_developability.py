"""Tests for biochemical developability motif scanners and physicochemical metrics."""

from __future__ import annotations

import pytest

from ab_panning_rank.developability import (
    DevelopabilityReport,
    assess_developability,
    compute_gravy,
    compute_longest_hydrophobic_patch,
    compute_net_charge,
)


def test_motif_detection_exact_indices_and_negative_controls() -> None:
    # Plant motifs at exact known 0-based positions:
    # idx 1: NKS (glycosylation) + idx 5: NG (deamidation) + idx 9: DG (isomerisation)
    # idx 13: M flanked by D/K/G/D (exposed oxidation proxy)
    seq = "ANKSANGAADGGDKMGDA"
    # Verify exact positions:
    # 0:A, 1:N, 2:K, 3:S -> NKS at 1
    # 4:A, 5:N, 6:G -> NG at 5
    # 7:A, 8:A, 9:D, 10:G -> DG at 9
    # 11:G, 12:D, 13:K, 14:M, 15:G, 16:D, 17:A -> M at 14
    report = assess_developability(seq)
    assert isinstance(report, DevelopabilityReport)
    assert report.glycosylation_sites == (1,)
    assert report.deamidation_sites == (5,)
    assert report.isomerisation_sites == (9,)
    assert report.exposed_oxidation_sites == (14,)

    # Negative controls:
    # - NPS has Pro at X -> NOT N-glycosylation
    # - NQ / NA -> NOT deamidation
    # - DA / DT -> NOT isomerisation
    # - M/W buried inside hydrophobic ILVMVI / ILVWVI -> NOT exposed oxidation
    neg_ctrl = "ANPSANQADAAILVMVIILVWVI"
    neg_rep = assess_developability(neg_ctrl)
    assert neg_rep.glycosylation_sites == ()
    assert neg_rep.deamidation_sites == ()
    assert neg_rep.isomerisation_sites == ()
    assert neg_rep.exposed_oxidation_sites == ()
    assert neg_rep.developability_score > report.developability_score


def test_gravy_matches_hand_computed_value_and_hydrophobic_patch() -> None:
    # Hand calculation for "ACDE":
    # A=1.8, C=2.5, D=-3.5, E=-3.5 => sum = -2.7 => mean = -0.675
    assert compute_gravy("ACDE") == pytest.approx(-0.675, abs=1e-9)

    # Longest hydrophobic (KD > 0: A,C,F,I,L,M,V) contiguous run
    assert compute_longest_hydrophobic_patch("DDIIILVAAKK") == 7
    assert compute_longest_hydrophobic_patch("DDGGKKSS") == 0


def test_net_charge_sign_acidic_vs_basic_and_odd_cys_flag() -> None:
    acidic = compute_net_charge("DDDDDEEEEE", ph=7.4)
    basic = compute_net_charge("KKKKKRRRRR", ph=7.4)
    assert acidic < -8.0
    assert basic > 8.0

    rep_odd = assess_developability("AARCDY")
    assert rep_odd.cys_count == 1
    assert rep_odd.unpaired_cys is True
    assert rep_odd.liability_penalties["unpaired_cys"] > 0.0

    rep_even = assess_developability("ACARCDY")
    assert rep_even.cys_count == 2
    assert rep_even.unpaired_cys is False
    assert rep_even.liability_penalties["unpaired_cys"] == 0.0

    rep_three = assess_developability("ACARCDCY")
    assert rep_three.cys_count == 3
    assert rep_three.unpaired_cys is True

    # Score is bounded [0, 100] and equals 100 - total_penalty when total_penalty <= 100
    assert rep_odd.total_penalty == pytest.approx(sum(rep_odd.liability_penalties.values()))
    assert rep_odd.developability_score == pytest.approx(100.0 - rep_odd.total_penalty)
