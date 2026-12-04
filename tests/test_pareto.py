"""Tests for Pareto non-dominated frontier, Levenshtein distance, and CDR3 clustering."""

from __future__ import annotations

import pandas as pd

from ab_panning_rank.pareto import (
    assign_pareto_ranks,
    cluster_cdr3_levenshtein,
    dominates,
    levenshtein_distance,
    pareto_frontier,
    pareto_frontier_general,
    select_leads,
)


def test_pareto_frontier_exact_and_excludes_dominated_points() -> None:
    # Objective 0: Round3 log2FC (maximize)
    # Objective 1: combined risk (minimize)
    points = [
        (6.0, 20.0),  # 0: frontier (highest FC, moderate risk)
        (4.5, 5.0),   # 1: frontier (good FC, low risk)
        (2.0, 1.0),   # 2: frontier (lowest risk)
        (4.0, 10.0),  # 3: dominated by 1 (4.5 >= 4.0 and 5.0 <= 10.0)
        (5.5, 25.0),  # 4: dominated by 0 (6.0 >= 5.5 and 20.0 <= 25.0)
        (4.5, 5.0),   # 5: exact tie with 1 -> both non-dominated
    ]

    assert dominates(points[1], points[3], maximize=(True, False)) is True
    assert dominates(points[3], points[1], maximize=(True, False)) is False
    assert dominates(points[1], points[5], maximize=(True, False)) is False

    front = set(pareto_frontier(points))
    front_general = set(pareto_frontier_general(points, maximize=(True, False)))
    assert front == {0, 1, 2, 5}
    assert front == front_general
    assert 3 not in front
    assert 4 not in front

    ranks = assign_pareto_ranks(points)
    assert ranks[0] == 1
    assert ranks[1] == 1
    assert ranks[3] == 2
    assert ranks[4] == 2


def test_levenshtein_distance_known_answers() -> None:
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("", "ABC") == 3
    assert levenshtein_distance("ABC", "") == 3
    assert levenshtein_distance("AARDY", "AARDY") == 0
    assert levenshtein_distance("AARDY", "AARDF") == 1  # 1 substitution
    assert levenshtein_distance("AARDY", "AARD") == 1   # 1 deletion
    assert levenshtein_distance("KITTEN", "SITTING") == 3


def test_cdr3_clustering_merges_near_duplicates_and_keeps_distant() -> None:
    cdr3s = [
        "AARDYGGYTWYFDY",  # rep 1
        "AARDYGGYTWYFDW",  # 1 edit from rep 1 -> cluster 1
        "AARDYGGFTWYFDW",  # 2 edits from rep 1 -> cluster 1
        "AATVKQLPPRWAGY",  # distant -> cluster 2
    ]
    cids, is_rep = cluster_cdr3_levenshtein(cdr3s, threshold=2)
    assert cids == [1, 1, 1, 2]
    assert is_rep == [True, False, False, True]


def test_select_leads_end_to_end_and_empty_survival() -> None:
    df = pd.DataFrame(
        [
            {
                "clone_id": "LEAD_1",
                "cdr3_aa": "AARDYGGYTWYFDY",
                "r3_log2fc": 6.2,
                "neg_log2fc": -1.0,
                "q_value": 1e-12,
                "is_sticky": False,
                "liability_penalty": 3.0,
                "developability_score": 97.0,
            },
            {
                "clone_id": "NEAR_DUP",
                "cdr3_aa": "AARDYGGYTWYFDW",
                "r3_log2fc": 5.9,
                "neg_log2fc": -0.5,
                "q_value": 1e-10,
                "is_sticky": False,
                "liability_penalty": 3.0,
                "developability_score": 97.0,
            },
            {
                "clone_id": "STICKY_BAD",
                "cdr3_aa": "AASTICKYCLONE",
                "r3_log2fc": 7.0,
                "neg_log2fc": 4.0,
                "q_value": 1e-20,
                "is_sticky": True,
                "liability_penalty": 3.0,
                "developability_score": 97.0,
            },
            {
                "clone_id": "LEAD_2",
                "cdr3_aa": "AATVKQLPPRWAGY",
                "r3_log2fc": 5.2,
                "neg_log2fc": -1.5,
                "q_value": 1e-8,
                "is_sticky": False,
                "liability_penalty": 0.0,
                "developability_score": 100.0,
            },
        ]
    )

    leads = select_leads(df, top_n=10, q_threshold=0.01, edit_threshold=2)
    assert list(leads["clone_id"]) == ["LEAD_1", "LEAD_2"]
    assert int(leads.loc[0, "cluster_size"]) == 2
    assert bool(leads["is_pareto_optimal"].all()) is True

    none_survive = select_leads(df, q_threshold=1e-50)
    assert none_survive.empty


# --- Myers bit-parallel Levenshtein: property tests against the reference DP ---------

def test_myers_matches_wagner_fischer_on_random_pairs() -> None:
    """Myers' bit-vector path must equal the reference DP for every random pair.

    A known-answer test alone let a buggy implementation through once (AARDY/AARD
    returned 2 instead of 1), so this compares both paths across many random inputs.
    """
    import random

    from ab_panning_rank.pareto import _levenshtein_wagner_fischer

    rng = random.Random(20261203)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    for _ in range(1500):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        b = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        assert levenshtein_distance(a, b) == _levenshtein_wagner_fischer(a, b), (
            f"mismatch for {a!r} vs {b!r}"
        )


def test_myers_handles_length_asymmetry() -> None:
    """Regression: pattern longer/shorter than text must not shift the score."""
    from ab_panning_rank.pareto import _levenshtein_wagner_fischer

    for a, b in [
        ("AARDY", "AARD"),
        ("AARD", "AARDY"),
        ("ABCDEFGHIJ", "A"),
        ("A", "ABCDEFGHIJ"),
        ("", "ACGT"),
        ("ACGT", ""),
    ]:
        assert levenshtein_distance(a, b) == _levenshtein_wagner_fischer(a, b)


def test_levenshtein_within_agrees_with_distance() -> None:
    """The fast threshold predicate must never contradict the exact distance."""
    import random

    from ab_panning_rank.pareto import levenshtein_within

    rng = random.Random(99)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    for _ in range(1000):
        a = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        b = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        thr = rng.randint(0, 4)
        assert levenshtein_within(a, b, thr) == (levenshtein_distance(a, b) <= thr)


def test_clustering_groups_near_duplicates_and_separates_distant() -> None:
    """Clustering must merge <=2-edit variants and keep a distant clone apart."""
    seqs = [
        "CARDRGSTWYFDYW",
        "CARDRGSTWYFDYF",   # 1 substitution -> same cluster
        "CARDRGSTWYFDYA",   # 1 substitution -> same cluster
        "CQQYNSYPWTFGQG",   # distant -> own cluster
    ]
    ids, reps = cluster_cdr3_levenshtein(seqs, threshold=2)
    assert ids[0] == ids[1] == ids[2]
    assert ids[3] != ids[0]
    assert reps[0] is True
    assert sum(reps) == 2
