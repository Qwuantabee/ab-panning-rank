"""Tests for CPM, log2FC, Fisher's exact test, in-house BH-FDR, and sticky-clone flags."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import false_discovery_control

from ab_panning_rank.enrichment import (
    EnrichmentConfig,
    benjamini_hochberg,
    score_enrichment,
)


def test_benjamini_hochberg_matches_hand_computed_vector_and_scipy() -> None:
    # Hand computation for p = [0.001, 0.041, 0.008, 0.250, 0.039] (m = 5):
    # Sorted p: (0.001, 0.008, 0.039, 0.041, 0.250) at ranks (1, 2, 3, 4, 5)
    # raw = m * p / rank:
    #   rank 1: 5 * 0.001 / 1 = 0.005
    #   rank 2: 5 * 0.008 / 2 = 0.020
    #   rank 3: 5 * 0.039 / 3 = 0.065
    #   rank 4: 5 * 0.041 / 4 = 0.05125  -> step-up forces rank 3 down to 0.05125!
    #   rank 5: 5 * 0.250 / 5 = 0.250
    # Expected q in original order: [0.005, 0.05125, 0.020, 0.250, 0.05125]
    p_vec = np.array([0.001, 0.041, 0.008, 0.250, 0.039])
    expected_q = np.array([0.005, 0.05125, 0.020, 0.250, 0.05125])

    q_inhouse = benjamini_hochberg(p_vec)
    np.testing.assert_allclose(q_inhouse, expected_q, rtol=1e-12, atol=1e-12)

    q_scipy = false_discovery_control(p_vec, method="bh")
    np.testing.assert_allclose(q_inhouse, q_scipy, rtol=1e-12, atol=1e-12)

    assert len(benjamini_hochberg([])) == 0
    with pytest.raises(ValueError):
        benjamini_hochberg([-0.1, 0.5])


def test_enrichment_planted_enriched_sticky_and_monotonic_log2fc() -> None:
    df = pd.DataFrame(
        [
            # Planted enriched binder: monotonic growth across rounds, absent in neg_ctrl
            {
                "clone_id": "C_ENRICHED",
                "cdr3_aa": "AARDYGGYDY",
                "round_0": 10,
                "round_1": 60,
                "round_2": 300,
                "round_3": 1500,
                "neg_ctrl": 5,
            },
            # Planted sticky clone: grows in rounds AND spikes strongly in neg_ctrl
            {
                "clone_id": "C_STICKY",
                "cdr3_aa": "AASTICKYYY",
                "round_0": 10,
                "round_1": 40,
                "round_2": 200,
                "round_3": 800,
                "neg_ctrl": 1200,
            },
            # Background stable/depleted clones providing library depth
            *[
                {
                    "clone_id": f"C_BKG_{i}",
                    "cdr3_aa": f"AABKG{i:05d}",
                    "round_0": 100,
                    "round_1": 95,
                    "round_2": 80,
                    "round_3": 60,
                    "neg_ctrl": 80,
                }
                for i in range(48)
            ],
        ]
    )

    scored = score_enrichment(df, config=EnrichmentConfig(rounds=[0, 1, 2, 3], q_threshold=0.01))

    enriched = scored.loc[scored["clone_id"] == "C_ENRICHED"].iloc[0]
    assert enriched["q_value"] < 0.01
    assert bool(enriched["is_significant"]) is True
    assert bool(enriched["is_sticky"]) is False
    # Monotonic log2FC across increasing rounds
    assert enriched["r1_log2fc"] < enriched["r2_log2fc"] < enriched["r3_log2fc"]
    assert enriched["r3_log2fc"] > 3.0

    sticky = scored.loc[scored["clone_id"] == "C_STICKY"].iloc[0]
    assert bool(sticky["is_sticky"]) is True
    assert bool(sticky["is_significant"]) is False
    assert sticky["neg_log2fc"] > 1.0


def test_enrichment_validation_errors_and_no_neg_ctrl() -> None:
    df = pd.DataFrame(
        {
            "clone_id": ["A", "B"],
            "round_0": [10, 90],
            "round_1": [50, 50],
        }
    )
    scored = score_enrichment(df, config=EnrichmentConfig(rounds=[0, 1]))
    assert bool(scored["is_sticky"].any()) is False

    with pytest.raises(KeyError):
        score_enrichment(df, config=EnrichmentConfig(rounds=[0, 1, 2]))

    bad_df = df.copy()
    bad_df.loc[0, "round_0"] = -5
    with pytest.raises(ValueError):
        score_enrichment(bad_df, config=EnrichmentConfig(rounds=[0, 1]))
