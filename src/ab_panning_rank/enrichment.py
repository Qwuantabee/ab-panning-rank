"""Panning enrichment: CPM, log2FC, Fisher's exact test, BH-FDR, and sticky clones."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy.stats import fisher_exact

logger = logging.getLogger(__name__)


class EnrichmentConfig(BaseModel):
    """Configuration for enrichment scoring and sticky-clone flagging."""

    rounds: list[int] = Field(default_factory=lambda: [0, 1, 2, 3])
    pseudocount: float = Field(default=1.0, gt=0.0)
    q_threshold: float = Field(default=0.01, gt=0.0, le=1.0)
    sticky_log2fc_threshold: float = Field(default=1.0)
    sticky_min_cpm: float = Field(default=50.0, ge=0.0)


def resolve_round_column(df: pd.DataFrame, round_idx: int) -> str:
    """Resolve the count column name for a given panning round index."""
    candidates = [
        f"round_{round_idx}",
        f"round{round_idx}",
        f"r{round_idx}",
        f"R{round_idx}",
        f"Round{round_idx}",
        str(round_idx),
    ]
    for name in candidates:
        if name in df.columns:
            return name
    raise KeyError(
        f"Count column for round {round_idx} not found; tried {candidates} in {list(df.columns)}"
    )


def resolve_neg_ctrl_column(df: pd.DataFrame) -> str | None:
    """Resolve an optional negative-control / blank library count column."""
    for name in ("neg_ctrl", "negative_control", "blank", "NegCtrl", "ctrl"):
        if name in df.columns:
            return name
    return None


def compute_cpm(counts: np.ndarray | pd.Series) -> np.ndarray:
    """Compute Counts Per Million (CPM) for a single library vector."""
    arr = np.asarray(counts, dtype=np.float64)
    total = float(arr.sum())
    if total <= 0.0:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr / total) * 1_000_000.0


def compute_log2fc(
    target_cpm: np.ndarray,
    baseline_cpm: np.ndarray,
    *,
    pseudocount: float = 1.0,
) -> np.ndarray:
    """Compute pseudocount-regularised log2 fold-change vs baseline CPM."""
    return np.log2((target_cpm + pseudocount) / (baseline_cpm + pseudocount))


def benjamini_hochberg(p_values: np.ndarray | list[float] | pd.Series) -> np.ndarray:
    """Compute Benjamini-Hochberg FDR adjusted q-values in-house.

    Implements the step-up procedure of Benjamini & Hochberg (1995):
    q_(k) = min_{j >= k} min(1, m * p_(j) / j) for 1-indexed sorted p-values.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return np.empty(0, dtype=np.float64)
    if np.any((p < 0.0) | (p > 1.0) | np.isnan(p)):
        raise ValueError("All p-values must be finite and in [0, 1].")

    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = (sorted_p * float(m)) / ranks

    # Enforce monotonicity from largest p-value down to smallest, capped at 1.0
    q_sorted = np.minimum(1.0, np.minimum.accumulate(raw_q[::-1])[::-1])
    q_values = np.empty(m, dtype=np.float64)
    q_values[order] = q_sorted
    return q_values


def fisher_exact_vs_baseline(
    target_counts: np.ndarray,
    baseline_counts: np.ndarray,
) -> np.ndarray:
    """Compute two-sided Fisher's exact p-values for each clone vs baseline library."""
    t_arr = np.asarray(target_counts, dtype=np.int64)
    b_arr = np.asarray(baseline_counts, dtype=np.int64)
    total_t = int(t_arr.sum())
    total_b = int(b_arr.sum())

    if total_t == 0 or total_b == 0:
        return np.ones(len(t_arr), dtype=np.float64)

    p_values = np.ones(len(t_arr), dtype=np.float64)
    for idx in range(len(t_arr)):
        c_t = int(t_arr[idx])
        c_b = int(b_arr[idx])
        if c_t == 0 and c_b == 0:
            p_values[idx] = 1.0
            continue
        table = np.array(
            [
                [c_t, max(0, total_t - c_t)],
                [c_b, max(0, total_b - c_b)],
            ],
            dtype=np.int64,
        )
        _, p_val = fisher_exact(table, alternative="two-sided")
        p_values[idx] = float(p_val)
    return p_values


def score_enrichment(
    counts_df: pd.DataFrame,
    config: EnrichmentConfig | None = None,
) -> pd.DataFrame:
    """Score panning round CPMs, log2FC, Fisher exact p-values, BH q-values, and sticky clones."""
    cfg = config or EnrichmentConfig()
    if len(cfg.rounds) < 2:
        raise ValueError("At least two rounds (baseline and target) are required.")

    df = counts_df.copy()
    baseline_round = cfg.rounds[0]
    final_round = cfg.rounds[-1]

    round_cols = {r: resolve_round_column(df, r) for r in cfg.rounds}
    for col in round_cols.values():
        if (df[col] < 0).any():
            raise ValueError(f"Negative counts found in column {col!r}")

    cpm_map: dict[int, np.ndarray] = {}
    for r, col in round_cols.items():
        cpm = compute_cpm(df[col])
        cpm_map[r] = cpm
        df[f"r{r}_cpm"] = cpm

    base_cpm = cpm_map[baseline_round]
    for r in cfg.rounds[1:]:
        df[f"r{r}_log2fc"] = compute_log2fc(
            cpm_map[r], base_cpm, pseudocount=cfg.pseudocount
        )

    final_col = round_cols[final_round]
    base_col = round_cols[baseline_round]
    p_values = fisher_exact_vs_baseline(
        df[final_col].to_numpy(dtype=np.int64),
        df[base_col].to_numpy(dtype=np.int64),
    )
    q_values = benjamini_hochberg(p_values)
    df["p_value"] = p_values
    df["q_value"] = q_values

    neg_col = resolve_neg_ctrl_column(df)
    if neg_col is not None:
        neg_cpm = compute_cpm(df[neg_col])
        neg_log2fc = compute_log2fc(neg_cpm, base_cpm, pseudocount=cfg.pseudocount)
        df["neg_cpm"] = neg_cpm
        df["neg_log2fc"] = neg_log2fc
        df["is_sticky"] = (neg_log2fc >= cfg.sticky_log2fc_threshold) & (
            neg_cpm >= cfg.sticky_min_cpm
        )
    else:
        df["neg_cpm"] = 0.0
        df["neg_log2fc"] = 0.0
        df["is_sticky"] = False

    final_log2fc_col = f"r{final_round}_log2fc"
    df["is_significant"] = (
        (df["q_value"] < cfg.q_threshold)
        & (df[final_log2fc_col] > 0.0)
        & (~df["is_sticky"])
    )

    logger.info(
        "Scored %d clones across rounds %s: significant=%d (q<%.3g), sticky=%d",
        len(df),
        cfg.rounds,
        int(df["is_significant"].sum()),
        cfg.q_threshold,
        int(df["is_sticky"].sum()),
    )
    return df
