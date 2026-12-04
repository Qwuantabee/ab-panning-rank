"""Multi-objective Pareto frontier ranking and CDR3 Levenshtein clonotype clustering."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_LOG2FC_COL_RE = re.compile(r"^r(\d+)_log2fc$")


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance.

    Uses Myers' bit-parallel algorithm for sequences up to 63 characters, which is
    exact and O(len) with word-level operations, then falls back to Wagner-Fischer for
    longer inputs. Both paths return identical values.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) <= 63 and len(b) <= 63:
        return _levenshtein_myers(a, b)
    return _levenshtein_wagner_fischer(a, b)


def _levenshtein_wagner_fischer(a: str, b: str) -> int:
    """Classic Wagner-Fischer DP in O(min(m, n)) space."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _levenshtein_myers(pattern: str, text: str) -> int:
    """Exact edit distance via Myers' bit-vector algorithm (Myers 1999).

    `pattern` is the shorter side held in the bit vectors; `text` is streamed one
    character at a time. Each step updates the vertical/horizontal positive and
    negative delta vectors. The running score is adjusted by the high bit of the
    horizontal deltas, giving the exact distance without any backtracking.
    """
    m = len(pattern)
    if m == 0:
        return len(text)

    mask = (1 << m) - 1
    last = 1 << (m - 1)

    peq: dict[str, int] = {}
    for i, ch in enumerate(pattern):
        peq[ch] = peq.get(ch, 0) | (1 << i)

    pv = mask
    mv = 0
    score = m

    for ch in text:
        eq = peq.get(ch, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq

        ph = mv | ~(xh | pv)
        mh = pv & xh

        if ph & last:
            score += 1
        elif mh & last:
            score -= 1

        ph = ((ph << 1) | 1) & mask
        mh = (mh << 1) & mask

        pv = (mh | ~(xv | ph)) & mask
        mv = ph & xv & mask

    return score


def levenshtein_within(a: str, b: str, threshold: int) -> bool:
    """True iff edit distance(a, b) <= threshold.

    Applies cheap exact lower bounds first, so most dissimilar pairs are rejected in
    O(alphabet) without running the DP. The bounds never reject a true match.
    """
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > threshold:
        return False
    if threshold == 0:
        return False

    # Multiset lower bound: each edit changes the character histogram by at most one
    # insert/delete, so the distance is at least half the L1 histogram difference.
    if la <= 64 and lb <= 64:
        from collections import Counter

        ca, cb = Counter(a), Counter(b)
        diff = 0
        for ch in ca.keys() | cb.keys():
            diff += abs(ca.get(ch, 0) - cb.get(ch, 0))
        if (diff + 1) // 2 > threshold:
            return False

    return levenshtein_distance(a, b) <= threshold


def dominates(
    a: Sequence[float],
    b: Sequence[float],
    *,
    maximize: Sequence[bool],
) -> bool:
    """Return True iff objective vector `a` Pareto-dominates `b`."""
    if len(a) != len(b) or len(a) != len(maximize):
        raise ValueError("Objective vectors and maximize flags must have identical length.")

    strictly_better = False
    for va, vb, is_max in zip(a, b, maximize, strict=True):
        if is_max:
            if va < vb:
                return False
            if va > vb:
                strictly_better = True
        else:
            if va > vb:
                return False
            if va < vb:
                strictly_better = True
    return strictly_better


def compute_combined_risk(
    neg_log2fc: np.ndarray | pd.Series | float,
    liability_penalty: np.ndarray | pd.Series | float,
    *,
    neg_weight: float = 10.0,
) -> np.ndarray | float:
    """Combine negative-control enrichment and biochemical liability penalties into risk."""
    if isinstance(neg_log2fc, (int, float)) and isinstance(liability_penalty, (int, float)):
        return max(0.0, float(neg_log2fc)) * neg_weight + float(liability_penalty)
    neg_arr = np.maximum(0.0, np.asarray(neg_log2fc, dtype=np.float64))
    liab_arr = np.asarray(liability_penalty, dtype=np.float64)
    return neg_arr * neg_weight + liab_arr


def pareto_frontier(
    points: Sequence[tuple[float, float]],
) -> list[int]:
    """Compute indices of the non-dominated Pareto frontier in O(n log n).

    Maximises objective 0 (Round3 log2FC) and minimises objective 1 (combined risk:
    negative-control enrichment + developability liabilities).
    """
    n = len(points)
    if n == 0:
        return []

    # Sort descending by obj0 (log2FC), ascending by obj1 (risk), preserving input index
    order = sorted(range(n), key=lambda idx: (-points[idx][0], points[idx][1], idx))

    frontier: list[int] = []
    min_risk = float("inf")
    last_kept: tuple[float, float] | None = None

    for idx in order:
        f_val, r_val = points[idx]
        if r_val < min_risk:
            frontier.append(idx)
            min_risk = r_val
            last_kept = (f_val, r_val)
        elif last_kept is not None and f_val == last_kept[0] and r_val == last_kept[1]:
            frontier.append(idx)

    return frontier


def pareto_frontier_general(
    points: Sequence[Sequence[float]],
    *,
    maximize: Sequence[bool],
) -> list[int]:
    """General O(n^2) Pareto frontier using explicit pairwise `dominates` checks."""
    n = len(points)
    frontier: list[int] = []
    for i in range(n):
        pi = points[i]
        dominated = False
        for j in range(n):
            if i != j and dominates(points[j], pi, maximize=maximize):
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    return frontier


def assign_pareto_ranks(points: Sequence[tuple[float, float]]) -> list[int]:
    """Assign 1-based Pareto front ranks by iterative frontier peeling."""
    n = len(points)
    ranks = [0] * n
    remaining = list(range(n))
    current_rank = 1

    while remaining:
        sub_points = [points[i] for i in remaining]
        front_sub_idx = pareto_frontier(sub_points)
        front_set = set(front_sub_idx)
        next_remaining: list[int] = []
        for pos, orig_idx in enumerate(remaining):
            if pos in front_set:
                ranks[orig_idx] = current_rank
            else:
                next_remaining.append(orig_idx)
        remaining = next_remaining
        current_rank += 1

    return ranks


def cluster_cdr3_levenshtein(
    cdr3_sequences: Sequence[str],
    *,
    threshold: int = 2,
) -> tuple[list[int], list[bool]]:
    """Greedy-centroid CDR3 clustering at Levenshtein distance <= threshold.

    Assumes sequences are ordered by descending priority (e.g. Pareto rank, log2FC).
    Returns (cluster_ids, is_representative).
    """
    if threshold < 0:
        raise ValueError("Levenshtein clustering threshold must be >= 0.")

    representatives: list[tuple[int, str]] = []
    # Bucket representative indices by sequence length so each query only scans the
    # length band that can satisfy |len_a - len_b| <= threshold. Without this the
    # greedy scan is O(n * reps); with it, most reps are skipped without a DP call.
    by_length: dict[int, list[int]] = {}
    cluster_ids: list[int] = []
    is_rep: list[bool] = []

    for seq in cdr3_sequences:
        clean = seq.strip().upper()
        matched_cluster: int | None = None
        matched_idx = -1
        n_len = len(clean)
        for length in range(n_len - threshold, n_len + threshold + 1):
            for idx in by_length.get(length, ()):
                if matched_cluster is not None and idx > matched_idx:
                    continue
                cid, rep_seq = representatives[idx]
                if levenshtein_within(clean, rep_seq, threshold):
                    matched_cluster = cid
                    matched_idx = idx
                    # Representatives are appended in increasing index order, so the
                    # first hit inside a length band is the earliest-index match.
                    break
            if matched_cluster is not None:
                break
        if matched_cluster is not None:
            cluster_ids.append(matched_cluster)
            is_rep.append(False)
        else:
            new_cid = len(representatives) + 1
            representatives.append((new_cid, clean))
            by_length.setdefault(n_len, []).append(len(representatives) - 1)
            cluster_ids.append(new_cid)
            is_rep.append(True)

    return cluster_ids, is_rep


def _detect_final_log2fc_col(df: pd.DataFrame) -> str:
    matches: list[tuple[int, str]] = []
    for col in df.columns:
        m = _LOG2FC_COL_RE.match(col)
        if m:
            matches.append((int(m.group(1)), col))
    if not matches:
        raise KeyError("No round log2FC column (e.g. 'r3_log2fc') found in scored table.")
    matches.sort(key=lambda item: item[0])
    return matches[-1][1]


def select_leads(
    scored_df: pd.DataFrame,
    *,
    top_n: int = 20,
    q_threshold: float = 0.01,
    min_dev_score: float = 0.0,
    edit_threshold: int = 2,
    log2fc_col: str | None = None,
    cdr3_col: str = "cdr3_aa",
) -> pd.DataFrame:
    """Filter enriched non-sticky clones, compute Pareto frontier, cluster CDR3s, select leads."""
    if top_n <= 0:
        raise ValueError("top_n must be > 0.")

    target_fc_col = log2fc_col or _detect_final_log2fc_col(scored_df)
    if cdr3_col not in scored_df.columns:
        raise KeyError(f"CDR3 column {cdr3_col!r} not found in scored DataFrame.")

    df = scored_df.copy()
    is_sticky = (
        df["is_sticky"].astype(bool)
        if "is_sticky" in df.columns
        else pd.Series(False, index=df.index)
    )
    neg_log2fc = (
        df["neg_log2fc"].astype(float)
        if "neg_log2fc" in df.columns
        else pd.Series(0.0, index=df.index)
    )
    if "liability_penalty" in df.columns:
        liab_penalty = df["liability_penalty"].astype(float)
    elif "developability_score" in df.columns:
        liab_penalty = 100.0 - df["developability_score"].astype(float)
    else:
        liab_penalty = pd.Series(0.0, index=df.index)

    dev_score = (
        df["developability_score"].astype(float)
        if "developability_score" in df.columns
        else 100.0 - liab_penalty
    )

    df["combined_risk"] = compute_combined_risk(neg_log2fc, liab_penalty)

    mask = (
        (df["q_value"].astype(float) < q_threshold)
        & (~is_sticky)
        & (df[target_fc_col].astype(float) > 0.0)
        & (dev_score >= min_dev_score)
    )
    candidates = df.loc[mask].copy()
    if candidates.empty:
        return candidates

    points = list(
        zip(
            candidates[target_fc_col].astype(float).tolist(),
            candidates["combined_risk"].astype(float).tolist(),
            strict=True,
        )
    )
    candidates["pareto_rank"] = assign_pareto_ranks(points)
    candidates["is_pareto_optimal"] = candidates["pareto_rank"] == 1

    sort_cols = ["pareto_rank", target_fc_col, "developability_score", "q_value"]
    ascending = [True, False, False, True]
    if "developability_score" not in candidates.columns:
        sort_cols = ["pareto_rank", target_fc_col, "q_value"]
        ascending = [True, False, True]
    candidates = candidates.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)

    cluster_ids, is_rep = cluster_cdr3_levenshtein(
        candidates[cdr3_col].astype(str).tolist(),
        threshold=edit_threshold,
    )
    candidates["cluster_id"] = cluster_ids
    candidates["is_cluster_rep"] = is_rep

    cluster_sizes = candidates.groupby("cluster_id")[cdr3_col].transform("count")
    candidates["cluster_size"] = cluster_sizes

    leads = candidates.loc[candidates["is_cluster_rep"]].head(top_n).copy().reset_index(drop=True)
    leads.insert(0, "lead_rank", range(1, len(leads) + 1))

    logger.info(
        "Selected %d diverse leads (from %d enriched non-sticky clones, %d clusters; "
        "pareto_frontier=%d)",
        len(leads),
        len(candidates),
        int(candidates["cluster_id"].nunique()),
        int(leads["is_pareto_optimal"].sum()),
    )
    return leads
