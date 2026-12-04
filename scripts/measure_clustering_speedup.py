"""Measure the TRUE clustering speedup: original (Wagner-Fischer, no bucketing) vs current.

Earlier attempts at this comparison were wrong twice over:
  1. The "before" curve in make_figures.py was a single-point calibration, not measured.
  2. A "naive" reimplementation that calls `levenshtein_distance` is NOT the old code: that
     helper is now Myers bit-parallel, so the baseline inherited the optimization under test.

This script implements the original algorithm exactly as it was -- pure Wagner-Fischer DP in
Python, full scan over every representative, no length bucketing -- and times it against the
current implementation on IDENTICAL data.

Run: PYTHONPATH=src python scripts/measure_clustering_speedup.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ab_panning_rank.pareto import cluster_cdr3_levenshtein  # noqa: E402

AAS = "ACDEFGHIKLMNPQRSTVWY"


def levenshtein_wagner_fischer(a: str, b: str) -> int:
    """The ORIGINAL distance: classic DP, O(min(m,n)) space, pure Python loops."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def cluster_original(seqs: list[str], threshold: int = 2):
    """The ORIGINAL clustering: WF distance, full representative scan, no bucketing."""
    reps: list[tuple[int, str]] = []
    ids: list[int] = []
    is_rep: list[bool] = []
    for seq in seqs:
        clean = seq.strip().upper()
        matched = None
        for cid, rep in reps:
            if abs(len(clean) - len(rep)) <= threshold and \
                    levenshtein_wagner_fischer(clean, rep) <= threshold:
                matched = cid
                break
        if matched is not None:
            ids.append(matched)
            is_rep.append(False)
        else:
            cid = len(reps) + 1
            reps.append((cid, clean))
            ids.append(cid)
            is_rep.append(True)
    return ids, is_rep, len(reps)


def random_dataset(n: int, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    return ["".join(rng.choice(list(AAS), size=14)) for _ in range(n)]


def family_dataset(n_target: int, seed: int = 0) -> list[str]:
    rng = np.random.default_rng(seed)
    out: list[str] = []
    while len(out) < n_target:
        parent = "".join(rng.choice(list(AAS), size=14))
        for _ in range(int(rng.integers(8, 13))):
            s = list(parent)
            for _ in range(int(rng.integers(0, 3))):
                i = int(rng.integers(0, len(s)))
                s[i] = AAS[int(rng.integers(0, 20))]
            out.append("".join(s))
            if len(out) >= n_target:
                break
    return out[:n_target]


def main() -> None:
    print(f"{'data':>8} {'clones':>7} {'reps':>6} {'original s':>11} "
          f"{'current s':>10} {'speedup':>8} {'ids==':>6}")
    for label, build in (("random", random_dataset), ("family", family_dataset)):
        for n in (1000, 2500):
            data = build(n, seed=0)

            t0 = time.perf_counter()
            o_ids, o_reps, n_reps = cluster_original(data)
            orig_s = time.perf_counter() - t0

            t0 = time.perf_counter()
            c_ids, c_reps = cluster_cdr3_levenshtein(data, threshold=2)
            cur_s = time.perf_counter() - t0

            same = o_ids == c_ids and o_reps == c_reps
            print(f"{label:>8} {n:>7} {n_reps:>6} {orig_s:>11.2f} "
                  f"{cur_s:>10.3f} {orig_s/cur_s:>7.2f}x {str(same):>6}")


if __name__ == "__main__":
    main()
