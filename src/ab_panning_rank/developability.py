"""Biochemical developability liability scanning and physicochemical metrics."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import pandas as pd

logger = logging.getLogger(__name__)

# Kyte & Doolittle (1982) hydropathy scale
KYTE_DOOLITTLE: dict[str, float] = {
    "A": 1.8,
    "C": 2.5,
    "D": -3.5,
    "E": -3.5,
    "F": 2.8,
    "G": -0.4,
    "H": -3.2,
    "I": 4.5,
    "K": -3.9,
    "L": 3.8,
    "M": 1.9,
    "N": -3.5,
    "P": -1.6,
    "Q": -3.5,
    "R": -4.5,
    "S": -0.8,
    "T": -0.7,
    "V": 4.2,
    "W": -0.9,
    "Y": -1.3,
}

HYDROPHOBIC_RESIDUES: frozenset[str] = frozenset(
    aa for aa, kd in KYTE_DOOLITTLE.items() if kd > 0.0
)

# Documented Lehninger / EMBOSS-compatible pKa table for Henderson-Hasselbalch net charge
PKA_N_TERM = 9.69
PKA_C_TERM = 2.34
PKA_POSITIVE_SIDECHAINS: dict[str, float] = {
    "K": 10.53,
    "R": 12.48,
    "H": 6.00,
}
PKA_NEGATIVE_SIDECHAINS: dict[str, float] = {
    "D": 3.86,
    "E": 4.25,
    "C": 8.33,
    "Y": 10.07,
}

# Lookahead patterns preserve overlapping matches and exact 0-based start indices
GLYCOSYLATION_RE = re.compile(r"(?=(N[^P][ST]))")
DEAMIDATION_RE = re.compile(r"(?=(N[GST]))")
ISOMERISATION_RE = re.compile(r"(?=(D[GS]))")


@dataclass(frozen=True)
class DevelopabilityReport:
    """Biochemical developability assessment for one antibody/VHH amino-acid sequence."""

    sequence: str
    length: int
    glycosylation_sites: tuple[int, ...]
    deamidation_sites: tuple[int, ...]
    isomerisation_sites: tuple[int, ...]
    exposed_oxidation_sites: tuple[int, ...]
    cys_count: int
    cys_sites: tuple[int, ...]
    unpaired_cys: bool
    net_charge_ph74: float
    gravy: float
    longest_hydrophobic_patch: int
    liability_penalties: dict[str, float]
    total_penalty: float
    developability_score: float


def compute_gravy(seq: str) -> float:
    """Compute Kyte-Doolittle Grand Average of Hydropathy (GRAVY)."""
    clean = seq.strip().upper()
    if not clean:
        return 0.0
    scores = [KYTE_DOOLITTLE[aa] for aa in clean if aa in KYTE_DOOLITTLE]
    if not scores:
        return 0.0
    return sum(scores) / len(scores)


def compute_longest_hydrophobic_patch(seq: str) -> int:
    """Return length of longest contiguous run of hydrophobic (KD > 0) residues."""
    clean = seq.strip().upper()
    best = 0
    cur = 0
    for aa in clean:
        if aa in HYDROPHOBIC_RESIDUES:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def compute_net_charge(seq: str, *, ph: float = 7.4) -> float:
    """Compute net peptide/protein charge at the given pH via Henderson-Hasselbalch."""
    clean = seq.strip().upper()
    if not clean:
        return 0.0

    # N-terminus (+1 when protonated) and C-terminus (-1 when deprotonated)
    charge = 1.0 / (1.0 + 10.0 ** (ph - PKA_N_TERM))
    charge -= 1.0 / (1.0 + 10.0 ** (PKA_C_TERM - ph))

    for aa in clean:
        if aa in PKA_POSITIVE_SIDECHAINS:
            pka = PKA_POSITIVE_SIDECHAINS[aa]
            charge += 1.0 / (1.0 + 10.0 ** (ph - pka))
        elif aa in PKA_NEGATIVE_SIDECHAINS:
            pka = PKA_NEGATIVE_SIDECHAINS[aa]
            charge -= 1.0 / (1.0 + 10.0 ** (pka - ph))
    return charge


def find_exposed_oxidation_sites(
    seq: str,
    *,
    window_radius: int = 2,
    kd_threshold: float = 0.0,
) -> tuple[int, ...]:
    """Identify Met/Trp residues in locally hydrophilic (solvent-exposed proxy) windows."""
    clean = seq.strip().upper()
    n = len(clean)
    sites: list[int] = []
    for idx, aa in enumerate(clean):
        if aa not in ("M", "W"):
            continue
        start = max(0, idx - window_radius)
        end = min(n, idx + window_radius + 1)
        window = [KYTE_DOOLITTLE[res] for res in clean[start:end] if res in KYTE_DOOLITTLE]
        local_kd = (sum(window) / len(window)) if window else 0.0
        if local_kd < kd_threshold:
            sites.append(idx)
    return tuple(sites)


def assess_developability(sequence: str) -> DevelopabilityReport:
    """Scan an antibody/VHH sequence for sequence liabilities and biophysical metrics."""
    clean = sequence.strip().upper()
    if not clean:
        raise ValueError("Cannot assess developability of an empty amino-acid sequence.")

    glyc_sites = tuple(m.start() for m in GLYCOSYLATION_RE.finditer(clean))
    deam_sites = tuple(m.start() for m in DEAMIDATION_RE.finditer(clean))
    iso_sites = tuple(m.start() for m in ISOMERISATION_RE.finditer(clean))
    ox_sites = find_exposed_oxidation_sites(clean)
    cys_sites = tuple(idx for idx, aa in enumerate(clean) if aa == "C")
    cys_count = len(cys_sites)
    unpaired_cys = (cys_count % 2) == 1

    net_charge = compute_net_charge(clean, ph=7.4)
    gravy = compute_gravy(clean)
    max_patch = compute_longest_hydrophobic_patch(clean)

    # Per-liability penalty breakdown (0 = ideal, subtracted from 100)
    ng_count = sum(1 for idx in deam_sites if clean[idx : idx + 2] == "NG")
    ns_nt_count = len(deam_sites) - ng_count

    penalties: dict[str, float] = {
        "glycosylation": round(15.0 * len(glyc_sites), 3),
        "unpaired_cys": 25.0 if unpaired_cys else 0.0,
        "deamidation": round(8.0 * ng_count + 4.0 * ns_nt_count, 3),
        "isomerisation": round(6.0 * len(iso_sites), 3),
        "oxidation": round(3.0 * len(ox_sites), 3),
        "extreme_charge": round(max(0.0, (abs(net_charge) - 8.0) * 2.0), 3),
        "hydrophobicity": round(
            (5.0 if gravy > 0.3 else 0.0) + (4.0 if max_patch >= 6 else 0.0), 3
        ),
    }
    total_penalty = round(sum(penalties.values()), 3)
    dev_score = round(max(0.0, min(100.0, 100.0 - total_penalty)), 3)

    return DevelopabilityReport(
        sequence=clean,
        length=len(clean),
        glycosylation_sites=glyc_sites,
        deamidation_sites=deam_sites,
        isomerisation_sites=iso_sites,
        exposed_oxidation_sites=ox_sites,
        cys_count=cys_count,
        cys_sites=cys_sites,
        unpaired_cys=unpaired_cys,
        net_charge_ph74=round(net_charge, 4),
        gravy=round(gravy, 4),
        longest_hydrophobic_patch=max_patch,
        liability_penalties=penalties,
        total_penalty=total_penalty,
        developability_score=dev_score,
    )


def score_developability_df(
    df: pd.DataFrame,
    *,
    seq_col: str = "aa_seq",
) -> pd.DataFrame:
    """Annotate every row in a DataFrame with developability liabilities and 0-100 score."""
    if seq_col not in df.columns:
        raise KeyError(f"Sequence column {seq_col!r} not found in DataFrame columns.")

    out = df.copy()
    cache: dict[str, DevelopabilityReport] = {}
    reports: list[DevelopabilityReport] = []
    for raw_seq in out[seq_col].astype(str):
        key = raw_seq.strip().upper()
        if key not in cache:
            cache[key] = assess_developability(key)
        reports.append(cache[key])

    out["n_glycosylation"] = [len(r.glycosylation_sites) for r in reports]
    out["n_deamidation"] = [len(r.deamidation_sites) for r in reports]
    out["n_isomerisation"] = [len(r.isomerisation_sites) for r in reports]
    out["n_exposed_oxidation"] = [len(r.exposed_oxidation_sites) for r in reports]
    out["cys_count"] = [r.cys_count for r in reports]
    out["unpaired_cys"] = [r.unpaired_cys for r in reports]
    out["net_charge_ph74"] = [r.net_charge_ph74 for r in reports]
    out["gravy"] = [r.gravy for r in reports]
    out["longest_hydrophobic_patch"] = [r.longest_hydrophobic_patch for r in reports]
    out["liability_penalty"] = [r.total_penalty for r in reports]
    out["developability_score"] = [r.developability_score for r in reports]
    return out
