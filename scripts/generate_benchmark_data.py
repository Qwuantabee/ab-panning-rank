"""Deterministic synthetic benchmark data generator for ab-panning-rank (seed=42)."""

from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

# Realistic camelid VHH scaffold (IMGT-compatible FR1..FR3 + FR4)
VHH_FR1_FR3 = (
    "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYC"
)
VHH_FR4_VARIANTS = ("WGQGTQVTVSS", "WGRGTQVTVSS", "WGKGTQVTVSS")

# Deterministic codon mapping (single primary codon per AA for clean synthetic ORF)
AA_TO_CODON: dict[str, str] = {
    "A": "GCC", "C": "TGC", "D": "GAC", "E": "GAG", "F": "TTC",
    "G": "GGC", "H": "CAC", "I": "ATC", "K": "AAG", "L": "CTG",
    "M": "ATG", "N": "AAC", "P": "CCG", "Q": "CAG", "R": "CGC",
    "S": "AGC", "T": "ACC", "V": "GTG", "W": "TGG", "Y": "TAC",
}

CLEAN_CDR3_ALPHABET = list("ADEFGHIKLQRSTVY")
BASES = ("A", "C", "G", "T")
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def revcomp(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def aa_to_dna(aa_seq: str) -> str:
    return "".join(AA_TO_CODON[aa] for aa in aa_seq)


def _sample_clean_cdr3(rng: np.random.Generator, length: int) -> str:
    """Generate a CDR3 without accidental glycosylation, NG/NS/NT, DG/DS, or Cys."""
    chars: list[str] = []
    for _ in range(length):
        for _attempt in range(25):
            aa = str(rng.choice(CLEAN_CDR3_ALPHABET))
            prev = chars[-1] if chars else ""
            if prev == "D" and aa in ("G", "S"):
                continue
            chars.append(aa)
            break
    # Prefix AA (IMGT 105-106) typical of camelid VHH
    return "AA" + "".join(chars[2:])


def _mutate_aa(rng: np.random.Generator, seq: str, n_edits: int = 1) -> str:
    chars = list(seq)
    positions = rng.choice(
        np.arange(2, len(chars) - 1),
        size=min(n_edits, len(chars) - 3),
        replace=False,
    )
    for pos in positions:
        orig = chars[int(pos)]
        choices = [aa for aa in CLEAN_CDR3_ALPHABET if aa != orig]
        chars[int(pos)] = str(rng.choice(choices))
    return "".join(chars)


def _build_clones(rng: np.random.Generator) -> tuple[pd.DataFrame, list[str]]:
    """Generate 2,500 VHH clones spanning background, enriched, liable, variant, and sticky."""
    rows: list[dict[str, object]] = []
    dna_templates: list[str] = []
    used_cdr3: set[str] = set()

    def next_unique_cdr3(length: int) -> str:
        while True:
            cand = _sample_clean_cdr3(rng, length)
            if cand not in used_cdr3:
                used_cdr3.add(cand)
                return cand

    # 1. 30 clean high-developability target-specific enriched clones
    top_clean_cdr3s: list[str] = []
    for i in range(30):
        cdr3 = next_unique_cdr3(int(rng.integers(11, 20)))
        top_clean_cdr3s.append(cdr3)
        fr4 = VHH_FR4_VARIANTS[i % len(VHH_FR4_VARIANTS)]
        aa_seq = VHH_FR1_FR3 + cdr3 + fr4
        r0 = int(rng.integers(5, 18))
        r1 = int(r0 * rng.uniform(2.5, 4.5))
        r2 = int(r1 * rng.uniform(2.5, 4.5))
        r3 = int(r2 * rng.uniform(2.5, 4.5))
        neg = int(rng.integers(0, max(2, r0 // 2)))
        rows.append(
            {
                "clone_id": f"VHH_CLEAN_{i+1:04d}",
                "aa_seq": aa_seq,
                "cdr3_aa": cdr3,
                "round_0": r0,
                "round_1": r1,
                "round_2": r2,
                "round_3": r3,
                "neg_ctrl": neg,
            }
        )
        dna_templates.append(aa_to_dna(aa_seq))

    # 2. 15 somatic variants within 1-2 AA edits of the top 15 clean clones
    for i in range(15):
        parent = top_clean_cdr3s[i]
        variant_cdr3 = _mutate_aa(rng, parent, n_edits=1 if i % 2 == 0 else 2)
        if variant_cdr3 in used_cdr3:
            variant_cdr3 = _mutate_aa(rng, parent, n_edits=2)
        used_cdr3.add(variant_cdr3)
        fr4 = VHH_FR4_VARIANTS[i % len(VHH_FR4_VARIANTS)]
        aa_seq = VHH_FR1_FR3 + variant_cdr3 + fr4
        r0 = int(rng.integers(4, 12))
        r1 = int(r0 * rng.uniform(2.0, 3.2))
        r2 = int(r1 * rng.uniform(2.0, 3.2))
        r3 = int(r2 * rng.uniform(2.0, 3.0))
        neg = int(rng.integers(0, max(2, r0 // 2)))
        rows.append(
            {
                "clone_id": f"VHH_SOMVAR_{i+1:04d}",
                "aa_seq": aa_seq,
                "cdr3_aa": variant_cdr3,
                "round_0": r0,
                "round_1": r1,
                "round_2": r2,
                "round_3": r3,
                "neg_ctrl": neg,
            }
        )
        dna_templates.append(aa_to_dna(aa_seq))

    # 3. 20 enriched clones carrying biochemical liabilities (glycosylation, NG, DG, Cys, M/W)
    liability_motifs = ("NKT", "NGY", "DGY", "CAY", "DKMGD", "NLTDS", "IIIILV")
    for i in range(20):
        base = list(next_unique_cdr3(15))
        motif = liability_motifs[i % len(liability_motifs)]
        insert_pos = 4
        base[insert_pos : insert_pos + len(motif)] = list(motif)
        cdr3 = "".join(base)
        while cdr3 in used_cdr3:
            cdr3 = cdr3[:-1] + str(rng.choice(CLEAN_CDR3_ALPHABET))
        used_cdr3.add(cdr3)
        aa_seq = VHH_FR1_FR3 + cdr3 + VHH_FR4_VARIANTS[0]
        r0 = int(rng.integers(6, 20))
        r1 = int(r0 * rng.uniform(2.2, 3.8))
        r2 = int(r1 * rng.uniform(2.2, 3.8))
        r3 = int(r2 * rng.uniform(2.2, 3.8))
        neg = int(rng.integers(1, max(3, r0 // 2)))
        rows.append(
            {
                "clone_id": f"VHH_LIAB_{i+1:04d}",
                "aa_seq": aa_seq,
                "cdr3_aa": cdr3,
                "round_0": r0,
                "round_1": r1,
                "round_2": r2,
                "round_3": r3,
                "neg_ctrl": neg,
            }
        )
        dna_templates.append(aa_to_dna(aa_seq))

    # 4. 25 sticky / plastic-binding clones (strongly enriched in neg_ctrl AND panning rounds)
    for i in range(25):
        cdr3 = next_unique_cdr3(int(rng.integers(10, 18)))
        aa_seq = VHH_FR1_FR3 + cdr3 + VHH_FR4_VARIANTS[1]
        r0 = int(rng.integers(8, 25))
        r1 = int(r0 * rng.uniform(2.5, 4.0))
        r2 = int(r1 * rng.uniform(2.5, 4.0))
        r3 = int(r2 * rng.uniform(2.0, 3.5))
        neg = int(r0 * rng.uniform(6.0, 15.0))
        rows.append(
            {
                "clone_id": f"VHH_STICKY_{i+1:04d}",
                "aa_seq": aa_seq,
                "cdr3_aa": cdr3,
                "round_0": r0,
                "round_1": r1,
                "round_2": r2,
                "round_3": r3,
                "neg_ctrl": neg,
            }
        )
        dna_templates.append(aa_to_dna(aa_seq))

    # 5. 2,410 background / depleted library clones
    for i in range(2410):
        cdr3 = next_unique_cdr3(int(rng.integers(9, 20)))
        fr4 = VHH_FR4_VARIANTS[i % len(VHH_FR4_VARIANTS)]
        aa_seq = VHH_FR1_FR3 + cdr3 + fr4
        r0 = int(rng.integers(12, 45))
        r1 = int(max(0, r0 * rng.uniform(0.4, 1.1)))
        r2 = int(max(0, r1 * rng.uniform(0.3, 1.0)))
        r3 = int(max(0, r2 * rng.uniform(0.2, 0.9)))
        neg = int(max(0, r0 * rng.uniform(0.2, 1.0)))
        rows.append(
            {
                "clone_id": f"VHH_BKG_{i+1:04d}",
                "aa_seq": aa_seq,
                "cdr3_aa": cdr3,
                "round_0": r0,
                "round_1": r1,
                "round_2": r2,
                "round_3": r3,
                "neg_ctrl": neg,
            }
        )
        dna_templates.append(aa_to_dna(aa_seq))

    counts_df = pd.DataFrame(rows)
    return counts_df, dna_templates


def _write_paired_fastq_50k(
    rng: np.random.Generator,
    dna_templates: list[str],
    r1_path: Path,
    r2_path: Path,
    n_reads: int = 50_000,
) -> None:
    """Write 50,000 synthetic 2x240bp VHH paired-end reads into gzipped FASTQ files."""
    read_len = 240
    high_qual_240 = "I" * read_len  # Phred 40
    low_tail_8 = "&&&&&&&'"  # Phred 5-6
    high_qual_232 = "I" * (read_len - 8) + low_tail_8

    # Weight sampling toward enriched clones + background for realistic library skew
    n_templates = len(dna_templates)
    weights = np.ones(n_templates, dtype=np.float64)
    weights[:90] = 35.0
    weights /= weights.sum()
    template_indices = rng.choice(n_templates, size=n_reads, p=weights)

    # Pre-build a mismatched non-overlapping decoy for the 1,500 unmerged reads
    decoy_seq = "ACGTACGTACGT" * 20

    r1_chunks: list[str] = []
    r2_chunks: list[str] = []

    with (
        gzip.open(r1_path, "wt", encoding="ascii", compresslevel=3) as fh1,
        gzip.open(r2_path, "wt", encoding="ascii", compresslevel=3) as fh2,
    ):
        for idx in range(n_reads):
            tmpl = dna_templates[int(template_indices[idx])]
            read_id = f"@VHH_PAIR_{idx+1:06d}"

            if idx < 46_000:
                # Standard overlapping paired-end read (occasional low-Q tail + rare 1bp mismatch)
                r1_seq = tmpl[:read_len]
                r2_seq = revcomp(tmpl[-read_len:])
                q1 = high_qual_232 if (idx % 5 == 0) else high_qual_240
                q2 = high_qual_232 if (idx % 7 == 0) else high_qual_240

                if idx % 20 == 0:
                    # Single sequencing substitution in R1 overlap with lower Q
                    mut_pos = 200
                    alt = "A" if r1_seq[mut_pos] != "A" else "G"
                    r1_seq = r1_seq[:mut_pos] + alt + r1_seq[mut_pos + 1 :]
                    q1 = q1[:mut_pos] + "5" + q1[mut_pos + 1 :]

            elif idx < 47_500:
                # Reverse-complement amplicon orientation
                rc_tmpl = revcomp(tmpl)
                r1_seq = rc_tmpl[:read_len]
                r2_seq = revcomp(rc_tmpl[-read_len:])
                q1 = high_qual_240
                q2 = high_qual_240

            elif idx < 48_500:
                # Frameshifted amplicon (1-bp deletion inside CDR3)
                del_pos = 305
                fs_tmpl = tmpl[:del_pos] + tmpl[del_pos + 1 :]
                r1_seq = fs_tmpl[:read_len]
                r2_seq = revcomp(fs_tmpl[-read_len:])
                q1 = high_qual_240
                q2 = high_qual_240

            else:
                # Unmerged pairs: half fail low-Q trim length, half fail overlap alignment
                r1_seq = tmpl[:read_len]
                if idx % 2 == 0:
                    r2_seq = decoy_seq
                    q1 = high_qual_240
                    q2 = high_qual_240
                else:
                    r2_seq = revcomp(tmpl[-read_len:])
                    q1 = high_qual_240
                    q2 = "#" * read_len  # Entire R2 fails Q20 trim

            r1_chunks.append(f"{read_id}/1\n{r1_seq}\n+\n{q1}\n")
            r2_chunks.append(f"{read_id}/2\n{r2_seq}\n+\n{q2}\n")

            if len(r1_chunks) >= 5000:
                fh1.write("".join(r1_chunks))
                fh2.write("".join(r2_chunks))
                r1_chunks.clear()
                r2_chunks.clear()

        if r1_chunks:
            fh1.write("".join(r1_chunks))
            fh2.write("".join(r2_chunks))


def generate_benchmark_data(out_dir: Path, *, seed: int = 42, n_reads: int = 50_000) -> None:
    """Generate deterministic benchmark FASTQ(.gz) and count matrix under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    counts_df, dna_templates = _build_clones(rng)
    counts_path = out_dir / "counts.csv"
    counts_df.to_csv(counts_path, index=False)

    r1_path = out_dir / "r1.fq.gz"
    r2_path = out_dir / "r2.fq.gz"
    _write_paired_fastq_50k(rng, dna_templates, r1_path, r2_path, n_reads=n_reads)

    print(
        f"Generated {n_reads} PE reads ({r1_path}, {r2_path}) and "
        f"{len(counts_df)} clone count rows ({counts_path}) with seed={seed}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic VHH panning benchmark data."
    )
    parser.add_argument("--out", type=Path, default=Path("data"), help="Output directory.")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed.")
    parser.add_argument("--reads", type=int, default=50_000, help="Number of PE read pairs.")
    args = parser.parse_args()
    generate_benchmark_data(args.out, seed=args.seed, n_reads=args.reads)


if __name__ == "__main__":
    main()
