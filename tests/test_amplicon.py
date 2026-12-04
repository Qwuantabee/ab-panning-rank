"""Tests for FASTQ QC, paired-end overlap merging, ORF translation, and CDR3 extraction."""

from __future__ import annotations

import gzip
from pathlib import Path

import pytest

from ab_panning_rank.amplicon import (
    FastqRecord,
    extract_vhh_cdr3,
    ingest_paired_fastq,
    iter_fastq,
    merge_paired_reads,
    reverse_complement,
    translate_dna,
    trim_quality,
)

AA_TO_CODON = {
    "A": "GCC", "C": "TGC", "D": "GAC", "E": "GAG", "F": "TTC",
    "G": "GGC", "H": "CAC", "I": "ATC", "K": "AAG", "L": "CTG",
    "M": "ATG", "N": "AAC", "P": "CCG", "Q": "CAG", "R": "CGC",
    "S": "AGC", "T": "ACC", "V": "GTG", "W": "TGG", "Y": "TAC",
}


def _encode_aa(aa: str) -> str:
    return "".join(AA_TO_CODON[ch] for ch in aa)


def test_merge_known_synthetic_pair_exact_sequence_and_coords() -> None:
    full_seq = (
        "ACAGGTGCAGCTGGTGGAGAGCGGCGGCGGCCTGGTGCAGGCCGGCGGCAGCCTGCGCCTG"
        "AGCTGCGCCGCCAGCGGCCGCACCTTCAGCAGCTACGCCATGGGCTGGTTCCGCCAGGCC"
    )
    # 90bp R1 and 70bp R2 sharing a 36bp overlap in the middle
    ov_len = 36
    r1_seq = full_seq[:90]
    r2_rc_seq = full_seq[90 - ov_len :]
    r2_seq = reverse_complement(r2_rc_seq)

    r1 = FastqRecord("read1", r1_seq, "I" * len(r1_seq))
    r2 = FastqRecord("read1", r2_seq, "I" * len(r2_seq))

    res = merge_paired_reads(r1, r2, min_overlap=20, min_identity=0.90)
    assert res.merged is True
    assert res.seq == full_seq
    assert res.overlap_start == 90 - ov_len
    assert res.overlap_end == 90
    assert res.overlap_length == ov_len
    assert res.overlap_identity == pytest.approx(1.0)


def test_merge_handles_indel_with_dp_and_flags_non_overlapping() -> None:
    prefix = "ACGTACGTACGTACGTACGTACGT"
    overlap_a = "GGATCCATGCTAGCTAGCTAGCTAGCTA"  # 28 bp
    # Introduce 1-bp deletion in R2 overlap to force gapped DP alignment
    overlap_b = overlap_a[:12] + overlap_a[13:]
    suffix = "TTTTGGGGCCCCAAAATTTT"

    r1 = FastqRecord("indel1", prefix + overlap_a, "I" * (len(prefix) + len(overlap_a)))
    r2 = FastqRecord(
        "indel1",
        reverse_complement(overlap_b + suffix),
        "I" * (len(overlap_b) + len(suffix)),
    )
    res = merge_paired_reads(r1, r2, min_overlap=20, min_identity=0.90)
    assert res.merged is True
    assert res.overlap_length >= 20
    assert res.overlap_identity >= 0.90

    unrelated_r2 = FastqRecord("bad", "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCCCC", "I" * 32)
    unmerged = merge_paired_reads(r1, unrelated_r2, min_overlap=20, min_identity=0.90)
    assert unmerged.merged is False
    assert unmerged.reason.startswith("merge_failed")


def test_quality_trimming_removes_only_low_quality_tails() -> None:
    # Low quality (Q=5, '&') 4bp on 5' and 6bp on 3', high quality (Q=40, 'I') core of 60bp
    seq = "AAAA" + ("ACGT" * 15) + "TTTTTT"
    qual = "&&&&" + ("I" * 60) + "&&&&&&"
    rec = FastqRecord("qtrim", seq, qual)

    trimmed, reason = trim_quality(rec, q_threshold=20, min_length=50)
    assert reason == "ok"
    assert trimmed is not None
    assert trimmed.seq == "ACGT" * 15
    assert trimmed.qual == "I" * 60

    short_rec = FastqRecord("short", "ACGT" * 10, "I" * 40)
    dropped, drop_reason = trim_quality(short_rec, q_threshold=20, min_length=50)
    assert dropped is None
    assert drop_reason == "too_short_after_trim"


def test_cdr3_extraction_planted_forward_reverse_complement_and_fallbacks() -> None:
    planted_cdr3 = "AARDYGGYTWYFDY"
    vhh_aa = (
        "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYC"
        + planted_cdr3
        + "WGQGTQVTVSS"
    )
    dna_fwd = _encode_aa(vhh_aa)

    fwd_res = extract_vhh_cdr3(dna_fwd)
    assert fwd_res.valid is True
    assert fwd_res.strand == "+"
    assert fwd_res.cdr3_aa == planted_cdr3
    assert fwd_res.anchor_status == "primary"

    # Also support WG.QG literal style FR4 anchor
    vhh_wgqg = vhh_aa.replace("WGQGTQVTVSS", "WGQQGQVTVSS")
    wgqg_res = extract_vhh_cdr3(_encode_aa(vhh_wgqg))
    assert wgqg_res.valid is True
    assert wgqg_res.cdr3_aa == planted_cdr3
    assert wgqg_res.anchor_status == "primary"

    # Reverse-complement orientation handled cleanly (plus frame offset +1bp)
    dna_rc = "T" + reverse_complement(dna_fwd)
    rc_res = extract_vhh_cdr3(dna_rc)
    assert rc_res.valid is True
    assert rc_res.strand == "-"
    assert rc_res.cdr3_aa == planted_cdr3

    # Fallback Cys when FR3 YYC is mutated (e.g., ELC)
    vhh_mut_fr3 = vhh_aa.replace("YYC", "ELC")
    fb_res = extract_vhh_cdr3(_encode_aa(vhh_mut_fr3))
    assert fb_res.valid is True
    assert fb_res.cdr3_aa == planted_cdr3
    assert fb_res.anchor_status == "fallback_cys"


def test_frameshifted_and_stop_codon_reads_rejected_with_reason() -> None:
    vhh_aa = (
        "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYC"
        "AARDYGGYTWYFDYWGQGTQVTVSS"
    )
    dna = _encode_aa(vhh_aa)

    # Delete 1 bp inside CDR3 -> FR3 and FR4 move out of frame
    del_pos = len(dna) - 55
    frameshifted = dna[:del_pos] + dna[del_pos + 1 :]
    fs_res = extract_vhh_cdr3(frameshifted)
    assert fs_res.valid is False
    assert fs_res.reason == "frameshift_detected"

    # Insert in-frame TAA stop codon inside CDR3
    stop_dna = dna[: len(dna) - 54] + "TAA" + dna[len(dna) - 51 :]
    stop_res = extract_vhh_cdr3(stop_dna)
    assert stop_res.valid is False
    assert stop_res.reason == "internal_stop_codon"

    # Non-antibody sequence
    no_anchor = extract_vhh_cdr3("ATGCATGCATGCATGCATGCATGCATGCATGC")
    assert no_anchor.valid is False
    assert no_anchor.reason == "anchors_not_found"


def test_ingest_paired_fastq_gz_and_plain_keeps_unmerged_flagged(tmp_path: Path) -> None:
    vhh_aa = (
        "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYYADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYC"
        "AARSGWYFDYWGQGTQVTVSS"
    )
    dna = _encode_aa(vhh_aa)
    r1_good = dna[:220]
    r2_good = reverse_complement(dna[-220:])

    r1_gz = tmp_path / "r1.fq.gz"
    r2_gz = tmp_path / "r2.fq.gz"
    with gzip.open(r1_gz, "wt", encoding="ascii") as f1, gzip.open(
        r2_gz, "wt", encoding="ascii"
    ) as f2:
        f1.write(f"@good1/1\n{r1_good}\n+\n{'I'*len(r1_good)}\n")
        f2.write(f"@good1/2\n{r2_good}\n+\n{'I'*len(r2_good)}\n")
        f1.write(f"@bad_ov/1\n{r1_good}\n+\n{'I'*len(r1_good)}\n")
        f2.write(f"@bad_ov/2\n{'CCCCCCCCCC'*22}\n+\n{'I'*220}\n")
        f1.write(f"@bad_q/1\n{r1_good}\n+\n{'#'*len(r1_good)}\n")
        f2.write(f"@bad_q/2\n{r2_good}\n+\n{'I'*len(r2_good)}\n")

    records, summary = ingest_paired_fastq(r1_gz, r2_gz)
    assert len(records) == 3
    assert summary.total_pairs == 3
    assert summary.merged_pairs == 1
    assert summary.unmerged_pairs == 2
    assert summary.valid_orf_reads == 1
    assert summary.unique_clones == 1
    assert records[0].valid_orf is True
    assert records[0].cdr3_aa == "AARSGWYFDY"
    assert records[1].merged is False
    assert records[1].reason == "merge_failed_low_overlap"
    assert records[2].merged is False
    assert records[2].reason == "too_short_after_trim"

    # Also verify plain-text FASTQ reading and translate_dna error guard
    plain_fq = tmp_path / "plain.fq"
    plain_fq.write_text(f"@p1\n{r1_good}\n+\n{'I'*len(r1_good)}\n", encoding="ascii")
    plain_recs = list(iter_fastq(plain_fq))
    assert len(plain_recs) == 1
    assert plain_recs[0].read_id == "p1"

    with pytest.raises(ValueError):
        translate_dna("ATGGCC", frame=3)
