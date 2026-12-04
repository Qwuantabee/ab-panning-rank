"""FASTQ QC, paired-end overlap merging, ORF translation, and VHH/scFv CDR3 extraction."""

from __future__ import annotations

import gzip
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")

_CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# Documented IMGT-aligned VHH/VH framework anchors surrounding CDR3 (IMGT 105-117):
# - Primary FR3 anchor: [YFH][YFC]C (conserved Cys104 at end of FR3)
# - Primary FR4 anchor: WG[A-Z](?:GT|QG) (conserved Trp118 + WGxGT / WGxQG FR4 motif)
PRIMARY_CDR3_RE = re.compile(
    r"(?P<fr3>[YFH][YFC]C)(?P<cdr3>[ACDEFGHIKLMNPQRSTVWY]{4,35})(?P<fr4>WG[A-Z](?:GT|QG))"
)

# Relaxed secondary anchor allowing single FR3/FR4 somatic hypermutation variants
RELAXED_CDR3_RE = re.compile(
    r"(?P<fr3>[YFH][A-Z]C)(?P<cdr3>[ACDEFGHIKLMNPQRSTVWY]{4,35})"
    r"(?P<fr4>[WF]G[A-Z](?:G[TS]|Q[GASTV]))"
)

FR3_ANCHOR_RE = re.compile(r"[YFH][YFC]C")
FR4_ANCHOR_RE = re.compile(r"[WF]G[A-Z](?:G[TS]|Q[GASTV])")


@dataclass(slots=True)
class FastqRecord:
    """Single FASTQ sequence record."""

    read_id: str
    seq: str
    qual: str


@dataclass(slots=True)
class MergeResult:
    """Outcome of paired-end overlap alignment."""

    merged: bool
    reason: str
    seq: str
    qual: str
    overlap_start: int
    overlap_end: int
    overlap_length: int
    overlap_identity: float
    alignment_score: int


@dataclass(slots=True)
class OrfExtractionResult:
    """Outcome of 6-frame ORF translation and FR3/CDR3/FR4 boundary extraction."""

    valid: bool
    reason: str
    strand: str
    frame: int
    aa_seq: str
    cdr3_aa: str
    anchor_status: str


@dataclass(slots=True)
class MergedRead:
    """Complete per-pair amplicon QC, merge, and CDR3 extraction record."""

    read_id: str
    merged: bool
    reason: str
    merged_seq: str
    overlap_start: int
    overlap_end: int
    overlap_length: int
    overlap_identity: float
    strand: str
    aa_seq: str
    cdr3_aa: str
    anchor_status: str
    valid_orf: bool


class IngestSummary(BaseModel):
    """Summary metrics for an ingested paired-end amplicon dataset."""

    total_pairs: int
    passed_trim: int
    merged_pairs: int
    unmerged_pairs: int
    valid_orf_reads: int
    rejected_reads: int
    unique_clones: int
    merge_rate: float


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence."""
    return seq.translate(_COMPLEMENT)[::-1]


def _is_gzip_file(path: Path) -> bool:
    if path.suffix.lower() == ".gz":
        return True
    with open(path, "rb") as fh:
        return fh.read(2) == b"\x1f\x8b"


def iter_fastq(path: str | Path) -> Iterator[FastqRecord]:
    """Stream FASTQ records transparently from plain or gzipped files."""
    file_path = Path(path)
    opener = gzip.open if _is_gzip_file(file_path) else open
    with opener(file_path, "rt", encoding="ascii") as fh:
        while True:
            header = fh.readline()
            if not header:
                break
            seq = fh.readline().strip()
            plus = fh.readline()
            qual = fh.readline().strip()
            if not plus or not qual:
                raise ValueError(f"Truncated FASTQ record in {file_path} at header {header!r}")
            if not header.startswith("@"):
                raise ValueError(f"Invalid FASTQ header in {file_path}: {header!r}")
            if len(seq) != len(qual):
                raise ValueError(
                    f"Sequence/quality length mismatch for {header.strip()} in {file_path}: "
                    f"{len(seq)} != {len(qual)}"
                )
            read_id = header[1:].strip().split()[0]
            yield FastqRecord(read_id=read_id, seq=seq.upper(), qual=qual)


def trim_quality(
    record: FastqRecord,
    *,
    q_threshold: int = 20,
    min_length: int = 50,
) -> tuple[FastqRecord | None, str]:
    """Trim bases with Phred+33 quality < q_threshold from both 5' and 3' ends."""
    quals = record.qual
    n = len(quals)
    cutoff = q_threshold + 33

    start = 0
    while start < n and ord(quals[start]) < cutoff:
        start += 1

    end = n
    while end > start and ord(quals[end - 1]) < cutoff:
        end -= 1

    trimmed_len = end - start
    if trimmed_len < min_length:
        return None, "too_short_after_trim"

    return (
        FastqRecord(
            read_id=record.read_id,
            seq=record.seq[start:end],
            qual=record.qual[start:end],
        ),
        "ok",
    )


def _build_consensus_gapless(
    s1: str,
    q1: str,
    s2_rc: str,
    q2_rc: str,
    i_start: int,
    ov_len: int,
) -> tuple[str, str, int]:
    """Construct consensus sequence/quality for a gapless suffix-prefix overlap."""
    prefix_seq = s1[:i_start]
    prefix_qual = q1[:i_start]

    ov_chars: list[str] = []
    ov_quals: list[str] = []
    matches = 0
    for k in range(ov_len):
        b1 = s1[i_start + k]
        b2 = s2_rc[k]
        p1 = q1[i_start + k]
        p2 = q2_rc[k]
        if b1 == b2:
            matches += 1
            ov_chars.append(b1)
            ov_quals.append(p1 if p1 >= p2 else p2)
        elif p2 > p1:
            ov_chars.append(b2)
            ov_quals.append(p2)
        else:
            ov_chars.append(b1)
            ov_quals.append(p1)

    suffix_seq = s2_rc[ov_len:]
    suffix_qual = q2_rc[ov_len:]
    merged_seq = prefix_seq + "".join(ov_chars) + suffix_seq
    merged_qual = prefix_qual + "".join(ov_quals) + suffix_qual
    return merged_seq, merged_qual, matches


def _overlap_dp(
    s1: str,
    q1: str,
    s2_rc: str,
    q2_rc: str,
    *,
    match_score: int = 1,
    mismatch_penalty: int = -1,
    gap_penalty: int = -2,
) -> tuple[int, int, int, int, int, str, str]:
    """Exact semi-global overlap alignment (suffix of s1 vs prefix of s2_rc).

    Scoring: match +1, mismatch -1, gap -2.
    Leading gaps in s1 are free (H[i][0] = 0); trailing gaps at end of s1 or s2_rc are
    selected from max_j H[m][j] (standard overlap) or max_i H[i][n] (read-through).
    Returns (best_score, i_start, ov_end_merged, aln_len, matches, merged_seq, merged_qual).
    """
    m = len(s1)
    n = len(s2_rc)

    # DP table using Python lists for minimal overhead on short sequences.
    dp: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]
    trace: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]
    # trace codes: 0=stop(i_start), 1=diag, 2=up(gap in s2), 3=left(gap in s1)

    for j in range(1, n + 1):
        dp[0][j] = gap_penalty * j
        trace[0][j] = 3

    for i in range(1, m + 1):
        c1 = s1[i - 1]
        dp_i = dp[i]
        dp_prev = dp[i - 1]
        tr_i = trace[i]
        for j in range(1, n + 1):
            diag = dp_prev[j - 1] + (match_score if c1 == s2_rc[j - 1] else mismatch_penalty)
            up = dp_prev[j] + gap_penalty
            left = dp_i[j - 1] + gap_penalty
            if diag >= up and diag >= left:
                dp_i[j] = diag
                tr_i[j] = 1
            elif up >= left:
                dp_i[j] = up
                tr_i[j] = 2
            else:
                dp_i[j] = left
                tr_i[j] = 3

    # Best termination along bottom row (s1 ends inside s2_rc) or right col (s2_rc ends in s1)
    best_score = -(10**9)
    end_i = m
    end_j = 0
    for j in range(1, n + 1):
        if dp[m][j] > best_score:
            best_score = dp[m][j]
            end_i, end_j = m, j
    for i in range(1, m + 1):
        if dp[i][n] > best_score:
            best_score = dp[i][n]
            end_i, end_j = i, n

    # Traceback until j == 0 (start of s2_rc)
    i, j = end_i, end_j
    ov_chars_rev: list[str] = []
    ov_quals_rev: list[str] = []
    aln_len = 0
    matches = 0

    while j > 0 and i > 0:
        move = trace[i][j]
        if move == 1:
            b1 = s1[i - 1]
            b2 = s2_rc[j - 1]
            p1 = q1[i - 1]
            p2 = q2_rc[j - 1]
            aln_len += 1
            if b1 == b2:
                matches += 1
                ov_chars_rev.append(b1)
                ov_quals_rev.append(p1 if p1 >= p2 else p2)
            elif p2 > p1:
                ov_chars_rev.append(b2)
                ov_quals_rev.append(p2)
            else:
                ov_chars_rev.append(b1)
                ov_quals_rev.append(p1)
            i -= 1
            j -= 1
        elif move == 2:
            aln_len += 1
            ov_chars_rev.append(s1[i - 1])
            ov_quals_rev.append(q1[i - 1])
            i -= 1
        else:
            aln_len += 1
            ov_chars_rev.append(s2_rc[j - 1])
            ov_quals_rev.append(q2_rc[j - 1])
            j -= 1

    while j > 0:
        aln_len += 1
        ov_chars_rev.append(s2_rc[j - 1])
        ov_quals_rev.append(q2_rc[j - 1])
        j -= 1

    i_start = i
    ov_chars_rev.reverse()
    ov_quals_rev.reverse()
    ov_seq = "".join(ov_chars_rev)
    ov_qual = "".join(ov_quals_rev)

    # Trailing non-overlapping extension from whichever read extends further
    if end_i == m:
        tail_seq = s2_rc[end_j:]
        tail_qual = q2_rc[end_j:]
    else:
        tail_seq = s1[end_i:]
        tail_qual = q1[end_i:]

    merged_seq = s1[:i_start] + ov_seq + tail_seq
    merged_qual = q1[:i_start] + ov_qual + tail_qual
    ov_end = i_start + len(ov_seq)
    return best_score, i_start, ov_end, aln_len, matches, merged_seq, merged_qual


def merge_paired_reads(
    r1: FastqRecord,
    r2: FastqRecord,
    *,
    min_overlap: int = 20,
    min_identity: float = 0.90,
) -> MergeResult:
    """Merge overlapping paired-end reads via overlap alignment (+1/-1/-2)."""
    s1 = r1.seq.upper()
    q1 = r1.qual
    s2_rc = reverse_complement(r2.seq.upper())
    q2_rc = r2.qual[::-1]

    m = len(s1)
    n = len(s2_rc)
    if m < min_overlap or n < min_overlap:
        return MergeResult(
            merged=False,
            reason="merge_failed_too_short",
            seq="",
            qual="",
            overlap_start=0,
            overlap_end=0,
            overlap_length=0,
            overlap_identity=0.0,
            alignment_score=0,
        )

    # Fast exact/near-exact gapless check using 16-mer anchors from start of s2_rc.
    # Mathematically guaranteed optimal whenever mismatches <= 1 (score >= ov_len - 2).
    if n >= 32:
        for seed_offset in (0, 16):
            kmer = s2_rc[seed_offset : seed_offset + 16]
            pos = s1.find(kmer)
            while pos != -1:
                i_start = pos - seed_offset
                if 0 <= i_start <= m - min_overlap:
                    ov_len = min(m - i_start, n)
                    if ov_len >= min_overlap:
                        mismatches = 0
                        for k in range(ov_len):
                            if s1[i_start + k] != s2_rc[k]:
                                mismatches += 1
                                if mismatches > 1:
                                    break
                        if mismatches <= 1:
                            merged_seq, merged_qual, matches = _build_consensus_gapless(
                                s1, q1, s2_rc, q2_rc, i_start, ov_len
                            )
                            identity = matches / ov_len
                            if identity >= min_identity:
                                score = matches - (ov_len - matches)
                                return MergeResult(
                                    merged=True,
                                    reason="merged",
                                    seq=merged_seq,
                                    qual=merged_qual,
                                    overlap_start=i_start,
                                    overlap_end=i_start + ov_len,
                                    overlap_length=ov_len,
                                    overlap_identity=identity,
                                    alignment_score=score,
                                )
                pos = s1.find(kmer, pos + 1)

    # Sound pigeonhole filter: for >=20bp overlap at >=90% identity, at least one disjoint
    # 6-mer in s2_rc must appear in s1; avoids O(m*n) DP on completely unrelated pairs.
    if min_overlap >= 20 and min_identity >= 0.90 and not any(
        s2_rc[k : k + 6] in s1 for k in range(0, n - 5, 6)
    ):
        return MergeResult(
            merged=False,
            reason="merge_failed_low_overlap",
            seq="",
            qual="",
            overlap_start=0,
            overlap_end=0,
            overlap_length=0,
            overlap_identity=0.0,
            alignment_score=0,
        )

    best_score, i_start, ov_end, aln_len, matches, merged_seq, merged_qual = _overlap_dp(
        s1, q1, s2_rc, q2_rc
    )

    if aln_len < min_overlap:
        return MergeResult(
            merged=False,
            reason="merge_failed_low_overlap",
            seq="",
            qual="",
            overlap_start=0,
            overlap_end=0,
            overlap_length=aln_len,
            overlap_identity=(matches / aln_len) if aln_len else 0.0,
            alignment_score=best_score,
        )

    identity = matches / aln_len
    if identity < min_identity:
        return MergeResult(
            merged=False,
            reason="merge_failed_low_identity",
            seq="",
            qual="",
            overlap_start=i_start,
            overlap_end=ov_end,
            overlap_length=aln_len,
            overlap_identity=identity,
            alignment_score=best_score,
        )

    return MergeResult(
        merged=True,
        reason="merged",
        seq=merged_seq,
        qual=merged_qual,
        overlap_start=i_start,
        overlap_end=ov_end,
        overlap_length=aln_len,
        overlap_identity=identity,
        alignment_score=best_score,
    )


def translate_dna(seq: str, frame: int = 0) -> str:
    """Translate a DNA sequence in reading frame 0, 1, or 2."""
    if frame not in (0, 1, 2):
        raise ValueError(f"Frame must be 0, 1, or 2; got {frame}")
    upper = seq.upper()
    usable_end = len(upper) - ((len(upper) - frame) % 3)
    return "".join(
        _CODON_TABLE.get(upper[i : i + 3], "X") for i in range(frame, usable_end, 3)
    )


def _extract_from_protein(aa: str) -> tuple[str, str] | None:
    """Attempt primary, relaxed, and Cys-fallback CDR3 extraction on one protein frame."""
    for regex, status in ((PRIMARY_CDR3_RE, "primary"), (RELAXED_CDR3_RE, "fallback_motif")):
        matches = list(regex.finditer(aa))
        for m in matches:
            # Ensure the full VHH coding frame up to FR4 end is free of internal stops
            if "*" not in aa[: m.end()]:
                return m.group("cdr3"), status

    # Documented fallback when FR3 motif is non-canonical: locate FR4 WG.QG and scan upstream C
    for fr4_match in FR4_ANCHOR_RE.finditer(aa):
        if "*" in aa[: fr4_match.end()]:
            continue
        fr4_start = fr4_match.start()
        window_start = max(0, fr4_start - 35)
        window_end = max(0, fr4_start - 4)
        cys_positions = [
            idx for idx in range(window_start, window_end) if aa[idx] == "C"
        ]
        if len(cys_positions) == 1:
            cdr3 = aa[cys_positions[0] + 1 : fr4_start]
            if 4 <= len(cdr3) <= 35 and "X" not in cdr3 and "*" not in cdr3:
                return cdr3, "fallback_cys"

    return None


def _diagnose_strand_failure(translations: list[str]) -> str:
    """Classify why a strand failed CDR3 extraction (frameshift, stop codon, or no anchors)."""
    fr3_frames = [idx for idx, aa in enumerate(translations) if FR3_ANCHOR_RE.search(aa)]
    fr4_frames = [idx for idx, aa in enumerate(translations) if FR4_ANCHOR_RE.search(aa)]

    if fr3_frames and fr4_frames and set(fr3_frames).isdisjoint(set(fr4_frames)):
        return "frameshift_detected"

    for aa in translations:
        fr3 = FR3_ANCHOR_RE.search(aa)
        fr4 = FR4_ANCHOR_RE.search(aa)
        if fr3 and fr4 and "*" in aa[fr3.start() : fr4.end()]:
            return "internal_stop_codon"
        if (fr3 or fr4) and "*" in aa:
            return "internal_stop_codon"

    return "anchors_not_found"


def extract_vhh_cdr3(dna_seq: str) -> OrfExtractionResult:
    """Translate 6 reading frames (+1..+3, -1..-3) and extract VHH/scFv CDR3."""
    clean = dna_seq.upper()
    rc = reverse_complement(clean)

    strand_candidates: list[tuple[str, str, list[str]]] = [
        ("+", clean, [translate_dna(clean, f) for f in (0, 1, 2)]),
        ("-", rc, [translate_dna(rc, f) for f in (0, 1, 2)]),
    ]

    for strand, _, translations in strand_candidates:
        for frame_idx, aa in enumerate(translations):
            extracted = _extract_from_protein(aa)
            if extracted is not None:
                cdr3_aa, anchor_status = extracted
                # Trim trailing stop if amplicon ends cleanly at stop codon
                clean_aa = aa.split("*", 1)[0]
                return OrfExtractionResult(
                    valid=True,
                    reason="ok",
                    strand=strand,
                    frame=frame_idx + 1 if strand == "+" else -(frame_idx + 1),
                    aa_seq=clean_aa,
                    cdr3_aa=cdr3_aa,
                    anchor_status=anchor_status,
                )

    reasons = [_diagnose_strand_failure(tr) for _, _, tr in strand_candidates]
    if "frameshift_detected" in reasons:
        reason = "frameshift_detected"
    elif "internal_stop_codon" in reasons:
        reason = "internal_stop_codon"
    else:
        reason = "anchors_not_found"

    return OrfExtractionResult(
        valid=False,
        reason=reason,
        strand="+",
        frame=0,
        aa_seq="",
        cdr3_aa="",
        anchor_status="none",
    )


def ingest_paired_fastq(
    r1_path: str | Path,
    r2_path: str | Path,
    *,
    q_threshold: int = 20,
    min_length: int = 50,
    min_overlap: int = 20,
    min_identity: float = 0.90,
) -> tuple[list[MergedRead], IngestSummary]:
    """Run full paired-end FASTQ QC, overlap merge, and CDR3 extraction."""
    records: list[MergedRead] = []
    total_pairs = 0
    passed_trim = 0
    merged_pairs = 0
    unmerged_pairs = 0
    valid_orf_reads = 0
    unique_cdr3s: set[str] = set()

    for r1, r2 in zip(iter_fastq(r1_path), iter_fastq(r2_path), strict=True):
        total_pairs += 1
        t1, r1_status = trim_quality(r1, q_threshold=q_threshold, min_length=min_length)
        t2, r2_status = trim_quality(r2, q_threshold=q_threshold, min_length=min_length)

        if t1 is None or t2 is None:
            unmerged_pairs += 1
            reason = r1_status if t1 is None else r2_status
            records.append(
                MergedRead(
                    read_id=r1.read_id,
                    merged=False,
                    reason=reason,
                    merged_seq="",
                    overlap_start=0,
                    overlap_end=0,
                    overlap_length=0,
                    overlap_identity=0.0,
                    strand="+",
                    aa_seq="",
                    cdr3_aa="",
                    anchor_status="none",
                    valid_orf=False,
                )
            )
            continue

        passed_trim += 1
        merge_res = merge_paired_reads(
            t1, t2, min_overlap=min_overlap, min_identity=min_identity
        )
        if not merge_res.merged:
            unmerged_pairs += 1
            records.append(
                MergedRead(
                    read_id=r1.read_id,
                    merged=False,
                    reason=merge_res.reason,
                    merged_seq="",
                    overlap_start=merge_res.overlap_start,
                    overlap_end=merge_res.overlap_end,
                    overlap_length=merge_res.overlap_length,
                    overlap_identity=round(merge_res.overlap_identity, 4),
                    strand="+",
                    aa_seq="",
                    cdr3_aa="",
                    anchor_status="none",
                    valid_orf=False,
                )
            )
            continue

        merged_pairs += 1
        orf = extract_vhh_cdr3(merge_res.seq)
        if orf.valid:
            valid_orf_reads += 1
            unique_cdr3s.add(orf.cdr3_aa)

        records.append(
            MergedRead(
                read_id=r1.read_id,
                merged=True,
                reason=orf.reason if not orf.valid else "ok",
                merged_seq=merge_res.seq,
                overlap_start=merge_res.overlap_start,
                overlap_end=merge_res.overlap_end,
                overlap_length=merge_res.overlap_length,
                overlap_identity=round(merge_res.overlap_identity, 4),
                strand=orf.strand,
                aa_seq=orf.aa_seq,
                cdr3_aa=orf.cdr3_aa,
                anchor_status=orf.anchor_status,
                valid_orf=orf.valid,
            )
        )

    merge_rate = (merged_pairs / total_pairs) if total_pairs else 0.0
    summary = IngestSummary(
        total_pairs=total_pairs,
        passed_trim=passed_trim,
        merged_pairs=merged_pairs,
        unmerged_pairs=unmerged_pairs,
        valid_orf_reads=valid_orf_reads,
        rejected_reads=total_pairs - valid_orf_reads,
        unique_clones=len(unique_cdr3s),
        merge_rate=round(merge_rate, 6),
    )
    logger.info(
        "Ingested %d pairs: merged=%d (%.2f%%), valid_orf=%d, unique_clones=%d",
        total_pairs,
        merged_pairs,
        merge_rate * 100.0,
        valid_orf_reads,
        len(unique_cdr3s),
    )
    return records, summary
