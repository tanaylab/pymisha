"""Tests for gseq_pwm function."""

import itertools
import math

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

# ---- Helper functions (matching R test helpers) ----

def _log_sum_exp(x):
    """Compute log-sum-exp matching the C++/R iterative algorithm."""
    x = [v for v in x if np.isfinite(v)]
    if len(x) == 0:
        return -np.inf
    if len(x) == 1:
        return x[0]
    x = sorted(x, reverse=True)
    s = x[0]
    for i in range(1, len(x)):
        s = s + math.log1p(math.exp(x[i] - s)) if s > x[i] else x[i] + math.log1p(math.exp(s - x[i]))
    return s


def _manual_pwm_scores_single_strand(seq, pssm, prior=0.01):
    """Compute per-position log-probability scores for a single strand.

    Matches the R helper `manual_pwm_scores_single_strand`.
    pssm: numpy array (w, 4) with columns [A, C, G, T].
    """
    base_map = {"A": 0, "C": 1, "G": 2, "T": 3}
    w = pssm.shape[0]

    # Apply prior and normalize
    if prior > 0:
        normed = pssm.copy() + prior
        normed = normed / normed.sum(axis=1, keepdims=True)
    else:
        normed = pssm.copy()

    scores = []
    for i in range(len(seq) - w + 1):
        subseq = seq[i : i + w]
        score = 0.0
        valid = True
        for j in range(w):
            base = subseq[j]
            idx = base_map.get(base)
            if idx is None:
                valid = False
                break
            prob = normed[j, idx]
            if prob == 0:
                score = -np.inf
                valid = False
                break
            score += math.log(prob)
        if not valid:
            score = -np.inf
        scores.append(score)
    return scores


def _create_test_pssm():
    """Create a simple 2-position PSSM matching 'AC' exactly."""
    return np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # Only A
            [0.0, 1.0, 0.0, 0.0],  # Only C
        ]
    )


def _revcomp(seq):
    """Reverse complement a DNA sequence."""
    comp = str.maketrans("ACGTacgt", "TGCAtgca")
    return seq[::-1].translate(comp)


# ---- Tests ----


class TestGseqPwmValidation:
    """Input validation tests."""

    def test_pssm_must_have_acgt_columns_matrix(self):
        """PSSM as numpy array must have 4 columns."""
        pssm = np.array([[0.25, 0.25, 0.5]])  # Only 3 cols
        with pytest.raises((ValueError, KeyError)):
            pm.gseq_pwm(["ACGT"], pssm)

    def test_pssm_as_dataframe_must_have_acgt(self):
        """PSSM as DataFrame must have A, C, G, T columns."""
        pssm = pd.DataFrame({"X": [0.25], "Y": [0.25], "Z": [0.25], "W": [0.25]})
        with pytest.raises((ValueError, KeyError)):
            pm.gseq_pwm(["ACGT"], pssm)

    def test_invalid_mode_raises(self):
        pssm = _create_test_pssm()
        with pytest.raises(ValueError):
            pm.gseq_pwm(["ACGT"], pssm, mode="invalid")

    def test_invalid_strand_raises(self):
        pssm = _create_test_pssm()
        with pytest.raises(ValueError):
            pm.gseq_pwm(["ACGT"], pssm, strand=2)

    def test_prior_must_be_non_negative(self):
        pssm = _create_test_pssm()
        with pytest.raises(ValueError):
            pm.gseq_pwm(["ACGT"], pssm, prior=-0.1)


class TestGseqPwmBasicScoring:
    """Basic PWM scoring without gaps or neutral chars."""

    def test_lse_mode_single_sequence(self):
        """LSE mode scores match manual computation."""
        pssm = _create_test_pssm()
        seq = "CCCTAACCCTAAC"
        scores = _manual_pwm_scores_single_strand(seq, pssm, prior=0.01)
        expected = _log_sum_exp(scores)

        result = pm.gseq_pwm([seq], pssm, mode="lse", bidirect=False, prior=0.01)
        assert abs(result[0] - expected) < 1e-4

    def test_max_mode(self):
        """Max mode returns the best single-position score."""
        pssm = _create_test_pssm()
        seq = "CCCTAACCCTAAC"
        scores = _manual_pwm_scores_single_strand(seq, pssm, prior=0.01)
        expected = max(scores)

        result = pm.gseq_pwm([seq], pssm, mode="max", bidirect=False, prior=0.01)
        assert abs(result[0] - expected) < 1e-4

    def test_pos_mode(self):
        """Pos mode returns 1-based position of the best match."""
        pssm = _create_test_pssm()
        seq = "CCCTAACCCTAAC"
        scores = _manual_pwm_scores_single_strand(seq, pssm, prior=0.01)
        expected_pos = int(np.argmax(scores)) + 1  # 1-based

        result = pm.gseq_pwm([seq], pssm, mode="pos", bidirect=False, prior=0.01)
        assert result[0] == expected_pos

    def test_count_mode(self):
        """Count mode returns number of positions exceeding threshold."""
        pssm = _create_test_pssm()
        seq = "AACAACAC"
        # With prior=0, "AC" matches get score 0, everything else -inf
        scores = _manual_pwm_scores_single_strand(seq, pssm, prior=0)
        expected = sum(1 for s in scores if s >= 0)

        result = pm.gseq_pwm(
            [seq], pssm, mode="count", bidirect=False, prior=0, score_thresh=0
        )
        assert result[0] == expected

    def test_no_prior(self):
        """With prior=0, only exact matches score above -Inf."""
        pssm = _create_test_pssm()
        seq = "XACX"
        # Positions: X-A (invalid), AC (exact match = score 0), CX (invalid)
        result = pm.gseq_pwm([seq], pssm, mode="max", bidirect=False, prior=0)
        # AC at position 2 should give score 0 (log(1.0) + log(1.0))
        assert result[0] == 0.0

    def test_multiple_sequences(self):
        """Scoring multiple sequences returns correct-length array."""
        pssm = _create_test_pssm()
        seqs = ["ACGTACGT", "GGGGGGGG", "ACACAC"]
        result = pm.gseq_pwm(seqs, pssm, mode="lse", bidirect=False, prior=0.01)
        assert len(result) == 3

    def test_sequence_shorter_than_motif(self):
        """Sequence shorter than motif returns NA/NaN."""
        pssm = _create_test_pssm()
        result = pm.gseq_pwm(["A"], pssm, mode="lse", bidirect=False, prior=0.01)
        assert np.isnan(result[0])

    def test_empty_sequence(self):
        """Empty sequence returns NA/NaN."""
        pssm = _create_test_pssm()
        result = pm.gseq_pwm([""], pssm, mode="lse", bidirect=False, prior=0.01)
        assert np.isnan(result[0])


class TestGseqPwmBidirectional:
    """Bidirectional (both strands) scoring."""

    def test_bidirect_lse_is_sum_of_both_strands(self):
        """Bidirectional LSE is log-sum-exp of forward + reverse scores."""
        pssm = _create_test_pssm()
        seq = "CCCTAACCCTAAC"
        seq_rc = _revcomp(seq)
        fwd_scores = _manual_pwm_scores_single_strand(seq, pssm, prior=0.01)
        rev_scores = _manual_pwm_scores_single_strand(seq_rc, pssm, prior=0.01)
        expected = _log_sum_exp(fwd_scores + rev_scores)

        result = pm.gseq_pwm([seq], pssm, mode="lse", bidirect=True, prior=0.01)
        assert abs(result[0] - expected) < 1e-4

    def test_bidirect_max(self):
        """Bidirectional max is the best score across both strands."""
        pssm = _create_test_pssm()
        seq = "CCCTAACCCTAAC"
        seq_rc = _revcomp(seq)
        fwd_scores = _manual_pwm_scores_single_strand(seq, pssm, prior=0.01)
        rev_scores = _manual_pwm_scores_single_strand(seq_rc, pssm, prior=0.01)
        expected = max(max(fwd_scores), max(rev_scores))

        result = pm.gseq_pwm([seq], pssm, mode="max", bidirect=True, prior=0.01)
        assert abs(result[0] - expected) < 1e-4

    def test_bidirect_count(self):
        """Bidirectional count sums hits from both strands."""
        pssm = _create_test_pssm()
        seq = "AACAAC"
        seq_rc = _revcomp(seq)
        fwd_scores = _manual_pwm_scores_single_strand(seq, pssm, prior=0)
        rev_scores = _manual_pwm_scores_single_strand(seq_rc, pssm, prior=0)
        expected = sum(1 for s in fwd_scores + rev_scores if s >= 0)

        result = pm.gseq_pwm(
            [seq], pssm, mode="count", bidirect=True, prior=0, score_thresh=0
        )
        assert result[0] == expected

    def test_bidirect_overrides_strand(self):
        """When bidirect=True, strand parameter is ignored."""
        pssm = _create_test_pssm()
        seq = "ACGTACGT"
        r1 = pm.gseq_pwm([seq], pssm, mode="lse", bidirect=True, strand=1, prior=0.01)
        r2 = pm.gseq_pwm(
            [seq], pssm, mode="lse", bidirect=True, strand=-1, prior=0.01
        )
        assert abs(r1[0] - r2[0]) < 1e-10

    def test_bidirect_geq_unidirectional(self):
        """Bidirectional LSE score >= forward-only score."""
        pssm = _create_test_pssm()
        seq = "ACGTACGTACGT"
        r_bidi = pm.gseq_pwm(
            [seq], pssm, mode="lse", bidirect=True, prior=0.01
        )
        r_fwd = pm.gseq_pwm(
            [seq], pssm, mode="lse", bidirect=False, strand=1, prior=0.01
        )
        assert r_bidi[0] >= r_fwd[0] - 1e-10


class TestGseqPwmStrand:
    """Strand-specific scoring."""

    def test_forward_strand(self):
        """strand=1 scores forward strand only."""
        pssm = _create_test_pssm()
        seq = "ACGTACGT"
        scores = _manual_pwm_scores_single_strand(seq, pssm, prior=0.01)
        expected = _log_sum_exp(scores)

        result = pm.gseq_pwm(
            [seq], pssm, mode="lse", bidirect=False, strand=1, prior=0.01
        )
        assert abs(result[0] - expected) < 1e-4

    def test_reverse_strand(self):
        """strand=-1 scores reverse complement strand only."""
        pssm = _create_test_pssm()
        seq = "ACGTACGT"
        seq_rc = _revcomp(seq)
        scores = _manual_pwm_scores_single_strand(seq_rc, pssm, prior=0.01)
        expected = _log_sum_exp(scores)

        result = pm.gseq_pwm(
            [seq], pssm, mode="lse", bidirect=False, strand=-1, prior=0.01
        )
        assert abs(result[0] - expected) < 1e-4


class TestGseqPwmROI:
    """Region of interest (start_pos, end_pos, extend)."""

    def test_start_pos_end_pos(self):
        """ROI restricts scoring to [start_pos, end_pos] (1-based inclusive)."""
        pssm = _create_test_pssm()
        seq = "XXXXXACXXXXXX"
        # ROI: positions 6-7 (1-based), which covers "AC"
        result = pm.gseq_pwm(
            [seq], pssm, mode="count", bidirect=False, prior=0,
            score_thresh=0, start_pos=6, end_pos=7
        )
        assert result[0] == 1  # "AC" at position 6

    def test_start_pos_excludes_before(self):
        """Positions before start_pos are excluded."""
        pssm = _create_test_pssm()
        seq = "ACXXXXXXXX"
        # AC is at position 1-2, but ROI starts at 3
        result = pm.gseq_pwm(
            [seq], pssm, mode="count", bidirect=False, prior=0,
            score_thresh=0, start_pos=3, end_pos=10
        )
        assert result[0] == 0

    def test_extend_never_moves_the_first_anchor(self):
        """extend lets a window run past end_pos only, as the pwm vtracks (R misha 5.18.0)."""
        pssm = _create_test_pssm()
        seq = "XACXXXXXXXXX"
        # ROI starts at 3, "AC" starts at position 2: not counted, with or without extend
        for ext in (False, True):
            assert pm.gseq_pwm([seq], pssm, mode="count", bidirect=False, prior=0, score_thresh=0,
                               start_pos=3, end_pos=12, extend=ext)[0] == 0
        # ROI ends at 2, where "AC" starts: counted only when it may run past the end
        for ext, n in ((False, 0), (True, 1)):
            assert pm.gseq_pwm([seq], pssm, mode="count", bidirect=False, prior=0, score_thresh=0,
                               start_pos=1, end_pos=2, extend=ext)[0] == n

    # R's "gseq.pwm extend parameter works correctly". R's matrix has 1e-10 for 0: R
    # keeps the probabilities in float, where 1 / (1 + 3e-10) is 1 and a match scores
    # exactly 0, while pymisha computes in double (-6e-10), below score_thresh = 0.
    # Exact zeros give 0 in both.
    def test_extend_parameter_works_correctly(self):
        pssm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        seq = "GGGGACGGGG"

        def count(s=seq, **kw):
            return pm.gseq_pwm(s, pssm, mode="count", score_thresh=0, prior=0, **kw)[0]

        # ROI at 5-5 (just "A"): the AC at 5-6 starts in the ROI and ends past it. Without
        # extend the ROI holds no window at all: NaN, nothing to count, as the pwm vtracks
        assert np.isnan(count(start_pos=5, end_pos=5, extend=False))
        assert count(start_pos=5, end_pos=5, extend=True) == 1
        assert count(start_pos=5, end_pos=5, extend=1) == 1
        # ROI at 6-6 (just "C"): the AC starts before the ROI, so no extend scores it,
        # as the pwm vtracks never score an anchor before the interval
        assert np.isnan(count(start_pos=6, end_pos=6, extend=False))
        assert count(start_pos=6, end_pos=6, extend=True) == 0
        assert count(start_pos=6, end_pos=6, extend=5) == 0
        assert pm.gseq_pwm(seq, pssm, mode="max", prior=0, start_pos=6, end_pos=6, extend=True)[0] < -1
        # An integer extend is how many bases a match may run past end_pos
        assert count(start_pos=1, end_pos=4, extend=1) == 0
        assert count(start_pos=1, end_pos=4, extend=2) == 1
        # A minus-strand match is anchored at its first base too: GT at 5-6 is AC's reverse complement
        assert count("GGGGGTGGGG", bidirect=False, strand=-1, start_pos=6, end_pos=6, extend=True) == 0
        assert count("GGGGGTGGGG", bidirect=False, strand=-1, start_pos=5, end_pos=5, extend=True) == 1
        # The motif at 1-2 lies before the ROI and the one at 9-10 ends 2 bases past it
        ac = pd.DataFrame({"A": [1, 0], "C": [0, 1], "G": 0, "T": 0})
        assert pm.gseq_pwm("ACGGGGGGAC", ac, mode="count", bidirect=False, strand=1, start_pos=2, end_pos=8,
                           extend=True, score_thresh=-0.01, prior=0)[0] == 0

    # R's "gseq.pwm with gaps: ROI and extend" (exact zeros, as above)
    def test_with_gaps_roi_and_extend(self):
        pssm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

        def count(s="GGGG-A--GGAC-GGGG", **kw):
            return pm.gseq_pwm(s, pssm, mode="count", score_thresh=0, bidirect=False, strand=1,
                               skip_gaps=True, prior=0, **kw)[0]

        # ROI at 11-11 (the A) with extend=TRUE finds the AC at 11-12, which runs past it
        assert count(start_pos=11, end_pos=11, extend=True) == 1
        assert np.isnan(count(start_pos=11, end_pos=11, extend=False))
        # ROI at 12-12 (the C): the AC starts before the ROI
        assert count(start_pos=12, end_pos=12, extend=True) == 0
        # The run past the end counts non-gap bases: A at 3 and C at 5 across a gap
        assert count("GGA-CG", start_pos=3, end_pos=3, extend=True) == 1

    # R misha 5.18.0 (89b68fa7): a sequence or ROI with no window is NaN for count too,
    # as the pwm vtracks give for an interval without an anchor; windows that exist but
    # none scorable still count 0. On every path: the C++ scorer ("log_quarter"), the
    # vectorized one (no ROI) and the per-sequence one.
    @pytest.mark.parametrize("policy", ["average", "log_quarter"])
    def test_count_is_nan_where_there_is_nothing_to_count(self, policy):
        pssm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

        def g(s, mode="count", **kw):
            if mode == "count":
                kw["score_thresh"] = 0
            return pm.gseq_pwm(s, pssm, mode=mode, prior=0, neutral_chars_policy=policy, **kw)

        for mode in ("count", "lse", "max", "pos"):
            # shorter than the motif, with and without an ROI
            assert np.isnan(g(["A", "ACAC"], mode)[0]), mode
            assert np.isnan(g("A", mode, start_pos=1, end_pos=1)[0]), mode
            # start_pos past end_pos
            assert np.isnan(g("ACGTACGT", mode, start_pos=5, end_pos=3)[0]), mode
            # all gaps, or fewer non-gap bases than the motif
            assert np.isnan(g("-----", mode, skip_gaps=True)[0]), mode
            assert np.isnan(g("---A---", mode, skip_gaps=True)[0]), mode
            # a None sequence (R's NA)
            assert np.isnan(g([None, "ACAC"], mode)[0]), mode
        assert g(["A", "ACAC", "ACAC"], start_pos=[1, 1, 2])[1:].tolist() == [2, 1]

    # R's "gseq.pwm count separates 'counted nothing' from 'nothing to count', and an
    # NA sequence is NA"
    def test_count_separates_counted_nothing_from_nothing_to_count(self):
        pssm = pd.DataFrame({"A": [0.97], "C": [0.01], "G": [0.01], "T": [0.01]})
        # windows, none scorable: counted, found none
        assert pm.gseq_pwm("NNNN", pssm, mode="count", score_thresh=-1, prior=0)[0] == 0
        # a None sequence: R's NA, whose "A" R used to score as CHAR() of NA is "NA"
        for m in ("lse", "max", "count", "pos"):
            assert np.isnan(pm.gseq_pwm([None], pssm, mode=m, score_thresh=-1, prior=0)[0]), m
        np.testing.assert_array_equal(pm.gseq_kmer([None, "AA"], "A", strand=1), [np.nan, 2])

    # R's "gseq.pwm matches the pwm vtracks on random intervals"
    def test_matches_the_pwm_vtracks_on_random_intervals(self):
        rng = np.random.default_rng(29)
        pssm = pd.DataFrame([[0.7, 0.1, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1], [0.1, 0.6, 0.2, 0.1]],
                            columns=["A", "C", "G", "T"])
        w = len(pssm) - 1
        sizes = dict(zip(pm.gintervals_all()["chrom"], pm.gintervals_all()["end"], strict=True))
        starts = np.sort(rng.choice(200, 12, replace=False)) * 1000 + 10000
        # short and long intervals on chr1, plus the end of chrX (R takes chr20)
        iv = pd.DataFrame({
            "chrom": ["chr1"] * 12 + ["chrX"],
            "start": list(starts) + [sizes["chrX"] - 41],
            "end": list(starts + np.r_[3:6, rng.integers(20, 301, 9)]) + [sizes["chrX"]],
        })
        size = iv["chrom"].map(sizes).to_numpy()
        # gseq_pwm gets the interval padded by w - 1 on each side (clipped to the
        # chromosome), with start_pos / end_pos marking the interval
        pad = iv.assign(start=np.maximum(0, iv["start"] - w), end=np.minimum(size, iv["end"] + w))
        seqs = pm.gseq_extract(pad)
        roi_start = (iv["start"] - pad["start"] + 1).tolist()
        roi_end = (iv["end"] - pad["start"]).tolist()
        funcs = {"lse": "pwm", "max": "pwm.max", "count": "pwm.count"}
        try:
            for ext in (False, True):
                # strand 0 stands for bidirect = True
                for strand0 in (0, 1, -1):
                    bidirect = strand0 == 0
                    strand = 1 if bidirect else strand0
                    for mode, func in funcs.items():
                        thresh = -4.5 if mode == "count" else None
                        kw = {} if thresh is None else {"score_thresh": thresh}
                        pm.gvtrack_create("v", None, func, pssm=pssm, bidirect=bidirect, strand=strand,
                                          extend=ext, prior=0.01, **kw)
                        vt = pm.gextract("v", iv, iterator=iv).sort_values("intervalID")["v"].to_numpy()
                        for skip in (True, False):
                            gs = pm.gseq_pwm(seqs, pssm, mode=mode, bidirect=bidirect, strand=strand,
                                             start_pos=roi_start, end_pos=roi_end, extend=ext, prior=0.01,
                                             skip_gaps=skip, **kw)
                            np.testing.assert_allclose(gs, vt, rtol=1e-5,
                                                       err_msg=f"{mode} {ext} {bidirect} {strand} {skip}")
        finally:
            pm.gvtrack_clear()


class TestGseqPwmGaps:
    """Gap character handling."""

    def test_skip_gaps_default(self):
        """Gap characters are skipped by default."""
        pssm = _create_test_pssm()
        # "A-C" with gap skipping = "AC" match
        seq = "A-C"
        result = pm.gseq_pwm(
            [seq], pssm, mode="count", bidirect=False, prior=0,
            score_thresh=0, skip_gaps=True
        )
        assert result[0] == 1

    def test_no_skip_gaps(self):
        """Without gap skipping, '-' breaks the match."""
        pssm = _create_test_pssm()
        seq = "A-C"
        result = pm.gseq_pwm(
            [seq], pssm, mode="count", bidirect=False, prior=0,
            score_thresh=0, skip_gaps=False
        )
        assert result[0] == 0

    def test_custom_gap_chars(self):
        """Custom gap characters are respected."""
        pssm = _create_test_pssm()
        seq = "A_C"
        result = pm.gseq_pwm(
            [seq], pssm, mode="count", bidirect=False, prior=0,
            score_thresh=0, skip_gaps=True, gap_chars=["_"]
        )
        assert result[0] == 1


class TestGseqPwmNeutralChars:
    """Neutral character handling."""

    def test_neutral_average_policy(self):
        """Neutral chars scored as average log-prob per column."""
        pssm = np.array([[0.7, 0.1, 0.1, 0.1]])  # 1-position motif
        seq = "N"
        # Average policy: log(mean([0.7+prior, 0.1+prior, ...] / sum))
        result = pm.gseq_pwm(
            [seq], pssm, mode="max", bidirect=False, prior=0.01,
            neutral_chars=["N"], neutral_chars_policy="average"
        )
        # Should not be NaN — average policy produces a finite score
        assert np.isfinite(result[0])

    def test_neutral_na_policy(self):
        """neutral_chars_policy='na' returns NaN when neutral char in window."""
        pssm = np.array([[0.7, 0.1, 0.1, 0.1]])
        seq = "N"
        result = pm.gseq_pwm(
            [seq], pssm, mode="max", bidirect=False, prior=0.01,
            neutral_chars=["N"], neutral_chars_policy="na"
        )
        assert np.isnan(result[0])

    @pytest.mark.parametrize("mode", ["lse", "max", "pos", "count"])
    @pytest.mark.parametrize("strand", [0, 1, -1])
    def test_na_policy_at_every_position(self, mode, strand):
        """With "na" the neutral character is found wherever it is in the window, also after a
        character that cannot be scored; the other policies score such a window -inf."""
        pssm = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.7, 0.1]])
        kw = {"mode": mode, "bidirect": strand == 0, "strand": strand or 1, "neutral_chars": ["N"]}
        if mode == "count":
            kw["score_thresh"] = -20.0
        windows = ["".join(x) for x in itertools.product("ARNn", repeat=3)]
        neutral = np.array(["N" in x.upper() for x in windows])
        unscorable = np.array(["R" in x for x in windows])
        got = pm.gseq_pwm(windows, pssm, neutral_chars_policy="na", **kw)
        plain = pm.gseq_pwm(windows, pssm, **{**kw, "neutral_chars": None})
        np.testing.assert_array_equal(got[~neutral], plain[~neutral])
        assert np.isnan(got[neutral]).all()
        for policy in ("average", "log_quarter"):
            other = pm.gseq_pwm(windows, pssm, neutral_chars_policy=policy, **kw)
            np.testing.assert_array_equal(
                other[unscorable], {"pos": np.nan, "count": 0}.get(mode, -np.inf))
        # one such window makes the sequence NaN, as NAR does; a region without it does not
        got = pm.gseq_pwm(["ACGACGNAR", "ACGACGRAN"], pssm, neutral_chars_policy="na", **kw)
        assert np.isnan(got).all()
        got = pm.gseq_pwm(["ACGACGNAR", "ACGACGRAN"], pssm, neutral_chars_policy="na", start_pos=1, end_pos=6, **kw)
        assert np.isfinite(got).all()

    def test_neutral_log_quarter_policy(self):
        """neutral_chars_policy='log_quarter' uses log(0.25) for neutral chars."""
        pssm = np.array([[0.7, 0.1, 0.1, 0.1]])
        seq = "N"
        expected = math.log(0.25)
        result = pm.gseq_pwm(
            [seq], pssm, mode="max", bidirect=False, prior=0,
            neutral_chars=["N"], neutral_chars_policy="log_quarter"
        )
        assert abs(result[0] - expected) < 1e-4


class TestGseqPwmPSSMFormats:
    """PSSM can be provided as numpy array or DataFrame."""

    def test_pssm_as_dataframe(self):
        """PSSM as DataFrame with A,C,G,T columns."""
        pssm_df = pd.DataFrame(
            {"A": [1.0, 0.0], "C": [0.0, 1.0], "G": [0.0, 0.0], "T": [0.0, 0.0]}
        )
        pssm_np = _create_test_pssm()
        seq = "ACGTACGT"
        r1 = pm.gseq_pwm([seq], pssm_df, mode="lse", bidirect=False, prior=0.01)
        r2 = pm.gseq_pwm([seq], pssm_np, mode="lse", bidirect=False, prior=0.01)
        assert abs(r1[0] - r2[0]) < 1e-10

    def test_pssm_dataframe_extra_columns(self):
        """PSSM DataFrame with extra columns — only A,C,G,T used."""
        pssm_extra = pd.DataFrame(
            {
                "A": [0.7, 0.1],
                "C": [0.1, 0.7],
                "G": [0.1, 0.1],
                "T": [0.1, 0.1],
                "name": ["pos1", "pos2"],
                "score": [1.0, 2.0],
            }
        )
        pssm_plain = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1]])
        seq = "ACGTACGT"
        r1 = pm.gseq_pwm([seq], pssm_extra, mode="max", bidirect=False, prior=0.01)
        r2 = pm.gseq_pwm([seq], pssm_plain, mode="max", bidirect=False, prior=0.01)
        assert abs(r1[0] - r2[0]) < 1e-10

    def test_pssm_dataframe_reordered_columns(self):
        """PSSM DataFrame with columns in non-standard order."""
        pssm_reorder = pd.DataFrame(
            {
                "T": [0.1, 0.7],
                "G": [0.1, 0.1],
                "C": [0.7, 0.1],
                "A": [0.1, 0.1],
            }
        )
        pssm_standard = np.array([[0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]])
        seq = "ACGTACGT"
        r1 = pm.gseq_pwm([seq], pssm_reorder, mode="lse", bidirect=False, prior=0.01)
        r2 = pm.gseq_pwm([seq], pssm_standard, mode="lse", bidirect=False, prior=0.01)
        assert abs(r1[0] - r2[0]) < 1e-10


class TestGseqPwmReturnStrand:
    """pos mode with return_strand=True returns DataFrame."""

    def test_return_strand_dataframe(self):
        """return_strand=True produces a DataFrame with pos and strand columns."""
        pssm = _create_test_pssm()
        seq = "ACGTACGT"
        result = pm.gseq_pwm(
            [seq], pssm, mode="pos", bidirect=True, prior=0.01,
            return_strand=True,
        )
        assert isinstance(result, pd.DataFrame)
        assert "pos" in result.columns
        assert "strand" in result.columns
        assert len(result) == 1

    def test_return_strand_values(self):
        """return_strand gives correct strand indicator."""
        pssm = _create_test_pssm()
        # "AC" is at position 1 on forward strand
        seq = "ACTTTT"
        result = pm.gseq_pwm(
            [seq], pssm, mode="pos", bidirect=True, prior=0.01,
            return_strand=True,
        )
        # The best match should be "AC" on the forward strand
        assert result["pos"].iloc[0] == 1
        assert result["strand"].iloc[0] == 1


class TestGseqPwmSingleString:
    """Accept a single string (not just list)."""

    def test_single_string_input(self):
        """A single string (not list) should be accepted."""
        pssm = _create_test_pssm()
        result = pm.gseq_pwm("ACGTACGT", pssm, mode="lse", bidirect=False, prior=0.01)
        assert len(result) == 1
        assert np.isfinite(result[0])


class TestGseqPwmPrior:
    """Prior (pseudocount) handling."""

    def test_prior_zero_exact_match(self):
        """With prior=0, exact match of 'AC' gives score 0."""
        pssm = _create_test_pssm()
        result = pm.gseq_pwm(["AC"], pssm, mode="max", bidirect=False, prior=0)
        assert result[0] == 0.0

    def test_prior_zero_no_match_gives_neg_inf(self):
        """With prior=0, no match gives -Inf."""
        pssm = _create_test_pssm()
        result = pm.gseq_pwm(["GG"], pssm, mode="max", bidirect=False, prior=0)
        assert result[0] == -np.inf

    def test_prior_nonzero_softens_scores(self):
        """With prior > 0, even mismatches get finite scores."""
        pssm = _create_test_pssm()
        result = pm.gseq_pwm(["GG"], pssm, mode="max", bidirect=False, prior=0.01)
        assert np.isfinite(result[0])
        assert result[0] < 0  # Still negative


class TestGseqPwmScoreThresh:
    """Score threshold for count mode."""

    def test_high_threshold_zero_count(self):
        """High threshold yields zero count."""
        pssm = _create_test_pssm()
        result = pm.gseq_pwm(
            ["ACGTACGT"], pssm, mode="count", bidirect=False,
            prior=0.01, score_thresh=100
        )
        assert result[0] == 0

    def test_low_threshold_counts_all(self):
        """Very low threshold counts all positions."""
        pssm = _create_test_pssm()
        seq = "ACGTACGT"
        w = pssm.shape[0]
        n_positions = len(seq) - w + 1
        result = pm.gseq_pwm(
            [seq], pssm, mode="count", bidirect=False,
            prior=0.01, score_thresh=-1000
        )
        assert result[0] == n_positions


# ---------------------------------------------------------------------------
# PWM count via virtual tracks  (ported from R test-pwm-count.R)
# ---------------------------------------------------------------------------


def _remove_all_vtracks():
    """Remove all virtual tracks."""
    for vt in pm.gvtrack_ls():
        pm.gvtrack_rm(vt)


class TestPwmCountVtrack:
    """PWM count virtual track tests (ported from R test-pwm-count.R)."""

    @pytest.fixture(autouse=True)
    def _cleanup_vtracks(self):
        _remove_all_vtracks()
        yield
        _remove_all_vtracks()

    def test_count_hits_above_threshold(self):
        """pwm.count counts hits above threshold (prior=0, score_thresh=0)."""
        pssm = _create_test_pssm()  # AC motif

        test_intervals = pm.gintervals(["1"], [200], [240])
        seq = pm.gseq_extract(test_intervals)[0].upper()

        # Count AC occurrences manually
        ac_count = seq.count("AC")

        # Note: pymisha requires explicit strand=1 when bidirect=False
        # (strand=0 default scans no strand in the C++ vtrack path)
        pm.gvtrack_create(
            "count_hits", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=False,
            prior=0, score_thresh=0, strand=1,
        )

        result = pm.gextract("count_hits", test_intervals, iterator=test_intervals)
        assert result["count_hits"].iloc[0] == ac_count

    def test_count_respects_score_threshold(self):
        """Lower threshold counts more hits than higher threshold."""
        pssm = _create_test_pssm()
        test_intervals = pm.gintervals(["1"], [200], [240])

        pm.gvtrack_create(
            "count_all", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=False,
            prior=0.01, score_thresh=-10, strand=1,
        )
        pm.gvtrack_create(
            "count_strict", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=False,
            prior=0.01, score_thresh=-1, strand=1,
        )

        result = pm.gextract(
            ["count_all", "count_strict"], test_intervals, iterator=test_intervals
        )
        assert result["count_all"].iloc[0] >= result["count_strict"].iloc[0]
        assert result["count_all"].iloc[0] >= 0
        assert result["count_strict"].iloc[0] >= 0

    def test_count_bidirect_true(self):
        """Bidirectional should count at least as many as forward-only."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [240])

        pm.gvtrack_create(
            "count_fwd", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=False,
            prior=0.01, score_thresh=-5, strand=1,
        )
        pm.gvtrack_create(
            "count_bidi", None, func="pwm.count",
            pssm=pssm, bidirect=True, extend=False,
            prior=0.01, score_thresh=-5,
        )

        result = pm.gextract(
            ["count_fwd", "count_bidi"], test_interval, iterator=test_interval
        )
        assert result["count_bidi"].iloc[0] >= result["count_fwd"].iloc[0]

    def test_count_honors_extend_parameter(self):
        """extend=True can count additional positions at boundary."""
        pssm = _create_test_pssm()
        test_intervals = pm.gintervals(["1"], [200], [210])

        pm.gvtrack_create(
            "count_noext", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=False,
            prior=0.01, score_thresh=-5, strand=1,
        )
        pm.gvtrack_create(
            "count_ext", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-5, strand=1,
        )

        result = pm.gextract(
            ["count_noext", "count_ext"], test_intervals, iterator=test_intervals
        )
        assert result["count_ext"].iloc[0] >= result["count_noext"].iloc[0]

    def test_count_with_iterator_shifts(self):
        """pwm.count with vtrack iterator shifts returns non-negative count."""
        pssm = _create_test_pssm()
        base = pm.gintervals(["1"], [2000], [2040])

        pm.gvtrack_create(
            "count_shift", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-5, strand=1,
        )
        pm.gvtrack_iterator("count_shift", sshift=-10, eshift=10)

        result = pm.gextract("count_shift", base, iterator=base)
        assert result["count_shift"].iloc[0] >= 0

    def test_count_returns_0_for_very_high_threshold(self):
        """With very high threshold, nothing should pass."""
        pssm = _create_test_pssm()
        test_intervals = pm.gintervals(["1"], [200], [240])

        pm.gvtrack_create(
            "count_impossible", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=False,
            prior=0.01, score_thresh=100, strand=1,
        )

        result = pm.gextract("count_impossible", test_intervals, iterator=test_intervals)
        assert result["count_impossible"].iloc[0] == 0

    def test_count_with_strand_parameter(self):
        """pwm.count with strand=1 and strand=-1 produce non-negative counts."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [240])

        pm.gvtrack_create(
            "count_plus", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-5, strand=1,
        )
        pm.gvtrack_create(
            "count_minus", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-5, strand=-1,
        )

        result = pm.gextract(
            ["count_plus", "count_minus"], test_interval, iterator=test_interval
        )
        assert result["count_plus"].iloc[0] >= 0
        assert result["count_minus"].iloc[0] >= 0

    def test_count_matches_manual_counting_perfect_matches(self):
        """pwm.count with prior=0, thresh=0 matches manual AC count."""
        pssm = _create_test_pssm()
        test_intervals = pm.gintervals(["1"], [200], [240])
        seq = pm.gseq_extract(test_intervals)[0].upper()
        ac_count = seq.count("AC")

        pm.gvtrack_create(
            "count_exact", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=False,
            prior=0, score_thresh=0, strand=1,
        )

        result = pm.gextract("count_exact", test_intervals, iterator=test_intervals)
        assert result["count_exact"].iloc[0] == ac_count

    def test_count_bidirect_equals_lse_union(self):
        """Bidi count equals number of positions passing LSE-combined PWM threshold."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [300])

        # Per-position PWM scores
        pm.gvtrack_create(
            "pwm_plus", None, func="pwm",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=1,
        )
        pm.gvtrack_create(
            "pwm_minus", None, func="pwm",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=-1,
        )
        pm.gvtrack_create(
            "pwm_bidi", None, func="pwm",
            pssm=pssm, bidirect=True, extend=True,
            prior=0.01, score_thresh=-10,
        )

        pwm_result = pm.gextract(
            ["pwm_plus", "pwm_minus", "pwm_bidi"], test_interval, iterator=1
        )
        n_pwm_plus = int((pwm_result["pwm_plus"] > -10).sum())
        n_pwm_minus = int((pwm_result["pwm_minus"] > -10).sum())
        n_pwm_bidi = int((pwm_result["pwm_bidi"] > -10).sum())

        # Count vtracks
        pm.gvtrack_create(
            "count_plus", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=1,
        )
        pm.gvtrack_create(
            "count_minus", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=-1,
        )
        pm.gvtrack_create(
            "count_bidi", None, func="pwm.count",
            pssm=pssm, bidirect=True, extend=True,
            prior=0.01, score_thresh=-10,
        )

        result = pm.gextract(
            ["count_plus", "count_minus", "count_bidi"],
            test_interval, iterator=test_interval,
        )

        assert result["count_plus"].iloc[0] == n_pwm_plus
        assert result["count_minus"].iloc[0] == n_pwm_minus
        assert result["count_bidi"].iloc[0] == n_pwm_bidi

    def test_count_bidi_equals_union_lse_matches_pwm_thresholding(self):
        """Bidi count equals LSE-combined PWM thresholding per position."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [300])

        pm.gvtrack_create(
            "pwm_plus", None, func="pwm",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=1,
        )
        pm.gvtrack_create(
            "pwm_minus", None, func="pwm",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=-1,
        )
        pm.gvtrack_create(
            "pwm_bidi", None, func="pwm",
            pssm=pssm, bidirect=True, extend=True,
            prior=0.01, score_thresh=-10,
        )

        pwm_result = pm.gextract(
            ["pwm_plus", "pwm_minus", "pwm_bidi"], test_interval, iterator=1
        )
        n_pwm_plus = int((pwm_result["pwm_plus"] > -10).sum())
        n_pwm_minus = int((pwm_result["pwm_minus"] > -10).sum())
        n_pwm_bidi = int((pwm_result["pwm_bidi"] > -10).sum())

        pm.gvtrack_create(
            "count_plus", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=1,
        )
        pm.gvtrack_create(
            "count_minus", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=-1,
        )
        pm.gvtrack_create(
            "count_bidi", None, func="pwm.count",
            pssm=pssm, bidirect=True, extend=True,
            prior=0.01, score_thresh=-10,
        )

        result = pm.gextract(
            ["count_plus", "count_minus", "count_bidi"],
            test_interval, iterator=test_interval,
        )

        assert result["count_plus"].iloc[0] == n_pwm_plus
        assert result["count_minus"].iloc[0] == n_pwm_minus
        assert result["count_bidi"].iloc[0] == n_pwm_bidi

    def test_count_spatial_can_increase_counts(self):
        """Spatial weighting can increase counts over non-spatial at positive threshold."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [300])

        pm.gvtrack_create(
            "count_nospatial", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0, score_thresh=math.log(2), strand=1,
        )
        pm.gvtrack_create(
            "count_spatial", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0, score_thresh=math.log(2), strand=1,
            spat_factor=[0.5, 1.0, 2.0, 1.0, 0.5],
            spat_bin=20,
        )

        res = pm.gextract(
            ["count_nospatial", "count_spatial"], test_interval, iterator=test_interval
        )
        assert res["count_spatial"].iloc[0] >= res["count_nospatial"].iloc[0]

    def test_count_rejects_non_positive_spatial_weights(self):
        """spat_factor with zero value should be rejected."""
        pssm = _create_test_pssm()

        with pytest.raises((ValueError, Exception)):
            pm.gvtrack_create(
                "count_bad_spat", None, func="pwm.count",
                pssm=pssm, bidirect=True, extend=True,
                spat_factor=[1.0, 0.0, 1.0], spat_bin=10,
            )

    def test_count_prior_reduces_counts(self):
        """Prior > 0 reduces counts when threshold is fixed at 0."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [300])

        pm.gvtrack_create(
            "count_prior0", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=False,
            prior=0, score_thresh=0, strand=1,
        )
        pm.gvtrack_create(
            "count_prior01", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=False,
            prior=0.1, score_thresh=0, strand=1,
        )

        out = pm.gextract(
            ["count_prior0", "count_prior01"], test_interval, iterator=test_interval
        )
        assert out["count_prior0"].iloc[0] >= out["count_prior01"].iloc[0]

    def test_count_with_many_vtracks_in_one_call_consistent(self):
        """5 identical pwm.count vtracks scored in one call return consistent values."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [300])

        vnames = []
        for i in range(5):
            name = f"count_rep_{i}"
            pm.gvtrack_create(
                name, None, func="pwm.count",
                pssm=pssm, bidirect=False, extend=True,
                prior=0.01, score_thresh=-5, strand=1,
            )
            vnames.append(name)

        res = pm.gextract(vnames, test_interval, iterator=test_interval)

        base = res[vnames[0]].iloc[0]
        assert base >= 0
        for nm in vnames[1:]:
            assert res[nm].iloc[0] == base

    def test_count_shift_equivalence(self):
        """Shifted vtrack over base equals unshifted over expanded iterator."""
        pssm = _create_test_pssm()

        base60 = pm.gintervals(["1"], [2100], [2160])
        base80 = pm.gintervals(["1"], [2090], [2170])

        pm.gvtrack_create(
            "pwmcount_shifted", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-5, strand=1,
        )
        pm.gvtrack_iterator("pwmcount_shifted", sshift=-10, eshift=10)

        s_shift = pm.gextract("pwmcount_shifted", base60, iterator=base60)

        pm.gvtrack_create(
            "pwmcount_unshifted", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-5, strand=1,
        )
        s_unshift = pm.gextract("pwmcount_unshifted", base80, iterator=base80)

        assert s_shift["pwmcount_shifted"].iloc[0] == s_unshift["pwmcount_unshifted"].iloc[0]

    def test_count_spatial_shift_equivalence(self):
        """Spatial + iterator shifts equivalence holds."""
        pssm = _create_test_pssm()

        base60 = pm.gintervals(["1"], [2200], [2260])
        base80 = pm.gintervals(["1"], [2190], [2270])

        pm.gvtrack_create(
            "pwmcount_spat_shifted", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-5, strand=1,
            spat_factor=[0.5, 1.0, 2.0, 1.0, 0.5],
            spat_bin=20,
        )
        pm.gvtrack_iterator("pwmcount_spat_shifted", sshift=-10, eshift=10)
        a_shift = pm.gextract("pwmcount_spat_shifted", base60, iterator=base60)

        pm.gvtrack_create(
            "pwmcount_spat_unshifted", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-5, strand=1,
            spat_factor=[0.5, 1.0, 2.0, 1.0, 0.5],
            spat_bin=20,
        )
        a_unshift = pm.gextract("pwmcount_spat_unshifted", base80, iterator=base80)

        assert (
            a_shift["pwmcount_spat_shifted"].iloc[0]
            == a_unshift["pwmcount_spat_unshifted"].iloc[0]
        )

    def test_count_strand_minus_matches_pwm_minus_sliding(self):
        """strand=-1 count matches per-position minus-strand PWM thresholding (sliding path)."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [300])

        pm.gvtrack_create(
            "pwm_minus", None, func="pwm",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=-1,
        )
        pwm = pm.gextract("pwm_minus", test_interval, iterator=1)
        n_minus = int((pwm["pwm_minus"] > -10).sum())

        pm.gvtrack_create(
            "count_minus", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=-1,
        )
        res = pm.gextract("count_minus", test_interval, iterator=test_interval)
        assert res["count_minus"].iloc[0] == n_minus

    def test_count_strand_minus_matches_pwm_minus_spatial_unity(self):
        """strand=-1 with spatial weights=1 matches per-position minus-strand PWM."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [300])

        pm.gvtrack_create(
            "pwm_minus", None, func="pwm",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=-1,
        )
        pwm = pm.gextract("pwm_minus", test_interval, iterator=1)
        n_minus = int((pwm["pwm_minus"] > -10).sum())

        pm.gvtrack_create(
            "count_minus_spat", None, func="pwm.count",
            pssm=pssm, bidirect=False, extend=True,
            prior=0.01, score_thresh=-10, strand=-1,
            spat_factor=[1.0] * 5, spat_bin=20,
        )
        res = pm.gextract("count_minus_spat", test_interval, iterator=test_interval)
        assert res["count_minus_spat"].iloc[0] == n_minus

    def test_count_bidirect_ignores_strand(self):
        """When bidirect=True, strand parameter is ignored (union semantics)."""
        pssm = _create_test_pssm()
        test_interval = pm.gintervals(["1"], [200], [300])

        pm.gvtrack_create(
            "count_bidi_s1", None, func="pwm.count",
            pssm=pssm, bidirect=True, extend=True,
            prior=0.01, score_thresh=-10, strand=1,
        )
        pm.gvtrack_create(
            "count_bidi_sneg1", None, func="pwm.count",
            pssm=pssm, bidirect=True, extend=True,
            prior=0.01, score_thresh=-10, strand=-1,
        )

        out = pm.gextract(
            ["count_bidi_s1", "count_bidi_sneg1"],
            test_interval, iterator=test_interval,
        )
        assert out["count_bidi_s1"].iloc[0] == out["count_bidi_sneg1"].iloc[0]


# ---------------------------------------------------------------------------
# Serial equivalents of R parallel tests (test-gseq_pwm-parallel.R)
# ---------------------------------------------------------------------------

class TestGseqPwmBulkScoring:
    """Port of R parallel tests as serial equivalents.

    The R tests compare parallel vs sequential execution to ensure identical
    results. Since pymisha does not support multitask gseq_pwm, we port the
    serial-equivalent logic: many sequences, various modes and options.
    """

    @staticmethod
    def _make_random_seqs(n, length, seed=60427):
        """Generate n random DNA sequences of given length."""
        rng = np.random.RandomState(seed)
        bases = list("ACGT")
        return [
            "".join(rng.choice(bases, size=length)) for _ in range(n)
        ]

    def test_bulk_lse_many_sequences(self):
        """LSE mode on 1000 sequences of length 50."""
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(1000, 50)
        result = pm.gseq_pwm(seqs, pssm, mode="lse", bidirect=False, prior=0.01)
        assert len(result) == 1000
        assert all(np.isfinite(result))

    def test_bulk_max_bidirect(self):
        """Max mode bidirectional on 500 sequences of length 100."""
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(500, 100)
        result = pm.gseq_pwm(seqs, pssm, mode="max", bidirect=True, prior=0.01)
        assert len(result) == 500
        assert all(np.isfinite(result))

    def test_bulk_pos_mode(self):
        """Pos mode on 300 sequences of length 80."""
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(300, 80)
        result = pm.gseq_pwm(
            seqs, pssm, mode="pos", bidirect=False,
            return_strand=False, prior=0.01,
        )
        assert len(result) == 300
        assert all(r >= 1 for r in result)

    def test_bulk_pos_with_return_strand(self):
        """Pos mode with return_strand=True on 200 sequences."""
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(200, 60)
        result = pm.gseq_pwm(
            seqs, pssm, mode="pos", bidirect=True,
            return_strand=True, prior=0.01,
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 200
        assert "pos" in result.columns
        assert "strand" in result.columns

    def test_bulk_count_mode(self):
        """Count mode on 400 sequences of length 70 with threshold."""
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(400, 70)
        result = pm.gseq_pwm(
            seqs, pssm, mode="count", score_thresh=-2,
            bidirect=True, prior=0.01,
        )
        assert len(result) == 400
        assert all(r >= 0 for r in result)

    def test_bulk_roi_parameters(self):
        """Many sequences with fixed start_pos / end_pos (scalar ROI)."""
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(200, 100)
        # pymisha gseq_pwm accepts scalar start_pos/end_pos (not per-sequence arrays)
        result = pm.gseq_pwm(
            seqs, pssm, mode="max",
            start_pos=10, end_pos=50, prior=0.01,
        )
        assert len(result) == 200

    def test_edge_case_empty_sequence_list(self):
        """Empty sequence list returns length-0 result."""
        pssm = _create_test_pssm()
        result = pm.gseq_pwm([], pssm, mode="lse", prior=0.01)
        assert len(result) == 0

    def test_edge_case_single_sequence(self):
        """Single sequence produces finite result."""
        pssm = _create_test_pssm()
        result = pm.gseq_pwm(["ACGTACGTACGT"], pssm, mode="max", prior=0.01)
        assert len(result) == 1
        assert np.isfinite(result[0])

    def test_edge_case_fewer_than_processes(self):
        """Two sequences (fewer than typical parallel processes) still work."""
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(2, 50)
        result = pm.gseq_pwm(seqs, pssm, mode="lse", prior=0.01)
        assert len(result) == 2

    def test_all_strand_modes_consistency(self):
        """Forward, reverse, and both-strand modes all produce valid output.

        Both strands is ``bidirect=True``, where ``strand`` is ignored. It used
        to be spelled ``strand=0, bidirect=False``, which is refused now: one
        strand is read there and 0 cannot name it.
        """
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(200, 60)

        result_fwd = pm.gseq_pwm(
            seqs, pssm, mode="max", bidirect=False, strand=1, prior=0.01
        )
        result_rev = pm.gseq_pwm(
            seqs, pssm, mode="max", bidirect=False, strand=-1, prior=0.01
        )
        result_both = pm.gseq_pwm(
            seqs, pssm, mode="max", bidirect=True, prior=0.01
        )

        assert len(result_fwd) == 200
        assert len(result_rev) == 200
        assert len(result_both) == 200
        assert all(np.isfinite(result_fwd))
        assert all(np.isfinite(result_rev))
        assert all(np.isfinite(result_both))

        with pytest.raises(ValueError, match="explicit strand"):
            pm.gseq_pwm(seqs, pssm, mode="max", bidirect=False, strand=0, prior=0.01)

    def test_different_prior_values(self):
        """Different priors produce different scores on the same data."""
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(150, 50)

        results = {}
        for prior_val in [0.0, 0.01, 0.1, 1.0]:
            results[prior_val] = pm.gseq_pwm(
                seqs, pssm, mode="lse", prior=prior_val
            )
            assert len(results[prior_val]) == 150

        # Different priors should produce different scores
        assert not np.allclose(results[0.0], results[1.0], equal_nan=True)

    def test_deterministic_results(self):
        """Multiple runs produce identical results."""
        pssm = _create_test_pssm()
        seqs = self._make_random_seqs(300, 60)

        r1 = pm.gseq_pwm(seqs, pssm, mode="max", bidirect=True, prior=0.01)
        r2 = pm.gseq_pwm(seqs, pssm, mode="max", bidirect=True, prior=0.01)
        r3 = pm.gseq_pwm(seqs, pssm, mode="max", bidirect=True, prior=0.01)

        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(r1, r3)


class TestCountRequiresThreshold:
    """R misha 5.11.20 requires score.thresh for counting; pymisha follows."""

    def test_gseq_pwm_count_without_threshold_raises(self):
        pssm = _create_test_pssm()
        with pytest.raises(ValueError, match="score_thresh"):
            pm.gseq_pwm(["ACGTACGTACGT"], pssm, mode="count")

    def test_gvtrack_pwm_count_without_threshold_raises(self):
        pssm = _create_test_pssm()
        with pytest.raises(ValueError, match="score_thresh"):
            pm.gvtrack_create("vt_count_nothresh", None, func="pwm.count", pssm=pssm)

    def test_other_modes_still_default(self):
        """Only 'count' needs a threshold - the rest are unaffected."""
        pssm = _create_test_pssm()
        assert np.isfinite(pm.gseq_pwm(["ACGTACGTACGT"], pssm, mode="max")).all()


class TestScoreThreshCoercion:
    """R misha's .coerce_score_thresh: one number, never a silent default."""

    @pytest.mark.parametrize("bad", [float("nan"), "not-a-number", [-8, -9], [], True])
    def test_uncoercible_thresholds_raise(self, bad):
        pssm = _create_test_pssm()
        with pytest.raises(ValueError, match="score_thresh"):
            pm.gseq_pwm(["ACGTACGTACGT"], pssm, mode="count", score_thresh=bad)

    def test_string_spelling_is_accepted(self):
        """R's as.numeric() takes a character spelling, so pymisha does too."""
        pssm = _create_test_pssm()
        seq = ["ACGTACGTACGT"]
        assert pm.gseq_pwm(seq, pssm, mode="count", score_thresh="-8") == \
            pm.gseq_pwm(seq, pssm, mode="count", score_thresh=-8.0)

    def test_nan_threshold_raises_on_vtrack(self):
        pssm = _create_test_pssm()
        with pytest.raises(ValueError, match="score_thresh"):
            pm.gvtrack_create("vt_nan_thresh", None, func="pwm.count",
                              pssm=pssm, score_thresh=float("nan"))

    def test_edit_distance_requires_threshold(self):
        pssm = _create_test_pssm()
        with pytest.raises(ValueError, match="score_thresh"):
            pm.gvtrack_create("vt_ed_nothresh", None, func="pwm.edit_distance",
                              pssm=pssm)


@pytest.mark.parametrize("policy", ["average", "log_quarter"])
def test_gseq_pwm_pos_ties_and_na_strand_match_r(policy):
    """R misha 5.15.1: pos 4, 1, 4, NA and strand -1, -1, 1, NA when N is scored as
    a neutral base. On a tie the earlier start wins, then the forward strand; no
    scorable window gives NA. By default (no neutral chars) the windows holding the
    N are left out, and the third sequence gives 6, -1."""
    pssm = np.array([[1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], float)
    seqs = ["TTTCGTTAACGTT", "CGTTAACGTT", "ACGNACGTAC", "ACG"]
    neutral = ["N", "n", "*"]
    res = pm.gseq_pwm(seqs, pssm, mode="pos", bidirect=True, return_strand=True,
                      neutral_chars=neutral, neutral_chars_policy=policy)
    np.testing.assert_array_equal(res["pos"], [4, 1, 4, np.nan])
    assert res["strand"].tolist()[:3] == [-1, -1, 1]
    assert pd.isna(res["strand"][3])
    pos_only = pm.gseq_pwm(seqs, pssm, mode="pos", bidirect=True, neutral_chars=neutral,
                           neutral_chars_policy=policy)
    np.testing.assert_array_equal(pos_only, [4, 1, 4, np.nan])
    res = pm.gseq_pwm(seqs, pssm, mode="pos", bidirect=True, return_strand=True)
    np.testing.assert_array_equal(res["pos"], [4, 1, 6, np.nan])
    assert res["strand"].tolist()[:3] == [-1, -1, -1]


class TestGseqPwmBatchIsNumpy:
    """Without a region of interest the window scores are the sums numpy gives for the same
    terms, to the last bit, and the log-sum-exp over the windows is numpy's."""

    @staticmethod
    def _windows(seq, log_pssm, neutral, policy):
        """Forward and reverse-strand scores of each window of a sequence."""
        w = len(log_pssm)
        seq = seq.upper()
        code = np.array(["ACGT".find(c) for c in seq])
        fwd = np.full(len(seq) - w + 1, -np.inf)
        rev = fwd.copy()
        for i in range(len(fwd)):
            c = code[i:i + w]
            if any(ch not in "ACGT" and ch not in neutral for ch in seq[i:i + w]):
                continue
            if (c >= 0).all():
                fwd[i] = log_pssm[np.arange(w), c].sum()
                rev[i] = log_pssm[::-1][np.arange(w), 3 - c].sum()
                continue
            unknown = log_pssm.mean(axis=1) if policy == "average" else np.full(w, np.log(0.25))
            f = r = 0.0
            for j in range(w):
                f += unknown[j] if c[j] < 0 else log_pssm[j, c[j]]
                r += unknown[w - 1 - j] if c[j] < 0 else log_pssm[w - 1 - j, 3 - c[j]]
            fwd[i], rev[i] = f, r
        return fwd, rev

    @pytest.mark.parametrize("w", [1, 5, 8, 13, 20, 140])
    @pytest.mark.parametrize("neutral,policy", [(None, "average"), (["N"], "average"), (["N"], "log_quarter")])
    def test_bits(self, w, neutral, policy):
        rng = np.random.default_rng(60427)
        pssm = rng.dirichlet([0.3] * 4, size=w)
        seqs = ["".join(rng.choice(list("ACGTacgtN"), n, p=[0.12] * 8 + [0.04])) for n in
                [0, w - 1, w, w + 1, 200, 200, 200, 77, 300, 300]]
        seqs += ["".join(rng.choice(list("ACGT"), n)) for n in [200, 200, 150, 150, 150, 260]]
        seqs.append("ACGTX" * 60)
        p = pssm / pssm.sum(axis=1, keepdims=True) + 0.01
        log_pssm = np.log(p / p.sum(axis=1, keepdims=True))

        expected = {m: np.full(len(seqs), np.nan) for m in ("lse", "max", "count", "pos", "lse_fwd", "max_rev")}
        strands = np.zeros(len(seqs))
        thresh = -1.3 * w
        for i, seq in enumerate(seqs):
            if len(seq) < w:
                continue
            fwd, rev = self._windows(seq, log_pssm, neutral or [], policy)
            both = np.logaddexp(fwd, rev)

            def lse(v):
                v = v[np.isfinite(v)]
                return float(v.max() + np.log(np.sum(np.exp(v - v.max())))) if v.size else -np.inf

            expected["lse"][i] = lse(both)
            expected["lse_fwd"][i] = lse(fwd)
            expected["max"][i] = both.max()
            expected["max_rev"][i] = rev.max()
            expected["count"][i] = (both >= thresh).sum()
            best = max(fwd.max(), rev.max())
            if np.isfinite(best):
                at_f = int(np.argmax(fwd)) if fwd.max() == best else len(fwd)
                at_r = int(np.argmax(rev)) if rev.max() == best else len(rev)
                expected["pos"][i] = min(at_f, at_r) + 1
                strands[i] = 1 if at_f <= at_r else -1

        kw = {"neutral_chars": neutral, "neutral_chars_policy": policy}
        for mode in ("lse", "max"):
            got = pm.gseq_pwm(seqs, pssm, mode=mode, **kw)
            assert got.tobytes() == expected[mode].tobytes(), mode
        got = pm.gseq_pwm(seqs, pssm, mode="count", score_thresh=thresh, **kw)
        np.testing.assert_array_equal(got, expected["count"])
        got = pm.gseq_pwm(seqs, pssm, bidirect=False, strand=1, **kw)
        assert got.tobytes() == expected["lse_fwd"].tobytes()
        got = pm.gseq_pwm(seqs, pssm, mode="max", bidirect=False, strand=-1, **kw)
        assert got.tobytes() == expected["max_rev"].tobytes()
        got = pm.gseq_pwm(seqs, pssm, mode="pos", return_strand=True, **kw)
        np.testing.assert_array_equal(got["pos"], expected["pos"])
        np.testing.assert_array_equal(got["strand"].fillna(0).to_numpy(dtype=float), strands)


class TestGseqPwmRegionKernel:
    """With a region of interest, extension, gap characters or the "na" policy the scores are
    those of the window-by-window Python scorer, to the last bit."""

    @pytest.mark.parametrize("mode", ["lse", "max", "pos", "count"])
    @pytest.mark.parametrize("case", [
        {"start_pos": 5, "end_pos": 60},
        {"extend": True},
        {"start_pos": 3, "end_pos": 40, "extend": 4, "gap_chars": ["-", "N"]},
        {"neutral_chars": ["N"], "neutral_chars_policy": "na", "extend": True},
        {"start_pos": 10, "spat_factor": [0.5, 2.0, 0.0, 1.5], "spat_bin": 9, "spat_min": 3, "spat_max": 70},
        {"bidirect": False, "strand": -1, "end_pos": 50, "neutral_chars": ["N", "*"],
         "neutral_chars_policy": "log_quarter"},
    ])
    def test_bits(self, mode, case):
        from pymisha import sequence as seqmod

        rng = np.random.default_rng(60427)
        w = 7
        pssm = rng.dirichlet([0.3] * 4, size=w)
        seqs = ["".join(rng.choice(list("ACGTacgtN-*"), n, p=[0.11] * 8 + [0.05, 0.04, 0.03]))
                for n in rng.integers(0, 120, 60)]
        kw = dict(case, mode=mode)
        if mode == "count":
            kw["score_thresh"] = -9.0
        got = pm.gseq_pwm(seqs, pssm, return_strand=mode == "pos", **kw)

        p = pssm / pssm.sum(axis=1, keepdims=True) + 0.01
        log_pssm = np.log(p / p.sum(axis=1, keepdims=True))
        bidirect = case.get("bidirect", True)
        spat = case.get("spat_factor")
        gaps = frozenset(case.get("gap_chars", ["-", "."]))
        expected = [
            seqmod._pwm_score_sequence(
                s.upper(), len(s), log_pssm, log_pssm.mean(axis=1), w, mode, bidirect or case["strand"] == 1,
                bidirect or case["strand"] == -1, kw.get("score_thresh", 0.0), case.get("start_pos"),
                case.get("end_pos"),
                case.get("extend", False), True, gaps, frozenset(case.get("neutral_chars", [])),
                case.get("neutral_chars_policy", "average"), mode == "pos",
                spat_log_factors=None if spat is None else np.log(np.maximum(spat, 1e-30)),
                spat_bin=case.get("spat_bin", 1), spat_min=case.get("spat_min"), spat_max=case.get("spat_max"),
            )
            for s in seqs
        ]
        if mode == "pos":
            np.testing.assert_array_equal(got["pos"], [e[0] for e in expected])
            np.testing.assert_array_equal(got["strand"].fillna(0).to_numpy(dtype=int), [e[1] for e in expected])
        else:
            assert np.asarray(got, dtype=float).tobytes() == np.array(expected, dtype=float).tobytes()
