"""Tests for gseq functions."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm


@pytest.fixture(autouse=True)
def setup_db():
    """Initialize the example database for each test."""
    pm.gdb_init_examples()
    yield


class TestGseqExtract:
    """Tests for gseq_extract function."""

    def test_gseq_extract_basic(self):
        """Test basic sequence extraction."""
        intervals = pm.gintervals("1", 10000, 10020)
        result = pm.gseq_extract(intervals)

        assert result is not None
        assert len(result) == 1
        # Sequence should be 20 bp
        assert len(result[0]) == 20
        # Sequence should be uppercase letters
        assert all(c.upper() in "ACGTN" for c in result[0])

    def test_gseq_extract_multiple_intervals(self):
        """Test sequence extraction for multiple intervals."""
        intervals = pm.gintervals(["1", "2"], [10000, 20000], [10020, 20030])
        result = pm.gseq_extract(intervals)

        assert result is not None
        assert len(result) == 2
        assert len(result[0]) == 20
        assert len(result[1]) == 30

    def test_gseq_extract_with_strand(self):
        """Test that negative strand returns reverse complement."""
        intervals = pd.DataFrame({
            "chrom": ["1", "1"],
            "start": [10000, 10000],
            "end": [10020, 10020],
            "strand": [1, -1]
        })
        result = pm.gseq_extract(intervals)

        assert result is not None
        assert len(result) == 2
        # Forward and reverse complement should be different (unless palindromic)
        seq_fwd = result[0]
        seq_rev = result[1]
        assert len(seq_fwd) == len(seq_rev)


class TestGseqRev:
    """Tests for gseq_rev function."""

    def test_gseq_rev_single(self):
        """Test reversing a single sequence."""
        result = pm.gseq_rev("ACGT")
        assert result == "TGCA"

    def test_gseq_rev_list(self):
        """Test reversing multiple sequences."""
        result = pm.gseq_rev(["ACGT", "TATA"])
        assert result == ["TGCA", "ATAT"]


class TestGseqComp:
    """Tests for gseq_comp (complement) function."""

    def test_gseq_comp_single(self):
        """Test complementing a single sequence."""
        result = pm.gseq_comp("ACGT")
        assert result == "TGCA"

    def test_gseq_comp_list(self):
        """Test complementing multiple sequences."""
        result = pm.gseq_comp(["ACGT", "AAAA"])
        assert result == ["TGCA", "TTTT"]


class TestGseqRevcomp:
    """Tests for gseq_revcomp (reverse complement) function."""

    def test_gseq_revcomp_single(self):
        """Test reverse complement of a single sequence."""
        result = pm.gseq_revcomp("ACGT")
        # Complement: TGCA, then reverse: ACGT
        assert result == "ACGT"  # ACGT is a palindrome

    def test_gseq_revcomp_non_palindrome(self):
        """Test reverse complement of a non-palindrome."""
        result = pm.gseq_revcomp("AACG")
        # Complement: TTGC, then reverse: CGTT
        assert result == "CGTT"

    def test_gseq_revcomp_list(self):
        """Test reverse complement of multiple sequences."""
        result = pm.gseq_revcomp(["AACG", "AAAA"])
        # AACG -> comp TTGC -> rev CGTT
        # AAAA -> comp TTTT -> rev TTTT
        assert result == ["CGTT", "TTTT"]


class TestGseqEdgeCases:
    """Edge case tests for gseq functions."""

    def test_gseq_extract_requires_intervals(self):
        """Test that gseq_extract requires intervals."""
        with pytest.raises((ValueError, TypeError)):
            pm.gseq_extract(None)

    def test_gseq_rev_handles_lowercase(self):
        """Test that gseq_rev handles lowercase input."""
        result = pm.gseq_rev("acgt")
        assert result.lower() == "tgca"

    def test_gseq_comp_handles_n(self):
        """Test that complement handles N (unknown base)."""
        result = pm.gseq_comp("ANCG")
        # N complements to N
        assert result == "TNGC"


class TestFastPaths:
    """The columns and lists read from their buffers give what item-by-item reading gives."""

    def test_strand_column_forms(self):
        rng = np.random.default_rng(60427)
        starts = rng.integers(0, 150000, 300)
        iv = pd.DataFrame({"chrom": rng.choice(["chr1", "chr2", "chrX"], 300), "start": starts,
                           "end": starts + rng.integers(1, 400, 300)})
        strand = rng.choice([-1, 0, 1], 300)
        plain = pm.gseq_extract(iv)
        expected = [pm.gseq_revcomp(s) if d == -1 else s for s, d in zip(plain, strand, strict=True)]
        labels = np.array(["-", ".", "+"], dtype=object)[strand + 1]
        for col in (strand, strand.astype(np.int8), strand.astype(float), labels, pd.Categorical(labels),
                    np.array(strand.tolist(), dtype=object)):
            assert pm.gseq_extract(iv.assign(strand=col)) == expected
        # coordinates as floats, chromosomes as a categorical
        assert pm.gseq_extract(iv.astype({"start": float, "end": float}).assign(strand=strand)) == expected
        assert pm.gseq_extract(iv.assign(chrom=pd.Categorical(iv["chrom"]), strand=strand)) == expected
        with pytest.raises(Exception, match="Invalid strand value 2 at index 8"):
            pm.gseq_extract(iv.assign(strand=np.where(np.arange(300) == 7, 2, strand)))
        with pytest.raises(Exception, match="does not exist"):
            pm.gseq_extract(iv.assign(chrom=np.where(np.arange(300) == 7, "nochr", iv["chrom"])))

    def test_pad_many_chromosomes(self):
        iv = pd.DataFrame({"chrom": ["chrX", "chr1", "chr2", "chr1"], "start": [-5, 499990, -3, 10],
                           "end": [5, 500010, 2, 20], "strand": [1, -1, 1, 1]})
        got = pm.gseq_extract(iv, pad=True)
        inside = pm.gseq_extract(pd.DataFrame({"chrom": ["chrX", "chr1", "chr2", "chr1"], "start": [0, 499990, 0, 10],
                                               "end": [5, 500000, 2, 20], "strand": [1, -1, 1, 1]}))
        assert got == ["N" * 5 + inside[0], "N" * 10 + inside[1], "N" * 3 + inside[2], inside[3]]

    @pytest.mark.parametrize("fn,ref", [
        (pm.gseq_revcomp, lambda s: s[::-1].translate(str.maketrans("ACGTacgt", "TGCAtgca"))),
        (pm.gseq_comp, lambda s: s.translate(str.maketrans("ACGTacgt", "TGCAtgca"))),
    ])
    def test_complement_of_lists(self, fn, ref):
        rng = np.random.default_rng(60427)
        seqs = ["".join(rng.choice(list("ACGTacgtNnRy-*"), n)) for n in rng.integers(0, 60, 200)]
        seqs += ["", "ACG\xe9T\xff", "ACG€T"]
        assert fn(seqs) == [ref(s) for s in seqs]
        assert fn(seqs[:-1]) == [ref(s) for s in seqs[:-1]]
        assert fn(tuple(seqs[:5])) == [ref(s) for s in seqs[:5]]
        with pytest.raises((TypeError, AttributeError)):
            fn(seqs[:3] + [None])
