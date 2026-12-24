"""The edit counts of a PSSM that holds zeros (prior=0), against a search over every word: a zero
scores log(0) = -Inf, which is below every threshold, so one substitution to such a base brings a
window down however high it scores, and a window that holds one is already below."""

import itertools
import pathlib
import shutil
import tempfile

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

BASES = "ACGT"
COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}
MAX_EDITS = 3


def _score(word, pssm):
    with np.errstate(divide="ignore"):
        logp = np.log(pssm)
    return sum(logp[i, BASES.index(b)] for i, b in enumerate(word))


def _revcomp(word):
    return "".join(COMPLEMENT[b] for b in reversed(word))


def _fewest_edits(word, pssm, thresh, bidirect):
    """The fewest substitutions after which the word, and with *bidirect* its reverse complement
    too, score at or below *thresh*; None beyond MAX_EDITS."""
    for k in range(MAX_EDITS + 1):
        for positions in itertools.combinations(range(len(word)), k):
            for subs in itertools.product(BASES, repeat=k):
                if any(word[p] == b for p, b in zip(positions, subs, strict=True)):
                    continue
                edited = list(word)
                for p, b in zip(positions, subs, strict=True):
                    edited[p] = b
                edited = "".join(edited)
                if _score(edited, pssm) <= thresh and (not bidirect or _score(_revcomp(edited), pssm) <= thresh):
                    return k
    return None


@pytest.mark.parametrize("bidirect", [False, True])
def test_edits_below_a_threshold_use_the_zeros_of_the_pssm(bidirect):
    rng = np.random.default_rng(60427)
    checked = reachable_in_one = 0
    for _ in range(6):
        width = int(rng.integers(2, 4))
        pssm = rng.random((width, 4)).round(2)
        for i in range(width):
            pssm[i, rng.integers(0, 4)] = 0.0       # a base this column forbids
        pssm[pssm.sum(1) == 0, 0] = 0.5
        pssm = pssm / pssm.sum(1, keepdims=True)
        words = ["".join(w) for w in itertools.product(BASES, repeat=width)]
        finite = sorted({_score(w, pssm) for w in words if np.isfinite(_score(w, pssm))})
        for thresh in [(finite[0] + finite[-1]) / 2, finite[0] - 1]:
            rows = pm.gseq_pwm_edits(words, pssm, thresh, prior=0, bidirect=bidirect,
                                     strand=1, direction="below", max_edits=MAX_EDITS)
            got = dict(zip(rows["seq_idx"], rows["n_edits"], strict=True))
            for i, word in enumerate(words, start=1):
                expected = _fewest_edits(word, pssm, thresh, bidirect)
                checked += 1
                reachable_in_one += expected == 1
                what = f"{word} of {pssm.tolist()} below {thresh}"
                if expected is None:
                    assert i not in got, what
                else:
                    assert i in got and int(got[i]) == expected, what
    assert checked > 150 and reachable_in_one > 20


def _window_db(words, tmp_path):
    """A database whose chromosome is the words one after another, and the interval of each."""
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\n" + "".join(words) + "\n")
    pm.gdb_create(str(tmp_path / "db"), str(fasta), verbose=False)
    pm.gdb_init(str(tmp_path / "db"))
    width = len(words[0])
    starts = np.arange(len(words)) * width
    return pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + width})


def _lse(word, pssm, bidirect):
    scores = [_score(word, pssm)] + ([_score(_revcomp(word), pssm)] if bidirect else [])
    with np.errstate(divide="ignore"):
        return float(np.log(np.exp(scores).sum()))


def _fewest_lse_edits(word, pssm, thresh, below, bidirect, cap=2):
    good = (lambda w: _lse(w, pssm, bidirect) <= thresh) if below else (lambda w: _lse(w, pssm, bidirect) >= thresh)
    for k in range(cap + 1):
        for positions in itertools.combinations(range(len(word)), k):
            for subs in itertools.product(BASES, repeat=k):
                if any(word[p] == b for p, b in zip(positions, subs, strict=True)):
                    continue
                edited = list(word)
                for p, b in zip(positions, subs, strict=True):
                    edited[p] = b
                if good("".join(edited)):
                    return float(k)
    return None


def _single_subs(word, pssm, thresh, below, bidirect):
    """pwm.n_mutations: the substitutions after which the window is past the threshold, NaN for none."""
    def passes(w):
        forward, reverse = _score(w, pssm), _score(_revcomp(w), pssm)
        if below:
            return forward <= thresh and (not bidirect or reverse <= thresh)
        return forward >= thresh or (bidirect and reverse >= thresh)

    if passes(word):
        return 0.0
    count = sum(passes(word[:i] + b + word[i + 1:])
                for i in range(len(word)) for b in BASES if b != word[i])
    return float(count) if count else None


@pytest.mark.parametrize("bidirect", [False, True])
@pytest.mark.parametrize("direction", ["below", "above"])
def test_the_edit_count_virtual_tracks_use_the_zeros_of_the_pssm(direction, bidirect, tmp_path):
    """pwm.edit_distance, pwm.n_mutations and pwm.edit_distance.lse of one window each.

    "above" over both strands is left out of the n_mutations check: either strand may get there, and
    the larger count is taken (as R misha, which does not check it either)."""
    rng = np.random.default_rng(60427)
    below = direction == "below"
    checked = 0
    for case in range(4):
        width = 2 + case % 2
        pssm = rng.random((width, 4)).round(2)
        for i in range(width):
            pssm[i, rng.integers(0, 4)] = 0.0
        pssm[pssm.sum(1) == 0, 0] = 0.5
        pssm = pssm / pssm.sum(1, keepdims=True)
        words = ["".join(w) for w in itertools.product(BASES, repeat=width)]
        work = tempfile.mkdtemp(dir=str(tmp_path))
        try:
            windows = _window_db(words, pathlib.Path(work))
            pm.CONFIG["progress"] = False
            finite = sorted({_score(w, pssm) for w in words if np.isfinite(_score(w, pssm))})
            for thresh in [(finite[0] + finite[-1]) / 2, finite[0] - 1]:
                kwargs = {"pssm": pssm, "prior": 0, "score_thresh": thresh, "bidirect": bidirect,
                          "strand": None if bidirect else 1, "direction": direction, "extend": False}
                pm.gvtrack_clear()
                pm.gvtrack_create("edits", None, "pwm.edit_distance", max_edits=MAX_EDITS, **kwargs)
                pm.gvtrack_create("mutations", None, "pwm.n_mutations", **kwargs)
                pm.gvtrack_create("lse", None, "pwm.edit_distance.lse", max_edits=2, **kwargs)
                got = pm.gextract(["edits", "mutations", "lse"], windows, iterator=windows)
                for word, edits, mutations, lse in zip(words, got["edits"], got["mutations"], got["lse"],
                                                       strict=True):
                    what = f"{word} of {pssm.tolist()} {direction} {thresh} bidirect={bidirect}"
                    expected = _fewest_edits(word, pssm, thresh, bidirect) if below else None
                    if below:
                        assert (np.isnan(edits) if expected is None else edits == expected), f"edits {what}"
                    if below or not bidirect:
                        single = _single_subs(word, pssm, thresh, below, bidirect)
                        assert (np.isnan(mutations) if single is None else mutations == single), \
                            f"n_mutations {what}"
                    lse_edits = _fewest_lse_edits(word, pssm, thresh, below, bidirect)
                    assert (np.isnan(lse) if lse_edits is None else lse == lse_edits), f"lse {what}"
                    checked += 1
        finally:
            pm.gvtrack_clear()
            shutil.rmtree(work, ignore_errors=True)
    assert checked > 100
