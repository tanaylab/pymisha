"""The pwm edit-distance functions far from the threshold (the lse ones, below), and at the motif's best score."""

import numpy as np
import numpy.testing as npt
import pytest

import pymisha as pm

START = 10_000


@pytest.fixture(autouse=True)
def _no_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _codes(size):
    seq = pm.gseq_extract(pm.gintervals("chr1", START, START + size))[0].upper()
    return np.array(["ACGT".index(c) for c in seq])


def _logp(pssm, prior):
    q = (pssm / pssm.sum(1, keepdims=True)).astype(np.float32) + np.float32(prior)
    return np.log(q / q.sum(1, keepdims=True)).astype(float)


def _extract(func, size, iterator, **kwargs):
    pm.gvtrack_create("e", None, func=func, **kwargs)
    return pm.gextract("e", pm.gintervals("chr1", START, START + size), iterator=iterator)["e"].to_numpy(float)


def _sharp_pssm(rng, width, low):
    pssm = low * rng.uniform(1, 3, (width, 4))
    pssm[np.arange(width), rng.integers(0, 4, width)] = 1
    return pssm / pssm.sum(1, keepdims=True)


@pytest.mark.parametrize("low", [1e-3, 1e-6, 1e-12, 1e-20])
def test_lse_below_of_one_window_is_its_edit_distance(low):
    # the score of a single window is its lse score, however far below it the threshold is
    rng = np.random.default_rng(60427)
    width, size = 20, 300
    pssm = _sharp_pssm(rng, width, low)
    logp = _logp(pssm, 0)
    windows = np.lib.stride_tricks.sliding_window_view(_codes(size + width - 1), width)
    score = logp[np.arange(width), windows].sum(1)
    lowest = logp.min(1).sum()
    for share in (0.5, 0.9, 0.99):
        kwargs = {"pssm": pssm, "prior": 0, "bidirect": False, "strand": 1, "direction": "below",
                  "score_thresh": score.mean() + share * (lowest - score.mean())}
        expected = _extract("pwm.edit_distance", size, 1, **kwargs)
        assert np.isfinite(expected).all()
        npt.assert_array_equal(_extract("pwm.edit_distance.lse", size, 1, **kwargs), expected)


@pytest.mark.parametrize("bidirect", [False, True])
def test_lse_below_of_several_windows_against_all_words(bidirect):
    rng = np.random.default_rng(60427)
    width, n_windows, size = 3, 4, 300
    span = width + n_windows - 1
    words = (np.arange(4**span)[:, None] >> (2 * np.arange(span))) & 3
    code = _codes(size + span)
    for low in (1e-6, 1e-9):
        pssm = _sharp_pssm(rng, width, low)
        logp = _logp(pssm, 0)
        columns = np.arange(width)
        scores = [logp[columns, words[:, i:i + width]].sum(1) for i in range(n_windows)]
        if bidirect:
            scores += [logp[columns, 3 - words[:, i:i + width][:, ::-1]].sum(1) for i in range(n_windows)]
        lse = np.logaddexp.reduce(np.stack(scores), 0)
        levels = np.unique(lse)
        i = int(0.05 * len(levels))
        i += int(np.argmax(np.diff(levels[i:i + 50])))
        thresh = (levels[i] + levels[i + 1]) / 2
        good = words[lse <= thresh]
        fewest = np.array([(good != code[s:s + span]).sum(1).min() for s in range(0, size, n_windows)])
        got = _extract("pwm.edit_distance.lse", size, n_windows, pssm=pssm, prior=0, bidirect=bidirect, strand=1,
                       direction="below", score_thresh=thresh)
        # exhaustive up to 2 edits; beyond, the search is a heuristic that may need more, never fewer
        few = fewest <= 2
        assert few.sum() > 20
        npt.assert_array_equal(got[few], fewest[few])
        assert (got[~few] >= fewest[~few]).all()


@pytest.mark.parametrize("direction", ["above", "below"])
@pytest.mark.parametrize("width", [6, 12, 20, 40, 100])
def test_threshold_at_the_best_score(width, direction):
    # every column has to hold its best base, however the threshold was summed
    rng = np.random.default_rng(60427)
    size = 300
    for _ in range(2):
        pssm = rng.dirichlet([0.5] * 4, width)
        logp = _logp(pssm, 0.01)
        best = (logp.max(1) if direction == "above" else logp.min(1))[:, None]
        windows = np.lib.stride_tricks.sliding_window_view(_codes(size + width - 1), width)
        missing = (logp != best)[np.arange(width), windows].sum(1).astype(float)
        exact = np.log((pssm + 0.01) / (pssm + 0.01).sum(1, keepdims=True))
        backwards = np.float32(0)
        for x in best[::-1, 0]:
            backwards = np.float32(backwards + np.float32(x))
        for thresh in (exact.max(1).sum() if direction == "above" else exact.min(1).sum(), best.sum(), backwards):
            kwargs = {"pssm": pssm, "prior": 0.01, "bidirect": False, "strand": 1, "direction": direction,
                      "score_thresh": float(thresh)}
            for cap in (None, 4, 9, width):
                expected = missing if cap is None else np.where(missing > cap, np.nan, missing)
                npt.assert_array_equal(_extract("pwm.edit_distance", size, 1, max_edits=cap, **kwargs), expected)
                seqs = ["".join("ACGT"[c] for c in w) for w in windows]
                edits = pm.gseq_pwm_edits(seqs, max_edits=cap, **kwargs).drop_duplicates("seq_idx")
                got = np.full(size, np.nan)
                got[edits["seq_idx"].to_numpy(int) - 1] = edits["n_edits"]
                npt.assert_array_equal(got, expected)
            if width <= 12:
                npt.assert_array_equal(_extract("pwm.edit_distance.lse", size, 1, **kwargs), missing)
                for indels in (1, 2, 3):
                    free = _extract("pwm.edit_distance", size, 1, max_indels=indels, **kwargs)
                    assert (free <= missing).all()
                    capped = _extract("pwm.edit_distance", size, 1, max_indels=indels, max_edits=3, **kwargs)
                    npt.assert_array_equal(capped, np.where(free > 3, np.nan, free))


def test_lse_below_position_of_the_edits_found():
    """The same edits can be made in several orders, and .pos is that of the first one: the order found is
    that of R misha (the values are its)."""
    pssm = np.array([
        [.58, .01, .02, .39], [.07, .89, .01, .04], [.17, .02, .76, .04], [.2, .01, .76, .03], [.03, .95, .01, .02],
        [.3, .08, .01, .61], [.16, .66, .17, .01], [.04, .78, .17, .01], [.01, .92, .06, .01], [.05, .01, .01, .93],
        [.14, .02, .8, .05], [.01, .2, .7, .09], [.09, .2, .01, .7], [.01, .91, .07, .01], [.14, .01, .84, .02],
        [.86, .04, .01, .09], [.09, .39, .42, .1], [.06, .73, .18, .03], [.19, .01, .01, .79], [.54, .01, .43, .02]])
    for bidirect, expected in ((True, {15450: 28, 18000: 18}),
                               (False, {12050: 20, 16200: 12, 21750: 4, 24300: 30, 24350: 26})):
        ivs = pm.gintervals("chr1", list(expected), [s + 20 for s in expected])
        pm.gvtrack_create("e", None, func="pwm.edit_distance.lse.pos", pssm=pssm, prior=0.01, bidirect=bidirect,
                          direction="below", score_thresh=-35)
        assert pm.gextract("e", ivs, iterator=ivs)["e"].tolist() == list(expected.values())
