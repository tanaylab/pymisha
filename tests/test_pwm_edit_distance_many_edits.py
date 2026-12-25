"""The pwm edit-distance virtual tracks where a window needs 5 or more edits, or the motif is long.

The counts are compared with the fewest substitutions found by sorting each window's gains.
"""

import numpy as np
import numpy.testing as npt
import pytest

import pymisha as pm

START, N = 10_000, 1_200
CAPS = (None, 1, 4, 5, 6, 10, 20)


@pytest.fixture(autouse=True)
def _no_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _case(width, direction, edits):
    """(pssm, threshold, counts): counts[w, strand] without max_edits, for a threshold that a typical
    window needs *edits* substitutions for."""
    rng = np.random.default_rng(60427 + width)
    pssm = rng.dirichlet([0.5] * 4, width)
    q = (pssm / pssm.sum(1, keepdims=True)).astype(np.float32) + np.float32(0.01)
    logp = np.log(q / q.sum(1, keepdims=True)).astype(float)
    seq = pm.gseq_extract(pm.gintervals("chr1", START, START + N + width - 1))[0].upper()
    code = np.array(["ACGT".index(c) for c in seq])
    windows = np.lib.stride_tricks.sliding_window_view(code, width)

    sign = 1 if direction == "above" else -1
    # the strand's score and the largest gains towards the threshold, each strand of each window
    score, gains = [], []
    for w in (windows, 3 - windows[:, ::-1]):
        cur = sign * logp[np.arange(width), w]
        score.append(cur.sum(1))
        gains.append(np.sort((sign * logp).max(1) - cur, axis=1)[:, ::-1].cumsum(1))
    score, gains = np.stack(score, 1), np.stack(gains, 1)
    reach = score + (gains[:, :, edits - 1] + gains[:, :, edits - 2]) / 2
    thresh = float(np.float32(sign * np.median(reach)))
    need = sign * thresh - score
    counts = np.where(need <= 0, 0, (gains < need[:, :, None]).sum(2) + 1).astype(float)
    counts[counts > width] = np.nan
    return pssm, thresh, counts


def _extract(func, iterator, **kwargs):
    pm.gvtrack_create("e", None, func=func, prior=0.01, **kwargs)
    return pm.gextract("e", pm.gintervals("chr1", START, START + N), iterator=iterator)["e"].to_numpy(float)


@pytest.mark.parametrize("direction", ["above", "below"])
@pytest.mark.parametrize(("width", "edits"), [(12, 5), (20, 7), (40, 9), (64, 15), (85, 25), (100, 30), (150, 40)])
def test_counts_of_one_strand(width, edits, direction):
    pssm, thresh, counts = _case(width, direction, edits)
    for cap in CAPS + (edits,):
        for col, strand in enumerate((1, -1)):
            expected = counts[:, col].copy()
            if cap is not None:
                expected[expected > cap] = np.nan
            got = _extract("pwm.edit_distance", 1, pssm=pssm, score_thresh=thresh, max_edits=cap,
                           bidirect=False, strand=strand, direction=direction)
            npt.assert_array_equal(got, expected, err_msg=f"max_edits={cap}, strand={strand}")
    # the comparison covers counts of 5 and more
    assert np.nanmax(counts) >= 5


@pytest.mark.parametrize(("width", "edits"), [(12, 5), (40, 9), (100, 30)])
@pytest.mark.parametrize("cap", [None, 5, 9, 35])
def test_functions_on_intervals(width, edits, cap):
    pssm, thresh, counts = _case(width, "above", edits)
    if cap is not None:
        counts[counts > cap] = np.nan
    size = 40
    blocks = counts.reshape(-1, size * 2)  # window by window, forward strand first
    filled = np.where(np.isnan(blocks), np.inf, blocks)
    first = filled.argmin(1)
    best = filled[np.arange(len(blocks)), first]
    none = np.isinf(best)
    kwargs = {"pssm": pssm, "score_thresh": thresh, "max_edits": cap, "bidirect": True}

    npt.assert_array_equal(_extract("pwm.edit_distance", size, **kwargs), np.where(none, np.nan, best))
    pos = (first // 2 + 1) * np.where(first % 2, -1, 1)
    npt.assert_array_equal(_extract("pwm.edit_distance.pos", size, **kwargs), np.where(none, np.nan, pos))

    top = _extract("pwm.max.pos", size, pssm=pssm, bidirect=True).astype(int)
    at_top = blocks[np.arange(len(blocks)), 2 * (np.abs(top) - 1) + (top < 0)]
    npt.assert_array_equal(_extract("pwm.max.edit_distance", size, **kwargs), at_top)


def test_below_on_both_strands_agrees_with_gseq_pwm_edits():
    pssm, thresh, _ = _case(12, "below", 5)
    for cap in (5, 7, None):
        kwargs = {"score_thresh": thresh, "max_edits": cap, "bidirect": True, "direction": "below"}
        got = _extract("pwm.edit_distance", 1, pssm=pssm, **kwargs)
        starts = np.arange(START, START + N)
        seqs = pm.gseq_extract(pm.gintervals("chr1", starts, starts + 12))
        edits = pm.gseq_pwm_edits(seqs, pssm, prior=0.01, **kwargs).drop_duplicates("seq_idx")
        expected = np.full(N, np.nan)
        expected[edits["seq_idx"].to_numpy() - 1] = edits["n_edits"]
        npt.assert_array_equal(got, expected)
        assert np.nanmax(expected) >= 5


@pytest.mark.parametrize("max_indels", [0, 1, 2, 3])
def test_max_edits_far_above_the_motif_length_is_no_limit(max_indels):
    pssm, thresh, _ = _case(12, "above", 5)
    kwargs = {"pssm": pssm, "score_thresh": thresh, "max_indels": max_indels, "bidirect": False, "strand": 1}
    expected = _extract("pwm.edit_distance", 20, max_edits=None, **kwargs)
    for cap in (15, 10**6, 2**31 - 1):
        npt.assert_array_equal(_extract("pwm.edit_distance", 20, max_edits=cap, **kwargs), expected)
