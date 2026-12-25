"""Output-parity guard for the incremental sliding-window reducer.

Windowed vtrack reductions (avg/sum/lse/exists/size) must produce identical
results whether the reduction is recomputed per output bin or maintained
incrementally across a sliding window. Expected values are computed
independently with numpy, so this test is valid both BEFORE the C++ sliding
path lands (recompute) and AFTER (slide). It is the regression net.

Port reference: R misha GenomeTrackFixedBin read_interval_reducers_only.
"""
import numpy as np
import pytest

import pymisha as pm

CHROM = 1
CHROM_LEN = 500000  # chrom 1 in the test DB


def _lse(window_with_nan):
    v = np.asarray(window_with_nan, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return np.nan
    m = v.max()
    return float(m + np.log(np.sum(np.exp(v - m))))


@pytest.fixture()
def raw_bins():
    """Per-bin values of dense_track on chrom 1 (one row per native bin)."""
    pm.gvtrack_clear()
    info = pm.gtrack_info("dense_track")
    binsize = int(info["bin_size"])
    iv = pm.gintervals(CHROM, 0, CHROM_LEN)
    raw = pm.gextract("dense_track", iv, iterator=binsize)
    raw = raw.sort_values("start").reset_index(drop=True)
    vals = raw["dense_track"].to_numpy(dtype=float)
    yield binsize, vals
    pm.gvtrack_clear()


def _expected(func, vals, binsize, sshift, eshift):
    n = len(vals)
    exp = np.empty(n, dtype=float)
    for i in range(n):
        # window coordinates with chrom-boundary clamping (apply_shift)
        start = max(0, i * binsize + sshift)
        end = min(CHROM_LEN, (i + 1) * binsize + eshift)
        sbin = start // binsize
        ebin = -(-end // binsize)  # ceil
        w = vals[sbin:ebin]
        wv = w[~np.isnan(w)]
        if func == "avg":
            exp[i] = wv.mean() if wv.size else np.nan
        elif func == "sum":
            exp[i] = wv.sum() if wv.size else np.nan
        elif func == "size":
            exp[i] = float(wv.size)
        elif func == "exists":
            exp[i] = 1.0 if wv.size else 0.0
        elif func == "lse":
            exp[i] = _lse(w)
        else:
            raise ValueError(func)
    return exp


@pytest.mark.parametrize("func", ["avg", "sum", "exists", "size", "lse"])
@pytest.mark.parametrize("sshift,eshift", [(0, 0), (-200, 200), (-1000, 1000)])
def test_windowed_reducer_matches_numpy(raw_bins, func, sshift, eshift):
    binsize, vals = raw_bins
    pm.gvtrack_create("vt", "dense_track", func=func)
    pm.gvtrack_iterator("vt", sshift=sshift, eshift=eshift)
    iv = pm.gintervals(CHROM, 0, CHROM_LEN)
    out = pm.gextract("vt", iv, iterator=binsize).sort_values("start").reset_index(drop=True)
    got = out["vt"].to_numpy(dtype=float)

    exp = _expected(func, vals, binsize, sshift, eshift)
    assert got.shape == exp.shape
    if func in ("size", "exists"):
        np.testing.assert_array_equal(got, exp)
    else:
        np.testing.assert_allclose(got, exp, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_midchrom_start_then_slide(raw_bins):
    """First read seeds at a non-zero start (goto), then slides forward."""
    binsize, vals = raw_bins
    sshift, eshift = -500, 500
    pm.gvtrack_create("vt", "dense_track", func="lse")
    pm.gvtrack_iterator("vt", sshift=sshift, eshift=eshift)
    s, e = 100000, 120000
    iv = pm.gintervals(CHROM, s, e)
    out = pm.gextract("vt", iv, iterator=binsize).sort_values("start").reset_index(drop=True)
    got = out["vt"].to_numpy(dtype=float)

    exp_full = _expected("lse", vals, binsize, sshift, eshift)
    lo, hi = s // binsize, e // binsize
    np.testing.assert_allclose(got, exp_full[lo:hi], rtol=1e-5, atol=1e-5, equal_nan=True)


def test_gap_between_blocks_forces_full_reread(raw_bins):
    """Two forward, non-adjacent blocks in one extract: the jump across the gap
    must trigger a clean full re-read, not a corrupt slide."""
    binsize, vals = raw_bins
    sshift, eshift = -300, 300
    pm.gvtrack_create("vt", "dense_track", func="sum")
    pm.gvtrack_iterator("vt", sshift=sshift, eshift=eshift)
    iv = pm.gintervals([CHROM, CHROM], [100000, 300000], [110000, 310000])
    out = pm.gextract("vt", iv, iterator=binsize).sort_values("start").reset_index(drop=True)

    exp_full = _expected("sum", vals, binsize, sshift, eshift)
    for _, r in out.iterrows():
        i = int(r["start"]) // binsize
        np.testing.assert_allclose(
            float(r["vt"]), exp_full[i], rtol=1e-5, atol=1e-5, equal_nan=True
        )


# ---- min and max alone: each window from the one before it ----

def _extreme_values(kind, n):
    rng = np.random.default_rng(60427)
    if kind == "wide":
        return rng.choice([-1, 1], n) * 10 ** rng.uniform(-30, 30, n)
    if kind == "ties":      # 0 and -0 are equal: the first of them is the extreme
        return rng.choice([-0.0, 0.0, 1, 1, 2, -2, np.nan], n)
    vals = np.round(rng.normal(0, 3, n))
    vals[rng.choice(n, n // 10, replace=False)] = 10 ** rng.uniform(-20, 20, n // 10)
    for v in (np.nan, np.inf, -np.inf):
        vals[rng.choice(n, n // 40, replace=False)] = v
    vals[2000:2600] = np.nan        # longer than any window below
    vals[4000:4300] = 0
    vals[4050:4100] = -0.0
    vals[6000:6500] = np.arange(500)
    vals[6500:7000] = np.arange(500)[::-1]
    return vals


@pytest.fixture(scope="module")
def extreme_tracks():
    bins = 50
    iv = pm.giterator_intervals(None, pm.gintervals(CHROM, 0, CHROM_LEN), iterator=bins)
    names = []
    for kind in ("wide", "ties", "mixed"):
        names.append(f"test_extremes_{kind}")
        pm.gtrack_create_dense(names[-1], "", iv, _extreme_values(kind, len(iv)), bins, np.nan)
    yield names
    pm.gvtrack_clear()
    for name in names:
        pm.gtrack_rm(name, force=True)


@pytest.mark.parametrize("shifts", [(0, 0), (-50, 50), (-450, 520), (-2000, 2000), (-20000, 20000), (0, 5000),
                                    (-9000, -300)])
@pytest.mark.parametrize("iterator", [50, 32, 700, "scattered"])
def test_min_and_max_of_a_window_from_the_last_are_those_of_the_whole_window(extreme_tracks, monkeypatch, shifts,
                                                                            iterator):
    scope = pm.gintervals([CHROM, CHROM, CHROM], [0, 150_050, 480_000], [150_000, 160_000, CHROM_LEN])
    if iterator == "scattered":     # in any order, with windows that overlap, repeat, grow and shrink
        rng = np.random.default_rng(60427)
        start = np.sort(rng.integers(0, 400_000, 2000))
        iterator = pm.gintervals(CHROM, start.tolist(), (start + rng.integers(1, 3000, 2000)).tolist())
        scope = iterator
    exprs = []
    pm.gvtrack_clear()
    for track in extreme_tracks:
        for func in ("min", "max"):
            exprs.append(f"{func}_{track}")
            pm.gvtrack_create(exprs[-1], track, func, sshift=shifts[0], eshift=shifts[1])
    slid = pm.gextract(exprs, scope, iterator=iterator)
    monkeypatch.setenv("PYMISHA_DISABLE_SLIDING_REDUCER", "1")
    whole = pm.gextract(exprs, scope, iterator=iterator)
    pm.gvtrack_clear()
    assert len(slid) > 100
    for e in exprs:
        a, b = slid[e].to_numpy(), whole[e].to_numpy()
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(np.signbit(a), np.signbit(b))
        assert np.isfinite(a).any()


def test_min_and_max_start_afresh_on_each_chromosome():
    pm.gvtrack_clear()
    for func in ("min", "max"):
        pm.gvtrack_create(func, "dense_track", func, sshift=-3000, eshift=3000)
    whole = pm.gextract(["min", "max"], pm.gintervals_all(), iterator=50)
    each = [pm.gextract(["min", "max"], pm.gintervals(c), iterator=50) for c in pm.gintervals_all()["chrom"]]
    np.testing.assert_array_equal(whole[["min", "max"]].to_numpy(),
                                  np.concatenate([d[["min", "max"]].to_numpy() for d in each]))
    pm.gvtrack_clear()
