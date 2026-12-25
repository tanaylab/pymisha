"""Bins of values that are equal to a break, or next to one, in every function that bins values.

The reference compares the values with the breaks themselves: bins (b0, b1], (b1, b2], ...,
the first one [b0, b1] with include_lowest.
"""

import numpy as np
import pytest

import pymisha as pm
from pymisha.summary import _bin_values

SEED = 60427
BINSIZE = 20


def _expected(v, breaks, include_lowest):
    breaks = np.asarray(breaks, dtype=float)
    bins = np.searchsorted(breaks, v, side="left") - 1
    bins[np.isnan(v) | (v <= breaks[0]) | (v > breaks[-1])] = -1
    if include_lowest:
        bins[v == breaks[0]] = 0
    return bins


def _break_sets():
    rng = np.random.default_rng(SEED)
    sets = {
        "tenths": [k / 10 for k in range(1, 11)],
        "arange_tenths": np.arange(1, 11) * 0.1,
        "from_zero": [k / 10 for k in range(11)],
        "whole": np.arange(3, 30),
        "one_bin": [0.1, 0.7],
        "negative": np.linspace(-1, -0.1, 13),
        "across_zero": np.linspace(-0.7, 1.1, 19),
        "many": 0.1 + np.arange(5001) / 7,
        "uneven": [0.1, 0.2, 0.35, 0.7, 5],
        "nearly_even": [0, 1, 2.2, 2.9, 4.1, 5],
        "far_outer": [-1e9, 0.1, 1e9],
        "infinite": [-np.inf, 0, 0.3, np.inf],
        # steps equal as float32 (0 or infinity), but not equal
        "tiny_uneven": [0, 1e-60, 5e-60, 6e-60],
        "huge_uneven": [0, 1e39, 5e39, 6e39],
        "huge_range": [-1.7e308, -0.6e308, 0.5e308, 1.6e308],
    }
    for i in range(12):
        n = int(rng.integers(1, 200))
        first, step = rng.normal(scale=3), rng.choice([0.01, 0.05, 0.1, 0.3, 1 / 3, rng.random()])
        sets[f"steps{i}"] = first + step * np.arange(n + 1)
        sets[f"linspace{i}"] = np.linspace(first, first + 10 * rng.random(), n + 1)
        sets[f"rounded{i}"] = np.round(np.round(first, 1) + np.arange(n + 1) * 0.1, 1)
        sets[f"random{i}"] = np.sort(rng.normal(size=n + 1))
    return {k: np.asarray(v, dtype=float) for k, v in sets.items()}


def _values(breaks):
    """The breaks, the doubles just above and just below them, others inside and outside, NaN."""
    rng = np.random.default_rng(SEED + len(breaks))
    b = breaks[np.isfinite(breaks)]
    u = rng.random(500)
    inside = b[0] * (1 - u) + b[-1] * u
    far = max(abs(b[0]), abs(b[-1]), 1)
    v = np.concatenate([b, np.nextafter(b, np.inf), np.nextafter(b, -np.inf), inside,
                        [np.nan, np.inf, -np.inf, -far - 1, far + 1, 0.0, -0.0, 5e-324, -5e-324]])
    return rng.permutation(v)


BREAKS = _break_sets()


@pytest.fixture(autouse=True)
def _quiet():
    with pm.gwith_config(progress=False):
        yield


@pytest.fixture(params=[False, True], ids=["one_process", "multitasking"])
def tasks(request):
    with pm.gwith_config(multitasking=request.param):
        yield


def _scope(n):
    return pm.gintervals("chr1", 0, n * BINSIZE)


EXPR = "v[np.int64(START) // 20]"     # the values, in order, over _scope


@pytest.mark.parametrize("include_lowest", [False, True])
@pytest.mark.parametrize("name", BREAKS)
def test_bin_values(name, include_lowest):
    b, v = BREAKS[name], _values(BREAKS[name])
    with np.errstate(all="raise", under="ignore"):
        got = _bin_values(v, b, include_lowest)
    np.testing.assert_array_equal(got, _expected(v, b, include_lowest))


@pytest.mark.parametrize("include_lowest", [False, True])
@pytest.mark.parametrize("name", BREAKS)
def test_bin_index_torch(name, include_lowest):
    torch = pytest.importorskip("torch")
    from pymisha._gpu_funcs import bin_index

    b, v = BREAKS[name], _values(BREAKS[name])
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        got = bin_index(torch, torch.as_tensor(v, device=dev), b, include_lowest).cpu().numpy()
        np.testing.assert_array_equal(got, _expected(v, b, include_lowest))


def test_bin_values_many_bins():
    # steps equal as float32, but whose differences add up
    n = (1 << 22) + 2
    b = np.cumsum(np.r_[0.0, 1.0, np.full(n, 1 + 5.9e-8)]) * 0.1
    i = np.random.default_rng(SEED).integers(1, n, 1000)
    v = np.concatenate([b[i], np.nextafter(b[i], np.inf), np.nextafter(b[i], -np.inf), b[-3:]])
    np.testing.assert_array_equal(_bin_values(v, b, False), _expected(v, b, False))


@pytest.mark.parametrize("include_lowest", [False, True])
@pytest.mark.parametrize("name", BREAKS)
def test_scan_functions(name, include_lowest):
    b, v = BREAKS[name], _values(BREAKS[name])
    n = len(b) - 1
    scope = _scope(len(v))
    bins = _expected(v, b, include_lowest)
    kw = {"intervals": scope, "iterator": BINSIZE, "include_lowest": include_lowest}
    with pm.gwith_config(multitasking=False):
        np.testing.assert_array_equal(pm.gextract(EXPR, scope, iterator=BINSIZE).iloc[:, 3], v)

        counts = np.bincount(bins[bins >= 0], minlength=n)
        np.testing.assert_array_equal(np.asarray(pm.gdist(EXPR, b, **kw)).ravel(), counts)

        table = np.arange(n) + 1.0
        got = pm.glookup(table, EXPR, b, force_binning=False, **kw)["value"].to_numpy()
        np.testing.assert_array_equal(got, np.where(bins < 0, np.nan, bins + 1))
        got = pm.glookup(table, EXPR, b, force_binning=True, **kw)["value"].to_numpy()
        forced = np.where(bins >= 0, bins, np.where(v <= b[0], 0, n - 1)) + 1.0
        np.testing.assert_array_equal(got, np.where(np.isnan(v), np.nan, forced))

        rows = pm.gpartition(EXPR, b, **kw)
        got = np.full(len(v), -1)
        for s, e, k in zip(rows["start"], rows["end"], rows["bin"], strict=True):
            got[s // BINSIZE:e // BINSIZE] = k - 1
        np.testing.assert_array_equal(got, bins)

        got = pm.gbins_summary(EXPR, b, expr="START", **kw)
        np.testing.assert_array_equal(np.asarray(got)[:, 0], counts)

        got = np.asarray(pm.gbins_quantiles(EXPR, b, expr="START", percentiles=[0, 1], **kw)).reshape(n, 2)
        for k in np.flatnonzero(counts):
            where = np.flatnonzero(bins == k) * BINSIZE
            np.testing.assert_array_equal(got[k], [where.min(), where.max()])


def _rounded():
    v = np.round(pm.gextract("dense_track", pm.gintervals_all(), iterator=50, colnames="x")["x"].to_numpy(), 1)
    return v, BREAKS["tenths"]


@pytest.mark.usefixtures("tasks")
def test_rounded_track():
    v, b = _rounded()
    counts = np.histogram(-v[~np.isnan(v)], bins=-b[::-1])[0][::-1]        # (b0, b1], as [-b1, -b0)
    counts[0] -= (v == b[0]).sum()                                          # histogram closes the last bin
    bins = _expected(v, b, False)
    np.testing.assert_array_equal(counts, np.bincount(bins[bins >= 0], minlength=9))
    assert np.isin(v, b).any()
    expr = "np.round(dense_track, 1)"
    pm.gvtrack_create("bin_edges_v", "dense_track", func="avg")
    try:
        for e in (expr, "np.round(bin_edges_v, 1)"):
            np.testing.assert_array_equal(np.asarray(pm.gdist(e, b, iterator=50)).ravel(), counts)
            got = np.asarray(pm.gbins_summary(e, b, expr="dense_track", iterator=50))
            np.testing.assert_array_equal(got[:, 0], counts)
    finally:
        pm.gvtrack_rm("bin_edges_v")


@pytest.mark.usefixtures("tasks")
def test_gtrack_lookup():
    v, b = _rounded()
    bins = _expected(v, b, False)
    pm.gtrack_lookup("bin_edges_lookup", "", np.arange(9) + 1.0, "np.round(dense_track, 1)", b,
                     iterator=50, force_binning=False)
    try:
        got = pm.gextract("bin_edges_lookup", pm.gintervals_all(), iterator=50, colnames="x")["x"].to_numpy()
    finally:
        pm.gtrack_rm("bin_edges_lookup", force=True)
    np.testing.assert_array_equal(got, np.where(bins < 0, np.nan, bins + 1.0))
