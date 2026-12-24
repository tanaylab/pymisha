"""The quantile of a 2D track: gextract of the track's objects in each rectangle, then the quantile.

After R misha's test-2d-vtrack-quantile.R.
"""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import extract

SIZES = {"chr1": 500000, "chr2": 300000}
PROBS = [0, 0.33, 0.5, 0.9, 1]
COORDS = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]


@pytest.fixture(scope="module")
def tracks():
    rng = np.random.default_rng(60427)
    # rectangles in the cells of a 10 kb grid, some cut by the edges of the quad tree; values with
    # ties, every tenth one NaN
    cell = rng.choice(30 * 30, 700, replace=False)
    x, y = (cell % 30) * 10000 + rng.integers(0, 900, 700), (cell // 30) * 10000 + rng.integers(0, 900, 700)
    vals = rng.choice(np.round(rng.normal(size=200), 3), 700)
    vals[9::10] = np.nan
    rects = pd.DataFrame({"chrom1": "chr1", "start1": x, "end1": x + rng.integers(1, 9000, 700),
                          "chrom2": "chr1", "start2": y, "end2": y + rng.integers(1, 9000, 700), "v": vals})
    x = rng.choice(SIZES["chr1"], 3000, replace=False)
    y = np.clip(x + np.round(rng.normal(0, 30000, 3000)).astype(int), 0, SIZES["chr1"] - 1)
    points = pd.DataFrame({"chrom1": "chr1", "start1": x, "end1": x + 1, "chrom2": "chr1",
                           "start2": y, "end2": y + 1, "v": np.round(rng.normal(size=3000), 2)})
    made = {"rects": rects, "points": points}
    for name, df in made.items():
        pm.gtrack_2d_create(f"test.q2d_{name}", "", df[COORDS], df["v"])
    yield made
    for name in made:
        pm.gtrack_rm(f"test.q2d_{name}", force=True)


@pytest.fixture(autouse=True)
def _clean():
    yield
    pm.gvtrack_clear()


def _vtracks(track, shift=(0, 0, 0, 0)):
    for i, p in enumerate(PROBS):
        pm.gvtrack_create(f"q{i}", track, "quantile", p)
        pm.gvtrack_iterator_2d(f"q{i}", *shift)
    return [f"q{i}" for i in range(len(PROBS))]


def _values(objs, q, band):
    """The values of the objects with a cell in the query (x1, x2, y1, y2) and the band."""
    x1, x2 = np.maximum(objs.start1, q[0]), np.minimum(objs.end1, q[1])
    y1, y2 = np.maximum(objs.start2, q[2]), np.minimum(objs.end2, q[3])
    met = (x1 < x2) & (y1 < y2)
    if band is not None:    # the diagonals x - y of the cells of a rectangle are all of these
        met &= (x2 - 1 - y1 >= band[0]) & (x1 - (y2 - 1) < band[1])
    return objs["v"][met & objs["v"].notna()].to_numpy(np.float32)


@pytest.mark.parametrize("kind", ["rects", "points"])
@pytest.mark.parametrize("shift", [(0, 0, 0, 0), (-15000, 20000, 700, -300), (100000, 100000, -80000, -80000)])
def test_quantile_of_the_objects(tracks, kind, shift):
    vt = _vtracks(f"test.q2d_{kind}", shift)
    rng = np.random.default_rng(60427)
    size = SIZES["chr1"]
    nonempty = 0
    for band in (None, (-20000, 5000), (3000, 400000)):
        for _ in range(25):
            w = np.exp(rng.uniform(np.log(5000), np.log(size), 2)).astype(int)
            s = (rng.random(2) * (size - w + 1)).astype(int).tolist()
            q = pm.gintervals_2d("chr1", s[0], s[0] + int(w[0]), "chr1", s[1], s[1] + int(w[1]))
            res = pm.gextract(vt, q, iterator=q, band=band)
            if res is None:
                continue    # outside the band
            r = res.iloc[0]     # cut to the band
            vals = _values(tracks[kind], (max(r.start1 + shift[0], 0), min(r.end1 + shift[1], size),
                                          max(r.start2 + shift[2], 0), min(r.end2 + shift[3], size)), band)
            got = r[vt].to_numpy(float)
            if len(vals):
                nonempty += 1
                want = np.quantile(vals.astype(float), PROBS)
                # single precision, as the track's values
                np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
            else:
                assert np.isnan(got).all()
    assert nonempty > 5


def test_each_rectangle_once_and_nan_skipped():
    q = pm.gintervals_2d("chr1", [0, 20000, 30000, 40000, 50000], [10000, 20010, 30010, 40010, 50010], "chr1", 0, 10000)
    pm.gtrack_2d_create("test.q2d_w", "", q, [100, 1, 2, np.nan, 4])
    try:
        pm.gvtrack_create("med", "test.q2d_w", "quantile", [0.5])

        def med(s, e, chrom2="chr1"):
            iv = pm.gintervals_2d("chr1", s, e, chrom2, 0, 100000)
            return pm.gextract("med", iv, iterator=iv)["med"].iloc[0]

        assert med(0, 100000) == 3          # of 1, 2, 4, 100
        assert med(9999, 31000) == 2        # of 1, 2 and the last base of 100
        assert np.isnan(med(40000, 45000))  # NaN only
        assert np.isnan(med(60000, 70000))  # nothing
        assert np.isnan(med(0, 100000, "chr2"))     # no data for the chromosome pair
    finally:
        pm.gtrack_rm("test.q2d_w", force=True)


def test_infinite_values():
    q = pm.gintervals_2d("chr1", [0, 100, 200, 300], [10, 110, 210, 310], "chr1", 0, 10)
    pm.gtrack_2d_create("test.q2d_inf", "", q, [-np.inf, 1, np.inf, np.inf])
    try:
        vt = _vtracks("test.q2d_inf")
        iv = pm.gintervals_2d("chr1", 0, 1000, "chr1", 0, 1000)
        got = pm.gextract(vt, iv, iterator=iv)[vt].iloc[0].tolist()
        assert got == [-np.inf, -np.inf, np.inf, np.inf, np.inf]    # an interpolation that touches an infinity
    finally:
        pm.gtrack_rm("test.q2d_inf", force=True)


def test_with_other_functions_grids_processes_and_the_matrix(tracks, monkeypatch):
    vt = _vtracks("test.q2d_points")
    for f in ("min", "max", "size", "avg"):
        pm.gvtrack_create(f"v_{f}", "test.q2d_points", f)
    scope = pm.gintervals_2d("chr1", 0, 500000, "chr1", 0, 500000)
    exprs = [*vt, "v_min", "v_max", "v_size", "v_avg", "q3 - q1"]
    res = pm.gextract(exprs, scope, iterator=(20000, 20000))
    np.testing.assert_array_equal(res["q0"], res["v_min"])
    np.testing.assert_array_equal(res["q4"], res["v_max"])
    np.testing.assert_array_equal(res["q2"].isna(), res["v_size"] == 0)
    np.testing.assert_allclose(res["q3 - q1"], res["q3"] - res["q1"])
    m = pm.gextract_matrix("q2", scope, iterator=(20000, 20000))
    np.testing.assert_array_equal(np.sort(m[~np.isnan(m)]), np.sort(res["q2"].dropna()))

    # a Python expression with a caller's variable: the path that reduces the cells in Python
    offset = 1.0  # noqa: F841 - read by the expression
    two = pm.gextract("q2 + offset", scope, iterator=(20000, 20000))
    np.testing.assert_allclose(two["q2 + offset"], res["q2"] + 1, rtol=1e-12)

    # chromosome pairs in several processes
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 0)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 4)
    pairs = pm.gintervals_2d(["chr1", "chr1", "chr2"], 0, 300000, ["chr1", "chr2", "chr2"], 0, 300000)
    many = pm.gextract(vt, pairs, iterator=(20000, 20000))
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    pd.testing.assert_frame_equal(many, pm.gextract(vt, pairs, iterator=(20000, 20000)))
    assert many["q2"].notna().any()


def test_estimated_beyond_max_data_size(tracks, monkeypatch):
    vt = _vtracks("test.q2d_points")
    scope = pm.gintervals_2d("chr1", 0, 500000, "chr1", 0, 500000)
    vals = np.sort(tracks["points"]["v"].to_numpy(np.float32))
    exact = pm.gextract(vt, scope, iterator=scope)[vt].iloc[0]
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 1000)

    def estimate(seed):
        np.random.seed(seed)
        return pm.gextract(vt, scope, iterator=scope)[vt].iloc[0]

    a = estimate(60427)
    assert estimate(60427).equals(a)
    # the 100,000 lowest and highest values are kept, so each of these 3,000 is exact
    np.testing.assert_allclose(a, exact, rtol=1e-6)
    np.testing.assert_allclose(exact, np.quantile(vals.astype(float), PROBS), rtol=1e-6)


def test_estimated_from_a_sample(monkeypatch):
    """More values than the 100,000 lowest and highest: a percentile between them is drawn."""
    n = 250000
    rng = np.random.default_rng(60427)
    cell = np.sort(rng.choice(1000 * 1000, n, replace=False))
    x, y = cell % 1000, cell // 1000
    vals = rng.normal(size=n)
    pm.gtrack_2d_create("test.q2d_many", "", pd.DataFrame({"chrom1": "chr1", "start1": x, "end1": x + 1,
                                                           "chrom2": "chr1", "start2": y, "end2": y + 1}), vals)
    try:
        pm.gvtrack_create("med", "test.q2d_many", "quantile", 0.5)
        pm.gvtrack_create("low", "test.q2d_many", "quantile", 0.1)
        iv = pm.gintervals_2d("chr1", 0, 1000, "chr1", 0, 1000)
        monkeypatch.setitem(pm.CONFIG, "max_data_size", 1000)

        def estimate(seed):
            np.random.seed(seed)
            return pm.gextract(["med", "low"], iv, iterator=iv)[["med", "low"]].iloc[0]

        a = estimate(60427)
        assert estimate(60427).equals(a)
        assert estimate(60428)["med"] != a["med"]
        # within 5 standard errors (in ranks) of a sample of 1000
        assert abs(np.mean(vals <= a["med"]) - 0.5) < 5 * np.sqrt(0.25 / 1000)
        assert a["low"] == pytest.approx(np.quantile(vals.astype(np.float32).astype(float), 0.1), rel=1e-6)
    finally:
        pm.gtrack_rm("test.q2d_many", force=True)


def test_parameter_and_computed_tracks(tracks, monkeypatch):
    def create(*args):
        pm.gvtrack_create("med", "test.q2d_points", "quantile", *args)

    with pytest.raises(ValueError, match="requires an additional parameter"):
        create()
    with pytest.raises(ValueError, match="is out of range"):
        create(1.5)
    with pytest.raises(ValueError, match="invalid parameters"):
        create([0.1, 0.5])
    from pymisha import tracks as pm_tracks

    info = pm_tracks._track_core_info
    monkeypatch.setattr(pm_tracks, "_track_core_info",
                        lambda *a, **kw: {**info(*a, **kw), "type": "computed"})
    with pytest.raises(ValueError, match="quantile is not supported by computed tracks"):
        create(0.5)


def test_the_reducer_of_the_python_path(tracks):
    iv = pm.gintervals_2d("chr1", 0, 100000, "chr1", 0, 200000)
    pm.gvtrack_create("med", "test.q2d_rects", "quantile", 0.9)
    want = pm.gextract("med", iv, iterator=iv)["med"].tolist()
    assert extract._gextract_2d_vtrack_objects("test.q2d_rects", "v", iv, None, "quantile", 0.9)["v"].tolist() == want
