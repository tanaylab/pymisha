"""An object counts under a band if the part of it inside the query rectangle meets the band.

The query of a virtual track is the iterator rectangle, cut to the band, then shifted: it may reach
past the band, and an object may then meet the band only outside the query.
"""

import _pymisha
import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _quadtree
from pymisha.extract import _gextract_2d_vtrack_objects_python

FUNCS = ["exists", "size", "first", "last", "sample"]
SIZE = 500000


@pytest.fixture(autouse=True)
def _clean():
    yield
    pm.gvtrack_clear()
    for name in ("test.band_objects", "test.band_points"):
        if pm.gtrack_exists(name):
            pm.gtrack_rm(name, force=True)


def _vtracks(track, shifts):
    for f in FUNCS:
        pm.gvtrack_create(f"v_{f}", track, f)
        pm.gvtrack_iterator_2d(f"v_{f}", *shifts)
    return [f"v_{f}" for f in FUNCS]


def _rects(n):
    """Rectangles in the cells of a grid, so that they do not overlap; some are cut by the quads."""
    rng = np.random.default_rng(60427)
    cell = rng.choice(50 * 50, n, replace=False)
    x = (cell % 50) * 200 + rng.integers(0, 20, n)
    y = (cell // 50) * 200 + rng.integers(0, 20, n)
    return pd.DataFrame({"chrom1": "chr1", "start1": x, "end1": x + rng.integers(1, 180, n),
                         "chrom2": "chr1", "start2": y, "end2": y + rng.integers(1, 180, n)})


def _met(objs, x1, x2, y1, y2, band):
    """The rows of objs with a cell in both the query and the band, cell diagonals enumerated."""
    out = np.zeros(len(objs), dtype=bool)
    for i, o in enumerate(objs.itertuples(index=False)):
        xs = np.arange(max(o.start1, x1), min(o.end1, x2))
        ys = np.arange(max(o.start2, y1), min(o.end2, y2))
        if len(xs) and len(ys):
            d = xs[:, None] - ys[None, :]
            out[i] = ((d >= band[0]) & (d < band[1])).any()
    return out


def test_object_outside_the_band_within_the_query():
    pm.gtrack_2d_create("test.band_objects", "", pm.gintervals_2d("chr1", 0, 50, "chr1", 0, 100), [7])
    vt = _vtracks("test.band_objects", (-70, 90, 0, 0))
    pm.gvtrack_create("v_area", "test.band_objects", "area")
    pm.gvtrack_iterator_2d("v_area", -70, 90, 0, 0)
    q = pm.gintervals_2d("chr1", 70, 110, "chr1", 80, 100)
    row = pm.gextract([*vt, "v_area"], q, iterator=q, band=(-10, 10)).iloc[0]
    assert row["v_area"] == 0
    assert row["v_exists"] == 0
    assert row["v_size"] == 0
    assert row[["v_first", "v_last", "v_sample"]].isna().all()
    row = pm.gextract([*vt, "v_area"], q, iterator=q, band=(-50, 10)).iloc[0]
    assert (row["v_size"], row["v_exists"], row["v_first"]) == (1, 1, 7)
    # the track's own rows: the scope interval meets the object outside the band only
    scope = pm.gintervals_2d("chr1", 0, 50, "chr1", 80, 100)
    res = pm.gextract("test.band_objects", scope, iterator="test.band_objects", band=(-10, 10))
    assert res is None or len(res) == 0


@pytest.mark.parametrize("kind", ["rects", "points"])
@pytest.mark.parametrize(("band", "shifts"), [((-40, 25), (-90, -60, 40, 90)), ((30, 700), (-60, 0, 0, 0))])
def test_band_objects_brute_force(kind, band, shifts, monkeypatch):
    objs = _rects(1500)
    if kind == "points":
        objs["end1"] = objs["start1"] + 1
        objs["end2"] = objs["start2"] + 1
    vals = np.arange(1, len(objs) + 1, dtype=float)
    track = "test.band_objects"
    pm.gtrack_2d_create(track, "", objs, vals)
    rng = np.random.default_rng(60427)
    vt = _vtracks(track, shifts)
    n = 90
    x = np.arange(n) * 100 + 500
    cells = pd.DataFrame({"chrom1": "chr1", "start1": x, "end1": x + rng.integers(20, 100, n), "chrom2": "chr1"})
    cells["start2"] = x - rng.integers(0, 100, n)
    cells["end2"] = cells["start2"] + rng.integers(100, 300, n)
    res = pm.gextract(vt, cells, iterator=cells, band=band)
    assert len(res) > 50
    differs = 0
    for r in res.itertuples(index=False):
        x1, x2 = max(r.start1 + shifts[0], 0), min(r.end1 + shifts[1], SIZE)
        y1, y2 = max(r.start2 + shifts[2], 0), min(r.end2 + shifts[3], SIZE)
        met = _met(objs, x1, x2, y1, y2, band)
        whole = ((objs.start1 < x2) & (objs.end1 > x1) & (objs.start2 < y2) & (objs.end2 > y1)
                 & (objs.end1 - objs.start2 > band[0]) & (objs.start1 - objs.end2 + 1 < band[1]))
        differs += int(met.sum() != whole.sum())
        assert r.v_size == met.sum()
        assert r.v_exists == met.any()
        for v in (r.v_first, r.v_last, r.v_sample):
            assert (v in vals[met]) if met.any() else np.isnan(v)
    if kind == "rects":
        assert differs > 1      # the cells do test the rule

    # the paths that take the query itself: one row per query, the C++ reader and its Python mirrors
    queries = res[["chrom1", "start1", "end1", "chrom2", "start2", "end2"]].copy()
    queries["start1"] = np.maximum(queries["start1"] + shifts[0], 0)
    queries["end1"] += shifts[1]
    queries["start2"] = np.maximum(queries["start2"] + shifts[2], 0)
    queries["end2"] = np.maximum(queries["end2"] + shifts[3], queries["start2"] + 1)
    expected = [_met(objs, q.start1, q.end1, q.start2, q.end2, band).sum() for q in queries.itertuples()]
    cid = pm.gintervals_all()["chrom"].astype(str).tolist().index("chr1")
    native = _pymisha.pm_extract_2d_objects(track, {
        "chrom1": np.full(len(queries), cid, dtype=np.int32), "chrom2": np.full(len(queries), cid, dtype=np.int32),
        **{c: queries[c].to_numpy(np.int64) for c in ("start1", "end1", "start2", "end2")}}, band, "size", 0)
    assert native["value"].tolist() == expected
    for cpp in (True, False):
        monkeypatch.setattr(_quadtree, "_HAS_CPP_QUADTREE", cpp)
        mirror = _gextract_2d_vtrack_objects_python(track, "v", queries, band, "size")
        assert mirror["v"].tolist() == expected
