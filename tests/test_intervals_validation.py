"""Interval arguments refused as R misha refuses them."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

ERRORS = (ValueError, pm.error)


@pytest.fixture(autouse=True)
def _ensure_db(_init_db):
    pass


def _iv(start, end):
    return pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [10, start], "end": [20, end]})


GOOD = pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [200]})
BAD = {
    "zero-length": (50, 50, "start coordinate must be lesser than end coordinate"),
    "inverted": (50, 40, "start coordinate must be lesser than end coordinate"),
    "negative": (-5, 10, "start coordinate must be greater or equal than zero"),
    "past the end": (0, 10**9, "end coordinate exceeds chromosome boundaries"),
}


@pytest.mark.parametrize("case", BAD)
@pytest.mark.parametrize("func", [
    pm.gintervals_neighbors,
    pm.gintervals_annotate,
    pm.gintervals_neighbors_upstream,
    pm.gintervals_neighbors_downstream,
    pm.gintervals_neighbors_directional,
])
def test_neighbors_refuse_a_bad_interval_of_either_set(func, case):
    start, end, msg = BAD[case]
    for args in ((_iv(start, end), GOOD), (GOOD, _iv(start, end))):
        with pytest.raises(ERRORS, match=msg):
            func(*args)


def test_neighbors_refuse_a_missing_coordinate():
    for args in ((_iv(np.nan, 30), GOOD), (GOOD, _iv(np.nan, 30))):
        with pytest.raises(ValueError, match="Invalid format of interval at index 2"):
            pm.gintervals_neighbors(*args)


@pytest.mark.parametrize("maxdist", [1e9, 1000])   # the two 2D searches
@pytest.mark.parametrize("change", [{"end1": 10}, {"end2": 5}, {"start1": -1}, {"end2": 10**9}])
def test_2d_neighbors_refuse_a_bad_interval_of_either_set(change, maxdist):
    good = pm.gintervals_2d("chr1", 10, 20, "chr1", 10, 20)
    bad = good.assign(**change)
    for args in ((bad, good), (good, bad)):
        with pytest.raises(ERRORS, match="coordinate"):
            pm.gintervals_neighbors(*args, maxdist1=maxdist, maxdist2=maxdist)


@pytest.mark.parametrize("call", [
    lambda t: pm.gintervals_neighbors(t, GOOD),
    lambda t: pm.gintervals_neighbors(GOOD, t),
    lambda t: pm.gintervals_annotate(t, GOOD),
    lambda t: pm.gintervals_intersect(GOOD, t),
    lambda t: pm.gintervals_union(t, GOOD),
    lambda t: pm.gintervals_diff(GOOD, t),
    lambda t: pm.gintervals_load(t),
    lambda t: pm.gintervals_load(t, chrom="chr1"),
    lambda t: pm.gintervals_chrom_sizes(t),
    lambda t: pm.gextract("sparse_track", t),
    lambda t: pm.gsummary("sparse_track", t),
    lambda t: pm.gscreen("sparse_track > 0", t),
    lambda t: pm.giterator_intervals("sparse_track", t),
])
def test_a_dense_track_is_not_an_interval_set(call):
    with pytest.raises(ValueError, match="Track dense_track is of type dense which cannot be used as a "
                                         "substitute for an intervals set"):
        call("dense_track")
    call("sparse_track")


def test_a_dense_track_is_still_an_iterator():
    assert len(pm.gextract("sparse_track", GOOD, iterator="dense_track")) == 2


def test_interval_summaries_need_intervals():
    """R: the usage error, not a result of nothing."""
    with pytest.raises(ValueError, match=r"Usage: gintervals_summary\("):
        pm.gintervals_summary("dense_track", None)
    with pytest.raises(ValueError, match=r"Usage: gintervals_quantiles\("):
        pm.gintervals_quantiles("dense_track", 0.5)


# --- distance with a margin, domains of gcis_decay ----------------------------------------------

@pytest.fixture
def vtrack():
    yield "marg"
    if "marg" in pm.gvtrack_ls():
        pm.gvtrack_rm("marg")


@pytest.mark.parametrize("ends", [[250, 300], [200, 300], [500, 300]], ids=["overlap", "touch", "nested"])
def test_distance_with_a_margin_refuses_overlapping_sources(vtrack, ends):
    """R refuses touching intervals too; its message gives half the margin."""
    src = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [100, 200], "end": ends})
    msg = r"Virtual track marg: intervals are overlapping and hence incompatible with distance function " \
          r"having non-zero \(5\) margin"
    with pytest.raises(ValueError, match=msg):
        pm.gvtrack_create(vtrack, src.iloc[::-1], "distance", 10)
    with pytest.raises(ValueError, match=msg):
        pm.gvtrack_create(vtrack, src, "distance", [10])
    name = "marg_src"
    pm.gintervals_rm(name, force=True)
    pm.gintervals_save(src, name)
    try:
        with pytest.raises(ValueError, match=msg):
            pm.gvtrack_create(vtrack, name, "distance", 10)
        for params in (None, 0):
            pm.gvtrack_create(vtrack, src, "distance", params)
            assert len(pm.gextract(vtrack, pm.gintervals("chr1", 0, 400), iterator=100)) == 4
        # the set of a vtrack is read when the vtrack is evaluated
        pm.gintervals_update(name, src.assign(end=[150, 300]), chrom="chr1")
        pm.gvtrack_create(vtrack, name, "distance", 10)
        assert len(pm.gextract(vtrack, pm.gintervals("chr1", 0, 400), iterator=100)) == 4
        pm.gintervals_update(name, src, chrom="chr1")
        with pytest.raises(ValueError, match=msg):
            pm.gextract(vtrack, pm.gintervals("chr1", 0, 400), iterator=100)
    finally:
        pm.gintervals_rm(name, force=True)


def test_gcis_decay_refuses_overlapping_domains():
    src = pm.gintervals("chr1")
    domain = pm.gintervals("chr1", [200000, 0], [400000, 200001])
    with pytest.raises(ValueError, match=r"Domain intervals: Intervals \(chr1, 0, 200001\) and "
                                         r"\(chr1, 200000, 400000\) overlap"):
        pm.gcis_decay("rects_track", [0, 1000, 10000], src, domain)
    touching = pm.gintervals("chr1", [200000, 0], [400000, 200000])
    assert pm.gcis_decay("rects_track", [0, 1000, 10000], src, touching).shape == (2, 2)


def test_2d_neighbors_do_not_rename_in_place(monkeypatch):
    """rename(inplace=) is deprecated since pandas 3.1."""
    rename = pd.DataFrame.rename

    def no_inplace(self, *args, **kwargs):
        assert "inplace" not in kwargs
        return rename(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "rename", no_inplace)
    iv = pm.gintervals_2d("chr1", [10, 100], [20, 200], "chr1", 10, 20)
    res = pm.gintervals_neighbors(iv, iv.iloc[:1])
    assert res.columns.tolist() == [*iv.columns, *(f"{c}1" for c in iv.columns), "dist1", "dist2"]
    assert res["dist1"].tolist() == [0, 80]
