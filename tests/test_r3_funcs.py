"""Regressions from the third review of the query functions: the C++ path, the Python path
(vars= or a Python-evaluated virtual track) and the torch path (device="cpu") agree with each
other and with R misha."""
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _pymisha, summary

ALL = pm.gintervals_all
BREAKS = [0, 0.1, 0.2, 0.3, 0.5, 1]
EMPTY = pd.DataFrame({"chrom": pd.Series([], dtype=str), "start": pd.Series([], dtype=np.int64),
                      "end": pd.Series([], dtype=np.int64)})


def _has_torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


needs_torch = pytest.mark.skipif(not _has_torch(), reason="torch is not installed")


@contextmanager
def _config(**kw):
    saved = {k: pm.CONFIG[k] for k in kw if k in pm.CONFIG}
    pm.CONFIG.update(kw)
    try:
        yield
    finally:
        for k in kw:
            if k in saved:
                pm.CONFIG[k] = saved[k]
            else:
                pm.CONFIG.pop(k, None)


@contextmanager
def _vtracks(*specs):
    """(name, src, func[, sshift, eshift]) virtual tracks, removed afterwards."""
    try:
        for name, src, func, *shift in specs:
            pm.gvtrack_create(name, src, func)
            if shift:
                pm.gvtrack_iterator(name, sshift=shift[0], eshift=shift[1])
        yield
    finally:
        for name, *_ in specs:
            if name in pm.gvtrack_ls():
                pm.gvtrack_rm(name)


@contextmanager
def _tracks(*names):
    try:
        yield
    finally:
        for n in names:
            if pm.gtrack_exists(n):
                pm.gtrack_rm(n, force=True)
        _pymisha.pm_dbreload()


# ---------------------------------------------------------------- an empty iterator on the Python path

def test_python_path_no_iterator_interval_in_scope():
    iv = pm.gintervals("chr1", 60, 90)
    assert pm.gextract("sparse_track", iv, iterator="sparse_track", progress=False) is None
    assert pm.gextract("sparse_track + zz", iv, iterator="sparse_track", vars={"zz": 0}, progress=False) is None
    assert pm.gscreen("sparse_track + zz > 0", iv, iterator="sparse_track", vars={"zz": 0}, progress=False) is None
    with _vtracks(("r3_vgp", "dense_track", "global.percentile")):
        e = "sparse_track + 0 * (r3_vgp > -1)"
        assert pm.gpartition(e, BREAKS, iv, iterator="sparse_track") is None
        ref = pm.gcor("sparse_track", "dense_track", intervals=iv, iterator="sparse_track", details=True)
        got = pm.gcor(e, "dense_track", intervals=iv, iterator="sparse_track", details=True)
        assert got["n"].iloc[0] == ref["n"].iloc[0] == 0
        assert np.isnan(got["cor"].iloc[0]) and np.isnan(ref["cor"].iloc[0])


# ---------------------------------------------------------------- max_data_size limits results only

def test_python_path_max_data_size_limits_results_not_intermediates(monkeypatch):
    # fewer of the lowest and highest values, among which a quantile is exact, than the scope has
    monkeypatch.setattr(summary, "_QUANTILE_EDGE_DATA_SIZE", 100)
    with _config(max_data_size=None):
        s_ref = pm.gsummary("dense_track", ALL(), iterator=50)
        q_ref = pm.gquantiles("dense_track", [0.1, 0.5, 0.9], ALL(), iterator=50)
        d_ref = pm.gdist("dense_track", BREAKS, intervals=ALL(), iterator=50)
        sc_ref = pm.gscreen("dense_track > 0.6", ALL(), iterator=50)
    with _config(max_data_size=6000):
        z = {"zz": 0}
        s = pm.gsummary("dense_track + zz", ALL(), iterator=50, vars=z)
        np.testing.assert_allclose(s.to_numpy(), s_ref.to_numpy(), rtol=1e-12)
        # more values than the limit: the quantiles are estimated from a sample
        with pytest.warns(RuntimeWarning, match="approximate"):
            q = pm.gquantiles("dense_track + zz", [0.1, 0.5, 0.9], ALL(), iterator=50, vars=z)
        q = np.asarray(q, dtype=float)
        assert q.shape == np.asarray(q_ref).shape and np.isfinite(q).all() and (np.diff(q) >= 0).all()
        d = pm.gdist("dense_track + zz", BREAKS, intervals=ALL(), iterator=50, vars=z)
        np.testing.assert_array_equal(d, d_ref)
        sc = pm.gscreen("dense_track + zz > 0.6", ALL(), iterator=50, vars=z, progress=False)
        pd.testing.assert_frame_equal(sc.reset_index(drop=True), sc_ref.reset_index(drop=True), check_dtype=False)
    # the results are still limited
    with _config(max_data_size=1000):
        with pytest.raises(Exception, match=r"Result size \(at least 1001"):
            pm.gscreen("dense_track > 0.2", ALL(), iterator=50)
        with pytest.raises(Exception, match=r"Result size \(at least 1001"):
            pm.gscreen("dense_track + zz > 0.2", ALL(), iterator=50, vars={"zz": 0}, progress=False)
        with pytest.raises(Exception, match=r"Result size \(at least 1001"):
            pm.gextract("dense_track + zz", ALL(), iterator=50, vars={"zz": 0}, progress=False)
    with _config(max_data_size=3):
        with pytest.raises(Exception, match="Distribution result size"):
            pm.gdist("dense_track", BREAKS, intervals=ALL(), iterator=50)
        with pytest.raises(Exception, match="Distribution result size"):
            pm.gdist("dense_track + zz", BREAKS, intervals=ALL(), iterator=50, vars={"zz": 0})


def test_vtrack_gcor_and_gpartition_max_data_size():
    with _vtracks(("r3_vd", "dense_track", "avg", -100, 100)):
        with _config(max_data_size=5000):
            # R: gcor("vd", "dense_track", intervals=gintervals.all(), iterator=50) with
            # gmax.data.size 5000
            cor = pm.gcor("r3_vd", "dense_track", intervals=ALL(), iterator=50)
            np.testing.assert_allclose(cor, [0.686490366926626], rtol=1e-9)
            # R: 23 rows
            p = pm.gpartition("r3_vd", [0, 0.5, 1], ALL(), iterator=50)
            assert len(p) == 23
        with _config(max_data_size=2000):
            # R: 2172 rows, over the limit
            with pytest.raises(Exception, match=r"Result size \(at least 2001"):
                pm.gpartition("r3_vd", BREAKS, ALL(), iterator=50)
            with pytest.raises(Exception, match=r"Result size \(at least 2001"):
                pm.gcor("r3_vd", "dense_track", intervals=ALL(), iterator=50, method="spearman.exact")


@pytest.mark.parametrize("path", ["a", "b", pytest.param("c", marks=needs_torch)])
def test_gpartition_max_data_size(path):
    e = "dense_track + 0 * (r3_vgp > -1)" if path == "b" else "dense_track"
    kw = {"device": "cpu"} if path == "c" else {}
    with _vtracks(("r3_vgp", "dense_track", "global.percentile")):
        with _config(max_data_size=5000):
            # R: Result size (at least 5001 records) exceeded
            with pytest.raises(Exception, match=r"Result size \(at least 5001"):
                pm.gpartition(e, BREAKS, ALL(), iterator=50, **kw)
            # R: 1181 rows
            assert len(pm.gpartition(e, [0, 0.5, 1], ALL(), iterator=50, **kw)) == 1181
        with _config(max_data_size=1181):
            assert len(pm.gpartition(e, [0, 0.5, 1], ALL(), iterator=50, **kw)) == 1181
        with _config(max_data_size=1180), pytest.raises(Exception, match=r"Result size \(at least 1181"):
            pm.gpartition(e, [0, 0.5, 1], ALL(), iterator=50, **kw)


# ---------------------------------------------------------------- gbins over an overlapping scope

def test_gbins_merge_an_overlapping_scope():
    iv = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 0], "end": [200, 200]})
    s = pm.gbins_summary("dense_track", [0, 0.2, 0.5], expr="dense_track", intervals=iv)
    # R: Total intervals 4
    assert s[0, 0] == 4
    ref = pm.gbins_summary("dense_track", [0, 0.2, 0.5], expr="dense_track", intervals=pm.gintervals("chr1", 0, 200))
    np.testing.assert_array_equal(np.asarray(s), np.asarray(ref))
    q = pm.gbins_quantiles("dense_track", [0, 0.2, 0.5], expr="dense_track", percentiles=[0.5], intervals=iv)
    # R: 0.1688889, NaN
    np.testing.assert_allclose(np.asarray(q, dtype=float).ravel(), [0.16888889, np.nan], rtol=1e-6)


# ---------------------------------------------------------------- giterator_intervals' implicit iterator

def test_giterator_intervals_implicit_iterator_of_an_expression():
    iv = pm.gintervals("chr1", 0, 200)
    bins = pm.giterator_intervals(None, iv, iterator=50)
    sparse = pm.giterator_intervals(None, iv, iterator="sparse_track")
    assert len(bins) == 4 and len(sparse) == 2
    with _vtracks(("r3_vd", "dense_track", "avg"), ("r3_vs", "sparse_track", "avg")):
        for e, ref in (("dense_track * 2", bins), ("r3_vd", bins), ("r3_vs", sparse), ("sparse_track > 0", sparse)):
            got = pm.giterator_intervals(e, iv)
            pd.testing.assert_frame_equal(got.reset_index(drop=True), ref.reset_index(drop=True),
                                          check_dtype=False)


# ---------------------------------------------------------------- gtrack_smooth of virtual tracks

def test_gtrack_smooth_vtrack_expression():
    with _vtracks(("r3_vd", "dense_track", "avg")), _tracks("r3_sm_v", "r3_sm_d"):
        pm.gtrack_smooth("r3_sm_v", "d", "r3_vd", 400, smooth_nans=True)
        pm.gtrack_smooth("r3_sm_d", "d", "dense_track", 400, smooth_nans=True)
        # R: the same values, bin size 50
        assert pm.gtrack_info("r3_sm_v")["bin_size"] == 50
        a = pm.gextract("r3_sm_v", ALL(), progress=False)["r3_sm_v"].to_numpy()
        b = pm.gextract("r3_sm_d", ALL(), progress=False)["r3_sm_d"].to_numpy()
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------- gtrack_create of an intervals vtrack

def test_gtrack_create_intervals_vtrack_without_iterator():
    with _vtracks(("r3_vcov", "annotations", "coverage")), _tracks("r3_tc"):
        with pytest.raises(Exception, match="does not contain any tracks"):
            pm.gtrack_create("r3_tc", "d", "r3_vcov")
        assert not pm.gtrack_exists("r3_tc")


# ---------------------------------------------------------------- gsummary of infinite values

def test_python_path_gsummary_infinite_mean():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = pm.gsummary("1 / dense_track")
        b = pm.gsummary("1 / dense_track + zz", vars={"zz": 0})
    # R: Mean Inf, Std dev NaN
    assert a["Mean"] == np.inf and b["Mean"] == np.inf
    np.testing.assert_array_equal(a.to_numpy(), b.to_numpy())


# ---------------------------------------------------------------- an empty scope on the device

@needs_torch
def test_device_empty_scope_without_iterator():
    # tracks of different formats with no iterator: R's error, for an empty scope too
    exprs = ["sparse_track", "dense_track"]
    for dev in (None, "cpu"):
        with pytest.raises(Exception, match="different formats"):
            pm.gdist(exprs[0], [0, 0.5, 1], exprs[1], [0, 0.5, 1], intervals=EMPTY, device=dev)
        with pytest.raises(Exception, match="different formats"):
            pm.gextract(exprs, EMPTY, progress=False, device=dev)
    with _vtracks(("r3_vs", "sparse_track", "max")):
        e = "r3_vs + sparse_track"
        a = pm.gdist(e, [0, 0.5, 1], "dense_track", [0, 0.5, 1], intervals=EMPTY, iterator=50)
        c = pm.gdist(e, [0, 0.5, 1], "dense_track", [0, 0.5, 1], intervals=EMPTY, iterator=50, device="cpu")
        np.testing.assert_array_equal(a, c)
        assert pm.gscreen(f"{e} + dense_track > 0", EMPTY, iterator=50) is None
        assert pm.gscreen(f"{e} + dense_track > 0", EMPTY, iterator=50, device="cpu") is None
    # an intervals vtrack without an iterator is still an error, as on the CPU
    with _vtracks(("r3_vi", "annotations", "distance")):
        with pytest.raises(Exception, match="Cannot implicitly determine iterator"):
            pm.gscreen("r3_vi > 0", EMPTY)
        with pytest.raises(Exception, match="Cannot implicitly determine iterator"):
            pm.gscreen("r3_vi > 0", EMPTY, device="cpu")


def test_gpartition_max_data_size_per_chrom_of_a_saved_set():
    # 519, 316 and 346 rows on chr1, chr2 and chrX
    name = "r3_part_set"
    try:
        with _config(max_data_size=700):
            assert pm.gpartition("dense_track", [0, 0.5, 1], ALL(), iterator=50, intervals_set_out=name) is None
            assert len(pm.gintervals_load(name)) == 1181
        pm.gintervals_rm(name, force=True)
        # R: Big intervals set px, chrom chr1 size (at least 401 records) exceeded ...
        with _config(max_data_size=400), \
                pytest.raises(Exception, match=r"Big intervals set r3_part_set, chrom chr1 size \(at least 401"):
            pm.gpartition("dense_track", [0, 0.5, 1], ALL(), iterator=50, intervals_set_out=name)
    finally:
        if pm.gintervals_exists(name):
            pm.gintervals_rm(name, force=True)
