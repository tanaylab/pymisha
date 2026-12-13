"""Regressions from the fifth review of the query functions: the C++ path, the Python path
(vars= or a Python-evaluated virtual track) and the torch path (device="cpu", and "cuda" when
there is a GPU) agree with each other and with R misha."""
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _pymisha

EMPTY = pd.DataFrame({"chrom": pd.Series([], dtype=str), "start": pd.Series([], dtype=np.int64),
                      "end": pd.Series([], dtype=np.int64)})
S2 = pd.DataFrame({"chrom1": ["chr1"], "start1": [0], "end1": [200000], "chrom2": ["chr1"], "start2": [0],
                   "end2": [200000]})
R5_SCALE = 2    # a module variable used in expressions


def _has_torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _has_cuda():
    if not _has_torch():
        return False
    import torch
    return torch.cuda.is_available()


needs_torch = pytest.mark.skipif(not _has_torch(), reason="torch is not installed")
# the torch path on each device: "c" on the CPU, "cuda" on a GPU when there is one
DEVICE = {"c": "cpu", **({"cuda": "cuda"} if _has_cuda() else {})}
PATHS = ["a", "b", pytest.param("c", marks=needs_torch), *list(DEVICE)[1:]]


def _kw(path):
    """Keyword arguments and expression suffix of a path."""
    if path == "b":
        return {"vars": {"zz": 0}}, " + zz"
    if path in DEVICE:
        return {"device": DEVICE[path]}, ""
    return {}, ""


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
    """(name, src, func) virtual tracks, removed afterwards."""
    try:
        for name, src, func in specs:
            pm.gvtrack_create(name, src, func)
        yield
    finally:
        for name, *_ in specs:
            if name in pm.gvtrack_ls():
                pm.gvtrack_rm(name)


# ---------------------------------------------------------------- giterator_intervals

def test_giterator_intervals_takes_the_callers_variables():
    iv = pm.gintervals("chr1", 0, 1000)
    local_scale = 3
    assert local_scale
    # R: 10 and 20 rows
    for e in ("dense_track * R5_SCALE", "dense_track * local_scale"):
        assert len(pm.giterator_intervals(e, iv, iterator=100)) == 10
        assert len(pm.giterator_intervals(e, iv)) == 20
    assert len(pm.giterator_intervals("rects_track * local_scale", S2, iterator=(100000, 100000))) == 4
    assert len(pm.giterator_intervals("rects_track * local_scale", S2)) == 9
    pm.giterator_intervals("dense_track * local_scale", iv, iterator=100, intervals_set_out="r5_gi_out")
    try:
        assert len(pm.gintervals_load("r5_gi_out")) == 10
    finally:
        pm.gintervals_rm("r5_gi_out", force=True)
        _pymisha.pm_dbreload()


def test_giterator_intervals_does_not_take_its_own_names():
    # R: object 'CHROM' not found; pymisha's helper had a local named chrom
    with pytest.raises(ValueError, match="Unknown identifier 'chrom'"):
        pm.giterator_intervals("dense_track * chrom", pm.gintervals("chr1", 0, 1000), iterator=100)


def test_giterator_intervals_checks_without_reading_data(monkeypatch):
    import pymisha.extract

    def no_extract(*a, **k):
        raise AssertionError("gextract called")

    monkeypatch.setattr(pymisha.extract, "gextract", no_extract)
    iv = pm.gintervals("chr1", 0, 1000)
    with _vtracks(("r5_vgp", "dense_track", "global.percentile")):
        assert len(pm.giterator_intervals("r5_vgp", iv, iterator=100)) == 10
        assert len(pm.giterator_intervals("dense_track + r5_vgp", iv, iterator=100)) == 10


def test_giterator_intervals_checks_names_and_dimensions_for_every_iterator():
    iv = pm.gintervals("chr1", 0, 1000)
    # R: object 'nosuch' not found, whatever the iterator
    for itr, sc in ((100, iv), ((100000, 100000), S2), ("annotations", iv), ("sparse_track", iv),
                    ("rects_track", S2), (pm.gintervals("chr1", 0, 500), iv), (EMPTY, iv)):
        with pytest.raises(ValueError, match="Unknown identifier 'nosuch'"):
            pm.giterator_intervals("nosuch", sc, iterator=itr)
    # R: a 2D track with a 1D iterator, a 1D track with a 2D one
    for itr in ("annotations", pm.gintervals("chr1", 0, 500), "dense_track"):
        with pytest.raises(Exception, match="1D iterator is applied to a 2D track rects_track"):
            pm.giterator_intervals("rects_track", iv, iterator=itr)
    with pytest.raises(ValueError, match="2D iterator is applied to a 1D track dense_track"):
        pm.giterator_intervals("dense_track", S2, iterator=S2)
    with _vtracks(("r5_v2", "rects_track", "area"), ("r5_v1", "dense_track", "avg")):
        with pytest.raises(ValueError, match="Virtual track r5_v2: 1D iterator is applied to a 2D track"):
            pm.giterator_intervals("r5_v2", iv, iterator=100)
        with pytest.raises(ValueError, match="Virtual track r5_v1: 2D iterator is applied to a 1D track"):
            pm.giterator_intervals("r5_v1", S2, iterator=(100000, 100000))
        pm.gvtrack_iterator("r5_v1", dim=1)
        assert len(pm.giterator_intervals("r5_v1", S2, iterator=(100000, 100000))) == 4
    # R: an expression with no track over a 2D iterator
    assert len(pm.giterator_intervals("1", S2, iterator=(100000, 100000))) == 4


# ---------------------------------------------------------------- quantiles with no value

def test_quantiles_of_no_value_are_nan():
    from pymisha.summary import _quantiles_of_values
    assert np.isnan(_quantiles_of_values(np.array([]), np.array([0.2, 0.5]))).all()


def test_gintervals_quantiles_of_all_nan_values_on_the_extract_path():
    nan_iv = pm.gintervals("chr1", 296405, 296440)    # no value of dense_track
    two = pd.concat([pm.gintervals("chr1", 0, 1000), nan_iv], ignore_index=True)
    with _vtracks(("r5_vgp", "dense_track", "global.percentile")):
        for sc in (nan_iv, two):
            want = pm.gintervals_quantiles("dense_track", [0.2, 0.5], sc, 50)
            got = pm.gintervals_quantiles("dense_track + 0 * r5_vgp", [0.2, 0.5], sc, 50)
            pd.testing.assert_frame_equal(got, want)
            assert want.iloc[-1, -2:].isna().all()
        assert pm.gintervals_quantiles("dense_track", [0.2, 0.5], nan_iv, nan_iv).iloc[0, -2:].isna().all()
        assert np.isnan(pm.gquantiles("dense_track + 0 * r5_vgp", [0.5], nan_iv, 50)).all()
        assert np.isnan(pm.gbins_quantiles("dense_track", [0, 0.2, 1], expr="dense_track + 0 * r5_vgp",
                                           intervals=nan_iv, iterator=50)).all()


# ---------------------------------------------------------------- empty scopes

E2 = pd.DataFrame({c: pd.Series([], dtype=object if c.startswith("chrom") else np.int64)
                   for c in ("chrom1", "start1", "end1", "chrom2", "start2", "end2")})
BR = [-1e9, 0, 0.1, 1e9]


def _fns(path):
    kw, z = _kw(path)
    one = {} if path == "b" else kw    # functions with no vars=
    g = (lambda e: f"({e}) + 0 * r5_vgp") if path == "b" else (lambda e: e)
    fns = {
        "gextract": lambda e, s, it: pm.gextract(e + z, s, iterator=it, **kw),
        "gsummary": lambda e, s, it: pm.gsummary(e + z, s, iterator=it, **kw),
        "gscreen": lambda e, s, it: pm.gscreen(f"({e}{z}) > 0", s, iterator=it, **kw),
        "gquantiles": lambda e, s, it: pm.gquantiles(e + z, 0.5, s, iterator=it, **kw),
        "gdist": lambda e, s, it: pm.gdist(e + z, BR, intervals=s, iterator=it, **kw),
        "glookup": lambda e, s, it: pm.glookup(np.arange(3.0), g(e), BR, intervals=s, iterator=it, **one),
        "gpartition": lambda e, s, it: pm.gpartition(g(e), BR, s, iterator=it, **one),
    }
    if path not in DEVICE:
        fns["gintervals_summary"] = lambda e, s, it: pm.gintervals_summary(g(e), s, iterator=it)
        fns["gintervals_quantiles"] = lambda e, s, it: pm.gintervals_quantiles(g(e), 0.5, s, iterator=it)
    return fns


@pytest.mark.parametrize("path", PATHS)
def test_empty_scope_errors_are_rs(path):
    e1 = EMPTY
    with _vtracks(("r5_vgp", "dense_track", "global.percentile"), ("r5_v2", "rects_track", "area")):
        for fn, f in _fns(path).items():
            # (path b of the functions with no vars= adds a Python virtual track, whose source gives
            # the iterator: a known difference from R)
            python_vtrack = path == "b" and fn in ("glookup", "gpartition", "gintervals_summary",
                                                   "gintervals_quantiles")
            # R: an empty result, the dimension of the tracks not checked against the scope's
            for e, s, it in (("dense_track", e1, None), ("dense_track", E2, None), ("dense_track", e1, 100),
                             ("sparse_track", E2, None)):
                f(e, s, it)
            if path != "b":     # (path b adds a 1D virtual track)
                for e, s, it in (("rects_track", e1, None), ("rects_track", E2, None),
                                 ("rects_track", E2, (100, 100)), ("r5_v2", e1, None)):
                    f(e, s, it)
            # R: a 2D track with a 1D iterator, a 1D track with a 2D iterator
            with pytest.raises(Exception, match="1D iterator is applied to a 2D track rects_track"):
                f("rects_track", e1, 100)
            with pytest.raises(Exception, match="2D iterator is applied to a 1D track dense_track"):
                f("dense_track", E2, (100, 100))
            # R: no iterator can be chosen
            for e in ("rects_track + dense_track",) if python_vtrack else ("dense_track + sparse_track",
                                                                           "rects_track + dense_track"):
                for s in (e1, E2):
                    with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
                        f(e, s, None)
            # R: an unknown name
            for it in (None, 100):
                with pytest.raises(ValueError, match="Unknown identifier 'r5_nosuchvar'"):
                    f("dense_track * r5_nosuchvar", e1, it)
            with pytest.raises(ValueError, match="Unknown identifier 'r5_nosuch'"):
                f("r5_nosuch", e1, 100)


@pytest.mark.parametrize("path", ["a", pytest.param("c", marks=needs_torch), *list(DEVICE)[1:]])
def test_an_expression_with_no_track_and_no_iterator_is_refused(path):
    # R: "does not contain any tracks", whatever the scope
    for f in _fns(path).values():
        for s in (pm.gintervals("chr1", 0, 1000), EMPTY):
            with pytest.raises(Exception, match="does not contain any tracks"):
                f("1", s, None)
        f("1", pm.gintervals("chr1", 0, 1000), 100)


def test_giterator_intervals_with_no_iterator_checks_it_before_the_names():
    # R: "Cannot implicitly determine iterator policy" before "object 'unknown_x' not found"
    with pytest.raises(ValueError, match="does not contain any tracks"):
        pm.giterator_intervals("r5_unknown_x", pm.gintervals("chr1", 0, 1000))


# ---------------------------------------------------------------- scopes of other types

@pytest.mark.parametrize("path", PATHS)
def test_scopes_of_other_types_get_the_cpp_error(path):
    kw, z = _kw(path)
    br = [0, 0.1, 1]
    calls = (lambda s: pm.gsummary("dense_track" + z, s, **kw), lambda s: pm.gextract("dense_track" + z, s, **kw),
             lambda s: pm.gscreen("dense_track" + z + " > 0", s, **kw),
             lambda s: pm.gquantiles("dense_track" + z, 0.5, s, **kw),
             lambda s: pm.gdist("dense_track" + z, br, intervals=s, **kw))
    for sc in (["annotations"], ("annotations",), np.array(["annotations"]), 5, pd.Series(["chr1"]),
               pd.DataFrame({"chrom": ["chr1"]}), pd.DataFrame({"chrom": ["chr1"], "end": [10]}),
               pd.DataFrame({"chrom": pd.Series([], dtype=str)})):
        for f in calls:
            with pytest.raises(_pymisha.error, match="Invalid format of intervals argument"):
                f(sc)
    # a dict of columns is a scope, as on the C++ path
    d = {"chrom": ["chr1"], "start": [0], "end": [1000]}
    want = pm.gsummary("dense_track", pm.gintervals("chr1", 0, 1000))
    pd.testing.assert_series_equal(pm.gsummary("dense_track" + z, d, **kw), want)


# ---------------------------------------------------------------- chromosome aliases in a scope

@pytest.mark.parametrize("path", PATHS)
def test_a_scope_with_two_names_of_a_chromosome_is_merged(path):
    kw, z = _kw(path)
    sc = pd.DataFrame({"chrom": ["1", "chr1"], "start": [0, 500], "end": [1000, 1500]})
    for it in (None, 50):
        assert pm.gsummary("dense_track" + z, sc, iterator=it, **kw)["Total intervals"] == 30
        assert pm.gdist("dense_track" + z, [-1, 1e9], intervals=sc, iterator=it, **kw).tolist() == [30]
        r = pm.gscreen(f"(dense_track{z}) > -1", sc, iterator=it, **kw)
        assert r[["chrom", "start", "end"]].values.tolist() == [["chr1", 0, 1500]]


# ---------------------------------------------------------------- variables of the expression

@pytest.mark.parametrize("path", PATHS)
def test_variables_of_the_expression_on_1d_and_2d_scopes(path):
    kw = {"device": DEVICE[path]} if path in DEVICE else {}
    r5_k = 2
    assert r5_k
    br = [-1e9, 0, 0.1, 1e9]
    scopes = [("dense_track", pm.gintervals("chr1", 0, 5000))]
    if path not in DEVICE:
        scopes.append(("rects_track", S2))
    for t, sc in scopes:
        # (with device=, the variables are those of vars= only)
        for e, extra in ((f"{t} * r5_k", {}), (f"{t} * r5_v", {"vars": {"r5_v": 2}}))[path in DEVICE:]:
            pm.gextract(e, sc, **extra, **kw)
            pm.gscreen(f"{e} > 0", sc, **extra, **kw)
            pm.gsummary(e, sc, **extra, **kw)
            pm.gquantiles(e, 0.5, sc, **extra, **kw)
            pm.gdist(e, br, intervals=sc, **extra, **kw)
            if path not in DEVICE:
                pm.giterator_intervals(f"{t} * r5_k", sc)


def test_2d_summaries_take_the_variables():
    want = pm.gsummary("rects_track * 2", S2)
    pd.testing.assert_series_equal(pm.gsummary("rects_track * r5_v", S2, vars={"r5_v": 2}), want)
    pd.testing.assert_series_equal(pm.gsummary("rects_track * R5_SCALE", S2), want)
    np.testing.assert_array_equal(pm.gdist("rects_track * r5_v", [0, 1, 1e9], intervals=S2, vars={"r5_v": 2}),
                                  pm.gdist("rects_track * 2", [0, 1, 1e9], intervals=S2))
    pd.testing.assert_series_equal(pm.gquantiles("rects_track * R5_SCALE", [0.5], S2),
                                   pm.gquantiles("rects_track * 2", [0.5], S2))


# ---------------------------------------------------------------- result size limits

def test_glookup_and_gsample_limit_their_results():
    with _config(max_data_size=5):
        # R: "Result size (at least 6 records) exceeded"
        with pytest.raises(_pymisha.error, match=r"Result size \(at least 6"):
            pm.glookup(np.arange(3.0), "rects_track", [-1e9, 0, 0.1, 1e9], intervals=S2)
        with pytest.raises(_pymisha.error, match=r"Result size \(at least 6"):
            pm.gsample("dense_track", 10, pm.gintervals("chr1", 0, 100000))
        with pytest.raises(_pymisha.error, match=r"Result size \(at least 6"):
            pm.gsample("rects_track", 10, S2)
        assert len(pm.gsample("dense_track", 5, pm.gintervals("chr1", 0, 100000))) == 5


# ---------------------------------------------------------------- percentiles

@pytest.mark.parametrize("path", PATHS)
def test_no_percentile_is_refused(path):
    kw, z = _kw(path)
    for sc in (pm.gintervals("chr1", 0, 1000), EMPTY):
        for f in (lambda: pm.gquantiles("dense_track" + z, [], sc, **kw),
                  lambda: pm.gintervals_quantiles("dense_track", [], sc),
                  lambda: pm.gbins_quantiles("dense_track", [0, 0.5, 1], expr="dense_track", percentiles=[],
                                             intervals=sc)):
            with pytest.raises(_pymisha.error, match="percentiles must contain at least one value"):
                f()
