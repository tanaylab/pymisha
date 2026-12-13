"""Regressions from the sixth review of the query functions: the C++ path, the Python path
(vars=) and the torch path (device="cpu", or cuda when available) agree with each other and with
R misha."""
from collections import Counter
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

import pymisha as pm


def _torch_devices():
    try:
        import torch
    except ImportError:
        return []
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


DEVICES = _torch_devices()
needs_torch = pytest.mark.skipif(not DEVICES, reason="torch is not installed")
# the C++ path, the Python path (a variable in the expression) and every torch device
PATHS = ["a", "b"] + [pytest.param(d, marks=needs_torch) for d in (DEVICES or ["cpu"])]

E1 = pd.DataFrame({"chrom": pd.Series([], dtype=str), "start": pd.Series([], dtype=np.int64),
                   "end": pd.Series([], dtype=np.int64)})
E2 = pd.DataFrame({c: pd.Series([], dtype=str if c.startswith("chrom") else np.int64)
                   for c in ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]})
I1 = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 100], "end": [5000, 3000]})
I2 = pd.DataFrame({"chrom1": ["chr1"], "start1": [0], "end1": [100000], "chrom2": ["chr1"], "start2": [0],
                   "end2": [100000]})
BR = [0, 0.1, 0.5, 1e9]
R6_ZERO = 0     # a module variable, for functions with no vars parameter
IMPLICIT = "Cannot implicitly determine iterator policy"


def _kw(path):
    """Keyword arguments and expression suffix of a path."""
    if path == "b":
        return {"vars": {"zz": 0}}, " + zz"
    if path in ("cpu", "cuda"):
        return {"device": path}, ""
    return {}, ""


def _outcome(f):
    try:
        return ("ok", f())
    except Exception as e:     # noqa: BLE001
        return ("err", str(e))


def _same(a, b):
    if a[0] != b[0]:
        return False
    if a[0] == "err":
        return a[1] == b[1]
    x, y = a[1], b[1]
    if x is None or y is None:
        return x is None and y is None
    if isinstance(x, pd.DataFrame):
        return x.reset_index(drop=True).equals(y.reset_index(drop=True))
    return np.array_equal(np.asarray(x, dtype=float), np.asarray(y, dtype=float), equal_nan=True)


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
    """(name, src, func[, dim]) virtual tracks, removed afterwards."""
    try:
        for name, src, func, *dim in specs:
            pm.gvtrack_create(name, src, func)
            if dim:
                pm.gvtrack_iterator(name, dim=dim[0])
        yield
    finally:
        for name, *_ in specs:
            if name in pm.gvtrack_ls():
                pm.gvtrack_rm(name)


@contextmanager
def _empty_set(name):
    pm.gintervals_save(E1, name)
    try:
        yield name
    finally:
        if pm.gintervals_exists(name):
            pm.gintervals_rm(name, force=True)


# ---------------------------------------------------------------- a scope named by a set

@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("fn", ["gsummary", "gquantiles", "gdist", "gscreen", "gpartition"])
def test_empty_set_name_scope_is_checked_like_its_frame(fn, path):
    kw, suf = _kw(path)
    calls = {
        "gsummary": lambda e, s: pm.gsummary(e, s, **kw),
        "gquantiles": lambda e, s: pm.gquantiles(e, [0.5], s, **kw),
        "gdist": lambda e, s: pm.gdist(e, BR, intervals=s, **kw),
        "gscreen": lambda e, s: pm.gscreen(f"({e}) > 0", s, **kw),
        "gpartition": lambda e, s: pm.gpartition(e.replace(" + zz", " + R6_ZERO"), BR, s,
                                                 **{k: v for k, v in kw.items() if k != "vars"}),
    }
    with _empty_set("r6_empty"):
        for e in ("dense_track + sparse_track", "dense_track"):
            by_name = _outcome(lambda: calls[fn](e + suf, "r6_empty"))
            by_frame = _outcome(lambda: calls[fn](e + suf, E1))
            assert _same(by_name, by_frame), (e, by_name, by_frame)
        # R: dense_track + sparse_track has no implicit iterator
        out = _outcome(lambda: calls[fn]("dense_track + sparse_track" + suf, "r6_empty"))
        assert out[0] == "err" and IMPLICIT in out[1]


# ---------------------------------------------------------------- gbins: one joint scan

@pytest.mark.parametrize("fn", ["gbins_summary", "gbins_quantiles"])
def test_gbins_checks_bin_and_value_expressions_together(fn):
    def call(expr, scope):
        if fn == "gbins_summary":
            return pm.gbins_summary("dense_track", BR, expr=expr, intervals=scope)
        return pm.gbins_quantiles("dense_track", BR, expr=expr, percentiles=[0.5], intervals=scope)

    with _vtracks(("v2", "rects_track", "area"), ("vi", None, "masked.count")):
        # R refuses: the joint scan has a 1D and a 2D track
        for expr, scope in [("v2", E1), ("v2 + rects_track", E1), ("v2", E2), ("rects_track", E2),
                            ("sparse_track", E2)]:
            with pytest.raises(Exception, match=IMPLICIT):
                call(expr, scope)
        # R: dense_track gives the joint scan its iterator, no error
        for expr in ("1", "vi"):
            assert call(expr, E2) is not None


# ---------------------------------------------------------------- the cost of the check

def test_empty_scope_check_reads_each_track_once(monkeypatch):
    from pymisha import tracks

    core, info = Counter(), Counter()
    real_core, real_info = tracks._track_core_info, tracks.gtrack_info
    real_dims = tracks._pymisha.pm_track_dimensions
    monkeypatch.setattr(tracks, "_track_core_info", lambda t: (core.update([t]), real_core(t))[1])
    monkeypatch.setattr(tracks, "gtrack_info", lambda t: (info.update([t]), real_info(t))[1])
    monkeypatch.setattr(tracks._pymisha, "pm_track_dimensions", lambda t: (core.update([t]), real_dims(t))[1])
    with pytest.raises(Exception, match=IMPLICIT):
        pm.gextract("dense_track + sparse_track + dense_track * sparse_track", E1)
    assert not info
    assert core and max(core.values()) == 1
    assert pm.gextract("dense_track", E1) is None


# ---------------------------------------------------------------- the caller's variables

@pytest.mark.parametrize("call", [
    lambda e, m=7: pm.gsample(e, 3, I1),
    lambda e, m=7: pm.glookup(np.arange(2.0), e, [0, 0.1, 1e9], intervals=I1),
    lambda e, m=7: pm.gintervals_quantiles(e, [0.5], I1),
    lambda e, m=7: pm.gintervals_summary(e, I1),
    lambda e, m=7: pm.gpartition(f"dense_track * 0 + {e}", [-1, 1e9], I1, include_lowest=True),
    lambda e, m=7: pm.gbins_summary("dense_track", BR, expr=e, intervals=I1),
], ids=["gsample", "glookup", "gintervals_quantiles", "gintervals_summary", "gpartition", "gbins_summary"])
def test_expressions_see_the_callers_variables_and_not_pymishas(call):
    """R: "0 * vgp + n" is an error with no n of the caller's, and 7 with a caller's m = 7."""
    with _vtracks(("vgp", "dense_track", "global.percentile")):
        # n, pct, percentiles, include_lowest, breaks, i: the functions' own locals; R: not found
        for name in ("n", "pct", "percentiles", "include_lowest", "breaks", "i", "details", "iterator"):
            with pytest.raises(Exception, match=name):
                call(f"0 * vgp + {name}")
        # m = 7: a local variable of the calling frame
        assert call("0 * vgp + m") is not None


def test_gcor_sees_no_variable():
    zq = 1
    assert zq
    # R: gcor evaluates its expressions without the caller's variables
    with pytest.raises(Exception, match="zq"):
        pm.gcor("dense_track + zq", "sparse_track", intervals=I1, iterator=100)


# ---------------------------------------------------------------- dimension projection

@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("scope", ["I1", "E2"])
@pytest.mark.parametrize("iterator", [100, "dense_track"])
def test_dim_vtrack_refuses_a_1d_iterator(path, scope, iterator):
    kw, suf = _kw(path)
    scope = {"I1": I1, "E2": E2}[scope]
    msg = "1D iterator is used for a virtual track that specifies dimension projection"
    with _vtracks(("vp", "dense_track", "avg", 1)):
        for f in (lambda: pm.gextract("vp" + suf, scope, iterator=iterator, **kw),
                  lambda: pm.gsummary("vp" + suf, scope, iterator=iterator, **kw),
                  lambda: pm.gscreen(f"vp{suf} > 0", scope, iterator=iterator, **kw)):
            with pytest.raises(Exception, match=msg):
                f()


# ---------------------------------------------------------------- a constant with a 2D iterator

@pytest.mark.parametrize("path", ["a", "b"])     # the torch path has no 2D scope
def test_constant_expression_with_explicit_2d_iterator(path):
    kw, suf = _kw(path)
    # R: 4 rows / 4 intervals
    assert len(pm.gextract("3" + suf, I2, iterator=(50000, 50000), **kw)) == 4
    assert pm.gsummary("3" + suf, I2, iterator=(50000, 50000), **kw)["Total intervals"] == 4


# ---------------------------------------------------------------- gcor over an empty 2D scope

@pytest.mark.parametrize("path", PATHS)
def test_gcor_over_empty_2d_scope(path):
    kw, _ = _kw(path)
    kw.pop("vars", None)
    # R: NaN
    assert np.isnan(np.asarray(pm.gcor("dense_track", "dense_track", intervals=E2, **kw), dtype=float)).all()
    # R: no implicit iterator for this pair
    with _vtracks(("varr", "array_track", "avg")), pytest.raises(Exception, match=IMPLICIT):
        pm.gcor("varr", "dense_track", intervals=E2, **kw)


# ---------------------------------------------------------------- gsample

@pytest.mark.parametrize("iterator", ["dense_track", "annotations", "frame"])
def test_gsample_takes_any_iterator(iterator):
    it = pm.gintervals("chr1", [0, 1000, 2000, 3000], [500, 1500, 2500, 3500]) if iterator == "frame" else iterator
    out = pm.gsample("dense_track", 3, I1, iterator=it)
    assert len(out) == 3


def test_gsample_takes_the_callers_variables():
    n = 7
    assert n
    assert list(pm.gsample("dense_track * 0 + n", 3, pm.gintervals("chr1", 0, 5000))) == [7, 7, 7]


def test_gsample_of_a_vtrack_is_limited_by_the_sample_size():
    with _vtracks(("vd", "dense_track", "avg"), ("vgp", "dense_track", "global.percentile")), \
            _config(max_data_size=50):
        # R: 30 samples
        for e in ("vd", "vgp"):
            assert len(pm.gsample(e, 30, pm.gintervals("chr1", 0, 100000))) == 30


# ---------------------------------------------------------------- empty scopes and no track

def test_gtrack_create_of_a_constant_with_no_iterator_is_refused():
    with pytest.raises(Exception, match=IMPLICIT):
        pm.gtrack_create("r6_const", "", "1")
    assert not pm.gtrack_exists("r6_const")


@pytest.mark.parametrize("call", [
    lambda: pm.gcor("nosuch", "dense_track", intervals=E1),
    lambda: pm.gcor("dense_track +", "dense_track", intervals=E1),
    lambda: pm.gcor("rects_track", "dense_track", intervals=E1),
    lambda: pm.gbins_summary("dense_track", BR, expr="nosuch", intervals=E1),
    lambda: pm.gbins_quantiles("dense_track", BR, expr="nosuch", percentiles=[0.5], intervals=E1),
    lambda: pm.giterator_intervals("dense_track", E1, iterator="nosuch"),
    lambda: pm.giterator_intervals("dense_track", E2, iterator="nosuch"),
])
def test_empty_1d_scope_raises_where_r_raises(call):
    with pytest.raises(Exception):    # noqa: B017
        call()


def test_unknown_iterator_name_over_empty_scope():
    with pytest.raises(Exception, match="nosuch is neither a name of a track nor a name of an intervals set"):
        pm.giterator_intervals("dense_track", E1, iterator="nosuch")


@pytest.mark.parametrize("fn", ["gintervals_summary", "gintervals_quantiles"])
def test_intervals_set_out_over_empty_scope_creates_no_set(fn):
    name = "r6_isum_out"
    try:
        if fn == "gintervals_summary":
            pm.gintervals_summary("dense_track", E1, intervals_set_out=name)
        else:
            pm.gintervals_quantiles("dense_track", [0.5], E1, intervals_set_out=name)
        assert not pm.gintervals_exists(name)
    finally:
        if pm.gintervals_exists(name):
            pm.gintervals_rm(name, force=True)


# ---------------------------------------------------------------- chromosome aliases

@pytest.mark.parametrize("fn", ["gintervals_summary", "gintervals_quantiles"])
def test_interval_functions_write_the_databases_chrom_names(fn):
    scope = pd.DataFrame({"chrom": ["2", "chr1"], "start": [1500, 7990], "end": [4000, 9000]})
    with _vtracks(("vd", "dense_track", "avg")):
        for expr, it in (("vd", None), ("dense_track", "sparse_track")):
            out = pm.gintervals_summary(expr, scope, iterator=it) if fn == "gintervals_summary" \
                else pm.gintervals_quantiles(expr, [0.5], scope, iterator=it)
            assert list(out["chrom"]) == ["chr2", "chr1"]   # R: chr2, chr1


@pytest.mark.parametrize("iterator", [(50000, 50000), "rects_track", "frame"])
def test_overlapping_2d_scope_with_explicit_iterator_raises(iterator):
    scope = pd.DataFrame({"chrom1": ["chr1", "chr1"], "start1": [0, 50000], "end1": [100000, 150000],
                          "chrom2": ["chr1", "chr1"], "start2": [0, 50000], "end2": [100000, 150000]})
    it = pm.gintervals_2d("chr1", 0, 60000, "chr1", 20000, 90000) if iterator == "frame" else iterator
    msg = r"Intervals \(chr1, 50000, 150000, chr1, 50000, 150000\) and \(chr1, 0, 100000, chr1, 0, 100000\) overlap"
    with pytest.raises(Exception, match=msg):
        pm.gextract("rects_track", scope, iterator=it)
    with pytest.raises(Exception, match=msg):
        pm.gsummary("rects_track", scope, iterator=it)

