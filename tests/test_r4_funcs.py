"""Regressions from the fourth review of the query functions: the C++ path, the Python path
(vars= or a Python-evaluated virtual track) and the torch path (device="cpu", and "cuda" when
there is a GPU) agree with each other and with R misha."""
import warnings
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _pymisha

ALL = pm.gintervals_all
BREAKS = [0, 0.1, 0.2, 0.3, 0.5, 1]
EMPTY = pd.DataFrame({"chrom": pd.Series([], dtype=str), "start": pd.Series([], dtype=np.int64),
                      "end": pd.Series([], dtype=np.int64)})
NONEMPTY = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 0], "end": [1000, 1000]})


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


@contextmanager
def _sets(*names):
    try:
        yield
    finally:
        for n in names:
            if pm.gintervals_exists(n):
                pm.gintervals_rm(n, force=True)


def _calls(path):
    """The query functions over expression e and scope sc on one path: (a) C++, (b) Python (a
    caller variable, or a Python-evaluated virtual track where vars= is not taken), (c) torch."""
    v = {"zz": 0} if path == "b" else None
    kw = {"device": DEVICE[path]} if path in DEVICE else {}

    def w(e):
        return f"({e}) + zz" if path == "b" else e

    def wl(e):
        return f"({e}) + 0 * (r4_vgp > -1)" if path == "b" else e

    return {
        "gextract": lambda e, sc: pm.gextract(w(e), sc, vars=v, progress=False, **kw),
        "gsummary": lambda e, sc: pm.gsummary(w(e), sc, vars=v, **kw),
        "gquantiles": lambda e, sc: pm.gquantiles(w(e), [0.5], sc, vars=v, **kw),
        "gdist": lambda e, sc: pm.gdist(w(e), [-1e9, 0.1, 1e9], intervals=sc, vars=v, **kw),
        "gscreen": lambda e, sc: pm.gscreen(f"({w(e)}) > 0.1", sc, vars=v, progress=False, **kw),
        "glookup": lambda e, sc: pm.glookup([0.0, 1.0], wl(e), [-1e9, 0.1, 1e9], intervals=sc, **kw),
        "gpartition": lambda e, sc: pm.gpartition(wl(e), [-1e9, 0.1, 1e9], sc, **kw),
        "gcor": lambda e, sc: pm.gcor(wl(e), "dense_track", intervals=sc, **kw),
    }


# ---------------------------------------------------------------- the implicit iterator of an empty scope

@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("fn", ["gextract", "gsummary", "gquantiles", "gdist", "gscreen", "glookup", "gpartition"])
def test_empty_scope_checks_the_implicit_iterator(path, fn):
    # R: "Cannot implicitly determine iterator policy: ... tracks in different formats" (or "with
    # different bin sizes") for an empty scope as for any other
    f = _calls(path)[fn]
    with _vtracks(("r4_vgp", "dense_track", "global.percentile")):
        # (on path b, glookup and gpartition take a Python vtrack, whose source gives the iterator)
        mixed = [] if path == "b" and fn in ("glookup", "gpartition") else ["sparse_track + dense_track",
                                                                           "array_track + dense_track"]
        for e in [*mixed, "dense_track + dense_track * 2"]:
            for sc in (NONEMPTY, EMPTY):
                if e.startswith("dense_track"):
                    f(e, sc)
                    continue
                with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
                    f(e, sc)
        # an expression with no track keeps each path's behaviour, the same for both scopes
        for sc in (NONEMPTY, EMPTY):
            try:
                f("1", sc)
                ok = True
            except Exception:
                ok = False
            if sc is NONEMPTY:
                ok_nonempty = ok
        assert ok == ok_nonempty


def test_empty_scope_checks_the_implicit_iterator_gbins_gcor_gintervals():
    with _vtracks(("r4_vi", "annotations", "distance")):
        for sc in (NONEMPTY, EMPTY):
            with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
                pm.gbins_summary("sparse_track", [0, 0.5, 1], expr="dense_track", intervals=sc)
            with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
                pm.gbins_quantiles("dense_track", [0, 0.5, 1], expr="sparse_track + dense_track", intervals=sc)
            with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
                pm.gcor("sparse_track", "dense_track", intervals=sc)
            with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
                pm.gintervals_summary("sparse_track + dense_track", sc)
            with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
                pm.gintervals_quantiles("sparse_track + dense_track", 0.5, sc)
            # an intervals vtrack has no iterator: R's error for glookup whatever the scope
            with pytest.raises(Exception, match="does not contain any tracks"):
                pm.glookup([0.0, 1.0], "r4_vi", [-1e9, 0.1, 1e9], intervals=sc)


# ---------------------------------------------------------------- the strand column on the device

@needs_torch
@pytest.mark.parametrize("strand", [2, "x"])
def test_device_checks_the_strand_column(strand):
    one = pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [900], "strand": [strand]})
    two = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [100, 2000], "end": [900, 3000], "strand": [1, strand]})
    match = "Invalid strand value 2" if strand == 2 else 'Bad strand value "x"'
    for sc in (one, two):
        for path in ("a", "b", *DEVICE):
            for fn, f in _calls(path).items():
                if path == "b" and fn in ("glookup", "gpartition", "gcor"):
                    continue
                with pytest.raises(Exception, match=match):
                    f("dense_track", sc)


# ---------------------------------------------------------------- numpy warnings on the C++ path

def test_cpp_path_evaluates_without_numpy_warnings():
    iv = pm.gintervals("chr1", 0, 5000)
    with _vtracks(("r4_vd", "dense_track", "avg", -100, 100)):
        old = np.seterr(all="warn")
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                s = pm.gsummary("r4_vd / 0", iv, iterator=50)
                x = pm.gextract("dense_track / 0", iv, progress=False)
                sq = pm.gextract("np.log(dense_track - 0.5)", iv, progress=False)
            # R: Max Inf; the values are Inf and NaN
            assert s["Max"] == np.inf
            assert np.isinf(x["dense_track / 0"]).any() and np.isnan(sq.iloc[:, 3]).any()
            # the caller's numpy error state is as it was
            assert np.geterr() == {"divide": "warn", "over": "warn", "under": "warn", "invalid": "warn"}
            with pytest.warns(RuntimeWarning):
                np.array([1.0]) / 0
        finally:
            np.seterr(**old)


# ---------------------------------------------------------------- infinite values in quantiles

@pytest.mark.parametrize("path", PATHS)
def test_quantiles_of_infinite_values_follow_the_cpp_rule(path):
    iv = pm.gintervals("chr1", 0, 5000)
    kw = {"vars": {"zz": 0}} if path == "b" else ({"device": DEVICE[path]} if path in DEVICE else {})
    z = " + zz" if path == "b" else ""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pos = pm.gquantiles("dense_track / 0" + z, [0, 0.5, 0.9, 1], iv, iterator=50, **kw)
        neg = pm.gquantiles("(dense_track - 0.17) / 0" + z, [0, 0.5, 0.9, 1], iv, iterator=50, **kw)
    # R: NaN Inf Inf NaN and NaN -Inf -Inf NaN (inf * 0 at the extremes)
    np.testing.assert_array_equal(pos.to_numpy(), [np.nan, np.inf, np.inf, np.nan])
    np.testing.assert_array_equal(neg.to_numpy(), [np.nan, -np.inf, -np.inf, np.nan])


def test_gbins_and_gintervals_quantiles_of_infinite_values():
    iv = pm.gintervals("chr1", 0, 5000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = pm.gbins_quantiles("dense_track", [0, 0.1, 0.2, 0.5], expr="(dense_track - 0.12)/0",
                               percentiles=[0, 0.1, 0.5, 0.9, 1], intervals=iv, iterator=50)
    inf, nan = np.inf, np.nan
    # R's gbins.quantiles
    np.testing.assert_array_equal(np.asarray(r), [[nan, -inf, nan, -inf, nan], [nan, -inf, nan, inf, nan],
                                                  [nan, inf, inf, inf, nan]])
    with _vtracks(("r4_vd0", "dense_track", "avg")):
        a = pm.gintervals_quantiles("dense_track / 0", [0, 0.5, 0.9, 1], iv, iterator=50)
        b = pm.gintervals_quantiles("r4_vd0 / 0", [0, 0.5, 0.9, 1], iv, iterator=50)
    np.testing.assert_array_equal(a.iloc[:, 3:].to_numpy(), [[nan, inf, inf, nan]])
    pd.testing.assert_frame_equal(a, b)


# ---------------------------------------------------------------- streaming of the Python path

@pytest.mark.parametrize("piece", [1, 7, 1000])
def test_python_path_streams_in_pieces_with_the_same_result(monkeypatch, piece):
    from pymisha import summary as S

    sc = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2", "chrX"], "start": [0, 4000, 100, 0],
                       "end": [3000, 9000, 7000, 2500]})
    v = {"zz": 0}

    def results():
        out = []
        for it in (None, 37, "sparse_track"):
            out.append(pm.gsummary("dense_track + zz", sc, iterator=it, vars=v))
            out.append(pm.gquantiles("dense_track + zz", [0, 0.3, 0.5, 1], sc, iterator=it, vars=v))
            out.append(pm.gdist("dense_track + zz", BREAKS, intervals=sc, iterator=it, vars=v))
            out.append(pm.gscreen("dense_track + zz > 0.1", sc, iterator=it, vars=v))
        return out

    with _config(eval_buf_size=5):
        whole = results()
        monkeypatch.setattr(S, "_PIECE_ROWS", piece)
        monkeypatch.setattr(S._scope_pieces, "__defaults__", (piece,))
        pieces = results()
    for w, p in zip(whole, pieces, strict=True):
        if isinstance(w, pd.DataFrame):
            pd.testing.assert_frame_equal(w, p)
        else:
            np.testing.assert_array_equal(np.asarray(w), np.asarray(p))
    # and as the C++ path, but for the last bits of a sum
    a = pm.gscreen("dense_track > 0.1", sc, iterator=37)
    pd.testing.assert_frame_equal(a, pieces[7])
    np.testing.assert_array_equal(pm.gdist("dense_track", BREAKS, intervals=sc, iterator=37), pieces[6])


# ---------------------------------------------------------------- max_data_size

SC3 = pd.DataFrame({"chrom": ["chr1", "chr2", "chr1"], "start": [0, 1000, 30000], "end": [20000, 5000, 33000]})


@pytest.mark.parametrize("path", PATHS)
def test_intervals_set_out_limits_each_chromosome(path):
    kw = {"vars": {"zz": 0}} if path == "b" else ({"device": DEVICE[path]} if path in DEVICE else {})
    z = " + zz" if path == "b" else ""
    sc = pm.gintervals(["chr1", "chr2"], 0, 1000)   # 20 bins of 50 on each chromosome
    with _sets("r4_out"), _config(max_data_size=20):
        pm.gextract("dense_track" + z, sc, iterator=50, intervals_set_out="r4_out", **kw)
        assert len(pm.gintervals_load("r4_out")) == 40
        pm.gintervals_rm("r4_out", force=True)
        pm.gscreen("dense_track" + z + " > -1", sc, iterator=50, intervals_set_out="r4_out", **kw)
        pm.gintervals_rm("r4_out", force=True)
        if path != "b":
            pm.glookup([1, 2], "dense_track", [-1, 0.1, 10], intervals=sc, iterator=50, intervals_set_out="r4_out",
                       **kw)
            pm.gintervals_rm("r4_out", force=True)
        pm.giterator_intervals("dense_track", sc, iterator=50, intervals_set_out="r4_out")
        pm.gintervals_rm("r4_out", force=True)
        pm.CONFIG["max_data_size"] = 19
        # R: "Big intervals set NAME, chrom chr1 size (at least 20 records) exceeded ..."
        match = r"Big intervals set r4_out, chrom chr1 size \(at least 20 records\)"
        with pytest.raises(Exception, match=match):
            pm.gextract("dense_track" + z, sc, iterator=50, intervals_set_out="r4_out", **kw)
        if path != "b":
            with pytest.raises(Exception, match=match):
                pm.glookup([1, 2], "dense_track", [-1, 0.1, 10], intervals=sc, iterator=50,
                           intervals_set_out="r4_out", **kw)
        with pytest.raises(Exception, match=match):
            pm.giterator_intervals("dense_track", sc, iterator=50, intervals_set_out="r4_out")
        assert not pm.gintervals_exists("r4_out")


def test_gpartition_set_out_names_the_first_chromosome_over_the_limit():
    sc = pm.gintervals(["chr1", "chr2"], [0, 0], [2000, 6000])   # 15 and 66 intervals
    with _sets("r4_out"), _config(max_data_size=10):
        # R names chr1, the first in genome order, not chr2, the largest
        with pytest.raises(Exception, match=r"Big intervals set r4_out, chrom chr1 size \(at least 11 records\)"):
            pm.gpartition("dense_track", [-1, 0.05, 0.1, 0.2, 10], sc, iterator=50, intervals_set_out="r4_out")
        assert not pm.gintervals_exists("r4_out")


@pytest.mark.parametrize("path", PATHS)
def test_empty_result_saves_an_empty_set_with_the_value_columns(path):
    kw = {"vars": {"zz": 0}} if path == "b" else ({"device": DEVICE[path]} if path in DEVICE else {})
    z = " + zz" if path == "b" else ""
    sc = pm.gintervals("chr1", 0, 1000)
    with _sets("r4_out"):
        pm.gextract("dense_track" + z, EMPTY, iterator=50, intervals_set_out="r4_out", **kw)
        assert list(pm.gintervals_load("r4_out").columns) == ["chrom", "start", "end", "dense_track" + z]
        pm.gintervals_rm("r4_out", force=True)
        pm.gscreen("dense_track" + z + " > 100", sc, iterator=50, intervals_set_out="r4_out", **kw)
        assert list(pm.gintervals_load("r4_out").columns) == ["chrom", "start", "end"]
        pm.gintervals_rm("r4_out", force=True)
        if path != "b":
            pm.glookup([1, 2], "dense_track", [-1, 0.1, 10], intervals=EMPTY, iterator=50,
                       intervals_set_out="r4_out", **kw)
            assert list(pm.gintervals_load("r4_out").columns) == ["chrom", "start", "end", "value"]
            pm.gintervals_rm("r4_out", force=True)
            pm.gpartition("dense_track", [100, 200], sc, iterator=50, intervals_set_out="r4_out", **kw)
            assert list(pm.gintervals_load("r4_out").columns) == ["chrom", "start", "end", "bin"]


@pytest.mark.parametrize("e,it", [("dense_track", 50), ("r4_vd", 50), ("dense_track", None)])
def test_gbins_limit_the_bins(e, it):
    B = [0, 0.1, 0.2, 0.3, 0.5, 1]
    with _vtracks(("r4_vd", "dense_track", "avg", -100, 100)):
        # R: gbins.summary passes at 5 (the bins) and fails at 4
        with _config(max_data_size=5):
            pm.gbins_summary("dense_track", B, expr=e, intervals=SC3, iterator=it)
            # R: gbins.quantiles keeps up to the limit per bin, the total over the limit
            with pytest.raises(Exception, match="Memory limit was reached"):
                pm.gbins_quantiles("dense_track", B, expr=e, percentiles=[0.5], intervals=SC3, iterator=it)
        with _config(max_data_size=4):
            for f in (pm.gbins_summary, pm.gbins_quantiles):
                with pytest.raises(Exception, match=r"Result size \(at least 5 records\)"):
                    f("dense_track", B, expr=e, intervals=SC3, iterator=it)
        with _config(max_data_size=539):
            pm.gbins_quantiles("dense_track", B, expr=e, percentiles=[0.5], intervals=SC3, iterator=it)


@pytest.mark.parametrize("e,it", [("dense_track", 50), ("r4_vd", 50), ("r4_vd", None),
                                  ("sparse_track", "sparse_track")])
def test_gintervals_summary_and_quantiles_limit_the_result_rows(e, it):
    with _vtracks(("r4_vd", "dense_track", "avg", -100, 100)):
        with _config(max_data_size=3):   # R: 3 rows pass, whatever the values
            assert len(pm.gintervals_summary(e, SC3, iterator=it)) == 3
            assert len(pm.gintervals_quantiles(e, 0.5, SC3, iterator=it)) == 3
        with _config(max_data_size=2):
            for f in (lambda: pm.gintervals_summary(e, SC3, iterator=it),
                      lambda: pm.gintervals_quantiles(e, 0.5, SC3, iterator=it)):
                with pytest.raises(Exception, match=r"Result size \(at least 3 records\)"):
                    f()


def test_2d_results_are_limited():
    s2 = pm.gintervals_2d("chr1", 0, 200000, "chr1", 0, 200000)
    with _config(max_data_size=9):   # R: the 9 rectangles pass
        assert len(pm.gextract("rects_track", s2)) == 9
        assert len(pm.gscreen("rects_track > 0", s2)) == 9
        assert len(pm.giterator_intervals("rects_track", s2)) == 9
        pm.gsummary("rects_track", s2)
    with _config(max_data_size=8):
        with pytest.raises(Exception, match=r"Result size \(at least 9 rows\)"):
            pm.gextract("rects_track", s2)
        for f in (lambda: pm.gscreen("rects_track > 0", s2), lambda: pm.giterator_intervals("rects_track", s2)):
            with pytest.raises(Exception, match=r"Result size \(at least 9 records\)"):
                f()
        assert pm.gsummary("rects_track", s2).iloc[0] == 9   # a summary is not limited by its values


# ---------------------------------------------------------------- gbins_summary of an empty scope

def test_gbins_summary_of_an_empty_scope():
    r = np.asarray(pm.gbins_summary("dense_track", [0, 0.2, 0.5], expr="dense_track", intervals=EMPTY))
    # R: Total 0, NaN 0, the rest NaN
    np.testing.assert_array_equal(r[:, :2], 0)
    assert np.isnan(r[:, 2:]).all()


# ---------------------------------------------------------------- giterator_intervals

def test_giterator_intervals_of_a_2d_expression():
    s2 = pm.gintervals_2d("chr1", 0, 200000, "chr1", 0, 200000)
    bare = pm.giterator_intervals("rects_track", s2)
    pd.testing.assert_frame_equal(pm.giterator_intervals("rects_track * 2", s2), bare)
    assert len(bare) == 9
    assert len(pm.giterator_intervals("rects_track * 2")) == 1600   # R


def test_giterator_intervals_checks_the_expression_with_an_iterator():
    sa = pm.gintervals(["chr1", "chr2"], [1000, 0], [3000, 1000])
    s2 = pm.gintervals_2d("chr1", 0, 200000, "chr1", 0, 200000)
    with pytest.raises(Exception, match="nosuch_track"):
        pm.giterator_intervals("nosuch_track + 1", sa, iterator=100)
    with pytest.raises(Exception, match="1D iterator is applied to a 2D track rects_track"):
        pm.giterator_intervals("rects_track", sa, iterator=100)
    with pytest.raises(Exception, match="2D iterator is applied to a 1D track dense_track"):
        pm.giterator_intervals("dense_track", s2, iterator=(100000, 100000))
    assert len(pm.giterator_intervals("dense_track", sa, iterator=100)) == 30
    assert len(pm.giterator_intervals("rects_track", s2, iterator=(50000, 50000))) == 16   # R


def test_giterator_intervals_of_an_empty_scope_relative():
    for expr in ("dense_track", None):
        r = pm.giterator_intervals(expr, EMPTY, iterator=100, interval_relative=True)
        # R: no row, with intervalID
        assert list(r.columns) == ["chrom", "start", "end", "intervalID"] and len(r) == 0
        assert r["intervalID"].dtype == np.int64
    assert pm.giterator_intervals("dense_track", EMPTY, iterator=100) is None


# ---------------------------------------------------------------- Dense tracks of different bin sizes

def test_dense_track_with_a_vtrack_of_another_bin_size_is_refused():
    iv = pm.gintervals("chr1", 0, 5000)
    match = "different bin sizes"
    with _tracks("r4_x", "r4_d37"):
        pm.gtrack_create("r4_d37", "", "dense_track", iterator=37)
        _pymisha.pm_dbreload()
        with _vtracks(("r4_v37", "r4_d37", "max"), ("r4_vd", "dense_track", "avg")):
            _refused_and_iterated(iv, match)


def _refused_and_iterated(iv, match):
    with pytest.raises(Exception, match=match):
        pm.gscreen("dense_track + r4_v37 > 0", iv)
    for e in ("r4_d37 + r4_vd", "dense_track + r4_v37"):
        with pytest.raises(Exception, match=match):
            pm.gtrack_create("r4_x", "d", e)
        with pytest.raises(Exception, match=match):
            pm.gtrack_smooth("r4_x", "d", e, 500)
    assert pm.gscreen("dense_track + r4_v37 > 0", iv, iterator=50) is not None


# ---------------------------------------------------------------- arguments

def test_unknown_keyword_arguments_are_refused():
    iv = pm.gintervals("chr1", 0, 1000)
    calls = [lambda: pm.gextract("dense_track", iv, iteratr=50), lambda: pm.gscreen("dense_track > 0", iv, bnd=1),
             lambda: pm.gsummary("dense_track", iv, iteratr=50), lambda: pm.gquantiles("dense_track", 0.5, iv, x=1),
             lambda: pm.gdist("dense_track", BREAKS, intervals=iv, x=1),
             lambda: pm.glookup([1, 2], "dense_track", [0, 0.1, 1], intervals=iv, x=1),
             lambda: pm.gpartition("dense_track", BREAKS, iv, x=1),
             lambda: pm.gintervals_summary("dense_track", iv, x=1),
             lambda: pm.gintervals_quantiles("dense_track", 0.5, iv, x=1),
             lambda: pm.gbins_summary("dense_track", BREAKS, expr="dense_track", intervals=iv, x=1),
             lambda: pm.gbins_quantiles("dense_track", BREAKS, expr="dense_track", intervals=iv, x=1)]
    for f in calls:
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            f()
    # the deliberate aliases and options are kept
    pm.gquantiles("dense_track", intervals=iv, percentile=0.3)
    pm.gsummary("dense_track", iv, progress=False, progress_desc="x")


@pytest.mark.parametrize("path", PATHS)
def test_scopes_that_cannot_be_one(path):
    kw = {"vars": {"zz": 0}} if path == "b" else ({"device": DEVICE[path]} if path in DEVICE else {})
    z = " + zz" if path == "b" else ""
    for sc, match in ((pd.DataFrame(), "Invalid format of intervals argument"),
                      (pd.DataFrame(index=[0, 1]), "Invalid format of intervals argument"),
                      ("r4_no_such_set", "Intervals set 'r4_no_such_set' does not exist")):
        for f in (lambda: pm.gextract("dense_track" + z, sc, **kw), lambda: pm.gsummary("dense_track" + z, sc, **kw),
                  lambda: pm.gquantiles("dense_track" + z, 0.5, sc, **kw),
                  lambda: pm.gdist("dense_track" + z, BREAKS, intervals=sc, **kw),
                  lambda: pm.gscreen("dense_track" + z + " > 0", sc, **kw)):
            with pytest.raises(Exception, match=match):
                f()


def test_giterator_intervals_relative_bins_do_not_check_the_expression():
    sa = pm.gintervals(["chr1", "chr2"], [1000, 0], [3000, 1000])
    # R: 30 bins, the expression is not scanned
    for e in ("nosuch_track + 1", "rects_track"):
        assert len(pm.giterator_intervals(e, sa, iterator=100, interval_relative=True)) == 30


def test_gbins_take_a_vtrack_as_its_source_track_for_the_implicit_iterator():
    sc = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2", "chr1"], "start": [5000, 0, 100, 2000],
                       "end": [9000, 3000, 2000, 2050]})
    B = [0, 0.1, 0.5, 10]
    with _vtracks(("r4_vd", "dense_track", "avg", -100, 100), ("r4_vs", "sparse_track", "max")):
        # R: tracks in different formats
        for b, e in (("sparse_track", "r4_vd"), ("dense_track", "r4_vs"), ("r4_vs", "r4_vd"),
                     ("dense_track", "r4_vs + dense_track")):
            for f in (pm.gbins_summary, pm.gbins_quantiles):
                with pytest.raises(Exception, match="different formats"):
                    f(b, B, expr=e, intervals=sc)
        # R: accepted
        for b, e in (("r4_vd", "dense_track"), ("r4_vs", "sparse_track")):
            pm.gbins_summary(b, B, expr=e, intervals=sc)
