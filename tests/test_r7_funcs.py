"""Regressions from the seventh review of the query functions: an expression names the variables
of the user's calling frame on the path each function takes (and calls of its functions, its
modules and attributes, which are refused on every path unless CONFIG['validate_expressions'] is
False); gsample over an overlapping scope and NaN values; the overlap check of a 2D scope; a
virtual track with a dimension projection next to a 2D track. R misha is the reference."""
import math  # noqa: F401 - named in expressions
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest
from numpy import log2  # noqa: F401 - named in expressions

import pymisha as pm

I1 = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [1000, 5000], "end": [9000, 30000]})
I2 = pd.DataFrame({"chrom1": ["chr1"], "start1": [0], "end1": [200000], "chrom2": ["chr1"], "start2": [0],
                   "end2": [200000]})
S_OVL = pd.DataFrame({"chrom": ["chr1"] * 3, "start": [1000, 1500, 3000], "end": [2000, 2500, 3100]})
BR = [-1e9, 0, 0.2, 0.5, 1e9]
IMPLICIT = "Cannot implicitly determine iterator policy"
R7_ZERO = 0.0   # a module variable


class _K:
    k = 3.0


_OBJ = _K()


def _sq(x):
    return x * x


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


def _sample(x, k=5, sc=I1, it=1000, zq=0.0):
    np.random.seed(60427)
    return pm.gsample(x, k, sc, iterator=it)


CALLS = {
    "gintervals_summary": lambda e, zq=0.0: pm.gintervals_summary(e, I1, iterator=1000),
    "gintervals_quantiles": lambda e, zq=0.0: pm.gintervals_quantiles(e, [0.2, 0.5], I1, iterator=1000),
    "glookup": lambda e, zq=0.0: pm.glookup(np.arange(4.0), e, BR, intervals=I1, iterator=1000),
    "gpartition": lambda e, zq=0.0: pm.gpartition(e, BR, I1, iterator=1000),
    "gsample": _sample,
    "gbins_summary": lambda e, zq=0.0: pm.gbins_summary(e, BR, expr="dense_track", intervals=I1, iterator=1000),
    "gbins_quantiles": lambda e, zq=0.0: pm.gbins_quantiles("dense_track", BR, expr=e, percentiles=[0.5],
                                                             intervals=I1, iterator=1000),
}


def _values(r):
    if isinstance(r, pd.DataFrame):
        r = r.select_dtypes("number")
    return np.asarray(r, dtype=float)


@pytest.mark.parametrize("fn", list(CALLS))
def test_callers_functions_modules_and_attributes(fn, monkeypatch):
    """With CONFIG['validate_expressions'] False these evaluate on the C++ path, in the namespace of
    the caller (R: user functions and $)."""
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    call = CALLS[fn]
    for e, ref in (("_sq(dense_track)", "dense_track * dense_track"),
                   ("log2(dense_track + 1)", "np.log2(dense_track + 1)"),
                   ("math.sqrt(4) * dense_track", "2.0 * dense_track"),
                   ("dense_track * _OBJ.k", "dense_track * 3.0"),
                   ("dense_track * _K.k", "dense_track * 3.0")):
        np.testing.assert_array_equal(_values(call(e)), _values(call(ref)), err_msg=e)


@pytest.mark.parametrize("fn", list(CALLS))
def test_callers_functions_modules_and_attributes_are_refused(fn):
    """The C++ path refuses them as gextract does (R evaluates user functions and $)."""
    call = CALLS[fn]
    for e in ("_sq(dense_track)", "log2(dense_track + 1)", "math.sqrt(4) * dense_track",
              "dense_track * _OBJ.k", "dense_track * _K.k"):
        with pytest.raises(ValueError, match="^Unsafe expression") as want:
            pm.gextract(e, I1, iterator=1000)
        with pytest.raises(ValueError) as got:
            call(e)
        assert str(got.value) == str(want.value), e


@pytest.mark.parametrize("fn", list(CALLS))
def test_callers_local_variable_on_the_cpp_path(fn):
    call = CALLS[fn]
    # zq = 0.0, a local variable of each call's frame: the same values, and for gsample the same
    # sample stream, as without the variable
    np.testing.assert_array_equal(_values(call("dense_track + zq")), _values(call("dense_track")))
    np.testing.assert_array_equal(_values(call("dense_track + R7_ZERO")), _values(call("dense_track")))


@pytest.mark.parametrize("fn", list(CALLS))
def test_cpp_path_never_sees_pymishas_variables(fn):
    """R: not found. Each is a local variable of one of the functions."""
    call = CALLS[fn]
    for name in ("n", "expr", "percentiles", "breaks", "intervals", "iterator", "include_lowest", "i"):
        with pytest.raises(Exception, match=f"Track {name} does not exist"):
            call(f"dense_track * 0 + {name}")


def test_gcor_cpp_path_sees_no_variable():
    w = 3.0
    assert w
    # R: object not found, as on gcor's other paths
    for e in ("dense_track * w", "dense_track * R7_ZERO", "_sq(dense_track)"):
        with pytest.raises(Exception, match=e.split("*")[-1].strip().split("(")[0]):
            pm.gcor(e, "sparse_track", intervals=I1, iterator=100)


# ---------------------------------------------------------------- gsample

def test_gsample_merges_an_overlapping_scope():
    with _vtracks(("vd", "dense_track", "avg")):
        for e in ("dense_track", "dense_track + R7_ZERO", "vd", "dense_track * 1"):
            # R: 32 and 16 values
            assert len(pm.gsample(e, 10**6, S_OVL)) == 32, e
            assert len(pm.gsample(e, 10**6, S_OVL, iterator=100)) == 16, e
        np.testing.assert_array_equal(_sample("dense_track + R7_ZERO", sc=S_OVL, it=None),
                                      _sample("dense_track", sc=S_OVL, it=None))


def test_gsample_samples_nan_values():
    s1 = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 1000], "end": [60000, 50000]})
    s2 = pd.DataFrame({"chrom1": ["chr1"], "start1": [0], "end1": [100000], "chrom2": ["chr1"], "start2": [0],
                       "end2": [100000]})
    with _vtracks(("vs", "sparse_track", "avg")):
        # R: (number of values, number of NaN)
        for e, scope, it, want in (("sparse_track", s1, 100, (1090, 837)), ("vs", s1, 100, (1090, 837)),
                                   ("sparse_track * 1", s1, 1000, (109, 21)),
                                   ("rects_track", s2, (20000, 20000), (25, 18))):
            r = pm.gsample(e, 10**6, scope, iterator=it)
            assert (len(r), int(np.isnan(r).sum())) == want, e


# ---------------------------------------------------------------- the overlap check of a 2D scope

def _rects(*rows):
    return pd.DataFrame([("chr1", a, b, "chr1", c, d) for a, b, c, d in rows],
                        columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2"])


@pytest.mark.parametrize("rows", [
    [(0, 100, 0, 100), (0, 100, 100, 200), (100, 200, 0, 50), (100, 200, 60, 70)],    # columns of a grid
    [(0, 100, 0, 100), (50, 150, 100, 200), (120, 300, 0, 90)],                       # x ranges overlap
    [(400, 500, 0, 10), (0, 100, 0, 100), (200, 300, 5, 6)],                          # unsorted
])
def test_disjoint_2d_scope_with_explicit_iterator(rows):
    scope = _rects(*rows)
    assert pm.gsummary("rects_track", scope, iterator=(50, 50))["Total intervals"] > 0


def test_overlapping_2d_scope_far_apart_in_order_raises():
    # (90, 200, 90, 110) meets (0, 100, 0, 100), not its neighbour (50, 60, 200, 300); R names this pair
    scope = _rects((0, 100, 0, 100), (50, 60, 200, 300), (90, 200, 90, 110))
    msg = r"Intervals \(chr1, 90, 200, chr1, 90, 110\) and \(chr1, 0, 100, chr1, 0, 100\) overlap"
    with pytest.raises(Exception, match=msg):
        pm.gextract("rects_track", scope, iterator=(50, 50))


def test_known_disjoint_never_passes_an_overlapping_scope():
    from pymisha import _pymisha

    rng = np.random.default_rng(60427)
    for _ in range(2000):
        n = int(rng.integers(1, 10))
        c1, c2 = rng.integers(0, 2, n), rng.integers(0, 2, n)
        s1, s2 = rng.integers(0, 10, n), rng.integers(0, 10, n)
        e1, e2 = s1 + rng.integers(1, 4, n), s2 + rng.integers(1, 4, n)
        overlap = any(c1[i] == c1[j] and c2[i] == c2[j] and max(s1[i], s1[j]) < min(e1[i], e1[j])
                      and max(s2[i], s2[j]) < min(e2[i], e2[j]) for i in range(n) for j in range(i + 1, n))
        if _pymisha.pm_2d_known_disjoint(c1, s1, e1, c2, s2, e2):
            assert not overlap
    k = np.arange(100)
    g1, g2 = np.repeat(k * 20, 100), np.tile(k * 20, 100)
    assert _pymisha.pm_2d_known_disjoint(*(np.zeros_like(g1), g1, g1 + 10, np.zeros_like(g1), g2, g2 + 10))


def test_track_dims_as_gtrack_info():
    from pymisha.tracks import _track_dims

    for t in pm.gtrack_ls():
        assert _track_dims(t) == pm.gtrack_info(t)["dimensions"], t
    assert _track_dims("no_such_track") == 0


def test_track_dims_of_indexed_tracks_as_gtrack_info(tmp_path):
    import shutil

    from pymisha import _shared
    from pymisha.tracks import _track_dims

    prev = _shared._GROOT
    shutil.copytree(prev, tmp_path / "db")
    try:
        pm.gdb_init(str(tmp_path / "db"))
        for t in ("rects_track", "dense_track"):
            pm.gtrack_convert_to_indexed(t)
            assert pm.gtrack_info(t)["format"] == "indexed"
        assert _track_dims("rects_track") == pm.gtrack_info("rects_track")["dimensions"] == 2
        idx = tmp_path / "db" / "tracks" / "dense_track.track" / "track.idx"
        idx.write_bytes(b"MISHT2D\x00\x01\x00")     # a 2D header that runs out
        for f in (_track_dims, pm.gtrack_info):
            with pytest.raises(Exception, match="Failed to read index header"):
                f("dense_track")
    finally:
        pm.gdb_init(prev)


# ---------------------------------------------------------------- dimension projection with a 2D track

@pytest.mark.parametrize("expr", ["vp + rects_track", "v2 + vp"])
def test_dim_vtrack_with_a_2d_track_and_no_iterator_is_refused(expr):
    with _vtracks(("vp", "dense_track", "avg", 1), ("v2", "rects_track", "area")):
        # R: no implicit iterator
        for f in (lambda: pm.gextract(expr, I2), lambda: pm.gsummary(expr, I2),
                  lambda: pm.gpartition(expr, BR, I2), lambda: pm.gsample(expr, 5, I2),
                  lambda: pm.gintervals_summary(expr, I2)):
            with pytest.raises(Exception, match=IMPLICIT):
                f()
        # with an iterator R accepts it
        assert pm.gextract(expr, I2, iterator=(50000, 50000)) is not None


@pytest.mark.parametrize("expr", ["di + rects_track", "v2 + di", "di * 2 + rects_track"])
def test_dim_vtrack_over_intervals_with_a_2d_track_and_no_iterator(expr):
    # R: an intervals source adds no track format, so the 2D track gives the iterator
    feats = pm.gintervals(["chr1", "chr2"], [1000, 5000], [2000, 6000])
    with _vtracks(("di", feats, "distance", 1), ("v2", "rects_track", "area")):
        res = pm.gextract(expr, I2)
        assert res is not None and len(res) == len(pm.gextract("rects_track", I2))


def test_script_top_level_variable(tmp_path):
    """A variable at the top level of a script (__main__): the C++ path of these functions uses it;
    gcor does not (R: object not found)."""
    import os
    import subprocess
    import sys

    from _dbpath import TESTDB_ROOT

    script = tmp_path / "s.py"
    script.write_text(
        "import sys\nimport numpy as np\nimport pymisha as pm\n"
        f"pm.gsetroot({str(TESTDB_ROOT)!r}); pm.CONFIG['progress'] = False\n"
        "I = pm.gintervals(['chr1'], [1000], [9000])\nw = 2.0\n"
        "a = pm.gintervals_summary('dense_track * w', I, iterator=1000)['Sum'].iloc[0]\n"
        "b = pm.gintervals_summary('dense_track * 2.0', I, iterator=1000)['Sum'].iloc[0]\n"
        "assert a == b, (a, b)\n"
        "try:\n    pm.gcor('dense_track * w', 'dense_track', intervals=I, iterator=1000)\n"
        "except Exception as e:\n    assert \"Track w does not exist\" in str(e), e\n"
        "else:\n    sys.exit('gcor saw w')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, timeout=300)
    assert r.returncode == 0, r.stderr + r.stdout
