"""Every public function that takes a track expression validates it (pymisha._safe_eval) before it is
evaluated: the C++ scan validates each expression it compiles, whichever function passed it, so
an unsafe expression is refused with the ValueError gextract raises, and the usual expressions
give the values they gave before."""
import contextlib
import inspect
import math  # noqa: F401 - named in expressions
import os
import sys
import tempfile
from pathlib import Path

import _pymisha
import numpy as np
import pandas as pd
import pytest

import pymisha as pm
import pymisha._safe_eval as safe_eval

I1 = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 0], "end": [20000, 20000]})
I2D = pd.DataFrame({"chrom1": ["chr1"], "start1": [0], "end1": [500000], "chrom2": ["chr1"], "start2": [0],
                    "end2": [500000]})
CHR1 = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [500000]})
LOCUS = pd.DataFrame({"chrom": ["chr1"], "start": [5000], "end": [5001]})
BR = [-1e9, 0.1, 0.3, 1e9]
K = 2.5     # a module variable named in expressions


def _rm(name):
    if pm.gtrack_exists(name):
        pm.gtrack_rm(name, force=True)


def _track_files(name):
    """The bytes of the files of track *name* (its attributes, which hold the date, aside), which
    is then removed."""
    path = Path(_pymisha.pm_track_path(name))
    files = {f.name: f.read_bytes() for f in sorted(path.iterdir()) if f.is_file() and f.name != ".attributes"}
    _rm(name)
    return files


def _create(e):
    _rm("ev_create")
    pm.gtrack_create("ev_create", "", e, iterator=100)
    return _track_files("ev_create")


def _modify(e):
    _rm("ev_modify")
    pm.gtrack_create("ev_modify", "", "dense_track", iterator=50)
    pm.gtrack_modify("ev_modify", e, I1)
    return _track_files("ev_modify")


def _smooth(e):
    _rm("ev_smooth")
    pm.gtrack_smooth("ev_smooth", "", e, 500, iterator=100)
    return _track_files("ev_smooth")


def _lookup(e):
    _rm("ev_lookup")
    pm.gtrack_lookup("ev_lookup", "", np.arange(3.0), e, BR, iterator=100)
    return _track_files("ev_lookup")


def _sample(e):
    np.random.seed(60427)
    return pm.gsample(e, 20, I1, iterator=100)


def _npy(e):
    with tempfile.TemporaryDirectory() as d:
        out = pm.gextract_to_npy(e, 100, os.path.join(d, "x"), I1)
        # over NFS the lock file, removed while it is open, is a .nfs* for a moment after the call
        return {f: (Path(out) / f).read_bytes() for f in sorted(os.listdir(out)) if not f.startswith(".nfs")}


def _npy_2d(e):
    with tempfile.TemporaryDirectory() as d:
        out = pm.gextract_2d_to_npy(e, 10000, 5, os.path.join(d, "x"), CHR1)
        return {f: (Path(out) / f).read_bytes() for f in sorted(os.listdir(out)) if f.endswith(".npy")}


def _torch(e):
    pytest.importorskip("torch")
    return {k: np.asarray(v) for k, v in pm.gextract_torch(e, I1, iterator=100).items()}


def _synth(e):
    return pm.gsynth_train({"expr": e, "breaks": BR}, intervals=I1, iterator=200, k=2).model_data["counts"]


# name -> a call of the function with the expression; each 1D expression below is valid for each
CALLS_1D = {
    "gextract": lambda e: pm.gextract(e, I1, iterator=100),
    "gextract(vars=)": lambda e: pm.gextract(e, I1, iterator=100, vars={"K": K, "k": 2.5}),
    "gextract_matrix": lambda e: pm.gextract_matrix(e, I1, iterator=100),
    "gextract_to_npy": _npy,
    "gextract_torch": _torch,
    "gextract_windows": lambda e: pm.gextract_windows(LOCUS, tracks=e, width=500, binsize=50).y,
    "gsummary": lambda e: pm.gsummary(e, I1, iterator=100),
    "gquantiles": lambda e: pm.gquantiles(e, [0.2, 0.5], I1, iterator=100),
    "gdist": lambda e: pm.gdist(e, BR, intervals=I1, iterator=100),
    "gcor": lambda e: pm.gcor(e, "dense_track", intervals=I1, iterator=100),
    "gcor(expr2)": lambda e: pm.gcor("dense_track", e, intervals=I1, iterator=100),
    "gsample": _sample,
    "gpartition": lambda e: pm.gpartition(e, BR, I1, iterator=100),
    "glookup": lambda e: pm.glookup(np.arange(3.0), e, BR, intervals=I1, iterator=100),
    "gbins_summary": lambda e: pm.gbins_summary("dense_track", BR, expr=e, intervals=I1, iterator=100),
    "gbins_summary(bins)": lambda e: pm.gbins_summary(e, BR, expr="dense_track", intervals=I1, iterator=100),
    "gbins_quantiles": lambda e: pm.gbins_quantiles("dense_track", BR, expr=e, percentiles=[0.5], intervals=I1,
                                                    iterator=100),
    "gintervals_summary": lambda e: pm.gintervals_summary(e, I1, iterator=100),
    "gintervals_quantiles": lambda e: pm.gintervals_quantiles(e, [0.5], I1, iterator=100),
    "gintervals_mapply": lambda e: pm.gintervals_mapply(np.nanmax, e, intervals=I1, iterator=100),
    "giterator_intervals": lambda e: pm.giterator_intervals(e, I1, iterator=100),
    "gsegment": lambda e: pm.gsegment(e, 1000, 0.05, intervals=I1, iterator=100),
    "gwilcox": lambda e: pm.gwilcox(e, 1000, 5000, maxpval=0.05, intervals=I1, iterator=100),
    "gtrack_create": _create,
    "gtrack_modify": _modify,
    "gtrack_smooth": _smooth,
    "gtrack_lookup": _lookup,
    "gsynth_train": _synth,
}
CALLS_LOGICAL = {
    "gscreen": lambda e: pm.gscreen(e, I1, iterator=100),
    "gscreen(vars=)": lambda e: pm.gscreen(e, I1, iterator=100, vars={"K": K, "k": 2.5}),
}
CALLS_2D = {
    "gextract 2D": lambda e: pm.gextract(e, I2D),
    "gsummary 2D": lambda e: pm.gsummary(e, I2D),
    "giterator_intervals_2d": lambda e: list(pm.giterator_intervals_2d(e, I2D, iterator="rects_track")),
    "gcis_decay": lambda e: pm.gcis_decay(e, [0, 1000, 100000], CHR1, CHR1, I2D),
    "gextract_2d_to_npy": _npy_2d,
    "gextract_matrix 2D": lambda e: pm.gextract_matrix(e, I2D, iterator=(50000, 50000)),
}


def _create_on_device(e):
    _rm("ev_create")
    pm.gtrack_create("ev_create", "", e, iterator=100, device="cpu")
    return _track_files("ev_create")


# the functions with device=, on torch's CPU
DEVICE_CALLS = {
    "gextract": lambda e: pm.gextract(e, I1, iterator=100, device="cpu"),
    "gextract_matrix": lambda e: pm.gextract_matrix(e, I1, iterator=100, device="cpu"),
    "gextract_windows": lambda e: pm.gextract_windows(LOCUS, tracks=e, width=500, binsize=50, device="cpu").y,
    "gsummary": lambda e: pm.gsummary(e, I1, iterator=100, device="cpu"),
    "gquantiles": lambda e: pm.gquantiles(e, [0.2, 0.5], I1, iterator=100, device="cpu"),
    "gdist": lambda e: pm.gdist(e, BR, intervals=I1, iterator=100, device="cpu"),
    "gcor": lambda e: pm.gcor(e, "dense_track", intervals=I1, iterator=100, device="cpu"),
    "glookup": lambda e: pm.glookup(np.arange(3.0), e, BR, intervals=I1, iterator=100, device="cpu"),
    "gpartition": lambda e: pm.gpartition(e, BR, I1, iterator=100, device="cpu"),
    "gtrack_create": _create_on_device,
    "gscreen": lambda e: pm.gscreen(e, I1, iterator=100, device="cpu"),
}


@pytest.fixture(scope="module", autouse=True)
def _vtrack():
    pm.gvtrack_create("ev_ws", "dense_track", func="weighted.sum")
    pm.gvtrack_create("ev_kmer", None, func="kmer.count", kmer="CG", strand=1)
    yield
    pm.gvtrack_rm("ev_ws")
    pm.gvtrack_rm("ev_kmer")
    for t in ("ev_create", "ev_modify", "ev_smooth", "ev_lookup"):
        _rm(t)


def _payload(marker, tail):
    return f"__import__('pathlib').Path({str(marker)!r}).touch() or {tail}"


def _refused_as_by_gextract(e, call, scope=I1):
    refusal = "^(Unsafe expression|Track (no_such_name|__name__|__builtins__) does not exist)"
    with pytest.raises(ValueError, match=refusal) as want:
        pm.gextract(e, scope, iterator=100 if scope is I1 else None)
    with pytest.raises(ValueError) as got:
        call(e)
    assert type(got.value) is ValueError
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("name", list(CALLS_1D) + ["gextract_variants"])
def test_payload_refused_by_every_1d_function(name, tmp_path):
    marker = tmp_path / "marker"
    call = CALLS_1D.get(name) or (lambda e: pm.gextract_variants(e, I1, iterator=100))
    _refused_as_by_gextract(_payload(marker, "dense_track"), call)
    assert not marker.exists()


@pytest.mark.parametrize("name", list(CALLS_LOGICAL))
def test_payload_refused_by_gscreen(name, tmp_path):
    marker = tmp_path / "marker"
    _refused_as_by_gextract(_payload(marker, "dense_track > 0.2"), CALLS_LOGICAL[name])
    assert not marker.exists()


@pytest.mark.parametrize("name", list(CALLS_2D))
def test_payload_refused_by_every_2d_function(name, tmp_path):
    marker = tmp_path / "marker"
    _refused_as_by_gextract(_payload(marker, "rects_track"), CALLS_2D[name], scope=I2D)
    assert not marker.exists()


@pytest.mark.parametrize("name", list(DEVICE_CALLS))
def test_payload_refused_with_device(name, tmp_path):
    pytest.importorskip("torch")
    marker = tmp_path / "marker"
    tail = "dense_track > 0.2" if name == "gscreen" else "dense_track"
    _refused_as_by_gextract(_payload(marker, tail), DEVICE_CALLS[name])
    assert not marker.exists()


@pytest.mark.parametrize("name", ["gtrack_export_bedgraph", "gtrack_export_bigwig"])
def test_payload_refused_by_the_exports(name, tmp_path):
    marker = tmp_path / "marker"
    out = str(tmp_path / "out")
    _refused_as_by_gextract(_payload(marker, "dense_track"), lambda e: getattr(pm, name)(e, out, I1, iterator=100))
    assert not marker.exists()


def test_every_function_taking_an_expression_is_probed():
    probed = {n.split("(")[0].split(" ")[0] for n in [*CALLS_1D, *CALLS_LOGICAL, *CALLS_2D]}
    probed |= {"gextract_variants", "gtrack_export_bedgraph", "gtrack_export_bigwig"}
    public = [getattr(pm, n) for n in dir(pm) if not n.startswith("_") and inspect.isfunction(getattr(pm, n))]
    takes = {f.__name__ for f in public if {"expr", "exprs"} & set(inspect.signature(f).parameters)}
    # an expression in *args, a dict of dim_specs, tracks= or track=
    takes |= {"gdist", "glookup", "gtrack_lookup", "gsynth_train", "gextract_windows", "gtrack_export_bedgraph",
              "gtrack_export_bigwig"}
    assert len(takes) > 30
    assert takes <= probed, takes - probed


EXPRS = [
    "dense_track",
    "dense_track * 2",
    "dense_track * K",                     # a variable of the caller
    "np.log2(dense_track + 1)",
    "np.log1p(np.maximum(dense_track, 0))",
    "np.nan_to_num(dense_track)",
    "np.clip(dense_track, 0.1, 0.4)",
    "abs(dense_track - 0.5)",
    "-dense_track ** 2 + 1",
    "np.where(dense_track > 0.2, dense_track, 0)",
    # tgseq2f's column expressions: np.where(np.isnan(<transform>), <fill>, <transform>)
    "np.where(np.isnan(ev_ws / 32), 0.0, ev_ws / 32)",
    "np.where(np.isnan(2 * ev_ws / 160), -1.0, 2 * ev_ws / 160)",
    "dense_track + sparse_track",
    "START / 1e6 + dense_track",
]
LOGICAL = [
    "dense_track > 0.2",
    "dense_track > 0.2 & dense_track < 0.5",
    "np.isnan(sparse_track) | (sparse_track > 0.5)",
    "dense_track * K > 0.5",
    "ev_ws > 1",
]


def _same(a, b):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    elif isinstance(a, pd.Series):
        pd.testing.assert_series_equal(a, b)
    elif isinstance(a, dict):
        assert list(a) == list(b)
        for k in a:
            _same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same(x, y)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    else:
        assert a == b or (a is None and b is None)


def _same_values(a, b):
    """_same, whatever the names of the columns (gextract names them after the expressions)."""
    if isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same_values(x, y)
        return
    if isinstance(a, pd.DataFrame):
        a, b = a.set_axis(range(a.shape[1]), axis=1), b.set_axis(range(b.shape[1]), axis=1)
    elif isinstance(a, pd.Series):
        a, b = a.rename(None), b.rename(None)
    _same(a, b)


def _unchecked(monkeypatch, call, e):
    """The value of call(e) with the C++ scan's validation off: the path as it was before it."""
    with monkeypatch.context() as m:
        m.setattr(safe_eval, "_validate_scan_expression", lambda *a: None)
        return call(e)


# what some functions do not take: a sparse track's intervals are no iterator of gsegment, gwilcox,
# gtrack_modify and gtrack_smooth; gsegment and gwilcox take no virtual track; gcor and the torch
# path see no variable of the caller
NOT_TAKEN = {"gsegment": ("sparse_track", "ev_ws"), "gwilcox": ("sparse_track", "ev_ws"),
             "gtrack_modify": ("sparse_track",), "gtrack_smooth": ("sparse_track",), "gcor": ("K",),
             "gcor(expr2)": ("K",), "gextract_torch": ("K",)}


@pytest.mark.parametrize("name", list(CALLS_1D))
def test_usual_expressions_give_the_values_they_gave(name, monkeypatch):
    call = CALLS_1D[name]
    for e in EXPRS:
        if any(n in e for n in NOT_TAKEN.get(name, ())):
            continue
        _same(call(e), _unchecked(monkeypatch, call, e))


@pytest.mark.parametrize("name", list(CALLS_LOGICAL))
def test_usual_logical_expressions_give_the_values_they_gave(name, monkeypatch):
    call = CALLS_LOGICAL[name]
    for e in LOGICAL:
        _same(call(e), _unchecked(monkeypatch, call, e))


@pytest.mark.parametrize("name", list(CALLS_2D))
def test_usual_2d_expressions_give_the_values_they_gave(name, monkeypatch):
    call = CALLS_2D[name]
    for e in ("rects_track", "rects_track * 2", "np.log2(rects_track + 1)"):
        _same(call(e), _unchecked(monkeypatch, call, e))


def test_gextract_variants_runs_a_usual_expression(monkeypatch):
    scope = pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [140]})
    for e in ("ev_kmer", "ev_kmer * 2 + 1", "np.log2(ev_kmer + 1)"):
        call = lambda e: pm.gextract_variants(e, scope, iterator=10)  # noqa: E731
        _same(call(e), _unchecked(monkeypatch, call, e))


@pytest.mark.parametrize("name", ["gsample", "gpartition", "glookup", "gcor", "gbins_summary", "gsegment",
                                  "gintervals_summary", "gintervals_quantiles", "gtrack_create"])
def test_what_gextract_refuses_the_cpp_path_refuses(name):
    """A call of a function of the caller (R's user functions), a builtin outside abs, min, max,
    round, float, int and bool, an attribute of an object, a lambda, a comprehension, a name of
    the form __x__ and an unknown name: refused as gextract refuses them."""
    call = CALLS_1D[name]

    def f(x):
        return x

    obj = pd.Series([1.0])
    assert f and len(obj)
    for e in ("f(dense_track)", "dense_track + len([1])", "open('x') or dense_track", "dense_track * obj.iloc[0]",
              "(lambda: dense_track)()", "dense_track + [x for x in [1]][0]", "__name__ is None or dense_track",
              "__builtins__ is None or dense_track", "dense_track + no_such_name"):
        _refused_as_by_gextract(e, call)


def test_builtins_of_a_module_frame_do_not_reach_exec(tmp_path):
    # a test module's __builtins__ is a dict: __builtins__['exec'] would run any code (gextract's
    # and gsummary's case is in test_security_robustness.py)
    marker = tmp_path / "marker"
    code = f"__import__('pathlib').Path({str(marker)!r}).touch()"
    e = (f"np.apply_along_axis(np.frompyfunc(__builtins__['exec'], 1, 1), 0, np.array([{code!r}])) is None "
         "or dense_track")
    for call in (CALLS_1D["gsample"], CALLS_1D["gintervals_quantiles"], CALLS_1D["gtrack_create"]):
        with pytest.raises(ValueError, match="^Unsafe expression"):
            call(e)
        with pytest.raises(ValueError, match=r"Track __builtins__ does not exist"):
            call("__builtins__ is None or dense_track")
    assert not marker.exists()


def test_vars_are_seen_where_the_scan_only_chooses_the_iterator():
    # an empty scope and no iterator: gextract asks the C++ scan for the iterator of an expression
    # that names a variable of vars only
    empty = CHR1.iloc[:0]
    assert "only_in_vars" not in globals()
    assert pm.gextract("dense_track * 2", empty) is None
    assert pm.gextract("dense_track * only_in_vars", empty, vars={"only_in_vars": 2}) is None


def test_vars_are_seen_with_device():
    pytest.importorskip("torch")
    ref = pm.gsummary("dense_track * 2", I1, device="cpu")
    pd.testing.assert_series_equal(pm.gsummary("dense_track * only_in_vars", I1, device="cpu",
                                               vars={"only_in_vars": 2}), ref)


def test_gcor_sees_no_variable_of_the_caller():
    k = 2.5
    assert k
    with pytest.raises(ValueError, match="^Track k does not exist, .* in expression 'dense_track \\* k'"):
        pm.gcor("dense_track * k", "sparse_track", intervals=I1, iterator=100)
    with pytest.raises(ValueError, match="^Track k does not exist, .* in expression 'dense_track \\* k'"):
        pm.gcor("sparse_track", "dense_track * k", intervals=I1, iterator=100)


def test_a_refused_expression_leaves_no_error_behind():
    with pytest.raises(ValueError, match="^Track no_such_name does not exist"):
        pm.gsample("dense_track + no_such_name", 5, I1, iterator=100)
    # the next error of a C++ call is its own
    with pytest.raises(_pymisha.error, match="Cannot implicitly determine iterator policy"):
        pm.gsample("dense_track + sparse_track", 5, I1)
    np.random.seed(60427)
    assert len(pm.gsample("dense_track", 5, I1, iterator=100)) == 5


def test_a_syntax_error_is_reported_as_before():
    with pytest.raises(_pymisha.error, match="^Error while compiling expression 'dense_track \\+'"):
        pm.gsample("dense_track +", 5, I1, iterator=100)


def test_tracks_named_as_builtins_pass(monkeypatch):
    # a track or virtual track named as a builtin is a name the scan defines
    try:
        for t in ("input", "open"):
            _rm(t)
            pm.gtrack_create(t, "", "dense_track * 2", iterator=50)
        pm.gvtrack_create("len", "dense_track", "avg")
        for name in ("gsample", "gintervals_quantiles", "gpartition", "gtrack_create"):
            call = CALLS_1D[name]
            for e in ("input + 1", "input * open", "np.maximum(open, len)"):
                _same(call(e), _unchecked(monkeypatch, call, e))
    finally:
        for t in ("input", "open"):
            _rm(t)
        pm.gvtrack_rm("len")


# ------------------------------------------------ numpy functions that call a function they are given

_TOUCHED = []      # the marker file a payload creates


def touch(*a):
    """A function of the caller that an expression must not get numpy to call."""
    Path(_TOUCHED[0]).touch()
    return a[0] if a else None


class _TouchIter:
    def __iter__(self):
        Path(_TOUCHED[0]).touch()
        return iter([1.0])


touch_iter = _TouchIter()

NUMPY_PAYLOADS = {
    "apply_along_axis": "np.apply_along_axis(touch, 0, dense_track)",
    "apply_over_axes": "np.apply_over_axes(touch, dense_track, [0])",
    "piecewise": "np.piecewise(dense_track, [dense_track > -1], [touch])",
    "fromfunction": "np.fromfunction(touch, (2,))",
    "mask_indices": "np.mask_indices(2, touch)",
    "chebinterpolate": "np.polynomial.chebyshev.chebinterpolate(touch, 2)",
    "array2string": "np.array2string(np.array([1.0]), formatter={'float_kind': touch})",
    "fromiter": "np.fromiter(touch_iter, float)",
    "ma.apply_along_axis": "np.ma.apply_along_axis(touch, 0, dense_track)",
    "ma.apply_over_axes": "np.ma.apply_over_axes(touch, dense_track, [0])",
    "ma.fromfunction": "np.ma.fromfunction(touch, (2,))",
    "vectorize": "np.vectorize(touch)(dense_track)",
    "frompyfunc": "np.frompyfunc(touch, 1, 1)(dense_track)",
    "extobj": "np.divide(dense_track, 0, extobj=[8192, 3, touch])",     # numpy 1.x calls touch
    "**extobj": "np.divide(dense_track, 0, **{'extobj': [8192, 3, touch]})",
}
PAYLOAD_PATHS = {
    "gextract": lambda e: pm.gextract(e, I1, iterator=100),
    "gextract(vars=)": lambda e: pm.gextract(e, I1, iterator=100, vars={"touch": touch, "touch_iter": touch_iter}),
    "gsample": _sample,
    "gtrack_create": _create,
    "gsummary(device=)": lambda e: pm.gsummary(e, I1, iterator=100, device="cpu"),
}


@pytest.mark.parametrize("path", list(PAYLOAD_PATHS))
@pytest.mark.parametrize("name", list(NUMPY_PAYLOADS))
def test_numpy_function_calling_a_function_is_refused(name, path, tmp_path, monkeypatch):
    if "device" in path:
        pytest.importorskip("torch")
    monkeypatch.setattr(sys.modules[__name__], "_TOUCHED", [tmp_path / "marker"])
    e = f"0 * ({NUMPY_PAYLOADS[name]} is None) + dense_track"
    with pytest.raises(ValueError, match="^Unsafe expression"):
        PAYLOAD_PATHS[path](e)
    assert not (tmp_path / "marker").exists()


@pytest.mark.parametrize("path", ["gextract", "gsample"])
@pytest.mark.parametrize("name", [n for n in NUMPY_PAYLOADS
                                  if "extobj" not in n or np.lib.NumpyVersion(np.__version__) < "2.0.0"])
def test_numpy_payloads_run_without_validation(name, path, tmp_path, monkeypatch):
    # with CONFIG['validate_expressions'] False each payload above calls the function of the caller
    monkeypatch.setattr(sys.modules[__name__], "_TOUCHED", [tmp_path / "marker"])
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    with contextlib.suppress(Exception):
        PAYLOAD_PATHS[path](f"0 * ({NUMPY_PAYLOADS[name]} is None) + dense_track")
    assert (tmp_path / "marker").exists()


def test_private_numpy_modules_are_refused():
    # numpy._core.umath and numpy._core.multiarray, which public modules name um and mu
    for e in ("np.lib.mixins.um.add(dense_track, 0)", "np.ma.core.mu.normalize_axis_index(0, 1) + dense_track"):
        _refused_as_by_gextract(e, CALLS_1D["gsample"])


# ------------------------------------------------ CONFIG['validate_expressions'] False: as R misha

def _sq(x):
    return x * x


class _K:
    k = 3.0


def test_validation_is_on_by_default():
    assert pm.CONFIG["validate_expressions"] is True


def test_validation_option_is_read_at_each_call(tmp_path, monkeypatch):
    e = _payload(tmp_path / "marker", "dense_track")
    with pytest.raises(ValueError, match="^Unsafe expression"):
        pm.gsample(e, 5, I1, iterator=100)
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", "no")
    with pytest.raises(ValueError, match="validate_expressions"):
        pm.gsample(e, 5, I1, iterator=100)
    assert not (tmp_path / "marker").exists()
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    for call in (CALLS_1D["gextract"], CALLS_1D["gsample"]):      # R runs any code
        (tmp_path / "marker").unlink(missing_ok=True)
        call(e)
        assert (tmp_path / "marker").exists()


# what the expressions with a function, a module, an attribute, a lambda, a comprehension or a
# builtin give, in Python's own terms
OFF_EXPRS = {
    "_sq(dense_track)": "dense_track * dense_track",
    "math.sqrt(4) * dense_track": "2.0 * dense_track",
    "dense_track * _K.k": "dense_track * 3.0",
    "(lambda: K)() * dense_track": "2.5 * dense_track",
    "(lambda: dense_track)() * 2": "dense_track * 2",
    "[x * 2 for x in [dense_track]][0]": "dense_track * 2",
    "len([1, 2]) * dense_track": "2 * dense_track",
}
# what CONFIG['validate_expressions'] False does not change: gcor (and giterator_intervals_2d) see
# no variable of their caller, the torch path evaluates only what the validation allows,
# gextract_to_npy, gextract_2d_to_npy and gextract_matrix of 2D intervals take element-wise expressions only
OFF_NOT = {"gcor": ("_sq", "math", "_K", "K)"), "gcor(expr2)": ("_sq", "math", "_K", "K)"),
           "gextract_torch": tuple(OFF_EXPRS), "gextract_to_npy": tuple(OFF_EXPRS),
           "gextract_2d_to_npy": tuple(OFF_EXPRS), "gextract_matrix 2D": tuple(OFF_EXPRS),
           "giterator_intervals_2d": ("_sq", "math", "_K", "K)")}


@pytest.mark.parametrize("name", list(CALLS_1D))
def test_validation_off_evaluates_what_python_accepts(name, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    call = CALLS_1D[name]
    for e, ref in OFF_EXPRS.items():
        if any(n in e for n in OFF_NOT.get(name, ())):
            continue
        _same_values(call(e), call(ref))


@pytest.mark.parametrize("name", list(CALLS_LOGICAL) + list(CALLS_2D))
def test_validation_off_evaluates_what_python_accepts_2d_and_logical(name, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    call = {**CALLS_LOGICAL, **CALLS_2D}[name]
    track, cmp = ("rects_track", "") if name in CALLS_2D else ("dense_track", " > 0.2")
    for e, ref in OFF_EXPRS.items():
        if any(n in e for n in OFF_NOT.get(name, ())):
            continue
        _same_values(call(e.replace("dense_track", track) + cmp), call(ref.replace("dense_track", track) + cmp))


def test_validation_off_names_from_the_frame_and_vars(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    f = _sq
    w = 2.0
    assert f and w
    for e, ref in (("f(dense_track) * w", "dense_track * dense_track * 2.0"), ("(lambda: w)() * dense_track",
                                                                               "2.0 * dense_track")):
        _same_values(pm.gextract(e, I1, iterator=100), pm.gextract(ref, I1, iterator=100))
        _same_values(pm.gintervals_quantiles(e, [0.5], I1, iterator=100),
                     pm.gintervals_quantiles(ref, [0.5], I1, iterator=100))
        np.random.seed(60427)
        got = pm.gsample(e, 20, I1, iterator=100)
        np.random.seed(60427)
        _same(got, pm.gsample(ref, 20, I1, iterator=100))
        # vars=: names the caller's frame does not have
        e2 = e.replace("f(", "g(").replace("w", "v")
        for fn in (pm.gextract, pm.gsummary, pm.gscreen):
            cmp = " > 0.2" if fn is pm.gscreen else ""
            _same_values(fn(e2 + cmp, I1, iterator=100, vars={"g": _sq, "v": 2.0}), fn(ref + cmp, I1, iterator=100))
        _same_values(pm.gquantiles(e2, [0.5], I1, iterator=100, vars={"g": _sq, "v": 2.0}),
                     pm.gquantiles(ref, [0.5], I1, iterator=100))


def test_validation_off_does_not_reach_what_a_path_cannot_evaluate(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    with pytest.raises(Exception, match="'_sq' is not defined"):     # gcor sees no variable, as in R
        pm.gcor("_sq(dense_track)", "dense_track", intervals=I1, iterator=100)
    with pytest.raises(ValueError, match="requires element-wise expressions"):
        CALLS_1D["gextract_to_npy"]("_sq(dense_track)")
    with pytest.raises(NameError, match="'_sq' is not defined"):     # nor does giterator_intervals_2d
        CALLS_2D["giterator_intervals_2d"]("_sq(rects_track)")
    pytest.importorskip("torch")      # torch evaluates numpy's functions and number variables only
    with pytest.raises(ValueError, match="^Unsafe expression"):
        pm.gsummary("len([1]) * dense_track", I1, iterator=100, device="cpu")
    with pytest.raises(NotImplementedError, match="only numbers"):
        pm.gsummary("_sq(dense_track)", I1, iterator=100, device="cpu", vars={"_sq": _sq})


def test_validation_off_in_forked_workers(monkeypatch):
    # gextract's track-parallel workers scan in forked processes, which read the option they inherit
    from pymisha import extract

    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    forked = []
    orig = extract._parallel_extract_tracks

    def spy(*a, **k):
        r = orig(*a, **k)
        forked.append(r is not None)
        return r

    monkeypatch.setattr(extract, "_parallel_extract_tracks", spy)
    exprs = ["len([1]) * dense_track", "len([1, 2]) * dense_track"]
    with pm.gwith_config(multitasking=True, multitasking_strategy="tracks", max_processes=4):
        got = pm.gextract(exprs, I1, iterator=100, colnames=["a", "b"])
    assert forked == [True]
    ref = pm.gextract(["1 * dense_track", "2 * dense_track"], I1, iterator=100, colnames=["a", "b"])
    _same(got, ref)
