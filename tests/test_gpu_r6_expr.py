"""Track expressions: numpy names in sets and dicts, numpy's out arguments, scalar powers and
builtins on a torch device; R's & and | in call arguments; checks of the Python path's results."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
import pymisha.variants
from pymisha._safe_eval import _EVAL_BUILTINS, _normalize_logical_precedence, compile_safe_expression
from pymisha.expr import _parse_expr_vars

sys.path.insert(0, os.path.dirname(__file__))
from _dbpath import TESTDB_ROOT  # noqa: E402

IV = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 1000], "end": [3000, 4000]})
_NP_BUILTINS = {"abs": abs, "min": min, "max": max, "round": round, "float": float, "int": int, "bool": bool}


def _devices():
    try:
        import torch
    except ImportError:
        return []
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


DEVICES = _devices()
needs_torch = pytest.mark.skipif(not DEVICES, reason="torch is not installed")


@pytest.fixture(scope="module", params=DEVICES)
def ev(request):
    """(numpy value, device value) of an expression over IV in 50 bp bins: numpy evaluates it on
    gextract's values, the device with Resident.eval(raw=True). numpy=False: the device value."""
    import torch

    from pymisha import _gpu

    pm.gsetroot(str(TESTDB_ROOT))
    tracks = ["dense_track", "sparse_track"]
    base = pm.gextract(tracks, IV, iterator=50, progress=False)
    start, end = base["start"].to_numpy(np.int64), base["end"].to_numpy(np.int64)
    r = _gpu.resident(request.param)
    r.new_call()
    cid = {n: i for i, n in enumerate(r.names)}
    dev = r.device
    c = torch.as_tensor(base["chrom"].astype(str).map(cid).to_numpy(np.int64), device=dev)
    s, e = torch.as_tensor(start, device=dev), torch.as_tensor(end, device=dev)

    def run(expr, numpy=True):
        if not numpy:
            r.new_call()
            return r.eval(expr, c, s, e, raw=True).cpu()
        new, _, _, var_map = _parse_expr_vars(expr, set(tracks), set())
        code = compile_safe_expression(new, set(var_map) | {"START", "END"})
        ns = {"np": np, "numpy": np, "START": start, "END": end, **_NP_BUILTINS}
        for safe, nm in var_map.items():
            ns[safe] = base[nm].to_numpy(np.float64)
        with np.errstate(all="ignore"):
            want = np.asarray(eval(code, {"__builtins__": _EVAL_BUILTINS}, ns))  # noqa: S307
        if want.ndim == 0:
            want = np.full(len(start), want)
        r.new_call()
        return want, r.eval(expr, c, s, e, raw=True).cpu()
    return run


def _check(ev, expr):
    want, got = ev(expr)
    assert got.numpy().dtype == want.dtype
    np.testing.assert_array_equal(got.numpy(), want)


def _refused(ev, expr, match="not supported on torch"):
    with pytest.raises(NotImplementedError, match=match):
        ev(expr, numpy=False)


# --------------------------------------------------------------------------- numpy names in sets and dicts

@pytest.mark.parametrize("expr", ["(np.int8 in {np.int8, np.int16}) + START", "(np.float32 in {np.float32: 1}) * START",
                                  "np.where(np.float64 in {np.float64}, dense_track, 0)",
                                  "(np.where in {np.where}) + dense_track", "{np.float32: 1}[np.float32] + dense_track",
                                  "((np.int8, 1) in {(np.int8, 1)}) + START", "(np.int8 not in {np.int16}) + START",
                                  "(np.int8 in {np.int16}) + START"])
def test_numpy_names_in_sets_and_dicts(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- numpy's out and copy=False

@pytest.mark.parametrize("expr", ["np.sqrt(dense_track, sparse_track) + sparse_track",
                                  "np.negative(dense_track, sparse_track) + sparse_track",
                                  "np.isnan(sparse_track, dense_track) + dense_track",
                                  "np.log2(dense_track + 1, dense_track) * 0 + dense_track",
                                  "np.round(dense_track, 2, sparse_track) + sparse_track",
                                  "np.clip(dense_track, .1, .2, sparse_track) + sparse_track",
                                  "np.where(dense_track > 0.2, 1., 0., sparse_track)",
                                  "np.add(dense_track, 1, sparse_track)", "np.maximum(dense_track, 0.2, sparse_track)",
                                  "np.nan_to_num(sparse_track, False) + sparse_track",
                                  "np.nan_to_num(sparse_track, copy=False) + sparse_track",
                                  "np.nan_to_num(sparse_track, copy=0) + sparse_track"])
def test_numpy_out_arguments_refused(ev, expr):
    _refused(ev, expr)


@pytest.mark.parametrize("expr", ["np.nan_to_num(sparse_track, True) + sparse_track",
                                  "np.nan_to_num(sparse_track, copy=True, nan=2.)",
                                  "np.nan_to_num(sparse_track, 1, 3.)",
                                  "np.round(dense_track, 2)", "np.clip(dense_track, .1, .2)",
                                  "np.where(dense_track > 0.2, 1., 0.)", "np.add(dense_track, 1)"])
def test_numpy_calls_without_out(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- powers as sqrt, square, reciprocal

# Before numpy 2.3 np.power(x, 0.5) and np.power(x, -1) are the C library's pow, not sqrt and 1 / x
_POWER_IS_POW = not np.isnan(np.power(np.array([-np.inf]), 0.5))[0]


def _same_power(got, want):
    """Bit for bit; where numpy's power is the C library's, within 2 units in the last place, with
    NaN, the infinities and zeros, their signs included, as numpy's."""
    if not _POWER_IS_POW or want.dtype.kind != "f":
        np.testing.assert_array_equal(got, want)
        return
    np.testing.assert_allclose(got, want, rtol=2 * np.finfo(want.dtype).eps, atol=0)
    exact = (want == 0) | np.isinf(want)
    np.testing.assert_array_equal(got[exact], want[exact])
    np.testing.assert_array_equal(np.signbit(got[exact]), np.signbit(want[exact]))


@pytest.mark.parametrize("expr", ["np.power(dense_track*0 - np.inf, 0.5)",
                                  "(dense_track*0 - np.inf) ** np.float64(0.5)",
                                  "np.float32(dense_track*0 - np.inf) ** np.float32(0.5)",
                                  "np.power(np.float32(dense_track*0 - np.inf), np.float64(0.5))",
                                  "(START*0 - 1) ** np.array(0.5)", "np.power(dense_track * 1e3, 2.)",
                                  "np.power(np.float32(dense_track * 7), 2)", "np.power(dense_track * 3, -1)",
                                  "np.power(START, -1.)", "np.power(sparse_track, 0.5) * 0",
                                  "np.power(-sparse_track, 0.5)", "np.power(START * 0.0 - 0.0, 0.5)",
                                  "np.power(START * 0.0 - 0.0, -1)"])
def test_scalar_powers_as_numpy(ev, expr):
    want, got = ev(expr)
    assert got.numpy().dtype == want.dtype
    _same_power(got.numpy(), want)


@needs_torch
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dt", [np.float32, np.float64, np.int64])
@pytest.mark.parametrize("e", [0.5, 2.0, -1.0, 2, -1, np.float64(0.5), np.float32(2.0), np.array(-1.0), np.array(0.5),
                               1.0, 0.0])
def test_scalar_powers_as_sqrt_square_and_reciprocal(device, dt, e):
    """numpy's power to a number exponent of 0.5, 2 or -1 is its sqrt, square or reciprocal; the
    device's is the device's np.sqrt (torch's sqrt on the CPU is not always correctly rounded),
    np.square or 1 / x, exactly numpy's for the others. Before numpy 2.3: _same_power."""
    import torch

    from pymisha import _gpu

    rng = np.random.default_rng(60427)
    x = (rng.random(20000) * 1e6).astype(dt)
    x[:6] = [0, 1, 2, 3, 4, 5] if dt is np.int64 else [np.inf, -np.inf, np.nan, -0.0, 0.0, -1.0]
    if dt is np.int64 and float(e) < 0:
        x[:6] = 1
    tx = torch.from_numpy(x).to(device)
    with np.errstate(all="ignore"):
        try:
            want = np.power(x, e)
        except ValueError:      # an integer to a negative integer power
            return
        got = _gpu._np_call("power", (tx, e), {}).cpu().numpy()
        if float(e) == 0.5:
            want = _gpu._np_call("sqrt", (_gpu._np_call(want.dtype.name, (tx,), {}),), {}).cpu().numpy()
            np.testing.assert_allclose(got[:6], np.power(x[:6], e), rtol=3e-16, atol=0)
            if _POWER_IS_POW:       # sqrt but for -inf (inf) and -0.0 (0.0)
                want = np.where(x == -np.inf, np.inf, want + 0.0).astype(want.dtype)
                zero = want == 0
                np.testing.assert_array_equal(np.signbit(got[zero]), np.signbit(want[zero]))
    assert got.dtype == want.dtype
    _same_power(got, want)


# --------------------------------------------------------------------------- builtins on the device

@pytest.mark.parametrize("expr", ["max([dense_track], key=int)", "max([dense_track], key=bool)",
                                  "min((dense_track,), key=round)", "min([START], key=abs, default=1)"])
def test_builtin_min_max_key_refused(ev, expr):
    _refused(ev, expr)


@pytest.mark.parametrize("expr", ["min([], default=dense_track)", "max((), default=START) + 1",
                                  "max([dense_track], default=1)", "dense_track[::1]", "START[::1] + 1",
                                  "dense_track[None:None:1]"])
def test_builtins_and_subscripts_that_keep_the_track(ev, expr):
    _check(ev, expr)


@pytest.mark.parametrize("expr", ["dense_track[::-1]", "dense_track[::2]", "dense_track[0::1]", "dense_track[::1.0]"])
def test_other_slices_refused(ev, expr):
    _refused(ev, expr)


@pytest.mark.parametrize("expr", ["dense_track + 1 // 0", "[1][3] + START", "{'a': 1}['b'] + START", "START + 1 % 0"])
def test_python_errors_on_the_device_are_pymisha_errors(expr):
    iv = pm.gintervals("chr1", 0, 3000)
    with pytest.raises(pm.error):
        pm.gextract(expr, iv, iterator=50, progress=False)
    for dev in DEVICES:
        with pytest.raises(pm.error, match="Error while evaluating expression"):
            pm.gextract(expr, iv, iterator=50, device=dev, progress=False)


# --------------------------------------------------------------------------- & and | in the arguments of a call

@pytest.mark.parametrize("expr,want", [
    ("np.where((a > 0.1) & (a < 0.3), 1, 0)", "np.where(((a > 0.1)) & ((a < 0.3)), 1, 0)"),
    ("np.where(START > 0, START & 255, 0)", "np.where(START > 0, (START) & (255), 0)"),
    ("np.where(a > 0.1 & a < 0.3, 1, 0)", "np.where((a > 0.1) & (a < 0.3), 1, 0)"),
    ("np.where(a > 1 | b < 2 & c, x, y)", "np.where((a > 1) | ((b < 2) & (c)), x, y)"),
    ("f(a, g(b & c, d) | e)", "f(a, (g((b) & (c), d)) | (e))"),
    ("a > 1 & b < 2", "(a > 1) & (b < 2)"),
    ("np.maximum(a, b) & c", "(np.maximum(a, b)) & (c)"),
    ("np.maximum(a, b)", "np.maximum(a, b)"),
    ("f('a,b' & c, ',')", "f(('a,b') & (c), ',')"),
])
def test_logical_operands_stop_at_commas(expr, want):
    assert _normalize_logical_precedence(expr) == want


@pytest.mark.parametrize("expr", ["np.where((dense_track > 0.1) & (dense_track < 0.3), 1, 0)",
                                  "np.where(dense_track > 0.1 & dense_track < 0.3, 1, 0)",
                                  "np.where(START > 1000, START & 255, 0)",
                                  "np.where(dense_track > 0.2 | START < 1500, dense_track, -1)",
                                  "np.maximum(dense_track > 0.2 & START > 1000, 0)"])
def test_logical_operators_in_call_arguments_on_every_path(expr):
    pm.gsetroot(str(TESTDB_ROOT))
    base = pm.gextract(["dense_track"], IV, iterator=50, progress=False)
    d, start = base["dense_track"].to_numpy(), base["start"].to_numpy()
    want = {
        "np.where((dense_track > 0.1) & (dense_track < 0.3), 1, 0)": np.where((d > 0.1) & (d < 0.3), 1, 0),
        "np.where(dense_track > 0.1 & dense_track < 0.3, 1, 0)": np.where((d > 0.1) & (d < 0.3), 1, 0),
        "np.where(START > 1000, START & 255, 0)": np.where(start > 1000, start & 255, 0),
        "np.where(dense_track > 0.2 | START < 1500, dense_track, -1)": np.where((d > 0.2) | (start < 1500), d, -1),
        "np.maximum(dense_track > 0.2 & START > 1000, 0)": np.maximum((d > 0.2) & (start > 1000), 0),
    }[expr].astype(float)
    runs = [pm.gextract(expr, IV, iterator=50, progress=False),          # the C++ scan
            pm.gextract(expr, IV, iterator=50, vars={"k": 0}, progress=False)]
    runs += [pm.gextract(expr, IV, iterator=50, device=dev, progress=False) for dev in DEVICES]
    for got in runs:
        np.testing.assert_array_equal(got.iloc[:, 3].to_numpy(), want)
    assert int(pm.gsummary(expr + " + k", IV, iterator=50, vars={"k": 0})["Total intervals"]) == len(want)


# --------------------------------------------------------------------------- builtins with vars on every Python path

_CALLS = {
    "gsummary": lambda e, v: pm.gsummary(e, IV, iterator=50, vars=v).to_numpy(),
    "gquantiles": lambda e, v: pm.gquantiles(e, [0.2, 0.5, 0.9], IV, iterator=50, vars=v).to_numpy(),
    "gdist": lambda e, v: pm.gdist(e, [-10, 0, 0.1, 0.2, 0.5, 10], intervals=IV, iterator=50, vars=v),
    "gscreen": lambda e, v: pm.gscreen(f"{e} > 0.15", IV, iterator=50, vars=v)[["start", "end"]].to_numpy(),
    "gextract": lambda e, v: pm.gextract(e, IV, iterator=50, vars=v, progress=False).iloc[:, 3].to_numpy(),
}


@pytest.mark.parametrize("fn", list(_CALLS))
@pytest.mark.parametrize("expr,lit", [("abs(dense_track - k) - 2.8", "abs(dense_track - 3) - 2.8"),
                                      ("max(k, 2) * dense_track", "max(3, 2) * dense_track"),
                                      ("min(k, f) * dense_track", "min(3, 0.5) * dense_track"),
                                      ("round(f, 1) + dense_track", "round(0.5, 1) + dense_track"),
                                      ("float(k) * dense_track", "float(3) * dense_track"),
                                      ("int(f) + dense_track", "int(0.5) + dense_track"),
                                      ("bool(k) * dense_track", "bool(3) * dense_track")])
def test_builtins_with_vars_on_every_python_path(fn, expr, lit):
    pm.gsetroot(str(TESTDB_ROOT))
    # the Python path's standard deviation may differ from the C++ scan's in the last bit
    np.testing.assert_allclose(_CALLS[fn](expr, {"k": 3, "f": 0.5}), _CALLS[fn](lit, None), rtol=1e-12)


def test_builtins_in_a_2d_dim_vtrack_expression():
    pm.gsetroot(str(TESTDB_ROOT))
    pm.gvtrack_create("vt_dim1", "dense_track", func="avg")
    pm.gvtrack_iterator("vt_dim1", dim=1)
    try:
        iv = pm.gintervals_2d(["chr1"] * 2, [0, 1000], [500, 3000], ["chr1"] * 2, [5000, 6000], [5500, 7000])
        ref = pm.gextract("vt_dim1 - 3", iv, iterator=iv, progress=False)
        got = pm.gextract("abs(vt_dim1 - k)", iv, iterator=iv, vars={"k": 3}, progress=False)
        np.testing.assert_array_equal(got.iloc[:, 6].to_numpy(), np.abs(ref.iloc[:, 6].to_numpy()))
    finally:
        pm.gvtrack_rm("vt_dim1")


def test_builtins_in_a_python_path_variants_expression(monkeypatch):
    pm.gsetroot(str(TESTDB_ROOT))
    pm.gvtrack_create("vt_avg", "dense_track", func="avg")
    monkeypatch.setattr(pymisha.variants, "_can_vtracks_use_cpp", lambda names: False)
    try:
        pos = np.array([10, 60])
        ref = pymisha.variants._gvariants_eval("vt_avg - 3", ["chr1", "chr1"], [0, 50], [50, 100], pos, [1, 2])
        got = pymisha.variants._gvariants_eval("abs(vt_avg - 3)", ["chr1", "chr1"], [0, 50], [50, 100], pos, [1, 2])
        np.testing.assert_array_equal(got, np.abs(ref))
    finally:
        pm.gvtrack_rm("vt_avg")


# --------------------------------------------------------------------------- numpy's lazy imports in the Python path

def test_ufunc_outer_in_the_python_path_does_not_crash():
    code = ("import pymisha as pm, sys\n"
            f"pm.gsetroot({str(TESTDB_ROOT)!r})\n"
            "iv = pm.gintervals('chr1', 0, 3000)\n"
            "for f in (lambda e: pm.gextract(e, iv, iterator=50, vars={'k': 3}, progress=False),\n"
            "          lambda e: pm.gsummary(e, iv, iterator=50, vars={'k': 3})):\n"
            "    try:\n"
            "        f('np.add.outer((dense_track + 0 * k), 1)')\n"
            "    except pm.error as ex:\n"
            "        assert 'does not produce a numpy array' in str(ex), ex\n"
            "print('done')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.dirname(pm.__file__)),
                                                       os.environ.get("PYTHONPATH", "")]))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8", errors="replace", env=env, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "done" in p.stdout


# --------------------------------------------------------------------------- Python path results checked as in C++

_SHAPE_CALLS = {
    "gsummary": lambda e, v: pm.gsummary(e, IV, iterator=50, vars=v),
    "gquantiles": lambda e, v: pm.gquantiles(e, 0.5, IV, iterator=50, vars=v),
    "gdist": lambda e, v: pm.gdist(e, [-10, 0, 10], intervals=IV, iterator=50, vars=v),
    "gscreen": lambda e, v: pm.gscreen(e, IV, iterator=50, vars=v),
    "gextract": lambda e, v: pm.gextract(e, IV, iterator=50, vars=v, progress=False),
}


@pytest.mark.parametrize("fn", list(_SHAPE_CALLS))
@pytest.mark.parametrize("expr,match", [("dense_track[:5] + 0*k", "produces array of size 5, expected 120"),
                                        ("a2", "produces array of size 3, expected 120"),
                                        ("[dense_track + 0*k]", "does not produce a numpy array"),
                                        ("(dense_track + 0*k)[None]", "does not produce a numpy array"),
                                        ("st", "does not produce a numpy array"),
                                        ("np.where(dense_track > k, 'a', 'b')", "unsupported type U")])
def test_python_path_results_of_the_wrong_shape_raise(fn, expr, match):
    pm.gsetroot(str(TESTDB_ROOT))
    with pytest.raises(pm.error, match=match):
        _SHAPE_CALLS[fn](expr, {"k": 3, "a2": np.array([1.0, 2.0, 3.0]), "st": "a"})


@pytest.mark.parametrize("fn", list(_SHAPE_CALLS))
@pytest.mark.parametrize("expr", ["dense_track + st", "np.sqrt(dense_track, k)", "np.ones(k) + dense_track"])
def test_python_path_errors_are_pymisha_errors(fn, expr):
    pm.gsetroot(str(TESTDB_ROOT))
    with pytest.raises(pm.error, match="Error while evaluating expression"):
        _SHAPE_CALLS[fn](expr, {"k": 3, "st": "a"})


@pytest.mark.parametrize("expr,lit", [("a0", "START * 0 + 3"), ("np.where(True, a0, 1)", "START * 0 + 3"),
                                      ("np.asarray(k)", "START * 0 + 3"), ("ab", "START > -1")])
def test_python_path_zero_dim_results_broadcast(expr, lit):
    pm.gsetroot(str(TESTDB_ROOT))
    uvars = {"a0": np.array(3), "ab": np.array(True), "k": 3}
    want = pm.gsummary(lit, IV, iterator=50)
    pd.testing.assert_series_equal(pm.gsummary(expr, IV, iterator=50, vars=uvars), want)
    for dev in DEVICES:
        pd.testing.assert_series_equal(pm.gsummary(expr, IV, iterator=50, vars=uvars, device=dev), want)
    screen = pm.gscreen(f"({expr}) > 0", IV, iterator=50, vars=uvars)
    pd.testing.assert_frame_equal(screen, pm.gscreen(f"({lit}) > 0", IV, iterator=50))


def test_python_path_object_results_that_convert_to_numbers():
    from fractions import Fraction

    pm.gsetroot(str(TESTDB_ROOT))
    got = pm.gsummary("fr + dense_track", IV, iterator=50, vars={"fr": Fraction(1, 2)})
    pd.testing.assert_series_equal(got, pm.gsummary("0.5 + dense_track", IV, iterator=50))


def test_nan_to_num_copy_of_a_track_raises_as_before():
    for dev in DEVICES:
        with pytest.raises(pm.error, match="truth value"):
            pm.gextract("np.nan_to_num(sparse_track, copy=dense_track)", IV, iterator=50, device=dev, progress=False)
