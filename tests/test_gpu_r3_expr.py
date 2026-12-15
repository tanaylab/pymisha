"""Track expressions on a torch device follow numpy: values and result types (third review)."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

torch = pytest.importorskip("torch")

from pymisha import _gpu  # noqa: E402
from pymisha._safe_eval import _EVAL_BUILTINS, compile_safe_expression  # noqa: E402
from pymisha.expr import _parse_expr_vars  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from _dbpath import TESTDB_ROOT  # noqa: E402

IV = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 1000], "end": [3000, 4000]})
VARS = {"h": np.float32(2.5), "k": 0.3, "i8": np.int8(100), "u": np.uint64(5), "x": np.longdouble(0.1)}
_NP_BUILTINS = {"abs": abs, "min": min, "max": max, "round": round, "float": float, "int": int, "bool": bool}


@pytest.fixture(scope="module")
def ev():
    """(numpy value, device value) of an expression over IV in 50 bp bins: numpy evaluates it on
    gextract's values, the device with Resident.eval(raw=True)."""
    pm.gsetroot(str(TESTDB_ROOT))
    tracks = ["dense_track", "sparse_track"]
    base = pm.gextract(tracks, IV, iterator=50, progress=False)
    start, end = base["start"].to_numpy(np.int64), base["end"].to_numpy(np.int64)
    r = _gpu.resident("cpu")
    r.new_call()
    cid = {n: i for i, n in enumerate(r.names)}
    c = torch.as_tensor(base["chrom"].astype(str).map(cid).to_numpy(np.int64))
    s, e = torch.as_tensor(start), torch.as_tensor(end)

    def run(expr, uvars=None, numpy=True):
        uvars = {**VARS, **(uvars or {})}
        if not numpy:
            r.new_call()
            return r.eval(expr, c, s, e, raw=True, user_vars=uvars)
        new, _, _, var_map = _parse_expr_vars(expr, set(tracks), set())
        code = compile_safe_expression(new, set(var_map) | set(uvars) | {"START", "END"})
        ns = {"np": np, "numpy": np, "START": start, "END": end, **_NP_BUILTINS, **uvars}
        for safe, nm in var_map.items():
            ns[safe] = base[nm].to_numpy(np.float64)
        with np.errstate(all="ignore"):
            want = np.asarray(eval(code, {"__builtins__": _EVAL_BUILTINS}, ns))  # noqa: S307
        if want.ndim == 0:
            want = np.full(len(start), want)
        r.new_call()
        return want, r.eval(expr, c, s, e, raw=True, user_vars=uvars)
    return run


def _same(want, got):
    assert got.numpy().dtype == want.dtype
    np.testing.assert_array_equal(got.numpy(), want)


def _check(ev, expr, uvars=None):
    want, got = ev(expr, uvars)
    _same(want, got)


def _gextract_same(expr, uvars=None):
    iv = pm.gintervals("chr1", 0, 300)
    ref = pm.gextract(expr, iv, iterator=50, vars=uvars, progress=False)
    got = pm.gextract(expr, iv, iterator=50, vars=uvars, device="cpu", progress=False)
    pd.testing.assert_frame_equal(ref, got)


def test_comparison_in_a_fresh_process():
    code = ("import pymisha as pm; import pandas as pd; "
            f"pm.gsetroot({str(TESTDB_ROOT)!r}); iv = pm.gintervals('chr1', 0, 300); "
            "a = pm.gextract('START > 0.5', iv, iterator=50, progress=False); "
            "b = pm.gextract('START > 0.5', iv, iterator=50, device='cpu', progress=False); "
            "pd.testing.assert_frame_equal(a, b); print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "ok", out.stderr[-2000:]


@pytest.mark.parametrize("expr", [
    "(dense_track > 0) == 1.00000001", "(dense_track > 0) < 1.00000001", "START < 2**63", "START < 2**64",
    "START > -2**63-1", "2**64 > START", "START == 100000.001", "START < 1050.5", "np.where(True, 1, 2) < START",
    "START < np.where(True, 1000, 2)", "START * (0 < k < 1)", "START * (0 < k < 1 < h)", "START * (1 < k < 2)",
    "(dense_track > 0.1) != (sparse_track > 0.1)", "np.float32(dense_track) == 0.17",
    "(dense_track > 0) <= np.float32(0.5)", "START >= h", "(START > 1000) == True"])
def test_comparisons_follow_numpy(ev, expr):
    _check(ev, expr)


def test_chained_comparison_of_arrays_raises(ev):
    with pytest.raises(ValueError):
        ev("0 < dense_track < 1")
    with pytest.raises(pm.error):
        ev("0 < dense_track < 1", numpy=False)


@pytest.mark.parametrize("expr", [
    "START * (np.float32(1) > 0)", "START + np.isnan(np.nan)", "np.where(dense_track>0.1, np.float32(1)>0, START)",
    "(dense_track > 0.1) & (h > 2)", "(dense_track > 0.1) | (h > 2)", "(dense_track > 0.1) ^ (h > 2)",
    "(h > 2) & (dense_track > 0.1)", "(START > 1000) & (START < 2000)", "(START > 1000) ^ True",
    "START & 7", "(dense_track > 0.1) & 3", "~(dense_track > 0.1)", "~START", "-START", "+START",
    "np.maximum(START, np.True_)", "np.logical_and(dense_track > 0.1, h > 2)", "(dense_track > 0.1) * np.bool_(True)"])
def test_numpy_bool_scalars_and_bitwise_operators(ev, expr):
    _check(ev, expr)


@pytest.mark.parametrize("expr", ["(dense_track > 0.1) & 0.5", "dense_track & (START > 0)", "-(dense_track > 0)",
                                  "+(dense_track > 0)", "~dense_track"])
def test_bitwise_and_unary_errors_as_numpy(ev, expr):
    with pytest.raises(TypeError):
        ev(expr)            # numpy refuses these
    with pytest.raises(pm.error):
        ev(expr, numpy=False)


def test_gscreen_with_numpy_bool_scalars():
    iv = pm.gintervals("chr1", 0, 3000)
    for expr in ("(dense_track > 0.1) & (h > 2)", "(dense_track > 0.1) | (h > 2)", "k > 0"):
        uv = {"h": np.float32(2.5), "k": np.float32(0.3)}
        ref = pm.gscreen(expr, iv, iterator=50, vars=uv)
        got = pm.gscreen(expr, iv, iterator=50, vars=uv, device="cpu")
        pd.testing.assert_frame_equal(ref.reset_index(drop=True), got.reset_index(drop=True))


@pytest.mark.parametrize("expr", ["0.1", "123456789", "k", "np.log(3)", "1e308", "True", "7", "2**62", "h",
                                  "np.float32(0.1)", "i8", "np.isnan(np.nan)", "h > 2"])
def test_scalar_expression_is_numpys(ev, expr):
    _check(ev, expr)
    _gextract_same(expr, {"k": 0.3, "h": np.float32(2.5), "i8": np.int8(100)})


@pytest.mark.parametrize("base", ["(dense_track > 0.1)", "START", "dense_track", "np.float32(dense_track)",
                                  "np.sinh(dense_track > 0.1)", "(START - 1500)", "(dense_track - 0.17)"])
@pytest.mark.parametrize("p", ["2", "0.5", "-1", "1", "0", "3", "2.0", "-1.0", "1.0", "0.0", "-0.5", "True",
                               "np.int64(2)", "np.float32(2)", "-2", "k"])
def test_power_operator_scalar_exponents(ev, base, p):
    expr = f"{base} ** {p}"
    try:
        want, _ = ev(expr)
    except (ValueError, TypeError):
        with pytest.raises(pm.error):
            ev(expr, numpy=False)
        return
    got = ev(expr)[1].numpy()
    assert got.dtype == want.dtype
    if want.dtype.kind != "f":
        np.testing.assert_array_equal(got, want)
        return
    # torch's pow can differ from numpy's in the last bits (documented)
    with np.errstate(all="ignore"):
        close = (got == want) | (np.isnan(got) & np.isnan(want)) | \
            (np.abs(got - want) <= 4 * np.finfo(want.dtype).eps * np.abs(want))
    assert close.all(), (got[~close][:5], want[~close][:5])


def test_power_of_a_bool_wraps_as_numpy():
    _gextract_same("((dense_track>0.1)**2 * 100) + ((dense_track>0.1)**2 * 100)")


@pytest.mark.parametrize("expr", ["np.round(np.sinh(dense_track > 0.17), 2)",
                                  "np.round(np.sinh(dense_track > 0.17), 1)",
                                  "np.round(np.sinh(dense_track > 0.17), -1)", "np.round(dense_track, 2)",
                                  "np.round(np.float32(dense_track) * 1000, -2)", "np.round(dense_track * 1000, -1)",
                                  "np.round(np.sinh(dense_track > 0.17) * 300, 3)", "np.round(START, -2)"])
def test_round_with_decimals(ev, expr):
    _check(ev, expr)


@pytest.mark.parametrize("expr", ["np.clip(dense_track, None, None)", "np.clip(START, None, None)",
                                  "np.clip(dense_track, a_min=None, a_max=None)"])
def test_clip_without_bounds(ev, expr):
    _check(ev, expr)


@pytest.mark.parametrize("expr", ["np.int32(7)+dense_track", "dense_track + np.True_", "np.sum([1,2])+dense_track",
                                  "np.cbrt(8) * START", "START + np.int8(3)"])
def test_numpy_names_without_a_tensor(ev, expr):
    _check(ev, expr)


@pytest.mark.parametrize("expr", ["np.cbrt(dense_track)", "np.float16(dense_track)", "np.int64(START)",
                                  "np.cumsum(dense_track) + 1"])
def test_unsupported_numpy_name_with_a_tensor(expr):
    with pytest.raises(NotImplementedError, match="not supported on torch"):
        pm.gextract(expr, pm.gintervals("chr1", 0, 300), iterator=50, device="cpu", progress=False)


@pytest.mark.parametrize("expr", ["np.where(dense_track>0.17, 2**31, i8)",
                                  "np.where(dense_track > 0.17, 2**63, dense_track > 0.1)",
                                  "np.where(dense_track > 0.17, -1, i8)", "dense_track + u", "START + u",
                                  "dense_track < u", "dense_track * 1e308", "np.float32(dense_track) + 1e300"])
def test_integer_scalars_as_numpy(ev, expr):
    try:
        _check(ev, expr)
    except OverflowError as exc:
        # NumPy 2.5 rejects out-of-range integers that older where calls wrapped.
        if not expr.startswith("np.where("):
            raise
        with pytest.raises(pm.error) as caught:
            ev(expr, numpy=False)
        assert str(exc) in str(caught.value)


@pytest.mark.parametrize("expr,typ", [("np.where(dense_track > 0.17, -1, u)", "uint64"),
                                      ("(dense_track>0) % u", "uint64"),
                                      ("np.clip(np.signbit(sparse_track), 2, u)", "uint64"),
                                      ("dense_track + x", "longdouble|float128")])
def test_unsupported_scalar_types_raise(ev, expr, typ):
    if expr == "np.where(dense_track > 0.17, -1, u)":
        # Newer NumPy rejects the scalar before the unsupported dtype check.
        try:
            np.where([True], -1, VARS["u"])
        except OverflowError as exc:
            with pytest.raises(pm.error) as caught:
                ev(expr, numpy=False)
            assert str(exc) in str(caught.value)
            return
    with pytest.raises(NotImplementedError, match=typ):
        ev(expr)            # numpy computes it, the device raises


@pytest.mark.parametrize("expr", ["-1e308 // dense_track", "dense_track // 1e-320", "1e308 // (dense_track - 1)",
                                  "np.floor_divide(dense_track, -1e-320)"])
def test_floor_divide_overflow(ev, expr):
    _check(ev, expr)


def test_unsafe_expression_message():
    iv = pm.gintervals("chr1", 0, 300)
    with pytest.raises(ValueError) as cpu:
        pm.gextract("dense_track.astype(int)", iv, iterator=50, progress=False)
    with pytest.raises(ValueError) as dev:
        pm.gextract("dense_track.astype(int)", iv, iterator=50, device="cpu", progress=False)
    assert str(dev.value) == str(cpu.value)
    assert str(dev.value).startswith("Unsafe expression 'dense_track.astype(int)': ")
