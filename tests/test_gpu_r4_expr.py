"""Track expressions on a torch device follow numpy: values and result types (fourth review)."""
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

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

IV = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 1000], "end": [3000, 4000]})
VARS = {"u16": np.uint16(7), "u32": np.uint32(9), "u": np.uint64(5), "ld": np.longdouble(1.5),
        "ldt": np.longdouble(1) / np.longdouble(10), "bb": np.bool_(True), "a0": np.array(100),
        "a0f": np.array(0.1, dtype=np.float32), "i8": np.int8(100)}
_NP_BUILTINS = {"abs": abs, "min": min, "max": max, "round": round, "float": float, "int": int, "bool": bool}

# small integer tensors
B = "(dense_track > 0.2)"
I8 = "np.where(dense_track > 0.2, np.int8(-7), np.where(START > 1000, np.int8(0), np.int8(100)))"
U8 = "np.where(dense_track > 0.2, np.uint8(250), np.where(START > 1000, np.uint8(0), np.uint8(3)))"
U16 = "np.where(dense_track > 0.2, np.uint16(65000), np.where(START > 1000, np.uint16(0), np.uint16(3)))"
U32 = "np.where(dense_track > 0.2, np.uint32(4000000000), np.where(START > 1000, np.uint32(0), np.uint32(3)))"


@pytest.fixture(params=DEVICES)
def device(request):
    return request.param


@pytest.fixture(scope="module", params=DEVICES)
def ev(request):
    """(numpy value, device value) of an expression over IV in 50 bp bins: numpy evaluates it on
    gextract's values, the device with Resident.eval(raw=True). numpy=False: the device value."""
    pm.gsetroot(str(TESTDB_ROOT))
    tracks = ["dense_track", "sparse_track"]
    base = pm.gextract(tracks, IV, iterator=50, progress=False)
    start, end = base["start"].to_numpy(np.int64), base["end"].to_numpy(np.int64)
    r = _gpu.resident(request.param)
    r.new_call()
    cid = {n: i for i, n in enumerate(r.names)}
    c = torch.as_tensor(base["chrom"].astype(str).map(cid).to_numpy(np.int64), device=r.device)
    s, e = torch.as_tensor(start, device=r.device), torch.as_tensor(end, device=r.device)

    def run(expr, uvars=None, numpy=True):
        uvars = {**VARS, **(uvars or {})}
        if not numpy:
            r.new_call()
            return r.eval(expr, c, s, e, raw=True, user_vars=uvars).cpu()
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
        return want, r.eval(expr, c, s, e, raw=True, user_vars=uvars).cpu()
    return run


def _check(ev, expr, uvars=None):
    want, got = ev(expr, uvars)
    assert got.numpy().dtype == want.dtype
    np.testing.assert_array_equal(got.numpy(), want)


def _both_raise(ev, expr, exc):
    """numpy raises exc; the device raises pymisha.error (or exc)."""
    with pytest.raises(exc):
        ev(expr)
    with pytest.raises((pm.error, exc)):
        ev(expr, numpy=False)


def _gextract(expr, uvars=None, iv=None, device="cpu"):
    iv = pm.gintervals("chr1", 0, 3000) if iv is None else iv
    ref = pm.gextract(expr, iv, iterator=50, vars=uvars, progress=False)
    got = pm.gextract(expr, iv, iterator=50, vars=uvars, device=device, progress=False)
    return ref, got


# --------------------------------------------------------------------------- np.clip

@pytest.mark.parametrize("expr", [
    "np.clip((dense_track > 0.2) ** 2, 0, 1000)", "np.clip((dense_track > 0.2) ** 2, -1000, 1000)",
    "np.clip((dense_track > 0.2) ** 2, -1000, 5)", "np.clip((dense_track > 0.2) ** 2, -1000, None)",
    "np.clip((dense_track > 0.2) ** 2, None, 1000)", f"np.clip({U8}, 1, 300)", f"np.clip({U8}, None, 300)",
    f"np.clip({U8}, -5, None)", f"np.clip({U8}, -5, 3)", f"np.clip({U8}, -1, 300)",
    "np.clip(START, -2**64, 2**64)", "np.clip(START, None, 2**64)", "np.clip(START, -2**70, 1000)",
    "np.clip(START, 1, 2**63)", f"np.clip({I8}, np.int16(1000), 5)", f"np.clip({I8}, 0.5, 5)",
    f"np.clip({I8}, np.int64(2**40), 5)", f"np.clip({I8}, (START > 0) * np.int16(0), 100000)",
    f"np.clip({I8}, {I8}, 1000)", f"np.clip({I8}, a_min=-1000, a_max=3)", f"np.clip({I8}, min=-1000, max=3)",
    f"np.clip({U16}, 5, 70000)", f"np.clip({U16}, -1, 100)"])
def test_clip_python_int_bounds_outside_the_dtype(ev, expr):
    _check(ev, expr)


@pytest.mark.parametrize("expr", [f"np.clip({I8}, 1000, None)", f"np.clip({I8}, 200, 1000)",
                                  f"np.clip({I8}, -1000, -500)", f"np.clip({I8}, {I8}, -1000)",
                                  f"np.clip({U8}, 300, 3)", "np.clip(START, 2**64, None)",
                                  "np.clip(START, 2**63, None)"])
def test_clip_bound_on_the_wrong_side_raises(ev, expr):
    _both_raise(ev, expr, OverflowError)


def test_clip_of_a_bool_power_in_gextract(device):
    ref, got = _gextract("np.clip((dense_track > 0.2) ** 2, 0, 1000)", device=device)
    pd.testing.assert_frame_equal(ref, got)


@pytest.mark.parametrize("expr", [
    "np.clip(0, (dense_track > 0.2) ** 2, None) * 100 * 2", "np.clip(1, None, np.float32(dense_track))",
    "np.clip(0.5, np.float32(dense_track), None)", "np.clip(1, np.float32(dense_track), 3)",
    "np.clip(True, dense_track > 0.2, None)", "np.clip(3, (dense_track > 0.2) ** 2, 1000)",
    f"np.clip(300, None, {U8})"])
def test_clip_of_a_number_takes_its_dtype(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- integer division traps

def test_integer_min_divided_by_minus_one_in_a_subprocess(device):
    exprs = ["-9223372036854775808 // (START*0 - 1)", "(START*0 + np.int64(-9223372036854775808)) % (START*0 - 1)",
             "np.fmod(START*0 + np.int64(-9223372036854775808), START*0 - 1)",
             "((START > -1) * np.int32(-2147483648)) // np.int32(-1)",
             "np.remainder((START > -1) * np.int32(-2147483648), np.int32(-1))",
             "np.fmod((START > -1) * np.int32(-2147483648), (START > -1) * np.int32(-1))",
             "((START > -1) * np.int16(-32768)) // np.int16(-1)", "((START > -1) * np.int8(-128)) % np.int8(-1)",
             "np.floor_divide(np.int64(-9223372036854775808), START * 0 - 1)",
             "(START - START - 9223372036854775807 - 1) // (START // START - 2)"]
    code = ("import pymisha as pm, pandas as pd, warnings; warnings.simplefilter('ignore'); "
            f"pm.gsetroot({str(TESTDB_ROOT)!r}); iv = pm.gintervals('chr1', 0, 300)\n"
            f"for x in {exprs!r}:\n"
            "    a = pm.gextract(x, iv, iterator=50, progress=False)\n"
            f"    b = pm.gextract(x, iv, iterator=50, device={device!r}, progress=False)\n"
            "    pd.testing.assert_frame_equal(a, b)\n"
            "print('ok')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", (out.returncode, out.stderr[-2000:])


@pytest.mark.parametrize("dt", ["int8", "int16", "int32", "int64"])
@pytest.mark.parametrize("fn", ["floor_divide", "mod", "remainder", "fmod"])
def test_integer_min_by_minus_one_values(ev, dt, fn):
    m = np.iinfo(dt).min
    _check(ev, f"np.{fn}((START > 1000) * np.{dt}({m}) + (START <= 1000) * np.{dt}(7), "
               f"np.where(START > 2000, np.{dt}(-1), np.{dt}(-1) * (START > 0)))")



@pytest.mark.parametrize("expr", [f"{U8} // 255", f"{U8} % 255", f"np.fmod({U8}, 255)",
                                  f"np.remainder({U8}, np.uint8(255))"])
def test_unsigned_divided_by_its_largest_value(ev, expr):
    _check(ev, expr)

# --------------------------------------------------------------------------- top-level values that are not numbers

@pytest.mark.parametrize("expr", ["1j", "None", "np.datetime64('2020-01-01')", "np.nan * 1j", "'a'", "b'a'"])
def test_top_level_value_not_a_number(expr, device):
    iv = pm.gintervals("chr1", 0, 300)
    with pytest.raises(pm.error, match="does not produce a numpy array"):
        pm.gextract(expr, iv, iterator=50, progress=False)
    with pytest.raises(pm.error, match="does not produce a numpy array"):
        pm.gextract(expr, iv, iterator=50, device=device, progress=False)


@pytest.mark.parametrize("expr", ["np.complex64(1)", "np.timedelta64(3)", "dense_track * 1j", "START + 1j"])
def test_complex_and_timedelta_values_refused(expr, device):
    with pytest.raises(NotImplementedError, match="not supported on torch"):
        pm.gextract(expr, pm.gintervals("chr1", 0, 300), iterator=50, device=device, progress=False)


@pytest.mark.parametrize("expr", ["np.longdouble(2.5)", "u16", "u", "bb", "np.uint32(7)"])
def test_top_level_numpy_numbers(expr, device):
    ref, got = _gextract(expr, VARS, iv=pm.gintervals("chr1", 0, 300), device=device)
    pd.testing.assert_frame_equal(ref, got)



@pytest.mark.parametrize("expr", ["2**63", "abs(-9223372036854775808)", "2**64 - 1", "np.uint64(2**63) + np.uint64(1)"])
def test_top_level_unsigned_64_bit_numbers(expr, device):
    ref, got = _gextract(expr, iv=pm.gintervals("chr1", 0, 300), device=device)
    pd.testing.assert_frame_equal(ref, got)

# --------------------------------------------------------------------------- None and strings as operands

@pytest.mark.parametrize("expr", ["START == None", "START != None", "None == START", "START == 'a'", "START != 'a'",
                                  "(dense_track > 0.2) == None", "dense_track != b'a'", "np.equal(START, None)"])
def test_equality_with_none_and_strings(ev, expr):
    _check(ev, expr)


@pytest.mark.parametrize("expr", ["START < None", "None >= START", "START < 'a'", "START + None", "START + 'a'",
                                  "None * dense_track", "dense_track - b'a'", "np.greater(START, None)",
                                  "np.maximum(START, None)", "np.add(dense_track, 'a')", "-START < None",
                                  "np.not_equal('a', dense_track)"])
def test_order_and_arithmetic_with_none_and_strings_raise(ev, expr):
    _both_raise(ev, expr, TypeError)


# --------------------------------------------------------------------------- unsigned and long double scalars

@pytest.mark.parametrize("expr", [
    "(dense_track > 0.2) == u16", "(START > 1000) * u16", "(START > 1000) + u32", "(dense_track > 0.2) == ld",
    "ld != START", "(dense_track > 0.2) == u", "START < u", "dense_track < ld", "dense_track * 0 + 0.1 < ldt",
    "dense_track * 0 + 0.1 > ldt", "dense_track * 0 + 0.1 == ldt", "dense_track * 0 + 0.1 != ldt",
    "dense_track * 0 + 0.1 <= ldt", "dense_track * 0 + 0.1 >= ldt", "np.float32(dense_track) < ldt",
    "START < ldt * 15000", "START >= ldt * 15000", "START == ld * 1000", "START <= np.longdouble(1e400)",
    "START > np.longdouble(-1e400)", "dense_track < np.longdouble('nan')", "dense_track != np.longdouble('nan')",
    "(dense_track > 0.2) < np.uint64(18446744073709551615)", "(dense_track > 0.2) == np.uint64(2**63)",
    f"{U8} < np.uint64(18446744073709551615)", f"{U8} >= np.uint64(250)",
    f"{U16} - np.uint16(5)", f"{U16} * np.uint16(3)", f"{U16} + {U16}", f"-{U16}", f"~{U16}", f"{U16} // np.uint16(0)",
    f"{U16} % np.uint16(7)", f"{U16} ** np.uint16(3)", f"np.maximum({U16}, np.uint16(5))", f"np.sqrt({U16})",
    f"{U16} / 2", f"{U16} < 3", f"{U16} == {U16}", f"{U16} & np.uint16(255)", f"{U16} ^ np.uint16(255)",
    f"np.where(dense_track > 0.1, {U16}, -1)", f"np.where(dense_track > 0.1, {U16}, 70000)",
    f"np.abs({U16})", f"np.sign({U16})", f"np.square({U16})", f"{U16} ** 2",
    f"{U16} > -1", f"{U16} < 2**20", f"np.minimum({U16}, {U8})", f"{U16} * 1.5", f"np.isnan({U16})",
    f"{U32} * np.uint32(4000000000)", f"{U32} + {U32}", f"{U32} - np.uint32(1)", f"{U32} ** np.uint32(7)",
    f"{U32} // np.uint32(3)", f"{U32} % {U16}", f"{U32} * {U16}", f"{U32} > {U16}", f"{U32} - {U16} * 2",
    f"np.fmod({U32}, np.uint32(7))", f"np.clip({U32}, 10, 2**33)", f"{U32} / {U16}", f"np.negative({U32})"])
def test_unsigned_and_long_double_scalars(ev, expr):
    try:
        _check(ev, expr)
    except OverflowError as exc:
        # NumPy 2.5 rejects out-of-range integers that older where calls wrapped.
        if not expr.startswith("np.where("):
            raise
        with pytest.raises(pm.error) as caught:
            ev(expr, numpy=False)
        assert str(exc) in str(caught.value)


@pytest.mark.parametrize("expr", ["np.isnan(dense_track) * u", "START + ld", "np.where(dense_track > 0.17, -1, u)",
                                  f"{U16} + u"])
def test_uint64_and_long_double_results_refused(ev, expr):
    if expr == "np.where(dense_track > 0.17, -1, u)":
        # Newer NumPy rejects the scalar before the unsupported dtype check.
        try:
            np.where([True], -1, VARS["u"])
        except OverflowError as exc:
            with pytest.raises(pm.error) as caught:
                ev(expr, numpy=False)
            assert str(exc) in str(caught.value)
            return
    with pytest.raises(NotImplementedError, match="uint64|longdouble|float128"):
        ev(expr, numpy=False)


def test_unsigned_in_gextract(device):
    ref, got = _gextract("(START > 1000) * u16 - u16 * 2", VARS, device=device)
    pd.testing.assert_frame_equal(ref, got)


# --------------------------------------------------------------------------- np.sign of float16 NaN

@pytest.mark.parametrize("expr", ["np.sign(np.sqrt(START > 1000) - np.nan)",
                                  "np.sign(np.float16(1) * dense_track * np.nan)",
                                  "np.exp2(np.sqrt(START > 1000) - np.nan)", "np.rint(np.sqrt(START > 1000) - np.nan)",
                                  "np.tanh(np.sqrt(START > 1000) - np.nan)"])
def test_float16_nan(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- vars

@pytest.mark.parametrize("expr", ["~bb + START", "(START > 1000) * np.int8(100) + a0", "(START > 1000) * a0f",
                                  "START - bb", "(START > 1000) + bb + bb", "a0 * (dense_track > 0.2)",
                                  "np.where(dense_track > 0.2, a0, i8)", "(START > 1000) * i8 + a0"])
def test_vars_keep_numpy_types(expr, device):
    ref, got = _gextract(expr, VARS, device=device)
    pd.testing.assert_frame_equal(ref, got)


def test_negative_of_a_numpy_bool_var_raises(device):
    iv = pm.gintervals("chr1", 0, 300)
    with pytest.raises((pm.error, TypeError)):
        pm.gextract("-bb + START", iv, iterator=50, vars={"bb": np.bool_(True)}, progress=False)
    with pytest.raises((pm.error, TypeError)):
        pm.gextract("-bb + START", iv, iterator=50, vars={"bb": np.bool_(True)}, device=device, progress=False)


def test_vars_not_numbers_refused(device):
    with pytest.raises(NotImplementedError, match="only numbers"):
        pm.gextract("START + v", pm.gintervals("chr1", 0, 300), iterator=50, vars={"v": np.array([1, 2])},
                    device=device, progress=False)


# --------------------------------------------------------------------------- numpy dtypes as arguments

@pytest.mark.parametrize("expr", ["np.array(-1, dtype=np.int8) * (START > 1000)",
                                  "np.full((), 7, np.int16) + (START > 1000)", "np.array(3, np.float32) * dense_track",
                                  "np.zeros((), dtype=np.uint8) + (START > 1000)",
                                  "np.array(2, dtype=np.float64) + np.float32(dense_track)", "np.int8 == np.int8",
                                  "(np.float32 != np.float64) + START"])
def test_numpy_dtype_arguments(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- builtins

@pytest.mark.parametrize("call", [lambda e, d: pm.gsummary(e, pm.gintervals("chr1", 0, 3000), iterator=50, device=d),
                                  lambda e, d: pm.gextract(e, pm.gintervals("chr1", 0, 3000), iterator=50, device=d,
                                                        progress=False)])
@pytest.mark.parametrize("expr", ["max(START)", "min(dense_track)", "max(START > 1000)"])
def test_builtin_reduction_of_a_track_refused(call, expr, device):
    with pytest.raises(NotImplementedError, match="not supported on torch"):
        call(expr, device)


def test_builtin_reduction_in_gscreen_refused(device):
    with pytest.raises(NotImplementedError, match="not supported on torch"):
        pm.gscreen("max(START > 1000)", pm.gintervals("chr1", 0, 3000), iterator=50, device=device)


@pytest.mark.parametrize("expr", ["max(1, 2) + START", "min(3.5, 2) * dense_track", "abs(-2) + START",
                                  "abs(START - 1000)", "max(1, 2, 3) + min(0, 1)"])
def test_builtins_on_numbers(ev, expr):
    _check(ev, expr)
