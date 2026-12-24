"""Track expressions on a torch device follow numpy, and what they cannot compute is refused
(fifth review)."""
import os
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
_NP_BUILTINS = {"abs": abs, "min": min, "max": max, "round": round, "float": float, "int": int, "bool": bool}

I8 = "np.where(dense_track > 0.2, np.int8(-128), np.where(START > 1000, np.int8(0), np.int8(1)))"
U8 = "np.where(dense_track > 0.2, np.uint8(250), np.where(START > 1000, np.uint8(0), np.uint8(3)))"
U16 = "np.where(dense_track > 0.2, np.uint16(65535), np.where(START > 1000, np.uint16(0), np.uint16(32768)))"
U32 = "np.where(dense_track > 0.2, np.uint32(4294967295), np.where(START > 1000, np.uint32(0), np.uint32(25)))"
I64 = "np.where(dense_track > 0.2, np.int64(2**63-1), START)"
I64N = "np.where(dense_track > 0.2, np.int64(-2**63), -START)"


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


def _gextract(expr, uvars=None, iv=None, device="cpu"):
    iv = pm.gintervals("chr1", 0, 3000) if iv is None else iv
    ref = pm.gextract(expr, iv, iterator=50, vars=uvars, progress=False)
    got = pm.gextract(expr, iv, iterator=50, vars=uvars, device=device, progress=False)
    return ref, got


# --------------------------------------------------------------------------- numpy names: ufunc methods, others

@pytest.mark.parametrize("expr", ["np.add.reduce(dense_track)", "np.maximum.reduce(START)",
                                  "np.add.accumulate(dense_track)", "np.add.reduce(dense_track) * dense_track",
                                  "np.add.reduceat(dense_track, [0])", "np.multiply.outer(START, 2)",
                                  "np.add.reduce([dense_track])", "np.minimum.accumulate(START > 1000)"])
def test_ufunc_methods_on_tracks_refused(ev, expr):
    _refused(ev, expr, "chunk of iterator intervals")


@pytest.mark.parametrize("expr", ["np.nansum([dense_track])", "np.size([START])",
                                  "np.nanmax([dense_track, dense_track])", "np.linalg.norm([dense_track])",
                                  "np.sum((1, (START,)))", "np.sum({1: dense_track})",
                                  "np.median(dense_track)", "np.mean(START)", "np.sum(1, initial=START)",
                                  "np.r_[dense_track, 1]", "np.c_[START]", "np.s_[dense_track]",
                                  "np.lib.stride_tricks.sliding_window_view(START, 1)", "np.add(dense_track, [START])",
                                  "np.where(dense_track > 0.2, [START], 1)", "np.random.permutation(START)",
                                  "np.sort(START)"])
def test_tracks_inside_arguments_of_other_numpy_names_refused(ev, expr):
    _refused(ev, expr)


@pytest.mark.parametrize("expr", ["np.add.reduce([1, 2]) + dense_track", "np.add.nin + START",
                                  "np.add.identity * START",
                                  "np.sum([1, 2, 3]) * dense_track", "np.r_[1, 2][1] + START", "np.e * dense_track",
                                  "np.linalg.norm([3, 4]) + START", "np.newaxis == START"])
def test_numpy_names_without_tracks(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- subscripts, builtins, truth values

@pytest.mark.parametrize("expr", ["dense_track[0]", "START[-1]", "dense_track[1:3]", "dense_track[dense_track > 0.2]",
                                  "dense_track[None]", "START[..., None]", "START[::2]", "(dense_track > 0.2)[0]",
                                  "np.abs(START)[0]", "np.array([1, 2])[START > 1000]", "[1, 2][START]",
                                  "{1: 2}[dense_track]"])
def test_subscripts_of_tracks_refused(ev, expr):
    _refused(ev, expr)


@pytest.mark.parametrize("expr", ["dense_track[...]", "dense_track[:]", "START[()]", "[dense_track, START][0]",
                                  "(dense_track, START)[1] + 1", "{1: dense_track}[1]", "max([dense_track])",
                                  "min((START,))"])
def test_subscripts_and_builtins_that_keep_the_track(ev, expr):
    _check(ev, expr)


@pytest.mark.parametrize("expr", ["max(dense_track)", "min(START)", "max(dense_track, START)", "max([dense_track, 1])",
                                  "min(1, START, key=abs)", "float(dense_track)", "int(START)", "bool(dense_track)",
                                  "round(dense_track)", "round(1.5, START)", "dense_track if dense_track > 0.2 else 0",
                                  "(START > 1000) and 1", "1 and (START > 1000) or dense_track", "not dense_track",
                                  "0 < dense_track < 0.3", "[dense_track] + [1]",
                                  "{dense_track}", "{START: 1}", "{dense_track} and 1", "{(START,)}"])
def test_reductions_conversions_and_truth_values_of_tracks_raise(ev, expr):
    with pytest.raises(Exception):  # noqa: B017 - numpy raises various errors here
        ev(expr)
    with pytest.raises((pm.error, NotImplementedError)):
        ev(expr, numpy=False)


@pytest.mark.parametrize("expr", ["dense_track if dense_track > 0.2 else 2", "1 if START > 1000 else 2",
                                  "(START > 0) and dense_track", "not (dense_track > 0.2)", "max(START, 200)",
                                  "min(dense_track, 0.2)", "0 < dense_track < 0.3", "bool(dense_track) * 1.5"])
def test_truth_value_of_a_one_row_track_refused(expr, device):
    iv = pm.gintervals("chr1", 100, 150)
    with pytest.raises(pm.error):       # the C++ scan evaluates a whole buffer of rows
        pm.gextract(expr, iv, iterator=50, progress=False)
    with pytest.raises(NotImplementedError, match="truth value"):
        pm.gextract(expr, iv, iterator=50, device=device, progress=False)


@pytest.mark.parametrize("expr", ["(START,) == (START,)", "[dense_track] * 2", "(dense_track,) + (1,)"])
def test_operators_on_containers_of_tracks_refused(ev, expr):
    _refused(ev, expr)


# --------------------------------------------------------------------------- in and not in

@pytest.mark.parametrize("expr", ["dense_track in {1}", "START in [None]", "START in [[1]]",
                                  "dense_track not in {1: 2}",
                                  "1 in dense_track", "(START > 1000) in [True]", "None in [START]",
                                  "(START,) in {1}", "dense_track in np.array([1, 2])", "dense_track in 'a'",
                                  "START in (1, 2)"])
def test_in_with_tracks_raises(ev, expr):
    with pytest.raises((pm.error, NotImplementedError)):
        ev(expr, numpy=False)


@pytest.mark.parametrize("expr", ["(1 in [1, 2]) + START", "(3 not in {1: 2}) * dense_track", "dense_track is None",
                                  "(START is not None) + START", "0 < dense_track is not None"])
def test_in_and_is_without_track_values(ev, expr):
    if "0 <" in expr:
        with pytest.raises((pm.error, NotImplementedError)):
            ev(expr, numpy=False)
        return
    _check(ev, expr)


def test_in_with_tracks_in_gextract(device):
    iv = pm.gintervals("chr1", 0, 3000)
    for expr in ["dense_track in {1}", "START in [None]", "dense_track not in {1: 2}"]:
        with pytest.raises(pm.error):
            pm.gextract(expr, iv, iterator=50, progress=False)
        with pytest.raises((pm.error, NotImplementedError)):
            pm.gextract(expr, iv, iterator=50, device=device, progress=False)


# --------------------------------------------------------------------------- np.clip: numpy's Python int bounds

@pytest.mark.parametrize("expr", [
    f"np.clip({I8}, np.int16(300), 127)", f"np.clip({I8}, 200.5, 127)", f"np.clip({I8}, 1e300, 200)",
    "np.clip(START, np.float32(1e19), 2**63-1)", "np.clip(START // 100 - 20, np.inf, 2**63)",
    f"np.clip({U16}, np.int32(70000), 65535)", f"np.clip({I8}, -128, np.int16(5))", f"np.clip({I8}, -128, 127)",
    f"np.clip({I8}, -128, 0.5)", f"np.clip({U8}, 0, 255)", f"np.clip({U8}, 0, np.float32(1e3))",
    f"np.clip({U16}, 0, 65535)", f"np.clip({U32}, np.int64(5), 4294967295)", f"np.clip({I8}, min=-128, max=0.5)",
    f"np.clip({I8}, a_min=1.5, a_max=127)"])
def test_clip_drops_bounds_at_the_input_dtype_limits(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- signed integers against uint64

@pytest.mark.parametrize("op", ["<", "<=", ">", ">=", "==", "!="])
@pytest.mark.parametrize("v", ["np.uint64(2**63)", "np.uint64(2**63 - 1)", "np.uint64(2**64 - 1)",
                               "np.array(2**63, dtype=np.uint64)", "np.uint64(0)"])
def test_int64_against_uint64_exact(ev, op, v):
    _check(ev, f"{I64} {op} {v}")
    _check(ev, f"{v} {op} {I64N}")


@pytest.mark.parametrize("fn", ["less", "less_equal", "greater", "greater_equal", "equal", "not_equal"])
def test_int64_against_uint64_ufuncs(ev, fn):
    _check(ev, f"np.{fn}({I64}, np.uint64(2**63))")
    _check(ev, f"np.{fn}(np.uint64(2**63 - 1), {I64})")
    _check(ev, f"np.{fn}({I8}, np.uint64(2**64 - 1))")


# --------------------------------------------------------------------------- arguments taken by truth value

@pytest.mark.parametrize("expr", ["np.where(None, dense_track, 1)", "np.where('a', dense_track, 1)",
                                  "np.where('', START, 1)", "np.logical_and(dense_track, 'a')",
                                  "np.logical_or(b'', START)", "np.where({1}, START, 1)",
                                  "np.where(np.float32, START, 1)", "np.nan_to_num(START, nan=np.float32)",
                                  "np.where(np.add, dense_track, 1)", "np.where(..., START, 1)"])
def test_truth_value_arguments(ev, expr):
    _check(ev, expr)


@pytest.mark.parametrize("expr", ["START < None", "np.where(dense_track > 0.2, None, 1) + 1"])
def test_order_with_none_still_raises(ev, expr):
    with pytest.raises(TypeError):
        ev(expr)
    with pytest.raises((pm.error, TypeError, NotImplementedError)):
        ev(expr, numpy=False)


@pytest.mark.parametrize("expr", ["START == None", "dense_track != 'a'"])
def test_equality_with_none_still_constant(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- np.round of unsigned integers

@pytest.mark.parametrize("expr", [f"np.round({U32}, -1)", f"np.round({U16}, -2)", f"np.round({U32}, decimals=-3)"])
def test_round_unsigned_negative_decimals_refused(ev, expr):
    _refused(ev, expr)


@pytest.mark.parametrize("expr", [f"np.round({U8}, -1)", f"np.round({U32}, 1)", f"np.round({U16})",
                                  "np.round(START, -2)"])
def test_round_integers_kept(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- integer division by -1

@pytest.mark.parametrize("expr", ["START // 7", "START % -1", "START // -1", "np.fmod(START, -1)", "START // 0",
                                  "(START - 1000) % (START % 5 - 2)", "(START - 1000) // (START % 3 - 1)",
                                  f"{I8} // np.int8(-1)", f"{I8} % np.int8(-1)", f"np.fmod({I8}, (START > 1000) - 1)",
                                  f"{U8} // (START > 1000)", f"{U8} % 0"])
def test_integer_division_values(ev, expr):
    _check(ev, expr)


# --------------------------------------------------------------------------- builtins with vars on the CPU

@pytest.mark.parametrize("expr,lit", [("abs(dense_track) + k", "abs(dense_track) + 3"),
                                      ("int(k) + START", "int(3) + START"),
                                      ("float(k) * dense_track", "float(3) * dense_track"),
                                      ("max(1, 2) + k + START", "max(1, 2) + 3 + START"),
                                      ("round(f) + START", "round(2.5) + START"),
                                      ("bool(k) + START", "bool(3) + START"),
                                      ("min(k, 2) * dense_track", "min(3, 2) * dense_track")])
def test_builtins_with_vars_on_the_cpu(expr, lit, device):
    iv = pm.gintervals("chr1", 0, 3000)
    uvars = {"k": 3, "f": 2.5}
    ref = pm.gextract(lit, iv, iterator=50, progress=False)
    got = pm.gextract(expr, iv, iterator=50, vars=uvars, progress=False)
    dev = pm.gextract(expr, iv, iterator=50, vars=uvars, device=device, progress=False)
    np.testing.assert_array_equal(got.iloc[:, 3].to_numpy(), ref.iloc[:, 3].to_numpy())
    np.testing.assert_array_equal(dev.iloc[:, 3].to_numpy(), ref.iloc[:, 3].to_numpy())


# --------------------------------------------------------------------------- top-level 0-d array with vars

@pytest.mark.parametrize("call", [
    lambda e, v, d: pm.gsummary(e, IV, iterator=50, vars=v, device=d),
    lambda e, v, d: pm.gdist(e, [-1e9, 0, 1e9], intervals=IV, iterator=50, vars=v, device=d),
    lambda e, v, d: pm.gscreen(e, IV, iterator=50, vars=v, device=d),
    lambda e, v, d: pm.gextract(e, IV, iterator=50, vars=v, device=d, progress=False)])
@pytest.mark.parametrize("expr", ["a0", "np.where(True, a0, 1)", "np.asarray(k)", "ab"])
def test_top_level_zero_dim_array_with_vars_as_the_cpu(call, expr, device):
    uvars = {"a0": np.array(3), "ab": np.array(True), "k": 3}

    def run(device):
        try:
            return call(expr, uvars, device)
        except pm.error as ex:      # gscreen of a number
            return str(ex)
    want, got = run(None), run(device)
    if isinstance(want, str):
        assert got == want
    elif isinstance(want, pd.DataFrame):
        pd.testing.assert_frame_equal(got, want)
    elif isinstance(want, pd.Series):
        pd.testing.assert_series_equal(got, want)
    else:
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("expr", ["np.array(3)", "np.array(True)", "np.float64(3) + 0", "f64", "k", "a0 + 1"])
def test_top_level_numbers_broadcast(expr, device):
    uvars = {"a0": np.array(3), "f64": np.float64(3), "k": 3}
    a = pm.gsummary(expr, IV, iterator=50, vars=uvars)
    b = pm.gsummary(expr, IV, iterator=50, vars=uvars, device=device)
    pd.testing.assert_series_equal(a, b)


# --------------------------------------------------------------------------- iterator

def test_infinite_iterator_raises_pymisha_error(device):
    with pytest.raises(pm.error, match="Bin size of a fixed bin iterator .inf. must be positive"):
        pm.gextract("dense_track", IV, iterator=np.inf, device=device, progress=False)
