"""Name resolution in track expressions: lexical from the user's calling frame (its locals, then its
module's globals, never the locals of the functions that called it), the expression builtins abs,
min, max, round, float, int and bool on every path, names inside a lambda of an expression (with
CONFIG['validate_expressions'] False; refused otherwise), and gcor's rule of no caller variable
under threads. R misha is the reference."""
import threading
import time

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

I1 = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 100], "end": [5000, 3000]})
I2 = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [1000, 5000], "end": [9000, 30000]})
R8W = 1.0       # a module variable that a local of an outer caller must not replace
R8_ZERO = 0.0


def _rm(name):
    if pm.gtrack_exists(name):
        pm.gtrack_rm(name, force=True)


def _inner_values():
    """Values of expressions naming R8W, from a function whose caller has a local R8W."""
    out = {}
    try:
        pm.gtrack_create("r8f_tw", "", "dense_track * R8W")
        out["gtrack_create"] = np.nansum(pm.gextract("r8f_tw", I1)["r8f_tw"])
        pm.gtrack_create("r8f_tm", "", "dense_track")
        pm.gtrack_modify("r8f_tm", "r8f_tm * R8W", I1)
        out["gtrack_modify"] = np.nansum(pm.gextract("r8f_tm", I1)["r8f_tm"])
    finally:
        _rm("r8f_tw")
        _rm("r8f_tm")
    out["gextract"] = np.nansum(pm.gextract("dense_track * R8W", I1).iloc[:, 3])
    out["gsummary"] = pm.gsummary("dense_track * R8W", I1)["Sum"]
    out["gintervals_quantiles"] = list(pm.gintervals_quantiles("dense_track * R8W", 0.5, I1).iloc[:, 3])
    out["gpartition"] = len(pm.gpartition("dense_track * R8W", [-1e9, 0.1, 1e9], I1))
    out["gsample"] = np.nansum(pm.gsample("dense_track * R8W", 10**6, I1))
    return out


def test_an_outer_callers_local_does_not_replace_a_module_variable():
    def outer():
        R8W = 100.0  # noqa: N806 - a local of the calling function, not visible to _inner_values
        assert R8W
        return _inner_values()

    # R (outer <- function() { w <- 100; inner() }): the global w = 1 for each
    got = outer()
    assert got["gtrack_create"] == pytest.approx(9.137778, abs=1e-5)
    assert got["gtrack_modify"] == pytest.approx(9.137778, abs=1e-5)
    assert got["gextract"] == pytest.approx(9.137778, abs=1e-5)
    assert got["gsummary"] == pytest.approx(9.137778, abs=1e-5)
    assert got["gintervals_quantiles"] == pytest.approx([0.04, 0.06], abs=1e-6)
    assert got["gpartition"] == 42
    assert got["gsample"] == pytest.approx(9.137778, abs=1e-5)


def test_an_outer_callers_local_is_not_seen():
    def inner():
        return pm.gsummary("dense_track * r8_only_outer", I1)

    def outer():
        r8_only_outer = 2.0
        assert r8_only_outer
        return inner()

    with pytest.raises(Exception, match="r8_only_outer"):
        outer()


def test_closure_variable_of_the_calling_frame():
    k = 2.0

    def inner():
        assert k                # a free variable of inner: one of its locals
        return pm.gsummary("dense_track * k", I1)["Sum"]

    assert inner() == pytest.approx(2 * pm.gsummary("dense_track", I1)["Sum"])


def _apply(f):
    k = 100.0       # a local of the function that calls f: not seen
    assert k
    return f()


def test_function_defined_in_the_caller_sees_the_locals_it_uses():
    """A function defined in the caller sees the caller's k when it uses k itself (a closure
    variable, as R's lexical scope); one that does not use it gets a name error, never a value
    taken from a frame up the stack."""
    ref = 3 * pm.gsummary("dense_track", I1)["Sum"]

    def user():
        k = 3.0

        def f():
            assert k
            return pm.gsummary("dense_track * k", I1)["Sum"]

        def g():
            def h():
                assert k
                return pm.gsummary("dense_track * k", I1)["Sum"]
            return h()

        lam = lambda: k and pm.gsummary("dense_track * k", I1)["Sum"]  # noqa: E731
        # called by another function, as a callback
        cb = _apply(lambda: k and pm.gsummary("dense_track * k", I1)["Sum"])
        return [f(), g(), lam(), cb]

    assert user() == pytest.approx([ref] * 4)

    def user_unused():
        k = 3.0
        assert k
        out = []
        for call in (lambda: pm.gsummary("dense_track * k", I1),
                     lambda: list(pm.gsummary("dense_track * k", I1) for _ in range(1)),
                     lambda: _apply(lambda: pm.gsummary("dense_track * k", I1))):
            with pytest.raises(Exception, match="Track k does not exist|'k' is not defined"):
                call()
            out.append(True)
        return out

    assert user_unused() == [True] * 3

    def recurse(n):
        # a recursive call is not a function defined in its caller
        if n == 0:
            return pm.gsummary("dense_track * r8_rec", I1)
        r8_rec = 1.0
        assert r8_rec
        return recurse(n - 1)

    with pytest.raises(Exception, match="r8_rec"):
        recurse(1)


EXPRS = ["abs(dense_track)", "round(2.6) * dense_track", "float(2) * dense_track",
         "min(2, 3) * dense_track", "max(2, 3) * dense_track", "int(2) * dense_track", "bool(1) * dense_track"]


def _paths(e):
    return [pm.gsummary(e, I2, iterator=1000)["Sum"],
            pm.gsummary(f"({e}) + zz", I2, iterator=1000, vars={"zz": 0})["Sum"],
            pm.gsummary(e, I2, iterator=1000, device="cpu")["Sum"],
            np.nansum(pm.gextract(e, I2, iterator=1000).iloc[:, 3]),
            pm.gintervals_quantiles(e, 0.5, I2, iterator=1000).iloc[:, 3].sum()]


@pytest.mark.parametrize("e", EXPRS)
def test_caller_names_do_not_replace_expression_builtins(e):
    pytest.importorskip("torch")
    ref = _paths(e)

    def fn():
        abs = round = float = min = max = int = bool = lambda *a: 13  # noqa: A001, E731
        assert abs and round and float and min and max and int and bool
        return _paths(e)

    def fn5():
        abs = round = float = min = max = int = bool = 5  # noqa: A001 - not functions (R skips them)
        assert abs and round and float and min and max and int and bool
        return _paths(e)

    np.testing.assert_allclose(fn(), ref, rtol=1e-12)
    np.testing.assert_allclose(fn5(), ref, rtol=1e-12)
    np.testing.assert_allclose(ref[1:3], [ref[0]] * 2, rtol=1e-6)   # the device in float32
    assert ref[3] == pytest.approx(ref[0])


def _refused_as_by_gextract(e, call):
    with pytest.raises(ValueError, match="^Unsafe expression") as want:
        pm.gextract(e, I1, iterator=100)
    with pytest.raises(ValueError) as got:
        call()
    assert str(got.value) == str(want.value)


def test_lambda_in_an_expression_resolves_as_the_expression(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    w = 3.0
    assert w
    # the caller's local in a lambda body, as at the top level of the expression
    a = pm.gintervals_quantiles("dense_track + (lambda: w)()", 0.5, I1)
    b = pm.gintervals_quantiles("dense_track + 3.0", 0.5, I1)
    pd.testing.assert_frame_equal(a, b)
    # a track named in a lambda body
    a = pm.gintervals_quantiles("(lambda: dense_track)() * 2", 0.5, I1)
    b = pm.gintervals_quantiles("dense_track * 2", 0.5, I1)
    pd.testing.assert_frame_equal(a, b)


def test_gcor_lambda_sees_no_caller_variable(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    w = 3.0
    assert w
    import __main__
    __main__.r8_main_w = 3.0        # as a variable at the top level of a script
    try:
        for e in ("dense_track + (lambda: w)()", "dense_track + (lambda: R8_ZERO)()",
                  "dense_track + (lambda: r8_main_w)()"):
            with pytest.raises(Exception, match="is not defined"):
                pm.gcor(e, "sparse_track", intervals=I1, iterator=100)
    finally:
        del __main__.r8_main_w


def test_lambda_in_an_expression_is_refused():
    w = 3.0
    assert w
    for e in ("dense_track + (lambda: w)()", "(lambda: dense_track)() * 2"):
        _refused_as_by_gextract(e, lambda e=e: pm.gintervals_quantiles(e, 0.5, I1))


def test_gcor_refuses_a_lambda():
    w = 3.0
    assert w
    for e in ("dense_track + (lambda: w)()", "dense_track + (lambda: R8_ZERO)()"):
        _refused_as_by_gextract(e, lambda e=e: pm.gcor(e, "sparse_track", intervals=I1, iterator=100))


def _run_threads(target, other, seconds=1.5):
    stop = threading.Event()
    errors = []

    def loop():
        try:
            while not stop.is_set():
                other()
        except Exception as ex:  # pragma: no cover - reported below
            errors.append(ex)

    th = threading.Thread(target=loop)
    th.start()
    try:
        t0 = time.time()
        n = 0
        while time.time() - t0 < seconds:
            target()
            n += 1
    finally:
        stop.set()
        th.join()
    assert not errors, errors
    return n


def test_gcor_in_another_thread_does_not_hide_caller_names():
    ref_q = pm.gintervals_quantiles("dense_track * 3.0", 0.5, I1)
    ref_p = pm.gpartition("dense_track * 3.0", [-1e9, 0.1, 1e9], I1)
    every = pm.gintervals_all()

    def user():
        k = 3.0
        assert k
        pd.testing.assert_frame_equal(pm.gintervals_quantiles("dense_track * k", 0.5, I1), ref_q)
        pd.testing.assert_frame_equal(pm.gpartition("dense_track * k", [-1e9, 0.1, 1e9], I1), ref_p)

    with _no_multitasking():
        _run_threads(user, lambda: pm.gcor("dense_track * 2 + np.sin(dense_track)", "dense_track",
                                           intervals=every, iterator=1))


@pytest.mark.parametrize("validate", [True, False])
def test_gcor_sees_no_caller_names_while_another_gcor_ends(validate, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", validate)

    def refused():
        k = 3.0
        assert k
        with pytest.raises(Exception, match="Track k does not exist" if validate else "'k' is not defined"):
            pm.gcor("dense_track * k", "sparse_track", intervals=I2, iterator=100)

    with _no_multitasking():
        _run_threads(refused, lambda: pm.gcor("dense_track * 2", "sparse_track", intervals=I2, iterator=100))


class _no_multitasking:
    def __enter__(self):
        self.prev = pm.CONFIG["multitasking"]
        pm.CONFIG["multitasking"] = False

    def __exit__(self, *a):
        pm.CONFIG["multitasking"] = self.prev


class _CallsPymisha:
    """x + CALLS_PYMISHA is x, and calls pymisha: numpy leaves the addition to __radd__ (NEP 13).
    An expression cannot call a function, but the operators of a variable run its code."""
    __array_ufunc__ = None

    def __radd__(self, x):
        pm.gsummary("sparse_track", I1)
        return x


CALLS_PYMISHA = _CallsPymisha()


def _calls_pymisha(x):
    pm.gsummary("sparse_track", I1)
    return x


@pytest.mark.parametrize("expr", ["(dense_track + CALLS_PYMISHA) * 2", "_calls_pymisha(dense_track) * 2"])
def test_threads_with_a_pymisha_call_nested_in_an_expression(expr, monkeypatch):
    # a function of the caller is called with CONFIG['validate_expressions'] False only
    monkeypatch.setitem(pm.CONFIG, "validate_expressions", "_calls" not in expr)
    ref = pm.gintervals_quantiles("dense_track * 2", 0.5, I1)

    def user():
        pd.testing.assert_frame_equal(pm.gintervals_quantiles(expr, 0.5, I1), ref)

    with _no_multitasking():
        _run_threads(user, lambda: pm.gintervals_quantiles("dense_track * 2 + np.sin(dense_track)", 0.5, I1,
                                                           iterator=1), seconds=1)
