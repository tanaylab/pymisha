"""Settings a call changes for its own thread only (multitasking off for a DataFrame iterator, the
progress callback), a signal handler's exception inside a scan that evaluates Python, and the
caller names an expression sees from a class body or a generator expression."""
import os
import subprocess
import sys
import textwrap
import threading

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(pm.__file__)))
I1 = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 100], "end": [5000, 3000]})


def _run(body, timeout=120):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(body), str(TESTDB_ROOT)],
                       capture_output=True, text=True, timeout=timeout, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_dataframe_iterator_does_not_change_multitasking_under_threads():
    prev = pm.CONFIG.get("multitasking")
    it = pm.gintervals(["chr1", "chr1"], [100, 3000], [2000, 9000])
    ref = pm.giterator_intervals("dense_track", I1, iterator=it)
    errors, seen = [], set()
    try:
        pm.CONFIG["multitasking"] = True

        def loop():
            try:
                for _ in range(150):
                    got = pm.giterator_intervals("dense_track", I1, iterator=it)
                    pd.testing.assert_frame_equal(got, ref)
                    seen.add(pm.CONFIG.get("multitasking"))
            except Exception as ex:  # pragma: no cover - reported below
                errors.append(ex)

        ths = [threading.Thread(target=loop) for _ in range(2)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        assert not errors, errors
        assert pm.CONFIG["multitasking"] is True
        assert seen == {True}
    finally:
        pm.CONFIG["multitasking"] = prev


def test_multitasking_off_is_for_the_calling_thread_only():
    prev = pm.CONFIG.get("multitasking")
    pm.CONFIG["multitasking"] = True
    try:
        got = []
        with _shared._config_no_mt(np.array([1])):
            assert _shared._config_multitasking() is False
            t = threading.Thread(target=lambda: got.append(_shared._config_multitasking()))
            t.start()
            t.join()
            assert pm.CONFIG["multitasking"] is True
        assert got == [True]
        assert _shared._config_multitasking() is True
    finally:
        pm.CONFIG["multitasking"] = prev


def test_progress_callback_is_for_the_calling_thread_only():
    def cb(done, total, pct):
        pass
    got = []
    with _shared._progress_context(cb) as c:
        assert c is cb and _shared._thread_progress_cb() is cb
        t = threading.Thread(target=lambda: got.append(_shared._thread_progress_cb()))
        t.start()
        t.join()
        assert "_progress_cb" not in pm.CONFIG
    assert got == [None]
    assert _shared._thread_progress_cb() is None


@pytest.mark.parametrize("mt", [False, True])
def test_progress_callbacks_of_threads_get_their_own_calls(mt):
    prev = pm.CONFIG.get("multitasking")
    pm.CONFIG["multitasking"] = mt
    calls: dict[int, list] = {0: [], 1: []}
    errors = []
    try:
        def loop(i):
            try:
                for _ in range(20):
                    pm.gsummary("dense_track", pm.gintervals_all(), iterator=1,
                                progress=lambda *a, i=i: calls[i].append((threading.get_ident(), a)))
            except Exception as ex:  # pragma: no cover - reported below
                errors.append(ex)

        ths = [threading.Thread(target=loop, args=(i,)) for i in range(2)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        assert not errors, errors
        assert "_progress_cb" not in pm.CONFIG
        for i, t in enumerate(ths):
            assert calls[i], i
            assert {tid for tid, _ in calls[i]} == {t.ident}
            assert sum(a[2] == 100 for _, a in calls[i]) == 20
    finally:
        pm.CONFIG["multitasking"] = prev


def test_signal_handler_exception_inside_a_python_scan_is_not_lost():
    # np.sin is evaluated by Python, not in C++; with eval_buf_size 1 most of the scan runs numpy.errstate's code, where the handler runs
    out = _run("""
        import signal, sys, time, warnings
        warnings.filterwarnings("ignore")
        import numpy as np
        import pymisha as pm
        pm.gsetroot(sys.argv[1]); pm.CONFIG["progress"] = False; pm.CONFIG["multitasking"] = False
        pm.CONFIG["eval_buf_size"] = 1
        np.seterr(all="warn")
        I = pm.gintervals(["chr1"], [0], [100000])
        full = 1e9      # the first scan can be much slower than the others
        for _ in range(3):
            t = time.time(); pm.gscreen("np.sin(dense_track) > 0.2", I, iterator=1); full = min(full, time.time() - t)

        class Timeout(Exception):
            pass

        fired = []

        def user(s, f):
            fired.append(1)
            raise Timeout

        def ctrl_c(s, f):
            fired.append(1)
            signal.default_int_handler(s, f)

        for h in (user, ctrl_c):
            signal.signal(signal.SIGALRM, h)
            for i in range(10):
                fired.clear()
                signal.setitimer(signal.ITIMER_REAL, full * (0.1 + 0.08 * i))
                try:
                    pm.gscreen("np.sin(dense_track) > 0.2", I, iterator=1)
                    r = "LOST" if fired else "late"
                except (pm.error, Timeout, KeyboardInterrupt):
                    r = "raised"
                signal.setitimer(signal.ITIMER_REAL, 0)
                print(h.__name__, r, "errstate", np.geterr()["divide"])
    """)
    assert "LOST" not in out, out
    # the user's numpy error state is restored after an interrupted scan too
    assert "errstate ignore" not in out and out.count("errstate warn") == 20, out
    assert out.count("raised") >= 10, out


# Caller names from a class body or a generator expression: the variables of the function frame
# that runs it, as Python's scoping gives them; never those of another frame.
R10K = 1.0


def _sum(e):
    return float(pm.gsummary(e, I1)["Sum"])


def test_class_body_in_a_function_sees_the_functions_variables():
    base = _sum("dense_track")

    def f():
        R10K = 5.0  # noqa: F841, N806

        class C:
            a = float(pm.gsummary("dense_track * R10K", I1)["Sum"])
            b = float(pm.gextract("dense_track * R10K", I1).iloc[:, 3].sum())
            c = float(pm.gintervals_quantiles("dense_track * R10K", 0.5, I1).iloc[0, -1])

            class D:     # the class scope of C is not seen from D, as in Python
                R10K = 2.0  # noqa: N815

                class E:
                    a = float(pm.gsummary("dense_track * R10K", I1)["Sum"])
        return C
    C = f()
    assert C.a == pytest.approx(5 * base)
    assert C.b == pytest.approx(5 * base)
    assert C.c == pytest.approx(5 * float(pm.gintervals_quantiles("dense_track", 0.5, I1).iloc[0, -1]))
    assert C.D.E.a == pytest.approx(5 * base)

    def own():
        R10K = 5.0  # noqa: F841, N806

        class C:
            R10K = 3.0  # noqa: N815
            a = float(pm.gsummary("dense_track * R10K", I1)["Sum"])
        return C.a
    assert own() == pytest.approx(3 * base)


def test_generator_expression_in_a_function_sees_the_functions_variables():
    base = _sum("dense_track")
    ivs = [I1.iloc[:1], I1.iloc[1:]]

    def f():
        thr = 0.2  # noqa: F841
        R10K = 7.0  # noqa: F841, N806
        got = pd.concat(pm.gextract("dense_track > thr", iv) for iv in ivs)
        s = sum(float(pm.gsummary("dense_track * R10K", iv)["Sum"]) for iv in [I1])
        nested = list(list(float(pm.gsummary("dense_track * R10K", I1)["Sum"]) for _ in [0]) for _ in [0])  # noqa: C400
        q = list(float(pm.gintervals_quantiles("dense_track * R10K", 0.5, I1).iloc[0, -1]) for _ in [0])  # noqa: C400
        return got, s, nested, q
    got, s, nested, q = f()
    ref = pd.concat(pm.gextract("dense_track > 0.2", iv) for iv in ivs)
    pd.testing.assert_frame_equal(got.set_axis(ref.columns, axis=1).reset_index(drop=True), ref.reset_index(drop=True))
    assert got.columns[3] == "dense_track > thr"
    assert s == pytest.approx(7 * base)
    assert nested == [[pytest.approx(7 * base)]]
    assert q == [pytest.approx(7 * float(pm.gintervals_quantiles("dense_track", 0.5, I1).iloc[0, -1]))]

    def in_class():
        R10K = 4.0  # noqa: F841, N806

        class C:
            R10K = 2.0  # noqa: N815
            v = list(float(pm.gsummary("dense_track * R10K", I1)["Sum"]) for _ in [0])  # noqa: C400
        return C.v
    assert in_class() == [pytest.approx(4 * base)]


def test_nested_function_lambda_and_returned_generator_keep_the_name_error():
    def lam():
        R10K = 9.0  # noqa: N806
        assert R10K
        return (lambda: pm.gsummary("dense_track * R10K", I1))()

    def nested():
        R10K = 9.0  # noqa: N806
        assert R10K

        def h():
            return list(pm.gsummary("dense_track * R10K", I1) for _ in [0])  # noqa: C400
        return h()

    def make():
        R10K = 6.0  # noqa: N806
        assert R10K
        return (pm.gsummary("dense_track * R10K", I1) for _ in [0])

    for f in (lam, nested, lambda: list(make())):
        with pytest.raises(Exception, match="R10K"):
            f()
