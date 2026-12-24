"""Calls from threads and forked processes (the call lock), the user's interval timer, the
max_data_size lift under threads, and the caller names an expression sees. Scripts that can hang
run in a subprocess under a timeout."""
import os
import signal
import subprocess
import sys
import textwrap
import threading

import pandas as pd
import pytest

import pymisha as pm

from _dbpath import TESTDB_ROOT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(pm.__file__)))
I1 = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 100], "end": [5000, 3000]})

PRELUDE = textwrap.dedent("""
    import os, sys, threading, time, warnings
    warnings.filterwarnings("ignore")
    import pymisha as pm
    pm.gsetroot(sys.argv[1]); pm.CONFIG["progress"] = False; pm.CONFIG["multitasking"] = False
    I1 = pm.gintervals(["chr1"], [0], [5000])
    inside = threading.Event(); release = threading.Event()

    class Blocker:
        __array_ufunc__ = None      # numpy leaves x + BLOCKER to __radd__ (NEP 13)

        def __radd__(self, x):
            inside.set()
            release.wait(30)
            return x

    BLOCKER = Blocker()

    def hold():
        pm.gintervals_quantiles("dense_track + BLOCKER", 0.5, I1)

    def blocker(x):
        inside.set()
        release.wait(30)
        return x

    def hold_fn():
        # a function of the caller in the expression, which CONFIG['validate_expressions'] False lets run
        pm.CONFIG["validate_expressions"] = False
        pm.gintervals_quantiles("blocker(dense_track)", 0.5, I1)

    def child_sum(mt=False):
        pm.CONFIG["multitasking"] = mt
        return float(pm.gsummary("dense_track", pm.gintervals_all())["Sum"])
""")


def _run(body, timeout=60):
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    r = subprocess.run([sys.executable, "-c", PRELUDE + textwrap.dedent(body), str(TESTDB_ROOT)],
                       capture_output=True, text=True, timeout=timeout, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


@pytest.mark.parametrize("hold", ["hold", "hold_fn"])
@pytest.mark.parametrize("mt", [False, True])
def test_fork_while_another_thread_is_in_a_call(mt, hold):
    out = _run(f"""
        ref = child_sum()
        th = threading.Thread(target={hold}); th.start()
        assert inside.wait(20)
        pid = os.fork()
        if pid == 0:
            try:
                v = child_sum({mt})
                os._exit(0 if v == ref else 4)
            except BaseException:
                os._exit(3)
        t0 = time.time()
        while time.time() - t0 < 20:
            p, st = os.waitpid(pid, os.WNOHANG)
            if p:
                print("child", os.waitstatus_to_exitcode(st))
                break
            time.sleep(0.02)
        else:
            os.kill(pid, 9); os.waitpid(pid, 0); print("child hung")
        release.set(); th.join()
    """)
    assert "child 0" in out


@pytest.mark.parametrize("hold", ["hold", "hold_fn"])
def test_multiprocessing_fork_pool_while_another_thread_is_in_a_call(hold):
    out = _run(f"""
        import multiprocessing as mp
        ref = child_sum()
        th = threading.Thread(target={hold}); th.start()
        assert inside.wait(20)
        pool = mp.get_context("fork").Pool(1)
        try:
            print("pool", pool.apply_async(child_sum).get(20) == ref)
        except mp.TimeoutError:
            print("pool hung")
        pool.terminate()
        release.set(); th.join()
    """)
    assert "pool True" in out


def test_at_fork_hook_calling_pymisha_in_multitasking_kids():
    out = _run("""
        pm.CONFIG["multitasking"] = True
        pm.CONFIG["min_scope4process"] = 1
        ALL = pm.gintervals_all()
        ref = float(pm.gsummary("dense_track", ALL, iterator=10)["Sum"])
        os.register_at_fork(after_in_child=lambda: pm.gintervals_all())
        print("same", float(pm.gsummary("dense_track", ALL, iterator=10)["Sum"]) == ref)
    """)
    assert "same True" in out


@pytest.mark.parametrize("hold", ["hold", "hold_fn"])
def test_ctrl_c_while_waiting_for_another_threads_call(hold):
    out = _run(f"""
        import signal
        th = threading.Thread(target={hold}); th.start()
        assert inside.wait(20)
        threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        t0 = time.time()
        try:
            pm.gsummary("dense_track", I1)
            print("no interrupt")
        except KeyboardInterrupt:
            print("KeyboardInterrupt", time.time() - t0 < 3)
        except BaseException as ex:
            print("other", repr(ex))
        release.set(); th.join()
        print("after", float(pm.gsummary("dense_track", I1)["Sum"]) > 0)
    """)
    assert "KeyboardInterrupt True" in out
    assert "after True" in out


def test_a_call_keeps_the_users_interval_timer():
    old = signal.signal(signal.SIGALRM, lambda *a: None)
    try:
        signal.setitimer(signal.ITIMER_REAL, 50, 50)
        pm.gintervals_all()
        pm.gsummary("dense_track", I1)
        left, interval = signal.getitimer(signal.ITIMER_REAL)
        assert 0 < left <= 50
        assert interval == 50
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def test_max_data_size_kept_under_threads():
    prev = pm.CONFIG.get("max_data_size")
    pm.gvtrack_create("r9f_vmx", "dense_track", "max")
    seen = set()
    errors = []
    try:
        pm.CONFIG["max_data_size"] = 1_000_000

        def loop():
            try:
                for _ in range(40):
                    pm.gintervals_summary("r9f_vmx", I1, iterator=100)
                    pm.gpartition("r9f_vmx", [-1e9, 0.1, 1e9], I1, iterator=100)
            except Exception as ex:  # pragma: no cover - reported below
                errors.append(ex)

        stop = threading.Event()

        def watch():
            while not stop.is_set():
                seen.add(pm.CONFIG.get("max_data_size"))

        ths = [threading.Thread(target=loop) for _ in range(2)]
        w = threading.Thread(target=watch)
        w.start()
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        stop.set()
        w.join()
        assert not errors, errors
        assert pm.CONFIG["max_data_size"] == 1_000_000
        assert seen == {1_000_000}
    finally:
        pm.CONFIG["max_data_size"] = prev
        pm.gvtrack_rm("r9f_vmx")


def test_max_data_size_lift_is_for_the_calling_thread_only():
    from pymisha import _shared
    prev = pm.CONFIG.get("max_data_size")
    pm.CONFIG["max_data_size"] = 1000
    try:
        got = []
        with _shared._no_max_data_size():
            assert _shared._config_limit("max_data_size") == _shared._NO_LIMIT
            t = threading.Thread(target=lambda: got.append(_shared._config_limit("max_data_size")))
            t.start()
            t.join()
            assert pm.CONFIG["max_data_size"] == 1000
        assert got == [1000]
        assert _shared._config_limit("max_data_size") == 1000
    finally:
        pm.CONFIG["max_data_size"] = prev


# Caller names: the calling frame's locals (with the closure variables it holds), then its
# module's globals; never a variable of an enclosing function taken from the stack.
R9K = 1.0


def _rec_outer(n, f=None):
    R9K = 10.0 * n  # noqa: N806 - a local of each activation

    def inner():
        return pm.gsummary("dense_track * R9K", I1)["Sum"]
    assert R9K
    if f is not None:
        return f()
    return _rec_outer(n + 1, inner)


def test_function_of_another_activation_does_not_take_its_variable():
    # R: the activation that defined inner (k = 10). inner does not use R9K itself, and the
    # module's R9K = 1 is not its value either: a name error, never 20 or 1
    with pytest.raises(Exception, match="R9K"):
        _rec_outer(1)
    for f in ("gextract", "gintervals_quantiles", "gpartition"):
        def outer():
            R9K = 5.0  # noqa: N806

            def inner():
                if f == "gextract":
                    return pm.gextract("dense_track * R9K", I1)
                if f == "gintervals_quantiles":
                    return pm.gintervals_quantiles("dense_track * R9K", 0.5, I1)
                return pm.gpartition("dense_track * R9K", [-1e9, 0.1, 1e9], I1)
            assert R9K
            return inner()
        with pytest.raises(Exception, match="R9K"):
            outer()


def test_module_variable_without_an_enclosing_local_of_that_name_is_seen():
    def outer():
        other = 5.0
        assert other

        def inner():
            return pm.gsummary("dense_track * R9K", I1)["Sum"]
        return inner()

    assert outer() == pytest.approx(pm.gsummary("dense_track", I1)["Sum"])


def test_enclosing_variable_not_used_by_the_calling_function_is_a_name_error():
    def outer():
        r9_only_enclosing = 3.0
        assert r9_only_enclosing

        def f():
            return pm.gsummary("dense_track * r9_only_enclosing", I1)
        return f()

    with pytest.raises(Exception, match="r9_only_enclosing"):
        outer()

    def outer_ref():
        r9_used = 3.0

        def f():
            assert r9_used
            return pm.gsummary("dense_track * r9_used", I1)["Sum"]
        return f()

    assert outer_ref() == pytest.approx(3 * pm.gsummary("dense_track", I1)["Sum"])


def test_signal_handler_calling_pymisha_while_calls_run():
    # the user's interval timer is kept, so its handler runs inside calls, also while one starts
    out = _run("""
        import signal
        ALL = pm.gintervals_all()
        ref = float(pm.gsummary("sparse_track", I1)["Sum"])
        hits = []
        def handler(s, f):
            hits.append(float(pm.gsummary("sparse_track", I1)["Sum"]))
            # set again here: on a busy machine the call takes longer than an interval, and handlers
            # that start inside one another never end
            if armed:
                signal.setitimer(signal.ITIMER_REAL, 0.002)
        armed = True
        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, 0.002)
        vals = set()
        t0 = time.time()
        while time.time() - t0 < 3:
            vals.add(float(pm.gsummary("np.sin(dense_track) + dense_track", ALL, iterator=5)["Sum"]))
            vals.add(float(pm.gintervals_quantiles("np.sin(dense_track)", 0.5, I1).iloc[0, -1]))
        armed = False
        signal.setitimer(signal.ITIMER_REAL, 0)
        print("hits", len(hits) > 0, all(x == ref for x in hits), len(vals))
    """)
    assert "hits True True 2" in out
