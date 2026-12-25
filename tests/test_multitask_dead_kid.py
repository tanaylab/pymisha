"""A forked process of a multitasking call that is killed is an error of the call, never a result
without its part: also where the session cannot read its exit status, since it ignores SIGCHLD or
another thread of it reaps its children. Each case runs in a Python process of its own, whose
signal handling it changes; another process sends the signal, since the call holds the GIL."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

SRC = str(Path(__file__).resolve().parent.parent)
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="finds the processes in /proc")

CHROMS, SIZE, BIN = 4, 2_000_000, 20

# Sends a signal to a process that the parent forks, a while after it started
KILLER = r"""
import os, sys, time
pid, sig, delay = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
def kids():
    out = set()
    for task in os.listdir(f"/proc/{pid}/task"):
        try:
            out |= {int(k) for k in open(f"/proc/{pid}/task/{task}/children").read().split()}
        except OSError:
            pass
    return out - {os.getpid()}
old = kids()
print("ready", flush=True)
until = time.time() + 60
while time.time() < until:
    new = sorted(kids() - old)
    if len(new) > 1:
        time.sleep(delay)
        os.kill(new[1], sig)
        print("sent", time.time(), flush=True)
        break
    time.sleep(0.001)
"""

HEAD = r"""
import json, os, signal, subprocess, sys, threading, time
root, mode = sys.argv[1], sys.argv[2]
import pymisha as pm
from pymisha import _shared
KILLER = open(root + "/killer.py").read()

def with_a_kid_killed(call, sig=signal.SIGKILL, delay=0.1):
    p = subprocess.Popen([sys.executable, "-c", KILLER, str(os.getpid()), str(int(sig)), str(delay)],
                         stdout=subprocess.PIPE, text=True)
    p.stdout.readline()
    try:
        call()
        res = "returned"
    except Exception as e:
        res = str(e)
    ended = time.time()
    sent = p.stdout.readline().split()
    p.wait()
    assert sent, "no process was signaled"
    return res, ended - float(sent[1])

pm.gdb_init(root + "/db")
pm.CONFIG.update(progress=False, max_processes=4)
pm.gvtrack_create("v", "d1", "quantile", 0.5)
pm.gvtrack_iterator("v", sshift=-2000, eshift=2000)     # slow, for the processes to be alive a while
genome = pm.gintervals_all()
if mode == "ignore":
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)
if mode == "reaper":
    def reap():
        while True:
            try:
                os.waitpid(-1, 0)
            except ChildProcessError:
                time.sleep(0.001)
    threading.Thread(target=reap, daemon=True).start()
"""


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    root = tmp_path_factory.mktemp("dead_kid")
    (root / "killer.py").write_text(KILLER)
    db = root / "db"
    (db / "tracks").mkdir(parents=True)
    (db / "seq").mkdir()
    (db / "chrom_sizes.txt").write_text("".join(f"{i + 1}\t{SIZE}\n" for i in range(CHROMS)))
    rng = np.random.default_rng(60427)
    for i in range(CHROMS):
        (db / "seq" / f"chr{i + 1}.seq").write_bytes(b"A" * SIZE)
        for name in ("d1", "d2"):
            (db / "tracks" / f"{name}.track").mkdir(exist_ok=True)
            with open(db / "tracks" / f"{name}.track" / f"chr{i + 1}", "wb") as f:
                f.write(np.array([BIN], dtype="<u4").tobytes())
                f.write((1 + rng.random(SIZE // BIN)).astype("<f4").tobytes())
    return root


def _run(root, mode, body, **kw):
    out = subprocess.run([sys.executable, "-c", HEAD + textwrap.dedent(body), str(root), mode], capture_output=True,
                         text=True, timeout=300, env={**os.environ, "PYTHONPATH": SRC}, **kw)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.splitlines()[-1])


@pytest.mark.parametrize("sig", ["SIGKILL", "SIGTERM"])
@pytest.mark.parametrize("mode", ["default", "ignore", "reaper"])
def test_a_killed_kid_is_an_error(root, mode, sig):
    res = _run(root, mode, f"""
        E = "v+d2"
        kw = dict(iterator=20, progress=False)
        def create(name, call):
            call(name)
        calls = {{
            "gextract": lambda: pm.gextract(E, genome, **kw),
            "gscreen": lambda: pm.gscreen(E + ">3", genome, **kw),
            "gsummary": lambda: pm.gsummary(E, genome, **kw),
            "gquantiles": lambda: pm.gquantiles(E, 0.5, genome, **kw),
            "gdist": lambda: pm.gdist(E, [-9, 1, 9], intervals=genome, **kw),
            "gcor": lambda: pm.gcor("d1", "v", intervals=genome, iterator=20),
            "gtrack_create": lambda: pm.gtrack_create("made", "x", E, iterator=20),
            "gtrack_smooth": lambda: pm.gtrack_smooth("made", "x", E, 200, iterator=20),
        }}
        res = {{name: with_a_kid_killed(call, signal.{sig})[0] for name, call in calls.items()}}
        res["made"] = pm.gtrack_exists("made") or os.path.exists(root + "/db/tracks/made.track")
        print(json.dumps(res))
    """)
    assert res.pop("made") is False
    assert len(res) == 8
    for name, msg in res.items():
        assert "ended unexpectedly" in msg, (name, msg)
    if mode == "default":
        assert all(f"(signal {9 if sig == 'SIGKILL' else 15})" in msg for msg in res.values())


@pytest.mark.parametrize("mode", ["default", "ignore", "reaper"])
def test_a_multitasking_call_works_without_exit_statuses(root, mode):
    res = _run(root, mode, """
        res = {}
        for multitasking in (False, True):
            pm.CONFIG["multitasking"] = multitasking
            res[multitasking] = [pm.gextract("d1+d2", genome, iterator=20)["d1+d2"].sum(),
                                 pm.gsummary("d1", genome).tolist()]
        try:
            pm.gextract("d1", genome, iterator=20, progress=False) and None
        except ValueError:
            pass
        pm.CONFIG["max_data_size"] = 1000
        try:
            pm.gscreen("d1>1.5", genome, iterator=20)
            err = "returned"
        except Exception as e:
            err = str(e)
        print(json.dumps([res[False], res[True], err]))
    """)
    assert res[0][0] == res[1][0]
    np.testing.assert_allclose(res[0][1], res[1][1], rtol=1e-12)
    assert "max_data_size" in res[2]    # an error of the processes' own keeps its message


@pytest.mark.parametrize("mode", ["default", "ignore", "reaper"])
def test_a_killed_python_worker_is_an_error(root, mode):
    res = _run(root, mode, """
        def work(i):
            time.sleep(0.05 if i % 4 == 0 else 1.5)
            return i
        ended = []
        res = [with_a_kid_killed(lambda: _shared._map_forked(work, list(range(4)), 4))[0],
               with_a_kid_killed(lambda: _shared._each_forked(work, list(range(4)), 4,
                                                              lambda i, ok, r: ended.append(ok)))[0]]
        print(json.dumps([res, sorted(map(str, ended)), _shared._map_forked(lambda i: i, list(range(8)), 4)]))
    """)
    assert "ended unexpectedly" in res[0][0]
    assert res[0][1] == "returned"      # done() is told
    assert res[1] == ["None", "True", "True", "True"]
    assert res[2] == list(range(8))


def test_the_other_kids_are_stopped_at_once_whatever_the_session_does_with_sigterm(root):
    ended = _run(root, "default", """
        signal.signal(signal.SIGTERM, lambda *a: None)
        pm.gvtrack_iterator("v", sshift=-20000, eshift=20000)
        msg, seconds = with_a_kid_killed(lambda: pm.gextract("v+d2", genome, iterator=20, progress=False))
        assert "ended unexpectedly" in msg, msg
        def fail(i, ok, r):
            raise ValueError("stop")
        t = time.time()
        try:
            _shared._each_forked(lambda i: time.sleep(30 * i), [0, 1, 1], 3, fail)
        except ValueError:
            pass
        print(json.dumps([seconds, time.time() - t]))
    """)
    assert ended[0] < 5
    assert ended[1] < 15


def test_a_ctrl_c_that_the_session_ignores_does_not_stop_its_kids(root):
    rows = _run(root, "default", """
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        got = []
        msg, _ = with_a_kid_killed(lambda: got.append(len(pm.gextract("v+d2", genome, iterator=20, progress=False))),
                                   signal.SIGINT)
        assert msg == "returned", msg
        print(json.dumps(got[0]))
    """)
    assert rows == CHROMS * SIZE // BIN


def test_sampled_quantiles_with_warnings_as_errors_raise_the_warning(root):
    res = _run(root, "default", """
        import warnings
        pm.CONFIG["max_data_size"] = 10000
        res = []
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            for multitasking in (False, True):
                pm.CONFIG["multitasking"] = multitasking
                for f in (pm.gquantiles, pm.gintervals_quantiles):
                    try:
                        f("d1", 0.5, genome, iterator=5)
                        res.append("returned")
                    except Exception as e:
                        res.append([type(e).__name__, str(e)])
        print(json.dumps(res))
    """)
    assert [r[0] for r in res] == ["RuntimeWarning"] * 4, res
    assert all("quantiles are approximate" in r[1] for r in res)


def test_a_column_name_that_utf8_cannot_hold(root):
    res = _run(root, "default", r"""
        import pandas as pd
        iv = genome.iloc[:2].copy()
        iv["x"] = 1.5
        iv.columns = pd.Index(["chrom", "start", "end", "x\udce9"], dtype=object)
        res = [pm.gsummary("d1", iv).iloc[0], len(pm.gextract("d1", iv, iterator=100000)), len(pm.gseq_extract(iv))]
        for call in (lambda: pm.gintervals_neighbors(iv, iv),
                     lambda: (pm.gvtrack_create("w", iv, "avg"), pm.gextract("w", genome, iterator=100000))):
            try:
                call()
                res.append("returned")
            except Exception as e:
                res.append(str(e).encode("ascii", "backslashreplace").decode())
        print(json.dumps(res))
    """)
    assert res[:3] == [2 * SIZE // BIN, 40, 2]
    assert all(isinstance(r, str) for r in res[3:])
