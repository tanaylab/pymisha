"""Pair splitting must preserve the serial iterator's order and scope IDs."""

import ctypes
import os
import resource
import shutil
import subprocess
import sys
import threading
import time

import _pymisha
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha._quadtree import write_2d_track_file
from pymisha.extract import _gextract_2d_single, _gextract_2d_vtrack_objects

RECTS = "pair_rects"
POINTS = "pair_points"
COLS = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
PAIRS = [("2", "2"), ("1", "2"), ("X", "X"), ("1", "1"), ("2", "1")]


@pytest.fixture
def scope(monkeypatch):
    for name, points in [(RECTS, False), (POINTS, True)]:
        path = TESTDB_ROOT / "tracks" / f"{name}.track"
        path.mkdir()
        for k, (a, b) in enumerate(PAIRS):
            if a == "X":  # no pair file
                continue
            sizes = {"1": 500000, "2": 300000}
            rows = [(x, x + 5, k + x) if points else (x, x, x + 80, x + 80, k + x)
                    for x in range(10, 1000, 100)]
            write_2d_track_file(str(path / f"{a}-{b}"), rows, (0, 0, sizes[a], sizes[b]), is_points=points)
    _pymisha.pm_dbreload()
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 0)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 3)
    try:
        # More than 16 shuffled rows exercise std::sort's unstable ties.
        yield pd.DataFrame([(a, i, i + 200, b, 0, 1000)
                            for i in range(800, -1, -200) for a, b in PAIRS], columns=COLS)
    finally:
        pm.gvtrack_clear()
        for name in (RECTS, POINTS):
            shutil.rmtree(TESTDB_ROOT / "tracks" / f"{name}.track")
        _pymisha.pm_dbreload()


def compare(monkeypatch, run, *, forks=True):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    expected = run()
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    # Reaped children contribute their page faults, as in test_multitask_kids.
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt
    actual = run()
    assert (resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt > before) == forks
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    else:
        assert actual == expected


@pytest.mark.parametrize("iterator", [None, RECTS, POINTS, (100, 100), "intervals", "grid"])
@pytest.mark.parametrize("band", [None, (-45, 75)])
def test_scanner(scope, monkeypatch, iterator, band):
    if iterator == "intervals":
        iterator = scope.copy()
        iterator["end1"] += 50  # overlapping iterator rectangles
    elif iterator == "grid":
        centers = pd.DataFrame([(c, x, x + 1) for c in ("1", "2", "X") for x in (100, 500)],
                               columns=["chrom", "start", "end"])
        iterator = pm.giterator_cartesian_grid(centers, [-100, 100], stream=True)
    pm.gvtrack_create("pair_count", RECTS, func="size")
    compare(monkeypatch, lambda: pm.gextract([RECTS, "pair_count"], scope, iterator=iterator,
                                            band=band, colnames=["score", "count"]))


def test_compound(scope, monkeypatch):
    pm.gvtrack_create("pair_max", POINTS, func="max")
    compare(monkeypatch, lambda: pm.gextract("pair_max + pair_rects", scope, iterator=POINTS))


def test_overlapping_scope(scope, monkeypatch):
    scope.loc[5, "end1"] += 50
    for enabled in (False, True):
        monkeypatch.setitem(pm.CONFIG, "multitasking", enabled)
        with pytest.raises(RuntimeError, match="overlap"):
            pm.gextract(POINTS, scope)
    compare(monkeypatch, lambda: _gextract_2d_single(POINTS, "v", scope, None))


def test_empty(scope, monkeypatch):
    scope["start2"] += 2000
    scope["end2"] += 2000
    compare(monkeypatch, lambda: pm.gextract(RECTS, scope))


@pytest.mark.parametrize("track", [RECTS, POINTS])
def test_object_queries(scope, monkeypatch, track):
    compare(monkeypatch, lambda: _gextract_2d_single(track, "v", scope, None))
    compare(monkeypatch, lambda: _gextract_2d_vtrack_objects(track, "v", scope, None, "first"))


def test_file(scope, tmp_path, monkeypatch):
    def run():
        path = tmp_path / "out.tsv"
        pm.gextract(POINTS, scope, iterator=RECTS, file=str(path))
        return path.read_bytes()

    # One pair per call where the rows of a pair are not known ahead: nothing forks.
    compare(monkeypatch, run, forks=False)


def test_file_with_a_grid_iterator_computes_small_pairs_together(scope, tmp_path, monkeypatch):
    from pymisha import extract

    def run():
        path = tmp_path / "grid.tsv"
        pm.gextract(RECTS, scope, iterator=(100, 100), file=str(path))
        return path.read_bytes()

    compare(monkeypatch, run, forks=True)       # the pairs fit one part: several processes
    monkeypatch.setattr(extract, "_FILE_2D_PART_ROWS", 1)
    compare(monkeypatch, run, forks=False)      # no two pairs fit a part: one pair per call


def test_set(scope, monkeypatch):
    def run():
        name = "pair_result"
        try:
            pm.gextract(POINTS, scope, iterator=RECTS, intervals_set_out=name)
            return pm.gintervals_load(name)
        finally:
            if pm.gintervals_exists(name):
                pm.gintervals_rm(name, force=True)

    compare(monkeypatch, run)


def test_small_scope_and_single_pair(scope, monkeypatch):
    compare(monkeypatch, lambda: pm.gextract(RECTS, scope.iloc[::5]), forks=False)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 1)
    compare(monkeypatch, lambda: pm.gextract(RECTS, scope), forks=False)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 3)
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 10000)
    compare(monkeypatch, lambda: pm.gextract(RECTS, scope, iterator=(100, 100)), forks=False)


def test_sample(scope, monkeypatch):
    pm.gvtrack_create("pair_sample", RECTS, func="sample")

    def run():
        np.random.seed(60427)
        return pm.gextract("pair_sample", scope, iterator=(200, 200))

    compare(monkeypatch, run, forks=False)


def test_the_row_limit_is_that_of_one_process(scope, monkeypatch):
    """CONFIG['max_data_size'] limits gextract's result and not the rows the processes scan for
    the functions that reduce them, as in one process."""
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 5)
    compare(monkeypatch, lambda: pm.gsummary(POINTS, scope, iterator=RECTS).to_dict())
    compare(monkeypatch, lambda: pm.gquantiles(POINTS, [0.5], scope, iterator=RECTS).tolist())
    for multitasking in (False, True):
        monkeypatch.setitem(pm.CONFIG, "multitasking", multitasking)
        with pytest.raises(_pymisha.error, match="Write the result to a file"):
            pm.gextract(POINTS, scope, iterator=RECTS)


def test_a_result_too_large_for_the_processes_memory_is_computed_in_one(scope, monkeypatch):
    """With no row limit the processes share at most CONFIG['max_mem_usage'] (16 MiB at least):
    a larger result is computed again in one process rather than failing."""
    big = pd.DataFrame([(a, 0, 320, b, 0, 320) for a, b in [("1", "1"), ("1", "2"), ("2", "2")]],
                       columns=COLS)
    monkeypatch.setitem(pm.CONFIG, "max_mem_usage", 16000)
    monkeypatch.setitem(pm.CONFIG, "max_data_size", None)
    compare(monkeypatch, lambda: pm.gextract(POINTS, big, iterator=(1, 1)))


def _python(script, *args):
    """Run script in a fresh interpreter that imports this pymisha."""
    pkg_root = os.path.dirname(os.path.dirname(pm.__file__))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [pkg_root, os.environ.get("PYTHONPATH")]))}
    out = subprocess.run([sys.executable, "-c", script, *map(str, args)], capture_output=True, text=True,
                         timeout=120, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    return out


_CHILD = """
import ctypes, os, signal, sys, time
import pandas as pd
import pymisha as pm
pm.gdb_init(sys.argv[1])
pm.CONFIG.update(multitasking=True, max_processes=3, min_scope4process=0, multitasking_stdout=False)
scope = pd.DataFrame([(a, 0, 1000, b, 0, 1000) for a, b in [("1", "1"), ("1", "2"), ("2", "2")]],
                     columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2"])
libc = ctypes.CDLL(None)
libc.printf(b"PENDING")             # in the C buffer when the kids are forked
rows = len(pm.gextract("pair_points", scope, iterator="pair_rects", progress=False))
libc.fflush(None)
parent = os.getpid()
def interrupt_parent():
    time.sleep(0.1)
    os.kill(parent, signal.SIGINT)
    time.sleep(0.5)
os.register_at_fork(after_in_child=interrupt_parent)
try:
    pm.gextract("pair_points", scope, iterator="pair_rects", progress=False)
    caught = "nothing"
except BaseException as exc:
    caught = type(exc).__name__
print("", rows, caught, flush=True)
"""


def test_the_kids_neither_repeat_output_nor_hide_an_interrupt(scope):
    from _dbpath import TESTDB_ROOT as root
    out = _python(_CHILD, root)
    assert out.stdout.count("PENDING") == 1, out.stdout
    assert out.stdout.split()[-1] == "KeyboardInterrupt", out.stdout


def _outcome(fn):
    try:
        r = fn()
        return ("ok", len(r) if hasattr(r, "__len__") else r)
    except Exception as exc:  # noqa: BLE001 - the type and message are compared
        return (type(exc).__name__, str(exc))


def _object_vtracks():
    """An object 2D vtrack beside a dim-projected 1D one: no scanner route takes the expression,
    so the object query (pm_extract_2d_objects) runs it."""
    pm.gvtrack_create("pcount", RECTS, func="size")
    pm.gvtrack_create("d1", "dense_track", func="avg")
    pm.gvtrack_iterator("d1", dim=1)
    return "pcount + d1"


def test_the_row_limit_of_object_queries_is_that_of_one_process(scope, monkeypatch):
    expr = _object_vtracks()
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 5)
    compare(monkeypatch, lambda: pm.gsummary(expr, scope, iterator=RECTS).to_dict())
    out = {}
    for multitasking in (False, True):
        monkeypatch.setitem(pm.CONFIG, "multitasking", multitasking)
        out[multitasking] = _outcome(lambda: pm.gextract(expr, scope, iterator=RECTS))
    assert out[False][0] == "error" and out[True] == out[False], out


def test_object_queries_too_large_for_the_processes_memory_are_computed_in_one(scope, monkeypatch):
    expr = _object_vtracks()
    big = pd.DataFrame([(a, 0, 640, b, 0, 640) for a, b in [("1", "1"), ("1", "2"), ("2", "2")]], columns=COLS)
    monkeypatch.setitem(pm.CONFIG, "max_mem_usage", 16000)
    monkeypatch.setitem(pm.CONFIG, "max_data_size", None)
    compare(monkeypatch, lambda: pm.gsummary(expr, big, iterator=(1, 1)).to_dict())


def test_giterator_intervals_2d_limit_is_that_of_one_process(scope, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 5)
    out = {}
    for multitasking in (False, True):
        monkeypatch.setitem(pm.CONFIG, "multitasking", multitasking)
        out[multitasking] = _outcome(lambda: pm.giterator_intervals(None, scope, iterator=(100, 100)))
    assert out[False][0] == "error"
    assert out[True] == out[False]


_INTERRUPT_OBJECTS = """
import os, signal, sys, time
import pymisha as pm
from pymisha.extract import _gextract_2d_vtrack_objects
pm.gdb_init(sys.argv[1])
pm.CONFIG.update(multitasking=True, max_processes=3, min_scope4process=0, progress=False)
cells = pm.giterator_intervals(None, pm.gintervals_2d(["1", "1", "2"], 0, 1000, ["1", "2", "2"], 0, 1000),
                               iterator=(100, 100))
parent = os.getpid()
os.register_at_fork(after_in_child=lambda: (time.sleep(0.2), os.kill(parent, signal.SIGINT), time.sleep(1)))
try:
    _gextract_2d_vtrack_objects("pair_rects", "v", cells, None, "size")
    caught = "nothing"
except BaseException as exc:
    caught = type(exc).__name__
print("", caught, flush=True)
"""


def test_an_interrupt_while_waiting_for_object_query_kids_raises_keyboard_interrupt(scope):
    from _dbpath import TESTDB_ROOT as root
    assert _python(_INTERRUPT_OBJECTS, root).stdout.split()[-1] == "KeyboardInterrupt"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc stream locks")
def test_forking_does_not_wait_for_a_stream_another_thread_reads(scope, monkeypatch):
    """A thread blocked reading a pipe holds that C stream's lock; the fork must not wait for it."""
    libc = ctypes.CDLL(None)
    libc.fdopen.restype = ctypes.c_void_p
    libc.fdopen.argtypes = [ctypes.c_int, ctypes.c_char_p]
    libc.fgets.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p]
    libc.fclose.argtypes = [ctypes.c_void_p]
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    pm.gextract(POINTS, scope, iterator=RECTS)   # warm up
    r, w = os.pipe()
    fp = libc.fdopen(r, b"r")
    buf = ctypes.create_string_buffer(100)
    reader = threading.Thread(target=libc.fgets, args=(buf, 100, fp), daemon=True)
    reader.start()
    time.sleep(0.2)
    writer = subprocess.Popen(["sh", "-c", f"sleep 3; echo line >&{w}"], pass_fds=(w,))
    os.close(w)
    try:
        t = time.time()
        pm.gextract(POINTS, scope, iterator=RECTS)
        took = time.time() - t
    finally:
        writer.wait()
        reader.join()
        libc.fclose(fp)
    assert took < 2, f"gextract waited {took:.1f} s for another thread's stream"


def test_file_parts_count_the_cells_an_unaligned_rectangle_meets(tmp_path, scope, monkeypatch):
    """A rectangle smaller than a cell and across cell borders meets 2 x 3 cells of (100, 50)."""
    from pymisha import extract

    small = pd.DataFrame([(a, 75 + 200 * k, 125 + 200 * k, b, 20, 120) for k in range(20)
                          for a, b in [("1", "1"), ("1", "2"), ("2", "2")]], columns=COLS)
    sizes = []
    real = extract._gextract_2d

    def counting(exprs, part, **kw):
        df = real(exprs, part, **kw)
        sizes.append(len(df))
        return df

    monkeypatch.setattr(extract, "_gextract_2d", counting)
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    monkeypatch.setattr(extract, "_FILE_2D_PART_ROWS", 240)     # two pairs of 20 x 6 cells
    pm.gextract(RECTS, small, iterator=(100, 50), file=str(tmp_path / "small.tsv"))
    assert sizes == [240, 120]
