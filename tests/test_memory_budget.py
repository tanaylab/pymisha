"""Under a memory limit of the job (its cgroup's, below the RAM), a call whose result needs more memory
than CONFIG['max_mem_usage'] leaves beside what the session holds is pymisha's error, or a sample in
gquantiles, before the kernel kills the job. Without a limit nothing is checked.

The limit is read from cgroup files of the tests' own, as in test_memory_limit.py. What a call may use is
set by CONFIG['max_mem_usage'] to what the process holds now and a budget of the test."""

import contextlib
import ctypes
import gc
import re
import sys
import warnings

import _pymisha
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import pymisha as pm
from pymisha import _shared, extract, summary

try:
    import pyarrow as pa
except ImportError:
    pa = None

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="cgroups are Linux's")

LIMIT = 4 << 30
SCOPE = ("chr1", 0, 500_000)


def _held():
    """The private memory of this process, as PyMisha's private_memory(), once what earlier calls freed
    has gone back to the system: it could go at any time, and the budget with it"""
    gc.collect()
    with contextlib.suppress(AttributeError):       # glibc's
        ctypes.CDLL(None).malloc_trim(0)
    if pa is not None:
        pa.default_memory_pool().release_unused()
    with open("/proc/self/statm") as f:
        resident, shared = map(int, f.read().split()[1:3])
    return (resident - shared) * _shared._os.sysconf("SC_PAGE_SIZE")


@pytest.fixture
def one_process(monkeypatch):
    for key, value in {"multitasking": False, "progress": False}.items():
        monkeypatch.setitem(pm.CONFIG, key, value)


@pytest.fixture
def two_processes(monkeypatch):
    for key, value in {"max_processes": 2, "min_scope4process": 0, "multitasking": True, "progress": False}.items():
        monkeypatch.setitem(pm.CONFIG, key, value)


@pytest.fixture
def limited(tmp_path, monkeypatch):
    """A function that puts the process under a cgroup limit of LIMIT bytes and gives calls a budget."""
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "cgroup").write_text("0::/job/task\n")
    (proc / "mountinfo").write_text("30 22 0:26 / /sys/fs/cgroup rw shared:4 - cgroup2 cgroup2 rw\n")
    task = tmp_path / "root/sys/fs/cgroup/job/task"
    task.mkdir(parents=True)
    (task / "memory.max").write_text("max\n")
    (task.parent / "memory.max").write_text(f"{LIMIT}\n")
    read = _pymisha.pm_cgroup_memory_limit

    def set_budget(budget):
        monkeypatch.setattr(_pymisha, "pm_cgroup_memory_limit", lambda: read(str(proc), str(tmp_path / "root")))
        assert _shared._memory_limit() == LIMIT
        monkeypatch.setitem(pm.CONFIG, "max_mem_usage", None if budget is None else (_held() + budget) / 1000)

    return set_budget


def _iv(n, width=2, step=2):
    q = n // 2
    start = np.tile(np.arange(q) * step, 2)
    return pd.DataFrame({"chrom": np.repeat(["chr1", "chr2"], q), "start": start, "end": start + width})


def _windows(n, width):
    start = np.arange(n) + 5000
    return pd.DataFrame({"chrom": "chr1", "start": start, "end": start + width})


# The function the error names, the call, its records and the bytes of each, which stand in the code
# beside the function with their measurements. The sets of intervals leave a gap of 2 bases or none.
N = 280_000
CALLS = {
    "gextract": (lambda: pm.gextract("dense_track", pm.gintervals_all(), iterator=2), 500_000, 130),
    "gextract ": (lambda: pm.gextract([f"dense_track+{i}" for i in range(4)], pm.gintervals_all(), iterator=2),
                  500_000, 178),
    "gextract  ": (lambda: pm.gextract("dense_track*k", pm.gintervals_all(), iterator=2, vars={"k": 2}), 500_000, 130),
    "gscreen": (lambda: pm.gscreen("dense_track == dense_track", _iv(N, 1, 2), iterator=1), None, 106),
    "giterator_intervals": (lambda: pm.giterator_intervals(None, pm.gintervals_all(), iterator=2), 500_000, 96),
    "glookup": (lambda: pm.glookup(np.arange(2.0), "dense_track", [-1, 0.1, 100], intervals=pm.gintervals_all(),
                                   iterator=2), 500_000, 188),
    "gpartition": (lambda: pm.gpartition("dense_track", [-1, 1e9], _iv(N, 1, 2), iterator=1),
                   None, 80),
    "gdist": (lambda: pm.gdist("dense_track", np.linspace(0, 1, 4001), "dense_track", np.linspace(0, 1, 1001),
                               intervals=pm.gintervals("chr1", 0, 5000), iterator=50), 4_000_000, 16),
    "gcor": (lambda: pm.gcor("dense_track", "dense_track", intervals=pm.gintervals_all(), iterator=1,
                             method="spearman.exact"), 782_600, 58),    # (the values that are not NaN)
    "gextract_matrix": (lambda: pm.gextract_matrix("dense_track", _windows(20_000, 500), iterator=1), 10_000_000, 8),
    "gseq_onehot": (lambda: pm.gseq_onehot(_windows(40_000, 500)), 80_000_000, 1),
    "gextract_windows": (lambda: pm.gextract_windows(_windows(40_000, 10), width=500).x, 40_000, 2000),
    "gintervals_union": (lambda: pm.gintervals_union(_iv(N, 2), _iv(N, 1)), 2 * N, 133),
    "gintervals_intersect": (lambda: pm.gintervals_intersect(_iv(N, 2), _iv(N, 1)), 2 * N, 120),
    "gintervals_canonic": (lambda: pm.gintervals_canonic(_iv(N, 1)), N, 130),
    "gintervals_force_range": (lambda: pm.gintervals_force_range(_iv(N, 1)), N, 145),
    "gintervals_normalize": (lambda: pm.gintervals_normalize(_iv(N, 1), 4), N, 180),
    "gintervals_summary": (lambda: pm.gintervals_summary("dense_track", _iv(N, 1)), N, 284),
    "gintervals_quantiles": (lambda: pm.gintervals_quantiles("dense_track", [0.5], _iv(N, 1)), N, 160),
    "gintervals_neighbors": (lambda: pm.gintervals_neighbors(_iv(N, 1), _iv(N, 1)), N, 304),
    "gseq_extract": (lambda: pm.gseq_extract(_iv(N, 1)), N, 107),
    "an iterator of intervals": (lambda: pm.gextract("dense_track", pm.gintervals_all(), iterator=_iv(N, 1)), N, 290),
}


# (some functions raise their errors as RuntimeError)
ERRORS = (pm.error, RuntimeError)


def _same(a, b):
    if isinstance(a, pd.DataFrame):
        pdt.assert_frame_equal(a, b)
    elif isinstance(a, (np.ndarray, list)):
        np.testing.assert_array_equal(a, b)
    else:
        assert str(a) == str(b)


@pytest.mark.parametrize("name", list(CALLS))
def test_a_result_that_does_not_fit_is_an_error(name, one_process, limited):
    """At 80% of what the records take the call is an error that names it, and at 135% (the figures are of
    peaks, and what the session holds is only read) with 100 MB for what the heap keeps of the memory the
    call frees, its result is that without a limit."""
    call, n, record_bytes = CALLS[name]
    whole = call()
    n = n or len(whole)
    limited(int(1.35 * n * record_bytes) + (100 << 20))
    _same(call(), whole)
    limited(int(0.8 * n * record_bytes))
    with pytest.raises(ERRORS, match=re.escape(name.strip()) + r": the result \(at least \d+ ") as err:
        call()
    msg = str(err.value)
    assert int(re.search(r"at least (\d+)", msg)[1]) <= n + 1
    assert "The limit is 4.00 GB" in msg and "CONFIG['max_mem_usage']" in msg
    limited(None)       # no check
    _same(call(), whole)


def test_the_error_comes_at_the_computed_size(limited):
    assert _pymisha.pm_memory_budget() == 0     # no limit
    _shared._check_memory("f", 10**15, 10**6)
    limited(100 << 20)
    budget = _pymisha.pm_memory_budget()
    assert budget == pytest.approx(100 << 20, abs=4 << 20)
    _shared._check_memory("f", int(budget * 0.95) // 1000, 1000, "cells", False)
    with pytest.raises(ERRORS, match="f: the result .at least [0-9]+ cells, which take about 1000 bytes"):
        _shared._check_memory("f", int(budget * 1.05) // 1000, 1000, "cells", False)
    # a session that holds more than it may use still makes small calls
    limited(-(50 << 20))
    assert _pymisha.pm_memory_budget() == 16 << 20
    assert len(pm.gextract("dense_track", pm.gintervals("chr1", 0, 5000))) == 100


def test_memory_that_was_freed_is_not_held(limited):
    """What the C library's heap keeps of the arrays and data frames that were freed is given back"""
    np.zeros(30 << 20, dtype=np.uint8)      # freed: arrays up to this size come from the heap from here on
    limited(100 << 20)
    blocks = [np.ones(1 << 20, dtype=np.uint8) for _ in range(60)]
    assert _pymisha.pm_memory_budget() == pytest.approx(40 << 20, abs=6 << 20)
    kept = blocks[1::20] + [np.ones(1 << 20, dtype=np.uint8)]       # the top of the heap stays in use
    del blocks
    assert _pymisha.pm_memory_budget() == pytest.approx((100 - len(kept)) << 20, abs=6 << 20)


def test_the_budget_of_a_job_with_default_settings(limited, monkeypatch):
    limited(0)
    monkeypatch.setitem(pm.CONFIG, "max_mem_usage", _shared._default_max_mem_usage_kb(LIMIT))
    assert _pymisha.pm_memory_budget() == pytest.approx(int(LIMIT * 0.8 / 1024) * 1000 - _held(), abs=16 << 20)


def test_the_rows_of_all_the_processes_count(two_processes, limited):
    call = {"expr": "dense_track", "intervals": pm.gintervals_all(), "iterator": 1}   # 1,000,000 rows
    whole = pm.gextract(**call)
    screened = pm.gscreen("dense_track == dense_track", _iv(N, 1, 2), iterator=1)
    limited(int(1.3 * 130e6) + (50 << 20))
    pdt.assert_frame_equal(pm.gextract(**call), whole)
    pdt.assert_frame_equal(pm.gscreen("dense_track == dense_track", _iv(N, 1, 2), iterator=1), screened)
    limited(int(0.8 * 130e6))
    with pytest.raises(ERRORS, match="gextract: the result "):
        pm.gextract(**call)
    # sparse tracks count too: their intervals' number is not known before the scan
    limited(20 << 20)
    with pytest.raises(ERRORS, match="gscreen: the result "):
        pm.gscreen("dense_track == dense_track", _iv(N, 1, 2), iterator=1)


def test_gextract_of_a_set_too_large_for_memory_goes_to_a_file(one_process, limited, tmp_path):
    call = ("dense_track", pm.gintervals_all(), 1)
    pm.gextract(*call, file=str(tmp_path / "whole.tsv"))
    limited(110 << 20)
    with pytest.raises(ERRORS, match="gextract: the result (?s:.*)file="):
        pm.gextract(*call)
    pm.gextract(*call, file=str(tmp_path / "limited.tsv"))
    assert (tmp_path / "limited.tsv").read_bytes() == (tmp_path / "whole.tsv").read_bytes()


def test_gextract_matrix_of_much_data_in_little_memory(two_processes, limited):
    """The rows of a chunk are a data frame, 16 times the values: the chunks are smaller under a limit"""
    windows = _windows(4000, 500)
    whole = pm.gextract_matrix("dense_track", windows, iterator=1)
    limited(80 << 20)
    np.testing.assert_array_equal(pm.gextract_matrix("dense_track", windows, iterator=1), whole)


@pytest.fixture
def many_values(tmp_path):
    """A database of two chromosomes of 4.5 Mb and 3 Mb with a dense track of 7,500,000 values, 60 MB"""
    rng = np.random.default_rng(60427)
    sizes = {"1": 4_500_000, "2": 3_000_000}
    (tmp_path / "genome.fa").write_text("".join(f">chr{c}\n" + "ACGT" * (n // 4) + "\n" for c, n in sizes.items()))
    old = _shared._GROOT
    pm.gdb_create(str(tmp_path / "db"), str(tmp_path / "genome.fa"), verbose=False)
    pm.gdb_init(str(tmp_path / "db"))
    path = tmp_path / "db/tracks/v.track"
    path.mkdir()
    for c, n in zip(pm.gintervals_all()["chrom"], sizes.values(), strict=True):
        (path / c).write_bytes(np.uint32(1).tobytes() + rng.random(n, dtype=np.float32).tobytes())
    pm.gdb_reload()
    yield ("v", [0.001, 0.5], pm.gintervals_all(), 1)
    pm.gdb_init(old)


def test_gquantiles_is_exact_where_the_values_fit_and_samples_where_not(many_values, limited, monkeypatch):
    for key, value in {"max_processes": 2, "min_scope4process": 0, "multitasking": True, "progress": False}.items():
        monkeypatch.setitem(pm.CONFIG, key, value)
    exact = pm.gquantiles(*many_values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        limited(150 << 20)      # 16 bytes a value, in two processes
        pd.testing.assert_series_equal(pm.gquantiles(*many_values), exact)
        limited(85 << 20)       # not two copies of the values, but one
        pd.testing.assert_series_equal(pm.gquantiles(*many_values), exact)
    limited(40 << 20)
    for multitasking in (True, False):
        monkeypatch.setitem(pm.CONFIG, "multitasking", multitasking)
        with pytest.warns(RuntimeWarning, match="memory limit of the job .*approximate"):
            sampled = pm.gquantiles(*many_values)
        assert sampled.iloc[0] == exact.iloc[0]     # among the lowest 100,000 values
        assert sampled.iloc[1] == pytest.approx(exact.iloc[1], abs=0.01)


def test_the_values_of_the_python_path_are_sampled_too(limited):
    """_ValueSample holds fewer values under a limit, and replaces them in place"""
    values = np.random.default_rng(60427).normal(size=2_000_000)
    pct = np.array([0.0001, 0.25, 0.5, 0.75, 0.9999])
    limited(24 << 20)
    sample = summary._ValueSample(10**9)
    assert 500_000 < sample.cap < 1_000_000
    np.random.seed(60427)
    for part in np.array_split(values, 500):
        sample.add(part)
    q, estimated = sample.quantiles(pct)
    exact = np.quantile(values, pct)
    assert estimated and sample.stream_count == len(values)
    np.testing.assert_allclose(q[[0, 4]], exact[[0, 4]], rtol=1e-12)     # among the lowest and highest
    np.testing.assert_allclose(q[1:4], exact[1:4], atol=0.01)
    assert sample.lowest.max() == np.partition(values, 99_999)[99_999]


def test_a_2d_result_that_does_not_fit_is_an_error(two_processes, limited):
    scope = pm.gintervals_2d_all()
    whole = pm.gextract("rects_track", scope, iterator=(1000, 1000))    # 1,000,000 cells
    limited(int(1.3 * 206 * len(whole)))
    pdt.assert_frame_equal(pm.gextract("rects_track", scope, iterator=(1000, 1000)), whole)
    limited(int(0.7 * 206 * len(whole)))
    with pytest.raises(ERRORS, match="gextract: the result "):
        pm.gextract("rects_track", scope, iterator=(1000, 1000))


def test_values_joined_from_the_parts_of_a_2d_scan_are_to_fit(limited):
    """gquantiles and gsummary of a 2D track hold its values, not its rows"""
    part = np.zeros(1_000_000)
    limited(200 << 20)
    assert len(summary._joined_values(part for _ in range(10))) == 10_000_000
    with pytest.raises(ERRORS, match="gextract: the result .* values"):
        summary._joined_values(part for _ in range(100))


def test_sparse_tracks_that_the_processes_cannot_all_hold_are_read_in_one(two_processes, limited, caplog, monkeypatch):
    """A process reads the intervals of a sparse track of its chromosome into memory: 36 bytes each"""
    name = "tmp_memory_budget"
    pm.gtrack_create_sparse(name, "", _iv(N, 1), np.arange(N) % 7 / 7)
    try:
        whole = pm.gsummary(name, pm.gintervals_all())
        limited(200 << 20)
        with caplog.at_level("INFO", "pymisha.multitasking"):
            pd.testing.assert_series_equal(pm.gsummary(name, pm.gintervals_all()), whole)
            assert not caplog.records
            limited(40 << 20)
            pd.testing.assert_series_equal(pm.gsummary(name, pm.gintervals_all()), whole)
        assert "memory limit" in caplog.records[-1].getMessage()
        # in one process they are held beside the rows while the scan runs: 10 readers of the 140,000 intervals
        for k in range(10):
            pm.gvtrack_create(f"v{k}", name, func="max")
            pm.gvtrack_iterator(f"v{k}", sshift=-k)
        call = ([f"v{k}" for k in range(10)], _iv(N, 1).iloc[:N // 2], 1)
        monkeypatch.setitem(pm.CONFIG, "multitasking", False)
        limited(None)
        rows = pm.gextract(*call)
        assert len(rows) == N // 2
        limited(int(N // 2 * 274 * 1.3 + (70 << 20)))
        pdt.assert_frame_equal(pm.gextract(*call), rows)
        limited(int(N // 2 * 274 * 1.3))
        with pytest.raises(ERRORS, match="gextract: the result "):
            pm.gextract(*call)
    finally:
        pm.gvtrack_clear()
        pm.gtrack_rm(name, force=True)


def test_a_file_part_has_no_more_rows_than_it_may():
    """However the rows of the chromosomes fall: a part of nearly twice as many did not fit"""
    scope = pm.gintervals_all()
    for part_rows in (99_000, 423_000, 450_000, 700_000):
        parts = extract._file_parts(scope, 1, 1, None, scope, part_rows)
        rows = [int((p["end"] - p["start"]).sum()) for p, _ in parts]
        assert sum(rows) == 1_000_000 and max(rows) <= part_rows and len(parts) > 1


def test_a_file_part_and_a_step_follow_the_budget(limited):
    assert _shared._memory_rows(10**7, 130) == 10**7
    limited(100 << 20)
    assert _shared._memory_rows(100, 130) == 100
    assert _shared._memory_rows(10**7, 130, 0.5) == pytest.approx((50 << 20) / 130, rel=0.05)
    assert extract._extract_row_bytes(1) == 130


def _grid(n_a, n_b):
    """Two sets of rectangles, each rectangle of one crossing each of the other"""
    a, b = np.arange(n_a) * 100, np.arange(n_b) * 100
    return (pd.DataFrame({"chrom1": "chr1", "start1": a, "end1": a + 50, "chrom2": "chr1", "start2": 0,
                          "end2": 100_000}),
            pd.DataFrame({"chrom1": "chr1", "start1": 0, "end1": 100_000, "chrom2": "chr1", "start2": b,
                          "end2": b + 50}))


def _squares(k):
    s = np.arange(k) * 100
    a, b = np.repeat(s, k), np.tile(s, k)
    return pd.DataFrame({"chrom1": "chr1", "start1": a, "end1": a + 50, "chrom2": "chr1", "start2": b, "end2": b + 50})


# The rows of these results are more than the intervals of the scope or of the first set, most of them many
# times: the function the error names, the call, its rows and the bytes of each
ROWS = {
    "a set as the iterator of the genome": (
        "an iterator of intervals",
        lambda: pm.gextract("dense_track", pm.gintervals_all(), iterator="tmp_memory_budget"), N, 290),
    "2D intervals as the iterator of the genome": (
        "gextract", lambda: pm.gextract("rects_track", pm.gintervals_2d_all(), iterator=_squares(500)), 250_000, 206),
    "a scope that overlaps itself": (
        "an iterator of intervals",
        lambda: pm.gextract("dense_track", pd.concat([pm.gintervals("chr1", 0, 40_000)] * 100),
                            iterator=_iv(20_000, 1)), 1_000_000, 220),
    "neighbors": ("gintervals_neighbors", lambda: pm.gintervals_neighbors(_iv(20_000, 1), _iv(20_000, 1), 20),
                  400_000, 304),
    "annotate": ("gintervals_neighbors",
                 lambda: pm.gintervals_annotate(_iv(20_000, 1), _iv(20_000, 1).assign(a=1.0), maxneighbors=20),
                 400_000, 352),
    "2D neighbors": ("gintervals_neighbors", lambda: pm.gintervals_neighbors(*_grid(300, 300), 100), 30_000, 400),
    "2D neighbors within a distance": (
        "gintervals_neighbors", lambda: pm.gintervals_neighbors(*_grid(300, 300), 100, maxdist1=10, maxdist2=10),
        30_000, 400),
    "2D intersect": ("gintervals_2d_intersect", lambda: pm.gintervals_2d_intersect(*_grid(500, 500)), 250_000, 250),
    "one interval of many sizes": (
        "gintervals_normalize", lambda: pm.gintervals_normalize(pm.gintervals("chr1", 0, 10), np.arange(1, N + 1)),
        N, 180),
}


@pytest.fixture
def saved_set():
    pm.gintervals_save(_iv(N, 1), "tmp_memory_budget")
    yield
    pm.gintervals_rm("tmp_memory_budget", force=True)


@pytest.mark.parametrize("name", list(ROWS))
def test_the_rows_of_the_result_count_not_the_intervals_given(name, one_process, limited, saved_set):
    func, call, n, record_bytes = ROWS[name]
    whole = call()
    assert len(whole) == n
    size = n * record_bytes
    limited(int(1.6 * size) + (100 << 20))
    pdt.assert_frame_equal(call(), whole)
    # the least budget is 16 MB, whatever the session holds
    with pytest.MonkeyPatch.context() as m:
        if 0.8 * size < 16 << 20:
            m.setattr(_pymisha, "pm_verify_memory", _verify_with(int(0.8 * size), _pymisha.pm_verify_memory))
        limited(int(0.8 * size))
        with pytest.raises(ERRORS, match=func + r": the result \(at least \d+ "):
            call()


def _verify_with(budget, verify):
    """pm_verify_memory with a budget below its least one"""
    def check(func, n, record_bytes, unit, chroms):
        verify(func, 10**12 if n * record_bytes > budget else 0, record_bytes, unit, chroms)
    return check


def test_track_parallel_gextract_counts_the_rows_of_its_iterator(two_processes, limited, monkeypatch):
    """Its processes each make a data frame of all the rows, 320 bytes a row and process: where these do
    not fit the scope is divided instead, as it always is without an iterator"""
    monkeypatch.setitem(pm.CONFIG, "multitasking_strategy", "tracks")
    forked = []
    run = extract._run_forked
    monkeypatch.setattr(extract, "_run_forked", lambda *args: forked.append(1) or run(*args))
    whole = {}
    calls = {5: 200_000, None: 20_000, "intervals": 100_000}

    def forks(iterator):
        it = _iv(100_000, 1) if iterator == "intervals" else iterator
        forked.clear()
        rows = pm.gextract(["dense_track", "dense_track+1"], pm.gintervals_all(), it)
        pdt.assert_frame_equal(rows, whole.setdefault(iterator, rows))
        return bool(forked)

    for iterator, n in calls.items():
        assert forks(iterator) == (iterator is not None) and len(whole[iterator]) == n
    for iterator, n in calls.items():
        limited(int(0.7 * 672 * n))
        assert not forks(iterator)
        limited(int(1.6 * 672 * n))
        assert forks(iterator) == (iterator is not None)
