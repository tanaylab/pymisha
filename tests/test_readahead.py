"""Scans ask the kernel to read ahead the pages of a buffer before they read it (src/ReadAhead.h).

The values are those read without it (PYMISHA_DISABLE_READAHEAD=1); the pages asked for are those of
the intervals the buffer reads, short of the first 128 KB of a track's file; a scan along a chromosome
asks for its first two buffers, and for nothing from the start of the file.
"""

import shutil
import sys

import _pymisha
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import ml

SEED = 60427
# test.ra_big has a bin per base: 0.8 to 2 MB a chromosome (the others have at most 40 KB, which are
# left to the kernel)
TRACKS = ["test.ra_big", "dense_track", "subdir.dense_track2"]


@pytest.fixture(scope="module", autouse=True)
def _big_track():
    pm.gdb_init(str(TESTDB_ROOT))
    iv = pm.giterator_intervals(None, pm.gintervals_all(), iterator=37)[["chrom", "start", "end"]]
    rng = np.random.default_rng(SEED)
    vals = np.round(rng.normal(size=len(iv)), 3)
    vals[rng.choice(len(iv), 500, replace=False)] = np.nan
    pm.gtrack_create_dense("test.ra_big", "", iv, vals, 1, np.nan)
    yield
    pm.gdb_init(str(TESTDB_ROOT))
    pm.gtrack_rm("test.ra_big", force=True)


@pytest.fixture(autouse=True)
def _db():
    pm.gdb_init(str(TESTDB_ROOT))
    with pm.gwith_config(progress=False, multitasking=False):
        yield
    pm.gvtrack_clear()
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture()
def indexed_db(tmp_path):
    """A copy of the test database with its sequence and dense tracks in the indexed format."""
    root = tmp_path / "trackdb" / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    pm.gdb_convert_to_indexed(groot=str(root), force=True)
    pm.gdb_init(str(root))
    for t in TRACKS:
        pm.gtrack_convert_to_indexed(t, remove_old=True)
    assert pm.gdb_info(str(root))["format"] == "indexed"
    assert pm.gtrack_info("dense_track")["format"] == "indexed"


def _stats():
    return _pymisha.pm_readahead_stats(True)


def _with_and_without(monkeypatch, f):
    """f() with the read-ahead and without it, and the (calls, bytes) it asked for."""
    _stats()
    on = f()
    asked = _stats()
    monkeypatch.setenv("PYMISHA_DISABLE_READAHEAD", "1")
    try:
        off = f()
        assert _stats() == (0, 0)
    finally:
        monkeypatch.delenv("PYMISHA_DISABLE_READAHEAD")
    return on, off, asked


def _scattered(n, width, sort=False):
    """n intervals of the given width at random places of every chromosome, in random order."""
    rng = np.random.default_rng(SEED)
    chroms = pm.gintervals_all()
    c = rng.integers(0, len(chroms), n)
    start = (rng.random(n) * (chroms["end"].to_numpy()[c] - width)).astype(np.int64)
    iv = pd.DataFrame({"chrom": chroms["chrom"].to_numpy()[c], "start": start, "end": start + width})
    return iv.sort_values(["chrom", "start"], ignore_index=True) if sort else iv


def _vtracks():
    pm.gvtrack_create("v_sum", "test.ra_big", func="sum")
    pm.gvtrack_create("v_avg", "subdir.dense_track2", func="avg", sshift=-3000, eshift=2000)
    return TRACKS + ["v_sum", "v_avg", "test.ra_big * 2 + v_sum"]


# The values are checked everywhere. What is asked for is checked on Linux: the page size and the
# calls a platform has (macOS has no posix_fadvise) decide the counts elsewhere.
_LINUX = sys.platform.startswith("linux")
_counts = pytest.mark.skipif(not _LINUX, reason="the pages asked for are those of Linux")


def _asked(calls, nbytes):
    return not _LINUX or (calls > 0 and nbytes > 0)


def test_intervals_iterator(monkeypatch):
    exprs = _vtracks()
    iv = _scattered(300, 777)
    for buf in (7, 1000):
        with pm.gwith_config(eval_buf_size=buf):
            on, off, (calls, nbytes) = _with_and_without(monkeypatch, lambda: pm.gextract(exprs, iv, iterator=iv))
        pd.testing.assert_frame_equal(on, off, check_exact=True)
        assert _asked(calls, nbytes)


@pytest.mark.parametrize("iterator", [50, 20, 130])
def test_fixed_bin_iterator(monkeypatch, iterator):
    exprs = _vtracks()
    iv = _scattered(200, 3000, sort=True)
    on, off, (calls, nbytes) = _with_and_without(monkeypatch, lambda: pm.gextract(exprs, iv, iterator=iterator))
    pd.testing.assert_frame_equal(on, off, check_exact=True)
    assert _asked(calls, nbytes)


def test_windows_and_dataset(monkeypatch):
    iv = _scattered(150, 1000)
    iv["strand"] = np.where(np.arange(len(iv)) % 2, 1, -1)

    def windows():
        w = pm.gextract_windows(iv, TRACKS, width=2000, signal_width=1000, binsize=20)
        return w.x, w.y, w.intervals

    (x1, y1, m1), (x0, y0, m0), (calls, nbytes) = _with_and_without(monkeypatch, windows)
    np.testing.assert_array_equal(x1, x0)
    np.testing.assert_array_equal(y1, y0)
    pd.testing.assert_frame_equal(m1, m0)
    assert _asked(calls, nbytes)

    def epoch():
        ds = ml.WindowDataset(iv, TRACKS, width=2000, signal_width=1000, binsize=20, batch_size=32, shuffle=True,
                              seed=SEED)
        return [ds[i] for i in range(len(ds))]

    on, off, _ = _with_and_without(monkeypatch, epoch)
    for (xa, ya, ma), (xb, yb, mb) in zip(on, off, strict=True):
        np.testing.assert_array_equal(xa, xb)
        np.testing.assert_array_equal(ya, yb)
        pd.testing.assert_frame_equal(ma, mb)


def test_sequence(monkeypatch):
    iv = _scattered(200, 300)
    iv["strand"] = np.where(np.arange(len(iv)) % 3, 1, -1)
    on, off, (calls, nbytes) = _with_and_without(monkeypatch, lambda: pm.gseq_extract(iv))
    assert on == off and _asked(calls, nbytes)

    edges = pd.DataFrame({"chrom": ["chr1", "chr2", "chrX"], "start": [-100, 299_900, 1000],
                          "end": [400, 300_400, 1500]})
    on, off, (calls, nbytes) = _with_and_without(monkeypatch, lambda: pm.gseq_onehot(edges, pad=True))
    np.testing.assert_array_equal(on, off)
    assert _asked(calls, nbytes)


def test_indexed_formats(monkeypatch, indexed_db):
    exprs = _vtracks()
    iv = _scattered(300, 777)
    on, off, (calls, nbytes) = _with_and_without(monkeypatch, lambda: pm.gextract(exprs, iv, iterator=iv))
    pd.testing.assert_frame_equal(on, off, check_exact=True)
    assert _asked(calls, nbytes)
    on, off, (calls, nbytes) = _with_and_without(monkeypatch, lambda: pm.gextract(exprs, iv, iterator=50))
    pd.testing.assert_frame_equal(on, off, check_exact=True)
    assert _asked(calls, nbytes)
    on, off, (calls, nbytes) = _with_and_without(monkeypatch, lambda: pm.gseq_onehot(iv))
    np.testing.assert_array_equal(on, off)
    assert _asked(calls, nbytes)


def _span(start, end, page=4096):
    """The bytes asked for the bins of [start, end) of test.ra_big (a 4-byte header and then 4 bytes a
    base): from the start of the page of its first bin to the end of its last bin."""
    first, last = 4 + 4 * start, 4 + 4 * end
    return first - first % page, last


@_counts
def test_asks_for_the_pages_of_the_intervals():
    _stats()
    iv = pm.gintervals(["chr1", "chr1"], [100_000, 400_000], [100_100, 400_100])
    pm.gextract("test.ra_big", iv, iterator=iv)
    spans = [_span(100_000, 100_100), _span(400_000, 400_100)]
    assert _stats() == (2, sum(b - a for a, b in spans))     # far apart: a call each
    near = pm.gintervals(["chr1", "chr1"], [100_000, 101_000], [100_100, 101_100])
    pm.gextract("test.ra_big", near, iterator=near)
    (a, _), (_, b) = _span(100_000, 100_100), _span(101_000, 101_100)
    assert _stats() == (1, b - a)      # on neighbouring pages: one call over both
    # the first 128 KB of a file are the kernel's
    start = pm.gintervals(["chr1", "chr1"], [1000, 100_000], [1100, 100_100])
    pm.gextract("test.ra_big", start, iterator=start)
    a, b = spans[0]
    assert _stats() == (1, b - a)


@_counts
def test_a_buffer_asks_for_at_most_its_budget(monkeypatch):
    exprs = _vtracks()
    iv = _scattered(300, 777)

    def extract():
        with pm.gwith_config(eval_buf_size=100):         # 300 intervals: 3 buffers
            return pm.gextract(exprs, iv, iterator=iv)

    _stats()
    extract()
    unlimited = _stats()[1]
    seq_unlimited = (pm.gseq_onehot(iv), _stats()[1])[1]
    assert unlimited > 3 * 8192 and seq_unlimited > 8192 * 30
    _pymisha.pm_readahead_stats(True, 8192)
    try:
        on, off, (_, nbytes) = _with_and_without(monkeypatch, extract)
        pd.testing.assert_frame_equal(on, off, check_exact=True)
        assert nbytes == 3 * 8192
        on, off, (_, nbytes) = _with_and_without(monkeypatch, lambda: pm.gseq_onehot(iv))
        np.testing.assert_array_equal(on, off)
        assert nbytes <= 8192 * 30                      # parts of 10 windows of 777 bp
    finally:
        _pymisha.pm_readahead_stats(True, 0)


@_counts
@pytest.mark.parametrize("indexed", [False, True])
def test_a_scan_asks_for_its_first_two_buffers_and_for_nothing_from_the_start_of_a_file(request, indexed):
    if indexed:
        request.getfixturevalue("indexed_db")
    _vtracks()
    part = pm.gintervals(["chr1", "chr2"], [200_000, 100_000], [400_000, 250_000])
    for expr in ("test.ra_big", "v_sum"):
        with pm.gwith_config(eval_buf_size=100):
            # 100 bins of 50 bp a buffer, 40 buffers on chr1 and 30 on chr2: the first two of each
            _stats()
            pm.gextract(expr, part, iterator=50)
            assert _stats()[0] == 4
            # whole chromosomes, each read from the start of its file, or from where the one
            # before it ends
            for it in (50, pm.giterator_intervals(None, pm.gintervals_all(), iterator=1000)):
                pm.gextract(expr, pm.gintervals_all(), iterator=it)
                assert _stats()[0] == 0


@_counts
def test_an_interval_cut_between_buffers_is_asked_for_in_both():
    # 600 bins of 50 bp a window, 400 bins a buffer: w1 | w1 w2 | w2 | w3 | w3
    iv = pm.gintervals(["chr1"] * 3, [100_000, 200_000, 400_000], [130_000, 230_000, 430_000])
    _stats()
    with pm.gwith_config(eval_buf_size=400):
        pm.gextract("test.ra_big", iv, iterator=50)
    assert _stats()[0] == 6


def test_fasta_genome_asks_nothing(tmp_path, monkeypatch):
    chroms = pm.gintervals_all()
    seqs = pm.gseq_extract(chroms)
    fa, fai, off = tmp_path / "g.fa", [], 0
    with open(fa, "w") as f:
        for name, s in zip(chroms["chrom"], seqs, strict=True):
            head = f">{name}\n"
            f.write(head)
            off += len(head)
            fai.append(f"{name}\t{len(s)}\t{off}\t60\t61\n")
            body = "".join(s[i:i + 60] + "\n" for i in range(0, len(s), 60))
            f.write(body)
            off += len(body)
    (tmp_path / "g.fa.fai").write_text("".join(fai))
    iv = _scattered(50, 200)
    want = pm.gseq_onehot(iv)
    pm.gsetroot(str(fa))
    on, off, asked = _with_and_without(monkeypatch, lambda: pm.gseq_onehot(iv))
    np.testing.assert_array_equal(on, want)
    np.testing.assert_array_equal(off, want)
    assert asked == (0, 0)
