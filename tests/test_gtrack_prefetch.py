"""gtrack_prefetch: which files and parts of files it reads, for each track format."""

import ctypes
import ctypes.util
import mmap
import os
import shutil
import sys

import _pymisha
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import tracks as tracks_mod

TRACKS = ["dense_track", "sparse_track", "array_track", "rects_track"]


@pytest.fixture(autouse=True)
def _db():
    pm.gdb_init(str(TESTDB_ROOT))
    with pm.gwith_config(progress=False):
        yield


def _size(track, name):
    return os.path.getsize(os.path.join(pm.gtrack_path(track), name))


@pytest.fixture()
def indexed_db(tmp_path):
    """A copy of the test database with the four tracks in the indexed format; the sizes of their
    per-chromosome files before the conversion."""
    root = tmp_path / "trackdb" / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    before = {t: {f: _size(t, f) for f in os.listdir(pm.gtrack_path(t)) if not f.startswith(".") and f != "vars"}
              for t in TRACKS}
    for t in TRACKS[:3]:
        pm.gtrack_convert_to_indexed(t, remove_old=True)
    pm.gtrack_2d_convert_to_indexed("rects_track", remove_old=True)
    yield before
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.mark.parametrize("track", TRACKS)
def test_whole_track_per_chromosome(track):
    files = pm._pymisha.pm_chrom_files(pm.gtrack_path(track), track == "rects_track")
    expected = sum(_size(track, f) for f, used in zip(files["file"], files["used"], strict=True) if used)
    assert pm.gtrack_prefetch(track) == expected == pm.gtrack_info(track)["size_in_bytes"]


@pytest.mark.parametrize("track", TRACKS)
def test_whole_track_indexed(indexed_db, track):
    assert pm.gtrack_info(track)["format"] == "indexed"
    expected = _size(track, "track.idx") + _size(track, "track.dat")
    assert pm.gtrack_prefetch(track) == expected == pm.gtrack_info(track)["size_in_bytes"]


def test_several_tracks_once_each():
    sizes = [pm.gtrack_info(t)["size_in_bytes"] for t in TRACKS]
    assert pm.gtrack_prefetch(TRACKS + ["dense_track"]) == sum(sizes)
    assert pm.gtrack_prefetch(TRACKS, threads=1) == sum(sizes)


@pytest.mark.parametrize("track", ["dense_track", "sparse_track", "array_track"])
def test_intervals_limit_1d_tracks_to_their_chromosomes(track):
    assert pm.gtrack_prefetch(track, pm.gintervals("chr2", 1000, 2000)) == _size(track, "chr2")
    both = pm.gintervals(["chr2", "X"])        # an alias names a chromosome too
    assert pm.gtrack_prefetch(track, both) == _size(track, "chr2") + _size(track, "chrX")


@pytest.mark.parametrize("track", ["dense_track", "sparse_track", "array_track"])
def test_intervals_limit_indexed_1d_tracks_to_their_chromosomes(indexed_db, track):
    idx = _size(track, "track.idx")
    assert pm.gtrack_prefetch(track, pm.gintervals("chr2", 1000, 2000)) == idx + indexed_db[track]["chr2"]


def test_named_intervals_set():
    chroms = pm.gintervals_load("annotations")["chrom"].unique()
    expected = sum(_size("sparse_track", c) for c in chroms)
    assert 0 < expected < pm.gtrack_info("sparse_track")["size_in_bytes"]
    assert pm.gtrack_prefetch("sparse_track", "annotations") == expected


def test_dense_track_reads_the_bins_of_the_intervals(monkeypatch):
    # dense_track: bin size 50, 10,000 bins on chr1, a file of 4 + 40,000 bytes
    monkeypatch.setattr(tracks_mod, "_PREFETCH_CHUNK", 4096)
    one = pm.gintervals("chr1", 100_000, 100_100)       # bins 2000-2001: bytes 8004 to 8012
    assert pm.gtrack_prefetch("dense_track", one) == 4096
    two = pm.gintervals(["chr1", "chr1"], [100_000, 101_000], [100_100, 101_050])
    assert pm.gtrack_prefetch("dense_track", two) == 4096
    apart = pm.gintervals(["chr1", "chr1"], [0, 100_000], [50, 100_100])
    assert pm.gtrack_prefetch("dense_track", apart) == 2 * 4096
    last = pm.gintervals("chr1", 499_950, 500_000)       # the last 4096-byte block is shorter
    assert pm.gtrack_prefetch("dense_track", last) == 40_004 - 36_864
    across = pm.gintervals("chr1", 100_000, 300_000)    # bytes 8004 to 24004
    assert pm.gtrack_prefetch("dense_track", across) == 24_576 - 4096


def test_indexed_dense_track_reads_within_the_chromosome(indexed_db, monkeypatch):
    monkeypatch.setattr(tracks_mod, "_PREFETCH_CHUNK", 4096)
    idx = _size("dense_track", "track.idx")
    ranges = tracks_mod._prefetch_ranges(
        "dense_track", tracks_mod._prefetch_scope(pm.gintervals("chr2", 0, 300_000)),
        pm.gintervals_all()["chrom"].tolist())
    dat = [(off, n) for path, off, n in ranges if path.endswith("track.dat")]
    # chr2 follows chr1 (40,004 bytes) in track.dat: its block is not rounded out into chr1's
    assert dat == [(40_004, 24_004)]
    assert pm.gtrack_prefetch("dense_track", pm.gintervals("chr2", 0, 300_000)) == idx + 24_004
    assert pm.gtrack_prefetch("dense_track", pm.gintervals("chr2", 0, 50)) == idx + 40_960 - 40_004


def test_2d_track_pairs(rects_track):
    pair = pm.gintervals_2d("chr1", 0, 100, "chr2", 0, 100)
    assert pm.gtrack_prefetch(rects_track, pair) == _size(rects_track, "1-2")
    assert pm.gtrack_prefetch(rects_track, pm.gintervals("chr1")) == _size(rects_track, "1-1")
    both = pm.gintervals(["chr1", "chr2"])
    assert pm.gtrack_prefetch(rects_track, both) == _size(rects_track, "1-1") + _size(rects_track, "1-2")
    assert pm.gtrack_prefetch(rects_track, pm.gintervals("chrX")) == 0


def test_indexed_2d_track_pairs(indexed_db):
    idx = _size("rects_track", "track.idx")
    pair = pm.gintervals_2d("chr1", 0, 100, "chrX", 0, 100)
    assert pm.gtrack_prefetch("rects_track", pair) == idx + indexed_db["rects_track"]["chr1-chrX"]
    assert pm.gtrack_prefetch("rects_track", pm.gintervals("chr2")) == idx


def test_2d_intervals_limit_a_1d_track_to_both_sides():
    pair = pm.gintervals_2d("chr1", 0, 100, "chrX", 0, 100)
    assert pm.gtrack_prefetch("sparse_track", pair) == _size("sparse_track", "chr1") + _size("sparse_track", "chrX")


def test_per_chromosome_files_named_by_aliases(tmp_path):
    root = tmp_path / "trackdb" / "test"
    shutil.copytree(TESTDB_ROOT, root)
    try:
        pm.gdb_init(str(root))
        d = pm.gtrack_path("sparse_track")
        os.rename(os.path.join(d, "chr2"), os.path.join(d, "2"))
        _pymisha.pm_dbreload()
        assert pm.gtrack_prefetch("sparse_track", pm.gintervals("chr2")) == os.path.getsize(os.path.join(d, "2"))
        assert pm.gtrack_prefetch("sparse_track") == pm.gtrack_info("sparse_track")["size_in_bytes"]
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def test_only_the_file_the_readers_open(tmp_path):
    root = tmp_path / "trackdb" / "test"
    shutil.copytree(TESTDB_ROOT, root)
    try:
        pm.gdb_init(str(root))
        d = pm.gtrack_path("sparse_track")
        shutil.copyfile(os.path.join(d, "chrX"), os.path.join(d, "2"))     # chr2 by an alias, not read
        _pymisha.pm_dbreload()
        used = sum(_size("sparse_track", c) for c in ("chr1", "chr2", "chrX"))
        assert pm.gtrack_info("sparse_track")["size_in_bytes"] > used
        assert pm.gtrack_prefetch("sparse_track") == used
        assert pm.gtrack_prefetch("sparse_track", pm.gintervals("chr2")) == _size("sparse_track", "chr2")
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def _resident_bytes(path):
    """The bytes of the file in the page cache (mincore of a mapping of it)."""
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    size = os.path.getsize(path)
    page = os.sysconf("SC_PAGE_SIZE")
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        vec = (ctypes.c_ubyte * ((size + page - 1) // page))()
        assert libc.mincore(ctypes.c_void_p(addr), size, vec) == 0
        libc.munmap(ctypes.c_void_p(addr), size)
    finally:
        os.close(fd)
    return min(size, sum(v & 1 for v in vec) * page)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="POSIX_FADV_DONTNEED drops pages on Linux")
def test_files_are_in_the_page_cache_after(tmp_path):
    root = tmp_path / "trackdb" / "test"
    shutil.copytree(TESTDB_ROOT, root)
    try:
        pm.gdb_init(str(root))
        path = os.path.join(pm.gtrack_path("dense_track"), "chr1")
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        if _resident_bytes(path) == os.path.getsize(path):
            pytest.skip("the file system keeps the file in the page cache")
        assert pm.gtrack_prefetch("dense_track", pm.gintervals("chr1")) == os.path.getsize(path)
        assert _resident_bytes(path) == os.path.getsize(path)
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def test_progress_callback():
    seen = []
    total = pm.gtrack_prefetch(TRACKS, progress=lambda done, n, pct: seen.append((done, n, pct)))
    assert seen and seen[-1] == (total, total, 100)
    assert [d for d, _, _ in seen] == sorted(d for d, _, _ in seen)


def test_errors():
    with pytest.raises(ValueError, match="does not exist"):
        pm.gtrack_prefetch("no_such_track")
    with pytest.raises(ValueError, match="threads"):
        pm.gtrack_prefetch("dense_track", threads=0)
    with pytest.raises(ValueError, match="track name"):
        pm.gtrack_prefetch(["dense_track", 3])
    with pytest.raises(pm.error, match="chrFoo"):
        pm.gtrack_prefetch("dense_track", pm.gintervals("chr1", 0, 10).assign(chrom="chrFoo"))
    with pytest.raises(ValueError, match="start coordinate"):
        pm.gtrack_prefetch("dense_track", pm.gintervals("chr1", 0, 10).assign(start=20))
