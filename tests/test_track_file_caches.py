"""The directory listings and the mapped files of dense tracks are kept between calls, and a
track that was created again, changed or removed since is read as it is now."""

import os
import subprocess
import sys
import time

import _pymisha
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm

SEED = 60427
SIZES = {"chr1": 5000, "chr2": 3000}
BIN = 50


def _make_db(root, rng):
    root.mkdir(parents=True)
    fastas = []
    for chrom, size in SIZES.items():
        fa = root / f"{chrom}.fa"
        fa.write_text(f">{chrom}\n{''.join(rng.choice(list('ACGT'), size))}\n")
        fastas.append(str(fa))
    pm.gdb_create(str(root / "db"), fastas, db_format="per-chromosome")
    return root / "db"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    root = _make_db(tmp_path / "a", np.random.default_rng(SEED))
    pm.gdb_init(str(root))
    yield root
    pm.gvtrack_clear()
    pm.gdb_init(str(TESTDB_ROOT))


def _create(track, value):
    iv = pd.DataFrame({"chrom": list(SIZES), "start": 0, "end": list(SIZES.values())})
    pm.gtrack_create_dense(track, "", iv, np.full(len(iv), float(value)), BIN)


def _read(expr="d"):
    res = pm.gextract(expr, pm.gintervals_all(), iterator=BIN, colnames="v")
    return res["v"].to_numpy()


def _write_file(path, chrom, value):
    """A dense track file of the chromosome's bins, all of them value."""
    num_bins = -(-SIZES[chrom] // BIN)
    path.write_bytes(np.uint32(BIN).tobytes() + np.full(num_bins, value, dtype=np.float32).tobytes())


def _times_mapped(path):
    real = os.path.realpath(path)
    with open("/proc/self/maps") as maps:
        return sum(line.rstrip("\n").endswith(real) for line in maps)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/maps")
def test_a_dense_track_file_stays_mapped_between_calls_until_the_tracks_change(db):
    _create("d", 1)
    chr1 = db / "tracks" / "d.track" / "chr1"
    time.sleep(2.1)     # files just written are read anew at every call
    assert (_read() == 1).all()
    assert _times_mapped(chr1) == 1
    pm.gvtrack_create("s", "d", "sum", sshift=-BIN, eshift=BIN)
    assert np.nanmax(_read("s")) == 3
    assert _times_mapped(chr1) == 1
    pm.gdb_reload()
    assert _times_mapped(chr1) == 0
    assert (_read() == 1).all()
    assert _times_mapped(chr1) == 1
    _create("other", 5)
    assert _times_mapped(chr1) == 0
    assert (_read() == 1).all()
    pm.gtrack_rm("other", force=True)
    assert _times_mapped(chr1) == 0
    assert (_read() == 1).all()
    pm.gdb_init(str(db))
    assert _times_mapped(chr1) == 0


def test_a_track_created_again_or_removed_is_not_read_from_what_was_kept(db):
    _create("d", 1)
    pm.gvtrack_create("s", "d", "sum", sshift=-BIN, eshift=BIN)
    assert (_read() == 1).all()
    assert np.nanmax(_read("s")) == 3
    pm.gtrack_rm("d", force=True)
    with pytest.raises(Exception, match="d"):
        _read()
    _create("d", 2)
    assert (_read() == 2).all()
    assert np.nanmax(_read("s")) == 6
    pm.gtrack_modify("d", "d * 4", pm.gintervals_all())
    assert (_read() == 8).all()
    assert np.nanmax(_read("s")) == 24


def test_track_files_changed_outside_the_session_are_read_as_they_are(db):
    _create("d", 1)
    tdir = db / "tracks" / "d.track"
    assert (_read() == 1).all()
    # another file put at the path
    _write_file(tdir / "new", "chr1", 7)
    os.replace(tdir / "new", tdir / "chr1")
    res = pm.gextract("d", pm.gintervals_all(), iterator=BIN)
    assert (res.loc[res["chrom"] == "chr1", "d"] == 7).all()
    assert (res.loc[res["chrom"] == "chr2", "d"] == 1).all()
    # the file written in place
    with open(tdir / "chr2", "r+b") as f:
        f.seek(4)
        f.write(np.full(3, 9, dtype=np.float32).tobytes())
    res = pm.gextract("d", pm.gintervals("chr2"), iterator=BIN)
    assert res["d"].tolist()[:4] == [9, 9, 9, 1]
    # a chromosome's file removed, and put back
    pm.gvtrack_create("v", "d", "avg")
    os.rename(tdir / "chr2", tdir / "aside")
    res = pm.gextract("v", pm.gintervals_all(), iterator=BIN)
    assert res.loc[res["chrom"] == "chr2", "v"].isna().all()
    assert (res.loc[res["chrom"] == "chr1", "v"] == 7).all()
    with pytest.raises(Exception, match="No such file"):
        _read()
    os.rename(tdir / "aside", tdir / "chr2")
    res = pm.gextract("d", pm.gintervals("chr2"), iterator=BIN)
    assert res["d"].tolist()[:4] == [9, 9, 9, 1]
    # the same once the files are old enough for what is kept about them to be used
    time.sleep(2.1)
    assert (_read()[:10] == 7).all()
    assert (_read()[:10] == 7).all()
    _write_file(tdir / "new", "chr1", 5)
    os.replace(tdir / "new", tdir / "chr1")
    assert (_read()[:10] == 5).all()
    os.remove(tdir / "chr2")
    res = pm.gextract("v", pm.gintervals_all(), iterator=BIN)
    assert res.loc[res["chrom"] == "chr2", "v"].isna().all()
    assert (res.loc[res["chrom"] == "chr1", "v"] == 5).all()
    with pytest.raises(Exception, match="No such file"):
        _read()


def test_another_database_with_a_track_of_the_same_name(db, tmp_path):
    _create("d", 1)
    assert (_read() == 1).all()
    other = _make_db(tmp_path / "b", np.random.default_rng(SEED + 1))
    pm.gdb_init(str(other))
    _create("d", 3)
    assert (_read() == 3).all()
    pm.gdb_init(str(db))
    assert (_read() == 1).all()


def test_kept_files_are_read_in_forked_processes(db, monkeypatch):
    _create("d", 1)
    _create("e", 2)
    one = pm.gextract(["d", "e", "d + e"], pm.gintervals_all(), iterator=BIN)
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 4)
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 100)
    for _ in range(2):
        pd.testing.assert_frame_equal(pm.gextract(["d", "e", "d + e"], pm.gintervals_all(), iterator=BIN), one)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/maps")
def test_an_idle_session_lets_go_of_the_kept_files(db):
    """A kept mapping holds its file open, which on NFS keeps another process from removing the
    track: an idle session drops them."""
    _create("d", 1)
    chr1 = db / "tracks" / "d.track" / "chr1"
    time.sleep(2.1)     # files just written are read anew at every call
    old = _pymisha.pm_test_set_mmap_idle(1)
    try:
        assert (_read() == 1).all()
        assert _times_mapped(chr1) == 1
        deadline = time.monotonic() + 10
        while _times_mapped(chr1) and time.monotonic() < deadline:
            time.sleep(0.2)
        assert _times_mapped(chr1) == 0
        assert (_read() == 1).all()     # read again, and kept again
        assert _times_mapped(chr1) == 1
    finally:
        _pymisha.pm_test_set_mmap_idle(old)


def _python(script, *args):
    """Run script in a fresh interpreter that imports this pymisha."""
    pkg_root = os.path.dirname(os.path.dirname(pm.__file__))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [pkg_root, os.environ.get("PYTHONPATH")]))}
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", script, *map(str, args)], capture_output=True,
                         text=True, timeout=120, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stdout.strip()


_PRELUDE = """
import os, signal, sys, time
import _pymisha, pymisha as pm
db = sys.argv[1]
pm.gdb_init(db)
pm.CONFIG.update(multitasking=False, progress=False)
iv = pm.gintervals_all()
f = os.path.realpath(os.path.join(db, "tracks", "d.track", "chr1"))
def mapped(pid="self"):
    with open(f"/proc/{pid}/maps") as m:
        return sum(line.rstrip("\\n").endswith(f) for line in m)
_pymisha.pm_test_set_mmap_idle(1)
"""


@pytest.fixture
def two_tracks(db):
    _create("d", 1)
    _create("e", 2)
    time.sleep(2.1)     # files just written are mapped again at every call
    return db


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/maps")
def test_a_busy_session_drops_a_track_it_no_longer_reads(two_tracks):
    """The idle spell is a file's, not the session's: reading other tracks does not keep it."""
    out = _python(_PRELUDE + """
pm.gextract("d", iv, iterator=50)
first = mapped()
t0 = time.monotonic()
while time.monotonic() - t0 < 5:
    pm.gextract("e", iv, iterator=50)
    time.sleep(0.4)
print(first, mapped())
""", two_tracks)
    assert out == "1 0", f"d's chr1 mapped after its read, then after 5 s of reading e only: {out}"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/<pid>/maps")
def test_a_forked_child_starts_with_no_kept_files(two_tracks):
    """A child that reads nothing (a pool worker) would keep the inherited files for its whole
    life; one that reads keeps its own, and drops them once idle."""
    out = _python(_PRELUDE + """
pm.gextract("d", iv, iterator=50)
pid = os.fork()
if pid == 0:
    idle = mapped()
    pm.gextract("d", iv, iterator=50)
    read = mapped()
    time.sleep(3.5)                 # idle spell 1 s, the thread polls once a second
    os._exit(100 * idle + 10 * read + mapped())
print(mapped(), os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
""", two_tracks)
    assert out == "1 10", f"parent mapped, child (before a read, after it, idle): {out}"


def test_a_fork_while_the_kept_files_are_locked_does_not_deadlock_the_child(two_tracks):
    """A fork holds the lock of the kept files across, so the child does not inherit it held by a
    thread it does not have."""
    out = _python(_PRELUDE + """
pm.gextract("d", iv, iterator=50)
for _ in range(5):
    _pymisha.pm_test_kept_mmaps(300)        # a thread holds the lock for 300 ms
    pid = os.fork()
    if pid == 0:
        signal.alarm(10)                    # a deadlocked child dies, and the test fails, in 10 s
        pm.gextract("d", iv, iterator=50)   # takes the lock
        os._exit(0)
    if os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]):
        sys.exit("a child failed")
print("ok")
""", two_tracks)
    assert out == "ok"


def test_a_file_read_within_its_idle_spell_stays_kept(two_tracks):
    """Each read restarts a file's idle spell: a file read every 0.3 s, with a spell of 2 s, is never
    dropped."""
    out = _python(_PRELUDE + """
_pymisha.pm_test_set_mmap_idle(2)
pm.gextract("d", iv, iterator=50)
kept = []
t0 = time.monotonic()
while time.monotonic() - t0 < 7:
    time.sleep(0.3)
    kept.append(_pymisha.pm_test_kept_mmaps())    # before the read: dropped since the last one?
    pm.gextract("d", iv, iterator=50)
print(min(kept), max(kept))
""", two_tracks)
    assert out == "2 2", f"(fewest, most) kept files of d sampled before each read: {out}"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/task")
def test_the_dropping_thread_blocks_every_signal(two_tracks):
    """The thread the first read starts blocks the signals a session gets: they go to the thread
    that runs Python."""
    out = _python(_PRELUDE + """
def tasks():
    res = {}
    for t in os.listdir("/proc/self/task"):
        with open(f"/proc/self/task/{t}/status") as f:
            st = f.read()
        res[t] = int(st.split("SigBlk:")[1].split()[0], 16)
    return res
before = tasks()
pm.gextract("d", iv, iterator=50)
new = [blk for t, blk in tasks().items() if t not in before]
need = [signal.SIGINT, signal.SIGTERM, signal.SIGALRM, signal.SIGCHLD, signal.SIGHUP, signal.SIGUSR1]
print(len(new), all(blk >> (s - 1) & 1 for blk in new for s in need))
""", two_tracks)
    assert out == "1 True", f"(new threads, all of them block the signals): {out}"


@pytest.fixture
def host_clock():
    """Sets this host's clock ahead of those of the file systems by a number of seconds."""
    yield lambda seconds: _pymisha.pm_test_dbcache_clock_shift(int(seconds * 10**9))
    _pymisha.pm_test_dbcache_clock_shift(0)


@pytest.mark.parametrize("ahead", [0, -3000, 3000])
def test_a_change_is_dated_by_the_clock_of_the_file_server(db, host_clock, ahead):
    # A file server's clock ran 50 minutes ahead of the nodes': a track was listed and mapped anew at
    # every call for the 50 minutes after it was written. With a clock behind this host's, a track
    # just written counted as one that no later change could be missed of.
    host_clock(ahead)
    _create("d", 1)
    track = db / "tracks" / "d.track"
    assert not _pymisha.pm_test_file_settled(str(track))
    assert not _pymisha.pm_test_file_settled(str(track / "chr1"))
    assert (_read() == 1).all()
    time.sleep(2.1)
    assert _pymisha.pm_test_file_settled(str(track))
    assert _pymisha.pm_test_file_settled(str(track / "chr1"))
    assert (_read() == 1).all()
    _write_file(track / "new", "chr1", 7)
    os.replace(track / "new", track / "chr1")
    assert not _pymisha.pm_test_file_settled(str(track))
    assert (_read()[:10] == 7).all()
    assert not [f for f in os.listdir(db) if ".clock." in f]     # the file that measured the clock


def test_a_database_that_cannot_be_written_is_dated_by_this_hosts_clock(db):
    if os.geteuid() == 0:
        pytest.skip("root writes anywhere")
    _create("d", 1)
    time.sleep(2.1)
    # in a process that has opened no other database of this file system
    script = """if True:
        import os, sys, time
        import _pymisha
        import pymisha as pm
        db = sys.argv[1]
        track = os.path.join(db, "tracks", "d.track")
        pm.gdb_init(db)
        for mode in (0o555, 0o755):
            os.chmod(db, mode)
            for ahead in (3000, -3000):
                _pymisha.pm_test_dbcache_clock_shift(ahead * 10**9)
                st = os.stat(track)     # (a file server's clock may itself be minutes off this host's)
                by_host = max(st.st_mtime, st.st_ctime) + 2 < time.time() + ahead
                settled = _pymisha.pm_test_file_settled(track)
                print(settled == by_host if mode == 0o555 else settled, end=" ")
            assert (pm.gextract("d", pm.gintervals_all(), iterator=50, progress=False)["d"] == 1).all()
        """
    res = subprocess.run([sys.executable, "-c", script, str(db)], capture_output=True, text=True,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert res.stdout == "True True True True ", res.stdout + res.stderr


@pytest.mark.parametrize("two_d", [False, True])
def test_a_damaged_index_is_an_error_not_an_empty_sparse_track(tmp_path, two_d):
    """gtrack_info said "sparse", and gtrack_copy copied the track."""
    fasta = tmp_path / "g.fa"
    fasta.write_text(">chr1\n" + "ACGT" * 25 + "\n>chr2\nACGT\n")
    root = tmp_path / "db"
    pm.gdb_create(str(root), str(fasta))
    pm.gdb_init(str(root))
    if two_d:
        pm.gtrack_2d_create("t", "d", pm.gintervals_2d("chr1", 0, 10, "chr1", 0, 10), [1.0])
    else:
        pm.gtrack_create_dense("t", "d", pm.gintervals("chr1", 0, 100), [1.0], 10)
    index = root / "tracks" / "t.track" / "track.idx"
    data = bytearray(index.read_bytes())
    data[50 if two_d else 40] ^= 1
    index.write_bytes(data)
    pm.gdb_init(str(root))
    assert pm.gtrack_ls() == ["t"]
    for call in (lambda: pm.gtrack_info("t"), lambda: pm.gtrack_copy("t", "t2")):
        with pytest.raises(Exception, match="track.idx"):
            call()
    assert pm.gtrack_ls() == ["t"]
    pm.gtrack_rm("t", force=True)
    assert not pm.gtrack_ls()
