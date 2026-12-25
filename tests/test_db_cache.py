"""The track and interval-set names a database open reads from ``<groot>/.db.cache``.

R misha keeps the names of a database's tracks and interval sets in ``.db.cache`` and reads
them from there unless the cache is marked dirty (misha's R/db-cache.R). pymisha reads and
writes the same file, and ``.db.cache.stamps`` beside it, which tells whether the names are
still those a scan of ``tracks/`` gives: whatever changed the database since the cache was
written (pymisha, R misha, a change by hand), an open lists what a rescan lists.
"""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _r_serialize, _shared
from pymisha._shared import _pymisha

# A directory that changed within the last 2 s (FileStamp::SETTLE_NS) is not vouched for by the
# stamps, so the copies are made, then left to settle, before the tests open them
_SETTLE_S = 2.2
_N_COPIES = 33


def _copy_db(dst: Path) -> Path:
    shutil.copytree(TESTDB_ROOT, dst, symlinks=True,
                    ignore=shutil.ignore_patterns(".db.cache*", ".trash.*", ".pymisha-publish.lock"))
    # a track and a directory of tracks reached through links, as in many lab databases
    outside = dst.parent / f"{dst.name}_outside"
    outside.mkdir()
    shutil.copytree(dst / "tracks" / "sparse_track.track", outside / "linked.track")
    (outside / "ns").mkdir()
    shutil.copytree(dst / "tracks" / "sparse_track.track", outside / "ns" / "in_ns.track")
    os.symlink(outside / "linked.track", dst / "tracks" / "linked.track")
    os.symlink(outside / "ns", dst / "tracks" / "linkns")
    return dst


@pytest.fixture(scope="module")
def _settled(tmp_path_factory):
    base = tmp_path_factory.mktemp("dbcache")
    copies = [_copy_db(base / f"db{i}") for i in range(_N_COPIES)]
    time.sleep(_SETTLE_S)
    return {"base": base, "copies": copies, "made": len(copies)}


@pytest.fixture
def db(_settled):
    if not _settled["copies"]:
        _settled["made"] += 1
        _settled["copies"].append(_copy_db(_settled["base"] / f"db{_settled['made']}"))
        time.sleep(_SETTLE_S)
    return _settled["copies"].pop()


def _names():
    return sorted(_pymisha.pm_track_names()), sorted(_pymisha.pm_interv_names())


def _open(db):
    pm.gdb_init(str(db))
    return _names()


def _rescan():
    pm.gdb_reload()
    return _names()


def _flags(db):
    return sorted(f for f in os.listdir(db) if f.startswith((".db.cache.dirty", ".db.cache.lock")))


def _cached(db):
    res = _r_serialize.read(os.path.join(db, ".db.cache"))
    return sorted(res[0]), sorted(res[1])


def _write_r_cache(path, tracks, intervals):
    """A .db.cache as R's serialize() writes it by default (format version 3)."""
    out = bytearray(b"X\n")
    out += struct.pack(">iii", 3, 0x00040302, 0x00030500)
    out += struct.pack(">i", 5) + b"UTF-8"
    out += struct.pack(">ii", 19, 2)
    for names in (tracks, intervals):
        out += struct.pack(">ii", 16, len(names))
        for s in names:
            raw = s.encode()
            out += struct.pack(">ii", 9 | (64 << 12), len(raw)) + raw
    Path(path).write_bytes(bytes(out))


def _add_track(db, rel):
    shutil.copytree(Path(db) / "tracks" / "sparse_track.track", Path(db) / "tracks" / rel)


def test_an_open_writes_the_names_to_the_cache_and_the_next_open_reads_them(db):
    names = _open(db)
    assert "linked" in names[0] and "linkns.in_ns" in names[0] and "subdir.dense_track2" in names[0]
    # the names R misha lists, in the file it reads, with the stamps that vouch for them
    assert _cached(db) == names
    assert os.path.exists(os.path.join(db, ".db.cache.stamps"))
    assert _flags(db) == []

    # read from the cache: nothing is written to the database (a rescan sets a flag and removes it)
    listing, st = sorted(os.listdir(db)), os.stat(db)
    assert _open(db) == names
    assert sorted(os.listdir(db)) == listing
    assert (os.stat(db).st_mtime_ns, os.stat(db).st_ctime_ns) == (st.st_mtime_ns, st.st_ctime_ns)
    assert _rescan() == names


def _hand_add(db):
    _add_track(db, "hand.track")
    return {"hand"}, set()


def _hand_add_nested(db):
    _add_track(db, "subdir/hand.track")
    return {"subdir.hand"}, set()


def _hand_add_in_new_dir(db):
    (Path(db) / "tracks" / "newdir").mkdir()
    _add_track(db, "newdir/hand.track")
    return {"newdir.hand"}, set()


def _hand_add_in_linked_dir(db):
    shutil.copytree(Path(db) / "tracks" / "sparse_track.track", Path(f"{db}_outside") / "ns" / "hand.track")
    return {"linkns.hand"}, set()


def _hand_remove(db):
    shutil.rmtree(Path(db) / "tracks" / "sparse_track.track")
    return set(), {"sparse_track"}


def _hand_remove_nested(db):
    shutil.rmtree(Path(db) / "tracks" / "subdir" / "dense_track2.track")
    return set(), {"subdir.dense_track2"}


def _hand_rename(db):
    tracks = Path(db) / "tracks"
    os.rename(tracks / "sparse_track.track", tracks / "renamed.track")
    return {"renamed"}, {"sparse_track"}


def _link_target_removed(db):
    # the link stays, its directory does not change: only what it leads to does
    shutil.rmtree(Path(f"{db}_outside") / "linked.track")
    return set(), {"linked"}


def _interval_set_added(db):
    tracks = Path(db) / "tracks"
    shutil.copy(tracks / "annotations.interv", tracks / "subdir" / "hand_iv.interv")
    return set(), set()


def _r_wrote_a_name(db):
    # R misha adds the name of a track it creates to the cache in place (.gdb.cache_update_lists)
    tracks, intervals = _cached(db)
    _write_r_cache(os.path.join(db, ".db.cache"), sorted(tracks + ["ghost"]), intervals)
    return set(), {"ghost"}


def _r_marked_dirty(db):
    # as R misha 5.16.0 and later mark it (.gdb.cache_mark_dirty), with a name only it lists
    tracks, intervals = _cached(db)
    _write_r_cache(os.path.join(db, ".db.cache"), sorted(tracks + ["ghost"]), intervals)
    Path(db, ".db.cache.dirty.otherhost-1-file1234").write_text("2026-01-01 00:00:00.000000\n")
    return set(), {"ghost"}


def _old_version_marked_dirty(db):
    Path(db, ".db.cache.dirty").write_text("2026-01-01T00:00:00\n")
    _add_track(db, "hand.track")
    return {"hand"}, set()


def _old_cache_without_stamps(db):
    # a cache an older version wrote, which lists a track removed since
    tracks, intervals = _cached(db)
    os.unlink(os.path.join(db, ".db.cache.stamps"))
    _write_r_cache(os.path.join(db, ".db.cache"), sorted(tracks + ["ghost"]), intervals)
    return set(), {"ghost"}


def _stamps_of_another_format(db):
    path = Path(db, ".db.cache.stamps")
    lines = path.read_text().split("\n")
    path.write_text("\n".join(["pymisha .db.cache stamps 0", *lines[1:]]))
    _add_track(db, "subdir/hand.track")
    # (the directory changed, and the stamps would tell, if they were read)
    return {"subdir.hand"}, set()


def _cache_cut_short(db):
    path = Path(db, ".db.cache")
    path.write_bytes(path.read_bytes()[:40])
    return set(), set()


@pytest.mark.parametrize("change", [
    _hand_add, _hand_add_nested, _hand_add_in_new_dir, _hand_add_in_linked_dir, _hand_remove,
    _hand_remove_nested, _hand_rename, _link_target_removed, _interval_set_added, _r_wrote_a_name,
    _r_marked_dirty, _old_version_marked_dirty, _old_cache_without_stamps, _stamps_of_another_format,
    _cache_cut_short,
], ids=lambda f: f.__name__.lstrip("_"))
def test_an_open_after_a_change_lists_what_a_rescan_lists(db, change):
    tracks, intervals = _open(db)
    assert os.path.exists(os.path.join(db, ".db.cache.stamps"))

    added, removed = change(db)
    got = _open(db)
    assert added <= set(got[0]) and not removed & set(got[0])
    if change is _interval_set_added:
        assert "subdir.hand_iv" in got[1]
    assert got == _rescan()
    # the cache was written again, and the dirty flags of the marks before the open are gone
    if change is _link_target_removed:
        # (R misha lists a <name>.track link to nothing, pymisha does not)
        assert _cached(db) == (sorted(got[0] + ["linked"]), got[1])
    else:
        assert _cached(db) == got
    assert _flags(db) == []
    # and is read back
    assert _open(db) == got


def test_a_dataset_changed_since_its_cache_was_written_lists_its_names_on_disk(db, _settled):
    other = _settled["copies"].pop()
    pm.gdb_init(str(db))
    pm.gdataset_load(str(other), force=True)
    assert os.path.exists(os.path.join(other, ".db.cache.stamps"))
    assert "ds_only" not in _pymisha.pm_track_names()

    _add_track(other, "ds_only.track")
    pm.gdb_init(str(db))
    pm.gdataset_load(str(other), force=True)
    assert "ds_only" in _pymisha.pm_track_names()
    assert os.path.realpath(pm.gtrack_dataset("ds_only")) == os.path.realpath(other)
    assert "ds_only" in _cached(other)[0]


def test_setting_the_loaded_datasets_again_lists_nothing_again(db):
    # (gdb_init lists the names once: it used to set the empty list of datasets after the open,
    # which scanned every track a second time)
    pm.gdb_init(str(db))
    _add_track(db, "hand.track")
    _pymisha.pm_dbsetdatasets([])
    assert "hand" not in _pymisha.pm_track_names()
    pm.gdb_reload()
    assert "hand" in _pymisha.pm_track_names()


def test_the_cache_holds_the_names_r_misha_lists(db):
    tracks = Path(db) / "tracks"
    # pymisha lists a track directory whose name has a dot and a .interv2d set, R misha neither;
    # R misha lists a <name>.track that is a file, pymisha does not
    _add_track(db, "a.b.track")
    shutil.copy(tracks / "annotations.interv", tracks / "iv2.interv2d")
    (tracks / "plain.track").write_text("")
    names = _open(db)
    assert "a.b" in names[0] and "plain" not in names[0] and "iv2" in names[1]
    cached = _cached(db)
    assert "a.b" not in cached[0] and "plain" in cached[0] and "iv2" not in cached[1]
    assert set(cached[0]) ^ set(names[0]) == {"a.b", "plain"}
    # the stamps would vouch for names pymisha does not list: none, and each open rescans
    assert not os.path.exists(os.path.join(db, ".db.cache.stamps"))
    assert _open(db) == names
    assert _flags(db) == []


def test_a_rescan_that_cannot_take_the_lock_lists_the_names_and_leaves_the_cache_as_it_was(db):
    _open(db)
    cache = Path(db, ".db.cache").read_bytes()
    _add_track(db, "hand.track")
    # another session holds the lock all along (for less than the 30 s after which it is broken)
    lock = Path(db, ".db.cache.lock")
    lock.write_text("otherhost 1 file1234\n")
    assert "hand" in _open(db)[0]
    assert Path(db, ".db.cache").read_bytes() == cache
    assert lock.read_text() == "otherhost 1 file1234\n"
    # its own dirty flag is gone with it: the next session to take the lock writes the cache
    lock.unlink()
    assert _flags(db) == []
    assert "hand" in _open(db)[0]
    assert "hand" in _cached(db)[0]


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere")
def test_a_database_whose_root_cannot_be_written_is_read_and_left_as_it_is(db):
    names = _open(db)
    os.chmod(db, 0o555)
    try:
        assert _open(db) == names
        _add_track(db, "hand.track")
        listing = sorted(os.listdir(db))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = _open(db)
        assert "hand" in got[0]
        assert got == _rescan()
        assert sorted(os.listdir(db)) == listing
    finally:
        os.chmod(db, 0o750)
        pm.gdb_init(str(TESTDB_ROOT))


def test_a_write_marks_the_cache_dirty_for_every_version_of_r_misha(db):
    _open(db)
    pm.gtrack_create_sparse("new_sp", "x", pm.gintervals("chr1", 0, 10), [1])
    marks = [f for f in _flags(db) if f.startswith(".db.cache.dirty.")]
    assert len(marks) == 1
    # the flag of earlier versions holds the mark's token
    assert Path(db, ".db.cache.dirty").read_text().strip() == marks[0][len(".db.cache.dirty."):]
    assert "new_sp" in _open(db)[0]
    assert _flags(db) == []
    assert "new_sp" in _cached(db)[0]


def test_the_user_root_is_scanned_and_gets_no_cache(db, _settled):
    user = _settled["copies"].pop()
    pm.gdb_init(str(db), str(user))
    assert not [f for f in os.listdir(user) if f.startswith(".db.cache")]
    _add_track(user, "user_only.track")
    pm.gdb_init(str(db), str(user))
    assert "user_only" in _pymisha.pm_track_names()
    assert str(user) == _shared._UROOT


def test_a_link_back_to_a_directory_the_scan_is_in_is_not_looked_into_as_in_r(db):
    # R misha's scan (fts with FTS_LOGICAL) does not look into a directory that it is in already;
    # pymisha's looked into it again, down to the most links a path may have, and wrote the names
    # it found so into .db.cache, which R misha sessions then listed
    names = _open(db)
    outside = Path(f"{db}_outside")
    os.symlink("..", Path(db) / "tracks" / "subdir" / "up")
    os.symlink(outside / "ptr", Path(db) / "tracks" / "subdir" / "here")
    os.symlink(Path(db) / "tracks", outside / "ns" / "back")
    os.symlink(Path(db) / "tracks" / "subdir", outside / "ptr")
    # (in another process first: with several such links a scan that looks into them does not end)
    code = "import sys, pymisha as pm\npm.gdb_init(sys.argv[1])\nprint(' '.join(sorted(pm.gtrack_ls())))\n"
    res = subprocess.run([sys.executable, "-c", code, str(db)], capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.split() == names[0]
    got = _open(db)
    assert got == names
    assert _cached(db) == names
    assert _rescan() == names
    time.sleep(_SETTLE_S)
    assert _open(db) == names and os.path.exists(os.path.join(db, ".db.cache.stamps"))
    # where such a link leads is vouched for too: led elsewhere, by a change outside tracks/, it is
    # looked into
    shutil.copytree(Path(db) / "tracks" / "sparse_track.track", outside / "sub2" / "hand.track")
    os.unlink(outside / "ptr")
    os.symlink(outside / "sub2", outside / "ptr")
    got = _open(db)
    assert "subdir.here.hand" in got[0]
    assert got == _rescan()


def test_many_directories_and_links_are_listed_as_a_scan_in_turn_lists_them(db):
    # the directories at one depth, and the links among their entries, are looked at by several
    # threads: the names and the stamps are those of a scan of one directory after another
    tracks = Path(db) / "tracks"
    outside = Path(f"{db}_outside")
    expected = set(_open(db)[0])
    for i in range(40):
        d = tracks / f"dir{i:02d}"
        (d / "sub").mkdir(parents=True)
        for j in range(3):
            (d / f"t{j}.track").mkdir()
            expected.add(f"dir{i:02d}.t{j}")
        (d / "sub" / "deep.track").mkdir()
        expected.add(f"dir{i:02d}.sub.deep")
        (outside / f"many{i}.track").mkdir()
        os.symlink(outside / f"many{i}.track", d / "linked.track")
        expected.add(f"dir{i:02d}.linked")
        os.symlink(d, d / "sub" / "back")                       # a cycle is not looked into
        (d / "sub" / "set.interv").write_bytes(b"")
    intervs = sorted({*_names()[1], *(f"dir{i:02d}.sub.set" for i in range(40))})
    time.sleep(_SETTLE_S)
    assert _rescan() == (sorted(expected), intervs)
    stamps = (Path(db) / ".db.cache.stamps").read_bytes()
    assert stamps.count(b"\nL ") >= 80
    assert _rescan() == (sorted(expected), intervs)
    assert (Path(db) / ".db.cache.stamps").read_bytes() == stamps
    assert _cached(db) == (sorted(expected), intervs)
    assert _open(db) == (sorted(expected), intervs)


def _other_file_system(path):
    """A new directory on a file system other than path's (a tmpfs), None if there is none."""
    for base in ("/dev/shm", "/run/shm"):
        try:
            if os.path.isdir(base) and os.stat(base).st_dev != os.stat(path).st_dev:
                return Path(tempfile.mkdtemp(dir=base, prefix="pymisha-dbcache-"))
        except OSError:
            continue
    return None


def test_a_directory_on_another_file_system_gets_no_stamps(db):
    # Its times are those of another clock than the one the stamps are timed by (the database
    # root's), which may disagree with it by more than the settle time: a change made right after
    # the scan listed the directory, in the same tick of its clock, would be missed for good
    other = _other_file_system(db)
    if other is None:
        pytest.skip("no second file system to put a directory of tracks on")
    try:
        shutil.copytree(Path(db) / "tracks" / "subdir", other / "subdir")
        shutil.rmtree(Path(db) / "tracks" / "subdir")
        os.symlink(other / "subdir", Path(db) / "tracks" / "subdir")
        time.sleep(_SETTLE_S)
        names = _open(db)
        assert "subdir.dense_track2" in names[0]
        assert _cached(db) == names
        assert not os.path.exists(os.path.join(db, ".db.cache.stamps"))
        shutil.copytree(Path(db) / "tracks" / "sparse_track.track", other / "subdir" / "hand.track")
        assert "subdir.hand" in _open(db)[0]
        assert _flags(db) == []
    finally:
        shutil.rmtree(other, ignore_errors=True)


def _write_lock(db, age):
    """A lock of another session's, made `age` seconds ago by the clock of its file system."""
    lock = Path(db, ".db.cache.lock")
    lock.write_text("otherhost 1 file1234\n")
    probe = Path(db, ".probe")
    probe.write_text("")
    now = probe.stat().st_mtime
    probe.unlink()
    os.utime(lock, (now - age, now - age))
    return lock


def test_a_lock_left_behind_is_judged_by_the_clock_of_its_file_system(db):
    # This host's clock an hour behind the file server's (as seen between cluster nodes and a
    # file server): a lock that a killed session left a minute ago is broken all the same
    _open(db)
    _add_track(db, "hand.track")
    lock = _write_lock(db, 60)
    _pymisha.pm_test_dbcache_clock_shift(-3600 * 10**9)
    try:
        start = time.monotonic()
        got = _open(db)
        took = time.monotonic() - start
    finally:
        _pymisha.pm_test_dbcache_clock_shift(0)
    assert "hand" in got[0]
    assert took < 4     # (a lock kept costs two waits of 5 s)
    assert not lock.exists()
    assert "hand" in _cached(db)[0]
    assert _flags(db) == []


def test_a_live_lock_is_kept_when_this_host_clock_is_ahead(db):
    # This host's clock an hour ahead of the file server's: a lock just taken by another session
    # is not judged an hour old and broken
    _open(db)
    cache = Path(db, ".db.cache").read_bytes()
    _add_track(db, "hand.track")
    lock = _write_lock(db, 0)
    _pymisha.pm_test_dbcache_clock_shift(3600 * 10**9)
    try:
        got = _open(db)
    finally:
        _pymisha.pm_test_dbcache_clock_shift(0)
    assert "hand" in got[0]
    assert lock.read_text() == "otherhost 1 file1234\n"
    assert Path(db, ".db.cache").read_bytes() == cache
    assert not [f for f in os.listdir(db) if f.startswith(".db.cache.lock.")]
    lock.unlink()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="an address space limit (RLIMIT_AS) holds on Linux")
def test_a_cache_with_a_corrupt_count_is_rescanned(db):
    # A count of 2^31 - 1 names: reserving room for them all failed under a memory limit (as a
    # cluster job has), and the open with it, where R misha rescans
    names = _open(db)
    head = b"X\n" + struct.pack(">iii", 3, 0x00040302, 0x00030500) + struct.pack(">i", 5) + b"UTF-8"
    body = (struct.pack(">ii", 19, 2) + struct.pack(">ii", 16, 0x7FFFFFFF) + struct.pack(">ii", 9 | (64 << 12), 5)
            + b"dense")
    Path(db, ".db.cache").write_bytes(head + body)
    code = (
        "import resource, signal, sys\n"
        "signal.alarm(120)\n"
        "import pymisha as pm\n"
        "vm = int(open('/proc/self/status').read().split('VmSize:')[1].split()[0]) * 1024\n"
        "resource.setrlimit(resource.RLIMIT_AS, (vm + (8 << 30), resource.RLIM_INFINITY))\n"
        "pm.gdb_init(sys.argv[1])\n"
        "print(' '.join(sorted(pm.gtrack_ls())))\n"
    )
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    res = subprocess.run([sys.executable, "-c", code, str(db)], capture_output=True, text=True, env=env, timeout=180)
    assert res.returncode == 0, res.stderr[-2000:]
    assert res.stdout.split() == names[0]
    assert _cached(db) == names
