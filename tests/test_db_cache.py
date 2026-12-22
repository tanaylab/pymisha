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
_N_COPIES = 28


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
