"""Attribute updates by several processes: each reads the file under a lock, so none is lost."""

import fcntl
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd
import pytest
from _chromdb_helpers import _CHROMDB

import pymisha as pm
from pymisha import _db_trash, tracks

SRC = Path(__file__).parent / "testdb" / "trackdb" / "test"
REPO = Path(pm.__file__).resolve().parents[1]


@pytest.fixture
def db(tmp_path):
    """A copy of the test database."""
    root = tmp_path / "db"
    shutil.copytree(SRC, root, symlinks=True,
                    ignore=shutil.ignore_patterns(".db.cache*", ".trash.*", ".pymisha-publish.lock", "*.lock"))
    pm.gdb_init(str(root))
    return root


def _track_dir(root, track="sparse_track"):
    return root / "tracks" / f"{track}.track"


_WORKER = """
import sys
sys.path.insert(0, sys.argv[1])
import pandas as pd
import pymisha as pm
pm.gdb_init(sys.argv[2])
me = sys.argv[3]
print("ready", flush=True)
sys.stdin.readline()
for i in range(20):
    pm.gtrack_attr_set("sparse_track", f"w{me}.{i}", "1")
    if i < 5:
        pm.gintervals_attr_set("small", f"w{me}.{i}", "1")
        pm.gtrack_attr_import(pd.DataFrame({f"i{me}.{i}": ["1", "1"]}, index=["sparse_track", "dense_track"]))
"""


def test_updates_of_eight_processes_are_all_kept(db):
    pm.gintervals_save(pm.gintervals("chr1", 0, 10), "small")
    workers = [subprocess.Popen([sys.executable, "-c", _WORKER, str(REPO), str(db), str(i)], text=True,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE) for i in range(8)]
    for w in workers:
        assert w.stdout.readline() == "ready\n"
    for w in workers:
        w.stdin.write("\n")
        w.stdin.flush()
    for w in workers:
        w.communicate(timeout=100)
        assert w.returncode == 0
    found = pm.gtrack_attr_export("sparse_track").columns
    assert sum(c.startswith("w") for c in found) == 160
    assert sum(c.startswith("i") for c in found) == 40
    assert sum(c.startswith("i") for c in pm.gtrack_attr_export("dense_track").columns) == 40
    assert len(pm.gintervals_attr_export("small").columns) == 40


_UPDATE_WORKER = """
import sys
sys.path.insert(0, sys.argv[1])
import pymisha as pm
pm.gdb_init(sys.argv[2])
chrom = sys.argv[3]
print("ready", flush=True)
sys.stdin.readline()
for i in range(1, 31):
    pm.gintervals_update("small", pm.gintervals(chrom, 0, i), chrom=chrom)
    # the last write of the other process is of another chromosome: this one is as it was left
    found = pm.gintervals_load("small", chrom=chrom)
    assert found["end"].tolist() == [i], found
"""


def test_updates_of_a_small_set_by_processes_are_all_kept(db):
    chroms = ["chr1", "chr2", "chrX"]
    pm.gintervals_save(pm.gintervals(chroms, 0, 1000), "small")
    workers = [subprocess.Popen([sys.executable, "-c", _UPDATE_WORKER, str(REPO), str(db), c], text=True,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE) for c in chroms]
    for w in workers:
        assert w.stdout.readline() == "ready\n"
    for w in workers:
        w.stdin.write("\n")
        w.stdin.flush()
    for w in workers:
        w.communicate(timeout=100)
        assert w.returncode == 0
    assert pm.gintervals_load("small")["end"].tolist() == [30, 30, 30]


def test_an_update_waits_for_the_lock_of_the_attributes(db, monkeypatch):
    monkeypatch.setattr(_db_trash, "_PUBLISH_WAIT", 0.2)
    pm.gintervals_save(pm.gintervals("chr1", 0, 10), "small")
    with open(db / "tracks" / ".iattr.lock", "ab") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError, match="Another process keeps the lock of the attributes"):
            pm.gintervals_update("small", pm.gintervals("chr1", 0, 20), chrom="chr1")
    assert pm.gintervals_load("small")["end"].tolist() == [10]
    pm.gintervals_update("small", pm.gintervals("chr1", 0, 20), chrom="chr1")
    assert pm.gintervals_load("small")["end"].tolist() == [20]


def test_updates_of_threads_are_all_kept(db):
    def work(me):
        for i in range(10):
            with tracks._changed_track_attributes("sparse_track") as attrs:
                attrs[f"w{me}.{i}"] = "1"

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(c.startswith("w") for c in pm.gtrack_attr_export("sparse_track").columns) == 40


def test_the_lock_files(db):
    """The names R misha locks too."""
    pm.gtrack_attr_set("sparse_track", "note", "a")
    pm.gintervals_save(pm.gintervals("chr1", 0, 10), "small")
    pm.gintervals_attr_set("small", "note", "a")
    assert (_track_dir(db) / ".attributes.lock").is_file()
    assert (db / "tracks" / ".iattr.lock").is_file()


@pytest.mark.parametrize("what", ["track", "intervals"])
def test_a_lock_held_elsewhere_is_waited_for_and_then_an_error(db, monkeypatch, what):
    monkeypatch.setattr(_db_trash, "_PUBLISH_WAIT", 0.2)
    pm.gintervals_save(pm.gintervals("chr1", 0, 10), "small")
    if what == "track":
        lock, write = _track_dir(db) / ".attributes.lock", lambda: pm.gtrack_attr_set("sparse_track", "note", "a")
    else:
        lock, write = db / "tracks" / ".iattr.lock", lambda: pm.gintervals_attr_set("small", "note", "a")
    with open(lock, "ab") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError, match="Another process keeps the lock of the attributes"):
            write()
        # readers do not wait
        assert pm.gtrack_attr_get("sparse_track", "note") == ""
        monkeypatch.setattr(_db_trash, "_PUBLISH_WAIT", 60)
        release = threading.Timer(0.3, lambda: fcntl.flock(held, fcntl.LOCK_UN))
        release.start()
        write()
        release.join()
    get = pm.gtrack_attr_get if what == "track" else pm.gintervals_attr_get
    assert get("sparse_track" if what == "track" else "small", "note") == "a"


def test_an_update_starts_from_the_file_as_it_is_under_the_lock(db, monkeypatch):
    """What another process wrote while this one waited for the lock is kept."""
    path = _track_dir(db) / ".attributes"
    pm.gtrack_attr_set("sparse_track", "note", "a")
    real = tracks._attributes_lock

    def after_another(p):
        path.write_bytes(path.read_bytes() + b"other\x001\x00")
        return real(p)

    monkeypatch.setattr(tracks, "_attributes_lock", after_another)
    pm.gtrack_attr_set("sparse_track", "note", "b")
    monkeypatch.undo()
    assert pm.gtrack_attr_get("sparse_track", "other") == "1"
    assert pm.gtrack_attr_get("sparse_track", "note") == "b"


def test_an_unchanged_attribute_is_not_written_again(db):
    pm.gtrack_attr_set("sparse_track", "note", "a")
    path = _track_dir(db) / ".attributes"
    before = path.stat()
    pm.gtrack_attr_set("sparse_track", "note", "a")
    assert (path.stat().st_ino, path.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


@pytest.mark.parametrize("bad, error", [("a\x00b", ValueError), ("\ud800", UnicodeEncodeError)])
def test_a_value_the_file_cannot_hold_writes_nothing(db, bad, error):
    table = pd.DataFrame({"note": ["fine", bad]}, index=["dense_track", "sparse_track"], dtype=object)
    with pytest.raises(error):
        pm.gtrack_attr_import(table)
    assert pm.gtrack_attr_get("dense_track", "note") == ""
    with pytest.raises(error):
        pm.gtrack_attr_set("sparse_track", "note", bad)
    pm.gintervals_save(pm.gintervals("chr1", 0, 10), "s1")
    pm.gintervals_save(pm.gintervals("chr1", 0, 10), "s2")
    with pytest.raises(error):
        pm.gintervals_attr_import(table.set_axis(["s1", "s2"]))
    assert pm.gintervals_attr_get("s1", "note") == ""


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes any file")
def test_a_track_that_cannot_be_written_fails_the_import_before_any_write(db):
    track = _track_dir(db)
    pm.gtrack_attr_set("sparse_track", "note", "old")
    table = pd.DataFrame({"note": ["new", "new"]}, index=["dense_track", "sparse_track"])
    (track / ".attributes").chmod(0o440)
    with pytest.raises(PermissionError):
        pm.gtrack_attr_import(table)
    (track / ".attributes").chmod(0o660)
    mode = track.stat().st_mode
    track.chmod(0o550)
    try:
        with pytest.raises(PermissionError):
            pm.gtrack_attr_import(table)
    finally:
        track.chmod(mode)
    assert pm.gtrack_attr_get("dense_track", "note") == ""


def test_a_copy_leaves_out_locks_and_temporary_files(db, tmp_path):
    pm.gtrack_attr_set("sparse_track", "note", "a")
    pm.gtrack_var_set("sparse_track", "v", 1)
    track = _track_dir(db)
    (track / _db_trash._gdb_staging_name(".attributes")).write_bytes(b"x")
    (track / "vars" / _db_trash._gdb_staging_name("v")).write_bytes(b"x")
    pm.gtrack_copy("sparse_track", "copied")
    pm.gdb_subset(str(tmp_path / "sub"), tracks="sparse_track", intervals=[], verbose=False)
    pm.gdataset_save(str(tmp_path / "dataset"), "", tracks="sparse_track")
    for copy in (_track_dir(db, "copied"), _track_dir(tmp_path / "sub"), _track_dir(tmp_path / "dataset")):
        assert [p.name for p in copy.rglob("*") if p.name.endswith(".lock") or ".tmp." in p.name] == []
        assert (copy / "vars" / "v").is_file()
        assert b"note\x00a\x00" in (copy / ".attributes").read_bytes()


def test_a_dataset_leaves_out_the_locks_and_temporary_files_of_a_directory_backed_set(tmp_path):
    from _chromdb_helpers import copy_r_bigset, unsorted_db

    root = unsorted_db(tmp_path / "db")
    big = copy_r_bigset("big1d_idx", root)
    pm.gdb_init(root)
    pm.gintervals_attr_set("big1d_idx", "note", "a")
    (big / _db_trash._gdb_staging_name(".meta")).write_bytes(b"x")
    pm.gdataset_save(str(tmp_path / "dataset"), "", intervals="big1d_idx")
    copy = tmp_path / "dataset" / "tracks" / "big1d_idx.interv"
    assert {p.name for p in big.iterdir()} - {p.name for p in copy.iterdir()} == {
        p.name for p in big.iterdir() if p.name.endswith(".lock") or ".tmp." in p.name} != set()


def test_a_directory_backed_set_with_a_lock_still_loads_by_its_index(tmp_path):
    from _chromdb_helpers import copy_r_bigset, unsorted_db

    from pymisha.intervals import _intervset_is_indexed

    root = unsorted_db(tmp_path / "db")
    big = copy_r_bigset("big1d_idx", root)
    pm.gdb_init(root)
    assert _intervset_is_indexed(big)
    before = pm.gintervals_load("big1d_idx")
    pm.gintervals_attr_set("big1d_idx", "note", "a")
    assert (big / ".iattr.lock").is_file()
    assert _intervset_is_indexed(big)
    assert pm.gintervals_load("big1d_idx").equals(before)


_BIG_UPDATE_WORKER = """
import sys
sys.path.insert(0, sys.argv[1])
import pymisha as pm
import pymisha.intervals
pymisha.intervals._BIG_INTERVALS_SIZE = 0   # a set of any size stays big
pm.gdb_init(sys.argv[2])
chrom = sys.argv[3]
row = pm.gintervals_load("big1d", chrom=chrom).iloc[:1]
print("ready", flush=True)
sys.stdin.readline()
for i in range(1, 13):
    pm.gintervals_update("big1d", row.assign(start=0, end=i), chrom=chrom)
    found = pm.gintervals_load("big1d", chrom=chrom)
    assert found["end"].tolist() == [i], found
"""


def test_updates_of_a_big_set_by_processes_are_all_kept(tmp_path):
    """Each reads, changes and writes the statistics of all the chromosomes, in .meta."""
    root = tmp_path / "db"
    shutil.copytree(_CHROMDB, root)
    pm.gdb_init(str(root))
    chroms = pm.gintervals_load("big1d")["chrom"].astype(str).unique().tolist()[:3]
    assert len(chroms) > 1
    others = pm.gintervals_load("big1d").query("chrom not in @chroms")
    workers = [subprocess.Popen([sys.executable, "-c", _BIG_UPDATE_WORKER, str(REPO), str(root), c], text=True,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE) for c in chroms]
    for w in workers:
        assert w.stdout.readline() == "ready\n"
    for w in workers:
        w.stdin.write("\n")
        w.stdin.flush()
    for w in workers:
        w.communicate(timeout=100)
        assert w.returncode == 0
    assert (root / "tracks" / "big1d.interv").is_dir()
    found = pm.gintervals_load("big1d")
    assert found[found["chrom"].isin(chroms)]["end"].tolist() == [12] * len(chroms)
    assert len(found) == len(chroms) + len(others)


def test_an_update_of_a_big_set_waits_for_the_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(_db_trash, "_PUBLISH_WAIT", 0.2)
    monkeypatch.setattr(pm.intervals, "_BIG_INTERVALS_SIZE", 0)
    root = tmp_path / "db"
    shutil.copytree(_CHROMDB, root)
    pm.gdb_init(str(root))
    before = pm.gintervals_load("big1d")
    chrom = str(before["chrom"].iloc[0])
    with open(root / "tracks" / ".iattr.lock", "ab") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError, match="Another process keeps the lock of the attributes"):
            pm.gintervals_update("big1d", None, chrom=chrom)
    pd.testing.assert_frame_equal(pm.gintervals_load("big1d"), before)
    pm.gintervals_update("big1d", None, chrom=chrom)
    assert chrom not in set(pm.gintervals_load("big1d")["chrom"])


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes any file")
@pytest.mark.parametrize("lock_file", [False, True])
def test_a_big_set_is_converted_where_its_directory_cannot_be_written(tmp_path, lock_file):
    """The lock of the sets of the directory cannot be taken there; that of the set itself is."""
    root = tmp_path / "db"
    shutil.copytree(_CHROMDB, root)
    pm.gdb_init(str(root))
    before = pm.gintervals_load("big1d")
    tracks = root / "tracks"
    mode = tracks.stat().st_mode
    if lock_file:
        (tracks / ".iattr.lock").touch(0o444)
    tracks.chmod(0o555)
    try:
        pm.gintervals_convert_to_indexed("big1d", remove_old=True)
    finally:
        tracks.chmod(mode)
    assert (tracks / "big1d.interv" / "intervals.idx").is_file()
    assert (tracks / "big1d.interv" / ".iattr.lock").is_file()
    pd.testing.assert_frame_equal(pm.gintervals_load("big1d"), before)
