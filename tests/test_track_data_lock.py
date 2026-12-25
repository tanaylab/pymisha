"""Calls that change the data files of a track in place (gtrack_modify, the conversions to the indexed
format) take turns: each works on a copy of a file and puts it in its place."""

import fcntl
import multiprocessing
import shutil
import threading
from pathlib import Path

import numpy as np
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _db_trash

CHROMS = ("chr1", "chr2")


@pytest.fixture(params=["indexed", "per-chromosome"])
def track(tmp_path, request, monkeypatch):
    size = 400_000
    fasta = tmp_path / "a.fa"
    fasta.write_text("".join(f">{c}\n{'A' * size}\n" for c in CHROMS))
    pm.gdb_create(str(tmp_path / "db"), str(fasta), db_format=request.param)
    pm.gdb_init(str(tmp_path / "db"))
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    pm.gtrack_create_dense("t", "", pm.gintervals(list(CHROMS)), [1, 1], 1)
    return "t"


def means():
    return [pm.gsummary("t", pm.gintervals(c, s, s + 100_000))["Mean"] for c in CHROMS for s in (0, 200_000)]


def modify(chrom, start, value, barrier):
    barrier.wait()
    pm.gtrack_modify("t", f"t * 0 + {value}", pm.gintervals(chrom, start, start + 100_000))


def test_modifications_at_once_are_all_kept(track):
    ctx = multiprocessing.get_context("fork")
    for r in range(3):
        values = [4 * r + i + 2 for i in range(4)]
        barrier = ctx.Barrier(4)
        parts = [(c, s) for c in CHROMS for s in (0, 200_000)]
        procs = [ctx.Process(target=modify, args=(*part, v, barrier)) for part, v in zip(parts, values, strict=True)]
        for p in procs:
            p.start()
        for p in procs:
            p.join()
        assert [p.exitcode for p in procs] == [0] * 4
        assert means() == values
    assert pm.gtrack_attr_get("t", "created.by").count("gtrack.modify(") == 12


def held_during(call, track_dir):
    """Runs *call* on a thread while another holder has the lock; whether it waited for it."""
    lock = open(track_dir / _db_trash._TRACK_DATA_LOCK, "ab")  # noqa: SIM115
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    thread = threading.Thread(target=call)
    thread.start()
    thread.join(1)
    waited = thread.is_alive()
    lock.close()
    thread.join(60)
    assert not thread.is_alive()
    return waited


def test_modify_waits_for_the_lock(track):
    track_dir = Path(pm.gtrack_path(track))
    assert held_during(lambda: pm.gtrack_modify("t", "t + 1"), track_dir)
    assert means() == [2] * 4


def test_a_long_wait_says_so_and_goes_on(track, monkeypatch):
    monkeypatch.setattr(_db_trash, "_PUBLISH_WAIT", 0.2)
    with pytest.warns(pm.PymishaWarning if hasattr(pm, "PymishaWarning") else UserWarning,
                      match="another process that changes the track"):
        assert held_during(lambda: pm.gtrack_modify("t", "t + 1"), Path(pm.gtrack_path(track)))
    assert means() == [2] * 4


def test_conversions_wait_for_the_lock(tmp_path):
    root = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    for name, convert in (("dense_track", pm.gtrack_convert_to_indexed),
                          ("rects_track", pm.gtrack_2d_convert_to_indexed)):
        track_dir = Path(pm.gtrack_path(name))
        assert held_during(lambda name=name, convert=convert: convert(name), track_dir)
        assert (track_dir / "track.idx").exists()


def test_the_conversion_of_a_new_track_takes_the_lock(tmp_path, monkeypatch):
    """gdb_convert_to_indexed in another session can meet the track before it is converted."""
    from pymisha import tracks

    root = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_convert_to_indexed(str(root), force=True)
    pm.gdb_init(str(root))
    locked = []
    lock = _db_trash._track_data_lock
    monkeypatch.setattr(tracks, "_track_data_lock", lambda d: (locked.append(Path(d).name), lock(d))[1])
    pm.gtrack_2d_create("new2d", "d", pm.gintervals_2d("chr1", [0, 100], [50, 200], "chr1", 0, 50), [1, 2])
    assert locked == ["new2d.track"]
    assert (Path(pm.gtrack_path("new2d")) / "track.idx").exists()


def test_a_copy_leaves_the_lock_file_out(track):
    pm.gtrack_modify("t", "t + 1")
    assert (Path(pm.gtrack_path("t")) / _db_trash._TRACK_DATA_LOCK).exists()
    pm.gtrack_copy("t", "t2")
    assert not (Path(pm.gtrack_path("t2")) / _db_trash._TRACK_DATA_LOCK).exists()
    np.testing.assert_array_equal(pm.gextract("t2", pm.gintervals_all())["t2"], 2)


def test_modify_of_two_chromosomes_changes_every_bin(track):
    """In an indexed track the read of the second chromosome's header follows the last write of the
    first one at the same position of one stream: without a seek between them, that write and all
    of the second chromosome were lost."""
    pm.gtrack_modify("t", "t + 1")
    np.testing.assert_array_equal(pm.gextract("t", pm.gintervals_all())["t"], 2)
