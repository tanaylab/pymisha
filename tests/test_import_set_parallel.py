"""gtrack_import_set over several processes: the tracks and the report of a one-process import."""

import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared
from pymisha import tracks as tracks_mod


@pytest.fixture(autouse=True)
def _four_cores(monkeypatch):
    """The worker counts below assume 4 processes; CI runners may have fewer cores."""
    monkeypatch.setattr(_shared, "_process_cpu_count", lambda: 8)


@pytest.fixture
def db(tmp_path):
    root = tmp_path / "trackdb" / "test"
    root.parent.mkdir(parents=True)
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    try:
        yield root
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def _write_files(directory: Path, n: int, ext: str = "bedGraph") -> None:
    directory.mkdir(exist_ok=True)
    rng = np.random.default_rng(60427)
    for i in range(n):
        starts = np.arange(0, 20000, 100)
        vals = rng.random(len(starts)).round(3)
        lines = [f"chr1\t{s}\t{s + 100}\t{v}\n" for s, v in zip(starts, vals, strict=True)]
        (directory / f"s{i}.{ext}").write_text("".join(lines), encoding="utf-8")


def _staging_leftovers(root: Path) -> list[str]:
    return [p.name for p in (root / "tracks").iterdir() if ".tmp." in p.name]


def _import(files: Path, prefix: str, parallel: bool, pattern: str = "*", binsize: int = 50):
    with pm.gwith_config(multitasking=parallel, max_processes=4):
        return pm.gtrack_import_set("set", str(files / pattern), binsize, track_prefix=prefix)


def test_parallel_import_matches_one_process(db, tmp_path, monkeypatch):
    _write_files(tmp_path / "in", 6)
    serial = _import(tmp_path / "in", "ser_", parallel=False)

    reloads = []
    real_reload = tracks_mod._pm_dbreload
    monkeypatch.setattr(tracks_mod, "_pm_dbreload", lambda *a, **k: (reloads.append(os.getpid()), real_reload(*a, **k)))
    forked = []
    real_run = _shared._run_forked
    monkeypatch.setattr(_shared, "_run_forked", lambda fn, args: (forked.append(len(args)), real_run(fn, args))[1])
    par = _import(tmp_path / "in", "par_", parallel=True)

    assert forked == [4]
    assert reloads == [os.getpid()]  # once, in this process, for all the tracks
    assert sorted(par["files_imported"]) == sorted(serial["files_imported"]) == [f"s{i}.bedGraph" for i in range(6)]
    assert "files_failed" not in par
    for i in range(6):
        a = pm.gextract(f"ser_s{i}", pm.gintervals_all())
        b = pm.gextract(f"par_s{i}", pm.gintervals_all())
        np.testing.assert_array_equal(a[f"ser_s{i}"].to_numpy(), b[f"par_s{i}"].to_numpy())
        assert pm.gtrack_attr_get(f"par_s{i}", "description") == "set"
        assert pm.gtrack_attr_get(f"par_s{i}", "created.by").startswith("gtrack.import(")
    assert _staging_leftovers(db) == []


def test_one_process_when_multitasking_is_off(db, tmp_path, monkeypatch):
    _write_files(tmp_path / "in", 3)
    monkeypatch.setattr(_shared, "_run_forked", lambda *a: pytest.fail("forked"))
    res = _import(tmp_path / "in", "off_", parallel=False)
    assert len(res["files_imported"]) == 3
    with pm.gwith_config(multitasking=True, max_processes=1):
        res = pm.gtrack_import_set("set", str(tmp_path / "in" / "*"), 50, track_prefix="one_")
    assert len(res["files_imported"]) == 3


def test_failed_file_is_named_and_leaves_no_track(db, tmp_path):
    _write_files(tmp_path / "in", 3)
    (tmp_path / "in" / "bad.bedGraph").write_text("chr1\tx\t10\t3\n", encoding="utf-8")
    with pytest.warns(pm.PymishaWarning, match=r"could not import .*bad\.bedGraph as track 'f_bad'"):
        res = _import(tmp_path / "in", "f_", parallel=True)
    assert res["files_failed"] == ["bad.bedGraph"]
    assert sorted(res["files_imported"]) == ["s0.bedGraph", "s1.bedGraph", "s2.bedGraph"]
    assert not pm.gtrack_exists("f_bad")
    assert all(pm.gtrack_exists(f"f_s{i}") for i in range(3))
    assert _staging_leftovers(db) == []


def test_warning_of_a_file_reaches_the_caller(db, tmp_path):
    _write_files(tmp_path / "in", 2)
    (tmp_path / "in" / "s1.bedGraph").write_text("chr1\t0\t100\t1\nchr9\t0\t100\t2\n", encoding="utf-8")
    with warnings.catch_warnings(record=True) as serial_w:
        warnings.simplefilter("always")
        _import(tmp_path / "in", "ws_", parallel=False)
    with warnings.catch_warnings(record=True) as par_w:
        warnings.simplefilter("always")
        _import(tmp_path / "in", "wp_", parallel=True)
    def messages(caught):  # not Python's own warning about fork() in a process with threads
        return sorted(str(w.message) for w in caught if not issubclass(w.category, DeprecationWarning))

    assert any("chr9" in m for m in messages(serial_w))
    assert messages(par_w) == messages(serial_w)


def test_killed_worker_fails_its_files_only(db, tmp_path, monkeypatch):
    _write_files(tmp_path / "in", 4)
    real_import = tracks_mod.gtrack_import
    parent = os.getpid()

    def dying_import(track, *args, **kwargs):
        if track == "k_s2" and os.getpid() != parent:
            # as a worker the kernel kills while it writes: a staged directory is left behind
            staged = db / "tracks" / tracks_mod._gdb_staging_name("k_s2.track")
            staged.mkdir()
            os._exit(1)
        return real_import(track, *args, **kwargs)

    monkeypatch.setattr(tracks_mod, "gtrack_import", dying_import)
    with pytest.warns(pm.PymishaWarning, match=r"could not import .*s2\.bedGraph as track 'k_s2'.*process"):
        res = _import(tmp_path / "in", "k_", parallel=True)
    assert res["files_failed"] == ["s2.bedGraph"]
    assert sorted(res["files_imported"]) == ["s0.bedGraph", "s1.bedGraph", "s3.bedGraph"]
    assert not pm.gtrack_exists("k_s2")
    assert _staging_leftovers(db) == []


def _die_in_worker(monkeypatch, at, after=None):
    """The worker that reaches the import of track *at* is killed there: before it, or with
    *after*, once after(real_import, args, kwargs) has run."""
    real_import = tracks_mod.gtrack_import
    parent = os.getpid()

    def dying_import(track, *args, **kwargs):
        if track == at and os.getpid() != parent:
            if after is not None:
                after(real_import, (track, *args), kwargs)
            os._exit(1)
        return real_import(track, *args, **kwargs)

    monkeypatch.setattr(tracks_mod, "gtrack_import", dying_import)
    # the order glob lists the files in decides which worker gets which
    real_glob = tracks_mod.glob.glob
    monkeypatch.setattr(tracks_mod.glob, "glob", lambda *a, **k: sorted(real_glob(*a, **k)))


@pytest.mark.parametrize("made_by", ["gtrack_create_sparse", "gtrack_import"])
def test_killed_worker_keeps_the_tracks_that_were_there(db, tmp_path, monkeypatch, made_by):
    _write_files(tmp_path / "in", 6)   # two workers: s0, s2, s4 and s1, s3, s5
    if made_by == "gtrack_import":
        pm.gtrack_import("e_s2", "mine", str(tmp_path / "in" / "s5.bedGraph"), 0)
    else:
        pm.gtrack_create_sparse("e_s2", "mine", pm.gintervals("1", [10], [20]), [7.0])
    before = pm.gextract("e_s2", pm.gintervals_all())
    _die_in_worker(monkeypatch, "e_s0")
    with pytest.warns(pm.PymishaWarning, match=r"s2\.bedGraph as track 'e_s2': Track 'e_s2' already exists"), \
            pm.gwith_config(multitasking=True, max_processes=2):
        res = pm.gtrack_import_set("set", str(tmp_path / "in" / "*"), 50, track_prefix="e_")
    assert sorted(res["files_failed"]) == ["s0.bedGraph", "s2.bedGraph", "s4.bedGraph"]
    assert sorted(res["files_imported"]) == ["s1.bedGraph", "s3.bedGraph", "s5.bedGraph"]
    assert pm.gtrack_attr_get("e_s2", "description") == "mine"
    pd.testing.assert_frame_equal(pm.gextract("e_s2", pm.gintervals_all()), before)


def test_killed_worker_keeps_a_track_the_session_does_not_list(db, tmp_path, monkeypatch):
    """A track another process made since the database was loaded."""
    _write_files(tmp_path / "in", 2)
    pm.gtrack_create_sparse("u_s0", "theirs", pm.gintervals("1", [10], [20]), [7.0])
    hidden = db / "hidden"
    (db / "tracks" / "u_s0.track").rename(hidden)
    pm.gdb_reload()
    hidden.rename(db / "tracks" / "u_s0.track")
    assert not pm.gtrack_exists("u_s0")
    _die_in_worker(monkeypatch, "u_s0")
    with pytest.warns(pm.PymishaWarning, match="could not import"):
        res = _import(tmp_path / "in", "u_", parallel=True)
    assert res["files_failed"] == ["s0.bedGraph"]
    assert pm.gtrack_attr_get("u_s0", "description") == "theirs"


def test_killed_worker_keeps_the_track_of_a_dataset(db, tmp_path, monkeypatch):
    """The name of a loaded dataset's track is free in the working database."""
    dataset = tmp_path / "dataset"
    shutil.copytree(TESTDB_ROOT, dataset)
    pm.gdb_init(str(dataset))
    pm.gtrack_create_sparse("t_s0", "of the dataset", pm.gintervals("1", [10], [20]), [7.0])
    pm.gdb_init(str(db))
    pm.gdataset_load(str(dataset), force=True)
    _write_files(tmp_path / "in", 2)
    _die_in_worker(monkeypatch, "t_s0")
    with pytest.warns(pm.PymishaWarning, match="killed or crashed"):
        res = _import(tmp_path / "in", "t_", parallel=True)
    assert res["files_failed"] == ["s0.bedGraph"]
    assert (dataset / "tracks" / "t_s0.track").is_dir()
    assert pm.gtrack_attr_get("t_s0", "description") == "of the dataset"


def test_killed_worker_leaves_no_track_without_attributes(db, tmp_path, monkeypatch):
    """Killed between the rename of the track into place and the writing of its attributes."""
    _write_files(tmp_path / "in", 2)

    def no_attributes(real_import, args, kwargs):
        monkeypatch.setattr(tracks_mod, "_publish_created_track", lambda *a: os._exit(1))
        real_import(*args, **kwargs)

    _die_in_worker(monkeypatch, "n_s0", after=no_attributes)
    with pytest.warns(pm.PymishaWarning, match="killed or crashed"):
        res = _import(tmp_path / "in", "n_", parallel=True)
    assert res["files_failed"] == ["s0.bedGraph"]
    assert not pm.gtrack_exists("n_s0") and not (db / "tracks" / "n_s0.track").exists()


def test_failure_in_one_process_keeps_the_tracks_that_were_there(db, tmp_path):
    _write_files(tmp_path / "in", 2)
    pm.gtrack_create_sparse("o_s0", "mine", pm.gintervals("1", [10], [20]), [7.0])
    with pytest.warns(pm.PymishaWarning, match="already exists"):
        res = _import(tmp_path / "in", "o_", parallel=False)
    assert res["files_failed"] == ["s0.bedGraph"]
    assert pm.gtrack_attr_get("o_s0", "description") == "mine"


def test_files_of_one_track_name_import_as_in_one_process(db, tmp_path):
    _write_files(tmp_path / "in", 2)
    shutil.copy(tmp_path / "in" / "s0.bedGraph", tmp_path / "in" / "s0.wig")  # the track of s0.bedGraph again
    with pytest.warns(pm.PymishaWarning, match="already exists"):
        res = _import(tmp_path / "in", "d_", parallel=True)
    assert len(res["files_imported"]) == 2 and len(res["files_failed"]) == 1
    assert {f.split(".")[0] for f in res["files_imported"]} == {"s0", "s1"}


def test_dead_owner_found_without_proc(monkeypatch):
    """macOS has no /proc: a staging directory of a dead process on this host is still removed at once."""
    from pymisha._db_trash import _staging_owner_alive
    from pymisha.extract import _host_tag

    real_isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda p: False if p == "/proc" else real_isdir(p))
    gone = subprocess.Popen(["true"])
    gone.wait()
    assert _staging_owner_alive(f".t.track.tmp.{_host_tag()}-{gone.pid}.abc") is False
    assert _staging_owner_alive(f".t.track.tmp.{_host_tag()}-{os.getppid()}.abc")
    assert _staging_owner_alive(f".t.track.tmp.{_host_tag()}-{os.getpid()}.abc")
    assert _staging_owner_alive(".t.track.tmp.another_host-1.abc") is None
