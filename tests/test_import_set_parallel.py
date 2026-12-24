"""gtrack_import_set over several processes: the tracks and the report of a one-process import."""

import os
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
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


def test_files_of_one_track_name_import_as_in_one_process(db, tmp_path):
    _write_files(tmp_path / "in", 2)
    shutil.copy(tmp_path / "in" / "s0.bedGraph", tmp_path / "in" / "s0.wig")  # the track of s0.bedGraph again
    with pytest.warns(pm.PymishaWarning, match="already exists"):
        res = _import(tmp_path / "in", "d_", parallel=True)
    assert len(res["files_imported"]) == 2 and len(res["files_failed"]) == 1
    assert {f.split(".")[0] for f in res["files_imported"]} == {"s0", "s1"}


def test_dead_owner_found_without_proc(monkeypatch):
    """macOS has no /proc: a staging directory of a dead process on this host is still removed at once."""
    from pymisha._db_trash import _staging_owner_gone
    from pymisha.extract import _host_tag

    real_isdir = os.path.isdir
    monkeypatch.setattr(os.path, "isdir", lambda p: False if p == "/proc" else real_isdir(p))
    gone = subprocess.Popen(["true"])
    gone.wait()
    assert _staging_owner_gone(f".t.track.tmp.{_host_tag()}-{gone.pid}.abc")
    assert not _staging_owner_gone(f".t.track.tmp.{_host_tag()}-{os.getppid()}.abc")
    assert not _staging_owner_gone(f".t.track.tmp.{_host_tag()}-{os.getpid()}.abc")
