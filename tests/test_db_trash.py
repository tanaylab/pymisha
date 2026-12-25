"""Tests for _db_trash helpers - atomic-rename + async unlink."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import shutil
import subprocess
import time
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pandas.testing as pd_testing
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _db_trash, extract, figwig
from pymisha import tracks as _tracks
from pymisha._db_trash import _gdb_staging_name, _gdb_trash, _gdb_trash_sweep_old, _owned_by_current_user
from pymisha.extract import _host_tag


class TestGdbTrash:
    def test_trash_nonexistent_returns_false(self, tmp_path):
        target = tmp_path / "does_not_exist"
        assert _gdb_trash(target) is False

    def test_trash_atomic_rename_succeeds(self, tmp_path):
        target = tmp_path / "doomed"
        target.mkdir()
        (target / "x").write_text("hello")
        t0 = time.monotonic()
        assert _gdb_trash(target, async_unlink=False) is True
        elapsed = time.monotonic() - t0
        assert not target.exists()
        # Rename should be near-instant even for non-trivial dirs.
        assert elapsed < 0.5

    def test_trash_async_detaches(self, tmp_path):
        target = tmp_path / "async_doomed"
        target.mkdir()
        (target / "file.txt").write_text("data")
        assert _gdb_trash(target, async_unlink=True) is True
        assert not target.exists()
        # The background rm may not have finished yet but `target` is gone.
        # Wait briefly for the .trash.* sibling to be cleaned up by the
        # detached rm, with a generous bound.
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            siblings = list(tmp_path.glob(".trash.*"))
            if not siblings:
                break
            time.sleep(0.05)
        assert list(tmp_path.glob(".trash.*")) == []

    def test_trash_cross_fs_fallback(self, tmp_path):
        target = tmp_path / "cross_fs"
        target.mkdir()
        (target / "f").write_text("x")
        with patch("os.rename", side_effect=OSError("EXDEV simulated")):
            assert _gdb_trash(target, async_unlink=False) is True
        assert not target.exists()

    def test_trash_returns_false_when_path_persists(self, tmp_path):
        target = tmp_path / "stubborn"
        target.mkdir()
        # Both rename and rmtree fail to clear it.
        with patch("os.rename", side_effect=OSError), \
             patch("shutil.rmtree"):
            result = _gdb_trash(target, async_unlink=False)
        assert result is False
        # Cleanup so pytest's tmp_path teardown works.
        shutil.rmtree(target, ignore_errors=True)


class TestGdbTrashSweepOld:
    def test_sweep_nonexistent_parent_returns_zero(self):
        assert _gdb_trash_sweep_old("/nonexistent/path") == 0

    def test_sweep_respects_cutoff(self, tmp_path):
        old = tmp_path / ".trash.old.123.abc"
        new = tmp_path / ".trash.new.456.def"
        old.mkdir()
        new.mkdir()
        # Age `old` to 48 hours ago; leave `new` fresh.
        ancient = time.time() - 48 * 3600
        os.utime(old, (ancient, ancient))
        swept = _gdb_trash_sweep_old(tmp_path, max_age_hours=24)
        assert swept == 1
        assert not old.exists()
        assert new.exists()

    def test_sweep_skips_unreadable_entries(self, tmp_path):
        bad = tmp_path / ".trash.unreadable.0.x"
        bad.mkdir()
        with patch("pathlib.Path.stat", side_effect=PermissionError):
            swept = _gdb_trash_sweep_old(tmp_path, max_age_hours=24)
        assert swept == 0
        assert bad.exists()


class TestRmUsesTrash:
    """gtrack_rm and gintervals_rm route through _gdb_trash."""

    def test_gtrack_rm_calls_trash(self, monkeypatch):
        pm.gdb_init_examples()
        # Build a throwaway track so we have something to delete.
        intervals = pm.gintervals("1", 0, 1000)
        values = [1.0]
        pm.gtrack_create_sparse("test_rm_via_trash", "test", intervals, values)
        try:
            calls = []

            from pymisha import _db_trash as _t
            _gdb_trash_real = _t._gdb_trash

            def spy(path, async_unlink=True):
                calls.append((str(path), async_unlink))
                # Delegate to the real helper for actual cleanup.
                return _gdb_trash_real(path, async_unlink=async_unlink)

            monkeypatch.setattr(_t, "_gdb_trash", spy)
            # Also monkey-patch the imported alias inside tracks.py if any.
            from pymisha import tracks as _tracks
            if hasattr(_tracks, "_gdb_trash"):
                monkeypatch.setattr(_tracks, "_gdb_trash", spy)

            pm.gtrack_rm("test_rm_via_trash", force=True)
            assert any("test_rm_via_trash.track" in p for p, _ in calls)
        finally:
            with contextlib.suppress(Exception):
                pm.gtrack_rm("test_rm_via_trash", force=True)

    def test_gtrack_rm_raises_when_trash_returns_false(self, monkeypatch):
        pm.gdb_init_examples()
        intervals = pm.gintervals("1", 0, 1000)
        pm.gtrack_create_sparse("test_rm_fail", "test", intervals, [1.0])
        try:
            from pymisha import tracks as _tracks
            monkeypatch.setattr(_tracks, "_gdb_trash", lambda *a, **k: False)
            with pytest.raises(RuntimeError, match="failed to remove"):
                pm.gtrack_rm("test_rm_fail", force=True)
        finally:
            # _gdb_trash returned False, so gtrack_rm raised before pm_dbreload.
            # Clear the phantom track from the C++ cache after manual cleanup.
            with contextlib.suppress(Exception):
                from pymisha import _db_trash as _t
                from pymisha import _pymisha
                track_dir = pm.gtrack_path("test_rm_fail")
                _t._gdb_trash(track_dir, async_unlink=False)
                _pymisha.pm_dbreload()

    def test_gintervals_rm_calls_trash(self, monkeypatch):
        pm.gdb_init_examples()
        # gintervals_save produces a file (small set), so the directory
        # branch we are wiring through _gdb_trash needs a manually-built
        # "bigset" interval directory to exercise.
        from pymisha import _shared
        groot = _shared._GROOT
        assert groot is not None
        interv_dir = os.path.join(groot, "tracks", "test_iv_rm_via_trash.interv")
        os.makedirs(interv_dir, exist_ok=True)
        # Drop a placeholder file so it looks like a populated bigset.
        with open(os.path.join(interv_dir, "placeholder"), "w") as f:
            f.write("x")
        try:
            calls = []
            from pymisha import _db_trash as _t
            real = _t._gdb_trash

            def spy(p, async_unlink=True):
                calls.append(p)
                return real(p, async_unlink=async_unlink)

            monkeypatch.setattr(_t, "_gdb_trash", spy)
            from pymisha import intervals as _iv
            if hasattr(_iv, "_gdb_trash"):
                monkeypatch.setattr(_iv, "_gdb_trash", spy)
            pm.gintervals_rm("test_iv_rm_via_trash", force=True)
            assert calls
        finally:
            with contextlib.suppress(Exception):
                if os.path.isdir(interv_dir):
                    shutil.rmtree(interv_dir, ignore_errors=True)


def _copy_db(dst: Path) -> Path:
    shutil.copytree(TESTDB_ROOT, dst, symlinks=True,
                    ignore=shutil.ignore_patterns(".db.cache*", ".trash.*", ".*.tmp.*", ".pymisha-publish.lock"))
    return dst


def _dead_pid() -> int:
    """The pid of a process that has exited."""
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def _plant(directory: Path) -> dict[str, bool]:
    """Leftovers of interrupted writes in directory, each with a file in it: three that the
    sweep of gdb_init removes (old trash, an old staging directory, the staging directory of a
    process of this host that is gone) and one it keeps (fresh trash). Their names, each with
    whether the sweep removes it."""
    planted = {
        ".trash.old.track.1.ab": True,
        ".old.track.tmp.123.cd": True,
        f".dead.track.tmp.{_host_tag()}-{_dead_pid()}.ef": True,
        ".trash.new.track.2.gh": False,
    }
    for name in planted:
        (directory / name).mkdir()
        (directory / name / "chr1").write_text("x")
    ancient = time.time() - 48 * 3600
    for name in (".trash.old.track.1.ab", ".old.track.tmp.123.cd"):
        os.utime(directory / name, (ancient, ancient))
    return planted


def _left(directory: Path, planted: dict[str, bool]) -> dict[str, bool]:
    """Whether each planted leftover is still there, with its file."""
    return {name: (directory / name / "chr1").is_file() for name in planted}


def _not_mine(monkeypatch):
    """Every file looks like another user's: the uid lookup gives a uid no file here has."""
    uid = os.geteuid()
    monkeypatch.setattr(os, "geteuid", lambda: uid + 1)


def _open(opener, db: Path):
    if opener == "gdb_init":
        pm.gdb_init(str(db))
    else:
        pm.gsetroot(str(db))


class TestOwnedByCurrentUser:
    def test_a_directory_of_the_users_own(self, tmp_path):
        assert _owned_by_current_user(tmp_path)

    def test_through_a_link(self, tmp_path):
        (tmp_path / "d").mkdir()
        (tmp_path / "link").symlink_to(tmp_path / "d")
        assert _owned_by_current_user(tmp_path / "link")

    def test_another_users(self, tmp_path, monkeypatch):
        _not_mine(monkeypatch)
        assert not _owned_by_current_user(tmp_path)

    def test_a_path_that_cannot_be_read(self, tmp_path):
        assert not _owned_by_current_user(tmp_path / "missing")


@pytest.mark.parametrize("opener", ["gdb_init", "gsetroot"])
class TestGdbInitSweeps:
    def test_tracks_of_the_users_own_are_swept(self, tmp_path, opener):
        db = _copy_db(tmp_path / "db")
        planted = _plant(db / "tracks")
        _open(opener, db)
        assert _left(db / "tracks", planted) == {name: not swept for name, swept in planted.items()}

    def test_tracks_of_another_user_are_left_alone(self, tmp_path, monkeypatch, opener):
        db = _copy_db(tmp_path / "db")
        planted = _plant(db / "tracks")
        _not_mine(monkeypatch)
        _open(opener, db)
        assert all(_left(db / "tracks", planted).values())

    def test_nothing_else_about_opening_changes(self, tmp_path, monkeypatch, opener):
        """A database of the user's own and the same database of another user's open to the same
        names, values and files (but the leftovers the sweep removes from the first)."""
        mine, theirs = _copy_db(tmp_path / "mine"), _copy_db(tmp_path / "theirs")
        planted, planted_theirs = _plant(mine / "tracks"), _plant(theirs / "tracks")
        leftovers = set(planted) | set(planted_theirs)

        def opened(db):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                _open(opener, db)
            intervals = pm.gintervals(["1", "2"], 0, 20000)
            files = {
                str(p.relative_to(db)): p.read_bytes() if p.is_file() and not p.is_symlink() else None
                for p in sorted(db.rglob("*"))
                # (the stamps hold times of the copy's directories)
                if p.name != ".db.cache.stamps" and not leftovers & set(p.relative_to(db).parts)
            }
            return {
                "warnings": [str(w.message).replace(str(db), "<db>") for w in caught],
                "tracks": pm.gtrack_ls(),
                "intervals": pm.gintervals_ls(),
                "all": pm.gintervals_all(),
                "values": pm.gextract(["dense_track", "sparse_track"], intervals, iterator=100),
                "files": files,
            }

        ours = opened(mine)
        with monkeypatch.context() as m:
            _not_mine(m)
            others = opened(theirs)
        assert ".db.cache" in ours["files"]
        for key in ("warnings", "tracks", "intervals", "files"):
            assert ours[key] == others[key], key
        for key in ("all", "values"):
            pd_testing.assert_frame_equal(ours[key], others[key])
        assert _left(mine / "tracks", planted) == {name: not swept for name, swept in planted.items()}
        assert all(_left(theirs / "tracks", planted_theirs).values())


def test_gdir_cd_gdataset_load_and_gdb_reload_remove_no_leftovers_of_another_user(tmp_path, monkeypatch):
    db, dataset = _copy_db(tmp_path / "db"), _copy_db(tmp_path / "dataset")
    pm.gdb_init(str(db))
    where = [db / "tracks", db / "tracks" / "subdir", dataset / "tracks"]
    planted = [_plant(d) for d in where]
    _not_mine(monkeypatch)
    pm.gdataset_load(str(dataset), force=True)
    pm.gdir_cd("subdir")
    pm.gdir_cd("..")
    pm.gdb_reload()
    pm.gdataset_unload(str(dataset))
    for d, names in zip(where, planted, strict=True):
        assert all(_left(d, names).values()), d


def _aged(directory: Path, names) -> None:
    ancient = time.time() - 48 * 3600
    for name in names:
        (directory / name).mkdir()
        os.utime(directory / name, (ancient, ancient))


class TestSweepTmpOrphans:
    def test_only_the_names_r_misha_takes_for_staging_directories(self, tmp_path, monkeypatch):
        """R misha's .gdb.trash_sweep_old: a hidden name ending in .tmp.<token>.<rest>, the token of
        letters, digits, _ and -, the rest without a dot."""
        monkeypatch.setattr(_db_trash, "_staging_owner_alive", lambda name: None)   # as on another host
        swept = [".x.track.tmp.n104-123.abc", ".x.tmp.123.abc", ".a.b.track.tmp.my_host_2-9.f0", ".x.tmp.a-b.c"]
        kept = [".notes.tmp.txt", ".a.tmp.b", ".a.tmp.b.c.d", ".a.tmp.b.", ".a.tmp..c", ".a.tmp.b c.d", ".a.tmp.b+c.d",
                "x.tmp.1.a"]
        _aged(tmp_path, swept + kept)
        assert _gdb_trash_sweep_old(tmp_path, max_age_hours=24) == len(swept)
        assert sorted(os.listdir(tmp_path)) == sorted(kept)

    @pytest.mark.parametrize("host", ["n104", "unknown", "my_host_2"])
    def test_every_name_of_gdb_staging_name_is_swept(self, tmp_path, monkeypatch, host):
        monkeypatch.setattr(_db_trash, "_staging_owner_alive", lambda name: None)   # as on another host
        monkeypatch.setattr(extract, "_host_tag", lambda: host)
        names = [_gdb_staging_name(base) for base in ("t.track", "a_b.track", "X1.track", "dense_track.track")]
        _aged(tmp_path, names)
        assert _gdb_trash_sweep_old(tmp_path, max_age_hours=24) == len(names)
        assert os.listdir(tmp_path) == []

    def test_the_staging_directories_of_the_writers_are_swept(self, tmp_path, monkeypatch):
        """Each writer's staging directory, left behind, is one the sweep removes."""
        db = _copy_db(tmp_path / "db")
        pm.gdb_init(str(db))
        made = []

        def spy(base):
            made.append(_gdb_staging_name(base))
            return made[-1]

        monkeypatch.setattr(_tracks, "_gdb_staging_name", spy)
        monkeypatch.setattr(figwig, "_gdb_staging_name", spy)
        intervals = pm.gintervals("1", 0, 1000)
        pm.gtrack_create_sparse("w_sparse", "", intervals, [1.0])
        pm.gtrack_create_dense("w_dense", "", intervals, [1.0], 100)
        pm.gtrack_create("w_expr", "", "w_dense * 2", iterator=100)
        pm.gtrack_modify("w_dense", "w_dense * 3", intervals)
        pm.gtrack_copy("w_sparse", "w_copy")
        with pm.gtrack_writer("w_writer", 100) as w:
            w.write("1", np.array([0]), np.array([500]), np.array([1.0]))
        arr = tmp_path / "arr.tsv"
        arr.write_text("chrom\tstart\tend\ta\tb\n1\t0\t10\t1\t2\n")
        pm.gtrack_array_import("w_arr", "", str(arr))
        if importlib.util.find_spec("pyarrow") is not None:
            pq = tmp_path / "in.parquet"
            pd.DataFrame({"chrom": ["1"], "start": [0], "end": [100], "v": [1.0]}).to_parquet(pq, index=False)
            pm.gtrack_import_parquet("", str(pq), 10, track_prefix="w_pq_")
        assert len(made) >= 7
        left = tmp_path / "left"
        left.mkdir()
        _aged(left, made)
        assert _gdb_trash_sweep_old(left, max_age_hours=24) == 0   # this process, their owner, runs
        monkeypatch.setattr(_db_trash, "_staging_owner_alive", lambda name: None)   # as on another host
        assert _gdb_trash_sweep_old(left, max_age_hours=24) == len(made)
        assert os.listdir(left) == []

    def test_sweep_old_removes_stale_tmp_dirs(self, tmp_path):
        old_tmp = tmp_path / ".sometrack.tmp.123.deadbeef"
        new_tmp = tmp_path / ".other.tmp.456.cafebabe"
        old_tmp.mkdir()
        new_tmp.mkdir()
        ancient = time.time() - 48 * 3600
        os.utime(old_tmp, (ancient, ancient))
        swept = _gdb_trash_sweep_old(tmp_path, max_age_hours=24)
        assert swept >= 1
        assert not old_tmp.exists()
        assert new_tmp.exists()
