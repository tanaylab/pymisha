"""A call that creates a track removes only what it wrote: when another session takes the name
during the call, or replaces the track before the call fails, that session's track stays."""

import errno
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared, lookup, tracks

NAME = "raced"


@pytest.fixture(autouse=True)
def db(tmp_path):
    root = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    return root


@pytest.fixture
def final(db):
    return db / "tracks" / f"{NAME}.track"


def other_session(final):
    """What another session does: a finished track takes the name (replacing one that is there)."""
    staged = final.with_name(".other")
    shutil.copytree(_shared._pymisha.pm_track_path("dense_track"), staged)
    (staged / "of_the_other_session").touch()
    if final.exists():
        shutil.rmtree(final)
    os.rename(staged, final)


def assert_other_session_track(final):
    assert (final / "of_the_other_session").exists()
    pm.gdb_reload()
    pd.testing.assert_series_equal(pm.gextract(NAME, pm.gintervals("chr1", 0, 5000))[NAME],
                                   pm.gextract("dense_track", pm.gintervals("chr1", 0, 5000))["dense_track"],
                                   check_names=False)


def after(monkeypatch, module, name, action):
    """module.name also runs *action* once it is done."""
    real = getattr(module, name)

    def call(*args, **kwargs):
        res = real(*args, **kwargs)
        action()
        return res

    monkeypatch.setattr(module, name, call)


def make_lookup(iterator):
    pm.gtrack_lookup(NAME, "d", np.arange(2.0), "dense_track", [0, 0.1, 1], iterator=iterator)


CREATORS = [
    pytest.param(make_lookup, 50, (lookup._pymisha, "pm_track_lookup"), id="lookup-scanned"),
    pytest.param(make_lookup, "sparse_track", (lookup._pymisha, "pm_track_create_sparse"), id="lookup-table"),
]


@pytest.mark.parametrize("make, arg, step", CREATORS)
def test_track_that_another_session_creates_during_the_call_stays(final, monkeypatch, make, arg, step):
    after(monkeypatch, *step, lambda: other_session(final))
    with pytest.raises((OSError, ValueError)):
        make(arg)
    assert_other_session_track(final)


@pytest.mark.parametrize("make, arg, step", CREATORS)
@pytest.mark.parametrize("replaced", [False, True])
def test_track_that_fails_after_it_is_in_place(final, monkeypatch, make, arg, step, replaced):
    def fail(*args, **kwargs):
        assert final.exists()
        if replaced:
            other_session(final)
        raise RuntimeError("after the rename")

    monkeypatch.setattr(tracks, "_set_created_attrs", fail)
    monkeypatch.setattr(tracks, "_write_created_attrs_at_path", fail)
    with pytest.warns(UserWarning, match="post-create"), pytest.raises(RuntimeError, match="after the rename"):
        make(arg)
    if replaced:
        assert_other_session_track(final)
    else:
        assert not final.exists()
        assert not pm.gtrack_exists(NAME)


def test_parquet_import_that_fails_keeps_a_track_that_replaced_its_own(final, monkeypatch, tmp_path):
    pq = tmp_path / "in.parquet"
    pm.gextract("dense_track", pm.gintervals("chr1", 0, 5000), colnames=[NAME], file=str(pq))

    def fail(*args, **kwargs):
        other_session(final)
        raise RuntimeError("after the rename")

    monkeypatch.setattr(tracks, "_write_created_attrs_at_path", fail)
    with pytest.raises(RuntimeError, match="after the rename"):
        pm.gtrack_import_parquet("d", str(pq), 50)
    assert_other_session_track(final)


def test_copy_does_not_replace_a_track_created_during_it(final, monkeypatch):
    after(monkeypatch, tracks, "_gtrack_copy_pipeline", lambda: other_session(final))
    with pytest.raises(ValueError, match="already exists"):
        pm.gtrack_copy("sparse_track", NAME)
    assert_other_session_track(final)


@pytest.mark.parametrize("overwrite", [False, True])
def test_copy_that_fails_keeps_a_track_that_replaced_its_own(final, monkeypatch, overwrite):
    if overwrite:
        pm.gtrack_copy("sparse_track", NAME)
    real = tracks._pm_dbreload

    def fail(*args, **kwargs):
        monkeypatch.setattr(tracks, "_pm_dbreload", real)
        other_session(final)
        raise RuntimeError("after the rename")

    monkeypatch.setattr(tracks, "_pm_dbreload", fail)
    if overwrite:
        with pytest.warns(UserWarning, match="another session"), pytest.raises(RuntimeError, match="after the rename"):
            pm.gtrack_copy("sparse_track", NAME, overwrite=True)
    else:
        with pytest.raises(RuntimeError, match="after the rename"):
            pm.gtrack_copy("sparse_track", NAME)
    assert_other_session_track(final)
    assert [p for p in Path(final.parent).glob(".*") if p.name != ".db.cache.dirty" and p.is_dir()] == []


def test_mv_to_a_track_created_during_it(final, monkeypatch):
    real = Path.rename

    def rename(self, target):
        monkeypatch.setattr(Path, "rename", real)
        other_session(final)
        return real(self, target)

    before = pm.gextract("sparse_track", pm.gintervals_all())
    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(ValueError, match="already exists"):
        pm.gtrack_mv("sparse_track", NAME)
    assert_other_session_track(final)
    pd.testing.assert_frame_equal(pm.gextract("sparse_track", pm.gintervals_all()), before)


@pytest.mark.parametrize("full", [False, True])
def test_mv_to_another_file_system(final, monkeypatch, full):
    def rename(self, target):
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    def copy2(*args, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    before = pm.gextract("sparse_track", pm.gintervals_all(), colnames=["v"])
    src = Path(_shared._pymisha.pm_track_path("sparse_track"))
    with monkeypatch.context() as m:
        m.setattr(Path, "rename", rename)
        if full:
            m.setattr(shutil, "copy2", copy2)
            with pytest.raises(OSError, match="No space left"):
                pm.gtrack_mv("sparse_track", NAME)
        else:
            pm.gtrack_mv("sparse_track", NAME)
    assert (src.exists(), final.exists()) == (full, not full)
    assert list(final.parent.glob(f".{NAME}*")) == []
    pd.testing.assert_frame_equal(
        pm.gextract("sparse_track" if full else NAME, pm.gintervals_all(), colnames=["v"]), before)
