"""Ctrl-C during gdb_convert_to_indexed ends the conversion.

A call to C++ that Ctrl-C stops raises ``pymisha.error`` ("Command interrupted!"), which the loops
over the tracks and the interval sets of the database used to count as the failure of that one
item: the conversion went on with the next. (The interval sets of the test database are small, so
their loop skips them all and only the tracks are covered here; the two loops guard alike.)
"""

import shutil

import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import db_create
from pymisha import tracks as _tracks


@pytest.fixture
def copied_db(tmp_path):
    db = str(tmp_path / "test")
    shutil.copytree(str(TESTDB_ROOT), db)
    old = pm._shared._GROOT
    pm.gdb_init(db)
    pm.CONFIG["progress"] = False
    yield db
    pm.gdb_init(old)


@pytest.mark.parametrize("interrupt", [pm.error("Command interrupted!"), KeyboardInterrupt()])
def test_an_interrupt_ends_the_conversion_of_the_tracks(copied_db, monkeypatch, interrupt):
    seen = []

    def interrupted(track, remove_old=False):
        seen.append(track)
        raise interrupt

    monkeypatch.setattr(_tracks, "gtrack_convert_to_indexed", interrupted)
    with pytest.raises(type(interrupt)):
        db_create._convert_all_tracks_to_indexed(copied_db)
    assert len(seen) == 1, f"the conversion went on after the interrupt: {seen}"


def test_the_failure_of_one_track_is_still_reported_and_the_rest_convert(copied_db, monkeypatch):
    seen = []

    def one_fails(track, remove_old=False):
        seen.append(track)
        if len(seen) == 1:
            raise pm.error("no space left on device")

    monkeypatch.setattr(_tracks, "gtrack_convert_to_indexed", one_fails)
    convertible, failed = db_create._convert_all_tracks_to_indexed(copied_db)
    assert failed == 1 and len(seen) > 1
