"""A track that is on disk but not in the session's track list: the errors that name it say so.

A session lists the names of its tracks when it opens a database (from ``.db.cache`` or a scan)
and at ``gdb_reload()``, as R misha does; a track another session or process creates later, or
one copied into ``tracks/`` by hand, is not listed until then. The errors that name such a track
end with its directory and the advice to call ``gdb_reload()``. Nothing is listed by them: the
session still does not know the track, as before.
"""

import shutil
from pathlib import Path

import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared

HINT = "is on disk but not in the track list this session read: call gdb_reload() to list it."
SCOPE = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [10000]})


@pytest.fixture
def db(tmp_path):
    root = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, root, ignore=shutil.ignore_patterns(".db.cache*", ".trash.*"))
    prev_cfg = dict(pm.CONFIG)
    pm.gdb_init(str(root))
    pm.CONFIG["progress"] = False
    yield root
    pm.CONFIG.clear()
    pm.CONFIG.update(prev_cfg)
    pm.gdb_init(str(TESTDB_ROOT))


def _copy_in(root: Path, name: str, src: str = "dense_track") -> Path:
    """A copy of track src put into the database by hand, after the session listed its tracks."""
    dst = root / "tracks" / (name.replace(".", "/") + ".track")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(root / "tracks" / f"{src}.track", dst)
    return dst


def _message(f) -> str:
    with pytest.raises(Exception) as e:
        f()
    return str(e.value)


def test_the_errors_that_name_a_track_copied_in_say_to_reload(db):
    d = _copy_in(db, "copied")
    _copy_in(db, "copied2d", "rects_track")
    hint = f"{d} {HINT}"
    cases = {
        "a track alone": lambda: pm.gextract("copied", SCOPE),
        "an expression of it": lambda: pm.gscreen("copied > 0.1", SCOPE),
        "beside a listed track (validator)": lambda: pm.gextract("dense_track + copied", SCOPE),
        "evaluated without the validator": lambda: pm.gtrack_create("tmp_new", "", "dense_track + copied",
                                                                     iterator=100),
        "a summary": lambda: pm.gsummary("copied", SCOPE),
        "the iterator": lambda: pm.gextract("dense_track", SCOPE, iterator="copied"),
        "the scope": lambda: pm.gextract("dense_track", "copied"),
        "gtrack_info": lambda: pm.gtrack_info("copied"),
        "gtrack_attr_get": lambda: pm.gtrack_attr_get("copied", "description"),
        "gtrack_var_ls": lambda: pm.gtrack_var_ls("copied"),
        "gtrack_copy": lambda: pm.gtrack_copy("copied", "tmp_copy"),
        "gtrack_modify": lambda: pm.gtrack_modify("copied", "copied", SCOPE),
        "a virtual track source": lambda: pm.gvtrack_create("v_copied", "copied", func="avg"),
        "a virtual track filter": lambda: (pm.gvtrack_create("v_dense", "dense_track", func="avg"),
                                           pm.gvtrack_filter("v_dense", "copied")),
        "gintervals_load": lambda: pm.gintervals_load("copied"),
        "gintervals_neighbors": lambda: pm.gintervals_neighbors(SCOPE, "copied"),
    }
    for what, f in cases.items():
        assert _message(f).endswith(hint), what
    hint2d = f"{db / 'tracks' / 'copied2d.track'} {HINT}"
    scope2d = pm.gintervals_2d("chr1", 0, 1000, "chr1", 0, 1000)
    assert _message(lambda: pm.gextract("copied2d", scope2d)).endswith(hint2d)
    assert _message(lambda: pm.gcis_decay("copied2d", [0, 1000, 10000], SCOPE, SCOPE)).endswith(hint2d)
    # the base message is as before
    assert _message(lambda: pm.gtrack_info("copied")) == f"Track 'copied' does not exist. {hint}"
    assert _message(lambda: pm.gextract("copied", SCOPE)) == (
        f'Cannot implicitly determine iterator policy:\ntrack expression "copied" does not contain any tracks. {hint}')


def test_the_hint_lists_nothing_and_gdb_reload_does(db):
    _copy_in(db, "copied")
    with pytest.raises(pm.error, match="gdb_reload"):
        pm.gtrack_info("copied")
    # as in R: the session lists the track at the next reload, not before
    assert not pm.gtrack_exists("copied")
    assert "copied" not in pm.gtrack_ls()
    pm.gdb_reload()
    assert pm.gtrack_exists("copied")
    pd.testing.assert_frame_equal(pm.gextract("copied", SCOPE).drop(columns="copied"),
                                  pm.gextract("dense_track", SCOPE).drop(columns="dense_track"))


def test_no_hint_for_a_name_that_is_not_on_disk(db):
    """The errors are those of before: a misspelled name gets no hint."""
    assert _message(lambda: pm.gtrack_info("no_such_track")) == "Track 'no_such_track' does not exist"
    assert _message(lambda: pm.gtrack_attr_get("no_such_track", "x")) == "Track 'no_such_track' does not exist"
    assert _message(lambda: pm.gextract("no_such_track", SCOPE)) == (
        'Cannot implicitly determine iterator policy:\ntrack expression "no_such_track" does not contain any tracks. '
        "Track no_such_track does not exist, nor a virtual track of that name.")
    assert _message(lambda: pm.gextract("dense_track", SCOPE, iterator="no_such_track")) == (
        "Invalid iterator: no_such_track is neither a name of a track nor a name of an intervals set")
    assert _message(lambda: pm.gextract("dense_track + no_such_track", SCOPE)) == (
        "Track no_such_track does not exist, nor a virtual track or a variable of that name, in expression "
        "'dense_track + no_such_track'")


def test_a_name_that_would_leave_the_tracks_directory_is_not_looked_for(db):
    # a track directory beside tracks/, which no name of the database reaches
    shutil.copytree(db / "tracks" / "dense_track.track", db / "outside.track")
    for name in ("../outside", "/outside", "a..b"):
        assert "gdb_reload" not in _message(lambda n=name: pm.gtrack_info(n))
    assert _shared._unlisted_hint(["..outside", ".outside", "outside.", "out side", "dense_track"]) == ""


def test_a_listed_track_is_not_named_in_the_hint(db):
    d = _copy_in(db, "copied")
    msg = _message(lambda: pm.gtrack_create("tmp_new", "", "dense_track + copied + no_such", iterator=100))
    assert msg.endswith(f"{d} {HINT}")
    assert "dense_track.track" not in msg


def test_several_tracks_copied_in_are_all_named(db):
    d1, d2 = _copy_in(db, "copied_a"), _copy_in(db, "copied_b")
    msg = _message(lambda: pm.gtrack_create("tmp_new", "", "copied_a + copied_b", iterator=100))
    assert msg.endswith(f"{d1} and {d2} are on disk but not in the track list this session read: "
                        "call gdb_reload() to list them.")


def test_more_than_three_tracks_are_counted(db):
    dirs = [_copy_in(db, f"copied{i}") for i in range(6)]
    expr = " + ".join(f"copied{i}" for i in range(6))
    msg = _message(lambda: pm.gtrack_create("tmp_new", "", expr, iterator=100))
    assert msg.endswith(f"{dirs[0]}, {dirs[1]}, {dirs[2]} and 3 more are on disk but not in the track list this "
                        "session read: call gdb_reload() to list them.")


def test_the_advice_is_kept_whole_in_a_long_message(db):
    name = f"ns{'x' * 220}.copied{'y' * 220}"
    d = _copy_in(db, name)
    for f in (lambda: pm._pymisha.pm_track_info(name), lambda: pm.gextract("dense_track", SCOPE, iterator=name)):
        msg = _message(f)
        assert msg.endswith(f"... {d} {HINT}")
        assert len(msg) <= 1000
    # directories so long that only some fit
    names = [f"ns{'x' * 220}.copied{'z' * 220}{i}" for i in range(3)]
    for n in names:
        _copy_in(db, n)
    assert _shared._unlisted_hint(names).endswith(" and 2 more are on disk but not in the track list this session "
                                                  "read: call gdb_reload() to list them.")


def test_a_dotted_name_in_a_directory_of_tracks(db):
    d = _copy_in(db, "ns.deep.copied")
    assert _message(lambda: pm.gextract("ns.deep.copied * 2", SCOPE)).endswith(f"{d} {HINT}")
    assert _message(lambda: pm.gtrack_info("ns.deep.copied")).endswith(f"{d} {HINT}")


def test_the_user_root_and_a_dataset(db, tmp_path):
    uroot, ds = tmp_path / "uroot", tmp_path / "ds"
    (uroot / "tracks").mkdir(parents=True)
    (ds / "tracks").mkdir(parents=True)
    shutil.copy(db / "chrom_sizes.txt", ds / "chrom_sizes.txt")
    pm.gdb_init(str(db), str(uroot))
    pm.gdataset_load(str(ds))
    for root, name in ((uroot, "in_uroot"), (ds, "in_dataset")):
        d = root / "tracks" / f"{name}.track"
        shutil.copytree(db / "tracks" / "dense_track.track", d)
        assert _message(lambda n=name: pm.gtrack_info(n)).endswith(f"{d} {HINT}")
        assert _message(lambda n=name: pm.gextract(n, SCOPE)).endswith(f"{d} {HINT}")
    # the root a reload would list it from: the user root before the working database
    _copy_in(db, "in_uroot")
    assert _message(lambda: pm.gtrack_info("in_uroot")).endswith(f"{uroot / 'tracks' / 'in_uroot.track'} {HINT}")
    pm.gdb_reload()
    assert pm.gtrack_exists("in_uroot") and pm.gtrack_exists("in_dataset")


def test_a_subdirectory_working_directory(db):
    (db / "tracks" / "sub1").mkdir()
    pm.gdir_cd("sub1")
    d = _copy_in(db, "sub1.copied")
    assert _message(lambda: pm.gtrack_info("copied")).endswith(f"{d} {HINT}")
    pm.gdir_cd("..")


def test_an_expression_evaluated_by_processes(db):
    d = _copy_in(db, "copied")
    pm.CONFIG["multitasking"] = True
    pm.CONFIG["min_scope4process"] = 1000
    pm.CONFIG["max_processes"] = 2
    msg = _message(lambda: pm.gtrack_create("tmp_new", "", "dense_track + copied", iterator=10))
    assert msg.endswith(f"{d} {HINT}")
    assert not pm.gtrack_exists("tmp_new")


def test_a_name_that_is_neither_a_set_nor_a_track_is_an_error_of_its_own(db):
    """gintervals_neighbors and gintervals_annotate gave AttributeError and AssertionError for a
    name that is no intervals set and no track; as R, it does not exist."""
    with pytest.raises(ValueError, match="^Intervals set 'no_such_set' does not exist$"):
        pm.gintervals_neighbors(SCOPE, "no_such_set")
    with pytest.raises(ValueError, match="^Intervals set 'no_such_set' does not exist$"):
        pm.gintervals_annotate(SCOPE, "no_such_set")
    with pytest.raises(ValueError, match="^Intervals set 'no_such_set' does not exist$"):
        pm.gintervals_intersect("no_such_set", SCOPE)
    # a name that is a set or a track works as before
    assert len(pm.gintervals_neighbors(SCOPE, "annotations")) == len(pm.gintervals_neighbors(SCOPE, pm.gintervals_load(
        "annotations")))


def test_interval_sets_copied_in_are_read_from_disk(db):
    """An interval set put into the database by hand is found by every function that loads one
    (pymisha looks for its file), though gintervals_ls lists it only after gdb_reload, as R."""
    shutil.copy(db / "tracks" / "annotations.interv", db / "tracks" / "copied_set.interv")
    pd.testing.assert_frame_equal(pm.gintervals_load("copied_set"), pm.gintervals_load("annotations"))
    assert pm.gintervals_exists("copied_set")
    assert len(pm.gextract("dense_track", "copied_set")) == len(pm.gextract("dense_track", "annotations"))
    assert "copied_set" not in pm.gintervals_ls()
    pm.gdb_reload()
    assert "copied_set" in pm.gintervals_ls()


def test_the_hint_never_replaces_the_error(db, monkeypatch):
    _copy_in(db, "copied")

    def broken(names):
        raise RuntimeError("no hint")

    monkeypatch.setattr(_shared._pymisha, "pm_unlisted_hint", broken)
    assert _message(lambda: pm.gtrack_attr_get("copied", "x")) == "Track 'copied' does not exist"

