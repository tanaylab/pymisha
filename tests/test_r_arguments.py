"""Arguments of R misha's functions that pymisha lacked: gtrack.ls(pattern =), which pymisha took
for a filter on an attribute named "pattern" (gtrack_ls(pattern="dense") returned None), grep's
ignore.case, perl, fixed and useBytes of gtrack.ls, gintervals.ls, gvtrack.ls and gtrack.var.ls,
gtrack.info(validate =), gintervals.rm(db =), gtrack.array.extract(intervals.set.out =) and
gdir.create(mode =)."""
import os
import re
import shutil
import stat

import _pymisha
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _shared


@pytest.fixture
def db(tmp_path):
    root = tmp_path / "trackdb" / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield root
    pm.gvtrack_clear()
    pm.gdb_init(str(TESTDB_ROOT))


def test_gtrack_ls_pattern_is_a_name_pattern(db):
    assert pm.gtrack_ls(pattern="dense") == pm.gtrack_ls("dense") == ["dense_track", "subdir.dense_track2"]
    assert pm.gtrack_ls("sub", pattern="dense") == ["subdir.dense_track2"]
    assert pm.gtrack_ls(pattern="dense", created_by="immaculate") == ["dense_track"]
    assert pm.gtrack_ls(pattern="nothing") is None


def _lists(db):
    """The list functions, each with names to list that hold a '.' and capitals"""
    pm.gintervals_save(pm.gintervals("chr1", 0, 100), "Set.one")
    pm.gintervals_save(pm.gintervals("chr1", 0, 100), "setXone")
    pm.gvtrack_create("Vt.one", "dense_track")
    pm.gvtrack_create("vtXone", "dense_track")
    pm.gtrack_var_set("dense_track", "Var.one", 1)
    pm.gtrack_var_set("dense_track", "varXone", 1)
    return {
        "gtrack_ls": lambda pattern, **kw: pm.gtrack_ls(pattern, **kw) or [],
        "gintervals_ls": lambda pattern, **kw: pm.gintervals_ls(pattern, **kw),
        "gvtrack_ls": lambda pattern, **kw: pm.gvtrack_ls(pattern, **kw),
        "gtrack_var_ls": lambda pattern, **kw: pm.gtrack_var_ls("dense_track", pattern, **kw),
    }


@pytest.mark.parametrize("fn", ["gtrack_ls", "gintervals_ls", "gvtrack_ls", "gtrack_var_ls"])
def test_list_pattern_flags_as_r_grep(db, fn):
    ls = _lists(db)[fn]
    dotted = {"gtrack_ls": ["subdir.dense_track2"], "gintervals_ls": ["Set.one"], "gvtrack_ls": ["Vt.one"],
              "gtrack_var_ls": ["Var.one", "pv.percentiles"]}[fn]
    assert len(ls(".")) > len(dotted)
    assert ls(".", fixed=True) == dotted
    assert ls("e.o", fixed=True) == [n for n in dotted if "e.o" in n]
    upper = {"gtrack_ls": "DENSE", "gintervals_ls": "SET.ONE", "gvtrack_ls": "VT.ONE", "gtrack_var_ls": "VAR.ONE"}[fn]
    assert ls(upper) == []
    assert ls(upper, ignore_case=True) == ls(upper.lower(), ignore_case=True) != []
    assert ls("[.]", perl=True) == dotted
    assert ls(".", use_bytes=True) == ls(".")
    with pytest.warns(UserWarning, match="ignore_case=True is ignored with fixed=True"):
        assert ls(".", fixed=True, ignore_case=True) == dotted
    with pytest.raises(TypeError, match="fixed must be True or False"):
        ls(".", fixed="yes")


def test_use_bytes_matches_the_utf8_bytes(db):
    pm.gtrack_var_set("dense_track", "café", 1)
    assert pm.gtrack_var_ls("dense_track", "^caf.$") == ["café"]
    assert pm.gtrack_var_ls("dense_track", "^caf.$", use_bytes=True) == []    # é is two bytes
    assert pm.gtrack_var_ls("dense_track", "^caf..$", use_bytes=True) == ["café"]
    assert pm.gtrack_var_ls("dense_track", "fé", fixed=True, use_bytes=True) == ["café"]


def test_invalid_patterns_raise_as_before(db):
    with pytest.raises(ValueError, match="Invalid regex pattern"):
        pm.gtrack_ls("[")
    with pytest.raises(ValueError, match="for attribute 'created.by'"):
        pm.gtrack_ls(created_by="[")
    with pytest.raises(re.error):
        pm.gtrack_var_ls("dense_track", "[")
    with pytest.raises(re.error):
        pm.gintervals_ls("[")


def test_gvtrack_ls_without_a_pattern_lists_all(db):
    assert pm.gvtrack_ls() == []
    pm.gvtrack_create("b_vt", "dense_track")
    pm.gvtrack_create("a_vt", "dense_track")
    assert pm.gvtrack_ls() == pm.gvtrack_ls("") == ["b_vt", "a_vt"]
    assert pm.gvtrack_ls("^a") == ["a_vt"]


def _flip_index_byte(track_dir, pos):
    idx = track_dir / "track.idx"
    data = bytearray(idx.read_bytes())
    data[pos] ^= 1
    idx.write_bytes(bytes(data))
    return bytes(data)


@pytest.mark.parametrize(("track", "convert"), [
    ("dense_track", lambda t: pm.gtrack_convert_to_indexed(t, remove_old=True)),
    ("rects_track", pm.gtrack_2d_convert_to_indexed),
])
def test_gtrack_info_validate_checks_the_index(db, track, convert):
    plain = pm.gtrack_info(track)
    assert pm.gtrack_info(track, validate=True) == plain   # not indexed: nothing to check
    convert(track)
    _pymisha.pm_dbreload()
    info = pm.gtrack_info(track)
    assert info["format"] == "indexed"
    assert pm.gtrack_info(track, validate=True) == info
    # the first entry's offset, past the 1D header (36 bytes) and chrom id, or the 2D header (44)
    # and chrom ids: its checksum no longer matches
    track_dir = db / "tracks" / f"{track}.track"
    corrupt = _flip_index_byte(track_dir, 40 if track == "dense_track" else 52)
    with pytest.raises(pm.error, match="checksum mismatch"):
        pm.gtrack_info(track, validate=True)
    assert (track_dir / "track.idx").read_bytes() == corrupt


def test_gintervals_rm_from_a_connected_database(db, tmp_path):
    ds = tmp_path / "ds"
    (ds / "tracks").mkdir(parents=True)
    shutil.copy(db / "chrom_sizes.txt", ds / "chrom_sizes.txt")
    pm.gintervals_save(pm.gintervals("chr1", 0, 100), "shared")
    pm.gintervals_save(pm.gintervals("chr2", 0, 200), "ds_only")
    for name in ("shared", "ds_only"):
        shutil.copy(db / "tracks" / f"{name}.interv", ds / "tracks" / f"{name}.interv")
    pm.gintervals_rm("ds_only", force=True)
    pm.gdataset_load(str(ds), force=True)
    assert {"shared", "ds_only"} <= set(pm.gintervals_ls())

    # the dataset's copy goes; the working database's stays and is listed
    pm.gintervals_rm("shared", force=True, db=str(ds))
    assert not (ds / "tracks" / "shared.interv").exists()
    assert (db / "tracks" / "shared.interv").exists()
    assert "shared" in pm.gintervals_ls()
    pdt.assert_frame_equal(pm.gintervals_load("shared"), pm.gintervals("chr1", 0, 100))
    assert (ds / ".db.cache.dirty").exists()

    # the dataset's only copy: the set is no longer listed
    pm.gintervals_rm("ds_only", force=True, db=str(ds))
    assert "ds_only" not in pm.gintervals_ls()

    with pytest.raises(ValueError, match="does not exist in database"):
        pm.gintervals_rm("ds_only", db=str(ds))
    pm.gintervals_rm("ds_only", force=True, db=str(ds))   # force: nothing to remove
    with pytest.raises(ValueError, match="is not connected"):
        pm.gintervals_rm("shared", force=True, db=str(tmp_path / "elsewhere"))
    pm.gintervals_rm("shared", force=True, db=str(db))
    assert "shared" not in pm.gintervals_ls()


def test_gintervals_rm_without_db_keeps_the_copy_of_a_dataset_listed(db, tmp_path):
    """As in R: a set removed from the working database stays listed, and loads, from the loaded
    dataset that also holds it (it was unlisted while gintervals_exists still found it)."""
    ds = tmp_path / "ds"
    (ds / "tracks").mkdir(parents=True)
    shutil.copy(db / "chrom_sizes.txt", ds / "chrom_sizes.txt")
    pm.gintervals_save(pm.gintervals("chr2", 0, 200), "shared")
    shutil.copy(db / "tracks" / "shared.interv", ds / "tracks" / "shared.interv")
    pm.gintervals_rm("shared", force=True)
    pm.gintervals_save(pm.gintervals("chr1", 0, 100), "shared")
    pm.gdataset_load(str(ds), force=True)

    pm.gintervals_rm("shared")
    assert not (db / "tracks" / "shared.interv").exists()
    assert "shared" in pm.gintervals_ls() and pm.gintervals_exists("shared")
    pdt.assert_frame_equal(pm.gintervals_load("shared"), pm.gintervals("chr2", 0, 200))

    # the last copy: the set is no longer listed
    pm.gintervals_rm("shared", db=str(ds))
    assert "shared" not in pm.gintervals_ls() and not pm.gintervals_exists("shared")


def test_gtrack_array_extract_checks_the_set_name_first(db, monkeypatch):
    """As R's .gintervals.check_new_set: an existing or invalid name is refused before anything is
    extracted."""
    from pymisha import _array_track

    def no_extraction(*args, **kwargs):
        raise AssertionError("extracted before the name of the set was checked")

    scope = pm.gintervals("chr1", 0, 3000)
    pm.gintervals_save(scope, "arr_taken")
    monkeypatch.setattr(_array_track, "extract_array", no_extraction)
    with pytest.raises(ValueError, match="Intervals set 'arr_taken' already exists"):
        pm.gtrack_array_extract("array_track", None, scope, intervals_set_out="arr_taken")
    with pytest.raises(ValueError, match="Invalid interval set name 'bad name'"):
        pm.gtrack_array_extract("array_track", None, scope, intervals_set_out="bad name")
    assert not pm.gintervals_exists("bad name")


def test_gtrack_array_extract_intervals_set_out(db):
    scope = pm.gintervals("chr1", 0, 3000)
    for slc in (["col1", "col3"], None):
        expected = pm.gtrack_array_extract("array_track", slc, scope)
        assert pm.gtrack_array_extract("array_track", slc, scope, intervals_set_out="arr_out") is None
        got = pm.gintervals_load("arr_out")
        pdt.assert_frame_equal(got, expected.drop(columns="intervalID"), check_dtype=False)
        pm.gintervals_rm("arr_out", force=True)
    # as R misha: chrom, start, end and the slice's columns
    assert list(got.columns) == ["chrom", "start", "end"] + [f"col{i}" for i in range(10)]

    # no interval with values: an empty set, as gextract's (R misha 5.20 fails here)
    assert pm.gtrack_array_extract("array_track", ["col1"], pm.gintervals("chr1", 310, 400),
                                   intervals_set_out="arr_empty") is None
    empty = pm.gintervals_load("arr_empty")
    assert len(empty) == 0 and list(empty.columns) == ["chrom", "start", "end", "col1"]

    with pytest.raises(ValueError, match="Cannot use both file and intervals_set_out"):
        pm.gtrack_array_extract("array_track", None, scope, file=str(db / "x.tsv"), intervals_set_out="arr_x")


def test_gdir_create_mode(db):
    def mode_of(name):
        return stat.S_IMODE(os.stat(db / "tracks" / name).st_mode) & 0o777

    with pm.gwith_config(permissions_umask=0o007):
        pm.gdir_create("d_default")
        pm.gdir_create("d_int", mode=0o700)
        pm.gdir_create("d_str", mode="0750")
        pm.gdir_create("d_str3", mode="751")      # the umask clears the other bits
        pm.gdir_create("d_np", mode=np.int64(0o710))
    assert [mode_of(d) for d in ("d_default", "d_int", "d_str", "d_str3", "d_np")] == [0o770, 0o700, 0o750, 0o750,
                                                                                        0o710]
    for bad in ("rwx", "0o9", 0o10000, -1, 7.5):
        with pytest.raises(ValueError, match="mode"):
            pm.gdir_create("d_bad", mode=bad)
    assert not (db / "tracks" / "d_bad").exists()


def test_existing_calls_keep_their_results(db):
    assert pm.gtrack_ls() == ["array_track", "dense_track", "rects_track", "sparse_track", "subdir.dense_track2"]
    assert pm.gtrack_ls("DENSE", ignore_case=True) == ["dense_track", "subdir.dense_track2"]
    assert pm.gtrack_ls(created_by="immaculate") == ["dense_track"]
    assert pm.gintervals_ls("annot") == ["annotations"]
    assert pm.gtrack_var_ls("dense_track") == pm.gtrack_var_ls("dense_track", "")
    df = pm.gtrack_array_extract("array_track", None, pm.gintervals("chr1", 0, 3000))
    assert isinstance(df, pd.DataFrame) and "intervalID" in df.columns


@pytest.mark.parametrize("fn", ["gtrack_ls", "gintervals_ls", "gvtrack_ls", "gtrack_var_ls"])
def test_list_patterns_read_posix_classes(db, fn, recwarn):
    # as both of R's dialects; they matched other names or none, with a FutureWarning
    ls = _lists(db)[fn]
    assert ls("[[:upper:]]") == ls("[A-Z]")
    assert ls("[^[:lower:]_]") == ls("[^a-z_]") != []
    assert ls("^[[:alpha:]_.]+$", use_bytes=True) == ls("^[A-Za-z_.]+$") != []
    assert ls("[[:punct:]]one", ignore_case=True) == ls("[.]one", ignore_case=True)
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]
    with pytest.raises((ValueError, re.error), match="unknown POSIX class"):
        ls("[[:digits:]]")


def test_posix_class_only_inside_a_bracket_expression():
    match = _shared._name_matcher
    assert pm.gtrack_ls("[[:digit:]]") == ["subdir.dense_track2"]
    for pattern, name, want in (("[:digit:]", "xdx", True), ("[:digit:]", "123", False),  # one set of characters
                                (r"\[[[:digit:]]\]", "[1]", True), (r"[]\][:digit:]x]", "5", True),
                                ("[^][:space:]]", "] ", False), ("[[:word:]]", "_", True)):
        assert match(pattern)(name) is want, (pattern, name)
    for cls, chars in {"alnum": "aZ0", "alpha": "aZ", "digit": "09", "lower": "az", "upper": "AZ", "space": " \t\n\v",
                       "blank": " \t", "xdigit": "0fF", "punct": "!/:@[`{~-]^\\_", "cntrl": "\x00\x1f\x7f",
                       "graph": "!~a", "print": " ~a"}.items():
        assert all(match(f"^[[:{cls}:]]$")(c) for c in chars), cls
    for cls, chars in {"alnum": "_ é", "alpha": "0_", "digit": "a", "lower": "A", "upper": "a", "space": "a",
                       "blank": "\n", "xdigit": "g", "punct": "a0 ", "cntrl": " a", "graph": " ",
                       "print": "\x7f"}.items():
        assert not any(match(f"^[[:{cls}:]]$")(c) for c in chars), cls


@pytest.mark.parametrize("mode,want", [("0700", 0o700), (0o750, 0o750), ("0777", 0o770)])
def test_track_create_dirs_mode(db, mode, want):
    # the mode was ignored: 0770 whatever it was
    os.chmod(db / "tracks" / "subdir", 0o755)
    pm.gtrack_create_dirs("subdir.made.deeper.track", mode=mode)
    for sub in ("subdir/made", "subdir/made/deeper"):
        assert stat.S_IMODE((db / "tracks" / sub).stat().st_mode) == want
    assert stat.S_IMODE((db / "tracks" / "subdir").stat().st_mode) == 0o755
    with pytest.raises(ValueError, match="octal digits"):
        pm.gtrack_create_dirs("other.track", mode="rwx")
    assert not (db / "tracks" / "other").exists()
