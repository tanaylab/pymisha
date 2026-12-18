"""The directory listings and the mapped files of dense tracks are kept between calls, and a
track that was created again, changed or removed since is read as it is now."""

import os
import sys
import time

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm

SEED = 60427
SIZES = {"chr1": 5000, "chr2": 3000}
BIN = 50


def _make_db(root, rng):
    root.mkdir(parents=True)
    fastas = []
    for chrom, size in SIZES.items():
        fa = root / f"{chrom}.fa"
        fa.write_text(f">{chrom}\n{''.join(rng.choice(list('ACGT'), size))}\n")
        fastas.append(str(fa))
    pm.gdb_create(str(root / "db"), fastas, db_format="per-chromosome")
    return root / "db"


@pytest.fixture
def db(tmp_path, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    root = _make_db(tmp_path / "a", np.random.default_rng(SEED))
    pm.gdb_init(str(root))
    yield root
    pm.gvtrack_clear()
    pm.gdb_init(str(TESTDB_ROOT))


def _create(track, value):
    iv = pd.DataFrame({"chrom": list(SIZES), "start": 0, "end": list(SIZES.values())})
    pm.gtrack_create_dense(track, "", iv, np.full(len(iv), float(value)), BIN)


def _read(expr="d"):
    res = pm.gextract(expr, pm.gintervals_all(), iterator=BIN, colnames="v")
    return res["v"].to_numpy()


def _write_file(path, chrom, value):
    """A dense track file of the chromosome's bins, all of them value."""
    num_bins = -(-SIZES[chrom] // BIN)
    path.write_bytes(np.uint32(BIN).tobytes() + np.full(num_bins, value, dtype=np.float32).tobytes())


def _times_mapped(path):
    real = os.path.realpath(path)
    with open("/proc/self/maps") as maps:
        return sum(line.rstrip("\n").endswith(real) for line in maps)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/maps")
def test_a_dense_track_file_stays_mapped_between_calls_until_the_tracks_change(db):
    _create("d", 1)
    chr1 = db / "tracks" / "d.track" / "chr1"
    time.sleep(2.1)     # files just written are read anew at every call
    assert (_read() == 1).all()
    assert _times_mapped(chr1) == 1
    pm.gvtrack_create("s", "d", "sum", sshift=-BIN, eshift=BIN)
    assert np.nanmax(_read("s")) == 3
    assert _times_mapped(chr1) == 1
    pm.gdb_reload()
    assert _times_mapped(chr1) == 0
    assert (_read() == 1).all()
    assert _times_mapped(chr1) == 1
    _create("other", 5)
    assert _times_mapped(chr1) == 0
    assert (_read() == 1).all()
    pm.gtrack_rm("other", force=True)
    assert _times_mapped(chr1) == 0
    assert (_read() == 1).all()
    pm.gdb_init(str(db))
    assert _times_mapped(chr1) == 0


def test_a_track_created_again_or_removed_is_not_read_from_what_was_kept(db):
    _create("d", 1)
    pm.gvtrack_create("s", "d", "sum", sshift=-BIN, eshift=BIN)
    assert (_read() == 1).all()
    assert np.nanmax(_read("s")) == 3
    pm.gtrack_rm("d", force=True)
    with pytest.raises(Exception, match="d"):
        _read()
    _create("d", 2)
    assert (_read() == 2).all()
    assert np.nanmax(_read("s")) == 6
    pm.gtrack_modify("d", "d * 4", pm.gintervals_all())
    assert (_read() == 8).all()
    assert np.nanmax(_read("s")) == 24


def test_track_files_changed_outside_the_session_are_read_as_they_are(db):
    _create("d", 1)
    tdir = db / "tracks" / "d.track"
    assert (_read() == 1).all()
    # another file put at the path
    _write_file(tdir / "new", "chr1", 7)
    os.replace(tdir / "new", tdir / "chr1")
    res = pm.gextract("d", pm.gintervals_all(), iterator=BIN)
    assert (res.loc[res["chrom"] == "chr1", "d"] == 7).all()
    assert (res.loc[res["chrom"] == "chr2", "d"] == 1).all()
    # the file written in place
    with open(tdir / "chr2", "r+b") as f:
        f.seek(4)
        f.write(np.full(3, 9, dtype=np.float32).tobytes())
    res = pm.gextract("d", pm.gintervals("chr2"), iterator=BIN)
    assert res["d"].tolist()[:4] == [9, 9, 9, 1]
    # a chromosome's file removed, and put back
    pm.gvtrack_create("v", "d", "avg")
    os.rename(tdir / "chr2", tdir / "aside")
    res = pm.gextract("v", pm.gintervals_all(), iterator=BIN)
    assert res.loc[res["chrom"] == "chr2", "v"].isna().all()
    assert (res.loc[res["chrom"] == "chr1", "v"] == 7).all()
    with pytest.raises(Exception, match="No such file"):
        _read()
    os.rename(tdir / "aside", tdir / "chr2")
    res = pm.gextract("d", pm.gintervals("chr2"), iterator=BIN)
    assert res["d"].tolist()[:4] == [9, 9, 9, 1]
    # the same once the files are old enough for what is kept about them to be used
    time.sleep(2.1)
    assert (_read()[:10] == 7).all()
    assert (_read()[:10] == 7).all()
    _write_file(tdir / "new", "chr1", 5)
    os.replace(tdir / "new", tdir / "chr1")
    assert (_read()[:10] == 5).all()
    os.remove(tdir / "chr2")
    res = pm.gextract("v", pm.gintervals_all(), iterator=BIN)
    assert res.loc[res["chrom"] == "chr2", "v"].isna().all()
    assert (res.loc[res["chrom"] == "chr1", "v"] == 5).all()
    with pytest.raises(Exception, match="No such file"):
        _read()


def test_another_database_with_a_track_of_the_same_name(db, tmp_path):
    _create("d", 1)
    assert (_read() == 1).all()
    other = _make_db(tmp_path / "b", np.random.default_rng(SEED + 1))
    pm.gdb_init(str(other))
    _create("d", 3)
    assert (_read() == 3).all()
    pm.gdb_init(str(db))
    assert (_read() == 1).all()


def test_kept_files_are_read_in_forked_processes(db, monkeypatch):
    _create("d", 1)
    _create("e", 2)
    one = pm.gextract(["d", "e", "d + e"], pm.gintervals_all(), iterator=BIN)
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 4)
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 100)
    for _ in range(2):
        pd.testing.assert_frame_equal(pm.gextract(["d", "e", "d + e"], pm.gintervals_all(), iterator=BIN), one)
