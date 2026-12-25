"""Two conversions of one database, track or interval set to the indexed format at once: one waits
for the other, and none of the data is lost."""

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import _db_trash, db_create
from pymisha import intervals as _intervals

REPO = Path(pm.__file__).resolve().parents[1]
CHROMS = {"chr1": b"ACGT" * 50, "chr2": b"GGCCA" * 30, "chrX": b"TTACA" * 20}


@pytest.fixture
def seq_db(tmp_path):
    """A small per-chromosome database (not the loaded one)."""
    root = tmp_path / "seqdb"
    for d in ("seq", "tracks", "pssms"):
        (root / d).mkdir(parents=True)
    for chrom, seq in CHROMS.items():
        (root / "seq" / f"{chrom}.seq").write_bytes(seq)
    (root / "chrom_sizes.txt").write_text("".join(f"{c}\t{len(s)}\n" for c, s in CHROMS.items()))
    return root


@pytest.fixture
def copied_db(tmp_path):
    """A copy of the test database, loaded."""
    root = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, root, ignore=shutil.ignore_patterns(".db.cache*", ".trash.*", "*.lock"))
    old = pm._shared._GROOT
    pm.gdb_init(str(root))
    yield root
    pm.gdb_init(old)


def _sequence(root):
    assert {"genome.seq", "genome.idx"} <= set(os.listdir(root / "seq"))
    return (root / "seq" / "genome.seq").read_bytes()


# the first process stops before it puts its files in place, until the file "go" is made
_CONVERT = """
import os, sys, time
sys.path.insert(0, sys.argv[1])
import pymisha as pm
from pymisha import db_create
root, paused = sys.argv[2], sys.argv[3] == "paused"
validate = db_create._validate_indexed_genome
def waiting(*args):
    open(root + "/paused", "w").close()
    while not os.path.exists(root + "/go"):
        time.sleep(0.01)
    validate(*args)
if paused:
    db_create._validate_indexed_genome = waiting
pm.gdb_convert_to_indexed(root, remove_old_files=True)
"""


def test_two_conversions_of_a_genome_keep_its_sequence(seq_db):
    def start(how):
        return subprocess.Popen([sys.executable, "-c", _CONVERT, str(REPO), str(seq_db), how], stderr=subprocess.PIPE,
                                text=True)

    first = start("paused")
    while not (seq_db / "paused").exists():
        assert first.poll() is None, first.stderr.read()
        time.sleep(0.01)
    second = start("not paused")
    time.sleep(3)   # the second one is waiting by then (without the lock, it has finished)
    waited = second.poll() is None
    (seq_db / "go").touch()
    errors = [p.communicate()[1] for p in (first, second)]
    assert [p.returncode for p in (first, second)] == [0, 0], errors
    assert waited
    assert _sequence(seq_db) == b"".join(CHROMS.values())
    assert set(os.listdir(seq_db / "seq")) == {"genome.seq", "genome.idx", ".pymisha-publish.lock"}


def test_a_conversion_stops_when_another_one_does_not_end(seq_db, monkeypatch):
    monkeypatch.setattr(_db_trash, "_PUBLISH_WAIT", 0.2)
    before = {f.name: f.read_bytes() for f in (seq_db / "seq").iterdir()}
    with (_db_trash._genome_lock(seq_db / "seq"),
          pytest.raises(BlockingIOError, match="Another process is converting the genome")):
        pm.gdb_convert_to_indexed(str(seq_db), remove_old_files=True)
    assert {f.name: f.read_bytes() for f in (seq_db / "seq").iterdir() if f.name[0] != "."} == before
    pm.gdb_convert_to_indexed(str(seq_db), remove_old_files=True)
    assert _sequence(seq_db) == b"".join(CHROMS.values())


def test_a_failed_conversion_removes_only_its_own_files(seq_db, monkeypatch):
    """A genome.seq put there by a conversion that takes no lock (an earlier version's)."""
    def fails(entries, *args):
        (seq_db / "seq" / "genome.seq").write_bytes(b"of another conversion")
        raise ValueError("failed")

    monkeypatch.setattr(db_create, "_validate_indexed_genome", fails)
    with pytest.raises(ValueError, match="failed"):
        pm.gdb_convert_to_indexed(str(seq_db), remove_old_files=True)
    assert (seq_db / "seq" / "genome.seq").read_bytes() == b"of another conversion"
    assert {f for f in os.listdir(seq_db / "seq") if f[0] != "."} == {"genome.seq", *(f"{c}.seq" for c in CHROMS)}
    assert not [f for f in os.listdir(seq_db / "seq") if ".tmp." in f]


def test_a_linked_database_is_refused_without_a_lock_file(seq_db, tmp_path):
    pm.gdb_create_linked(str(tmp_path / "linked"), str(seq_db))
    with pytest.raises(ValueError, match="convert that database instead"):
        pm.gdb_convert_to_indexed(str(tmp_path / "linked"))
    assert set(os.listdir(seq_db / "seq")) == {f"{c}.seq" for c in CHROMS}


def _big_set(root, name, is_2d):
    """A big interval set kept as one file per chromosome (pair)."""
    if is_2d:
        df = pm.gintervals_2d(["chr1", "chr2"], [0, 10], [5, 20], ["chr1", "chr2"], [0, 10], [5, 20])
        save = _intervals.gintervals_2d_convert_to_indexed
    else:
        df = pm.gintervals(["chr1", "chr2"], [0, 10], [5, 20])
        save = _intervals.gintervals_convert_to_indexed
    from pymisha._r_serialize import write_dataframe, write_dataframe_list

    path = root / "tracks" / f"{name}.interv"
    path.mkdir()
    cols = ["chrom1", "chrom2"] if is_2d else ["chrom"]
    stats = []
    for chroms, rows in df.groupby(cols, observed=True):
        write_dataframe(str(path / "-".join(chroms)), rows.reset_index(drop=True), factors=True)
        stats.append(dict(zip(cols, chroms, strict=True)) | {"size": float(len(rows))})
    write_dataframe_list(str(path / ".meta"), {"stats": pd.DataFrame(stats), "zeroline": df.iloc[:0]})
    pm.gdb_reload()
    return df, save


@pytest.mark.parametrize("is_2d", [False, True])
def test_a_set_converted_by_another_process_meanwhile_is_left_as_it_is(copied_db, monkeypatch, is_2d):
    df, convert = _big_set(copied_db, "big", is_2d)
    refuse = _intervals._refuse_subdir_order

    def converted_meanwhile(*args):   # after this conversion saw that the set is not indexed
        monkeypatch.setattr(_intervals, "_refuse_subdir_order", refuse)
        convert("big", remove_old=True)

    monkeypatch.setattr(_intervals, "_refuse_subdir_order", converted_meanwhile)
    convert("big", remove_old=True)
    loaded = pm.gintervals_load("big")
    assert loaded is not None and len(loaded) == len(df)
    assert loaded[list(df.columns)[1]].tolist() == df[list(df.columns)[1]].tolist()


@pytest.mark.parametrize("is_2d", [False, True])
def test_a_set_that_is_being_converted_is_waited_for(copied_db, monkeypatch, is_2d):
    _, convert = _big_set(copied_db, "big", is_2d)
    path = copied_db / "tracks" / "big.interv"
    monkeypatch.setattr(_db_trash, "_PUBLISH_WAIT", 0.2)
    with _db_trash._attributes_lock(path / ".iattr"):
        before = set(os.listdir(path))
        with pytest.raises(BlockingIOError):
            convert("big", remove_old=True)
        assert set(os.listdir(path)) == before


@pytest.mark.parametrize("is_2d", [False, True])
def test_a_set_without_its_files_is_not_converted_to_an_empty_one(copied_db, is_2d):
    _, convert = _big_set(copied_db, "big", is_2d)
    path = copied_db / "tracks" / "big.interv"
    for f in path.glob("chr*"):
        f.unlink()
    with pytest.raises(ValueError, match="no per-chromosome files"):
        convert("big")
    assert not list(path.glob("intervals*"))


@pytest.mark.parametrize("is_2d", [False, True])
def test_a_conversion_waits_for_an_update_of_the_set(copied_db, monkeypatch, is_2d):
    """gintervals_update replaces a file that the conversion packs and removes."""
    _, convert = _big_set(copied_db, "big", is_2d)
    monkeypatch.setattr(_db_trash, "_PUBLISH_WAIT", 0.2)
    path = copied_db / "tracks" / "big.interv"
    before = {f.name for f in path.iterdir()}
    with (_db_trash._attributes_lock(path.with_suffix(".iattr")),   # as gintervals_update holds it
          pytest.raises(BlockingIOError)):
        convert("big")
    assert {f.name for f in path.iterdir()} == before
    convert("big")
    assert any(f.name.endswith(".idx") for f in path.iterdir())
