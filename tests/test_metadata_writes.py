"""Writes of the files that describe tracks and interval sets (attributes, track variables,
read-only attributes, small interval sets): a new file renamed over the old one."""

import errno
import io
import os
import pathlib
import shutil
import stat
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest
from _chromdb_helpers import copy_r_bigset, unsorted_db

import pymisha as pm
from pymisha import _db_trash, db_attrs

SRC = Path(__file__).parent / "testdb" / "trackdb" / "test"


@pytest.fixture
def db(tmp_path):
    """A copy of the test database."""
    root = tmp_path / "db"
    shutil.copytree(SRC, root, symlinks=True,
                    ignore=shutil.ignore_patterns(".db.cache*", ".trash.*", ".pymisha-publish.lock"))
    pm.gdb_init(str(root))
    return root


def _track_dir(root, track="sparse_track"):
    return root / "tracks" / f"{track}.track"


def _write_all(root):
    """Write each kind of file, over an old one; returns their paths."""
    pm.gintervals_save(pm.gintervals(["chr1", "chr2"], 0, 10), "small")
    for value in ("a", "b"):
        pm.gtrack_attr_set("sparse_track", "note", value)
        pm.gtrack_var_set("sparse_track", "v", value)
        pm.gintervals_attr_set("small", "note", value)
        pm.gintervals_update("small", pm.gintervals("chr1", 5, 20), chrom="chr1")
        pm.gdb_set_readonly_attrs(["ro", value])
    track = _track_dir(root)
    return [track / ".attributes", track / "vars" / "v", root / "tracks" / "small.iattr",
            root / "tracks" / "small.interv", root / ".ro_attributes"]


def test_formats_on_disk(db):
    attrs, _, iattr, _, _ = _write_all(db)
    pm.gtrack_attr_import(pm.gtrack_attr_export("sparse_track").iloc[:, :0].assign(z="1", a="2"), remove_others=True)
    data = attrs.read_bytes()
    assert data.endswith(b"z\x001\x00")
    assert b"a\x002\x00" in data
    assert iattr.read_bytes() == b"note\x00b\x00"
    assert pm.gintervals_load("small")[["start", "end"]].to_numpy().tolist() == [[5, 20], [0, 10]]
    assert pm.gdb_get_readonly_attrs() == ["ro", "b"]


def test_a_replaced_file_keeps_its_permissions(db):
    paths = _write_all(db)
    for path in paths:
        path.chmod(0o604)
    _write_all_again = [
        lambda: pm.gtrack_attr_set("sparse_track", "note", "c"),
        lambda: pm.gtrack_var_set("sparse_track", "v", "c"),
        lambda: pm.gintervals_attr_set("small", "note", "c"),
        lambda: pm.gintervals_update("small", pm.gintervals("chr1", 7, 20), chrom="chr1"),
        lambda: pm.gdb_set_readonly_attrs(["ro", "c"]),
    ]
    for path, write in zip(paths, _write_all_again, strict=True):
        old = path.read_bytes()
        write()
        assert path.read_bytes() != old
        assert stat.S_IMODE(path.stat().st_mode) == 0o604, path


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes any file")
def test_a_file_that_is_not_writable_is_not_replaced(db):
    pm.gtrack_attr_set("sparse_track", "note", "old")
    path = _track_dir(db) / ".attributes"
    path.chmod(0o440)
    with pytest.raises(PermissionError, match=r"\.attributes"):
        pm.gtrack_attr_set("sparse_track", "note", "new")
    assert pm.gtrack_attr_get("sparse_track", "note") == "old"


def test_a_linked_file_is_written_where_the_link_leads(db, tmp_path):
    pm.gtrack_attr_set("sparse_track", "note", "old")
    path = _track_dir(db) / ".attributes"
    real = tmp_path / "elsewhere"
    shutil.move(path, real)
    path.symlink_to(real)
    pm.gtrack_attr_set("sparse_track", "note", "new")
    assert path.is_symlink()
    assert b"note\x00new\x00" in real.read_bytes()


def _names():
    return (sorted(pm.gtrack_ls()), sorted(pm.gintervals_ls()), pm.gtrack_var_ls("sparse_track"),
            pm.gdb_get_readonly_attrs(), pm.gtrack_attr_export().to_dict())


def _r_names(root):
    rscript = db_attrs._find_trusted_rscript() or shutil.which("Rscript")
    if rscript is None:
        return None
    code = ('suppressMessages(library(misha)); a <- commandArgs(TRUE); gsetroot(a[1]); gdb.reload(rescan = TRUE); '
            'cat(sort(gtrack.ls()), "|", sort(gintervals.ls()), "|", gtrack.var.ls("sparse_track"), "|", '
            'gdb.get_readonly_attrs(), "|", gtrack.attr.get("sparse_track", "note"), '
            'gintervals.attr.get("small", "note"), nrow(gintervals.load("small")), "\\n")')
    res = subprocess.run([rscript, "-e", code, str(root)], capture_output=True, text=True)
    return res.stdout if res.returncode == 0 else None


def test_the_temporary_file_of_a_killed_process_is_in_no_listing(db):
    paths = _write_all(db)
    before, r_before = _names(), _r_names(db)
    leftovers = [p.with_name(_db_trash._gdb_staging_name(p.name)) for p in paths]
    for p, left in zip(paths, leftovers, strict=True):
        left.write_bytes(p.read_bytes()[:5])
    pm.gdb_reload()
    assert _names() == before
    if r_before is not None:
        assert "| ro b | b b 2" in r_before   # R reads what was written
        assert _r_names(db) == r_before
    pm.gtrack_copy("sparse_track", "copied")
    assert pm.gtrack_var_ls("copied") == ["v"]


def test_the_sweep_removes_a_temporary_file(db):
    tracks = db / "tracks"
    left = tracks / _db_trash._gdb_staging_name("small.interv").replace(f"-{os.getpid()}.", "-999999999.")
    left.write_bytes(b"x")
    mine = tracks / _db_trash._gdb_staging_name("small.interv")
    mine.write_bytes(b"x")
    assert _db_trash._gdb_trash_sweep_old(tracks) == 1
    assert not left.exists()
    assert mine.exists()


def test_a_failed_update_of_a_directory_backed_set_keeps_it(tmp_path, monkeypatch):
    root = unsorted_db(tmp_path / "db")
    big = copy_r_bigset("big1d", root)
    pm.gdb_init(root)
    assert big.is_dir()
    pm.gintervals_attr_set("big1d", "note", "kept")
    before, listing = pm.gintervals_load("big1d"), {p.name for p in big.parent.iterdir()}
    real = os.replace

    def fail(src, dst):
        if str(dst) == str(big):
            raise OSError(5, "Input/output error")
        real(src, dst)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="Input/output"):
        pm.gintervals_update("big1d", None, chrom="chr1")
    monkeypatch.undo()
    assert {p.name for p in big.parent.iterdir()} == listing | {".pymisha-publish.lock", ".iattr.lock"}
    assert pm.gintervals_load("big1d").equals(before)
    pm.gintervals_update("big1d", pm.gintervals("chr1", 0, 10), chrom="chr1")
    assert big.is_file()
    assert len(pm.gintervals_load("big1d")) == (before["chrom"] != "chr1").sum() + 1
    assert pm.gintervals_attr_get("big1d", "note") == "kept"


@pytest.mark.parametrize("data, attrs", [
    (b"a\x001\x00b\x002\x00", {"a": "1", "b": "2"}),
    (b"", {}),
    (b"a\x001\x00b", {"a": "1"}),        # cut off within a name: read by R misha too
    (b"a\x001\x00b\x00", None),         # before a value
    (b"a\x001\x00b\x00in the val", None),
    (b"a\x001\x00b\x00\x00", None),      # an empty value
    (b"\x001\x00", None),               # an empty name
    (b"a\x001\x00a\x002\x00", None),     # a name twice
])
def test_a_damaged_attributes_file_is_an_error(db, data, attrs):
    """What R misha reads and refuses (GenomeTrack::load_attrs)."""
    path = _track_dir(db) / ".attributes"
    path.write_bytes(data)
    if attrs is not None:
        assert pm.gtrack_attr_export("sparse_track").loc["sparse_track"].to_dict() == attrs
        return
    for call in (lambda: pm.gtrack_attr_export("sparse_track"),
                 lambda: pm.gtrack_attr_get("sparse_track", "a"),
                 lambda: pm.gtrack_attr_set("sparse_track", "c", "3"),
                 lambda: pm.gtrack_attr_import(pd.DataFrame({"c": "3"}, index=["dense_track", "sparse_track"]))):
        with pytest.raises(ValueError, match="Invalid format of attributes file"):
            call()
    assert path.read_bytes() == data
    assert pm.gtrack_attr_get("dense_track", "c") == ""


class _GoneFile:
    """An open file that another host replaced: NFS has no more bytes of it to give."""

    def __init__(self, fh):
        self._fh = fh

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._fh.close()

    def __getattr__(self, name):
        return getattr(self._fh, name)

    def read(self, *args):
        raise OSError(errno.ESTALE, os.strerror(errno.ESTALE))

    readinto = readall = read


def _replaced_meanwhile(monkeypatch, times):
    """Each metadata file that is opened for reading is gone the first *times* times."""
    real, opened = io.open, Counter()

    def fake(file, mode="r", *args, **kwargs):
        fh = real(file, mode, *args, **kwargs)
        name = os.path.basename(str(file)) if not isinstance(file, int) else ""
        if mode == "rb" and (name in (".attributes", ".ro_attributes", ".colnames", "v")
                             or name.endswith((".iattr", ".interv"))):
            opened[name] += 1
            if opened[name] <= times:
                return _GoneFile(fh)
        return fh

    monkeypatch.setattr("builtins.open", fake)
    monkeypatch.setattr(io, "open", fake)   # Path.read_bytes
    if hasattr(pathlib, "_NormalAccessor"):     # in Python 3.10, which holds io.open from its import
        monkeypatch.setattr(pathlib._NormalAccessor, "open", staticmethod(fake))
    return opened


def _reads(root):
    pm.gdb_set_readonly_attrs(["ro"])
    pm.gtrack_attr_set("sparse_track", "note", "a")
    pm.gtrack_var_set("sparse_track", "v", pd.DataFrame({"a": [1, 2]}))
    pm.gintervals_save(pm.gintervals(["chr1", "chr2"], 0, 10), "small")
    pm.gintervals_attr_set("small", "note", "a")
    return {
        ".attributes": lambda: pm.gtrack_attr_get("sparse_track", "note"),
        ".ro_attributes": pm.gdb_get_readonly_attrs,
        "v": lambda: pm.gtrack_var_get("sparse_track", "v")["a"].tolist(),
        "small.iattr": lambda: pm.gintervals_attr_get("small", "note"),
        "small.interv": lambda: pm.gintervals_load("small")["end"].tolist(),
        ".colnames": lambda: pm.gtrack_array_get_colnames("array_track"),
    }


def test_a_file_that_another_host_replaces_while_it_is_read_is_read_again(db, monkeypatch):
    reads = _reads(db)
    expected = {name: read() for name, read in reads.items()}
    assert expected["small.interv"] == [10, 10]
    with monkeypatch.context() as m:
        opened = _replaced_meanwhile(m, 3)
        assert {name: read() for name, read in reads.items()} == expected
        assert all(opened[name] >= 4 for name in reads)
        opened.clear()
        pm.gtrack_attr_import(pd.DataFrame({"note": ["b"]}, index=["sparse_track"]))
    assert pm.gtrack_attr_get("sparse_track", "note") == "b"
    # not for ever
    with monkeypatch.context() as m:
        _replaced_meanwhile(m, 10**6)
        for read in reads.values():
            with pytest.raises((OSError, ValueError)):
                read()


def test_a_set_whose_file_is_being_replaced_is_looked_for_again(db, monkeypatch):
    """On NFS there is none for a moment while processes of two hosts replace it."""
    pm.gintervals_save(pm.gintervals("chr1", 0, 10), "small")
    path, real, asked = str(db / "tracks" / "small.interv"), os.stat, Counter()

    def fake(p, *args, **kwargs):
        if not isinstance(p, int) and os.fspath(p) == path:
            asked["n"] += 1
            if asked["n"] <= 3:
                raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
        return real(p, *args, **kwargs)

    monkeypatch.setattr(os, "stat", fake)
    assert pm.gintervals_exists("small")
    assert not pm.gintervals_exists("no.such")
