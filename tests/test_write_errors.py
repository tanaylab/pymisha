"""A file that is not written completely must fail the call and leave nothing behind: a new
file is removed, and one that was to replace another (attributes, track variables) leaves the
old one as it was.

Port of misha's tests/testthat/test-write-errors.R (misha PR #204). Writers used
to close their files without looking at what fclose() returned, and the last
buffer of a file is written there: a failure at that point (a full disk, a
quota, an NFS write error) left a truncated track behind a call that reported
success.

RLIMIT_FSIZE makes a write fail on demand: past the limit write(2) fails with
EFBIG (SIGXFSZ is ignored, so the process is not killed). Every track file here
is smaller than the stdio buffer, so none of it reaches the file before it is
flushed or closed. The limit is per process and inherited by forked children.
"""

import contextlib
import errno
import gzip
import io
import os
import re
import resource
import shutil
import signal
import subprocess
import sys
import warnings
from pathlib import Path

import _pymisha
import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import db_attrs, ml

_SAVED_LIMIT = resource.getrlimit(resource.RLIMIT_FSIZE)
_SAVED_SIGXFSZ = signal.getsignal(signal.SIGXFSZ)


def _cap(nbytes):
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    resource.setrlimit(resource.RLIMIT_FSIZE, (nbytes, _SAVED_LIMIT[1]))


def _lift():
    resource.setrlimit(resource.RLIMIT_FSIZE, _SAVED_LIMIT)
    signal.signal(signal.SIGXFSZ, _SAVED_SIGXFSZ)


@contextlib.contextmanager
def file_size_limit(nbytes):
    _cap(nbytes)
    try:
        yield
    finally:
        _lift()


@pytest.fixture(autouse=True)
def _always_lift(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    # A module first imported under the limit would leave a truncated .pyc behind: CPython does
    # not check the length of its bytecode write.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    yield
    _lift()


@pytest.fixture
def write_db(tmp_path):
    """setup_write_db(): a database whose chromosomes have the given sizes."""
    def make(sizes):
        root = tmp_path / "write_db"
        (root / "tracks").mkdir(parents=True)
        (root / "chrom_sizes.txt").write_text("".join(f"{c}\t{n}\n" for c, n in sizes.items()))
        pm.gdb_init(str(root))
        return root
    return make


@pytest.fixture
def fasta_db(tmp_path):
    """A database built by gdb_create, for the writers that need sequence."""
    def make(sizes, db_format):
        fasta = tmp_path / "genome.fa"
        fasta.write_text("".join(f">{c}\n{'A' * n}\n" for c, n in sizes.items()))
        root = tmp_path / "fasta_db"
        pm.gdb_create(str(root), str(fasta), db_format=db_format)
        pm.gdb_init(str(root))
        return root
    return make


ONES = "START * 0 + 1"  # R's "1": a constant is not an array in pymisha


# 400 bins of 1 bp: a 1604-byte dense file, over the 1000-byte limit; 100 bins: 404 bytes, under it
def expect_write_failure(write_db, sizes, create, failing_chrom):
    write_db(sizes)
    with pytest.raises(_pymisha.error, match=f"Failed to write .*/{failing_chrom}: "), file_size_limit(1000):
        create()
    assert not pm.gtrack_exists("t")
    create()  # and the same call succeeds without the limit
    assert pm.gtrack_exists("t")


def test_failed_write_of_last_chrom_file_fails_gtrack_create(write_db):
    expect_write_failure(write_db, {"chr1": 100, "chr2": 400},
                         lambda: pm.gtrack_create("t", "", ONES, iterator=1), "chr2")


def test_failed_write_of_file_closed_for_next_chrom_fails_gtrack_create(write_db):
    expect_write_failure(write_db, {"chr1": 400, "chr2": 100},
                         lambda: pm.gtrack_create("t", "", ONES, iterator=1), "chr1")


def test_failed_write_fails_gtrack_create_dense(write_db):
    expect_write_failure(
        write_db, {"chr1": 400},
        lambda: pm.gtrack_create_dense("t", "", pm.gintervals("chr1", 0, 400), [1], binsize=1, defval=0),
        "chr1",
    )


def test_failed_write_fails_gtrack_import(write_db, tmp_path):
    bg = tmp_path / "in.bedGraph"
    bg.write_text("chr1\t0\t400\t1\n")
    expect_write_failure(write_db, {"chr1": 400},
                         lambda: pm.gtrack_import("t", "", str(bg), binsize=1, defval=0), "chr1")


def test_failed_write_fails_gtrack_create_dense_on_indexed_db(fasta_db):
    # An indexed database writes track.dat directly (IndexedTrackWriter), not per-chromosome files
    fasta_db({"chr1": 400}, "indexed")
    with pytest.raises(_pymisha.error, match=r"Failed to write .*/track\.dat: "), file_size_limit(1000):
        pm.gtrack_create_dense("t", "", pm.gintervals("chr1", 0, 400), [1], binsize=1, defval=0)
    assert not pm.gtrack_exists("t")
    pm.gtrack_create_dense("t", "", pm.gintervals("chr1", 0, 400), [1], binsize=1, defval=0)
    assert (pm.gextract("t", pm.gintervals_all(), iterator=1)["t"] == 1).all()


def test_failed_write_in_forked_worker_is_reported_and_not_committed(fasta_db):
    # misha's case is a gtrack.create multitasking child. pymisha's C++ children only read;
    # the writers that run in forked children are gdb_convert_to_indexed's workers (threads > 1),
    # which report a failed track as a warning, as misha's do. Two tracks, so that it forks.
    fasta_db({"chr1": 400, "chr2": 400}, "per-chromosome")
    for t in ("t1", "t2"):
        pm.gtrack_create(t, "", ONES, iterator=1)
    with pytest.warns(UserWarning) as warned, file_size_limit(1000):
        pm.gdb_convert_to_indexed(convert_tracks=True, threads=2)
    pm.gdb_init(pm._shared._GROOT)
    for t in ("t1", "t2"):
        assert any(re.match(f"Failed to convert track '{t}': Failed to write .*/track.dat: ", str(w.message))
                   for w in warned)
        # the short track.dat was not published: the per-chromosome files still serve the track
        assert not (Path(_pymisha.pm_track_path(t)) / "track.idx").exists()
        assert (pm.gextract(t, pm.gintervals_all(), iterator=1)[t] == 1).all()


def _modify_case(write_db, nested, expr, monkeypatch):
    """expr runs g on each evaluated part of the scan: "g(t)" (a function of the caller, which
    CONFIG['validate_expressions'] False lets an expression call) or "t + hook" (numpy leaves the
    addition to hook's __radd__, NEP 13)."""
    if expr == "g(t)":
        monkeypatch.setitem(pm.CONFIG, "validate_expressions", False)
    write_db({"chr1": 400, "chr2": 100})
    pm.gtrack_create("t", "", "START * 0", iterator=1)
    calls = [0]

    # the cap comes after chr1 has been staged (copied in full), so only its new values fail
    def g(x):
        calls[0] += 1
        if calls[0] == 5:
            _cap(1000)
        if nested:
            # evaluated while gtrack_modify holds its files; the inner call fails and is caught
            with contextlib.suppress(Exception):
                pm.gtrack_info("no_such_track")
        return x + 1

    class Hook:
        __array_ufunc__ = None

        def __radd__(self, x):
            return g(x)

    hook = Hook()
    assert hook
    with pytest.raises(_pymisha.error, match="Failed to write .*/chr1: "):
        pm.gtrack_modify("t", expr, pm.gintervals_all())
    _lift()
    assert set(pm.gextract("t", pm.gintervals_all(), iterator=1)["t"]) == {0}


@pytest.mark.parametrize("expr", ["t + hook", "g(t)"])
def test_call_nested_in_writer_neither_raises_nor_drops_its_write_error(write_db, monkeypatch, expr):
    # misha nests the call in gtrack.create; pymisha's gtrack_create flushes each chromosome before
    # it closes it, so it raises at once and records nothing a nested call could take. gtrack_modify
    # only records the failure (the staged file is closed when the next chromosome's is opened).
    monkeypatch.setitem(pm.CONFIG, "eval_buf_size", 10)
    _modify_case(write_db, True, expr, monkeypatch)


@pytest.mark.parametrize("expr", ["t + hook", "g(t)"])
def test_gtrack_modify_does_not_commit_chrom_whose_staged_file_failed(write_db, monkeypatch, expr):
    monkeypatch.setitem(pm.CONFIG, "eval_buf_size", 10)
    _modify_case(write_db, False, expr, monkeypatch)


def test_failed_write_fails_intervals_set_out_and_gintervals_save(write_db):
    root = write_db({"chr1": 2400, "chr2": 240})
    starts = np.arange(0, 240, 2)
    pm.gtrack_create_sparse(
        "sp", "", pm.gintervals(["chr1"] * 120 + ["chr2"] * 120, np.tile(starts, 2), np.tile(starts, 2) + 1),
        np.ones(240),
    )
    with pytest.raises(OSError, match="File too large"), file_size_limit(1000):
        pm.gscreen("sp > 0", intervals_set_out="out")
    assert not pm.gintervals_exists("out")

    with pytest.raises(OSError, match="File too large"), file_size_limit(1000):
        pm.gintervals_save(pm.gintervals("chr1", starts, starts + 1), "s")
    assert not pm.gintervals_exists("s")
    pm.gintervals_save(pm.gintervals("chr1", starts, starts + 1), "s")
    assert len(pm.gintervals_load("s")) == 120

    # a set too large for the write buffer fails in write() rather than in close()
    many = pm.gintervals("chr1", np.arange(2400), np.arange(1, 2401))
    with pytest.raises(OSError, match="File too large"), file_size_limit(1000):
        pm.gintervals_save(many, "s2")
    assert not (root / "tracks" / "s2.interv").exists()


def test_failed_write_fails_gtrack_array_import(write_db, tmp_path):
    write_db({"chr1": 1000})
    af = tmp_path / "arr.txt"
    cols = [f"sample_column_{i:03d}" for i in range(1, 101)]  # .colnames is over 2000 bytes, the track data under it
    af.write_text("\t".join(["chrom", "start", "end", *cols]) + "\n"
                  + "\t".join(["chr1", "0", "10", *["1"] * 100]) + "\n")
    with pytest.raises(OSError, match=r"File too large: '.*\.colnames'"), file_size_limit(2000):
        pm.gtrack_array_import("arr", "", str(af))
    assert not pm.gtrack_exists("arr")
    pm.gtrack_array_import("arr", "", str(af))
    assert pm.gtrack_array_get_colnames("arr") == cols


def test_failed_write_of_column_names_keeps_the_old_ones(tmp_path):
    pm.gdb_init_examples()
    path = Path(pm.gtrack_path("array_track")) / ".colnames"
    before, names = path.read_bytes(), pm.gtrack_array_get_colnames("array_track")
    with file_size_limit(20), pytest.raises(OSError) as failed:
        pm.gtrack_array_set_colnames("array_track", [f"new{i}" for i in range(len(names))])
    assert failed.value.filename == str(path)
    assert path.read_bytes() == before
    assert not [p for p in path.parent.iterdir() if ".tmp." in p.name]
    pm.gtrack_array_set_colnames("array_track", [f"new{i}" for i in range(len(names))])
    assert pm.gtrack_array_get_colnames("array_track")[0] == "new0"


def test_failed_gintervals_update_keeps_the_set(write_db):
    # misha drops the set: it rewrites the file in place, so a failed write had already
    # truncated the old one. pymisha writes the new set under a temporary name first, so the
    # old set survives intact and the temporary file is removed.
    root = write_db({"chr1": 1000, "chr2": 1000})
    old = pm.gintervals(["chr1", "chr2"], 0, 10)
    pm.gintervals_save(old, "sm")
    with pytest.raises(OSError, match="File too large"), file_size_limit(500):
        pm.gintervals_update("sm", pm.gintervals("chr1", np.arange(300), np.arange(1, 301)), chrom="chr1")
    assert sorted(p.name for p in (root / "tracks").iterdir() if not p.name.endswith(".lock")) == ["sm.interv"]
    pm.gdb_reload()
    assert pm.gintervals_ls() == ["sm"]
    got = pm.gintervals_load("sm")
    assert got[["start", "end"]].to_numpy().tolist() == old[["start", "end"]].to_numpy().tolist()


def test_track_variable_that_fails_to_write_midway_is_not_left_behind(write_db):
    write_db({"chr1": 100})
    pm.gtrack_create("t", "", ONES, iterator=1)
    # 16 KB: larger than the write buffer, so write() itself fails, not close()
    rng = np.random.default_rng(60427)
    with pytest.raises(OSError, match="File too large: '.*/vars/v'") as exc, file_size_limit(1000):
        pm.gtrack_var_set("t", "v", rng.random(2000))
    assert exc.value.errno == errno.EFBIG
    assert "v" not in pm.gtrack_var_ls("t")
    pm.gtrack_var_set("t", "v", [1, 2, 3])
    assert pm.gtrack_var_get("t", "v") == [1, 2, 3]
    with pytest.raises(OSError, match="File too large: '.*/vars/v'"), file_size_limit(1000):
        pm.gtrack_var_set("t", "v", rng.random(2000))
    assert pm.gtrack_var_get("t", "v") == [1, 2, 3]
    assert [p.name for p in (Path(_pymisha.pm_track_path("t")) / "vars").iterdir()] == ["v"]


# A failed write raises and leaves the old file (R misha before the same change removes it).
@pytest.mark.parametrize("what", ["track attribute", "intervals attribute",
                                  "readonly attributes (Rscript)", "readonly attributes (no Rscript)"])
def test_failed_attribute_write_keeps_the_old_file(write_db, monkeypatch, tmp_path, what):
    root = write_db({"chr1": 100})
    pm.gtrack_create("t", "", ONES, iterator=1)
    pm.gintervals_save(pm.gintervals("chr1", 0, 10), "s")
    long = "x" * 2000
    ro_attrs = [f"attr_{i:04d}" for i in range(200)]  # serialized: over 2000 bytes
    if what == "readonly attributes (Rscript)":
        rscript = db_attrs._find_trusted_rscript()
        if rscript is None:
            pytest.skip("no trusted Rscript")
        # subprocess restores SIGXFSZ in the child, which would kill R before it writes anything
        wrapper = tmp_path / "Rscript"
        wrapper.write_text(f"#!/bin/sh\ntrap '' XFSZ\nexec '{rscript}' \"$@\"\n")
        wrapper.chmod(0o755)
        monkeypatch.setattr(db_attrs, "_find_trusted_rscript", lambda: str(wrapper))
    if what == "readonly attributes (no Rscript)":
        monkeypatch.setattr(db_attrs, "_find_trusted_rscript", lambda: None)
    write, path, raised = {
        "track attribute": (lambda: pm.gtrack_attr_set("t", "note", long),
                            root / "tracks" / "t.track" / ".attributes", OSError),
        "intervals attribute": (lambda: pm.gintervals_attr_set("s", "note", long),
                                root / "tracks" / "s.iattr", OSError),
        # close() in R only warns when writing the last buffer fails: Rscript exited 0
        "readonly attributes (Rscript)": (lambda: pm.gdb_set_readonly_attrs(ro_attrs),
                                          root / ".ro_attributes", subprocess.CalledProcessError),
        "readonly attributes (no Rscript)": (lambda: pm.gdb_set_readonly_attrs(ro_attrs),
                                             root / ".ro_attributes", OSError),
    }[what]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # "Rscript is not available"
        pm.gtrack_attr_set("t", "note", "old")
        pm.gintervals_attr_set("s", "note", "old")
        pm.gdb_set_readonly_attrs(["old"])
        old, names = path.read_bytes(), sorted(p.name for p in path.parent.iterdir())
        with pytest.raises(raised) as exc, file_size_limit(1000):
            write()
    if raised is OSError:
        assert exc.value.filename == str(path)
    assert path.read_bytes() == old
    assert sorted(p.name for p in path.parent.iterdir()) == names  # no temporary file is left


# A file system can report a failed write only when the data is written back: fsync (or, on NFS, the
# close) returns the error, once. This library makes that of one file fail so, and leaves a hole there.
_FAILED_WRITE_BACK = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
static int hit(int fd, const char *at) {
    static int done;
    const char *name = getenv("FAIL_FILE");
    char link[64], path[4096];
    struct stat st;
    if (done || strcmp(getenv("FAIL_AT"), at) || (fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY) return 0;
    snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
    ssize_t n = readlink(link, path, sizeof path - 1);
    if (n < 0) return 0;
    path[n] = 0;
    if (!strstr(path, name) || fstat(fd, &st) || st.st_size < 16384) return 0;
    done = 1;
    if (truncate(path, 8192) || truncate(path, st.st_size)) abort();
    return 1;
}
int fsync(int fd) {
    int (*real)(int) = dlsym(RTLD_NEXT, "fsync");
    if (hit(fd, "fsync")) { errno = EDQUOT; return -1; }
    return real(fd);
}
int fclose(FILE *fp) {
    int (*real)(FILE *) = dlsym(RTLD_NEXT, "fclose");
    if (!strcmp(getenv("FAIL_AT"), "close")) {
        fflush(fp);
        if (hit(fileno(fp), "close")) { real(fp); errno = EDQUOT; return EOF; }
    }
    return real(fp);
}
int close(int fd) {
    int (*real)(int) = dlsym(RTLD_NEXT, "close");
    int failed = hit(fd, "close"), rc = real(fd);
    if (failed) { errno = EDQUOT; return -1; }
    return rc;
}
"""

_WRITE_BACK_CALLS = """
import sys
import numpy as np, pandas as pd
import pymisha as pm
root, case = sys.argv[1:]
pm.gdb_init(root)
starts = np.arange(0, 500000, 20)
df = pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + 20})
ones = np.ones(len(df))
try:
    if case == "create_dense":
        pm.gtrack_create_dense("t", "", df, ones, 20)
    elif case == "create_sparse":
        pm.gtrack_create_sparse("t", "", df, ones)
    elif case == "convert":
        pm.gtrack_create("t", "", "START * 0 + 1", iterator=20)
    elif case == "direct":
        pm.gtrack_create_dense_direct("t", "", df, ones, 20, reload=True)
    else:
        with pm.gtrack_writer("t", 20) as w:
            w.write("chr1", starts, starts + 20, ones)
except Exception as e:
    print("reported:", e)
pm.gdb_reload()
if pm.gtrack_exists("t"):
    print("wrong values:", (pm.gextract("t", pm.gintervals("chr1", 0, 500000), iterator=20)["t"] != 1).sum())
"""


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("gcc"), reason="needs LD_PRELOAD and gcc")
@pytest.mark.parametrize("case, db_format, at, file", [
    ("create_dense", "indexed", "fsync", "track.dat.tmp"),
    ("create_sparse", "indexed", "fsync", "track.dat.tmp"),
    ("convert", "indexed", "fsync", "track.dat.tmp"),
    ("writer", "indexed", "close", "track.dat"),
    ("writer", "per-chromosome", "close", "/chr1"),
    ("direct", "per-chromosome", "close", "/chr1"),
])
def test_failed_write_back_is_reported(fasta_db, tmp_path, case, db_format, at, file):
    root = fasta_db({"chr1": 500000, "chr2": 1000}, db_format)
    (tmp_path / "fail.c").write_text(_FAILED_WRITE_BACK)
    subprocess.run(["gcc", "-shared", "-fPIC", "-o", tmp_path / "fail.so", tmp_path / "fail.c", "-ldl"], check=True)
    out = subprocess.run(
        [sys.executable, "-c", _WRITE_BACK_CALLS, root, case], capture_output=True, text=True,
        env={**os.environ, "LD_PRELOAD": str(tmp_path / "fail.so"), "FAIL_AT": at, "FAIL_FILE": file,
             "PYTHONPATH": str(Path(pm.__file__).parents[1])},
    )
    assert out.returncode == 0, out.stderr
    assert "reported:" in out.stdout
    assert os.strerror(errno.EDQUOT) in out.stdout
    # (a conversion that fails leaves the per-chromosome track, which is whole)
    assert out.stdout.endswith("wrong values: 0\n") if case == "convert" else "wrong values" not in out.stdout


def test_no_file_is_written_with_ndarray_tofile():
    """numpy's tofile writes through a C stream of its own and ignores what its fclose returns."""
    package = Path(pm.__file__).parent
    assert [str(f) for f in package.rglob("*.py") if ".tofile(" in f.read_text(encoding="utf-8")] == []


def test_damaged_count_in_an_array_track_is_an_error(write_db):
    root = write_db({"chr1": 400})
    pm.gtrack_array_create("t", "", pm.gintervals("chr1", [0, 20], [10, 30]), np.arange(4.0).reshape(2, 2), ["a", "b"])
    file = root / "tracks" / "t.track" / "chr1"
    raw = file.read_bytes()
    pos = int.from_bytes(raw[4:12], "little")   # of the number of intervals
    for at in (slice(pos + 6, pos + 8), slice(14, 16)):   # its high bytes, those of the first value count
        damaged = bytearray(raw)
        damaged[at] = b"\x10\x10"
        file.write_bytes(damaged)
        pm.gdb_init(str(root))
        with pytest.raises(_pymisha.error, match="Invalid format"):
            pm.gextract("t", pm.gintervals("chr1", 0, 400), iterator=10)


_MOTIF = pd.DataFrame({"A": [0.97, 0.01], "C": 0.01, "G": 0.01, "T": [0.01, 0.97]})
_TEXT_WRITERS = {
    "gextract.tsv": lambda f: pm.gextract("dense_track", pm.gintervals("chr1", 0, 5000), file=f),
    "gextract.tsv.gz": lambda f: pm.gextract("dense_track", pm.gintervals("chr1", 0, 50000), file=f),
    "array.tsv": lambda f: pm.gtrack_array_extract("array_track", file=f),
    "t.bedgraph": lambda f: pm.gtrack_export_bedgraph("dense_track", f, pm.gintervals("chr1", 0, 5000)),
    "t.bedgraph.gz": lambda f: pm.gtrack_export_bedgraph("dense_track", f, pm.gintervals("chr1", 0, 50000)),
    "m.meme": lambda f: pm.gseq_write_meme({"m": _MOTIF}, f),
    "m.jaspar": lambda f: pm.gseq_write_jaspar({"motif_with_a_long_name" * 5: _MOTIF}, f),
    "m.homer": lambda f: pm.gseq_write_homer({"motif_with_a_long_name" * 5: _MOTIF}, f),
    "spec.json": lambda f: ml._Spec(a="x" * 200).to_json(f),
}


@pytest.mark.parametrize("name", list(_TEXT_WRITERS))
def test_a_failed_text_output_keeps_the_file_there(tmp_path, name):
    """They truncated the file at the path before they wrote it."""
    file, write = tmp_path / name, _TEXT_WRITERS[name]
    file.write_text("old")
    file.chmod(0o640)
    with file_size_limit(60), pytest.raises(OSError):
        write(str(file))
    assert file.read_text() == "old"
    assert os.listdir(tmp_path) == [name]      # no temporary file is left
    link = tmp_path / f"link_{name}"
    link.symlink_to(file)
    write(str(link))
    assert link.is_symlink() and file.stat().st_mode & 0o777 == 0o640
    assert sorted(os.listdir(tmp_path)) == sorted([name, link.name])
    raw = file.read_bytes()
    if name.endswith(".gz"):
        assert raw[10:].startswith(name[:-3].encode() + b"\0")    # the name in the header, not a temporary one
        raw = gzip.decompress(raw)
    assert len(raw) > 60 and b"old" not in raw


def test_a_failed_expression_keeps_the_text_output_of_gextract(tmp_path):
    file = tmp_path / "x.tsv"
    file.write_text("old")
    with pytest.raises(Exception):
        pm.gextract("dense_track + no_such_track", pm.gintervals("chr1", 0, 5000), file=str(file))
    assert file.read_text() == "old"


def test_text_output_to_a_stream_and_to_a_file_of_a_read_only_directory(tmp_path):
    scope = pm.gintervals("chr1", 0, 500)
    file = tmp_path / "x.tsv"
    pm.gextract("dense_track", scope, file=str(file))
    buffer = io.StringIO()
    pm.gextract("dense_track", scope, file=buffer)
    assert buffer.getvalue() == file.read_text()
    file.write_text("old")
    tmp_path.chmod(0o500)
    try:
        pm.gextract("dense_track", scope, file=str(file))
    finally:
        tmp_path.chmod(0o700)
    assert buffer.getvalue() == file.read_text()
