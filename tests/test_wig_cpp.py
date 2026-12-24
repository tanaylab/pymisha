"""The WIG / bedGraph reader of gtrack_import (src/PMWigImport.cpp)."""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path

import numpy as np
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm


@pytest.fixture(scope="module", autouse=True)
def db(tmp_path_factory):
    root = tmp_path_factory.mktemp("wig") / "db"
    shutil.copytree(TESTDB_ROOT, root, symlinks=True)
    pm.gdb_init(str(root))
    yield root
    pm.gdb_init(str(TESTDB_ROOT))


def _records(path: Path) -> dict:
    """The records gtrack_import reads from a file, through a Sparse track."""
    pm.gtrack_import("wig_records", "", str(path))
    try:
        df = pm.gextract("wig_records", pm.gintervals_all(), iterator="wig_records", colnames=["value"])
    finally:
        pm.gtrack_rm("wig_records", force=True)
    if df is None:
        return {"chrom": [], "start": [], "end": [], "value": []}
    return {c: df[c].tolist() for c in ("chrom", "start", "end", "value")}


def test_fixedstep(tmp_path: Path) -> None:
    wig = tmp_path / "fixed.wig"
    wig.write_text(
        "track type=wiggle_0 name=test\n"
        "fixedStep chrom=chr1 start=1 step=10 span=10\n"
        "2.0\n"
        "4.0\n"
        "6.0\n"
    )
    assert _records(wig) == {"chrom": ["chr1"] * 3, "start": [0, 10, 20], "end": [10, 20, 30], "value": [2, 4, 6]}


def test_variablestep(tmp_path: Path) -> None:
    wig = tmp_path / "var.wig"
    wig.write_text(
        "variableStep chrom=chr2 span=5\n"
        "10 1.5\n"
        "20 2.5\n"
        "100 -1.0\n"
    )
    assert _records(wig) == {"chrom": ["chr2"] * 3, "start": [9, 19, 99], "end": [14, 24, 104],
                             "value": [1.5, 2.5, -1.0]}


def test_bedgraph(tmp_path: Path) -> None:
    bg = tmp_path / "in.bg"
    bg.write_text(
        "# comment\n"
        "track type=bedGraph\n"
        "browser position chr1:1-1000\n"
        "chr1\t0\t10\t5.0\n"
        "chr1\t10\t20\t7.0\n"
        "chr2\t100\t200\t-3.5\n"
    )
    assert _records(bg) == {"chrom": ["chr1", "chr1", "chr2"], "start": [0, 10, 100], "end": [10, 20, 200],
                            "value": [5.0, 7.0, -3.5]}


def test_default_step_and_span_are_1(tmp_path: Path) -> None:
    wig = tmp_path / "min.wig"
    wig.write_text("fixedStep chrom=chrX start=100\n1\n2\n3\nvariableStep chrom=chr1\n5 0.5\n10 0.75\n")
    assert _records(wig) == {"chrom": ["chr1", "chr1", "chrX", "chrX", "chrX"], "start": [4, 9, 99, 100, 101],
                             "end": [5, 10, 100, 101, 102], "value": [0.5, 0.75, 1, 2, 3]}


def test_file_without_records(tmp_path: Path) -> None:
    p = tmp_path / "empty.wig"
    p.write_text("# only comments\n")
    assert _records(p)["chrom"] == []


@pytest.mark.parametrize(("text", "match"), [
    ("fixedStep chrom=chr1\n1\n", r"Malformed fixedStep line at .*bad\.wig:1 - missing chrom or start"),
    # it used to be parsed past, and the records before it returned
    ("fixedStep chrom=chr1 start=1\n1.0\nNOT_A_NUMBER\n2.0\n",
     r"Cannot parse WIG value at .*bad\.wig:3 - 'NOT_A_NUMBER'"),
    ("fixedStep chrom=chr1 start=1\n1.0\n1.0.0\n", r"Cannot parse WIG value at .*bad\.wig:3 - '1\.0\.0'"),
    ("fixedStep chrom=chr1 start=1\n1.0\n-\n", r"Cannot parse WIG value at .*bad\.wig:3 - '-'"),
])
def test_malformed_wig_raises(tmp_path: Path, text: str, match: str) -> None:
    p = tmp_path / "bad.wig"
    p.write_text(text)
    with pytest.raises(ValueError, match=match):
        pm.gtrack_import("bad", "", str(p), binsize=10)
    assert not pm.gtrack_exists("bad")


def test_gzipped_text_without_the_suffix_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "x.wig"
    p.write_bytes(gzip.compress(b"fixedStep chrom=chr1 start=1\n1\n"))
    with pytest.raises(ValueError, match="Unrecognized format"):
        pm.gtrack_import("bad", "", str(p))


def test_values_are_read_as_strtod_reads_them(tmp_path: Path) -> None:
    rng = np.random.default_rng(60427)
    texts = ["0", "-0", "+1", "1.", ".5", "-.25", "1e-05", "1E3", "0x1p-3", " 2.5 ", "9007199254740993", "0.1", "1e300",
             "00000000000000000000000.125", "123456789012345678901234567890", "3.4028235677973366e38", "inf", "nan"]
    texts += [f"{v:.{d}f}" for v, d in zip(rng.normal(0, 100, 5000), rng.integers(0, 20, 5000), strict=True)]
    # halfway between two floats: a value rounded to a double in two steps would end on the other side
    texts += [f"{1 + (2 * k + 1) * 2.0**-24:.17g}" for k in range(1000)]
    p = tmp_path / "v.wig"
    p.write_text("fixedStep chrom=chr1 start=1\n" + "\n".join(texts) + "\n")
    pm.gtrack_import("wig_values", "", str(p))
    track_file = Path(pm.gtrack_path("wig_values")) / "chr1"
    got = np.fromfile(track_file, dtype=[("start", "<i8"), ("end", "<i8"), ("value", "<f4")], offset=4)["value"]
    pm.gtrack_rm("wig_values", force=True)
    with np.errstate(over="ignore"):
        want = np.array([0.125 if t.startswith("0x") else float(t) for t in texts], dtype=np.float64).astype(np.float32)
    assert got.tobytes() == want.tobytes()
