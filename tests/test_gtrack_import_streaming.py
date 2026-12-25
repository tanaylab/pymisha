"""gtrack_import reads and writes a block at a time: what its memory is, and that files in any order,
unzipped as they are read, give the same track."""

import gzip
import random
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import tracks

SEED = 60427
SIZES = {"chr1": 500000, "chr2": 300000, "chrX": 200000}


@pytest.fixture(scope="module", params=["per-chromosome", "indexed"], autouse=True)
def db(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("stream") / "db"
    if request.param == "indexed":
        fasta = root.parent / "genome.fa"
        fasta.write_text("".join(f">{c}\n{'ACGTN' * (n // 5)}\n" for c, n in SIZES.items()))
        pm.gdb_create(str(root), str(fasta), db_format="indexed")
    else:
        shutil.copytree(TESTDB_ROOT, root, symlinks=True)
    pm.gdb_init(str(root))
    yield root
    pm.gdb_init(str(TESTDB_ROOT))


def _track_files(track):
    """The data files of a track, which is removed."""
    files = {f.name: f.read_bytes() for f in Path(pm.gtrack_path(track)).iterdir()
             if f.is_file() and not f.name.startswith(".")}
    pm.gtrack_rm(track, force=True)
    return files


def _imported(path, binsize, **kwargs):
    """The data files of the track that a file gives."""
    pm.gtrack_import("streamed", "", str(path), binsize=binsize, **kwargs)
    return _track_files("streamed")


def _bedgraph_blocks(rng):
    """Lines of a bedGraph file, sorted, per chromosome."""
    blocks = {}
    for chrom, size in SIZES.items():
        cuts = np.sort(rng.choice(size + 40, 2000, replace=False))
        blocks[chrom] = [f"{chrom}\t{s}\t{e}\t{v:.4f}\n"
                         for s, e, v in zip(cuts[::2], cuts[1::2], rng.normal(size=1000), strict=True)]
    return blocks


@pytest.mark.filterwarnings("ignore:.*past the end of their chromosome:UserWarning")
@pytest.mark.parametrize("binsize", [0, 7, 100])
def test_order_and_compression_do_not_change_the_track(tmp_path, monkeypatch, binsize):
    blocks = _bedgraph_blocks(np.random.default_rng(SEED))
    text = "".join("".join(b) for b in blocks.values())
    plain = tmp_path / "x.bedGraph"
    plain.write_text(text)
    want = _imported(plain, binsize, defval=0.5)

    # the chromosomes in another order
    other = tmp_path / "chroms.bedGraph"
    other.write_text("".join("".join(blocks[c]) for c in ("chrX", "chr1", "chr2")))
    assert _imported(other, binsize, defval=0.5) == want

    # unzipped as it is read, with no copy on disk
    zipped = tmp_path / "x.bedGraph.gz"
    zipped.write_bytes(gzip.compress(text.encode()))
    archive = tmp_path / "x.bedGraph.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("x.bedGraph", text)
    monkeypatch.setattr(tracks.tempfile, "TemporaryDirectory", None)
    assert _imported(zipped, binsize, defval=0.5) == want
    assert _imported(archive, binsize, defval=0.5) == want

    # a tab-delimited file takes records in any order, in batches of any size
    lines = [line for b in blocks.values() for line in b]
    random.Random(SEED).shuffle(lines)
    tsv = tmp_path / "x.tsv.gz"
    tsv.write_bytes(gzip.compress(("chrom\tstart\tend\tvalue\n" + "".join(lines)).encode()))
    assert _imported(tsv, binsize, defval=0.5) == want
    monkeypatch.setattr(tracks, "_IMPORT_BATCH_LINES", 77)
    assert _imported(tsv, binsize, defval=0.5) == want


@pytest.mark.parametrize("func", ["weighted.mean", "weighted.sum", "max", "min", "median", "count", "coverage"])
def test_overlapping_unsorted_bed_gives_the_track_of_its_records(tmp_path, func):
    """The records are more than the 2 million that are sorted in memory at a time."""
    rng = np.random.default_rng(SEED)
    n = 2300000 if func == "weighted.mean" else 20000
    chrom = rng.choice(list(SIZES), n)
    start = rng.integers(0, 199000, n)
    end = start + np.where(rng.random(n) < 0.001, 900, rng.integers(1, 60, n))
    value = rng.integers(0, 1000, n)
    bed = tmp_path / "x.bed"
    with open(bed, "w") as f:
        f.writelines(f"{c}\t{s}\t{e}\t.\t{v}\n" for c, s, e, v in zip(chrom, start, end, value, strict=True))
    got = _imported(bed, 50, func=func)

    pm.gtrack_create_dense("created", "", pd.DataFrame({"chrom": chrom, "start": start, "end": end}), value, 50,
                           func=func)
    assert got == _track_files("created")


def test_overlapping_records_are_an_error_in_a_sparse_track(tmp_path):
    tsv = tmp_path / "x.tsv"
    tsv.write_text("chrom\tstart\tend\tvalue\nchr1\t100\t200\t1\nchr1\t0\t101\t2\n")
    with pytest.raises(ValueError, match="Sparse intervals must be sorted and non-overlapping per chromosome"):
        pm.gtrack_import("bad", "", str(tsv))
    assert not pm.gtrack_exists("bad")


@pytest.mark.parametrize(("name", "lines", "match"), [
    # the error of a record of the first batch comes after those of the rest of the file
    ("x.bed", ["chr1\t0\t-5\n"] + ["chr1\t0\t10\n"] * 9 + ["chr1\tx\t10\n"], "could not convert string to float"),
    ("x.bed", ["chr1\t0\t-5\n"] + ["chr1\t0\t10\n"] * 9, r"Interval \(chr1, 0, -5\)"),
    ("x.tsv", ["chrom\tstart\tend\tv\n", "chr1\t5\t5\t1\n"] + ["chr1\t0\t5\t1\n"] * 9, r"Interval \(chr1, 5, 5\)"),
    ("x.wig", ["fixedStep chrom=chr1 start=9 step=-4 span=2\n", "1\n", "1\n"], "overlapping or unsorted at 4"),
    ("x.wig", ["fixedStep chrom=chr1 start=9 span=0\n", "1\n", "1\n"], r"Interval \(chr1, 8, 8\)"),
    ("x.bg", ["chr1 5 9 1\n", "chr1 0 3 1\n", "chr1 20 20 1\n"],
     r"invalid record chr1:20-20 \(chromosome size 500000\)"),
    ("x.bg", ["chr1 5 9 1\n", "chr1 0 3 1\n", "chr2 1 2 x\n"], "Unrecognized format.*Cannot parse BedGraph value"),
    ("x.bg", ["chr1 0 5 1\n", "chrQ 0 5 1\n", "chr1 5 9 1\n"], "file is not sorted by chromosomes"),
])
def test_errors(tmp_path, monkeypatch, name, lines, match):
    monkeypatch.setattr(tracks, "_IMPORT_BATCH_LINES", 3)
    path = tmp_path / name
    path.write_text("".join(lines))
    with pytest.raises(ValueError, match=re.compile(match, re.DOTALL)):
        pm.gtrack_import("bad", "", str(path), binsize=10)
    assert not pm.gtrack_exists("bad")


def test_a_later_batch_the_fast_parser_does_not_read(tmp_path, monkeypatch):
    """The whole file is then read by the general parser, as when it was parsed at once."""
    monkeypatch.setattr(tracks, "_IMPORT_BATCH_LINES", 4)
    rows = [f"chr1\t{i * 10}\t{i * 10 + 10}\t{i}" for i in range(12)]
    tsv = tmp_path / "x.tsv"
    tsv.write_text("chrom\tstart\tend\tv\n" + "\n".join(rows) + "\n")
    want = _imported(tsv, 0)
    rows[7] += "\textra"     # wider than the header
    tsv.write_text("chrom\tstart\tend\tv\n" + "\n".join(rows) + "\n")
    assert _imported(tsv, 0) == want


def test_chromosomes_that_look_like_numbers(tmp_path):
    """The row with an empty chromosome made pandas read the others as 1.0, a chromosome no database has."""
    tsv = tmp_path / "x.tsv"
    tsv.write_text("v\tstart\tend\tchrom\n5\t0\t10\t1\n6\t10\t20\t\n7\t20\t30\t1\n")
    want = tmp_path / "want.tsv"
    want.write_text("v\tstart\tend\tchrom\n5\t0\t10\tchr1\n7\t20\t30\tchr1\n")
    assert _imported(tsv, 0) == _imported(want, 0)


def test_unknown_chromosomes_are_counted_over_the_batches(tmp_path, monkeypatch):
    monkeypatch.setattr(tracks, "_IMPORT_BATCH_LINES", 4)
    bed = tmp_path / "x.bed"
    bed.write_text("".join(f"ctg{i}\t0\t10\n" for i in range(150)) + "chr1\t0\t10\nchr7\t0\t10\nchr8\t0\t10\n")
    with pytest.warns(UserWarning, match=r"102\+ chromosome name\(s\).*primary chromosome\(s\): chr7, chr8\. .*"
                                         r"remaining 1 chromosome\(s\)"):
        pm.gtrack_import("part", "", str(bed), binsize=10)
    pm.gtrack_rm("part", force=True)


_PEAK = """
import resource, sys
import pymisha as pm
pm.gdb_init(sys.argv[1])
pm.gtrack_import("warm", "", sys.argv[2], binsize=int(sys.argv[4]))
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
pm.gtrack_import("big", "", sys.argv[3], binsize=int(sys.argv[4]))
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) // 1024)
pm.gtrack_rm("warm", force=True)
pm.gtrack_rm("big", force=True)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="ru_maxrss is in KB on Linux")
@pytest.mark.parametrize(("ext", "binsize", "limit"), [("wig", 10, 20), ("wig", 0, 20), ("bed", 10, 300)])
def test_memory_does_not_grow_with_the_records(db, tmp_path, ext, binsize, limit):
    """The WIG file took 230 MB, the BED file 500."""
    small, big = tmp_path / f"small.{ext}", tmp_path / f"big.{ext}"
    if ext == "wig":
        small.write_text("fixedStep chrom=chr1 start=1\n" + "0.5\n" * 1000)
        big.write_text("".join(f"fixedStep chrom={c} start=1\n" + "0.25\n0.5\n" * (n // 2) for c, n in SIZES.items()))
    else:
        small.write_text("chr1\t0\t10\n" * 1000)
        big.write_text("".join(f"chr1\t{i % 400000}\t{i % 400000 + 50}\n" for i in range(3000000)))
    r = subprocess.run([sys.executable, "-c", _PEAK, str(db), str(small), str(big), str(binsize)],
                       capture_output=True, text=True, check=True, cwd=Path(pm.__file__).parents[1])
    assert int(r.stdout) < limit
