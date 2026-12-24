"""Tests for gextract_2d_to_npy: banded per-chromosome arrays of a 2D expression against gextract."""

import json
import os
import shutil

import _pymisha
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import extract

SEED = 60427
POINTS, RECTS = "test.band_points", "test.band_rects"


def _names(out):
    """The files of an export; over NFS its lock file, removed while it is open, is a .nfs* for a moment"""
    return sorted(p.name for p in out.iterdir() if not p.name.startswith(".nfs"))


def _rm(name):
    tdir = os.path.join(str(TESTDB_ROOT), "tracks", name.replace(".", "/") + ".track")
    if os.path.exists(tdir):
        shutil.rmtree(tdir)
        _pymisha.pm_dbreload()


@pytest.fixture(autouse=True)
def _setup(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)
    yield
    pm.gvtrack_clear()


@pytest.fixture(scope="module")
def tracks(tmp_path_factory):
    """Contacts near the diagonal of every chromosome (a symmetric POINTS track, as Hi-C tracks
    are) and a RECTS track whose rectangles cross the bins, some of them NaN."""
    rng = np.random.default_rng(SEED)
    rows = []
    for chrom, size in zip(pm.gintervals_all()["chrom"], pm.gintervals_all()["end"], strict=True):
        x = rng.integers(0, size, 4000)
        y = np.clip(x + rng.exponential(20000, 4000).astype(int) * rng.choice([-1, 1], 4000), 0, size - 1)
        rows.append(pd.DataFrame({"chrom1": chrom, "start1": x, "end1": x + 1,
                                  "chrom2": chrom, "start2": y, "end2": y + 1, "count": 1}))
    rows.append(pd.DataFrame({"chrom1": "chr1", "start1": [100, 2000], "end1": [101, 2001],
                              "chrom2": "chr2", "start2": [500, 700], "end2": [501, 701], "count": 1}))
    src = tmp_path_factory.mktemp("band") / "contacts.tsv"
    pd.concat(rows).to_csv(src, sep="\t", index=False)
    # rectangles of 700 x 900 bp on a 1000 bp grid near the diagonal of chr1, one in ten NaN
    i, j = np.meshgrid(np.arange(0, 120), np.arange(0, 120), indexing="ij")
    keep = np.abs(i - j) <= 30
    i, j = i[keep], j[keep]
    rects = pm.gintervals_2d("chr1", i * 1000 + 150, i * 1000 + 850, "chr1", j * 1000 + 50, j * 1000 + 950)
    vals = rng.normal(5, 2, len(rects))
    vals[rng.choice(len(rects), len(rects) // 10, replace=False)] = np.nan
    for name in (POINTS, RECTS):
        _rm(name)
    pm.gtrack_2d_import_contacts(POINTS, "", str(src))
    pm.gtrack_2d_create(RECTS, "", rects, vals)
    yield
    for name in (POINTS, RECTS):
        _rm(name)


def vtracks():
    pm.gvtrack_create("pa", POINTS, func="area")
    pm.gvtrack_create("pw", POINTS, func="weighted.sum")
    pm.gvtrack_create("ra", RECTS, func="area")
    pm.gvtrack_create("rmax", RECTS, func="max")


def load(path):
    meta = json.loads((path / "metadata.json").read_text())
    return {c: np.load(path / f"{c}.npy", mmap_mode="r") for c in meta["chromosomes"]}, meta


def reference(expr, chrom, size, binsize, band, gband="default"):
    """The banded array from one gextract over the whole chromosome."""
    if gband == "default":
        gband = (1 - band * binsize, binsize)
    r = pm.gextract(expr, pm.gintervals_2d(chrom, 0, size, chrom, 0, size), iterator=(binsize, binsize),
                    band=gband, colnames=["v"])
    n = -(-size // binsize)
    out = np.full((n, band), np.nan, dtype=np.float64)
    i = r["start1"].to_numpy() // binsize
    d = r["start2"].to_numpy() // binsize - i
    whole = (r["start1"].to_numpy() % binsize == 0) & (r["start2"].to_numpy() % binsize == 0)
    keep = (d >= 0) & (d < band) & whole
    out[i[keep], d[keep]] = r["v"].to_numpy()[keep]
    return out


EXPRS = ["pa", "pw", POINTS, "pa + 2 * pw", "ra", "rmax", RECTS, "np.where(np.isnan(rmax), 0, rmax) + pa"]


# 700 does not divide the chromosome sizes: the last bin of each chromosome is partial.
# max_memory_gb=1e-4 makes blocks of 9 rows.
@pytest.mark.parametrize("binsize,band,max_memory_gb", [(1000, 40, 2), (700, 25, 1e-4), (5000, 200, 2)])
def test_values_match_gextract(tracks, tmp_path, binsize, band, max_memory_gb):
    vtracks()
    sizes = dict(zip(pm.gintervals_all()["chrom"], pm.gintervals_all()["end"], strict=True))
    for k, expr in enumerate(EXPRS):
        out = tmp_path / f"out{k}"
        assert pm.gextract_2d_to_npy(expr, binsize, band, out, max_memory_gb=max_memory_gb) == str(out)
        arrays, meta = load(out)
        assert list(arrays) == list(sizes) == meta["chromosomes"]
        for chrom, size in sizes.items():
            a = arrays[chrom]
            assert a.dtype == np.float32 and a.shape == (-(-size // binsize), band)
            ref = reference(expr, chrom, size, binsize, band)
            np.testing.assert_array_equal(a, ref.astype(np.float32))
            # past the end of the chromosome, and only there for the area, NaN
            n = a.shape[0]
            past = np.arange(n)[:, None] + np.arange(band)[None, :] >= n
            assert np.isnan(a[past]).all()
            if expr in ("pa", "ra"):
                assert not np.isnan(a[~past]).any()
        assert _names(out) == sorted([f"{c}.npy" for c in sizes] + ["metadata.json"])


def test_values_are_those_of_any_band_that_holds_the_cell(tracks, tmp_path):
    """Expressions without shifted virtual tracks: a wider band, or none, gives the same cells."""
    vtracks()
    binsize, band = 1000, 30
    for expr in ("pa", "pw + 1", POINTS, "ra", "rmax", RECTS):
        out = tmp_path / expr.replace(" ", "")
        pm.gextract_2d_to_npy(expr, binsize, band, out)
        a = load(out)[0]["chr1"]
        for gband in [None, (-100 * binsize, 100 * binsize)]:
            ref = reference(expr, "chr1", 500000, binsize, band, gband=gband)
            np.testing.assert_array_equal(a, ref.astype(np.float32))


def test_band_of_shifted_virtual_tracks(tracks, tmp_path):
    """A virtual track with 2D shifts reads its shifted cell within the band of the export."""
    pm.gvtrack_create("near", POINTS, func="area")
    pm.gvtrack_iterator_2d("near", sshift1=-2000, eshift1=2000, sshift2=-2000, eshift2=2000)
    pm.gextract_2d_to_npy("near", 1000, 10, tmp_path / "out", intervals=pm.gintervals("chr2"))
    np.testing.assert_array_equal(load(tmp_path / "out")[0]["chr2"],
                                  reference("near", "chr2", 300000, 1000, 10).astype(np.float32))


def test_the_steps_of_the_r_script(tracks, tmp_path):
    """The lab's R script: gextract of the cis map in blocks along the diagonal with a wide band,
    NaN as 0, the cells i <= j of the rows of each block, then the arrays of their counts."""
    vtracks()
    binsize, band, block, wide = 1000, 40, 70000, 45000
    out = tmp_path / "out"
    pm.gextract_2d_to_npy("pa + pw", binsize, band, out)
    for chrom, size in zip(pm.gintervals_all()["chrom"], pm.gintervals_all()["end"], strict=True):
        parts = []
        for s in range(0, size, block):
            e = min(s + block, size)
            lo, hi = max(0, s - wide), min(size, e + wide)
            b = pm.gextract("pa + pw", pm.gintervals_2d(chrom, lo, hi, chrom, lo, hi), iterator=(binsize, binsize),
                            band=(-wide, wide), colnames=["n"])
            n = np.round(np.nan_to_num(b["n"].to_numpy()))
            i, j = b["start1"].to_numpy() // binsize, b["start2"].to_numpy() // binsize
            sel = (n > 0) & (i <= j) & (b["start1"].to_numpy() >= s) & (b["start1"].to_numpy() < e)
            parts.append(pd.DataFrame({"i": i[sel], "j": j[sel], "n": n[sel]}))
        t = pd.concat(parts)
        d = t["j"].to_numpy() - t["i"].to_numpy()
        keep = d < band
        expected = np.zeros((-(-size // binsize), band), np.uint32)
        expected[t["i"].to_numpy()[keep], d[keep]] = t["n"].to_numpy()[keep]
        a = load(out)[0][chrom]
        np.testing.assert_array_equal(np.nan_to_num(a).astype(np.uint32), expected)


def test_processes_write_the_same_bytes(tracks, tmp_path, monkeypatch):
    vtracks()
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    pm.gextract_2d_to_npy("pa + rmax", 700, 50, tmp_path / "one", max_memory_gb=1e-4)
    calls = []
    real = extract._run_forked
    monkeypatch.setattr(extract, "_run_forked", lambda fn, args: calls.append(len(args)) or real(fn, args))
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 4)
    monkeypatch.setattr(extract._shared, "_process_cpu_count", lambda: 4)     # at most one process per CPU
    # 1430 rows of 52 cells: more than the 50000 cells a process starts at
    pm.gextract_2d_to_npy("pa + rmax", 700, 50, tmp_path / "four", max_memory_gb=1e-4)
    assert calls == [5]     # 4 processes compute, one reads ahead
    for name in sorted(os.listdir(tmp_path / "one")):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "four" / name).read_bytes(), name
    # more processes than read ahead: none reads ahead
    monkeypatch.setattr(extract, "_BAND_READ_AHEAD_MAX_PROCS", 3)
    pm.gextract_2d_to_npy("pa + rmax", 700, 50, tmp_path / "many", max_memory_gb=1e-4)
    assert calls == [5, 4]
    for name in sorted(os.listdir(tmp_path / "one")):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "many" / name).read_bytes(), name


def test_small_exports_run_in_one_process(tracks, tmp_path, monkeypatch):
    vtracks()
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 4)
    monkeypatch.setattr(extract, "_run_forked", lambda *a: pytest.fail("forked"))
    # 3 chromosomes of at most 50 bins: fewer than 50000 cells
    pm.gextract_2d_to_npy("pa", 10000, 40, tmp_path / "out", max_memory_gb=1e-5)


def test_a_failing_process_fails_the_export(tracks, tmp_path, monkeypatch):
    vtracks()
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 3)
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 0)
    real = extract._band_block

    def failing(expr, chrom, size, rows, first, last, *args):
        if chrom == "chr2" and first > 0:
            raise RuntimeError("block failed")
        return real(expr, chrom, size, rows, first, last, *args)

    monkeypatch.setattr(extract, "_band_block", failing)
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="block failed"):
        pm.gextract_2d_to_npy("pa", 1000, 10, out, max_memory_gb=1e-5)
    assert _names(out) == []        # no array, no metadata.json, no staging directory


def test_read_ahead_of_each_chromosome(tracks, tmp_path, monkeypatch):
    """Before the blocks of a chromosome, its files of the tracks the expression reads, virtual track
    sources included, are read ahead; not with PYMISHA_DISABLE_READAHEAD=1, nor for a chromosome of
    which less than a quarter of the rows is computed."""
    vtracks()
    order = []
    real_block, real_read = extract._band_block, extract._read_ahead
    monkeypatch.setattr(extract, "_band_block", lambda expr, chrom, *a: order.append(("block", chrom))
                        or real_block(expr, chrom, *a))
    monkeypatch.setattr(extract, "_read_ahead", lambda tasks, stop=None: order.append(("read", tasks))
                        or real_read(tasks, stop))
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    pm.gextract_2d_to_npy("pa + rmax + 1", 1000, 10, tmp_path / "out", max_memory_gb=1e-4)
    assert order.pop(0) == ("block", "chr1")    # the expression on one cell, before anything else
    reads = [tasks for what, tasks in order if what == "read"]
    assert len(reads) == 3
    for chrom, tasks in zip(["chr1", "chr2", "chrX"], reads, strict=True):
        files = {os.path.relpath(path, os.path.join(str(TESTDB_ROOT), "tracks")) for path, _, _ in tasks}
        wanted = {f"test/band_points.track/{chrom}-{chrom}"}
        if chrom == "chr1":
            wanted.add("test/band_rects.track/chr1-chr1")
        assert files == wanted
        assert sum(n for _, _, n in tasks) == sum(os.path.getsize(os.path.join(str(TESTDB_ROOT), "tracks", f))
                                                  for f in wanted)
        # read before the first block of the chromosome, after the blocks of the one before
        i = next(k for k, (what, x) in enumerate(order) if x is tasks)
        assert order[i + 1] == ("block", chrom) and all(x != chrom for what, x in order[:i] if what == "block")
    order.clear()
    monkeypatch.setenv("PYMISHA_DISABLE_READAHEAD", "1")
    pm.gextract_2d_to_npy("pa", 1000, 10, tmp_path / "off")
    assert not [x for x in order if x[0] == "read"]
    monkeypatch.delenv("PYMISHA_DISABLE_READAHEAD")
    order.clear()
    pm.gextract_2d_to_npy("pa", 1000, 10, tmp_path / "part",
                          intervals=pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 0], "end": [120000, 80000]}))
    assert [os.path.basename(t[0][0]) for what, t in order if what == "read"] == ["chr2-chr2"]


@pytest.mark.parametrize("reader", ["reads", "dies"])
def test_read_ahead_in_another_process(tracks, tmp_path, monkeypatch, reader):
    """With processes, another process reads ahead; the files are those of the export without it,
    and a reading process that dies does not fail the export."""
    vtracks()
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 3)
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 0)
    log = tmp_path / "reads.txt"
    real_read = extract._read_ahead

    def logged(tasks, stop=None):
        if reader == "dies":
            os.kill(os.getpid(), 9)
        with open(log, "a") as f:
            f.write(os.path.basename(tasks[0][0]) + "\n")
        real_read(tasks, stop)

    monkeypatch.setattr(extract, "_read_ahead", logged)
    pm.gextract_2d_to_npy("pa + rmax", 700, 25, tmp_path / "ahead", max_memory_gb=1e-4)
    if reader == "reads":
        assert log.read_text().split() == ["chr1-chr1", "chr2-chr2", "chrX-chrX"]
    monkeypatch.setenv("PYMISHA_DISABLE_READAHEAD", "1")
    pm.gextract_2d_to_npy("pa + rmax", 700, 25, tmp_path / "plain", max_memory_gb=1e-4)
    for name in sorted(os.listdir(tmp_path / "plain")):
        assert (tmp_path / "ahead" / name).read_bytes() == (tmp_path / "plain" / name).read_bytes(), name


def test_manifest(tracks, tmp_path):
    vtracks()
    out = tmp_path / "out"
    pm.gextract_2d_to_npy("pa * 2", 1000, 30, out, dtype="float64")
    arrays, meta = load(out)
    all_ = pm.gintervals_all()
    assert meta == {
        "format": "npy-band-v1",
        "expr": "pa * 2",
        "bin_size": 1000,
        "band": 30,
        "chromosomes": list(all_["chrom"]),
        "chrom_sizes": {c: int(e) for c, e in zip(all_["chrom"], all_["end"], strict=True)},
        "n_bins": {c: -(-int(e) // 1000) for c, e in zip(all_["chrom"], all_["end"], strict=True)},
        "dtype": "float64",
        "pymisha_version": pm.__version__,
        "groot": pm.gdb_info()["path"],
    }
    assert arrays["chr1"].dtype == np.float64
    np.testing.assert_array_equal(arrays["chr1"], reference("pa * 2", "chr1", 500000, 1000, 30))


def test_intervals_restrict_chromosomes_and_rows(tracks, tmp_path):
    vtracks()
    full, part = tmp_path / "full", tmp_path / "part"
    pm.gextract_2d_to_npy("pa", 1000, 20, full)
    # unsorted, overlapping, chr1 by its other name, edges inside bins
    intervs = pd.DataFrame({"chrom": ["2", "1", "1", "1"], "start": [0, 100500, 1000, 4000],
                            "end": [300000, 200000, 5001, 4500]})
    pm.gextract_2d_to_npy("pa", 1000, 20, part, intervals=intervs, max_memory_gb=1e-5)
    arrays, meta = load(part)
    assert meta["chromosomes"] == ["chr1", "chr2"] and list(meta["n_bins"]) == ["chr1", "chr2"]
    ref = load(full)[0]
    np.testing.assert_array_equal(arrays["chr2"], ref["chr2"])
    rows = np.zeros(500, bool)
    rows[100:200] = rows[1:6] = True
    np.testing.assert_array_equal(arrays["chr1"][rows], ref["chr1"][rows])
    assert np.isnan(arrays["chr1"][~rows]).all()
    pm.gintervals_save(intervs.iloc[[1]], "test_band_rows")
    try:
        pm.gextract_2d_to_npy("pa", 1000, 20, tmp_path / "named", intervals="test_band_rows")
        assert load(tmp_path / "named")[1]["chromosomes"] == ["chr1"]
    finally:
        pm.gintervals_rm("test_band_rows", force=True)


def test_errors(tracks, tmp_path):
    vtracks()
    pm.gvtrack_create("sampled", POINTS, func="sample")
    out = tmp_path / "out"
    for kwargs, err in [
        ({"expr": ["pa"]}, "one track expression"),
        ({"binsize": 0}, "binsize must be a positive integer"),
        ({"binsize": 10.5}, "binsize must be a positive integer"),
        ({"band": True}, "band must be a positive integer"),
        ({"band": 0}, "band must be a positive integer"),
        ({"dtype": "int32"}, "floating type"),
        ({"max_memory_gb": 0}, "max_memory_gb must be positive"),
        ({"expr": "np.nanmean(pa)"}, "gextract_2d_to_npy requires element-wise"),
        ({"expr": "sampled"}, "gextract_2d_to_npy does not support stochastic"),
        ({"intervals": pm.gintervals_2d("chr1", 0, 100, "chr1", 0, 100)}, "intervals must be 1D intervals"),
    ]:
        args = {"expr": "pa", "binsize": 1000, "band": 10, "path": out, **kwargs}
        with pytest.raises(ValueError, match=err):
            pm.gextract_2d_to_npy(**args)
    with pytest.raises(Exception, match="does not exist|1D track|not a 2D"):
        pm.gextract_2d_to_npy("dense_track", 1000, 10, out)
    assert not out.exists() or _names(out) == []


def test_existing_path_and_overwrite(tracks, tmp_path):
    vtracks()
    out = tmp_path / "out"
    pm.gextract_2d_to_npy("pa", 1000, 10, out)
    with pytest.raises(FileExistsError):
        pm.gextract_2d_to_npy("pa", 1000, 10, out)
    (out / "other.txt").write_text("kept")
    pm.gextract_2d_to_npy("pa * 3", 1000, 12, out, overwrite=True)
    arrays, meta = load(out)
    assert meta["expr"] == "pa * 3" and arrays["chr2"].shape == (300, 12)
    np.testing.assert_array_equal(arrays["chr2"], (3 * reference("pa", "chr2", 300000, 1000, 12)).astype(np.float32))
    assert (out / "other.txt").read_text() == "kept"
