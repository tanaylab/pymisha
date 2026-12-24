"""Tests for gextract_to_npy: per-chromosome .npy arrays against plain gextract."""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

EXPRS = ["dense_track", "sparse_track", "dense_track * 2"]


@pytest.fixture(autouse=True)
def _no_progress(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)


def _names(out):
    """The files of an export; over NFS its lock file, removed while it is open, is a .nfs* for a moment"""
    return sorted(p.name for p in out.iterdir() if not p.name.startswith(".nfs"))


def reference(exprs, chrom, size, binsize):
    """gextract over the whole chromosome, as float32 rows ordered by start."""
    r = pm.gextract(exprs, pm.gintervals(chrom, 0, size), iterator=binsize).sort_values("start")
    assert len(r) == -(-size // binsize)
    return r.iloc[:, 3 : 3 + len(exprs)].to_numpy(dtype=np.float32)


def load(path):
    meta = json.loads((path / "metadata.json").read_text())
    return {c: np.load(path / f"{c}.npy", mmap_mode="r") for c in meta["chromosomes"]}, meta


# 70 does not divide the chromosome sizes: the last bin of each chromosome is partial.
# max_memory_gb=1e-5 forces several gextract calls per chromosome.
@pytest.mark.parametrize("binsize,max_memory_gb", [(50, 2), (70, 2), (70, 1e-5)])
def test_values_match_gextract(tmp_path, binsize, max_memory_gb):
    out = tmp_path / "out"
    assert pm.gextract_to_npy(EXPRS, binsize, out, max_memory_gb=max_memory_gb) == str(out)
    arrays, meta = load(out)
    sizes = dict(zip(pm.gintervals_all()["chrom"], pm.gintervals_all()["end"], strict=True))
    assert list(arrays) == list(sizes) == meta["chromosomes"]
    for chrom, size in sizes.items():
        a = arrays[chrom]
        assert a.dtype == np.float32 and a.shape == (-(-size // binsize), len(EXPRS))
        ref = reference(EXPRS, chrom, size, binsize)
        assert np.isnan(ref).any() and not np.isnan(ref).all()
        np.testing.assert_array_equal(a, ref)
    assert _names(out) == sorted([f"{c}.npy" for c in sizes] + ["metadata.json"])


def test_manifest(tmp_path):
    out = tmp_path / "out"
    pm.gextract_to_npy(["sparse_track", "dense_track"], 100, out, colnames=["s", "d"], dtype="float64")
    arrays, meta = load(out)
    all_ = pm.gintervals_all()
    assert meta == {
        "format": "npy-dir-v1",
        "track_names": ["s", "d"],
        "exprs": ["sparse_track", "dense_track"],
        "bin_size": 100,
        "chromosomes": list(all_["chrom"]),
        "chrom_sizes": {c: int(e) for c, e in zip(all_["chrom"], all_["end"], strict=True)},
        "n_bins": {c: -(-int(e) // 100) for c, e in zip(all_["chrom"], all_["end"], strict=True)},
        "dtype": "float64",
        "pymisha_version": pm.__version__,
        "groot": pm.gdb_info()["path"],
    }
    assert arrays["chr1"].dtype == np.float64
    # column order is the order of the expressions
    ref = pm.gextract(["sparse_track", "dense_track"], pm.gintervals("chr1", 0, 500000), iterator=100)
    np.testing.assert_array_equal(arrays["chr1"], ref.sort_values("start").iloc[:, 3:5].to_numpy())


def test_intervals_restrict_chromosomes_and_bins(tmp_path):
    out = tmp_path / "out"
    # unsorted, chr1 by its other name, edges off the 70 bp grid
    intervs = pd.DataFrame({"chrom": ["2", "1", "1"], "start": [0, 100040, 1000], "end": [300000, 200000, 5005]})
    pm.gextract_to_npy("dense_track", 70, out, intervals=intervs, max_memory_gb=1e-5)
    arrays, meta = load(out)
    assert meta["chromosomes"] == ["chr1", "chr2"]
    np.testing.assert_array_equal(arrays["chr2"], reference(["dense_track"], "chr2", 300000, 70))
    a = arrays["chr1"]
    assert a.shape == (-(-500000 // 70), 1)
    r = pm.gextract("dense_track", intervs.iloc[1:], iterator=70)
    assert (r["end"] - r["start"] != 70).sum() == 4  # edges off the grid are partial bins
    rows = r["start"].to_numpy() // 70
    np.testing.assert_array_equal(a[rows, 0], r["dense_track"].to_numpy(dtype=np.float32))
    assert not np.isnan(a[rows, 0]).all()
    outside = np.ones(len(a), dtype=bool)
    outside[rows] = False
    assert outside.any() and np.isnan(a[outside]).all()


@pytest.mark.parametrize("suffix", ["", ".zarr"])
def test_distinct_scope_pieces_in_one_bin_raise_before_writing(tmp_path, suffix):
    out = tmp_path / f"out{suffix}"
    intervals = pd.DataFrame({"chrom": ["1", "chr1"], "start": [70, 1], "end": [80, 10]})
    with pytest.raises(ValueError, match="same bin on chr1 at 0"):
        pm.gextract_to_npy("START", 100, out, intervals=intervals)
    assert not out.exists()


@pytest.mark.parametrize("expr", ["np.nanmean(dense_track)", "np.add.accumulate(dense_track)", "dense_track[0]"])
def test_batch_dependent_expressions_raise_before_writing(tmp_path, expr):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="requires element-wise expressions"):
        pm.gextract_to_npy(expr, 100, out, max_memory_gb=1e-7)
    assert not out.exists()


def test_stochastic_vtrack_raises_before_export(tmp_path):
    out = tmp_path / "out"
    with pm.gwith_vtracks():
        pm.gvtrack_create("pick", "dense_track", "sample.pos.abs")
        with pytest.raises(ValueError, match="stochastic virtual track 'pick'"):
            pm.gextract_to_npy("pick + 1", 500, out)
    assert not out.exists()


def test_export_reserves_destination_before_opening_arrays(tmp_path, monkeypatch):
    out = tmp_path / "out"
    scope = pm.gintervals("chr1", 0, 1000)
    open_memmap = np.lib.format.open_memmap

    def try_competing_export(*args, **kwargs):
        monkeypatch.setattr(np.lib.format, "open_memmap", open_memmap)
        with pytest.raises(BlockingIOError, match="publication is already in progress"):
            pm.gextract_to_npy("2", 100, out, intervals=scope)
        return open_memmap(*args, **kwargs)

    monkeypatch.setattr(np.lib.format, "open_memmap", try_competing_export)
    pm.gextract_to_npy("1", 100, out, intervals=scope)
    arrays, meta = load(out)
    assert meta["exprs"] == ["1"] and arrays["chr1"][0, 0] == 1


def test_elementwise_expressions_match_across_chunks(tmp_path):
    out = tmp_path / "out"
    scope = pm.gintervals("chr1", 0, 1000)
    scale = 2.0
    expr = "np.where(dense_track > 0, np.sqrt(dense_track) * scale, 0)"
    expected = pm.gextract(expr, scope, iterator=50).iloc[:, 3].to_numpy(dtype=np.float32)
    pm.gextract_to_npy(expr, 50, out, intervals=scope, max_memory_gb=1e-7)
    np.testing.assert_array_equal(np.load(out / "chr1.npy")[:len(expected), 0], expected)


@pytest.mark.parametrize(("start", "end", "message"), [
    (-10, 20, "start coordinate must be greater or equal than zero"),
    (30, 20, "start coordinate must be lesser than end coordinate"),
    (500005, 500010, "end coordinate exceeds chromosome boundaries"),
    (0, np.nan, "Invalid format of interval"),
])
def test_bad_scope_coordinates_raise_before_writing(tmp_path, start, end, message):
    out = tmp_path / "out"
    intervals = pd.DataFrame({"chrom": ["chr1"], "start": [start], "end": [end]})
    with pytest.raises(pm.error, match=message):
        pm.gextract_to_npy("START", 100, out, intervals=intervals)
    assert not out.exists()


def test_overwrite(tmp_path):
    out = tmp_path / "out"
    pm.gextract_to_npy("dense_track", 100, out)
    with pytest.raises(FileExistsError):
        pm.gextract_to_npy("sparse_track", 100, out)
    assert load(out)[1]["track_names"] == ["dense_track"]
    pm.gextract_to_npy("sparse_track", 1000, out, intervals=pm.gintervals("chr2"), overwrite=True)
    arrays, meta = load(out)
    assert meta["track_names"] == ["sparse_track"] and meta["chromosomes"] == ["chr2"]
    np.testing.assert_array_equal(arrays["chr2"], reference(["sparse_track"], "chr2", 300000, 1000))
    # an empty directory is not a previous output
    (tmp_path / "empty").mkdir()
    pm.gextract_to_npy("dense_track", 100, tmp_path / "empty")


def test_export_to_writable_destination_in_readonly_parent(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    tmp_path.chmod(0o555)
    try:
        pm.gextract_to_npy("1", 100, out, intervals=pm.gintervals("chr1", 0, 100))
        assert np.load(out / "chr1.npy")[0, 0] == 1
    finally:
        tmp_path.chmod(0o700)


def test_unsafe_contig_name_rejected_before_export(tmp_path):
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr/a\nACGTACGT\n")
    (tmp_path / "genome.fa.fai").write_text("chr/a\t8\t7\t8\t9\n")
    pm.gsetroot(fasta)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="cannot be used as an export filename"):
        pm.gextract_to_npy("1", 2, out)
    assert not out.exists()


def test_interrupted_run_leaves_no_manifest(tmp_path, monkeypatch):
    out = tmp_path / "out"
    pm.gextract_to_npy("dense_track", 100, out)
    real, calls = pm.extract.gextract, []

    def failing(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:  # chr1 is complete, chr2 is being filled
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(pm.extract, "gextract", failing)
    with pytest.raises(KeyboardInterrupt):
        pm.gextract_to_npy("dense_track", 100, out, overwrite=True)
    # the old manifest is gone, and no half-written file has a chromosome's name
    assert _names(out) == ["chr1.npy", "chr2.npy", "chrX.npy"]
    monkeypatch.undo()
    with pytest.raises(FileExistsError):
        pm.gextract_to_npy("dense_track", 100, out)


@pytest.mark.skipif(not os.path.exists("/proc/self/maps"), reason="needs /proc")
def test_interrupted_run_unmaps_its_file_before_deleting_it(tmp_path, monkeypatch):
    """Over NFS a deleted file that is still mapped stays as .nfs*, and the directory cannot be removed."""
    mapped = []

    class Staging(tempfile.TemporaryDirectory):
        def cleanup(self):
            with open("/proc/self/maps") as f:
                mapped.append([line for line in f if self.name in line])
            super().cleanup()

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(pm.extract.tempfile, "TemporaryDirectory", Staging)
    monkeypatch.setattr(pm.extract, "gextract", interrupted)
    with pytest.raises(KeyboardInterrupt):
        pm.gextract_to_npy("dense_track", 100, tmp_path / "out")
    assert mapped == [[]]


def test_bad_arguments(tmp_path):
    for kwargs, match in [
        ({"binsize": 0}, "binsize"),
        ({"binsize": 2.5}, "binsize"),
        ({"dtype": "int32"}, "dtype"),
        ({"colnames": ["a", "b"]}, "column names"),
        ({"max_memory_gb": 0}, "max_memory_gb"),
    ]:
        args = {"expr": "dense_track", "binsize": 100, "path": tmp_path / "out", **kwargs}
        with pytest.raises(ValueError, match=match):
            pm.gextract_to_npy(**args)
    with pytest.raises(ValueError, match="1D intervals"):
        pm.gextract_to_npy("dense_track", 100, tmp_path / "out", intervals=pm.gintervals_2d("chr1", 0, 9, "chr1", 0, 9))
    assert not (tmp_path / "out").exists()


def test_zarr(tmp_path, monkeypatch):
    zarr = pytest.importorskip("zarr")
    out = tmp_path / "out.zarr"
    pm.gextract_to_npy(EXPRS, 70, out, max_memory_gb=1e-5)
    root = zarr.open_group(str(out), mode="r")
    assert root.attrs["track_names"] == EXPRS and root.attrs["bin_size"] == 70
    for chrom in root.attrs["chromosomes"]:
        np.testing.assert_array_equal(root[chrom][:], reference(EXPRS, chrom, root.attrs["chrom_sizes"][chrom], 70))
    with pytest.raises(FileExistsError):
        pm.gextract_to_npy(EXPRS, 70, out)
    open_group = zarr.open_group

    def check_live_lock(*args, **kwargs):
        assert (out / ".pymisha-export.lock").exists()
        return open_group(*args, **kwargs)

    monkeypatch.setattr(zarr, "open_group", check_live_lock)
    pm.gextract_to_npy("1", 100, out, intervals=pm.gintervals("chr1", 0, 100), overwrite=True)
    assert not (out / ".pymisha-export.lock").exists()
    root = open_group(str(out), mode="r")
    assert root.attrs["exprs"] == ["1"] and root["chr1"][0, 0] == 1


def test_export_refuses_symlink_lock(tmp_path):
    target = tmp_path / "keep"
    target.write_text("keep")
    lock = tmp_path / ".pymisha-export.lock"
    lock.symlink_to(target)
    with pytest.raises(OSError):
        pm.gextract_to_npy("dense_track", 100, tmp_path, overwrite=True)
    assert target.read_text() == "keep"
    assert lock.is_symlink()


def test_export_ignores_preexisting_temp_symlinks(tmp_path):
    target = tmp_path / "keep"
    target.write_text("keep")
    for name in ("chr1.npy.tmp", "metadata.json.tmp"):
        (tmp_path / name).symlink_to(target)
    pm.gextract_to_npy("dense_track", 100, tmp_path, overwrite=True)
    assert target.read_text() == "keep"
    assert load(tmp_path)[0]["chr1"].shape == (5000, 1)
