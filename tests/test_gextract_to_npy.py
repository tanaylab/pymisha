"""Tests for gextract_to_npy: per-chromosome .npy arrays against plain gextract."""

import json

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

EXPRS = ["dense_track", "sparse_track", "dense_track * 2"]


@pytest.fixture(autouse=True)
def _no_progress(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)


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
    assert sorted(p.name for p in out.iterdir()) == sorted([f"{c}.npy" for c in sizes] + ["metadata.json"])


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
    assert sorted(p.name for p in out.iterdir()) == ["chr1.npy", "chr2.npy", "chrX.npy"]
    monkeypatch.undo()
    with pytest.raises(FileExistsError):
        pm.gextract_to_npy("dense_track", 100, out)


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


def test_zarr(tmp_path):
    zarr = pytest.importorskip("zarr")
    out = tmp_path / "out.zarr"
    pm.gextract_to_npy(EXPRS, 70, out, max_memory_gb=1e-5)
    root = zarr.open_group(str(out), mode="r")
    assert root.attrs["track_names"] == EXPRS and root.attrs["bin_size"] == 70
    for chrom in root.attrs["chromosomes"]:
        np.testing.assert_array_equal(root[chrom][:], reference(EXPRS, chrom, root.attrs["chrom_sizes"][chrom], 70))
    with pytest.raises(FileExistsError):
        pm.gextract_to_npy(EXPRS, 70, out)
