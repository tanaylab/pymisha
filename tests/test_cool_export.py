"""gtrack_2d_export_cool: every pixel against gextract of a weighted.sum virtual track at the same bin
size (the upper triangle by band=(-L, 1) on a chromosome with itself), against a binning of the source
contacts in numpy, and the layout of the cooler format (read here with h5py, as the cooler package
reads it)."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _shared
from pymisha import cool as pm_cool

SEED = 60427
TRACKS = ("test.cool_a", "test.cool_b", "test.cool_c")


def _h5py():
    return pytest.importorskip("h5py")


def _contacts(rng, sizes, n, values):
    """Random contacts on every chromosome pair, mostly short-range cis, a few on the diagonal and at
    the chromosome ends."""
    names = np.array(sizes.index)
    c1 = rng.choice(names, n)
    c2 = np.where(rng.random(n) < 0.6, c1, rng.choice(names, n))
    x = np.array([rng.integers(0, sizes[c]) for c in c1])
    near = np.clip(x + rng.integers(-30000, 30000, n), 0, None)
    y = np.array([min(near[i], sizes[c2[i]] - 1) if c2[i] == c1[i] else rng.integers(0, sizes[c2[i]])
                  for i in range(n)])
    k = n // 20
    y[:k] = np.where(c1[:k] == c2[:k], x[:k], y[:k])
    x[k:2 * k] = [sizes[c] - 1 for c in c1[k:2 * k]]
    y[k:2 * k] = [sizes[c] - 1 - rng.integers(0, 5) for c in c2[k:2 * k]]
    return pd.DataFrame({"chrom1": c1, "start1": x, "end1": x + 1, "chrom2": c2, "start2": y, "end2": y + 1,
                         "value": values(n)})


def _make(name, df, tmp, contacts=True):
    f = tmp / f"{name}.tsv"
    df.to_csv(f, sep="\t", index=False, na_rep="nan")
    if pm.gtrack_exists(name):
        pm.gtrack_rm(name, force=True)
    if contacts:
        pm.gtrack_2d_import_contacts(name, "x", str(f))
    else:
        pm.gtrack_2d_import(name, "x", str(f))


@pytest.fixture(scope="module")
def tracks(tmp_path_factory):
    rng = np.random.default_rng(SEED)
    tmp = tmp_path_factory.mktemp("cool")
    sizes = pm.gintervals_all().set_index("chrom")["end"]
    # whole values (contacts), values with fractions, and a track of gtrack_2d_import, not mirrored:
    # points on both sides of the diagonal and of the chromosome pairs, some of them NaN
    a = _contacts(rng, sizes, 3000, lambda n: rng.integers(1, 4, n))
    _make(TRACKS[0], a, tmp)
    _make(TRACKS[1], _contacts(rng, sizes, 2000, lambda n: rng.random(n).round(3) * 10 - 2), tmp)
    c = _contacts(rng, sizes, 500, lambda n: np.where(rng.random(n) < 0.1, np.nan,
                                                       rng.integers(1, 5, n).astype(float)))
    _make(TRACKS[2], c.drop_duplicates(["chrom1", "start1", "chrom2", "start2"]), tmp, contacts=False)
    yield {"tracks": TRACKS, "contacts_a": a}
    for name in TRACKS:
        if pm.gtrack_exists(name):
            pm.gtrack_rm(name, force=True)
    pm.gvtrack_clear()


def _reference(tracks, binsize):
    """The pixels of the upper triangle at *binsize*: gextract of weighted.sum vtracks, summed over the
    tracks, a pixel kept when one of them is not NaN."""
    genome = pm.gintervals_all()
    chroms, lengths = list(genome["chrom"]), genome["end"].to_numpy()
    offsets = np.concatenate([[0], np.cumsum(-(-lengths // binsize))])
    vts = []
    for i, track in enumerate(tracks):
        pm.gvtrack_create(f"cool_ws{i}", track, "weighted.sum")
        vts.append(f"cool_ws{i}")
    parts = []
    for i, c1 in enumerate(chroms):
        for j in range(i, len(chroms)):
            scope = pm.gintervals_2d(c1, 0, int(lengths[i]), chroms[j], 0, int(lengths[j]))
            band = (-int(lengths[i] + lengths[j]), 1) if i == j else None
            r = pm.gextract(vts, intervals=scope, iterator=(binsize, binsize), band=band, progress=False)
            if r is None:
                continue
            vals = r[vts].to_numpy(dtype=float)
            keep = ~np.isnan(vals).all(axis=1)
            parts.append(pd.DataFrame({"bin1_id": offsets[i] + r["start1"].to_numpy()[keep] // binsize,
                                       "bin2_id": offsets[j] + r["start2"].to_numpy()[keep] // binsize,
                                       "count": np.nansum(vals[keep], axis=1)}))
    for vt in vts:
        pm.gvtrack_rm(vt)
    return pd.concat(parts, ignore_index=True).sort_values(["bin1_id", "bin2_id"], ignore_index=True)


def _pixels(group):
    p = group["pixels"]
    return pd.DataFrame({"bin1_id": p["bin1_id"][:], "bin2_id": p["bin2_id"][:], "count": p["count"][:]})


def _assert_matches(group, ref, rtol=1e-9):
    px = _pixels(group)
    assert np.array_equal(px["bin1_id"], ref["bin1_id"])
    assert np.array_equal(px["bin2_id"], ref["bin2_id"])
    if px["count"].dtype.kind == "i":
        assert np.array_equal(px["count"], ref["count"])
    else:
        np.testing.assert_allclose(px["count"], ref["count"], rtol=rtol, atol=1e-9)


def _assert_cooler(group, binsize, tracks):
    """The tables, indexes and attributes of a cooler group, as the cooler package writes them."""
    h5py = _h5py()
    genome = pm.gintervals_all()
    lengths = genome["end"].to_numpy()
    nbins = -(-lengths // binsize)
    assert [n.decode() for n in group["chroms/name"][:]] == list(genome["chrom"])
    assert np.array_equal(group["chroms/length"][:], lengths) and group["chroms/length"].dtype == np.int32
    chrom = group["bins/chrom"]
    assert h5py.check_enum_dtype(chrom.dtype) == {c: i for i, c in enumerate(genome["chrom"])}
    assert np.array_equal(chrom[:], np.repeat(np.arange(len(lengths)), nbins))
    starts = np.concatenate([np.arange(n) * binsize for n in nbins])
    assert np.array_equal(group["bins/start"][:], starts) and group["bins/start"].dtype == np.int32
    assert np.array_equal(group["bins/end"][:], np.minimum(starts + binsize, np.repeat(lengths, nbins)))
    offsets = np.concatenate([[0], np.cumsum(nbins)])
    assert np.array_equal(group["indexes/chrom_offset"][:], offsets)
    bin1 = group["pixels/bin1_id"][:]
    bin2 = group["pixels/bin2_id"][:]
    assert np.array_equal(group["indexes/bin1_offset"][:], np.searchsorted(bin1, np.arange(offsets[-1] + 1)))
    assert (bin1 <= bin2).all() and (np.diff(bin1 * offsets[-1] + bin2) > 0).all()
    assert bin1.dtype == np.int64 and bin2.dtype == np.int64
    for name in ("pixels/bin1_id", "pixels/count", "bins/start", "indexes/bin1_offset"):
        assert group[name].compression == "gzip" and group[name].shuffle
    attrs = dict(group.attrs)
    assert attrs["format"] == "HDF5::Cooler" and attrs["format-version"] == 3
    assert attrs["bin-type"] == "fixed" and attrs["bin-size"] == binsize
    assert attrs["storage-mode"] == "symmetric-upper"
    assert attrs["nbins"] == offsets[-1] and attrs["nchroms"] == len(lengths) and attrs["nnz"] == len(bin1)
    assert attrs["sum"] == pytest.approx(group["pixels/count"][:].sum())
    assert json.loads(attrs["metadata"]) == {"tracks": list(tracks)}
    assert attrs["generated-by"].startswith("pymisha-")


def test_cool_pixels_match_weighted_sum(tracks, tmp_path):
    h5py = _h5py()
    for names in ([TRACKS[0]], [TRACKS[1]], [TRACKS[2]], list(TRACKS)):
        for binsize in (1000, 7000, 50000):
            f = tmp_path / f"{len(names)}_{names[0]}_{binsize}.cool"
            pm.gtrack_2d_export_cool(names, str(f), binsize)
            with h5py.File(f, "r") as h5:
                _assert_matches(h5, _reference(names, binsize))
                _assert_cooler(h5, binsize, names)


def _func_reference(tracks, binsize, func):
    """As _reference for another function, the points of the tracks taken as one track's: from gextract of
    the 2D virtual tracks of each track. The values of several tracks must be positive for "avg"."""
    genome = pm.gintervals_all()
    chroms, lengths = list(genome["chrom"]), genome["end"].to_numpy()
    offsets = np.concatenate([[0], np.cumsum(-(-lengths // binsize))])
    # one track: the function itself; several: what their values combine to
    per_track = [func] if len(tracks) == 1 else ["weighted.sum", "avg"] if func == "avg" else [func]
    cols = [(t, f, f"cool_f{i}_{f}") for i, t in enumerate(tracks) for f in per_track]
    for t, f, name in cols:
        pm.gvtrack_create(name, t, f)
    for i, t in enumerate(tracks):
        pm.gvtrack_create(f"cool_f{i}_n", t, "area")
    counts = [f"cool_f{i}_n" for i in range(len(tracks))]
    names = [name for _, _, name in cols] + counts
    parts = []
    for i, c1 in enumerate(chroms):
        for j in range(i, len(chroms)):
            scope = pm.gintervals_2d(c1, 0, int(lengths[i]), chroms[j], 0, int(lengths[j]))
            band = (-int(lengths[i] + lengths[j]), 1) if i == j else None
            r = pm.gextract(names, intervals=scope, iterator=(binsize, binsize), band=band, progress=False)
            if r is None:
                continue
            v = {f: np.stack([r[n].to_numpy(dtype=float) for _, g, n in cols if g == f]) for f in per_track}
            if func in ("area", "size", "exists"):
                val = v[func].max(axis=0) if func == "exists" else v[func].sum(axis=0)
                keep = r[counts].to_numpy().sum(axis=1) > 0
            else:
                keep = ~np.isnan(next(iter(v.values()))).all(axis=0)
                val = np.full(len(r), np.nan)
                if len(tracks) == 1:
                    val = v[func][0]
                elif func == "avg":     # the number of points with a value is the sum over the mean
                    n = np.round(v["weighted.sum"][:, keep] / v["avg"][:, keep])
                    val[keep] = np.nansum(v["weighted.sum"][:, keep], axis=0) / np.nansum(n, axis=0)
                else:
                    pool = {"weighted.sum": np.nansum, "min": np.nanmin, "max": np.nanmax}[func]
                    val[keep] = pool(v[func][:, keep], axis=0)
            parts.append(pd.DataFrame({"bin1_id": offsets[i] + r["start1"].to_numpy()[keep] // binsize,
                                       "bin2_id": offsets[j] + r["start2"].to_numpy()[keep] // binsize,
                                       "count": val[keep]}))
    pm.gvtrack_clear()
    return pd.concat(parts, ignore_index=True).sort_values(["bin1_id", "bin2_id"], ignore_index=True)


@pytest.mark.parametrize("func", ["weighted.sum", "area", "size", "exists", "avg", "min", "max"])
def test_func_is_that_of_the_virtual_track(tracks, tmp_path, monkeypatch, func):
    """Each pixel of each resolution is the value of a 2D virtual track of the function over its
    rectangle, whatever the strips the points are read in; the points of several tracks are pooled."""
    h5py = _h5py()
    sizes = [1000, 3000, 7000, 21000, 100000]
    whole = {"weighted.sum", "min", "max"}      # whole when the values are
    for names in ([TRACKS[0]], [TRACKS[1]], [TRACKS[2]], [TRACKS[0], TRACKS[2]]):
        f = tmp_path / f"{func}_{len(names)}_{names[0]}.mcool"
        with monkeypatch.context() as mp:
            mp.setattr(pm_cool, "_STRIP_POINTS", 300)
            pm.gtrack_2d_export_cool(names, str(f), sizes, func=func)
        with h5py.File(f, "r") as h5:
            for binsize in sizes:
                group = h5[f"resolutions/{binsize}"]
                # the avg of a virtual track is rounded to float, the export's is not
                _assert_matches(group, _func_reference(names, binsize, func), 1e-6 if func == "avg" else 1e-9)
                integral = func in ("area", "size", "exists") or (func in whole and TRACKS[1] not in names)
                assert group["pixels/count"].dtype == (np.int32 if integral else np.float64)
                assert group.attrs["sum"] == pytest.approx(group["pixels/count"][:].sum())
                want = {"tracks": names} if func == "weighted.sum" else {"tracks": names, "func": func}
                assert json.loads(group.attrs["metadata"]) == want


def test_func_of_a_coarser_resolution_is_of_its_points(tmp_path):
    """The mean of a coarser pixel is that of its points, not of the finer pixels; a pixel whose only
    point is NaN is written by the functions that count points."""
    h5py = _h5py()
    df = pd.DataFrame({"chrom1": "chr1", "start1": [100, 200, 300, 1500, 5100], "chrom2": "chr1",
                       "start2": [500, 600, 700, 1800, 5200], "value": [1.0, 1.0, 1.0, 9.0, np.nan]})
    df["end1"], df["end2"] = df["start1"] + 1, df["start2"] + 1
    df = df[["chrom1", "start1", "end1", "chrom2", "start2", "end2", "value"]]
    name = "test.cool_func"
    want = {"avg": ([1, 9], [3]), "weighted.sum": ([3, 9], [12]), "min": ([1, 9], [1]), "max": ([1, 9], [9]),
            "area": ([3, 1, 1], [4, 1]), "size": ([3, 1, 1], [4, 1]), "exists": ([1, 1, 1], [1, 1])}
    try:
        _make(name, df, tmp_path, contacts=False)
        for func, (fine, coarse) in want.items():
            pm.gtrack_2d_export_cool(name, str(tmp_path / "f.mcool"), [1000, 2000], func=func)
            with h5py.File(tmp_path / "f.mcool", "r") as h5:
                assert h5["resolutions/1000/pixels/count"][:].tolist() == fine, func
                assert h5["resolutions/2000/pixels/count"][:].tolist() == coarse, func
    finally:
        pm.gtrack_rm(name, force=True)


def test_mcool_resolutions(tracks, tmp_path):
    h5py = _h5py()
    sizes = [1000, 2000, 5000, 10000, 50000]
    f = tmp_path / "all.mcool"
    pm.gtrack_2d_export_cool(list(TRACKS), str(f), [50000, 1000, 10000, 2000, 5000, 1000])
    with h5py.File(f, "r") as h5:
        assert h5.attrs["format"] == "HDF5::MCOOL" and h5.attrs["format-version"] == 2
        assert h5.attrs["bin-type"] == "fixed"
        assert sorted(h5["resolutions"], key=int) == [str(s) for s in sizes]
        assert set(h5) == {"resolutions"}
        for binsize in sizes:
            group = h5[f"resolutions/{binsize}"]
            _assert_matches(group, _reference(list(TRACKS), binsize))
            _assert_cooler(group, binsize, list(TRACKS))
            # the same pixels as a single .cool at that bin size
            one = tmp_path / f"one_{binsize}.cool"
            pm.gtrack_2d_export_cool(list(TRACKS), str(one), binsize)
            with h5py.File(one, "r") as h5one:
                assert _pixels(h5one).equals(_pixels(group))


def test_strips_do_not_change_the_file(tracks, tmp_path, monkeypatch):
    """Strips of a few points, rows of a coarser resolution cut between them, give the same pixels."""
    h5py = _h5py()
    sizes = [1000, 3000, 7000, 21000, 100000]
    pm.gtrack_2d_export_cool(list(TRACKS), str(tmp_path / "default.mcool"), sizes)
    monkeypatch.setattr(pm_cool, "_STRIP_POINTS", 40)
    pm.gtrack_2d_export_cool(list(TRACKS), str(tmp_path / "small.mcool"), sizes)
    with h5py.File(tmp_path / "default.mcool", "r") as a, h5py.File(tmp_path / "small.mcool", "r") as b:
        for binsize in sizes:
            pa, pb = _pixels(a[f"resolutions/{binsize}"]), _pixels(b[f"resolutions/{binsize}"])
            assert len(pa) and pa.equals(pb)
            for name in ("indexes/bin1_offset", "indexes/chrom_offset", "bins/start"):
                assert np.array_equal(a[f"resolutions/{binsize}/{name}"][:], b[f"resolutions/{binsize}/{name}"][:])


def test_strip_is_narrowed_to_its_points(tracks):
    """A strip that holds more points than asked for is narrowed, a half of its rows at a time, and
    the strips that are read give the pixels of the whole chromosome."""
    genome = pm.gintervals_all()
    lengths = genome["end"].to_numpy(dtype=np.int64)
    binsize = 1000
    offsets = np.concatenate([[0], np.cumsum(-(-lengths // binsize))])
    names = [TRACKS[0]] * len(lengths)
    reader, num_objs = _shared._pymisha.pm_track_2d_cool_open(
        names, 0, list(range(len(lengths))), [int(o) for o in offsets[:-1]], binsize, 0, False)
    assert num_objs > 100
    length = int(lengths[0])
    read = _shared._pymisha.pm_track_2d_cool_read
    whole = read(reader, 0, length, "sum", False, False)
    assert whole[6] == length and whole[5] > 100
    assert read(reader, 0, length, "sum", False, False, int(whole[5]))[6] == length
    parts, x0, widths = [], 0, set()
    while x0 < length:
        part = read(reader, x0, length, "sum", False, False, 50)
        assert x0 < part[6] <= length and (part[5] <= 50 or part[6] - x0 <= binsize)
        widths.add(part[6] - x0)
        parts.append(part)
        x0 = part[6]
    assert len(parts) > 3 and len(widths) > 1
    for k in range(3):
        assert np.array_equal(np.concatenate([part[k] for part in parts]), whole[k])


def test_contacts_are_counted_once(tracks, tmp_path):
    """A contact, stored twice by gtrack_2d_import_contacts, is counted once, at its upper-triangle
    pixel: the pixels are those of binning the source contacts, as cooler cload pairs bins them."""
    h5py = _h5py()
    src = tracks["contacts_a"]
    genome = pm.gintervals_all()
    order = {c: i for i, c in enumerate(genome["chrom"])}
    binsize = 5000
    offsets = np.concatenate([[0], np.cumsum(-(-genome["end"].to_numpy() // binsize))])
    i1, i2 = src["chrom1"].map(order).to_numpy(), src["chrom2"].map(order).to_numpy()
    p1, p2 = src["start1"].to_numpy(), src["start2"].to_numpy()
    flip = (i1 > i2) | ((i1 == i2) & (p1 > p2))
    i1, i2, p1, p2 = np.where(flip, i2, i1), np.where(flip, i1, i2), np.where(flip, p2, p1), np.where(flip, p1, p2)
    want = (pd.DataFrame({"bin1_id": offsets[i1] + p1 // binsize, "bin2_id": offsets[i2] + p2 // binsize,
                          "count": src["value"].to_numpy()})
            .groupby(["bin1_id", "bin2_id"], as_index=False)["count"].sum())
    f = tmp_path / "a.cool"
    pm.gtrack_2d_export_cool(TRACKS[0], str(f), binsize)
    with h5py.File(f, "r") as h5:
        got = _pixels(h5)
        assert np.array_equal(got[["bin1_id", "bin2_id"]].to_numpy(), want[["bin1_id", "bin2_id"]].to_numpy())
        assert np.array_equal(got["count"], want["count"])
        assert h5.attrs["sum"] == src["value"].sum()


def test_points_below_the_diagonal_and_nan_are_not_read(tmp_path):
    h5py = _h5py()
    rows = [("chr1", 100, "chr1", 5000, 1.0),        # upper triangle: pixel (0, 5)
            ("chr1", 5000, "chr1", 100, 10.0),       # below the diagonal: not read
            ("chr1", 300, "chr1", 300, 100.0),       # on the diagonal: pixel (0, 0)
            ("chr1", 700, "chr1", 200, 20.0),        # below the diagonal in a diagonal pixel: not read
            ("chr1", 900, "chr2", 2500, 10000.0),    # chr1 with chr2: pixel (0, 500 + 2)
            ("chr2", 2500, "chr1", 900, 1000.0),     # chr2 with chr1: not read
            ("chr1", 1500, "chr1", 1600, np.nan)]    # NaN: no pixel (1, 1)
    df = pd.DataFrame(rows, columns=["chrom1", "start1", "chrom2", "start2", "value"])
    df["end1"], df["end2"] = df["start1"] + 1, df["start2"] + 1
    df = df[["chrom1", "start1", "end1", "chrom2", "start2", "end2", "value"]]
    name = "test.cool_rule"
    try:
        _make(name, df, tmp_path, contacts=False)
        pm.gtrack_2d_export_cool(name, str(tmp_path / "rule.cool"), 1000)
        with h5py.File(tmp_path / "rule.cool", "r") as h5:
            got = _pixels(h5)
        assert got.values.tolist() == [[0, 0, 100], [0, 5, 1], [0, 502, 10000]]
    finally:
        pm.gtrack_rm(name, force=True)


def test_count_dtype(tmp_path):
    """Whole values: int32, int64 once a count is over 2^31 - 1; values with a fraction: float64."""
    h5py = _h5py()
    name = "test.cool_dtype"
    for values, dtype in (([3, 4], np.int32), ([1.5e9, 1.5e9], np.int64), ([1, 0.25], np.float64),
                          ([-2, 2], np.int32)):
        df = pd.DataFrame({"chrom1": "chr1", "start1": [100, 200], "end1": [101, 201], "chrom2": "chr1",
                           "start2": [300, 400], "end2": [301, 401], "value": values})
        try:
            _make(name, df, tmp_path)
            pm.gtrack_2d_export_cool(name, str(tmp_path / "d.mcool"), [1000, 2000])
            with h5py.File(tmp_path / "d.mcool", "r") as h5:
                for res in ("1000", "2000"):
                    count = h5[f"resolutions/{res}/pixels/count"]
                    assert count.dtype == dtype
                    assert count[:].tolist() == [sum(values)]
                    assert h5[f"resolutions/{res}"].attrs["sum"] == sum(values)
        finally:
            pm.gtrack_rm(name, force=True)


def test_no_points_warns(tmp_path):
    h5py = _h5py()
    name = "test.cool_lower"
    df = pd.DataFrame({"chrom1": "chr1", "start1": [5000], "end1": [5001], "chrom2": "chr1",
                       "start2": [100], "end2": [101], "value": [1.0]})
    try:
        _make(name, df, tmp_path, contacts=False)
        with pytest.warns(UserWarning, match="no points"):
            pm.gtrack_2d_export_cool(name, str(tmp_path / "e.cool"), 1000)
        with h5py.File(tmp_path / "e.cool", "r") as h5:
            assert h5.attrs["nnz"] == 0 and len(h5["pixels/count"]) == 0
            assert not h5["indexes/bin1_offset"][:].any()
            assert h5["pixels/count"].dtype == np.int32
    finally:
        pm.gtrack_rm(name, force=True)


def test_arguments(tracks, tmp_path):
    _h5py()
    f = str(tmp_path / "x.cool")
    with pytest.raises(ValueError, match="points tracks"):
        pm.gtrack_2d_export_cool("rects_track", f, 1000)
    with pytest.raises(ValueError, match="points tracks"):
        pm.gtrack_2d_export_cool("dense_track", f, 1000)
    with pytest.raises(ValueError, match="does not exist"):
        pm.gtrack_2d_export_cool("no_such_track", f, 1000)
    with pytest.raises(ValueError, match="track name"):
        pm.gtrack_2d_export_cool([], f, 1000)
    for bad in (0, -5, 1.5, 1000.0, True, "1000", [], [1000, None]):
        with pytest.raises(ValueError, match="binsize"):
            pm.gtrack_2d_export_cool(TRACKS[0], f, bad)
    with pytest.raises(ValueError, match="mcool"):
        pm.gtrack_2d_export_cool(TRACKS[0], f, [1000, 2000])
    with pytest.raises(ValueError, match="multiple of the smallest"):
        pm.gtrack_2d_export_cool(TRACKS[0], str(tmp_path / "x.mcool"), [1000, 2500])
    for bad in ("sum", "first", "sample", "global.percentile", None, 1):
        with pytest.raises(ValueError, match="func must be one of weighted.sum, area"):
            pm.gtrack_2d_export_cool(TRACKS[0], f, 1000, func=bad)
    with pytest.raises(FileNotFoundError):
        pm.gtrack_2d_export_cool(TRACKS[0], str(tmp_path / "no" / "x.cool"), 1000)
    with pytest.raises(IsADirectoryError):
        pm.gtrack_2d_export_cool(TRACKS[0], str(tmp_path), 1000)
    with pytest.raises(TypeError):
        pm.gtrack_2d_export_cool(TRACKS[0], 5, 1000)
    # a path object, one bin size in a list, an .mcool of one bin size
    pm.gtrack_2d_export_cool(TRACKS[0], tmp_path / "p.cool", [1000])
    pm.gtrack_2d_export_cool(TRACKS[0], tmp_path / "p.mcool", 1000)
    assert os.path.getsize(tmp_path / "p.cool") > 0 and os.path.getsize(tmp_path / "p.mcool") > 0


def test_failed_export_leaves_the_file(tracks, tmp_path, monkeypatch):
    _h5py()
    f = tmp_path / "keep.cool"
    f.write_bytes(b"old")
    calls = {"n": 0}
    read = _shared._pymisha.pm_track_2d_cool_read

    def failing(*args):
        calls["n"] += 1
        if calls["n"] > 2:
            raise RuntimeError("interrupted")
        return read(*args)

    monkeypatch.setattr(_shared._pymisha, "pm_track_2d_cool_read", failing)
    with pytest.raises(RuntimeError, match="interrupted"):
        pm.gtrack_2d_export_cool(list(TRACKS), str(f), 1000)
    assert f.read_bytes() == b"old"
    assert sorted(os.listdir(tmp_path)) == ["keep.cool"]
    monkeypatch.undo()
    pm.gtrack_2d_export_cool(list(TRACKS), str(f), 1000)
    assert f.read_bytes()[:8] == b"\x89HDF\r\n\x1a\n"
    assert sorted(os.listdir(tmp_path)) == ["keep.cool"]


def test_missing_h5py(tracks, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match=r"pymisha\[cool\]"):
        pm.gtrack_2d_export_cool(TRACKS[0], str(tmp_path / "x.cool"), 1000)


def test_nan_points_exist(tracks):
    """The track of gtrack_2d_import holds NaN points and points below the diagonal, which the
    exports above skip."""
    r = pm.gextract(TRACKS[2], intervals=pm.gintervals_2d_all(), progress=False)
    assert r[TRACKS[2]].isna().any()
    cis = r[r["chrom1"] == r["chrom2"]]
    assert (cis["start1"] > cis["start2"]).any()


def test_indexed_track(tracks, tmp_path):
    """A track in the indexed format (track.idx, track.dat) gives the pixels of its per-pair files."""
    h5py = _h5py()
    name = "test.cool_indexed"
    try:
        _make(name, tracks["contacts_a"], tmp_path)
        pm.gtrack_2d_export_cool(name, str(tmp_path / "pairs.mcool"), [1000, 5000])
        pm.gtrack_2d_convert_to_indexed(name)
        assert pm.gtrack_info(name)["format"] == "indexed"
        pm.gtrack_2d_export_cool(name, str(tmp_path / "indexed.mcool"), [1000, 5000])
        with h5py.File(tmp_path / "pairs.mcool", "r") as a, h5py.File(tmp_path / "indexed.mcool", "r") as b:
            for res in ("1000", "5000"):
                pa, pb = _pixels(a[f"resolutions/{res}"]), _pixels(b[f"resolutions/{res}"])
                assert len(pa) > 100 and pa.equals(pb)
    finally:
        pm.gtrack_rm(name, force=True)
