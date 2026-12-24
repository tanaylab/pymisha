"""gtrack_2d_import_cool: the rectangles of the track against the pixels of the file, for files that
gtrack_2d_export_cool, h5py (here) and the cooler package write."""
import os
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import _shared
from pymisha import cool as pm_cool

h5py = pytest.importorskip("h5py")

SEED = 60427
NAME = "test.cool_in"
SRC = "test.cool_src"
COLS = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]


@pytest.fixture(autouse=True)
def _no_track():
    yield
    pm.gvtrack_clear()
    for name in (NAME, SRC):
        if pm.gtrack_exists(name):
            pm.gtrack_rm(name, force=True)


def _bins(lengths, binsize):
    """The bin table of chromosomes given as {name: length}."""
    parts = [pd.DataFrame({"chrom": i, "start": np.arange(0, n, binsize)}) for i, n in enumerate(lengths.values())]
    bins = pd.concat(parts, ignore_index=True)
    bins["end"] = np.minimum(bins["start"] + binsize, np.array(list(lengths.values()))[bins["chrom"]])
    return bins


def _write_cool(path, lengths, bins, bin1, bin2, count, mode="symmetric-upper", binsize=None, group=None, **columns):
    with h5py.File(path, "a") as f:
        g = f.create_group(group) if group else f
        g["chroms/name"] = np.array(list(lengths), dtype="S")
        g["chroms/length"] = np.array(list(lengths.values()), dtype=np.int32)
        g["bins/chrom"] = bins["chrom"].to_numpy(dtype=np.int32)
        g["bins/start"] = bins["start"].to_numpy(dtype=np.int32)
        g["bins/end"] = bins["end"].to_numpy(dtype=np.int32)
        for name, values in columns.items():
            g[f"bins/{name}"] = values
        g["pixels/bin1_id"] = np.asarray(bin1, dtype=np.int64)
        g["pixels/bin2_id"] = np.asarray(bin2, dtype=np.int64)
        g["pixels/count"] = np.asarray(count)
        g.attrs.update({"format": "HDF5::Cooler", "storage-mode": mode, "bin-type": "fixed" if binsize else "variable",
                        "bin-size": binsize if binsize else "null"})
    return str(path)


def _db_lengths():
    return {str(c): int(e) for c, e in pm.gintervals_all()[["chrom", "end"]].itertuples(index=False)}


def _random_pixels(rng, nbins, n):
    b = np.sort(rng.integers(0, nbins, (n, 2)), axis=1)
    b = np.unique(b, axis=0)
    return b[:, 0], b[:, 1], rng.integers(1, 1000, len(b)).astype(np.int32)


def _expected(lengths, bins, bin1, bin2, value, symmetric=True):
    """The rectangles that the pixels give, off-diagonal ones mirrored."""
    names = np.array([pm.gintervals(c, 0, 1)["chrom"].iloc[0] for c in lengths], dtype=object)
    bin1, bin2, value = np.asarray(bin1), np.asarray(bin2), np.asarray(value, dtype=np.float32)
    if symmetric:
        off = bin1 != bin2
        bin1, bin2 = np.concatenate([bin1, bin2[off]]), np.concatenate([bin2, bin1[off]])
        value = np.concatenate([value, value[off]])
    df = pd.DataFrame({
        "chrom1": names[bins["chrom"].to_numpy()[bin1]], "start1": bins["start"].to_numpy()[bin1],
        "end1": bins["end"].to_numpy()[bin1], "chrom2": names[bins["chrom"].to_numpy()[bin2]],
        "start2": bins["start"].to_numpy()[bin2], "end2": bins["end"].to_numpy()[bin2], "value": value})
    return df.sort_values(COLS, ignore_index=True)


def _track(name=NAME):
    r = pm.gextract(name, intervals=pm.gintervals_2d_all(), progress=False)
    r = r.rename(columns={name: "value"})[[*COLS, "value"]]
    for c in ("chrom1", "chrom2"):
        r[c] = r[c].astype(str)
    return r.sort_values(COLS, ignore_index=True)


def _assert_track(want, name=NAME):
    got = _track(name)
    assert len(got) == len(want) > 0
    for c in COLS:
        assert np.array_equal(got[c].to_numpy(), want[c].to_numpy()), c
    np.testing.assert_array_equal(got["value"].to_numpy(dtype=np.float32), want["value"].to_numpy(dtype=np.float32))


def _track_files(name=NAME):
    d = _shared._pymisha.pm_track_path(name)
    return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d))
            if not f.startswith(".")}


def _contacts_track(tmp_path, values=lambda rng, n: rng.integers(1, 4, n), n=4000):
    rng = np.random.default_rng(SEED)
    sizes = _db_lengths()
    names = np.array(list(sizes), dtype=object)
    c1 = rng.choice(names, n)
    c2 = np.where(rng.random(n) < 0.6, c1, rng.choice(names, n))
    x, y = (np.array([rng.integers(0, sizes[c]) for c in cs]) for cs in (c1, c2))
    y = np.where((c1 == c2) & (rng.random(n) < 0.7), np.maximum(x - rng.integers(0, 9000, n), 0), y)
    df = pd.DataFrame({"chrom1": c1, "start1": x, "end1": x + 1, "chrom2": c2, "start2": y, "end2": y + 1,
                       "value": values(rng, n)})
    df.to_csv(tmp_path / "contacts.tsv", sep="\t", index=False)
    pm.gtrack_2d_import_contacts(SRC, "contacts", str(tmp_path / "contacts.tsv"))


@pytest.mark.parametrize("binsize", [1000, 7000, 50000])
def test_round_trip_is_the_matrix_of_the_source(tmp_path, binsize):
    """The exported track binned by gextract (both triangles, both orders of a chromosome pair) and the
    track imported from the file hold the same matrix."""
    _contacts_track(tmp_path)
    pm.gtrack_2d_export_cool(SRC, str(tmp_path / "a.cool"), binsize)
    pm.gtrack_2d_import_cool(NAME, "matrix", str(tmp_path / "a.cool"))
    info = pm.gtrack_info(NAME)
    assert info["type"] == "rectangles" and info["dimensions"] == 2
    pm.gvtrack_create("ws", SRC, "weighted.sum")
    want = pm.gextract("ws", intervals=pm.gintervals_2d_all(), iterator=(binsize, binsize), progress=False)
    want = want.rename(columns={"ws": "value"}).dropna(subset=["value"])
    for c in ("chrom1", "chrom2"):
        want[c] = want[c].astype(str)
    # the source holds a contact inside a diagonal pixel twice, the file counts it once
    diag = (want["chrom1"] == want["chrom2"]) & (want["start1"] == want["start2"])
    got = _track()
    gdiag = (got["chrom1"] == got["chrom2"]) & (got["start1"] == got["start2"])
    assert diag.sum() == gdiag.sum() > 0
    _assert_track_frames(got[~gdiag], want[~diag])
    # contacts on the diagonal itself are held once
    src = pm.gextract(SRC, intervals=pm.gintervals_2d_all(), progress=False)
    in_diag = ((src["chrom1"].astype(str) == src["chrom2"].astype(str))
               & (src["start1"] // binsize == src["start2"] // binsize) & (src["start1"] <= src["start2"]))
    assert got.loc[gdiag, "value"].sum() == src.loc[in_diag, SRC].sum()


def _assert_track_frames(got, want):
    got, want = (x.sort_values(COLS, ignore_index=True) for x in (got, want))
    assert len(got) == len(want) > 0
    for c in [*COLS, "value"]:
        assert np.array_equal(got[c].to_numpy(), want[c].to_numpy()), c


def test_round_trip_fractional_values(tmp_path):
    _contacts_track(tmp_path, lambda rng, n: (rng.random(n) + 0.01).round(3) * 10)
    f = tmp_path / "a.mcool"
    pm.gtrack_2d_export_cool(SRC, str(f), [1000, 5000])
    pm.gtrack_2d_import_cool(NAME, "matrix", str(f), binsize=5000)
    lengths = _db_lengths()
    with h5py.File(f) as h5:
        p = h5["resolutions/5000/pixels"]
        _assert_track(_expected(lengths, _bins(lengths, 5000), p["bin1_id"][:], p["bin2_id"][:], p["count"][:]))
    assert "binsize=5000" in pm.gtrack_attr_get(NAME, "created.by")
    assert pm.gtrack_attr_get(NAME, "description") == "matrix"


def test_parts_and_subtrees_do_not_change_the_track(tmp_path, monkeypatch):
    """Pixels read a few at a time and one process: the same bytes. A pair written in several subtrees,
    whose borders cut bins: the same rectangles."""
    rng = np.random.default_rng(SEED)
    lengths = _db_lengths()
    bins = _bins(lengths, 7000)
    px = _random_pixels(rng, len(bins), 6000)
    f = _write_cool(tmp_path / "a.cool", lengths, bins, *px, binsize=7000)
    want = _expected(lengths, bins, *px)
    pm.gtrack_2d_import_cool(NAME, "x", f)
    _assert_track(want)
    files = _track_files()
    assert len(files) == len(lengths) ** 2
    pm.gtrack_rm(NAME, force=True)

    monkeypatch.setattr(pm_cool, "_READ_PIXELS", 77)
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    pm.gtrack_2d_import_cool(NAME, "x", f)
    assert _track_files() == files
    pm.gtrack_rm(NAME, force=True)

    for multitasking in (False, True):
        monkeypatch.setitem(pm.CONFIG, "multitasking", multitasking)
        monkeypatch.setitem(pm.CONFIG, "max_data_size", 50)
        pm.gtrack_2d_import_cool(NAME, "x", f)
        monkeypatch.setitem(pm.CONFIG, "max_data_size", 10000000)
        split = _track_files()
        assert set(split) == set(files) and split != files
        _assert_track(want)
        # the statistics of the tree, through the subtrees
        pm.gvtrack_create("a", NAME, "avg")
        r = pm.gextract("a", intervals=pm.gintervals_2d_all(), iterator=(35000, 35000), progress=False)
        ref = _area_avg(want, r)
        np.testing.assert_allclose(r["a"], ref, rtol=1e-5)
        pm.gtrack_rm(NAME, force=True)


def _area_avg(rects, windows):
    out = []
    for w in windows.itertuples(index=False):
        r = rects[(rects["chrom1"] == str(w.chrom1)) & (rects["chrom2"] == str(w.chrom2))]
        a = (np.clip(np.minimum(r["end1"], w.end1) - np.maximum(r["start1"], w.start1), 0, None)
             * np.clip(np.minimum(r["end2"], w.end2) - np.maximum(r["start2"], w.start2), 0, None)).astype(float)
        out.append((a * r["value"]).sum() / a.sum() if a.sum() else np.nan)
    return np.array(out)


def test_values_in_an_area(tmp_path):
    """weighted.sum over whole bins is the sum of their counts times binsize ** 2, and avg over a pixel
    its count."""
    lengths = _db_lengths()
    bins = _bins(lengths, 1000)
    f = _write_cool(tmp_path / "a.cool", lengths, bins, [0, 0, 2], [1, 3, 2], [5, 7, 11], binsize=1000)
    pm.gtrack_2d_import_cool(NAME, "x", f)
    pm.gvtrack_create("ws", NAME, "weighted.sum")
    pm.gvtrack_create("a", NAME, "avg")
    chrom = next(iter(lengths))
    r = pm.gextract(["ws", "a"], intervals=pm.gintervals_2d(chrom, 0, 4000, chrom, 0, 4000),
                    iterator=(4000, 4000), progress=False)
    assert r["ws"].iloc[0] / 1000 ** 2 == 5 * 2 + 7 * 2 + 11
    r = pm.gextract("a", intervals=pm.gintervals_2d(chrom, 200, 300, chrom, 3100, 3900), iterator=(1000, 1000),
                    progress=False)
    assert r["a"].tolist() == [7]


def test_resolution(tmp_path):
    lengths = _db_lengths()
    f = tmp_path / "m.mcool"
    for binsize, value in ((1000, 1), (5000, 2)):
        _write_cool(f, lengths, _bins(lengths, binsize), [0], [1], [value], binsize=binsize,
                    group=f"resolutions/{binsize}")
    f = str(f)
    with pytest.raises(ValueError, match=r"several resolutions.*binsize \(1000, 5000\)"):
        pm.gtrack_2d_import_cool(NAME, "x", f)
    with pytest.raises(ValueError, match="no resolution of 2000 bp; its resolutions are 1000, 5000"):
        pm.gtrack_2d_import_cool(NAME, "x", f, binsize=2000)
    pm.gtrack_2d_import_cool(NAME, "x", f, binsize=np.int64(5000))
    got = _track()
    assert got["value"].tolist() == [2, 2] and got["end1"].tolist() == [5000, 10000]
    pm.gtrack_rm(NAME, force=True)

    one = tmp_path / "one.mcool"
    _write_cool(one, lengths, _bins(lengths, 1000), [0], [1], [3], binsize=1000, group="resolutions/1000")
    pm.gtrack_2d_import_cool(NAME, "x", str(one))
    assert _track()["value"].tolist() == [3, 3]
    pm.gtrack_rm(NAME, force=True)

    single = _write_cool(tmp_path / "s.cool", lengths, _bins(lengths, 1000), [0], [1], [3], binsize=1000)
    with pytest.raises(ValueError, match="of 1000 bp, not of 5000 bp"):
        pm.gtrack_2d_import_cool(NAME, "x", single, binsize=5000)
    pm.gtrack_2d_import_cool(NAME, "x", single, binsize=1000)


def test_balance(tmp_path):
    """count x weight x weight, or count / (weight x weight) for the names cooler divides by; no
    rectangle where a bin has no weight."""
    rng = np.random.default_rng(SEED)
    lengths = _db_lengths()
    bins = _bins(lengths, 10000)
    b1, b2, count = _random_pixels(rng, len(bins), 2000)
    weight = rng.random(len(bins)) + 0.5
    weight[rng.integers(0, len(bins), 8)] = np.nan
    kr = 1 / weight
    kr[5] = 0
    f = _write_cool(tmp_path / "a.cool", lengths, bins, b1, b2, count, binsize=10000, weight=weight, KR=kr,
                    mine=weight * 2, SCALE=1 / weight, VC=weight)
    with h5py.File(f, "a") as h5:    # as hictk convert marks its columns
        h5["bins/SCALE"].attrs["divisive_weights"] = np.uint8(1)
        h5["bins/VC"].attrs["divisive_weights"] = np.uint8(0)
    for balance, w in ((True, weight), ("weight", weight), ("mine", weight * 2), ("SCALE", weight), ("VC", weight),
                       ("KR", np.where(kr == 0, np.nan, weight))):
        value = count * w[b1] * w[b2]
        keep = ~np.isnan(value)
        assert 0 < keep.sum() < len(value)
        pm.gtrack_2d_import_cool(NAME, "x", f, balance=balance)
        got, want = _track(), _expected(lengths, bins, b1[keep], b2[keep], value[keep])
        assert got[COLS].astype(str).equals(want[COLS].astype(str))
        np.testing.assert_allclose(got["value"], want["value"], rtol=1e-6)
        assert "balance=" in pm.gtrack_attr_get(NAME, "created.by")
        pm.gtrack_rm(NAME, force=True)
    pm.gtrack_2d_import_cool(NAME, "x", f)
    _assert_track(_expected(lengths, bins, b1, b2, count))
    pm.gtrack_rm(NAME, force=True)
    with pytest.raises(ValueError, match="no ICE column of balancing.* other columns are KR, SCALE, VC, mine"):
        pm.gtrack_2d_import_cool(NAME, "x", f, balance="ICE")
    plain = _write_cool(tmp_path / "b.cool", lengths, bins, b1, b2, count, binsize=10000)
    with pytest.raises(ValueError, match="run cooler balance"):
        pm.gtrack_2d_import_cool(NAME, "x", plain, balance=True)


def test_unknown_chromosomes(tmp_path):
    """Names are resolved through the aliases, whatever their order in the file; the names left are
    refused with their list, or skipped."""
    rng = np.random.default_rng(SEED)
    db = _db_lengths()
    order = ["X", "chrUn_1", "chr2", "7", "1"]
    lengths = {c: db.get(c if c.startswith("chr") else f"chr{c}", 30000) for c in order}
    bins = _bins(lengths, 5000)
    b1, b2, count = _random_pixels(rng, len(bins), 3000)
    f = _write_cool(tmp_path / "a.cool", lengths, bins, b1, b2, count, binsize=5000)
    with pytest.raises(ValueError, match=r"2 chromosome\(s\) of .* chrUn_1, 7\. .*skip_unknown_chroms=True"):
        pm.gtrack_2d_import_cool(NAME, "x", f)
    assert not pm.gtrack_exists(NAME)
    with pytest.warns(UserWarning, match=r"2 chromosome name\(s\).*skipped, among them primary chromosome\(s\): 7"):
        pm.gtrack_2d_import_cool(NAME, "x", f, skip_unknown_chroms=True)
    known = ~np.isin(bins["chrom"], [1, 3])
    keep = known[b1] & known[b2]
    names = np.array(["chrX", None, "chr2", None, "chr1"], dtype=object)
    k1, k2, v = b1[keep], b2[keep], count[keep]
    off = k1 != k2
    k1, k2, v = np.concatenate([k1, k2[off]]), np.concatenate([k2, k1[off]]), np.concatenate([v, v[off]])
    c, s, e = (bins[x].to_numpy() for x in ("chrom", "start", "end"))
    _assert_track(pd.DataFrame({"chrom1": names[c[k1]], "start1": s[k1], "end1": e[k1], "chrom2": names[c[k2]],
                                "start2": s[k2], "end2": e[k2], "value": v}).sort_values(COLS, ignore_index=True))
    pm.gtrack_rm(NAME, force=True)

    other = {"scaf1": 10000, "scaf2": 10000}
    f = _write_cool(tmp_path / "b.cool", other, _bins(other, 5000), [0], [1], [1], binsize=5000)
    with pytest.raises(ValueError, match="None of the chromosome names"):
        pm.gtrack_2d_import_cool(NAME, "x", f, skip_unknown_chroms=True)
    twice = {"1": db["chr1"], "chr1": db["chr1"]}
    f = _write_cool(tmp_path / "c.cool", twice, _bins(twice, 5000), [0], [1], [1], binsize=5000)
    with pytest.raises(ValueError, match="1 and chr1 .* are both chromosome chr1"):
        pm.gtrack_2d_import_cool(NAME, "x", f)


def test_chrom_aliases_tsv(tmp_path):
    root = _shared._GROOT
    db = tmp_path / "db"
    shutil.copytree(root, db, ignore=shutil.ignore_patterns(".*"))
    (db / "chrom_aliases.tsv").write_text("canonical\talias\tsource\nchr1\tNC_1\tx\nchr2\tNC_2\tx\n")
    try:
        pm.gdb_init(str(db))
        sizes = _db_lengths()
        lengths = {"NC_2": sizes["chr2"], "NC_1": sizes["chr1"]}
        bins = _bins(lengths, 1000)
        n2 = int((bins["chrom"] == 0).sum())
        f = _write_cool(tmp_path / "a.cool", lengths, bins, [3], [n2 + 5], [4], binsize=1000)
        pm.gtrack_2d_import_cool(NAME, "x", f)
        assert _track().to_numpy().tolist() == [["chr1", 5000, 6000, "chr2", 3000, 4000, 4],
                                                ["chr2", 3000, 4000, "chr1", 5000, 6000, 4]]
    finally:
        pm.gdb_init(root)


def test_chromosome_sizes(tmp_path):
    """Another size: a warning; a pixel past the end of the database's chromosome: an error."""
    lengths = _db_lengths()
    longer = {c: n + 3000 for c, n in lengths.items()}
    bins = _bins(longer, 1000)
    f = _write_cool(tmp_path / "a.cool", longer, bins, [0], [1], [1], binsize=1000)
    with pytest.warns(UserWarning, match=r"other chromosome sizes .* chr1 \(503000 bp in the file, 500000 in"):
        pm.gtrack_2d_import_cool(NAME, "x", f)
    pm.gtrack_rm(NAME, force=True)
    f = _write_cool(tmp_path / "b.cool", longer, bins, [0], [501], [1], binsize=1000)
    with pytest.warns(UserWarning, match="other chromosome sizes"), \
            pytest.raises(ValueError, match=r"The bin \(chr1, 501000, 502000\) .* exceeds .* 500000"):
        pm.gtrack_2d_import_cool(NAME, "x", f)
    assert not pm.gtrack_exists(NAME)


def test_square_and_variable_bins(tmp_path):
    """A matrix that is not symmetric is not mirrored; bins need not be of one size."""
    lengths = _db_lengths()
    bins = _bins(lengths, 1000)
    n1 = int((bins["chrom"] == 0).sum())
    px = ([0, 5, n1 + 3], [5, 0, 2], [1, 2, 3])
    f = _write_cool(tmp_path / "sq.cool", lengths, bins, *px, mode="square", binsize=1000)
    pm.gtrack_2d_import_cool(NAME, "x", f)
    _assert_track(_expected(lengths, bins, *px, symmetric=False))
    pm.gtrack_rm(NAME, force=True)

    ends = {c: [137, 2000, 2001, n] for c, n in lengths.items()}
    bins = pd.concat([pd.DataFrame({"chrom": i, "start": [0, *e[:-1]], "end": e}) for i, e in enumerate(ends.values())],
                     ignore_index=True)
    b1, b2 = np.triu_indices(len(bins))
    f = _write_cool(tmp_path / "var.cool", lengths, bins, b1, b2, np.arange(1, len(b1) + 1))
    pm.gtrack_2d_import_cool(NAME, "x", f)
    _assert_track(_expected(lengths, bins, b1, b2, np.arange(1, len(b1) + 1)))
    assert "binsize" not in pm.gtrack_attr_get(NAME, "created.by")
    pm.gtrack_rm(NAME, force=True)
    with pytest.raises(ValueError, match="not of one size"):
        pm.gtrack_2d_import_cool(NAME, "x", f, binsize=1000)


def test_zero_and_nan_pixels_and_no_pixels(tmp_path):
    lengths = _db_lengths()
    bins = _bins(lengths, 1000)
    f = _write_cool(tmp_path / "a.cool", lengths, bins, [0, 0, 1], [0, 1, 1], [0, np.nan, 2.5], binsize=1000)
    pm.gtrack_2d_import_cool(NAME, "x", f)
    assert _track()["value"].tolist() == [2.5]
    pm.gtrack_rm(NAME, force=True)
    for px in (([], [], np.array([], dtype=np.int32)), ([0], [1], [0])):
        f = _write_cool(tmp_path / f"e{len(px[0])}.cool", lengths, bins, *px, binsize=1000)
        with pytest.raises(ValueError, match="No non-zero pixel"):
            pm.gtrack_2d_import_cool(NAME, "x", f)
        assert not pm.gtrack_exists(NAME)


def test_invalid_files(tmp_path):
    lengths = _db_lengths()
    bins = _bins(lengths, 1000)
    parent = os.path.dirname(_shared._pymisha.pm_track_path("dense_track"))
    before = sorted(os.listdir(parent))
    with pytest.raises(ValueError, match="File not found"):
        pm.gtrack_2d_import_cool(NAME, "x", str(tmp_path / "none.cool"))
    (tmp_path / "text.cool").write_text("not hdf5")
    with pytest.raises(ValueError, match="not an HDF5 file"):
        pm.gtrack_2d_import_cool(NAME, "x", str(tmp_path / "text.cool"))
    with h5py.File(tmp_path / "h5.cool", "w") as f:
        f["x"] = 1
    with pytest.raises(ValueError, match="not a cooler file"):
        pm.gtrack_2d_import_cool(NAME, "x", str(tmp_path / "h5.cool"))
    f = _write_cool(tmp_path / "bin.cool", lengths, bins, [0], [len(bins)], [1], binsize=1000)
    with pytest.raises(ValueError, match="names bins"):
        pm.gtrack_2d_import_cool(NAME, "x", f)
    f = _write_cool(tmp_path / "dup.cool", lengths, bins, [3, 3], [4, 4], [1, 2], binsize=1000)
    with pytest.raises(ValueError, match="intersects existing"):
        pm.gtrack_2d_import_cool(NAME, "x", f)
    f = _write_cool(tmp_path / "ok.cool", lengths, bins, [3], [4], [1], binsize=1000)
    for kw in ({"balance": [True]}, {"skip_unknown_chroms": np.nan}, {"binsize": 0}, {"binsize": 1000.0},
               {"binsize": [1000]}):
        with pytest.raises(ValueError, match=next(iter(kw))):
            pm.gtrack_2d_import_cool(NAME, "x", f, **kw)
    assert not pm.gtrack_exists(NAME)
    assert [x for x in sorted(os.listdir(parent)) if x not in before and x != "test" and "trash" not in x] == []
    pm.gtrack_2d_import_cool(NAME, "x", tmp_path / "ok.cool")
    with pytest.raises(ValueError, match="already exists"):
        pm.gtrack_2d_import_cool(NAME, "x", f)


def test_an_invalid_bin_table(tmp_path):
    lengths = _db_lengths()
    bins = _bins(lengths, 1000)
    for i, chrom in enumerate((-1, len(lengths))):
        bad = bins.copy()
        bad.loc[3, "chrom"] = chrom
        with pytest.raises(ValueError, match="^The bin table of .* is not valid$"):
            pm.gtrack_2d_import_cool(NAME, "", _write_cool(tmp_path / f"chrom{i}.cool", lengths, bad, [3], [4], [1],
                                                          binsize=1000))
    path = _write_cool(tmp_path / "weight.cool", lengths, bins, [3], [4], [1], binsize=1000,
                       weight=np.ones(len(bins) - 1))
    with pytest.raises(ValueError, match="^The bin table of .* is not valid$"):
        pm.gtrack_2d_import_cool(NAME, "", path, balance=True)
    assert not pm.gtrack_exists(NAME)


def test_missing_h5py(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match=r"pymisha\[cool\]"):
        pm.gtrack_2d_import_cool(NAME, "x", str(tmp_path / "x.cool"))


def test_indexed_database(tmp_path):
    root = _shared._GROOT
    db = tmp_path / "db"
    shutil.copytree(root, db, ignore=shutil.ignore_patterns(".*"))
    try:
        pm.gdb_init(str(db))
        pm.gdb_convert_to_indexed(groot=str(db), force=True)
        pm.gdb_init(str(db))
        lengths = _db_lengths()
        bins = _bins(lengths, 5000)
        px = _random_pixels(np.random.default_rng(SEED), len(bins), 1000)
        f = _write_cool(tmp_path / "a.cool", lengths, bins, *px, binsize=5000)
        pm.gtrack_2d_import_cool(NAME, "x", f)
        assert pm.gtrack_info(NAME)["format"] == "indexed"
        _assert_track(_expected(lengths, bins, *px))
    finally:
        pm.gdb_init(root)


def test_files_of_the_cooler_package(tmp_path):
    """A file cooler creates, coarsens (zoomify) and balances: the values of its own matrix()."""
    cooler = pytest.importorskip("cooler")
    rng = np.random.default_rng(SEED)
    lengths = _db_lengths()
    bins = _bins(lengths, 5000)
    b1, b2 = np.triu_indices(len(bins))
    count = rng.poisson(200 / (1 + np.abs(b1 - b2)) + 1)
    keep = count > 0
    frame = bins.assign(chrom=np.array(list(lengths), dtype=object)[bins["chrom"]])
    base = str(tmp_path / "base.cool")
    cooler.create_cooler(base, frame, pd.DataFrame({"bin1_id": b1[keep], "bin2_id": b2[keep], "count": count[keep]}))
    f = str(tmp_path / "z.mcool")
    cooler.zoomify_cooler(base, f, [5000, 20000], chunksize=100000)
    for res in (5000, 20000):
        clr = cooler.Cooler(f"{f}::/resolutions/{res}")
        cooler.balance_cooler(clr, store=True, mad_max=3, ignore_diags=0, min_nnz=1)
        table = clr.bins()[:][["chrom", "start", "end"]]
        table["chrom"] = table["chrom"].cat.codes
        for balance in (False, True):
            m = clr.matrix(balance=balance)[:].astype(float)
            m[np.isnan(m)] = 0
            i, j = np.nonzero(np.triu(m))
            assert len(i) > 100
            pm.gtrack_2d_import_cool(NAME, "x", f, binsize=res, balance=balance)
            got, want = _track(), _expected(lengths, table, i, j, m[i, j])
            assert got[COLS].astype(str).equals(want[COLS].astype(str))
            np.testing.assert_allclose(got["value"], want["value"], rtol=1e-6)
            pm.gtrack_rm(NAME, force=True)
