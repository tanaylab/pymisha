"""Tests for WindowDataset(contacts=): contact maps of the windows from a gextract_2d_to_npy export."""

import json
import os
import pickle
import shutil

import _pymisha
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import ml

SEED = 60427
POINTS = "test.contacts_points"


def _rm(name):
    tdir = os.path.join(str(TESTDB_ROOT), "tracks", name.replace(".", "/") + ".track")
    if os.path.exists(tdir):
        shutil.rmtree(tdir)
        _pymisha.pm_dbreload()


@pytest.fixture(autouse=True)
def _no_progress(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)
    yield
    pm.gvtrack_clear()


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    """Symmetric contacts near the diagonal, exported at 1000 bp (band 30 and band 8) and at
    700 bp (the last bin of each chromosome partial)."""
    rng = np.random.default_rng(SEED)
    rows = []
    for chrom, size in zip(pm.gintervals_all()["chrom"], pm.gintervals_all()["end"], strict=True):
        x = rng.integers(0, size, 6000)
        y = np.clip(x + rng.exponential(10000, 6000).astype(int) * rng.choice([-1, 1], 6000), 0, size - 1)
        rows.append(pd.DataFrame({"chrom1": chrom, "start1": x, "end1": x + 1,
                                  "chrom2": chrom, "start2": y, "end2": y + 1, "count": 1}))
    tmp = tmp_path_factory.mktemp("contacts")
    pd.concat(rows).to_csv(tmp / "contacts.tsv", sep="\t", index=False)
    _rm(POINTS)
    pm.gtrack_2d_import_contacts(POINTS, "", str(tmp / "contacts.tsv"))
    pm.gvtrack_create("pa", POINTS, func="area")
    out = {}
    for name, binsize, band in [("b30", 1000, 30), ("b8", 1000, 8), ("p700", 700, 30)]:
        out[name] = pm.gextract_2d_to_npy("pa", binsize, band, str(tmp / name))
    pm.gvtrack_clear()
    yield out
    _rm(POINTS)


def expected(path, chrom, first, n):
    """The n x n map of the bins first .. first + n - 1 of a chromosome, from the banded export:
    NaN beyond the band and for a bin not whole in the chromosome."""
    with open(os.path.join(path, "metadata.json")) as f:
        meta = json.load(f)
    arr = np.load(os.path.join(path, f"{chrom}.npy"))
    whole = meta["chrom_sizes"][chrom] // meta["bin_size"]
    m = np.full((n, n), np.nan, np.float32)
    for a in range(n):
        for b in range(n):
            i, j = first + min(a, b), first + max(a, b)
            if i >= 0 and j < whole and j - i < meta["band"]:
                m[a, b] = arr[i, j - i]
    return m


def check_batch(ds, path, batch, size=1000):
    x, y, meta, maps = batch
    n = ds.width // size
    assert maps.shape == (len(meta), n, n) and maps.dtype == np.float32 and maps.flags.c_contiguous
    for k, row in meta.iterrows():
        m = expected(path, row["chrom"], row["start"] // size, n)
        if row.get("strand", 1) == -1:
            m = m[::-1, ::-1]
        np.testing.assert_array_equal(maps[k], m)
        np.testing.assert_array_equal(maps[k], maps[k].T)


def test_maps_are_the_cells_of_the_export(exports):
    tiles = pm.gsample_tiles(20000, chroms=["chr1", "chr2"])
    for name in ("b30", "b8"):
        ds = ml.WindowDataset(tiles, width=20000, batch_size=7, contacts=exports[name])
        assert ds.contacts == exports[name]
        for i in range(len(ds)):
            batch = ds[i]
            assert len(batch) == 4 and batch[1] is None
            check_batch(ds, exports[name], batch)
        if name == "b8":
            maps = ds[0][3]
            assert np.isnan(maps[:, 0, 8:]).all() and not np.isnan(maps[:, 0, :8]).any()


def test_without_contacts_three_items(exports):
    tiles = pm.gsample_tiles(20000, chroms=["chr1"])
    plain = ml.WindowDataset(tiles, "dense_track", width=20000, binsize=100)
    both = ml.WindowDataset(tiles, "dense_track", width=20000, binsize=100, contacts=exports["b30"])
    assert len(plain[0]) == 3
    a, b = plain[0], both[0]
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    pd.testing.assert_frame_equal(a[2], b[2])
    assert "contacts" not in plain.spec


def test_with_targets(exports, tmp_path):
    tiles = pm.gsample_tiles(10000, chroms=["chr1", "chr2"])
    flat = pm.gextract_to_npy("dense_track", 100, str(tmp_path / "flat"))
    kw = {"width": 10000, "binsize": 100, "signal_width": 6000, "batch_size": 16, "shuffle": True,
          "reverse_complement": True, "shift_max": 700, "contacts": exports["b30"]}
    tracks = ml.WindowDataset(tiles, {"d": "dense_track"}, **kw)
    cached = ml.WindowDataset(tiles, {"d": "dense_track"}, targets=flat, **kw)
    for i in range(len(tracks)):
        for a, b in zip(tracks[i], cached[i], strict=True):
            if isinstance(a, pd.DataFrame):
                pd.testing.assert_frame_equal(a, b)
            else:
                np.testing.assert_array_equal(a, b)


def test_windows_start_on_the_bins_of_the_contacts(exports):
    rng = np.random.default_rng(SEED)
    starts = rng.integers(20000, 400000, 50)
    iv = pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + rng.integers(1, 3000, 50)})
    ds = ml.WindowDataset(iv, "dense_track", width=8000, binsize=50, signal_width=6000, batch_size=50,
                          contacts=exports["b30"])
    t = ds.intervals
    assert (t["start"] % 1000 == 0).all() and (t["signal_start"] % 50 == 0).all()
    mids = starts + (iv["end"] - iv["start"]).to_numpy() // 2
    moved = mids - (t["start"].to_numpy() + 4000)       # left, by less than lcm(50, 1000)
    assert ((moved >= 0) & (moved < 1000)).all()
    check_batch(ds, exports["b30"], ds[0])
    # without tracks, the sequence window
    with pytest.raises(ValueError, match=r"bin size of the contacts \(700\) does not divide width \(5000\)"):
        ml.WindowDataset(iv, width=5000, contacts=exports["p700"])
    ds = ml.WindowDataset(iv, width=7000, batch_size=50, contacts=exports["p700"])
    assert (ds.intervals["start"] % 700 == 0).all()
    check_batch(ds, exports["p700"], ds[0], size=700)
    # the signal window 50 bp after a bin of the contacts cannot start on a 100 bp grid
    with pytest.raises(ValueError, match="must be a multiple of 100"):
        ml.WindowDataset(iv, "dense_track", width=2000, binsize=100, signal_width=1900, contacts=exports["b30"])


def test_flips_reverse_both_axes(exports):
    tiles = pm.gsample_tiles(10000, chroms=["chr1"])
    tiles["strand"] = np.where(np.arange(len(tiles)) % 3 == 0, -1, 1)
    base = ml.WindowDataset(tiles, width=10000, batch_size=16, contacts=exports["b30"])
    rc = ml.WindowDataset(tiles, width=10000, batch_size=16, contacts=exports["b30"], reverse_complement=True)
    flipped = 0
    for i in range(len(base)):
        _, _, m0, c0 = base[i]
        x1, _, m1, c1 = rc[i]
        assert (m0["start"] == m1["start"]).all()
        check_batch(rc, exports["b30"], rc[i])
        same = (m0["strand"] == m1["strand"]).to_numpy()
        np.testing.assert_array_equal(c1[same], c0[same])
        np.testing.assert_array_equal(c1[~same], c0[~same][:, ::-1, ::-1])
        flipped += (~same).sum()
    assert flipped > 10


def test_shifts_move_the_map_by_whole_bins(exports):
    tiles = pm.gsample_tiles(10000, chroms=["chr1", "chr2"])
    fixed = ml.WindowDataset(tiles, width=10000, batch_size=32, contacts=exports["b30"])
    small = ml.WindowDataset(tiles, width=10000, batch_size=32, contacts=exports["b30"], shift_max=500)
    large = ml.WindowDataset(tiles, width=10000, batch_size=32, contacts=exports["b30"], shift_max=2600, pad=True)
    moved = 0
    for i in range(len(fixed)):
        _, _, m0, c0 = fixed[i]
        _, _, m1, c1 = small[i]
        assert (m1["start"] != m0["start"]).any()
        np.testing.assert_array_equal(c1, c0)        # shifts of at most half a bin: no move
        _, _, m2, c2 = large[i]
        shift = (m2["start"] - m0["start"]).to_numpy()
        bins = np.sign(shift) * ((np.abs(shift) // 1000) + (2 * (np.abs(shift) % 1000) > 1000))
        for k in range(len(m2)):
            np.testing.assert_array_equal(c2[k], expected(exports["b30"], m2["chrom"][k],
                                                          m0["start"][k] // 1000 + bins[k], 10))
        moved += (bins != 0).sum()
    assert moved > 10
    # half a bin rounds towards no move
    loci = pd.DataFrame({"chrom": "chr1", "start": 100000 + np.array([-1500, -500, -499, 499, 500, 501, 1500]),
                         "end": 0})
    shifts = loci["start"].to_numpy() - 100000
    maps = fixed._contact_maps(loci, np.full(len(loci), 500000), shifts)
    for k, b in enumerate([-1, 0, 0, 0, 0, 1, 1]):
        np.testing.assert_array_equal(maps[k], expected(exports["b30"], "chr1", 100 + b, 10))


def test_pad_leaves_bins_outside_the_chromosome_nan(exports):
    iv = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [1000, 498000, 299000],
                       "end": [1001, 498001, 299001]})
    for name, size in (("b30", 1000), ("p700", 700)):
        ds = ml.WindowDataset(iv, width=7000, pad=True, batch_size=3, contacts=exports[name])
        _, _, meta, maps = ds[0]
        assert (meta["start"] < 0).any() and (meta["end"] > [500000, 500000, 300000]).any()
        check_batch(ds, exports[name], ds[0], size=size)
        for k in range(3):
            first = meta["start"][k] // size
            whole = (500000 if meta["chrom"][k] == "chr1" else 300000) // size
            outside = (first + np.arange(7000 // size) < 0) | (first + np.arange(7000 // size) >= whole)
            assert outside.any()
            assert np.isnan(maps[k][outside]).all() and np.isnan(maps[k][:, outside]).all()
            assert not np.isnan(maps[k][np.ix_(~outside, ~outside)]).any()


def test_crops_with_tracks(exports):
    regions = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [10000, 50000], "end": [200000, 250000]})
    ds = ml.WindowDataset(regions, {"d": "dense_track"}, width=8000, binsize=50, signal_width=4000,
                          samples_per_region=20, shuffle=True, batch_size=10, contacts=exports["b30"],
                          reverse_complement=True)
    for i in range(len(ds)):
        _, y, meta, maps = ds[i]
        assert (meta["start"] % 1000 == 0).all() and (meta["signal_start"] % 50 == 0).all()
        assert (meta["start"] >= regions.set_index("chrom").loc[meta["chrom"], "start"].to_numpy() - 2000).all()
        check_batch(ds, exports["b30"], ds[i])
    assert len({tuple(ds[i][2]["start"]) for i in range(len(ds))}) > 1


def test_ranks_share_the_windows(exports):
    tiles = pm.gsample_tiles(10000, chroms=["chr1", "chr2"])
    kw = {"width": 10000, "batch_size": 8, "shuffle": True, "reverse_complement": True, "contacts": exports["b30"]}
    one = ml.WindowDataset(tiles, **kw)
    whole = {}
    for i in range(len(one)):
        _, _, meta, maps = one[i]
        for k in range(len(meta)):
            whole[(meta["chrom"][k], meta["start"][k])] = maps[k]
    seen = {}
    for rank in range(2):
        ds = ml.WindowDataset(tiles, rank=rank, world_size=2, **kw)
        for i in range(len(ds)):
            _, _, meta, maps = ds[i]
            for k in range(len(meta)):
                seen[(meta["chrom"][k], meta["start"][k])] = maps[k]
    assert seen.keys() == whole.keys()
    for key, m in seen.items():
        np.testing.assert_array_equal(m, whole[key])


def test_spec_from_spec_and_pickle(exports, tmp_path, monkeypatch):
    tiles = pm.gsample_tiles(10000, chroms=["chr1"])
    monkeypatch.chdir(os.path.dirname(exports["b30"]))
    ds = ml.WindowDataset(tiles, "dense_track", width=10000, binsize=100, shuffle=True, reverse_complement=True,
                          contacts=os.path.basename(exports["b30"]))
    assert ds.contacts == exports["b30"] and ds.spec["contacts"] == exports["b30"]
    ds.spec.to_json(str(tmp_path / "spec.json"))
    monkeypatch.chdir(tmp_path)
    again = ml.WindowDataset.from_spec(str(tmp_path / "spec.json"), tiles)
    copied = pickle.loads(pickle.dumps(ds))
    assert copied._contact_arrays == {}
    for other in (again, copied):
        for i in range(len(ds)):
            for a, b in zip(ds[i], other[i], strict=True):
                if isinstance(a, pd.DataFrame):
                    pd.testing.assert_frame_equal(a, b)
                else:
                    np.testing.assert_array_equal(a, b)


def test_no_window_on_the_bins_of_the_contacts(exports):
    # a crop of 1000 bp fits in the region, but none starts on a 1000 bp bin
    region = pd.DataFrame({"chrom": ["chr1"], "start": [1100], "end": [2900]})
    assert len(ml.WindowDataset(region, width=1000, samples_per_region=1).intervals) == 1
    with pytest.raises(ValueError, match="No region contains a valid crop whose sequence window starts on the 1000 bp"):
        ml.WindowDataset(region, width=1000, samples_per_region=1, contacts=exports["b30"])
    # on the grid of 700 bp alone the window fits; moved to a bin of 1000 bp too, it starts before the chromosome
    iv = pd.DataFrame({"chrom": ["chr1"], "start": [500], "end": [2500]})
    kw = {"width": 2000, "binsize": 700, "signal_width": 1400}
    assert len(ml.WindowDataset(iv, "dense_track", **kw).intervals) == 1
    with pytest.raises(ValueError, match="No window lies within its chromosome once moved to start on the 1000 bp"):
        ml.WindowDataset(iv, "dense_track", contacts=exports["b30"], **kw)


def _same_batch(a, b):
    assert len(a) == len(b)
    for u, v in zip(a, b, strict=True):
        if u is None or v is None:
            assert u is v
        elif isinstance(u, pd.DataFrame):
            pd.testing.assert_frame_equal(u, v)
        else:
            np.testing.assert_array_equal(u, v)


READS = {
    "tiles": {},
    "augmented": {"shift_max": 2600, "reverse_complement": True, "shuffle": True},
    "padded": {"shift_max": 2600, "reverse_complement": True, "pad": True},
    "crops": {"samples_per_region": 3, "shift_max": 900, "reverse_complement": True, "shuffle": True},
    "tracks": {"tracks": {"d": "dense_track"}, "binsize": 50, "signal_width": 6000, "shift_max": 1700,
               "reverse_complement": True},
    "rank": {"shuffle": True, "shift_max": 2600, "rank": 1, "world_size": 2},
}


@pytest.mark.parametrize("kw", READS.values(), ids=READS)
def test_read_gives_the_maps_of_the_batch(exports, kw):
    """ds.read of the samples of a batch, or of their windows, is ds[i] with its contact maps, in
    any epoch and in the order asked for."""
    width = 20000 if "samples_per_region" in kw else 10000
    tiles = pm.gsample_tiles(width, chroms=["chr2", "chr1"])
    tiles["strand"] = np.where(np.arange(len(tiles)) % 3 == 0, -1, 1)
    ds = ml.WindowDataset(tiles, width=10000, batch_size=9, seed=7, contacts=exports["b30"], **kw)
    for epoch in (0, 2):
        ds.set_epoch(epoch)
        order = ds._order()
        ds.set_epoch(1)
        for i in range(len(ds)):
            samples = order[i * 9:(i + 1) * 9]
            got = ds.read(samples, epoch=epoch)
            table = ds.windows(samples, epoch=epoch)
            _same_batch(ds.read(table), got)
            # the windows without their shift start on the bins of the contacts
            assert ((table["start"] - table["shift"]) % 1000 == 0).all()
            for k, row in table.iterrows():
                bins = np.sign(row["shift"]) * (abs(row["shift"]) // 1000 + (2 * (abs(row["shift"]) % 1000) > 1000))
                m = expected(exports["b30"], row["chrom"], (row["start"] - row["shift"]) // 1000 + bins, 10)
                np.testing.assert_array_equal(got[3][k], m[::-1, ::-1] if row["strand"] == -1 else m)
            ds.set_epoch(epoch)
            x, y, meta, maps = ds[i]
            ds.set_epoch(1)
            _same_batch((x, y, meta, maps), (got[0], got[1], got[2].drop(columns=["shift", "flip"]), got[3]))


def test_read_of_no_windows(exports):
    tiles = pm.gsample_tiles(10000, chroms=["chr1"])
    ds = ml.WindowDataset(tiles, "dense_track", width=10000, binsize=100, contacts=exports["b30"])
    x, y, meta, maps = ds.read([])
    assert (x.shape, y.shape, len(meta), maps.shape) == ((0, 4, 10000), (0, 1, 100), 0, (0, 10, 10))
    assert maps.dtype == np.float32


def test_read_refuses_windows_off_the_bins(exports, tmp_path):
    """A table whose windows do not start on the bins of the contacts, or of the targets, or are on
    a chromosome they do not hold, would get the values of other positions."""
    tiles = pm.gsample_tiles(10000, chroms=["chr1"])
    ds = ml.WindowDataset(tiles, width=10000, contacts=exports["b30"])
    other = ml.WindowDataset(tiles.assign(start=tiles["start"] + 300, end=tiles["end"] + 300).iloc[:5], width=10000)
    with pytest.raises(ValueError, match="sequence window in row 0 starts at 300 .* 1000 bp bins of the contacts"):
        ds.read(other.windows([0, 1]))
    # a shift is not an offset from the bins
    table = ds.windows([3, 4])
    assert len(ds.read(table.assign(start=table["start"] + 300, end=table["end"] + 300, shift=300))[3]) == 2

    pm.gvtrack_create("pa", POINTS, func="area")
    only1 = pm.gextract_2d_to_npy("pa", 1000, 10, str(tmp_path / "only1"), intervals=pm.gintervals("chr1"))
    ds = ml.WindowDataset(tiles, width=10000, contacts=only1)
    with pytest.raises(ValueError, match="contacts at .* have no array for chr2"):
        ds.read(table.assign(chrom="chr2"))

    flat = pm.gextract_to_npy("dense_track", 100, str(tmp_path / "flat"), intervals=pm.gintervals("chr1"))
    kw = {"width": 10000, "binsize": 100, "signal_width": 6000}
    ds = ml.WindowDataset(tiles, "dense_track", targets=flat, **kw)
    table = ds.windows([1, 2])
    moved = table.assign(**{c: table[c] + 30 for c in ("start", "end", "signal_start", "signal_end")})
    with pytest.raises(ValueError, match="signal window in row 0 starts at .* 100 bp bins of the targets"):
        ds.read(moved)
    with pytest.raises(ValueError, match="targets at .* have no array for chr2"):
        ds.read(table.assign(chrom="chr2"))
    # the tracks are read at any position
    assert ml.WindowDataset(tiles, "dense_track", **kw).read(moved)[1].shape == (2, 1, 60)


def test_contacts_with_the_sequence_of_another_genome(exports, tmp_path):
    """seq= changes x alone: the windows, the signals and the maps are those of the open database."""
    fa = tmp_path / "designed.fa"
    off, fai = 0, ""
    with open(fa, "w") as f:
        for chrom, seq in zip(pm.gintervals_all()["chrom"], pm.gseq_extract(pm.gintervals_all()), strict=True):
            f.write(f">{chrom}\n{seq[100:] + seq[:100]}\n")
            off += len(chrom) + 2
            fai += f"{chrom}\t{len(seq)}\t{off}\t{len(seq)}\t{len(seq) + 1}\n"
            off += len(seq) + 1
    (tmp_path / "designed.fa.fai").write_text(fai)
    regions = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [10000, 50000], "end": [200000, 250000]})
    kw = {"tracks": {"d": "dense_track"}, "width": 8000, "binsize": 50, "signal_width": 4000, "shift_max": 1200,
          "samples_per_region": 10, "shuffle": True, "batch_size": 10, "reverse_complement": True,
          "contacts": exports["b30"]}
    here = ml.WindowDataset(regions, **kw)
    there = ml.WindowDataset(regions, seq=str(fa), **kw)
    assert there.spec["seq"] == str(fa) and there.spec["contacts"] == exports["b30"]
    again = ml.WindowDataset.from_spec(there.spec, regions)
    for i in range(len(here)):
        a, b = here[i], there[i]
        _same_batch(a[1:], b[1:])
        assert not np.array_equal(a[0], b[0])
        np.testing.assert_array_equal(b[0], pm.gseq_onehot(b[2][["chrom", "start", "end", "strand"]], seq=str(fa)))
        _same_batch(again[i], b)
    samples = [5, 0, 13]
    _same_batch(there.read(here.windows(samples)), there.read(samples))
    _same_batch(there.read(samples)[1:], here.read(samples)[1:])


def test_errors(exports, tmp_path):
    tiles = pm.gsample_tiles(10000, chroms=["chr1", "chr2"])
    with pytest.raises(FileNotFoundError, match="metadata.json is missing"):
        ml.WindowDataset(tiles, width=10000, contacts=str(tmp_path))
    flat = pm.gextract_to_npy("dense_track", 1000, str(tmp_path / "flat"))
    with pytest.raises(ValueError, match="does not describe a gextract_2d_to_npy directory"):
        ml.WindowDataset(tiles, width=10000, contacts=flat)
    pm.gvtrack_create("pa", POINTS, func="area")
    only1 = pm.gextract_2d_to_npy("pa", 1000, 10, str(tmp_path / "only1"), intervals=pm.gintervals("chr1"))
    with pytest.raises(ValueError, match="have no array for chr2"):
        ml.WindowDataset(tiles, width=10000, contacts=only1)
    meta = json.loads((tmp_path / "only1" / "metadata.json").read_text())
    meta["chrom_sizes"]["chr1"] = 499000
    (tmp_path / "only1" / "metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="They come from another genome"):
        ml.WindowDataset(tiles[tiles["chrom"] == "chr1"], width=10000, contacts=only1)


def test_torch_loader(exports):
    torch = pytest.importorskip("torch")
    tiles = pm.gsample_tiles(10000, chroms=["chr1", "chr2"])
    ds = ml.WindowDataset(tiles, width=10000, batch_size=8, reverse_complement=True, contacts=exports["b30"])
    got = {}
    for workers in (0, 2):
        out = []
        for _, _, meta, maps in ml.torch_loader(ds, num_workers=workers):
            assert isinstance(maps, torch.Tensor) and maps.shape == (len(meta), 10, 10)
            out += [(meta["chrom"][k], meta["start"][k], maps[k].numpy()) for k in range(len(meta))]
        got[workers] = sorted(out, key=lambda t: t[:2])
    for (c0, s0, m0), (c1, s1, m1) in zip(got[0], got[2], strict=True):
        assert (c0, s0) == (c1, s1)
        np.testing.assert_array_equal(m0, m1)
