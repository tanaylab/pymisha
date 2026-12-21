"""Tests for pymisha.ml: chromosome splits, window samplers, WindowDataset and torch_loader."""

import json
import multiprocessing

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import ml

SEED = 60427


@pytest.fixture(autouse=True)
def _no_progress(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)


def gc_ref(iv):
    seqs = [s.upper() for s in pm.gseq_extract(iv)]
    acgt = np.array([sum(s.count(b) for b in "ACGT") for s in seqs])
    gc = np.array([s.count("G") + s.count("C") for s in seqs])
    return gc / np.where(acgt == 0, np.nan, acgt), 1 - acgt / len(seqs[0])


# ----------------------------------------------------------------------------- splits


def test_split_explicit_lists():
    s = ml.gsplit_chroms(val=["chr2"], test="chrX")
    assert (s.train, s.val, s.test, s.folds) == (("chr1",), ("chr2",), ("chrX",), None)
    assert s.all == ("chr1", "chr2", "chrX")
    assert ml.gsplit_chroms().train == ("chr1", "chr2", "chrX")
    assert ml.gsplit_chroms(val=["2"]).val == ("chr2",)  # names are normalized


def test_split_is_frozen_and_round_trips():
    s = ml.gsplit_chroms(folds=3)
    with pytest.raises(AttributeError):
        s.train = ()
    assert ml.ChromSplit.from_dict(json.loads(json.dumps(s.to_dict()))) == s
    e = ml.gsplit_chroms(val=["chr2"])
    assert ml.ChromSplit.from_dict(json.loads(json.dumps(e.to_dict()))) == e


def test_split_folds_disjoint_and_deterministic():
    s = ml.gsplit_chroms(folds=3)
    assert sorted(c for f in s.folds for c in f) == ["chr1", "chr2", "chrX"]
    assert s.test == s.folds[0] and s.val == s.folds[1] and s.train == s.folds[2]
    assert not set(s.train) & set(s.val) and not set(s.train) & set(s.test) and not set(s.val) & set(s.test)
    assert ml.gsplit_chroms(folds=3) == s
    assert ml.gsplit_chroms(folds=3, seed=SEED) == s
    assert {ml.gsplit_chroms(folds=3, seed=k).test for k in range(20)} == {("chr1",), ("chr2",), ("chrX",)}
    s2 = ml.gsplit_chroms(folds=3, val=2, test=1)
    assert s2.val == s.folds[2] and s2.test == s.folds[1] and s2.train == s.folds[0]


def test_balanced_folds_by_total_size():
    rng = np.random.default_rng(SEED)
    names = [f"c{i}" for i in range(24)]
    sizes = rng.integers(40, 250, 24) * 1_000_000
    for k in (2, 4, 8):
        folds = ml._balanced_folds(names, sizes, k, SEED)
        assert sorted(c for f in folds for c in f) == sorted(names)
        totals = [sum(sizes[names.index(c)] for c in f) for f in folds]
        assert max(totals) - min(totals) <= sizes.max()
        assert max(totals) / min(totals) < 1.25
        assert folds == ml._balanced_folds(names, sizes, k, SEED)
    # equal sizes: the seed decides
    equal = [ml._balanced_folds(names, np.full(24, 100), 4, k) for k in range(5)]
    assert all(len(f) == 6 for folds in equal for f in folds)
    assert len({json.dumps(f) for f in equal}) > 1


def test_split_default_leaves_out_unplaced_alt_and_mito():
    kept = ["chr1", "chr22", "chrX", "chrY", "1", "X", "2L", "chrIV"]
    left = ["chr1_KI270706v1_random", "chrUn_GL000195v1", "chr6_GL000250v2_alt", "chr1_KN196472v1_fix",
            "chrM", "chrMT", "M", "MT", "Un", "chrUn", "GL000008_2"]
    assert all(ml._is_main_chrom(c) for c in kept)
    assert not any(ml._is_main_chrom(c) for c in left)


def test_split_errors():
    with pytest.raises(ValueError, match="not among"):
        ml.gsplit_chroms(val=["chr1"], chroms=["chr2", "chrX"])
    with pytest.raises(ValueError, match="both val and test"):
        ml.gsplit_chroms(val=["chr1"], test=["chr1"])
    with pytest.raises(ValueError, match="left to train"):
        ml.gsplit_chroms(val=["chr1", "chr2"], test=["chrX"])
    with pytest.raises(ValueError, match="folds"):
        ml.gsplit_chroms(folds=4)
    with pytest.raises(ValueError, match="fold number"):
        ml.gsplit_chroms(folds=3, val=0, test=0)
    with pytest.raises(ValueError, match="fold number"):
        ml.gsplit_chroms(val=1)
    with pytest.raises(ValueError, match="left to train"):
        ml.gsplit_chroms(folds=2)


# ----------------------------------------------------------------------------- samplers


def test_tiles_cover_whole_windows():
    t = ml.gsample_tiles(70_000)
    assert list(t.columns) == ["chrom", "start", "end"]
    assert t.groupby("chrom", sort=False).size().to_dict() == {"chr1": 7, "chr2": 4, "chrX": 2}
    assert (t["end"] - t["start"] == 70_000).all() and (t["start"] % 70_000 == 0).all()
    t = ml.gsample_tiles(100_000, stride=50_000, chroms=["chr2"])
    assert t["start"].tolist() == [0, 50_000, 100_000, 150_000, 200_000]
    assert set(ml.gsample_tiles(1000, chroms=ml.gsplit_chroms(val=["chr2"]).train)["chrom"]) == {"chr1", "chrX"}


def test_tiles_exclude(tmp_path):
    ex = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [1000, 4999, 0], "end": [1001, 6000, 300_000]})
    t = ml.gsample_tiles(1000, chroms=["chr1", "chr2"], exclude=ex)
    assert set(t["chrom"]) == {"chr1"}
    assert len(t) == 500 - 3  # tiles 1 (1000-2000), 4 (4000-5000) and 5 (5000-6000)
    assert not t["start"].isin([1000, 4000, 5000]).any() and t["start"].isin([0, 2000, 3000, 6000]).sum() == 4


def test_tiles_max_n_frac():
    t = ml.gsample_tiles(2000)
    _, n_frac = gc_ref(t)
    assert (n_frac > 0.1).any()  # the test genome has N runs
    for limit in (0.0, 0.1, 0.5):
        kept = ml.gsample_tiles(2000, max_n_frac=limit)
        pd.testing.assert_frame_equal(kept, t[n_frac <= limit].reset_index(drop=True))
    with pytest.raises(ValueError):
        ml.gsample_tiles(2000, max_n_frac=1.5)


def test_random_windows():
    ex = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [400_000]})
    w = ml.gsample_random(300, 500, exclude=ex, seed=3)
    assert len(w) == 300 and (w["end"] - w["start"] == 500).all()
    assert not ((w["chrom"] == "chr1") & (w["start"] < 400_000)).any()
    assert set(w["chrom"]) == {"chr1", "chr2", "chrX"}
    pd.testing.assert_frame_equal(w, ml.gsample_random(300, 500, exclude=ex, seed=3))
    assert not w.equals(ml.gsample_random(300, 500, exclude=ex, seed=4))
    assert set(ml.gsample_random(50, 500, chroms=["chrX"])["chrom"]) == {"chrX"}
    state = np.random.get_state()[1].copy()
    ml.gsample_random(10, 500)
    assert (np.random.get_state()[1] == state).all()  # numpy's global generator is left as it was


def test_matched_gc_distribution():
    # GC-rich input: the 30% of random windows with the highest GC
    cand = ml.gsample_random(1500, 400, seed=1)
    gc, n_frac = gc_ref(cand)
    cand, gc = cand[n_frac == 0].reset_index(drop=True), gc[n_frac == 0]
    peaks = cand[gc >= np.quantile(gc, 0.7)].reset_index(drop=True)
    peak_gc = gc[gc >= np.quantile(gc, 0.7)]

    neg = ml.gsample_matched(peaks, n_per=2, bins=10)
    assert len(neg) == 2 * len(peaks) and list(neg.columns) == ["chrom", "start", "end", "gc"]
    assert (neg["end"] - neg["start"] == 400).all()
    ref_gc, _ = gc_ref(neg)
    np.testing.assert_allclose(neg["gc"], ref_gc)
    # same counts per quantile bin, hence close distributions; far from the genome's
    edges = np.quantile(peak_gc, np.linspace(0, 1, 11))
    edges[-1] += 1e-9
    assert (np.histogram(neg["gc"], edges)[0] == 2 * np.histogram(peak_gc, edges)[0]).all()
    assert abs(neg["gc"].mean() - peak_gc.mean()) < 0.01
    assert abs(np.median(neg["gc"]) - np.median(peak_gc)) < 0.015
    assert peak_gc.mean() - gc.mean() > 0.03
    # no background window overlaps an input window
    for chrom, p in peaks.groupby("chrom"):
        n = neg[neg["chrom"] == chrom]
        overlap = (n["start"].to_numpy()[:, None] < p["end"].to_numpy()) & (
            n["end"].to_numpy()[:, None] > p["start"].to_numpy()
        )
        assert not overlap.any()
    pd.testing.assert_frame_equal(neg, ml.gsample_matched(peaks, n_per=2, bins=10))
    assert not neg.equals(ml.gsample_matched(peaks, n_per=2, bins=10, seed=1))


def test_matched_chroms_exclude_and_errors():
    peaks = ml.gsample_random(100, 400, chroms=["chr1"], seed=2)
    ex = pd.DataFrame({"chrom": ["chr2"], "start": [0], "end": [150_000]})
    neg = ml.gsample_matched(peaks, chroms=["chr2"], exclude=ex, bins=4)
    assert set(neg["chrom"]) == {"chr2"} and (neg["start"] >= 150_000).all()
    with pytest.raises(ValueError, match="same positive width"):
        ml.gsample_matched(pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 10], "end": [5, 20]}))
    with pytest.raises(ValueError, match="match"):
        ml.gsample_matched(peaks, match="cpg")


def test_matched_warns_when_candidates_run_out():
    peaks = ml.gsample_random(200, 400, chroms=["chr1"], seed=2)
    ex = pd.DataFrame({"chrom": ["chrX"], "start": [1000], "end": [200_000]})  # 600 bp left to draw from
    with pytest.warns(UserWarning, match="could not be found"):
        neg = ml.gsample_matched(peaks, chroms=["chrX"], exclude=ex)
    assert len(neg) < 200


@pytest.mark.parametrize("use_cpp", [False, True])
def test_matched_returns_empty_when_no_window_fits(monkeypatch, use_cpp):
    from pymisha import intervals

    monkeypatch.setattr(intervals, "_GINTERVALS_RANDOM_CPP_MIN_BP", 0 if use_cpp else 10_000_000)
    peaks = pm.gintervals("chr1", 1000, 1100)
    with pytest.warns(UserWarning, match="1 of 1 background windows could not be found"):
        neg = ml.gsample_matched(peaks, chroms=["chr1"], exclude=pm.gintervals("chr1", 0, 500000))
    assert neg.empty and list(neg.columns) == ["chrom", "start", "end", "gc"]


# ----------------------------------------------------------------------------- dataset


def loci(n=300, width=300, seed=5):
    return ml.gsample_random(n, width, seed=seed)


def make_ds(**kw):
    args = {"tracks": {"d": "dense_track", "d2": "dense_track * 2"}, "width": 400, "binsize": 50,
            "signal_width": 200, "batch_size": 32}
    args.update(kw)
    return ml.WindowDataset(args.pop("intervals", loci()), **args)


def assert_batch_equals_direct_call(ds, batch):
    x, y, meta = batch
    w = pm.gextract_windows(meta[["chrom", "start", "end"]], ds.tracks, width=ds.width, binsize=ds.binsize,
                            signal_width=ds.signal_width)
    assert len(w.dropped) == 0
    np.testing.assert_array_equal(x, w.x)
    np.testing.assert_array_equal(y, w.y)
    assert (w.intervals["signal_start"].to_numpy() == meta["signal_start"].to_numpy()).all()
    assert x.flags.c_contiguous and y.flags.c_contiguous and x.dtype == np.uint8 and y.dtype == np.float32


def test_dataset_batches_equal_gextract_windows():
    ds = make_ds()
    assert len(ds) == -(-len(ds.intervals) // 32)
    n = 0
    for i in range(len(ds)):
        x, y, meta = ds[i]
        assert x.shape == (len(meta), 4, 400) and y.shape == (len(meta), 2, 4)
        assert_batch_equals_direct_call(ds, (x, y, meta))
        n += len(meta)
    assert n == len(ds.intervals)
    np.testing.assert_array_equal(ds[-1][0], ds[len(ds) - 1][0])
    with pytest.raises(IndexError):
        ds[len(ds)]


def test_dataset_shifted_vtracks_equal_the_track_bins():
    """Several virtual tracks with shifts over one dense track, and the track itself, in one
    dataset: each value is the function over the track's own bins that the shifted bin covers."""
    track_bin, binsize, sshift, eshift = 50, 100, -130, 130
    with pm.gwith_vtracks():
        pm.gvtrack_create("vsum", "dense_track", func="sum")
        pm.gvtrack_create("vsum2", "dense_track", func="sum")
        pm.gvtrack_create("vavg", "dense_track", func="avg")
        pm.gvtrack_create("vwide", "dense_track", func="sum")
        for name in ("vsum", "vsum2", "vavg"):
            pm.gvtrack_iterator(name, sshift=sshift, eshift=eshift)
        pm.gvtrack_iterator("vwide", sshift=2 * sshift, eshift=2 * eshift)
        tracks = {"vsum": "vsum", "filled": "np.nan_to_num(vsum2)", "vavg": "vavg", "vwide": "vwide",
                  "raw": "dense_track"}
        ds = ml.WindowDataset(loci(n=40, width=2000, seed=SEED), tracks, width=2000, binsize=binsize, batch_size=8,
                              prefetch=2)
        batches = [ds[i] for i in range(len(ds))]
    for _, y, meta in batches:
        for k, row in enumerate(meta.itertuples()):
            pad = 2 * max(-sshift, eshift) + track_bin
            lo = max(0, (row.signal_start - pad) // track_bin * track_bin)
            scope = pm.gintervals([row.chrom], [lo], [row.signal_end + pad])
            bins = pm.gextract("dense_track", scope)
            start, v = bins["start"].to_numpy(), bins["dense_track"].to_numpy()

            def covered(a, b, start=start, v=v):
                return v[(start + track_bin > a) & (start < b)]

            def reduced(f, values):
                return f(values) if np.isfinite(values).any() else np.nan

            for j, s in enumerate(range(row.signal_start, row.signal_end, binsize)):
                near = covered(s + sshift, s + binsize + eshift)
                wide = covered(s + 2 * sshift, s + binsize + 2 * eshift)
                ref = {"vsum": reduced(np.nansum, near), "vavg": reduced(np.nanmean, near),
                       "vwide": reduced(np.nansum, wide), "raw": reduced(np.nanmean, covered(s, s + binsize))}
                ref["filled"] = np.nan_to_num(ref["vsum"])
                got = dict(zip(tracks, y[k, :, j], strict=True))
                for name, value in ref.items():
                    np.testing.assert_allclose(got[name], value, rtol=1e-5, equal_nan=True, err_msg=name)


def test_dataset_snaps_signal_window_to_bin_grid():
    starts = np.array([10_000, 10_017, 10_049, 20_000])
    iv = pd.DataFrame({"chrom": "chr1", "start": starts, "end": starts + [400, 400, 400, 1]})
    ds = make_ds(intervals=iv)
    t = ds.intervals
    assert (t["signal_start"] % 50 == 0).all()
    assert t["signal_start"].tolist() == [10_100, 10_100, 10_100, 19_900]
    # the sequence window moves with the signal window: both stay centred on the same base
    assert ((t["start"] + 200) == (t["signal_start"] + 100)).all()
    # a window already on the grid is not moved
    assert (t["start"].iloc[0], t["end"].iloc[0]) == (10_000, 10_400)
    assert_batch_equals_direct_call(ds, ds[0])
    # sequence only: nothing to snap
    seq = ml.WindowDataset(iv, None, width=400)
    assert seq.intervals["start"].tolist() == [10_000, 10_017, 10_049, 19_800]
    x, y, meta = seq[0]
    assert y is None and "signal_start" not in meta.columns
    np.testing.assert_array_equal(x, pm.gseq_onehot(meta[["chrom", "start", "end"]]))


def test_dataset_drops_windows_off_the_chromosome():
    iv = pd.DataFrame({"chrom": ["chr1", "chr1", "chrX", "chr2"], "start": [50, 5000, 199_900, 1000],
                       "end": [51, 5001, 199_901, 1001], "name": ["a", "b", "c", "d"]})
    ds = make_ds(intervals=iv)
    assert ds.dropped["index"].tolist() == [0, 2] and set(ds.dropped["reason"]) == {"off_chrom"}
    assert ds.intervals["index"].tolist() == [1, 3] and ds.intervals["name"].tolist() == ["b", "d"]
    with pytest.raises(ValueError, match="No window"):
        make_ds(intervals=iv.iloc[[0]])


def test_dataset_set_column_and_extra_columns():
    a, b = loci(70, seed=1), loci(50, seed=2)
    a["score"] = np.arange(70.0)
    b["score"] = -np.arange(50.0)
    ds = make_ds(intervals={"peak": a, "neg": b}, shuffle=True)
    metas = pd.concat([m for _, _, m in ds], ignore_index=True)
    assert metas["set"].value_counts().to_dict() == {"peak": 70, "neg": 50}
    assert sorted(metas["index"]) == list(range(120))
    both = pd.concat([a, b], ignore_index=True)
    assert (metas["score"].to_numpy() == both["score"].to_numpy()[metas["index"]]).all()
    assert "set" not in make_ds().intervals.columns


def test_dataset_strand_is_reverse_complemented():
    iv = loci(40)
    iv["strand"] = np.tile([1, -1], 20)
    ds = make_ds(intervals=iv)
    x, y, meta = ds[0]
    w = pm.gextract_windows(meta[["chrom", "start", "end", "strand"]], ds.tracks, width=400, binsize=50,
                            signal_width=200)
    np.testing.assert_array_equal(x, w.x)
    np.testing.assert_array_equal(y, w.y)
    plus = pm.gseq_onehot(meta[["chrom", "start", "end"]])
    np.testing.assert_array_equal(x[1], plus[1, ::-1, ::-1])


@pytest.mark.parametrize("strand", [-1, "-"])
def test_dataset_preserves_strand_when_another_set_has_no_strand(strand):
    background, peak = [loci(2).iloc[[i]].copy() for i in range(2)]
    peak["strand"] = strand
    ds = make_ds(intervals={"background": background, "peak": peak})
    x, y, meta = ds[0]
    assert meta["strand"].tolist() == [0, strand]
    for actual, expected in zip((x[1:], y[1:]), make_ds(intervals=peak)[0][:2], strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_dataset_rejects_cached_and_uncached_reads_on_another_root(tmp_path):
    ds = make_ds(prefetch=1)
    before = ds[0][0].copy()
    other_root = pm.gdb_subset(str(tmp_path / "subset"), verbose=False)
    with pm.gwith_db(other_root):
        for batch in (0, 1):
            with pytest.raises(RuntimeError, match="WindowDataset requires the database"):
                ds[batch]
    np.testing.assert_array_equal(ds[0][0], before)


def test_dataset_rejects_reads_in_a_different_track_directory():
    pm.gdb_init_examples()
    with pm.gtrack_writer(["signal", "subdir.signal"], binsize=100) as writer:
        writer.write("chr1", [0], [500000], [[1, 2]])
    iv = pm.gintervals(["chr1", "chr1"], [1000, 3000], [1001, 3001])
    ds = ml.WindowDataset(iv, "signal", width=100, binsize=100, batch_size=1, prefetch=1)
    assert ds[0][1].item() == 1
    original_dir = pm.gdir_cwd()
    pm.gdir_cd("subdir")
    try:
        for batch in (0, 1):
            with pytest.raises(RuntimeError, match="working directory it was created with"):
                ds[batch]
    finally:
        pm.gdir_cd(original_dir)
    assert ds[1][1].item() == 1


def test_dataset_refreshes_cache_when_vtracks_change_and_restore():
    pm.gdb_init_examples()
    with pm.gtrack_writer(["low", "high"], binsize=100) as writer:
        writer.write("chr1", [0], [500000], [[1, 2]])
    iv = pm.gintervals(["chr1", "chr1"], [1000, 3000], [1001, 3001])
    with pm.gwith_vtracks():
        pm.gvtrack_create("signal", "low", "avg")
        ds = ml.WindowDataset(iv, "signal", width=100, binsize=100, batch_size=1, prefetch=1)
        assert ds[0][1].item() == 1
        with pm.gwith_vtracks():
            pm.gvtrack_create("signal", "high", "avg")
            assert ds[0][1].item() == 2
        assert ds[0][1].item() == 1


def test_dataset_refreshes_cache_when_a_physical_track_is_replaced():
    pm.gdb_init_examples()
    with pm.gtrack_writer("signal", binsize=100) as writer:
        writer.write("chr1", [0], [500000], [1])
    iv = pm.gintervals(["chr1", "chr1"], [1000, 3000], [1001, 3001])
    ds = ml.WindowDataset(iv, "signal", width=100, binsize=100, batch_size=1, prefetch=1)
    assert ds[0][1].item() == 1
    with pm.gtrack_writer("signal", binsize=100, overwrite=True) as writer:
        writer.write("chr1", [0], [500000], [2])
    assert ds[0][1].item() == ds[1][1].item() == 2


def test_dataset_drop_last():
    iv = loci(100)
    assert len(make_ds(intervals=iv)) == 4 and len(make_ds(intervals=iv)[3][2]) == 4
    ds = make_ds(intervals=iv, drop_last=True)
    assert len(ds) == 3 and all(len(m) == 32 for _, _, m in ds)
    assert len(make_ds(intervals=iv.iloc[:64], drop_last=True)) == 2
    assert len(make_ds(intervals=iv.iloc[:10], drop_last=True)) == 0


def test_dataset_shuffle_depends_on_seed_and_epoch_only():
    def order(ds):
        return np.concatenate([m["index"].to_numpy() for _, _, m in ds])

    plain = make_ds()
    assert (order(plain) == plain.intervals["index"].to_numpy()).all()
    plain.set_epoch(3)
    assert (order(plain) == plain.intervals["index"].to_numpy()).all()

    ds = make_ds(shuffle=True)
    e0 = order(ds)
    assert sorted(e0) == ds.intervals["index"].tolist() and not (e0 == np.sort(e0)).all()
    ds.set_epoch(1)
    e1 = order(ds)
    assert sorted(e1) == sorted(e0) and not (e1 == e0).all()
    ds.set_epoch(0)
    assert (order(ds) == e0).all()
    other = make_ds(shuffle=True)
    other.set_epoch(1)
    assert (order(other) == e1).all()
    assert not (order(make_ds(shuffle=True, seed=1)) == e0).all()
    assert_batch_equals_direct_call(ds, ds[2])


@pytest.mark.parametrize("prefetch", [1, 3, 100])
def test_dataset_batches_do_not_depend_on_prefetch_or_access_order(prefetch):
    ref = make_ds(shuffle=True, prefetch=1)
    ds = make_ds(shuffle=True, prefetch=prefetch)
    assert ds.prefetch == prefetch
    for i in [5, 0, 9, 1, 2, 5, 8]:
        for got, want in zip(ds[i][:2], ref[i][:2], strict=True):
            np.testing.assert_array_equal(got, want)
        pd.testing.assert_frame_equal(ds[i][2], ref[i][2])


def test_dataset_default_prefetch():
    iv = loci(10)
    assert ml.WindowDataset(iv, None, width=2048, batch_size=64).prefetch == 8
    assert ml.WindowDataset(iv, None, width=2048, batch_size=1024).prefetch == 1
    assert ml.WindowDataset(iv, None, width=200, batch_size=8).prefetch == 64
    big = pd.DataFrame({"chrom": ["chr1"], "start": [250_000], "end": [250_001]})
    assert ml.WindowDataset(big, None, width=400_000, batch_size=8).prefetch == 5
    assert ml.WindowDataset(big, None, width=400_000, batch_size=64).prefetch == 1


def _batch_digest(args):
    ds, epoch, i = args
    ds.set_epoch(epoch)
    x, y, meta = ds[i]
    return x.tobytes(), y.tobytes(), meta["index"].tolist(), pm.CONFIG["multitasking"], pm.CONFIG["progress"]


def test_dataset_same_batches_in_a_fork_pool(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    ds = make_ds(shuffle=True, prefetch=4)
    tasks = [(ds, e, i) for e in (0, 1) for i in range(len(ds))]
    serial = [_batch_digest(t)[:3] for t in tasks]
    assert pm.CONFIG["multitasking"] is True  # reading a batch leaves the configuration as it was
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(3, initializer=ml._worker_init) as pool:
        pooled = pool.map(_batch_digest, tasks, chunksize=1)
    assert [p[:3] for p in pooled] == serial
    assert all(p[3] is False and p[4] is False for p in pooled)  # the worker set-up of torch_loader
    with ctx.Pool(2) as pool:  # and without it
        assert [p[:3] for p in pool.map(_batch_digest, tasks[::3], chunksize=1)] == serial[::3]


def test_dataset_spec_round_trip(tmp_path):
    split = ml.gsplit_chroms(val=["chr2"])
    ds = make_ds(intervals=ml.gsample_tiles(1000, chroms=split.train), split=split, shuffle=True)
    spec = ds.spec
    assert spec["tracks"] == {"d": "dense_track", "d2": "dense_track * 2"}
    assert (spec["width"], spec["signal_width"], spec["binsize"], spec["batch_size"]) == (400, 200, 50, 32)
    assert spec["pymisha_version"] == pm.__version__ and spec["n_windows"] == len(ds.intervals)
    assert ml.ChromSplit.from_dict(spec["split"]) == split
    path = tmp_path / "spec.json"
    text = spec.to_json(str(path))
    assert json.loads(text) == dict(spec) == json.loads(path.read_text())
    assert make_ds().spec["split"] is None
    assert ml.WindowDataset(loci(5), "dense_track", width=100).spec["tracks"] == {"dense_track": "dense_track"}


def test_dataset_argument_errors():
    with pytest.raises(ValueError, match="does not divide"):
        make_ds(signal_width=210)
    with pytest.raises(ValueError, match="batch_size"):
        make_ds(batch_size=0)
    with pytest.raises(ValueError, match="empty"):
        make_ds(intervals=loci().iloc[:0])
    with pytest.raises(ValueError, match="ChromSplit"):
        make_ds(split={"train": ["chr1"]})


# ----------------------------------------------------------------------------- torch


def test_worker_order_keeps_prefetch_groups_in_one_worker():
    assert ml._worker_order(10, 4, 0) == list(range(10))
    assert ml._worker_order(10, 1, 4) == list(range(10))
    for n, p, w in [(10, 4, 2), (64, 8, 4), (7, 3, 16), (33, 8, 3)]:
        order = ml._worker_order(n, p, w)
        assert sorted(order) == list(range(n))
        if n % p == 0 and (n // p) % w == 0:  # full rounds: position j goes to worker j % w
            groups_of_worker = [{i // p for i in order[k::w]} for k in range(w)]
            assert sum(len(g) for g in groups_of_worker) == n // p
    assert ml._worker_order(8, 2, 2) == [0, 2, 1, 3, 4, 6, 5, 7]


def test_touch_tracks_leaves_config(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    ml._touch_tracks(make_ds())
    ml._touch_tracks(ml.WindowDataset(loci(5), None, width=100))
    assert pm.CONFIG["multitasking"] is True and pm.CONFIG["progress"] is False


@pytest.mark.parametrize("num_workers", [0, 2])
def test_torch_loader(num_workers, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    ds = make_ds(shuffle=True, prefetch=2)
    loader = ml.torch_loader(ds, num_workers=num_workers)
    assert len(loader) == len(ds)
    for epoch in (0, 1):
        ds.set_epoch(epoch)
        got = list(loader)
        assert len(got) == len(ds)
        order = ml._worker_order(len(ds), 2, num_workers)
        for i, (x, y, meta) in zip(order, got, strict=True):
            assert isinstance(x, torch.Tensor) and x.dtype == torch.uint8 and y.dtype == torch.float32
            want = ds[i]
            np.testing.assert_array_equal(x.numpy(), want[0])
            np.testing.assert_array_equal(y.numpy(), want[1])
            pd.testing.assert_frame_equal(meta, want[2])
    assert pm.CONFIG["multitasking"] is True
    with pytest.raises(ValueError, match="belong to the dataset"):
        ml.torch_loader(ds, batch_size=4)


def test_mutating_a_batch_does_not_change_prefetched_data():
    ds = ml.WindowDataset(pm.gintervals("chr1", 100, 200), "dense_track", width=100, binsize=50)
    x, y, meta = ds[0]
    original = x.copy(), y.copy(), meta.copy()
    x[:] = 0
    y[:] = -99
    meta["start"] = -1
    x, y, meta = ds[0]
    np.testing.assert_array_equal(x, original[0])
    np.testing.assert_array_equal(y, original[1])
    pd.testing.assert_frame_equal(meta, original[2])


def test_dataset_region_crops():
    iv = pd.DataFrame({"chrom": ["chr1"] * 4, "start": [1, 501, 901, 2000], "end": [1000, 701, 999, 2200]})
    ds = make_ds(intervals=iv, samples_per_region=5, batch_size=3, seed=SEED)
    assert ds.dropped["index"].tolist() == [1, 2]
    assert len(ds) == 4 and ds.spec["n_windows"] == 10
    assert ds.spec["samples_per_region"] == 5
    pd.testing.assert_frame_equal(ds.intervals[iv.columns], iv.iloc[[0, 3]].reset_index(drop=True))
    epochs = []
    for epoch in (0, 1, 0):
        ds.set_epoch(epoch)
        for batch in ds:
            assert_batch_equals_direct_call(ds, batch)
        meta = pd.concat([batch[2] for batch in ds])
        assert meta["index"].tolist() == [0, 3] * 5
        assert (meta.signal_start % 50 == 0).all()
        assert meta.signal_start.iloc[::2].between(100, 800).all()
        assert (meta.signal_start.iloc[1::2] == 2000).all()
        epochs.append(meta.start.tolist())
    assert epochs[0] == epochs[2] and epochs[0] != epochs[1]
    assert len(set(epochs[0][::2])) > 1
    with pytest.raises(ValueError, match="samples_per_region"):
        make_ds(intervals=iv, samples_per_region=0)


def test_dataset_sequence_crops():
    ds = ml.WindowDataset(pm.gintervals("chr1", 501, 602), width=101, binsize=50, samples_per_region=2)
    x, y, meta = ds[0]
    assert meta.start.tolist() == [501, 501] and y is None
    np.testing.assert_array_equal(x, pm.gseq_onehot(meta))


def test_dataset_padding_preserves_bin_offsets():
    iv = pd.DataFrame({"chrom": ["chr1"] * 4, "start": [1, 499999, 1000, 500500],
                       "end": [2, 500000, 1001, 500501], "strand": [1, -1, 1, 1]})
    ds = ml.WindowDataset(iv, "dense_track", width=301, signal_width=240, binsize=60, pad=True)
    x, y, meta = ds[0]
    assert ds.dropped.empty and ds.spec["pad"]
    np.testing.assert_array_equal(x, pm.gseq_onehot(meta, pad=True))
    assert not x[0, :, :150].any() and not x[1, :, :131].any() and not x[3].any()
    expected = np.full((4, 4), np.nan, dtype=np.float32)
    for i, row in enumerate(meta.itertuples()):
        lo = max(0, row.signal_start)
        hi = min(500000 // 60 * 60, row.signal_end)
        if lo < hi:
            bins = pm.gextract("dense_track", pm.gintervals(row.chrom, lo, hi), iterator=60)
            offset = (lo - row.signal_start) // 60
            expected[i, offset:offset + len(bins)] = bins["dense_track"]
        if row.strand == -1:
            expected[i] = expected[i, ::-1]
    np.testing.assert_array_equal(y[:, 0], expected)


def test_dataset_padding_keeps_crop_context():
    iv = pm.gintervals("chr1", 0, 200)
    ds = make_ds(intervals=iv, samples_per_region=1, pad=True)
    x, y, meta = ds[0]
    assert meta.start.tolist() == [-100]
    np.testing.assert_array_equal(x, pm.gseq_onehot(meta, pad=True))
    np.testing.assert_array_equal(y, pm.gextract_windows(iv, ds.tracks, width=200, binsize=50).y)
    seq = ml.WindowDataset(iv, width=401, pad=True)
    assert seq[0][1] is None
    np.testing.assert_array_equal(seq[0][0], pm.gseq_onehot(seq.intervals, pad=True))


def test_dataset_shift_and_reverse_complement():
    iv = pd.DataFrame({"chrom": ["chr1"] * 32, "start": np.arange(32) * 500 + 200,
                       "end": np.arange(32) * 500 + 201, "strand": ["-", "+"] * 16})
    ds = make_ds(intervals=iv, shift_max=15, reverse_complement=True, seed=SEED)
    assert ds.spec["shift_max"] == 15 and ds.spec["reverse_complement"]
    x, y, meta = ds[0]
    shifts = meta.start - (iv.start - 200)
    assert shifts.between(-15, 15).all() and shifts.min() < 0 < shifts.max()
    assert shifts.iloc[0] >= 0
    assert (meta.signal_start == iv.start - 100).all()
    flips = (meta.strand == -1) != (iv.strand == "-")
    assert flips.any() and not flips.all()
    seq = pm.gseq_onehot(iv.assign(start=meta.start, end=meta.end))
    signals = pm.gextract_windows(iv, ds.tracks, width=400, signal_width=200, binsize=50).y
    seq[flips] = seq[flips, ::-1, ::-1]
    signals[flips] = signals[flips, :, ::-1]
    np.testing.assert_array_equal(x, seq)
    np.testing.assert_array_equal(y, signals)
    assert x.flags.c_contiguous and y.flags.c_contiguous
    with pytest.raises(ValueError, match="shift_max"):
        make_ds(intervals=iv, shift_max=-1)


def test_dataset_augmented_crops_in_workers():
    iv = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 5000], "end": [205, 5500]})
    opts = {"intervals": iv, "samples_per_region": 12, "shift_max": 17, "reverse_complement": True,
                "seed": SEED, "shuffle": True, "batch_size": 4, "pad": True}
    ds = make_ds(**opts, prefetch=3)
    other = make_ds(**opts, prefetch=1)
    tasks = [(other, e, i) for e in (1, 0) for i in reversed(range(len(ds)))]
    expected = []
    for _, epoch, i in tasks:
        expected.append(_batch_digest((ds, epoch, i))[:3])
        x, y, meta = ds[i]
        shifted = meta.start + 100
        assert (shifted >= iv.start.to_numpy()[meta["index"]]).all()
        assert (shifted + 200 <= iv.end.to_numpy()[meta["index"]]).all()
        np.testing.assert_array_equal(x, pm.gseq_onehot(meta, pad=True))
        target = meta.assign(start=meta.signal_start, end=meta.signal_end)
        np.testing.assert_array_equal(y, pm.gextract_windows(target, ds.tracks, width=200, binsize=50).y)
    with multiprocessing.get_context("fork").Pool(2, initializer=ml._worker_init) as pool:
        assert [b[:3] for b in pool.map(_batch_digest, tasks, chunksize=1)] == expected


def test_dataset_ignores_the_signal_columns_of_its_input():
    """Another dataset's intervals carry its own signal window, which must not be read."""
    stale = ml.WindowDataset(pm.gintervals("chr1", 1000, 1400), "dense_track", width=400,
                             signal_width=150, binsize=50).intervals
    for pad in (False, True):
        kw = {"width": 400, "signal_width": 200, "binsize": 50, "pad": pad}
        x1, y1, m1 = ml.WindowDataset(stale[["chrom", "start", "end"]], "dense_track", **kw)[0]
        x2, y2, m2 = ml.WindowDataset(stale, "dense_track", **kw)[0]
        np.testing.assert_array_equal(x2, x1)
        np.testing.assert_array_equal(y2, y1)
        assert m2[["signal_start", "signal_end"]].equals(m1[["signal_start", "signal_end"]])
