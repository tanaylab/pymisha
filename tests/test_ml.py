"""Tests for pymisha.ml: chromosome splits, window samplers, WindowDataset and torch_loader."""

import json
import multiprocessing
from pathlib import Path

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
    return gc / np.where(acgt == 0, np.nan, acgt), (len(seqs[0]) - acgt) / len(seqs[0])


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
    for folds in (1, 2):  # test, validation and nothing to train on
        with pytest.raises(ValueError, match="folds must be a whole number of at least 3"):
            ml.gsplit_chroms(folds=folds)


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


@pytest.mark.parametrize("width", [3, 100, 1000])
def test_the_n_fraction_of_a_window_is_exact(monkeypatch, width):
    """A window of k N bases is kept by max_n_frac = k / width: the fraction was rounded up."""
    iv = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [width]})
    for k in range(width + 1):
        x = np.zeros((1, 4, width), dtype=np.uint8)
        x[0, 0, k:] = 1
        monkeypatch.setattr(ml, "gseq_onehot", lambda *args, **kwargs: x)
        assert ml._base_fractions(iv)[0][0] <= k / width, k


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


def test_matched_leaves_out_windows_rich_in_n():
    peaks = ml.gsample_tiles(2000, max_n_frac=0).iloc[::20]
    free = ml.gsample_matched(peaks, n_per=3, bins=4, max_n_frac=None)
    assert (gc_ref(free)[1] > 0.1).any()  # the test genome has N runs, and nothing else keeps them out
    for kw, limit in (({}, 0.1), ({"max_n_frac": 0}, 0)):
        neg = ml.gsample_matched(peaks, n_per=3, bins=4, **kw)
        assert len(neg) == 3 * len(peaks)
        assert (gc_ref(neg)[1] <= limit).all()
    with pytest.raises(ValueError, match="max_n_frac"):
        ml.gsample_matched(peaks, max_n_frac=1.5)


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


# --------------------------------------------------------------- targets written by gextract_to_npy


@pytest.fixture(scope="module")
def npy(tmp_path_factory):
    """The two track expressions of make_ds, exported genome-wide in 50 bp bins."""
    return pm.gextract_to_npy(["dense_track", "dense_track * 2"], 50,
                              str(tmp_path_factory.mktemp("targets") / "arrays"))


def assert_same_batches(a, b):
    assert len(a) == len(b)
    for i in range(len(a)):
        xa, ya, ma = a[i]
        xb, yb, mb = b[i]
        np.testing.assert_array_equal(xa, xb)
        np.testing.assert_array_equal(ya, yb)
        pd.testing.assert_frame_equal(ma, mb)
        assert xb.flags.c_contiguous and yb.flags.c_contiguous
        assert xb.dtype == np.uint8 and yb.dtype == np.float32


def test_dataset_targets_equal_the_tracks(npy):
    tracks = {"d": "dense_track", "d2": "dense_track * 2"}
    assert_same_batches(make_ds(shuffle=True), make_ds(shuffle=True, tracks=tracks, targets=npy))
    # the columns are chosen and renamed by the names metadata.json gives them
    one = make_ds(tracks={"only": "dense_track * 2"}, targets=npy)
    np.testing.assert_array_equal(one[0][1][:, 0], make_ds()[0][1][:, 1])
    # without tracks, every column of the export, in its order
    every = make_ds(tracks=None, targets=npy)
    assert every.tracks == {"dense_track": "dense_track", "dense_track * 2": "dense_track * 2"}
    np.testing.assert_array_equal(every[0][1], make_ds()[0][1])
    assert every.targets == npy


def test_dataset_targets_pad_crops_shifts_and_flips(npy):
    edge = pd.DataFrame({"chrom": ["chr1"] * 4, "start": [1, 499_999, 1000, 500_500],
                         "end": [2, 500_000, 1001, 500_501], "strand": [1, -1, 1, 1]})
    regions = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [1000, 5000],
                            "end": [20_000, 25_000], "strand": [1, -1]})
    tracks = {"d": "dense_track", "d2": "dense_track * 2"}
    for rows, options in ((edge, {"pad": True}),
                          (edge, {"pad": True, "shift_max": 15, "reverse_complement": True, "seed": SEED}),
                          (regions, {"samples_per_region": 4, "batch_size": 3, "seed": SEED}),
                          (regions, {"samples_per_region": 4, "shift_max": 9, "reverse_complement": True,
                                     "seed": SEED})):
        a = make_ds(intervals=rows, **options)
        b = make_ds(intervals=rows, tracks=tracks, targets=npy, **options)
        for epoch in (0, 1):
            a.set_epoch(epoch)
            b.set_epoch(epoch)
            assert_same_batches(a, b)
    # a window wholly past the chromosome end has no bin in the arrays
    y = make_ds(intervals=edge.iloc[[3]], pad=True, tracks={"d": "dense_track"}, targets=npy)[0][1]
    assert np.isnan(y).all()


def test_dataset_targets_leave_out_the_partial_last_bin(tmp_path):
    """60 does not divide the chromosomes: as when the tracks are read, a bin the chromosome
    covers in part is NaN, although the export holds a value for it."""
    expr = "np.nan_to_num(dense_track) + 1"
    out = pm.gextract_to_npy(expr, 60, str(tmp_path / "arrays"), colnames=["filled"])
    assert np.load(Path(out) / "chr1.npy", mmap_mode="r")[-1] == 1     # the partial bin has a value
    iv = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [1, 499_999], "end": [2, 500_000],
                       "strand": [1, -1]})
    kw = {"width": 301, "signal_width": 240, "binsize": 60, "pad": True}
    tracks = ml.WindowDataset(iv, {"filled": expr}, **kw)[0]
    cached = ml.WindowDataset(iv, "filled", targets=out, **kw)[0]
    np.testing.assert_array_equal(tracks[1], cached[1])
    assert np.isnan(cached[1]).any()


def test_dataset_targets_of_virtual_tracks(tmp_path):
    with pm.gwith_vtracks():
        pm.gvtrack_create("v_sum", "dense_track", func="sum", sshift=-70, eshift=30)
        pm.gvtrack_create("v_cg", None, func="kmer.count", kmer="CG", strand=1)
        tracks = {"s": "v_sum", "g": "np.log1p(v_cg)"}
        out = pm.gextract_to_npy(list(tracks.values()), 50, str(tmp_path / "arrays"))
        options = {"tracks": tracks, "shuffle": True, "shift_max": 7, "reverse_complement": True, "seed": SEED}
        a, b = make_ds(**options), make_ds(targets=out, **options)
        assert "vtracks" in a.spec and "vtracks" not in b.spec
        for epoch in (0, 1):
            a.set_epoch(epoch)
            b.set_epoch(epoch)
            assert_same_batches(a, b)


def test_dataset_targets_path_is_absolute(npy, tmp_path, monkeypatch):
    monkeypatch.chdir(Path(npy).parent)
    ds = make_ds(tracks={"d": "dense_track"}, targets=Path(npy).name)
    assert ds.targets == npy and ds.spec["targets"] == npy
    monkeypatch.chdir(tmp_path)
    back = ml.WindowDataset.from_spec(ds.spec, loci())
    np.testing.assert_array_equal(back[0][1], ds[0][1])


def test_dataset_targets_with_the_least_metadata(npy, tmp_path):
    """A directory whose metadata.json holds only the format, the names, the bin size and the
    chromosomes, with arrays that stop before the chromosome ends."""
    arrays = tmp_path / "short"
    arrays.mkdir()
    np.save(arrays / "chr1.npy", np.load(Path(npy) / "chr1.npy", mmap_mode="r")[:200])
    (arrays / "metadata.json").write_text(json.dumps(
        {"format": "npy-dir-v1", "track_names": ["dense_track", "dense_track * 2"],
         "bin_size": 50, "chromosomes": ["chr1"]}))
    iv = pm.gintervals(["chr1", "chr1"], [1000, 400_000], [1300, 400_300])
    tracks = {"d": "dense_track", "d2": "dense_track * 2"}
    y = make_ds(intervals=iv, tracks=tracks, targets=str(arrays))[0][1]
    np.testing.assert_array_equal(y[0], make_ds(intervals=iv)[0][1][0])
    assert np.isnan(y[1]).all()           # past the rows the arrays hold


def test_dataset_targets_in_a_fork_pool(npy):
    """A dataset of targets is picklable and its batches are the same in another process."""
    ds = make_ds(tracks={"d": "dense_track"}, targets=npy, shuffle=True, prefetch=2)
    tasks = [(ds, e, i) for e in (0, 1) for i in range(len(ds))]
    serial = [_batch_digest(t)[:3] for t in tasks]
    with multiprocessing.get_context("fork").Pool(2, initializer=ml._worker_init) as pool:
        assert [p[:3] for p in pool.map(_batch_digest, tasks, chunksize=1)] == serial
    ml._touch_tracks(ds)        # torch_loader maps the arrays before it forks its workers
    assert {chrom for _, chrom in ds._target_arrays} == set(ds.intervals["chrom"])


def test_dataset_targets_errors(npy, tmp_path):
    tracks = {"d": "dense_track"}
    with pytest.raises(ValueError, match="bins of 50 bp"):
        make_ds(binsize=100, signal_width=400, tracks=tracks, targets=npy)
    with pytest.raises(ValueError, match="no column"):
        make_ds(tracks={"d": "no_such_track"}, targets=npy)
    with pytest.raises(FileNotFoundError, match="metadata.json"):
        make_ds(tracks=tracks, targets=str(tmp_path))
    with pytest.raises(ValueError, match="zarr"):
        make_ds(tracks=tracks, targets=str(tmp_path / "x.zarr"))
    on_chr1 = pm.gintervals(["chr1", "chr1"], [1000, 2000], [1300, 2300])
    one_chrom = pm.gextract_to_npy("dense_track", 50, str(tmp_path / "one"),
                                   intervals=pm.gintervals("chr1", 0, 500_000))
    make_ds(intervals=on_chr1, tracks=tracks, targets=one_chrom)
    with pytest.raises(ValueError, match="no array for chr2"):
        make_ds(intervals=pm.gintervals("chr2", 1000, 1300), tracks=tracks, targets=one_chrom)
    meta = json.loads((Path(npy) / "metadata.json").read_text())
    other = tmp_path / "other"
    other.mkdir()
    (other / "metadata.json").write_text(json.dumps({**meta, "chrom_sizes": {"chr1": 123}}))
    with pytest.raises(ValueError, match="a 123 bp chr1.*another genome"):
        make_ds(intervals=on_chr1, tracks=tracks, targets=str(other))
    # without chrom_sizes: an array with more bins than the chromosome has
    longer = tmp_path / "longer"
    longer.mkdir()
    np.save(longer / "chr1.npy", np.zeros((10_001, 2), dtype=np.float32))
    (longer / "metadata.json").write_text(json.dumps(
        {"format": "npy-dir-v1", "track_names": ["dense_track", "dense_track * 2"], "bin_size": 50,
         "chromosomes": ["chr1"]}))
    with pytest.raises(ValueError, match="10001 bins of chr1.*another genome"):
        make_ds(intervals=on_chr1, tracks=tracks, targets=str(longer))
    np.save(longer / "chr1.npy", np.zeros((10_000, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        make_ds(intervals=on_chr1, tracks={"d": "dense_track * 2"}, targets=str(longer))


def test_dataset_targets_spec_round_trip(npy):
    tracks = {"d": "dense_track", "d2": "dense_track * 2"}
    ds = make_ds(tracks=tracks, targets=npy, shuffle=True)
    spec = ds.spec
    assert spec["targets"] == npy and spec["tracks"] == tracks and "vtracks" not in spec
    assert_same_batches(ds, ml.WindowDataset.from_spec(json.loads(spec.to_json()), loci(), shuffle=True))


# ----------------------------------------------------------------------------- spec and from_spec


def define_vtracks():
    """One virtual track of each kind a spec must hold, over the test database."""
    pssm = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.25, 0.25, 0.25, 0.25]])
    source = pd.DataFrame({"chrom": "chr1", "start": [0, 1000], "end": [500, 2000], "v": [1.0, 2.0]})
    pm.gvtrack_create("v_sum", "dense_track", func="sum", sshift=-20, eshift=20)
    pm.gvtrack_create("v_quantile", "dense_track", func="quantile", params=0.5)
    pm.gvtrack_create("v_kmer", None, func="kmer.count", kmer="CG", strand=1)
    pm.gvtrack_create("v_pwm", None, func="pwm", pssm=pssm, bidirect=True, prior=0.01)
    pm.gvtrack_create("v_filtered", "dense_track", func="avg")
    pm.gvtrack_filter("v_filtered", pm.gintervals("chr1", 0, 100_000))
    pm.gvtrack_create("v_intervals", source, func="avg")
    pm.gvtrack_create("v_slice", src="array_track")
    pm.gvtrack_array_slice("v_slice", slice=["col1"], func="avg")
    # gvtrack_create stores spat_min and spat_max as anchors, not as the positions it is given
    pm.gvtrack_create("v_spat", None, func="pwm.max", pssm=pssm, spat_min=3, spat_max=40)
    # edits of the genome are stored as the bases they write, and anchor=None is not the default
    edits = pd.concat([pm.gseq_edit_insert(pm.gintervals("chr1", 1010, 1011), "CGCG"),
                       pm.gseq_edit_delete(pm.gintervals("chr1", 3000, 3010))])
    pm.gvtrack_create("v_edits", None, func="kmer.count", kmer="CG", strand=1, edits=edits, anchor=None)
    return {"a": "v_sum", "b": "np.log2(1 + v_quantile)", "c": "v_kmer", "d": "v_pwm",
            "e": "v_filtered", "f": "v_intervals", "g": "v_slice", "h": "v_spat", "i": "v_edits"}


VTRACKS = ["v_sum", "v_quantile", "v_kmer", "v_pwm", "v_filtered", "v_intervals", "v_slice", "v_spat", "v_edits"]


def test_dataset_spec_records_virtual_tracks(tmp_path):
    with pm.gwith_vtracks():
        tracks = define_vtracks()
        ds = make_ds(tracks=tracks, intervals=loci(20))
        spec = ds.spec
        text = spec.to_json(str(tmp_path / "spec.json"))
    assert list(spec["vtracks"]) == VTRACKS
    written = json.loads(text)["vtracks"]
    assert written["v_sum"] == {"src": "dense_track", "func": "sum", "sshift": -20, "eshift": 20}
    assert written["v_quantile"]["params"] == 0.5
    assert written["v_kmer"]["kmer"] == "CG"
    assert written["v_pwm"]["pssm"][0] == [0.7, 0.1, 0.1, 0.1]
    assert written["v_filtered"]["filter"] == {"chrom": ["chr1"], "start": [0], "end": [100_000]}
    assert written["v_intervals"]["src"]["value"] == [1.0, 2.0]
    assert written["v_slice"]["slice"] == {"slice": [1], "func": "avg", "params": None}
    assert written["v_edits"]["anchor"] is None and "op" not in written["v_edits"]["edits"]
    assert "filter_key" not in written["v_filtered"] and "kind" not in written["v_slice"]
    # a dataset over tracks alone records no definitions
    assert "vtracks" not in make_ds().spec


def test_spec_lists_virtual_tracks_in_the_order_they_were_created():
    with pm.gwith_vtracks():
        pm.gvtrack_create("v_first", "dense_track", func="max")
        pm.gvtrack_create("v_second", "dense_track", func="min")
        spec = make_ds(tracks={"a": "v_second", "b": "v_first + v_second"}).spec
    assert list(spec["vtracks"]) == ["v_first", "v_second"]


def test_dataset_from_spec_creates_the_virtual_tracks(tmp_path):
    # random windows, and two that read the edits of v_edits
    windows = pd.concat([loci(20), pm.gintervals("chr1", [900, 2900], [1300, 3300])], ignore_index=True)
    with pm.gwith_vtracks():
        ds = make_ds(tracks=define_vtracks(), intervals=windows, shuffle=True)
        ds.spec.to_json(str(tmp_path / "spec.json"))
        wanted = [ds[i] for i in range(len(ds))]
    assert pm.gvtrack_ls() == []
    with pm.gwith_vtracks():
        back = ml.WindowDataset.from_spec(str(tmp_path / "spec.json"), windows)
        assert pm.gvtrack_ls() == VTRACKS
        assert pm.gvtrack_info("v_sum")["sshift"] == -20
        assert pm.gvtrack_info("v_edits")["anchor"] is None
        assert len(pm.gvtrack_info("v_filtered")["filter"]) == 1
        assert back.shuffle and back.width == 400 and back.binsize == 50 and back.signal_width == 200
        for i, (x, y, meta) in enumerate(wanted):
            np.testing.assert_array_equal(back[i][0], x)
            np.testing.assert_array_equal(back[i][1], y)
            pd.testing.assert_frame_equal(back[i][2], meta)


def test_from_spec_options_and_errors(tmp_path):
    split = ml.gsplit_chroms(val=["chr2"])
    tiles = ml.gsample_tiles(1000, chroms=split.train)
    spec = dict(make_ds(intervals=tiles, split=split, pad=True).spec)
    ds = ml.WindowDataset.from_spec(spec, tiles, batch_size=8)
    assert ds.batch_size == 8 and ds.pad and ds.split == split and ds.tracks == spec["tracks"]
    # a spec written by 0.36 or earlier names its virtual tracks in the expressions only
    with pm.gwith_vtracks():
        pm.gvtrack_create("v_old", "dense_track", func="max")
        old = {k: v for k, v in make_ds(tracks={"m": "v_old"}).spec.items() if k != "vtracks"}
        back = ml.WindowDataset.from_spec(old, tiles)
        assert back.tracks == {"m": "v_old"} and back.width == 400 and pm.gvtrack_ls() == ["v_old"]
    with pytest.raises(ValueError, match="WindowDataset.spec"):
        ml.WindowDataset.from_spec({"nothing": 1}, tiles)


def test_from_spec_refuses_a_virtual_track_it_cannot_create_as_recorded():
    """gvtrack_filter merges overlapping intervals, so this filter cannot be the one of a virtual
    track: the virtual track is removed and from_spec raises."""
    spec = dict(make_ds(tracks={"m": "v_masked"}).spec)
    spec["vtracks"] = {"v_masked": {"src": "dense_track", "func": "avg", "sshift": 0, "eshift": 0,
                                    "filter": {"chrom": ["chr1", "chr1"], "start": [0, 50], "end": [100, 200]}}}
    with pm.gwith_vtracks():
        with pytest.raises(ValueError, match="'v_masked' was not created as the spec records it: filter"):
            ml.WindowDataset.from_spec(spec, loci(8))
        assert pm.gvtrack_ls() == []


def test_spec_of_a_model_virtual_track_names_it_without_a_definition():
    class GcModel:
        seq_len, bin_size, track_names = 64, 16, ["gc"]

        def score(self, codes):
            gc = (codes == 1) | (codes == 2)
            return gc[:, 16:48].reshape(len(codes), 2, 16).mean(axis=2)[:, :, None]

    windows = loci(8)
    with pm.gwith_vtracks():
        pm.gvtrack_create("v_model", GcModel())
        pm.gvtrack_create("v_plain", "dense_track", func="avg")
        spec = dict(make_ds(tracks={"m": "v_model", "p": "v_plain"}, intervals=windows).spec)
        assert spec["vtracks"] == {"v_model": None,
                                   "v_plain": {"src": "dense_track", "func": "avg",
                                               "sshift": 0, "eshift": 0}}
        assert json.loads(json.dumps(spec))["vtracks"]["v_model"] is None
    with pm.gwith_vtracks():
        with pytest.raises(ValueError, match="'v_model' without its definition"):
            ml.WindowDataset.from_spec(spec, windows)
        pm.gvtrack_create("v_model", GcModel())      # the session's own model is kept
        ds = ml.WindowDataset.from_spec(spec, windows)
        assert ds[0][1].shape[1] == 2


def test_from_spec_rebuilds_a_potts_virtual_track_without_couplings():
    """JSON writes the empty couplings of a model of independent positions as [], which has no
    columns; from_spec gives them their shapes back."""
    e = np.random.default_rng(SEED).normal(size=(4, 4))
    windows = loci(8)
    with pm.gwith_vtracks():
        pm.gvtrack_create("v_sites", None, func="potts.max", e=e)
        ds = make_ds(tracks={"s": "v_sites"}, intervals=windows)
        spec = json.loads(ds.spec.to_json())
        wanted = ds[0][1]
    assert spec["vtracks"]["v_sites"]["J"] == [] and spec["vtracks"]["v_sites"]["pairs"] == []
    with pm.gwith_vtracks():
        back = ml.WindowDataset.from_spec(spec, windows)
        info = pm.gvtrack_info("v_sites")
        assert info["J"].shape == (0, 16) and info["pairs"].shape == (0, 2)
        np.testing.assert_array_equal(back[0][1], wanted)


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


def test_torch_loader_with_a_bin_size_per_track():
    torch = pytest.importorskip("torch")
    ds = make_ds(binsize={"d": 50, "d2": 1}, batch_size=16)
    x, y, meta = next(iter(ml.torch_loader(ds)))
    assert isinstance(x, torch.Tensor) and isinstance(y, dict) and sorted(y) == [1, 50]
    for size, array in ds[0][1].items():
        assert isinstance(y[size], torch.Tensor) and y[size].dtype == torch.float32
        np.testing.assert_array_equal(y[size].numpy(), array)


def test_torch_loader_over_targets(npy, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    ds = make_ds(tracks={"d": "dense_track"}, targets=npy, shuffle=True, prefetch=2)
    loader = ml.torch_loader(ds, num_workers=2)
    for i, (x, y, _) in zip(ml._worker_order(len(ds), 2, 2), loader, strict=True):
        np.testing.assert_array_equal(x.numpy(), ds[i][0])
        np.testing.assert_array_equal(y.numpy(), ds[i][1])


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


def test_dataset_drops_the_signal_columns_of_its_input_in_crop_mode_and_without_tracks():
    """Crop regions and a dataset without tracks have no signal window of their own to write in
    those columns: the input's, which describe other windows, are not kept either."""
    stale = ml.WindowDataset(pm.gintervals("chr1", [1000, 5000], [3000, 7000]), "dense_track", width=400,
                             signal_width=150, binsize=50).intervals.drop(columns="index")
    stale = stale.assign(score=[1.5, 2.5])
    signal = {"signal_start", "signal_end"}
    crop = ml.WindowDataset(stale, "dense_track", width=400, signal_width=200, binsize=50,
                            samples_per_region=2, batch_size=4, seed=SEED)
    assert not signal & set(crop.intervals.columns) and "score" in crop.intervals.columns
    x, y, meta = crop[0]
    regions = stale.iloc[meta["index"].to_numpy()]
    assert (meta["signal_end"] - meta["signal_start"] == 200).all() and (meta["signal_start"] % 50 == 0).all()
    assert (meta["signal_start"].to_numpy() >= regions["start"].to_numpy()).all()
    assert (meta["signal_end"].to_numpy() <= regions["end"].to_numpy()).all()
    sequence_only = ml.WindowDataset(stale, None, width=400, batch_size=4)
    assert not signal & set(sequence_only.intervals.columns) and "score" in sequence_only.intervals.columns
    assert not signal & set(sequence_only[0][2].columns)


# ----------------------------------------------------------------------------- strand pairs


@pytest.mark.parametrize("pad", [False, True])
def test_dataset_strand_pairs_swap_the_flipped_tracks(pad):
    iv = pd.DataFrame({"chrom": ["chr1"] * 16, "start": np.arange(16) * 500 + 1000,
                       "end": np.arange(16) * 500 + 1001, "strand": [1, -1] * 8})
    tracks = {"plus": "dense_track", "minus": "dense_track * 2", "atac": "dense_track * 3"}
    args = {"intervals": iv, "tracks": tracks, "reverse_complement": True, "seed": SEED,
            "batch_size": 16, "pad": pad}
    plain = make_ds(**args)
    paired = make_ds(**args, strand_pairs=[("plus", "minus")])
    x0, y0, meta0 = plain[0]
    x, y, meta = paired[0]
    pd.testing.assert_frame_equal(meta, meta0)     # the draws do not change
    np.testing.assert_array_equal(x, x0)
    flipped = meta["strand"].to_numpy() == -1
    assert flipped.any() and not flipped.all()
    want = y0.copy()
    want[flipped] = want[flipped][:, [1, 0, 2]]
    assert not np.array_equal(y, y0)
    np.testing.assert_array_equal(y, want)
    # a pair may also be given as the positions of its tracks
    np.testing.assert_array_equal(make_ds(**args, strand_pairs=[(0, 1)])[0][1], y)
    assert paired.spec["strand_pairs"] == [["plus", "minus"]]
    assert "strand_pairs" not in plain.spec


def test_dataset_strand_pairs_swap_minus_strand_rows():
    """Without a drawn flip the rows of strand -1 are the flipped ones, and a drawn flip of such a
    row leaves it on the plus strand, so nothing is swapped."""
    iv = pd.DataFrame({"chrom": ["chr1"] * 8, "start": np.arange(8) * 500 + 1000,
                       "end": np.arange(8) * 500 + 1001, "strand": [1, -1] * 4})
    tracks = {"plus": "dense_track", "minus": "dense_track * 2"}
    base = make_ds(intervals=iv, tracks=tracks, batch_size=8)
    paired = make_ds(intervals=iv, tracks=tracks, batch_size=8, strand_pairs=[("plus", "minus")])
    want = base[0][1].copy()
    minus = iv["strand"].to_numpy() == -1
    want[minus] = want[minus][:, [1, 0]]
    np.testing.assert_array_equal(paired[0][1], want)
    flipped = make_ds(intervals=iv, tracks=tracks, batch_size=8, reverse_complement=True, seed=SEED,
                      strand_pairs=[("plus", "minus")])
    _, y, meta = flipped[0]
    swapped = meta["strand"].to_numpy() == -1
    assert (swapped != minus).any()               # some rows changed orientation
    want = base[0][1].copy()
    want[minus] = want[minus][:, :, ::-1]         # the unflipped reads, on the plus strand
    want[swapped] = want[swapped][:, [1, 0], ::-1]
    np.testing.assert_array_equal(y, want)


def test_dataset_strand_pairs_errors():
    tracks = {"plus": "dense_track", "minus": "dense_track", "atac": "dense_track"}
    for pairs, message in (
        ([("plus", "minus"), ("minus", "atac")], "more than one strand pair"),
        ([("plus", "plus")], "two different tracks"),
        ([("plus", "minus", "atac")], "two different tracks"),
        ([("plus", "nope")], "does not have"),
        ([("plus", 7)], "past the 3 tracks"),
    ):
        with pytest.raises(ValueError, match=message):
            make_ds(tracks=tracks, strand_pairs=pairs)
    with pytest.raises(ValueError, match="one bin size"):
        make_ds(tracks=tracks, binsize={"plus": 50, "minus": 100, "atac": 50},
                strand_pairs=[("plus", "minus")])
    with pytest.raises(ValueError, match="strand_pairs needs tracks"):
        ml.WindowDataset(loci(4), None, width=100, strand_pairs=[("a", "b")])


# ----------------------------------------------------------------------------- bin sizes


def test_dataset_reads_each_track_at_its_own_bin_size():
    iv = loci(40)
    tracks = {"coarse": "dense_track", "wide": "dense_track * 2", "fine": "dense_track * 3"}
    sizes = {"coarse": 50, "wide": 100, "fine": 1}
    ds = ml.WindowDataset(iv, tracks, width=400, signal_width=200, binsize=sizes, batch_size=8,
                          prefetch=2)
    x, y, meta = ds[0]
    assert list(y) == [50, 100, 1]
    assert (y[50].shape, y[100].shape, y[1].shape) == ((8, 1, 4), (8, 1, 2), (8, 1, 200))
    # every window is on the grid of all the bin sizes
    assert (meta["signal_start"] % 100 == 0).all()
    for i in range(len(ds)):
        x, y, meta = ds[i]
        np.testing.assert_array_equal(x, pm.gseq_onehot(meta[["chrom", "start", "end"]]))
        for size, name in ((50, "coarse"), (100, "wide"), (1, "fine")):
            w = pm.gextract_windows(meta[["chrom", "start", "end"]], {name: tracks[name]}, width=400,
                                    binsize=size, signal_width=200)
            np.testing.assert_array_equal(y[size], w.y)
            assert y[size].flags.c_contiguous and y[size].dtype == np.float32
    assert ds.spec["binsize"] == sizes and json.loads(ds.spec.to_json())["binsize"]["fine"] == 1
    # a batch is a copy: changing it does not change the prefetched one
    ds[0][1][50][:] = -99
    assert not (ds[0][1][50] == -99).any()
    # one bin size, given as a dict: y is still a dict
    one = ml.WindowDataset(iv, {"coarse": "dense_track"}, width=400, signal_width=200,
                           binsize={"coarse": 50})[0][1]
    assert list(one) == [50]


def test_dataset_bin_sizes_with_padding_and_crops():
    iv = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 2000], "end": [600, 2600]})
    tracks = {"coarse": "dense_track", "fine": "dense_track * 2"}
    ds = ml.WindowDataset(iv, tracks, width=400, signal_width=200, binsize={"coarse": 50, "fine": 1},
                          samples_per_region=3, pad=True, batch_size=6, seed=SEED)
    x, y, meta = ds[0]
    assert (meta["signal_start"] % 50 == 0).all()
    np.testing.assert_array_equal(x, pm.gseq_onehot(meta, pad=True))
    target = meta.assign(start=meta["signal_start"], end=meta["signal_end"])
    for size, name in ((50, "coarse"), (1, "fine")):
        w = pm.gextract_windows(target, {name: tracks[name]}, width=200, binsize=size, sequence=False)
        np.testing.assert_array_equal(y[size], w.y)


def test_dataset_bin_size_errors():
    tracks = {"a": "dense_track", "b": "dense_track"}
    with pytest.raises(ValueError, match="gives no bin size for b"):
        make_ds(tracks=tracks, binsize={"a": 50})
    with pytest.raises(ValueError, match="does not have: c"):
        make_ds(tracks=tracks, binsize={"a": 50, "b": 50, "c": 50})
    with pytest.raises(ValueError, match="does not divide"):
        make_ds(tracks=tracks, binsize={"a": 50, "b": 32})
    with pytest.raises(ValueError, match="whole number"):
        make_ds(tracks=tracks, binsize={"a": 50, "b": 0})
    with pytest.raises(ValueError, match="binsize names tracks, but the dataset has none"):
        ml.WindowDataset(loci(4), None, width=100, binsize={"a": 50})


# ----------------------------------------------------------------------------- shifted tracks


def test_dataset_shift_tracks_follow_the_sequence():
    iv = pd.DataFrame({"chrom": ["chr1"] * 16, "start": np.arange(16) * 500 + 1000,
                       "end": np.arange(16) * 500 + 1001})
    tracks = {"binned": "dense_track", "per_base": "dense_track * 2"}
    ds = ml.WindowDataset(iv, tracks, width=400, signal_width=200, batch_size=16, seed=SEED,
                          binsize={"binned": 50, "per_base": 1}, shift_max=11, shift_tracks=["per_base"])
    x, y, meta = ds[0]
    moved = meta["start"] + 400 // 2 - 200 // 2
    assert (moved != meta["signal_start"]).any()
    np.testing.assert_array_equal(x, pm.gseq_onehot(meta))
    fixed = meta.assign(start=meta["signal_start"], end=meta["signal_end"])
    np.testing.assert_array_equal(y[50], pm.gextract_windows(fixed, {"binned": tracks["binned"]},
                                                             width=200, binsize=50, sequence=False).y)
    np.testing.assert_array_equal(y[1], pm.gextract_windows(meta.assign(start=moved, end=moved + 200),
                                                            {"per_base": tracks["per_base"]}, width=200,
                                                            binsize=1, sequence=False).y)
    assert ds.spec["shift_tracks"] == ["per_base"]
    # without shift_tracks both are read at the fixed signal window
    same = ml.WindowDataset(iv, tracks, width=400, signal_width=200, batch_size=16, seed=SEED,
                            binsize={"binned": 50, "per_base": 1}, shift_max=11)
    np.testing.assert_array_equal(same[0][1][1],
                                  pm.gextract_windows(fixed, {"per_base": tracks["per_base"]}, width=200,
                                                      binsize=1, sequence=False).y)


def test_dataset_shifted_track_past_a_chromosome_end():
    iv = pd.DataFrame({"chrom": ["chr1"], "start": [60], "end": [61]})
    ds = ml.WindowDataset(iv, {"binned": "dense_track", "per_base": "dense_track"}, width=400,
                          signal_width=200, binsize={"binned": 50, "per_base": 1}, pad=True,
                          shift_max=13, shift_tracks=["per_base"], seed=SEED, batch_size=1)
    x, y, meta = ds[0]
    start = int(meta["start"].iloc[0]) + 400 // 2 - 200 // 2
    assert start < 0
    expected = np.full(200, np.nan, dtype=np.float32)
    inside = pm.gextract("dense_track", pm.gintervals("chr1", max(0, start), start + 200), iterator=1)
    expected[inside["start"].to_numpy() - start] = inside["dense_track"].to_numpy()
    np.testing.assert_allclose(y[1][0, 0], expected, equal_nan=True, rtol=1e-6)


def test_dataset_shift_tracks_errors():
    tracks = {"a": "dense_track", "b": "dense_track"}
    with pytest.raises(ValueError, match="all or none"):
        make_ds(tracks=tracks, shift_tracks=["a"])
    with pytest.raises(ValueError, match="does not have"):
        make_ds(tracks=tracks, binsize={"a": 50, "b": 1}, shift_tracks=["c"])
    with pytest.raises(ValueError, match="shift_tracks needs tracks"):
        ml.WindowDataset(loci(4), None, width=100, shift_tracks=["a"])


# ----------------------------------------------------------------------------- ranks


@pytest.mark.parametrize("opts", [{}, {"samples_per_region": 3, "shift_max": 9,
                                       "reverse_complement": True, "pad": True}])
def test_dataset_ranks_split_the_epoch(opts):
    iv = loci(25, width=600) if opts else loci(50)
    args = {"intervals": iv, "shuffle": True, "batch_size": 1, "seed": SEED, **opts}
    full = make_ds(**args)
    for world_size in (2, 3):
        parts = [make_ds(**args, rank=r, world_size=world_size) for r in range(world_size)]
        assert sum(len(p) for p in parts) == len(full)
        assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1
        for epoch in (0, 1):
            seen = []
            for r, part in enumerate(parts):
                part.set_epoch(epoch)
                full.set_epoch(epoch)
                for j in range(len(part)):
                    x, y, meta = part[j]
                    fx, fy, fmeta = full[r + j * world_size]
                    np.testing.assert_array_equal(x, fx)
                    np.testing.assert_array_equal(y, fy)
                    pd.testing.assert_frame_equal(meta, fmeta)
                    seen.append(int(meta["index"].iloc[0]))
            assert sorted(seen) == sorted(np.concatenate([m["index"].to_numpy() for _, _, m in full]))


def test_dataset_rank_batches_and_errors():
    iv = loci(50)
    assert len(make_ds(intervals=iv, batch_size=4)) == 13
    parts = [make_ds(intervals=iv, batch_size=4, rank=r, world_size=3) for r in range(3)]
    assert [len(p) for p in parts] == [5, 5, 4]            # 17, 17 and 16 windows
    assert [len(make_ds(intervals=iv, batch_size=4, rank=r, world_size=3, drop_last=True))
            for r in range(3)] == [4, 4, 4]
    assert parts[1].spec["rank"] == 1 and parts[1].spec["world_size"] == 3
    assert parts[1].spec["n_windows"] == 50               # the whole epoch, over all the ranks
    assert "rank" not in make_ds(intervals=iv).spec
    with pytest.raises(ValueError, match="rank"):
        make_ds(intervals=iv, rank=3, world_size=3)
    with pytest.raises(ValueError, match="world_size"):
        make_ds(intervals=loci(4), world_size=5)
    with pytest.raises(ValueError, match="world_size"):
        make_ds(intervals=iv, world_size=0)


@pytest.mark.parametrize(("n", "world_size", "batch_size"),
                         [(7, 2, 1), (7, 2, 2), (7, 2, 4), (255, 2, 64), (255, 4, 64), (50, 3, 4)])
def test_dataset_ranks_with_drop_last_have_equal_batch_counts(n, world_size, batch_size):
    """With drop_last every rank reads n // world_size windows of the epoch's order, as
    DistributedSampler(drop_last=True) does, so a step that synchronizes the ranks is taken
    equally often by each. A share of one more window could make one more batch (7 windows,
    2 ranks, batches of 2: 2 batches and 1)."""
    tiles = ml.gsample_tiles(400, chroms=["chr1"]).iloc[:n]
    full = make_ds(intervals=tiles, batch_size=1, shuffle=True, seed=SEED)
    assert len(full) == n
    for epoch in (0, 1):
        full.set_epoch(epoch)
        order = [int(full[i][2]["index"].iloc[0]) for i in range(n)]
        kept = order[:n - n % world_size]
        seen = []
        for r in range(world_size):
            ds = make_ds(intervals=tiles, batch_size=batch_size, shuffle=True, seed=SEED, drop_last=True,
                         rank=r, world_size=world_size)
            ds.set_epoch(epoch)
            assert len(ds) == n // world_size // batch_size
            got = [int(k) for i in range(len(ds)) for k in ds[i][2]["index"]]
            assert got == kept[r::world_size][:len(ds) * batch_size]
            seen += got
        assert len(set(seen)) == len(seen)


# ------------------------------------------- targets, bin sizes, strand pairs, shifted tracks and ranks


COMBINED = {"plus": "dense_track", "minus": "dense_track * 2", "fine": "dense_track * 3"}
COMBINED_SIZES = {"plus": 50, "minus": 50, "fine": 1}


@pytest.fixture(scope="module")
def npy1(tmp_path_factory):
    """The per-base track of COMBINED, exported genome-wide in 1 bp bins."""
    return pm.gextract_to_npy(["dense_track * 3"], 1, str(tmp_path_factory.mktemp("targets1") / "arrays"))


def stranded_loci(n=40):
    iv = loci(n)
    return iv.assign(strand=np.where(np.arange(len(iv)) % 3 == 0, -1, 1))


def make_combined(**kw):
    args = {"intervals": stranded_loci(), "tracks": COMBINED, "binsize": COMBINED_SIZES, "batch_size": 8}
    args.update(kw)
    return make_ds(**args)


def assert_same_signal_batches(a, b):
    """The batches of two datasets whose y is a dict of one array per bin size."""
    assert len(a) == len(b)
    for i in range(len(a)):
        xa, ya, ma = a[i]
        xb, yb, mb = b[i]
        np.testing.assert_array_equal(xa, xb)
        pd.testing.assert_frame_equal(ma, mb)
        assert list(ya) == list(yb)
        for size in ya:
            np.testing.assert_array_equal(ya[size], yb[size])
            assert yb[size].flags.c_contiguous and yb[size].dtype == np.float32


@pytest.mark.parametrize("opts", [
    {},
    {"shift_max": 11, "shift_tracks": ["fine"], "reverse_complement": True, "strand_pairs": [("plus", "minus")]},
    {"samples_per_region": 2, "pad": True, "shift_max": 7, "shift_tracks": ["fine"], "reverse_complement": True,
     "strand_pairs": [("plus", "minus")], "regions": True},
])
def test_dataset_targets_with_bin_sizes_strand_pairs_shift_tracks_and_ranks(npy, npy1, opts):
    """Targets of two bin sizes give the batches of the dataset that reads the tracks, with the
    strand pairs swapped, the per-base track moved with the shift, and each rank its share."""
    opts = {"shuffle": True, "seed": SEED, **opts}
    if opts.pop("regions", False):       # crops of regions wider than the window
        iv = stranded_loci(20)
        opts["intervals"] = iv.assign(end=iv["start"] + 800)
    for rank in (0, 1):
        tracks = make_combined(**opts, rank=rank, world_size=2)
        targets = make_combined(**opts, rank=rank, world_size=2, targets=[npy, npy1])
        assert targets.targets == [npy, npy1]
        for epoch in (0, 1):
            tracks.set_epoch(epoch)
            targets.set_epoch(epoch)
            assert_same_signal_batches(tracks, targets)
    if opts.get("shift_tracks"):
        meta = pd.concat([targets[i][2] for i in range(len(targets))])
        assert (meta["strand"] == -1).any() and (meta["strand"] == 1).any()
        assert (meta["start"] + 400 // 2 - 200 // 2 != meta["signal_start"]).any()      # some windows shifted


def test_dataset_targets_with_strand_pairs_swap_the_columns(npy):
    """Without a drawn flip the rows of strand -1 have their pair swapped, from targets as from tracks."""
    iv = stranded_loci(24)
    tracks = {"plus": "dense_track", "minus": "dense_track * 2"}
    base = make_ds(intervals=iv, tracks=tracks, targets=npy, batch_size=24)
    paired = make_ds(intervals=iv, tracks=tracks, targets=npy, batch_size=24, strand_pairs=[("plus", "minus")])
    _, y, meta = paired[0]
    want = base[0][1].copy()
    minus = meta["strand"].to_numpy() == -1
    want[minus] = want[minus][:, [1, 0]]
    np.testing.assert_array_equal(y, want)
    np.testing.assert_array_equal(y, make_ds(intervals=iv, tracks=tracks, batch_size=24,
                                             strand_pairs=[("plus", "minus")])[0][1])


def test_dataset_spec_round_trip_with_targets_bin_sizes_strand_pairs_shift_tracks_and_ranks(npy, npy1):
    opts = {"shuffle": True, "seed": SEED, "shift_max": 11, "shift_tracks": ["fine"], "reverse_complement": True,
            "strand_pairs": [("plus", "minus")], "rank": 1, "world_size": 2, "targets": [npy, npy1]}
    iv = stranded_loci()
    ds = make_combined(intervals=iv, **opts)
    spec = json.loads(ds.spec.to_json())
    assert spec["targets"] == [npy, npy1] and spec["binsize"] == COMBINED_SIZES
    assert spec["strand_pairs"] == [["plus", "minus"]] and spec["shift_tracks"] == ["fine"]
    assert (spec["rank"], spec["world_size"]) == (1, 2) and "vtracks" not in spec
    back = ml.WindowDataset.from_spec(spec, iv)
    assert (back.binsize, back.strand_pairs, back.shift_tracks, back.rank, back.world_size, back.targets) == \
        (COMBINED_SIZES, [["plus", "minus"]], ["fine"], 1, 2, [npy, npy1])
    for epoch in (0, 1):
        ds.set_epoch(epoch)
        back.set_epoch(epoch)
        assert_same_signal_batches(ds, back)
    # another rank's share of the same spec
    other = ml.WindowDataset.from_spec(spec, iv, rank=0)
    assert_same_signal_batches(other, make_combined(intervals=iv, **{**opts, "rank": 0}))


def test_dataset_spec_round_trip_with_virtual_tracks_bin_sizes_strand_pairs_and_ranks():
    """A dataset that reads tracks: from_spec creates the virtual tracks again and keeps the bin
    sizes, the strand pairs, the shifted tracks and the rank."""
    iv = stranded_loci()
    tracks = {"plus": "v_sum", "minus": "dense_track * 2", "fine": "v_sum * 3"}
    opts = {"tracks": tracks, "shuffle": True, "seed": SEED, "shift_max": 11, "shift_tracks": ["fine"],
            "reverse_complement": True, "strand_pairs": [("plus", "minus")], "rank": 1, "world_size": 3}
    with pm.gwith_vtracks():
        pm.gvtrack_create("v_sum", "dense_track", func="sum", sshift=-20, eshift=20)
        ds = make_combined(intervals=iv, **opts)
        spec = json.loads(ds.spec.to_json())
        wanted = [ds[i] for i in range(len(ds))]
    assert list(spec["vtracks"]) == ["v_sum"] and spec["world_size"] == 3
    with pm.gwith_vtracks():
        back = ml.WindowDataset.from_spec(spec, iv)
        assert pm.gvtrack_ls() == ["v_sum"]
        assert (back.binsize, back.strand_pairs, back.shift_tracks, back.rank) == \
            (COMBINED_SIZES, [["plus", "minus"]], ["fine"], 1)
        for i, (x, y, meta) in enumerate(wanted):
            bx, by, bmeta = back[i]
            np.testing.assert_array_equal(bx, x)
            pd.testing.assert_frame_equal(bmeta, meta)
            for size in y:
                np.testing.assert_array_equal(by[size], y[size])


def _signal_digest(args):
    ds, epoch, i = args
    ds.set_epoch(epoch)
    x, y, meta = ds[i]
    return x.tobytes(), {size: a.tobytes() for size, a in y.items()}, meta["index"].tolist()


def test_dataset_targets_of_two_bin_sizes_in_a_fork_pool(npy, npy1):
    ds = make_combined(targets=[npy, npy1], shuffle=True, prefetch=2, shift_max=5, shift_tracks=["fine"],
                       reverse_complement=True, strand_pairs=[("plus", "minus")], rank=1, world_size=2)
    tasks = [(ds, e, i) for e in (0, 1) for i in range(len(ds))]
    serial = [_signal_digest(t) for t in tasks]
    with multiprocessing.get_context("fork").Pool(2, initializer=ml._worker_init) as pool:
        assert pool.map(_signal_digest, tasks, chunksize=1) == serial
    ml._touch_tracks(ds)        # torch_loader maps the arrays of both bin sizes before it forks
    chroms = set(ds.intervals["chrom"])
    assert set(ds._target_arrays) == {(size, c) for size in (50, 1) for c in chroms}


def test_dataset_targets_with_bin_sizes_errors(npy, npy1, tmp_path):
    with pytest.raises(ValueError, match="bins of 50 bp, not binsize \\(1\\)"):
        make_combined(targets=npy)
    with pytest.raises(ValueError, match="tracks must name the columns"):
        make_combined(targets=[npy, npy1], tracks=None, binsize=50)
    with pytest.raises(ValueError, match="both hold bins of 50 bp"):
        make_combined(targets=[npy, pm.gextract_to_npy("dense_track", 50, str(tmp_path / "again"))])
    with pytest.raises(ValueError, match="No track is read at the bin size of the targets at " + npy1):
        make_ds(tracks={"plus": "dense_track"}, targets=[npy, npy1])
    with pytest.raises(ValueError, match="no column"):
        make_combined(targets=[npy, npy1], tracks={**COMBINED, "fine": "dense_track"})
    with pytest.raises(ValueError, match="empty list"):
        make_combined(targets=[])
    # a shifted window of 50 bp bins is off the grid the export holds
    shifted = {"shift_tracks": ["plus", "minus"], "targets": [npy, npy1]}
    with pytest.raises(ValueError, match="read them at bin size 1"):
        make_combined(shift_max=5, **shifted)
    make_combined(**shifted)        # with no shift, the window stays on the grid
