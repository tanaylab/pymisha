"""Per-sample access to a WindowDataset: ds.windows(indices) and ds.read(indices or windows)."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import ml

SEED = 60427


@pytest.fixture(autouse=True)
def _no_progress(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)


def loci(n=120, width=300, seed=5):
    return ml.gsample_random(n, width, seed=seed)


def make_ds(**kw):
    args = {"tracks": {"d": "dense_track", "d2": "dense_track * 2"}, "width": 400, "binsize": 50,
            "signal_width": 200, "batch_size": 8, "seed": SEED}
    args.update(kw)
    return ml.WindowDataset(args.pop("intervals", loci()), **args)


@pytest.fixture(scope="module")
def npy(tmp_path_factory):
    return pm.gextract_to_npy(["dense_track", "dense_track * 2"], 50,
                              str(tmp_path_factory.mktemp("targets") / "arrays"))


def signals(y):
    """The signals of a batch as a list of arrays, whether one array, a dict of them or None."""
    if y is None:
        return []
    return list(y.values()) if isinstance(y, dict) else [y]


def assert_same_read(got, want):
    """The same sequence, signals and windows, up to the shift and flip columns of read."""
    np.testing.assert_array_equal(got[0], want[0])
    assert isinstance(got[1], type(want[1])) and len(signals(got[1])) == len(signals(want[1]))
    if isinstance(got[1], dict):
        assert list(got[1]) == list(want[1])
    for a, b in zip(signals(got[1]), signals(want[1]), strict=True):
        np.testing.assert_array_equal(a, b)
    drawn = ["shift", "flip"]
    pd.testing.assert_frame_equal(got[2].drop(columns=drawn, errors="ignore").reset_index(drop=True),
                                  want[2].drop(columns=drawn, errors="ignore").reset_index(drop=True))


def batch_samples(ds, i):
    """The sample indexes of batch *i* of the current epoch."""
    return ds._order()[i * ds.batch_size:(i + 1) * ds.batch_size]


# ----------------------------------------------------------------------------- windows


def test_windows_gives_the_windows_of_the_samples():
    ds = make_ds(shift_max=30, reverse_complement=True)
    w = ds.windows(range(5))
    assert list(w.columns) == ["chrom", "start", "end", "signal_start", "signal_end", "index",
                               "strand", "shift", "flip"]
    assert (w["end"] - w["start"] == ds.width).all()
    assert (w["signal_end"] - w["signal_start"] == ds.signal_width).all()
    assert w["index"].tolist() == list(range(5))
    assert w["shift"].abs().max() <= 30 and w["shift"].any() and w["flip"].any()
    # the window is the fixed one moved by the shift, and strand is the orientation that is read
    fixed = ds.intervals.iloc[:5]
    assert (w["start"].to_numpy() - w["shift"].to_numpy() == fixed["start"].to_numpy()).all()
    assert (w["strand"].to_numpy() == np.where(w["flip"].to_numpy(), -1, 1)).all()
    # one index, and the order asked for
    assert ds.windows(3).equals(ds.windows([3]))
    pd.testing.assert_frame_equal(ds.windows([4, 1]).reset_index(drop=True),
                                  w.iloc[[4, 1]].reset_index(drop=True))


def test_windows_follow_the_epoch_and_not_the_rank():
    ds = make_ds(shift_max=30, reverse_complement=True, shuffle=True)
    first = ds.windows(range(len(ds.intervals)))
    ds.set_epoch(1)
    assert not ds.windows(range(len(ds.intervals)))["start"].equals(first["start"])
    ds.set_epoch(0)
    pd.testing.assert_frame_equal(ds.windows(range(len(ds.intervals))), first)
    # a rank draws the same windows for the same samples; it only reads a share of them
    one = make_ds(shift_max=30, reverse_complement=True, shuffle=True, rank=1, world_size=3)
    pd.testing.assert_frame_equal(one.windows(range(len(ds.intervals))), first)
    assert set(one._order()) < set(range(len(ds.intervals)))


def test_windows_index_errors():
    ds = make_ds()
    n = len(ds.intervals)
    with pytest.raises(ValueError, match=f"outside the {n} windows"):
        ds.windows([0, n])
    with pytest.raises(ValueError, match="outside"):
        ds.windows(-1)
    with pytest.raises(ValueError, match="whole numbers"):
        ds.windows([0.5])
    with pytest.raises(ValueError, match="sequence of them"):
        ds.windows([[0, 1]])


# ----------------------------------------------------------------------------- read


OPTIONS = {
    "plain": {},
    "sequence only": {"tracks": None},
    "shuffled": {"shuffle": True},
    "shifted and flipped": {"shift_max": 30, "reverse_complement": True},
    "cropped": {"wide": True, "samples_per_region": 3, "pad": True,
                "shift_max": 20, "reverse_complement": True},
    "bin sizes": {"binsize": {"d": 50, "d2": 1}, "shift_tracks": ["d2"], "shift_max": 20,
                  "reverse_complement": True},
    "strand pairs": {"strand_pairs": [("d", "d2")], "reverse_complement": True},
    "ranked": {"rank": 1, "world_size": 3, "shuffle": True, "shift_max": 30},
}


@pytest.mark.parametrize("options", list(OPTIONS.values()), ids=list(OPTIONS))
def test_batches_equal_read_of_the_same_samples(options):
    options = dict(options)
    if options.pop("wide", False):
        options["intervals"] = loci(n=20, width=4000)
    ds = make_ds(**options)
    ds.set_epoch(2)
    for i in range(len(ds)):
        assert_same_read(ds.read(batch_samples(ds, i)), ds[i])
    # and the whole epoch read in one call
    whole = ds.read(ds._order())
    assert len(whole[2]) == sum(len(ds[i][2]) for i in range(len(ds)))
    assert_same_read((whole[0][:ds.batch_size], None if whole[1] is None else
                      ({k: v[:ds.batch_size] for k, v in whole[1].items()} if isinstance(whole[1], dict)
                       else whole[1][:ds.batch_size]), whole[2].iloc[:ds.batch_size]), ds[0])


def test_batches_equal_read_with_targets(npy):
    tracks = {"dense_track": "dense_track", "d2": "dense_track * 2"}
    ds = make_ds(tracks=tracks, targets=npy, shift_max=20, reverse_complement=True, pad=True)
    for i in range(len(ds)):
        assert_same_read(ds.read(batch_samples(ds, i)), ds[i])


def test_read_takes_a_table_of_windows():
    ds = make_ds(shift_max=30, reverse_complement=True)
    samples = [7, 1, 3]
    want = ds.read(samples)
    assert_same_read(ds.read(ds.windows(samples)), want)
    # the table is read as it is: another epoch does not change it
    table = ds.windows(samples)
    ds.set_epoch(5)
    assert_same_read(ds.read(table), want)
    assert not ds.read(samples)[2]["start"].equals(table["start"])
    # the rows are returned in the order of the table
    back = ds.read(table.iloc[::-1])
    np.testing.assert_array_equal(back[0], want[0][::-1])
    np.testing.assert_array_equal(back[1], want[1][::-1])


def test_read_windows_of_another_dataset():
    """A second dataset of the same geometry reads the windows the first one drew."""
    iv = loci(n=24)
    first = make_ds(intervals=iv, seed=SEED, shift_max=30, reverse_complement=True)
    second = make_ds(intervals=iv, seed=SEED + 1, tracks={"d": "dense_track * 3"},
                     shift_max=30, reverse_complement=True)
    table = first.windows(range(12))
    got = second.read(table)
    pd.testing.assert_frame_equal(got[2], table)
    assert not table["start"].equals(second.windows(range(12))["start"])    # it drew others
    w = pm.gextract_windows(table.assign(start=table["signal_start"], end=table["signal_end"]),
                            {"d": "dense_track * 3"}, width=200, binsize=50, sequence=False)
    np.testing.assert_array_equal(got[1], w.y)
    np.testing.assert_array_equal(got[0], pm.gseq_onehot(table[["chrom", "start", "end", "strand"]]))


def test_read_of_no_samples():
    ds = make_ds(binsize={"d": 50, "d2": 1})
    x, y, meta = ds.read([])
    assert x.shape == (0, 4, ds.width) and x.dtype == np.uint8
    assert {k: v.shape for k, v in y.items()} == {50: (0, 1, 4), 1: (0, 1, 200)}
    assert list(meta.columns) == list(ds.windows([0]).columns) and not len(meta)
    assert ds.read(ds.windows([]).iloc[:0])[0].shape == (0, 4, ds.width)


def test_read_window_errors():
    ds = make_ds()
    table = ds.windows([0, 1])
    with pytest.raises(ValueError, match="must be the dataset's width"):
        ds.read(table.assign(end=table["end"] + 1))
    with pytest.raises(ValueError, match="must be the dataset's signal_width"):
        ds.read(table.assign(signal_end=table["signal_end"] + 50))
    with pytest.raises(ValueError, match="centres it on the sequence window"):
        ds.read(table.assign(signal_start=table["signal_start"] + 50,
                             signal_end=table["signal_end"] + 50))
    with pytest.raises(ValueError, match="every window needs its signal window"):
        ds.read(table[["chrom", "start", "end"]])
    with pytest.raises(ValueError, match="whole numbers"):
        ds.read(table.assign(shift=0.5))
    with pytest.raises(ValueError, match="must be 1D intervals"):
        ds.read(pd.DataFrame({"a": [1]}))


def test_read_refuses_a_window_off_its_chromosome_without_pad():
    ds = make_ds()
    table = ds.windows([0, 1, 2])
    size = int(pm.gintervals_all().set_index("chrom")["end"][table["chrom"].iloc[2]])
    past = table.copy()
    # row 2 ends 110 bases past its chromosome, and its signal window 10 bases past it
    move = size - int(past.loc[2, "end"]) + 110
    past.loc[2, ["start", "end", "signal_start", "signal_end"]] += move
    with pytest.raises(ValueError, match=r"read: the window in row 2 \(chr.*\) runs past the end of its "
                                         r"chromosome .*pad=True"):
        ds.read(past)
    before = table.iloc[[1]].copy()
    before[["start", "end", "signal_start", "signal_end"]] -= int(before["start"].iloc[0]) + 1
    with pytest.raises(ValueError, match="read: the window in row 0"):
        ds.read(before)
    # with pad, the same windows are read, with zeros and NaN outside the chromosome
    padded = make_ds(pad=True)
    x, y, _ = padded.read(past)
    assert not x[2, :, -110:].any() and x[2, :, -111].any()
    assert np.isnan(y[2, :, -1]).all() and not np.isnan(y[2, :, -2]).any()


def test_read_with_a_shift_moves_only_the_shifted_tracks():
    """The shift of a window moves the bins of shift_tracks and leaves the others."""
    iv = pd.DataFrame({"chrom": ["chr1"], "start": [10000], "end": [10400]})
    ds = make_ds(intervals=iv, binsize={"d": 50, "d2": 1}, shift_tracks=["d2"], shift_max=0)
    table = ds.windows([0])
    shifted = table.assign(start=table["start"] + 7, end=table["end"] + 7, shift=7)
    y = ds.read(shifted)[1]
    np.testing.assert_array_equal(y[50], ds.read(table)[1][50])            # the fixed window
    w = pm.gextract_windows(table.assign(start=table["signal_start"] + 7,
                                         end=table["signal_end"] + 7),
                            {"d2": "dense_track * 2"}, width=200, binsize=1, sequence=False)
    np.testing.assert_array_equal(y[1], w.y)


# ----------------------------------------------------------------------------- epoch=


def test_windows_and_read_of_a_given_epoch():
    ds = make_ds(shift_max=30, reverse_complement=True, shuffle=True)
    other = make_ds(shift_max=30, reverse_complement=True, shuffle=True)
    other.set_epoch(3)
    samples = [5, 0, 17]
    pd.testing.assert_frame_equal(ds.windows(samples, epoch=3), other.windows(samples))
    assert ds.epoch == 0                                      # the argument changes nothing
    assert_same_read(ds.read(samples, epoch=3), other.read(samples))
    assert ds.epoch == 0
    assert not ds.windows(samples, epoch=3)["start"].equals(ds.windows(samples)["start"])
    pd.testing.assert_frame_equal(ds.windows(samples, epoch=0), ds.windows(samples))
    # batch i of epoch 3, read without set_epoch
    for i in range(len(other)):
        assert_same_read(ds.read(batch_samples(other, i), epoch=3), other[i])


def test_a_batch_across_two_epochs_is_two_calls():
    """The samples of a sampler that carries the epoch with the index (index + epoch * n)."""
    ds = make_ds(shift_max=30, reverse_complement=True)
    n = len(ds.intervals)
    encoded = [n - 2, n - 1, n, n + 1]                        # the end of epoch 0, the start of epoch 1
    epochs, samples = np.divmod(encoded, n)
    parts = [ds.windows(samples[epochs == e], epoch=int(e)) for e in np.unique(epochs)]
    table = pd.concat(parts, ignore_index=True)
    one = make_ds(shift_max=30, reverse_complement=True)
    one.set_epoch(1)
    pd.testing.assert_frame_equal(table.iloc[2:].reset_index(drop=True), one.windows([0, 1]))
    assert_same_read(ds.read(table), (np.concatenate([ds.read(samples[:2])[0], one.read([0, 1])[0]]),
                                      np.concatenate([ds.read(samples[:2])[1], one.read([0, 1])[1]]),
                                      table))
    # an index past one epoch is still refused: the caller decodes it
    with pytest.raises(ValueError, match="outside"):
        ds.windows([n])


def test_epoch_errors():
    ds = make_ds()
    for bad in (-1, 0.5, "1", True):
        with pytest.raises(ValueError, match="epoch must be a whole number"):
            ds.windows([0], epoch=bad)
        with pytest.raises(ValueError, match="epoch must be a whole number"):
            ds.read([0], epoch=bad)
    with pytest.raises(ValueError, match="a table of windows holds its own draws"):
        ds.read(ds.windows([0]), epoch=1)


def test_n_windows_counts_the_samples_of_an_epoch():
    ds = make_ds()
    assert ds.n_windows == len(ds.intervals) == ds.spec["n_windows"]
    cropped = make_ds(intervals=loci(n=20, width=4000), samples_per_region=3)
    assert cropped.n_windows == 3 * len(cropped.intervals) == cropped.spec["n_windows"]
    ranked = make_ds(rank=1, world_size=3)
    assert ranked.n_windows == ds.n_windows                   # over all the ranks
    ranked.windows(ranked.n_windows - 1)
    with pytest.raises(ValueError, match="outside"):
        ranked.windows(ranked.n_windows)
    with pytest.raises(AttributeError):
        ds.n_windows = 5


# ----------------------------------------------- tables of windows of datasets with other options


def one_by_one(ds, table):
    """x and the signals of ds.read(table), read one window at a time with gseq_extract and gextract."""
    sizes = pm.gintervals_all().set_index("chrom")["end"]
    pair_of = {a: b for pair in ds.strand_pairs or [] for a, b in (pair, pair[::-1])}
    names = {}                                                          # the tracks of each bin size
    for name in ds.tracks:
        names.setdefault(ds.binsize[name] if isinstance(ds.binsize, dict) else ds.binsize, []).append(name)
    x = np.zeros((len(table), 4, ds.width), dtype=np.uint8)
    y = {size: np.full((len(table), len(group), ds.signal_width // size), np.nan, dtype=np.float32)
         for size, group in names.items()}
    for i, row in enumerate(table.to_dict("records")):
        chrom, minus = row["chrom"], row.get("strand", 1) == -1
        lo, hi = max(row["start"], 0), min(row["end"], sizes[chrom])
        for p, base in enumerate(pm.gseq_extract(pm.gintervals(chrom, lo, hi))[0].upper(), lo - row["start"]):
            if base in "ACGT":
                x[i, "ACGT".index(base), p] = 1
        if minus:
            x[i] = x[i, ::-1, ::-1].copy()
        for size, group in names.items():
            for t, name in enumerate(group):
                start = row["signal_start"] + (row["shift"] if name in (ds.shift_tracks or []) else 0)
                bins = pd.DataFrame({"chrom": chrom, "start": start + np.arange(ds.signal_width // size) * size})
                bins["end"] = bins["start"] + size
                inside = np.flatnonzero((bins["start"] >= 0) & (bins["end"] <= sizes[chrom]))
                if len(inside):
                    read = ds.tracks[pair_of.get(name, name) if minus else name]
                    y[size][i, t, inside] = pm.gextract(read, bins.iloc[inside], iterator=bins.iloc[inside],
                                                        colnames=["v"])["v"]
        if minus:
            for array in y.values():
                array[i] = array[i, :, ::-1].copy()
    return x, y if isinstance(ds.binsize, dict) else next(iter(y.values()))


# the options of the dataset that gives the table of windows
GIVERS = {
    "plain": {},
    "shift": {"shift_max": 37},
    "shift and flip": {"shift_max": 37, "reverse_complement": True},
    "stranded": {"strand": True, "shift_max": 37},
    "crops": {"samples_per_region": 2, "shift_max": 37, "reverse_complement": True},
    "other bin size": {"binsize": 20, "shift_max": 37, "reverse_complement": True},
    "two bin sizes": {"binsize": {"d": 50, "d2": 1}, "shift_tracks": ["d2"], "shift_max": 37},
    "sequence options": {"pad": True, "shift_max": 37, "batch_size": 3, "shuffle": True, "seed": 7},
}

# the options of the dataset that reads it
READERS = {
    "plain": {},
    "shift": {"shift_max": 5},
    "flip and pairs": {"reverse_complement": True, "strand_pairs": [("d", "d2")]},
    "pad": {"pad": True},
    "pairs": {"strand_pairs": [("d", "d2")]},
    "other bin size": {"binsize": 20},
    "bin size 1": {"binsize": 1},
    "bin sizes by name": {"binsize": {"d": 50, "d2": 50}},
    "two bin sizes": {"binsize": {"d": 50, "d2": 1}},
    "all follow the shift": {"shift_tracks": ["d", "d2"]},
    "one follows the shift": {"binsize": {"d": 50, "d2": 1}, "shift_tracks": ["d2"]},
    "crops": {"samples_per_region": 3},
}


@pytest.mark.parametrize("geometry", [{}, {"signal_width": 600}, {"width": 401}], ids=str)
@pytest.mark.parametrize("giver", list(GIVERS))
def test_read_of_windows_given_by_a_dataset_with_other_options(giver, geometry):
    options = {**GIVERS[giver], **geometry}
    wide = loci(n=40, width=3000)
    if options.pop("strand", False):
        wide["strand"] = np.where(np.arange(len(wide)) % 2, -1, 1)
    table = make_ds(intervals=wide, **options).windows([3, 0, 7, 1, 20])
    assert giver == "plain" or (table["shift"] != 0).any()
    for name, reader in READERS.items():
        ds = make_ds(intervals=wide, **{**reader, **geometry})
        got, (x, y) = ds.read(table), one_by_one(ds, table)
        np.testing.assert_array_equal(got[0], x, err_msg=name)
        assert len(signals(got[1])) == len(signals(y))
        for a, b in zip(signals(got[1]), signals(y), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-6, err_msg=name)


def test_read_with_targets_of_windows_given_with_shifts(npy):
    """The arrays hold the bins of the grid: the fixed signal window is read for any shift, and
    a window of shift_tracks only for a shift of whole bins."""
    table = make_ds(shift_max=37, reverse_complement=True).windows([3, 0, 7, 1])
    assert (table["shift"] % 50 != 0).any()
    tracks = {"d": "dense_track", "d2": "dense_track * 2"}
    assert_same_read(make_ds(tracks=tracks, targets=npy).read(table), make_ds().read(table))

    follow = make_ds(tracks=tracks, targets=npy, shift_tracks=["d", "d2"])
    with pytest.raises(ValueError, match="shift_tracks"):
        follow.read(table)
    whole = table.assign(start=table["start"] - table["shift"] + 50, end=table["end"] - table["shift"] + 50, shift=50)
    got = follow.read(whole)
    assert_same_read(got, make_ds(shift_tracks=["d", "d2"]).read(whole))
    np.testing.assert_allclose(got[1], one_by_one(follow, whole)[1], rtol=1e-6)
