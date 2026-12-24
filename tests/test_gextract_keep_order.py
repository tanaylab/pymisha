"""gextract(keep_order=True): the rows in the order of the input intervals."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

SEED = 60427


@pytest.fixture(autouse=True)
def _no_progress(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)


@pytest.fixture
def vtracks():
    pm.gvtrack_create("ko_vsum", "dense_track", "sum", sshift=-130, eshift=270)
    pm.gvtrack_create("ko_vmax", "sparse_track", "max")
    yield
    pm.gvtrack_rm("ko_vsum")
    pm.gvtrack_rm("ko_vmax")


def messy_intervals():
    """Unsorted intervals on all chromosomes, named both ways, with overlapping and duplicated
    rows."""
    rng = np.random.default_rng(SEED)
    sizes = {"chr1": 500000, "chr2": 300000, "chrX": 200000}
    rows = []
    for chrom, size in sizes.items():
        starts = rng.integers(0, size - 5000, 8)
        rows += [(chrom, int(s), int(s + rng.integers(50, 5000))) for s in starts]
    df = pd.DataFrame(rows, columns=["chrom", "start", "end"])
    ovl = df.iloc[[1, 9]].assign(start=lambda d: d["start"] + 17, end=lambda d: d["end"] + 400)
    df = pd.concat([df, df.iloc[[3, 3]], ovl], ignore_index=True)
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    df.loc[df["chrom"] == "chr2", "chrom"] = "2"   # an alias
    return df


def by_input(df):
    """The default result, its rows stably sorted by intervalID."""
    return df.sort_values("intervalID", kind="stable").reset_index(drop=True)


def check(*args, **kwargs):
    default = pm.gextract(*args, **kwargs)
    kept = pm.gextract(*args, keep_order=True, **kwargs)
    pd.testing.assert_frame_equal(pm.gextract(*args, keep_order=False, **kwargs), default)
    pd.testing.assert_frame_equal(kept, by_input(default))
    assert isinstance(kept.index, pd.RangeIndex)
    ids = kept["intervalID"].to_numpy()
    assert (np.diff(ids) >= 0).all()
    return default, kept


@pytest.mark.parametrize("iterator", [None, 50, 333, "sparse_track", "array_track", "intervals", "touching"])
def test_rows_in_input_order_for_every_iterator(vtracks, iterator):
    intervs = messy_intervals()
    if iterator == "intervals":
        iterator = intervs.copy()
    elif iterator == "touching":
        starts = np.arange(0, 299600, 700)
        iterator = pd.DataFrame({"chrom": "chr2", "start": starts, "end": starts + 700})
    exprs = ["dense_track", "sparse_track", "ko_vsum", "ko_vmax", "dense_track * 2"]
    if iterator is None:
        exprs = ["dense_track", "ko_vsum", "dense_track * 2"]
    elif isinstance(iterator, str):
        exprs = ["sparse_track", "ko_vmax"]
    default, kept = check(exprs, intervs, iterator=iterator)
    # the order changed, with several rows per interval for a bin iterator
    assert not default["intervalID"].equals(kept["intervalID"])
    if isinstance(iterator, int):
        assert kept["intervalID"].value_counts().max() > 1
        # within an interval, genome order
        for _, rows in kept.groupby("intervalID", sort=False):
            assert (np.diff(rows["start"].to_numpy()) > 0).all()
    # each input interval in turn
    firsts = kept.drop_duplicates("intervalID")["intervalID"].to_numpy()
    np.testing.assert_array_equal(firsts, np.sort(firsts))


def test_multitasking_python_evaluation_and_join(monkeypatch, vtracks):
    intervs = messy_intervals()
    exprs = ["dense_track", "ko_vsum", "sparse_track"]
    ref = by_input(pm.gextract(exprs, intervs, iterator=50))
    for multitasking, strategy in ((True, "tiles"), (True, "tracks"), (False, "auto")):
        with monkeypatch.context() as mp:
            mp.setitem(pm.CONFIG, "multitasking", multitasking)
            mp.setitem(pm.CONFIG, "multitasking_strategy", strategy)
            mp.setitem(pm.CONFIG, "min_scope4process", 0)
            pd.testing.assert_frame_equal(pm.gextract(exprs, intervs, iterator=50, keep_order=True), ref)
    # an expression with a variable of the caller is evaluated in Python
    _, kept = check(["dense_track * scale", "ko_vsum"], intervs, iterator=50, vars={"scale": 2.5})
    np.testing.assert_allclose(kept["dense_track * scale"], ref["dense_track"] * 2.5)
    # the intervals' columns attached in the same order
    named = intervs.assign(name=[f"r{i}" for i in range(len(intervs))])
    joined = pm.gextract("dense_track", named, iterator=50, intervals_join="intervals", keep_order=True)
    assert joined["name"].tolist() == [f"r{i - 1}" for i in ref["intervalID"]]
    none = pm.gextract("dense_track", intervs, iterator=50, intervals_join="none", keep_order=True)
    pd.testing.assert_frame_equal(none, ref[["chrom", "start", "end", "dense_track"]])


def test_sorted_input_and_set_names():
    intervs = pm.gintervals(["1", "1", "2"], [100, 5000, 100], [3000, 9000, 4000])
    default, kept = check("dense_track", intervs, iterator=100)
    pd.testing.assert_frame_equal(kept, default)
    pm.gintervals_save(messy_intervals(), "test.ko_messy")
    try:
        check("dense_track", "test.ko_messy", iterator=100)
    finally:
        pm.gintervals_rm("test.ko_messy", force=True)
    _, whole = check("dense_track", None, iterator=10000)
    assert len(whole) > 0


def test_matrix_rows_are_already_in_input_order():
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, 2000, 30) * 10
    intervs = pd.DataFrame({"chrom": rng.choice(["chr1", "chr2", "chrX"], 30), "start": starts,
                            "end": starts + 200})
    intervs = pd.concat([intervs, intervs.iloc[[4, 4]]], ignore_index=True)
    kept = pm.gextract(["dense_track", "sparse_track"], intervs, iterator=10, keep_order=True)
    m = pm.gextract_matrix(["dense_track", "sparse_track"], intervs, iterator=10)
    np.testing.assert_array_equal(kept["intervalID"].to_numpy(), np.repeat(np.arange(1, len(intervs) + 1), 20))
    np.testing.assert_array_equal(m, kept[["dense_track", "sparse_track"]].to_numpy().reshape(len(intervs), 20, 2))


def test_2d():
    intervs = pm.gintervals_2d(["1", "2", "1", "1"], [100000, 0, 0, 0], [500000, 300000, 100000, 100000],
                               ["1", "2", "1", "1"], [100000, 0, 0, 100000], [500000, 300000, 100000, 500000])
    intervs = intervs.iloc[[3, 0, 2, 1]].reset_index(drop=True)
    default, kept = check("rects_track", intervs)
    assert not default["intervalID"].equals(kept["intervalID"])
    check("rects_track", intervs, iterator=(50000, 50000))


def test_checks():
    intervs = messy_intervals()
    for bad in (1, "yes", None, np.nan):
        with pytest.raises(ValueError, match="keep_order must be True or False"):
            pm.gextract("dense_track", intervs, keep_order=bad)
    with pytest.raises(ValueError, match="keep_order=True is not supported with file= or intervals_set_out="):
        pm.gextract("dense_track", intervs, keep_order=True, file="never_written.tsv")
    with pytest.raises(ValueError, match="keep_order=True is not supported with file= or intervals_set_out="):
        pm.gextract("dense_track", intervs, keep_order=True, intervals_set_out="test.ko_never")
    assert not pm.gintervals_exists("test.ko_never")
    assert pm.gextract("sparse_track", pm.gintervals("1", 50, 100), iterator="sparse_track", keep_order=True) is None
