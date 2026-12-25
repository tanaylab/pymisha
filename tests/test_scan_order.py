"""Intervals out of genome order are scanned in genome order: the rows, their intervalID and the
number of times the scan goes back to a chromosome."""

import ctypes
import errno
import os
import struct
import sys

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import extract, summary


@pytest.fixture(autouse=True)
def _vtracks():
    pm.gvtrack_clear()
    pm.gvtrack_create("v_max", "dense_track", "max", sshift=-100, eshift=100)
    pm.gvtrack_create("v_ac", None, "kmer.count", kmer="AC")
    pm.gvtrack_create("v_py", "dense_track", "avg", filter=pm.gintervals("chr1", 0, 100))   # evaluated in Python
    yield
    pm.gvtrack_clear()


def _scope(n=200):
    rng = np.random.default_rng(60427)
    g = pm.gintervals_all()
    c = rng.integers(0, len(g), n)
    start = (rng.random(n) * (g["end"].to_numpy()[c] - 2000)).astype(np.int64)
    df = pd.DataFrame({"chrom": g["chrom"].to_numpy()[c], "start": start, "end": start + rng.integers(1, 1500, n)})
    return pd.concat([df, df.iloc[:20]], ignore_index=True)     # some twice


EXPRS = [["dense_track"], ["dense_track", "v_max", "v_ac"], ["v_py", "dense_track + 1"], ["array_track"]]


@pytest.mark.parametrize("exprs", EXPRS)
@pytest.mark.parametrize("iterator", [None, 130, "sparse_track"])
def test_rows_of_unsorted_intervals_are_those_of_each_interval(exprs, iterator):
    iv = _scope()
    parts = []
    for i in range(len(iv)):
        part = pm.gextract(exprs, iv.iloc[[i]].reset_index(drop=True), iterator=iterator)
        if part is not None:
            parts.append(part.assign(intervalID=i + 1))
    by_interval = pd.concat(parts, ignore_index=True)
    got = pm.gextract(exprs, iv, iterator=iterator, keep_order=True)
    pd.testing.assert_frame_equal(got, by_interval)
    # genome order: by the chromosome and start of the interval, then its row
    ids = by_interval["intervalID"].to_numpy() - 1
    rank = pd.Series(range(3), index=pm.gintervals_all()["chrom"])
    order = np.lexsort((ids, iv["start"].to_numpy()[ids], iv["chrom"].map(rank).to_numpy()[ids]))
    pd.testing.assert_frame_equal(pm.gextract(exprs, iv, iterator=iterator),
                                  by_interval.iloc[order].reset_index(drop=True))


def test_the_scan_is_in_genome_order(monkeypatch):
    iv = _scope()
    seen = []
    monkeypatch.setattr(extract, "_df2pymisha", lambda df: seen.append(df) or pm._shared._df2pymisha(df))
    pm.gextract("dense_track", iv, iterator=50)
    c = seen[0]["chrom"].astype(str).to_numpy()
    assert (c[1:] != c[:-1]).sum() == 2     # three chromosomes, each once
    assert len(seen[0]) == len(iv)


def test_scan_order():
    def order(chrom, start):
        r = extract._scan_order(pd.DataFrame({"chrom": chrom, "start": start, "end": np.asarray(start, float) + 1}))
        return None if r is None else r.tolist()

    assert order(["chr1", "chr1", "chr2", "chrX"], [0, 5, 0, 0]) is None
    assert order(["chr1", "chr1"], [5, 5]) is None
    assert order(["chr1", "chr1", "chr2"], [5, 0, 0]) == [1, 0, 2]
    assert order(["chrX", "chr2", "chr1"], [0, 1, 2]) == [2, 1, 0]
    assert order(["chr1", "chr2", "chr1"], [0, 0, 9]) == [0, 2, 1]
    assert order(["2", "chr1"], [0, 0]) == [1, 0]       # an alias
    assert order(["chr2", "chr1"], [0, np.nan]) is None     # the scan names the caller's row


def test_a_missing_coordinate_names_the_row_of_the_caller():
    iv = pd.DataFrame({"chrom": ["chr2", "chr1"], "start": [0, np.nan], "end": [10, 20]})
    with pytest.raises(ValueError, match="at index 2"):
        pm.gextract("dense_track", iv, iterator=10)


def test_matrix_of_unsorted_intervals():
    iv = _scope(50)
    iv["end"] = iv["start"] + 1000
    m = pm.gextract_matrix(["dense_track", "v_max"], iv, iterator=50)
    one = np.concatenate([pm.gextract_matrix(["dense_track", "v_max"], iv.iloc[[i]].reset_index(drop=True), iterator=50)
                          for i in range(len(iv))])
    np.testing.assert_array_equal(m, one)


def test_summary_and_quantiles_of_unsorted_intervals(monkeypatch):
    """gintervals_summary and gintervals_quantiles scan in genome order and give their rows in the
    order of the caller"""
    iv = _scope().assign(extra=1)
    calls = [lambda i: pm.gintervals_summary("dense_track", i), lambda i: pm.gintervals_summary("sparse_track", i),
             lambda i: pm.gintervals_quantiles("dense_track", [0.2, 0.5], i, iterator=70),
             lambda i: pm.gintervals_quantiles("sparse_track", 0.5, i)]
    for call in calls:
        with pm.gwith_config(multitasking=False):
            one = pd.concat([call(iv.iloc[[i]].reset_index(drop=True)) for i in range(len(iv))], ignore_index=True)
        for mt in (True, False):
            with pm.gwith_config(multitasking=mt, max_processes=3, min_scope4process=0):
                pd.testing.assert_frame_equal(call(iv), one)
    seen = []
    monkeypatch.setattr(summary, "_df2pymisha", lambda df: seen.append(df) or pm._shared._df2pymisha(df))
    for call in calls:
        seen.clear()
        call(iv)
        c = seen[0]["chrom"].astype(str).to_numpy()
        assert len(seen) == 1 and (c[1:] != c[:-1]).sum() == 2


def test_an_error_names_the_first_bad_interval_of_the_caller():
    iv = pd.DataFrame({"chrom": ["chrX", "chr2", "chr1"], "start": [0, 5, 7], "end": [10, 10**8, 10**9]})
    for call in (pm.gseq_extract, lambda i: pm.gintervals_summary("dense_track", i),
                 lambda i: pm.gintervals_quantiles("dense_track", 0.5, i)):
        with pytest.raises(pm._shared._pymisha.error, match=r"chr2.*100000000"):
            call(iv)


def test_sequences_of_unsorted_intervals():
    iv = _scope().assign(strand=np.random.default_rng(60427).choice([-1, 0, 1], 220))
    one = [pm.gseq_extract(iv.iloc[[i]].reset_index(drop=True))[0] for i in range(len(iv))]
    assert pm.gseq_extract(iv) == one
    past = iv.assign(start=iv["start"] - 1000)      # some start before the chromosome
    padded = pm.gseq_extract(past, pad=True)
    assert [len(s) for s in padded] == (past["end"] - past["start"]).tolist()
    minus = iv["strand"].to_numpy() == -1
    assert all(p.startswith(s) if m else p.endswith(s) for p, s, m in zip(padded, one, minus, strict=True))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="inotify is Linux's")
def test_a_sequence_file_is_opened_once():
    """(and once more to ask for its reads ahead)"""
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_NONBLOCK)
    if fd < 0 and ctypes.get_errno() == errno.EMFILE:
        pytest.skip("the user's other processes hold all the inotify instances the system gives one")
    assert fd >= 0
    try:
        in_open = 0x20
        assert libc.inotify_add_watch(fd, os.path.join(pm._shared._GROOT, "seq").encode(), in_open) >= 0
        pm.gseq_extract(_scope())
        events, names, at = os.read(fd, 1 << 20), [], 0
        while at < len(events):
            _, mask, _, size = struct.unpack_from("iIII", events, at)
            name = events[at + 16:at + 16 + size].rstrip(b"\0").decode()
            if mask & in_open and name.endswith(".seq"):
                names.append(name)
            at += 16 + size
    finally:
        os.close(fd)
    assert set(names) == {"chr1.seq", "chr2.seq", "chrX.seq"} and len(names) <= 6
