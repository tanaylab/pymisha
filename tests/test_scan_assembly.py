"""The helpers that put the frames of the scan functions together without a str object per row:
each gives what the per-row code it replaced gives."""
import warnings

import _pymisha
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import pymisha as pm
from pymisha import _shared, summary

SEED = 60427


@pytest.mark.parametrize("n", [1, 7, _shared._NAMES_COLUMN_MIN_ROWS, 3 * _shared._NAMES_COLUMN_MIN_ROWS + 1])
@pytest.mark.parametrize("order", ["runs", "mixed"])
def test_names_column_is_pandas_column_of_the_strings(n, order):
    rng = np.random.default_rng(SEED)
    names = np.array(["chr1", "chr10_KI270825v1_alt", "", "chrX", "אב", "c"], dtype=object)
    codes = rng.integers(0, len(names), n).astype(np.int32)
    if order == "runs":
        codes = np.sort(codes)[::-1].copy()
    got = _shared._names_column(names, codes)
    expected = pd.DataFrame({"chrom": names[codes]})["chrom"]
    frame = pd.DataFrame({"chrom": got}, copy=False)
    assert frame["chrom"].dtype == expected.dtype
    pdt.assert_series_equal(frame["chrom"], expected)
    assert frame["chrom"].tolist() == names[codes].tolist()
    assert not frame["chrom"].isna().any()


def test_names_text_refuses_a_code_without_a_name():
    for codes in ([0, 2], [-1]):
        with pytest.raises(_pymisha.error, match="Invalid code"):
            _pymisha.pm_names_text(["a", "b"], np.array(codes, dtype=np.int64))


def test_pymisha2df_keeps_the_columns_and_their_types():
    names = np.array(["chr2", "chr1"], dtype=object)
    codes = np.array([0, 0, 1], dtype=np.int32)
    cols = [np.array(["chrom", "start", "x", "x", "intervalID"], dtype=object), [names, codes, "plain"],
            np.array([1, 2, 3], dtype=np.int64), np.array([0.5, np.nan, -0.0]), np.array([1.5, 2.5, 3.5]),
            np.array([1, 1, 2], dtype=np.int64)]
    df = _shared._pymisha2df(cols)
    expected = pd.DataFrame({"chrom": ["chr2", "chr2", "chr1"], "start": np.array([1, 2, 3], dtype=np.int64),
                             "x": [0.5, np.nan, -0.0], "x_": [1.5, 2.5, 3.5],
                             "intervalID": np.array([1, 1, 2], dtype=np.int64)})
    pdt.assert_frame_equal(df, expected)
    # a frame like any other: a column can be changed and added
    df["start"] += 1
    df["y"] = 1
    assert df["start"].tolist() == [2, 3, 4]


def _chrom_codes_by_row(chroms):
    codes, uniques = pd.factorize(np.asarray(chroms, dtype=object).astype(str))
    return codes, np.asarray(uniques, dtype=str)


@pytest.mark.parametrize("chroms", [
    pd.Series(["chr2", "chr1", "chr2", "x", "chr1"]),
    pd.Series(["chr2", "chr1", "chr2"], dtype="category"),
    pd.Series(["chr2", "chr1", "chr2"], dtype=object),
    np.array(["b", "a", "b"]),
    np.array(["b", "a", "b"], dtype=object),
    ["b", "a", "b"],
    pd.Series([1, "1", 1.0, 2, "chr1"], dtype=object),
    pd.Series(["a", None, np.nan, "a"], dtype=object),
    pd.Series([3, 1, 3]),
    pd.Index(["b", "a", "b"]),
])
def test_chrom_codes_are_those_of_the_strings_by_row(chroms):
    codes, names = _shared._chrom_codes(chroms)
    expected_codes, expected_names = _chrom_codes_by_row(chroms)
    np.testing.assert_array_equal(codes, expected_codes)
    assert names.tolist() == expected_names.tolist()
    for got, expected in zip(_shared._chrom_sort_keys(chroms),
                             _shared._name_sort_keys(expected_codes, expected_names), strict=True):
        np.testing.assert_array_equal(got, expected)


def _intersect_by_row(scope, iterator_intervals):
    """_intersect_scope_with_iterator with a str object per row, as it was written"""
    itr_chroms = iterator_intervals["chrom"].to_numpy()
    itr_starts = iterator_intervals["start"].to_numpy(dtype=np.int64, copy=False)
    itr_ends = iterator_intervals["end"].to_numpy(dtype=np.int64, copy=False)
    itr_order = np.lexsort((itr_starts, *_shared._chrom_sort_keys(itr_chroms)))
    itr_chroms, itr_starts, itr_ends = itr_chroms[itr_order], itr_starts[itr_order], itr_ends[itr_order]
    n_iter = len(itr_chroms)
    chrom_boundary = np.r_[True, itr_chroms[1:] != itr_chroms[:-1]]
    chrom_start_idx = np.flatnonzero(chrom_boundary)
    chrom_end_idx = np.r_[chrom_start_idx[1:], n_iter]
    running_max_end = np.empty(n_iter, dtype=np.int64)
    for s, e in zip(chrom_start_idx, chrom_end_idx, strict=False):
        running_max_end[s:e] = np.maximum.accumulate(itr_ends[s:e])
    new_group = np.r_[True, chrom_boundary[1:] | (itr_starts[1:] >= running_max_end[:-1])]
    group_id = np.cumsum(new_group) - 1
    n_groups = int(group_id[-1] + 1)
    merged_chroms, merged_starts = itr_chroms[new_group], itr_starts[new_group]
    merged_ends = np.zeros(n_groups, dtype=np.int64)
    np.maximum.at(merged_ends, group_id, itr_ends)

    sc_chroms = scope["chrom"].to_numpy()
    sc_starts = scope["start"].to_numpy(dtype=np.int64, copy=False)
    sc_ends = scope["end"].to_numpy(dtype=np.int64, copy=False)
    sc_order = np.lexsort((sc_starts, *_shared._chrom_sort_keys(sc_chroms)))
    sc_chroms, sc_starts, sc_ends = sc_chroms[sc_order], sc_starts[sc_order], sc_ends[sc_order]
    sc_ids = sc_order.astype(np.int64) + 1
    merged_bounds = np.flatnonzero(np.r_[True, merged_chroms[1:] != merged_chroms[:-1]])
    iter_chrom_map = {merged_chroms[s]: (int(s), int(e))
                      for s, e in zip(merged_bounds, np.r_[merged_bounds[1:], n_groups], strict=False)}
    sc_bounds = np.flatnonzero(np.r_[True, sc_chroms[1:] != sc_chroms[:-1]])
    rows = []
    for sc_s, sc_e in zip(sc_bounds, np.r_[sc_bounds[1:], len(sc_chroms)], strict=False):
        rng = iter_chrom_map.get(sc_chroms[sc_s])
        if rng is None:
            continue
        it_s, it_e = merged_starts[rng[0]:rng[1]], merged_ends[rng[0]:rng[1]]
        for i in range(sc_s, sc_e):
            lo = np.searchsorted(it_e, sc_starts[i], side="right")
            hi = np.searchsorted(it_s, sc_ends[i], side="left")
            for j in range(lo, hi):
                start, end = max(sc_starts[i], it_s[j]), min(sc_ends[i], it_e[j])
                if start < end:
                    rows.append((sc_chroms[sc_s], start, end, sc_ids[i]))
    frame = pd.DataFrame({"chrom": np.array([r[0] for r in rows], dtype=object),
                          "start": np.array([r[1] for r in rows], dtype=np.int64),
                          "end": np.array([r[2] for r in rows], dtype=np.int64)})
    return frame, np.array([r[3] for r in rows], dtype=np.int64), n_groups < n_iter


def _random_intervals(rng, n, chroms, max_len, span=100_000):
    start = rng.integers(0, span, n)
    return pd.DataFrame({"chrom": rng.choice(chroms, n), "start": start, "end": start + rng.integers(1, max_len, n)})


@pytest.mark.parametrize("case", ["same", "overlapping", "disjoint", "touching", "other_chroms", "categorical",
                                  "one_to_one_cut"])
def test_intersection_of_scope_and_iterator_is_that_by_row(case):
    rng = np.random.default_rng(SEED)
    chroms = ["chr1", "chr2", "chrX", "unknown_b", "unknown_a"]
    iterator = _random_intervals(rng, 400, chroms, 3000)
    scope = _random_intervals(rng, 300, chroms, 8000)
    if case == "same":
        scope = iterator
    elif case == "disjoint":
        iterator = iterator.assign(start=np.arange(400) * 500, end=np.arange(400) * 500 + 300)
    elif case == "touching":
        iterator = iterator.assign(start=np.arange(400) * 500, end=np.arange(400) * 500 + 500)
    elif case == "other_chroms":
        scope = scope.assign(chrom=rng.choice(["chr2", "chrY", "unknown_c"], len(scope)))
    elif case == "categorical":
        iterator = iterator.assign(chrom=iterator["chrom"].astype("category"))
        scope = scope.assign(chrom=scope["chrom"].astype(object))
    elif case == "one_to_one_cut":
        iterator = iterator.assign(start=np.arange(400) * 500, end=np.arange(400) * 500 + 300, chrom="chr1")
        scope = iterator.assign(start=iterator["start"] + 10, end=iterator["end"] + 50)
    expected, expected_ids, expected_merged = _intersect_by_row(scope, iterator)
    got, ids, merged = _shared._intersect_scope_with_merged_iterator(scope, iterator)
    assert len(expected) > 0
    pdt.assert_frame_equal(got, expected)
    np.testing.assert_array_equal(ids, expected_ids)
    assert ids.dtype == expected_ids.dtype
    assert merged == expected_merged
    assert merged == (case in ("same", "overlapping", "other_chroms", "categorical"))
    again, again_ids = _shared._intersect_scope_with_iterator(scope, iterator)
    pdt.assert_frame_equal(again, got)
    np.testing.assert_array_equal(again_ids, ids)


def test_intersection_with_nothing_in_common_is_empty():
    iterator = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 100], "end": [50, 150]})
    scope = pd.DataFrame({"chrom": ["chr2", "chr1"], "start": [0, 60], "end": [50, 90]})
    got, ids, merged = _shared._intersect_scope_with_merged_iterator(scope, iterator)
    assert list(got.columns) == ["chrom", "start", "end"] and len(got) == 0 and len(ids) == 0 and not merged


def test_an_iterator_of_overlapping_intervals_still_warns():
    iterator = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1"], "start": [100, 150, 400], "end": [200, 250, 500]})
    scope = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [1000]})
    with pytest.warns(Warning, match="Overlapping intervals were used as an iterator"):
        out = pm.gextract("dense_track", scope, iterator=iterator)
    assert out[["start", "end"]].to_numpy().tolist() == [[100, 250], [400, 500]]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = pm.gextract("dense_track", scope, iterator=iterator.iloc[[0, 2]])
    assert out[["start", "end"]].to_numpy().tolist() == [[100, 200], [400, 500]]


@pytest.mark.parametrize("num_bins", [1, 5, 256, 257, 70_000])
def test_group_by_bin_is_a_stable_sort_of_the_bins(num_bins):
    rng = np.random.default_rng(SEED)
    flat = rng.integers(0, num_bins, 5000) // 2 * 2 % num_bins     # some bins have no row
    counts = np.bincount(flat, minlength=num_bins)
    order, bins, starts, ends = summary._group_by_bin(flat, counts)
    expected_order = np.argsort(flat, kind="mergesort")
    np.testing.assert_array_equal(order, expected_order)
    expected_bins, expected_starts = np.unique(flat[expected_order], return_index=True)
    np.testing.assert_array_equal(bins, expected_bins)
    np.testing.assert_array_equal(starts, expected_starts)
    np.testing.assert_array_equal(ends, np.r_[expected_starts[1:], len(flat)])


def test_gbins_of_many_values_per_bin():
    breaks = [-1, 0.05, 0.2, 10]
    scope = pm.gintervals_all()
    values = pm.gextract(["dense_track", "dense_track * 2"], scope)
    bins = np.digitize(values["dense_track"].to_numpy(), breaks, right=True) - 1
    got = pm.gbins_summary("dense_track", breaks, expr="dense_track * 2", intervals=scope)
    quantiles = pm.gbins_quantiles("dense_track", breaks, expr="dense_track * 2", percentiles=[0.5], intervals=scope)
    for b in range(3):
        v = values["dense_track * 2"].to_numpy()[bins == b]
        v = v[~np.isnan(v)]
        assert got[b, 0] == (bins == b).sum()
        assert got[b, 2] == v.min() and got[b, 3] == v.max()
        np.testing.assert_allclose(got[b, 4], v.sum())
        np.testing.assert_allclose(quantiles[b, 0], pm.gquantiles(
            "dense_track * 2", 0.5, values.loc[bins == b, ["chrom", "start", "end"]]).iloc[0])


def test_tsv_numbers_are_python_s_15_digits():
    """The numbers of gextract(file=) are "%.15g" of Python (whole numbers below 1e15 without a
    point), for doubles of any size."""
    rng = np.random.default_rng(SEED)
    values = np.concatenate([
        rng.integers(0, 2**64, 200_000, dtype=np.uint64).view(np.float64),      # any bits
        rng.random(50_000).astype(np.float32).astype(np.float64),
        rng.normal(size=50_000) * 10.0 ** rng.integers(-320, 308, 50_000),
        [0.0, -0.0, 1e15, 1e16, 123456789012345.6, 0.1, 1 / 3, 5e-324, 1.7976931348623157e308, np.inf, -np.inf,
         np.nan, 1e-5, 2.5e-7, 999999999999999.9, 0.5, -1234.0],
    ])

    def text(v):
        if v != v:
            return "nan"
        if abs(v) < 1e15 and v == np.floor(v) and not (v == 0 and np.signbit(v)):
            return str(int(v))
        return f"{v:.15g}"

    got = _pymisha.pm_tsv_rows([values], 0, len(values)).split("\n")
    assert got[-1] == "" and got[:-1] == [text(v) for v in values.tolist()]
