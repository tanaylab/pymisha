import conftest
import numpy as np
import pandas as pd
import pytest

import pymisha as pm
import pymisha.summary as pm_summary


def _expected_summary(values):
    total = float(values.size)
    if total == 0:
        return {
            "Total intervals": 0.0,
            "NaN intervals": 0.0,
            "Min": np.nan,
            "Max": np.nan,
            "Sum": np.nan,
            "Mean": np.nan,
            "Std dev": np.nan,
        }

    nan_mask = np.isnan(values)
    num_nan = float(np.count_nonzero(nan_mask))
    num_non_nan = values.size - num_nan
    if num_non_nan == 0:
        min_val = max_val = sum_val = mean_val = stdev_val = np.nan
    else:
        valid = values[~nan_mask]
        min_val = float(np.min(valid))
        max_val = float(np.max(valid))
        sum_val = float(np.sum(valid))
        mean_val = float(sum_val / num_non_nan)
        stdev_val = float(np.std(valid, ddof=1)) if num_non_nan > 1 else np.nan

    return {
        "Total intervals": total,
        "NaN intervals": num_nan,
        "Min": min_val,
        "Max": max_val,
        "Sum": sum_val,
        "Mean": mean_val,
        "Std dev": stdev_val,
    }


def _assert_summary_matches(summary, expected):
    for key, exp in expected.items():
        val = summary[key]
        if np.isnan(exp):
            assert np.isnan(val)
        else:
            assert val == pytest.approx(exp)


def test_gsummary_dense_track_all_intervals():
    intervals = pm.gintervals_all()
    values = conftest.extract_values("dense_track", intervals)
    expected = _expected_summary(values)

    summary = pm.gsummary("dense_track", intervals)
    _assert_summary_matches(summary, expected)


def test_gsummary_dense_track_filtered_intervals():
    intervals = pm.gscreen("dense_track > 0.2", pm.gintervals_all())
    values = conftest.extract_values("dense_track", intervals)
    expected = _expected_summary(values)

    summary = pm.gsummary("dense_track", intervals)
    _assert_summary_matches(summary, expected)


def test_gsummary_sparse_track_all_intervals():
    intervals = pm.gintervals_all()
    values = conftest.extract_values("sparse_track", intervals)
    expected = _expected_summary(values)

    summary = pm.gsummary("sparse_track", intervals)
    _assert_summary_matches(summary, expected)


def test_gsummary_vtrack_streaming_uses_stable_variance(monkeypatch):
    iter_df = pd.DataFrame(
        {
            "chrom": ["chr1"] * 10,
            "start": np.arange(10, dtype=int),
            "end": np.arange(1, 11, dtype=int),
            "intervalID": np.arange(1, 11, dtype=int),
        }
    )

    monkeypatch.setattr(
        pm_summary._shared,
        "_iterated_intervals",
        lambda intervals, iterator, **kw: iter_df,
    )

    result = pm_summary._gsummary_vtrack_streaming(
        "1000000000000.0 + (START % 2)",
        intervals=None,
        iterator=1,
    )

    expected_std = np.std(1000000000000.0 + (iter_df["start"].to_numpy(dtype=float) % 2.0), ddof=1)
    assert result["Std dev"] == pytest.approx(expected_std)
    assert result["Std dev"] > 0.0


def test_gsummary_near_constant_large_input_finite_stdev():
    """C++ pm_summary returns a finite std dev (not NaN) on near-constant
    large-magnitude input.

    The streaming summary uses the naive two-term variance formula
    (sum(x^2)/(n-1) - n*mean^2/(n-1)), which underflows to a tiny negative
    value from catastrophic cancellation when the spread is small relative
    to the mean. Mirrors R misha 5.7.4: std dev returns 0 instead of NaN on
    nearly-constant input. The clamp guarantees finiteness; it does not
    recover the accurate value (already lost to cancellation).
    """
    # ``dense_track * 0`` forces the C++ (pm_summary) path and yields an
    # exactly-constant large value (1e9) at every non-NaN bin; true std is 0.
    summary = pm.gsummary("dense_track * 0 + 1e9", pm.gintervals_all())
    std = summary["Std dev"]
    assert np.isfinite(std)
    assert std >= 0.0


def test_gintervals_summary_near_constant_large_input_finite_stdev():
    """Per-interval C++ summary returns finite std dev on near-constant
    large input (same 5.7.4 catastrophic-cancellation clamp)."""
    res = pm.gintervals_summary("dense_track * 0 + 1e9", pm.gintervals_all())
    stds = res["Std dev"].to_numpy(dtype=float)
    assert np.isfinite(stds).all()
    assert (stds >= 0.0).all()


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


def test_gsummary_empty_intervals():
    """gsummary on an empty intervals DataFrame returns all-NaN summary with zero counts."""
    empty_intervals = pd.DataFrame(
        {"chrom": pd.Series([], dtype=str), "start": pd.Series([], dtype=int), "end": pd.Series([], dtype=int)}
    )
    summary = pm.gsummary("dense_track", empty_intervals)
    expected = _expected_summary(np.array([], dtype=float))
    _assert_summary_matches(summary, expected)


def test_gsummary_single_bp_interval():
    """gsummary on a 1-bp interval returns correct stats for a single value."""
    # Use chrom 1, position 0-1 (1 bp)
    intervals = pd.DataFrame({"chrom": ["1"], "start": [0], "end": [1]})
    values = conftest.extract_values("dense_track", intervals)
    expected = _expected_summary(values)

    summary = pm.gsummary("dense_track", intervals)
    _assert_summary_matches(summary, expected)

    # A single non-NaN value should have NaN std dev (ddof=1 with n=1)
    if values.size == 1 and not np.isnan(values[0]):
        assert np.isnan(summary["Std dev"])


def test_gsummary_single_bin_all_values():
    """gsummary on a small region produces stats matching the extracted values."""
    # Pick a small region that maps to a single iterator bin
    intervals = pd.DataFrame({"chrom": ["1"], "start": [0], "end": [100]})
    values = conftest.extract_values("dense_track", intervals)
    expected = _expected_summary(values)

    summary = pm.gsummary("dense_track", intervals)
    _assert_summary_matches(summary, expected)


def test_gsummary_sparse_track_name_iterator_over_touching_scope():
    """A sparse track named as the iterator over a touching scope counts each of its
    intervals once, as its implicit iterator and the C++ scan of a merged scope do."""
    scope = pm.gintervals(["1", "1"], [0, 20], [20, 120])  # sparse_track has [0, 50) and [100, 150)
    expected = pm.gsummary("sparse_track", scope)
    got = pm.gsummary("sparse_track", scope, iterator="sparse_track")
    assert expected["Total intervals"] == 2
    pd.testing.assert_series_equal(got, expected)


def test_gsummary_python_path_merges_unsorted_overlapping_scope():
    """vars= evaluates in Python; the scope is merged there as the C++ scan merges it."""
    scope = pd.DataFrame({"chrom": ["chr2", "chr1", "chr1", "chr1"], "start": [1000, 5000, 4000, 9000],
                          "end": [3000, 7000, 6000, 9500]})
    for it in (50, None):
        expected = pm.gsummary("dense_track", scope, iterator=it)
        got = pm.gsummary("dense_track * k", scope, iterator=it, vars={"k": 1})
        pd.testing.assert_series_equal(got, expected, rtol=1e-12)


def test_gsummary_vtrack_on_intervals_alone_needs_iterator():
    """A vtrack on an intervals source has no iterator of its own: R's error without iterator=."""
    pm.gvtrack_create("gsummary_cov_vt", pm.gintervals(["chr1", "chr2"], [1000, 3000], [2500, 4000]),
                      func="coverage")
    try:
        scope = pm.gintervals(["chr1", "chr2"], [0, 100], [20000, 5000])
        for kw in ({}, {"vars": {"k": 1}}):
            expr = "gsummary_cov_vt * k" if kw else "gsummary_cov_vt"
            with pytest.raises(ValueError, match="Cannot implicitly determine iterator policy"):
                pm.gsummary(expr, scope, **kw)
        assert pm.gsummary("gsummary_cov_vt", scope, iterator=100)["Total intervals"] > 0
    finally:
        pm.gvtrack_rm("gsummary_cov_vt")


def test_gsummary_sparse_and_array_iterator_not_limited_by_max_data_size():
    """The intervals of a Sparse or Array track named as the iterator are read whatever
    max_data_size: it limits results, as in R."""
    for it in ("sparse_track", "array_track"):
        n = len(pm.gextract(it, pm.gintervals_all()))
        expected = pm.gsummary("dense_track", iterator=it)
        with pm.gwith_config(max_data_size=n // 2):
            got = pm.gsummary("dense_track", iterator=it)
            q = pm.gquantiles("dense_track", 0.5, iterator=it)
        pd.testing.assert_series_equal(got, expected)
        assert np.isfinite(q.iloc[0])


def test_gsummary_vtrack_on_sparse_track_iterates_its_intervals():
    """A vtrack on a Sparse track, alone, with iterator=None iterates the track's intervals, as
    the track itself does (R), over the merged scope."""
    pm.gvtrack_create("gsummary_sparse_vt", "sparse_track", func="avg")
    try:
        scope = pm.gintervals(["chr1", "chr1", "chr2"], [0, 5000, 1000], [20000, 8000, 30000])
        expected = pm.gsummary("sparse_track", scope)
        pd.testing.assert_series_equal(pm.gsummary("gsummary_sparse_vt", scope), expected)
        pd.testing.assert_series_equal(pm.gsummary("gsummary_sparse_vt * k", scope, vars={"k": 1}), expected)
    finally:
        pm.gvtrack_rm("gsummary_sparse_vt")


def test_gsummary_r_positional_band_says_to_pass_band_by_keyword():
    """R's gsummary(expr, intervals, iterator, band): a band passed 4th lands on vars, which says to
    pass it as band= (it raised "cannot convert dictionary update sequence element")."""
    scope = pm.gintervals_2d("chr1", 0, 100000, "chr1", 0, 100000)
    for band in ((-50000, 0), [-50000, 0], np.array([-50000, 0])):
        with pytest.raises(TypeError, match=r"vars must be a dict.*band 4th.*band="):
            pm.gsummary("rects_track", scope, None, band)
    # vars given 4th as a dict still works
    scope1d = pm.gintervals("chr1", 0, 1000)
    pd.testing.assert_series_equal(pm.gsummary("dense_track + k", scope1d, 100, {"k": 1}),
                                   pm.gsummary("dense_track + k", scope1d, iterator=100, vars={"k": 1}))


def test_gsummary_vars_takes_what_dict_takes():
    plain = pm.gsummary("dense_track", pm.gintervals("chr1", 0, 1000))
    for v in (pd.Series({"k": 2.0}), [("k", 2.0)]):
        scaled = pm.gsummary("dense_track * k", pm.gintervals("chr1", 0, 1000), vars=v)
        assert scaled["Mean"] == pytest.approx(2 * plain["Mean"])
