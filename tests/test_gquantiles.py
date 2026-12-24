import conftest
import numpy as np
import pytest

import pymisha as pm


def test_gquantiles_dense_track_matches_numpy():
    intervals = pm.gintervals_all()
    percentiles = [0.1, 0.5, 0.9]

    values = conftest.extract_values("dense_track", intervals)
    expected = np.nanquantile(values, percentiles)

    result = pm.gquantiles("dense_track", percentiles, intervals)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-12, atol=1e-12)


def test_gquantiles_accepts_scalar_percentile():
    intervals = pm.gintervals_all()
    values = conftest.extract_values("dense_track", intervals)
    expected = np.nanquantile(values, [0.5])[0]

    result = pm.gquantiles("dense_track", 0.5, intervals)
    assert result.iloc[0] == pytest.approx(expected)


def test_gquantiles_rejects_out_of_range_percentiles():
    intervals = pm.gintervals_all()
    with pytest.raises(ValueError, match=r"Percentile \(-0.1\) is not in \[0, 1\] range"):
        pm.gquantiles("dense_track", [-0.1, 1.1], intervals)


def test_gquantiles_sparse_track_matches_numpy():
    intervals = pm.gintervals_all()
    percentiles = [0.25, 0.5, 0.75]

    values = conftest.extract_values("sparse_track", intervals)
    expected = np.nanquantile(values, percentiles)

    result = pm.gquantiles("sparse_track", percentiles, intervals)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-12, atol=1e-12)


def test_gquantiles_python_path_merges_unsorted_overlapping_scope():
    """vars= evaluates in Python; the scope is merged there as the C++ scan merges it."""
    import pandas as pd

    scope = pd.DataFrame({"chrom": ["chr2", "chr1", "chr1", "chr1"], "start": [1000, 5000, 4000, 9000],
                          "end": [3000, 7000, 6000, 9500]})
    for it in (50, None):
        expected = pm.gquantiles("dense_track", [0.1, 0.5, 0.9], scope, iterator=it)
        got = pm.gquantiles("dense_track * k", [0.1, 0.5, 0.9], scope, iterator=it, vars={"k": 1})
        np.testing.assert_allclose(got.to_numpy(), expected.to_numpy(), rtol=1e-12)


def test_gquantiles_vtrack_on_intervals_alone_needs_iterator():
    """A vtrack on an intervals source has no iterator of its own: R's error without iterator=."""
    pm.gvtrack_create("gquantiles_cov_vt", pm.gintervals(["chr1", "chr2"], [1000, 3000], [2500, 4000]),
                      func="coverage")
    try:
        scope = pm.gintervals(["chr1", "chr2"], [0, 100], [20000, 5000])
        with pytest.raises(ValueError, match="Cannot implicitly determine iterator policy"):
            pm.gquantiles("gquantiles_cov_vt", 0.5, scope)
        with pytest.raises(ValueError, match="Cannot implicitly determine iterator policy"):
            pm.gquantiles("gquantiles_cov_vt * k", 0.5, scope, vars={"k": 1})
    finally:
        pm.gvtrack_rm("gquantiles_cov_vt")


def test_gquantiles_r_positional_band_says_to_pass_band_by_keyword():
    """R's gquantiles(expr, percentiles, intervals, iterator, band): a band passed 5th lands on vars,
    which says to pass it as band= (it raised "cannot convert dictionary update sequence element")."""
    scope = pm.gintervals_2d("chr1", 0, 100000, "chr1", 0, 100000)
    for band in ((-50000, 0), [-50000, 0], np.array([-50000, 0])):
        with pytest.raises(TypeError, match=r"vars must be a dict.*band 5th.*band="):
            pm.gquantiles("rects_track", 0.5, scope, None, band)


def _type7_quantile(values, percentile):
    """Type-7 quantile of a list of floats, infinities taken as limits.

    numpy's own lerp returns NaN whenever an infinite order statistic takes part
    (``inf * 0``, or ``inf - inf``), so the brute force spells the limits out: equal
    order statistics give that value, an integral index its own element, and an
    interpolation that touches an infinity gives that infinity.
    """
    v = sorted(float(x) for x in values if not np.isnan(x))
    index = (len(v) - 1) * percentile
    i1, i2 = int(np.floor(index)), int(np.ceil(index))
    weight = index - i1
    if v[i1] == v[i2] or weight <= 0:
        return v[i1]
    if weight >= 1:
        return v[i2]
    if np.isinf(v[i1]):
        return v[i1]
    if np.isinf(v[i2]):
        return v[i2]
    return v[i1] * (1 - weight) + v[i2] * weight


@pytest.mark.parametrize("expr", ["np.log(dense_track)", "-np.log(dense_track)"])
def test_gquantiles_infinite_values(expr):
    """An order statistic of +-Inf is that infinity, not NaN."""
    intervals = pm.gintervals_all()
    values = conftest.extract_values(expr, intervals)
    assert np.isinf(values).any()

    percentiles = [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]
    expected = [_type7_quantile(values, p) for p in percentiles]
    result = pm.gquantiles(expr, percentiles, intervals).to_numpy()
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("max_data_size", [10_000_000, 3000])
@pytest.mark.parametrize("expr", ["np.log(dense_track)", "-np.log(dense_track)"])
def test_infinite_quantiles_are_the_same_on_every_path(expr, max_data_size):
    """The C++ scan, the Python path (an expression with a variable), kept whole or sampled, and torch."""
    intervals = pm.gintervals_all()
    percentiles = [0, 0.001, 0.01, 0.25, 0.5, 0.75, 0.99, 0.999, 1]
    expected = pm.gquantiles(expr, percentiles, intervals)
    assert np.isinf(expected).any() and not np.isnan(expected).any()
    with pm.gwith_config(max_data_size=max_data_size):
        # fewer than 100,000 values: exact at the edges kept beside the sample
        got = pm.gquantiles(f"({expr}) * one", percentiles, intervals, vars={"one": 1})
        np.testing.assert_array_equal(got, expected)
    pytest.importorskip("torch")
    np.testing.assert_array_equal(pm.gquantiles(expr, percentiles, intervals, device="cpu"), expected)


def test_gsummary_infinite_values_keep_min_max():
    """The min/max of a stream holding an infinity stay infinite."""
    intervals = pm.gintervals_all()
    values = conftest.extract_values("np.log(dense_track)", intervals)
    res = pm.gsummary("np.log(dense_track)", intervals)
    assert np.isneginf(res["Min"])
    assert res["Max"] == pytest.approx(np.nanmax(values))
