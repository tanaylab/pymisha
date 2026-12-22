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
