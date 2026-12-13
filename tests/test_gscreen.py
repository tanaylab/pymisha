"""gscreen: the Python path (vars=, or a virtual track evaluated in Python) against the C++ path."""

import pandas as pd
import pytest

import pymisha as pm


@pytest.fixture(autouse=True)
def _db(_init_db):
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def test_gscreen_python_path_merges_unsorted_overlapping_scope():
    """vars= evaluates in Python; the scope is merged (and the rows ordered) as the C++ scan does."""
    scope = pd.DataFrame({"chrom": ["chr2", "chr1", "chr1", "chr1"], "start": [1000, 5000, 4000, 9000],
                          "end": [3000, 7000, 6000, 9500]})
    for it in (50, None, "sparse_track"):
        expected = pm.gscreen("dense_track > 0.15", scope, iterator=it)
        got = pm.gscreen("dense_track > k", scope, iterator=it, vars={"k": 0.15})
        pd.testing.assert_frame_equal(got.reset_index(drop=True), expected.reset_index(drop=True),
                                      check_dtype=False)


def test_gscreen_python_path_evaluates_nan_vtrack_values():
    """A NaN vtrack value is passed to the expression, as on the C++ path (np.isnan(v) can select),
    not read as False."""
    pm.gvtrack_create("gscreen_nan_vt", "sparse_track", func="avg")
    scope = pm.gintervals("chr1", 0, 20000)
    for cond in ("np.isnan(gscreen_nan_vt) & (dense_track > {})", "(gscreen_nan_vt > {}) ^ (dense_track > 0.1)"):
        expected = pm.gscreen(cond.format(0.1), scope, iterator=50)
        got = pm.gscreen(cond.format("k"), scope, iterator=50, vars={"k": 0.1})
        assert expected is not None
        pd.testing.assert_frame_equal(got, expected, check_dtype=False)


def test_gscreen_vtrack_on_sparse_track_iterates_its_intervals():
    pm.gvtrack_create("gscreen_sparse_vt", "sparse_track", func="avg")
    scope = pm.gintervals("chr1", 0, 50000)
    expected = pm.gscreen("sparse_track > 0.4", scope)
    pd.testing.assert_frame_equal(pm.gscreen("gscreen_sparse_vt > 0.4", scope), expected)
    pd.testing.assert_frame_equal(pm.gscreen("gscreen_sparse_vt > k", scope, vars={"k": 0.4}), expected,
                                  check_dtype=False)
