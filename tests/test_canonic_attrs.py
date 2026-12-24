"""The mapping that gintervals_canonic leaves in DataFrame.attrs goes through pandas."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest

import pymisha as pm


@pytest.fixture(autouse=True)
def _ensure_db(_init_db):
    yield
    if "canon_v" in pm.gvtrack_ls():
        pm.gvtrack_rm("canon_v")


def _a():
    return pm.gintervals(1, [0, 500], [100, 600])


@pytest.mark.parametrize("other", [
    pm.gintervals_from_tuples,                                           # 1 row: another length
    lambda _: pd.DataFrame({"chrom": "chr1", "start": [50, 2000], "end": [300, 2100]}),   # equal mappings
    lambda _: pd.DataFrame({"chrom": "chr1", "start": [2000, 50], "end": [2100, 300]}),   # others
], ids=["length", "equal", "different"])
def test_canonic_intervals_are_concatenated_and_filter_a_vtrack(other):
    b = other([("chr1", 50, 300)])
    canon = [pm.gintervals_canonic(x) for x in (_a(), b)]
    both = pd.concat(canon)
    assert len(both) == 2 + len(b)
    pm.gvtrack_create("canon_v", "dense_track", "avg")
    pm.gvtrack_filter("canon_v", [_a(), b])
    got = pm.gextract("canon_v", pm.gintervals(1, 0, 3000), iterator=100)["canon_v"].to_numpy()
    pm.gvtrack_filter("canon_v", pd.concat([_a(), b.astype({"chrom": object})], ignore_index=True))
    want = pm.gextract("canon_v", pm.gintervals(1, 0, 3000), iterator=100)["canon_v"].to_numpy()
    np.testing.assert_array_equal(got, want)
    assert np.isnan(got).any() and not np.isnan(got).all()


def test_2d_canonic_intervals_are_concatenated():
    a = pm.gintervals_canonic(pm.gintervals_2d(1, [0, 500], [100, 600], 1, 0, 50))
    b = pm.gintervals_canonic(pm.gintervals_2d(1, [500, 0], [600, 100], 2, 0, 50).iloc[::-1])
    assert len(pd.concat([a, b])) == 4


def test_mapping_is_an_array():
    iv = pd.DataFrame({"chrom": "chr1", "start": [0, 200, 100], "end": [150, 300, 250]})
    res = pm.gintervals_canonic(iv.assign(start=[0, 260, 200]).assign(end=[150, 300, 250]))
    m = res.attrs["mapping"]
    assert isinstance(m, np.ndarray) and m.tolist() == [1, 3, 2]
    assert (m - 1).tolist() == [0, 2, 1] and (m == 2).tolist() == [False, False, True]
    assert (m != np.array([1, 3, 3])).tolist() == [False, False, True]
    assert res.iloc[m - 1]["start"].tolist() == [0, 260, 200]
    for same in (copy.deepcopy(m), pickle.loads(pickle.dumps(m))):
        assert same.tolist() == m.tolist() and {"mapping": same} == {"mapping": m}
    assert {"mapping": m} != {"mapping": m + 1} and {"mapping": m} != {"mapping": m[:2]}
