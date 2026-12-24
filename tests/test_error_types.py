"""pymisha.error is a ValueError, and the handlers that tell the two apart still do."""
import pickle

import numpy as np
import pytest

import pymisha as pm
from pymisha import _quadtree, extract


def test_error_is_a_value_error():
    assert issubclass(pm.error, ValueError)
    e = pickle.loads(pickle.dumps(pm.error("x")))
    assert type(e) is pm.error and str(e) == "x"


@pytest.mark.parametrize("call", [
    lambda: pm.gtrack_info("no_such_track"),
    lambda: pm.gtrack_modify("dense_track", "no_such_function(", pm.gintervals("chr1", 0, 100)),
    lambda: pm.gsample("dense_track", 0),
    lambda: pm.gextract("dense_track * 'a'", pm.gintervals("chr1", 0, 100)),
])
def test_what_is_documented_as_a_value_error_is_one(call):
    with pytest.raises(ValueError):
        call()


def _raises(*a, **k):
    raise pm.error("from C++")


def test_a_failed_query_of_a_damaged_track_is_not_retried_in_python(monkeypatch):
    if not _quadtree._HAS_CPP_QUADTREE:
        pytest.skip("no C++ quad-tree reader")

    class Stub:
        error = pm.error
        pm_quadtree_query_stats_batch = staticmethod(_raises)
    monkeypatch.setattr(_quadtree, "_pymisha", Stub)
    data = (-9).to_bytes(4, "little", signed=True) + bytes(60)
    with pytest.raises(pm.error, match="from C\\+\\+"):
        _quadtree.query_2d_track_stats_batch(data, False, 1, 12, np.array([[0, 0, 5, 5]]))


def test_an_error_of_the_scope_is_raised_by_the_parts_of_a_file(monkeypatch):
    scope = pm.gintervals("chr1", 0, 100)
    monkeypatch.setattr(extract._shared, "_with_canonical_chroms", _raises)
    with pytest.raises(pm.error, match="from C\\+\\+"):
        extract._file_parts(scope, 10, 10, None, scope)
