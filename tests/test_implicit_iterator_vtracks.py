"""With no iterator, virtual tracks on the sequence or on intervals next to a virtual track of a real
track are evaluated over the iterator of that track, as in R misha (whose values are frozen here)."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

IV = {"chrom": ["chr1"], "start": [0], "end": [2000]}


@pytest.fixture(autouse=True)
def _vtracks():
    pm.gvtrack_clear()
    pm.gvtrack_create("vd", "dense_track", "avg")
    pm.gvtrack_create("vs", "sparse_track", "avg")
    pm.gvtrack_create("va", "array_track", "avg")
    pm.gvtrack_create("vk", None, "kmer.count", kmer="AC")
    pm.gvtrack_create("vi", "annotations", "distance")
    pm.gvtrack_create("vv", pd.DataFrame({"chrom": ["chr1"], "start": [100], "end": [900], "value": [3.0]}), "avg")
    # evaluated in Python
    pm.gvtrack_create("vf", "dense_track", "avg", filter=pm.gintervals("chr1", 0, 100))
    yield
    pm.gvtrack_clear()


# expression, iterator, and R's rows and sum
MIXED = [
    ("vd + vk", 50, 40, 233.617777746171),
    ("vd + vi", 50, 40, 2.61777774617076),
    ("vd + vv", 50, 40, 49.379999987781),
    ("vd + vk + vi", 50, 40, 233.617777746171),
    ("subdir.dense_track2 + vd + vk", 50, 40, 238.853333238512),
    ("vs + vk", "sparse_track", 4, 31.6355555653572),
    ("vs + vi", "sparse_track", 4, 1.63555556535721),
    ("va + vk", "array_track", 4, 646.766670227051),
    ("va + vi + vk", "array_track", 4, 646.766670227051),
]


@pytest.mark.parametrize("expr,iterator,rows,total", MIXED)
def test_the_track_gives_the_iterator(expr, iterator, rows, total):
    iv = pd.DataFrame(IV)
    df = pm.gextract(expr, iv)
    assert len(df) == rows
    assert df[expr].sum() == pytest.approx(total, rel=1e-12)
    want = pm.gextract(expr, iv, iterator=iterator)
    pd.testing.assert_frame_equal(df, want)
    s = pm.gsummary(expr, iv)
    assert s["Total intervals"] == rows
    assert s["Sum"] == pytest.approx(total, rel=1e-12)
    hits, hits_want = (pm.gscreen(f"{expr} > 1", iv, iterator=i) for i in (None, iterator))
    assert (hits is None) == (hits_want is None)
    if hits is not None:
        pd.testing.assert_frame_equal(hits, hits_want)
    np.testing.assert_array_equal(pm.gquantiles(expr, [0.2, 0.8], iv), pm.gquantiles(expr, [0.2, 0.8], iv, iterator))


@pytest.mark.parametrize("exprs,rows", [(["vd", "vk"], 40), (["vk", "vd"], 40), (["vk", "vs"], 4), (["vi", "vf"], 40)])
def test_of_several_expressions(exprs, rows):
    df = pm.gextract(exprs, pd.DataFrame(IV))
    assert len(df) == rows
    iterator = "sparse_track" if "vs" in exprs else 50
    pd.testing.assert_frame_equal(df, pm.gextract(exprs, pd.DataFrame(IV), iterator=iterator))


def test_on_torch():
    pytest.importorskip("torch")
    df = pm.gextract("vd + vk", pd.DataFrame(IV), device="cpu")
    np.testing.assert_allclose(df["vd + vk"], pm.gextract("vd + vk", pd.DataFrame(IV))["vd + vk"], rtol=1e-6)


def test_gtrack_create():
    try:
        pm.gtrack_create("test.implicit", "", "vd + vk")
        assert pm.gtrack_info("test.implicit")["bin_size"] == 50
        got = pm.gextract("test.implicit", pd.DataFrame(IV))["test.implicit"]
        np.testing.assert_allclose(got, pm.gextract("vd + vk", pd.DataFrame(IV))["vd + vk"], rtol=1e-6)
    finally:
        if pm.gtrack_exists("test.implicit"):
            pm.gtrack_rm("test.implicit", force=True)


@pytest.mark.parametrize("expr,message", [
    ("vk", "sequence-based virtual track"), ("vk + vi", "sequence-based virtual track"),
    ("vk + vv", "sequence-based virtual track"), ("vi", "does not contain any tracks"),
    ("vv", "does not contain any tracks"), ("vd + vs + vk", "tracks in different formats"),
    ("dense_track + va + vk", "tracks in different formats"),
])
def test_no_track_or_different_tracks_are_refused(expr, message):
    for fn in (lambda: pm.gextract(expr, pd.DataFrame(IV)), lambda: pm.gsummary(expr, pd.DataFrame(IV)),
               lambda: pm.gscreen(f"{expr} > 0", pd.DataFrame(IV))):
        with pytest.raises(ValueError, match=message):
            fn()
