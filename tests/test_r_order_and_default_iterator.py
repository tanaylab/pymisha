"""R misha 5.14.2 parity: gextract row order, and the default iterator of an
expression made only of virtual tracks."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm


@pytest.fixture
def vt():
    pm.gvtrack_create("vt_dflt", "dense_track", func="avg")
    pm.gvtrack_create("vt_seq", None, func="kmer.count", kmer="CG", strand=1)
    yield
    pm.gvtrack_rm("vt_dflt")
    pm.gvtrack_rm("vt_seq")


def test_gextract_rows_in_genome_order():
    # R: chr1:100, chr1:2000, chr2, chrX; intervalIDs name the caller's rows
    a = pd.DataFrame({"chrom": ["X", "1", "2", "1"], "start": [1, 2000, 4, 100], "end": [10, 2020, 40, 120]})
    res = pm.gextract("dense_track", a)
    assert res["chrom"].astype(str).tolist() == ["chr1", "chr1", "chr2", "chrX"]
    assert res["start"].tolist() == [100, 2000, 4, 1]
    assert res["intervalID"].tolist() == [4, 2, 3, 1]
    binned = pm.gextract("dense_track", a, iterator=10)
    assert binned["intervalID"].tolist()[:4] == [4, 4, 2, 2]


def test_value_vtrack_iterates_its_source_bins(vt):
    iv = pm.gintervals("chr1", 0, 10000)
    s = pm.gsummary("vt_dflt", iv)
    assert s["Total intervals"] == 200          # R: dense_track's 50 bp bins
    assert s["Mean"] == pytest.approx(0.04798889, rel=1e-6)
    assert s["Std dev"] == pytest.approx(0.05005616, rel=1e-6)
    assert pm.gquantiles("vt_dflt", [0.5], iv).tolist() == pytest.approx([0.04])
    assert len(pm.gscreen("vt_dflt > 0.05", iv)) == 40
    np.testing.assert_array_equal(pm.gdist("vt_dflt", [0, 0.05, 1], intervals=iv), [81, 72])
    assert len(pm.glookup(np.array([1, 2]), "vt_dflt", [0, 0.05, 1], intervals=iv)) == 200
    assert len(pm.gpartition("vt_dflt", [0, 0.05, 1], iv)) == 87
    assert pm.gcor("vt_dflt", "vt_dflt * vt_dflt", intervals=iv)[0] == pytest.approx(0.9265149, rel=1e-6)


@pytest.mark.parametrize("call", [
    lambda iv: pm.gextract("vt_seq", iv),
    lambda iv: pm.gscreen("vt_seq > 0", iv),
    lambda iv: pm.gsummary("vt_seq", iv),
])
def test_sequence_vtrack_without_iterator_is_an_error(vt, call):
    with pytest.raises(Exception, match="Cannot implicitly determine iterator policy"):
        call(pm.gintervals("chr1", 0, 1000))


def test_sequence_vtrack_with_iterator_works(vt):
    res = pm.gextract("vt_seq", pm.gintervals("chr1", 0, 1000), iterator=500)
    assert len(res) == 2


FORMATS = {
    "gextract": lambda e, iv, **kw: pm.gextract(e, iv, **kw),
    "gscreen": lambda e, iv, **kw: pm.gscreen(f"({e}) > 0", iv, **kw),
    "gsummary": lambda e, iv, **kw: pm.gsummary(e, iv, **kw),
    "gquantiles": lambda e, iv, **kw: pm.gquantiles(e, 0.5, iv, **kw),
    "gdist": lambda e, iv, **kw: pm.gdist(e, [0, 1, 1000], intervals=iv, **kw),
    "gsample": lambda e, iv, **kw: pm.gsample(e, 1, iv, **kw),
    "gpartition": lambda e, iv, **kw: pm.gpartition(e, [0, 1, 1000], iv, **kw),
    "gcor": lambda e, iv, **kw: pm.gcor(e, e, intervals=iv, **kw),
    "giterator_intervals": lambda e, iv, **kw: pm.giterator_intervals(e, iv, **kw),
}


@pytest.fixture
def formats():
    for name, src in (("vt_d", "dense_track"), ("vt_s", "sparse_track"), ("vt_a", "array_track"),
                      ("vt_s2", "sparse_track")):
        pm.gvtrack_create(name, src, "avg")
    yield
    pm.gvtrack_clear()


@pytest.mark.parametrize("func", FORMATS)
def test_tracks_of_different_formats_need_an_iterator(formats, func):
    """R's error, for the tracks an expression names and the sources of its virtual tracks. An
    expression of virtual tracks gave one value over each scope interval."""
    iv = pm.gintervals("chr1", 0, 2000)
    for expr in ("vt_s + vt_d", "vt_s + vt_a", "vt_d + vt_a", "dense_track + vt_s", "sparse_track + vt_d",
                 "dense_track + vt_a", "array_track + vt_s"):
        with pytest.raises(ValueError, match="implicitly determine iterator policy(.|\n)*different formats"):
            FORMATS[func](expr, iv)
        FORMATS[func](expr, iv, iterator=100)
    FORMATS[func]("vt_s + vt_s2", iv)
    FORMATS[func]("sparse_track + vt_s", iv)


def test_expressions_of_different_formats_need_an_iterator(formats):
    iv = pm.gintervals("chr1", 0, 2000)
    msg = "track expressions contain tracks in different formats"
    with pytest.raises(ValueError, match=msg):
        pm.gextract(["vt_s", "vt_d"], iv)
    with pytest.raises(ValueError, match=msg):
        pm.gcor("vt_s", "vt_d", intervals=iv)
    assert len(pm.gextract(["vt_s", "vt_d"], iv, iterator=100)) == 20


def test_track_create_of_different_formats_needs_an_iterator(formats):
    with pytest.raises(ValueError, match="different formats"):
        pm.gtrack_create("test.vt_formats", "", "vt_s + vt_d")
    assert not pm.gtrack_exists("test.vt_formats")
