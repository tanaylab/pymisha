"""Model and function virtual tracks in gextract, gscreen, gsummary, gquantiles and gdist."""
import shutil
import threading

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_vt, _shared

_SIZES = {"chr1": 500000, "chr2": 300000, "chrX": 200000}
# the middle of chr1, the end of chr2 (a cut last span), the start of chrX
_SCOPE = pd.DataFrame({"chrom": ["chr1", "chr2", "chrX"], "start": [1000, 290013, 0],
                       "end": [60000, 300000, 5000]})


def _gc_bins(chrom, bin_size=32):
    """Per bin of the chromosome grid: the G/C count of its bases; the last partial bin is left out."""
    size = _SIZES[chrom]
    end = size // bin_size * bin_size
    seq = pm.gseq_extract(pd.DataFrame({"chrom": [chrom], "start": [0], "end": [end]}))[0].upper()
    gc = np.frombuffer(seq.encode(), dtype=np.uint8)
    gc = np.isin(gc, [ord("G"), ord("C")]).reshape(-1, bin_size).sum(axis=1).astype(float)
    starts = np.arange(0, end, bin_size)
    return pd.DataFrame({"chrom": chrom, "start": starts, "end": starts + bin_size}), gc


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("mvq") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    parts = [_gc_bins(c) for c in _SIZES]
    pm.gtrack_create_dense("gc_track", "gc counts", pd.concat([p[0] for p in parts], ignore_index=True),
                           np.concatenate([p[1] for p in parts]), binsize=32)
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _model(**kw):
    return GcModel(2048, 32, 32, **kw)


def _values(df, col):
    return df[col].to_numpy(dtype=float)


def _same(a, b, col_a, col_b):
    assert a is not None and b is not None
    pd.testing.assert_frame_equal(a[["chrom", "start", "end", "intervalID"]],
                                  b[["chrom", "start", "end", "intervalID"]])
    np.testing.assert_allclose(_values(a, col_a), _values(b, col_b), equal_nan=True)


def test_grid_equals_stored_track():
    pm.gvtrack_create("m", _model(), head="gc")
    _same(pm.gextract("m", _SCOPE, iterator=32), pm.gextract("gc_track", _SCOPE, iterator=32), "m", "gc_track")


def test_grid_with_stride():
    pm.gvtrack_create("m", _model(), head="gc", stride=256)
    _same(pm.gextract("m", _SCOPE, iterator=32), pm.gextract("gc_track", _SCOPE, iterator=32), "m", "gc_track")


@pytest.mark.parametrize("it", [20, 200])
@pytest.mark.parametrize("func", ["avg", "max", "sum"])
def test_iterator_20_and_200(it, func):
    pm.gvtrack_create("m", _model(), func=func, head="gc")
    pm.gvtrack_create("t", "gc_track", func=func)
    _same(pm.gextract("m", _SCOPE, iterator=it), pm.gextract("t", _SCOPE, iterator=it), "m", "t")


def test_shifts():
    pm.gvtrack_create("m", _model(), head="gc", sshift=-100, eshift=70)
    pm.gvtrack_create("t", "gc_track", sshift=-100, eshift=70)
    _same(pm.gextract("m", _SCOPE, iterator=50), pm.gextract("t", _SCOPE, iterator=50), "m", "t")


def test_mixed_expression():
    pm.gvtrack_create("m", _model(), head="gc")
    _same(pm.gextract("m + dense_track", _SCOPE, iterator=32, colnames="v"),
          pm.gextract("gc_track + dense_track", _SCOPE, iterator=32, colnames="v"), "v", "v")


def test_two_heads_one_evaluation():
    one = _model()
    pm.gvtrack_create("a", one, head="gc")
    pm.gextract("a", _SCOPE, iterator=32)
    two = _model()
    pm.gvtrack_create("a", two, head="gc")
    pm.gvtrack_create("b", two, head="idx")
    df = pm.gextract(["a", "b"], _SCOPE, iterator=32)
    assert (two.calls, two.windows) == (one.calls, one.windows)
    _same(df, pm.gextract("gc_track", _SCOPE, iterator=32), "a", "gc_track")
    # with stride = span every bin is predicted once: bin index within its 1024 bp span
    mid = df[(df.chrom == "chr1")]
    np.testing.assert_array_equal(_values(mid, "b"), (mid.start.to_numpy() % 1024) // 32)


def test_no_iterator_iterates_bin_size():
    pm.gvtrack_create("m", _model(), head="gc")
    _same(pm.gextract("m", _SCOPE), pm.gextract("m", _SCOPE, iterator=32), "m", "m")


def test_no_iterator_mixed_bin_sizes_errors():
    pm.gvtrack_create("m", _model(), head="gc")
    with pytest.raises(ValueError, match="different bin sizes"):
        pm.gextract("m + dense_track", _SCOPE)


def test_redefine_between_queries():
    pm.gvtrack_create("m", _model(), head="gc")
    a = pm.gextract("m", _SCOPE, iterator=32)
    pm.gvtrack_create("m", _model(), head="idx")
    b = pm.gextract("m", _SCOPE, iterator=32)
    _same(a, pm.gextract("gc_track", _SCOPE, iterator=32), "m", "gc_track")
    c1 = b[b.chrom == "chr1"]
    np.testing.assert_array_equal(_values(c1, "m"), (c1.start.to_numpy() % 1024) // 32)


def test_overlay_is_thread_local():
    scope = _SCOPE.iloc[:1]
    pm.gvtrack_create("m", _model(), head="gc")
    inside, go_on, seen = threading.Event(), threading.Event(), {}

    def other():
        with _model_vt.prepared(["m"], scope, 32):
            inside.set()
            go_on.wait(60)
            seen["src"] = _shared._VTRACKS["m"]["src"]
            seen["df"] = pm.gextract("m", scope, iterator=32)

    t = threading.Thread(target=other)
    t.start()
    assert inside.wait(60)
    try:
        assert _shared._VTRACKS["m"]["kind"] == "model"     # not this thread's overlay
        pm.gvtrack_create("m", _model(), head="idx")
        mine = pm.gextract("m", scope, iterator=32)
    finally:
        go_on.set()
        t.join(60)
    np.testing.assert_array_equal(_values(mine, "m"), (mine.start.to_numpy() % 1024) // 32)
    assert isinstance(seen["src"], pd.DataFrame)
    _same(seen["df"], pm.gextract("gc_track", scope, iterator=32), "m", "gc_track")
    assert getattr(_shared._VT_OVERLAY, "entries", None) is None


def test_overlay_removed_on_error():
    pm.gvtrack_create("m", _model(), head="gc")
    with pytest.raises(ValueError, match="Track no_such_name does not exist"):
        pm.gextract("m + no_such_name", _SCOPE, iterator=32)
    assert getattr(_shared._VT_OVERLAY, "entries", None) is None
    assert _shared._VTRACKS["m"]["kind"] == "model"


def test_multitasking_on():
    # 800 kb at iterator 4: 200,000 bins, which the scan splits between kids
    pm.gvtrack_create("m", _model(), head="gc")
    scope = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 0], "end": [500000, 300000]})
    old = dict(pm.CONFIG)
    try:
        pm.CONFIG.update(multitasking=False)
        single = pm.gextract("m", scope, iterator=4)
        pm.CONFIG.update(multitasking=True, min_processes=4, max_processes=4)
        multi = pm.gextract("m", scope, iterator=4)
        q_multi = pm.gquantiles("m", [0.2, 0.5], scope, iterator=4)
    finally:
        pm.CONFIG.clear()
        pm.CONFIG.update(old)
    _same(multi, single, "m", "m")
    np.testing.assert_allclose(q_multi, pm.gquantiles("gc_track", [0.2, 0.5], scope, iterator=4))


def test_frames_centre_bins():
    rng = np.random.default_rng(60427)
    start = np.sort(rng.choice(np.arange(100, 100000, 200), 20, replace=False))
    iv = pd.DataFrame({"chrom": "chr1", "start": start, "end": start + 1})
    m = _model()
    pm.gvtrack_create("gc", m, head="gc", sshift=-32, eshift=31)
    pm.gvtrack_create("idx", m, head="idx", sshift=-32, eshift=31)
    df = pm.gextract(["gc", "idx"], iv, iterator=iv)
    np.testing.assert_array_equal(_values(df, "idx"), np.full(len(iv), 15.5))
    # centre (start - 32 + start + 32) // 2 = start: bins [start-32, start) and [start, start+32)
    seqs = pm.gseq_extract(pd.DataFrame({"chrom": "chr1", "start": start - 32, "end": start + 32}))
    gc = np.array([sum(b in "GCgc" for b in s) for s in seqs]) / 2
    np.testing.assert_allclose(_values(df, "gc"), gc)


def test_overlapping_intervals():
    iv = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [1000, 1050, 7000],
                       "end": [1100, 3200, 7100]})
    m = ProbedGcModel(2048, 32, 32)
    for func in ["avg", "sum", "min", "max", "nearest", "stddev", "first", "last", "exists", "size"]:
        pm.gvtrack_create("gc", m, func=func, head="gc", sshift=-10, eshift=10)
        pm.gvtrack_create("idx", m, func=func, head="idx", sshift=-10, eshift=10)
        calls = m.calls
        df = pm.gextract(["gc", "idx"], iv, iterator=iv)
        # one run for both heads, after the geometry call the first query makes
        assert m.calls == calls + (2 if func == "avg" else 1)
        for i in range(len(iv)):
            one = pm.gextract(["gc", "idx"], iv.iloc[[i]], iterator=iv.iloc[[i]])
            np.testing.assert_allclose(df[["gc", "idx"]].to_numpy()[i], one[["gc", "idx"]].to_numpy()[0],
                                       rtol=1e-6, equal_nan=True, err_msg=func)


def test_keep_order():
    pm.gvtrack_create("m", _model(), head="gc")
    scope = _SCOPE.iloc[[2, 0, 1]].reset_index(drop=True)
    df = pm.gextract(["m", "gc_track"], scope, iterator=64)
    kept = pm.gextract(["m", "gc_track"], scope, iterator=64, keep_order=True)
    assert df["intervalID"].iloc[0] != 1
    pd.testing.assert_frame_equal(kept, df.sort_values("intervalID", kind="stable").reset_index(drop=True))


def test_overlapping_intervals_unsupported_func():
    iv = pd.DataFrame({"chrom": "chr1", "start": [1000, 1050], "end": [1100, 1200]})
    pm.gvtrack_create("m", _model(), func="quantile", params=0.5, head="gc")
    with pytest.raises(NotImplementedError, match="quantile"):
        pm.gextract("m", iv, iterator=iv)


def test_point_with_shifts_centre_two_bins():
    # a point [p, p + 1) with shifts -32 and +31 is the 64 bp frame [p - 32, p + 32): bins 15 and 16
    p = np.array([5000, 5010, 90000])      # the first two overlap after shifts
    iv = pd.DataFrame({"chrom": "chr1", "start": p, "end": p + 1})
    m = _model()
    pm.gvtrack_create("gc", m, func="avg", head="gc", sshift=-32, eshift=31)
    pm.gvtrack_create("idx", m, func="avg", head="idx", sshift=-32, eshift=31)
    df = pm.gextract(["gc", "idx"], iv, iterator=iv)
    np.testing.assert_array_equal(_values(df, "idx"), np.full(len(iv), 15.5))
    seqs = pm.gseq_extract(pd.DataFrame({"chrom": "chr1", "start": p - 32, "end": p + 32}))
    np.testing.assert_allclose(_values(df, "gc"), [sum(b in "GCgc" for b in s) / 2 for s in seqs])
    alone = pm.gextract(["gc", "idx"], iv.iloc[[2]], iterator=iv.iloc[[2]])
    np.testing.assert_array_equal(df[["gc", "idx"]].to_numpy()[2], alone[["gc", "idx"]].to_numpy()[0])


@pytest.mark.parametrize("starts", [[1000, 5000, 9000], [1000, 1050, 9000]])
def test_python_only_function_uses_frames(starts):
    iv = pd.DataFrame({"chrom": "chr1", "start": starts, "end": np.array(starts) + 300})
    m = _model()
    pm.gvtrack_create("m", m, func="max", head="gc", sshift=-20, eshift=20)
    pm.gvtrack_create("f", lambda d: (d["end"] - d["start"]).to_numpy() * 1.5, sshift=-20, eshift=20)
    a = pm.gextract(["m", "f"], iv, iterator=iv)
    b = pm.gextract(["m * k", "f * k"], iv, iterator=iv, colnames=["m", "f"], vars={"k": 1})
    _same(a, b, "m", "m")
    _same(a, b, "f", "f")
    np.testing.assert_array_equal(_values(a, "f"), np.full(3, 510.0))
    for i in range(len(iv)):    # each frame alone, in the C++ scan
        one = pm.gextract(["m", "f"], iv.iloc[[i]], iterator=iv.iloc[[i]])
        np.testing.assert_array_equal(b[["m", "f"]].to_numpy()[i], one[["m", "f"]].to_numpy()[0])


def test_function_overlapping_bins():
    pm.gvtrack_create("f", lambda d: (d["end"] - d["start"]).to_numpy(), sshift=-60, eshift=60)
    df = pm.gextract("f", pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [300]}), iterator=100)
    np.testing.assert_array_equal(_values(df, "f"), [160, 220, 220])


def test_function_source():
    seen = []

    def width(intervals):
        seen.append(intervals)
        return (intervals["end"] - intervals["start"]).to_numpy()

    pm.gvtrack_create("f", width)
    iv = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [100, 5000, 0], "end": [400, 5003, 1000]})
    df = pm.gextract("f", iv, iterator=iv)
    np.testing.assert_array_equal(_values(df, "f"), [300, 3, 1000])
    assert len(seen) == 1
    df = pm.gextract("f", pd.DataFrame({"chrom": ["chr1"], "start": [10], "end": [345]}), iterator=100)
    np.testing.assert_array_equal(_values(df, "f"), [90, 100, 100, 45])
    pm.gvtrack_create("f", width, sshift=-10, eshift=10)
    np.testing.assert_array_equal(_values(pm.gextract("f", iv, iterator=iv), "f"), [320, 23, 1010])


def test_gscreen_gsummary_gquantiles_gdist():
    pm.gvtrack_create("m", _model(), head="gc")
    pd.testing.assert_frame_equal(pm.gscreen("m > 18", _SCOPE, iterator=32),
                                  pm.gscreen("gc_track > 18", _SCOPE, iterator=32))
    pd.testing.assert_series_equal(pm.gsummary("m", _SCOPE, iterator=32),
                                   pm.gsummary("gc_track", _SCOPE, iterator=32))
    pd.testing.assert_series_equal(pm.gquantiles("m", [0.1, 0.5, 0.9], _SCOPE, iterator=32),
                                   pm.gquantiles("gc_track", [0.1, 0.5, 0.9], _SCOPE, iterator=32))
    breaks = [0, 8, 16, 24, 32]
    np.testing.assert_array_equal(pm.gdist("m", breaks, intervals=_SCOPE, iterator=32),
                                  pm.gdist("gc_track", breaks, intervals=_SCOPE, iterator=32))


def test_refuses_over_limit(monkeypatch):
    # a filter: the query cannot run in pieces
    monkeypatch.setattr(_model_vt, "MAX_BINS", 100)
    m = ProbedGcModel(2048, 32, 32)
    pm.gvtrack_create("m", m, head="gc")
    pm.gvtrack_filter("m", pd.DataFrame({"chrom": ["chr1"], "start": [2000], "end": [3000]}))
    with pytest.raises(ValueError, match="output bins.*track"):
        pm.gextract("m", _SCOPE, iterator=32)
    assert m.windows == 1      # only the call that reads the model's geometry


def test_empty_scope():
    m = _model()
    pm.gvtrack_create("m", m, head="gc")
    empty = pd.DataFrame({"chrom": pd.Series([], dtype=str), "start": pd.Series([], dtype=int),
                          "end": pd.Series([], dtype=int)})
    assert pm.gextract("m", empty, iterator=32) is None
    assert pm.gextract("m", empty, iterator=empty) is None
    assert m.windows == 0


def test_float_iterator_is_a_bin_size():
    pm.gvtrack_create("m", _model(), head="idx")
    _same(pm.gextract("m", _SCOPE, iterator=32.0), pm.gextract("m", _SCOPE, iterator=32), "m", "m")


def test_gquantiles_percentile_keyword():
    pm.gvtrack_create("m", _model(), head="gc")
    pct = np.array([0.1, 0.5])
    pd.testing.assert_series_equal(pm.gquantiles("m", percentile=pct, intervals=_SCOPE, iterator=32),
                                   pm.gquantiles("gc_track", percentile=pct, intervals=_SCOPE, iterator=32))


class _NoCopyModel(GcModel):
    def __deepcopy__(self, memo):
        raise TypeError("cannot copy a model")


def test_database_switch_keeps_the_model():
    from _dbpath import TESTDB_ROOT as other

    m = _NoCopyModel(2048, 32, 32)
    pm.gvtrack_create("m", m, head="gc")
    root = _shared._GROOT
    with pm.gwith_db(str(other)):
        pass
    assert root == _shared._GROOT
    assert pm.gvtrack_info("m")["src"] is m


def test_frame_cut_to_chromosome():
    # a frame shifted past the chromosome start is cut first, with or without overlapping frames
    one = pd.DataFrame({"chrom": ["chrX"], "start": [0], "end": [700]})
    two = pd.DataFrame({"chrom": ["chrX", "chrX"], "start": [0, 100], "end": [700, 800]})
    pm.gvtrack_create("m", _model(), func="min", head="gc", sshift=-40, eshift=30)
    assert pm.gextract("m", one, iterator=one)["m"].iloc[0] == pm.gextract("m", two, iterator=two)["m"].iloc[0]


@pytest.mark.parametrize("ends", [[3000, 5000], [5000, 9000]])
def test_function_touching_and_overlapping_scope(ends):
    # each row the scan gives, cut to its own scope interval, gets the function's value for it
    def f(d):
        return (d["start"] % 1000 + d["end"] - d["start"]).to_numpy(dtype=float)

    pm.gvtrack_create("f", f)
    df = pm.gextract("f", pd.DataFrame({"chrom": "chr1", "start": [1000, 3000], "end": ends}), iterator=32)
    np.testing.assert_array_equal(_values(df, "f"), f(df))


def test_run_keeps_only_bins_and_heads_read(monkeypatch):
    # what a run holds is the planned bins of the heads read, not every window's whole output
    shapes = []
    run_model = _model_vt.run_model

    def record(*a, **kw):
        out = run_model(*a, **kw)
        shapes.append(tuple(out.shape))
        return out

    monkeypatch.setattr(_model_vt, "run_model", record)
    pm.gvtrack_create("m", _model(), head="gc")
    pm.gextract("m", _SCOPE, iterator=32)
    assert len(shapes) == 1 and shapes[0][1] == 1      # the bins of the windows met, one head
    p = np.arange(1000, 50000, 5000)
    frames = pd.DataFrame({"chrom": "chr1", "start": p, "end": p + 1})
    pm.gvtrack_create("f", _model(), head="idx", sshift=-32, eshift=31)
    pm.gextract("f", frames, iterator=frames)                     # C++ scan: 2 bins per frame
    both = pd.concat([frames, frames.assign(start=p + 10, end=p + 11)]).sort_values("start")
    pm.gextract("f", both, iterator=both)                         # overlapping: Python path
    assert shapes[1:] == [(20, 1), (40, 1)]


def test_gtrack_create_and_smooth():
    pm.gvtrack_create("m", _model(), head="gc")
    try:
        pm.gtrack_create("from_m", "", "m", iterator=32)
        pm.gtrack_create("from_m_default", "", "m")     # the model's bin size
        pm.gtrack_smooth("smooth_m", "", "m", 500, iterator=32)
        pm.gtrack_smooth("smooth_t", "", "gc_track", 500, iterator=32)
        _same(pm.gextract("from_m", _SCOPE, iterator=32), pm.gextract("gc_track", _SCOPE, iterator=32),
              "from_m", "gc_track")
        _same(pm.gextract("from_m_default", _SCOPE, iterator=32),
              pm.gextract("gc_track", _SCOPE, iterator=32), "from_m_default", "gc_track")
        _same(pm.gextract("smooth_m", _SCOPE, iterator=32), pm.gextract("smooth_t", _SCOPE, iterator=32),
              "smooth_m", "smooth_t")
        frames = pd.DataFrame({"chrom": "chr1", "start": [1000, 5000], "end": [1100, 5400]})
        pm.gtrack_create("frames_m", "", "m", iterator=frames)
        np.testing.assert_allclose(_values(pm.gextract("frames_m", frames, iterator=frames), "frames_m"),
                                   _values(pm.gextract("m", frames, iterator=frames), "m"))
    finally:
        for t in ("from_m", "from_m_default", "smooth_m", "smooth_t", "frames_m"):
            if pm.gtrack_exists(t):
                pm.gtrack_rm(t, force=True)


@pytest.mark.parametrize("func", ["exists", "size", "avg"])
def test_frame_shifted_off_chromosome(func):
    # the last frame lies past chr1's end after the shifts: NaN, alone or next to overlapping frames
    iv = pd.DataFrame({"chrom": "chr1", "start": [1000, 1050, 499990], "end": [1100, 1150, 500000]})
    pm.gvtrack_create("m", _model(), func=func, head="gc", sshift=50, eshift=50)
    alone = pm.gextract("m", iv.iloc[[2]], iterator=iv.iloc[[2]])
    together = pm.gextract("m", iv, iterator=iv)        # overlapping: the Python path
    assert np.isnan(alone["m"].iloc[0]) and np.isnan(together["m"].iloc[2])
