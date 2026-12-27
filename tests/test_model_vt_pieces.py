"""Model virtual tracks over more than MAX_BINS output bins run in pieces in every function that
evaluates them: each gives the values of one run over the whole scope (MAX_BINS lowered here)."""
import os
import shutil
import signal
import warnings

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_vt, _shared

# the cap the tests lower MAX_BINS to: 10 to 20 pieces over the scopes below
_CAP = 2000
# three chromosomes, a scope interval of each (chrX's from 0)
_SCOPE = pd.DataFrame({"chrom": ["chr1", "chr2", "chrX"], "start": [1000, 50000, 0],
                       "end": [150000, 160000, 60000]})
# unsorted, overlapping and duplicated intervals, as gextract takes them
_MESSY = pd.DataFrame({"chrom": ["chr2", "chr1", "chr1", "chr1", "chrX"], "start": [5000, 70000, 1000, 60000, 1000],
                       "end": [90000, 72000, 100000, 100000, 40000], "name": list("abcde")})


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("mvp") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(autouse=True)
def _vtracks():
    pm.gvtrack_clear()
    # gc counts (whole numbers); bin indices read through overlapping windows and shifts
    pm.gvtrack_create("g", GcModel(1024, 16, 32), head="gc")
    pm.gvtrack_create("m", GcModel(1024, 16, 32, stride=64), head="idx", sshift=-40, eshift=40)
    yield
    pm.gvtrack_clear()


def _frames():
    """Intervals 1 to 300 bp long, at least 100 bp apart (no overlap after the shifts)."""
    rng = np.random.default_rng(60427)
    parts = []
    for chrom in ("chr1", "chr2", "chrX"):
        start = np.cumsum(rng.integers(400, 1000, 150))
        parts.append(pd.DataFrame({"chrom": chrom, "start": start, "end": start + rng.integers(1, 300, 150)}))
    return pd.concat(parts, ignore_index=True)


def _iterator(name):
    return _frames() if name == "frames" else name


def _split(monkeypatch, fn, cap=_CAP):
    """fn() with MAX_BINS lowered to cap, which must run it in pieces."""
    seen = []
    real = _model_vt.scope_pieces

    def spy(*a, **kw):
        res = real(*a, **kw)
        if res is not None:
            seen.append(len(res[0]))
        return res

    with monkeypatch.context() as mp:
        mp.setattr(_model_vt, "MAX_BINS", cap)
        mp.setattr(_model_vt, "scope_pieces", spy)
        out = fn()
    assert seen and max(seen) > 2, seen
    return out


def _clean_state():
    """Nothing of a query in pieces is left in this thread."""
    assert getattr(_shared._VT_OVERLAY, "entries", None) is None
    assert not getattr(_model_vt._IN_PIECES, "on", False)
    assert _shared._RNG_STREAM_DEPTH == 0
    assert "cb" not in vars(_shared._progress_state)


# --------------------------------------------------------------------------- aggregates

_CASES = [("g", 100), ("g", 16), ("g", "frames"), ("g", "sparse_track"), ("g", None), ("m", 100), ("m", "frames"),
          ("m + g", 100)]


@pytest.mark.parametrize(("expr", "it"), _CASES)
def test_gdist_gquantiles_in_pieces(monkeypatch, expr, it):
    it = _iterator(it)
    sc = it if isinstance(it, pd.DataFrame) else _SCOPE
    breaks = [0, 2, 5, 7.5, 10, 15, 20, 40]
    pct = [0, 0.1, 0.25, 0.5, 0.77, 0.9, 1]
    whole = (pm.gdist(expr, breaks, intervals=sc, iterator=it), pm.gquantiles(expr, pct, sc, it),
             pm.gdist(expr, breaks, expr, [0, 10, 40], intervals=sc, iterator=it, dataframe=True))
    split = _split(monkeypatch, lambda: (pm.gdist(expr, breaks, intervals=sc, iterator=it),
                                         pm.gquantiles(expr, pct, sc, it),
                                         pm.gdist(expr, breaks, expr, [0, 10, 40], intervals=sc, iterator=it,
                                                  dataframe=True)))
    np.testing.assert_array_equal(split[0], whole[0])
    pd.testing.assert_series_equal(split[1], whole[1], check_exact=True)
    pd.testing.assert_frame_equal(split[2], whole[2], check_exact=True)
    assert whole[0].sum() > 100


@pytest.mark.parametrize(("expr", "it"), _CASES)
def test_gsummary_in_pieces(monkeypatch, expr, it):
    it = _iterator(it)
    sc = it if isinstance(it, pd.DataFrame) else _SCOPE
    whole = pm.gsummary(expr, sc, it)
    split = _split(monkeypatch, lambda: pm.gsummary(expr, sc, it))
    exact = ["Total intervals", "NaN intervals", "Min", "Max"]
    pd.testing.assert_series_equal(split[exact], whole[exact], check_exact=True)
    # sums added piece after piece; deviations combined pairwise
    pd.testing.assert_series_equal(split[["Sum", "Mean"]], whole[["Sum", "Mean"]], check_exact=False, rtol=1e-13)
    pd.testing.assert_series_equal(split[["Std dev"]], whole[["Std dev"]], check_exact=False, rtol=1e-9)
    if expr == "g" and (it is None or isinstance(it, int) and it == 16):    # whole numbers: exact sums
        assert split["Sum"] == whole["Sum"]


class _Offset(GcModel):
    """gc / 7 + 1000: a large mean, a small spread."""

    def score(self, codes):
        return super().score(codes) / 7.0 + 1000.0


def test_gsummary_std_dev_in_pieces_is_accurate(monkeypatch):
    pm.gvtrack_create("o", _Offset(1024, 16, 32), head="gc")
    whole = pm.gsummary("o", _SCOPE, 16)
    split = _split(monkeypatch, lambda: pm.gsummary("o", _SCOPE, 16))
    x = pm.gextract("o", _SCOPE, 16)["o"].to_numpy().astype(np.longdouble)
    exact = float(np.sqrt(((x - x.mean()) ** 2).sum() / (len(x) - 1)))
    assert abs(split["Std dev"] - exact) <= 1e-12 * exact
    assert abs(whole["Std dev"] - exact) <= 1e-9 * exact
    assert split["Sum"] == pytest.approx(whole["Sum"], rel=1e-14)


class _Special(GcModel):
    """gc, with NaN where gc is 0..2, inf where it is 25 and -inf where it is 26."""

    def score(self, codes):
        out = super().score(codes)
        gc = out.copy()
        out[gc <= 2] = np.nan
        out[gc == 25] = np.inf
        out[gc == 26] = -np.inf
        return out


@pytest.mark.parametrize("values", ["nan", "inf"])
def test_gsummary_nan_and_inf_in_pieces(monkeypatch, values):
    class Only(_Special):
        def score(self, codes):
            out = super().score(codes)
            if values == "nan":
                out[np.isinf(out)] = 5
            return out

    pm.gvtrack_create("s", Only(1024, 16, 32), head="gc")
    whole = pm.gsummary("s", _SCOPE, 32)
    split = _split(monkeypatch, lambda: pm.gsummary("s", _SCOPE, 32))
    assert whole["NaN intervals"] > 0
    if values == "inf":
        assert np.isnan(whole["Std dev"]) and whole["Min"] == -np.inf and whole["Max"] == np.inf
        pd.testing.assert_series_equal(split, whole, check_exact=True)
    else:
        pd.testing.assert_series_equal(split.drop("Std dev"), whole.drop("Std dev"), check_exact=True)
        assert split["Std dev"] == pytest.approx(whole["Std dev"], rel=1e-12)


def test_gquantiles_in_pieces_over_max_data_size(monkeypatch):
    # more values than max_data_size: a uniform sample of that many, with the warning, drawn
    # from numpy's generator (the scope has fewer values than the 200,000 lowest and highest that
    # are kept beside a sample)
    monkeypatch.setattr("pymisha.summary._QUANTILE_EDGE_DATA_SIZE", 100)
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 2000)
    pct = [0.1, 0.5, 0.9]
    with pytest.warns(RuntimeWarning, match="quantiles are approximate"):
        np.random.seed(60427)
        first = _split(monkeypatch, lambda: pm.gquantiles("g", pct, _SCOPE, 32))
    with pytest.warns(RuntimeWarning, match="quantiles are approximate"):
        np.random.seed(60427)
        again = _split(monkeypatch, lambda: pm.gquantiles("g", pct, _SCOPE, 32))
    pd.testing.assert_series_equal(first, again)
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 10_000_000)
    exact = pm.gquantiles("g", pct, _SCOPE, 32)
    np.testing.assert_allclose(first.to_numpy(), exact.to_numpy(), atol=2)
    # as many values as max_data_size: exact, no warning
    n = int(pm.gsummary("g", _SCOPE, 32)["Total intervals"])
    monkeypatch.setitem(pm.CONFIG, "max_data_size", n)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pd.testing.assert_series_equal(_split(monkeypatch, lambda: pm.gquantiles("g", pct, _SCOPE, 32)), exact)


# --------------------------------------------------------------------------- gextract

@pytest.mark.parametrize(("expr", "it", "scope"), [
    ("g", 100, None), ("m", 16, "messy"), (["g", "m", "dense_track * g", "f"], 100, "scope"),
    ("m", "frames", "frames"), ("g", "sparse_track", "scope"), ("g", None, "scope"), ("g", "frames", "scope")])
def test_gextract_in_pieces(monkeypatch, expr, it, scope):
    pm.gvtrack_create("f", lambda r: (r["start"] % 7).to_numpy(dtype=float))
    it = _iterator(it)
    sc = {"messy": _MESSY, "scope": _SCOPE, "frames": it, None: None}[scope]
    whole = pm.gextract(expr, sc, it)
    split = _split(monkeypatch, lambda: pm.gextract(expr, sc, it))
    pd.testing.assert_frame_equal(split, whole, check_exact=True)
    assert len(whole) > 300


@pytest.mark.parametrize("it", [100, 16])
def test_gextract_keep_order_in_pieces(monkeypatch, it):
    """keep_order=True: the rows of each input interval together and in the intervals' order, though
    the pieces follow the genome and may cut an interval."""
    sc = _MESSY.iloc[::-1].reset_index(drop=True)
    for kw in ({}, {"intervals_join": "intervals"}):
        whole = pm.gextract(["g", "m"], sc, it, keep_order=True, **kw)
        split = _split(monkeypatch, lambda kw=kw: pm.gextract(["g", "m"], sc, it, keep_order=True, **kw))
        pd.testing.assert_frame_equal(split, whole, check_exact=True)
    ids = pm.gextract("g", sc, it, keep_order=True)["intervalID"]
    assert ids.is_monotonic_increasing and ids.nunique() > 3
    assert not pm.gextract("g", sc, it)["intervalID"].is_monotonic_increasing


def test_gextract_in_pieces_joins_and_names(monkeypatch):
    for kw in ({"intervals_join": "intervals"}, {"intervals_join": "none"}, {"colnames": ["a", "b"]}):
        whole = pm.gextract(["g", "g * 2"], _MESSY, 32, **kw)
        split = _split(monkeypatch, lambda kw=kw: pm.gextract(["g", "g * 2"], _MESSY, 32, **kw))
        pd.testing.assert_frame_equal(split, whole, check_exact=True)
    assert "name" in whole.columns or "a" in whole.columns


def test_gextract_intervals_set_out_in_pieces(monkeypatch):
    whole = pm.gextract("g", _SCOPE, 100)
    try:
        assert _split(monkeypatch, lambda: pm.gextract("g", _SCOPE, 100, intervals_set_out="mvp_out")) is None
        got = pm.gintervals_load("mvp_out")
        pd.testing.assert_frame_equal(got.reset_index(drop=True), whole.drop(columns="intervalID"),
                                      check_dtype=False)
    finally:
        if pm.gintervals_exists("mvp_out"):
            pm.gintervals_rm("mvp_out", force=True)


@pytest.mark.parametrize("suffix", ["tsv", "parquet"])
@pytest.mark.parametrize("it", [100, "frames"])
def test_gextract_file_in_pieces(monkeypatch, tmp_path, suffix, it):
    if suffix == "parquet":
        pytest.importorskip("pyarrow")
    it = _iterator(it)
    sc = it if isinstance(it, pd.DataFrame) else _SCOPE
    whole, split = tmp_path / f"whole.{suffix}", tmp_path / f"split.{suffix}"
    pm.gextract(["g", "m"], sc, it, file=str(whole))
    _split(monkeypatch, lambda: pm.gextract(["g", "m"], sc, it, file=str(split)))
    if suffix == "tsv":
        assert split.read_bytes() == whole.read_bytes()
    else:
        import pyarrow.parquet as pq

        assert pq.read_table(split).equals(pq.read_table(whole))
        assert pq.read_schema(split) == pq.read_schema(whole)


def test_gextract_file_in_pieces_by_parts(monkeypatch, tmp_path):
    # a piece of more rows than a part of the file: written a part at a time, as the whole query
    from pymisha import extract

    monkeypatch.setattr(extract, "_FILE_PART_ROWS", 500)
    whole, split = tmp_path / "whole.tsv", tmp_path / "split.tsv"
    pm.gextract("g", _MESSY.iloc[[0, 2, 4]], 8, file=str(whole))
    _split(monkeypatch, lambda: pm.gextract("g", _MESSY.iloc[[0, 2, 4]], 8, file=str(split)), cap=3000)
    assert split.read_bytes() == whole.read_bytes()


def test_gextract_file_order_across_pieces(monkeypatch, tmp_path):
    # R's order puts the rows of [1000, 100000) (the first scope row) before those of
    # [1000, 3000) and the overlapping rows of _MESSY after the interval they start in
    sc = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [1000, 1000], "end": [100000, 3000]})
    for scope in (sc, _MESSY):
        whole = pm.gextract("g", scope, 32)
        pd.testing.assert_frame_equal(_split(monkeypatch, lambda scope=scope: pm.gextract("g", scope, 32), cap=1000),
                                      whole, check_exact=True)
        pm.gextract("g", scope, 32, file=str(tmp_path / "whole.tsv"))
        _split(monkeypatch, lambda scope=scope: pm.gextract("g", scope, 32, file=str(tmp_path / "split.tsv")),
               cap=1000)
        assert (tmp_path / "split.tsv").read_bytes() == (tmp_path / "whole.tsv").read_bytes()
    assert whole["intervalID"].tolist()[:3] == [3, 3, 3]


def test_gextract_max_data_size_in_pieces(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 3000)
    with pytest.raises(Exception, match="exceeded the maximum allowed") as whole:
        pm.gextract("g", _SCOPE, 32)
    seen = []
    real = _model_vt.scope_pieces
    monkeypatch.setattr(_model_vt, "scope_pieces", lambda *a, **kw: seen.append(1) or real(*a, **kw))
    monkeypatch.setattr(_model_vt, "MAX_BINS", _CAP)
    with pytest.raises(Exception, match="exceeded the maximum allowed") as split:
        pm.gextract("g", _SCOPE, 32)
    assert seen
    assert str(split.value) == str(whole.value)
    _clean_state()


# --------------------------------------------------------------------------- functions built on gextract

def test_functions_on_gextract_in_pieces(monkeypatch, tmp_path):
    frames = _frames()
    calls = {
        "gintervals_summary": lambda: pm.gintervals_summary("m", _MESSY, 32),
        "gintervals_summary frames": lambda: pm.gintervals_summary("g", _SCOPE, frames),
        "gintervals_quantiles": lambda: pm.gintervals_quantiles("g", [0.2, 0.5, 0.9], _MESSY, 32),
        "gbins_summary": lambda: pm.gbins_summary("g", [0, 10, 20, 40], expr="m", intervals=_SCOPE, iterator=32),
        "gbins_quantiles": lambda: pm.gbins_quantiles("g", [0, 10, 20, 40], expr="m", percentiles=[0.5, 0.8],
                                                      intervals=_SCOPE, iterator=32),
        "gpartition": lambda: pm.gpartition("g", [0, 10, 20, 40], _SCOPE, iterator=32),
        "gcor": lambda: pm.gcor("g", "m", "g", "dense_track", intervals=_SCOPE, iterator=32),
        "glookup": lambda: pm.glookup([1.0, 2.0, 3.0], "g", [0, 10, 20, 40], intervals=_SCOPE, iterator=32),
        "gintervals_mapply": lambda: pm.gintervals_mapply(np.nanmax, "g", intervals=_MESSY, iterator=32),
        "gextract_matrix": lambda: pm.gextract_matrix("g", frames.assign(end=frames["start"] + 320), iterator=32),
    }
    for name, fn in calls.items():
        whole = fn()
        split = _split(monkeypatch, fn)
        if isinstance(whole, pd.DataFrame):
            pd.testing.assert_frame_equal(split, whole, check_exact=True, obj=name)
        else:
            np.testing.assert_array_equal(split, whole, err_msg=name)
    np.random.seed(60427)
    whole = pm.gsample("g", 50, _SCOPE, iterator=32)
    np.random.seed(60427)
    split = _split(monkeypatch, lambda: pm.gsample("g", 50, _SCOPE, iterator=32))
    np.testing.assert_array_equal(split, whole)


def test_track_writers_on_gextract_in_pieces(monkeypatch, tmp_path):
    def files(track):
        d = pm._pymisha.pm_track_path(track)
        return {f: open(os.path.join(d, f), "rb").read() for f in sorted(os.listdir(d)) if not f.startswith(".")}

    try:
        pm.gtrack_lookup("lk_whole", "", [1.0, 2.0, 3.0], "g", [0, 10, 20, 40], iterator=100)
        _split(monkeypatch, lambda: pm.gtrack_lookup("lk_split", "", [1.0, 2.0, 3.0], "g", [0, 10, 20, 40],
                                                     iterator=100), cap=10000)
        assert files("lk_split") == files("lk_whole")
    finally:
        for t in ("lk_whole", "lk_split"):
            if pm.gtrack_exists(t):
                pm.gtrack_rm(t, force=True)
    whole = pm.gextract_to_npy(["g", "m"], 100, tmp_path / "whole")
    split = _split(monkeypatch, lambda: pm.gextract_to_npy(["g", "m"], 100, tmp_path / "split"), cap=10000)
    for f in sorted(os.listdir(whole)):
        if f.endswith(".npy"):
            np.testing.assert_array_equal(np.load(os.path.join(split, f)), np.load(os.path.join(whole, f)))


# --------------------------------------------------------------------------- progress and interrupts

@pytest.mark.parametrize("func", ["gextract", "gsummary", "gquantiles", "gdist", "gscreen"])
def test_progress_counts_the_pieces(monkeypatch, capfd, func):
    reports = []

    def cb(done, total, pct):
        reports.append((done, total, pct))

    run = {
        "gextract": lambda **kw: pm.gextract("g", _SCOPE, 32, **kw),
        "gsummary": lambda **kw: pm.gsummary("g", _SCOPE, 32, **kw),
        "gquantiles": lambda **kw: pm.gquantiles("g", 0.5, _SCOPE, 32, **kw),
        "gdist": lambda **kw: pm.gdist("g", [0, 10, 40], intervals=_SCOPE, iterator=32, **kw),
        "gscreen": lambda **kw: pm.gscreen("g > 10", _SCOPE, iterator=32, **kw),
    }[func]
    seen = []
    real = _model_vt.scope_pieces
    monkeypatch.setattr(_model_vt, "scope_pieces", lambda *a, **kw: seen.append(real(*a, **kw)) or seen[-1])
    monkeypatch.setattr(_model_vt, "MAX_BINS", _CAP)
    monkeypatch.setitem(pm.CONFIG, "progress", True)    # what the calls on a piece would report
    run(progress=cb)
    n = len(seen[0][0])
    assert reports == [(i, n, int(i * 100 / n)) for i in range(1, n + 1)]
    capfd.readouterr()
    monkeypatch.setitem(pm.CONFIG, "progress_style", "text")
    run(progress=True)
    err = capfd.readouterr().err
    assert err.count(f"{func}: 100%") == 1
    assert err.count("%") == n


class _Interrupted(ProbedGcModel):
    """Ctrl-C, a SIGINT to this process, at its call number ``at``."""

    def __init__(self, *a, at, **kw):
        super().__init__(*a, **kw)
        self.at = at

    def score(self, codes):
        if self.calls + 1 == self.at:
            os.kill(os.getpid(), signal.SIGINT)
        return super().score(codes)


# the scan each function runs on a piece
_SCANS = {"gextract": "pm_extract", "gextract parquet": "pm_extract", "gsummary": "pm_summary",
          "gquantiles": "pm_extract", "gdist": "pm_dist", "gscreen": "pm_screen",
          "gtrack_create": "pm_track_create_expr"}


@pytest.mark.parametrize("func", ["gextract", "gsummary", "gquantiles", "gdist", "gscreen", "gtrack_create",
                                  "gextract parquet"])
@pytest.mark.parametrize("where", ["model", "scan", "between"])
def test_interrupt_in_pieces(monkeypatch, tmp_path, func, where):
    # Ctrl-C while the model scores a piece, as the query of a piece starts, or between pieces
    if signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        pytest.skip("SIGINT is not Python's KeyboardInterrupt here")
    if func == "gextract parquet":
        pytest.importorskip("pyarrow")
    m = _Interrupted(1024, 16, 32, at=12 if where == "model" else 0)
    pm.gvtrack_create("x", m, head="gc")
    stop = {"done": 0}
    if where == "scan":
        real_scan = getattr(pm._pymisha, _SCANS[func])
        scans = []

        def scan(*a, **kw):
            scans.append(1)
            if len(scans) == 3:
                os.kill(os.getpid(), signal.SIGINT)
            return real_scan(*a, **kw)

        monkeypatch.setattr(pm._pymisha, _SCANS[func], scan)

    def cb(done, total, pct):
        stop["done"] = done
        if where == "between" and done == 3:
            os.kill(os.getpid(), signal.SIGINT)

    out = tmp_path / "x.parquet"
    run = {
        "gextract": lambda: pm.gextract("x", _SCOPE, 32, progress=cb),
        "gextract parquet": lambda: pm.gextract("x", _SCOPE, 32, file=str(out), progress=cb),
        "gsummary": lambda: pm.gsummary("x", _SCOPE, 32, progress=cb),
        "gquantiles": lambda: pm.gquantiles("x", 0.5, _SCOPE, 32, progress=cb),
        "gdist": lambda: pm.gdist("x", [0, 10, 40], intervals=_SCOPE, iterator=32, progress=cb),
        "gscreen": lambda: pm.gscreen("x > 10", _SCOPE, iterator=32, progress=cb),
        "gtrack_create": lambda: pm.gtrack_create("x_track", "", "x", iterator=32),
    }[func]
    monkeypatch.setattr(_model_vt, "MAX_BINS", _CAP)
    if func == "gtrack_create":     # its progress is CONFIG's
        monkeypatch.setitem(pm.CONFIG, "progress", cb)
    # the traceback kept, as an interactive session keeps the last one
    with pytest.raises(KeyboardInterrupt) as info:
        run()
    monkeypatch.setitem(pm.CONFIG, "progress", False)
    if where == "scan":
        monkeypatch.setattr(pm._pymisha, _SCANS[func], real_scan)
        assert stop["done"] == 2
    if where == "between":
        assert stop["done"] == 3
    _clean_state()
    assert not pm.gtrack_exists("x_track")
    assert not out.exists()
    del info
    # the next query: as one run over the scope
    m.at = 0
    monkeypatch.setattr(_model_vt, "MAX_BINS", 20_000_000)
    want = pm.gsummary("x", _SCOPE, 32)
    monkeypatch.setattr(_model_vt, "MAX_BINS", _CAP)
    got = pm.gsummary("x", _SCOPE, 32)
    pd.testing.assert_series_equal(got.drop("Std dev"), want.drop("Std dev"), check_exact=True)


# --------------------------------------------------------------------------- not in pieces

def test_not_in_pieces_refused_over_cap(monkeypatch):
    flt = pd.DataFrame({"chrom": ["chr1"], "start": [5000], "end": [6000]})
    pm.gvtrack_create("gf", GcModel(1024, 16, 32), head="gc")
    pm.gvtrack_filter("gf", flt)
    monkeypatch.setattr(_model_vt, "MAX_BINS", _CAP)
    for call in (lambda: pm.gsummary("gf", _SCOPE, 32), lambda: pm.gquantiles("gf", 0.5, _SCOPE, 32),
                 lambda: pm.gdist("gf", [0, 10, 40], intervals=_SCOPE, iterator=32),
                 lambda: pm.gextract("gf", _SCOPE, 32)):
        with pytest.raises(ValueError, match="the query needs"):
            call()
    try:
        with pytest.raises(ValueError, match="the query needs"):
            pm.gtrack_smooth("sm", "", "g", 500, iterator=32)
        assert not pm.gtrack_exists("sm")
    finally:
        if pm.gtrack_exists("sm"):
            pm.gtrack_rm("sm", force=True)
    _clean_state()


def test_pieces_do_not_use_the_cache(monkeypatch):
    m = GcModel(1024, 16, 32)
    m.cache_key = ("mvp", 1)
    pm.gvtrack_create("c", m, head="gc")
    pm.gvtrack_cache_clear()
    try:
        _split(monkeypatch, lambda: (pm.gsummary("c", _SCOPE, 32), pm.gextract("c", _SCOPE, 32)))
        assert _model_vt._CACHE.nbytes == 0
    finally:
        pm.gvtrack_cache_clear()
