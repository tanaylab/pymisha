"""Model virtual tracks with edits= (a chrom table): the windows that touch an edit are scored on
the edited sequence, the others take the reference run."""
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_vt

_SEQ_LEN, _BINS, _BIN = 2048, 32, 32
_SPAN = _BINS * _BIN
_SCOPE = pd.DataFrame({"chrom": ["chr1", "chr2", "chrX"], "start": [1000, 290013, 0],
                       "end": [60000, 300000, 5000]})
# frames that do not overlap: shorter than a bin, longer than the stride, at a chromosome start
_FRAMES = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr1", "chr2", "chrX"],
                        "start": [1000, 4900, 9000, 40000, 295000, 0],
                        "end": [1100, 8100, 9010, 40500, 296000, 700]})
# overlapping frames, some over the edits
_OVERLAPPING = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr1", "chr2"],
                             "start": [4000, 4500, 8990, 40000, 294000],
                             "end": [6000, 5600, 9100, 40500, 297000]})


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("mve") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _model(cache_key=None, **kw):
    m = ProbedGcModel(_SEQ_LEN, _BINS, _BIN, **kw)
    if cache_key is not None:
        m.cache_key = cache_key
    _model_vt.model_geometry(m, "probe")    # the one-window probe, not counted below
    m.calls = m.windows = 0
    return m


def _edits() -> pd.DataFrame:
    """Implants, insertions and a deletion on chr1 and chr2; nothing on chrX."""
    sites = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [5000, 30010, 295500],
                          "end": [5040, 30030, 295516]})
    at = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [9000, 299000], "end": [9000, 299000]})
    gone = pd.DataFrame({"chrom": ["chr1"], "start": [20000], "end": [20070]})
    return pd.concat([pm.gseq_edit_implant(sites, ["G" * 40, "AT" * 10, "C" * 16]),
                      pm.gseq_edit_insert(at, ["GC" * 25, "G" * 33]),
                      pm.gseq_edit_delete(gone)], ignore_index=True)


def _genome():
    g = pm.gintervals_all()
    return [str(c) for c in g["chrom"]], g["end"].to_numpy(dtype=np.int64)


def _cut(frames: pd.DataFrame):
    names, sizes = _genome()
    c = np.array([names.index(x) for x in frames["chrom"]], dtype=np.int64)
    return c, frames["start"].to_numpy(dtype=np.int64), frames["end"].to_numpy(dtype=np.int64), sizes


def _grid_plan(scope: pd.DataFrame, stride: int = _SPAN):
    c, s, e, sizes = _cut(scope)
    w = _model_vt.plan_grid(c, s, e, sizes, _SEQ_LEN, _SPAN, stride, _BIN)
    return w, _model_vt.bins_of(w, _SPAN, _BIN, sizes)


def _frame_plan(frames: pd.DataFrame, stride: int = _SPAN):
    c, s, e, sizes = _cut(frames)
    w, _, b = _model_vt._frame_bins(c, s, e, sizes, (_SEQ_LEN, _BIN, _BINS, _SPAN), stride)
    return w, b


def _touched(w, edits: pd.DataFrame) -> np.ndarray:
    """Per window, whether an edit of its chromosome meets [seq_start, seq_start + seq_len]."""
    names, _ = _genome()
    out = np.zeros(len(w.chrom), dtype=bool)
    for i, (c, a) in enumerate(zip(w.chrom.tolist(), w.seq_start.tolist(), strict=True)):
        ed = edits[edits["chrom"] == names[c]]
        out[i] = bool(((ed["start"] <= a + _SEQ_LEN) & (ed["end"] >= a)).any())
    return out


def _edited_gc(w, edits: pd.DataFrame, anchor: str = "center") -> np.ndarray:
    """GcModel's gc head, (windows, bins), on gseq_extract_edited of each window with all the
    edits of its chromosome."""
    names, _ = _genome()
    windows = pd.DataFrame({"chrom": np.array(names, dtype=object)[w.chrom], "start": w.seq_start,
                            "end": w.seq_start + _SEQ_LEN})
    per_window = [edits[edits["chrom"] == c].drop(columns="chrom").assign(row=i)
                  for i, c in enumerate(windows["chrom"])]
    codes = pm.gseq_extract_edited(windows, pd.concat(per_window, ignore_index=True), anchor=anchor, pad=True,
                                   device="cpu").numpy().astype(np.int8)
    return GcModel(_SEQ_LEN, _BINS, _BIN).score(codes)[:, :, 0]


def _bin_values(got: pd.DataFrame, col: str, b) -> np.ndarray:
    """The value of each planned bin in a bin-size extract whose iterator is the model's bin."""
    names, _ = _genome()
    key = pd.MultiIndex.from_arrays([got["chrom"].astype(str), got["start"] // _BIN * _BIN])
    assert not key.duplicated().any()
    at = key.get_indexer(pd.MultiIndex.from_arrays([np.array(names, dtype=object)[b[0]], b[1]]))
    return np.where(at >= 0, got[col].to_numpy(dtype=float)[np.maximum(at, 0)], np.nan), at >= 0


def _frame_avg(b, values: np.ndarray, n: int) -> np.ndarray:
    """The average of each frame's bins, as float32."""
    out = np.full(n, np.nan)
    for g in range(n):
        v = values[b[5] == g].astype(np.float32)
        if len(v):
            out[g] = np.float32(v.astype(np.float64).sum() / len(v))
    return out


@pytest.mark.parametrize("anchor", ["center", "left", "right"])
def test_pred_ko_equals_score_on_edited_windows(anchor):
    pytest.importorskip("torch")
    ed = _edits()
    pm.gvtrack_create("pred_ko", _model(), head="gc", edits=ed, anchor=anchor)

    w, b = _grid_plan(_SCOPE)
    want = _edited_gc(w, ed, anchor)[b[3], b[4]]
    got = pm.gextract("pred_ko", _SCOPE, iterator=_BIN)
    assert got is not None
    have, found = _bin_values(got, "pred_ko", b)
    assert found.sum() == len(got) > 0
    np.testing.assert_array_equal(have[found], want[found])

    w, b = _frame_plan(_FRAMES)
    want = _frame_avg(b, _edited_gc(w, ed, anchor)[b[3], b[4]], len(_FRAMES))
    got = pm.gextract("pred_ko", _FRAMES, iterator=_FRAMES)
    assert got is not None
    np.testing.assert_allclose(got["pred_ko"].to_numpy(dtype=float)[np.argsort(got["intervalID"].to_numpy())],
                               want, rtol=1e-6)


def test_anchor_none_overwrites():
    pytest.importorskip("torch")
    ed = _edits()
    pm.gvtrack_create("pred_ko", _model(), head="gc", edits=ed, anchor=None)
    literal = pm.gvtrack_info("pred_ko")["edits"]
    assert ((literal["end"] - literal["start"]) == literal["seq"].str.len()).all()
    w, b = _grid_plan(_SCOPE)
    want = _edited_gc(w, literal.assign(op="seq"))[b[3], b[4]]
    got = pm.gextract("pred_ko", _SCOPE, iterator=_BIN)
    have, found = _bin_values(got, "pred_ko", b)
    np.testing.assert_array_equal(have[found], want[found])


@pytest.mark.parametrize("it", ["grid", "frames"])
def test_only_touched_windows_scored(it):
    ed = _edits()
    scope = _SCOPE if it == "grid" else _FRAMES
    iterator = _BIN if it == "grid" else _FRAMES
    w, _ = _grid_plan(_SCOPE) if it == "grid" else _frame_plan(_FRAMES)
    n, touched = len(w.chrom), int(_touched(w, ed).sum())
    assert 0 < touched < n

    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    pm.gvtrack_create("pred_ko", m, head="gc", edits=ed)
    pm.gextract(["pred", "pred_ko"], scope, iterator=iterator)
    assert m.windows == n + touched

    # alone: the reference only for the windows that touch no edit
    m.windows = 0
    pm.gextract("pred_ko", scope, iterator=iterator)
    assert m.windows == n


def test_equal_tables_share_one_run():
    ed = _edits()
    w, _ = _grid_plan(_SCOPE)
    n, touched = len(w.chrom), int(_touched(w, ed).sum())
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    pm.gvtrack_create("idx", m, head="idx")
    pm.gvtrack_create("gc_ko", m, head="gc", edits=ed)
    pm.gvtrack_create("idx_ko", m, head="idx", edits=ed.copy())
    other = ed.iloc[:1]
    pm.gvtrack_create("other_ko", m, head="gc", edits=other)
    got = pm.gextract(["pred", "idx", "gc_ko", "idx_ko", "other_ko"], _SCOPE, iterator=_BIN)
    assert m.windows == n + touched + int(_touched(w, other).sum())
    assert (got["idx_ko"] == got["idx"]).all()
    assert (got["gc_ko"] != got["pred"]).any() and (got["gc_ko"] != got["other_ko"]).any()


def test_untouched_equal_reference():
    ed = _edits()
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    pm.gvtrack_create("pred_ko", m, head="gc", edits=ed)
    w, b = _grid_plan(_SCOPE)
    got = pm.gextract(["pred", "pred_ko"], _SCOPE, iterator=_BIN)
    ref, found = _bin_values(got, "pred", b)
    ko, _ = _bin_values(got, "pred_ko", b)
    untouched = ~_touched(w, ed)[b[3]]
    np.testing.assert_array_equal(ko[found & untouched], ref[found & untouched])
    assert (ko[found & ~untouched] != ref[found & ~untouched]).any()
    x = got[got["chrom"] == "chrX"]
    assert len(x) and (x["pred"] == x["pred_ko"]).all()


@pytest.mark.parametrize("it", ["grid", "frames", "overlapping"])
def test_device_cpu_equals_host(it):
    pytest.importorskip("torch")
    ed = _edits()
    m = _model()
    pm.gvtrack_create("pred", m, head="gc", sshift=-40, eshift=30)
    pm.gvtrack_create("pred_ko", m, head="gc", edits=ed, sshift=-40, eshift=30)
    pm.gvtrack_create("ko_max", m, func="max", head="gc", edits=ed, stride=256)
    scope = {"grid": _SCOPE, "frames": _FRAMES, "overlapping": _OVERLAPPING}[it]
    iterator = 50 if it == "grid" else scope
    exprs = ["pred", "pred_ko", "ko_max", "pred_ko - pred"]
    host = pm.gextract(exprs, scope, iterator=iterator)
    m.windows = 0
    dev = pm.gextract(exprs, scope, iterator=iterator, device="cpu")
    scored = m.windows
    pd.testing.assert_frame_equal(host[["chrom", "start", "end", "intervalID"]],
                                  dev[["chrom", "start", "end", "intervalID"]])
    for col in exprs:
        np.testing.assert_allclose(dev[col].to_numpy(float), host[col].to_numpy(float), rtol=1e-6,
                                   equal_nan=True, err_msg=col)
    assert (host["pred_ko - pred"] != 0).any()
    # the device path scores no more than the host: the reference once, then the touched windows
    m.windows = 0
    pm.gextract(exprs, scope, iterator=iterator)
    assert scored == m.windows


def test_overlapping_frames_path():
    ed = _edits()
    m = _model()
    for func in ("avg", "max"):
        pm.gvtrack_create(f"pred_{func}", m, func=func, head="gc")
        pm.gvtrack_create(f"ko_{func}", m, func=func, head="gc", edits=ed)
    exprs = ["pred_avg", "ko_avg", "pred_max", "ko_max"]
    w, _ = _frame_plan(_OVERLAPPING)
    m.windows = 0
    got = pm.gextract(exprs, _OVERLAPPING, iterator=_OVERLAPPING)
    assert m.windows == len(w.chrom) + int(_touched(w, ed).sum())
    got = got.sort_values("intervalID")
    for i in range(len(_OVERLAPPING)):
        one = _OVERLAPPING.iloc[[i]].reset_index(drop=True)
        alone = pm.gextract(exprs, one, iterator=one)
        for col in exprs:
            assert got[col].iloc[i] == alone[col].iloc[0], (i, col)
    assert (got["ko_avg"] != got["pred_avg"]).any()


def test_edited_windows_are_cached():
    ed = _edits()
    m = _model(cache_key="test_model_vt_edits")
    pm.gvtrack_cache_clear()
    try:
        pm.gvtrack_create("pred", m, head="gc")
        pm.gvtrack_create("pred_ko", m, head="gc", edits=ed)
        w, _ = _grid_plan(_SCOPE)
        first = pm.gextract(["pred", "pred_ko"], _SCOPE, iterator=_BIN)
        assert m.windows == len(w.chrom) + int(_touched(w, ed).sum())
        m.windows = 0
        again = pm.gextract(["pred", "pred_ko"], _SCOPE, iterator=_BIN)
        assert m.windows == 0
        pd.testing.assert_frame_equal(first, again)
        # one more edited genome over the same loci: only the windows touching its edits
        more = pm.gseq_edit_implant(pm.gintervals("chr1", 45000, 45040), ["G" * 40])
        pm.gvtrack_create("more_ko", m, head="gc", edits=more)
        pm.gextract(["pred", "more_ko"], _SCOPE, iterator=_BIN)
        assert m.windows == int(_touched(w, more).sum())
    finally:
        pm.gvtrack_cache_clear()


def test_track_and_screen_over_edits():
    ed = _edits()
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    pm.gvtrack_create("pred_ko", m, head="gc", edits=ed)
    want = pm.gextract("pred_ko", _SCOPE, iterator=_BIN)
    pm.gtrack_create("ko_track", "a model on edited sequence", "pred_ko", iterator=_BIN)
    try:
        got = pm.gextract("ko_track", _SCOPE, iterator=_BIN)
        np.testing.assert_array_equal(got["ko_track"].to_numpy(), want["pred_ko"].to_numpy())
    finally:
        pm.gtrack_rm("ko_track", force=True)
    changed = pm.gscreen("pred_ko != pred", _SCOPE, iterator=_BIN)
    both = pm.gextract(["pred", "pred_ko"], _SCOPE, iterator=_BIN)
    assert 0 < len(changed) < (both["pred"] != both["pred_ko"]).sum() + 1
    assert pm.gsummary("pred_ko - pred", _SCOPE, iterator=_BIN)["Sum"] == pytest.approx(
        (both["pred_ko"] - both["pred"]).sum())


def test_edited_codes():
    pytest.importorskip("torch")
    ed = _edits()
    names, _ = _genome()
    pm.gvtrack_create("pred_ko", _model(), head="gc", edits=ed, anchor="right")
    literal = pm.gvtrack_info("pred_ko")["edits"]
    w, _ = _grid_plan(_SCOPE)
    codes, touched = _model_vt.edited_codes(w, names, _SEQ_LEN, literal, None, "right")
    assert codes.dtype == np.int8 and codes.shape == (len(w.chrom), _SEQ_LEN)
    np.testing.assert_array_equal(touched, _touched(w, ed))
    ref = _model_vt.window_codes(w, names, _SEQ_LEN)
    np.testing.assert_array_equal(codes[~touched], ref[~touched])
    assert (codes[touched] != ref[touched]).any(axis=1).all()
    want = GcModel(_SEQ_LEN, _BINS, _BIN).score(codes)[:, :, 0]
    np.testing.assert_array_equal(want, _edited_gc(w, ed, "right"))
