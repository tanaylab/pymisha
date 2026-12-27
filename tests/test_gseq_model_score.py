"""gseq_model_score: a model's output on windows the caller places, with edits."""
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_vt

_SEQ_LEN, _BINS, _BIN = 2048, 32, 32


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("gms") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


def _model(cache_key=None, **kw):
    m = ProbedGcModel(_SEQ_LEN, _BINS, _BIN, **kw)
    if cache_key is not None:
        m.cache_key = cache_key
    _model_vt.model_geometry(m, "probe")    # the one-window probe, not counted below
    m.calls = m.windows = 0
    return m


def _windows() -> pd.DataFrame:
    """Windows that are not centred on anything in particular, two of them overlapping."""
    start = np.array([1000, 1700, 30000, 290000, 17], dtype=np.int64)
    return pd.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr2", "chrX"], "start": start,
                         "end": start + _SEQ_LEN})


def _ref_codes(windows: pd.DataFrame) -> np.ndarray:
    g = pm.gintervals_all()
    names = [str(c) for c in g["chrom"]]
    c = np.array([names.index(x) for x in windows["chrom"]], dtype=np.int64)
    s = windows["start"].to_numpy(dtype=np.int64)
    return _model_vt.window_codes(_model_vt.Windows(c, s, s, s), names, _SEQ_LEN)


def _score(codes: np.ndarray, heads=("gc", "idx")) -> np.ndarray:
    return GcModel(_SEQ_LEN, _BINS, _BIN, heads=heads).score(np.asarray(codes, dtype=np.int8))


def _row_edits() -> pd.DataFrame:
    """Per window (row), edits inside it: an implant, an insertion and a deletion; none for
    rows 2 and 4."""
    return pd.concat([pm.gseq_edit_implant([0, 1, 3], [1900, 2500, 291000], ["G" * 40, "C" * 30, "GC" * 8]),
                      pm.gseq_edit_insert([0, 3], [2200, 290700], ["GC" * 25, "G" * 33]),
                      pm.gseq_edit_delete(1, 3000, 3070)], ignore_index=True)


def _chrom_edits() -> pd.DataFrame:
    sites = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [1900, 30700, 291000],
                          "end": [1940, 30720, 291016]})
    at = pd.DataFrame({"chrom": ["chr1"], "start": [2200], "end": [2200]})
    gone = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [3000, 100000], "end": [3070, 100050]})
    return pd.concat([pm.gseq_edit_implant(sites, ["G" * 40, "AT" * 10, "C" * 16]),
                      pm.gseq_edit_insert(at, ["GC" * 25]), pm.gseq_edit_delete(gone)], ignore_index=True)


def _per_window(windows: pd.DataFrame, edits: pd.DataFrame) -> pd.DataFrame:
    """A chrom table as the row table that gives each window the edits of its chromosome."""
    return pd.concat([edits[edits["chrom"] == c].drop(columns="chrom").assign(row=i)
                      for i, c in enumerate(windows["chrom"])], ignore_index=True)


def _edited(windows: pd.DataFrame, row_edits: pd.DataFrame, anchor: str) -> np.ndarray:
    out: np.ndarray = pm.gseq_extract_edited(windows, row_edits, anchor=anchor, pad=True,
                                             device="cpu").numpy().astype(np.int8)
    return out


def test_equals_score_on_window_codes():
    w = _windows()
    m = _model()
    got = pm.gseq_model_score(m, w)
    assert isinstance(got, np.ndarray) and got.shape == (len(w), _BINS, 2)
    assert np.issubdtype(got.dtype, np.floating)
    want = _score(_ref_codes(w))
    assert want[:, :, 0].std() > 0
    np.testing.assert_array_equal(got, want)
    assert m.windows == len(w)


def test_no_windows():
    got = pm.gseq_model_score(_model(), _windows().iloc[:0])
    assert got.shape == (0, _BINS, 2)


def test_batches():
    w = pd.concat([_windows()] * 3, ignore_index=True)
    m = _model()
    m.batch_size = 4
    np.testing.assert_array_equal(pm.gseq_model_score(m, w), _score(_ref_codes(w)))
    assert m.calls == 4


@pytest.mark.parametrize("anchor", ["left", "center", "right"])
def test_row_edits(anchor):
    pytest.importorskip("torch")
    w, ed = _windows(), _row_edits()
    want = _score(_edited(w, ed, anchor))
    got = pm.gseq_model_score(_model(), w, ed, anchor=anchor)
    np.testing.assert_array_equal(got, want)
    ref = _score(_ref_codes(w))
    np.testing.assert_array_equal(got[[2, 4]], ref[[2, 4]])
    assert (got[[0, 1, 3]] != ref[[0, 1, 3]]).any(axis=(1, 2)).all()


@pytest.mark.parametrize("anchor", ["left", "center"])
def test_chrom_edits(anchor):
    pytest.importorskip("torch")
    w, ed = _windows(), _chrom_edits()
    want = _score(_edited(w, _per_window(w, ed), anchor))
    got = pm.gseq_model_score(_model(), w, ed, anchor=anchor)
    np.testing.assert_array_equal(got, want)
    ref = _score(_ref_codes(w))
    np.testing.assert_array_equal(got[4], ref[4])       # chrX has no edit
    assert (got[:4] != ref[:4]).any(axis=(1, 2)).all()


def test_default_anchor_is_center():
    w, ed = _windows(), _row_edits()
    np.testing.assert_array_equal(pm.gseq_model_score(_model(), w, ed),
                                  pm.gseq_model_score(_model(), w, ed, anchor="center"))
    assert (pm.gseq_model_score(_model(), w, ed) != pm.gseq_model_score(_model(), w, ed, anchor="left")).any()


def test_anchor_none_keeps_length():
    pytest.importorskip("torch")
    w = _windows()
    ed = pm.gseq_edit_insert([0, 3], [2200, 290700], ["GC" * 25, "G" * 33])
    over = pm.gseq_edit_implant([0, 3], [2200, 290700], ["GC" * 25, "G" * 33])
    np.testing.assert_array_equal(pm.gseq_model_score(_model(), w, ed, anchor=None),
                                  _score(_edited(w, over, "left")))
    with pytest.raises(ValueError, match="gseq_model_score: anchor"):
        pm.gseq_model_score(_model(), w, ed, anchor="middle")


def test_shuffle_edits():
    pytest.importorskip("torch")
    w = _windows()
    ed = pm.gseq_edit_shuffle([0, 2], [1900, 30500], [2100, 30800], k=2, seed=60427)
    got = pm.gseq_model_score(_model(), w, ed)
    np.testing.assert_array_equal(got, _score(_edited(w, ed, "center")))


def test_heads():
    w = _windows()
    full = _score(_ref_codes(w))
    np.testing.assert_array_equal(pm.gseq_model_score(_model(), w, heads=["idx"]), full[:, :, [1]])
    np.testing.assert_array_equal(pm.gseq_model_score(_model(), w, heads=["idx", "gc"]), full[:, :, [1, 0]])
    np.testing.assert_array_equal(pm.gseq_model_score(_model(), w, heads=("gc", "idx")), full)
    with pytest.raises(ValueError, match="gseq_model_score: .*nope"):
        pm.gseq_model_score(_model(), w, heads=["gc", "nope"])
    with pytest.raises(ValueError, match="gseq_model_score: heads"):
        pm.gseq_model_score(_model(), w, heads=["gc", "gc"])
    with pytest.raises(ValueError, match="gseq_model_score: heads"):
        pm.gseq_model_score(_model(), w, heads="gc")
    with pytest.raises(ValueError, match="gseq_model_score: heads"):
        pm.gseq_model_score(_model(), w, heads=[])


def test_heads_keyword_of_score():
    class Asked(GcModel):
        def score(self, codes, heads=None):
            self.asked = list(heads)
            out = super().score(codes)
            return out[:, :, [self.track_names.index(h) for h in heads]]

    w = _windows()
    m = Asked(_SEQ_LEN, _BINS, _BIN)
    got = pm.gseq_model_score(m, w, heads=["idx"])
    assert m.asked == ["idx"]
    np.testing.assert_array_equal(got, _score(_ref_codes(w))[:, :, [1]])


def test_width_refused():
    w = _windows()
    w.loc[3, "end"] += 1
    with pytest.raises(ValueError, match=rf"gseq_model_score: .*row 3 .*{_SEQ_LEN + 1}.*{_SEQ_LEN}"):
        pm.gseq_model_score(_model(), w)


def test_strand_refused():
    w = _windows().assign(strand=[1, 1, -1, 1, 1])
    with pytest.raises(ValueError, match="gseq_model_score: .*strand.*row 2"):
        pm.gseq_model_score(_model(), w)
    plus = _windows().assign(strand=1)
    np.testing.assert_array_equal(pm.gseq_model_score(_model(), plus), _score(_ref_codes(plus)))


def test_bad_input():
    with pytest.raises(ValueError, match="gseq_model_score: windows"):
        pm.gseq_model_score(_model(), "chr1")
    with pytest.raises(ValueError, match="gseq_model_score: windows"):
        pm.gseq_model_score(_model(), _windows().drop(columns="end"))
    with pytest.raises(ValueError, match="gseq_model_score: .*chrQ"):
        pm.gseq_model_score(_model(), _windows().assign(chrom="chrQ"))
    with pytest.raises(ValueError, match="gseq_model_score: the model has no"):
        pm.gseq_model_score(object(), _windows())
    with pytest.raises(ValueError, match="gseq_model_score: .*row 9"):
        pm.gseq_model_score(_model(), _windows(), pm.gseq_edit_implant(9, 100, "A"))
    with pytest.raises(ValueError, match="gseq_model_score: edits of row 0 overlap"):
        pm.gseq_model_score(_model(), _windows(), pm.gseq_edit_implant([0, 0], [1900, 1910], "A" * 20))


def test_chrom_alias():
    w = _windows()
    alias = w.assign(chrom=w["chrom"].str.replace("chr", ""))
    np.testing.assert_array_equal(pm.gseq_model_score(_model(), alias), _score(_ref_codes(w)))


def test_cache():
    w, ed = _windows(), _row_edits()
    m = _model(cache_key="test_gseq_model_score")
    pm.gvtrack_cache_clear()
    try:
        first = pm.gseq_model_score(m, w)
        assert m.windows == len(w)
        again = pm.gseq_model_score(m, w)
        assert m.windows == len(w)
        np.testing.assert_array_equal(first, again)
        # with edits, only the windows touching one are scored
        edited = pm.gseq_model_score(m, w, ed)
        assert m.windows == len(w) + 3
        np.testing.assert_array_equal(pm.gseq_model_score(m, w, ed, heads=["idx", "gc"]), edited[:, :, ::-1])
        assert m.windows == len(w) + 3
    finally:
        pm.gvtrack_cache_clear()


def test_past_chromosome_ends():
    g = pm.gintervals_all().set_index("chrom")["end"]
    size = int(g["chr2"])
    start = np.array([size - 1000, -500], dtype=np.int64)
    w = pd.DataFrame({"chrom": ["chr2", "chr1"], "start": start, "end": start + _SEQ_LEN})
    seen = []

    class Keeps(GcModel):
        def score(self, codes):
            seen.append(np.array(codes))
            return super().score(codes)

    m = Keeps(_SEQ_LEN, _BINS, _BIN)
    _model_vt.model_geometry(m, "probe")
    seen.clear()
    got = pm.gseq_model_score(m, w)
    codes = seen[0]
    assert (codes[0, 1000:] == 4).all() and (codes[0, :1000] < 4).any()
    assert (codes[1, :500] == 4).all() and (codes[1, 500:] < 4).any()
    np.testing.assert_array_equal(codes, _ref_codes(w))
    np.testing.assert_array_equal(got, _score(codes))
    # an edit next to the end
    ed = pm.gseq_edit_implant(0, size - 40, "G" * 40)
    seen.clear()
    pm.gseq_model_score(m, w, ed, anchor="left")
    assert (seen[0][0, 960:1000] == 2).all() and (seen[0][0, 1000:] == 4).all()


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_model_can_reuse_output_buffer(backend):
    class Reusing:
        seq_len = bin_size = 4
        batch_size = 1
        track_names = ["first"]
        buf = np.empty((1, 1, 1)) if backend == "numpy" else pytest.importorskip("torch").empty(1, 1, 1)

        def score(self, codes):
            self.buf[0, 0, 0] = int(codes[0, 0])
            return self.buf

    iv = pm.gintervals("chr1", [100, 110], [104, 114])
    edits = pm.gseq_edit_implant([0, 1], [100, 110], ["A", "C"])
    model = Reusing()
    assert pm.gseq_model_score(model, iv, edits).ravel().tolist() == [0, 1]
    first = pm.gseq_model_score(model, iv.iloc[:1], edits.iloc[:1])
    model.buf[:] = 3
    assert first.item() == 0


def test_the_default_anchor_is_not_an_error_with_sequences():
    """A caller forwarding the documented default must not be refused."""
    model = GcModel(16, 4, 2)
    out = pm.gseq_model_score(model, sequences=["ACGT" * 4])
    np.testing.assert_array_equal(pm.gseq_model_score(model, sequences=["ACGT" * 4],
                                                      anchor="center"), out)
    with pytest.raises(ValueError, match="anchor cannot be used with sequences"):
        pm.gseq_model_score(model, sequences=["ACGT" * 4], anchor="start")
    with pytest.raises(ValueError, match="^(?!.*anchor).*edits cannot be used with sequences"):
        pm.gseq_model_score(model, sequences=["ACGT" * 4], edits=pd.DataFrame())


def test_heads_are_checked_before_the_sequences():
    """The windows path reports a bad head first; the sequences path must agree."""
    model = GcModel(16, 4, 2)
    with pytest.raises(ValueError, match="not a head of the model"):
        pm.gseq_model_score(model, sequences=["ACGT"], heads=["zz"])
