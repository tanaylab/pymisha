"""The session cache of model outputs (cache_key, CONFIG["model_cache_size"], gvtrack_cache_clear)."""
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_vt, _shared

_SCOPE = pd.DataFrame({"chrom": ["chr1", "chr2", "chrX"], "start": [1000, 290013, 0],
                       "end": [60000, 300000, 5000]})


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("mvc") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    pm.gvtrack_cache_clear()
    size = _shared.CONFIG["model_cache_size"]
    yield
    _shared.CONFIG["model_cache_size"] = size
    pm.gvtrack_clear()
    pm.gvtrack_cache_clear()


class _RowsModel(GcModel):
    """GcModel that records the number of windows of each score call."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.rows = []

    def score(self, codes):
        self.rows.append(np.asarray(codes).shape[0])
        return super().score(codes)


def _model(key="gc", cls=GcModel):
    """A model whose geometry is already read, with its counts at 0."""
    m = cls(2048, 32, 32)
    if key is not None:
        m.cache_key = key
    _model_vt.model_geometry(m, "pred")
    m.calls = m.windows = 0
    if cls is _RowsModel:
        m.rows = []
    return m


def _values(df, col="pred"):
    return df[col].to_numpy(dtype=float)


def test_second_query_scores_nothing():
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    a = pm.gextract("pred", _SCOPE, iterator=32)
    calls = m.calls
    assert calls > 0
    b = pm.gextract("pred", _SCOPE, iterator=32)
    assert m.calls == calls
    pd.testing.assert_frame_equal(a, b)


def test_func_head_iterator_change_scores_nothing():
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    pm.gvtrack_create("pred_idx", m, head="idx")
    pm.gextract(["pred", "pred_idx"], _SCOPE, iterator=32)    # both heads stored
    pm.gvtrack_rm("pred_idx")
    calls = m.calls
    # frames of one window each, centred as the grid's windows (span 1024, stride 1024)
    frames = pd.DataFrame({"chrom": "chr1", "start": [2048, 10240, 30720], "end": [3072, 11264, 31744]})
    queries = [({"func": "max", "head": "gc"}, 32), ({"head": "idx"}, 32), ({"head": "gc"}, frames),
               ({"func": "sum", "head": "idx"}, frames)]
    got = []
    for kw, it in queries:
        pm.gvtrack_create("pred", m, **kw)
        got.append(pm.gextract("pred", _SCOPE, iterator=it))
    assert m.calls == calls
    _shared.CONFIG["model_cache_size"] = 0
    for (kw, it), g in zip(queries, got, strict=True):
        pm.gvtrack_create("pred", m, **kw)
        pd.testing.assert_frame_equal(g, pm.gextract("pred", _SCOPE, iterator=it))
    assert m.calls > calls


def test_shared_key_and_changed_key():
    m1, m2 = _model(cls=ProbedGcModel), _model(cls=ProbedGcModel)
    pm.gvtrack_create("pred", m1, head="gc")
    a = pm.gextract("pred", _SCOPE, iterator=32)
    pm.gvtrack_create("pred", m2, head="gc")
    b = pm.gextract("pred", _SCOPE, iterator=32)
    assert m2.calls == 0
    pd.testing.assert_frame_equal(a, b)
    m2.cache_key = "other"
    c = pm.gextract("pred", _SCOPE, iterator=32)
    assert m2.windows == m1.windows + 1     # and the one window that reads the geometry again
    pd.testing.assert_frame_equal(a, c)


def test_no_key_no_cache():
    m = _model(key=None, cls=_RowsModel)
    m.batch_size = 10
    pm.gvtrack_create("pred", m, head="gc")
    genome = pm.gintervals_all()
    chrom_size = genome["end"].to_numpy(dtype=np.int64)
    cidx = {str(c): i for i, c in enumerate(genome["chrom"])}
    w = _model_vt.plan_grid([cidx[c] for c in _SCOPE["chrom"]], _SCOPE["start"], _SCOPE["end"],
                            chrom_size, 2048, 1024, 1024, 32)
    n = len(w.chrom)
    want = [10] * (n // 10) + ([n % 10] if n % 10 else [])
    a = pm.gextract("pred", _SCOPE, iterator=32)
    assert m.rows == want
    b = pm.gextract("pred", _SCOPE, iterator=32)
    assert m.rows == want + want
    assert _model_vt._CACHE.nbytes == 0
    pd.testing.assert_frame_equal(a, b)


def test_misses_packed_into_batches():
    m = _model(cls=_RowsModel)
    m.batch_size = 4
    pm.gvtrack_create("pred", m, head="gc")
    # windows 0, 2, 4, ..., 18 of chr1 first, then windows 0..19: the misses of the second query
    # (the odd windows, one or two per batch of 4) are scored 4 at a time
    pm.gextract("pred", pd.DataFrame({"chrom": "chr1", "start": np.arange(0, 20480, 2048),
                                      "end": np.arange(0, 20480, 2048) + 1024}), iterator=32)
    m.rows = []
    got = pm.gextract("pred", pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [20480]}), iterator=32)
    assert m.rows == [4, 4, 2]
    _shared.CONFIG["model_cache_size"] = 0
    want = pm.gextract("pred", pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [20480]}), iterator=32)
    pd.testing.assert_frame_equal(got, want)


def test_eviction_and_size_zero():
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")

    def query(start, end):
        return pm.gextract("pred", pd.DataFrame({"chrom": ["chr1"], "start": [start], "end": [end]}),
                           iterator=32)

    query(0, 1024)
    per_window = _model_vt._CACHE.nbytes
    assert per_window > 0
    pm.gvtrack_cache_clear()
    assert _model_vt._CACHE.nbytes == 0
    size = 3 * per_window
    _shared.CONFIG["model_cache_size"] = size
    query(0, 10240)         # windows 0..9
    assert m.windows == 1 + 10
    assert _model_vt._CACHE.nbytes <= size
    query(7168, 10240)      # windows 7..9, the last used: kept
    assert m.windows == 11
    query(0, 3072)          # windows 0..2: evicted
    assert m.windows == 14
    assert _model_vt._CACHE.nbytes <= size
    query(0, 3072)
    assert m.windows == 14
    _shared.CONFIG["model_cache_size"] = 0
    query(0, 3072)
    assert m.windows == 17
    assert _model_vt._CACHE.nbytes == 0
    query(0, 3072)
    assert m.windows == 20
    assert _model_vt._CACHE.nbytes == 0


def test_pieces_bypass(monkeypatch):
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    want = pm.gextract("pred", iterator=32)
    nbytes = _model_vt._CACHE.nbytes
    assert nbytes > 0
    calls = m.calls
    monkeypatch.setattr(_model_vt, "MAX_BINS", 3000)
    try:
        pm.gtrack_create("pred_track", "", "pred", iterator=32)
        assert m.calls > calls      # the pieces scored, not read the cache
        assert _model_vt._CACHE.nbytes == nbytes
        monkeypatch.undo()
        got = pm.gextract("pred_track", iterator=32)
        np.testing.assert_allclose(_values(got, "pred_track"), _values(want).astype(np.float32),
                                   equal_nan=True)
    finally:
        if pm.gtrack_exists("pred_track"):
            pm.gtrack_rm("pred_track", force=True)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_tensor_output(dtype):
    torch = pytest.importorskip("torch")

    class TorchModel(GcModel):
        def score(self, codes):
            return torch.as_tensor(super().score(codes), dtype=getattr(torch, dtype))

    m = _model(cls=TorchModel)
    pm.gvtrack_create("pred", m, head="gc")
    want = pm.gextract("pred", _SCOPE, iterator=32, device="cpu")
    calls = m.calls
    got = pm.gextract("pred", _SCOPE, iterator=32, device="cpu")
    assert m.calls == calls
    pd.testing.assert_frame_equal(got, want)
    pd.testing.assert_frame_equal(pm.gextract("pred", _SCOPE, iterator=32), want)
    assert m.calls == calls
    # a cached run returns a host array, scored or not
    genome = pm.gintervals_all()
    w = _model_vt.plan_grid([0], [0], [4096], genome["end"].to_numpy(), 2048, 1024, 1024, 32)
    for _ in range(2):
        out = _model_vt.run_model(m, w, [str(c) for c in genome["chrom"]], bins=32, keep=[0])
        assert isinstance(out, np.ndarray) and out.dtype == np.float32 and out.shape == (4, 32, 1)
    assert m.calls == calls


def test_stores_only_heads_read():
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    one = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [1024]})
    pm.gextract("pred", one, iterator=32)
    entry = 32 * 8 + _model_vt._ENTRY_OVERHEAD     # one window, one head of 32 float64 bins
    assert _model_vt._CACHE.nbytes == entry
    pm.gvtrack_create("pred", m, head="idx")
    pm.gextract("pred", one, iterator=32)
    assert m.windows == 2                          # the head not stored is scored
    assert _model_vt._CACHE.nbytes == 2 * entry


def test_other_bin_count_misses():
    genome = pm.gintervals_all()
    names = [str(c) for c in genome["chrom"]]
    w = _model_vt.plan_grid([0], [0], [4096], genome["end"].to_numpy(), 2048, 1024, 1024, 32)
    long_, short = GcModel(2048, 32, 32), GcModel(2048, 16, 32)   # one key, other crops
    long_.cache_key = short.cache_key = "gc"
    a = _model_vt.run_model(long_, w, names, bins=32, keep=[1])
    b = _model_vt.run_model(short, w, names, bins=16, keep=[1])
    assert short.windows == len(w.chrom)
    assert a.shape == (len(w.chrom), 32, 1) and b.shape == (len(w.chrom), 16, 1)
    np.testing.assert_array_equal(b[:, :, 0], np.tile(np.arange(16.0), (len(w.chrom), 1)))


@pytest.mark.parametrize("size", [1e9, 0.0, np.int64(1 << 20), 1 << 20])
def test_size_whole_numbers(size):
    _shared.CONFIG["model_cache_size"] = size
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    pm.gextract("pred", _SCOPE, iterator=32)
    assert (_model_vt._CACHE.nbytes > 0) == (size > 0)


@pytest.mark.parametrize("size", [-1, 1.5, float("nan"), float("inf"), True, "1G", None])
def test_size_refused(size):
    _shared.CONFIG["model_cache_size"] = size
    pm.gvtrack_create("pred", _model(), head="gc")
    with pytest.raises(ValueError, match="model_cache_size"):
        pm.gextract("pred", _SCOPE, iterator=32)


def test_unhashable_key():
    m = _model(key=["gc"])
    pm.gvtrack_create("pred", m, head="gc")
    with pytest.raises(ValueError, match="pred.*cache_key must be hashable"):
        pm.gextract("pred", _SCOPE, iterator=32)


def test_entry_overhead_counted():
    """A model with one output bin: the size limit bounds the number of entries, not only their
    8 bytes of data each."""
    m = _model(cls=lambda *a: GcModel(2048, 1, 32))
    _shared.CONFIG["model_cache_size"] = 20 * (8 + _model_vt._ENTRY_OVERHEAD)
    pm.gvtrack_create("pred", m, head="gc")
    pm.gextract("pred", pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [3200]}), iterator=32)
    assert m.windows == 100
    assert len(_model_vt._CACHE._table) == 20


def test_lowered_size_applies_to_a_query_of_hits():
    m = _model()
    pm.gvtrack_create("pred", m, head="gc")
    one = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [10240]})
    pm.gextract("pred", one, iterator=32)
    held = _model_vt._CACHE.nbytes
    windows = m.windows
    _shared.CONFIG["model_cache_size"] = held // 2
    pm.gextract("pred", one, iterator=32)
    assert 0 < _model_vt._CACHE.nbytes <= held // 2
    assert m.windows > windows      # the windows dropped were scored again
    # also by a query of a model without a cache_key
    _shared.CONFIG["model_cache_size"] = held // 5
    pm.gvtrack_create("plain", _model(key=None), head="gc")
    pm.gextract("plain", one, iterator=32)
    assert _model_vt._CACHE.nbytes <= held // 5


def test_new_cache_key_reads_the_geometry_again():
    class Crop(ProbedGcModel):
        def score(self, codes):
            return np.zeros((len(codes), self.n_bins, 2))

    m = Crop(2048, 2, 32)
    m.cache_key = "checkpoint 1"
    assert _model_vt.model_geometry(m, "pred")[2] == 2
    m.n_bins, m.cache_key = 3, "checkpoint 2"
    assert _model_vt.model_geometry(m, "pred")[2] == 3
    calls = []
    m.score = lambda codes: calls.append(1) or np.zeros((len(codes), 3, 2))
    assert _model_vt.model_geometry(m, "pred")[2] == 3 and not calls


def test_waiting_misses_hold_no_batches(monkeypatch):
    """One missing window followed by windows the cache holds: the missing one is scored after
    at most _MAX_PENDING batches, and no batch of codes read meanwhile is held."""
    import weakref

    m = _model()
    genome = pm.gintervals_all()
    names = [str(c) for c in genome["chrom"]]
    w = _model_vt.plan_grid([0], [0], [100 * 1024], genome["end"].to_numpy(), 2048, 1024, 1024, 32)
    assert len(w.chrom) == 100
    rest = _model_vt.Windows(*(np.asarray(a)[1:] for a in w))
    _model_vt.run_model(m, rest, names, bins=32, keep=[0])
    m.windows = 0
    read = _model_vt._batch_codes
    refs, alive = [], []

    def batch_codes(*a):
        alive.append(sum(r() is not None for r in refs))
        codes = read(*a)
        refs.append(weakref.ref(codes))
        return codes

    monkeypatch.setattr(_model_vt, "_batch_codes", batch_codes)
    batches = _model_vt._cached_batches(m, w, names, None, 2, ["gc", "idx"], None, ["gc"], 32, "pred",
                                        ("gc", 2048, 32, ""))    # the key of run_model, with no seq
    lo, out = next(batches)
    assert lo == 0 and out.shape == (2, 32, 1)
    assert len(refs) <= _model_vt._MAX_PENDING and m.windows == 1
    assert sum(len(o) for _, o in batches) == 98
    assert max(alive) == 0 and m.windows == 1
