"""offset= of a model virtual track: where the first window of the grid starts on each chromosome."""
import importlib.util
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel
from test_model_vt_plan import _tgseq2f_bins

import pymisha as pm
from pymisha import _model_vt

_SIZES = {"chr1": 500000, "chr2": 300000, "chrX": 200000}
# chromosome starts (the bins before the first window), the end of chr2 (a cut last span)
_SCOPE = pd.DataFrame({"chrom": ["chr1", "chr2", "chr2", "chrX"], "start": [0, 0, 290013, 0],
                       "end": [60000, 3000, 300000, 5000]})
_FUNCS = ["avg", "sum", "weighted.sum", "min", "max", "first", "last", "size", "exists", "stddev",
          "sample", "nearest", "lse", "max.pos.abs", "first.pos.relative"]


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("mvo") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()
    pm.gvtrack_cache_clear()


def _model(**kw):
    return GcModel(2048, 32, 32, **kw)      # output span 1024


@pytest.mark.parametrize("stride,offset", [(None, 32), (None, 512), (None, 992), (512, 96), (480, 448)])
def test_grid_is_that_of_tgseq2f_with_tile_offset(stride, offset):
    m = _model()
    pm.gvtrack_create("idx", m, head="idx", stride=stride, offset=offset)
    pm.gvtrack_create("gc", m, head="gc", stride=stride, offset=offset)
    pm.gvtrack_create("gc0", m, head="gc", stride=stride)
    res = pm.gextract(["idx", "gc", "gc0"], pm.gintervals_all(), iterator=32)
    for chrom, size in _SIZES.items():
        r = res[res["chrom"] == chrom]
        want = _tgseq2f_bins(size, 2048, 1024, stride or 1024, 32, offset)
        expect = np.array([want[b][1] if b in want else np.nan for b in r["start"]])
        np.testing.assert_array_equal(r["idx"].to_numpy(float), expect)
        # each bin is labelled with its own bases (head gc counts them), from the offset on
        before = r["start"].to_numpy() < offset
        assert np.isnan(r["gc"].to_numpy(float)[before]).all()
        np.testing.assert_array_equal(r["gc"].to_numpy(float)[~before], r["gc0"].to_numpy(float)[~before])


@pytest.mark.parametrize("func", _FUNCS)
def test_bins_before_the_offset_as_past_the_chromosome_end(func):
    # bin_size 48: chr1 (500000) and chrX (200000) end 32 bp past their last whole bin
    m = GcModel(2048, 16, 48)
    pm.gvtrack_create("v", m, func=func, head="idx", offset=96)
    pm.gvtrack_create("v0", m, func=func, head="idx")
    scope = pm.gintervals(["chr1", "chr1", "chrX", "chrX"], [0, 499800, 16, 199800], [300, 500000, 300, 200000])
    got = pm.gextract(["v", "v0"], scope, iterator=16)
    before = got["start"].to_numpy() < 96
    past = got["start"].to_numpy() >= np.where(got["chrom"] == "chr1", 499968, 199968)
    assert before.sum() == 11 and past.sum() == 4
    want = got["v0"].to_numpy(float)[past]      # a bin past the end, no window
    assert np.isnan(want[0]) or want[0] == 0
    np.testing.assert_array_equal(want, np.full(4, want[0]))
    np.testing.assert_array_equal(got["v"].to_numpy(float)[before | past], np.full(15, want[0]))
    # the bins next to the first window have values (a stddev of one value is NaN)
    after = (got["start"].to_numpy() >= 96) & (got["start"].to_numpy() < 300)
    assert func == "stddev" or not np.isnan(got["v"].to_numpy(float)[after]).any()


def test_rows_across_the_offset():
    m = _model()
    pm.gvtrack_create("v", m, func="sum", head="idx", offset=64)
    pm.gvtrack_create("b", m, head="idx", offset=64)
    bins = pm.gextract("b", pm.gintervals("chr1", 0, 400), iterator=32)["b"].to_numpy(float)
    got = pm.gextract("v", pm.gintervals("chr1", 0, 400), iterator=100)["v"].to_numpy(float)
    # rows 0-100, 100-200, 200-300, 300-400 touch bins 0-3, 3-6, 6-9, 9-12
    want = [np.nansum(bins[a:b]) for a, b in [(0, 4), (3, 7), (6, 10), (9, 13)]]
    np.testing.assert_array_equal(got, want)
    assert np.isnan(bins[:2]).all() and bins[2] == 0


def test_virtual_tracks_with_another_offset_have_their_own_windows():
    m = _model(stride=512)
    for off in (0, 96, 256):
        pm.gvtrack_create(f"v{off}", m, head="idx", offset=off)
    together = pm.gextract(["v0", "v96", "v256"], _SCOPE, iterator=32)
    for off in (0, 96, 256):
        alone = pm.gextract(f"v{off}", _SCOPE, iterator=32)
        np.testing.assert_array_equal(together[f"v{off}"].to_numpy(float), alone[f"v{off}"].to_numpy(float))
    assert not np.array_equal(together["v0"].to_numpy(float), together["v96"].to_numpy(float), equal_nan=True)


def test_intervals_iterator_does_not_use_offset():
    m = _model()
    pm.gvtrack_create("v0", m, head="idx")
    pm.gvtrack_create("v64", m, head="idx", offset=64)
    frames = pm.gintervals(["chr1", "chr1", "chr2"], [0, 5000, 299900], [40, 7000, 300000])
    got = pm.gextract(["v0", "v64"], frames, iterator=frames)
    np.testing.assert_array_equal(got["v64"].to_numpy(float), got["v0"].to_numpy(float))
    # an offset the grid would refuse is not checked where there is no grid
    pm.gvtrack_create("v1024", m, head="idx", offset=1024)
    got = pm.gextract(["v0", "v1024"], frames, iterator=frames)
    np.testing.assert_array_equal(got["v1024"].to_numpy(float), got["v0"].to_numpy(float))


def test_gextract_variants_does_not_use_offset():
    m = _model()
    pm.gvtrack_create("v", m, func="sum", head="gc")
    iv = pm.gintervals("chr1", 0, 256)
    pos = np.array([10, 200])
    ref = [s.upper() for s in pm.gseq_extract(pd.DataFrame({"chrom": "chr1", "start": pos, "end": pos + 1}))]
    variants = pd.DataFrame({"chrom": "chr1", "start": pos, "ref": ref,
                             "alt": [{"A": "C", "C": "A", "G": "T", "T": "G"}[r] for r in ref]})
    want = pm.gextract_variants("v", iv, variants=variants, iterator=32)
    pm.gvtrack_create("v", m, func="sum", head="gc", offset=64)
    got = pm.gextract_variants("v", iv, variants=variants, iterator=32)
    pd.testing.assert_frame_equal(got, want)
    assert len(got) and not got["v.ref"].isna().any()


def test_cache_holds_windows_not_grids():
    plain, cached = _model(), _model()
    cached.cache_key = "offset-test"
    want = {}
    for off in (0, 64):
        pm.gvtrack_create("v", plain, head="idx", offset=off)
        want[off] = pm.gextract("v", _SCOPE, iterator=32)["v"].to_numpy(float)
    for off in (0, 64, 0):
        pm.gvtrack_create("v", cached, head="idx", offset=off)
        cached.windows = 0
        got = pm.gextract("v", _SCOPE, iterator=32)["v"].to_numpy(float)
        np.testing.assert_array_equal(got, want[off])
    assert cached.windows == 0      # the third query: every window from the cache


def test_offset_is_checked():
    m = _model()
    for bad in (-32, 48, True, 32.0, "32"):
        with pytest.raises(ValueError, match="offset must be a non-negative multiple of the model's bin_size"):
            pm.gvtrack_create("v", m, head="idx", offset=bad)
    with pytest.raises(ValueError, match="offset 512 must be smaller than the stride"):
        pm.gvtrack_create("v", m, head="idx", stride=512, offset=512)
    with pytest.raises(ValueError, match="offset 64 must be smaller than the stride"):
        pm.gvtrack_create("v", _model(stride=64), head="idx", offset=64)
    with pytest.raises(ValueError, match="offset applies only to a model source"):
        pm.gvtrack_create("v", "dense_track", offset=32)
    with pytest.raises(ValueError, match="offset applies only to a model source"):
        pm.gvtrack_create("v", lambda iv: np.zeros(len(iv)), offset=32)
    with pytest.raises(ValueError, match="offset applies only to a model source"):
        pm.gvtrack_create("v", "dense_track", offset=0)

    # the stride defaults to the output span, known at the query
    pm.gvtrack_create("v", m, head="idx", offset=1024)
    with pytest.raises(ValueError, match="Virtual track v: offset 1024 must be smaller than the stride .1024 bp."):
        pm.gextract("v", pm.gintervals("chr1", 0, 1000), iterator=32)
    if importlib.util.find_spec("torch"):
        with pytest.raises(ValueError, match="Virtual track v: offset 1024 must be smaller than the stride"):
            pm.gextract("v", pm.gintervals("chr1", 0, 1000), iterator=32, device="cpu")
    # the model's bin_size is read again at each query
    pm.gvtrack_create("v", m, head="idx", offset=32)
    m.bin_size = 64
    with pytest.raises(ValueError, match="offset 32 is not a multiple of the model's bin_size .64."):
        pm.gextract("v", pm.gintervals("chr1", 0, 1000), iterator=64)


def test_model_offset_attribute_is_the_default():
    m, plain = _model(), _model()
    m.offset = 96
    pm.gvtrack_create("attr", m, head="idx")
    pm.gvtrack_create("arg", plain, head="idx", offset=96)
    pm.gvtrack_create("zero", m, head="idx", offset=0)        # an explicit 0 is not the default
    pm.gvtrack_create("none", plain, head="idx")
    res = pm.gextract(["attr", "arg", "zero", "none"], _SCOPE, iterator=32)
    np.testing.assert_array_equal(res["attr"].to_numpy(float), res["arg"].to_numpy(float))
    np.testing.assert_array_equal(res["zero"].to_numpy(float), res["none"].to_numpy(float))
    assert np.isnan(res["attr"].to_numpy(float)[:3]).all() and not np.isnan(res["zero"].to_numpy(float)[:3]).any()
    assert pm.gvtrack_info("attr")["offset"] == 96 and "offset" not in pm.gvtrack_info("zero")
    # read when the virtual track is created, as the stride attribute
    m.offset = 0
    np.testing.assert_array_equal(pm.gextract("attr", _SCOPE, iterator=32)["attr"].to_numpy(float),
                                  res["arg"].to_numpy(float))
    m.offset = None     # as no attribute
    pm.gvtrack_create("v", m, head="idx")
    assert "offset" not in pm.gvtrack_info("v")
    m.offset = 48
    with pytest.raises(ValueError, match="offset must be a non-negative multiple of the model's bin_size"):
        pm.gvtrack_create("v", m, head="idx")
    m.offset, m.stride = 512, 512
    with pytest.raises(ValueError, match="offset 512 must be smaller than the stride"):
        pm.gvtrack_create("v", m, head="idx")


def test_info_has_offset_only_when_set():
    m = _model()
    pm.gvtrack_create("v", m, head="idx")
    assert "offset" not in pm.gvtrack_info("v")
    pm.gvtrack_create("v", m, head="idx", offset=0)
    assert "offset" not in pm.gvtrack_info("v")
    pm.gvtrack_create("v", m, head="idx", offset=np.int64(64))
    info = pm.gvtrack_info("v")
    assert info["offset"] == 64 and type(info["offset"]) is int


@pytest.mark.parametrize("it", [32, 20, 200])
def test_device_equals_cpu(it):
    pytest.importorskip("torch")
    m = _model()
    pm.gvtrack_create("gc", m, func="avg", head="gc", sshift=-40, eshift=30, offset=320)
    pm.gvtrack_create("idx", m, func="max", head="idx", stride=256, offset=96)
    pm.gvtrack_create("n", m, func="exists", head="idx", stride=256, offset=96)
    pm.gvtrack_create("idx0", m, func="max", head="idx", stride=256)       # its own windows
    exprs = ["gc", "idx", "n", "idx0"]
    cpu = pm.gextract(exprs, _SCOPE, iterator=it)
    dev = pm.gextract(exprs, _SCOPE, iterator=it, device="cpu")
    pd.testing.assert_frame_equal(cpu[["chrom", "start", "end"]], dev[["chrom", "start", "end"]])
    for col in exprs:
        np.testing.assert_allclose(dev[col].to_numpy(float), cpu[col].to_numpy(float), rtol=1e-6,
                                   equal_nan=True, err_msg=col)
    assert np.isnan(cpu["idx"].to_numpy(float)[:96 // it]).all()
    assert not np.array_equal(dev["idx"].to_numpy(float), dev["idx0"].to_numpy(float), equal_nan=True)


def test_gpuwindows_target():
    pytest.importorskip("torch")
    pm.gvtrack_create("m", _model(stride=512), head="idx", offset=96)
    src = pm.GpuWindows({"m": "m"}, binsize=32, seq=None, dtype="float32", device="cpu")
    iv = pd.DataFrame({"chrom": ["chr1", "chr2", "chrX"], "start": [0, 3200, 0], "end": [1024, 4224, 1024]})
    _, y = next(src.batches(iv, batch_size=4, shuffle=False))
    want = pm.gextract("m", iv, iterator=32)["m"].to_numpy(float).reshape(3, -1)
    np.testing.assert_array_equal(y[:, 0].numpy(), want)
    assert np.isnan(want[[0, 2], :3]).all() and not np.isnan(want[:, 3:]).any()


def test_gtrack_create_in_pieces(monkeypatch):
    pm.gvtrack_create("m", GcModel(1024, 16, 32, stride=64), head="idx", sshift=-40, eshift=40, offset=32)
    try:
        pm.gtrack_create("whole", "", "m", iterator=100)
        monkeypatch.setattr(_model_vt, "MAX_BINS", 300)
        seen = []
        real = _model_vt.scope_pieces

        def spy(*a, **kw):
            res = real(*a, **kw)
            if res is not None:
                seen.append(len(res[0]))
            return res
        monkeypatch.setattr(_model_vt, "scope_pieces", spy)
        pm.gtrack_create("pieces", "", "m", iterator=100)
        assert len(seen) == 1 and seen[0] > 10
        monkeypatch.undo()
        whole = pm.gextract("whole", iterator=100)["whole"].to_numpy()
        np.testing.assert_array_equal(pm.gextract("pieces", iterator=100)["pieces"].to_numpy(), whole)
        np.testing.assert_allclose(whole, pm.gextract("m", iterator=100)["m"].to_numpy().astype(np.float32),
                                   equal_nan=True)
    finally:
        for t in ("whole", "pieces"):
            if pm.gtrack_exists(t):
                pm.gtrack_rm(t, force=True)
