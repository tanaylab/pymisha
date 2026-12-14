"""gvtrack_create with a model or a function as the source."""
import numpy as np
import pandas as pd
import pytest
from _fake_models import GcModel

import pymisha as pm
from pymisha._model_vt import is_function_source, is_model


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _f(intervals):
    return np.zeros(len(intervals))


def test_fake_model_heads():
    m = GcModel(seq_len=12, bins=2, bin_size=4)
    codes = np.array([[3, 3, 1, 2, 0, 3, 2, 2, 1, 4, 3, 3]], dtype=np.int8)
    out = m.score(codes)
    assert out.dtype == np.float64 and out.shape == (1, 2, 2)
    # bins read bases 2..5 and 6..9
    np.testing.assert_array_equal(out[0, :, 0], [2, 3])
    np.testing.assert_array_equal(out[0, :, 1], [0, 1])
    assert (m.calls, m.windows) == (1, 1)
    assert not hasattr(m, "stride") and GcModel(12, 2, 4, stride=4).stride == 4


def test_is_model_and_is_function_source():
    m = GcModel(12, 2, 4)
    assert is_model(m) and not is_function_source(m)
    assert is_function_source(_f) and not is_model(_f)
    for other in ("dense_track", None, pd.DataFrame()):
        assert not is_model(other) and not is_function_source(other)


def test_create_with_head():
    m = GcModel(1024, 16, 32)
    pm.gvtrack_create("vt_gc", m, head="gc")
    info = pm.gvtrack_info("vt_gc")
    assert info["kind"] == "model" and info["src"] is m
    assert (info["head"], info["stride"]) == ("gc", None)
    assert info["func"] == "avg" and (info["sshift"], info["eshift"]) == (0, 0)

    pm.gvtrack_create("vt_idx", m, func="max", head="idx", stride=64, sshift=-32, eshift=32)
    info = pm.gvtrack_info("vt_idx")
    assert (info["head"], info["stride"], info["func"]) == ("idx", 64, "max")
    assert (info["sshift"], info["eshift"]) == (-32, 32)


def test_single_head_needs_no_head():
    pm.gvtrack_create("vt", GcModel(1024, 16, 32, heads=("gc",)))
    assert pm.gvtrack_info("vt")["head"] == "gc"


def test_stride_from_model():
    pm.gvtrack_create("vt", GcModel(1024, 16, 32, stride=128), head="gc")
    assert pm.gvtrack_info("vt")["stride"] == 128
    pm.gvtrack_create("vt", GcModel(1024, 16, 32, stride=128), head="gc", stride=32)
    assert pm.gvtrack_info("vt")["stride"] == 32


def test_head_missing_with_two_heads():
    with pytest.raises(ValueError, match="gc, idx"):
        pm.gvtrack_create("vt", GcModel(1024, 16, 32))


def test_unknown_head():
    with pytest.raises(ValueError, match="'CTCF'.*gc, idx"):
        pm.gvtrack_create("vt", GcModel(1024, 16, 32), head="CTCF")


@pytest.mark.parametrize("stride", [48, 0, -32, 32.0, True, "64"])
def test_bad_stride(stride):
    with pytest.raises(ValueError, match="multiple of the model's bin_size"):
        pm.gvtrack_create("vt", GcModel(1024, 16, 32), head="gc", stride=stride)


def test_bad_model_stride_attribute():
    with pytest.raises(ValueError, match="multiple of the model's bin_size"):
        pm.gvtrack_create("vt", GcModel(1024, 16, 32, stride=40), head="gc")


def test_model_func_outside_value_funcs():
    with pytest.raises(ValueError, match="not supported for a model source"):
        pm.gvtrack_create("vt", GcModel(1024, 16, 32), func="distance", head="gc")
    with pytest.raises(ValueError, match="not supported for a model source"):
        pm.gvtrack_create("vt", GcModel(1024, 16, 32), func="global.percentile", head="gc")


def test_model_params_as_value_source():
    m = GcModel(1024, 16, 32)
    pm.gvtrack_create("vt", m, func="quantile", params=0.5, head="gc")
    assert pm.gvtrack_info("vt")["params"] == 0.5
    with pytest.raises(ValueError, match="does not accept any parameters"):
        pm.gvtrack_create("vt", m, func="avg", params=3, head="gc")


def test_model_with_filter():
    filt = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [100]})
    pm.gvtrack_create("vt", GcModel(1024, 16, 32), head="gc", filter=filt)
    assert pm.gvtrack_info("vt")["filter"] is not None


def test_function_source():
    pm.gvtrack_create("vt_f", _f)
    info = pm.gvtrack_info("vt_f")
    assert info["kind"] == "function" and info["src"] is _f and info["func"] == "avg"
    pm.gvtrack_create("vt_f", _f, func="avg", sshift=-10, eshift=10)


def test_function_source_other_func():
    with pytest.raises(ValueError, match="func must be 'avg'"):
        pm.gvtrack_create("vt_f", _f, func="max")


@pytest.mark.parametrize("kw", [{"head": "gc"}, {"stride": 32}])
def test_head_stride_need_model(kw):
    with pytest.raises(ValueError, match="only to a model source"):
        pm.gvtrack_create("vt", "dense_track", **kw)
    with pytest.raises(ValueError, match="only to a model source"):
        pm.gvtrack_create("vt", _f, **kw)


def test_dim_refused():
    pm.gvtrack_create("vt", GcModel(1024, 16, 32), head="gc")
    pm.gvtrack_create("vt_f", _f)
    for name in ("vt", "vt_f"):
        with pytest.raises(ValueError, match="dim cannot be used"):
            pm.gvtrack_iterator(name, dim=1)
        pm.gvtrack_iterator(name, sshift=-5, eshift=5)


def test_other_sources_unchanged():
    pm.gvtrack_create("vt", "dense_track", func="max")
    assert "kind" not in pm.gvtrack_info("vt")


class _Bare:
    """A model whose attributes the tests set."""

    seq_len = 1024
    bin_size = 32
    track_names = ["a"]

    def score(self, codes):
        return np.zeros((len(codes), 16, 1))


class _CallableNoBinSize:
    seq_len = 1024
    track_names = ["a"]

    def score(self, codes):
        return np.zeros((len(codes), 16, 1))

    def __call__(self, codes):
        return self.score(codes)


@pytest.mark.parametrize("attrs, match", [
    ({"bin_size": None}, "bin_size must be a positive integer"),
    ({"bin_size": 0}, "bin_size must be a positive integer"),
    ({"bin_size": 32.0}, "bin_size must be a positive integer"),
    ({"seq_len": -5}, "seq_len must be a positive integer"),
    ({"seq_len": True}, "seq_len must be a positive integer"),
    ({"batch_size": 0}, "batch_size must be a positive integer"),
    ({"batch_size": 2.5}, "batch_size must be a positive integer"),
    ({"track_names": "abc"}, "track_names must be"),
    ({"track_names": ["a", "a"]}, "track_names must be"),
    ({"track_names": []}, "track_names must be"),
    ({"track_names": [1]}, "track_names must be"),
    ({"score": 3}, "score must be callable"),
])
def test_bad_model_attributes(attrs, match):
    m = _Bare()
    for k, v in attrs.items():
        setattr(m, k, v)
    with pytest.raises(ValueError, match=f"vt.*{match}"):
        pm.gvtrack_create("vt", m, head="a")
    with pytest.raises(ValueError, match=f"vt.*{match}"):
        pm.gvtrack_create("vt", m, head="a", stride=64)
    assert "vt" not in pm.gvtrack_ls()


def test_model_missing_attributes_named():
    # a callable with score is a model, not a function source
    with pytest.raises(ValueError, match="vt.*no bin_size"):
        pm.gvtrack_create("vt", _CallableNoBinSize())

    class OnlyScore:
        def score(self, codes):
            return codes

    with pytest.raises(ValueError, match="vt.*no seq_len, bin_size, track_names"):
        pm.gvtrack_create("vt", OnlyScore())
    assert "vt" not in pm.gvtrack_ls()
