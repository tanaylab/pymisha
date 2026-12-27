"""Model and function virtual tracks with device= (torch on the CPU device)."""
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_vt

torch = pytest.importorskip("torch")

_SCOPE = pd.DataFrame({"chrom": ["chr1", "chr2", "chrX"], "start": [1000, 290013, 0],
                       "end": [60000, 300000, 5000]})
# overlapping after the shifts used below, one at a chromosome start
_FRAMES = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr2", "chrX"],
                        "start": [1000, 1050, 40000, 7000, 0], "end": [1100, 3200, 40001, 7100, 700]})
_FUNCS = ["avg", "sum", "min", "max", "nearest", "stddev", "first", "last", "exists", "size"]


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("mvd") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _model(**kw):
    return GcModel(2048, 32, 32, **kw)


class _TorchModel(GcModel):
    """GcModel returning a torch tensor on the CPU device; keeps its outputs."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.outputs = []

    def score(self, codes):
        out = torch.as_tensor(super().score(codes), dtype=torch.float32)
        self.outputs.append(out)
        return out


def _same(cpu, dev, cols, rtol=1e-6):
    assert cpu is not None and dev is not None
    pd.testing.assert_frame_equal(cpu[["chrom", "start", "end", "intervalID"]],
                                  dev[["chrom", "start", "end", "intervalID"]])
    for col in cols:
        np.testing.assert_allclose(dev[col].to_numpy(float), cpu[col].to_numpy(float), rtol=rtol,
                                   equal_nan=True, err_msg=col)


def _both(exprs, intervals, iterator, **kw):
    return (pm.gextract(exprs, intervals, iterator=iterator, **kw),
            pm.gextract(exprs, intervals, iterator=iterator, device="cpu", **kw))


@pytest.mark.parametrize("func", _FUNCS)
@pytest.mark.parametrize("it", ["frames", 32, 20, 200])
def test_device_equals_cpu(func, it):
    m = _model()
    pm.gvtrack_create("gc", m, func=func, head="gc", sshift=-40, eshift=30)
    pm.gvtrack_create("idx", m, func=func, head="idx", stride=256)
    iterator = _FRAMES if it == "frames" else it
    scope = _FRAMES if it == "frames" else _SCOPE
    _same(*_both(["gc", "idx"], scope, iterator), ["gc", "idx"])
    v = pm.gextract_torch(["gc", "idx"], scope, iterator=iterator, device="cpu")
    cpu = pm.gextract(["gc", "idx"], scope, iterator=iterator)
    for col in ("gc", "idx"):
        np.testing.assert_allclose(v[col].numpy(), cpu[col].to_numpy(float), rtol=1e-6, equal_nan=True)


@pytest.mark.parametrize("func", ["quantile", "weighted.sum", "lse", "max.pos.abs", "first.pos.relative"])
@pytest.mark.parametrize("it", ["frames", 20])
def test_device_more_funcs(func, it):
    # frames that do not overlap, so the CPU computes these too
    frames = _FRAMES.iloc[[0, 2, 3, 4]].reset_index(drop=True)
    pm.gvtrack_create("gc", _model(), func=func, head="gc", sshift=-40, eshift=30,
                      params=0.5 if func == "quantile" else None)
    iterator = frames if it == "frames" else it
    _same(*_both("gc", frames if it == "frames" else _SCOPE, iterator), ["gc"])


def test_mixed_expression_and_filter():
    pm.gvtrack_create("gc", _model(), head="gc")
    pm.gvtrack_filter("gc", pd.DataFrame({"chrom": ["chr1"], "start": [2000], "end": [2100]}))
    _same(*_both("gc * 2 + dense_track", _SCOPE, 50, colnames=["v"]), ["v"])


def test_heads_share_one_run():
    m = ProbedGcModel(2048, 32, 32)
    pm.gvtrack_create("gc", m, head="gc")
    pm.gvtrack_create("idx", m, head="idx")
    pm.gextract("gc", _SCOPE, iterator=32, device="cpu")
    one = m.calls
    pm.gextract(["gc", "idx"], _SCOPE, iterator=32, device="cpu")
    assert m.calls == 2 * one - 1   # the geometry is probed once


def test_no_iterator_and_aggregates():
    pm.gvtrack_create("gc", _model(), head="gc")
    _same(*_both("gc", _SCOPE, None), ["gc"])
    pd.testing.assert_series_equal(pm.gsummary("gc", _SCOPE, iterator=32, device="cpu"),
                                   pm.gsummary("gc", _SCOPE, iterator=32), rtol=1e-9)
    pd.testing.assert_frame_equal(pm.gscreen("gc > 18", _SCOPE, iterator=32, device="cpu"),
                                  pm.gscreen("gc > 18", _SCOPE, iterator=32))


def test_tensor_output_not_copied(monkeypatch):
    m = _TorchModel(2048, 32, 32)
    pm.gvtrack_create("gc", m, head="gc")
    cpu = pm.gextract("gc", _SCOPE, iterator=32)
    m.outputs.clear()

    def guard(name):
        orig = getattr(torch.Tensor, name)

        def f(self, *a, **kw):
            if self.ndim == 3 and tuple(self.shape[1:]) == (32, 2):    # the model's output
                raise AssertionError(f"the model's output was moved to the host ({name})")
            return orig(self, *a, **kw)
        monkeypatch.setattr(torch.Tensor, name, f)

    for name in ("cpu", "numpy", "tolist"):
        guard(name)
    dev = pm.gextract("gc", _SCOPE, iterator=32, device="cpu")
    monkeypatch.undo()
    assert m.outputs and all(o.device == torch.device("cpu") for o in m.outputs)
    _same(cpu, dev, ["gc"])


def test_function_source_device():
    seen = []

    def width(intervals):
        seen.append(len(intervals))
        return (intervals["end"] - intervals["start"]).to_numpy() * 1.5

    pm.gvtrack_create("f", width, sshift=-10, eshift=10)
    _same(*_both("f", _FRAMES, _FRAMES), ["f"])
    _same(*_both("f", _SCOPE, 100), ["f"])
    v = pm.gextract_torch("f", _FRAMES, iterator=_FRAMES, device="cpu")
    np.testing.assert_array_equal(v["f"].numpy(), [180, 3255, 31.5, 180, 1065])


def test_refused_over_limit(monkeypatch):
    monkeypatch.setattr(_model_vt, "MAX_BINS", 100)
    m = ProbedGcModel(2048, 32, 32)
    pm.gvtrack_create("m", m, head="gc")
    with pytest.raises(ValueError, match="output bins.*track"):
        pm.gextract("m", _SCOPE, iterator=32, device="cpu")
    assert m.windows == 1


def test_gpuwindows_model_target_refused_over_limit(monkeypatch):
    monkeypatch.setattr(_model_vt, "MAX_BINS", 20000)
    m = ProbedGcModel(2048, 32, 32)
    pm.gvtrack_create("m", m, head="gc")
    with pytest.raises(ValueError, match="output bins.*track"):
        pm.GpuWindows({"m": "m"}, binsize=32, seq=None, dtype="float32", device="cpu")
    assert m.windows == 1


def test_gpuwindows_model_target():
    pm.gvtrack_create("m", _model(), head="gc")
    src = pm.GpuWindows({"m": "m"}, binsize=32, seq=None, dtype="float32", device="cpu")
    iv = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [3200, 299008], "end": [4224, 300032]})
    iv = iv[iv.end <= 300000].reset_index(drop=True)
    _, y = next(src.batches(iv, batch_size=4, shuffle=False))
    cpu = pm.gextract("m", iv, iterator=32)
    np.testing.assert_allclose(y[0, 0].numpy(), cpu["m"].to_numpy(float), rtol=1e-6)


@pytest.mark.parametrize("it", ["frames", 20])
def test_pieces(monkeypatch, it):
    # rows evaluated a few hundred at a time
    monkeypatch.setattr(pm._gpu, "_MAX_BINS", 300)
    pm.gvtrack_create("gc", _model(), func="max", head="gc", sshift=-40, eshift=30)
    iterator = _FRAMES if it == "frames" else it
    _same(*_both("gc", _FRAMES if it == "frames" else _SCOPE, iterator), ["gc"])


@pytest.mark.parametrize("func", ["nearest", "avg", "max", "last", "size"])
@pytest.mark.parametrize("it", ["frames", "overlapping", 20])
def test_chromosome_tail(func, it):
    # bin_size 48: chr1 (500000 bp) has no bin past 499968; the far frame must not lend nearest a value
    frames = pd.DataFrame({"chrom": "chr1", "start": [400000, 499970, 499980], "end": [400100, 500000, 500000]})
    if it != "overlapping":
        frames = frames.iloc[:2]
    pm.gvtrack_create("m", GcModel(2048, 32, 48), func=func, head="gc")
    cpu, dev = _both("m", frames, 20 if it == 20 else frames)
    _same(cpu, dev, ["m"])
    tail = cpu["start"].to_numpy() >= 499968
    assert tail.any()
    np.testing.assert_array_equal(cpu["m"].to_numpy()[tail], 0.0 if func == "size" else np.nan)


@pytest.mark.parametrize("func", ["nearest", "avg", "size"])
def test_frame_without_bin(func):
    # a 1 bp frame just before chr1's last whole 48 bp bin gets no bin (its centred bin crosses it)
    frames = pd.DataFrame({"chrom": "chr1", "start": [400000, 499930], "end": [400100, 499931]})
    pm.gvtrack_create("m", GcModel(2048, 32, 48), func=func, head="gc")
    cpu, dev = _both("m", frames, frames)
    _same(cpu, dev, ["m"])
    np.testing.assert_array_equal(cpu["m"].iloc[1], 0.0 if func == "size" else np.nan)
    v = _model_vt.frame_values("m", pm._shared._VTRACKS["m"], frames)
    np.testing.assert_array_equal(v, cpu["m"].to_numpy(float))


def test_run_keeps_only_bins_and_heads_read(monkeypatch):
    shapes = []
    run_model = _model_vt.run_model

    def record(*a, **kw):
        out = run_model(*a, **kw)
        shapes.append(tuple(out.shape))
        return out

    monkeypatch.setattr(_model_vt, "run_model", record)
    pm.gvtrack_create("m", _model(), head="gc")
    df = pm.gextract("m", _SCOPE, iterator=32, device="cpu")
    assert shapes == [(int(np.isfinite(df["m"].to_numpy(float)).sum()), 1)]
    p = np.arange(1000, 50000, 5000)
    frames = pd.DataFrame({"chrom": "chr1", "start": p, "end": p + 1})
    pm.gvtrack_create("f", _model(), head="idx", sshift=-32, eshift=31)
    pm.gextract("f", frames, iterator=frames, device="cpu")
    assert shapes[1:] == [(20, 1)]


class _Bf16Model(GcModel):
    def score(self, codes):
        return torch.as_tensor(super().score(codes), dtype=torch.bfloat16)


def test_bfloat16_output():
    pm.gvtrack_create("gc", _Bf16Model(2048, 32, 32), head="gc")
    cpu, dev = _both("gc", _SCOPE, 32)
    _same(cpu, dev, ["gc"])
    over = pd.DataFrame({"chrom": "chr1", "start": [1000, 1010], "end": [1100, 1110]})
    _same(*_both("gc", over, over), ["gc"])    # the Python path


def test_gpuwindows_releases_runs_on_error(monkeypatch):
    made = []

    class Recording(pm._gpu.Resident):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)

    class Failing(ProbedGcModel):
        def score(self, codes):
            if self.calls == 2:     # after the geometry call and chr1's run
                raise RuntimeError("score failed")
            return super().score(codes)

    monkeypatch.setattr(pm._gpu, "Resident", Recording)
    pm.gvtrack_create("m", Failing(2048, 32, 32), head="gc")
    with pytest.raises(RuntimeError, match="score failed"):
        pm.GpuWindows({"m": "m"}, binsize=32, seq=None, dtype="float32", device="cpu")
    assert made and made[0]._model_runs == {}
