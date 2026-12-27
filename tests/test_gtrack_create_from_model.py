"""gtrack_create_from_model: all heads of a model as Dense tracks, in one pass over the genome."""
import os
import shutil
import signal
import threading
import time

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_score, _model_vt, _pymisha
from pymisha.tracks import _TrackWriter

_SEQ_LEN, _BIN = 2048, 32


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("gcfm") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


def _vtrack_values(model, head, stride, offset=0):
    pm.gvtrack_create("v", model, head=head, stride=stride, offset=offset)
    try:
        return pm.gextract("v", pm.gintervals_all(), iterator=_BIN)
    finally:
        pm.gvtrack_rm("v")


@pytest.mark.parametrize("bins,stride", [(32, None), (32, 512), (3, None), (3, 64)])
def test_tracks_equal_the_model_virtual_track(bins, stride):
    model = GcModel(_SEQ_LEN, bins, _BIN)
    _model_vt.model_geometry(model, "probe")
    model.windows = 0
    tracks = pm.gtrack_create_from_model(model, prefix="p_", suffix="_s", stride=stride, overwrite=True)
    scored = model.windows
    _pymisha.pm_dbreload()
    assert tracks == ["p_gc_s", "p_idx_s"]
    try:
        for head, track in zip(model.track_names, tracks, strict=True):
            want = _vtrack_values(model, head, stride)
            got = pm.gextract(track, pm.gintervals_all(), iterator=_BIN)
            assert got[["chrom", "start", "end"]].equals(want[["chrom", "start", "end"]])
            np.testing.assert_array_equal(got[track].to_numpy(), want["v"].to_numpy().astype(np.float32))
            assert pm.gtrack_info(track)["bin_size"] == _BIN
        # one pass for both heads: the windows of one genome plan
        sizes = pm.gintervals_all()["end"].to_numpy()
        span = bins * _BIN
        assert scored == sum(-(-(s // _BIN * _BIN) // (stride or span)) for s in sizes)
    finally:
        for t in tracks:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


@pytest.mark.parametrize("bins,stride,offset", [(32, None, 32), (32, 512, 480), (3, None, 64), (3, 64, 32)])
def test_offset_tracks_equal_the_model_virtual_track(bins, stride, offset):
    model = GcModel(_SEQ_LEN, bins, _BIN)
    tracks = pm.gtrack_create_from_model(model, heads=["idx"], prefix="o_", stride=stride, offset=offset)
    _pymisha.pm_dbreload()
    try:
        want = _vtrack_values(model, "idx", stride, offset)
        got = pm.gextract("o_idx", pm.gintervals_all(), iterator=_BIN)
        assert got[["chrom", "start", "end"]].equals(want[["chrom", "start", "end"]])
        np.testing.assert_array_equal(got["o_idx"].to_numpy(), want["v"].to_numpy().astype(np.float32))
        # the bins before the first window of each chromosome have no value
        first = got["start"].to_numpy() < offset
        assert first.sum() == 3 * offset // _BIN
        assert np.isnan(got["o_idx"].to_numpy()[first]).all()
        assert not np.isnan(got["o_idx"].to_numpy()[~first]).any()
    finally:
        for t in tracks:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


def test_offset_with_several_models_and_errors():
    one = _models(1)[0]
    many = _sharing(_models(3))
    want = pm.gtrack_create_from_model(one, heads=["idx"], prefix="one_", stride=512, offset=96)
    got = pm.gtrack_create_from_model(many, heads=["idx"], prefix="many_", stride=512, offset=96)
    _pymisha.pm_dbreload()
    try:
        left = pm.gextract(want[0], pm.gintervals_all(), iterator=_BIN)[want[0]].to_numpy()
        np.testing.assert_array_equal(left, pm.gextract(got[0], pm.gintervals_all(), iterator=_BIN)[got[0]].to_numpy())
        assert sum(m.windows for m in many) == one.windows
    finally:
        for t in want + got:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()
    for bad in (-32, True, 32.0):
        with pytest.raises(ValueError, match="gtrack_create_from_model: offset must be a non-negative integer"):
            pm.gtrack_create_from_model(one, offset=bad)
    with pytest.raises(ValueError, match="create_from_model: offset 48 is not a multiple of the model's bin_size"):
        pm.gtrack_create_from_model(one, offset=48)
    with pytest.raises(ValueError, match=r"create_from_model: offset 1024 must be smaller than the stride \(1024 bp\)"):
        pm.gtrack_create_from_model(one, offset=1024)
    with pytest.raises(ValueError, match="gtrack_create_from_model: offset 512 must be smaller than the stride"):
        pm.gtrack_create_from_model(one, stride=512, offset=512)
    assert not pm.gtrack_exists("gc") and not pm.gtrack_exists("idx")


def test_offset_defaults_to_the_model_attribute():
    def model(offset=None):
        m = GcModel(_SEQ_LEN, 32, _BIN, stride=512)
        if offset is not None:
            m.offset = offset
        return m
    made = []
    try:
        for prefix, m, kw in [("attr_", model(96), {}), ("arg_", model(), {"offset": 96}),
                              ("zero_", model(96), {"offset": 0}), ("none_", model(), {})]:
            made += pm.gtrack_create_from_model(m, heads=["idx"], prefix=prefix, **kw)
        _pymisha.pm_dbreload()
        got = {t: pm.gextract(t, pm.gintervals_all(), iterator=_BIN)[t].to_numpy() for t in made}
        np.testing.assert_array_equal(got["attr_idx"], got["arg_idx"])
        np.testing.assert_array_equal(got["zero_idx"], got["none_idx"])
        assert np.isnan(got["attr_idx"]).sum() > np.isnan(got["zero_idx"]).sum()
        # several models agree on it, and it is their default
        made += pm.gtrack_create_from_model(_sharing(_probed([model(96), model(96)])), heads=["idx"],
                                            prefix="many_")
        _pymisha.pm_dbreload()
        many = pm.gextract("many_idx", pm.gintervals_all(), iterator=_BIN)["many_idx"].to_numpy()
        np.testing.assert_array_equal(many, got["attr_idx"])
    finally:
        for t in made:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()
    with pytest.raises(ValueError, match="agree on seq_len, bin_size, batch_size, stride, offset"):
        pm.gtrack_create_from_model([model(96), model()], prefix="x_")
    with pytest.raises(ValueError, match="gtrack_create_from_model: offset 48 is not a multiple"):
        pm.gtrack_create_from_model(model(48), prefix="x_")
    with pytest.raises(ValueError, match="gtrack_create_from_model: offset 512 must be smaller than the stride"):
        pm.gtrack_create_from_model(model(512), prefix="x_")
    assert not [t for t in pm.gtrack_ls() if t.startswith("x_")]


def test_heads_subset_and_errors():
    model = GcModel(_SEQ_LEN, 32, _BIN)
    tracks = pm.gtrack_create_from_model(model, heads=["idx"], prefix="only_")
    _pymisha.pm_dbreload()
    try:
        assert tracks == ["only_idx"]
        with pytest.raises(ValueError, match="only_idx"):       # exists, overwrite=False
            pm.gtrack_create_from_model(model, heads=["idx"], prefix="only_")
    finally:
        pm.gtrack_rm("only_idx", force=True)
        _pymisha.pm_dbreload()
    with pytest.raises(ValueError, match="gtrack_create_from_model: .*nope"):
        pm.gtrack_create_from_model(model, heads=["nope"])
    with pytest.raises(ValueError, match="gtrack_create_from_model: stride"):
        pm.gtrack_create_from_model(model, stride=48)
    with pytest.raises(ValueError, match="gtrack_create_from_model: stride"):
        pm.gtrack_create_from_model(model, stride=0)


class _Failing(GcModel):
    """Raises ``error`` on the batch after its first, wherever its thread gets to."""

    error: BaseException = RuntimeError("this device broke")

    def score(self, codes):
        out = super().score(codes)
        if self.windows > len(codes):
            raise self.error
        return out


def _probed(models):
    for m in models:
        _model_vt.model_geometry(m, "probe")    # the probe scores one window of its own
        m.windows = 0
    return models


def _models(n, bins=32):
    return _probed([ProbedGcModel(_SEQ_LEN, bins, _BIN) for _ in range(n)])


def _sharing(models):
    """Each model holds its first batch until every model has one, so each scores a chromosome."""
    barrier = threading.Barrier(len(models))
    for m in models:
        def first(codes, m=m, score=m.score):
            m.score = score
            barrier.wait(timeout=60)
            return score(codes)
        m.score = first
    return models


class _Cuda(GcModel):
    """GcModel returning its output as a tensor on its own CUDA device."""

    def __init__(self, device, *args):
        super().__init__(*args)
        self.device = device

    def score(self, codes):
        import torch
        return torch.as_tensor(super().score(codes), dtype=torch.float32, device=self.device)


def test_several_models_write_what_one_model_writes():
    _writes_what_one_model_writes(_sharing(_models(3)))


def test_models_on_several_cuda_devices():
    torch = pytest.importorskip("torch")
    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n < 2:
        pytest.skip("needs two CUDA devices")
    _writes_what_one_model_writes(_sharing(_probed([_Cuda(f"cuda:{i}", _SEQ_LEN, 32, _BIN) for i in range(2)])))


def _writes_what_one_model_writes(many):
    one = _models(1)[0]
    want = pm.gtrack_create_from_model(one, prefix="one_", overwrite=True)
    got = pm.gtrack_create_from_model(many, prefix="many_", overwrite=True)
    _pymisha.pm_dbreload()
    try:
        assert got == ["many_gc", "many_idx"]
        for a, b in zip(want, got, strict=True):
            left = pm.gextract(a, pm.gintervals_all(), iterator=_BIN)
            right = pm.gextract(b, pm.gintervals_all(), iterator=_BIN)
            assert left[["chrom", "start", "end"]].equals(right[["chrom", "start", "end"]])
            np.testing.assert_array_equal(left[a].to_numpy(), right[b].to_numpy())
        # the same total work, shared out: the test database has three chromosomes
        assert sum(m.windows for m in many) == one.windows
        assert sum(m.windows > 0 for m in many) > 1
    finally:
        for t in want + got:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


@pytest.mark.parametrize("error", [RuntimeError("this device broke"), SystemExit(7)])
def test_a_failing_model_stops_the_run_and_writes_nothing(error):
    failing = _Failing(_SEQ_LEN, 32, _BIN)
    failing.error = error
    models = _sharing(_probed([GcModel(_SEQ_LEN, 32, _BIN), failing]))
    with pytest.raises(type(error)):
        pm.gtrack_create_from_model(models, prefix="dead_")
    _pymisha.pm_dbreload()
    assert not [t for t in pm.gtrack_ls() if t.startswith("dead_")]


def test_model_list_errors():
    model = GcModel(_SEQ_LEN, 32, _BIN)
    with pytest.raises(ValueError, match="non-empty list of models"):
        pm.gtrack_create_from_model([], prefix="x_")
    with pytest.raises(ValueError, match="the same model was given twice"):
        pm.gtrack_create_from_model([model, model], prefix="x_")
    with pytest.raises(ValueError, match="same track_names"):
        pm.gtrack_create_from_model([model, GcModel(_SEQ_LEN, 32, _BIN, heads=("gc", "other"))],
                                    prefix="x_")
    with pytest.raises(ValueError, match="agree on seq_len"):
        pm.gtrack_create_from_model([model, GcModel(_SEQ_LEN, 16, _BIN)], prefix="x_")
    other = GcModel(_SEQ_LEN, 32, _BIN)
    other.batch_size = 16
    with pytest.raises(ValueError, match="batch_size"):
        pm.gtrack_create_from_model([model, other], prefix="x_")
    with pytest.raises(ValueError, match="gtrack_create_from_model: the model has no"):
        pm.gtrack_create_from_model([model, object()], prefix="x_")


def test_a_write_failing_after_the_last_chromosome_is_raised(monkeypatch):
    """Every worker has returned and the queue of scored chromosomes is full when the write fails."""
    def slow_failing_write(self, name, columns):
        time.sleep(1)
        raise OSError("the filer is full")

    monkeypatch.setattr(_TrackWriter, "_write_dense", slow_failing_write)
    caught = []

    def run():
        try:
            pm.gtrack_create_from_model(_models(2), prefix="full_")
        except OSError as exc:
            caught.append(exc)

    call = threading.Thread(target=run, daemon=True)
    call.start()
    call.join(timeout=60)
    assert not call.is_alive(), "the call hung"
    assert [str(e) for e in caught] == ["the filer is full"]
    _pymisha.pm_dbreload()
    assert not [t for t in pm.gtrack_ls() if t.startswith("full_")]


class _Interrupting(GcModel):
    """Once armed, interrupts the calling thread, as Ctrl-C would, and goes on scoring until
    ``release`` is set."""

    armed = False

    def score(self, codes):
        if self.armed:
            self.armed = False
            time.sleep(0.3)     # the calling thread is waiting on the workers by now
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            self.release.wait(timeout=60)
        return super().score(codes)


def _wait_until_free():
    deadline = time.monotonic() + 60
    while _model_score._BUSY and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _model_score._BUSY


def test_an_interrupt_while_a_model_starts_keeps_it_refused(monkeypatch):
    """The interrupt comes inside Thread.start(), after the thread has started."""
    held, release = threading.Event(), threading.Event()

    class Held(GcModel):
        armed = False

        def score(self, codes):
            if self.armed:
                self.armed = False
                held.set()
                release.wait(timeout=60)
            return super().score(codes)

    models = _probed([GcModel(_SEQ_LEN, 32, _BIN), Held(_SEQ_LEN, 32, _BIN)])
    models[1].armed = True
    _sharing(models)            # else the first may score every chromosome
    start = threading.Thread.start

    def interrupted(self):
        start(self)
        if self.name == "gtrack_create_from_model 1":
            assert held.wait(timeout=60)
            raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "start", interrupted)
    try:
        with pytest.raises(KeyboardInterrupt):
            pm.gtrack_create_from_model(models, prefix="intr_")
        with pytest.raises(ValueError, match="still scoring a chromosome for an interrupted call"):
            pm.gtrack_create_from_model(models[1], prefix="intr_")
    finally:
        release.set()
    _wait_until_free()
    _pymisha.pm_dbreload()
    assert not [t for t in pm.gtrack_ls() if t.startswith("intr_")]


def test_an_interrupt_stops_the_writer_and_refuses_the_models_until_they_end():
    if threading.current_thread() is not threading.main_thread() or \
            signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        pytest.skip("needs the main thread and Python's own SIGINT handler")
    models = _probed([GcModel(_SEQ_LEN, 32, _BIN), _Interrupting(_SEQ_LEN, 32, _BIN)])
    models[1].release = threading.Event()
    models[1].armed = True      # after the probe, which runs in this thread
    _sharing(models)
    try:
        with pytest.raises(KeyboardInterrupt):
            pm.gtrack_create_from_model(models, prefix="intr_")
        assert not [t for t in threading.enumerate()
                    if t.name == "gtrack_create_from_model write" and t.is_alive()]
        with pytest.raises(ValueError, match="still scoring a chromosome for an interrupted call"):
            pm.gtrack_create_from_model(models[1], prefix="intr_")
    finally:
        models[1].release.set()
    _wait_until_free()          # the models stop after the chromosome they are on
    _pymisha.pm_dbreload()
    assert not [t for t in pm.gtrack_ls() if t.startswith("intr_")]


def test_an_interrupt_while_the_last_writes_drain_waits_for_the_writer(monkeypatch):
    if threading.current_thread() is not threading.main_thread() or \
            signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        pytest.skip("needs the main thread and Python's own SIGINT handler")
    real, late, ended = _TrackWriter._write_dense, [], threading.Event()

    def write(self, name, columns):
        last = len(self._written) == 2      # the last chromosome: the worker has returned
        if last:
            time.sleep(0.3)
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            time.sleep(0.5)
        try:
            real(self, name, columns)
        except Exception as exc:
            late.append(exc)
            raise
        finally:
            if last:
                ended.set()

    monkeypatch.setattr(_TrackWriter, "_write_dense", write)
    with pytest.raises(KeyboardInterrupt):
        pm.gtrack_create_from_model(_models(1)[0], prefix="drain_")
    assert ended.is_set(), "the call returned while the last write still ran"
    assert not late
    _pymisha.pm_dbreload()
    assert not [t for t in pm.gtrack_ls() if t.startswith("drain_")]


def test_the_models_run_under_the_callers_torch_modes():
    torch = pytest.importorskip("torch")
    seen = set()

    class Seeing(GcModel):
        def score(self, codes):
            seen.add((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
            return super().score(codes)

    model = _probed([Seeing(_SEQ_LEN, 32, _BIN)])[0]
    seen.clear()
    with torch.inference_mode():
        tracks = pm.gtrack_create_from_model(model, prefix="mode_")
    for t in tracks:
        pm.gtrack_rm(t, force=True)
    _pymisha.pm_dbreload()
    assert seen == {(False, True)}


def test_one_model_runs_in_the_calling_thread():
    threads = set()

    class Where(GcModel):
        def score(self, codes):
            threads.add(threading.current_thread())
            return super().score(codes)

    tracks = pm.gtrack_create_from_model(Where(_SEQ_LEN, 32, _BIN), prefix="here_")
    for t in tracks:
        pm.gtrack_rm(t, force=True)
    _pymisha.pm_dbreload()
    assert threads == {threading.current_thread()}


def test_the_models_own_stride_is_the_default():
    model = GcModel(_SEQ_LEN, 32, _BIN, stride=512)
    tracks = pm.gtrack_create_from_model(model, prefix="own_")
    _pymisha.pm_dbreload()
    try:
        for head, track in zip(model.track_names, tracks, strict=True):
            want = _vtrack_values(model, head, None)    # gvtrack_create takes model.stride too
            got = pm.gextract(track, pm.gintervals_all(), iterator=_BIN)
            np.testing.assert_array_equal(got[track].to_numpy(), want["v"].to_numpy().astype(np.float32))
    finally:
        for t in tracks:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()
    with pytest.raises(ValueError, match="stride"):
        pm.gtrack_create_from_model([model, GcModel(_SEQ_LEN, 32, _BIN)], prefix="x_")


class _Recording(GcModel):
    """Records the windows of each batch, by their bases."""

    def __init__(self, batches, *args):
        super().__init__(*args)
        self.batches = batches

    def score(self, codes):
        self.batches.append(tuple(bytes(row) for row in np.asarray(codes)))
        return super().score(codes)


def test_several_models_get_the_batches_one_model_gets():
    for stride in (None, 256):
        one, many = [], []
        single = _probed([_Recording(one, _SEQ_LEN, 32, _BIN)])
        several = _sharing(_probed([_Recording(many, _SEQ_LEN, 32, _BIN) for _ in range(3)]))
        one.clear()     # the geometry probes
        many.clear()
        tracks = pm.gtrack_create_from_model(single, prefix="b1_", stride=stride, overwrite=True)
        tracks += pm.gtrack_create_from_model(several, prefix="b3_", stride=stride, overwrite=True)
        for t in tracks:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()
        assert len(one) > 3
        assert sorted(one) == sorted(many)


def test_chromosome_files_take_the_configured_umask():
    old = pm.CONFIG.get("permissions_umask")
    pm.CONFIG["permissions_umask"] = 0o077
    try:
        tracks = pm.gtrack_create_from_model(_models(2), prefix="mode_")
    finally:
        pm.CONFIG["permissions_umask"] = old
    _pymisha.pm_dbreload()
    try:
        for t in tracks:
            path = _pymisha.pm_track_path(t)
            modes = {f: os.stat(os.path.join(path, f)).st_mode & 0o777
                     for f in os.listdir(path) if not f.startswith(".")}
            assert modes and set(modes.values()) == {0o600}, modes
    finally:
        for t in tracks:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


def test_the_writer_refuses_writes_after_a_rollback():
    with pytest.raises(RuntimeError, match="boom"), pm.gtrack_writer("closed_", _BIN) as writer:
        raise RuntimeError("boom")
    with pytest.raises(RuntimeError, match="rolled back"):
        writer._write_dense("chr1", [np.zeros(1, dtype=np.float32)])


def _files(track):
    """The chromosome files of a track, as bytes."""
    path = _pymisha.pm_track_path(track)
    return {f: open(os.path.join(path, f), "rb").read() for f in sorted(os.listdir(path)) if f != ".attributes"}


def _reduced(name, model, head, binsize, **kw):
    """The model virtual track of a head extracted at the model's bin size, written at binsize
    by gtrack_writer."""
    pm.gvtrack_create("v", model, head=head, **kw)
    try:
        values = pm.gextract("v", pm.gintervals_all(), iterator=model.bin_size)
    finally:
        pm.gvtrack_rm("v")
    with pm.gtrack_writer(name, binsize) as writer:
        for chrom in pm.gintervals_all()["chrom"]:
            rows = values[values["chrom"] == chrom]
            writer.write(chrom, rows["start"].to_numpy(), rows["end"].to_numpy(), rows["v"].to_numpy())


@pytest.mark.parametrize("bin_size,bins,stride,offset,binsize,heads", [
    (32, 32, None, 0, 20, None),        # 20 bp tracks of a 32 bp model
    (32, 32, 512, 96, 20, ["idx"]),
    (32, 3, 64, 32, 7, None),
    (32, 32, None, 0, 1, ["gc"]),
    (32, 32, 256, 0, 128, None),
    (48, 32, None, 96, 100, None),      # a model bin cut by each chromosome end
    (32, 32, None, 64, 300, ["idx"]),   # a track bin cut by the end of chr1 and chr2
    (32, 32, 512, 0, 600_000, None),    # one bin per chromosome
])
def test_binsize_tracks_are_the_virtual_track_reduced(bin_size, bins, stride, offset, binsize, heads):
    model = GcModel(_SEQ_LEN, bins, bin_size)
    tracks = pm.gtrack_create_from_model(model, heads=heads, prefix="bs_", stride=stride, offset=offset,
                                         binsize=binsize)
    _pymisha.pm_dbreload()
    made = list(tracks)
    try:
        for head, track in zip(heads or model.track_names, tracks, strict=True):
            _reduced(f"ref_{head}", model, head, binsize, stride=stride, offset=offset)
            made.append(f"ref_{head}")
            _pymisha.pm_dbreload()
            assert pm.gtrack_info(track)["bin_size"] == binsize
            assert pm.gtrack_attr_get(track, "created.by") == f'gtrack_writer("{track}", binsize={binsize})'
            assert _files(track) == _files(f"ref_{head}")
    finally:
        for t in made:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


def test_binsize_values_across_the_offset_and_at_chromosome_ends():
    """A track bin holds the mean of its part that the model predicts, NaN where it has none."""
    model = GcModel(_SEQ_LEN, 32, 48)       # chr1 (500 kb) ends 32 bp into a model bin
    pm.gtrack_create_from_model(model, heads=["idx"], prefix="e20_", offset=96, binsize=20)
    pm.gtrack_create_from_model(model, heads=["idx"], prefix="e48_", offset=96)
    _pymisha.pm_dbreload()
    try:
        got = pm.gextract("e20_idx", pm.gintervals_all(), iterator=20)
        got = got[got["chrom"] == "chr1"]["e20_idx"].to_numpy()
        model_bins = pm.gextract("e48_idx", pm.gintervals_all(), iterator=48)
        bins = model_bins[model_bins["chrom"] == "chr1"]["e48_idx"].to_numpy()
        assert np.isnan(got[:4]).all()       # 0-80: before the offset
        assert got[4] == bins[2]             # 80-100: its 4 bp from 96 on
        assert got[7] == np.float32((4 * bins[2] + 16 * bins[3]) / 20)     # 140-160
        assert got[-2] == bins[-2]           # 499960-499980: its 8 bp before 499968
        assert np.isnan(got[-1])             # 499980-500000: past the last whole model bin
        assert np.isnan(bins[-1])
    finally:
        pm.gtrack_rm("e20_idx", force=True)
        pm.gtrack_rm("e48_idx", force=True)
        _pymisha.pm_dbreload()


def test_binsize_of_the_model_writes_what_the_default_writes():
    made = []
    try:
        made += pm.gtrack_create_from_model(_models(1)[0], prefix="d_", stride=512, offset=96)
        made += pm.gtrack_create_from_model(_models(1)[0], prefix="n_", stride=512, offset=96, binsize=_BIN)
        made += pm.gtrack_create_from_model(_models(1)[0], prefix="i_", stride=512, offset=96,
                                            binsize=np.int64(_BIN))
        _pymisha.pm_dbreload()
        for head in ("gc", "idx"):
            assert _files(f"d_{head}") == _files(f"n_{head}") == _files(f"i_{head}")
    finally:
        for t in made:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


def test_binsize_with_several_models():
    one = _models(1)[0]
    many = _sharing(_models(3))
    made = []
    try:
        made += pm.gtrack_create_from_model(one, prefix="one_", stride=512, offset=96, binsize=20)
        made += pm.gtrack_create_from_model(many, prefix="many_", stride=512, offset=96, binsize=20)
        _pymisha.pm_dbreload()
        for head in ("gc", "idx"):
            assert _files(f"one_{head}") == _files(f"many_{head}")
        assert sum(m.windows > 0 for m in many) > 1
    finally:
        for t in made:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


@pytest.mark.parametrize("bad", [0, -20, True, np.bool_(True), 20.0, "20", np.float64(20)])
def test_binsize_errors(bad):
    model = ProbedGcModel(_SEQ_LEN, 32, _BIN)
    with pytest.raises(ValueError, match=r"gtrack_create_from_model: binsize must be a positive integer, got "):
        pm.gtrack_create_from_model(model, prefix="x_", binsize=bad)
    assert model.calls == 0     # refused before the model is run
    assert not [t for t in pm.gtrack_ls() if t.startswith("x_")]


def _intervals(n=40):
    """Unsorted intervals of 1 to 4000 bp on chr1 and chr2, some overlapping, with one at each end of a
    chromosome and none on chrX."""
    rng = np.random.default_rng(60427)
    chrom = rng.choice(["chr1", "2"], n)        # "2": an alias of chr2
    size = np.where(chrom == "chr1", 500_000, 300_000)
    start = (rng.random(n) * (size - 4000)).astype(int)
    end = start + rng.integers(1, 4000, n)
    ends = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [0, 499_999, 299_990],
                         "end": [1, 500_000, 300_000]})
    return pd.concat([pd.DataFrame({"chrom": chrom, "start": start, "end": end}), ends], ignore_index=True)


def _column(track, binsize):
    return pm.gextract(track, pm.gintervals_all(), iterator=binsize).rename(columns={track: "v"})


def _overlapping(bins, iv):
    chrom = iv["chrom"].astype(str).str.removeprefix("chr")
    keep = np.zeros(len(bins), dtype=bool)
    for c, s, e in zip(chrom, iv["start"], iv["end"], strict=True):
        keep |= ((bins["chrom"].astype(str) == "chr" + c) & (bins["start"] < e) & (bins["end"] > s)).to_numpy()
    return keep


@pytest.mark.parametrize("bin_size,bins,stride,offset,binsize,n", [
    (32, 32, None, 0, None, 1), (32, 32, 512, 480, None, 3), (32, 3, 64, 32, None, 1), (32, 32, 512, 96, 20, 1),
    (32, 3, None, 0, 100, 2), (32, 32, 512, 0, 1000, 1),
    (96, 8, 192, 96, None, 1), (96, 8, None, 0, 70, 1)])    # bins of 96 bp: the last of chr1 is cut
def test_intervals_give_the_values_of_the_whole_genome_on_their_bins(bin_size, bins, stride, offset, binsize, n):
    """A track bin that overlaps an interval has the value of a run without intervals, any other is NaN;
    only the windows that give those bins are scored, with one model or several."""
    kw = {"stride": stride, "offset": offset, "binsize": binsize}
    iv = _intervals()
    out = binsize or bin_size
    whole = _probed([GcModel(_SEQ_LEN, bins, bin_size)])[0]
    some = _probed([GcModel(_SEQ_LEN, bins, bin_size) for _ in range(n)])
    made = pm.gtrack_create_from_model(whole, prefix="all_", **kw)
    made += pm.gtrack_create_from_model(some if n > 1 else some[0], prefix="iv_", intervals=iv, **kw)
    _pymisha.pm_dbreload()
    try:
        for head in ("gc", "idx"):
            want, got = _column(f"all_{head}", out), _column(f"iv_{head}", out)
            keep = _overlapping(want, iv)
            assert 0 < keep.sum() < len(keep)
            np.testing.assert_array_equal(got["v"].to_numpy(), np.where(keep, want["v"], np.nan))
        # the windows that meet a bin kept, of the grid of the whole genome
        span, scored = bins * bin_size, 0
        for c, size in (("chr1", 500_000), ("chr2", 300_000), ("chrX", 200_000)):
            last = size // bin_size * bin_size
            starts = np.arange(offset, last, stride or span)
            kept = want[keep & (want["chrom"] == c)]
            meets = np.zeros(len(starts), dtype=bool)
            for s in kept["start"]:
                meets |= (starts < s + out) & (np.minimum(starts + span, last) > s)
            scored += meets.sum()
        assert sum(m.windows for m in some) == scored < whole.windows
    finally:
        for t in made:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


def test_intervals_by_name_and_errors():
    model = GcModel(_SEQ_LEN, 32, _BIN)
    iv = pm.gintervals("2", [1000], [1200])
    pm.gintervals_save(iv, "gcfm_iv")
    try:
        for i, x in enumerate((iv, "gcfm_iv")):
            pm.gtrack_create_from_model(model, heads={"idx": f"by_{i}"}, intervals=x)
        _pymisha.pm_dbreload()
        a, b = _column("by_0", _BIN), _column("by_1", _BIN)
        assert a.equals(b)
        assert a.loc[~a["v"].isna(), "start"].tolist() == list(range(992, 1200, 32))
        with pytest.raises(ValueError, match="gtrack_create_from_model: intervals must be 1D"):
            pm.gtrack_create_from_model(model, prefix="x_", intervals=pm.gintervals_2d_all())
        with pytest.raises(ValueError, match="gtrack_create_from_model: intervals is empty"):
            pm.gtrack_create_from_model(model, prefix="x_", intervals=iv.iloc[:0])
        with pytest.raises(ValueError, match="'no_such_set' does not exist"):
            pm.gtrack_create_from_model(model, prefix="x_", intervals="no_such_set")
        with pytest.raises(Exception, match="exceeds chromosome boundaries"):
            pm.gtrack_create_from_model(model, prefix="x_", intervals=pd.DataFrame(
                {"chrom": ["chr1"], "start": [0], "end": [10**9]}))
        assert not pm.gtrack_ls("^x_")
    finally:
        pm.gintervals_rm("gcfm_iv", force=True)
        for t in ("by_0", "by_1"):
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


def test_intervals_without_a_whole_model_bin_are_nan():
    """The last bin of a chromosome, cut by its end, and the bins before the offset have no value."""
    model = GcModel(_SEQ_LEN, 8, 96)
    iv = pd.DataFrame({"chrom": ["chr2", "chr1"], "start": [0, 499_999], "end": [96, 500_000]})
    pm.gtrack_create_from_model(model, heads={"idx": "none"}, intervals=iv, offset=192)
    _pymisha.pm_dbreload()
    try:
        assert _column("none", 96)["v"].isna().all()
    finally:
        pm.gtrack_rm("none", force=True)
        _pymisha.pm_dbreload()


def test_heads_as_a_dict_name_the_tracks():
    model = GcModel(_SEQ_LEN, 32, _BIN)
    made = pm.gtrack_create_from_model(model, heads={"idx": "of_index", "gc": "of_gc"},
                                       attrs={"note": {"of_index": "i", "of_gc": "g"}})
    want = pm.gtrack_create_from_model(model, prefix="plain_")
    _pymisha.pm_dbreload()
    try:
        assert made == ["of_index", "of_gc"]
        assert [pm.gtrack_attr_get(t, "note") for t in made] == ["i", "g"]
        assert _column("of_index", _BIN).equals(_column("plain_idx", _BIN))
        assert _column("of_gc", _BIN).equals(_column("plain_gc", _BIN))
    finally:
        for t in made + want:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()
    for bad, msg in (({}, "non-empty list of distinct head names"), ({"nope": "t"}, "'nope' is not a head"),
                     ({"gc": ""}, "must map each head to the name of its track"),
                     ({"gc": None}, "must map each head to the name of its track"),
                     ({"gc": "t", "idx": "t"}, "two heads were given the track t")):
        with pytest.raises(ValueError, match=f"gtrack_create_from_model: .*{msg}"):
            pm.gtrack_create_from_model(model, heads=bad)
    for kw in ({"prefix": "p_"}, {"suffix": "_s"}):
        with pytest.raises(ValueError, match="prefix and suffix do not go with it"):
            pm.gtrack_create_from_model(model, heads={"gc": "t"}, **kw)


def test_model_columns_preserve_bits_across_tiles():
    dense = np.random.default_rng(60427).integers(0, 2**32, size=(4099, 37), dtype=np.uint32)
    for j, column in enumerate(_model_score._track_columns(dense.view(np.float32), 32, 32, len(dense) * 32)):
        assert column.flags.c_contiguous
        np.testing.assert_array_equal(column.view(np.uint32), dense[:, j])
    assert j == dense.shape[1] - 1


def test_batch_writer_reopens_columns_beyond_fd_budget(monkeypatch):
    import resource

    names = ["limit_a", "limit_b", "limit_c", "limit_d"]
    values = np.arange(5 * len(names), dtype=np.float32).reshape(5, -1)
    files = {}
    with pm.gtrack_writer(names, binsize=100000) as writer, monkeypatch.context() as m:
        m.setattr(resource, "getrlimit", lambda kind: (4, 4))
        writer._write_batch("chr1", _model_score._contiguous_columns(values[:2]), files, 0, True, False)
        assert len(files) == 2
        writer._write_batch("chr1", _model_score._contiguous_columns(values[2:]), files, 2, False, True)
        assert not files
    try:
        got = pm.gextract(names, pm.gintervals("chr1"), iterator=100000)
        np.testing.assert_array_equal(got[names].to_numpy(), values)
    finally:
        for name in names:
            pm.gtrack_rm(name, force=True)
        _pymisha.pm_dbreload()


class _BatchModel:
    seq_len, bin_size, batch_size = 4096, 32, 16
    track_names = ["first", "second"]

    def __init__(self):
        self.data = np.empty((self.batch_size, 2, 128), dtype=np.float32)
        self.calls = 0

    def score(self, codes):
        self.calls += 1
        self.data.fill(self.calls)
        self.data[:, 1, ::2] = -np.inf
        return self.data[:len(codes)].transpose(0, 2, 1)


def test_batch_writer_overlaps_score_and_promotes_suffix(monkeypatch):
    saved = threading.Event()
    original = _TrackWriter._write_batch
    model = _BatchModel()
    _model_vt.model_geometry(model, "probe")
    model.calls = 0

    def write(self, chrom, columns, files, start, first, last):
        original(self, chrom, columns, files, start, first, last)
        assert (chrom in self._written) == last
        if first and not last:
            saved.set()

    real = model.score

    def score(codes):
        out = real(codes)
        if model.calls == 2:
            assert saved.wait(10)
            return np.full(out.shape, 2**62 + 2**38 + 1, dtype=np.int64)
        if model.calls == 3:
            return out.astype(np.float64)
        return out

    monkeypatch.setattr(_TrackWriter, "_write_batch", write)
    monkeypatch.setattr(model, "score", score)
    names = pm.gtrack_create_from_model(model, prefix="batch_", offset=32)
    try:
        got = pm.gextract(names, pm.gintervals("chr1"), iterator=32)
        x = got[names[0]].to_numpy()
        assert np.isnan(x[0])
        assert (x[1:2049] == 1).all()
        assert (x[2049:4097] == np.float32(2**62)).all()
        assert (x[4097:6145] == 3).all()
        assert np.isnan(got[names[1]].to_numpy()[1:2049:2]).all()
    finally:
        for name in names:
            pm.gtrack_rm(name, force=True)
        _pymisha.pm_dbreload()


@pytest.mark.parametrize("arrays_first", [True, False])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_model_that_returns_both_arrays_and_tensors(device, arrays_first, monkeypatch):
    """Arrays and tensors in one run, in either order and whatever the tensor's device."""
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    model = _BatchModel()
    real = model.score
    monkeypatch.setattr(model, "score", lambda codes: (real(codes) if (model.calls >= 3) != arrays_first
                                                       else torch.as_tensor(real(codes)).to(device)))
    plain = _BatchModel()
    tag = f"{device}_{arrays_first}_".lower()
    names = pm.gtrack_create_from_model(model, prefix="mixed_" + tag)
    want = pm.gtrack_create_from_model(plain, prefix="plain_" + tag)
    try:
        assert model.calls > 4      # several batches of each kind
        for got, expected in zip(names, want, strict=True):
            iv = pm.gintervals_all()
            np.testing.assert_array_equal(pm.gextract(got, iv, iterator=32)[got].to_numpy(),
                                          pm.gextract(expected, iv, iterator=32)[expected].to_numpy())
    finally:
        for name in names + want:
            pm.gtrack_rm(name, force=True)
        _pymisha.pm_dbreload()


@pytest.mark.parametrize("fault", ["score", "write", "interrupt"])
def test_partial_chromosome_rolls_back(monkeypatch, fault):
    model = _BatchModel()
    _model_vt.model_geometry(model, "probe")
    model.calls = 0
    saved = threading.Event()
    original = _TrackWriter._write_batch
    handles = []
    stages = []

    def write(self, chrom, columns, files, start, first, last):
        if not first and fault == "write":
            raise OSError("partial write")
        original(self, chrom, columns, files, start, first, last)
        handles.extend(files.values())
        stages.extend(self._staging)
        assert chrom not in self._written
        saved.set()

    real = model.score

    def score(codes):
        if model.calls == 1 and fault != "write":
            assert saved.wait(10)
            if fault == "interrupt":
                raise KeyboardInterrupt
            raise OSError("partial score")
        return real(codes)

    monkeypatch.setattr(_TrackWriter, "_write_batch", write)
    monkeypatch.setattr(model, "score", score)
    with pytest.raises(KeyboardInterrupt if fault == "interrupt" else OSError):
        pm.gtrack_create_from_model(model, prefix="partial_")
    _pymisha.pm_dbreload()
    assert handles and all(f.closed for f in handles)
    assert all(not path.exists() for path in stages)
    assert not any(t.startswith("partial_") for t in pm.gtrack_ls())
