"""gtrack_create_from_model: all heads of a model as Dense tracks, in one pass over the genome."""
import os
import shutil
import signal
import threading
import time

import numpy as np
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel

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


def _vtrack_values(model, head, stride):
    pm.gvtrack_create("v", model, head=head, stride=stride)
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
    return _probed([GcModel(_SEQ_LEN, bins, _BIN) for _ in range(n)])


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
    """Once armed, interrupts the calling thread, as Ctrl-C would, and goes on scoring."""

    armed = False

    def score(self, codes):
        if self.armed:
            self.armed = False
            time.sleep(0.3)     # the calling thread is waiting on the workers by now
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            time.sleep(1)       # still scoring when the call returns
        return super().score(codes)


def test_an_interrupt_stops_the_writer_and_refuses_the_models_until_they_end():
    if threading.current_thread() is not threading.main_thread() or \
            signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        pytest.skip("needs the main thread and Python's own SIGINT handler")
    models = _probed([GcModel(_SEQ_LEN, 32, _BIN), _Interrupting(_SEQ_LEN, 32, _BIN)])
    models[1].armed = True      # after the probe, which runs in this thread
    _sharing(models)
    with pytest.raises(KeyboardInterrupt):
        pm.gtrack_create_from_model(models, prefix="intr_")
    assert not [t for t in threading.enumerate()
                if t.name == "gtrack_create_from_model write" and t.is_alive()]
    with pytest.raises(ValueError, match="still scoring a chromosome for an interrupted call"):
        pm.gtrack_create_from_model(models[1], prefix="intr_")
    deadline = time.monotonic() + 60       # the models stop after the chromosome they are on
    while _model_score._BUSY and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _model_score._BUSY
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
