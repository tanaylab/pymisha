"""The bars of progress=True and of CONFIG['progress']: made at the first report that is not the
last of the call, so that a call that ends at once draws nothing."""

import os
import signal
import sys
import types

import _pymisha
import pytest

import pymisha as pm
from pymisha import _shared


class _Bars:
    """Stands in for the rich and tqdm packages; events: what was done with the bars."""

    def __init__(self):
        self.events = []
        self.on_start = lambda: None
        bars = self

        class Progress:
            def start(self):
                bars.events.append(("start",))
                bars.on_start()

            def add_task(self, desc, total=None):
                bars.events.append(("task", desc, total))
                return 7

            def update(self, task, **kw):
                assert task == 7
                bars.events.append(("update", *kw.items()))

            def stop(self):
                bars.events.append(("stop",))

        class Tqdm:
            def __init__(self, total=None, desc=None):
                self.total, self.n = total, 0
                bars.events += [("start",), ("task", desc, total)]

            def refresh(self):
                bars.events.append(("update", ("completed", self.n)))

            def close(self):
                bars.events.append(("stop",))

        self.modules = {"rich": types.ModuleType("rich"), "rich.progress": types.ModuleType("rich.progress"),
                        "tqdm": types.ModuleType("tqdm"), "tqdm.auto": types.ModuleType("tqdm.auto")}
        self.modules["rich.progress"].Progress = Progress
        self.modules["tqdm.auto"].tqdm = Tqdm

    def count(self, kind):
        return sum(e[0] == kind for e in self.events)


@pytest.fixture
def bars(monkeypatch):
    b = _Bars()
    for name, module in b.modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(pm.CONFIG, "progress", True)
    return b


@pytest.fixture(params=[False, True], ids=["one process", "processes"])
def processes(request, monkeypatch):
    for key, value in {"multitasking": request.param, "max_processes": 2, "min_scope4process": 0}.items():
        monkeypatch.setitem(pm.CONFIG, key, value)
    return request.param


@pytest.mark.parametrize("style", ["rich", "tqdm", "text"])
def test_a_call_that_ends_before_it_reports_draws_nothing(bars, processes, monkeypatch, capfd, style):
    # the bar was made, and drawn at 0% and 100%, for every call
    monkeypatch.setitem(pm.CONFIG, "progress_style", style)
    capfd.readouterr()
    pm.gextract("dense_track", pm.gintervals_all(), iterator=1000)
    pm.gsummary("dense_track", pm.gintervals_all())
    pm.gscreen("dense_track > 0.1", pm.gintervals_all(), progress=style)
    out, err = capfd.readouterr()
    assert bars.events == []
    assert "%" not in out + err


def _report_from_the_start(monkeypatch):
    """The scans and the processes report their progress every millisecond, not every 3 s."""
    monkeypatch.setattr(_shared, "_PROGRESS_INTERVAL_MS", 1)


@pytest.mark.parametrize("style", ["rich", "tqdm"])
def test_a_long_call_draws_its_bar_to_the_end(bars, processes, monkeypatch, style):
    _report_from_the_start(monkeypatch)
    monkeypatch.setitem(pm.CONFIG, "progress_style", style)
    pm.gvtrack_create("w", "dense_track", "stddev", sshift=-20000, eshift=20000)
    try:
        pm.gsummary("w", pm.gintervals_all(), iterator=10)
    finally:
        pm.gvtrack_rm("w")
    assert bars.count("start") == bars.count("stop") == 1
    assert bars.events[0] == ("start",) and bars.events[-1] == ("stop",)
    _, desc, total = bars.events[1]
    assert (desc, total) == ("gsummary", 100 if processes else 100_000)     # percent, or iterator intervals
    done = [dict(e[1:])["completed"] for e in bars.events if e[0] == "update" and "completed" in dict(e[1:])]
    assert done == sorted(done) and done[0] < total and done[-1] == total


def test_a_long_call_writes_its_text_to_the_end(processes, monkeypatch, capfd):
    _report_from_the_start(monkeypatch)
    pm.gvtrack_create("w", "dense_track", "stddev", sshift=-20000, eshift=20000)
    capfd.readouterr()
    try:
        pm.gsummary("w", pm.gintervals_all(), iterator=10, progress="text")
    finally:
        pm.gvtrack_rm("w")
    err = capfd.readouterr().err
    assert err.startswith("\rgsummary: ") and err.endswith("\rgsummary: 100%\n") and err.count("%") > 1


def test_the_reports_of_a_loop():
    # a call made of parts reports each: one part is reported once, at its end
    got = []

    def bar(total, desc, bar):
        got.append((total, desc))
        bar[:] = (lambda *a: got.append(a)), (lambda: got.append("closed"))

    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(_shared._PROGRESS_BARS, "text", bar)
        with _shared._progress_context("text", total=1, desc="d") as cb:
            cb(1, 1, 100)
        assert got == []
        with _shared._progress_context("text", total=2, desc="d") as cb:
            cb(1, 2, 50)
            cb(2, 2, 100)
        assert got == [(2, "d"), (1, 2, 50), (2, 2, 100), "closed"]
        got.clear()
        with _shared._progress_context("text", desc="d") as cb:     # the number of parts is not known
            cb(1, None, 0)
        assert got == [(None, "d"), (1, None, 0), "closed"]


def test_ctrl_c_closes_the_bar(bars, processes, monkeypatch):
    # a real SIGINT while the bar is drawn, and one while it is being made
    _report_from_the_start(monkeypatch)
    old = signal.signal(signal.SIGINT, signal.default_int_handler)
    pm.gvtrack_create("w", "dense_track", "stddev", sshift=-20000, eshift=20000)
    try:
        bars.on_start = lambda: os.kill(os.getpid(), signal.SIGINT)
        with pytest.raises(BaseException) as err:
            pm.gsummary("w", pm.gintervals_all(), iterator=10)
        assert isinstance(err.value, KeyboardInterrupt | _pymisha.error)
        assert bars.count("start") == bars.count("stop") == 1
        assert bars.events[-1] == ("stop",)
        bars.on_start = lambda: None
        bars.events.clear()
        with pytest.raises(KeyboardInterrupt), _shared._progress_context(True) as cb:
            cb(1, 3, 33)
            raise KeyboardInterrupt
        assert bars.events[-1] == ("stop",) and bars.count("stop") == 1
    finally:
        pm.gvtrack_rm("w")
        signal.signal(signal.SIGINT, old)


def test_a_bar_that_cannot_be_made_is_text(bars, monkeypatch, capfd):
    def fail():
        raise RuntimeError("no terminal")

    bars.on_start = fail
    with _shared._progress_context("rich", desc="d") as cb:
        cb(1, 2, 50)
        cb(2, 2, 100)
    assert bars.events == [("start",), ("stop",)]
    monkeypatch.setitem(sys.modules, "tqdm.auto", None)
    with _shared._progress_context("tqdm", desc="t") as cb:
        cb(1, 2, 50)
        cb(2, 2, 100)
    assert capfd.readouterr().err.endswith("\rd: 50%\rd: 100%\n\rt: 50%\rt: 100%\n")
