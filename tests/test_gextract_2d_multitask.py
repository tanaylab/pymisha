"""Pair splitting must preserve the serial iterator's order and scope IDs."""

import resource
import shutil

import _pymisha
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha._quadtree import write_2d_track_file
from pymisha.extract import _gextract_2d_single, _gextract_2d_vtrack_objects

RECTS = "pair_rects"
POINTS = "pair_points"
COLS = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
PAIRS = [("2", "2"), ("1", "2"), ("X", "X"), ("1", "1"), ("2", "1")]


@pytest.fixture
def scope(monkeypatch):
    for name, points in [(RECTS, False), (POINTS, True)]:
        path = TESTDB_ROOT / "tracks" / f"{name}.track"
        path.mkdir()
        for k, (a, b) in enumerate(PAIRS):
            if a == "X":  # no pair file
                continue
            sizes = {"1": 500000, "2": 300000}
            rows = [(x, x + 5, k + x) if points else (x, x, x + 80, x + 80, k + x)
                    for x in range(10, 1000, 100)]
            write_2d_track_file(str(path / f"{a}-{b}"), rows, (0, 0, sizes[a], sizes[b]), is_points=points)
    _pymisha.pm_dbreload()
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 0)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 3)
    try:
        # More than 16 shuffled rows exercise std::sort's unstable ties.
        yield pd.DataFrame([(a, i, i + 200, b, 0, 1000)
                            for i in range(800, -1, -200) for a, b in PAIRS], columns=COLS)
    finally:
        pm.gvtrack_clear()
        for name in (RECTS, POINTS):
            shutil.rmtree(TESTDB_ROOT / "tracks" / f"{name}.track")
        _pymisha.pm_dbreload()


def compare(monkeypatch, run, *, forks=True):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    expected = run()
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    # Reaped children contribute their page faults, as in test_multitask_kids.
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt
    actual = run()
    assert (resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt > before) == forks
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    else:
        assert actual == expected


@pytest.mark.parametrize("iterator", [None, RECTS, POINTS, (100, 100), "intervals", "grid"])
@pytest.mark.parametrize("band", [None, (-45, 75)])
def test_scanner(scope, monkeypatch, iterator, band):
    if iterator == "intervals":
        iterator = scope.copy()
        iterator["end1"] += 50  # overlapping iterator rectangles
    elif iterator == "grid":
        centers = pd.DataFrame([(c, x, x + 1) for c in ("1", "2", "X") for x in (100, 500)],
                               columns=["chrom", "start", "end"])
        iterator = pm.giterator_cartesian_grid(centers, [-100, 100], stream=True)
    pm.gvtrack_create("pair_count", RECTS, func="size")
    compare(monkeypatch, lambda: pm.gextract([RECTS, "pair_count"], scope, iterator=iterator,
                                            band=band, colnames=["score", "count"]))


def test_compound(scope, monkeypatch):
    pm.gvtrack_create("pair_max", POINTS, func="max")
    compare(monkeypatch, lambda: pm.gextract("pair_max + pair_rects", scope, iterator=POINTS))


def test_overlapping_scope(scope, monkeypatch):
    scope.loc[5, "end1"] += 50
    for enabled in (False, True):
        monkeypatch.setitem(pm.CONFIG, "multitasking", enabled)
        with pytest.raises(RuntimeError, match="overlap"):
            pm.gextract(POINTS, scope)
    compare(monkeypatch, lambda: _gextract_2d_single(POINTS, "v", scope, None))


def test_empty(scope, monkeypatch):
    scope["start2"] += 2000
    scope["end2"] += 2000
    compare(monkeypatch, lambda: pm.gextract(RECTS, scope))


@pytest.mark.parametrize("track", [RECTS, POINTS])
def test_object_queries(scope, monkeypatch, track):
    compare(monkeypatch, lambda: _gextract_2d_single(track, "v", scope, None))
    compare(monkeypatch, lambda: _gextract_2d_vtrack_objects(track, "v", scope, None, "first"))


def test_file(scope, tmp_path, monkeypatch):
    def run():
        path = tmp_path / "out.tsv"
        pm.gextract(POINTS, scope, iterator=RECTS, file=str(path))
        return path.read_bytes()

    # Two batches of three and two pairs, respectively.
    compare(monkeypatch, run, forks=True)


def test_set(scope, monkeypatch):
    def run():
        name = "pair_result"
        try:
            pm.gextract(POINTS, scope, iterator=RECTS, intervals_set_out=name)
            return pm.gintervals_load(name)
        finally:
            if pm.gintervals_exists(name):
                pm.gintervals_rm(name, force=True)

    compare(monkeypatch, run)


def test_small_scope_and_single_pair(scope, monkeypatch):
    compare(monkeypatch, lambda: pm.gextract(RECTS, scope.iloc[::5]), forks=False)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 1)
    compare(monkeypatch, lambda: pm.gextract(RECTS, scope), forks=False)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 3)
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 10000)
    compare(monkeypatch, lambda: pm.gextract(RECTS, scope, iterator=(100, 100)), forks=False)


def test_sample(scope, monkeypatch):
    pm.gvtrack_create("pair_sample", RECTS, func="sample")

    def run():
        np.random.seed(60427)
        return pm.gextract("pair_sample", scope, iterator=(200, 200))

    compare(monkeypatch, run, forks=False)
