"""Scans over the objects of a 2D track: the rows a part at a time (_scan_2d_parts, which
gquantiles, gsummary, gcis_decay and gextract(file=) use), the memory they need, the values taken
from the iterated objects, the part of the tree a scattered scope reads, and the read-ahead of the
chunks of a tree."""

import io
import os
import shutil
import struct
import subprocess
import sys

import _pymisha
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha import extract
from pymisha._quadtree import write_2d_track_file

COLS = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
SIZE = 500000   # chr1
BANDS = [None, (-60000, 20000), (-3, 1500)]


@pytest.fixture(autouse=True)
def one_process(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)


def make_track(name, pairs, is_points):
    """A track from {pair file: (objects, arena)}."""
    path = TESTDB_ROOT / "tracks" / f"{name}.track"
    path.mkdir()
    for pair, (objs, arena) in pairs.items():
        write_2d_track_file(str(path / pair), objs, arena, is_points=is_points)
    _pymisha.pm_dbreload()
    return path


@pytest.fixture(scope="module")
def tracks():
    """scan_points: points of chr1-chr1 and chr1-chr2, some of them NaN, -0 or infinite. scan_rects:
    rectangles of a jittered grid. scan_dups: points and rectangles are not disjoint."""
    rng = np.random.default_rng(60427)
    names = ["scan_points", "scan_rects", "scan_dup_points", "scan_dup_rects"]
    try:
        special = [np.nan, -0.0, np.inf, -np.inf]

        def points(n, s2):
            x, y = rng.integers(0, SIZE, n), rng.integers(0, s2, n)
            if s2 == SIZE:      # some near the diagonal
                y[::4] = np.clip(x[::4] - rng.integers(-3, 2000, len(y[::4])), 0, SIZE - 1)
            xy = {(int(a), int(b)) for a, b in zip(x, y, strict=True)}
            return [(x, y, special[k % 40] if k % 40 < 4 else float(rng.normal()))
                    for k, (x, y) in enumerate(sorted(xy))]

        make_track(names[0], {"chr1-chr1": (points(6000, SIZE), (0, 0, SIZE, SIZE)),
                              "chr1-chr2": (points(1500, 300000), (0, 0, SIZE, 300000))}, True)
        step = 7000
        rects = []
        for x in range(0, SIZE - step, step):
            for y in range(0, SIZE - step, step):
                a, b, c, d = (int(v) for v in rng.integers(0, 3000, 4))
                k = len(rects) % 40
                rects.append((x + a, y + b, x + step - c, y + step - d, special[k] if k < 4 else float(rng.normal())))
        make_track(names[1], {"chr1-chr1": (rects, (0, 0, SIZE, SIZE))}, False)
        pts = points(300, SIZE)
        make_track(names[2], {"chr1-chr1": (pts + pts[::3], (0, 0, SIZE, SIZE))}, True)
        make_track(names[3], {"chr1-chr1": (rects + [(a + 500, b + 500, c + 500, d + 500, 1.5)
                                                     for a, b, c, d, _ in rects[::7]], (0, 0, SIZE, SIZE))}, False)
        yield names
    finally:
        for name in names:
            shutil.rmtree(TESTDB_ROOT / "tracks" / f"{name}.track", ignore_errors=True)
        _pymisha.pm_dbreload()


def scopes():
    whole = pd.DataFrame([("chr1", 0, SIZE, "chr1", 0, SIZE)], columns=COLS)
    some = pd.DataFrame([("chr1", 100000, 160001, "chr1", 90000, 200000), ("chr1", 0, 90000, "chr2", 0, 300000),
                         ("chr1", 300000, 303000, "chr1", 10000, 450000)], columns=COLS)
    return {"whole": whole, "some": some}


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")     # sums of inf and -inf
@pytest.mark.parametrize("scope", ["whole", "some"])
@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("track", ["scan_points", "scan_rects"])
def test_parts_are_the_rows_of_gextract(tracks, track, band, scope, monkeypatch, tmp_path):
    df = scopes()[scope]
    expected = pm.gextract(track, df, band=band)
    pm.gvtrack_create("scan_v", "scan_points" if track == "scan_rects" else "scan_rects", "weighted.sum")
    try:
        both = pm.gextract([track, "scan_v"], df, iterator=track, band=band)
        monkeypatch.setitem(pm.CONFIG, "eval_buf_size", 70)
        monkeypatch.setattr(extract, "_SCAN_2D_PART_ROWS", 200)
        parts = [extract._scanner_2d_frame(p, [track, "scan_v"])
                 for p in extract._scan_2d_parts([track, "scan_v"], df, track, band=band)]
        assert all(len(p) == 210 for p in parts[:-1])
        pd.testing.assert_frame_equal(pd.concat(parts, ignore_index=True), both, check_exact=True)
        parts = list(extract._scan_2d_parts([track], df, track, band=band, values=False))
        coords = pd.concat([extract._scanner_2d_frame(p, []) for p in parts], ignore_index=True)
        pd.testing.assert_frame_equal(coords, both.drop(columns=[track, "scan_v"]), check_exact=True)
    finally:
        pm.gvtrack_rm("scan_v")

    # the functions that read the parts
    v = expected[track].to_numpy()
    finite = v[~np.isnan(v)]
    pct = [0, 0.1, 0.5, 0.77, 1]
    monkeypatch.setattr(extract, "_scan_2d_parts", lambda *a, **k: None)
    monkeypatch.setattr(pm.summary, "_scan_2d_parts", lambda *a, **k: None)
    src, domain = pm.gintervals("chr1", 0, 400000), pm.gintervals(["chr1", "chr1"], [0, 200000], [200000, 450000])
    breaks = [0, 100, 10000, 100000, 500000]

    def results(out):
        pm.gextract(track, df, band=band, file=str(out))
        return [pm.gquantiles(track, pct, df, band=band), pm.gsummary(track, df, band=band),
                pd.DataFrame(np.asarray(pm.gcis_decay(track, breaks, src, domain, df, band=band)))], out.read_bytes()

    whole = results(tmp_path / "whole.tsv")
    monkeypatch.undo()
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    monkeypatch.setitem(pm.CONFIG, "eval_buf_size", 70)
    monkeypatch.setattr(extract, "_SCAN_2D_PART_ROWS", 200)
    parts = results(tmp_path / "parts.tsv")
    for a, b in zip(parts[0], whole[0], strict=True):
        (pd.testing.assert_series_equal if isinstance(a, pd.Series) else pd.testing.assert_frame_equal)(
            a, b, check_exact=True)
    assert parts[1] == whole[1] and parts[1].count(b"\n") == len(expected) + 1
    assert parts[0][1]["NaN intervals"] == len(v) - len(finite) > 0
    assert parts[0][0].iloc[0] == finite.min() and parts[0][0].iloc[-1] == finite.max()


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("scope", ["whole", "some"])
@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("track", ["scan_points", "scan_rects"])
def test_expressions_are_evaluated_a_part_at_a_time(tracks, track, band, scope, monkeypatch, tmp_path):
    """Row-wise expressions of 2D tracks over the objects of one of them, and the functions that
    reduce them (gdist, gscreen, gpartition, glookup, gextract(file=)), give in parts what they
    give from the rows of the whole scope."""
    df = scopes()[scope]
    other = "scan_points" if track == "scan_rects" else "scan_rects"
    exprs = [f"{track} * 2 + 1", f"np.where({track} > 0, {other}, -{track})", f"{track} > 0.3"]
    breaks, breaks2 = [-3, -1, 0, 0.5, 1, 4], [-2, 0, 2]
    table = np.arange(10.0).reshape(5, 2)

    def results(out):
        pm.gextract(exprs, df, iterator=track, band=band, colnames=["a", "b", "c"], file=str(out))
        return [pm.gdist(exprs[0], breaks, intervals=df, band=band),
                pm.gdist(exprs[0], breaks, exprs[1], breaks2, intervals=df, iterator=track, band=band,
                         include_lowest=True),
                pm.gscreen(exprs[2], df, band=band),
                pm.gscreen(f"({track} > 0.3) & ({other} < 0)", df, iterator=track, band=band),
                pm.gscreen(f"{track} > np.inf", df, band=band),
                pm.gpartition(track, breaks, df, band=band),
                pm.gpartition(exprs[0], breaks, df, band=band, include_lowest=True),
                pm.gpartition(track, [1e8, 1e9], df, band=band),
                pm.glookup(table, exprs[0], breaks, exprs[1], breaks2, intervals=df, iterator=track, band=band),
                pm.glookup(table[:, 0], track, breaks, intervals=df, band=band, force_binning=False),
                ], out.read_bytes()

    for module in (extract, pm.summary, pm.lookup):
        monkeypatch.setattr(module, "_scan_2d_parts", lambda *a, **k: None)
    whole = results(tmp_path / "whole.tsv")
    monkeypatch.undo()
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    monkeypatch.setitem(pm.CONFIG, "eval_buf_size", 70)
    monkeypatch.setattr(extract, "_SCAN_2D_PART_ROWS", 200)
    rows = pm.gextract(exprs, df, iterator=track, band=band, colnames=["a", "b", "c"])
    scan = list(extract._scan_2d_parts(exprs, df, track, ["a", "b", "c"], band))
    assert len(scan) == -(-len(rows) // 210) and all(len(p["a"]) == 210 for p in scan[:-1])
    pd.testing.assert_frame_equal(
        pd.concat([extract._scanner_2d_frame(p, ["a", "b", "c"]) for p in scan], ignore_index=True), rows,
        check_exact=True)
    parts = results(tmp_path / "parts.tsv")
    assert parts[1] == whole[1] and parts[1].count(b"\n") == len(rows) + 1
    for a, b in zip(parts[0], whole[0], strict=True):
        if a is None or b is None:
            assert a is None and b is None
        elif isinstance(a, pd.DataFrame):
            pd.testing.assert_frame_equal(a, b, check_exact=True)
            assert [type(a[c].array) for c in a.columns] == [type(b[c].array) for c in b.columns]
        else:
            assert a.dtype == b.dtype and np.array_equal(a, b)
    assert len(parts[0][2]) and len(parts[0][5]) and len(parts[0][8]) == len(rows) and parts[0][0].sum() > 0
    assert parts[0][4] is None and parts[0][7] is None
    with pytest.raises(pm.error, match="does not produce a logical result"):
        pm.gscreen(exprs[0], df, band=band)


def test_what_is_not_read_in_parts(tracks, monkeypatch):
    df = scopes()["some"]
    # an expression whose value for a row depends on the other rows, or that numpy evaluates for
    # an array of one row only
    assert extract._scan_2d_parts(["scan_points - np.mean(scan_points)"], df) is None
    assert extract._scan_2d_parts(["np.cumsum(scan_points)"], df) is None
    assert extract._scan_2d_parts(["float(scan_points)"], df) is None
    assert extract._scan_2d_parts(["scan_points + scan_rects"], df) is None     # no track to iterate
    assert extract._scan_2d_parts(["scan_points * 2"], df) is not None
    assert extract._scan_2d_parts(["scan_points"], df, (1000, 1000)) is None
    assert extract._scan_2d_parts(["scan_points"], df, df) is None
    pm.gvtrack_create("scan_v", "scan_points", "sample")
    pm.gvtrack_create("scan_o", "scan_rects", "max")
    try:
        assert extract._scan_2d_parts(["scan_v"], df) is None       # draws one random stream
        # two chromosome pairs: in several processes unless the values come with the objects
        assert extract._scan_2d_parts(["scan_o"], df, "scan_points") is not None
        monkeypatch.setitem(pm.CONFIG, "multitasking", True)
        monkeypatch.setitem(pm.CONFIG, "max_processes", 2)
        monkeypatch.setattr(extract, "_effective_max_procs", lambda config: 2)
        assert extract._scan_2d_parts(["scan_o"], df, "scan_points") is None
        assert extract._scan_2d_parts(["scan_points"], df) is not None
    finally:
        pm.gvtrack_rm("scan_v")
        pm.gvtrack_rm("scan_o")


@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("track", ["scan_points", "scan_rects", "scan_dup_points", "scan_dup_rects"])
def test_values_of_the_iterated_objects(tracks, track, band):
    """The statistics of the iterated track itself are taken from its objects: they are those a
    query over the same rectangles gives, also where objects of the track overlap."""
    df = scopes()["whole"].assign(end1=430001, start2=70001)
    funcs = ["avg", "weighted.sum", "area", "min", "max"]
    names = [f"scan_{f.replace('.', '_')}" for f in funcs]
    for name, func in zip(names, funcs, strict=True):
        pm.gvtrack_create(name, track, func)
    try:
        rows = pm.gextract([track, *names], df, iterator=track, band=band)
        assert len(rows) > 0
        ids = pd.Series(range(3), index=["chr1", "chr2", "chrX"])
        cells = {c: rows[c].map(ids).to_numpy(dtype=np.int32) if c.startswith("chrom") else rows[c].to_numpy()
                 for c in COLS}
        for name, func in zip([track, *names], ["avg", *funcs], strict=True):
            queried = _pymisha.pm_test_2d_scanner(track, cells, func, band)
            assert rows[name].to_numpy().tobytes() == queried.tobytes(), func
    finally:
        for name in names:
            pm.gvtrack_rm(name)


@pytest.mark.parametrize("shifts", [(0, 0, 0, 0), (-3000, 2000, 1000, 5000), (5000, -9000, 0, 0)])
@pytest.mark.parametrize("band", BANDS)
@pytest.mark.parametrize("track", ["scan_points", "scan_dup_points"])
def test_exists_and_size_of_points_are_counts_of_points(tracks, track, band, shifts):
    """exists and size of a points track, which are read from the statistics of its tree, count
    the points of each cell: NaN ones and points at one position too, shifted cells as they are
    (not cut at the chromosome ends), and under a band the points inside it."""
    whole = scopes()["whole"]
    pts = pm.gextract(track, whole)
    x, y = pts["start1"].to_numpy(), pts["start2"].to_numpy()
    if band is not None:
        inside = (x - y >= band[0]) & (x - y < band[1])
        x, y = x[inside], y[inside]
    pm.gvtrack_create("scan_n", track, "size")
    pm.gvtrack_create("scan_e", track, "exists")
    pm.gvtrack_create("scan_a", track, "area")
    try:
        for name in ("scan_n", "scan_e"):
            pm.gvtrack_iterator_2d(name, sshift1=shifts[0], eshift1=shifts[1], sshift2=shifts[2], eshift2=shifts[3])
        cells = pm.gextract(["scan_n", "scan_e", "scan_a"], whole, iterator=(7000, 9000), band=band)
    finally:
        for name in ("scan_n", "scan_e", "scan_a"):
            pm.gvtrack_rm(name)
    x1, x2 = cells["start1"].to_numpy() + shifts[0], cells["end1"].to_numpy() + shifts[1]
    y1, y2 = cells["start2"].to_numpy() + shifts[2], cells["end2"].to_numpy() + shifts[3]
    expected = ((x[None, :] >= x1[:, None]) & (x[None, :] < x2[:, None])
                & (y[None, :] >= y1[:, None]) & (y[None, :] < y2[:, None])).sum(axis=1)
    assert np.array_equal(cells["scan_n"].to_numpy(), expected.astype(float))
    assert np.array_equal(cells["scan_e"].to_numpy(), (expected > 0).astype(float))
    if shifts == (0, 0, 0, 0):
        assert expected.sum() == len(x) > 50 and np.array_equal(cells["scan_a"].to_numpy(), expected.astype(float))
    elif shifts[0] < 0:
        assert expected.max() > 1
    else:
        assert not expected.any()      # the shifts leave no cell


def corrupt_kid(path, quad):
    """Points the first kid of a quad of the root out of the file. The quads: NW, NE, SE, SW."""
    data = bytearray(path.read_bytes())
    root = struct.unpack_from("<q", data, 12)[0]
    node = root + struct.unpack_from("<q", data, root + 8)[0]
    kid = struct.unpack_from("<4q", data, node + 72)[quad]
    at = root + kid if kid >= 0 else -kid + struct.unpack_from("<q", data, -kid + 8)[0]
    assert data[at] == 0    # not a leaf
    struct.pack_into("<q", data, at + 72, len(data) + 1000000)
    path.write_bytes(bytes(data))


@pytest.mark.parametrize("is_points", [True, False])
def test_reads_only_the_leaves_that_the_intervals_reach(is_points):
    """Of a scope of two far intervals only the leaves around each are read, not the box of both."""
    objs = [(x, y, float(x % 7)) if is_points else (x, y, x + 100, y + 100, float(x % 7))
            for x in range(1000, SIZE, 9000) for y in range(1000, SIZE, 9000)]
    path = make_track("scan_corrupt", {"chr1-chr1": (objs, (0, 0, SIZE, SIZE))}, is_points)
    try:
        scope = pd.DataFrame([("chr1", 20000, 90000, "chr1", 30000, 110000),
                              ("chr1", 400000, 450000, "chr1", 410000, 470000)], columns=COLS)
        intact = pm.gextract("scan_corrupt", scope)
        assert set(intact["intervalID"]) == {1, 2}
        corrupt_kid(path / "chr1-chr1", 0)
        corrupt_kid(path / "chr1-chr1", 2)
        pd.testing.assert_frame_equal(pm.gextract("scan_corrupt", scope), intact, check_exact=True)
        with pytest.raises(Exception, match="corrupt"):
            pm.gextract("scan_corrupt", scope.assign(end2=450000).iloc[:1])
    finally:
        shutil.rmtree(path)
        _pymisha.pm_dbreload()


def test_overlapping_scope_is_an_error_only_around_objects(tracks):
    far = pd.DataFrame([("chr1", 0, 10, "chr1", 499980, 499990), ("chr1", 5, 12, "chr1", 499985, 499995)],
                       columns=COLS)
    assert pm.gextract("scan_rects", far) is None
    over = pd.DataFrame([("chr1", 0, 90000, "chr1", 0, 90000), ("chr1", 50000, 120000, "chr1", 50000, 90000)],
                        columns=COLS)
    with pytest.raises(Exception, match="overlap"):
        pm.gextract("scan_rects", over)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_memory_does_not_grow_with_the_pair():
    """The peak heap of gquantiles, gcis_decay and gextract(file=) over 1.2 million points: under
    the 40 bytes a point that holding the objects or their coordinates takes."""
    n = 1_200_000
    rng = np.random.default_rng(60427)
    cells = np.unique(rng.integers(0, SIZE * SIZE, n))
    x, y = cells // SIZE, cells % SIZE
    pm.gtrack_2d_create("scan_big", "", pd.DataFrame({"chrom1": "chr1", "start1": x, "end1": x + 1, "chrom2": "chr1",
                                                      "start2": y, "end2": y + 1}), rng.random(len(cells)))
    code = f"""
import os, threading, time
import numpy as np, pandas as pd, pymisha as pm
from pymisha import extract
pm.gdb_init({str(TESTDB_ROOT)!r})
pm.CONFIG["multitasking"] = False
extract._SCAN_2D_PART_ROWS = 50000
scope = pm.gintervals_2d("chr1", 0, -1, "chr1", 0, -1)
small = pm.gintervals_2d("chr1", 0, 9000, "chr1", 0, -1)
def heap():
    return int(next(l for l in open("/proc/self/status") if l.startswith("RssAnon")).split()[1]) / 1024
def run(s):
    pm.gcis_decay("scan_big", [0, 1000, 500000], pm.gintervals("chr1"), pm.gintervals("chr1"), s)
    pm.gextract("scan_big", s, file=os.devnull)
    pm.gquantiles("scan_big", 0.5, s)
run(small)
base, peak, stop = heap(), [0], [False]
def watch():
    while not stop[0]:
        peak[0] = max(peak[0], heap())
        time.sleep(0.001)
t = threading.Thread(target=watch); t.start()
run(scope)
stop[0] = True; t.join()
print("MB", peak[0] - base)
"""
    try:
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env={**os.environ, "OMP_NUM_THREADS": "1"}, check=True).stdout
        assert float(out.split("MB")[-1]) < 40 * n / 2**20
    finally:
        pm.gtrack_rm("scan_big", force=True)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="counted on Linux only")
def test_read_ahead_of_chunks(monkeypatch):
    """A query asks for the chunks it enters, not for the file; a scan of the pair for all of it."""
    monkeypatch.delenv("PYMISHA_DISABLE_READAHEAD", raising=False)
    n = 400_000
    rng = np.random.default_rng(60427)
    cells = np.unique(rng.integers(0, SIZE * SIZE, n))
    x, y = cells // SIZE, cells % SIZE
    pm.gtrack_2d_create("scan_chunks", "", pd.DataFrame({"chrom1": "chr1", "start1": x, "end1": x + 1,
                                                         "chrom2": "chr1", "start2": y, "end2": y + 1}),
                        rng.random(len(cells)))
    pm.gvtrack_create("scan_v", "scan_chunks", "avg")
    try:
        size = (TESTDB_ROOT / "tracks" / "scan_chunks.track" / "chr1-chr1").stat().st_size
        cell = pd.DataFrame([("chr1", 200100, 200200, "chr1", 100100, 100200)], columns=COLS)
        whole = scopes()["whole"]

        def asked(f):
            _pymisha.pm_readahead_stats(1)
            f()
            return _pymisha.pm_readahead_stats(1)[1]

        for f in (lambda: pm.gextract("scan_chunks", cell), lambda: pm.gextract("scan_v", cell, iterator=cell)):
            assert 0 < asked(f) < min(3 * 2**20, size / 3)
        assert 0.95 * size < asked(lambda: pm.gsummary("scan_chunks", whole)) <= size + 2**14
        monkeypatch.setenv("PYMISHA_DISABLE_READAHEAD", "1")
        assert asked(lambda: pm.gextract("scan_chunks", cell)) == 0
    finally:
        pm.gvtrack_rm("scan_v")
        pm.gtrack_rm("scan_chunks", force=True)


def test_tsv_rows_are_those_of_to_csv():
    rng = np.random.default_rng(60427)
    n = 5000
    v = rng.normal(size=n) * 10.0 ** rng.integers(-30, 30, n)
    for k, x in enumerate([np.nan, np.inf, -np.inf, -0.0, 0.0, 1e15, 999999999999999.0, -1e15, 123456789012345680.0,
                           float(np.float32(0.1))]):
        v[k::50] = x
    chrom = np.array(["chr1", "chr2", "hé1"], dtype=object)[rng.integers(0, 3, n)]
    start = rng.integers(-2**62, 2**62, n)
    frames = [pd.DataFrame({"chrom": chrom, "start": start, "v": v}),
              pd.DataFrame({"chrom": pd.Categorical(chrom), "start": start, 'a\t"b"': v}),
              pd.DataFrame({"chrom": chrom, "v": v > 0}),
              pd.DataFrame({"chrom": chrom, "v": v.astype(np.float32)}),
              pd.DataFrame({"chrom": ['a"b', "c"], "v": [1.0, 2.0]}),
              pd.DataFrame({"chrom": ["a", None], "v": [1.0, 2.0]}),
              pd.DataFrame({"chrom": ["", "b"], "v": [1.0, np.nan]}),
              pd.DataFrame({"v": [1.0, np.nan]})]
    for df in frames:
        for header in (True, False):
            ours, pandas = io.StringIO(newline=""), io.StringIO(newline="")
            extract._write_tsv_rows(df, ours, header)
            df.to_csv(pandas, sep="\t", index=False, header=header, float_format="%.15g", na_rep="nan")
            assert ours.getvalue() == pandas.getvalue()


@pytest.mark.parametrize("call", ["gscreen", "gpartition", "glookup"])
def test_the_rows_kept_of_the_parts_are_checked_against_the_memory(monkeypatch, call):
    # the arrays they are kept in grow part by part: without the check a call too large for the
    # job's memory limit is killed, not refused
    scope = pm.gintervals_2d_all()
    run = {"gscreen": lambda: pm.gscreen("rects_track * 2 > 0", scope),
           "gpartition": lambda: pm.gpartition("rects_track", [-1e9, 0, 1e9], scope),
           "glookup": lambda: pm.glookup(np.arange(2.0), "rects_track", [-1e9, 0, 1e9], intervals=scope)}[call]
    asked = []
    monkeypatch.setattr(extract._shared, "_check_memory", lambda what, n, size, *a, **kw: asked.append(n * size))
    rows = len(run())
    assert rows and sum(asked) >= rows * (2 * 4 + 4 * 8)    # two chromosome ids and four coordinates, at least

    def refuse(*args, **kwargs):
        raise MemoryError("over the limit")
    monkeypatch.setattr(extract._shared, "_check_memory", refuse)
    with pytest.raises(MemoryError, match="over the limit"):
        run()
