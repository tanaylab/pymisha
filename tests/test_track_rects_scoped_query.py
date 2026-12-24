"""A 2D track used as the iterator reads, in each chromosome pair, only the part of the track the
scope of the pair reaches (PMTrackExpressionTrackRectsIterator::pair_objects). The rows, their
order and their values must be those of a query over the whole pair, which
_pymisha.pm_test_track_rects_whole_pair(True) restores for the comparison.

Tracks: rectangles and points written by pymisha and by R misha (tests/fixtures/r_2d_tracks,
made by make.R there), in one quad tree per pair or in subtrees (a small max_data_size), in
per-pair files and indexed.
"""

import contextlib
import resource
import shutil
import struct
from pathlib import Path

import _pymisha
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
from pymisha._quadtree import write_2d_track_file

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "r_2d_tracks"
COLS = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
SIZES = {"chr1": 500000, "chr2": 300000, "chrX": 200000}
R_TRACKS = ["r_rects", "r_rects_sub", "r_points_sub", "r_points"]
PY_TRACKS = ["sq_rects", "sq_rects_sub", "sq_points_sub", "sq_points"]
TRACKS = R_TRACKS + PY_TRACKS + ["rects_track"]
BANDS = [None, (-50000, 50000), (-200000, -1000), (1000, 400000), (-3, 7)]
HAVE = {("chr1", "chr1"), ("chr1", "chr2"), ("chr2", "chr1"), ("chrX", "chr1"), ("chr2", "chr2"), ("chr1", "chrX")}


@contextlib.contextmanager
def whole_pair():
    """Iterators over a 2D track read all the objects of each chromosome pair."""
    assert not _pymisha.pm_test_track_rects_whole_pair(True)
    try:
        yield
    finally:
        _pymisha.pm_test_track_rects_whole_pair(False)


def disjoint_rects(rng, cs1, cs2, depth):
    """Disjoint rectangles of varied sizes: a random k-d split of the pair, each cell kept with
    probability 3/4 and shrunk by up to a third of its sides."""
    out = []
    stack = [(0, 0, cs1, cs2, 0)]
    while stack:
        x1, y1, x2, y2, d = stack.pop()
        w, h = x2 - x1, y2 - y1
        if w < 8 or h < 8 or d >= depth or (d > 3 and rng.random() < 0.05):
            if rng.random() < 0.75:
                a, b = x1 + int(rng.integers(0, w // 3 + 1)), x2 - int(rng.integers(0, w // 3 + 1))
                c, e = y1 + int(rng.integers(0, h // 3 + 1)), y2 - int(rng.integers(0, h // 3 + 1))
                if a < b and c < e:
                    out.append((a, b, c, e))
            continue
        if (w >= h) != (rng.random() < 0.2):
            s = x1 + int(rng.integers(1, w))
            stack += [(x1, y1, s, y2, d + 1), (s, y1, x2, y2, d + 1)]
        else:
            s = y1 + int(rng.integers(1, h))
            stack += [(x1, y1, x2, s, d + 1), (x1, s, x2, y2, d + 1)]
    return out


@pytest.fixture(scope="module")
def tracks(tmp_path_factory):
    """The pymisha-written and R-written tracks of TRACKS in the test database."""
    tmp = tmp_path_factory.mktemp("scoped_query")
    rng = np.random.default_rng(60427)
    rows = [(c1, a, b, c2, c, e, round(float(rng.normal()), 4))
            for c1, c2, depth in [("chr1", "chr1", 10), ("chr1", "chr2", 9), ("chrX", "chr1", 8)]
            for a, b, c, e in disjoint_rects(rng, SIZES[c1], SIZES[c2], depth)]
    rects = pd.DataFrame(rows, columns=[*COLS, "value"])
    rects.to_csv(tmp / "rects.tsv", sep="\t", index=False)
    rows = []
    for c1, c2, n in [("chr1", "chr1", 600), ("chr1", "chr2", 250), ("chr2", "chr2", 150)]:
        x = rng.integers(0, SIZES[c1], n)
        y = np.clip(x + rng.normal(0, 20000, n).astype(int), 0, SIZES[c2] - 1) if c1 == c2 \
            else rng.integers(0, SIZES[c2], n)
        rows += [(c1, int(a), int(a) + 1, c2, int(b), int(b) + 1, round(float(v), 4))
                 for a, b, v in zip(x, y, rng.random(n), strict=True)]
    pd.DataFrame(rows, columns=[*COLS, "count"]).to_csv(tmp / "contacts.tsv", sep="\t", index=False)

    max_data_size = pm.CONFIG["max_data_size"]
    try:
        pm.gtrack_2d_create("sq_rects", "", rects[COLS], rects["value"].to_numpy())
        pm.CONFIG["max_data_size"] = 20
        pm.gtrack_2d_import("sq_rects_sub", "", str(tmp / "rects.tsv"))
        pm.gtrack_2d_convert_to_indexed("sq_rects_sub")
        pm.CONFIG["max_data_size"] = 30
        pm.gtrack_2d_import_contacts("sq_points_sub", "", str(tmp / "contacts.tsv"))
        pm.CONFIG["max_data_size"] = max_data_size
        pm.gtrack_2d_import_contacts("sq_points", "", str(tmp / "contacts.tsv"))
        pm.gtrack_2d_convert_to_indexed("sq_points")
        for name in R_TRACKS:
            shutil.copytree(FIXTURES / f"{name}.track", TESTDB_ROOT / "tracks" / f"{name}.track")
        _pymisha.pm_dbreload()
        yield TRACKS
    finally:
        pm.CONFIG["max_data_size"] = max_data_size
        for name in R_TRACKS + PY_TRACKS:
            shutil.rmtree(TESTDB_ROOT / "tracks" / f"{name}.track", ignore_errors=True)
        _pymisha.pm_dbreload()


def splits(cs, depth=4):
    """0, cs and the coordinates where quad trees over [0, cs) split, to the given depth."""
    out = {0, cs}
    stack = [(0, cs, 0)]
    while stack:
        a, b, d = stack.pop()
        if d < depth and b - a > 1:
            m = (a + b) // 2
            out.add(m)
            stack += [(a, m, d + 1), (m, b, d + 1)]
    return np.array(sorted(out))


SPLITS = {c: splits(cs) for c, cs in SIZES.items()}


def random_scope(rng):
    """1 to 3 chromosome pairs, cis or trans (mostly pairs the tracks have), each with 1 to 5
    disjoint intervals of any size from 5 bp to the whole chromosome (mostly above 2 kb), some
    on the edges of the quads of the quad trees, the rows shuffled."""
    pairs = [(a, b) for a in SIZES for b in SIZES]
    weights = np.array([5.0 if p in HAVE else 1.0 for p in pairs])
    rows = []
    for k in rng.choice(len(pairs), int(rng.integers(1, 4)), replace=False, p=weights / weights.sum()):
        c1, c2 = pairs[k]
        mine: list[list[int]] = []
        for _ in range(int(rng.integers(1, 6))):
            for _try in range(20):
                r = []
                for c in (c1, c2):
                    cs = SIZES[c]
                    w = int(min(cs, np.exp(rng.uniform(np.log(5), np.log(cs)) if rng.random() < 0.3
                                       else rng.uniform(np.log(2000), np.log(cs)))))
                    s = int(rng.integers(0, cs - w + 1))
                    e = s + w
                    if rng.random() < 0.3:   # the edges of quads
                        i, j = sorted(rng.choice(len(SPLITS[c]), 2, replace=False))
                        s, e = int(SPLITS[c][i]), int(SPLITS[c][j])
                    r += [s, e]
                if not any(r[0] < m[1] and m[0] < r[1] and r[2] < m[3] and m[2] < r[3] for m in mine):
                    mine.append(r)
                    break
        rows += [(c1, r[0], r[1], c2, r[2], r[3]) for r in mine]
    df = pd.DataFrame(rows, columns=COLS)
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def iterate(track, scope, band):
    """The raw emissions of the iterator over the track."""
    ids = {c: i for i, c in enumerate(SIZES)}
    d = {c: scope[c].to_numpy() for c in COLS}
    d["chrom1"] = np.array([ids[c] for c in scope["chrom1"]], dtype=np.int32)
    d["chrom2"] = np.array([ids[c] for c in scope["chrom2"]], dtype=np.int32)
    return pd.DataFrame(_pymisha.pm_test_track_rects_iterator(track, d, band))


def assert_same(a, b):
    if a is None or b is None:
        assert a is None and b is None
    else:
        pd.testing.assert_frame_equal(a, b, check_exact=True)


@pytest.mark.parametrize("track", TRACKS)
def test_random_scopes_give_the_rows_of_the_whole_pair(tracks, track, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    rng = np.random.default_rng(60427)
    other = tracks[(tracks.index(track) + 3) % len(tracks)]
    nonempty = rows = 0
    for k in range(100):
        scope = random_scope(rng)
        band = None if rng.random() < 0.5 else BANDS[int(rng.integers(1, len(BANDS)))]
        scoped = iterate(track, scope, band)
        with whole_pair():
            whole = iterate(track, scope, band)
        assert_same(scoped, whole)
        nonempty += len(scoped) > 0
        rows += len(scoped)
        if k % 2:
            scoped = pm.gextract([track, other], scope, iterator=track, band=band)
            with whole_pair():
                whole = pm.gextract([track, other], scope, iterator=track, band=band)
            assert_same(scoped, whole)
    assert nonempty >= 30 and rows >= 300, (nonempty, rows)


@pytest.mark.parametrize("track", ["r_rects_sub", "sq_rects", "r_points_sub", "sq_points"])
def test_several_processes(tracks, track, monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "min_scope4process", 0)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 4)
    scope = pd.DataFrame([("chr1", 240000, 260000, "chr1", 230000, 280000),
                          ("chr2", 0, 300000, "chr2", 100000, 120000),
                          ("chr1", 100000, 120000, "chr2", 0, 300000),
                          ("chrX", 0, 200000, "chr1", 0, 500000),
                          ("chr1", 0, 30000, "chr1", 470000, 500000)], columns=COLS)
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    expected = pm.gextract(track, scope)
    assert len(expected) > 40
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    for whole in (False, True):
        with whole_pair() if whole else contextlib.nullcontext():
            # reaped children add their page faults (as in test_gextract_2d_multitask)
            before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt
            actual = pm.gextract(track, scope)
            assert resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt > before
        assert_same(actual, expected)


def node_kids(data, chunk, offset):
    """The (chunk, offset) of the four kids of the internal node at chunk + offset."""
    out = []
    for kid in struct.unpack_from("<4q", data, chunk + offset + 72):
        if kid >= 0:
            out.append((chunk, kid))
        else:
            out.append((-kid, struct.unpack_from("<q", data, -kid + 8)[0]))
    return out


@pytest.mark.parametrize("is_points", [True, False])
def test_reads_only_the_part_of_the_pair_the_scope_reaches(tmp_path, is_points, monkeypatch):
    """A quadrant of the pair whose tree is corrupt is not read for a scope in another quadrant
    of the pair; a query over the whole pair reads it and fails."""
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    objs = [(x, y, x + 1 if is_points else x + 100, y + 1 if is_points else y + 100, float(x % 7))
            for x in range(1000, 500000, 9000) for y in range(1000, 500000, 9000)]
    if is_points:
        objs = [(x1, y1, v) for x1, y1, _, _, v in objs]
    track = "sq_corrupt_points" if is_points else "sq_corrupt_rects"
    path = TESTDB_ROOT / "tracks" / f"{track}.track"
    path.mkdir()
    try:
        write_2d_track_file(str(path / "chr1-chr1"), objs, (0, 0, 500000, 500000), is_points=is_points)
        _pymisha.pm_dbreload()
        scope = pd.DataFrame([("chr1", 20000, 90000, "chr1", 30000, 110000),
                              ("chr1", 150000, 160000, "chr1", 5000, 15000)], columns=COLS)
        intact = pm.gextract(track, scope)
        assert len(intact) > 50

        data = bytearray((path / "chr1-chr1").read_bytes())
        root_chunk = struct.unpack_from("<q", data, 12)[0]
        top = struct.unpack_from("<q", data, root_chunk + 8)[0]
        ne_chunk, ne = node_kids(data, root_chunk, top)[1]   # the quads: NW, NE, SE, SW
        assert data[ne_chunk + ne] == 0 and struct.unpack_from("<4q", data, ne_chunk + ne + 40) == \
            (250000, 250000, 500000, 500000)
        struct.pack_into("<q", data, ne_chunk + ne + 72, len(data) + 1000000)
        (path / "chr1-chr1").write_bytes(bytes(data))

        assert_same(pm.gextract(track, scope), intact)
        with whole_pair(), pytest.raises(Exception, match="corrupt"):
            pm.gextract(track, scope)
    finally:
        shutil.rmtree(path)
        _pymisha.pm_dbreload()


def test_a_track_built_for_other_chromosome_sizes_is_read_over_the_whole_pair(monkeypatch):
    """A quad tree built over a larger arena than the pair (the chromosome was 1 Mb when the
    track was written) has leaves outside the pair: the box of the scope and of the rectangles
    it meets reaches the leaf right of x = 500000, which comes before the leaf of the pair that
    the whole-pair query returns the rectangle from."""
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    track = "sq_other_sizes"
    path = TESTDB_ROOT / "tracks" / f"{track}.track"
    path.mkdir()
    try:
        # 21 rectangles split the root at (500000, 500000): 19 in its NW quad, two in SW, and
        # the last one in SE too
        objs = [(1000 * i, 600000, 1000 * i + 10, 600010, 1.0) for i in range(19)]
        objs += [(499960, 100, 499980, 200, 2.0), (499990, 100, 500010, 200, 3.0)]
        write_2d_track_file(str(path / "chr1-chr1"), objs, (0, 0, 1000000, 1000000), is_points=False)
        _pymisha.pm_dbreload()
        scope = pd.DataFrame([("chr1", 499950, 500000, "chr1", 50, 250)], columns=COLS)
        rows = pm.gextract(track, scope)
        assert rows[track].tolist() == [2.0, 3.0]
        assert rows["start1"].tolist() == [499960, 499990]
        with whole_pair():
            assert_same(pm.gextract(track, scope), rows)
    finally:
        shutil.rmtree(path)
        _pymisha.pm_dbreload()


def test_a_rectangle_across_the_edge_of_a_scope_that_is_a_quad(monkeypatch):
    """The scope is the SW quad of the root, [0, 250000) x [0, 250000). A rectangle across its
    right edge is held by the SE quad too, which the whole-pair query visits first: it comes
    before the rectangle of SW that was written before it, as from the whole pair."""
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    track = "sq_quad_edge"
    path = TESTDB_ROOT / "tracks" / f"{track}.track"
    path.mkdir()
    try:
        # 21 rectangles split the root: 19 in its NW quad, one in SW, then one in SW and SE
        objs = [(1000 * i, 300000, 1000 * i + 10, 300010, 1.0) for i in range(19)]
        objs += [(1000, 1000, 2000, 2000, 2.0), (249000, 1000, 251000, 2000, 3.0)]
        write_2d_track_file(str(path / "chr1-chr1"), objs, (0, 0, 500000, 500000), is_points=False)
        _pymisha.pm_dbreload()
        scope = pd.DataFrame([("chr1", 0, 250000, "chr1", 0, 250000)], columns=COLS)
        rows = pm.gextract(track, scope)
        assert rows[track].tolist() == [3.0, 2.0]
        with whole_pair():
            assert_same(pm.gextract(track, scope), rows)
    finally:
        shutil.rmtree(path)
        _pymisha.pm_dbreload()
