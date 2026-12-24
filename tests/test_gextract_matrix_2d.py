"""gextract_matrix over 2D intervals: each matrix against gextract with the same 2D iterator."""

import itertools

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha import extract

SEED = 60427
POINTS = "test.gxmat2d_points"


@pytest.fixture(autouse=True)
def _no_progress(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)


@pytest.fixture(scope="module")
def points(tmp_path_factory):
    """A contacts track (POINTS) on chr1-chr1, chr2-chr2 and chr1-chr2, both orientations."""
    rng = np.random.default_rng(SEED)
    parts = []
    for c1, c2, n in (("chr1", "chr1", 6000), ("chr2", "chr2", 3000), ("chr1", "chr2", 1500)):
        x = rng.integers(0, 290000, n)
        y = np.clip(x + rng.integers(-60000, 60000, n), 0, 289999) if c1 == c2 else rng.integers(0, 290000, n)
        parts.append(pd.DataFrame({"chrom1": c1, "start1": x, "end1": x + 1, "chrom2": c2, "start2": y,
                                   "end2": y + 1, "value": rng.integers(1, 5, n)}))
    f = tmp_path_factory.mktemp("gxmat2d") / "contacts.tsv"
    pd.concat(parts).to_csv(f, sep="\t", index=False)
    if pm.gtrack_exists(POINTS):
        pm.gtrack_rm(POINTS, force=True)
    pm.gtrack_2d_import_contacts(POINTS, "gextract_matrix 2D tests", str(f))
    yield POINTS
    pm.gvtrack_clear()
    pm.gtrack_rm(POINTS, force=True)


@pytest.fixture()
def vtracks(points):
    """Virtual tracks of the rects track and of the contacts track, cleared after the test."""
    for name, src, func in (("m_area", "rects_track", "area"), ("m_wsum", "rects_track", "weighted.sum"),
                            ("m_max", "rects_track", "max"), ("m_exists", "rects_track", "exists"),
                            ("m_size", "rects_track", "size"), ("m_min", "rects_track", "min"),
                            ("m_shift", "rects_track", "area"), ("p_area", points, "area"),
                            ("p_wsum", points, "weighted.sum"), ("p_avg", points, "avg")):
        pm.gvtrack_create(name, src, func=func)
    pm.gvtrack_iterator_2d("m_shift", sshift1=-5000, eshift1=5000, sshift2=-3000, eshift2=3000)
    pm.gvtrack_create("m_dense1", "dense_track", func="avg")
    pm.gvtrack_iterator("m_dense1", dim=1)
    yield
    pm.gvtrack_clear()


EXPRS = ["rects_track", "m_area", "m_wsum", "m_max", "m_min", "m_exists", "m_size", "m_shift",
         "m_area * 2 + m_wsum", "m_area > 1e6", "m_dense1", "m_area + m_dense1", POINTS, "p_area",
         "p_wsum", "p_avg", "np.log2(p_area + 1)"]


def cells_of(interval, w, h):
    """The w x h cells of a 2D interval, from its corner, as 2D intervals."""
    c1, s1, e1, c2, s2, e2 = interval
    a, b = np.meshgrid(np.arange(s1, e1, w), np.arange(s2, e2, h), indexing="ij")
    return pd.DataFrame({"chrom1": c1, "start1": a.ravel(), "end1": a.ravel() + w,
                         "chrom2": c2, "start2": b.ravel(), "end2": b.ravel() + h})


def reference(exprs, intervals, w, h, band=None, cells=False):
    """intervals x n1 x n2 x expressions from one gextract call per interval: with the iterator
    (w, h), or with the cells of the interval as the iterator when *cells* is True."""
    names = [f"r{e}" for e in range(len(exprs))]
    n1 = (int(intervals["end1"].iloc[0]) - int(intervals["start1"].iloc[0])) // w
    n2 = (int(intervals["end2"].iloc[0]) - int(intervals["start2"].iloc[0])) // h
    res = np.full((len(intervals), n1, n2, len(exprs)), np.nan)
    for k, row in enumerate(intervals[extract._COLS_2D].itertuples(index=False)):
        scope = pd.DataFrame([row], columns=extract._COLS_2D)
        it = cells_of(row, w, h) if cells else (w, h)
        r = pm.gextract(exprs, scope, iterator=it, band=band, colnames=names)
        if r is None:
            continue
        assert (r["intervalID"] == 1).all()
        i = (r["start1"].to_numpy() - row[1]) // w
        j = (r["start2"].to_numpy() - row[4]) // h
        # each cell once
        assert len(set(zip(i, j, strict=True))) == len(r)
        for e, n in enumerate(names):
            res[k, i, j, e] = r[n].to_numpy(dtype=float)
    return res


def windows(w1, w2, num=30, align=(1, 1), trans=True):
    """Unsorted w1 x w2 windows, cis on chr1 and chr2 and trans chr1-chr2, near the diagonal so
    that some meet, with duplicated and overlapping rows and a chromosome named by its alias."""
    rng = np.random.default_rng(SEED)
    pairs = [("chr1", "chr1"), ("chr2", "chr2")] + ([("chr1", "chr2")] if trans else [])
    # the last starts, before the rows moved below
    top1, top2 = 290000 - w1 - align[0], 290000 - w2 - 3 * align[1]
    rows = []
    for _ in range(num):
        c1, c2 = pairs[rng.integers(len(pairs))]
        s1 = int(rng.integers(0, top1 // align[0])) * align[0]
        s2 = (min(max(0, s1 + int(rng.integers(-40000, 40000))), top2) // align[1]) * align[1] \
            if c1 == c2 else int(rng.integers(0, top2 // align[1])) * align[1]
        rows.append((c1, s1, s1 + w1, c2, s2, s2 + w2))
    iv = pd.DataFrame(rows, columns=extract._COLS_2D)
    dup = iv.iloc[[2, 2, 5]]
    ovl = iv.iloc[[4, 7]].copy()
    ovl[["start1", "end1"]] += align[0]
    ovl[["start2", "end2"]] += 3 * align[1]
    alias = iv.iloc[[4]].replace({"chr1": "1", "chr2": "2"})
    iv = pd.concat([iv, dup, ovl, alias])
    return iv.iloc[rng.permutation(len(iv))].reset_index(drop=True)


@pytest.mark.parametrize("region", [
    ("chr1", 0, 200000, "chr1", 0, 200000),             # cis, on the diagonal
    ("chr1", 100000, 300000, "chr1", 20000, 120000),    # cis, rectangular, off the diagonal
    ("chr1", 0, 120000, "chr2", 40000, 240000),         # trans
])
def test_a_region_is_gextract_of_it_cell_by_cell(vtracks, region):
    w, h = 10000, 20000
    iv = pd.DataFrame([region], columns=extract._COLS_2D)
    names = [f"r{e}" for e in range(len(EXPRS))]
    r = pm.gextract(EXPRS, iv, iterator=(w, h), colnames=names)
    n1, n2 = (region[2] - region[1]) // w, (region[5] - region[4]) // h
    assert len(r) == n1 * n2
    i, j = (r["start1"].to_numpy() - region[1]) // w, (r["start2"].to_numpy() - region[4]) // h
    m = pm.gextract_matrix(EXPRS, iv, iterator=(w, h))
    assert m.shape == (1, n1, n2, len(EXPRS))
    assert m.dtype == np.float64
    for e, n in enumerate(names):
        np.testing.assert_array_equal(m[0, i, j, e], r[n].to_numpy(dtype=float))
    # one expression: no last axis
    one = pm.gextract_matrix("m_area", iv, iterator=(w, h))
    assert one.shape == (1, n1, n2)
    np.testing.assert_array_equal(one, m[..., EXPRS.index("m_area")])
    # some cells hold data
    assert np.nansum(m[..., EXPRS.index("p_area")]) > 0


@pytest.mark.parametrize("band", [(-50000, 10000), (-150000, -40000), (20000, 90000)])
def test_band_as_in_gextract(vtracks, band):
    iv = pd.DataFrame([("chr1", 0, 200000, "chr1", 0, 200000), ("chr2", 60000, 260000, "chr2", 0, 200000),
                       ("chr1", 0, 200000, "chr2", 0, 200000)], columns=extract._COLS_2D)
    exprs = ["m_area", "m_wsum", "p_area", "p_wsum", "rects_track"]
    m = pm.gextract_matrix(exprs, iv, iterator=(10000, 10000), band=band)
    ref = reference(exprs, iv, 10000, 10000, band=band)
    np.testing.assert_array_equal(m, ref)
    # cells outside the band, and every cell of a trans interval, have no row of gextract: NaN
    s1 = np.arange(0, 200000, 10000)
    d = s1[:, None] - s1[None, :]
    outside = (d + 10000 <= band[0]) | (d - 10000 >= band[1])
    assert outside.any() and np.isnan(m[0][outside]).all()
    assert np.isnan(m[2]).all()
    # inside the band, an area is a number
    assert not np.isnan(m[0, ~outside, 0]).any()


def test_cells_without_data(vtracks):
    # a region of chr2-chr2 without rects
    assert pm.gextract("rects_track", pm.gintervals_2d("chr2", 0, 50000, "chr2", 200000, 250000)) is None
    iv = pm.gintervals_2d("chr2", 0, 50000, "chr2", 200000, 250000)
    exprs = ["m_area", "m_exists", "m_size", "rects_track", "m_wsum", "m_max", "m_min"]
    m = pm.gextract_matrix(exprs, iv, iterator=(10000, 10000))
    assert (m[..., :3] == 0).all()
    assert np.isnan(m[..., 3:]).all()


def test_cells_counted_from_each_corner(vtracks):
    exprs = ["m_area", "m_wsum", "p_area", "p_wsum", "m_shift", "m_dense1"]
    iv = windows(30000, 50000, align=(1, 1))
    assert (iv["start1"] % 10000 != 0).any()
    for band in (None, (-40000, 20000)):
        m = pm.gextract_matrix(exprs, iv, iterator=(10000, 10000), band=band)
        assert m.shape == (len(iv), 3, 5, len(exprs))
        np.testing.assert_array_equal(m, reference(exprs, iv, 10000, 10000, band=band, cells=True))


def test_aligned_cells_are_the_cells_of_both_iterators(vtracks):
    """On gextract's grid of cells, the cells of the (w, h) iterator and the cells themselves as
    the iterator give the same values."""
    exprs = ["m_area", "m_wsum", "p_area", "p_avg", "m_shift", "m_area + m_dense1"]
    iv = windows(40000, 20000, align=(10000, 5000))
    for band in (None, (-30000, 30000)):
        m = pm.gextract_matrix(exprs, iv, iterator=(10000, 5000), band=band)
        np.testing.assert_array_equal(m, reference(exprs, iv, 10000, 5000, band=band))
        np.testing.assert_array_equal(m, reference(exprs, iv, 10000, 5000, band=band, cells=True))


@pytest.mark.parametrize("multitasking", [False, True])
def test_unsorted_duplicated_overlapping_rows(vtracks, monkeypatch, multitasking):
    monkeypatch.setitem(pm.CONFIG, "multitasking", multitasking)
    exprs = ["m_area", "p_wsum", "rects_track"]
    iv = windows(50000, 50000, num=60, align=(5000, 5000))
    m = pm.gextract_matrix(exprs, iv, iterator=(5000, 5000))
    assert m.shape == (len(iv), 10, 10, 3)
    np.testing.assert_array_equal(m, reference(exprs, iv, 5000, 5000))
    # a duplicated row is the same matrix
    key = iv.astype(str).agg("-".join, axis=1)
    dups = key[key.duplicated(keep=False)].index
    assert len(dups) >= 2
    np.testing.assert_array_equal(m[dups[0]], m[dups[1]])


def test_calls_over_several_pairs_in_several_processes(vtracks, monkeypatch):
    """A call over more than one chromosome pair and more than 50,000 cells is computed by the
    2D scan in several processes when multitasking is on."""
    exprs = ["m_area", "p_area", "p_wsum"]
    iv = pd.DataFrame([("chr1", 0, 250000, "chr1", 0, 250000), ("chr2", 0, 250000, "chr2", 0, 250000),
                       ("chr1", 250000, 500000, "chr2", 0, 250000)], columns=extract._COLS_2D)
    monkeypatch.setitem(pm.CONFIG, "multitasking", True)
    monkeypatch.setitem(pm.CONFIG, "max_processes", 4)
    m = pm.gextract_matrix(exprs, iv, iterator=(1000, 1000))
    assert m.shape == (3, 250, 250, 3)
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    np.testing.assert_array_equal(m, pm.gextract_matrix(exprs, iv, iterator=(1000, 1000)))
    np.testing.assert_array_equal(m, reference(exprs, iv, 1000, 1000))


def test_layers_are_disjoint():
    rng = np.random.default_rng(SEED)
    n, w, h = 400, 30000, 20000
    codes1, codes2 = rng.integers(0, 2, n), rng.integers(0, 2, n)
    s1, s2 = rng.integers(0, 300000, n), rng.integers(0, 300000, n)
    layers = extract._matrix_2d_layers(codes1, s1, codes2, s2, w, h)
    assert layers.min() == 0 and len(np.unique(layers)) == layers.max() + 1
    for a, b in itertools.combinations(range(n), 2):
        if layers[a] == layers[b] and codes1[a] == codes1[b] and codes2[a] == codes2[b]:
            assert abs(s1[a] - s1[b]) >= w or abs(s2[a] - s2[b]) >= h
    # disjoint intervals: one layer
    tiles = np.arange(0, 300000, w)
    assert (extract._matrix_2d_layers(np.zeros(len(tiles)), tiles, np.zeros(len(tiles)), tiles[::-1], w, h) == 0).all()


@pytest.mark.parametrize("cells", [7, 23, 150])
def test_large_regions_in_blocks(vtracks, monkeypatch, cells):
    """With at most about *cells* cells per gextract call (the region has 20 x 12 cells), the
    regions are cut into rows of cells, or parts of a row, and the values are those of one call."""
    exprs = ["m_area", "p_wsum"]
    iv = pd.concat([pd.DataFrame([("chr1", 0, 200000, "chr1", 30000, 150000),
                                  ("chr1", 100000, 300000, "chr2", 0, 120000)], columns=extract._COLS_2D),
                    windows(200000, 120000, num=8, align=(1, 1))]).reset_index(drop=True)
    for start1 in (iv["start1"], iv["start1"] // 10000 * 10000):
        iv["start1"], iv["end1"] = start1, start1 + 200000
        iv["start2"] = iv["start2"] // 10000 * 10000
        iv["end2"] = iv["start2"] + 120000
        whole = pm.gextract_matrix(exprs, iv, iterator=(10000, 10000))
        sizes = []
        gextract = extract.gextract

        def counting(*args, **kwargs):
            scope = args[1]
            sizes.append(int((((scope["end1"] - scope["start1"]) // 10000)
                              * ((scope["end2"] - scope["start2"]) // 10000)).sum()))
            return gextract(*args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(extract, "_MATRIX_2D_CELLS", cells * 3)
            mp.setattr(extract, "gextract", counting)
            np.testing.assert_array_equal(pm.gextract_matrix(exprs, iv, iterator=(10000, 10000)), whole)
        assert max(sizes) <= cells
        assert sum(sizes) == len(iv) * 20 * 12
    np.testing.assert_array_equal(whole, reference(exprs, iv, 10000, 10000))


def test_max_data_size_limits_a_call(vtracks, monkeypatch):
    iv = pm.gintervals_2d("chr1", 0, 200000, "chr1", 0, 200000)
    whole = pm.gextract_matrix("p_area", iv, iterator=(5000, 5000))
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 100)
    with pytest.raises(Exception, match="(?i)result size|max_data_size"):
        pm.gextract("p_area", iv, iterator=(5000, 5000))
    np.testing.assert_array_equal(pm.gextract_matrix("p_area", iv, iterator=(5000, 5000)), whole)


def test_caller_variables_and_set_name(vtracks):
    scale = 2.5
    iv = windows(40000, 40000, num=8, align=(10000, 10000), trans=False)
    m = pm.gextract_matrix("m_area * scale", iv, iterator=(10000, 10000))
    np.testing.assert_array_equal(m, reference(["m_area"], iv, 10000, 10000)[..., 0] * scale)

    pm.gintervals_save(iv.drop_duplicates().iloc[:3], "test.gxmat2d_windows")
    try:
        saved = pm.gintervals_load("test.gxmat2d_windows")
        np.testing.assert_array_equal(pm.gextract_matrix("m_area", "test.gxmat2d_windows", iterator=(10000, 10000)),
                                      pm.gextract_matrix("m_area", saved, iterator=(10000, 10000)))
    finally:
        pm.gintervals_rm("test.gxmat2d_windows", force=True)


def test_rejects_invalid_2d_input(vtracks):
    iv = pm.gintervals_2d("chr1", 0, 100000, "chr1", 0, 100000)
    for bad in (1, 10000, (10000,), (10000, 10000, 1), (10000, 0), (True, 10000), (2.5, 10000), "rects_track", iv):
        with pytest.raises(ValueError, match="pair of positive integers"):
            pm.gextract_matrix("m_area", iv, iterator=bad)
    with pytest.raises(ValueError, match="does not divide the width"):
        pm.gextract_matrix("m_area", iv, iterator=(30000, 10000))
    with pytest.raises(ValueError, match="does not divide the height"):
        pm.gextract_matrix("m_area", iv, iterator=(10000, 30000))
    two = pd.concat([iv, pm.gintervals_2d("chr1", 0, 100000, "chr1", 0, 50000)])
    with pytest.raises(ValueError, match="same positive width and the same positive height"):
        pm.gextract_matrix("m_area", two, iterator=(10000, 10000))
    with pytest.raises(ValueError, match="column names"):
        pm.gextract_matrix("m_area", iv, iterator=(10000, 10000), colnames=["a", "b"])
    with pytest.raises(ValueError, match="empty"):
        pm.gextract_matrix("m_area", iv.iloc[:0], iterator=(10000, 10000))
    with pytest.raises(ValueError, match="element-wise"):
        pm.gextract_matrix("m_area - np.nanmean(m_area)", iv, iterator=(10000, 10000))
    pm.gvtrack_create("m_sample", "rects_track", func="sample")
    with pytest.raises(ValueError, match="stochastic"):
        pm.gextract_matrix("m_sample", iv, iterator=(10000, 10000))
    with pytest.raises(ValueError, match="1D intervals only"):
        pm.gextract_matrix("m_area", iv, iterator=(10000, 10000), device="cpu")
    with pytest.raises(ValueError, match=r"pad=True\) supports 1D intervals only"):
        pm.gextract_matrix("m_area", iv, iterator=(10000, 10000), pad=True)
    with pytest.raises(ValueError, match="band"):
        pm.gextract_matrix("m_area", iv, iterator=(10000, 10000), band=(10, 5))
    past_end = pd.DataFrame([("chr2", 250000, 350000, "chr2", 0, 100000)], columns=extract._COLS_2D)
    with pytest.raises(ValueError, match="chromosome boundaries"):
        pm.gextract_matrix("m_area", past_end, iterator=(10000, 10000))
    with pytest.raises(ValueError, match="only supported with 2D intervals"):
        pm.gextract_matrix("dense_track", pm.gintervals("1", 0, 100), band=(-10, 10))
