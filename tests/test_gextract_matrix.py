"""Tests for gextract_matrix, ported from R misha's test-gextract-matrix.R."""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm


@pytest.fixture(autouse=True)
def _no_progress(monkeypatch):
    monkeypatch.setitem(pm.CONFIG, "progress", False)


def reference(exprs, intervals, iterator=1):
    """gextract output reshaped to intervals x bins x expressions, ordered by intervalID and start."""
    exprs = [exprs] if isinstance(exprs, str) else exprs
    names = [f"v{i}" for i in range(len(exprs))]
    r = pm.gextract(exprs, intervals, iterator=iterator, colnames=names)
    r = r.sort_values(["intervalID", "start"], kind="stable")
    num_bins = (int(intervals["end"].iloc[0]) - int(intervals["start"].iloc[0])) // iterator
    assert len(r) == len(intervals) * num_bins
    return np.stack([r[n].to_numpy().reshape(len(intervals), num_bins) for n in names], axis=2)


def windows(width, num=40, align=1):
    """Unsorted windows on several chromosomes, with duplicated and overlapping rows."""
    rng = np.random.default_rng(17)
    chroms = rng.choice(["chr1", "chr2", "chrX"], num)
    starts = rng.integers(0, 2001, num) * align
    intervs = pd.DataFrame({"chrom": chroms, "start": starts, "end": starts + width})
    dup = intervs.iloc[[2, 2, 6]]
    ovl = intervs.iloc[[4, 8]].copy()
    ovl["start"] += align
    ovl["end"] += align
    intervs = pd.concat([intervs, dup, ovl])
    return intervs.iloc[rng.permutation(len(intervs))].reset_index(drop=True)


def test_matches_gextract_on_unsorted_duplicated_overlapping_rows(monkeypatch):
    intervs = windows(200)
    ref = reference("dense_track", intervs)
    m = pm.gextract_matrix("dense_track", intervs)
    assert m.shape == (len(intervs), 200)
    assert m.dtype == np.float64
    np.testing.assert_array_equal(m, ref[:, :, 0])
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    np.testing.assert_array_equal(pm.gextract_matrix("dense_track", intervs), ref[:, :, 0])


def bin_reference(exprs, intervals, iterator):
    """Values of every bin of every window, from one gextract call per window with
    the window's bins, built here, as the iterator (the bins of one window touch
    but do not overlap, so gextract reports each one as it is)."""
    names = [f"v{i}" for i in range(len(exprs))]
    num_bins = (int(intervals["end"].iloc[0]) - int(intervals["start"].iloc[0])) // iterator
    res = np.full((len(intervals), num_bins, len(exprs)), np.nan)
    for i, (chrom, start) in enumerate(zip(intervals["chrom"], intervals["start"], strict=True)):
        bin_starts = start + np.arange(num_bins) * iterator
        bins = pd.DataFrame({"chrom": chrom, "start": bin_starts, "end": bin_starts + iterator})
        r = pm.gextract(exprs, intervals.iloc[[i]][["chrom", "start", "end"]], iterator=bins, colnames=names)
        r = r.sort_values("start")
        np.testing.assert_array_equal(r["start"].to_numpy(), bin_starts)
        np.testing.assert_array_equal(r["end"].to_numpy(), bin_starts + iterator)
        for j, n in enumerate(names):
            res[i, :, j] = r[n].to_numpy()
    return res


@pytest.mark.parametrize("k", [7, 10, 50])
def test_bins_counted_from_each_interval_start(monkeypatch, k):
    src = pm.gscreen("dense_track > 0.2", pm.gintervals(["1", "2", "X"], 0, 3000))
    pm.gvtrack_create("gxmat_cov", src, func="coverage")
    try:
        exprs = ["dense_track", "sparse_track", "gxmat_cov"]
        intervs = windows(350)
        assert (intervs["start"] % k != 0).any()
        num_bins = 350 // k
        ref = bin_reference(exprs, intervs, k)
        a = pm.gextract_matrix(exprs, intervs, iterator=k)
        assert a.shape == (len(intervs), num_bins, 3)
        np.testing.assert_array_equal(a, ref)
        np.testing.assert_array_equal(pm.gextract_matrix("sparse_track", intervs, iterator=k), ref[:, :, 1])
        assert np.isnan(a[:, :, 1]).any() and (~np.isnan(a[:, :, 1])).any()
        cov = a[:, :, 2]
        assert ((cov >= 0) & (cov <= 1)).all() and ((cov > 0) & (cov < 1)).any()

        # a bin of the dense track gets the plain mean of the track bins it overlaps
        dense = {
            c: pm.gextract("dense_track", pm.gintervals(c, 0, 3000))["dense_track"].to_numpy()
            for c in ("chr1", "chr2", "chrX")
        }
        bin_starts = intervs["start"].to_numpy()[:, None] + np.arange(num_bins) * k
        chroms = np.repeat(intervs["chrom"].to_numpy()[:, None], num_bins, axis=1)
        direct = np.array([np.nanmean(dense[c][s // 50:(s + k - 1) // 50 + 1])
                           for c, s in zip(chroms.ravel(), bin_starts.ravel(), strict=True)]).reshape(bin_starts.shape)
        np.testing.assert_allclose(a[:, :, 0], direct, rtol=1e-6)

        # three intervals per gextract call
        with monkeypatch.context() as mp:
            mp.setitem(pm.CONFIG, "max_data_size", 3 * num_bins)
            np.testing.assert_array_equal(pm.gextract_matrix(exprs, intervs, iterator=k), ref)
        monkeypatch.setitem(pm.CONFIG, "multitasking", False)
        np.testing.assert_array_equal(pm.gextract_matrix(exprs, intervs, iterator=k), ref)
    finally:
        pm.gvtrack_rm("gxmat_cov")


@pytest.mark.parametrize("k", [10, 50])
def test_numeric_iterator_bins_when_starts_on_grid(k):
    exprs = ["dense_track", "sparse_track"]
    intervs = windows(500, align=k)
    ref = reference(exprs, intervs, iterator=k)
    a = pm.gextract_matrix(exprs, intervs, iterator=k)
    assert a.shape == (len(intervs), 500 // k, 2)
    np.testing.assert_array_equal(a, ref)
    # one interval off the grid: all rows go through the interval-relative bins
    mixed = pd.concat([intervs, pd.DataFrame({"chrom": ["chr1"], "start": [3], "end": [503]})], ignore_index=True)
    np.testing.assert_array_equal(pm.gextract_matrix(exprs, mixed, iterator=k)[: len(intervs)], ref)


def test_sparse_track_keeps_nan():
    intervs = windows(300)
    m = pm.gextract_matrix("sparse_track", intervs)
    assert np.isnan(m).any()
    assert (~np.isnan(m)).any()
    np.testing.assert_array_equal(m, reference("sparse_track", intervs)[:, :, 0])


def test_coverage_mask_from_intervals_vtrack():
    src = pm.gscreen("dense_track > 0.2", pm.gintervals(["1", "2", "X"]))
    pm.gvtrack_create("gxmat_cov", src, func="coverage")
    try:
        intervs = windows(250)
        m = pm.gextract_matrix("gxmat_cov", intervs)
        assert set(np.unique(m)) == {0.0, 1.0}
        np.testing.assert_array_equal(m, reference("gxmat_cov", intervs)[:, :, 0])

        intervs10 = windows(250, align=10)
        m10 = pm.gextract_matrix("gxmat_cov", intervs10, iterator=10)
        np.testing.assert_array_equal(m10, reference("gxmat_cov", intervs10, iterator=10)[:, :, 0])
    finally:
        pm.gvtrack_rm("gxmat_cov")


def test_several_expressions(monkeypatch):
    exprs = ["dense_track", "sparse_track", "dense_track * 2"]
    intervs = windows(100)
    ref = reference(exprs, intervs)
    a = pm.gextract_matrix(exprs, intervs)
    assert a.shape == (len(intervs), 100, 3)
    np.testing.assert_array_equal(a, ref)
    np.testing.assert_array_equal(pm.gextract_matrix(exprs, intervs, colnames=["a", "b", "c"]), ref)
    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    np.testing.assert_array_equal(pm.gextract_matrix(exprs, intervs), ref)


def test_same_result_in_many_chunks(monkeypatch):
    exprs = ["dense_track", "sparse_track"]
    intervs = windows(100)
    ref = reference(exprs, intervs)
    # 3 intervals per gextract call
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 350)
    np.testing.assert_array_equal(pm.gextract_matrix(exprs, intervs), ref)


def test_caller_variables():
    scale = 3.0
    intervs = windows(100)
    m = pm.gextract_matrix("dense_track * scale", intervs)
    np.testing.assert_array_equal(m, reference("dense_track", intervs)[:, :, 0] * scale)


def test_ignores_strand_and_accepts_set_name():
    intervs = windows(100)
    m = pm.gextract_matrix("dense_track", intervs)
    stranded = intervs.assign(strand=-1)
    np.testing.assert_array_equal(pm.gextract_matrix("dense_track", stranded), m)

    pm.gintervals_save(intervs, "test.gxmat_windows")
    try:
        saved = pm.gintervals_load("test.gxmat_windows")
        np.testing.assert_array_equal(
            pm.gextract_matrix("dense_track", "test.gxmat_windows"),
            pm.gextract_matrix("dense_track", saved),
        )
    finally:
        pm.gintervals_rm("test.gxmat_windows", force=True)


def test_rejects_invalid_input():
    intervs = pm.gintervals(["1", "2"], [100, 200], [200, 300])
    with pytest.raises(ValueError, match="same positive width"):
        pm.gextract_matrix("dense_track", pm.gintervals(["1", "2"], [100, 200], [200, 350]))
    with pytest.raises(ValueError, match="does not divide"):
        pm.gextract_matrix("dense_track", intervs, iterator=30)
    for bad in ("dense_track", 2.5, 0, True, intervs):
        with pytest.raises(ValueError, match="positive integer"):
            pm.gextract_matrix("dense_track", intervs, iterator=bad)
    with pytest.raises(ValueError, match="column names"):
        pm.gextract_matrix("dense_track", intervs, colnames=["a", "b"])
    with pytest.raises(ValueError, match="empty"):
        pm.gextract_matrix("dense_track", intervs.iloc[:0])
    # 2D intervals take a cell size (test_gextract_matrix_2d.py)
    with pytest.raises(ValueError, match="pair of positive integers"):
        pm.gextract_matrix("dense_track", pm.gintervals_2d("1", 0, 100, "1", 0, 100))
    with pytest.raises(ValueError, match="1D or 2D intervals"):
        pm.gextract_matrix("dense_track", pd.DataFrame({"chrom": ["1"], "begin": [0], "end": [100]}))
    chrom_end = int(pm.gintervals_all().set_index("chrom").loc["chr1", "end"])
    past_end = pd.DataFrame({"chrom": ["chr1"], "start": [chrom_end - 50], "end": [chrom_end + 50]})
    with pytest.raises(Exception, match="chromosome boundaries"):
        pm.gextract_matrix("dense_track", past_end)
    past_end_unaligned = pd.DataFrame({"chrom": ["chr1"], "start": [chrom_end - 53], "end": [chrom_end + 47]})
    with pytest.raises(Exception, match="chromosome boundaries"):
        pm.gextract_matrix("dense_track", past_end_unaligned, iterator=10)


def test_per_bin_expressions_are_evaluated_in_larger_buffers_with_the_same_values(monkeypatch):
    """Python evaluates an expression once per buffer of CONFIG['eval_buf_size'] bins. The matrix
    extract uses larger buffers for expressions whose value for a bin does not depend on the
    other bins, and CONFIG's for the others, whose values depend on the buffer."""
    from pymisha import _shared, extract

    monkeypatch.setitem(pm.CONFIG, "multitasking", False)
    monkeypatch.setitem(pm.CONFIG, "eval_buf_size", 37)
    intervs = windows(2000)
    per_bin = ["np.nan_to_num(dense_track) * 2", "np.where(np.isnan(sparse_track), -1, sparse_track) + START"]
    assert extract._matrix_eval_buf_size(per_bin, {}) == extract._MATRIX_EVAL_BUF_SIZE
    ref = reference(per_bin, intervs)
    np.testing.assert_array_equal(pm.gextract_matrix(per_bin, intervs), ref)

    by_buffer = ["dense_track - np.nanmean(dense_track)", "np.nan_to_num(dense_track)"]
    assert extract._matrix_eval_buf_size(by_buffer, {}) is None
    ref = reference(by_buffer, intervs)
    np.testing.assert_array_equal(pm.gextract_matrix(by_buffer, intervs), ref)
    with _shared._eval_buf_size(extract._MATRIX_EVAL_BUF_SIZE):
        assert _shared._config_eval_buf_size() == extract._MATRIX_EVAL_BUF_SIZE
        other = reference(by_buffer, intervs)
    assert not np.array_equal(other[:, :, 0], ref[:, :, 0], equal_nan=True)
    np.testing.assert_array_equal(other[:, :, 1], ref[:, :, 1])
    assert _shared._config_eval_buf_size() is None

    # a buffer of CONFIG's that is larger already is kept
    monkeypatch.setitem(pm.CONFIG, "eval_buf_size", 20000)
    assert extract._matrix_eval_buf_size(per_bin, {}) is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16])
@pytest.mark.parametrize("align", [1, 10])
def test_values_written_into_a_given_array_are_those_of_the_rows_of_gextract(monkeypatch, dtype, align):
    """The scan of one process writes its values straight into the result (float32 and float64),
    also one of other strides. They are gextract's values cast to the array's type, as the rows
    of the multitasking and float16 paths, which are put in place from a DataFrame."""
    from pymisha import extract

    pm.gvtrack_create("vsum", "dense_track", "sum", sshift=-13, eshift=27)
    try:
        exprs = ["sparse_track", "np.nan_to_num(sparse_track, nan=-1.0)", "vsum", "dense_track * 1e30"]
        intervs = windows(200, align=align)
        monkeypatch.setitem(pm.CONFIG, "multitasking", False)
        ref = bin_reference(exprs, intervs, 10)
        assert np.isnan(ref).any()
        with np.errstate(over="ignore"):
            cast = ref.astype(dtype)

        calls = []
        real = extract._pymisha.pm_extract
        monkeypatch.setattr(extract._pymisha, "pm_extract",
                            lambda *args: calls.append(real(*args)) or calls[-1])
        np.testing.assert_array_equal(pm.gextract_matrix(exprs, intervs, iterator=10), ref)
        assert calls and all(c is True for c in calls)

        for max_rows in (10**7, 60):     # one gextract call, and one per 3 windows
            monkeypatch.setitem(pm.CONFIG, "max_data_size", max_rows)
            calls.clear()
            out = np.zeros((len(exprs), ref.shape[1], len(intervs)), dtype=dtype)
            with np.errstate(over="ignore"):
                res = extract._gextract_matrix(exprs, intervs, 10, None, {}, out=out.transpose(2, 1, 0))
            assert np.shares_memory(res, out)
            np.testing.assert_array_equal(out.transpose(2, 1, 0), cast)
            assert all(c is True for c in calls) == (dtype != np.float16)

        # kids return rows, which are put in place here
        monkeypatch.setitem(pm.CONFIG, "max_data_size", 10**7)
        monkeypatch.setitem(pm.CONFIG, "multitasking", True)
        monkeypatch.setitem(pm.CONFIG, "min_scope4process", 0)
        out = np.zeros(ref.shape, dtype=dtype)
        with np.errstate(over="ignore"):
            extract._gextract_matrix(exprs, intervs, 10, None, {}, out=out)
        np.testing.assert_array_equal(out, cast)

        with pytest.raises(ValueError, match="out has shape"):
            extract._gextract_matrix(exprs, intervs, 10, None, {}, out=np.zeros((2, 2, 2)))
    finally:
        pm.gvtrack_rm("vsum")


def test_a_scan_refuses_to_write_outside_the_given_array():
    from pymisha import _pymisha
    from pymisha.extract import _df2pymisha

    scope = pm.gintervals("chr1", [100, 300], [200, 400])
    out = np.zeros((2, 10, 1), dtype=np.float32)
    rows, starts = np.array([0, 1]), np.array([100, 300])
    sink = (out, rows, starts, 10)
    assert _pymisha.pm_extract(["dense_track"], _df2pymisha(scope), 10, pm.CONFIG, None, sink) is True
    ref = pm.gextract_matrix("dense_track", scope, iterator=10)
    np.testing.assert_array_equal(out[:, :, 0], ref.astype(np.float32))
    for bad in [(out, np.array([0, 2]), starts, 10),                # no such row
                (out, rows, np.array([100, 310]), 10),              # bins before the start
                (out, rows, np.array([100, 200]), 10),              # bins past the last column
                (out[:, :, :0], rows, starts, 10),                  # not a column per expression
                (out, rows[:1], starts[:1], 10),                    # not an entry per scope interval
                (out.astype(np.int32), rows, starts, 10),
                (out, rows, starts, 0)]:
        with pytest.raises(Exception, match="outside the matrix|Invalid sink"):
            _pymisha.pm_extract(["dense_track"], _df2pymisha(scope), 10, pm.CONFIG, None, bad)


def chrom_length(chrom):
    return int(pm.gintervals_all().set_index("chrom").loc[chrom, "end"])


def edge_windows(width, iterator, align):
    """Windows over both ends of chr2 (whose dense_track has values at its end) and the start
    of chr1, each with the window inside the chromosome that holds its bins inside at the same
    positions: (windows, inside windows, the column of the inside window of each column)."""
    length = chrom_length("chr2")
    num_bins = width // iterator
    rows, inside, shifts = [], [], []
    for offset in (1, 3, iterator // 2 + 1, iterator, width // 2, width - iterator, width - 1):
        offset = offset // align * align or align
        for chrom, start in (("chr2", length - offset), ("chr2", offset - width), ("chr1", offset - width)):
            if start >= chrom_length(chrom) or start + width <= 0:
                continue
            # shift the window by whole bins until it fits
            shift = (start + width - chrom_length(chrom)) // -iterator if start > 0 else -(start // iterator)
            rows.append((chrom, start))
            inside.append((chrom, start + shift * iterator))
            shifts.append(shift)
    frame = pd.DataFrame(rows, columns=["chrom", "start"]).assign(end=lambda d: d["start"] + width)
    inside = pd.DataFrame(inside, columns=["chrom", "start"]).assign(end=lambda d: d["start"] + width)
    cols = np.arange(num_bins)[None, :] - np.array(shifts)[:, None]
    return frame, inside, cols


@pytest.mark.parametrize(("iterator", "align"), [(1, 1), (10, 10), (10, 1), (7, 1), (50, 50), (50, 3)])
def test_pad_bins_inside_have_the_values_without_pad(monkeypatch, iterator, align):
    """With pad=True a window may run past either end of its chromosome: the bins wholly inside
    have the values of the same bins in a window inside the chromosome without pad (virtual
    tracks with shifts included), and the other bins are NaN."""
    pm.gvtrack_create("gxmat_vsum", "dense_track", "sum", sshift=-13, eshift=27)
    pm.gvtrack_create("gxmat_vmax", "sparse_track", "max", sshift=-40, eshift=40)
    try:
        exprs = ["dense_track", "sparse_track", "gxmat_vsum", "gxmat_vmax", "dense_track * 2 + 1"]
        width = iterator * (200 // iterator) if iterator < 50 else 500
        win, inside, cols = edge_windows(width, iterator, align)
        intervs = pd.concat([win, windows(width, align=align)], ignore_index=True)
        num_bins = width // iterator
        ref = np.full((len(intervs), num_bins, len(exprs)), np.nan)
        unpadded = pm.gextract_matrix(exprs, inside, iterator=iterator)
        valid = (cols >= 0) & (cols < num_bins)
        r, c = np.nonzero(valid)
        ref[r, c] = unpadded[r, cols[r, c]]
        ref[len(win):] = pm.gextract_matrix(exprs, intervs.iloc[len(win):], iterator=iterator)

        starts = intervs["start"].to_numpy()[:, None] + np.arange(num_bins) * iterator
        lengths = intervs["chrom"].map(chrom_length).to_numpy()[:, None]
        np.testing.assert_array_equal((starts >= 0) & (starts + iterator <= lengths),
                                      np.vstack([valid, np.ones((len(intervs) - len(win), num_bins), bool)]))
        assert not np.isnan(ref[: len(win)][valid][:, 0]).all()

        a = pm.gextract_matrix(exprs, intervs, iterator=iterator, pad=True)
        np.testing.assert_array_equal(a, ref)
        np.testing.assert_array_equal(pm.gextract_matrix("gxmat_vsum", intervs, iterator=iterator, pad=True),
                                      ref[:, :, 2])
        # a bin inside has the value of gextract for that bin as an iterator interval
        if iterator > 1:
            in_win = np.flatnonzero(valid.any(axis=1))
            np.testing.assert_array_equal(
                bin_reference(exprs, inside.iloc[in_win].reset_index(drop=True), iterator), unpadded[in_win])

        # the same in many chunks, in one process and with the rows of forked kids
        with monkeypatch.context() as mp:
            mp.setitem(pm.CONFIG, "max_data_size", 3 * num_bins)
            np.testing.assert_array_equal(pm.gextract_matrix(exprs, intervs, iterator=iterator, pad=True), ref)
        with monkeypatch.context() as mp:
            mp.setitem(pm.CONFIG, "multitasking", True)
            mp.setitem(pm.CONFIG, "min_scope4process", 0)
            np.testing.assert_array_equal(pm.gextract_matrix(exprs, intervs, iterator=iterator, pad=True), ref)
        monkeypatch.setitem(pm.CONFIG, "multitasking", False)
        np.testing.assert_array_equal(pm.gextract_matrix(exprs, intervs, iterator=iterator, pad=True), ref)
        # float32 written in place, and a caller variable (evaluated in Python)
        out = np.zeros((len(intervs), num_bins, len(exprs)), dtype=np.float32)
        from pymisha import extract
        extract._gextract_matrix(exprs, intervs, iterator, None, {}, out=out, pad=True)
        np.testing.assert_array_equal(out, ref.astype(np.float32))
        scale = 3.0
        np.testing.assert_array_equal(pm.gextract_matrix("dense_track * scale", intervs, iterator=iterator, pad=True),
                                      ref[:, :, 0] * scale)
    finally:
        pm.gvtrack_rm("gxmat_vsum")
        pm.gvtrack_rm("gxmat_vmax")


def test_pad_bins_outside_or_across_a_chromosome_end_are_nan():
    length = chrom_length("chr2")
    intervs = pd.DataFrame({"chrom": ["chr2", "chr2", "chr2", "chr2", "chr1", "chr2"],
                            "start": [length - 5, length + 100, -200, -95, 1000, length - 100],
                            "end": [length + 95, length + 200, -100, 5, 1100, length]})
    m = pm.gextract_matrix(["dense_track", "sparse_track"], intervs, iterator=10, pad=True)
    assert np.isnan(m[:4]).all()
    np.testing.assert_array_equal(m[4:], pm.gextract_matrix(["dense_track", "sparse_track"], intervs.iloc[4:],
                                                            iterator=10))
    assert not np.isnan(m[5, :, 0]).any()
    # every window outside its chromosome
    assert np.isnan(pm.gextract_matrix("dense_track", intervs.iloc[:4], iterator=10, pad=True)).all()


def test_pad_rows_inside_are_extracted_as_without_pad(monkeypatch):
    from pymisha import extract

    calls = []
    real = extract.gextract
    monkeypatch.setattr(extract, "gextract", lambda *a, **k: calls.append((a, k)) or real(*a, **k))
    for align, iterator in ((10, 10), (1, 7)):
        intervs = windows(210, align=align)
        calls.clear()
        m = pm.gextract_matrix(["dense_track", "sparse_track"], intervs, iterator=iterator)
        without = list(calls)
        calls.clear()
        np.testing.assert_array_equal(pm.gextract_matrix(["dense_track", "sparse_track"], intervs, iterator=iterator,
                                                         pad=True), m)
        assert len(calls) == len(without)
        for (a1, k1), (a2, k2) in zip(calls, without, strict=True):
            pd.testing.assert_frame_equal(a1[1], a2[1])
            assert k1.keys() == k2.keys()
            for x, y in zip(k1["_sink"][1:], k2["_sink"][1:], strict=True):
                np.testing.assert_array_equal(x, y)


def test_pad_matches_the_signals_of_a_padded_window_dataset():
    from pymisha import ml

    length = chrom_length("chr2")
    loci = pd.DataFrame({"chrom": ["chr2", "chr2", "chr2", "chr1"], "start": [length - 100, 30, 150000, 10],
                         "end": [length - 99, 31, 150001, 11]})
    with pm.gwith_config(multitasking=False):
        ds = ml.WindowDataset(loci, ["dense_track", "sparse_track"], width=700, signal_width=490, binsize=70,
                              pad=True)
        _, y, meta = ds[0]
        sig = meta[["chrom", "signal_start", "signal_end"]].set_axis(["chrom", "start", "end"], axis=1)
        m = pm.gextract_matrix(["dense_track", "sparse_track"], sig, iterator=70, pad=True)
    assert np.isnan(m).any() and not np.isnan(m[:, :, 0]).all()
    np.testing.assert_array_equal(m.astype(np.float32).transpose(0, 2, 1), y)


def test_pad_chromosome_names():
    length = chrom_length("chr2")
    intervs = pd.DataFrame({"chrom": ["2", "chr2", "1"], "start": [length - 45, length - 45, -30],
                            "end": [length + 55, length + 55, 70]})
    m = pm.gextract_matrix("dense_track", intervs, iterator=10, pad=True)
    np.testing.assert_array_equal(m[0], m[1])
    assert not np.isnan(m[0, :4]).any() and np.isnan(m[0, 4:]).all()
    assert np.isnan(m[2, :3]).all() and not np.isnan(m[2, 3:]).any()
    for chroms in (intervs["chrom"].astype("category"), pd.Series([2, 2, 1])):
        np.testing.assert_array_equal(pm.gextract_matrix("dense_track", intervs.assign(chrom=chroms), iterator=10,
                                                         pad=True), m)


def test_pad_checks():
    edge = pd.DataFrame({"chrom": ["chr2"], "start": [-5], "end": [95]})
    for bad in (1, "yes", None, np.nan):
        with pytest.raises(ValueError, match="pad must be True or False"):
            pm.gextract_matrix("dense_track", edge, pad=bad)
    with pytest.raises(Exception, match='Chromosome "chrZ" does not exist'):
        pm.gextract_matrix("dense_track", pd.DataFrame({"chrom": ["chrZ"], "start": [-5], "end": [95]}), pad=True)
    with pytest.raises(ValueError, match="same positive width"):
        pm.gextract_matrix("dense_track", pd.DataFrame({"chrom": ["chr2", "chr2"], "start": [-5, 0],
                                                        "end": [95, 50]}), pad=True)
    # without pad, gextract's errors
    with pytest.raises(Exception, match="start coordinate must be greater or equal than zero"):
        pm.gextract_matrix("dense_track", edge)
    with pytest.raises(Exception, match="start coordinate must be greater or equal than zero"):
        pm.gextract_matrix("dense_track", edge, iterator=10)
