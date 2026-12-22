import numpy as np
import pytest

from pymisha._model_vt import bins_of, plan_frames, plan_grid


def _whole(size):
    return np.array([0]), np.array([0]), np.array([size]), np.array([size])


def _tgseq2f_bins(size, seq_len, span, stride, bin_size, tile_offset=0):
    """tgseq2f's _generate_windows, output_slice and merge_predictions over a whole chromosome.

    Returns {bin start: (pred_start, output bin index, seq_start)}.
    """
    def pred_center(a, b):
        return (a + b) // 2 // bin_size * bin_size

    region_end = size // bin_size * bin_size
    tiles = []
    for ps in range(tile_offset, region_end, stride):
        pe = min(ps + span, region_end)
        if ps < pe:
            tiles.append((ps, pe, pred_center(ps, pe) - seq_len // 2))
    cands = {}
    for ps, pe, seq_start in tiles:
        out_start = pred_center(ps, pe) - span // 2
        lo = (ps - out_start) // bin_size
        for i, b in enumerate(range(ps, pe, bin_size)):
            twice_dist = abs(2 * b + bin_size - 2 * pred_center(ps, pe))
            cands.setdefault(b, []).append((twice_dist, ps, lo + i, seq_start))
    return {b: min(v)[1:] for b, v in cands.items()}


def test_grid_full_span_each_bin_once():
    w = plan_grid(*_whole(10_000), 2048, 1024, 1024, 32)
    assert list(w.pred_start) == list(range(0, 9217, 1024))
    assert w.pred_end[-1] == 9984
    assert w.seq_start[-1] == (9216 + 9984) // 2 // 32 * 32 - 1024
    c, s, e, win, idx, _ = bins_of(w, 1024, 32, np.array([10_000]))
    assert list(s) == list(range(0, 9984, 32))
    assert np.all(e - s == 32)


def test_grid_stride_smaller_nearest_centre():
    w = plan_grid(*_whole(10_000), 2048, 1024, 512, 32)
    c, s, e, win, idx, _ = bins_of(w, 1024, 32, np.array([10_000]))
    assert len(np.unique(s)) == len(s)
    # bin 608-640 (centre 624): span 0-1024 (centre 512) is nearer than 512-1536 (centre 1024)
    i = np.searchsorted(s, 608)
    assert (w.pred_start[win[i]], w.pred_end[win[i]], idx[i]) == (0, 1024, 608 // 32)
    # bin 800-832 (centre 816): span 512-1536 is nearer
    i = np.searchsorted(s, 800)
    assert (w.pred_start[win[i]], w.pred_end[win[i]], idx[i]) == (512, 1536, (800 - 512) // 32)


def test_grid_nearest_centre_tie_lower_start():
    # stride 480: spans 0-1024 (centre 512) and 480-1504 (centre 992); bin 736-768 is 240 from both
    w = plan_grid(*_whole(10_000), 2048, 1024, 480, 32)
    c, s, e, win, idx, _ = bins_of(w, 1024, 32, np.array([10_000]))
    i = np.searchsorted(s, 736)
    assert (w.pred_start[win[i]], idx[i]) == (0, 736 // 32)
    i = np.searchsorted(s, 768)
    assert (w.pred_start[win[i]], idx[i]) == (480, (768 - 480) // 32)


@pytest.mark.parametrize("size", [10_000, 7_777, 50_016])
@pytest.mark.parametrize("stride", [1024, 512, 480])
def test_grid_matches_tgseq2f(size, stride):
    w = plan_grid(*_whole(size), 2048, 1024, stride, 32)
    c, s, e, win, idx, _ = bins_of(w, 1024, 32, np.array([size]))
    got = {int(b): (int(w.pred_start[k]), int(i), int(w.seq_start[k]))
           for b, k, i in zip(s, win, idx, strict=True)}
    assert got == _tgseq2f_bins(size, 2048, 1024, stride, 32)


@pytest.mark.parametrize("size", [10_000, 7_777, 50_016])
@pytest.mark.parametrize("stride", [1024, 512, 480])
@pytest.mark.parametrize("where", ["first bin", "middle", "last bin"])
def test_grid_offset_matches_tgseq2f(size, stride, where):
    offset = {"first bin": 32, "middle": stride // 2 // 32 * 32, "last bin": stride - 32}[where]
    w = plan_grid(*_whole(size), 2048, 1024, stride, 32, offset)
    assert w.pred_start[0] == offset
    c, s, e, win, idx, _ = bins_of(w, 1024, 32, np.array([size]))
    got = {int(b): (int(w.pred_start[k]), int(i), int(w.seq_start[k]))
           for b, k, i in zip(s, win, idx, strict=True)}
    assert got == _tgseq2f_bins(size, 2048, 1024, stride, 32, offset)
    assert s[0] == offset       # the bins before the first window are in none


def test_grid_offset_past_the_chromosome_end():
    sizes = np.array([1000])
    # the first window would start at 992, the end rounded down to a bin: no window, no bin
    w = plan_grid(*_whole(1000), 2048, 1024, 1024, 32, 992)
    assert w.pred_start.size == 0
    _assert_empty(bins_of(w, 1024, 32, sizes))
    w = plan_grid(*_whole(1000), 2048, 1024, 1024, 32, 960)
    assert list(zip(w.pred_start, w.pred_end, strict=True)) == [(960, 992)]


def test_grid_offset_scope_pieces():
    size = 50_000
    full = plan_grid(*_whole(size), 2048, 1024, 512, 32, 96)
    w = plan_grid(np.array([0, 0, 1]), np.array([3000, 3100, 0]), np.array([3500, 4000, 800]),
                  np.array([size, 900]), 2048, 1024, 512, 32, 96)
    on0 = w.chrom == 0
    assert list(w.pred_start[on0]) == [2144, 2656, 3168, 3680]
    assert set(zip(w.pred_start[on0], w.seq_start[on0], strict=True)) <= \
        set(zip(full.pred_start, full.seq_start, strict=True))
    # chromosome 1 ends at 896: span 608-896 is cut, 96-896 too
    assert list(zip(w.pred_start[~on0], w.pred_end[~on0], strict=True)) == [(96, 896), (608, 896)]


def test_grid_scope_pieces():
    size = 50_000
    full = plan_grid(*_whole(size), 2048, 1024, 512, 32)
    w = plan_grid(np.array([0, 0, 1]), np.array([3000, 3100, 700]), np.array([3500, 4000, 800]),
                  np.array([size, 900]), 2048, 1024, 512, 32)
    on0 = w.chrom == 0
    assert list(w.pred_start[on0]) == [2048, 2560, 3072, 3584]
    got = set(zip(w.pred_start[on0], w.seq_start[on0], strict=True))
    assert got <= set(zip(full.pred_start, full.seq_start, strict=True))
    # chromosome 1 ends at 896: span 512-896 is cut, 0-896 too
    assert list(zip(w.pred_start[~on0], w.pred_end[~on0], strict=True)) == [(0, 896), (512, 896)]


def test_frame_short_one_window_centred():
    w, frame = plan_frames(np.array([0]), np.array([1000]), np.array([1064]), np.array([10_000]),
                           2048, 1024, 1024, 32)
    assert len(frame) == 1 and frame[0] == 0
    assert w.seq_start[0] == 1032 - 1024
    c, s, e, win, idx, _ = bins_of(w, 1024, 32, np.array([10_000]))
    cover = (e > 1000) & (s < 1064)
    assert list(idx[cover]) == [15, 16]
    assert list(s[cover]) == [1000, 1032]


def test_frame_long_symmetric():
    w, frame = plan_frames(np.array([0]), np.array([2000]), np.array([5000]), np.array([10_000]),
                           2048, 1024, 1024, 32)
    centre = 3500
    assert list(frame) == [0, 0, 0]
    assert list(w.seq_start + 1024) == [centre - 1024, centre, centre + 1024]
    assert list(w.pred_start) == [centre - 1536, centre - 512, centre + 512]
    c, s, e, win, idx, _ = bins_of(w, 1024, 32, np.array([10_000]))
    assert np.all((s - centre) % 32 == 0)
    assert len(np.unique(s)) == len(s)
    assert s[0] == centre - 1536 and e[-1] == centre + 1536


def test_bins_past_end_dropped():
    w = plan_grid(*_whole(1000), 2048, 1024, 1024, 32)
    c, s, e, win, idx, _ = bins_of(w, 1024, 32, np.array([1000]))
    assert e[-1] == 992
    w, frame = plan_frames(np.array([0]), np.array([900]), np.array([1000]), np.array([1000]),
                           2048, 1024, 1024, 32)
    c, s, e, win, idx, _ = bins_of(w, 1024, 32, np.array([1000]))
    assert s.min() >= 0 and e.max() <= 992
    assert np.all((s - 950) % 32 == 0)


def test_adjacent_frames_stay_with_their_frame():
    # centres 1050, 1400 and 1720: all spans overlap; the first grid differs from the other two,
    # the second and third share a grid (1720 - 1400 = 10 bins)
    chrom = np.array([0, 0, 0])
    start = np.array([1000, 1100, 1700])
    end = np.array([1100, 1700, 1740])
    sizes = np.array([10_000])
    w, frame = plan_frames(chrom, start, end, sizes, 2048, 1024, 256, 32)
    c, s, e, win, idx, g = bins_of(w, 1024, 32, sizes, group=frame)
    assert np.array_equal(g, frame[win])
    for f in range(3):
        wf, ff = plan_frames(chrom[f:f + 1], start[f:f + 1], end[f:f + 1], sizes, 2048, 1024, 256, 32)
        alone = bins_of(wf, 1024, 32, sizes, group=ff)
        mine = g == f
        assert np.array_equal(s[mine], alone[1])
        assert np.array_equal(idx[mine], alone[4])
        assert np.array_equal(w.seq_start[win[mine]], wf.seq_start[alone[3]])
    # without groups, frames sharing a grid compete: fewer bins than with groups
    no_group = bins_of(w, 1024, 32, sizes)
    assert len(no_group[1]) < len(s)
    assert np.all(no_group[5] == 0)


def _assert_empty(out):
    assert len(out) == 6
    for a in out:
        assert a.size == 0 and a.dtype == np.int64


def test_no_bins_survive():
    sizes = np.array([1000])
    # scope inside the last partial bin (992-1000): no window
    w = plan_grid(np.array([0]), np.array([993]), np.array([1000]), sizes, 2048, 1024, 1024, 32)
    assert w.pred_start.size == 0 and w.pred_start.dtype == np.int64
    _assert_empty(bins_of(w, 1024, 32, sizes))
    # frame wholly past the chromosome end: windows, but no bin inside the chromosome
    w, frame = plan_frames(np.array([0]), np.array([3000]), np.array([3064]), sizes, 2048, 1024, 1024, 32)
    assert w.pred_start.size == 1
    _assert_empty(bins_of(w, 1024, 32, sizes, group=frame))
    # no frames at all
    none = np.array([], dtype=np.int64)
    w, frame = plan_frames(none, none, none, sizes, 2048, 1024, 1024, 32)
    assert frame.size == 0
    _assert_empty(bins_of(w, 1024, 32, sizes, group=frame))
