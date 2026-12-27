"""Reading the windows of a model virtual track and scoring them."""
import numpy as np
import pandas as pd
import pytest
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha._model_vt import Windows, model_geometry, resolve_stride, run_model, window_codes

_NAMES = ["chr1", "chr2", "chrX"]
_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def _windows(chrom, seq_start):
    chrom, seq_start = np.asarray(chrom), np.asarray(seq_start)
    return Windows(chrom, seq_start, seq_start, seq_start)


def _expected(seqs):
    return np.array([[_CODE.get(b, 4) for b in s.upper()] for s in seqs], dtype=np.int8)


def test_codes_match_gseq_extract():
    rng = np.random.default_rng(60427)
    seq_len = 200
    chrom = rng.integers(0, 3, 50)
    size = np.array([500000, 300000, 200000])
    start = rng.integers(0, size[chrom] - seq_len)
    codes = window_codes(_windows(chrom, start), _NAMES, seq_len)
    assert codes.dtype == np.int8 and codes.shape == (50, seq_len)
    seqs = pm.gseq_extract(pd.DataFrame({"chrom": [_NAMES[c] for c in chrom], "start": start,
                                         "end": start + seq_len}))
    np.testing.assert_array_equal(codes, _expected(seqs))


def test_codes_past_end_are_four():
    seq_len = 100
    codes = window_codes(_windows([0, 1], [-30, 300000 - 40]), _NAMES, seq_len)
    seqs = pm.gseq_extract(pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [0, 299960],
                                         "end": [70, 300000]}))
    assert (codes[0, :30] == 4).all() and (codes[1, 40:] == 4).all()
    np.testing.assert_array_equal(codes[0, 30:], _expected(seqs[:1])[0])
    np.testing.assert_array_equal(codes[1, :40], _expected(seqs[1:])[0])
    assert (codes[1, :40] >= 0).all() and (codes[1, :40] <= 4).all()


def _codes_from_onehot(w, names, seq_len):
    """The codes as window_codes made them from the one-hot encoding of gseq_onehot (pad=True):
    channel c set gives c, no channel 4."""
    from pymisha import _pymisha

    n = len(w.chrom)
    onehot = np.empty((n, 4, seq_len), dtype=np.int8)
    _pymisha.pm_seq_onehot(list(names), np.asarray(w.chrom, dtype=np.int32), np.asarray(w.seq_start, dtype=np.int64),
                           np.zeros(n, dtype=np.uint8), onehot, True)
    codes = (onehot * np.arange(1, 5, dtype=np.int8)[:, None]).sum(axis=1, dtype=np.int8) - 1
    codes[codes < 0] = 4
    return codes


def _scattered_windows(seq_len, sizes, n=40):
    """n windows on random chromosomes in random order, some across or past either end."""
    rng = np.random.default_rng(60427)
    chrom = rng.integers(0, len(sizes), n)
    start = rng.integers(-seq_len, np.asarray(sizes)[chrom])
    start[:3] = [-seq_len - 7, -1, sizes[chrom[2]] + 5]
    return _windows(chrom, start)


@pytest.mark.parametrize("seq_len", [1, 63, 64, 65, 200, 4096])
def test_codes_match_onehot(seq_len):
    w = _scattered_windows(seq_len, [500000, 300000, 200000])
    codes = window_codes(w, _NAMES, seq_len)
    assert codes.dtype == np.int8 and codes.shape == (40, seq_len) and codes.flags["C_CONTIGUOUS"]
    np.testing.assert_array_equal(codes, _codes_from_onehot(w, _NAMES, seq_len))
    assert (codes[0] == 4).all() and (codes[2] == 4).all()


def test_codes_by_parts_and_without_read_ahead(monkeypatch):
    """Windows read a part at a time (parts of 10 windows under a budget of 8,192 bytes) and with
    the read-ahead off give the codes of the one-hot encoding."""
    from pymisha import _pymisha

    w = _scattered_windows(777, [500000, 300000, 200000], n=95)
    want = _codes_from_onehot(w, _NAMES, 777)
    _pymisha.pm_readahead_stats(True, 8192)
    try:
        np.testing.assert_array_equal(window_codes(w, _NAMES, 777), want)
    finally:
        _pymisha.pm_readahead_stats(True, 0)
    monkeypatch.setenv("PYMISHA_DISABLE_READAHEAD", "1")
    np.testing.assert_array_equal(window_codes(w, _NAMES, 777), want)


def test_codes_every_byte_value(tmp_path):
    """A sequence holding every byte value: A/a, C/c, G/g, T/t give 0..3, any other byte 4."""
    rng = np.random.default_rng(60427)
    seq = rng.permutation(np.repeat(np.arange(256, dtype=np.uint8), 8))
    (tmp_path / "seq").mkdir()
    (tmp_path / "tracks").mkdir()
    (tmp_path / "seq" / "chr1.seq").write_bytes(seq.tobytes())
    (tmp_path / "chrom_sizes.txt").write_text(f"chr1\t{len(seq)}\n")
    pm.gsetroot(str(tmp_path))
    code = np.full(256, 4, dtype=np.int8)
    for c, b in enumerate("ACGT"):
        code[ord(b)] = code[ord(b.lower())] = c
    for seq_len in (1, 64, 65, 300):
        w = _scattered_windows(seq_len, [len(seq)])
        pad = np.full(seq_len + 7, ord("N"), np.uint8)
        padded = np.concatenate([pad, seq, pad])
        want = np.stack([code[padded[s + seq_len + 7: s + 2 * seq_len + 7]] for s in w.seq_start])
        codes = window_codes(w, ["chr1"], seq_len)
        np.testing.assert_array_equal(codes, want)
        np.testing.assert_array_equal(codes, _codes_from_onehot(w, ["chr1"], seq_len))


def test_pm_seq_codes_checks():
    from pymisha import _pymisha

    c, s = np.zeros(2, dtype=np.int32), np.zeros(2, dtype=np.int64)
    read_only = np.empty((2, 10), dtype=np.int8)
    read_only.setflags(write=False)
    for out in (np.empty((2, 10), dtype=np.uint8), np.empty((2, 1, 10), dtype=np.int8),
                np.empty((10, 2), dtype=np.int8).T, read_only, [[0] * 10] * 2):
        with pytest.raises(Exception, match="out must"):
            _pymisha.pm_seq_codes(_NAMES, c, s, out)
    with pytest.raises(Exception, match="one element per window"):
        _pymisha.pm_seq_codes(_NAMES, c[:1], s, np.empty((2, 10), dtype=np.int8))
    with pytest.raises(Exception, match="out of range"):
        _pymisha.pm_seq_codes(_NAMES, np.array([0, 3], dtype=np.int32), s, np.empty((2, 10), dtype=np.int8))
    _pymisha.pm_seq_codes(_NAMES, c[:0], s[:0], np.empty((0, 10), dtype=np.int8))
    assert window_codes(_windows([], []), _NAMES, 10).shape == (0, 10)


def test_batches():
    m = GcModel(seq_len=40, bins=4, bin_size=8)
    out = run_model(m, _windows(np.zeros(1000, dtype=int), np.arange(1000) * 37), _NAMES)
    assert (m.calls, m.windows) == (16, 1000)
    assert out.shape == (1000, 4, 2)
    np.testing.assert_array_equal(out[:, :, 1], np.tile(np.arange(4.0), (1000, 1)))
    # each bin is the G/C count of its 8 bases, bins starting 4 bp into the window
    seqs = pm.gseq_extract(pd.DataFrame({"chrom": "chr1", "start": [37 * 999 + 4],
                                         "end": [37 * 999 + 36]}))[0].upper()
    np.testing.assert_array_equal(out[999, :, 0],
                                  [sum(b in "GC" for b in seqs[i:i + 8]) for i in range(0, 32, 8)])


def test_batch_size_attribute():
    m = GcModel(seq_len=40, bins=4, bin_size=8)
    m.batch_size = 10
    run_model(m, _windows(np.zeros(25, dtype=int), np.arange(25) * 100), _NAMES)
    assert m.calls == 3


def test_zero_windows_do_not_score():
    m = GcModel(seq_len=40, bins=4, bin_size=8)
    out = run_model(m, _windows(np.zeros(0, dtype=int), np.zeros(0, dtype=int)), _NAMES, bins=4)
    assert out.shape == (0, 4, 2) and out.dtype == np.float64 and m.calls == 0


def test_score_wrong_shape():
    m = GcModel(seq_len=40, bins=4, bin_size=8)
    m.score = lambda codes: np.zeros((len(codes), 4, 3))
    with pytest.raises(ValueError, match=r"expected \(5, 4, 2\)"):
        run_model(m, _windows(np.zeros(5, dtype=int), np.arange(5) * 100), _NAMES, bins=4)
    m.score = lambda codes: np.zeros((len(codes), 6, 2))
    with pytest.raises(ValueError, match="seq_len"):
        run_model(m, _windows(np.zeros(5, dtype=int), np.arange(5) * 100), _NAMES)


def test_score_nan_passes():
    m = GcModel(seq_len=40, bins=4, bin_size=8)
    m.score = lambda codes: np.full((len(codes), 4, 2), np.nan)
    out = run_model(m, _windows(np.zeros(70, dtype=int), np.arange(70) * 100), _NAMES)
    assert out.shape == (70, 4, 2) and np.isnan(out).all()


def test_model_geometry():
    m = ProbedGcModel(seq_len=40, bins=4, bin_size=8)
    assert model_geometry(m, "vt") == (40, 8, 4, 32) and m.calls == 1
    big = ProbedGcModel(seq_len=40, bins=4, bin_size=8)
    big.score = lambda codes: np.zeros((1, 6, 2))
    with pytest.raises(ValueError, match="vt.*exceeds its seq_len"):
        model_geometry(big, "vt")
    assert model_geometry(ProbedGcModel(seq_len=40, bins=3, bin_size=8), "vt") == (40, 8, 3, 24)
    bad = ProbedGcModel(seq_len=40, bins=4, bin_size=8)
    bad.bin_size = 0
    with pytest.raises(ValueError, match="vt.*bin_size"):
        model_geometry(bad, "vt")
    bad = ProbedGcModel(seq_len=40, bins=4, bin_size=8)
    bad.score = lambda codes: np.zeros((1, 4))
    with pytest.raises(ValueError, match=r"vt.*expected \(1, bins, 2\)"):
        model_geometry(bad, "vt")


def test_resolve_stride():
    assert resolve_stride({"stride": None}, 32, 8, "vt") == 32
    assert resolve_stride({"stride": 16}, 32, 8, "vt") == 16
    with pytest.raises(ValueError, match="vt.*larger than"):
        resolve_stride({"stride": 40}, 32, 8, "vt")


def test_score_gets_n_as_four():
    """N bases and positions past a chromosome end reach score as 4, never -1: a 4-row lookup
    fails on them."""
    seen = []

    class Recording(ProbedGcModel):
        def score(self, codes):
            seen.append(np.array(codes))
            return super().score(codes)

    m = Recording(2048, 32, 32)
    pm.gvtrack_create("pred", m, head="gc")
    try:
        # chr1 167280..217280 is N; chr2 ends at 300000 (past it the window is padded)
        scope = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [166000, 299000], "end": [168000, 300000]})
        pm.gextract("pred", scope, iterator=32)
    finally:
        pm.gvtrack_clear()
    codes = np.concatenate(seen[1:])        # the first call reads the model's geometry
    assert codes.min() >= 0 and codes.max() == 4
    assert set(np.unique(codes)) == {0, 1, 2, 3, 4}
    assert (np.concatenate(seen) != -1).all()
    with pytest.raises(IndexError):
        np.eye(4)[codes]
