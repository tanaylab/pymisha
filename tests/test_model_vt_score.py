"""Reading the windows of a model virtual track and scoring them."""
import numpy as np
import pandas as pd
import pytest
from _fake_models import GcModel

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
    m = GcModel(seq_len=40, bins=4, bin_size=8)
    assert model_geometry(m, "vt") == (40, 8, 4, 32) and m.calls == 1
    big = GcModel(seq_len=40, bins=4, bin_size=8)
    big.score = lambda codes: np.zeros((1, 6, 2))
    with pytest.raises(ValueError, match="vt.*exceeds its seq_len"):
        model_geometry(big, "vt")
    assert model_geometry(GcModel(seq_len=40, bins=3, bin_size=8), "vt") == (40, 8, 3, 24)
    bad = GcModel(seq_len=40, bins=4, bin_size=8)
    bad.bin_size = 0
    with pytest.raises(ValueError, match="vt.*bin_size"):
        model_geometry(bad, "vt")
    bad = GcModel(seq_len=40, bins=4, bin_size=8)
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

    class Recording(GcModel):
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
