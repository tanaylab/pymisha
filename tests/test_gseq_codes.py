"""Base codes from the genome or strings, and model scores without a database."""
import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel

import pymisha as pm
from pymisha import _model_vt


def test_string_codes():
    codes = pm.gseq_onehot(["AcGtN-", "tgnRyA"], codes=True)
    assert codes.dtype == np.int8
    assert codes.tolist() == [[0, 1, 2, 3, 4, 4], [3, 2, 4, 4, 4, 0]]
    with pytest.raises(ValueError, match="same length"):
        pm.gseq_onehot(["A", "AA"], codes=True)
    with pytest.raises(ValueError, match="dtype.*one-hot"):
        pm.gseq_onehot(["A"], codes=True, dtype=np.int8)
    for key in ("mask", "seq"):
        with pytest.raises(ValueError, match=key):
            pm.gseq_onehot(["A"], codes=True, **{key: "invalid"})


def _edges():
    iv = pd.DataFrame({"chrom": ["1"] * 3, "start": [-5, 1000, 499990],
                       "end": [27, 1032, 500022], "strand": [1, -1, -1]})
    return iv, pm.gintervals("1", [4, 1002], [9, 1010])


def test_codes_pad_mask_strand():
    iv, mask = _edges()
    with pytest.raises(ValueError, match="runs past"):
        pm.gseq_onehot(iv, codes=True)
    codes = pm.gseq_onehot(iv, codes=True, pad=True, mask=mask)
    assert codes.dtype == np.int8
    hot = pm.gseq_onehot(iv, pad=True, mask=mask)
    np.testing.assert_array_equal(codes, np.where(hot.any(axis=1), hot.argmax(axis=1), 4))
    assert (codes[1, 22:30] == 4).all()


def test_codes_match_unedited():
    pytest.importorskip("torch")
    iv, mask = _edges()
    ref = pm.gseq_extract_edited(iv, device="cpu", pad=True, mask=mask)
    np.testing.assert_array_equal(pm.gseq_onehot(iv, codes=True, pad=True, mask=mask), ref.numpy())


def test_sequences_without_database():
    pm.gdb_unload()
    try:
        model = GcModel(8, 2, 4)
        model.batch_size = 2
        _model_vt.model_geometry(model, "probe")
        model.calls = 0
        seqs = ["aaCGnTGC", "C" * 8, "N" * 8]
        scores = pm.gseq_model_score(model, sequences=seqs, heads=["idx", "gc"])
        assert model.calls == 2
        assert scores.shape == (3, 2, 2)
        codes = pm.gseq_onehot(seqs, codes=True)
        np.testing.assert_array_equal(scores, model.score(codes)[:, :, ::-1])
        for dtype in (np.int8, np.uint8):
            got = pm.gseq_model_score(model, sequences=codes.astype(dtype), heads=["idx", "gc"])
            np.testing.assert_array_equal(got, scores)
        assert pm.gseq_model_score(model, sequences=[], heads=["gc"]).shape == (0, 2, 1)
    finally:
        pm.gdb_init(str(TESTDB_ROOT))


def test_sequence_cache():
    model = GcModel(8, 2, 4)
    model.cache_key = object()
    _model_vt.model_geometry(model, "probe")
    model.windows = 0
    seqs = ["ACGT" * 2, "C" * 8, "acgt" * 2]
    ref = pm.gseq_model_score(model, sequences=seqs, heads=["gc"])
    assert model.windows == 2
    got = pm.gseq_model_score(model, sequences=pm.gseq_onehot(seqs, codes=True), heads=["gc"])
    np.testing.assert_array_equal(got, ref)
    assert model.windows == 2


def test_sequences_refused():
    model = GcModel(8, 2, 4)
    seqs = ["A" * 8]
    with pytest.raises(ValueError, match="exactly one"):
        pm.gseq_model_score(model)
    with pytest.raises(ValueError, match="exactly one"):
        pm.gseq_model_score(model, pm.gintervals("1", 0, 8), sequences=seqs)
    for kw, named in (({"edits": pd.DataFrame()}, "edits"), ({"anchor": None}, "anchor"),
                      ({"edits": pd.DataFrame(), "anchor": "start"}, "edits and anchor")):
        with pytest.raises(ValueError, match=f"{named} cannot be used with sequences"):
            pm.gseq_model_score(model, sequences=seqs, **kw)
    with pytest.raises(ValueError, match="sequence in row 1.*seq_len"):
        pm.gseq_model_score(model, sequences=[*seqs, "A"])
    with pytest.raises(ValueError, match="int8"):
        pm.gseq_model_score(model, sequences=np.zeros((2, 8)))
    with pytest.raises(ValueError, match="shape"):
        pm.gseq_model_score(model, sequences=np.zeros((2, 7), np.uint8))
    for value in (-1, 5):
        codes = np.zeros((2, 8), np.int8)
        codes[1, 5] = value
        with pytest.raises(ValueError, match="sequence in row 1"):
            pm.gseq_model_score(model, sequences=codes)


def test_sequences_share_window_cache():
    model = GcModel(32, 4, 8)
    model.cache_key = object()
    iv, _ = _edges()
    iv = iv.drop(columns="strand")
    scores = pm.gseq_model_score(model, iv)
    calls = model.calls
    codes = pm.gseq_onehot(iv, pad=True, codes=True)
    np.testing.assert_array_equal(pm.gseq_model_score(model, sequences=codes), scores)
    assert model.calls == calls


def test_the_minus_strand_does_not_triple_the_bytes():
    """The reverse complement is in blocks: two copies of every minus row at once was 3x."""
    import tracemalloc

    n, width = 500, 40000
    iv = pd.DataFrame({"chrom": ["chr1"] * n, "start": [1000] * n, "end": [1000 + width] * n,
                       "strand": [-1] * n})
    tracemalloc.start()
    out = pm.gseq_onehot(iv, codes=True, pad=True)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < n * width + (8 << 20)        # was n * width * 3
    hot = pm.gseq_onehot(iv, pad=True)
    np.testing.assert_array_equal(out, np.where(hot.sum(1) == 0, 4, hot.argmax(1)))


def test_an_unparsable_dtype_says_so():
    with pytest.raises(ValueError, match="Unsupported dtype"):
        pm.gseq_onehot(["ACGT"], codes=True, dtype="garbage")


def test_sequences_takes_what_gseq_onehot_takes():
    """A tuple, a Series, an array of strings and an array of codes are all the same input."""
    model = GcModel(16, 4, 2)
    seqs = ["ACGT" * 4, "GGCC" * 4]
    base = pm.gseq_model_score(model, sequences=seqs)
    for holder in (tuple(seqs), pd.Series(seqs), np.array(seqs), (s for s in seqs),
                   pm.gseq_onehot(seqs, codes=True), pm.gseq_onehot(seqs, codes=True).astype(np.uint8)):
        np.testing.assert_array_equal(pm.gseq_model_score(model, sequences=holder), base)
    with pytest.raises(ValueError, match="not one string"):
        pm.gseq_model_score(model, sequences=seqs[0])


def test_no_sequences_round_trips():
    """gseq_onehot of no windows gives (0, 0), which scores as no sequences."""
    model = GcModel(16, 4, 2)
    empty = pm.gseq_onehot([], codes=True)
    assert empty.shape == (0, 0)
    assert pm.gseq_model_score(model, sequences=empty).shape == (0, 4, 2)


def test_an_edited_sequence_scores_without_a_second_step():
    """gseq_extract_edited gives a tensor, which gseq_model_score takes as it is."""
    torch = pytest.importorskip("torch")
    model = GcModel(16, 4, 2)
    windows = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [1000, 2000], "end": [1016, 2016]})
    edits = pm.gseq_edit_implant(start=[5, 2], seqs=["GGG", "TTT"], row=[0, 1])
    edited = pm.gseq_extract_edited(windows, edits=edits, device="cpu")
    assert isinstance(edited, torch.Tensor)
    np.testing.assert_allclose(pm.gseq_model_score(model, sequences=edited),
                               pm.gseq_model_score(model, windows, edits=edits))


@pytest.mark.parametrize("codes", [False, True])
def test_no_intervals_is_not_an_error(codes):
    """Windows a filter emptied read as no sequences do, so a pipeline needs no special case."""
    shape = (0, 0) if codes else (0, 4, 0)
    empty = pd.DataFrame({"chrom": [], "start": [], "end": []})
    for x in (empty, pm.gintervals([], [], []), []):
        assert pm.gseq_onehot(x, codes=codes).shape == shape
    assert pm.gseq_onehot(empty, dtype="float32").dtype == np.float32 if not codes else True
    with pytest.raises(ValueError, match="same positive width"):
        pm.gseq_onehot(pd.DataFrame({"chrom": ["chr1"] * 2, "start": [0, 0], "end": [4, 5]}))
