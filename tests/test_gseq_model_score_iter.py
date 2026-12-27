"""gseq_model_score_iter: a model's output on a stream of supplied sequences, in batches."""
import gc
import weakref

import numpy as np
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm

_LEN, _BINS, _BIN = 8, 2, 4
_SEQS = ["".join(s) for s in np.random.default_rng(60427).choice(list("ACGTN"), size=(7, _LEN))]
_SEQS[5] = _SEQS[0]      # the same sequence in two batches of 3
_CODES = pm.gseq_onehot(_SEQS, codes=True)
_HEADS = ["idx", "gc"]


def _model(batch_size=3, cls=GcModel, **attrs):
    m = cls(_LEN, _BINS, _BIN)
    m.batch_size = batch_size
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def _eager(seqs=_SEQS, heads=_HEADS):
    return pm.gseq_model_score(_model(), sequences=seqs, heads=heads)


class _Source:
    """``items`` one at a time; ``read`` counts them. Fails when more than ``limit`` are read."""

    def __init__(self, items, limit=None):
        self.items, self.limit, self.read = items, limit, 0

    def __iter__(self):
        for item in self.items:
            assert self.limit is None or self.read < self.limit, "read ahead"
            self.read += 1
            yield item


@pytest.mark.parametrize("rows", [_SEQS, list(_CODES), list(_CODES.astype(np.uint8)), _CODES,
                                  [_CODES[0].astype(np.uint8), *_CODES[1:]], np.array(_SEQS)])
def test_batches_concatenate_to_eager_scores(rows):
    model = _model()
    got = list(pm.gseq_model_score_iter(model, iter(rows), heads=_HEADS))
    assert [g.shape for g in got] == [(3, 2, 2), (3, 2, 2), (1, 2, 2)]
    assert all(type(g) is np.ndarray for g in got)
    np.testing.assert_array_equal(np.concatenate(got), _eager())
    assert model.calls == 3


def test_all_heads_and_exact_multiple():
    got = list(pm.gseq_model_score_iter(_model(), _SEQS[:6]))
    assert [len(g) for g in got] == [3, 3]
    np.testing.assert_array_equal(np.concatenate(got), _eager(_SEQS[:6], None))


def test_default_batch_size_is_64():
    model = GcModel(_LEN, _BINS, _BIN)
    assert [len(g) for g in pm.gseq_model_score_iter(model, ["A" * _LEN] * 70)] == [64, 6]


@pytest.mark.parametrize("rows", [_SEQS, list(_CODES)])
def test_reads_one_batch_at_a_time(rows):
    source = _Source(rows, limit=3)
    stream = pm.gseq_model_score_iter(_model(), source)
    assert source.read == 0
    next(stream)
    assert source.read == 3
    source.limit = 6
    next(stream)
    assert source.read == 6


@pytest.mark.parametrize("stop", ["close", "break"])
def test_nothing_is_read_after_the_caller_stops(stop):
    source = _Source(_SEQS, limit=3)
    stream = pm.gseq_model_score_iter(_model(), source)
    for _ in stream:
        break
    if stop == "close":
        stream.close()
        assert list(stream) == []
    del stream
    gc.collect()
    assert source.read == 3


def test_reused_buffer():
    def rows():
        buf = np.empty(_LEN, dtype=np.int8)
        for row in _CODES:
            buf[:] = row
            yield buf
        buf[:] = 0

    got = np.concatenate(list(pm.gseq_model_score_iter(_model(), rows(), heads=_HEADS)))
    np.testing.assert_array_equal(got, _eager())


def test_no_reference_to_earlier_batches():
    refs = []

    def rows():
        for row in _CODES:
            row = row.copy()
            refs.append(weakref.ref(row))
            yield row

    stream = pm.gseq_model_score_iter(_model(), rows())
    first = weakref.ref(next(stream))
    gc.collect()
    assert first() is None
    next(stream)
    gc.collect()
    assert all(r() is None for r in refs[:3])


def test_empty_input():
    model = _model()
    assert list(pm.gseq_model_score_iter(model, [])) == []
    assert list(pm.gseq_model_score_iter(model, iter([]), heads=["gc"])) == []
    assert list(pm.gseq_model_score_iter(model, np.zeros((0, 0), np.int8))) == []
    assert model.calls == 0


@pytest.mark.parametrize("model, heads, match", [
    (_model(), ["zz"], "'zz' is not a head"),
    (_model(), "gc", "heads must be"),
    (_model(seq_len=0), None, "seq_len must be a positive"),
    (object(), None, "no seq_len"),
    *[(_model(batch_size=b), None, "batch_size must be a positive") for b in (0, -1, 2.5, None, "3", True)],
])
def test_bad_model_or_heads(model, heads, match):
    for rows in ([], _SEQS):
        source = _Source(rows, limit=0)
        stream = pm.gseq_model_score_iter(model, source, heads=heads)    # no error before next()
        with pytest.raises(ValueError, match=match):
            next(stream)


@pytest.mark.parametrize("bad, match", [
    ("ACGT", "row 4 is 4 bp long"),
    (_CODES[0], "all strings or all arrays of codes; row 4"),
    (None, "all strings or all arrays of codes; row 4"),
])
def test_bad_row_of_a_string_stream(bad, match):
    _check_bad_row(_SEQS, bad, match)


@pytest.mark.parametrize("bad, match", [
    (_CODES[0][:4], r"seq_len=8 \(row 4\)"),
    (_CODES[:2], r"seq_len=8 \(row 4\)"),
    (np.int8(1), r"seq_len=8 \(row 4\)"),
    (_CODES[0].astype(np.int64), r"int8 or uint8 array \(row 4\)"),
    (np.zeros(_LEN), r"int8 or uint8 array \(row 4\)"),
    (np.full(_LEN, 5, np.int8), "row 4 has a code outside"),
    (np.full(_LEN, 200, np.uint8), "row 4 has a code outside"),
    (_SEQS[0], "all strings or all arrays of codes; row 4"),
])
def test_bad_row_of_a_code_stream(bad, match):
    _check_bad_row(list(_CODES), bad, match)


def _check_bad_row(rows, bad, match):
    """Row 4, in the second batch, is ``bad``: the first batch is yielded, nothing past the row
    is read."""
    source = _Source([*rows[:4], bad, *rows[5:]], limit=5)
    stream = pm.gseq_model_score_iter(_model(), source)
    assert len(next(stream)) == 3
    with pytest.raises(ValueError, match=match):
        next(stream)


@pytest.mark.parametrize("rows", [[*_SEQS[:3], _CODES[3]], [*_CODES[:3], _SEQS[3]]])
def test_kinds_do_not_mix_between_batches(rows):
    stream = pm.gseq_model_score_iter(_model(), rows)
    next(stream)
    with pytest.raises(ValueError, match="all strings or all arrays of codes; row 3"):
        next(stream)


@pytest.mark.parametrize("sequences", [_SEQS[0], _SEQS[0].encode(), 3, None])
def test_not_an_iterable_of_rows(sequences):
    with pytest.raises(ValueError, match="gseq_model_score_iter: sequences must be an iterable"):
        next(pm.gseq_model_score_iter(_model(), sequences))


def test_one_code_row_is_not_an_iterable_of_rows():
    with pytest.raises(ValueError, match=r"\(row 0\)"):
        next(pm.gseq_model_score_iter(_model(), _CODES[0]))


def test_probed_model():
    model = _model(cls=ProbedGcModel)
    got = np.concatenate(list(pm.gseq_model_score_iter(model, _SEQS, heads=_HEADS)))
    np.testing.assert_array_equal(got, _eager())
    assert model.calls == 4      # the probe of the bin count and three batches


def test_cache_key_between_streams():
    model = _model(cache_key=("iter", 1))
    first = np.concatenate(list(pm.gseq_model_score_iter(model, _SEQS)))
    assert model.windows == 6      # one sequence repeats, in another batch
    again = np.concatenate(list(pm.gseq_model_score_iter(model, list(_CODES))))
    assert model.windows == 6
    np.testing.assert_array_equal(again, first)
    model.cache_key = ("iter", 2)
    np.testing.assert_array_equal(np.concatenate(list(pm.gseq_model_score_iter(model, _SEQS))), first)
    assert model.windows == 12


def test_without_database():
    class Acgt(GcModel):
        bin_size = None

        def __init__(self):
            self.seq_len, self.bins, self.batch_size = _LEN, 1, 2
            self.track_names = ["gc"]

        def score(self, codes):
            assert codes.max() < 4
            return ((codes == 1) | (codes == 2)).sum(axis=1)[:, None, None].astype(float)

    pm.gdb_unload()
    try:
        got = list(pm.gseq_model_score_iter(Acgt(), ["GGGGAAAA", "A" * 8, "C" * 8]))
    finally:
        pm.gdb_init(str(TESTDB_ROOT))
    assert [g.tolist() for g in got] == [[[[4.0]], [[0.0]]], [[[8.0]]]]


def test_torch_model_and_rows():
    torch = pytest.importorskip("torch")

    class TorchGc(GcModel):
        def score(self, codes):
            return torch.as_tensor(super().score(codes)).to(torch.bfloat16)

    model = TorchGc(_LEN, _BINS, _BIN)
    model.batch_size = 3
    for rows in (_SEQS, torch.as_tensor(_CODES.copy())):
        got = list(pm.gseq_model_score_iter(model, rows, heads=_HEADS))
        assert all(type(g) is np.ndarray and g.dtype == np.float32 for g in got)
        np.testing.assert_array_equal(np.concatenate(got), _eager())


class _NotReadable:
    def __array__(self, *args, **kwargs):
        raise TypeError("can't convert cuda:0 device type tensor to numpy")


@pytest.mark.parametrize("good, bad", [
    (_SEQS, b"A" * _LEN),
    (list(_CODES), b"A" * _LEN),
    (list(_CODES), [[1], [1, 2]]),
    (list(_CODES), _NotReadable()),
])
def test_unreadable_row_is_named(good, bad):
    stream = pm.gseq_model_score_iter(_model(), [*good[:4], bad, *good[5:]])
    assert len(next(stream)) == 3
    with pytest.raises(ValueError, match="row 4") as err:
        next(stream)
    if not isinstance(good[0], str):         # a string stream refuses the row itself
        assert err.value.__cause__ is not None
