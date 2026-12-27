"""Models that declare their number of output bins (``bins``) are not called to learn it."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm

_SEQS = ["ACGTACGTACGTACGT", "CCCCACGTACGTAAAA", "GGGGTTTTACGTACGT", "TTTTGGGGCCCCAAAA"]


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("bins") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(autouse=True)
def _clear():
    pm.gvtrack_clear()
    pm.gvtrack_cache_clear()
    yield
    pm.gvtrack_clear()
    pm.gvtrack_cache_clear()


class _Model:
    """Returns ``actual`` bins: head a the base code at the start of each bin, head b the bin
    index. ``form`` is "array" or "dict", ``bins`` is set only when given."""
    seq_len = 16
    bin_size = 2
    batch_size = 3

    def __init__(self, actual=4, form="array", **attrs):
        self.actual, self.form, self.calls = actual, form, []
        self.track_names = ["a", "b"]
        for k, v in attrs.items():
            setattr(self, k, v)

    def _heads(self, codes, heads):
        self.calls.append(len(codes))
        a = codes[:, :self.actual].astype(np.float32)
        out = {"a": a, "b": np.broadcast_to(np.arange(self.actual, dtype=np.float32), a.shape)}
        return {h: out[h] for h in heads} if self.form == "dict" else np.stack([out[h] for h in heads], axis=2)

    def score(self, codes):
        return self._heads(codes, self.track_names)


class _TakesHeads(_Model):
    def score(self, codes, heads):
        return self._heads(codes, heads)


class _AcgtOnly:
    seq_len, bins, track_names, batch_size = 16, 4, ["a", "b"], 3

    def __init__(self):
        self.calls = []

    def score(self, codes):
        assert (codes < 4).all(), "a base that is not A, C, G or T"
        self.calls.append(len(codes))
        return np.stack([codes[:, :4], codes[:, 4:8]], axis=2).astype(np.float32)


def _windows(n=4):
    start = 1000 + 100 * np.arange(n)
    return pm.gintervals("1", start, start + 16)


@pytest.mark.parametrize("unset", ["none", "absent"])
def test_acgt_only_scorer(unset):
    m = _AcgtOnly()
    if unset == "none":
        m.bin_size = None
    out = pm.gseq_model_score(m, sequences=_SEQS)
    assert m.calls == [3, 1] and out.shape == (4, 4, 2)
    np.testing.assert_array_equal(out[:, :, 0], pm.gseq_onehot(_SEQS, codes=True)[:, :4])
    for call in (lambda: pm.gseq_model_score(m, _windows()), lambda: pm.gseq_model_info(m),
                 lambda: pm.gseq_model_intervals(m, _windows()), lambda: pm.gvtrack_create("v", m, head="a"),
                 lambda: pm.gtrack_create_from_model(m)):
        with pytest.raises(ValueError, match="bin_size"):
            call()
    assert m.calls == [3, 1]
    assert pm.gseq_model_score(m, sequences=[]).shape == (0, 4, 2) and m.calls == [3, 1]


def test_an_ambiguous_base_is_still_code_4():
    m = _Model(bins=4)
    assert pm.gseq_model_score(m, sequences=["NACG" + "A" * 12])[0, :, 0].tolist() == [4, 0, 1, 2]
    assert m.calls == [1]


@pytest.mark.parametrize("bins", [True, np.True_, 0, -1, 4.0, 1.5, "4", [4]])
def test_bins_that_are_not_a_count(bins):
    m = _Model(bins=bins)
    for call in (lambda: pm.gseq_model_score(m, sequences=_SEQS), lambda: pm.gseq_model_info(m),
                 lambda: pm.gvtrack_create("v", m, head="a"), lambda: pm.gtrack_create_from_model(m)):
        with pytest.raises(ValueError, match="bins must be a positive integer"):
            call()
    assert not m.calls


@pytest.mark.parametrize("attrs", [{}, {"bins": None}])
def test_without_bins_one_call_learns_them(attrs):
    m = _Model(**attrs)
    for _ in range(2):
        assert pm.gseq_model_info(m)["bins"] == 4
    assert m.calls == [1]


def test_genomic_calls_do_not_learn_the_bins():
    m = _Model(bins=np.int64(4))
    info = pm.gseq_model_info(m)
    assert info == pm.gseq_model_info(_Model()) and type(info["bins"]) is int
    pm.gseq_model_intervals(m, _windows())
    pm.gvtrack_create("v", m, head="a")
    assert not m.calls
    assert pm.gseq_model_score(m, _windows()).shape == (4, 4, 2)
    assert m.calls == [3, 1]
    pm.gvtrack_create("w", _Model(), head="a")
    df = pm.gextract(["v", "w"], pm.gintervals("1", 1000, 1200), iterator=2)
    np.testing.assert_array_equal(df["v"], df["w"])


def test_span_checked_without_a_call():
    m = _Model(bins=9)
    calls = [lambda: pm.gseq_model_score(m, sequences=_SEQS), lambda: pm.gseq_model_score(m, _windows()),
             lambda: pm.gseq_model_info(m), lambda: pm.gseq_model_intervals(m, _windows()),
             lambda: pm.gvtrack_create("v", m, head="a"), lambda: pm.gtrack_create_from_model(m)]
    for call in calls:
        with pytest.raises(ValueError, match=r"9 bins of 2 bp = 18 bp\) exceeds its seq_len \(16\)"):
            call()
    assert not m.calls
    m.bins = 8      # the whole input
    assert pm.gseq_model_info(m)["output_span"] == 16
    pm.gvtrack_create("v", m, head="a")
    m.bins = 9      # after the virtual track was made
    with pytest.raises(ValueError, match="exceeds its seq_len"):
        pm.gextract("v", _windows())
    assert not m.calls


def test_no_span_without_a_bin_size():
    m = _Model(actual=12, bins=12, bin_size=None)
    assert pm.gseq_model_score(m, sequences=_SEQS).shape == (4, 12, 2)
    m.bin_size = 2
    with pytest.raises(ValueError, match="exceeds its seq_len"):
        pm.gseq_model_score(m, sequences=_SEQS)


@pytest.mark.parametrize("key", [None, "k"])
@pytest.mark.parametrize("heads", [None, ["b"]])
@pytest.mark.parametrize("form", ["array", "dict"])
@pytest.mark.parametrize("cls", [_Model, _TakesHeads])
def test_wrong_count_is_an_error(cls, form, heads, key):
    m = cls(actual=5, form=form, bins=4, cache_key=key)
    for kw in ({"sequences": _SEQS}, {"windows": _windows()}):
        m.calls.clear()
        with pytest.raises(ValueError, match="expected 4 bins, got 5"):
            pm.gseq_model_score(m, heads=heads, **kw)
        assert m.calls == [3]


@pytest.mark.parametrize("key", [None, "k"])
@pytest.mark.parametrize("form", ["array", "dict"])
def test_every_batch_is_checked(form, key):
    class Later(_Model):
        def score(self, codes):
            self.actual = 4 if not self.calls else 3
            return super().score(codes)

    m = Later(form=form, bins=4, cache_key=key)
    with pytest.raises(ValueError, match="expected 4 bins, got 3"):
        pm.gseq_model_score(m, sequences=_SEQS)
    assert m.calls == [3, 1]


def test_one_value_heads_are_repeated():
    class Counts(_Model):
        def score(self, codes, heads):
            self.calls.append(len(codes))
            out = {"a": codes[:, :4].astype(float), "b": codes.sum(axis=1).astype(float)}
            return {h: out[h] for h in heads}

    m = Counts(bins=4)
    total = pm.gseq_onehot(_SEQS, codes=True).sum(axis=1)
    want = np.repeat(total[:, None], 4, axis=1)
    np.testing.assert_array_equal(pm.gseq_model_score(m, sequences=_SEQS)[:, :, 1], want)
    # with no profile head among the heads scored, the declared count still holds
    np.testing.assert_array_equal(pm.gseq_model_score(m, sequences=_SEQS, heads=["b"])[:, :, 0], want)
    assert m.calls == [3, 1, 3, 1]


def test_bins_added_changed_and_removed():
    m = _Model()
    assert pm.gseq_model_info(m)["bins"] == 4 and m.calls == [1]
    m.actual = m.bins = 2
    assert pm.gseq_model_info(m)["bins"] == 2 and m.calls == [1]
    m.actual = m.bins = 3
    assert pm.gseq_model_info(m)["bins"] == 3 and m.calls == [1]
    assert pm.gseq_model_score(m, sequences=_SEQS).shape == (4, 3, 2)
    m.calls.clear()
    m.actual = 5
    del m.bins
    assert pm.gseq_model_info(m)["bins"] == 5 and m.calls == [1]


def test_stored_outputs_of_another_count_are_not_used():
    m = _Model(bins=4, cache_key="k")
    pm.gseq_model_score(m, sequences=_SEQS)
    m.actual = m.bins = 2       # the same object and cache_key
    assert pm.gseq_model_score(m, sequences=_SEQS).shape == (4, 2, 2)
    assert m.calls == [3, 1, 3, 1]
    other = _Model(actual=3, bins=3, cache_key="k")
    for model, n in ((other, 3), (m, 2), (other, 3)):
        out = pm.gseq_model_score(model, sequences=_SEQS)
        assert out.shape == (4, n, 2)
        np.testing.assert_array_equal(out[:, :, 1], np.tile(np.arange(n), (4, 1)))
    # some windows stored with one count and some with the other, in one call
    pm.gseq_model_score(m, sequences=_SEQS[:2])
    assert pm.gseq_model_score(other, sequences=_SEQS).shape == (4, 3, 2)


@pytest.mark.parametrize("first", ["declared", "learned"])
def test_equal_counts_share_stored_outputs(first):
    models = [_Model(bins=4, cache_key="k"), _Model(cache_key="k")]
    if first == "learned":
        models.reverse()
    a = pm.gseq_model_score(models[0], sequences=_SEQS)
    pm.gseq_model_info(models[1])
    models[1].calls.clear()
    np.testing.assert_array_equal(pm.gseq_model_score(models[1], sequences=_SEQS), a)
    assert not models[1].calls


class _Later(_Model):
    """The declared count in the first ``good`` calls, then one bin fewer."""
    good = 0

    def score(self, codes):
        self.actual = self.bins if len(self.calls) < self.good else self.bins - 1
        return super().score(codes)


def _genome_model(good):
    return _Later(seq_len=2048, bin_size=32, bins=32, batch_size=16, good=good)


@pytest.mark.parametrize("n", [1, 2])
@pytest.mark.parametrize("good", [0, 3])
def test_wrong_count_leaves_no_tracks(good, n):
    models = [_genome_model(good) for _ in range(n)]
    before = pm.gtrack_ls()
    with pytest.raises(ValueError, match="gtrack_create_from_model: .*expected 32 bins, got 31"):
        pm.gtrack_create_from_model(models if n > 1 else models[0], prefix="wrong_")
    pm.gdb_reload()
    assert pm.gtrack_ls() == before
    assert not list(Path(pm.gdb_info()["path"]).rglob("*wrong_*"))


def test_wrong_count_keeps_the_track_it_would_replace():
    pm.gtrack_create_sparse("kept_a", "", pd.DataFrame({"chrom": ["1"], "start": [0], "end": [10]}), [3.0])
    try:
        with pytest.raises(ValueError, match="expected 32 bins, got 31"):
            pm.gtrack_create_from_model(_genome_model(3), heads=["a"], prefix="kept_", overwrite=True)
        assert pm.gextract("kept_a", pm.gintervals("1", 0, 10), iterator="kept_a")["kept_a"].tolist() == [3.0]
    finally:
        pm.gtrack_rm("kept_a", force=True)


def test_wrong_count_in_a_rank(tmp_path):
    before = pm.gtrack_ls()
    with pytest.raises(ValueError, match="expected 32 bins, got 31"):
        pm.gtrack_create_from_model(_genome_model(3), prefix="wrong_", rank=0, world_size=1, staging=tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["rank-0.json"]      # the record of the failure
    with pytest.raises(ValueError, match="rank 0"):
        pm.gtrack_create_from_model_finish(tmp_path)
    assert pm.gtrack_ls() == before
