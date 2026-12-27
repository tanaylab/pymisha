"""Supplied sequences need an input length and a bin count, but no genomic scale."""
from types import SimpleNamespace

import numpy as np
import pytest

import pymisha as pm
from pymisha import _gpu_vt, _shared, variants

_HINT = r"no bin_size.*score supplied sequences.*gseq_model_score\(model, sequences="


class _Model:
    seq_len = 4
    track_names = ["first"]
    batch_size = 2

    def __init__(self):
        self.calls = []

    def score(self, codes):
        self.calls.append(len(codes))
        return codes[:, :2, None].astype(float)


@pytest.mark.parametrize("cached", [False, True])
def test_sequence_batches(cached):
    model = _Model()
    if cached:
        model.cache_key = object()
    seqs = ["ACGT", "CGTA", "GTAC", "acgt"]
    codes = pm.gseq_onehot(seqs, codes=True)
    for x in (seqs, codes):
        got = pm.gseq_model_score(model, sequences=x)
        np.testing.assert_array_equal(got, codes[:, :2, None])
    assert model.calls == ([1, 2, 1] if cached else [1, 2, 2, 2, 2])


def test_geometry_cache():
    model = _Model()
    assert pm.gseq_model_score(model, sequences=[]).shape == (0, 2, 1)
    with pytest.raises(ValueError, match=_HINT):
        pm.gseq_model_info(model)
    assert model.calls == [1]
    model.bin_size = 2
    pm.gseq_model_score(model, sequences=[])
    assert pm.gseq_model_info(model)["output_span"] == 4
    pm.gseq_model_score(model, sequences=[])
    assert model.calls == [1, 1]
    del model.bin_size
    with pytest.raises(ValueError, match=_HINT):
        pm.gseq_model_info(model)
    pm.gseq_model_score(model, sequences=[])
    assert model.calls == [1, 1, 1]


def test_an_unset_bin_size_scores_sequences():
    """None is how a scorer spells a bin_size it does not have."""
    model = _Model()
    model.bin_size = None
    assert pm.gseq_model_score(model, sequences=["ACGT"]).shape == (1, 2, 1)


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_a_bin_size_that_is_not_a_size_is_still_refused(size):
    """Unset is one thing; a size that cannot be one is a mistake, on either path."""
    model = _Model()
    model.bin_size = size
    for call in (lambda: pm.gseq_model_score(model, sequences=["ACGT"]),
                 lambda: pm.gseq_model_info(model)):
        with pytest.raises(ValueError, match="bin_size must be a positive integer"):
            call()


@pytest.mark.parametrize("size", [None, 0, -1, 1.5, True])
def test_no_usable_bin_size_is_refused_on_the_genome(size):
    model = _Model()
    model.bin_size = size
    with pytest.raises(ValueError, match="bin_size"):
        pm.gseq_model_info(model)


def test_genomic_calls_require_size():
    model = _Model()
    windows = pm.gintervals("1", 0, 4)
    pm.gseq_model_score(model, sequences=[])
    for call in (pm.gseq_model_score, pm.gseq_model_intervals):
        with pytest.raises(ValueError, match=_HINT):
            call(model, windows=windows)
    with pytest.raises(ValueError, match=_HINT):
        pm.gtrack_create_from_model(model)
    with pytest.raises(ValueError, match=_HINT):
        pm.gvtrack_create("pred", model)
    assert model.calls == [1]


def test_registered_model_loses_size():
    model = _Model()
    model.bin_size = 2
    pm.gvtrack_create("pred", model)
    try:
        del model.bin_size
        pm.gseq_model_score(model, sequences=[])
        with pytest.raises(ValueError, match=_HINT):
            pm.gextract("pred", pm.gintervals("1", 0, 4))
        with pytest.raises(ValueError, match=_HINT):
            variants._gvariants_model_keys(["pred"], {})
        # GPU planning and execution validate geometry before accessing device data.
        for grid in (True, False):
            resident = SimpleNamespace(_model_runs={})
            with pytest.raises(ValueError, match=_HINT):
                _gpu_vt.model_check(resident, ["pred"], None, None, None, grid)
            with pytest.raises(ValueError, match=_HINT):
                _gpu_vt._model_run(resident, "pred", _shared._VTRACKS["pred"], grid, None, None, None)
        assert model.calls == [1]
    finally:
        pm.gvtrack_clear()


@pytest.mark.parametrize("value", [None, 2])
def test_a_declared_bin_size_does_not_change_the_sequences_path(value):
    """Unset or set, the scores are the same: the sequences path never uses bin_size."""
    model = _Model()
    model.bin_size = value
    assert pm.gseq_model_score(model, sequences=["ACGT", "GGCC"]).shape == (2, 2, 1)
