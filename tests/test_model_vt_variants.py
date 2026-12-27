"""Model and function virtual tracks in gextract_variants."""
import numpy as np
import pandas as pd
import pytest
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_vt

_ALT = {"A": "C", "C": "A", "G": "T", "T": "G"}


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _model():
    return GcModel(2048, 32, 32)


def _variants(chrom, pos):
    ref = [s.upper() for s in pm.gseq_extract(pd.DataFrame({"chrom": chrom, "start": pos, "end": np.asarray(pos) + 1}))]
    return pd.DataFrame({"chrom": chrom, "start": pos, "ref": ref, "alt": [_ALT[r] for r in ref]})


def _gc(bases):
    return np.isin(np.asarray(list(bases)), ["G", "C"]).astype(float)


def _frame_value(vt, row):
    one = row[["chrom", "start", "end"]].to_frame().T.astype({"start": np.int64, "end": np.int64})
    return float(pm.gextract(vt, one, iterator=one)[vt].iloc[0])


def test_function_source_without_variants_refused():
    pm.gvtrack_create("f", lambda df: np.zeros(len(df)))
    with pytest.raises(ValueError, match="function source.*parameter named variants"):
        pm.gextract_variants("f", pm.gintervals("chr1", 1000, 1064), variants=_variants("chr1", [1010]),
                             iterator=64)


def test_ref_and_alt_same_window():
    m = ProbedGcModel(2048, 32, 32)
    pm.gvtrack_create("gc", m, head="gc")
    iv = pd.DataFrame({"chrom": "chr1", "start": [10000, 50000], "end": [10064, 50064]})
    # in the frame, in the window [9008, 11056) but outside the frame, outside the window (not paired)
    pos = [10005, 10040, 10063, 10100, 9010, 11030, 13000, 50010, 60000]
    v = _variants("chr1", pos)
    calls = m.calls
    res = pm.gextract_variants("gc", iv, variants=v, iterator=iv)
    assert m.calls - calls == 2     # the geometry call and one run of unedited and edited windows
    assert sorted(res["pos"]) == [9010, 10005, 10040, 10063, 10100, 11030, 50010]
    for _, row in res.iterrows():
        ref = _frame_value("gc", row)
        assert row["gc.ref"] == ref
        # the frame's 2 bins hold its 64 bases; a G/C change in them moves the average by 1/2
        inside = row["start"] <= row["pos"] < row["end"]
        delta = (_gc(row["alt"]) - _gc(row["ref"]))[0] / 2 if inside else 0.0
        if delta:
            assert row["gc.alt"] == pytest.approx(ref + delta)
        else:
            assert row["gc.alt"] == ref
    assert (res["gc.alt"] != res["gc.ref"]).any()
    # a substitution that keeps the G/C count leaves the value exactly unchanged
    same = _variants("chr1", [10005])
    same["alt"] = same["ref"].map({"A": "T", "T": "A", "C": "G", "G": "C"})
    one = pm.gextract_variants("gc", iv, variants=same, iterator=iv)
    assert one["gc.alt"].iloc[0] == one["gc.ref"].iloc[0]


def test_long_frame_edits_every_window():
    pm.gvtrack_create("gc", _model(), head="gc", stride=256)
    pm.gvtrack_create("n", _model(), func="size", head="gc", stride=256)
    iv = pd.DataFrame({"chrom": "chr1", "start": [20000], "end": [23000]})
    v = _variants("chr1", list(range(20003, 23000, 97)))
    res = pm.gextract_variants("gc", iv, variants=v, iterator=iv)
    ref = _frame_value("gc", res.iloc[0])
    n = _frame_value("n", res.iloc[0])
    np.testing.assert_array_equal(res["gc.ref"], ref)
    delta = (_gc(res["alt"]) - _gc(res["ref"])) / n
    np.testing.assert_allclose(res["gc.alt"], ref + delta, rtol=1e-6)


def test_model_does_not_join_reach():
    pssm = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]])
    pm.gvtrack_create("p", None, "pwm.max", pssm=pssm, bidirect=False, extend=True, prior=0.01)
    pm.gvtrack_create("gc", _model(), head="gc", sshift=-32, eshift=31)
    iv = pm.gintervals("chr1", 30000, 30010)
    v = _variants("chr1", [30001, 30008, 30011, 30020, 30500])
    alone = pm.gextract_variants("p", iv, variants=v, iterator=1)
    res = pm.gextract_variants("p + gc + dense_track", iv, variants=v, iterator=1)
    pd.testing.assert_frame_equal(res[["chrom", "start", "end", "pos", "intervalID"]],
                                  alone[["chrom", "start", "end", "pos", "intervalID"]])
    assert 30500 not in set(res["pos"])
    for (_, row), (_, a) in zip(res.iterrows(), alone.iterrows(), strict=True):
        dense = _frame_value("dense_track", row)
        gc_ref = _frame_value("gc", row)
        assert row["p + gc + dense_track.ref"] == pytest.approx(a["p.ref"] + gc_ref + dense, rel=1e-6)
        # frame [start - 32, start + 32): its 2 bins hold the substituted base
        gc_delta = (_gc(row["alt"]) - _gc(row["ref"]))[0] / 2
        assert row["p + gc + dense_track.alt"] == pytest.approx(a["p.alt"] + gc_ref + gc_delta + dense, rel=1e-6)


def test_ref_mismatch_keeps_ref():
    pm.gvtrack_create("gc", _model(), head="gc")
    iv = pd.DataFrame({"chrom": "chr1", "start": [10000], "end": [10064]})
    v = _variants("chr1", [10005, 10006])
    v.loc[0, ["ref", "alt"]] = [_ALT[v.loc[0, "ref"]], v.loc[0, "ref"]]
    with pytest.warns(UserWarning, match="does not match"):
        res = pm.gextract_variants("gc", iv, variants=v, iterator=iv)
    assert np.isnan(res["gc.alt"].iloc[0]) and not np.isnan(res["gc.alt"].iloc[1])
    np.testing.assert_array_equal(res["gc.ref"], _frame_value("gc", res.iloc[0]))


def test_frame_past_chromosome_end_pairs_nothing():
    pm.gvtrack_create("gc", _model(), head="gc", sshift=1000000, eshift=1000000)
    iv = pd.DataFrame({"chrom": "chr1", "start": [10000], "end": [10064]})
    assert pm.gextract_variants("gc", iv, variants=_variants("chr1", [10005]), iterator=iv) is None


class _Recorder(ProbedGcModel):
    """GcModel that records the number of windows of each score call."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.sizes = []

    def score(self, codes):
        self.sizes.append(len(codes))
        return super().score(codes)


@pytest.mark.parametrize("expr, stride, cap, most", [
    ("gc", None, 32, 1),                # 1 window x 32 bins x 1 head = 32 per row; frame 600 bp
    ("gc + 0 * idx", None, 128, 2),     # 1 window x 32 bins x 2 heads = 64 per row
    ("gc", 256, 96, 3),                 # 3 windows (frame 600 > stride) x 32 bins x 1 head: 1 row
    ("p + gc", None, 64, 2),            # with a pwm reach: 1 window x 32 bins x 1 head
])
def test_model_output_per_chunk_is_bounded(monkeypatch, expr, stride, cap, most):
    """Groups are sized by MAX_BINS, so no group is refused, whatever the frame length."""

    pssm = np.array([[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1], [0.1, 0.1, 0.1, 0.7]])
    pm.gvtrack_create("p", None, "pwm.max", pssm=pssm, bidirect=False, extend=True, prior=0.01)
    iv = pd.DataFrame({"chrom": "chr1", "start": [10000, 10300, 50000], "end": [10600, 10900, 50600]})
    v = _variants("chr1", [10005, 10040, 10310, 10500, 50010, 50020])

    def run():
        m = _Recorder(2048, 32, 32)
        pm.gvtrack_create("gc", m, head="gc", stride=stride)
        pm.gvtrack_create("idx", m, head="idx", stride=stride)
        it = 1 if expr.startswith("p") else iv
        return pm.gextract_variants(expr, iv, variants=v, iterator=it), m.sizes[1:]

    want, sizes = run()
    assert len(sizes) == 1
    monkeypatch.setattr(_model_vt, "MAX_BINS", cap)
    got, sizes = run()
    pd.testing.assert_frame_equal(got, want)
    assert max(sizes) == most and len(sizes) > 1


def test_second_head_alone():
    pm.gvtrack_create("idx", _model(), head="idx")
    iv = pd.DataFrame({"chrom": "chr1", "start": [10000], "end": [10064]})
    res = pm.gextract_variants("idx", iv, variants=_variants("chr1", [10005]), iterator=iv)
    assert res["idx.ref"].iloc[0] == res["idx.alt"].iloc[0] == 15.5


def test_previous_run_released_before_next(monkeypatch):
    import weakref

    outputs = []
    on_host = _model_vt._on_host

    def keep_ref(out):
        out = on_host(out)
        outputs.append(weakref.ref(out))
        return out

    class Checking(GcModel):
        def score(self, codes):
            assert all(r() is None for r in outputs), "a previous run's output is still held"
            return super().score(codes)

    monkeypatch.setattr(_model_vt, "_on_host", keep_ref)
    monkeypatch.setattr(_model_vt, "MAX_BINS", 32)
    pm.gvtrack_create("gc", Checking(2048, 32, 32), head="gc")
    iv = pd.DataFrame({"chrom": "chr1", "start": [10000, 50000], "end": [10064, 50064]})
    res = pm.gextract_variants("gc", iv, variants=_variants("chr1", [10005, 10040, 50010]), iterator=iv)
    assert len(res) == 3 and len(outputs) == 5     # 2 unedited + 3 edited windows, one per run


def test_row_over_limit_refused(monkeypatch):
    # one row needs 32 bins x 1 head; a limit of 31 refuses it before any window is scored
    monkeypatch.setattr(_model_vt, "MAX_BINS", 31)
    m = ProbedGcModel(2048, 32, 32)
    pm.gvtrack_create("gc", m, head="gc")
    iv = pd.DataFrame({"chrom": "chr1", "start": [10000], "end": [10064]})
    with pytest.raises(ValueError, match="gc.*output bins.*track"):
        pm.gextract_variants("gc", iv, variants=_variants("chr1", [10005]), iterator=iv)
    assert m.windows == 1      # only the call that reads the model's geometry
