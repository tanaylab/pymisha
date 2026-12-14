"""Edited windows against gseq_extract_edited where a deletion pulls a later edit into view, and
the number of windows a query with reference and edited model virtual tracks scores."""
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel

import pymisha as pm
from pymisha import _model_vt

torch = pytest.importorskip("torch")

_L = 64


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("vep") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    pm.gvtrack_cache_clear()
    yield
    pm.gvtrack_clear()
    pm.gvtrack_cache_clear()


class _Seen(GcModel):
    """One bin over the whole window; keeps the codes it was given."""

    def __init__(self, seq_len=_L):
        super().__init__(seq_len, 1, seq_len)
        self.seen = []

    def score(self, codes):
        self.seen.append(np.array(codes))
        return super().score(codes)


def _model(cls=_Seen, *a):
    m = cls(*a)
    _model_vt.model_geometry(m, "probe")
    m.calls = m.windows = 0
    if isinstance(m, _Seen):
        m.seen = []
    return m


def _other(base: str) -> str:
    return "C" if base.upper() != "C" else "G"


def _pulled_in(start: int, anchor: str) -> pd.DataFrame:
    """Row edits of the window [start, start + _L): deletions inside it and one-base implants
    just outside it, which only the deletions bring into the window. The second deletion is
    itself reached only through the first."""
    end = start + _L
    if anchor == "right":
        gone = [(start + 20, start + 30), (start - 8, start - 4)]
        at = [start - 3, start - 12]
    else:
        gone = [(end - 30, end - 20), (end + 4, end + 8)]
        at = [end + 2, end + 11]
    ref = pm.gseq_extract(pd.DataFrame({"chrom": "chr1", "start": at, "end": [p + 1 for p in at]}))
    return pd.concat([pm.gseq_edit_delete(0, [a for a, _ in gone], [b for _, b in gone]),
                      pm.gseq_edit_implant(0, at, [_other(r) for r in ref])], ignore_index=True)


def _expected(windows: pd.DataFrame, edits: pd.DataFrame, anchor: str) -> np.ndarray:
    return pm.gseq_extract_edited(windows, edits, anchor=anchor, device="cpu").numpy().astype(np.int8)


@pytest.mark.parametrize("anchor", ["left", "right", "center"])
def test_model_score_reads_edits_a_deletion_pulls_in(anchor):
    windows = pd.DataFrame({"chrom": ["chr1"], "start": [5000], "end": [5000 + _L]})
    edits = _pulled_in(5000, anchor)
    want = _expected(windows, edits, anchor)
    m = _model()
    pm.gseq_model_score(m, windows, edits, anchor=anchor)
    assert np.array_equal(np.concatenate(m.seen), want)
    # the same edits as edits of the genome
    m = _model()
    pm.gseq_model_score(m, windows, edits.drop(columns="row").assign(chrom="chr1"), anchor=anchor)
    assert np.array_equal(np.concatenate(m.seen), want)


@pytest.mark.parametrize("anchor", ["left", "right"])
def test_virtual_tracks_read_edits_a_deletion_pulls_in(anchor):
    start = 5000
    row = pd.DataFrame({"chrom": ["chr1"], "start": [start], "end": [start + _L]})
    edits = _pulled_in(start, anchor)
    want = _expected(row, edits, anchor)[0]
    chrom_edits = edits.drop(columns="row").assign(chrom="chr1")
    m = _model()
    for name, ed in (("m_chrom", chrom_edits), ("m_row", edits)):
        pm.gvtrack_create(name, m, func="sum", head="gc", edits=ed, anchor=anchor)
    for base in "CG":
        pm.gvtrack_create(f"k_{base}", None, "kmer.count", kmer=base, strand=1, extend=False,
                          edits=chrom_edits, anchor=anchor)
    res = pm.gextract(["m_chrom", "m_row", "k_C", "k_G"], row, iterator=row)
    gc = int(((want == 1) | (want == 2)).sum())
    assert res["m_chrom"].tolist() == [gc] and res["m_row"].tolist() == [gc]
    assert res["k_C"].tolist() == [int((want == 1).sum())]
    assert res["k_G"].tolist() == [int((want == 2).sum())]
    assert all(np.array_equal(c[0], want) for c in m.seen)


def test_function_source_gets_edits_a_deletion_pulls_in():
    start = 5000
    row = pd.DataFrame({"chrom": ["chr1"], "start": [start], "end": [start + _L]})
    edits = _pulled_in(start, "left").drop(columns="row").assign(chrom="chr1")
    got = []

    def f(intervals, edits=None, anchor=None):
        got.append(pm.gseq_extract_edited(intervals, edits, anchor=anchor, device="cpu").numpy())
        return np.zeros(len(intervals))

    pm.gvtrack_create("f", f, edits=edits, anchor="left")
    pm.gextract("f", row, iterator=row)
    want = _expected(row, _pulled_in(start, "left"), "left")
    assert np.array_equal(got[0], want)


def _two_frames():
    lib = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [5000, 20000], "end": [5032, 20032]})
    return lib, pm.gseq_edit_implant(1, 20010, "G" * 8)


def test_reference_and_row_edited_tracks_share_a_run_on_disjoint_frames():
    lib, ed = _two_frames()
    m = _model(GcModel, 2048, 32, 32)
    pm.gvtrack_create("pred", m, func="sum", head="gc")
    pm.gvtrack_create("pred_lib", m, func="sum", head="gc", edits=ed)
    res = pm.gextract(["pred", "pred_lib"], lib, iterator=lib)
    assert m.windows == 3       # two reference windows and the edited one
    alone = pm.gextract("pred", lib, iterator=lib)
    assert res["pred"].tolist() == alone["pred"].tolist()
    assert res["pred_lib"][0] == res["pred"][0] and res["pred_lib"][1] != res["pred"][1]


def test_reference_track_with_a_filter_keeps_its_own_run():
    lib, ed = _two_frames()
    m = _model(GcModel, 2048, 32, 32)
    flt = pd.DataFrame({"chrom": ["chr1"], "start": [5000], "end": [5016]})
    pm.gvtrack_create("pred", m, func="sum", head="gc", filter=flt)
    pm.gvtrack_create("pred_lib", m, func="sum", head="gc", edits=ed)
    res = pm.gextract(["pred", "pred_lib"], lib, iterator=lib)
    pm.gvtrack_clear()
    pm.gvtrack_create("pred", m, func="sum", head="gc", filter=flt)
    alone = pm.gextract("pred", lib, iterator=lib)
    assert res["pred"].tolist() == alone["pred"].tolist()


def test_library_reference_windows_scored_once_without_cache_key():
    peaks = pd.DataFrame({"chrom": ["chr1", "chr1", "chr2"], "start": [5000, 20000, 295000],
                          "end": [5032, 20032, 295032]})
    lib = pm.gintervals_repeat(peaks, 20)
    m = _model(GcModel, 2048, 32, 32)
    pm.gvtrack_create("pred", m, func="sum", head="gc")
    res = pm.gextract("pred", lib, iterator=lib)
    assert m.windows == 3
    ref = pm.gextract("pred", peaks, iterator=peaks)
    assert res["pred"].tolist() == np.repeat(ref["pred"].to_numpy(), 20).tolist()

    spans = lib.assign(start=lib["start"] + 8, end=lib["start"] + 16)
    ed = pm.gseq_edit_shuffle(spans, row=np.arange(len(lib)), k=1, seed=60427)
    pm.gvtrack_create("pred_lib", m, func="sum", head="gc", edits=ed)
    m.calls = m.windows = 0
    res = pm.gextract(["pred", "pred_lib"], lib, iterator=lib)
    assert m.windows <= 3 + len(lib)
    assert res["pred"].tolist() == np.repeat(ref["pred"].to_numpy(), 20).tolist()
