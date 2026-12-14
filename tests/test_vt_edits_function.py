"""Function sources of virtual tracks with edits= (a chrom table): the function is called with
the literal edits of each of its rows and applies them itself."""
import numpy as np
import pandas as pd
import pytest

import pymisha as pm

_COLUMNS = ["row", "chrom", "start", "end", "op", "seq"]
_ROWS = pd.DataFrame({"chrom": ["chr1", "chr1", "chr1", "chr2"], "start": [1000, 5000, 9000, 295000],
                      "end": [1200, 5200, 9200, 295200]})


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _edits() -> pd.DataFrame:
    """An implant in the second row, an insertion at the end of the third, a deletion in no row
    and an implant on chr2 that starts where the fourth row ends."""
    sites = pd.DataFrame({"chrom": ["chr1", "chr2"], "start": [5010, 295200], "end": [5014, 295203]})
    at = pd.DataFrame({"chrom": ["chr1"], "start": [9200], "end": [9200]})
    gone = pd.DataFrame({"chrom": ["chr1"], "start": [20000], "end": [20010]})
    return pd.concat([pm.gseq_edit_implant(sites, ["GGGG", "CCC"]), pm.gseq_edit_insert(at, ["ACGT"]),
                      pm.gseq_edit_delete(gone)], ignore_index=True)


class _Recorder:
    """A function source that keeps the keywords of each call."""

    def __init__(self):
        self.calls = []

    def __call__(self, intervals, edits=None):
        self.calls.append((intervals.copy(), edits))
        return np.zeros(len(intervals))


def _spans(edits: pd.DataFrame) -> list[tuple]:
    return list(zip(edits["chrom"], edits["start"].tolist(), edits["end"].tolist(), edits["seq"], strict=True))


def test_called_with_the_edits_that_meet_its_rows():
    f = _Recorder()
    pm.gvtrack_create("f_ko", f, edits=_edits())
    pm.gextract("f_ko", _ROWS, iterator=_ROWS)
    assert f.calls
    seen = []
    for rows, edits in f.calls:
        assert list(edits.columns) == _COLUMNS
        assert list(edits.index) == list(range(len(edits)))
        assert (edits["op"] == "seq").all() and edits["row"].is_monotonic_increasing
        r = rows.iloc[edits["row"].to_numpy()]      # every edit given meets its row of the call
        assert (r["chrom"].to_numpy() == edits["chrom"].to_numpy()).all()
        assert ((r["start"].to_numpy() <= edits["end"].to_numpy())
                & (r["end"].to_numpy() >= edits["start"].to_numpy())).all()
        seen += _spans(edits)
    # the deletion at 20000 meets no row; an edit that touches a row's end is given
    assert sorted(seen) == [("chr1", 5010, 5014, "GGGG"), ("chr1", 9200, 9200, "ACGT"),
                            ("chr2", 295200, 295203, "CCC")]


def test_rows_far_from_every_edit_get_an_empty_table():
    f = _Recorder()
    pm.gvtrack_create("f_ko", f, edits=_edits())
    pm.gextract("f_ko", _ROWS.iloc[:1], iterator=_ROWS.iloc[:1])
    assert [list(e.columns) for _, e in f.calls] == [_COLUMNS] * len(f.calls)
    assert sum(len(e) for _, e in f.calls) == 0


def test_overlapping_rows_and_shifts():
    f = _Recorder()
    pm.gvtrack_create("f_ko", f, edits=_edits(), sshift=-100, eshift=100)
    rows = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [4950, 5000], "end": [5100, 5005]})
    pm.gextract("f_ko", rows, iterator=rows)
    assert sorted(set(sum((_spans(e) for _, e in f.calls), []))) == [("chr1", 5010, 5014, "GGGG")]
    # an edit that meets two rows of a call is there once for each
    both = [e for r, e in f.calls if len(r) == 2]
    assert both and all(e["row"].tolist() == [0, 1] for e in both)
    # the shifted row [19900, 20000) only touches the deletion [20000, 20010)
    f.calls.clear()
    rows = pd.DataFrame({"chrom": ["chr1"], "start": [19850], "end": [19900]})
    pm.gextract("f_ko", rows, iterator=rows)
    assert sorted(set(sum((_spans(e) for _, e in f.calls), []))) == [("chr1", 20000, 20010, "")]


def test_a_function_cannot_change_the_edits_of_the_virtual_track():
    def f(intervals, edits=None):
        edits.drop(edits.index, inplace=True)
        return np.zeros(len(intervals))

    g = _Recorder()
    pm.gvtrack_create("f_ko", f, edits=_edits())
    pm.gextract("f_ko", _ROWS, iterator=_ROWS)
    pm.gvtrack_create("g_ko", g, edits=_edits())
    pm.gextract(["f_ko", "g_ko"], _ROWS, iterator=_ROWS)
    assert sum(len(e) for _, e in g.calls) == 3


def test_refused_without_an_edits_parameter():
    def no_param(intervals):
        return np.zeros(len(intervals))

    def no_default(intervals, edits):
        return np.zeros(len(intervals))

    def only_kwargs(intervals, **kwargs):
        return np.zeros(len(intervals))

    for f in (no_param, no_default, only_kwargs):
        with pytest.raises(ValueError, match="Virtual track f_ko: .*parameter named edits"):
            pm.gvtrack_create("f_ko", f, edits=_edits())
    assert "f_ko" not in pm.gvtrack_ls()


def test_anchor_passed_only_when_declared():
    got = {}

    def with_anchor(intervals, edits=None, anchor="unset"):
        got["anchor"] = anchor
        return np.zeros(len(intervals))

    def without(intervals, edits=None, **kwargs):
        got["kwargs"] = kwargs
        return np.zeros(len(intervals))

    pm.gvtrack_create("a", with_anchor, edits=_edits())
    pm.gvtrack_create("b", with_anchor, edits=_edits(), anchor="right")
    pm.gvtrack_create("c", without, edits=_edits(), anchor="right")
    pm.gextract("a", _ROWS, iterator=_ROWS)
    assert got["anchor"] == "center"
    pm.gextract("b", _ROWS, iterator=_ROWS)
    assert got["anchor"] == "right"
    pm.gextract("c", _ROWS, iterator=_ROWS)
    assert got["kwargs"] == {}


def test_no_edits_keyword_without_edits():
    got = []

    def f(intervals, edits="unset", anchor="unset", **kwargs):
        got.append((edits, anchor, kwargs))
        return np.zeros(len(intervals))

    pm.gvtrack_create("f", f)
    pm.gextract("f", _ROWS, iterator=_ROWS)
    assert got and all(g == ("unset", "unset", {}) for g in got)


def test_anchor_without_edits_refused():
    with pytest.raises(ValueError, match="anchor applies only with edits"):
        pm.gvtrack_create("f", _Recorder(), anchor="left")


def _library() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three copies of two loci and a row table: row 0 as the reference, an implant and an
    insertion in rows 1 and 4, a deletion in row 2, an implant outside row 3 and nothing in row 5."""
    lib = pm.gintervals_repeat(_ROWS.iloc[[1, 3]], 3)[["chrom", "start", "end"]].reset_index(drop=True)
    at = lib.iloc[[1, 4]]
    ed = pd.concat([
        pm.gseq_edit_implant(pd.DataFrame({"chrom": at["chrom"].to_numpy(), "start": at["start"].to_numpy() + 20,
                                           "end": at["start"].to_numpy() + 24}), ["GGGG", "CCCC"], row=[1, 4]),
        pm.gseq_edit_insert(pd.DataFrame({"chrom": at["chrom"].to_numpy(), "start": at["start"].to_numpy() + 90,
                                          "end": at["start"].to_numpy() + 90}), ["GCGCG", "GG"], row=[1, 4]),
        pm.gseq_edit_delete(lib.iloc[[2]].assign(start=lambda d: d["start"] + 50, end=lambda d: d["start"] + 30),
                            row=[2]),
        pm.gseq_edit_implant(lib.iloc[[3]].assign(start=lambda d: d["end"] + 500, end=lambda d: d["start"] + 3),
                             ["GGG"], row=[3]),
    ], ignore_index=True)
    assert "chrom" not in ed.columns
    return lib, ed


def test_row_table_gives_each_row_its_edits():
    lib, ed = _library()
    f = _Recorder()
    pm.gvtrack_create("f_lib", f, edits=ed)
    pm.gextract("f_lib", lib, iterator=lib)
    got: dict[int, list] = {}
    for rows, edits in f.calls:
        assert list(edits.columns) == _COLUMNS
        r = rows.iloc[edits["row"].to_numpy()]      # row is the position in the call's intervals
        assert (r["chrom"].to_numpy() == edits["chrom"].to_numpy()).all()
        assert ((r["start"].to_numpy() <= edits["end"].to_numpy())
                & (r["end"].to_numpy() >= edits["start"].to_numpy())).all()
        for (c, s, e), n in zip(rows.itertuples(index=False), np.bincount(edits["row"], minlength=len(rows)),
                                strict=True):
            got.setdefault((c, s, e), []).append(int(n))
    # per locus, the copies have 0, 2 and 1 or 0, 2 and 0 edits; the edit outside row 3 is not given
    assert sorted(got["chr1", 5000, 5200]) == [0, 1, 2]
    assert sorted(got["chr2", 295000, 295200]) == [0, 0, 2]


@pytest.mark.parametrize("anchor", ["center", "right"])
def test_row_table_equals_chrom_tables_row_by_row(anchor):
    pytest.importorskip("torch")

    def gc(intervals, edits=None, anchor="left"):
        codes = pm.gseq_extract_edited(intervals, edits, anchor=anchor, device="cpu")
        return ((codes == 1) | (codes == 2)).double().mean(dim=1).numpy()

    lib, ed = _library()
    pm.gvtrack_create("gc_lib", gc, edits=ed, anchor=anchor)
    res = pm.gextract("gc_lib", lib, iterator=lib).sort_values("intervalID")
    assert len(res) == len(lib)
    want = []
    for r in range(len(lib)):
        one = lib.iloc[[r]].reset_index(drop=True)
        mine = ed[ed["row"] == r].drop(columns="row")
        if len(mine):
            mine.insert(0, "chrom", one["chrom"][0])
            pm.gvtrack_create("gc_one", gc, edits=mine, anchor=anchor)
        else:
            pm.gvtrack_create("gc_one", gc)
        want.append(pm.gextract("gc_one", one, iterator=one)["gc_one"][0])
    np.testing.assert_array_equal(res["gc_lib"].to_numpy(), np.array(want))
    assert len(set(want[:3])) == 3      # the copies of a locus differ


def test_row_table_guards():
    lib, ed = _library()
    pm.gvtrack_create("f_lib", _Recorder(), edits=ed)
    with pytest.raises(ValueError, match="Virtual track f_lib: .*'row' table"):
        pm.gextract("f_lib", pm.gintervals("chr1", 0, 10000), iterator=lib)
    with pytest.raises(ValueError, match="Virtual track f_lib: .*'row' table"):
        pm.gextract("f_lib", lib, iterator=100)
    with pytest.raises(ValueError, match="Virtual track f_lib: .*'row' table"):
        pm.gsummary("f_lib", lib, iterator=lib)
    with pytest.raises(ValueError, match="Virtual track f_lib: .*'row' table"):
        pm.gscreen("f_lib > 0", lib, iterator=lib)
    with pytest.raises(ValueError, match="Virtual track f_lib: edits address row 4"):
        pm.gextract("f_lib", lib.iloc[:3], iterator=lib.iloc[:3])
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="Virtual track f_lib: .*'row' table"):
        pm.gextract("f_lib", lib, iterator=lib, device="cpu")


def test_gextract_variants_refused():
    def f(intervals, edits=None, variants=None):
        return np.zeros(len(intervals))

    pm.gvtrack_create("f_ko", f, edits=_edits())
    with pytest.raises(ValueError, match="virtual track f_ko has edits of its own"):
        pm.gextract_variants("f_ko", _ROWS.iloc[[1]], iterator=_ROWS.iloc[[1]])


@pytest.mark.parametrize("anchor", ["center", "left"])
def test_function_that_applies_the_edits(anchor):
    pytest.importorskip("torch")

    def gc(intervals, edits=None, anchor="left"):
        if edits is None:
            codes = pm.gseq_extract_edited(intervals, device="cpu")
        else:
            codes = pm.gseq_extract_edited(intervals, edits, anchor=anchor, device="cpu")
        return ((codes == 1) | (codes == 2)).double().mean(dim=1).numpy()

    ed = _edits()
    pm.gvtrack_create("gc", gc)
    pm.gvtrack_create("gc_ko", gc, edits=ed, anchor=anchor)
    res = pm.gextract(["gc", "gc_ko"], _ROWS, iterator=_ROWS)

    # by hand: the edits table itself, each edit on the rows it meets
    by_row = []
    for i, r in enumerate(_ROWS.itertuples(index=False)):
        e = ed[(ed["chrom"] == r.chrom) & (ed["start"] <= r.end) & (ed["end"] >= r.start)]
        by_row.append(e.drop(columns="chrom").assign(row=i))
    codes = pm.gseq_extract_edited(_ROWS, pd.concat(by_row, ignore_index=True), anchor=anchor, device="cpu")
    want = ((codes == 1) | (codes == 2)).double().mean(dim=1).numpy()
    ref = pm.gseq_extract_edited(_ROWS, device="cpu")
    np.testing.assert_allclose(res["gc_ko"].to_numpy(), want.astype(np.float32), rtol=0, atol=0)
    np.testing.assert_allclose(res["gc"].to_numpy(),
                               ((ref == 1) | (ref == 2)).double().mean(dim=1).numpy().astype(np.float32))
    assert (res["gc_ko"].to_numpy() != res["gc"].to_numpy()).any()


def test_bin_iterator_and_device_pass_the_edits():
    f = _Recorder()
    pm.gvtrack_create("f_ko", f, edits=_edits())
    pm.gextract("f_ko", pm.gintervals("chr1", 4000, 6000), iterator=500)
    assert sorted(set(sum((_spans(e) for _, e in f.calls), []))) == [("chr1", 5010, 5014, "GGGG")]
    pytest.importorskip("torch")
    f.calls.clear()
    pm.gextract("f_ko", _ROWS, iterator=_ROWS, device="cpu")
    assert f.calls and all(e is not None for _, e in f.calls)
    assert len(set(sum((_spans(e) for _, e in f.calls), []))) == 3
