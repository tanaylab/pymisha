"""Tests of the intervals form of the gseq_edit_* builders and of gintervals_repeat.

The builders are compared with their row form (row, start, ...); the sequences are compared
with torch when it is installed.
"""

import numpy as np
import pandas as pd
import pytest

import pymisha as pm

SEED = 60427
MOTIF = "TGACTCA"


@pytest.fixture
def peaks():
    return pd.DataFrame({"chrom": ["chr1", "chr1", "chr2", "chrX"], "start": [1000, 5000, 2000, 3000],
                         "end": [1400, 5400, 2400, 3400]})


@pytest.fixture
def sites():
    """Motif sites as gintervals_pwm_hits returns them."""
    return pd.DataFrame({"chrom": ["chr1", "chr1", "chr2", "chrX"], "start": [1100, 5210, 2040, 3300],
                         "end": [1107, 5217, 2047, 3307], "strand": [1, -1, 1, -1],
                         "score": [-3.5, -4.25, -2.0, -6.5], "intervalID": [1, 2, 3, 4]})


def _same(new, old, chrom=None, carried=None):
    """new, made from intervals, against the row form: the edit columns of old, addressed by
    chrom when one is given and by row otherwise, then the carried columns."""
    if chrom is None:
        expect = old
    else:
        assert "row" not in new.columns
        expect = old.drop(columns="row")
        expect.insert(0, "chrom", np.asarray(chrom))
    if carried is not None:
        expect = pd.concat([expect, carried.reset_index(drop=True)], axis=1)
    assert list(new.columns) == list(expect.columns)
    pd.testing.assert_frame_equal(new, expect)


def _builders(iv, src, seqs):
    """(name, table from intervals, table from intervals with row=, row form on rows r) for every kind."""
    n = len(iv)
    s, e = iv["start"].to_numpy(), iv["end"].to_numpy()
    full = [("ACGT" * 200)[:k] for k in (e - s)]

    def made(row):
        kw = {} if row is None else {"row": row}
        return [pm.gseq_edit_implant(iv, full, **kw), pm.gseq_edit_insert(iv, seqs, **kw),
                pm.gseq_edit_delete(iv, **kw), pm.gseq_edit_transplant(iv, src, **kw),
                pm.gseq_edit_revcomp(iv, **kw), pm.gseq_edit_shuffle(iv, k=1, seed=SEED, **kw)]

    def old(r):
        return [pm.gseq_edit_implant(r, s, full), pm.gseq_edit_insert(r, s, seqs), pm.gseq_edit_delete(r, s, e),
                pm.gseq_edit_transplant(r, s, e, src), pm.gseq_edit_revcomp(r, s, e),
                pm.gseq_edit_shuffle(r, s, e, k=1, seed=SEED)]

    names = ["implant", "insert", "delete", "transplant", "revcomp", "shuffle"]
    rows = np.arange(n)[::-1].copy()
    return names, made(None), old(np.arange(n)), made(rows), old(rows)


def test_intervals_form_is_row_form_with_chrom(peaks):
    src = pd.DataFrame({"chrom": ["chr2"] * 4, "start": [100, 200, 300, 400], "end": [130, 260, 330, 410],
                        "strand": [1, -1, 1, -1]})
    names, by_chrom, old, by_row, old_rows = _builders(peaks, src, ["A", "CC", "GGG", "TTTT"])
    for name, new, o, new_r, o_r in zip(names, by_chrom, old, by_row, old_rows, strict=True):
        _same(new, o, chrom=peaks.chrom)
        assert list(new.columns[:4]) == ["chrom", "start", "end", "op"], name
        _same(new_r, o_r)
        assert "chrom" not in new_r.columns, name


def test_intervals_form_details(peaks):
    # one sequence or one source for all, a scalar row, an index that is not 0..n-1, categorical chrom
    iv = peaks.assign(chrom=pd.Categorical(peaks.chrom)).set_axis([7, 3, 9, 1])
    s, e = iv.start.to_numpy(), iv.end.to_numpy()
    _same(pm.gseq_edit_insert(iv, "ACGT"), pm.gseq_edit_insert(np.arange(4), s, "ACGT"), chrom=peaks.chrom)
    one = pm.gintervals(2, 100, 130)
    _same(pm.gseq_edit_transplant(iv, one), pm.gseq_edit_transplant(np.arange(4), s, e, one), chrom=peaks.chrom)
    _same(pm.gseq_edit_delete(iv, row=0), pm.gseq_edit_delete(0, s, e))
    _same(pm.gseq_edit_revcomp(iv, row=pd.RangeIndex(4)), pm.gseq_edit_revcomp(np.arange(4), s, e))
    assert pm.gseq_edit_shuffle(iv).seed.tolist() == [-1] * 4 and pm.gseq_edit_shuffle(iv).k.tolist() == [2] * 4
    # keywords
    _same(pm.gseq_edit_implant(intervals=iv.assign(end=iv.start + 7), seqs=MOTIF),
          pm.gseq_edit_implant(np.arange(4), s, MOTIF), chrom=peaks.chrom)
    _same(pm.gseq_edit_transplant(intervals=iv, source=one, row=[3, 2, 1, 0]),
          pm.gseq_edit_transplant([3, 2, 1, 0], s, e, one))
    # no intervals
    empty = pm.gseq_edit_delete(peaks.iloc[:0])
    assert len(empty) == 0 and list(empty.columns) == ["chrom", "start", "end", "op", "seq"]


def test_row_form_unchanged():
    src = pm.gintervals(2, 5000, 5020)
    cases = [
        (pm.gseq_edit_implant([0, 1], [100, 250], MOTIF),
         pm.gseq_edit_implant(row=[0, 1], start=[100, 250], seqs=MOTIF),
         {"row": [0, 1], "start": [100, 250], "end": [107, 257], "op": "seq", "seq": MOTIF}),
        (pm.gseq_edit_insert(0, 120, "ACGT"), pm.gseq_edit_insert(row=0, pos=120, seqs="ACGT"),
         {"row": [0], "start": [120], "end": [120], "op": "seq", "seq": ["ACGT"]}),
        (pm.gseq_edit_delete([0, 1], 100, 110), pm.gseq_edit_delete(row=[0, 1], start=100, end=110),
         {"row": [0, 1], "start": 100, "end": 110, "op": "seq", "seq": ""}),
        (pm.gseq_edit_transplant(0, 100, 120, src), pm.gseq_edit_transplant(row=0, start=100, end=120, source=src),
         {"row": [0], "start": [100], "end": [120], "op": "copy", "chrom_src": ["chr2"], "start_src": [5000],
          "end_src": [5020], "strand_src": [1]}),
        (pm.gseq_edit_revcomp(0, 100, 120), pm.gseq_edit_revcomp(row=0, start=100, end=120),
         {"row": [0], "start": [100], "end": [120], "op": "revcomp"}),
        (pm.gseq_edit_shuffle([0, 1], 100, 120, 1, SEED),
         pm.gseq_edit_shuffle(row=[0, 1], start=100, end=120, k=1, seed=SEED),
         {"row": [0, 1], "start": 100, "end": 120, "op": "shuffle", "k": 1, "seed": SEED}),
    ]
    for positional, keyword, expect in cases:
        expect = pd.DataFrame(expect)
        pd.testing.assert_frame_equal(positional, expect)
        pd.testing.assert_frame_equal(keyword, expect)


def test_carried_columns(sites):
    carried = sites[["strand", "score", "intervalID"]]
    r, s, e = np.arange(len(sites)), sites.start.to_numpy(), sites.end.to_numpy()
    ko = pm.gseq_edit_shuffle(sites, k=2, seed=SEED)
    _same(ko, pm.gseq_edit_shuffle(r, s, e, k=2, seed=SEED), chrom=sites.chrom, carried=carried)
    assert list(ko.columns) == ["chrom", "start", "end", "op", "k", "seed", "strand", "score", "intervalID"]
    _same(pm.gseq_edit_revcomp(sites, row=r), pm.gseq_edit_revcomp(r, s, e), carried=carried)
    named = sites.assign(name=pd.Categorical(["a", "b", "a", "c"]))
    assert pm.gseq_edit_delete(named)["name"].dtype == named["name"].dtype
    # strand is carried and not interpreted: the motif is written as given on every strand
    im = pm.gseq_edit_implant(sites, MOTIF)
    assert im.seq.tolist() == [MOTIF] * 4 and im.strand.tolist() == [1, -1, 1, -1]
    # transplant: the strand of the source is read, the strand of the edited intervals is carried
    tr = pm.gseq_edit_transplant(sites, sites.assign(strand=[1, 1, -1, -1]))
    assert tr.strand_src.tolist() == [1, 1, -1, -1] and tr.strand.tolist() == [1, -1, 1, -1]


@pytest.mark.parametrize("col", ["row", "op", "seq", "k", "seed", "chrom_src", "start_src", "end_src", "strand_src"])
def test_carried_column_clash(peaks, col):
    iv = peaks.assign(**{col: 1})
    src = pm.gintervals(2, 100, 130)
    for call in (lambda: pm.gseq_edit_implant(iv.assign(end=iv.start + 7), MOTIF), lambda: pm.gseq_edit_insert(iv, "A"),
                 lambda: pm.gseq_edit_delete(iv), lambda: pm.gseq_edit_transplant(iv, src),
                 lambda: pm.gseq_edit_revcomp(iv), lambda: pm.gseq_edit_shuffle(iv),
                 lambda: pm.gseq_edit_shuffle(iv, row=np.arange(4))):
        with pytest.raises(ValueError, match=col):
            call()


def test_intervals_form_errors(peaks):
    with pytest.raises(ValueError, match="length of its interval"):
        pm.gseq_edit_implant(peaks, MOTIF)
    with pytest.raises(ValueError, match="sequences for"):
        pm.gseq_edit_insert(peaks, ["A", "C"])
    with pytest.raises(ValueError, match="source intervals"):
        pm.gseq_edit_transplant(peaks, peaks.iloc[:2])
    with pytest.raises(ValueError, match="chrom, start and end"):
        pm.gseq_edit_delete(peaks.drop(columns="chrom"))
    with pytest.raises(ValueError, match="gseq_edit_delete: 2 rows for 4 intervals"):
        pm.gseq_edit_delete(peaks, row=[0, 1])
    with pytest.raises(ValueError, match="5 rows for 1 intervals"):
        pm.gseq_edit_revcomp(peaks.iloc[:1], row=np.arange(5))
    with pytest.raises(TypeError, match="start or end"):
        pm.gseq_edit_delete(peaks, 100, 200)
    with pytest.raises(TypeError, match="by keyword"):
        pm.gseq_edit_shuffle(peaks, 2)
    with pytest.raises(TypeError, match="twice"):
        pm.gseq_edit_revcomp(0, 100, 120, row=1)
    with pytest.raises(TypeError):
        pm.gseq_edit_delete(0, 100)
    with pytest.raises(TypeError):
        pm.gseq_edit_delete()
    with pytest.raises(TypeError, match="seqs"):
        pm.gseq_edit_implant(peaks)
    with pytest.raises(TypeError, match="source"):
        pm.gseq_edit_transplant(peaks)
    with pytest.raises(TypeError, match="source"):
        pm.gseq_edit_transplant(0, 100, 120)


def test_gintervals_repeat(sites):
    lib = pm.gintervals_repeat(sites, 3)
    assert list(lib.columns) == [*sites.columns, "window"]
    assert lib.index.tolist() == list(range(12))
    assert lib.window.tolist() == np.repeat(np.arange(4), 3).tolist() and lib.window.dtype == np.int64
    pd.testing.assert_frame_equal(lib.drop(columns="window"), sites.iloc[lib.window].reset_index(drop=True))

    n = [2, 0, 1, 3]
    lib = pm.gintervals_repeat(sites.set_axis([5, 6, 7, 8]), n)
    assert lib.window.tolist() == [0, 0, 2, 3, 3, 3] and lib.index.tolist() == list(range(6))
    pd.testing.assert_frame_equal(lib.drop(columns="window"), sites.iloc[lib.window].reset_index(drop=True))
    pd.testing.assert_frame_equal(pm.gintervals_repeat(sites, np.array(n)), lib)
    pd.testing.assert_frame_equal(pm.gintervals_repeat(sites, np.int64(3)), pm.gintervals_repeat(sites, 3))
    assert len(pm.gintervals_repeat(sites, 0)) == 0
    assert list(pm.gintervals_repeat(sites.iloc[:0], 2).columns) == [*sites.columns, "window"]
    none = pm.gintervals_repeat(sites.iloc[:0], [])
    assert len(none) == 0 and list(none.columns) == [*sites.columns, "window"]
    assert len(sites.columns) == 6                                    # the input is not changed

    for bad in (-1, 1.5, [1, 2], [1, 2, -1, 0], [[1, 2, 3, 4]], "2"):
        with pytest.raises(ValueError):
            pm.gintervals_repeat(sites, bad)
    with pytest.raises(ValueError, match="window"):
        pm.gintervals_repeat(pm.gintervals_repeat(sites, 2), 2)
    with pytest.raises(ValueError):
        pm.gintervals_repeat("annotations", 2)


# The uses of the intervals form, each against the row form it replaces.

def test_use_shuffle_sites(sites):
    before = pm.gseq_edit_shuffle(np.arange(len(sites)), sites.start, sites.end, k=2, seed=SEED)
    before["chrom"] = sites.chrom.to_numpy()
    after = pm.gseq_edit_shuffle(sites, k=2, seed=SEED)
    pd.testing.assert_frame_equal(after[["chrom", "start", "end", "op", "k", "seed"]],
                                  before[["chrom", "start", "end", "op", "k", "seed"]])
    assert after.score.tolist() == sites.score.tolist()


def test_use_implant_at_peak_centres(peaks):
    at = ((peaks.start + peaks.end) // 2 - len(MOTIF) // 2).to_numpy()
    before = pm.gseq_edit_implant(np.arange(len(peaks)), at, MOTIF)
    before["chrom"] = peaks.chrom.to_numpy()
    after = pm.gseq_edit_implant(pm.gintervals_normalize(peaks, len(MOTIF)), MOTIF)
    cols = ["chrom", "start", "end", "op", "seq"]
    pd.testing.assert_frame_equal(after[cols], before[cols], check_dtype=False)


def test_use_insertion_scan(peaks):
    win, spacer = peaks.iloc[:2], "ACGTACGTAC"
    offs = np.arange(0, 400, 50)
    lib0 = win.loc[win.index.repeat(len(offs))].reset_index(drop=True)
    off = np.tile(offs, len(win))
    before = pm.gseq_edit_insert(np.arange(len(lib0)), lib0.start + off, spacer)

    lib = pm.gintervals_repeat(win, len(offs)).assign(offset=np.tile(offs, len(win)))
    after = pm.gseq_edit_insert(lib.assign(start=lib.start + lib.offset), spacer, row=lib.index)
    pd.testing.assert_frame_equal(lib[["chrom", "start", "end"]], lib0)
    pd.testing.assert_frame_equal(after[before.columns], before)
    assert list(after.columns) == [*before.columns, "window", "offset"]
    assert after.window.tolist() == np.repeat([0, 1], len(offs)).tolist() and after.offset.tolist() == off.tolist()


def test_use_ism(peaks, sites):
    win = peaks.iloc[sites.intervalID - 1].reset_index(drop=True)
    ed = pm.gseq_edit_ism(win, sites.start.to_numpy() - win.start, sites.end.to_numpy() - win.start)
    lib = win.iloc[ed["window"]].reset_index(drop=True)
    assert len(ed) == len(lib) == 4 * 7 * 3 and list(ed.columns) == ["row", "start", "end", "op", "seq", "window"]
    # the library of gintervals_repeat has the rows and the window column of the ISM table
    rep = pm.gintervals_repeat(win, 7 * 3)
    pd.testing.assert_frame_equal(rep[["chrom", "start", "end"]], lib)
    assert rep.window.tolist() == ed.window.tolist()


def test_use_library(peaks):
    lib0 = peaks.loc[peaks.index.repeat(20)].reset_index(drop=True)
    before = pm.gseq_edit_shuffle(np.arange(len(lib0)), lib0.start + 100, lib0.start + 120, seed=SEED)
    peak_of_row = np.repeat(np.arange(len(peaks)), 20)

    lib = pm.gintervals_repeat(peaks, 20)
    spans = lib.assign(start=lib.start + 100, end=lib.start + 120)
    after = pm.gseq_edit_shuffle(spans, row=lib.index, seed=SEED)
    pd.testing.assert_frame_equal(after[before.columns], before)
    assert list(after.columns) == [*before.columns, "window"]
    assert after.window.tolist() == lib.window.tolist() == peak_of_row.tolist()


def test_use_several_kinds(peaks, sites):
    enh, prom = peaks.iloc[:2], peaks.iloc[2:].assign(end=lambda d: d.start + 60)
    ko = pm.gseq_edit_shuffle(np.arange(len(sites)), sites.start, sites.end, k=2, seed=SEED)
    ko["chrom"] = sites.chrom.to_numpy()
    at = ((enh.start + enh.end) // 2 - len(MOTIF) // 2).to_numpy()
    im = pm.gseq_edit_implant(np.arange(len(enh)), at, MOTIF)
    im["chrom"] = enh.chrom.to_numpy()
    rc = pm.gseq_edit_revcomp(np.arange(len(prom)), prom.start, prom.end)
    rc["chrom"] = prom.chrom.to_numpy()
    before = pd.concat([ko, im, rc], ignore_index=True)

    after = pd.concat([pm.gseq_edit_shuffle(sites, k=2, seed=SEED),
                       pm.gseq_edit_implant(pm.gintervals_normalize(enh, len(MOTIF)), MOTIF),
                       pm.gseq_edit_revcomp(prom)], ignore_index=True)
    cols = ["chrom", "start", "end", "op", "k", "seed", "seq"]
    pd.testing.assert_frame_equal(after[cols], before[cols], check_dtype=False)
    assert "row" not in after.columns
    assert after.op.tolist() == ["shuffle"] * 4 + ["seq"] * 2 + ["revcomp"] * 2


def test_use_delete_interval_set(sites):
    ctcf_sites = pd.concat([sites, sites.assign(start=sites.start + 3, end=sites.end + 3)], ignore_index=True)
    iv = pm.gintervals_canonic(ctcf_sites)
    before = pm.gseq_edit_delete(np.arange(len(iv)), iv.start, iv.end)
    before["chrom"] = iv.chrom.to_numpy()
    after = pm.gseq_edit_delete(pm.gintervals_canonic(ctcf_sites))
    cols = ["chrom", "start", "end", "op", "seq"]
    pd.testing.assert_frame_equal(after[cols], before[cols], check_dtype=False)
    assert len(after) == 4 and (after.end - after.start).tolist() == [10] * 4


def test_extract_edited_row_tables(peaks):
    """A row table made from intervals gives the sequences of the row form."""
    torch = pytest.importorskip("torch")
    win = peaks.iloc[:3].reset_index(drop=True)
    lib = pm.gintervals_repeat(win, 4)
    rows = np.arange(len(lib))
    spans = lib.assign(start=lib.start + 100 + 10 * (rows % 4), end=lib.start + 140 + 10 * (rows % 4))
    s, e = spans.start.to_numpy(), spans.end.to_numpy()
    src = pm.gintervals(2, 700, 725).assign(strand=-1)
    pairs = [
        (pm.gseq_edit_implant(spans.assign(end=spans.start + 7), MOTIF, row=lib.index),
         pm.gseq_edit_implant(rows, s, MOTIF)),
        (pm.gseq_edit_insert(spans, "ACGTT", row=lib.index), pm.gseq_edit_insert(rows, s, "ACGTT")),
        (pm.gseq_edit_delete(spans, row=lib.index), pm.gseq_edit_delete(rows, s, e)),
        (pm.gseq_edit_transplant(spans, src, row=lib.index), pm.gseq_edit_transplant(rows, s, e, src)),
        (pm.gseq_edit_revcomp(spans, row=lib.index), pm.gseq_edit_revcomp(rows, s, e)),
        (pm.gseq_edit_shuffle(spans, k=2, seed=SEED, row=lib.index), pm.gseq_edit_shuffle(rows, s, e, k=2, seed=SEED)),
    ]
    ref = pm.gseq_extract_edited(lib, device="cpu")
    for new, old in pairs:
        assert "window" in new.columns and "chrom" not in new.columns
        x = pm.gseq_extract_edited(lib, new, device="cpu")
        assert torch.equal(x, pm.gseq_extract_edited(lib, old, device="cpu"))
        assert not torch.equal(x, ref)
    # several kinds on one row, and a chrom table is refused as before
    both = pd.concat([pairs[0][0], pm.gseq_edit_revcomp(spans.assign(start=spans.start + 200, end=spans.start + 230),
                                                        row=lib.index)], ignore_index=True)
    both_old = pd.concat([pairs[0][1], pm.gseq_edit_revcomp(rows, s + 200, s + 230)], ignore_index=True)
    assert torch.equal(pm.gseq_extract_edited(lib, both, device="cpu"),
                       pm.gseq_extract_edited(lib, both_old, device="cpu"))
    with pytest.raises(ValueError, match="'row' column"):
        pm.gseq_extract_edited(lib, pm.gseq_edit_delete(spans), device="cpu")
