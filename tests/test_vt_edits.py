"""gvtrack_create(edits=, anchor=): the edits table made literal, and the refusals."""
import numpy as np
import pandas as pd
import pytest
from _fake_models import GcModel

import pymisha as pm
from pymisha import _shared, _vt_edits

SEED = 60427


@pytest.fixture(autouse=True)
def _clear_vtracks():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _ref(chrom, start, end):
    return pm.gseq_extract(pm.gintervals(chrom, start, end))[0]


def _mixed_edits(row=0):
    """One edit of every kind, in a soft-masked and upper-case part of chr1."""
    src = pm.gintervals("chr2", 5000, 5030)
    src["strand"] = -1
    return pd.concat([
        pm.gseq_edit_implant(row, 1250, "ACGTAC"),
        pm.gseq_edit_insert(row, 1300, "GGG"),
        pm.gseq_edit_delete(row, 1320, 1330),
        pm.gseq_edit_transplant(row, 1350, 1370, src),
        pm.gseq_edit_revcomp(row, 1400, 1420),
        pm.gseq_edit_shuffle(row, 1450, 1480, k=2, seed=SEED),
        pm.gseq_edit_shuffle(row, 1500, 1520, k=1, seed=SEED),
        pm.gseq_edit_shuffle(row, 1550, 1570, k=2),
        pm.gseq_edit_shuffle(row, 1600, 1640, k=2, seed=SEED),
    ], ignore_index=True)


def _apply_left(lit, chrom, start, end):
    """The window [start, end) of chrom with literal edits applied, the window start kept in place."""
    pad = int((lit.end - lit.start).sum()) + 10
    ref = _ref(chrom, start, end + pad)
    out, at = [], start
    for r in lit.itertuples():
        out += [ref[at - start:r.start - start], r.seq]
        at = r.end
    out.append(ref[at - start:])
    return "".join(out)[:end - start]


def _decoded(x):
    return ["".join("ACGTN"[c] for c in r) for r in x.tolist()]


def test_literal_matches_gseq_extract_edited():
    torch = pytest.importorskip("torch")
    ed = _mixed_edits()
    win = pm.gintervals("chr1", 1200, 1700)
    torch.manual_seed(SEED)
    want = _decoded(pm.gseq_extract_edited(win, ed, anchor="left", device="cpu"))[0]
    torch.manual_seed(SEED)
    lit = _vt_edits.literal(ed.assign(chrom="chr1"), "left", "v")
    assert list(lit.columns) == ["chrom", "start", "end", "seq"]
    assert lit.start.dtype == np.int64 and lit.end.dtype == np.int64
    assert lit.start.is_monotonic_increasing and len(lit) == len(ed)
    assert _apply_left(lit, "chr1", 1200, 1700).upper() == want
    assert want != _ref("chr1", 1200, 1700).upper()
    # the seeded shuffles, by themselves, give the bases gseq_extract_edited gives
    sh = ed[(ed.op == "shuffle") & (ed.seed == SEED)]
    want = _decoded(pm.gseq_extract_edited(win, sh, device="cpu"))[0]
    lit = _vt_edits.literal(sh.assign(chrom="chr1"), "center", "v")
    for r in lit.itertuples():
        assert r.seq.upper() == want[r.start - 1200:r.end - 1200]
        assert sorted(r.seq.upper()) == sorted(_ref("chr1", r.start, r.end).upper())


def test_literal_rows_matches_gseq_extract_edited():
    pytest.importorskip("torch")
    rows = pd.concat([pm.gintervals("chr2", 0, 500), pm.gintervals("chr1", 1200, 1700)], ignore_index=True)
    ed = _mixed_edits(row=1)
    ed = ed[ed.seed.isna() | (ed.seed >= 0)]
    want = _decoded(pm.gseq_extract_edited(rows, ed, anchor="left", device="cpu"))[1]
    lit = _vt_edits.literal_rows(ed, rows, "left", "v")
    assert list(lit.columns) == ["row", "chrom", "start", "end", "seq"]
    assert set(lit.row) == {1} and set(lit.chrom) == {"chr1"}
    assert _apply_left(lit, "chr1", 1200, 1700).upper() == want
    with pytest.raises(ValueError, match="Virtual track v: .*row 2"):
        _vt_edits.literal_rows(pm.gseq_edit_implant(2, 100, "A"), rows, "left", "v")


def test_case_kept_for_length_keeping():
    ref = _ref("chr1", 1300, 1360)      # lower case up to 1310, upper case from there to 1347
    assert ref[:10].islower() and ref[10:47].isupper() and ref[47:].islower()
    ed = pd.concat([pm.gseq_edit_implant(0, 1304, "ACGTACGTACGT"),      # across the case change
                    pm.gseq_edit_insert(0, 1350, "acgt"),
                    pm.gseq_edit_revcomp(0, 1352, 1356)]).assign(chrom="chr1")
    lit = _vt_edits.literal(ed, "center", "v")
    assert lit.seq.tolist()[0] == "acgtacGTACGT"
    assert lit.seq.tolist()[1] == "ACGT"
    assert lit.seq.tolist()[2].islower()


def test_anchor_none_overwrites():
    p = 1320
    ed = pd.concat([pm.gseq_edit_insert(0, p, "AAA"), pm.gseq_edit_delete(0, 1400, 1410),
                    pm.gseq_edit_implant(0, 1500, "ACGT")]).assign(chrom="chr1")
    lit = _vt_edits.literal(ed, None, "v")
    assert lit[["start", "end"]].to_numpy().tolist() == [[p, p + 3], [1400, 1410], [1500, 1504]]
    assert lit.seq[0] == "AAA" and _ref("chr1", p, p + 3).isupper()
    assert lit.seq[1] == _ref("chr1", 1410, 1420).lower() and _ref("chr1", 1400, 1410).islower()
    assert lit.seq[2].upper() == "ACGT"
    # a deletion with replacement bases: the bases, then the reference after the span
    src = pm.gintervals("chr2", 5000, 5004)
    lit = _vt_edits.literal(pm.gseq_edit_transplant(0, 1400, 1410, src).assign(chrom="chr1"), None, "v")
    assert lit[["start", "end"]].to_numpy().tolist() == [[1400, 1410]]
    assert lit.seq[0].upper() == (_ref("chr2", 5000, 5004) + _ref("chr1", 1410, 1416)).upper()
    # the widened spans overlap: an insertion of 3 bases and an implant 2 bases after it
    ed = pd.concat([pm.gseq_edit_insert(0, p, "AAA"), pm.gseq_edit_implant(0, p + 2, "C")]).assign(chrom="chr1")
    assert len(_vt_edits.literal(ed, "left", "v")) == 2
    with pytest.raises(ValueError, match="Virtual track v: .*overlap"):
        _vt_edits.literal(ed, None, "v")


def test_anchor_none_at_chromosome_end():
    size = 300000       # chr2, lower case at its end
    tail = _ref("chr2", size - 10, size)
    assert tail.islower()
    # a deletion whose fill runs past the end: the reference that is there, then N
    lit = _vt_edits.literal(pm.gseq_edit_delete(0, size - 10, size - 4).assign(chrom="chr2"), None, "v")
    assert lit[["start", "end"]].to_numpy().tolist() == [[size - 10, size - 4]]
    assert lit.seq[0] == tail[6:] + "NN"
    # an insertion whose bases run past the end: only the part inside the chromosome is written
    lit = _vt_edits.literal(pm.gseq_edit_insert(0, size - 1, "CGT").assign(chrom="chr2"), None, "v")
    assert lit[["start", "end"]].to_numpy().tolist() == [[size - 1, size]] and lit.seq[0] == "c"
    # an insertion at the very end writes nothing
    with pytest.warns(UserWarning, match="anchor=None.*insertion.*chromosome end"):
        assert len(_vt_edits.literal(pm.gseq_edit_insert(0, size, "CGT").assign(chrom="chr2"), None, "v")) == 0


def test_overlap_rule():
    p = 1320
    ed = pd.concat([pm.gseq_edit_implant(0, p, "CC"), pm.gseq_edit_insert(0, p, "TT"),
                    pm.gseq_edit_insert(0, p, "GG"),
                    pm.gseq_edit_implant(0, p, "A")]).assign(chrom=["chr1", "chr1", "chr1", "chr2"])
    lit = _vt_edits.literal(ed, "center", "v")
    # chromosomes in genome order; insertions first, in table order
    assert lit.chrom.tolist() == ["chr1", "chr1", "chr1", "chr2"]
    assert lit.seq.str.upper().tolist() == ["TT", "GG", "CC", "A"]
    assert (lit.end - lit.start).tolist() == [0, 0, 2, 1]
    two = pd.concat([pm.gseq_edit_implant(0, p, "ACGT"), pm.gseq_edit_implant(0, p + 3, "ACGT")])
    with pytest.raises(ValueError, match="Virtual track v: .*overlap"):
        _vt_edits.literal(two.assign(chrom="chr1"), "center", "v")
    with pytest.raises(ValueError, match="Virtual track vt: .*overlap"):
        pm.gvtrack_create("vt", None, "kmer.count", kmer="A", edits=two.assign(chrom="chr1"))
    assert "vt" not in pm.gvtrack_ls()
    inside = pd.concat([pm.gseq_edit_implant(0, p, "ACGT"), pm.gseq_edit_insert(0, p + 2, "A")])
    with pytest.raises(ValueError, match="overlap"):
        _vt_edits.literal(inside.assign(chrom="chr1"), "center", "v")
    # the same spans on two chromosomes do not overlap
    assert len(_vt_edits.literal(two.assign(chrom=["chr1", "chr2"]), "center", "v")) == 2
    with pytest.raises(ValueError, match="Virtual track v: .*not inside its chromosome"):
        _vt_edits.literal(pm.gseq_edit_implant(0, 499998, "ACGT").assign(chrom="chr1"), "center", "v")


def test_refusals():
    ed = pm.gseq_edit_implant(0, 1320, "ACGT").assign(chrom="chr1")
    with pytest.raises(ValueError, match="Virtual track v: .*function source"):
        pm.gvtrack_create("v", lambda intervals: np.zeros(len(intervals)), edits=ed)
    with pytest.raises(ValueError, match="Virtual track v: edits apply only"):
        pm.gvtrack_create("v", "dense_track", "avg", edits=ed)
    with pytest.raises(ValueError, match="Virtual track v: edits apply only"):
        pm.gvtrack_create("v", pm.gintervals("chr1", 0, 1000), "distance", edits=ed)
    with pytest.raises(ValueError, match="Virtual track v: anchor applies only with edits"):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", anchor="left")
    with pytest.raises(ValueError, match="Virtual track v: anchor applies only with edits"):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", anchor=None)
    with pytest.raises(ValueError, match="Virtual track v: edits need a 'chrom' column"):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=ed.drop(columns=["chrom", "row"]))
    with pytest.raises(ValueError, match="Virtual track v: anchor must be"):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=ed, anchor="middle")
    with pytest.raises(ValueError, match="Virtual track v: edits must be a DataFrame"):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=[1, 2])
    with pytest.raises(ValueError, match="Virtual track v: .*chrNope"):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=ed.assign(chrom="chrNope"))
    assert pm.gvtrack_ls() == []


def test_bad_tables_refused():
    def create(ed):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=ed)

    ed = pm.gseq_edit_implant(0, 1320, "ACGT").assign(chrom="chr1")
    with pytest.raises(ValueError, match="Virtual track v: unknown edit op 'swap'"):
        create(ed.assign(op="swap"))
    with pytest.raises(ValueError, match="Virtual track v: .*has end < start"):
        create(pm.gseq_edit_delete(0, 1330, 1320).assign(chrom="chr1"))
    tr = pm.gseq_edit_transplant(0, 1320, 1330, pm.gintervals("chr2", 5000, 5010)).assign(chrom="chr1")
    for bad in (tr.assign(start_src=299995, end_src=300005), tr.assign(start_src=5010, end_src=5000)):
        with pytest.raises(ValueError, match="Virtual track v: a transplant source is not an interval"):
            create(bad)
    with pytest.raises(ValueError, match="Virtual track v: a transplant source on chromosome chrNope"):
        create(tr.assign(chrom_src="chrNope"))
    mixed = pd.concat([ed, pm.gseq_edit_revcomp(0, 1400, 1410).assign(chrom="chr1")], ignore_index=True)
    with pytest.raises(ValueError, match="Virtual track v: an edit that writes a sequence has no 'seq'"):
        create(mixed.assign(op="seq"))
    with pytest.raises(ValueError, match="Virtual track v: the 'row' column of edits must hold whole numbers"):
        create(pm.gseq_edit_implant(0, 1320, "ACGT").assign(row=1.5))
    assert pm.gvtrack_ls() == []


def test_shuffle_without_torch(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "torch", None)
    sh = pm.gseq_edit_shuffle(0, 1450, 1480, seed=SEED)
    for ed in (sh.assign(chrom="chr1"), pm.gseq_edit_shuffle(0, 1450, 1480)):
        with pytest.raises(ImportError, match="Virtual track v: shuffle edits need torch"):
            pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=ed)
    ed = pm.gseq_edit_revcomp(0, 1450, 1480).assign(chrom="chr1")
    pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=ed)


def test_missing_chrom_or_row_refused():
    by_chrom = pm.gseq_edit_implant(0, 1320, "ACGT").drop(columns="row").assign(chrom="chr1")
    by_row = pm.gseq_edit_implant(0, 1400, "ACGT")
    with pytest.raises(ValueError, match="Virtual track v: the 'chrom' column of edits has missing values"):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=pd.concat([by_chrom, by_row]))
    with pytest.raises(ValueError, match="Virtual track v: the 'chrom' column of edits has missing values"):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=by_row.assign(chrom=None))
    with pytest.raises(ValueError, match="Virtual track v: the 'row' column of edits has missing values"):
        pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=by_row.assign(row=[np.nan]))
    assert pm.gvtrack_ls() == []


def test_registry_entry():
    ed = pm.gseq_edit_implant(0, 1320, "ACGT")
    # a row column next to chrom is ignored: the builders always make one
    pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=ed.assign(chrom="chr1"), anchor=None)
    cfg = pm.gvtrack_info("v")
    assert _shared._VTRACKS["v"]["edits_by"] == "chrom" and cfg["anchor"] is None
    assert list(cfg["edits"].columns) == ["chrom", "start", "end", "seq"]
    pm.gvtrack_create("m", GcModel(1024, 16, 32), head="gc", edits=ed)
    cfg = pm.gvtrack_info("m")
    assert _shared._VTRACKS["m"]["edits_by"] == "row" and cfg["anchor"] == "center"
    assert cfg["edits"].row.tolist() == [0] and cfg["edits"].seq.tolist() == ["ACGT"]


def test_chrom_alias():
    ed = pm.gseq_edit_implant(0, 1320, "ACGT").assign(chrom="1")
    assert _vt_edits.literal(ed, "center", "v").chrom.tolist() == ["chr1"]
    ed = pm.gseq_edit_implant(0, 1320, "ACGT").assign(chrom=2)
    assert _vt_edits.literal(ed, "center", "v").chrom.tolist() == ["chr2"]


def test_overwrite_name():
    ed = pm.gseq_edit_implant(0, 1320, "ACGT").assign(chrom="chr1")
    pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=ed)
    assert "edits" in pm.gvtrack_info("v")
    pm.gvtrack_create("v", None, "kmer.count", kmer="A")
    assert not {"edits", "edits_by", "anchor"} & set(dict.__getitem__(_shared._VTRACKS, "v"))


def test_unseeded_row_shuffle_fixed_at_creation():
    pytest.importorskip("torch")
    rows = pm.gintervals("chr1", [1200, 1200], [1700, 1700])
    ed = pd.concat([pm.gseq_edit_shuffle([0, 1], 1450, 1490, k=2),
                    pm.gseq_edit_shuffle(1, 1600, 1640, k=1, seed=SEED),
                    pm.gseq_edit_implant(0, 1300, "ACGT")], ignore_index=True)
    pm.gvtrack_create("v", None, "kmer.count", kmer="A", edits=ed)
    stored = pm.gvtrack_info("v")["edits"]
    seeds = stored.seed[stored.op == "shuffle"].tolist()
    assert seeds[0] >= 0 and seeds[0] == seeds[1] and seeds[2] == SEED
    assert (ed.seed[:2] == -1).all()        # the caller's table is not changed
    a = _vt_edits.literal_rows(stored, rows, "center", "v")
    b = _vt_edits.literal_rows(stored, rows, "center", "v")
    pd.testing.assert_frame_equal(a, b)
    assert a.seq[a.start == 1450].str.upper().tolist() != [_ref("chr1", 1450, 1490).upper()] * 2
