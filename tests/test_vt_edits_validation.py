"""Checks of an edits table and of what is done with it: bases, columns, whole numbers, warnings
for unseeded shuffles and for edits far from their row, and what gvtrack_info returns."""
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel

import pymisha as pm
from pymisha import _vt_edits

SEED = 60427


@pytest.fixture(autouse=True)
def _clean():
    pm.gvtrack_clear()
    yield
    pm.gvtrack_clear()


def _site() -> pd.DataFrame:
    return pd.DataFrame({"chrom": ["chr1"], "start": [1320], "end": [1323]})


def _kmer(name: str, edits: pd.DataFrame, **kw) -> None:
    pm.gvtrack_create(name, None, "kmer.count", kmer="A", edits=edits, **kw)


@pytest.mark.parametrize("seq", ["AéG", "ZZ!", "AC-", "A G"])
def test_bases_other_than_acgtn_refused(seq):
    ed = pm.gseq_edit_implant(_site(), ["ACG"]).assign(seq=seq)
    with pytest.raises(ValueError, match=r"Virtual track v: .*row 0.*A, C, G, T or N"):
        _kmer("v", ed)
    assert pm.gvtrack_ls() == []
    by_row = pm.gseq_edit_implant(0, 1320, "ACG").assign(seq=seq)
    _kmer("v", by_row)      # a row table is made into bases at the query
    lib = pd.DataFrame({"chrom": ["chr1"], "start": [1300], "end": [1400]})
    with pytest.raises(ValueError, match=r"Virtual track v: .*row 0.*A, C, G, T or N"):
        pm.gextract("v", lib, iterator=lib)
    with pytest.raises(ValueError, match=r"gseq_model_score: .*row 0.*A, C, G, T or N"):
        pm.gseq_model_score(GcModel(64, 1, 64), lib.assign(end=1364), by_row)


def test_any_case_and_n_accepted():
    _kmer("v", pm.gseq_edit_implant(_site(), ["aNg"]))
    assert pm.gvtrack_info("v")["edits"].seq.str.upper().tolist() == ["ANG"]


@pytest.mark.parametrize("drop, op", [("seq", "seq"), ("k", "shuffle"), ("seed", "shuffle"),
                                      ("chrom_src", "copy")])
def test_missing_column_of_an_op(drop, op):
    ed = {"seq": pm.gseq_edit_implant(_site(), ["ACG"]),
          "shuffle": pm.gseq_edit_shuffle(_site(), k=1, seed=SEED),
          "copy": pm.gseq_edit_transplant(_site(), _site().assign(start=5000, end=5003))}[op]
    with pytest.raises(ValueError, match=f"Virtual track v: edits with op '{op}' need a '{drop}' column"):
        _kmer("v", ed.drop(columns=drop))


@pytest.mark.parametrize("col, value", [("start", 1320.5), ("end", 1323.7), ("start", np.inf), ("end", np.nan)])
def test_positions_must_be_whole(col, value):
    ed = pm.gseq_edit_delete(_site()).assign(**{col: value})
    with pytest.raises(ValueError, match=f"Virtual track v: the '{col}' of the edit in row 0"):
        _kmer("v", ed)


def test_whole_floats_accepted():
    ed = pm.gseq_edit_implant(_site(), ["ACG"])
    _kmer("v", ed.assign(start=1320.0, end=1323.0))
    assert pm.gvtrack_info("v")["edits"].start.tolist() == [1320]


@pytest.mark.parametrize("row", [np.inf, -np.inf, 0.5])
def test_row_must_be_a_finite_whole_number(row):
    ed = pm.gseq_edit_implant(0, 1320, "ACG").assign(row=row)
    with pytest.raises(ValueError, match="'row' column of edits must hold whole numbers"):
        _kmer("v", ed)


@pytest.mark.parametrize("value", [np.inf, np.nan, 10.5])
def test_model_score_window_coordinates(value):
    windows = pd.DataFrame({"chrom": ["chr1"], "start": [value], "end": [value + 64]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="gseq_model_score: the 'start' column of windows"):
            pm.gseq_model_score(GcModel(64, 1, 64), windows)


@pytest.mark.parametrize("dtype", [np.uint64, np.uint8, np.int32])
def test_repeat_counts_of_any_integer_type(dtype):
    iv = pd.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 100], "end": [50, 150]})
    assert pm.gintervals_repeat(iv, np.array([2, 1], dtype=dtype))["window"].tolist() == [0, 0, 1]
    assert pm.gintervals_repeat(iv, dtype(2))["window"].tolist() == [0, 0, 1, 1]


def test_unseeded_shuffle_warns_at_create():
    pytest.importorskip("torch")
    with pytest.warns(UserWarning, match="Virtual track a: .*seed="):
        _kmer("a", pm.gseq_edit_shuffle(_site(), k=1))
    with pytest.warns(UserWarning, match="Virtual track b: .*seed="):
        _kmer("b", pm.gseq_edit_shuffle(0, 1320, 1340, k=1))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _kmer("c", pm.gseq_edit_shuffle(_site(), k=1, seed=SEED))
        _kmer("d", pm.gseq_edit_implant(_site(), ["ACG"]))
        pm.gseq_model_score(GcModel(64, 1, 64), pd.DataFrame({"chrom": ["chr1"], "start": [1300], "end": [1364]}),
                            pm.gseq_edit_shuffle(0, 1320, 1340, k=1))


def test_edits_far_from_their_row_warn():
    lib = pd.DataFrame({"chrom": ["chr1"] * 3, "start": [5000, 5000, 20000], "end": [5100, 5100, 20100]})
    far = pm.gseq_edit_implant([0, 1, 2], [100000, 5010, 20010], "ACGT")      # row 0: nothing reads it
    near = pm.gseq_edit_implant([0, 1, 2], [5010, 5010, 20010], "ACGT")
    m = GcModel(64, 1, 64)
    _kmer("k_far", far)
    _kmer("k_near", near)
    pm.gvtrack_create("m_far", m, func="sum", head="gc", edits=far)
    pm.gvtrack_create("m_near", m, func="sum", head="gc", edits=near)
    for name in ("k_far", "m_far"):
        with pytest.warns(UserWarning, match=f"Virtual track {name}: 1 of 3 edits are far .*row 0"):
            got = pm.gextract(name, lib, iterator=lib)
        assert len(got) == 3
    windows = lib.assign(end=lib["start"] + 64)
    with pytest.warns(UserWarning, match="gseq_model_score: 1 of 3 edits are far .*row 0"):
        pm.gseq_model_score(m, windows, far)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pm.gextract(["k_near", "m_near"], lib, iterator=lib)
        pm.gseq_model_score(m, windows, near)


def test_edits_a_deletion_brings_in_do_not_warn():
    """A far edit of a row with a deletion can be read: no warning that it is far."""
    lib = pd.DataFrame({"chrom": ["chr1"], "start": [5000], "end": [5100]})
    dels = pd.concat([pm.gseq_edit_delete(0, 5010, 5090), pm.gseq_edit_delete(0, 5100, 6300)],
                     ignore_index=True)
    ed = pd.concat([dels, pm.gseq_edit_implant(0, 6310, "C" * 60)], ignore_index=True)
    pm.gvtrack_create("k_in", None, "kmer.count", kmer="C", edits=ed, anchor="left")
    pm.gvtrack_create("k_out", None, "kmer.count", kmer="C", edits=dels, anchor="left")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = pm.gextract(["k_in", "k_out"], lib, iterator=lib)
    assert got["k_in"].iloc[0] > got["k_out"].iloc[0]


def test_whole_floats_outside_int64_refused():
    ed = pm.gseq_edit_implant(_site(), ["ACG"]).assign(start=1e19, end=1e19 + 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="Virtual track v: the 'start' of the edit in row 0 .*int64"):
            _kmer("v", ed)


def test_info_hides_the_address_mode_and_copies_the_edits():
    _kmer("v", pm.gseq_edit_implant(_site(), ["ACG"]))
    _kmer("r", pm.gseq_edit_implant(0, 1320, "ACG"))
    for name in ("v", "r"):
        info = pm.gvtrack_info(name)
        assert "edits_by" not in info and info["anchor"] == "center"
        info["edits"]["seq"] = "TTT"
        info["edits"]["note"] = 1
        again = pm.gvtrack_info(name)["edits"]
        assert "note" not in again.columns and again.seq.str.upper().tolist() == ["ACG"]


def test_network_as_source_refused():
    class Net:
        def forward(self, x):
            return x

        def parameters(self):
            return []

        def __call__(self, x):
            return self.forward(x)

    with pytest.raises(ValueError, match="Virtual track v: the source is a network .*score"):
        pm.gvtrack_create("v", Net())
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="Virtual track v: the source is a network .*Linear"):
        pm.gvtrack_create("v", torch.nn.Linear(2, 2))
    assert pm.gvtrack_ls() == []


def test_variants_name_the_edits_before_the_variants_parameter():
    def f(intervals, edits=None):
        return np.zeros(len(intervals))

    pm.gvtrack_create("f", f, edits=pm.gseq_edit_implant(_site(), ["ACG"]))
    with pytest.raises(ValueError, match="virtual track f has edits of its own"):
        pm.gextract_variants("f", pd.DataFrame({"chrom": ["chr1"], "start": [1300], "end": [1400]}),
                             iterator=100)


def test_extract_edited_says_how_to_address_windows():
    pytest.importorskip("torch")
    windows = pd.DataFrame({"chrom": ["chr1"], "start": [1300], "end": [1400]})
    with pytest.raises(ValueError, match="row="):
        pm.gseq_extract_edited(windows, pm.gseq_edit_implant(_site(), ["ACG"]), device="cpu")


@pytest.fixture
def short_seq_db(tmp_path):
    """A copy of the test database whose chr1.seq ends on a lower-case base, well before the
    chromosome does. Yields the position of that base."""
    dst = tmp_path / "db"
    shutil.copytree(TESTDB_ROOT, dst, symlinks=True)
    for f in dst.rglob(".db.cache*"):
        f.unlink()
    p = dst / "seq" / "chr1.seq"
    data = p.read_bytes()[:200000]
    last = max(i for i in range(len(data)) if data[i:i + 1].islower() and data[i - 1:i].isupper())
    p.write_bytes(data[:last + 1])
    pm.gdb_init(str(dst))
    yield last
    pm.gdb_init(str(TESTDB_ROOT))


@pytest.mark.parametrize("anchor", ["center", None])
def test_edit_across_the_end_of_a_short_sequence_file(short_seq_db, anchor):
    last = short_seq_db
    # over the last two bases of the file (upper, lower) and two the file does not hold
    ed = pm.gseq_edit_implant(pd.DataFrame({"chrom": ["chr1"], "start": [last - 1], "end": [last + 3]}), ["ACGT"])
    assert _vt_edits.literal(ed, anchor, "v").seq.tolist() == ["AcGT"]
    # all of the replaced bases the file holds are lower case: the others are not
    ed = pm.gseq_edit_implant(pd.DataFrame({"chrom": ["chr1"], "start": [last], "end": [last + 3]}), ["ACG"])
    assert _vt_edits.literal(ed, anchor, "v").seq.tolist() == ["aCG"]
    rc = pm.gseq_edit_revcomp(pd.DataFrame({"chrom": ["chr1"], "start": [last - 1], "end": [last + 2]}))
    got = _vt_edits.literal(rc, anchor, "v").seq.iloc[0]     # the base the file lacks comes first
    assert len(got) == 3 and got[0] == "N" and "N" not in got[1:].upper()
    _kmer("v", ed, anchor=anchor)
    row = pd.DataFrame({"chrom": ["chr1"], "start": [last - 10], "end": [last + 1]})
    assert len(pm.gextract("v", row, iterator=row)) == 1


@pytest.mark.parametrize("col", ["start", "end"])
def test_fractional_transplant_source(col):
    source = _site()
    source[col] = source[col] + 0.5
    with pytest.raises(ValueError, match="whole numbers"):
        pm.gseq_edit_transplant(_site(), source)

    edits = pm.gseq_edit_transplant(_site(), _site())
    edits[col + "_src"] = source[col]
    with pytest.raises(ValueError, match="whole numbers"):
        _kmer("badcopy", edits)


def test_deletion_ending_at_short_file_eof_pads_with_n(short_seq_db):
    from pymisha import _pymisha

    last = short_seq_db
    # Replace the last two bases with A. The next reference read begins at EOF.
    codes = _pymisha.pm_seq_edited(["chr1"], [0], [last - 1], 4, [0],
                                   np.array([last - 1]), np.array([last + 1]), ["A"], [0], 0)
    assert codes.tolist() == [[0, 4, 4, 4]]


def test_unanchored_row_insertion_at_chromosome_end_warns():
    rows = pd.DataFrame({"chrom": ["chr1"], "start": [499990], "end": [500000]})
    ed = pm.gseq_edit_insert(0, 500000, "AC")
    with pytest.warns(UserWarning, match="anchor=None.*insertion.*chromosome end"):
        assert _vt_edits.literal_rows(ed, rows, None, "v").empty


@pytest.mark.parametrize("by_row", [False, True])
def test_substitution_over_short_file_eof(short_seq_db, by_row):
    row = pm.gintervals("chr1", short_seq_db - 1, short_seq_db + 3)
    ed = pm.gseq_edit_implant(row, "AAAA", row=0 if by_row else None)
    _kmer("v", ed)
    assert pm.gextract("v", row, iterator=row)["v"].tolist() == [4]


@pytest.mark.parametrize("field", ["row", "start", "end", "start_src", "end_src"])
def test_edited_tensor_rejects_fractional_coordinates(field):
    pytest.importorskip("torch")
    edits = pm.gseq_edit_transplant(_site(), _site(), row=0)
    edits[field] = edits[field] + 0.5
    with pytest.raises(ValueError, match="whole numbers"):
        pm.gseq_extract_edited(_site(), edits, device="cpu")


def test_edit_builders_reject_fractional_positions():
    with pytest.raises(ValueError, match="whole numbers"):
        pm.gseq_edit_delete(0.5, 100, 101)
    with pytest.raises(ValueError, match="whole numbers"):
        pm.gseq_edit_insert(_site().assign(start=100.5), "A")


def test_masked_count_at_and_past_short_file_eof_is_zero(short_seq_db):
    # as in R misha: a bin the file holds no base of counts no masked base
    pm.gvtrack_create("m", None, "masked.count")
    for start in (short_seq_db + 1, short_seq_db + 5):
        row = pm.gintervals("chr1", start, start + 4)
        assert pm.gextract("m", row, iterator=row)["m"].tolist() == [0]
    pm.gvtrack_rm("m")


def test_edit_elsewhere_leaves_read_past_short_file_eof(short_seq_db):
    # a read past the file's end is as long as without edits unless an edit reaches there
    row = pm.gintervals("chr1", short_seq_db - 9, short_seq_db + 11)
    far = pm.gseq_edit_implant(pm.gintervals("chr1", 10, 12), "AA")
    pm.gvtrack_create("plain", None, "masked.frac")
    pm.gvtrack_create("edited", None, "masked.frac", edits=far)
    got = pm.gextract(["plain", "edited"], row, iterator=row)
    assert got["edited"].tolist() == got["plain"].tolist()
    pm.gvtrack_rm("plain")
    pm.gvtrack_rm("edited")
