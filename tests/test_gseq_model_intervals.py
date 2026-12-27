"""gseq_model_intervals and gseq_model_info: where a model's output is on the genome."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _model_vt


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    """A synthetic genome with a track of the G/C count of every bp."""
    root = tmp_path_factory.mktemp("gmi")
    bases = np.random.default_rng(60427).choice(list("ACGT"), size=(2, 1000))
    fasta = root / "genome.fa"
    fasta.write_text("".join(f">chr{i + 1}\n{''.join(b)}\n" for i, b in enumerate(bases)))
    pm.gdb_create(str(root / "db"), str(fasta))
    pm.gdb_init(str(root / "db"))
    at = np.arange(1000)
    iv = pd.DataFrame({"chrom": np.repeat(["chr1", "chr2"], 1000), "start": np.tile(at, 2), "end": np.tile(at, 2) + 1})
    pm.gtrack_create_sparse("gc", "G/C of each bp", iv, np.isin(bases, ["C", "G"]).ravel().astype(float))
    yield
    pm.gdb_init(str(TESTDB_ROOT))
    shutil.rmtree(root / "db")


def _windows(start, seq_len, chrom="chr1", **more) -> pd.DataFrame:
    start = np.asarray(start)
    return pd.DataFrame({"chrom": chrom, "start": start, "end": start + seq_len, **more})


def _coords(iv: pd.DataFrame) -> list:
    return iv[["start", "end"]].to_numpy().tolist()


@pytest.mark.parametrize(("seq_len", "bins", "bin_size", "left", "right"),
                         [(16, 4, 4, 0, 0), (16, 4, 2, 4, 4), (17, 4, 2, 4, 5), (19, 3, 4, 3, 4)])
def test_geometry(seq_len, bins, bin_size, left, right):
    m = GcModel(seq_len, bins, bin_size)
    assert pm.gseq_model_info(m) == {
        "seq_len": seq_len, "bins": bins, "bin_size": bin_size, "output_span": bins * bin_size,
        "left_crop": left, "right_crop": right, "track_names": ["gc", "idx"]}
    assert _coords(pm.gseq_model_intervals(m, _windows([100], seq_len))) == [[100 + left, 100 + seq_len - right]]


def test_rows_and_columns():
    # unsorted, overlapping and repeated, with an index and columns of the caller's
    w = _windows([500, 100, 108, 100], 16, chrom=["chr2", "chr1", "chr1", "chr1"], name=list("abcd"), strand=1)
    w.index = [7, 7, 3, 1]
    given = w.copy()
    m = GcModel(16, 4, 2)
    iv = pm.gseq_model_intervals(m, w)
    pd.testing.assert_frame_equal(w, given)
    assert list(iv.columns) == list(w.columns) and list(iv.index) == [0, 1, 2, 3]
    assert _coords(iv) == [[504, 512], [104, 112], [112, 120], [104, 112]]
    assert iv["name"].tolist() == list("abcd") and iv["chrom"].tolist() == w["chrom"].tolist()

    b = pm.gseq_model_intervals(m, w, per_bin=True)
    assert list(b.columns) == [*w.columns, "window_idx", "bin_idx"] and list(b.index) == list(range(16))
    assert b["window_idx"].tolist() == np.repeat(range(4), 4).tolist() and b["bin_idx"].tolist() == [0, 1, 2, 3] * 4
    assert _coords(b)[:5] == [[504, 506], [506, 508], [508, 510], [510, 512], [104, 106]]
    assert b["name"].tolist() == list("aaaabbbbccccdddd")
    with pytest.raises(ValueError, match="gseq_model_intervals: windows already has a column bin_idx"):
        pm.gseq_model_intervals(m, w.assign(bin_idx=0), per_bin=True)


def _sources(seq_len, bins, bin_size):
    """The same geometry as a live model and as the dictionary of gseq_model_info."""
    m = GcModel(seq_len, bins, bin_size)
    return [m, json.loads(json.dumps(pm.gseq_model_info(m)))]


@pytest.mark.parametrize("src", _sources(16, 4, 2))
def test_coordinate_columns_come_first(src):
    """The result goes straight into gextract_matrix, whatever the caller's column order."""
    w = _windows([100], 16).assign(name="a")[["name", "start", "chrom", "end"]]
    for iv in (pm.gseq_model_intervals(src, w), pm.gseq_model_intervals(src, w, per_bin=True)):
        assert list(iv.columns)[:4] == ["chrom", "start", "end", "name"]
    assert pm.gextract_matrix("gc", pm.gseq_model_intervals(src, w), iterator=2).shape == (1, 4)


@pytest.mark.parametrize("src", _sources(16, 4, 2))
def test_per_bin_of_a_table_that_refuses_duplicate_labels(src):
    """per_bin repeats each row, so the labels repeat before the index is dropped."""
    w = _windows([100, 300], 16).set_flags(allows_duplicate_labels=False)
    b = pm.gseq_model_intervals(src, w, per_bin=True)
    assert _coords(b)[:5] == [[104, 106], [106, 108], [108, 110], [110, 112], [304, 306]]


def test_heads_are_checked_before_the_windows():
    """A call wrong in both ways names the heads, as it did before the check moved to _placed."""
    m, w = GcModel(16, 4, 2), _windows([100, 200], 16).assign(end=[116, 217])
    with pytest.raises(ValueError, match="'bad' is not a head of the model"):
        pm.gseq_model_score(m, w, heads=["bad"])
    with pytest.raises(ValueError, match="row 1 is 17 bp long"):
        pm.gseq_model_score(m, w, heads=["gc"])


@pytest.mark.parametrize("per_bin", [False, True])
def test_no_windows(per_bin):
    iv = pm.gseq_model_intervals(GcModel(16, 4, 2), _windows([100], 16).iloc[:0], per_bin=per_bin)
    assert len(iv) == 0 and list(iv.columns)[:3] == ["chrom", "start", "end"]


def test_chrom_alias():
    assert pm.gseq_model_intervals(GcModel(16, 4, 2), _windows([100], 16, chrom="1"))["chrom"].tolist() == ["chr1"]


@pytest.mark.parametrize("call", [pm.gseq_model_intervals, pm.gseq_model_score])
def test_refused(call):
    """The two functions refuse the same windows and models."""
    m, w = GcModel(16, 4, 2), _windows([100, 200], 16)
    fn = call.__name__
    for bad, why in ((w.assign(end=[116, 217]), "row 1 is 17 bp long"),
                     (w.assign(strand=[1, -1]), "strand is -1 in row 1"),
                     (w.assign(chrom="chrQ"), "chrQ"), (w.drop(columns="end"), "windows must be"),
                     (w.assign(start=[100.5, 200]), "whole numbers"), ("chr1", "windows must be")):
        with pytest.raises(ValueError, match=f"^{fn}: .*{why}"):
            call(m, bad)
    with pytest.raises(ValueError, match=f"^{fn}: the model has no"):
        call(object(), w)

    class TooLong(ProbedGcModel):
        def score(self, codes):
            return np.zeros((len(codes), 9, 2))

    with pytest.raises(ValueError, match=f"^{fn}: the model's output span .* exceeds its seq_len"):
        call(TooLong(16, 4, 2), w)


def test_probed_once_and_after_changes():
    m, w = ProbedGcModel(16, 4, 2), _windows([100, 300], 16)
    for _ in range(2):
        pm.gseq_model_intervals(m, w)
        pm.gseq_model_info(m)
    assert (m.calls, m.windows) == (1, 1)       # the probe: the windows themselves are not scored
    m.n_bins, m.cache_key = 2, "two bins"
    assert _coords(pm.gseq_model_intervals(m, w)) == [[106, 110], [306, 310]]
    m.bin_size = 4
    assert _coords(pm.gseq_model_intervals(m, w)) == [[104, 112], [304, 312]]
    assert m.calls == 3


def test_genome_not_read(monkeypatch):
    def refuse(*args, **kw):
        raise AssertionError("the genome was read")
    monkeypatch.setattr(_model_vt, "window_codes", refuse)
    pm.gseq_model_intervals(GcModel(16, 4, 2), _windows([100], 16))


@pytest.mark.parametrize(("seq_len", "bins", "bin_size"), [(16, 4, 4), (16, 4, 2), (19, 3, 4)])
def test_aligned_with_track(seq_len, bins, bin_size):
    """The model counts G/C from the sequence; the track holds the same, read by coordinates."""
    m = GcModel(seq_len, bins, bin_size, heads=("gc",))
    w = _windows([500, 101, 108, 101], seq_len, chrom=["chr2", "chr1", "chr1", "chr1"])
    predicted = pm.gseq_model_score(m, w)[:, :, 0]
    assert len(np.unique(predicted)) > 1
    iv = pm.gseq_model_intervals(m, w)
    np.testing.assert_allclose(pm.gextract_matrix("gc", iv, iterator=bin_size) * bin_size, predicted)
    b = pm.gseq_model_intervals(m, w, per_bin=True)
    one_by_one = pm.gextract_matrix("gc", b[["chrom", "start", "end"]], iterator=bin_size)
    np.testing.assert_allclose(one_by_one.reshape(predicted.shape) * bin_size, predicted)


def test_past_chromosome_ends():
    m = GcModel(16, 4, 2, heads=("gc",))
    w = _windows([-7, 990], 16)
    iv = pm.gseq_model_intervals(m, w)
    assert _coords(iv) == [[-3, 5], [994, 1002]]
    assert _coords(pm.gseq_model_intervals(m, w, per_bin=True))[:2] == [[-3, -1], [-1, 1]]
    observed = pm.gextract_matrix("gc", iv, iterator=2, pad=True) * 2
    inside = ~np.isnan(observed)
    assert inside.tolist() == [[False, False, True, True], [True, True, True, False]]
    np.testing.assert_allclose(observed[inside], pm.gseq_model_score(m, w)[:, :, 0][inside])


@pytest.mark.parametrize("per_bin", [False, True])
def test_saved_geometry_without_database(monkeypatch, per_bin):
    import json

    from pymisha import intervals

    model = GcModel(17, 4, 2)
    info = json.loads(json.dumps(pm.gseq_model_info(model)))
    w = _windows([100, -9, 100], 17, name=list("abc"))
    expected = pm.gseq_model_intervals(model, w, per_bin=per_bin)

    def unexpected(*args, **kwargs):
        raise AssertionError("Access to a model or database")

    monkeypatch.setattr(_model_vt, "model_geometry", unexpected)
    monkeypatch.setattr(intervals, "gintervals_all", unexpected)
    got = pm.gseq_model_intervals(info, w, per_bin=per_bin)
    pd.testing.assert_frame_equal(got, expected)
    compact = {k: info[k] for k in ("seq_len", "bins", "bin_size")}
    assert pm.gseq_model_intervals(compact, w.assign(chrom="1")).chrom.tolist() == ["1"] * 3
    with pytest.raises(ValueError, match="strand"):
        pm.gseq_model_intervals(info, w.assign(strand=-1))
    with pytest.raises(ValueError, match="seq_len"):
        pm.gseq_model_intervals(info, w.assign(end=w.end + 1))


@pytest.mark.parametrize("bad", [{"bins": True}, {"bin_size": 0}, {"seq_len": 1},
                                 {"left_crop": 7}, {"output_span": 9}, {"right_crop": 3}])
def test_invalid_saved_geometry(bad):
    with pytest.raises(ValueError, match="gseq_model_intervals"):
        pm.gseq_model_intervals({"seq_len": 16, "bins": 4, "bin_size": 2} | bad, _windows([100], 16))


def test_per_bin_must_be_a_flag():
    with pytest.raises(ValueError, match="per_bin must be True or False"):
        pm.gseq_model_intervals(GcModel(16, 4, 2), _windows([100], 16), per_bin="yes")
