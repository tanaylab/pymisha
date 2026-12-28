"""gseq_model_observed and gseq_model_to_intervals: tracks and arrays in a model's output bins."""
import json
import shutil

import numpy as np
import pandas as pd
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel, ProbedGcModel

import pymisha as pm
from pymisha import _shared


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    """A synthetic genome with a ramp track: the position of each bp, plus 10000 on chr2."""
    root = tmp_path_factory.mktemp("gmb")
    bases = np.random.default_rng(60427).choice(list("ACGT"), size=(2, 1000))
    fasta = root / "genome.fa"
    fasta.write_text("".join(f">chr{i + 1}\n{''.join(b)}\n" for i, b in enumerate(bases)))
    pm.gdb_create(str(root / "db"), str(fasta))
    pm.gdb_init(str(root / "db"))
    at = np.arange(1000)
    iv = pd.DataFrame({"chrom": np.repeat(["chr1", "chr2"], 1000), "start": np.tile(at, 2), "end": np.tile(at, 2) + 1})
    pm.gtrack_create_sparse("ramp", "position of each bp", iv, np.concatenate([at, 10000 + at]).astype(float))
    yield
    pm.gdb_init(str(TESTDB_ROOT))
    shutil.rmtree(root / "db")


INFO = {"seq_len": 17, "bins": 4, "bin_size": 2}      # output is [start + 4, start + 12)


def _windows() -> pd.DataFrame:
    """Unsorted, with a repeated window, on two chromosomes, with metadata and an index."""
    start = np.array([108, 4, 108, 500])
    w = pd.DataFrame({"region_id": list("abcd"), "chrom": ["chr1", "chr1", "chr1", "chr2"], "start": start,
                      "end": start + 17, "score": [0.5, np.nan, 2.0, 3.0]})
    w.index = [7, 7, 3, 1]
    return w


def _bin_means(first_output_bp, bins=4, size=2):
    return np.array([[s + b * size + (size - 1) / 2 for b in range(bins)] for s in first_output_bp], dtype=float)


EXPECTED = _bin_means([112, 8, 112, 10504])


@pytest.mark.parametrize("model", [INFO, GcModel(17, 4, 2)])
def test_observed(model):
    w = _windows()
    given = w.copy()
    obs = pm.gseq_model_observed(model, w, "ramp")
    assert obs.shape == (4, 4, 1) and obs.dtype == np.float64
    np.testing.assert_array_equal(obs[:, :, 0], EXPECTED)
    np.testing.assert_array_equal(
        obs[:, :, 0], pm.gextract_matrix("ramp", pm.gseq_model_intervals(model, w), iterator=2))
    pd.testing.assert_frame_equal(w, given)


def test_observed_tracks_in_caller_order():
    offset = 3      # an expression sees the caller's variables
    obs = pm.gseq_model_observed(INFO, _windows(), ["ramp + offset", "ramp"])
    np.testing.assert_array_equal(obs, np.stack([EXPECTED + offset, EXPECTED], axis=2))
    assert pm.gseq_model_observed(INFO, _windows(), ["ramp"]).shape == (4, 4, 1)


def test_observed_pad():
    w = pd.DataFrame({"chrom": "chr1", "start": [-8, 990], "end": [9, 1007]})     # output [-4, 4) and [994, 1002)
    with pytest.raises(Exception, match="(?i)coordinate|chromosome"):
        pm.gseq_model_observed(INFO, w, "ramp")
    obs = pm.gseq_model_observed(INFO, w, "ramp", pad=True)[:, :, 0]
    np.testing.assert_array_equal(obs, [[np.nan, np.nan, 0.5, 2.5], [994.5, 996.5, 998.5, np.nan]])


@pytest.mark.parametrize("model", [INFO, GcModel(17, 4, 2)])
def test_zero_windows(model):
    w = _windows().iloc[:0]
    assert pm.gseq_model_observed(model, w, ["ramp", "ramp"]).shape == (0, 4, 2)
    assert pm.gseq_model_observed(model, w, "ramp").shape == (0, 4, 1)
    t = pm.gseq_model_to_intervals(model, w, np.empty((0, 4, 1), dtype=np.float32), heads=["x"])
    assert len(t) == 0 and t["x"].dtype == np.float32
    assert list(t.columns) == ["chrom", "start", "end", "region_id", "score", "window_idx", "bin_idx", "x"]
    with pytest.raises(ValueError, match="gseq_model_to_intervals: values"):
        pm.gseq_model_to_intervals(model, w, np.empty((0, 3, 1)), heads=["x"])


@pytest.mark.parametrize("tracks", [[], None, ["ramp", 1], ("ramp",)])
def test_observed_bad_tracks(tracks):
    with pytest.raises(ValueError, match="gseq_model_observed: tracks"):
        pm.gseq_model_observed(INFO, _windows(), tracks)


def test_saved_geometry_calls_no_model_and_table_needs_no_database(monkeypatch):
    info = json.loads(json.dumps(pm.gseq_model_info(GcModel(17, 4, 2))))
    obs = pm.gseq_model_observed(info, _windows(), "ramp")      # a dict has nothing to call
    np.testing.assert_array_equal(obs[:, :, 0], EXPECTED)
    monkeypatch.setattr(_shared, "_GROOT", None)
    assert len(pm.gseq_model_to_intervals(info, _windows(), obs, heads=["ramp"])) == 16
    with pytest.raises(Exception, match="(?i)database"):
        pm.gseq_model_observed(info, _windows(), "ramp")
    with pytest.raises(Exception, match="(?i)database"):
        pm.gseq_model_observed(info, _windows().iloc[:0], "ramp")


def test_live_model_is_scored_only_to_find_its_bins():
    m = ProbedGcModel(17, 4, 2)
    calls = []
    score = m.score
    m.score = lambda codes: (calls.append(len(codes)), score(codes))[1]
    obs = pm.gseq_model_observed(m, _windows(), "ramp")
    pm.gseq_model_to_intervals(m, _windows(), obs, heads=["ramp"])
    assert calls == [1]      # the one probe of the bin count


@pytest.mark.parametrize("model", [INFO, GcModel(17, 4, 2)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16, np.int64])
def test_to_intervals(model, dtype):
    w = _windows()
    given = w.copy()
    values = np.arange(4 * 4 * 3).reshape(4, 4, 3).astype(dtype)
    if values.dtype.kind == "f":
        values[1, 2, 0] = np.nan
    before = values.copy()
    heads = ["z", "a", "m"]
    t = pm.gseq_model_to_intervals(model, w, values, heads=heads)
    base = pm.gseq_model_intervals(model, w, per_bin=True)
    pd.testing.assert_frame_equal(t[list(base.columns)], base)
    assert list(t.columns) == [*base.columns, *heads]
    for j, head in enumerate(heads):
        assert t[head].dtype == dtype
        for i in range(4):
            for b in range(4):
                np.testing.assert_array_equal(t[head].iloc[i * 4 + b], before[i, b, j])
    assert t["start"].tolist()[:12] == [112, 114, 116, 118, 8, 10, 12, 14, 112, 114, 116, 118]
    t.loc[0, "z"] = 99      # the table does not share the array's memory
    np.testing.assert_array_equal(values, before)
    pd.testing.assert_frame_equal(w, given)


@pytest.mark.parametrize(("values", "heads", "message"), [
    (np.zeros((4, 4)), ["x"], "values"),
    (np.zeros((3, 4, 1)), ["x"], "values"),
    (np.zeros((4, 3, 1)), ["x"], "values"),
    (np.zeros((4, 4, 2)), ["x"], "values"),
    (np.zeros((4, 4, 1)), "x", "heads"),
    (np.zeros((4, 4, 0)), [], "heads"),
    (np.zeros((4, 4, 1)), [""], "heads"),
    (np.zeros((4, 4, 1)), [1], "heads"),
    (np.zeros((4, 4, 2)), ["x", "x"], "heads"),
    *[(np.zeros((4, 4, 1)), [c], "column") for c in
      ("chrom", "start", "end", "region_id", "score", "window_idx", "bin_idx")],
])
def test_to_intervals_refuses_before_expanding(monkeypatch, values, heads, message):
    expanded = []
    real = pm.gseq_model_intervals

    def spy(model, windows, *, per_bin=False):
        expanded.append(per_bin)
        return real(model, windows, per_bin=per_bin)

    monkeypatch.setattr("pymisha._model_bins.gseq_model_intervals", spy)
    with pytest.raises(ValueError, match=f"gseq_model_to_intervals: .*{message}"):
        pm.gseq_model_to_intervals(INFO, _windows(), values, heads=heads)
    assert True not in expanded


def test_brief_example():
    windows = pd.DataFrame({"chrom": ["chr1"] * 3, "start": [8, 4, 8], "end": [25, 21, 25], "region_id": list("abc")})
    obs = pm.gseq_model_observed(INFO, windows, "ramp")
    table = pm.gseq_model_to_intervals(INFO, windows, obs, heads=["ramp"])
    assert obs.shape == (3, 4, 1)
    assert table.start.tolist() == [12, 14, 16, 18, 8, 10, 12, 14, 12, 14, 16, 18]
    np.testing.assert_array_equal(table["ramp"], _bin_means([12, 8, 12]).ravel())


def test_to_intervals_without_indices():
    info = {"seq_len": 8, "bins": 2, "bin_size": 2}
    windows = pm.gintervals(["1", "1"], [100, 104], [108, 112]).assign(region_id=["a", "b"])  # overlapping
    values = np.arange(8, dtype=np.float32).reshape(2, 2, 2)
    full = pm.gseq_model_to_intervals(info, windows, values, heads=["x", "y"])
    got = pm.gseq_model_to_intervals(info, windows, values, heads=["x", "y"], include_indices=False)
    pd.testing.assert_frame_equal(got, full.drop(columns=["window_idx", "bin_idx"]))
    # the two names are free for heads, a real column of windows is still not
    named = pm.gseq_model_to_intervals(info, windows, values, heads=["window_idx", "bin_idx"],
                                       include_indices=False)
    assert list(named.columns) == ["chrom", "start", "end", "region_id", "window_idx", "bin_idx"]
    np.testing.assert_array_equal(named["window_idx"], values[:, :, 0].ravel())
    with pytest.raises(ValueError, match="'region_id'"):
        pm.gseq_model_to_intervals(info, windows, values, heads=["region_id", "y"], include_indices=False)
    with pytest.raises(ValueError, match="'bin_idx'"):
        pm.gseq_model_to_intervals(info, windows, values, heads=["x", "bin_idx"])
    with pytest.raises(ValueError, match="include_indices"):
        pm.gseq_model_to_intervals(info, windows, values, heads=["x", "y"], include_indices=1)
