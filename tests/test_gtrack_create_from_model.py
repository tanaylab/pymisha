"""gtrack_create_from_model: all heads of a model as Dense tracks, in one pass over the genome."""
import shutil

import numpy as np
import pytest
from _dbpath import TESTDB_ROOT
from _fake_models import GcModel

import pymisha as pm
from pymisha import _model_vt, _pymisha

_SEQ_LEN, _BIN = 2048, 32


@pytest.fixture(scope="module", autouse=True)
def _db(tmp_path_factory):
    root = tmp_path_factory.mktemp("gcfm") / "test"
    shutil.copytree(TESTDB_ROOT, root)
    pm.gdb_init(str(root))
    yield
    pm.gdb_init(str(TESTDB_ROOT))


def _vtrack_values(model, head, stride):
    pm.gvtrack_create("v", model, head=head, stride=stride)
    try:
        return pm.gextract("v", pm.gintervals_all(), iterator=_BIN)
    finally:
        pm.gvtrack_rm("v")


@pytest.mark.parametrize("bins,stride", [(32, None), (32, 512), (3, None), (3, 64)])
def test_tracks_equal_the_model_virtual_track(bins, stride):
    model = GcModel(_SEQ_LEN, bins, _BIN)
    _model_vt.model_geometry(model, "probe")
    model.windows = 0
    tracks = pm.gtrack_create_from_model(model, prefix="p_", suffix="_s", stride=stride, overwrite=True)
    scored = model.windows
    _pymisha.pm_dbreload()
    assert tracks == ["p_gc_s", "p_idx_s"]
    try:
        for head, track in zip(model.track_names, tracks, strict=True):
            want = _vtrack_values(model, head, stride)
            got = pm.gextract(track, pm.gintervals_all(), iterator=_BIN)
            assert got[["chrom", "start", "end"]].equals(want[["chrom", "start", "end"]])
            np.testing.assert_array_equal(got[track].to_numpy(), want["v"].to_numpy().astype(np.float32))
            assert pm.gtrack_info(track)["bin_size"] == _BIN
        # one pass for both heads: the windows of one genome plan
        sizes = pm.gintervals_all()["end"].to_numpy()
        span = bins * _BIN
        assert scored == sum(-(-(s // _BIN * _BIN) // (stride or span)) for s in sizes)
    finally:
        for t in tracks:
            pm.gtrack_rm(t, force=True)
        _pymisha.pm_dbreload()


def test_heads_subset_and_errors():
    model = GcModel(_SEQ_LEN, 32, _BIN)
    tracks = pm.gtrack_create_from_model(model, heads=["idx"], prefix="only_")
    _pymisha.pm_dbreload()
    try:
        assert tracks == ["only_idx"]
        with pytest.raises(ValueError, match="only_idx"):       # exists, overwrite=False
            pm.gtrack_create_from_model(model, heads=["idx"], prefix="only_")
    finally:
        pm.gtrack_rm("only_idx", force=True)
        _pymisha.pm_dbreload()
    with pytest.raises(ValueError, match="gtrack_create_from_model: .*nope"):
        pm.gtrack_create_from_model(model, heads=["nope"])
    with pytest.raises(ValueError, match="gtrack_create_from_model: stride"):
        pm.gtrack_create_from_model(model, stride=48)
    with pytest.raises(ValueError, match="gtrack_create_from_model: stride"):
        pm.gtrack_create_from_model(model, stride=0)
