import io
import os
import pickle
import shutil
import tarfile
import warnings
from pathlib import Path

import numpy as np
import pytest
from _dbpath import TESTDB_ROOT

import pymisha as pm
import pymisha.db_create as db_create
import pymisha.intervals as intervals_mod
import pymisha.liftover as liftover_mod
from pymisha._safe_pickle import restricted_loads
from pymisha.tracks import _validate_track_name

TEST_DB = TESTDB_ROOT


def _copy_db(tmp_path: Path) -> Path:
    dst = tmp_path / "trackdb" / "test"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(TEST_DB, dst)
    return dst


def _track_var_dir(track):
    root = pm.gtrack_dataset(track)
    track_path = Path(root) / "tracks" / f"{track.replace('.', '/')}.track"
    return track_path / "vars"


def test_gtrack_var_rejects_path_traversal_name(tmp_path):
    root = _copy_db(tmp_path)
    try:
        pm.gdb_init(str(root))
        with pytest.raises(ValueError):
            pm.gtrack_var_set("dense_track", "../escape", 1)
    finally:
        pm.gdb_init(str(TEST_DB))


def test_gtrack_var_rejects_unsafe_pickle_payload(tmp_path):
    marker = tmp_path / "pwned"
    root = _copy_db(tmp_path)

    class _Exploit:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    try:
        pm.gdb_init(str(root))
        payload = pickle.dumps(_Exploit(), protocol=pickle.HIGHEST_PROTOCOL)
        var_dir = _track_var_dir("dense_track")
        var_dir.mkdir(parents=True, exist_ok=True)
        (var_dir / "malicious").write_bytes(payload)

        with pytest.raises(ValueError):
            pm.gtrack_var_get("dense_track", "malicious")
        assert not marker.exists()
    finally:
        pm.gdb_init(str(TEST_DB))


def test_gtrack_var_set_rejects_unsupported_object_types(tmp_path):
    root = _copy_db(tmp_path)

    class _Custom:
        pass

    try:
        pm.gdb_init(str(root))
        with pytest.raises(TypeError):
            pm.gtrack_var_set("dense_track", "custom_obj", _Custom())
    finally:
        pm.gdb_init(str(TEST_DB))


def test_gsynth_load_rejects_unsafe_pickle(tmp_path):
    marker = tmp_path / "gsynth_pwned"

    class _Exploit:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    payload_path = tmp_path / "model.pkl"
    payload_path.write_bytes(pickle.dumps(_Exploit(), protocol=pickle.HIGHEST_PROTOCOL))

    with pytest.raises(Exception):
        pm.gsynth_load(str(payload_path))
    assert not marker.exists()


def _frombuffer_stand_in(buf, dtype, shape, order):
    raise AssertionError("never called: its name is replaced in the pickle")


def _numpy1_pickle(value, module=b"numpy.core.numeric", name=b"_frombuffer"):
    """*value* pickled as under numpy 1.x: each array as a call of numpy.core.numeric._frombuffer
    (or of another function named by *module* and *name*)."""

    class _Pickler(pickle.Pickler):
        def reducer_override(self, obj):
            if isinstance(obj, np.ndarray):
                return _frombuffer_stand_in, (obj.tobytes(), obj.dtype, obj.shape, "C")
            return NotImplemented

    buf = io.BytesIO()
    _Pickler(buf, protocol=3).dump(value)   # protocol 3 names a function by a GLOBAL text line
    stand_in = f"c{__name__}\n_frombuffer_stand_in\n".encode()
    assert stand_in in buf.getvalue()
    return buf.getvalue().replace(stand_in, b"c" + module + b"\n" + name + b"\n")


def test_numpy1_array_pickle_is_read():
    value = {"a": np.arange(4.0), "b": np.array([[1, 2], [3, 4]], dtype=np.int32)}
    data = _numpy1_pickle(value)
    assert b"numpy.core.numeric" in data
    with warnings.catch_warnings():
        warnings.simplefilter("error")   # not through numpy 2's deprecated numpy.core
        got = restricted_loads(data)
    np.testing.assert_array_equal(got["a"], value["a"])
    np.testing.assert_array_equal(got["b"], value["b"])
    assert got["b"].dtype == np.int32


def test_numpy2_array_pickle_is_read():
    value = np.arange(5.0)
    data = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    np.testing.assert_array_equal(restricted_loads(data), value)
    data = _numpy1_pickle(value, module=b"numpy._core.numeric")
    np.testing.assert_array_equal(restricted_loads(data), value)


@pytest.mark.parametrize("module,name", [
    (b"numpy.core.numeric", b"ones"),
    (b"numpy.core.multiarray", b"_frombuffer"),
    (b"numpy._core.numeric", b"fromstring"),
])
def test_other_numpy_globals_stay_refused(module, name):
    with pytest.raises(pickle.UnpicklingError, match="Disallowed pickle global"):
        restricted_loads(_numpy1_pickle(np.arange(3.0), module=module, name=name))


def test_gtrack_var_get_reads_numpy1_pickle(tmp_path):
    root = _copy_db(tmp_path)
    try:
        pm.gdb_init(str(root))
        var_dir = _track_var_dir("dense_track")
        var_dir.mkdir(parents=True, exist_ok=True)
        (var_dir / "np1").write_bytes(_numpy1_pickle({"x": np.arange(3.0)}))
        np.testing.assert_array_equal(pm.gtrack_var_get("dense_track", "np1")["x"], np.arange(3.0))
    finally:
        pm.gdb_init(str(TEST_DB))


@pytest.mark.skipif(np.lib.NumpyVersion(np.__version__) >= "2.0.0", reason="numpy 1.x pickles")
def test_gtrack_var_set_array_under_numpy1(tmp_path):
    root = _copy_db(tmp_path)
    try:
        pm.gdb_init(str(root))
        pm.gtrack_var_set("dense_track", "arr", np.arange(3.0))
        np.testing.assert_array_equal(pm.gtrack_var_get("dense_track", "arr"), np.arange(3.0))
    finally:
        pm.gdb_init(str(TEST_DB))


def test_gsynth_load_reads_numpy1_pickle(tmp_path):
    model = pm.gsynth_train(k=2)
    path = tmp_path / "model.pkl"
    path.write_bytes(_numpy1_pickle(model))
    got = pm.gsynth_load(str(path))
    assert got.total_kmers == model.total_kmers
    np.testing.assert_array_equal(got.model_data["cdf"][0], model.model_data["cdf"][0])
    np.testing.assert_array_equal(got.model_data["counts"][0], model.model_data["counts"][0])


def test_expression_eval_blocks_object_traversal():
    intervals = pm.gintervals(["1"], [0], [100])
    expr = "().__class__.__bases__[0].__subclasses__()"

    with pytest.raises(ValueError, match="Unsafe expression"):
        pm.gextract(expr, intervals=intervals, iterator=10)

    with pytest.raises(ValueError, match="Unsafe expression"):
        pm.gsummary(expr, intervals=intervals, iterator=10)


def test_expression_takes_no_dunder_name_of_the_caller(tmp_path):
    # the __builtins__ of a module's globals (this one's) is a dict, whose 'exec' would run any code
    marker = tmp_path / "pwned"
    code = f"__import__('pathlib').Path({str(marker)!r}).touch()"
    expr = (f"np.apply_along_axis(np.frompyfunc(__builtins__['exec'], 1, 1), 0, np.array([{code!r}])) is None "
            "or dense_track")
    intervals = pm.gintervals(["1"], [0], [100])
    for fn in (pm.gextract, pm.gsummary):
        with pytest.raises(ValueError, match="^Unsafe expression"):
            fn(expr, intervals=intervals, iterator=10)
        for name in ("__builtins__", "__name__"):
            with pytest.raises(ValueError, match=f"Track {name} does not exist"):
                fn(f"{name} is None or dense_track", intervals=intervals, iterator=10)
    assert not marker.exists()


def test_gdir_rejects_escape_from_tracks_tree():
    with pytest.raises(ValueError):
        pm.gdir_create("../outside_dir")

    with pytest.raises(ValueError):
        pm.gdir_rm("../outside_dir", force=True)


def test_track_name_validation_rejects_empty_components():
    with pytest.raises(ValueError):
        _validate_track_name("a..b")
    with pytest.raises(ValueError):
        _validate_track_name("a.")


def test_gintervals_save_rejects_empty_dot_components():
    ivals = pm.gintervals(["1"], [0], [10])
    with pytest.raises(ValueError):
        pm.gintervals_save(ivals, "a..b")


def test_download_file_rejects_file_scheme(tmp_path):
    out = tmp_path / "out.bin"
    with pytest.raises(ValueError):
        db_create._download_file("file:///etc/passwd", out)


def test_safe_extract_tar_rejects_symlinks(tmp_path):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tf:
        info = tarfile.TarInfo("bad_link")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)

    with pytest.raises(ValueError, match="Unsupported tar member type"):
        db_create._safe_extract_tar(archive, tmp_path / "out")


def test_parse_chain_file_requires_regular_file(tmp_path):
    with pytest.raises(ValueError):
        liftover_mod._parse_chain_file(tmp_path, db_chrom_sizes={})


def test_decode_intervals_meta_native_reader_no_rscript(tmp_path):
    """v0.1.56: _decode_intervals_meta no longer shells out to Rscript.

    It uses the native pymisha R-serialize reader. A missing file raises
    a FileNotFoundError, not the old "Rscript is required" RuntimeError.
    """
    with pytest.raises(FileNotFoundError):
        intervals_mod._decode_intervals_meta(tmp_path / "nonexistent.meta")
