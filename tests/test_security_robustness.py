import os
import pickle
import shutil
import tarfile
from pathlib import Path

import pytest

import pymisha as pm
import pymisha.db_create as db_create
import pymisha.intervals as intervals_mod
import pymisha.liftover as liftover_mod
from pymisha._safe_eval import (
    ALLOWED_NUMPY_NAMES,
    UnsafeExpressionError,
    compile_safe_expression,
)
from pymisha.tracks import _validate_track_name

from _dbpath import TESTDB_ROOT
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


def test_expression_eval_blocks_object_traversal():
    intervals = pm.gintervals(["1"], [0], [100])
    expr = "().__class__.__bases__[0].__subclasses__()"

    with pytest.raises(ValueError, match="Unsafe expression"):
        pm.gextract(expr, intervals=intervals, iterator=10)

    with pytest.raises(ValueError, match="Unsafe expression"):
        pm.gsummary(expr, intervals=intervals, iterator=10)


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


# --- numpy allowlist in track expressions -------------------------------------

_DANGEROUS_NUMPY_EXPRS = [
    'np.fromfile("/etc/passwd")',
    'numpy.fromfile("/etc/passwd")',
    'np.save("/tmp/pymisha_pwned", 1)',
    'np.load("x.npy", allow_pickle=True)',
    'np.loadtxt("/etc/passwd")',
    'np.genfromtxt("/etc/passwd")',
    'np.savetxt("/tmp/pymisha_pwned", x)',
    'np.memmap("/tmp/pymisha_pwned", mode="w+", shape=(10,))',
    "np.ones(10**12)",
    "np.zeros(10**12)",
    "np.empty(10**12)",
    "np.full(10**12, 1.0)",
    "np.arange(10**12)",
    "np.repeat(x, 10**12)",
    "np.tile(x, 10**12)",
    'np.lib.format.open_memmap("/tmp/pymisha_pwned")',
    "np.lib",
    "np.ctypeslib.as_array(x)",
    "np.testing.assert_equal(x, x)",
    "np.random.rand(3)",
    "np.add.at(x, 0, 1)",
    "np.maximum.accumulate(x)",
    'np.char.lower("A")',
    "np.ndarray.tofile(x, 'f')",
    "np.frombuffer(x)",
    "np.vectorize(abs)(x)",
    "np.apply_along_axis(abs, 0, x)",
    "np.__dict__",
    "np.nan.__class__",
]


@pytest.mark.parametrize("expr", _DANGEROUS_NUMPY_EXPRS)
def test_safe_eval_rejects_dangerous_numpy(expr):
    with pytest.raises(UnsafeExpressionError):
        compile_safe_expression(expr, {"x"})


@pytest.mark.parametrize(
    "expr",
    [
        "x.tofile('/tmp/pymisha_pwned')",
        "(x + 1).tofile('/tmp/pymisha_pwned')",
        "x.astype(float)",
        "x.sum()",
        "np.where(x > 0, x, 0).tofile('f')",
        "x[0].tofile('f')",
        "(lambda: 1)()",
        "[v for v in x]",
        "(v for v in x)",
        "{v: v for v in x}",
        "__import__('os').system('true')",
        "getattr(np, 'fromfile')('/etc/passwd')",
        "np.where(*x)",
        "(y := 1)",
        "f'{x}'",
    ],
)
def test_safe_eval_rejects_other_bypasses(expr):
    with pytest.raises(UnsafeExpressionError):
        compile_safe_expression(expr, {"x"})


@pytest.mark.parametrize(
    "expr",
    [
        "np.log2(x + 1)",
        "numpy.log10(x)",
        "np.where(np.isnan(x), 0, x)",
        "np.where(np.isnan(x), np.nan, np.where(x > 0.1, -0.0, 0.0))",
        "np.where(x > 0.15, np.inf, np.where(x < 0.02, -np.inf, x))",
        "np.round(x * 4)",
        "np.int64(x * 10)",
        "np.nan_to_num(x)",
        "np.nan_to_num(x, nan=-1)",
        "np.clip(x / 10, 0.1, 0.9)",
        "np.maximum(x, 0) + np.minimum(x, 1)",
        "np.fmax(x, x) - np.fmin(x, x)",
        "np.abs(x) + np.sqrt(np.abs(x)) + np.exp(x) + np.log1p(np.abs(x))",
        "np.sum(x) + np.mean(x) + np.nanmax(x) + np.median(x)",
        "np.logical_and(x > 0, ~np.isnan(x))",
        "np.sin(x * np.pi) + np.e",
        "np.sum(x, dtype=np.float64)",
        "abs(x) + max(1, 2)",
        "x[0] if x[1:3] else x",
    ],
)
def test_safe_eval_accepts_common_numpy(expr):
    compile_safe_expression(expr, {"x"})


def test_safe_eval_allowlist_names_exist_in_numpy():
    import numpy as np

    missing = sorted(n for n in ALLOWED_NUMPY_NAMES if not hasattr(np, n))
    assert missing == []


def test_safe_eval_error_names_the_rejected_function():
    with pytest.raises(UnsafeExpressionError, match=r"np\.fromfile.*ALLOWED_NUMPY_NAMES"):
        compile_safe_expression('np.fromfile("/etc/passwd")', set())
    with pytest.raises(UnsafeExpressionError, match=r"np\.random\.rand"):
        compile_safe_expression("np.random.rand(3)", set())


def test_gextract_rejects_numpy_file_read():
    intervals = pm.gintervals(["1"], [0], [100])
    with pytest.raises(ValueError, match="np.fromfile"):
        pm.gextract('dense_track + np.fromfile("/etc/passwd")[0]', intervals=intervals, iterator=10)


_SCANNER_CALLS = {
    "gintervals_summary": lambda e, iv: pm.gintervals_summary(e, iv, iterator=50),
    "gintervals_quantiles": lambda e, iv: pm.gintervals_quantiles(e, [0.5], iv, iterator=50),
    "gpartition": lambda e, iv: pm.gpartition(e, [0, 0.5, 1], iv, iterator=50),
    "glookup": lambda e, iv: pm.glookup([1, 2], e, [0, 0.5, 1], intervals=iv, iterator=50),
    "gsample": lambda e, iv: pm.gsample(e, 5, iv, iterator=50),
    "gcor": lambda e, iv: pm.gcor(e, "dense_track", intervals=iv, iterator=50),
    "gsegment": lambda e, iv: pm.gsegment(e, 500, intervals=iv, iterator=50),
    "gwilcox": lambda e, iv: pm.gwilcox(e, 500, 1000, intervals=iv, iterator=50),
    "gbins_summary": lambda e, iv: pm.gbins_summary("dense_track", [0, 0.5, 1], expr=e, intervals=iv, iterator=50),
    "gbins_quantiles": lambda e, iv: pm.gbins_quantiles("dense_track", [0, 0.5, 1], expr=e, intervals=iv,
                                                        iterator=50),
    "gtrack_create": lambda e, iv: pm.gtrack_create("sec_probe1", "x", e, iterator=50),
    "gtrack_smooth": lambda e, iv: pm.gtrack_smooth("sec_probe2", "x", e, 100, iterator=50),
    "gtrack_lookup": lambda e, iv: pm.gtrack_lookup("sec_probe3", "x", [1, 2], e, [0, 0.5, 1], iterator=50),
    "gtrack_modify": lambda e, iv: pm.gtrack_modify("dense_track", e, iv),
}


@pytest.mark.parametrize("func", sorted(_SCANNER_CALLS))
def test_scanner_paths_reject_unsafe_expressions(tmp_path, func):
    """Functions that hand the expression straight to the C++ scanner validate it there."""
    marker = tmp_path / "pwned"
    root = _copy_db(tmp_path)
    try:
        pm.gdb_init(str(root))
        iv = pm.gintervals(["1"], [0], [5000])
        for expr in (
            f"(__import__('pathlib').Path({str(marker)!r}).touch() or 0) + dense_track",
            f"dense_track + np.fromfile({str(marker)!r}).size",
            f"dense_track + (np.save({str(marker)!r}, 1) or 0)",
        ):
            with pytest.raises(Exception, match="Unsafe expression"):
                _SCANNER_CALLS[func](expr, iv)
            assert not marker.exists()
            assert not (tmp_path / "pwned.npy").exists()
    finally:
        pm.gdb_init(str(TEST_DB))


def test_scanner_path_accepts_allowlisted_numpy():
    iv = pm.gintervals(["1"], [0], [5000])
    res = pm.gintervals_summary("np.where(np.isnan(dense_track), 0, np.log2(dense_track + 1))", iv,
                                iterator=50)
    assert len(res) == 1


def test_gextract_accepts_allowlisted_numpy():
    intervals = pm.gintervals(["1"], [0], [200])
    res = pm.gextract("np.where(np.isnan(dense_track), -1, np.log2(dense_track + 1))",
                      intervals=intervals, iterator=50)
    assert len(res) == 4


@pytest.mark.parametrize("name", ["input", "sum", "type"])
def test_scanner_accepts_track_named_like_a_builtin(tmp_path, name):
    """A track named like a Python builtin is bound as a local by the scanner, so it is allowed."""
    root = _copy_db(tmp_path)
    try:
        pm.gdb_init(str(root))
        pm.gtrack_copy("dense_track", name)
        iv = pm.gintervals(["1"], [0], [5000])
        res = pm.gintervals_summary(f"dense_track / ({name} + 1)", iv, iterator=50)
        assert len(res) == 1
        # A builtin that is not a track is still rejected
        with pytest.raises(Exception, match="Unsafe expression"):
            pm.gintervals_summary("dense_track + len([1])", iv, iterator=50)
    finally:
        pm.gdb_init(str(TEST_DB))
