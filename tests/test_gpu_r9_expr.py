"""Track expressions: an attribute is taken only from a numpy module (np.<module>...<name>), or
is a method or number of a numpy ufunc; numpy's mutable data, what its modules import from
elsewhere, its private modules, the functions that change a process-wide setting and those that
call a function they are given are refused."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

import pymisha as pm
from pymisha._safe_eval import UnsafeExpressionError, compile_safe_expression

sys.path.insert(0, os.path.dirname(__file__))
from _dbpath import TESTDB_ROOT  # noqa: E402


def _devices():
    try:
        import torch
    except ImportError:
        return []
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


DEVICES = _devices()

REFUSED = [
    # str.format follows attributes and keys of its arguments
    "np.str_.format('{0.ma.core.inspect.os.environ[HOME]}', np)",
    "np.str_.format_map",
    "np.bytes_.decode",
    # attributes of classes, functions, instances and constants
    "np.random.default_rng.func_code",
    "np.ndarray.tofile",
    "np.ndarray.view",
    "np.float64.fromhex('0x1p0')",
    "np.float32.max",
    "np.pi.real",
    "np.True_.dumps()",
    "np.ma.masked.T",
    "np.dtype.type",
    "np.random.Generator.random",
    "np.sum.accumulate",
    "np.r_.axis",
    # attributes past a ufunc attribute
    "np.add.reduce.at",
    "np.add.nin.real",
    "np.add.types",
    "np.add.signature",
    # numpy's mutable data
    "np.sctypeDict.update",
    "np.sctypeDict",
    "np.typecodes",
    "np.polynomial.polynomial.polyx",
    "np.copyto(np.polynomial.polynomial.polyx, 7)",
    "np.add(1, 1, out=np.polynomial.chebyshev.chebdomain)",
    # process-wide settings
    "np.seterr(all='raise')",
    "np.seterrcall(np.sum)",
    "np.setbufsize(16)",
    "np.set_printoptions(precision=2)",
    "np.polynomial.set_default_printstyle('ascii')",
    "np.lib.add_docstring(np.sum, 'x')",
    # arrays over memory at a given address
    "np.lib.stride_tricks.as_strided(x, shape=(1000000,), strides=(8,))",
    # functions that call a function they are given, and numpy 1.x's error callback (extobj)
    "np.apply_along_axis(np.sum, 0, x)",
    "np.apply_over_axes(np.sum, x, [0])",
    "np.piecewise(x, [x > 0], [np.sum])",
    "np.vectorize(np.sum)",
    "np.frompyfunc(np.sum, 1, 1)",
    "np.fromfunction(np.sum, (2,))",
    "np.fromiter([1, 2], float)",
    "np.mask_indices(2, np.triu)",
    "np.polynomial.chebyshev.chebinterpolate(np.sin, 2)",
    "np.array2string(x, formatter={'all': str})",
    "np.ma.apply_along_axis(np.sum, 0, x)",
    "np.ma.apply_over_axes(np.sum, x, [0])",
    "np.divide(x, 0, extobj=[8192, 3, np.sum])",
    "np.add(x, 0, **{'extobj': [8192, 3, np.sum]})",
    # printing and the global random generator
    "np.disp(x)",
    "np.random.seed(1)",
    "np.random.set_state(np.random.get_state())",
    # modules
    "np.lib.mixins.um.add.reduce([1, 2])",     # numpy._core.umath, a private module
    "np.ma.mrecords",
    "np.ma.testutils",
    "np.linalg.lapack_lite",
    "np.compat",
    "np.fft.tests",
]

ACCEPTED = [
    "np.log2(x + 1)",
    "np.where(np.isnan(x), 0, x)",
    "np.add.reduce([1, 2]) + x",
    "np.maximum.accumulate(x)",
    "np.multiply.outer(x, [1, 2])",
    "np.add.reduceat(x, [0])",
    "np.add.at",
    "np.add.nin + x",
    "np.add.identity * x",
    "np.subtract.nout + np.subtract.nargs + np.subtract.ntypes",
    "np.lib.scimath.sqrt(x)",
    "np.lib.stride_tricks.sliding_window_view(x, 2)",
    "np.lib.stride_tricks.broadcast_to(x, (2, 3))",
    "np.ma.filled(np.ma.masked_invalid(x), 0)",
    "np.ma.masked",
    "np.linalg.norm([3, 4]) + x",
    "np.polynomial.polynomial.polyval(x, [1, 2])",
    "np.random.default_rng(60427)",
    "np.random.normal(0, 1) + x",
    "np.float64(x)",
    "np.float32",
    "np.pi * x + np.e + np.inf + np.nan + np.euler_gamma",
    "np.newaxis",
    "np.r_[x, 1]",
    "np.s_[1:2]",
    "np.True_",
    "np.finfo(np.float32)",
    "np.geterr()",
    "np.no_such_name(x)",       # fails when evaluated
    "numpy.sqrt(x)",
]


@pytest.mark.parametrize("expr", REFUSED)
def test_validator_refuses(expr):
    with pytest.raises(UnsafeExpressionError):
        compile_safe_expression(expr, {"x"})


@pytest.mark.parametrize("expr", ACCEPTED)
def test_validator_accepts(expr):
    compile_safe_expression(expr, {"x"})


def _public_names(mod):
    return [n for n in getattr(mod, "__all__", None) or dir(mod) if not n.startswith("_")]


def test_public_numpy_functions_and_constants_are_accepted():
    """Of the names numpy exports, only its mutable data and the names of the deny lists are refused."""
    from pymisha import _safe_eval as se

    refused = []
    for prefix, mod in [("np", np), ("np.linalg", np.linalg), ("np.fft", np.fft), ("np.random", np.random),
                        ("np.ma", np.ma), ("np.polynomial", np.polynomial), ("np.char", np.char)]:
        for name in _public_names(mod):
            try:
                compile_safe_expression(f"{prefix}.{name}", set())
            except UnsafeExpressionError:
                refused.append((name, getattr(mod, name, None)))
    assert refused
    for name, obj in refused:
        assert (name in se._DENIED_ATTR_NAMES or isinstance(obj, (dict, list, set, np.ndarray))
                or (hasattr(obj, "__name__") and se._is_denied_numpy_module(obj.__name__))), name


def test_attributes_only_of_modules_and_ufuncs():
    """Every chain np.<name>.<attr> the validator accepts takes <attr> from a module or a ufunc."""
    import types
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name in dir(np):
            if name.startswith("_"):
                continue
            try:
                obj = getattr(np, name)
            except AttributeError:
                continue
            for attr in dir(obj):
                if attr.startswith("_"):
                    continue
                try:
                    compile_safe_expression(f"np.{name}.{attr}", set())
                except UnsafeExpressionError:
                    continue
                assert isinstance(obj, (types.ModuleType, np.ufunc)), f"np.{name}.{attr}"


IV = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [1000]})


@pytest.fixture(scope="module", autouse=True)
def _db():
    pm.gsetroot(str(TESTDB_ROOT))


def _run(path, e):
    if path == "cpp":
        return pm.gextract(e, IV, iterator=100, progress=False)
    if path == "vars":
        return pm.gextract(e + " + k", IV, iterator=100, vars={"k": 0}, progress=False)
    if path == "summary":
        return pm.gsummary(e, IV, iterator=100)
    if path == "screen":
        return pm.gscreen(f"({e}) > -1e300", IV, iterator=100)
    return pm.gextract(e, IV, iterator=100, device=path)


PATHS = ["cpp", "vars", "summary", "screen", *DEVICES]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("inner", [
    "np.str_.format('{0.ma.core.inspect.os.environ[HOME]}', np) == ''",
    "np.str_.format_map('{a.__class__}', {'a': 1}) == ''",
    "np.random.default_rng.func_code is None",
    "np.sctypeDict.get('no such type') is None",
    "np.seterr(all='ignore') is None",
    "np.lib.stride_tricks.as_strided(np.zeros(1), shape=(4,), strides=(0,)) is None",
    "np.float64.fromhex('0x1p0') == 2",
    "np.pi.real == 0",
])
def test_refused_on_every_path(path, inner):
    with pytest.raises(ValueError, match="Unsafe expression"):
        _run(path, f"0 * ({inner}) + dense_track")


@pytest.mark.parametrize("path", PATHS)
def test_numpy_array_constant_not_changed(path):
    before = np.polynomial.polynomial.polyx.copy()
    with pytest.raises(ValueError, match="Unsafe expression"):
        _run(path, "0 * (np.copyto(np.polynomial.polynomial.polyx, 7) is None) + dense_track")
    assert np.array_equal(np.polynomial.polynomial.polyx, before)


@pytest.mark.parametrize("expr", ["np.add.reduce([1, 2]) + dense_track", "np.add.nin + dense_track",
                                  "np.multiply.outer(2, 3) * dense_track", "np.pi * dense_track",
                                  "np.where(np.isnan(dense_track), 0, np.maximum(dense_track, 0.1))"])
def test_accepted_forms_agree_between_paths(expr):
    ref = pm.gextract(expr, IV, iterator=100, progress=False)
    got = pm.gextract(expr + " + k", IV, iterator=100, vars={"k": 0}, progress=False)
    assert np.allclose(ref.iloc[:, 3].to_numpy(), got.iloc[:, 3].to_numpy(), equal_nan=True)
    for dev in DEVICES:
        d = pm.gextract(expr, IV, iterator=100, device=dev)
        assert np.allclose(ref.iloc[:, 3].to_numpy(), d.iloc[:, 3].to_numpy(), equal_nan=True)
