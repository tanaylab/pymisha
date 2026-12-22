"""Track expressions: numpy attribute chains that reach modules outside numpy or numpy's file,
library and introspection entry points are refused on every path."""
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
    "np.ctypeslib",
    "np.ctypeslib.ctypes.sizeof(np.ctypeslib.ctypes.c_double)",
    "np.ctypeslib.ctypes.pythonapi.PyRun_SimpleString",
    "np.ctypeslib.load_library",
    "np.testing.runstring",
    "np.testing.tempdir",
    "np.f2py.run_main",
    "np.f2py.crackfortran.Path",
    "np.load",
    "numpy.load",
    "np.save",
    "np.savez",
    "np.savez_compressed",
    "np.savetxt",
    "np.loadtxt",
    "np.genfromtxt",
    "np.fromfile",
    "np.fromregex",
    "np.memmap",
    "np.memmap.tofile",
    "np.ndarray.tofile",
    "np.ndarray.dump",
    "np.float64.tofile",
    "np.float64.dump",
    "np.rec.fromfile",
    "np.lib.npyio",
    "np.lib.npyio.DataSource",
    "np.lib.format.open_memmap",
    "np.lib.format.read_array",
    "np.info",
    "np.show_config",
    "np.show_runtime",
    # the same objects through numpy's re-export of itself in numpy._core.umath
    "np.lib.mixins.um.numpy.load",
    "np.lib.mixins.um.numpy.ctypeslib.ctypes",
    # numpy 1.x has no such path: there is nothing to refuse
    *(["np.lib.mixins.um.numpy.lib.format.open_memmap"] if int(np.__version__.split(".")[0]) >= 2 else []),
]

ACCEPTED = [
    "np.einsum('i,i->i', x, x)",
    "np.log2(x + 1)",
    "np.add.outer(x, x)",
    "np.add.reduce(x)",
    "np.where(np.isnan(x), 0, x)",
    "np.clip(x, 0.1, 0.3)",
    "np.maximum(x, numpy.minimum(x, 1))",
    "np.linalg.norm(x)",
    "np.ma.masked_invalid(x)",
    "np.polynomial.polynomial.polyval(x, [1, 2])",
    "np.lib.stride_tricks.sliding_window_view(x, 2)",
    "np.random.default_rng(60427)",
    "np.float64(x)",
    "np.nan + np.pi + np.inf",
    "np.nosuch(x)",          # an unknown attribute is left to fail when evaluated, as before
]


@pytest.mark.parametrize("expr", REFUSED)
def test_validator_refuses(expr):
    with pytest.raises(UnsafeExpressionError):
        compile_safe_expression(expr, {"x"})


@pytest.mark.parametrize("expr", ACCEPTED)
def test_validator_accepts(expr):
    compile_safe_expression(expr, {"x"})


E = "np.ctypeslib.ctypes.sizeof(np.ctypeslib.ctypes.c_double) + 0 * dense_track"
IV = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [1000]})


@pytest.fixture(scope="module", autouse=True)
def _db():
    pm.gsetroot(str(TESTDB_ROOT))


@pytest.mark.parametrize("call", [
    lambda: pm.gextract(E, IV, iterator=100, progress=False),
    lambda: pm.gextract(E + " + k", IV, iterator=100, vars={"k": 0}, progress=False),
    lambda: pm.gsummary(E + " + k", IV, iterator=100, vars={"k": 0}),
    lambda: pm.gscreen(E + " + k > -1", IV, iterator=100, vars={"k": 0}),
    lambda: pm.gquantiles(E, [0.5], IV, iterator=100),
    lambda: pm.gextract("np.load('x') + 0 * dense_track", IV, iterator=100, progress=False),
], ids=["extract", "extract_vars", "summary_vars", "screen_vars", "quantiles", "load"])
def test_cpu_paths_refuse(call):
    with pytest.raises(ValueError, match="Unsafe expression"):
        call()


@pytest.mark.parametrize("device", DEVICES)
def test_device_refuses(device):
    with pytest.raises(ValueError, match="Unsafe expression"):
        pm.gextract(E, IV, iterator=100, device=device)


@pytest.mark.parametrize("device", [None, *DEVICES])
def test_numpy_math_still_works(device):
    r = pm.gextract("np.log2(np.abs(dense_track) + 1) + np.maximum(0 * dense_track, -1)", IV, iterator=100,
                    device=device, progress=False)
    v = pm.gextract("dense_track", IV, iterator=100, progress=False)["dense_track"].to_numpy()
    np.testing.assert_allclose(r.iloc[:, 3].to_numpy(), np.log2(np.abs(v) + 1))
