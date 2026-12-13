"""Track expressions: an attribute named after one of numpy's file, code or test entry points is
refused wherever it appears in the expression, however the object is reached."""
import os
import sys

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
    # numpy's PytestTester objects run pytest.main
    "np.test",
    "np.test(tests=['x.py'])",
    "np.lib.test",
    "np.linalg.test",
    "np.fft.test",
    "np.ma.test",
    "np.random.test",
    "np.polynomial.test",
    "np.test.__call__",
    # bound methods of numpy instances that write files
    "np.True_.tofile('x')",
    "np.False_.dump('x')",
    "np.ma.nomask.dump('x')",
    "np.ma.masked.dump('x')",
    "np.ma.masked.tofile('x')",
    "np.polynomial.polynomial.polyx.tofile('x')",
    "np.polynomial.polynomial.polyx.dump('x')",
    "np.ma.masked.T.tofile('x')",
    # methods on the result of a call or subscript
    "(x + 1).tofile('x')",
    "np.asarray(x).dump('x')",
    "x[0].tofile('x')",
    # imports a module by name
    "np.lib.add_newdoc('this', 'x', 'd')",
    # every other name of the list, at any position of the chain
    "np.bench",
    "np.lib.mixins.um.numpy.info",
    "np.ma.masked.dump",
    "np.lib.source",
    "np.lookfor",
    "np.DataSource",
    "np.distutils",
    # an attribute of an object that is not a module or a ufunc
    "np.True_.dumps()",
]

ACCEPTED = [
    "np.log2(x + 1)",
    "np.ma.masked_invalid(x)",
    "np.polynomial.polynomial.polyval(x, [1, 2])",
    "np.float64(x)",
]


@pytest.mark.parametrize("expr", REFUSED)
def test_validator_refuses(expr):
    with pytest.raises(UnsafeExpressionError):
        compile_safe_expression(expr, {"x"})


@pytest.mark.parametrize("expr", ACCEPTED)
def test_validator_accepts(expr):
    compile_safe_expression(expr, {"x"})


IV = pd.DataFrame({"chrom": ["chr1"], "start": [0], "end": [1000]})


@pytest.fixture(scope="module", autouse=True)
def _db():
    pm.gsetroot(str(TESTDB_ROOT))


@pytest.mark.parametrize("method", ["np.True_.tofile", "np.ma.nomask.dump", "np.ma.masked.dump",
                                    "np.polynomial.polynomial.polyx.tofile"])
@pytest.mark.parametrize("path", ["cpp", "vars", "summary", *DEVICES])
def test_no_file_written(tmp_path, method, path):
    out = tmp_path / "w"
    e = f"0 * (({method}('{out}')) is None) + dense_track"
    with pytest.raises(ValueError, match="Unsafe expression"):
        if path == "cpp":
            pm.gextract(e, IV, iterator=100, progress=False)
        elif path == "vars":
            pm.gextract(e + " + k", IV, iterator=100, vars={"k": 0}, progress=False)
        elif path == "summary":
            pm.gsummary(e, IV, iterator=100)
        else:
            pm.gextract(e, IV, iterator=100, device=path)
    assert not out.exists()


@pytest.mark.parametrize("path", ["cpp", "vars", *DEVICES])
def test_np_test_refused(tmp_path, path):
    mark = tmp_path / "mark"
    script = tmp_path / "test_mark.py"
    script.write_text(f"open({str(mark)!r}, 'w').close()\n")
    e = (f"0 * ((np.test(tests=[{str(script)!r}], verbose=0, extra_argv=['-q', '-p', 'no:cacheprovider'])) "
         "is None) + dense_track")
    with pytest.raises(ValueError, match="Unsafe expression"):
        if path == "cpp":
            pm.gextract(e, IV, iterator=100, progress=False)
        elif path == "vars":
            pm.gextract(e + " + k", IV, iterator=100, vars={"k": 0}, progress=False)
        else:
            pm.gextract(e, IV, iterator=100, device=path)
    assert not mark.exists()
