"""Smoke test of an installed pymisha: import it, open the example database, run one gextract.

cibuildwheel runs it on every wheel it builds (CIBW_TEST_COMMAND in
.github/workflows/publish.yml), in a new virtual environment that has only the wheel and its
dependencies, so that a wheel whose C++ extension does not load is not published. On the arm64
macOS runner the x86_64 wheels are tested under Rosetta 2.

Run it with the interpreter of the environment to check: ``python tools/wheel_smoke_test.py``.
It exits non-zero when pymisha comes from a source checkout rather than an installed package.
"""

import os
import platform
import sys
from pathlib import Path

import _pymisha
import numpy as np
import pandas as pd

import pymisha as pm

package_dir = Path(pm.__file__).resolve().parent
if (package_dir.parent / "setup.py").exists():
    sys.exit(f"pymisha was imported from a source checkout ({package_dir}), not from an installed package")
if Path(_pymisha.__file__).resolve().parent != package_dir.parent:
    sys.exit(f"_pymisha ({_pymisha.__file__}) is not installed next to pymisha ({package_dir})")

# the example database the package carries, not one named by PYMISHA_EXAMPLES_DB
os.environ.pop("PYMISHA_EXAMPLES_DB", None)
examples = Path(pm.gdb_examples_path()).resolve()
if package_dir not in examples.parents:
    sys.exit(f"the example database ({examples}) is not inside the installed package ({package_dir})")

pm.gdb_init_examples()  # opens a copy in a temporary directory
out = pm.gextract("dense_track", pm.gintervals("chr1", 0, 1000))

expected = [
    0.17777778, 0.16, 0.18, 0.16, 0.16, 0.2, 0.16, 0.16, 0.16, 0.06,
    0.06, 0.02, 0.04, 0.0, 0.0, 0.0, 0.0, 0.02, 0.04, 0.04,
]
if (
    list(out["chrom"]) != ["chr1"] * 20
    or list(out["start"]) != list(range(0, 1000, 50))
    or not np.allclose(out["dense_track"].to_numpy(), expected, rtol=1e-6, atol=0)
):
    sys.exit(f"gextract on the example database returned unexpected values:\n{out}")

print(
    f"pymisha {pm.__version__} on Python {platform.python_version()} ({platform.machine()}), "
    f"numpy {np.__version__}, pandas {pd.__version__}: import, example database and gextract OK"
)
