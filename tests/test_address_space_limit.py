"""Multitasking calls where the address space of the process is limited (ulimit -v)."""

import os
import subprocess
import sys

import pytest
from _dbpath import TESTDB_ROOT

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="limits the address space, as Linux does")

# In a process of its own: calls.py CALL... under a limit that leaves argv[1] MB. For each call, prints
# whether it ran in several processes and gave the result of the same call without the limit, and
# its warnings or its error
_SCRIPT = """
import resource, sys, warnings
import numpy as np, pandas as pd, pymisha as pm

CALLS = {
    "gextract": lambda: pm.gextract("dense_track", pm.gintervals_all(), iterator=10),
    "gextract of every bp": lambda: pm.gextract("dense_track", pm.gintervals_all(), iterator=1),
    "glookup": lambda: pm.glookup(np.arange(3.0), "dense_track", [0, 0.1, 0.2, 1], intervals=pm.gintervals_all(),
                                  iterator=10),
    "gscreen": lambda: pm.gscreen("dense_track > 0.1", pm.gintervals_all()),
}
pm.gdb_init(sys.argv[2])
pm.CONFIG.update(multitasking=True, max_processes=2, min_scope4process=0, progress=False)

def forks():
    return resource.getrusage(resource.RUSAGE_CHILDREN).ru_minflt

expected = {name: CALLS[name]() for name in sys.argv[3:]}
assert forks()
used = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
limit = used + int(sys.argv[1]) * 2**20
for name in sys.argv[3:]:
    before = forks()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resource.setrlimit(resource.RLIMIT_AS, (limit, resource.RLIM_INFINITY))
        try:
            got, end = CALLS[name](), "same"
        except (pm.error, MemoryError) as exc:
            got, end = None, f"{type(exc).__name__}: {exc}".replace("\\n", " ")
        resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    if got is not None:
        pd.testing.assert_frame_equal(got, expected[name])
    print(name, "|", "processes" if forks() > before else "one process", "|", end, "|",
          *(str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)))
"""


def _run(tmp_path, megabytes, *calls):
    script = tmp_path / "calls.py"
    script.write_text(_SCRIPT)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="1",
               PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    res = subprocess.run([sys.executable, str(script), str(megabytes), str(TESTDB_ROOT), *calls],
                         capture_output=True, text=True, env=env, cwd=tmp_path)
    assert res.returncode == 0, (res.returncode, res.stdout, res.stderr[-3000:])
    return [[part.strip() for part in line.split("|")] for line in res.stdout.splitlines()]


def test_the_result_area_takes_a_share_of_the_address_space(tmp_path):
    # the area is mapped for CONFIG['max_data_size'] rows: where that failed the calls ran in one
    # process without a word, and where it just fitted they ended with a bare "Out of memory"
    gextract, glookup, gscreen, again = _run(tmp_path, 400, "gextract", "glookup", "gscreen", "gscreen")
    # a call that knows how many rows it makes, and that they fit, has nothing to say
    assert gextract == ["gextract", "processes", "same", ""]
    assert glookup == ["glookup", "processes", "same", ""]
    assert gscreen[:3] == ["gscreen", "processes", "same"]
    assert "address space of this process is limited to" in gscreen[3] and "(ulimit -v)" in gscreen[3]
    assert "CONFIG['max_data_size'] allows more" in gscreen[3]
    assert again == ["gscreen", "processes", "same", ""]    # once a session


def test_a_result_too_large_for_several_processes_is_computed_in_one(tmp_path):
    call, = _run(tmp_path, 120, "gextract of every bp")     # 36 bytes for each of 1,000,000 rows
    assert call[1:3] == ["one process", "same"]
    assert "the call runs in one process" in call[3] and "(ulimit -v)" in call[3]


def test_a_result_the_address_space_does_not_hold_is_an_error(tmp_path):
    # the arrays of the result were used without a look at whether they could be made: a crash
    call, = _run(tmp_path, 20, "gextract of every bp")
    assert call[1] == "one process"
    assert call[2].startswith(("MemoryError", "error: Out of memory: the address space of the process is limited to"))
