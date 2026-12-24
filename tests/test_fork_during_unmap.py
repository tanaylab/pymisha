"""a fork while the dropping thread unmaps idle files.

The thread takes the idle files out of the cache under its lock and unmaps them after releasing
it; the fork handlers wait for the unmapping (the second lock, ``unmapping``), so that a child
does not keep the files the thread was about to drop. No other test covers that wait: with the
fork handlers taking the cache lock alone, test_track_file_caches.py passes while a child forked
as the files are taken out keeps most of them (2 to 11 of 12 here).
"""

import os
import subprocess
import sys

import pytest

import pymisha as pm

_SCRIPT = """
import os, signal, sys, time
import numpy as np
import _pymisha, pymisha as pm

signal.alarm(500)
work = sys.argv[1]
fa = os.path.join(work, "g.fa")
with open(fa, "w") as f:
    for i in range(8):
        f.write(f">c{i}\\n" + "A" * 4_000_000 + "\\n")
pm.gdb_create(os.path.join(work, "db"), fa, db_format="per-chromosome")
pm.gdb_init(os.path.join(work, "db"))
pm.CONFIG.update(multitasking=False, progress=False)
pm.gtrack_create_dense("big", "", pm.gintervals_all(), np.arange(8, dtype=float), 1)
time.sleep(2.2)                     # files just written are mapped anew at every call
tdir = os.path.realpath(os.path.join(work, "db", "tracks", "big.track"))

def mapped():
    with open("/proc/self/maps") as m:
        return sum(tdir in line for line in m)

res = []
idle = 1                            # the least seconds a file is kept unread
while len(res) < 3 and idle <= 16:
    _pymisha.pm_test_set_mmap_idle(idle)
    pm.gsummary("big", pm.gintervals_all(), iterator=1)    # maps and touches the 8 files
    kept = _pymisha.pm_test_kept_mmaps()
    if not kept:                    # a slow build took longer than that to read them: dropped already
        idle *= 4
        continue
    while _pymisha.pm_test_kept_mmaps():                   # the thread takes them out of the cache
        pass
    pid = os.fork()                                        # while it unmaps them
    if pid == 0:
        os._exit(mapped())
    res.append((kept, os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])))
print(res)
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/maps")
def test_a_child_forked_while_the_thread_unmaps_keeps_none_of_the_files(tmp_path):
    pkg_root = os.path.dirname(os.path.dirname(pm.__file__))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [pkg_root, os.environ.get("PYTHONPATH")]))}
    out = subprocess.run([sys.executable, "-W", "ignore", "-c", _SCRIPT, str(tmp_path)], capture_output=True,
                         text=True, timeout=500, env=env)
    assert out.returncode == 0, out.stderr[-2000:]
    res = eval(out.stdout.strip().splitlines()[-1])     # noqa: S307 - our own script's list of pairs
    # a slow build drops some of the 8 files during the read: any kept, none in the child
    assert all(kept >= 1 and held == 0 for kept, held in res), \
        f"(files kept before the drop, files the child holds): {res}"
    if len(res) < 3:
        pytest.skip(f"no file was kept until the end of the read with 16 idle seconds: {res}")
