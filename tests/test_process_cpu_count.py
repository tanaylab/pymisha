"""The default numbers of processes and threads come from the CPUs the process may run on: its
affinity mask (taskset, a batch job's share of the node), at most the CPU bandwidth limit of its
cgroup (a container's --cpus), not all the CPUs of the node. The default of max_processes is all of
them when they are fewer than the node's, R misha's 70% on a whole node, 1 to 32 either way; R's two
processes per CPU for the C++ layer stay.

The reduced masks are set with os.sched_setaffinity in a subprocess, before pymisha is imported
where the default is checked. Each process a call forks writes its parent's pid into a pipe
(os.register_at_fork, which the C++ layer's forks run too), so the parent counts its own children.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import _pymisha
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import pymisha as pm
from pymisha import _shared

REPO = Path(__file__).resolve().parents[1]
CPUS = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
# the count with the whole mask of this process: the mask, or a cgroup limit below it
FULL = _shared._process_cpu_count()
# a mask smaller than this process's, of up to 3 CPUs
SMALL = min(3, len(CPUS) - 1)

needs_affinity = pytest.mark.skipif(not hasattr(os, "sched_setaffinity") or SMALL < 1,
                                    reason="needs an affinity mask of at least 2 CPUs to reduce")
linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="cgroups are Linux's")


def _default(n):
    """All of a share of the node's CPUs, 70% of a whole node."""
    node = os.cpu_count()
    return max(1, min(32, n if n < node else int(n * 0.7)))


def _run(script, **subs):
    """Runs script in a new Python, with the names of subs replaced by their values' repr, and
    returns the JSON it prints last."""
    code = textwrap.dedent(script)
    for name, value in subs.items():
        code = code.replace(name, repr(value))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO), os.environ.get("PYTHONPATH", "")]))
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=str(REPO),
                          timeout=600)
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_default_max_processes_rule():
    rule = _shared._default_max_processes
    # a share of a node of 128 CPUs: all of it
    assert [rule(n, 128) for n in (1, 2, 4, 8, 32, 33, 127)] == [1, 2, 4, 8, 32, 32, 32]
    # a whole node, or a node whose CPUs could not be counted: 70%
    assert [rule(n, n) for n in (1, 2, 4, 8, 46, 128)] == [1, 1, 2, 5, 32, 32]
    assert [rule(n, None) for n in (1, 2, 4, 8, 46, 128)] == [1, 1, 2, 5, 32, 32]


def test_python_and_cpp_count_the_same():
    assert _shared._process_cpu_count() == _pymisha.pm_process_cpu_count() >= 1
    if CPUS:
        assert _shared._process_cpu_count() <= len(CPUS)


@needs_affinity
@pytest.mark.parametrize("k", sorted({1, SMALL}))
def test_default_max_processes_follows_the_affinity_mask(k):
    out = _run("""
        import json, os
        cpus = sorted(os.sched_getaffinity(0))[:K]
        os.sched_setaffinity(0, cpus)
        import pymisha as pm
        from pymisha import _shared
        out = {"count": _shared._process_cpu_count(), "default": pm.CONFIG["max_processes"]}
        # a mask changed later: the count follows it, CONFIG keeps what it was given at import
        os.sched_setaffinity(0, cpus[:1])
        out["count_later"] = _shared._process_cpu_count()
        out["default_later"] = pm.CONFIG["max_processes"]
        print(json.dumps(out))
    """, K=k)
    assert out["count"] == min(k, FULL)
    assert out["default"] == _default(out["count"])
    assert out["count_later"] == 1
    assert out["default_later"] == out["default"]


SIZES = [100_000] * 12


@pytest.fixture(scope="module")
def db12(tmp_path_factory):
    """A database of 12 chromosomes of 100 kb: a call iterating over intervals gives each kid
    whole chromosomes, up to 12 kids"""
    root = tmp_path_factory.mktemp("cpus")
    rng = np.random.default_rng(60427)
    with open(root / "genome.fa", "w") as f:
        for i, size in enumerate(SIZES):
            f.write(f">chr{i + 1}\n" + "".join(rng.choice(list("ACGT"), size=size)) + "\n")
    groot = str(root / "db")
    pm.gdb_create(groot, str(root / "genome.fa"), verbose=False)
    return groot


_KIDS = """
    import json, os
    import pandas as pd
    full = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, full[:K])
    import pymisha as pm
    from pymisha import _shared

    r, w = os.pipe()
    os.set_blocking(r, False)
    os.register_at_fork(after_in_child=lambda: os.write(w, b"%d\\n" % os.getppid()))
    me = os.getpid()

    def kids():
        try:
            pids = os.read(r, 1 << 20).split()
        except BlockingIOError:
            return 0
        return sum(int(p) == me for p in pids)

    pm.gdb_init(DB)
    pm.CONFIG.update(progress=False, min_scope4process=0)
    pm.gvtrack_create("ca", None, func="kmer.count", kmer="CA")
    pm.gvtrack_create("g", None, func="kmer.frac", kmer="G")
    itr = pm.giterator_intervals(intervals=pm.gintervals_all(), iterator=1000)
    # eight expressions over 1200 intervals: "auto" extracts them in Python workers ("tracks")
    exprs = ["ca", "ca + 1", "ca * 2", "ca - 1", "g", "g + 1", "g * 2", "g - 1"]

    def run(label, **cfg):
        kids()
        with pm.gwith_config(**cfg):
            pm.gextract(["ca", "g"], itr, iterator=itr).to_pickle(f"{OUT}/{label}.pkl")
            n = kids()
            pm.gextract(exprs, itr, iterator=itr).to_pickle(f"{OUT}/{label}_tracks.pkl")
            n_tracks = kids()
            d = pm.gdist("ca", [-1, 5, 10, 20, 100], intervals=itr, iterator=itr)
            pd.to_pickle(d, f"{OUT}/{label}_dist.pkl")
        return {"kids": n, "kids_tracks": n_tracks}

    out = {"count": _shared._process_cpu_count(), "default": pm.CONFIG["max_processes"]}
    out["default_run"] = run("default")
    out["explicit_run"] = run("explicit", max_processes=64)
    # the whole mask again, as before the change, and one process
    os.sched_setaffinity(0, full)
    out["full_count"] = _shared._process_cpu_count()
    out["full_run"] = run("full", max_processes=8)
    out["off_run"] = run("off", multitasking=False)
    print(json.dumps(out))
"""


@needs_affinity
def test_processes_follow_the_affinity_mask_and_results_do_not_change(db12, tmp_path):
    out = _run(_KIDS, K=SMALL, DB=db12, OUT=str(tmp_path))
    count = out["count"]
    assert count == min(SMALL, FULL)
    assert out["default"] == _default(count)
    assert out["full_count"] == FULL

    # the default: as many processes, fewer than the CPUs of the mask (one process: none forked)
    default = out["default"] if out["default"] > 1 else 0
    assert out["default_run"] == {"kids": default, "kids_tracks": default}
    # max_processes set by hand stays what it is: the C++ layer forks at most 2 processes per CPU
    # of the mask (R's gmax.processes2core), the Python workers one (with one CPU there are none,
    # and the C++ layer runs the call)
    explicit_run = out["explicit_run"]
    assert 2 <= explicit_run["kids"] <= 2 * count
    assert explicit_run["kids_tracks"] == count if count > 1 else 2 <= explicit_run["kids_tracks"] <= 2
    # with the whole mask and 8 processes, the same calls fork more
    full_run = out["full_run"]
    assert full_run["kids"] == min(8, 2 * FULL)
    assert full_run["kids_tracks"] == min(8, FULL) if FULL > 1 else full_run["kids_tracks"] == 2
    assert out["off_run"] == {"kids": 0, "kids_tracks": 0}

    # the same rows and values from any number of processes
    for suffix in ("", "_tracks", "_dist"):
        off = pd.read_pickle(tmp_path / f"off{suffix}.pkl")
        for label in ("default", "explicit", "full"):
            got = pd.read_pickle(tmp_path / f"{label}{suffix}.pkl")
            if suffix == "_dist":
                np.testing.assert_array_equal(got, off)
            else:
                pdt.assert_frame_equal(got, off)


@needs_affinity
def test_bigwig_export_on_one_cpu_writes_the_same_bytes(tmp_path):
    whole = tmp_path / "whole.bw"
    pm.gtrack_export_bigwig("dense_track", str(whole))
    out = _run("""
        import json, os
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:1])
        import pymisha as pm
        from pymisha import _shared
        pm.gdb_init(DB)
        pm.CONFIG["progress"] = False
        pm.gtrack_export_bigwig("dense_track", OUT)
        print(json.dumps({"count": _shared._process_cpu_count()}))
    """, DB=_shared._GROOT, OUT=str(tmp_path / "one.bw"))
    assert out["count"] == 1
    assert (tmp_path / "one.bw").read_bytes() == whole.read_bytes()


def test_python_defaults_take_the_count(monkeypatch, tmp_path):
    from pymisha import db_create, gsynth
    from pymisha import extract as _extract

    monkeypatch.setattr(_shared, "_process_cpu_count", lambda: 3)
    assert _extract._effective_max_procs({"max_processes": 64}) == 3
    assert _extract._effective_max_procs({"max_processes": 2}) == 2
    assert gsynth._n_workers(True, None, 10) == 3
    assert gsynth._n_workers(True, 5, 10) == 5

    # gdb_convert_to_indexed: threads=None is the count, at most 8
    seen = []
    monkeypatch.setattr(db_create, "_gdb_convert_to_indexed_steps", lambda *a, **kw: seen.append(kw["threads"]))
    (tmp_path / "seq").mkdir()
    (tmp_path / "seq" / "chr1.seq").write_bytes(b"ACGT" * 10)
    (tmp_path / "chrom_sizes.txt").write_text("chr1\t40\n")
    pm.gdb_convert_to_indexed(groot=str(tmp_path))
    monkeypatch.setattr(_shared, "_process_cpu_count", lambda: 64)
    pm.gdb_convert_to_indexed(groot=str(tmp_path))
    pm.gdb_convert_to_indexed(groot=str(tmp_path), threads=2)
    assert seen == [3, 8, 2]


# ---- the cgroup CPU limit, from cgroup files of the tests' own ---------------------------------

V1_MOUNT = "39 29 0:35 {root} {mp} rw,nosuid,nodev shared:11 - cgroup cgroup rw,seclabel,cpu,cpuacct"
V2_MOUNT = "30 22 0:26 {root} {mp} rw,nosuid,nodev shared:4 master:1 - cgroup2 cgroup2 rw,nsdelegate"
OTHER_MOUNTS = [
    "22 1 8:3 / / rw,relatime shared:1 - xfs /dev/sda3 rw",
    "42 29 0:38 / /sys/fs/cgroup/cpuset rw,nosuid shared:14 - cgroup cgroup rw,seclabel,cpuset",
    "43 29 0:39 / /sys/fs/cgroup/memory rw,nosuid shared:15 - cgroup cgroup rw,seclabel,memory",
]


def _limit(tmp_path, cgroup, mounts, files):
    """pm_process_cpu_count with /proc/self/cgroup, /proc/self/mountinfo and the cgroup files
    given (paths under the system root, contents)"""
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "cgroup").write_text("".join(line + "\n" for line in cgroup))
    (proc / "mountinfo").write_text("".join(line + "\n" for line in [*OTHER_MOUNTS, *mounts]))
    sys_root = tmp_path / "root"
    for path, text in files.items():
        f = sys_root / path.lstrip("/")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text + "\n")
    return _pymisha.pm_process_cpu_count(str(proc), str(sys_root))


def _v1(quota, period=100000):
    return {"cpu.cfs_quota_us": str(quota), "cpu.cfs_period_us": str(period)}


def _files(base, **dirs):
    """{base + dir + '/' + name: text} for dirs of {name: text}, dir "_" being base itself"""
    out = {}
    for d, names in dirs.items():
        path = base if d == "_" else f"{base}/{d.replace('__', '/')}"
        out.update({f"{path}/{name}": text for name, text in names.items()})
    return out


V1_BASE = "/sys/fs/cgroup/cpu,cpuacct"
V1_CGROUP = ["12:freezer:/", "10:cpuset:/", "7:cpu,cpuacct:/job/task", "1:name=systemd:/user.slice"]
V1_MOUNTS = [V1_MOUNT.format(root="/", mp=V1_BASE)]
V2_BASE = "/sys/fs/cgroup"
V2_CGROUP = ["0::/job/task"]
V2_MOUNTS = [V2_MOUNT.format(root="/", mp=V2_BASE)]

CASES = {
    # cgroup v1: the cpu controller's hierarchy; 1.5 CPUs round up to 2
    "v1 own": (V1_CGROUP, V1_MOUNTS, _files(V1_BASE, _=_v1(-1), job=_v1(-1), job__task=_v1(150000)), 2),
    # a parent's quota throttles its children
    "v1 parent": (V1_CGROUP, V1_MOUNTS, _files(V1_BASE, _=_v1(-1), job=_v1(100000), job__task=_v1(-1)), 1),
    "v1 lowest": (V1_CGROUP, V1_MOUNTS, _files(V1_BASE, job=_v1(200000), job__task=_v1(900000, 300000)), 2),
    "v1 none": (V1_CGROUP, V1_MOUNTS, _files(V1_BASE, _=_v1(-1), job=_v1(-1), job__task=_v1(-1)), None),
    "v1 half a cpu": (V1_CGROUP, V1_MOUNTS, _files(V1_BASE, job__task=_v1(50000)), 1),
    # a container without a cgroup namespace: its cgroup is the root of its mount
    "v1 container": (["5:cpuacct,cpu:/docker/abc"], [V1_MOUNT.format(root="/docker/abc", mp=V1_BASE)],
                     _files(V1_BASE, _=_v1(200000)), 2),
    "v1 not in the mount": (["5:cpuacct,cpu:/other"], [V1_MOUNT.format(root="/docker/abc", mp=V1_BASE)],
                            _files(V1_BASE, _=_v1(100000)), None),
    # cpuset and cpuacct alone are not the cpu controller
    "v1 no cpu controller": (["10:cpuset:/job", "8:cpuacct:/job"], V1_MOUNTS, _files(V1_BASE, job=_v1(100000)), None),
    "v1 escaped mount point": (V1_CGROUP, [V1_MOUNT.format(root="/", mp="/sys/fs/cgroup/cpu\\040x")],
                               _files("/sys/fs/cgroup/cpu x", job__task=_v1(100000)), 1),
    "v1 unreadable": (V1_CGROUP, V1_MOUNTS, _files(V1_BASE, job__task={"cpu.cfs_quota_us": "abc"}), None),
    # cgroup v2: cpu.max
    "v2 own": (V2_CGROUP, V2_MOUNTS, _files(V2_BASE, job={"cpu.max": "max 100000"},
                                            job__task={"cpu.max": "250000 100000"}), 3),
    "v2 parent": (V2_CGROUP, V2_MOUNTS, _files(V2_BASE, job={"cpu.max": "100000 100000"},
                                               job__task={"cpu.max": "max 100000"}), 1),
    "v2 none": (V2_CGROUP, V2_MOUNTS, _files(V2_BASE, job={"cpu.max": "max 100000"}), None),
    # a cgroup namespace: the process's cgroup is the root of the mount
    "v2 namespace": (["0::/"], V2_MOUNTS, _files(V2_BASE, _={"cpu.max": "200000 100000"}), 2),
    # outside the root of the cgroup namespace
    "v2 outside": (["0::/../other/task"], V2_MOUNTS, _files(V2_BASE, other__task={"cpu.max": "100000 100000"}), None),
    "v2 malformed": (V2_CGROUP, V2_MOUNTS, _files(V2_BASE, job__task={"cpu.max": "1e5 100000"}), None),
    # hybrid: the controllers in v1 hierarchies, an empty v2 one
    "hybrid": (["7:cpu,cpuacct:/job/task", "0::/job/task"],
               [*V1_MOUNTS, V2_MOUNT.format(root="/", mp="/sys/fs/cgroup/unified")],
               _files(V1_BASE, job__task=_v1(100000)), 1),
    "no files": (V2_CGROUP, [], {}, None),
}


@linux
@pytest.mark.parametrize("case", list(CASES))
def test_cgroup_cpu_limit(tmp_path, case):
    cgroup, mounts, files, limit = CASES[case]
    affinity = len(os.sched_getaffinity(0))
    assert _limit(tmp_path, cgroup, mounts, files) == (affinity if limit is None else min(affinity, limit))
