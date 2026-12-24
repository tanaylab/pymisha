"""The defaults that come from the RAM (CONFIG's max_data_size and max_mem_usage, and the size of the
shared memory the processes of a call hand their results over in) come from the memory limit of the
process's cgroup where that is lower. Without such a limit they are what they were. The limit is
found as the CPU limit is (test_process_cpu_count.py), here from cgroup files of the tests' own."""

import os
import sys

import _pymisha
import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

import pymisha as pm
from pymisha import _shared

RAM = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
GB = 10**9
V1_NONE = "9223372036854771712"

V1_MP = "/sys/fs/cgroup/memory"
V1_MOUNT = "43 29 0:39 {root} " + V1_MP + " rw,nosuid shared:15 - cgroup cgroup rw,seclabel,memory"
V2_MP = "/sys/fs/cgroup"
V2_MOUNT = "30 22 0:26 {root} {mp} rw,nosuid,nodev shared:4 master:1 - cgroup2 cgroup2 rw,nsdelegate"
CPU_MOUNT = "39 29 0:35 / /sys/fs/cgroup/cpu rw,nosuid shared:11 - cgroup cgroup rw,seclabel,cpu,cpuacct"
V1_CGROUP = ["7:cpu,cpuacct:/other", "11:memory:/job/task", "1:name=systemd:/user.slice"]
V2_CGROUP = ["0::/job/task"]


def _v1(**dirs):
    return {f"{V1_MP}{d}/memory.limit_in_bytes": v for d, v in _paths(dirs)}


def _v2(**dirs):
    return {f"{V2_MP}{d}/memory.max": v for d, v in _paths(dirs)}


def _paths(dirs):
    return [({"top": "", "job": "/job", "task": "/job/task"}[d], v) for d, v in dirs.items()]


# /proc/self/cgroup, the mounts, the cgroup files, the limit (0: none)
CASES = {
    "v1 own": (V1_CGROUP, [CPU_MOUNT, V1_MOUNT.format(root="/")],
               _v1(top=V1_NONE, job=V1_NONE, task="8000000000"), 8 * GB),
    "v1 parent": (V1_CGROUP, [V1_MOUNT.format(root="/")], _v1(top=V1_NONE, job="4096000", task=V1_NONE), 4096000),
    "v1 lowest": (V1_CGROUP, [V1_MOUNT.format(root="/")], _v1(job="3000000", task="5000000"), 3000000),
    "v1 none": (V1_CGROUP, [V1_MOUNT.format(root="/")], _v1(top=V1_NONE, job=V1_NONE, task=V1_NONE), int(V1_NONE)),
    "v1 container": (["11:memory:/docker/abc"], [V1_MOUNT.format(root="/docker/abc")], _v1(top="2000000"), 2000000),
    "v1 not in the mount": (["11:memory:/other"], [V1_MOUNT.format(root="/docker/abc")], _v1(top="2000000"), 0),
    "v1 no memory controller": (["7:cpu,cpuacct:/job/task"], [V1_MOUNT.format(root="/")], _v1(task="2000000"), 0),
    "v1 malformed": (V1_CGROUP, [V1_MOUNT.format(root="/")], _v1(task="2g"), 0),
    "v2 own": (V2_CGROUP, [V2_MOUNT.format(root="/", mp=V2_MP)], _v2(job="max", task="8000000000"), 8 * GB),
    "v2 parent": (V2_CGROUP, [V2_MOUNT.format(root="/", mp=V2_MP)], _v2(job="3000000", task="max"), 3000000),
    "v2 none": (V2_CGROUP, [V2_MOUNT.format(root="/", mp=V2_MP)], _v2(job="max", task="max"), 0),
    "v2 namespace": (["0::/"], [V2_MOUNT.format(root="/", mp=V2_MP)], _v2(top="3000000"), 3000000),
    "v2 zero": (V2_CGROUP, [V2_MOUNT.format(root="/", mp=V2_MP)], _v2(task="0"), 1),
    "hybrid": ([*V1_CGROUP, "0::/job/task"],
               [V1_MOUNT.format(root="/"), V2_MOUNT.format(root="/", mp=V2_MP + "/unified")],
               _v1(task="3000000"), 3000000),
    "no files": (V2_CGROUP, [], {}, 0),
}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="cgroups are Linux's")
@pytest.mark.parametrize("case", list(CASES))
def test_cgroup_memory_limit(tmp_path, case):
    cgroup, mounts, files, limit = CASES[case]
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "cgroup").write_text("".join(line + "\n" for line in cgroup))
    (proc / "mountinfo").write_text("".join(line + "\n" for line in mounts))
    for path, text in files.items():
        f = tmp_path / "root" / path.lstrip("/")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text + "\n")
    assert _pymisha.pm_cgroup_memory_limit(str(proc), str(tmp_path / "root")) == limit


def test_a_limit_counts_when_it_is_below_the_ram(monkeypatch):
    for limit, expected in ((0, 0), (int(V1_NONE), 0), (RAM, 0), (RAM + 1, 0), (RAM - 1, RAM - 1), (8 << 20, 8 << 20)):
        monkeypatch.setattr(_pymisha, "pm_cgroup_memory_limit", lambda limit=limit: limit)
        assert _shared._memory_limit() == expected


@pytest.mark.parametrize("sys_mem,cores", [(8e9, 4), (1081349353472, 128), (16e9, 128), (1e12, 2), (8e9, None)])
@pytest.mark.parametrize("cpus", [1, 4, 128])
def test_without_a_limit_the_defaults_are_r_misha_s(sys_mem, cores, cpus):
    processes = max(int((cores or 1) * 0.7), 1)
    if cores is not None and cpus < cores:
        processes = max(processes, min(cpus, 32))
    assert _shared._default_max_data_size(sys_mem, cores, 0, cpus) == min(sys_mem * 0.7 / processes, 10e9)
    assert _shared._default_max_mem_usage_kb(0) == max(10_000_000, int(RAM * 0.8 / 1024))


def test_the_defaults_under_a_limit():
    size = _shared._default_max_data_size
    # a job of 4 CPUs and 16 GB of a node of 128 CPUs and 1 TB
    assert size(1e12, 128, 16 * GB, 4) == 16 * GB * 0.7 / 4
    # a memory limit alone: the processes are 70% of the node's CPUs, as without one
    assert size(1e12, 128, 16 * GB, 128) == 16 * GB * 0.7 / 89
    # never above the default without the limit
    assert size(1e12, 128, 900 * GB, 1) == size(1e12, 128, 0, 1) == 1e12 * 0.7 / 89
    # without a limit too, a process given more than 70% of the node's CPUs and not all of them uses all it
    # has: 3 of 4, where 70% are 2; a node of more than 45 CPUs has more in 70% than the cap of 32
    assert size(8e9, 4, 0, 3) == 8e9 * 0.7 / 3
    assert size(8e9, 4, 0, 4) == size(8e9, 4, 0, 2) == size(8e9, 4, 0, 1) == 8e9 * 0.7 / 2
    assert size(1e12, 128, 0, 100) == size(1e12, 128, 0, 128) == 1e12 * 0.7 / 89
    for node in range(1, 200):
        for cpus in range(1, node + 1):
            assert size(8e9, node, 0, cpus) * _shared._default_max_processes(cpus, node) <= 8e9 * 0.7 * (1 + 1e-12)
    for limit in (GB, 16 * GB, 300 * GB):
        for cpus in (1, 3, 40, 127, 128):
            assert size(1e12, 128, limit, cpus) * _shared._default_max_processes(cpus, 128) <= limit * 0.7 * (1 + 1e-12)
    # 80% of the limit, not at least 10 GB
    assert _shared._default_max_mem_usage_kb(4 * GB) == int(4 * GB * 0.8 / 1024)
    assert _shared._default_max_mem_usage_kb(1) == 1


@pytest.fixture
def two_processes(monkeypatch):
    for key, value in {"max_processes": 2, "min_scope4process": 0, "multitasking": True, "progress": False}.items():
        monkeypatch.setitem(pm.CONFIG, key, value)


def test_a_result_over_half_the_limit_is_an_error(two_processes, monkeypatch):
    """The shared memory is half the limit from the start: a larger mapping would succeed, and the
    kernel would kill the process that fills it."""
    call = {"expr": "dense_track", "intervals": pm.gintervals_all(), "iterator": 1}   # 1,000,000 rows
    whole = pm.gextract(**call)
    small = pm.gextract("dense_track", pm.gintervals_all(), iterator=50)
    monkeypatch.setattr(_shared, "_memory_limit", lambda: 32 << 20)
    with pytest.raises(pm.error, match="(?s)Result size exceeded the maximal allowed.*half the memory limit"):
        pm.gextract(**call)
    # a result that fits is the same
    pdt.assert_frame_equal(pm.gextract("dense_track", pm.gintervals_all(), iterator=50), small)
    # and so is the large one under a limit that holds it
    monkeypatch.setattr(_shared, "_memory_limit", lambda: 256 << 20)
    pdt.assert_frame_equal(pm.gextract(**call), whole)


@pytest.mark.slow     # 12 minutes on the coverage build: 3,000,000 kmer fractions
def test_gquantiles_over_half_the_limit_samples(two_processes, monkeypatch, tmp_path):
    """The processes' values and their copy in the shared memory fit in half the limit: values that
    do not are sampled, which a warning says, and not an error"""
    rng = np.random.default_rng(60427)
    fasta = tmp_path / "genome.fa"
    fasta.write_text("".join(f">chr{c}\n" + "".join(rng.choice(list("ACGT"), 1_500_000)) + "\n" for c in (1, 2)))
    old = _shared._GROOT
    try:
        pm.gdb_create(str(tmp_path / "db"), str(fasta), verbose=False)
        pm.gdb_init(str(tmp_path / "db"))
        pm.gvtrack_create("g", None, func="kmer.frac", kmer="G", sshift=-500, eshift=500)
        call = ("g", [0.001, 0.5], pm.gintervals_all(), 1)      # 3,000,000 values
        exact = pm.gquantiles(*call)
        monkeypatch.setattr(_shared, "_memory_limit", lambda: 256 << 20)
        pd.testing.assert_series_equal(pm.gquantiles(*call), exact)
        monkeypatch.setattr(_shared, "_memory_limit", lambda: 32 << 20)
        with pytest.warns(RuntimeWarning, match="approximate"):
            sampled = pm.gquantiles(*call)
        assert sampled.iloc[0] == exact.iloc[0]     # among the lowest 100,000 values
        assert sampled.iloc[1] == pytest.approx(exact.iloc[1], rel=0.01)
    finally:
        pm.gvtrack_clear()
        pm.gdb_init(old)


def test_explicit_settings_stay(monkeypatch):
    monkeypatch.setattr(_shared, "_memory_limit", lambda: 1 << 20)
    monkeypatch.setitem(pm.CONFIG, "max_data_size", 123456789012)
    monkeypatch.setitem(pm.CONFIG, "max_mem_usage", 987654321)
    assert _shared._config_limit("max_data_size") == 123456789012
    assert _shared._config_limit("max_mem_usage") == 987654321
