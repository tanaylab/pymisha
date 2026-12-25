"""
Shared globals and utilities for PyMisha modules.

Thread-safety note:
The module-level mutable state (`CONFIG`, `_GROOT`, `_GWD`, `_GDATASETS`,
`_VTRACKS`) is process-global and not synchronized for concurrent mutation.
Use PyMisha APIs from a single controlling thread or add external locking.
"""

from __future__ import annotations

import bisect as _bisect
import codecs as _codecs
import collections.abc as _collections_abc
import contextlib as _contextlib
import datetime as _datetime
import operator as _operator
import os as _os
import re as _re
import secrets as _secrets
import subprocess as _subprocess
import sys as _sys
import threading as _threading
import warnings as _warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as _numpy
import pandas as _pandas

from ._log import PymishaWarning, get_logger, user_stacklevel

_logger = get_logger(__name__)

try:
    import _pymisha
except ImportError as e:
    raise ImportError(
        "Failed to import _pymisha C extension. "
        "Please ensure the package is properly installed:\n"
        f"  pip install -e .\n"
        f"Original error: {e}"
    ) from e

def _physical_memory() -> int:
    """The RAM in bytes; 0 when it cannot be read."""
    try:
        return max(_os.sysconf("SC_PAGE_SIZE") * _os.sysconf("SC_PHYS_PAGES"), 0)
    except (ValueError, OSError, AttributeError):
        return 0


def _memory_limit() -> int:
    """The memory limit in bytes of the process's cgroup (v1 ``memory.limit_in_bytes``, v2
    ``memory.max``, the lowest of its cgroup and the ancestors in the mount; read once per
    process) when it is below the RAM, as a batch job or a container sets it; 0 otherwise. The
    defaults and the shared memory that are sized by the RAM are sized by it instead. The C++
    side reads it through this too (PyMisha::load_options)."""
    limit = int(_pymisha.pm_cgroup_memory_limit())
    ram = _physical_memory()
    return limit if limit > 0 and (not ram or limit < ram) else 0


def _default_max_mem_usage_kb(limit: int = 0) -> int:
    """The default CONFIG['max_mem_usage']: R misha's gmax.mem.usage, 80% of the system RAM in KB,
    at least 10 GB; under a memory *limit* in bytes (_memory_limit; 0: none), 80% of that, which
    10 GB may exceed."""
    if limit:
        return max(1, int(limit * 0.8 / 1024))
    return max(10_000_000, int(_physical_memory() * 0.8 / 1024))


def _sysctl(name: str) -> str:
    return _subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True,
                           check=True).stdout


def _system_memory() -> float:
    """Total RAM in bytes, as R misha's get_system_memory reads it (ps::ps_system_memory()):
    MemTotal of /proc/meminfo on Linux, sysctl hw.memsize on macOS, and 8e9 when it cannot be
    read. R also reads it on Windows, which pymisha does not build for."""
    total = 0.0
    try:
        if _sys.platform.startswith("linux"):
            with open("/proc/meminfo") as f:
                for line in f:
                    fields = line.split()
                    if fields[:1] == ["MemTotal:"]:
                        total = float(fields[1]) * 1024
                        break
        elif _sys.platform == "darwin":
            total = float(_sysctl("hw.memsize"))
    except (OSError, ValueError, IndexError, _subprocess.SubprocessError):
        total = 0.0
    return total if total > 0 else 8e9


def _detect_cores() -> int | None:
    """R's parallel::detectCores() on Linux (the "processor" lines of /proc/cpuinfo) and macOS
    (sysctl hw.logicalcpu); None when they cannot be read. R also reads them on Solaris and the
    BSDs, which pymisha does not build for."""
    try:
        if _sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                n = sum(line.startswith("processor") for line in f)
        elif _sys.platform == "darwin":
            n = int(_sysctl("hw.logicalcpu"))
        else:
            return None
    except (OSError, ValueError, _subprocess.SubprocessError):
        return None
    return n if n >= 1 else None


def _optimal_max_data_size(sys_mem: float, num_cores: int | None, processes: int = 1) -> float:
    """R misha's calculate_optimal_gmax_data_size, the default gmax.data.size: 70% of the RAM
    (bytes) over the processes, at most 1e10, where the processes are 70% of the cores, or
    *processes*, the default CONFIG['max_processes'], where that is more: a process given more than
    70% of the node's cores but not all of them uses all it has. 70% is not capped at 32, as
    CONFIG['max_processes'] is: R keeps the uncapped count here so that the limit, and which calls
    start sampling, stayed what they were when it capped the processes."""
    if num_cores is None or num_cores < 1:
        num_cores = 1
    estimated_processes = max(int(num_cores * 0.7), processes, 1)
    return min(sys_mem * 0.7 / estimated_processes, 10e9)


def _process_cpu_count() -> int:
    """The CPUs this process may run on, which the default numbers of processes and threads are
    sized by: those of the calling thread's affinity mask (``os.sched_getaffinity``; the CPUs
    online where the platform has no such call, as macOS), at most the CPU bandwidth limit of the
    process's cgroup (cgroup v1 ``cpu.cfs_quota_us`` over ``cpu.cfs_period_us``, v2 ``cpu.max``, of
    its cgroup and the ancestors in the mount), rounded up. At least 1. The mask is read at each
    call, the cgroup limit once per process. It is the C++ layer's count (process_cpu_count in
    CpuCount.cpp), so both sides agree."""
    return int(_pymisha.pm_process_cpu_count())


def _uncapped_processes(cpus: int, node_cpus: int | None) -> int:
    """_default_max_processes before its cap of 32."""
    return max(1, cpus if node_cpus is not None and cpus < node_cpus else int(cpus * 0.7))


def _default_max_processes(cpus: int, node_cpus: int | None) -> int:
    """The default CONFIG['max_processes'] of a process that may run on *cpus* CPUs of a node of
    *node_cpus* (None: not known): all of them when they are fewer than the node's (a batch job's
    or a container's share, which nobody else uses), else R misha's gmax.processes, 70% of them.
    At least 1 and at most 32."""
    return min(32, _uncapped_processes(cpus, node_cpus))


def _default_max_data_size(sys_mem: float, node_cpus: int | None, limit: int, cpus: int) -> float:
    """The default CONFIG['max_data_size'] on a node of *sys_mem* bytes of RAM and *node_cpus* CPUs:
    R misha's gmax.data.size (_optimal_max_data_size). Under a memory *limit* in bytes
    (_memory_limit; 0: none), at most 70% of the limit over the processes, which are those of
    _default_max_processes for the process's *cpus* CPUs before the cap of 32."""
    # (R counts one core on a node whose cores cannot be read)
    processes = 1 if node_cpus is None else _default_max_processes(min(cpus, node_cpus), node_cpus)
    size = _optimal_max_data_size(sys_mem, node_cpus, processes)
    return min(size, limit * 0.7 / _uncapped_processes(cpus, node_cpus)) if limit else size


# R misha's default gmax.data.size on this host, the same double, unless a cgroup limits the memory
_DEFAULT_MAX_DATA_SIZE = _default_max_data_size(_system_memory(), _detect_cores(), _memory_limit(),
                                                _process_cpu_count())


# Configuration dictionary (following pynaryn pattern)
CONFIG = {
    'multitasking': True,           # Allow parallel processing
    'multitasking_stdout': False,   # Debug output from children
    'multitasking_strategy': 'auto',  # 'auto' | 'tracks' | 'tiles' (R 5.6.18 parity)
    # Max workers for multitasking. 70% of cores, at least 1 and at most 32, as
    # R misha's gmax.processes auto-calculates it (5.11.20); the old flat 20 left
    # large-core machines idle (a 56-track extraction ran ~1.5x slower at 20
    # workers than at 40). Past ~32 the per-worker cost - fork, shared memory,
    # result merge - outweighs the extra parallelism: misha measured 89 workers
    # on a 128-core host as slower than 32 on every workload tried, and
    # cold-NFS whole-genome scans saturate at ~32 too. The cap only binds above
    # 46 cores of a whole node. A process that may run on part of the node's CPUs at
    # import (_process_cpu_count: its affinity mask and cgroup CPU limit, as a
    # batch job or a container gives them) uses all of these, at most 32, where
    # R counts all the CPUs of the node (_default_max_processes).
    # The C++ layer forks at most 2 processes per core (R's gmax.processes2core),
    # the Python fork paths at most one, both counted at each call, and setting
    # CONFIG['max_processes'] by hand still overrides it.
    'max_processes': _default_max_processes(_process_cpu_count(), _detect_cores()),
    # Max records (rows of a result, values) a call holds in memory: above it gextract and the
    # like fail and gquantiles samples. R misha's gmax.data.size default, from the RAM and the
    # cores (_optimal_max_data_size), so the same calls fail or sample on the same host; lower
    # under a memory limit of the process's cgroup (_default_max_data_size).
    'max_data_size': _DEFAULT_MAX_DATA_SIZE,
    # Memory budget in KB, R misha's gmax.mem.usage: 80% of the RAM, at least
    # 10 GB, or 80% of the cgroup's memory limit. The parallel 2D imports start a chromosome pair only when its
    # estimated memory fits into it with the pairs being written.
    'max_mem_usage': _default_max_mem_usage_kb(_memory_limit()),
    # gintervals_2d_all() returns every chromosome pair on a genome with up to
    # this many chromosomes and only the intra-chromosomal pairs above it, as
    # R misha's gmulticontig.2d.threshold does.
    'multicontig_2d_threshold': 100,
    # Above that many chromosomes, the whole-genome 2D scope a 2D computation
    # runs over without explicit intervals: "full" (all chromosome pairs) or
    # "diagonal" (the cis pairs only). Unset (None), such a computation is an
    # error, and gintervals_2d_all() warns that it returns the cis pairs only.
    # R misha's gmulticontig.2d.mode.
    'multicontig_2d_mode': None,
    # Umask held around every write to the database. "0007" gives 660 files and
    # 770 directories - group rwx, no world access - which is what pymisha's own
    # C++ layer already sets (PyMisha's constructor) and what the shared lab
    # databases look like on disk. The Python write sites used to leave the
    # process umask alone, so a track directory written from C++ was 0770 inside
    # a namespace directory written from Python at 0755, and a .interv or a
    # .db.cache.dirty saved from Python was 0644 - which a colleague could not
    # then overwrite from either package. Set to None to leave the process umask
    # alone. Mirrors R misha's gpermissions.umask (5.11.21), whose octal digits
    # in a string ("0007") are taken too.
    'permissions_umask': 0o007,
    # The scope (bp) a process of a multitasking call gets at least, as R misha's
    # gmin.scope4process: a kid takes whole chromosomes until it holds more than
    # this, and a split of ranges gives each kid at least the larger of this and
    # 500 kb. 0 drops the floor.
    'min_scope4process': 10_000,
    # Bytes of model outputs kept in host memory for the session, for models with a cache_key
    # attribute (see gvtrack_create): approximately, the bytes of the arrays held plus a fixed
    # estimate per entry for its key and bookkeeping. Least recently used first out. A whole
    # number, also as a float (1e9). 0 switches the cache off and empties it;
    # gvtrack_cache_clear() empties it.
    'model_cache_size': 1 << 30,
    'eval_buf_size': 1000,          # Batch size for expression eval
    # Whether every function checks a track expression before it evaluates it (pymisha._safe_eval):
    # numpy functions, abs, min, max, round, float, int and bool, and the caller's variables, but no
    # other function, attribute, lambda or comprehension. False evaluates whatever Python accepts, as
    # R misha does; leave it True for expressions from untrusted input.
    'validate_expressions': True,
    'debug': False,                 # Debug prints
    # False, True, 'tqdm', 'rich', 'text', or callable(done, total, percent); False shows no progress,
    # also no "N%..." on stderr (see _config_progress_text)
    'progress': True,
    'progress_style': 'rich',       # Default when progress=True
    # Parallel writers for the empty-chrom signature-file dispatch inside
    # gtrack_create_sparse on non-indexed DBs. None = follow multitasking
    # + max_processes (capped at 8). Set explicitly (1..16) to tune for
    # your storage; 1 forces sequential. Only relevant on NFS-like
    # filesystems with many alt contigs.
    'track_create_parallel_writers': None,
}

# CONFIG['max_data_size'] or CONFIG['max_mem_usage'] of None, inf or any value of at least
# this (R misha's MAX_DATA_SIZE_NO_LIMIT) is no limit
_NO_LIMIT = 2**53
# their values when the key is absent
_LIMIT_DEFAULTS = {"max_data_size": _DEFAULT_MAX_DATA_SIZE, "max_mem_usage": _NO_LIMIT}
# _no_max_data_size's state, per thread: it lifts the limit of its own thread's calls only
_no_max_data_size_state = _threading.local()
# _config_no_mt's state, per thread: it turns multitasking off for its own thread's calls only
_no_mt_state = _threading.local()
# _eval_buf_size's state, per thread: the evaluation buffer of its own thread's calls only
_eval_buf_state = _threading.local()


def _config_limit(name: str, config: dict | None = None) -> int:
    """CONFIG[name] for "max_data_size" (R's gmax.data.size) or "max_mem_usage" (gmax.mem.usage,
    in KB), as R misha reads them: None, inf or any value of 2**53 or more is no limit (2**53),
    NaN or a negative value is an error, and a max_data_size below 1 counts as 1. The C++ side
    reads them through this too (PyMisha::load_options)."""
    if config is None and name == "max_data_size" and vars(_no_max_data_size_state).get("depth"):
        return _NO_LIMIT
    value = (CONFIG if config is None else config).get(name, _LIMIT_DEFAULTS[name])
    if value is None:
        return _NO_LIMIT
    if value is _pandas.NA or (isinstance(value, (float, _numpy.floating)) and _numpy.isnan(value)):
        raise ValueError(f"CONFIG['{name}'] must be a number, not NA")
    if isinstance(value, (bool, _numpy.bool_)) or not isinstance(
            value, (int, float, _numpy.integer, _numpy.floating)):
        raise ValueError(f"CONFIG['{name}'] must be a number, not {value!r}")
    if value < 0:
        raise ValueError(f"CONFIG['{name}'] must not be negative (got {float(value):g})")
    if value >= _NO_LIMIT:
        return _NO_LIMIT
    return max(int(value), 1) if name == "max_data_size" else int(value)


# The least value, and the value of an absent key, of the settings _config_count reads
_COUNTS = {"max_processes": (1, 1), "eval_buf_size": (1, 1000)}


def _config_count(name: str, config: dict | None = None) -> int:
    """CONFIG[name] for "max_processes" and "eval_buf_size": a number of at least 1, truncated to a
    whole one as R misha reads it (8.7 is 8). Any other value is an error. The C++ side reads them
    through this too (PyMisha::load_options)."""
    least, absent = _COUNTS[name]
    value: Any = (CONFIG if config is None else config).get(name, absent)
    if isinstance(value, (bool, _numpy.bool_)) or not isinstance(
            value, (int, float, _numpy.integer, _numpy.floating)):
        raise ValueError(f"CONFIG['{name}'] must be a number, not {value!r}")
    if not _numpy.isfinite(float(value)):
        raise ValueError(f"CONFIG['{name}'] must be a finite number, not {value!r}")
    if value < least:
        raise ValueError(f"CONFIG['{name}'] must be at least {least} (got {value!r})")
    if value >= 2**31:
        raise ValueError(f"CONFIG['{name}'] is out of range ({value!r})")
    return int(value)


def _config_progress(absent: str | None = None) -> Any:
    """CONFIG['progress']: True, False (or None, or 1 or 0), the name of a bar or a function;
    *absent* for an absent key. Any other value is an error, where it would show nothing."""
    value: Any = CONFIG.get("progress", absent)
    if value is None or callable(value) or isinstance(value, _numpy.bool_) or (
            isinstance(value, int) and value in (0, 1)) or (
            isinstance(value, str) and value in ("auto", "tqdm", "rich", "text")):
        return value
    raise ValueError(f"CONFIG['progress'] must be True, False, 'tqdm', 'rich', 'text' or a function, not {value!r}")


def _config_umask() -> int | None:
    """CONFIG['permissions_umask']: None, an integer, or octal digits as R misha's gpermissions.umask
    ("0007"). Any other value is an error."""
    value: Any = CONFIG.get("permissions_umask")
    if value is None:
        return None
    try:
        bits = int(value, 8) if isinstance(value, str) else _operator.index(value)
    except (TypeError, ValueError):
        bits = -1
    if isinstance(value, (bool, _numpy.bool_)) or not 0 <= bits <= 0o777:
        raise ValueError("CONFIG['permissions_umask'] must be None, an integer (0o007) or a string of octal digits "
                         f"('0007'), not {value!r}")
    return bits


# What ran in one process though multitasking is on, and why: INFO records, silent until asked for
# (logging.getLogger("pymisha.multitasking").setLevel(logging.INFO), with a handler)
_multitasking_logger = get_logger("pymisha.multitasking")


def _log_one_process(func: str, reason: str, n_processes: int | None = None) -> None:
    """Records that *func* ran in one process because of *reason*. *n_processes*: how many the
    call would have used (the C++ scans know, see plan_scan_kids in PMStubs.cpp). Without it
    (the Python paths) the record is left out when the call could not multitask anyway."""
    if n_processes is None:
        if not _config_multitasking() or _config_count("max_processes") < 2:
            return
        _multitasking_logger.info("%s ran its expressions in one process: %s", func, reason)
    else:
        _multitasking_logger.info("%s ran in one process, not %d: %s", func, n_processes, reason)


def _config_multitasking(config: dict | None = None) -> bool:
    """CONFIG['multitasking'] (R's gmultitasking): True or False (or 1 or 0), and None or an
    absent key is False. Any other value, NaN included, is an error, so that the C++ side
    (which reads it through this, in PyMisha::load_options) and the Python fork paths agree."""
    if config is None and vars(_no_mt_state).get("depth"):
        return False
    value = (CONFIG if config is None else config).get("multitasking")
    if value is None:
        return False
    if isinstance(value, (bool, _numpy.bool_)):
        return bool(value)
    if isinstance(value, (int, _numpy.integer)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"CONFIG['multitasking'] must be True or False, not {value!r}")


def _config_validate_expressions() -> bool:
    """CONFIG['validate_expressions'], read when a call checks an expression: True or False (or 1
    or 0); an absent key is True. Any other value is an error."""
    value = CONFIG.get("validate_expressions", True)
    if isinstance(value, (bool, _numpy.bool_)):
        return bool(value)
    if isinstance(value, (int, _numpy.integer)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"CONFIG['validate_expressions'] must be True or False, not {value!r}")


def _seed_kid_rng(kid_idx: int) -> None:
    """In a forked worker: reseed numpy's global generator from a draw of the state inherited from
    the parent mixed with the worker's index, as the C++ layer seeds its kids. The workers draw
    different numbers (numpy's and the C++ layer's, which seeds from numpy's), and a seed set in
    the parent still reproduces them."""
    seed = int(_numpy.random.randint(0, 2**32, dtype=_numpy.uint64))
    _numpy.random.seed((seed ^ (0x9E3779B9 * (kid_idx + 1))) & 0xFFFFFFFF)


# The depth of _one_random_stream blocks
_RNG_STREAM_DEPTH = 0


@contextmanager
def _one_random_stream() -> Any:
    """The C++ calls made inside draw one random stream, as one call does: the first draw seeds it
    from numpy's generator and the later calls continue it (a gextract(file=) that runs a call per
    part of its scope draws what the call over the whole scope draws). Kids and worker processes
    forked meanwhile still draw streams of their own."""
    global _RNG_STREAM_DEPTH
    if _RNG_STREAM_DEPTH == 0:
        _pymisha.pm_rng_stream(True)
    _RNG_STREAM_DEPTH += 1
    try:
        yield
    finally:
        _RNG_STREAM_DEPTH -= 1
        if _RNG_STREAM_DEPTH == 0:
            _pymisha.pm_rng_stream(False)


# The seconds a call waits for its workers before it lets Python run the handler of a signal that
# came meanwhile. A signal that another thread of the process takes, or that comes just before the
# wait starts, does not end the wait: a Ctrl-C would otherwise stop the call only when the next
# worker ends.
_FORKED_WAIT = 0.2


def _each_finished(futures: Iterable[Any]) -> Iterator[Any]:
    """The futures of a thread or process pool as they finish (concurrent.futures.as_completed,
    in a wait that ends every _FORKED_WAIT seconds)."""
    import queue

    finished: queue.SimpleQueue[Any] = queue.SimpleQueue()
    left = 0
    for future in futures:
        future.add_done_callback(finished.put)
        left += 1
    while left:
        with _contextlib.suppress(queue.Empty):
            future = finished.get(timeout=_FORKED_WAIT)
            left -= 1
            yield future


def _map_threads(fn: Callable[[Any], Any], items: Iterable[Any], threads: int) -> list[Any]:
    """fn(item) for each of *items*, in order, on *threads* threads. After an error or Ctrl-C the
    items not started yet are left out, and the call waits for those that run."""
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max(1, threads))
    try:
        futures = [pool.submit(fn, item) for item in items]
        for future in _each_finished(futures):
            future.result()
        return [future.result() for future in futures]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


@contextmanager
def _sigint_deferred() -> Any:
    """Ctrl-C in the block is handled at its end. A KeyboardInterrupt raised while a process is
    started is lost in the functions Python runs around a fork (their exceptions are only printed),
    or leaves the process running, unknown to the caller. Yields the handler of SIGINT, which a
    process forked in the block has to put back (None: nothing was changed; signals are handled in
    the main thread only, and only a handler of Python's can be deferred)."""
    import signal

    prev = signal.getsignal(signal.SIGINT)
    if _threading.current_thread() is not _threading.main_thread() or not callable(prev):
        yield None
        return
    came: list[Any] = []
    signal.signal(signal.SIGINT, lambda signum, frame: came.append((signum, frame)))
    try:
        yield prev
    finally:
        signal.signal(signal.SIGINT, prev)
        if came:
            prev(*came[0])


def _forked_worker_main(conn: Any, fn: Any, args: Any, kid_idx: int, parent_pid: int, on_sigint: Any) -> None:
    """Body of a worker of _run_forked: sends ("ok", fn(args)) or ("error", exception).
    *on_sigint*: the handler of SIGINT, deferred as the worker was forked (_sigint_deferred)."""
    global _RNG_STREAM_DEPTH
    if on_sigint is not None:
        import signal
        signal.signal(signal.SIGINT, on_sigint)
    # The worker dies with its parent, as the kids of the C++ layer (PyMisha::launch_process). A
    # worker whose parent was killed would otherwise run on, and block forever sending a result
    # larger than the pipe holds: it holds the read end of its pipe too.
    if _sys.platform.startswith("linux"):
        import ctypes
        import signal
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    if _os.getppid() != parent_pid:  # the parent died before prctl()
        _os._exit(1)
    # A worker does not multitask, as R misha's workers (options(gmultitasking = FALSE)): its C++
    # calls would fork up to max_processes kids each, max_processes x max_processes in all
    CONFIG["multitasking"] = False
    try:
        if _RNG_STREAM_DEPTH:
            # the worker's calls seed from its own numpy state (below), not the parent's stream
            _RNG_STREAM_DEPTH = 0
            _pymisha.pm_rng_stream(False)
        _seed_kid_rng(kid_idx)
        res: tuple[str, Any] = ("ok", fn(args))
    except BaseException as exc:  # noqa: BLE001 - every error goes to the parent, which raises it
        res = ("error", exc)
    try:
        conn.send(res)
    except Exception as exc:  # e.g. an exception that cannot be pickled
        conn.send(("error", RuntimeError(f"{type(res[1]).__name__}: {res[1]}" if res[0] == "error" else str(exc))))
    finally:
        conn.close()


def _run_forked(fn: Any, worker_args: list[Any]) -> tuple[list[Any], list[Any]]:
    """Runs fn(args) for each of *worker_args* in a forked process of its own. Returns the results,
    in order, and the processes that ended without returning one (killed, e.g. by the
    out-of-memory killer, or crashed), whose results are None. An exception of a worker is raised
    here once every worker has ended. (multiprocessing.Pool waits forever for the task of a
    worker that dies.) The random draws of worker i follow numpy's generator reseeded for i
    (_seed_kid_rng)."""
    import multiprocessing
    from multiprocessing.connection import wait
    from typing import cast

    ctx = multiprocessing.get_context("fork")
    procs: list[Any] = []
    pending: dict[Any, int] = {}
    results: list[Any] = [None] * len(worker_args)
    got = [False] * len(worker_args)
    try:
        for i, args in enumerate(worker_args):
            with _sigint_deferred() as on_sigint:
                recv, send = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_forked_worker_main, args=(send, fn, args, i, _os.getpid(), on_sigint),
                                   daemon=True)
                proc.start()
                send.close()  # the worker holds the only write end: its death ends the pipe
                procs.append(proc)
                pending[recv] = i
        if _RNG_STREAM_DEPTH:
            # within one random stream, the workers of the next call draw other numbers
            _numpy.random.randint(0, 2**32, dtype=_numpy.uint64)
        while pending:
            for ready in wait(list(pending), _FORKED_WAIT):
                conn = cast(Any, ready)  # one of the pipes waited on
                i = pending.pop(conn)
                try:
                    results[i] = conn.recv()
                    got[i] = True
                except EOFError:
                    pass
                conn.close()
        for proc in procs:
            proc.join()
    finally:
        # the workers still at work: SIGTERM would run the session's handler in them. A process whose
        # pipe ended is left to end, or gone (is_alive() cannot tell where the session ignores SIGCHLD).
        for conn, i in pending.items():
            conn.close()
            if i < len(procs):
                procs[i].kill()
        for proc in procs:
            proc.join()
    dead = [proc for proc, ok in zip(procs, got, strict=True) if not ok]
    out = []
    for res, ok in zip(results, got, strict=True):
        if ok and res[0] == "error" and not dead:
            raise res[1]
        out.append(res[1] if ok else None)
    return out, dead


def _map_forked(fn: Any, items: list[Any], n_workers: int) -> list[Any]:
    """fn(item) for each of *items*, in order, in at most *n_workers* forked processes (round
    robin; see _run_forked). A worker that ends without returning its results is an error."""
    n_workers = max(1, min(n_workers, len(items)))
    groups = [items[i::n_workers] for i in range(n_workers)]
    results, dead = _run_forked(lambda group: [fn(item) for item in group], groups)
    if dead:
        raise RuntimeError(_dead_worker_message(dead))
    out: list[Any] = [None] * len(items)
    for i, res in enumerate(results):
        out[i::n_workers] = res
    return out


def _each_forked(fn: Any, items: list[Any], n_workers: int, done: Callable[[int, bool | None, Any], None]) -> None:
    """fn(item) for each of *items*, each in a forked process of its own, at most *n_workers* at
    a time: the next item starts when a process ends. done(i, ok, result) is called here as each
    ends: ok True with what fn returned, False with the exception it raised, None with the
    process that ended without returning (killed or crashed). The processes still running when
    this returns or raises (an exception of done, Ctrl-C) are terminated and waited for. A
    process is a worker of _run_forked: it dies with this one, does not multitask, and draws
    random numbers seeded for the index of its item (_seed_kid_rng)."""
    import multiprocessing
    from multiprocessing.connection import wait
    from typing import cast

    ctx = multiprocessing.get_context("fork")
    running: dict[Any, tuple[int, Any]] = {}
    started = 0
    try:
        while started < len(items) or running:
            while started < len(items) and len(running) < n_workers:
                with _sigint_deferred() as on_sigint:
                    recv, send = ctx.Pipe(duplex=False)
                    proc = ctx.Process(target=_forked_worker_main,
                                       args=(send, fn, items[started], started, _os.getpid(), on_sigint),
                                       daemon=True)
                    proc.start()
                    send.close()  # the process holds the only write end: its death ends the pipe
                    running[recv] = (started, proc)
                    started += 1
            for ready in wait(list(running), _FORKED_WAIT):
                conn = cast(Any, ready)  # one of the pipes waited on
                i, proc = running.pop(conn)
                try:
                    status, res = conn.recv()
                except EOFError:
                    status, res = None, proc
                except Exception as exc:  # a result that cannot be unpickled here
                    status, res = "error", RuntimeError(f"the result of process {proc.pid} could not be read: {exc}")
                conn.close()
                proc.join()
                done(i, None if status is None else status == "ok", res)
    finally:
        for conn, (_, proc) in running.items():
            conn.close()
            proc.kill()     # SIGTERM would run the session's handler in it
            proc.join()


def _dead_worker_message(dead: list[Any]) -> str:
    """The error for workers of _run_forked that ended without a result, as the C++ layer reports
    a kid that ended."""
    proc = dead[0]
    if proc.exitcode is not None and proc.exitcode < 0:
        return f"Child process {proc.pid} ended unexpectedly (signal {-proc.exitcode})"
    return f"Child process {proc.pid} ended unexpectedly"


# Global state
_GROOT: str | None = None    # Global database root
_UROOT: str | None = None    # User database root
_FASTA: str | None = None    # The FASTA when the genome is one (gsetroot on a FASTA file)
_DB_GEN = 0                  # Counts database opens (gdb_init, gdb_unload): the chromosomes change only then
_GWD: str | None = None      # Global working directory (tracks root or subdir)
_GDATASETS: list[str] = []  # Loaded dataset roots (in load order)
# The chromosome names by chrom id of each loaded dataset that numbers them differently
# from the working database (R's GDATASET_CHROMS), by its root; see gdataset_load.
_GDATASET_CHROMS: dict[str, list[str]] = {}
# The in-memory value sources that stand in for model and function virtual tracks during a
# query, by name, in the thread that runs it (_model_vt.prepared)
_VT_OVERLAY = _threading.local()


class _VtrackRegistry(dict):
    """The virtual tracks by name; a lookup returns the calling thread's in-memory value source
    for a name that has one (_VT_OVERLAY), else the registered virtual track."""

    @staticmethod
    def _overlay() -> dict[str, Any]:
        return getattr(_VT_OVERLAY, "entries", None) or {}

    def __getitem__(self, name):
        o = self._overlay()
        return o[name] if name in o else dict.__getitem__(self, name)

    def get(self, name, default=None):
        o = self._overlay()
        return o[name] if name in o else dict.get(self, name, default)

    def __contains__(self, name):
        return name in self._overlay() or dict.__contains__(self, name)


_VTRACKS: dict[str, dict[str, Any]] = _VtrackRegistry()    # Virtual tracks of the working directory
_VTRACK_GEN = 0  # Invalidate cached query batches when virtual-track definitions change.
_TRACK_GEN = 0   # Invalidate cached query batches when physical track contents change.


def _copy_vtracks(vtracks):
    """A deep copy of vtracks (a registry, or a dict of registries by directory) that shares
    the model and function sources: a model is not copied."""
    import copy

    regs = vtracks.values() if not isinstance(vtracks, _VtrackRegistry) else [vtracks]
    memo = {id(cfg["src"]): cfg["src"] for reg in regs for cfg in dict.values(reg)
            if cfg.get("kind") in ("model", "function")}
    return copy.deepcopy(vtracks, memo)
# The virtual tracks of the other working directories they were created in, by directory
# (R's GVTRACKS keeps them by GWD): gdir_cd puts them back on return
_GVTRACKS: dict[str, dict[str, dict[str, Any]]] = {}


def gmax_processes(n=None):
    """Get or set the maximum number of worker processes for parallel operations.

    The value is ``CONFIG['max_processes']``, R misha's ``gmax.processes``
    option. It defaults to 70% of the machine's cores, or to all the cores
    the process may run on when these are fewer than the machine's (a batch
    job's or a container's share), at least 1 and at most 32, counted when
    pymisha is imported.
    When called without arguments, returns the current value.
    When called with a positive integer, sets it for the session and returns
    it; :func:`gwith_config` sets it for a ``with`` block instead.

    Parameters
    ----------
    n : int, optional
        Maximum number of worker processes.  Must be >= 1 (converted with
        ``int``). ``1`` means single-process (no parallelism).

    Returns
    -------
    int
        Current (or newly set) maximum process count.

    Raises
    ------
    ValueError
        If *n* is less than 1.

    See Also
    --------
    gwith_config : Set ``CONFIG`` values for a ``with`` block.

    Examples
    --------
    >>> import pymisha as pm
    >>> n = pm.gmax_processes()
    >>> pm.gmax_processes(4)
    4
    >>> _ = pm.gmax_processes(n)      # restore
    """
    if n is None:
        return _config_count("max_processes")
    n = int(n)
    if n < 1:
        raise ValueError("gmax_processes must be >= 1")
    CONFIG["max_processes"] = n
    return n


@contextmanager
def gwith_config(**values):
    """Set ``CONFIG`` values for the duration of a ``with`` block.

    The previous values are restored on exit, also when the block raises.
    Only the keys given are touched.

    Parameters
    ----------
    **values
        ``CONFIG`` keys and the values they take inside the block, e.g.
        ``max_processes=4`` or ``multitasking=False``.

    Raises
    ------
    KeyError
        If a key is not in ``CONFIG``; nothing is changed then.

    See Also
    --------
    gmax_processes : Get or set ``CONFIG['max_processes']`` for the session.
    gwith_vtracks : Undo virtual track changes made in a ``with`` block.
    gwith_db : Work in another database for a ``with`` block.

    Examples
    --------
    >>> import pymisha as pm
    >>> with pm.gwith_config(max_processes=2):
    ...     pm.gmax_processes()
    2
    """
    unknown = [k for k in values if k not in CONFIG]
    if unknown:
        raise KeyError(f"not CONFIG keys: {', '.join(unknown)}")
    old = {k: CONFIG[k] for k in values}
    CONFIG.update(values)
    try:
        yield
    finally:
        CONFIG.update(old)


def _tqdm_bar(total, desc, bar):
    from tqdm.auto import tqdm

    pbar = tqdm(total=total, desc=desc)

    def cb(done, total, pct):
        if total is not None and pbar.total != total:
            pbar.total = total
        pbar.n = int(done)
        pbar.refresh()

    bar[:] = cb, pbar.close


def _rich_bar(total, desc, bar):
    from rich.progress import Progress

    progress_obj = Progress()
    bar[:] = None, progress_obj.stop    # an interrupt from here on finds a bar to stop
    progress_obj.start()
    task_id = progress_obj.add_task(desc or "working", total=total)

    def cb(done, total, pct):
        if total is not None:
            progress_obj.update(task_id, total=total)
        progress_obj.update(task_id, completed=done)

    bar[0] = cb


def _text_bar(total, desc, bar):
    last = {'pct': -1}
    label = desc or "progress"

    def cb(done, total, pct):
        if pct != last['pct']:
            _sys.stderr.write(f"\r{label}: {pct}%")
            if pct >= 100:
                _sys.stderr.write("\n")
            _sys.stderr.flush()
            last['pct'] = pct

    bar[:] = cb, None


_PROGRESS_BARS = {'tqdm': _tqdm_bar, 'auto': _tqdm_bar, 'rich': _rich_bar, 'text': _text_bar}


def _start_progress_bar(style, total, desc, bar):
    """Puts in the list *bar* the callback of a new progress bar of *style* and what closes it (None
    for nothing to close); a style whose package is missing or fails is replaced by text."""
    try:
        _PROGRESS_BARS[style](total, desc, bar)
        return
    except ImportError:
        _logger.debug("%s is not installed; falling back to text progress", style, exc_info=True)
    except Exception:
        _logger.warning("%s progress bar failed; falling back to text progress", style, exc_info=True)
        if bar and bar[1]:
            bar[1]()
    _text_bar(total, desc, bar)


def _make_progress_callback(progress, total=None, desc=None):
    """The callback, f(done, total, percent), that shows the progress of a call as *progress* asks (None
    for none), and what to call at the end of the call to close its bar (None for nothing).

    The bar is made at the first report that is not the last of the call (done < total): one that
    ends before it has more to report draws nothing, and does not pay for a bar (a rich one costs
    about as much as a small gextract)."""
    if progress is None:
        progress = _config_progress("rich")
    if not progress:
        return None, None

    if callable(progress):
        return progress, None

    style = CONFIG.get('progress_style', 'rich') if progress is True else progress
    if not isinstance(style, str) or style not in _PROGRESS_BARS:
        return None, None

    bar: list[Any] = []

    def cb(done, total_now, pct):
        if not bar:
            if total_now is not None and done >= total_now:
                return
            _start_progress_bar(style, total if total_now is None else total_now, desc, bar)
        bar[0](done, total_now, pct)

    def close():
        if bar and bar[1]:
            bar[1]()

    return cb, close


# The progress callback of this thread's calls (None for none), set by _thread_progress: the C++
# side reads it (thread_progress_cb in pymisha.cpp) when the config it is given has no "_progress_cb"
_progress_state = _threading.local()

# The interval (ms) at which the C++ scans and the processes of multitasking calls report progress,
# R misha's REPORT_INTERVAL_DELAY (PyMisha::load_options reads it at each call)
_PROGRESS_INTERVAL_MS = 3000


def _thread_progress_cb():
    """The progress callback of this thread's current call, or None."""
    return getattr(_progress_state, "cb", None)


@contextmanager
def _thread_progress(cb):
    """The C++ calls of this thread in the block report progress to *cb*, and none when it is None."""
    st = vars(_progress_state)
    had, prev = "cb" in st, st.get("cb")
    _progress_state.cb = cb
    try:
        yield
    finally:
        if had:
            _progress_state.cb = prev
        else:
            del _progress_state.cb


def _config_progress_text() -> bool:
    """Whether the C++ calls of this thread may report progress as text on stderr ("N%...", as R
    misha does) where no callback reports it: inside a _thread_progress block, when the block has
    a callback (a scan that does not reach it prints as before); outside any, when
    CONFIG['progress'] is on. So progress=False, the call's or CONFIG's, prints nothing.
    PyMisha::load_options reads it at each call."""
    st = vars(_progress_state)
    if "cb" in st:
        return st["cb"] is not None
    return bool(_config_progress())


@contextmanager
def _progress_context(progress=None, total=None, desc=None):
    cb, close = _make_progress_callback(progress, total=total, desc=desc)
    try:
        with _thread_progress(cb):
            yield cb
    finally:
        if close:
            close()


def _checkroot():
    """Verify database is initialized."""
    if _GROOT is None:
        raise RuntimeError('Database not set. Call gdb_init() first.')


def _unlisted_hint(names: Any) -> str:
    """The sentence an error about *names* (a name or names that are not tracks of this session)
    ends with when some of them are tracks on disk that the session does not list: created by
    another session or process after the database was opened or last reloaded, they are listed by
    :func:`gdb_reload` (PMDb::unlisted_hint). ``""`` when there is none, and on any failure: the
    hint never replaces the error it ends. Looks only (a stat per root and name): called where an
    error is raised, never on a path that succeeds."""
    if _GROOT is None:
        return ""
    if isinstance(names, str):
        names = [names]
    try:
        return str(_pymisha.pm_unlisted_hint([n for n in names if isinstance(n, str)]))
    except Exception:
        _logger.debug("could not look for unlisted tracks", exc_info=True)
        return ""


def _with_unlisted_hint(msg: str, names: Any) -> str:
    """*msg* ended with _unlisted_hint(names), when there is one."""
    hint = _unlisted_hint(names)
    if not hint:
        return msg
    return msg + (" " if msg.endswith(".") else ". ") + hint


# An identifier of an expression, not one inside a number ("e5" of "1e5"): C++ expr_identifiers
_EXPR_NAME_RE = _re.compile(r"(?<![A-Za-z0-9_.])[A-Za-z_][A-Za-z0-9_.]*")


def _expr_identifiers(exprs: Any) -> list[str]:
    """The names expressions may use as tracks, as C++ expr_identifiers gives them: every identifier
    and the parts of a dotted one up to each dot ("a.b.c": "a.b.c", "a.b", "a")."""
    if isinstance(exprs, str):
        exprs = [exprs]
    names: list[str] = []
    for e in exprs:
        if not isinstance(e, str):
            continue
        for token in _EXPR_NAME_RE.findall(e):
            names.append(token)
            parts = token.split(".")
            names.extend(".".join(parts[:i]) for i in range(len(parts) - 1, 0, -1))
    return names


def _with_no_tracks_hint(msg: str, exprs: str | list[str]) -> str:
    """*msg*, that expressions hold no track, ended with the names in them that are neither a track nor a
    virtual track, or with _unlisted_hint when one of those is a track on disk."""
    from .expr import _ALWAYS_ALLOWED_NAMES, _STRING_RE

    hint = _unlisted_hint(_expr_identifiers(exprs))
    if hint:
        return f"{msg} {hint}"
    # the names that are not called
    names = [n for e in ([exprs] if isinstance(exprs, str) else exprs)
             for n in _re.findall(_EXPR_NAME_RE.pattern + r"(?![A-Za-z0-9_.]|\s*\()", _STRING_RE.sub("''", e))]
    names = [n for n in dict.fromkeys(names) if n not in _ALWAYS_ALLOWED_NAMES and n not in _VTRACKS
             and n.split(".")[0] not in ("np", "numpy", "and", "or", "not", "if", "else", "in", "is")]
    if not names:
        return msg
    if len(names) == 1:
        return f"{msg} Track {names[0]} does not exist, nor a virtual track of that name."
    return f"{msg} Tracks {', '.join(names)} do not exist, nor virtual tracks of those names."


def _unsafe_expression_error(expr: str, exc: Exception) -> ValueError:
    """The error of an expression the validator refused (UnsafeExpressionError): that of a name the
    session does not know says that there is no such track, and ends with _unlisted_hint."""
    from .expr import _r_constant_hint

    name = getattr(exc, "unknown_name", None)
    if name is None:
        return ValueError(f"Unsafe expression '{expr}': {exc}")
    msg = _r_constant_hint(name)
    if msg is not None:
        return ValueError(f"Unknown name {name} in expression '{expr}': {msg}")
    return ValueError(_with_unlisted_hint(
        f"Track {name} does not exist, nor a virtual track or a variable of that name, in expression '{expr}'",
        _expr_identifiers(expr)))


def _check_writable(what: str = "create tracks", fasta: str | None = None) -> None:
    """Refuse a write when the genome is a FASTA (``fasta``, else the current genome's): it has
    no tracks directory."""
    fasta = fasta or _FASTA
    if fasta is not None:
        raise ValueError(f"the genome is the FASTA {fasta}, which has no tracks directory, so pymisha cannot "
                         f"{what}; open a database for that (gdb_create makes one from this FASTA)")


# Python-side cache for `_pymisha.pm_track_names()`.  The C++ side already
# keeps a `m_track_cache` of track names; converting that vector to a
# Python list of 15k PyUnicode objects (and then `set(...)`-ing it) still
# costs ~3 ms on hg38, and several hot-path Python helpers call it on
# every gextract / gsummary / gscreen invocation.
#
# Both the list and the set are cached.  Invalidation is wired to
# gdb_init / gdb_reload / gdb_unload via :func:`_clear_track_names_cache`.
_TRACK_NAMES_LIST: list[str] | None = None
_TRACK_NAMES_SET: frozenset[str] | None = None


def _clear_track_names_cache() -> None:
    """Drop the cached pm_track_names result.  Called on db transitions."""
    global _TRACK_NAMES_LIST, _TRACK_NAMES_SET
    _TRACK_NAMES_LIST = None
    _TRACK_NAMES_SET = None


def _track_names_list() -> list[str]:
    """Return the cached pm_track_names() list (no copy)."""
    global _TRACK_NAMES_LIST
    if _TRACK_NAMES_LIST is None:
        _TRACK_NAMES_LIST = _pymisha.pm_track_names()
    return _TRACK_NAMES_LIST


def _track_names_set() -> frozenset[str]:
    """Return the cached pm_track_names() result as a frozenset."""
    global _TRACK_NAMES_SET
    if _TRACK_NAMES_SET is None:
        _TRACK_NAMES_SET = frozenset(_track_names_list())
    return _TRACK_NAMES_SET


def _update_track_names_cache(names: list[str], listed: list[bool]) -> None:
    """Put the cached track names in line with pm_tracks_refresh's answer for *names*: the list
    stays in the C++ order (code point order, which is UTF-8 byte order), the set is rebuilt
    from it when next asked for."""
    global _TRACK_NAMES_SET
    _TRACK_NAMES_SET = None
    if _TRACK_NAMES_LIST is None:
        return
    for name, is_listed in zip(names, listed, strict=True):
        i = _bisect.bisect_left(_TRACK_NAMES_LIST, name)
        present = i < len(_TRACK_NAMES_LIST) and _TRACK_NAMES_LIST[i] == name
        if is_listed and not present:
            _TRACK_NAMES_LIST.insert(i, name)
        elif not is_listed and present:
            del _TRACK_NAMES_LIST[i]


def _clear_track_content_caches() -> None:
    """Drop what was read from tracks' data: a track rewritten under the same name (or a
    gtrack_rm + gtrack_create round trip) otherwise keeps serving values derived from the
    old data (global.percentile ranks, the 2D reader's mmap of a deleted track.dat), and the
    computed-track types."""
    global _TRACK_GEN
    _TRACK_GEN += 1
    from ._quadtree import clear_indexed_2d_cache
    from .tracks import _clear_computed_track_cache
    from .vtracks import _PV_TABLE_CACHE
    _clear_computed_track_cache()
    _PV_TABLE_CACHE.clear()
    clear_indexed_2d_cache()


def _touch_db_cache_dirty(groot: str | None = None) -> None:
    """Mark the ``.db.cache`` of *groot* dirty, as R misha's ``.gdb.cache_mark_dirty`` does.

    R misha keeps the names of a database's tracks and interval sets in
    ``<groot>/.db.cache`` and reads them from there unless the cache is marked dirty:
    by a flag file per mark, ``<groot>/.db.cache.dirty.<token>`` (R misha 5.16.0 and
    later), or by ``<groot>/.db.cache.dirty``, the single flag earlier versions read.
    This writes both, the second holding the mark's token; the next rescan of the
    database, by either package, removes them (see misha's ``R/db-cache.R``,
    ``.gdb.cache_dirty_files`` / ``.gdb.cache_rescan``). pymisha reads the cache only
    when it is not marked dirty either (``gdb_init``).

    Call this from every pymisha path that creates, removes, or renames a track or
    interval set. Best-effort: a failure to write the flag (e.g. a read-only database)
    does not raise, mirroring R's own tolerant behavior in ``.gdb.cache_mark_dirty`` -
    but it does warn, as R does, because the consequence is a sibling R session
    serving a stale inventory with no other sign that anything went wrong.
    """
    if groot is None:
        groot = _GROOT
    if not groot:
        return
    from .extract import _host_tag

    token = f"{_host_tag()}-{_os.getpid()}-{_secrets.token_hex(8)}"
    dirty_path = _os.path.join(groot, ".db.cache.dirty")
    try:
        with _with_umask(), open(f"{dirty_path}.{token}", "w") as fh:
            fh.write(_datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f") + "\n")
    except OSError as exc:
        _warnings.warn(
            f"could not write {dirty_path}.{token}: {exc}. An R misha session on this database "
            "may keep serving a stale track/interval-set list until it runs "
            "gdb.reload(rescan = TRUE).",
            PymishaWarning,
            stacklevel=user_stacklevel(),
        )
        return
    # (the flag of earlier versions, best effort, as in R)
    with _contextlib.suppress(OSError), _with_umask(), open(dirty_path, "w") as fh:
        fh.write(token + "\n")


@_contextlib.contextmanager
def _with_umask():
    """Hold ``CONFIG["permissions_umask"]`` for the shortest possible span.

    The umask is process-global state, so it is taken immediately before the
    write and restored in a ``finally`` that runs on a normal return, on an
    error and on a KeyboardInterrupt alike. Never set it anywhere that outlives
    a call: R misha used to set it once in ``.onLoad()`` and never restore it,
    which silently changed the permissions of everything the session wrote,
    misha or not.

    ``None`` means "leave my umask alone". Mirrors R misha's ``.gwith_umask``.
    """
    um = _config_umask()
    if um is None:
        yield
        return
    old = _os.umask(um)
    try:
        yield
    finally:
        _os.umask(old)


@_contextlib.contextmanager
def _with_cpp_umask():
    """Hold the umask 007 that every C++ call runs under (PyMisha, as R misha's
    RdbInitializer), for a file R misha writes from C++ and pymisha from Python: a new file
    is 0660 whatever the caller's umask, and one written in place keeps its permission bits.
    """
    old = _os.umask(0o007)
    try:
        yield
    finally:
        _os.umask(old)


@_contextlib.contextmanager
def _write_file(path):
    """``open(path, "wb")`` for a file the database keeps.

    A write that fails midway, fails when ``close()`` writes the last buffer
    (a full disk, a quota, an NFS error reported at close) or is interrupted
    removes the file and re-raises, naming it, instead of leaving a truncated
    file behind for the next scan to find. Mirrors R misha's
    ``.gserialize_file``.
    """
    # Opened outside the try: a file that could not even be opened was not truncated, so it stays.
    fh = open(path, "wb")  # noqa: SIM115
    try:
        with fh:
            yield fh
    except BaseException as exc:
        with _contextlib.suppress(OSError):
            _os.unlink(path)
        if isinstance(exc, OSError) and exc.filename is None:
            exc.filename = _os.fspath(path)
        raise


def _quantile_interpolate(v1: Any, v2: Any, weight: Any) -> Any:
    """Interpolate order statistics as the C++ quantile_interpolate (StreamPercentiler.h) does:
    ``v1 * (1 - weight) + v2 * weight``, with the infinite ones, of which that makes NaN, taken as
    limits: equal values and a weight of 0 give v1, and an interpolation that touches an infinity
    gives it."""
    with _numpy.errstate(invalid="ignore"):
        q = v1 * (1.0 - weight) + v2 * weight
    q = _numpy.where(_numpy.isinf(v2), v2, q)
    return _numpy.where((v1 == v2) | (weight <= 0) | _numpy.isinf(v1), v1, q)


def _check_attribute_text(*texts: str, errors: str = "strict") -> None:
    """Refuse an attribute name or value that the file cannot hold: its strings end at a NUL."""
    for text in texts:
        if "\0" in text:
            raise ValueError(f"Attribute names and values must not contain NUL characters: {text!r}")
        text.encode("utf-8", errors)   # raises UnicodeEncodeError on a lone surrogate


def _invalidate_dir_cache(*paths: object) -> None:
    """Drop the C++ memoised track index for one or more track directories.

    ``GenomeTrack::get_track_index`` and ``TrackIndex2D`` memoise a parsed index
    per track directory, keyed by absolute path, for the life of the process.
    Nothing invalidated them, so any path that removes, recreates, renames or
    converts a track directory left later reads routed through an index
    describing a layout that is no longer on disk: ``Cannot open
    .../track.dat``, or silently wrong values. Unlike R misha there is no
    ``gdb.reload(rescan=True)`` here, so a poisoned session could only be fixed
    by restarting the interpreter.

    Call this from every path that changes what lives at a track directory.
    Negative lookups are never cached, so per-chrom -> indexed conversion is
    already safe; the stale case is "cache says indexed" and the index was then
    removed or replaced under the same path.

    Best-effort: a cache miss is not fatal, so failures are swallowed. Mirrors
    misha's ``.gdb.invalidate_dir_cache`` (defect F, 5.11.20).
    """
    args = [str(p) for p in paths if p]
    if not args:
        return
    global _TRACK_GEN
    _TRACK_GEN += 1
    with _contextlib.suppress(Exception):
        _pymisha.pm_invalidate_dir_cache(args)


def _file_stamp(path: Any) -> tuple[int, ...] | None:
    """What tells a file or directory from another that another session put at its path
    since: its inode, size, mtime and ctime (a rename or a write changes the ctime); None
    if it is missing."""
    try:
        st = _os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _track_stamp(track_path: str) -> tuple[Any, ...]:
    """The stamp of a track directory and its indexed files (_file_stamp). A value cached
    from a track is stale once another session replaced the track (gtrack_rm then a
    creation, gtrack_copy over it, a conversion), which nothing in this session clears."""
    return tuple(_file_stamp(_os.path.join(track_path, f)) for f in ("", "track.idx", "track.dat"))


def _pm_dbreload(groot: str | None = None, tracks: Any = None) -> None:
    """Reload the C++ track scan + clear all Python-side caches.

    *tracks*: the names a track creation, removal or move touched. Only they are listed or
    dropped again (pm_tracks_refresh), as R misha's .gdb.add_track / .gdb.rm_track do, instead
    of rescanning every track directory of every loaded database: 0.18 s per call in a
    50,000-track database. Tracks other sessions create show up at the next gdb_reload(), as
    in R.

    Every internal track-mutation site (gtrack_rm, gtrack_create_*,
    gintervals_save, gdir / gdataset changes...) used to call
    ``_pymisha.pm_dbreload()`` directly, which bypasses the Python
    caches (track names, computed-track types, expression-validation
    set).  Routing all those callers through this helper keeps the
    cached views in sync with the C++ side.

    *groot*: the database root the triggering mutation actually wrote
    to, when that can differ from the current ``_GROOT`` - a user-root
    overlay (``_UROOT``, see ``_target_root()`` in tracks.py), or an
    explicit ``db=`` argument on a track op that targets another loaded
    database. Defaults to the current ``_GROOT`` (matching the previous,
    implicit behavior) when the caller doesn't know any better.
    """
    if tracks is not None:
        names = [str(t) for t in tracks]
        _update_track_names_cache(names, _pymisha.pm_tracks_refresh(names))
        _clear_track_content_caches()
    else:
        _pymisha.pm_dbreload()
        _clear_track_names_cache()
        from .tracks import _clear_computed_track_cache
        _clear_computed_track_cache()
    # Also tell a sibling R session sharing this database that its
    # .db.cache is stale (R never sees pymisha's mutations otherwise).
    _touch_db_cache_dirty(groot)


def _df2pymisha(arg):
    """Convert DataFrame to internal format (following pynaryn pattern)."""
    if isinstance(arg, _pandas.DataFrame):
        colnames = arg.columns.to_numpy()
        cols = [colnames]

        for i in range(colnames.size):
            series = arg.iloc[:, i]
            if isinstance(series.dtype, _pandas.CategoricalDtype):
                cat = series.astype("category")
                cols.append(
                    [
                        cat.cat.categories.to_numpy(),
                        cat.cat.codes.to_numpy(),
                    ]
                )
            elif colnames[i] == "strand" and _pandas.api.types.is_integer_dtype(series.dtype) and series.hasnans:
                # (pandas would hand a nullable integer column with NA over as floats; R tells
                # a missing integer strand from a missing double one)
                cols.append(series.to_numpy(dtype=object))
            else:
                cols.append(series.to_numpy())
        return cols
    return arg


def _pymisha2df(arg):
    """Convert internal format to DataFrame."""
    if (
        arg is None
        or not isinstance(arg, list)
        or len(arg) < 2
        or not isinstance(arg[0], _numpy.ndarray)
        or len(arg) != len(arg[0]) + 1
    ):
        return arg

    colnames = arg[0]
    numrows = -1
    data = {}
    # Dedup colliding column names (C++ PMDataFrame convention: append '_').
    # Two expressions can resolve to the same name (e.g. the same track listed
    # twice); without this they would silently overwrite each other in this dict.
    seen: set = set()

    for i in range(colnames.size):
        colname = colnames[i]
        while colname in seen:
            colname += "_"
        seen.add(colname)
        col = arg[i + 1]
        if isinstance(col, _numpy.ndarray):
            if numrows != -1 and col.size != numrows:
                return arg
            numrows = col.size
            data[colname] = col
        else:
            # [categories, codes] is a categorical column; [names, codes, "plain"] a plain one of
            # the names the codes pick, as from an object array of them, built much faster
            if (
                not isinstance(col, list)
                or len(col) not in (2, 3)
                or (len(col) == 3 and col[2] != "plain")
                or not isinstance(col[0], _numpy.ndarray)
                or not isinstance(col[1], _numpy.ndarray)
                or (numrows != -1 and len(col[1]) != numrows)
            ):
                return arg
            numrows = len(col[1])
            if len(col) == 3:
                data[colname] = _names_column(col[0], col[1])
            else:
                data[colname] = _pandas.Categorical.from_codes(col[1], col[0])

    # the columns as they are (each was made for this frame): no copy of them into blocks by type
    return _pandas.DataFrame(data, copy=False)


# The rows from which _names_column writes the text of a column itself
_NAMES_COLUMN_MIN_ROWS = 10_000


def _names_column(names: Any, codes: _numpy.ndarray) -> Any:
    """The column of the strings names[codes] (names: a list or an object array of str, codes: an
    index of each row into it), as pandas makes it of an object array of them: of
    pandas' string type where it reads strings as that (pandas 3), else of objects. For many rows
    of Arrow strings the text is written in C++ (pm_names_text), which takes about a third of the
    time of pandas' take()."""
    proto = _pandas.Series(names).array
    dtype = proto.dtype
    if (len(codes) >= _NAMES_COLUMN_MIN_ROWS and isinstance(dtype, _pandas.StringDtype)
            and getattr(dtype, "storage", None) == "pyarrow" and hasattr(dtype, "__from_arrow__")):
        try:
            import pyarrow as pa
        except ImportError:
            return proto.take(codes)
        offsets, text = _pymisha.pm_names_text([str(name) for name in names], codes)
        return dtype.__from_arrow__(pa.LargeStringArray.from_buffers(
            len(codes), pa.py_buffer(offsets), pa.py_buffer(text)))
    return proto.take(codes)


def _itr2pymisha(itr):
    """Convert iterator to internal format."""
    return [itr[0], _df2pymisha(itr[1])] if isinstance(itr, list) and len(itr) == 2 else _df2pymisha(itr)


_CHROM_COLS = ("chrom", "chrom1", "chrom2")


def _chrom_names(chroms: Any, col: str = "chrom", arg: str = "intervals") -> _pandas.Series:
    """The chromosome names of a chrom column, read as R misha reads one: a string is the name,
    and a number is printed as as.character() prints a whole number (1 and 1.0 are "1", -0 is
    "0"), for the chromosome aliases to resolve as gintervals(1, ...) does. A missing value or a
    fraction is R's "Invalid format of interval at index i" (1-based); a bool or another type is
    an error too (col and arg name the column and the argument in it). A Series that holds only
    strings - object, string or categorical - is returned as it is."""
    s = chroms if isinstance(chroms, _pandas.Series) else _pandas.Series(chroms)
    what = "columns chrom1 and chrom2" if col in ("chrom1", "chrom2") else f"column {col}"
    bad_type = ValueError(f"Invalid format of {arg} argument: {what} must be character, factor or numeric")

    def bad_value(i: int) -> ValueError:
        return ValueError(f"Invalid format of interval at index {i + 1}")

    def first(mask: Any) -> int:
        return int(_numpy.argmax(mask))

    dtype = s.dtype
    if isinstance(dtype, _pandas.CategoricalDtype):
        missing = s.cat.codes.to_numpy() < 0
        if missing.any():
            raise bad_value(first(missing))
        if _pandas.api.types.infer_dtype(dtype.categories, skipna=False) == "string":
            return s
        return _chrom_names(s.astype(object), col, arg)
    if _pandas.api.types.is_bool_dtype(dtype):
        raise bad_type
    if _pandas.api.types.is_integer_dtype(dtype):
        missing = s.isna().to_numpy()
        if missing.any():
            raise bad_value(first(missing))
        return s.astype(str)
    if _pandas.api.types.is_float_dtype(dtype):
        v = s.to_numpy(dtype=_numpy.float64, na_value=_numpy.nan)
        bad = ~_numpy.isfinite(v) | (v != _numpy.floor(v)) | (_numpy.abs(v) > 1e15)
        if bad.any():
            raise bad_value(first(bad))
        return _pandas.Series(v.astype(_numpy.int64).astype(str), index=s.index, dtype=object)
    if _pandas.api.types.is_object_dtype(dtype):
        if _pandas.api.types.infer_dtype(s, skipna=False) == "string":
            return s
        names = []
        for i, v in enumerate(s.to_numpy()):
            if isinstance(v, str):
                names.append(v)
            elif isinstance(v, (bool, _numpy.bool_)):
                raise bad_type
            elif isinstance(v, (int, _numpy.integer)):
                names.append(str(int(v)))
            elif isinstance(v, (float, _numpy.floating)):
                f = float(v)
                if not (_numpy.isfinite(f) and f == _numpy.floor(f) and abs(f) <= 1e15):
                    raise bad_value(i)
                names.append(str(int(f)))
            elif v is None or v is _pandas.NA:
                raise bad_value(i)
            else:
                raise bad_type
        return _pandas.Series(names, index=s.index, dtype=object)
    if _pandas.api.types.is_string_dtype(dtype):
        missing = s.isna().to_numpy()
        if missing.any():
            raise bad_value(first(missing))
        return s
    raise bad_type


def _with_chrom_names(df: _pandas.DataFrame) -> _pandas.DataFrame:
    """df with its chrom, chrom1 and chrom2 columns as chromosome names (_chrom_names); df
    itself when they hold names already."""
    out = df
    for col in _CHROM_COLS:
        if col in df.columns:
            values = df[col]
            names = _chrom_names(values, col)
            if names is not values:
                if out is df:
                    out = df.copy()
                out[col] = names
    return out


def _with_canonical_chroms(df: _pandas.DataFrame, cols: tuple[str, ...] = _CHROM_COLS) -> _pandas.DataFrame:
    """df with its chromosome columns (those of *cols* it has) holding the database's
    names for the chromosomes (an alias, such as "1" for chr1 or one of the database's
    chrom_aliases.tsv, replaced; a number is a name, as in _chrom_names). A name the
    database does not know is kept, and all of them with no database."""
    out = df
    if _GROOT is None:
        return _with_chrom_names(df)
    for col in cols:
        if col not in df.columns:
            continue
        raw = df[col]
        names = _chrom_names(raw, col)
        values = names.astype(str)
        uniq = values.unique().tolist()
        try:
            canonical = dict(zip(uniq, _pymisha.pm_normalize_chroms(uniq), strict=True))
        except _pymisha.error:
            canonical = {}
            for name in uniq:
                try:
                    canonical[name] = _pymisha.pm_normalize_chroms([name])[0]
                except _pymisha.error:
                    canonical[name] = name
        if names is raw and all(k == v for k, v in canonical.items()):
            continue
        if out is df:
            out = df.copy()
        out[col] = values.map(canonical)
    return out


def _chrom_codes(chroms: Any) -> tuple[_numpy.ndarray, _numpy.ndarray]:
    """The distinct values of *chroms* as strings (str() of each value), in the order they first
    appear, and for each value the index of its string: (codes, names). A column of strings is
    not turned into a str object per row."""
    if isinstance(chroms, (_pandas.Series, _pandas.Index, _numpy.ndarray, _pandas.api.extensions.ExtensionArray)):
        codes, uniques = _pandas.factorize(chroms, use_na_sentinel=False)
        names = list(uniques)
        # other values (numbers, missing values) may be equal with different strings: by value
        if all(isinstance(name, str) for name in names):
            return codes, _numpy.asarray(names, dtype=str)
    codes, uniques = _pandas.factorize(_numpy.asarray(chroms, dtype=object).astype(str))
    return codes, _numpy.asarray(uniques, dtype=str)


def _chrom_sort_keys(chroms: Any) -> tuple[_numpy.ndarray, _numpy.ndarray]:
    """The keys that order chromosome names as misha orders them, for ``numpy.lexsort``
    (the primary key last): the chrom id, and the name for names the database does not
    know, which come after all its chromosomes. An alias (such as "1" for chr1) has its
    chromosome's id. In a per-chromosome database the ids follow R's collation of the
    names, not the order of the strings (chr1_KI270706v1_random sorts before chr10)."""
    codes, uniques = _chrom_codes(chroms)
    ids: _numpy.ndarray = _numpy.full(len(uniques), -1, dtype=_numpy.intp)
    if _GROOT is not None and len(uniques):
        ids = _numpy.asarray(_pymisha.pm_chrom_ids(uniques.tolist()), dtype=_numpy.intp)
    unknown = ids < 0
    name_rank = _numpy.zeros(len(uniques), dtype=_numpy.intp)
    order = _numpy.argsort(uniques[unknown], kind="stable")
    name_rank[_numpy.flatnonzero(unknown)[order]] = _numpy.arange(1, len(order) + 1)
    rank = _numpy.where(unknown, _numpy.iinfo(_numpy.intp).max, ids)
    return name_rank[codes], rank[codes]


def _chrom_sizes_names_at(root: Any) -> list[str]:
    """The chromosome names of chrom_sizes.txt in the database at root, as written."""
    with open(_os.path.join(str(root), "chrom_sizes.txt"), encoding="utf-8") as fh:
        return [line.split()[0] for line in fh if line.strip()]


def _gdb_check_genome_idx(groot: str, names: list[str] | None = None,
                          sizes: list[int] | None = None) -> None:
    """R misha's ``.gdb.check_genome_idx``: raises where gsetroot stops for the
    database's seq/genome.idx, and warns as it warns (``pm_gdb_check_genome_idx``)."""
    warning = _pymisha.pm_gdb_check_genome_idx(str(groot), names, sizes)
    if warning:
        _warnings.warn(warning, stacklevel=user_stacklevel())


def _has_own_sequence(groot: str, first_chrom: str) -> bool:
    """Whether the seq/ of the database at groot holds sequence: genome.idx and
    genome.seq, or the first chromosome's .seq file, with or without "chr"."""
    seq_dir = _os.path.join(groot, "seq")
    if all(_os.path.exists(_os.path.join(seq_dir, f)) for f in ("genome.idx", "genome.seq")):
        return True
    stripped = first_chrom[3:] if first_chrom.startswith("chr") else first_chrom
    return any(_os.path.exists(_os.path.join(seq_dir, f"{name}.seq"))
               for name in (first_chrom, f"chr{first_chrom}", stripped))


def _gdb_chrom_names_at(groot: str, from_disk: bool = False) -> list[str]:
    """R misha's ``.gdb.chrom_names_at``: the chromosome names of the database at
    groot by chrom id, as gdb_init gives them. An indexed track of the database is
    keyed by these ids. The loaded database and its loaded datasets take the session's
    order (a dataset loaded with an order of its own keeps it, ``_GDATASET_CHROMS``),
    unless ``from_disk``; any other database is read from disk without loading it, and
    one whose seq/ holds no sequence, so that its order cannot be told, is an error."""
    real = _os.path.realpath(str(groot))
    if not from_disk and _GROOT is not None:
        loaded = [_GROOT] + list(_GDATASETS)
        if real in {_os.path.realpath(p) for p in loaded}:
            own = _GDATASET_CHROMS.get(real)
            if own is not None:
                return list(own)
            return [str(c) for c in _pymisha.pm_intervals_all()[1]]
    cs = _os.path.join(str(groot), "chrom_sizes.txt")
    if not _os.path.exists(cs):
        raise ValueError(f"chrom_sizes.txt missing in {groot}")
    names, sizes, file_names, per_chromosome = _pymisha.pm_gdb_chrom_order(str(groot))
    # Names mostly without the "chr" prefix are sorted in a per-chromosome database and
    # kept in chrom_sizes.txt order in an indexed one; a seq/ with no sequence cannot tell
    # which. (file_names is by chrom id; chrom_sizes.txt's first name is the one probed.)
    with open(cs, encoding="utf-8") as fh:
        first = next((line.split()[0] for line in fh if line.strip()), None)
    if (not per_chromosome and file_names and first is not None
            and not _has_own_sequence(str(groot), first)
            and sum(not n.startswith("chr") for n in file_names) >= 0.8 * len(file_names)):
        raise ValueError(
            f"The chromosome order of {groot} cannot be told: its chrom_sizes.txt names lack "
            "the \"chr\" prefix, so its indexed tracks are keyed by the sorted names if it is a "
            "per-chromosome database and by the chrom_sizes.txt order if it is indexed, and its "
            "seq/ has no sequence to show which (as in a copy of a database's tracks without its "
            "seq/). Put back its seq/ (a link to the original database's seq/ will do), or load "
            "it with gdataset_load() as a dataset of its database."
        )
    # as gdb_init checks it: an indexed seq/ linked to a database converted since gives the
    # order of chrom_sizes.txt, not of the index its tracks would be read with
    _gdb_check_genome_idx(str(groot), list(names), list(sizes))
    return list(names)


def _refuse_dataset_order(what: str, name: str, db_root: str | None) -> None:
    """Stops writing a track or interval set of a dataset loaded with an order of its own
    (``_GDATASET_CHROMS``) in the indexed format, keyed by the session's chrom ids, as R's
    gtrack.convert_to_indexed and gintervals.convert_to_indexed do."""
    if db_root and _os.path.realpath(db_root) in _GDATASET_CHROMS:
        raise ValueError(
            f"{what} {name} is in a dataset that numbers the chromosomes differently from the "
            "working database, so it cannot be written in the indexed format in this session; "
            "load that database with gsetroot() to do it there."
        )


def _sort_by_chrom(df: _pandas.DataFrame, by: list[str]) -> _pandas.DataFrame:
    """df sorted (stably) by the columns ``by``, a chromosome column as misha orders
    chromosomes (``_chrom_sort_keys``)."""
    if len(df) < 2:
        return df.reset_index(drop=True)
    keys: list[Any] = []
    for col in reversed(by):
        if col in _CHROM_COLS:
            keys += list(_chrom_sort_keys(df[col]))
        else:
            keys.append(df[col].to_numpy())
    return df.iloc[_numpy.lexsort(keys)].reset_index(drop=True)


def _intersect_scope_with_iterator(scope, iterator_intervals):
    """Intersect scope intervals with iterator intervals.

    Both inputs are DataFrames with chrom/start/end columns.  The iterator
    intervals are first sorted and unified (overlapping intervals merged).
    A vectorized per-chromosome sweep then computes all pairwise
    intersections between scope and unified-iterator intervals.

    Returns
    -------
    tuple of (DataFrame, numpy.ndarray)
        - result_df : DataFrame with chrom/start/end of each intersection
        - id_map : 1-D int array, one entry per result row, holding the
          1-based index of the originating scope interval.
    """
    return _intersect_scope_with_merged_iterator(scope, iterator_intervals)[:2]


def _name_sort_keys(codes: _numpy.ndarray, names: _numpy.ndarray) -> tuple[_numpy.ndarray, _numpy.ndarray]:
    """_chrom_sort_keys of the names names[codes], from the keys of the names."""
    name_rank, rank = _chrom_sort_keys(names)
    return name_rank[codes], rank[codes]


def _intersect_scope_with_merged_iterator(scope, iterator_intervals):
    """_intersect_scope_with_iterator, and whether intervals of the iterator overlapped and were
    merged into one. A chromosome is handled as the index of its name (_chrom_codes), not as a
    string per row."""
    def empty():
        return (_pandas.DataFrame({"chrom": _pandas.Series([], dtype=str),
                                   "start": _pandas.Series([], dtype=int),
                                   "end": _pandas.Series([], dtype=int)}), _numpy.array([], dtype=int))

    if len(scope) == 0 or len(iterator_intervals) == 0:
        return *empty(), False

    # --- iterator: sort by (chrom, start), merge overlapping within chrom ---
    itr_codes, itr_names = _chrom_codes(iterator_intervals["chrom"])
    itr_starts = iterator_intervals["start"].to_numpy(dtype=_numpy.int64, copy=False)
    itr_ends = iterator_intervals["end"].to_numpy(dtype=_numpy.int64, copy=False)
    # misha's order: by chrom id, not by the name (see _chrom_sort_keys)
    itr_order = _numpy.lexsort((itr_starts, *_name_sort_keys(itr_codes, itr_names)))
    itr_codes = itr_codes[itr_order]
    itr_starts = itr_starts[itr_order]
    itr_ends = itr_ends[itr_order]

    n_iter = len(itr_codes)
    # Per-chrom running max of end (reset on chrom boundary) - vectorized
    # per slice via np.maximum.accumulate.
    chrom_boundary = _numpy.empty(n_iter, dtype=bool)
    chrom_boundary[0] = True
    if n_iter > 1:
        chrom_boundary[1:] = itr_codes[1:] != itr_codes[:-1]
    chrom_start_idx = _numpy.flatnonzero(chrom_boundary)
    chrom_end_idx = _numpy.r_[chrom_start_idx[1:], n_iter]

    running_max_end = _numpy.empty(n_iter, dtype=_numpy.int64)
    for s, e in zip(chrom_start_idx, chrom_end_idx, strict=False):
        running_max_end[s:e] = _numpy.maximum.accumulate(itr_ends[s:e])

    new_group = _numpy.empty(n_iter, dtype=bool)
    new_group[0] = True
    if n_iter > 1:
        new_group[1:] = chrom_boundary[1:] | (itr_starts[1:] >= running_max_end[:-1])

    group_id = _numpy.cumsum(new_group) - 1
    n_groups = int(group_id[-1] + 1)
    merged = n_groups < n_iter
    merged_codes = itr_codes[new_group]
    merged_starts = itr_starts[new_group]
    if merged:
        merged_ends = _numpy.zeros(n_groups, dtype=_numpy.int64)
        _numpy.maximum.at(merged_ends, group_id, itr_ends)
    else:
        merged_ends = _numpy.maximum(itr_ends, 0)   # a group an interval

    # --- scope: sort by (chrom, start), keep original 1-based ids ---
    sc_codes, sc_names = _chrom_codes(scope["chrom"])
    sc_starts = scope["start"].to_numpy(dtype=_numpy.int64, copy=False)
    sc_ends = scope["end"].to_numpy(dtype=_numpy.int64, copy=False)
    sc_order = _numpy.lexsort((sc_starts, *_name_sort_keys(sc_codes, sc_names)))
    sc_codes_sorted = sc_codes[sc_order]
    sc_starts_sorted = sc_starts[sc_order]
    sc_ends_sorted = sc_ends[sc_order]
    sc_orig_ids = sc_order.astype(_numpy.int64, copy=False) + 1

    # Per-chrom processing - all ops inside each chrom are vectorized.
    merged_chrom_boundary = _numpy.empty(n_groups, dtype=bool)
    merged_chrom_boundary[0] = True
    if n_groups > 1:
        merged_chrom_boundary[1:] = merged_codes[1:] != merged_codes[:-1]
    merged_chrom_starts = _numpy.flatnonzero(merged_chrom_boundary)
    merged_chrom_ends = _numpy.r_[merged_chrom_starts[1:], n_groups]
    iter_chrom_map = {
        str(itr_names[merged_codes[s]]): (int(s), int(e))
        for s, e in zip(merged_chrom_starts, merged_chrom_ends, strict=False)
    }

    sc_chrom_boundary = _numpy.empty(len(sc_codes_sorted), dtype=bool)
    sc_chrom_boundary[0] = True
    if len(sc_codes_sorted) > 1:
        sc_chrom_boundary[1:] = sc_codes_sorted[1:] != sc_codes_sorted[:-1]
    sc_chrom_starts = _numpy.flatnonzero(sc_chrom_boundary)
    sc_chrom_ends = _numpy.r_[sc_chrom_starts[1:], len(sc_codes_sorted)]

    overlaps = []   # of each chromosome: its name, its rows of the scope and the iterator's rows each overlaps
    for sc_s, sc_e in zip(sc_chrom_starts, sc_chrom_ends, strict=False):
        chrom = str(sc_names[sc_codes_sorted[sc_s]])
        rng = iter_chrom_map.get(chrom)
        if rng is None:
            continue
        it_lo, it_hi = rng
        it_s = merged_starts[it_lo:it_hi]
        it_e = merged_ends[it_lo:it_hi]
        # For each scope[i], iter range [lo[i], hi[i]) of merged iter that overlap.
        # lo[i] = first j with it_e[j] > the scope's start
        # hi[i] = first j with it_s[j] >= the scope's end
        lo = _numpy.searchsorted(it_e, sc_starts_sorted[sc_s:sc_e], side='right')
        hi = _numpy.searchsorted(it_s, sc_ends_sorted[sc_s:sc_e], side='left')
        sizes = _numpy.maximum(hi - lo, 0)
        total = int(sizes.sum())
        if total:
            overlaps.append((chrom, slice(sc_s, sc_e), it_s, it_e, lo, sizes, total))

    # The rows, which overlapping scope intervals make more than those of the scope and the iterator:
    # measured 213 to 220 bytes each at 2M and 6M rows of gextract, in one process
    _check_memory("an iterator of intervals", sum(o[-1] for o in overlaps), 220, "intervals")

    out_names = []      # the chromosome of each part
    out_codes_parts = []
    out_starts_parts = []
    out_ends_parts = []
    out_ids_parts = []

    for chrom, sc_rows, it_s, it_e, lo, sizes, total in overlaps:
        sc_s_arr = sc_starts_sorted[sc_rows]
        sc_e_arr = sc_ends_sorted[sc_rows]
        sc_ids_arr = sc_orig_ids[sc_rows]
        if total == len(sizes) and bool((sizes == 1).all()):
            # each scope interval meets one interval of the iterator, as when they are the same
            sc_rep_idx = None
            iter_idx = lo
            sc_s_rep, sc_e_rep = sc_s_arr, sc_e_arr
        else:
            sc_rep_idx = _numpy.repeat(_numpy.arange(len(sc_s_arr)), sizes)
            offsets = _numpy.repeat(lo, sizes)
            cum_sizes = _numpy.r_[0, _numpy.cumsum(sizes[:-1])]
            within_group = _numpy.arange(total) - _numpy.repeat(cum_sizes, sizes)
            iter_idx = offsets + within_group
            sc_s_rep = sc_s_arr[sc_rep_idx]
            sc_e_rep = sc_e_arr[sc_rep_idx]

        ov_s = _numpy.maximum(sc_s_rep, it_s[iter_idx])
        ov_e = _numpy.minimum(sc_e_rep, it_e[iter_idx])
        valid = ov_s < ov_e
        if not valid.any():
            continue

        n_valid = int(valid.sum())
        out_codes_parts.append(_numpy.full(n_valid, len(out_names), dtype=_numpy.int32))
        out_names.append(chrom)
        if n_valid == len(valid):
            out_starts_parts.append(ov_s)
            out_ends_parts.append(ov_e)
            out_ids_parts.append(sc_ids_arr if sc_rep_idx is None else sc_ids_arr[sc_rep_idx])
        else:
            out_starts_parts.append(ov_s[valid])
            out_ends_parts.append(ov_e[valid])
            out_ids_parts.append((sc_ids_arr if sc_rep_idx is None else sc_ids_arr[sc_rep_idx])[valid])

    if not out_codes_parts:
        return *empty(), merged

    out_starts = _numpy.concatenate(out_starts_parts)
    out_ends = _numpy.concatenate(out_ends_parts)
    out_ids = _numpy.concatenate(out_ids_parts)

    # the chrom column pandas makes of a str object per row
    result_df = _pandas.DataFrame({
        "chrom": _names_column(_numpy.array(out_names, dtype=object), _numpy.concatenate(out_codes_parts)),
        "start": out_starts,
        "end": out_ends,
    }, copy=False)
    return result_df, out_ids, merged


def _canonic_scope(intervals):
    """Sort and merge a 1D scope, its chromosomes named as the database names them (an alias
    such as "1" for chr1 replaced, so that rows labelled with both merge).

    Same semantics as misha's ``GIntervals::unify_overlaps(true)``: overlapping
    AND touching intervals merge. Only ``chrom``/``start``/``end`` survive - a
    scope is a coordinate mask, and any extra column would be ambiguous once two
    rows become one. The strand column is checked first, as R reads every intervals argument.
    """
    _check_intervals_strand(intervals)
    df = _sort_by_chrom(_with_canonical_chroms(intervals[["chrom", "start", "end"]]), ["chrom", "start", "end"])
    out = []
    for chrom, grp in df.groupby("chrom", sort=False):
        cur_start, cur_end = None, None
        for start, end in zip(grp["start"].to_numpy(), grp["end"].to_numpy(), strict=True):
            if cur_end is not None and start <= cur_end:
                if end > cur_end:
                    cur_end = end
                continue
            if cur_end is not None:
                out.append((chrom, cur_start, cur_end))
            cur_start, cur_end = start, end
        if cur_end is not None:
            out.append((chrom, cur_start, cur_end))
    return _pandas.DataFrame(out, columns=["chrom", "start", "end"]).astype(
        {"start": intervals["start"].dtype, "end": intervals["end"].dtype}
    )


def _warn_overlapping_iterator(iterator, rows):
    """Warn when overlapping iterator intervals were merged into a returned row
    (R misha's warn_merged_iterator, TrackExpressionScanner.cpp).

    *rows* are the rows actually scanned: the scope cut by the merged iterator
    blocks. As in R, a merge is reported only when the caller can see it: a row
    no single iterator interval contains (two intervals became one row), or an
    interval the scope reaches that contains no row (swallowed by a bigger one).
    So iterator=ivs with intervals=ivs, where the scope clips every row back to
    its interval, stays silent, and exact duplicates do too.
    """
    if len(iterator) < 2 or len(rows) == 0:
        return
    itr = iterator[["chrom", "start", "end"]]
    # The iterator's intervals of each chromosome, in the order of the groupby (its groups' order,
    # each group's rows in their order), and the positions of each chromosome's rows: one pass
    # over each frame, not a filter of the whole frame per chromosome
    itr_groups = itr.groupby("chrom", sort=False, observed=True)
    codes = itr_groups.ngroup().to_numpy()
    order = _numpy.argsort(codes, kind="stable")
    bounds = _numpy.searchsorted(codes[order], _numpy.arange(itr_groups.ngroups + 1))
    itr_chroms = itr["chrom"].to_numpy()[order]
    itr_starts = itr["start"].to_numpy(_numpy.int64)[order]
    itr_ends = itr["end"].to_numpy(_numpy.int64)[order]
    row_positions = rows.groupby("chrom", sort=False, observed=True).indices
    row_starts = rows["start"].to_numpy(_numpy.int64)
    row_ends = rows["end"].to_numpy(_numpy.int64)
    n_blocks = 0
    found = None  # (row, block chrom, block rows)
    for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
        chrom = itr_chroms[lo]
        s = itr_starts[lo:hi]
        e = itr_ends[lo:hi]
        o = _numpy.lexsort((e, s))
        s, e = s[o], e[o]
        pmax = _numpy.maximum.accumulate(e)
        n_blocks += 1 + int(_numpy.sum(s[1:] >= pmax[:-1]))  # touching intervals stay apart
        if found is not None:
            continue
        r = row_positions.get(chrom)
        if r is None or len(r) == 0:
            continue
        rs = row_starts[r]
        re_ = row_ends[r]
        ro = _numpy.argsort(rs, kind="stable")
        rs, re_ = rs[ro], re_[ro]
        # (a) a row no single interval contains
        k = _numpy.searchsorted(s, rs, side="right") - 1
        covered = (k >= 0) & (pmax[_numpy.maximum(k, 0)] >= re_)
        if not covered.all():
            j = int(_numpy.flatnonzero(~covered)[0])
            found = (chrom, int(rs[j]), int(re_[j]))
            continue
        # (b) an interval the scope reaches (it overlaps a row) that contains no row
        rmax = _numpy.maximum.accumulate(re_)
        rmin_suffix = _numpy.minimum.accumulate(re_[::-1])[::-1]
        before = _numpy.searchsorted(rs, e, side="left") - 1
        reached = (before >= 0) & (rmax[_numpy.maximum(before, 0)] > s)
        first = _numpy.searchsorted(rs, s, side="left")
        verbatim = (first < len(rs)) & (rmin_suffix[_numpy.minimum(first, len(rs) - 1)] <= e)
        bad = _numpy.flatnonzero(reached & ~verbatim)
        if bad.size:
            i = int(bad[0])
            # the row that swallowed it: the first one it overlaps
            j = int(_numpy.flatnonzero((rs < e[i]) & (re_ > s[i]))[0])
            found = (chrom, int(rs[j]), int(re_[j]))

    if found is None:
        return
    chrom, r0, r1 = found
    g = itr[itr["chrom"] == chrom]
    s = g["start"].to_numpy(_numpy.int64)
    e = g["end"].to_numpy(_numpy.int64)
    o = _numpy.lexsort((e, s))
    s, e = s[o], e[o]
    # the first overlapping pair among the intervals that reach the row
    pair = None
    imax = None
    for i in _numpy.flatnonzero((s < r1) & (e > r0)):
        if imax is not None and s[i] < e[imax]:
            pair = (imax, i)
            break
        if imax is None or e[i] > e[imax]:
            imax = i
    if pair is None:
        return
    a, b = pair
    _warnings.warn(
        f"Overlapping intervals were used as an iterator: {len(itr)} intervals "
        f"were merged into {n_blocks} non-overlapping "
        f"block{'' if n_blocks == 1 else 's'}. For example {chrom} {s[a]}-{e[a]} and "
        f"{chrom} {s[b]}-{e[b]} are reported as a single row {chrom} {r0}-{r1}, so the "
        f"results do not correspond one-to-one to the iterator intervals. To get one value "
        f"per interval, call gextract() with the same intervals as the scope (its "
        f"'intervals' argument) and map the rows back with the intervalID column.",
        stacklevel=4,
    )


def _verify_iterator_dim(intervals, iterator_is_2d):
    """Refuse an iterator whose dimension is not that of the intervals, with
    R misha's messages (TrackExprScanner::verify_1d_iter / verify_2d_iter).
    Empty intervals are not checked, as in R."""
    if not isinstance(intervals, _pandas.DataFrame) or len(intervals) == 0:
        return
    intervals_are_2d = "chrom1" in intervals.columns
    if iterator_is_2d and not intervals_are_2d:
        raise ValueError("2D iterator is used along with 1D intervals")
    if not iterator_is_2d and intervals_are_2d:
        raise ValueError("1D iterator is used along with 2D intervals")


def _refuse_unsupported_2d_iterator(exprs, intervals, iterator):
    """gintervals_quantiles and gintervals_mapply take, of the 2D iterators,
    only a rectangle size: R refuses a 2D track, 2D intervals or a cartesian
    grid (GenomeTrackQuantiles.cpp, GenomeTrackApply.cpp), after checking
    that the iterator and the intervals have the same dimension."""
    from .expr import _expr_is_2d

    if not isinstance(intervals, _pandas.DataFrame) or len(intervals) == 0:
        return
    iterator_is_2d = _expr_is_2d(exprs, iterator)
    _verify_iterator_dim(intervals, iterator_is_2d)
    if iterator_is_2d and not (isinstance(iterator, (tuple, list)) and len(iterator) == 2):
        raise ValueError("The type of iterator is currently not supported by the function")


class _ScopeIterator(int):
    """The type of _SCOPE_ITERATOR."""


# The iterator of a scope that already is the iterator intervals, such as the intersection of a
# DataFrame iterator with the scope: each of its intervals as it is. The C++ side takes it as -1.
# pymisha passes it to its own functions; a -1 of a user is a bin size, refused by _check_bin_size.
_SCOPE_ITERATOR = _ScopeIterator(-1)


def _check_bin_size(iterator) -> None:
    """R's error for a bin size iterator below 1 (as an integer) or not finite; an iterator of
    another type is let through."""
    if isinstance(iterator, (bool, _numpy.bool_, _ScopeIterator)) or not isinstance(
            iterator, (int, float, _numpy.integer, _numpy.floating)):
        return
    if not _numpy.isfinite(iterator) or int(iterator) <= 0:
        size = int(iterator) if _numpy.isfinite(iterator) else iterator
        raise _pymisha.error(f"Bin size of a fixed bin iterator ({size}) must be positive")


def _check_iterator_intervals(iterator: _pandas.DataFrame) -> None:
    """R's errors for the intervals of a 1D DataFrame iterator (its chromosomes named by the
    database), checked as R's IntervalConverter checks them, the first bad row first: an
    unknown chromosome, start below 0, start not below end, end past the chromosome."""
    from .intervals import _add_alias_sizes, _chrom_sizes_for_2d_verify

    sizes = _chrom_sizes_for_2d_verify()
    if sizes is None or len(iterator) == 0:
        return
    # the size of each name once, not of each row
    codes, uniques = _pandas.factorize(iterator["chrom"], use_na_sentinel=False)
    unique_names = [str(name) for name in uniques]
    unique_sizes = _numpy.array([sizes.get(name, _numpy.nan) for name in unique_names], dtype=float)
    if _numpy.isnan(unique_sizes).any() and _add_alias_sizes(
            sizes, [name for name, size in zip(unique_names, unique_sizes, strict=True) if _numpy.isnan(size)]):
        unique_sizes = _numpy.array([sizes.get(name, _numpy.nan) for name in unique_names], dtype=float)
    size = unique_sizes[codes]
    s = _pandas.to_numeric(iterator["start"], errors="coerce").to_numpy(dtype=float)
    e = _pandas.to_numeric(iterator["end"], errors="coerce").to_numpy(dtype=float)
    unknown = _numpy.isnan(size)
    with _numpy.errstate(invalid="ignore"):
        neg = ~unknown & (s < 0)
        inverted = ~unknown & ~neg & (s >= e)
        past = ~unknown & ~neg & ~inverted & (e > size)
    bad = unknown | neg | inverted | past
    if not bad.any():
        return
    i = int(_numpy.argmax(bad))
    if unknown[i]:
        raise _pymisha.error(f'Chromosome "{unique_names[codes[i]]}" does not exist')
    where = f"Interval ({unique_names[codes[i]]}, {int(s[i])}, {int(e[i])}): "
    if neg[i]:
        raise _pymisha.error(where + "start coordinate must be greater or equal than zero")
    if inverted[i]:
        raise _pymisha.error(where + "start coordinate must be lesser than end coordinate. misha uses 0-based, "
                             "half-open [start, end) coordinates; if your input is 1-based (GFF/GTF/VCF), "
                             "subtract 1 from start.")
    raise _pymisha.error(where + "end coordinate exceeds chromosome boundaries")


def _preprocess_intervals_iterator(intervals, iterator, canonic_scope=False):
    """Handle DataFrame-as-iterator by intersecting with scope intervals.

    Parameters
    ----------
    intervals : DataFrame
        Scope intervals (chrom/start/end).
    iterator : any
        The iterator parameter. If a DataFrame with chrom/start/end columns,
        it is treated as an intervals-based iterator.

    Returns
    -------
    tuple of (DataFrame, iterator, id_map_or_None)
        - new_intervals : DataFrame to pass to C++ (intersected intervals
          when iterator was a DataFrame, otherwise original intervals)
        - new_iterator : iterator to pass to C++ (_SCOPE_ITERATOR when iterator
          was a DataFrame, otherwise the original iterator)
        - id_map : numpy int array mapping sequential 1-based index back to
          original scope intervalID (1-based), or None if iterator was not
          a DataFrame
    """
    if isinstance(iterator, str):
        # Resolve 1D interval set names to DataFrames (like R misha's .giterator).
        # 2D interval sets are left as strings for downstream 2D handling.
        from .intervals import gintervals_exists, gintervals_load

        if gintervals_exists(iterator):
            loaded = gintervals_load(iterator)
            if isinstance(loaded, _pandas.DataFrame) and "chrom1" in loaded.columns:
                # 2D interval set — leave as string for 2D iterator path
                _verify_iterator_dim(intervals, True)
                return intervals, iterator, None
            iterator = loaded
        else:
            # Maybe a track name used as the iterator (R parity): a 1D dense
            # track iterates over its fixed bins, a 1D sparse/array track over
            # its own intervals. 2D tracks are left as a string for the 2D
            # iterator path downstream.
            from .tracks import _track_core_info, gtrack_exists

            if gtrack_exists(iterator):
                info = _track_core_info(iterator, brief=True)
                track_is_2d = int(info.get("dimensions", 1) or 1) == 2
                _verify_iterator_dim(intervals, track_is_2d)
                if track_is_2d:
                    return intervals, iterator, None  # 2D track iterator path
                bin_size = info.get("bin_size") or info.get("bin.size")
                if bin_size is not None:
                    # Dense track -> iterate over its fixed bins.
                    return intervals, int(float(bin_size)), None
                # Sparse / array track -> iterate over its own intervals.
                from .extract import gextract

                # Over the merged scope, as the C++ scans it: a track interval that
                # spans two touching scope intervals is one iterator interval.
                scan_scope = _canonic_scope(intervals) if canonic_scope and len(intervals) > 1 else intervals
                with _no_max_data_size():   # the iterator's intervals, not a result
                    track_iv = gextract(iterator, scan_scope)
                if track_iv is None or len(track_iv) == 0:
                    empty = _pandas.DataFrame(
                        {"chrom": _pandas.Series([], dtype=str),
                         "start": _pandas.Series([], dtype=int),
                         "end": _pandas.Series([], dtype=int)})
                    return empty, _SCOPE_ITERATOR, _numpy.array([], dtype=int)
                iterator = track_iv[["chrom", "start", "end"]]
            else:
                # Not an interval set or track — let downstream handle it.
                return intervals, iterator, None

    if not isinstance(iterator, _pandas.DataFrame):
        from ._iterator_policy import CartesianGridSpec

        if isinstance(iterator, CartesianGridSpec) or (
            isinstance(iterator, (tuple, list)) and len(iterator) == 2
        ):
            _verify_iterator_dim(intervals, True)  # a rectangle size or a cartesian grid
        elif isinstance(iterator, (bool, _numpy.bool_)):
            raise _pymisha.error("Invalid format of intervals argument")   # R's error for TRUE/FALSE
        elif isinstance(iterator, (int, float, _numpy.integer, _numpy.floating)):
            _check_bin_size(iterator)
            _verify_iterator_dim(intervals, False)  # a bin size
        return intervals, iterator, None

    # 2D iterator DataFrame: leave for the 2D extraction path to handle.
    _verify_iterator_dim(intervals, "chrom1" in iterator.columns)
    if "chrom1" in iterator.columns:
        return intervals, iterator, None
    _check_intervals_strand(iterator)   # read as intervals, as R reads them


    if len(iterator) == 0 or len(intervals) == 0:
        empty = _pandas.DataFrame({"chrom": _pandas.Series([], dtype=str),
                                    "start": _pandas.Series([], dtype=int),
                                    "end": _pandas.Series([], dtype=int)})
        return empty, _SCOPE_ITERATOR, _numpy.array([], dtype=int)

    required = {"chrom", "start", "end"}
    if not required.issubset(iterator.columns):
        raise ValueError(
            "DataFrame iterator must have 'chrom', 'start', 'end' columns"
        )

    # The intersection matches the chromosomes by name: name both by the
    # database's names, as misha does (an alias such as "1" for chr1 is accepted).
    # measured, the call that takes the iterator included: 257 to 290 bytes an interval at 2M to 9M,
    # and 125 for an interval of the scope
    _check_memory("an iterator of intervals", len(iterator) + len(intervals) * 125 // 290, 290, "intervals")
    iterator = _with_canonical_chroms(iterator)
    _check_iterator_intervals(iterator)
    if isinstance(intervals, _pandas.DataFrame) and "chrom" in intervals.columns:
        intervals = _with_canonical_chroms(intervals)

    # Canonicalise the SCOPE before intersecting, never the iterator. The C++
    # entry points skip their own unify when they receive the intersection
    # (iterator_policy == -1), because by then these are bins, not a scope -
    # so this is the only place an overlapping scope gets merged on this path.
    # R parity: an overlapping or duplicated scope with a two-bin touching
    # iterator gives 2 in misha, exactly as a canonical scope does.
    #
    # Merged here in pandas rather than by gintervals_canonic(), which round-trips
    # through the C++ chromkey.
    # Opt-in, because it is only correct for the aggregating callers. misha
    # canonicalises the scope in gsummary/gquantiles/gcor/gscreen/gsample/
    # gsegment/gwilcox/gpartition/gdist/giterator.intervals and NOT in gextract,
    # gintervals.summary or gintervals.quantiles, whose output is per scope
    # interval - merging there would drop rows the caller asked for. gextract
    # shares this preprocessing, so defaulting to True silently changed it: a
    # duplicated scope returned 2 rows where misha returns 4.
    if canonic_scope and len(intervals) > 1:
        intervals = _canonic_scope(intervals)

    new_intervals, id_map, merged = _intersect_scope_with_merged_iterator(intervals, iterator)
    if merged:  # (the warning names two overlapping intervals of the iterator)
        _warn_overlapping_iterator(iterator, new_intervals)
    if len(new_intervals) == 0:
        empty = _pandas.DataFrame({"chrom": _pandas.Series([], dtype=str),
                                    "start": _pandas.Series([], dtype=int),
                                    "end": _pandas.Series([], dtype=int)})
        return empty, _SCOPE_ITERATOR, _numpy.array([], dtype=int)
    return new_intervals, _SCOPE_ITERATOR, id_map


@_contextlib.contextmanager
def _config_no_mt(id_map, keep=False):
    """Context manager that disables C++ multitasking when id_map is set.

    When a DataFrame iterator was preprocessed into a small set of
    intersected intervals, the C++ fork multitasking overhead
    dominates the actual work.  The C++ side reads multitasking
    through ``_config_multitasking``, which returns False for the calls
    of this thread while this is active; CONFIG is not changed.

    ``keep=True`` leaves multitasking enabled: the caller has already
    established that the workload is big enough to fork (the
    track-parallel gextract path).  Without this escape hatch a
    DataFrame iterator forced *every* extraction serial, which on cold
    NFS costs ~25x on many-track scans - one process servicing page
    faults where R misha forks one kid per expression group.
    """
    if id_map is None or keep:
        yield CONFIG
        return
    st = _no_mt_state
    st.depth = getattr(st, "depth", 0) + 1
    try:
        yield CONFIG
    finally:
        st.depth -= 1


def _remap_interval_ids(df, id_map):
    """Remap intervalID column using id_map from _preprocess_intervals_iterator.

    Parameters
    ----------
    df : DataFrame or None
        Result DataFrame that may contain an 'intervalID' column.
    id_map : numpy.ndarray or None
        Mapping array from _preprocess_intervals_iterator.
    """
    if id_map is None or df is None or not isinstance(df, _pandas.DataFrame):
        return df
    if "intervalID" not in df.columns or len(id_map) == 0:
        return df
    ids = df["intervalID"].to_numpy()
    # ids are 1-based sequential indices into the intersected intervals
    # id_map holds the original scope 1-based intervalID for each
    valid = (ids >= 1) & (ids <= len(id_map))
    if valid.all():
        new_ids = _numpy.asarray(id_map)[ids - 1].astype(ids.dtype, copy=False)
    else:
        new_ids = _numpy.zeros_like(ids)
        new_ids[valid] = id_map[ids[valid] - 1]
    # a frame of its own that shares the other columns: only intervalID is replaced
    df = df.copy(deep=False)
    df["intervalID"] = new_ids
    return df


def _object_chroms(df, as_strings=False):
    """df (pm_iterate's) with its categorical chrom column as one str object per chromosome
    in an object column, which .to_numpy() and the C++ readers take as they are; with
    as_strings, as a column of the type pandas gives strings (what a str per row gave)."""
    if df is None or not isinstance(df["chrom"].dtype, _pandas.CategoricalDtype):
        return df
    cat = df["chrom"].cat
    names = cat.categories.to_numpy(dtype=object)[cat.codes.to_numpy()]
    df["chrom"] = _pandas.Series(names, index=df.index) if as_strings else \
        _pandas.Series(names, index=df.index, dtype=object)
    return df


@_contextlib.contextmanager
def _no_max_data_size():
    """Lift CONFIG['max_data_size'] for an internal read: it limits results, not working sets.
    The limit is lifted for the calls of this thread only (_config_limit, which the C++ side reads
    it with); CONFIG is not changed."""
    st = _no_max_data_size_state
    st.depth = getattr(st, "depth", 0) + 1
    try:
        yield
    finally:
        st.depth -= 1


def _config_eval_buf_size() -> int | None:
    """The number of iterator intervals the C++ scans of this thread evaluate at a time in place of
    CONFIG['eval_buf_size'] (inside an _eval_buf_size block), None for CONFIG's. The C++ side
    reads it (PyMisha::load_options)."""
    return vars(_eval_buf_state).get("size")


@_contextlib.contextmanager
def _eval_buf_size(size: int | None) -> Any:
    """The C++ scans of this thread evaluate their expressions *size* iterator intervals at a time
    (None: as CONFIG['eval_buf_size'] says); CONFIG is not changed. Python evaluates an expression
    once per buffer, so a larger buffer costs less per interval. Only for expressions whose value
    for an interval does not depend on the other intervals of its buffer."""
    st = _eval_buf_state
    old = getattr(st, "size", None)
    st.size = old if size is None else size
    try:
        yield
    finally:
        st.size = old


def _check_kwargs(func: str, kwargs: dict, allowed: tuple[str, ...]) -> None:
    """A TypeError for a keyword argument of *func* not in *allowed*, as Python's own."""
    for k in kwargs:
        if k not in allowed:
            raise TypeError(f"{func}() got an unexpected keyword argument '{k}'")


def _check_result_size(n, name="Result", unit="records", reached=True):
    """The C++ error for a result of n records over CONFIG['max_data_size']. reached: n is the
    number reached so far, and the error, as the C++ one, gives one more than the limit."""
    limit = _config_limit("max_data_size")
    if n > limit:
        _pymisha.pm_verify_max_data_size(limit + 1 if reached else n, name, unit)


def _check_memory(func, n, record_bytes, unit="rows", chroms=True):
    """Under a memory limit of the job, the error of a result of *func* of n records that does not fit
    in CONFIG['max_mem_usage'] with what the session already holds (PyMisha::set_record_bytes).
    record_bytes: what a record adds to that at the peak of the rest of the call, as measured
    in a job; chroms: a record has chromosome names. Not lifted by _no_max_data_size: a working
    set takes memory too."""
    if _memory_limit():
        _pymisha.pm_verify_memory(func, max(int(n), 0), max(int(record_bytes), 1), unit, chroms)


def _check_concat(func, dfs):
    """_check_memory for the concatenation of data frames, which holds them all twice."""
    if _memory_limit():
        n = sum(len(df) for df in dfs)
        size = sum(int(df.memory_usage(index=False).sum()) for df in dfs)
        _check_memory(func, n, size // max(n, 1), chroms=False)


def _memory_rows(rows, record_bytes, share=1.0):
    """*rows*, the records a step of a call that works in steps takes at a time, or as many records of
    record_bytes bytes as *share* of the memory left under the job's memory limit holds, if that
    is fewer; at least 1."""
    budget = _pymisha.pm_memory_budget() if _memory_limit() else 0
    return max(1, min(rows, int(budget * share // record_bytes))) if budget else rows


def _is_interrupt(exc: BaseException) -> bool:
    """Is *exc* a Ctrl-C? A call to C++ that one stops raises pymisha.error ("Command interrupted!"),
    not KeyboardInterrupt; a loop that goes on after the failure of one item must stop for both."""
    return isinstance(exc, KeyboardInterrupt) or (isinstance(exc, _pymisha.error)
                                                  and "Command interrupted" in str(exc))


def _release_freed_memory():
    """Gives back to the system the freed memory that the C library's heap and pyarrow keep. pymisha
    counts it as held by the session, so a call that fits could be refused; the C++ layer calls this
    before it reads what the session holds, and the steps of a call that works in steps call it
    between them. Does nothing without a memory limit of the job."""
    if not _memory_limit():
        return
    import ctypes

    with _contextlib.suppress(AttributeError, OSError):     # glibc's
        ctypes.CDLL(None).malloc_trim(0)
    pyarrow = _sys.modules.get("pyarrow")
    if pyarrow is not None:
        pyarrow.default_memory_pool().release_unused()


def _iterated_intervals(intervals, iterator, *, unlimited=False):
    """Return intervals after applying iterator policy (includes intervalID).

    *unlimited*: for the streaming summaries, which read these coordinates in
    chunks; max_data_size limits results, not their working set."""
    if unlimited:
        with _no_max_data_size():
            return _iterated_intervals(intervals, iterator)
    cfg = CONFIG
    if isinstance(iterator, _pandas.DataFrame):
        new_intervals, new_iterator, id_map = _preprocess_intervals_iterator(
            intervals, iterator
        )
        if len(new_intervals) == 0:
            return _pandas.DataFrame({
                "chrom": _pandas.Series([], dtype=str),
                "start": _pandas.Series([], dtype=int),
                "end": _pandas.Series([], dtype=int),
                "intervalID": _pandas.Series([], dtype=int),
            })
        result = _pymisha.pm_iterate(
            _df2pymisha(new_intervals), new_iterator, cfg
        )
        out = _object_chroms(_pymisha2df(result))
        return _remap_interval_ids(out, id_map)
    if iterator is None:
        out = intervals.copy()
        out["intervalID"] = _numpy.arange(1, len(out) + 1)
        return out
    result = _pymisha.pm_iterate(_df2pymisha(intervals), iterator, cfg)
    return _object_chroms(_pymisha2df(result))


def _chunk_slices(n, chunk_size):
    if chunk_size is None or chunk_size <= 0 or chunk_size >= n:
        return [(0, n)]
    return [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]


def _gwd_is_subdir() -> bool:
    """Whether the working directory (gdir_cd) is a subdirectory: not the tracks/ of the
    working database, the user root or a loaded dataset. Names are then relative to it, and
    only those under it are listed (R misha's ``!is.null(.gdb.gwd_db())``)."""
    return bool(_pymisha.pm_gwd_is_subdir())


def _path_db(path: Any) -> str | None:
    """R misha's ``.gdb.path_db``: the loaded database a path is in, the one whose tracks/
    holds it, the most specific one when several do (comparing the directories with links
    resolved), or None when none does or when a database root (a directory with
    chrom_sizes.txt and tracks/, loaded or not) lies between the path and that tracks/."""
    groots = [g for g in [_GROOT, *_GDATASETS] if g]
    tracks_dirs = [_os.path.realpath(_os.path.join(g, "tracks")) for g in groots]
    # links are followed in the part of the path that exists (a new track's directory does not yet)
    path = _os.path.abspath(str(path))
    rest: list[str] = []
    while not _os.path.exists(path) and _os.path.dirname(path) != path:
        rest.insert(0, _os.path.basename(path))
        path = _os.path.dirname(path)
    path = _os.path.join(_os.path.realpath(path), *rest)
    within = [i for i, t in enumerate(tracks_dirs) if path == t or path.startswith(t + "/")]
    if not within:
        return None
    best = max(within, key=lambda i: len(tracks_dirs[i]))
    while len(path) > len(tracks_dirs[best]):
        if _os.path.exists(_os.path.join(path, "chrom_sizes.txt")) and _os.path.isdir(_os.path.join(path, "tracks")):
            return None
        path = _os.path.dirname(path)
    return groots[best]


def _gwd_db() -> str | None:
    """R misha's ``.gdb.gwd_db``, for a working directory that is a subdirectory
    (``_gwd_is_subdir``): the loaded database it is in (``_path_db``), None if none."""
    return _path_db(_GWD)


def _same_order(db: str | None) -> bool:
    """R misha's ``.gdb.same_order``: whether the session's chrom ids are those of loaded
    database db. The working database's are, and a dataset's only when its order can be
    read now and is the same (as gdataset_load compares them); None or an unreadable order
    is not."""
    if db is None:
        return False
    if db == _GROOT:
        return True
    try:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            chroms = _gdb_chrom_names_at(db, from_disk=True)
    except Exception:
        return False

    def strip(names: list[str]) -> list[str]:
        return [n[3:] if n.startswith("chr") else n for n in names]

    assert _GROOT is not None
    return strip(chroms) == strip(_gdb_chrom_names_at(_GROOT))


def _names_dir(db: str | None = None) -> str:
    """R misha's ``.gdb.names_dir``: the directory the names of database db are relative
    to: the working directory for None, and for the database it is in when it is a
    subdirectory (gdir_cd); db's tracks/ otherwise."""
    assert _GWD is not None
    if db is None or (_gwd_is_subdir() and _same_path(db, _gwd_db())):
        return _GWD
    return _os.path.join(db, "tracks")


# The POSIX character classes of a regular expression (R reads them in both its dialects), as the
# ASCII characters a Python set holds between its brackets
_POSIX_CLASSES = {
    "alnum": "0-9A-Za-z", "alpha": "A-Za-z", "blank": r" \t", "cntrl": r"\x00-\x1f\x7f", "digit": "0-9",
    "graph": r"\x21-\x7e", "lower": "a-z", "print": r"\x20-\x7e", "punct": r"\x21-\x2f\x3a-\x40\x5b-\x60\x7b-\x7e",
    "space": r" \t\n\r\f\v", "upper": "A-Z", "word": "0-9A-Za-z_", "xdigit": "0-9A-Fa-f",
}


def _expand_posix_classes(pattern: str) -> str:
    """*pattern* with the POSIX classes of its bracket expressions ([[:digit:]], [^_[:alpha:]])
    written as the characters they stand for. An unknown class is a re.error, as in R."""
    if "[:" not in pattern:
        return pattern
    out, i, in_set = [], 0, False
    while i < len(pattern):
        if pattern[i] == "\\":
            step = pattern[i:i + 2]
        elif not in_set:
            m = _re.match(r"\[\^?\]?", pattern[i:])  # a ] that comes first is a member
            in_set = m is not None
            step = m.group() if m else pattern[i]
        elif pattern.startswith("[:", i) and (end := pattern.find(":]", i + 2)) > 0:
            name = pattern[i + 2:end]
            if name not in _POSIX_CLASSES:
                raise _re.error(f"unknown POSIX class name [:{name}:]", pattern, i)
            out.append(_POSIX_CLASSES[name])
            i = end + 2
            continue
        else:
            step = pattern[i]
            in_set = step != "]"
        out.append(step)
        i += len(step)
    return "".join(out)


def _name_matcher(pattern: str, *, ignore_case: bool = False, perl: bool = False, fixed: bool = False,
                  use_bytes: bool = False) -> Callable[[str], bool]:
    """Whether a name matches *pattern*, as R's ``grepl(pattern, name, ignore.case, perl, fixed,
    useBytes)``: the pattern is a Python regular expression searched in the name, a dialect close
    to R's perl = TRUE, its POSIX classes such as [[:digit:]] included (so *perl* changes nothing),
    or with *fixed* a string searched for as it is; with *use_bytes* both are matched as their
    UTF-8 bytes. With *fixed*, *ignore_case* and *perl*
    are ignored with a warning, as in R. *perl*, *fixed* and *use_bytes* must be True or False (as
    keyword arguments of gtrack_ls they once were attribute filters). An invalid regular expression
    raises re.error."""
    for arg, value in (("perl", perl), ("fixed", fixed), ("use_bytes", use_bytes)):
        if not isinstance(value, (bool, _numpy.bool_)):
            raise TypeError(f"{arg} must be True or False, not {value!r}")
    if fixed:
        for arg, value in (("ignore_case", ignore_case), ("perl", perl)):
            if value:
                _warnings.warn(f"{arg}=True is ignored with fixed=True", stacklevel=user_stacklevel())

    def as_bytes(text: str) -> bytes:
        return text.encode("utf-8", "surrogateescape")

    if fixed:
        if use_bytes:
            needle = as_bytes(pattern)
            return lambda name: needle in as_bytes(name)
        return lambda name: pattern in name
    flags = _re.IGNORECASE if ignore_case else 0
    pattern = _expand_posix_classes(pattern)
    if use_bytes:
        regex_b = _re.compile(as_bytes(pattern), flags)
        return lambda name: regex_b.search(as_bytes(name)) is not None
    regex = _re.compile(pattern, flags)
    return lambda name: regex.search(name) is not None


def _same_path(a: Any, b: Any) -> bool:
    """Whether two paths are the same directory, links resolved (None is no path)."""
    return a is not None and b is not None and _os.path.realpath(str(a)) == _os.path.realpath(str(b))


# The BGZF end-of-file block: an empty block that bgzip and htslib append (SAM/BAM specification, 4.1.2)
_BGZF_EOF = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


def _check_bgzf_end(path: Any) -> None:
    """Warns of a bgzipped file that does not end with the BGZF end-of-file block, such as a copy
    that stopped at the end of a block, which unzips without an error. Any other file, or a pipe,
    is not checked."""
    if not _os.path.isfile(path):
        return
    with open(path, "rb") as fh:
        head = fh.read(18)
        if head[:4] != b"\x1f\x8b\x08\x04" or head[12:16] != b"BC\x02\x00":
            return
        fh.seek(max(0, _os.path.getsize(path) - len(_BGZF_EOF)))
        if fh.read() != _BGZF_EOF:
            _warnings.warn(f"File {path} does not end with the BGZF end-of-file block: it may be cut short",
                           PymishaWarning, stacklevel=user_stacklevel())


def _import_text(text: str, errors: str = "backslashreplace") -> str:
    """Text of an imported file read with errors="surrogateescape", its bytes that are not
    UTF-8 read with *errors* instead."""
    if text.isascii():
        return text
    return text.encode("utf-8", "surrogateescape").decode("utf-8", errors)


def _import_chrom(name: str) -> str:
    """A chromosome name of an imported file read with errors="surrogateescape". A name that is
    not UTF-8 text is an unknown chromosome: it becomes its bytes as backslash escapes followed
    by a space, which no database chromosome name holds, so that it matches none."""
    if name.isascii():
        return name
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        return _import_text(name) + " "
    return name


def _import_fields(line: str, sep: str | None, chrom_cols: tuple[int, ...],
                   errors: str = "backslashreplace") -> list[str]:
    """The fields of a line read with errors="surrogateescape", split at *sep* (whitespace if
    None): those at *chrom_cols* read by _import_chrom, the others by _import_text."""
    fields = line.split(sep)
    if line.isascii():
        return fields
    try:
        line.encode("utf-8")  # no byte read as a surrogate: every field is already its text
    except UnicodeEncodeError:
        return [_import_chrom(f) if i in chrom_cols else _import_text(f, errors) for i, f in enumerate(fields)]
    return fields


def _import_batches(stream: Any) -> Any:
    """The lines of a text stream read with errors="surrogateescape", in batches of about 1 MB,
    each with whether the batch is valid UTF-8 text: its lines then hold no byte read as a
    surrogate, and split as they are, without _import_fields."""
    while lines := stream.readlines(1 << 20):
        try:
            "".join(lines).encode("utf-8")
        except UnicodeEncodeError:
            yield lines, False
        else:
            yield lines, True


def _import_chrom_lines(data: bytes) -> bytes:
    """Tab-separated lines whose first field is a chromosome name, each name that is not UTF-8
    text replaced by what _import_chrom makes of it."""
    if data.isascii():
        return data
    try:  # valid UTF-8: every name is already its text; checked in slices, without a copy of data
        decoder = _codecs.getincrementaldecoder("utf-8")()
        view = memoryview(data)
        for i in range(0, len(data), 1 << 20):
            decoder.decode(view[i:i + (1 << 20)])
        decoder.decode(b"", final=True)
        return data
    except UnicodeDecodeError:
        pass
    lines = data.split(b"\n")
    for i, line in enumerate(lines):
        chrom, tab, rest = line.partition(b"\t")
        if not chrom.isascii():
            lines[i] = _import_chrom(chrom.decode("utf-8", "surrogateescape")).encode("utf-8") + tab + rest
    return b"\n".join(lines)


def _seq_bytes(seq: str) -> str:
    """A sequence as R's C code reads a string: one character per byte. A str whose
    characters are all at most U+00FF is that already (Latin-1, as gseq_extract returns a
    .seq byte above 127); one holding a character above U+00FF is read as its UTF-8
    bytes, one character each, as R reads a UTF-8 string."""
    if seq.isascii():
        return seq
    try:
        seq.encode("latin-1")
    except UnicodeEncodeError:
        return seq.encode("utf-8").decode("latin-1")
    return seq


_ASCII_UPPER = str.maketrans("abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def _seq_upper(seq: str) -> str:
    """Upper case for a sequence: a to z only, so one character stays one byte (str.upper()
    maps U+00DF to "SS" and U+00FF beyond Latin-1), as the C++ toupper() of each byte."""
    return seq.upper() if seq.isascii() else seq.translate(_ASCII_UPPER)


def _is_na(x: Any) -> bool:
    """R's NA: pd.NA or a float NaN."""
    return x is _pandas.NA or (isinstance(x, (float, _numpy.floating)) and bool(_numpy.isnan(x)))


def _check_flag(value: Any, name: str, message: str | None = None) -> Any:
    """A TRUE/FALSE argument: a NaN or pd.NA is R's NA, an error as in R, and so is more
    than one value (a list, tuple, array or Series). The error is *message*, or "<name>
    argument is not logical". Returned unchanged otherwise (None included)."""
    if (value is _pandas.NA or (isinstance(value, (float, _numpy.floating)) and _numpy.isnan(value))
            or isinstance(value, (list, tuple, _numpy.ndarray, _pandas.Series))):
        raise ValueError(message or f"{name} argument is not logical")
    return value


_STR2STRAND = {"+": 1, "-": -1, ".": 0, "*": 0, "": 0}


def _bad_strand_label(col: _pandas.Series) -> tuple[int, str] | None:
    """The first row (0-based) of a strand column of labels (strings or a Categorical,
    read by its labels) whose label R's GInterval::str2strand rejects, and the label."""
    if not (isinstance(col.dtype, _pandas.CategoricalDtype) or col.dtype == object
            or _pandas.api.types.is_string_dtype(col)):
        return None
    values = col.astype(object).to_numpy()
    codes, uniques = _pandas.factorize(values)
    bad = [i for i, v in enumerate(uniques) if isinstance(v, str) and v not in _STR2STRAND]
    if not bad:
        return None
    row = int(_numpy.flatnonzero(_numpy.isin(codes, bad))[0])
    return row, values[row]


def _check_strand_column(col: _pandas.Series, prefix: str = "") -> None:
    """R's checks of a strand column, as the C++ interval converters make them
    (check_strand_column): a boolean column (a categorical of booleans too) is not a
    strand column, and the first row with a missing strand (None, NaN, pandas.NA), a
    number other than -1, 0 or 1, or a label other than "+", "-", ".", "*" or "" is an
    error. *prefix* starts the messages R prefixes (gcis_decay's "Source intervals: ")."""
    if _pandas.api.types.is_bool_dtype(col) or (
            col.dtype == object and any(isinstance(v, (bool, _numpy.bool_)) for v in col.to_numpy())):
        raise _pymisha.error(f"{prefix}Invalid format of intervals argument")
    na = col.isna().to_numpy()
    if _pandas.api.types.is_numeric_dtype(col):
        # a number is -1, 0 or 1; a missing float is a bad interval, as R says of NA_real_
        v = col.to_numpy(dtype=float, na_value=_numpy.nan)
        bad_rows = na | ~_numpy.isin(v, (-1.0, 0.0, 1.0))
        if bad_rows.any():
            i = int(_numpy.argmax(bad_rows))
            if not na[i]:
                raise _pymisha.error(f"{prefix}Invalid strand value {v[i]:g} at index {i + 1}")
            if _pandas.api.types.is_float_dtype(col):
                raise _pymisha.error(f"{prefix}Invalid format of interval at index {i + 1}")
            raise _pymisha.error(f"{prefix}Invalid strand value (NA) at index {i + 1}")
        return
    first_na = int(_numpy.argmax(na)) if na.any() else len(col)
    bad = _bad_strand_label(col)
    if col.dtype == object:
        # a number among the labels is -1, 0 or 1 too
        for i, x in enumerate(col.to_numpy()[:first_na]):
            if bad is not None and i == bad[0]:
                break
            if isinstance(x, (int, float, _numpy.number)) and x not in (-1, 0, 1):
                raise _pymisha.error(f"{prefix}Invalid strand value {float(x):g} at index {i + 1}")
    if bad is not None and bad[0] < first_na:
        raise _pymisha.error(f'Bad strand value "{bad[1]}" (expected "+", "-", ".", "*" or "")')
    if first_na < len(col):
        raise _pymisha.error(f"{prefix}Invalid strand value (NA) at index {first_na + 1}")


def _check_intervals_strand(intervals: Any, prefix: str = "") -> None:
    """_check_strand_column on the strand column of 1D intervals, as R reads every
    intervals argument; anything else is left alone."""
    if (isinstance(intervals, _pandas.DataFrame) and "strand" in intervals.columns
            and "chrom1" not in intervals.columns):
        _check_strand_column(intervals["strand"], prefix)


def _str2strand_values(col: _pandas.Series) -> Any:
    """A strand column of labels (strings or a Categorical, read by its labels) as R
    reads it (GInterval::str2strand): "+" is 1, "-" is -1, ".", "*" and "" are 0, any
    other label is an error. A number among the labels is kept. Returns None for a
    column of numbers."""
    if not (isinstance(col.dtype, _pandas.CategoricalDtype) or col.dtype == object
            or _pandas.api.types.is_string_dtype(col)):
        return None
    bad = _bad_strand_label(col)
    if bad is not None:
        raise _pymisha.error(f'Bad strand value "{bad[1]}" (expected "+", "-", ".", "*" or "")')
    codes, uniques = _pandas.factorize(col.astype(object).to_numpy())
    values = [_STR2STRAND[v] if isinstance(v, str) else int(v) for v in uniques]
    return _numpy.asarray(values, dtype=_numpy.int64)[codes]


def _check_breaks_na(breaks: _numpy.ndarray) -> None:
    """Breaks with a NaN (an NA in R) are an error, as R's BinFinder makes them."""
    nan = _numpy.flatnonzero(_numpy.isnan(breaks))
    if nan.size:
        raise ValueError(f"Breaks contain NA (break[{nan[0]}])")


def _check_breaks(breaks: _numpy.ndarray) -> None:
    """R's BinFinder checks of breaks, with its errors: at least 2 of them, none NA,
    strictly increasing."""
    if len(breaks) < 2:
        raise ValueError(f"Invalid number of breaks {len(breaks)}")
    _check_breaks_na(breaks)
    bad = _numpy.flatnonzero(breaks[1:] <= breaks[:-1])
    if bad.size:
        i = int(bad[0]) + 1
        if breaks[i] == breaks[i - 1]:
            raise ValueError(f"Breaks are not unique (break[{i - 1}]=break[{i}]={breaks[i]:g})")
        raise ValueError(f"Breaks are not sorted (break[{i - 1}]={breaks[i - 1]:g}, break[{i}]={breaks[i]:g})")


def _check_spat_bounds(
    spat_min: Any, spat_max: Any, motif_len: int
) -> tuple[float | None, float | None]:
    """R misha's checks on spat_min/spat_max, for the pwm virtual tracks and gseq_pwm.

    Each is a single 1-based position >= 1. A window spat_min..spat_max shorter
    than the motif can never hold it, so it is an error too, with spat_min taken
    as 1 when only spat_max is given. Returns the two as floats (None if not
    given); the caller converts them as R does.
    """
    out: list[float | None] = []
    for key, v in (("spat_min", spat_min), ("spat_max", spat_max)):
        if v is None:
            out.append(None)
            continue
        if (
            isinstance(v, bool)
            or not isinstance(v, (int, float, _numpy.number))
            or _numpy.isnan(v)
            or v < 1
        ):
            raise ValueError(f"{key} must be a single 1-based position (>= 1)")
        # R's as.integer() turns these into NA with a warning
        if v > 2**31 - 1:
            raise ValueError(f"{key} is outside the 32-bit integer range")
        out.append(float(v))
    smin, smax = out
    if smax is not None and smax - (1 if smin is None else smin) + 1 < motif_len:
        raise ValueError(
            f"the spat_min..spat_max window is shorter than the motif ({motif_len} bp), "
            "so no position can be scored"
        )
    return smin, smax


def _coerce_score_thresh(value: Any) -> float:
    """Port of R misha's ``.coerce_score_thresh`` (``R/pssm_utils.R``).

    One number, or a string spelling of one. Anything else - a sequence, a
    bool, an uncoercible string, NaN - is an error rather than a silent 0.0,
    because every ``>= nan`` comparison is false and a defaulted threshold is
    indistinguishable from one that is simply out of reach.
    """
    if isinstance(value, (str, bytes)):
        text = value.decode() if isinstance(value, bytes) else value
        try:
            out = float(text)
        except ValueError:
            raise ValueError(
                "score_thresh must be a single number, or something coercible "
                f"to one; {value!r} is not."
            ) from None
    elif isinstance(value, bool):
        raise ValueError(
            "score_thresh must be a single number, or a character spelling of "
            "one, not a bool."
        )
    elif isinstance(value, (int, float, _numpy.number)):
        out = float(value)
    else:
        try:
            items = list(value)
        except TypeError:
            raise ValueError(
                "score_thresh must be a single number, or a character spelling "
                f"of one, not a {type(value).__name__}."
            ) from None
        if len(items) == 0:
            raise ValueError(
                "score_thresh must be a single value, and this one is empty."
            )
        if len(items) != 1:
            raise ValueError(
                f"score_thresh must be a single value, got a sequence of length "
                f"{len(items)}. Only one threshold is used, so pass the single "
                "value you mean."
            )
        return _coerce_score_thresh(items[0])

    if out != out:  # NaN
        raise ValueError(
            "score_thresh must be a single number, or something coercible to "
            "one; NaN is not."
        )
    return out


def _coerce_pssm_matrix(pssm: Any) -> Any:
    """The PSSM checks of R misha's ``.coerce_pssm_matrix`` (``R/pssm_utils.R``).

    The scorers read per-position weights, normalize them to probabilities and
    take their log, so a count matrix is fine (stored as float) and a log-odds
    or log-probability matrix is not: its negative entries were read as weights
    and scored NaN or -inf with no message. NA/NaN/Inf, negative entries and
    rows summing to 0 are errors; an entry below 0 by no more than 1e-9 of its
    row's largest entry (floating-point noise) is set to 0.

    Returns the matrix as float in the same layout: a DataFrame keeps only its
    A, C, G, T columns, in that order; an array keeps its orientation ((w, 4),
    or (4, w) as the C++ parser also reads it). Input whose shape or type is
    wrong is returned unchanged for the caller's own checks to report.
    """
    if isinstance(pssm, _pandas.DataFrame):
        cols = {str(c).upper(): c for c in pssm.columns}
        if not all(b in cols for b in _POTTS_BASES):
            return pssm
        sub = pssm[[cols[b] for b in _POTTS_BASES]]
        try:
            vals = sub.to_numpy(dtype=float)
        except (TypeError, ValueError):
            return pssm
        return _pandas.DataFrame(_check_pssm_values(vals), index=sub.index, columns=sub.columns)

    try:
        arr = _numpy.asarray(pssm)
    except Exception:
        return pssm
    if arr.ndim != 2 or not (_numpy.issubdtype(arr.dtype, _numpy.integer)
                             or _numpy.issubdtype(arr.dtype, _numpy.floating)):
        return pssm
    if arr.shape[1] == 4:
        return _check_pssm_values(arr.astype(float))
    if arr.shape[0] == 4:
        return _check_pssm_values(arr.astype(float).T).T
    return pssm


def _check_pssm_values(vals: _numpy.ndarray) -> _numpy.ndarray:
    """R's probabilities checks on a (w, 4) float matrix (a copy); see
    ``_coerce_pssm_matrix``."""
    if not _numpy.isfinite(vals).all():
        raise ValueError("pssm must not contain NA, NaN or infinite values")
    if (vals < 0).any():
        noise_tol = 1e-9 * _numpy.maximum(vals.max(axis=1), 0)
        vals = vals.copy()
        vals[(vals < 0) & (vals >= -noise_tol[:, None])] = 0.0
    if (vals < 0).any():
        raise ValueError(
            "pssm has negative values: it must hold probabilities or counts for each base "
            "(non-negative, one row per motif position), not log-odds or log-probabilities"
        )
    zero = [str(i + 1) for i in _numpy.flatnonzero(vals.sum(axis=1) == 0)]
    if zero:
        many = len(zero) > 1
        raise ValueError(
            f"pssm row{'s' if many else ''} {', '.join(zero)} sum{'' if many else 's'} to 0: "
            "every motif position needs a positive probability or count for at least one base"
        )
    return vals


_POTTS_BASES = ("A", "C", "G", "T")
# FLT_MAX, spelled out: the scorer reports in single precision.
_FLT_MAX = 3.4028234663852886e38


def _potts_e_matrix(e: Any, what: str) -> _numpy.ndarray:
    """``e`` as a (W, 4) float array with columns in A, C, G, T order."""
    if isinstance(e, _pandas.DataFrame):
        cols = {str(c).upper(): c for c in e.columns}
        if not all(b in cols for b in _POTTS_BASES):
            raise ValueError(f"{what}: 'e' must have columns named A, C, G, T")
        e = e[[cols[b] for b in _POTTS_BASES]].to_numpy(dtype=float)
    arr = _numpy.asarray(e, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(
            f"{what}: 'e' must be a numeric matrix with 4 columns (A, C, G, T)"
        )
    return _numpy.ascontiguousarray(arr)


def _orient_potts_J(jk: Any, k: int, what: str) -> _numpy.ndarray:
    """Reorder a labelled 4x4 J block into A, C, G, T on both axes.

    A J block's rows are indexed by the lower position's base and its columns
    by the higher position's, both in A, C, G, T order. ``e`` is reordered by
    column NAME, so a labelled J block has to be reordered too: reading a
    relabelled block positionally is a wrong score with no warning, and a user
    who has just seen ``e`` accept labelled columns has every reason to label J
    as well. An unlabelled block is positional, as before.
    """
    if not isinstance(jk, _pandas.DataFrame):
        return _numpy.asarray(jk, dtype=float)
    rows = [str(x).upper() for x in jk.index]
    cols = [str(x).upper() for x in jk.columns]
    if set(rows) != set(_POTTS_BASES) or set(cols) != set(_POTTS_BASES):
        raise ValueError(
            f"{what}: 'J' table {k} is labelled, so both its rows and its "
            "columns must be named A, C, G, T in some order"
        )
    out = jk.copy()
    out.index = rows
    out.columns = cols
    ordered: _numpy.ndarray = out.loc[
        list(_POTTS_BASES), list(_POTTS_BASES)
    ].to_numpy(dtype=float)
    return ordered


def _coerce_potts_model(model: Any, what: str) -> dict[str, Any]:
    """Port of R misha's ``.coerce_potts_model`` (``R/pssm_utils.R``).

    One validator for both Potts entry points - ``gseq_potts`` and the potts
    virtual tracks. It returns the model in the exact shape the C++ parser
    takes: ``e`` a (W, 4) float array, ``J`` an (npair, 16) float array whose
    rows are the 4x4 blocks flattened in Fortran order, ``pairs`` an (npair, 2)
    int array (1-based), ``intercept`` a float.

    It is deliberately tolerant of the extra fields a fitted Potts model
    carries (``width``, ``pair_strength``, ``attr``, ``link``) so that a fitted
    model can be passed verbatim, and it cross-checks ``width`` against the row
    count of ``e`` when present, which catches a hand-edited model.
    """
    if not isinstance(model, dict):
        raise ValueError(
            f"{what}: `model` must be a dict with 'e', 'J', 'pairs' and "
            f"'intercept'; it is a {type(model).__name__}"
        )
    if "e" not in model:
        raise ValueError(
            f"{what}: `model` requires an 'e' matrix - one row per position, "
            "columns A, C, G, T"
        )

    e = _potts_e_matrix(model["e"], what)
    if e.shape[0] < 1:
        raise ValueError(f"{what}: 'e' has no rows, so the model covers no positions")
    if not _numpy.isfinite(e).all():
        n_bad = int((~_numpy.isfinite(e)).sum())
        raise ValueError(f"{what}: 'e' has {n_bad} non-finite entries")
    w = int(e.shape[0])

    width = model.get("width")
    if width is not None:
        try:
            width_ok = int(width) == w
        except (TypeError, ValueError):
            width_ok = False
        if not width_ok:
            raise ValueError(f"{what}: 'width' says {width} but 'e' has {w} rows")

    pairs_in = model.get("pairs")
    # Declared unparameterised on purpose. The two branches below produce
    # different shape types - zeros((0, 2)) is ndarray[tuple[int, int], ...]
    # while ascontiguousarray() is ndarray[tuple[int, ...], ...] - and how
    # precisely numpy's stubs express that varies by numpy version, so the
    # 3.10 CI leg rejected the assignment while 3.11 and 3.12 accepted it.
    # Binding the name once, to any ndarray, is stub-agnostic.
    pairs: _numpy.ndarray
    if pairs_in is None:
        pairs = _numpy.zeros((0, 2), dtype=_numpy.int64)
    else:
        if isinstance(pairs_in, _pandas.DataFrame):
            pairs_in = pairs_in.to_numpy()
        pairs_arr = _numpy.asarray(pairs_in)
        if pairs_arr.ndim != 2 or pairs_arr.shape[1] != 2:
            raise ValueError(
                f"{what}: 'pairs' must be a numeric matrix with 2 columns, one "
                "row per coupling"
            )
        # Before the integer cast, which truncates: 2.9 with W = 2 is both
        # fractional AND out of range, and the range check below would validate
        # the truncated 2 and pass it. Every other index here is strict.
        as_float = _numpy.asarray(pairs_arr, dtype=float)
        if as_float.size and (
            not _numpy.isfinite(as_float).all()
            or not (as_float == _numpy.trunc(as_float)).all()
        ):
            raise ValueError(f"{what}: every 'pairs' index must be a whole number")
        pairs = _numpy.ascontiguousarray(pairs_arr.astype(_numpy.int64))
    npair = int(pairs.shape[0])

    if npair:
        if pairs.min() < 1 or pairs.max() > w:
            raise ValueError(f"{what}: every 'pairs' index must be in 1..{w}")
        bad = _numpy.flatnonzero(pairs[:, 0] >= pairs[:, 1])
        if bad.size:
            raise ValueError(
                f"{what}: every row of 'pairs' must have the lower position "
                f"first (i < j); row {int(bad[0]) + 1} does not"
            )
        seen = {(int(a), int(b)) for a, b in pairs}
        if len(seen) != npair:
            raise ValueError(
                f"{what}: 'pairs' names the same pair of positions twice; a "
                "pair carries one coupling table"
            )

    j_in = model.get("J")
    if j_in is None:
        j_in = []
    if isinstance(j_in, (list, tuple)):
        if len(j_in) != npair:
            raise ValueError(
                f"{what}: 'J' holds {len(j_in)} tables and 'pairs' names {npair}"
            )
        rows = []
        for k, jk in enumerate(j_in):
            block = _orient_potts_J(jk, k + 1, what)
            if block.shape != (4, 4):
                raise ValueError(
                    f"{what}: 'J' table {k + 1} must be a 4 x 4 numeric matrix"
                )
            if not _numpy.isfinite(block).all():
                raise ValueError(f"{what}: 'J' table {k + 1} has non-finite entries")
            # Fortran-order flatten puts element [a, b] at b * 4 + a, which is
            # what the C++ kernel indexes.
            rows.append(block.flatten(order="F"))
        j_flat = (
            _numpy.vstack(rows) if rows else _numpy.zeros((0, 16), dtype=float)
        )
    else:
        j_flat = _numpy.asarray(j_in, dtype=float)
        # every shape checked, also with no pairs (R's ncol test short-circuited there)
        if j_flat.ndim != 2 or j_flat.shape[0] != npair or j_flat.shape[1] != 16:
            raise ValueError(f"{what}: a flat 'J' must be an {npair} x 16 numeric matrix")
        if not _numpy.isfinite(j_flat).all():
            raise ValueError(f"{what}: 'J' has non-finite entries")
        j_flat = j_flat.reshape(npair, 16)
    j_flat = _numpy.ascontiguousarray(j_flat, dtype=float)

    intercept_in = model.get("intercept")
    intercept = 0.0 if intercept_in is None else intercept_in
    if isinstance(intercept, bool) or not isinstance(
        intercept, (int, float, _numpy.number)
    ):
        raise ValueError(f"{what}: 'intercept' must be a single finite number")
    intercept = float(intercept)
    if not _numpy.isfinite(intercept):
        raise ValueError(f"{what}: 'intercept' must be a single finite number")

    # Per-entry finiteness is not enough. The scorer accumulates a window in
    # double but reports in float - PottsScorer::score_interval() returns
    # float, and its sliding aggregators hold float - so a model whose windows
    # can leave the single-precision range makes its two scoring paths answer
    # differently: the direct one returns an infinity, the sliding one maps a
    # non-finite aggregate to NaN, and the whole point of having two paths is
    # that they agree.
    #
    # Bounded here rather than checked per window in C++, so that
    # PottsScorer::slid_answer() and anchor_value() can go on reading -inf as
    # "no anchor was scorable" instead of "the arithmetic overflowed", and so
    # that both entry points get it from the one validator they share.
    # The tight bound, as R: a window takes one energy per position and one
    # coupling per pair, so sum each row's largest magnitude (W * max|e|
    # overstated it by orders of magnitude and refused usable models).
    worst = float(_numpy.abs(e).max(axis=1).sum()) + abs(intercept)
    if npair:
        worst += float(_numpy.abs(j_flat).max(axis=1).sum())
    if not _numpy.isfinite(worst) or worst > _FLT_MAX:
        raise ValueError(
            f"{what}: the model's largest possible window score is {worst:.3g}, "
            "which overflows the single-precision range potts scores are "
            "reported in (about 3.4e38) - a scored window would come back as "
            "Inf. Scale 'e', 'J' and 'intercept' down by a common factor, and "
            "'score_thresh' with them, or drop the entries that make the bound "
            "this large."
        )

    return {"e": e, "J": j_flat, "pairs": pairs, "intercept": intercept}


def _potts_params(
    model: Any,
    bidirect: bool = True,
    extend: bool = True,
    strand: int = 1,
    score_thresh: float = 0.0,
    what: str = "potts",
) -> dict[str, Any]:
    """The C++-ready parameter dict, built one way for both entry points.

    Its shape is what ``PMPottsParams::parse()`` reads, so a field renamed here
    must be renamed there; that is the price of having one parser instead of
    two.
    """
    p = _coerce_potts_model(model, what)

    if not isinstance(bidirect, (bool, _numpy.bool_)):
        raise ValueError(f"{what}: bidirect must be True or False")
    if not isinstance(extend, (bool, _numpy.bool_)):
        raise ValueError(f"{what}: extend must be True or False")
    if (isinstance(strand, bool) or not isinstance(strand, (int, float, _numpy.number))
            or strand not in (1, -1)):
        raise ValueError(f"{what}: strand must be 1 or -1")
    strand = int(strand)
    if strand not in (1, -1):
        raise ValueError(f"{what}: strand must be 1 or -1")
    if isinstance(score_thresh, bool) or not isinstance(
        score_thresh, (int, float, _numpy.number)
    ):
        raise ValueError(f"{what}: score_thresh must be a single number")
    score_thresh = float(score_thresh)
    if score_thresh != score_thresh:  # NaN
        raise ValueError(f"{what}: score_thresh must be a single number")

    # Under bidirect both strands are scored at every anchor, so `strand`
    # cannot change which anchors are scored or what any of them scores. All it
    # changes is the orientation the scan target is fetched in, and hence the
    # ORDER the anchors are visited in - and the *.pos functions break an exact
    # tie by keeping the first anchor they see. So an unclamped strand = -1
    # reports a different, equally maximal, position for the same interval
    # wherever two anchors tie, which a repeat region supplies readily. Clamped
    # here rather than at either entry point so both get it: the pwm family
    # clamps the same combination, for the same reason.
    if bidirect:
        strand = 1

    return {
        "e": p["e"],
        "J": p["J"],
        "pairs": p["pairs"],
        "intercept": p["intercept"],
        "bidirect": bool(bidirect),
        "extend": bool(extend),
        "strand": strand,
        "score_thresh": score_thresh,
    }


def _checked_int64(values: Any, name: str) -> _numpy.ndarray:
    """Convert coordinates only after checking integrality and signed 64-bit bounds."""
    a = _numpy.asarray(values)
    if a.dtype.kind == "i":
        return a.astype(_numpy.int64, copy=False)
    if a.dtype.kind == "u":
        valid = not a.size or int(a.max()) < 2**63
    elif a.dtype.kind == "f":
        valid = bool((_numpy.isfinite(a) & (a >= -(2.0**63)) & (a < 2.0**63) & (a == _numpy.trunc(a))).all())
    else:
        # Pandas nullable integers can arrive as object arrays.
        valid = all(isinstance(x, (int, float, _numpy.integer, _numpy.floating))
                    and not isinstance(x, (bool, _numpy.bool_))
                    and -(2**63) <= x < 2**63 and int(x) == x for x in a.flat)
    if not valid:
        raise ValueError(f"{name} must contain whole numbers in the int64 range")
    return a.astype(_numpy.int64)


def _not_vars(value) -> bool:
    """Whether a *vars* argument is what R misha's argument order puts in its place (an iterator
    or a band), not variables: a number, a string, a DataFrame, or anything dict() does not take."""
    if value is None or isinstance(value, _collections_abc.Mapping):
        return False
    if isinstance(value, (str, bytes, int, float, _numpy.number, _pandas.DataFrame)):
        return True
    try:
        dict(value)
    except (TypeError, ValueError):
        return True
    return False
