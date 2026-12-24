"""Atomic-rename + async-unlink helper for fast removal of large directories.

Mirrors R misha's `.gdb.trash` (R commits f46e4463, 3ff59742, a4a1e6bd, 6e3dab3d).

`os.rename` to a hidden sibling completes in microseconds even for directories
with millions of files. The actual cleanup runs in a detached background
process so it does not tie up the Python session. The same module also
sweeps stale trash entries on `gdb_init`, in a tracks directory the current
user owns, to bound on-disk garbage.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import re
import secrets
import shutil
import stat
import subprocess
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TypeVar

_PUBLISH_LOCK = ".pymisha-publish.lock"
_ACTIVE_PUBLICATIONS: dict[tuple[int, Path], object] = {}
_PUBLISH_WAIT = 60.0  # seconds another process waits for a publication to end


def _namespace_publication_lock(path: Path) -> Path:
    """Use the highest writable namespace, including a delegated subdirectory."""
    path = path.parent.resolve() / path.name
    tracks = next((parent for parent in path.parents if parent.name == "tracks"), path.parent)
    for parent in (tracks, *(p for p in reversed(path.parents) if tracks in p.parents)):
        if parent.is_dir() and os.access(parent, os.W_OK):
            return parent / _PUBLISH_LOCK
    return path.parent / _PUBLISH_LOCK


def _unlink_publication_lock(path: Path, descriptor: int) -> None:
    with contextlib.suppress(FileNotFoundError):
        if os.path.samestat(path.lstat(), os.fstat(descriptor)):
            path.unlink()


@contextlib.contextmanager
def _publication_locks(paths: Iterable[Path], *, remove_on_exit: bool = False):
    """Reserve publications until completion or rollback, including across processes.

    Keep lock files by default. Exports remove theirs after the last write so they
    leave only data files. Another process waits for the lock; a publication inside
    this process is refused at once, so a reentrant call cannot deadlock its own writer.
    """
    with contextlib.ExitStack() as stack:
        for path in sorted({path.parent.resolve() / path.name for path in paths}):
            key = (os.getpid(), path)
            owner = object()
            if _ACTIVE_PUBLICATIONS.setdefault(key, owner) is not owner:
                raise BlockingIOError(errno.EAGAIN, f"A publication is already in progress at {path.parent}")
            stack.callback(_ACTIVE_PUBLICATIONS.pop, key)
            fh = stack.enter_context(_acquire_publication_lock(path))
            if remove_on_exit:
                stack.callback(_unlink_publication_lock, path, fh.fileno())
        yield


@contextlib.contextmanager
def _acquire_publication_lock(path: Path, held: str = "A publication is already in progress", poll: float = 0.1):
    """Wait up to _PUBLISH_WAIT seconds for another process's publication to end. *held*: what
    the error says when it does not; *poll*: the seconds between two attempts."""
    deadline = time.monotonic() + _PUBLISH_WAIT
    while True:
        # Never follow the last component, including during cleanup.
        with open(path, "ab", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW)) as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                if time.monotonic() > deadline:
                    raise BlockingIOError(exc.errno, f"{held} at {path.parent}") from exc
            else:
                # An export may have removed the file while we waited.
                try:
                    current = os.path.samestat(path.lstat(), os.fstat(fh.fileno()))
                except FileNotFoundError:
                    current = False
                if current:
                    yield fh
                    return
        time.sleep(poll)


def _gdb_trash(path: str | os.PathLike[str], async_unlink: bool = True) -> bool:
    """Rename ``path`` to a hidden sibling, then unlink (background by default).

    Parameters
    ----------
    path : str or PathLike
        Target directory or file to remove.
    async_unlink : bool, default True
        When True, the actual unlink runs in a detached background process
        (POSIX `rm -rf`). When False, runs `shutil.rmtree` synchronously.

    Returns
    -------
    bool
        True if ``path`` is gone after the call (rename succeeded, or sync
        fallback cleared it). False if neither rename nor fallback unlink
        could clear ``path``.
    """
    p = Path(path)
    if not p.exists() and not p.is_symlink():
        return False

    # Before the directory stops being what the C++ index cache thinks it is.
    # Deferred import: _shared imports nothing from here, but this module is
    # imported early enough that a top-level import would be circular.
    from ._shared import _invalidate_dir_cache

    _invalidate_dir_cache(p)

    parent = p.parent
    rand = secrets.token_hex(4)
    trash_path = parent / f".trash.{p.name}.{os.getpid()}.{rand}"

    try:
        os.rename(p, trash_path)
    except OSError:
        # Cross-filesystem or other rename failure - fall back to sync rmtree.
        shutil.rmtree(p, ignore_errors=True)
        return not p.exists()

    if async_unlink:
        try:
            subprocess.Popen(
                ["rm", "-rf", "--", str(trash_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            shutil.rmtree(trash_path, ignore_errors=True)
    else:
        shutil.rmtree(trash_path, ignore_errors=True)
    return True


# The names R misha's .gdb.trash_sweep_old takes for staging directories: those of
# _gdb_staging_name, and of earlier versions (.<name>.tmp.<pid>.<rand>)
_STAGING_NAME = re.compile(r"\..*\.tmp\.[A-Za-z0-9_-]+\.[^.]+", re.DOTALL)


def _gdb_staging_name(base: str) -> str:
    """R misha's ``.gdb.staging_name``: the hidden name a writer builds ``base`` in before
    renaming it into place. It carries this host and pid, so that the leftover of a process
    that is provably gone is removed at once (`_gdb_trash_sweep_old`)."""
    from .extract import _host_tag

    return f".{base}.tmp.{_host_tag()}-{os.getpid()}.{secrets.token_hex(6)}"


_T = TypeVar("_T")
_STALE_TRIES = 20   # as R misha's retry_stale()


def _retry_stale(call: Callable[..., _T], *args) -> _T:
    """``call(*args)``, called again when it fails because another host replaced a file meanwhile:
    an NFS client that reads the file that is gone gets ESTALE, and finds the new one the next time."""
    for _ in range(_STALE_TRIES - 1):
        try:
            return call(*args)
        except OSError as exc:
            if exc.errno != errno.ESTALE:
                raise
    return call(*args)


def _read_file(path: str | os.PathLike[str]) -> bytes:
    """The bytes of a file that another process may replace (`_replaced_file`) meanwhile."""
    return _retry_stale(Path(path).read_bytes)


def _stat_file(path: str | os.PathLike[str]) -> os.stat_result | None:
    """The stat of a file that another process may replace meanwhile, None if there is none."""
    try:
        return _retry_stale(os.stat, path)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _is_writable(path: str | os.PathLike[str]) -> bool:
    """Whether this process may write the file or directory at *path*, which another process may
    replace meanwhile. (os.access() does not say why it is not: it is asked again.)"""
    return any(os.access(path, os.W_OK) for _ in range(_STALE_TRIES))


@contextlib.contextmanager
def _replaced_file(path: str | os.PathLike[str]):
    """Replace the file at ``path``: yields the name to write the new one at, a hidden one in
    the same directory (`_gdb_staging_name`), and renames it into place when the body ends.

    A write that fails or is interrupted removes the new file and leaves the old one as it
    was, and a reader finds the old file or the new one in full. A new file has the mode the
    caller's umask gives it; one that replaces another keeps the permission bits and the group
    of the old one, and, as when it was written in place, is refused when the old one is not
    writable and is written where a link leads. What is left of a killed process has a name
    that neither pymisha nor R misha lists.
    """
    target = os.fspath(path)
    if os.path.islink(target):
        target = os.path.realpath(target)
    old = _stat_file(target)
    if old is not None and not _is_writable(target):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), target)
    # (50 characters: the name must stay within the 255 bytes a file system allows)
    tmp = os.path.join(os.path.dirname(target), _gdb_staging_name(os.path.basename(target)[:50]))
    try:
        yield tmp
        fd = os.open(tmp, os.O_RDONLY)
        try:
            if old is not None:
                if os.fstat(fd).st_gid != old.st_gid:
                    with contextlib.suppress(OSError):   # not a member of the old group
                        os.fchown(fd, -1, old.st_gid)
                os.fchmod(fd, stat.S_IMODE(old.st_mode))
            os.fsync(fd)   # the data before the name, as in _fsync_tree
        finally:
            os.close(fd)
        os.replace(tmp, target)
    except BaseException as exc:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        if isinstance(exc, OSError) and exc.filename in (None, tmp):   # name the file, not its temporary name
            exc.filename, exc.filename2 = target, None
        raise


_ATTRIBUTE_LOCKS = frozenset({".attributes.lock", ".iattr.lock"})


@contextlib.contextmanager
def _attributes_lock(path: str | os.PathLike[str]):
    """Hold the lock under which the attributes file at ``path`` is read, changed and written.

    The lock is flock() on ``.attributes.lock`` (a track's ``.attributes``) or ``.iattr.lock``
    (the ``<set>.iattr`` files of a directory, and the ``.iattr`` of a set that is a directory),
    in the directory of the file itself, where a link leads. It is taken as the publication
    lock is: without blocking, again and again for up to _PUBLISH_WAIT seconds, on a file that is
    never removed. A reader needs no lock: the file is replaced by a rename (`_replaced_file`).
    """
    from ._shared import _with_umask

    target = os.fspath(path)
    if os.path.islink(target):
        target = os.path.realpath(target)
    directory, name = os.path.split(target)
    lock = Path(directory) / f".{name.rpartition('.')[2]}.lock"
    if not os.path.lexists(lock):
        with _with_umask(), open(lock, "ab"):
            pass
    poll = 0.005 + secrets.randbelow(26) / 1000   # as R misha polls the lock of .db.cache
    with _acquire_publication_lock(lock, "Another process keeps the lock of the attributes", poll):
        # An NFS client answers from its cache which file a name leads to, or that there is none.
        # Opening the directory makes it ask the server, so that the file read next is the one
        # the last holder of the lock, on any host, put there.
        os.close(os.open(directory or ".", os.O_RDONLY))
        yield


def _is_writer_file(name: str) -> bool:
    """Whether a file in a track or interval set directory is a lock or a temporary file of a
    writer, which a copy of the directory leaves out."""
    return name in _ATTRIBUTE_LOCKS or _STAGING_NAME.fullmatch(name) is not None


def _staging_owner_gone(name: str) -> bool:
    """R misha's ``.gdb.staging_owner_gone``: whether the process that named a staging
    directory is provably gone: on this host, and no process has its pid. Anything else
    (another host, a live pid, a name without a host tag) is left to the age rule."""
    m = re.search(r"\.tmp\.([A-Za-z0-9_]+)-([0-9]+)\.[^.]+$", name)
    if m is None:
        return False
    from .extract import _host_tag

    if m.group(1) != _host_tag():
        return False
    pid = int(m.group(2))
    if pid == os.getpid():
        return False
    if os.path.isdir("/proc"):
        return not os.path.exists(f"/proc/{pid}")
    try:  # macOS has no /proc (R misha keeps such leftovers for the age rule there)
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:  # e.g. another user's live process
        return False
    return False


def _owned_by_current_user(path: str | os.PathLike[str]) -> bool:
    """Whether ``path`` (the directory a link points to, for a link) is owned by this
    process's effective user. False when it cannot be read."""
    try:
        return os.stat(path).st_uid == os.geteuid()
    except OSError:
        return False


def _gdb_trash_sweep_old(
    parent: str | os.PathLike[str],
    max_age_hours: float = 24.0,
) -> int:
    """Remove stale trash + tmp siblings in ``parent`` older than ``max_age_hours``.

    Sweeps two patterns left behind by interrupted operations:

    * ``.trash.*`` - atomic-rename targets from `_gdb_trash` whose detached
      background `rm` was killed before completion.
    * ``.<name>.tmp.<host>-<pid>.<rand>`` (`_gdb_staging_name`) - staging
      directories and files of writers that never reached the final rename. As in R
      misha, a hidden name is one when it ends in ``.tmp.<token>.<rest>``,
      the token of letters, digits, ``_`` and ``-`` and the rest without a
      dot (``.<name>.tmp.<pid>.<rand>`` of earlier versions too); one such as
      ``.notes.tmp.txt`` is not.

    A tmp directory is removed at once when its owning process is provably
    gone (`_staging_owner_gone`), otherwise once it is older than
    ``max_age_hours``: a live writer on another host may still be filling it.

    Called by `gtrack_modify`, `gtrack_copy` and the Parquet and figwig imports
    in the directory they write into, and by `gdb_init` in the database's
    ``tracks/`` when the current user owns it (`_owned_by_current_user`), to
    bound on-disk garbage from prior sessions.
    Entries whose mtime cannot be read (e.g. permission denied) are
    intentionally skipped so we do not loop on inaccessible junk.

    Returns
    -------
    int
        Number of stale entries removed.
    """
    from ._shared import _invalidate_dir_cache

    parent_p = Path(parent)
    if not os.path.isdir(parent_p):
        return 0
    try:
        names = os.listdir(parent_p)
    except OSError:
        return 0
    cutoff = time.time() - max_age_hours * 3600.0
    count = 0
    for name in names:
        # `.trash.*` from _gdb_trash, plus the `.<name>.tmp.<host>-<pid>.<rand>`
        # staging directories of interrupted writers. Sweep only fires in track
        # directories, and the owner check and the 24h cutoff keep the staging
        # directories of live writers.
        trash = name.startswith(".trash.")
        if not (trash or _STAGING_NAME.fullmatch(name)):
            continue
        entry = parent_p / name
        try:
            mtime = entry.stat().st_mtime
        except OSError:
            continue
        if mtime < cutoff or (not trash and _staging_owner_gone(name)):
            _invalidate_dir_cache(entry)
            if entry.is_dir() and not entry.is_symlink():
                shutil.rmtree(entry, ignore_errors=True)
            else:   # the temporary file of _replaced_file, or a trashed small interval set
                with contextlib.suppress(OSError):
                    entry.unlink()
            count += 1
    return count
