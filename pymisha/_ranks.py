"""Ranks: processes, on one node or several, that each write their chromosomes of the same
Dense tracks into a staging directory, and the one call that then publishes the tracks, all
of them or none.

:func:`gtrack_writer` and :func:`gtrack_create_from_model` given ``rank=``, ``world_size=`` and
``staging=`` write a rank; :func:`gtrack_writer_finish` and
:func:`gtrack_create_from_model_finish` publish. Both functions share this code; a ``Form`` holds
what differs between them.
"""
from __future__ import annotations

import contextlib
import dataclasses
import datetime
import errno
import json
import numbers
import os
import re
import secrets
import shutil
import socket
import warnings
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from ._log import user_stacklevel

# The staging directory of the ranks of one run. All of it is private:
#   rank-<r>.json           the record of rank r: the arguments of the run ("plan"), its
#                           state (running, failed or done), and the directory of its files
#   rank-<r>.<token>/       the files of one run of rank r, as <track>/<chrom>
#   finished.json           written by the finish call once it has published
#   .<name>.<token>         a record being written, renamed over <name> when complete
_STAGING_FORMAT = 1
_STAGING_ENTRY = re.compile(r"rank-(0|[1-9][0-9]*)(\.json|\.[0-9a-f]{12})|finished\.json"
                            r"|\.(rank-(0|[1-9][0-9]*)|finished)\.json\.[0-9a-f]{12}"
                            r"|\.nfs[0-9a-fA-F]+")      # what NFS renames a file removed while open to
_RECORD = re.compile(r"rank-(0|[1-9][0-9]*)\.json")
_DATA = re.compile(r"rank-(0|[1-9][0-9]*)\.[0-9a-f]{12}")
# os.link errors that mean the filesystem cannot link these two paths
_NO_LINK = {errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}

Records = dict[int, dict[str, Any]]


@dataclasses.dataclass(frozen=True)
class Form:
    """What differs between the functions whose ranks share this code."""

    name: str
    """The function a rank calls, as messages name it."""
    keys: tuple[str, ...]
    """The arguments a run records, in the order a difference is reported: the one a user
    changed first. A recorded argument missing here is still compared, and reported after these."""
    binsize: str
    """The recorded argument that holds the tracks' bin size."""
    function: str | None
    """The ``function`` of the records, which tells the staging directories of the forms apart.
    None for gtrack_create_from_model, whose records predate it and have none."""
    did: str = "wrote"
    """What the ranks did to the chromosomes, as messages say it."""
    check: Callable[[Records, dict[str, Any], str], None] | None = None
    """More checks of the records of all the ranks before they are published."""
    defaults: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    """The recorded arguments that records of earlier versions lack, from the plan of a run. A
    record leaves out those that have this value, and one without them is read as having it, so
    that the ranks of earlier versions, which know neither, and those of this one can make one
    run."""


WRITER = Form("gtrack_writer", function="gtrack_writer", binsize="binsize",
              keys=("tracks", "binsize", "world_size", "chroms", "sizes", "track_dirs", "description",
                    "overwrite", "attrs"))


def rank_args(rank: Any, world_size: Any, staging: Any, fn: str) -> tuple[int, int, Path] | None:
    """``(rank, world_size, staging)`` checked, or None when none of them is given."""
    from . import _model_vt

    given = [x is not None for x in (rank, world_size, staging)]
    if not any(given):
        return None
    if not all(given):
        raise ValueError(f"{fn}: rank, world_size and staging go together; give all three or none")
    if not _model_vt._positive_int(world_size):
        raise ValueError(f"{fn}: world_size must be a positive integer, got {world_size!r}")
    if (not isinstance(rank, numbers.Integral) or isinstance(rank, (bool, np.bool_))
            or not 0 <= int(rank) < int(world_size)):
        raise ValueError(f"{fn}: rank must be an integer from 0 to world_size - 1 ({int(world_size) - 1}), "
                         f"got {rank!r}")
    return int(rank), int(world_size), staging_path(staging, fn)


def staging_path(staging: Any, fn: str) -> Path:
    path = os.fspath(staging) if isinstance(staging, (str, os.PathLike)) else None
    if not isinstance(path, str) or not path:
        raise ValueError(f"{fn}: staging must be the path of a directory, got {staging!r}")
    return Path(os.path.abspath(path))


def outside_tracks(path: Path, fn: str) -> None:
    """Refuse a staging directory where a database scan would read it."""
    from . import _shared

    real = os.path.realpath(path)
    for root in (_shared._GROOT, _shared._UROOT):
        if root is None:
            continue
        tracks = os.path.realpath(os.path.join(root, "tracks"))
        if real == tracks or real.startswith(tracks + os.sep):
            raise ValueError(f"{fn}: the staging directory {path} is inside the tracks directory of the "
                             f"database {root}; give a directory outside it")


def run_of(tracks: list[str], world_size: int, description: str, overwrite: bool,
           attrs: dict[str, Any] | None, fn: str, **own: Any) -> dict[str, Any]:
    """The arguments of a run of ranks, as its records hold them: those every form records, and
    *own*, the arguments of the form."""
    from .intervals import gintervals_all
    from .tracks import _validate_track_name, _writer_attrs

    for t in tracks:
        _validate_track_name(t)
    if attrs is not None and not isinstance(attrs, dict):
        raise ValueError(f"{fn}: attrs must be a dict of attribute name -> value")
    if attrs and not all(isinstance(k, str) and k for k in attrs):
        raise ValueError(f"{fn}: attrs keys must be non-empty strings")
    genome = gintervals_all()
    run = {
        "track_dirs": track_dirs(tracks), "tracks": tracks, **own,
        "chroms": [str(c) for c in genome["chrom"]], "sizes": [int(e) for e in genome["end"]],
        "world_size": world_size, "description": str(description), "overwrite": bool(overwrite),
        "attrs": _writer_attrs(tracks, attrs),
    }
    out: dict[str, Any] = json.loads(json.dumps(run))      # as a record reads back
    return out


def track_dirs(tracks: list[str]) -> list[str]:
    """The directories the tracks are created in, relative to the working database's root, so
    that a database mounted at another path on another node gives the same.

    Links are not followed below the root as gdb_init was given it: a tracks/ that links to
    other storage by an absolute path is still tracks/, wherever the root is mounted. After
    gdir_cd the working directory is a resolved path; one inside the resolved tracks/ is
    named from there. Any other directory (a user root) is relative to the resolved root."""
    from . import _shared
    from .tracks import _track_dir_for_create

    root = os.path.abspath(str(_shared._GROOT))
    tracks_dir = os.path.realpath(os.path.join(root, "tracks"))
    out = []
    for t in tracks:
        path = os.path.abspath(_track_dir_for_create(t))
        real = os.path.realpath(path)
        if path.startswith(root + os.sep):
            out.append(os.path.relpath(path, root))
        elif real.startswith(tracks_dir + os.sep):
            out.append(os.path.join("tracks", os.path.relpath(real, tracks_dir)))
        else:
            out.append(os.path.relpath(real, os.path.realpath(root)))
    return out


def write_json(path: Path, name: str, obj: Any) -> None:
    """Write ``path / name`` whole or not at all: other processes read it at any time."""
    from .tracks import _fsync_dir

    tmp = path / f".{name}.{secrets.token_hex(6)}"
    try:
        with open(tmp, "w") as f:
            json.dump(obj, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path / name)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    _fsync_dir(path)


def records(path: Path, form: Form, fn: str) -> Records:
    """The records of the ranks in a staging directory, by rank. Any file a rank did not write is
    an error: the directory is someone else's. So is a record of a rank of another form."""
    out: Records = {}
    for entry in sorted(os.listdir(path)):
        if not _STAGING_ENTRY.fullmatch(entry):
            raise ValueError(f"{fn}: {path} holds {entry!r}, which {form.name} did not write; "
                             "give a new or empty staging directory")
        m = _RECORD.fullmatch(entry)
        if m is None:
            continue
        rank = int(m.group(1))
        try:
            with open(path / entry) as f:
                rec = json.load(f)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{fn}: cannot read {path / entry}: {exc}") from None
        data = _DATA.fullmatch(str(rec.get("data"))) if isinstance(rec, dict) else None
        if (data is None or int(data.group(1)) != rank or rec.get("format") != _STAGING_FORMAT
                or rec.get("rank") != rank or not isinstance(rec.get("plan"), dict)):
            raise ValueError(f"{fn}: {path / entry} is not a record of this version of {form.name}")
        if rec.get("function") != form.function:
            other = rec.get("function") or "gtrack_create_from_model"
            raise ValueError(f"{fn}: {path} holds the files of a run of {other}, not of {form.name} "
                             f"({other}_finish publishes them); give another staging directory")
        if form.defaults is not None:
            for key, value in form.defaults(rec["plan"]).items():
                rec["plan"].setdefault(key, value)
        out[rank] = rec
    return out


def _recorded(run: dict[str, Any], form: Form) -> dict[str, Any]:
    """The arguments of a run as a record holds them: without those that have their default."""
    defaults = {} if form.defaults is None else form.defaults(run)
    return {k: v for k, v in run.items() if k not in defaults or v != defaults[k]}


def differs(theirs: dict[str, Any], ours: dict[str, Any], form: Form, who: str, us: str) -> str:
    """The first argument two runs differ in, as a phrase."""
    keys = [*form.keys, *sorted((set(theirs) | set(ours)) - set(form.keys))]
    key = next(k for k in keys if theirs.get(k) != ours.get(k))
    a, b = theirs.get(key), ours.get(key)
    if len(repr(a)) + len(repr(b)) <= 100:
        return f"{who} has {key} {a!r}, {us} {b!r}"
    return f"{who} and {us} differ in {key}"


def published(path: Path) -> str | None:
    """How the finish call described the publication of a staging directory, or None."""
    try:
        with open(path / "finished.json") as f:
            done = json.load(f)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, ValueError):
        return f"{path} was already published"
    if not isinstance(done, dict):
        return f"{path} was already published"
    return (f"{path} was already published on {done.get('date')}, as the tracks "
            f"{', '.join(map(str, done.get('tracks', [])))}")


@contextlib.contextmanager
def rank_files(form: Form, run: dict[str, Any], rank: int, path: Path, fn: str,
               share: list[str] | None = None, groot: str | None = None) -> Iterator[Any]:
    """A writer of this rank's chromosomes of the tracks of *run*, into a directory of its own in
    *path*.

    The rank's record says it is running from the start of the block and done at its end, with
    the chromosomes written, in the order of *share* (the chromosomes the rank was given, also
    recorded) or else of the genome. A block that raises removes the rank's files and records
    the failure. A block that ends in another process than the one that started it raises and
    leaves the files and the record to that process. With *groot*, a write needs that database
    to be the working one, as in :func:`gtrack_writer`.
    """
    from . import _shared
    from .tracks import _check_writer_pid, _ensure_track_absent, _fsync_tree, _track_dir_for_create, _TrackWriter

    if os.path.lexists(path) and not path.is_dir():
        raise ValueError(f"{fn}: staging must be a directory, but {path} is not one")
    held = records(path, form, fn) if path.is_dir() else {}
    done = published(path)
    if done is not None:
        raise ValueError(f"{fn}: {done}; give another staging directory")
    for r, rec in sorted(held.items()):
        if rec["plan"] != run:
            raise ValueError(f"{fn}: {path} holds the files of a run with other arguments: "
                             f"{differs(rec['plan'], run, form, f'its rank {r}', 'this call')}. Give another "
                             "staging directory, or remove this one if that run is abandoned")
    tracks = run["tracks"]
    for t in tracks:    # what the publication would refuse (_stage_tracks), before the rank writes
        if not (run["overwrite"] and os.path.lexists(_track_dir_for_create(t))):
            _ensure_track_absent(t)
    with _shared._with_umask():
        path.mkdir(parents=True, exist_ok=True)
    data = path / f"rank-{rank}.{secrets.token_hex(6)}"
    pid = os.getpid()
    record = {"format": _STAGING_FORMAT, "rank": rank, "plan": _recorded(run, form), "data": data.name,
              "state": "running", "host": socket.gethostname(), "pid": pid}
    if form.function is not None:
        record["function"] = form.function
    writer = None
    recorded = False
    try:
        # the directory exists before the record names it, so a record that names a directory
        # that is gone is that of a run whose files were removed (replaced_by)
        with _shared._with_umask():
            for t in tracks:
                (data / t).mkdir(parents=True)
        write_json(path, f"rank-{rank}.json", record)
        recorded = True
        remove_data(path, rank, keep=data.name)    # this rank's earlier runs: it starts over
        writer = _TrackWriter(tracks, [data / t for t in tracks], run[form.binsize], groot)
        yield writer
        _check_writer_pid(pid)
        _fsync_tree(data)
    except BaseException as exc:
        if os.getpid() != pid:      # a forked process: what it wrote is not in this writer
            raise
        if writer is not None:
            writer._close()
        shutil.rmtree(data, ignore_errors=True)
        if recorded:        # else the record, if any, is another run's
            newer = None
            with contextlib.suppress(Exception):
                newer = replaced_by(path, rank, data)
            if newer is None:
                with contextlib.suppress(Exception):
                    write_json(path, f"rank-{rank}.json",
                               {**record, "state": "failed", "error": f"{type(exc).__name__}: {exc}"})
            elif isinstance(exc, Exception):    # an interrupt stays an interrupt
                raise ValueError(replaced(fn, rank, path, newer)) from exc
        raise
    newer = replaced_by(path, rank, data)
    if newer is not None:
        shutil.rmtree(data, ignore_errors=True)
        raise ValueError(replaced(fn, rank, path, newer))
    end = {**record, "state": "done",
           "written": [c for c in (run["chroms"] if share is None else share) if c in writer._written]}
    if share is not None:
        end["chroms"] = share
    write_json(path, f"rank-{rank}.json", end)


def replaced_by(path: Path, rank: int, data: Path) -> dict[str, Any] | None:
    """The record of a run of *rank* that started after this one (whose files are *data*), or
    None if this run is the one to record its end: the record names *data*, cannot be read, or
    names a directory that is gone. A run creates its directory before its record names it, so a
    record that names a directory that is gone is that of a run whose files were removed: an
    earlier process that recorded its end as this run started and removed its files, or a later
    run replaced in turn."""
    try:
        with open(path / f"rank-{rank}.json") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    other = rec.get("data") if isinstance(rec, dict) else None
    if not isinstance(other, str) or other == data.name or _DATA.fullmatch(other) is None:
        return None
    return rec if (path / other).is_dir() else None


def replaced(fn: str, rank: int, path: Path, newer: dict[str, Any]) -> str:
    return (f"{fn}: rank {rank} was started again in {path} (on {newer.get('host')} as process "
            f"{newer.get('pid')}) while this process ran; that run replaces this one, whose files are "
            "removed and not recorded")


def remove_data(path: Path, rank: int | None = None, keep: str | None = None) -> None:
    """Remove the files of *rank* (of every rank if None) from the staging directory *path*,
    except the directory named *keep*."""
    for entry in os.listdir(path):
        m = _DATA.fullmatch(entry)
        if m is not None and (rank is None or int(m.group(1)) == rank) and entry != keep:
            shutil.rmtree(path / entry, ignore_errors=True)


def place(src: Path, dst: Path, size: int, link: bool, mode: int, fn: str) -> bool:
    """Put the staged file *src* at *dst*, a hard link if *link*, else a copy. Returns whether
    links work."""
    try:
        got = os.stat(src).st_size
    except FileNotFoundError:
        raise ValueError(f"{fn}: {src} is missing; run its rank again") from None
    if got != size:
        raise ValueError(f"{fn}: {src} holds {got} bytes, not {size}; run its rank again")
    if link:
        try:
            os.link(src, dst)
            return True
        except OSError as exc:
            if exc.errno not in _NO_LINK:
                raise
    shutil.copyfile(src, dst)
    os.chmod(dst, mode)
    return False


def publish(form: Form, staging: Any, fn: str) -> list[str]:
    """Create the tracks of the ranks of a run in *staging*, all of them or none: the body of
    the finish functions."""
    from . import _shared
    from .intervals import gintervals_all
    from .tracks import _end_writer, _stage_tracks, _TrackWriter

    _shared._checkroot()
    path = staging_path(staging, fn)
    if not path.is_dir():
        raise ValueError(f"{fn}: there is no directory {path}")
    held = records(path, form, fn)
    done = published(path)
    if done is not None:
        raise ValueError(f"{fn}: {done}")
    if not held:
        raise ValueError(f"{fn}: no rank of {form.name} has written to {path}")
    first = min(held)
    run = held[first]["plan"]
    for r, rec in sorted(held.items()):
        if rec["plan"] != run:
            raise ValueError(f"{fn}: the ranks in {path} were given different arguments: "
                             f"{differs(rec['plan'], run, form, f'rank {r}', f'rank {first}')}")
    world = run["world_size"]
    problems = []
    for r in range(world):
        got = held.get(r)
        if got is None:
            problems.append(f"rank {r} has not run")
        elif got.get("state") == "running":
            problems.append(f"rank {r} has not finished (it started on {got.get('host')} as process "
                            f"{got.get('pid')}, and is still running or was killed)")
        elif got.get("state") == "failed":
            problems.append(f"rank {r} failed ({got.get('error')})")
        elif got.get("state") != "done":
            problems.append(f"rank {r} is in an unknown state")
    if problems:
        raise ValueError(f"{fn}: the tracks of {path} cannot be created: {'; '.join(problems)}. Run "
                         f"{'that rank' if len(problems) == 1 else 'those ranks'} again, then {fn} again")

    if form.check is not None:
        form.check(held, run, fn)
    chroms, sizes = run["chroms"], run["sizes"]
    known = set(chroms)
    writer_of: dict[str, int] = {}
    for r in range(world):
        rec = held[r]
        written = rec.get("written")
        if (not isinstance(written, list) or not all(isinstance(c, str) for c in written)
                or len(set(written)) != len(written) or not set(written) <= known):
            raise ValueError(f"{fn}: the record of rank {r} does not list the chromosomes it wrote; run it again")
        if not (path / rec["data"]).is_dir():
            raise ValueError(f"{fn}: the files of rank {r} ({path / rec['data']}) are missing; run it again")
        for c in written:
            if c in writer_of:
                raise ValueError(f"{fn}: chromosome {c} was written by rank {writer_of[c]} and by rank {r}, "
                                 "but a chromosome is written by one rank at most; run one of them again "
                                 "without it")
            writer_of[c] = r

    groot = str(_shared._GROOT)
    genome = gintervals_all()
    if [str(c) for c in genome["chrom"]] != chroms or [int(e) for e in genome["end"]] != sizes:
        raise ValueError(f"{fn}: the chromosomes of the working database {groot} or their sizes are not "
                         f"those the ranks {form.did}; call gsetroot on the ranks' database first")
    tracks: list[str] = run["tracks"]
    for t, here, planned in zip(tracks, track_dirs(tracks), run["track_dirs"], strict=True):
        if here != planned:
            raise ValueError(f"{fn}: the track {t} would be created at {here} in the database, but the ranks "
                             f"ran for {planned}; call gdir_cd to the directory the ranks ran in")

    binsize = run[form.binsize]
    size_of = dict(zip(chroms, sizes, strict=True))
    with _stage_tracks(tracks, run["overwrite"]) as stage_dirs:
        writer = _TrackWriter(tracks, stage_dirs, binsize, groot)
        link = True
        for r in range(world):
            data = path / held[r]["data"]
            for chrom in held[r]["written"]:
                nbytes = 4 + 4 * -(-size_of[chrom] // binsize)
                for t, stage_dir in zip(tracks, stage_dirs, strict=True):
                    link = place(data / t / chrom, stage_dir / chrom, nbytes, link, writer._mode, fn)
                writer._written.add(chrom)
        _end_writer(writer, run["description"], run["attrs"])

    try:
        write_json(path, "finished.json", {"format": _STAGING_FORMAT, "tracks": tracks,
                                           "date": datetime.datetime.now().ctime(),
                                           "host": socket.gethostname()})
    except OSError as exc:
        warnings.warn(f"{fn}: the tracks were created, but {path} could not be marked as published "
                      f"({exc}); remove it", stacklevel=user_stacklevel())
    else:
        remove_data(path)      # the tracks hold them now
    return tracks
