"""Track listing, metadata, and creation/import helpers."""

from __future__ import annotations

import bz2
import contextlib
import contextvars
import csv
import datetime as _datetime
import errno
import fnmatch
import ftplib
import getpass as _getpass
import glob
import gzip
import io
import lzma
import math
import numbers
import os
import re
import secrets
import shutil
import stat
import struct
import sys
import tempfile
import threading
import warnings
import zipfile
import zlib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, cast, overload
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from . import _ranks, _shared, _vt_edits
from ._db_trash import (
    _STAGING_NAME,
    _attributes_lock,
    _gdb_staging_name,
    _gdb_trash,
    _gdb_trash_sweep_old,
    _is_writable,
    _is_writer_file,
    _namespace_publication_lock,
    _publication_locks,
    _read_file,
    _replaced_file,
    _retry_stale,
    _stat_file,
    _track_data_lock,
    _write_replaced_file,
)
from ._log import PymishaWarning, get_logger, user_stacklevel
from ._name_validation import validate_dotted_name
from ._safe_pickle import restricted_load, restricted_loads
from ._shared import (
    _check_flag,
    _check_intervals_strand,
    _checkroot,
    _df2pymisha,
    _import_fields,
    _import_text,
    _pm_dbreload,
    _preprocess_intervals_iterator,
    _pymisha,
    _track_names_set,
)
from ._types import Intervals, NumpyArray

_logger = get_logger(__name__)

# bgzip magic: gzip (1f 8b) with FLG byte 0x04 (FEXTRA set - bgzip block-size
# subfield). Plain gzip files have FLG=0x00 or 0x08, so byte 4 reliably
# distinguishes BAM from other gzip-compressed files.
_BGZF_MAGIC = b"\x1f\x8b\x08\x04"


def _is_bam_file(path: str, payload: bool = False) -> bool:
    """Return True if path begins with bgzip magic bytes (BAM detection).

    Works even when the file is not named .bam. With ``payload=True`` the
    decompressed stream must also start with ``BAM\\1``, which tells a BAM
    from bgzipped text (SAM, 10x fragments.tsv.gz). An empty file or a FIFO
    is not read (reading a FIFO would consume its stream). Returns False on
    any OSError (missing file, permission denied) so callers do not need to
    guard.
    """
    try:
        if os.stat(path).st_size == 0:
            return False
        with open(path, "rb") as fh:
            head = fh.read(4)
        if head != _BGZF_MAGIC:
            return False
        if not payload:
            return True
        with gzip.open(path, "rb") as gz:
            return gz.read(4) == b"BAM\x01"
    except (OSError, EOFError):
        return False


def _read_attributes_file(path: str, errors: str = "replace") -> dict[str, str]:
    """The attributes in a ``.attributes`` file (key\\0value\\0...), refused where R misha
    refuses it (GenomeTrack::load_attrs): when it ends within a value or before one, or holds an
    empty name or value or a name twice. Text after the last NUL that a name would start
    is left out, as in R. *errors*: what stands for bytes that are not UTF-8 (bytes.decode)."""
    parts = _read_file(path).split(b"\x00")
    rest = parts.pop()
    names, values = parts[::2], parts[1::2]
    if len(names) != len(values) or not all(parts) or len(set(names)) != len(names):
        raise ValueError(f"Invalid format of attributes file {path}")
    if rest:
        _logger.debug("%s ends within an attribute name: %r", path, rest)
    return {k.decode("utf-8", errors): v.decode("utf-8", errors)
            for k, v in zip(names, values, strict=True)}


def _load_track_attributes(track_name: str) -> dict[str, str]:
    """
    Load track attributes from .attributes file (binary) or .attributes.yaml.
    """
    return _load_attributes_at(_pymisha.pm_track_path(track_name))


# The number of tracks from which their attributes are read by several threads, and the threads
_ATTRIBUTE_READ_THREADS = (64, 16)


def _load_tracks_attributes(track_names: list[str]) -> list[dict[str, str]]:
    """_load_track_attributes of each track. Those of many tracks are read by several threads:
    on a network file system each read waits for the server. The error raised is that of the
    first track that has one, as when they are read in turn."""
    paths = [_pymisha.pm_track_path(name) for name in track_names]
    least, threads = _ATTRIBUTE_READ_THREADS
    if len(paths) < least:
        return [_load_attributes_at(path) for path in paths]

    def load(path: str) -> tuple[dict[str, str] | None, Exception | None]:
        try:
            return _load_attributes_at(path), None
        except Exception as exc:
            return None, exc

    loaded = _shared._map_threads(load, paths, threads)
    for _, exc in loaded:
        if exc is not None:
            raise exc
    return [cast(dict[str, str], attrs) for attrs, _ in loaded]


def _load_attributes_at(track_path: str | None, errors: str = "replace") -> dict[str, str]:
    """The attributes of the track whose directory is track_path (none for no directory)."""
    if not track_path:
        return {}

    try:
        return _read_attributes_file(os.path.join(track_path, ".attributes"), errors)
    except FileNotFoundError:
        pass

    attrs: dict[str, str] = {}
    yaml_path = os.path.join(track_path, ".attributes.yaml")
    if os.path.exists(yaml_path):
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            return attrs
        try:
            with open(yaml_path) as f:
                attrs = yaml.safe_load(f) or {}
        except yaml.YAMLError:
            pass

    return attrs


# Per-track "is computed?" cache, populated lazily by _check_computed_tracks.
# Maps track-name -> bool.  Invalidated by gdb_init / gdb_reload via
# _clear_computed_track_cache(); cheap enough to live as a module-global
# dict.  Even one cached lookup beats pm_track_info (~18 ms on hg38).
_COMPUTED_TRACK_CACHE: dict[str, bool] = {}

# Per-track "computer type supported?" cache for COMPUTED tracks (CT2_AREA /
# CT2_TEST -> True, CT2_POTENTIAL / CT2_TECHNICAL -> False).  Read once from
# the first per-chrom-pair file's Computer2D header.
_COMPUTED_TYPE_OK_CACHE: dict[str, bool] = {}

# Cache of "this expr tuple has already been validated as clean" — keyed by
# (frozenset(exprs), frozenset(vtrack_names)).  Avoids re-parsing the
# expression and re-touching the track_names set on every gextract/gscreen
# call inside a loop.
_CHECK_EXPRS_CACHE: set[tuple] = set()


def _clear_computed_track_cache() -> None:
    """Drop the _check_computed_tracks caches.  Called on db reload/unload."""
    _COMPUTED_TRACK_CACHE.clear()
    _COMPUTED_TYPE_OK_CACHE.clear()
    _CHECK_EXPRS_CACHE.clear()


def _is_computed_track_supported(track: str) -> bool:
    """Whether *track*'s embedded Computer2D type is one we can read.

    Reads the first per-chrom-pair file (or any chunk of the indexed
    track.dat) and inspects the Computer2D header byte at offset 4.
    Returns True for ``CT2_AREA`` / ``CT2_TEST`` (the ones the framework
    actually evaluates today), False otherwise.
    """
    cached = _COMPUTED_TYPE_OK_CACHE.get(track)
    if cached is not None:
        return cached
    import glob
    import os
    import struct

    from ._computer2d import _SUPPORTED_TYPES
    from ._quadtree import SIGNATURE_COMPUTED

    try:
        path = _pymisha.pm_track_path(track)
    except _pymisha.error:
        # "not a track" is the expected answer here; anything else (a bad
        # argument, a memory error) is not this probe's business.
        _logger.debug("no track path for %r; treating it as unsupported", track, exc_info=True)
        _COMPUTED_TYPE_OK_CACHE[track] = False
        return False

    # Indexed track: read the leading bytes of the first per-chunk record
    # in track.dat (each per-pair chunk starts with the signature header).
    candidates: list[str] = []
    indexed_dat = os.path.join(path, "track.dat")
    if os.path.exists(indexed_dat):
        candidates.append(indexed_dat)
    else:
        for entry in glob.glob(os.path.join(path, "*")):
            base = os.path.basename(entry)
            if base.startswith(".") or base.endswith(".idx"):
                continue
            if os.path.isfile(entry):
                candidates.append(entry)
    candidates.sort(key=os.path.getsize)
    for cand in candidates:
        try:
            with open(cand, "rb") as fh:
                head = fh.read(8)
        except OSError:
            continue
        if len(head) < 8:
            continue
        sig = struct.unpack_from("<i", head, 0)[0]
        if sig != SIGNATURE_COMPUTED:
            continue
        ct_type = struct.unpack_from("<i", head, 4)[0]
        ok = ct_type in _SUPPORTED_TYPES
        _COMPUTED_TYPE_OK_CACHE[track] = ok
        return ok

    _COMPUTED_TYPE_OK_CACHE[track] = False
    return False


def _check_computed_tracks(exprs: str | list[str]) -> None:
    """Check whether any track referenced in *exprs* is a COMPUTED track.

    COMPUTED tracks are a Hi-C normalization feature (PotentialComputer2D,
    TechnicalComputer2D) that is not yet implemented in pymisha.  This
    function parses one or more track expressions, resolves the physical
    track names they contain, and raises ``NotImplementedError`` if any of
    them has type ``"computed"``.

    Two caches keep tight loops cheap:
      1. :data:`_CHECK_EXPRS_CACHE`: once a particular (exprs, vtracks)
         pair has been validated clean, subsequent calls return immediately
         without touching pm_track_names or pm_track_info.
      2. :data:`_COMPUTED_TRACK_CACHE`: per-track is-computed result, so
         distinct expressions that mention the same track reuse the result.

    Both caches are cleared on ``gdb_init`` / ``gdb_reload`` /
    ``gdb_unload`` so they stay correct across db transitions.

    Parameters
    ----------
    exprs : str or list of str
        One or more track expressions to inspect.

    Raises
    ------
    NotImplementedError
        If any referenced track is of type ``"computed"``.
    """
    if isinstance(exprs, str):
        exprs = [exprs]

    vtrack_names = frozenset(_shared._VTRACKS.keys())
    cache_key = (tuple(exprs), vtrack_names)
    if cache_key in _CHECK_EXPRS_CACHE:
        return

    from .expr import _parse_expr_vars

    track_names = _track_names_set()

    all_tracks: set[str] = set()
    for expr in exprs:
        _, expr_tracks, _, _ = _parse_expr_vars(expr, track_names, vtrack_names)
        all_tracks.update(expr_tracks)

    for tname in sorted(all_tracks):
        cached = _COMPUTED_TRACK_CACHE.get(tname)
        if cached is None:
            try:
                info = _pymisha.pm_track_info(tname, False, True)
            except _pymisha.error:
                # The token is not a track name (a vtrack, a numpy call, ...).
                _logger.debug("no track info for %r; not a COMPUTED track", tname, exc_info=True)
                _COMPUTED_TRACK_CACHE[tname] = False
                continue
            cached = info.get("type") == "computed"
            _COMPUTED_TRACK_CACHE[tname] = cached
        # COMPUTED tracks backed by CT2_AREA / CT2_TEST are readable in pymisha
        # now; CT2_POTENTIAL / CT2_TECHNICAL still need their C++ port
        # (deferred).  Consult the on-disk Computer2D header to pick the
        # right behaviour.
        if cached and not _is_computed_track_supported(tname):
            raise NotImplementedError(
                f"COMPUTED track '{tname}' uses an unsupported Computer2D "
                "type (PotentialComputer2D / TechnicalComputer2D not yet "
                "ported). Consider using R misha for this workflow."
            )

    # All tracks clean — remember this expression set so the next call short-circuits.
    _CHECK_EXPRS_CACHE.add(cache_key)


def _resolve_vtracks_for_cpp_expr(expr: str, caller: str) -> dict | None:
    """Build the vtracks spec dict that the C++ track-create scanner needs.

    Track-creating C++ entry points (``pm_track_create_expr``, ``pm_modify``,
    ``pm_smooth``) accept an optional ``vtracks`` argument that mirrors the
    one ``pm_extract`` already uses.  This helper inspects *expr*, finds the
    virtual tracks it references, verifies they are all C++-eligible, and
    returns the spec dict to forward.  Returns ``None`` when the expression
    does not reference any vtracks (fast path: no extra work in C++).

    Parameters
    ----------
    expr : str
        Track expression about to be handed to the C++ scanner.
    caller : str
        Calling function name (``"gtrack_create"`` etc.) used in the error
        message so users can see which entry point complained.

    Raises
    ------
    NotImplementedError
        If *expr* references a vtrack that the C++ scanner cannot evaluate
        (one with a non-C++ function).  These vtracks still work through ``gextract``; users can
        materialise the values and write them via ``gtrack_create_sparse``
        / ``gtrack_create_dense``.
    """
    from .expr import _parse_expr_vars
    from .extract import _build_vtracks_dict, _can_vtracks_use_cpp

    vtrack_names = frozenset(_shared._VTRACKS.keys())
    if not vtrack_names:
        return None

    track_names = _track_names_set()
    _, _, used_vtracks, _ = _parse_expr_vars(expr, track_names, vtrack_names)
    if not used_vtracks:
        return None

    computed = sorted(vt for vt in used_vtracks if _shared._VTRACKS[vt].get("kind") in ("model", "function"))
    if computed:     # left for the Python path by _model_vt.prepared
        raise NotImplementedError(
            f"{caller}: virtual track(s) {computed} on a model or function source cannot be "
            "written where the shifted iterator intervals overlap. Workaround: materialise the "
            "values with gextract and write them via gtrack_create_sparse / gtrack_create_dense."
        )
    if not _can_vtracks_use_cpp(used_vtracks):
        bad = sorted(used_vtracks)
        raise NotImplementedError(
            f"{caller}: expression references virtual track(s) {bad} that "
            "use features not yet supported in the track-creating C++ path "
            "(non-aggregation functions). Workaround: materialise the values with gextract "
            "and write them via gtrack_create_sparse / gtrack_create_dense."
        )

    return _build_vtracks_dict(used_vtracks)


def gtrack_ls(*patterns: str, pattern: str | None = None, ignore_case: bool = False, perl: bool = False,
              fixed: bool = False, use_bytes: bool = False, db: str | None = None,
              **attr_filters: str) -> list[str] | None:
    """
    Return a list of track names in the Genomic Database.

    Returns track names that match all supplied patterns. Name patterns are
    applied as regex searches against track names. Attribute patterns are
    matched against the corresponding track attribute values. Multiple
    patterns are applied conjunctively (all must match).

    Parameters
    ----------
    *patterns : str
        Regex patterns to filter track names. Each pattern is applied
        sequentially; only tracks matching all patterns are returned.
    pattern : str, optional
        One more name pattern, given by name, as R's ``pattern =``: the
        same as a pattern given by position (``gtrack_ls("den")`` and
        ``gtrack_ls(pattern="den")`` are the same). So, as in R, a track
        attribute named "pattern" cannot be filtered by keyword.
    ignore_case : bool, default False
        If True, pattern matching is case-insensitive.
    perl : bool, default False
        Accepted as in R: the patterns are Python regular expressions
        either way, a dialect close to R's ``perl = TRUE``; POSIX classes
        such as ``[[:digit:]]`` stand for their ASCII characters.
    fixed : bool, default False
        If True, each pattern is a string searched for as it is, not a
        regular expression; *ignore_case* and *perl* are then ignored with
        a warning, as in R.
    use_bytes : bool, default False
        If True, patterns and names are matched as their UTF-8 bytes (R's
        ``useBytes``).
    db : str, optional
        Only the tracks of this database or dataset (a path, normalized), as
        :func:`gtrack_dataset` reports them.
    **attr_filters : str
        Keyword arguments of the form ``attribute_name=pattern`` where
        underscores in the keyword are converted to dots for the attribute
        lookup (e.g., ``created_by="sparse"`` matches attribute
        ``created.by``). They are matched with the same options as the
        name patterns. The argument names above (``pattern``, ``perl``,
        ``fixed``, ``use_bytes``, ...) are not attribute filters.

    Returns
    -------
    list of str or None
        Sorted list of matching track names, or None if no tracks match.

    Raises
    ------
    ValueError
        If a regex pattern is invalid.
    TypeError
        If *perl*, *fixed* or *use_bytes* is not True or False.

    See Also
    --------
    gtrack_exists : Test whether a single track exists.
    gtrack_info : Get metadata for a track.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_ls()  # doctest: +SKIP
    ['array_track', 'dense_track', 'rects_track', 'sparse_track', 'subdir.dense_track2']
    >>> pm.gtrack_ls("dense")  # doctest: +SKIP
    ['dense_track', 'subdir.dense_track2']
    >>> pm.gtrack_ls(created_by="create_sparse")  # doctest: +SKIP
    ['sparse_track']
    """
    _checkroot()
    tracks = _shared._track_names_list()   # (never returned itself: a new list below)

    if tracks is None or len(tracks) == 0:
        return None

    if db is not None:
        from .dataset import _normalize_path
        db = _normalize_path(db)
        tracks = [t for t in tracks if _normalize_path(gtrack_dataset(t) or "") == db]
        if not tracks:
            return None

    options = {"ignore_case": ignore_case, "perl": perl, "fixed": fixed, "use_bytes": use_bytes}
    for pat in [*patterns, *([] if pattern is None else [pattern])]:
        try:
            matches = _shared._name_matcher(pat, **options)
        except re.error as e:
            raise ValueError(f"Invalid regex pattern '{pat}': {e}") from e
        tracks = [t for t in tracks if matches(t)]

    if not tracks:
        return None

    if attr_filters:
        converted_filters: dict[str, Any] = {}
        for key, pat in attr_filters.items():
            attr_name = key.replace('_', '.')
            try:
                converted_filters[attr_name] = _shared._name_matcher(pat, **options)
            except re.error as e:
                raise ValueError(f"Invalid regex pattern '{pat}' for attribute '{attr_name}': {e}") from e
        filtered_tracks: list[str] = []
        for track, attrs in zip(tracks, _load_tracks_attributes(tracks), strict=True):
            all_match = True
            for attr_name, matches in converted_filters.items():
                if not matches(str(attrs.get(attr_name, ""))):
                    all_match = False
                    break

            if all_match:
                filtered_tracks.append(track)

        tracks = filtered_tracks

    if not tracks:
        return None

    return list(tracks)


def gtrack_dbs(track: str | list[str], dataframe: bool = False) -> dict[str, list[str]] | pd.DataFrame:
    """
    Return database root(s) containing the given track(s).

    For each track name, searches the current database root and all
    loaded dataset roots to find which databases contain the track, in
    that order. In a subdirectory set by :func:`gdir_cd`, only the database
    holding that subdirectory is searched. A track that no database holds
    gets an empty list (no row in the DataFrame).

    Parameters
    ----------
    track : str or list of str
        Track name(s) to look up.
    dataframe : bool, default False
        If True, return a DataFrame with columns ``track`` and ``db``.
        If False, return a dict mapping track names to lists of database paths.

    Returns
    -------
    dict or DataFrame
        If *dataframe* is False, a dict ``{track_name: [db_path, ...]}``.
        If *dataframe* is True, a DataFrame with columns ``track`` and ``db``.

    See Also
    --------
    gtrack_ls : List available tracks.
    gtrack_exists : Test whether a track exists.
    gintervals_dbs : Same for interval sets.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_dbs("dense_track")  # doctest: +ELLIPSIS
    {'dense_track': ['.../trackdb/test']}
    >>> pm.gtrack_dbs(["dense_track", "no_such_track"], dataframe=True)["track"].tolist()
    ['dense_track']
    """
    _checkroot()

    tracks = [track] if isinstance(track, str) else list(track)

    assert _shared._GROOT is not None
    all_dbs = [_shared._GROOT] + list(_shared._GDATASETS)
    # in a subdirectory (gdir_cd), a name is the one under it, in the database holding it
    if _shared._gwd_is_subdir():
        all_dbs = [db for db in all_dbs if db == _shared._gwd_db()]

    result = {}
    for t in tracks:
        dbs = [db for db in all_dbs if _track_dir(t, db).exists()]
        result[t] = dbs

    if dataframe:
        rows_track = []
        rows_db = []
        for t, dbs in result.items():
            for db in dbs:
                rows_track.append(t)
                rows_db.append(db)
        import pandas as pd
        return pd.DataFrame({"track": rows_track, "db": rows_db})

    return result


def gtrack_info(track: str, validate: bool = False) -> dict[str, Any]:
    """
    Return metadata about a track.

    Returns a dictionary containing track properties such as type,
    dimensions, bin size, total size in bytes, and any user-defined
    attributes. The fields vary depending on the track type (Dense,
    Sparse, Array, Rectangles, Points).

    Parameters
    ----------
    track : str
        Track name.
    validate : bool, default False
        If True and the track is in the indexed format, its index file
        (``track.idx``) is first read afresh and checked (header, entries,
        checksum), as R's ``validate = TRUE``; a corrupt index is an error.
        Nothing is written. The index of a 2D track is checked as one, where
        R checks every index as a 1D track's (and so fails on a 2D one).

    Returns
    -------
    dict
        Dictionary of track properties. Common keys include ``"type"``
        (``"dense"``, ``"sparse"``, ``"array"``, ``"rectangles"``, ``"points"``),
        ``"dimensions"`` (1 or 2), ``"size_in_bytes"``, ``"format"``
        (``"indexed"`` or ``"per-chromosome"``), ``"bin_size"`` (dense tracks
        only) and ``"attributes"`` (dict of the track's attributes, if any).

    Raises
    ------
    ValueError
        If the track does not exist.
    pymisha.error
        With *validate*, if the track's index is corrupt.

    See Also
    --------
    gtrack_exists : Test whether a track exists.
    gtrack_ls : List available tracks.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_info("dense_track")  # doctest: +SKIP
    {'type': 'dense', 'dimensions': 1, ...}
    >>> pm.gtrack_info("sparse_track")  # doctest: +SKIP
    {'type': 'sparse', 'dimensions': 1, ...}
    """
    _checkroot()
    info = _track_core_info(track, validate=validate)
    attrs = _load_track_attributes(track)
    if attrs:
        info['attributes'] = attrs
    return info


_TRACK_DIMS_MEMO: contextvars.ContextVar[dict[str, int] | None] = contextvars.ContextVar(
    "_TRACK_DIMS_MEMO", default=None)


# The implicit iterators of expressions (extract._implicit_iterator) within _memo_track_dims
_IMPLICIT_ITERATOR_MEMO: contextvars.ContextVar[dict[tuple[str, ...], Any] | None] = contextvars.ContextVar(
    "_IMPLICIT_ITERATOR_MEMO", default=None)


@contextlib.contextmanager
def _memo_track_dims():
    """Within the block, _track_dims reads each track's header once, and the implicit iterator
    of the same expressions is found once."""
    if _TRACK_DIMS_MEMO.get() is not None:
        yield
        return
    token = _TRACK_DIMS_MEMO.set({})
    itoken = _IMPLICIT_ITERATOR_MEMO.set({})
    try:
        yield
    finally:
        _IMPLICIT_ITERATOR_MEMO.reset(itoken)
        _TRACK_DIMS_MEMO.reset(token)


def _track_dims(track: str) -> int:
    """The dimensions of a track (1 or 2), as gtrack_info gives them, without its attributes; 0
    if there is no track of that name."""
    memo = _TRACK_DIMS_MEMO.get()
    if memo is not None and track in memo:
        return memo[track]
    dims = _pymisha.pm_track_dimensions(track) if _track_exists(track) else 0
    if dims < 0:    # an unreadable 2D header: as gtrack_info reports it
        dims = int(_track_core_info(track, brief=True).get("dimensions", 1) or 1)
    if memo is not None:
        memo[track] = dims
    return dims


def _track_core_info(track: str, validate: bool = False, brief: bool = False) -> dict[str, Any]:
    """gtrack_info without the attributes, with its errors. brief: only ``type``,
    ``dimensions``, ``format`` and (Dense) ``bin_size``, as gtrack_info gives them, without the
    size of the files, which stats each of them (455 for a track of hg38)."""
    _checkroot()
    info: dict[str, Any] = dict(_pymisha.pm_track_info(track, validate, brief))

    if 'attributes_path' in info:
        del info['attributes_path']

    # Check for 2D indexed format: the C++ engine may misidentify a 2D
    # indexed track as 1D sparse because it doesn't know about the 2D
    # index magic.  Read the track.idx header to detect this and override.
    if info.get('format') == 'indexed':
        track_path = _pymisha.pm_track_path(track)
        idx_path = os.path.join(track_path, 'track.idx')
        if os.path.exists(idx_path):
            try:
                with open(idx_path, 'rb') as f:
                    magic = f.read(8)
                if magic == b'MISHT2D\x00':
                    # This is a 2D indexed track.  Read type from header.
                    # NB: `struct` must stay the module-level import (tracks.py:20).
                    # A function-local `import struct` here makes the name local to
                    # gtrack_info, so the `except (OSError, struct.error)` below
                    # cannot even be evaluated when open() fails before this line.
                    with open(idx_path, 'rb') as f:
                        f.seek(12)  # skip magic(8) + version(4)
                        track_type_int = struct.unpack('<I', f.read(4))[0]
                    info['type'] = 'points' if track_type_int == 1 else 'rectangles'
                    info['dimensions'] = 2
            except (OSError, struct.error):
                # A truncated or unreadable track.idx: report the track as the
                # C++ engine sees it (1D sparse), but say so - the misreport is
                # otherwise indistinguishable from a genuinely 1D track.
                _logger.warning("could not read the 2D header of %s; reporting %r as the engine "
                                "sees it", idx_path, track, exc_info=True)
    return info


@overload
def gtrack_dataset(track: str) -> str | None: ...
@overload
def gtrack_dataset(track: list[str]) -> list[str | None]: ...
def gtrack_dataset(track: str | list[str]) -> str | None | list[str | None]:
    """
    Return the database root path that contains a track.

    When multiple databases are connected, this identifies which database
    a track belongs to by returning the filesystem path of that database
    root.

    Parameters
    ----------
    track : str or list of str
        Track name, or a list of names.

    Returns
    -------
    str, None or list
        Absolute filesystem path of the database root containing the track,
        None for a track that does not exist; a list of them for a list of names.

    Raises
    ------
    ValueError
        If track is None.

    See Also
    --------
    gtrack_info : Get full metadata for a track.
    gtrack_ls : List available tracks.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_dataset("dense_track")  # doctest: +SKIP
    '.../trackdb/test'
    """
    if track is None:
        raise ValueError("track cannot be None")
    _checkroot()
    if not isinstance(track, str):
        return [gtrack_dataset(t) for t in track]
    result: str | None = _pymisha.pm_track_dataset(track)
    # in a subdirectory (gdir_cd), the names under it are the database's holding it
    if result is not None and _shared._gwd_is_subdir():
        return _shared._gwd_db()
    return result


@_shared._with_umask()   # database writes carry misha's permissions
def _save_track_attributes(track_name: str, attrs: dict[str, str], errors: str = "strict") -> None:
    """
    Save track attributes to the .attributes file (binary format).
    """
    track_path = _pymisha.pm_track_path(track_name)
    if not track_path:
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track_name}' does not exist", track_name))

    bin_path = os.path.join(track_path, ".attributes")

    # Filter out empty values (empty means delete attribute).
    # Keep falsy-but-valid values like 0 and False.
    attrs = {k: v for k, v in attrs.items() if v is not None and v != ""}

    if not attrs:
        # If no attributes, remove the file if it exists
        with contextlib.suppress(FileNotFoundError):
            os.remove(bin_path)
        return

    _write_attributes_file(bin_path, attrs, errors)


@contextlib.contextmanager
def _changed_track_attributes(track_name: str):
    """The attributes of a track, for the body to change: read under the lock of the file
    (`_attributes_lock`), and written, if they changed, before it is released. Bytes that are not
    UTF-8 (of an old R session) are kept as they are in the file (surrogateescape)."""
    track_path = _pymisha.pm_track_path(track_name)
    if not track_path:
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track_name}' does not exist", track_name))
    with _attributes_lock(os.path.join(track_path, ".attributes")):
        attrs = _load_attributes_at(track_path, "surrogateescape")
        old = dict(attrs)
        yield attrs
        if attrs != old:
            _save_track_attributes(track_name, attrs, "surrogateescape")


def _check_attributes_writable(track: str) -> None:
    """Raise PermissionError if the attributes of a track cannot be written."""
    path = os.path.join(_pymisha.pm_track_path(track), ".attributes")
    path = os.path.realpath(path) if os.path.islink(path) else path
    for p in (path, os.path.dirname(path)):   # the file is replaced through its directory
        if _stat_file(p) is not None and not _is_writable(p):
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), p)


def _write_attributes_file(path: str | Path, attrs: dict[str, str], errors: str = "strict") -> None:
    """Write (replace) a ``.attributes`` file: key\\0value\\0key\\0value\\0..., sorted by key."""
    _shared._check_attribute_text(*(str(s) for item in attrs.items() for s in item), errors=errors)
    data = b"".join(s.encode("utf-8", errors) + b"\x00"
                    for key, value in sorted(attrs.items()) for s in (key, str(value)))
    _write_replaced_file(path, data)


def _track_exists(track_name: str) -> bool:
    """Check if a track exists."""
    track_path = _pymisha.pm_track_path(track_name)
    return track_path is not None and track_path != ""


def _validate_track_name(track: str) -> None:
    validate_dotted_name(track, "track name")


def _validate_track_var_name(var: str) -> None:
    if not isinstance(var, str) or not var:
        raise ValueError("var must be a non-empty string")
    if "\x00" in var:
        raise ValueError("var must not contain NUL bytes")
    if os.path.isabs(var):
        raise ValueError("var must be a relative name")
    if var in {".", ".."}:
        raise ValueError("var cannot be '.' or '..'")
    if ".." in var.split("/"):
        raise ValueError("var cannot contain path traversal components")
    if os.sep in var or (os.altsep and os.altsep in var):
        raise ValueError("var must not contain path separators")


def _target_root() -> str | None:
    """The database a new track is written in: the user root when one is set and the
    working directory is the working database's tracks/, the database the working directory
    is in otherwise (the working database when it is in none)."""
    if _shared._GROOT is None:
        return None
    _shared._check_writable()
    if _shared._gwd_is_subdir():
        return _shared._gwd_db() or _shared._GROOT
    # the working directory is the tracks/ of the working database, the user root or a dataset
    root = _shared._path_db(_shared._GWD) or _shared._GROOT
    return _shared._UROOT if _shared._UROOT and root == _shared._GROOT else root


def _track_dir_for_create(track: str) -> Path:
    """The directory a new track is created in: under the working directory (R misha's GWD),
    or the user root's tracks/ when one is set and the working directory is the working
    database's tracks/."""
    if _shared._GROOT is None:
        raise ValueError("Database not initialized. Call gdb_init() first.")
    _shared._check_writable()
    track_dir = Path(_pymisha.pm_new_track_path(track))
    # In a subdirectory (gdir_cd), a track of an indexed working database is written in the
    # session's chromosome ids, so only into a loaded database that uses them: not through a
    # link or into a database kept below the working directory, nor into a dataset of unknown
    # order (R's .gconfirmtrackcreate)
    if (_shared._gwd_is_subdir() and _db_is_indexed(_shared._GROOT)
            and not _shared._same_order(_shared._path_db(track_dir))):
        raise ValueError(
            f"Track {track} would be written into a database that may number the chromosomes "
            "differently from this session; create it in a session of that database."
        )
    return track_dir


def _track_dir(track: str, db: str | None = None) -> Path:
    """R misha's ``.track_dir``: the directory of a track in database db (default: the one
    it is listed in), by a name relative to the database's tracks/, or to the working
    directory when that is a subdirectory of it (gdir_cd). A name not listed is under the
    working directory."""
    if db is None and not _shared._gwd_is_subdir():
        db = gtrack_dataset(track)
    return Path(_shared._names_dir(db)) / f"{track.replace('.', '/')}.track"


def _db_is_indexed(root: str | None) -> bool:
    if not root:
        return False
    seq_dir = Path(root) / "seq"
    return (seq_dir / "genome.idx").exists() and (seq_dir / "genome.seq").exists()


# Threads of the steps taken for each file of a track directory (_each_file): on a network
# filesystem a step costs a round trip to the server, and threads overlap the round trips
_FILE_THREADS = 8


def _each_file(work: Callable[[Any], Any], files: list[Any]) -> list[Any]:
    """work(file) for each of *files*, in their order; many files, on _FILE_THREADS threads.
    The first exception of a file, in their order, is raised."""
    if len(files) <= 2 * _FILE_THREADS:
        return [work(file) for file in files]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(_FILE_THREADS) as pool:
        return list(pool.map(work, files))


def _fsync_file(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_entry(entry: os.DirEntry[str]) -> str | None:
    """_fsync_tree's step for an entry of a directory: a regular file is synced; the path of a
    directory (for its own walk), None for anything else."""
    if entry.is_symlink():
        return None
    if entry.is_dir(follow_symlinks=False):
        return entry.path
    if entry.is_file(follow_symlinks=False):
        _fsync_file(entry.path)
    return None


def _fsync_tree(path: Path) -> None:
    """Force a staged directory tree to stable storage: its files, then its directories.

    os.rename() is atomic against other *processes* - a killed writer leaves
    either the old track or nothing - but it says nothing about stable storage.
    The file contents and the directory entry naming them are two independent
    sets of dirty pages with no ordering between them, so after a power loss or a
    kernel panic a committed track name can point at data that never left the
    page cache: the exact half-written state the staging exists to prevent, with
    no error and no marker.

    Files before the directory naming them, children before parents, so a
    surviving directory entry always points at synced data. Symbolic links are
    passed over.

    Cost: on NFS the data is already on the server when the writer closes the
    file (close-to-open consistency), so what remains is the round trips of
    reaching each file again, a few per file and 1 to 30 ms each on a busy
    server: seconds for the 455 files of a per-chromosome track of hg38. Hence
    the entries are typed from the directory listing where the filesystem gives
    the type (one stat less per file), and the entries of a large directory are
    handled on several threads. On local ext4, ~0.35s per GB. See misha 5.11.24.

    Failures are not swallowed: EIO and ENOSPC from fsync are precisely the case
    where completing the rename would publish a damaged track under a live name.
    """
    with os.scandir(path) as it:
        entries = sorted(it, key=lambda e: e.name)
    for subdir in _each_file(_fsync_entry, entries):
        if subdir is not None:
            _fsync_tree(Path(subdir))
    _fsync_dir(path)


def _fsync_dir(path: Path) -> None:
    """fsync a directory entry. EINVAL means the filesystem does not implement
    it, which is "unsupported", not "lost data"."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno != errno.EINVAL:
            raise
    finally:
        os.close(fd)


# .stat: the lstat of the last track directory this thread put in place (_atomic_track_create)
_last_created = threading.local()


def _trash_own_track(track_dir: Path, created: os.stat_result) -> bool:
    """_gdb_trash of the track at *track_dir* if it is the directory *created* (its lstat when it
    was put there), not one another session has put at that name since. Returns False only if
    the directory is still there."""
    try:
        if not os.path.samestat(created, track_dir.lstat()):
            return True
    except FileNotFoundError:
        return True
    return _gdb_trash(track_dir, async_unlink=True) or not track_dir.exists()


@contextlib.contextmanager
def _removed_if_fails(track: str):
    """Remove *track* if the block, which creates it, fails after it was put in place. A track of
    that name that the block did not create, such as one that another session created during the
    block, stays."""
    track_dir = _track_dir_for_create(track)
    _last_created.stat = None
    try:
        yield
    except BaseException:
        created = _last_created.stat
        if created is not None:
            _trash_own_track(track_dir, created)
            _pm_dbreload(_target_root(), tracks=[track])
        raise


@contextlib.contextmanager
def _atomic_track_create(track: str):
    """Run a track-create body atomically: tmp dir + rename on success.

    Yields the tmp directory the writer should mkdir into. While the
    context is active, the C++ create_dir_override slot is set so
    pm_track_create_* writers target the tmp path; Python-side writers
    must use the yielded path explicitly. On clean exit, the tmp dir is
    renamed to the final track dir (so concurrent gdb scans never see a
    partial track). On exception (including KeyboardInterrupt) the tmp
    dir is trashed and the original exception is re-raised. Pre-checks
    that the track does not already exist before doing any work.
    Mirrors R misha .gtrack.create_atomic (R 5.6.30 a7f6bb95, 81635130).
    """
    _ensure_track_absent(track)

    track_dir = _track_dir_for_create(track)
    parent = track_dir.parent
    with _shared._with_umask():
        parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = parent / _gdb_staging_name(track_dir.name)

    _pymisha.pm_set_create_dir_override(str(tmp_dir))
    try:
        yield tmp_dir
        if not tmp_dir.exists():
            raise RuntimeError(
                f"track writer did not produce expected directory: {tmp_dir}"
            )
        # Durability, not just atomicity: sync the staged tree before the
        # rename and the parent directory after it, so nothing is published
        # before what it references is on stable storage.
        _fsync_tree(tmp_dir)
        created = tmp_dir.lstat()
        os.rename(tmp_dir, track_dir)
        _last_created.stat = created
        _fsync_dir(parent)
        # Drop any index cached for this path in a previous track lifecycle:
        # "rm <track>; create <track>" otherwise routes reads through the old
        # layout (e.g. a track.dat that no longer exists).
        _shared._invalidate_dir_cache(track_dir)
    except BaseException:
        # Deliberately BaseException, not Exception: a Ctrl-C in the middle of
        # a track write must still take the half-written directory with it.
        # Nothing is swallowed - the exception is re-raised unchanged.
        _gdb_trash(tmp_dir, async_unlink=True)
        raise
    finally:
        _pymisha.pm_clear_create_dir_override()


def _normalize_intervals_df(intervals: Any, strict: bool = True) -> pd.DataFrame:
    """The chrom, start and end of *intervals* for a track creator.

    A row with a missing coordinate, a negative start or start >= end is an
    error, worded as misha's track creators word it. misha checks the rows in
    turn, the chromosome of a row before its coordinates. With *strict* (the
    creators called directly), the chromosome checks of
    _canonicalize_known_chroms run first on the rows before the bad one and on
    its chromosome, so that the error is the one misha gives.
    """
    if intervals is None:
        raise ValueError("intervals cannot be None")
    if not isinstance(intervals, pd.DataFrame):
        intervals = pd.DataFrame(intervals)
    required = {"chrom", "start", "end"}
    if not required.issubset(intervals.columns):
        raise ValueError("intervals must contain columns: chrom, start, end")

    out = intervals.loc[:, ["chrom", "start", "end"]].copy()
    out["chrom"] = _shared._chrom_names(out["chrom"]).astype(str)
    start = pd.to_numeric(out["start"], errors="coerce").to_numpy(dtype=np.float64)
    end = pd.to_numeric(out["end"], errors="coerce").to_numpy(dtype=np.float64)
    missing = ~(np.isfinite(start) & np.isfinite(end))
    # misha casts the coordinates to integers before it checks them
    start = np.trunc(np.where(missing, 0, start)).astype(np.int64)
    end = np.trunc(np.where(missing, 0, end)).astype(np.int64)
    bad = np.flatnonzero(missing | (start < 0) | (start >= end))
    if bad.size:
        i = int(bad[0])
        if strict:
            _canonicalize_known_chroms(out.iloc[:i].assign(start=start[:i], end=end[:i]))
            if not missing[i]:
                _canonicalize_known_chroms(out.iloc[i:i + 1].assign(start=0, end=0))
        if missing[i]:
            raise ValueError(f"Invalid format of interval at index {i + 1}")
        chrom = out["chrom"].iat[i]
        try:
            chrom = _pymisha.pm_normalize_chroms([chrom])[0]
        except (_pymisha.error, IndexError):
            _logger.debug("chromosome %r of a bad interval does not normalize", chrom, exc_info=True)
        if start[i] < 0:
            raise ValueError(f"Interval ({chrom}, {start[i]}, {end[i]}): start coordinate must be greater "
                             "or equal than zero")
        raise ValueError(f"Interval ({chrom}, {start[i]}, {end[i]}): start coordinate must be lesser than "
                         "end coordinate. misha uses 0-based, half-open [start, end) coordinates; if your "
                         "input is 1-based (GFF/GTF/VCF), subtract 1 from start.")
    out["start"] = start
    out["end"] = end
    return out.reset_index(drop=True)


# R misha's UnknownChroms: how many names a report shows, and how many distinct names are counted
# before the count becomes a lower bound ("100+")
_MAX_REPORTED_CHROMS = 5
_MAX_TRACKED_CHROMS = 100


def _is_primary_chrom_name(name: str) -> bool:
    """"chr7", "7", "X" - the names a genome database is expected to have.

    Scaffolds, patches and unplaced contigs carry extra tokens and do not match;
    neither does a mitochondrial name. Mirrors misha's
    ``UnknownChroms::is_primary_chrom_name`` (5.11.18).
    """
    core = name[3:] if len(name) > 3 and name[:3].lower() == "chr" else name
    if not core or len(core) > 2:
        return False
    if core.isdigit():
        return True
    return len(core) == 1 and core.upper() in "XYZW"


def _unknown_chroms(names: Any) -> dict[str, Any]:
    """misha's UnknownChroms of the chromosome names of a file that the database does not
    have, given in order of appearance: "unknown", up to 5 of them, of "num_unknown" in all
    ("truncated": the count is a lower bound, as names past the first 100 are not counted
    unless they look like a primary chromosome), and "unknown_primary" / "num_primary" for
    those that look like a primary chromosome. The pm_* importers return the same keys."""
    seen: set[str] = set()
    primary_seen: set[str] = set()
    shown: list[str] = []
    primary: list[str] = []
    untracked_primary = 0
    truncated = False
    for name in names:
        is_primary = _is_primary_chrom_name(name)
        new_primary = is_primary and name not in primary_seen
        if new_primary:
            primary_seen.add(name)
            if len(primary) < _MAX_REPORTED_CHROMS:
                primary.append(name)
        if len(seen) >= _MAX_TRACKED_CHROMS:
            if name not in seen:
                if is_primary:
                    untracked_primary += new_primary
                else:
                    truncated = True
            continue
        if name in seen:
            continue
        seen.add(name)
        if len(shown) < _MAX_REPORTED_CHROMS:
            shown.append(name)
    return {"unknown": shown, "num_unknown": len(seen) + untracked_primary, "truncated": truncated,
            "unknown_primary": primary, "num_primary": len(primary_seen)}


def _resolve_import_chroms(chroms: Any) -> tuple[np.ndarray, dict[str, Any], int]:
    """The database name of each of *chroms* (aliases resolved), None where the database
    does not have it; the _unknown_chroms of the latter; and the number of database
    chromosomes named."""
    from .intervals import gintervals_all

    known = set(gintervals_all()["chrom"].astype(str))
    raw = pd.Series(chroms, dtype=object).astype(str)
    canon: dict[str, str | None] = {}
    for name in pd.unique(raw):
        try:
            c = _pymisha.pm_normalize_chroms([name])[0]
        except (_pymisha.error, IndexError):
            c = None
        canon[name] = c if c in known else None
    names = raw.map(canon).to_numpy(dtype=object, na_value=None)
    unknown = _unknown_chroms(n for n, c in canon.items() if c is None)
    return names, unknown, len({c for c in canon.values() if c is not None})


def _format_chrom_names(names: list[str], total: int, truncated: bool) -> str:
    """misha's format_chrom_names: "a, b, c (and N more)", "N+" when the count itself was capped."""
    res = ", ".join(names)
    if total > len(names):
        res += f"{' ' if names else ''}(and {total - len(names)}{'+' if truncated else ''} more)"
    return res


def _alias_hint() -> str:
    """misha's format_alias_hint: how the names of a file could be made to match the database's."""
    return ("Chromosome aliases are resolved automatically (chr1 <-> 1, M <-> MT <-> chrM, plus "
            f"{_shared._GROOT}/chrom_aliases.tsv if present). If the file's names should map to database "
            "chromosomes, add them to that file (tab separated: canonical<TAB>alias<TAB>source) and reload "
            "the database with gdb_init, or rename the chromosomes in the file.")


def _verify_chroms_matched(unknown: dict[str, Any], n_matched: int, file_path: str) -> None:
    """A file that named chromosomes and matched none of them would contribute nothing to
    the track: an error, as misha's verify_chroms_matched. *unknown* is an _unknown_chroms of
    the file, *n_matched* the number of its chromosomes the database has. A file with no
    chromosome records at all is not an error."""
    if not unknown["num_unknown"] or n_matched:
        return
    from .intervals import gintervals_all

    db_chroms = [str(c) for c in gintervals_all()["chrom"]]
    raise ValueError(
        f"None of the chromosome names in {file_path} exist in the genome database: no data from the file "
        f"would reach the track.\n"
        f"File chromosomes: {_format_chrom_names(unknown['unknown'], unknown['num_unknown'], unknown['truncated'])}.\n"
        f"Database chromosomes: {_format_chrom_names(db_chroms[:_MAX_REPORTED_CHROMS], len(db_chroms), False)}.\n"
        f"{_alias_hint()}"
    )


def _report_unknown_chroms(unknown: dict[str, Any], n_matched: int, file_path: str) -> None:
    """Report the chromosome names an import that did produce data dropped: *unknown*, an
    _unknown_chroms; *n_matched*, the number of chromosomes imported (misha 5.11.18).

    Which channel depends on what was dropped. A scaffold or unplaced contig is
    what every whole-genome bigWig looks like against a primary-only database:
    a log message. A primary chromosome means the naming is probably wrong and
    real data is being lost silently: a warning.

    Only names present in the file that did not resolve count - not database
    chromosomes the file happens not to cover. A chr1-only bedGraph dropped
    nothing.
    """
    num = unknown["num_unknown"]
    if not num:
        return
    count = f"{num}{'+' if unknown['truncated'] else ''}"
    if unknown["unknown_primary"]:
        warnings.warn(
            f"{count} chromosome name(s) in {file_path} do not exist in the genome database and were "
            f"skipped, among them primary chromosome(s): "
            f"{_format_chrom_names(unknown['unknown_primary'], unknown['num_primary'], False)}. Data for "
            f"the remaining {n_matched} chromosome(s) was imported. {_alias_hint()}",
            stacklevel=user_stacklevel(),
        )
    else:
        _logger.info(
            "%s chromosome name(s) in %s do not exist in the genome database and were skipped: %s. "
            "Data for the remaining %d chromosome(s) was imported.", count, file_path,
            _format_chrom_names(unknown["unknown"], num, unknown["truncated"]), n_matched,
        )


def _canonicalize_known_chroms(df: pd.DataFrame) -> pd.DataFrame:
    """Rename alias chroms to the DB's names. As in misha's track creators, an unknown chrom or an
    end past the chrom end raises."""
    from .intervals import gintervals_all

    chrom_sizes = gintervals_all()
    known = set(chrom_sizes["chrom"].astype(str).tolist())
    # misha checks the rows in turn: the first row with either is the error
    raw = _shared._chrom_names(df["chrom"]).astype(str)
    canon = {}
    for name in raw.unique():
        try:
            c = _pymisha.pm_normalize_chroms([name])[0]
        except (_pymisha.error, IndexError):
            c = None
        canon[name] = c if c in known else None
    out = df.copy()
    out["chrom"] = raw.map(canon).to_numpy()
    size_of = dict(zip(chrom_sizes["chrom"].astype(str), chrom_sizes["end"], strict=True))
    unknown = out["chrom"].isna().to_numpy()
    sizes = out["chrom"].map(size_of).to_numpy(dtype=np.float64)
    bad = np.flatnonzero(unknown | (out["end"].to_numpy() > sizes))
    if bad.size:
        i = bad[0]
        if unknown[i]:
            raise ValueError(f'Chromosome "{raw.iat[i]}" does not exist')
        r = out.iloc[i]
        raise ValueError(f"Interval ({r['chrom']}, {r['start']}, {r['end']}): "
                         "end coordinate exceeds chromosome boundaries")
    return out.reset_index(drop=True)


def _set_created_attrs(track: str, description: str, created_by: str, attrs: dict[str, str] | None = None) -> None:
    # Bypass readonly check for internal track creation attrs
    with _changed_track_attributes(track) as existing_attrs:
        existing_attrs["created.by"] = created_by
        existing_attrs["created.date"] = _datetime.datetime.now().ctime()
        existing_attrs["created.user"] = _getpass.getuser()
        existing_attrs["description"] = str(description)
        if attrs is not None:
            if not isinstance(attrs, dict):
                raise ValueError("attrs must be a dict of attribute name -> value")
            for k, v in attrs.items():
                if not isinstance(k, str) or not k:
                    raise ValueError("attrs keys must be non-empty strings")
                existing_attrs[k] = "" if v is None else str(v)


@_shared._with_umask()   # database writes carry misha's permissions
def _write_created_attrs_at_path(
    track_dir: str | Path,
    description: str,
    created_by: str,
    attrs: dict[str, str] | None = None,
) -> None:
    """Write fresh track creation attributes directly to ``track_dir``.

    Used by gtrack_create_* to set initial attrs (description, created.by,
    created.date, created.user) before the C++ track_cache has been
    refreshed. Skipping the dbreload-before-attrs pattern saves one full
    track scan (~215 ms on hg38) per create. Mirrors _save_track_attributes
    but takes the path explicitly so we don't go through pm_track_path.
    """
    track_path = str(track_dir)
    payload: dict[str, str] = {
        "created.by": created_by,
        "created.date": _datetime.datetime.now().ctime(),
        "created.user": _getpass.getuser(),
        "description": str(description),
    }
    if attrs is not None:
        if not isinstance(attrs, dict):
            raise ValueError("attrs must be a dict of attribute name -> value")
        for k, v in attrs.items():
            if not isinstance(k, str) or not k:
                raise ValueError("attrs keys must be non-empty strings")
            payload[k] = "" if v is None else str(v)
    payload = {k: v for k, v in payload.items() if v is not None and v != ""}
    if not payload:
        return
    _write_attributes_file(os.path.join(track_path, ".attributes"), payload)


class _UnzippedImport(io.RawIOBase):
    """The one file in *path*, a .gz or .zip file of gtrack_import, unzipped as it is read. A file that
    does not unzip is a ValueError."""

    def __init__(self, path: str) -> None:
        super().__init__()
        self._path = path
        with self._unzip_errors():
            if path.lower().endswith(".zip"):
                with zipfile.ZipFile(path) as zf:   # the open member keeps the archive open
                    names = [n for n in zf.namelist() if not n.endswith("/")]
                    if len(names) != 1:   # gunzip, which misha uses, reads a zip of one file only
                        raise zipfile.BadZipFile(f"{len(names)} files in the archive")
                    self._stream: Any = zf.open(names[0])
            else:
                self._stream = gzip.GzipFile(path)

    @contextlib.contextmanager
    def _unzip_errors(self) -> Any:
        try:
            yield
        except (OSError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            raise ValueError(f"Failed to unzip file {self._path}: {exc}") from exc

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: Any) -> int:
        with self._unzip_errors():
            data = self._stream.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self) -> None:
        if not self.closed and hasattr(self, "_stream"):
            self._stream.close()
        super().close()


def _is_zipped_import(path: str) -> bool:
    return path.lower().endswith((".gz", ".zip"))


def _open_import(path: str) -> Any:
    """*path*, a file of gtrack_import, as a binary stream: a .gz or .zip file is unzipped as it is
    read, without a copy on disk."""
    return io.BufferedReader(_UnzippedImport(path), 1 << 20) if _is_zipped_import(path) else open(path, "rb")


# Lines of a BED or tab-delimited file that gtrack_import parses at a time
_IMPORT_BATCH_LINES = 1 << 18


def _track_line_batches(path: str, skip_prefixes: tuple[str, ...]) -> Iterable[tuple[list[str], list[int]]]:
    """The lines of *path* that are not blank and do not start with *skip_prefixes*, in batches of up to
    _IMPORT_BATCH_LINES, with the (1-based) number of each in the file.

    Cheap line-level pass (strip + startswith only, no field parsing), shared
    by the BED and tabular parsers so the expensive splitting/numeric coercion
    can be vectorized downstream.
    """
    binary = _open_import(path) if _is_zipped_import(path) else _open_binary_auto(path)
    # bytes that are not UTF-8 are for _import_fields
    stream = io.TextIOWrapper(binary, encoding="utf-8", errors="surrogateescape")
    with contextlib.closing(stream):
        kept: list[str] = []
        numbers: list[int] = []
        for lineno, raw in enumerate(stream, 1):
            if (s := raw.strip()) and not s.startswith(skip_prefixes):
                kept.append(raw)
                numbers.append(lineno)
                if len(kept) >= _IMPORT_BATCH_LINES:
                    yield kept, numbers
                    kept, numbers = [], []
        if kept:
            yield kept, numbers


class _NotUniform(Exception):
    """A batch of lines that the fast parser of a BED or tab-delimited file does not read: the file is
    read again from its start, all of it with the general parser, whose reading of a line may differ."""


def _import_tab_lines(kept: list[str], chrom_col: int) -> str:
    """Lines read by _track_line_batches, joined, for a parser that splits them at tabs: each field
    read as _import_fields reads it, the chromosome name at *chrom_col*, the others with
    errors="replace"."""
    text = "".join(kept)
    if _import_text(text) == text:
        return text
    return "".join("\t".join(_import_fields(line.rstrip("\n"), "\t", (chrom_col,), "replace")) + "\n"
                   for line in kept)


def _set_chrom_names(df: pd.DataFrame, col: Any, field: int, lines: list[str]) -> None:
    """The chromosome names of *df*, read by pandas from *lines* (one a row), as they are written:
    pandas takes NA, null, None and an empty name, among others, for a missing value. The name is
    in *field* of a line; a line without that field keeps a missing value."""
    missing = np.flatnonzero(df[col].isna().to_numpy())
    if missing.size:
        names = df[col].to_numpy(dtype=object, copy=True)
        for i in missing:
            fields = lines[i].rstrip("\r\n").split("\t")
            if len(fields) > field:
                names[i] = fields[field]
        df[col] = pd.Series(names, index=df.index, dtype=object)


def _clip_warning(path: str, num_clipped: int, num_dropped: int, first: str) -> str:
    """The warning of an import about the records past the end of their chromosome (R misha's
    gtrackimportwig): *first* names the first of them in the file."""
    return (f"File {path}: {num_clipped} record(s) running past the end of their chromosome were clipped to it, "
            f"and {num_dropped} record(s) starting at or past the chromosome end were dropped; the first: {first}")


def _bed_frames(path: str, general: bool) -> Iterable[pd.DataFrame]:
    """The records of a BED file (chrom, start, end, value), a batch at a time."""
    empty = True
    for kept, _ in _track_line_batches(path, ("#", "track", "browser")):
        # Fast path for tab-delimited BED (the UCSC standard): the C parser with
        # per-column `names` pads ragged BED3..BED12 rows and the numeric coercion
        # is vectorized (~1.8x vs the per-row Python loop, which did int(float(...))
        # per field). Space-delimited / non-numeric-coord files take the general
        # parser.
        general = general or (empty and "\t" not in kept[0])
        empty = False
        df = _parse_bed_generic(kept) if general else _parse_bed_fast_tab(kept)
        if df is None:
            raise _NotUniform
        yield df
    if empty:
        raise ValueError(f"BED file '{path}' contains no intervals")


def _parse_bed_fast_tab(kept: list[str]) -> pd.DataFrame | None:
    maxc = max(line.count("\t") for line in kept) + 1
    if maxc < 3:
        return None
    # Read only the needed columns with inferred dtypes (the C parser converts
    # coordinates directly - far cheaper than reading str + pd.to_numeric).
    # chrom is forced to str so a bare numeric chrom ("1") stays "1".
    usecols = [0, 1, 2, 4] if maxc >= 5 else [0, 1, 2]
    df = pd.read_csv(
        io.StringIO(_import_tab_lines(kept, 0)), sep="\t", header=None,
        names=range(maxc), usecols=usecols, dtype={0: str}, engine="c",
        quoting=csv.QUOTE_NONE,   # a " is a character like any other, as in misha
    )
    if len(df) != len(kept):
        return None
    _set_chrom_names(df, 0, 0, kept)
    start, end = df[1], df[2]
    # Non-numeric / NaN coordinate -> not clean tab-delimited BED (e.g.
    # space-delimited, or a row with < 3 fields); defer to the generic parser,
    # which parses it or raises.
    if not (pd.api.types.is_numeric_dtype(start) and pd.api.types.is_numeric_dtype(end)):
        return None
    if start.isna().any() or end.isna().any():
        return None
    # BED score is column 4 (0-based); unparseable / absent -> 1.0 (R parity).
    value = (
        pd.to_numeric(df[4], errors="coerce").fillna(1.0).to_numpy()
        if maxc >= 5
        else np.ones(len(df), dtype=float)
    )
    return pd.DataFrame({
        "chrom": df[0].astype(str).to_numpy(),
        "start": start.to_numpy().astype(np.int64),
        "end": end.to_numpy().astype(np.int64),
        "value": value,
    })


def _parse_bed_generic(kept: list[str]) -> pd.DataFrame:
    chrom: list[str] = []
    start: list[int] = []
    end: list[int] = []
    value: list[float] = []
    for raw in kept:
        line = raw.strip()
        fields = _import_fields(line, None, (0,), "replace")
        if len(fields) < 3:
            raise ValueError(f"Malformed BED line: {_import_text(line, 'replace')}")
        chrom.append(fields[0])
        start.append(int(float(fields[1])))
        end.append(int(float(fields[2])))
        v = 1.0
        if len(fields) >= 5:
            try:
                v = float(fields[4])
            except ValueError:
                v = 1.0
        value.append(v)
    return pd.DataFrame({"chrom": chrom, "start": start, "end": end, "value": value})


def _unzip_import_file(path: str, tmpdir: str) -> str:
    """Unzips a .gz / .zip file into *tmpdir*, for a reader that needs the file on disk. Returns the
    unzipped file, named like *path* without that suffix."""
    out = os.path.join(tmpdir, re.sub(r"\.(gz|zip)$", "", os.path.basename(path), flags=re.IGNORECASE))
    try:
        with _open_import(path) as fin, open(out, "wb") as fout:
            shutil.copyfileobj(fin, fout, 1 << 20)
    except OSError as exc:
        raise ValueError(f"Failed to unzip file {path}: {exc}") from exc
    return out


class _ImportBatches:
    """The records of a BED or tab-delimited file as the batches of pm_import_track, from the frames of
    its parser (chrom, start, end, value, and for a tab-delimited file the line and what is wrong with
    the record, or None).

    As in misha, the records on chromosomes the database does not have are dropped, those that run past
    the end of their chromosome are clipped to it, and those that start at or past the end are dropped,
    as are the empty records of a BED file (its .gtrack_bed_fit_chroms). Once the file is read, a file
    that names chromosomes and matches none is an error, as are a BED file whose records are all empty
    and a record that is not an interval. Afterwards, *unknown* and *n_matched* are the _unknown_chroms
    of the file and the number of database chromosomes it names, and *warning* tells of the records
    clipped and dropped (None if none)."""

    def __init__(self, frames: Iterable[pd.DataFrame], path: str, bed: bool) -> None:
        from .intervals import gintervals_all

        chroms = gintervals_all()
        ids = _pymisha.pm_chrom_ids(chroms["chrom"].astype(str).tolist())
        self._frames = frames
        self._path = path
        self._bed = bed
        self._sizes = np.zeros(len(ids), dtype=np.int64)
        self._sizes[ids] = chroms["end"].to_numpy(dtype=np.int64)
        self._name_of = dict(zip(ids, chroms["chrom"].astype(str), strict=True))
        self._unknown_names: dict[str, None] = {}
        self._first_clipped = ""
        self.unknown = _unknown_chroms([])
        self.n_matched = 0
        self.warning: str | None = None

    def _chrom_ids(self, chroms: pd.Series) -> NumpyArray:
        """The ids of the chromosomes, -1 for those the database does not have, whose names are noted:
        no more of them than _unknown_chroms tells apart."""
        codes, uniques = pd.factorize(pd.Series(chroms, dtype=object).astype(str))
        names = [str(n) for n in uniques]
        ids = np.asarray(_pymisha.pm_chrom_ids(names), dtype=np.int64)
        for i in np.flatnonzero(ids < 0):
            if len(self._unknown_names) <= _MAX_TRACKED_CHROMS or _is_primary_chrom_name(names[i]):
                self._unknown_names[names[i]] = None
        res: NumpyArray = np.append(ids, -1)[codes]   # factorize's code of a missing name is -1
        return res

    def __iter__(self) -> Any:
        matched: set[int] = set()
        bad = None
        num_records = num_clipped = num_dropped = 0
        for df in self._frames:
            if not len(df):
                continue
            ids = self._chrom_ids(df["chrom"])
            known = ids >= 0
            ids = ids[known]
            matched.update(np.unique(ids).tolist())
            start = df["start"].to_numpy(dtype=np.int64)[known]
            end = df["end"].to_numpy(dtype=np.int64)[known]
            size = self._sizes[ids]

            # a record that ends before its start is left as it is, and is an error below
            past = (end > size) & ((start <= end) if self._bed else (start < end))
            drop = past & (start >= size)
            if self._bed:
                drop |= start == end
            elif past.any() and not self._first_clipped:
                i = np.flatnonzero(past)[0]
                self._first_clipped = (f"line {df['line'].to_numpy()[known][i]}: ({self._name_of[ids[i]]}, {start[i]}, "
                                       f"{end[i]}), chromosome size {size[i]}")
            if "error" in df:   # a tab-delimited file's record with a field that is not a number
                errors = df["error"].to_numpy()[known][~drop]
                if (wrong := np.flatnonzero(pd.notna(errors))).size:
                    raise ValueError(errors[wrong[0]])
            num_records += len(ids)
            num_clipped += int((past & ~drop).sum())
            num_dropped += int(drop.sum())
            end = np.where(past, size, end)
            invalid = np.flatnonzero(~drop & ((start < 0) | (start >= end)))
            if bad is None and invalid.size:   # reported after the errors of the rest of the file
                i = invalid[0]
                bad = {"chrom": [self._name_of[ids[i]]], "start": [start[i]], "end": [end[i]]}
            if bad is None:
                keep = ~drop
                yield ids[keep], start[keep], end[keep], df["value"].to_numpy(dtype=np.float64)[known][keep]

        self.unknown = _unknown_chroms(self._unknown_names)
        self.n_matched = len(matched)
        _verify_chroms_matched(self.unknown, self.n_matched, self._path)
        if self._bed and num_records and num_dropped == num_records:
            raise ValueError(f"BED file {self._path}: all of its {num_records} record(s) are empty (zero length, or "
                             "starting at or past the end of their chromosome): nothing to import")
        if bad is not None:
            _normalize_intervals_df(pd.DataFrame(bad), strict=False)   # raises misha's error
        if not num_clipped and not num_dropped:
            return
        if self._bed:
            self.warning = (f"BED file {self._path}: {num_clipped} record(s) running past the end of their chromosome "
                            f"were clipped to it, and {num_dropped} empty record(s) (zero length, or starting at or "
                            "past the chromosome end) were dropped")
        else:
            self.warning = _clip_warning(self._path, num_clipped, num_dropped, self._first_clipped)


class _NotWig(ValueError):
    """A text file that is not a WIG / bedGraph file, as R misha's Wig parser finds when it reads
    the file in (its records out of chromosome order, say): gtrack_import reads it as a
    tab-delimited file."""


class _NotTabular(ValueError):
    """A file that is not a tab-delimited track file (its header is not chrom, start, end and a
    value column), as R misha's GenomeArraysCsv finds when it reads the file in."""


def _tabular_frames(path: str, general: bool) -> Iterable[pd.DataFrame]:
    """The records of a tab-delimited file, a batch at a time, with the line of each in a column "line".
    A file with no line but its header has none."""
    header = None
    plain_index = True
    for kept, linenos in _track_line_batches(path, ("#",)):
        if header is None:
            header = kept.pop(0)
            linenos.pop(0)
            general = general or "\t" not in header
            first = True
        else:
            first = False
        lines = np.asarray(linenos, dtype=np.int64)
        kept.insert(0, header)
        if general:
            frame = _parse_tabular_generic(kept, lines, path)
        else:
            # Fast path for tab-delimited tables (the common case): one vectorized
            # C-engine read + numeric coercion instead of a per-row Python loop. Any
            # parser hiccup (e.g. rows wider than the header) defers to the general
            # parser, which preserves the original lenient per-row behavior.
            df = _read_tabular_fast(kept, path)
            # pandas takes the first field of the rows for an index when the first row is wider
            # than the header: a batch must be read as the first one was
            if first and df is not None:
                plain_index = isinstance(df.index, pd.RangeIndex)
            if df is None or len(df) != len(lines) or isinstance(df.index, pd.RangeIndex) != plain_index:
                raise _NotUniform
            if "chrom" in df.columns:   # (index columns: the fields of rows wider than the header)
                shift = 0 if isinstance(df.index, pd.RangeIndex) else df.index.nlevels
                _set_chrom_names(df, "chrom", list(df.columns).index("chrom") + shift, kept[1:])
            frame = _tabular_finish(df, path, lines, kept)
        yield frame


def _read_tabular_fast(kept: list[str], path: str) -> pd.DataFrame | None:
    """The rows of *kept*, a header and lines separated by tabs, None if pandas does not read them."""
    names = kept[0].rstrip("\r\n").split("\t")
    header = [c.strip() for c in names]
    chrom_col = header.index("chrom") if "chrom" in header else -1
    try:
        # Inferred dtypes: the C parser converts start/end/value directly
        # (reading as str + pd.to_numeric is markedly slower). A chromosome is text, also in a
        # batch where all of them look like numbers ("1" would become "1.0" next to an empty one).
        df = pd.read_csv(io.StringIO(_import_tab_lines(kept, chrom_col)), sep="\t", header=0, engine="c",
                         dtype={names[chrom_col]: str} if chrom_col >= 0 else None,
                         quoting=csv.QUOTE_NONE)   # a " is a character like any other, as in misha
    except ValueError:
        # pandas' ParserError / EmptyDataError / dtype coercion all derive
        # from ValueError; the lenient per-row parser takes it from here.
        _logger.debug("the fast tab-delimited parse of %s failed; using the general parser",
                      path, exc_info=True)
        return None
    df.columns = [str(c).strip() for c in df.columns]
    return df


# NaN as strtod() reads it, in R misha's reader
_NAN_TEXT = re.compile(r"\s*[+-]?nan(\(\w*\))?\s*", re.IGNORECASE)


def _tabular_finish(df: pd.DataFrame, path: str, lines: NumpyArray, kept: list[str]) -> pd.DataFrame:
    """The records of the rows *df* that pandas read of the lines *kept*, a header and a line per row."""
    req = ["chrom", "start", "end"]
    for c in req:
        if c not in df.columns:
            raise _NotTabular(f"Tabular track file must contain '{c}' column")
    val_cols = [c for c in df.columns if c not in req]
    if len(val_cols) != 1:
        raise ValueError("Tabular track file must contain exactly one value column besides chrom/start/end")
    c_val = val_cols[0]

    # As in R misha, a record whose value is NaN or empty is one, any other field that is not a number is an
    # error unless its record is skipped (_ImportBatches decides), and a row with too few fields (its missing
    # ones read as NaN), such as the last line of a file cut short, is always one.
    ncol = len(df.columns)
    for i in np.flatnonzero(df[[*req, c_val]].isna().any(axis=1).to_numpy()):
        if (num := kept[i + 1].count("\t") + 1) < ncol:
            raise ValueError(f"File {path}, line {lines[i]}: expecting {ncol} columns, read {num}")
    shift = 0 if isinstance(df.index, pd.RangeIndex) else df.index.nlevels   # rows wider than the header
    error: NumpyArray = np.full(len(df), None, dtype=object)
    numbers: dict[str, NumpyArray] = {}
    for c, what in ((c_val, "value"), ("end", "end coordinate"), ("start", "start coordinate")):
        x: NumpyArray = pd.to_numeric(df[c], errors="coerce").to_numpy()
        with np.errstate(invalid="ignore"):
            bad = np.isnan(x) if c == c_val else ~(x % 1 == 0)
        for i in np.flatnonzero(bad):
            text = kept[i + 1].rstrip("\r\n").split("\t")[df.columns.get_loc(c) + shift]
            if c != c_val or (text and not _NAN_TEXT.fullmatch(text)):
                error[i] = f"File {path}, line {lines[i]}: invalid {what} {text}"
        numbers[c] = x if c == c_val else np.where(bad, 0, x)
    return pd.DataFrame({
        "chrom": df["chrom"].fillna("").astype(str).to_numpy(),
        "start": numbers["start"].astype(np.int64),
        "end": numbers["end"].astype(np.int64),
        "value": numbers[c_val].astype(float),
        "line": lines,
        "error": error,
    })


def _parse_tabular_generic(kept: list[str], lines: NumpyArray, path: str) -> pd.DataFrame:
    """The records of the lines *kept*, a header and rows; a row with fewer fields than the header is an error."""
    header_line = _import_text(kept[0].strip(), "replace")
    header = header_line.split("\t") if "\t" in header_line else header_line.split()
    cols = [c.strip() for c in header]
    req = ["chrom", "start", "end"]
    for c in req:
        if c not in cols:
            raise _NotTabular(f"Tabular track file must contain '{c}' column")
    val_cols = [c for c in cols if c not in req]
    if len(val_cols) != 1:
        raise ValueError("Tabular track file must contain exactly one value column besides chrom/start/end")
    idx = {c: i for i, c in enumerate(cols)}
    c_val = val_cols[0]
    out: dict[str, list[Any]] = {"chrom": [], "start": [], "end": [], "value": [], "line": [], "error": []}
    for raw, lineno in zip(kept[1:], lines, strict=True):
        line = raw.strip(" \r\n") if "\t" in raw else raw.strip()   # (a field between tabs may be empty)
        fields = _import_fields(line, "\t" if "\t" in line else None, (idx["chrom"],), "replace")
        if len(fields) < len(cols):
            raise ValueError(f"File {path}, line {lineno}: expecting {len(cols)} columns, read {len(fields)}")
        out["chrom"].append(fields[idx["chrom"]])
        error = None
        for c in ("start", "end", c_val):
            text = fields[idx[c]]
            try:
                x = float(text or "nan") if c == c_val else int(float(text)) if float(text).is_integer() else None
            except ValueError:
                x = None
            if x is None:
                error = error or (f"File {path}, line {lineno}: invalid "
                                  f"{'value' if c == c_val else c + ' coordinate'} {text}")
                x = 0
            out["value" if c == c_val else c].append(x)
        out["line"].append(int(lineno))
        out["error"].append(error)
    return pd.DataFrame(out)


def _import_frames(track: str, frames: Callable[[str, bool], Iterable[pd.DataFrame]], path: str,
                   create: Callable[[str, Any], Any], bed: bool = False) -> _ImportBatches:
    """Create *track* from the records of a BED or tab-delimited file, read by *frames* (_bed_frames,
    _tabular_frames), with *create* (gtrack_import's call of pm_import_track). The records come in any
    order. Returns what was found in the file."""
    def read(general: bool) -> _ImportBatches:
        batches = _ImportBatches(frames(path, general), path, bed)
        with _atomic_track_create(track):
            create("records", batches)
        return batches

    try:
        return read(general=False)
    except _NotUniform:
        return read(general=True)


def _import_wig_or_bigwig(track: str, path: str, create: Callable[[str, Any], Any],
                          bigwig: str | None = None) -> tuple[dict[str, Any], int, str | None]:
    """Create *track* from the WIG / bedGraph text of *path*, or from a bigWig, *bigwig* (*path* or its
    unzipped copy). Returns the _unknown_chroms of the file, the number of database chromosomes it has data
    for and the warning about the records past the end of their chromosome (None if none). Raises _NotWig
    if the text is not that of a WIG / bedGraph file."""
    with _atomic_track_create(track):
        if bigwig is not None:
            res = create("bigwig", bigwig)
        else:
            with _open_import(path) as stream:
                res = create("wig", stream)
        if res["not_wig"]:
            raise _NotWig(res["not_wig"])
        _verify_chroms_matched(res, res["num_matched"], path)
        if res["error"]:
            raise ValueError(res["error"])
        if res["bad_record"] is not None:
            _normalize_intervals_df(pd.DataFrame([res["bad_record"]], columns=["chrom", "start", "end"]), strict=False)
    warning = None
    if res["num_clipped"] or res["num_dropped"]:
        warning = _clip_warning(path, res["num_clipped"], res["num_dropped"], res["first_clipped"])
    return res, res["num_matched"], warning


def _unzipped_is_bigwig(path: str) -> bool:
    """Whether the content of a .gz / .zip file is a bigWig, as misha tells it of the unzipped file: by its
    name or its first bytes."""
    if path.lower().rsplit(".", 1)[0].endswith((".bw", ".bigwig")):
        return True
    with _open_import(path) as stream:
        return stream.read(4) in (b"\x26\xfc\x8f\x88", b"\x88\x8f\xfc\x26")


def _ensure_track_absent(track: str) -> None:
    """R misha's .gconfirmtrackcreate: a new track takes a name no track of the database it is
    written in has, and no interval set (a track and an interval set of one name make the
    database unloadable). A loaded dataset's track of that name is allowed: the new one is
    written into the working database, which then wins."""
    if _track_exists(track):
        existing = gtrack_dataset(track)
        in_dataset = any(_shared._same_path(existing, d) for d in _shared._GDATASETS)
        if not in_dataset or _shared._same_path(existing, _target_root()):
            raise ValueError(f"Track '{track}' already exists")
    if track in _pymisha.pm_interv_names():
        raise ValueError(f"Interval {track} already exists")


def gtrack_create_sparse(
    track: str, description: str, intervals: Intervals, values: Any = None
) -> None:
    """
    Create a Sparse track from intervals and values.

    Creates a new Sparse track where each interval carries an associated
    numeric value. Intervals must be non-overlapping within each
    chromosome. Chromosome names are matched through the alias chain
    (``chr1`` <-> ``1``, ``M`` <-> ``MT``); a chromosome the database does
    not have is an error. The description is stored as a track attribute.

    *values* is matched to *intervals* row by row, in the order the intervals
    are passed; *intervals* need not be sorted. Note however that
    :func:`gintervals` returns its result sorted, so building *intervals* with
    ``gintervals()`` while keeping *values* in the original order will bind
    values to the wrong intervals. Keep the values in a ``value`` column of
    *intervals* and omit *values* to make such a mismatch impossible.

    Parameters
    ----------
    track : str
        Name for the new track. Must start with a letter and contain
        only alphanumeric characters, underscores, and dots.
    description : str
        Human-readable description stored as a track attribute.
    intervals : pandas.DataFrame
        One-dimensional intervals with columns ``chrom``, ``start``,
        ``end``.
    values : array-like of float or torch tensor, optional
        Numeric values, one per interval, in the same order as the rows
        of *intervals* (a torch tensor may be on any device). Length must
        match the number of rows in *intervals*. If ``None``, the
        ``value`` column of *intervals* is used.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, intervals overlap, values length
        does not match intervals, or an interval has a missing
        coordinate, a negative start, start >= end, an unknown
        chromosome or an end past the chromosome end.

    See Also
    --------
    gtrack_create_dense : Create a Dense (fixed-bin) track.
    gtrack_create : Create a track from a track expression.
    gtrack_import : Import a track from a file.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> import pandas as pd
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pd.DataFrame({"chrom": ["1"], "start": [0], "end": [100]})
    >>> pm.gtrack_create_sparse("test_sp", "Test", intervs, [1.0])  # doctest: +SKIP
    >>> pm.gtrack_rm("test_sp", force=True)  # doctest: +SKIP
    """
    _check_intervals_strand(intervals)
    _create_sparse(track, description, intervals, values)


def _empty_records() -> pd.DataFrame:
    return pd.DataFrame({"chrom": pd.Series([], dtype=object), "start": pd.Series([], dtype=np.int64),
                         "end": pd.Series([], dtype=np.int64), "value": pd.Series([], dtype=np.float64)})


def _create_sparse(track: str, description: str, intervals: Intervals, values: Any = None) -> None:
    """gtrack_create_sparse. No intervals make an empty track."""
    _checkroot()
    _validate_track_name(track)

    if values is None:
        if not isinstance(intervals, pd.DataFrame) or "value" not in intervals.columns:
            raise ValueError('values is missing and intervals has no "value" column')
        values = intervals["value"].to_numpy()

    data = _normalize_intervals_df(intervals)
    vals = np.asarray(_host(values), dtype=np.float64)
    if len(vals) != len(data):
        raise ValueError(f"Number of intervals ({len(data)}) does not match the number of values ({len(vals)})")
    if len(data) == 0:
        data = _empty_records()
    else:
        data["value"] = vals
        data = _canonicalize_known_chroms(data)
        data = data.sort_values(["chrom", "start", "end"], kind="mergesort").reset_index(drop=True)
        prev = data.groupby("chrom")["end"].shift(1)
        overlap = data["start"] < prev
        if bool(overlap.fillna(False).any()):
            raise ValueError("Sparse intervals must be sorted and non-overlapping per chromosome")

    with _atomic_track_create(track):
        _apply_create_parallel_writers_from_config()
        _pymisha.pm_track_create_sparse(track, _df2pymisha(data))

    # On indexed DBs the C++ writer (pm_track_create_sparse) already
    # produced track.dat + track.idx directly, so we skip the post-create
    # convert step. Byte-identical to the per-chrom + convert pipeline.
    _publish_created_track(track, description, f'gtrack.create_sparse("{track}", description, intervals, values)')


def _publish_created_track(track: str, description: str, created_by: str, attrs: dict[str, str] | None = None) -> None:
    """Write the creation attributes of a track just written and register it.

    Avoids the dbreload-then-set-attrs-then-dbreload sequence: we know
    the final track_dir from `_track_dir_for_create`, so we can write
    the .attributes file directly and trigger a single dbreload that
    registers both the track and its attrs in one pass. Saves ~215 ms
    per call on hg38 (15k tracks)."""
    try:
        _write_created_attrs_at_path(_track_dir_for_create(track), description, created_by, attrs)
        _pm_dbreload(_target_root(), tracks=[track])
    except Exception as exc:
        warnings.warn(
            f"post-create steps failed for track '{track}': {exc}; "
            "the track was created but may have incomplete attributes",
            stacklevel=user_stacklevel(),
        )
        raise


_DEFAULT_TRACK_CREATE_PARALLEL_WRITERS = 4  # empirical NFSv3 CREATE saturation


def _apply_create_parallel_writers_from_config() -> None:
    """Push the configured worker count for empty-chrom file dispatch
    into C++ before a track-create call.

    Resolution order:
    1. `pm.CONFIG["track_create_parallel_writers"]` if explicitly set.
    2. `pm.CONFIG["multitasking"] == False` -> 1 worker (sequential).
    3. Default (4): empirically saturates NFSv3 CREATE pipelining; more
       workers don't help and add thread-startup overhead.
    """
    from . import _shared
    config = _shared.CONFIG
    override = config.get("track_create_parallel_writers")
    if override is not None:
        n = int(override)  # type: ignore[call-overload]
    elif not _shared._config_multitasking():
        n = 1
    else:
        n = _DEFAULT_TRACK_CREATE_PARALLEL_WRITERS
    if n < 1:
        n = 1
    _pymisha.pm_set_create_parallel_writers(n)


_CREATE_DENSE_FUNCS = (
    "weighted.mean",
    "weighted.sum",
    "max",
    "min",
    "median",
    "count",
    "coverage",
)


def _dense_func(func: Any) -> str:
    """The name the C++ side gives a per-bin reduction, checked."""
    if not isinstance(func, str) or func not in _CREATE_DENSE_FUNCS:
        raise ValueError(
            f"Invalid 'func': must be one of {_CREATE_DENSE_FUNCS}, got {func!r}"
        )
    return "weighted.median" if func == "median" else func


def gtrack_create_dense(
    track: str,
    description: str,
    intervals: Intervals,
    values: Any,
    binsize: int,
    defval: float = np.nan,
    func: str = "weighted.mean",
) -> None:
    """
    Create a Dense (fixed-bin) track from intervals and values.

    Creates a new Dense track whose genome is tiled into fixed-size bins.
    Each bin stores a single numeric value reduced from the intervals
    overlapping that bin, plus an optional synthetic uncovered
    contribution at value *defval*. The description is stored as a track
    attribute.

    Parameters
    ----------
    track : str
        Name for the new track. Must start with a letter and contain
        only alphanumeric characters, underscores, and dots.
    description : str
        Human-readable description stored as a track attribute.
    intervals : pandas.DataFrame
        One-dimensional intervals with columns ``chrom``, ``start``,
        ``end``.
    values : array-like of float or torch tensor
        Numeric values, one per interval. Length must match the number
        of rows in *intervals*. A torch tensor may be on any device.
    binsize : int
        Bin size in base pairs. Must be a positive integer.
    defval : float, default numpy.nan
        Default value for bins not covered by any interval. Acts as a
        synthetic contribution with value=defval and
        overlap=uncovered_bases for every ``func`` except ``count``.
    func : str, default "weighted.mean"
        Per-bin reduction over the intervals overlapping each bin. One
        of:

        ``"weighted.mean"``
            ``sum(v_i * ov_i) / sum(ov_i)`` (default; byte-identical to
            the historical behavior).
        ``"weighted.sum"``
            ``sum(v_i * ov_i)`` - coverage-weighted integral.
        ``"max"`` / ``"min"``
            Unweighted reduction over interval values touching the bin.
        ``"median"``
            Overlap-weighted (lower) median by coverage mass.
        ``"count"``
            Number of intervals touching the bin. Empty bin = 0.
            ``defval`` does not contribute.
        ``"coverage"``
            ``sum(v_i * ov_i / binsize)`` - per-base average signal in
            the bin. With ``values=[1]*N`` and ``defval=0`` this
            produces a ChIP-seq-style pileup track in one call. The last
            bin of a chromosome that is not a multiple of *binsize* long is
            divided by the bases it has, not by *binsize*.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, binsize is not positive, values
        length does not match intervals, ``func`` is not one of the
        seven supported reductions, or an interval has a missing
        coordinate, a negative start, start >= end, an unknown
        chromosome or an end past the chromosome end.

    See Also
    --------
    gtrack_create_sparse : Create a Sparse track.
    gtrack_create : Create a track from a track expression.
    gtrack_modify : Modify values of an existing Dense track.
    gtrack_import : Import a track from a file.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> import pandas as pd
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pd.DataFrame({"chrom": ["1"], "start": [0], "end": [100]})
    >>> pm.gtrack_create_dense("test_dn", "Test", intervs, [5.0], 50)  # doctest: +SKIP
    >>> pm.gtrack_rm("test_dn", force=True)  # doctest: +SKIP
    """
    _create_dense(track, description, intervals, values, binsize, defval, func)


def _create_dense(track: str, description: str, intervals: Intervals, values: Any, binsize: int,
                  defval: float = np.nan, func: str = "weighted.mean") -> None:
    """gtrack_create_dense. No intervals make a track of defval."""
    _checkroot()
    _validate_track_name(track)

    _dense_func(func)
    binsize = int(binsize)
    if binsize <= 0:
        raise ValueError("binsize must be a positive integer")
    defval = float(defval)

    data = _normalize_intervals_df(intervals)
    vals = np.asarray(_host(values), dtype=np.float64)
    if len(vals) != len(data):
        raise ValueError("Length of values must match the number of intervals")
    if len(data) == 0:
        data = _empty_records()
    else:
        # _normalize_intervals_df already returns a copy; no need to copy again
        data["value"] = vals
        data = _canonicalize_known_chroms(data)

    with _atomic_track_create(track):
        _pymisha.pm_track_create_dense(
            track, _df2pymisha(data), int(binsize), float(defval), _dense_func(func)
        )

    # On indexed DBs the C++ writer (pm_track_create_dense) already
    # produced track.dat + track.idx directly, so we skip the post-create
    # convert step. Byte-identical to the per-chrom + convert pipeline.
    if func == "weighted.mean":
        created_by = (
            f'gtrack.create_dense("{track}", description, intervals, values, '
            f"{binsize}, {defval:g})"
        )
    else:
        created_by = (
            f'gtrack.create_dense("{track}", description, intervals, values, '
            f'{binsize}, {defval:g}, func="{func}")'
        )
    _publish_created_track(track, description, created_by, {"type": "dense", "binsize": str(binsize)})


def _bin_overlap_sums(starts: np.ndarray, ends: np.ndarray, weights: np.ndarray,
                      binsize: int, num_bins: int) -> np.ndarray:
    """Per bin, the sum of weight * (bases of the interval in the bin) over the intervals."""
    out = np.zeros(num_bins, dtype=np.float64)
    if len(starts) == 0:
        return out
    fb = starts // binsize
    lb = (ends - 1) // binsize
    single = fb == lb
    np.add.at(out, fb[single], weights[single] * (ends[single] - starts[single]))
    multi = ~single
    m_fb, m_lb, m_w = fb[multi], lb[multi], weights[multi]
    np.add.at(out, m_fb, m_w * ((m_fb + 1) * binsize - starts[multi]))
    np.add.at(out, m_lb, m_w * (ends[multi] - m_lb * binsize))
    for j in np.flatnonzero(m_lb > m_fb + 1):
        out[m_fb[j] + 1 : m_lb[j]] += m_w[j] * binsize
    return out


@_shared._with_umask()   # database writes carry misha's permissions
def _write_dense_direct(track_dir: Path, track: str, description: str, intervals: Any, values: Any,
                        binsize: int, defval: float) -> None:
    """The files of the track *track* of gtrack_create_dense_direct, written in *track_dir*."""
    data = _normalize_intervals_df(intervals)
    vals = np.asarray(_host(values), dtype=np.float64)
    if len(vals) != len(data):
        raise ValueError("Length of values must match the number of intervals")

    data["value"] = vals
    data = _canonicalize_known_chroms(data)

    # Get chromosome sizes
    from .intervals import gintervals_all

    chrom_sizes_df = gintervals_all()
    chrom_sizes = {
        c: int(e)
        for c, e in zip(chrom_sizes_df["chrom"], chrom_sizes_df["end"], strict=False)
    }

    track_dir.mkdir(parents=True, exist_ok=True)
    vars_dir = track_dir / "vars"
    vars_dir.mkdir(exist_ok=True)

    # Group intervals by chromosome
    grouped = data.groupby("chrom", sort=False)

    for chrom, chrom_size in chrom_sizes.items():
        num_bins = math.ceil(chrom_size / binsize)
        dense: np.ndarray = np.full(num_bins, defval, dtype=np.float32)

        if chrom in grouped.groups:
            grp = grouped.get_group(chrom)
            # As gtrack_create_dense: the weighted mean of the float values by their overlap
            # with the bin, defval weighing the bases no interval with a value covers
            ok = ~np.isnan(grp["value"].values)
            starts = grp["start"].values.astype(np.int64)[ok]
            ends = np.minimum(grp["end"].values.astype(np.int64)[ok], chrom_size)
            grp_vals = grp["value"].values.astype(np.float32).astype(np.float64)[ok]
            keep = ends > starts
            starts, ends, grp_vals = starts[keep], ends[keep], grp_vals[keep]

            wsum = _bin_overlap_sums(starts, ends, grp_vals, binsize, num_bins)
            weight = _bin_overlap_sums(starts, ends, np.ones(len(starts)), binsize, num_bins)
            # bases under at least one interval: the overlaps of the intervals' union
            order = np.argsort(starts, kind="stable")
            s_sorted, e_sorted = starts[order], np.maximum.accumulate(ends[order])
            new_run = np.ones(len(s_sorted), dtype=bool)
            new_run[1:] = s_sorted[1:] > e_sorted[:-1]
            run_ends = np.append(e_sorted[np.flatnonzero(new_run)[1:] - 1], e_sorted[-1:])
            covered = _bin_overlap_sums(s_sorted[new_run], run_ends, np.ones(int(new_run.sum())),
                                        binsize, num_bins)
            if not np.isnan(defval):
                widths = np.minimum(binsize, chrom_size - np.arange(num_bins, dtype=np.int64) * binsize)
                uncovered = widths - covered
                part = uncovered > 0
                wsum[part] += defval * uncovered[part]
                weight[part] += uncovered[part]
            with np.errstate(invalid="ignore", divide="ignore"):
                dense = np.where(weight > 0, wsum / weight, np.nan).astype(np.float32)

        # Write binary: [uint32 binsize][float32 x num_bins]
        out_path = track_dir / chrom
        with open(out_path, "wb") as fout:
            fout.write(struct.pack("<I", binsize))
            fout.write(np.ascontiguousarray(dense))   # (tofile loses the errors of its last flush)

    # Write .attributes (null-separated binary format)
    now_str = _datetime.datetime.now().ctime()
    user = _getpass.getuser()
    created_by = (
        f'gtrack.create_dense("{track}", description, intervals, '
        f"values, {binsize}, {defval:g})"
    )
    attrs = {
        "created.by": created_by,
        "created.date": now_str,
        "created.user": user,
        "description": str(description),
        "type": "dense",
        "binsize": str(binsize),
    }
    _write_attributes_file(track_dir / ".attributes", attrs)


@_shared._with_umask()   # database writes carry misha's permissions
def gtrack_create_dense_direct(
    track: str,
    description: str,
    intervals: Intervals,
    values: Any,
    binsize: int,
    defval: float = np.nan,
    reload: bool = True,
) -> None:
    """
    Create a Dense track by writing binary files directly.

    Gives the same track as :func:`gtrack_create_dense` with its default
    ``func="weighted.mean"`` (there is no ``func`` here): each bin holds the
    mean of the values of the intervals overlapping it, weighted by the
    overlap, with *defval* weighing the bases no interval covers. The
    per-chromosome binary files and the ``.attributes`` file are written
    from Python instead of through the C++ layer. The intervals are checked
    as :func:`gtrack_create_dense` checks them.

    On an indexed database the track is converted to the indexed format
    after writing, only when *reload* is True; with ``reload=False`` it
    stays in the per-chromosome format, which an indexed database also
    reads (:func:`gtrack_convert_to_indexed` converts it).

    Parameters
    ----------
    track : str
        Name for the new track.
    description : str
        Human-readable description stored as a track attribute.
    intervals : pandas.DataFrame
        One-dimensional intervals with columns ``chrom``, ``start``,
        ``end``.
    values : array-like of float or torch tensor
        Numeric values, one per interval. Length must match the number
        of rows in *intervals*. A torch tensor may be on any device.
    binsize : int
        Bin size in base pairs. Must be a positive integer.
    defval : float, default numpy.nan
        Default value for bins not covered by any interval.
    reload : bool, default True
        If True, reload the genome database after writing. Set to False
        when creating many tracks in a batch and call
        ``gdb_reload()`` once at the end.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists or its name is not valid, *binsize* is
        not positive, the number of values differs from the number of
        intervals, or an interval is not valid (an unknown chromosome, an
        end past the chromosome end).

    See Also
    --------
    gtrack_create_dense : Create a Dense track via the C++ bridge.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals("1", [0, 150], [150, 300])
    >>> pm.gtrack_create_dense_direct("direct_example", "two intervals", intervs, [1.0, 3.0], 100)
    >>> pm.gextract("direct_example", pm.gintervals("1", 0, 300), iterator=100)["direct_example"].tolist()
    [1.0, 2.0, 3.0]
    >>> pm.gtrack_rm("direct_example", force=True)
    """
    _checkroot()
    _validate_track_name(track)

    binsize = int(binsize)
    if binsize <= 0:
        raise ValueError("binsize must be a positive integer")
    defval = float(defval)

    with _atomic_track_create(track) as track_dir:
        _write_dense_direct(track_dir, track, description, intervals, values, binsize, defval)

    if reload:
        try:
            _pm_dbreload(_target_root(), tracks=[track])
            if _db_is_indexed(_shared._GROOT):
                _index_created_track(track, remove_old=True)
                _pm_dbreload(_target_root(), tracks=[track])
        except Exception as exc:
            warnings.warn(
                f"post-create steps failed for track '{track}': {exc}; "
                "the track was created but may have incomplete attributes",
                stacklevel=2,
            )
            raise


def _is_tensor(x: Any) -> bool:
    """Whether x is a torch tensor (torch is not imported for this)."""
    torch = sys.modules.get("torch")
    return torch is not None and bool(torch.is_tensor(x))


def _host(x: Any) -> Any:
    """x, or a torch tensor on any device as a numpy array in host memory."""
    if not _is_tensor(x):
        return x
    t = x.detach().cpu()
    if t.is_floating_point() and t.dtype != sys.modules["torch"].float64:
        t = t.float()      # numpy has no bfloat16
    return t.numpy()


def _column(vals: Any, j: int, rows: np.ndarray | None) -> np.ndarray:
    """Column j of a (rows, columns) array or torch tensor as float32 in host memory, at
    *rows* (all when None). A tensor is copied one column at a time."""
    if _is_tensor(vals):
        torch = sys.modules["torch"]
        col: np.ndarray = vals[:, j].to("cpu", torch.float32).numpy()
    else:
        col = vals[:, j]
    return col if rows is None else col[rows]


def _dense_bin_columns(starts: np.ndarray, ends: np.ndarray, vals: Any,
                       binsize: int, chrom_size: int, rows: np.ndarray | None = None) -> Iterable[np.ndarray]:
    """The Dense bins of one chromosome for each column of *vals* (a row per interval, or
    with *rows* the rows of the intervals; a numpy array or a torch tensor): each bin is the
    mean of the values weighted by their overlap with it, NaN where no value covers it (as
    gtrack_create_dense with defval NaN), except that an infinite value is dropped, as NaN is,
    where gtrack_create_dense makes NaN of every bin it covers."""
    num_bins = math.ceil(chrom_size / binsize)
    aligned = (
        len(starts) > 0
        and not (starts % binsize).any()
        # only an interval in the last bin may end short of the next bin (the chromosome end)
        and bool(((ends == starts + binsize)
                  | ((ends == chrom_size) & (starts == (num_bins - 1) * binsize))).all())
        and bool((np.diff(starts) > 0).all())
    )
    if aligned:   # one interval per bin: nothing to average
        bins = starts // binsize
        for j in range(vals.shape[1]):
            dense = np.full(num_bins, np.nan, dtype=np.float32)
            dense[bins] = _column(vals, j, rows)
            dense[np.isinf(dense)] = np.nan
            yield dense
        return
    # every (interval, bin) pair that overlaps, once for all the columns
    first = starts // binsize
    per_interval = (ends - 1) // binsize - first + 1
    interval = np.repeat(np.arange(len(starts)), per_interval)
    offset = np.arange(len(interval)) - np.repeat(np.cumsum(per_interval) - per_interval, per_interval)
    bins = first[interval] + offset
    overlap = (np.minimum(ends[interval], (bins + 1) * binsize)
               - np.maximum(starts[interval], bins * binsize)).astype(np.float64)
    for j in range(vals.shape[1]):
        col = _column(vals, j, rows).astype(np.float64)
        col[np.isinf(col)] = np.nan   # an Inf would spread over a whole bin
        col = col[interval]
        ok = ~np.isnan(col)
        wsum = np.bincount(bins[ok], weights=overlap[ok] * col[ok], minlength=num_bins)
        weight = np.bincount(bins[ok], weights=overlap[ok], minlength=num_bins)
        with np.errstate(invalid="ignore", divide="ignore"):
            yield np.where(weight > 0, wsum / weight, np.nan).astype(np.float32)


def _dense_track_index(sizes: dict[str, int], binsize: int) -> tuple[dict[str, int], bytes]:
    """Offsets in track.dat and the common track.idx of a set of dense tracks.

    As in pm_track_convert_to_indexed, each extent includes the bin size. The
    checksum covers the packed entries without their reserved fields.
    """
    from ._crc64 import crc64_finalize, crc64_incremental, crc64_init

    ids = _pymisha.pm_chrom_ids(list(sizes))
    offsets = {}
    entries = bytearray()
    pos = 0
    crc = crc64_init()
    for cid, chrom in sorted(zip(ids, sizes, strict=True)):
        length = 4 + 4 * math.ceil(sizes[chrom] / binsize)
        offsets[chrom] = pos
        entry = struct.pack("<IQQI", cid, pos, length, 0)
        entries.extend(entry)
        crc = crc64_incremental(crc, entry[:20])
        pos += length
    header = struct.pack("<8sIIIQQ", b"MISHATDX", 1, 0, len(ids), 1, crc64_finalize(crc))
    return offsets, header + entries


class _TrackWriter:
    """What :func:`gtrack_writer` yields. Only ``write`` is public."""

    def __init__(self, tracks: list[str], staging: list[Path], binsize: int,
                 groot: str | None = None, *, indexed: bool = False) -> None:
        from .intervals import gintervals_all

        self._groot = groot
        self._tracks = tracks
        self._staging = staging
        self._binsize = binsize
        sizes = gintervals_all()
        self._sizes = {str(c): int(e) for c, e in zip(sizes["chrom"], sizes["end"], strict=True)}
        self._written: set[str] = set()
        # The mode of each file is checked: a call on another thread can change the process umask
        # while this one writes (_save).
        umask = _shared._config_umask()
        if umask is None:
            umask = os.umask(0o022)
            os.umask(umask)
        self._mode = 0o666 & ~umask
        self._offsets: dict[str, int] = {}
        self._index = b""
        if indexed:
            self._offsets, self._index = _dense_track_index(self._sizes, binsize)
            self._mode = 0o660  # the converter creates both indexed files under umask 007
        self._lock = threading.Lock()
        self._closed = False
        self._pid = os.getpid()

    def _open(self, path: str, flags: int) -> int:
        # Chromosomes can arrive out of order and share the same indexed file.
        if self._index:
            flags &= ~os.O_TRUNC
        return os.open(path, flags, self._mode)

    def _write_batch(self, chrom: str, columns: Iterable[np.ndarray], files: dict,
                     start: int, first: bool, last: bool) -> None:
        """Write consecutive model bins. Only the writer thread dispatches batches.

        Keep at most 128 files between batches across all chromosomes. Other
        columns reopen their file at the next batch's absolute byte offset.
        """
        import resource
        from itertools import islice

        _check_writer_pid(self._pid)
        with self._lock:
            if self._closed:
                raise RuntimeError("the tracks were rolled back: nothing more can be written")
            if chrom in self._written:
                raise ValueError(f"chromosome {chrom} was already written")
            filename = "track.dat" if self._index else chrom
            offset = self._offsets.get(chrom, 0)
            header = struct.pack("<I", self._binsize)
            prefix = np.full(start if first else 0, np.nan, dtype=np.float32)
            total = math.ceil(self._sizes[chrom] / self._binsize)
            limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
            available = (128 if limit == resource.RLIM_INFINITY else min(128, limit // 2)) - len(files)

            def save(item: tuple[int, tuple[Path, np.ndarray]]) -> None:
                i, (stage, col) = item
                key = chrom, i
                fout = files.get(key)
                if fout is None:
                    # The writer closes retained files on the last batch or on rollback.
                    fout = open(stage / filename, "wb" if first else "r+b", opener=self._open)  # noqa: SIM115
                    if first and not last and i < available:
                        files[key] = fout
                try:
                    if first:
                        if stat.S_IMODE(os.fstat(fout.fileno()).st_mode) != self._mode:
                            os.fchmod(fout.fileno(), self._mode)
                        fout.seek(offset)
                        fout.write(header)
                        fout.write(prefix)
                    else:
                        fout.seek(offset + 4 + 4 * start)
                    fout.write(col)
                    if last:
                        fout.write(np.full(total - start - len(col), np.nan, dtype=np.float32))
                finally:
                    if last or key not in files:
                        files.pop(key, None)
                        fout.close()

            pairs = enumerate(zip(self._staging, columns, strict=True))
            if len(self._staging) < 4 or not _shared._config_multitasking():
                for pair in pairs:
                    save(pair)
            else:
                while group := list(islice(pairs, 16)):
                    _shared._map_threads(save, group, 4)
            if last:
                self._written.add(chrom)

    def _save(self, chrom: str, columns: Iterable[np.ndarray]) -> None:
        # A file is created with the writer's mode, which the process umask can only narrow, and
        # its mode is set only when it did not get it (a process umask that removes a bit of it, a
        # default ACL): setting it on every file is a round trip to the file server for each.
        header = struct.pack("<I", self._binsize)
        filename = "track.dat" if self._index else chrom
        for stage_dir, dense in zip(self._staging, columns, strict=True):
            with open(stage_dir / filename, "wb", opener=self._open) as fout:
                if stat.S_IMODE(os.fstat(fout.fileno()).st_mode) != self._mode:
                    os.fchmod(fout.fileno(), self._mode)
                if self._index:
                    fout.seek(self._offsets[chrom])
                fout.write(header)
                fout.write(np.ascontiguousarray(dense))   # (tofile loses the errors of its last flush)

    def _write_indexes(self) -> None:
        if self._index:
            for stage_dir in self._staging:
                with open(stage_dir / "track.idx", "xb", opener=self._open) as fout:
                    if stat.S_IMODE(os.fstat(fout.fileno()).st_mode) != self._mode:
                        os.fchmod(fout.fileno(), self._mode)
                    fout.write(self._index)

    def write(self, chrom: str, starts: Any, ends: Any, values: Any) -> None:
        """Write one chromosome of every track.

        Parameters
        ----------
        chrom : str
            Chromosome name; aliases are resolved (``1`` for ``chr1``). A chromosome the
            database does not have is skipped with a warning.
        starts, ends : array-like of int
            The intervals the values cover. They need not follow the track's bins: each
            bin gets the mean of the values weighted by their overlap with it, and bins
            no value covers are NaN. An interval that ends past the chromosome end is
            clipped.
        values : array-like of float or torch tensor
            One row per interval and one column per track, in the order of the tracks.
            A writer of one track also takes a 1D array. NaN is a missing value;
            infinite values are written as NaN. A torch tensor may be on any device
            (a GPU's predictions): it is copied to host memory one column at a time, as
            float32. ``starts`` and ``ends`` may be tensors too.

        Raises
        ------
        ValueError
            If the chromosome was already written, the shapes do not match, or an interval
            starts after its end (an empty interval, start equal to end, is skipped).
        RuntimeError
            If called in another process than the one that created the writer, such as a
            forked one: what that process writes would be lost.
        """
        _check_writer_pid(self._pid)
        _check_writer_root(self._groot)
        try:
            name = str(_pymisha.pm_normalize_chroms([str(chrom)])[0])
        except (_pymisha.error, IndexError):
            name = ""
        if name not in self._sizes:
            warnings.warn(
                f"chromosome {chrom} is not in the database and is not written",
                stacklevel=user_stacklevel(),
            )
            return
        if name in self._written:
            raise ValueError(f"chromosome {name} was already written")
        size = self._sizes[name]
        starts = _shared._checked_int64(_host(starts), "starts")
        ends = _shared._checked_int64(_host(ends), "ends")
        if starts.shape == ends.shape and (starts > ends).any():
            i = int(np.flatnonzero(starts > ends)[0])
            raise ValueError(f"Interval ({name}, {starts[i]}, {ends[i]}): start coordinate must be lesser than "
                             "end coordinate. misha uses 0-based, half-open [start, end) coordinates; if your "
                             "input is 1-based (GFF/GTF/VCF), subtract 1 from start.")
        ends = np.minimum(ends, size)
        # a tensor stays where it is and is copied to host memory a column at a time
        vals = values.detach() if _is_tensor(values) else np.asarray(values, dtype=np.float32)
        if vals.ndim == 1:
            vals = vals[:, None]
        if starts.ndim != 1 or starts.shape != ends.shape:
            raise ValueError("starts and ends must be 1D arrays of one length")
        if vals.ndim != 2 or tuple(vals.shape) != (len(starts), len(self._tracks)):
            raise ValueError(
                f"values must have a row per interval and a column per track "
                f"({len(starts)} intervals, {len(self._tracks)} tracks); got shape {tuple(vals.shape)}"
            )
        if len(starts) and int(starts.min()) < 0:
            raise ValueError("starts must not be negative")
        keep = ends > starts
        rows = None
        if not keep.all():   # vals is copied only when rows are dropped, a tensor never
            starts, ends = starts[keep], ends[keep]
            if _is_tensor(vals):
                rows = np.flatnonzero(keep)
            else:
                vals = vals[keep]
        self._write_dense(name, _dense_bin_columns(starts, ends, vals, self._binsize, size, rows))

    def _write_dense(self, name: str, columns: Iterable[np.ndarray]) -> None:
        """Write a chromosome from float32 columns already on the track's bins, one per
        track. *columns* may be a generator, so one column is in memory at a time."""
        _check_writer_pid(self._pid)
        with self._lock:
            if self._closed:
                raise RuntimeError("the tracks were rolled back: nothing more can be written")
            if name in self._written:
                raise ValueError(f"chromosome {name} was already written")
            self._save(name, columns)
            self._written.add(name)

    def _close(self) -> None:
        """Refuse every later write; one under way on another thread ends first."""
        with self._lock:
            self._closed = True

    def _fill_unwritten(self) -> None:
        for chrom, size in self._sizes.items():
            if chrom not in self._written:
                empty = np.full(math.ceil(size / self._binsize), np.nan, dtype=np.float32)
                self._save(chrom, [empty] * len(self._tracks))


def _check_writer_pid(pid: int) -> None:
    """Refuse a write to a writer, or the end of its block, in another process than the one that
    created it (pid): what a forked process writes is not recorded in the writer of that one,
    which would publish those chromosomes as NaN. Threads of that process pass."""
    if os.getpid() != pid:
        raise RuntimeError(f"the writer was created in another process (pid {pid}): write to it and end its "
                           "block in that process")


def _check_writer_root(groot: str | None) -> None:
    """Refuse a write or close of a writer while another database than its own is the working one."""
    if groot is not None and groot != _shared._GROOT:
        raise ValueError(f"the writer was created in the database {groot}, but the working database is "
                         f'{_shared._GROOT or "not set"}: call gsetroot("{groot}") before writing to or closing it')


@contextlib.contextmanager
def _at_gwd(gwd: str | None):
    """The working directory set to gwd for the block (the names of a writer's tracks are relative
    to the directory it was created in), and back after it."""
    cur = _shared._GWD
    if gwd is None or cur is None or cur == gwd:
        yield
        return
    from .db import _set_gwd

    _set_gwd(gwd)
    try:
        yield
    finally:
        _set_gwd(cur)


def _recover_writer_backups(names: list[str], finals: list[Path], root: str | None) -> list[Path]:
    # Old tracks a writer killed during its swap left under their hidden names: back in
    # place if the track is missing, removed at the end of this write otherwise
    stale: list[Path] = []
    put_back = []
    for name, final in zip(names, finals, strict=True):
        pattern = glob.escape(str(final.parent / f".{final.name}.replaced.")) + "*"
        for aside in map(Path, glob.glob(pattern)):
            if os.path.lexists(final):
                stale.append(aside)
            else:
                os.rename(aside, final)
                _shared._invalidate_dir_cache(final)
                put_back.append(name)
    if put_back:
        _pm_dbreload(root, tracks=put_back)
    return stale


@contextlib.contextmanager
def gtrack_writer(
    tracks: str | list[str],
    binsize: int,
    description: str = "",
    overwrite: bool = False,
    attrs: dict[str, Any] | None = None,
    rank: int | None = None,
    world_size: int | None = None,
    staging: str | os.PathLike[str] | None = None,
) -> Any:
    """
    Create Dense tracks one chromosome at a time.

    For values that are computed chromosome by chromosome, such as the predictions of a
    sequence model with one column per output: the block calls ``write`` once per
    chromosome and only that chromosome is held in memory. Publication starts
    when the block ends. Each track is published by its own rename, so a reader
    in another session can see a subset while publication is in progress.
    A failed block or publication rolls back tracks written by this writer.

    The track names are relative to the directory (:func:`gdir_cd`) the writer was
    created in, wherever the block ends. ``write`` and the end of the block need the
    writer's database to be the working one: after :func:`gsetroot` to another
    database ``write`` raises (and works again once its database is set back), and a
    block that ends then raises and creates no track.

    ``write`` and the end of the block work only in the process that created the writer;
    its threads can write. In another process, such as one forked by
    :mod:`multiprocessing`, ``write`` raises ``RuntimeError``, since what that process
    writes would be lost, and a block that ends there neither publishes nor rolls back:
    it raises ``RuntimeError``, or the exception that ended it, and leaves what was
    written to the process that created the writer.

    To write from several processes, on one node or several, start ``world_size``
    processes (with ``torchrun``, a Slurm array, ...) and open the writer in each
    with its ``rank`` and the same ``world_size`` and ``staging``. Each process
    writes the chromosomes it chooses into ``staging`` and creates no track. Once
    every process has ended its block, one call of :func:`gtrack_writer_finish`
    creates the tracks. :func:`gtrack_create_from_model` runs in processes the same
    way.

    Parameters
    ----------
    tracks : str or list of str
        Names of the tracks to create.
    binsize : int
        Bin size of the tracks in base pairs.
    description : str, default ""
        Description stored as an attribute of every track.
    overwrite : bool, default False
        Replace tracks that exist. Without it an existing track is an error. A track
        being replaced is kept under a hidden name until the new one is in place; if
        the process is killed at that moment, the next writer of that track puts the
        old one back.
    attrs : dict, optional
        Attributes to set on the tracks, ``{name: value}``. A value that is a dict is
        looked up by track name, ``{name: {track: value}}``. Empty values are skipped.
        The dict is read when the block ends, so the block can add values to it;
        with ``staging`` it is read when the call starts.
    rank, world_size : int, optional
        The number of this process, from 0 to ``world_size - 1``, and the number
        of processes, as ``torch.distributed`` names them. Give both with
        ``staging``. The processes choose which chromosomes each one writes; a
        chromosome is written whole by one process, and one that no process
        writes is all NaN.
    staging : str or path-like, optional
        The directory the processes write into, the same for all of them, on a
        filesystem that every process and the call of :func:`gtrack_writer_finish`
        see, outside the database's tracks directory. On the database's filesystem
        the finish call links the files into the tracks instead of copying them.
        It is created if missing and outlives the call. It must be empty or hold
        only the files of this same run: a directory with files of a run with
        other arguments, or with other files, is refused.

    Yields
    ------
    writer
        An object with one method, ``write(chrom, starts, ends, values)``; see
        :meth:`_TrackWriter.write`. A chromosome that is never written is all NaN.
        With ``staging``, the end of the block records what this process wrote
        and creates no track.

    Raises
    ------
    ValueError
        If a track exists and *overwrite* is False, a name is given twice, or
        *binsize* is not positive. With ``staging``, also if the directory holds
        the files of another run or other files, the run was already published,
        or an interval set has the name of a track, before anything is written;
        and when the block ends, if ``attrs`` changed in it, or if this ``rank``
        was started again in another process meanwhile.
    BlockingIOError
        If another writer is publishing in the same tracks namespace.
    RuntimeError
        If the block ends in another process than the one that created the writer.

    Notes
    -----
    With ``staging``, a process writes its chromosomes as the files of the
    tracks into a directory of its own inside ``staging``, and records the
    arguments of the run there: the tracks, ``binsize``, the number of
    processes, the database's chromosomes and their sizes, the directories of
    the tracks relative to the database's root, ``description``, ``overwrite``
    and ``attrs``. The path of the database and the version of pymisha are not
    recorded, so the processes may run on nodes that mount the database at
    different paths. A process whose arguments differ from those another
    process recorded is refused when it starts. Two processes that write the
    same chromosome are not refused then: :func:`gtrack_writer_finish` refuses
    them. A block that raises removes the process's files and records the
    failure; a process that is killed leaves its files and is seen as
    unfinished. Run that rank again: it starts over and replaces what it wrote
    before, and the files of the other ranks are kept. If the process it
    replaces is still running, that process removes its files when its block
    ends and raises ``ValueError`` (or the exception that ended the block)
    without recording anything. pymisha never removes a staging directory, nor
    the files of another run in it: to change the arguments, give another
    directory or remove this one.

    See Also
    --------
    gtrack_writer_finish : Create the tracks of the processes.
    gtrack_create_dense : Create one Dense track from intervals and values.
    gtrack_import_parquet : Create Dense tracks from the columns of Parquet files.

    Examples
    --------
    >>> import numpy as np
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> starts = np.arange(0, 500000, 1000)
    >>> preds = np.ones((len(starts), 2))
    >>> with pm.gtrack_writer(["pred_a", "pred_b"], binsize=1000) as w:
    ...     w.write("chr1", starts, starts + 1000, preds)
    >>> pm.gtrack_info("pred_a")["type"]
    'dense'
    >>> pm.gtrack_rm("pred_a", force=True)
    >>> pm.gtrack_rm("pred_b", force=True)
    """
    _checkroot()
    names = [tracks] if isinstance(tracks, str) else [str(t) for t in tracks]
    if not names:
        raise ValueError("no tracks to write")
    twice = sorted({t for t in names if names.count(t) > 1})
    if twice:
        raise ValueError(f"track named more than once: {', '.join(twice)}")
    binsize = _writer_binsize(binsize)
    if attrs is not None and not isinstance(attrs, dict):
        raise ValueError("attrs must be a dict of attribute name -> value")
    fn = "gtrack_writer"
    ranked = _ranks.rank_args(rank, world_size, staging, fn)
    if ranked is not None:
        rank_, world, path = ranked
        _ranks.outside_tracks(path, fn)
        run = _ranks.run_of(names, world, description, overwrite, attrs, fn, binsize=binsize)
        with _ranks.rank_files(_ranks.WRITER, run, rank_, path, fn, groot=_shared._GROOT) as writer:
            yield writer
            if _writer_attrs(names, attrs) != run["attrs"]:
                raise ValueError(f"{fn}: attrs changed in the block, but with staging they are read when "
                                 "the call starts; give them to the call")
        return
    with _stage_tracks(names, overwrite) as stage_dirs:
        writer = _TrackWriter(names, stage_dirs, binsize, _shared._GROOT,
                              indexed=_db_is_indexed(_target_root()))
        try:
            yield writer
        except BaseException:
            writer._close()     # before the rollback removes what it writes into
            raise
        _end_writer(writer, description, _writer_attrs(names, attrs))
        writer._write_indexes()


def gtrack_writer_finish(staging: str | os.PathLike[str]) -> list[str]:
    """
    Create the tracks that the processes of a :func:`gtrack_writer` run wrote into ``staging``.

    Call it once every process (``rank`` 0 to ``world_size - 1``) has ended
    its block, in the database the processes ran in (which may be mounted at
    another path here) and in the directory (:func:`gdir_cd`) they ran in.
    The database is recognized by its chromosomes and their sizes. The
    tracks take the ``binsize``, ``description`` and ``attrs`` the processes
    were given, and are published as one unit, as :func:`gtrack_writer`
    publishes them: if anything fails, no track is created, and the tracks
    being replaced (``overwrite=True``) are kept. A chromosome that no
    process wrote is all NaN.

    Parameters
    ----------
    staging : str or path-like
        The ``staging`` directory of the processes.

    Returns
    -------
    list of str
        The names of the tracks created, in the order given to the processes.

    Raises
    ------
    ValueError
        If a process has not run, has not finished (it is still running, or
        was killed) or failed; if the processes were given different
        arguments; if two processes wrote the same chromosome; if the
        chromosomes of the working database, their sizes or the directory the
        tracks would be created in are not those of the processes; if the run
        was already published; if ``staging`` holds files :func:`gtrack_writer`
        did not write (those of a :func:`gtrack_create_from_model` run among
        them); or, as in :func:`gtrack_writer`, if a track exists and the
        processes were not given ``overwrite=True``.

    Notes
    -----
    A chromosome file of a track is a hard link to the file in ``staging``
    where the two are on one filesystem, and a copy otherwise. Nothing in
    ``staging`` changes until the tracks are published, so after a failure
    the call can be made again once its cause is fixed (for two processes
    that wrote one chromosome, once one of them has run again without it).
    Once the tracks are published, their files are removed from ``staging``,
    and the records of the run stay there with one of the publication: a
    second call, or a process of another run given the same directory, is
    refused. The directory itself is not removed.

    See Also
    --------
    gtrack_writer : Write the tracks, or one process's chromosomes of them.
    gtrack_create_from_model_finish : The same for the processes of :func:`gtrack_create_from_model`.

    Examples
    --------
    >>> import shutil, tempfile
    >>> import numpy as np
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> staging = tempfile.mkdtemp()

    Each rank runs in a process of its own, started by a launcher, and writes
    the chromosomes it chose; here they run one after the other, and no rank
    writes chrX:

    >>> mine = {0: "chr1", 1: "chr2"}
    >>> sizes = {"chr1": 500000, "chr2": 300000}
    >>> for rank in range(2):
    ...     with pm.gtrack_writer("pred", binsize=1000, rank=rank, world_size=2, staging=staging) as w:
    ...         starts = np.arange(0, sizes[mine[rank]], 1000)
    ...         w.write(mine[rank], starts, starts + 1000, np.full(len(starts), rank))
    >>> pm.gtrack_writer_finish(staging)
    ['pred']
    >>> pm.gextract("pred", pm.gintervals(["chr1", "chr2", "chrX"], 0, 1000))["pred"].tolist()
    [0.0, 1.0, nan]
    >>> pm.gtrack_rm("pred", force=True)
    >>> shutil.rmtree(staging)
    """
    return _ranks.publish(_ranks.WRITER, staging, "gtrack_writer_finish")


def _writer_attrs(names: list[str], attrs: dict[str, Any] | None) -> list[dict[str, str]]:
    """The attributes of each track out of ``attrs`` of :func:`gtrack_writer`: a dict value is
    looked up by track name, and None is skipped."""
    out = []
    for name in names:
        values = {a: (v.get(name) if isinstance(v, dict) else v) for a, v in (attrs or {}).items()}
        out.append({a: str(v) for a, v in values.items() if v is not None})
    return out


def _each_stage(action: Callable[[Path], None], staging: list[Path]) -> None:
    """Finish independent staging I/O before publication or cleanup can start."""
    if len(staging) < 4 or not _shared._config_multitasking():
        for path in staging:
            action(path)
    else:
        _shared._map_threads(action, staging, 4)


def _end_writer(writer: _TrackWriter, description: str, track_attrs: list[dict[str, str]]) -> None:
    """The end of a writer's block before publication: the chromosomes not written become
    NaN, and each track gets its attributes."""
    _check_writer_pid(writer._pid)   # before anything is written into the staging of that process
    with _shared._with_umask():
        writer._fill_unwritten()
        attributes = dict(zip(writer._staging, zip(writer._tracks, track_attrs, strict=True), strict=True))

        def write_attrs(stage_dir: Path) -> None:
            name, attrs = attributes[stage_dir]
            created_by = f'gtrack_writer("{name}", binsize={writer._binsize})'
            _write_created_attrs_at_path(stage_dir, description, created_by, attrs)

        _each_stage(write_attrs, writer._staging)


def _writer_binsize(binsize: int) -> int:
    if isinstance(binsize, bool) or not isinstance(binsize, numbers.Integral) or binsize <= 0:
        raise ValueError("binsize must be a positive integer")
    return int(binsize)


@contextlib.contextmanager
def _stage_tracks(names: list[str], overwrite: bool):
    """Stage complete track directories, then publish, index and roll back as a unit."""
    for name in names:
        _validate_track_name(name)
    root = _target_root()
    groot, gwd = _shared._GROOT, _shared._GWD     # the names are relative to the directory gwd
    finals = [_track_dir_for_create(t) for t in names]
    interval_paths = [Path(_shared._names_dir()) / f"{name.replace('.', '/')}.interv" for name in names]
    parents = {f.parent for f in finals}
    locks = [_namespace_publication_lock(final) for final in finals]
    for interval_path in interval_paths:
        lock = _namespace_publication_lock(interval_path)
        if os.access(lock.parent, os.W_OK):
            locks.append(lock)
    with _shared._with_umask():
        for parent in parents:
            parent.mkdir(parents=True, exist_ok=True)
        with _publication_locks(locks):
            _recover_writer_backups(names, finals, root)
            for name, final in zip(names, finals, strict=True):
                if not (overwrite and os.path.lexists(final)):
                    _ensure_track_absent(name)

    staging = [f.parent / _gdb_staging_name(f.name) for f in finals]
    pid = os.getpid()
    asides = [f.parent / f".{f.name}.replaced.{pid}.{secrets.token_hex(4)}" for f in finals]
    publishing: dict[int, os.stat_result] = {}
    with contextlib.ExitStack() as publication:
        try:
            with _shared._with_umask():   # database writes carry misha's permissions
                _each_stage(Path.mkdir, staging)
            yield staging
            if groot != _shared._GROOT:
                names_shown = ", ".join(names)
                raise ValueError(f"the gtrack_writer block ended while the working database is "
                                 f'{_shared._GROOT or "not set"}, not the writer\'s database {groot}: the '
                                 f"track{'s' if len(names) > 1 else ''} {names_shown} "
                                 f"{'were' if len(names) > 1 else 'was'} not created. End the block while "
                                 f"{groot} is the working database")
            with _shared._with_umask():
                _each_stage(_fsync_tree, staging)
                publication.enter_context(_publication_locks(locks))
                with _at_gwd(gwd):
                    stale = _recover_writer_backups(names, finals, root)
                    intervals = set(_pymisha.pm_interv_names())
                    for name, final, interval_path in zip(names, finals, interval_paths, strict=True):
                        if (name in intervals or os.path.lexists(interval_path)
                                or os.path.lexists(final.with_suffix(".interv"))):
                            raise ValueError(f"Interval {name} already exists")
                        if not overwrite and os.path.lexists(final):
                            raise ValueError(f"Track '{name}' already exists")
                for i, (stage_dir, final) in enumerate(zip(staging, finals, strict=True)):
                    publishing[i] = stage_dir.lstat()
                    if overwrite and os.path.lexists(final):
                        os.rename(final, asides[i])
                    try:
                        os.rename(stage_dir, final)
                    except OSError as exc:
                        if not overwrite and exc.errno in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR):
                            raise ValueError(f"Track '{names[i]}' already exists") from exc
                        raise
                    _fsync_dir(final.parent)
                    _shared._invalidate_dir_cache(final)
                with _at_gwd(gwd):
                    _pm_dbreload(root, tracks=names)
                    # Rank assembly still stages chromosome files, a writer can stage
                    # complete indexed tracks that need no conversion or second reload.
                    if _db_is_indexed(root) and not all((f / "track.idx").is_file() for f in finals):
                        for name in names:
                            _index_created_track(name, remove_old=True)
                        _pm_dbreload(root, tracks=names)
        except BaseException:
            if os.getpid() != pid:
                # a forked process that ends its copy of the block leaves the staging to the
                # process that created it
                raise
            # BaseException: an interrupt must not leave part of the tracks behind either
            swapped = []
            for i, staged_stat in publishing.items():
                final, aside = finals[i], asides[i]
                # Another writer can publish at the same path after this rename succeeds.
                owns_final = False
                removed = False
                with contextlib.suppress(FileNotFoundError):
                    owns_final = os.path.samestat(staged_stat, final.lstat())
                    if owns_final:
                        removed = _gdb_trash(final, async_unlink=True)
                restored = False
                if os.path.lexists(aside) and (removed or not owns_final):
                    if not os.path.lexists(final):
                        try:
                            os.rename(aside, final)
                            restored = True
                        except OSError as exc:
                            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR):
                                raise
                    if not restored:
                        _gdb_trash(aside, async_unlink=True)
                if removed or restored:
                    swapped.append(i)
                    _shared._invalidate_dir_cache(final)
            for stage_dir in staging:
                if stage_dir.exists():
                    _gdb_trash(stage_dir, async_unlink=True)
            if swapped and groot == _shared._GROOT:
                try:
                    with _at_gwd(gwd):
                        _pm_dbreload(root, tracks=[names[i] for i in swapped])
                except Exception:
                    _logger.warning("could not reload the database after a failed write of %s",
                                    names, exc_info=True)
            raise
        for aside in [a for a in asides if os.path.lexists(a)] + stale:
            if aside.is_symlink():   # a track that is a link is replaced as the link itself
                aside.unlink()
            else:
                _gdb_trash(aside, async_unlink=True)


def gtrack_modify(track: str, expr: str, intervals: Intervals | None = None) -> None:
    """
    Modify a Dense track's values in-place by evaluating an expression.

    Overwrites the values of an existing Dense track with the result of
    evaluating *expr*. The iterator policy is automatically set to the
    track's bin size. Only Dense (fixed-bin) tracks are supported.

    A call waits for another process that modifies the same track, and then
    works on the track as that one left it.

    Parameters
    ----------
    track : str
        Name of the dense track to modify.
    expr : str
        Track expression to evaluate (may reference the track itself).
    intervals : pandas.DataFrame or None, optional
        Genomic scope for modification. If None, the entire genome
        (ALLGENOME) is used.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track does not exist, is not a Dense track, or *expr* is
        None.

    See Also
    --------
    gtrack_create : Create a new track from a track expression.
    gtrack_smooth : Create a smoothed copy of a track.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_modify("dense_track", "dense_track * 2")  # doctest: +SKIP
    >>> pm.gtrack_modify("dense_track", "dense_track / 2")  # doctest: +SKIP
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _checkroot()
    if not isinstance(track, str) or not track:
        raise ValueError("track must be a non-empty string")
    if expr is None:
        raise ValueError("expr cannot be None")
    if not _pymisha.pm_track_info(track, False, True):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))

    # one call at a time: each changes a copy of the track's data files and puts it in their place
    with _track_data_lock(_pymisha.pm_track_path(track)):
        _modify_track(track, expr, intervals)


def _modify_track(track: str, expr: str, intervals: Intervals | None) -> None:
    """gtrack_modify, its arguments checked, under the lock of the track's data."""
    from .intervals import gintervals_all

    _shared._invalidate_dir_cache(_pymisha.pm_track_path(track))    # as the last holder of the lock left it
    info = _track_core_info(track, brief=True)
    if info.get("type") != "dense":
        raise ValueError(f"gtrack_modify only supports dense tracks, got '{info.get('type')}'")

    binsize = int(info["bin_size"])

    if intervals is None:
        intervals = gintervals_all()

    from .extract import _maybe_load_intervals_set
    intervals = _maybe_load_intervals_set(intervals)
    _check_intervals_strand(intervals)

    vtracks_dict = _resolve_vtracks_for_cpp_expr(expr, "gtrack_modify")

    # Staged, like every other writer: the C++ copies the data files the
    # modification touches into stage_dir, writes the new values there, and
    # renames them back over the originals only once the whole modification has
    # succeeded. Until then the track on disk is the old one, so an interrupt, a
    # bad expression or a full disk leaves it intact instead of durably
    # half-old/half-new under its real name. This was the only pymisha writer
    # that edited in place.
    track_dir = Path(_pymisha.pm_track_path(track))
    # in a subdirectory (gdir_cd), not an indexed track of no loaded database (reached through
    # a link or in a database kept below the working directory), whose chromosome order the
    # session may not know
    if _shared._gwd_is_subdir() and (track_dir / "track.idx").exists() and _shared._path_db(track_dir) is None:
        raise ValueError(f"Track {track} is in no loaded database; modify it in a session of the database it is in.")
    parent = track_dir.parent
    _gdb_trash_sweep_old(parent)
    stage_dir = parent / _gdb_staging_name(track_dir.name)
    with _shared._with_umask():
        stage_dir.mkdir(parents=True)
    try:
        _pymisha.pm_modify(
            track, str(expr), _df2pymisha(intervals), binsize, vtracks_dict, str(stage_dir)
        )
    finally:
        _gdb_trash(stage_dir, async_unlink=True)
        # The staged copy was opened through the track-index cache under its own
        # path; drop the entry so nothing later resolves that dead directory.
        _shared._invalidate_dir_cache(stage_dir, track_dir)

    # Update created.by attribute (bypass readonly check for internal update)
    modify_str = f'gtrack.modify({track}, {str(expr)}, intervs)'
    with _changed_track_attributes(track) as attrs:
        existing = attrs.get("created.by", "")
        attrs["created.by"] = f"{existing}\n{modify_str}" if existing else modify_str


def gtrack_smooth(
    track: str,
    description: str,
    expr: str,
    winsize: float,
    weight_thr: float = 0,
    smooth_nans: bool = False,
    alg: str = "LINEAR_RAMP",
    iterator: int | None = None,
) -> None:
    """
    Create a new Dense track with smoothed values from a track expression.

    Each output bin at coordinate C is computed by smoothing the non-NaN
    values of *expr* within a window of size *winsize* (in coordinate
    units) around C. The smoothing algorithm and handling of NaN /
    edge-of-chromosome gaps are controlled by the remaining parameters.

    The window is a whole number of iterator bins: the central bin and
    ``k`` bins on each side, ``2 * k + 1`` bins in all, where
    ``k = winsize / (2 * binsize)`` rounded to the nearest integer, a half
    rounded up (``binsize`` being the bin size of the iterator). The window
    can therefore be wider than *winsize*: ``winsize=100`` with a 20 bp
    iterator gives ``k = 3`` (2.5 rounded up), 7 bins or 140 bp;
    ``winsize=288`` with a 32 bp iterator gives ``k = 5`` (4.5 rounded up),
    11 bins or 352 bp, and ``winsize=256`` gives 9 bins. A *winsize* below
    the bin size (``k = 0``) is an error.

    Parameters
    ----------
    track : str
        Name of the new track to create.
    description : str
        Human-readable description stored as a track attribute.
    expr : str
        Track expression whose values are smoothed.
    winsize : float
        Smoothing window size in coordinate units. Defines the total
        region considered on both sides of the central point.
    weight_thr : float, default 0
        Weight sum threshold below which the smoothed value is NaN
        instead of a partial-window estimate.
    smooth_nans : bool, default False
        If False, output NaN whenever the central window value is NaN,
        regardless of *weight_thr*. If True, NaN center values are
        filled from surrounding non-NaN values.
    alg : str, default ``"LINEAR_RAMP"``
        Smoothing algorithm. ``"LINEAR_RAMP"`` uses a weighted average
        with linearly decreasing weights. ``"MEAN"`` uses a simple
        arithmetic average.
    iterator : int or None, optional
        Fixed-bin iterator bin size for the new track. If None, the bin
        size is inferred from the track expression.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, *expr* is None, *winsize* is not
        positive, or *alg* is not one of the supported algorithms.

    See Also
    --------
    gtrack_create : Create a track from a track expression.
    gtrack_modify : Modify an existing Dense track in-place.
    gtrack_create_sparse : Create a Sparse track.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_smooth("smoothed", "Test", "dense_track", 500)  # doctest: +SKIP
    >>> pm.gtrack_rm("smoothed", force=True)  # doctest: +SKIP
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    from .intervals import gintervals_all

    _checkroot()
    _check_flag(smooth_nans, "smooth_nans")
    if expr is None:
        raise ValueError("expr cannot be None")
    if winsize is None or winsize <= 0:
        raise ValueError("winsize must be a positive number")
    if alg not in ("LINEAR_RAMP", "MEAN"):
        raise ValueError(f"Invalid algorithm '{alg}'. Use 'LINEAR_RAMP' or 'MEAN'.")

    _validate_track_name(track)

    all_intervs = gintervals_all()

    # Determine iterator: if None, infer from the expression (use track name as iterator)
    # Handle DataFrame-as-iterator
    all_intervs, iter_val, _itr_id_map = _preprocess_intervals_iterator(all_intervs, iterator)
    if iter_val is None:
        # an expression of virtual tracks only takes the bin size of their Dense sources, as R's;
        # otherwise the C++ scanner infers the iterator from the expression
        from .expr import _parse_expr_vars
        from .extract import _check_dense_bin_sizes, _infer_iterator_from_vtracks

        _, trks, vts, _ = _parse_expr_vars(str(expr), _shared._track_names_set(), set(_shared._VTRACKS))
        if vts:
            _check_dense_bin_sizes([str(expr)], vts)
        if vts and not trks:
            inferred = _infer_iterator_from_vtracks(vts)
            iter_val = inferred if isinstance(inferred, int) else None
        if iter_val is None:
            iter_val = 0

    from . import _model_vt

    with _model_vt.prepared([str(expr)], all_intervs, iter_val) as iter_val:
        vtracks_dict = _resolve_vtracks_for_cpp_expr(expr, "gtrack_smooth")
        with _atomic_track_create(track):
            _pymisha.pm_smooth(
                track, str(expr), _df2pymisha(all_intervs),
                iter_val, float(winsize), float(weight_thr),
                int(bool(smooth_nans)), alg, vtracks_dict,
            )

    try:
        _pm_dbreload(_target_root(), tracks=[track])
        created_by = (
            f'gtrack.smooth({track}, description, {str(expr)}, {winsize}, '
            f'{weight_thr}, {smooth_nans}, {alg})'
        )
        _set_created_attrs(track, description, created_by)
        new_info = _track_core_info(track, brief=True)
        if new_info.get("type") == "dense":
            gtrack_attr_set(track, "type", "dense")
            if "bin_size" in new_info:
                gtrack_attr_set(track, "binsize", str(int(new_info["bin_size"])))
        if _db_is_indexed(_shared._GROOT):
            _index_created_track(track, remove_old=True)
        _pm_dbreload(_target_root(), tracks=[track])
    except Exception as exc:
        warnings.warn(
            f"post-create steps failed for track '{track}': {exc}; "
            "the track was created but may have incomplete attributes",
            stacklevel=2,
        )
        raise


def _gtrack_create_2d_from_expr(
    track: str,
    description: str,
    expr: str,
    iterator: Any = None,
    band: tuple[int, int] | None = None,
) -> None:
    """Create a RECTS track from a track expression over a 2D iterator.

    As R's ``gtrack.create`` with a 2D iterator: *expr* is evaluated over the
    whole 2D genome with *iterator* and *band* (the rectangles of the
    expression's 2D track when *iterator* is ``None``, or those of a 2D track,
    2D intervals or a rectangle size) and each iterator rectangle is written
    with its value, NaN included. An iterator that gives no rectangle is an
    error and creates no track, as in R.
    """
    from .extract import gextract
    from .intervals import _whole_genome_2d

    res = gextract(expr, _whole_genome_2d(), iterator=iterator, band=band, colnames=["value"])
    if res is None or len(res) == 0:
        raise ValueError(f"Track {track} was not created: the iterator gave no rectangles")

    coord_cols = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
    # gtrack_2d_create handles its own (atomic) track-dir creation, attribute
    # writing, dbreload and indexed-format conversion - it must NOT run inside
    # _atomic_track_create (which is for the C++ pm_track_create_* writers that
    # honour the dir override).
    gtrack_2d_create(track, description, res[coord_cols], res["value"].to_numpy())


def gtrack_create(
    track: str,
    description: str,
    expr: str,
    iterator: Any = None,
    band: tuple[int, int] | None = None,
    device: Any = None,
) -> None:
    """
    Create a track from a track expression.

    Creates a new track whose values are determined by evaluating *expr*
    over the entire genome. The type of the new track (Dense, Sparse, or
    Rectangles) is determined by the iterator policy. The description is
    stored as a track attribute.

    The values are those :func:`gextract` gives for the same iterator. When
    its bin size is not a multiple of a source track's bin size, a new bin
    gets the plain mean of all the source bins it touches, however small the
    overlap (as in R misha); for the mean over the bases, use a
    ``weighted.sum`` virtual track divided by the bin size (where the source
    has no NaN).

    Parameters
    ----------
    track : str
        Name for the new track. Must start with a letter and contain
        only alphanumeric characters, underscores, and dots.
    description : str
        Human-readable description stored as a track attribute.
    expr : str
        Numeric track expression to evaluate.
    iterator : int, str, DataFrame, tuple or None, optional
        Track expression iterator: a bin size, a track or intervals set
        name, intervals, or for a 2D track a ``(width, height)`` rectangle
        size. If None, the iterator is determined implicitly from the track
        expression. With a 2D iterator (a 2D track or 2D intervals) the new
        track is a Rectangles track holding each iterator rectangle and its
        value.
    band : tuple or None, optional
        Diagonal band ``(d1, d2)`` for 2D track creation.  When provided,
        only contacts where ``d1 <= (x - y) < d2`` are stored. With a 1D
        iterator it raises ``ValueError``; R misha ignores it.
    device : str or torch.device, optional
        Evaluate the expression with torch on this device (``"cuda"``, ``"cpu"``), as
        ``gextract(..., device=)`` does, and write the same track. A 2D iterator raises
        ``NotImplementedError`` and ``band`` raises ``ValueError``. The expression cannot
        use variables of the caller, which the CPU path reads (``UnsafeExpressionError``).
        Default None: the CPU path.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, *expr* is None, or the dimension of
        the iterator does not match the tracks of *expr*.

    See Also
    --------
    gtrack_create_sparse : Create a Sparse track from intervals/values.
    gtrack_create_dense : Create a Dense track from intervals/values.
    gtrack_2d_create : Create a 2D track.
    gtrack_smooth : Create a smoothed track.
    gtrack_modify : Modify an existing Dense track.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_create("mixed", "Test", "dense_track * 2", iterator=70)  # doctest: +SKIP
    >>> pm.gtrack_info("mixed")  # doctest: +SKIP
    >>> pm.gtrack_rm("mixed", force=True)  # doctest: +SKIP
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    from .intervals import gintervals_all

    _checkroot()
    if expr is None:
        raise ValueError("expr cannot be None")
    _shared._check_bin_size(iterator)
    _validate_track_name(track)
    created_by = (f'gtrack.create("{track}", description, {str(expr)!r}, '
                  f'iterator={_r_deparse_iterator(iterator)})')

    from .expr import _expr_is_2d, _parse_expr_vars
    _, _trks, _vts, _ = _parse_expr_vars(str(expr), _shared._track_names_set(), set(_shared._VTRACKS))
    if iterator is None and not _trks and not _vts:
        from .extract import _check_implicit_iterator

        _check_implicit_iterator([str(expr)])   # R's error for an expression with no track

    # A 2D iterator - given, or the rectangles of the expression's 2D track:
    # evaluate the expression over the 2D genome and write a RECTS track (R's
    # gtrack.create with a 2D iterator).
    if device is not None:
        if band is not None:
            raise ValueError("gtrack_create(device=...) does not support band")
        if _expr_is_2d(expr, iterator):
            raise NotImplementedError("gtrack_create(device=...) does not support a 2D iterator")
        from . import _gpu_funcs

        with _atomic_track_create(track) as tmp_dir:
            _gpu_funcs.track_create(tmp_dir, str(expr), iterator, device)
        _gtrack_create_finish(track, description, created_by)
        return

    if _expr_is_2d(expr, iterator):
        _gtrack_create_2d_from_expr(track, description, str(expr), iterator, band)
        with _changed_track_attributes(track) as attrs:
            attrs["created.by"] = created_by
        return

    if band is not None:
        raise ValueError("band parameter is only supported with 2D intervals")
    all_intervs = gintervals_all()

    # Handle DataFrame-as-iterator
    all_intervs, iterator, _itr_id_map = _preprocess_intervals_iterator(all_intervs, iterator)

    if iterator is None:
        # an expression of virtual tracks only iterates as R's does: a value
        # vtrack by its source track's bins; a sequence vtrack is an error
        from .expr import _find_vtracks_in_expr, _parse_expr_vars
        from .extract import _check_dense_bin_sizes, _check_df_vtrack_iterator, _default_vtrack_iterator

        vts = _find_vtracks_in_expr(str(expr))
        if vts:
            _, trks, _, _ = _parse_expr_vars(str(expr), _shared._track_names_set(), set(_shared._VTRACKS))
            _check_dense_bin_sizes([str(expr)], vts)
            if not trks:
                all_intervs, iterator = _default_vtrack_iterator(all_intervs, None, [str(expr)], vts)
                if iterator is None:
                    _check_df_vtrack_iterator([str(expr)], vts)

    from . import _model_vt

    parts = _model_vt.scope_pieces([str(expr)], all_intervs, iterator)
    binsize = None
    if parts is not None:
        _track_create_pieces(track, str(expr), *parts)
    else:
        with _model_vt.prepared([str(expr)], all_intervs, iterator) as iterator:
            vtracks_dict = _resolve_vtracks_for_cpp_expr(expr, "gtrack_create")
            with _atomic_track_create(track):
                binsize = _pymisha.pm_track_create_expr(
                    track, str(expr), _df2pymisha(all_intervs), iterator, _shared.CONFIG, vtracks_dict
                )
    _gtrack_create_finish(track, description, created_by, binsize)


def _track_create_pieces(track: str, expr: str, pieces: list[pd.DataFrame], iterator: Any) -> None:
    """gtrack_create's files over the scope in pieces (see _model_vt.scope_pieces): the C++
    writer makes the files of each piece in a directory of its own, and each file is appended to
    the track's file of its chromosome without its 4-byte header (the bin size of a Dense file,
    -1 for a Sparse one): the file one scan of the whole scope writes."""
    from . import _model_vt

    with _atomic_track_create(track) as tmp_dir, \
            _model_vt.run_pieces([expr], pieces, iterator, progress_desc="gtrack_create") as each:
        with _shared._with_umask():     # as the C++ writer makes it in a whole run
            tmp_dir.mkdir()
        for i, (piece, it) in enumerate(each):
            piece_dir = tmp_dir / f".piece{i}"
            vtracks_dict = _resolve_vtracks_for_cpp_expr(expr, "gtrack_create")
            _pymisha.pm_set_create_dir_override(str(piece_dir))
            _pymisha.pm_track_create_expr(track, expr, _df2pymisha(piece), it, _shared.CONFIG, vtracks_dict)
            for f in piece_dir.iterdir():
                if not (tmp_dir / f.name).exists():
                    os.rename(f, tmp_dir / f.name)
                    continue
                with open(f, "rb") as src, open(tmp_dir / f.name, "ab") as out:
                    src.seek(4)
                    shutil.copyfileobj(src, out)
            shutil.rmtree(piece_dir)
        _pymisha.pm_set_create_dir_override(str(tmp_dir))


def _gtrack_create_finish(track: str, description: str, created_by: str, binsize: int | None = None) -> None:
    """gtrack_create's steps after the track's files are written: attributes, and the index of
    an indexed database. binsize: the bin size of the track written, 0 for one that is not
    Dense, when the writer gave it; None: it is read from the track, which stats every file of
    a per-chromosome track."""
    try:
        _pm_dbreload(_target_root(), tracks=[track])
        if binsize is None:
            info = _track_core_info(track, brief=True)
            binsize = int(info["bin_size"]) if info.get("type") == "dense" and "bin_size" in info else 0
            dense = info.get("type") == "dense"
        else:
            dense = binsize > 0
        # (one write of the attributes file)
        attrs = {"type": "dense"} if dense else {}
        if binsize:
            attrs["binsize"] = str(int(binsize))
        _set_created_attrs(track, description, created_by, attrs)
        if _db_is_indexed(_shared._GROOT):
            _index_created_track(track, remove_old=True)
        _pm_dbreload(_target_root(), tracks=[track])
    except Exception as exc:
        warnings.warn(
            f"post-create steps failed for track '{track}': {exc}; "
            "the track was created but may have incomplete attributes",
            stacklevel=2,
        )
        raise


def _load_pssm_from_db(pssmset: str, pssmid: int) -> tuple[NumpyArray, bool]:
    """Load a PSSM matrix from the database's pssms/ directory.

    Reads ``GROOT/pssms/{pssmset}.key`` and ``GROOT/pssms/{pssmset}.data``.

    Parameters
    ----------
    pssmset : str
        Name of the PSSM set (file basename without extension).
    pssmid : int
        Numeric ID of the PSSM within the set.

    Returns
    -------
    tuple of (numpy.ndarray, bool)
        PSSM matrix of shape (L, 4) with columns A, C, G, T, and whether it is
        bidirectional (the key file's third column). Both files are
        whitespace-separated, as R's PssmSet::read reads them.
    """
    import numpy as np

    groot = _shared._GROOT
    if groot is None:
        raise ValueError("No genome database is initialized")

    pssm_dir = Path(groot) / "pssms"
    key_file = pssm_dir / f"{pssmset}.key"
    data_file = pssm_dir / f"{pssmset}.data"

    if not key_file.exists():
        raise FileNotFoundError(f"PSSM key file not found: {key_file}")
    if not data_file.exists():
        raise FileNotFoundError(f"PSSM data file not found: {data_file}")

    # Verify the pssmid exists in the key file
    pssmid = int(pssmid)
    found = False
    bidirect = True
    with open(key_file) as f:
        for line in f:
            parts = line.split()
            if parts and int(parts[0]) == pssmid:
                found = True
                if len(parts) >= 3:
                    bidirect = int(parts[2]) != 0
                break
    if not found:
        raise ValueError(f"PSSM id {pssmid} not found in {key_file}")

    # Read the data file and extract rows for our pssmid
    positions = {}
    with open(data_file) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 6:
                continue
            row_id = int(parts[0])
            if row_id != pssmid:
                continue
            pos = int(parts[1])
            a, c, g, t = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
            positions[pos] = (a, c, g, t)

    if not positions:
        raise ValueError(f"No data found for PSSM id {pssmid} in {data_file}")

    max_pos = max(positions.keys())
    pssm = np.full((max_pos + 1, 4), 0.25)
    for pos, (a, c, g, t) in positions.items():
        pssm[pos] = [a, c, g, t]

    return pssm, bidirect


def gtrack_create_pwm_energy(
    track: str,
    description: str,
    pssmset: str,
    pssmid: int,
    prior: float,
    iterator: int,
) -> None:
    """
    Create a track from a PSSM energy function.

    Creates a new Dense track with values of a PSSM energy function
    (log-sum-exp scoring). PSSM parameters are read from
    ``{pssmset}.key`` and ``{pssmset}.data`` files in ``GROOT/pssms/``.
    Internally creates a temporary PWM virtual track, extracts values at
    the given iterator resolution, and writes them to a new Dense track.

    Parameters
    ----------
    track : str
        Name for the new track.
    description : str
        Human-readable description stored as a track attribute.
    pssmset : str
        Name of PSSM set. Files ``{pssmset}.key`` and ``{pssmset}.data``
        must exist in ``GROOT/pssms/``.
    pssmid : int
        PSSM id within the set.
    prior : float
        Dirichlet prior for the PSSM. The rows of the PSSM file are turned
        into probabilities first and the prior added to those, as the ``pwm``
        virtual track does, so a file whose rows do not sum to 1 gives the
        same values through either.
    iterator : int
        Fixed-bin iterator bin size for the new track. Must be a
        positive integer.

    Raises
    ------
    ValueError
        If the track already exists, any required argument is None,
        *iterator* is not positive, or the PSSM set/id is not found.
    FileNotFoundError
        If the PSSM key or data file does not exist.

    Returns
    -------
    None

    See Also
    --------
    gtrack_create : Create a track from a general track expression.
    gtrack_create_dense : Create a Dense track from intervals/values.
    gtrack_smooth : Create a smoothed track.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_create_pwm_energy(  # doctest: +SKIP
    ...     "pwm_track", "Test", "pssm", 3, 0.01, iterator=100
    ... )
    >>> pm.gtrack_rm("pwm_track", force=True)  # doctest: +SKIP
    """
    from .intervals import gintervals_all

    _checkroot()
    _shared._check_writable()

    if track is None or description is None or pssmset is None or pssmid is None or prior is None or iterator is None:
        raise ValueError(
            "Usage: gtrack_create_pwm_energy(track, description, pssmset, pssmid, prior, iterator)"
        )

    _validate_track_name(track)
    _ensure_track_absent(track)

    _shared._check_bin_size(iterator)
    iterator = int(iterator)

    pssm, bidirect = _load_pssm_from_db(pssmset, int(pssmid))

    # Create a temporary PWM virtual track and extract values.
    # The vtrack path uses C++ pm_vtrack_compute for scoring (already fast)
    # and GAP-019's pre-computed vtrack optimization avoids per-chunk recomputation.
    from .extract import gextract
    from .vtracks import gvtrack_create, gvtrack_rm

    vtrack_name = f"_pm_pwm_tmp_{track}"
    created = False
    try:
        gvtrack_create(vtrack_name, None, func="pwm", pssm=pssm, prior=float(prior), bidirect=bidirect)
        all_intervs = gintervals_all()
        df = gextract(vtrack_name, intervals=all_intervs, iterator=iterator)
        if df is None or len(df) == 0:
            raise ValueError("No values extracted for PWM energy track")

        gtrack_create_dense(
            track, description, df[["chrom", "start", "end"]],
            df[vtrack_name].values, iterator, defval=np.nan,
        )
        created = True

        # Overwrite the created.by attribute to match R's format
        created_by = (
            f'gtrack.create_pwm_energy("{track}", description, '
            f'"{pssmset}", {int(pssmid)}, {float(prior):g}, iterator={_r_num(iterator)})'
        )
        # Bypass readonly check for internal overwrite
        with _changed_track_attributes(track) as attrs:
            attrs["created.by"] = created_by
    except Exception:
        # Remove the track this call created, and only it: until then the name may be that of a
        # loaded dataset's track. Stays broad: this runs while another exception is in flight
        # and must not replace it.
        if created:
            try:
                gtrack_rm(track, force=True)
            except Exception:
                _logger.warning("could not remove the partially created track %r", track, exc_info=True)
        raise
    finally:
        try:
            gvtrack_rm(vtrack_name)
        except Exception:
            _logger.warning("could not remove the temporary virtual track %r", vtrack_name,
                            exc_info=True)


def gtrack_import(
    track: str,
    description: str,
    file: str,
    binsize: int | None = None,
    defval: float = np.nan,
    attrs: dict[str, str] | None = None,
    func: str = "weighted.mean",
) -> None:
    """
    Create a track from a WIG, BigWig, BedGraph, BED, or tab-delimited file.

    Parses the input file and creates either a Sparse or Dense track
    depending on *binsize*. The format is found as R misha finds it, for a
    compressed file (``.gz``, or a ``.zip`` holding one file) from its
    unzipped content. A Parquet
    file is recognized by its first bytes, a BED file by its name (``.bed``,
    ``.bed.gz``, ``.bed.zip``), a bigWig by its first bytes or its name
    (``.bw``, ``.bigwig``). Any other file is read as WIG / bedGraph,
    whatever its name, and, if it is not one, as a tab-delimited file, which
    must have a header with columns ``chrom``, ``start``, ``end``, and
    exactly one value column; a file that is neither is an error giving
    both readers' reasons.
    A record whose value is NaN is an interval of a Sparse track, with the
    value NaN, and counts as no value in a Dense one. An empty value in a
    tab-delimited file is NaN; ``NA`` or other text for the value, a coordinate
    that is not a whole number, and a row with fewer fields than the header
    are errors that name the file and the line.
    A ``"`` in a BED or tab-delimited file is a character like any other, so a
    header or a chromosome name in quotes is not taken for the name in them.
    A WIG / bedGraph / tab-delimited file with no records at all makes an
    empty track; one whose records are all on chromosomes the database
    lacks is an error. Records on a chromosome the database lacks are
    skipped and reported: a log message for a scaffold or patch, a warning
    when the name looks like a primary chromosome.

    Empty BED records (zero length) are dropped; a BED file with no record
    left is an error.

    In every format, records that run past the end of their chromosome are
    clipped to it, and records that start at or past the end are dropped,
    with one warning giving the counts and the first such record in the
    file.

    BigWig files are read directly at full resolution and full float
    precision (zoom levels are not used). A truncated or corrupt bigWig is
    an error. A bigWig imports bin for bin like the WIG / bedGraph text it
    was made from, and both follow the same rules: the records of a
    chromosome must be together (a block that resumes after another
    chromosome, known to the database or not, is an error), sorted and
    must not overlap. An empty bedGraph
    record is an error in text and skipped in a bigWig. Two bigWig
    chromosomes that name the same database chromosome (``chr1`` and ``1``)
    are an error. A WIG file may mix fixedStep / variableStep sections and
    bedGraph lines; a bedGraph line ends the section before it.

    Dense bins are computed as R misha's gtrack.import computes them, which
    rounds a little differently from :func:`gtrack_create_dense` for the
    default ``func``.

    A Parquet file (recognized by its first bytes, whatever its name) is
    imported when it has exactly one value column besides ``chrom``,
    ``start`` and ``end``; it always makes a Dense track, so *binsize* must
    be > 0, and the column's field metadata becomes attributes of the track
    as in :func:`gtrack_import_parquet` (*attrs* wins over it). Use
    :func:`gtrack_import_parquet` for several columns.

    **Memory and temporary files.** The file is read, unzipped and written to
    the track a block at a time, and records on a chromosome the database
    lacks are skipped as they are read: the memory does not grow with the
    file. A WIG or bedGraph file takes a few MB, a bigWig its index (about
    130 MB for one with a value for every base of the human genome), and a
    BED or tab-delimited file, whose records may come in any order, up to
    about 300 MB. No copy of the file is made on disk, with two exceptions, which
    are written to the directory that Python's ``tempfile`` module uses (the
    environment variable ``TMPDIR``, or ``/tmp``) and removed when the call
    ends: a compressed bigWig is unzipped there, and a BED or tab-delimited
    file of more than 2 million records is sorted there, which takes 24 bytes
    per record.

    Parameters
    ----------
    track : str
        Name for the new track.
    description : str
        Human-readable description stored as a track attribute.
    file : str
        Path to the input file: WIG, bedGraph, BED, bigWig, Parquet or
        tab-delimited (see above). May include ``.gz`` or ``.zip`` suffix.
    binsize : int or None, optional
        Bin size for a Dense track. If None or 0, a Sparse track is
        created. If positive, a Dense track with the given bin size is
        created.
    defval : float, default numpy.nan
        Default value for Dense track bins not covered by any interval.
        Ignored when creating Sparse tracks.
    attrs : dict or None, optional
        Additional attributes to set on the track after import, as a
        dict mapping attribute names to string values.
    func : str, default "weighted.mean"
        Per-bin reduction applied when creating a Dense track (i.e. when
        *binsize* is positive). Forwarded to :func:`gtrack_create_dense`;
        one of ``"weighted.mean"``, ``"weighted.sum"``, ``"max"``,
        ``"min"``, ``"median"``, ``"count"``, ``"coverage"``. Passing
        ``func="coverage"`` with ``values`` of 1 yields a ChIP-style
        pileup track in one call. Must be left at the default when no
        *binsize* is given (the Sparse path has no per-bin reduction).

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, *file* is None, the file
        contains no valid intervals, or WIG / bedGraph records break
        the rules above.
    pymisha.error
        If a bigWig is truncated, corrupt or breaks the rules above.

    See Also
    --------
    gtrack_import_set : Batch-import multiple files into tracks.
    gtrack_import_parquet : Import the value columns of Parquet files.
    gtrack_create_sparse : Create a Sparse track programmatically.
    gtrack_create_dense : Create a Dense track programmatically.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_import("wig_track", "From WIG", "data.wig", binsize=10)
    """
    _checkroot()
    _validate_track_name(track)
    _ensure_track_absent(track)
    if file is None:
        raise ValueError("file cannot be None")
    file_path = str(file)
    if file_path.lower().endswith(".gz"):
        _shared._check_bgzf_end(file_path)
    if _is_parquet_file(file_path):
        _gtrack_import_parquet_file(track, description, file_path, binsize, defval, attrs, func)
        return

    binsize = int(binsize or 0)
    if binsize <= 0 and func != "weighted.mean":
        raise ValueError(
            f"func={func!r} requires a positive binsize; the sparse import path has no per-bin reduction"
        )
    defval = float(defval)
    cpp_func = _dense_func(func)

    def create(fmt: str, source: Any) -> Any:
        _apply_create_parallel_writers_from_config()
        return _pymisha.pm_import_track(track, fmt, source, _import_text(file_path), max(binsize, 0), defval, cpp_func,
                                        tempfile.gettempdir())

    # The records are read and written a block at a time. As in misha, those on chromosomes the
    # database does not have are dropped, and reported once the track is created.
    lower = file_path.lower()
    zipped = _is_zipped_import(file_path)
    if lower.endswith((".bed", ".bed.gz", ".bed.zip")):
        found = _import_frames(track, _bed_frames, file_path, create, bed=True)
        unknown, n_matched, warning = found.unknown, found.n_matched, found.warning
    elif zipped and _unzipped_is_bigwig(file_path):
        with tempfile.TemporaryDirectory() as tmpdir:   # a bigWig is not read from its start to its end
            unknown, n_matched, warning = _import_wig_or_bigwig(track, file_path, create,
                                                                bigwig=_unzip_import_file(file_path, tmpdir))
    elif not zipped and _pymisha.pm_is_bigwig(file_path):
        unknown, n_matched, warning = _import_wig_or_bigwig(track, file_path, create, bigwig=file_path)
    else:
        # read as R misha's gtrackimportwig reads it, whatever its name: as WIG / bedGraph, or, if
        # it is not one, as a tab-delimited file with a header
        try:
            unknown, n_matched, warning = _import_wig_or_bigwig(track, file_path, create)
        except _NotWig as wig_error:
            try:
                found = _import_frames(track, _tabular_frames, file_path, create)
            except _NotTabular as exc:
                raise ValueError(f"Unrecognized format of file {file_path}.\nWIG parser error: {wig_error}\n"
                                 f"CSV parser error: {exc}") from None
            unknown, n_matched, warning = found.unknown, found.n_matched, found.warning

    func_suffix = "" if func == "weighted.mean" else f', func="{func}"'
    created_by = (
        f'gtrack.import("{track}", description, "{file_path}", '
        f"{binsize}, {defval:g}, attrs{func_suffix})"
    )
    _publish_created_track(track, description, created_by,
                           {"type": "dense", "binsize": str(binsize)} if binsize > 0 else None)
    if warning is not None:
        warnings.warn(warning, stacklevel=user_stacklevel())
    _report_unknown_chroms(unknown, n_matched, file_path)
    _set_created_attrs(track, description, created_by, attrs=attrs)


def _download_ftp_matches(path_pattern: str, tmpdir: str) -> list[str]:
    parsed = urlparse(path_pattern)
    if parsed.scheme.lower() != "ftp":
        raise ValueError("Only ftp:// URLs are supported for remote import sets")
    host = parsed.hostname
    if not host:
        raise ValueError("Invalid FTP URL")
    allowed_hosts_env = os.environ.get("PYMISHA_ALLOWED_FTP_HOSTS", "").strip()
    if allowed_hosts_env:
        allowed_hosts = {h.strip() for h in allowed_hosts_env.split(",") if h.strip()}
        if host not in allowed_hosts:
            raise ValueError(
                f"FTP host '{host}' is not in PYMISHA_ALLOWED_FTP_HOSTS allow-list"
            )
    limit = os.environ.get("PYMISHA_MAX_FTP_FILE_BYTES", "").strip() or str(512 * 1024 * 1024)
    if not limit.isdecimal():
        raise ValueError(f"PYMISHA_MAX_FTP_FILE_BYTES must be a number of bytes, not {limit!r}")
    max_file_bytes = int(limit)
    remote_path = parsed.path or "/"
    if "/" not in remote_path.strip("/"):
        remote_dir = "/"
        pattern = remote_path.lstrip("/")
    else:
        remote_dir = remote_path.rsplit("/", 1)[0] or "/"
        pattern = remote_path.rsplit("/", 1)[1]

    ftp = ftplib.FTP()
    ftp.connect(host, parsed.port or 21, timeout=30)
    ftp.login(parsed.username or "anonymous", parsed.password or "")
    try:
        names = ftp.nlst(remote_dir)
        matched = []
        for n in names:
            bn = os.path.basename(n)
            if fnmatch.fnmatch(bn, pattern):
                matched.append(n)

        out = []
        for remote in matched:
            remote_size = ftp.size(remote)
            if remote_size is None:
                raise ValueError(f"Could not determine FTP file size for '{remote}'")
            if remote_size > max_file_bytes:
                raise ValueError(
                    f"FTP file '{remote}' is too large ({remote_size} bytes > {max_file_bytes}): set the "
                    "environment variable PYMISHA_MAX_FTP_FILE_BYTES to a higher limit to download it"
                )
            local = Path(tmpdir) / os.path.basename(remote)
            with open(local, "wb") as f:
                ftp.retrbinary(f"RETR {remote}", f.write)
            out.append(str(local))
        return out
    finally:
        try:
            ftp.quit()
        except (ftplib.Error, OSError, EOFError):
            # ftplib.all_errors: a server that drops the control connection
            # rather than answering QUIT is routine.
            _logger.debug("FTP QUIT failed; closing the connection", exc_info=True)
            ftp.close()


def _import_set_worker(args: tuple[list[tuple[str, str]], str, int, float]) -> list[tuple[str | None, list[Any]]]:
    """Imports the (file, track) pairs of a worker of gtrack_import_set. For each, the error (None
    if it was imported) and the warnings of its import, for the parent to report."""
    jobs, description, binsize, defval = args
    out: list[tuple[str | None, list[Any]]] = []
    for file, track_name in jobs:
        error = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                gtrack_import(track_name, description, file, binsize=binsize, defval=defval)
            except Exception as exc:
                error = str(exc)
        out.append((error, [(str(w.message), w.category) for w in caught]))
    return out


def _import_set_forked(jobs: list[tuple[str, str]], n_workers: int, description: str, binsize: int, defval: float,
                       imported: list[str], report_failure: Any) -> None:
    """gtrack_import_set's (file, track) *jobs* in *n_workers* forked processes. The database is
    reloaded here once, for all the tracks. The files of a worker that was killed or crashed
    fail, but those whose track it had finished; what it left half-written is removed. Only a
    track that was not on disk before the workers started, and that is in the directory they
    write to, can be theirs."""
    groups = [jobs[i::n_workers] for i in range(n_workers)]
    track_dirs: dict[str, Path] = {}
    for _, track_name in jobs:
        with contextlib.suppress(Exception):   # a track that cannot be created: its import says why
            track_dirs[track_name] = _track_dir_for_create(track_name)
    there = {track_name for track_name, track_dir in track_dirs.items() if os.path.lexists(track_dir)}
    try:
        results, _dead = _shared._run_forked(
            _import_set_worker, [(group, description, binsize, defval) for group in groups]
        )
    finally:  # also when interrupted: the tracks the workers finished are there
        _pm_dbreload(_target_root(), tracks=[track_name for _, track_name in jobs])
    for group, res in zip(groups, results, strict=True):
        if res is None:  # the worker ended without reporting
            for parent in {track_dirs[track_name].parent for _, track_name in group if track_name in track_dirs}:
                _gdb_trash_sweep_old(parent)
        for i, (file, track_name) in enumerate(group):
            if res is not None:
                error, caught = res[i]
                for message, category in caught:
                    warnings.warn(message, category, stacklevel=user_stacklevel())
            else:
                error = "the process importing it was killed or crashed"
                if track_name in there:
                    error = f"Track '{track_name}' already exists"
                elif track_name in track_dirs and os.path.lexists(track_dirs[track_name]):
                    created_by = _load_attributes_at(str(track_dirs[track_name])).get("created.by")
                    if created_by is None:   # killed before it wrote the attributes
                        if _shared._same_path(_pymisha.pm_track_path(track_name), track_dirs[track_name]):
                            gtrack_rm(track_name, force=True)
                    elif str(created_by).startswith("gtrack.import("):
                        error = None  # the worker had finished this one
            if error is None:
                imported.append(os.path.basename(file))
            else:
                _logger.warning("could not import %s as track %r: %s", file, track_name, error)
                report_failure(file, track_name, error)


def gtrack_import_set(
    description: str,
    path: str,
    binsize: int,
    track_prefix: str | None = None,
    defval: float = np.nan,
) -> dict[str, list[str]]:
    """
    Create one or more tracks from multiple WIG/BedGraph/BigWig/tab files.

    Similar to `gtrack_import` but operates on multiple files at once.
    Files can be specified by a local glob pattern or an FTP URL with
    wildcards. Each file produces one track named
    ``{track_prefix}{filestem}``. Existing tracks are skipped. The
    function continues importing even if individual files fail.

    With ``CONFIG['multitasking']`` on, the files are imported in up to
    ``CONFIG['max_processes']`` processes, one file at a time each, and give
    the tracks a one-process import gives. To import fewer files at a time,
    lower the number for the call:
    ``with pm.gwith_config(max_processes=4): ...``. The memory and the
    temporary files of each process are those of :func:`gtrack_import`.
    A file that fails is reported in a warning with its name and the reason,
    and leaves no track.

    Parameters
    ----------
    description : str
        Human-readable description stored as a track attribute on
        every imported track.
    path : str
        Local file glob pattern (e.g., ``"/data/*.wig"``) or FTP URL
        (e.g., ``"ftp://host/path/*.wig.gz"``). An FTP file of more than
        512 MiB is refused; the environment variable
        ``PYMISHA_MAX_FTP_FILE_BYTES`` sets another limit, in bytes.
    binsize : int
        Bin size for Dense tracks. If 0, Sparse tracks are created.
    track_prefix : str or None, optional
        Prefix prepended to each track name derived from the filename
        stem. If None, no prefix is used.
    defval : float, default numpy.nan
        Default value for Dense track bins not covered by any interval.

    Returns
    -------
    dict
        Dictionary with keys ``"files_imported"`` (list of successfully
        imported filenames) and/or ``"files_failed"`` (list of filenames
        that failed to import).

    Raises
    ------
    ValueError
        If *description*, *path*, or *binsize* is None, or no files
        match the pattern.

    See Also
    --------
    gtrack_import : Import a single file into a track.
    gwith_config : Set the number of processes for one call.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_import_set("Batch", "/data/*.wig", binsize=100, track_prefix="wigs.")
    >>> # with pm.gwith_config(max_processes=4):   # at most 4 files at a time
    >>> #     pm.gtrack_import_set("Batch", "/data/*.bw", binsize=100, track_prefix="bw.")
    """
    _checkroot()
    _shared._check_writable()
    if description is None:
        raise ValueError("description cannot be None")
    if path is None:
        raise ValueError("path cannot be None")
    if binsize is None:
        raise ValueError("binsize cannot be None")

    track_prefix = "" if track_prefix is None else str(track_prefix)
    binsize = int(binsize)

    tmpdir = None
    files = []
    path_str = str(path)
    if path_str.lower().startswith("ftp://"):
        assert _shared._GROOT is not None
        downloads_root = Path(_shared._GROOT) / "downloads"
        downloads_root.mkdir(parents=True, exist_ok=True)
        tmpdir = tempfile.mkdtemp(prefix="pymisha-import-set-", dir=str(downloads_root))
        files = _download_ftp_matches(path_str, tmpdir)
    else:
        files = glob.glob(path_str)

    files = [f for f in files if os.path.isfile(f)]
    if not files:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)
        raise ValueError("No files to import")

    def report_failure(file: str, track_name: str, reason: str) -> None:
        # R's gtrack.import_set reports each failed file's reason with
        # message(), which the user sees without configuring anything.
        # A per-file failure inside a bulk import is exactly the case a
        # silent log would hide, so warn to match.
        warnings.warn(
            f"could not import {file} as track {track_name!r}: {reason}",
            PymishaWarning,
            stacklevel=user_stacklevel(),
        )
        failed.append(os.path.basename(file))

    def import_here(jobs: list[tuple[str, str]]) -> None:
        for file, track_name in jobs:
            try:
                gtrack_import(track_name, description, file, binsize=binsize, defval=defval)
                imported.append(os.path.basename(file))
            except Exception as exc:
                _logger.warning("could not import %s as track %r", file, track_name, exc_info=True)
                report_failure(file, track_name, str(exc))

    imported: list[str] = []
    failed: list[str] = []
    jobs = [(file, track_prefix + os.path.basename(file).split(".", 1)[0]) for file in files]
    try:
        from .extract import _effective_max_procs

        # Each file is its own track, so the files are imported in several processes. A file
        # whose track name an earlier file has waits for them, and then fails or not as it
        # would in one process.
        first = {track_name: i for i, (_, track_name) in reversed(list(enumerate(jobs)))}
        forked = [job for i, job in enumerate(jobs) if first[job[1]] == i]
        n_workers = min(_effective_max_procs(_shared.CONFIG), len(forked))
        if _shared._config_multitasking() and n_workers > 1:
            _import_set_forked(forked, n_workers, description, binsize, defval, imported, report_failure)
            import_here([job for i, job in enumerate(jobs) if first[job[1]] != i])
        else:
            import_here(jobs)
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)

    result = {}
    if failed:
        result["files_failed"] = failed
    if imported:
        result["files_imported"] = imported
    return result


_PARQUET_COORDS = ("chrom", "start", "end")
_PARQUET_COMPRESSED = (".gz", ".bz2", ".xz", ".lzma", ".zip")


def _open_binary_auto(path: str) -> Any:
    """*path* as a binary stream, decompressed by its suffix."""
    lower = path.lower()
    if lower.endswith(".gz"):
        return gzip.open(path, "rb")
    if lower.endswith(".bz2"):
        return bz2.open(path, "rb")
    if lower.endswith((".xz", ".lzma")):
        return lzma.open(path, "rb")
    if lower.endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]
            if not names:
                raise ValueError(f"Zip file '{path}' does not contain a regular file")
            return zf.open(names[0], "r")  # keeps the archive's file open until it is closed
    return open(path, "rb")


def _is_parquet_file(path: str) -> bool:
    """Whether *path* (decompressed, if its name says so) starts with the Parquet magic "PAR1"."""
    try:
        with _open_binary_auto(path) as fh:
            return bool(fh.read(4) == b"PAR1")
    except (OSError, EOFError, ValueError, zipfile.BadZipFile, lzma.LZMAError):
        return False  # the parser of the file's format reports what is wrong with it


def _gtrack_import_parquet_file(
    track: str,
    description: str,
    file_path: str,
    binsize: int | None,
    defval: float,
    attrs: dict[str, str] | None,
    func: str,
) -> None:
    """gtrack_import of a Parquet file: its one value column as a Dense track."""
    if binsize is None or binsize == 0 or (isinstance(binsize, float) and math.isnan(binsize)):
        raise ValueError("Parquet import creates dense tracks; binsize must be > 0")
    if func != "weighted.mean":
        raise ValueError(f"func={func!r} is not supported for a Parquet file, which is binned by weighted.mean")

    with tempfile.TemporaryDirectory() as tmp:
        src = file_path
        if file_path.lower().endswith(_PARQUET_COMPRESSED):
            src = os.path.join(tmp, "unzipped.parquet")
            with _open_binary_auto(file_path) as fin, open(src, "wb") as fout:
                shutil.copyfileobj(fin, fout)

        columns = [n for n, _ in _pymisha.pm_parquet_columns(src, file_path) if n not in _PARQUET_COORDS]
        if len(columns) != 1:
            raise ValueError(
                f"gtrack_import needs a Parquet file with exactly one value column, but {file_path} has "
                f"{len(columns)} ({', '.join(columns)}); use gtrack_import_parquet to import several columns"
            )
        field_md = _parquet_field_metadata(src, file_path, columns)
        created_by = (
            f'gtrack.import("{track}", description, "{file_path}", '
            f"{int(binsize)}, {float(defval):g}, attrs)"
        )
        restored = [_parquet_restored_attrs(field_md.get(columns[0], []), description, attrs)]
        _import_parquet_tracks([track], columns, [src], [file_path], binsize, defval, description, [created_by], attrs,
                               restored)


def _parquet_field_metadata(file: str, name: str, columns: list[str]) -> dict[str, list[tuple[str, str]]]:
    """The Arrow field metadata of the columns of a Parquet file (as gextract writes the
    attributes of a track column, or pyarrow writes ``pa.field(name, type, metadata=...)``),
    by column, for the columns given. A column name, key or value that holds a NUL byte, which
    an attribute cannot, is left out with a warning. *name* is what messages call the file."""
    res: dict[str, list[tuple[str, str]]] = {}
    for col_bytes, kvs in _pymisha.pm_parquet_field_metadata(file, name, list(columns)):
        col = col_bytes.decode("utf-8", errors="replace")
        if b"\x00" in col_bytes:
            warnings.warn(
                f'The field metadata of column "{col.replace(chr(0), chr(92) + "0")}" of {name} was left out: '
                "the column name holds a NUL byte",
                stacklevel=user_stacklevel(),
            )
            continue
        kept = []
        for key, value in kvs:
            if b"\x00" in key or b"\x00" in value:
                shown = key.decode("utf-8", errors="replace").replace(chr(0), chr(92) + "0")
                warnings.warn(
                    f'Field metadata "{shown}" of column "{col}" of {name} was left out: it holds a NUL byte, '
                    "which an attribute cannot",
                    stacklevel=user_stacklevel(),
                )
                continue
            kept.append((key.decode("utf-8", errors="replace"), value.decode("utf-8", errors="replace")))
        res[col] = kept
    return res


# Attributes of a Parquet column that an import does not restore: those it sets itself, and those
# that describe how the source track was stored (gtrack_create_dense and gsynth set them)
_PARQUET_UNRESTORED_ATTRS = ("created.by", "created.date", "created.user", "type", "binsize")


def _parquet_restored_attrs(
    md: list[tuple[str, str]], description: str, attrs: dict[str, str] | None = None
) -> dict[str, str]:
    """The attributes a track created from a Parquet column takes from the column's field metadata
    *md* (R misha's .gtrack_restore_parquet_attrs): all but created.by, created.date,
    created.user, type and binsize, the description unless the *description* given is empty,
    and the names of *attrs* (the caller's, which win). Empty names and values are left out; the
    first of a repeated name is kept."""
    skip = set(_PARQUET_UNRESTORED_ATTRS)
    if str(description) != "":
        skip.add("description")
    if attrs:
        skip.update(attrs)
    res: dict[str, str] = {}
    for key, value in md:
        if key and value and key not in skip and key not in res:
            res[key] = value
    return res


def _import_parquet_tracks(
    tracks: list[str],
    columns: list[str],
    files: list[str],
    names: list[str],
    binsize: float,
    defval: float,
    description: str,
    created_by: list[str],
    attrs: dict[str, str] | None = None,
    restored: list[dict[str, str]] | None = None,
) -> None:
    """Import columns[i] of the files as Dense track tracks[i], all or nothing.

    Each track is written into a hidden staging directory and renamed into place only once
    all of them are complete; if anything fails, none of the tracks is left. names[i] is
    what messages call files[i]. restored[i] holds the attributes tracks[i] takes from the
    field metadata of its column (see _parquet_restored_attrs); *attrs* win over them.
    """
    root = _target_root()
    finals = [_track_dir_for_create(t) for t in tracks]
    staging = [f.parent / _gdb_staging_name(f.name) for f in finals]
    created: list[tuple[str, Path, os.stat_result]] = []
    try:
        for parent in dict.fromkeys(f.parent for f in finals):
            with _shared._with_umask():
                parent.mkdir(parents=True, exist_ok=True)
            _gdb_trash_sweep_old(parent)
        for stage_dir in staging:
            with _shared._with_umask():
                stage_dir.mkdir()

        chrom_names, unknown_files, clip_message = _pymisha.pm_parquet_import(
            [str(d) for d in staging], files, names, columns, float(binsize), float(defval)
        )
        _, unknown, n_matched = _resolve_import_chroms(chrom_names)
        _verify_chroms_matched(unknown, n_matched, unknown_files)

        if restored is None:
            restored = [{} for _ in tracks]
        for track, stage_dir, final, cb, md in zip(tracks, staging, finals, created_by, restored, strict=True):
            _fsync_tree(stage_dir)
            if final.exists():
                raise ValueError(f"Refusing to overwrite existing {final}")
            staged = stage_dir.lstat()
            os.rename(stage_dir, final)
            created.append((track, final, staged))
            _fsync_dir(final.parent)
            _shared._invalidate_dir_cache(final)
            _write_created_attrs_at_path(final, description, cb, {**md, **(attrs or {})})
        _pm_dbreload(root, tracks=tracks)
        if _db_is_indexed(root):
            for track in tracks:
                _index_created_track(track, remove_old=True)
    except BaseException:
        # BaseException: an interrupt must not leave half an import behind either
        for stage_dir in staging:
            if stage_dir.exists():
                _gdb_trash(stage_dir, async_unlink=True)
        for track, final, staged in created:
            if not _trash_own_track(final, staged):
                warnings.warn(
                    f"Track {track} post-create cleanup left residue at {final}; manual cleanup required",
                    PymishaWarning,
                    stacklevel=user_stacklevel(),
                )
        if created:
            try:
                _pm_dbreload(root, tracks=[track for track, *_ in created])
            except Exception:
                _logger.warning("could not reload the database after removing %s", tracks, exc_info=True)
        raise

    # Only now, when the import can no longer fail
    if clip_message:
        warnings.warn(clip_message, stacklevel=user_stacklevel())
    _report_unknown_chroms(unknown, n_matched, unknown_files)


def gtrack_import_parquet(
    description: str,
    path: str,
    binsize: int,
    track_prefix: str | None = None,
    columns: str | list[str] | None = None,
    defval: float = np.nan,
) -> list[str]:
    """
    Create Dense tracks from the columns of Parquet files.

    Creates one Dense track per value column of one or more Parquet files.

    The files must have the interval columns ``chrom`` (string), ``start``
    and ``end`` (0-based, end exclusive; integers, or floating point numbers
    that are whole) and one or more value columns (integer or floating
    point), such as the files :func:`gextract` writes with
    ``file="x.parquet"`` or pandas' ``to_parquet``. *path* may contain
    wildcards, so that per-chromosome files import in one call; all the
    files must have the same value columns. Columns are matched by name,
    not by position.

    The track of column ``col`` is named ``{track_prefix}col``. All the
    track names are checked before anything is written: a name must start
    with a letter and hold only letters, digits, ``_`` and ``.`` (columns
    are never renamed; leave such a column out with *columns*). Existing
    tracks are not overwritten and no directories are created.

    Values are binned as :func:`gtrack_import` bins the same rows read from
    a tab-delimited file: each bin holds the mean of the values that overlap
    it, weighted by the overlap. Bases no row covers, and rows whose value
    is null or NaN, count as *defval* (unless it is NaN). The rows of a
    chromosome may be spread over several files and row groups in any
    order, but may not overlap. Chromosome names are matched through the
    chromosome alias chain as in :func:`gtrack_import`, with the same
    reporting of names the database does not have.

    Rows that run past the end of their chromosome (such as a last 32 bp
    bin written with ``end = start + 32``) are clipped to it, and rows that
    start at or past the end are dropped, with one warning that gives the
    counts and the first such row. Messages number the rows of a file from
    0, as pyarrow and pandas do.

    The field metadata of a column in the first file (Arrow field metadata,
    as :func:`gextract` writes the attributes of a track column, or as
    pyarrow writes ``pa.field(name, type, metadata=...)``) becomes
    attributes of its track, except ``created.by``, ``created.date`` and
    ``created.user``, which the import sets, ``type`` and ``binsize``,
    which describe how the source track was stored, and ``description``
    unless the *description* argument is an empty string. A file without
    field metadata imports with only those attributes. See
    :func:`gtrack_attr_set` for the attributes of model predictions.

    The import is all or nothing: if it fails or is interrupted, none of
    the tracks is created.

    Supported: flat schemas; PLAIN, dictionary and BYTE_STREAM_SPLIT
    encodings; data pages v1 and v2; UNCOMPRESSED, SNAPPY and GZIP
    compression. Other compression codecs (e.g. ZSTD) and encodings (e.g.
    DELTA_BINARY_PACKED) are an error that names them. Unsigned integer
    columns are read as unsigned; decimal, date, time and timestamp columns
    are not numbers and are refused.

    Parameters
    ----------
    description : str
        Description stored as a track attribute of every created track.
    path : str
        Parquet file path (may contain wildcards).
    binsize : int
        Bin size of the new Dense tracks (> 0).
    track_prefix : str or None, optional
        Prefix of the track names.
    columns : str or list of str or None, optional
        Names of the value columns to import, in the order of the created
        tracks. With None every column other than ``chrom``, ``start`` and
        ``end`` is imported, and a column that is not numeric is an error.
    defval : float, default numpy.nan
        Default value of the bins no row covers.

    Returns
    -------
    list of str
        Names of the created tracks.

    Raises
    ------
    ValueError
        If an argument is invalid, no file matches *path*, the files do not
        have the columns, or a track name is invalid or exists.

    See Also
    --------
    gtrack_import : Import a single file into a track.
    gtrack_import_set : Batch-import multiple files into tracks.
    gextract : Write track expressions to a Parquet file.

    Examples
    --------
    >>> import os, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> f = os.path.join(tempfile.mkdtemp(), "x.parquet")
    >>> pm.gextract(["dense_track", "dense_track * 2"], pm.gintervals("1", 0, 10000),
    ...             iterator=50, file=f, progress=False)
    >>> pm.gtrack_import_parquet("from parquet", f, 50, track_prefix="pq_", columns="dense_track")  # doctest: +SKIP
    ['pq_dense_track']
    >>> pm.gtrack_rm("pq_dense_track", force=True)  # doctest: +SKIP
    """
    _checkroot()
    if description is None:
        raise ValueError("description cannot be None")
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError("path must be a single string (it may contain wildcards)")
    path = os.fspath(path)
    if (
        isinstance(binsize, bool)
        or not isinstance(binsize, numbers.Real)
        or not math.isfinite(binsize)
        or binsize < 0
        or binsize != int(binsize)
        or binsize >= 2**32
    ):
        raise ValueError("binsize must be a positive integer below 2^32")
    if binsize == 0:
        raise ValueError("Parquet import creates dense tracks; binsize must be > 0")
    if isinstance(defval, bool) or not isinstance(defval, numbers.Real):
        raise ValueError("defval must be a number")
    if track_prefix is None:
        track_prefix = ""
    if not isinstance(track_prefix, str):
        raise ValueError("track_prefix must be a string")

    files = sorted(f for f in glob.glob(path) if not os.path.isdir(f))
    if not files:
        if os.path.isdir(path):
            glob_path = os.path.join(path, "*.parquet")
            raise ValueError(f'{path} is a directory; to import the Parquet files in it use path = "{glob_path}"')
        raise ValueError(f"No files match {path}")

    if columns is None:
        info = [(n, t) for n, t in _pymisha.pm_parquet_columns(files[0], files[0]) if n not in _PARQUET_COORDS]
        bad = [n for n, t in info if t not in ("int32", "int64", "float", "double")]
        if bad:
            raise ValueError(
                f"Column(s) {', '.join(bad)} of {files[0]} are not numeric; choose the columns to import with 'columns'"
            )
        columns = [n for n, _ in info]
    elif isinstance(columns, str):
        columns = [columns]
    columns = list(columns)
    if not columns or not all(isinstance(c, str) for c in columns):
        raise ValueError("No value columns to import")
    if any(c in _PARQUET_COORDS for c in columns) or len(set(columns)) != len(columns):
        raise ValueError("columns must be distinct and cannot include chrom, start or end")

    # every file has the imported columns, and all have the same value columns (in any order)
    first_values = None
    for pq_file in files:
        file_cols = [n for n, _ in _pymisha.pm_parquet_columns(pq_file, pq_file)]
        absent = [c for c in (*_PARQUET_COORDS, *columns) if c not in file_cols]
        if absent:
            raise ValueError(f"File {pq_file} has no column(s) {', '.join(absent)}")
        file_values = sorted(set(file_cols) - set(_PARQUET_COORDS))
        if first_values is None:
            first_values = file_values
        elif file_values != first_values:
            raise ValueError(
                f"File {pq_file} has value columns {', '.join(file_values)}, but {files[0]} has "
                f"{', '.join(first_values)}: all files must have the same value columns"
            )

    # the attributes gextract(file="*.parquet") wrote for track columns: Arrow field metadata
    field_md = _parquet_field_metadata(files[0], files[0], columns)

    tracks = [track_prefix + c for c in columns]
    # the rule gintervals_save applies to interval set names; dots are directories
    bad = [c for c, t in zip(columns, tracks, strict=True) if not re.fullmatch(r"[A-Za-z][\w.]*", t, re.ASCII)]
    if bad:
        raise ValueError(
            f"Column(s) {', '.join(f'{chr(34)}{c}{chr(34)}' for c in bad)} do not make valid track names with "
            f'track_prefix "{track_prefix}" (a letter, then letters, digits, _ or .). '
            "Leave them out with 'columns =' or rename them in the file."
        )
    for track in tracks:
        _validate_track_name(track)
        _ensure_track_absent(track)
        if not _track_dir_for_create(track).parent.is_dir():
            raise ValueError(f"Directory {os.path.dirname(track.replace('.', '/'))} does not exist")

    created_by = [
        f'gtrack.import_parquet(description, "{path}", {int(binsize)}, "{track_prefix}", "{c}", {float(defval):g})'
        for c in columns
    ]
    restored = [_parquet_restored_attrs(field_md.get(c, []), description) for c in columns]
    _import_parquet_tracks(tracks, columns, files, files, binsize, defval, description, created_by,
                           restored=restored)
    return tracks


def _cleanup_empty_track_parents(track_dir: str | Path, db_root: str | None) -> None:
    """Remove the empty directories above a removed track up to its database's tracks/,
    and never the working directory or the tracks/ of another database kept below it (R's
    .cleanup_empty_dirs)."""
    tracks_root = Path(db_root) / "tracks" if db_root else None
    gwd = Path(_shared._GWD or "")
    cur = Path(track_dir).parent
    while (cur not in (tracks_root, gwd, cur.parent) and cur.exists()
           and not (cur.name == "tracks" and (cur.parent / "chrom_sizes.txt").exists())):
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


@_shared._with_umask()   # database writes carry misha's permissions
def gtrack_mv(src: str, dest: str) -> None:
    """
    Rename or move a track within the same database.

    Renames a track or moves it to a different namespace (directory)
    within its source database. The track cannot be moved across
    databases; use `gtrack_copy` followed by `gtrack_rm` for that.

    Parameters
    ----------
    src : str
        Current track name.
    dest : str
        New track name.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If source and destination are identical, the source track does
        not exist, or the destination track already exists.

    See Also
    --------
    gtrack_copy : Copy a track (possibly across databases).
    gtrack_rm : Delete a track.
    gtrack_exists : Test whether a track exists.
    gtrack_ls : List available tracks.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_mv("old_name", "new_name")
    """
    _checkroot()
    _validate_track_name(src)
    _validate_track_name(dest)
    if src == dest:
        raise ValueError("Source and destination track names are the same")
    if not _track_exists(src):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{src}' does not exist", src))
    if _track_exists(dest):
        raise ValueError(f"Track '{dest}' already exists")
    # (as track creation: a track and an interval set of one name make the database unloadable)
    if dest in _pymisha.pm_interv_names():
        raise ValueError(f"Interval {dest} already exists")

    src_dir = Path(_pymisha.pm_track_path(src))
    src_db = gtrack_dataset(src)
    # the destination is in the same database, by a name relative to where the source's is
    # (the working directory in a subdirectory)
    dest_dir = _track_dir(dest, None if _shared._gwd_is_subdir() else src_db)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    if dest_dir.exists():
        raise ValueError(f"Destination track directory already exists: {dest_dir}")

    try:
        src_dir.rename(dest_dir)
    except OSError as exc:
        if os.path.lexists(dest_dir):   # another session created it since
            raise ValueError(f"Destination track directory already exists: {dest_dir}") from exc
        if exc.errno != errno.EXDEV:
            raise
        # on another file system: copied under a hidden name and renamed once it is whole
        stage_dir = dest_dir.with_name(_gdb_staging_name(dest_dir.name))
        try:
            _copy_track_dir(src_dir, stage_dir)
            _fsync_tree(stage_dir)
            os.rename(stage_dir, dest_dir)
        except BaseException:
            _gdb_trash(stage_dir, async_unlink=True)
            raise
        _fsync_dir(dest_dir.parent)
        _gdb_trash(src_dir, async_unlink=True)

    # Both keys go stale: the source path no longer holds a track, and the
    # destination path now holds a different one than anything cached for it.
    _shared._invalidate_dir_cache(src_dir, dest_dir)

    _cleanup_empty_track_parents(src_dir, src_db)
    _pm_dbreload(src_db, tracks=[src, dest])


_TRACK_INTERNAL_FILES = frozenset(
    {"track.idx", "track.dat", ".attributes", "vars", ".meta", ".colnames"}
)


def _may_be_chrom_file(name: str) -> bool:
    """Whether a file of a track directory may be that of a chromosome (or of a pair): none of the
    track's own files, and no hidden one (.attributes.yaml), which R's list.files does not list."""
    return not name.startswith(".") and name not in _TRACK_INTERNAL_FILES


def _db_is_indexed_at(root: str | Path) -> bool:
    """R's .gdb.is_indexed_at: whether the database at root is in the indexed format. A
    loaded dataset with no sequence of its own (its seq/ link gone, or an empty folder)
    is in the loaded database's format."""
    real = os.path.realpath(str(root))
    groot = _shared._GROOT
    if groot is not None and real in {os.path.realpath(p) for p in [groot, *_shared._GDATASETS]}:
        first_chrom = str(_pymisha.pm_intervals_all()[1][0])
        if not _shared._has_own_sequence(real, first_chrom):
            root = groot
    return _db_is_indexed(str(root))


def _resolve_dest_db(db: str | None) -> Path:
    """Resolve a destination DB root for cross-database track copy.

    None means the database the working directory is in (UROOT for the working
    database's tracks/ when one is set). Otherwise the
    given path must either be one of the currently-loaded roots (GROOT
    or a loaded dataset) or look like a valid misha DB (chrom_sizes.txt
    and tracks/ both present).
    """
    if db is None:
        # in a subdirectory (gdir_cd), the database whose names the session lists
        if _shared._gwd_is_subdir() and _shared._gwd_db() is None:
            raise ValueError("The working directory is in no loaded database; give the destination with db.")
        root = _target_root()
        if not root:
            raise ValueError("Database not initialized. Call gdb_init() first.")
        return Path(root)
    resolved = Path(db).expanduser().resolve(strict=True)
    groot = _shared._GROOT
    gdatasets = list(_shared._GDATASETS or [])
    loaded = [str(Path(p).resolve()) for p in [groot] + gdatasets if p]
    if str(resolved) in loaded:
        return resolved
    if not (resolved / "chrom_sizes.txt").exists():
        raise ValueError(
            f"Destination db {resolved} does not contain a chrom_sizes.txt file."
        )
    if not (resolved / "tracks").is_dir():
        raise ValueError(
            f"Destination db {resolved} does not contain a tracks/ directory."
        )
    return resolved


def _dest_db_loaded(dest_db: Path) -> bool:
    groot = _shared._GROOT
    gdatasets = list(_shared._GDATASETS or [])
    loaded = [str(Path(p).resolve()) for p in [groot] + gdatasets if p]
    return str(dest_db.resolve()) in loaded


def _copy_track_dir(src_dir: Path, dest_dir: Path) -> None:
    """Copy the full source track directory into dest_dir (which may exist, empty).

    A copy can come out short without an error (one the close of a full disk does not
    report), so every file of it is checked to have the size of its source; a short copy is
    removed and is an error.

    The files of the directory are copied and checked several at a time (_each_file): on a
    file server a copy waits mostly for the server, once per step of each file.
    """
    with _shared._with_umask():
        dest_dir.mkdir(exist_ok=True)
    files: list[tuple[str, str]] = []
    with os.scandir(src_dir) as entries:
        for entry in entries:
            if _is_writer_file(entry.name):
                continue
            target = dest_dir / entry.name
            if entry.is_dir():
                shutil.copytree(entry.path, target, copy_function=shutil.copy2,
                                ignore=lambda _, names: list(filter(_is_writer_file, names)))
            else:
                files.append((entry.path, str(target)))
    _each_file(lambda pair: shutil.copy2(pair[0], pair[1]), files)

    copied: list[tuple[str, str]] = []
    for root, _, names in os.walk(src_dir):
        for name in names:
            if not _is_writer_file(name):
                copied.append((os.path.join(root, name), os.path.relpath(os.path.join(root, name), src_dir)))

    def complete(file: tuple[str, str]) -> bool:
        dest = dest_dir / file[1]
        return dest.exists() and dest.stat().st_size == os.path.getsize(file[0])

    for (_, rel), ok in zip(copied, _each_file(complete, copied), strict=True):
        if not ok:
            shutil.rmtree(dest_dir, ignore_errors=True)
            _shared._invalidate_dir_cache(dest_dir)
            raise ValueError(f"Failed to copy {src_dir} into {dest_dir}: the copy of {rel} is incomplete")
    # the layout just copied in, not one cached for an earlier track at this path
    _shared._invalidate_dir_cache(dest_dir)


def _match_chrom_alias(filename: str, dest_chroms: list[str]) -> str | None:
    """Return dest's canonical name for a per-chrom file, tolerating chr prefix variation."""
    if filename in dest_chroms:
        return filename
    if filename.startswith("chr"):
        stripped = filename[3:]
        if stripped in dest_chroms:
            return stripped
    else:
        prefixed = "chr" + filename
        if prefixed in dest_chroms:
            return prefixed
    return None


def _canonicalize_copied_chrom_files(
    src_dir: Path, dest_dir: Path, dest_chroms: list[str], destname: str
) -> None:
    """In a copy of a per-chromosome 1D track, the files the source is read from
    (GenomeTrack::ChromFiles) take their chromosomes' canonical names, and the files
    they hid go (R's .gtrack.copy.pipeline). A file whose own name the destination has,
    and its chromosome's name not (as "M" for chrMT into a database with chrM), keeps
    its name; of the files of a chromosome with the same bytes, one whose own name the
    destination has is taken where neither the used one's name nor its chromosome's is
    there."""
    files = _pymisha.pm_chrom_files(str(src_dir), False)
    rows = [list(r) for r in zip(files["chrom"], files["file"], files["used"], strict=True)]
    dest_set = set(dest_chroms)

    def in_dest(name: str) -> bool:
        return name in dest_set or (name[3:] if name.startswith("chr") else f"chr{name}") in dest_set

    others = [j for j, (_, f, used) in enumerate(rows) if not used and in_dest(f)]
    for i, (chrom, f, used) in enumerate(rows):
        if not (used and not in_dest(chrom) and not in_dest(f)):
            continue
        for j in others:
            if rows[j][0] == chrom and _same_bytes(src_dir / f, src_dir / rows[j][1]):
                rows[i][2], rows[j][2] = False, True
                break
    for _, f, used in rows:
        if not used:
            (dest_dir / f).unlink(missing_ok=True)
    for chrom, f, used in rows:
        if used and f != chrom and (in_dest(chrom) or not in_dest(f)):
            try:
                (dest_dir / f).rename(dest_dir / chrom)
            except OSError as exc:
                raise ValueError(
                    f"Failed to rename the chromosome files of {destname} in {dest_dir}"
                ) from exc


def _same_bytes(path1: Path, path2: Path) -> bool:
    return path1.stat().st_size == path2.stat().st_size and path1.read_bytes() == path2.read_bytes()


def _gtrack_copy_pipeline(
    src_dir: Path,
    dest_dir: Path,
    src_chroms: list[str],
    dest_chroms: list[str],
    src_indexed: bool,
    dest_indexed: bool,
    track_type: str,
    destname: str,
    dest_db: Path,
) -> None:
    """Pipeline: copy dir -> [decode if src indexed] -> [drop unmapped] -> [encode if dest indexed]."""
    same_order = src_chroms == dest_chroms

    if same_order and src_indexed == dest_indexed:
        _copy_track_dir(src_dir, dest_dir)
        return

    if track_type in ("rectangles", "points"):
        # _gtrack_copy_one already stopped for differing chrom orders and for the format
        # changes not supported (indexed into per-chromosome, or into a database that is
        # not the active one); it converts one to indexed by its name, once in place
        _copy_track_dir(src_dir, dest_dir)
        return

    # 1D pipeline.
    _copy_track_dir(src_dir, dest_dir)

    if src_indexed:
        _pymisha.pm_track_split_indexed_to_per_chrom(
            str(dest_dir), list(src_chroms), True
        )
    else:
        _canonicalize_copied_chrom_files(src_dir, dest_dir, dest_chroms, destname)

    files_in_dir = [p.name for p in dest_dir.iterdir()]
    dest_with_variants = set(dest_chroms)
    for c in dest_chroms:
        if c.startswith("chr"):
            dest_with_variants.add(c[3:])
        else:
            dest_with_variants.add("chr" + c)
    candidates_for_drop = [f for f in files_in_dir if _may_be_chrom_file(f)]
    dropped = [f for f in candidates_for_drop if f not in dest_with_variants]
    if dropped:
        warnings.warn(
            f"gtrack_copy({destname!r}): dropped chromosomes not present in destination: "
            + ", ".join(dropped),
            stacklevel=3,
        )
        for f in dropped:
            (dest_dir / f).unlink()

    remaining = [p.name for p in dest_dir.iterdir() if _may_be_chrom_file(p.name)]
    if candidates_for_drop and not remaining:
        _gdb_trash(dest_dir, async_unlink=True)
        raise ValueError(
            f"gtrack_copy({destname!r}): no chromosomes from source database are present in destination; "
            "refusing to create empty track."
        )

    # Canonicalize remaining per-chrom filenames to dest's preferred form.
    for f in list(remaining):
        canonical = _match_chrom_alias(f, dest_chroms)
        if canonical is not None and canonical != f:
            (dest_dir / f).rename(dest_dir / canonical)

    if dest_indexed:
        if track_type not in ("dense", "sparse", "array"):
            raise NotImplementedError(
                f"Cross-db copy of {track_type} track {destname!r} with format "
                "conversion to a non-active dataset is not yet supported."
            )
        _pymisha.pm_track_pack_per_chrom_to_indexed(
            str(dest_dir), list(dest_chroms), track_type
        )


def _gtrack_copy_one(
    srcname: str, destname: str, dest_info: dict[str, Any], overwrite: bool
) -> str:
    from .intervals import _intervals_dir

    dest_db: Path = dest_info["db"]
    if not _track_exists(srcname):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{srcname}' does not exist", srcname))

    src_db_raw = gtrack_dataset(srcname)
    src_db = Path(src_db_raw) if src_db_raw else Path(_shared._GROOT or "")

    src_dir = Path(_pymisha.pm_track_path(srcname))
    dest_dir = _track_dir(destname, str(dest_db))

    # the same name in the same database, or the same directory by two names (a linked
    # directory, another path to the database)
    if ((srcname == destname and src_db.resolve() == dest_db.resolve())
            or os.path.realpath(src_dir) == os.path.realpath(dest_dir)):
        raise ValueError(
            f"Source and destination are the same track: {srcname}"
        )

    # a track and an interval set of one name make the database unloadable (as gtrack_mv)
    if ((_dest_db_loaded(dest_db) and destname in _pymisha.pm_interv_names())
            or _intervals_dir(destname, str(dest_db)).exists()):
        raise ValueError(f"Interval {destname} already exists")

    if dest_dir.exists() and not overwrite:
        raise ValueError(
            f"Track {destname!r} already exists in {dest_db}; use overwrite=True to replace."
        )

    src_indexed = (src_dir / "track.idx").exists()
    dest_indexed = dest_info["indexed"] if src_indexed else dest_info["seq_indexed"]
    info = gtrack_info(srcname)
    track_type = info.get("type", "")
    is_2d = track_type in ("rectangles", "points")

    # An indexed track (track.idx) is keyed by chrom ids: reading one takes the source's
    # order, writing one the destination's, and a 2D track is copied in its own format,
    # so an indexed one needs both. Per-chromosome files are copied by name, by the
    # chrom_sizes.txt names, and need no order. Per-pair files are named by the names
    # gdb_init gives, which the two databases have to share, in any order; a destination
    # that cannot show them (no sequence) is compared by its chrom_sizes.txt names.
    # The destination's names are read once, when a track first needs them.
    if (is_2d or dest_indexed) and "chroms" not in dest_info:
        try:
            dest_info["chroms"] = _shared._gdb_chrom_names_at(str(dest_db))
        except Exception as exc:
            dest_info["chroms"] = exc
    order_known = (is_2d or dest_indexed) and not isinstance(dest_info.get("chroms"), Exception)
    if (src_indexed if is_2d else dest_indexed) and not order_known:
        raise dest_info["chroms"]
    if src_indexed or (is_2d and order_known):
        src_chroms = _shared._gdb_chrom_names_at(str(src_db))
    else:
        src_chroms = _shared._chrom_sizes_names_at(src_db)
    dest_chroms = dest_info["chroms"] if order_known else _shared._chrom_sizes_names_at(dest_db)

    # Every check that can stop the copy comes before the destination is touched
    # (overwrite=True sets the track there aside, and puts it back if the copy fails)
    def strip(names: list[str]) -> set[str]:
        return {n[3:] if n.startswith("chr") else n for n in names}

    if is_2d and src_indexed and src_chroms != dest_chroms:
        raise ValueError(
            f"Cross-db copy of 2D track {srcname!r} requires identical chromosome order in source and destination."
        )
    # (a loaded dataset's recorded order has its chrom_sizes.txt names, which may lack "chr")
    if is_2d and not src_indexed and strip(src_chroms) != strip(dest_chroms):
        raise ValueError(
            f"Cross-db copy of 2D track {srcname!r} requires the same chromosome names in source and destination."
        )
    if is_2d and src_indexed and not dest_indexed:
        raise NotImplementedError(
            f"Cross-db copy of indexed 2D track {destname!r} into a per-chromosome database is not yet supported."
        )
    if is_2d and dest_indexed and not src_indexed and dest_db.resolve() != Path(_shared._GROOT or "").resolve():
        raise NotImplementedError(
            f"Cross-db copy of 2D track {destname!r} with format conversion "
            "to a non-active dataset is not yet supported."
        )
    if _shared._gwd_is_subdir():
        gwd_db = _shared._gwd_db()
        if _shared._same_path(gwd_db, dest_db) and not _shared._same_path(_shared._path_db(dest_dir), dest_db):
            # a name that leads into another database kept below the working directory
            raise ValueError(f"Track {destname} would be written inside another database under {_shared._GWD}.")
        if is_2d and dest_indexed and not src_indexed and not _shared._same_path(gwd_db, dest_db):
            # converted by its name, which the session lists only under the working directory
            raise NotImplementedError(
                f"Copy of 2D track {destname} with format conversion into {dest_db} is not supported "
                f"from a directory of another database; gdir_cd() into {dest_db / 'tracks'} first."
            )
    if not is_2d:
        # the per-chromosome files the copy would have (an indexed track splits into one
        # per contig), by their chromosomes' names or their own
        if src_indexed:
            src_files = list(src_chroms)
        else:
            listed = _pymisha.pm_chrom_files(str(src_dir), False)
            src_files = list(listed["chrom"]) + list(listed["file"])
            # a computed track's pair files, or none named by a chromosome: its files
            if track_type == "computed" or not src_files:
                src_files = [f for f in os.listdir(src_dir) if _may_be_chrom_file(f) and not _is_writer_file(f)]
        dest_set = set(dest_chroms)
        if src_files and not any(
            f in dest_set or (f[3:] if f.startswith("chr") else f"chr{f}") in dest_set for f in src_files
        ):
            raise ValueError(
                f"gtrack_copy({destname!r}): no chromosomes from source database are present in destination; "
                "refusing to create empty track."
            )

    dest_db_loaded = _dest_db_loaded(dest_db)
    parent = dest_dir.parent
    with _shared._with_umask():
        parent.mkdir(parents=True, exist_ok=True)
    # leftovers of writers that died before they could clean up, as the creators do
    _gdb_trash_sweep_old(parent)

    # The copy is made in a hidden staging directory and moved under the real name only once
    # it is complete, so that a copy killed at any point (SIGKILL, OOM: no handler runs)
    # leaves at the real name either the track that was there or the complete copy. A
    # staging directory left by a killed copy is removed by the next sweep of the directory.
    stage_dir = parent / _gdb_staging_name(dest_dir.name)
    # a 2D track converted to indexed is converted by its name, so once in place
    convert_2d = is_2d and dest_indexed and not src_indexed
    aside: Path | None = None
    # the lstat of this call's copy once it is at the real name: only while it is there is
    # what is there this call's to move away
    placed: os.stat_result | None = None

    def own_copy() -> bool:
        return placed is not None and dest_dir.exists() and os.path.samestat(placed, dest_dir.lstat())

    success = False
    try:
        _gtrack_copy_pipeline(
            src_dir,
            stage_dir,
            src_chroms,
            dest_chroms,
            src_indexed,
            dest_indexed,
            track_type,
            destname,
            dest_db,
        )
        _fsync_tree(stage_dir)

        if dest_dir.exists():
            if not overwrite:   # another session created it while this one copied
                raise ValueError(f"Track {destname!r} already exists in {dest_db}; use overwrite=True to replace.")
            # The existing track is set aside until the copy is in place and has succeeded,
            # and comes back if any step fails. Its name is a hidden one no sweep removes (not
            # a staging or trash name): if the copy is killed between the two renames, it is
            # the only copy of the track, kept there.
            aside_path = parent / f".{secrets.token_hex(6)}"
            # (as R: R sessions' .db.cache is marked stale before the old track is moved, so
            # that a copy killed right after the move leaves them to rescan)
            _shared._touch_db_cache_dirty(str(dest_db))
            try:
                if aside_path.exists():
                    raise FileExistsError(aside_path)
                os.rename(dest_dir, aside_path)
            except OSError as exc:
                raise RuntimeError(
                    f"Failed to set the existing destination {dest_dir} aside; copy aborted."
                ) from exc
            aside = aside_path
            _shared._invalidate_dir_cache(dest_dir)

        # (a name taken meanwhile by another writer is not replaced: a directory with files
        # in it cannot be renamed over)
        staged = stage_dir.lstat()
        try:
            os.rename(stage_dir, dest_dir)
        except OSError as exc:
            raise RuntimeError(f"Failed to rename {stage_dir} -> {dest_dir}") from exc
        placed = staged
        _fsync_dir(parent)
        _shared._invalidate_dir_cache(dest_dir)
        try:
            if dest_db_loaded:
                # dest_db can be the primary GROOT or a loaded secondary dataset
                _pm_dbreload(str(dest_db), tracks=[destname])
            if convert_2d:
                gtrack_2d_convert_to_indexed(destname, remove_old=True)
        except BaseException:
            # a copy that was not there before goes (a track set aside comes back below)
            if aside is None:
                _trash_own_track(dest_dir, staged)
            raise
        success = True
    finally:
        if stage_dir.exists():
            _gdb_trash(stage_dir, async_unlink=True)
        if not success and aside is not None and aside.exists():
            # the failed copy is moved away first, then the existing track comes back. Only
            # this call's copy: what another session put at the name meanwhile stays, and
            # replaced the track set aside, which goes to the trash.
            failed: Path | None = None
            if own_copy():
                failed = parent / _gdb_staging_name(dest_dir.name)
                try:
                    os.rename(dest_dir, failed)
                except OSError:
                    failed = None
            # this call's copy, placed, still holds the name: it could not be moved away
            own_copy_there = failed is None and own_copy()
            restored = False
            if not dest_dir.exists():
                try:
                    os.rename(aside, dest_dir)
                    restored = True
                except OSError:
                    restored = False
            _shared._invalidate_dir_cache(dest_dir)
            if not restored and dest_dir.exists() and not own_copy_there:
                # given a staging name first, so that the sweep of staging directories removes
                # it if the trash fails
                replaced = parent / _gdb_staging_name(dest_dir.name)
                try:
                    os.rename(aside, replaced)
                except OSError:
                    replaced = aside
                _gdb_trash(replaced, async_unlink=True)
                warnings.warn(
                    f"The copy over {dest_dir} failed, and another session's track holds the name now; "
                    "the track that was there was moved to the trash",
                    stacklevel=user_stacklevel(),
                )
            elif not restored:
                # (the name holds nothing, or this call's failed copy: the track set aside is
                # the only copy of it)
                warnings.warn(
                    f"The copy over {dest_dir} failed; the track that was there is kept at {aside}",
                    stacklevel=user_stacklevel(),
                )
            if failed is not None and failed.exists():
                _gdb_trash(failed, async_unlink=True)
        if not success:
            if dest_db_loaded:
                _pm_dbreload(str(dest_db), tracks=[destname])
            else:
                _shared._touch_db_cache_dirty(str(dest_db))

    if aside is not None:
        # no longer needed: given a staging name first, so that a sweep removes it if the
        # trash fails
        old = parent / _gdb_staging_name(dest_dir.name)
        try:
            os.rename(aside, old)
        except OSError:
            old = aside
        _gdb_trash(old, async_unlink=True)

    if not dest_db_loaded:
        # dest_db isn't loaded at all in this session, so _pm_dbreload()
        # (which rescans/clears caches for the *current* session) would be
        # both pointless and wrong here - just mark the sentinel directly.
        _shared._touch_db_cache_dirty(str(dest_db))

    return destname


@_shared._with_umask()   # database writes carry misha's permissions
def gtrack_copy(
    src: str | Iterable[str],
    dest: str | None = None,
    db: str | None = None,
    overwrite: bool = False,
) -> list[str]:
    """
    Copy one or more tracks, optionally to a different database.

    Transparently handles format mismatches (per-chromosome vs indexed)
    and chromosome-order differences between source and destination
    databases. Chromosomes that exist in the source database but not in
    the destination are dropped with a warning.

    For 2D tracks (rectangles, points), cross-database copy requires
    identical chromosome order in source and destination.

    Parameters
    ----------
    src : str or iterable of str
        Source track name(s). Either a single name or an iterable of names.
    dest : str, optional
        Destination name. For a single source, this is the destination
        track name (defaults to *src*). For a sequence of sources, this
        is interpreted as a namespace prefix (e.g. ``"ns"`` produces
        ``"ns.track1"``, ``"ns.track2"``, ...). ``None`` keeps each
        track's original name.
    db : str, optional
        Destination database root. Must be the active GROOT, a member of
        the loaded datasets, or a path that looks like a valid misha
        database (contains ``chrom_sizes.txt`` and ``tracks/``). ``None``
        means the current writable database.
    overwrite : bool, default False
        If True, replace an existing destination track. Every check runs
        first, and the existing track is kept until the copy has succeeded.

    Returns
    -------
    list[str]
        The created destination track names.

    Raises
    ------
    ValueError
        Source track does not exist; destination already exists with
        ``overwrite=False``; 2D track copy with mismatched chromosome
        order; or destination database invalid.

    See Also
    --------
    gtrack_mv : Rename / move a track within the same database.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_copy("dense_track", "dense_track_copy")  # doctest: +SKIP
    >>> pm.gtrack_exists("dense_track_copy")  # doctest: +SKIP
    True
    >>> pm.gtrack_rm("dense_track_copy", force=True)  # doctest: +SKIP
    """
    _checkroot()

    if isinstance(src, str):
        srcnames = [src]
        single = True
    else:
        srcnames = list(src)
        single = False

    if not srcnames:
        return []

    for s in srcnames:
        _validate_track_name(s)

    if dest is None:
        destnames = list(srcnames)
    elif single:
        if not isinstance(dest, str):
            raise ValueError(
                "When copying a single track, 'dest' must be a single name or None."
            )
        destnames = [dest]
    else:
        if not isinstance(dest, str):
            raise ValueError(
                "When copying multiple tracks, 'dest' must be a single namespace prefix or None."
            )
        prefix = dest.rstrip(".")
        destnames = [f"{prefix}.{s}" for s in srcnames]

    for d in destnames:
        _validate_track_name(d)

    dest_db = _resolve_dest_db(db)
    tracks_dir = dest_db / "tracks"
    if not tracks_dir.exists():
        tracks_dir.mkdir(parents=True, exist_ok=True)
    if not os.access(str(tracks_dir), os.W_OK):
        raise PermissionError(f"No write permission to copy track to {tracks_dir}")

    # The destination, once for all tracks: its format (an indexed track is copied in it,
    # any other track by its own seq/), and its chrom order, read when a track first needs
    # it. A loaded dataset that numbers the chromosomes differently from the working
    # database is read with the session's chrom ids but its own as a working database:
    # it gets files named by chromosome, which read right in both.
    dest_info: dict[str, Any] = {
        "db": dest_db,
        "indexed": _db_is_indexed_at(dest_db),
        "seq_indexed": _db_is_indexed(str(dest_db)),
    }
    if os.path.realpath(dest_db) in _shared._GDATASET_CHROMS:
        dest_info["indexed"] = dest_info["seq_indexed"] = False

    created: list[str] = []
    for s, d in zip(srcnames, destnames, strict=True):
        created.append(_gtrack_copy_one(s, d, dest_info, overwrite))
    return created


def gtrack_rm(track: str, force: bool = False, db: str | None = None) -> None:
    """
    Remove a track from disk.

    Permanently deletes the track directory and all associated files
    (per-chromosome data, attributes, variables). The directories of its
    namespace are left in place, also when it was the last track in them;
    remove one with :func:`gdir_rm`.

    Parameters
    ----------
    track : str
        Name of the track to remove.
    force : bool, default False
        If True, suppress errors when the track does not exist and
        allow deletion without confirmation. If False, raises
        ``ValueError`` when the track is missing.
    db : str or None, optional
        Explicit database root path. If None, the track is located in
        the currently initialized databases.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track does not exist (when *force* is False) or if
        *force* is False (safety guard).

    See Also
    --------
    gtrack_ls : List available tracks.
    gtrack_exists : Test whether a track exists.
    gtrack_mv : Rename or move a track.
    gtrack_copy : Copy a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_rm("my_track", force=True)
    """
    _checkroot()
    _validate_track_name(track)

    db_root: str | None
    if db is None:
        path = _pymisha.pm_track_path(track)
        if not path:
            if force:
                return
            raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))
        db_root = gtrack_dataset(track)
        track_dir = Path(path)
    else:
        db_root = str(Path(db))
        # after gdir_cd, db = the database the working directory is in means the names there
        track_dir = _track_dir(track, db_root)
        if not track_dir.exists():
            if force:
                return
            raise ValueError(f"Track '{track}' does not exist in database '{db_root}'")

    if not force:
        raise ValueError("Set force=True to delete a track")

    if not _gdb_trash(track_dir, async_unlink=True):
        raise RuntimeError(
            f"failed to remove track directory: {track_dir}"
        )
    _cleanup_empty_track_parents(track_dir, db_root)
    _pm_dbreload(db_root, tracks=[track])


_DEFAULT_MAPPEDSEQ_COLS = (9, 11, 13, 14)


def _r_num(x: float) -> str:
    """A number as R's as.character() writes it: fixed or scientific, whichever is shorter."""
    x = float(x)
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    fixed = f"{x:.15g}"
    if "e" in fixed:
        return fixed
    mant, exp = f"{x:.14e}".split("e")
    if "." in mant:
        mant = mant.rstrip("0").rstrip(".")
    sci = f"{mant}e{int(exp):+03d}"
    return sci if len(sci) < len(fixed) else fixed


def _r_deparse_iterator(iterator: Any) -> str:
    """The iterator argument as R's deparse() writes it in a created.by: a name quoted, a
    number as R prints it, a rectangle size as c(width, height), None as NULL. For anything
    else R writes the caller's expression, which is not known here: "intervals", as
    created.by names an intervals argument."""
    if iterator is None:
        return "NULL"
    if isinstance(iterator, str):
        return '"' + iterator.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(iterator, numbers.Real) and not isinstance(iterator, bool):
        return _r_num(float(iterator))
    if (isinstance(iterator, (tuple, list)) and len(iterator) == 2
            and all(isinstance(x, numbers.Real) and not isinstance(x, bool) for x in iterator)):
        return f"c({_r_num(float(iterator[0]))}, {_r_num(float(iterator[1]))})"
    return "intervals"


def gtrack_import_mappedseq(
    track: str,
    description: str,
    file: str,
    pileup: int = 0,
    binsize: int = -1,
    cols_order: tuple[int, int, int, int] | None = _DEFAULT_MAPPEDSEQ_COLS,
    remove_dups: bool = True,
    paired: bool = False,
    min_mapq: int = 0,
    max_fraglen: float = 2000,
    one_based: bool = False,
) -> dict[str, Any]:
    """
    Import mapped sequences from SAM, BAM or tab-delimited text into a track.

    Reads aligned sequence data and creates either a Sparse (per-read) or a
    Dense (pileup or paired-end fragment coverage) track. The file can be in
    SAM format, in a tab-delimited format where each line describes a single
    read, in gzipped variants of either (``.sam.gz``, ``.tsv.gz``), or in BAM
    format (detected from its content and read by pymisha itself; ``samtools``
    is not needed). A BAM import gives the track that importing the output of
    ``samtools view`` gives; a truncated or corrupt BAM, including one that
    does not end with the BGZF end-of-file block, is an error.
    Without *paired*, any bgzipped file is read as SAM. *file* may also be a
    named pipe (FIFO) carrying SAM or text, plain or gzipped, but not BAM. A
    pipe is not inspected, so the BAM and bgzip rules above do not apply to
    it: pass ``cols_order=None`` for SAM. An import that brings in no read at
    all gives a warning.

    Parameters
    ----------
    track : str
        Name for the new track.
    description : str
        Human-readable description stored as a track attribute.
    file : str
        Path to a SAM, BAM, tab-delimited or fragment file, or a named pipe.
    pileup : int, default 0
        If 0, create a Sparse track with one interval per mapped read.
        If positive, create a Dense pileup track where each bin stores
        the mean number of reads covering its bases. Each read is extended
        to this length from its 5' end, downstream.
    binsize : int, default -1
        Bin size for Dense tracks. Required when *pileup* > 0 or *paired*.
        Must be -1 when *pileup* is 0 and *paired* is False.
    cols_order : tuple of int or None, default (9, 11, 13, 14)
        Column indices (1-based) for sequence, chromosome, coordinate,
        and strand in a tab-delimited file. Set to None for SAM. For BAM
        input the default is treated as SAM; any other value is an error.
    remove_dups : bool, default True
        If True, duplicated coordinates (fragments with the same start and
        end, with *paired*) are counted once.
    paired : bool, default False
        Import paired-end fragments (see Notes).
    min_mapq : int, default 0
        Minimal MAPQ of an imported SAM / BAM record.
    max_fraglen : int or float, default 2000
        Maximal fragment length when *paired* is True (``math.inf`` for no
        limit).
    one_based : bool, default False
        If True the coordinates of a tab-delimited file are 1-based (see
        Notes). Not used for SAM / BAM, which are always 1-based.

    Returns
    -------
    dict
        Dictionary with keys ``"total"`` (dict with ``"total"``,
        ``"total.mapped"``, ``"total.unmapped"``, ``"total.dups"``,
        ``"total.filtered"``) and ``"chrom"`` (pandas.DataFrame with
        per-chromosome mapping stats).

    Raises
    ------
    ValueError
        If the track already exists, *file* is None, column indices are
        invalid, or the arguments do not fit together.

    See Also
    --------
    gtrack_import : Import from WIG/BedGraph/BED/BigWig files.
    gtrack_create_sparse : Create a Sparse track from intervals.
    gtrack_create_dense : Create a Dense track from intervals.
    gtrack_rm : Delete a track.

    Notes
    -----
    Coordinates. SAM / BAM ``POS`` is 1-based and is converted to the 0-based
    leftmost aligned base. The 5' end of a reverse-strand read is its
    rightmost aligned base, from the CIGAR. A mapped SAM record without a
    CIGAR (``*``), or with a malformed one, is counted as unmapped, as htslib
    does. In a tab-delimited file the coordinate is the leftmost base of the
    read, and the 5' end of a reverse read is found from the length of the
    sequence. With ``one_based=True`` the coordinate is read as 1-based and
    reads are placed as for SAM; Illumina export files (the default
    *cols_order* layout) are 1-based. With the default ``one_based=False`` a
    tab-delimited file keeps the placement of earlier versions: the
    coordinate is used as is, which places dense coverage correctly for a
    0-based file, but in a sparse track a reverse read is recorded one base
    past its 5' end. Valid strand values are ``+`` or ``F`` for the forward
    strand and ``-`` or ``R`` for the reverse strand.

    For SAM and BAM input, unmapped, secondary, QC-failed and supplementary
    records (FLAG 0x4, 0x100, 0x200, 0x800) are never imported, and
    *min_mapq* drops records with a lower MAPQ.

    If *paired* is True each fragment covers its own span instead of being
    expanded by *pileup* (which must be 0), and the track is dense with bins
    of *binsize*. Each bin holds the mean number of fragments covering its
    bases (the last, partial bin of a chromosome is also divided by
    *binsize*). For SAM / BAM input (``cols_order=None``, or any BAM) the
    fragment is read from each proper pair (FLAG 0x1 and 0x2 set, 0x8 unset)
    by its first mate, as [min(POS, PNEXT), min(POS, PNEXT) + abs(TLEN)), the
    way MACS3 does with ``-f BAMPE``: records of second mates (FLAG 0x80) are
    skipped. The input may be sorted in any order. *min_mapq* is tested on
    the first mate only. With *remove_dups* fragments with the same start and
    end are counted once. Any other input (not a BAM, and *cols_order* not
    None) is read as a fragment file: tab-delimited, 0-based half-open
    chromosome, start and end in columns 1-3 (BED, or a 10x
    ``fragments.tsv.gz``), lines starting with ``#`` skipped. Fragment files
    are taken as already deduplicated, so *remove_dups* does not apply to
    them, and *cols_order* must not be set. Fragments longer than
    *max_fraglen* are skipped in both cases. With *paired* the records of
    second mates are not counted in the returned statistics.

    The statistics report ``total`` records, ``total.mapped`` (imported,
    duplicates included), ``total.unmapped`` (unmapped, unparsable, with an
    unusable CIGAR, or with its 5' end outside the chromosomes of the
    database), ``total.dups`` and ``total.filtered`` (left out by the flag,
    MAPQ, proper-pair or fragment length filters).

    R's ``missing(cols.order)`` is read here as *cols_order* equal to its
    default: passing ``(9, 11, 13, 14)`` explicitly counts as not passing it.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_import_mappedseq("reads", "Test", "reads.sam", cols_order=None)
    >>> # pm.gtrack_import_mappedseq("frags", "ATAC", "fragments.tsv.gz", binsize=20, paired=True)
    """
    _checkroot()
    _validate_track_name(track)
    _ensure_track_absent(track)
    if file is None:
        raise ValueError("file cannot be None")

    pileup_i = int(pileup)
    binsize_i = int(binsize)
    # an NA flag is an error, as in R (it was read as True)
    _check_flag(remove_dups, "remove_dups", "remove_dups argument must be True or False")
    _check_flag(paired, "paired", "paired argument must be True or False")
    paired = bool(paired)
    if pileup_i < 0:
        raise ValueError("pileup cannot be negative")
    if not paired:
        if pileup_i == 0 and binsize_i >= 0:
            raise ValueError("For pileup=0 (sparse), binsize must be -1")
        if pileup_i > 0 and binsize_i <= 0:
            raise ValueError("For pileup>0 (dense), binsize must be > 0")

    cols_given = cols_order is not None and tuple(cols_order) != _DEFAULT_MAPPEDSEQ_COLS
    if cols_order is None:
        cols_arg: Any = None
    else:
        if len(cols_order) != 4:
            raise ValueError("cols_order must have 4 entries: sequence, chromosome, coordinate, strand")
        cols_tuple = tuple(int(x) for x in cols_order)
        if min(cols_tuple) <= 0:
            raise ValueError("cols_order indices are 1-based and must be positive")
        if len(set(cols_tuple)) != 4:
            raise ValueError("cols_order entries must be unique")
        cols_arg = cols_tuple

    path = str(file)
    if not os.path.exists(path):
        raise ValueError(f"File not found: {path}")
    if not _is_bam_file(path, payload=True):   # (the reader of a BAM file checks it)
        _shared._check_bgzf_end(path)

    # Any bgzip file is read as SAM (BAM, or a bgzipped SAM) - except with paired, where a
    # bgzipped text file is a fragment file (e.g. 10x fragments.tsv.gz).
    sam_input = _is_bam_file(path, payload=paired)

    # paired fragment files have a fixed layout (chrom, start, end in columns 1-3)
    if paired and cols_given and not sam_input:
        raise ValueError(
            "cols_order is not used for fragment files: columns 1-3 must be chrom, start and end. "
            "Pass cols_order=None for a SAM file."
        )

    # BAM: its records are read as SAM records, so the default cols_order is switched to None
    # and any other one is an error.
    if sam_input:
        if cols_given:
            raise ValueError(
                "BAM input forces SAM column layout (without paired, any bgzipped file is read as SAM). "
                "Pass cols_order=None or omit the argument; for a bgzipped fragment file pass paired=True."
            )
        cols_arg = None

    max_fraglen_f = float(max_fraglen)
    if math.isnan(max_fraglen_f) or (not math.isinf(max_fraglen_f) and max_fraglen_f != int(max_fraglen_f)):
        raise ValueError("max_fraglen argument is not an integer")
    max_fraglen_i = 2**62 if max_fraglen_f == math.inf else int(max_fraglen_f)
    if int(min_mapq) != min_mapq:
        raise ValueError("min_mapq argument is not an integer")

    created_by = (
        f'gtrack.import_mappedseq("{track}", description, "{path}", '
        f"pileup={pileup_i}, binsize={binsize_i}, remove.dups={bool(remove_dups)}"
    )
    if paired or min_mapq > 0:
        created_by += (
            f", paired={'TRUE' if paired else 'FALSE'}, min.mapq={_r_num(min_mapq)}, "
            f"max.fraglen={_r_num(max_fraglen_f)}"
        )
    if one_based:
        created_by += ", one.based=TRUE"
    created_by += ")"

    dense = pileup_i > 0 or paired
    with _atomic_track_create(track) as tmp_dir:
        res = _pymisha.pm_import_mappedseq(
            str(tmp_dir), path,
            pileup_i, binsize_i, cols_arg, bool(remove_dups),
            paired, int(min_mapq), max_fraglen_i, bool(one_based),
        )
        if dense:
            _write_created_attrs_at_path(
                tmp_dir, description, created_by,
                {"type": "dense", "binsize": str(binsize_i)},
            )
        else:
            _write_created_attrs_at_path(tmp_dir, description, created_by)

    _pm_dbreload(_target_root(), tracks=[track])

    if res["total"]["total.mapped"] == 0:
        if not paired:
            msg = ("No read was imported. A SAM file needs cols_order=None, a fragment file paired=True, "
                   "and a tab-delimited file a matching cols_order.")
        elif cols_arg is None:
            msg = "No fragment was imported: no record was the first mate of a proper pair that passed the filters."
        else:
            msg = ("No fragment was imported. A SAM file needs cols_order=None; other files are read as "
                   "fragments (chrom, start, end).")
        warnings.warn(msg, stacklevel=2)

    cs = res["chrom_stats"]
    chrom_stat = pd.DataFrame({
        "chrom": list(cs["chrom"]),
        "mapped": np.asarray(cs["mapped"], dtype=float),
        "dups": np.asarray(cs["dups"], dtype=float),
    })
    return {"total": dict(res["total"]), "chrom": chrom_stat}


def gtrack_exists(track: str) -> bool:
    """
    Test for track existence in the Genomic Database.

    Parameters
    ----------
    track : str
        Track name to check.

    Returns
    -------
    bool
        True if the track exists, False otherwise.

    Raises
    ------
    ValueError
        If track is None.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_exists("dense_track")
    True
    >>> pm.gtrack_exists("nonexistent_track")
    False

    See Also
    --------
    gtrack_ls : List available tracks.
    gtrack_info : Get metadata for a track.
    gtrack_rm : Delete a track.
    """
    if track is None:
        raise ValueError("track cannot be None")

    _checkroot()

    if track == "":
        return False

    return _track_exists(track)


def gtrack_path(track: str) -> str:
    """
    Return the filesystem path of a track's directory.

    Parameters
    ----------
    track : str
        Track name (e.g. ``"dense_track"`` or ``"subdir.my_track"``).

    Returns
    -------
    str
        Absolute path to the track directory on disk.

    Raises
    ------
    ValueError
        If *track* is ``None`` or the track does not exist.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_path("dense_track")  # doctest: +ELLIPSIS
    '...dense_track.track'

    See Also
    --------
    gtrack_exists : Check whether a track exists.
    gtrack_info : Get track metadata.
    gtrack_dataset : Get dataset root for a track.
    """
    if track is None:
        raise ValueError("track cannot be None")
    _checkroot()
    path: str | None = _pymisha.pm_track_path(track)
    if path is None:
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))
    return path


# gtrack_prefetch: the bytes one read task covers (the parts of a Dense track read for intervals are
# rounded out to multiples of it), and the bytes of one read call, the only memory a reading thread holds
_PREFETCH_CHUNK = 4 << 20
_PREFETCH_BUF = 256 << 10


def _prefetch_scope(intervals: Any) -> tuple[dict[str, tuple[NumpyArray, NumpyArray]], set[tuple[str, str]] | None]:
    """The parts of the genome gtrack_prefetch reads for *intervals*: the starts and ends on each
    chromosome (both sides of 2D intervals), and the chromosome pairs of 2D intervals (None for 1D
    intervals: every pair of their chromosomes)."""
    from .intervals import gintervals_load

    if isinstance(intervals, str):
        intervals = gintervals_load(intervals)
    if not isinstance(intervals, pd.DataFrame):
        intervals = pd.DataFrame(intervals)
    if {"chrom1", "start1", "end1", "chrom2", "start2", "end2"}.issubset(intervals.columns):
        sides = [intervals[[f"chrom{k}", f"start{k}", f"end{k}"]].set_axis(["chrom", "start", "end"], axis=1)
                 for k in (1, 2)]
    else:
        sides = [intervals]
    sides = [_normalize_intervals_df(side, strict=False) for side in sides]
    names = pd.unique(np.concatenate([side["chrom"].to_numpy(dtype=object) for side in sides]))
    canonical = dict(zip(names, _pymisha.pm_normalize_chroms(list(names)), strict=True))
    for side in sides:
        side["chrom"] = side["chrom"].map(canonical)
    rows = pd.concat(sides, ignore_index=True)
    by_chrom = {str(c): (g["start"].to_numpy(dtype=np.int64), g["end"].to_numpy(dtype=np.int64))
                for c, g in rows.groupby("chrom", sort=False)}
    pairs = set(zip(sides[0]["chrom"], sides[1]["chrom"], strict=True)) if len(sides) == 2 else None
    return by_chrom, pairs


def _prefetch_ranges(track: str, scope: Any, chrom_names: list[str]) -> list[tuple[str, int, int]]:
    """The (file, offset, length) ranges gtrack_prefetch reads of *track*: its data files (all
    of them, or with *scope* the chromosomes and pairs it holds), and for a Dense track with
    *scope* only the bins of its intervals, rounded out to _PREFETCH_CHUNK. chrom_names: the
    session's chromosomes by id, by which an indexed track is keyed."""
    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track {track} does not exist", track))
    info = _track_core_info(track, brief=True)
    track_dir = _pymisha.pm_track_path(track)
    is_2d = int(info.get("dimensions") or 1) == 2
    bin_size = int(info.get("bin_size") or 0) if info.get("type") == "dense" else 0
    by_chrom: dict[str, tuple[np.ndarray, np.ndarray]] = scope[0] if scope is not None else {}
    pairs = scope[1] if scope is not None else None

    def wanted(chroms: tuple[str, ...]) -> bool:
        if scope is None:
            return True
        if pairs is not None and len(chroms) == 2:
            return chroms in pairs
        return all(c in by_chrom for c in chroms)

    # (file, offset, length, chromosome or pair) of each chromosome's data
    parts: list[tuple[str, int, int, tuple[str, ...]]] = []
    ranges: list[tuple[str, int, int]] = []
    if info.get("format") == "indexed":
        idx_path = os.path.join(track_dir, "track.idx")
        dat_path = os.path.join(track_dir, "track.dat")
        ranges.append((idx_path, 0, os.path.getsize(idx_path)))
        entries: list[tuple[tuple[int, ...], int, int]]
        if is_2d:
            entries = [((int(p["chrom1_id"]), int(p["chrom2_id"])), int(p["offset"]), int(p["length"]))
                       for p in _pymisha.pm_track2d_index_info(track_dir)["pairs"]]
        else:
            from ._array_track import _read_track_index

            entries = [((cid,), off, ln) for cid, (off, ln) in (_read_track_index(Path(track_dir)) or {}).items()]
        for ids, off, ln in entries:
            if ln > 0 and all(0 <= i < len(chrom_names) for i in ids):
                parts.append((dat_path, off, ln, tuple(chrom_names[i] for i in ids)))
    else:
        files = _pymisha.pm_chrom_files(track_dir, is_2d)
        keys = list(zip(files["chrom1"], files["chrom2"], strict=True)) if is_2d else [(c,) for c in files["chrom"]]
        for key, name, used in zip(keys, files["file"], files["used"], strict=True):
            if used:
                path = os.path.join(track_dir, name)
                parts.append((path, 0, os.path.getsize(path), tuple(key)))

    for path, off, ln, chroms in parts:
        if not wanted(chroms):
            continue
        if scope is None or not bin_size or is_2d:
            ranges.append((path, off, ln))
            continue
        # A Dense track: a 4-byte header (the bin size), then a float per bin
        starts, ends = by_chrom[chroms[0]]
        n_bins = max(ln - 4, 0) // 4
        lo = off + 4 + 4 * np.minimum(starts // bin_size, n_bins)
        hi = off + 4 + 4 * np.minimum(-(-ends // bin_size), n_bins)
        lo = np.maximum(lo // _PREFETCH_CHUNK * _PREFETCH_CHUNK, off)
        hi = np.minimum(-(-hi // _PREFETCH_CHUNK) * _PREFETCH_CHUNK, off + ln)
        ranges += [(path, int(a), int(b - a)) for a, b in zip(lo, hi, strict=True) if b > a]
    return ranges


def _prefetch_tasks(ranges: list[tuple[str, int, int]]) -> list[tuple[str, int, int]]:
    """*ranges* merged where they overlap or touch, and cut into reads of at most
    _PREFETCH_CHUNK bytes."""
    by_file: dict[str, list[tuple[int, int]]] = {}
    for path, off, ln in ranges:
        by_file.setdefault(path, []).append((off, off + ln))
    tasks: list[tuple[str, int, int]] = []
    for path, spans in by_file.items():
        spans.sort()
        merged = [list(spans[0])]
        for a, b in spans[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            tasks += [(path, o, min(_PREFETCH_CHUNK, b - o)) for o in range(a, b, _PREFETCH_CHUNK)]
    return tasks


def gtrack_prefetch(tracks: str | list[str], intervals: Intervals | str | None = None,
                    threads: int = 32, progress: Any = None) -> int:
    """
    Read the files of tracks into the operating system's page cache.

    A track file that is not in the page cache is read from the disk or the file server when a
    function first needs it, a few pages at a time. On a network file system this costs
    milliseconds per access: a whole-genome scan by one process, or windows read at random
    positions (``ml.WindowDataset``), then wait on the file server for most of their time. This
    function reads the files ahead, in large sequential reads by several threads at once, so
    that later reads are served from memory. The page cache is the machine's: what is read here
    serves every process on this machine (forked workers, other sessions) until the system needs
    the memory for something else, and nothing on other machines.

    The function holds no data: each thread reads into a buffer of 256 KB. The files take
    memory as page cache, which the system frees when it needs to; tracks larger than the
    free memory of the machine push their own first parts out again.

    Parameters
    ----------
    tracks : str or list of str
        Track names: Dense, Sparse, Array and 2D tracks, per-chromosome or indexed.
    intervals : DataFrame, str or None
        Limit the reading to these intervals (or the intervals set of this name). A Dense track
        is read in the bins the intervals overlap, rounded out to blocks of 4 MB of the file;
        Sparse and Array tracks in the whole chromosomes the intervals touch; a 2D track in the
        chromosome pairs of 2D intervals, or, for 1D intervals, in every pair of their
        chromosomes. 2D intervals limit a 1D track to the chromosomes and coordinates of both
        sides. None (the default) reads every file of the tracks.
    threads : int
        Number of files or parts of files read at the same time. On a network file system
        more threads read faster, up to tens.
    progress : bool, str or callable, optional
        Progress bar over the bytes read, as in ``gextract``; None uses
        ``CONFIG['progress']``.

    Returns
    -------
    int
        The number of bytes read.

    Raises
    ------
    ValueError
        If a track does not exist or ``threads`` is not a positive integer.

    See Also
    --------
    gtrack_info : The size of a track (``size_in_bytes``).
    gdb_subset : A local copy of a part of a database.

    Notes
    -----
    Scans ask the kernel ahead for the pages of Dense tracks that each buffer of scattered
    intervals reads (see "Reading Track Files Ahead" in the manual), which is enough for a few
    hundred intervals or windows of each track. This function pays off on tracks that are on a
    network file system and have not been read on this machine lately, when the work reads much
    of them: a ``gextract`` along whole chromosomes (which a scan reads one file at a time), or an
    ``ml.WindowDataset`` epoch of many windows. It reads the files with plain reads: on Linux a
    ``WILLNEED`` hint reads at most the file system's read-ahead window (``read_ahead_kb``,
    128 KB on the NFS mounts this was measured on) a call.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_prefetch(["dense_track", "sparse_track"], progress=False) > 0
    True
    >>> pm.gtrack_prefetch("dense_track", pm.gintervals("1", 0, 10000), progress=False) > 0
    True
    """
    from .intervals import gintervals_all

    _checkroot()
    names = [tracks] if isinstance(tracks, str) else list(tracks)
    if not all(isinstance(t, str) for t in names):
        raise ValueError("tracks must be a track name or a list of track names")
    if isinstance(threads, bool) or not isinstance(threads, numbers.Integral) or threads < 1:
        raise ValueError("threads must be a positive integer")
    scope = None if intervals is None else _prefetch_scope(intervals)
    chrom_names = gintervals_all()["chrom"].astype(str).tolist()
    ranges = [r for t in dict.fromkeys(names) for r in _prefetch_ranges(t, scope, chrom_names)]
    tasks = _prefetch_tasks(ranges)
    if not tasks:
        return 0
    total = sum(n for _, _, n in tasks)
    with _shared._progress_context(progress, total=total, desc="gtrack_prefetch") as cb:
        return _prefetch_read(tasks, int(threads),
                              None if not cb else lambda done: cb(done, total, int(100 * done / total)))


def _prefetch_read(tasks: list[tuple[str, int, int]], threads: int,
                   on_read: Callable[[int], Any] | None = None, stop: Callable[[], bool] | None = None) -> int:
    """Reads the (file, offset, length) *tasks* with *threads* threads, each into a buffer of
    _PREFETCH_BUF bytes, and returns the bytes read. *on_read* is called with the bytes read so
    far after each task; a task that starts once *stop* returns True reads nothing."""
    from concurrent.futures import ThreadPoolExecutor

    local = threading.local()
    ended = threading.Event()       # an error or Ctrl-C: the reads that run end at their next buffer

    def read(task: tuple[str, int, int]) -> int:
        if stop is not None and stop():
            return 0
        buf = getattr(local, "buf", None)
        if buf is None:
            buf = local.buf = memoryview(bytearray(_PREFETCH_BUF))
        path, off, left = task
        done = 0
        with open(path, "rb", buffering=0) as f:
            f.seek(off)
            while done < left and not ended.is_set():
                n = f.readinto(buf[:min(left - done, len(buf))])
                if not n:
                    break
                done += n
        return done

    done = 0
    pool = ThreadPoolExecutor(min(threads, len(tasks)))
    try:
        for fut in _shared._each_finished([pool.submit(read, t) for t in tasks]):
            done += fut.result()
            if on_read:
                on_read(done)
    finally:
        ended.set()
        pool.shutdown(wait=True, cancel_futures=True)
    return done


def gtrack_attr_get(track: str, attr: str) -> str:
    """
    Get a single track attribute value.

    Parameters
    ----------
    track : str
        Track name.
    attr : str
        Attribute name.

    Returns
    -------
    str
        Attribute value, or empty string if attribute doesn't exist.

    Raises
    ------
    ValueError
        If track does not exist.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_attr_get("sparse_track", "created.by")  # doctest: +SKIP
    '...'

    See Also
    --------
    gtrack_attr_set : Set a track attribute.
    gtrack_attr_export : Export attributes for multiple tracks.
    gtrack_attr_import : Batch-import attributes from a table.
    """
    if track is None:
        raise ValueError("track cannot be None")
    if attr is None:
        raise ValueError("attr cannot be None")

    _checkroot()

    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))

    attrs = _load_track_attributes(track)
    return attrs.get(attr, "")


def gtrack_convert_to_indexed(track: str, remove_old: bool = False) -> None:
    """
    Convert a per-chromosome track to indexed format.

    Reads the per-chromosome binary files and writes a unified
    ``track.idx`` / ``track.dat`` pair. Optionally removes the original
    per-chromosome files after conversion.

    Parameters
    ----------
    track : str
        Name of the track to convert.
    remove_old : bool, default False
        If True, remove the original per-chromosome files after
        successful conversion.

    Returns
    -------
    None

    See Also
    --------
    gtrack_create_empty_indexed : Create empty indexed files.
    gdb_convert_to_indexed : Convert an entire database.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_convert_to_indexed("my_track", remove_old=True)
    """
    if track is None:
        raise ValueError("track cannot be None")
    _checkroot()

    # If this is a 2D track, dispatch to gtrack_2d_convert_to_indexed
    if _track_exists(track):
        info = _track_core_info(track, brief=True)
        track_type = info.get("type")
        if track_type in ("rectangles", "points"):
            return gtrack_2d_convert_to_indexed(
                track, remove_old=remove_old, force=False
            )
        _check_convertible_track(track)
        if os.path.exists(os.path.join(_pymisha.pm_track_path(track), "track.idx")):
            return None

    track_dir = _pymisha.pm_track_path(track)
    with _track_data_lock(track_dir) if track_dir else contextlib.nullcontext():
        # (does nothing when another process converted it meanwhile)
        _pymisha.pm_track_convert_to_indexed(track, bool(remove_old))
    # The layout under this path just changed; a cached "not indexed" is never
    # stored, but a cached index from a previous conversion would be.
    _shared._invalidate_dir_cache(track_dir)
    return None


def _index_created_track(track: str, remove_old: bool) -> None:
    """Write a track this session has just created, in an indexed working database, in the
    indexed format. A 1D one is written in whichever loaded database's tracks/ it was created
    in: R misha writes it indexed directly, in the session's chrom ids, without
    gtrack.convert_to_indexed's check of the database it is in. A 2D one is converted as
    gtrack_convert_to_indexed converts it."""
    if _track_core_info(track, brief=True).get("type") in ("rectangles", "points"):
        gtrack_2d_convert_to_indexed(track, remove_old=remove_old, force=False)
        return
    track_dir = _pymisha.pm_track_path(track)
    if os.path.exists(os.path.join(track_dir, "track.idx")):
        return
    with _track_data_lock(track_dir):   # (another session may be converting the database)
        _pymisha.pm_track_convert_to_indexed(track, bool(remove_old))
    _shared._invalidate_dir_cache(track_dir)


def _check_convertible_track(track: str) -> None:
    """A track is written in the indexed format, keyed by the session's chrom ids, only in
    the working database (R's gtrack.convert_to_indexed): not in a dataset loaded with
    an order of its own, nor in another loaded dataset, nor, after gdir_cd, in a directory
    of none (the session may not know their chromosome order)."""
    track_db = gtrack_dataset(track)
    _shared._refuse_dataset_order("Track", track, track_db)
    groot = _shared._GROOT or ""
    if _shared._gwd_is_subdir():
        track_db = _shared._path_db(_pymisha.pm_track_path(track))
    elif track_db is None:
        track_db = groot
    if track_db is None or os.path.realpath(track_db) != os.path.realpath(groot):
        raise ValueError(
            f"Track {track} is not in the working database; convert it with gsetroot() on "
            "the database it is in."
        )


def gtrack_create_empty_indexed(track: str) -> None:
    """
    Create empty indexed files for an existing track directory.

    Writes an empty ``track.idx`` and ``track.dat`` pair in the track
    directory. Useful when the track has no data yet but indexed format
    is required by the database.

    Parameters
    ----------
    track : str
        Name of an existing track whose directory should receive the
        indexed files.

    Returns
    -------
    None

    See Also
    --------
    gtrack_convert_to_indexed : Convert per-chromosome files to indexed.
    gdb_convert_to_indexed : Convert an entire database.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_create_empty_indexed("my_track")
    """
    if track is None:
        raise ValueError("track cannot be None")
    _checkroot()
    _pymisha.pm_track_create_empty_indexed(track)
    _shared._invalidate_dir_cache(_pymisha.pm_track_path(track))


def gtrack_2d_convert_to_indexed(track: str, remove_old: bool = True, force: bool = False) -> None:
    """
    Convert a 2D track to indexed format (track.dat + track.idx).

    Consolidates per-chromosome-pair files into a single indexed format,
    reducing file descriptor usage from O(N^2) to O(1).

    Parameters
    ----------
    track : str
        Track name.
    remove_old : bool, default True
        If True, remove old per-pair files after conversion.
    force : bool, default False
        If True, re-convert even if already in indexed format.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track does not exist, is not a 2D track, or conversion
        fails.

    See Also
    --------
    gtrack_convert_to_indexed : Convert a 1D track to indexed format.
    gdb_convert_to_indexed : Convert an entire database.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_2d_convert_to_indexed("my_2d_track")
    """
    from ._quadtree import clear_indexed_2d_cache

    if track is None:
        raise ValueError("track cannot be None")

    _checkroot()

    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))

    info = _track_core_info(track, brief=True)
    track_type = info.get("type")
    if track_type not in ("rectangles", "points"):
        raise ValueError(
            f"Track '{track}' is not a 2D track (type={track_type!r}). "
            f"Use gtrack_convert_to_indexed() for 1D tracks."
        )

    _shared._refuse_dataset_order("Track", track, gtrack_dataset(track))
    track_path = _pymisha.pm_track_path(track)
    idx_path = os.path.join(track_path, "track.idx")

    if os.path.exists(idx_path) and not force:
        return
    _check_convertible_track(track)

    # Clear any cached mmap handles for this track before conversion
    clear_indexed_2d_cache()

    track_type_int = 1 if track_type == "points" else 0
    with _track_data_lock(track_path):
        if os.path.exists(idx_path) and not force:    # another process converted it meanwhile
            return
        _pymisha.pm_track2d_convert_to_indexed(track_path, track_type_int, bool(remove_old), bool(force), track)


def gtrack_attr_set(track: str, attr: str, value: str) -> None:
    """
    Set a track attribute value.

    Tracks of model predictions conventionally carry these attributes, which
    pymisha only stores and carries along: ``value.scale``, the scale of the
    values (e.g. ``"log2(x+1)"`` or ``"linear"``); ``model``, the model that
    made them; ``checkpoint``, the model checkpoint; and ``heldout.chroms``,
    the chromosomes held out of training. Like any attribute, they are
    written with the track's column by ``gextract(file="x.parquet")`` and
    restored by :func:`gtrack_import_parquet`.

    Parameters
    ----------
    track : str
        Track name.
    attr : str
        Attribute name.
    value : str
        Attribute value. Set to empty string "" to remove the attribute.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track does not exist, or the attribute is read-only and *value* is
        not the one it has.
    BlockingIOError
        If another process keeps the lock of the attributes for 60 seconds.

    See Also
    --------
    gtrack_attr_get : Read a single track attribute.
    gtrack_attr_export : Export attributes for multiple tracks.
    gtrack_attr_import : Batch-import attributes from a table.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_attr_set("sparse_track", "test_attr", "test_value")  # doctest: +SKIP
    >>> pm.gtrack_attr_get("sparse_track", "test_attr")  # doctest: +SKIP
    'test_value'
    >>> pm.gtrack_attr_set("sparse_track", "test_attr", "")  # doctest: +SKIP
    """
    if track is None:
        raise ValueError("track cannot be None")
    if attr is None:
        raise ValueError("attr cannot be None")
    if attr == "":
        raise ValueError("attr cannot be an empty string")
    if value is None:
        raise ValueError("value cannot be None")

    _checkroot()

    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))

    from .db_attrs import gdb_get_readonly_attrs
    readonly_attrs = set(gdb_get_readonly_attrs() or [])
    if attr in readonly_attrs:
        if _load_track_attributes(track).get(attr, "") != str(value):
            raise ValueError(f"Attribute '{attr}' is read-only")
        return

    _shared._check_attribute_text(attr, str(value))

    with _changed_track_attributes(track) as attrs:
        if value == "":
            attrs.pop(attr, None)
        else:
            attrs[attr] = str(value)


def gtrack_attr_import(table: pd.DataFrame, remove_others: bool = False) -> None:
    """
    Bulk import track attributes from a DataFrame.

    The whole table is checked before any track is changed.

    Parameters
    ----------
    table : DataFrame
        DataFrame with track names as index and attribute names as columns.
        Values are converted to strings. An empty string removes the
        attribute from the track; a missing value (NaN, None) leaves it as
        it is. A column of a read-only attribute is accepted if it holds the
        values the tracks have, so a table of :func:`gtrack_attr_export` can
        be imported.
    remove_others : bool, default False
        If True, remove all non-readonly attributes not present in the table
        for tracks listed in the table.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If table is empty, any track in the index does not exist, the
        table changes a read-only attribute, or the attributes file of a
        track is damaged (cut off, for example).
    BlockingIOError
        If another process keeps the lock of the attributes for 60 seconds.

    See Also
    --------
    gtrack_attr_export : Export attributes to a DataFrame.
    gtrack_attr_get : Read a single attribute.
    gtrack_attr_set : Set a single attribute.

    Examples
    --------
    >>> import pymisha as pm
    >>> import pandas as pd
    >>> _ = pm.gdb_init_examples()
    >>> tbl = pd.DataFrame({"description": ["test"]}, index=["dense_track"])
    >>> pm.gtrack_attr_import(tbl)  # doctest: +SKIP
    """
    import pandas as pd

    _checkroot()

    if not isinstance(table, pd.DataFrame) or table.empty:
        raise ValueError("Invalid format of attributes table")

    tracks = list(table.index)
    attrs = list(table.columns)

    if not tracks or not attrs:
        raise ValueError("Invalid format of attributes table")

    seen_tracks = set()
    for track in tracks:
        if track in seen_tracks:
            raise ValueError(f"Track '{track}' appears more than once")
        seen_tracks.add(track)

    seen_attrs = set()
    for attr in attrs:
        if attr in seen_attrs:
            raise ValueError(f"Attribute '{attr}' appears more than once")
        seen_attrs.add(attr)

    if any((not isinstance(attr, str)) or attr == "" for attr in attrs):
        raise ValueError("Invalid format of attributes table")

    # Validate all tracks exist
    for track in tracks:
        if not _track_exists(track):
            raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))

    from .db_attrs import gdb_get_readonly_attrs
    readonly_attrs = set(gdb_get_readonly_attrs() or [])

    # Convert all values to strings; note the missing cells first, since how
    # astype(str) spells them ("nan", "None", NaN) depends on the pandas version
    missing = table.isna()
    table = table.astype(str)

    # every row is checked before any is written
    changes = {track: {attr: table.at[track, attr] for attr in attrs
                       if not missing.at[track, attr]} for track in tracks}
    for track in tracks:
        existing = _load_track_attributes(track)
        for attr, val in list(changes[track].items()):
            _shared._check_attribute_text(attr, val)
            if attr in readonly_attrs:
                if val != existing.get(attr, ""):
                    raise ValueError(f"Attribute '{attr}' is read-only: the table changes it for track '{track}'")
                del changes[track][attr]
        _check_attributes_writable(track)

    for track in tracks:
        with _changed_track_attributes(track) as track_attrs:
            if remove_others:
                # Remove attrs not in table columns, but keep readonly attributes.
                for attr in [a for a in track_attrs if a not in readonly_attrs and a not in seen_attrs]:
                    del track_attrs[attr]
            for attr, val in changes[track].items():
                if val == "":
                    track_attrs.pop(attr, None)
                else:
                    track_attrs[attr] = val


def gtrack_attr_export(tracks: str | list[str] | None = None,
                       attrs: str | list[str] | None = None) -> pd.DataFrame:
    """
    Export track attributes as a DataFrame.

    Parameters
    ----------
    tracks : str or list of str, optional
        Track name(s). If None, all tracks.
    attrs : str or list of str, optional
        Attribute name(s) to include, in this order. If None, all attributes,
        the most common first.

    Returns
    -------
    DataFrame
        DataFrame with tracks as rows and attributes as columns. A name given
        twice appears once.

    Raises
    ------
    ValueError
        If any specified track does not exist.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_attr_export()  # doctest: +SKIP
    >>> pm.gtrack_attr_export(tracks=["sparse_track", "dense_track"])  # doctest: +SKIP
    >>> pm.gtrack_attr_export(attrs=["created.by"])  # doctest: +SKIP

    See Also
    --------
    gtrack_attr_import : Batch-import attributes from a DataFrame.
    gtrack_attr_get : Read a single attribute.
    gtrack_attr_set : Set a single attribute.
    """
    import pandas as pd

    _checkroot()

    if isinstance(tracks, str):
        tracks = [tracks]
    if isinstance(attrs, str):
        attrs = [attrs]

    # Get list of tracks
    if tracks is None:
        tracks = gtrack_ls()
        if tracks is None:
            tracks = []
    else:
        tracks = list(dict.fromkeys(tracks))
        # Validate tracks exist
        for track in tracks:
            if not _track_exists(track):
                raise ValueError(_shared._with_unlisted_hint(f"Track {track} does not exist", track))

    # Collect all attributes
    all_attrs: dict[str, dict[str, str]] = {}  # track -> {attr: value}
    all_attr_names: set[str] = set()

    for track, track_attrs in zip(tracks, _load_tracks_attributes(tracks), strict=True):
        all_attrs[track] = track_attrs
        all_attr_names.update(track_attrs.keys())

    if attrs is not None:
        # the attributes asked for, in the order asked
        sorted_attrs = list(dict.fromkeys(attrs))
    else:
        # Sort attribute names by popularity (number of tracks having this attr)
        attr_counts = {}
        for attr_name in all_attr_names:
            count = sum(1 for t in tracks if attr_name in all_attrs.get(t, {}))
            attr_counts[attr_name] = count

        sorted_attrs = sorted(all_attr_names, key=lambda a: (-attr_counts[a], a))

    # Build DataFrame
    data = {}
    for attr_name in sorted_attrs:
        data[attr_name] = [all_attrs.get(t, {}).get(attr_name, "") for t in tracks]

    return pd.DataFrame(data, index=tracks)


# ---------------------------------------------------------------------------
#  Track variables  (gtrack.var.* in R)
# ---------------------------------------------------------------------------

def _track_var_dir(track_name: str) -> str:
    """Return the path to the vars/ directory for a track, creating it if needed."""
    track_path = _pymisha.pm_track_path(track_name)
    if not track_path:
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track_name}' does not exist", track_name))
    return os.path.join(track_path, "vars")


def gtrack_var_ls(track: str, pattern: str = "", ignore_case: bool = False, perl: bool = False,
                  fixed: bool = False, use_bytes: bool = False) -> list[str]:
    """
    List track variables.

    Parameters
    ----------
    track : str
        Track name.
    pattern : str, optional
        Regex pattern to filter variable names. Default ``""`` matches all.
    ignore_case : bool, default False
        If True, pattern matching is case-insensitive.
    perl : bool, default False
        Accepted as in R: the pattern is a Python regular expression either
        way, a dialect close to R's ``perl = TRUE``; POSIX classes such as
        ``[[:digit:]]`` stand for their ASCII characters.
    fixed : bool, default False
        If True, the pattern is a string searched for as it is, not a
        regular expression; *ignore_case* and *perl* are then ignored with
        a warning, as in R.
    use_bytes : bool, default False
        If True, the pattern and the names are matched as their UTF-8 bytes
        (R's ``useBytes``).

    Returns
    -------
    list of str
        Sorted list of variable names matching the pattern.

    Raises
    ------
    ValueError
        If track does not exist.
    re.error
        If *pattern* is not a valid regular expression.
    TypeError
        If *perl*, *fixed* or *use_bytes* is not True or False.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_var_ls("dense_track")  # doctest: +ELLIPSIS
    [...]

    See Also
    --------
    gtrack_var_get : Read a variable's value.
    gtrack_var_set : Store a variable.
    gtrack_var_rm : Delete a variable.
    """
    _checkroot()

    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))

    var_dir = _track_var_dir(track)
    if not os.path.isdir(var_dir):
        return []

    # (the temporary files of _replaced_file aside)
    files = [f for f in os.listdir(var_dir) if not _STAGING_NAME.fullmatch(f)]
    if not files:
        return []

    if pattern:
        matches = _shared._name_matcher(pattern, ignore_case=ignore_case, perl=perl, fixed=fixed,
                                        use_bytes=use_bytes)
        files = [f for f in files if matches(f)]

    return sorted(files)


def gtrack_var_get(track: str, var: str) -> Any:
    """
    Get the value of a track variable.

    Parameters
    ----------
    track : str
        Track name.
    var : str
        Variable name.

    Returns
    -------
    object
        The stored Python object. A matrix or an array of more dimensions that
        R misha stored is an array of the same shape, ``x[i, j]`` being R's
        ``x[i + 1, j + 1]``; its ``dimnames`` are not kept.

    Raises
    ------
    ValueError
        If the track or variable does not exist.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_var_get("dense_track", "my_var")

    See Also
    --------
    gtrack_var_set : Store a variable.
    gtrack_var_ls : List variables for a track.
    gtrack_var_rm : Delete a variable.
    """
    _checkroot()

    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))
    _validate_track_var_name(var)

    var_dir = _track_var_dir(track)
    filepath = os.path.join(var_dir, var)

    if _stat_file(filepath) is None:
        raise ValueError(
            f"Variable '{var}' does not exist for track '{track}'"
        )
    # read again if another host replaces it meanwhile
    return _retry_stale(_read_track_var, track, var, filepath)


def _read_track_var(track: str, var: str, filepath: str) -> Any:
    """The value in the file of a track variable (gtrack_var_get)."""
    import pickle

    from ._r_serialize import looks_like_rds

    with open(filepath, "rb") as f:
        head = f.read(6)
        header = head[:2]
        f.seek(0)

        # R's serialization starts with b'X\n' (XDR binary, what R misha writes), b'A\n'
        # (ASCII) or b'B\n' (native binary), and saveRDS() may compress it (gzip, bzip2,
        # xz). The ASCII and native binary forms are uncommon and not read.
        if header not in (b"A\n", b"B\n") and looks_like_rds(head):
            from ._r_serialize import read as _r_read
            try:
                return _r_read(filepath)
            except NotImplementedError as exc:
                raise ValueError(
                    f"Track variable '{var}' on track '{track}' was written "
                    f"by R misha but contains an R-serialize feature pymisha "
                    f"does not decode yet: {exc}. Open an issue with a sample."
                ) from exc

        if header in (b"A\n", b"B\n"):
            raise ValueError(
                f"Track variable '{var}' on track '{track}' is in R's "
                f"{'ASCII' if header[:1] == b'A' else 'native binary (or ASCII)'} "
                f"serialize format, which pymisha does not read. Write it "
                f"in R with `gtrack.var.set` (or `saveRDS`) and try again."
            )

        try:
            return restricted_load(f)
        except (pickle.UnpicklingError, EOFError, ModuleNotFoundError):
            pass

    raise ValueError(
        f"Cannot read variable '{var}' for track '{track}': "
        f"unknown or unsafe format"
    )


def _var_as_r(value: Any) -> Any:
    """What gtrack_var_set writes as R misha writes a variable, for *value*: a DataFrame, and the
    values of R's vectors that gtrack_var_get gives back as they were. None for a value to pickle.
    A DataFrame that R's format cannot hold is a TypeError."""
    if type(value) is np.ndarray:
        ok = value.ndim == 1 and (value.dtype in (np.float64, np.bool_) or (
            value.dtype == np.int32 and not (value == np.iinfo(np.int32).min).any()))   # R's NA
        return value if ok else None
    if type(value) is list:
        return value if value and all(type(x) is str and "\0" not in x for x in value) else None
    if not isinstance(value, pd.DataFrame):
        return None
    if not value.index.equals(pd.RangeIndex(len(value))):
        raise TypeError("a DataFrame with an index cannot be stored: use reset_index()")
    if not all(isinstance(c, str) for c in value.columns) or value.columns.has_duplicates:
        raise TypeError("the column names of a DataFrame to store must be different strings")
    columns: dict[str, np.ndarray] = {}
    for name, col in value.items():
        dt = col.dtype
        missing = col.isna().to_numpy()
        if pd.api.types.is_float_dtype(dt):
            columns[str(name)] = col.to_numpy(dtype=np.float64, na_value=np.nan)
            continue
        if pd.api.types.is_bool_dtype(dt) and not missing.any():
            columns[str(name)] = col.to_numpy(dtype=np.bool_)
            continue
        if pd.api.types.is_integer_dtype(dt) and not missing.any() and col.between(-2**53, 2**53).all():
            columns[str(name)] = col.to_numpy(dtype=np.int64)
            continue
        text = col.to_numpy(dtype=object, copy=True)
        text[missing] = None
        if not all(x is None or type(x) is str and "\0" not in x for x in text):
            raise TypeError(f"column {name!r} ({dt}) cannot be stored: a column is of floating-point numbers, of "
                            "integers (to 2**53) or booleans without missing values, or of strings")
        columns[str(name)] = text
    return pd.DataFrame(columns, index=value.index)


@_shared._with_umask()   # database writes carry misha's permissions
def gtrack_var_set(track: str, var: str, value: Any) -> None:
    """
    Set the value of a track variable.

    Parameters
    ----------
    track : str
        Track name.
    var : str
        Variable name.
    value : object
        Value to store: a DataFrame, or numbers, strings, bytes, None, numpy
        arrays and numbers, and lists, tuples, sets and dicts of these. A
        DataFrame has no index of its own (see ``DataFrame.reset_index``)
        and columns of numbers, booleans or strings. Categories are stored
        as strings, and whole numbers come back as int32, or as float64 when
        one of them needs more bits.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track does not exist.
    TypeError
        If *value* is, or holds, an object of another type.

    See Also
    --------
    gtrack_var_get : Read a variable's value.
    gtrack_var_ls : List variables for a track.
    gtrack_var_rm : Delete a variable.

    Notes
    -----
    R misha's ``gtrack.var.get`` reads a DataFrame, a one-dimensional array
    of float64, int32 or bool, and a list of strings. Any other value is
    stored as a Python pickle, which R does not read.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_var_set("dense_track", "my_var", [1, 2, 3])
    """
    import pickle

    _checkroot()

    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))
    _validate_track_var_name(var)
    r_value = _var_as_r(value)

    var_dir = _track_var_dir(track)
    os.makedirs(var_dir, exist_ok=True)

    filepath = os.path.join(var_dir, var)
    if r_value is not None:
        from ._r_serialize import write as _r_write

        with _replaced_file(filepath) as tmp:
            _r_write(tmp, r_value)
        return
    try:
        payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as exc:
        raise TypeError("value is not serializable") from exc
    try:
        restricted_loads(payload)
    except pickle.UnpicklingError as exc:
        raise TypeError(
            "value contains unsupported objects for secure track-variable serialization"
        ) from exc
    _write_replaced_file(filepath, payload)


def gtrack_var_rm(track: str, var: str) -> None:
    """
    Remove a track variable.

    Parameters
    ----------
    track : str
        Track name.
    var : str
        Variable name to remove.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track does not exist.

    See Also
    --------
    gtrack_var_set : Store a variable.
    gtrack_var_get : Read a variable's value.
    gtrack_var_ls : List variables for a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_var_rm("dense_track", "my_var")
    """
    _checkroot()

    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))
    _validate_track_var_name(var)

    var_dir = _track_var_dir(track)
    filepath = os.path.join(var_dir, var)

    if os.path.exists(filepath):
        os.remove(filepath)


# ---------------------------------------------------------------------------
# 2D track creation
# ---------------------------------------------------------------------------


def _normalize_2d_intervals(intervals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validate and normalize a 2D intervals DataFrame.

    Returns a copy with columns: chrom1, start1, end1, chrom2, start2, end2.
    Chromosome names are normalized via pm_normalize_chroms; a chromosome the
    database does not have is an error, as in R's gtrack.2d.create.
    """
    if not isinstance(intervals, pd.DataFrame):
        raise ValueError("intervals must be a DataFrame")
    required = {"chrom1", "start1", "end1", "chrom2", "start2", "end2"}
    if not required.issubset(intervals.columns):
        raise ValueError(f"intervals must contain columns: {', '.join(sorted(required))}")

    out = intervals[["chrom1", "start1", "end1", "chrom2", "start2", "end2"]].copy()
    out["chrom1"] = _shared._chrom_names(out["chrom1"], "chrom1").astype(str)
    out["chrom2"] = _shared._chrom_names(out["chrom2"], "chrom2").astype(str)
    for col in ("start1", "end1", "start2", "end2"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.int64)

    # Normalize chromosome names
    all_chroms = list(set(out["chrom1"].tolist() + out["chrom2"].tolist()))
    try:
        cmap = dict(zip(all_chroms, _pymisha.pm_normalize_chroms(all_chroms), strict=True))
    except _pymisha.error as exc:
        raise ValueError(str(exc)) from exc
    out["chrom1"] = out["chrom1"].map(cmap)
    out["chrom2"] = out["chrom2"].map(cmap)

    from .intervals import gintervals_all
    return out, gintervals_all()


def _chrom_ids_2d(intervals: pd.DataFrame, chrom_sizes_df: pd.DataFrame) -> tuple[Any, Any, list[str], list[int]]:
    """chrom1 / chrom2 of normalized 2D intervals as ids into the database's
    chromosomes, and those chromosomes and their sizes, in id order."""
    chroms = chrom_sizes_df["chrom"].astype(str).tolist()
    sizes = [int(e) for e in chrom_sizes_df["end"]]
    chrom2id = {c: i for i, c in enumerate(chroms)}
    cid1 = intervals["chrom1"].map(chrom2id).to_numpy(dtype=np.int32)
    cid2 = intervals["chrom2"].map(chrom2id).to_numpy(dtype=np.int32)
    return cid1, cid2, chroms, sizes


@_shared._with_umask()   # database writes carry misha's permissions
def gtrack_2d_create(track: str, description: str, intervals: pd.DataFrame, values: Any) -> None:
    """
    Create a 2D track from intervals and values.

    Parameters
    ----------
    track : str
        Track name (dot-separated namespace).
    description : str
        Track description.
    intervals : DataFrame
        2D intervals with columns: chrom1, start1, end1, chrom2, start2, end2.
    values : array-like
        Numeric values, one per interval.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, values length does not match
        intervals, there are no intervals, an interval is on a chromosome
        the database does not have (no track is created then), or
        overlapping intervals are detected within the same chromosome pair.

    See Also
    --------
    gtrack_2d_import : Create a 2D track from a file.
    gtrack_2d_import_contacts : Import HiC contact data as a 2D track.
    gtrack_create_sparse : Create a 1D Sparse track.
    gtrack_rm : Delete a track.

    Notes
    -----
    Creates a RECTS track, even when every interval is 1 x 1, as R misha
    does; :func:`gtrack_2d_import` and :func:`gtrack_2d_import_contacts`
    create POINTS tracks. The files are the bytes R writes for the same
    intervals and values. Overlapping intervals within the same chromosome
    pair raise an error.

    Examples
    --------
    >>> import pymisha as pm
    >>> import pandas as pd
    >>> _ = pm.gdb_init_examples()
    >>> ivs = pd.DataFrame({
    ...     "chrom1": ["1"], "start1": [0], "end1": [100],
    ...     "chrom2": ["1"], "start2": [200], "end2": [300],
    ... })
    >>> pm.gtrack_2d_create("test_2d", "Test", ivs, [1.0])  # doctest: +SKIP
    >>> pm.gtrack_rm("test_2d", force=True)  # doctest: +SKIP
    """
    from ._quadtree import verify_no_overlaps_2d

    _checkroot()
    _validate_track_name(track)

    # R parity: validate coordinates before _normalize_2d_intervals's
    # to_numeric(...).astype(np.int64) cast, which silently turns a NaN
    # coordinate into a platform-dependent garbage int64 the same way the
    # pre-v0.9.1 1D path did -- and before a negative/inverted/past-boundary
    # rectangle is written straight into the track's binary quad-tree file.
    if not isinstance(intervals, pd.DataFrame):
        raise ValueError("intervals must be a DataFrame")
    from .intervals import _validate_2d_intervals, _verify_2d_intervals
    _validate_2d_intervals(intervals, "intervals")
    _verify_2d_intervals(intervals)

    values_arr = np.asarray(values, dtype=np.float64).ravel()
    if len(values_arr) != len(intervals):
        raise ValueError(
            f"Number of values ({len(values_arr)}) must match number of "
            f"intervals ({len(intervals)})"
        )
    intervals_df, chrom_sizes_df = _normalize_2d_intervals(intervals)
    if len(intervals_df) == 0:
        raise ValueError("No intervals: a 2D track needs at least one")
    # R reads each value into a float, as the track stores it
    values_f32 = values_arr.astype(np.float32)

    cid1, cid2, chroms, sizes = _chrom_ids_2d(intervals_df, chrom_sizes_df)

    # Overlapping intervals are refused, pair by pair. A quad tree of each pair's intervals (the
    # check of a 2D scope) says whether any two overlap; only when they do is the pair that the
    # error names looked for, by the sweep in Python that checked every call (minutes for
    # millions of intervals).
    ids1, ids2 = cid1.astype(np.int64), cid2.astype(np.int64)
    order = np.asarray(_pymisha.pm_r_2d_sort_order(ids1, ids2), dtype=np.int64)
    try:
        _pymisha.pm_verify_no_overlaps_2d(
            ids1[order], *(intervals_df[c].to_numpy(dtype=np.int64)[order] for c in ("start1", "end1")),
            ids2[order], *(intervals_df[c].to_numpy(dtype=np.int64)[order] for c in ("start2", "end2")))
    except _pymisha.error:
        for _, group in intervals_df.groupby(["chrom1", "chrom2"], sort=False):
            verify_no_overlaps_2d(list(zip(group["start1"].to_numpy(dtype=int), group["start2"].to_numpy(dtype=int),
                                           group["end1"].to_numpy(dtype=int), group["end2"].to_numpy(dtype=int),
                                           strict=True)))
    with _atomic_track_create(track) as track_dir:
        track_dir.mkdir(parents=True, exist_ok=True)
        # As R's gtrack.2d.create: a RECTS track whatever the size of the
        # intervals, the intervals inserted in R's order, written in R's chunks
        _pymisha.pm_track_2d_create(
            str(track_dir), chroms, sizes,
            cid1, intervals_df["start1"].to_numpy(dtype=np.int64), intervals_df["end1"].to_numpy(dtype=np.int64),
            cid2, intervals_df["start2"].to_numpy(dtype=np.int64), intervals_df["end2"].to_numpy(dtype=np.int64),
            values_f32,
        )

    try:
        _pm_dbreload(_target_root(), tracks=[track])
        _set_created_attrs(
            track,
            description,
            f'gtrack.2d.create("{track}", description, intervals, values)',
        )
        if _db_is_indexed(_shared._GROOT):
            gtrack_2d_convert_to_indexed(track, remove_old=True, force=False)
    except Exception as exc:
        warnings.warn(
            f"post-create steps failed for track '{track}': {exc}; "
            "the track was created but may have incomplete attributes",
            stacklevel=2,
        )
        raise


def _import_src_name(files: list[Any]) -> str:
    """What the messages about unknown chromosomes call the input files: the file, or the first one and a count."""
    if len(files) == 1:
        return str(files[0])
    return f"{files[0]} and {len(files) - 1} other file(s)"


# The size of the parts that gtrack_2d_import_contacts cuts a plain or bgzipped .pairs file into, each read by
# one process
_PAIRS_PART_SIZE = 32 << 20


def _import_2d_limits() -> tuple[int, int]:
    """CONFIG['max_data_size'] and CONFIG['max_mem_usage'] (KB) as the 2D imports read them."""
    return _shared._config_limit("max_data_size"), _shared._config_limit("max_mem_usage")


@_shared._with_umask()   # database writes carry misha's permissions
def gtrack_2d_import(track: str, description: str, file: str | list[str]) -> None:
    """
    Import a 2D track from one or more tab-delimited files.

    Parameters
    ----------
    track : str
        Track name.
    description : str
        Track description.
    file : str or list of str
        Path(s) to tab-delimited file(s) with header:
        chrom1, start1, end1, chrom2, start2, end2, <value_column>.
        When multiple files are given, all are read, in order.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, any file is not found, the file list
        is empty, a file is malformed (the message names the file and
        line), or no interval is left to import.

    See Also
    --------
    gtrack_2d_create : Create a 2D track from a DataFrame.
    gtrack_2d_import_contacts : Import HiC contacts as a 2D track.
    gtrack_rm : Delete a track.

    Notes
    -----
    The first 6 columns must be named chrom1, start1, end1, chrom2, start2
    and end2; the value is the 7th column. A POINTS track if every interval
    is 1 x 1, a RECTS track otherwise, as in R misha. Intervals on a
    chromosome the database does not have are skipped and the names
    reported, as :func:`gtrack_import` reports them; a file that names
    chromosomes and matches none is an error. Each chromosome pair
    is written as R writes it - its records in input order, a pair of at
    least 4 x ``CONFIG['max_data_size']`` records in parts (R's
    gmax.data.size) - so the files are the bytes R writes.

    If ``CONFIG['multitasking']`` is on (the default), the input files are read
    by several processes in parallel, each process reading a contiguous subset
    of the files, and the chromosome pairs are then written in parallel, one
    pair per process at a time. A single input file is read by one process, so
    split a large input into several files to read it in parallel. The number
    of processes is bounded by ``CONFIG['max_processes']``. The resulting track
    is identical to the one created with multitasking off. A pair is started
    only when its estimated memory, added to that of the pairs being written,
    stays within ``CONFIG['max_mem_usage']`` (KB). Larger pairs are taken
    first, but a smaller pair that fits may start while a larger one waits, and
    a pair estimated above ``CONFIG['max_mem_usage']`` is written alone.
    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_2d_import("test_2d", "Test", "contacts.tsv")
    >>> # pm.gtrack_2d_import("test_2d", "Test", ["a.tsv", "b.tsv"])
    """
    _checkroot()
    _validate_track_name(track)
    _ensure_track_absent(track)

    # Accept a single file path or a list of file paths
    files = [file] if isinstance(file, str) else list(file)

    if not files:
        raise ValueError(
            "At least one file must be provided. "
            "Usage: gtrack_2d_import(track, description, file)"
        )

    # Validate all files exist before reading any
    for f in files:
        if not os.path.exists(f):
            raise ValueError(f"File not found: {f}")

    srcname = _import_src_name(files)
    max_data_size, max_mem_usage = _import_2d_limits()
    with _atomic_track_create(track) as track_dir:
        track_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = _pymisha.pm_track_2d_import_files(str(track_dir), [str(f) for f in files], max_data_size,
                                                    max_mem_usage)
        except _pymisha.error as exc:
            raise ValueError(str(exc)) from exc
        _verify_chroms_matched(res, res["num_matched"], srcname)
        if not res["num_pairs"]:
            if res["num_matched"]:
                raise ValueError(f"No interval of {srcname} has both of its chromosomes in the genome database, "
                                 "so nothing is left to import: a 2D track needs at least one interval")
            raise ValueError(f"No intervals were read from {srcname}: a 2D track needs at least one")
    # the chromosomes that got data, not all the names that matched
    _report_unknown_chroms(res, res["num_data_chroms"], srcname)

    try:
        _pm_dbreload(_target_root(), tracks=[track])
        files_str = '", "'.join(files)
        _set_created_attrs(track, description, f'gtrack.2d.import("{track}", description, c("{files_str}"))')
        if _db_is_indexed(_shared._GROOT):
            gtrack_2d_convert_to_indexed(track, remove_old=True, force=False)
    except Exception as exc:
        warnings.warn(
            f"post-create steps failed for track '{track}': {exc}; "
            "the track was created but may have incomplete attributes",
            stacklevel=2,
        )
        raise


def _skipped_pairs(res: dict[str, Any], min_mapq: int) -> str:
    """The read pairs that an import of .pairs files with a fends file skipped, by the first reason that applies."""
    return (f"{res['num_duplicates']} marked as duplicates (pair_type DD), "
            + (f"{res['num_low_mapq']} with a MAPQ below {min_mapq}, " if min_mapq else "")
            + f"{res['num_unassigned']} with a read that has no fragment end within 5,000 bp, "
            f"{res['num_same_fragment']} with both reads in one fragment")


@_shared._with_umask()   # database writes carry misha's permissions
def gtrack_2d_import_contacts(
    track: str,
    description: str,
    contacts: str | list[str],
    fends: str | None = None,
    allow_duplicates: bool = True,
    min_mapq: int = 0,
) -> None:
    """
    Create a 2D Points track from inter-genomic contacts.

    Parameters
    ----------
    track : str
        Track name (dot-separated namespace).
    description : str
        Track description.
    contacts : str or list of str
        Path(s) to contact files. If ``fends`` is None each file is either
        in "intervals-value" tab-separated format (header: chrom1, start1,
        end1, chrom2, start2, end2, then the value column) or a ``.pairs``
        file of the 4DN pairs format, plain, gzipped or bgzipped (see
        Notes). Otherwise they must be either all in "fends-value" format
        (columns: fend1, fend2, count) or all ``.pairs`` files, whose read
        pairs are assigned to fragment ends (see Notes).
    fends : str or None
        Path to a fragment-ends file with columns: fend, chr, coord, such as
        the ``.fends`` file that :func:`gdb_install_redb` writes.
    allow_duplicates : bool, default True
        If True, duplicate contacts (same midpoint or fragment-end pair) are summed.
        If False, duplicates raise ``ValueError``.
    min_mapq : int, default 0
        Minimal mapping quality of an imported read pair of a ``.pairs``
        file: a line is skipped unless both its ``mapq1`` and ``mapq2`` are
        at least *min_mapq*. 0 imports every line. Above 0, every file must
        be a ``.pairs`` file whose ``#columns`` line names ``mapq1`` and
        ``mapq2``.

    Notes
    -----
    * Intervals are converted to midpoints: X = (start1+end1)//2,
      Y = (start2+end2)//2.
    * Contacts are canonically ordered: if chrom2 < chrom1 (or same chrom
      and coord2 < coord1) the two sides are swapped.
    * Cis contacts (same chromosome) are mirrored: both (X,Y) and (Y,X)
      are stored unless X == Y.
    * Trans contacts (different chromosomes) are written in both directions:
      a chrA-chrB file and a chrB-chrA file (with swapped coordinates) are
      created so that queries work regardless of chromosome pair order.
    * Contacts on a chromosome the database does not have, or on a fend the
      fends file does not define, are skipped; the unknown chromosome names
      are reported, as :func:`gtrack_import` reports them. A file that names
      chromosomes and matches none is an error, as is an import that leaves
      no contact.
    * Fend ids must be in 0 - 2147483647 and listed once.
    * A file whose first line starts with ``## pairs format`` is read as a
      ``.pairs`` file (4DN pairs format specification): its header lines
      start with ``#``, and the ``#columns`` line names the columns, among
      them ``chrom1``, ``pos1``, ``chrom2`` and ``pos2`` (``chr1`` and
      ``chr2`` in the specification's own naming); without a ``#columns``
      line they are columns 2 - 5, the positions the specification
      reserves for them. Each line is one contact of value 1 at
      (pos1 - 1, pos2 - 1): ``pos`` is 1-based (the 5' end of the read in
      the files of pairtools), so without *fends* the strand columns are not
      read, and the track is the one that importing the same lines as 1 bp
      intervals ``[pos - 1, pos)`` of value 1 in "intervals-value" format
      gives. A
      line with ``!`` as a chromosome (an unmapped read, as pairtools
      writes it) is skipped. If the ``#columns`` line names a ``pair_type``
      column, the lines whose ``pair_type`` is exactly ``DD`` (the
      duplicates that ``pairtools dedup --mark-dups`` keeps in the file) are
      skipped and a log message gives their number. A
      chromosome whose size in a ``#chromsize`` line differs from the
      database's is reported with a warning. A plain or bgzipped ``.pairs``
      file is read in parts of about 32 MB, so that one file is read by
      several processes; a gzipped file that is not bgzipped is read by one
      process. A bgzipped file must end with the BGZF end-of-file block, and
      every block is checked against its CRC32, so that a truncated file is
      an error.
    * With *fends*, each read pair of a ``.pairs`` file is one contact of
      value 1 between two fragment ends, by the rule of the script
      ``sampair2adj.pl`` of the schic2 pipeline (map3c):

      - Fends 2f and 2f + 1 are the first and the last base of restriction
        fragment f, which covers [start, end). A fend without the other end
        of its fragment, and overlapping fragments, are an error.
      - The read is looked up by a base 20 bp into it: x = pos + 20 on the
        ``+`` strand and x = pos - 19 on the ``-`` strand. It belongs to the
        fragment with the nearest end, in bins of 10 bp: the ends of a
        fragment are the bins of start + 10 and of end - 10, and of two ends
        at the same distance from the bin of x the one at the higher
        coordinate is taken. A read near a site can therefore be assigned to
        the fragment on the other side of it, and a read just past the last
        site of a chromosome, where no fragment is listed, to the last
        fragment.
      - Fragments shorter than 15 bp get no reads.
      - A read 500 bins (5,000 bp) or more from the nearest fragment end has
        no fragment, and its pair is skipped.
      - The contact is placed at the end the read points to: the last base of
        the fragment (fend 2f + 1) on the ``+`` strand, its first base (fend
        2f) on the ``-`` strand.
      - A pair whose reads are both in one fragment (a self-ligation or an
        undigested fragment) is skipped, whatever its strands. Pairs of
        neighbouring fragments are kept, and there is no filter by distance.

      The strands are read from the ``strand1`` and ``strand2`` columns
      (columns 6 and 7 without a ``#columns`` line), which the file must
      have. *min_mapq* and ``pair_type`` ``DD`` work as without *fends*. A
      log message gives the number of contacts and of skipped lines. The
      track is the one ``sampair2adj.pl`` gives for the same reads, with three
      differences. The script removes read pairs with equal positions: run
      ``pairtools dedup`` first. Its default minimal MAPQ is 38. And it
      misplaces the 5' end of reads with soft clips or with insertions and
      deletions, which the positions of a ``.pairs`` file do not.
    * Each chromosome pair is written as R misha writes it - the contacts
      summed and inserted in R's order, a pair of at least
      4 x ``CONFIG['max_data_size']`` records in parts (R's gmax.data.size;
      2 x for a chromosome with itself) - so the files are the bytes R
      writes for the same input.

    If ``CONFIG['multitasking']`` is on (the default), the input files are read
    by several processes in parallel, each process reading a contiguous subset
    of the files and of the parts of the ``.pairs`` files, and the chromosome
    pairs are then written in parallel, one pair per process at a time. A
    single "intervals-value" file is read by one process, so split a large
    input into several files to read it in parallel. The number of processes
    is bounded by ``CONFIG['max_processes']``. The resulting track
    is identical to the one created with multitasking off. A pair is started
    only when its estimated memory, added to that of the pairs being written,
    stays within ``CONFIG['max_mem_usage']`` (KB). Larger pairs are taken
    first, but a smaller pair that fits may start while a larger one waits, and
    a pair estimated above ``CONFIG['max_mem_usage']`` is written alone.
    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, no contact files are provided, a file is
        malformed, no contact is left to import, duplicates are found when
        *allow_duplicates* is False, *min_mapq* is above 0 and a file is not
        a ``.pairs`` file with ``mapq1`` and ``mapq2`` columns, or *fends* is
        given with a ``.pairs`` file without strand columns or with both
        ``.pairs`` files and other files.

    See Also
    --------
    gtrack_2d_create : Create a 2D track from a DataFrame.
    gtrack_2d_import : Import a 2D track from a tab-delimited file.
    gdb_install_redb : Write the restriction fragments and fragment ends of an enzyme.
    gtrack_rm : Delete a track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> # pm.gtrack_2d_import_contacts("hic", "HiC", ["contacts.tsv"])
    >>> # pm.gtrack_2d_import_contacts("hic", "HiC", "sample.pairs.gz", min_mapq=30)
    >>> # pm.gtrack_2d_import_contacts("hic", "HiC", "sample.pairs.gz", fends="seq/redb/GATC.fends")
    """
    _checkroot()
    _validate_track_name(track)
    _ensure_track_absent(track)

    # Accept a single file path as a convenience
    if isinstance(contacts, str):
        contacts = [contacts]

    if not contacts:
        raise ValueError(
            "Usage: gtrack_2d_import_contacts(track, description, contacts, "
            "fends=None, allow_duplicates=True, min_mapq=0)"
        )
    _check_flag(allow_duplicates, "allow_duplicates", "allow_duplicates argument is not a boolean")
    if (isinstance(min_mapq, bool) or not isinstance(min_mapq, numbers.Real) or not math.isfinite(min_mapq)
            or int(min_mapq) != min_mapq):
        raise ValueError("min_mapq argument is not an integer")
    min_mapq = int(min_mapq)
    if min_mapq < 0:
        raise ValueError("min_mapq cannot be negative")

    if fends is not None and not os.path.exists(fends):
        raise ValueError(f"Fends file not found: {fends}")
    for cfile in contacts:
        if not os.path.exists(cfile):
            raise ValueError(f"Contacts file not found: {cfile}")

    contacts_name = _import_src_name(contacts)
    max_data_size, max_mem_usage = _import_2d_limits()
    with _atomic_track_create(track) as track_dir:
        track_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = _pymisha.pm_track_2d_import_contacts_files(
                str(track_dir), [str(f) for f in contacts], None if fends is None else str(fends),
                bool(allow_duplicates), max_data_size, max_mem_usage, min_mapq, _PAIRS_PART_SIZE,
            )
        except _pymisha.error as exc:
            raise ValueError(str(exc)) from exc
        # .pairs files whose reads are assigned to the fragment ends of the fends file
        pairs_fends = res["fends_chroms"]
        # the chromosome names of the fends file if the contacts are pairs of fends, else those of the contacts
        srcname = contacts_name if fends is None or pairs_fends else str(fends)
        _verify_chroms_matched(res, res["num_matched"], srcname)
        if pairs_fends:
            _verify_chroms_matched(pairs_fends, pairs_fends["num_matched"], str(fends))
        if not res["num_pairs"]:
            if fends is not None and not pairs_fends:
                raise ValueError(
                    f"No contact of {contacts_name} could be placed: none was read, or their fragment "
                    f"ends are missing from {srcname} or lie on chromosomes that the genome database does not "
                    "have. A 2D track needs at least one contact.")
            duplicates = (f" ({res['num_duplicates']} line(s) marked as duplicates, pair_type DD, were skipped)"
                          if res["num_duplicates"] else "")
            if res["num_unassigned"] or res["num_same_fragment"]:
                raise ValueError(f"No read pair of {srcname} joins two restriction fragments of {fends}, so nothing is "
                                 f"left to import: {_skipped_pairs(res, min_mapq)}. A 2D track needs at least one "
                                 "contact.")
            if res["num_matched"]:
                mapq = f" and a MAPQ of at least {min_mapq} on both reads" if min_mapq else ""
                raise ValueError(f"No contact of {srcname} has both of its chromosomes in the genome database"
                                 f"{mapq}, so nothing is left to import: a 2D track needs at least one contact"
                                 f"{duplicates}")
            raise ValueError(f"No contacts were read from {srcname}: a 2D track needs at least one{duplicates}")
    # the chromosomes that got data, not all the names that matched
    _report_unknown_chroms(res, res["num_data_chroms"], srcname)
    if pairs_fends:
        _report_unknown_chroms(pairs_fends, res["num_data_chroms"], str(fends))
        _logger.info("%d read pair(s) of %s were assigned to the fragment ends of %s. Skipped: %s.",
                     res["num_contacts"], srcname, fends, _skipped_pairs(res, min_mapq))
    elif res["num_duplicates"]:
        _logger.info("%d line(s) in %s are marked as duplicates (pair_type DD) and were skipped.",
                     res["num_duplicates"], srcname)
    for pairs_file, chroms in res["chromsize_mismatches"]:
        warnings.warn(
            f"The #chromsize lines of {pairs_file} give other sizes than the genome database for {chroms}: the "
            "file may have been aligned to another assembly",
            stacklevel=user_stacklevel(),
        )

    try:
        _pm_dbreload(_target_root(), tracks=[track])

        contacts_str = '", "'.join(contacts)
        fends_str = f'"{fends}"' if fends else "NULL"
        mapq_str = f", min.mapq={min_mapq}" if min_mapq else ""
        _set_created_attrs(
            track,
            description,
            f'gtrack.2d.import_contacts("{track}", description, '
            f'c("{contacts_str}"), {fends_str}, {allow_duplicates}{mapq_str})',
        )
        if _db_is_indexed(_shared._GROOT):
            gtrack_2d_convert_to_indexed(track, remove_old=True, force=False)
    except Exception as exc:
        warnings.warn(
            f"post-create steps failed for track '{track}': {exc}; "
            "the track was created but may have incomplete attributes",
            stacklevel=2,
        )
        raise



# the regularization of big in the insulation ratio, k_reg of the R copies
_INSU_K_REG = 10


def gtrack_2d_gen_insu_track(
    track_nm: str | list[str],
    scale: int,
    res: int,
    min_diag_d: int = 1000,
    *,
    new_track: str,
    ignore_below: int = 0,
    description: str | None = None,
) -> None:
    """Create a Dense track of the insulation of 2D contact tracks.

    For each bin ``[s, e)`` of ``res`` bp the insulation is
    ``log2(ins / (big + 10))``: ``ins`` sums the contacts across the bin,
    those in ``[s - scale, e) x [s, e + scale)``, and ``big`` the
    contacts in the square ``[s - scale, e + scale) x [s - scale, e + scale)``
    around it.
    Both count only cis contacts ``(x, y)`` with
    ``min_diag_d < y - x <= 2 * scale``, each by its value; a rectangle of a
    rectangles track counts by its value times its area in the window, as a
    ``weighted.sum`` virtual track counts it. A bin is NaN where either sum is
    0. Low values mark the borders between domains: pass the track to
    :func:`gtrack_2d_get_insu_borders` or :func:`gtrack_2d_get_insu_doms`.

    The values are those of the ``gtrack.2d.gen_insu_track`` function of the
    lab's Hi-C code that analysis scripts copy, with the copies' patch for
    missing values and their sum of several tracks
    (``gtrack.2d.gen_joint_insu_prof``), except that a bin with no contact
    across it is NaN where a patched one-track copy writes ``-Inf``. The
    copies write a Sparse track of the same bins. They read each window sum
    as a float, so where the values are not whole numbers theirs differ from
    these in the last digits. The values are those the copies give with R
    misha up to 5.24; with later versions, whose 2D band ends one base
    earlier, the copies miss the contacts at ``x = e - 1`` and at ``y = s``.

    Parameters
    ----------
    track_nm : str or list of str
        2D rectangles or points tracks; with several, their contacts are
        summed.
    scale : int
        How far the windows reach on each side of the bin, in bp.
    res : int
        Bin size of the new track, in bp.
    min_diag_d : int, default 1000
        Contacts with ``y - x <= min_diag_d`` (near the diagonal) are not
        counted. Less than ``2 * scale``.
    new_track : str
        Name of the new track.
    ignore_below : int, default 0
        As in the lab's Hi-C code: contacts with ``y - x <= ignore_below``
        are not counted either, and ``ins`` leaves out the last
        ``ignore_below`` bases of the bin for ``x`` and its first
        ``ignore_below`` bases for ``y``: it sums
        ``[s - scale, e - ignore_below) x [s + ignore_below, e + scale)``.
        When it is less than ``min_diag_d``, only the second applies. Less
        than ``2 * scale`` and than ``res - 1``.
    description : str, optional
        Description of the new track; by default one that names the tracks
        and the parameters.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If a track is not a 2D rectangles or points track, a parameter is
        not a whole number in its range, or ``new_track`` exists or is not a
        valid name.

    See Also
    --------
    gtrack_2d_get_insu_borders : Borders: the bins below a threshold.
    gtrack_2d_get_insu_doms : Domains: the bins above a threshold.
    gquantiles : A threshold from the distribution of the values.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gtrack_2d_gen_insu_track("rects_track", 20000, 1000, new_track="rects_insu")
    >>> thresh = pm.gquantiles("rects_insu", percentiles=0.1).iloc[0]
    >>> pm.gtrack_2d_get_insu_borders("rects_insu", thresh, iterator=1000)
      chrom   start     end
    0  chr1   35000   37000
    1  chr1   61000   63000
    2  chr1  473000  474000
    >>> pm.gtrack_2d_get_insu_doms("rects_insu", thresh, iterator=1000).head(3)
      chrom  start     end
    0  chr1      0   35000
    1  chr1  37000   61000
    2  chr1  63000  473000
    >>> pm.gtrack_rm("rects_insu", force=True)
    """
    from .windows import _whole

    _checkroot()
    tracks = [track_nm] if isinstance(track_nm, str) else track_nm
    if not isinstance(tracks, (list, tuple)) or not tracks or not all(isinstance(t, str) for t in tracks):
        raise ValueError("track_nm must be a track name or a nonempty list of track names")
    for t in tracks:
        if not gtrack_exists(t):
            raise ValueError(f"Track {t} does not exist")
        if gtrack_info(t).get("type") not in ("rectangles", "points"):
            raise ValueError(f"Track {t} is not a 2D rectangles or points track")
    scale = _whole(scale, "scale", 1)
    res = _whole(res, "res", 1)
    min_diag_d = _whole(min_diag_d, "min_diag_d", 0)
    if scale > 2**40 or res >= 2**32:
        raise ValueError("scale or res is too large")
    if min_diag_d >= 2 * scale:
        raise ValueError("min_diag_d must be less than 2 * scale")
    ignore_below = _whole(ignore_below, "ignore_below", 0)
    if ignore_below >= 2 * scale:
        raise ValueError("ignore_below must be less than 2 * scale")
    if ignore_below and res <= ignore_below + 1:
        raise ValueError("ignore_below must be less than res - 1")
    if not isinstance(new_track, str):
        raise ValueError("new_track must be a track name")
    _validate_track_name(new_track)
    if description is None:
        description = f"Insulation of {', '.join(tracks)}: scale {scale}, res {res}, min_diag_d {min_diag_d}"
        if ignore_below:
            description += f", ignore_below {ignore_below}"

    with _atomic_track_create(new_track) as tmp_dir:
        with _shared._with_umask():
            tmp_dir.mkdir()
        _pymisha.pm_gen_insu_track(list(tracks), str(tmp_dir), scale, res, min_diag_d, ignore_below,
                                   float(_INSU_K_REG))

    names = ", ".join(f'"{t}"' for t in tracks)
    ignored = f", ignore_below = {ignore_below}" if ignore_below else ""
    created_by = (
        f"gtrack.2d.gen_insu_track({names if len(tracks) == 1 else f'c({names})'}, {scale}, {res}, "
        f'min_diag_d = {min_diag_d}, new_track = "{new_track}"{ignored}, description)'
    )
    _gtrack_create_finish(new_track, description, created_by)


def gtrack_2d_get_insu_doms(
    insu_track: str,
    thresh: float,
    iterator: int | float = 500,
) -> pd.DataFrame:
    """Extract TAD-style domains from a 1D insulation track.

    Lower insulation values mark stronger boundaries between domains, so
    the bins above ``thresh``, together with the bins that have no value,
    are the domains. The intervals are those :func:`gscreen` returns over
    the whole genome for ``np.isnan(insu_track) | insu_track > thresh``,
    as R misha's ``gtrack.2d.get_insu_doms`` (R's
    ``is.na(insu_track) | insu_track > thresh``).

    Parameters
    ----------
    insu_track : str
        Name of a 1D track of per-bin insulation values (such as
        :func:`gtrack_2d_gen_insu_track` writes), or a track expression; it
        is written into the screen expression as given.
    thresh : float
        Threshold; bins with value > ``thresh`` (or ``NaN``) are kept. It is
        written into the expression with ``str()``.
    iterator : int or float, default 500
        Bin size passed to :func:`gscreen`.

    Returns
    -------
    pandas.DataFrame
        ``chrom``, ``start``, ``end`` of the domain intervals; None if there
        are none.

    See Also
    --------
    gtrack_2d_get_insu_borders : The complementary borders-of-domains
        extraction.
    gtrack_2d_gen_insu_track : Insulation track from 2D contact tracks.
    gscreen : Underlying interval-screening engine.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> doms = pm.gtrack_2d_get_insu_doms("dense_track", thresh=0.05)   # any 1D track
    >>> doms.head(2)
      chrom  start   end
    0  chr1      0   500
    1  chr1   1000  1500
    """
    from .extract import gscreen
    # In pymisha track expressions, R's `is.na(x)` is `np.isnan(x)` (see
    # tests/r_parity/test_db.py for the mapping convention).
    expr = f"np.isnan({insu_track}) | {insu_track} > {thresh}"
    return gscreen(expr, iterator=iterator)


def gtrack_2d_get_insu_borders(
    insu_track: str,
    thresh: float,
    iterator: int | float = 500,
) -> pd.DataFrame:
    """Extract TAD borders from a 1D insulation track.

    Borders are intervals where the insulation score is *present* and
    *below* ``thresh``: the intervals :func:`gscreen` returns over the whole
    genome for ``~np.isnan(insu_track) & insu_track < thresh``, as R misha's
    ``gtrack.2d.get_insu_borders`` (R's
    ``!is.na(insu_track) & insu_track < thresh``). Bins with no value are
    not borders.

    Parameters
    ----------
    insu_track : str
        Name of a 1D track of per-bin insulation values (such as
        :func:`gtrack_2d_gen_insu_track` writes), or a track expression; it
        is written into the screen expression as given.
    thresh : float
        Threshold; bins with value < ``thresh`` (and not ``NaN``) are kept.
        It is written into the expression with ``str()``.
    iterator : int or float, default 500
        Bin size passed to :func:`gscreen`.

    Returns
    -------
    pandas.DataFrame
        ``chrom``, ``start``, ``end`` of the border intervals; None if there
        are none.

    See Also
    --------
    gtrack_2d_get_insu_doms : The complementary domains extraction.
    gtrack_2d_gen_insu_track : Insulation track from 2D contact tracks.
    gscreen : Underlying interval-screening engine.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> borders = pm.gtrack_2d_get_insu_borders("dense_track", thresh=0.05)   # any 1D track
    >>> borders.head(2)
      chrom  start   end
    0  chr1    500  1000
    1  chr1   1500  3500
    """
    from .extract import gscreen
    expr = f"~np.isnan({insu_track}) & {insu_track} < {thresh}"
    return gscreen(expr, iterator=iterator)


# ---------------------------------------------------------------------------
# Array tracks (R parity for gtrack.array.*)
# ---------------------------------------------------------------------------

def gtrack_array_create(
    track: str,
    description: str,
    intervals: pd.DataFrame,
    values: Any,
    colnames: str | list[str],
) -> None:
    """Create an ``array`` track from intervals + a per-position matrix.

    Lower-level analogue of R's ``gtrack.array.import`` for the
    in-memory case (R's import shells out to a C parser for files; here
    you supply intervals + values directly).

    Parameters
    ----------
    track : str
        Name for the new track.
    description : str
        Human-readable description (stored as a track attribute).
    intervals : pandas.DataFrame
        ``chrom, start, end`` rows, in any order. They must not overlap
        (R's array-track invariant). An interval whose values are all NaN is
        not stored, as in R.
    values : array_like of shape (n_intervals, n_cols)
        Float values. ``NaN`` is treated as "missing" and stored sparsely
        (matching the R format - NaN cells are not written).
    colnames : str or list of str
        Column names; ``len(colnames) == values.shape[1]``.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists, intervals overlap, or the shape of
        *values* does not match *intervals* and *colnames*.

    See Also
    --------
    gtrack_array_import : Create an array track from files or other array tracks.
    gtrack_array_extract : Read the values.

    Examples
    --------
    >>> import pymisha as pm
    >>> import numpy as np, pandas as pd
    >>> _ = pm.gdb_init_examples()
    >>> ivs = pd.DataFrame({"chrom": ["1"], "start": [0], "end": [100]})
    >>> pm.gtrack_array_create("my_arr", "demo", ivs, np.array([[1.0, 2.0]]),
    ...                        ["a", "b"])  # doctest: +SKIP
    """
    from ._array_track import build_value_blocks, write_chrom_file, write_colnames

    _checkroot()
    _validate_track_name(track)
    _ensure_track_absent(track)

    if not isinstance(intervals, pd.DataFrame):
        raise ValueError("intervals must be a pandas DataFrame")
    for col in ("chrom", "start", "end"):
        if col not in intervals.columns:
            raise ValueError(f"intervals must have a '{col}' column")

    if isinstance(colnames, str):
        colnames = [colnames]
    values_arr = np.asarray(values, dtype=np.float64)
    if values_arr.ndim != 2:
        raise ValueError("values must be a 2-D array (n_intervals x n_cols)")
    if values_arr.shape[0] != len(intervals):
        raise ValueError(
            "values.shape[0] must match len(intervals); got "
            f"{values_arr.shape[0]} vs {len(intervals)}"
        )
    if values_arr.shape[1] != len(colnames):
        raise ValueError(
            "values.shape[1] must match len(colnames); got "
            f"{values_arr.shape[1]} vs {len(colnames)}"
        )
    if len(set(colnames)) != len(colnames):
        raise ValueError("colnames must be unique")

    if len(intervals) == 0:
        raise ValueError("intervals is empty")
    ivs = _normalize_intervals_df(intervals).copy().reset_index(drop=True)
    ivs = _canonicalize_known_chroms(ivs)
    if len(ivs) != len(intervals):
        raise ValueError(
            "intervals contains rows mapping to unknown chromosomes"
        )

    # As R's garrays_create: the intervals in genome order (chromosome, then start), refused if
    # two overlap; an interval whose values are all NaN is left out; a file for every chromosome
    from .intervals import gintervals_all

    chrom_order = [str(c) for c in gintervals_all()["chrom"].tolist()]
    cid = ivs["chrom"].astype(str).map({c: i for i, c in enumerate(chrom_order)}).to_numpy(np.int64)
    starts_all = ivs["start"].to_numpy(np.int64)
    ends_all = ivs["end"].to_numpy(np.int64)
    order = np.lexsort((starts_all, cid))
    cid, starts_all, ends_all = cid[order], starts_all[order], ends_all[order]
    values_sorted = values_arr[order]
    over = np.flatnonzero((cid[1:] == cid[:-1]) & (ends_all[:-1] > starts_all[1:]))
    if len(over):
        i = int(over[0])
        raise ValueError(
            f"Intervals ({chrom_order[cid[i]]}, {starts_all[i]}, {ends_all[i]}) and "
            f"({chrom_order[cid[i + 1]]}, {starts_all[i + 1]}, {ends_all[i + 1]}) overlap: "
            "the intervals of an array track must not overlap"
        )
    keep = ~np.isnan(values_sorted).all(axis=1)
    cid, starts_all, ends_all, values_sorted = cid[keep], starts_all[keep], ends_all[keep], values_sorted[keep]
    with _atomic_track_create(track) as track_dir:
        track_dir.mkdir(parents=True, exist_ok=True)
        write_colnames(track_dir, list(colnames))
        bounds = np.searchsorted(cid, np.arange(len(chrom_order) + 1))
        for i, chrom in enumerate(chrom_order):
            a, b = int(bounds[i]), int(bounds[i + 1])
            write_chrom_file(track_dir / chrom, starts_all[a:b], ends_all[a:b],
                             build_value_blocks(values_sorted[a:b]))
    # List the new track, then set attrs. It was written through _atomic_track_create(), i.e.
    # _target_root() (_UROOT if set, else _GROOT) - not necessarily _GROOT.
    _pm_dbreload(_target_root(), tracks=[track])
    _set_created_attrs(
        track,
        description,
        (
            f'gtrack_array_create("{track}", description, intervals, '
            f"values, colnames=[{', '.join(repr(n) for n in colnames)}])"
        ),
    )
    if _db_is_indexed(_shared._GROOT):
        _index_created_track(track, remove_old=True)


def gtrack_array_import(
    track: str,
    description: str,
    *srcs: str,
) -> None:
    """Create an array track by merging one or more sources.

    R parity for ``gtrack.array.import``. Each ``src`` is either an
    existing array-track name or a path to a tab-separated file with
    header ``chrom\\tstart\\tend\\t<col1>\\t<col2>...`` (the format
    written by :func:`gtrack_array_extract` with ``file=``).

    Sources are merged interval-wise. If two sources share an identical
    ``(start, end)`` interval, their non-NaN cells are combined into a
    single output row; identical column names across sources are treated
    as a single output column (consistency-checked, error on mismatch).
    Partial overlaps across sources raise an error.

    Rows of a file on a chromosome the database does not have are skipped
    and the names reported, as :func:`gtrack_import` reports them; a file
    that names chromosomes and matches none is an error. On an indexed
    database the track is written in the indexed format.

    As in :func:`gtrack_import`, records of a file that run past the end
    of their chromosome are clipped to it, and records that start at or
    past the end are dropped, with one warning giving the counts; a file
    whose every record starts at or past the end is an error.

    Parameters
    ----------
    track : str
        Name of the array track to create.
    description : str
        Description string written to the track's ``.attributes`` file.
    *srcs : str
        One or more source paths (TSV files) or existing array-track names.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track already exists or its name is not valid, no source is
        given, the sources overlap partially or disagree on a shared
        column, or a file's chromosomes are none of the database's or all
        its records start past their chromosome ends.

    See Also
    --------
    gtrack_array_extract : Read array-track values (and write to TSV via ``file=``).
    gtrack_array_create : Create an array track directly from a values matrix.

    Examples
    --------
    >>> import os, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> path = os.path.join(tempfile.mkdtemp(), "cols.tsv")
    >>> pm.gtrack_array_extract("array_track", ["col0", "col1"], pm.gintervals("1", 0, 2000), file=path)
    >>> pm.gtrack_array_import("array_copy", "two columns of array_track", path)
    >>> pm.gtrack_array_get_colnames("array_copy")
    ['col0', 'col1']
    >>> pm.gtrack_rm("array_copy", force=True)
    """
    _checkroot()
    _validate_track_name(track)
    _ensure_track_absent(track)
    if not srcs:
        raise ValueError("gtrack_array_import: at least one source is required")

    from ._array_track import (
        _CSVSource,
        _import_sources,
        _TrackSource,
        write_colnames,
    )
    from .intervals import gintervals_all

    # Resolve each src to a CSV or track source. R: not-a-track -> CSV. A file that names
    # chromosomes and matches none is an error.
    sources: list = []
    for src in srcs:
        if _track_exists(src):
            sources.append(_TrackSource(src))
        else:
            sources.append(_CSVSource(src))
            _verify_chroms_matched(sources[-1].unknown, sources[-1].num_matched, src)

    # One warning for the records past the end of their chromosome that the files held: clipped
    # to it, or dropped when they start at or past it, as gtrack_import does
    clipped = [(src, s) for src, s in zip(srcs, sources, strict=True)
               if isinstance(s, _CSVSource) and (s.num_clipped or s.num_dropped)]
    # as for BED: a file whose every record started past the end of its chromosome leaves nothing to import
    for src, source in clipped:
        if not source.num_kept and source.num_dropped:
            raise ValueError(f"File {src}: all of its {source.num_dropped} record(s) start at or past the end of "
                             "their chromosome: nothing to import")
    clip_warning = None
    if clipped:
        first_src, first = clipped[0]
        clip_warning = (
            f"{'File' if len(clipped) == 1 else 'Files'} {', '.join(src for src, _ in clipped)}: "
            f"{sum(s.num_clipped for _, s in clipped)} record(s) running past the end of their chromosome were "
            f"clipped to it, and {sum(s.num_dropped for _, s in clipped)} record(s) starting at or past the "
            "chromosome end were dropped; the first: "
            + (first.first_clipped if len(clipped) == 1 else f"file {first_src}, {first.first_clipped}")
        )

    chrom_order = [str(c) for c in gintervals_all()["chrom"].tolist()]

    # Atomic create: directory layout mirrors gtrack_array_create -- per-chrom
    # binary files at <track_dir>/<chrom>, <track_dir>/.colnames, and an empty
    # <track_dir>/vars/ subdir. No separate "signature" file; the array-track
    # reader detects the layout.
    with _atomic_track_create(track) as track_dir:
        track_dir.mkdir(parents=True, exist_ok=True)
        (track_dir / "vars").mkdir(exist_ok=True)
        colnames = _import_sources(track_dir, sources, chrom_order)
        write_colnames(track_dir, colnames)

    if clip_warning is not None:
        warnings.warn(clip_warning, stacklevel=user_stacklevel())
    for src, source in zip(srcs, sources, strict=True):
        if isinstance(source, _CSVSource):
            _report_unknown_chroms(source.unknown, source.num_matched, src)

    # (written through _atomic_track_create(), i.e. _target_root(): _UROOT if set, else _GROOT)
    _pm_dbreload(_target_root(), tracks=[track])
    created_by = (
        f'gtrack_array_import("{track}", description, src = c("'
        + '", "'.join(srcs)
        + '"))'
    )
    _set_created_attrs(track, description, created_by)
    if _db_is_indexed(_shared._GROOT):
        _index_created_track(track, remove_old=True)


def gtrack_array_get_colnames(track: str) -> list[str]:
    """Return the column names of an ``array`` track.

    R parity for ``gtrack.array.get_colnames``. The names live in
    ``<track_dir>/.colnames`` as an R-serialized named integer vector.

    Parameters
    ----------
    track : str
        Name of an array track.

    Returns
    -------
    list of str
        The column names, in column order.

    Raises
    ------
    ValueError
        If the track does not exist or is not an array track.

    See Also
    --------
    gtrack_array_set_colnames : Rename the columns.
    gtrack_array_extract : Read the values.
    """
    _checkroot()
    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))
    info = _track_core_info(track, brief=True)
    if info.get("type") != "array":
        raise ValueError(
            f"gtrack_array_get_colnames: '{track}' is not an array track "
            f"(type={info.get('type')!r})"
        )
    from ._array_track import read_colnames
    track_path = Path(_pymisha.pm_track_path(track))
    return read_colnames(track_path)


def gtrack_array_set_colnames(track: str, colnames: str | list[str]) -> None:
    """Set the column names of an ``array`` track.

    R parity for ``gtrack.array.set_colnames``. Writes
    ``<track_dir>/.colnames`` in a format both R misha and pymisha read.

    Parameters
    ----------
    track : str
        Name of an array track.
    colnames : str or list of str
        One name per column of the track, in column order.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the track does not exist or is not an array track, or the number of
        names is not the number of columns.

    See Also
    --------
    gtrack_array_get_colnames : The current names.
    """
    _checkroot()
    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))
    info = _track_core_info(track, brief=True)
    if info.get("type") != "array":
        raise ValueError(
            f"gtrack_array_set_colnames: '{track}' is not an array track "
            f"(type={info.get('type')!r})"
        )
    from ._array_track import read_colnames, write_colnames
    track_path = Path(_pymisha.pm_track_path(track))
    names = [colnames] if isinstance(colnames, str) else list(colnames)
    num_cols = len(read_colnames(track_path))
    if num_cols != len(names):
        raise ValueError(
            f"The number of columns in the track ({num_cols}) does not match the number of column names "
            f"({len(names)})"
        )
    write_colnames(track_path, names)


def gtrack_array_extract(
    track: str,
    slice: str | int | list[str] | list[int] | None = None,
    intervals: pd.DataFrame | str | None = None,
    file: str | None = None,
    intervals_set_out: str | None = None,
) -> pd.DataFrame | None:
    """Extract per-position array values from an ``array`` track.

    R parity for ``gtrack.array.extract``. Returns a DataFrame with
    ``chrom, start, end, <selected colnames>, intervalID``. One output
    row per overlapping track interval (clipped to the query); columns
    where the track has no value are ``NaN``.

    Parameters
    ----------
    track : str
        Array track name.
    slice : str, int, or list of str or int, optional
        Column subset to return. Strings are matched against the track
        colnames; integers are 0-based column indices. ``None`` returns
        all columns.
    intervals : DataFrame, optional
        Query intervals (``chrom, start, end``). Defaults to all genome.
    file : str, optional
        If given, write the result as a tab-separated table to this path
        and return ``None`` (R parity for ``gtrack.array.extract(file=)``).
        The output is the same format consumed by ``gtrack_array_import``.
    intervals_set_out : str, optional
        If given, save the result as an interval set of this name, with
        the same columns but no ``intervalID`` (an empty set when no
        interval has values), and return ``None`` (R parity for
        ``gtrack.array.extract(intervals.set.out=)``). Cannot be used with
        ``file=``. As in R, an invalid name or the name of an existing set
        is refused before anything is extracted.

    Returns
    -------
    DataFrame or None
        The extracted DataFrame, or ``None`` when ``file=`` or
        ``intervals_set_out=`` is given.
    """
    _checkroot()
    if file is not None and intervals_set_out is not None:
        raise ValueError("Cannot use both file and intervals_set_out arguments")
    if intervals_set_out is not None:   # as R's .gintervals.check_new_set, before the extraction
        from .intervals import gintervals_exists

        validate_dotted_name(intervals_set_out, "interval set name")
        if gintervals_exists(intervals_set_out):
            raise ValueError(f"Intervals set '{intervals_set_out}' already exists")
        _shared._check_writable("save interval sets")
    if not _track_exists(track):
        raise ValueError(_shared._with_unlisted_hint(f"Track '{track}' does not exist", track))
    info = _track_core_info(track, brief=True)
    if info.get("type") != "array":
        raise ValueError(
            f"gtrack_array_extract: '{track}' is not an array track "
            f"(type={info.get('type')!r})"
        )

    from ._array_track import extract_array, read_colnames
    from .extract import _maybe_load_intervals_set

    track_path = Path(_pymisha.pm_track_path(track))
    colnames = read_colnames(track_path)

    if intervals is None:
        from .intervals import gintervals_all
        intervals = gintervals_all()
    intervals = _maybe_load_intervals_set(intervals)
    if not isinstance(intervals, pd.DataFrame):
        raise ValueError("intervals must be a DataFrame or interval-set name")
    _check_intervals_strand(intervals)

    if slice is None:
        slice_idx: list[int] | None = None
    else:
        slice_list = [slice] if isinstance(slice, (str, int, np.integer)) else list(slice)
        if all(isinstance(s, str) for s in slice_list):
            cn_idx = {name: i for i, name in enumerate(colnames)}
            try:
                slice_idx = [cn_idx[str(s)] for s in slice_list]
            except KeyError as exc:
                raise ValueError(
                    f"{exc.args[0]!r} is not a column of track '{track}'"
                ) from exc
        elif all(isinstance(s, (int, np.integer)) for s in slice_list):
            int_slice: list[int] = []
            for s in slice_list:
                s_int = int(s)  # type: ignore[call-overload]
                if s_int < 0 or s_int >= len(colnames):
                    raise ValueError(
                        f"slice index {s_int} out of range [0, {len(colnames)})"
                    )
                int_slice.append(s_int)
            slice_idx = int_slice
        else:
            raise ValueError("slice must be a list of strings or ints")

    # Genome chrom-key order (used to map a chromosome to its track.idx contig
    # id when the track is in indexed format).
    from .intervals import gintervals_all
    chrom_order = gintervals_all()["chrom"].astype(str).tolist()
    # the chromosomes by the database's names, as R's: an alias (1 for chr1) is its chromosome
    intervals = _shared._with_canonical_chroms(intervals, ("chrom",))
    df = extract_array(track_path, intervals, slice_idx, colnames, chrom_order=chrom_order)
    if intervals_set_out is not None:
        from .extract import _save_intervals_set_out

        _save_intervals_set_out(df, intervals_set_out, ["chrom", "start", "end"] +
                                [colnames[i] for i in (slice_idx if slice_idx is not None else range(len(colnames)))])
        return None
    if file is not None:
        # R parity: gtrack.array.extract(file=) writes only the genomic + value
        # columns; intervalID is an in-memory-only attribute (see the
        # GAP_ARRAY_FILE_DUMP note in tests/r_parity/test_gtrack_array.py), with
        # the file mode R's C++ writer gives it.
        from .extract import _text_output

        with _text_output(file) as out, _shared._with_cpp_umask():
            df.drop(columns=["intervalID"], errors="ignore").to_csv(
                out, sep="\t", index=False, float_format="%.15g", na_rep="nan")  # R's "\t%.15g"
        return None
    return df
