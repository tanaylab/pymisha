"""Interval creation and operations."""

from __future__ import annotations

import contextlib
import gzip
import math
import numbers
import os
import re
import shutil
import struct
import tempfile
import time
import urllib.request
import warnings
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import IO, Any, cast, overload

import pandas as pd

from . import _shared, _vt_edits
from ._crc64 import (
    crc64_finalize as _crc64_finalize,
)
from ._crc64 import (
    crc64_incremental as _crc64_incremental,
)
from ._crc64 import (
    crc64_init as _crc64_init,
)
from ._db_trash import (
    _attributes_lock,
    _conversion_lock,
    _gdb_staging_name,
    _gdb_trash,
    _namespace_publication_lock,
    _publication_locks,
    _replaced_file,
    _retry_stale,
    _stat_file,
)
from ._log import get_logger, user_stacklevel
from ._name_validation import validate_dotted_name
from ._shared import (
    CONFIG,
    _canonic_scope,
    _check_bgzf_end,
    _check_concat,
    _check_flag,
    _check_intervals_strand,
    _check_memory,
    _check_result_size,
    _check_strand_column,
    _checkroot,
    _chrom_names,
    _config_limit,
    _config_no_mt,
    _df2pymisha,
    _import_batches,
    _import_fields,
    _import_text,
    _no_max_data_size,
    _numpy,
    _object_chroms,
    _pandas,
    _preprocess_intervals_iterator,
    _progress_context,
    _pymisha,
    _pymisha2df,
    _refuse_dataset_order,
    _refuse_unsupported_2d_iterator,
    _remap_interval_ids,
    _sort_by_chrom,
    _str2strand_values,
    _verify_iterator_dim,
    _with_canonical_chroms,
)

_logger = get_logger(__name__)

_CHROM_COLS_2D = ("chrom1", "chrom2")


def _python_scalar(value: Any) -> Any:
    """A numpy scalar (or an array of no dimensions) as the Python number, string or bool it holds,
    so that it is taken wherever that is; anything else as it is."""
    return value.item() if isinstance(value, _numpy.generic) or (
        isinstance(value, _numpy.ndarray) and value.ndim == 0) else value


def _python_iterator(iterator: Any) -> Any:
    """An iterator argument, its numbers as _python_scalar's."""
    if type(iterator) in (tuple, list):
        return type(iterator)(_python_scalar(x) for x in iterator)
    return _python_scalar(iterator)


def _normalize_chroms(chroms: Any) -> Any:
    chroms = _python_scalar(chroms)
    if chroms is None:
        return chroms
    if isinstance(chroms, (str, int)):
        chroms = [chroms]
    return list(_pymisha.pm_normalize_chroms(list(chroms)))


def gchrom_names(labels: Any, unknown: str = "raise") -> list[str | None]:
    """
    Return the database's names for chromosome labels, resolving aliases.

    Parameters
    ----------
    labels : sequence of str or int
        Chromosome names or aliases of them, such as ``"1"`` for ``"chr1"``.
        A whole number is read as its decimal string, as :func:`gintervals`
        reads it.
    unknown : {"raise", "none"}, default "raise"
        What a label that is neither a chromosome nor an alias gives: an
        error that names it, or ``None`` in its place.

    Returns
    -------
    list
        One name per label, in the order of *labels*, duplicates kept.

    Raises
    ------
    ValueError
        *labels* is a string or not a sequence, or *unknown* is neither
        ``"raise"`` nor ``"none"``.
    pymisha.error
        No database is open, a label is not a string or a whole number, or, with
        ``unknown="raise"``, a label is unknown. ``unknown="none"`` hides
        only unknown labels.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gchrom_names(["chr1", "1", "X"])
    ['chr1', 'chr1', 'chrX']
    >>> pm.gchrom_names(["chr1", "chrM"], unknown="none")
    ['chr1', None]
    """
    if unknown not in ("raise", "none"):
        raise ValueError(f"gchrom_names: unknown must be 'raise' or 'none', got {unknown!r}")
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Iterable):
        raise ValueError("gchrom_names: labels must be a sequence of chromosome names, "
                         f"got {type(labels).__name__}")
    return list(_pymisha.pm_normalize_chroms(list(labels), unknown == "none"))


def _normalized_chrom_column(values: Any, col: str = "chrom") -> Any:
    """The database's names for the chromosomes of a chrom column (``_chrom_names``, then
    ``_normalize_chroms``), as the column that a list of them makes when it is assigned to a
    DataFrame. Each distinct name is resolved once, in the order the names appear, so the
    error for an unknown chromosome names the first one in the column."""
    names, codes = _normalized_chrom_codes(values, col)
    if len(codes) == 0:
        return _pandas.Series([], dtype=object).array
    return _shared._names_column(names, codes)


def _normalized_name_column(names: pd.Series) -> Any:
    """``_normalize_chroms(names.tolist())`` for a column of strings, as the column that list
    makes in a DataFrame; each distinct name is resolved once, in the order they appear."""
    codes, uniques = _pandas.factorize(names)
    if len(codes) == 0 or codes.min() < 0:
        return _normalize_chroms(names.tolist())
    return _shared._names_column(_normalize_chroms(uniques.tolist()), codes)


def _normalized_chrom_codes(values: Any, col: str = "chrom") -> tuple[list[str], Any]:
    """The database's names for the distinct chromosomes of a chrom column, in the order
    they appear in it, and for each row the position of its chromosome's name among them
    (see ``_normalized_chrom_column``)."""
    codes, uniques = _pandas.factorize(_chrom_names(values, col))
    return _normalize_chroms(uniques.tolist()), codes


def _resolve_intervals(intervals: pd.DataFrame | str) -> pd.DataFrame:
    """Transparently load a named interval set, or a track's geometry, by name.

    R parity: `gintervals.intersect` / `.diff` / `.union` accept a *track* name
    as well as an interval-set name; a name that is neither is an error, as R's
    ``.gintervals.load_ext`` gives it.
    """
    if isinstance(intervals, str):
        if gintervals_exists(intervals):
            return gintervals_load(intervals)
        from .tracks import gtrack_exists
        if gtrack_exists(intervals):
            return gintervals_load(intervals)
        raise ValueError(_shared._with_unlisted_hint(f"Intervals set '{intervals}' does not exist", intervals))
    return intervals


def gintervals_all() -> pd.DataFrame:
    """
    Return all chromosome intervals (ALLGENOME).

    Returns a DataFrame with one row per chromosome, covering the full
    extent of each chromosome in the current genome database as defined
    by ``chrom_sizes.txt``.

    Returns
    -------
    DataFrame
        Intervals with columns: chrom, start, end.

    See Also
    --------
    gintervals : Create a custom set of 1D intervals.
    gintervals_2d_all : Return 2D intervals covering the whole genome.
    gintervals_from_tuples : Create intervals from a list of tuples.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_all()  # doctest: +SKIP
    """
    _checkroot()
    result = _pymisha.pm_intervals_all()
    return _pymisha2df(result)


def _intervset_path(intervals_set: str) -> Path:
    if _interv_file(intervals_set) is None:
        raise ValueError(f"Intervals set '{intervals_set}' does not exist")
    return _intervals_dir(intervals_set)


def _refuse_subdir_order(set_name: str, interv_path: Path) -> None:
    """In a subdirectory (gdir_cd), an interval set is written in the indexed format only in a
    loaded database that uses the session's chrom ids, not in one reached through a link or a
    dataset of unknown order (R's gintervals.convert_to_indexed)."""
    from . import _shared

    if _shared._gwd_is_subdir() and not _shared._same_order(_shared._path_db(interv_path)):
        raise ValueError(
            f"Interval set {set_name} is in a database that may number the chromosomes differently "
            "from this session; convert it with gsetroot() on that database."
        )


def _intervals_dir(intervals_set: str, db: str | None = None) -> Path:
    """R misha's ``.intervals_dir``: the ``.interv`` path of an interval set in database db
    (default: the one it is found in), by a name relative to the database's tracks/, or to
    the working directory when that is a subdirectory of it (gdir_cd). A name not found is
    under the working directory."""
    from . import _shared

    validate_dotted_name(intervals_set, "intervals set name")  # an absolute path would escape the DB
    if db is None and not _shared._gwd_is_subdir():
        db = gintervals_dataset(intervals_set)
    return Path(_shared._names_dir(db)) / f"{intervals_set.replace('.', '/')}.interv"


def _interv_file(intervals_set: str) -> Path | None:
    """The file or directory of an interval set (``.interv`` or ``.interv2d``), None if it
    does not exist."""
    from . import _shared

    try:
        validate_dotted_name(intervals_set, "intervals set name")
    except ValueError:
        return None  # e.g. an absolute path, which would escape the DB
    if _shared._gwd_is_subdir():
        base = Path(_shared._names_dir())
    else:
        root = gintervals_dataset(intervals_set)
        if root is None:
            return None
        base = Path(root) / "tracks"
    found = _find_set_file([base], intervals_set)
    return None if found is None else found[1]


def _find_set_file(bases: list[Path], intervals_set: str) -> tuple[Path, Path] | None:
    """The first of the directories *bases* that holds an interval set and the set's file or
    directory in it, None if there is none.

    A set of the session's list that is not found is looked for again, for up to 20 ms: on NFS,
    while processes of two hosts replace its file (gintervals_update), there is none for a
    millisecond or so, and a client keeps the answer that there is none for up to half a minute.
    Opening the directory makes it ask the server."""
    path_part = intervals_set.replace(".", "/")
    paths = [(base, base / f"{path_part}{suffix}") for base in bases for suffix in (".interv", ".interv2d")]
    for base, p in paths:
        if _stat_file(p) is not None:
            return base, p
    if intervals_set in _pymisha.pm_interv_names():
        for _ in range(10):
            time.sleep(0.002)
            for base, p in paths:
                with contextlib.suppress(OSError):
                    os.close(os.open(p.parent, os.O_RDONLY))
                if _stat_file(p) is not None:
                    return base, p
    return None


def _decode_r_obj_to_bytes(obj_path: str | Path) -> pd.DataFrame:
    """Decode a single R-serialized object on disk into a DataFrame.

    Used to read legacy bigset chromosome shards. Native reader (no R
    or pyreadr at runtime).
    """
    from ._r_serialize import read as _r_read

    obj = _r_read(obj_path)
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, dict):
        # Some shards are wrapped in a single-element dict
        first = next(iter(obj.values()))
        if isinstance(first, pd.DataFrame):
            return first
    raise ValueError(
        f"expected a data.frame in {obj_path}, got {type(obj).__name__}"
    )


def _decode_intervals_meta(meta_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Decode a legacy bigset ``.meta`` file (an R-serialized
    ``list(stats=..., zeroline=...)``) into two DataFrames.

    Uses :mod:`pymisha._r_serialize` so no Rscript dependency is needed
    at runtime.
    """
    from ._r_serialize import read as _r_read

    obj = _r_read(meta_path)
    if not isinstance(obj, dict) or "stats" not in obj or "zeroline" not in obj:
        raise ValueError(
            f"{meta_path}: expected an R-serialized list with 'stats' and "
            f"'zeroline' entries, got {type(obj).__name__}"
        )
    stats = obj["stats"]
    zeroline = obj["zeroline"]
    if not isinstance(stats, pd.DataFrame) or not isinstance(zeroline, pd.DataFrame):
        raise ValueError(
            f"{meta_path}: 'stats' and 'zeroline' must be data.frames; got "
            f"{type(stats).__name__} / {type(zeroline).__name__}"
        )
    return stats, zeroline


def _intervset_is_bigset(intervals_set: str) -> bool:
    path = _intervset_path(intervals_set)
    return path.exists() and path.is_dir()


def _intervset_is_indexed(path: Path, allow_updates: bool = True) -> bool:
    idx_1d = path / "intervals.idx"
    idx_2d = path / "intervals2d.idx"
    if not idx_1d.exists() and not idx_2d.exists():
        return False
    if not allow_updates:
        return True
    # (hidden files are not data, as for R's list.files(): .meta, the set's attributes and their lock)
    files = {p.name for p in path.iterdir() if not p.name.startswith(".")}
    reserved = {
        "intervals.idx",
        "intervals.dat",
        "intervals2d.idx",
        "intervals2d.dat",
    }
    return len(files - reserved) == 0


def _intervset_index_paths(path: Path) -> dict[str, Path]:
    return {
        "idx1d": path / "intervals.idx",
        "dat1d": path / "intervals.dat",
        "idx2d": path / "intervals2d.idx",
        "dat2d": path / "intervals2d.dat",
    }


def _load_index_entries_1d(idx_path: Path) -> list[tuple[int, int, int]]:
    with open(idx_path, "rb") as fh:
        header = fh.read(36)
        if len(header) != 36:
            raise ValueError("Invalid intervals.idx header")
        magic, version, num_entries, flags, checksum, reserved = struct.unpack(
            "<8sIIQQI", header
        )
        if magic != b"MISHAI1D":
            raise ValueError("Invalid intervals.idx magic")
        if version != 1:
            raise ValueError(f"Unsupported intervals.idx version {version}")
        if num_entries > 20000000:
            raise ValueError("Invalid intervals.idx entry count")
        if (flags & 0x01) == 0:
            raise ValueError("Unsupported intervals.idx endianness")
        entries = []
        crc = _crc64_init()
        for _ in range(num_entries):
            entry_bytes = fh.read(24)
            if len(entry_bytes) != 24:
                raise ValueError("Truncated intervals.idx entry table")
            chrom_id, offset, length, _reserved = struct.unpack("<IQQI", entry_bytes)
            entries.append((chrom_id, offset, length))
            crc = _crc64_incremental(crc, entry_bytes[:4])
            crc = _crc64_incremental(crc, entry_bytes[4:12])
            crc = _crc64_incremental(crc, entry_bytes[12:20])
        crc = _crc64_finalize(crc)
        if crc != checksum:
            raise ValueError("intervals.idx checksum mismatch")
    return entries


def _load_index_entries_2d(idx_path: Path) -> list[tuple[int, int, int, int]]:
    with open(idx_path, "rb") as fh:
        header = fh.read(40)
        if len(header) != 40:
            raise ValueError("Invalid intervals2d.idx header")
        magic, version, num_entries, flags, checksum, reserved = struct.unpack(
            "<8sIIQQQ", header
        )
        if magic != b"MISHAI2D":
            raise ValueError("Invalid intervals2d.idx magic")
        if version != 1:
            raise ValueError(f"Unsupported intervals2d.idx version {version}")
        if (flags & 0x01) == 0:
            raise ValueError("Unsupported intervals2d.idx endianness")
        entries = []
        crc = _crc64_init()
        for _ in range(num_entries):
            entry_bytes = fh.read(28)
            if len(entry_bytes) != 28:
                raise ValueError("Truncated intervals2d.idx entry table")
            chrom1_id, chrom2_id, offset, length, _reserved = struct.unpack(
                "<IIQQI", entry_bytes
            )
            entries.append((chrom1_id, chrom2_id, offset, length))
            crc = _crc64_incremental(crc, entry_bytes[:4])
            crc = _crc64_incremental(crc, entry_bytes[4:8])
            crc = _crc64_incremental(crc, entry_bytes[8:16])
            crc = _crc64_incremental(crc, entry_bytes[16:24])
        crc = _crc64_finalize(crc)
        if crc != checksum:
            raise ValueError("intervals2d.idx checksum mismatch")
    return entries


_STRAND_CHAR_MAP = {
    "+": 1,
    "-": -1,
    ".": 0,
    "*": 0,
    "": 0,
}


def _normalize_strand_value(value: Any) -> int:
    """Normalize a single strand value to ``-1``, ``0``, or ``1``.

    Accepts numeric ``-1``/``0``/``1`` and the BED-style character
    encodings ``"+"``/``"-"``/``"."``/``"*"``/``""``. Anything else
    raises ``ValueError``.
    """
    if isinstance(value, bool):
        raise ValueError(f"Invalid strand value {value!r}")
    if isinstance(value, (int, _numpy.integer)):
        if value in (-1, 0, 1):
            return int(value)
        raise ValueError(f"Invalid strand value {value!r}: must be -1, 0, or 1")
    if isinstance(value, float) and not _numpy.isnan(value):
        ivalue = int(value)
        if float(ivalue) == value and ivalue in (-1, 0, 1):
            return ivalue
        raise ValueError(f"Invalid strand value {value!r}: must be -1, 0, or 1")
    if isinstance(value, str):
        if value in _STRAND_CHAR_MAP:
            return _STRAND_CHAR_MAP[value]
        # Allow numeric strings like "1", "-1", "0".
        try:
            ivalue = int(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid strand value {value!r}: expected '+'/'-'/'.'"
                f"/'*'/'' or -1/0/1"
            ) from exc
        if ivalue in (-1, 0, 1):
            return ivalue
        raise ValueError(f"Invalid strand value {value!r}: must be -1, 0, or 1")
    raise ValueError(f"Invalid strand value {value!r}")


def _normalize_strand_column(values: Any) -> list[int]:
    """Normalize a sequence of strand values to numeric -1/0/1.

    Accepts a list/Series/array of mixed input (numeric, strings,
    pandas Categorical). Returns a list of ``int``.
    """
    if isinstance(values, _pandas.Series):
        if isinstance(values.dtype, _pandas.CategoricalDtype):
            values = values.astype(object)
        values = values.tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    else:
        values = list(values)
    if len(values) >= _VECTORIZE_MIN_INTERVALS and all(type(v) is str for v in values):
        # each distinct label once, in the order the labels appear (an invalid one is an
        # error that shows the first of them)
        codes, uniques = _pandas.factorize(_numpy.array(values, dtype=object))
        strands = _numpy.array([_normalize_strand_value(v) for v in uniques.tolist()], dtype=_numpy.int64)
        return cast("list[int]", strands[codes].tolist())
    return [_normalize_strand_value(v) for v in values]


def gintervals(
    chroms: str | int | list[Any],
    starts: int | list[int] = 0,
    ends: int | list[int] = -1,
    strand: int | str | list[int | str] | None = None,
) -> pd.DataFrame:
    """
    Create a 1D intervals DataFrame.

    Constructs an intervals DataFrame from parallel arrays of chromosome
    names, start coordinates, and end coordinates. Scalar arguments are
    broadcast to match the longest array.

    Parameters
    ----------
    chroms : str, int, or list
        Chromosome names. Can be strings like ``"chr1"`` or integers like ``1``.
    starts : int or list of int, default 0
        Start coordinates (0-based, inclusive).
    ends : int or list of int, default -1
        End coordinates (0-based, exclusive). ``-1`` means full chromosome
        length.
    strand : int, str, or list, optional
        Strand information. Accepts numeric ``-1``/``0``/``1`` or the
        BED-style characters ``"+"``/``"-"``/``"."``/``"*"``/``""``
        (``"."``/``"*"``/``""`` map to ``0``). Output is always numeric.

    Returns
    -------
    DataFrame
        Sorted intervals with columns: chrom, start, end (and optionally
        strand). The sort order is not the argument order: beware of
        keeping per-interval data in a separate parallel array across a
        ``gintervals()`` call, since the rows are reordered and the array
        is not. Put such data in a column of the returned DataFrame
        instead.

    See Also
    --------
    gintervals_all : Return full-chromosome intervals for every chromosome.
    gintervals_2d : Create 2D intervals.
    gintervals_from_tuples : Create intervals from a list of tuples.
    gintervals_from_strings : Create intervals from region strings.
    gintervals_from_bed : Create intervals from a BED file.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    The following calls produce equivalent results:

    >>> pm.gintervals(1)  # doctest: +SKIP
    >>> pm.gintervals("1")  # doctest: +SKIP
    >>> pm.gintervals("chrX")  # doctest: +SKIP

    Specify start coordinates:

    >>> pm.gintervals(1, 1000)  # doctest: +SKIP

    Multiple intervals with broadcast:

    >>> pm.gintervals(["chr2", "chrX"], 10, [3000, 5000])  # doctest: +SKIP
    """
    result_chroms, result_starts, result_ends = _make_1d_intervals(chroms, starts, ends)

    result_strands = None
    if strand is not None:
        strand = _python_scalar(strand)
        if isinstance(strand, (int, str)):
            strand = [strand]
        strand = list(strand)
        n = len(result_chroms)
        if len(strand) == 1:
            strand = strand * n
        if len(strand) != n:
            raise ValueError("strand must have the same length as other arguments")

        result_strands = _normalize_strand_column(strand)

    df = _pandas.DataFrame({
        'chrom': result_chroms,
        'start': result_starts,
        'end': result_ends
    })

    if result_strands is not None:
        df['strand'] = result_strands

    return _sort_by_chrom(df, ['chrom', 'start'])


# From this many intervals gintervals() and gintervals_2d() check them as arrays
_VECTORIZE_MIN_INTERVALS = 256


def _interval_error(chrom: str, start: int, end: int, chrom_sizes: dict[str, int]) -> ValueError | None:
    """What is wrong with an interval of _make_1d_intervals (end is -1 for the chromosome's
    size), if something is."""
    if chrom not in chrom_sizes:
        return ValueError(f"Unknown chromosome: {chrom}")
    chrom_size = chrom_sizes[chrom]
    if end == -1:
        end = chrom_size
    if start < 0:
        return ValueError(f"Invalid interval ({chrom}, {start}, {end}): start must be >= 0")
    if start >= end:
        return ValueError(f"Invalid interval ({chrom}, {start}, {end}): start must be < end")
    if end > chrom_size:
        return ValueError(f"Invalid interval ({chrom}, {start}, {end}): end exceeds chromosome size ({chrom_size})")
    return None


def _make_1d_intervals_arrays(
    chroms: list[Any],
    starts: Any,
    ends: Any,
    n: int,
) -> tuple[Any, Any, Any] | None:
    """_make_1d_intervals for many intervals with chromosome names that are all strings and
    coordinates that fit 64-bit integers: the same columns as arrays, and the same error for
    the first invalid interval. None when the arguments are not of that kind."""
    if not all(type(c) is str for c in chroms):
        return None
    try:
        start_arr = _numpy.asarray(starts, dtype=_numpy.int64)
        end_arr = _numpy.asarray(ends, dtype=_numpy.int64)
    except (OverflowError, TypeError, ValueError):
        return None
    if start_arr.ndim != 1 or end_arr.ndim != 1:
        return None

    codes, uniques = _pandas.factorize(_numpy.array(chroms, dtype=object))
    # each distinct name once, in the order the names appear: an unknown one is an error
    # that names the first of them
    names = _normalize_chroms(uniques.tolist())
    chrom_sizes = _chrom_sizes_exact()
    if n != len(codes):
        codes = _numpy.tile(codes, n // len(codes))
    if n != len(start_arr):
        start_arr = _numpy.tile(start_arr, n // len(start_arr))
    if n != len(end_arr):
        end_arr = _numpy.tile(end_arr, n // len(end_arr))

    known = _numpy.fromiter((c in chrom_sizes for c in names), dtype=bool, count=len(names))
    sizes = _numpy.fromiter((chrom_sizes.get(c, 0) for c in names), dtype=_numpy.int64, count=len(names))[codes]
    end_arr = _numpy.where(end_arr == -1, sizes, end_arr)
    bad = ~known[codes] | (start_arr < 0) | (start_arr >= end_arr) | (end_arr > sizes)
    if bad.any():
        i = int(_numpy.argmax(bad))
        err = _interval_error(names[codes[i]], int(start_arr[i]), int(end_arr[i]), chrom_sizes)
        assert err is not None
        raise err
    return _shared._names_column(names, codes), start_arr, end_arr


def _make_1d_intervals(
    chroms: Any,
    starts: Any,
    ends: Any,
) -> tuple[Any, Any, Any]:
    """Shared helper: validate and expand 1D interval args, return the columns (lists, or
    arrays that make the same columns)."""
    _checkroot()

    chroms, starts, ends = _python_scalar(chroms), _python_scalar(starts), _python_scalar(ends)
    if isinstance(chroms, (str, int)):
        chroms = [chroms]
    if isinstance(starts, (int, float)):
        starts = [starts]
    if isinstance(ends, (int, float)):
        ends = [ends]

    # (a Series gives the same values as a list or an array, without boxing each one)
    chroms = chroms.tolist() if isinstance(chroms, _pandas.Series) else list(chroms)
    if isinstance(starts, _pandas.Series) and isinstance(starts.dtype, _numpy.dtype):
        starts = starts.to_numpy()
    if isinstance(ends, _pandas.Series) and isinstance(ends.dtype, _numpy.dtype):
        ends = ends.to_numpy()
    int_arrays = all(
        isinstance(v, _numpy.ndarray) and v.ndim == 1
        and (v.dtype.kind == "i" or (v.dtype.kind == "u" and v.dtype.itemsize < 8))
        for v in (starts, ends)
    )
    if not int_arrays:
        starts = [int(s) for s in starts]
        ends = [int(e) for e in ends]

    n = max(len(chroms), len(starts), len(ends))

    # Recycle each argument to the common length, as R does (a shorter vector is
    # repeated when its length divides the longest).
    for vec in (chroms, starts, ends):
        if len(vec) != n and not (len(vec) and n % len(vec) == 0):
            raise ValueError("chroms, starts, and ends must have the same length")

    if n >= _VECTORIZE_MIN_INTERVALS:
        columns = _make_1d_intervals_arrays(chroms, starts, ends, n)
        if columns is not None:
            return columns
    if int_arrays:
        starts = [int(s) for s in starts]
        ends = [int(e) for e in ends]

    def _recycle(vec: list) -> list:
        return vec if len(vec) == n else vec * (n // len(vec))

    chroms = _recycle(chroms)
    starts = _recycle(starts)
    ends = _recycle(ends)

    chroms = _normalize_chroms(chroms)
    chrom_sizes = _chrom_sizes_exact()

    result_ends = []
    for i in range(n):
        chrom = chroms[i]
        end = ends[i]
        err = _interval_error(chrom, starts[i], end, chrom_sizes)
        if err is not None:
            raise err
        result_ends.append(chrom_sizes[chrom] if end == -1 else end)

    return chroms, starts, result_ends


def gintervals_2d(
    chroms1: str | int | list[Any],
    starts1: int | list[int] = 0,
    ends1: int | list[int] = -1,
    chroms2: str | int | list[Any] | None = None,
    starts2: int | list[int] = 0,
    ends2: int | list[int] = -1,
) -> pd.DataFrame:
    """
    Create a set of 2D genomic intervals.

    Parameters
    ----------
    chroms1 : str, int, or list
        Chromosome name(s) for first dimension.
    starts1 : int or list, default 0
        Start coordinate(s) for first dimension.
    ends1 : int or list, default -1
        End coordinate(s) for first dimension. -1 means full chromosome length.
    chroms2 : str, int, list, or None
        Chromosome name(s) for second dimension. Defaults to chroms1.
    starts2 : int or list, default 0
        Start coordinate(s) for second dimension.
    ends2 : int or list, default -1
        End coordinate(s) for second dimension. -1 means full chromosome length.

    Returns
    -------
    DataFrame
        2D intervals with columns: chrom1, start1, end1, chrom2, start2, end2,
        sorted by chromosome pair (as R misha); within a pair the intervals keep
        the order given.

    See Also
    --------
    gintervals : Create 1D intervals.
    gintervals_2d_all : Return 2D intervals covering the whole genome.
    gintervals_2d_band_intersect : Intersect 2D intervals with a diagonal band.
    gintervals_force_range : Clamp intervals to chromosome boundaries.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    The following calls produce equivalent results:

    >>> pm.gintervals_2d(1)  # doctest: +SKIP
    >>> pm.gintervals_2d("1")  # doctest: +SKIP
    >>> pm.gintervals_2d("chrX")  # doctest: +SKIP

    Explicit coordinates on both dimensions:

    >>> pm.gintervals_2d(1, 1000, 2000, "chrX", 400, 800)  # doctest: +SKIP

    Multiple intervals with broadcast:

    >>> pm.gintervals_2d(["chr2", "chrX"], 10, [3000, 5000], 1)  # doctest: +SKIP
    """
    if chroms2 is None:
        chroms2 = chroms1

    c1, s1, e1 = _make_1d_intervals(chroms1, starts1, ends1)
    c2, s2, e2 = _make_1d_intervals(chroms2, starts2, ends2)

    # R parity: ``gintervals.2d`` builds the result with a ``data.frame(...)`` of
    # both sides, which recycles a length-1 side against a length-N side. The
    # common case is ``gintervals.2d(c, s, e)`` with no axis2 args -- chroms2
    # defaults to chroms1 (length N), starts2/ends2 are scalars (length 1, =>
    # the per-row chrom's full extent), and the result is N rows of
    # ``(c[i], s[i], e[i]) x (c[i], 0, chrom_size[c[i]])``. Mirror that here:
    # broadcast a length-1 axis against a longer axis. (We only broadcast the
    # 1<->N case to keep accidental length-mismatches loud.)
    if len(c1) == 1 and len(c2) > 1:
        c1 = c1 * len(c2)
        s1 = s1 * len(c2)
        e1 = e1 * len(c2)
    elif len(c2) == 1 and len(c1) > 1:
        c2 = c2 * len(c1)
        s2 = s2 * len(c1)
        e2 = e2 * len(c1)

    if len(c1) != len(c2):
        raise ValueError("chroms1 and chroms2 must produce the same number of intervals")

    df = _pandas.DataFrame({
        'chrom1': c1, 'start1': s1, 'end1': e1,
        'chrom2': c2, 'start2': s2, 'end2': e2,
    })

    # As R (gintervsort): sorted by chromosome pair only, as R's std::sort orders them; within a
    # pair the intervals keep their order
    cids = [_chrom_ids(df[c]) for c in ("chrom1", "chrom2")]
    order = _numpy.asarray(_pymisha.pm_r_2d_sort_order(cids[0], cids[1]), dtype=_numpy.int64)
    return df.iloc[order].reset_index(drop=True)


def _chrom_ids(names: pd.Series) -> Any:
    """The chrom id of each name of a column of chromosome names (-1 for a name the database
    does not have), as ``pm_chrom_ids`` of the list of them: each distinct name is looked up
    once when the column is long."""
    if len(names) >= _VECTORIZE_MIN_INTERVALS:
        codes, uniques = _pandas.factorize(names)
        if codes.min() >= 0:
            return _numpy.asarray(_pymisha.pm_chrom_ids(uniques.tolist()), dtype=_numpy.int64)[codes]
    return _numpy.asarray(_pymisha.pm_chrom_ids(list(names)), dtype=_numpy.int64)


def gintervals_2d_all(mode: str | None = None) -> pd.DataFrame:
    """
    Return 2D intervals covering the whole genome.

    As R misha's ``gintervals.2d.all()``: one 2D interval per ordered pair
    of chromosomes, each covering both chromosomes in full, ordered by
    ``chrom1`` and then by ``chrom2``, both in the order of
    :func:`gintervals_all`.

    On a genome with more than ``CONFIG["multicontig_2d_threshold"]``
    chromosomes (100 by default, R's ``gmulticontig.2d.threshold``) R
    returns the pairs of ``CONFIG["multicontig_2d_mode"]`` (R's
    ``gmulticontig.2d.mode``), and, when it is not set, only the
    intra-chromosomal pairs, with a warning; so does the default here.

    Parameters
    ----------
    mode : {None, "full", "diagonal"}, default None
        ``None`` returns what R returns, as described above. ``"full"``
        returns all pairs whatever the number of chromosomes, with a warning
        above the threshold, as R does under
        ``options(gmulticontig.2d.mode = "full")``. ``"diagonal"`` returns
        only the intra-chromosomal pairs (``chrom1 == chrom2``).

    Returns
    -------
    DataFrame
        2D intervals with columns: chrom1, start1, end1, chrom2, start2, end2.

    See Also
    --------
    gintervals_2d : Create a custom set of 2D intervals.
    gintervals_all : Return 1D intervals covering the whole genome.
    gintervals_2d_band_intersect : Intersect 2D intervals with a diagonal band.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    All chromosome pairs:

    >>> pm.gintervals_2d_all()  # doctest: +SKIP

    Intra-chromosomal pairs only:

    >>> pm.gintervals_2d_all(mode="diagonal")  # doctest: +SKIP
    """
    _checkroot()

    if mode not in (None, "diagonal", "full"):
        raise ValueError(f"Unknown mode: {mode}. Must be None, 'diagonal' or 'full'")

    intervals = gintervals_all()
    n = len(intervals)
    threshold = int(cast("int", CONFIG.get("multicontig_2d_threshold", 100)))
    if mode is None:
        mode_set = _multicontig_2d_mode()
        if n <= threshold:
            mode = "full"
        else:
            mode = mode_set or "diagonal"
            if CONFIG.get("multicontig_2d_mode") is None:
                warnings.warn(
                    f"The database has more than CONFIG['multicontig_2d_threshold'] ({threshold}) contigs: "
                    "gintervals_2d_all() returns the cis chromosome pairs only. Set "
                    "CONFIG['multicontig_2d_mode'] = \"full\" for all chromosome pairs.",
                    stacklevel=2,
                )
    if mode == "full" and n > threshold:
        warnings.warn(
            f"Generating full 2D genome with {n} contigs ({n * n} pairs). "
            "This may take time and use significant memory.",
            stacklevel=2,
        )
    return _gintervals_2d_all(mode, intervals)


# The error of a 2D computation over the whole-genome 2D scope, which is not built by default
# above CONFIG["multicontig_2d_threshold"] contigs (R's DEFERRED_2D_SCOPE_MSG)
_DEFERRED_2D_SCOPE_MSG = (
    "The whole-genome 2D scope of a database with more than CONFIG['multicontig_2d_threshold'] contigs is not "
    "built by default, and a 2D computation over it would miss the trans chromosome pairs. Set "
    "CONFIG['multicontig_2d_mode'] = \"full\" for all chromosome pairs, CONFIG['multicontig_2d_mode'] = "
    "\"diagonal\" for the cis pairs only, or give the 2D intervals explicitly."
)


def _multicontig_2d_mode() -> str | None:
    """CONFIG["multicontig_2d_mode"], checked: "full", "diagonal" or None (unset)."""
    mode = CONFIG.get("multicontig_2d_mode")
    if mode is not None and mode not in ("diagonal", "full"):
        raise ValueError(f"Unknown 2D generation mode: {mode}. CONFIG['multicontig_2d_mode'] must be 'diagonal' "
                         "or 'full', or None")
    return cast("str | None", mode)


def _whole_genome_2d(cis: bool = False) -> pd.DataFrame:
    """The whole-genome 2D scope of a 2D computation given no intervals (R's
    ``.misha$ALLGENOME``): every chromosome pair. Above CONFIG["multicontig_2d_threshold"]
    contigs it is built in CONFIG["multicontig_2d_mode"], and without that it is an error
    (R's ``.gintervals.2d.whole_genome``): its cis pairs alone would miss the trans ones.
    With cis, only its cis pairs, for a caller that uses no others."""
    intervals = gintervals_all()
    mode = "full"
    mode_set = _multicontig_2d_mode()
    if len(intervals) > int(cast("int", CONFIG.get("multicontig_2d_threshold", 100))):
        if mode_set is None:
            raise ValueError(_DEFERRED_2D_SCOPE_MSG)
        mode = mode_set
    return _gintervals_2d_all("diagonal" if cis else mode, intervals)


def _gintervals_2d_all(mode: str, intervals: pd.DataFrame | None = None) -> pd.DataFrame:
    """The whole-genome 2D intervals of *mode* ("full" or "diagonal").

    For internal whole-genome 2D scopes: unlike :func:`gintervals_2d_all` it
    has no default that depends on the number of chromosomes and never warns.
    Rows follow R's order - ``chrom1`` then ``chrom2``, each in the order of
    *intervals* (:func:`gintervals_all` when None).
    """
    if intervals is None:
        _checkroot()
        intervals = gintervals_all()
    n = len(intervals)
    idx = _numpy.arange(n)
    if mode == "full":
        idx1, idx2 = _numpy.repeat(idx, n), _numpy.tile(idx, n)
    else:
        idx1 = idx2 = idx
    chrom = intervals["chrom"].to_numpy()
    start = intervals["start"].to_numpy()
    end = intervals["end"].to_numpy()
    return _pandas.DataFrame({
        "chrom1": chrom[idx1],
        "start1": start[idx1],
        "end1": end[idx1],
        "chrom2": chrom[idx2],
        "start2": start[idx2],
        "end2": end[idx2],
    })


def gintervals_2d_band_intersect(
    intervals: pd.DataFrame,
    band: tuple[int, int] | None,
    intervals_set_out: str | None = None,
) -> pd.DataFrame | None:
    """
    Intersect 2D intervals with a diagonal band.

    Each 2D interval is intersected with the band defined by two distances
    d1 and d2 from the main diagonal (where x == y). The band captures the
    region where d1 <= (start1 - start2) < d2. If the intersection is non-empty,
    the interval is shrunk to the minimal bounding rectangle of the intersection:
    the d2 diagonal is outside the band, so the box stops one base before it.

    Only cis (same-chromosome) intervals can intersect a band; trans intervals
    are removed.

    Parameters
    ----------
    intervals : DataFrame
        2D intervals with columns chrom1, start1, end1, chrom2, start2, end2.
    band : tuple of (int, int)
        Pair (d1, d2) defining the diagonal band. d1 must be < d2.
    intervals_set_out : str, optional
        If provided, save result as intervals set and return None.

    Returns
    -------
    DataFrame or None
        Intersected 2D intervals, or None if intervals_set_out is specified.

    See Also
    --------
    gintervals_2d : Create 2D intervals.
    gintervals_2d_all : Return 2D intervals covering the whole genome.
    gintervals_intersect : Intersect two 1D interval sets.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals_2d(1)
    >>> pm.gintervals_2d_band_intersect(intervs, (10000, 20000))  # doctest: +SKIP
    """
    np = _numpy

    _verify_2d_intervals(intervals)

    if band is None:
        raise ValueError("band cannot be None")
    from .extract import _validate_band

    band_t = _validate_band(band)
    assert band_t is not None
    d1, d2 = band_t

    if len(intervals) == 0:
        result = intervals.copy()
        if intervals_set_out is not None:
            gintervals_save(result, intervals_set_out)
            return None
        return result

    # Only cis intervals can intersect a band; by the database's names, as R's, so an alias
    # (1 for chr1) is its chromosome
    intervals = _with_canonical_chroms(intervals, _CHROM_COLS_2D)
    cis_mask = intervals['chrom1'] == intervals['chrom2']

    x1 = intervals['start1'].values.astype(np.int64)
    y1 = intervals['start2'].values.astype(np.int64)
    x2 = intervals['end1'].values.astype(np.int64)
    y2 = intervals['end2'].values.astype(np.int64)

    # Intersection test: x2 - y1 > d1 and x1 - y2 + 1 < d2
    intersects = (x2 - y1 > d1) & (x1 - y2 + 1 < d2)
    keep = cis_mask.values & intersects

    if not np.any(keep):
        result = intervals.iloc[:0].copy()
        if intervals_set_out is not None:
            gintervals_save(result, intervals_set_out)
            return None
        return result.reset_index(drop=True)

    result = intervals.loc[keep].copy()
    rx1 = result['start1'].values.astype(np.int64).copy()
    ry1 = result['start2'].values.astype(np.int64).copy()
    rx2 = result['end1'].values.astype(np.int64).copy()
    ry2 = result['end2'].values.astype(np.int64).copy()

    # Containment check: x1 - y2 + 1 >= d1 and x2 - y1 <= d2
    contained = (rx1 - ry2 + 1 >= d1) & (rx2 - ry1 <= d2)
    need_shrink = ~contained

    if np.any(need_shrink):
        sx1 = rx1[need_shrink]
        sy1 = ry1[need_shrink]
        sx2 = rx2[need_shrink]
        sy2 = ry2[need_shrink]

        # Mirror C++ DiagonalBand::shrink2intersected exactly: the band holds the points
        # with d1 <= x - y <= d2 - 1, so on the d2 side it stops one before the diagonal.
        delta1 = sx1 - sy1
        sx1 = np.where(delta1 < d1, sy1 + d1, sx1)
        sy1 = np.where(delta1 >= d2, sx1 - d2 + 1, sy1)

        delta2 = sx2 - sy2
        sy2 = np.where(delta2 < d1, sx2 - d1, sy2)
        sx2 = np.where(delta2 >= d2, sy2 + d2 - 1, sx2)

        rx1[need_shrink] = sx1
        ry1[need_shrink] = sy1
        rx2[need_shrink] = sx2
        ry2[need_shrink] = sy2

    result['start1'] = rx1
    result['start2'] = ry1
    result['end1'] = rx2
    result['end2'] = ry2
    result = result.reset_index(drop=True)

    if intervals_set_out is not None:
        gintervals_save(result, intervals_set_out)
        return None
    return result


def _sort_2d_intervals(df: pd.DataFrame) -> pd.DataFrame:
    """Sort 2D intervals by (chrom1, start1, chrom2, start2), a chromosome by its id, and
    reset index."""
    return _sort_by_chrom(df, ['chrom1', 'start1', 'chrom2', 'start2'])


def _validate_2d_intervals(intervals: pd.DataFrame, name: str = "intervals") -> None:
    """Validate that a DataFrame has the required 2D interval columns."""
    required = {'chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'}
    if not required.issubset(intervals.columns):
        missing = required - set(intervals.columns)
        raise ValueError(
            f"{name} is missing required 2D columns: {missing}"
        )


# Memoized (genome_root -> {chrom: size}) for _verify_2d_intervals's
# past-the-chromosome-boundary check. That check is on the hot path of a
# streaming extraction: giterator_intervals_2d dispatches _gextract_2d once
# per input interval, and _gextract_2d's multi-track loop re-validates once
# per required track, so a naive per-call gintervals_all() (a ~150us C++
# round trip, independent of contig count) turns a 10^4-10^5-row streaming
# job into seconds of pure validation overhead. The chrom set doesn't
# change while its root stays loaded, so caching against the active root
# and refetching only when the root itself changes is sufficient
# invalidation -- no track/interval-set mutation touches chrom_sizes.txt.
_chrom_sizes_cache: tuple[str | None, dict[str, int]] | None = None


_chrom_sizes_exact_cache: tuple[str | None, dict[str, int]] | None = None


def _chrom_sizes_exact() -> dict[str, int]:
    """The size of each chromosome of the active database by the database's name for it,
    memoized per root as ``_chrom_sizes_for_2d_verify``'s (which has the names without or with
    the "chr" prefix too)."""
    global _chrom_sizes_exact_cache
    root = _shared._GROOT
    if _chrom_sizes_exact_cache is not None and _chrom_sizes_exact_cache[0] == root:
        return _chrom_sizes_exact_cache[1]
    all_intervals = gintervals_all()
    sizes = dict(
        zip(
            all_intervals["chrom"].astype(str).tolist(),
            all_intervals["end"].astype(int).tolist(), strict=False,
        )
    )
    _chrom_sizes_exact_cache = (root, sizes)
    return sizes


def _clear_chrom_sizes_cache() -> None:
    """Drop the memoized chrom-size dict. Called on root transitions
    (gdb_init/gdb_reload/gdb_unload), matching how _clear_track_names_cache
    is wired in the same three places. Not called from every track/interval
    mutation (unlike the track-names cache) since chrom_sizes.txt is a
    genome-root-level file those mutations never touch -- doing so would
    undercut the whole point of memoizing this for a streaming job."""
    global _chrom_sizes_cache, _chrom_sizes_exact_cache
    _chrom_sizes_cache = None
    _chrom_sizes_exact_cache = None


def _chrom_sizes_for_2d_verify() -> dict[str, int] | None:
    """Chrom name -> size dict for the active genome root, memoized per root.

    Returns ``None`` when there is no active root (or the lookup otherwise
    fails), so the caller can skip the boundary check rather than erroring.
    """
    global _chrom_sizes_cache
    from . import _shared

    root = _shared._GROOT
    if _chrom_sizes_cache is not None and _chrom_sizes_cache[0] == root:
        return _chrom_sizes_cache[1]

    try:
        all_intervals = gintervals_all()
    except (_pymisha.error, RuntimeError, ValueError):
        # No database (gintervals_all -> _checkroot raises RuntimeError), or one
        # whose chromosome list cannot be read: the caller skips the boundary
        # check rather than erroring, as documented above.
        _logger.debug("no chromosome sizes available; skipping the 2D boundary check",
                      exc_info=True)
        return None

    sizes = dict(
        zip(
            all_intervals['chrom'].astype(str).tolist(),
            all_intervals['end'].astype(int).tolist(), strict=False,
        )
    )
    # a chromosome named without or with the "chr" prefix ("1" for chr1) too
    for name, size in list(sizes.items()):
        sizes.setdefault(name[3:] if name.startswith("chr") else f"chr{name}", size)
    _chrom_sizes_cache = (root, sizes)
    return sizes


def _add_alias_sizes(sizes: dict[str, int], names: Any) -> bool:
    """Add to *sizes* (of _chrom_sizes_for_2d_verify) each of *names* it lacks that the database
    resolves to one of its chromosomes (an alias of its chrom_aliases.tsv), with the size of that
    chromosome. True if one was added."""
    missing = [n for n in dict.fromkeys(str(n) for n in names) if n not in sizes]
    found = [n for n, i in zip(missing, _pymisha.pm_chrom_ids(missing), strict=True) if i >= 0] if missing else []
    if not found:
        return False
    for name, canonical in zip(found, _pymisha.pm_normalize_chroms(found), strict=True):
        sizes[name] = sizes[str(canonical)]
    return True


def _valid_coord(values: Any) -> Any:
    """Which coordinates (floats) can be one: not missing, not infinite and within the int64 range,
    as R misha's is_valid_coord (|v| < 9.2e18)."""
    with _numpy.errstate(invalid="ignore"):
        return _numpy.abs(values) < 9.2e18


def _verify_2d_intervals(intervals: pd.DataFrame) -> None:
    """Reject missing, infinite, negative, inverted (``start >= end``), and
    past-the-chromosome 2D interval coordinates.

    The 1D path validates coordinates in C++ (``verify_interval_coords`` in
    ``src/PMStubs.cpp``) and R misha validates 2D intervals via
    ``GInterval2D::verify`` (``misha/src/GInterval2D.h``); pymisha's C++
    never calls the 2D equivalent, so the raw-DataFrame 2D path validated
    nothing. This is the shared Python-level check for that path, worded to
    match both as closely as the two allow.

    The chromosome-boundary check is best-effort: it is skipped for chrom
    labels the active database does not resolve to a size, since
    ``gintervals_2d_intersect``/``_union``/``_band_intersect`` operate on
    rectangle frames without requiring a genome-registered chrom name.
    """
    if intervals is None:
        return
    if not all(c in intervals.columns for c in ("chrom1", "start1", "end1", "chrom2", "start2", "end2")):
        raise ValueError("Invalid format of intervals: column names do not match neither 1d nor 2d intervals")
    if len(intervals) == 0:
        return

    np = _numpy
    chrom1 = _chrom_names(intervals['chrom1'], 'chrom1').to_numpy()
    chrom2 = _chrom_names(intervals['chrom2'], 'chrom2').to_numpy()
    def _floats(col: str) -> Any:
        values = intervals[col]
        # a column of numbers needs no parsing (gextract of one small interval spent 0.4 ms in it)
        if isinstance(values.dtype, np.dtype) and values.dtype.kind in "iuf":
            return values.to_numpy(dtype='float64')
        return pd.to_numeric(values, errors='coerce').to_numpy(dtype='float64')

    start1, end1, start2, end2 = _floats('start1'), _floats('end1'), _floats('start2'), _floats('end2')

    def _coord(v: float) -> str:
        # Only called on valid values (the others are handled separately, below).
        return str(int(v))

    def _raise(i: int, msg: str) -> None:
        raise ValueError(
            f"Interval ({chrom1[i]}, {_coord(start1[i])}, {_coord(end1[i])}, "
            f"{chrom2[i]}, {_coord(start2[i])}, {_coord(end2[i])}): {msg}"
        )

    # a missing, infinite or out-of-range coordinate, as R's convert_rintervs (1-based index)
    bad_mask = ~(_valid_coord(start1) & _valid_coord(end1) & _valid_coord(start2) & _valid_coord(end2))
    if bad_mask.any():
        raise ValueError(f"Invalid format of interval at index {int(np.argmax(bad_mask)) + 1}")

    neg_mask = (start1 < 0) | (start2 < 0)
    if neg_mask.any():
        _raise(int(np.argmax(neg_mask)), "start coordinate must be greater or equal than zero")

    inverted_mask = (start1 >= end1) | (start2 >= end2)
    if inverted_mask.any():
        # The trailing hint mirrors R misha's 1D message (misha/src/GInterval.h):
        # an inverted or zero-width rectangle is most often a 1-based input that
        # was never converted. R's own 2D message omits it, and so does
        # pymisha's 1D one (which lives in C++); see docs/guides/parity.md.
        _raise(
            int(np.argmax(inverted_mask)),
            "start coordinate must be lesser than end coordinate. "
            "misha uses 0-based, half-open [start, end) coordinates; "
            "if your input is 1-based (GFF/GTF/VCF), subtract 1 from start.",
        )

    chrom_sizes = _chrom_sizes_for_2d_verify()
    if chrom_sizes is None:
        return  # No active genome root (or similar): skip the boundary check.

    # Plain dict.get, not pd.Series(...).map(...): profiling the streaming
    # path (giterator_intervals_2d, one _gextract_2d call per row) showed
    # Series.map() -- which round-trips through pandas' Arrow string
    # machinery on this dtype-backend default -- dominating this function's
    # cost even after the chrom-size dict itself was memoized.
    size1 = np.fromiter((chrom_sizes.get(c, np.nan) for c in chrom1), dtype='float64', count=len(chrom1))
    size2 = np.fromiter((chrom_sizes.get(c, np.nan) for c in chrom2), dtype='float64', count=len(chrom2))
    # a name of the database's chrom_aliases.tsv is looked up when first met
    unknown1, unknown2 = np.isnan(size1), np.isnan(size2)
    if ((unknown1.any() or unknown2.any())
            and _add_alias_sizes(chrom_sizes, [*chrom1[unknown1], *chrom2[unknown2]])):
        size1 = np.fromiter((chrom_sizes.get(c, np.nan) for c in chrom1), dtype='float64', count=len(chrom1))
        size2 = np.fromiter((chrom_sizes.get(c, np.nan) for c in chrom2), dtype='float64', count=len(chrom2))
    boundary_mask = (end1 > np.nan_to_num(size1, nan=np.inf)) | (end2 > np.nan_to_num(size2, nan=np.inf))
    if boundary_mask.any():
        _raise(int(np.argmax(boundary_mask)), "end coordinate exceeds chromosome boundaries")


def _intersect_2d_rects(
    a: pd.DataFrame, b: pd.DataFrame, *, return_b_index: bool = False
) -> pd.DataFrame | tuple[pd.DataFrame, Any]:
    """Clipped pairwise intersection of two 2D rectangle sets, scalably.

    Groups both sets by ``(chrom1, chrom2)``; for each shared chrom-pair builds
    an in-memory quadtree over the smaller side and queries it with each rect of
    the larger side, emitting the clipped (strict-overlap) intersection of every
    overlapping pair.  This mirrors R misha's quadtree-based ``gintervintersect``
    and avoids the ``O(n1*n2)`` broadcast that OOMs on the 10^5-rect 2D screens.

    Returns an *unsorted* DataFrame with columns ``chrom1, start1, end1,
    chrom2, start2, end2``.  Each overlapping ``(a, b)`` rectangle pair yields
    one row (same multiplicity as a brute-force broadcast).

    When ``return_b_index`` is True, also returns a parallel int64 array giving,
    for each output row, the 0-based positional index into ``b`` of the source
    rectangle (used to attribute each intersection back to its scope interval).
    """
    from ._quadtree import QuadTree

    np = _numpy
    cols = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
    if a is None or b is None or len(a) == 0 or len(b) == 0:
        empty = _pandas.DataFrame(columns=cols)
        return (empty, np.empty(0, dtype=np.int64)) if return_b_index else empty

    ga = a.groupby(["chrom1", "chrom2"], observed=True)
    gb = b.groupby(["chrom1", "chrom2"], observed=True)
    common = set(ga.groups.keys()) & set(gb.groups.keys())

    out_c1: list[Any] = []
    out_c2: list[Any] = []
    out_s1: list[Any] = []
    out_e1: list[Any] = []
    out_s2: list[Any] = []
    out_e2: list[Any] = []
    out_bidx: list[Any] = []

    for key in common:
        da = ga.get_group(key)
        db = gb.get_group(key)
        # Positions of this group's rows in the original `b` (get_group and
        # .indices share the original-row order, so they align element-wise).
        db_pos = gb.indices[key]
        # Build the tree over the smaller side; query with the larger side.
        b_is_tree = len(db) <= len(da)
        tree_df, query_df = (db, da) if b_is_tree else (da, db)

        ts1 = tree_df["start1"].to_numpy(np.int64)
        te1 = tree_df["end1"].to_numpy(np.int64)
        ts2 = tree_df["start2"].to_numpy(np.int64)
        te2 = tree_df["end2"].to_numpy(np.int64)
        qs1 = query_df["start1"].to_numpy(np.int64)
        qe1 = query_df["end1"].to_numpy(np.int64)
        qs2 = query_df["start2"].to_numpy(np.int64)
        qe2 = query_df["end2"].to_numpy(np.int64)

        bound1 = int(max(int(te1.max()), int(qe1.max()))) + 1
        bound2 = int(max(int(te2.max()), int(qe2.max()))) + 1

        qt = QuadTree(0, 0, bound1, bound2, is_points=False)
        for i in range(len(ts1)):
            qt.insert((int(ts1[i]), int(ts2[i]), int(te1[i]), int(te2[i]), 0.0))

        q_idx_list: list[int] = []
        o_idx_list: list[int] = []
        checked = 0
        for j in range(len(qs1)):
            cand = qt.query(int(qs1[j]), int(qs2[j]), int(qe1[j]), int(qe2[j]))
            if cand:
                q_idx_list.extend([j] * len(cand))
                o_idx_list.extend(cand)
                if len(o_idx_list) - checked >= 10_000:
                    # The pairs of overlapping rectangles, which can be more than the rectangles: measured
                    # 286 to 302 bytes each at 250,000 to 1M, of which these lists hold about 50
                    checked = len(o_idx_list)
                    _check_memory("gintervals_2d_intersect", len(out_c1) + checked, 250, "intervals")
        if not o_idx_list:
            continue

        qi = np.asarray(q_idx_list, dtype=np.int64)
        oi = np.asarray(o_idx_list, dtype=np.int64)
        ix1 = np.maximum(qs1[qi], ts1[oi])
        iy1 = np.maximum(qs2[qi], ts2[oi])
        ix2 = np.minimum(qe1[qi], te1[oi])
        iy2 = np.minimum(qe2[qi], te2[oi])
        # query() already guarantees strict overlap; the mask is a safety net.
        m = (ix1 < ix2) & (iy1 < iy2)
        if not np.any(m):
            continue
        c1, c2 = key
        n = int(m.sum())
        out_c1.extend([c1] * n)
        out_c2.extend([c2] * n)
        out_s1.append(ix1[m])
        out_e1.append(ix2[m])
        out_s2.append(iy1[m])
        out_e2.append(iy2[m])
        if return_b_index:
            # b's local row index for each pair = tree-object index when b is
            # the tree, else the query index.
            b_local = oi if b_is_tree else qi
            out_bidx.append(db_pos[b_local][m])

    if not out_c1:
        empty = _pandas.DataFrame(columns=cols)
        return (empty, np.empty(0, dtype=np.int64)) if return_b_index else empty
    result = _pandas.DataFrame({
        "chrom1": out_c1,
        "start1": np.concatenate(out_s1),
        "end1": np.concatenate(out_e1),
        "chrom2": out_c2,
        "start2": np.concatenate(out_s2),
        "end2": np.concatenate(out_e2),
    })
    if return_b_index:
        return result, np.concatenate(out_bidx).astype(np.int64)
    return result


def gintervals_2d_intersect(intervals1: pd.DataFrame | str, intervals2: pd.DataFrame | str) -> pd.DataFrame | None:
    """
    Compute the intersection of two 2D interval sets.

    Returns rectangles representing the overlapping regions between pairs
    of intervals from *intervals1* and *intervals2*. Each result rectangle
    is the pairwise intersection of one rectangle from each input set:

    - ``new_start1 = max(rect1.start1, rect2.start1)``
    - ``new_end1   = min(rect1.end1,   rect2.end1)``
    - ``new_start2 = max(rect1.start2, rect2.start2)``
    - ``new_end2   = min(rect1.end2,   rect2.end2)``

    An intersection rectangle is emitted only when
    ``new_start1 < new_end1`` **and** ``new_start2 < new_end2``.

    The result is not merged or made canonic: the union of two rectangles
    is not generally a rectangle, so overlapping output rectangles are left
    as they are (unlike the 1D :func:`gintervals_intersect`). Only
    rectangles on the same chromosome pair meet; other columns of the
    inputs are dropped.

    Parameters
    ----------
    intervals1 : DataFrame or str
        First set of 2D intervals (chrom1, start1, end1, chrom2, start2, end2),
        or the name of an intervals set.
    intervals2 : DataFrame or str
        Second set of 2D intervals (chrom1, start1, end1, chrom2, start2, end2),
        or the name of an intervals set.

    Returns
    -------
    DataFrame or None
        2D intervals representing pairwise intersections, sorted by
        (chrom1, start1, chrom2, start2), or ``None`` if no intersections
        exist.

    Raises
    ------
    ValueError
        If an argument is None, lacks a 2D interval column or holds an
        interval that is not valid.

    See Also
    --------
    gintervals_intersect : Intersection of two 1D interval sets.
    gintervals_2d_union : Union of two 2D interval sets.
    gintervals_2d_band_intersect : Intersect 2D intervals with a diagonal band.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> iv1 = pm.gintervals_2d("1", 0, 1000, "2", 0, 1000)
    >>> iv2 = pm.gintervals_2d("1", 500, 1500, "2", 500, 1500)
    >>> pm.gintervals_2d_intersect(iv1, iv2)
      chrom1  start1  end1 chrom2  start2  end2
    0   chr1     500  1000   chr2     500  1000
    """
    # an intervals set (or track) name is loaded, as in R and in the 1D functions
    intervals1, intervals2 = (gintervals_load(iv) if isinstance(iv, str) else iv for iv in (intervals1, intervals2))
    if intervals1 is None or intervals2 is None:
        raise ValueError("intervals1 and intervals2 cannot be None")

    _validate_2d_intervals(intervals1, "intervals1")
    _validate_2d_intervals(intervals2, "intervals2")
    _verify_2d_intervals(intervals1)
    _verify_2d_intervals(intervals2)

    if len(intervals1) == 0 or len(intervals2) == 0:
        return None

    # measured: 437 bytes at 2M intervals in each set
    _check_memory("gintervals_2d_intersect", len(intervals1) + len(intervals2), 220, "intervals")
    # by the database's names, as R's: an alias (1 for chr1) is its chromosome
    result = _intersect_2d_rects(_with_canonical_chroms(intervals1, _CHROM_COLS_2D),
                                 _with_canonical_chroms(intervals2, _CHROM_COLS_2D))
    if len(result) == 0:
        return None

    return _sort_2d_intervals(result)


def gintervals_2d_union(intervals1: pd.DataFrame | str, intervals2: pd.DataFrame | str) -> pd.DataFrame | None:
    """
    Compute the union of two 2D interval sets.

    Concatenates the two interval sets and sorts the result by
    (chrom1, start1, chrom2, start2). Since merging overlapping 2D
    rectangles is not well-defined in general (the union of two rectangles
    is not necessarily a rectangle), this function simply returns the
    combined sorted set.

    Parameters
    ----------
    intervals1 : DataFrame or str
        First set of 2D intervals (chrom1, start1, end1, chrom2, start2, end2),
        or the name of an intervals set.
    intervals2 : DataFrame or str
        Second set of 2D intervals (chrom1, start1, end1, chrom2, start2, end2),
        or the name of an intervals set.

    Returns
    -------
    DataFrame or None
        Combined 2D intervals sorted by (chrom1, start1, chrom2, start2),
        with only the six interval columns, or ``None`` if both inputs are
        empty.

    Raises
    ------
    ValueError
        If an argument is None, lacks a 2D interval column or holds an
        interval that is not valid.

    See Also
    --------
    gintervals_union : Union of two 1D interval sets.
    gintervals_2d_intersect : Intersection of two 2D interval sets.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> iv1 = pm.gintervals_2d("1", 0, 1000, "2", 0, 1000)
    >>> iv2 = pm.gintervals_2d("1", 500, 1500, "2", 500, 1500)
    >>> pm.gintervals_2d_union(iv1, iv2)
      chrom1  start1  end1 chrom2  start2  end2
    0   chr1       0  1000   chr2       0  1000
    1   chr1     500  1500   chr2     500  1500
    """
    # an intervals set (or track) name is loaded, as in R and in the 1D functions
    intervals1, intervals2 = (gintervals_load(iv) if isinstance(iv, str) else iv for iv in (intervals1, intervals2))
    if intervals1 is None or intervals2 is None:
        raise ValueError("intervals1 and intervals2 cannot be None")

    _validate_2d_intervals(intervals1, "intervals1")
    _validate_2d_intervals(intervals2, "intervals2")
    _verify_2d_intervals(intervals1)
    _verify_2d_intervals(intervals2)

    cols = ['chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2']

    if len(intervals1) == 0 and len(intervals2) == 0:
        return None
    # by the database's names: an alias (1 for chr1) is its chromosome
    intervals1 = _with_canonical_chroms(intervals1[cols], _CHROM_COLS_2D)
    intervals2 = _with_canonical_chroms(intervals2[cols], _CHROM_COLS_2D)
    if len(intervals1) == 0:
        return _sort_2d_intervals(intervals2.copy())
    if len(intervals2) == 0:
        return _sort_2d_intervals(intervals1.copy())

    combined = _pandas.concat([intervals1, intervals2], ignore_index=True)
    return _sort_2d_intervals(combined)


def gintervals_from_tuples(
    rows: list[tuple[Any, ...]] | list[dict[str, Any]] | None,
    strand: int | list[int] | None = None,
) -> pd.DataFrame | None:
    """
    Create intervals from a list of tuples or dicts.

    Each tuple should be ``(chrom, start, end)`` or
    ``(chrom, start, end, strand)``. Alternatively, each element can be a
    dict with the corresponding keys.

    Parameters
    ----------
    rows : list of tuple or list of dict
        Interval specifications. Tuples must have 3 or 4 elements.
    strand : int or list of int, optional
        Strand values to assign when the tuples do not include strand.

    Returns
    -------
    DataFrame or None
        Sorted intervals with columns: chrom, start, end (and optionally
        strand). Returns ``None`` if *rows* is ``None``.

    See Also
    --------
    gintervals : Create intervals from parallel arrays.
    gintervals_from_strings : Create intervals from region strings.
    gintervals_from_bed : Create intervals from a BED file.
    gintervals_all : Return full-chromosome intervals.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_from_tuples([("1", 100, 200), ("1", 250, 300)])  # doctest: +SKIP
    """
    if rows is None:
        return None
    if len(rows) == 0:
        return _pandas.DataFrame(columns=["chrom", "start", "end"])

    first = rows[0]
    if isinstance(first, dict):
        df = _pandas.DataFrame(rows)
    else:
        if len(first) == 3:
            df = _pandas.DataFrame(rows, columns=["chrom", "start", "end"])
        elif len(first) == 4:
            df = _pandas.DataFrame(rows, columns=["chrom", "start", "end", "strand"])
        else:
            raise ValueError("Tuples must have 3 or 4 elements")

    if strand is not None and "strand" not in df.columns:
        df["strand"] = strand

    return gintervals(df["chrom"], df["start"], df["end"], df.get("strand"))


def gintervals_from_strings(regions: str | list[str]) -> pd.DataFrame:
    """
    Create intervals from region strings.

    Parses strings of the form ``"chr1:100-200"`` or ``"chr1:100-200:+"``
    into an intervals DataFrame. If only a chromosome name is given
    (e.g. ``"chr1"``), the full chromosome extent is used.

    The numbers are taken as they are, 0-based and half-open like every misha
    interval: ``"chr1:100-200"`` is ``start=100, end=200``, 100 bases. A region
    written in 1-based closed coordinates, as genome browsers and samtools
    write them, needs its start lowered by 1.

    Parameters
    ----------
    regions : str or list of str
        One or more region strings. Accepted formats:

        - ``"chrom"`` -- full chromosome
        - ``"chrom:start-end"`` -- region without strand
        - ``"chrom:start-end:+"`` or ``"chrom:start-end:-"`` -- with strand

    Returns
    -------
    DataFrame
        Sorted intervals with columns: chrom, start, end (and optionally
        strand).

    Raises
    ------
    ValueError
        If a region string cannot be parsed.

    See Also
    --------
    gintervals : Create intervals from parallel arrays.
    gintervals_from_tuples : Create intervals from a list of tuples.
    gintervals_from_bed : Create intervals from a BED file.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_from_strings(["1:100-200", "1:300-400:-"])  # doctest: +SKIP
    """
    if isinstance(regions, str):
        regions = [regions]

    chroms, starts, ends, strands = [], [], [], []
    has_strand = False

    for spec in regions:
        m = re.match(r'^(?P<chrom>[^:]+)(?::(?P<start>\d+)(?:[-\.]{1,2})(?P<end>\d+))?(?::(?P<strand>[+-]))?$', spec)
        if not m:
            raise ValueError(f"Invalid interval string: {spec}")
        chrom = m.group("chrom")
        start = m.group("start")
        end = m.group("end")
        strand = m.group("strand")

        if start is None:
            start = 0
            end = -1
        else:
            start = int(start)
            end = int(end)

        chroms.append(chrom)
        starts.append(start)
        ends.append(end)
        if strand is not None:
            has_strand = True
            strands.append(1 if strand == "+" else -1)
        else:
            strands.append(0)

    return gintervals(
        chroms, starts, ends,
        cast(list[int | str], strands) if has_strand else None,
    )


def gintervals_from_bed(path: str | Path, has_strand: bool = False) -> pd.DataFrame | None:
    """
    Create intervals from a BED-like file.

    Reads a tab- or space-delimited file with at least three columns
    (chrom, start, end), plain or gzipped (a name ending in ``.gz``), and
    returns a sorted intervals DataFrame. ``track``, ``browser`` and ``#``
    header lines are skipped, as :func:`gintervals_import_bed` does.

    Parameters
    ----------
    path : str or Path
        Path to BED file (chrom, start, end[, ...]).
    has_strand : bool, default False
        If True, use column 6 for strand when present.

    Returns
    -------
    DataFrame or None
        Sorted intervals with columns: chrom, start, end (and optionally
        strand). Returns ``None`` if the file contains no intervals.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.

    See Also
    --------
    gintervals : Create intervals from parallel arrays.
    gintervals_from_tuples : Create intervals from a list of tuples.
    gintervals_from_strings : Create intervals from region strings.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_from_bed("example.bed")  # doctest: +SKIP
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    rows: list[Any] = []
    with _open_text_for_import(path) as fh:
        for lines, utf8 in _import_batches(fh):
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                parts = line.split() if utf8 else _import_fields(line, None, (0,))
                if len(parts) < 3 or (parts[0][0] in "tb#" and _BED_HEADER_RE.match(parts[0])):
                    continue
                chrom = parts[0]
                start = int(parts[1])
                end = int(parts[2])
                strand = 0
                if has_strand and len(parts) >= 6:
                    if parts[5] == "+":
                        strand = 1
                    elif parts[5] == "-":
                        strand = -1
                if has_strand:
                    rows.append((chrom, start, end, strand))
                else:
                    rows.append((chrom, start, end))

    if not rows:
        return None

    return gintervals_from_tuples(rows)


def _open_text_for_import(path: Path) -> IO[str]:
    """Open a BED/GFF/VCF file as text, transparently handling .gz; bytes that are not UTF-8
    are read with errors="surrogateescape", for _import_fields."""
    if str(path).endswith(".gz"):
        _check_bgzf_end(path)
        return cast(IO[str], gzip.open(path, "rt", encoding="utf-8", errors="surrogateescape"))
    return path.open("rt", encoding="utf-8", errors="surrogateescape")


def _read_table_filtered(path: Path, header_pattern: re.Pattern[str], end: str | None = None) -> pd.DataFrame:
    """Read a tab-delimited file, skipping header lines that match
    *header_pattern* on column 1, up to the header line *end*. Returns a
    DataFrame with all-string columns; later importers coerce as needed.
    """
    rows: list[list[str]] = []
    max_cols = 0
    ended = False
    with _open_text_for_import(path) as fh:
        for lines, utf8 in _import_batches(fh):
            if ended:
                break
            for raw in lines:
                line = raw.rstrip("\n").rstrip("\r")
                if not line:
                    continue
                if line == end:
                    ended = True
                    break
                if utf8:
                    parts = line.split("\t")
                    if header_pattern.match(parts[0].strip()):
                        continue
                else:
                    first = line.split("\t", 1)[0].strip()
                    if header_pattern.match(first):
                        continue
                    parts = _import_fields(line, "\t", (0,))
                rows.append(parts)
                if len(parts) > max_cols:
                    max_cols = len(parts)
    if not rows:
        return _pandas.DataFrame()
    for r in rows:
        if len(r) < max_cols:
            r.extend([""] * (max_cols - len(r)))
    cols = [f"V{i + 1}" for i in range(max_cols)]
    return _pandas.DataFrame(rows, columns=cols, dtype=object)


def _sort_intervals_df(df: pd.DataFrame) -> pd.DataFrame:
    """Sort an intervals DataFrame by (chromid, start, end) without
    stripping extra columns, mirroring R's ``.gsort_intervals_df``.
    """
    if df.empty:
        return df.reset_index(drop=True)
    chrom_order = {c: i for i, c in enumerate(_chrom_sizes_exact())}
    names = _chrom_names(df["chrom"]).astype(str)
    if (len(df) >= _VECTORIZE_MIN_INTERVALS and "_chromid" not in df.columns
            and all(isinstance(df[c].dtype, _numpy.dtype) and df[c].dtype.kind in "iu" for c in ("start", "end"))):
        # the same stable order, from the distinct names and the integer coordinates
        codes, uniques = _pandas.factorize(names)
        if len(codes) and codes.min() >= 0:
            ids = _numpy.array([chrom_order.get(c, len(chrom_order)) for c in uniques.tolist()], dtype=_numpy.int64)
            order = _numpy.lexsort((df["end"].to_numpy(), df["start"].to_numpy(), ids[codes]))
            return df.iloc[order].reset_index(drop=True)
    chromid = names.map(
        lambda c: chrom_order.get(c, len(chrom_order))
    )
    df = df.assign(_chromid=chromid)
    df = df.sort_values(by=["_chromid", "start", "end"], kind="mergesort")
    return df.drop(columns=["_chromid"]).reset_index(drop=True)


_BED_HEADER_RE = re.compile(r"^(track|browser|#|$)")
_GFF_HEADER_RE = re.compile(r"^#")
_VCF_HEADER_RE = re.compile(r"^#")

# The columns that each gintervals_import_bed format adds after the six BED
# columns, named as in the UCSC format descriptions.
_BED_FORMAT_COLUMNS: dict[str, list[str]] = {
    "bed": [],
    "narrowPeak": ["signalValue", "pValue", "qValue", "peak"],
    "broadPeak": ["signalValue", "pValue", "qValue"],
}


def _bed_format(path: Path, fmt: Any) -> str:
    """The format argument of gintervals_import_bed, or its guess from the
    file name when None."""
    if fmt is None:
        lname = path.name.lower()
        for f in _BED_FORMAT_COLUMNS:
            if f != "bed" and lname.endswith((f".{f.lower()}", f".{f.lower()}.gz")):
                return f
        return "bed"
    if not isinstance(fmt, str) or fmt not in _BED_FORMAT_COLUMNS:
        valid = ", ".join(f'"{f}"' for f in _BED_FORMAT_COLUMNS)
        raise ValueError(f"format must be one of {valid}")
    return fmt


def _is_bigbed_file(path: Path) -> bool:
    """Whether *path* starts with the bigBed magic number (0x8789F2EB), in either byte order."""
    with open(path, "rb") as fh:
        return fh.read(4) in (b"\xeb\xf2\x89\x87", b"\x87\x89\xf2\xeb")


def _read_bigbed(path: Path) -> pd.DataFrame:
    """All the records of a bigBed file, in file order: chrom, start, end and the
    fields the file declares past them, named by its autoSql (R misha's
    .gread_bigbed). Unknown chromosomes and records past the chromosome end are
    reported as gtrack_import reports them for a bigWig."""
    from .tracks import _clip_warning, _report_unknown_chroms, _verify_chroms_matched

    res = _pymisha.pm_parse_bigbed(str(path))
    _verify_chroms_matched(res, res["num_matched"], str(path))
    if res["num_clipped"] or res["num_dropped"]:
        warnings.warn(_clip_warning(str(path), res["num_clipped"], res["num_dropped"], res["first_clipped"]),
                      stacklevel=user_stacklevel())
    _report_unknown_chroms(res, res["num_matched"], str(path))
    names = ["chrom", "start", "end", *res["fields"]]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"bigBed file {path} has more than one column named {', '.join(dup)}")
    return pd.DataFrame(dict(zip(names, [res["chrom"], res["start"], res["end"], *res["columns"]], strict=True)))


def gintervals_import_bed(
    file: str | Path,
    *,
    name: bool = True,
    score: bool = True,
    strand: bool = True,
    keep_order: bool = False,
    format: str | None = None,
) -> pd.DataFrame:
    """
    Import intervals from a BED file.

    Reads a BED (or BED.gz) file and returns a misha 1D intervals
    DataFrame. ``track``/``browser``/``#`` header lines are skipped
    automatically. Chromosome names are normalised through the active
    database's aliases, so ``chr1`` <-> ``1`` and the names of its
    ``chrom_aliases.tsv`` work transparently; a chromosome the database
    does not have is an error.

    A bigBed file (recognized by its first bytes, whatever its name) is
    read whole: the columns past ``end`` are those its autoSql declares,
    under the names it gives them, and ``format`` must be None. Its records
    on chromosomes the database lacks are skipped and reported, and records
    past a chromosome end are clipped (dropped if they start past it) with
    a warning, as :func:`gtrack_import` does for a bigWig.

    BED is already 0-based half-open, so coordinates are kept as-is.

    ENCODE narrowPeak (BED6+4) and broadPeak (BED6+3) files carry extra
    columns, which are added after the BED columns under their UCSC names:
    ``signalValue``, ``pValue`` and ``qValue`` (float) for both, and
    ``peak`` (integer) for narrowPeak. ``peak`` is the summit's offset from
    ``start``; -1 means no summit was called, and is kept as-is.

    By default the intervals are sorted by chrom and start. With
    ``keep_order=True`` they stay in the file's order, so row ``i`` is the
    ``i``-th data line, as peak IDs that are row numbers expect. The
    functions that take intervals accept unsorted ones. ``gextract``, ``gscreen``,
    ``gintervals_canonic`` and the set operations return their rows in
    genomic order (``gextract``'s ``intervalID`` column gives the input
    row, 1-based, and ``gextract(keep_order=True)`` returns its rows in
    input order), while ``gseq_extract``, ``gintervals_neighbors``,
    ``gintervals_annotate``, ``gintervals_normalize`` and
    ``gintervals_summary`` return one row per input row in input order.
    ``gintervals()`` sorts its input.

    Parameters
    ----------
    file : str or Path
        Path to a BED file (``.bed`` or ``.bed.gz``) or a bigBed file.
    name : bool, default True
        If True and a 4th column exists, include it as ``name``. Names are
        text as written in the file: ``NA`` is the name "NA", not a missing one.
    score : bool, default True
        If True and a 5th column exists, include it as ``score``
        (numeric).
    strand : bool, default True
        If True and a 6th column exists, include it as ``strand``
        (mapped to ``1``/``-1``/``0``).
    keep_order : bool, default False
        If True, return the intervals in the file's order (header and
        comment lines skipped) instead of sorting them.
    format : {"bed", "narrowPeak", "broadPeak"} or None, default None
        None guesses from the file name: a name ending in ``.narrowPeak``
        or ``.narrowPeak.gz`` (any case) is narrowPeak, ``.broadPeak`` or
        ``.broadPeak.gz`` is broadPeak, anything else is BED.

    Returns
    -------
    DataFrame
        Intervals with columns ``chrom``, ``start``, ``end`` and any of
        the optional columns described above, sorted by chrom and start
        unless ``keep_order`` is True.

    Raises
    ------
    FileNotFoundError
        If *file* does not exist.
    ValueError
        If the file has fewer than three columns, fewer than its format
        needs, non-numeric coordinates, or no records; if *format* is not a
        known format or is given for a bigBed; or if a narrowPeak ``peak``
        value is not a whole number.
    pymisha.error
        If a chromosome of a BED file is not in the database.

    See Also
    --------
    gintervals_import_gff : Import GFF/GTF.
    gintervals_import_vcf : Import VCF.
    gintervals_from_bed : Older 3-column BED reader.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> import tempfile, os
    >>> f = os.path.join(tempfile.mkdtemp(), "peaks.narrowPeak")
    >>> with open(f, "w") as fh:
    ...     _ = fh.write("chr1\\t20000\\t20400\\tpeak_1\\t500\\t.\\t8.1\\t12.3\\t10.2\\t150\\n"
    ...                  "chr1\\t10000\\t10300\\tpeak_2\\t800\\t.\\t9.4\\t15.0\\t12.8\\t120\\n")
    >>> peaks = pm.gintervals_import_bed(f, keep_order=True)
    >>> list(peaks["name"]), list(peaks["peak"])
    (['peak_1', 'peak_2'], [150, 120])

    200 bp windows centred on the summits, in the file's order: in each
    window the summit is at ``(start + end) // 2``. Drop rows with
    ``peak == -1`` (no summit) first.

    >>> summit = peaks["start"] + peaks["peak"]
    >>> windows = peaks.assign(start=summit - 100, end=summit + 100, peak=100)
    >>> windows[["chrom", "start", "end", "name"]]
      chrom  start    end    name
    0  chr1  20050  20250  peak_1
    1  chr1  10020  10220  peak_2
    """
    _checkroot()
    path = Path(file)
    if not path.exists():
        raise FileNotFoundError(f"BED file {path} does not exist")
    _check_flag(keep_order, "keep_order", "keep_order must be True or False")
    if _is_bigbed_file(path):
        if format is not None:
            raise ValueError(
                f"format cannot be given for bigBed file {path}: a bigBed names its columns in its autoSql"
            )
        out = _read_bigbed(path)
        if out.empty:
            raise ValueError(f"BED file {path} appears to be empty or contains no data intervals")
        for col, keep in (("name", name), ("score", score), ("strand", strand)):
            if not keep and col in out.columns:
                out = out.drop(columns=col)
        if "score" in out.columns:
            out["score"] = _pandas.to_numeric(out["score"], errors="coerce")
        if "strand" in out.columns:
            out["strand"] = _normalize_strand_column(out["strand"])
        return out if keep_order else _sort_intervals_df(out)
    fmt = _bed_format(path, format)
    format_cols = _BED_FORMAT_COLUMNS[fmt]

    table = _read_table_filtered(path, _BED_HEADER_RE)
    if table.empty:
        raise ValueError(
            f"BED file {path} appears to be empty or contains no data intervals"
        )
    if table.shape[1] < 3:
        raise ValueError(
            f"BED file {path} appears to be malformed (less than 3 columns)"
        )

    n_cols = table.shape[1]
    if format_cols and n_cols < 6 + len(format_cols):
        raise ValueError(
            f'BED file {path} has {n_cols} columns, but format "{fmt}" needs {6 + len(format_cols)}'
        )
    starts = _pandas.to_numeric(table.iloc[:, 1], errors="coerce")
    ends = _pandas.to_numeric(table.iloc[:, 2], errors="coerce")
    if starts.isna().any() or ends.isna().any():
        raise ValueError(f"Non-numeric coordinates detected in BED file {path}")

    out = _pandas.DataFrame({
        "chrom": _normalized_name_column(table.iloc[:, 0].astype(str)),
        "start": starts.astype("int64"),
        "end": ends.astype("int64"),
    })

    if n_cols >= 6 and strand:
        out["strand"] = _normalize_strand_column(table.iloc[:, 5])
    if n_cols >= 4 and name:
        out["name"] = table.iloc[:, 3].astype(str).values
    if n_cols >= 5 and score:
        out["score"] = _pandas.to_numeric(
            table.iloc[:, 4].astype(str), errors="coerce"
        )
    for i, col in enumerate(format_cols):
        out[col] = _pandas.to_numeric(table.iloc[:, 6 + i].astype(str), errors="coerce")
    if fmt == "narrowPeak":
        # an offset that is not a whole number (or is missing) would silently
        # shift every window centred on it
        peak = out["peak"].to_numpy(dtype=float)
        bad = ~_numpy.isfinite(peak) | (peak != _numpy.round(peak))
        if bad.any():
            i = int(_numpy.flatnonzero(bad)[0])
            raise ValueError(
                f'narrowPeak file {path}: peak (column 10) must be a whole number, '
                f'got "{table.iloc[i, 9]}" at data row {i + 1}'
            )
        out["peak"] = peak.astype("int64")

    if keep_order:
        return out
    return _sort_intervals_df(out)


def gintervals_import_bigwig(
    file: str | Path,
    intervals: pd.DataFrame | str | None = None,
) -> pd.DataFrame:
    """
    Read the records of a bigWig file that overlap intervals.

    Reads the records of a bigWig file over a set of intervals without
    importing the file into a track. Only the data blocks that the file's
    index places over the intervals are read and decompressed, so reading a
    few thousand regions of a large bigWig is fast.

    Each record that overlaps *intervals* is returned once, whole (not
    clipped to the intervals), also when it overlaps several of them, and the
    records are sorted by chrom and start. The full-resolution records are
    read (bedGraph, variableStep and fixedStep sections alike), never the
    zoom levels; zero-length records are skipped. As in :func:`gtrack_import`,
    chromosome names are matched to the database through its aliases
    (``chr1`` <-> ``1``, ...), a file none of whose chromosomes the database
    has is an error, and a record that runs past the end of its chromosome is
    clipped to it (dropped if it starts past it) with a warning. With
    ``intervals=None``, records on chromosomes the database lacks are skipped
    with a log message, or a warning if one of them looks like a primary
    chromosome. If no record overlaps *intervals*, the result is a DataFrame
    of no rows with the same columns (a sparse signal often has no record over
    a region); with ``intervals=None``, a file of no records is an error.

    The result works directly as the source of a value-based virtual track
    (:func:`gvtrack_create`), which computes the signal over intervals
    without importing the file. ``func="sum"`` adds up the values of the
    records an interval touches, each counted once; ``"weighted.sum"`` weighs
    each by the number of its bases inside the interval, which is the sum of
    the signal over the interval's bases. An interval that no record
    overlaps gets NaN from ``sum``, ``weighted.sum``, ``avg``, ``min``,
    ``max`` and ``lse``, and 0 from ``size`` and ``exists``.

    Parameters
    ----------
    file : str or Path
        Path to a bigWig file.
    intervals : DataFrame or str, optional
        Intervals to read the records of, or the name of an interval set.
        None reads all the records of the file.

    Returns
    -------
    DataFrame
        Columns ``chrom``, ``start``, ``end`` and ``value``.

    Raises
    ------
    FileNotFoundError
        If *file* does not exist.
    ValueError
        If the file is not a bigWig, none of its chromosomes is in the
        database, or, with ``intervals=None``, it has no records.

    See Also
    --------
    gtrack_import : Import a bigWig into a track.
    gvtrack_create : Create a virtual track.
    gintervals_import_bed : Import a BED or bigBed file.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> import os, tempfile
    >>> bw = os.path.join(tempfile.mkdtemp(), "signal.bw")
    >>> pm.gtrack_export_bigwig("dense_track", bw)        # a bigWig to read
    >>> peaks = pm.gintervals(["1", "2"], [1000, 3000], [1500, 3600])
    >>> src = pm.gintervals_import_bigwig(bw, peaks)
    >>> list(src.columns)
    ['chrom', 'start', 'end', 'value']
    >>> pm.gvtrack_create("sig", src=src, func="weighted.sum")
    >>> pm.gextract("sig", peaks, iterator=peaks)["sig"].round(2).tolist()
    [27.0, 74.0]
    >>> pm.gvtrack_rm("sig")
    """
    from .tracks import _clip_warning, _report_unknown_chroms, _verify_chroms_matched

    _checkroot()
    path = Path(file)
    if not path.exists():
        raise FileNotFoundError(f"bigWig file {path} does not exist")
    query = None
    if intervals is not None:
        intervals = _resolve_intervals(intervals)
        if not isinstance(intervals, pd.DataFrame) or _is_2d_intervals_df(intervals):
            raise ValueError("intervals must be 1D intervals or the name of a 1D interval set")
        query = _intervals_to_cpp(intervals)

    res = _pymisha.pm_parse_bigwig(str(path), query)
    _verify_chroms_matched(res, res["num_matched"], str(path))
    if query is None and not len(res["start"]):
        raise ValueError(f"bigWig file {path} contains no records")
    if res["num_clipped"] or res["num_dropped"]:
        warnings.warn(_clip_warning(str(path), res["num_clipped"], res["num_dropped"], res["first_clipped"]),
                      stacklevel=user_stacklevel())
    if query is None:
        _report_unknown_chroms(res, res["num_matched"], str(path))
    return pd.DataFrame({
        "chrom": pd.Series(res["chrom"], dtype=str),   # str dtype also when there are no records
        "start": res["start"],
        "end": res["end"],
        "value": res["value"].astype(_numpy.float64),
    })


def gintervals_import_gff(
    file: str | Path,
    *,
    feature: str | list[str] | None = None,
    strand: bool = True,
    attrs: bool = True,
) -> pd.DataFrame:
    """
    Import intervals from a GFF/GTF file.

    GFF/GTF coordinates are 1-based and inclusive on both ends. The
    importer converts to 0-based half-open by subtracting 1 from
    ``start`` and leaving ``end`` as-is. Chromosome names are normalised
    through the active database's aliases (``chr1`` <-> ``1``, and the
    names of its ``chrom_aliases.tsv``); a chromosome the database does
    not have is an error. Lines starting
    with ``#`` are skipped, and the sequences after a ``##FASTA`` line are
    not read.

    Parameters
    ----------
    file : str or Path
        Path to a GFF/GTF file (``.gff``, ``.gtf``, or ``.gz``).
    feature : str or list of str, optional
        If given, keep only records whose feature type (column 3) is in
        *feature*.
    strand : bool, default True
        If True, include the ``strand`` column (``1``, ``-1`` or ``0``, the
        last for ``.`` and ``?``).
    attrs : bool, default True
        If True, include the raw attribute string as ``attrs`` (not
        parsed).

    Returns
    -------
    DataFrame
        Intervals sorted by chrom and start, with columns ``chrom``,
        ``start``, ``end``, ``strand`` (if *strand*), ``source``, ``type``,
        ``score`` (NaN for ``.``) and ``attrs`` (if *attrs* and the file has
        the 9th column).

    Raises
    ------
    FileNotFoundError
        If *file* does not exist.
    ValueError
        If the file is empty, malformed, has non-numeric coordinates, or
        no records of the requested feature type are found.
    pymisha.error
        If a chromosome is not in the database.

    See Also
    --------
    gintervals_import_bed : Import BED.
    gintervals_import_genes : Import a gene annotation table as gene,
        exon and UTR interval sets.

    Examples
    --------
    >>> import os, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> path = os.path.join(tempfile.mkdtemp(), "genes.gtf")
    >>> with open(path, "w") as fh:
    ...     _ = fh.write('chr1\\tsrc\\tgene\\t1001\\t2000\\t.\\t+\\t.\\tgene_id "g1";\\n'
    ...                  'chr1\\tsrc\\texon\\t1001\\t1200\\t.\\t+\\t.\\tgene_id "g1";\\n'
    ...                  'chr2\\tsrc\\tgene\\t501\\t900\\t.\\t-\\t.\\tgene_id "g2";\\n')
    >>> pm.gintervals_import_gff(path, feature="gene", attrs=False)
      chrom  start   end  strand source  type  score
    0  chr1   1000  2000       1    src  gene    NaN
    1  chr2    500   900      -1    src  gene    NaN
    """
    _checkroot()
    path = Path(file)
    if not path.exists():
        raise FileNotFoundError(f"GFF file {path} does not exist")

    table = _read_table_filtered(path, _GFF_HEADER_RE, end="##FASTA")
    if table.empty:
        raise ValueError(
            f"GFF file {path} appears to be empty or contains no records"
        )
    if table.shape[1] < 8:
        raise ValueError(
            f"GFF file {path} appears to be malformed (expected at least 8 "
            f"tab-separated columns, got {table.shape[1]})"
        )

    if feature is not None:
        feature_list = [feature] if isinstance(feature, str) else list(feature)
        keep = table.iloc[:, 2].isin(feature_list)
        table = table.loc[keep].reset_index(drop=True)
        if table.empty:
            raise ValueError(
                f"No records of feature type(s) {', '.join(feature_list)} "
                f"found in GFF file {path}"
            )

    starts1 = _pandas.to_numeric(table.iloc[:, 3], errors="coerce")
    ends1 = _pandas.to_numeric(table.iloc[:, 4], errors="coerce")
    if starts1.isna().any() or ends1.isna().any():
        raise ValueError(f"Non-numeric coordinates detected in GFF file {path}")

    out = _pandas.DataFrame({
        "chrom": _normalized_name_column(table.iloc[:, 0].astype(str)),
        "start": (starts1 - 1).astype("int64"),
        "end": ends1.astype("int64"),
    })
    if strand:
        # (GFF3's "?" is a strand that is not known)
        out["strand"] = _normalize_strand_column(table.iloc[:, 6].replace("?", "."))
    out["source"] = table.iloc[:, 1].astype(str).values
    out["type"] = table.iloc[:, 2].astype(str).values
    out["score"] = _pandas.to_numeric(
        table.iloc[:, 5].astype(str), errors="coerce"
    )
    if attrs and table.shape[1] >= 9:
        out["attrs"] = table.iloc[:, 8].astype(str).values

    return _sort_intervals_df(out)


def gintervals_import_vcf(
    file: str | Path,
    *,
    info: bool = True,
) -> pd.DataFrame:
    """
    Import intervals from a VCF file.

    VCF is 1-based; this importer sets ``start = POS - 1`` and
    ``end = POS - 1 + len(REF)``, yielding a 0-based half-open span
    covering the reference allele. Multi-allelic records are kept on a
    single row; the ``alt`` column contains the original
    comma-separated string.

    Chromosome names are normalised through the active database's
    aliases (``chr1`` <-> ``1``, and the names of its ``chrom_aliases.tsv``);
    a chromosome the database does not have is an error. Header lines
    (``#``) are skipped; sample columns
    are not read.

    Parameters
    ----------
    file : str or Path
        Path to a VCF file (``.vcf`` or ``.vcf.gz``).
    info : bool, default True
        If True, include the raw INFO column as ``info`` (not parsed).

    Returns
    -------
    DataFrame
        Intervals sorted by chrom and start, with columns ``chrom``,
        ``start``, ``end``, ``id``, ``ref``, ``alt``, then ``qual`` (NaN for
        ``.``), ``filter`` and ``info`` (if *info*) when the file has those
        columns.

    Raises
    ------
    FileNotFoundError
        If *file* does not exist.
    ValueError
        If the file is empty, malformed, has a non-numeric POS, or
        contains an empty REF allele.
    pymisha.error
        If a chromosome is not in the database.

    See Also
    --------
    gintervals_import_bed : Import BED.
    gextract_variants : Evaluate track expressions with variants applied.

    Examples
    --------
    >>> import os, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> path = os.path.join(tempfile.mkdtemp(), "calls.vcf")
    >>> with open(path, "w") as fh:
    ...     _ = fh.write("##fileformat=VCFv4.2\\n"
    ...                  "#CHROM\\tPOS\\tID\\tREF\\tALT\\tQUAL\\tFILTER\\tINFO\\n"
    ...                  "chr1\\t1001\\trs1\\tA\\tG\\t50\\tPASS\\tDP=10\\n"
    ...                  "chr1\\t2001\\trs2\\tAT\\tA,ATT\\t.\\tPASS\\tDP=7\\n")
    >>> pm.gintervals_import_vcf(path, info=False)
      chrom  start   end   id ref    alt  qual filter
    0  chr1   1000  1001  rs1   A      G  50.0   PASS
    1  chr1   2000  2002  rs2  AT  A,ATT   NaN   PASS
    """
    _checkroot()
    path = Path(file)
    if not path.exists():
        raise FileNotFoundError(f"VCF file {path} does not exist")

    table = _read_table_filtered(path, _VCF_HEADER_RE)
    if table.empty:
        raise ValueError(
            f"VCF file {path} appears to be empty or contains no records"
        )
    if table.shape[1] < 5:
        raise ValueError(
            f"VCF file {path} appears to be malformed (expected at least 5 "
            f"tab-separated columns, got {table.shape[1]})"
        )

    pos = _pandas.to_numeric(table.iloc[:, 1], errors="coerce")
    if pos.isna().any():
        raise ValueError(f"Non-numeric POS detected in VCF file {path}")
    ref = table.iloc[:, 3].astype(str)
    ref_len = ref.str.len()
    if (ref_len < 1).any():
        raise ValueError(f"Empty REF allele detected in VCF file {path}")

    out = _pandas.DataFrame({
        "chrom": _normalized_name_column(table.iloc[:, 0].astype(str)),
        "start": (pos - 1).astype("int64"),
        "end": (pos - 1 + ref_len).astype("int64"),
    })
    out["id"] = table.iloc[:, 2].astype(str).values
    out["ref"] = ref.values
    out["alt"] = table.iloc[:, 4].astype(str).values
    if table.shape[1] >= 6:
        out["qual"] = _pandas.to_numeric(
            table.iloc[:, 5].astype(str), errors="coerce"
        )
    if table.shape[1] >= 7:
        out["filter"] = table.iloc[:, 6].astype(str).values
    if info and table.shape[1] >= 8:
        out["info"] = table.iloc[:, 7].astype(str).values

    return _sort_intervals_df(out)


def gintervals_window(
    chroms: str | int | list[Any],
    centers: int | list[int],
    half_width: int,
) -> pd.DataFrame:
    """
    Create intervals centered on positions with fixed half-width.

    Constructs intervals of width ``2 * half_width`` centered on each
    position in *centers*.

    Parameters
    ----------
    chroms : str, int, or list
        Chromosome name(s). Scalar is broadcast to match *centers*.
    centers : int or list of int
        Center positions. Scalar is broadcast to match *chroms*.
    half_width : int
        Half the desired interval width.

    Returns
    -------
    DataFrame
        Sorted intervals with columns: chrom, start, end.

    See Also
    --------
    gintervals : Create intervals from explicit start/end coordinates.
    gintervals_normalize : Resize intervals by centering.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_window("1", [1000, 2000], half_width=50)  # doctest: +SKIP
    """
    chroms, centers = _python_scalar(chroms), _python_scalar(centers)
    if isinstance(chroms, (str, int)):
        chroms = [chroms]
    if isinstance(centers, int):
        centers = [centers]

    # (gintervals recycles the shorter of the two)
    starts = [c - half_width for c in centers]
    ends = [c + half_width for c in centers]
    return gintervals(chroms, starts, ends)


def gintervals_force_range(
    intervals: pd.DataFrame | str,
    intervals_set_out: str | None = None,
) -> pd.DataFrame | None:
    """
    Force intervals into valid chromosome ranges.

    Enforces intervals to lie within [0, chrom_length) by clamping their
    boundaries. Intervals that fall entirely outside chromosome ranges
    are removed.

    Parameters
    ----------
    intervals : DataFrame
        1D intervals with columns: chrom, start, end.
    intervals_set_out : str, optional
        Name of a new interval set to save the result in, instead of
        returning it. A result without rows is not saved.

    Returns
    -------
    DataFrame or None
        Clamped intervals, or ``None`` if all intervals are out of range,
        the input is empty, or *intervals_set_out* is given.

    Raises
    ------
    ValueError
        If *intervals* is ``None``.

    See Also
    --------
    gintervals : Create a set of 1D intervals.
    gintervals_2d : Create a set of 2D intervals.
    gintervals_canonic : Merge overlapping intervals.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> import pandas as pd
    >>> intervs = pd.DataFrame({
    ...     "chrom": ["1", "1", "1", "1"],
    ...     "start": [11000, -100, 10000, 10500],
    ...     "end":   [12000, 200, 1300000, 10600],
    ... })
    >>> pm.gintervals_force_range(intervs)  # doctest: +SKIP
    """
    intervals = _resolve_intervals(intervals)
    _checkroot()

    if intervals is None:
        raise ValueError("intervals cannot be None")
    assert isinstance(intervals, pd.DataFrame)

    if len(intervals) == 0:
        return None

    chrom_sizes = _chrom_sizes_exact()

    def _force_axis(chrom_series, start_series, end_series):
        """Vectorized clamp of one axis to chromosome boundaries.

        Returns ``(chrom_arr, start_arr, end_arr, keep_mask)`` as numpy arrays;
        ``keep_mask`` is False for rows whose chrom is unknown or that collapse
        to an empty interval after clamping. Mirrors R's vectorized
        ``pmax``/``pmin`` fast path instead of looping per row.
        """
        chrom_names = _chrom_names(chrom_series, str(chrom_series.name))
        # the distinct names in the order they appear, and which of them each row holds
        if len(chrom_names) >= _VECTORIZE_MIN_INTERVALS:
            codes, uniques = _pandas.factorize(chrom_names)
            uniq = uniques.tolist()
        else:
            chrom_vals = chrom_names.tolist()
            uniq = list(dict.fromkeys(chrom_vals))
            position = {c: i for i, c in enumerate(uniq)}
            codes = _numpy.fromiter((position[c] for c in chrom_vals), dtype=_numpy.intp, count=len(chrom_vals))
        # each name on its own, so an unknown one (left as given; the size below drops
        # it) does not keep an alias such as "1" from naming chr1, as in R misha 5.15
        try:
            names = _normalize_chroms(uniq)
        except (_pymisha.error, ValueError):
            names = []
            for c in uniq:
                try:
                    names.append(_normalize_chroms([c])[0])
                except (_pymisha.error, ValueError):
                    names.append(c)
        name_arr = _numpy.empty(len(names), dtype=object)
        name_arr[:] = names
        chrom_arr = name_arr[codes]

        in_db = _numpy.fromiter((c in chrom_sizes for c in names), dtype=bool, count=len(names))[codes]
        sizes_i = _numpy.fromiter((chrom_sizes.get(c, 0) for c in names), dtype=_numpy.int64, count=len(names))[codes]

        # Clamped as floats, exact for genomic coordinates (< 2^53), so that an infinite one is
        # clamped too; the cast truncates toward zero, as int() does. An interval with a missing
        # coordinate is not in the range of any chromosome.
        starts = start_series.to_numpy(dtype=_numpy.float64, na_value=_numpy.nan)
        ends = end_series.to_numpy(dtype=_numpy.float64, na_value=_numpy.nan)
        missing = _numpy.isnan(starts) | _numpy.isnan(ends)
        start_c = _numpy.where(missing, 0, _numpy.clip(starts, 0, 2.0 ** 53)).astype(_numpy.int64)
        end_c = _numpy.where(missing, 0, _numpy.clip(ends, -1, sizes_i)).astype(_numpy.int64)
        keep = in_db & ~missing & (start_c < end_c)
        return chrom_arr, start_c, end_c, keep

    # 2D intervals
    if {"chrom1", "start1", "end1", "chrom2", "start2", "end2"}.issubset(intervals.columns):
        c1, s1, e1, k1 = _force_axis(intervals["chrom1"], intervals["start1"], intervals["end1"])
        c2, s2, e2, k2 = _force_axis(intervals["chrom2"], intervals["start2"], intervals["end2"])

        keep = k1 & k2
        if not keep.any():
            return None
        idx = _numpy.flatnonzero(keep)
        result = intervals.iloc[idx].copy()
        result["chrom1"] = c1[idx]
        result["start1"] = s1[idx]
        result["end1"] = e1[idx]
        result["chrom2"] = c2[idx]
        result["start2"] = s2[idx]
        result["end2"] = e2[idx]
        result = result.reset_index(drop=True)
        if intervals_set_out is not None:
            gintervals_save(result, intervals_set_out)
            return None
        return result

    # 1D intervals. Measured: 116 to 141 bytes an interval at 2M to 9M.
    _check_memory("gintervals_force_range", len(intervals), 145, "intervals")
    chrom_arr, start_c, end_c, keep = _force_axis(
        intervals["chrom"], intervals["start"], intervals["end"]
    )
    if not keep.any():
        return None
    idx = _numpy.flatnonzero(keep)
    result = intervals.iloc[idx].copy()
    result["chrom"] = chrom_arr[idx]
    result["start"] = start_c[idx]
    result["end"] = end_c[idx]
    result = result.reset_index(drop=True)
    if intervals_set_out is not None:
        gintervals_save(result, intervals_set_out)
        return None
    return result


def gintervals_is_bigset(intervals_set: str) -> bool:
    """
    Test whether a saved interval set is stored in the big intervals set format.

    A big intervals set is a directory (``<name>.interv``) holding a file
    per chromosome or chromosome pair, or the indexed pair of files, plus a
    ``.meta`` summary, instead of one ``.interv`` file. The answer is about
    the format only, whatever the set's size: R misha's
    ``gintervals.is.bigset`` is TRUE only for such a set that is also too
    large to load under ``gmax.data.size``. A big set of any size loads
    with :func:`gintervals_load` while it fits under
    ``CONFIG['max_data_size']``.

    Parameters
    ----------
    intervals_set : str
        Name of an interval set.

    Returns
    -------
    bool
        True if the set is stored as a directory; False for a one-file set
        and for a name that is not an interval set.

    Raises
    ------
    ValueError
        If *intervals_set* is not a non-empty string.

    See Also
    --------
    gintervals_is_indexed : Whether a big set is in the indexed format.
    gintervals_load : Load an interval set.
    gintervals_exists : Test whether an interval set exists.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_is_bigset("annotations")
    False
    """
    _checkroot()
    if not isinstance(intervals_set, str) or not intervals_set.strip():
        raise ValueError("intervals_set must be a non-empty string")
    p = _interv_file(intervals_set)
    return p is not None and p.is_dir()


def _sort_intervals(intervals: pd.DataFrame) -> pd.DataFrame:
    return _sort_by_chrom(intervals, ['chrom', 'start', 'end'])



def _intervals_to_cpp(intervals: pd.DataFrame) -> Any:
    """Prepare intervals for C++ processing (chrom/start/end columns).

    Returns the pymisha internal list-of-arrays format directly to skip the
    DataFrame.copy() + per-column iloc that _df2pymisha goes through.
    """
    chrom_series = intervals['chrom']
    coded = _coded_chroms(chrom_series)
    chrom_arr: Any
    if coded is not None:
        chrom_arr = coded
    elif isinstance(chrom_series.dtype, pd.CategoricalDtype):
        chrom_arr = chrom_series.astype(str).to_numpy(dtype=object)
        missing = chrom_series.cat.codes.to_numpy() < 0
        if missing.any():   # (pandas 2 names it "nan")
            chrom_arr = chrom_arr.copy()
            chrom_arr[missing] = None
    else:
        chrom_arr = chrom_series.to_numpy()
    start_arr = intervals['start'].to_numpy()
    end_arr = intervals['end'].to_numpy()
    _validate_interval_coords(chrom_arr, start_arr, end_arr)
    return [
        _COLNAMES_1D,
        # (names and codes are a list for the extension, which reads the name of each code)
        [coded.names, coded.codes] if coded is not None else chrom_arr,
        start_arr,
        end_arr,
    ]


_COLNAMES_1D = _numpy.array(['chrom', 'start', 'end'], dtype=object)
_COLNAMES_1D.flags.writeable = False

# From this many rows a column of strings is handed to the extension as its distinct names
# and a code for each row (below it, making the codes costs more than it saves)
_CODED_CHROMS_MIN_ROWS = 4096


class _CodedChroms:
    """A chrom column as its distinct names (an object array of str) and the code of each
    row's name; indexed, the name of a row."""

    __slots__ = ("codes", "names")

    def __init__(self, names: Any, codes: Any) -> None:
        self.names = names
        self.codes = codes

    def __getitem__(self, i: int) -> Any:
        return self.names[self.codes[i]]


def _coded_chroms(chrom_series: pd.Series) -> _CodedChroms | None:
    """The names and codes of a long chrom column that holds only strings and is not an
    array of Python objects already (a pandas string or categorical column, for which the
    array would be built one string per row); None for any other column."""
    if len(chrom_series) < _CODED_CHROMS_MIN_ROWS:
        return None
    dtype = chrom_series.dtype
    if isinstance(dtype, pd.CategoricalDtype):
        if _pandas.api.types.infer_dtype(dtype.categories, skipna=False) != "string":
            return None
        codes = chrom_series.cat.codes.to_numpy()
        names = dtype.categories.to_numpy(dtype=object)
    elif isinstance(dtype, pd.StringDtype):
        codes, uniques = _pandas.factorize(chrom_series)
        names = uniques.to_numpy(dtype=object)
    else:
        return None
    if codes.min() < 0:   # a missing value
        return None
    return _CodedChroms(names, codes)


def _refuse_invalid_coords(start_arr: Any, end_arr: Any) -> None:
    """A missing, infinite or out-of-range coordinate is an invalid interval, as in R's
    convert_rintervs."""
    if start_arr.dtype.kind not in "iu" or end_arr.dtype.kind not in "iu":
        valid = (_valid_coord(_pandas.to_numeric(_pandas.Series(start_arr), errors="coerce").to_numpy(dtype=float))
                 & _valid_coord(_pandas.to_numeric(_pandas.Series(end_arr), errors="coerce").to_numpy(dtype=float)))
        if not valid.all():
            raise ValueError(f"Invalid format of interval at index {int(_numpy.argmax(~valid)) + 1}")


def _validate_interval_coords(
    chrom_arr: Any, start_arr: Any, end_arr: Any
) -> None:
    """Validate 1D interval coordinates before a C++ set operation.

    R misha raises on any interval with ``start >= end`` or ``start < 0``
    (e.g. in gintervals.canonic / intersect / union / diff). Without this
    check pymisha silently dropped zero-width intervals and passed inverted
    (start > end) intervals straight through, corrupting downstream results.
    Vectorized so it adds negligible cost on large inputs. A missing, infinite
    or out-of-range coordinate is first an invalid interval.
    """
    _refuse_invalid_coords(start_arr, end_arr)
    bad = start_arr >= end_arr
    if bad.any():
        i = int(_numpy.argmax(bad))
        raise ValueError(
            f"Invalid interval ({chrom_arr[i]}, {start_arr[i]}, {end_arr[i]}): "
            "start must be < end"
        )
    neg = start_arr < 0
    if neg.any():
        i = int(_numpy.argmax(neg))
        raise ValueError(
            f"Invalid interval ({chrom_arr[i]}, {start_arr[i]}, {end_arr[i]}): "
            "start must be >= 0"
        )


def gintervals_union(
    intervals1: pd.DataFrame | str,
    intervals2: pd.DataFrame | str,
    intervals_set_out: str | None = None,
) -> pd.DataFrame | None:
    """
    Calculate the union of two sets of intervals.

    Returns intervals representing the genomic space covered by either
    ``intervals1`` or ``intervals2``. Overlapping and adjacent regions
    are merged in the result.

    Parameters
    ----------
    intervals1 : DataFrame
        First set of 1D intervals (chrom, start, end).
    intervals2 : DataFrame
        Second set of 1D intervals (chrom, start, end).
    intervals_set_out : str, optional
        Name of a new interval set to save the result in, instead of
        returning it. A result without rows is not saved.

    Returns
    -------
    DataFrame or None
        Union intervals sorted by chrom and start, or ``None`` if both
        inputs are empty,
        or if *intervals_set_out* is given.

    See Also
    --------
    gintervals_intersect : Intersection of two interval sets.
    gintervals_diff : Difference of two interval sets.
    gintervals_canonic : Merge overlapping intervals within one set.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs1 = pm.gintervals("1", [0, 500], [300, 800])
    >>> intervs2 = pm.gintervals("1", [200, 700], [400, 900])
    >>> pm.gintervals_union(intervs1, intervs2)  # doctest: +SKIP
    """
    intervals1 = _resolve_intervals(intervals1)
    intervals2 = _resolve_intervals(intervals2)
    if intervals1 is None or intervals2 is None:
        raise ValueError("intervals1 and intervals2 cannot be None")
    assert isinstance(intervals1, pd.DataFrame)
    assert isinstance(intervals2, pd.DataFrame)
    if _is_2d_intervals_df(intervals1) or _is_2d_intervals_df(intervals2):
        raise ValueError("Expecting 1D intervals while receiving 2D intervals")  # as R
    _check_intervals_strand(intervals1)
    _check_intervals_strand(intervals2)

    if len(intervals1) == 0 and len(intervals2) == 0:
        return None
    if len(intervals1) == 0 or len(intervals2) == 0:
        # R's gintervunion unifies the overlaps of the non-empty side too
        other = intervals2 if len(intervals1) == 0 else intervals1
        canon = gintervals_canonic(other[['chrom', 'start', 'end']].copy())
        assert isinstance(canon, pd.DataFrame)
        out = canon[['chrom', 'start', 'end']].reset_index(drop=True)
        out.attrs = {}  # canonic's row mapping does not apply to a union
        return _save_set_or_return(out, intervals_set_out)

    _checkroot()
    # measured: 131 bytes an interval of the two sets, at 4M to 18M
    _check_memory("gintervals_union", len(intervals1) + len(intervals2), 133, "intervals")
    result = _pymisha.pm_intervals_union(
        _intervals_to_cpp(intervals1),
        _intervals_to_cpp(intervals2)
    )

    if result is None or len(result['chrom']) == 0:
        return None

    out = _pandas.DataFrame(result)
    if intervals_set_out is not None:
        gintervals_save(out, intervals_set_out)
        return None
    return out


def gintervals_intersect(
    intervals1: pd.DataFrame | str,
    intervals2: pd.DataFrame | str,
    intervals_set_out: str | None = None,
) -> pd.DataFrame | None:
    """
    Calculate the intersection of two sets of intervals.

    Returns intervals representing the genomic space covered by both
    ``intervals1`` and ``intervals2``.

    Parameters
    ----------
    intervals1 : DataFrame
        First set of 1D intervals (chrom, start, end).
    intervals2 : DataFrame
        Second set of 1D intervals (chrom, start, end).
    intervals_set_out : str, optional
        Name of a new interval set to save the result in, instead of
        returning it. A result without rows is not saved.

    Returns
    -------
    DataFrame or None
        Intersection intervals sorted by chrom and start, or ``None``
        if the intersection is empty,
        or if *intervals_set_out* is given.

    See Also
    --------
    gintervals_union : Union of two interval sets.
    gintervals_diff : Difference of two interval sets.
    gintervals_2d_band_intersect : Intersect 2D intervals with a diagonal band.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs1 = pm.gintervals("1", 0, 500)
    >>> intervs2 = pm.gintervals("1", 300, 800)
    >>> pm.gintervals_intersect(intervs1, intervs2)  # doctest: +SKIP
    """
    intervals1 = _resolve_intervals(intervals1)
    intervals2 = _resolve_intervals(intervals2)
    if intervals1 is None or intervals2 is None:
        raise ValueError("intervals1 and intervals2 cannot be None")
    is2d1, is2d2 = _is_2d_intervals_df(intervals1), _is_2d_intervals_df(intervals2)
    if is2d1 != is2d2:
        raise ValueError("Cannot intersect 1D intervals with 2D intervals")  # as R
    if is2d1:
        return _save_set_or_return(gintervals_2d_intersect(intervals1, intervals2), intervals_set_out)
    _check_intervals_strand(intervals1)
    _check_intervals_strand(intervals2)

    if len(intervals1) == 0 or len(intervals2) == 0:
        return None

    _checkroot()
    # measured: 115 to 119 bytes an interval of the two sets, at 4M to 18M
    _check_memory("gintervals_intersect", len(intervals1) + len(intervals2), 120, "intervals")
    result = _pymisha.pm_intervals_intersect(
        _intervals_to_cpp(intervals1),
        _intervals_to_cpp(intervals2)
    )

    if result is None or len(result['chrom']) == 0:
        return None

    out = _pandas.DataFrame(result)
    if intervals_set_out is not None:
        gintervals_save(out, intervals_set_out)
        return None
    return out


def gintervals_diff(
    intervals1: pd.DataFrame | str,
    intervals2: pd.DataFrame | str,
    intervals_set_out: str | None = None,
) -> pd.DataFrame | None:
    """
    Calculate the difference of two interval sets.

    Returns genomic space covered by ``intervals1`` but not by
    ``intervals2``.

    Parameters
    ----------
    intervals1 : DataFrame
        First set of 1D intervals (chrom, start, end).
    intervals2 : DataFrame
        Second set of 1D intervals (chrom, start, end).
    intervals_set_out : str, optional
        Name of a new interval set to save the result in, instead of
        returning it. A result without rows is not saved.

    Returns
    -------
    DataFrame or None
        Difference intervals sorted by chrom and start, or ``None``
        if the result is empty,
        or if *intervals_set_out* is given.

    See Also
    --------
    gintervals_union : Union of two interval sets.
    gintervals_intersect : Intersection of two interval sets.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs1 = pm.gintervals("1", 0, 500)
    >>> intervs2 = pm.gintervals("1", 200, 300)
    >>> pm.gintervals_diff(intervs1, intervs2)  # doctest: +SKIP
    """
    intervals1 = _resolve_intervals(intervals1)
    intervals2 = _resolve_intervals(intervals2)
    if intervals1 is None or intervals2 is None:
        raise ValueError("intervals1 and intervals2 cannot be None")
    assert isinstance(intervals1, pd.DataFrame)
    assert isinstance(intervals2, pd.DataFrame)
    if _is_2d_intervals_df(intervals1) or _is_2d_intervals_df(intervals2):
        raise ValueError("Expecting 1D intervals while receiving 2D intervals")  # as R
    _check_intervals_strand(intervals1)
    _check_intervals_strand(intervals2)

    if len(intervals1) == 0:
        return None

    # R's gintervdiff sorts and unifies overlaps (incl. touching) on both
    # operands before the difference; mirror that so non-canonic (e.g.
    # rbind-ed) inputs give the same result as in R.
    if len(intervals2) == 0:
        canon1 = gintervals_canonic(intervals1[['chrom', 'start', 'end']].copy())
        assert isinstance(canon1, pd.DataFrame)
        intervals1 = canon1[['chrom', 'start', 'end']]
        return _save_set_or_return(_sort_intervals(intervals1.copy()), intervals_set_out)

    # (the canonical forms go from the extension straight back to it, without a DataFrame
    # of each in between)
    cols1 = _canonic_columns(intervals1)
    cols2 = _canonic_columns(intervals2)

    _checkroot()
    # measured: 162 to 170 bytes an interval of the two sets at 4M to 18M, of which 45 (their canonic
    # copies) are held here
    _check_memory("gintervals_diff", len(cols1[1]) + len(cols2[1]), 120, "intervals")
    result = _pymisha.pm_intervals_diff(cols1, cols2)

    if result is None or len(result['chrom']) == 0:
        return None

    out = _pandas.DataFrame(result)
    if intervals_set_out is not None:
        gintervals_save(out, intervals_set_out)
        return None
    return out


class _RowMapping(_numpy.ndarray):
    """The ``mapping`` in a DataFrame's ``attrs``: an array, whose comparison pandas can use.

    ``pandas.concat`` keeps the ``attrs`` its frames share, for which it takes the truth of
    ``attrs == attrs``; that of a plain array comparison is an error. Here arrays of different
    shapes are not equal, and the truth of an array is that of all its elements. Everything
    else, elementwise comparison included, is as for an array.
    """

    def __eq__(self, other: Any) -> Any:
        if isinstance(other, _numpy.ndarray) and other.shape != self.shape:
            return False
        return super().__eq__(other)

    def __ne__(self, other: Any) -> Any:
        if isinstance(other, _numpy.ndarray) and other.shape != self.shape:
            return True
        return super().__ne__(other)

    __hash__ = None  # type: ignore[assignment]

    def __bool__(self) -> bool:
        return bool(_numpy.asarray(self).all())


def gintervals_canonic(
    intervals: pd.DataFrame | str,
    unify_touching_intervals: bool = True,
) -> pd.DataFrame | None:
    """
    Convert intervals to canonical form.

    Sorts intervals and merges overlapping ones. If
    ``unify_touching_intervals`` is True, adjacent intervals (where one's
    end equals another's start) are also merged. The result has no overlaps
    and is properly sorted.

    A ``mapping`` attribute is attached to the result DataFrame mapping
    each original interval to the 1-based row of its canonical interval, as
    R's ``mapping`` attribute: ``result.attrs['mapping']``.

    Parameters
    ----------
    intervals : DataFrame
        Intervals to canonicalize (chrom, start, end).
    unify_touching_intervals : bool, default True
        Whether to merge touching (end == start) intervals.

    Returns
    -------
    DataFrame or None
        Canonical intervals with ``mapping`` attribute, or ``None`` if
        input is empty.

    See Also
    --------
    gintervals_union : Union of two interval sets (implicitly canonicalizes).
    gintervals_intersect : Intersection of two interval sets.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals("1", [0, 200, 100], [150, 300, 250])
    >>> result = pm.gintervals_canonic(intervs)
    >>> result  # doctest: +SKIP
    >>> result.attrs['mapping']  # doctest: +SKIP
    """
    intervals = _resolve_intervals(intervals)
    if intervals is None:
        raise ValueError("intervals cannot be None")
    assert isinstance(intervals, pd.DataFrame)
    _check_flag(unify_touching_intervals, "unify_touching_intervals",
                "unify_touching_intervals argument must be True or False")
    if len(intervals) == 0:
        return None

    _checkroot()

    if _is_2d_intervals_df(intervals):
        return _gintervals_canonic_2d(intervals)

    canon = _canonic_1d(intervals, unify_touching_intervals)
    if canon is None:
        return None
    result_dict, mapping = canon

    result = _pandas.DataFrame(result_dict)
    # 1-based, as R's "mapping" attribute
    result.attrs['mapping'] = (_numpy.asarray(mapping, dtype=_numpy.int64) + 1).view(_RowMapping)
    return result


def _canonic_1d(intervals: pd.DataFrame, unify_touching_intervals: bool = True) -> tuple[dict[str, Any], Any] | None:
    """The canonical form of 1D intervals (not empty, with a database loaded) as the extension
    returns it: the chrom, start and end arrays of the result, and for each interval the
    0-based row of its canonical interval. None when the result is empty."""
    # the strand is not used, but as in R a boolean column, a missing strand or a bad label
    # is an error
    _check_intervals_strand(intervals)

    # measured: 106 to 128 bytes an interval at 2M to 9M
    _check_memory("gintervals_canonic", len(intervals), 130, "intervals")
    # Use C++ for the heavy lifting (sort + merge + mapping)
    cpp_result = _pymisha.pm_intervals_canonic(
        _intervals_to_cpp(intervals),
        unify_touching_intervals
    )

    if cpp_result is None:
        return None

    result_dict, mapping = cpp_result

    if len(result_dict['chrom']) == 0:
        return None
    return result_dict, mapping


def _canonic_columns(intervals: pd.DataFrame) -> list[Any]:
    """The canonical form of the chrom, start and end columns of 1D intervals (not empty), as
    the extension takes intervals: what gintervals_canonic makes of a frame of those columns."""
    if not {'chrom', 'start', 'end'}.issubset(intervals.columns):
        intervals = intervals[['chrom', 'start', 'end']]   # the error of a missing column
    _checkroot()
    _check_memory("gintervals_canonic", len(intervals), 130, "intervals")
    cpp_result = _pymisha.pm_intervals_canonic(_intervals_to_cpp(intervals), True)
    assert cpp_result is not None
    cols = cpp_result[0]
    assert len(cols['chrom'])
    return [_COLNAMES_1D, cols['chrom'], cols['start'], cols['end']]


def _gintervals_canonic_2d(intervals: pd.DataFrame) -> pd.DataFrame:
    """R's gintervals.canonic of 2D intervals: nothing is merged, the intervals are
    sorted by chromosome pair as R sorts them and must not overlap. Only the six
    coordinate columns are kept, and ``mapping`` gives each input row its 1-based
    row in the result."""
    np = _numpy
    _verify_2d_intervals(intervals)
    n = len(intervals)
    cols: dict[str, Any] = {}
    cids = []
    for k in ("1", "2"):
        chroms = _normalize_chroms(_chrom_names(intervals[f"chrom{k}"], f"chrom{k}").tolist())
        codes, uniques = _pandas.factorize(np.asarray(chroms, dtype=object))
        cids.append(np.asarray(_pymisha.pm_chrom_ids(list(uniques)), dtype=np.int64)[codes])
        cols[f"chrom{k}"] = np.asarray(chroms, dtype=object)
        cols[f"start{k}"] = intervals[f"start{k}"].to_numpy(dtype=np.int64)
        cols[f"end{k}"] = intervals[f"end{k}"].to_numpy(dtype=np.int64)
    order = np.asarray(_pymisha.pm_r_2d_sort_order(cids[0], cids[1]), dtype=np.int64)
    result = _pandas.DataFrame({c: cols[c][order] for c in ("chrom1", "start1", "end1", "chrom2", "start2", "end2")})
    _pymisha.pm_verify_no_overlaps_2d(cids[0][order], result["start1"].to_numpy(), result["end1"].to_numpy(),
                                      cids[1][order], result["start2"].to_numpy(), result["end2"].to_numpy())
    mapping = np.empty(n, dtype=np.int64)
    mapping[order] = np.arange(1, n + 1)
    result.attrs['mapping'] = mapping.view(_RowMapping)
    return result


def gintervals_covered_bp(intervals: pd.DataFrame | str, src: pd.DataFrame | str | None = None) -> int:
    """
    Compute total basepairs covered by intervals.

    Overlapping intervals are merged before counting to avoid double-counting.
    When *src* is provided, only the portion of *intervals* that overlaps
    *src* is counted.

    Parameters
    ----------
    intervals : DataFrame or str
        Interval set with columns: chrom, start, end.  A string is
        interpreted as a saved interval-set name.
    src : DataFrame, str, or None, default None
        If provided, restrict counting to the intersection of *intervals*
        with *src*.

    Returns
    -------
    int
        Total number of basepairs covered

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals("1", [0, 200], [300, 600])
    >>> pm.gintervals_covered_bp(intervs)  # 0-300 + 200-600 = 600 (overlaps merged)
    600

    See Also
    --------
    gintervals_coverage_fraction : Fraction of genomic space covered.
    gintervals_canonic : Merge overlapping intervals.
    gintervals : Create a set of 1D intervals.
    """
    intervals = _resolve_intervals(intervals)
    _check_intervals_strand(intervals)
    if src is not None:
        src = _resolve_intervals(src)
        intervals = gintervals_intersect(intervals, src)
        if intervals is None:
            return 0
    if intervals is None:
        raise ValueError("intervals cannot be None")
    if len(intervals) == 0:
        return 0

    _checkroot()
    _check_memory("gintervals_covered_bp", len(intervals), 130, "intervals")     # as gintervals_canonic
    return int(_pymisha.pm_intervals_covered_bp(
        _intervals_to_cpp(intervals)
    ))


def gintervals_coverage_fraction(
    intervals1: pd.DataFrame | str,
    intervals2: pd.DataFrame | str | None = None,
) -> float:
    """
    Calculate the fraction of genomic space covered by intervals.

    Returns the fraction of *intervals2* (or the entire genome when
    *intervals2* is ``None``) that is covered by *intervals1*. Overlapping
    intervals in either set are unified before calculation.

    Parameters
    ----------
    intervals1 : DataFrame
        The covering set of 1D intervals (chrom, start, end).
    intervals2 : DataFrame or None, default None
        The reference space to measure against. ``None`` means the
        entire genome.

    Returns
    -------
    float
        A value between 0.0 and 1.0 representing the fraction of
        *intervals2* (or the genome) covered by *intervals1*.

    See Also
    --------
    gintervals_covered_bp : Total base pairs covered by intervals.
    gintervals_intersect : Intersection of two interval sets.
    gintervals_all : Return full-genome intervals.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs1 = pm.gintervals("1", 0, 100000)
    >>> intervs2 = pm.gintervals(["1", "2"], 0, [100000, 100000])
    >>> pm.gintervals_coverage_fraction(intervs1, intervs2)  # doctest: +SKIP
    >>> pm.gintervals_coverage_fraction(intervs1)  # doctest: +SKIP
    """
    intervals1 = _resolve_intervals(intervals1)
    if intervals2 is not None:
        intervals2 = _resolve_intervals(intervals2)
    _check_intervals_strand(intervals1)
    _check_intervals_strand(intervals2)
    if intervals1 is None:
        raise ValueError("intervals1 cannot be None")
    if len(intervals1) == 0:
        return 0.0
    if intervals2 is None:
        intervals2 = gintervals_all()
    if len(intervals2) == 0:
        return 0.0

    total_bp = gintervals_covered_bp(intervals2)
    if total_bp == 0:
        return 0.0

    intersection = gintervals_intersect(intervals1, intervals2)
    if intersection is None or len(intersection) == 0:
        return 0.0

    covered_bp = gintervals_covered_bp(intersection)
    return covered_bp / total_bp


_NEIGHBORS_2D_BRUTE_LIMIT = 100_000_000


def _neighbors_2d_via_cpp_nn(
    i1: pd.DataFrame,
    i2: pd.DataFrame,
    maxneighbors: int,
    mindist1: int,
    maxdist1: int,
    mindist2: int,
    maxdist2: int,
    na_if_notfound: bool,
) -> pd.DataFrame | None:
    """Unbounded / huge-input 2D NN: build a C++ MemQuadTree per chrom-pair
    and call the NN iterator binding (R parity).

    The bounded path uses _quadtree.QuadTree's expanded-rect query, which
    is faster for tiny inputs.  This path scales to multi-million rect
    inputs that would blow the brute-force budget; it is also correct
    for bounded windows (we pass mindist/maxdist through and the NN
    iterator early-breaks at the Manhattan cutoff).
    """
    np = _numpy

    qx1 = i1["start1"].to_numpy(np.int64)
    qy1 = i1["start2"].to_numpy(np.int64)
    qx2 = i1["end1"].to_numpy(np.int64)
    qy2 = i1["end2"].to_numpy(np.int64)
    tx1 = i2["start1"].to_numpy(np.int64)
    ty1 = i2["start2"].to_numpy(np.int64)
    tx2 = i2["end1"].to_numpy(np.int64)
    ty2 = i2["end2"].to_numpy(np.int64)

    g1_idx = i1.groupby(["chrom1", "chrom2"], observed=True).indices
    g2_idx = i2.groupby(["chrom1", "chrom2"], observed=True).indices

    out_q: list[int] = []
    out_t: list[int] = []
    out_d1: list[float] = []
    out_d2: list[float] = []

    queries_with_any_match: set[int] = set()

    for key, q_pos in g1_idx.items():
        t_pos = g2_idx.get(key)
        if t_pos is None or len(t_pos) == 0:
            continue
        q_pos_arr = np.asarray(q_pos, dtype=np.int64)
        t_pos_arr = np.asarray(t_pos, dtype=np.int64)
        try:
            res = _pymisha.pm_neighbors_2d(
                qx1[q_pos_arr], qy1[q_pos_arr], qx2[q_pos_arr], qy2[q_pos_arr],
                tx1[t_pos_arr], ty1[t_pos_arr], tx2[t_pos_arr], ty2[t_pos_arr],
                int(maxneighbors),
                int(mindist1), int(maxdist1),
                int(mindist2), int(maxdist2),
            )
        except _pymisha.error as e:
            raise _pymisha.error(f"intervals2 on {key[0]} x {key[1]}: {e}") from None
        if len(res["q_local_idx"]) == 0:
            continue
        q_local = res["q_local_idx"]
        t_local = res["t_local_idx"]
        d1_arr = res["dist1"]
        d2_arr = res["dist2"]
        q_global = q_pos_arr[q_local]
        t_global = t_pos_arr[t_local]
        for j in range(len(q_global)):
            out_q.append(int(q_global[j]))
            out_t.append(int(t_global[j]))
            out_d1.append(float(d1_arr[j]))
            out_d2.append(float(d2_arr[j]))
            queries_with_any_match.add(int(q_global[j]))
        _verify_neighbors_size(len(out_q))

    # NA-if-notfound: every query in i1 that produced zero matches.
    if na_if_notfound:
        for j in range(len(i1)):
            if j not in queries_with_any_match:
                out_q.append(j)
                out_t.append(-1)
                out_d1.append(float("nan"))
                out_d2.append(float("nan"))
        _verify_neighbors_size(len(out_q))

    if not out_q:
        return None

    # Sort by R's IntervNeighbor2D order: (id1, |dist1+dist2|, the neighbor's start1, end1,
    # start2, end2, id2)
    order = sorted(
        range(len(out_q)),
        key=lambda i: (
            out_q[i],
            abs((out_d1[i] + out_d2[i]) if out_t[i] >= 0 else 0.0),
            *_neighbor_2d_coords(out_t[i], tx1, tx2, ty1, ty2),
            out_t[i],
        ),
    )
    id1_arr = [out_q[i] for i in order]
    id2_arr = [out_t[i] for i in order]
    d1_arr = [out_d1[i] for i in order]
    d2_arr = [out_d2[i] for i in order]

    # Build the output mirroring the bounded path (same column-rename and
    # final DataFrame shape).
    left = i1.iloc[id1_arr].reset_index(drop=True)
    used = set(i1.columns)
    rename2: dict[str, str] = {}
    for col in i2.columns:
        new = col
        while new in used:
            new = new + "1"
        rename2[col] = new
        used.add(new)
    # For NA rows, take the first i2 row as a template and overwrite to NA.
    if i2.shape[0] > 0:
        right = i2.iloc[[max(k, 0) for k in id2_arr]].reset_index(drop=True).rename(columns=rename2)
        mask = _numpy.asarray(id2_arr) < 0
        if mask.any():
            for col in rename2.values():
                if pd.api.types.is_numeric_dtype(right[col]):   # (a boolean column too)
                    _set_missing(right, [col], mask)
                else:
                    right.loc[mask, col] = pd.NA
    else:
        right = pd.DataFrame()
    res_df = pd.concat([left, right], axis=1)
    res_df["dist1"] = d1_arr
    res_df["dist2"] = d2_arr
    return res_df


def _verify_neighbors_size(n: int) -> None:
    """R's check of a 2D neighbors result of n rows (the neighbors kept and the rows of queries
    with none) against CONFIG['max_data_size']: R stops at the first row over the limit."""
    limit = _config_limit("max_data_size")
    if n > limit:
        _pymisha.pm_verify_max_data_size(limit + 1)
    # measured: 435 to 549 bytes a row at 100,000, of which the lists of the rows hold about 150
    _check_memory("gintervals_neighbors", n, 400)


def _neighbor_2d_coords(k: int, x1: Any, x2: Any, y1: Any, y2: Any) -> tuple[int, int, int, int]:
    """The coordinates of neighbor row *k* (start1, end1, start2, end2) by which 2D neighbors at
    the same distance are ordered; (0, 0, 0, 0) for a query with no neighbor (k < 0)."""
    if k < 0:
        return (0, 0, 0, 0)
    return (int(x1[k]), int(x2[k]), int(y1[k]), int(y2[k]))


def _neighbors_2d(
    i1: pd.DataFrame,
    i2: pd.DataFrame,
    maxneighbors: int,
    mindist1: float,
    maxdist1: float,
    mindist2: float,
    maxdist2: float,
    na_if_notfound: bool,
) -> pd.DataFrame | None:
    """2D nearest-neighbor search between two 2D-interval sets (R parity).

    For each rectangle of *i1*, finds up to *maxneighbors* rectangles of *i2* on
    the SAME chrom-pair whose per-axis unsigned gaps ``(dist1, dist2)`` lie in
    ``[mindist1, maxdist1] x [mindist2, maxdist2]``, the nearest by Manhattan
    distance ``dist1 + dist2``, ties broken by the neighbor's ``(start1, end1,
    start2, end2)`` and then by its row.  Mirrors R's ``gfind_neighbors`` 2D
    branch; the result is sorted by ``(query index, dist1 + dist2, start1, end1,
    start2, end2, target index)``.

    A bounded distance window uses the in-memory quadtree (expanded-rectangle
    query); an unbounded window (the default ``maxdist = 1e9`` sentinel) falls
    back to a per-chrom-pair brute force and raises ``NotImplementedError`` when
    that would exceed a safety budget (a scalable quadtree NN iterator for huge
    unbounded sets is not yet ported).
    """
    from ._quadtree import QuadTree

    # R parity: callers can hand 2D inputs whose chrom names are mixed (one
    # side carries a ``chr`` prefix the DB doesn't store, or vice versa).  The
    # downstream per-chrom-pair grouping is a literal string compare, so
    # normalise both sides first (mirrors `gintervals_neighbors` 1D behaviour
    # via `_df2pymisha`'s implicit normalisation).
    _verify_2d_intervals(i1)
    _verify_2d_intervals(i2)
    i1 = _normalize_interval_df(i1.copy())
    i2 = _normalize_interval_df(i2.copy())

    np = _numpy
    _BIG = 1e9
    bounded = maxdist1 < _BIG and maxdist2 < _BIG

    def _axis_gap(qa1: int, qa2: int, ta1: int, ta2: int) -> int:
        if qa1 >= ta2:
            return qa1 - ta2
        if qa2 <= ta1:
            return ta1 - qa2
        return 0

    c1q = _chrom_names(i1["chrom1"], "chrom1").to_numpy()
    c2q = _chrom_names(i1["chrom2"], "chrom2").to_numpy()
    qx1 = i1["start1"].to_numpy(np.int64)
    qx2 = i1["end1"].to_numpy(np.int64)
    qy1 = i1["start2"].to_numpy(np.int64)
    qy2 = i1["end2"].to_numpy(np.int64)

    tx1 = i2["start1"].to_numpy(np.int64)
    tx2 = i2["end1"].to_numpy(np.int64)
    ty1 = i2["start2"].to_numpy(np.int64)
    ty2 = i2["end2"].to_numpy(np.int64)
    g2_indices = i2.groupby(["chrom1", "chrom2"], observed=True).indices

    # Unbounded windows (and large bounded ones): use the C++ NN iterator
    # per chrom-pair (Phase NN of KICKOFF-5 deferred backlog).
    if not bounded:
        return _neighbors_2d_via_cpp_nn(
            i1, i2,
            int(maxneighbors),
            int(mindist1), int(maxdist1),
            int(mindist2), int(maxdist2),
            na_if_notfound,
        )

    pair_tree: dict[tuple, Any] = {}

    def _candidates(key: tuple, j: int) -> Any:
        t_pos = g2_indices.get(key)
        if t_pos is None:
            return None
        if not bounded:
            return t_pos
        tree = pair_tree.get(key)
        if tree is None:
            bx = int(max(int(tx2[t_pos].max()), int(qx2.max()))) + 1
            by = int(max(int(ty2[t_pos].max()), int(qy2.max()))) + 1
            tree = QuadTree(0, 0, bx, by, is_points=False)
            for k in t_pos:
                tree.insert((int(tx1[k]), int(ty1[k]), int(tx2[k]), int(ty2[k]), 0.0))
            # Map local quadtree object index -> global i2 index.
            pair_tree[key] = (tree, np.asarray(t_pos, dtype=np.int64))
            tree, t_pos_arr = pair_tree[key]
        else:
            tree, t_pos_arr = tree
        ex1 = int(qx1[j]) - int(maxdist1) - 1
        ey1 = int(qy1[j]) - int(maxdist2) - 1
        ex2 = int(qx2[j]) + int(maxdist1) + 1
        ey2 = int(qy2[j]) + int(maxdist2) + 1
        local = tree.query(ex1, ey1, ex2, ey2)
        return t_pos_arr[local] if len(local) else np.empty(0, dtype=np.int64)

    out_id1: list[int] = []
    out_id2: list[int] = []
    out_d1: list[float] = []
    out_d2: list[float] = []

    for j in range(len(i1)):
        key = (c1q[j], c2q[j])
        cands = _candidates(key, j)
        kept: list[tuple[int, int, int, int, int, int, int, int]] = []
        if cands is not None:
            for k in cands:
                k = int(k)
                d1 = _axis_gap(int(qx1[j]), int(qx2[j]), int(tx1[k]), int(tx2[k]))
                d2 = _axis_gap(int(qy1[j]), int(qy2[j]), int(ty1[k]), int(ty2[k]))
                if mindist1 <= d1 <= maxdist1 and mindist2 <= d2 <= maxdist2:
                    kept.append((d1 + d2, int(tx1[k]), int(tx2[k]), int(ty1[k]), int(ty2[k]), k, d1, d2))
        # the nearest by dist1 + dist2, ties by the neighbor's coordinates, then its row (R 5.17)
        kept.sort(key=lambda t: t[:6])
        if kept:
            for (_m, _x1, _x2, _y1, _y2, k, d1, d2) in kept[:maxneighbors]:
                out_id1.append(j)
                out_id2.append(k)
                out_d1.append(float(d1))
                out_d2.append(float(d2))
        elif na_if_notfound:
            out_id1.append(j)
            out_id2.append(-1)
            out_d1.append(float("nan"))
            out_d2.append(float("nan"))
        _verify_neighbors_size(len(out_id1))

    if not out_id1:
        return None

    # Sort by R's IntervNeighbor2D order: (id1, |dist1+dist2|, the neighbor's start1, end1,
    # start2, end2, id2)
    order = sorted(
        range(len(out_id1)),
        key=lambda i: (
            out_id1[i],
            abs((out_d1[i] + out_d2[i]) if out_id2[i] >= 0 else 0.0),
            *_neighbor_2d_coords(out_id2[i], tx1, tx2, ty1, ty2),
            out_id2[i],
        ),
    )
    id1_arr = [out_id1[i] for i in order]
    id2_arr = [out_id2[i] for i in order]
    d1_arr = [out_d1[i] for i in order]
    d2_arr = [out_d2[i] for i in order]

    # Build the output: i1 columns, then i2 columns (collisions get a "1"
    # suffix, R make.unique style), then dist1, dist2.
    left = i1.iloc[id1_arr].reset_index(drop=True)
    used = set(i1.columns)
    rename2: dict[str, str] = {}
    for col in i2.columns:
        new = col
        while new in used:
            new = new + "1"
        rename2[col] = new
        used.add(new)
    has_na = any(t < 0 for t in id2_arr)
    safe_id2 = [t if t >= 0 else 0 for t in id2_arr]
    right = i2.iloc[safe_id2].reset_index(drop=True).rename(columns=rename2)
    out = _pandas.concat([left, right], axis=1)
    if has_na:
        na_mask = _numpy.array([t < 0 for t in id2_arr])
        _set_missing(out, list(rename2.values()), na_mask)
    out["dist1"] = d1_arr
    out["dist2"] = d2_arr
    return out.reset_index(drop=True)


def _set_missing(df: pd.DataFrame, cols: list[Any], rows: Any) -> None:
    """Sets the columns of the masked rows to missing. Integers become floats (NaN), and booleans
    pandas' nullable boolean (NA, as R's logical; the dtype gintervals_load gives a logical
    column with NA)."""
    for col in cols:
        if df[col].dtype.kind in "iu":
            df[col] = df[col].astype(float)
        elif df[col].dtype == bool:
            df[col] = df[col].astype("boolean")
        df.loc[rows, col] = _numpy.nan


def gintervals_neighbors(
    intervals1: pd.DataFrame | str,
    intervals2: pd.DataFrame | str,
    maxneighbors: int = 1,
    mindist: float = -1e9,
    maxdist: float = 1e9,
    mindist1: float = -1e9,
    maxdist1: float = 1e9,
    mindist2: float = -1e9,
    maxdist2: float = 1e9,
    na_if_notfound: bool = False,
    use_intervals1_strand: bool = False,
    warn_ignored_strand: bool = True,
    intervals_set_out: str | None = None,
) -> pd.DataFrame | None:
    """
    Find nearest neighbors between two sets of intervals.

    For each interval in intervals1, finds the closest intervals from intervals2.
    Distance directionality can be determined by either the strand of the target
    intervals (intervals2, default) or the query intervals (intervals1).

    Parameters
    ----------
    intervals1 : DataFrame
        Query intervals with columns 'chrom', 'start', 'end' (and optionally 'strand').
    intervals2 : DataFrame
        Target intervals to search for neighbors.
    maxneighbors : int, default 1
        Maximum number of neighbors to return per query interval.
    mindist, maxdist : float, default -1e9 and 1e9
        Range of the 1D distance, both ends included. The distance is the
        number of bases between the two intervals: 0 when they overlap or
        touch, and with a sign only where a strand gives it one. By default
        the strand is that of the target (*intervals2*): positive when the
        query lies downstream of the target in the target's direction,
        negative when it lies upstream. When *intervals2* has no ``strand``
        column the distance is never negative. See *use_intervals1_strand*
        for the other rule. Not used with 2D intervals.
    mindist1, maxdist1, mindist2, maxdist2 : float, optional
        Ranges of the distance along the first and along the second axis of
        **2D** intervals. 2D distances have no sign. The neighbors of a query
        are ranked by the sum of the two distances, which are returned as
        ``dist1`` and ``dist2``. Not used with 1D intervals.
    na_if_notfound : bool, default False
        If True, include queries with no neighbors, with missing values in the
        columns of *intervals2* and ``dist``: NaN (integer columns become
        float), or NA in a column of booleans, which gets pandas' nullable
        ``"boolean"`` dtype.
    use_intervals1_strand : bool, default False
        If True, the sign of the distance follows the strand of the query
        (*intervals1*) instead: positive when the target lies downstream of
        the query, negative when it lies upstream, on either strand. So the
        target of a positive distance is to the right of a + strand query and
        to the left of a - strand one. A query set without a ``strand`` column
        counts as + strand; a numeric strand must be 1 or -1.
    warn_ignored_strand : bool, default True
        Emit a warning when ``intervals1`` carries a ``strand`` column and
        ``use_intervals1_strand=False`` (the strand would be silently
        ignored otherwise).
    intervals_set_out : str, optional
        Name of an interval set to write the result into. When supplied,
        the result is saved with ``gintervals_save(...)`` and the function
        returns ``None``.

    Returns
    -------
    DataFrame or None
        DataFrame with query and neighbor coordinates plus a ``dist`` column
        (``dist1`` and ``dist2`` for 2D intervals).
        ``None`` if no neighbors are found, or if *intervals_set_out* was
        provided.

    Raises
    ------
    ValueError
        If an interval of either set has ``start >= end``, a negative start or
        an end past its chromosome.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> query = pm.gintervals("1", [5000], [5100])
    >>> targets = pm.gintervals("1", [3000, 7000], [3100, 7100])
    >>> pm.gintervals_neighbors(query, targets)  # doctest: +SKIP

    See Also
    --------
    gintervals_neighbors_upstream : Find upstream neighbors only.
    gintervals_neighbors_downstream : Find downstream neighbors only.
    gintervals_neighbors_directional : Find both upstream and downstream.
    gintervals_annotate : Annotate intervals with nearest-neighbor columns.
    """
    intervals1 = _resolve_intervals(intervals1)
    intervals2 = _resolve_intervals(intervals2)
    # 2D track names (e.g. "test.generated_2d_5"): _resolve_intervals only
    # handles named intervals SETS; for 2D track names we materialize their
    # rectangles via gextract over the 2D ALLGENOME(full) scope.  R parity:
    # gintervals.neighbors(track_2d, ...) loads the track's rectangles.
    def _resolve_2d_track_name(x):
        if not isinstance(x, str):
            return x
        from .tracks import _track_core_info, gtrack_exists
        if not gtrack_exists(x):
            return x
        info = _track_core_info(x, brief=True)
        if int(info.get("dimensions", 1) or 1) != 2:
            return x
        from .extract import gextract
        scope = _gintervals_2d_all("full")
        df = gextract(x, scope)
        if df is None:
            return x
        return df[["chrom1", "start1", "end1", "chrom2", "start2", "end2"]].copy()

    intervals1 = _resolve_2d_track_name(intervals1)
    intervals2 = _resolve_2d_track_name(intervals2)
    _checkroot()

    if intervals1 is None:
        raise ValueError("intervals1 cannot be None")
    if intervals2 is None:
        raise ValueError("intervals2 cannot be None")

    maxneighbors = _maxneighbors_arg(maxneighbors)
    _check_flag(na_if_notfound, "na_if_notfound")
    _check_flag(use_intervals1_strand, "use_intervals1_strand")

    if _is_2d_intervals_df(intervals1) or _is_2d_intervals_df(intervals2):
        if not (_is_2d_intervals_df(intervals1) and _is_2d_intervals_df(intervals2)):
            raise ValueError("Cannot intermix 1D and 2D intervals")
        mindist1, maxdist1 = _dist_arg(mindist1, "mindist1"), _dist_arg(maxdist1, "maxdist1")
        mindist2, maxdist2 = _dist_arg(mindist2, "mindist2"), _dist_arg(maxdist2, "maxdist2")
        if mindist1 > maxdist1 or mindist2 > maxdist2:
            raise ValueError("mindist exceeds maxdist")
        # R returns NULL when an upper bound is negative.
        if maxdist1 < 0 or maxdist2 < 0 or len(intervals1) == 0:
            return None
        df = _neighbors_2d(
            intervals1, intervals2, int(maxneighbors),
            float(mindist1), float(maxdist1), float(mindist2), float(maxdist2),
            na_if_notfound,
        )
        if intervals_set_out is not None:
            if df is not None and len(df) > 0:
                gintervals_save(df, intervals_set_out)
            return None
        return df

    if mindist1 != -1e9 or maxdist1 != 1e9 or mindist2 != -1e9 or maxdist2 != 1e9:
        # R behaviour: for 1D input these are accepted but unused; we mirror
        # that rather than erroring so R-script ports work.
        pass

    mindist, maxdist = _dist_arg(mindist, "mindist"), _dist_arg(maxdist, "maxdist")
    if mindist > maxdist:
        raise ValueError("mindist must be <= maxdist")

    if (
        warn_ignored_strand
        and not use_intervals1_strand
        and isinstance(intervals1, _pandas.DataFrame)
        and "strand" in intervals1.columns
    ):
        import warnings as _warnings
        _warnings.warn(
            "intervals1 contains a 'strand' column that will be ignored for "
            "distance calculation. Set use_intervals1_strand=True to use it, "
            "or warn_ignored_strand=False to suppress this warning.",
            stacklevel=2,
        )

    # as R reads both sets: a boolean strand column, a missing strand or a label other than
    # "+", "-", ".", "*" or "" is an error whether or not the strand is used
    labels = []
    for df in (intervals1, intervals2):
        lab = None
        if isinstance(df, _pandas.DataFrame) and "strand" in df.columns:
            _check_strand_column(df["strand"])
            lab = _str2strand_values(df["strand"])
        labels.append(lab)

    # The C++ reads numeric strands: labels are passed as numbers and each output row gets
    # its own label back through __pm_row (intervals1) or __pm_row2 (intervals2).
    strand_col = None  # (position, row column position, original values) of intervals1's labels
    if isinstance(intervals1, _pandas.DataFrame) and "strand" in intervals1.columns:
        orig = intervals1["strand"]
        if use_intervals1_strand:
            mapped = _r_strand_values(orig)
        else:
            mapped = orig if labels[0] is None else _pandas.Series(labels[0], index=orig.index)
        if mapped is not orig:
            strand_col = (list(intervals1.columns).index("strand"), len(intervals1.columns), orig)
            intervals1 = intervals1.assign(strand=mapped, __pm_row=_numpy.arange(len(intervals1)))
    strand_col2 = None  # the same for intervals2, whose strand signs the distance
    if labels[1] is not None:
        orig2 = intervals2["strand"]
        strand_col2 = (list(intervals2.columns).index("strand"), len(intervals2.columns), orig2)
        intervals2 = intervals2.assign(strand=labels[1], __pm_row2=_numpy.arange(len(intervals2)))

    if len(intervals1) == 0:
        if intervals_set_out is not None:
            return None
        return None
    if len(intervals2) == 0 and not na_if_notfound:
        if intervals_set_out is not None:
            return None
        return None

    if (len(intervals1) + len(intervals2) >= _NEIGHBORS_BY_ROWS_MIN
            and _rows_takeable(intervals1) and _rows_takeable(intervals2)):
        df = _neighbors_by_rows(intervals1, intervals2, int(maxneighbors), float(mindist), float(maxdist),
                                int(na_if_notfound), int(use_intervals1_strand))
    else:
        # the database's chrom names in the output (chr1, not an alias such as "1"), as in R
        intervals1 = intervals1.assign(chrom=_normalize_chroms(_chrom_names(intervals1["chrom"]).tolist()))
        if len(intervals2):
            intervals2 = intervals2.assign(chrom=_normalize_chroms(_chrom_names(intervals2["chrom"]).tolist()))

        for df in (intervals1, intervals2):
            _refuse_invalid_coords(df["start"].to_numpy(), df["end"].to_numpy())
        result = _pymisha.pm_find_neighbors(
            _df2pymisha(intervals1),
            _df2pymisha(intervals2),
            int(maxneighbors),
            float(mindist),
            float(maxdist),
            int(na_if_notfound),
            int(use_intervals1_strand)
        )

        df = _pymisha2df(result)
    if strand_col2 is not None and df is not None:
        n1 = len(intervals1.columns)
        pos, row_pos, orig = n1 + strand_col2[0], n1 + strand_col2[1], strand_col2[2]
        rows = df.iloc[:, row_pos].to_numpy(dtype=float)  # -1 (or NaN) where a query has no neighbor
        found = rows >= 0
        vals = _numpy.full(len(df), _numpy.nan, dtype=object)
        vals[found] = orig.to_numpy(dtype=object)[rows[found].astype(_numpy.int64)]
        df.isetitem(pos, _pandas.Series(vals, index=df.index, dtype=orig.dtype))
        df = df.iloc[:, [i for i in range(df.shape[1]) if i != row_pos]]
    if strand_col is not None and df is not None:
        pos, row_pos, orig = strand_col
        rows = df.iloc[:, row_pos].to_numpy(dtype=_numpy.int64)
        df.isetitem(pos, _pandas.Series(orig.to_numpy()[rows], index=df.index, dtype=orig.dtype))
        df = df.iloc[:, [i for i in range(df.shape[1]) if i != row_pos]]
        intervals1 = intervals1.drop(columns="__pm_row")

    if (
        na_if_notfound
        and df is not None
        and len(df) > 0
        and isinstance(intervals1, _pandas.DataFrame)
    ):
        # The C++ layer stores a -1 long sentinel for the target start/end of
        # rows with no neighbor (it can't put NaN in an int column). R misha
        # returns NaN there, so coerce those coordinates to NaN to match.
        # Not-found rows are exactly those whose distance, the last column, is NaN.
        n_left = len(intervals1.columns)
        target_cols = list(df.columns[n_left:-1])  # intervals2 cols (excl. dist)
        if target_cols:
            notfound = df.iloc[:, -1].isna()
            if notfound.any():
                _set_missing(df, target_cols, notfound)

    if intervals_set_out is not None:
        if df is not None and len(df) > 0:
            gintervals_save(df, intervals_set_out)
        return None
    return df


# The dtype pandas gives a column made of str objects: a pandas string column of this dtype
# comes back from the extension with the same dtype
_INFERRED_STR_DTYPE = _pandas.Series(["a"]).dtype
_TAKEABLE_DTYPES = (_numpy.dtype(_numpy.int64), _numpy.dtype(_numpy.float64), _numpy.dtype(bool))
# From this many intervals (of the two sets together) gintervals_neighbors takes the columns of
# its result from the sets by rows; for fewer, handing every column to the extension is quicker
_NEIGHBORS_BY_ROWS_MIN = 1024


def _rows_takeable(intervals: Any) -> bool:
    """Whether the columns of a neighbors result can be made from the rows of this 1D set,
    for the result to be what the extension makes of the whole set: int64 coordinates, a
    numeric strand, the other columns int64, float64, bool or pandas' own string dtype (the
    dtypes the extension returns as they are), and distinct column names that are strings."""
    if not isinstance(intervals, _pandas.DataFrame) or not intervals.columns.is_unique:
        return False
    int64 = _TAKEABLE_DTYPES[0]
    for name, dtype in intervals.dtypes.items():
        if type(name) is not str:
            return False
        if name == "chrom":
            continue
        if name in ("start", "end"):
            if dtype != int64:
                return False
        elif isinstance(dtype, _numpy.dtype):
            if dtype not in _TAKEABLE_DTYPES or (name == "strand" and dtype.kind == "b"):
                return False
        elif not (isinstance(dtype, _pandas.StringDtype) and dtype == _INFERRED_STR_DTYPE) or name == "strand":
            return False
    return {"chrom", "start", "end"}.issubset(intervals.columns)


def _neighbors_by_rows(
    intervals1: pd.DataFrame,
    intervals2: pd.DataFrame,
    maxneighbors: int,
    mindist: float,
    maxdist: float,
    na_if_notfound: int,
    use_intervals1_strand: int,
) -> pd.DataFrame | None:
    """The neighbors of two sets whose columns are ``_rows_takeable``: the extension gets the
    chromosomes, coordinates and strands only and returns which rows of the two sets each
    result row is made of, and the columns are taken from the sets by these rows. The frame
    is the one the extension builds when it is handed every column."""
    np = _numpy
    names1, codes1 = _normalized_chrom_codes(intervals1["chrom"])
    names2: list[str] = []
    codes2: Any = np.empty(0, dtype=np.intp)
    if len(intervals2):
        names2, codes2 = _normalized_chrom_codes(intervals2["chrom"])

    def coords(df: pd.DataFrame, names: list[str], codes: Any) -> list[Any]:
        cols = ["chrom", "start", "end"] + (["strand"] if "strand" in df.columns else [])
        name_arr = np.empty(len(names), dtype=object)
        name_arr[:] = names
        return [np.array(cols, dtype=object), [name_arr, codes], *(df[c].to_numpy() for c in cols[1:])]

    n1, n2 = len(intervals1.columns), len(intervals2.columns)
    found = _pymisha.pm_find_neighbors(
        coords(intervals1, names1, codes1), coords(intervals2, names2, codes2),
        maxneighbors, mindist, maxdist, na_if_notfound, use_intervals1_strand, 1, n1 + n2,
    )
    if found is None:
        return None
    rows1, rows2, dist = found
    missing = rows2 < 0
    any_missing = bool(missing.any())

    def strings(arr: Any) -> Any:
        # (strings that are all missing come from the extension as an array of NaN objects)
        if arr.isna().all():
            return np.full(len(arr), np.nan, dtype=object)
        return arr

    def taken(col: pd.Series, rows: Any, fill: bool) -> Any:
        if isinstance(col.dtype, np.dtype):
            values = col.to_numpy()
            if not fill:
                return values[rows]
            # no neighbor: -1 for an integer, NaN for a float, False for a bool
            none = -1 if values.dtype.kind == "i" else np.nan if values.dtype.kind == "f" else False
            if not len(values):
                return np.full(len(rows), none, dtype=values.dtype)
            out = values[rows]
            out[missing] = none
            return out
        if not len(col):
            return np.full(len(rows), np.nan, dtype=object)
        return strings(col.array.take(rows, allow_fill=fill))

    # the names: those of intervals1, those of intervals2 (with "1" appended to one that
    # intervals1 has too) and dist, a name already taken extended with "_" (_pymisha2df)
    cols1 = list(intervals1.columns)
    in1 = set(cols1)
    data: dict[str, Any] = {}

    def add(name: str, values: Any) -> None:
        while name in data:
            name += "_"
        data[name] = values

    for name in cols1:
        if name == "chrom":
            add(name, _shared._names_column(names1, codes1[rows1]))
        else:
            add(name, taken(intervals1[name], rows1, False))
    for name in intervals2.columns:
        out_name = name + "1" if name in in1 else name
        if name == "chrom":
            if len(names2):
                chrom_rows = codes2[rows2]
                if any_missing:
                    chrom_rows[missing] = -1
                add(out_name, strings(_pandas.Series(names2).array.take(chrom_rows, allow_fill=any_missing)))
            else:
                add(out_name, np.full(len(rows2), np.nan, dtype=object))
        else:
            add(out_name, taken(intervals2[name], rows2, any_missing))
    add("dist", dist)
    return _pandas.DataFrame(data)


def _r_strand_values(col: _pandas.Series) -> _pandas.Series:
    """A strand column as R's gintervals.neighbors reads it (get_strand_value):
    labels (strings or a Categorical, read by its labels, already checked by
    _str2strand_values) "-" is -1 and any other is 1, a number among them read as
    its label ("-1" is -1); numbers must be -1 or 1. Returns *col* itself when it
    is already numeric."""
    if isinstance(col.dtype, _pandas.CategoricalDtype) or col.dtype == object or _pandas.api.types.is_string_dtype(col):
        def label(v: Any) -> Any:  # a number's label is R's as.character of it ("-1", not "-1.0")
            return f"{v:g}" if isinstance(v, (int, float, _numpy.number)) and not isinstance(v, bool) else v
        labels = col.astype(object).to_numpy()
        return _pandas.Series([-1 if label(v) in ("-", "-1") else 1 for v in labels], index=col.index)
    vals = col.to_numpy()
    bad = _numpy.flatnonzero(~_numpy.isin(_numpy.trunc(vals), (-1, 1)))
    if bad.size:  # as R (GenomeTrackFindNeighbors.cpp)
        v = vals[bad[0]]
        raise ValueError(f"Invalid strand value {v:g} at row {bad[0] + 1}. Strand must be -1 or 1.")
    return col


def _maxneighbors_arg(maxneighbors: Any) -> int:
    """gintervals_neighbors' maxneighbors: a number >= 1, truncated as R does; NA,
    NaN or an infinite one is an error."""
    if maxneighbors is None or maxneighbors is _pandas.NA:
        raise ValueError("maxneighbors must be >= 1")
    if isinstance(maxneighbors, (bool, _numpy.bool_)) or not isinstance(maxneighbors, numbers.Real):
        raise ValueError("maxneighbors argument is not numeric")
    if not math.isfinite(maxneighbors) or maxneighbors < 1:
        raise ValueError("maxneighbors must be >= 1")
    return int(float(maxneighbors))


def _dist_arg(value: Any, name: str) -> float:
    """A distance limit of gintervals_neighbors (mindist, maxdist, ...) as R reads it:
    a single number, not NA. -inf, inf and anything beyond +-1e18 are no limit."""
    if isinstance(value, (list, tuple, _numpy.ndarray, _pandas.Series)):
        flat = _numpy.ravel(_numpy.asarray(value, dtype=object))
        if flat.size != 1:
            raise ValueError(f"{name} argument is not numeric")
        value = flat[0]
    if value is None or value is _pandas.NA:
        raise ValueError(f"{name} argument is NA")
    if isinstance(value, (bool, _numpy.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} argument is not numeric")
    if math.isnan(value):
        raise ValueError(f"{name} argument is NA")
    return max(-1e18, min(1e18, float(value)))


def _is_2d_intervals_df(intervals: Any) -> bool:
    """True if *intervals* is a 2D-shaped DataFrame (has ``chrom1``)."""
    return (
        isinstance(intervals, _pandas.DataFrame)
        and "chrom1" in intervals.columns
        and "chrom2" in intervals.columns
    )


def gintervals_neighbors_upstream(
    intervals1: pd.DataFrame | str,
    intervals2: pd.DataFrame | str,
    maxneighbors: int = 1,
    maxdist: float = 1e9,
    na_if_notfound: bool = False,
) -> pd.DataFrame | None:
    """
    Find upstream neighbors of query intervals using strand directionality.

    Upstream neighbors are those located in the 5' direction relative to the
    query strand: left of a + strand query, right of a - strand one. Their
    distance is negative on either strand (0 for an overlapping or touching
    interval).

    Parameters
    ----------
    intervals1 : DataFrame
        Query intervals. A 'strand' column determines the direction; without
        one all queries are taken as + strand. A numeric strand must be 1 or
        -1 (0 raises ``ValueError``).
    intervals2 : DataFrame
        Target intervals to search for neighbors.
    maxneighbors : int, default 1
        Maximum number of upstream neighbors to return per query.
    maxdist : float, default 1e9
        Maximum distance to search for neighbors (in bp).
    na_if_notfound : bool, default False
        If True, include queries with no neighbors (with NA values).

    Returns
    -------
    DataFrame or None
        DataFrame with query and neighbor coordinates plus distance column.
        Distance values are always <= 0 (upstream direction).

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> query = pm.gintervals("1", [5000], [5100])
    >>> query["strand"] = 1  # + strand
    >>> targets = pm.gintervals("1", [3000, 7000], [3100, 7100])
    >>> pm.gintervals_neighbors_upstream(query, targets)  # doctest: +SKIP

    See Also
    --------
    gintervals_neighbors : General neighbor finding.
    gintervals_neighbors_downstream : Find downstream neighbors.
    gintervals_neighbors_directional : Find both upstream and downstream.
    """
    intervals1 = _resolve_intervals(intervals1)
    intervals2 = _resolve_intervals(intervals2)
    # Upstream: mindist=-maxdist, maxdist=0, use_intervals1_strand=True
    return gintervals_neighbors(
        intervals1, intervals2,
        maxneighbors=maxneighbors,
        mindist=-maxdist, maxdist=0,
        na_if_notfound=na_if_notfound,
        use_intervals1_strand=True,
        warn_ignored_strand=False,
    )


def gintervals_neighbors_downstream(
    intervals1: pd.DataFrame | str,
    intervals2: pd.DataFrame | str,
    maxneighbors: int = 1,
    maxdist: float = 1e9,
    na_if_notfound: bool = False,
) -> pd.DataFrame | None:
    """
    Find downstream neighbors of query intervals using strand directionality.

    Downstream neighbors are those located in the 3' direction relative to the
    query strand: right of a + strand query, left of a - strand one. Their
    distance is positive on either strand (0 for an overlapping or touching
    interval).

    Parameters
    ----------
    intervals1 : DataFrame
        Query intervals. A 'strand' column determines the direction; without
        one all queries are taken as + strand. A numeric strand must be 1 or
        -1 (0 raises ``ValueError``).
    intervals2 : DataFrame
        Target intervals to search for neighbors.
    maxneighbors : int, default 1
        Maximum number of downstream neighbors to return per query.
    maxdist : float, default 1e9
        Maximum distance to search for neighbors (in bp).
    na_if_notfound : bool, default False
        If True, include queries with no neighbors (with NA values).

    Returns
    -------
    DataFrame or None
        DataFrame with query and neighbor coordinates plus distance column.
        Distance values are always >= 0 (downstream direction).

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> query = pm.gintervals("1", [5000], [5100])
    >>> query["strand"] = 1  # + strand
    >>> targets = pm.gintervals("1", [3000, 7000], [3100, 7100])
    >>> pm.gintervals_neighbors_downstream(query, targets)  # doctest: +SKIP

    See Also
    --------
    gintervals_neighbors : General neighbor finding.
    gintervals_neighbors_upstream : Find upstream neighbors.
    gintervals_neighbors_directional : Find both upstream and downstream.
    """
    intervals1 = _resolve_intervals(intervals1)
    intervals2 = _resolve_intervals(intervals2)
    # Downstream: mindist=0, maxdist=maxdist, use_intervals1_strand=True
    return gintervals_neighbors(
        intervals1, intervals2,
        maxneighbors=maxneighbors,
        mindist=0, maxdist=maxdist,
        na_if_notfound=na_if_notfound,
        use_intervals1_strand=True,
        warn_ignored_strand=False,
    )


def gintervals_neighbors_directional(
    intervals1: pd.DataFrame | str,
    intervals2: pd.DataFrame | str,
    maxneighbors_upstream: int = 1,
    maxneighbors_downstream: int = 1,
    maxdist: float = 1e9,
    na_if_notfound: bool = False,
) -> dict[str, pd.DataFrame | None]:
    """
    Find both upstream and downstream neighbors of query intervals.

    Convenience function that returns both upstream and downstream neighbors
    in a single call.

    Parameters
    ----------
    intervals1 : DataFrame
        Query intervals. A 'strand' column determines the direction; without
        one all queries are taken as + strand. A numeric strand must be 1 or
        -1 (0 raises ``ValueError``).
    intervals2 : DataFrame
        Target intervals to search for neighbors.
    maxneighbors_upstream : int, default 1
        Maximum number of upstream neighbors to return per query.
    maxneighbors_downstream : int, default 1
        Maximum number of downstream neighbors to return per query.
    maxdist : float, default 1e9
        Maximum distance to search for neighbors (in bp).
    na_if_notfound : bool, default False
        If True, include queries with no neighbors (with NA values).

    Returns
    -------
    dict
        Dictionary with keys 'upstream' and 'downstream', each containing
        a DataFrame (or None) with neighbor results.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> query = pm.gintervals("1", [5000], [5100])
    >>> query["strand"] = 1
    >>> targets = pm.gintervals("1", [3000, 7000], [3100, 7100])
    >>> result = pm.gintervals_neighbors_directional(query, targets)
    >>> result["upstream"]   # doctest: +SKIP
    >>> result["downstream"]  # doctest: +SKIP

    See Also
    --------
    gintervals_neighbors : General neighbor finding.
    gintervals_neighbors_upstream : Find upstream neighbors only.
    gintervals_neighbors_downstream : Find downstream neighbors only.
    """
    intervals1 = _resolve_intervals(intervals1)
    intervals2 = _resolve_intervals(intervals2)
    upstream = gintervals_neighbors_upstream(
        intervals1, intervals2,
        maxneighbors=maxneighbors_upstream,
        maxdist=maxdist,
        na_if_notfound=na_if_notfound
    )

    downstream = gintervals_neighbors_downstream(
        intervals1, intervals2,
        maxneighbors=maxneighbors_downstream,
        maxdist=maxdist,
        na_if_notfound=na_if_notfound
    )

    return {"upstream": upstream, "downstream": downstream}


def gintervals_ls(pattern: str = "", ignore_case: bool = False, db: str | None = None, perl: bool = False,
                  fixed: bool = False, use_bytes: bool = False) -> list[str]:
    """
    List named interval sets in the database.

    Parameters
    ----------
    pattern : str, default ""
        Regular expression pattern to filter interval set names.
        Empty string matches all sets.
    ignore_case : bool, default False
        If True, pattern matching is case-insensitive.
    db : str, optional
        Only the sets of this database or dataset (a path, normalized), as
        :func:`gintervals_dataset` reports them.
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
        Names of interval sets matching the pattern.

    Raises
    ------
    re.error
        If *pattern* is not a valid regular expression.
    TypeError
        If *perl*, *fixed* or *use_bytes* is not True or False.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_ls()  # doctest: +SKIP
    >>> pm.gintervals_ls("annot.*")  # doctest: +SKIP

    See Also
    --------
    gintervals_exists : Check if a named interval set exists.
    gintervals_load : Load a named interval set.
    gintervals_save : Save intervals as a named set.
    gintervals_rm : Remove a named interval set.
    """
    _checkroot()

    # C++ caches interval-set names alongside tracks during gdb_init / gdb_reload.
    # Falls back to a filesystem walk for the few callers that may run before
    # full db init (e.g. dataset bootstrap tests).
    try:
        interval_set_names = _pymisha.pm_interv_names()
    except _pymisha.error:
        _logger.debug("the C++ interval-set name cache is not available; walking the filesystem",
                      exc_info=True)
        from . import _shared
        assert _shared._GROOT is not None

        from .dataset import _scan_intervals

        roots: list[str] = []
        if _shared._UROOT:
            roots.append(_shared._UROOT)
        roots.append(_shared._GROOT)
        roots.extend(_shared._GDATASETS)

        seen: set[str] = set()
        for root in roots:
            seen |= _scan_intervals(root)  # robust walk; skips `.trash.*`
        interval_set_names = list(seen)

    interval_sets: list[str] = sorted(set(interval_set_names))
    if db is not None:
        from .dataset import _normalize_path
        db = _normalize_path(db)
        interval_sets = [s for s in interval_sets if _normalize_path(gintervals_dataset(s) or "") == db]

    # Apply pattern filter
    if pattern:
        from ._shared import _name_matcher

        matches = _name_matcher(pattern, ignore_case=ignore_case, perl=perl, fixed=fixed, use_bytes=use_bytes)
        interval_sets = [s for s in interval_sets if matches(s)]

    return interval_sets


def gintervals_dbs(
    intervals: str | list[str],
    dataframe: bool = False,
) -> dict[str, list[str]] | pd.DataFrame:
    """
    Return database root(s) containing the given interval set(s).

    For each interval set name, searches the current database root and
    all loaded dataset roots to find which databases contain the set, in
    that order. In a subdirectory set by :func:`gdir_cd`, only the database
    holding that subdirectory is searched. A set that no database holds
    gets an empty list (no row in the DataFrame).

    Parameters
    ----------
    intervals : str or list of str
        Interval set name(s) to look up.
    dataframe : bool, default False
        If True, return a DataFrame with columns ``intervals`` and ``db``.
        If False, return a dict mapping set names to lists of database paths.

    Returns
    -------
    dict or DataFrame
        If *dataframe* is False, a dict ``{set_name: [db_path, ...]}``.
        If *dataframe* is True, a DataFrame with columns ``intervals`` and ``db``.

    See Also
    --------
    gintervals_ls : List available interval sets.
    gintervals_exists : Check if a named interval set exists.
    gtrack_dbs : Same for tracks.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_dbs("annotations")  # doctest: +ELLIPSIS
    {'annotations': ['.../trackdb/test']}
    """
    _checkroot()
    from . import _shared
    assert _shared._GROOT is not None

    names = [intervals] if isinstance(intervals, str) else list(intervals)

    all_dbs: list[str] = [_shared._GROOT] + list(_shared._GDATASETS)
    # in a subdirectory (gdir_cd), a name is the one under it, in the database holding it
    if _shared._gwd_is_subdir():
        all_dbs = [db for db in all_dbs if db == _shared._gwd_db()]

    result = {}
    for name in names:
        dbs = []
        for db in all_dbs:
            rel_base = os.path.join(_shared._names_dir(db), name.replace(".", os.sep))
            if os.path.exists(rel_base + ".interv") or os.path.exists(rel_base + ".interv2d"):
                dbs.append(db)
        result[name] = dbs

    if dataframe:
        rows_name = []
        rows_db = []
        for n, dbs in result.items():
            for db in dbs:
                rows_name.append(n)
                rows_db.append(db)
        import pandas as pd
        return pd.DataFrame({"intervals": rows_name, "db": rows_db})

    return result


def gintervals_exists(name: str) -> bool:
    """
    Check if a named interval set exists.

    Parameters
    ----------
    name : str
        Name of the interval set to check.

    Returns
    -------
    bool
        True if the interval set exists, False otherwise.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_exists("annotations")
    True

    See Also
    --------
    gintervals_ls : List named interval sets.
    gintervals_load : Load a named interval set.
    gintervals_save : Save intervals as a named set.
    gintervals_rm : Remove a named interval set.
    """
    _checkroot()
    return _interv_file(name) is not None


def gintervals_path(name: str) -> str:
    """
    Return the filesystem path of a named interval set.

    Parameters
    ----------
    name : str
        Name of the interval set (e.g. ``"annotations"``).

    Returns
    -------
    str
        Absolute path to the interval set on disk (the ``.interv``
        or ``.interv2d`` file/directory).

    Raises
    ------
    ValueError
        If *name* is ``None`` or the interval set does not exist.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_path("annotations")  # doctest: +ELLIPSIS
    '...annotations.interv'

    See Also
    --------
    gintervals_exists : Check whether an interval set exists.
    gintervals_dataset : Get dataset root for an interval set.
    gintervals_load : Load a named interval set.
    """
    if name is None:
        raise ValueError("name cannot be None")
    _checkroot()
    path = _interv_file(name)
    if path is None:
        raise ValueError(f"Interval set '{name}' does not exist")
    return str(path)


@overload
def gintervals_dataset(intervals: str | None = None) -> str | None: ...
@overload
def gintervals_dataset(intervals: list[str]) -> list[str | None]: ...
def gintervals_dataset(intervals: str | list[str] | None = None) -> str | None | list[str | None]:
    """
    Return the database/dataset root path for a named interval set.

    Searches the user root, genome root, and all linked datasets for
    the given interval set name.

    Parameters
    ----------
    intervals : str or list of str
        Name of the interval set (e.g. ``"annotations"``), or a list of names.

    Returns
    -------
    str, None or list
        The root path of the database/dataset containing the interval
        set, or ``None`` if the set is not found; a list of them for a list
        of names.

    Raises
    ------
    ValueError
        If *intervals* is ``None``.

    See Also
    --------
    gintervals_exists : Check if a named interval set exists.
    gintervals_ls : List named interval sets.
    gintervals_load : Load a named interval set.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_dataset("annotations")  # doctest: +ELLIPSIS
    '...trackdb/test'
    """
    if intervals is None:
        raise ValueError("intervals cannot be None")
    _checkroot()
    if not isinstance(intervals, str):
        return [gintervals_dataset(i) for i in intervals]
    from . import _shared
    assert _shared._GROOT is not None

    # in a subdirectory (gdir_cd), the names under it are the database's holding it
    if _shared._gwd_is_subdir():
        return _shared._gwd_db() if _interv_file(intervals) is not None else None

    roots: list[str] = []
    if _shared._UROOT:
        roots.append(_shared._UROOT)
    roots.append(_shared._GROOT)
    roots.extend(reversed(_shared._GDATASETS))

    root_of = {Path(root) / "tracks": root for root in reversed(roots)}
    found = _find_set_file([Path(root) / "tracks" for root in roots], intervals)
    return None if found is None else root_of[found[0]]


def gintervals_chrom_sizes(intervals: pd.DataFrame | str) -> pd.DataFrame:
    """
    Count intervals per chromosome (1D) or chromosome pair (2D).

    Parameters
    ----------
    intervals : DataFrame or str
        Intervals (with a ``chrom`` or ``chrom1``/``chrom2`` column), or the
        name of an interval set or track (resolved to its intervals).

    Returns
    -------
    DataFrame
        One row per chromosome (1D) or chromosome pair (2D) that has
        intervals: ``chrom`` (or ``chrom1`` and ``chrom2``) and ``size``, the
        number of intervals on it.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervals = pm.gintervals(["1", "2"], [0, 0], [10000, 20000])
    >>> pm.gintervals_chrom_sizes(intervals)  # doctest: +SKIP

    See Also
    --------
    gintervals_load : Load a named interval set.
    gintervals_exists : Check if a named interval set exists.
    gintervals_ls : List named interval sets.
    """
    if isinstance(intervals, str):
        from .extract import _maybe_load_intervals_set

        resolved = _maybe_load_intervals_set(intervals)
        if isinstance(resolved, str):
            raise ValueError(_shared._with_unlisted_hint(f"Interval set or track '{intervals}' does not exist",
                                                         intervals))
        intervals = resolved
    _check_intervals_strand(intervals)

    if intervals is None or len(intervals) == 0:
        return _pandas.DataFrame(columns=["chrom"])

    # Count intervals per chromosome (1D) or chromosome pair (2D), as R does: by the database's
    # names, an alias (1 for chr1, or one of chrom_aliases.tsv) counted with its chromosome
    intervals = _with_canonical_chroms(intervals, ("chrom",) if "chrom" in intervals.columns else ("chrom1", "chrom2"))
    if "chrom" in intervals.columns:
        return (
            intervals.assign(chrom=_chrom_names(intervals["chrom"]).astype(str))
            .groupby("chrom", observed=True)
            .size()
            .reset_index(name="size")
            .sort_values("chrom")
            .reset_index(drop=True)
        )
    if "chrom1" in intervals.columns:
        return (
            intervals.assign(
                chrom1=_chrom_names(intervals["chrom1"], "chrom1").astype(str),
                chrom2=_chrom_names(intervals["chrom2"], "chrom2").astype(str),
            )
            .groupby(["chrom1", "chrom2"], observed=True)
            .size()
            .reset_index(name="size")
            .sort_values(["chrom1", "chrom2"])
            .reset_index(drop=True)
        )
    raise ValueError("intervals must have 'chrom' or 'chrom1'/'chrom2' columns")


def _read_serialized_dataframe(payload: bytes) -> pd.DataFrame:
    """Decode an in-memory R-serialized shard payload into a DataFrame.

    Reads directly from the bytes (mirroring ``_r_serialize.read``'s gzip
    sniff) instead of round-tripping through a temp file - the latter cost a
    create/write/flush/reopen per chromosome shard, which is expensive on the
    NFS-backed trackdb.
    """
    import gzip
    import io as _io

    from ._r_serialize import read_stream as _r_read_stream

    if payload[:2] == b"\x1f\x8b":
        payload = gzip.decompress(payload)
    obj = _r_read_stream(_io.BytesIO(payload))
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, dict):
        first = next(iter(obj.values()))
        if isinstance(first, pd.DataFrame):
            return first
    raise ValueError(
        f"expected a data.frame in serialized shard, got {type(obj).__name__}"
    )


def _load_serialized_dataframe(path: str | Path) -> pd.DataFrame:
    if _shared._memory_limit():
        # measured: 6.8 times the bytes of the serialized object at 4M to 20M intervals (180 bytes each)
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            if f.read(2) == b"\x1f\x8b" and size > 4:    # gzip ends with the size of the data (modulo 2**32)
                f.seek(-4, os.SEEK_END)
                size = max(size, int.from_bytes(f.read(4), "little"))
        _check_memory("gintervals_load", size, 7, "bytes", False)
    return _decode_r_obj_to_bytes(path)


@contextlib.contextmanager
def _removed_on_error(*paths: Path):
    """Removes the given (temporary) files when the block fails or is interrupted."""
    try:
        yield
    except BaseException:
        for path in paths:
            with contextlib.suppress(OSError):
                path.unlink()
        raise


def _set_chrom_files(path: Path, chroms: list[str]) -> list[Path | None]:
    """The files of the given chromosomes of a big intervals set, as the readers find them
    (``pm_chrom_files``: by the canonical name, else by an alias), None where there is none
    (R's .gintervals.big.chrom_files). Chromosomes that all have a canonically named file
    are read from it with no listing of the directory; next to the set's index only the
    canonically named file counts."""
    canonical = [path / c for c in chroms]
    if canonical and all(p.is_file() for p in canonical):
        return list(canonical)
    if (len(chroms) == 1 and not os.path.lexists(canonical[0])
            and (path / "intervals.idx").exists()):
        return [None]
    files = _pymisha.pm_chrom_files(str(path), False)
    used = {c: f for c, f, u in zip(files["chrom"], files["file"], files["used"], strict=True) if u}
    return [path / used[c] if c in used else None for c in chroms]


def _set_pair_files(path: Path, pairs: list[tuple[str, str]]) -> list[Path | None]:
    """_set_chrom_files for the chromosome pairs of a 2D big intervals set."""
    canonical = [path / f"{c1}-{c2}" for c1, c2 in pairs]
    if canonical and all(p.is_file() for p in canonical):
        return list(canonical)
    if (len(pairs) == 1 and not os.path.lexists(canonical[0])
            and (path / "intervals2d.idx").exists()):
        return [None]
    files = _pymisha.pm_chrom_files(str(path), True)
    used = {
        (c1, c2): f
        for c1, c2, f, u in zip(files["chrom1"], files["chrom2"], files["file"], files["used"], strict=True)
        if u
    }
    return [path / used[p] if p in used else None for p in pairs]


def _chrom_id_map() -> dict[str, int]:
    _checkroot()
    return {chrom: idx for idx, chrom in enumerate(_chrom_sizes_exact())}


def _chrom_id_lookup(chrom_map: dict[str, int], chrom_name: str) -> int | None:
    if chrom_name in chrom_map:
        return chrom_map[chrom_name]
    alt = chrom_name[3:] if chrom_name.startswith("chr") else f"chr{chrom_name}"
    return chrom_map.get(alt)


def _indexed_entries_by_chrom(
    entries: list[tuple[int, int, int]],
) -> dict[int, tuple[int, int]]:
    return {chrom_id: (offset, length) for chrom_id, offset, length in entries}


def _indexed_entries_by_pair(
    entries: list[tuple[int, int, int, int]],
) -> dict[tuple[int, int], tuple[int, int]]:
    return {
        (chrom1_id, chrom2_id): (offset, length)
        for chrom1_id, chrom2_id, offset, length in entries
    }


def _read_indexed_entry(dat_path: Path, offset: int, length: int) -> pd.DataFrame | None:
    if length == 0:
        return None
    with open(dat_path, "rb") as fh:
        fh.seek(offset)
        payload = fh.read(length)
    return _read_serialized_dataframe(payload)


def _intervset_loadable(
    stats: pd.DataFrame | None,
    max_size: int | None,
    label: str,
    chrom: str | None = None,
    chrom1: str | None = None,
    chrom2: str | None = None,
) -> tuple[bool, str | None]:
    if max_size is None:
        return True, None
    if stats is None or len(stats) == 0 or "size" not in stats.columns:
        return True, None
    total = int(stats["size"].sum())
    if total <= max_size:
        return True, None
    if chrom is not None:
        return False, (
            f"Cannot load chromosome {chrom} of an intervals set {label}: its size "
            f"({total}) exceeds the limit ({max_size}) controlled by max_data_size."
        )
    if chrom1 is not None and chrom2 is not None:
        return False, (
            f"Cannot load chromosome pair ({chrom1}, {chrom2}) of an intervals set {label}: "
            f"its size ({total}) exceeds the limit ({max_size}) controlled by max_data_size."
        )
    if chrom1 is not None:
        return False, (
            f"Cannot load chromosome {chrom1} of an intervals set {label}: its size "
            f"({total}) exceeds the limit ({max_size}) controlled by max_data_size."
        )
    if chrom2 is not None:
        return False, (
            f"Cannot load chromosome {chrom2} of an intervals set {label}: its size "
            f"({total}) exceeds the limit ({max_size}) controlled by max_data_size."
        )
    return False, (
        f"Cannot load a big intervals set {label}: its size ({total}) exceeds the limit ({max_size}) "
        "controlled by max_data_size. For big intervals sets only one chromosome pair can be loaded at a time."
    )


def _normalize_chrom_column(df: pd.DataFrame, col: str) -> None:
    if col in df.columns and len(df) == 0:
        df[col] = df[col].astype(str)   # (R's empty factor is read as numbers)
    elif col in df.columns:
        df[col] = _normalized_chrom_column(df[col], col)


def _refuse_dense_track_as_set(track: str) -> None:
    """A sparse, array or 2D track stands for its intervals wherever a set is taken; a dense one,
    which has bins, is an error, as in R."""
    from .tracks import _track_core_info

    if _track_core_info(track, brief=True).get("type") == "dense":
        raise ValueError(f"Track {track} is of type dense which cannot be used as a substitute for an intervals set")


def _gintervals_load_track(
    track: str,
    chrom: str | None,
    chrom1: str | None,
    chrom2: str | None,
) -> pd.DataFrame | None:
    """Return a track's geometry as if it were a saved interval set.

    Mirrors R's ``gtrack_intervals_load`` (called by ``.gintervals.load_file``
    when ``intervals.set`` resolves to a track): a sparse or array track yields its
    ``(chrom, start, end)``, a dense one is an error; a 2D track yields per-rect
    ``(chrom1, start1, end1, chrom2, start2, end2)``. Empty per-chrom queries
    return an empty DataFrame with the right schema (not ``None``) - the R
    baselines for empty chrom slices are zero-row data frames.
    """
    from . import _shared
    from .extract import gextract

    _refuse_dense_track_as_set(track)
    is_2d = _shared._GROOT is not None and _track_is_2d(track)

    if chrom is not None and is_2d:
        raise ValueError(
            f"{track} is a 2D track. chrom1 / chrom2 parameters are for 2D intervals."
        )
    if (chrom1 is not None or chrom2 is not None) and not is_2d:
        raise ValueError(
            f"{track} is a 1D track. chrom parameter is for 1D intervals."
        )

    if is_2d:
        if chrom1 is not None and chrom2 is not None:
            scope = gintervals_2d(chroms1=chrom1, chroms2=chrom2)
        else:
            # No chrom filter (or only one side) - load the whole 2D scope and
            # let gextract filter; matches R's bigset zeroline-by-chrom semantics.
            scope = _gintervals_2d_all("full")
    else:
        scope = gintervals_all() if chrom is None else gintervals(chrom)

    df = gextract(track, scope, progress=False)
    if df is None:
        if is_2d:
            return _pandas.DataFrame(
                columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
            )
        return _pandas.DataFrame(columns=["chrom", "start", "end"])

    coord_cols = (
        ["chrom1", "start1", "end1", "chrom2", "start2", "end2"] if is_2d else ["chrom", "start", "end"]
    )
    return df[coord_cols].reset_index(drop=True)


def _track_is_2d(track: str) -> bool:
    """True iff *track* is a 2D track (uses chrom1/chrom2 geometry)."""
    from .tracks import _track_core_info
    try:
        info = _track_core_info(track, brief=True)
    except (_pymisha.error, ValueError):
        _logger.debug("no track info for %r; treating it as not 2D", track, exc_info=True)
        return False
    return info.get("dimensions") == 2


def _normalize_interval_df(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None:
        return df
    if "chrom" in df.columns:
        _normalize_chrom_column(df, "chrom")
    if "chrom1" in df.columns:
        _normalize_chrom_column(df, "chrom1")
    if "chrom2" in df.columns:
        _normalize_chrom_column(df, "chrom2")
    for col in ("start", "end", "start1", "end1", "start2", "end2"):
        if col in df.columns:
            df[col] = df[col].astype(int)
    # (labels such as "+" are kept, as in R)
    if "strand" in df.columns and _pandas.api.types.is_numeric_dtype(df["strand"]) and not df["strand"].isna().any():
        df["strand"] = df["strand"].astype(int)
    return df


def gintervals_load(
    intervals_set: str | pd.DataFrame,
    chrom: str | list[str] | None = None,
    chrom1: str | list[str] | None = None,
    chrom2: str | list[str] | None = None,
    progress: bool = False,
) -> pd.DataFrame | None:
    """
    Load a named interval set from the database.

    Parameters
    ----------
    intervals_set : str
        Name of the interval set to load (e.g., "annotations", "genes.coding"),
        or of a sparse, array or 2D track, whose intervals are then loaded.
    chrom : str, optional
        If specified, only load intervals from this chromosome.
    chrom1 : str, optional
        If specified, load only intervals for this chromosome (2D only).
    chrom2 : str, optional
        If specified, load only intervals for this chromosome (2D only).
    progress : bool, default False
        Show a progress bar while the chromosomes of a big interval set are
        read. No effect on a small set.

    Returns
    -------
    DataFrame or None
        DataFrame with columns 'chrom', 'start', 'end' plus any additional columns
        stored in the interval set. When the set has no interval on the asked
        chromosome, a DataFrame of no rows. *intervals_set* can also be a
        DataFrame, which is filtered by the chromosomes (None if nothing is
        left).

    Raises
    ------
    ValueError
        If the interval set does not exist, or the name is that of a dense
        track.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervals = pm.gintervals_load("annotations")
    >>> intervals = pm.gintervals_load("annotations", chrom="1")

    See Also
    --------
    gintervals_save : Save intervals as a named set.
    gintervals_update : Update a chromosome in an existing set.
    gintervals_exists : Check if a named interval set exists.
    gintervals_ls : List named interval sets.
    gintervals_rm : Remove a named interval set.
    """
    _checkroot()
    if chrom is not None and (chrom1 is not None or chrom2 is not None):
        raise ValueError("Cannot use chrom with chrom1/chrom2 in the same call")
    if chrom is not None and isinstance(chrom, (list, tuple)):
        if len(chrom) != 1:
            raise ValueError("chrom parameter should mark only one chromosome")
        chrom = chrom[0]
    if chrom1 is not None and isinstance(chrom1, (list, tuple)):
        if len(chrom1) != 1:
            raise ValueError("chrom1 parameter should mark only one chromosome")
        chrom1 = chrom1[0]
    if chrom2 is not None and isinstance(chrom2, (list, tuple)):
        if len(chrom2) != 1:
            raise ValueError("chrom2 parameter should mark only one chromosome")
        chrom2 = chrom2[0]

    if not isinstance(intervals_set, str):
        df = intervals_set
        if df is None:
            return None
        df = df.copy()
        df = _normalize_interval_df(df)
        if df is None:
            return None
        if chrom is not None:
            chrom_norm = _normalize_chroms([chrom])[0]
            if "chrom" not in df.columns:
                raise ValueError("chrom parameter can be applied only to 1D intervals")
            df = df[df["chrom"] == chrom_norm]
        if chrom1 is not None or chrom2 is not None:
            if "chrom1" not in df.columns or "chrom2" not in df.columns:
                raise ValueError("chrom1/chrom2 parameters can be applied only to 2D intervals")
            if chrom1 is not None:
                chrom1_norm = _normalize_chroms([chrom1])[0]
                df = df[df["chrom1"] == chrom1_norm]
            if chrom2 is not None:
                chrom2_norm = _normalize_chroms([chrom2])[0]
                df = df[df["chrom2"] == chrom2_norm]
        if len(df) == 0:
            return None
        return df.reset_index(drop=True)

    # R parity: if the name resolves to a *track* rather than an interval set,
    # return the track's underlying geometry (R's `.gcall("gtrack_intervals_load", ...)`).
    # Used for sparse and array 1D tracks (their intervals' coords) and 2D RECTS tracks
    # (per-rect coords); a dense track is an error. Aligned with R's precedence in `.gintervals.load_file`:
    # tracks first, then interval sets.
    from .tracks import gtrack_exists
    if gtrack_exists(intervals_set) and not gintervals_exists(intervals_set):
        return _gintervals_load_track(intervals_set, chrom, chrom1, chrom2)
    if _interv_file(intervals_set) is None:
        # (the name may be a track another session or process created after the names were listed)
        raise ValueError(_shared._with_unlisted_hint(f"Intervals set '{intervals_set}' does not exist", intervals_set))

    interv_path = _intervset_path(intervals_set)

    if _retry_stale(interv_path.is_dir):
        stats, zeroline = _decode_intervals_meta(interv_path / ".meta")
        stats = stats.copy()
        if "chrom" in stats.columns:
            stats["chrom"] = _normalize_chroms(stats["chrom"].astype(str).tolist())
        if "chrom1" in stats.columns:
            stats["chrom1"] = _normalize_chroms(stats["chrom1"].astype(str).tolist())
        if "chrom2" in stats.columns:
            stats["chrom2"] = _normalize_chroms(stats["chrom2"].astype(str).tolist())
        max_size = _config_limit("max_data_size")
        if "chrom" in stats.columns:
            if chrom1 is not None or chrom2 is not None:
                raise ValueError(f"{intervals_set} is a 1D big intervals set. chrom1/chrom2 are for 2D only.")
            if chrom is not None:
                chrom = _normalize_chroms([chrom])[0]
                stats = stats[stats["chrom"].astype(str) == chrom]
            ok, err = _intervset_loadable(stats, max_size, intervals_set, chrom=cast("str | None", chrom))
            if not ok:
                raise ValueError(err)
            if len(stats) == 0:
                return _normalize_interval_df(zeroline)

            paths = _intervset_index_paths(interv_path)
            indexed_fast = chrom is None and _intervset_is_indexed(interv_path)
            if indexed_fast:
                idx_entries = _load_index_entries_1d(paths["idx1d"])
                # the index keeps the entries of chromosomes deleted since
                # (gintervals_update with None), .meta not
                kept = set(stats["chrom"].astype(str))
                kept_ids = {i for i, c in enumerate(gintervals_all()["chrom"].tolist()) if c in kept}
                dfs = []
                with _progress_context(progress, total=len(idx_entries), desc="Loading intervals") as cb:
                    for idx, (entry_chrom_id, offset, length) in enumerate(idx_entries):
                        if length == 0 or entry_chrom_id not in kept_ids:
                            continue
                        df = _read_indexed_entry(paths["dat1d"], offset, length)
                        if df is not None:
                            dfs.append(df)
                        if cb:
                            done = idx + 1
                            pct = int(100 * done / len(idx_entries))
                            cb(done, len(idx_entries), pct)
                if not dfs:
                    return _normalize_interval_df(zeroline)
                _check_concat("gintervals_load", dfs)
                df = _pandas.concat(dfs, ignore_index=True)
                return _normalize_interval_df(df)

            # a chromosome without its own file is read from the set's index, if it has one
            # (R's gbigintervs_load_chrom)
            idx_entries_map = None
            if paths["idx1d"].exists():
                idx_entries_map = _indexed_entries_by_chrom(_load_index_entries_1d(paths["idx1d"]))
            dfs = []
            chrom_names = stats["chrom"].astype(str).tolist()
            chrom_files = _set_chrom_files(interv_path, chrom_names)
            with _progress_context(progress, total=len(stats), desc="Loading intervals") as cb:
                for idx, (chrom_name, chrom_file) in enumerate(zip(chrom_names, chrom_files, strict=True)):
                    if chrom_file is not None:
                        dfs.append(_load_serialized_dataframe(chrom_file))
                    elif idx_entries_map is not None:
                        chrom_map = _chrom_id_map()
                        chrom_id = _chrom_id_lookup(chrom_map, chrom_name)
                        if chrom_id is not None:
                            entry = idx_entries_map.get(chrom_id)
                            if entry:
                                offset, length = entry
                                df = _read_indexed_entry(paths["dat1d"], offset, length)
                                if df is not None:
                                    dfs.append(df)
                    done = idx + 1
                    if cb:
                        pct = int(100 * done / len(stats))
                        cb(done, len(stats), pct)
            if not dfs:
                return _normalize_interval_df(zeroline)
            _check_concat("gintervals_load", dfs)
            df = _pandas.concat(dfs, ignore_index=True)
            return _normalize_interval_df(df)

        if chrom is not None:
            raise ValueError(f"{intervals_set} is a 2D big intervals set. chrom is for 1D only.")
        if chrom1 is not None:
            chrom1 = _normalize_chroms([chrom1])[0]
            stats = stats[stats["chrom1"].astype(str) == chrom1]
        if chrom2 is not None:
            chrom2 = _normalize_chroms([chrom2])[0]
            stats = stats[stats["chrom2"].astype(str) == chrom2]
        ok, err = _intervset_loadable(
            stats, max_size, intervals_set,
            chrom1=cast("str | None", chrom1),
            chrom2=cast("str | None", chrom2),
        )
        if not ok:
            raise ValueError(err)
        if len(stats) == 0:
            return _normalize_interval_df(zeroline)

        paths = _intervset_index_paths(interv_path)
        indexed_fast = chrom1 is None and chrom2 is None and _intervset_is_indexed(interv_path)
        if indexed_fast:
            idx_entries_2d = _load_index_entries_2d(paths["idx2d"])
            # the index keeps the entries of pairs deleted since (gintervals_update with
            # None), .meta not
            all_chroms = gintervals_all()["chrom"].tolist()
            kept_pairs = set(zip(stats["chrom1"].astype(str), stats["chrom2"].astype(str), strict=True))
            dfs = []
            with _progress_context(progress, total=len(idx_entries_2d), desc="Loading intervals") as cb:
                for idx, (entry_id1, entry_id2, offset, length) in enumerate(idx_entries_2d):
                    if (length == 0 or entry_id1 >= len(all_chroms) or entry_id2 >= len(all_chroms)
                            or (all_chroms[entry_id1], all_chroms[entry_id2]) not in kept_pairs):
                        continue
                    df = _read_indexed_entry(paths["dat2d"], offset, length)
                    if df is not None:
                        dfs.append(df)
                    if cb:
                        done = idx + 1
                        pct = int(100 * done / len(idx_entries_2d))
                        cb(done, len(idx_entries_2d), pct)
            if not dfs:
                return _normalize_interval_df(zeroline)
            _check_concat("gintervals_load", dfs)
            df = _pandas.concat(dfs, ignore_index=True)
            return _normalize_interval_df(df)

        # a pair without its own file is read from the set's index, if it has one
        # (R's gbigintervs_load_chrom2d)
        idx_entries_map_2d: dict[tuple[int, int], tuple[int, int]] | None = None
        if paths["idx2d"].exists():
            idx_entries_map_2d = _indexed_entries_by_pair(_load_index_entries_2d(paths["idx2d"]))
        dfs = []
        pairs = list(zip(stats["chrom1"].astype(str), stats["chrom2"].astype(str), strict=True))
        pair_files = _set_pair_files(interv_path, pairs)
        with _progress_context(progress, total=len(stats), desc="Loading intervals") as cb:
            for idx, ((chrom1_name, chrom2_name), pair_file) in enumerate(zip(pairs, pair_files, strict=True)):
                if pair_file is not None:
                    dfs.append(_load_serialized_dataframe(pair_file))
                elif idx_entries_map_2d is not None:
                    chrom_map = _chrom_id_map()
                    chrom1_id = _chrom_id_lookup(chrom_map, chrom1_name)
                    chrom2_id = _chrom_id_lookup(chrom_map, chrom2_name)
                    if chrom1_id is not None and chrom2_id is not None:
                        entry = idx_entries_map_2d.get((chrom1_id, chrom2_id))
                        if entry:
                            offset, length = entry
                            df = _read_indexed_entry(paths["dat2d"], offset, length)
                            if df is not None:
                                dfs.append(df)
                done = idx + 1
                if cb:
                    pct = int(100 * done / len(stats))
                    cb(done, len(stats), pct)
        if not dfs:
            return _normalize_interval_df(zeroline)
        _check_concat("gintervals_load", dfs)
        df = _pandas.concat(dfs, ignore_index=True)
        return _normalize_interval_df(df)

    # Try loading with pyreadr (R's RDS format)
    df = _load_serialized_dataframe(interv_path)

    if df is None:
        return None

    # Convert column types
    df = _normalize_interval_df(df)
    if df is None:
        return None

    # Apply chromosome filter if specified
    if chrom is not None:
        if "chrom" not in df.columns:
            raise ValueError("chrom parameter can be applied only to 1D intervals")
        chrom_norm = _normalize_chroms([chrom])[0]
        df = df[df["chrom"] == chrom_norm].reset_index(drop=True)
    if chrom1 is not None or chrom2 is not None:
        if "chrom1" not in df.columns or "chrom2" not in df.columns:
            raise ValueError("chrom1/chrom2 parameters can be applied only to 2D intervals")
        if chrom1 is not None:
            chrom1_norm = _normalize_chroms([chrom1])[0]
            df = df[df["chrom1"] == chrom1_norm]
        if chrom2 is not None:
            chrom2_norm = _normalize_chroms([chrom2])[0]
            df = df[df["chrom2"] == chrom2_norm]
        df = df.reset_index(drop=True)

    return df


def _frame_to_save(intervals: pd.DataFrame) -> pd.DataFrame:
    """The frame an interval set's file holds for *intervals*, which are checked."""
    if intervals is None:
        raise ValueError("intervals cannot be None")

    # Detect 1D vs 2D
    is_2d = {"chrom1", "start1", "end1", "chrom2", "start2", "end2"}.issubset(
        intervals.columns
    )
    is_1d = {"chrom", "start", "end"}.issubset(intervals.columns)

    if not is_1d and not is_2d:
        raise ValueError(
            "Intervals must have 'chrom', 'start', 'end' columns (1D) "
            "or 'chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2' columns (2D)"
        )

    # a chain source name that is not UTF-8 is loaded as its bytes escaped plus a space
    # (_import_chrom): that form is not the name, so it is not saved
    if "chromsrc" in intervals.columns:
        src = intervals["chromsrc"].astype(str)
        bad = src[src.str.endswith(" ") & src.str.contains(r"\\x[89a-f][0-9a-f]")]
        if len(bad):
            raise ValueError(f"Chromosome name {bad.iloc[0]!r} in column 'chromsrc' is not UTF-8 text "
                             "(its bytes are shown escaped); it cannot be saved")

    # Prepare DataFrame for saving
    df = intervals.copy()

    if is_2d:
        # Normalize chromosome names
        df["chrom1"] = _normalized_chrom_column(df["chrom1"], "chrom1")
        df["chrom2"] = _normalized_chrom_column(df["chrom2"], "chrom2")
        # a point (start == end) is saved as 1 bp, as R's .gintervals.save_file does
        for a, b in (("start1", "end1"), ("start2", "end2")):
            df[b] = df[b].where(df[a] != df[b], df[b] + 1)
        # Reject bad coordinates before they reach the disk. Every query path
        # validates its 2D frames, but a saved set is read back later (and by
        # other processes), so an unvalidated write persists the corruption
        # instead of raising at the point where the mistake was made. Runs on
        # the normalized labels so an aliased chrom still resolves to a size.
        _verify_2d_intervals(df)
        # Sort by (chrom1, chrom2), as R does (by chrom id)
        df = _sort_by_chrom(df, ["chrom1", "chrom2"])
        # Convert chrom to categorical (R factor style)
        df["chrom1"] = _pandas.Categorical(df["chrom1"])
        df["chrom2"] = _pandas.Categorical(df["chrom2"])
        # Ensure start/end are float (R numeric)
        for col in ("start1", "end1", "start2", "end2"):
            df[col] = df[col].astype(float)
    else:
        # Normalize chromosome names
        df["chrom"] = _normalized_chrom_column(df["chrom"])
        # Sort by chrom, as R does (by chrom id)
        df = _sort_by_chrom(df, ["chrom"])
        # Convert chrom to categorical (R factor style)
        df["chrom"] = _pandas.Categorical(df["chrom"])
        # Ensure start/end are float (R numeric)
        df["start"] = df["start"].astype(float)
        df["end"] = df["end"].astype(float)
        # a point (start == end) is saved as 1 bp, as R's .gintervals.save_file
        # does; a 0-length interval makes every later use of the set fail
        df["end"] = df["end"].where(df["start"] != df["end"], df["end"] + 1)

    return df


def gintervals_save(intervals: pd.DataFrame, intervals_set: str) -> None:
    """
    Save intervals to the database as a named interval set.

    Parameters
    ----------
    intervals : DataFrame
        Intervals to save. Must have either 'chrom', 'start', 'end' columns
        (1D) or 'chrom1', 'start1', 'end1', 'chrom2', 'start2', 'end2'
        columns (2D).
    intervals_set : str
        Name for the interval set. Must start with a letter and contain
        only alphanumeric characters, underscores, and dots.

    Raises
    ------
    ValueError
        If the name is invalid or already belongs to an interval set or a track.
    BlockingIOError
        If another writer is publishing in the same tracks namespace.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervals = pm.gintervals(["1", "2"], [100, 200], [1000, 2000])
    >>> pm.gintervals_save(intervals, "my_intervals")  # doctest: +SKIP

    Returns
    -------
    None

    See Also
    --------
    gintervals_load : Load a named interval set.
    gintervals_update : Update a chromosome in an existing set.
    gintervals_exists : Check if a named interval set exists.
    gintervals_ls : List named interval sets.
    gintervals_rm : Remove a named interval set.
    """
    _checkroot()
    from . import _shared
    assert _shared._GROOT is not None

    # Validate name
    validate_dotted_name(intervals_set, "interval set name")

    # Check if already exists
    if gintervals_exists(intervals_set):
        raise ValueError(f"Intervals set '{intervals_set}' already exists")
    _check_intervals_strand(intervals)

    _shared._check_writable("save interval sets")
    # written under the working directory (gdir_cd), as R misha does
    path_part = intervals_set.replace(".", "/")
    interv_path = Path(_shared._names_dir()) / f"{path_part}.interv"

    if intervals is not None:
        # measured: 136 bytes an interval of three columns at 4M to 9M
        _check_memory("gintervals_save", len(intervals), 136 + 24 * max(len(intervals.columns) - 3, 0), "intervals")
    df = _frame_to_save(intervals)

    # Save using the native R-serialize writer (drops the pyreadr/librdata
    # dependency at runtime and is ~50x faster on million-row data frames
    # because we avoid the Python <-> librdata bridge per row).
    from ._r_serialize import write_dataframe
    with _shared._with_umask():   # a namespace directory carries misha's permissions too
        interv_path.parent.mkdir(parents=True, exist_ok=True)
        with _publication_locks([_namespace_publication_lock(interv_path)]):
            if os.path.lexists(interv_path):
                raise ValueError(f"Intervals set '{intervals_set}' already exists")
            if (os.path.lexists(interv_path.with_suffix(".track"))
                    or os.path.lexists(_pymisha.pm_new_track_path(intervals_set))
                    or _pymisha.pm_track_path(intervals_set)):
                raise ValueError(f"Track '{intervals_set}' already exists")
            write_dataframe(str(interv_path), df)

    # Register the new interval-set name in the C++ cache so it shows up
    # in gintervals_ls() / gintervals_exists() without paying a full
    # pm_dbreload rescan of the tracks/ tree.
    try:
        _pymisha.pm_interv_register(intervals_set)
    except _pymisha.error:
        # The set is on disk either way; it just won't show up in
        # gintervals_ls() until the next reload.
        _logger.warning("could not register interval set %r in the C++ cache", intervals_set,
                        exc_info=True)

    # Tell a sibling R session sharing this database that its .db.cache
    # is stale (R never sees pymisha's mutations otherwise).
    _shared._touch_db_cache_dirty()


def _replace_intervals_set(intervals: pd.DataFrame, intervals_set: str) -> None:
    """Overwrite an existing interval set, keeping the old contents on disk
    until the new ones are written and accepted.

    ``gintervals_rm`` followed by ``gintervals_save`` cannot be used for this:
    ``gintervals_save`` validates the frame (2D coordinates in particular),
    so a rejected frame leaves the caller with no set at all - the removal
    already happened. That is reachable from data the caller never supplied,
    because R's ``gintervals.save`` fast path verifies nothing, so an
    ordinary R-written set can hold rows that pymisha's writer refuses.

    The new set is written under a hidden temporary name, which neither pymisha
    nor R misha lists, and renamed over the original (`_replaced_file`), so a
    failure at any point leaves either the old set or the new one.

    The set's attributes are kept, as R does - they describe the set, not its
    rows: a small set's ``.iattr`` companion survives the rename, and those of
    a directory-backed set (inside the directory) are written beside the small
    set that replaces it.
    """
    from . import _shared
    from ._r_serialize import write_dataframe
    from .intervals_attr import _iattr_path, _iattr_read, _iattr_write
    assert _shared._GROOT is not None

    dest = Path(_shared._names_dir()) / f"{intervals_set.replace('.', '/')}.interv"

    # Raises before anything is touched if the frame is not saveable.
    _check_intervals_strand(intervals)
    _shared._check_writable("save interval sets")
    df = _frame_to_save(intervals)

    with _shared._with_umask(), _publication_locks([_namespace_publication_lock(dest)]):
        if not dest.is_dir():
            with _replaced_file(dest) as tmp:
                write_dataframe(tmp, df)
            return

        # A directory-backed (big) set cannot be replaced by os.replace(): it is moved aside
        # until the new file is in place, and comes back if that fails. Its name aside is a
        # hidden one no sweep removes: if the process is killed between the two renames, it
        # is kept there (as in gtrack_copy).
        attrs = _iattr_read(_iattr_path(intervals_set))
        new = dest.with_name(_gdb_staging_name(dest.name[:50]))
        aside = dest.with_name(f".{os.urandom(6).hex()}")
        iattr = dest.with_suffix(".iattr")
        try:
            write_dataframe(str(new), df)
            # (beside the directory it is not read)
            _iattr_write(iattr, attrs)
            os.rename(dest, aside)
            os.replace(new, dest)
        except BaseException:
            # Deliberately BaseException, not Exception: a Ctrl-C here must still
            # clean up. Nothing is swallowed - the exception is re-raised unchanged.
            if os.path.lexists(aside) and not os.path.lexists(dest):
                os.rename(aside, dest)
            if dest.is_dir():
                new.unlink(missing_ok=True)
                iattr.unlink(missing_ok=True)
            raise
        _shared._invalidate_dir_cache(dest)
        _gdb_trash(aside)


# A big intervals set with no more intervals than this (or than CONFIG['max_data_size']) becomes a
# one-file set when gintervals_update changes it: the default of R misha's gbig.intervals.size.
_BIG_INTERVALS_SIZE = 1_000_000


def _set_column_kinds(df: pd.DataFrame) -> list[str]:
    """The type each column is stored with in an intervals set: integer, double, logical or character."""
    from ._r_serialize import _series_to_r_column

    def kind(col: pd.Series) -> str:
        if isinstance(col.dtype, _pandas.api.extensions.ExtensionDtype) and col.dtype.kind in "iu":
            col = col.dropna()   # (a missing integer is an integer NA in R)
            col = col.astype(col.dtype.kind + "8")
        return _series_to_r_column(col)[0]

    return [kind(df[c]) for c in df.columns]


def _check_set_columns(intervals: pd.DataFrame, intervals_set: str, template: pd.DataFrame, big: bool) -> None:
    """Refuses *intervals* whose columns are not of the types of the set's, *template*. In a *big*
    set, R misha loads a chromosome's file only if its columns have the types that .meta lists, so
    doubles do not go into an integer column, as in R's gintervals.update; integers do go into one
    of doubles, which gintervals_load gives as integers for the coordinates. In a one-file set,
    written in full, all numbers are of one type."""
    kinds = zip(template.columns, _set_column_kinds(intervals), _set_column_kinds(template), strict=True)
    for name, new, old in kinds:
        if new != old and not (new == "integer" and old == "double") and (
                big or {new, old} != {"integer", "double"}):
            raise ValueError(f"Cannot update intervals set {intervals_set}: columns differ "
                             f"(column '{name}' is {new}, the set's is {old})")


def _update_rows(
    intervals: pd.DataFrame, intervals_set: str, template: pd.DataFrame, chroms: dict[str, str],
    typed: bool, big: bool,
) -> pd.DataFrame:
    """The rows of *intervals* on the updated chromosome (pair) *chroms*, as they are stored. The
    columns must be those of the set (*template*: its rows or its .meta zeroline), in its order
    and, where both have types (*typed*: the template's), of the same type (_check_set_columns)."""
    if list(intervals.columns) != list(template.columns):
        raise ValueError(f"Cannot update intervals set {intervals_set}: columns differ")
    if typed and len(intervals):
        _check_set_columns(intervals, intervals_set, template, big)
    rows = intervals.copy()
    keep = _numpy.ones(len(rows), dtype=bool)
    for col, chrom in chroms.items():
        names = _normalize_chroms(_chrom_names(rows[col], col).tolist())
        rows[col] = _pandas.Series(names, index=rows.index, dtype=object)
        keep &= _numpy.asarray(rows[col] == chrom, dtype=bool)
    return rows[keep].reset_index(drop=True)


def _big_set_rows(rows: pd.DataFrame, zeroline: pd.DataFrame, is_2d: bool, genome: list[str]) -> pd.DataFrame:
    """*rows* as a file of a big intervals set holds them: columns of the types of the set's
    zeroline, a point (start == end) 1 bp long, coordinates checked."""
    rows = rows.copy()
    for a, b in (("start1", "end1"), ("start2", "end2")) if is_2d else (("start", "end"),):
        rows[b] = rows[b].where(rows[a] != rows[b], rows[b] + 1)
    if is_2d:
        _verify_2d_intervals(rows)
    else:
        _pymisha.pm_intervals_covered_bp(_intervals_to_cpp(rows))   # checks the coordinates as R does
    for col in rows.columns:
        dtype = zeroline[col].dtype
        if col in ("chrom", "chrom1", "chrom2"):
            rows[col] = _pandas.Categorical(rows[col], categories=genome)
        elif isinstance(dtype, _pandas.CategoricalDtype):
            values = rows[col].astype(object)
            levels = [*dtype.categories, *(v for v in values.dropna().unique() if v not in dtype.categories)]
            rows[col] = _pandas.Categorical(values, categories=levels)
        elif dtype.kind == "f":
            rows[col] = rows[col].astype(float)
        elif isinstance(rows[col].dtype, _pandas.CategoricalDtype):   # into a character column
            rows[col] = rows[col].astype(object)
    return rows


def _big_set_stat(rows: pd.DataFrame, is_2d: bool) -> dict[str, Any]:
    """The statistics that a big intervals set's .meta keeps of a chromosome (pair) with the
    intervals *rows* (R's gintervals_stats)."""
    np = _numpy
    if is_2d:
        c = {k: rows[k].to_numpy(dtype=np.int64) for k in ("start1", "end1", "start2", "end2")}
        ids = [np.repeat(np.asarray(_pymisha.pm_chrom_ids([str(rows[k].iloc[0])]), dtype=np.int64), len(rows))
               for k in ("chrom1", "chrom2")]
        overlaps = False
        try:
            _pymisha.pm_verify_no_overlaps_2d(ids[0], c["start1"], c["end1"], ids[1], c["start2"], c["end2"])
        except _pymisha.error as e:
            if "overlap" not in str(e):
                raise
            overlaps = True
        surface = ((c["end1"] - c["start1"]).astype(float) * (c["end2"] - c["start2"])).sum()
        return {"contains_overlaps": overlaps, "size": float(len(rows)), "surface": float(surface)}

    start, end = rows["start"].to_numpy(dtype=np.int64), rows["end"].to_numpy(dtype=np.int64)
    order = np.argsort(start, kind="stable")
    start, end = start[order], np.maximum.accumulate(end[order])
    # an interval that starts a new one when overlapping (or also touching) ones are unified
    apart, apart_touching = start[1:] >= end[:-1], start[1:] > end[:-1]
    unified_start = start[np.r_[True, apart]]
    unified_end = end[np.r_[apart, True]]
    return {
        "contains_overlaps": not bool(apart.all()),
        "size": float(len(rows)),
        "unified_overlap_size": float(1 + apart.sum()),
        "unified_touching_size": float(1 + apart_touching.sum()),
        "range": float((rows["end"] - rows["start"]).sum()),
        "unified_overlap_range": float((unified_end - unified_start).sum()),
    }


def _write_big_set_file(path: str, rows: pd.DataFrame) -> None:
    """Writes *rows*, of _big_set_rows, as the file of a chromosome (pair) of a big intervals set."""
    from . import _r_serialize as rs

    columns = [(name, *rs._series_to_r_column(rows[name], True)) for name in rows.columns]
    with _shared._with_umask(), rs._write_file(path) as fh:
        rs._write_header(fh)
        rs._write_dataframe_sexp(fh, columns, len(rows))


def _update_big_set(
    path: Path, rows: pd.DataFrame | None, chroms: dict[str, str], stats: pd.DataFrame, zeroline: pd.DataFrame,
) -> None:
    """Replaces the file of the chromosome (pair) *chroms* of the big intervals set at *path* with
    *rows* (None: removes it) and writes its .meta. The other files, those of the set's index
    included, are not read or written; other files named by an alias of the chromosome (pair) are
    removed, as a reader could take them for it (R's gintervals.update)."""
    from ._r_serialize import write_dataframe_list

    file = path / "-".join(chroms.values())

    def save_meta() -> None:
        with _replaced_file(path / ".meta") as tmp:
            write_dataframe_list(tmp, {"stats": stats, "zeroline": zeroline})

    with _publication_locks([_namespace_publication_lock(path)]):
        if rows is None:
            save_meta()   # first: .meta must not list a chromosome with no file
            file.unlink(missing_ok=True)
        else:
            with _replaced_file(file) as tmp:
                _write_big_set_file(tmp, rows)
        files = _pymisha.pm_chrom_files(str(path), len(chroms) == 2, True)
        for *names, name in zip(*(files[c] for c in chroms), files["file"], strict=True):
            if names == list(chroms.values()) and name != file.name:
                (path / name).unlink(missing_ok=True)
        if rows is not None:
            save_meta()
    _shared._invalidate_dir_cache(path)
    _shared._touch_db_cache_dirty()


def gintervals_update(
    intervals_set: str,
    intervals: pd.DataFrame | None,
    chrom: str | None = None,
    chrom1: str | None = None,
    chrom2: str | None = None,
) -> None:
    """
    Update intervals for a specific chromosome in an existing intervals set.

    Replaces all intervals for the given chromosome (pair) with those of
    *intervals* on it; rows of *intervals* on other chromosomes are ignored.
    Pass intervals=None to delete all intervals for that chromosome.

    In a big intervals set (:func:`gintervals_is_bigset`), only the file of
    the chromosome is written. As in R misha, a big set left with at most
    1,000,000 intervals (or ``CONFIG['max_data_size']``, if smaller) becomes a
    one-file set.

    Several processes, those of R misha included, can update one set at once:
    each waits for the lock of the sets of its directory (a hidden file in it,
    ``.iattr.lock``).

    Parameters
    ----------
    intervals_set : str
        Name of the existing intervals set.
    intervals : DataFrame or None
        New intervals for the chromosome, or None to delete. Its columns must
        be those of the set, in the same order and of the same types.
    chrom : str, optional
        Chromosome to update (1D intervals). Mutually exclusive with chrom1/chrom2.
    chrom1, chrom2 : str, optional
        Chromosome pair to update (2D intervals). Both required for 2D.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If intervals set does not exist or belongs to a loaded dataset (not the
        working database), or no chrom/chrom1/chrom2 specified, or wrong
        dimensionality (e.g. ``chrom`` on a 2D set), or the columns of
        *intervals* differ from those of the set. In a big set, floats differ
        from integers, as in R misha (integers are taken for a column of
        floats).
    BlockingIOError
        If another process keeps the lock for 60 seconds.

    See Also
    --------
    gintervals_save : Save a new interval set.
    gintervals_load : Load a named interval set.
    gintervals_exists : Check if a named interval set exists.
    gintervals_ls : List named interval sets.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals(["1", "2"], [0, 0], [10000, 10000])
    >>> pm.gintervals_save(intervs, "testintervs")  # doctest: +SKIP
    >>> pm.gintervals_update("testintervs", pm.gintervals("2", 500, 5000), chrom="2")  # doctest: +SKIP
    >>> pm.gintervals_rm("testintervs", force=True)  # doctest: +SKIP
    """
    _checkroot()

    if chrom is None and chrom1 is None and chrom2 is None:
        raise ValueError(
            "Chromosome must be specified in chrom (for 2D intervals: chrom1, chrom2) parameter"
        )
    if chrom is not None and (chrom1 is not None or chrom2 is not None):
        raise ValueError("Cannot use chrom and chrom1/chrom2 in the same call")

    if not gintervals_exists(intervals_set):
        raise ValueError(f"Intervals set '{intervals_set}' does not exist")
    # written into the working database, so only a set of it (as gintervals_attr_set)
    from .intervals_attr import _check_writable
    _check_writable(intervals_set)

    path = _intervset_path(intervals_set)
    # A one-file set is read, changed and written in full, and so is the .meta of a big one: under the
    # lock of a one-file set's attributes, as in R misha, so that an update by another process meanwhile
    # is not lost
    with _attributes_lock(path.with_suffix(".iattr")):
        if _retry_stale(path.is_dir):
            # as the lock does for its own directory: an NFS client looks for the .meta that another
            # host put there last
            os.close(os.open(path, os.O_RDONLY))
        _update_set(intervals_set, path, intervals, chrom, chrom1, chrom2)


def _update_set(
    intervals_set: str, path: Path, intervals: pd.DataFrame | None,
    chrom: str | None, chrom1: str | None, chrom2: str | None,
) -> None:
    """gintervals_update of the set at *path*, with its arguments checked."""
    big = _retry_stale(path.is_dir)
    stats = existing = None
    if big:
        stats, template = _decode_intervals_meta(path / ".meta")
    else:
        existing = gintervals_load(intervals_set)
        template = _pandas.DataFrame(columns=["chrom", "start", "end"]) if existing is None else existing
    is_2d = {"chrom1", "chrom2"}.issubset(template.columns)

    if is_2d:
        if chrom1 is None or chrom2 is None:
            raise ValueError("chrom1 and chrom2 parameters must be specified")
        chroms = {"chrom1": _normalize_chroms([str(chrom1)])[0], "chrom2": _normalize_chroms([str(chrom2)])[0]}
    else:
        if chrom is None:
            raise ValueError("chrom parameter is not specified")
        chroms = {"chrom": _normalize_chroms([str(chrom)])[0]}

    def others(df: pd.DataFrame) -> pd.DataFrame:
        """The rows of *df* on the other chromosomes (pairs)."""
        same = _numpy.ones(len(df), dtype=bool)
        for col, name in chroms.items():
            same &= _numpy.asarray(df[col].astype(str) == name, dtype=bool)
        return df[~same]

    rows = None
    if intervals is not None:
        rows = _update_rows(intervals, intervals_set, template, chroms, typed=big or len(template) > 0, big=big)
        if len(rows) == 0:
            rows = None

    if stats is not None:
        for col in chroms:
            stats[col] = _normalize_chroms(stats[col].astype(str).tolist())
        stats = others(stats)
        if stats["size"].sum() + (0 if rows is None else len(rows)) > min(
                _config_limit("max_data_size"), _BIG_INTERVALS_SIZE):
            genome = gintervals_all()["chrom"].tolist()
            if rows is not None:
                rows = _big_set_rows(rows, template, is_2d, genome)
                stat = _pandas.DataFrame([{**chroms, **_big_set_stat(rows, is_2d)}])[list(stats.columns)]
                stats = _sort_by_chrom(_pandas.concat([stats, stat], ignore_index=True), list(chroms))
            for col in chroms:
                stats[col] = _pandas.Categorical(stats[col], categories=genome)
            _update_big_set(path, rows, chroms, stats, template)
            return
        with _no_max_data_size():
            existing = gintervals_load(intervals_set)

    if existing is None:
        existing = template
    kept = others(existing).copy()
    if rows is not None:
        kept = _pandas.concat([kept, rows], ignore_index=True) if len(kept) > 0 else rows
    _replace_intervals_set(kept, intervals_set)


def gintervals_mapply(
    func: Callable[..., Any],
    *exprs: str,
    intervals: pd.DataFrame | str | None = None,
    iterator: Any = None,
    intervals_set_out: str | None = None,
    colnames: str = "value",
    enable_gapply_intervals: bool = False,
    band: tuple[int, int] | tuple[float, float] | None = None,
) -> pd.DataFrame | None:
    """
    Apply a function to track expression values for each interval.

    Evaluates track expressions for each interval and passes the resulting
    value arrays to *func*. The return value of *func* becomes a new column
    in the output.

    Parameters
    ----------
    func : callable
        Function to apply. Receives one numpy array per track expression:
        the values of the iterator bins in the interval (in reverse order
        for an interval on strand -1). It must return a single number, stored
        as a float; an interval with no iterator bin gets NaN without a call.
        If *enable_gapply_intervals* is True, also receives a keyword
        argument ``gapply_intervals``: a DataFrame (chrom, start, end, or
        the 2D coordinates) of the iterator bins in the interval, the bins
        whose values are passed, in genomic order (also on strand -1), as R's
        ``GAPPLY.INTERVALS``.
    *exprs : str
        Track expressions to evaluate.
    intervals : DataFrame
        Intervals to process.
    iterator : optional
        Track expression iterator: its bins in each interval give the values
        passed to *func*.
    intervals_set_out : str, optional
        If given, save result as an intervals set and return None.
    colnames : str, default "value"
        Name of the result column.
    enable_gapply_intervals : bool, default False
        When True, ``func`` is called with an additional
        ``gapply_intervals`` keyword argument holding the iterator bins of
        the current interval (see *func*). ``func`` must accept
        ``**kwargs`` or an explicit ``gapply_intervals`` parameter.
    band : (int, int), optional
        2D-band filter for 2D track expressions. Forwarded to
        :func:`gextract`. With 1D intervals it raises ``ValueError``; R misha ignores it.

    Returns
    -------
    DataFrame or None
        The intervals, one row each, with an additional column containing
        func results, or None if intervals_set_out is specified.

    See Also
    --------
    giterator_intervals : Inspect iterator bin boundaries.

    Examples
    --------
    >>> import pymisha as pm
    >>> import numpy as np
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_mapply(
    ...     np.max, "dense_track",
    ...     intervals=pm.gintervals(["1", "2"], 0, 10000),
    ... )  # doctest: +SKIP
    """
    _vt_edits.refuse_rows(*exprs)    # a row table is applied by gextract only

    from .extract import _maybe_load_intervals_set, gextract

    _checkroot()

    if intervals is None:
        raise ValueError("intervals parameter is required")
    # as R, before FUN runs (also when there are no intervals)
    if intervals_set_out is not None and gintervals_exists(intervals_set_out):
        raise ValueError(f"Intervals set '{intervals_set_out}' already exists")

    intervals = _maybe_load_intervals_set(intervals)
    assert isinstance(intervals, pd.DataFrame)
    strands = None  # the strand of each interval as R reads it: labels are "+"/"-"/...
    if "strand" in intervals.columns:
        _check_strand_column(intervals["strand"])
        strands = _str2strand_values(intervals["strand"])
        if strands is None:
            strands = intervals["strand"].to_numpy()

    expr_list = list(exprs)
    if not expr_list:
        raise ValueError("At least one track expression is required")
    _refuse_unsupported_2d_iterator(expr_list, intervals, iterator)
    coord_cols = (["chrom1", "start1", "end1", "chrom2", "start2", "end2"] if "chrom1" in intervals.columns
                  else ["chrom", "start", "end"])

    np = _numpy

    # As R: one row per interval, FUN given the values of the iterator bins in it,
    # all the expressions evaluated on the same bins
    query_intervals = intervals[coord_cols].reset_index(drop=True)
    n_intervals = len(query_intervals)
    cols = [f"_v{i}" for i in range(len(expr_list))]
    ext = gextract(expr_list, intervals=query_intervals, iterator=iterator, band=band, colnames=cols) \
        if n_intervals else None

    # the rows of each interval: gextract's intervalID is the 1-based input row
    bins = None  # the iterator bins, grouped by interval, for gapply_intervals
    if ext is None or len(ext) == 0:
        counts: np.ndarray = np.zeros(n_intervals, dtype=np.int64)
        vals = [np.empty(0) for _ in cols]
    else:
        iid = ext["intervalID"].to_numpy(dtype=np.int64) - 1
        order = np.argsort(iid, kind="stable")
        counts = np.bincount(iid, minlength=n_intervals)
        vals = [ext[c].to_numpy(dtype=float)[order] for c in cols]
        if enable_gapply_intervals:
            bins = ext[coord_cols].iloc[order].reset_index(drop=True)
    offsets = np.cumsum(counts) - counts

    reverse_flags = strands == -1 if strands is not None else None
    results = np.full(n_intervals, np.nan)
    for i in range(n_intervals):
        # an interval with no iterator bin is NaN, FUN is not called
        if not counts[i]:
            continue
        arrays = [v[offsets[i]:offsets[i] + counts[i]] for v in vals]
        if reverse_flags is not None and reverse_flags[i]:
            arrays = [a[::-1].copy() for a in arrays]
        if enable_gapply_intervals:
            assert bins is not None
            # as R's GAPPLY.INTERVALS: the interval's bins, in genomic order whatever its strand
            val = func(*arrays, gapply_intervals=bins.iloc[offsets[i]:offsets[i] + counts[i]].reset_index(drop=True))
        else:
            val = func(*arrays)
        # stored as a double, as R does; anything but a single number is an error
        arr = np.asarray(val)
        if arr.size != 1 or arr.dtype.kind not in "iuf":
            raise ValueError("Evaluation of function does not produce a single numeric value")
        results[i] = float(arr.ravel()[0])

    # Build result DataFrame: the intervals' columns and the values
    result_df = intervals.reset_index(drop=True).copy()
    result_df[colnames] = results

    if intervals_set_out is not None:
        if len(result_df) == 0:
            return None   # as R: no intervals, no set
        gintervals_save(result_df, intervals_set_out)
        return None

    return result_df


def _copy_file_contents(src_path: Path, dest_fh: IO[bytes], buffer_size: int = 1024 * 1024) -> int:
    total = 0
    with open(src_path, "rb") as src:
        while True:
            chunk = src.read(buffer_size)
            if not chunk:
                break
            dest_fh.write(chunk)
            total += len(chunk)
    return total


def _write_index_header_1d(fp: IO[bytes], num_entries: int, checksum: int) -> None:
    magic = b"MISHAI1D"
    version = 1
    flags = 0x01
    reserved = 0
    fp.write(struct.pack("<8sIIQQI", magic, version, num_entries, flags, checksum, reserved))


def _write_index_header_2d(fp: IO[bytes], num_entries: int, checksum: int) -> None:
    magic = b"MISHAI2D"
    version = 1
    flags = 0x01
    reserved = 0
    fp.write(struct.pack("<8sIIQQQ", magic, version, num_entries, flags, checksum, reserved))


def _check_reconvert(set_name: str, interv_path: Path, is_2d: bool) -> None:
    """A forced re-conversion of an indexed interval set rebuilds its index from its
    per-chromosome files only: the intervals of a chromosome (pair) that are only in the
    existing index would be dropped. Stops, before anything is changed, when a chromosome
    (pair) the set's .meta lists has no file of its own (named by it or by an alias, as the
    conversion lists them). R's .gintervals.check_reconvert."""
    stats, _ = _decode_intervals_meta(interv_path / ".meta")
    files = _pymisha.pm_chrom_files(str(interv_path), is_2d, True)
    if is_2d:
        have = set(zip(files["chrom1"], files["chrom2"], strict=True))
        listed = zip(stats["chrom1"].astype(str), stats["chrom2"].astype(str), strict=True)
        missing = [f"{c1}-{c2}" for c1, c2 in listed if (c1, c2) not in have]
    else:
        have_1d = set(files["chrom"])
        missing = [c for c in stats["chrom"].astype(str) if c not in have_1d]
    missing = list(dict.fromkeys(missing))
    if missing:
        more = f" (and {len(missing) - 5} more)" if len(missing) > 5 else ""
        raise ValueError(
            f"Cannot re-convert interval set {set_name} with force = TRUE: the intervals of "
            f"{', '.join(missing[:5])}{more} are only in its index, and the conversion rebuilds "
            "the index from per-chromosome files. Nothing was changed."
        )


def gintervals_convert_to_indexed(
    set_name: str,
    remove_old: bool = False,
    force: bool = False,
) -> None:
    """
    Convert a 1D big interval set to indexed format.

    Converts per-chromosome interval files into a single
    ``intervals.dat`` + ``intervals.idx`` pair, reducing file-descriptor
    usage from N files to 2. The indexed format is backward-compatible
    with all misha interval functions.

    Parameters
    ----------
    set_name : str
        Name of the 1D interval set to convert.
    remove_old : bool, default False
        If True, remove the old per-chromosome files after conversion.
    force : bool, default False
        If True, re-convert even if the set is already indexed.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If *set_name* is empty or the interval set does not exist.

    See Also
    --------
    gintervals_2d_convert_to_indexed : Convert a 2D interval set to indexed format.
    gintervals_is_indexed : Check if a set is already indexed.
    gintervals_save : Save intervals as a named set.
    gintervals_load : Load a named interval set.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_convert_to_indexed("my_intervals")  # doctest: +SKIP
    >>> pm.gintervals_convert_to_indexed("my_intervals", remove_old=True)  # doctest: +SKIP
    """
    if not isinstance(set_name, str) or not set_name:
        raise ValueError("set_name must be a non-empty string")
    _checkroot()
    _refuse_dataset_order("Interval set", set_name, gintervals_dataset(set_name))

    interv_path = _intervset_path(set_name)
    if not interv_path.exists():
        raise ValueError(f"Intervals set '{set_name}' does not exist")
    if not interv_path.is_dir():
        return

    idx_path = interv_path / "intervals.idx"
    if idx_path.exists() and not force:
        return
    _refuse_subdir_order(set_name, interv_path)
    with _conversion_lock(interv_path):
        # not when another process converted it while this one waited for the lock
        if force or not idx_path.exists():
            _pack_interval_set_1d(set_name, interv_path, remove_old)


def _check_has_files(set_name: str, interv_path: Path, files: dict) -> None:
    """Stops the conversion of a set whose .meta lists intervals when it has no file of them: its
    index would be of an empty set."""
    if not files["file"] and _decode_intervals_meta(interv_path / ".meta")[0]["size"].sum() > 0:
        raise ValueError(f"Interval set {set_name} has no per-chromosome files to convert. Nothing was changed.")


def _pack_interval_set_1d(set_name: str, interv_path: Path, remove_old: bool) -> None:
    """The conversion of gintervals_convert_to_indexed, under the lock of the set's attributes:
    a second conversion would pack the files that the first one is removing."""
    idx_path = interv_path / "intervals.idx"
    dat_path = interv_path / "intervals.dat"
    if idx_path.exists():
        _check_reconvert(set_name, interv_path, is_2d=False)

    dat_tmp = interv_path / _gdb_staging_name("intervals.dat")
    idx_tmp = interv_path / _gdb_staging_name("intervals.idx")

    chroms = gintervals_all()["chrom"].tolist()
    chrom_map = _chrom_id_map()

    # The chromosome files, listed once (GenomeTrack::ChromFiles, as R converts): by the
    # canonical name or an alias, those next to an existing index included. A file not
    # named by a chromosome stops the conversion, and so does one that cannot be read.
    files = _pymisha.pm_chrom_files(str(interv_path), False, True)
    if files["unnamed"]:
        raise ValueError(
            f"Intervals set {set_name}: file {files['unnamed'][0]} is not named by a chromosome"
        )
    _check_has_files(set_name, interv_path, files)
    used = {c: interv_path / f for c, f, u in zip(files["chrom"], files["file"], files["used"], strict=True) if u}
    # removed with remove_old, also those that the packed ones hid
    files_to_remove = [interv_path / f for f in files["file"]]

    entries = []
    crc = _crc64_init()
    current_offset = 0

    with _removed_on_error(dat_tmp, idx_tmp), open(dat_tmp, "wb") as dat_fh, open(idx_tmp, "wb") as idx_fh:
        _write_index_header_1d(idx_fh, len(chroms), 0)
        for chrom in chroms:
            chrom_file = used.get(chrom)
            length = 0
            if chrom_file is not None:
                length = _copy_file_contents(chrom_file, dat_fh)
            chrom_id = chrom_map[chrom]
            entry = (chrom_id, current_offset, length)
            entries.append(entry)
            idx_fh.write(struct.pack("<IQQI", chrom_id, current_offset, length, 0))
            crc = _crc64_incremental(crc, struct.pack("<I", chrom_id))
            crc = _crc64_incremental(crc, struct.pack("<Q", current_offset))
            crc = _crc64_incremental(crc, struct.pack("<Q", length))
            current_offset += length

        checksum = _crc64_finalize(crc)
        idx_fh.flush()
        idx_fh.seek(8 + 4 + 4 + 8)
        idx_fh.write(struct.pack("<Q", checksum))
        idx_fh.flush()
        os.fsync(idx_fh.fileno())
        dat_fh.flush()
        os.fsync(dat_fh.fileno())
        if os.fstat(dat_fh.fileno()).st_size != current_offset:
            raise OSError(f"{dat_tmp} has not the {current_offset} bytes written to it")

    os.replace(dat_tmp, dat_path)
    os.replace(idx_tmp, idx_path)

    if remove_old:
        for chrom_file in files_to_remove:
            try:
                chrom_file.unlink()
            except FileNotFoundError:
                _logger.debug("%s was already gone", chrom_file, exc_info=True)
    return


def gintervals_2d_convert_to_indexed(
    set_name: str,
    remove_old: bool = False,
    force: bool = False,
) -> None:
    """
    Convert a 2D big interval set to indexed format.

    Converts per-chromosome-pair interval files into a single
    ``intervals2d.dat`` + ``intervals2d.idx`` pair.  This dramatically
    reduces file-descriptor usage, especially for genomes with many
    chromosomes (from N*(N-1)/2 files to 2).

    Parameters
    ----------
    set_name : str
        Name of the 2D interval set to convert.
    remove_old : bool, default False
        If True, remove the old per-pair files after conversion.
    force : bool, default False
        If True, re-convert even if the set is already indexed.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If *set_name* is empty or the interval set does not exist.

    See Also
    --------
    gintervals_convert_to_indexed : Convert a 1D interval set to indexed format.
    gintervals_is_indexed : Check if a set is already indexed.
    gintervals_save : Save intervals as a named set.
    gintervals_load : Load a named interval set.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_2d_convert_to_indexed("my_2d_intervals")  # doctest: +SKIP
    >>> pm.gintervals_2d_convert_to_indexed("my_2d_intervals", remove_old=True)  # doctest: +SKIP
    """
    if not isinstance(set_name, str) or not set_name:
        raise ValueError("set_name must be a non-empty string")
    _checkroot()
    _refuse_dataset_order("Interval set", set_name, gintervals_dataset(set_name))

    interv_path = _intervset_path(set_name)
    if not interv_path.exists():
        raise ValueError(f"Intervals set '{set_name}' does not exist")
    if not interv_path.is_dir():
        return

    idx_path = interv_path / "intervals2d.idx"
    if idx_path.exists() and not force:
        return
    _refuse_subdir_order(set_name, interv_path)
    with _conversion_lock(interv_path):
        # not when another process converted it while this one waited for the lock
        if force or not idx_path.exists():
            _pack_interval_set_2d(set_name, interv_path, remove_old)


def _pack_interval_set_2d(set_name: str, interv_path: Path, remove_old: bool) -> None:
    """The conversion of gintervals_2d_convert_to_indexed, under the lock of the set's attributes:
    a second conversion would pack the files that the first one is removing."""
    idx_path = interv_path / "intervals2d.idx"
    dat_path = interv_path / "intervals2d.dat"
    if idx_path.exists():
        _check_reconvert(set_name, interv_path, is_2d=True)

    dat_tmp = interv_path / _gdb_staging_name("intervals2d.dat")
    idx_tmp = interv_path / _gdb_staging_name("intervals2d.idx")

    chrom_map = _chrom_id_map()

    # The per-pair files, listed once (GenomeTrack::ChromFiles, as R converts): by the
    # canonical names or aliases, those next to an existing index included, sorted by
    # chrom ids. A file not named by a chromosome pair stops the conversion, and so does
    # one that cannot be read.
    files = _pymisha.pm_chrom_files(str(interv_path), True, True)
    if files["unnamed"]:
        raise ValueError(
            f"Intervals set {set_name}: file {files['unnamed'][0]} is not named by a chromosome pair"
        )
    _check_has_files(set_name, interv_path, files)
    pair_files = sorted(
        (chrom_map[c1], chrom_map[c2], interv_path / f)
        for c1, c2, f, u in zip(files["chrom1"], files["chrom2"], files["file"], files["used"], strict=True)
        if u
    )
    # removed with remove_old, also those that the packed ones hid
    files_to_remove = [interv_path / f for f in files["file"]]

    crc = _crc64_init()
    current_offset = 0

    with _removed_on_error(dat_tmp, idx_tmp), open(dat_tmp, "wb") as dat_fh, open(idx_tmp, "wb") as idx_fh:
        _write_index_header_2d(idx_fh, len(pair_files), 0)
        for chrom1_id, chrom2_id, path in pair_files:
            length = _copy_file_contents(path, dat_fh)
            idx_fh.write(struct.pack("<IIQQI", chrom1_id, chrom2_id, current_offset, length, 0))
            crc = _crc64_incremental(crc, struct.pack("<I", chrom1_id))
            crc = _crc64_incremental(crc, struct.pack("<I", chrom2_id))
            crc = _crc64_incremental(crc, struct.pack("<Q", current_offset))
            crc = _crc64_incremental(crc, struct.pack("<Q", length))
            current_offset += length

        checksum = _crc64_finalize(crc)
        idx_fh.flush()
        idx_fh.seek(8 + 4 + 4 + 8)
        idx_fh.write(struct.pack("<Q", checksum))
        idx_fh.flush()
        os.fsync(idx_fh.fileno())
        dat_fh.flush()
        os.fsync(dat_fh.fileno())
        if os.fstat(dat_fh.fileno()).st_size != current_offset:
            raise OSError(f"{dat_tmp} has not the {current_offset} bytes written to it")

    os.replace(dat_tmp, dat_path)
    os.replace(idx_tmp, idx_path)

    if remove_old:
        for path in files_to_remove:
            try:
                path.unlink()
            except FileNotFoundError:
                _logger.debug("%s was already gone", path, exc_info=True)
    return


def gintervals_is_indexed(intervals_set: str) -> bool:
    """
    Check whether a big interval set is stored in indexed format.

    Indexed format means the set uses ``intervals.idx``/``intervals.dat``
    (1D) or ``intervals2d.idx``/``intervals2d.dat`` (2D) files instead
    of per-chromosome files.

    Parameters
    ----------
    intervals_set : str
        Name of the interval set to check.

    Returns
    -------
    bool
        ``True`` if the set is a big (directory-based) interval set
        stored in indexed format, ``False`` otherwise (including
        non-directory sets).

    Raises
    ------
    ValueError
        If the interval set does not exist.

    See Also
    --------
    gintervals_convert_to_indexed : Convert a 1D set to indexed format.
    gintervals_2d_convert_to_indexed : Convert a 2D set to indexed format.
    gintervals_exists : Check if a named interval set exists.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_is_indexed("annotations")
    False
    """
    if not isinstance(intervals_set, str):
        raise ValueError("intervals_set must be a string")
    path = _intervset_path(intervals_set)
    if not path.exists() or not path.is_dir():
        return False
    return _intervset_is_indexed(path, allow_updates=False)


def giterator_cartesian_grid(
    intervals1: pd.DataFrame,
    expansion1: Any,
    intervals2: pd.DataFrame | None = None,
    expansion2: Any | None = None,
    min_band_idx: int | None = None,
    max_band_idx: int | None = None,
    *,
    stream: bool = False,
) -> pd.DataFrame | Any:
    """
    Create a 2D cartesian-grid iterator as 2D intervals.

    When ``stream=True``, returns a :class:`~pymisha._iterator_policy.CartesianGridSpec`
    that can be passed to :func:`gextract` as the ``iterator=`` argument.
    The C++ scanner will generate the cartesian-product cells on the fly
    during extraction, without materializing the full grid first.

    When ``stream=False`` (default), materializes all cells as a DataFrame.

    The grid is built from 1D interval centers and expansion breakpoints.
    For each center ``C`` and consecutive expansion pair ``(E[i], E[i+1])``,
    one 1D window ``[C + E[i], C + E[i+1])`` is created (clipped to chromosome
    bounds). The final result is the cartesian product of windows from
    ``intervals1`` and ``intervals2``.

    Parameters
    ----------
    intervals1 : DataFrame
        1D intervals with columns ``chrom``, ``start``, ``end``.
    expansion1 : sequence of int
        Expansion breakpoints around centers of ``intervals1``.
        Must contain at least two unique values.
    intervals2 : DataFrame, optional
        Second 1D interval source. If ``None``, ``intervals1`` is reused.
    expansion2 : sequence of int, optional
        Expansion breakpoints for ``intervals2``. If ``None``, ``expansion1``
        is reused.
    min_band_idx : int, optional
        Lower bound for center-index delta filtering (``idx1 - idx2``).
        Can be used only when ``intervals2`` is ``None``.
    max_band_idx : int, optional
        Upper bound for center-index delta filtering. Can be used only when
        ``intervals2`` is ``None``.
    stream : bool, default False
        If True, return a :class:`CartesianGridSpec` for ``iterator=`` instead
        of the cells (see above).

    Returns
    -------
    DataFrame or CartesianGridSpec
        2D intervals with columns:
        ``chrom1``, ``start1``, ``end1``, ``chrom2``, ``start2``, ``end2``,
        or with ``stream=True`` a :class:`CartesianGridSpec`.

    Raises
    ------
    ValueError
        If inputs are invalid.
    """
    if stream:
        from ._iterator_policy import CartesianGridSpec

        return CartesianGridSpec(
            intervals1=intervals1,
            expansion1=tuple(int(x) for x in expansion1),
            intervals2=intervals2,
            expansion2=tuple(int(x) for x in expansion2) if expansion2 is not None else None,
            min_band_idx=min_band_idx,
            max_band_idx=max_band_idx,
        )

    _checkroot()

    if intervals1 is None or expansion1 is None:
        raise ValueError(
            "Usage: giterator_cartesian_grid(intervals1, expansion1, "
            "intervals2=None, expansion2=None, min_band_idx=None, max_band_idx=None)"
        )

    use_band_idx = (min_band_idx is not None) or (max_band_idx is not None)
    if use_band_idx:
        if min_band_idx is None or max_band_idx is None:
            raise ValueError("Both min_band_idx and max_band_idx must be provided")
        if intervals2 is not None:
            raise ValueError("band.idx limit can only be used when intervals2 is None")
        min_band_idx = int(min_band_idx)
        max_band_idx = int(max_band_idx)
        if min_band_idx > max_band_idx:
            raise ValueError("min_band_idx exceeds max_band_idx")
    else:
        min_band_idx = 0
        max_band_idx = 0

    def _normalize_input_intervals(df, name):
        if not isinstance(df, _pandas.DataFrame):
            raise ValueError(f"{name} must be a DataFrame")
        if not {"chrom", "start", "end"}.issubset(df.columns):
            raise ValueError(f"{name} must contain chrom, start, end columns")
        out = df[["chrom", "start", "end"]].copy()
        out["chrom"] = _normalize_chroms(_chrom_names(out["chrom"]).tolist())
        out["start"] = _pandas.to_numeric(out["start"], errors="coerce").astype("Int64")
        out["end"] = _pandas.to_numeric(out["end"], errors="coerce").astype("Int64")
        out = out.dropna(subset=["start", "end"]).copy()
        if len(out) == 0:
            return _pandas.DataFrame(columns=["chrom", "start", "end", "center_idx"])
        out["start"] = out["start"].astype(_numpy.int64)
        out["end"] = out["end"].astype(_numpy.int64)
        out = out[out["end"] > out["start"]]
        out = out.sort_values(["chrom", "start", "end"]).reset_index(drop=True)
        out["center_idx"] = _numpy.arange(len(out), dtype=_numpy.int64)
        return out

    def _normalize_expansion(expansion, name):
        arr = _numpy.asarray(list(expansion), dtype=_numpy.int64)
        if arr.ndim != 1:
            raise ValueError(f"{name} must be a 1D sequence of integers")
        if arr.size < 2:
            raise ValueError(f"{name} must contain at least 2 values")
        unique_vals = _numpy.unique(arr)
        if unique_vals.size != arr.size:
            raise ValueError(f"{name} values must be unique")
        unique_vals.sort()
        return unique_vals

    i1 = _normalize_input_intervals(intervals1, "intervals1")
    i2 = i1 if intervals2 is None else _normalize_input_intervals(intervals2, "intervals2")

    e1 = _normalize_expansion(expansion1, "expansion1")
    e2 = e1 if expansion2 is None else _normalize_expansion(expansion2, "expansion2")

    chrom_sizes_df = gintervals_all()
    chrom_sizes = {
        str(chrom): int(end)
        for chrom, end in zip(chrom_sizes_df["chrom"], chrom_sizes_df["end"], strict=False)
    }

    def _build_windows(intervals_df, expansion):
        rows = []
        for row in intervals_df.itertuples(index=False):
            chrom = str(row.chrom)
            chrom_size = chrom_sizes.get(chrom)
            if chrom_size is None:
                continue
            center = (int(row.start) + int(row.end)) // 2
            for left, right in zip(expansion[:-1], expansion[1:], strict=False):
                start = center + int(left)
                end = center + int(right)
                if start < 0:
                    start = 0
                if end > chrom_size:
                    end = chrom_size
                if end <= start:
                    continue
                rows.append((int(row.center_idx), chrom, int(start), int(end)))
        return _pandas.DataFrame(rows, columns=["center_idx", "chrom", "start", "end"])

    w1 = _build_windows(i1, e1)
    w2 = _build_windows(i2, e2)
    if len(w1) == 0 or len(w2) == 0:
        return _pandas.DataFrame(
            columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
        )

    out_rows = []
    for r1 in w1.itertuples(index=False):
        for r2 in w2.itertuples(index=False):
            if use_band_idx:
                if r1.chrom != r2.chrom:
                    continue
                delta = int(r1.center_idx) - int(r2.center_idx)
                if delta < min_band_idx or delta > max_band_idx:
                    continue
            out_rows.append(
                (
                    r1.chrom,
                    int(r1.start),
                    int(r1.end),
                    r2.chrom,
                    int(r2.start),
                    int(r2.end),
                )
            )

    if not out_rows:
        return _pandas.DataFrame(
            columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
        )

    result = _pandas.DataFrame(
        out_rows,
        columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2"],
    )
    result = result.drop_duplicates()
    return result.sort_values(
        ["chrom1", "start1", "chrom2", "start2", "end1", "end2"]
    ).reset_index(drop=True)


def _resolve_2d_scope(intervals: pd.DataFrame | str | None) -> pd.DataFrame:
    """Resolve a scope argument to a 2D-intervals DataFrame for a 2D iterator.

    - ``None`` -> the whole 2D genome (all chromosome pairs, full rectangles),
      matching R's use of ``.misha$ALLGENOME`` as a 2D-iterator scope.
    - a 2D-track name -> the track's rectangles.
    - a named 2D interval set -> its rectangles.
    - a 2D DataFrame -> returned as-is.
    """
    from .extract import gextract
    from .tracks import _track_core_info, gtrack_exists

    if intervals is None:
        return _whole_genome_2d()

    if isinstance(intervals, str):
        if gtrack_exists(intervals):
            if int(_track_core_info(intervals, brief=True).get("dimensions", 1) or 1) != 2:
                raise ValueError(
                    f"Track '{intervals}' is not 2D; a cartesian-grid iterator "
                    "requires a 2D scope"
                )
            res = gextract(intervals, _gintervals_2d_all("full"))
            if res is None or len(res) == 0:
                return _pandas.DataFrame(
                    columns=["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
                )
            return res[["chrom1", "start1", "end1", "chrom2", "start2", "end2"]].copy()
        loaded = gintervals_load(intervals)
        if loaded is None or "chrom1" not in getattr(loaded, "columns", []):
            raise ValueError(
                f"Scope '{intervals}' is not a 2D interval set / 2D track"
            )
        return loaded

    if isinstance(intervals, _pandas.DataFrame) and "chrom1" in intervals.columns:
        return intervals

    _verify_iterator_dim(intervals, True)
    raise ValueError(
        "A cartesian-grid iterator requires a 2D scope (2D DataFrame, 2D track "
        "name, or None for the whole 2D genome)"
    )


def _enumerate_cartesian_grid_cells(
    spec: Any,
    intervals: pd.DataFrame | str | None,
    band: tuple[int, int] | tuple[float, float] | None,
) -> pd.DataFrame | None:
    """Enumerate the 2D cells of a CartesianGrid iterator over a 2D scope.

    Mirrors R's ``giterator.intervals(expr, scope, iterator = cartesian_grid)``:
    builds the grid (centers de-duplicated, adjacent-center expansions clipped
    at midpoints), intersects each cell with the scope rectangles, and applies
    the optional diagonal ``band``. Delegates to the C++ iterator port.
    """
    from .extract import _validate_band

    scope_df = _resolve_2d_scope(intervals)

    # chrom name <-> chromid (gintervals_all order == the C++ chromkey order).
    allg = gintervals_all()
    chrom2id = {str(c): i for i, c in enumerate(allg["chrom"].tolist())}
    id2chrom = {i: c for c, i in chrom2id.items()}

    def _chromids(names: Any) -> _numpy.ndarray:
        return _numpy.array(
            [chrom2id[str(c)] for c in names], dtype=_numpy.int32
        )

    def _to_1d_dict(df: pd.DataFrame) -> dict[str, Any]:
        d = df.copy()
        d["chrom"] = _normalize_chroms(_chrom_names(d["chrom"]).tolist())
        return {
            "chrom": _chromids(d["chrom"]),
            "start": d["start"].to_numpy(_numpy.int64),
            "end": d["end"].to_numpy(_numpy.int64),
        }

    empty_cols = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
    if len(scope_df) == 0 or len(spec.intervals1) == 0:
        return _pandas.DataFrame(columns=empty_cols)

    s = scope_df.copy()
    s["chrom1"] = _normalize_chroms(_chrom_names(s["chrom1"], "chrom1").tolist())
    s["chrom2"] = _normalize_chroms(_chrom_names(s["chrom2"], "chrom2").tolist())
    scope_dict = {
        "chrom1": _chromids(s["chrom1"]),
        "start1": s["start1"].to_numpy(_numpy.int64),
        "end1": s["end1"].to_numpy(_numpy.int64),
        "chrom2": _chromids(s["chrom2"]),
        "start2": s["start2"].to_numpy(_numpy.int64),
        "end2": s["end2"].to_numpy(_numpy.int64),
    }

    i1 = _to_1d_dict(spec.intervals1)
    i2 = None if spec.intervals2 is None else _to_1d_dict(spec.intervals2)
    e1 = _numpy.asarray(spec.expansion1, dtype=_numpy.int64)
    e2 = (
        None if spec.expansion2 is None
        else _numpy.asarray(spec.expansion2, dtype=_numpy.int64)
    )
    band_idx = (
        None if spec.min_band_idx is None
        else (int(spec.min_band_idx), int(spec.max_band_idx))
    )
    band_t = _validate_band(band)
    band_arg = None if band_t is None else (int(band_t[0]), int(band_t[1]))

    out = _pymisha.pm_cartesian_grid_intervals(
        i1, e1, i2, e2, band_idx, scope_dict, band_arg
    )

    return _pandas.DataFrame(
        {
            "chrom1": [id2chrom[i] for i in out["chrom1"]],
            "start1": out["start1"],
            "end1": out["end1"],
            "chrom2": [id2chrom[i] for i in out["chrom2"]],
            "start2": out["start2"],
            "end2": out["end2"],
        }
    )


def _run_2d_iterator_coords(
    policy_dict: dict[str, Any],
    scope_df: pd.DataFrame,
    band: tuple[int, int] | tuple[float, float] | None,
) -> pd.DataFrame | None:
    """Enumerate a 2D iterator policy's cells over a 2D scope (coords only).

    Runs the C++ 2D scanner (``pm_extract_2d_scanner``) with an empty var list
    so it emits only the iterator cell coordinates, then maps chromids back to
    names. ``policy_dict`` is any policy the scanner accepts (``fixed_rect``,
    ``track_rects``, ``cartesian_grid``, ``intervals``).
    """
    from .extract import _validate_band

    # chrom name <-> chromid (gintervals_all order == the C++ chromkey order).
    allg = gintervals_all()
    chrom2id = {str(c): i for i, c in enumerate(allg["chrom"].tolist())}
    id2chrom = {i: c for c, i in chrom2id.items()}

    def _chromids(names: Any) -> _numpy.ndarray:
        return _numpy.array([chrom2id[str(c)] for c in names], dtype=_numpy.int32)

    empty_cols = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
    if len(scope_df) == 0:
        return _pandas.DataFrame(columns=empty_cols)

    s = scope_df.copy()
    s["chrom1"] = _normalize_chroms(_chrom_names(s["chrom1"], "chrom1").tolist())
    s["chrom2"] = _normalize_chroms(_chrom_names(s["chrom2"], "chrom2").tolist())
    scope_dict = {
        "chrom1": _chromids(s["chrom1"]),
        "start1": s["start1"].to_numpy(_numpy.int64),
        "end1": s["end1"].to_numpy(_numpy.int64),
        "chrom2": _chromids(s["chrom2"]),
        "start2": s["start2"].to_numpy(_numpy.int64),
        "end2": s["end2"].to_numpy(_numpy.int64),
    }

    band_t = _validate_band(band)
    band_arg = None if band_t is None else (int(band_t[0]), int(band_t[1]))

    from .extract import _forked_2d

    out = _forked_2d(lambda: _pymisha.pm_extract_2d_scanner(policy_dict, scope_dict, [], [], band_arg))

    return _pandas.DataFrame(
        {
            "chrom1": [id2chrom[i] for i in out["_chrom1"]],
            "start1": out["_start1"],
            "end1": out["_end1"],
            "chrom2": [id2chrom[i] for i in out["_chrom2"]],
            "start2": out["_start2"],
            "end2": out["_end2"],
        }
    )


def _enumerate_2d_fixedrect_cells(
    iterator: tuple[Any, Any] | list,
    intervals: pd.DataFrame | str | None,
    band: tuple[int, int] | tuple[float, float] | None,
) -> pd.DataFrame | None:
    """Enumerate the cells of a fixed-size 2D iterator over a 2D scope.

    Mirrors R's ``giterator.intervals(expr, scope, iterator = c(width, height))``:
    subdivides each scope rectangle into a fixed ``width x height`` grid, clips
    cells at the scope boundaries, applies the optional diagonal ``band``, and
    returns the cell coordinates (no track values). Delegates to the same C++
    FixedRect iterator the 2D scanner uses, run with an empty var list so it
    emits coordinates only.
    """
    width = int(float(iterator[0]))
    height = int(float(iterator[1]))
    if width <= 0 or height <= 0:
        raise ValueError(
            "A 2D fixed-bin iterator requires two positive bin sizes"
        )

    scope_df = _resolve_2d_scope(intervals)
    return _run_2d_iterator_coords(
        {"kind": "fixed_rect", "width": width, "height": height},
        scope_df, band,
    )


def _enumerate_2d_iterator_intervals(
    iterator: Any,
    intervals: pd.DataFrame | str | None,
    band: tuple[int, int] | tuple[float, float] | None,
) -> pd.DataFrame | None:
    """Enumerate the iteration cells of a 2D iterator over a 2D scope (coords only).

    Returns the 2D-interval coordinates an explicit 2D iterator would visit:
      * a numeric ``(width, height)`` tuple -> a fixed-rect grid,
      * a 2D rectangles/points track name -> the track's rects within the scope,
      * a :class:`CartesianGridSpec` -> the cartesian grid cells.
    Returns ``None`` for any iterator that is not a recognised 2D iterator
    (the caller then keeps its existing behaviour).
    """
    from ._iterator_policy import CartesianGridSpec
    from .tracks import _track_core_info, gtrack_exists

    iterator = _python_iterator(iterator)
    if isinstance(iterator, CartesianGridSpec):
        return _enumerate_cartesian_grid_cells(iterator, intervals, band)

    if (
        isinstance(iterator, (tuple, list))
        and len(iterator) == 2
        and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in iterator
        )
    ):
        return _enumerate_2d_fixedrect_cells(iterator, intervals, band)

    if (
        isinstance(iterator, str)
        and gtrack_exists(iterator)
        and int(_track_core_info(iterator, brief=True).get("dimensions", 1) or 1) == 2
    ):
        scope_df = _resolve_2d_scope(intervals)
        return _run_2d_iterator_coords(
            {"kind": "track_rects", "track_name": iterator},
            scope_df, band,
        )

    return None


def giterator_intervals(
    expr: str | None = None,
    intervals: pd.DataFrame | str | None = None,
    iterator: Any = None,
    band: tuple[int, int] | tuple[float, float] | None = None,
    intervals_set_out: str | None = None,
    interval_relative: bool = False,
    partial_bins: str = "clip",
) -> pd.DataFrame | None:
    """
    Return the iterator intervals grid without evaluating track expressions.

    This is useful for inspecting the bin boundaries that would be produced
    by a given iterator/interval combination before running a full extraction.

    Parameters
    ----------
    expr : str, optional
        Track expression (used to determine the implicit iterator when
        *iterator* is ``None``).  Pass ``None`` when an explicit numeric
        *iterator* is supplied.
    intervals : DataFrame, optional
        Genomic scope.  Defaults to :func:`gintervals_all` (whole genome).
    iterator : int or str, optional
        Numeric bin size or track name that defines the iterator.
    band : tuple of (int, int), optional
        Diagonal band ``(d1, d2)`` restricting a 2D iterator to rectangles
        whose offset from the diagonal lies within the band (as in
        :func:`gextract`). With 1D intervals it raises ``ValueError``; R
        misha ignores it.
    intervals_set_out : str, optional
        If given, save the resulting iterator intervals as a named interval
        set under this name and return ``None`` instead of a DataFrame
        (mirrors R's ``intervals.set.out``).
    interval_relative : bool, default False
        When ``True``, bins are aligned to each input interval's start
        rather than to chromosome position 0.  Requires a numeric
        *iterator*.
    partial_bins : str, default ``"clip"``
        How to handle bins that do not fit entirely within an interval.

        * ``"clip"`` — truncate the last bin at the interval boundary
          (default, current behavior).
        * ``"drop"`` — discard bins whose size is smaller than the full
          bin size.
        * ``"exact"`` — same as ``"drop"``.

    Returns
    -------
    DataFrame
        DataFrame with columns ``chrom``, ``start``, ``end``, in genome order, as
        R. With ``interval_relative=True`` it also has ``intervalID``, the
        1-based row of the input interval each bin comes from.

    Raises
    ------
    ValueError
        If neither *expr* nor *iterator* is provided.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.giterator_intervals(intervals=pm.gintervals("1", 0, 200), iterator=50)  # doctest: +SKIP
    >>> pm.giterator_intervals("dense_track", pm.gintervals("1", 0, 1000))  # doctest: +SKIP

    See Also
    --------
    gintervals_mapply : Apply a function to track values per interval.
    """
    _valid_partial_bins = ("clip", "drop", "exact")
    if partial_bins not in _valid_partial_bins:
        raise ValueError(
            f"partial_bins must be one of {_valid_partial_bins}, "
            f"got {partial_bins!r}"
        )

    if expr is None and iterator is None:
        raise ValueError(
            "At least one of 'expr' or 'iterator' must be provided."
        )
    _checkroot()
    _check_flag(interval_relative, "interval_relative", "interval_relative must be True or False")
    from .expr import _caller_namespace

    caller_ns = _caller_namespace(depth=1)
    if expr is not None and not interval_relative:   # R does not scan expr for relative bins
        if iterator is None:
            from .extract import _check_dim_vtrack_implicit_iterator, _check_implicit_iterator

            _check_implicit_iterator([expr])
            _check_dim_vtrack_implicit_iterator([expr], intervals, iterator)
        _check_iterator_expr(expr, iterator, caller_ns)

    if intervals_set_out is not None:
        from .expr import _expr_is_2d
        from .extract import _save_intervals_set_out

        with _no_max_data_size():   # limits each chromosome of the set (_save_intervals_set_out)
            df = _giterator_intervals_rows(expr, intervals, iterator, band, interval_relative, partial_bins,
                                           caller_ns)
        # as R: an empty set, of the iterator's dimension
        is_2d = _expr_is_2d(expr if expr is not None else [], iterator) or _is_2d_intervals_df(intervals)
        _save_intervals_set_out(df, intervals_set_out, ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
                                if is_2d else ["chrom", "start", "end"])
        return None

    df = _giterator_intervals_rows(expr, intervals, iterator, band, interval_relative, partial_bins, caller_ns)
    if df is not None and "chrom1" in df.columns:
        _check_result_size(len(df))     # as R; a 1D result is limited by the C++ iteration
    return df


def _check_iterator_expr(expr: str, iterator: Any, caller_ns: dict[str, Any]) -> None:
    """The errors of R's scan of expr over the iterator, with no data read, in R's order: an
    iterator name that is not a track or an intervals set; a 2D track with a 1D iterator, a 1D
    track with a 2D one (not checked with no iterator over a 2D expression), a virtual track with
    a dimension projection with a 1D iterator; a syntax error; a name that is not a track, a
    virtual track, a variable of caller_ns or an allowed function."""
    from . import _shared
    from ._safe_eval import UnsafeExpressionError, compile_safe_expression
    from .expr import _expr_is_2d, _expr_safe_name, _parse_expr_vars, _resolve_user_vars
    from .extract import _dim_vtrack_1d_message, _resolve_2d_vtrack_source, _unknown_iterator_error
    from .tracks import _track_dims as _dims
    from .tracks import gtrack_exists

    expr_eval, trks, vts, _ = _parse_expr_vars(expr, _shared._track_names_set(), set(_shared._VTRACKS))

    iter_2d: bool | None
    if iterator is None:
        iter_2d = None if _expr_is_2d(expr) else False
    elif isinstance(iterator, numbers.Number) and not isinstance(iterator, bool):
        iter_2d = False
    elif isinstance(iterator, pd.DataFrame):
        iter_2d = "chrom1" in iterator.columns
    elif isinstance(iterator, str):
        if gtrack_exists(iterator):
            iter_2d = _dims(iterator) == 2
        elif gintervals_exists(iterator):
            iter_2d = _expr_is_2d([], iterator)
        else:
            raise _unknown_iterator_error(iterator)
    else:
        iter_2d = _expr_is_2d([], iterator)

    if iter_2d is not None:
        for t in sorted(trks):
            if iter_2d and _dims(t) != 2:
                raise ValueError(f"2D iterator is applied to a 1D track {t} without explicit dimension projection")
            if not iter_2d and _dims(t) == 2:
                raise _pymisha.error(f"1D iterator is applied to a 2D track {t}")
        for v in sorted(vts):
            cfg = _shared._VTRACKS[v]
            src = cfg.get("src")
            if iter_2d and not cfg.get("dim"):
                _resolve_2d_vtrack_source(v)
            elif not iter_2d and cfg.get("dim"):
                raise ValueError(_dim_vtrack_1d_message(v))
            elif not iter_2d and isinstance(src, str) and gtrack_exists(src) and _dims(src) == 2:
                raise ValueError(f"Virtual track {v}: 1D iterator is applied to a 2D track {src}")

    names = {*(_expr_safe_name(t) for t in trks), *(_expr_safe_name(v) for v in vts)}
    if expr_eval in names:
        return      # a track or a virtual track alone
    user_vars = _resolve_user_vars(expr_eval, caller_ns)
    allowed = {"np", "numpy", "CHROM", "START", "END", *user_vars, *names}
    try:
        compile_safe_expression(expr_eval, allowed)
    except UnsafeExpressionError as exc:
        raise _shared._unsafe_expression_error(expr, exc) from exc


def _giterator_intervals_rows(expr, intervals, iterator, band, interval_relative, partial_bins, caller_ns):
    """giterator_intervals' rows (with intervals_set_out None); caller_ns holds the variables of
    the expression."""
    # CartesianGrid 2D iterator: enumerate the grid cells over the 2D scope
    # (R's giterator.intervals(expr, scope, iterator = cartesian_grid[, band])).
    from ._iterator_policy import CartesianGridSpec
    from .expr import _expr_is_2d
    iterator = _python_iterator(iterator)
    if isinstance(iterator, CartesianGridSpec):
        return _enumerate_cartesian_grid_cells(iterator, intervals, band=band)

    # Numeric 2D iterator c(width, height): a fixed-rect grid over a 2D scope
    # (R's giterator.intervals(expr, scope, iterator = c(width, height))). The
    # expr only matters when the iterator is implicit, so it is ignored here.
    if (
        isinstance(iterator, (tuple, list))
        and len(iterator) == 2
        and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) for x in iterator
        )
    ):
        return _enumerate_2d_fixedrect_cells(iterator, intervals, band=band)

    # Determine iterator policy
    itr = iterator
    if itr is None and expr is not None:
        # Try to resolve track bin size from expression (track name)
        from .tracks import _track_core_info, gtrack_exists
        if isinstance(expr, str) and gtrack_exists(expr):
            info = _track_core_info(expr, brief=True)
            bin_size = info.get("bin_size") or info.get("bin.size")
            # Dense track -> its fixed bins. Sparse / array / 2D track -> iterate
            # over the track's own intervals: pass the track name through, to be
            # resolved by the 2D branch below (dims==2) or by
            # _preprocess_intervals_iterator (1D sparse/array -> its intervals).
            itr = int(float(bin_size)) if bin_size is not None else expr
        elif isinstance(expr, str) and _expr_is_2d(expr):
            # a 2D expression: the rectangles of its scan, gextract's (below)
            itr = expr
        elif isinstance(expr, str):
            # an expression: gextract's implicit iterator (a bin size or a Sparse/Array track)
            from .extract import _implicit_iterator
            itr = _implicit_iterator([expr])
            if itr is None:
                raise ValueError(_shared._with_no_tracks_hint(f'Cannot implicitly determine iterator policy:\ntrack '
                                 f'expression "{expr}" does not contain any tracks.', expr))
        if itr is None:
            raise ValueError(
                "Could not determine iterator from expression. "
                "Pass an explicit numeric iterator."
            )

    if interval_relative and isinstance(itr, str):
        raise ValueError("interval_relative=True requires a numeric iterator.")

    # Support string iterators for tracks.
    if isinstance(itr, str):
        from .tracks import _track_core_info, gtrack_exists

        expr_2d = iterator is None and itr == expr and not gtrack_exists(itr) and _expr_is_2d(expr)
        if gtrack_exists(itr) or expr_2d:
            info = {"dimensions": 2} if expr_2d else _track_core_info(itr, brief=True)
            dims = int(info.get("dimensions", 1) or 1)
            if dims == 2:
                from .extract import gextract

                if intervals is None:
                    # R's ALLGENOME used as the scope for a 2D iterator covers
                    # all chrom pairs (full mode), so a bare 2D-track iterator
                    # visits every rectangle of the track - not just the
                    # intra-chromosomal (diagonal) ones.
                    intervals = _whole_genome_2d()
                elif isinstance(intervals, str):
                    # The scope may be an interval-set name *or* a 2D track name
                    # (its rectangles); _maybe_load_intervals_set handles both,
                    # whereas gintervals_load only knows interval sets.
                    from .extract import _maybe_load_intervals_set

                    intervals = _maybe_load_intervals_set(intervals)

                if intervals is None or len(intervals) == 0:
                    return None
                if not isinstance(intervals, _pandas.DataFrame) or "chrom1" not in intervals.columns:
                    raise ValueError("2D iterator is used along with 1D intervals")

                res = gextract(itr, intervals=intervals, iterator=None if expr_2d else itr, band=band,
                               vars=caller_ns)
                if res is None or len(res) == 0:
                    return None
                cols = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]  # no intervalID, as R
                return res[cols].drop_duplicates().reset_index(drop=True)

            bin_size = info.get("bin_size") or info.get("bin.size")
            if bin_size is not None:
                itr = int(float(bin_size))

    if intervals is None:
        intervals = gintervals_all()
    elif isinstance(intervals, str):
        # Resolve a named intervals set or a track name used as the scope
        # (1D track -> its intervals, 2D track -> its rectangles) - R parity.
        from .extract import _maybe_load_intervals_set

        intervals = _maybe_load_intervals_set(intervals)
        if isinstance(intervals, str):
            raise ValueError(_shared._with_unlisted_hint(f"Intervals set '{intervals}' does not exist", intervals))
        if intervals is None:
            return None

    if len(intervals) == 0:
        return _empty_relative_bins(intervals, interval_relative)

    # A 2D interval-set name used as the iterator (e.g. "test.bigintervs_2d_5")
    # is loaded to its rectangles so the DataFrame branch below routes it through
    # the scalable intersect, matching R's intervals 2D iterator.  (2D *track*
    # iterators are handled by the TrackRects path above.)
    if isinstance(itr, str) and gintervals_exists(itr):
        from .extract import _maybe_load_intervals_set

        _loaded_itr = _maybe_load_intervals_set(itr)
        if isinstance(_loaded_itr, _pandas.DataFrame) and _is_2d_intervals_df(_loaded_itr):
            itr = _loaded_itr

    # 2D intervals DataFrame as iterator: the iteration cells are the clipped
    # intersections of the iterator rects with the 2D scope (R's
    # TrackExpressionIntervals2DIterator builds a quadtree over the scope and
    # walks the iterator rects), in R's order, each with the 1-based row of its
    # scope interval as intervalID.  Coordinates only - no track values.
    if (
        isinstance(itr, _pandas.DataFrame)
        and _is_2d_intervals_df(itr)
        and isinstance(intervals, _pandas.DataFrame)
        and _is_2d_intervals_df(intervals)
    ):
        from .extract import _gextract_2d_units, _validate_band

        units = _gextract_2d_units(intervals, itr, _validate_band(band))
        if units is None or len(units) == 0:
            return None
        return units.drop(columns=["intervalID"], errors="ignore")  # as R

    if band is not None and isinstance(intervals, _pandas.DataFrame) and not _is_2d_intervals_df(intervals):
        raise ValueError("band parameter is only supported with 2D intervals")

    # Handle DataFrame-as-iterator
    intervals, itr, _itr_id_map = _preprocess_intervals_iterator(intervals, itr, canonic_scope=True)
    if isinstance(intervals, _pandas.DataFrame) and len(intervals) == 0:
        return _empty_relative_bins(intervals, interval_relative)
    if (not interval_relative and not isinstance(itr, str) and itr != -1
            and isinstance(intervals, _pandas.DataFrame) and not _is_2d_intervals_df(intervals)
            and len(intervals) > 1):
        _check_intervals_strand(intervals)   # read before merging, as R reads it
        intervals = _canonic_scope(intervals)  # as R merges the scope (interval_relative bins each interval)

    with _config_no_mt(_itr_id_map) as _cfg:
        if interval_relative:
            if isinstance(itr, bool) or not isinstance(itr, (int, float)):
                raise ValueError(
                    "interval_relative=True requires a numeric iterator."
                )
            cfg = dict(_cfg)
            cfg["interval_relative"] = True
        else:
            cfg = _cfg

        result = _pymisha.pm_iterate(_df2pymisha(intervals), itr, cfg)
    df = _object_chroms(_pymisha2df(result), as_strings=True)
    if df is not None:
        from .extract import _genome_order
        df = _genome_order(df, intervals)  # rows by genome position, as R
    df = _remap_interval_ids(df, _itr_id_map)

    if (
        partial_bins in ("drop", "exact")
        and df is not None
        and len(df) > 0
        and isinstance(itr, (int, float))
    ):
        bin_size = int(itr)
        sizes = df["end"] - df["start"]
        df = df[sizes >= bin_size].reset_index(drop=True)

    if df is not None and not interval_relative:
        # R returns the intervals only; with interval_relative, intervalID is the input row (R misha 5.15)
        df = df.drop(columns=["intervalID"], errors="ignore")

    return df


def _empty_relative_bins(intervals: Any, interval_relative: bool) -> pd.DataFrame | None:
    """giterator_intervals of an empty 1D scope: None, or with interval_relative R's frame of no
    row with intervalID."""
    if not interval_relative or _is_2d_intervals_df(intervals):
        return None
    return _pandas.DataFrame({"chrom": _pandas.Series([], dtype=object),
                              **{c: _pandas.Series([], dtype=_numpy.int64) for c in ("start", "end", "intervalID")}})


def gintervals_rbind(*intervals: pd.DataFrame | str, intervals_set_out: str | None = None) -> pd.DataFrame | None:
    """
    Concatenate interval sets (DataFrames and/or named interval-set strings).

    Parameters
    ----------
    *intervals : DataFrame or str
        One or more interval sets. Each argument can be a DataFrame or a
        named interval set (loaded via :func:`gintervals_load`).
    intervals_set_out : str, optional
        If provided, save the concatenated intervals via
        :func:`gintervals_save` and return ``None``.

    Returns
    -------
    DataFrame or None
        Concatenated intervals when *intervals_set_out* is ``None``.
        Otherwise returns ``None`` after saving.

    Raises
    ------
    ValueError
        If no interval arguments are provided, if an interval set does not
        exist, or if columns do not match exactly.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> i1 = pm.gextract("sparse_track", pm.gintervals(["1", "2"], 1000, 4000))  # doctest: +SKIP
    >>> i2 = pm.gextract("sparse_track", pm.gintervals(["2", "X"], 2000, 5000))  # doctest: +SKIP
    >>> pm.gintervals_save(i2, "tmp_intervs")  # doctest: +SKIP
    >>> pm.gintervals_rbind(i1, "tmp_intervs")  # doctest: +SKIP
    >>> pm.gintervals_rm("tmp_intervs", force=True)  # doctest: +SKIP

    See Also
    --------
    gintervals_load : Load a named interval set.
    gintervals_save : Save intervals as a named set.
    gintervals_canonic : Merge overlapping intervals within one set.
    """
    if not intervals:
        raise ValueError("Usage: gintervals_rbind([intervals]+, intervals_set_out=None)")

    _checkroot()

    loaded = []
    positions = []  # the 1-based argument of each frame in loaded
    expected_cols = None
    for idx, item in enumerate(intervals):
        if isinstance(item, str):
            if not gintervals_exists(item):
                raise ValueError(f"Intervals set '{item}' does not exist")
            df = gintervals_load(item)
        elif isinstance(item, _pandas.DataFrame):
            df = item
        else:
            raise TypeError(
                f"intervals argument {idx + 1} must be DataFrame or interval set name"
            )

        if df is None or len(df) == 0:
            continue

        cols = list(df.columns)
        if expected_cols is None:
            expected_cols = cols
        elif cols != expected_cols:
            raise ValueError("Cannot rbind interval sets: columns differ")

        loaded.append(df)
        positions.append(idx + 1)

    if not loaded:
        return None

    if len(loaded) > 1:
        loaded = _rbind_unify_cols(loaded, positions)
    result = _pandas.concat(loaded, ignore_index=True, sort=False)
    if intervals_set_out is not None:
        gintervals_save(result, intervals_set_out)
        return None
    return result


def _rbind_kind(col: pd.Series) -> str:
    """The R type a column binds as in gintervals_rbind: "factor" (a Categorical),
    "character" (strings), "logical", "integer", "double", or else its dtype's name."""
    dtype = col.dtype
    if isinstance(dtype, _pandas.CategoricalDtype):
        return "factor"
    if _pandas.api.types.is_bool_dtype(dtype):
        return "logical"
    if _pandas.api.types.is_integer_dtype(dtype):
        return "integer"
    if _pandas.api.types.is_float_dtype(dtype):
        return "double"
    if _pandas.api.types.is_string_dtype(dtype) and (
            not _pandas.api.types.is_object_dtype(dtype) or all(isinstance(v, str) for v in col.dropna())):
        return "character"
    return str(dtype)


def _rbind_unify_cols(frames: list[pd.DataFrame], positions: list[int]) -> list[pd.DataFrame]:
    """Give each column of the frames bound by gintervals_rbind the type R's rbind() gives
    it (R misha 5.17):

    - Categoricals, and strings bound to a categorical, become one Categorical whose
      categories are those of the categoricals and the values of the strings, in the order
      met (ordered when the first one and every other with categories is).
    - Categoricals bound to a string column become strings.
    - Boolean, integer and float columns become the widest of them.
    - A column of missing values only (None or NaN) takes the type of the others.

    Other columns whose types differ (a number and a string) are an error naming the column
    and the arguments it differs in (*positions*: the 1-based argument of each frame)."""
    np = _numpy
    frames = list(frames)
    copied: set[int] = set()
    describe = {"factor": "a factor", "double": "numeric"}
    for j, name in enumerate(frames[0].columns):
        cols = [f.iloc[:, j] for f in frames]
        dtypes = [c.dtype for c in cols]
        # (categoricals of the same categories have the same dtype)
        if all(d == dtypes[0] for d in dtypes):
            continue
        kinds = [_rbind_kind(c) for c in cols]
        # a column of missing values only (None or NaN: object, float or boolean), which R makes
        # logical (data.frame(x = NA)), takes the type of the others
        untyped = [(_pandas.api.types.is_object_dtype(c.dtype) or kinds[i] in ("double", "logical"))
                   and bool(c.isna().all())
                   for i, c in enumerate(cols)]
        typed = [i for i, u in enumerate(untyped) if not u] if not all(untyped) else list(range(len(cols)))
        first = typed[0]
        typed_kinds = {kinds[i] for i in typed}
        new: list[Any] = list(cols)
        if typed_kinds <= {"factor", "character"}:
            if kinds[first] == "factor":
                levels: dict[Any, None] = {}
                for i in typed:
                    vals = cols[i].cat.categories if kinds[i] == "factor" else cols[i].dropna()
                    levels.update(dict.fromkeys(vals))
                with_levels = [cols[i] for i in typed if kinds[i] == "factor" and len(cols[i].cat.categories)]
                ordered = bool(cols[first].cat.ordered) and all(c.cat.ordered for c in with_levels)
                for i, c in enumerate(cols):
                    new[i] = _pandas.Series(_pandas.Categorical(c.astype(object).where(c.notna(), None),
                                                                categories=list(levels), ordered=ordered),
                                            index=c.index)
            else:
                for i, c in enumerate(cols):
                    if kinds[i] == "factor" or untyped[i]:
                        new[i] = c.astype(object).where(c.notna(), None).astype(dtypes[first])
        elif typed_kinds <= {"logical", "integer", "double"}:
            widest = max(typed_kinds, key=("logical", "integer", "double").index)
            has_na = any(bool(c.isna().any()) for c in cols)
            if widest == "logical" and has_na:
                continue  # booleans with missing values: objects, as pandas binds them
            if widest == "integer" and has_na:
                widest = "double"  # a missing value is NaN
            target = {"logical": bool, "integer": np.int64, "double": np.float64}[widest]
            for i, c in enumerate(cols):
                new[i] = c.astype(target) if kinds[i] != widest or untyped[i] or widest == "double" else c
        elif all(dtypes[i] == dtypes[first] for i in typed) or (
                dtypes[first].kind in "mM" and all(dtypes[i].kind == dtypes[first].kind for i in typed)):
            # (dates or durations of different resolutions are bound by pandas)
            for i, c in enumerate(cols):
                if untyped[i]:
                    new[i] = _pandas.Series(_pandas.array([None] * len(c), dtype=dtypes[first]), index=c.index)
        else:
            other = next(i for i in typed if dtypes[i] != dtypes[first])
            raise ValueError(
                f"Cannot rbind objects: column '{name}' is {describe.get(kinds[first], kinds[first])} in object "
                f"{positions[first]} and {describe.get(kinds[other], kinds[other])} in object {positions[other]}"
            )
        for i in range(len(frames)):
            if new[i] is not cols[i]:
                if i not in copied:
                    frames[i] = frames[i].copy()
                    copied.add(i)
                frames[i].isetitem(j, new[i])
    return frames


def gintervals_mark_overlaps(
    intervals: pd.DataFrame | str,
    group_col: str = "overlap_group",
    unify_touching_intervals: bool = True,
) -> pd.DataFrame:
    """
    Mark groups of overlapping intervals with a shared group ID.

    Each interval in the input is assigned an integer group identifier.
    Intervals that overlap (or touch, when *unify_touching_intervals* is
    ``True``) share the same group ID.

    Parameters
    ----------
    intervals : DataFrame
        1D intervals with columns ``chrom``, ``start``, ``end`` and
        any additional data columns.
    group_col : str, default ``"overlap_group"``
        Name of the column to store group IDs.
    unify_touching_intervals : bool, default True
        Whether touching intervals (``end == start``) are considered
        overlapping.

    Returns
    -------
    DataFrame
        The original *intervals* with an added *group_col* column.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> import pandas as pd
    >>> intervs = pd.DataFrame({
    ...     "chrom": ["1", "1", "1", "1"],
    ...     "start": [11000, 100, 10000, 10500],
    ...     "end":   [12000, 200, 13000, 10600],
    ...     "data":  [10, 20, 30, 40],
    ... })
    >>> pm.gintervals_mark_overlaps(intervs)  # doctest: +SKIP

    See Also
    --------
    gintervals_canonic : Merge overlapping intervals.
    gintervals_intersect : Intersection of two interval sets.
    gintervals_annotate : Annotate intervals with nearest-neighbor columns.
    """
    intervals = _resolve_intervals(intervals)
    if intervals is None or len(intervals) == 0:
        raise ValueError("intervals cannot be None or empty")
    assert isinstance(intervals, pd.DataFrame)

    _checkroot()

    mapping: Any
    if _is_2d_intervals_df(intervals):
        canon = gintervals_canonic(intervals, unify_touching_intervals)
        if canon is None:
            result = intervals.copy()
            result[group_col] = 1
            return result

        mapping = canon.attrs.get("mapping")
        if mapping is None:
            raise RuntimeError("gintervals_canonic did not return a mapping attribute")
    else:
        # as gintervals_canonic, without the DataFrame of the canonical intervals
        _check_flag(unify_touching_intervals, "unify_touching_intervals",
                    "unify_touching_intervals argument must be True or False")
        canon_1d = _canonic_1d(intervals, unify_touching_intervals)
        if canon_1d is None:
            result = intervals.copy()
            result[group_col] = 1
            return result
        mapping = _numpy.asarray(canon_1d[1], dtype=_numpy.int64) + 1

    result = intervals.copy()
    # gintervals_canonic returns `mapping` already indexed by original input order
    # (mapping[orig_idx] = canonical interval index), so it maps straight onto the
    # original rows. The previous code re-permuted it into sorted order, which
    # scrambled the groups whenever the input was not already sorted by (chrom, start).
    result[group_col] = _numpy.asarray(mapping, dtype=_numpy.int64)
    return result


def gintervals_remove_overlaps(
    intervals: pd.DataFrame | str,
    select: str = "first",
    unify_touching_intervals: bool = True,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Keep one interval of each group of overlapping intervals.

    Groups overlapping intervals as :func:`gintervals_mark_overlaps` does and
    keeps one interval of each group, as R misha's
    ``gintervals.remove_overlaps``.

    Parameters
    ----------
    intervals : DataFrame or str
        1D intervals, or the name of an intervals set.
    select : {"first", "last", "random"}, default "first"
        Which interval of each group to keep: the first or last in row
        order, or a random one.
    unify_touching_intervals : bool, default True
        Whether touching intervals (``end == start``) count as overlapping.
    seed : int, optional
        Random seed for ``select="random"``.

    Returns
    -------
    DataFrame
        The kept rows, in their original order and with their original index.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> import pandas as pd
    >>> intervs = pd.DataFrame({
    ...     "chrom": ["1", "1", "1", "1"],
    ...     "start": [11000, 100, 10000, 10500],
    ...     "end":   [12000, 200, 13000, 10600],
    ...     "data":  [10, 20, 30, 40],
    ... })
    >>> pm.gintervals_remove_overlaps(intervs)["data"].tolist()
    [10, 20]

    See Also
    --------
    gintervals_mark_overlaps : Mark groups of overlapping intervals.
    gintervals_canonic : Merge overlapping intervals.
    """
    if select not in ("first", "last", "random"):
        raise ValueError("select must be 'first', 'last' or 'random'")
    intervals = _resolve_intervals(intervals)
    if intervals is None or len(intervals) == 0:
        raise ValueError("intervals cannot be None or empty")
    assert isinstance(intervals, pd.DataFrame)

    group = pd.Series(
        gintervals_mark_overlaps(intervals, "group", unify_touching_intervals)["group"].to_numpy()
    )
    if select == "random":
        # shuffle, keep the first row of each group, back to row order
        kept = group.sample(frac=1, random_state=seed).drop_duplicates().sort_index().index
    else:
        kept = group[~group.duplicated(keep=select)].index
    return intervals.iloc[kept.to_numpy()]


def gintervals_annotate(
    intervals: pd.DataFrame | str,
    annotation_intervals: pd.DataFrame | str,
    annotation_columns: str | list[str] | None = None,
    column_names: str | list[str] | None = None,
    dist_column: str | None = "dist",
    max_dist: float = float("inf"),
    na_value: Any = _numpy.nan,
    maxneighbors: int = 1,
    tie_method: str = "first",
    overwrite: bool = False,
    keep_order: bool = True,
    intervals_set_out: str | None = None,
    **kwargs: Any,
) -> pd.DataFrame | None:
    """
    Annotate intervals with columns from the nearest annotation intervals.

    For each interval in *intervals*, the nearest neighbor in
    *annotation_intervals* is found (via :func:`gintervals_neighbors`),
    and the specified annotation columns are copied over.

    Parameters
    ----------
    intervals : DataFrame
        Query intervals (1D or 2D).
    annotation_intervals : DataFrame
        Source intervals containing annotation data.
    annotation_columns : str or list of str, optional
        Columns to copy from *annotation_intervals*.  ``None`` means all
        non-coordinate columns.
    column_names : str or list of str, optional
        Output names for the annotation columns (must match length of
        *annotation_columns*).
    dist_column : str or None, default ``"dist"``
        Name for the distance column.  ``None`` to omit.  For 2D intervals
        two columns are added, with "1" and "2" appended to the name
        (``dist1`` and ``dist2`` by default, as in
        :func:`gintervals_neighbors`).
    max_dist : float, default ``inf``
        Maximum absolute distance.  Annotations farther away are replaced
        with *na_value*.  For 2D intervals a neighbor is within *max_dist*
        when ``dist1 + dist2 <= max_dist``, the distance by which
        :func:`gintervals_neighbors` ranks 2D neighbors.
    na_value : scalar or dict, default ``NaN``
        Fill value for annotations beyond *max_dist* or when no neighbor
        is found.  Can be a dict mapping column names to individual fill
        values.
    maxneighbors : int, default 1
        Number of nearest neighbors to consider.
    tie_method : str, default ``"first"``
        Tie-breaking strategy when multiple neighbors are equidistant.
        Only applies when ``maxneighbors > 1``.

        - ``"first"`` -- arbitrary but stable order (default).
        - ``"min.start"`` -- prefer the neighbor with the smaller start
          coordinate.
        - ``"min.end"`` -- prefer the neighbor with the smaller end
          coordinate.

        With 2D annotation intervals and ``maxneighbors > 1`` only
        ``"first"`` is supported.
    overwrite : bool, default False
        If ``True``, allow annotation columns to overwrite existing columns
        in *intervals*.
    keep_order : bool, default True
        Preserve original row order.
    intervals_set_out : str, optional
        Name of a new intervals set to save the result in, instead of
        returning it. A result without rows is not saved.
    **kwargs
        Additional keyword arguments passed to
        :func:`gintervals_neighbors` (e.g. ``mindist``, ``maxdist``).

    Returns
    -------
    DataFrame or None
        The input *intervals* with added annotation and distance columns,
        or ``None`` if *intervals_set_out* is given.

    Raises
    ------
    ValueError
        If annotation columns conflict with existing columns and
        *overwrite* is ``False``, or if *intervals_set_out* already exists.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals("1", [1000, 5000], [1100, 5050])
    >>> ann = pm.gintervals("1", [900, 5400], [950, 5500])
    >>> ann["remark"] = ["a", "b"]
    >>> ann["score"] = [10.0, 20.0]
    >>> pm.gintervals_annotate(intervs, ann)  # doctest: +SKIP
    >>> pm.gintervals_annotate(intervs, ann,
    ...     annotation_columns=["remark"],
    ...     column_names=["ann_remark"],
    ...     dist_column="ann_dist")  # doctest: +SKIP
    >>> pm.gintervals_annotate(intervs, ann,
    ...     annotation_columns=["remark"],
    ...     max_dist=200, na_value="no_ann")  # doctest: +SKIP
    >>> pm.gintervals_annotate(intervs, ann,
    ...     annotation_columns=["remark"],
    ...     maxneighbors=2,
    ...     tie_method="min.start")  # doctest: +SKIP

    See Also
    --------
    gintervals_neighbors : Find nearest neighbors between interval sets.
    gintervals_mark_overlaps : Mark groups of overlapping intervals.
    """
    intervals = _resolve_intervals(intervals)
    annotation_intervals = _resolve_intervals(annotation_intervals)
    if intervals is None or annotation_intervals is None:
        raise ValueError("intervals and annotation_intervals must not be None")
    assert isinstance(intervals, pd.DataFrame)
    assert isinstance(annotation_intervals, pd.DataFrame)

    _valid_tie_methods = ("first", "min.start", "min.end")
    if tie_method not in _valid_tie_methods:
        raise ValueError(
            f"tie_method must be one of {_valid_tie_methods}, got '{tie_method}'"
        )
    # ties are broken by start or end, which 2D intervals do not have
    is2d = _is_2d_intervals_df(annotation_intervals)
    if tie_method != "first" and maxneighbors > 1 and is2d:
        raise ValueError('tie_method other than "first" is supported for 1D intervals only')
    # the distance columns: for 2D intervals the two distances of gintervals_neighbors (dist1,
    # dist2 with the default dist_column)
    dist_columns = [] if dist_column is None else [dist_column + "1", dist_column + "2"] if is2d else [dist_column]

    _checkroot()
    if intervals_set_out is not None:   # as R, before the neighbors are searched
        validate_dotted_name(intervals_set_out, "interval set name")
        if gintervals_exists(intervals_set_out):
            raise ValueError(f"Intervals set '{intervals_set_out}' already exists")

    intervals = intervals.copy()
    annotation_intervals = annotation_intervals.copy()

    # Track original order
    intervals["_orig_order"] = _numpy.arange(len(intervals))

    # Determine annotation columns
    basic_cols = {"chrom", "start", "end", "chrom1", "start1", "end1",
                  "chrom2", "start2", "end2", "strand"}
    if annotation_columns is None:
        annotation_columns = [
            c for c in annotation_intervals.columns if c not in basic_cols
        ]
    elif isinstance(annotation_columns, str):
        annotation_columns = [annotation_columns]

    # Validate annotation columns exist
    missing = [c for c in annotation_columns if c not in annotation_intervals.columns]
    if missing:
        raise ValueError(
            f"Annotation columns not found in annotation_intervals: "
            f"{', '.join(missing)}"
        )

    # Set up output column names
    if isinstance(column_names, str):
        column_names = [column_names]
    if column_names is None:
        column_names = list(annotation_columns)
    elif len(column_names) != len(annotation_columns):
        raise ValueError(
            "column_names must have same length as annotation_columns"
        )

    # Check for column conflicts
    if not overwrite:
        existing_cols = set(intervals.columns)
        for dist_col in dist_columns:
            if dist_col in existing_cols:
                raise ValueError(
                    f"Distance column '{dist_col}' already exists in intervals. "
                    "Use overwrite=True or choose a different name."
                )
        conflicts = [c for c in column_names if c in existing_cols]
        if conflicts:
            raise ValueError(
                f"Annotation columns would overwrite existing columns: "
                f"{', '.join(conflicts)}. Use overwrite=True or provide "
                f"different column_names."
            )

    # Only the coordinates, the strand and the asked columns of the annotation set are used
    # below: the others of a long set are not passed through the neighbors search
    if len(annotation_intervals) >= _NEIGHBORS_BY_ROWS_MIN and annotation_intervals.columns.is_unique:
        wanted = basic_cols | set(annotation_columns)
        used = [c for c in annotation_intervals.columns if c in wanted]
        if len(used) < len(annotation_intervals.columns):
            annotation_intervals = annotation_intervals[used]

    # Find neighbors
    nbrs = gintervals_neighbors(
        intervals, annotation_intervals,
        maxneighbors=maxneighbors,
        na_if_notfound=True,
        **kwargs
    )

    # Handle empty result
    if nbrs is None or len(nbrs) == 0:
        result = intervals.copy()
        n = len(result)
        for _i, col_name in enumerate(column_names):
            fill = na_value[col_name] if isinstance(na_value, dict) and col_name in na_value else na_value
            result[col_name] = [fill] * n
        for dist_col in dist_columns:
            result[dist_col] = _numpy.nan
        return _save_set_or_return(result.drop(columns=["_orig_order"]), intervals_set_out)

    # Apply tie-breaking when maxneighbors > 1
    # as R misha 5.15: the neighbors result split by position (query columns, annotation
    # columns, distance), so a column name the two share cannot be confused
    n1, n2 = len(intervals.columns), len(annotation_intervals.columns)
    query_part = nbrs.iloc[:, :n1].copy()
    query_part.columns = intervals.columns
    ann_part = nbrs.iloc[:, n1:n1 + n2].copy()
    ann_part.columns = annotation_intervals.columns
    dist = nbrs.iloc[:, n1 + n2].to_numpy(dtype=float)
    dist2 = nbrs.iloc[:, n1 + n2 + 1].to_numpy(dtype=float) if is2d else None
    if tie_method != "first" and maxneighbors > 1:
        tie = ann_part["start" if tie_method == "min.start" else "end"].to_numpy()
        order = _numpy.lexsort((tie, _numpy.abs(dist), query_part["_orig_order"].to_numpy()))
        query_part, ann_part, dist = query_part.iloc[order], ann_part.iloc[order], dist[order]

    # annotations of a neighbor beyond max_dist are replaced: in 2D by its dist1 + dist2, the
    # distance gintervals_neighbors ranks 2D neighbors by
    to_fill = _numpy.isnan(dist)
    if _numpy.isfinite(max_dist):
        to_fill |= _numpy.abs(dist if dist2 is None else dist + dist2) > max_dist
    replaced = set(column_names) | set(dist_columns)
    output = query_part[[c for c in query_part.columns if c not in replaced]].reset_index(drop=True)
    for src_col, out_name in zip(annotation_columns, column_names, strict=True):
        col = ann_part[src_col].reset_index(drop=True)
        if to_fill.any():
            fill = na_value[out_name] if isinstance(na_value, dict) and out_name in na_value else na_value
            if _pandas.api.types.is_bool_dtype(col.dtype):
                # True, False and a missing value are pandas' nullable boolean; with a True or False
                # for the missing ones, plain bool; with any other, objects
                is_flag = isinstance(fill, (bool, _numpy.bool_))
                col = col.astype("boolean" if is_flag or _pandas.api.types.is_scalar(fill) and _pandas.isna(fill)
                                 else object)
                col = col.where(~to_fill, other=fill)
                if is_flag and not col.isna().any():
                    col = col.astype(bool)
            else:
                col = col.where(~to_fill, other=fill)
        output[out_name] = col
    if dist_columns:
        output[dist_columns[0]] = dist
    if dist2 is not None and dist_columns:
        output[dist_columns[1]] = dist2
    if keep_order:
        output = output.sort_values("_orig_order", kind="stable").reset_index(drop=True)
    return _save_set_or_return(output.drop(columns=["_orig_order"]), intervals_set_out)


def _save_set_or_return(result: pd.DataFrame | None, intervals_set_out: str | None) -> pd.DataFrame | None:
    """R misha's .gintervals.save_set_or_return: the result, or with intervals_set_out, None after
    saving the result under that name (nothing is saved when it is None or has no rows)."""
    if intervals_set_out is None:
        return result
    if result is not None and len(result):
        gintervals_save(result, intervals_set_out)
    return None


def gintervals_expand(
    intervals: pd.DataFrame | str,
    expansion: float | list[float] | Any,
) -> pd.DataFrame | None:
    """
    Expand intervals on both sides.

    Adds *expansion* bp to each side of every 1D interval, then clips the
    result to the chromosome boundaries (:func:`gintervals_force_range`), as
    R misha's ``gintervals.expand``.

    Parameters
    ----------
    intervals : DataFrame or str
        1D intervals, or the name of an intervals set.
    expansion : number or array-like
        bp added to each side: one value, or one per interval.

    Returns
    -------
    DataFrame or None
        The expanded intervals with their other columns, or ``None`` if none
        is left inside the genome.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_expand(pm.gintervals("1", [1000, 5000], [2000, 6000]), 100)  # doctest: +SKIP

    See Also
    --------
    gintervals_normalize : Resize intervals around their centers.
    gintervals_promoters : Strand-aware windows around the 5' end.
    gintervals_force_range : Clip intervals to the chromosomes.
    """
    intervals = _resolve_intervals(intervals)
    _checkroot()
    if intervals is None:
        raise ValueError("intervals cannot be None")
    assert isinstance(intervals, pd.DataFrame)
    out = intervals.copy()
    expansion = _numpy.asarray(expansion)
    out["start"] = out["start"] - expansion
    out["end"] = out["end"] + expansion
    return gintervals_force_range(out)


def gintervals_promoters(
    intervals: pd.DataFrame | str,
    upstream: int = 500,
    downstream: int = 50,
) -> pd.DataFrame | None:
    """
    Promoter windows around the 5' end of stranded intervals.

    Returns, for each interval, *upstream* bp before its 5' end and
    *downstream* bp from the 5' base on, following the interval's strand, as
    R misha's ``gintervals.promoters``. The 5' base is ``start`` for strand 1
    and ``end - 1`` for strand -1, so a window is ``upstream + downstream`` bp
    wide before clipping at the chromosome ends. On a 1 bp TSS set, such as
    the ``tss`` set that :func:`gdb_install_intervals` writes, this gives
    promoters; on transcripts it uses their first base.

    Strand 0 marks features on opposite strands merged into one interval, as
    :func:`gintervals_import_genes` does for a TSS that two genes share. For
    such an interval the window covers both the strand 1 and the strand -1
    window.

    Parameters
    ----------
    intervals : DataFrame or str
        Intervals with a ``strand`` column (1, -1 or 0), or the name of such
        an intervals set.
    upstream : int, default 500
        bp upstream of the 5' end.
    downstream : int, default 50
        bp downstream of the 5' end, the 5' base included.

    Returns
    -------
    DataFrame or None
        The windows with the other columns kept, clipped to the chromosome
        boundaries, or ``None`` if none is left inside the genome.

    Raises
    ------
    ValueError
        If there is no ``strand`` column or a strand is not 1, -1 or 0.

    Examples
    --------
    >>> import pymisha as pm
    >>> import pandas as pd
    >>> _ = pm.gdb_init_examples()
    >>> tss = pd.DataFrame({"chrom": "1", "start": [10000, 20000],
    ...                     "end": [10001, 20001], "strand": [1, -1]})
    >>> pm.gintervals_promoters(tss)[["start", "end"]].values.tolist()
    [[9500, 10050], [19951, 20501]]

    See Also
    --------
    gintervals_expand : Expand intervals on both sides.
    gintervals_import_genes : Import TSS, exon and UTR sets.
    """
    intervals = _resolve_intervals(intervals)
    _checkroot()
    if intervals is None:
        raise ValueError("intervals cannot be None")
    assert isinstance(intervals, pd.DataFrame)
    if "strand" not in intervals.columns:
        raise ValueError("intervals must have a strand column (1, -1 or 0)")
    strand = intervals["strand"].to_numpy()
    if not _numpy.isin(strand, (-1, 0, 1)).all():
        raise ValueError("strand must be 1, -1 or 0")
    start = intervals["start"].to_numpy()
    end = intervals["end"].to_numpy()
    plus_start, plus_end = start - upstream, start + downstream
    minus_start, minus_end = end - downstream, end + upstream
    is_plus, is_minus = strand == 1, strand == -1
    out = intervals.copy()
    out["start"] = _numpy.select(
        [is_plus, is_minus], [plus_start, minus_start], _numpy.minimum(plus_start, minus_start)
    )
    out["end"] = _numpy.select(
        [is_plus, is_minus], [plus_end, minus_end], _numpy.maximum(plus_end, minus_end)
    )
    return gintervals_force_range(out)


def gintervals_normalize(
    intervals: pd.DataFrame,
    size: int | list[int] | Any,
    intervals_set_out: str | None = None,
) -> pd.DataFrame | None:
    """
    Normalize intervals to a specified size by centering.

    Each interval is resized to the target *size* while keeping its center
    position.  A window that would cross a chromosome end is clipped at that
    end, so near the start or the end of a chromosome the returned interval is
    shorter than *size* (no warning is given).  Filter on ``end - start`` if
    the windows must all have the full size.

    Parameters
    ----------
    intervals : DataFrame
        1D intervals with columns ``chrom``, ``start``, ``end``.
    size : int or array-like
        Target interval size(s) in basepairs, before the clipping at
        chromosome ends.  Can be:

        - A single positive integer: all intervals get this size.
        - A vector matching the number of intervals: each interval gets its
          own target size.
        - A vector with ``len(intervals) == 1``: the single interval is
          replicated once per size (one-to-many expansion).
    intervals_set_out : str, optional
        Name of a new interval set to save the result in, instead of
        returning it. A result without rows is not saved.

    Returns
    -------
    DataFrame or None
        Normalized intervals, or ``None`` if *intervals_set_out* is given.

    Raises
    ------
    ValueError
        If *size* contains non-positive values, if vector length does not
        match the number of intervals, or if an interval has a missing
        coordinate, ``start >= end``, a negative start or an end past its
        chromosome.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals("1", [1000, 5000], [2000, 6000])
    >>> pm.gintervals_normalize(intervs, 500)  # doctest: +SKIP
    >>> pm.gintervals_normalize(intervs, [500, 1000])  # doctest: +SKIP
    >>> pm.gintervals_normalize(pm.gintervals("1", 1000, 2000), [500, 1000, 1500])  # doctest: +SKIP

    See Also
    --------
    gintervals_force_range : Clamp intervals to chromosome boundaries.
    gintervals_window : Create intervals centered on positions.
    """
    if intervals is None or len(intervals) == 0:
        raise ValueError("intervals cannot be None or empty")

    _checkroot()

    # Validate 2D intervals
    if "chrom1" in intervals.columns:
        raise ValueError("gintervals_normalize does not support 2D intervals")
    _check_intervals_strand(intervals)

    # Normalize size to numpy array
    size = _numpy.asarray(size, dtype=_numpy.int64).ravel()
    # one interval with several sizes gives a row a size. Measured: 148 to 185 bytes an interval at 2M to 9M
    _check_memory("gintervals_normalize", max(len(intervals), len(size)), 180, "intervals")
    if _numpy.any(size <= 0):
        raise ValueError("size must contain only positive values")

    n_intervals = len(intervals)
    n_sizes = len(size)

    # Handle one-to-many: single interval, multiple sizes
    if n_sizes > 1 and n_intervals == 1:
        intervals = intervals.iloc[_numpy.zeros(n_sizes, dtype=_numpy.int64)].reset_index(drop=True)
        n_intervals = n_sizes
    elif n_sizes > 1 and n_sizes != n_intervals:
        raise ValueError(
            f"Length of size vector ({n_sizes}) must match number of "
            f"intervals ({n_intervals}) or intervals must have exactly "
            f"1 row for one-to-many expansion"
        )

    # Broadcast scalar
    if len(size) == 1:
        size = _numpy.full(n_intervals, size[0], dtype=_numpy.int64)

    # Get chromosome sizes
    chrom_sizes = _chrom_sizes_exact()

    # Compute new intervals
    # an alias such as "1" is the database's chr1, as in misha
    chrom_names, chrom_codes = _normalized_chrom_codes(intervals["chrom"])
    chroms = _shared._names_column(chrom_names, chrom_codes)
    chrom_sz = _pandas.Series(chrom_names).map(chrom_sizes).to_numpy().astype(_numpy.int64)[chrom_codes]
    _validate_interval_coords(chroms, intervals["start"].to_numpy(), intervals["end"].to_numpy())
    starts = intervals["start"].values.astype(_numpy.int64)
    ends = intervals["end"].values.astype(_numpy.int64)

    past = ends > chrom_sz
    if past.any():
        i = int(_numpy.argmax(past))
        raise ValueError(f"Interval ({chroms[i]}, {starts[i]}, {ends[i]}): "
                         "end coordinate exceeds chromosome boundaries")

    # As R's gintervals_normalize (GenomeIntervalUtils.cpp): integer center, an
    # odd size's extra bp on the right, and the result clipped (not shifted) at
    # the chromosome ends.
    new_starts = (starts + ends) // 2 - size // 2
    new_ends = new_starts + size
    new_starts = _numpy.maximum(new_starts, 0)
    new_ends = _numpy.minimum(new_ends, chrom_sz)

    # Build result preserving extra columns
    result = _pandas.DataFrame({
        "chrom": chroms,
        "start": new_starts,
        "end": new_ends,
    })

    # Preserve extra columns
    basic_cols = {"chrom", "start", "end"}
    for col in intervals.columns:
        if col not in basic_cols:
            result[col] = intervals[col].to_numpy()

    return _save_set_or_return(result, intervals_set_out)


# Routing threshold for gintervals_random: dispatch to the C++ fast path when
# the genome has many contigs OR is large. Below this, the Python path is
# competitive and lets users keep numpy-seeded reproducibility.
_GINTERVALS_RANDOM_CPP_MIN_CHROMS = 1000
_GINTERVALS_RANDOM_CPP_MIN_BP = 10_000_000


class _NoRandomPositionsError(ValueError):
    """There is no position from which a window can be sampled."""


def _gintervals_random_python(
    size: int,
    n: int,
    dist_from_edge: float,
    all_genome: pd.DataFrame,
    mask: pd.DataFrame | None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Reference Python implementation, kept as the small-genome path.

    With *seed*, the positions are those numpy's global generator gives after
    ``numpy.random.seed(seed % 2**32)``, drawn from a generator of their own.
    Without it they are drawn from the global generator.
    """
    segments = []  # list of (chrom_name, seg_start, seg_end) where seg_end is exclusive

    for row in all_genome.itertuples(index=False):
        chrom = row.chrom
        chrom_size = int(row.end)
        lo = int(dist_from_edge)
        hi = chrom_size - int(dist_from_edge) - size

        if hi < lo:
            continue  # chromosome too short

        if mask is None:
            segments.append((chrom, lo, hi + 1))
        else:
            chrom_filter = mask[mask["chrom"] == chrom]
            if len(chrom_filter) == 0:
                segments.append((chrom, lo, hi + 1))
                continue

            cur_lo = lo
            for frow in chrom_filter.itertuples(index=False):
                fs = int(frow.start)
                fe = int(frow.end)
                excl_lo = max(cur_lo, fs - size + 1)
                excl_hi = min(hi, fe - 1)
                if excl_lo > cur_lo:
                    seg_end = min(excl_lo, hi + 1)
                    if seg_end > cur_lo:
                        segments.append((chrom, cur_lo, seg_end))
                if excl_hi >= cur_lo:
                    cur_lo = excl_hi + 1
            if cur_lo <= hi:
                segments.append((chrom, cur_lo, hi + 1))

    if not segments:
        raise _NoRandomPositionsError(
            f"No valid genomic positions for intervals of size {size} "
            f"with dist_from_edge {dist_from_edge}"
        )

    seg_chroms = [s[0] for s in segments]
    seg_starts = _numpy.array([s[1] for s in segments], dtype=_numpy.int64)
    seg_lengths = _numpy.array([s[2] - s[1] for s in segments], dtype=_numpy.int64)

    total_length = seg_lengths.sum()
    if total_length == 0:
        raise _NoRandomPositionsError("No valid genomic positions for random intervals")

    cum_lengths = _numpy.cumsum(seg_lengths)
    randint = _numpy.random.randint if seed is None else _numpy.random.RandomState(seed % 2**32).randint
    rand_positions = randint(0, total_length, size=n)

    seg_indices = _numpy.searchsorted(cum_lengths, rand_positions, side="right")
    offsets = rand_positions - _numpy.concatenate([[0], cum_lengths[:-1]])[seg_indices]

    result_chroms = [seg_chroms[i] for i in seg_indices]
    result_starts = seg_starts[seg_indices] + offsets
    result_ends = result_starts + size

    return _pandas.DataFrame({
        "chrom": result_chroms,
        "start": result_starts,
        "end": result_ends,
    })


def _gintervals_random_cpp(
    size: int,
    n: int,
    dist_from_edge: float,
    all_genome: pd.DataFrame,
    mask: pd.DataFrame | None,
    seed: int,
) -> pd.DataFrame:
    """C++ fast path. RNG is std::mt19937_64 seeded with ``seed``.

    The output is NOT bit-identical to the Python path (different RNG).
    For statistical purposes (mean position, per-chrom counts) the two
    paths are equivalent.
    """
    chrom_pm = _df2pymisha(all_genome[["chrom", "start", "end"]])
    filter_pm = (
        _df2pymisha(mask[["chrom", "start", "end"]])
        if mask is not None and len(mask) > 0
        else None
    )
    result = _pymisha.pm_intervals_random(
        int(size),
        int(n),
        float(dist_from_edge),
        chrom_pm,
        filter_pm,
        int(seed),
    )
    if result is None:
        raise ValueError("pm_intervals_random returned no result")
    return _pandas.DataFrame(result)


def gintervals_repeat(intervals: pd.DataFrame, n: Any) -> pd.DataFrame:
    """
    Repeat each interval a number of times.

    The copies of an interval are consecutive rows, in the order of *intervals*. This makes
    the rows of a library: several variants of every interval, each on a row of its own, as
    the iterator of a query and as the rows that edits name (``row=`` of the ``gseq_edit_*``
    functions).

    Parameters
    ----------
    intervals : DataFrame
        Intervals, 1D or 2D. All their columns are kept.
    n : int or array-like of int
        Number of copies: one number for all intervals, or one per interval. Zero drops the
        interval.

    Returns
    -------
    DataFrame
        The repeated intervals with a new index, plus ``window``: the 0-based row of
        *intervals* that the row is a copy of (as in :func:`gseq_edit_ism`).

    Raises
    ------
    ValueError
        If *n* is negative or not an integer, if its length is not the number of intervals,
        or if *intervals* already has a ``window`` column.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> peaks = pm.gintervals(1, [1000, 5000], [1200, 5200])
    >>> pm.gintervals_repeat(peaks, 2)
      chrom  start   end  window
    0  chr1   1000  1200       0
    1  chr1   1000  1200       0
    2  chr1   5000  5200       1
    3  chr1   5000  5200       1
    >>> pm.gintervals_repeat(peaks, [1, 2])["window"].tolist()
    [0, 1, 1]

    See Also
    --------
    gseq_edit_shuffle : Edits of the repeated rows, with ``row=``.
    gseq_edit_ism : Makes one row per substitution, with the same ``window`` column.
    """
    if not isinstance(intervals, pd.DataFrame):
        raise ValueError("intervals must be a DataFrame")
    if "window" in intervals.columns:
        raise ValueError("intervals already have a 'window' column; rename it")
    counts = _numpy.asarray(n)
    if counts.ndim == 1 and counts.size == 0:                        # an empty list has no integer dtype
        counts = counts.astype(_numpy.int64)
    if counts.dtype.kind not in "iu" or counts.ndim > 1:
        raise ValueError("n must be an integer, or one integer per interval")
    if counts.ndim == 1 and len(counts) != len(intervals):
        raise ValueError(f"{len(counts)} counts for {len(intervals)} intervals")
    if (counts < 0).any():
        raise ValueError("n must not be negative")
    if counts.dtype.kind == "u":     # numpy.repeat takes no uint64 counts
        if counts.size and int(counts.max()) > _numpy.iinfo(_numpy.int64).max:
            raise ValueError("n is too large")
        counts = counts.astype(_numpy.int64)
    window = _numpy.repeat(_numpy.arange(len(intervals), dtype=_numpy.int64), counts)
    out = intervals.iloc[window].reset_index(drop=True)
    out["window"] = window
    return out


def gintervals_random(
    size: int,
    n: int,
    dist_from_edge: float = 3_000_000,
    chromosomes: str | list[str] | None = None,
    mask: pd.DataFrame | None = None,
    seed: int | None = None,
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Generate random genomic intervals.

    Intervals are sampled uniformly from the genome (after excluding
    chromosome edges and optional filter regions).  Each interval is
    exactly *size* basepairs.

    Routing
    -------
    For million-contig genomes the implementation dispatches to a C++
    fast path that avoids per-chrom Python overhead. The heuristic is
    "> 1000 contigs OR > 10M bp total". The C++ path uses
    ``std::mt19937_64`` seeded with *seed* (without one, with a seed drawn
    from numpy's global generator) and is NOT bit-identical to the Python
    path, which uses a numpy generator seeded with *seed* (without one,
    numpy's global generator). On either path the same *seed* gives the same
    intervals, and ``numpy.random.seed`` reproduces a call made without
    *seed*.

    Parameters
    ----------
    size : int
        Interval size in basepairs (must be positive).
    n : int
        Number of intervals to generate (must be positive).
    dist_from_edge : float, default 3_000_000
        Minimum distance from chromosome boundaries.
    chromosomes : str or list of str, optional
        Restrict sampling to these chromosomes.
    mask : DataFrame, optional
        Intervals to exclude from sampling (columns ``chrom``, ``start``,
        ``end``). Sampled intervals are guaranteed not to overlap any
        masked region.
    seed : int, optional
        The same seed gives the same intervals, and leaves numpy's global
        generator as it was. Without it the intervals follow numpy's global
        generator (``numpy.random.seed``).
    filter : DataFrame, optional
        Backward-compatible alias for ``mask``.

    Returns
    -------
    DataFrame
        DataFrame with columns ``chrom``, ``start``, ``end``.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_random(100, 1000)  # doctest: +SKIP
    >>> pm.gintervals_random(100, 1000, chromosomes=["1"])  # doctest: +SKIP
    >>> pm.gintervals_random(100, 50, seed=60427)  # doctest: +SKIP

    See Also
    --------
    gintervals : Create intervals manually.
    gintervals_all : Return full-genome intervals.
    """
    _checkroot()

    if "filter" in kwargs:
        if mask is not None:
            raise ValueError("Specify only one of 'mask' or 'filter'")
        mask = kwargs.pop("filter")
    if kwargs:
        bad = ", ".join(sorted(kwargs))
        raise TypeError(f"Unexpected keyword argument(s): {bad}")

    if not isinstance(size, (int, _numpy.integer)) or size <= 0:
        raise ValueError("size must be a positive integer")
    if not isinstance(n, (int, _numpy.integer)) or n <= 0:
        raise ValueError("n must be a positive integer")
    if dist_from_edge < 0:
        raise ValueError("dist_from_edge must be non-negative")

    size = int(size)
    n = int(n)
    dist_from_edge = float(dist_from_edge)

    all_genome = gintervals_all()

    if isinstance(chromosomes, str):
        chromosomes = [chromosomes]
    if chromosomes is not None:
        if not isinstance(chromosomes, (list, tuple)):
            raise ValueError("chromosomes must be a list of strings")
        chromosomes = list(_normalize_chroms(chromosomes))
        all_genome = all_genome[all_genome["chrom"].isin(chromosomes)]
        if len(all_genome) == 0:
            raise ValueError(
                f"No chromosomes named {', '.join(chromosomes)} found in the genome"
            )

    if mask is not None:
        if not isinstance(mask, _pandas.DataFrame):
            raise ValueError("mask must be a DataFrame")
        if not {"chrom", "start", "end"}.issubset(mask.columns):
            raise ValueError("mask must have columns: chrom, start, end")
        if len(mask) > 0:
            mask = mask.copy()
            mask["chrom"] = _normalize_chroms(_chrom_names(mask["chrom"]).tolist())
            if chromosomes is not None:
                mask = mask[mask["chrom"].isin(chromosomes)]
            mask = gintervals_canonic(mask)
        if mask is None or len(mask) == 0:
            mask = None

    # Heuristic: dispatch to C++ for million-contig or very large genomes.
    total_chroms = len(all_genome)
    total_bp = int(all_genome["end"].sum()) if total_chroms > 0 else 0
    use_cpp = (
        total_chroms > _GINTERVALS_RANDOM_CPP_MIN_CHROMS
        or total_bp > _GINTERVALS_RANDOM_CPP_MIN_BP
    )

    if use_cpp:
        return _gintervals_random_cpp(
            size, n, dist_from_edge, all_genome, mask,
            # without a seed, one is drawn from numpy's global generator (numpy.random.seed)
            seed if seed is not None else int(_numpy.random.randint(0, 2**62, dtype=_numpy.int64)),
        )
    return _gintervals_random_python(size, n, dist_from_edge, all_genome, mask, seed)


def gintervals_rm(intervals_set: str, force: bool = False, db: str | None = None) -> None:
    """
    Remove a named interval set from the database.

    Parameters
    ----------
    intervals_set : str
        Name of the interval set to remove.
    force : bool, default False
        If True, do not raise an error if the interval set does not exist.
    db : str, optional
        The database or dataset (a path) to remove the set from, which must
        be connected: the working database or a loaded dataset, as R's
        ``db =``. By default the set is the one under the working directory.
        Either way, a set of the same name in another connected database is
        left as it is, and listed from there.

    Raises
    ------
    ValueError
        If the interval set does not exist and force is False, or if *db*
        is not connected.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gintervals_rm("my_intervals")  # doctest: +SKIP

    Returns
    -------
    None

    See Also
    --------
    gintervals_save : Save intervals as a named set.
    gintervals_load : Load a named interval set.
    gintervals_exists : Check if a named interval set exists.
    gintervals_ls : List named interval sets.
    """
    _checkroot()

    from . import _shared
    assert _shared._GROOT is not None

    validate_dotted_name(intervals_set, "intervals set name")  # an absolute path would escape the DB
    path_part = intervals_set.replace(".", "/")
    root = None   # the database given by db
    if db is None:
        # under the working directory (gdir_cd), as R misha does
        interv_path = Path(_shared._names_dir()) / f"{path_part}.interv"
    else:
        from .dataset import _normalize_path

        connected = {_normalize_path(r): r for r in [_shared._GROOT, *_shared._GDATASETS]}
        root = connected.get(_normalize_path(db))
        if root is None:
            raise ValueError(f"Database {_normalize_path(db)} is not connected")
        interv_path = Path(_shared._names_dir(root)) / f"{path_part}.interv"

    if not interv_path.exists():
        if force:
            return
        if db is not None:
            raise ValueError(f"Intervals set '{intervals_set}' does not exist in database {root}")
        raise ValueError(f"Intervals set '{intervals_set}' does not exist")

    # Remove the file (or directory for big interval sets)
    if interv_path.is_dir():
        if not _gdb_trash(interv_path, async_unlink=True):
            raise RuntimeError(
                f"failed to remove intervals directory: {interv_path}"
            )
    else:
        interv_path.unlink()
        # Also remove companion .iattr file for small interval sets
        iattr_path = interv_path.with_suffix(".iattr")
        if iattr_path.exists():
            iattr_path.unlink()

    # Drop from C++ cache so gintervals_ls() / gintervals_exists() see
    # the removal immediately (no pm_dbreload required). A copy in another
    # connected database, with db= or without, is the one listed now, as in R.
    try:
        if _interv_file(intervals_set) is None:
            _pymisha.pm_interv_unregister(intervals_set)
    except _pymisha.error:
        # The set is gone from disk either way; gintervals_ls() may keep
        # listing it until the next reload.
        _logger.warning("could not unregister interval set %r from the C++ cache", intervals_set,
                        exc_info=True)

    # Tell a sibling R session sharing this database that its .db.cache
    # is stale (R never sees pymisha's mutations otherwise).
    _shared._touch_db_cache_dirty(root)


def _open_genes_file(path_or_url: str) -> tuple[IO[str], str | None]:
    """Open a genes/annotations file, handling URLs, .gz, and plain files.

    Returns an open text-mode file handle (caller must close), which reads bytes that are not
    UTF-8 with errors="surrogateescape", for _import_fields.
    Also returns a temporary directory path that must be cleaned up, or None.
    """
    tmpdir = None
    filepath = path_or_url

    # Download if URL
    if path_or_url.startswith(("ftp://", "http://", "https://")):
        tmpdir = tempfile.mkdtemp(prefix="pymisha_genes_")
        local_name = os.path.basename(path_or_url)
        filepath = os.path.join(tmpdir, local_name)
        urllib.request.urlretrieve(path_or_url, filepath)

    # Decompress if gzipped
    if filepath.endswith(".gz"):
        return gzip.open(filepath, "rt", encoding="utf-8", errors="surrogateescape"), tmpdir
    return open(filepath, encoding="utf-8", errors="surrogateescape"), tmpdir  # noqa: SIM115


def _parse_annots_file(annots_file: IO[str], num_annots: int) -> dict[str, list[str]]:
    """Parse annotation file. Returns dict mapping gene_id -> list of annotation values.

    Each line is tab-separated. The first column is the gene ID, followed by
    annotation columns. The total number of fields per line must equal
    ``num_annots``.
    """
    id2annots = {}
    lineno = 0
    for raw_line in annots_file:
        lineno += 1
        line = _import_text(raw_line.rstrip("\n\r"))
        if not line:
            continue
        fields = line.split("\t", num_annots)
        if len(fields) < 1 or not fields[0]:
            raise ValueError(
                f"Annotation file, line {lineno}: invalid format"
            )
        if len(fields) != num_annots:
            raise ValueError(
                f"Annotation file, line {lineno}: number of annotation "
                f"columns ({len(fields)}) does not match annots_names "
                f"length ({num_annots})"
            )
        gene_id = fields[0]
        if gene_id in id2annots:
            raise ValueError(
                f"Annotation file: id {gene_id} appears more than once"
            )
        id2annots[gene_id] = fields
    return id2annots


def _parse_genes_file(
    genes_file: IO[str],
    id2annots: dict[str, list[str]],
    known_chroms: set[str],
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Parse a UCSC knownGene-format file and return raw interval lists.

    Parameters
    ----------
    genes_file : file-like
        Open text file in knownGene format (12 tab-separated columns).
    id2annots : dict
        Mapping from gene ID to annotation list (or empty dict).
    known_chroms : set
        Set of normalized chromosome names in the current database.

    Returns
    -------
    tuple of four lists
        (tss_records, exon_records, utr3_records, utr5_records).
        Each record is (chrom, start, end, strand, annots_or_None).
    """
    ID, CHROM, STRAND, TXSTART, TXEND = 0, 1, 2, 3, 4
    CDSSTART, CDSEND, EXONCOUNT, EXONSTARTS, EXONENDS = 5, 6, 7, 8, 9
    # PROTEINID=10, ALIGNID=11
    NUM_COLS = 12

    tss = []
    exons = []
    utr3: list[Any] = []
    utr5: list[Any] = []

    lineno = 0
    for raw_line in genes_file:
        lineno += 1
        line = raw_line.rstrip("\n\r")
        if not line:
            continue
        fields = _import_fields(line, "\t", (CHROM,))
        if len(fields) != NUM_COLS:
            raise ValueError(
                f"Genes file, line {lineno}: expected {NUM_COLS} columns, "
                f"got {len(fields)}"
            )

        gene_id = fields[ID]
        chrom_raw = fields[CHROM]
        strand_str = fields[STRAND]

        if not gene_id or not chrom_raw or not strand_str:
            raise ValueError(
                f"Genes file, line {lineno}: invalid file format"
            )

        # Normalize chromosome name
        try:
            chrom_norm = _normalize_chroms([chrom_raw])[0]
        except (_pymisha.error, ValueError, IndexError):
            _logger.debug("could not normalize chromosome %r on line %d; using it as given",
                          chrom_raw, lineno, exc_info=True)
            chrom_norm = chrom_raw

        # Skip chromosomes not in the database
        if chrom_norm not in known_chroms:
            continue

        # Parse strand
        if strand_str == "+":
            strand = 1
        elif strand_str == "-":
            strand = -1
        else:
            raise ValueError(
                f"Genes file, line {lineno}: invalid strand value "
                f"'{strand_str}'"
            )

        # Parse coordinates
        try:
            txstart = int(fields[TXSTART])
            txend = int(fields[TXEND])
        except ValueError:
            raise ValueError(
                f"Genes file, line {lineno}: invalid txStart/txEnd value"
            ) from None
        try:
            cdsstart = int(fields[CDSSTART])
            cdsend = int(fields[CDSEND])
        except ValueError:
            raise ValueError(
                f"Genes file, line {lineno}: invalid cdsStart/cdsEnd value"
            ) from None

        try:
            exoncount = int(fields[EXONCOUNT])
        except ValueError:
            raise ValueError(
                f"Genes file, line {lineno}: invalid exonCount value"
            ) from None
        if exoncount < 0:
            raise ValueError(
                f"Genes file, line {lineno}: invalid exonCount value"
            )

        # Parse exon starts (comma-separated, trailing comma)
        exon_starts_str = fields[EXONSTARTS]
        exon_ends_str = fields[EXONENDS]
        try:
            exon_starts = [
                int(x)
                for x in exon_starts_str.rstrip(",").split(",")
                if x
            ]
            exon_ends_list = [
                int(x)
                for x in exon_ends_str.rstrip(",").split(",")
                if x
            ]
        except ValueError:
            raise ValueError(
                f"Genes file, line {lineno}: invalid exonStarts/exonEnds "
                f"value"
            ) from None

        if len(exon_starts) != exoncount:
            raise ValueError(
                f"Genes file, line {lineno}: number of exonStarts values "
                f"does not match exonCount"
            )
        if len(exon_ends_list) != exoncount:
            raise ValueError(
                f"Genes file, line {lineno}: number of exonEnds values "
                f"does not match exonCount"
            )

        # Get annotations for this gene
        annots = id2annots.get(gene_id)

        # TSS
        if strand == 1:
            tss_start = txstart
            tss_end = txstart + 1
        else:
            tss_start = txend - 1
            tss_end = txend
        tss.append((chrom_norm, tss_start, tss_end, strand, annots))

        # Exons
        for i in range(exoncount):
            exons.append(
                (chrom_norm, exon_starts[i], exon_ends_list[i], strand, annots)
            )

        # UTRs: the parts of the exons outside the coding region. A
        # transcript without a coding region (cdsStart == cdsEnd) has none.
        if cdsstart < cdsend:
            before, after = (utr5, utr3) if strand == 1 else (utr3, utr5)
            for start, end in zip(exon_starts, exon_ends_list, strict=True):
                if start < min(end, cdsstart):
                    before.append((chrom_norm, start, min(end, cdsstart), strand, annots))
                if max(start, cdsend) < end:
                    after.append((chrom_norm, max(start, cdsend), end, strand, annots))

    return tss, exons, utr3, utr5


def _unify_intervals(
    records: list[Any],
    annots_names: list[str] | None,
) -> pd.DataFrame | None:
    """Unify (merge) overlapping intervals, combining strand and annotations.

    Follows R misha behaviour: overlapping intervals on the same chromosome are
    merged. If strands differ, strand is set to 0. Annotations from
    overlapping intervals are concatenated with semicolons (duplicates removed).

    Parameters
    ----------
    records : list of tuple
        Each tuple is (chrom, start, end, strand, annots_or_None).
    annots_names : list of str or None
        Annotation column names.

    Returns
    -------
    pandas.DataFrame or None
        DataFrame with columns chrom, start, end, strand, plus annotation
        columns. Returns None if records is empty.
    """
    if not records:
        return None

    num_annots = len(annots_names) if annots_names else 0

    # Sort by (chrom, start, end) -- same as R GIntervals::sort()
    records.sort(key=lambda r: (r[0], r[1], r[2]))

    # Merge overlapping intervals
    merged_chroms = []
    merged_starts = []
    merged_ends = []
    merged_strands = []
    merged_annots: list[list[str]] = [[] for _ in range(num_annots)]  # list of lists

    cur_chrom, cur_start, cur_end, cur_strand, cur_annot = records[0]
    # Annotation accumulator: sets of unique values per column
    annot_sets: list[set[str]] = [set() for _ in range(num_annots)]
    if cur_annot and num_annots > 0:
        for j in range(num_annots):
            if j < len(cur_annot) and cur_annot[j]:
                annot_sets[j].add(cur_annot[j])

    def _flush():
        merged_chroms.append(cur_chrom)
        merged_starts.append(cur_start)
        merged_ends.append(cur_end)
        merged_strands.append(cur_strand)
        for j in range(num_annots):
            # Concatenate sorted unique annotations with semicolons
            merged_annots[j].append(";".join(sorted(annot_sets[j])))

    for i in range(1, len(records)):
        chrom, start, end, strand, annot = records[i]
        if chrom != cur_chrom or start >= cur_end:
            # No overlap: flush current interval
            _flush()
            cur_chrom, cur_start, cur_end, cur_strand = (
                chrom,
                start,
                end,
                strand,
            )
            annot_sets = [set() for _ in range(num_annots)]
            if annot and num_annots > 0:
                for j in range(num_annots):
                    if j < len(annot) and annot[j]:
                        annot_sets[j].add(annot[j])
        else:
            # Overlap: extend
            if cur_strand != strand:
                cur_strand = 0
            if end > cur_end:
                cur_end = end
            if annot and num_annots > 0:
                for j in range(num_annots):
                    if j < len(annot) and annot[j]:
                        annot_sets[j].add(annot[j])

    # Flush last interval
    _flush()

    # Build DataFrame
    pd = _pandas
    df = pd.DataFrame(
        {
            "chrom": merged_chroms,
            "start": merged_starts,
            "end": merged_ends,
            "strand": merged_strands,
        }
    )
    if annots_names is not None:
        for j in range(num_annots):
            df[annots_names[j]] = merged_annots[j]

    df["start"] = df["start"].astype(float)
    df["end"] = df["end"].astype(float)
    df["strand"] = df["strand"].astype(float)

    return df


def gintervals_import_genes(
    genes_file: str,
    annots_file: str | None = None,
    annots_names: str | list[str] | None = None,
) -> dict[str, pd.DataFrame | None]:
    """Import gene annotations from a UCSC knownGene-format file.

    Reads gene definitions from ``genes_file`` and produces four sets of
    intervals: TSS, exons, 3'UTR, and 5'UTR.  A ``strand`` column is
    included (``1`` for "+", ``-1`` for "-").

    The UTRs are the parts of the exons outside the coding region
    (``cdsStart`` to ``cdsEnd``), so a UTR that an intron interrupts gives
    one interval per exon: on the "+" strand the part before ``cdsStart`` is
    the 5'UTR and the part after ``cdsEnd`` the 3'UTR, on the "-" strand the
    reverse. A non-coding transcript (``cdsStart`` equal to ``cdsEnd``) has
    no UTR.

    If ``annots_file`` is provided, annotations are attached to the
    intervals. ``annots_names`` must be supplied when ``annots_file`` is
    given.

    Both ``genes_file`` and ``annots_file`` may be local file paths or URLs
    (http, https, ftp). Gzipped files (``.gz``) are handled automatically.

    Overlapping intervals within each set are unified (merged). When two
    overlapping intervals have different strands, the merged strand is set
    to ``0``. Annotations from overlapping intervals are concatenated with
    semicolons; duplicate annotation values are removed.

    Parameters
    ----------
    genes_file : str
        Path or URL to a knownGene-format file (12 tab-separated columns).
    annots_file : str, optional
        Path or URL to an annotation file. The first column is the gene ID
        (matching ``genes_file``), followed by annotation columns.
    annots_names : str or list of str, optional
        Names for the annotation columns. Required when ``annots_file`` is
        given. The length must match the number of columns in the annotation
        file.

    Returns
    -------
    dict
        Dictionary with keys ``"tss"``, ``"exons"``, ``"utr3"``, ``"utr5"``.
        Each value is a :class:`~pandas.DataFrame` with columns ``chrom``,
        ``start``, ``end``, ``strand`` (and any annotation columns), or
        ``None`` if the corresponding set is empty.

    Raises
    ------
    ValueError
        If ``genes_file`` is None, or ``annots_file`` is given without
        ``annots_names``, or file parsing fails.

    See Also
    --------
    gintervals : Create a custom set of 1D intervals.
    gintervals_save : Save intervals to the database.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> result = pm.gintervals_import_genes("genes.txt")  # doctest: +SKIP
    >>> sorted(result.keys())  # doctest: +SKIP
    ['exons', 'tss', 'utr3', 'utr5']
    """
    _checkroot()

    if genes_file is None:
        raise ValueError(
            "Usage: gintervals_import_genes(genes_file, annots_file=None, "
            "annots_names=None)"
        )

    if annots_file is not None and annots_names is None:
        raise ValueError(
            "annots_names argument cannot be None if annots_file is specified"
        )

    if isinstance(annots_names, str):
        annots_names = [annots_names]
    if annots_names is not None and not isinstance(annots_names, (list, tuple)):
        raise ValueError("annots_names argument must be a list of strings")

    # Get known chromosomes from the current database
    all_intervs = gintervals_all()
    known_chroms = set(all_intervs["chrom"].tolist())

    # Parse annotations file if provided
    id2annots: dict[str, list[str]] = {}
    annots_tmpdir = None
    if annots_file is not None:
        assert annots_names is not None
        num_annots = len(annots_names)
        fh, annots_tmpdir = _open_genes_file(annots_file)
        try:
            id2annots = _parse_annots_file(fh, num_annots)
        finally:
            fh.close()
            if annots_tmpdir:
                shutil.rmtree(annots_tmpdir, ignore_errors=True)

    # Parse genes file
    fh, genes_tmpdir = _open_genes_file(genes_file)
    try:
        tss_records, exon_records, utr3_records, utr5_records = (
            _parse_genes_file(fh, id2annots, known_chroms)
        )
    finally:
        fh.close()
        if genes_tmpdir:
            shutil.rmtree(genes_tmpdir, ignore_errors=True)

    # Unify overlapping intervals for each set
    effective_annots = annots_names if annots_names else None
    return {
        "tss": _unify_intervals(tss_records, effective_annots),
        "exons": _unify_intervals(exon_records, effective_annots),
        "utr3": _unify_intervals(utr3_records, effective_annots),
        "utr5": _unify_intervals(utr5_records, effective_annots),
    }
