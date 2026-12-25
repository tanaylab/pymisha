"""Lookup and bin transform functions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import _shared, _vt_edits
from ._shared import (
    CONFIG,
    _check_breaks,
    _check_flag,
    _check_kwargs,
    _check_result_size,
    _checkroot,
    _df2pymisha,
    _no_max_data_size,
    _numpy,
    _preprocess_intervals_iterator,
    _progress_context,
    _pymisha,
    _pymisha2df,
    _remap_interval_ids,
    _track_names_set,
)
from ._types import Iterator
from .expr import _caller_namespace, _find_vtracks_in_expr, _parse_expr_vars
from .extract import (
    _check_empty_scope_iterator,
    _check_scope_arg,
    _is_2d_intervals,
    _Kept2DRows,
    _maybe_load_intervals_set,
    _scan_2d_parts,
    gextract,
)
from .intervals import _whole_genome_2d, gintervals_all


def glookup(
    lookup_table: np.ndarray,
    *args: str | np.ndarray | list[float],
    intervals: pd.DataFrame | str | None = None,
    include_lowest: bool = False,
    force_binning: bool = True,
    iterator: Iterator = None,
    band: tuple[int, int] | None = None,
    device: Any = None,
    **kwargs: Any,
) -> pd.DataFrame | None:
    """
    Look up values in an N-dimensional lookup table indexed by track expressions.

    For each iterator interval, evaluates one or more track expressions and
    uses the resulting values to index into a lookup table. Returns the table
    value for each interval.

    Uses a memory-efficient C++ streaming implementation when expressions
    do not contain virtual tracks. Falls back to Python (memory-resident)
    when virtual tracks, a band filter, or 2D intervals are present.

    Parameters
    ----------
    lookup_table : numpy.ndarray
        N-dimensional lookup table. The shape must match the number of bins
        in each dimension. For 1D lookup, shape is ``(n_bins,)``. For
        multi-dimensional lookup, shape is ``(n_bins_1, n_bins_2, ...)``.
    *args : pairs of (str, array-like)
        Alternating track expressions and break arrays defining bins.
        Same format as ``gdist``.
        Example: ``glookup(table, "track1", breaks1, "track2", breaks2, ...)``.
    intervals : DataFrame or str
        Genomic scope for which the function is applied. Required.
    include_lowest : bool, default False
        If True, the lowest break value is included in the first bin.
        Example: ``breaks=[0, 0.2, 0.5]`` creates ``(0, 0.2], (0.2, 0.5]``.
        With ``include_lowest=True``: ``[0, 0.2], (0.2, 0.5]``.
    force_binning : bool, default True
        If True, clamp out-of-range values to the nearest bin instead of
        NaN. If False, out-of-range values produce NaN.
    iterator : int or str, optional
        Track expression iterator. If None, determined implicitly.
    band : tuple of (int, int), optional
        Diagonal band for 2D tracks. Triggers Python fallback path.
        With 1D intervals it raises ``ValueError``; R misha ignores it.
    device : str or torch.device, optional
        Compute the values and the lookup with torch on this device (``"cuda"``,
        ``"cpu"``), as ``gextract(..., device=)`` does; the result is the same. With
        virtual tracks too, the expressions share one iterator and values equal to a break
        fall in the bin that ends at it, as for expressions without them. ``band`` raises
        ``ValueError``. The expressions cannot use variables of the caller, which the CPU
        path reads (``UnsafeExpressionError``). Default None: the CPU path.

    Returns
    -------
    DataFrame or None
        Intervals with columns: ``chrom``, ``start``, ``end``, ``value``,
        ``intervalID``. Returns None if *intervals* is empty.

    See Also
    --------
    gdist : Compute distribution over binned track expressions.
    gtrack_lookup : Create a track from an N-dimensional lookup table.

    Examples
    --------
    >>> import pymisha as pm
    >>> import numpy as np
    >>> _ = pm.gdb_init_examples()

    One-dimensional lookup:

    >>> breaks = [0.1, 0.12, 0.14, 0.16, 0.18, 0.2]
    >>> result = pm.glookup([10, 20, 30, 40, 50], "dense_track", breaks,
    ...                     intervals=pm.gintervals("1", 0, 500))
    >>> "value" in result.columns
    True
    """
    _vt_edits.refuse_rows(*args)    # a row table is applied by gextract only

    _check_kwargs("glookup", kwargs, ("progress", "progress_desc", "intervals_set_out"))
    intervals = _check_scope_arg(intervals)
    if lookup_table is None:
        raise ValueError("lookup_table cannot be None")

    if intervals is None:
        raise ValueError("intervals cannot be None")

    # Parse arguments: (expr1, breaks1, expr2, breaks2, ...)
    if len(args) < 2:
        raise ValueError("Usage: glookup(lookup_table, [expr, breaks]+, intervals=intervals, ...)")

    if len(args) % 2 != 0:
        raise ValueError("glookup requires pairs of (expression, breaks) arguments")

    _checkroot()
    _check_flag(include_lowest, "include_lowest")
    _check_flag(force_binning, "force_binning")

    if kwargs.get("intervals_set_out") is not None:
        from .expr import _expr_is_2d
        from .extract import _save_intervals_set_out

        set_out = kwargs.pop("intervals_set_out")
        with _no_max_data_size():   # limits each chromosome of the set (_save_intervals_set_out)
            df = glookup(lookup_table, *args, intervals=intervals, include_lowest=include_lowest,
                         force_binning=force_binning, iterator=iterator, band=band, device=device, **kwargs)
        is_2d = _expr_is_2d([str(e) for e in args[::2]], iterator) or _is_2d_intervals(intervals)
        _save_intervals_set_out(df, set_out, ["chrom1", "start1", "end1", "chrom2", "start2", "end2", "value"]
                                if is_2d else ["chrom", "start", "end", "value"])
        return None

    intervals = _maybe_load_intervals_set(intervals)
    if all(isinstance(e, str) for e in args[::2]):
        intervals = _check_empty_scope_iterator(list(args[::2]), intervals, iterator, _caller_namespace(depth=1))
        if isinstance(intervals, pd.DataFrame) and len(intervals) == 0:
            device = None   # nothing to compute: the CPU path's empty result

    _itr_id_map = None
    scope, scope_iterator = intervals, iterator
    if device is not None:
        if band is not None:
            raise ValueError("glookup(device=...) does not support band")
    else:
        # Handle DataFrame-as-iterator
        intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(intervals, iterator)

    lookup_table = _numpy.asarray(lookup_table, dtype=float)
    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "glookup")

    exprs = []
    breaks_list = []

    for i in range(0, len(args), 2):
        expr = args[i]
        breaks = args[i + 1]

        if not isinstance(expr, str):
            raise TypeError(f"Expression at position {i} must be a string")

        breaks = _numpy.asarray(breaks, dtype=float)
        if breaks.ndim != 1:
            raise ValueError(f"Breaks at position {i + 1} must be 1D array")
        _check_breaks(breaks)

        exprs.append(expr)
        breaks_list.append(breaks)

    from .tracks import _check_computed_tracks

    _check_computed_tracks(exprs)

    # Validate lookup_table dimensions match number of expr-breaks pairs
    expected_dims = len(exprs)
    if lookup_table.ndim != expected_dims:
        raise ValueError(
            f"lookup_table has {lookup_table.ndim} dimensions but {expected_dims} expr-breaks pairs were provided"
        )

    # Validate lookup_table shape matches number of bins
    n_bins = [len(b) - 1 for b in breaks_list]
    for i, (n, expected) in enumerate(zip(lookup_table.shape, n_bins, strict=False)):
        if n != expected:
            raise ValueError(f"lookup_table dimension {i} has size {n} but {expected} bins expected")

    # Check if we need the Python path (vtracks, band, or 2D intervals)
    if device is not None:
        from . import _gpu_funcs

        return _gpu_funcs.lookup(lookup_table, exprs, breaks_list, include_lowest, force_binning, intervals,
                                 iterator, device, {})

    has_vtracks = any(_find_vtracks_in_expr(e) for e in exprs)
    use_python = has_vtracks or band is not None or _is_2d_intervals(intervals)

    if not use_python:
        # Use C++ streaming implementation
        # Flatten lookup table in Fortran (column-major) order to match
        # BinsManager::vals2idx flat index convention
        flat_table = _numpy.ascontiguousarray(lookup_table.ravel(order="F"))

        with _progress_context(progress, desc=progress_desc):
            result = _pymisha.pm_lookup(
                exprs,
                [b.tolist() for b in breaks_list],
                flat_table,
                _df2pymisha(intervals),
                iterator,
                include_lowest,
                force_binning,
                CONFIG,
            )

        if result is None:
            return None

        df = _pymisha2df(result)
        return _remap_interval_ids(df, _itr_id_map)

    # Fall back to Python implementation for virtual tracks / band / 2D
    # gextract cuts the scope by an intervals iterator itself
    return _glookup_python(
        lookup_table,
        exprs,
        breaks_list,
        scope,
        include_lowest=include_lowest,
        force_binning=force_binning,
        iterator=scope_iterator,
        band=band,
        progress=progress,
        progress_desc=progress_desc,
    )


def _glookup_python(
    lookup_table: np.ndarray,
    exprs: list[str],
    breaks_list: list[np.ndarray],
    intervals: pd.DataFrame,
    include_lowest: bool = False,
    force_binning: bool = True,
    iterator: Iterator = None,
    band: tuple[int, int] | None = None,
    progress: Any = None,
    progress_desc: str | None = None,
) -> pd.DataFrame | None:
    """Pure-Python fallback for glookup (used when vtracks, band, or 2D).

    As pm_lookup: all the expressions are evaluated over one iterator, each value is
    binned as BinFinder::val2bin bins it, and with *force_binning* a value outside the
    breaks goes to the first bin when it is at or below the lowest break, else to the
    last bin. A NaN value, or an unbinned one without *force_binning*, gives NaN.
    """
    from .summary import _bin_values

    cols = [f"_glookup{i}" for i in range(len(exprs))]

    def looked_up(columns: list[Any], n_values: int) -> np.ndarray:
        valid = _numpy.ones(n_values, dtype=bool)
        bin_indices = []
        for col, breaks in zip(columns, breaks_list, strict=True):
            values = _numpy.asarray(col, dtype=float)
            indices = _bin_values(values, breaks, include_lowest).astype(_numpy.int64)
            if force_binning:
                unbinned = (indices < 0) & ~_numpy.isnan(values)
                indices[unbinned & (values <= breaks[0])] = 0
                indices[unbinned & (values > breaks[0])] = len(breaks) - 2
            valid &= indices >= 0
            bin_indices.append(indices)
        output_values = _numpy.full(n_values, _numpy.nan, dtype=float)
        if valid.any():
            flat = _numpy.ravel_multi_index([idx[valid] for idx in bin_indices], lookup_table.shape)
            output_values[valid] = lookup_table.reshape(-1)[flat]
        return output_values

    # the objects of a 2D track: looked up a part of the scan at a time
    rows = (_scan_2d_parts(exprs, intervals, iterator, cols, band)
            if isinstance(intervals, pd.DataFrame) and _is_2d_intervals(intervals) else None)
    if rows is not None:
        kept = _Kept2DRows()
        for part in rows:
            kept.add(part, value=looked_up([part[col] for col in cols], len(part["_start1"])))
        _check_result_size(kept.rows)    # as R
        return kept.frame(["value"])

    extract_result = gextract(exprs, intervals, iterator=iterator, band=band, colnames=cols,
                              progress=progress, progress_desc=progress_desc)
    if extract_result is None or len(extract_result) == 0:
        return None
    if {"chrom", "start", "end", "intervalID"}.issubset(extract_result.columns):
        coord_cols = ["chrom", "start", "end"]
    elif {"chrom1", "start1", "end1", "chrom2", "start2", "end2", "intervalID"}.issubset(extract_result.columns):
        coord_cols = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
    else:
        raise ValueError("Unsupported extract result schema returned by gextract")

    n_values = len(extract_result)
    output_values = looked_up([extract_result[col].to_numpy(dtype=float) for col in cols], n_values)

    _check_result_size(n_values)    # as R; the internal gextract above is not limited
    # as R: the coordinates, the value, then intervalID
    result = extract_result[coord_cols].copy()
    result["value"] = output_values
    result["intervalID"] = extract_result["intervalID"].to_numpy()
    return result


class _NotBins(Exception):
    """The scan of _track_lookup_scanned is not one of bins of the size expected."""


def _lookup_created_by(track: str, exprs: list[str], breaks_list: list[np.ndarray], iterator: Any) -> str:
    """The created.by attribute of a track of gtrack_lookup, as R words it."""
    exprs_str = ", ".join(
        f'"{e}", c({", ".join(str(v) for v in b)})' for e, b in zip(exprs, breaks_list, strict=False)
    )
    return f'gtrack.lookup("{track}", description, lookup_table, {exprs_str}, iterator={iterator!r})'


def _track_lookup_scanned(track: str, description: str, lookup_table: np.ndarray, exprs: list[str],
                          breaks_list: list[np.ndarray], args: tuple[Any, ...], scope: pd.DataFrame, iterator: Any,
                          include_lowest: bool, force_binning: bool) -> bool:
    """gtrack_lookup's Dense track over a 1D genome, written by the C++ scan that computes its
    values (as gtrack_create writes a track), when glookup would compute them in C++: the track
    that gtrack_create_dense makes of glookup's table over the genome, without the table. False,
    with nothing done, when it does not apply. The checks are glookup's, in its order."""
    from . import tracks as _tracks

    binsize = _lookup_binsize(exprs, iterator)
    if binsize <= 0:
        return False
    _vt_edits.refuse_rows(*args)
    scope = _check_empty_scope_iterator(exprs, scope, iterator, None)
    scope, cpp_iterator, _ = _preprocess_intervals_iterator(scope, iterator)
    _tracks._check_computed_tracks(exprs)
    if lookup_table.ndim != len(exprs) or any(_find_vtracks_in_expr(e) for e in exprs) or _is_2d_intervals(scope):
        return False

    try:
        with _tracks._removed_if_fails(track):
            with _tracks._atomic_track_create(track):
                written = _pymisha.pm_track_lookup(
                    track, exprs, [b.tolist() for b in breaks_list],
                    _numpy.ascontiguousarray(lookup_table.ravel(order="F")), _df2pymisha(scope), cpp_iterator,
                    include_lowest, force_binning, CONFIG, binsize,
                )
                if not written:     # not a scan of bins of that size: nothing was written
                    raise _NotBins
            _tracks._gtrack_create_finish(track, description, _lookup_created_by(track, exprs, breaks_list, iterator),
                                          binsize)
    except _NotBins:
        return False
    return True


def _resolve_lookup_dimensions(exprs: list[str], iterator: Iterator | str) -> set[int]:
    """Infer whether lookup output should be 1D or 2D from used physical tracks."""
    track_names = _track_names_set()
    if not track_names:
        return set()

    used_tracks = set()
    vtrack_names = set(_shared._VTRACKS)

    for expr in exprs:
        _, parsed_tracks, _, _ = _parse_expr_vars(expr, track_names, vtrack_names)
        used_tracks.update(parsed_tracks)

    if isinstance(iterator, str) and iterator in track_names:
        used_tracks.add(iterator)

    if not used_tracks:
        return set()

    from .tracks import _track_core_info

    dims = set()
    for track in used_tracks:
        dims.add(int(_track_core_info(track, brief=True).get("dimensions", 1)))
    return dims


def _lookup_binsize(exprs: list[str], iterator: Any) -> int:
    """The bin size of the 1D iterator of gtrack_lookup, 0 when it does not iterate bins."""
    if iterator is None:
        from .gsynth import _implicit_binsize

        return _implicit_binsize(exprs) or 0
    if isinstance(iterator, (int, float, _numpy.integer, _numpy.floating)):
        return int(iterator)
    if isinstance(iterator, str) and iterator in _track_names_set():
        from .tracks import _track_core_info

        info = _track_core_info(iterator, brief=True)
        if info.get("type") == "dense":
            return int(info["bin_size"])
    return 0


def gtrack_lookup(
    track: str,
    description: str,
    lookup_table: np.ndarray,
    *args: str | np.ndarray | list[float],
    iterator: Iterator | str = None,
    include_lowest: bool = False,
    force_binning: bool = True,
    band: tuple[int, int] | None = None,
) -> None:
    """
    Create a track from an N-dimensional lookup table.

    Evaluates track expressions genome-wide, looks up values in the table,
    and creates a new track from the results. The type of the new track
    (Dense, Sparse or Rectangles) follows from the iterator, as in
    :func:`gtrack_create`.

    This is the track-creation counterpart of :func:`glookup`, which returns
    values in-memory without creating a track.

    Parameters
    ----------
    track : str
        Name for the new track.
    description : str
        Track description.
    lookup_table : numpy.ndarray
        N-dimensional lookup table. Shape must match the number of bins
        defined by each ``(expr, breaks)`` pair. For 1D: ``(n_bins,)``.
        For multi-dimensional: ``(n_bins_1, n_bins_2, ...)``.
    *args : pairs of (str, array-like)
        Alternating track expressions and break arrays defining bins.
    iterator : int or str, optional
        Track expression iterator. A bin size, or the name of a Dense track,
        creates a Dense track with that bin size, and so does None when the
        expressions' tracks are Dense. Iterators of intervals (a Sparse
        track, a DataFrame, an intervals set) create a Sparse track.
    include_lowest : bool, default False
        If True, the lowest break value is included in the first bin.
    force_binning : bool, default True
        If True, clamp out-of-range values to the nearest bin. If False,
        out-of-range values produce NaN in the track.
    band : tuple of (int, int), optional
        Diagonal band for 2D tracks. Passed through to :func:`glookup`.

    Returns
    -------
    None

    See Also
    --------
    glookup : Look up values without creating a track.
    gtrack_create : Create a track from an expression.
    gdist : Compute distribution over binned track expressions.

    Examples
    --------
    >>> import pymisha as pm
    >>> import numpy as np
    >>> _ = pm.gdb_init_examples()

    Create a dense track from 1D lookup:

    >>> pm.gtrack_lookup("my_track", "lookup track",  # doctest: +SKIP
    ...     np.array([10.0, 20.0, 30.0, 40.0]),
    ...     "dense_track", [0, 0.05, 0.1, 0.15, 0.2],
    ...     iterator=100)
    """
    _vt_edits.refuse_rows(*args)    # a row table is applied by gextract only

    if lookup_table is None:
        raise ValueError("lookup_table cannot be None")

    # Parse arguments: (expr1, breaks1, expr2, breaks2, ...)
    if len(args) < 2:
        raise ValueError("Usage: gtrack_lookup(track, description, lookup_table, [expr, breaks]+, iterator=..., ...)")

    if len(args) % 2 != 0:
        raise ValueError("gtrack_lookup requires pairs of (expression, breaks) arguments")

    _checkroot()
    _check_flag(include_lowest, "include_lowest")
    _check_flag(force_binning, "force_binning")

    lookup_table = _numpy.asarray(lookup_table, dtype=float)

    exprs = []
    breaks_list = []

    for i in range(0, len(args), 2):
        expr = args[i]
        breaks = args[i + 1]

        if not isinstance(expr, str):
            raise TypeError(f"Expression at position {i} must be a string")

        breaks = _numpy.asarray(breaks, dtype=float)
        if breaks.ndim != 1:
            raise ValueError(f"Breaks at position {i + 1} must be 1D array")
        _check_breaks(breaks)

        exprs.append(expr)
        breaks_list.append(breaks)

    # Validate lookup_table dimensions
    expected_dims = len(exprs)
    if lookup_table.ndim != expected_dims and not (lookup_table.ndim == 1 and expected_dims == 1):
        raise ValueError(
            f"lookup_table has {lookup_table.ndim} dimensions but {expected_dims} expr-breaks pairs were provided"
        )

    n_bins = [len(b) - 1 for b in breaks_list]
    for i, (n, expected) in enumerate(zip(lookup_table.shape, n_bins, strict=False)):
        if n != expected:
            raise ValueError(f"lookup_table dimension {i} has size {n} but {expected} bins expected")

    # Lazy imports to avoid circular dependency

    from .tracks import (
        _ensure_track_absent,
        _removed_if_fails,
        _validate_track_name,
        gtrack_create_dense,
        gtrack_create_sparse,
    )

    _validate_track_name(track)
    _ensure_track_absent(track)
    _shared._check_bin_size(iterator)

    dims = _resolve_lookup_dimensions(exprs, iterator)
    if 1 in dims and 2 in dims:
        raise ValueError("Cannot mix 1D and 2D tracks in gtrack_lookup expressions/iterator")

    use_2d_scope = (band is not None) or (2 in dims)
    # R parity: gtrack.lookup evaluates the 2D scope over all chrompairs
    # (gtrack_bintransform in R C++ uses mode="full"); the default diagonal
    # mode would omit off-diagonal cells entirely and return None for an
    # off-diagonal query.
    scope_intervals = (
        _whole_genome_2d() if use_2d_scope else gintervals_all()
    )

    # A dense track whose values glookup computes in C++ is written as the genome is scanned,
    # without the table of all its bins
    if not use_2d_scope and _track_lookup_scanned(track, description, lookup_table, exprs, breaks_list, args,
                                                   scope_intervals, iterator, include_lowest, force_binning):
        return

    # Compute lookup values using glookup over the whole genome
    # iterator may be a str (track expression) which glookup handles via gextract
    result = glookup(
        lookup_table,
        *args,
        intervals=scope_intervals,
        include_lowest=include_lowest,
        force_binning=force_binning,
        iterator=iterator,  # type: ignore[arg-type]
        band=band,
    )

    if result is None or len(result) == 0:
        # as R: a 2D iterator with no rectangle creates no track, a 1D one an empty sparse track
        if use_2d_scope:
            raise ValueError(f"Track {track} was not created: the iterator gave no rectangles")
        result = pd.DataFrame({"chrom": [], "start": [], "end": [], "value": []})

    is_2d_result = {"chrom1", "start1", "end1", "chrom2", "start2", "end2"}.issubset(result.columns)
    if is_2d_result:
        intervals_df = result[["chrom1", "start1", "end1", "chrom2", "start2", "end2"]].copy()
    else:
        intervals_df = result[["chrom", "start", "end"]].copy()
    values = result["value"].to_numpy(dtype=float)

    # As R: a Dense track for an iterator of bins (a bin size, a Dense track, or the bins of the
    # expressions' Dense tracks with no iterator), a Sparse one for any other 1D iterator
    binsize = 0 if is_2d_result else _lookup_binsize(exprs, iterator)

    with _removed_if_fails(track):
        if is_2d_result:
            from .tracks import gtrack_2d_create

            gtrack_2d_create(track, description, intervals_df, values)
        elif binsize > 0:
            gtrack_create_dense(track, description, intervals_df, values, binsize, defval=_numpy.nan)
        else:
            gtrack_create_sparse(track, description, intervals_df, values)

        created_by = _lookup_created_by(track, exprs, breaks_list, iterator)
        # Bypass readonly check for internal track creation
        from .tracks import _changed_track_attributes

        with _changed_track_attributes(track) as attrs:
            attrs["created.by"] = created_by
