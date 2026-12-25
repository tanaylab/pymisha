"""Summary, quantile, and distribution APIs."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from collections.abc import Set as AbstractSet
from typing import Any

import numpy as np
import pandas as pd

from . import _model_vt, _shared, _vt_edits
from ._log import get_logger
from ._safe_eval import UnsafeExpressionError, _eval_values, compile_safe_expression
from ._shared import (
    CONFIG,
    _canonic_scope,
    _check_breaks,
    _check_breaks_na,
    _check_flag,
    _check_kwargs,
    _check_result_size,
    _checkroot,
    _config_limit,
    _df2pymisha,
    _memory_rows,
    _no_max_data_size,
    _numpy,
    _pandas,
    _preprocess_intervals_iterator,
    _progress_context,
    _pymisha,
    _pymisha2df,
    _quantile_interpolate,
    _refuse_unsupported_2d_iterator,
    _track_names_set,
)
from ._types import Iterator
from .expr import _caller_namespace, _expr_safe_name, _find_vtracks_in_expr, _parse_expr_vars, _resolve_user_vars
from .extract import (
    _check_empty_scope_iterator,
    _check_scope_arg,
    _is_2d_intervals,
    _Kept2DRows,
    _maybe_load_2d_intervals_set,
    _maybe_load_intervals_set,
    _scan_2d_parts,
    _scan_order,
    gextract,
)
from .intervals import gintervals_all
from .vtracks import _compute_vtrack_values

_logger = get_logger(__name__)


def _cpp_vtracks(exprs: list[str], user_vars: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    """The virtual tracks of exprs as the C++ scanner takes them ({} if there are none), or None
    if the expressions need the Python path: user variables, or a virtual track the scanner does
    not evaluate (one with a filter, ...)."""
    if user_vars:
        return None
    used = {vt for e in exprs for vt in _find_vtracks_in_expr(e)}
    if not used:
        return {}
    from .extract import _build_vtracks_dict, _can_vtracks_use_cpp

    if not _can_vtracks_use_cpp(used):
        return None
    return _build_vtracks_dict(used)


def _log_python_path(func: str, exprs: list[str], user_vars: dict[str, Any]) -> None:
    """Records that func evaluates exprs in Python, in one process (where _cpp_vtracks is None)."""
    from .extract import _python_path_reason

    vtracks = {vt for e in exprs for vt in _find_vtracks_in_expr(e)}
    _shared._log_one_process(func, _python_path_reason(vtracks, user_vars))


def _vtrack_scope(exprs: list[str], intervals: Any, iterator: Any, vtracks: dict[str, Any]) -> tuple[Any, Any]:
    """The scope and iterator of exprs, which use vtracks, as the Python path chooses them: an
    implicit iterator comes from the physical tracks if there are any, else from the sources of
    the vtracks (_default_vtrack_iterator)."""
    if iterator is None and vtracks:
        from .extract import _check_dense_bin_sizes, _check_df_vtrack_iterator, _default_vtrack_iterator

        track_names = _track_names_set()
        vtrack_names = set(_shared._VTRACKS)
        if any(_parse_expr_vars(e, track_names, vtrack_names)[1] for e in exprs):
            _check_dense_bin_sizes(exprs, list(vtracks))
        else:
            intervals, iterator = _default_vtrack_iterator(intervals, iterator, exprs, list(vtracks),
                                                           canonic_scope=True)
            if iterator is None:
                _check_df_vtrack_iterator(exprs, list(vtracks))
    return intervals, iterator


def _device_vars(device: Any, vars: dict[str, Any] | None, band: Any, func: str) -> dict[str, Any] | None:
    """With device=, the variables an expression may use (only *vars*: the caller's namespace
    is not read); None without device. band is refused with device=."""
    if device is None:
        return None
    if band is not None:
        raise ValueError(f"{func}(device=...) does not support band")
    return dict(vars or {})


def _positive_zero(q: Any) -> np.ndarray:
    """Quantiles with 0.0 for a zero of either sign, as R misha gives them: which zero a rank
    holds is arbitrary when the values hold both -0 and 0, and differs between paths."""
    q = _numpy.asarray(q, dtype=float)
    return _numpy.where(q == 0, 0.0, q)


def _interval_coord_cols(intervals: pd.DataFrame) -> list[str]:
    """Return the coordinate column names for 1D or 2D intervals."""
    if _is_2d_intervals(intervals):
        return ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
    return ["chrom", "start", "end"]


def _validate_expr_security(
    expr: str,
    track_names: AbstractSet[str] | None = None,
    vtrack_names: AbstractSet[str] | None = None,
    user_vars: dict[str, Any] | None = None,
) -> None:
    if track_names is None:
        track_names = _track_names_set()
    if vtrack_names is None:
        vtrack_names = set(_shared._VTRACKS.keys())

    expr_eval, expr_tracks, expr_vtracks, _ = _parse_expr_vars(expr, track_names, vtrack_names)
    allowed_names = {
        "np",
        "numpy",
        "CHROM",
        "START",
        "END",
        *(_expr_safe_name(t) for t in expr_tracks),
        *(_expr_safe_name(vt) for vt in expr_vtracks),
    }
    if user_vars:
        allowed_names |= set(user_vars.keys())
    compile_safe_expression(expr_eval, allowed_names)


def gdist(
    *args: str | np.ndarray | list[float],
    intervals: pd.DataFrame | str | None = None,
    include_lowest: bool = False,
    iterator: Iterator | str = None,
    band: tuple[int, int] | None = None,
    dataframe: bool = False,
    names: str | list[str] | None = None,
    vars: dict[str, Any] | None = None,
    device: Any = None,
    **kwargs: Any,
) -> np.ndarray | pd.DataFrame:
    """
    Calculate distribution of track expressions over bins.

    This function calculates the distribution of values of numeric track
    expressions over the given set of bins using a memory-efficient C++
    streaming implementation.

    Parameters
    ----------
    *args : pairs of (expr, breaks)
        Alternating track expressions and their bin breaks.
        Example: gdist("track1", [0, 0.5, 1], "track2", [0, 1, 2])
    intervals : DataFrame, optional
        Genomic scope for which the function is applied.
        If None, uses all genomic intervals.
    include_lowest : bool, default False
        If True, the lowest value will be included in the first bin.
        Example: breaks=[0, 0.2, 0.5] creates (0, 0.2], (0.2, 0.5].
        With include_lowest=True: [0, 0.2], (0.2, 0.5].
    iterator : int or str, optional
        Track expression iterator. If None, determined implicitly.
    band : tuple of (int, int), optional
        Diagonal band ``(d1, d2)`` for a 2D scope, as in :func:`gextract`.
        With 1D intervals it raises ``ValueError``; R misha ignores it.
    dataframe : bool, default False
        If True, return a DataFrame instead of an N-dimensional array.
    names : str or list of str, optional
        Column names for the expressions in the returned DataFrame
        (only relevant when dataframe=True).
    vars : dict, optional
        Explicit variable bindings for the expression.
    device : str or torch.device, optional
        Compute the values and the counts with torch on this device (``"cuda"``,
        ``"cpu"``), as ``gextract(..., device=)`` does; the result is the same. ``band``
        raises ``ValueError``; ``vars`` may hold only numbers, and variables of the caller
        are not read. Default None: the CPU path.

    Returns
    -------
    ndarray or DataFrame
        If dataframe=False: N-dimensional array where N is the number of
        expr-breaks pairs. The shape is (n_bins_1, n_bins_2, ..., n_bins_N).
        If dataframe=True: DataFrame with columns for each track expression
        (bin labels such as ``(0.0, 0.2]``) and an 'n' column with counts, one
        row per cell, empty cells included. The last expression varies fastest,
        the order of ``array.ravel()``; in R misha the first one does, and the
        labels are written ``(0,0.2]``.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    Calculate distribution of dense_track for bins (0, 0.2], (0.2, 0.5], (0.5, 1]:

    >>> pm.gdist("dense_track", [0, 0.2, 0.5, 1])  # doctest: +SKIP

    Calculate 2D distribution - dense_track vs sparse_track:

    >>> pm.gdist("dense_track", [0, 0.5, 1], "sparse_track", [0, 1, 2],
    ...          iterator=100)  # doctest: +SKIP

    Get result as DataFrame:

    >>> pm.gdist("dense_track", [0, 0.2, 0.5, 1], dataframe=True)  # doctest: +SKIP

    See Also
    --------
    gsummary, gquantiles, gpartition
    """
    _vt_edits.refuse_rows(*args)    # a row table is applied by gextract only

    _check_kwargs("gdist", kwargs, ("progress", "progress_desc"))
    intervals = _check_scope_arg(intervals)
    # Parse arguments: (expr1, breaks1, expr2, breaks2, ...)
    if len(args) < 2:
        raise ValueError("Usage: gdist([expr, breaks]+, intervals=None, include_lowest=False, iterator=None)")

    if len(args) % 2 != 0:
        raise ValueError("gdist requires pairs of (expression, breaks) arguments")

    _checkroot()
    _check_flag(include_lowest, "include_lowest")
    if isinstance(names, str):
        names = [names]

    # Capture caller namespace for user variable resolution; with device=, only vars
    caller_ns = _device_vars(device, vars, band, "gdist")
    if caller_ns is None:
        caller_ns = dict(vars) if vars is not None else _caller_namespace(depth=1)
    _str_args = [a for a in args[::2] if isinstance(a, str)]
    if device is None and _model_vt.needs_prepare(_str_args):
        parts = None if band is not None else _model_vt.scope_pieces(_str_args, intervals, iterator,
                                                                      canonic_scope=True)
        if parts is not None:
            # the counts of the pieces added
            result: Any = 0
            with _model_vt.run_pieces(_str_args, *parts, canonic_scope=True, progress=kwargs.get("progress"),
                                      progress_desc=kwargs.get("progress_desc", "gdist")) as each:
                for piece, it in each:
                    result = result + gdist(*args, intervals=piece, include_lowest=include_lowest, iterator=it,
                                            band=band, vars=caller_ns, progress=False)
            if dataframe:
                return _array_to_dataframe(result, [_numpy.asarray(b, dtype=float).tolist() for b in args[1::2]],
                                           [str(e) for e in args[::2]], names, include_lowest)
            return result
        with _model_vt.prepared(_str_args, intervals, iterator, canonic_scope=True) as it:
            return gdist(*args, intervals=intervals, include_lowest=include_lowest, iterator=it, band=band,
                         dataframe=dataframe, names=names, vars=caller_ns, **kwargs)

    if intervals is None and device is None:
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d
        _str_exprs = [a for a in args if isinstance(a, str)]
        intervals = _whole_genome_2d() if _expr_is_2d(_str_exprs, iterator) else gintervals_all()

    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "gdist")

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
        breaks_list.append(breaks.tolist())

    from .tracks import _check_computed_tracks

    _check_computed_tracks(exprs)
    intervals = _check_empty_scope_iterator(exprs, intervals, iterator, caller_ns)
    if isinstance(intervals, _pandas.DataFrame) and len(intervals) == 0:
        device = None   # nothing to compute: the CPU path's empty result

    if device is not None:
        from . import _gpu_funcs

        result = _gpu_funcs.dist(exprs, [_numpy.asarray(b, dtype=float) for b in breaks_list], include_lowest,
                                 intervals, iterator, device, _gpu_funcs.user_vars(exprs, caller_ns))
        if dataframe:
            return _array_to_dataframe(result, breaks_list, exprs, names, include_lowest)
        return result

    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())

    # Resolve user variables across all expressions
    all_user_vars = {}
    for expr in exprs:
        expr_eval, _, _, _ = _parse_expr_vars(expr, track_names, vtrack_names)
        uv = _resolve_user_vars(expr_eval, caller_ns)
        all_user_vars.update(uv)

    for expr in exprs:
        try:
            _validate_expr_security(expr, track_names=track_names, vtrack_names=vtrack_names, user_vars=all_user_vars)
        except UnsafeExpressionError as exc:
            raise _shared._unsafe_expression_error(expr, exc) from exc

    # Calculate number of bins for each dimension
    n_bins = [len(b) - 1 for b in breaks_list]

    intervals = _maybe_load_intervals_set(intervals)
    intervals = _maybe_load_2d_intervals_set(intervals, exprs, iterator, band)

    # Handle DataFrame-as-iterator
    intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)

    # Band or 2D intervals require extract-then-bin path
    if band is not None or _is_2d_intervals(intervals):
        result = _gdist_band_path(
            exprs,
            breaks_list,
            n_bins,
            intervals,
            include_lowest,
            band,
            iterator=iterator if _is_2d_intervals(intervals) else None,
            progress=progress,
            progress_desc=progress_desc,
            vars=caller_ns,
        )
        if dataframe:
            return _array_to_dataframe(result, breaks_list, exprs, names, include_lowest)
        return result

    # The C++ scanner, unless an expression needs the Python path (_cpp_vtracks)
    vtracks_dict = _cpp_vtracks(exprs, all_user_vars)
    if vtracks_dict is not None:
        intervals, iterator = _vtrack_scope(exprs, intervals, iterator, vtracks_dict)
        with _progress_context(progress, desc=progress_desc):
            result = _pymisha.pm_dist(exprs, breaks_list, _df2pymisha(intervals), iterator, include_lowest, CONFIG,
                                      vtracks_dict or None)

        if dataframe:
            return _array_to_dataframe(result, breaks_list, exprs, names, include_lowest)

        return result

    # Streaming vtrack path: extract and bin values in chunks to keep memory bounded.
    _log_python_path("gdist", exprs, all_user_vars)
    _check_result_size(int(_numpy.prod(n_bins)), "Distribution result", reached=False)
    if iterator != -1 and len(intervals) > 1:
        intervals = _canonic_scope(intervals)  # as the C++ scan merges the scope
    result = _gdist_vtrack_streaming(
        exprs,
        breaks_list,
        n_bins,
        intervals,
        include_lowest,
        iterator=iterator,
        progress=progress,
        progress_desc=progress_desc,
        user_vars=all_user_vars,
    )

    if dataframe:
        return _array_to_dataframe(result, breaks_list, exprs, names, include_lowest)

    return result


_INTERVAL_META_COLS = {"chrom", "start", "end", "chrom1", "start1", "end1", "chrom2", "start2", "end2", "intervalID"}


def _gdist_band_path(
    exprs: list[str],
    breaks_list: list[list[float]],
    n_bins: list[int],
    intervals: pd.DataFrame,
    include_lowest: bool,
    band: tuple[int, int] | None,
    *,
    iterator: Iterator | str = None,
    progress: Any = None,
    progress_desc: str | None = None,
    vars: dict[str, Any] | None = None,
) -> np.ndarray:
    """Compute distribution from 2D extraction with band filter; vars: the variables of the
    expressions."""
    counts = _numpy.zeros(n_bins, dtype=_numpy.float64)

    # All the expressions are extracted together, so each iterator interval
    # gives one value per expression.
    value_cols = [f"v{i}" for i in range(len(exprs))]

    def count(columns: list[Any]) -> None:
        bin_idx = [
            _bin_values(_numpy.asarray(col, dtype=float), _numpy.asarray(breaks, dtype=float), include_lowest)
            for col, breaks in zip(columns, breaks_list, strict=True)
        ]
        valid = _numpy.logical_and.reduce([idx >= 0 for idx in bin_idx])
        if valid.any():
            flat = _numpy.ravel_multi_index(tuple(idx[valid] for idx in bin_idx), counts.shape)
            counts[...] += _numpy.bincount(flat, minlength=counts.size).reshape(counts.shape)

    # the objects of a 2D track: counted a part of the scan at a time
    rows = (_scan_2d_parts(list(exprs), intervals, iterator, value_cols, band)
            if isinstance(intervals, _pandas.DataFrame) and _is_2d_intervals(intervals) else None)
    if rows is not None:
        for part in rows:
            count([part[col] for col in value_cols])
        return counts

    result = gextract(list(exprs), intervals, iterator=iterator, band=band, colnames=value_cols,
                      progress=progress, progress_desc=progress_desc, vars=vars)
    if result is None or len(result) == 0:
        return counts
    count([result[col].to_numpy(dtype=float, copy=False) for col in value_cols])
    return counts


def _inv_binsize(breaks: np.ndarray) -> float:
    """As BinFinder: ``(value - breaks[0]) * _inv_binsize(breaks)`` is the position of a value
    among the breaks, and that of break i is within 1/4 of i, so that the rounded position of
    a value is one of the two breaks around it. 0 if the breaks are not evenly spaced."""
    with _numpy.errstate(all="ignore"):
        inv = (len(breaks) - 1) / (breaks[-1] - breaks[0])
        off = _numpy.abs((breaks - breaks[0]) * inv - _numpy.arange(len(breaks)))
    return float(inv) if (off <= 0.25).all() else 0.0     # False for NaN: infinite breaks


def _bin_values(values: np.ndarray, breaks: np.ndarray, include_lowest: bool) -> np.ndarray:
    """Assign values to bin indices as the C++ BinFinder::val2bin does.

    Bins are ``(breaks[i], breaks[i+1]]``, open on the left and closed on the right: a
    value equal to a break belongs to the bin that ends at it. With *include_lowest*, the
    first bin becomes ``[breaks[0], breaks[1]]``.

    Returns an int32 array of bin indices (0-based). Out-of-range or NaN values
    receive -1.
    """
    breaks = _numpy.asarray(breaks, dtype=float)
    values = _numpy.asarray(values, dtype=float)

    out = _numpy.full(values.shape, -1, dtype=_numpy.int32)
    in_range = (values > breaks[0]) & (values <= breaks[-1])  # False for NaN
    v = values[in_range]
    inv = _inv_binsize(breaks)
    if inv:
        # faster than a search; the comparison with the nearest break decides
        pos = v - breaks[0]
        pos *= inv
        pos += 0.5
        nearest = pos.astype(_numpy.int64)
        nearest -= v <= breaks.take(nearest)
        out[in_range] = nearest
    else:
        out[in_range] = _numpy.searchsorted(breaks, v, side="left") - 1
    if include_lowest:
        out[values == breaks[0]] = 0
    return out


# Iterator intervals the Python path reads from the tracks at a time; it evaluates them a chunk of
# CONFIG['eval_buf_size'] at a time
_PIECE_ROWS = 1 << 18


def _scope_pieces(scope: pd.DataFrame, binsize: int | None, max_rows: int = _PIECE_ROWS):
    """The scope (sorted and merged, as the scan takes it) in consecutive pieces on one chromosome
    each, whose iterator intervals, in turn, are those of the whole scope: with a bin size, of
    about *max_rows* bins at most (a scope interval cut on the bin grid), else of *max_rows* scope
    intervals at most. A scope with an invalid interval is one piece, so that the error is the
    same."""
    n = len(scope)
    if n == 0:
        return
    chroms = scope["chrom"].to_numpy()
    s = scope["start"].to_numpy()
    e = scope["end"].to_numpy()
    try:
        sizes = gintervals_all().set_index("chrom")["end"]
        names = _numpy.asarray(_pymisha.pm_normalize_chroms([str(c) for c in _pandas.unique(chroms)]))
        size_of = dict(zip(_pandas.unique(chroms), sizes.reindex(names).to_numpy(), strict=True))
        csize = _numpy.array([size_of[c] for c in chroms], dtype=float)
        valid = bool(((s >= 0) & (s < e) & (e <= csize)).all())
    except (_pymisha.error, ValueError, KeyError):
        valid = False
    if not valid:
        yield scope
        return
    s = s.astype(_numpy.int64)
    e = e.astype(_numpy.int64)
    if binsize:
        span = max_rows * binsize
        n_piece = _numpy.maximum(1, -(-(e - s // span * span) // span))
        row = _numpy.repeat(_numpy.arange(n), n_piece)
        j = _numpy.arange(len(row)) - _numpy.repeat(_numpy.cumsum(n_piece) - n_piece, n_piece)
        ps = _numpy.where(j == 0, s[row], (s[row] // span + j) * span)
        pe = _numpy.minimum((s[row] // span + j + 1) * span, e[row])
        weight = -(-pe // binsize) - ps // binsize
    else:
        row, ps, pe = _numpy.arange(n), s, e
        weight = _numpy.ones(n, dtype=_numpy.int64)
    group = _numpy.cumsum(weight) // max_rows
    c = chroms[row]
    cut = _numpy.flatnonzero(_numpy.r_[True, (c[1:] != c[:-1]) | (group[1:] != group[:-1])])
    for a, z in zip(cut, _numpy.r_[cut[1:], len(row)], strict=True):
        yield _pandas.DataFrame({"chrom": c[a:z], "start": ps[a:z], "end": pe[a:z]})


def _python_path_chunks(exprs: list[str], intervals: pd.DataFrame, iterator: Any, user_vars: dict[str, Any],
                        progress: Any = None, progress_desc: str | None = None, logical: bool = False):
    """The values of exprs over the iterator intervals of the scope *intervals* (as the C++ scan
    takes it: sorted and merged), evaluated in Python: yields (chrom, start, end, [values of each
    expression]) a chunk of CONFIG['eval_buf_size'] iterator intervals at a time, in the order of
    the scan. The tracks are read a piece of the scope at a time (_scope_pieces), so that memory
    does not grow with the scope. logical: see compile_safe_expression."""
    from ._shared import _check_intervals_strand, _iterated_intervals
    from .extract import _check_dense_bin_sizes, _check_df_vtrack_iterator, _default_vtrack_iterator

    _check_intervals_strand(intervals)     # as R reads every scope (a merged scope has none)
    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())
    used_tracks: set[str] = set()
    used_vtracks: set[str] = set()
    compiled = []
    for e in exprs:
        expr_eval, expr_tracks, expr_vtracks, _ = _parse_expr_vars(e, track_names, vtrack_names)
        used_tracks.update(expr_tracks)
        used_vtracks.update(expr_vtracks)
        allowed_names = {"np", "numpy", "CHROM", "START", "END", *(_expr_safe_name(t) for t in expr_tracks),
                         *(_expr_safe_name(vt) for vt in expr_vtracks), *user_vars}
        try:
            compiled.append(compile_safe_expression(expr_eval, allowed_names, logical=logical))
        except UnsafeExpressionError as exc:
            raise _shared._unsafe_expression_error(e, exc) from exc

    track_exprs = list(used_tracks)
    if track_exprs:
        # the physical tracks give the iterator
        if iterator is None and used_vtracks:
            _check_dense_bin_sizes(exprs, used_vtracks)
        it = iterator
        if it is None and len(intervals):
            it = _pymisha.pm_implicit_iterator(track_exprs)
        def read(piece):
            # the values are reduced in chunks, so the result is small; progress is reported here
            with _no_max_data_size(), _shared._thread_progress(None):
                df = _pymisha2df(_pymisha.pm_extract(track_exprs, _df2pymisha(piece), iterator, CONFIG))
            if df is None or len(df) == 0:
                return None
            return df, {t: df[t].to_numpy(dtype=float, copy=False) for t in track_exprs}
    else:
        intervals, iterator = _default_vtrack_iterator(intervals, iterator, exprs, used_vtracks, canonic_scope=True)
        if iterator is None:
            _check_df_vtrack_iterator(exprs, used_vtracks)
        it = iterator

        def read(piece):
            df = _iterated_intervals(piece, iterator, unlimited=True)
            if df is None or len(df) == 0:
                return None
            return df, {}

    binsize = None
    if isinstance(it, (int, float, _numpy.integer, _numpy.floating)) and not isinstance(it, bool) and it >= 1:
        binsize = int(it)
    if (iterator is not None and binsize is None) or intervals is None:
        pieces = [intervals]    # an intervals iterator (_SCOPE_ITERATOR) keeps the scope as it is
    else:
        pieces = list(_scope_pieces(intervals, binsize))

    chunk_size = _shared._config_count("eval_buf_size")
    if chunk_size <= 0:
        chunk_size = 1 << 62

    def evaluate(cols):
        chrom, start, end, arrays = cols
        n = len(chrom)
        local_ns = {"np": _numpy, "numpy": _numpy, "CHROM": chrom, "START": start, "END": end}
        for tname, arr in arrays.items():
            local_ns[_expr_safe_name(tname)] = arr
        if used_vtracks:
            chunk_intervals = _pandas.DataFrame({"chrom": chrom, "start": start, "end": end})
            for vt in used_vtracks:
                local_ns[_expr_safe_name(vt)] = _compute_vtrack_values(vt, chunk_intervals)
        local_ns.update(user_vars)
        out = [_eval_values(code_obj, local_ns, e, n) for e, code_obj in zip(exprs, compiled, strict=True)]
        return chrom, start, end, out

    def cut(cols, a, z):
        chrom, start, end, arrays = cols
        return chrom[a:z], start[a:z], end[a:z], {k: v[a:z] for k, v in arrays.items()}

    def join(x, y):
        if x is None:
            return y
        return (_numpy.concatenate([x[0], y[0]]), _numpy.concatenate([x[1], y[1]]),
                _numpy.concatenate([x[2], y[2]]), {k: _numpy.concatenate([x[3][k], y[3][k]]) for k in x[3]})

    buf = None
    with _progress_context(progress, total=len(pieces), desc=progress_desc) as progress_cb:
        for i, piece in enumerate(pieces):
            got = read(piece)
            if got is not None:
                df, arrays = got
                buf = join(buf, (df["chrom"].to_numpy(), df["start"].to_numpy(dtype=int, copy=False),
                                 df["end"].to_numpy(dtype=int, copy=False), arrays))
                del df, got
                n = len(buf[0])
                full = n - n % chunk_size
                for a in range(0, full, chunk_size):
                    yield evaluate(cut(buf, a, a + chunk_size))
                buf = None if full == n else tuple(x.copy() if isinstance(x, _numpy.ndarray) else
                                                   {k: v.copy() for k, v in x.items()}
                                                   for x in cut(buf, full, n))
            if progress_cb:
                progress_cb(i + 1, len(pieces), int((i + 1) * 100.0 / len(pieces)))
        if buf is not None:
            yield evaluate(buf)


def _gdist_vtrack_streaming(
    exprs: list[str],
    breaks_list: list[list[float]],
    n_bins: list[int],
    intervals: pd.DataFrame,
    include_lowest: bool,
    *,
    iterator: Iterator | str = None,
    progress: Any = None,
    progress_desc: str | None = None,
    user_vars: dict[str, Any] | None = None,
) -> np.ndarray:
    """gdist in the Python path (virtual tracks or user variables): the bin counts accumulated
    over the chunks of _python_path_chunks."""
    result = _numpy.zeros(n_bins, dtype=float)
    breaks_arrays = [_numpy.asarray(b, dtype=float) for b in breaks_list]
    for _, _, _, values in _python_path_chunks(exprs, intervals, iterator, user_vars or {}, progress,
                                               progress_desc or "gdist"):
        chunk_indices = [_bin_values(_numpy.asarray(vals, dtype=float), breaks_arrays[i], include_lowest)
                         for i, vals in enumerate(values)]
        valid = _numpy.logical_and.reduce([idx >= 0 for idx in chunk_indices])
        if valid.any():
            valid_idx = [idx[valid] for idx in chunk_indices]
            if len(exprs) == 1:
                _numpy.add.at(result, valid_idx[0], 1)
            else:
                flat = _numpy.ravel_multi_index(valid_idx, result.shape)
                result += _numpy.bincount(flat, minlength=result.size).reshape(result.shape)
    return result


def _array_to_dataframe(
    result: np.ndarray,
    breaks_list: list[list[float]],
    exprs: list[str],
    names: list[str] | None,
    include_lowest: bool = False,
) -> pd.DataFrame:
    """Convert N-dimensional result array to DataFrame."""
    import itertools

    # Create bin labels for each dimension
    bin_labels_list = []
    for breaks in breaks_list:
        labels = []
        for i in range(len(breaks) - 1):
            # Format: "(low, high]" or "[low, high]" for first bin if include_lowest
            left = "[" if i == 0 and include_lowest else "("
            labels.append(f"{left}{breaks[i]}, {breaks[i + 1]}]")
        bin_labels_list.append(labels)

    # Generate all combinations of bin labels
    rows: list[Any]
    if len(exprs) == 1:
        rows = [(label, count) for label, count in zip(bin_labels_list[0], result.flatten(), strict=False)]
        col_names = names if names else exprs
        df = _pandas.DataFrame(rows, columns=[col_names[0], "n"])
    else:
        rows = []
        for indices in itertools.product(*[range(len(labels)) for labels in bin_labels_list]):
            row: list[Any] = [bin_labels_list[dim][idx] for dim, idx in enumerate(indices)]
            row.append(result[indices])
            rows.append(row)

        col_names = names if names else exprs
        df = _pandas.DataFrame(rows, columns=list(col_names) + ["n"])

    return df


_SUMMARY_INDEX = ["Total intervals", "NaN intervals", "Min", "Max", "Sum", "Mean", "Std dev"]


class _SummaryMerge:
    """gsummary's statistics of values given in parts (the chunks of the Python path, the pieces
    of a query in pieces): the counts added, the minimum and the maximum over the parts, the sums
    added part after part, and the squared deviations from the mean combined pairwise (Chan et
    al.) from each part's count, mean and squared deviations."""

    def __init__(self) -> None:
        self.total = 0.0
        self.nan = 0.0
        self.sum = 0.0
        self.min = _numpy.inf
        self.max = -_numpy.inf
        self.n = 0      # values that are not NaN
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, total: Any, nan: Any, n: int, vmin: float, vmax: float, vsum: Any, mean: float,
            m2: float) -> None:
        """A part of *total* values, *nan* of them NaN; the others, *n*, have these minimum,
        maximum, sum, mean and sum of squared deviations from the mean."""
        self.total += total
        self.nan += nan
        if not n:
            return
        self.sum += vsum
        self.min = min(self.min, vmin)
        self.max = max(self.max, vmax)
        if self.n == 0:
            self.n, self.mean, self.m2 = n, mean, m2
        else:
            both = self.n + n
            delta = mean - self.mean
            self.mean += delta * (n / both)
            self.m2 += m2 + (delta * delta) * (self.n * n / both)
            self.n = both

    def add_summary(self, part: pd.Series) -> None:
        """A part given by its gsummary: its sum of squared deviations is the variance (the
        square of Std dev) times one less than the count, 0 for a single finite value, NaN with
        an infinite value (Std dev is NaN then, as R's sd())."""
        n = int(part["Total intervals"] - part["NaN intervals"])
        vsum = part["Sum"]
        std = float(part["Std dev"])
        if n == 1:      # Std dev is NaN for one value
            std = 0.0 if _numpy.isfinite(vsum) else _numpy.nan
        self.add(part["Total intervals"], part["NaN intervals"], n, float(part["Min"]), float(part["Max"]), vsum,
                 float(part["Mean"]), std * std * (n - 1))

    def series(self) -> pd.Series:
        if self.total - self.nan == 0:
            vmin = vmax = vsum = mean = std = _numpy.nan
        else:
            vmin, vmax, vsum = self.min, self.max, self.sum
            mean = vsum / self.n   # as the C++ path: inf for an infinite value
            std = _numpy.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else _numpy.nan
        return _pandas.Series([self.total, self.nan, vmin, vmax, vsum, mean, std], index=_SUMMARY_INDEX)


def _gsummary_vtrack_streaming(
    expr: str,
    intervals: pd.DataFrame,
    iterator: Iterator | str = None,
    progress: Any = None,
    progress_desc: str | None = None,
    user_vars: dict[str, Any] | None = None,
) -> pd.Series:
    """gsummary in the Python path (virtual tracks or user variables): the statistics accumulated
    over the chunks of _python_path_chunks."""
    stats = _SummaryMerge()
    for _, _, _, (vals,) in _python_path_chunks([expr], intervals, iterator, user_vars or {}, progress,
                                                progress_desc or "gsummary"):
        vals = _numpy.asarray(vals, dtype=float)
        nan_mask = _numpy.isnan(vals)
        n_nans = _numpy.count_nonzero(nan_mask)
        if n_nans == vals.size:
            stats.add(vals.size, n_nans, 0, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan)
            continue
        valid = vals[~nan_mask]
        chunk_mean = float(_numpy.mean(valid))
        with _numpy.errstate(invalid="ignore"):  # an infinite value: inf - inf, a NaN sd as R
            chunk_m2 = float(_numpy.sum((valid - chunk_mean) ** 2))
        stats.add(vals.size, n_nans, int(valid.size), float(_numpy.min(valid)), float(_numpy.max(valid)),
                  _numpy.sum(valid), chunk_mean, chunk_m2)
    return stats.series()


def _reservoir_merge_chunk(
    samples: np.ndarray,
    sample_size: int,
    stream_count: int,
    chunk_values: np.ndarray,
    sample_cap: int,
    rng: np.random.Generator,
    in_place: bool = False,
) -> tuple[int, int]:
    """Merge a chunk of values into a fixed-size uniform reservoir. in_place: the values that leave the
    reservoir are drawn, not those that stay, in memory and time of the chunk's size rather than
    the reservoir's (other draws than without it, from the same distribution)."""
    if chunk_values.size == 0:
        return sample_size, stream_count

    offset = 0
    if sample_size < sample_cap:
        take = min(sample_cap - sample_size, chunk_values.size)
        samples[sample_size : sample_size + take] = chunk_values[:take]
        sample_size += take
        stream_count += take
        offset = take

    remaining = chunk_values[offset:]
    if remaining.size == 0:
        return sample_size, stream_count

    old_stream = stream_count
    new_total = old_stream + remaining.size
    # Uniformly select the number of items contributed from each source.
    take_from_chunk = int(rng.hypergeometric(remaining.size, old_stream, sample_cap))
    if take_from_chunk == 0:
        return sample_size, new_total

    if in_place:
        chunk_idx = rng.choice(remaining.size, size=take_from_chunk, replace=False)
        samples[rng.choice(sample_cap, size=take_from_chunk, replace=False)] = remaining[chunk_idx]
        return sample_cap, new_total

    take_from_old = sample_cap - take_from_chunk
    merged = _numpy.empty(sample_cap, dtype=float)

    if take_from_old > 0:
        old_idx = rng.choice(sample_cap, size=take_from_old, replace=False)
        merged[:take_from_old] = samples[old_idx]
    chunk_idx = rng.choice(remaining.size, size=take_from_chunk, replace=False)
    merged[take_from_old:] = remaining[chunk_idx]
    samples[:sample_cap] = merged
    return sample_cap, new_total


def _quantiles_of_values(values: np.ndarray, pct: np.ndarray, in_place: bool = False) -> np.ndarray:
    """The quantiles of values (no NaN) as misha's StreamPercentiler gives them when it holds
    every value: v[i1] * (1 - w) + v[i2] * w of the sorted values v, at i1 and i2 the floor and the
    ceiling of (N - 1) * percentile and w its fraction, infinite ones as limits
    (_quantile_interpolate). No value gives NaN quantiles. in_place: values, an array of floats
    that is not read afterwards, is reordered instead of a copy of it."""
    values = _numpy.asarray(values, dtype=float)
    if values.size == 0:
        return _numpy.full(_numpy.shape(pct), _numpy.nan)
    idx = (len(values) - 1) * _numpy.clip(_numpy.asarray(pct, dtype=float), 0.0, 1.0)
    i1 = _numpy.floor(idx).astype(_numpy.int64)
    i2 = _numpy.ceil(idx).astype(_numpy.int64)
    w = idx - i1
    part = values if in_place else values.copy()
    part.partition(_numpy.unique(_numpy.r_[i1, i2]))
    q: np.ndarray = _quantile_interpolate(part[i1], part[i2], w)
    return q


# The lowest and the highest values a sample is kept with, this many of each (the C++ side's
# QUANTILE_EDGE_DATA_SIZE, the default of R misha's gquantile.edge.data.size)
_QUANTILE_EDGE_DATA_SIZE = 100_000


# What a value held in a _ValueSample takes at the peak: the values, joined, and the copy the quantiles
# are taken of. Measured in gquantiles' Python path: 28 to 30 bytes at 3M to 17M values.
_SAMPLE_VALUE_BYTES = 30


class _ValueSample:
    """The non-NaN values of a query as gquantiles keeps them, given in parts: all of them up to
    *cap* (CONFIG['max_data_size']), beyond it a uniform sample of that size (a reservoir, see
    _reservoir_merge_chunk) and the _QUANTILE_EDGE_DATA_SIZE lowest and highest values, whose
    quantiles are exact, as C++'s StreamPercentiler. Its random generator is seeded from numpy's global one when it is
    made, so that numpy.random.seed() reproduces the sample. Under a memory limit of the job, *cap*
    is at most the values the job can hold."""

    def __init__(self, cap: int) -> None:
        self.cap = _memory_rows(cap, _SAMPLE_VALUE_BYTES)
        self.in_place = self.cap < cap
        self.held: list[np.ndarray] | None = []
        self.n_held = 0
        self.samples: np.ndarray = _numpy.empty(0, dtype=float)
        self.sample_size = 0
        self.stream_count = 0
        self.lowest: np.ndarray = self.samples
        self.highest: np.ndarray = self.samples
        self.rng = _numpy.random.default_rng(_numpy.random.randint(0, 2**32, dtype=_numpy.uint64))

    def add(self, valid: np.ndarray) -> None:
        if self.held is not None:
            if self.n_held + valid.size <= self.cap:
                self.held.append(valid)
                self.n_held += valid.size
                return
            # more values than the limit: a reservoir of that size from now on
            self.samples = _numpy.empty(self.cap, dtype=float)
            pos = 0
            for part in self.held:
                self.samples[pos:pos + part.size] = part
                pos += part.size
            self.sample_size = self.stream_count = self.n_held
            self.held = None
            for a in range(0, self.n_held, 1 << 22):    # in parts: each takes a few copies
                self._add_edges(self.samples[a:min(a + (1 << 22), self.n_held)])
        self._add_edges(valid)
        self.sample_size, self.stream_count = _reservoir_merge_chunk(
            self.samples, self.sample_size, self.stream_count, valid, self.cap, self.rng, self.in_place)

    def _add_edges(self, values: np.ndarray) -> None:
        n = _QUANTILE_EDGE_DATA_SIZE
        # once there are n of each, only a value past the last of them can be one
        low = values[values < self.lowest.max()] if len(self.lowest) == n else values
        high = values[values > self.highest.min()] if len(self.highest) == n else values
        low, high = _numpy.r_[self.lowest, low], _numpy.r_[self.highest, high]
        if len(low) > n:
            low = _numpy.partition(low, n - 1)[:n]
        if len(high) > n:
            high = _numpy.partition(high, len(high) - n)[-n:]
        self.lowest, self.highest = low, high

    def quantiles(self, pct: np.ndarray) -> tuple[np.ndarray, bool]:
        """The quantiles of the values (see _quantiles_of_values; NaN for none), and whether any
        is estimated from a sample."""
        if self.held is not None:
            self.samples = _numpy.concatenate(self.held) if self.held else self.samples
            self.sample_size = self.stream_count = self.n_held
        if self.sample_size == 0:
            return _numpy.full(pct.shape, _numpy.nan, dtype=float), False
        if self.stream_count <= self.cap:
            return _quantiles_of_values(self.samples[:self.sample_size], pct), False

        # as StreamPercentiler::get_percentile: a rank among the lowest or the highest values takes
        # its value, any other is estimated by the sample's at the same percentile
        samples, low, high = _numpy.sort(self.samples), _numpy.sort(self.lowest), _numpy.sort(self.highest)
        order = _numpy.argsort(pct, kind="stable")
        p = pct[order]
        idx = (self.stream_count - 1) * p
        first_high = self.stream_count - len(high)
        estimated = _numpy.zeros(len(p), dtype=bool)

        def value(rank: np.ndarray, sample_rank: np.ndarray) -> np.ndarray:
            rank, sample_rank = rank.astype(_numpy.int64), sample_rank.astype(_numpy.int64)
            is_low, is_high = rank < len(low), rank >= first_high
            estimated[:] |= ~(is_low | is_high)
            res: np.ndarray = samples[sample_rank]
            res = _numpy.where(is_high, high[_numpy.maximum(rank - first_high, 0)], res)
            return _numpy.where(is_low, low[_numpy.minimum(rank, len(low) - 1)], res)

        v1 = value(_numpy.floor(idx), _numpy.floor((self.cap - 1) * p))
        v2 = value(_numpy.ceil(idx), _numpy.ceil((self.cap - 1) * p))
        w = idx - _numpy.floor(idx)
        q = _quantile_interpolate(v1, v2, w)
        # an estimated quantile is kept between its neighbours
        for i in range(1, len(q)):
            if estimated[i] and q[i] < q[i - 1]:
                q[i] = q[i - 1]
        for i in range(len(q) - 1, 0, -1):
            if estimated[i - 1] and q[i - 1] > q[i]:
                q[i - 1] = q[i]
        res = _numpy.empty_like(q)
        res[order] = q
        return res, bool(estimated.any())


def _sampled_warning() -> str:
    """The warning of quantiles computed from a sample, as the C++ side's (warn_sampled)."""
    cap = _config_limit("max_data_size")
    if _memory_rows(cap, _SAMPLE_VALUE_BYTES) < cap:
        return ("The memory limit of the job does not hold all the values; quantiles are approximate. "
                "Run in a job with more memory for exact ones.")
    return ("Data size exceeds the limit; quantiles are approximate. "
            "Adjust CONFIG['max_data_size'] to increase the limit.")


def _gquantiles_vtrack_streaming(
    expr: str,
    pct: np.ndarray,
    intervals: pd.DataFrame,
    iterator: Iterator | str = None,
    progress: Any = None,
    progress_desc: str | None = None,
    user_vars: dict[str, Any] | None = None,
) -> tuple[np.ndarray, bool]:
    """gquantiles in the Python path (virtual tracks or user variables): the values of the chunks
    of _python_path_chunks, kept as _ValueSample keeps them, which is as the C++ path does."""
    sample = _ValueSample(_config_limit("max_data_size"))
    for _, _, _, (vals,) in _python_path_chunks([expr], intervals, iterator, user_vars or {}, progress,
                                                progress_desc or "gquantiles"):
        vals = _numpy.asarray(vals, dtype=float)
        sample.add(vals[~_numpy.isnan(vals)])
    return sample.quantiles(pct)


def _gquantiles_pieces(expr: str, pct: np.ndarray, caller_ns: dict[str, Any], kwargs: dict[str, Any],
                       pieces: list[pd.DataFrame], iterator: Any) -> tuple[np.ndarray, bool]:
    """gquantiles over the scope in pieces (see _model_vt.scope_pieces): the values of each piece,
    kept as _ValueSample keeps them. A piece is read by gextract about MAX_BINS iterator intervals
    at a time (a call reads all the values of the piece's model, as many), and its values are
    kept together (a sample takes values in time that grows with the sample, not the values).
    Returns the quantiles and whether they are those of a sample."""
    from .extract import _file_parts

    sample = _ValueSample(_config_limit("max_data_size"))
    with _model_vt.run_pieces([expr], pieces, iterator, canonic_scope=True, progress=kwargs.get("progress"),
                              progress_desc=kwargs.get("progress_desc", "gquantiles")) as each:
        for piece, it in each:
            parts = []
            for part, _ in _file_parts(piece, iterator, iterator if iterator != -1 else None, None, piece,
                                       part_rows=_memory_rows(_model_vt.MAX_BINS, 130, 0.5)):
                with _no_max_data_size():   # the values are kept above, not returned
                    vals = _extract_expr_values(expr, part, iterator=it, progress=False, vars=caller_ns)
                parts.append(vals[~_numpy.isnan(vals)])
            sample.add(_numpy.concatenate(parts) if parts else _numpy.empty(0))
    return sample.quantiles(pct)


def _joined_values(parts: Iterable[np.ndarray]) -> np.ndarray:
    """The values of parts one after another, in an array that grows in place: concatenating a
    list of them would hold every value twice. Under a memory limit of the job, values that do not
    fit are gextract's error."""
    values = _numpy.empty(0, dtype=float)
    n = 0
    for part in parts:
        if n + len(part) > len(values):
            size = n + len(part) + n // 4
            _shared._check_memory("gextract", size - len(values), values.itemsize, "values", chroms=False)
            values.resize(size, refcheck=False)
        values[n:n + len(part)] = part
        n += len(part)
    values.resize(n, refcheck=False)
    return values


def _extract_expr_values(
    expr: str,
    intervals: pd.DataFrame,
    iterator: Iterator | str = None,
    band: tuple[int, int] | tuple[float, float] | None = None,
    progress: Any = None,
    progress_desc: str | None = None,
    vars: dict[str, Any] | None = None,
    nan: bool = True,
) -> np.ndarray:
    """The values of expr (vars: its variables) over the iterator intervals of the scope; without
    the NaN ones if nan is False."""
    if isinstance(intervals, _pandas.DataFrame) and _is_2d_intervals(intervals):
        rows = _scan_2d_parts([expr], intervals, iterator, band=band)
        if rows is not None:
            values = (part[expr] for part in rows)
            return _joined_values(values if nan else (v[~_numpy.isnan(v)] for v in values))
    if not nan:
        v = _extract_expr_values(expr, intervals, iterator, band, progress, progress_desc, vars)
        valid: np.ndarray = v[~_numpy.isnan(v)]
        return valid
    result = gextract(expr, intervals, iterator=iterator, band=band, progress=progress, progress_desc=progress_desc,
                      vars=vars)
    if result is None:
        return _numpy.array([], dtype=float)

    if isinstance(result, _pandas.DataFrame):
        if len(result) == 0:
            return _numpy.array([], dtype=float)

        data_cols = [c for c in result.columns if c not in _INTERVAL_META_COLS]
        if not data_cols:
            return _numpy.array([], dtype=float)
        if len(data_cols) > 1:
            raise ValueError("Expected a single expression column for summary/quantiles")
        return _numpy.asarray(result[data_cols[0]].to_numpy(dtype=float, copy=False))

    if isinstance(result, _numpy.ndarray):
        return result.astype(float, copy=False)

    raise TypeError("Unexpected gextract result type for summary/quantiles")


def _extract_values_direct(
    expr: str,
    intervals: pd.DataFrame,
    iterator: Iterator | str = None,
    band: tuple[int, int] | tuple[float, float] | None = None,
) -> np.ndarray:
    """Fast extraction path that bypasses gextract overhead.

    For simple track expressions (no virtual tracks, no band, no 2D),
    calls pm_extract directly and returns just the value array.
    Falls back to _extract_expr_values for complex cases.
    """
    # Fall back for band, 2D intervals, or an iterator pm_extract does not take
    # (a track name or intervals, which gextract resolves)
    if (band is not None or _is_2d_intervals(intervals)
            or not (iterator is None or isinstance(iterator, (int, float, _numpy.integer, _numpy.floating)))):
        return _extract_expr_values(expr, intervals, iterator=iterator, band=band)

    # Check for virtual tracks
    if _find_vtracks_in_expr(expr):
        return _extract_expr_values(expr, intervals, iterator=iterator, band=band)

    # Direct C++ path — skip gextract wrapper
    result = _pymisha.pm_extract([expr], _df2pymisha(intervals), iterator, CONFIG)
    if result is None:
        return _numpy.array([], dtype=float)
    # the columns of the result are chrom, start, end, the values and intervalID, after their
    # names: the values alone are wanted, so no frame is made of them
    if isinstance(result, list) and len(result) == 6 and isinstance(result[4], _numpy.ndarray):
        return _numpy.asarray(result[4], dtype=float)
    df = _pymisha2df(result)
    if df is None or len(df) == 0:
        return _numpy.array([], dtype=float)

    col = expr
    return _numpy.asarray(df[col].to_numpy(dtype=float, copy=False))


def _format_percentile(value: float) -> str:
    """Shortest decimal string that round-trips ``value``.

    A fixed ``%g`` (6 significant digits) collapsed nearby percentiles to the
    same column name (e.g. 0.123456789 and 0.1234567891 both -> "0.123457"),
    silently dropping a column. Grow precision until the string parses back to
    the same float. Mirrors the C++ ``format_percentile`` in PMStubs.cpp.
    """
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        _logger.debug("percentile %r is not a float; formatting it as a string", value,
                      exc_info=True)
        return str(value)
    for prec in range(1, 18):
        s = f"{v:.{prec}g}"
        if float(s) == v:
            return s
    return f"{v:.17g}"


def _percentile_colnames(pcts) -> list[str]:
    """Per-percentile column names, deduped with '_' (C++ PMDataFrame convention)."""
    names: list[str] = []
    seen: set[str] = set()
    for p in pcts:
        name = _format_percentile(p)
        while name in seen:
            name += "_"
        seen.add(name)
        names.append(name)
    return names


def _gsummary_from_values(values: np.ndarray) -> pd.Series:
    """Compute summary statistics from an array of values."""
    stats = _compute_summary_stats(values)
    return _pandas.Series(
        stats,
        index=["Total intervals", "NaN intervals", "Min", "Max", "Sum", "Mean", "Std dev"],
    )


def gsummary(
    expr: str,
    intervals: pd.DataFrame | str | None = None,
    iterator: Iterator | str = None,
    vars: dict[str, Any] | None = None,
    device: Any = None,
    **kwargs: Any,
) -> pd.Series:
    """
    Calculate summary statistics of a track expression.

    Returns summary statistics: total bins, NaN count, min, max, sum, mean,
    and standard deviation of the values.

    A model virtual track that needs more than 20,000,000 output bins runs in
    pieces (see :func:`gvtrack_create`): Total intervals, NaN intervals, Min and
    Max are those of one run; Sum and Mean add the sums of the pieces, and Std
    dev combines their counts, means and standard deviations (Chan et al.), so
    these agree with one run to float64 rounding.

    Parameters
    ----------
    expr : str
        Track expression.
    intervals : DataFrame or str, optional
        Genomic scope. If None, uses ALLGENOME.
    iterator : int or str, optional
        Track expression iterator. If None, determined from expression.
    vars : dict, optional
        Explicit variable bindings for the expression.
    device : str or torch.device, optional
        Compute the values and the statistics with torch on this device (``"cuda"``,
        ``"cpu"``), as ``gextract(..., device=)`` does. Sum, Mean and Std dev are summed in
        another order than on the CPU, so they agree within float64 rounding. ``band``
        raises ``ValueError``; ``vars`` may hold only numbers, and variables of the caller
        are not read. Default None: the CPU path.
    band : tuple of (int, int), optional
        Diagonal band for 2D tracks as ``(d1, d2)``. With 1D intervals it raises ``ValueError``; R misha ignores it.

    Returns
    -------
    pandas.Series
        Series with index:
        ``["Total intervals", "NaN intervals", "Min", "Max", "Sum", "Mean", "Std dev"]``.

    See Also
    --------
    gintervals_summary, gbins_summary, gquantiles

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gsummary("dense_track")  # doctest: +SKIP
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _check_kwargs("gsummary", kwargs, ("progress", "progress_desc", "band"))
    if _shared._not_vars(vars):
        # R misha's gsummary(expr, intervals, iterator, band): a band passed 4th lands on vars
        raise TypeError(f"gsummary(): vars must be a dict, not {type(vars).__name__}. R misha's "
                        "gsummary(expr, intervals, iterator, band) takes band 4th; here pass it as band=")
    intervals = _check_scope_arg(intervals)
    if expr is None:
        raise ValueError("Usage: gsummary(expr, intervals=None, iterator=None)")

    band = kwargs.get("band")

    _checkroot()

    # Capture caller namespace for user variable resolution; with device=, only vars
    caller_ns = _device_vars(device, vars, band, "gsummary")
    if caller_ns is None:
        caller_ns = dict(vars) if vars is not None else _caller_namespace(depth=1)
    if device is None and _model_vt.needs_prepare([expr]):
        parts = None if band is not None else _model_vt.scope_pieces([expr], intervals, iterator, canonic_scope=True)
        if parts is not None:
            stats = _SummaryMerge()
            inner = {k: v for k, v in kwargs.items() if k not in ("progress", "progress_desc")}
            with _model_vt.run_pieces([expr], *parts, canonic_scope=True, progress=kwargs.get("progress"),
                                      progress_desc=kwargs.get("progress_desc", "gsummary")) as each:
                for piece, it in each:
                    stats.add_summary(gsummary(expr, piece, it, vars=caller_ns, progress=False, **inner))
            return stats.series()
        with _model_vt.prepared([expr], intervals, iterator, canonic_scope=True) as it:
            return gsummary(expr, intervals, it, vars=caller_ns, **kwargs)

    from .tracks import _check_computed_tracks

    _check_computed_tracks(expr)
    intervals = _check_empty_scope_iterator([expr], intervals, iterator, caller_ns)
    if isinstance(intervals, _pandas.DataFrame) and len(intervals) == 0:
        device = None   # nothing to compute: the CPU path's empty result

    if device is not None:
        from . import _gpu_funcs

        return _gpu_funcs.summary(expr, intervals, iterator, device, _gpu_funcs.user_vars([expr], caller_ns))

    if intervals is None:
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d
        intervals = _whole_genome_2d() if _expr_is_2d(expr, iterator) else gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)
    intervals = _maybe_load_2d_intervals_set(intervals, [expr], iterator, band)

    # Handle DataFrame-as-iterator
    intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)

    # Resolve user variables
    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())
    expr_eval, _, _, _ = _parse_expr_vars(expr, track_names, vtrack_names)
    user_vars = _resolve_user_vars(expr_eval, caller_ns)

    try:
        _validate_expr_security(expr, user_vars=user_vars)
    except UnsafeExpressionError as exc:
        raise _shared._unsafe_expression_error(expr, exc) from exc

    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "gsummary")

    # Band or 2D intervals require extract-then-summarize path
    if band is not None or _is_2d_intervals(intervals):
        values = _extract_expr_values(
            expr, intervals, iterator=iterator, band=band, progress=progress, progress_desc=progress_desc,
            vars=caller_ns,
        )
        return _gsummary_from_values(values)

    vtracks_dict = _cpp_vtracks([expr], user_vars)
    if vtracks_dict is not None:
        intervals, iterator = _vtrack_scope([expr], intervals, iterator, vtracks_dict)
        with _progress_context(progress, desc=progress_desc):
            result = _pymisha.pm_summary(expr, _df2pymisha(intervals), iterator, CONFIG, vtracks_dict or None)
        if result is None:
            return _pandas.Series(
                [0.0, 0.0, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan],
                index=[
                    "Total intervals",
                    "NaN intervals",
                    "Min",
                    "Max",
                    "Sum",
                    "Mean",
                    "Std dev",
                ],
            )
        if isinstance(result, dict):
            return _pandas.Series(result)
        if isinstance(result, _pandas.Series):
            return result
        raise TypeError("Unexpected pm_summary result type")

    # Streaming path for vtracks / user vars
    _log_python_path("gsummary", [expr], user_vars)
    if iterator != -1 and len(intervals) > 1:
        intervals = _canonic_scope(intervals)  # as the C++ scan merges the scope
    return _gsummary_vtrack_streaming(
        expr,
        intervals,
        iterator=iterator,
        progress=progress,
        progress_desc=progress_desc,
        user_vars=user_vars,
    )


def _percentiles_arg(percentiles: Any) -> np.ndarray:
    """The percentiles as a float array, each in [0, 1] as R checks: a NaN, None
    or pd.NA is not. No percentile is refused, as R refuses it."""
    vals = _numpy.ravel(_numpy.asarray(percentiles, dtype=object))
    if vals.size == 0:
        raise _pymisha.error("percentiles must contain at least one value")
    pct = _numpy.array([_numpy.nan if v is None or v is _pandas.NA else v for v in vals], dtype=float)
    bad = ~((pct >= 0) & (pct <= 1))
    if bad.any():
        raise ValueError(f"Percentile ({pct[bad][0]:g}) is not in [0, 1] range")
    return pct


def gquantiles(
    expr: str,
    percentiles: float | list[float] | np.ndarray = 0.5,
    intervals: pd.DataFrame | str | None = None,
    iterator: Iterator | str = None,
    vars: dict[str, Any] | None = None,
    device: Any = None,
    **kwargs: Any,
) -> pd.Series:
    """
    Calculate quantiles of a track expression.

    Computes quantiles for the given percentiles. They are exact while the
    values that are not NaN number at most ``CONFIG['max_data_size']``, with
    multitasking or without. Beyond that they are computed from a uniform
    random sample of that many values, except a quantile that falls among the
    100,000 lowest or highest values, which is exact, as in R misha; a warning
    says when a quantile is approximate. With multitasking each process holds
    up to ``CONFIG['max_data_size']`` values; where the scope may have more
    values than fit in half the RAM (at most ``CONFIG['max_mem_usage']``), a
    process holds at most its share of that, and samples beyond it. Under a
    memory limit of the job the values are those that fit in what
    ``CONFIG['max_mem_usage']`` leaves beside the memory the session holds, 16
    bytes each with multitasking and 8 without; values that fit in one process
    only are read in one.
    A model virtual track that needs more than 20,000,000 output bins runs in
    pieces (see :func:`gvtrack_create`), with the same rule.

    Parameters
    ----------
    expr : str
        Track expression.
    percentiles : array-like
        Percentiles in [0, 1] range.
    intervals : DataFrame or str, optional
        Genomic scope. If None, uses ALLGENOME.
    iterator : int or str, optional
        Track expression iterator. If None, determined from expression.
    vars : dict, optional
        Explicit variable bindings for the expression.
    device : str or torch.device, optional
        Compute the values and the quantiles with torch on this device (``"cuda"``,
        ``"cpu"``), as ``gextract(..., device=)`` does. The quantiles are exact: all the
        values are held and sorted on the device, not sampled to
        ``CONFIG['max_data_size']``; the sort takes about 32 bytes per non-NaN value at
        its peak (measured with torch on the CPU), so about 750 million values fit a
        24 GB card, less the tracks held there. ``band`` raises ``ValueError``; ``vars``
        may hold only numbers, and variables of the caller are not read. Default None:
        the CPU path.
    band : tuple of (int, int), optional
        Diagonal band for 2D tracks. With 1D intervals it raises ``ValueError``; R misha ignores it.

    Returns
    -------
    pandas.Series
        The quantiles, indexed by the percentiles in the order given; also for
        a single percentile (take the number with ``.iloc[0]``).

    See Also
    --------
    gintervals_quantiles, gbins_quantiles, gdist

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gquantiles("dense_track", [0.25, 0.5, 0.75])  # doctest: +SKIP
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _check_kwargs("gquantiles", kwargs, ("progress", "progress_desc", "band", "percentile"))
    if _shared._not_vars(vars):
        # R misha's gquantiles(expr, percentiles, intervals, iterator, band): a band passed 5th lands on vars
        raise TypeError(f"gquantiles(): vars must be a dict, not {type(vars).__name__}. R misha's "
                        "gquantiles(expr, percentiles, intervals, iterator, band) takes band 5th; here pass it "
                        "as band=")
    intervals = _check_scope_arg(intervals)
    if expr is None:
        raise ValueError("Usage: gquantiles(expr, percentiles=0.5, intervals=None, iterator=None)")

    if "percentile" in kwargs and percentiles == 0.5:
        percentiles = kwargs["percentile"]

    band = kwargs.get("band")

    _checkroot()

    # Capture caller namespace for user variable resolution; with device=, only vars
    caller_ns = _device_vars(device, vars, band, "gquantiles")
    if caller_ns is None:
        caller_ns = dict(vars) if vars is not None else _caller_namespace(depth=1)
    if device is None and _model_vt.needs_prepare([expr]):
        parts = None if band is not None else _model_vt.scope_pieces([expr], intervals, iterator, canonic_scope=True)
        if parts is not None:
            pct = _percentiles_arg(percentiles)
            quantiles, estimated = _gquantiles_pieces(expr, pct, caller_ns, kwargs, *parts)
            if estimated:
                import warnings

                warnings.warn(
                    _sampled_warning(),
                    RuntimeWarning,
                    stacklevel=2,
                )
            return _pandas.Series(_positive_zero(quantiles), index=pct)
        with _model_vt.prepared([expr], intervals, iterator, canonic_scope=True) as it:
            return gquantiles(expr, percentiles, intervals, it, vars=caller_ns,
                              **{k: v for k, v in kwargs.items() if k != "percentile"})

    from .tracks import _check_computed_tracks

    _check_computed_tracks(expr)
    intervals = _check_empty_scope_iterator([expr], intervals, iterator, caller_ns)
    if isinstance(intervals, _pandas.DataFrame) and len(intervals) == 0:
        device = None   # nothing to compute: the CPU path's empty result

    if device is not None:
        from . import _gpu_funcs

        pct = _percentiles_arg(percentiles)
        q = _gpu_funcs.quantiles(expr, pct, intervals, iterator, device, _gpu_funcs.user_vars([expr], caller_ns))
        return _pandas.Series(_positive_zero(q), index=pct)

    if intervals is None:
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d
        intervals = _whole_genome_2d() if _expr_is_2d(expr, iterator) else gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)
    intervals = _maybe_load_2d_intervals_set(intervals, [expr], iterator, band)

    # Handle DataFrame-as-iterator
    intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)

    # Resolve user variables
    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())
    expr_eval, _, _, _ = _parse_expr_vars(expr, track_names, vtrack_names)
    user_vars = _resolve_user_vars(expr_eval, caller_ns)

    try:
        _validate_expr_security(expr, user_vars=user_vars)
    except UnsafeExpressionError as exc:
        raise _shared._unsafe_expression_error(expr, exc) from exc

    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "gquantiles")

    pct = _percentiles_arg(percentiles)

    # Band or 2D intervals require extract-then-quantile path
    if band is not None or _is_2d_intervals(intervals):
        values = _extract_expr_values(
            expr, intervals, iterator=iterator, band=band, progress=progress, progress_desc=progress_desc,
            vars=caller_ns, nan=False,
        )
        quantiles = _quantiles_of_values(values, pct, in_place=True)
        return _pandas.Series(_positive_zero(quantiles), index=pct)

    vtracks_dict = _cpp_vtracks([expr], user_vars)
    if vtracks_dict is not None:
        intervals, iterator = _vtrack_scope([expr], intervals, iterator, vtracks_dict)
        with _progress_context(progress, desc=progress_desc):
            result = _pymisha.pm_quantiles(expr, pct.tolist(), _df2pymisha(intervals), iterator, CONFIG,
                                           vtracks_dict or None)
        if result is None:
            quantiles = _numpy.full(pct.shape, _numpy.nan, dtype=float)
        else:
            quantiles = _numpy.asarray(result, dtype=float)
        return _pandas.Series(_positive_zero(quantiles), index=pct)

    _log_python_path("gquantiles", [expr], user_vars)
    if iterator != -1 and len(intervals) > 1:
        intervals = _canonic_scope(intervals)  # as the C++ scan merges the scope
    quantiles, estimated = _gquantiles_vtrack_streaming(
        expr,
        pct,
        intervals,
        iterator=iterator,
        progress=progress,
        progress_desc=progress_desc,
        user_vars=user_vars,
    )
    if estimated:
        import warnings

        warnings.warn(
            _sampled_warning(),
            RuntimeWarning,
            stacklevel=2,
        )
    return _pandas.Series(_positive_zero(quantiles), index=pct)


def _rows_of_scope(scan: Callable[[Any], Any], intervals: pd.DataFrame) -> pd.DataFrame | None:
    """The rows, one per interval, of *scan*, a C++ scan of the intervals given to it, for
    *intervals* in their order. They are scanned in genome order, which opens the files of each
    chromosome once (_scan_order). None if the scan returns None."""
    order = _scan_order(intervals) if {"chrom", "start", "end"}.issubset(intervals.columns) else None
    if order is None:
        result = scan(_df2pymisha(intervals))
        return None if result is None else _pymisha2df(result)
    try:
        result = scan(_df2pymisha(intervals.iloc[order]))
    except _pymisha.error:
        scan(_df2pymisha(intervals))    # the error is that of the first interval that has one
        raise
    if result is None:
        return None
    row = _numpy.empty(len(order), dtype=_numpy.intp)
    row[order] = _numpy.arange(len(order))
    return _pymisha2df(result).iloc[row].reset_index(drop=True)


def gintervals_summary(
    expr: str, intervals: pd.DataFrame | str | None, iterator: Iterator | str = None, **kwargs: Any
) -> pd.DataFrame | None:
    """
    Compute summary statistics for each interval.

    Parameters
    ----------
    expr : str
        Track expression.
    intervals : DataFrame or str
        The intervals, 1D or 2D, or the name of an interval set; one row of the
        result each. None gives None, not the whole genome.
    iterator : int or str, optional
        Track expression iterator. If None, determined from the expression.
    band : tuple of (int, int), optional
        Diagonal band ``(d1, d2)`` for 2D intervals. With 1D intervals it
        raises ``ValueError``; R misha ignores it.
    intervals_set_out : str, optional
        When provided, saves the resulting intervals set via ``gintervals_save``
        and returns ``None``.
    progress : bool or str, optional
        Whether to show a progress bar, as in :func:`gextract`.

    Returns
    -------
    DataFrame or None
        DataFrame with the original interval columns (chrom, start, end) plus
        summary statistic columns: Total intervals, NaN intervals, Min, Max,
        Sum, Mean, Std dev. Returns ``None`` if ``intervals_set_out`` is
        provided (result is saved to disk instead).

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals([1, 2], 0, 5000)
    >>> pm.gintervals_summary("dense_track", intervs)  # doctest: +SKIP

    See Also
    --------
    gsummary, gbins_summary
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _check_kwargs("gintervals_summary", kwargs, ("progress", "progress_desc", "band", "intervals_set_out"))
    intervals = _check_scope_arg(intervals)
    if expr is None or intervals is None:
        raise ValueError("Usage: gintervals_summary(expr, intervals, iterator=None)")

    intervals_set_out = kwargs.get("intervals_set_out")
    band = kwargs.get("band")

    _checkroot()

    intervals = _maybe_load_intervals_set(intervals)
    intervals = _check_empty_scope_iterator([expr], intervals, iterator, _caller_namespace(depth=1))

    # A 2D-rect-set iterator named by string (a 2D track or a 2D interval set)
    # is loaded to its rectangles so the 2D extract path routes it through the
    # scalable intersect, stamping each row with its scope-interval index - the
    # grouping key that lets us emit one summary row per scope interval. (Without
    # this, a 2D track-name iterator goes through the C++ TrackRects scanner,
    # whose intervalID is a per-cell index, not the scope index.)
    if isinstance(iterator, str) and _is_2d_intervals(intervals):
        _loaded_iter = _maybe_load_intervals_set(iterator)
        if isinstance(_loaded_iter, _pandas.DataFrame) and _is_2d_intervals(_loaded_iter):
            iterator = _loaded_iter

    orig_intervals = intervals
    orig_iterator = iterator

    # Handle DataFrame-as-iterator
    intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(intervals, iterator)
    assert isinstance(intervals, _pandas.DataFrame)

    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "gintervals_summary")

    # When the iterator is an interval-set/track that resolves to a DataFrame of
    # bins, ``_preprocess_intervals_iterator`` intersects the scope with those
    # bins (one piece per bin ∩ scope). Summarizing the pieces would emit one
    # row per piece; R emits one row per SCOPE interval (empty ones get
    # Total=0 / NaN). ``gextract`` maps ``intervalID`` back to the scope, so
    # route DataFrame-iterator summaries through the extract path on the
    # ORIGINAL scope + iterator and aggregate per scope interval.
    df_iterator = _itr_id_map is not None
    vtracks_used = _find_vtracks_in_expr(expr)
    use_extract_path = bool(vtracks_used) or band is not None or _is_2d_intervals(intervals) or df_iterator
    if df_iterator:
        intervals = orig_intervals
        iterator = orig_iterator
        assert isinstance(intervals, _pandas.DataFrame)
    if not use_extract_path:
        with _progress_context(progress, desc=progress_desc):
            result = _rows_of_scope(
                lambda scope: _pymisha.pm_intervals_summary(expr, scope, iterator, CONFIG), intervals)
        if result is None:
            out = intervals[_interval_coord_cols(intervals)].copy()
            out["Total intervals"] = 0.0
            out["NaN intervals"] = 0.0
            out["Min"] = _numpy.nan
            out["Max"] = _numpy.nan
            out["Sum"] = _numpy.nan
            out["Mean"] = _numpy.nan
            out["Std dev"] = _numpy.nan
            out = out.reset_index(drop=True)
        else:
            out = result
    else:
        _check_result_size(len(intervals), reached=False)   # the rows of the result, as the C++ path
        with _no_max_data_size():   # the values of each iterator interval, not the result
            result = gextract(expr, intervals, iterator=iterator, band=band, progress=progress,
                              progress_desc=progress_desc)
        if result is None or len(result) == 0:
            out = intervals[_interval_coord_cols(intervals)].copy()
            out["Total intervals"] = 0.0
            out["NaN intervals"] = 0.0
            out["Min"] = _numpy.nan
            out["Max"] = _numpy.nan
            out["Sum"] = _numpy.nan
            out["Mean"] = _numpy.nan
            out["Std dev"] = _numpy.nan
            out = out.reset_index(drop=True)
        else:
            data_cols = [c for c in result.columns if c not in _INTERVAL_META_COLS]
            if len(data_cols) != 1:
                raise ValueError("Expected a single expression column for gintervals_summary")

            col = data_cols[0]
            out = intervals[_interval_coord_cols(intervals)].copy()
            n = len(out)
            out["Total intervals"] = 0.0
            out["NaN intervals"] = 0.0
            out["Min"] = _numpy.nan
            out["Max"] = _numpy.nan
            out["Sum"] = _numpy.nan
            out["Mean"] = _numpy.nan
            out["Std dev"] = _numpy.nan

            if "intervalID" in result.columns and n > 0:
                id_arr = result["intervalID"].to_numpy(dtype=int, copy=False)
                valid_id = (id_arr >= 1) & (id_arr <= n)
                if valid_id.any():
                    sub = result.loc[valid_id, ["intervalID", col]].copy()
                    # squared deviations from each interval's mean: R misha 5.15's accurate
                    # Std dev (the one-pass sum(x^2) - N*mean^2 cancels for large values)
                    sub["_sq"] = (sub[col] - sub.groupby("intervalID")[col].transform("mean")) ** 2
                    sub["_inf"] = _numpy.isinf(sub[col].to_numpy(dtype=float))
                    grouped = sub.groupby("intervalID")
                    total_counts = grouped.size()
                    stats = grouped[col].agg(["min", "max", "sum", "mean", "count"])
                    sumsq = grouped["_sq"].sum()
                    idx = total_counts.index.to_numpy(dtype=int) - 1
                    cnt = stats["count"].to_numpy(dtype=float)
                    ssum = stats["sum"].to_numpy(dtype=float, copy=True)
                    ssq = sumsq.to_numpy(dtype=float, copy=True)
                    # an infinite value makes the standard deviation NaN, as R's sd() (the
                    # grouped sum above skips the NaN that inf - inf gives)
                    ssq[grouped["_inf"].any().to_numpy(dtype=bool)] = _numpy.nan
                    # unbiased: sqrt(sum((x-mean)^2) / (N-1)); a single value gives 0/0 = NaN, as R
                    with _numpy.errstate(invalid="ignore", divide="ignore"):
                        std = _numpy.sqrt(ssq / (cnt - 1.0))
                    # an interval with no value has a NaN sum and standard deviation, as R
                    # (the grouped sums above give 0 for it)
                    ssum[cnt == 0] = _numpy.nan
                    std[cnt == 0] = _numpy.nan
                    out.iloc[idx, out.columns.get_loc("Total intervals")] = total_counts.to_numpy(dtype=float)
                    out.iloc[idx, out.columns.get_loc("NaN intervals")] = total_counts.to_numpy(dtype=float) - cnt
                    out.iloc[idx, out.columns.get_loc("Min")] = stats["min"].to_numpy(dtype=float)
                    out.iloc[idx, out.columns.get_loc("Max")] = stats["max"].to_numpy(dtype=float)
                    out.iloc[idx, out.columns.get_loc("Sum")] = ssum
                    out.iloc[idx, out.columns.get_loc("Mean")] = stats["mean"].to_numpy(dtype=float)
                    out.iloc[idx, out.columns.get_loc("Std dev")] = std
            out = out.reset_index(drop=True)
    if use_extract_path or result is None:     # rows not made by the C++ path
        from .intervals import _normalize_chrom_column

        for col in ("chrom", "chrom1", "chrom2"):
            _normalize_chrom_column(out, col)   # the database's names, as R writes them
    if intervals_set_out is not None:
        from .intervals import gintervals_save

        if len(out):    # an empty scope: no set, as R
            gintervals_save(out, intervals_set_out)
        return None
    return out


def gintervals_quantiles(
    expr: str,
    percentiles: float | list[float] | np.ndarray = 0.5,
    intervals: pd.DataFrame | str | None = None,
    iterator: Iterator | str = None,
    **kwargs: Any,
) -> pd.DataFrame | None:
    """
    Compute quantiles for each interval.

    Parameters
    ----------
    expr : str
        Track expression.
    percentiles : float or array-like, default 0.5
        Percentiles in [0, 1].
    intervals : DataFrame or str
        The intervals, 1D or 2D, or the name of an interval set; one row of the
        result each. None gives None, not the whole genome.
    iterator : int or str, optional
        Track expression iterator. If None, determined from the expression.
    band : tuple of (int, int), optional
        Diagonal band ``(d1, d2)`` for 2D intervals. With 1D intervals it
        raises ``ValueError``; R misha ignores it.
    intervals_set_out : str, optional
        When provided, saves the resulting intervals set via ``gintervals_save``
        and returns ``None``.
    progress : bool or str, optional
        Whether to show a progress bar, as in :func:`gextract`.

    Returns
    -------
    DataFrame or None
        DataFrame with the original interval columns (chrom, start, end) plus
        one column per requested percentile, named by the percentile value
        (e.g., ``"0.5"``). Returns ``None`` if ``intervals_set_out`` is
        provided (result is saved to disk instead).

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals([1, 2], 0, 5000)
    >>> pm.gintervals_quantiles("dense_track", percentiles=[0.5, 0.3, 0.9],
    ...                         intervals=intervs)  # doctest: +SKIP

    See Also
    --------
    gquantiles, gbins_quantiles
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _check_kwargs("gintervals_quantiles", kwargs,
                  ("progress", "progress_desc", "band", "intervals_set_out", "percentile"))
    intervals = _check_scope_arg(intervals)
    if expr is None or intervals is None:
        raise ValueError("Usage: gintervals_quantiles(expr, percentiles=0.5, intervals, iterator=None)")

    if "percentile" in kwargs and percentiles == 0.5:
        percentiles = kwargs["percentile"]

    intervals_set_out = kwargs.get("intervals_set_out")
    band = kwargs.get("band")

    _checkroot()

    intervals = _maybe_load_intervals_set(intervals)
    intervals = _check_empty_scope_iterator([expr], intervals, iterator, _caller_namespace(depth=1))
    _refuse_unsupported_2d_iterator(expr, intervals, iterator)
    orig_intervals = intervals
    orig_iterator = iterator

    # Handle DataFrame-as-iterator
    intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(intervals, iterator)
    assert isinstance(intervals, _pandas.DataFrame)

    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "gintervals_quantiles")

    pct = _percentiles_arg(percentiles)

    pct_names = _percentile_colnames(pct)

    # As in gintervals_summary: a DataFrame/interval-set iterator was intersected
    # into per-bin pieces; R reports one row per SCOPE interval. Route through the
    # extract path on the ORIGINAL scope + iterator (gextract maps intervalID back
    # to the scope) so empties get NaN quantiles.
    df_iterator = _itr_id_map is not None
    vtracks_used = _find_vtracks_in_expr(expr)
    use_extract_path = bool(vtracks_used) or band is not None or _is_2d_intervals(intervals) or df_iterator
    if df_iterator:
        intervals = orig_intervals
        iterator = orig_iterator
        assert isinstance(intervals, _pandas.DataFrame)
    if not use_extract_path:
        with _progress_context(progress, desc=progress_desc):
            result = _rows_of_scope(
                lambda scope: _pymisha.pm_intervals_quantiles(expr, pct.tolist(), scope, iterator, CONFIG), intervals)
        if result is None:
            out = intervals[_interval_coord_cols(intervals)].copy()
            for name in pct_names:
                out[name] = _numpy.nan
            out = out.reset_index(drop=True)
        else:
            out = result
    else:
        _check_result_size(len(intervals), reached=False)   # the rows of the result, as the C++ path
        with _no_max_data_size():   # the values of each iterator interval, not the result
            result = gextract(expr, intervals, iterator=iterator, band=band, progress=progress,
                              progress_desc=progress_desc)
        if result is None or len(result) == 0:
            out = intervals[_interval_coord_cols(intervals)].copy()
            for name in pct_names:
                out[name] = _numpy.nan
            out = out.reset_index(drop=True)
        else:
            data_cols = [c for c in result.columns if c not in _INTERVAL_META_COLS]
            if len(data_cols) != 1:
                raise ValueError("Expected a single expression column for gintervals_quantiles")

            col = data_cols[0]

            # the quantiles of each scope interval (intervalID, 1-based) as the C++ path computes them
            num_intervals = len(intervals)
            q = _numpy.full((num_intervals, len(pct)), _numpy.nan)
            ids = result["intervalID"].to_numpy(dtype=_numpy.int64)
            vals = result[col].to_numpy(dtype=float)
            ok = ~_numpy.isnan(vals) & (ids >= 1) & (ids <= num_intervals)
            order = _numpy.argsort(ids[ok], kind="stable")
            ids, vals = ids[ok][order], vals[ok][order]
            starts = _numpy.flatnonzero(_numpy.r_[True, ids[1:] != ids[:-1]])
            ends = _numpy.r_[starts[1:], len(ids)]
            for a, z in zip(starts, ends, strict=True) if len(ids) else ():   # no value: NaN rows
                q[ids[a] - 1] = _quantiles_of_values(vals[a:z], pct)

            out = intervals[_interval_coord_cols(intervals)].copy()
            for i, name in enumerate(pct_names):
                out[name] = q[:, i]
            out = out.reset_index(drop=True)

    coord_cols = set(_interval_coord_cols(out))
    for c in out.columns:
        if c not in coord_cols:
            out[c] = _positive_zero(out[c])

    if use_extract_path or result is None:     # rows not made by the C++ path
        from .intervals import _normalize_chrom_column

        for col in ("chrom", "chrom1", "chrom2"):
            _normalize_chrom_column(out, col)   # the database's names, as R writes them
    if intervals_set_out is not None:
        from .intervals import gintervals_save

        if len(out):    # an empty scope: no set, as R
            gintervals_save(out, intervals_set_out)
        return None
    return out


def gpartition(
    expr: str,
    breaks: list[float] | np.ndarray,
    intervals: pd.DataFrame | str | None = None,
    include_lowest: bool = False,
    iterator: Iterator | str = None,
    device: Any = None,
    **kwargs: Any,
) -> pd.DataFrame | None:
    """
    Partition track expression values into bins and return corresponding intervals.

    Converts track expression values to 1-based bin indices according to 'breaks',
    then returns the intervals with their corresponding bin index. Adjacent intervals
    with the same bin value are merged.

    The range of bins is determined by 'breaks' argument. For example:
    breaks=[x1, x2, x3, x4] represents three bins: (x1, x2], (x2, x3], (x3, x4].

    If 'include_lowest' is True, the lowest value is included in the first bin:
    [x1, x2], (x2, x3], (x3, x4].

    Parameters
    ----------
    expr : str
        Track expression to evaluate.
    breaks : array-like
        Break points that determine the bins. Must have at least 2 elements
        and be strictly increasing.
    intervals : DataFrame, optional
        Genomic scope for which the function is applied.
        If None, uses all genomic intervals.
    include_lowest : bool, default False
        If True, the lowest value of the range is included in the first bin.
    iterator : int or str, optional
        Track expression iterator. If None, determined implicitly.
    band : tuple of (int, int), optional
        Diagonal band ``(d1, d2)`` for a 2D scope, as in :func:`gextract`.
        With 1D intervals it raises ``ValueError``; R misha ignores it.
    device : str or torch.device, optional
        Compute the values and the bins with torch on this device (``"cuda"``,
        ``"cpu"``), as ``gextract(..., device=)`` does; the result is the same. ``band``
        raises ``ValueError``. With virtual tracks too, overlapping scope intervals are
        merged, and values are binned as for expressions without them. The expression
        cannot use variables of the caller, which the CPU path reads
        (``UnsafeExpressionError``). Default None: the CPU path.

    Returns
    -------
    DataFrame or None
        DataFrame with columns 'chrom', 'start', 'end', 'bin' where 'bin' is
        the 1-based bin index. Returns None if no values fall within the breaks.
        Adjacent intervals with the same bin are merged. Over a 2D scope, as in
        R, the columns are 'chrom1' ... 'end2' and 'bin', one row per iterator
        rectangle, not merged.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    Partition dense_track values into 4 bins:

    >>> breaks = [0, 0.05, 0.1, 0.15, 0.2]
    >>> pm.gpartition("dense_track", breaks, pm.gintervals("1", 0, 5000))  # doctest: +SKIP

    See Also
    --------
    gdist, gsummary, gextract

    Notes
    -----
    Values outside the break range are excluded from the result.
    NaN values are also excluded.
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _check_kwargs("gpartition", kwargs, ("band", "intervals_set_out"))
    intervals = _check_scope_arg(intervals)
    from .intervals import gintervals_all

    _checkroot()
    _check_flag(include_lowest, "include_lowest")

    if breaks is None:
        raise ValueError("gpartition requires breaks argument")

    breaks_arr = _numpy.asarray(breaks, dtype=float)
    if breaks_arr.size < 2:
        raise ValueError("gpartition requires at least 2 break values (for 1 bin)")
    _check_breaks_na(breaks_arr)
    # tolist() gives Python floats; the C++ side rejects numpy scalars
    breaks_list = breaks_arr.tolist()

    if intervals is None:
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d
        intervals = _whole_genome_2d() if _expr_is_2d(expr, iterator) else gintervals_all()

    band = kwargs.get("band")
    intervals_set_out = kwargs.get("intervals_set_out")
    if intervals_set_out is not None:
        from .expr import _expr_is_2d
        from .extract import _save_intervals_set_out

        inner = {k: v for k, v in kwargs.items() if k != "intervals_set_out"}
        with _no_max_data_size():   # limits each chromosome of the set (_save_intervals_set_out)
            out = gpartition(expr, breaks, intervals, include_lowest, iterator, device, **inner)
        # R parity: the saved set keeps the bin column, not just the geometry.
        is_2d = _expr_is_2d(expr, iterator) or _is_2d_intervals(intervals)
        _save_intervals_set_out(out, intervals_set_out, ["chrom1", "start1", "end1", "chrom2", "start2", "end2", "bin"]
                                if is_2d else ["chrom", "start", "end", "bin"])
        return None
    intervals = _check_empty_scope_iterator([expr], intervals, iterator, _caller_namespace(depth=1))
    if isinstance(intervals, _pandas.DataFrame) and len(intervals) == 0:
        device = None   # nothing to compute: the CPU path's empty result

    if device is not None:
        if band is not None:
            raise ValueError("gpartition(device=...) does not support band")
        from . import _gpu_funcs

        _check_breaks(breaks_arr)
        out = _gpu_funcs.partition(expr, breaks_arr, include_lowest, intervals, iterator, device, {})
    else:
        out = _gpartition_cpu(expr, breaks_list, intervals, include_lowest, iterator, band)
    if out is None:
        return None
    _check_result_size(len(out))   # CONFIG['max_data_size'] limits the result, as R's
    return out


def _gpartition_cpu(expr, breaks_list, intervals, include_lowest, iterator, band):
    """gpartition's rows computed on the CPU, or None."""
    intervals = _maybe_load_intervals_set(intervals)
    intervals = _maybe_load_2d_intervals_set(intervals, [expr], iterator, band)

    if band is not None or _is_2d_intervals(intervals):
        out = _gpartition_2d(expr, breaks_list, intervals, iterator, include_lowest, band)
        if out is None:
            return None
    else:
        # Handle DataFrame-as-iterator
        intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)
        if _find_vtracks_in_expr(expr):
            if iterator != -1 and len(intervals) > 1:
                intervals = _canonic_scope(intervals)  # as pm_partition merges the scope
            out = _gpartition_vtrack(expr, breaks_list, intervals, iterator, include_lowest)
            if out is None:
                return None
        else:
            result = _pymisha.pm_partition(expr, breaks_list, _df2pymisha(intervals), iterator,
                                           include_lowest, CONFIG)
            if result is None:
                return None
            out = _pymisha2df(result)
    return out


def _gpartition_2d(expr, breaks, intervals, iterator, include_lowest, band):
    """R's 2D gpartition: each iterator rectangle whose value falls in a bin, in the
    scanner's order, with its 1-based bin; rectangles are not merged."""
    edges = _numpy.asarray(breaks, dtype=float)
    rows = (_scan_2d_parts([expr], intervals, iterator, ["v"], band)
            if isinstance(intervals, _pandas.DataFrame) and _is_2d_intervals(intervals) else None)
    if rows is not None:
        # the rectangles that fall in a bin, a part of the scan at a time
        kept = _Kept2DRows(interval_id=False)
        for part in rows:
            bins = _bin_values(_numpy.asarray(part["v"], dtype=float), edges, include_lowest)
            keep = bins >= 0
            if keep.any():
                kept.add(part, keep, bin=bins[keep] + 1)
        return kept.frame(["bin"])
    with _no_max_data_size():   # the values of every iterator rectangle; gpartition limits its result
        df = gextract(expr, intervals, iterator=iterator, band=band, progress=False)
    if df is None or len(df) == 0:
        return None
    bins = _bin_values(df.iloc[:, 6].to_numpy(dtype=float), _numpy.asarray(breaks, dtype=float), include_lowest)
    keep = bins >= 0
    if not keep.any():
        return None
    out = df.iloc[:, :6][keep].reset_index(drop=True)
    out["bin"] = bins[keep] + 1
    return out


def _gpartition_vtrack(expr, breaks, intervals, iterator, include_lowest):
    """gpartition of an expression with virtual tracks: the values from gextract,
    binned and merged as pm_partition's compute_partition does (a run of touching
    iterator intervals in one bin becomes one interval; bins are 1-based)."""
    from .extract import gextract

    with _no_max_data_size():   # the values of every iterator interval; gpartition limits its result
        df = gextract(expr, intervals, iterator=iterator, progress=False)
    if df is None or len(df) == 0:
        return None
    vals = df.iloc[:, 3].to_numpy(dtype=float)
    bins = _bin_values(vals, _numpy.asarray(breaks, dtype=float), include_lowest)
    if _shared._memory_limit():
        # the rows made below, at most a row a run of one bin: measured 460 bytes a row at 1M to 3M, of
        # which 148 (the values and their intervals) are held here
        n_rows = int(((bins >= 0) & (_numpy.r_[-1, bins[:-1]] != bins)).sum())
        _shared._check_memory("gpartition", n_rows, 315, "intervals")
    rows: list[list] = []
    for chrom, start, end, b in zip(df["chrom"].astype(str), df["start"].to_numpy(),
                                    df["end"].to_numpy(), bins, strict=True):
        if b < 0:
            continue
        if rows and rows[-1][3] == b + 1 and rows[-1][0] == chrom and rows[-1][2] == start:
            rows[-1][2] = int(end)
        else:
            rows.append([chrom, int(start), int(end), int(b) + 1])
    if not rows:
        return None
    return _pandas.DataFrame(rows, columns=["chrom", "start", "end", "bin"])


def gsample(
    expr: str, n: int, intervals: pd.DataFrame | str | None = None, iterator: Iterator | str = None,
    band: tuple[int, int] | None = None,
) -> np.ndarray:
    """
    Sample values from a track expression using reservoir sampling.

    Randomly samples *n* values from the track expression over the given
    intervals.  The sampling is performed in a single streaming pass using a
    reservoir sampler, so it is memory-efficient regardless of the number of
    genomic positions scanned.

    Parameters
    ----------
    expr : str
        Track expression.
    n : int
        Number of samples to draw.
    intervals : DataFrame, optional
        Genomic scope.  If ``None``, the whole genome: every chromosome pair
        when the iterator is 2D (a 2D track in *expr*, or a 2D iterator), as in
        R, ``gintervals_all()`` otherwise.
    iterator : int or str, optional
        Iterator policy for binning the intervals.
    band : tuple of (int, int), optional
        Diagonal band ``(d1, d2)`` for a 2D scope, as in :func:`gextract`.
        With 1D intervals it raises ``ValueError``; R misha ignores it.

    Returns
    -------
    numpy.ndarray
        1-D array of sampled values (float64), NaN included.  Length may be
        less than *n* if the iterator gives fewer values. Over a 2D scope the values are
        those :func:`gextract` gives, sampled with numpy's random generator.

    Raises
    ------
    ValueError
        If *n* < 1.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> samples = pm.gsample("dense_track", 100)
    >>> len(samples)
    100
    >>> samples = pm.gsample("dense_track", 50,
    ...                      pm.gintervals(1, 0, 10000))
    >>> len(samples)
    50

    See Also
    --------
    gextract, gsummary, gquantiles
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _checkroot()

    if intervals is None:
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d
        intervals = _whole_genome_2d() if _expr_is_2d(expr, iterator) else gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)
    intervals = _check_empty_scope_iterator([expr], intervals, iterator, _caller_namespace)

    _shared._check_bin_size(iterator)

    # pm_sample has no virtual tracks; sample gextract's values instead
    if _is_2d_intervals(intervals) or (band is None and _find_vtracks_in_expr(expr)):
        if int(n) < 1:
            raise ValueError("n must be at least 1")
        from .extract import gextract
        if (not _is_2d_intervals(intervals) and len(intervals) > 1
                and (iterator is None or isinstance(iterator, (int, float, _numpy.integer, _numpy.floating)))):
            intervals = _canonic_scope(intervals)   # as pm_sample merges the scope
        with _no_max_data_size():   # the values of every iterator interval; the samples are limited below
            res = gextract(expr, intervals, iterator=iterator, band=band, colnames=["_v"])
        # NaN values are sampled too, as R
        vals = _numpy.array([], dtype=_numpy.float64) if res is None else res["_v"].to_numpy(dtype=_numpy.float64)
        if len(vals) > int(n):
            vals = _numpy.random.choice(vals, size=int(n), replace=False)
        _check_result_size(len(vals))   # the samples, as R limits them
        return vals
    if band is not None:
        raise ValueError("band parameter is only supported with 2D intervals")
    if not (iterator is None or (isinstance(iterator, (int, float, _numpy.integer, _numpy.floating))
                                 and not isinstance(iterator, (bool, _numpy.bool_)))):
        # a track or intervals set name, or intervals: what pm_sample iterates
        intervals, iterator, _ = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)

    result = _pymisha.pm_sample(
        expr,
        int(n),
        _df2pymisha(intervals),
        iterator,
        CONFIG,
    )

    if result is None:
        return _numpy.array([], dtype=_numpy.float64)
    _check_result_size(len(result))     # the samples, as R limits them
    return _numpy.asarray(result)


def gcor(
    *exprs: str,
    intervals: pd.DataFrame | str | None = None,
    iterator: Iterator | str = None,
    band: tuple[int, int] | None = None,
    method: str = "pearson",
    details: bool = False,
    names: str | list[str] | None = None,
    device: Any = None,
) -> np.ndarray | pd.DataFrame | None:
    """
    Compute correlation between pairs of track expressions.

    Calculates correlation in a single streaming pass over the data, making
    it memory-efficient for genome-wide computations.  Supports multitasking
    via chromosome partitioning when enabled.

    Parameters
    ----------
    *exprs : str
        An even number of track expressions.  Each consecutive pair (expr1,
        expr2) defines one correlation to compute.
    intervals : DataFrame, optional
        Genomic scope.  If ``None``, the whole genome: every chromosome pair
        when the iterator is 2D (a 2D track in the expressions, or a 2D
        iterator), as in R, ``gintervals_all()`` otherwise.
    iterator : int or str, optional
        Iterator policy.
    band : tuple of (int, int), optional
        Diagonal band ``(d1, d2)`` for a 2D scope, as in :func:`gextract`.
        With 1D intervals it raises ``ValueError``; R misha ignores it.
    method : {"pearson", "spearman", "spearman.exact"}, default "pearson"
        Correlation method. ``"pearson"`` computes Pearson correlation in a
        streaming pass. ``"spearman"`` computes an approximate, memory-bounded
        Spearman correlation using reservoir sampling. ``"spearman.exact"``
        computes exact Spearman correlation with average-rank ties (requires
        O(n) memory in number of non-NaN bins).
    details : bool, default False
        If ``True``, return a DataFrame with full statistics (cor, cov,
        mean1, mean2, sd1, sd2, n, n.na) for Pearson, or (n, n.na, cor) for
        Spearman methods, instead of just correlation values.
    names : str or list of str, optional
        Names for each correlation pair.  If ``None``, names are generated
        as ``"expr1~expr2"``.
    device : str or torch.device, optional
        Compute the values and the statistics with torch on this device (``"cuda"``,
        ``"cpu"``), as ``gextract(..., device=)`` does. Sums are taken in another order
        than on the CPU, so the statistics agree within float64 rounding. ``"spearman"``
        ranks all the values, as ``"spearman.exact"`` does, whatever their number (the
        values are held on the device; ranking takes about 40 bytes per pair at its peak,
        measured with torch on the CPU); ``"spearman.exact"`` raises the CPU's error past
        ``CONFIG['max_data_size']`` pairs. ``band`` raises ``ValueError``. With virtual
        tracks too, each pair has its own iterator and overlapping scope intervals are
        merged, as for expressions without them. The expressions cannot use variables of
        the caller, which the CPU path reads (``UnsafeExpressionError``). Default None:
        the CPU path.

    Returns
    -------
    numpy.ndarray or DataFrame
        If ``details=False``: 1-D array of correlation values, one per pair.
        If ``details=True``: DataFrame with rows per pair and columns for
        all statistics.

    Raises
    ------
    ValueError
        If an odd number of expressions is provided.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gcor("dense_track", "sparse_track",
    ...         intervals=pm.gintervals(1, 0, 10000), iterator=1000)  # doctest: +SKIP
    array([...])
    >>> pm.gcor("dense_track", "sparse_track",
    ...         intervals=pm.gintervals(1, 0, 10000), iterator=1000,
    ...         details=True)  # doctest: +SKIP
              cor       cov     mean1  ...
    0  ...
    >>> pm.gcor("dense_track", "sparse_track",
    ...         intervals=pm.gintervals(1, 0, 10000), iterator=1000,
    ...         method="spearman")  # doctest: +SKIP
    array([...])
    >>> pm.gcor("dense_track", "sparse_track",
    ...         intervals=pm.gintervals(1, 0, 10000), iterator=1000,
    ...         method="spearman.exact", details=True)  # doctest: +SKIP
              n  n.na       cor
    0  ...

    See Also
    --------
    gsummary, gextract
    """
    _vt_edits.refuse_rows(*exprs)    # a row table is applied by gextract only

    _checkroot()
    if isinstance(names, str):
        names = [names]

    expr_list = list(exprs)
    if len(expr_list) < 2:
        raise ValueError("gcor requires at least two track expressions")
    if len(expr_list) % 2 != 0:
        raise ValueError("gcor requires an even number of track expressions (pairs)")

    from .tracks import _check_computed_tracks

    _check_computed_tracks(expr_list)

    if method not in {"pearson", "spearman", "spearman.exact"}:
        raise ValueError("method must be one of: 'pearson', 'spearman', 'spearman.exact'")

    from .tracks import _memo_track_dims

    result: list[dict[str, float]] | None
    with _memo_track_dims():
        # an empty scope: R's errors of the scan of each pair, which sees no variable of the caller
        for i in range(0, len(expr_list), 2):
            intervals = _check_empty_scope_iterator(expr_list[i:i + 2], intervals, iterator, {})
        empty = isinstance(intervals, _pandas.DataFrame) and len(intervals) == 0
        if empty and iterator is None:
            for i in range(0, len(expr_list), 2):
                _check_cor_pair_iterator(expr_list[i], expr_list[i + 1])
    if empty:
        result = _cor_stats([(_numpy.array([]), _numpy.array([]))] * (len(expr_list) // 2), method)
    elif device is not None:
        if band is not None:
            raise ValueError("gcor(device=...) does not support band")
        from . import _gpu_funcs

        result = _gpu_funcs.cor(expr_list, method, intervals, iterator, device, {})
    else:
        if intervals is None:
            from .expr import _expr_is_2d
            from .intervals import _whole_genome_2d
            intervals = _whole_genome_2d() if _expr_is_2d(expr_list, iterator) else gintervals_all()

        intervals = _maybe_load_intervals_set(intervals)

        if _is_2d_intervals(intervals):
            result = _gcor_2d(expr_list, intervals, iterator, band, method)
        elif band is not None:
            raise ValueError("band parameter is only supported with 2D intervals")
        elif any(_find_vtracks_in_expr(e) for e in expr_list):
            # pm_cor has no virtual tracks; the gextract-based computation does
            intervals, iterator, _ = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)
            if iterator != -1 and len(intervals) > 1:
                intervals = _canonic_scope(intervals)  # as pm_cor merges the scope
            result = _gcor_pairs(expr_list, intervals, iterator, method)
        else:
            # A track or interval-set name as the iterator, as R accepts it
            intervals, iterator, _ = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)
            if iterator is None:
                for i in range(0, len(expr_list), 2):
                    _check_cor_pair_iterator(expr_list[i], expr_list[i + 1])
            # pm_cor's scan sees no variable of the caller, as R's gcor
            result = _pymisha.pm_cor(
                expr_list,
                _df2pymisha(intervals),
                iterator,
                method,
                CONFIG,
            )

    if result is None:
        return None

    num_pairs = len(expr_list) // 2

    # Generate pair names
    if names is None:
        names = [f"{expr_list[i * 2]}~{expr_list[i * 2 + 1]}" for i in range(num_pairs)]

    if details:
        rows = []
        for _i, d in enumerate(result):
            if method == "pearson":
                rows.append(
                    {
                        "cor": d["cor"],
                        "cov": d["cov"],
                        "mean1": d["mean1"],
                        "mean2": d["mean2"],
                        "sd1": d["sd1"],
                        "sd2": d["sd2"],
                        "n": d["n"],
                        "n.na": d["n.na"],
                    }
                )
            else:
                rows.append(
                    {
                        "n": d["n"],
                        "n.na": d["n.na"],
                        "cor": d["cor"],
                    }
                )
        return _pandas.DataFrame(rows, index=names)

    return _numpy.array([d["cor"] for d in result])


def _gcor_2d(
    expr_list: list[str],
    intervals: pd.DataFrame,
    iterator: Any,
    band: tuple[int, int] | None,
    method: str,
) -> list[dict[str, float]] | None:
    """gcor over a 2D scope, as R's gtrackcor computes it over its 2D iterator.

    Every pair reads the cells :func:`gextract` gives for all the expressions;
    a cell counts in ``n``, and in the statistics when both values are not NaN.
    Pearson as R's CorSummary; Spearman as R's exact one, the average rank of
    ties, for both "spearman" and "spearman.exact" (R samples the values for
    "spearman" when there are more than it holds, and then estimates ranks).
    """
    from .extract import gextract

    cols = [f"_e{i}" for i in range(len(expr_list))]
    # no variable: R's gcor evaluates the expressions without the caller's variables
    res = gextract(expr_list, intervals, iterator=iterator, band=band, colnames=cols, vars={})
    if res is None:
        return None
    values = [(res[cols[i]].to_numpy(dtype=_numpy.float64), res[cols[i + 1]].to_numpy(dtype=_numpy.float64))
              for i in range(0, len(cols), 2)]
    return _cor_stats(values, method)


def _check_cor_pair_iterator(e1: str, e2: str) -> None:
    """R's error for a gcor pair, without an iterator, whose two expressions cannot share an
    implicit iterator: tracks of different formats or bin sizes (raised by _implicit_iterator),
    or more than one Sparse (or Array) track."""
    from .extract import _implicit_iterator
    from .tracks import _track_core_info

    it = _implicit_iterator([e1, e2])
    if not isinstance(it, str):
        return
    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())
    sources: set[str] = set()
    for e in (e1, e2):
        _, tracks, vtracks, _ = _parse_expr_vars(e, track_names, vtrack_names)
        sources.update(tracks)
        sources.update(src for vt in vtracks
                       if isinstance(src := (_shared._VTRACKS.get(vt) or {}).get("src"), str) and src in track_names)
    if len(sources) > 1:
        kind = _track_core_info(it, brief=True).get("type", "sparse")
        raise _pymisha.error(
            f"Cannot implicitly determine iterator policy: track expressions contain more than one {kind} track.")


def _gcor_pairs(
    expr_list: list[str],
    intervals: pd.DataFrame,
    iterator: Any,
    method: str,
) -> list[dict[str, float]]:
    """gcor over a 1D scope from the values :func:`gextract` gives, as pm_cor's
    CorPairScanners: each pair has its own iterator, over both expressions."""
    from .extract import gextract

    values = []
    for i in range(0, len(expr_list), 2):
        e1, e2 = expr_list[i], expr_list[i + 1]
        if iterator is None:
            _check_cor_pair_iterator(e1, e2)
        with _no_max_data_size():   # the values; only "spearman.exact" keeps them, as pm_cor
            # no variable: R's gcor evaluates the expressions without the caller's variables
            res = gextract([e1, e2], intervals, iterator=iterator, colnames=["_x", "_y"], progress=False, vars={})
        x = _numpy.array([]) if res is None else res["_x"].to_numpy(dtype=_numpy.float64)
        y = _numpy.array([]) if res is None else res["_y"].to_numpy(dtype=_numpy.float64)
        if method == "spearman.exact":
            _check_result_size(int((~_numpy.isnan(x) & ~_numpy.isnan(y)).sum()))
        values.append((x, y))
    return _cor_stats(values, method)


def _cor_stats(values: list[tuple[np.ndarray, np.ndarray]], method: str) -> list[dict[str, float]]:
    """The gcor statistics of each pair of value arrays: a value pair counts in ``n``, and
    in the statistics when both values are not NaN. Pearson as R's CorSummary; Spearman
    as R's exact one, the average rank of ties."""

    def _ranks(v: np.ndarray) -> np.ndarray:
        order = _numpy.argsort(v, kind="stable")
        sv = v[order]
        ranks = _numpy.empty(len(v), dtype=_numpy.float64)
        i = 0
        while i < len(v):
            j = i
            while j < len(v) and sv[j] == sv[i]:
                j += 1
            ranks[order[i:j]] = (i + 1 + j) / 2.0
            i = j
        return ranks

    def _sq_dev(d: np.ndarray, e: np.ndarray, n: float) -> float:
        # sum((d - mean(d)) * (e - mean(e)))
        return float((d * e).sum() - d.sum() * e.sum() / n)

    out: list[dict[str, float]] = []
    for x, y in values:
        ok = ~_numpy.isnan(x) & ~_numpy.isnan(y)
        nb = float(len(x))
        x, y = x[ok], y[ok]
        nn = float(len(x))
        d: dict[str, float] = {"n": nb, "n.na": nb - nn}
        if method != "pearson":
            d["cor"] = _numpy.nan
            if nn >= 2:
                # two passes (means first), as R's pearson_from_values
                rx, ry = _ranks(x), _ranks(y)
                rx, ry = rx - rx.mean(), ry - ry.mean()
                sxx, syy = float((rx * rx).sum()), float((ry * ry).sum())
                if sxx > 0 and syy > 0:
                    d["cor"] = float((rx * ry).sum()) / (_numpy.sqrt(sxx) * _numpy.sqrt(syy))
            out.append(d)
            continue
        d.update({"mean1": _numpy.nan, "mean2": _numpy.nan, "sd1": _numpy.nan, "sd2": _numpy.nan,
                  "cov": _numpy.nan, "cor": _numpy.nan})
        if nn > 0:
            d["mean1"], d["mean2"] = x.sum() / nn, y.sum() / nn
            if nn >= 2:
                # shifted by the first pair, as R's CorSummary: unshifted sums of squares
                # cancel when the variance is small relative to mean^2
                with _numpy.errstate(invalid="ignore"):
                    dx, dy = x - x[0], y - y[0]
                    sxx, syy, sxy = _sq_dev(dx, dx, nn), _sq_dev(dy, dy, nn), _sq_dev(dx, dy, nn)
                # rounding can leave a tiny negative sum of squared deviations; NaN (Inf values) is kept
                sd1 = _numpy.sqrt((0.0 if sxx < 0 else sxx) / (nn - 1))
                sd2 = _numpy.sqrt((0.0 if syy < 0 else syy) / (nn - 1))
                cov = sxy / (nn - 1)
                d["sd1"], d["sd2"], d["cov"] = sd1, sd2, cov
                if sd1 > 0 and sd2 > 0:
                    d["cor"] = cov / (sd1 * sd2)
        out.append(d)
    return out


# ---------------------------------------------------------------------------
# gbins_summary / gbins_quantiles
# ---------------------------------------------------------------------------


def _parse_bin_args(args: tuple[str | np.ndarray | list[float], ...]) -> tuple[list[str], list[np.ndarray]]:
    """Parse variadic (bin_expr, breaks, ...) pairs.

    Returns (bin_exprs, breaks_list) with validated breaks.
    """
    if len(args) < 2 or len(args) % 2 != 0:
        raise ValueError("Binning arguments must be pairs of (expression, breaks)")

    bin_exprs = []
    breaks_list = []
    for i in range(0, len(args), 2):
        expr = args[i]
        if not isinstance(expr, str):
            raise TypeError(f"Bin expression at position {i} must be a string")
        brk = _numpy.asarray(args[i + 1], dtype=float)
        if brk.ndim != 1:
            raise ValueError(f"Breaks at position {i + 1} must be 1D")
        _check_breaks(brk)
        bin_exprs.append(expr)
        breaks_list.append(brk)
    return bin_exprs, breaks_list


def _gbins_iterator(exprs: list[str], intervals: Any, iterator: Any) -> Any:
    """The iterator of gbins_summary and gbins_quantiles, which read every expression over the
    same iterator intervals: for iterator=None and a 1D scope, the implicit iterator of all the
    expressions together, with its errors (tracks of different formats or bin sizes), as R's
    scan of them."""
    if iterator is not None or _is_2d_intervals(intervals):
        return iterator
    from .expr import _expr_is_2d
    from .extract import _implicit_iterator

    if _expr_is_2d(exprs, None):
        return iterator
    # R's scan of several expressions takes a vtrack as its source track: tracks of different
    # formats or bin sizes among them are an error
    from .expr import _parse_expr_vars
    from .tracks import gtrack_exists

    names: set[str] = set()
    any_vtrack = False
    for e in exprs:
        _, trks, vts, _ = _parse_expr_vars(str(e), _shared._track_names_set(), set(_shared._VTRACKS))
        names.update(trks)
        for vt in vts:
            any_vtrack = True
            src = (_shared._VTRACKS.get(vt) or {}).get("src")
            if isinstance(src, str) and gtrack_exists(src):
                names.add(src)
    if any_vtrack and len(names) > 1:
        _pymisha.pm_implicit_iterator(sorted(names), None)
    it = _implicit_iterator(exprs)
    return iterator if it is None else it


def _group_by_bin(flat_idx: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The rows of each bin together, for *flat_idx* (the bin of each row) and *counts* (the rows of
    each bin): the order that puts the rows by bin, each bin's rows in their order, the bins that
    have rows, and where each one's rows start and end in that order. A stable sort of the bins,
    which numpy does in linear time on integers of 8 or 16 bits."""
    key = flat_idx
    if len(counts) <= 1 << 8:
        key = flat_idx.astype(_numpy.uint8)
    elif len(counts) <= 1 << 16:
        key = flat_idx.astype(_numpy.uint16)
    order = _numpy.argsort(key, kind="stable")
    bins = _numpy.flatnonzero(counts)
    ends = _numpy.cumsum(counts)[bins]
    return order, bins, ends - counts[bins], ends


def _assign_bins(values: np.ndarray, breaks: np.ndarray, include_lowest: bool) -> np.ndarray:
    """Assign values to bins defined by breaks.

    Bins are (breaks[i], breaks[i+1]] (right-closed).
    With include_lowest the first bin becomes [breaks[0], breaks[1]].

    Returns array of bin indices (0-based), -1 for values outside all bins.
    """
    return _bin_values(values, breaks, include_lowest)


def _compute_summary_stats(values: np.ndarray) -> np.ndarray:
    """Compute the 7 summary stats for an array of values.

    Returns [total, nan_count, min, max, sum, mean, stddev].
    """
    total = float(len(values))
    if total == 0:
        return _numpy.array([0.0, 0.0, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan])

    nan_mask = _numpy.isnan(values)
    nan_count = float(_numpy.count_nonzero(nan_mask))
    valid = values[~nan_mask]
    n_valid = len(valid)

    if n_valid == 0:
        return _numpy.array([total, nan_count, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan])

    min_val = float(_numpy.min(valid))
    max_val = float(_numpy.max(valid))
    sum_val = float(_numpy.sum(valid))
    mean_val = sum_val / n_valid
    std_val = float(_numpy.std(valid, ddof=1)) if n_valid > 1 else _numpy.nan

    return _numpy.array([total, nan_count, min_val, max_val, sum_val, mean_val, std_val])


def gbins_summary(
    *args: str | np.ndarray | list[float],
    expr: str | None = None,
    intervals: pd.DataFrame | str | None = None,
    include_lowest: bool = False,
    iterator: Iterator | str = None,
    band: tuple[float, float] | None = None,
    **kwargs: Any,
) -> np.ndarray:
    """Compute summary statistics per bin.

    Parameters
    ----------
    *args : pairs of (bin_expr, breaks)
        Alternating track expressions and bin break vectors.
    expr : str, optional
        Track expression to summarize.  If None the first bin expression is
        used.
    intervals : DataFrame, optional
        Genomic scope.  Defaults to all intervals.
    include_lowest : bool
        Include the left edge of the first bin.
    iterator : int or str, optional
        Track expression iterator.
    band : tuple of (float, float), optional
        Diagonal band ``(d1, d2)`` for 2D interval filtering.
        With 1D intervals it raises ``ValueError``; R misha ignores it.

    Returns
    -------
    ndarray
        Shape ``(*n_bins, 7)`` where the last axis holds:
        [Total intervals, NaN intervals, Min, Max, Sum, Mean, Std dev].

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gbins_summary("dense_track", [0, 0.2, 0.4, 2], expr="sparse_track",
    ...                  intervals=pm.gintervals(1), iterator="dense_track")  # doctest: +SKIP

    See Also
    --------
    gsummary, gintervals_summary, gdist
    """
    _vt_edits.refuse_rows(*args, expr)    # a row table is applied by gextract only

    _check_kwargs("gbins_summary", kwargs, ())
    intervals = _check_scope_arg(intervals)
    _checkroot()
    _check_flag(include_lowest, "include_lowest")
    _shared._check_bin_size(iterator)

    bin_exprs, breaks_list = _parse_bin_args(args)

    if expr is None:
        expr = bin_exprs[0]

    if intervals is None:
        # R's .misha$ALLGENOME: the 2D genome when the iterator is 2D
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d
        intervals = _whole_genome_2d() if _expr_is_2d([*bin_exprs, expr], iterator) else gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)
    if not _is_2d_intervals(intervals) and len(intervals) > 1:
        intervals = _canonic_scope(intervals)  # as the C++ scan merges the scope

    n_bins = [len(b) - 1 for b in breaks_list]
    all_exprs = list(dict.fromkeys(list(bin_exprs) + [expr]))
    # an empty scope: R's errors of its scan of all the expressions together
    intervals = _check_empty_scope_iterator(all_exprs, intervals, iterator, _caller_namespace)
    iterator = _gbins_iterator(all_exprs, intervals, iterator)
    _check_result_size(int(_numpy.prod(n_bins)), reached=False)   # the bins, as R
    expr_cache = {}
    with _no_max_data_size():   # the values of each iterator interval, not the result
        for e in all_exprs:
            expr_cache[e] = _extract_values_direct(e, intervals, iterator=iterator, band=band)

    if len(expr_cache[all_exprs[0]]) == 0:
        result = _numpy.full(n_bins + [7], _numpy.nan)
        result[..., :2] = 0.0   # no interval in any bin, as R
        return result

    # Assign bin indices for each dimension
    bin_idx_arrays = []
    for be, brk in zip(bin_exprs, breaks_list, strict=False):
        idx = _assign_bins(expr_cache[be], brk, include_lowest)
        bin_idx_arrays.append(idx)

    expr_values = expr_cache[expr]

    # Build valid mask: must be in-range for all bin dimensions
    valid = _numpy.ones(len(expr_values), dtype=bool)
    for idx_arr in bin_idx_arrays:
        valid &= idx_arr >= 0

    total_flat_bins = 1
    for nb in n_bins:
        total_flat_bins *= nb

    # Flat multi-dimensional index
    result = _numpy.full(n_bins + [7], _numpy.nan)

    if not _numpy.any(valid):
        # Set total/nan counts to 0 for empty result
        result[..., 0] = 0.0
        result[..., 1] = 0.0
        return result

    # Default empty-bin stats: zero counts, NaN moments.
    result[..., 0] = 0.0
    result[..., 1] = 0.0

    valid_bin_idx = [idx[valid].astype(_numpy.int64, copy=False) for idx in bin_idx_arrays]
    flat_idx = _numpy.ravel_multi_index(valid_bin_idx, n_bins)
    vals = expr_values[valid]

    # Vectorized per-bin summary stats
    result_flat = result.reshape(-1, 7)
    nan_mask = _numpy.isnan(vals)

    # Total intervals per bin (all values, including NaN)
    total_per_bin = _numpy.bincount(flat_idx, minlength=total_flat_bins)
    result_flat[:, 0] = total_per_bin.astype(float)

    # NaN intervals per bin
    nan_per_bin = _numpy.bincount(flat_idx, weights=nan_mask.astype(float), minlength=total_flat_bins)
    result_flat[:, 1] = nan_per_bin

    # For min/max/sum/mean/std, work only with non-NaN values
    has_valid = total_per_bin > nan_per_bin
    if _numpy.any(~nan_mask):
        valid_vals_mask = ~nan_mask
        flat_valid = flat_idx[valid_vals_mask]
        vals_valid = vals[valid_vals_mask]

        valid_count = _numpy.bincount(flat_valid, minlength=total_flat_bins)

        # The values of each bin together, in their order
        sort_order, unique_bins, starts, ends = _group_by_bin(flat_valid, valid_count)
        vals_sorted = vals_valid[sort_order]
        del sort_order

        # Sum per bin (vectorized)
        sum_per_bin = _numpy.bincount(flat_valid, weights=vals_valid, minlength=total_flat_bins)

        # Mean per bin
        mean_per_bin = _numpy.full(total_flat_bins, _numpy.nan)
        mean_per_bin[has_valid] = sum_per_bin[has_valid] / valid_count[has_valid]

        # Min/max per bin (requires sorted iteration, but vectorized where possible)
        min_per_bin = _numpy.full(total_flat_bins, _numpy.nan)
        max_per_bin = _numpy.full(total_flat_bins, _numpy.nan)

        for ub, s, e in zip(unique_bins, starts, ends, strict=False):
            chunk = vals_sorted[s:e]
            min_per_bin[ub] = chunk[0] if len(chunk) == 1 else _numpy.min(chunk)
            max_per_bin[ub] = chunk[-1] if len(chunk) == 1 else _numpy.max(chunk)

        result_flat[:, 2] = min_per_bin
        result_flat[:, 3] = max_per_bin
        result_flat[:, 4] = _numpy.where(has_valid, sum_per_bin, _numpy.nan)
        result_flat[:, 5] = mean_per_bin

        # Std dev per bin: use sum of squared deviations
        std_per_bin = _numpy.full(total_flat_bins, _numpy.nan)
        has_multiple = valid_count > 1
        if _numpy.any(has_multiple):
            # Compute sum of (x - mean)^2 per bin
            # an infinite value gives inf - inf = NaN, so a NaN standard deviation as R's sd()
            with _numpy.errstate(invalid="ignore"):
                deviations = vals_valid - mean_per_bin[flat_valid]
            sq_dev_per_bin = _numpy.bincount(flat_valid, weights=deviations**2, minlength=total_flat_bins)
            std_per_bin[has_multiple] = _numpy.sqrt(sq_dev_per_bin[has_multiple] / (valid_count[has_multiple] - 1))
        result_flat[:, 6] = std_per_bin

    return result


def gbins_quantiles(
    *args: str | np.ndarray | list[float],
    expr: str | None = None,
    percentiles: float | list[float] | np.ndarray = 0.5,
    intervals: pd.DataFrame | str | None = None,
    include_lowest: bool = False,
    iterator: Iterator | str = None,
    band: tuple[float, float] | None = None,
    **kwargs: Any,
) -> np.ndarray:
    """Compute quantiles per bin.

    Parameters
    ----------
    *args : pairs of (bin_expr, breaks)
        Alternating track expressions and bin break vectors.
    expr : str, optional
        Track expression to compute quantiles for.  If None the first bin
        expression is used.
    percentiles : float or array-like
        Percentile(s) in [0, 1].
    intervals : DataFrame, optional
        Genomic scope.  Defaults to all intervals.
    include_lowest : bool
        Include the left edge of the first bin.
    iterator : int or str, optional
        Track expression iterator.
    band : tuple of (float, float), optional
        Diagonal band ``(d1, d2)`` for 2D interval filtering.
        With 1D intervals it raises ``ValueError``; R misha ignores it.

    Returns
    -------
    ndarray
        Shape ``(*n_bins, n_percentiles)``.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gbins_quantiles("dense_track", [0, 0.2, 0.4, 2],
    ...                    expr="sparse_track", percentiles=[0.2, 0.5],
    ...                    intervals=pm.gintervals(1), iterator="dense_track")  # doctest: +SKIP

    See Also
    --------
    gquantiles, gintervals_quantiles, gdist
    """
    _vt_edits.refuse_rows(*args, expr)    # a row table is applied by gextract only

    _check_kwargs("gbins_quantiles", kwargs, ())
    intervals = _check_scope_arg(intervals)
    _checkroot()
    _check_flag(include_lowest, "include_lowest")
    _shared._check_bin_size(iterator)

    bin_exprs, breaks_list = _parse_bin_args(args)

    if expr is None:
        expr = bin_exprs[0]

    pct = _percentiles_arg(percentiles)

    if intervals is None:
        # R's .misha$ALLGENOME: the 2D genome when the iterator is 2D
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d
        intervals = _whole_genome_2d() if _expr_is_2d([*bin_exprs, expr], iterator) else gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)
    if not _is_2d_intervals(intervals) and len(intervals) > 1:
        intervals = _canonic_scope(intervals)  # as the C++ scan merges the scope

    n_bins = [len(b) - 1 for b in breaks_list]
    all_exprs = list(dict.fromkeys(list(bin_exprs) + [expr]))
    # an empty scope: R's errors of its scan of all the expressions together
    intervals = _check_empty_scope_iterator(all_exprs, intervals, iterator, _caller_namespace)
    iterator = _gbins_iterator(all_exprs, intervals, iterator)
    _check_result_size(int(_numpy.prod(n_bins)), reached=False)   # the bins, as R
    expr_cache = {}
    with _no_max_data_size():   # the values of each iterator interval, not the result
        for e in all_exprs:
            expr_cache[e] = _extract_values_direct(e, intervals, iterator=iterator, band=band)

    if len(expr_cache[all_exprs[0]]) == 0:
        return _numpy.full(n_bins + [len(pct)], _numpy.nan)

    bin_idx_arrays = []
    for be, brk in zip(bin_exprs, breaks_list, strict=False):
        idx = _assign_bins(expr_cache[be], brk, include_lowest)
        bin_idx_arrays.append(idx)

    expr_values = expr_cache[expr]

    valid = _numpy.ones(len(expr_values), dtype=bool)
    for idx_arr in bin_idx_arrays:
        valid &= idx_arr >= 0

    result = _numpy.full(n_bins + [len(pct)], _numpy.nan)

    if not _numpy.any(valid):
        return result

    # Sort-based grouping: sort by flat bin index, then iterate unique bins
    valid_bin_idx = [idx[valid].astype(_numpy.int64, copy=False) for idx in bin_idx_arrays]
    flat_idx = _numpy.ravel_multi_index(valid_bin_idx, n_bins)
    vals = expr_values[valid]

    # Filter out NaN expression values
    non_nan = ~_numpy.isnan(vals)
    flat_idx_nn = flat_idx[non_nan]
    vals_nn = vals[non_nan]

    if len(vals_nn) == 0:
        return result

    # R keeps the values of each bin, up to CONFIG['max_data_size'] of them, and fails when
    # all the bins keep more
    limit = _config_limit("max_data_size")
    counts = _numpy.bincount(flat_idx_nn, minlength=int(_numpy.prod(n_bins)))
    if int(_numpy.minimum(counts, limit).sum()) > limit:
        raise _pymisha.error("Memory limit was reached. To reduce memory usage you can lower down the number of "
                             "bins.\nNote: the memory limit is controlled via CONFIG['max_data_size'].")

    sort_order, unique_bins, starts, ends = _group_by_bin(flat_idx_nn, counts)
    vals_sorted = vals_nn[sort_order]
    del sort_order

    result_flat = result.reshape(-1, len(pct))
    for ub, s, e in zip(unique_bins, starts, ends, strict=False):
        result_flat[int(ub)] = _quantiles_of_values(vals_sorted[s:e], pct)

    return _positive_zero(result)
