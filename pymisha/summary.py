"""Summary, quantile, and distribution APIs."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from typing import Any

import numpy as np
import pandas as pd

from . import _shared
from ._log import get_logger
from ._safe_eval import UnsafeExpressionError, compile_safe_expression
from ._shared import (
    CONFIG,
    _check_breaks,
    _check_breaks_na,
    _check_flag,
    _checkroot,
    _chunk_slices,
    _config_limit,
    _df2pymisha,
    _numpy,
    _pandas,
    _preprocess_intervals_iterator,
    _progress_context,
    _pymisha,
    _pymisha2df,
    _refuse_unsupported_2d_iterator,
    _track_names_set,
)
from ._types import Iterator
from .expr import _caller_namespace, _expr_safe_name, _find_vtracks_in_expr, _parse_expr_vars, _resolve_user_vars
from .extract import _is_2d_intervals, _maybe_load_2d_intervals_set, _maybe_load_intervals_set, gextract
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
        from .extract import _check_dense_bin_sizes, _default_vtrack_iterator

        track_names = _track_names_set()
        vtrack_names = set(_shared._VTRACKS)
        if any(_parse_expr_vars(e, track_names, vtrack_names)[1] for e in exprs):
            _check_dense_bin_sizes(exprs, list(vtracks))
        else:
            intervals, iterator = _default_vtrack_iterator(intervals, iterator, exprs, list(vtracks))
    return intervals, iterator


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
    band : optional
        Track expression band (not yet supported).
    dataframe : bool, default False
        If True, return a DataFrame instead of an N-dimensional array.
    names : str or list of str, optional
        Column names for the expressions in the returned DataFrame
        (only relevant when dataframe=True).
    vars : dict, optional
        Explicit variable bindings for the expression.

    Returns
    -------
    ndarray or DataFrame
        If dataframe=False: N-dimensional array where N is the number of
        expr-breaks pairs. The shape is (n_bins_1, n_bins_2, ..., n_bins_N).
        If dataframe=True: DataFrame with columns for each track expression
        (bin labels) and an 'n' column with counts.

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
    # Parse arguments: (expr1, breaks1, expr2, breaks2, ...)
    if len(args) < 2:
        raise ValueError("Usage: gdist([expr, breaks]+, intervals=None, include_lowest=False, iterator=None)")

    if len(args) % 2 != 0:
        raise ValueError("gdist requires pairs of (expression, breaks) arguments")

    _checkroot()
    _check_flag(include_lowest, "include_lowest")
    if isinstance(names, str):
        names = [names]

    # Capture caller namespace for user variable resolution
    caller_ns = dict(vars) if vars is not None else _caller_namespace(depth=1)

    if intervals is None:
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
            raise ValueError(f"Unsafe expression '{expr}': {exc}") from exc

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
) -> np.ndarray:
    """Compute distribution from 2D extraction with band filter."""
    counts = _numpy.zeros(n_bins, dtype=_numpy.int64)

    # All the expressions are extracted together, so each iterator interval
    # gives one value per expression.
    value_cols = [f"v{i}" for i in range(len(exprs))]
    result = gextract(list(exprs), intervals, iterator=iterator, band=band, colnames=value_cols,
                      progress=progress, progress_desc=progress_desc)
    if result is None or len(result) == 0:
        return counts

    bin_idx = [
        _bin_values(result[col].to_numpy(dtype=float, copy=False),
                    _numpy.asarray(breaks, dtype=float), include_lowest)
        for col, breaks in zip(value_cols, breaks_list, strict=True)
    ]
    valid = _numpy.logical_and.reduce([idx >= 0 for idx in bin_idx])
    if valid.any():
        flat = _numpy.ravel_multi_index(tuple(idx[valid] for idx in bin_idx), counts.shape)
        counts += _numpy.bincount(flat, minlength=counts.size).reshape(counts.shape)

    return counts


def _bin_values(values: np.ndarray, breaks: np.ndarray, include_lowest: bool) -> np.ndarray:
    """Assign values to bin indices following C++ BinFinder semantics.

    Bins are ``(breaks[i], breaks[i+1]]`` — open on left, closed on right.
    With *include_lowest*, the first bin becomes ``[breaks[0], breaks[1]]``.

    Returns an int32 array of bin indices (0-based).  Out-of-range or NaN
    values receive -1.
    """
    breaks = _numpy.asarray(breaks, dtype=float)
    n_bins = len(breaks) - 1
    # Bins are right-closed (breaks[i], breaks[i+1]] (R BinFinder, right=True):
    # a value exactly equal to a break belongs to the bin *ending* at it, not
    # the one starting at it. searchsorted(side="left")-1 reproduces this;
    # side="right" would assign break-equal values one bin too high (harmless
    # for continuous data, but visible for integer values landing on breaks,
    # e.g. gcis_decay distances vs multiple-of-1000 breaks).
    indices = _numpy.searchsorted(breaks, values, side="left") - 1

    # Exclude values at or below breaks[0] (bins are open on the left)
    indices[values <= breaks[0]] = -1

    if include_lowest:
        # First bin is [breaks[0], breaks[1]]
        indices[values == breaks[0]] = 0

    # Exclude values above breaks[-1]
    indices[values > breaks[-1]] = -1

    # Exclude NaN values
    indices[_numpy.isnan(values)] = -1

    # Clamp any stray indices
    indices[(indices < 0) | (indices >= n_bins)] = -1

    return indices.astype(_numpy.int32)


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
    """Streaming gdist for expressions containing virtual tracks.

    Instead of materializing all expression values and then binning, this
    function extracts values in chunks and accumulates bin counts per chunk.
    This keeps peak memory proportional to chunk_size rather than total
    number of iterated intervals.
    """
    if user_vars is None:
        user_vars = {}

    # Parse all expressions to find physical tracks and vtracks
    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())

    parsed = []
    used_tracks = set()
    used_vtracks = set()

    for e in exprs:
        new_expr, expr_tracks, expr_vtracks, _ = _parse_expr_vars(e, track_names, vtrack_names)
        used_tracks.update(expr_tracks)
        used_vtracks.update(expr_vtracks)
        parsed.append((e, new_expr, expr_tracks, expr_vtracks))

    # Get iterated intervals (physical tracks define the iterator if present)
    if used_tracks:
        if iterator is None and used_vtracks:
            from .extract import _check_dense_bin_sizes

            _check_dense_bin_sizes(exprs, used_vtracks)
        track_exprs = list(used_tracks)
        base_result = _pymisha.pm_extract(track_exprs, _df2pymisha(intervals), iterator, CONFIG)
        base_df = _pymisha2df(base_result)
        if base_df is None or len(base_df) == 0:
            return _numpy.zeros(n_bins, dtype=int)

        track_arrays = {}
        for tname in track_exprs:
            col = tname
            track_arrays[tname] = base_df[col].to_numpy(dtype=float, copy=False)
        iter_df = base_df[["chrom", "start", "end", "intervalID"]]
    else:
        from ._shared import _iterated_intervals
        from .extract import _default_vtrack_iterator

        intervals, iterator = _default_vtrack_iterator(intervals, iterator, exprs, used_vtracks)
        iter_df = _iterated_intervals(intervals, iterator, unlimited=True)
        track_arrays = {}

    if iter_df is None or len(iter_df) == 0:
        return _numpy.zeros(n_bins, dtype=int)

    n_rows = len(iter_df)
    chunk_size = int(CONFIG.get("eval_buf_size", 1000) or 1000)  # type: ignore[call-overload]

    # Compile expressions
    compiled = []
    for orig_expr, expr_eval, expr_tracks, expr_vtracks in parsed:
        allowed_names = {
            "np",
            "numpy",
            "CHROM",
            "START",
            "END",
            *(_expr_safe_name(t) for t in expr_tracks),
            *(_expr_safe_name(vt) for vt in expr_vtracks),
        }
        allowed_names |= set(user_vars.keys())
        try:
            compiled.append(compile_safe_expression(expr_eval, allowed_names))
        except UnsafeExpressionError as exc:
            raise ValueError(f"Unsafe expression '{orig_expr}': {exc}") from exc

    # Accumulate bin counts across chunks
    result = _numpy.zeros(n_bins, dtype=int)
    breaks_arrays = [_numpy.asarray(b, dtype=float) for b in breaks_list]

    chrom_vals = iter_df["chrom"].to_numpy()
    start_vals = iter_df["start"].to_numpy(dtype=int, copy=False)
    end_vals = iter_df["end"].to_numpy(dtype=int, copy=False)

    with _progress_context(progress, total=n_rows, desc=progress_desc or "gdist") as progress_cb:
        for start_idx, end_idx in _chunk_slices(n_rows, chunk_size):
            sl = slice(start_idx, end_idx)

            local_ns = {
                "np": _numpy,
                "numpy": _numpy,
                "CHROM": chrom_vals[sl],
                "START": start_vals[sl],
                "END": end_vals[sl],
            }

            for tname, arr in track_arrays.items():
                local_ns[_expr_safe_name(tname)] = arr[sl]

            if used_vtracks:
                chunk_intervals = iter_df.iloc[start_idx:end_idx][["chrom", "start", "end"]]
                for vt in used_vtracks:
                    local_ns[_expr_safe_name(vt)] = _compute_vtrack_values(vt, chunk_intervals)

            local_ns.update(user_vars)

            # Evaluate each expression and bin
            chunk_indices = []
            for i, code_obj in enumerate(compiled):
                vals = eval(code_obj, {"__builtins__": {}}, local_ns)
                if _numpy.isscalar(vals):
                    vals = _numpy.full(end_idx - start_idx, vals)
                vals = _numpy.asarray(vals, dtype=float)
                chunk_indices.append(_bin_values(vals, breaks_arrays[i], include_lowest))

            # Accumulate valid bin combinations
            chunk_len = end_idx - start_idx
            valid = _numpy.ones(chunk_len, dtype=bool)
            for idx_arr in chunk_indices:
                valid &= idx_arr >= 0

            if valid.any():
                valid_idx = [idx[valid] for idx in chunk_indices]
                if len(exprs) == 1:
                    _numpy.add.at(result, valid_idx[0], 1)
                else:
                    flat = _numpy.ravel_multi_index(valid_idx, result.shape)
                    result += _numpy.bincount(flat, minlength=result.size).reshape(result.shape)

            if progress_cb:
                pct = int(end_idx * 100.0 / n_rows) if n_rows else 100
                progress_cb(end_idx, n_rows, pct)

        if progress_cb:
            progress_cb(n_rows, n_rows, 100)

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


def _gsummary_vtrack_streaming(
    expr: str,
    intervals: pd.DataFrame,
    iterator: Iterator | str = None,
    progress: Any = None,
    progress_desc: str | None = None,
    user_vars: dict[str, Any] | None = None,
) -> pd.Series:
    """Streaming gsummary for expressions containing virtual tracks."""
    if user_vars is None:
        user_vars = {}

    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())

    new_expr, expr_tracks, expr_vtracks, _ = _parse_expr_vars(expr, track_names, vtrack_names)

    # Get iterated intervals
    if expr_tracks:
        if iterator is None and expr_vtracks:
            from .extract import _check_dense_bin_sizes

            _check_dense_bin_sizes([expr], expr_vtracks)
        track_exprs = list(expr_tracks)
        base_result = _pymisha.pm_extract(track_exprs, _df2pymisha(intervals), iterator, CONFIG)
        base_df = _pymisha2df(base_result)
        if base_df is None or len(base_df) == 0:
            return _pandas.Series(
                [0.0, 0.0, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan],
                index=["Total intervals", "NaN intervals", "Min", "Max", "Sum", "Mean", "Std dev"],
            )

        track_arrays = {}
        for tname in track_exprs:
            col = tname
            track_arrays[tname] = base_df[col].to_numpy(dtype=float, copy=False)
        iter_df = base_df[["chrom", "start", "end", "intervalID"]]
    else:
        from ._shared import _iterated_intervals
        from .extract import _default_vtrack_iterator

        intervals, iterator = _default_vtrack_iterator(intervals, iterator, [expr], expr_vtracks)
        iter_df = _iterated_intervals(intervals, iterator, unlimited=True)
        track_arrays = {}

    if iter_df is None or len(iter_df) == 0:
        return _pandas.Series(
            [0.0, 0.0, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan, _numpy.nan],
            index=["Total intervals", "NaN intervals", "Min", "Max", "Sum", "Mean", "Std dev"],
        )

    n_rows = len(iter_df)
    chunk_size = int(CONFIG.get("eval_buf_size", 1000) or 1000)  # type: ignore[call-overload]

    allowed_names = {
        "np",
        "numpy",
        "CHROM",
        "START",
        "END",
        *(_expr_safe_name(t) for t in expr_tracks),
        *(_expr_safe_name(vt) for vt in expr_vtracks),
    }
    allowed_names |= set(user_vars.keys())
    try:
        code_obj = compile_safe_expression(new_expr, allowed_names)
    except UnsafeExpressionError as exc:
        raise ValueError(f"Unsafe expression '{expr}': {exc}") from exc

    # Accumulators
    total_count = 0.0
    nan_count = 0.0
    val_sum = 0.0
    running_mean = 0.0
    running_m2 = 0.0
    valid_count = 0
    val_min = _numpy.inf
    val_max = -_numpy.inf

    chrom_vals = iter_df["chrom"].to_numpy()
    start_vals = iter_df["start"].to_numpy(dtype=int, copy=False)
    end_vals = iter_df["end"].to_numpy(dtype=int, copy=False)

    with _progress_context(progress, total=n_rows, desc=progress_desc or "gsummary") as progress_cb:
        for start_idx, end_idx in _chunk_slices(n_rows, chunk_size):
            sl = slice(start_idx, end_idx)

            local_ns = {
                "np": _numpy,
                "numpy": _numpy,
                "CHROM": chrom_vals[sl],
                "START": start_vals[sl],
                "END": end_vals[sl],
            }

            for tname, arr in track_arrays.items():
                local_ns[_expr_safe_name(tname)] = arr[sl]

            if expr_vtracks:
                chunk_intervals = iter_df.iloc[start_idx:end_idx][["chrom", "start", "end"]]
                for vt in expr_vtracks:
                    local_ns[_expr_safe_name(vt)] = _compute_vtrack_values(vt, chunk_intervals)

            local_ns.update(user_vars)

            vals = eval(code_obj, {"__builtins__": {}}, local_ns)
            if _numpy.isscalar(vals):
                vals = _numpy.full(end_idx - start_idx, vals)
            vals = _numpy.asarray(vals, dtype=float)

            # Update stats
            total_count += vals.size
            nan_mask = _numpy.isnan(vals)
            n_nans = _numpy.count_nonzero(nan_mask)
            nan_count += n_nans

            if n_nans < vals.size:
                valid = vals[~nan_mask]
                val_sum += _numpy.sum(valid)
                val_min = min(val_min, float(_numpy.min(valid)))
                val_max = max(val_max, float(_numpy.max(valid)))

                # Parallel Welford merge: combine chunk stats with global stats.
                chunk_count = int(valid.size)
                chunk_mean = float(_numpy.mean(valid))
                with _numpy.errstate(invalid="ignore"):  # an infinite value: inf - inf, a NaN sd as R
                    chunk_m2 = float(_numpy.sum((valid - chunk_mean) ** 2))
                if valid_count == 0:
                    valid_count = chunk_count
                    running_mean = chunk_mean
                    running_m2 = chunk_m2
                else:
                    total_count_non_nan = valid_count + chunk_count
                    delta = chunk_mean - running_mean
                    running_mean += delta * (chunk_count / total_count_non_nan)
                    running_m2 += chunk_m2 + (delta * delta) * (valid_count * chunk_count / total_count_non_nan)
                    valid_count = total_count_non_nan

            if progress_cb:
                pct = int(end_idx * 100.0 / n_rows) if n_rows else 100
                progress_cb(end_idx, n_rows, pct)

        if progress_cb:
            progress_cb(n_rows, n_rows, 100)

    # Compute final stats
    num_non_nan = total_count - nan_count

    if num_non_nan == 0:
        mean_val = _numpy.nan
        stdev_val = _numpy.nan
        val_min = _numpy.nan
        val_max = _numpy.nan
        val_sum = _numpy.nan
    else:
        mean_val = running_mean
        stdev_val = _numpy.sqrt(running_m2 / (valid_count - 1)) if valid_count > 1 else _numpy.nan

    return _pandas.Series(
        [total_count, nan_count, val_min, val_max, val_sum, mean_val, stdev_val],
        index=["Total intervals", "NaN intervals", "Min", "Max", "Sum", "Mean", "Std dev"],
    )


def _reservoir_merge_chunk(
    samples: np.ndarray,
    sample_size: int,
    stream_count: int,
    chunk_values: np.ndarray,
    sample_cap: int,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Merge a chunk of values into a fixed-size uniform reservoir."""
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

    take_from_old = sample_cap - take_from_chunk
    merged = _numpy.empty(sample_cap, dtype=float)

    if take_from_old > 0:
        old_idx = rng.choice(sample_cap, size=take_from_old, replace=False)
        merged[:take_from_old] = samples[old_idx]
    chunk_idx = rng.choice(remaining.size, size=take_from_chunk, replace=False)
    merged[take_from_old:] = remaining[chunk_idx]
    samples[:sample_cap] = merged
    return sample_cap, new_total


def _gquantiles_vtrack_streaming(
    expr: str,
    pct: np.ndarray,
    intervals: pd.DataFrame,
    iterator: Iterator | str = None,
    progress: Any = None,
    progress_desc: str | None = None,
    user_vars: dict[str, Any] | None = None,
) -> tuple[np.ndarray, bool]:
    """Streaming gquantiles for expressions containing virtual tracks.

    Uses chunked expression evaluation and bounded reservoir sampling to keep
    memory proportional to ``CONFIG['max_data_size']``.
    """
    if user_vars is None:
        user_vars = {}

    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())

    new_expr, expr_tracks, expr_vtracks, _ = _parse_expr_vars(expr, track_names, vtrack_names)

    # Get iterated intervals
    if expr_tracks:
        if iterator is None and expr_vtracks:
            from .extract import _check_dense_bin_sizes

            _check_dense_bin_sizes([expr], expr_vtracks)
        track_exprs = list(expr_tracks)
        base_result = _pymisha.pm_extract(track_exprs, _df2pymisha(intervals), iterator, CONFIG)
        base_df = _pymisha2df(base_result)
        if base_df is None or len(base_df) == 0:
            return _numpy.full(pct.shape, _numpy.nan, dtype=float), False

        track_arrays = {}
        for tname in track_exprs:
            col = tname
            track_arrays[tname] = base_df[col].to_numpy(dtype=float, copy=False)
        iter_df = base_df[["chrom", "start", "end", "intervalID"]]
    else:
        from ._shared import _iterated_intervals
        from .extract import _default_vtrack_iterator

        intervals, iterator = _default_vtrack_iterator(intervals, iterator, [expr], expr_vtracks)
        iter_df = _iterated_intervals(intervals, iterator, unlimited=True)
        track_arrays = {}

    if iter_df is None or len(iter_df) == 0:
        return _numpy.full(pct.shape, _numpy.nan, dtype=float), False

    n_rows = len(iter_df)
    chunk_size = int(CONFIG.get("eval_buf_size", 1000) or 1000)  # type: ignore[call-overload]
    # each row gives one value: a reservoir as large as the rows keeps them all
    sample_cap = min(_config_limit("max_data_size"), n_rows)

    allowed_names = {
        "np",
        "numpy",
        "CHROM",
        "START",
        "END",
        *(_expr_safe_name(t) for t in expr_tracks),
        *(_expr_safe_name(vt) for vt in expr_vtracks),
    }
    allowed_names |= set(user_vars.keys())
    try:
        code_obj = compile_safe_expression(new_expr, allowed_names)
    except UnsafeExpressionError as exc:
        raise ValueError(f"Unsafe expression '{expr}': {exc}") from exc

    chrom_vals = iter_df["chrom"].to_numpy()
    start_vals = iter_df["start"].to_numpy(dtype=int, copy=False)
    end_vals = iter_df["end"].to_numpy(dtype=int, copy=False)

    samples = _numpy.empty(sample_cap, dtype=float)
    sample_size = 0
    stream_count = 0
    # seeded from numpy's global generator, so that numpy.random.seed() reproduces the sample
    rng = _numpy.random.default_rng(_numpy.random.randint(0, 2**32, dtype=_numpy.uint64))

    with _progress_context(progress, total=n_rows, desc=progress_desc or "gquantiles") as progress_cb:
        for start_idx, end_idx in _chunk_slices(n_rows, chunk_size):
            sl = slice(start_idx, end_idx)

            local_ns = {
                "np": _numpy,
                "numpy": _numpy,
                "CHROM": chrom_vals[sl],
                "START": start_vals[sl],
                "END": end_vals[sl],
            }

            for tname, arr in track_arrays.items():
                local_ns[_expr_safe_name(tname)] = arr[sl]

            if expr_vtracks:
                chunk_intervals = iter_df.iloc[start_idx:end_idx][["chrom", "start", "end"]]
                for vt in expr_vtracks:
                    local_ns[_expr_safe_name(vt)] = _compute_vtrack_values(vt, chunk_intervals)

            local_ns.update(user_vars)

            vals = eval(code_obj, {"__builtins__": {}}, local_ns)
            if _numpy.isscalar(vals):
                vals = _numpy.full(end_idx - start_idx, vals)
            vals = _numpy.asarray(vals, dtype=float)

            valid = vals[~_numpy.isnan(vals)]
            sample_size, stream_count = _reservoir_merge_chunk(
                samples,
                sample_size,
                stream_count,
                valid,
                sample_cap,
                rng,
            )

            if progress_cb:
                pct_done = int(end_idx * 100.0 / n_rows) if n_rows else 100
                progress_cb(end_idx, n_rows, pct_done)

        if progress_cb:
            progress_cb(n_rows, n_rows, 100)

    if sample_size == 0:
        return _numpy.full(pct.shape, _numpy.nan, dtype=float), False

    quantiles = _numpy.quantile(samples[:sample_size], pct)
    estimated = stream_count > sample_cap
    return quantiles, estimated


def _extract_expr_values(
    expr: str,
    intervals: pd.DataFrame,
    iterator: Iterator | str = None,
    band: tuple[int, int] | tuple[float, float] | None = None,
    progress: Any = None,
    progress_desc: str | None = None,
) -> np.ndarray:
    result = gextract(expr, intervals, iterator=iterator, band=band, progress=progress, progress_desc=progress_desc)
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
    **kwargs: Any,
) -> pd.Series:
    """
    Calculate summary statistics of a track expression.

    Returns summary statistics: total bins, NaN count, min, max, sum, mean,
    and standard deviation of the values.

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
    band : tuple of (int, int), optional
        Diagonal band for 2D tracks as ``(d1, d2)``.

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
    if expr is None:
        raise ValueError("Usage: gsummary(expr, intervals=None, iterator=None)")

    band = kwargs.get("band")

    _checkroot()

    # Capture caller namespace for user variable resolution
    caller_ns = dict(vars) if vars is not None else _caller_namespace(depth=1)

    from .tracks import _check_computed_tracks

    _check_computed_tracks(expr)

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
        raise ValueError(f"Unsafe expression '{expr}': {exc}") from exc

    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "gsummary")

    # Band or 2D intervals require extract-then-summarize path
    if band is not None or _is_2d_intervals(intervals):
        values = _extract_expr_values(
            expr, intervals, iterator=iterator, band=band, progress=progress, progress_desc=progress_desc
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
    or pd.NA is not."""
    vals = _numpy.ravel(_numpy.asarray(percentiles, dtype=object))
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
    **kwargs: Any,
) -> pd.Series:
    """
    Calculate quantiles of a track expression.

    Computes quantiles for the given percentiles. If data size exceeds the
    configured limit, data is randomly sampled to fit. A multitasked call
    samples at most ``CONFIG['max_data_size']`` / (number of processes)
    values in each process, as R misha does: its quantiles are approximate
    (with a warning) whenever a process has more values than that, also
    where one process would hold all the values and give exact quantiles.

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
    band : tuple of (int, int), optional
        Diagonal band for 2D tracks.

    Returns
    -------
    numpy.ndarray
        Array of quantile values corresponding to the given percentiles.

    See Also
    --------
    gintervals_quantiles, gbins_quantiles, gdist

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gquantiles("dense_track", [0.25, 0.5, 0.75])  # doctest: +SKIP
    """
    if expr is None:
        raise ValueError("Usage: gquantiles(expr, percentiles=0.5, intervals=None, iterator=None)")

    if "percentile" in kwargs and percentiles == 0.5:
        percentiles = kwargs["percentile"]

    band = kwargs.get("band")

    _checkroot()

    # Capture caller namespace for user variable resolution
    caller_ns = dict(vars) if vars is not None else _caller_namespace(depth=1)

    from .tracks import _check_computed_tracks

    _check_computed_tracks(expr)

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
        raise ValueError(f"Unsafe expression '{expr}': {exc}") from exc

    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "gquantiles")

    pct = _percentiles_arg(percentiles)

    # Band or 2D intervals require extract-then-quantile path
    if band is not None or _is_2d_intervals(intervals):
        values = _extract_expr_values(
            expr, intervals, iterator=iterator, band=band, progress=progress, progress_desc=progress_desc
        )
        if values.size == 0 or _numpy.all(_numpy.isnan(values)):
            quantiles = _numpy.full(pct.shape, _numpy.nan, dtype=float)
        else:
            quantiles = _numpy.nanquantile(values, pct)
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
            "Data size exceeds the limit; quantiles are approximate. "
            "Adjust CONFIG['max_data_size'] to increase the limit.",
            RuntimeWarning,
            stacklevel=2,
        )
    return _pandas.Series(_positive_zero(quantiles), index=pct)


def gintervals_summary(
    expr: str, intervals: pd.DataFrame | str | None, iterator: Iterator | str = None, **kwargs: Any
) -> pd.DataFrame | None:
    """
    Compute summary statistics for each interval.

    Parameters
    ----------
    intervals_set_out : str, optional
        When provided, saves the resulting intervals set via ``gintervals_save``
        and returns ``None``.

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
    if expr is None:
        raise ValueError("Usage: gintervals_summary(expr, intervals, iterator=None)")

    if intervals is None:
        return None

    intervals_set_out = kwargs.get("intervals_set_out")
    band = kwargs.get("band")

    _checkroot()

    intervals = _maybe_load_intervals_set(intervals)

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
            result = _pymisha.pm_intervals_summary(expr, _df2pymisha(intervals), iterator, CONFIG)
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
            out = _pymisha2df(result)
    else:
        result = gextract(expr, intervals, iterator=iterator, band=band, progress=progress, progress_desc=progress_desc)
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
    if intervals_set_out is not None:
        from .intervals import gintervals_save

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
    intervals_set_out : str, optional
        When provided, saves the resulting intervals set via ``gintervals_save``
        and returns ``None``.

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
    if expr is None:
        raise ValueError("Usage: gintervals_quantiles(expr, percentiles=0.5, intervals, iterator=None)")

    if intervals is None:
        return None

    if "percentile" in kwargs and percentiles == 0.5:
        percentiles = kwargs["percentile"]

    intervals_set_out = kwargs.get("intervals_set_out")
    band = kwargs.get("band")

    _checkroot()

    intervals = _maybe_load_intervals_set(intervals)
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
            result = _pymisha.pm_intervals_quantiles(expr, pct.tolist(), _df2pymisha(intervals), iterator, CONFIG)
        if result is None:
            out = intervals[_interval_coord_cols(intervals)].copy()
            for name in pct_names:
                out[name] = _numpy.nan
            out = out.reset_index(drop=True)
        else:
            out = _pymisha2df(result)
    else:
        result = gextract(expr, intervals, iterator=iterator, band=band, progress=progress, progress_desc=progress_desc)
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

            # Group by intervalID and calculate quantiles
            # Note: intervalID is 1-based index
            grouped = result.groupby("intervalID")[col]

            # grouped.quantile(list) returns MultiIndex (intervalID, quantile)
            # unstack(-1) moves quantile to columns
            q_res = grouped.quantile(pct.tolist())

            if isinstance(q_res.index, _pandas.MultiIndex):
                q_df = q_res.unstack(-1)
            else:
                # Should not happen with list input, but fallback
                if isinstance(q_res, _pandas.Series):
                    q_df = q_res.to_frame()
                    if len(pct) == 1:
                        q_df.columns = pct
                else:
                    q_df = q_res

            num_intervals = len(intervals)
            all_ids = _pandas.Index(_numpy.arange(1, num_intervals + 1), name="intervalID")

            q_df = q_df.reindex(all_ids)

            out = intervals[_interval_coord_cols(intervals)].copy()
            for i, p in enumerate(pct):
                name = pct_names[i]
                if p in q_df.columns:
                    out[name] = q_df[p].values
                else:
                    out[name] = _numpy.nan
            out = out.reset_index(drop=True)

    coord_cols = set(_interval_coord_cols(out))
    for c in out.columns:
        if c not in coord_cols:
            out[c] = _positive_zero(out[c])

    if intervals_set_out is not None:
        from .intervals import gintervals_save

        gintervals_save(out, intervals_set_out)
        return None
    return out


def gpartition(
    expr: str,
    breaks: list[float] | np.ndarray,
    intervals: pd.DataFrame | str | None = None,
    include_lowest: bool = False,
    iterator: Iterator | str = None,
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

    intervals = _maybe_load_intervals_set(intervals)
    band = kwargs.get("band")
    intervals = _maybe_load_2d_intervals_set(intervals, [expr], iterator, band)

    if band is not None or _is_2d_intervals(intervals):
        out = _gpartition_2d(expr, breaks_list, intervals, iterator, include_lowest, band)
        if out is None:
            return None
    else:
        # Handle DataFrame-as-iterator
        intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)
        if _find_vtracks_in_expr(expr):
            out = _gpartition_vtrack(expr, breaks_list, intervals, iterator, include_lowest)
            if out is None:
                return None
        else:
            result = _pymisha.pm_partition(expr, breaks_list, _df2pymisha(intervals), iterator,
                                           include_lowest, CONFIG)
            if result is None:
                return None
            out = _pandas.DataFrame(result)

    intervals_set_out = kwargs.get("intervals_set_out")
    if intervals_set_out is not None:
        from .intervals import gintervals_save

        # R parity: the saved set keeps the bin column, not just the geometry.
        to_save = out.drop(columns=["intervalID"], errors="ignore").reset_index(drop=True)
        gintervals_save(to_save, intervals_set_out)
        return None

    return out


def _gpartition_2d(expr, breaks, intervals, iterator, include_lowest, band):
    """R's 2D gpartition: each iterator rectangle whose value falls in a bin, in the
    scanner's order, with its 1-based bin; rectangles are not merged."""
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

    df = gextract(expr, intervals, iterator=iterator, progress=False)
    if df is None or len(df) == 0:
        return None
    vals = df.iloc[:, 3].to_numpy(dtype=float)
    bins = _bin_values(vals, _numpy.asarray(breaks, dtype=float), include_lowest)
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

    Returns
    -------
    numpy.ndarray
        1-D array of sampled values (float64).  Length may be less than *n*
        if fewer non-NaN data points exist. Over a 2D scope the values are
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
    _checkroot()

    if intervals is None:
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d
        intervals = _whole_genome_2d() if _expr_is_2d(expr, iterator) else gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)

    # pm_sample has no virtual tracks; sample gextract's values instead
    if _is_2d_intervals(intervals) or (band is None and _find_vtracks_in_expr(expr)):
        if int(n) < 1:
            raise ValueError("n must be at least 1")
        from .extract import gextract
        res = gextract(expr, intervals, iterator=iterator, band=band, colnames=["_v"])
        vals = _numpy.array([], dtype=_numpy.float64) if res is None else res["_v"].to_numpy(dtype=_numpy.float64)
        vals = vals[~_numpy.isnan(vals)]
        if len(vals) > int(n):
            vals = _numpy.random.choice(vals, size=int(n), replace=False)
        return vals
    if band is not None:
        raise ValueError("band parameter is only supported with 2D intervals")

    result = _pymisha.pm_sample(
        expr,
        int(n),
        _df2pymisha(intervals),
        iterator,
        CONFIG,
    )

    if result is None:
        return _numpy.array([], dtype=_numpy.float64)

    return _numpy.asarray(result)


def gcor(
    *exprs: str,
    intervals: pd.DataFrame | str | None = None,
    iterator: Iterator | str = None,
    band: tuple[int, int] | None = None,
    method: str = "pearson",
    details: bool = False,
    names: str | list[str] | None = None,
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
        result = _gcor_2d(expr_list, intervals, iterator, None, method)
    else:
        # A track or interval-set name as the iterator, as R accepts it
        intervals, iterator, _ = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)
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
    res = gextract(expr_list, intervals, iterator=iterator, band=band, colnames=cols)
    if res is None:
        return None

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
    for i in range(0, len(cols), 2):
        x = res[cols[i]].to_numpy(dtype=_numpy.float64)
        y = res[cols[i + 1]].to_numpy(dtype=_numpy.float64)
        ok = ~_numpy.isnan(x) & ~_numpy.isnan(y)
        x, y = x[ok], y[ok]
        nb, nn = float(len(res)), float(len(x))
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
    _checkroot()
    _check_flag(include_lowest, "include_lowest")

    bin_exprs, breaks_list = _parse_bin_args(args)

    if expr is None:
        expr = bin_exprs[0]

    if intervals is None:
        # R's .misha$ALLGENOME: the 2D genome when the iterator is 2D
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d
        intervals = _whole_genome_2d() if _expr_is_2d([*bin_exprs, expr], iterator) else gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)

    # Extract each expression individually (handles mixed track types)
    all_exprs = list(dict.fromkeys(list(bin_exprs) + [expr]))
    expr_cache = {}
    for e in all_exprs:
        if e not in expr_cache:
            expr_cache[e] = _extract_values_direct(
                e,
                intervals,
                iterator=iterator,
                band=band,
            )

    n_bins = [len(b) - 1 for b in breaks_list]
    if len(expr_cache[all_exprs[0]]) == 0:
        return _numpy.full(n_bins + [7], _numpy.nan)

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

        # Sort by bin for grouped operations
        sort_order = _numpy.argsort(flat_valid, kind="mergesort")
        flat_sorted = flat_valid[sort_order]
        vals_sorted = vals_valid[sort_order]

        unique_bins, starts = _numpy.unique(flat_sorted, return_index=True)
        ends = _numpy.empty_like(starts)
        ends[:-1] = starts[1:]
        ends[-1] = len(flat_sorted)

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
    _checkroot()
    _check_flag(include_lowest, "include_lowest")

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

    all_exprs = list(dict.fromkeys(list(bin_exprs) + [expr]))
    expr_cache = {}
    for e in all_exprs:
        if e not in expr_cache:
            expr_cache[e] = _extract_values_direct(
                e,
                intervals,
                iterator=iterator,
                band=band,
            )

    n_bins = [len(b) - 1 for b in breaks_list]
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

    sort_order = _numpy.argsort(flat_idx_nn, kind="mergesort")
    flat_sorted = flat_idx_nn[sort_order]
    vals_sorted = vals_nn[sort_order]

    unique_bins, starts = _numpy.unique(flat_sorted, return_index=True)
    ends = _numpy.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = len(flat_sorted)

    result_flat = result.reshape(-1, len(pct))
    for ub, s, e in zip(unique_bins, starts, ends, strict=False):
        result_flat[int(ub)] = _numpy.quantile(vals_sorted[s:e], pct)

    return _positive_zero(result)
