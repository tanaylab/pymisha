"""gextract and gscreen implementations."""

from __future__ import annotations

import ast
import collections.abc
import contextlib
import functools
import json
import math
import numbers
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from ._iterator_policy import FixedRectPolicy

import pandas as pd

from . import _model_vt, _r_expr, _shared, _vt_edits
from ._db_trash import _publication_locks, _replaced_output
from ._log import get_logger
from ._safe_eval import UnsafeExpressionError, _eval_namespaces, _eval_values, compile_safe_expression
from ._shared import (
    CONFIG,
    _canonic_scope,
    _check_concat,
    _check_iterator_intervals,
    _check_kwargs,
    _check_memory,
    _check_result_size,
    _checkroot,
    _chrom_names,
    _chunk_slices,
    _config_multitasking,
    _config_no_mt,
    _dead_worker_message,
    _df2pymisha,
    _iterated_intervals,
    _log_one_process,
    _memory_rows,
    _no_max_data_size,
    _numpy,
    _one_random_stream,
    _pandas,
    _preprocess_intervals_iterator,
    _progress_context,
    _pymisha,
    _pymisha2df,
    _remap_interval_ids,
    _run_forked,
    _sort_by_chrom,
    _track_names_set,
    _with_canonical_chroms,
)
from ._types import Iterator
from .expr import _caller_namespace, _expr_safe_name, _memo_put, _parse_expr_vars, _resolve_user_vars
from .vtracks import (
    _array_slice_spec,
    _compute_vtrack_values,
    _edits_spec,
    _filter_for_cpp,
    _is_set_source,
    _quantile_param,
    _vtrack_source,
)

_logger = get_logger(__name__)


def _scanner_for_intervals_enabled() -> bool:
    """Return True when the env-var opt-in for the intervals scanner path is set."""
    return os.environ.get("PYMISHA_USE_SCANNER_FOR_INTERVALS", "").lower() in (
        "1", "true", "yes", "on"
    )


def _resolve_exprs_for_scanner(exprs: list[str]) -> list[tuple[str, str, object, int, int, int, int]] | None:
    """Try to resolve every expression in ``exprs`` for the C++ 2D scanner.

    Each expression must be either:
    - A bare physical 2D track name (not a vtrack), OR
    - A supported reducing 2D vtrack (see ``_resolve_2d_vtrack_var``).

    Returns a list of ``(physical_track, func, params, ss1, es1, ss2, es2)``
    tuples — one per expression — or ``None`` if any expression cannot be
    routed through the scanner (compound expression, unsupported vtrack,
    1D vtrack, COMPUTED 2D track, etc.).
    """
    from .tracks import _track_core_info

    track_names_now = _track_names_set()
    vtrack_names_now = set(_shared._VTRACKS.keys())

    resolved: list[tuple[str, str, object, int, int, int, int]] = []
    for expr in exprs:
        if expr in track_names_now and expr not in vtrack_names_now:
            # COMPUTED 2D tracks need the Python read path (the C++ scanner
            # has no Computer2D port yet); a 1D track is refused there.
            try:
                info = _track_core_info(expr, brief=True)
                if info.get("type") == "computed" or int(info.get("dimensions", 1) or 1) != 2:
                    return None
            except (_pymisha.error, ValueError):
                _logger.debug("no track info for %r; leaving it to the legacy path", expr,
                              exc_info=True)
                return None
            # Bare physical track: default aggregation is "avg", no shifts.
            resolved.append((expr, "avg", None, 0, 0, 0, 0))
        else:
            r = _resolve_2d_vtrack_var(expr)
            if r is None:
                return None  # compound expr, unsupported vtrack, etc.
            resolved.append(r)
    return resolved


def _resolve_2d_compound_for_scanner(
    exprs: list[str],
) -> tuple[list[tuple[str, dict[str, str]]], list[tuple[str, tuple[str, str, object, int, int, int, int]]]] | None:
    """Resolve compound 2D expressions referencing multiple 2D vtracks/tracks.

    For each user expression, identify every referenced symbol (vtrack name
    or bare 2D physical-track name), resolve each through
    :func:`_resolve_2d_vtrack_var` (vtracks) or the bare-track defaulting
    used by :func:`_resolve_exprs_for_scanner` (bare tracks). The resulting
    set of unique symbols is what the C++ scanner will be asked to compute;
    per-rectangle arithmetic is then evaluated in Python over the returned
    per-symbol arrays.

    Returns
    -------
    None
        If any symbol is unresolvable, refers to a 1D track, an unsupported
        vtrack, or if the expression contains no resolvable symbols at all.
    (eval_specs, var_specs)
        - ``eval_specs`` is a list (one entry per user expression) of
          ``(expr_with_safe_names, safe_to_orig_map)`` tuples. The safe
          expression uses ``__pmv_<hex>`` identifiers for symbols and is
          ready for :func:`compile_safe_expression`.
        - ``var_specs`` is a deduped list of
          ``(safe_name, (track, func, params, ss1, es1, ss2, es2))`` tuples
          driving one C++ scanner var per entry.
    """
    track_names_now = _track_names_set()
    vtrack_names_now = set(_shared._VTRACKS.keys())

    # safe_name -> (track, func, params, ss1, es1, ss2, es2)
    seen_vars: dict[str, tuple[str, str, object, int, int, int, int]] = {}
    eval_specs: list[tuple[str, dict[str, str]]] = []

    for expr in exprs:
        # Parse the expression into safe identifiers, collecting which tracks
        # and vtracks were referenced.
        new_expr, used_tracks, used_vtracks, var_map = _parse_expr_vars(
            expr, track_names_now, vtrack_names_now
        )
        # var_map: __pmv_<hex> -> original-name
        # used_tracks / used_vtracks: original names actually present

        if not used_tracks and not used_vtracks:
            # No resolvable symbols at all (e.g. "1 + 2"). Not for the scanner.
            return None

        for safe_name, orig_name in var_map.items():
            if safe_name in seen_vars:
                continue  # already resolved on a prior expression
            if orig_name in vtrack_names_now:
                r = _resolve_2d_vtrack_var(orig_name)
                if r is None:
                    return None  # 1D source, unsupported func, etc.
                seen_vars[safe_name] = r
            elif orig_name in track_names_now:
                from .tracks import _track_core_info
                try:
                    info = _track_core_info(orig_name, brief=True)
                except (_pymisha.error, ValueError):
                    _logger.debug("no track info for %r; leaving it to the legacy path",
                                  orig_name, exc_info=True)
                    return None
                if int(info.get("dimensions", 1) or 1) != 2:
                    return None  # 1D bare-track ref in a 2D expression
                if info.get("type") == "computed":
                    return None  # C++ scanner has no Computer2D port yet
                seen_vars[safe_name] = (orig_name, "avg", None, 0, 0, 0, 0)
            else:
                return None  # unknown identifier; fall through

        # Validate that the rewritten expression has no stray identifiers
        # beyond our safe names + the always-allowed numeric helpers. Any
        # other identifier likely refers to a caller-namespace variable; in
        # that case let the legacy path handle it.
        try:
            compile_safe_expression(new_expr, set(var_map.keys()), always=True)
        except UnsafeExpressionError:
            return None

        eval_specs.append((new_expr, dict(var_map)))

    var_specs = list(seen_vars.items())
    return eval_specs, var_specs


def _group_intervals_by_chrom_pair(
    intervals: pd.DataFrame,
) -> dict[tuple[str, str], list[tuple[int, int, int, int, int]]]:
    """Group 2D intervals by (chrom1, chrom2) using column arrays.

    Returns dict mapping (c1, c2) -> [(interval_idx, s1, e1, s2, e2), ...].
    """
    c1_arr = _chrom_names(intervals["chrom1"], "chrom1").to_numpy()
    c2_arr = _chrom_names(intervals["chrom2"], "chrom2").to_numpy()
    s1_arr = intervals["start1"].values
    e1_arr = intervals["end1"].values
    s2_arr = intervals["start2"].values
    e2_arr = intervals["end2"].values
    chrom_pair_intervals: dict[tuple[str, str], list[tuple[int, int, int, int, int]]] = {}
    for i in range(len(intervals)):
        key = (c1_arr[i], c2_arr[i])
        if key not in chrom_pair_intervals:
            chrom_pair_intervals[key] = []
        chrom_pair_intervals[key].append((i, int(s1_arr[i]), int(e1_arr[i]), int(s2_arr[i]), int(e2_arr[i])))
    return chrom_pair_intervals


def _vtrack_has_iterator(vtrack_name) -> bool:
    """Whether the source of a virtual track has intervals to iterate when no iterator is given: a
    track, or a model (its bins). The sequence and intervals have none: next to a track, they are
    evaluated over its intervals."""
    from .tracks import gtrack_exists

    cfg = _shared._VTRACKS.get(vtrack_name) or {}
    src = cfg.get("src")
    return cfg.get("kind") == "model" or (isinstance(src, str) and gtrack_exists(src))


def _check_seq_vtrack_iterator(exprs, used_vtracks) -> None:
    """R's error for a sequence-based vtrack (no source track) with no iterator and no other
    source to iterate: it has no bin size to iterate by."""
    if any(map(_vtrack_has_iterator, used_vtracks or ())):
        return
    for vt in used_vtracks or ():
        cfg = _shared._VTRACKS.get(vt)
        if cfg is not None and cfg.get("src") is None:
            expr = next((e for e in exprs if vt in str(e)), vt)
            raise ValueError(
                "Cannot implicitly determine iterator policy:\n"
                f'track expression "{expr}" contains a sequence-based virtual track '
                "(pwm, potts, kmer or masked) or tracks in different formats."
            )


def _check_df_vtrack_iterator(exprs, used_vtracks) -> None:
    """R's error for an expression with a vtrack on a DataFrame, no track (nor vtrack of one) and no
    iterator: there is nothing to iterate (the scanner would iterate the scope intervals as they are)."""
    if any(map(_vtrack_has_iterator, used_vtracks or ())):
        return

    def is_intervals(src):
        return isinstance(src, _pandas.DataFrame) or _is_set_source(src)

    if any(is_intervals((_shared._VTRACKS.get(vt) or {}).get("src")) for vt in used_vtracks or ()):
        if len(exprs) == 1:
            raise ValueError(_shared._with_no_tracks_hint(
                "Cannot implicitly determine iterator policy:\n"
                f'track expression "{exprs[0]}" does not contain any tracks.', exprs))
        raise ValueError(_shared._with_no_tracks_hint(
            "Cannot implicitly determine iterator policy: track expressions do not contain any tracks.",
            exprs))


def _check_dense_bin_sizes(exprs, used_vtracks) -> None:
    """R's errors for an implicit iterator over 1D tracks of different formats (Dense, Sparse,
    Array) or dense tracks of different bin sizes: those in the expressions and the sources of
    their virtual tracks (an explicit iterator reads them)."""
    from .expr import _parse_expr_vars
    from .tracks import _track_core_info, gtrack_exists

    track_names = _shared._track_names_set()
    sources: set[str] = set()
    for e in exprs:
        _, expr_tracks, _, _ = _parse_expr_vars(str(e), track_names, set(_shared._VTRACKS))
        sources.update(expr_tracks)
    sizes = set()
    formats = set()
    for vt in used_vtracks or ():
        cfg = _shared._VTRACKS.get(vt) or {}
        src = cfg.get("src")
        if isinstance(src, str):
            sources.add(src)
        elif cfg.get("kind") == "model":
            sizes.add(_model_vt.check_model(src, vt)[1])
            formats.add("dense")
    for src in sources:
        if not gtrack_exists(src):
            continue
        info = _track_core_info(src, brief=True)
        bs = info.get("bin_size") or info.get("bin.size")
        if info.get("type") in ("dense", "sparse", "array"):
            formats.add(info["type"])
        if info.get("type") == "dense" and bs is not None:
            sizes.add(int(float(bs)))
    if len(formats) > 1:
        if len(exprs) == 1:
            raise ValueError("Cannot implicitly determine iterator policy:\n"
                             f'track expression "{exprs[0]}" contains a sequence-based virtual track '
                             "(pwm, potts, kmer or masked) or tracks in different formats.")
        raise ValueError("Cannot implicitly determine iterator policy: track expressions contain tracks in "
                         "different formats.")
    if len(sizes) > 1:
        if len(exprs) == 1:
            raise ValueError("Cannot implicitly determine iterator policy:\n"
                             f'track expression "{exprs[0]}" contains tracks with different bin sizes.')
        raise ValueError("Cannot implicitly determine iterator policy: track expressions contain tracks with "
                         "different bin sizes.")


def _default_vtrack_iterator(intervals, iterator, exprs, used_vtracks, canonic_scope=False):
    """R's default iterator for an expression whose only sources are vtracks:
    a sequence vtrack is an error, a value vtrack iterates its source track's
    bins (or array bins, or sparse intervals). Returns (intervals, iterator);
    intervals change only for an array or sparse source, whose intervals become
    the scope (with *canonic_scope*, cut from the merged scope, as the
    aggregating functions scan it)."""
    if iterator is not None or not used_vtracks:
        return intervals, iterator
    _check_seq_vtrack_iterator(exprs, used_vtracks)
    _check_dense_bin_sizes(exprs, used_vtracks)
    it = _infer_iterator_from_vtracks(used_vtracks, sparse=True)
    if isinstance(it, str):
        intervals, it, _ = _preprocess_intervals_iterator(intervals, it, canonic_scope=canonic_scope)
    return intervals, it


def _implicit_iterator(exprs):
    """The iterator gextract uses for 1D expressions with iterator=None and no variables of the
    caller: a bin size, a track name (a Sparse or Array track, whose intervals are iterated), or
    None for the scope intervals. Raises gextract's errors. The same steps as gextract, which the
    torch path (_gpu) follows."""
    from .tracks import _IMPLICIT_ITERATOR_MEMO

    memo = _IMPLICIT_ITERATOR_MEMO.get()
    key = tuple(exprs)
    if memo is not None and key in memo:
        return memo[key]
    it = _find_implicit_iterator(exprs)
    if memo is not None:
        memo[key] = it
    return it


def _find_implicit_iterator(exprs):
    """_implicit_iterator, not memoized."""
    from .expr import _parse_expr_vars

    track_names = _track_names_set()
    used_tracks: set[str] = set()
    used_vtracks: set[str] = set()
    for e in exprs:
        _, expr_tracks, expr_vtracks, _ = _parse_expr_vars(e, track_names, set(_shared._VTRACKS))
        used_tracks.update(expr_tracks)
        used_vtracks.update(expr_vtracks)
    if used_vtracks:
        _check_dense_bin_sizes(exprs, used_vtracks)
        it = _infer_iterator_from_vtracks(used_vtracks, sparse=not used_tracks)
        if it is not None:
            return it
    if not used_tracks:
        _check_seq_vtrack_iterator(exprs, used_vtracks)
        _check_df_vtrack_iterator(exprs, used_vtracks)
    if not used_vtracks or _can_vtracks_use_cpp(used_vtracks):
        it = _pymisha.pm_implicit_iterator(list(exprs), _build_vtracks_dict(used_vtracks) if used_vtracks else None)
    elif used_tracks:
        it = _pymisha.pm_implicit_iterator(list(used_tracks))
    elif len(exprs) == 1:
        raise ValueError(_shared._with_no_tracks_hint(f'Cannot implicitly determine iterator policy:\ntrack expression '
                         f'"{exprs[0]}" does not contain any tracks.', exprs))
    else:
        raise ValueError(_shared._with_no_tracks_hint(
            "Cannot implicitly determine iterator policy: track expressions do not contain any tracks.",
            exprs))
    if isinstance(it, str):     # a track directory: its name
        from .tracks import _track_dir

        real = os.path.realpath(it)
        it = next((t for t in sorted(used_tracks) if os.path.realpath(str(_track_dir(t))) == real), it)
    return it


def _check_implicit_iterator(exprs) -> None:
    """R's errors when no iterator can be chosen from the tracks of exprs (iterator=None): no
    track, tracks of different formats or dimensions, a sequence-based virtual track alone. Reads
    no data."""
    from .expr import _expr_is_2d, _parse_expr_vars

    tracks: set[str] = set()
    vtracks: set[str] = set()
    for e in exprs:
        _, t, v, _ = _parse_expr_vars(e, _track_names_set(), set(_shared._VTRACKS))
        tracks |= t
        vtracks |= v
    what = f'track expression "{exprs[0]}"' if len(exprs) == 1 else "track expressions"
    if not tracks and not vtracks:
        if len(exprs) == 1:
            raise ValueError(_shared._with_no_tracks_hint(
                f"Cannot implicitly determine iterator policy:\n{what} does not contain any tracks.",
                exprs))
        raise ValueError(_shared._with_no_tracks_hint("Cannot implicitly determine iterator policy: track expressions "
                                                     "do not contain any tracks.", exprs))
    if not _expr_is_2d(list(exprs)):
        _implicit_iterator(list(exprs))
    elif any(not _expr_is_2d([n]) for n in tracks | vtracks):
        raise ValueError(f"Cannot implicitly determine iterator policy:\n{what} contains a sequence-based "
                         "virtual track (pwm, potts, kmer or masked) or tracks in different formats.")


def _dim_vtrack_1d_message(vtrack: str) -> str:
    """R's error for a virtual track with a dimension projection under a 1D iterator."""
    return (f"Virtual track {vtrack}: 1D iterator is used for a virtual track that specifies dimension "
            "projection and hence expects 2D iterators")


def _check_dim_vtrack_implicit_iterator(exprs, scope, iterator) -> None:
    """R's error for virtual tracks with a dimension projection and no iterator over a 2D scope
    with rows: the implicit iterator, from their 1D sources, is 1D; with a 2D track too, no
    iterator can be chosen when one of them has a track as its source."""
    from .expr import _expr_is_2d, _find_vtracks_in_expr

    dim_vtracks = [v for e in exprs for v in _find_vtracks_in_expr(e) if _shared._VTRACKS[v].get("dim")]
    if iterator is None and isinstance(scope, _pandas.DataFrame) and len(scope) and "chrom1" in scope.columns \
            and dim_vtracks:
        if not _expr_is_2d(list(exprs)):
            raise ValueError("1D iterator is used along with 2D intervals")
        if any(isinstance(_shared._VTRACKS[v].get("src"), str) and _shared._VTRACKS[v]["src"] in _track_names_set()
               for v in dim_vtracks):
            _check_implicit_iterator(exprs)


def _check_empty_scope_iterator(exprs, scope, iterator, caller_ns):
    """For a scope that is an empty intervals DataFrame, R's errors and an empty scope of the
    iterator's dimension, else the scope as given. R checks for an empty scope (1D or 2D): with
    no iterator, that one can be chosen from the tracks (_check_implicit_iterator) and the names;
    with an iterator, the names and the dimensions of the tracks, as giterator_intervals. It does
    not check the dimension of the tracks against the scope's. With no iterator, expressions with
    no track are refused whatever the scope, as R. A scope given as an intervals set name is
    returned loaded. caller_ns may be a function giving the namespace, called only for an empty
    scope."""
    from .expr import _expr_is_2d, _parse_expr_vars
    from .intervals import _check_iterator_expr, gintervals_exists, gintervals_load
    from .tracks import _memo_track_dims

    if isinstance(scope, str) and gintervals_exists(scope):
        scope = gintervals_load(scope)
    if iterator is None and not any(
            t or v for _, t, v, _ in (_parse_expr_vars(e, _track_names_set(), set(_shared._VTRACKS))
                                      for e in exprs)):
        _check_implicit_iterator(exprs)
    if not (isinstance(scope, _pandas.DataFrame) and len(scope) == 0
            and ({"chrom", "start", "end"} <= set(scope.columns)
                 or {"chrom1", "start1", "end1", "chrom2", "start2", "end2"} <= set(scope.columns))):
        return scope
    if callable(caller_ns):
        caller_ns = caller_ns()
    with _memo_track_dims():
        if iterator is None:
            _check_implicit_iterator(exprs)
        for e in exprs:
            _check_iterator_expr(e, iterator, caller_ns)
        is_2d = _expr_is_2d(list(exprs), iterator)
    if is_2d == ("chrom1" in scope.columns):
        return scope
    cols = ("chrom1", "start1", "end1", "chrom2", "start2", "end2") if is_2d else ("chrom", "start", "end")
    return _pandas.DataFrame({c: _pandas.Series([], dtype=object if c.startswith("chrom") else _numpy.int64)
                              for c in cols})


# Functions eligible for C++ inline vtrack evaluation (no filter required)
_CPP_SEQ_FUNCS = {
    "pwm",
    "pwm.max",
    "pwm.max.pos",
    "pwm.count",
    "pwm.edit_distance",
    "pwm.edit_distance.pos",
    "pwm.max.edit_distance",
    "pwm.edit_distance.lse",
    "pwm.edit_distance.lse.pos",
    "pwm.n_mutations",
    "potts",
    "potts.max",
    "potts.max.pos",
    "potts.count",
    "kmer.count",
    "kmer.frac",
    "masked.count",
    "masked.frac",
}
_CPP_VALUE_FUNCS = {
    "avg",
    "mean",
    "sum",
    "weighted.sum",
    "min",
    "max",
    "first",
    "last",
    "size",
    "exists",
    "stddev",
    "std",
    "quantile",
    "sample",
    "nearest",
    "lse",
    "first.pos.abs",
    "first.pos.relative",
    "last.pos.abs",
    "last.pos.relative",
    "min.pos.abs",
    "min.pos.relative",
    "max.pos.abs",
    "max.pos.relative",
    "sample.pos.abs",
    "sample.pos.relative",
}

# Functions of a DataFrame source evaluated in C++ (PMIntervalsVtrack): R's Interv_var functions
# and, for a source with a value column, its Value_var functions
_CPP_INTERVALS_FUNCS = {"distance", "distance.center", "distance.edge", "coverage", "neighbor.count"}

# Column-reduction functions supported by an array-slice virtual track in C++
# (GenomeTrackArray::SliceFunctions).
_CPP_ARRAY_SLICE_FUNCS = {"avg", "min", "max", "sum", "stddev", "quantile"}


def _can_vtracks_use_cpp(vtrack_names: set[str] | list[str]) -> bool:
    """Check whether all listed vtracks can be evaluated in the C++ scanner.

    Returns True if every vtrack is eligible for inline C++ evaluation.
    A vtrack is eligible when:
      - Its source is None (sequence-based), a string (physical track name) or a DataFrame.
      - Its function is in the supported set.
    A filter (gvtrack_filter) is applied by the scanner too.
    """
    for name in vtrack_names:
        cfg = _shared._VTRACKS.get(name)
        if cfg is None:
            return False
        # a model or function entry with no in-memory source (overlapping frames): Python
        if cfg.get("kind") in ("model", "function"):
            return False
        # Array-slice vtracks evaluate in C++: the source array track is read by
        # the scanner with the configured column slice + reduction, and the
        # vtrack's own function as any other.
        if cfg.get("kind") == "array_slice":
            sfunc = str((cfg.get("slice") or {}).get("func", "avg")).lower()
            if sfunc not in _CPP_ARRAY_SLICE_FUNCS:
                return False
        src = cfg.get("src")
        func = str(cfg.get("func", "avg")).lower()
        if src is None:
            # Sequence-based
            if func not in _CPP_SEQ_FUNCS:
                return False
        elif isinstance(src, str) and not _is_set_source(src):
            # Physical track source
            if func not in _CPP_VALUE_FUNCS:
                return False
        elif isinstance(src, (str, _pandas.DataFrame)):  # intervals: a DataFrame or a set name
            if func not in _CPP_VALUE_FUNCS and func not in _CPP_INTERVALS_FUNCS:
                return False
        else:
            return False
    return True


def _python_path_reason(vtrack_names: Any, user_vars: Any) -> str:
    """Why expressions with these virtual tracks and user variables are evaluated in Python, in
    one process, and not by the C++ scanner (for _log_one_process)."""
    if user_vars:
        return f"Python evaluates an expression with the variable(s) {', '.join(sorted(user_vars))}"
    names = sorted(v for v in vtrack_names if not _can_vtracks_use_cpp([v]))
    return f"Python evaluates the virtual track(s) {', '.join(names)}"


def _infer_iterator_from_vtracks(vtrack_names: set[str] | list[str], sparse: bool = False) -> int | str | None:
    """Infer the implicit iterator from value-based vtrack sources.

    R determines the implicit iterator of a virtual-track expression from the
    vtrack's *source* track. For value-based vtracks over dense 1D tracks this
    is the source track's native bin size; for an array source it is the array
    track itself (iterate its bins); for a 2D source it is the 2D track itself
    (iterate its rects). Returns:

    - an ``int`` bin size when every vtrack is a value vtrack over a dense 1D
      track (or a model, by its ``bin_size``) sharing one bin size,
    - the source track **name** (``str``) when a single array-source or
      2D-source vtrack drives the expression - the caller resolves it to the
      array's bins / the 2D track's rects; with *sparse* (for expressions
      without physical tracks), also when a single sparse-source vtrack does -
      its intervals,
    - ``None`` otherwise (sources of different kinds, or none to iterate).

    Vtracks on the sequence or on intervals have no iterator and do not count, as in R.
    """
    from .tracks import _track_core_info, gtrack_exists

    bin_sizes: set[int] = set()
    array_srcs: set[str] = set()
    sparse_srcs: set[str] = set()
    for name in vtrack_names:
        cfg = _shared._VTRACKS.get(name)
        if cfg is None:
            return None
        src = cfg.get("src")
        if cfg.get("kind") == "model":     # iterates the model's bins
            bin_sizes.add(_model_vt.check_model(src, name)[1])
            continue
        if not isinstance(src, str) or not gtrack_exists(src):
            continue
        info = _track_core_info(src, brief=True)
        dims = int(info.get("dimensions", 1) or 1)
        if dims == 2:
            # A 2D source is resolved by _gextract_2d instead, which iterates
            # the source's objects as R does (_expr_2d_track_sources).
            return None
        if dims != 1:
            return None
        if info.get("type") == "array":
            array_srcs.add(src)
            continue
        bs = info.get("bin_size") or info.get("bin.size")
        if bs is None:
            if not sparse or info.get("type") != "sparse":
                return None
            sparse_srcs.add(src)
            continue
        bin_sizes.add(int(float(bs)))
    # A sparse source iterates its intervals, as R: only as the sole source
    if sparse_srcs:
        if len(sparse_srcs) == 1 and not bin_sizes and not array_srcs:
            return sparse_srcs.pop()
        return None
    # An array source iterates its own bins; only resolvable when it is the
    # sole source (a single array track name).
    if array_srcs:
        if len(array_srcs) == 1 and not bin_sizes:
            return array_srcs.pop()
        return None
    if len(bin_sizes) == 1:
        return bin_sizes.pop()
    return None


def _build_vtracks_dict(vtrack_names: set[str] | list[str], row_edits: dict[str, pd.DataFrame] | None = None,
                        rows: Any = None) -> dict[str, dict[str, Any]]:
    """Build a Python dict of vtrack specs to pass to C++.

    The dict maps vtrack_name -> spec dict.  PSSM DataFrames are converted
    to numpy arrays so the C++ side can parse them.

    *row_edits* (gextract) holds, by name, the literal edits of the virtual tracks whose edits
    address rows of the iterator, and *rows* the iterator row (0-based) of each interval of the
    scope that is scanned. Without them such a virtual track is an error.
    """
    result = {}
    for name in vtrack_names:
        cfg = _shared._VTRACKS.get(name)
        if cfg is None:
            continue
        if cfg.get("dim"):  # the C++ scan iterates in 1D
            raise ValueError(_dim_vtrack_1d_message(name))
        spec = dict(cfg)
        # An array-slice vtrack: the slice as the C++ spec keys
        # (configure_array_slice); the vtrack's func, shifts and params as any other
        if spec.pop("kind", None) == "array_slice":
            spec.update(_array_slice_spec(cfg))
        _edits_spec(name, spec, (row_edits or {}).get(name), rows)
        # Ensure pssm is a numpy array
        pssm = spec.get("pssm")
        if pssm is not None and isinstance(pssm, _pandas.DataFrame):
            spec["pssm"] = pssm.to_numpy(dtype=float, copy=False)
        # The mask in the format C++ reads (PMTrackExpressionVars), None for none
        spec["filter"] = _filter_for_cpp(spec)
        spec.pop("filter_key", None)
        spec.pop("filter_stats", None)
        # A DataFrame source (or the set a name stands for) in the format C++ reads (PMIntervalsVtrack)
        src = _vtrack_source(name, spec)
        if isinstance(src, _pandas.DataFrame):
            spec["src"] = _df2pymisha(src)
        result[name] = spec
    return result


def _row_edits(exprs: list[str], intervals: Any, iterator: Any) -> dict[str, pd.DataFrame]:
    """By name, the literal edits (``_vt_edits.query_rows``) of the sequence virtual tracks of
    *exprs* whose edits address rows of the iterator, for a query over *intervals* with
    *iterator*. A model's are made where its windows are planned (``_model_vt.prepared``)."""
    if not _shared._VTRACKS:
        return {}
    from .expr import _find_vtracks_in_expr

    out = {}
    for name in dict.fromkeys(vt for e in exprs for vt in _find_vtracks_in_expr(e)):
        cfg = _shared._VTRACKS.get(name) or {}
        if _vt_edits.by_row(cfg) and cfg.get("kind") not in ("model", "function"):
            out[name] = _vt_edits.query_rows(name, cfg, intervals, iterator)
    return out


def _is_2d_intervals(intervals: pd.DataFrame | Any) -> bool:
    """Check if intervals DataFrame has 2D columns."""
    return isinstance(intervals, _pandas.DataFrame) and "chrom1" in intervals.columns


def _check_scope_arg(intervals: Any) -> Any:
    """The scope, with the errors of every path for one that cannot be a scope: a name that is
    neither an intervals set nor a track; anything but None, a name, a DataFrame or a dict of
    columns (which is taken as a DataFrame, as the C++ path takes it); a DataFrame with no chrom
    or chrom1 column, or with chrom and no start or end column (the C++ path's error). A 2D
    DataFrame with partial coordinates has the error of each path."""
    invalid = "Invalid format of intervals argument: intervals must have 'chrom', 'start', and 'end' columns"
    if intervals is None:
        return None
    if isinstance(intervals, str):
        from .intervals import gintervals_exists
        from .tracks import gtrack_exists

        if not gintervals_exists(intervals) and not gtrack_exists(intervals):
            raise ValueError(_shared._with_unlisted_hint(f"Intervals set '{intervals}' does not exist", intervals))
        return intervals
    if isinstance(intervals, dict):
        try:
            intervals = pd.DataFrame(intervals)
        except (ValueError, TypeError) as exc:
            raise _pymisha.error(invalid) from exc
    if not isinstance(intervals, pd.DataFrame):
        raise _pymisha.error(invalid)
    cols = set(intervals.columns)
    if "chrom1" not in cols and not {"chrom", "start", "end"} <= cols:
        raise _pymisha.error(invalid)
    return intervals


def _maybe_load_intervals_set(intervals: pd.DataFrame | str) -> pd.DataFrame | str:
    """Transparently load a named interval set (including bigsets).

    If *intervals* is a string, attempt to load it via
    :func:`gintervals_load`.  Returns the loaded DataFrame on success, or
    the original string if the name does not correspond to a saved interval
    set (so that downstream code can produce its own error message).

    Non-string values are returned unchanged.
    """
    if not isinstance(intervals, str):
        return intervals

    from .intervals import gintervals_exists, gintervals_load

    if gintervals_exists(intervals):
        return gintervals_load(intervals)

    # R parity: a track name used as the scope means "the intervals over which
    # the track is defined" (1D: its intervals; 2D: its rectangles/points). A dense
    # track is an error.
    from .tracks import _track_core_info, gtrack_exists

    if gtrack_exists(intervals):
        info = _track_core_info(intervals, brief=True)
        if int(info.get("dimensions", 1) or 1) == 2:
            from .intervals import _gintervals_2d_all

            res = gextract(intervals, _gintervals_2d_all("full"))
            if res is None or len(res) == 0:
                return intervals
            cols = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]
            return res[cols].drop_duplicates().reset_index(drop=True)

        from .intervals import _refuse_dense_track_as_set, gintervals_all

        _refuse_dense_track_as_set(intervals)
        res = gextract(intervals, gintervals_all())
        if res is None or len(res) == 0:
            return intervals
        return res[["chrom", "start", "end"]].drop_duplicates().reset_index(drop=True)

    return intervals


def _find_2d_track_file(track_path: str, c1: str, c2: str) -> str | None:
    """The file of a 2D track's chromosome pair, or None, as every reader finds it
    (GenomeTrack::ChromFiles): named by the canonical names, as R misha names it, or by
    aliases, as pymisha 0.14 and earlier named it in a per-chromosome database ("1-2"
    for chr1-chr2)."""
    try:
        n1, n2 = _pymisha.pm_normalize_chroms([c1, c2])   # c1, c2 may be aliases
    except _pymisha.error:
        return None
    path = os.path.join(track_path, f"{n1}-{n2}")
    if os.path.isfile(path):
        return path
    files = _pymisha.pm_chrom_files(track_path, True)
    for f1, f2, name, used in zip(files["chrom1"], files["chrom2"], files["file"], files["used"], strict=True):
        if used and (f1, f2) == (n1, n2):
            return os.path.join(track_path, name)
    return None


def _validate_band(band: tuple[int, int] | tuple[float, float] | list[int] | None) -> tuple[int, int] | None:
    """Validate band parameter. Returns (d1, d2) tuple or None.

    As R: each distance a finite number within +-1e18, an integer as is and a
    fraction rounded half away from zero."""
    if band is None:
        return None
    if isinstance(band, (str, bytes)) or not hasattr(band, "__len__") or len(band) != 2:
        raise ValueError("band must be a sequence of length 2: (d1, d2)")
    dists: list[int] = []
    for v in band:
        if v is None or v is _pandas.NA:
            v = float("nan")
        if isinstance(v, (bool, _numpy.bool_)) or not isinstance(v, numbers.Real):
            raise ValueError("Invalid format of band argument")
        if isinstance(v, numbers.Integral):
            ok = abs(int(v)) <= 10**18
        else:
            v = float(v)
            ok = math.isfinite(v) and abs(v) <= 1e18
        if not ok:
            raise ValueError("Invalid band argument: band distances must be finite numbers between -1e18 and 1e18")
        dists.append(int(v) if isinstance(v, numbers.Integral) else int(v + 0.5) if v > 0 else int(v - 0.5))
    d1, d2 = dists
    if d1 >= d2:
        raise ValueError("Invalid band argument: distance1 exceeds distance2")
    return (d1, d2)


def _obj_in_band(obj: tuple[int, ...], is_points: bool, band: tuple[int, int]) -> bool:
    """Check if a 2D object intersects a diagonal band (d1, d2).

    Band condition: d1 <= (x - y) < d2 for any point in the object.
    For RECTS (x1, y1, x2, y2): intersects if x2 - y1 > d1 AND x1 - y2 + 1 < d2
    For POINTS (x, y): d1 <= x - y < d2
    """
    d1, d2 = band
    if is_points:
        ox, oy, _ = obj
        delta = ox - oy
        return d1 <= delta < d2
    ox1, oy1, ox2, oy2, _ = obj
    return (ox2 - oy1 > d1) and (ox1 - oy2 + 1 < d2)


# A gextract called by the user, per thread (_suggest_file_output)
_public_extract = threading.local()


def _budget_below_half_ram() -> bool:
    """Whether CONFIG['max_mem_usage'] keeps the processes' shared memory under half the RAM, or half
    the cgroup's memory limit (as PyMisha::ram_shm_size sizes it), so that a result over it can
    still fit in one process."""
    ram = _shared._memory_limit() or _shared._physical_memory()
    return _shared._config_limit("max_mem_usage") * 1000 < ram // 2


def _forked_2d(call: collections.abc.Callable[[], Any]) -> Any:
    """Call a 2D binding that may compute in several processes, so that it behaves as in one.

    A gextract of the user is limited by CONFIG['max_data_size']: the processes check the limit
    before they hand over their rows, which bounds the memory of the calling process, and their
    error is gextract's own. pymisha's functions limit their own results, so for them the processes
    do not apply it, as one process does not. A result larger than the processes' shared memory is
    computed again in one process, when CONFIG['max_mem_usage'] is what made that memory smaller
    than half the RAM; a result over half the RAM raises, as one process would run out of memory.
    """
    limited = getattr(_public_extract, "depth", 0) > 0
    over = False
    try:
        with contextlib.nullcontext() if limited else _no_max_data_size():
            return call()
    except RuntimeError as exc:
        msg = str(exc)
        over = limited and msg.startswith("Result size (at least ")
        if not over and ("Result size exceeded the maximal allowed" not in msg or not _config_multitasking()
                         or not _budget_below_half_ram()):
            raise
    if over:    # raised here, not in the handler: the processes' error is not part of it
        _check_result_size(_shared._config_limit("max_data_size") + 1, unit="rows")
    with _config_no_mt(True), contextlib.nullcontext() if limited else _no_max_data_size():
        return call()


def _gextract_2d_single_python(
    track: str, col_name: str, intervals: pd.DataFrame, band: tuple[int, int] | None
) -> pd.DataFrame | None:
    """Pure-Python reference implementation of 2D bare-track extract.

    Kept for parity tests against the C++ fast path. Not used in production.

    COMPUTED tracks (R's ``GenomeTrackComputed``) hit a different per-rect
    emit path: each stored ``Computed_val<float>`` is clipped to the
    intersection of the query rect and (if present) the band, then the
    cached value is *recomputed* via the Computer2D mirroring R's
    ``Computed_val::val(rect, [band])``.  Pymisha emits the clipped coords
    and the recomputed value to match R.
    """
    from ._computer2d import (
        DiagonalBand as _DBand,
    )
    from ._computer2d import (
        Rectangle as _Rect,
    )
    from ._computer2d import (
        load_computer_from_header,
        recompute_or_cached,
    )
    from ._quadtree import (
        SIGNATURE_COMPUTED,
        open_2d_pair,
        query_2d_track_opened,
    )
    from .tracks import _track_core_info

    intervals = _with_canonical_chroms(intervals)   # the database's names, as the C++ path gives
    track_path = _pymisha.pm_track_path(track)
    info = _track_core_info(track, brief=True)
    is_points = info.get("type") == "points"
    is_computed = info.get("type") == "computed"
    band_obj = _DBand(int(band[0]), int(band[1])) if band is not None else None

    # Group intervals by (chrom1, chrom2) to open each file only once.
    chrom_pair_intervals = _group_intervals_by_chrom_pair(intervals)

    rows = []
    for (c1, c2), interval_list in chrom_pair_intervals.items():
        pair = open_2d_pair(track_path, c1, c2)
        if pair is None:
            continue

        file_is_points, num_objs, data, root_chunk_fpos, close_fn = pair
        try:
            if num_objs == 0:
                continue

            # COMPUTED: parse the Computer2D header once per chrom-pair so the
            # per-rect recompute can call computer.compute(clipped_rect, band).
            computer = None
            if is_computed:
                import struct as _struct
                if _struct.unpack_from("<i", data, 0)[0] == SIGNATURE_COMPUTED:
                    computer = load_computer_from_header(data)

            for interval_idx, s1, e1, s2, e2 in interval_list:
                objs = query_2d_track_opened(
                    data,
                    file_is_points,
                    num_objs,
                    root_chunk_fpos,
                    s1,
                    s2,
                    e1,
                    e2,
                    band=band,
                )
                for obj in objs:
                    if is_points:
                        ox, oy, val = obj
                        rows.append((c1, ox, ox + 1, c2, oy, oy + 1, float(val), interval_idx))
                    else:
                        ox1, oy1, ox2, oy2, val = obj
                        if computer is not None:
                            # Clip the stored rect to the query rect, then to
                            # the diagonal band (R's shrink2intersected); recompute
                            # via the Computer2D mirroring R's val(rect, band).
                            cx1 = max(int(ox1), int(s1))
                            cy1 = max(int(oy1), int(s2))
                            cx2 = min(int(ox2), int(e1))
                            cy2 = min(int(oy2), int(e2))
                            query_rect = _Rect(cx1, cy1, cx2, cy2)
                            if band_obj is not None and band_obj.active:
                                query_rect = band_obj.shrink2intersected(query_rect)
                            stored_rect = _Rect(int(ox1), int(oy1), int(ox2), int(oy2))
                            new_val = recompute_or_cached(
                                stored_rect, float(val), query_rect, computer, band_obj,
                            )
                            rows.append(
                                (c1, query_rect.x1, query_rect.x2,
                                 c2, query_rect.y1, query_rect.y2,
                                 float(new_val), interval_idx)
                            )
                        else:
                            rows.append((c1, ox1, ox2, c2, oy1, oy2, float(val), interval_idx))
        finally:
            close_fn()

    if not rows:
        return None

    result = _pandas.DataFrame(
        rows,
        columns=[
            "chrom1",
            "start1",
            "end1",
            "chrom2",
            "start2",
            "end2",
            col_name,
            "intervalID",
        ],
    )
    return _sort_by_chrom(result, ["chrom1", "start1", "chrom2", "start2", "intervalID"])


def _gextract_2d_single(
    track: str,
    col_name: str,
    intervals: pd.DataFrame,
    band: tuple[int, int] | None,
    *,
    _verified: bool = False,
) -> pd.DataFrame | None:
    """Extract objects from a 2D track via the native C++ binding.

    Returns a DataFrame with chrom1/start1/end1/chrom2/start2/end2/<col_name>/
    intervalID columns, sorted by (chrom1, start1, chrom2, start2, intervalID).
    Returns None if no objects intersect any interval.

    ``_verified=True`` says the caller already ran ``_verify_2d_intervals`` on
    this exact frame, or built it so that it cannot fail (``_apply_2d_shifts``
    clamps).  Internal only.  Validation costs ~0.27 ms per call regardless of
    row count, and a streamed job pays it once per row on top of the caller's
    own check.
    """
    from .intervals import _chrom_id_map, _verify_2d_intervals
    from .tracks import _track_core_info

    n = len(intervals)
    if n == 0:
        return None

    # R parity: validate here too (not just in the caller, _gextract_2d) so
    # direct callers of this function -- it is exercised directly by
    # test_extract_2d_fast.py and test_2d_band_cpp.py -- are covered as well.
    # _gextract_2d passes _verified=True: it validates the scope itself, and
    # the shifted frames it derives are clamped by construction, so they pass
    # this check rather than being rejected by it (R clamps a shifted iterator
    # rectangle; it does not reject one).
    if not _verified:
        _verify_2d_intervals(intervals)

    # COMPUTED 2D tracks: the C++ pm_extract_2d has no Computer2D dispatcher
    # port yet.  Read the per-rect cached value via the pure-Python path
    # which uses _quadtree.open_2d_pair (signature -11 aware).  Per-rect
    # recompute fallback (when a query doesn't exactly match a stored rect)
    # is handled inside _gextract_2d_single_python via the same data
    # structures that already read the cached `Computed_val.v`.
    # Only the probe is guarded: `track` may be an expression rather than a
    # track name.  The read itself must not be, or a genuine failure falls
    # through to a C++ path that cannot serve COMPUTED tracks at all.
    try:
        # (a name that is not a track would be looked for on disk by the error of pm_track_info)
        _is_computed = (_pymisha.pm_track_path(track) is not None
                        and _track_core_info(track, brief=True).get("type") == "computed")
    except (_pymisha.error, ValueError):
        # *track* is an expression rather than a track name.
        _logger.debug("no track info for %r; not a COMPUTED track", track, exc_info=True)
        _is_computed = False
    if _is_computed:
        return _gextract_2d_single_python(track, col_name, intervals, band)

    # chromosome ids by name, an alias (such as "1" for chr1) included
    intervals = _with_canonical_chroms(intervals)
    cmap = _chrom_id_map()
    chrom1_ids = (
        _pandas.Series(_chrom_names(intervals["chrom1"], "chrom1").to_numpy())
        .map(cmap)
        .fillna(-1)
        .astype(_numpy.int32)
        .to_numpy()
    )
    chrom2_ids = (
        _pandas.Series(_chrom_names(intervals["chrom2"], "chrom2").to_numpy())
        .map(cmap)
        .fillna(-1)
        .astype(_numpy.int32)
        .to_numpy()
    )

    intervals_dict = {
        "chrom1": chrom1_ids,
        "start1": intervals["start1"].to_numpy(dtype=_numpy.int64),
        "end1":   intervals["end1"].to_numpy(dtype=_numpy.int64),
        "chrom2": chrom2_ids,
        "start2": intervals["start2"].to_numpy(dtype=_numpy.int64),
        "end2":   intervals["end2"].to_numpy(dtype=_numpy.int64),
    }

    result = _forked_2d(lambda: _pymisha.pm_extract_2d(track, intervals_dict, band))
    if result is None:
        return None

    # Vectorized reverse chromid -> name lookup for output columns.
    id2name = {v: k for k, v in cmap.items()}
    c1_series = _pandas.Series(result["chrom1"]).astype("int64")
    c2_series = _pandas.Series(result["chrom2"]).astype("int64")
    chrom1_names = c1_series.map(id2name).fillna(c1_series.astype(str)).to_numpy()
    chrom2_names = c2_series.map(id2name).fillna(c2_series.astype(str)).to_numpy()

    out = _pandas.DataFrame({
        "chrom1": chrom1_names,
        "start1": result["start1"],
        "end1":   result["end1"],
        "chrom2": chrom2_names,
        "start2": result["start2"],
        "end2":   result["end2"],
        col_name: result["value"],
        "intervalID": result["intervalID"],
    })
    return _sort_by_chrom(out, ["chrom1", "start1", "chrom2", "start2", "intervalID"])


_2D_VTRACK_FUNCS = {
    "avg",
    "mean",
    "area",
    "weighted.sum",
    "min",
    "max",
    "exists",
    "size",
    "first",
    "last",
    "sample",
    "quantile",
    "global.percentile",
}
_2D_AGG_FUNCS = {"area", "weighted.sum", "min", "max", "avg"}
_2D_OBJECT_FUNCS = {"exists", "size", "first", "last", "sample", "quantile"}

# Funcs supported by PMTrackExpression2DVars::add_var (C++ scanner).
# Verified by reading src/PMTrackExpression2DVars.cpp::parse_func.
# "mean" is an alias for "avg" and is normalised below.
# Object-level funcs (_2D_OBJECT_FUNCS) use query_objects per cell
# inside set_vars_batch; global.percentile is deferred.
_SCANNER_2D_FUNCS = {
    "area", "weighted.sum", "min", "max", "avg", "mean",
    *_2D_OBJECT_FUNCS,
}


def _refuse_2d_filter(vtrack_name: str, cfg: Any) -> None:
    """R's error for a filter (gvtrack_filter) on a virtual track of a 2D track."""
    if cfg.get("filter") is not None:
        raise ValueError(f"Virtual track {vtrack_name}: Filters are not yet supported for 2D tracks")


def _resolve_2d_vtrack_var(expr: str) -> tuple[str, str, object, int, int, int, int] | None:
    """Resolve a 2D vtrack expression to (physical_track, func, params, ss1, es1, ss2, es2).

    Returns None when the expression is not a vtrack, or is a vtrack that
    cannot be routed through the C++ scanner in this release (unsupported func,
    compound source, non-string source, dim-projected 1D vtrack, or source
    that is not a 2D track).

    Supported: single-source 2D reducing vtracks with func in
    ``_SCANNER_2D_FUNCS`` (area/weighted.sum/min/max/avg + _2D_OBJECT_FUNCS),
    with optional per-var 2D shifts (sshift1/eshift1/sshift2/eshift2).
    ``global.percentile`` is not scanner-supported and returns None.
    """
    cfg = _shared._VTRACKS.get(expr)
    if cfg is None:
        return None  # not a vtrack at all

    # Dim-projected vtracks (dim=1 or dim=2) are 1D tracks viewed in 2D context.
    # They are not backed by a 2D source track and cannot use the 2D scanner.
    if cfg.get("dim") is not None:
        return None

    func = str(cfg.get("func", "avg")).lower()
    # Normalise "mean" -> "avg" to match C++ scanner expectations.
    if func == "mean":
        func = "avg"

    if func not in _SCANNER_2D_FUNCS:
        return None  # global.percentile not scanner-supported (deferred)

    src = cfg.get("src")
    if not isinstance(src, str):
        return None  # DataFrame source or compound — not a single named 2D track

    # Verify the source is actually a 2D track (not 1D dense/fixedbin/etc.).
    from .tracks import _track_core_info, gtrack_exists

    if not gtrack_exists(src):
        return None  # an intervals set (its error would look for the name on disk)
    try:
        info = _track_core_info(src, brief=True)
    except (_pymisha.error, ValueError):
        _logger.debug("no track info for vtrack source %r; not scanner-eligible", src,
                      exc_info=True)
        return None
    if int(info.get("dimensions", 1) or 1) != 2:
        return None  # 1D source track; can't use 2D scanner
    _refuse_2d_filter(expr, cfg)
    if info.get("type") == "computed":
        return None  # C++ scanner has no Computer2D port yet

    # 1D iterator shifts (sshift/eshift, no axis suffix) are invalid on a
    # 2D-source vtrack -- the legacy path rejects them with the same message;
    # mirror that here so the scanner path also raises instead of silently
    # ignoring the shifts.
    if int(cfg.get("sshift", 0) or 0) != 0 or int(cfg.get("eshift", 0) or 0) != 0:
        raise ValueError(
            f"2D extraction for virtual track '{expr}' does not support "
            "1D iterator shifts"
        )

    params = cfg.get("params")
    sshift1 = int(cfg.get("sshift1", 0) or 0)
    eshift1 = int(cfg.get("eshift1", 0) or 0)
    sshift2 = int(cfg.get("sshift2", 0) or 0)
    eshift2 = int(cfg.get("eshift2", 0) or 0)
    return (src, func, params, sshift1, eshift1, sshift2, eshift2)


def _resolve_2d_vtrack_source(vtrack_name: str) -> tuple[str, dict[str, int], str]:
    """Resolve a 2D-capable virtual track to its backing 2D physical track.

    Returns
    -------
    tuple of (str, dict, str)
        The physical track name, a dict with 2D shift values
        ``{"sshift1": int, "eshift1": int, "sshift2": int, "eshift2": int}``,
        and the aggregation function name (``"mean"`` is normalized to ``"avg"``).
    """
    from .tracks import _track_core_info, _track_dims

    cfg = _shared._VTRACKS.get(vtrack_name)
    if cfg is None:
        raise ValueError(f"Unknown virtual track '{vtrack_name}'")

    # R's messages: sequence, interval and value based vtracks and 1D track sources need dim=
    src = cfg.get("src")
    if not isinstance(src, str) or _is_set_source(src):
        raise ValueError(f"Virtual track {vtrack_name}: 2D iterator is used without explicit dimension projection")

    dims = _track_dims(src)
    if dims == 0:
        _track_core_info(src, brief=True)    # its error for a missing track
    if dims != 2:
        raise ValueError(
            f"Virtual track {vtrack_name}: 2D iterator is applied to a 1D track {src} "
            "without explicit dimension projection"
        )

    func = str(cfg.get("func", "avg")).lower()
    params = cfg.get("params")
    if func not in _2D_VTRACK_FUNCS:
        raise ValueError(
            f"2D extraction for virtual track '{vtrack_name}': "
            f"unsupported function '{func}' (supported: {sorted(_2D_VTRACK_FUNCS)})"
        )
    if params is not None and func != "quantile":
        raise ValueError(f"2D extraction for virtual track '{vtrack_name}' does not support params")
    if int(cfg.get("sshift", 0) or 0) != 0 or int(cfg.get("eshift", 0) or 0) != 0:
        raise ValueError(f"2D extraction for virtual track '{vtrack_name}' does not support 1D iterator shifts")
    _refuse_2d_filter(vtrack_name, cfg)

    # Normalize "mean" → "avg"
    if func == "mean":
        func = "avg"

    shifts = {
        "sshift1": int(cfg.get("sshift1", 0) or 0),
        "eshift1": int(cfg.get("eshift1", 0) or 0),
        "sshift2": int(cfg.get("sshift2", 0) or 0),
        "eshift2": int(cfg.get("eshift2", 0) or 0),
    }
    return src, shifts, func


def _maybe_load_2d_intervals_set(
    intervals: pd.DataFrame | str,
    exprs: list[str],
    iterator: Iterator | str,
    band: tuple[int, int] | tuple[float, float] | None,
) -> pd.DataFrame | str:
    """Load named interval sets only when we likely need a 2D scope."""
    if not isinstance(intervals, str):
        return intervals

    should_try = band is not None
    if not should_try and isinstance(iterator, str):
        from .tracks import _track_core_info, gtrack_exists

        if gtrack_exists(iterator):
            info = _track_core_info(iterator, brief=True)
            should_try = int(info.get("dimensions", 1) or 1) == 2

    if not should_try:
        return intervals

    from .intervals import gintervals_load

    try:
        loaded = gintervals_load(intervals)
    except (_pymisha.error, ValueError):
        # Not a saved interval-set name: pass the value through untouched.
        _logger.debug("could not load %r as an interval set", intervals, exc_info=True)
        return intervals
    if _is_2d_intervals(loaded):
        return loaded
    return intervals


def _apply_2d_shifts(
    intervals: pd.DataFrame, sshift1: int, eshift1: int, sshift2: int, eshift2: int
) -> tuple[pd.DataFrame, Any]:
    """Apply 2D iterator shifts to interval coordinates, clamped to the chromosome.

    R parity: ``TrackExpressionVars::Iterator_modifier2D::transform``
    (misha/src/TrackExpressionVars.h) computes
    ``max(start + sshift, 0)`` / ``min(end + eshift, chrom_size)`` and only flags
    the rectangle ``out_of_range`` when the clamp collapses it
    (``start >= end``), in which case the variable's value is NaN
    (misha/src/TrackVarProcessor.cpp), 0 for "exists" and "size".  A shift that runs off the end of a
    chromosome is never an error in R.

    Returns ``(shifted, kept)``: ``kept`` is the positional index into
    ``intervals`` of the rows that survived the clamp, or ``None`` when every
    row survived (the common case, and the only one with no shifts at all).
    Callers must map per-row results back through ``kept`` - see
    ``_scatter_shifted_values``.
    """
    if sshift1 == 0 and eshift1 == 0 and sshift2 == 0 and eshift2 == 0:
        return intervals, None

    from .intervals import _add_alias_sizes, _chrom_sizes_for_2d_verify, _verify_2d_intervals

    np = _numpy
    start1 = _pandas.to_numeric(intervals["start1"], errors="coerce").to_numpy(dtype="float64") + sshift1
    end1 = _pandas.to_numeric(intervals["end1"], errors="coerce").to_numpy(dtype="float64") + eshift1
    start2 = _pandas.to_numeric(intervals["start2"], errors="coerce").to_numpy(dtype="float64") + sshift2
    end2 = _pandas.to_numeric(intervals["end2"], errors="coerce").to_numpy(dtype="float64") + eshift2

    if np.isnan(start1).any() or np.isnan(end1).any() or np.isnan(start2).any() or np.isnan(end2).any():
        # Defensive: every caller validates the scope before shifting it, so a
        # NaN here means the frame was never checked. Raise the normal message.
        _verify_2d_intervals(intervals)

    chrom1 = _chrom_names(intervals["chrom1"], "chrom1").to_numpy()
    chrom2 = _chrom_names(intervals["chrom2"], "chrom2").to_numpy()

    np.maximum(start1, 0.0, out=start1)
    np.maximum(start2, 0.0, out=start2)

    chrom_sizes = _chrom_sizes_for_2d_verify()
    if chrom_sizes:
        # Unknown chrom label -> no upper bound, matching the boundary check in
        # _verify_2d_intervals, which is best-effort for the same reason.
        _add_alias_sizes(chrom_sizes, [c for c in _pandas.unique(_numpy.concatenate([chrom1, chrom2]))
                                       if c not in chrom_sizes])
        size1 = np.fromiter((chrom_sizes.get(c, np.inf) for c in chrom1), dtype="float64", count=len(chrom1))
        size2 = np.fromiter((chrom_sizes.get(c, np.inf) for c in chrom2), dtype="float64", count=len(chrom2))
        np.minimum(end1, size1, out=end1)
        np.minimum(end2, size2, out=end2)

    shifted = intervals.copy()
    shifted["start1"] = start1.astype("int64")
    shifted["end1"] = end1.astype("int64")
    shifted["start2"] = start2.astype("int64")
    shifted["end2"] = end2.astype("int64")

    keep = (start1 < end1) & (start2 < end2)
    if keep.all():
        return shifted, None
    kept = np.flatnonzero(keep)
    return shifted.iloc[kept].reset_index(drop=True), kept


def _scatter_shifted_values(values: Any, kept: Any, n: int, func: str | None = None) -> Any:
    """Realign per-row values computed on a clamped shifted frame to length ``n``.

    Rows dropped by ``_apply_2d_shifts`` (the clamp collapsed the rectangle)
    get what R's ``out_of_range`` produces for the same input: 0 for the *func*
    that count objects ("exists", "size"), NaN for the others.
    """
    arr = _numpy.asarray(values, dtype=float)
    if kept is None:
        return arr
    out = _numpy.full(n, 0.0 if func in ("exists", "size") else _numpy.nan, dtype=float)
    out[kept] = arr
    return out


def _gextract_2d_vtrack_agg(
    track: str, col_name: str, intervals: pd.DataFrame, band: tuple[int, int] | None, func: str
) -> pd.DataFrame:
    """Extract aggregated stats from a 2D track for 2D intervals.

    Returns one row per query interval with the aggregated value.

    Parameters
    ----------
    track : str
        Physical 2D track name.
    col_name : str
        Column name for the aggregated value in the output DataFrame.
    intervals : DataFrame
        2D intervals with chrom1/start1/end1/chrom2/start2/end2 columns.
    band : tuple of (int, int) or None
        Diagonal band filter ``(d1, d2)``.
    func : str
        Aggregation function: ``"area"``, ``"weighted.sum"``, ``"min"``,
        ``"max"``, or ``"avg"``.

    Returns
    -------
    DataFrame
        One row per query interval with columns: chrom1, start1, end1,
        chrom2, start2, end2, <col_name>, intervalID.
    """
    from ._quadtree import open_2d_pair, query_2d_track_stats_batch

    track_path = _pymisha.pm_track_path(track)

    n = len(intervals)
    # A rect that meets no cell, or a pair the track has no file for, has area 0
    # and NaN for the rest, as in R (StatQuadTreeCached::get_stat and
    # GenomeTrackRects::read_interval).
    values = _numpy.full(n, 0.0 if func == "area" else _numpy.nan, dtype=float)

    # Group intervals by (chrom1, chrom2) to open each file only once.
    chrom_pair_intervals = _group_intervals_by_chrom_pair(intervals)

    for (c1, c2), interval_list in chrom_pair_intervals.items():
        pair = open_2d_pair(track_path, c1, c2)
        if pair is None:
            # No data for this chrom pair.
            continue

        file_is_points, num_objs, data, root_chunk_fpos, close_fn = pair
        try:
            if num_objs == 0:
                continue

            # Build batch query rectangles: (N, 4) int64 array
            # Query rect coords: (s1, s2, e1, e2) maps to (qx1, qy1, qx2, qy2)
            m = len(interval_list)
            rects = _numpy.empty((m, 4), dtype=_numpy.int64)
            indices = _numpy.empty(m, dtype=int)
            for j, (interval_idx, s1, e1, s2, e2) in enumerate(interval_list):
                rects[j, 0] = s1
                rects[j, 1] = s2
                rects[j, 2] = e1
                rects[j, 3] = e2
                indices[j] = interval_idx

            batch = query_2d_track_stats_batch(
                data,
                file_is_points,
                num_objs,
                root_chunk_fpos,
                rects,
                band=band,
            )

            # area counts every cell, NaN ones too; the rest skip NaN cells and are
            # NaN when no cell with a value is met (R misha a3a27ed3)
            occ = batch["occupied_area"]
            valued = occ - batch["nan_area"]
            for j in range(m):
                idx = indices[j]
                if func == "area":
                    values[idx] = float(occ[j])
                    continue
                if valued[j] == 0:
                    continue
                if func == "weighted.sum":
                    values[idx] = float(batch["weighted_sum"][j])
                elif func == "min":
                    values[idx] = float(batch["min_val"][j])
                elif func == "max":
                    values[idx] = float(batch["max_val"][j])
                elif func == "avg":
                    values[idx] = _numpy.float32(float(batch["weighted_sum"][j]) / float(valued[j]))
        finally:
            close_fn()

    return _pandas.DataFrame(
        {
            "chrom1": intervals["chrom1"].to_numpy(),
            "start1": intervals["start1"].values,
            "end1": intervals["end1"].values,
            "chrom2": intervals["chrom2"].to_numpy(),
            "start2": intervals["start2"].values,
            "end2": intervals["end2"].values,
            col_name: values,
            "intervalID": _numpy.arange(n, dtype=int),
        }
    )


def _gextract_2d_vtrack_objects_python(
    track: str, col_name: str, intervals: pd.DataFrame, band: tuple[int, int] | None, func: str
) -> pd.DataFrame:
    """Pure-Python reference implementation of 2D object-level reduction.

    Kept for parity tests against the C++ fast path. Not used in production.
    """

    from ._quadtree import open_2d_pair, query_2d_track_opened
    from .tracks import _track_core_info

    intervals = _with_canonical_chroms(intervals)   # the database's names, as the C++ path gives
    track_path = _pymisha.pm_track_path(track)
    info = _track_core_info(track, brief=True)
    is_points = info.get("type") == "points"

    n = len(intervals)
    # exists and size default to 0 (no objects = definite answer),
    # while first/last/sample default to NaN (no objects = undefined).
    values = _numpy.zeros(n, dtype=float) if func in ("exists", "size") else _numpy.full(n, _numpy.nan, dtype=float)

    # Group intervals by (chrom1, chrom2) to open each file only once.
    chrom_pair_intervals = _group_intervals_by_chrom_pair(intervals)

    for (c1, c2), interval_list in chrom_pair_intervals.items():
        pair = open_2d_pair(track_path, c1, c2)
        if pair is None:
            continue

        file_is_points, num_objs, data, root_chunk_fpos, close_fn = pair
        try:
            if num_objs == 0:
                continue

            for interval_idx, s1, e1, s2, e2 in interval_list:
                objs = query_2d_track_opened(
                    data,
                    file_is_points,
                    num_objs,
                    root_chunk_fpos,
                    s1,
                    s2,
                    e1,
                    e2,
                    band=band,
                )

                if func == "exists":
                    values[interval_idx] = 1.0 if len(objs) > 0 else 0.0
                elif func == "size":
                    values[interval_idx] = float(len(objs))
                elif len(objs) == 0:
                    # first, last, sample: NaN when no objects
                    pass
                elif func == "first":
                    val = objs[0][2] if is_points else objs[0][4]
                    values[interval_idx] = float(val)
                elif func == "last":
                    val = objs[-1][2] if is_points else objs[-1][4]
                    values[interval_idx] = float(val)
                elif func == "sample":
                    chosen = objs[int(_numpy.random.randint(len(objs)))]  # numpy's global generator
                    val = chosen[2] if is_points else chosen[4]
                    values[interval_idx] = float(val)
        finally:
            close_fn()

    return _pandas.DataFrame(
        {
            "chrom1": intervals["chrom1"].to_numpy(),
            "start1": intervals["start1"].values,
            "end1": intervals["end1"].values,
            "chrom2": intervals["chrom2"].to_numpy(),
            "start2": intervals["start2"].values,
            "end2": intervals["end2"].values,
            col_name: values,
            "intervalID": _numpy.arange(n, dtype=int),
        }
    )


def _gextract_2d_vtrack_objects(
    track: str, col_name: str, intervals: pd.DataFrame, band: tuple[int, int] | None, func: str,
    percentile: float = 0.5,
) -> pd.DataFrame:
    """Reduce a 2D track to a per-interval scalar via object-level funcs.

    Calls the native C++ binding ``pm_extract_2d_objects``. Returns one row
    per input interval with the computed value. Defaults: exists/size -> 0.0,
    first/last/sample/quantile -> NaN. ``percentile`` is that of "quantile".
    """
    from .intervals import _chrom_id_map

    if func not in _2D_OBJECT_FUNCS:
        raise ValueError(
            f"_gextract_2d_vtrack_objects: unknown func '{func}' "
            f"(expected one of {sorted(_2D_OBJECT_FUNCS)})"
        )

    n = len(intervals)
    if n == 0:
        return _pandas.DataFrame(
            {
                "chrom1": intervals["chrom1"].to_numpy(),
                "start1": intervals["start1"].values,
                "end1": intervals["end1"].values,
                "chrom2": intervals["chrom2"].to_numpy(),
                "start2": intervals["start2"].values,
                "end2": intervals["end2"].values,
                col_name: _numpy.empty(0, dtype=float),
                "intervalID": _numpy.empty(0, dtype=int),
            }
        )

    # chromosome ids by name, an alias (such as "1" for chr1) included
    intervals = _with_canonical_chroms(intervals)
    cmap = _chrom_id_map()
    chrom1_ids = (
        _pandas.Series(_chrom_names(intervals["chrom1"], "chrom1").to_numpy())
        .map(cmap)
        .fillna(-1)
        .astype(_numpy.int32)
        .to_numpy()
    )
    chrom2_ids = (
        _pandas.Series(_chrom_names(intervals["chrom2"], "chrom2").to_numpy())
        .map(cmap)
        .fillna(-1)
        .astype(_numpy.int32)
        .to_numpy()
    )

    intervals_dict = {
        "chrom1": chrom1_ids,
        "start1": intervals["start1"].to_numpy(dtype=_numpy.int64),
        "end1": intervals["end1"].to_numpy(dtype=_numpy.int64),
        "chrom2": chrom2_ids,
        "start2": intervals["start2"].to_numpy(dtype=_numpy.int64),
        "end2": intervals["end2"].to_numpy(dtype=_numpy.int64),
    }

    # "sample" draws as every other random draw of the C++ layer (seeded from numpy's generator)
    result = _forked_2d(lambda: _pymisha.pm_extract_2d_objects(track, intervals_dict, band, func, 0, percentile))

    return _pandas.DataFrame(
        {
            "chrom1": intervals["chrom1"].to_numpy(),
            "start1": intervals["start1"].values,
            "end1": intervals["end1"].values,
            "chrom2": intervals["chrom2"].to_numpy(),
            "start2": intervals["start2"].values,
            "end2": intervals["end2"].values,
            col_name: result["value"],
            "intervalID": _numpy.arange(n, dtype=int),
        }
    )


def _gextract_2d_via_scanner(
    exprs: list[str],
    intervals: pd.DataFrame,
    policy: FixedRectPolicy | Any,
    *,
    colnames: list[str] | None,
    band: tuple[int, int] | None,
    resolved_vars: list[tuple[str, str, object, int, int, int, int]] | None = None,
    iterator_intervals: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Run a 2D extract through pm_extract_2d_scanner (Intervals, FixedRect, TrackRects, or CartesianGrid).

    Supports bare 2D track names as expressions and, when ``resolved_vars`` is
    provided, reducing 2D vtracks.  Each bare track defaults to "avg".

    Parameters
    ----------
    resolved_vars : list of (physical_track, func, params, ss1, es1, ss2, es2) or None
        When provided, one entry per expression.  The physical_track, func, and
        shifts are passed directly to the C++ scanner, params (the percentile) with "quantile".
        When None, all ``exprs`` are treated as bare physical track names with
        "avg" aggregation and zero shifts.
    iterator_intervals : DataFrame or None
        The 2D intervals of an intervals iterator (``IntervalsPolicy``), cut by
        the scope as R cuts them. None makes the scope itself the iterator.

    Returns a DataFrame with chrom1, start1, end1, chrom2, start2, end2,
    <colname>, intervalID columns - matching the shape returned by the
    regular _gextract_2d path. Rows come in the order R's 2D iterator walks
    them, and intervalID is the 1-based row of the scope interval a row comes
    from, as in R.
    """
    args = _scanner_2d_args(exprs, intervals, policy, colnames=colnames, band=band, resolved_vars=resolved_vars,
                            iterator_intervals=iterator_intervals)
    return _scanner_2d_frame(_forked_2d(lambda: _pymisha.pm_extract_2d_scanner(*args)), args[3])


def _scanner_2d_args(
    exprs: list[str],
    intervals: pd.DataFrame,
    policy: FixedRectPolicy | Any,
    *,
    colnames: list[str] | None,
    band: tuple[int, int] | None,
    resolved_vars: list[tuple[str, str, object, int, int, int, int]] | None = None,
    iterator_intervals: pd.DataFrame | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[tuple[Any, ...]], list[str], tuple[int, int] | None]:
    """The arguments of pm_extract_2d_scanner (and of pm_scan_2d_open) for those of
    :func:`_gextract_2d_via_scanner`: the iterator policy, the scope, the variables, the names of
    their columns and the band."""
    from ._iterator_policy import CartesianGridSpec, FixedRectPolicy, IntervalsPolicy, TrackRectsPolicy
    from .intervals import _chrom_id_map

    exprs_list = list(exprs)

    # Build (track, func, ss1, es1, ss2, es2[, param]) tuples for the C++ scanner.
    vars_list: list[tuple[Any, ...]]
    if resolved_vars is not None:
        # Caller supplied (physical_track, func, params, ss1, es1, ss2, es2).
        vars_list = [
            (track, func, ss1, es1, ss2, es2, *([_quantile_param({"params": params})] if func == "quantile" else []))
            for (track, func, params, ss1, es1, ss2, es2) in resolved_vars
        ]
    else:
        # Bare physical track names: default aggregation is "avg", no shifts.
        vars_list = [(expr, "avg", 0, 0, 0, 0) for expr in exprs_list]

    if colnames is None:
        colnames_list = list(exprs_list)
    elif isinstance(colnames, str):
        colnames_list = [colnames]
    else:
        colnames_list = list(colnames)

    # Build the policy dict for the C++ binding.
    policy_dict: dict[str, Any]
    if isinstance(policy, IntervalsPolicy):
        policy_dict = {"kind": "intervals"}
        if iterator_intervals is not None:
            policy_dict["intervals"] = _2d_frame_to_scanner_dict(iterator_intervals)
    elif isinstance(policy, TrackRectsPolicy):
        policy_dict = {
            "kind": "track_rects",
            "track_name": policy.track_name,
        }
    elif isinstance(policy, FixedRectPolicy):
        policy_dict = {
            "kind": "fixed_rect",
            "width": int(policy.width),
            "height": int(policy.height),
        }
    elif isinstance(policy, CartesianGridSpec):
        from .intervals import _normalize_chroms

        cmap = _chrom_id_map()

        def _df_to_intervals_dict(df: pd.DataFrame | None) -> dict[str, Any] | None:
            if df is None:
                return None
            # Normalize chr-prefix to match the DB's storage convention; see the
            # rationale on the IntervalsPolicy / TrackRectsPolicy chrom mapping
            # block below.
            chrom_strs = _normalize_chroms(_chrom_names(df["chrom"]).tolist())
            chromids = _numpy.array(
                [cmap.get(c, -1) for c in chrom_strs], dtype=_numpy.int32
            )
            return {
                "chrom": chromids,
                "start": df["start"].to_numpy(dtype=_numpy.int64),
                "end":   df["end"].to_numpy(dtype=_numpy.int64),
            }

        # `expansion2` is typed `object` on the dataclass; `__post_init__`
        # always normalizes it to a tuple (mirroring `expansion1`), so it is
        # safe to feed straight to numpy here.
        expansion2_tuple = cast(tuple, policy.expansion2)
        policy_dict = {
            "kind":         "cartesian_grid",
            "intervals1":   _df_to_intervals_dict(cast("pd.DataFrame | None", policy.intervals1)),
            "expansion1":   _numpy.array(list(policy.expansion1), dtype=_numpy.int64),
            "intervals2":   _df_to_intervals_dict(cast("pd.DataFrame | None", policy.intervals2)),
            "expansion2":   (
                _numpy.array(list(expansion2_tuple), dtype=_numpy.int64)
                if policy.intervals2 is not None
                else None
            ),
            "min_band_idx": policy.min_band_idx,
            "max_band_idx": policy.max_band_idx,
        }
    else:
        raise TypeError(f"Unsupported iterator policy: {type(policy)!r}")

    # Convert chrom name strings to chromid integers for the scope dict.
    # ``_normalize_chroms`` first maps the input to the DB's storage convention
    # (e.g. ``chr1 -> 1`` or vice versa), so callers passing the wrong prefix
    # don't end up with ``chromid=-1`` -- which combined with a registered
    # vtrack would crash the C++ scanner with ``std::bad_alloc``.
    scope_dict = _2d_frame_to_scanner_dict(intervals)

    band_arg = (int(band[0]), int(band[1])) if band is not None else None
    return policy_dict, scope_dict, vars_list, colnames_list, band_arg


def _scanner_2d_frame(result: dict[str, Any], colnames_list: list[str], interval_id: bool = True) -> pd.DataFrame:
    """The rows pm_extract_2d_scanner or pm_scan_2d_next returned, as a DataFrame; without the
    intervalID column if interval_id is False."""
    from .intervals import _chrom_id_map

    cmap = _chrom_id_map()
    # The map uses consecutive IDs in database order, with -1 for unknown chromosomes
    names = [*cmap, "-1"]

    def chrom_column(ids: Any) -> Any:
        unknown = ids < 0
        return _shared._names_column(names, _numpy.where(unknown, len(names) - 1, ids) if unknown.any() else ids)

    # one dict, in the order of the columns: a column of a name used before replaces that one
    cols: dict[str, Any] = {
        "chrom1": chrom_column(result["_chrom1"]),
        "start1": result["_start1"],
        "end1":   result["_end1"],
        "chrom2": chrom_column(result["_chrom2"]),
        "start2": result["_start2"],
        "end2":   result["_end2"],
    }
    for name in colnames_list:
        cols[name] = result[name]
    if interval_id:
        cols["intervalID"] = _numpy.asarray(result["_scope_idx"], dtype=int) + 1
    # The frame takes the arrays themselves (they are nobody else's) instead of copies of them,
    # which would hold the rows twice.
    result.clear()
    return _pandas.DataFrame(cols, copy=False)


class _Kept2DRows:
    """The rows kept of the parts of _scan_2d_parts, in arrays that grow in place: a list of the
    arrays of each part, joined at the end, holds every row twice, and the C library keeps the
    memory of the freed parts. interval_id: the scope index of the rows is kept too, for the
    intervalID column."""

    _COORDS = ("_chrom1", "_start1", "_end1", "_chrom2", "_start2", "_end2")

    def __init__(self, interval_id: bool = True) -> None:
        self.interval_id = interval_id
        self.rows = 0
        self._cols: dict[str, Any] = {}

    def add(self, part: dict[str, Any], keep: Any = None, **columns: Any) -> None:
        """The rows of *part* that the mask *keep* picks (all of them if None), with *columns*:
        arrays of a value per kept row, the same names at every call."""
        keys = [*self._COORDS, *(["_scope_idx"] if self.interval_id else [])]
        new = {k: part[k] if keep is None else part[k][keep] for k in keys}
        new.update(columns)
        n = len(new["_start1"])
        if not n:
            return
        for k, values in new.items():
            col = self._cols.get(k)
            if col is None:
                col = self._cols[k] = _numpy.empty(0, dtype=_numpy.asarray(values).dtype)
            if self.rows + n > len(col):
                size = self.rows + n + self.rows // 4
                _shared._check_memory("gextract", size - len(col), col.itemsize, "values", chroms=False)
                col.resize(size, refcheck=False)
            col[self.rows:self.rows + n] = values
        self.rows += n

    def frame(self, colnames_list: list[str]) -> pd.DataFrame | None:
        """The rows as _scanner_2d_frame gives them, None if there is none. The arrays are given
        to the frame."""
        if not self.rows:
            return None
        for col in self._cols.values():
            col.resize(self.rows, refcheck=False)
        cols, self._cols, self.rows = self._cols, {}, 0
        return _scanner_2d_frame(cols, colnames_list, self.interval_id)


# The rows of a part of _scan_2d_parts: a multiple of any usual CONFIG['eval_buf_size'], about 100 MB
_SCAN_2D_PART_ROWS = 1_000_000


def _scan_2d_parts(
    exprs: list[str],
    intervals: pd.DataFrame,
    iterator: Iterator | str = None,
    colnames: list[str] | None = None,
    band: tuple[int, int] | tuple[float, float] | None = None,
    values: bool = True,
    logical: bool = False,
) -> collections.abc.Generator[dict[str, Any], None, None] | None:
    """The rows of ``_gextract_2d(exprs, intervals, iterator, colnames, band)`` a part at a time,
    as the dicts of ``pm_scan_2d_next`` (see _scanner_2d_frame), so that a caller which reduces
    them, or writes them, holds one part: a whole chromosome pair of a contact map has 1e8 rows.

    None, for the caller to call _gextract_2d instead, unless the objects of a 2D track are the
    iterator and the C++ scanner evaluates every expression, or every track and virtual track of
    expressions whose value for a row does not depend on the other rows (_rowwise_2d_expr): those
    are evaluated a part at a time (logical: see compile_safe_expression). The scan runs in one
    process. For
    several chromosome pairs, which _gextract_2d splits between processes that hand over all their
    rows, it is used only when the expressions are statistics of the iterated track itself: the
    scanner takes them from the objects, faster than the processes hand them over. A virtual
    track that draws random numbers ("sample", "quantile" over its limit) is left to _gextract_2d,
    whose one call draws them in one stream.

    values=False: the coordinates only."""
    from ._iterator_policy import TrackRectsPolicy
    from .intervals import _verify_2d_intervals
    from .tracks import _track_core_info, gtrack_exists

    band = _validate_band(band)
    if len(intervals) == 0:
        return None
    if iterator is None:
        if _scanner_for_intervals_enabled():
            return None
        sources = _expr_2d_track_sources(exprs)
        track = next(iter(sources)) if len(sources) == 1 else None
    else:
        track = iterator if isinstance(iterator, str) else None
    try:
        if (track is None or not gtrack_exists(track)
                or _track_core_info(track, brief=True).get("type") not in ("rectangles", "points", "computed")):
            return None
    except (_pymisha.error, ValueError):
        return None     # _gextract_2d says what the iterator is not
    resolved = _resolve_exprs_for_scanner(exprs)
    out_names = list(colnames) if colnames is not None else list(exprs)
    scan_names = out_names
    codes: list[tuple[Any, list[str]]] | None = None
    if resolved is None:
        compound = _resolve_2d_compound_for_scanner(exprs)
        if compound is None or len(out_names) != len(exprs) or not all(_rowwise_2d_expr(e) for e, _ in compound[0]):
            return None
        scan_names = [safe for safe, _ in compound[1]]
        resolved = [spec for _, spec in compound[1]]
        if values:
            codes = _compile_2d_compound(compound[0], logical)
    if any(v[1] in ("sample", "quantile") for v in resolved):
        return None
    if not values:
        scan_names, resolved, codes = [], [], None
    if (_config_multitasking() and _effective_max_procs(CONFIG) > 1
            and not all(v[0] == track and v[1] not in _2D_OBJECT_FUNCS and not any(v[3:]) for v in resolved)):
        pairs = intervals[["chrom1", "chrom2"]].astype(str).drop_duplicates()
        if len(pairs) > 1:
            return None

    # the checks of _gextract_2d
    _verify_2d_intervals(intervals)
    if iterator is not None:
        _verify_2d_scope_no_overlaps(intervals)
    args = _scanner_2d_args(scan_names, intervals, TrackRectsPolicy(track_name=track), colnames=scan_names,
                            band=band, resolved_vars=resolved)
    buf_size = _shared._config_count("eval_buf_size", CONFIG)
    # a row of a part takes about 125 bytes, 100 more as a DataFrame
    part_rows = -(-_shared._memory_rows(_SCAN_2D_PART_ROWS, 225, 0.5) // buf_size) * buf_size

    def parts() -> collections.abc.Generator[dict[str, Any], None, None]:
        scan = _pymisha.pm_scan_2d_open(*args)
        while (part := _pymisha.pm_scan_2d_next(scan, part_rows)) is not None:
            if codes is not None:
                evaluated = _eval_2d_compound(codes, part, len(part["_start1"]))
                for safe in scan_names:
                    del part[safe]
                part.update(zip(out_names, evaluated, strict=True))
            yield part

    return parts()


def _2d_frame_to_scanner_dict(intervals: pd.DataFrame) -> dict[str, Any]:
    """2D intervals as the six arrays pm_extract_2d_scanner takes (chrom ids, -1 if unknown)."""
    from .intervals import _chrom_id_map, _normalize_chroms

    cmap = _chrom_id_map()

    def _ids(col: str) -> Any:
        # each distinct name is resolved once (a scope may have millions of rows)
        codes, uniques = _pandas.factorize(_chrom_names(intervals[col], col))
        ids = _numpy.asarray([cmap.get(c, -1) for c in _normalize_chroms(list(uniques))], dtype=_numpy.int32)
        return ids[codes]

    return {
        "chrom1": _ids("chrom1"),
        "start1": intervals["start1"].to_numpy(dtype=_numpy.int64),
        "end1": intervals["end1"].to_numpy(dtype=_numpy.int64),
        "chrom2": _ids("chrom2"),
        "start2": intervals["start2"].to_numpy(dtype=_numpy.int64),
        "end2": intervals["end2"].to_numpy(dtype=_numpy.int64),
    }


def _gextract_2d_compound_via_scanner(
    exprs: list[str],
    intervals: pd.DataFrame,
    policy: object,
    *,
    colnames: list[str] | None,
    band: tuple[int, int] | None,
    eval_specs: list[tuple[str, dict[str, str]]],
    var_specs: list[tuple[str, tuple[str, str, object, int, int, int, int]]],
    iterator_intervals: pd.DataFrame | None = None,
    logical: bool = False,
) -> pd.DataFrame:
    """Run compound 2D expressions through the C++ scanner.

    Asks the scanner for one column per unique symbol (under safe internal
    names), then evaluates each user expression over the resulting per-symbol
    arrays. ``eval_specs`` carries the rewritten expressions and the safe-name
    map produced by :func:`_resolve_2d_compound_for_scanner`; ``var_specs``
    drives the scanner with the deduped var list. ``logical``: see
    :func:`compile_safe_expression`.
    """
    safe_names = [safe for safe, _ in var_specs]
    resolved_vars = [vt for _, vt in var_specs]

    if colnames is None:
        out_names = list(exprs)
    elif isinstance(colnames, str):
        out_names = [colnames]
    else:
        out_names = list(colnames)
    if len(out_names) != len(exprs):
        raise ValueError(
            f"colnames length ({len(out_names)}) does not match exprs length ({len(exprs)})"
        )

    # Use safe names so the binding does not collide with user-facing names.
    args = _scanner_2d_args(safe_names, intervals, policy, colnames=safe_names, band=band,
                            resolved_vars=resolved_vars, iterator_intervals=iterator_intervals)
    result = _forked_2d(lambda: _pymisha.pm_extract_2d_scanner(*args))
    # The expressions over the scanner's columns, which then make way for their values: the
    # frame is built once, from the arrays themselves.
    values = _eval_2d_compound(_compile_2d_compound(eval_specs, logical), result, len(result["_start1"]))
    for safe in safe_names:
        del result[safe]
    result.update(zip(out_names, values, strict=True))
    return _scanner_2d_frame(result, out_names)


def _compile_2d_compound(eval_specs: list[tuple[str, dict[str, str]]], logical: bool) -> list[tuple[Any, list[str]]]:
    """The code of each expression of _resolve_2d_compound_for_scanner's eval_specs, with the safe
    names of its variables. logical: see compile_safe_expression."""
    codes = []
    for safe_expr, var_map in eval_specs:
        try:
            code = compile_safe_expression(safe_expr, set(var_map.keys()), logical=logical)
        except UnsafeExpressionError as exc:
            raise ValueError(
                f"2D compound expression {ns_orig(var_map, safe_expr)!r} is not safe to evaluate: {exc}"
            ) from exc
        codes.append((code, list(var_map)))
    return codes


def _eval_2d_compound(codes: list[tuple[Any, list[str]]], arrays: dict[str, Any], rows: int | None = None) -> list[Any]:
    """The value of each expression of _compile_2d_compound over the scanner's columns (by safe
    name). rows: their number, to which a value that is not an array of them is repeated, as a
    column of a DataFrame takes it."""
    out: list[Any] = []
    for code, safe_names in codes:
        ns: dict[str, Any] = {
            "np": _numpy, "numpy": _numpy,
            "abs": abs, "min": min, "max": max,
            "round": round, "float": float, "int": int, "bool": bool,
        }
        for safe in safe_names:
            ns[safe] = arrays[safe]
        with _numpy.errstate(all="ignore"):   # no numpy warnings: NaN and inf as in C++
            value = eval(code, *_eval_namespaces(ns))  # noqa: S307 - compiled+validated AST
        if rows is not None and _numpy.ndim(value) == 0:
            value = _numpy.full(rows, value)
        # expressions of one bare track give its array: each column has one of its own
        if any(value is other for other in out):
            value = value.copy()
        out.append(value)
    return out


def _rowwise_2d_expr(safe_expr: str) -> bool:
    """Whether a compound 2D expression (with safe names) gives each row the same value whichever
    rows are evaluated with it, so that the rows may be evaluated a part at a time: _elementwise,
    without the conversions that accept an array of one row only."""
    from ._safe_eval import _normalize_logical_precedence

    if not _elementwise(safe_expr):
        return False
    tree = ast.parse(_normalize_logical_precedence(safe_expr).strip(), mode="eval")
    return not any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("float", "int")
                   for node in ast.walk(tree))


def ns_orig(var_map: dict[str, str], safe_expr: str) -> str:
    """Best-effort restoration of original symbol names in a safe expression for error messages."""
    s = safe_expr
    for safe, orig in var_map.items():
        s = s.replace(safe, orig)
    return s


def _expr_2d_track_sources(exprs: list[str]) -> set[str]:
    """The 2D tracks the expressions read: bare 2D tracks and the sources of 2D vtracks."""
    from .tracks import _track_core_info, gtrack_exists

    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())
    candidates: set[str] = set()
    for e in exprs:
        _, tracks, vtracks, _ = _parse_expr_vars(e, track_names, vtrack_names)
        candidates.update(tracks)
        for vt in vtracks:
            cfg = _shared._VTRACKS.get(vt, {})
            src = cfg.get("src")
            if cfg.get("dim") is None and isinstance(src, str):
                candidates.add(src)
    sources = set()
    for name in candidates:
        try:
            if gtrack_exists(name) and int(_track_core_info(name, brief=True).get("dimensions", 1) or 1) == 2:
                sources.add(name)
        except (_pymisha.error, ValueError):
            _logger.debug("no track info for %r; not a 2D track", name, exc_info=True)
    return sources


def _gextract_2d(
    exprs: list[str],
    intervals: pd.DataFrame,
    iterator: Iterator | str = None,
    colnames: list[str] | None = None,
    band: tuple[int, int] | tuple[float, float] | None = None,
    caller_ns: dict[str, Any] | None = None,
    logical: bool = False,
) -> pd.DataFrame | None:
    """
    Extract values from 2D tracks for 2D intervals.

    For each expression (must be a simple track name), queries the per-chrom-pair
    binary files using the quad-tree reader.

    Parameters
    ----------
    band : tuple of (d1, d2), optional
        Diagonal band filter. Only objects where d1 <= (x - y) < d2 are returned.
    logical : bool
        The values of a logical expression as booleans (see compile_safe_expression).

    Returns DataFrame with columns: chrom1, start1, end1, chrom2, start2, end2,
    [expr_columns...], intervalID.
    """
    from .intervals import _verify_2d_intervals
    from .tracks import _track_core_info

    band = _validate_band(band)
    explicit_iterator = iterator is not None

    # R parity: R's IntervalConverter runs GInterval2D::verify() on every
    # converted interval; validate the scope here so every dispatch branch
    # below (scanner, vtrack aggregation, and the legacy per-track path) is
    # covered by one check instead of repeating it in each branch.
    _verify_2d_intervals(intervals)
    if len(intervals) == 0:
        return None     # no row; gextract made R's checks of an empty scope
    if explicit_iterator:
        _verify_2d_scope_no_overlaps(intervals)     # as R's scan over an explicit iterator

    # R parity: with no iterator R iterates the rects of the one 2D track the
    # expressions read - a bare track or the source of a 2D virtual track
    # (TrackExprScanner::create_expr_iterator): each object cut by the scope.
    # More than one such track is an error, raised by the legacy path below.
    if iterator is None and not _scanner_for_intervals_enabled():
        _sources = _expr_2d_track_sources(exprs)
        if len(_sources) == 1:
            iterator = next(iter(_sources))

    # A 2D interval-set name used as the iterator (not a track) is loaded to its
    # rectangles so the DataFrame branch below routes it through the scalable
    # intersect (R's intervals 2D iterator).  2D *track* iterators keep the
    # TrackRects path further down.
    if isinstance(iterator, str):
        from .tracks import gtrack_exists

        if not gtrack_exists(iterator):
            from .intervals import gintervals_exists

            if gintervals_exists(iterator):
                _loaded_iter = _maybe_load_intervals_set(iterator)
                if isinstance(_loaded_iter, pd.DataFrame) and _is_2d_intervals(_loaded_iter):
                    iterator = _loaded_iter

    # ── 2D intervals DataFrame iterator (K_INTERVALS over iterator ∩ scope) ─
    # R's TrackExpressionIntervals2DIterator walks the iterator rects in R's order
    # and cuts each by a quadtree of the scope, evaluating the expression on each
    # piece; the C++ scanner's intervals policy does the same.
    if (
        iterator is not None
        and isinstance(iterator, pd.DataFrame)
        and _is_2d_intervals(iterator)
    ):
        from ._iterator_policy import IntervalsPolicy

        # A raw 2D DataFrame iterator (as opposed to a saved interval set or
        # track name) reaches the scanner un-validated otherwise.
        _verify_2d_intervals(iterator)

        resolved = _resolve_exprs_for_scanner(exprs)
        if resolved is not None:
            df = _gextract_2d_via_scanner(
                exprs, intervals, IntervalsPolicy(),
                colnames=colnames, band=band, resolved_vars=resolved,
                iterator_intervals=iterator,
            )
            return df if len(df) else None
        compound = _resolve_2d_compound_for_scanner(exprs)
        if compound is not None:
            eval_specs, var_specs = compound
            df = _gextract_2d_compound_via_scanner(
                exprs, intervals, IntervalsPolicy(),
                colnames=colnames, band=band,
                eval_specs=eval_specs, var_specs=var_specs, logical=logical,
                iterator_intervals=iterator,
            )
            return df if len(df) else None
        # vtracks / non-routable expression: fall through to the legacy path.

    # ── FixedRect via C++ scanner (new in v0.1.75) ────────────────────────
    # A tuple/list of two positive integers means FixedRect binning.
    # Route through pm_extract_2d_scanner when expressions are bare physical
    # track names (no vtracks, no complex expressions).  If the check below
    # finds vtracks, we fall through to the regular path which will raise a
    # helpful error (vtracks not supported with iterator=(N,M) for now).
    if (
        iterator is not None
        and not isinstance(iterator, str)
        and isinstance(iterator, (tuple, list))
        and len(iterator) == 2
    ):
        from ._iterator_policy import FixedRectPolicy, parse_iterator_policy

        policy = parse_iterator_policy(iterator, intervals_is_2d=True)
        if isinstance(policy, FixedRectPolicy):
            # Route if all expressions are bare physical track names or
            # supported reducing 2D vtracks (func in _SCANNER_2D_FUNCS).
            resolved = _resolve_exprs_for_scanner(exprs)
            if resolved is not None:
                return _gextract_2d_via_scanner(
                    exprs, intervals, policy, colnames=colnames, band=band,
                    resolved_vars=resolved,
                )
            compound = _resolve_2d_compound_for_scanner(exprs)
            if compound is not None:
                eval_specs, var_specs = compound
                return _gextract_2d_compound_via_scanner(
                    exprs, intervals, policy, colnames=colnames, band=band,
                    eval_specs=eval_specs, var_specs=var_specs, logical=logical,
                )
            # Other expressions: the legacy path below, over the iterator's cells.

    # ── TrackRects via C++ scanner (new in v0.1.75) ───────────────────────
    # String iterator: validate then dispatch.
    # - 2D rectangles/points track + all-bare exprs -> TrackRects C++ scanner
    # - 2D rectangles/points track + vtracks -> fall through to legacy path
    # - 1D track -> raise ValueError (R parity: R errors here)
    # - saved interval set name -> fall through to legacy path (valid misha use)
    # - unknown name (not a track, not an interval set) -> raise ValueError
    if iterator is not None and isinstance(iterator, str):
        from .tracks import _track_core_info, gtrack_exists

        try:
            _iter_exists = gtrack_exists(iterator)
        except (_pymisha.error, ValueError):
            _logger.debug("could not test whether %r is a track", iterator, exc_info=True)
            _iter_exists = False

        if not _iter_exists:
            # Not a track: check if it's a saved interval set (valid legacy use).
            from .intervals import gintervals_exists

            try:
                _is_iset = gintervals_exists(iterator)
            except (_pymisha.error, ValueError):
                _logger.debug("could not test whether %r is an interval set", iterator,
                              exc_info=True)
                _is_iset = False

            if not _is_iset:
                raise _unknown_iterator_error(iterator)
            # It's a saved interval set: fall through to the legacy 2D dispatch.
        else:
            _iter_info = _track_core_info(iterator, brief=True)
            _iter_type = (
                _iter_info.get("type") if isinstance(_iter_info, dict)
                else getattr(_iter_info, "type", None)
            )

            if _iter_type not in ("rectangles", "points", "computed"):
                raise ValueError("1D iterator is used along with 2D intervals")

            # 2D rects/points/computed track confirmed. Route if all expressions
            # are bare physical tracks or supported reducing 2D vtracks (a
            # computed track is read in Python, so it is not among them);
            # otherwise fall through to the legacy path.
            from ._iterator_policy import TrackRectsPolicy

            resolved = _resolve_exprs_for_scanner(exprs)
            if resolved is not None:
                policy = TrackRectsPolicy(track_name=iterator)
                return _gextract_2d_via_scanner(
                    exprs, intervals, policy, colnames=colnames, band=band,
                    resolved_vars=resolved,
                )
            compound = _resolve_2d_compound_for_scanner(exprs)
            if compound is not None:
                eval_specs, var_specs = compound
                policy = TrackRectsPolicy(track_name=iterator)
                return _gextract_2d_compound_via_scanner(
                    exprs, intervals, policy, colnames=colnames, band=band,
                    eval_specs=eval_specs, var_specs=var_specs, logical=logical,
                )
            # Unsupported vtracks or non-routable compound: fall through to
            # the legacy path, which evaluates them over the iterator's cells.

    # ── CartesianGridSpec via C++ scanner (new in v0.1.76) ───────────────────
    # CartesianGridSpec passed as iterator= routes through the C++ scanner
    # when all expressions are bare physical track names.
    if iterator is not None:
        from ._iterator_policy import CartesianGridSpec

        if isinstance(iterator, CartesianGridSpec):
            resolved = _resolve_exprs_for_scanner(exprs)
            if resolved is not None:
                return _gextract_2d_via_scanner(
                    exprs, intervals, iterator, colnames=colnames, band=band,
                    resolved_vars=resolved,
                )
            compound = _resolve_2d_compound_for_scanner(exprs)
            if compound is not None:
                eval_specs, var_specs = compound
                return _gextract_2d_compound_via_scanner(
                    exprs, intervals, iterator, colnames=colnames, band=band,
                    eval_specs=eval_specs, var_specs=var_specs, logical=logical,
                )
            # Other expressions: the legacy path below, over the iterator's cells.

    # ── Intervals iterator via C++ scanner (opt-in, release 4) ───────────────
    # When PYMISHA_USE_SCANNER_FOR_INTERVALS=1 and there is no explicit iterator
    # (iterator is None), route all-bare-track extracts through the scanner
    # instead of the legacy object-enumeration bypass.  vtracks and any case
    # with a distinct iterator fall through to the legacy path unchanged.
    if _scanner_for_intervals_enabled() and iterator is None:
        from ._iterator_policy import IntervalsPolicy

        resolved = _resolve_exprs_for_scanner(exprs)
        if resolved is not None:
            return _gextract_2d_via_scanner(
                exprs, intervals, IntervalsPolicy(),
                colnames=colnames, band=band,
                resolved_vars=resolved,
            )
        compound = _resolve_2d_compound_for_scanner(exprs)
        if compound is not None:
            eval_specs, var_specs = compound
            return _gextract_2d_compound_via_scanner(
                exprs, intervals, IntervalsPolicy(),
                colnames=colnames, band=band,
                eval_specs=eval_specs, var_specs=var_specs, logical=logical,
            )
        # Unsupported vtracks or non-routable compound: fall through to legacy.

    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())

    parsed = []
    used_tracks = set()
    used_vtracks = set()
    for e in exprs:
        new_expr, expr_tracks, expr_vtracks, _ = _parse_expr_vars(e, track_names, vtrack_names)
        parsed.append((e, new_expr, expr_tracks, expr_vtracks))
        used_tracks.update(expr_tracks)
        used_vtracks.update(expr_vtracks)

    if not used_tracks and not used_vtracks and not explicit_iterator:
        if len(exprs) == 1:
            raise ValueError(_shared._with_no_tracks_hint(
                "Cannot implicitly determine iterator policy:\n"
                f'track expression "{exprs[0]}" does not contain any tracks.', exprs
            ))
        raise ValueError(_shared._with_no_tracks_hint(
            "Cannot implicitly determine iterator policy: track expressions do not contain any tracks.",
            exprs))

    for tname in used_tracks:
        info = _track_core_info(tname, brief=True)
        if int(info.get("dimensions", 1) or 1) != 2:
            if explicit_iterator:
                raise ValueError(f"2D iterator is applied to a 1D track {tname} without explicit dimension projection")
            raise ValueError(f"Track '{tname}' is not a 2D track (type: {info.get('type')})")

    # Separate vtracks into dim-projected (1D source + dim set) vs 2D vtracks.
    dim_vtracks = set()  # vtracks with dim=1 or dim=2 (1D projection)
    twod_vtracks = set()  # vtracks backed by a 2D source track

    for vt_name in used_vtracks:
        cfg = _shared._VTRACKS.get(vt_name, {})
        dim_val = cfg.get("dim")
        if dim_val is not None and dim_val != 0:
            dim_vtracks.add(vt_name)
        else:
            twod_vtracks.add(vt_name)

    vtrack_to_track = {}
    vtrack_shifts = {}
    vtrack_funcs = {}
    for vt_name in twod_vtracks:
        src, shifts, func = _resolve_2d_vtrack_source(vt_name)
        vtrack_to_track[vt_name] = src
        vtrack_shifts[vt_name] = shifts
        vtrack_funcs[vt_name] = func

    # Classify 2D vtracks: aggregation / object / percentile; any other is the
    # source's value, read as the avg over the cell.
    agg_vtracks = {vt for vt in twod_vtracks if vtrack_funcs.get(vt, "") in _2D_AGG_FUNCS}
    obj_vtracks = {vt for vt in twod_vtracks if vtrack_funcs.get(vt, "") in _2D_OBJECT_FUNCS}

    if iterator is None and len(set(used_tracks) | {vtrack_to_track[vt] for vt in twod_vtracks}) > 1:
        raise ValueError(
            "Cannot implicitly determine iterator policy: track expressions contain more than one 2D track."
        )

    coord_cols = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]

    # The iterator cells, in the order R's 2D iterator walks them, each with the
    # 1-based row of the scope interval it comes from. R evaluates every track
    # and virtual track of the expressions over each cell. With no 2D track to
    # iterate (only dim-projected 1D vtracks) the cells are the scope rows.
    if iterator is not None:
        units = _gextract_2d_units(intervals, iterator, band)
        if units is None or len(units) == 0:
            return None
    else:
        units = intervals[coord_cols].reset_index(drop=True).copy()
        units["intervalID"] = _numpy.arange(1, len(units) + 1, dtype=int)
    cells = units[coord_cols]
    n = len(units)
    values: dict[str, Any] = {}

    def _shifted_cells(shifts: dict[str, int] | None) -> tuple[pd.DataFrame, Any]:
        if not shifts:
            return cells, None
        return _apply_2d_shifts(cells, shifts["sshift1"], shifts["eshift1"], shifts["sshift2"], shifts["eshift2"])

    # Bare 2D tracks: the track's value over the cell, its avg, as R reads it.
    for tname in used_tracks:
        agg_df = _gextract_2d_vtrack_agg(tname, "v", cells, band, "avg")
        values[_expr_safe_name(tname)] = agg_df["v"].to_numpy(dtype=float)

    for vt_name in twod_vtracks:
        src_track = vtrack_to_track[vt_name]
        shifted, kept = _shifted_cells(vtrack_shifts[vt_name])
        func = vtrack_funcs[vt_name]
        if vt_name in agg_vtracks:
            vdf = _gextract_2d_vtrack_agg(src_track, "v", shifted, band, func)
        elif vt_name in obj_vtracks:
            vdf = _gextract_2d_vtrack_objects(src_track, "v", shifted, band, func,
                                              _quantile_param(_shared._VTRACKS[vt_name]))
        else:
            vdf = _gextract_2d_vtrack_agg(src_track, "v", shifted, band, "avg")
        values[_expr_safe_name(vt_name)] = _numpy.asarray(_scatter_shifted_values(vdf["v"], kept, n, func), dtype=float)

    # Dim-projected vtracks (1D source, dim=1 or dim=2): each cell projected onto the dimension.
    for vt_name in dim_vtracks:
        values[_expr_safe_name(vt_name)] = _numpy.asarray(_compute_vtrack_values(vt_name, cells), dtype=float)

    out_cols = colnames if colnames is not None else exprs
    out_df = cells.copy()
    for out_col, (orig_expr, expr_eval, expr_tracks, expr_vtracks) in zip(out_cols, parsed, strict=False):
        user_vars = _resolve_user_vars(expr_eval, caller_ns) if caller_ns else {}
        allowed_names = {
            "np",
            "numpy",
            *(_expr_safe_name(t) for t in expr_tracks),
            *(_expr_safe_name(vt) for vt in expr_vtracks),
            *user_vars.keys(),
        }
        try:
            code_obj = compile_safe_expression(expr_eval, allowed_names, logical=logical)
        except UnsafeExpressionError as exc:
            raise _shared._unsafe_expression_error(orig_expr, exc) from exc

        local_ns: dict[str, Any] = {"np": _numpy, "numpy": _numpy}
        local_ns.update(user_vars)
        for name in (*expr_tracks, *expr_vtracks):
            local_ns[_expr_safe_name(name)] = values[_expr_safe_name(name)]

        with _numpy.errstate(all="ignore"):   # no numpy warnings: NaN and inf as in C++
            vals = _numpy.asarray(eval(code_obj, *_eval_namespaces(local_ns)))  # noqa: S307 - validated
        if vals.ndim == 0:
            vals = _numpy.full(n, vals)
        # booleans stay booleans: gscreen tells them from a number
        out_df[out_col] = vals if vals.dtype == bool else vals.astype(float)

    out_df["intervalID"] = units["intervalID"].to_numpy(dtype=int)
    return out_df.reset_index(drop=True)


def _gextract_2d_units(
    intervals: pd.DataFrame,
    iterator: Any,
    band: tuple[int, int] | None,
) -> pd.DataFrame | None:
    """The cells of a 2D iterator over a 2D scope, as R's 2D iterator walks them.

    Returns the cell coordinates and, as ``intervalID``, the 1-based row of the
    scope interval each cell comes from. ``iterator`` is a 2D track name, a 2D
    interval-set name, a 2D intervals DataFrame, a ``(width, height)`` pair or
    a :class:`CartesianGridSpec`.
    """
    from ._iterator_policy import CartesianGridSpec, FixedRectPolicy, IntervalsPolicy, TrackRectsPolicy
    from .tracks import gtrack_exists

    policy: Any
    iterator_intervals = None
    if isinstance(iterator, CartesianGridSpec):
        policy = iterator
    elif isinstance(iterator, (tuple, list)) and len(iterator) == 2:
        policy = FixedRectPolicy(width=int(float(iterator[0])), height=int(float(iterator[1])))
    elif isinstance(iterator, pd.DataFrame):
        policy = IntervalsPolicy()
        iterator_intervals = iterator
    elif isinstance(iterator, str) and gtrack_exists(iterator):
        policy = TrackRectsPolicy(track_name=iterator)
    elif isinstance(iterator, str):
        loaded = _maybe_load_intervals_set(iterator)
        if not isinstance(loaded, pd.DataFrame):
            raise _unknown_iterator_error(iterator)
        if not _is_2d_intervals(loaded):
            raise ValueError(f"Invalid iterator: {iterator!r} is not a 2D track or a 2D intervals set.")
        policy = IntervalsPolicy()
        iterator_intervals = loaded
    else:
        raise ValueError(f"Invalid 2D iterator: {iterator!r}")
    return _gextract_2d_via_scanner(
        [], intervals, policy, colnames=None, band=band, resolved_vars=[],
        iterator_intervals=iterator_intervals,
    )


def giterator_intervals_2d(
    expr: str | list[str],
    intervals: pd.DataFrame | str | None = None,
    iterator: Iterator | str = None,
    colnames: str | list[str] | None = None,
    band: tuple[int, int] | None = None,
) -> collections.abc.Generator[pd.DataFrame, None, None]:
    """Iterate over 2D intervals, yielding extracted data one interval at a time.

    This is a streaming interface for 2D track extraction.  Instead of
    returning one large DataFrame for all intervals (as :func:`gextract` does),
    it yields one DataFrame per input interval, keeping peak memory low.

    Each yielded DataFrame has the same column layout as the corresponding
    :func:`gextract` result (``chrom1, start1, end1, chrom2, start2, end2,
    <expr_columns...>, intervalID``).  The ``intervalID`` reflects the
    position of the interval in the original *intervals* DataFrame
    (0-based, where :func:`gextract`'s is 1-based). R misha has no such
    function.

    Parameters
    ----------
    expr : str or list of str
        One or more track expressions to evaluate.
    intervals : DataFrame or str, optional
        2D genomic scope (``chrom1/start1/end1/chrom2/start2/end2``
        DataFrame, or a named interval-set string).  If ``None``, defaults
        to the intra-chromosomal pairs,
        ``gintervals_2d_all(mode="diagonal")``.
    iterator : int or str, optional
        Track expression iterator.  Passed through to the underlying
        extraction engine.
    colnames : str or list of str, optional
        Column names for expression values.  Must match the number of
        expressions.
    band : tuple of (int, int), optional
        Diagonal band filter ``(d1, d2)``.

    Yields
    ------
    DataFrame
        One DataFrame per input interval that produces at least one result
        row.  Intervals that match no data are silently skipped.

    See Also
    --------
    gextract : Bulk extraction (returns one DataFrame for all intervals).
    giterator_intervals : 1D iterator grid (no expression evaluation).

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervals = pm.gintervals_2d(["1", "1"], [0, 100000], [100000, 200000],
    ...                              ["1", "1"], [0, 100000], [100000, 200000])
    >>> for chunk in pm.giterator_intervals_2d("rects_track", intervals):
    ...     print(len(chunk), chunk["intervalID"].iloc[0])
    3 0
    1 1
    """
    _checkroot()

    exprs = [expr] if isinstance(expr, str) else list(expr)
    if isinstance(colnames, str):
        colnames = [colnames]

    if intervals is None:
        from .intervals import _gintervals_2d_all

        # Intra-chromosomal pairs, as when gintervals_2d_all() defaulted to
        # them. This function has no R counterpart to follow.
        intervals = _gintervals_2d_all("diagonal")

    intervals = _maybe_load_intervals_set(intervals)
    intervals = _maybe_load_2d_intervals_set(intervals, exprs, iterator, band)

    if not _is_2d_intervals(intervals):
        raise ValueError(
            "giterator_intervals_2d requires 2D intervals (columns chrom1/start1/end1/chrom2/start2/end2)."
        )

    if colnames is not None and len(colnames) != len(exprs):
        raise ValueError(f"colnames length ({len(colnames)}) must match number of expressions ({len(exprs)})")

    if len(intervals) == 0:
        return

    assert isinstance(intervals, pd.DataFrame)
    for idx in range(len(intervals)):
        single = intervals.iloc[[idx]].reset_index(drop=True)
        chunk = _gextract_2d(exprs, single, iterator=iterator, colnames=colnames, band=band)
        if chunk is not None and len(chunk) > 0:
            # Stamp the original interval index so callers can correlate
            # results back to the input DataFrame.
            chunk = chunk.copy()
            chunk["intervalID"] = idx
            yield chunk


def _is_attachable_dtype(s: pd.Series) -> tuple[bool, str]:
    """Return (ok, reason) for whether a column is supported by intervals_join='intervals'.

    Supported: int, float, bool, string/object (assumed str), category, pandas StringDtype.
    Rejected: datetime, timedelta, period, complex, lists/dicts in object columns.
    """
    # Categorical is allowed.
    if isinstance(s.dtype, pd.CategoricalDtype):
        return True, ""
    # pandas StringDtype is allowed.
    if pd.api.types.is_string_dtype(s) and not pd.api.types.is_object_dtype(s):
        return True, ""
    # Numeric + bool via kind char.
    if s.dtype.kind in {"i", "u", "f", "b"}:
        return True, ""
    # Object dtype: only allow if every non-null entry is a str.
    if s.dtype == object:
        non_null = s.dropna()
        if len(non_null) == 0 or non_null.map(lambda v: isinstance(v, str)).all():
            return True, ""
        return False, "object column contains non-string values"
    return False, f"unsupported dtype {s.dtype}"


def _apply_intervals_join(
    df: pd.DataFrame | None,
    input_intervals: pd.DataFrame | None,
    intervals_join: str,
    is_2d: bool = False,
) -> pd.DataFrame | None:
    """Post-process gextract result according to intervals_join mode.

    - 'id': no change (intervalID kept).
    - 'none': drop intervalID.
    - 'intervals': drop intervalID, attach all columns of input_intervals
      (mapped via 1-indexed intervalID), suffix conflicts with '1'.
    """
    if df is None or intervals_join == "id":
        return df
    if "intervalID" not in df.columns:
        return df  # Already processed or no intervalID emitted.
    if intervals_join == "none":
        return df.drop(columns=["intervalID"])
    if intervals_join != "intervals":
        raise ValueError(f"intervals_join must be one of 'id', 'intervals', 'none'; got {intervals_join!r}")

    if input_intervals is None or not isinstance(input_intervals, pd.DataFrame):
        # No DataFrame to attach (e.g. ALLGENOME default). Treat as 'none'.
        return df.drop(columns=["intervalID"])

    # Validate attach-supported dtypes BEFORE doing the join.
    for col in input_intervals.columns:
        ok, reason = _is_attachable_dtype(input_intervals[col])
        if not ok:
            raise TypeError(
                f"intervals_join='intervals': column {col!r} has unsupported type "
                f"for attach ({reason})"
            )

    # The chromosomes by the database's names, as R normalizes the input intervals before it
    # joins them: an alias (1 for chr1, or one of chrom_aliases.tsv) is attached as its chromosome.
    input_intervals = _with_canonical_chroms(input_intervals, ("chrom1", "chrom2") if is_2d else ("chrom",))

    # Conflict resolution: output columns that collide with input get suffix '1'.
    output_cols = set(df.columns) - {"intervalID"}
    rename_map = {c: c + "1" for c in input_intervals.columns if c in output_cols}
    attach_src = input_intervals.rename(columns=rename_map).reset_index(drop=True)

    # 1-indexed intervalID -> 0-indexed positional lookup.
    ids = df["intervalID"].to_numpy(dtype=int) - 1
    attached = attach_src.iloc[ids].reset_index(drop=True)

    return pd.concat(
        [df.drop(columns=["intervalID"]).reset_index(drop=True), attached],
        axis=1,
    )


def _genome_order(df: pd.DataFrame, scope: pd.DataFrame | None) -> pd.DataFrame:
    """Rows in R's order: R's gextract sorts the scope intervals by chromosome
    and start and scans them in turn, so rows follow their scope interval's
    genome position (ties by intervalID), each interval's rows in scan order."""
    if scope is None or "intervalID" not in df.columns or "start" not in scope.columns or len(df) < 2:
        return df
    id_col = df["intervalID"]
    # (a numpy column of integers has no missing value)
    if not (isinstance(id_col.dtype, _numpy.dtype) and id_col.dtype.kind in "iu") and id_col.isna().any():
        return df
    ids = id_col.to_numpy(dtype=_numpy.int64)
    if ids.min() < 1 or ids.max() > len(scope):
        return df
    if len(scope) == 1:     # the rows of one interval are in scan order
        return df
    # the chromosome id of each name once, not of each row (an alias has its chromosome's); a name
    # the database does not know comes after all of them
    codes, names = _pandas.factorize(_shared._chrom_names(scope["chrom"]), use_na_sentinel=False)
    chrom_ids = _numpy.asarray(_pymisha.pm_chrom_ids([str(name) for name in names]), dtype=_numpy.int64)
    chrom_ids[chrom_ids < 0] = _numpy.iinfo(_numpy.int64).max // 2
    scope_chrom = chrom_ids[codes]
    scope_start = scope["start"].to_numpy(dtype=_numpy.int64)
    # the usual case - a scope in genome order, rows by interval - needs no sort
    scope_sorted = bool(_numpy.all((_numpy.diff(scope_chrom) > 0)
                                   | ((_numpy.diff(scope_chrom) == 0) & (_numpy.diff(scope_start) >= 0))))
    if scope_sorted and bool((ids[1:] >= ids[:-1]).all()):
        return df
    chrom_key = scope_chrom[ids - 1]
    start_key = scope_start[ids - 1]
    order = _numpy.lexsort((ids, start_key, chrom_key))  # stable: scan order within an interval
    if (order == _numpy.arange(len(order))).all():
        return df
    return df.iloc[order].reset_index(drop=True)


def _scan_order(scope: pd.DataFrame) -> Any:
    """The order, by chromosome and start, in which to scan the intervals of *scope* (R's order),
    None if they are in it. The scan opens the chromosome of each track again wherever the
    chromosome changes from one interval to the next."""
    if len(scope) < 2 or scope["start"].dtype.kind not in "iuf" or scope["start"].hasnans or scope["end"].hasnans:
        return None     # (the scan refuses a missing coordinate, by the row of the caller)
    chrom = scope["chrom"].to_numpy()
    start = scope["start"].to_numpy()
    first = _numpy.r_[0, _numpy.flatnonzero(chrom[1:] != chrom[:-1]) + 1]     # of each run of one chromosome
    descends = _numpy.flatnonzero(start[1:] < start[:-1]) + 1
    if len(_numpy.setdiff1d(descends, first, assume_unique=True)) == 0:
        # in order within the runs: the runs themselves
        name, cid = _shared._chrom_sort_keys(chrom[first])
        if len(first) < 2 or bool(_numpy.all(_numpy.diff(cid) > 0)):
            return None
    name, cid = _shared._chrom_sort_keys(chrom)
    return _numpy.lexsort((start, name, cid))


def _input_order(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of gextract(keep_order=True): by intervalID, each interval's rows in the order they
    come. The rows of an interval are in the same order in the scan and in _genome_order's, so
    the scan's rows are sorted here, not _genome_order's."""
    if "intervalID" not in df.columns or len(df) < 2:
        return df
    ids = df["intervalID"].to_numpy()
    if bool((_numpy.diff(ids) >= 0).all()):
        return df
    return df.iloc[_numpy.argsort(ids, kind="stable")].reset_index(drop=True)


def _apply_extract_output(
    df: pd.DataFrame | None,
    intervals_set_out: str | None,
    *,
    is_2d: bool = False,
    intervals_join: str = "id",
    input_intervals: pd.DataFrame | None = None,
    keep_order: bool = False,
) -> pd.DataFrame | None:
    """Apply intervals_set_out and intervals_join post-processing to an extraction result held in
    memory (a file= output is written as it is computed: see _extract_to_file).

    Parameters
    ----------
    df : DataFrame or None
        The extraction result.
    intervals_set_out : str or None
        If given, save *df* as a named interval set via :func:`gintervals_save`
        and return ``None`` instead of the DataFrame.
    is_2d : bool
        Whether the extraction was 2D (affects which coordinate columns are
        used for ``intervals_set_out``).
    intervals_join : {"id", "intervals", "none"}, default "id"
        Post-processing mode for the intervalID column.
    input_intervals : DataFrame or None
        Resolved input intervals used for the ``intervals_join="intervals"``
        attach (not used here for ``"id"``/``"none"``).
    keep_order : bool
        Rows in the order of the input intervals (gextract's *keep_order*).

    Returns
    -------
    DataFrame or None
    """
    if df is None:
        return None

    if keep_order:
        df = _input_order(df)
    elif not is_2d:
        df = _genome_order(df, input_intervals)

    # Apply intervals_join FIRST, before intervals_set_out, which reads from the post-processed
    # result.
    df = _apply_intervals_join(df, input_intervals, intervals_join, is_2d=is_2d)
    assert df is not None  # _apply_intervals_join preserves non-None input

    # -- intervals_set_out: save coords AND value columns as a named interval set --
    # R parity: the C++ writer behind C_gextract stores the full extraction frame
    # (minus the bookkeeping intervalID column), not a deduplicated coords-only
    # slice. Several R baselines (gintervals.1/.2/.3) depend on this.
    if intervals_set_out is not None:
        from .intervals import gintervals_save

        to_save = df.drop(columns=["intervalID"], errors="ignore").reset_index(drop=True)
        gintervals_save(to_save, intervals_set_out)
        # R parity: with intervals.set.out R misha returns no result (an invisible 0)
        return None
    return df


def _save_intervals_set_out(df: pd.DataFrame | None, name: str, columns: list[str]) -> None:
    """Save a result as the intervals set *name*, as R's intervals.set.out: without intervalID,
    and an empty set of *columns* when there is no row. CONFIG['max_data_size'] limits each
    chromosome (pair) of the set, not the whole result: the error names the first one over the
    limit in genome order. The result is computed with the limit lifted (_no_max_data_size)."""
    from .intervals import gintervals_all, gintervals_save

    if df is None or len(df) == 0:
        df = pd.DataFrame({c: [] for c in columns})
    limit = _shared._config_limit("max_data_size")
    if len(df) > limit:
        cols = ["chrom1", "chrom2"] if "chrom1" in df.columns else ["chrom"]
        counts = df.groupby(cols, sort=False, observed=True).size()
        counts = counts[counts > limit]
        if len(counts):
            order = {c: i for i, c in enumerate(gintervals_all()["chrom"])}

            def rank(key):
                key = key if isinstance(key, tuple) else (key,)
                return tuple(order.get(str(c), len(order)) for c in key)

            key = min(counts.index, key=rank)
            where = f"chroms ({key[0]}, {key[1]})" if isinstance(key, tuple) else f"chrom {key}"
            _check_result_size(int(counts[key]), f"Big intervals set {name}, {where}")
    gintervals_save(df.drop(columns=["intervalID"], errors="ignore").reset_index(drop=True), name)


def _unknown_iterator_error(name: str) -> ValueError:
    """R's error for an iterator that names no track and no intervals set (as the C++
    parse_iterator_policy says it): a name with a character R's names cannot hold is an invalid
    intervals set name."""
    if not all(c.isascii() and (c.isalnum() or c in "_.") for c in name):
        return ValueError(f"Invalid interval name {name}. Only alphanumeric characters and _ are allowed in the name.")
    return ValueError(_shared._with_unlisted_hint(
        f"Invalid iterator: {name} is neither a name of a track nor a name of an intervals set", name))


def _is_parquet_path(file: Any) -> bool:
    return file is not None and str(file).lower().endswith(".parquet")


def _parquet_value_metadata(exprs: list[str]) -> list[list[tuple[str, str]]]:
    """The field metadata of each Parquet value column, as R misha's gextract writes it: the
    attributes of the track, sorted by name, for an expression that is exactly the name of a
    track, none for any other expression."""
    from .tracks import _load_track_attributes

    tracks = _shared._track_names_set()
    return [
        sorted((str(k), str(v)) for k, v in _load_track_attributes(e).items() if str(v) != "")
        if isinstance(e, str) and e in tracks else []
        for e in exprs
    ]


def _parquet_int64_coords(scope: Any) -> bool:
    """Whether start and end are INT64: only if a chromosome of the scope does not fit INT32."""
    from .intervals import gintervals_all

    genome = gintervals_all()
    big = set(genome.loc[genome["end"] > 2**31 - 1, "chrom"].astype(str))
    if not big or not isinstance(scope, pd.DataFrame) or "chrom" not in scope.columns:
        return False
    chroms = list(pd.unique(_chrom_names(scope["chrom"]).to_numpy()))
    try:
        chroms = _pymisha.pm_normalize_chroms(chroms)
    except _pymisha.error:
        _logger.debug("scope chromosomes do not all normalize; comparing them as given", exc_info=True)
    return any(c in big for c in chroms)


def _host_tag() -> str:
    """This host as temporary names carry it, as R misha's .gdb.host_tag() writes it."""
    return re.sub(r"[^A-Za-z0-9_]", "_", socket.gethostname().split(".", 1)[0]) or "unknown"


def _resolve_symlinks(filename: str) -> str:
    """The file a write to *filename* replaces: *filename*, or where its chain of symlinks
    leads, whether that file exists or not."""
    path = filename
    for _ in range(40):
        if not os.path.islink(path):
            return path
        text = os.readlink(path)
        # a relative link is relative to the directory of the link
        path = text if text.startswith("/") else path[: path.rfind("/") + 1] + text
    if os.path.islink(path):
        raise OSError(f"Failed to write {filename}: too many levels of symbolic links")
    return path


def _is_decimal(s: str) -> bool:
    """A number as str() writes it, small enough for a pid."""
    return 0 < len(s) <= 9 and s.isascii() and s.isdigit() and (s[0] != "0" or len(s) == 1)


@contextlib.contextmanager
def _parquet_output(file: Any) -> collections.abc.Iterator[tuple[str, str]]:
    """Where a Parquet output is written, as R misha's gextract(file = "x.parquet") writes it:
    yields (name, tmp). name is what messages call the file; the rows go to tmp, a hidden
    temporary file next to the target (where its symlinks lead), named for this host and
    process, which is renamed onto the target once the block completes: an error or an
    interrupt leaves an existing target as it was. A replaced target passes on its permission
    bits. Leftovers of killed writers of the same target on this host are removed first."""
    name = str(file)
    target = _resolve_symlinks(name)
    directory = target[: target.rfind("/") + 1]
    prefix = f".{target[len(directory):]}.tmp.{_host_tag()}."
    tmp = f"{directory}{prefix}{os.getpid()}"

    try:
        entries = os.listdir(directory or ".")
    except OSError:
        entries = []  # writing tmp fails with the reason
    for entry in entries:
        if not entry.startswith(prefix):
            continue
        # <pid>, or <pid>.<kid>: the parts R misha's multitasking writers add
        pid, dot, kid = entry[len(prefix):].partition(".")
        if not _is_decimal(pid) or (dot and not _is_decimal(kid)):
            continue
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            try:
                os.unlink(directory + entry)
            except OSError:
                _logger.debug("could not remove %s", directory + entry, exc_info=True)
        except OSError:
            pass  # alive, as another user's process

    try:
        yield name, tmp
        with contextlib.suppress(OSError):  # a new target keeps the permissions tmp was created with
            os.chmod(tmp, os.stat(target).st_mode & 0o777)
        os.rename(tmp, target)
    except BaseException:
        # BaseException: an interrupt must not leave the temporary file behind either
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _parquet_rows(df: pd.DataFrame | None, value_names: list[str]) -> tuple[Any, Any, Any, Any]:
    """The chroms, starts, ends and values of the rows of a gextract result that its Parquet
    file holds. chroms are runs, (names, counts): counts[i] rows of names[i], in turn."""
    if df is None:
        return ([], _numpy.empty(0, dtype=_numpy.int64)), _numpy.empty(0, dtype=_numpy.int64), \
            _numpy.empty(0, dtype=_numpy.int64), _numpy.empty((0, len(value_names)))
    # by position: chrom, start, end, then the value columns, whose names may repeat
    # (an error the writer reports) or be one of the coordinates'
    chrom = df.iloc[:, 0]
    first = _numpy.flatnonzero(chrom.ne(chrom.shift()).to_numpy(dtype=bool, na_value=True))
    return (
        (chrom.iloc[first].astype(str).tolist(), _numpy.diff(_numpy.r_[first, len(chrom)])),
        df.iloc[:, 1].to_numpy(dtype=_numpy.int64),
        df.iloc[:, 2].to_numpy(dtype=_numpy.int64),
        _numpy.ascontiguousarray(df.iloc[:, 3 : 3 + len(value_names)].to_numpy(dtype=_numpy.float64)),
    )


def _parquet_created_by() -> str:
    from . import __version__

    return f"pymisha version {__version__}"


# A gextract(file=) is computed and written a part of the scope at a time (see _file_parts): about
# this many rows a part, as estimated before the extraction
_FILE_PART_ROWS = 1 << 21


def _extract_row_bytes(num_exprs: int) -> int:
    """What a row of gextract takes at the peak of the call (extract_row_bytes in PMStubs.cpp)."""
    return 114 + 16 * num_exprs


# The estimate for an iterator whose rows are not known in advance (other than fixed bins or the
# intervals of a DataFrame iterator): a row for this many bases
_FILE_GUESS_BP_PER_ROW = 64


def _file_parts(
    scope: pd.DataFrame, iterator: Any, binsize: int | None, base_id_map: Any, orig_scope: pd.DataFrame,
    part_rows: int | None = None,
) -> list[tuple[pd.DataFrame, Any]]:
    """The parts of *scope* (a scope after gextract's iterator preprocessing) that a
    gextract(file=) computes and writes in turn, with the intervalIDs of their rows: each a
    DataFrame of whole scope intervals, or of pieces of a scope interval cut at the bins of a
    fixed-bin iterator (*binsize*), which gives the same bins. Their rows, put in R's order (by
    the scope interval of *orig_scope*, the caller's scope, they come from) and appended in
    turn, are the rows of the whole extraction in that order. *base_id_map* maps the rows of
    *scope* to those of *orig_scope* (None: the same rows). *part_rows*: about the rows of a
    part (None: _FILE_PART_ROWS)."""
    part_rows = part_rows or _FILE_PART_ROWS
    n = len(scope)
    if not n:
        return []
    gid = (_numpy.arange(1, n + 1, dtype=_numpy.int64) if base_id_map is None
           else _numpy.asarray(base_id_map, dtype=_numpy.int64))
    whole = [(scope, gid)]
    try:
        from .intervals import _chrom_id_map

        starts = scope["start"].to_numpy()
        ends = scope["end"].to_numpy()
        s = starts.astype(_numpy.int64)
        e = ends.astype(_numpy.int64)
        if not (_numpy.array_equal(s, starts) and _numpy.array_equal(e, ends)) or len(gid) != n:
            return whole  # the extraction reports what is wrong with the scope
        cmap = _chrom_id_map()
        orig_chrom = _numpy.asarray(
            _shared._with_canonical_chroms(orig_scope[["chrom", "start", "end"]])["chrom"].astype(str).map(cmap)
            .fillna(len(cmap)), dtype=_numpy.int64)
        orig_start = orig_scope["start"].to_numpy(dtype=_numpy.int64)
        if gid.min() < 1 or gid.max() > len(orig_scope):
            return whole
    except _pymisha.error:
        raise
    except (ValueError, TypeError, KeyError, OverflowError):
        _logger.debug("gextract(file=): the scope is computed in one part", exc_info=True)
        return whole

    if isinstance(iterator, _shared._ScopeIterator):
        est = _numpy.ones(n, dtype=_numpy.int64)  # an interval a row
    elif binsize:
        est = _numpy.maximum(-(-e // binsize) - s // binsize, 1)
    else:
        est = _numpy.maximum(-(-(e - s) // _FILE_GUESS_BP_PER_ROW), 1)
    if int(est.sum()) <= part_rows:
        return whole

    # R's order: by the caller's scope interval (chromosome, start, row), then as scanned
    order = _numpy.lexsort((e, s, gid, orig_start[gid - 1], orig_chrom[gid - 1]))
    pieces = _numpy.ones(n, dtype=_numpy.int64)
    big = _numpy.flatnonzero(est[order] > part_rows) if binsize else _numpy.empty(0, dtype=_numpy.int64)
    # an interval of more rows is cut at the multiples of a whole number of bins
    span = part_rows * (binsize or 1)
    cuts = [_numpy.arange((s[r] // span + 1) * span, e[r], span, dtype=_numpy.int64) for r in order[big]]
    pieces[big] += _numpy.array([len(c) for c in cuts], dtype=_numpy.int64)
    unit_rows = _numpy.repeat(order, pieces)
    unit_s = _numpy.repeat(s[order], pieces)
    unit_e = _numpy.repeat(e[order], pieces)
    first = _numpy.cumsum(pieces) - pieces
    for j, c in zip(big, cuts, strict=True):
        unit_s[first[j] + 1 : first[j] + 1 + len(c)] = c
        unit_e[first[j] : first[j] + len(c)] = c
    unit_est = (_numpy.maximum(-(-unit_e // binsize) - unit_s // binsize, 1) if binsize else est[unit_rows])
    unit_gid = gid[unit_rows]

    # Parts of at most about part_rows rows. The rows of one caller's interval that start at the same
    # place stay in one part: the scan orders them, as it does in the whole extraction.
    cum = _numpy.cumsum(unit_est)
    starts = _numpy.flatnonzero(_numpy.r_[True, (unit_gid[1:] != unit_gid[:-1]) | (unit_s[1:] != unit_s[:-1])])
    ends = _numpy.r_[cum[starts[1:] - 1], cum[-1]]      # the rows up to the end of each such group
    bounds = [0]
    k = 0
    while k < len(starts):
        rows_before = ends[k - 1] if k else 0
        k = max(int(_numpy.searchsorted(ends, rows_before + part_rows, side="right")), k + 1)
        bounds.append(int(starts[k]) if k < len(starts) else len(unit_rows))
    parts = []
    for b0, b1 in zip(bounds[:-1], bounds[1:], strict=True):
        sel = slice(int(b0), int(b1))
        chunk = scope.iloc[unit_rows[sel]].reset_index(drop=True)
        chunk["start"] = unit_s[sel]
        chunk["end"] = unit_e[sel]
        parts.append((chunk, unit_gid[sel]))
    return parts


@contextlib.contextmanager
def _file_extraction(progress: Any, progress_desc: str, num_parts: int) -> collections.abc.Iterator[Any]:
    """The setting of a gextract(file=) computed a part at a time: CONFIG['max_data_size'] does not
    limit the parts, and their extractions report no progress of their own; yields the progress
    callback of the parts (None if none)."""
    cb, close = _shared._make_progress_callback(progress, total=num_parts, desc=progress_desc)
    try:
        with _shared._thread_progress(None), _no_max_data_size():
            yield cb
    finally:
        if close:
            close()


# The rows of one text of _write_tsv_rows
_TSV_TEXT_ROWS = 100_000


def _write_tsv_rows(df: pd.DataFrame, handle: Any, header: bool) -> None:
    """Writes df as tab-delimited text: that of to_csv(sep="\\t", index=False, float_format="%.15g",
    na_rep="nan"), which C++ writes several times faster when the columns are int64, float64 and
    strings that need no quotes."""
    cols: list[Any] = []
    for i in range(df.shape[1]):
        col = df.iloc[:, i]
        if col.dtype in (_numpy.int64, _numpy.float64):
            cols.append(col.to_numpy())
            continue
        codes, names = _pandas.factorize(col)
        names = list(names)
        if len(names) == 0 or (codes < 0).any() or not all(
                isinstance(v, str) and v and not any(c in v for c in '"\t\r\n') for v in names):
            break
        cols.append((codes.astype(_numpy.int64), names))
    if os.linesep != "\n" or len(cols) < max(df.shape[1], 2):
        df.to_csv(handle, sep="\t", index=False, header=header, float_format="%.15g", na_rep="nan")
        return
    if header:
        df.iloc[:0].to_csv(handle, sep="\t", index=False)
    for first in range(0, len(df), _TSV_TEXT_ROWS):
        handle.write(_pymisha.pm_tsv_rows(cols, first, min(first + _TSV_TEXT_ROWS, len(df))))


@contextlib.contextmanager
def _text_output(file: Any) -> collections.abc.Iterator[Any]:
    """What to_csv() writes for the text output *file*: the temporary name of a file that replaces
    the one at that path once it is complete (_replaced_output), or *file* itself if it is a stream
    or a URL."""
    from pandas.io.common import is_fsspec_url, is_url, stringify_path

    path = stringify_path(file)
    if not isinstance(path, str) or is_url(path) or is_fsspec_url(path):
        yield file
    else:
        with _replaced_output(os.path.expanduser(path), keep_name=True) as tmp:
            yield tmp


def _write_tsv_parts(file: Any, dfs: collections.abc.Iterable[pd.DataFrame], columns: list[str]) -> None:
    """Writes the rows of gextract results to a tab-delimited file as they come, as R misha's
    gextract(file=) writes them: a header, then the rows of each DataFrame, values as R's
    "%.15g", no intervalID. With no rows the file holds the header, *columns*. A call that fails
    leaves a file already there as it was."""
    with _text_output(file) as out:
        _write_tsv_file(out, dfs, columns)


def _write_tsv_file(file: Any, dfs: collections.abc.Iterable[pd.DataFrame], columns: list[str]) -> None:
    from pandas.io.common import get_handle

    handles = None
    try:
        for df in dfs:
            header = handles is None
            if handles is None:
                # the file to_csv(file) opens, with the file mode R's C++ writer gives it
                with _shared._with_cpp_umask():
                    handles = get_handle(file, "w", encoding="utf-8", compression="infer")
            _write_tsv_rows(df.drop(columns=["intervalID"], errors="ignore"), handles.handle, header)
            del df
            handles.handle.flush()  # before the next part forks
        if handles is None:
            with _shared._with_cpp_umask():
                handles = get_handle(file, "w", encoding="utf-8", compression="infer")
            pd.DataFrame(columns=columns).to_csv(handles.handle, sep="\t", index=False)
    finally:
        if handles is not None:
            handles.close()


def _extract_to_file(
    frame: Any,
    scope: pd.DataFrame,
    iterator: Any,
    binsize: int | None,
    base_id_map: Any,
    orig_scope: pd.DataFrame,
    file: Any,
    value_names: list[str],
    parquet_kw: dict[str, Any],
    progress: Any,
    progress_desc: str,
) -> None:
    """gextract(file=): computes the rows a part of the scope at a time (see _file_parts) with
    frame(part, id_map), the extraction of gextract, and appends them to the file as they come,
    as R misha writes them; CONFIG['max_data_size'] does not limit them. The file is a
    tab-delimited file (see _write_tsv_parts; *value_names* name the value columns of its
    header), or a Parquet file (see _parquet_output) of the columns of *parquet_kw*."""
    parts = _file_parts(scope, iterator, binsize, base_id_map, orig_scope,
                        _memory_rows(_FILE_PART_ROWS, _extract_row_bytes(len(value_names)), 0.5))
    # the parts draw one random stream, as the extraction of the whole scope does
    with (_one_random_stream() if len(parts) > 1 else contextlib.nullcontext()), \
            _file_extraction(progress, progress_desc, len(parts)) as cb:
        def part_rows():
            for i, (part, id_map) in enumerate(parts):
                df = frame(part, id_map)
                if cb:
                    cb(i + 1, len(parts), int((i + 1) * 100 / len(parts)))
                if df is not None and len(df):
                    df = _genome_order(df, orig_scope)
                    yield df
                del df      # not held while the next part is made
                _shared._release_freed_memory()

        _write_extract_rows(file, part_rows(), value_names, parquet_kw)


def _write_extract_rows(file: Any, dfs: collections.abc.Iterable[pd.DataFrame], value_names: list[str],
                        parquet_kw: dict[str, Any]) -> None:
    """Writes gextract's rows, DataFrames in the order they come, to *file*: a Parquet file of
    the columns of *parquet_kw* (see _parquet_output), or a tab-delimited file whose header
    names the value columns *value_names* (see _write_tsv_parts)."""
    if parquet_kw:
        names = parquet_kw["value_names"]
        with _parquet_output(file) as (name, tmp):
            writer = _pymisha.pm_parquet_writer_open(tmp, name, list(names), parquet_kw["int64_coords"],
                                                     _parquet_created_by(), parquet_kw["value_metadata"])
            for df in dfs:
                _pymisha.pm_parquet_writer_add(writer, *_parquet_rows(df, names))
                del df
            _pymisha.pm_parquet_writer_close(writer)
    else:
        _write_tsv_parts(file, dfs, ["chrom", "start", "end", *value_names])


def _verify_2d_scope_no_overlaps(scope: pd.DataFrame) -> list[Any]:
    """R's error for a 2D scope whose intervals overlap, checked in the order R's scan sorts them
    (r_2d_sort_order) when they are not known to be disjoint. Returns the chromosome ids of both
    sides."""
    from .intervals import _normalize_chroms

    cids = []
    for k in ("1", "2"):
        codes, uniques = _pandas.factorize(_chrom_names(scope[f"chrom{k}"], f"chrom{k}"))
        cids.append(_numpy.asarray(_pymisha.pm_chrom_ids(_normalize_chroms(list(uniques))), dtype=_numpy.int64)[codes])
    coords = {c: scope[c].to_numpy(dtype=_numpy.int64) for c in ("start1", "end1", "start2", "end2")}
    if not _pymisha.pm_2d_known_disjoint(cids[0], coords["start1"], coords["end1"], cids[1], coords["start2"],
                                         coords["end2"]):
        order = _numpy.asarray(_pymisha.pm_r_2d_sort_order(cids[0], cids[1]), dtype=_numpy.int64)
        _pymisha.pm_verify_no_overlaps_2d(cids[0][order], *(coords[c][order] for c in ("start1", "end1")),
                                          cids[1][order], *(coords[c][order] for c in ("start2", "end2")))
    return cids


# The rows of the chromosome pairs that gextract(file=) computes together: about 0.3 GB of a
# result of a few columns
_FILE_2D_PART_ROWS = 5_000_000


def _extract_2d_to_file(
    extract: Any, scope: pd.DataFrame, file: Any, value_names: list[str], progress: Any, progress_desc: str,
    exprs: list[str], iterator: Any, band: Any = None,
) -> None:
    """2D gextract(file=): computes the rows a part at a time with extract(part),
    the 2D extraction of gextract, and appends them to the tab-delimited file as
    they come (see _write_tsv_parts). The pairs, and the intervals of each, are taken in the
    order R misha's scan takes them (r_2d_sort_order), in which the extraction also takes them,
    so that the rows are those of the whole extraction. The scope is checked as R checks it
    before anything is written.

    A part is one chromosome pair, so that memory holds one pair's rows, or fewer where the objects
    of a 2D track are the iterator (_scan_2d_parts). Where the rows of a pair
    are known ahead (an iterator of fixed rectangles), several pairs of at most
    _FILE_2D_PART_ROWS rows together make a part, which several processes then compute."""
    from .intervals import _verify_2d_intervals

    _verify_2d_intervals(scope)
    cids = _verify_2d_scope_no_overlaps(scope)
    order = _numpy.asarray(_pymisha.pm_r_2d_sort_order(cids[0], cids[1]), dtype=_numpy.int64)
    c1, c2 = cids[0][order], cids[1][order]
    bounds = _numpy.r_[0, _numpy.flatnonzero((c1[1:] != c1[:-1]) | (c2[1:] != c2[:-1])) + 1, len(order)]
    num_pairs = len(bounds) - 1
    # the first pair of each part: one pair per part, unless the rows of the pairs are known
    starts = list(range(num_pairs))
    grid = (isinstance(iterator, (tuple, list)) and len(iterator) == 2
            and all(isinstance(v, numbers.Integral) and not isinstance(v, bool) and int(v) > 0 for v in iterator))
    # Only deterministic scanner expressions share a part. A Python expression can depend on
    # the length of the part, and sample draws one stream across parts.
    if grid and num_pairs > 1 and _config_multitasking() and _effective_max_procs(CONFIG) > 1:
        specs = _resolve_exprs_for_scanner(exprs)
        if specs and all(spec[1] != "sample" for spec in specs):
            sc = scope.iloc[order]
            # the cells, which lie on multiples of the cell size, that each rectangle meets
            w, h = int(iterator[0]), int(iterator[1])
            cells = ((-(-sc["end1"].to_numpy(_numpy.int64) // w) - sc["start1"].to_numpy(_numpy.int64) // w)
                     * (-(-sc["end2"].to_numpy(_numpy.int64) // h) - sc["start2"].to_numpy(_numpy.int64) // h))
            per_pair = _numpy.add.reduceat(cells, bounds[:-1])    # a band only leaves fewer
            part_max = _memory_rows(_FILE_2D_PART_ROWS, 190 + 16 * len(exprs), 0.5)
            starts, rows_in, pairs_in = [0], 0, 0
            for i, n in enumerate(per_pair):
                if pairs_in and (rows_in + n > part_max or pairs_in >= _effective_max_procs(CONFIG)):
                    starts.append(i)
                    rows_in = pairs_in = 0
                rows_in += int(n)
                pairs_in += 1
    serial = len(starts) == num_pairs
    with (_one_random_stream() if serial and num_pairs > 1 else contextlib.nullcontext()), \
            _file_extraction(progress, progress_desc, num_pairs) as cb:
        def part_rows():
            for first, done in zip(starts, [*starts[1:], num_pairs], strict=True):
                part = scope.iloc[order[bounds[first]:bounds[done]]].reset_index(drop=True)
                scan = _scan_2d_parts(exprs, part, iterator, value_names, band)
                if scan is not None:
                    for rows in scan:
                        yield _scanner_2d_frame(rows, value_names)
                    df = None
                else:
                    df = extract(part)
                if cb:
                    cb(done, num_pairs, int(done * 100 / num_pairs))
                if df is not None and len(df):
                    yield df
                del df      # not held while the next part is made
                _shared._release_freed_memory()

        _write_tsv_parts(file, part_rows(), ["chrom1", "start1", "end1", "chrom2", "start2", "end2", *value_names])


_VALID_STRATEGIES = ("auto", "tracks", "tiles")
# Track and interval counts at or above which "auto" picks track-parallel, as
# R misha's .gmultitasking_strategy (with an iterator of intervals)
_AUTO_TRACKS_MIN_EXPRS = 8
_AUTO_TRACKS_MIN_INTERVALS = 1000


def _effective_max_procs(config: dict) -> int:
    """The number of Python workers: ``max_processes``, at most one per CPU the
    process may run on (``_shared._process_cpu_count``).

    The Python fork paths used ``max_processes`` raw, so on a machine with
    fewer cores than that they oversubscribed (e.g. 56 expressions on a
    4-core laptop forked one worker per expression).
    """
    hw = _shared._process_cpu_count()
    hi = _shared._config_count("max_processes", config)
    return max(1, min(hw, hi))


def _validate_strategy(strategy: str) -> str:
    """Raise ValueError on unknown strategy; return lowercased value."""
    s = str(strategy).lower()
    if s not in _VALID_STRATEGIES:
        raise ValueError(
            f"multitasking_strategy must be one of {_VALID_STRATEGIES}; got {strategy!r}"
        )
    return s


def _resolve_parallel_strategy(strategy: str, n_exprs: int, iterator: Any, n_intervals: int) -> str:
    """Decide between 'tracks' and 'tiles' given the configured strategy, as R misha's
    .gmultitasking_strategy.

    'auto' picks 'tracks' (each worker extracts some of the expressions over all
    the intervals) for at least 8 expressions over at least 1000 intervals with an
    iterator of intervals; otherwise 'tiles' (the C++ scan forks, each kid
    extracting all the expressions over a part of the scope).
    """
    s = _validate_strategy(strategy)
    if s != "auto":
        return s
    if n_exprs < _AUTO_TRACKS_MIN_EXPRS or n_intervals < _AUTO_TRACKS_MIN_INTERVALS:
        return "tiles"
    # Only an iterator of intervals (a DataFrame or an intervals set, which gextract
    # turns into -1 before this): with a bin size the tiles split the bins over all
    # the workers, where each track-parallel worker scans all of them (measured
    # 6-17x slower by R misha on a 10.7M-bin scan).
    if isinstance(iterator, _pandas.DataFrame) or (
            isinstance(iterator, (int, _numpy.integer)) and not isinstance(iterator, bool) and iterator < 0):
        return "tracks"
    return "tiles"


# Every track-parallel worker scans the *same* interval set, so passing it
# through pool.map would pickle and pipe one full copy per worker - ~10 MB
# per worker for a 345k-row peak set, growing linearly with max_processes.
# The pool is forked, so children inherit this instead, at no copy cost.
_FORK_SHARED_INTERVALS: pd.DataFrame | None = None


def _worker_extract_tracks(args: tuple[Any, ...]) -> pd.DataFrame | None:
    """Worker for track-parallel gextract: process a subset of expressions
    over the full interval set."""
    (expr_subset, iterator_val, config_dict, vtracks_dict) = args
    intervals_df = _FORK_SHARED_INTERVALS
    if intervals_df is None:  # pragma: no cover - fork inheritance failed
        raise RuntimeError(
            "track-parallel worker started without the shared interval set"
        )
    result = _pymisha.pm_extract(
        expr_subset,
        _df2pymisha(intervals_df),
        iterator_val,
        config_dict,
        vtracks_dict,
    )
    return _pymisha2df(result)


def _split_exprs(exprs: list[str], n: int) -> list[list[str]]:
    """Split *exprs* into at most *n* contiguous, non-empty chunks."""
    n = max(1, min(n, len(exprs)))
    base = len(exprs) // n
    rem = len(exprs) % n
    out = []
    i = 0
    for k in range(n):
        size = base + (1 if k < rem else 0)
        out.append(exprs[i:i + size])
        i += size
    return out


def _parallel_extract_tracks(
    exprs: list[str],
    intervals: pd.DataFrame,
    iterator: Iterator | str,
    config: dict[str, Any],
    vtracks_dict: dict[str, dict[str, Any]] | None = None,
) -> pd.DataFrame | None:
    """Run gextract with each worker handling a subset of expressions across
    the full interval set, then column-bind the expression results.

    Returns the merged DataFrame, or ``None`` to fall back to the legacy path
    when the inputs aren't amenable to track-parallel.
    """
    if len(exprs) < 2:
        return None
    # Repeated expressions are deduped into distinct column names ('expr',
    # 'expr_', 'expr__') by the C++ writer, which only sees its own chunk -
    # so the same expression in two chunks would come back twice as 'expr'.
    # Rare enough that falling back beats threading a global name map.
    if len(set(exprs)) != len(exprs):
        return None
    # Without an iterator each worker would take one from its own expressions, not from all of them
    if iterator is None:
        return None

    n_workers = min(_effective_max_procs(config), len(exprs))
    if n_workers < 2:
        return None
    # Each worker makes a data frame of its columns with the coordinates of all the rows, and hands it over
    # as bytes: measured with 4 workers 1400 bytes a row with 8 expressions, 1470 with 16 and 1660 with
    # 32. Where that does not fit in the job's memory, or the number of rows is not known (a track's
    # intervals), the C++ scan divides the scope instead.
    if _shared._memory_limit():
        binsize = int(iterator) if isinstance(iterator, numbers.Real) else 0
        if not binsize:
            return None
        n_rows = len(intervals)
        if binsize > 0:
            n_rows = int(_numpy.maximum(-(-intervals["end"].to_numpy(_numpy.int64) // binsize)
                                        - intervals["start"].to_numpy(_numpy.int64) // binsize, 1).sum())
        if _memory_rows(n_rows, 320 * n_workers + 16 * len(exprs)) < n_rows:
            return None
    expr_chunks = _split_exprs(exprs, n_workers)

    worker_config = dict(config)
    worker_config["progress"] = False

    worker_args = [
        (chunk, iterator, worker_config, vtracks_dict) for chunk in expr_chunks
    ]

    # Publish the shared scope before the workers fork; they inherit it.
    global _FORK_SHARED_INTERVALS
    _FORK_SHARED_INTERVALS = intervals
    try:
        results, dead = _run_forked(_worker_extract_tracks, worker_args)
    finally:
        _FORK_SHARED_INTERVALS = None
    # A worker that died would leave its columns out of the result
    if dead:
        raise RuntimeError(
            f"track-parallel gextract: {len(dead)} of {len(worker_args)} worker processes ended without returning a "
            "result (killed, e.g. by the out-of-memory killer, or crashed)"
        )

    non_empty = [(chunk, df) for chunk, df in zip(expr_chunks, results, strict=True)
                 if df is not None and len(df) > 0]
    if not non_empty:
        return _pandas.DataFrame()

    # Workers ran on identical (intervals, iterator) so the coordinate /
    # intervalID rows match, in scan order (no sort: rows of one interval tie
    # on intervalID, and numpy's default sort may reorder ties). Take coords
    # from the first chunk, column-bind expression values from all chunks,
    # and append intervalID last to match serial output column order
    # (coords -> exprs -> intervalID).
    sort_key = "intervalID"
    first_chunk_exprs, first_df = non_empty[0]

    coord_cols = [c for c in ("chrom", "start", "end", "chrom1", "start1", "end1",
                               "chrom2", "start2", "end2")
                  if c in first_df.columns]
    meta_cols = coord_cols + ([sort_key] if sort_key in first_df.columns else [])

    def _value_columns(df: pd.DataFrame) -> pd.DataFrame:
        return df[[c for c in df.columns if c not in meta_cols]]

    parts = [first_df[coord_cols].copy(), _value_columns(first_df)]
    for _chunk, df in non_empty[1:]:
        parts.append(_value_columns(df))
    if sort_key in first_df.columns:
        parts.append(first_df[[sort_key]].copy())

    return _pandas.concat(parts, axis=1)


# The first suggestion of gextract's error for a result over CONFIG['max_data_size'], as R misha's
# GEXTRACT_FILE_SUGGESTION: a file output is not limited
_GEXTRACT_FILE_SUGGESTION = (
    "  - Write the result to a file, which CONFIG['max_data_size'] does not limit: "
    'gextract(..., file="x.tsv") or file="x.parquet"\n'
)


# That of a result over the job's memory limit (PyMisha::memory_error)
_GEXTRACT_FILE_IN_PARTS = (
    '  - Write the result to a file, a part at a time: gextract(..., file="x.tsv") or file="x.parquet"\n'
)


def _raise_with_file_suggestion(exc: Exception) -> None:
    """Raises gextract's error for a result over a limit again, with the suggestion of a file first."""
    msg = str(exc)
    if msg.startswith("Result size (at least "):
        line = _GEXTRACT_FILE_SUGGESTION
    elif msg.startswith("gextract: the result (at least "):
        line = _GEXTRACT_FILE_IN_PARTS
    else:
        return
    if "\nSuggestions:\n" in msg and line not in msg:
        raise type(exc)(msg.replace("\nSuggestions:\n", "\nSuggestions:\n" + line, 1)) from None


def _suggest_file_output(func: collections.abc.Callable[..., Any]) -> collections.abc.Callable[..., Any]:
    """gextract's error for a result over CONFIG['max_data_size'] lists first the suggestion to
    write the result to a file (the error comes from the C++ check shared with other functions).
    The wrapped function finds its caller's variables two frames up."""
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        # a 2D result is limited as R's when the caller is not pymisha's own code (the C++ path
        # limits a 1D one; pymisha's functions limit their own results)
        public = not str(sys._getframe(1).f_globals.get("__name__", "")).startswith("pymisha.")
        try:
            if public:
                _public_extract.depth = getattr(_public_extract, "depth", 0) + 1
            try:
                df = func(*args, **kwargs)
            finally:
                if public:
                    _public_extract.depth -= 1
            if public and isinstance(df, pd.DataFrame) and "chrom1" in df.columns:
                _check_result_size(len(df), unit="rows")
            return df
        except _pymisha.error as exc:
            _raise_with_file_suggestion(exc)
            raise
        except RuntimeError as exc:     # of a 2D result that does not fit in the job's memory
            _raise_with_file_suggestion(exc)
            raise
    return wrapper


_ADDED_COLUMNS = ("chrom", "start", "end", "chrom1", "start1", "end1", "chrom2", "start2", "end2", "intervalID")


def _check_colnames(colnames: list[str] | None) -> None:
    """Refuse value column names that repeat each other or name a column gextract adds (the
    coordinates of 1D or 2D intervals, intervalID), as R's gextract does."""
    if colnames is None:
        return
    for n in colnames:
        if n in _ADDED_COLUMNS:
            raise ValueError(
                f'gextract cannot have a value column named "{n}": it is the name of a column gextract adds '
                "(the coordinates or intervalID)"
            )
    seen: set[str] = set()
    for n in colnames:
        if n in seen:
            raise ValueError(f'colnames would give two columns named "{n}"')
        seen.add(n)


@_suggest_file_output
def gextract(
    expr: str | list[str],
    intervals: pd.DataFrame | str | None = None,
    iterator: Iterator | str = None,
    colnames: str | list[str] | None = None,
    band: tuple[int, int] | tuple[float, float] | None = None,
    vars: dict[str, Any] | None = None,
    intervals_join: str = "id",
    device: Any = None,
    keep_order: bool = False,
    **kwargs: Any,
) -> pd.DataFrame | None:
    """Return evaluated track expression values for each iterator interval.

    For each interval in the iterator, evaluates one or more track expressions
    and returns the results as a DataFrame with interval coordinates and
    expression values. An ``intervalID`` column maps each output row back to
    the input interval.

    If input intervals overlap, overlapped coordinates appear multiple times.
    Unless *keep_order* is True the rows are not in the order of the input
    intervals (1D rows are in genome order); ``intervalID`` matches rows to
    the input intervals.

    Parameters
    ----------
    expr : str or list of str
        One or more track expressions to evaluate.
    intervals : DataFrame or str, optional
        Genomic scope (chrom/start/end DataFrame or intervals set name).
        If None, uses ALLGENOME. For 2D tracks, pass 2D intervals (with
        chrom1/start1/end1/chrom2/start2/end2 columns).
    iterator : int or str, optional
        Track expression iterator. If None, determined from expressions.
        For multi-expression 2D extraction, pass an explicit iterator.
        A 2D track as the iterator (also the implicit one of an expression of
        a 2D track) reads, in each chromosome pair, only the parts of the
        track that hold objects its scope intervals of that pair meet: the
        time and memory follow the rows, not the size of the pair, also for
        many intervals far apart. The rows are those of reading the whole
        pair, in the same order.
        A bin or interval of the iterator gets the plain mean of all the
        source values it touches, in full however small the overlap (as in
        R misha): the bins of a Dense track under an iterator that is not
        aligned with them, the intervals of a Sparse track. For the mean over
        the bases use a ``weighted.sum`` virtual track (:func:`gvtrack_create`)
        divided by the width.
    colnames : str or list of str, optional
        Column names for expression values. Must match the number of
        expressions, must not repeat a name, and cannot be the name of a
        column gextract adds (``chrom``, ``start``, ``end``, ``chrom1``,
        ``start1``, ``end1``, ``chrom2``, ``start2``, ``end2``,
        ``intervalID``, whether the intervals are 1D or 2D), as in R misha.
        If None, uses expression strings.
    band : tuple of (int, int), optional
        Diagonal band for 2D track extraction as ``(d1, d2)``. Only
        applicable with 2D intervals: with 1D intervals it raises
        ``ValueError``, where R misha ignores it.
    vars : dict, optional
        Explicit variable bindings for the expression.  When provided,
        these are used instead of auto-capturing the caller's namespace.
    intervals_join : {"id", "intervals", "none"}, default "id"
        How to relate output rows back to the input *intervals*.

        - ``"id"`` (default): append an ``intervalID`` column (1-indexed)
          to each output row, mapping it to the input intervals row.
        - ``"intervals"``: drop ``intervalID`` and attach every column
          of the input *intervals* DataFrame to each output row.
          Conflicting names get a ``"1"`` suffix (``chrom`` -> ``chrom1``).
          The attached chromosome columns hold the database's names, as in R:
          an alias (``1`` for ``chr1``, or one of ``chrom_aliases.tsv``) is
          attached as its chromosome.
          Not supported with ``file=`` or ``intervals_set_out=``.
          Supported attach dtypes: numeric, bool, string, category.
        - ``"none"``: drop ``intervalID``, attach nothing.
    device : str or torch.device, optional
        Compute the values with torch on this device (``"cuda"``, ``"cpu"``), as
        :func:`gextract_torch` does, and return the same result; ``file``,
        ``intervals_set_out`` and ``intervals_join`` work as without it. Needs torch;
        only 1D intervals and the functions :func:`gextract_torch` supports; ``band``
        raises ``ValueError``. An expression can use the numbers of ``vars`` (another
        value raises ``NotImplementedError``), not variables of the caller
        (``UnsafeExpressionError``), and ``START`` and ``END`` but not ``CHROM``
        (``NotImplementedError``). ``CONFIG['max_data_size']`` limits the rows as without
        it. Tracks stay in the device's memory between calls, and no progress bar is
        shown. Default None: the CPU path.
    keep_order : bool, default False
        If True, return the rows in the order of the input *intervals*: the
        rows of each input interval together, in the order they have without
        *keep_order* (genome order for 1D intervals), and the input intervals
        in their order, as ``gintervals_import_bed(keep_order=True)`` keeps a
        file's order. ``intervalID`` is unchanged. Not supported with
        ``file=`` or ``intervals_set_out=``.
    **kwargs
        Additional keyword arguments:

        - **file** (*str, optional*) -- Path to write extraction results
          to. When provided, the result is written to the file and ``None``
          is returned instead of a DataFrame. The rows are computed and
          written a part of the scope at a time (a 2D extraction a
          chromosome pair at a time, or a few pairs of at most 5 million rows
          together with a fixed-rectangle iterator), as R misha writes them, so the whole
          result is never held in memory, and ``CONFIG['max_data_size']``
          does not limit it. A name ending in ``.parquet``
          (in any case) writes a GZIP-compressed Parquet file: columns
          ``chrom``, ``start`` and ``end``, then one double column per
          expression, named as in the DataFrame, all nullable (NaN values
          are written as NaN). ``start`` and ``end`` are 32-bit integers
          unless a chromosome of the scope is 2^31 bp or longer. Only 1D
          intervals are supported, and the column names must be unique and
          other than ``chrom``, ``start`` and ``end``. The columns are
          compressed on several threads, while the next part of the scope
          is computed: as many threads as the CPUs the process may run on,
          at most ``CONFIG['max_processes']`` and 8; the file is the same,
          byte for byte, for any number of them. The file is
          written under a temporary name in its directory (a symbolic link is
          followed, and the file it points to is replaced) and renamed when
          complete, so an error or an interrupt leaves an existing file as
          it was. A column whose expression is exactly the name of a track
          carries the track's attributes as its field metadata (Arrow field
          metadata: in pyarrow, ``pq.read_schema(file).field(name).metadata``);
          :func:`gtrack_import_parquet` restores them. Any other name writes
          a tab-separated file, in place: an error part way through leaves
          the rows written so far, as in R misha; with no rows it holds the
          header. A new file of
          either kind is created with mode 0660 (umask 007), whatever the
          caller's umask; a file it replaces keeps its permission bits.
        - **intervals_set_out** (*str, optional*) -- Name of an interval set
          to save the result to (created via :func:`gintervals_save`). When
          provided, ``None`` is returned instead of a DataFrame.
        - **progress** (*bool or str, optional*) -- Whether to show a
          progress bar.
        - **progress_desc** (*str, optional*) -- Description for the
          progress bar (default ``'gextract'``).

    Returns
    -------
    DataFrame or None
        DataFrame with columns: chrom, start, end, <expr1>, ..., intervalID.
        Returns None if the iterator produces no intervals, or if *file* or
        *intervals_set_out* is specified.

    See Also
    --------
    gsummary : Summarize track expression over intervals.
    gquantiles : Compute quantiles of track expression over intervals.
    gdist : Compute distribution of track expression over intervals.
    glookup : Look up track values at specific positions.
    gscreen : Find intervals where a logical expression is True.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> result = pm.gextract("dense_track", intervals=pm.gintervals("1", 0, 1000),
    ...                      iterator=200, progress=False)
    >>> result.columns.tolist()
    ['chrom', 'start', 'end', 'dense_track', 'intervalID']
    >>> len(result)
    5

    The rows in the order of the input intervals:

    >>> import pandas as pd
    >>> intervs = pd.DataFrame({"chrom": ["chr2", "chr1"], "start": [0, 0], "end": [400, 400]})
    >>> pm.gextract("dense_track", intervs, iterator=200, keep_order=True)["intervalID"].tolist()
    [1, 1, 2, 2]
    """
    _check_kwargs("gextract", kwargs, ("progress", "progress_desc", "file", "intervals_set_out", "_sink", "_logical"))
    intervals = _check_scope_arg(intervals)
    if not isinstance(keep_order, (bool, _numpy.bool_)):
        raise ValueError("keep_order must be True or False")
    if keep_order and (kwargs.get("file") is not None or kwargs.get("intervals_set_out") is not None):
        raise ValueError("keep_order=True is not supported with file= or intervals_set_out=, which are written in "
                         "genome order")
    _checkroot()

    if device is not None and band is not None:
        raise ValueError("gextract(device=...) does not support band")

    # Capture caller namespace for user variable resolution (the caller of _suggest_file_output's
    # wrapper); with device=, only vars
    if device is not None:
        caller_ns = dict(vars or {})
    else:
        caller_ns = dict(vars) if vars is not None else _caller_namespace(depth=2)

    exprs = [expr] if isinstance(expr, str) else list(expr)
    if isinstance(colnames, str):
        colnames = [colnames]
    _check_colnames(colnames)
    translated = [_r_expr.translate(e) for e in exprs]
    if translated != exprs:
        if colnames is None:
            from ._gpu_funcs import colnames as default_names

            colnames = default_names(exprs, None)
        exprs = translated
    if intervals_join not in ("id", "intervals", "none"):
        raise ValueError(
            f"intervals_join must be one of 'id', 'intervals', 'none'; got {intervals_join!r}"
        )

    if intervals_join == "intervals":
        if kwargs.get("file") is not None:
            raise ValueError(
                "intervals_join='intervals' is not supported with file= output "
                "(TSV writer cannot safely round-trip arbitrary column types)"
            )
        if kwargs.get("intervals_set_out") is not None:
            raise ValueError(
                "intervals_join='intervals' is not supported with intervals_set_out= "
                "(intervals sets only carry numeric coordinate columns)"
            )

    file = kwargs.get("file")
    intervals_set_out = kwargs.get("intervals_set_out")
    if file is not None and intervals_set_out is not None:
        raise ValueError("Cannot use both file and intervals_set_out arguments")

    # with intervals_set_out, the query below runs first (in pieces when it needs them)
    if device is None and intervals_set_out is None and _model_vt.needs_prepare(exprs):
        parts = None
        if band is None and not _by_row_edits(exprs):
            parts = _model_vt.scope_pieces(exprs, intervals, iterator, rows=True)
        if parts is not None:
            return _gextract_pieces(exprs, intervals, colnames, caller_ns, intervals_join, keep_order, kwargs, *parts)
        with _model_vt.prepared(exprs, intervals, iterator, row_tables=True) as iterator:
            return gextract(exprs, intervals, iterator, colnames, band, vars=caller_ns,
                            intervals_join=intervals_join, keep_order=keep_order, **kwargs)
    if intervals_set_out is not None:
        from .expr import _expr_is_2d

        inner = {k: v for k, v in kwargs.items() if k != "intervals_set_out"}
        with _no_max_data_size():   # limits each chromosome of the set (_save_intervals_set_out)
            df = gextract(exprs, intervals, iterator, colnames, band, vars=caller_ns, intervals_join=intervals_join,
                          device=device, **inner)
        names: list[str] = []
        for n in (colnames if colnames is not None else exprs):
            while colnames is None and n in {"chrom", "start", "end", *names}:
                n += "_"
            names.append(n)
        is_2d = _expr_is_2d(exprs, iterator) or _is_2d_intervals(intervals)
        coords = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"] if is_2d else ["chrom", "start", "end"]
        _save_intervals_set_out(df, intervals_set_out, coords + names)
        return None

    from .tracks import _check_computed_tracks

    _check_computed_tracks(exprs)

    if intervals is None:
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d, gintervals_all

        # the whole genome in the dimension of the iterator, as R's .misha$ALLGENOME
        intervals = _whole_genome_2d() if _expr_is_2d(exprs, iterator) else gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)
    intervals = _maybe_load_2d_intervals_set(intervals, exprs, iterator, band)
    intervals = _check_empty_scope_iterator(exprs, intervals, iterator, caller_ns)
    _check_dim_vtrack_implicit_iterator(exprs, intervals, iterator)
    if isinstance(intervals, pd.DataFrame) and len(intervals) == 0:
        device = None   # nothing to compute: the CPU path's empty result

    parquet_kw = _parquet_kw(file, intervals, exprs, colnames)

    # Capture for intervals_join post-processing. _preprocess_intervals_iterator
    # may mutate intervals, but the row order / column set we want for attach
    # is the post-loader, pre-iterator-preprocess state.
    input_intervals_for_join = intervals.copy() if isinstance(intervals, pd.DataFrame) else None

    if device is not None:
        from . import _gpu_funcs

        if colnames is not None and len(colnames) != len(exprs):
            raise ValueError(f"colnames length ({len(colnames)}) must match number of expressions ({len(exprs)})")
        names = _gpu_funcs.colnames(exprs, list(colnames) if colnames is not None else None)
        uvars = _gpu_funcs.user_vars(exprs, caller_ns)
        if file is not None:
            _write_extract_rows(file, _gpu_funcs.extract_frames(exprs, intervals, iterator, names, device, uvars),
                                names, parquet_kw)
            return None
        df = _gpu_funcs.extract(exprs, intervals, iterator, names, device, uvars)
        return _apply_extract_output(df, intervals_set_out, intervals_join=intervals_join,
                                     input_intervals=input_intervals_for_join, keep_order=keep_order)

    # Virtual tracks whose edits address rows of the iterator: their literal edits for this query
    row_edits = _row_edits(exprs, intervals, iterator)
    n_rows = len(iterator) if row_edits and isinstance(iterator, pd.DataFrame) else 0

    # Handle DataFrame-as-iterator: intersect scope with iterator intervals
    intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(intervals, iterator)
    if row_edits and (_itr_id_map is None or len(_itr_id_map) != n_rows):
        raise _vt_edits.rows_unsupported(next(iter(row_edits)))     # the scan must give each row once

    # Route to 2D extraction if intervals are 2D
    if _is_2d_intervals(intervals):
        if colnames is not None and len(colnames) != len(exprs):
            raise ValueError(f"colnames length ({len(colnames)}) must match number of expressions ({len(exprs)})")
        names_2d = list(colnames) if colnames is not None else exprs
        if len(set(names_2d)) != len(names_2d):
            # a repeated name gets a "_", as the 1D scan names an expression given twice
            colnames = []
            for name in names_2d:
                while name in colnames:
                    name += "_"
                colnames.append(name)
        if file is not None:
            # Write the parts one after another, in chromosome-pair order.
            _extract_2d_to_file(
                lambda part: _gextract_2d(exprs, part, iterator=iterator, colnames=colnames, band=band,
                                          caller_ns=caller_ns),
                intervals, file, list(colnames) if colnames is not None else exprs, kwargs.get("progress"),
                kwargs.get("progress_desc", "gextract"), exprs, iterator, band,
            )
            return None
        df = _gextract_2d(
            exprs,
            intervals,
            iterator=iterator,
            colnames=colnames,
            band=band,
            caller_ns=caller_ns,
            logical=bool(kwargs.get("_logical")),
        )
        if df is not None and len(df) == 0 and intervals_set_out is None:
            df = None  # R returns NULL when the iterator gives no interval
        return _apply_extract_output(
            df, intervals_set_out, is_2d=True,
            intervals_join=intervals_join,
            input_intervals=input_intervals_for_join,
            keep_order=keep_order,
        )

    if band is not None:
        raise ValueError("band parameter is only supported with 2D intervals")

    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "gextract")

    if colnames is not None and len(colnames) != len(exprs):
        raise ValueError(f"colnames length ({len(colnames)}) must match number of expressions ({len(exprs)})")

    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())

    parsed = []
    used_tracks = set()
    used_vtracks = set()
    all_user_vars = {}
    for e in exprs:
        new_expr, expr_tracks, expr_vtracks, _ = _parse_expr_vars(e, track_names, vtrack_names)
        used_tracks.update(expr_tracks)
        used_vtracks.update(expr_vtracks)
        parsed.append((e, new_expr, expr_tracks, expr_vtracks))
        # Resolve user variables from the caller's namespace
        user_vars = _resolve_user_vars(new_expr, caller_ns)
        all_user_vars.update(user_vars)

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
        allowed_names |= set(all_user_vars.keys())
        try:
            compile_safe_expression(expr_eval, allowed_names)
        except UnsafeExpressionError as exc:
            raise _shared._unsafe_expression_error(orig_expr, exc) from exc

    # When no explicit iterator is given, a value-based vtrack defaults to its
    # source track's native iterator (R parity), not the whole interval.
    if iterator is None and used_vtracks:
        _check_dense_bin_sizes(exprs, used_vtracks)
        _inferred_it = _infer_iterator_from_vtracks(used_vtracks, sparse=not used_tracks)
        if _inferred_it is not None:
            iterator = _inferred_it
            # An array source resolves to its track name; expand it to the array
            # bins (one iterator interval per bin) via the same path a string
            # track iterator uses, and refresh the intervalID remap.
            if isinstance(iterator, str):
                intervals, iterator, _itr_id_map = _preprocess_intervals_iterator(
                    intervals, iterator
                )

    if iterator is None and not used_tracks:
        _check_seq_vtrack_iterator(exprs, used_vtracks)  # a physical track gives the iterator
        _check_df_vtrack_iterator(exprs, used_vtracks)

    # Check if vtracks can go through C++ path
    cpp_vtracks_extract = used_vtracks and _can_vtracks_use_cpp(used_vtracks) and not all_user_vars

    def extract_frame(scope, id_map, prog, allow_parallel, sink=None):
        """The rows of the expressions over *scope* (a scope after the iterator preprocessing
        above), in the order of the scan, their intervalID mapped through *id_map*, or None if
        there are none. *allow_parallel*: whether the Python fork paths may be used. *sink*: the
        matrix extract's (see _gextract_matrix_chunks); True is returned when the values were
        written into it, which a C++ scan in this process does."""

        if (not used_vtracks and not all_user_vars) or cpp_vtracks_extract:
            if len(scope) == 0 and (iterator is None or (isinstance(iterator, numbers.Real)
                                                         and not isinstance(iterator, bool))):
                return None     # the C++ scan has no row and reads nothing
            vtracks_dict = None
            if cpp_vtracks_extract:
                vtracks_dict = _build_vtracks_dict(used_vtracks, row_edits,
                                                   None if id_map is None else _numpy.asarray(id_map) - 1)
            # The track-parallel strategy forks Python workers, each extracting some of the
            # expressions; otherwise (the tiles strategy) the C++ scan forks, as R misha's,
            # whatever the iterator: its kids return the rows of one process, intervalIDs included.
            # Not with a custom progress callback, which a forked worker cannot call, or for a
            # part of a file= output.
            df = None
            if (
                _resolve_parallel_strategy(
                    str(CONFIG.get("multitasking_strategy", "auto")),
                    n_exprs=len(exprs),
                    iterator=iterator,
                    n_intervals=len(scope),
                ) == "tracks"
                and _config_multitasking(CONFIG)
                and _effective_max_procs(CONFIG) > 1
                and not callable(prog)
                and allow_parallel
            ):
                df = _parallel_extract_tracks(
                    exprs, scope, iterator, CONFIG, vtracks_dict=vtracks_dict,
                )

            if df is None:
                if sink is not None:
                    # the sink's rows and starts are per interval of the caller's scope: here per
                    # interval of the scope of the scan
                    out, rows, starts, bin_size = sink
                    idx = slice(None) if id_map is None else _numpy.asarray(id_map) - 1
                    rows = _numpy.ascontiguousarray(rows[idx], dtype=_numpy.int64)
                    starts = _numpy.ascontiguousarray(starts[idx], dtype=_numpy.int64)
                    sink = (out, rows, starts, bin_size) if len(rows) == len(scope) else None
                with _progress_context(prog, desc=progress_desc):
                    result = _pymisha.pm_extract(
                        exprs,
                        _df2pymisha(scope),
                        iterator,
                        CONFIG,
                        vtracks_dict,
                        sink,
                    )
                if result is True:
                    return True
                df = _pymisha2df(result)
            df = _remap_interval_ids(df, id_map)
            if colnames is not None and df is not None and isinstance(df, _pandas.DataFrame):
                # Build rename map: old expression columns -> new names
                # The C++ path names columns after the expression strings
                non_meta = [c for c in df.columns if c not in ("chrom", "start", "end", "intervalID")]
                if len(non_meta) == len(colnames):
                    rename_map = dict(zip(non_meta, colnames, strict=False))
                    df = df.rename(columns=rename_map)
            return df

        _log_one_process("gextract", _python_path_reason(used_vtracks, all_user_vars))
        track_arrays = {}
        base_df = None
        iter_df = None

        if used_tracks:
            if iterator is None and used_vtracks:
                _check_dense_bin_sizes(exprs, used_vtracks)
            track_exprs = list(used_tracks)
            base_result = _pymisha.pm_extract(track_exprs, _df2pymisha(scope), iterator, CONFIG)
            base_df = _pymisha2df(base_result)
            if base_df is None:     # no iterator interval in the scope
                return None
            base_df = _remap_interval_ids(base_df, id_map)
            for tname in track_exprs:
                col = tname
                if col not in base_df.columns:
                    raise KeyError(f"Track column not found for '{tname}'")
                track_arrays[tname] = base_df[col].to_numpy(dtype=float, copy=False)

            iter_df = base_df[["chrom", "start", "end", "intervalID"]]
        else:
            if iterator is None:
                # Array-slice vtracks can determine their own iterator from the
                # query intervals (one output row per input interval).
                all_array_slice = used_vtracks and all(
                    _shared._VTRACKS.get(vt, {}).get("kind") == "array_slice"
                    for vt in used_vtracks
                )
                if all_array_slice:
                    # Use intervals as-is, assigning intervalID 1..N
                    # By this point intervals is guaranteed to be a DataFrame
                    # (preprocessing above resolves named sets); the cast is purely
                    # to narrow the static type away from the input str alternative.
                    assert isinstance(scope, _pandas.DataFrame)
                    iter_df = scope.copy()
                    iter_df["intervalID"] = _numpy.arange(1, len(iter_df) + 1, dtype=int)
                    iter_df = _remap_interval_ids(iter_df, id_map)
                elif len(exprs) == 1:
                    raise ValueError(_shared._with_no_tracks_hint(
                        f"Cannot implicitly determine iterator policy:\n"
                        f'track expression "{exprs[0]}" does not contain any tracks.', exprs
                    ))
                else:
                    raise ValueError(_shared._with_no_tracks_hint(
                        "Cannot implicitly determine iterator policy: track expressions do not contain any tracks.",
                        exprs
                    ))
            else:
                # intervalID as the branch above: the caller's scope row, not the
                # row of the intersected scope a DataFrame/track iterator made
                iter_df = _remap_interval_ids(_iterated_intervals(scope, iterator), id_map)

        if iter_df is None or len(iter_df) == 0:
            return None

        n_rows = len(iter_df)
        # Measured at 2M to 17M rows: 240 bytes a row with one expression of tracks and variables, 288
        # with four, of which 80 (the tracks' values and the iterator's rows) are held here; 145
        # without tracks, of which 33 are.
        _check_memory("gextract", n_rows, (144 if used_tracks else 96) + 16 * len(exprs))
        chunk_size = _shared._config_count("eval_buf_size")
        compiled = []
        result_cols = []
        # Match the C++ PMDataFrame dedup: when two expressions resolve to the same name,
        # append '_' until unique so each keeps its own column. Names the caller gives
        # are kept as given, as on the C++ path.
        used_colnames = {"chrom", "start", "end"}
        for i, (orig_expr, expr_eval, expr_tracks, expr_vtracks) in enumerate(parsed):
            colname = colnames[i] if colnames is not None else orig_expr
            if colnames is None:
                while colname in used_colnames:
                    colname += "_"
                used_colnames.add(colname)
            allowed_names = {
                "np",
                "numpy",
                "CHROM",
                "START",
                "END",
                *(_expr_safe_name(t) for t in expr_tracks),
                *(_expr_safe_name(vt) for vt in expr_vtracks),
            }
            allowed_names |= set(all_user_vars.keys())
            try:
                code_obj = compile_safe_expression(expr_eval, allowed_names)
            except UnsafeExpressionError as exc:
                raise _shared._unsafe_expression_error(orig_expr, exc) from exc
            compiled.append((i, code_obj, expr_tracks, expr_vtracks))
            result_cols.append(colname)

        result_arrays = [_numpy.empty(n_rows, dtype=float) for _ in result_cols]

        chrom_vals = iter_df["chrom"].to_numpy()
        start_vals = iter_df["start"].to_numpy(dtype=int, copy=False)
        end_vals = iter_df["end"].to_numpy(dtype=int, copy=False)

        # Pre-compute vtrack values once for all intervals (avoids per-chunk recomputation)
        precomputed_vtracks = {}
        if used_vtracks:
            all_intervals = iter_df[["chrom", "start", "end"]]
            for vt in used_vtracks:
                precomputed_vtracks[vt] = _compute_vtrack_values(
                    vt, all_intervals, row_edits=row_edits.get(vt),
                    rows=iter_df["intervalID"].to_numpy(dtype=_numpy.int64) - 1)

        with _progress_context(prog, total=n_rows, desc=progress_desc) as progress_cb:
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

                for vt, arr in precomputed_vtracks.items():
                    local_ns[_expr_safe_name(vt)] = arr[sl]

                local_ns.update(all_user_vars)

                for col_i, code_obj, _expr_tracks, _expr_vtracks in compiled:
                    result_arrays[col_i][sl] = _eval_values(code_obj, local_ns, exprs[col_i], end_idx - start_idx)

                if progress_cb:
                    total = n_rows
                    done = end_idx
                    pct = int(done * 100.0 / total) if total else 100
                    progress_cb(done, total, pct)

            if progress_cb:
                progress_cb(n_rows, n_rows, 100)

        # by position: a value column may repeat a name the caller gave
        cols = [chrom_vals, start_vals, end_vals, *result_arrays,
                iter_df["intervalID"].to_numpy(dtype=int, copy=False)]
        result_df = _pandas.DataFrame(dict(enumerate(cols)))
        result_df.columns = _pandas.Index(["chrom", "start", "end", *result_cols, "intervalID"])
        return result_df


    # file= output is written as the rows come, a part of the scope at a time, as R misha writes
    # it, and the size of the result is not limited
    if file is not None:
        binsize = None
        if isinstance(iterator, (int, _numpy.integer)) and not isinstance(iterator, bool) and int(iterator) > 0:
            binsize = int(iterator)
        elif iterator is None:
            from .gsynth import _implicit_binsize

            binsize = _implicit_binsize(exprs)
        _extract_to_file(
            # as before, a part is not split between Python workers; the C++ scan may fork
            lambda scope, id_map: extract_frame(scope, id_map, False, False),
            intervals, iterator, binsize, _itr_id_map,
            input_intervals_for_join if isinstance(input_intervals_for_join, pd.DataFrame) else None, file,
            list(colnames) if colnames is not None else exprs, parquet_kw, progress, progress_desc,
        )
        return None

    scope, scope_ids = intervals, _itr_id_map
    if scope_ids is None and isinstance(scope, pd.DataFrame):   # (an intervals iterator's are in order)
        order = _scan_order(scope)
        if order is not None:
            scope, scope_ids = scope.iloc[order].reset_index(drop=True), order + 1
    df = extract_frame(scope, scope_ids, progress, True, kwargs.get("_sink"))
    if df is True:
        return True
    return _apply_extract_output(
        df, intervals_set_out, is_2d=False,
        intervals_join=intervals_join,
        input_intervals=input_intervals_for_join,
        keep_order=keep_order,
    )


def gextract_matrix(
    expr: str | list[str],
    intervals: pd.DataFrame | str,
    iterator: int | tuple[int, int] = 1,
    colnames: str | list[str] | None = None,
    device: Any = None,
    pad: bool = False,
    band: tuple[int, int] | None = None,
) -> Any:
    """Return track expression values over equal-width intervals as a matrix.

    Evaluates track expressions in fixed bins over each interval, like
    :func:`gextract` with an iterator, and returns the values as an array
    with one row per interval and one column per bin. For 2D intervals it
    returns one matrix of cells per interval (see below).

    All intervals must have the same width ``W``, and *iterator* must divide
    it. Row ``i`` of the result holds the values of row ``i`` of *intervals*,
    in ``W // iterator`` columns ordered by genomic coordinate, left to right.
    A ``strand`` column is ignored: columns are in genomic order on both
    strands. Rows may be unsorted, duplicated, overlapping or on several
    chromosomes; each one is extracted on its own.

    The bins start at each interval's start, as in :func:`giterator_intervals`
    with ``interval_relative=True``: column ``j`` (0-based) of row ``i``
    covers ``[start_i + j * iterator, start_i + (j + 1) * iterator)``. When
    every start is a multiple of *iterator* these are the bins of gextract's
    integer iterator. As in gextract, an interval that starts before 0 or
    extends past the end of its chromosome is an error, unless *pad* is True.

    Each value is the one gextract returns for that bin as an iterator
    interval, NaN included. For a dense track, a bin that overlaps several of
    the track's bins gets the plain mean of their non-NaN values, not
    weighted by the length of each overlap. The result is allocated once and
    filled by calling gextract on consecutive chunks of *intervals*, so
    memory use stays close to the size of the result.

    2D intervals. *iterator* is then the size ``(w, h)`` of a cell, as in
    gextract's 2D iterator. All intervals must have the same width
    ``W1 = end1 - start1`` and the same height ``W2 = end2 - start2`` (the
    two may differ), ``w`` must divide ``W1`` and ``h`` must divide ``W2``.
    Element ``[i, j, k]`` of the result (``[i, j, k, e]`` for several
    expressions) is the cell ``[start1_i + j * w, start1_i + (j + 1) * w)`` x
    ``[start2_i + k * h, start2_i + (k + 1) * h)`` of row ``i``: axis 1
    follows the first coordinate and axis 2 the second, both in genomic
    order. When every ``start1`` is a multiple of ``w`` and every ``start2``
    a multiple of ``h``, these are the cells of
    ``gextract(expr, intervals, iterator=(w, h))``; otherwise they start at
    each interval's corner, and each value is the one gextract returns with
    the cells themselves as a 2D intervals iterator. Rows may be cis or
    trans, on several chromosome pairs, unsorted, duplicated or
    overlapping. *band* is applied as in
    gextract. A cell without data holds what gextract gives it: 0 for an
    ``area``, ``exists`` or ``size`` virtual track, NaN for the others (a 2D
    track itself, ``avg``, ``weighted.sum``, ``min``, ``max``, ...). A cell
    for which gextract returns no row, outside the band or (with a band) in
    a trans interval, is NaN. Both triangles of a cis region are read as the
    track stores them; contacts imported by
    :func:`gtrack_2d_import_contacts` are stored in both orientations. The
    expressions must be element-wise, as in :func:`gextract_to_npy`. The
    cells are computed in blocks of at most about a million per gextract
    call, so memory use stays close to the size of the result.

    Parameters
    ----------
    expr : str or list of str
        One or more track expressions, as in :func:`gextract`.
    intervals : DataFrame or str
        1D intervals of equal width, 2D intervals of equal width and height,
        or the name of an intervals set.
    iterator : int or (int, int), default 1
        Bin size: a positive integer that divides the width of the intervals.
        For 2D intervals, the cell size ``(w, h)``, two positive integers.
    colnames : str or list of str, optional
        Checked against the number of expressions, as in :func:`gextract`.
        A numpy array has no dimension names: the last dimension follows the
        order of *expr*.
    device : str or torch.device, optional
        Compute the values with torch on this device, as ``gextract(..., device=)``
        (the result is a numpy array all the same). The expressions cannot use
        variables of the caller. 1D intervals only. Default None: the CPU path.
    pad : bool, default False
        If True, an interval may run past either end of its chromosome: a bin
        that is not wholly inside the chromosome is NaN, as the signal bins of
        ``ml.WindowDataset(pad=True)``, and every other bin has the value it
        has without *pad*. The chromosome must exist. If False, such an
        interval is an error. 1D intervals only.
    band : tuple of (int, int), optional
        Diagonal band ``(d1, d2)`` for 2D intervals, as in :func:`gextract`.

    Returns
    -------
    numpy.ndarray
        float64 of shape ``(len(intervals), W // iterator)`` for one
        expression, or ``(len(intervals), W // iterator, len(expr))`` for a
        list of several. For 2D intervals, ``(len(intervals), W1 // w, W2 // h)``
        or ``(len(intervals), W1 // w, W2 // h, len(expr))``.

    See Also
    --------
    gextract : Track expression values as a DataFrame.
    giterator_intervals : The bins, with ``interval_relative=True``.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> intervs = pm.gintervals(["1", "2"], [1000, 2000], [1100, 2100])
    >>> pm.gextract_matrix("dense_track", intervs).shape
    (2, 100)
    >>> pm.gextract_matrix(["dense_track", "sparse_track"], intervs, iterator=10).shape
    (2, 10, 2)
    >>> unaligned = pm.gintervals(["1", "2"], [1005, 2017], [1101, 2113])
    >>> pm.gextract_matrix("dense_track", unaligned, iterator=32).shape
    (2, 3)

    A window that starts 25 bp before chr1: its first three 10 bp bins are NaN.

    >>> import numpy as np
    >>> import pandas as pd
    >>> edge = pd.DataFrame({"chrom": ["chr1"], "start": [-25], "end": [75]})
    >>> m = pm.gextract_matrix("dense_track", edge, iterator=10, pad=True)
    >>> m.shape, np.isnan(m[0, :4]).tolist()
    ((1, 10), [True, True, True, False])

    A 200 kb x 100 kb region of a 2D track in 10 kb cells:

    >>> pm.gvtrack_create("rects_area", "rects_track", func="area")
    >>> region = pm.gintervals_2d("1", 0, 200000, "1", 100000, 200000)
    >>> pm.gextract_matrix("rects_area", region, iterator=(10000, 10000)).shape
    (1, 20, 10)
    >>> pm.gvtrack_rm("rects_area")
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _checkroot()
    return _gextract_matrix(expr, intervals, iterator, colnames, {} if device is not None else
                            _caller_namespace(depth=1), device, pad=pad, band=band)


def _gextract_matrix(
    expr: str | list[str],
    intervals: pd.DataFrame | str,
    iterator: int | tuple[int, int],
    colnames: str | list[str] | None,
    caller_ns: dict[str, Any],
    device: Any = None,
    out: Any = None,
    pad: bool = False,
    band: tuple[int, int] | None = None,
) -> Any:
    """gextract_matrix with the namespace its expressions' variables are looked up in. *out*: a
    float array of shape (intervals, bins, expressions), of any strides, to fill and return in
    place of a new float64 one; the values are cast to its type (1D intervals only)."""
    from .intervals import gintervals_load

    exprs = [expr] if isinstance(expr, str) else list(expr)
    if isinstance(colnames, str):
        colnames = [colnames]
    if colnames is not None and len(colnames) != len(exprs):
        raise ValueError("Number of column names must match the number of track expressions")
    if not isinstance(pad, (bool, _numpy.bool_)):
        raise ValueError("pad must be True or False")

    if isinstance(intervals, str):
        intervals = gintervals_load(intervals)
    if isinstance(intervals, pd.DataFrame) and list(intervals.columns[:6]) == _COLS_2D:
        if len(intervals) == 0:
            raise ValueError("intervals is empty")
        if pad:
            raise ValueError("gextract_matrix(pad=True) supports 1D intervals only: cut 2D intervals at the "
                             "chromosome ends")
        return _gextract_matrix_2d(exprs, intervals, iterator, band, caller_ns, device)
    if not isinstance(intervals, pd.DataFrame) or list(intervals.columns[:3]) != ["chrom", "start", "end"]:
        raise ValueError("intervals must be 1D or 2D intervals")
    if len(intervals) == 0:
        raise ValueError("intervals is empty")
    if band is not None:
        raise ValueError("band parameter is only supported with 2D intervals")
    if (
        isinstance(iterator, (bool, _numpy.bool_))
        or not isinstance(iterator, numbers.Real)
        or not math.isfinite(iterator)
        or iterator <= 0
        or iterator != int(iterator)
    ):
        raise ValueError("iterator must be a positive integer bin size")
    iterator = int(iterator)

    starts = intervals["start"].to_numpy(dtype=_numpy.int64)
    width = int(intervals["end"].iloc[0]) - int(starts[0])
    if width <= 0 or not (intervals["end"].to_numpy(dtype=_numpy.int64) - starts == width).all():
        raise ValueError("All intervals must have the same positive width")
    if width % iterator:
        raise ValueError(f"iterator ({iterator}) does not divide the width of the intervals ({width})")
    # gextract's integer iterator places bins at multiples of iterator on the
    # chromosome; they are the interval-relative bins only when every start is
    # on that grid
    relative = bool((starts % iterator).any())

    num_intervals = len(intervals)
    num_bins = width // iterator
    num_exprs = len(exprs)
    if out is None:
        # measured: 8 bytes a value, and those of a chunk (below)
        _check_memory("gextract_matrix", num_intervals * num_bins * num_exprs, 8, "values", False)
        res = _numpy.full((num_intervals, num_bins, num_exprs), _numpy.nan)
    else:
        if out.shape != (num_intervals, num_bins, num_exprs):
            raise ValueError(f"out has shape {out.shape}, not {(num_intervals, num_bins, num_exprs)}")
        res = out
        res[...] = _numpy.nan
    intervals = intervals[["chrom", "start", "end"]]
    # the intervals given to gextract and the row of the result of each
    rows = _numpy.arange(num_intervals)
    if pad:
        intervals, rows = _bins_in_chromosome(intervals, starts, iterator, num_bins)
    # about 4e6 values per gextract call, within max_data_size rows. A larger chunk raises
    # the peak memory (a gextract DataFrame takes several times its values); a smaller one
    # repeats the setup of a call, which lists the directory of every track, more often
    chunk_values = _memory_rows(min(4e6 / num_exprs, _shared._config_limit("max_data_size")),
                                _extract_row_bytes(num_exprs), 0.5)
    chunk_rows = max(1, int(chunk_values // num_bins))

    with _shared._eval_buf_size(_matrix_eval_buf_size(exprs, caller_ns) if device is None else None):
        _gextract_matrix_chunks(res, exprs, intervals, rows, starts[rows], iterator, relative, chunk_rows, caller_ns,
                                device)
    return res[:, :, 0] if num_exprs == 1 and out is None else res


def _bins_in_chromosome(intervals: pd.DataFrame, starts: Any, iterator: int, num_bins: int) -> tuple[pd.DataFrame, Any]:
    """For gextract_matrix(pad=True): *intervals* cut to their bins that lie wholly inside their
    chromosome, without the intervals that have none, and the row of *intervals* each one comes
    from. Unchanged when every bin is inside."""
    from .intervals import _normalize_chroms
    from .windows import _chrom_sizes

    chroms = intervals["chrom"]
    if isinstance(chroms.dtype, pd.CategoricalDtype):
        chroms = chroms.astype(object)
    codes, names = pd.factorize(chroms, use_na_sentinel=False)
    # an unknown chromosome is gextract's error
    lengths = _chrom_sizes(_normalize_chroms([str(c) for c in names]))[codes]
    first = _numpy.clip(-(starts // iterator), 0, num_bins)
    last = _numpy.clip((lengths - starts) // iterator, 0, num_bins)
    if (first == 0).all() and (last == num_bins).all():
        return intervals, _numpy.arange(len(intervals))
    rows = _numpy.flatnonzero(last > first)
    cut = intervals.iloc[rows].reset_index(drop=True)
    cut = cut.assign(start=starts[rows] + first[rows] * iterator, end=starts[rows] + last[rows] * iterator)
    return cut, rows


# The evaluation buffer of the matrix extract's scans, in iterator intervals. Python evaluates an
# expression that calls a function, such as np.nan_to_num(track), once per buffer: for 46 of them
# over 6,144 bins a window, 2.6 ms per window at CONFIG's default 1,000, 1.3 at 4,096, 0.95 at
# 8,192, 1.0 at 32,768 and 2.1 at 131,072 (the buffers no longer fit the cache).
_MATRIX_EVAL_BUF_SIZE = 8192


def _matrix_eval_buf_size(exprs: list[str], caller_ns: dict[str, Any]) -> int | None:
    """The evaluation buffer for the matrix extract of *exprs* (_shared._eval_buf_size), None to
    leave CONFIG's: a larger one when the value of every expression for a bin is independent of
    the other bins (an expression such as ``t - np.nanmean(t)`` is evaluated per buffer, so its
    values depend on the buffer's size)."""
    size = _shared._config_count("eval_buf_size")
    if size >= _MATRIX_EVAL_BUF_SIZE:
        return None
    try:
        _check_npy_expressions(exprs, caller_ns)
    except Exception:
        return None
    return _MATRIX_EVAL_BUF_SIZE


def _gextract_matrix_chunks(res, exprs, intervals, rows, starts, iterator, relative, chunk_rows, caller_ns, device):
    """Fills *res* (intervals x bins x expressions) for _gextract_matrix, *chunk_rows* intervals
    per gextract call: interval k of *intervals* fills row rows[k] of *res*, its bins counted from
    starts[k]. A float32 or float64 *res* is given to gextract as a sink (private ``_sink``: the
    array, and for each interval of the call's scope its row in the array and the start its bins
    are counted from, and the bin size): a C++ scan in this process writes its values there and
    gextract returns True, with no DataFrame built. Otherwise (a Python evaluation, multitasking,
    a device) gextract returns its rows, which are put in place here."""
    from .intervals import giterator_intervals

    sink = device is None and res.dtype in (_numpy.float32, _numpy.float64)

    num_intervals = len(intervals)
    num_exprs = len(exprs)
    for first in range(0, num_intervals, chunk_rows):
        last = min(first + chunk_rows, num_intervals)
        chunk = intervals.iloc[first:last]
        if relative:
            bins = giterator_intervals(None, chunk, iterator=iterator, interval_relative=True)
            # the interval of each bin
            bin_intervals = first + bins["intervalID"].to_numpy() - 1
            bins = bins[["chrom", "start", "end"]]
            # the bins are also the scope: as an iterator alone, overlapping bins
            # of different intervals are merged into one block, but each scope
            # interval gets its own row, with intervalID pointing into bins
            vals = gextract(exprs, bins, iterator=bins, vars=caller_ns, progress=False, device=device,
                            _sink=(res, rows[bin_intervals], starts[bin_intervals], iterator) if sink else None)
            if vals is True:
                continue
            k = bin_intervals[vals["intervalID"].to_numpy() - 1]
        else:
            vals = gextract(exprs, chunk, iterator=iterator, vars=caller_ns, progress=False, device=device,
                            _sink=(res, rows[first:last], starts[first:last], iterator) if sink else None)
            if vals is True:
                continue
            k = first + vals["intervalID"].to_numpy() - 1
        # rows of vals map to cells by interval and start, not by their order
        cols = (vals["start"].to_numpy() - starts[k]) // iterator
        for i in range(num_exprs):
            res[rows[k], cols, i] = vals.iloc[:, 3 + i].to_numpy()


_COLS_2D = ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]

# Cells of the 2D matrix extract per gextract call, over the number of expressions plus one: a
# gextract row of a 2D cell, its six coordinates and its values in the scan and in the DataFrame,
# took about 300 bytes at the peak with one expression (see _gextract_matrix_2d)
_MATRIX_2D_CELLS = 2_000_000


def _gextract_matrix_2d(exprs: list[str], intervals: pd.DataFrame, iterator: Any, band: Any,
                        caller_ns: dict[str, Any], device: Any) -> Any:
    """gextract_matrix of 2D intervals (see its docstring).

    Each interval is cut into blocks of whole rows of cells (of parts of a row when a row alone is
    too large), and the blocks are computed by gextract calls of at most about chunk_cells cells,
    each over blocks that do not overlap: the intervals are first put into layers of disjoint ones
    (_matrix_2d_layers), and a call takes the blocks of one layer. The scope of a call is its
    blocks, its iterator the cell size, or, when the cells are not on gextract's grid of cells,
    the cells themselves as 2D intervals. Each row gextract returns lies in one cell, found from
    its start1 and start2; a cell that a band cuts is returned with the coordinates of its part in
    the band."""
    if device is not None:
        raise ValueError("gextract_matrix(device=...) supports 1D intervals only")
    if (
        isinstance(iterator, (str, bytes, pd.DataFrame))
        or not isinstance(iterator, collections.abc.Sequence | _numpy.ndarray)
        or len(iterator) != 2
        or any(
            isinstance(v, (bool, _numpy.bool_)) or not isinstance(v, numbers.Real) or not math.isfinite(v)
            or v <= 0 or not float(v).is_integer()
            for v in iterator
        )
    ):
        raise ValueError("iterator must be a pair of positive integers (width, height) for 2D intervals")
    w, h = int(iterator[0]), int(iterator[1])
    band = _validate_band(band)
    _check_npy_expressions(exprs, caller_ns, "gextract_matrix")

    from .intervals import _verify_2d_intervals

    _verify_2d_intervals(intervals)
    starts1 = intervals["start1"].to_numpy(dtype=_numpy.int64)
    starts2 = intervals["start2"].to_numpy(dtype=_numpy.int64)
    width = int(intervals["end1"].iloc[0]) - int(starts1[0])
    height = int(intervals["end2"].iloc[0]) - int(starts2[0])
    if (not (intervals["end1"].to_numpy(dtype=_numpy.int64) - starts1 == width).all()
            or not (intervals["end2"].to_numpy(dtype=_numpy.int64) - starts2 == height).all()):
        raise ValueError("All intervals must have the same positive width and the same positive height")
    if width % w:
        raise ValueError(f"iterator ({w}) does not divide the width of the intervals ({width})")
    if height % h:
        raise ValueError(f"iterator ({h}) does not divide the height of the intervals ({height})")
    # gextract's iterator of (w, h) cells places them at multiples of w and h
    relative = bool((starts1 % w).any() or (starts2 % h).any())

    num_intervals, n1, n2, num_exprs = len(intervals), width // w, height // h, len(exprs)
    _check_memory("gextract_matrix", num_intervals * n1 * n2 * num_exprs, 8, "values", False)
    res = _numpy.full((num_intervals, n1, n2, num_exprs), _numpy.nan)
    chunk_cells = max(1, int(min(_MATRIX_2D_CELLS / (num_exprs + 1), _shared._config_limit("max_data_size"))))
    chunk_cells = _memory_rows(chunk_cells, 300 * (num_exprs + 1) / 2, 0.5)
    # the blocks of an interval: rows of cells, or parts of one row
    cols = min(n2, chunk_cells)
    rows = max(1, min(n1, chunk_cells // cols))
    i0 = _numpy.repeat(_numpy.arange(0, n1, rows), -(-n2 // cols))
    j0 = _numpy.tile(_numpy.arange(0, n2, cols), -(-n1 // rows))
    i1, j1 = _numpy.minimum(i0 + rows, n1), _numpy.minimum(j0 + cols, n2)

    # the database's names of the chromosomes, so that an alias of a chromosome is that chromosome
    chroms1, codes1 = _matrix_2d_chroms(intervals["chrom1"], "chrom1")
    chroms2, codes2 = _matrix_2d_chroms(intervals["chrom2"], "chrom2")
    layers = _matrix_2d_layers(codes1, starts1, codes2, starts2, width, height)
    order = _numpy.argsort(layers, kind="stable")
    # the blocks, layer by layer, the intervals of a layer in their order
    blk_row = _numpy.repeat(order, len(i0))
    blk = _numpy.tile(_numpy.arange(len(i0)), num_intervals)
    blk_layer = layers[blk_row]
    per_call = max(1, chunk_cells // (rows * cols))
    first_of_layer = _numpy.searchsorted(blk_layer, blk_layer)
    calls = _numpy.flatnonzero(_numpy.r_[True, (blk_layer[1:] != blk_layer[:-1])
                                         | ((_numpy.arange(1, len(blk)) - first_of_layer[1:]) % per_call == 0)])
    names = [f"v{e}" for e in range(num_exprs)]
    for first, last in zip(calls, _numpy.r_[calls[1:], len(blk)], strict=True):
        k, b = blk_row[first:last], blk[first:last]
        scope = pd.DataFrame({
            "chrom1": chroms1[k], "start1": starts1[k] + i0[b] * w, "end1": starts1[k] + i1[b] * w,
            "chrom2": chroms2[k], "start2": starts2[k] + j0[b] * h, "end2": starts2[k] + j1[b] * h,
        })
        it = _matrix_2d_cells(scope, w, h) if relative else (w, h)
        vals = gextract(exprs, scope, iterator=it, colnames=names, band=band, vars=caller_ns, progress=False)
        if vals is None or not len(vals):
            continue
        rows_k = k[vals["intervalID"].to_numpy() - 1]
        i = (vals["start1"].to_numpy() - starts1[rows_k]) // w
        j = (vals["start2"].to_numpy() - starts2[rows_k]) // h
        for e, name in enumerate(names):
            res[rows_k, i, j, e] = vals[name].to_numpy(dtype=float)
    return res[..., 0] if num_exprs == 1 else res


def _matrix_2d_chroms(col: Any, name: str) -> tuple[Any, Any]:
    """The database's names of the chromosomes of 2D intervals' column *name*, and a code for each
    (the same for the same chromosome)."""
    from .intervals import _normalize_chroms

    codes, names = _pandas.factorize(_chrom_names(col, name))
    chrom_of_name, chroms = _pandas.factorize(_numpy.asarray(_normalize_chroms(list(names)), dtype=object))
    return _numpy.asarray(chroms, dtype=object)[chrom_of_name[codes]], chrom_of_name[codes]


def _matrix_2d_layers(codes1: Any, starts1: Any, codes2: Any, starts2: Any, width: int, height: int) -> Any:
    """For 2D intervals that are all *width* x *height*, on the chromosomes of *codes1* and
    *codes2*, a layer (0, 1, ...) for each, the intervals of a layer disjoint. All are in layer 0
    when they are disjoint on a check without a quad tree. Otherwise an interval falls in a tile
    of the grid of width x height tiles of its chromosome pair and can meet only intervals of the
    same tile and of the 8 around it; its layer is set by the parity of the tile's column and row
    and by its rank among the intervals of its tile, so two intervals of a layer are in different
    tiles of the same parities, two tiles or more apart in one of the coordinates, where they
    cannot meet."""
    codes1 = _numpy.asarray(codes1, dtype=_numpy.int64)
    codes2 = _numpy.asarray(codes2, dtype=_numpy.int64)
    if _pymisha.pm_2d_known_disjoint(codes1, starts1, starts1 + width, codes2, starts2, starts2 + height):
        return _numpy.zeros(len(starts1), dtype=_numpy.int64)
    tile1, tile2 = starts1 // width, starts2 // height
    rank = (_pandas.DataFrame({"c1": codes1, "c2": codes2, "t1": tile1, "t2": tile2})
            .groupby(["c1", "c2", "t1", "t2"], sort=False).cumcount().to_numpy())
    return _numpy.unique(rank * 4 + (tile1 % 2) * 2 + tile2 % 2, return_inverse=True)[1].reshape(-1)


def _matrix_2d_cells(blocks: pd.DataFrame, w: int, h: int) -> pd.DataFrame:
    """The w x h cells of 2D *blocks* (each a whole number of cells from its corner), as 2D
    intervals, the cells of a block row by row."""
    n1 = ((blocks["end1"] - blocks["start1"]) // w).to_numpy()
    n2 = ((blocks["end2"] - blocks["start2"]) // h).to_numpy()
    sizes = n1 * n2
    owner = _numpy.repeat(_numpy.arange(len(blocks)), sizes)
    local = _numpy.arange(int(sizes.sum())) - _numpy.repeat(_numpy.cumsum(sizes) - sizes, sizes)
    start1 = blocks["start1"].to_numpy()[owner] + local // n2[owner] * w
    start2 = blocks["start2"].to_numpy()[owner] + local % n2[owner] * h
    return pd.DataFrame({
        "chrom1": blocks["chrom1"].to_numpy()[owner], "start1": start1, "end1": start1 + w,
        "chrom2": blocks["chrom2"].to_numpy()[owner], "start2": start2, "end2": start2 + h,
    })


# Peak memory of a gextract call over the size of its result as float64 columns
# (chrom, start, end, intervalID and the values): about 2.5 measured, rounded up
_EXTRACT_COPIES = 3


# By expression with safe names (_parse_expr_vars): whether _elementwise accepts it
_ELEMENTWISE: dict[str, bool] = {}


def _elementwise(parsed: str) -> bool:
    """Whether the value of expression *parsed* (with safe names) for a bin is independent of the
    other bins: element-wise operators, ufuncs and a few numpy functions only. A function of the
    text alone, kept (expr._memo_put)."""
    from ._safe_eval import _normalize_logical_precedence

    got = _ELEMENTWISE.get(parsed)
    if got is not None:
        return got
    numpy_functions = {"around", "clip", "isneginf", "isposinf", "nan_to_num", "round", "where"}
    tree = ast.parse(_normalize_logical_precedence(parsed).strip(), mode="eval")
    got = True
    for node in ast.walk(tree):
        allowed = isinstance(node, (ast.Expression, ast.Name, ast.Constant, ast.Load, ast.operator,
                                    ast.unaryop, ast.cmpop, ast.BinOp, ast.UnaryOp, ast.Compare, ast.keyword))
        if isinstance(node, (ast.MatMult, ast.Not, ast.In, ast.NotIn, ast.Is, ast.IsNot)):
            allowed = False
        elif isinstance(node, ast.Compare):
            allowed = len(node.ops) == 1
        elif isinstance(node, ast.keyword):
            allowed = node.arg not in (None, "out")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id in ("np", "numpy"):
                attr = getattr(_numpy, node.attr, None)
                allowed = (node.attr in numpy_functions or isinstance(attr, numbers.Number)
                           or isinstance(attr, _numpy.ufunc) and attr.signature is None
                           or isinstance(attr, type) and issubclass(attr, _numpy.number))
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                allowed = fn.id in ("abs", "round", "float", "int")
            elif isinstance(fn, ast.Attribute):
                allowed = fn.attr != "where" or len(node.args) == 3
        if not allowed:
            got = False
            break
    _memo_put(_ELEMENTWISE, parsed, got)
    return got


def _check_npy_expressions(exprs: list[str], caller_ns: dict[str, Any], caller: str = "gextract_to_npy") -> None:
    """Require expressions whose value for a bin is independent of the other bins in a scan;
    *caller* names the function in the errors."""
    from .summary import _validate_expr_security

    tracks, vtracks = _track_names_set(), set(_shared._VTRACKS)
    for expr in exprs:
        parsed, _, used_vtracks, _ = _parse_expr_vars(expr, tracks, vtracks)
        try:    # as gextract, before the checks of gextract_to_npy
            _validate_expr_security(expr, tracks, vtracks, _resolve_user_vars(parsed, caller_ns))
        except UnsafeExpressionError as exc:
            raise _shared._unsafe_expression_error(expr, exc) from exc
        for name in sorted(used_vtracks):
            if _shared._VTRACKS[name].get("func") in {"sample", "sample.pos.abs", "sample.pos.relative"}:
                raise ValueError(f"{caller} does not support stochastic virtual track {name!r}. "
                                 "Use gextract to evaluate sampling virtual tracks.")
        if not _elementwise(parsed):
            raise ValueError(f"{caller} requires element-wise expressions, got {expr!r}. "
                             "Use gextract for expressions that depend on multiple bins.")
        for name, value in _resolve_user_vars(parsed, caller_ns).items():
            if not (isinstance(value, (numbers.Real, _numpy.bool_))
                    or isinstance(value, _numpy.ndarray) and value.ndim == 0 and value.dtype.kind in "biuf"):
                raise ValueError(f"{caller} requires a numeric scalar for expression variable {name!r}")


def gextract_to_npy(
    expr: str | list[str],
    binsize: int,
    path: str | os.PathLike[str],
    intervals: pd.DataFrame | str | None = None,
    colnames: str | list[str] | None = None,
    dtype: Any = "float32",
    overwrite: bool = False,
    max_memory_gb: float = 2.0,
) -> str:
    """Write track expression values in fixed bins to one ``.npy`` file per chromosome.

    Evaluates the expressions in bins of *binsize* along whole chromosomes,
    like :func:`gextract` with ``iterator=binsize``, and writes for each
    chromosome an array of shape ``(n_bins, len(expr))`` to
    ``<path>/<chrom>.npy``, to be opened with
    ``numpy.load(file, mmap_mode="r")``. The values are extracted and written
    in pieces, so memory use does not grow with the size of the genome or the
    size of the output.

    Row ``i`` of a chromosome's array is the bin
    ``[i * binsize, (i + 1) * binsize)``. The last row is the rest of the
    chromosome when *binsize* does not divide its length, so ``n_bins`` is the
    length divided by *binsize*, rounded up. Each value is the one gextract
    returns for that bin, NaN included.

    ``<path>/metadata.json`` describes the output::

        {"format": "npy-dir-v1",
         "track_names": [...],       # the columns, in order
         "exprs": [...],             # the expressions of the columns
         "bin_size": 20,
         "chromosomes": [...],       # in genome order
         "chrom_sizes": {chrom: length},
         "n_bins": {chrom: rows},
         "dtype": "float32",
         "pymisha_version": "...",
         "groot": "..."}

    A chromosome is written under the name ``<chrom>.npy.tmp`` and renamed
    when it is complete, and ``metadata.json`` is written last: a directory
    without ``metadata.json`` is the output of a run that did not finish.

    When *path* ends with ``.zarr`` the output is a zarr group instead (this
    needs the ``zarr`` package, version 3 or later), with one array per
    chromosome and the contents of ``metadata.json`` as the attributes of the
    group, set last.

    Parameters
    ----------
    expr : str or list of str
        Element-wise track expressions, as in :func:`gextract`. Each expression
        must evaluate each bin independently. Use :func:`gextract` for reductions
        such as ``np.nanmean(track)``, other operations across bins, and
        stochastic virtual tracks such as ``sample.pos.abs``.
    binsize : int
        Bin size in bp.
    path : str or path-like
        Output directory, created if needed.
    intervals : DataFrame or str, optional
        1D intervals, or the name of an intervals set. Only chromosomes with
        an interval are written, each as a whole chromosome in which the bins
        outside the intervals are NaN; a bin that an interval covers in part
        has the value gextract returns for that part. Each bin can intersect
        at most one interval. Default: the whole genome.
    colnames : str or list of str, optional
        Names of the columns in ``metadata.json``. Default: the expressions.
    dtype : numpy floating dtype, default "float32"
        Type of the arrays.
    overwrite : bool, default False
        If False, a *path* that exists and is not an empty directory is an
        error. If True, ``metadata.json`` is removed first and each chromosome
        file is replaced when its new version is complete; other files in the
        directory are left as they are (a zarr group is emptied first).
    max_memory_gb : float, default 2.0
        Approximate limit on the memory the extraction uses, which sets the
        number of bins extracted by each gextract call.

    Returns
    -------
    str
        *path*.

    Raises
    ------
    FileExistsError
        If *path* exists, is not an empty directory, and *overwrite* is False.
    BlockingIOError
        If another export is writing to *path*.
    ValueError
        If *binsize* is not a positive integer, *dtype* is not a floating
        type, an interval is invalid, multiple intervals intersect a bin,
        or an expression is not element-wise.

    See Also
    --------
    gextract : Track expression values as a DataFrame.
    gextract_matrix : Values over equal-width intervals as an array.
    gtrack_writer : The other direction, arrays per chromosome to Dense tracks.

    Examples
    --------
    >>> import json, os, tempfile
    >>> import numpy as np
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> out = pm.gextract_to_npy(["dense_track", "sparse_track"], 100, os.path.join(tempfile.mkdtemp(), "arrays"))
    >>> with open(os.path.join(out, "metadata.json")) as f:
    ...     meta = json.load(f)
    >>> arrays = {c: np.load(os.path.join(out, c + ".npy"), mmap_mode="r") for c in meta["chromosomes"]}
    >>> arrays["chr1"].shape, arrays["chr1"].dtype
    ((5000, 2), dtype('float32'))
    >>> meta["track_names"], meta["bin_size"]
    (['dense_track', 'sparse_track'], 100)
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _checkroot()
    from . import __version__
    from .intervals import _normalize_chroms, _valid_coord, gintervals_all, gintervals_load

    caller_ns = _caller_namespace(depth=1)
    exprs = [expr] if isinstance(expr, str) else list(expr)
    names = exprs if colnames is None else [colnames] if isinstance(colnames, str) else list(colnames)
    if len(names) != len(exprs):
        raise ValueError("Number of column names must match the number of track expressions")
    if isinstance(binsize, (bool, _numpy.bool_)) or not isinstance(binsize, numbers.Integral) or binsize <= 0:
        raise ValueError("binsize must be a positive integer")
    binsize = int(binsize)
    dtype = _numpy.dtype(dtype)
    if dtype.kind != "f":
        raise ValueError(f"dtype must be a floating type (NaN marks missing values), not {dtype}")
    if not max_memory_gb > 0:
        raise ValueError("max_memory_gb must be positive")
    _check_npy_expressions(exprs, caller_ns)

    genome = gintervals_all()
    sizes = dict(zip(genome["chrom"].astype(str), genome["end"].astype(int), strict=True))
    scope = None
    if intervals is not None:
        if isinstance(intervals, str):
            intervals = gintervals_load(intervals)
        if not isinstance(intervals, pd.DataFrame) or list(intervals.columns[:3]) != ["chrom", "start", "end"]:
            raise ValueError("intervals must be 1D intervals")
        starts = pd.to_numeric(intervals["start"], errors="coerce").to_numpy(dtype=float, na_value=_numpy.nan)
        ends = pd.to_numeric(intervals["end"], errors="coerce").to_numpy(dtype=float, na_value=_numpy.nan)
        invalid = ~(_valid_coord(starts) & _valid_coord(ends))
        if invalid.any():
            raise _pymisha.error(f"Invalid format of interval at index {int(_numpy.argmax(invalid)) + 1}")
        scope = pd.DataFrame({
            "chrom": _normalize_chroms(intervals["chrom"].astype(str).tolist()),
            "start": starts.astype(_numpy.int64),
            "end": ends.astype(_numpy.int64),
        })
        _check_iterator_intervals(scope)
        in_scope = set(scope["chrom"])
        sizes = {c: n for c, n in sizes.items() if c in in_scope}
        for chrom, rows in scope.groupby("chrom", sort=False):
            first_bins = rows["start"].to_numpy() // binsize
            last_bins = (rows["end"].to_numpy() - 1) // binsize
            order = _numpy.argsort(first_bins)
            collisions = first_bins[order[1:]] <= _numpy.maximum.accumulate(last_bins[order[:-1]])
            if collisions.any():
                start = int(first_bins[order[1:][collisions][0]]) * binsize
                raise ValueError(f"Multiple intervals intersect the same bin on {chrom} at {start}. "
                                 "Use intervals that intersect distinct bins.")
    for chrom in sizes:
        if not chrom or chrom in (".", "..") or any(sep in chrom for sep in ("/", "\\", "\0")):
            raise ValueError(f"Chromosome name {chrom!r} cannot be used as an export filename")
    n_bins = {c: -(-n // binsize) for c, n in sizes.items()}
    meta = {
        "format": "npy-dir-v1",
        "track_names": names,
        "exprs": exprs,
        "bin_size": binsize,
        "chromosomes": list(sizes),
        "chrom_sizes": sizes,
        "n_bins": n_bins,
        "dtype": dtype.name,
        "pymisha_version": __version__,
        "groot": _shared._GROOT,
    }

    path = os.fspath(path)
    open_zarr_group = None
    if path.rstrip("/").endswith(".zarr"):
        import zarr

        if Path(path).is_symlink():
            raise ValueError("The Zarr export path must be a directory, not a symbolic link")
        open_zarr_group = zarr.open_group
    destination = Path(path).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    lock = destination / ".pymisha-export.lock"
    with _publication_locks([lock], remove_on_exit=True), contextlib.ExitStack() as stack:
        existing = [entry for entry in destination.iterdir() if entry != lock]
        if not overwrite and existing:
            raise FileExistsError(f"{path} already exists. Use overwrite=True to replace it.")
        root = None
        manifest = destination / "metadata.json"
        staging = None
        if open_zarr_group is not None:
            # Zarr's mode="w" removes the store directory, including its live lock.
            for entry in existing:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
            root = open_zarr_group(str(destination), mode="a")
        else:
            # open_memmap reopens its path, so give it a private directory on the same filesystem.
            staging = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=destination)))
            manifest.unlink(missing_ok=True)

        # a gextract call holds its values as float64 next to three coordinate columns
        # and intervalID, in a few copies while the DataFrame is built
        row_bytes = _EXTRACT_COPIES * 8 * (len(exprs) + 5)
        chunk_bins = int(max(1, min(max_memory_gb * 2**30 / row_bytes, _shared._config_limit("max_data_size"))))
        chunk_bins = _memory_rows(chunk_bins, row_bytes, 0.8)

        for chrom, size in sizes.items():
            shape = (n_bins[chrom], len(exprs))
            tmp = None

            if root is not None:
                arr = root.create_array(chrom, shape=shape, dtype=dtype)
            else:
                assert staging is not None
                tmp = staging / f"{chrom}.npy"
                arr = _numpy.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=shape)
            chrom_scope = None if scope is None else scope[scope["chrom"] == chrom]
            try:
                for first in range(0, shape[0], chunk_bins):
                    last = min(first + chunk_bins, shape[0])
                    start, end = first * binsize, min(last * binsize, size)
                    if chrom_scope is None:
                        part = pd.DataFrame({"chrom": [chrom], "start": [start], "end": [end]})
                    else:
                        part = chrom_scope[(chrom_scope["start"] < end) & (chrom_scope["end"] > start)]
                        part = part.assign(start=part["start"].clip(lower=start), end=part["end"].clip(upper=end))
                    block = _numpy.full((last - first, shape[1]), _numpy.nan, dtype=dtype)
                    vals = None
                    if len(part):
                        vals = gextract(exprs, part, iterator=binsize, vars=caller_ns, progress=False)
                    if vals is not None and len(vals):
                        # rows of vals map to bins by their start, not by their order
                        block[vals["start"].to_numpy() // binsize - first] = vals.iloc[:, 3 : 3 + shape[1]].to_numpy()
                    arr[first:last] = block
                    del vals, block
                if root is None:
                    arr.flush()
            finally:
                # over NFS a mapped file that is deleted stays as .nfs*, and its directory with it
                del arr
            if root is None:
                assert tmp is not None
                os.replace(tmp, destination / f"{chrom}.npy")

        if root is not None:
            root.attrs.update(meta)
        else:
            assert staging is not None
            with open(staging / manifest.name, "x") as f:
                json.dump(meta, f, indent=1)
            os.replace(staging / manifest.name, manifest)
    return path


def _parquet_kw(file: Any, intervals: Any, exprs: list[str], colnames: list[str] | None) -> dict[str, Any]:
    """The columns of gextract's Parquet output *file* over the scope *intervals* (see
    _write_extract_rows); {} when *file* is not a Parquet file."""
    if not _is_parquet_path(file):
        return {}
    if _is_2d_intervals(intervals):
        raise ValueError("Parquet output does not support 2D iterators")
    return {
        "value_names": list(colnames) if colnames is not None else exprs,
        "int64_coords": _parquet_int64_coords(intervals),
        "value_metadata": _parquet_value_metadata(exprs),
    }


def _by_row_edits(exprs: list[str]) -> bool:
    """Whether a virtual track of *exprs* has edits that address rows of the iterator."""
    from .expr import _find_vtracks_in_expr

    return any(_vt_edits.by_row(_shared._VTRACKS.get(vt) or {})
               for e in exprs for vt in _find_vtracks_in_expr(e))


def _gextract_pieces(exprs: list[str], intervals: Any, colnames: list[str] | None, caller_ns: dict[str, Any],
                     intervals_join: str, keep_order: bool, kwargs: dict[str, Any], pieces: list[pd.DataFrame],
                     iterator: Any) -> Any:
    """gextract over the scope in pieces (_model_vt.scope_pieces with rows): the rows of each piece
    are gextract's over the piece, with their intervalID mapped to the caller's scope
    (*intervals*), in R's order (_genome_order) or, with *keep_order*, by input interval, as
    gextract over the whole scope gives them.
    CONFIG['max_data_size'] limits the rows of all the pieces together. With file=, the rows are
    written as they come, a part of each piece at a time (_file_parts): the pieces follow R's
    order."""
    from .intervals import gintervals_all

    orig = gintervals_all() if intervals is None else _maybe_load_intervals_set(intervals)
    assert isinstance(orig, pd.DataFrame)   # scope_pieces made pieces of it
    file = kwargs.get("file")
    progress = kwargs.get("progress")
    desc = kwargs.get("progress_desc", "gextract")

    def frame(scope, id_map, it):
        df = gextract(exprs, scope, it, colnames, vars=caller_ns, progress=False)
        return _remap_interval_ids(df, id_map)

    if file is None:
        dfs: list[pd.DataFrame] = []
        n = 0
        with _model_vt.run_pieces(exprs, pieces, iterator, progress=progress, progress_desc=desc) as each:
            for piece, (scope, it) in zip(pieces, each, strict=True):
                df = frame(scope, piece["intervalID"].to_numpy(), it)
                if df is not None and len(df):
                    n += len(df)
                    _check_result_size(n, unit="rows")
                    dfs.append(df)
        if not dfs:
            return None
        _check_concat("gextract", dfs)
        return _apply_extract_output(pd.concat(dfs, ignore_index=True), None, intervals_join=intervals_join,
                                     input_intervals=orig, keep_order=keep_order)

    parquet_kw = _parquet_kw(file, orig, exprs, colnames)
    binsize = int(iterator) if iterator != -1 else None
    with _model_vt.run_pieces(exprs, pieces, iterator, progress=progress, progress_desc=desc) as each, \
            _no_max_data_size():
        def rows():
            for piece, (scope, it) in zip(pieces, each, strict=True):
                for part, id_map in _file_parts(scope, iterator, binsize, piece["intervalID"].to_numpy(), orig,
                                                _memory_rows(_FILE_PART_ROWS, _extract_row_bytes(len(exprs)), 0.5)):
                    df = frame(part, id_map, it)
                    if df is not None and len(df):
                        df = _genome_order(df, orig)
                        yield df
                    del df      # not held while the next part is made
                    _shared._release_freed_memory()

        with contextlib.closing(rows()) as dfs:
            _write_extract_rows(file, dfs, list(colnames) if colnames is not None else exprs, parquet_kw)
    return None


# Memory of one cell of a 2D extraction (gextract with a fixed-rectangle iterator): the cell
# and its values in the C++ scan, the arrays it returns and the DataFrame gextract builds.
# Measured as the peak resident memory of a block of a million cells: about 210 bytes for one
# virtual track and 310 for an expression of four (mm10 Hi-C, 2048 bp cells)
_BAND_CELL_BYTES = 400

# As the C++ 2D scan: a scope of at most this many cells is computed in one process
_BAND_MIN_CELLS_TO_FORK = 50000

# The files of a chromosome are read ahead when the export computes at least this share of its
# rows: the whole files read in large parallel reads (gtrack_prefetch) took a third of the time
# the blocks of a chromosome took to read their pages one at a time (mm10 Hi-C, 4 processes)
_BAND_READ_AHEAD_SHARE = 0.25

# Threads reading ahead, as gtrack_prefetch's default
_BAND_READ_AHEAD_THREADS = 32

# The most processes an export reads ahead with. Reading ahead reads whole files, about twice the
# bytes the blocks read, and many processes reading their own pages are as fast: cold chromosomes
# of mm10 Hi-C took 0.79 s/Mb with reading ahead and 3.12 without in 4 processes, 0.74 and 0.88 in
# 16, 0.66 and 0.54 in 32
_BAND_READ_AHEAD_MAX_PROCS = 16


def _band_rows(intervals: Any, sizes: dict[str, int], binsize: int) -> dict[str, Any]:
    """The rows of each chromosome an export of 2D bins computes: for each chromosome with an
    interval (in genome order), a mask of its bins that an interval meets."""
    from .intervals import _normalize_chroms, _valid_coord, gintervals_load

    if isinstance(intervals, str):
        intervals = gintervals_load(intervals)
    if not isinstance(intervals, pd.DataFrame) or list(intervals.columns[:3]) != ["chrom", "start", "end"]:
        raise ValueError("intervals must be 1D intervals")
    starts = pd.to_numeric(intervals["start"], errors="coerce").to_numpy(dtype=float, na_value=_numpy.nan)
    ends = pd.to_numeric(intervals["end"], errors="coerce").to_numpy(dtype=float, na_value=_numpy.nan)
    invalid = ~(_valid_coord(starts) & _valid_coord(ends))
    if invalid.any():
        raise _pymisha.error(f"Invalid format of interval at index {int(_numpy.argmax(invalid)) + 1}")
    scope = pd.DataFrame({
        "chrom": _normalize_chroms(intervals["chrom"].astype(str).tolist()),
        "start": starts.astype(_numpy.int64),
        "end": ends.astype(_numpy.int64),
    })
    _check_iterator_intervals(scope)
    rows = {}
    for chrom, part in scope.groupby("chrom", sort=False):
        n = -(-sizes[chrom] // binsize)
        delta = _numpy.zeros(n + 1, dtype=_numpy.int64)
        _numpy.add.at(delta, part["start"].to_numpy() // binsize, 1)
        _numpy.add.at(delta, (part["end"].to_numpy() - 1) // binsize + 1, -1)
        rows[chrom] = _numpy.cumsum(delta[:-1]) > 0
    return {c: rows[c] for c in sizes if c in rows}


def _band_read_ahead(expr: str, sizes: dict[str, int], rows: dict[str, Any]) -> dict[str, list[tuple[str, int, int]]]:
    """The reads (file, offset, length) that read ahead, for each chromosome of the export, the
    files the blocks of the chromosome read: of the tracks of *expr* and of the tracks that are
    sources of its virtual tracks, in the chromosome (with itself, for a 2D track). Empty with
    PYMISHA_DISABLE_READAHEAD=1, and for a chromosome of which the export computes less than
    _BAND_READ_AHEAD_SHARE of the rows."""
    from .intervals import gintervals_all
    from .tracks import _prefetch_ranges, _prefetch_scope, _prefetch_tasks

    if os.environ.get("PYMISHA_DISABLE_READAHEAD") == "1":
        return {}
    track_names = _track_names_set()
    _, tracks, vtracks, _ = _parse_expr_vars(expr, track_names, set(_shared._VTRACKS))
    names = set(tracks)
    for name in vtracks:
        src = _shared._VTRACKS[name].get("src")
        if isinstance(src, str) and src in track_names:
            names.add(src)
    if not names:
        return {}
    chrom_names = gintervals_all()["chrom"].astype(str).tolist()
    reads = {}
    for chrom, size in sizes.items():
        mask = rows[chrom]
        if mask is not None and mask.sum() < _BAND_READ_AHEAD_SHARE * len(mask):
            continue
        scope = _prefetch_scope(pd.DataFrame({"chrom": [chrom], "start": [0], "end": [size]}))
        tasks = _prefetch_tasks([r for t in sorted(names) for r in _prefetch_ranges(t, scope, chrom_names)])
        if tasks:
            reads[chrom] = tasks
    return reads


def _read_ahead(tasks: list[tuple[str, int, int]], stop: Any = None) -> None:
    """Reads *tasks* (_band_read_ahead) into the page cache; an error stops the reading, which
    changes nothing but the time."""
    from .tracks import _prefetch_read

    try:
        _prefetch_read(tasks, _BAND_READ_AHEAD_THREADS, stop=stop)
    except OSError:
        _logger.debug("reading ahead stopped", exc_info=True)


def _band_block(expr: str, chrom: str, size: int, rows: Any, first: int, last: int, binsize: int,
                band: int, dtype: Any, caller_ns: dict[str, Any]) -> Any:
    """Rows *first* to *last* of the banded array of a chromosome of *size* bp: the rows that
    *rows* (a mask of the chromosome's bins, or None for all) selects computed with gextract
    over the cells (i, i + d), 0 <= d < band, the others NaN."""
    block = _numpy.full((last - first, band), _numpy.nan, dtype=dtype)
    sel = _numpy.arange(first, last) if rows is None else first + _numpy.flatnonzero(rows[first:last])
    if not len(sel):
        return block
    # one scope rectangle per run of consecutive rows: the run's bins by the bins up to band - 1
    # after its last; rectangles of different runs do not overlap
    breaks = _numpy.flatnonzero(_numpy.diff(sel) > 1)
    run_first = sel[_numpy.r_[0, breaks + 1]]
    run_last = sel[_numpy.r_[breaks, len(sel) - 1]] + 1
    scope = pd.DataFrame({
        "chrom1": chrom,
        "start1": run_first * binsize,
        "end1": _numpy.minimum(run_last * binsize, size),
        "chrom2": chrom,
        "start2": run_first * binsize,
        "end2": _numpy.minimum((run_last + band - 1) * binsize, size),
    })
    vals = gextract(expr, scope, iterator=(binsize, binsize), band=(1 - band * binsize, binsize),
                    colnames=["value"], vars=caller_ns, progress=False)
    if vals is not None and len(vals):
        # the cells d = -1 and d = band meet the band in part and are left out
        i = vals["start1"].to_numpy() // binsize
        d = vals["start2"].to_numpy() // binsize - i
        keep = (d >= 0) & (d < band)
        block[i[keep] - first, d[keep]] = vals["value"].to_numpy()[keep]
    return block


def gextract_2d_to_npy(
    expr: str,
    binsize: int,
    band: int,
    path: str | os.PathLike[str],
    intervals: pd.DataFrame | str | None = None,
    dtype: Any = "float32",
    overwrite: bool = False,
    max_memory_gb: float = 2.0,
) -> str:
    """Write a 2D track expression in square bins near the diagonal to one ``.npy`` file per chromosome.

    Evaluates the expression over the cells of a square grid of *binsize*
    along the diagonal of each chromosome with itself (cis), like
    :func:`gextract` with ``iterator=(binsize, binsize)``, and writes for
    each chromosome the cells of the upper triangle within *band* bins of
    the diagonal, an array of shape ``(n_bins, band)``, to
    ``<path>/<chrom>.npy``, to be opened with
    ``numpy.load(file, mmap_mode="r")``. The chromosome is computed in
    blocks of rows along the diagonal, so memory use does not grow with its
    size, and with ``CONFIG['multitasking']`` on the blocks are shared out
    between up to ``CONFIG['max_processes']`` processes.

    Storage. Bin ``i`` of a chromosome is ``[i * binsize, (i + 1) * binsize)``;
    the last bin is the rest of the chromosome when *binsize* does not divide
    its length, so ``n_bins`` is the length divided by *binsize*, rounded up.
    Row ``i``, column ``d`` of the array holds the cell whose first
    coordinate (``start1``) is in bin ``i`` and whose second (``start2``) is
    in bin ``i + d``: column 0 is the diagonal, column ``d`` the cells ``d``
    bins above it (``start2 >= start1``, the upper triangle). Its value is
    the one ::

        gextract(expr, gintervals_2d(chrom, 0, size, chrom, 0, size),
                 iterator=(binsize, binsize), band=(1 - band * binsize, binsize))

    gives the cell, NaN included; the band of that call holds the cells of
    columns 0 to ``band - 1`` whole. For an expression of 2D
    tracks, or of 2D virtual tracks without shifts, another band that holds
    the cell, or no band, gives the same value. The cells past the end of
    the chromosome (``i + d >= n_bins``) hold NaN. The lower triangle is not
    written: for a symmetric track (such as the contacts
    :func:`gtrack_2d_import_contacts` writes) cell ``(i + d, i)`` has the
    value of ``(i, i + d)``.

    ``<path>/metadata.json`` describes the output::

        {"format": "npy-band-v1",
         "expr": "...",
         "bin_size": 2048,
         "band": 512,                # the columns of the arrays
         "chromosomes": [...],       # in genome order
         "chrom_sizes": {chrom: length},
         "n_bins": {chrom: rows},
         "dtype": "float32",
         "pymisha_version": "...",
         "groot": "..."}

    The chromosomes are written under temporary names and renamed when all
    are complete, and ``metadata.json`` is written last: a directory
    without ``metadata.json`` is the output of a run that did not finish.
    :class:`pymisha.ml.WindowDataset` reads the maps of its windows from
    such a directory (its *contacts* argument).

    With up to 16 processes, the track files of each chromosome are read
    ahead of its blocks, which is faster on a file server that has not
    served them lately; ``PYMISHA_DISABLE_READAHEAD=1`` turns this off.

    Parameters
    ----------
    expr : str
        One element-wise 2D track expression, as in :func:`gextract`
        (2D tracks, 2D virtual tracks such as ``func="area"`` or
        ``"weighted.sum"``, and the arithmetic of them). Expressions that
        depend on several cells, such as ``np.nanmean(track)``, and
        stochastic virtual tracks (``sample``) are not supported.
    binsize : int
        Width and height of a cell, in bp.
    band : int
        Number of diagonals written, the columns of each array: the cells
        ``(i, i + d)`` for ``0 <= d < band``.
    path : str or path-like
        Output directory, created if needed.
    intervals : DataFrame or str, optional
        1D intervals, or the name of a 1D intervals set. Only chromosomes
        with an interval are written, each whole, with the rows of the bins
        that no interval meets NaN. A row an interval meets is computed in
        full, all its *band* cells, whatever part of the bin the interval
        covers. Default: every chromosome.
    dtype : numpy floating dtype, default "float32"
        Type of the arrays.
    overwrite : bool, default False
        If False, a *path* that exists and is not an empty directory is an
        error. If True, ``metadata.json`` is removed first and the
        chromosome files are replaced when the new ones are complete; other
        files in the directory are left as they are.
    max_memory_gb : float, default 2.0
        Approximate limit on the memory the extraction uses, all its
        processes together, which sets the number of rows of a block.

    Returns
    -------
    str
        *path*.

    Raises
    ------
    FileExistsError
        If *path* exists, is not an empty directory, and *overwrite* is False.
    BlockingIOError
        If another export is writing to *path*.
    ValueError
        If *expr* is not one string, *binsize* or *band* is not a positive
        integer, *dtype* is not a floating type, *intervals* are not 1D
        intervals, or the expression is not element-wise.

    See Also
    --------
    gextract : 2D track expression values as a DataFrame.
    gextract_to_npy : 1D track expressions in bins, one ``.npy`` file per chromosome.
    gtrack_2d_import_contacts : Contacts (Hi-C, Micro-C) as a 2D track.
    gtrack_prefetch : Read track files into the page cache.

    Examples
    --------
    >>> import json, os, tempfile
    >>> import numpy as np
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> pm.gvtrack_create("rects_area", "rects_track", func="area")
    >>> out = pm.gextract_2d_to_npy("rects_area", 10000, 20, os.path.join(tempfile.mkdtemp(), "band"))
    >>> with open(os.path.join(out, "metadata.json")) as f:
    ...     meta = json.load(f)
    >>> a = np.load(os.path.join(out, "chr1.npy"), mmap_mode="r")
    >>> a.shape, meta["band"], meta["bin_size"]
    ((50, 20), 20, 10000)
    >>> pm.gvtrack_clear()
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _checkroot()
    from . import __version__
    from .intervals import gintervals_all

    caller_ns = _caller_namespace(depth=1)
    if not isinstance(expr, str):
        raise ValueError("expr must be one track expression (a string): the export holds one map per chromosome")
    for name, value in (("binsize", binsize), ("band", band)):
        if isinstance(value, (bool, _numpy.bool_)) or not isinstance(value, numbers.Integral) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    binsize, band = int(binsize), int(band)
    dtype = _numpy.dtype(dtype)
    if dtype.kind != "f":
        raise ValueError(f"dtype must be a floating type (NaN marks missing values), not {dtype}")
    if not max_memory_gb > 0:
        raise ValueError("max_memory_gb must be positive")
    _check_npy_expressions([expr], caller_ns, "gextract_2d_to_npy")

    genome = gintervals_all()
    sizes = dict(zip(genome["chrom"].astype(str), genome["end"].astype(int), strict=True))
    rows: dict[str, Any] = dict.fromkeys(sizes)     # None: every row of the chromosome
    if intervals is not None:
        rows = _band_rows(intervals, sizes, binsize)
        sizes = {c: n for c, n in sizes.items() if c in rows}
    for chrom in sizes:
        if not chrom or chrom in (".", "..") or any(sep in chrom for sep in ("/", "\\", "\0")):
            raise ValueError(f"Chromosome name {chrom!r} cannot be used as an export filename")
    n_bins = {c: -(-n // binsize) for c, n in sizes.items()}
    meta = {
        "format": "npy-band-v1",
        "expr": expr,
        "bin_size": binsize,
        "band": band,
        "chromosomes": list(sizes),
        "chrom_sizes": sizes,
        "n_bins": n_bins,
        "dtype": dtype.name,
        "pymisha_version": __version__,
        "groot": _shared._GROOT,
    }

    # the expression on one cell, before anything is written: an error of the expression is
    # raised here, not in the processes
    if sizes:
        chrom, size = next(iter(sizes.items()))
        _band_block(expr, chrom, size, None, 0, 1, binsize, 1, dtype, caller_ns)

    # the blocks of rows: the cells of a block (band + 2 per row: the cells d = -1 and d = band
    # meet the band too) take max_memory_gb, shared by the processes
    cells = sum((n if rows[c] is None else int(rows[c].sum())) * (band + 2) for c, n in n_bins.items())
    n_procs = _effective_max_procs(CONFIG) if _config_multitasking() else 1
    if CONFIG.get("min_scope4process") and cells <= _BAND_MIN_CELLS_TO_FORK:
        n_procs = 1
    block_cells = min(max_memory_gb * 2**30 / n_procs / _BAND_CELL_BYTES, _shared._config_limit("max_data_size"))
    block_cells = _memory_rows(block_cells, _BAND_CELL_BYTES, 0.8 / n_procs)
    block_rows = int(max(1, block_cells // (band + 2)))
    blocks = [(c, first, min(first + block_rows, n)) for c, n in n_bins.items() for first in range(0, n, block_rows)]
    n_procs = max(1, min(n_procs, len(blocks)))
    reads = _band_read_ahead(expr, sizes, rows) if n_procs <= _BAND_READ_AHEAD_MAX_PROCS else {}

    path = os.fspath(path)
    destination = Path(path).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    lock = destination / ".pymisha-export.lock"
    with _publication_locks([lock], remove_on_exit=True), contextlib.ExitStack() as stack:
        existing = [entry for entry in destination.iterdir() if entry != lock]
        if not overwrite and existing:
            raise FileExistsError(f"{path} already exists. Use overwrite=True to replace it.")
        manifest = destination / "metadata.json"
        staging = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=destination)))
        manifest.unlink(missing_ok=True)

        # each file is made whole first; the blocks are written into it at their offsets
        offsets = {}
        for chrom, n in n_bins.items():
            arr = _numpy.lib.format.open_memmap(staging / f"{chrom}.npy", mode="w+", dtype=dtype, shape=(n, band))
            offsets[chrom] = arr.offset
            del arr
        row_bytes = band * dtype.itemsize

        def write(block: tuple[str, int, int]) -> None:
            chrom, first, last = block
            values = _band_block(expr, chrom, sizes[chrom], rows[chrom], first, last, binsize, band, dtype,
                                 caller_ns)
            fd = os.open(staging / f"{chrom}.npy", os.O_WRONLY)
            try:
                data = memoryview(values).cast("B")
                done = 0
                while done < len(data):
                    done += os.pwrite(fd, data[done:], offsets[chrom] + first * row_bytes + done)
            finally:
                os.close(fd)

        if n_procs == 1:
            # the files of each chromosome are read ahead before its blocks
            for block in blocks:
                if block[1] == 0 and block[0] in reads:
                    _read_ahead(reads[block[0]])
                write(block)
        else:
            import multiprocessing
            import time

            # the processes take the blocks in order, the next free block each, until none is left
            # or one of them fails
            following = multiprocessing.get_context("fork").Value("q", 0)
            # another process reads the files of each chromosome ahead, once the blocks of the
            # chromosome before it have started: the first block of that chromosome
            started_after = {}
            before = -1
            for k, (chrom, first, _) in enumerate(blocks):
                if first == 0:
                    started_after[chrom] = before
                    before = k

            def finished() -> bool:
                return bool(following.value >= len(blocks))

            def read_ahead() -> None:
                for chrom in (c for c in n_bins if c in reads):
                    while following.value <= started_after[chrom] and not finished():
                        time.sleep(0.05)
                    if finished():
                        return
                    _read_ahead(reads[chrom], finished)

            def work(role: Any) -> str:
                if role == "read":
                    read_ahead()
                    return "read"
                while True:
                    with following.get_lock():
                        k = following.value
                        following.value = k + 1
                    if k >= len(blocks):
                        return "done"
                    try:
                        write(blocks[k])
                    except BaseException:
                        with following.get_lock():
                            following.value = len(blocks)
                        raise

            results, dead = _run_forked(work, [None] * n_procs + (["read"] if reads else []))
            # the reading process is not needed for the result
            if reads and results[-1] is None:
                dead = dead[:-1]
            for res in results[:n_procs]:
                if isinstance(res, BaseException):
                    raise res
            if dead:
                raise RuntimeError(_dead_worker_message(dead))

        for chrom in n_bins:
            os.replace(staging / f"{chrom}.npy", destination / f"{chrom}.npy")
        with open(staging / manifest.name, "x") as f:
            json.dump(meta, f, indent=1)
        os.replace(staging / manifest.name, manifest)
    return path


def _gscreen_pieces(expr: str, caller_ns: dict[str, Any], kwargs: dict[str, Any],
                    pieces: list[pd.DataFrame], iterator: Any) -> pd.DataFrame | None:
    """gscreen over the scope in pieces (see _model_vt.scope_pieces), as one gscreen: a run
    of True bins that goes on in the next piece is one interval."""
    parts = []
    inner = {k: v for k, v in kwargs.items() if k not in ("progress", "progress_desc")}
    with _model_vt.run_pieces([expr], pieces, iterator, canonic_scope=True, progress=kwargs.get("progress"),
                              progress_desc=kwargs.get("progress_desc", "gscreen")) as each:
        for piece, it in each:
            # the piece's own values: gscreen does not plan pieces again
            df = gscreen(expr, piece, vars=caller_ns, progress=False, **{**inner, "iterator": it})
            if df is not None and len(df):
                parts.append(df)
    if not parts:
        return None
    _check_concat("gscreen", parts)
    res = pd.concat(parts, ignore_index=True)
    c, s, e = res["chrom"].to_numpy(), res["start"].to_numpy(), res["end"].to_numpy()
    first = _numpy.r_[True, (c[1:] != c[:-1]) | (s[1:] != e[:-1])]
    last = _numpy.r_[first[1:], True]
    res = res.loc[first].reset_index(drop=True)
    res["end"] = e[last]
    _check_result_size(len(res))
    return res


def gscreen(
    expr: str, intervals: pd.DataFrame | str | None = None, vars: dict[str, Any] | None = None,
    device: Any = None, **kwargs: Any
) -> pd.DataFrame | None:
    """Find intervals where a logical track expression is True.

    Evaluates a logical track expression and returns all intervals where
    the expression value is True. Adjacent True intervals on the same
    chromosome are merged into a single interval. As in R misha, a comparison
    with NaN is missing, not False: ``"~(dense_track > 0.1)"`` does not select
    the intervals where the track is NaN either. An expression whose
    result is not logical (a number, such as ``"dense_track * 2"``) is an
    error, as in R misha.

    Parameters
    ----------
    expr : str
        Logical track expression.
    intervals : DataFrame or str, optional
        Genomic scope (chrom/start/end DataFrame or intervals set name).
        If None, uses ALLGENOME.
    vars : dict, optional
        Explicit variable bindings for the expression.
    device : str or torch.device, optional
        Evaluate the expression with torch on this device (``"cuda"``, ``"cpu"``), as
        ``gextract(..., device=)`` does, and return the same intervals. ``band`` raises
        ``ValueError``; ``vars`` may hold only numbers, and variables of the caller are
        not read. Default None: the CPU path.
    **kwargs
        Additional keyword arguments:

        - **iterator** (*int or str, optional*) -- Track expression iterator.
          If None, determined from expression.
        - **band** (*tuple of (int, int), optional*) -- Diagonal band
          ``(d1, d2)`` for a 2D scope, as in :func:`gextract`. With 1D
          intervals it raises ``ValueError``; R misha ignores it.
        - **progress** (*bool or str, optional*) -- Whether to show a
          progress bar.
        - **progress_desc** (*str, optional*) -- Description for the
          progress bar (default ``'gscreen'``).

    Returns
    -------
    DataFrame or None
        DataFrame with columns: chrom, start, end. Returns None if no
        intervals match the expression.

    See Also
    --------
    gextract : Extract track expression values for each interval.
    gsegment : Segment genome by track expression values.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> result = pm.gscreen("dense_track > 0.2", intervals=pm.gintervals("1", 0, 10000),
    ...                     progress=False)
    >>> "chrom" in result.columns
    True
    """
    expr = _r_expr.translate(expr)
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _check_kwargs("gscreen", kwargs, ("progress", "progress_desc", "band", "intervals_set_out", "iterator"))
    # R misha's gscreen(expr, intervals, iterator, band): an iterator passed 3rd lands on vars, a band
    # passed 4th on device
    r_order = ("R misha's gscreen(expr, intervals, iterator, band) takes iterator 3rd and band 4th; here pass "
               "them as iterator= and band=")
    if _shared._not_vars(vars):
        raise TypeError(f"gscreen(): vars must be a dict, not {type(vars).__name__}. {r_order}")
    if isinstance(device, (list, tuple, _numpy.ndarray, pd.Series)):
        raise TypeError(f"gscreen(): device must be a torch device or its name, not {type(device).__name__}. "
                        f"{r_order}")
    intervals = _check_scope_arg(intervals)
    _checkroot()

    # Capture caller namespace for user variable resolution; with device=, only vars
    if device is not None:
        caller_ns = dict(vars or {})
    else:
        caller_ns = dict(vars) if vars is not None else _caller_namespace(depth=1)

    if kwargs.get("intervals_set_out") is not None:
        # as R: the hits are saved, an empty set when there are none
        from .expr import _expr_is_2d

        set_out = kwargs.pop("intervals_set_out")
        with _no_max_data_size():   # limits each chromosome of the set (_save_intervals_set_out)
            df = gscreen(expr, intervals, vars=caller_ns, device=device, **kwargs)
        is_2d = _expr_is_2d(expr, kwargs.get("iterator")) or _is_2d_intervals(intervals)
        _save_intervals_set_out(df, set_out, ["chrom1", "start1", "end1", "chrom2", "start2", "end2"] if is_2d
                                else ["chrom", "start", "end"])
        return None

    if device is None and _model_vt.needs_prepare([expr]):
        parts = _model_vt.scope_pieces([expr], intervals, kwargs.get("iterator"), canonic_scope=True)
        if parts is not None:
            return _gscreen_pieces(expr, caller_ns, kwargs, *parts)
        with _model_vt.prepared([expr], intervals, kwargs.get("iterator"), canonic_scope=True) as it:
            return gscreen(expr, intervals, vars=caller_ns, **{**kwargs, "iterator": it})

    from .tracks import _check_computed_tracks

    _check_computed_tracks(expr)

    progress = kwargs.get("progress")
    progress_desc = kwargs.get("progress_desc", "gscreen")
    iterator = kwargs.get("iterator")
    band = kwargs.get("band")
    intervals = _check_empty_scope_iterator([expr], intervals, iterator, caller_ns)
    if isinstance(intervals, pd.DataFrame) and len(intervals) == 0:
        device = None   # nothing to compute: the CPU path's empty result

    if device is not None:
        if band is not None:
            raise ValueError("gscreen(device=...) does not support band")
        from . import _gpu_funcs

        return _gpu_funcs.screen(expr, intervals, iterator, device, _gpu_funcs.user_vars([expr], caller_ns))

    if intervals is None:
        from .expr import _expr_is_2d
        from .intervals import _whole_genome_2d, gintervals_all

        intervals = _whole_genome_2d() if _expr_is_2d(expr, iterator) else gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)

    intervals = _maybe_load_2d_intervals_set(intervals, [expr], iterator, band)
    if _is_2d_intervals(intervals):
        rows = _scan_2d_parts([expr], intervals, iterator, ["v"], band, logical=True)
        if rows is not None:
            # the rows that pass, a part of the scan at a time
            kept = _Kept2DRows(interval_id=False)
            for part in rows:
                mask = _numpy.asarray(part["v"])
                if mask.dtype != bool:
                    raise _pymisha.error(f'Expression "{expr}" does not produce a logical result')
                if mask.any():
                    kept.add(part, mask)
                    _check_result_size(kept.rows)   # as R
            return kept.frame([])
        extracted = gextract(
            expr,
            intervals=intervals,
            iterator=iterator,
            band=band,
            vars=caller_ns,
            progress=progress,
            progress_desc=progress_desc,
            _logical=True,
        )
        if extracted is None or len(extracted) == 0:
            return None
        data_cols = [
            c
            for c in extracted.columns
            if c not in {"chrom1", "start1", "end1", "chrom2", "start2", "end2", "intervalID"}
        ]
        if not data_cols:
            return None
        if extracted[data_cols[0]].dtype != bool:
            raise _pymisha.error(f'Expression "{expr}" does not produce a logical result')
        mask = extracted[data_cols[0]].to_numpy()
        if not mask.any():
            return None
        _check_result_size(int(mask.sum()))   # as R
        return extracted.loc[mask, ["chrom1", "start1", "end1", "chrom2", "start2", "end2"]].reset_index(drop=True)

    if band is not None:
        raise ValueError("band parameter is only supported with 2D intervals")

    # Handle DataFrame-as-iterator for 1D gscreen
    intervals, iterator, _scr_id_map = _preprocess_intervals_iterator(intervals, iterator, canonic_scope=True)

    track_names = _track_names_set()
    vtrack_names = set(_shared._VTRACKS.keys())
    expr_eval, expr_tracks, expr_vtracks, _ = _parse_expr_vars(expr, track_names, vtrack_names)

    # Resolve user variables from the caller's namespace
    user_vars = _resolve_user_vars(expr_eval, caller_ns)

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
        compile_safe_expression(expr_eval, allowed_names)
    except UnsafeExpressionError as exc:
        raise _shared._unsafe_expression_error(expr, exc) from exc

    if not expr_tracks:
        intervals, iterator = _default_vtrack_iterator(intervals, iterator, [expr], expr_vtracks, canonic_scope=True)
        if iterator is None:
            _check_df_vtrack_iterator([expr], expr_vtracks)
    elif iterator is None and expr_vtracks:
        _check_dense_bin_sizes([expr], expr_vtracks)

    # Check if vtracks can go through C++ path
    cpp_vtracks = expr_vtracks and _can_vtracks_use_cpp(expr_vtracks) and not user_vars

    if (not expr_vtracks and not user_vars) or cpp_vtracks:
        vtracks_dict = _build_vtracks_dict(expr_vtracks) if cpp_vtracks else None
        with _progress_context(progress, desc=progress_desc):
            result = _pymisha.pm_screen(
                expr,
                _df2pymisha(intervals),
                iterator,
                CONFIG,
                vtracks_dict,
            )
        return _pymisha2df(result)

    _log_one_process("gscreen", _python_path_reason(expr_vtracks, user_vars))
    if iterator != -1 and len(intervals) > 1:
        intervals = _canonic_scope(intervals)  # as the C++ scan merges the scope
    if not expr_tracks:
        intervals, iterator = _default_vtrack_iterator(intervals, iterator, [expr], expr_vtracks, canonic_scope=True)
        if iterator is None:
            raise ValueError(_shared._with_no_tracks_hint(
                f'Cannot implicitly determine iterator policy:\ntrack expression "{expr}" does not contain any tracks.',
                expr
            ))

    from .summary import _python_path_chunks

    # the True iterator intervals, a run of touching ones as one; the last run may go on in the
    # next chunk
    out_c: list[Any] = []
    out_s: list[Any] = []
    out_e: list[Any] = []
    n_out = 0
    run: tuple[Any, Any, Any] | None = None
    for chrom_vals, start_vals, end_vals, (chunk_mask,) in _python_path_chunks(
            [expr], intervals, iterator, user_vars, progress, progress_desc, logical=True):
        chunk_mask = _numpy.asarray(chunk_mask)
        # numbers are R misha's error, not read as true where nonzero
        if chunk_mask.dtype != bool:
            raise _pymisha.error(f'Expression "{expr}" does not produce a logical result')
        k = _numpy.flatnonzero(chunk_mask)
        if len(k) == 0:
            continue
        kc, ks, ke = chrom_vals[k], start_vals[k], end_vals[k]
        first = _numpy.flatnonzero(_numpy.r_[True, (kc[1:] != kc[:-1]) | (ks[1:] != ke[:-1])])
        last = _numpy.r_[first[1:] - 1, len(k) - 1]
        rc, rs, re_ = kc[first], ks[first], ke[last]
        if run is not None and run[0] == rc[0] and run[2] == rs[0]:
            rs[0] = run[1]      # the run of the previous chunk goes on
        elif run is not None:
            out_c.append([run[0]])
            out_s.append([run[1]])
            out_e.append([run[2]])
            n_out += 1
        out_c.append(rc[:-1])
        out_s.append(rs[:-1])
        out_e.append(re_[:-1])
        n_out += len(rc) - 1
        run = (rc[-1], rs[-1], re_[-1])
        _check_result_size(n_out + 1)
        # measured: 130 to 153 bytes at 5M to 17M intervals, of which these lists hold about 75
        _check_memory("gscreen", n_out + 1, 64, "intervals")
    if run is None:
        return None
    out_c.append([run[0]])
    out_s.append([run[1]])
    out_e.append([run[2]])
    return _pandas.DataFrame({"chrom": _numpy.concatenate(out_c), "start": _numpy.concatenate(out_s).astype(int),
                              "end": _numpy.concatenate(out_e).astype(int)})
