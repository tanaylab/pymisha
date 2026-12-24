"""gsegment, gwilcox, gcis_decay, and gcompute_strands_autocorr implementations."""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as _numpy
import pandas as pd

from . import _shared, _vt_edits
from ._shared import (
    CONFIG,
    _check_breaks,
    _check_flag,
    _check_intervals_strand,
    _checkroot,
    _chrom_names,
    _df2pymisha,
    _pymisha,
    _pymisha2df,
    _track_names_set,
)
from .extract import _maybe_load_intervals_set


def _pval_to_zscore(pval: float) -> float:
    """R's ``qnorm(pval)``: the standard normal quantile of ``pval``."""
    if pval <= 0:
        return float('-inf')
    if pval >= 1:
        return float('inf')
    return NormalDist().inv_cdf(pval)


def gsegment(
    expr: str,
    minsegment: int,
    maxpval: float = 0.05,
    onetailed: bool = True,
    intervals: pd.DataFrame | str | None = None,
    iterator: int | None = None,
    intervals_set_out: str | None = None,
) -> pd.DataFrame | None:
    """
    Divide track expression into segments using Wilcoxon test.

    Divides the values of a track expression into segments, where each
    segment size is at least ``minsegment`` and the P-value of comparing
    the segment with the first ``minsegment`` values from the next segment
    is at most ``maxpval``. Comparison is done using the Wilcoxon
    (Mann-Whitney) test.

    Parameters
    ----------
    expr : str
        Track expression.
    minsegment : int
        Minimal segment size in base pairs.
    maxpval : float, optional
        Maximal P-value that separates two adjacent segments. Default 0.05.
    onetailed : bool, optional
        If True, Wilcoxon test is one-tailed. If False, it is two-tailed:
        the one-tailed P-value must be at most ``maxpval / 2``. Default True.
    intervals : DataFrame, optional
        Genomic scope. Defaults to all genome intervals.
    iterator : int, optional
        Fixed bin iterator size. If None, determined from track expression.
    intervals_set_out : str, optional
        If provided, save result as an intervals set and return None.

    Returns
    -------
    DataFrame or None
        Intervals where each row represents a segment (chrom, start, end).
        Returns None if intervals_set_out is provided, or if input is empty.

    Notes
    -----
    The P-value is that of the normal approximation of the rank sum, without
    a correction for ties or for continuity, as in R misha and
    :func:`gwilcox`: with many tied values it is too large.

    See Also
    --------
    gwilcox : Sliding-window Wilcoxon test.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> result = pm.gsegment("dense_track", 5000, maxpval=0.0001)
    >>> result.columns.tolist()
    ['chrom', 'start', 'end']
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _checkroot()
    _check_flag(onetailed, "onetailed")
    _shared._check_bin_size(iterator)

    if intervals is None:
        from .intervals import gintervals_all
        intervals = gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)

    if intervals is None or (hasattr(intervals, '__len__') and len(intervals) == 0):
        return None

    maxz = _pval_to_zscore(maxpval if onetailed else maxpval / 2.0)

    result = _pymisha.pm_segment(
        str(expr),
        _df2pymisha(intervals),
        float(minsegment),
        float(maxz),
        int(bool(onetailed)),
        iterator,
        CONFIG,
    )

    df = _pymisha2df(result)

    if intervals_set_out is not None:
        if df is not None and len(df) > 0:
            from .intervals import gintervals_save
            gintervals_save(df, intervals_set_out)
        return None

    return df


def gwilcox(expr: str, winsize1: int, winsize2: int, maxpval: float = 0.05, onetailed: bool = True,
            what2find: int = 1, intervals: pd.DataFrame | str | None = None, iterator: int | None = None,
            intervals_set_out: str | None = None) -> pd.DataFrame | None:
    """
    Sliding-window Wilcoxon test over track expression values.

    Runs a Wilcoxon test (Mann-Whitney) over the values of a track expression
    in two sliding windows with an identical center. Returns intervals where
    the smaller window tested against the larger window gives a P-value below
    ``maxpval``.

    Parameters
    ----------
    expr : str
        Track expression.
    winsize1 : int
        Size of the first sliding window in base pairs.
    winsize2 : int
        Size of the second sliding window in base pairs.
    maxpval : float, optional
        Maximal P-value threshold. Default 0.05.
    onetailed : bool, optional
        If True, Wilcoxon test is one-tailed. Default True.
    what2find : int, optional
        -1 for lows, 1 for peaks, 0 for both. Default 1.
    intervals : DataFrame, optional
        Genomic scope. Defaults to all genome intervals.
    iterator : int, optional
        Fixed bin iterator size. If None, determined from track expression.
    intervals_set_out : str, optional
        If provided, save result as an intervals set and return None.

    Returns
    -------
    DataFrame or None
        Intervals with ``pval`` column where P-value is below ``maxpval``.
        The coordinates are those of the chromosome wherever the scope
        starts, and an interval does not extend beyond the scope. (R misha
        up to 5.24 counts them from the start of the scope interval.)
        Returns None if no significant regions found, input is empty, or
        intervals_set_out is provided.

    Notes
    -----
    The P-value is that of the normal approximation of the rank sum, without
    a correction for ties or for continuity, as in R misha. With many tied
    values (such as the zeros of a sparse signal) the variance is
    overestimated and the P-value is too large, and with few bins in the
    small window the approximation is rough: check a borderline interval with
    an exact test.

    See Also
    --------
    gsegment : Divide track expression into segments using Wilcoxon test.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> result = pm.gwilcox("dense_track", 100000, 1000, maxpval=0.01, what2find=1)
    >>> result is None or "chrom" in result.columns
    True
    """
    _vt_edits.refuse_rows(expr)    # a row table is applied by gextract only

    _checkroot()
    _check_flag(onetailed, "onetailed")
    _shared._check_bin_size(iterator)

    if intervals is None:
        from .intervals import gintervals_all
        intervals = gintervals_all()

    intervals = _maybe_load_intervals_set(intervals)

    if intervals is None or (hasattr(intervals, '__len__') and len(intervals) == 0):
        return None

    effective_pval = maxpval
    if not onetailed:
        effective_pval = maxpval / 2.0

    maxz = _pval_to_zscore(effective_pval)

    result = _pymisha.pm_wilcox(
        str(expr),
        _df2pymisha(intervals),
        float(winsize1),
        float(winsize2),
        float(maxz),
        int(bool(onetailed)),
        int(what2find),
        iterator,
        CONFIG,
    )

    df = _pymisha2df(result)

    if intervals_set_out is not None:
        if df is not None and len(df) > 0:
            from .intervals import gintervals_save
            gintervals_save(df, intervals_set_out)
        return None

    return df


# ---------------------------------------------------------------------------
# gcis_decay helpers
# ---------------------------------------------------------------------------


def _unify_overlaps_per_chrom(df: pd.DataFrame | None) -> dict[str, list[tuple[int, int]]]:
    """Sort intervals, merge overlapping ones, return dict[chrom -> sorted list of (start, end)].

    The input DataFrame must have columns ``chrom``, ``start``, ``end``.
    """
    result: dict[str, list[tuple[int, int]]] = {}
    if df is None or len(df) == 0:
        return result
    for chrom, group in df.groupby("chrom"):
        starts = group["start"].values
        ends = group["end"].values
        # sort by start
        order = starts.argsort()
        starts = starts[order]
        ends = ends[order]
        merged = []
        cs, ce = int(starts[0]), int(ends[0])
        for i in range(1, len(starts)):
            s, e = int(starts[i]), int(ends[i])
            if s <= ce:
                ce = max(ce, e)
            else:
                merged.append((cs, ce))
                cs, ce = s, e
        merged.append((cs, ce))
        result[str(chrom)] = merged
    return result


def _intervals_per_chrom(df: pd.DataFrame | None) -> dict[str, list[tuple[int, int]]]:
    """Group the domain intervals by chrom -> sorted list of (start, end). Overlapping ones are
    an error, as in R: a contact in both would belong to one of them only."""
    result: dict[str, list[tuple[int, int]]] = {}
    if df is None or len(df) == 0:
        return result
    for chrom, group in df.groupby("chrom"):
        starts = group["start"].values
        ends = group["end"].values
        order = starts.argsort()
        intervals = [(int(starts[i]), int(ends[i])) for i in order]
        for a, b in zip(intervals, intervals[1:], strict=False):
            if a[1] > b[0]:
                raise ValueError(f"Domain intervals: Intervals ({chrom}, {a[0]}, {a[1]}) and "
                                 f"({chrom}, {b[0]}, {b[1]}) overlap")
        result[str(chrom)] = intervals
    return result


def _containing_interval(intervals_sorted: list[tuple[int, int]], start: int, end: int) -> int:
    """Return the index of the interval that fully contains [start, end), or -1.

    *intervals_sorted* is a sorted list of ``(istart, iend)`` tuples.
    Uses binary search for efficiency.
    """
    if not intervals_sorted:
        return -1
    # Binary search: find the last interval whose start <= start
    lo, hi = 0, len(intervals_sorted)
    while lo < hi:
        mid = (lo + hi) // 2
        if intervals_sorted[mid][0] <= start:
            lo = mid + 1
        else:
            hi = mid
    idx = lo - 1
    if idx < 0:
        return -1
    istart, iend = intervals_sorted[idx]
    if istart <= start and end <= iend:
        return idx
    return -1


# ---------------------------------------------------------------------------
# Vectorized helpers for gcis_decay
# ---------------------------------------------------------------------------


def _containing_interval_vec(
    iv_starts: _numpy.ndarray,
    iv_ends: _numpy.ndarray,
    starts: _numpy.ndarray,
    ends: _numpy.ndarray,
) -> _numpy.ndarray:
    """Vectorized containment check: for each (start, end) pair, find the
    index of the interval that fully contains it, or -1.

    Parameters
    ----------
    iv_starts : ndarray of int64
        Sorted start positions of non-overlapping intervals.
    iv_ends : ndarray of int64
        Corresponding end positions.
    starts : ndarray of int64
        Query start positions.
    ends : ndarray of int64
        Query end positions.

    Returns
    -------
    ndarray of int64
        Index into iv_starts/iv_ends for each query, or -1 if not contained.
    """
    if len(iv_starts) == 0:
        return _numpy.full(len(starts), -1, dtype=_numpy.int64)

    # For each query start, find the last interval whose start <= query start
    # searchsorted('right') gives insertion point; subtract 1 for last <= value
    idx = _numpy.searchsorted(iv_starts, starts, side="right").astype(_numpy.int64) - 1

    # Clamp to valid range for safe indexing
    idx_safe = _numpy.clip(idx, 0, len(iv_starts) - 1)

    # Check containment: iv_starts[idx] <= start AND end <= iv_ends[idx]
    contained = (
        (idx >= 0)
        & (iv_starts[idx_safe] <= starts)
        & (ends <= iv_ends[idx_safe])
    )

    return _numpy.where(contained, idx_safe, -1)


def _val2bin_vec(values: _numpy.ndarray, breaks_arr: _numpy.ndarray, include_lowest: bool) -> _numpy.ndarray:
    """Vectorized binning: map values to bin indices.

    Bins are half-open ``(breaks[i], breaks[i+1]]``.
    With *include_lowest*, the first bin becomes ``[breaks[0], breaks[1]]``.

    Returns ndarray of int64 bin indices, -1 for values outside all bins.
    """
    from .summary import _bin_values

    return _bin_values(values, breaks_arr, include_lowest).astype(_numpy.int64)


def _resolve_cis_decay_track(expr: str) -> str:
    """Resolve the 2D track used for coordinate iteration in `gcis_decay`.

    Accepts a plain 2D track name or any expression that references
    exactly one existing 2D track. The expression's *value* is not used by
    the cis-decay algorithm; only the iteration coordinates matter, so
    routing to the referenced track's native contact objects is
    sufficient for the common compound cases (e.g., ``"track + 0"``,
    ``"track * scaling"``).
    """
    from .expr import _parse_expr_vars
    from .tracks import _track_core_info

    expr_str = str(expr).strip()
    if not expr_str:
        raise ValueError("expr must be a non-empty 2D track expression")

    # Fast path: bare track name.
    track_names = _track_names_set()
    if expr_str in track_names:
        info = _track_core_info(expr_str, brief=True)
        if info.get("dimensions") != 2:
            raise ValueError(f"Track '{expr_str}' is not a 2D track")
        return expr_str

    # Compound expression: extract referenced track names and require
    # exactly one 2D track. The expression is validated as the functions that
    # evaluate it validate it, with the variables of the caller it uses.
    from ._safe_eval import UnsafeExpressionError
    from .expr import _caller_namespace, _resolve_user_vars
    from .summary import _validate_expr_security

    vtrack_names = set(_shared._VTRACKS.keys())
    new_expr, used_tracks, used_vtracks, _ = _parse_expr_vars(
        expr_str, track_names, vtrack_names
    )
    try:
        _validate_expr_security(expr_str, track_names, vtrack_names,
                                _resolve_user_vars(new_expr, _caller_namespace()))
    except UnsafeExpressionError as exc:
        raise _shared._unsafe_expression_error(expr, exc) from exc
    if used_vtracks:
        raise NotImplementedError(
            "gcis_decay does not yet support vtrack-referencing expressions "
            "(tracked under Group K of the 2026-05-15 parity roadmap)."
        )

    two_d_tracks = [
        t for t in used_tracks if _track_core_info(t, brief=True).get("dimensions") == 2
    ]
    if len(two_d_tracks) == 1:
        return two_d_tracks[0]
    if len(two_d_tracks) == 0:
        raise ValueError(_shared._with_unlisted_hint(
            f"gcis_decay: expression '{expr_str}' references no 2D track", _shared._expr_identifiers(expr_str)
        ))
    raise NotImplementedError(
        "gcis_decay with compound 2D expressions referencing more than one "
        f"2D track ({sorted(two_d_tracks)}) is not yet implemented. The R "
        "version uses the C++ scanner for this; the PyMisha equivalent is "
        "tracked under Group K of the 2026-05-15 parity roadmap."
    )


def gcis_decay(
    expr: str,
    breaks: list[float],
    src: pd.DataFrame,
    domain: pd.DataFrame,
    intervals: pd.DataFrame | str | None = None,
    include_lowest: bool = False,
    iterator: str | None = None,
    band: tuple[int, int] | None = None,
) -> _numpy.ndarray:
    """
    Calculate distribution of cis contact distances.

    For contacts where ``chrom1`` equals ``chrom2`` and the first interval
    (I1) is fully within ``src`` intervals, this function bins the distance
    between I1 and I2 separately for intra-domain and inter-domain contacts.

    A contact is *intra-domain* when both I1 and I2 are fully contained
    within the **same** domain interval. Otherwise it is *inter-domain*.

    The distance is ``abs((start1 + end1 - start2 - end2) / 2)`` (integer
    division), i.e. the absolute difference of the interval midpoints.

    Parameters
    ----------
    expr : str
        A 2D track expression. Plain track names are fastest; compound
        expressions that reference exactly one 2D track (e.g.,
        ``"track + 0"``) are also accepted - their value is ignored and
        the referenced track's contact coordinates are used. A compound
        expression is validated as :func:`gextract` validates it.
    breaks : array_like
        Strictly increasing break points defining distance bins.
        Example: ``breaks=[x1, x2, x3]`` creates bins ``(x1, x2]`` and
        ``(x2, x3]``.
    src : DataFrame
        Source intervals (chrom, start, end). Only contacts whose I1 is
        fully within the unified source intervals are counted.
        Overlapping source intervals are allowed and will be merged.
    domain : DataFrame
        Domain intervals (chrom, start, end). Overlapping ones are an error.
        Used to classify contacts as intra- or inter-domain.
    intervals : DataFrame, optional
        Genomic scope: 2D intervals, as in R, whose intra-chromosomal ones
        are used, each contact cut by the scope intervals it meets; or 1D
        intervals, which select the whole contacts of their chromosomes.
        Defaults to the whole 2D genome, as R's ``.misha$ALLGENOME``.
    include_lowest : bool, default False
        If True, the lowest break value is included in the first bin:
        ``[x1, x2]`` instead of ``(x1, x2]``.
    iterator : str, optional
        2D iterator over a 2D scope, as in :func:`gextract`; by default the
        objects of the track. Not used with a 1D scope.
    band : tuple of (int, int), optional
        Diagonal band filter ``(d1, d2)``. Only contacts where the
        diagonal offset falls within the band are considered.

    Returns
    -------
    numpy.ndarray
        2D array of shape ``(n_bins, 2)`` where column 0 is *intra*-domain
        counts and column 1 is *inter*-domain counts. Row and column labels
        are stored as a ``breaks`` attribute on the array.

    See Also
    --------
    gdist : General distribution of track expressions.
    gextract : Extract track values over intervals.

    Examples
    --------
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()
    >>> import pandas as pd
    >>> src = pd.DataFrame({"chrom": ["1", "1"], "start": [0, 200000], "end": [100000, 400000]})
    >>> domain = pd.DataFrame({"chrom": ["1"], "start": [0], "end": [500000]})
    >>> breaks = [0, 100000, 200000, 300000, 400000, 500000]
    >>> result = pm.gcis_decay("rects_track", breaks, src, domain)
    >>> result.shape[1]
    2
    """
    _checkroot()
    _check_flag(include_lowest, "include_lowest")

    if expr is None or breaks is None or src is None or domain is None:
        raise ValueError(
            "Usage: gcis_decay(expr, breaks, src, domain, "
            "intervals=None, include_lowest=False, iterator=None, band=None)"
        )

    from ._quadtree import (
        _read_file_header,
        query_2d_track_opened_arrays,
    )
    from .extract import _find_2d_track_file, _validate_band
    from .intervals import _normalize_chroms

    breaks_arr = _numpy.asarray(breaks, dtype=_numpy.float64)
    _check_breaks(breaks_arr)
    _check_intervals_strand(src, "Source intervals: ")
    _check_intervals_strand(domain, "Domain intervals: ")
    breaks = breaks_arr.tolist()
    n_bins = len(breaks) - 1
    intra_dist = _numpy.zeros(n_bins, dtype=_numpy.float64)
    inter_dist = _numpy.zeros(n_bins, dtype=_numpy.float64)

    # Normalize chromosome names in src and domain
    src = src.copy()
    if "chrom" in src.columns:
        src["chrom"] = _normalize_chroms(_chrom_names(src["chrom"]).tolist())
    domain = domain.copy()
    if "chrom" in domain.columns:
        domain["chrom"] = _normalize_chroms(_chrom_names(domain["chrom"]).tolist())

    # Build per-chrom lookup structures
    src_per_chrom = _unify_overlaps_per_chrom(src)
    domain_per_chrom = _intervals_per_chrom(domain)

    # Validate band
    band = _validate_band(band)

    # Resolve the 2D track to iterate over. R accepts arbitrary 2D
    # expressions (e.g., "trackA - trackB"); PyMisha currently supports
    # any expression that references exactly one 2D track (the value of
    # the expression is unused - only the contact coordinates matter).
    track_for_iter = _resolve_cis_decay_track(expr)
    track_path = _pymisha.pm_track_path(track_for_iter)

    # The scope. As in R the default is the 2D genome (.misha$ALLGENOME), and a 2D
    # scope is walked by R's 2D iterator: each contact cut by the scope intervals
    # (and shrunk to the band) it meets, its coordinates those of the cut. A 1D
    # scope (a pymisha extension) reads the whole contacts of each of its
    # chromosomes, up to the end of its last interval there.
    if intervals is None:
        from .intervals import _whole_genome_2d

        # only its intra-chromosomal pairs are used
        intervals = _whole_genome_2d(cis=True)

    intervals = _maybe_load_intervals_set(intervals)

    def _cis_contacts() -> Any:
        """(chrom, start1, end1, start2, end2) of the cis contacts, per chromosome."""
        from .extract import _is_2d_intervals, _scan_2d_parts, gextract
        from .intervals import _chrom_id_map

        if isinstance(intervals, pd.DataFrame) and _is_2d_intervals(intervals):
            scope = intervals.copy()
            scope["chrom1"] = _normalize_chroms(_chrom_names(scope["chrom1"], "chrom1").tolist())
            scope["chrom2"] = _normalize_chroms(_chrom_names(scope["chrom2"], "chrom2").tolist())
            scope = scope[scope["chrom1"] == scope["chrom2"]]
            if len(scope) == 0:
                return
            rows = _scan_2d_parts([track_for_iter], scope, iterator, band=band, values=False)
            if rows is not None:
                chroms = _numpy.array(list(_chrom_id_map()), dtype=object)
                for part in rows:
                    ids = part["_chrom1"]
                    ends = _numpy.r_[_numpy.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
                    first = 0
                    for end in ends:
                        yield (str(chroms[ids[first]]), *(part[c][first:end]
                                                          for c in ("_start1", "_end1", "_start2", "_end2")))
                        first = end
                return
            res = gextract(track_for_iter, scope, iterator=iterator, band=band, colnames=["_v"])
            if res is None:
                return
            for chrom, g in res.groupby("chrom1", sort=False):
                yield (str(chrom), g["start1"].to_numpy(dtype=_numpy.int64), g["end1"].to_numpy(dtype=_numpy.int64),
                       g["start2"].to_numpy(dtype=_numpy.int64), g["end2"].to_numpy(dtype=_numpy.int64))
            return

        if not isinstance(intervals, pd.DataFrame):
            raise ValueError(f"Invalid intervals: {intervals!r}")
        intervals_df = intervals.copy()
        intervals_df["chrom"] = _normalize_chroms(_chrom_names(intervals_df["chrom"]).tolist())
        # chrom -> max end of the intervals
        chrom_sizes: dict[str, int] = {}
        if len(intervals_df) > 0:
            chrom_sizes = intervals_df.groupby("chrom")["end"].max().to_dict()

        for chrom, csize in chrom_sizes.items():
            filepath = _find_2d_track_file(track_path, chrom, chrom)
            if filepath is None:
                continue

            # Open file once, query all objects as numpy arrays
            file_is_points, num_objs, data = _read_file_header(filepath)
            try:
                if num_objs == 0:
                    continue
                import struct as _struct

                from ._quadtree import _payload_offset

                payload_offset = _payload_offset(data)
                root_chunk_fpos = _struct.unpack_from("<q", data, payload_offset + 8)[0]
                arrays = query_2d_track_opened_arrays(
                    data, file_is_points, num_objs, root_chunk_fpos,
                    0, 0, csize, csize, band=band,
                )
            finally:
                data.close()
            # I1 = (x1, x2), I2 = (y1, y2) - contact coordinates
            yield str(chrom), arrays["x1"], arrays["x2"], arrays["y1"], arrays["y2"]

    for chrom, s1, e1, s2, e2 in _cis_contacts():
        src_intervals = src_per_chrom.get(str(chrom), [])
        if not src_intervals:
            continue

        domain_intervals = domain_per_chrom.get(str(chrom), [])

        n_objs = len(s1)
        if n_objs == 0:
            continue

        # --- Vectorized src containment check ---
        src_starts = _numpy.array([iv[0] for iv in src_intervals], dtype=_numpy.int64)
        src_ends = _numpy.array([iv[1] for iv in src_intervals], dtype=_numpy.int64)
        src_idx = _containing_interval_vec(src_starts, src_ends, s1, e1)
        in_src = src_idx >= 0

        if not in_src.any():
            continue

        # --- Vectorized distance computation (integer division as in C++) ---
        # R computes llabs((s1 + e1 - s2 - e2) / 2). C++ integer division
        # truncates toward zero; abs(D) // 2 reproduces llabs(D / 2) exactly
        # (Python's D // 2 floors toward -inf and would differ by 1 for
        # negative odd D).
        distances = (_numpy.abs(s1 + e1 - s2 - e2) // 2).astype(_numpy.float64)

        # --- Vectorized binning ---
        bin_idx = _val2bin_vec(distances, breaks_arr, include_lowest)
        in_bin = bin_idx >= 0

        # Combine masks: must be in src AND in a valid bin
        valid = in_src & in_bin

        if not valid.any():
            continue

        # --- Vectorized domain lookup ---
        if domain_intervals:
            dom_starts = _numpy.array(
                [iv[0] for iv in domain_intervals], dtype=_numpy.int64
            )
            dom_ends = _numpy.array(
                [iv[1] for iv in domain_intervals], dtype=_numpy.int64
            )
            d1_idx = _containing_interval_vec(dom_starts, dom_ends, s1, e1)
            d2_idx = _containing_interval_vec(dom_starts, dom_ends, s2, e2)
            is_intra = (d1_idx >= 0) & (d1_idx == d2_idx) & valid
        else:
            is_intra = _numpy.zeros(n_objs, dtype=bool)

        is_inter = valid & ~is_intra

        # --- Accumulate into bins using bincount ---
        intra_bins = bin_idx[is_intra]
        if len(intra_bins) > 0:
            intra_dist += _numpy.bincount(
                intra_bins, minlength=n_bins
            ).astype(_numpy.float64)[:n_bins]

        inter_bins = bin_idx[is_inter]
        if len(inter_bins) > 0:
            inter_dist += _numpy.bincount(
                inter_bins, minlength=n_bins
            ).astype(_numpy.float64)[:n_bins]

    # Build result: 2D array (n_bins x 2), column-major like R
    result = _numpy.column_stack([intra_dist, inter_dist])

    # Build bin labels matching R's BinsManager format: "(x1,x2]"
    bin_labels = []
    for i in range(n_bins):
        left = "[" if (include_lowest and i == 0) else "("
        bin_labels.append(f"{left}{breaks[i]:g},{breaks[i+1]:g}]")

    # Return as a structured result with attributes accessible via .breaks
    class CisDecayResult(_numpy.ndarray):
        """ndarray subclass with breaks and label metadata."""

        def __new__(
            cls,
            data: Any,
            breaks_attr: Any,
            bin_labels_attr: Any,
        ) -> CisDecayResult:
            obj = _numpy.asarray(data).view(cls)
            obj.breaks = breaks_attr
            obj.bin_labels = bin_labels_attr
            obj.col_labels = ["intra", "inter"]
            return obj

        def __array_finalize__(self, obj: Any) -> None:
            if obj is None:
                return
            self.breaks = getattr(obj, "breaks", None)
            self.bin_labels = getattr(obj, "bin_labels", None)
            self.col_labels = getattr(obj, "col_labels", None)

        def __repr__(self) -> str:
            # Produce a readable table similar to R's print
            lines = []
            col_labels: list[Any] = self.col_labels or []
            bin_labels: list[Any] = self.bin_labels or []
            header = "         " + "  ".join(f"{c:>8s}" for c in col_labels)
            lines.append(header)
            for i, label in enumerate(bin_labels):
                row = f"{label:>9s}" + "  ".join(
                    f"{self[i, j]:>8.0f}" for j in range(self.shape[1])
                )
                lines.append(row)
            return "\n".join(lines)

    return CisDecayResult(result, breaks, bin_labels)


# ---------------------------------------------------------------------------
# gcompute_strands_autocorr
# ---------------------------------------------------------------------------


def gcompute_strands_autocorr(
    file: str,
    chrom: str,
    binsize: int,
    maxread: int = 400,
    cols_order: tuple[int, int, int, int] = (9, 11, 13, 14),
    min_coord: int = 0,
    max_coord: int = 300_000_000,
) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Compute auto-correlation between forward and reverse strands from a
    mapped-reads file.

    Reads a tab-delimited file of mapped sequences and computes the
    cross-correlation between binned forward and reverse strand coverage
    for a specified chromosome. This is useful for quality control of
    ChIP-seq and related assays (strand shift analysis).

    Each line in the file describes one read.  The file must contain
    columns for sequence, chromosome, coordinate, and strand. Their
    positions are specified by ``cols_order``. Lines whose chromosome
    column is not the database's name of *chrom* (the name
    :func:`gintervals_all` gives, after aliases such as ``1`` for
    ``chr1``), whose coordinate is not an integer inside the chromosome
    and inside ``[min_coord, max_coord]``, or whose strand is not one of
    ``+``, ``F``, ``-`` and ``R`` are skipped.

    Forward-strand reads (``+`` or ``F``) contribute to position
    ``coord // binsize``.  Reverse-strand reads (``-`` or ``R``)
    contribute to position ``(coord + len(sequence)) // binsize``, the
    last bin of the chromosome if that is past its end.
    Coverage per bin is capped at 10.

    Correlation is computed for each offset ``d`` in
    ``[-maxread/binsize, maxread/binsize)`` as Pearson correlation
    between forward and shifted reverse coverage within the coordinate
    range ``[min_coord, max_coord]``. It is 0 at every offset when the
    coverage of either strand is constant over that range.

    Parameters
    ----------
    file : str
        Path to a tab-delimited file of mapped reads.
    chrom : str
        Chromosome name to compute autocorrelation for.
    binsize : int
        Bin size (bp) for coverage arrays and correlation offsets.
    maxread : int, optional
        Maximal read length used to set the correlation offset range.
        Default 400.
    cols_order : tuple of int, optional
        1-based column indices for (sequence, chromosome, coordinate,
        strand).  Default ``(9, 11, 13, 14)``.
    min_coord : int, optional
        Minimum coordinate for the analysis window. Default 0; a negative
        value is taken as 0.
    max_coord : int, optional
        Maximum coordinate for the analysis window. Default 3e8; a negative
        value or one past the chromosome end is taken as the chromosome
        end.

    Returns
    -------
    tuple of (dict, pandas.DataFrame)
        A 2-element tuple:

        - ``stats`` : dict with keys ``'forward_mean'``,
          ``'forward_stdev'``, ``'reverse_mean'``, ``'reverse_stdev'``:
          the mean and standard deviation of the binned coverage of each
          strand.
        - ``bins`` : DataFrame with columns ``'bin'`` (the offset of the
          reverse strand, in bins, as floats) and ``'corr'`` (Pearson
          correlation at that offset). The offset with the highest
          correlation estimates the fragment length in bins.

    Raises
    ------
    FileNotFoundError
        If *file* does not exist.
    ValueError
        If *binsize* or *maxread* is not positive, *cols_order* is not
        four distinct positive column numbers, *chrom* is not in the
        database, or the coordinate range is too short for the offsets.

    See Also
    --------
    gtrack_import_mappedseq : Import a file of mapped reads as a track.

    Examples
    --------
    >>> import os, tempfile
    >>> import pymisha as pm
    >>> _ = pm.gdb_init_examples()

    Reads of 150 bp fragments, a forward read at each fragment start and a
    reverse read of 36 bp at each fragment end, in the default columns
    9 (sequence), 11 (chromosome), 13 (coordinate) and 14 (strand):

    >>> path = os.path.join(tempfile.mkdtemp(), "reads.tsv")
    >>> with open(path, "w") as fh:
    ...     for pos in range(1000, 400000, 997):
    ...         for coord, strand in ((pos, "+"), (pos + 150 - 36, "-")):
    ...             _ = fh.write("\\t".join(["."] * 8 + ["A" * 36, ".", "chr1", ".",
    ...                                                 str(coord), strand]) + "\\n")
    >>> stats, bins = pm.gcompute_strands_autocorr(path, "chr1", 50, maxread=300)
    >>> int(bins.loc[bins["corr"].idxmax(), "bin"])      # 150 bp / 50 bp bins
    3
    """
    import os

    import pandas as pd

    from .intervals import _normalize_chroms

    _checkroot()

    if file is None or chrom is None or binsize is None:
        raise ValueError(
            "Usage: gcompute_strands_autocorr(file, chrom, binsize, "
            "maxread=400, cols_order=(9, 11, 13, 14), "
            "min_coord=0, max_coord=3e8)"
        )

    # --- validate parameters ---
    file = str(file)
    if not os.path.isfile(file):
        raise FileNotFoundError(f"File not found: {file}")

    binsize = int(binsize)
    if binsize <= 0:
        raise ValueError(f"Invalid binsize value {binsize}")

    maxread = int(maxread)
    if maxread <= 0:
        raise ValueError(f"Invalid maxread value {maxread}")

    cols_order_list: list[int] = list(cols_order)
    if len(cols_order_list) != 4:
        raise ValueError("cols_order must have exactly 4 elements")
    col_names = ["sequence", "chromosome", "coordinate", "strand"]
    for i, c in enumerate(cols_order_list):
        cols_order_list[i] = int(c)
        if cols_order_list[i] <= 0:
            raise ValueError(
                f"Invalid columns order: {col_names[i]} column's order "
                f"is {cols_order_list[i]}"
            )
    for i in range(4):
        for j in range(i + 1, 4):
            if cols_order_list[i] == cols_order_list[j]:
                raise ValueError(
                    f"Invalid columns order: {col_names[i]} column has "
                    f"the same order as {col_names[j]} column"
                )

    min_coord = int(min_coord)
    max_coord = int(max_coord)

    # Normalize chromosome name via DB aliases
    chrom_norm = _normalize_chroms([str(chrom)])[0]

    # Get chromosome size from ALLGENOME
    from .intervals import gintervals_all

    allgenome = gintervals_all()
    chromsize = 0
    for _, row in allgenome.iterrows():
        if str(row["chrom"]) == chrom_norm:
            chromsize = int(row["end"])
            break

    if chromsize == 0:
        raise ValueError(f"Chromosome '{chrom}' not found in current database")

    if min_coord < 0:
        min_coord = 0
    if max_coord < 0 or max_coord > chromsize:
        max_coord = chromsize

    # --- C++ fast path ---
    try:
        import _pymisha

        stats_dict, (bin_arr, corr_arr) = _pymisha.pm_compute_strands_autocorr(
            file,
            chrom_norm,
            chromsize,
            binsize,
            maxread,
            tuple(cols_order_list),
            min_coord,
            max_coord,
        )
        bins_df = pd.DataFrame({"bin": bin_arr, "corr": corr_arr})
        return stats_dict, bins_df
    except AttributeError:
        pass

    # --- build coverage arrays ---
    SEQ_COL, CHROM_COL, COORD_COL, STRAND_COL = 0, 1, 2, 3
    n_bins_cov = int(math.ceil(chromsize / binsize))
    forward = _numpy.zeros(n_bins_cov, dtype=_numpy.int32)
    reverse = _numpy.zeros(n_bins_cov, dtype=_numpy.int32)

    MAX_COV = 10

    # Convert 1-based cols_order to 0-based indices
    col_indices = [c - 1 for c in cols_order_list]

    with open(file) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            fields = line.split("\t")
            # Extract the 4 required columns
            strs: list[str | None] = [None] * 4
            valid = True
            for i in range(4):
                idx = col_indices[i]
                if idx < len(fields):
                    strs[i] = fields[idx]
                else:
                    valid = False
                    break

            if not valid or any(s is None or s == "" for s in strs):
                continue

            # Check chromosome
            if strs[CHROM_COL] != chrom_norm:
                continue

            # Parse coordinate
            try:
                coord = int(strs[COORD_COL])  # type: ignore[arg-type]
            except ValueError:
                continue

            if coord < 0 or coord >= chromsize:
                continue
            if coord < min_coord or coord > max_coord:
                continue

            seq = strs[SEQ_COL] or ""
            strand = strs[STRAND_COL]

            if strand in ("+", "F"):
                idx = coord // binsize
                forward[idx] = min(MAX_COV, forward[idx] + 1)
            elif strand in ("-", "R"):
                idx = (coord + len(seq)) // binsize
                if idx < n_bins_cov:
                    reverse[idx] = min(MAX_COV, reverse[idx] + 1)

    # --- compute autocorrelation ---
    min_off = int(-maxread // binsize)
    max_off = int(maxread // binsize)
    min_idx = max_off + min_coord // binsize
    max_idx = max_coord // binsize - max_off - 1

    if min_idx >= len(forward) or max_idx < 0:
        raise ValueError("Not enough data to calculate auto correlation.")

    # Ensure indices are valid
    min_idx = max(0, min_idx)
    max_idx = min(len(forward), max_idx)

    # Compute statistics over the valid range
    fwd_slice = forward[min_idx:max_idx].astype(_numpy.float64)
    rev_slice = reverse[min_idx:max_idx].astype(_numpy.float64)
    count = len(fwd_slice)

    if count == 0:
        raise ValueError("Not enough data to calculate auto correlation.")

    tot_f = fwd_slice.sum()
    tot_r = rev_slice.sum()
    tot_ff = (fwd_slice * fwd_slice).sum()
    tot_rr = (rev_slice * rev_slice).sum()

    mean_f = tot_f / count
    mean_r = tot_r / count
    std_f = math.sqrt(max(0.0, tot_ff / count - mean_f * mean_f))
    std_r = math.sqrt(max(0.0, tot_rr / count - mean_r * mean_r))

    # Cross-correlation at each offset
    n_offsets = max_off - min_off
    corr_values = _numpy.zeros(n_offsets, dtype=_numpy.float64)
    bin_indices = _numpy.arange(min_off, max_off, dtype=_numpy.float64)

    denom = std_f * std_r
    if denom > 0:
        for k, off in enumerate(range(min_off, max_off)):
            # forward[min_idx:max_idx] correlated with
            # reverse[min_idx+off:max_idx+off]
            rev_shifted = reverse[min_idx + off: max_idx + off].astype(
                _numpy.float64
            )
            tot_fr = (fwd_slice * rev_shifted).sum()
            corr_values[k] = (tot_fr / count - mean_f * mean_r) / denom

    stats = {
        "forward_mean": mean_f,
        "forward_stdev": std_f,
        "reverse_mean": mean_r,
        "reverse_stdev": std_r,
    }

    bins_df = pd.DataFrame({"bin": bin_indices, "corr": corr_values})

    return stats, bins_df
